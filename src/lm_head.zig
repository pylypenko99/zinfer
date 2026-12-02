//! Two-stage coarse-to-fine LM-head vocabulary pruning and parallel softcapping.

const std = @import("std");
const quant = @import("quant.zig");
const repack = @import("repack.zig");
const ffn = @import("ffn.zig");
const attention = @import("attention.zig");
const pool_mod = @import("pool.zig");
const matmul_mod = @import("matmul.zig");

const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;
const Tensor = matmul_mod.Tensor;
const Act = matmul_mod.Act;
const V8f = matmul_mod.V8f;
const max_spec = attention.max_spec;

const CoarseBuildJob = struct {
    src: *const Tensor,
    dst: [*]u8,
    gbytes: usize,
    scratch: []f32,
    chunks: Chunks,
};

fn coarseBuildWorker(j: *CoarseBuildJob, tid: usize, _: usize) void {
    const t = j.src;
    const buf = j.scratch[tid * 8 * t.cols ..][0 .. 8 * t.cols];
    while (j.chunks.grab()) |range| for (range[0]..range[1]) |g| {
        var rows: [8][]const f32 = undefined;
        for (&rows, 0..) |*r, i| {
            const row = buf[i * t.cols ..][0..t.cols];
            quant.dequantRow(t.typ, t.row(g * 8 + i), row);
            r.* = row;
        }
        repack.packCoarse(rows, j.dst + g * j.gbytes);
    };
}

/// Build the 2-bit coarse copy of `output` weights for two-stage vocab pruning.
pub fn buildOutputCoarse(pool: *Pool, output: *const Tensor, dst: [*]u8, gbytes: usize, scratch: []f32) void {
    var job: CoarseBuildJob = .{
        .src = output,
        .dst = dst,
        .gbytes = gbytes,
        .scratch = scratch,
        .chunks = .init(output.rows / 8, 16),
    };
    pool.run(&job, coarseBuildWorker);
}

const CoarseJob = struct {
    coarse: [*]const u8,
    group_bytes: usize,
    acts: [*]const quant.Q8B,
    nb: usize,
    n_groups: usize,
    n_logits: usize,
    sum_s: [max_spec + 1]f32,
    scores: []f32,
    chunks: Chunks,
};

/// Score every 8-row group by the best of its rows' 2-bit coarse logits across `n_logits` tokens.
fn coarseWorker(job: *CoarseJob, _: usize, _: usize) void {
    while (job.chunks.grab()) |range| for (range[0]..range[1]) |g| {
        const coarse_ptr = job.coarse + g * job.group_bytes;
        for (0..job.n_logits) |t| {
            job.scores[t * job.n_groups + g] = @reduce(.Max, repack.coarseScores(coarse_ptr, job.acts + t * job.nb, job.nb, job.sum_s[t]));
        }
    };
}

const PrunedFineJob = struct {
    w: *const Tensor,
    act_ptr: [*]const u8,
    cands: []const u32,
    logits: [*]f32,
    softcap: f32 = 0,
    chunks: Chunks,
};

pub inline fn softcapV8(v: V8f, cap: f32) V8f {
    const z = @min(@max(v * @as(V8f, @splat(1.0 / cap)), @as(V8f, @splat(-9.0))), @as(V8f, @splat(9.0)));
    const e2z = ffn.expV(z * @as(V8f, @splat(2.0)));
    const tanh_z = (e2z - @as(V8f, @splat(1.0))) / (e2z + @as(V8f, @splat(1.0)));
    return @as(V8f, @splat(cap)) * tanh_z;
}

fn prunedFineWorker(job: *PrunedFineJob, _: usize, _: usize) void {
    const w = job.w;
    const typ = w.typ;
    const acts = [_][*]const u8{job.act_ptr};
    while (job.chunks.grab()) |range| {
        for (range[0]..range[1]) |i| {
            const g = job.cands[i];
            const group_ptr = w.data + @as(usize, g) * w.row_bytes;
            var v8 = switch (typ) {
                inline .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => |t| repack.gemm(t, 1, group_ptr, acts, w.cols)[0],
                else => unreachable,
            };
            if (job.softcap > 0) v8 = softcapV8(v8, job.softcap);
            const out: *[8]f32 = job.logits[g * 8 ..][0..8];
            out.* = v8;
        }
    }
}

const SoftcapJob = struct {
    logits: []f32,
    cap: f32,
    chunks: Chunks,
};

fn softcapWorker(job: *SoftcapJob, _: usize, _: usize) void {
    const cap = job.cap;
    const cap_v: V8f = @splat(cap);
    const inv_cap_v: V8f = @splat(1.0 / cap);
    const neg_inf_v: V8f = @splat(-std.math.inf(f32));
    while (job.chunks.grab()) |range| {
        const s_idx = range[0] * 256;
        const e_idx = @min(range[1] * 256, job.logits.len);
        const slice = job.logits[s_idx..e_idx];
        var i: usize = 0;
        while (i + 8 <= slice.len) : (i += 8) {
            const v: V8f = slice[i..][0..8].*;
            const z = @min(@max(v * inv_cap_v, @as(V8f, @splat(-9.0))), @as(V8f, @splat(9.0)));
            const e2z = ffn.expV(z * @as(V8f, @splat(2.0)));
            const tanh_z = (e2z - @as(V8f, @splat(1.0))) / (e2z + @as(V8f, @splat(1.0)));
            slice[i..][0..8].* = @select(f32, v == neg_inf_v, v, cap_v * tanh_z);
        }
        while (i < slice.len) : (i += 1) {
            if (slice[i] > -std.math.inf(f32)) slice[i] = cap * std.math.tanh(slice[i] / cap);
        }
    }
}

pub fn applySoftcap(pool: *Pool, logits: []f32, cap: f32) void {
    if (cap <= 0 or logits.len == 0) return;
    var sj: SoftcapJob = .{
        .logits = logits,
        .cap = cap,
        .chunks = .init((logits.len + 255) / 256, 8),
    };
    pool.run(&sj, softcapWorker);
}

pub fn outputCoarseToFineBatch(
    pool: *Pool,
    w: *const Tensor,
    output_coarse: []const u8,
    coarse_bytes: usize,
    xn: *Act,
    coarse_scores: []f32,
    cands: []u32,
    logits: []f32,
    vocab: usize,
    n_logits: usize,
    softcap: f32,
) void {
    const typ = w.typ;
    const n_groups = vocab / 8;

    const kind = quant.actKind(typ);
    xn.prepare(kind, pool);
    xn.prepare(.q8b, pool);
    const nb = w.cols / 32;

    // 1. Single parallel coarse sweep over `output_coarse` for all `n_logits` tokens.
    var sum_s: [max_spec + 1]f32 = undefined;
    for (0..n_logits) |t| {
        const q8b = xn.q8b[t * nb ..][0..nb];
        var acc_s: f32 = 0;
        for (q8b) |b| acc_s += b.s;
        sum_s[t] = acc_s;
    }
    var c_job: CoarseJob = .{
        .coarse = output_coarse.ptr,
        .group_bytes = coarse_bytes,
        .acts = xn.q8b.ptr,
        .nb = nb,
        .n_groups = n_groups,
        .n_logits = n_logits,
        .sum_s = sum_s,
        .scores = coarse_scores,
        .chunks = .init(n_groups, 64),
    };
    pool.run(&c_job, coarseWorker);

    // 2. For each token, select top-512 + fixed-64 groups and run fine pass (+ softcap).
    const cand_count = 512;
    const fixed_count = 64;
    for (0..n_logits) |t| {
        const act_ptr: [*]const u8 = switch (kind) {
            .q8k => xn.rowPtr(.q8k, t),
            .q8b => xn.rowPtr(.q8b, t),
            .f32 => xn.rowPtr(.f32, t),
        };
        const scores_t = coarse_scores[t * n_groups ..][0..n_groups];

        var heap_scores: [cand_count]f32 = undefined;
        var heap_indices: [cand_count]u32 = undefined;
        var heap_size: usize = 0;

        for (scores_t, 0..) |raw_score, i| {
            const score = if (std.math.isNan(raw_score)) -std.math.inf(f32) else raw_score;
            if (heap_size < cand_count) {
                heap_scores[heap_size] = score;
                heap_indices[heap_size] = @intCast(i);
                heap_size += 1;
                var curr = heap_size - 1;
                while (curr > 0) {
                    const parent = (curr - 1) / 2;
                    if (heap_scores[curr] < heap_scores[parent]) {
                        const tmp_s = heap_scores[curr];
                        heap_scores[curr] = heap_scores[parent];
                        heap_scores[parent] = tmp_s;
                        const tmp_i = heap_indices[curr];
                        heap_indices[curr] = heap_indices[parent];
                        heap_indices[parent] = tmp_i;
                        curr = parent;
                    } else break;
                }
            } else if (score > heap_scores[0]) {
                heap_scores[0] = score;
                heap_indices[0] = @intCast(i);
                var curr: usize = 0;
                while (true) {
                    const left = 2 * curr + 1;
                    const right = 2 * curr + 2;
                    var smallest = curr;
                    if (left < cand_count and heap_scores[left] < heap_scores[smallest]) smallest = left;
                    if (right < cand_count and heap_scores[right] < heap_scores[smallest]) smallest = right;
                    if (smallest != curr) {
                        const tmp_s = heap_scores[curr];
                        heap_scores[curr] = heap_scores[smallest];
                        heap_scores[smallest] = tmp_s;
                        const tmp_i = heap_indices[curr];
                        heap_indices[curr] = heap_indices[smallest];
                        heap_indices[smallest] = tmp_i;
                        curr = smallest;
                    } else break;
                }
            }
        }

        const fixed = @min(fixed_count, n_groups);
        for (0..fixed) |i| cands[i] = @intCast(i);
        var actual_cands: usize = fixed;
        for (heap_indices[0..heap_size]) |g| {
            if (g >= fixed) {
                cands[actual_cands] = g;
                actual_cands += 1;
            }
        }

        const l_out = logits.ptr + t * vocab;
        @memset(l_out[0..vocab], -std.math.inf(f32));

        var f_job: PrunedFineJob = .{
            .w = w,
            .act_ptr = act_ptr,
            .cands = cands[0..actual_cands],
            .logits = l_out,
            .softcap = softcap,
            .chunks = .init(actual_cands, 32),
        };
        pool.run(&f_job, prunedFineWorker);
    }
}

test "softcapV8 and applySoftcap match tanh softcap and preserve -inf" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const cap: f32 = 30.0;
    const neg_inf = -std.math.inf(f32);
    const input = [_]f32{ -1000.0, -45.0, -3.5, 0.0, 1.25, 25.0, 1000.0, neg_inf, 2.0, -0.5, 10.0, -10.0, neg_inf };
    var out = input;

    const v8_arr: [8]f32 = softcapV8(input[0..8].*, cap);
    for (0..8) |i| {
        if (input[i] != neg_inf) {
            const expected = cap * std.math.tanh(input[i] / cap);
            try std.testing.expectApproxEqAbs(expected, v8_arr[i], 1e-4);
        }
    }

    applySoftcap(pool, &out, cap);
    for (input, 0..) |x, i| {
        if (x == neg_inf) {
            try std.testing.expectEqual(neg_inf, out[i]);
        } else {
            const expected = cap * std.math.tanh(x / cap);
            try std.testing.expectApproxEqAbs(expected, out[i], 1e-4);
        }
    }
}

test "buildOutputCoarse and outputCoarseToFineBatch select planted top groups across pruned vocabulary" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const vocab: usize = 4800; // 600 groups (> 512 + 64 candidates -> exercises pruning)
    const dim: usize = 64;
    const n_groups = vocab / 8;
    const nb = dim / 32;
    const row_q_bytes = nb * @sizeOf(quant.BlockQ8_0);

    // Build source weights in .q8_0: baseline small noise, row 13 strong for tok 0, row 4795 strong for tok 1
    const raw_q = try gpa.alloc(u8, vocab * row_q_bytes);
    defer gpa.free(raw_q);
    var act = try Act.init(gpa, dim, 2);
    defer act.deinit(gpa);
    act.reset(2);
    for (0..dim) |c| {
        act.f[c] = 1.0; // tok 0
        act.f[dim + c] = if (c < 32) -1.0 else 1.0; // tok 1
    }

    const gbytes = repack.groupBytes(.q8_0, dim);
    const x8_w = try gpa.alignedAlloc(u8, .@"64", n_groups * gbytes);
    defer gpa.free(x8_w);

    for (0..vocab) |r| {
        for (0..nb) |bi| {
            const blk: *quant.BlockQ8_0 = @ptrCast(@alignCast(raw_q.ptr + r * row_q_bytes + bi * @sizeOf(quant.BlockQ8_0)));
            if (r == 13) {
                blk.d = @floatCast(0.25);
                @memset(&blk.qs, 80); // huge positive for tok 0
            } else if (r == 4795) {
                blk.d = @floatCast(0.25);
                @memset(&blk.qs, if (bi == 0) -80 else 80); // huge positive for tok 1
            } else {
                blk.d = @floatCast(0.05);
                for (0..32) |k| blk.qs[k] = if ((r + k) % 2 == 0) -10 else 8; // slightly negative dot
            }
        }
    }

    const wt_src: Tensor = .{ .typ = .q8_0, .data = raw_q.ptr, .rows = vocab, .cols = dim, .row_bytes = row_q_bytes, .x8 = false };
    var rptrs: [8][*]const u8 = undefined;
    for (0..n_groups) |g| {
        for (0..8) |r| rptrs[r] = wt_src.row(g * 8 + r);
        repack.repackGroup(.q8_0, rptrs, nb, x8_w.ptr + g * gbytes);
    }
    const wt_x8: Tensor = .{ .typ = .q8_0, .data = x8_w.ptr, .rows = vocab, .cols = dim, .row_bytes = gbytes, .x8 = true };

    const cbytes = repack.coarseGroupBytes(dim);
    const coarse = try gpa.alignedAlloc(u8, .@"32", n_groups * cbytes);
    defer gpa.free(coarse);
    const build_scratch = try gpa.alloc(f32, pool.nth * 8 * dim);
    defer gpa.free(build_scratch);
    buildOutputCoarse(pool, &wt_src, coarse.ptr, cbytes, build_scratch);

    const coarse_scores = try gpa.alloc(f32, 2 * n_groups);
    defer gpa.free(coarse_scores);
    const cands = try gpa.alloc(u32, 512 + 64);
    defer gpa.free(cands);
    const logits = try gpa.alloc(f32, 2 * vocab);
    defer gpa.free(logits);

    outputCoarseToFineBatch(pool, &wt_x8, coarse, cbytes, &act, coarse_scores, cands, logits, vocab, 2, 30.0);

    // Argmax of tok 0 is row 13 (fixed group), tok 1 is row 4795 (group 599 selected by heap)
    var best0: usize = 0;
    var best1: usize = 0;
    for (0..vocab) |r| {
        if (logits[r] > logits[best0]) best0 = r;
        if (logits[vocab + r] > logits[vocab + best1]) best1 = r;
    }
    try std.testing.expectEqual(@as(usize, 13), best0);
    try std.testing.expectEqual(@as(usize, 4795), best1);
    try std.testing.expect(std.math.isFinite(logits[13]) and logits[13] <= 30.0);
    try std.testing.expect(std.math.isFinite(logits[vocab + 4795]) and logits[vocab + 4795] <= 30.0);

    // At least one group must have been pruned (-inf)
    var pruned_count: usize = 0;
    for (logits[0..vocab]) |v| {
        if (v == -std.math.inf(f32)) pruned_count += 1;
    }
    try std.testing.expect(pruned_count >= (n_groups - (512 + 64)) * 8);
}
