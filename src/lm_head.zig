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
