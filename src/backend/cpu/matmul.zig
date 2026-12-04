//! Tensor layouts, activation buffers, parallel matmul/FFN dispatch, and RMSNorm kernels.

const std = @import("std");
const gguf = @import("../../core/gguf.zig");
const tensor_mod = @import("../../core/tensor.zig");
const quant = @import("quant.zig");
const repack = @import("repack.zig");
const ffn = @import("ffn.zig");
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;
const GgmlType = gguf.GgmlType;
const Allocator = std.mem.Allocator;

pub const V8f = @Vector(8, f32);
pub const V8i32 = @Vector(8, i32);
pub const RawTensor = tensor_mod.RawTensor;

pub const Tensor = struct {
    typ: GgmlType,
    data: [*]const u8,
    rows: usize,
    cols: usize,
    /// Bytes per row, or per 8-row group when `x8`.
    row_bytes: usize,
    /// Repacked into 8-row interleaved groups (repack.zig).
    x8: bool = false,

    pub inline fn fromRaw(raw: RawTensor) Tensor {
        return .{
            .typ = raw.typ,
            .data = raw.data,
            .rows = raw.rows,
            .cols = raw.cols,
            .row_bytes = raw.row_bytes,
            .x8 = false,
        };
    }

    pub inline fn asRaw(t: *const Tensor) ?RawTensor {
        if (t.x8) return null;
        return .{
            .typ = t.typ,
            .data = t.data,
            .rows = t.rows,
            .cols = t.cols,
            .row_bytes = t.row_bytes,
        };
    }

    pub inline fn row(t: *const Tensor, r: usize) [*]const u8 {
        return t.data + r * t.row_bytes;
    }

    pub inline fn group(t: *const Tensor, r: usize) [*]const u8 {
        return t.data + (r / 8) * t.row_bytes;
    }

    pub fn canRepack(t: *const Tensor) bool {
        return repack.supported(t.typ) and t.rows % 8 == 0;
    }

    pub fn materializedBytes(t: *const Tensor, use_repack: bool) !usize {
        const n = if (use_repack and t.canRepack())
            try std.math.mul(usize, t.rows / 8, repack.groupBytes(t.typ, t.cols))
        else
            try std.math.mul(usize, t.rows, t.row_bytes);
        if (n > std.math.maxInt(usize) - 63) return error.InvalidGguf;
        return std.mem.alignForward(usize, n, 64);
    }
};

/// Activation rows plus lazily-built quantized copies for the matmul kernels.
pub const Act = struct {
    n: usize,
    ntok: usize = 0,
    f: []align(64) f32,
    q8k: []quant.Q8K,
    q8b: []quant.Q8B,
    have_q8k: bool = false,
    have_q8b: bool = false,

    pub fn init(gpa: Allocator, n: usize, bmax: usize) !Act {
        return initKind(gpa, n, bmax, true, true);
    }

    pub fn initKind(gpa: Allocator, n: usize, bmax: usize, need_q8k: bool, need_q8b: bool) !Act {
        const nf = std.math.mul(usize, n, bmax) catch return error.InvalidConfig;
        const n8k = if (need_q8k) std.math.mul(usize, n / 256, bmax) catch return error.InvalidConfig else 0;
        const n8b = if (need_q8b) std.math.mul(usize, n / 32, bmax) catch return error.InvalidConfig else 0;
        const f = try gpa.alignedAlloc(f32, .@"64", nf);
        errdefer gpa.free(f);
        const q8k: []quant.Q8K = if (n8k > 0) try gpa.alloc(quant.Q8K, n8k) else &.{};
        errdefer if (q8k.len > 0) gpa.free(q8k);
        const q8b: []quant.Q8B = if (n8b > 0) try gpa.alloc(quant.Q8B, n8b) else &.{};
        return .{ .n = n, .f = f, .q8k = q8k, .q8b = q8b };
    }

    pub fn deinit(a: *Act, gpa: Allocator) void {
        gpa.free(a.f);
        if (a.q8k.len > 0) gpa.free(a.q8k);
        if (a.q8b.len > 0) gpa.free(a.q8b);
    }

    pub fn reset(a: *Act, ntok: usize) void {
        a.ntok = ntok;
        a.have_q8k = false;
        a.have_q8b = false;
    }

    pub fn resetDim(a: *Act, n: usize, ntok: usize) void {
        a.n = n;
        a.ntok = ntok;
        a.have_q8k = false;
        a.have_q8b = false;
    }

    pub fn quantRows(a: *Act, kind: quant.ActKind, t0: usize, t1: usize) void {
        for (t0..t1) |t| {
            const src = a.f[t * a.n ..][0..a.n];
            switch (kind) {
                .q8k => quant.quantizeQ8K(src, a.q8k[t * (a.n / 256) ..][0 .. a.n / 256]),
                .q8b => quant.quantizeQ8B(src, a.q8b[t * (a.n / 32) ..][0 .. a.n / 32]),
                .f32 => {},
            }
        }
    }

    const QuantJob = struct { a: *Act, kind: quant.ActKind, chunks: Chunks };

    fn quantWorker(j: *QuantJob, _: usize, _: usize) void {
        while (j.chunks.grab()) |r| j.a.quantRows(j.kind, r[0], r[1]);
    }

    pub fn prepare(a: *Act, kind: quant.ActKind, pool: *Pool) void {
        switch (kind) {
            .f32 => return,
            .q8k => if (a.have_q8k) return else {
                a.have_q8k = true;
            },
            .q8b => if (a.have_q8b) return else {
                a.have_q8b = true;
            },
        }
        if (a.ntok <= 1 or a.ntok * a.n < 32768) return a.quantRows(kind, 0, a.ntok);
        var job: QuantJob = .{ .a = a, .kind = kind, .chunks = .init(a.ntok, 1) };
        pool.run(&job, quantWorker);
    }

    pub inline fn rowPtr(a: *const Act, comptime kind: quant.ActKind, t: usize) [*]const u8 {
        return switch (kind) {
            .f32 => @ptrCast(a.f.ptr + t * a.n),
            .q8k => @ptrCast(a.q8k.ptr + t * (a.n / 256)),
            .q8b => @ptrCast(a.q8b.ptr + t * (a.n / 32)),
        };
    }

    pub fn gatherFrom(dst: *Act, src: *const Act, tok_indices: []const u32, kind_a: quant.ActKind, kind_b: quant.ActKind) void {
        dst.resetDim(src.n, tok_indices.len);
        const need_q8k = (kind_a == .q8k or kind_b == .q8k) and src.have_q8k;
        const need_q8b = (kind_a == .q8b or kind_b == .q8b) and src.have_q8b;
        const need_f = (kind_a == .f32 or kind_b == .f32) or
            ((kind_a == .q8k or kind_b == .q8k) and !need_q8k) or
            ((kind_a == .q8b or kind_b == .q8b) and !need_q8b);
        const k_blocks = src.n / 256;
        const b_blocks = src.n / 32;
        for (tok_indices, 0..) |tok, dst_t| {
            const st_t: usize = @intCast(tok);
            if (need_f) @memcpy(dst.f[dst_t * src.n ..][0..src.n], src.f[st_t * src.n ..][0..src.n]);
            if (need_q8k) @memcpy(dst.q8k[dst_t * k_blocks ..][0..k_blocks], src.q8k[st_t * k_blocks ..][0..k_blocks]);
            if (need_q8b) @memcpy(dst.q8b[dst_t * b_blocks ..][0..b_blocks], src.q8b[st_t * b_blocks ..][0..b_blocks]);
        }
        if (need_q8k) dst.have_q8k = true;
        if (need_q8b) dst.have_q8b = true;
    }
};

pub const MatOut = struct {
    w: *const Tensor,
    out: [*]f32,
    /// Distance between consecutive tokens in `out`.
    stride: usize,
    accumulate: bool = false,
};

pub const tok_tile = 8;
pub const max_rows_chunk = 64;
/// Tokens per kernel call: each weight block is unpacked once per group.
/// 8 tokens keep 16 accumulators live: +6% pp with the 32 registers of
/// AVX-512VL (Zen 5), but they spill on plain AVX2's 16 (-13% on Skylake).
pub const tok_group = if (quant.has_avx512vl) 8 else 4;
pub const max_outs = 4;

pub inline fn storeOut(comptime acc: bool, o: *f32, v: f32) void {
    if (acc) o.* += v else o.* = v;
}

/// out[(t-t0)*ostride + (r-r0)] (+)= W[r] . act[t]
fn rowsDot(comptime t: GgmlType, comptime acc: bool, w: *const Tensor, r0: usize, r1: usize, act: *const Act, t0: usize, t1: usize, out: [*]f32, ostride: usize) void {
    const kind = comptime quant.actKind(t);
    if (comptime (t == .f32 or t == .f16 or t == .bf16)) {
        if (t1 == t0 + 1) {
            const act_ptr = act.rowPtr(kind, t0);
            var r = r0;
            while (r + 4 <= r1) : (r += 4) {
                var rptrs: [4][*]const u8 = undefined;
                inline for (0..4) |ri| rptrs[ri] = w.row(r + ri);
                const v = quant.dotFloatRxN(t, 4, 1, rptrs, .{act_ptr}, w.cols);
                inline for (0..4) |ri| storeOut(acc, &out[(r - r0) + ri], v[ri][0]);
            }
            while (r < r1) : (r += 1) {
                const v = quant.dotN(t, 1, w.row(r), .{act_ptr}, w.cols);
                storeOut(acc, &out[r - r0], v[0]);
            }
            return;
        }
        var r = r0;
        while (r + 2 <= r1) : (r += 2) {
            const rptrs = [2][*]const u8{ w.row(r), w.row(r + 1) };
            var tk = t0;
            while (tk < t1) {
                switch (@min(t1 - tk, tok_group)) {
                    inline 1...tok_group => |g| {
                        var ptrs: [g][*]const u8 = undefined;
                        inline for (0..g) |k| ptrs[k] = act.rowPtr(kind, tk + k);
                        const v = quant.dotFloatRxN(t, 2, g, rptrs, ptrs, w.cols);
                        inline for (0..g) |k| {
                            inline for (0..2) |ri| storeOut(acc, &out[(tk + k - t0) * ostride + (r - r0) + ri], v[ri][k]);
                        }
                        tk += g;
                    },
                    else => unreachable,
                }
            }
        }
        while (r < r1) : (r += 1) {
            const row = w.row(r);
            var tk = t0;
            while (tk < t1) {
                switch (@min(t1 - tk, tok_group)) {
                    inline 1...tok_group => |g| {
                        var ptrs: [g][*]const u8 = undefined;
                        inline for (0..g) |k| ptrs[k] = act.rowPtr(kind, tk + k);
                        const v = quant.dotN(t, g, row, ptrs, w.cols);
                        inline for (0..g) |k| storeOut(acc, &out[(tk + k - t0) * ostride + (r - r0)], v[k]);
                        tk += g;
                    },
                    else => unreachable,
                }
            }
        }
        return;
    }
    for (r0..r1) |r| {
        const row = w.row(r);
        var tk = t0;
        while (tk < t1) {
            switch (@min(t1 - tk, tok_group)) {
                inline 1...tok_group => |g| {
                    var ptrs: [g][*]const u8 = undefined;
                    inline for (0..g) |k| ptrs[k] = act.rowPtr(kind, tk + k);
                    const v = quant.dotN(t, g, row, ptrs, w.cols);
                    inline for (0..g) |k| storeOut(acc, &out[(tk + k - t0) * ostride + (r - r0)], v[k]);
                    tk += g;
                },
                else => unreachable,
            }
        }
    }
}

/// Same contract as rowsDot for an x8 tensor; r0 and r1 are multiples of 8.
fn groupsDot(comptime t: GgmlType, comptime acc: bool, w: *const Tensor, r0: usize, r1: usize, act: *const Act, t0: usize, t1: usize, out: [*]f32, ostride: usize) void {
    const kind = comptime quant.actKind(t);
    if (t1 == t0 + 1) {
        const act_ptr = act.rowPtr(kind, t0);
        const acts = [_][*]const u8{act_ptr};
        var r = r0;
        while (r < r1) : (r += 8) {
            const g = w.group(r);
            const v = repack.gemm(t, 1, g, acts, w.cols)[0];
            const o: *[8]f32 = out[r - r0 ..][0..8];
            o.* = if (acc) @as(quant.V8f, o.*) + v else v;
        }
        return;
    }
    var r = r0;
    while (r < r1) : (r += 8) {
        const g = w.group(r);
        var tk = t0;
        while (tk < t1) {
            switch (@min(t1 - tk, tok_group)) {
                inline 1...tok_group => |n| {
                    var ptrs: [n][*]const u8 = undefined;
                    inline for (0..n) |k| ptrs[k] = act.rowPtr(kind, tk + k);
                    const v = repack.gemm(t, n, g, ptrs, w.cols);
                    inline for (0..n) |k| {
                        const o: *[8]f32 = out[(tk + k - t0) * ostride + (r - r0) ..][0..8];
                        o.* = if (acc) @as(quant.V8f, o.*) + v[k] else v[k];
                    }
                    tk += n;
                },
                else => unreachable,
            }
        }
    }
}

pub fn rowsDispatch(acc: bool, w: *const Tensor, r0: usize, r1: usize, act: *const Act, t0: usize, t1: usize, out: [*]f32, ostride: usize) void {
    if (w.x8) {
        switch (w.typ) {
            inline .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => |t| {
                if (acc) groupsDot(t, true, w, r0, r1, act, t0, t1, out, ostride) else groupsDot(t, false, w, r0, r1, act, t0, t1, out, ostride);
            },
            else => unreachable,
        }
        return;
    }
    switch (w.typ) {
        inline .f32, .f16, .bf16, .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => |t| {
            if (acc) rowsDot(t, true, w, r0, r1, act, t0, t1, out, ostride) else rowsDot(t, false, w, r0, r1, act, t0, t1, out, ostride);
        },
        else => unreachable,
    }
}

pub const MatJob = struct {
    outs: []const MatOut,
    act: *const Act,
    ntok: usize,
    rows_chunk: usize,
    /// First chunk index of each output (prefix sums), len = outs.len + 1.
    first: [max_outs + 1]usize,
    chunks: Chunks,
};

fn matWorker(job: *MatJob, _: usize, _: usize) void {
    while (job.chunks.grab()) |range| {
        for (range[0]..range[1]) |ci| {
            var m: usize = 0;
            while (ci >= job.first[m + 1]) m += 1;
            const o = &job.outs[m];
            const r0 = (ci - job.first[m]) * job.rows_chunk;
            const r1 = @min(r0 + job.rows_chunk, o.w.rows);
            rowsDispatch(o.accumulate, o.w, r0, r1, job.act, 0, job.ntok, o.out + r0, o.stride);
        }
    }
}

pub fn rowsChunkMax(rows: usize, nth: usize, cap: usize) usize {
    return std.math.clamp(rows / (nth * 8) / 8 * 8, 8, cap);
}

/// Rows per work item: a multiple of 8 (x8 groups), ~8 items per thread.
pub fn rowsChunk(rows: usize, nth: usize) usize {
    return rowsChunkMax(rows, nth, max_rows_chunk);
}

pub fn matmul(pool: *Pool, outs: []const MatOut, act: *Act) void {
    std.debug.assert(outs.len <= max_outs);
    var rows: usize = 0;
    for (outs) |o| {
        act.prepare(quant.actKind(o.w.typ), pool);
        rows += o.w.rows;
    }
    const rc = if (outs.len == 1 and rows > 32768) rowsChunkMax(rows, pool.nth, 256) else rowsChunk(rows, pool.nth);
    var job: MatJob = .{ .outs = outs, .act = act, .ntok = act.ntok, .rows_chunk = rc, .first = undefined, .chunks = undefined };
    job.first[0] = 0;
    for (outs, 0..) |o, i| job.first[i + 1] = job.first[i] + (o.w.rows + rc - 1) / rc;
    job.chunks = .init(job.first[outs.len], 1);
    pool.run(&job, matWorker);
}

pub const FfnJob = struct {
    gate: *const Tensor,
    up: *const Tensor,
    act: *const Act,
    out: []f32,
    ntok: usize,
    tok_offset: usize = 0,
    rows_chunk: usize,
    gelu: bool,
    chunks: Chunks,
};

fn ffnWorkerFusedX8(comptime t: GgmlType, job: *FfnJob) void {
    const kind = comptime quant.actKind(t);
    const ffn_rows = job.gate.rows;
    const gelu = job.gelu;
    while (job.chunks.grab()) |range| {
        const r0 = range[0] * job.rows_chunk;
        const r1 = @min(range[1] * job.rows_chunk, ffn_rows);
        var r = r0;
        while (r < r1) : (r += 8) {
            const gg = job.gate.group(r);
            const gu = job.up.group(r);
            var tk: usize = 0;
            while (tk < job.ntok) {
                switch (@min(job.ntok - tk, tok_group)) {
                    inline 1...tok_group => |n| {
                        var ptrs: [n][*]const u8 = undefined;
                        inline for (0..n) |k| ptrs[k] = job.act.rowPtr(kind, job.tok_offset + tk + k);
                        const vg = repack.gemm(t, n, gg, ptrs, job.gate.cols);
                        const dead_thresh: f32 = if (gelu) ffn.gelu_dead_threshold else ffn.silu_dead_threshold;
                        var all_dead = true;
                        inline for (0..n) |k| {
                            if (@reduce(.Max, vg[k]) > dead_thresh) all_dead = false;
                        }
                        if (all_dead) {
                            inline for (0..n) |k| {
                                const o: *[8]f32 = job.out[(tk + k) * ffn_rows + r ..][0..8];
                                o.* = @splat(0);
                            }
                            tk += n;
                            continue;
                        }
                        const vu = repack.gemm(t, n, gu, ptrs, job.up.cols);
                        inline for (0..n) |k| {
                            const o: *[8]f32 = job.out[(tk + k) * ffn_rows + r ..][0..8];
                            o.* = if (gelu) ffn.geluMulV(vg[k], vu[k]) else ffn.siluMulV(vg[k], vu[k]);
                        }
                        tk += n;
                    },
                    else => unreachable,
                }
            }
        }
    }
}

pub fn ffnWorker(job: *FfnJob, _: usize, _: usize) void {
    const ffn_rows = job.gate.rows;
    if (job.gate.x8 and job.up.x8) {
        switch (job.gate.typ) {
            inline .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => |gt| {
                if (job.up.typ == gt) {
                    ffnWorkerFusedX8(gt, job);
                    return;
                }
            },
            else => {},
        }
    }
    var g: [max_rows_chunk * tok_tile]f32 = undefined;
    var u: [max_rows_chunk * tok_tile]f32 = undefined;
    while (job.chunks.grab()) |range| {
        const r0 = range[0] * job.rows_chunk;
        const r1 = @min(range[1] * job.rows_chunk, ffn_rows);
        const nr = r1 - r0;
        std.debug.assert(nr <= max_rows_chunk);
        var ts: usize = 0;
        while (ts < job.ntok) : (ts += tok_tile) {
            const te = @min(ts + tok_tile, job.ntok);
            rowsDispatch(false, job.gate, r0, r1, job.act, job.tok_offset + ts, job.tok_offset + te, &g, nr);
            rowsDispatch(false, job.up, r0, r1, job.act, job.tok_offset + ts, job.tok_offset + te, &u, nr);
            for (ts..te) |tk| {
                const gi = g[(tk - ts) * nr ..][0..nr];
                const ui = u[(tk - ts) * nr ..][0..nr];
                const o = job.out[tk * ffn_rows + r0 ..][0..nr];
                if (job.gelu) ffn.gelu_mul(o, gi, ui) else ffn.silu_mul(o, gi, ui);
            }
        }
    }
}

pub fn rmsnorm(out: []f32, x: []const f32, w: ?[]const f32, eps: f32) void {
    std.debug.assert(out.len == x.len);
    var ss: V8f = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8f = x[i..][0..8].*;
        ss = @mulAdd(V8f, v, v, ss);
    }
    var s = @reduce(.Add, ss);
    while (i < x.len) : (i += 1) s += x[i] * x[i];
    const scale = 1.0 / @sqrt(s / @as(f32, @floatFromInt(x.len)) + eps);
    const scale_v: V8f = @splat(scale);
    if (w) |weight| {
        std.debug.assert(weight.len == x.len);
        var j: usize = 0;
        while (j + 8 <= x.len) : (j += 8) {
            const xv: V8f = x[j..][0..8].*;
            const wv: V8f = weight[j..][0..8].*;
            out[j..][0..8].* = xv * scale_v * wv;
        }
        while (j < x.len) : (j += 1) out[j] = x[j] * scale * weight[j];
    } else {
        var j: usize = 0;
        while (j + 8 <= x.len) : (j += 8) {
            const xv: V8f = x[j..][0..8].*;
            out[j..][0..8].* = xv * scale_v;
        }
        while (j < x.len) : (j += 1) out[j] = x[j] * scale;
    }
}

pub fn fusedRmsnormQ8B(out_f: []f32, out_q: []quant.Q8B, x: []const f32, w: []const f32, eps: f32) void {
    std.debug.assert(x.len % 32 == 0 and out_f.len >= x.len and w.len >= x.len);
    var ss: V8f = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8f = x[i..][0..8].*;
        ss = @mulAdd(V8f, v, v, ss);
    }
    var s = @reduce(.Add, ss);
    while (i < x.len) : (i += 1) s += x[i] * x[i];
    const scale = 1.0 / @sqrt(s / @as(f32, @floatFromInt(x.len)) + eps);
    const scale_v: V8f = @splat(scale);

    const nb = x.len / 32;
    std.debug.assert(out_q.len >= nb);
    for (0..nb) |bi| {
        const off = bi * 32;
        const b = &out_q[bi];
        var v: [4]V8f = undefined;
        var amax: V8f = @splat(0);
        inline for (0..4) |j| {
            const xv: V8f = x[off + j * 8 ..][0..8].*;
            const wv: V8f = w[off + j * 8 ..][0..8].*;
            const yv = xv * scale_v * wv;
            v[j] = yv;
            out_f[off + j * 8 ..][0..8].* = yv;
            amax = @max(amax, @abs(yv));
        }
        const m = @reduce(.Max, amax);
        const inv = 127.0 / m;
        if (!(m > 0.0) or !std.math.isFinite(m) or !std.math.isFinite(inv)) {
            b.* = std.mem.zeroes(quant.Q8B);
            continue;
        }
        const id: V8f = @splat(inv);
        b.d = m / 127.0;
        var sum: V8i32 = @splat(0);
        inline for (0..4) |j| {
            const q = quant.safeQuant8(v[j], id);
            sum += q;
            b.qs[j * 8 ..][0..8].* = @as(@Vector(8, i8), @intCast(q));
        }
        b.s = b.d * @as(f32, @floatFromInt(@reduce(.Add, sum)));
    }
}

pub fn fusedRmsnormQ8K(out_f: []f32, out_q: []quant.Q8K, x: []const f32, w: []const f32, eps: f32) void {
    std.debug.assert(x.len % 256 == 0 and out_f.len >= x.len and w.len >= x.len);
    var ss: V8f = @splat(0);
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const v: V8f = x[i..][0..8].*;
        ss = @mulAdd(V8f, v, v, ss);
    }
    var s = @reduce(.Add, ss);
    while (i < x.len) : (i += 1) s += x[i] * x[i];
    const scale = 1.0 / @sqrt(s / @as(f32, @floatFromInt(x.len)) + eps);
    const scale_v: V8f = @splat(scale);

    const nb = x.len / 256;
    std.debug.assert(out_q.len >= nb);
    for (0..nb) |bi| {
        const off = bi * 256;
        const b = &out_q[bi];
        var amax0: V8f = @splat(0);
        var amax1: V8f = @splat(0);
        var amax2: V8f = @splat(0);
        var amax3: V8f = @splat(0);
        inline for (0..8) |j| {
            inline for (0..4) |k| {
                const idx = j * 4 + k;
                const xv: V8f = x[off + idx * 8 ..][0..8].*;
                const wv: V8f = w[off + idx * 8 ..][0..8].*;
                const yv = xv * scale_v * wv;
                out_f[off + idx * 8 ..][0..8].* = yv;
                switch (k) {
                    0 => amax0 = @max(amax0, @abs(yv)),
                    1 => amax1 = @max(amax1, @abs(yv)),
                    2 => amax2 = @max(amax2, @abs(yv)),
                    3 => amax3 = @max(amax3, @abs(yv)),
                    else => unreachable,
                }
            }
        }
        const amax = @max(@max(amax0, amax1), @max(amax2, amax3));
        const m = @reduce(.Max, amax);
        const inv = 127.0 / m;
        if (!(m > 0.0) or !std.math.isFinite(m) or !std.math.isFinite(inv)) {
            b.* = std.mem.zeroes(quant.Q8K);
            continue;
        }
        const id: V8f = @splat(inv);
        b.d = m / 127.0;
        inline for (0..16) |j| {
            const v0: V8f = out_f[off + j * 16 ..][0..8].*;
            const v1: V8f = out_f[off + j * 16 + 8 ..][0..8].*;
            const q0 = quant.safeQuant8(v0, id);
            const q1 = quant.safeQuant8(v1, id);
            b.qs[j * 16 ..][0..8].* = @as(@Vector(8, i8), @intCast(q0));
            b.qs[j * 16 + 8 ..][0..8].* = @as(@Vector(8, i8), @intCast(q1));
            b.bsums[j] = @intCast(@reduce(.Add, q0 + q1));
        }
        inline for (0..8) |j| b.bsums32[j] = b.bsums[2 * j] + b.bsums[2 * j + 1];
    }
}

const NormJob = struct {
    xn: *Act,
    x: [*]const f32,
    w: []const f32,
    dim: usize,
    eps: f32,
    kind: quant.ActKind,
    chunks: Chunks,
};

fn normWorker(j: *NormJob, _: usize, _: usize) void {
    const d = j.dim;
    while (j.chunks.grab()) |r| {
        for (r[0]..r[1]) |t| {
            const src_x = j.x[t * d ..][0..d];
            const dst_f = j.xn.f[t * d ..][0..d];
            switch (j.kind) {
                .q8k => fusedRmsnormQ8K(dst_f, j.xn.q8k[t * (d / 256) ..][0 .. d / 256], src_x, j.w, j.eps),
                .q8b => fusedRmsnormQ8B(dst_f, j.xn.q8b[t * (d / 32) ..][0 .. d / 32], src_x, j.w, j.eps),
                .f32 => rmsnorm(dst_f, src_x, j.w, j.eps),
            }
        }
    }
}

pub fn fusedNorm(pool: *Pool, xn: *Act, nt: usize, x_src: [*]const f32, dim: usize, eps: f32, w: []const f32, kind: quant.ActKind) void {
    xn.reset(nt);
    switch (kind) {
        .q8k => {
            xn.have_q8k = true;
            if (nt > 1 and nt * dim >= 32768 and pool.nth > 1) {
                var job: NormJob = .{ .xn = xn, .x = x_src, .w = w, .dim = dim, .eps = eps, .kind = .q8k, .chunks = .init(nt, 1) };
                pool.run(&job, normWorker);
            } else {
                for (0..nt) |t| {
                    fusedRmsnormQ8K(
                        xn.f[t * dim ..][0..dim],
                        xn.q8k[t * (dim / 256) ..][0 .. dim / 256],
                        x_src[t * dim ..][0..dim],
                        w,
                        eps,
                    );
                }
            }
        },
        .q8b => {
            xn.have_q8b = true;
            if (nt > 1 and nt * dim >= 32768 and pool.nth > 1) {
                var job: NormJob = .{ .xn = xn, .x = x_src, .w = w, .dim = dim, .eps = eps, .kind = .q8b, .chunks = .init(nt, 1) };
                pool.run(&job, normWorker);
            } else {
                for (0..nt) |t| {
                    fusedRmsnormQ8B(
                        xn.f[t * dim ..][0..dim],
                        xn.q8b[t * (dim / 32) ..][0 .. dim / 32],
                        x_src[t * dim ..][0..dim],
                        w,
                        eps,
                    );
                }
            }
        },
        .f32 => {
            if (nt > 1 and nt * dim >= 32768 and pool.nth > 1) {
                var job: NormJob = .{ .xn = xn, .x = x_src, .w = w, .dim = dim, .eps = eps, .kind = .f32, .chunks = .init(nt, 1) };
                pool.run(&job, normWorker);
            } else {
                for (0..nt) |t| {
                    rmsnorm(xn.f[t * dim ..][0..dim], x_src[t * dim ..][0..dim], w, eps);
                }
            }
        },
    }
}

pub inline fn addScaled(dst: []f32, src: []const f32, weight: f32) void {
    const w_vec: V8f = @splat(weight);
    var d: usize = 0;
    while (d + 8 <= dst.len) : (d += 8) {
        const src_v: V8f = src[d..][0..8].*;
        const dst_v: V8f = dst[d..][0..8].*;
        dst[d..][0..8].* = @mulAdd(V8f, w_vec, src_v, dst_v);
    }
    while (d < dst.len) : (d += 1) dst[d] += weight * src[d];
}

pub fn parTokens(pool: *Pool, nt: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
    parTokensWork(pool, nt, 4096, ctx, body);
}

pub fn parTokensWork(pool: *Pool, nt: usize, elem_count: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize) void) void {
    if (nt >= 4 and nt * elem_count >= 16384 and pool.nth > 1) {
        const CtxType = @TypeOf(ctx);
        const W = struct {
            nt: usize,
            inner: CtxType,
            fn work(w: *@This(), tid: usize, nth: usize) void {
                const lo = (tid * w.nt) / nth;
                const hi = ((tid + 1) * w.nt) / nth;
                for (lo..hi) |t| body(w.inner, t);
            }
        };
        var w: W = .{ .nt = nt, .inner = ctx };
        pool.run(&w, W.work);
    } else {
        for (0..nt) |t| body(ctx, t);
    }
}

test "matmul.rmsnorm, fusedRmsnormQ8B/Q8K, and addScaled match scalar references" {
    // 1. rmsnorm weighted and weightless, including non-multiple-of-8 length (13)
    var x13 = [_]f32{ 1.0, -2.0, 0.5, 3.0, -1.5, 0.25, 4.0, -0.5, 2.0, -3.0, 1.25, -0.75, 2.5 };
    const w13 = [_]f32{ 0.5, 1.0, 1.5, 0.25, 2.0, -0.5, 1.0, 0.75, 1.25, -1.0, 0.5, 2.0, 1.5 };
    const eps: f32 = 1e-5;
    var out13: [13]f32 = undefined;
    rmsnorm(&out13, &x13, &w13, eps);

    var ss: f64 = 0;
    for (x13) |v| ss += @as(f64, v) * @as(f64, v);
    const scale_ref: f64 = 1.0 / @sqrt(ss / 13.0 + eps);
    for (0..13) |i| {
        const expected: f32 = @floatCast(@as(f64, x13[i]) * scale_ref * @as(f64, w13[i]));
        try std.testing.expectApproxEqAbs(expected, out13[i], 1e-5);
    }

    var out_nw: [13]f32 = undefined;
    rmsnorm(&out_nw, &x13, null, eps);
    for (0..13) |i| {
        const expected: f32 = @floatCast(@as(f64, x13[i]) * scale_ref);
        try std.testing.expectApproxEqAbs(expected, out_nw[i], 1e-5);
    }

    // addScaled tail check
    addScaled(&out_nw, &w13, 0.25);
    for (0..13) |i| {
        const expected: f32 = @floatCast(@as(f64, x13[i]) * scale_ref + 0.25 * @as(f64, w13[i]));
        try std.testing.expectApproxEqAbs(expected, out_nw[i], 1e-5);
    }

    // 2. fusedRmsnormQ8B matches rmsnorm + quantizeQ8B
    var x64: [64]f32 = undefined;
    var w64: [64]f32 = undefined;
    for (0..64) |i| {
        const fi: f32 = @floatFromInt(i);
        x64[i] = @sin(fi * 0.23) * 2.0;
        w64[i] = 0.7 + @cos(fi * 0.17) * 0.3;
    }
    var ref_f64: [64]f32 = undefined;
    var ref_q8b: [2]quant.Q8B = undefined;
    rmsnorm(&ref_f64, &x64, &w64, eps);
    quant.quantizeQ8B(&ref_f64, &ref_q8b);

    var got_f64: [64]f32 = undefined;
    var got_q8b: [2]quant.Q8B = undefined;
    fusedRmsnormQ8B(&got_f64, &got_q8b, &x64, &w64, eps);
    for (0..64) |i| try std.testing.expectApproxEqAbs(ref_f64[i], got_f64[i], 1e-5);
    for (0..2) |bi| {
        try std.testing.expectApproxEqAbs(ref_q8b[bi].d, got_q8b[bi].d, 1e-6);
        try std.testing.expectApproxEqAbs(ref_q8b[bi].s, got_q8b[bi].s, 1e-4);
        try std.testing.expectEqualSlices(i8, &ref_q8b[bi].qs, &got_q8b[bi].qs);
    }

    // Zero input produces zeroed Q8B block with no NaNs
    const zeros64: [64]f32 = @splat(0.0);
    fusedRmsnormQ8B(&got_f64, &got_q8b, &zeros64, &w64, eps);
    try std.testing.expectEqual(@as(f32, 0.0), got_q8b[0].d);
    try std.testing.expectEqual(@as(f32, 0.0), got_q8b[0].s);

    // 3. fusedRmsnormQ8K matches rmsnorm + quantizeQ8K
    var x256: [256]f32 = undefined;
    var w256: [256]f32 = undefined;
    for (0..256) |i| {
        const fi: f32 = @floatFromInt(i);
        x256[i] = @cos(fi * 0.11) * 3.0;
        w256[i] = 0.8 + @sin(fi * 0.09) * 0.4;
    }
    var ref_f256: [256]f32 = undefined;
    var ref_q8k: [1]quant.Q8K = undefined;
    rmsnorm(&ref_f256, &x256, &w256, eps);
    quant.quantizeQ8K(&ref_f256, &ref_q8k);

    var got_f256: [256]f32 = undefined;
    var got_q8k: [1]quant.Q8K = undefined;
    fusedRmsnormQ8K(&got_f256, &got_q8k, &x256, &w256, eps);
    for (0..256) |i| try std.testing.expectApproxEqAbs(ref_f256[i], got_f256[i], 1e-5);
    try std.testing.expectApproxEqAbs(ref_q8k[0].d, got_q8k[0].d, 1e-6);
    try std.testing.expectEqualSlices(i8, &ref_q8k[0].qs, &got_q8k[0].qs);
    try std.testing.expectEqualSlices(i16, &ref_q8k[0].bsums, &got_q8k[0].bsums);
    try std.testing.expectEqualSlices(i16, &ref_q8k[0].bsums32, &got_q8k[0].bsums32);
}

test "Act.initKind, parTokensWork, and matmul f32/q8_0 row & x8 layouts" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    // 1. Selective Act allocation
    {
        var a_f32 = try Act.initKind(gpa, 256, 2, false, false);
        defer a_f32.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), a_f32.q8k.len);
        try std.testing.expectEqual(@as(usize, 0), a_f32.q8b.len);

        var a_k = try Act.initKind(gpa, 256, 2, true, false);
        defer a_k.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), a_k.q8k.len);
        try std.testing.expectEqual(@as(usize, 0), a_k.q8b.len);

        var a_b = try Act.initKind(gpa, 256, 2, false, true);
        defer a_b.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), a_b.q8k.len);
        try std.testing.expectEqual(@as(usize, 16), a_b.q8b.len);
    }

    // 2. parTokensWork covers serial fallback and parallel pool dispatch
    {
        var hits: [8]std.atomic.Value(u32) = undefined;
        for (&hits) |*h| h.* = .init(0);
        const Ctx = struct {
            hits: *[8]std.atomic.Value(u32),
            fn work(c: @This(), t: usize) void {
                _ = c.hits[t].fetchAdd(1, .monotonic);
            }
        };
        parTokensWork(pool, 3, 4096, Ctx{ .hits = &hits }, Ctx.work);
        for (0..3) |t| try std.testing.expectEqual(@as(u32, 1), hits[t].load(.monotonic));
        for (&hits) |*h| h.store(0, .monotonic);
        parTokensWork(pool, 8, 4096, Ctx{ .hits = &hits }, Ctx.work);
        for (0..8) |t| try std.testing.expectEqual(@as(u32, 1), hits[t].load(.monotonic));
    }

    // 3. matmul .f32 and .q8_0 (rows and x8 repacked) for ntok=1 and ntok=5, accumulate=false/true
    const rows: usize = 16;
    const cols: usize = 64;
    var act = try Act.init(gpa, cols, 5);
    defer act.deinit(gpa);

    var w_f32: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        for (0..cols) |c| {
            w_f32[r * cols + c] = @sin(@as(f32, @floatFromInt(r * 13 + c * 5)) * 0.1) * 0.5;
        }
    }
    const wt_f32: Tensor = .{
        .typ = .f32,
        .data = @ptrCast(&w_f32),
        .rows = rows,
        .cols = cols,
        .row_bytes = cols * @sizeOf(f32),
        .x8 = false,
    };

    const nb = cols / 32;
    const row_q_bytes = nb * @sizeOf(quant.BlockQ8_0);
    const w_q8_raw = try gpa.alloc(u8, rows * row_q_bytes);
    defer gpa.free(w_q8_raw);
    for (0..rows) |r| {
        for (0..nb) |bi| {
            var mx: f32 = 0;
            for (0..32) |k| mx = @max(mx, @abs(w_f32[r * cols + bi * 32 + k]));
            const d: f32 = mx / 127.0;
            const inv: f32 = if (d > 0) 1.0 / d else 0.0;
            const blk: *quant.BlockQ8_0 = @ptrCast(@alignCast(w_q8_raw.ptr + r * row_q_bytes + bi * @sizeOf(quant.BlockQ8_0)));
            blk.d = @floatCast(d);
            for (0..32) |k| blk.qs[k] = @intFromFloat(@round(w_f32[r * cols + bi * 32 + k] * inv));
        }
    }
    const wt_q8_rows: Tensor = .{
        .typ = .q8_0,
        .data = w_q8_raw.ptr,
        .rows = rows,
        .cols = cols,
        .row_bytes = row_q_bytes,
        .x8 = false,
    };

    const gbytes = repack.groupBytes(.q8_0, cols);
    const w_q8_x8 = try gpa.alignedAlloc(u8, .@"64", (rows / 8) * gbytes);
    defer gpa.free(w_q8_x8);
    var rptrs: [8][*]const u8 = undefined;
    for (0..rows / 8) |g| {
        for (0..8) |r| rptrs[r] = wt_q8_rows.row(g * 8 + r);
        repack.repackGroup(.q8_0, rptrs, nb, w_q8_x8.ptr + g * gbytes);
    }
    const wt_q8_x8: Tensor = .{
        .typ = .q8_0,
        .data = w_q8_x8.ptr,
        .rows = rows,
        .cols = cols,
        .row_bytes = gbytes,
        .x8 = true,
    };

    for ([_]usize{ 1, 5 }) |nt| {
        act.reset(nt);
        for (0..nt) |t| {
            for (0..cols) |c| {
                act.f[t * cols + c] = @cos(@as(f32, @floatFromInt(t * 17 + c * 3)) * 0.08);
            }
        }
        var out_f32: [5 * rows]f32 = undefined;
        var out_qrows: [5 * rows]f32 = undefined;
        var out_qx8: [5 * rows]f32 = undefined;
        @memset(out_f32[0 .. nt * rows], 1.5);
        @memset(out_qrows[0 .. nt * rows], 1.5);
        @memset(out_qx8[0 .. nt * rows], 1.5);

        // accumulate=true over bias 1.5
        matmul(pool, &.{.{ .w = &wt_f32, .out = &out_f32, .stride = rows, .accumulate = true }}, &act);
        matmul(pool, &.{.{ .w = &wt_q8_rows, .out = &out_qrows, .stride = rows, .accumulate = true }}, &act);
        matmul(pool, &.{.{ .w = &wt_q8_x8, .out = &out_qx8, .stride = rows, .accumulate = true }}, &act);

        for (0..nt) |t| {
            for (0..rows) |r| {
                var ref: f64 = 1.5;
                for (0..cols) |c| {
                    ref += @as(f64, w_f32[r * cols + c]) * @as(f64, act.f[t * cols + c]);
                }
                const idx = t * rows + r;
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_f32[idx], 1e-4);
                try std.testing.expectApproxEqAbs(out_qrows[idx], out_qx8[idx], 1e-4);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref)), out_qx8[idx], 0.15);
            }
        }
    }
}
