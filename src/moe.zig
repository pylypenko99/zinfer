//! Mixture-of-Experts (MoE) types, CSR bucketing, and batched expert execution.

const std = @import("std");
const config_mod = @import("config.zig");
const quant = @import("quant.zig");
const ffn = @import("ffn.zig");
const pool_mod = @import("pool.zig");
const matmul_mod = @import("matmul.zig");

const Pool = pool_mod.Pool;
const Tensor = matmul_mod.Tensor;
const Act = matmul_mod.Act;
const V8f = matmul_mod.V8f;
const max_active_experts = config_mod.max_active_experts;

pub const DenseFfn = struct {
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
};

pub const Expert = struct {
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
};

pub const MoEFfn = struct {
    router: Tensor,
    experts: []Expert,
    shared: ?DenseFfn = null,
    shared_gate: ?[]const f32 = null,
};

pub const Ffn = union(enum) {
    dense: DenseFfn,
    moe: MoEFfn,
};

pub const MoEScratch = struct {
    pool: *Pool,
    dim: usize,
    ffn_dim: usize,
    n_exp: usize,
    k_exp: usize,
    eps: f32,
    gelu: bool,
    expert_weights_scale: f32,
    norm_topk_prob: bool,
    x: []f32,
    xn: *Act,
    hb: *Act,
    tmp: []f32,
    router_logits: []f32,
    moe_out: []f32,
    moe_act: *Act,
    moe_counts: []u32,
    moe_offsets: []u32,
    moe_toks: []u32,
    moe_weights: []f32,
    moe_tmp_idx: []u32,
    moe_tmp_w: []f32,
};

pub fn buildMoEBuckets(
    router_logits: []const f32,
    nt: usize,
    n_exp: usize,
    k_exp: usize,
    weights_scale: f32,
    norm_topk: bool,
    counts: []u32,
    offsets: []u32,
    tmp_idx: []u32,
    tmp_w: []f32,
    toks: []u32,
    weights: []f32,
) void {
    @memset(counts[0..n_exp], 0);
    var top_idx: [max_active_experts]usize = undefined;
    var top_val: [max_active_experts]f32 = undefined;
    for (0..nt) |t| {
        const logits = router_logits[t * n_exp ..][0..n_exp];
        ffn.routeTopKWithMode(logits, k_exp, weights_scale, norm_topk, top_idx[0..k_exp], top_val[0..k_exp]);
        for (0..k_exp) |j| {
            const e = top_idx[j];
            counts[e] += 1;
            tmp_idx[t * k_exp + j] = @intCast(e);
            tmp_w[t * k_exp + j] = top_val[j];
        }
    }
    offsets[0] = 0;
    for (0..n_exp) |e| {
        offsets[e + 1] = offsets[e] + counts[e];
        counts[e] = 0;
    }
    for (0..nt) |t| {
        for (0..k_exp) |j| {
            const e = tmp_idx[t * k_exp + j];
            const slot = offsets[e] + counts[e];
            counts[e] += 1;
            toks[slot] = @intCast(t);
            weights[slot] = tmp_w[t * k_exp + j];
        }
    }
}

pub fn forwardMoE(sc: MoEScratch, moe: *const MoEFfn, ffn_norm: []const f32, post_ffn_norm: ?[]const f32, nt: usize) void {
    const dim = sc.dim;
    const ffn_dim = sc.ffn_dim;
    const n_exp = sc.n_exp;
    const k_exp = @min(sc.k_exp, n_exp);

    // 1. Normalize input x into xn
    const router_kind = quant.actKind(moe.router.typ);
    matmul_mod.fusedNorm(sc.pool, sc.xn, nt, sc.x.ptr, dim, sc.eps, ffn_norm, router_kind);

    // 2. Compute router logits: [nt][n_exp]
    matmul_mod.matmul(sc.pool, &.{.{ .w = &moe.router, .out = sc.router_logits.ptr, .stride = n_exp }}, sc.xn);

    // Clear moe_out buffer for the batch
    @memset(sc.moe_out[0 .. nt * dim], 0);

    if (k_exp > max_active_experts) return;

    // 3. Group token-expert assignments into CSR buckets by expert
    buildMoEBuckets(
        sc.router_logits,
        nt,
        n_exp,
        k_exp,
        sc.expert_weights_scale,
        sc.norm_topk_prob,
        sc.moe_counts,
        sc.moe_offsets,
        sc.moe_tmp_idx,
        sc.moe_tmp_w,
        sc.moe_toks,
        sc.moe_weights,
    );

    // 4. Evaluate active experts across all assigned tokens in one batch per expert
    for (0..n_exp) |exp_idx| {
        const lo: usize = sc.moe_offsets[exp_idx];
        const hi: usize = sc.moe_offsets[exp_idx + 1];
        const cnt = hi - lo;
        if (cnt == 0) continue;

        const exp = &moe.experts[exp_idx];
        const k_gate = quant.actKind(exp.w_gate.typ);
        const k_up = quant.actKind(exp.w_up.typ);
        sc.xn.prepare(k_gate, sc.pool);
        sc.xn.prepare(k_up, sc.pool);

        const rc = matmul_mod.rowsChunk(ffn_dim, sc.pool.nth);
        if (cnt == 1) {
            const tok: usize = @intCast(sc.moe_toks[lo]);
            var fj: matmul_mod.FfnJob = .{
                .gate = &exp.w_gate,
                .up = &exp.w_up,
                .act = sc.xn,
                .out = sc.hb.f,
                .ntok = 1,
                .tok_offset = tok,
                .rows_chunk = rc,
                .gelu = sc.gelu,
                .chunks = .init((ffn_dim + rc - 1) / rc, 1),
            };
            sc.pool.run(&fj, matmul_mod.ffnWorker);
            sc.hb.resetDim(ffn_dim, 1);
            matmul_mod.matmul(sc.pool, &.{.{ .w = &exp.w_down, .out = sc.tmp.ptr, .stride = dim, .accumulate = false }}, sc.hb);
            matmul_mod.addScaled(sc.moe_out[tok * dim ..][0..dim], sc.tmp[0..dim], sc.moe_weights[lo]);
        } else {
            sc.moe_act.gatherFrom(sc.xn, sc.moe_toks[lo..hi], k_gate, k_up);
            var fj: matmul_mod.FfnJob = .{
                .gate = &exp.w_gate,
                .up = &exp.w_up,
                .act = sc.moe_act,
                .out = sc.hb.f,
                .ntok = cnt,
                .tok_offset = 0,
                .rows_chunk = rc,
                .gelu = sc.gelu,
                .chunks = .init((ffn_dim + rc - 1) / rc, 1),
            };
            sc.pool.run(&fj, matmul_mod.ffnWorker);
            sc.hb.resetDim(ffn_dim, cnt);
            matmul_mod.matmul(sc.pool, &.{.{ .w = &exp.w_down, .out = sc.tmp.ptr, .stride = dim, .accumulate = false }}, sc.hb);
            for (0..cnt) |mi| {
                const tok: usize = @intCast(sc.moe_toks[lo + mi]);
                matmul_mod.addScaled(sc.moe_out[tok * dim ..][0..dim], sc.tmp[mi * dim ..][0..dim], sc.moe_weights[lo + mi]);
            }
        }
    }

    // 5. Optional shared expert batched across all nt tokens
    if (moe.shared) |*sh| {
        sc.xn.prepare(quant.actKind(sh.w_gate.typ), sc.pool);
        sc.xn.prepare(quant.actKind(sh.w_up.typ), sc.pool);
        const sh_ffn = sh.w_gate.rows;
        const rc = matmul_mod.rowsChunk(sh_ffn, sc.pool.nth);
        var fj: matmul_mod.FfnJob = .{
            .gate = &sh.w_gate,
            .up = &sh.w_up,
            .act = sc.xn,
            .out = sc.hb.f,
            .ntok = nt,
            .tok_offset = 0,
            .rows_chunk = rc,
            .gelu = sc.gelu,
            .chunks = .init((sh_ffn + rc - 1) / rc, 1),
        };
        sc.pool.run(&fj, matmul_mod.ffnWorker);
        sc.hb.resetDim(sh.w_down.cols, nt);
        if (moe.shared_gate) |sg| {
            matmul_mod.matmul(sc.pool, &.{.{ .w = &sh.w_down, .out = sc.tmp.ptr, .stride = dim, .accumulate = false }}, sc.hb);
            for (0..nt) |t| {
                const x_tok = sc.xn.f[t * dim ..][0..dim];
                var dot: V8f = @splat(0);
                var d: usize = 0;
                while (d + 8 <= dim) : (d += 8) {
                    dot = @mulAdd(V8f, x_tok[d..][0..8].*, sg[d..][0..8].*, dot);
                }
                var sum = @reduce(.Add, dot);
                while (d < dim) : (d += 1) sum += x_tok[d] * sg[d];
                const gate_w = 1.0 / (1.0 + @exp(-sum));
                matmul_mod.addScaled(sc.moe_out[t * dim ..][0..dim], sc.tmp[t * dim ..][0..dim], gate_w);
            }
        } else {
            matmul_mod.matmul(sc.pool, &.{.{ .w = &sh.w_down, .out = sc.moe_out.ptr, .stride = dim, .accumulate = true }}, sc.hb);
        }
    }

    // 6. Add MoE output into residual stream x
    const MoeResCtx = struct {
        x: []f32,
        moe_out: []const f32,
        tmp: []f32,
        post_norm: ?[]const f32,
        dim: usize,
        eps: f32,
        fn work(ctx: *@This(), t: usize) void {
            const d_dim = ctx.dim;
            const x_tok = ctx.x[t * d_dim ..][0..d_dim];
            const moe_tok = ctx.moe_out[t * d_dim ..][0..d_dim];
            if (ctx.post_norm) |w| {
                const tmp_tok = ctx.tmp[t * d_dim ..][0..d_dim];
                matmul_mod.rmsnorm(tmp_tok, moe_tok, w, ctx.eps);
                var d: usize = 0;
                while (d + 8 <= d_dim) : (d += 8) {
                    const tv: V8f = tmp_tok[d..][0..8].*;
                    const xv: V8f = x_tok[d..][0..8].*;
                    x_tok[d..][0..8].* = xv + tv;
                }
                while (d < d_dim) : (d += 1) x_tok[d] += tmp_tok[d];
            } else {
                var d: usize = 0;
                while (d + 8 <= d_dim) : (d += 8) {
                    const mv: V8f = moe_tok[d..][0..8].*;
                    const xv: V8f = x_tok[d..][0..8].*;
                    x_tok[d..][0..8].* = xv + mv;
                }
                while (d < d_dim) : (d += 1) x_tok[d] += moe_tok[d];
            }
        }
    };
    var res_ctx: MoeResCtx = .{
        .x = sc.x,
        .moe_out = sc.moe_out,
        .tmp = sc.tmp,
        .post_norm = post_ffn_norm,
        .dim = dim,
        .eps = sc.eps,
    };
    matmul_mod.parTokens(sc.pool, nt, &res_ctx, MoeResCtx.work);
}

test "Act.gatherFrom preserves pre-quantized rows and buildMoEBuckets groups tokens by expert" {
    const gpa = std.testing.allocator;

    var src = try Act.init(gpa, 256, 4);
    defer src.deinit(gpa);
    var dst = try Act.init(gpa, 256, 4);
    defer dst.deinit(gpa);

    src.reset(4);
    for (0..4) |t| {
        const val: f32 = @floatFromInt(t + 1);
        @memset(src.f[t * 256 ..][0..256], val);
    }
    src.quantRows(.q8k, 0, 4);
    src.have_q8k = true;

    const subset = [_]u32{ 3, 1 };
    dst.gatherFrom(&src, &subset, .q8k, .q8k);
    try std.testing.expectEqual(@as(usize, 2), dst.ntok);
    try std.testing.expect(dst.have_q8k);
    try std.testing.expect(!dst.have_q8b);
    try std.testing.expectEqualDeep(src.q8k[3], dst.q8k[0]);
    try std.testing.expectEqualDeep(src.q8k[1], dst.q8k[1]);

    // 3 tokens, 4 experts, top-2 routing
    // tok 0 -> exp 2, 0; tok 1 -> exp 0, 3; tok 2 -> exp 2, 1
    const router_logits = [_]f32{
        2.0, -5.0, 4.0, -5.0, // tok 0: top2 = (2, 0)
        3.0, -5.0, -5.0, 1.0, // tok 1: top2 = (0, 3)
        -5.0, 1.5, 2.5, -5.0, // tok 2: top2 = (2, 1)
    };
    var counts: [4]u32 = undefined;
    var offsets: [5]u32 = undefined;
    var toks: [6]u32 = undefined;
    var weights: [6]f32 = undefined;
    var tmp_idx: [6]u32 = undefined;
    var tmp_w: [6]f32 = undefined;
    buildMoEBuckets(&router_logits, 3, 4, 2, 1.0, true, &counts, &offsets, &tmp_idx, &tmp_w, &toks, &weights);

    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3, 5, 6 }, &offsets);
    // Expert 0 has tokens {0, 1}; Expert 1 has {2}; Expert 2 has {0, 2}; Expert 3 has {1}.
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, toks[offsets[0]..offsets[1]]);
    try std.testing.expectEqualSlices(u32, &.{2}, toks[offsets[1]..offsets[2]]);
    try std.testing.expectEqualSlices(u32, &.{ 0, 2 }, toks[offsets[2]..offsets[3]]);
    try std.testing.expectEqualSlices(u32, &.{1}, toks[offsets[3]..offsets[4]]);
}
