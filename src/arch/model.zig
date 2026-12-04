//! Backend-agnostic transformer forward orchestration (`forwardBatchWith`) and `State`.
//!
//! Zero direct dependency on CPU SIMD, `repack`, `quant`, or `pool.zig`: execution
//! goes through the comptime-verified `Backend` contract (`backend/iface.zig`).

const std = @import("std");
const config_mod = @import("../core/config.zig");
const tensor_mod = @import("../core/tensor.zig");
const trace = @import("../core/trace.zig");
pub const loader_mod = @import("loader.zig");
const iface = @import("../backend/iface.zig");
const cpu_backend_mod = @import("../backend/cpu/backend.zig");
pub const cpu_weights_mod = @import("../backend/cpu/weights.zig");
const vk_backend = @import("../backend/vulkan/backend.zig");

const Allocator = std.mem.Allocator;

pub const CpuBackend = cpu_backend_mod.CpuBackend;
pub const vulkan_enabled = vk_backend.enabled;
pub const Pool = cpu_backend_mod.Pool;
pub const defaultThreads = cpu_backend_mod.defaultThreads;

pub const Arch = config_mod.Arch;
pub const CacheType = cpu_backend_mod.CacheType;
pub const max_layers = config_mod.max_layers;
pub const max_active_experts = config_mod.max_active_experts;
pub const Config = config_mod.Config;
pub const LoadOptions = config_mod.LoadOptions;

pub const RawTensor = tensor_mod.RawTensor;
pub const ModelDesc = loader_mod.ModelDesc;
pub const CpuWeights = cpu_weights_mod.CpuWeights;

pub const Tensor = cpu_backend_mod.Tensor;
pub const Act = cpu_backend_mod.Act;
pub const MatOut = cpu_backend_mod.MatOut;
pub const FfnJob = cpu_backend_mod.FfnJob;
pub const max_outs = cpu_backend_mod.max_outs;
pub const V8f = cpu_backend_mod.V8f;

pub const DenseFfn = cpu_weights_mod.DenseFfn;
pub const Expert = cpu_weights_mod.Expert;
pub const MoEFfn = cpu_weights_mod.MoEFfn;
pub const Ffn = cpu_weights_mod.Ffn;

pub const Attention = cpu_weights_mod.Attention;
pub const ShortConv = cpu_weights_mod.ShortConv;
pub const MlaAttention = cpu_weights_mod.MlaAttention;
pub const Layer = cpu_weights_mod.Layer;
pub const Model = cpu_weights_mod.Model;

pub const kv_tile = cpu_backend_mod.kv_tile;
pub const max_q = cpu_backend_mod.max_q;
pub const max_head_dim = cpu_backend_mod.max_head_dim;
pub const max_spec = cpu_backend_mod.max_spec;
pub const max_flash_chunks = cpu_backend_mod.max_flash_chunks;
pub const PartialStats = cpu_backend_mod.PartialStats;
pub const fwhtSimd = cpu_backend_mod.fwhtSimd;
pub const pmmScaleBlock32_q4 = cpu_backend_mod.pmmScaleBlock32_q4;
pub const pmmScaleBlock32_q2 = cpu_backend_mod.pmmScaleBlock32_q2;
pub const quantBlock32 = cpu_backend_mod.quantBlock32;
pub const quantBlock32_q4 = cpu_backend_mod.quantBlock32_q4;
pub const quantBlock32_q2 = cpu_backend_mod.quantBlock32_q2;
pub const attendBlock = cpu_backend_mod.attendBlock;
pub const attendBlockChunk = cpu_backend_mod.attendBlockChunk;

pub const expV = cpu_backend_mod.expV;
pub const siluMulV = cpu_backend_mod.siluMulV;
pub const geluMulV = cpu_backend_mod.geluMulV;
pub const silu_mul = cpu_backend_mod.silu_mul;
pub const gelu_mul = cpu_backend_mod.gelu_mul;
pub const routeTopK = cpu_backend_mod.routeTopK;

pub const ropeFreqs = cpu_backend_mod.ropeFreqs;
pub const ntkAwareBase = cpu_backend_mod.ntkAwareBase;

/// Open a GGUF file as a backend-agnostic `ModelDesc` and prepare CPU weights.
pub fn loadModel(gpa: Allocator, io: std.Io, path: []const u8, pool: *Pool, opts: LoadOptions) !*Model {
    const desc = try ModelDesc.open(gpa, io, path);
    errdefer desc.destroy(gpa);
    return try Model.fromDesc(gpa, desc, pool, opts);
}

pub fn forwardBatchWith(
    comptime B: type,
    ws: *B.Workspace,
    m: *const Model,
    tokens: []const u32,
    n_logits: usize,
    pos0: usize,
    disable_prune: bool,
    trace_filter: trace.Filter,
) void {
    comptime {
        iface.assertBackend(B);
    }

    const c = &m.cfg;
    const nt = tokens.len;

    B.embedTokens(ws, m, tokens);
    trace.emit(trace_filter, null, "embd", pos0, nt, B.sliceX(ws, nt, c.dim));
    B.prepareRope(ws, m, pos0, nt);
    B.preparePle(ws, m, tokens);

    for (m.layers, 0..) |*L, il| {
        B.fusedNormForMixer(ws, m, L, nt);
        trace.emit(trace_filter, il, "attn_norm", pos0, nt, B.sliceXn(ws, nt, c.dim));

        // Without a post-norm the mixer output accumulates straight into x.
        const mix_direct = L.post_mix_norm == null;
        switch (L.mixer) {
            .attention => |*A| B.attentionMixer(ws, m, il, A, nt, pos0, mix_direct, trace_filter),
            .shortconv => |*C| B.shortConv(ws, m, C, nt, mix_direct),
            .mla => |*M| B.mlaMixer(ws, m, il, M, nt, pos0, mix_direct, trace_filter),
        }
        if (L.post_mix_norm) |w| B.addPostNorm(ws, m, w, nt);
        trace.emit(trace_filter, il, "attn_out", pos0, nt, B.sliceX(ws, nt, c.dim));

        switch (L.ffn) {
            .dense => |*d| B.ffnDense(ws, m, il, L, d, pos0, nt, trace_filter),
            .moe => |*moe| B.ffnMoE(ws, m, L, moe, nt),
        }
        trace.emit(trace_filter, il, "ffn_out", pos0, nt, B.sliceX(ws, nt, c.dim));

        B.pleLayer(ws, m, il, L, nt);
        if (L.layer_output_scale) |scale| B.scaleResidual(ws, m, scale, nt);
    }

    if (n_logits > 0) {
        std.debug.assert(n_logits <= tokens.len and n_logits <= max_spec + 1);
        const start = tokens.len - n_logits;
        B.lmHead(ws, m, start, n_logits, disable_prune);
        trace.emit(trace_filter, null, "logits", pos0 + start, n_logits, B.sliceLogits(ws, n_logits, c.vocab));
    }
}

fn forwardBatchHybrid(
    s: *State,
    tokens: []const u32,
    n_logits: usize,
) !void {
    if (!vk_backend.enabled) unreachable;
    const vk_ws = s.vk_ws.ptr.?;
    const m = s.model;
    const c = &m.cfg;
    const nt = tokens.len;
    const pos0 = s.pos;

    CpuBackend.embedTokens(&s.ws, m, tokens);
    trace.emit(s.trace_filter, null, "embd", pos0, nt, CpuBackend.sliceX(&s.ws, nt, c.dim));
    CpuBackend.prepareRope(&s.ws, m, pos0, nt);
    CpuBackend.preparePle(&s.ws, m, tokens);

    const cs_swa = if (m.inv_freq_swa.len > 0) s.ws.rope_cs_swa[0 .. nt * c.effectiveNRotSwa()] else &.{};
    try vk_ws.uploadRope(s.ws.rope_cs[0 .. nt * c.n_rot], cs_swa);

    var x_on_gpu = false;
    var gpu_batch_open = false;
    errdefer if (gpu_batch_open) {
        vk_ws.endBatch() catch {};
    };

    for (m.layers, 0..) |*L, il| {
        if (m.isGpuLayer(il)) {
            if (!x_on_gpu) {
                if (gpu_batch_open) {
                    try vk_ws.endBatch();
                    gpu_batch_open = false;
                }
                try vk_ws.uploadX(s.ws.x[0 .. nt * c.dim]);
                x_on_gpu = true;
            }
            if (!gpu_batch_open) {
                try vk_ws.beginBatch();
                gpu_batch_open = true;
            }
            try vk_ws.recordLayer(c, il, nt, pos0, s.trace_filter);
        } else {
            if (gpu_batch_open) {
                try vk_ws.endBatch();
                gpu_batch_open = false;
            }
            if (x_on_gpu) {
                try vk_ws.downloadX(s.ws.x[0 .. nt * c.dim]);
                x_on_gpu = false;
            }

            CpuBackend.fusedNormForMixer(&s.ws, m, L, nt);
            trace.emit(s.trace_filter, il, "attn_norm", pos0, nt, CpuBackend.sliceXn(&s.ws, nt, c.dim));
            const mix_direct = L.post_mix_norm == null;
            switch (L.mixer) {
                .attention => |*A| CpuBackend.attentionMixer(&s.ws, m, il, A, nt, pos0, mix_direct, s.trace_filter),
                .shortconv => |*C| CpuBackend.shortConv(&s.ws, m, C, nt, mix_direct),
                .mla => |*M| CpuBackend.mlaMixer(&s.ws, m, il, M, nt, pos0, mix_direct, s.trace_filter),
            }
            if (L.post_mix_norm) |w| CpuBackend.addPostNorm(&s.ws, m, w, nt);
            trace.emit(s.trace_filter, il, "attn_out", pos0, nt, CpuBackend.sliceX(&s.ws, nt, c.dim));

            switch (L.ffn) {
                .dense => |*d| CpuBackend.ffnDense(&s.ws, m, il, L, d, pos0, nt, s.trace_filter),
                .moe => |*moe| CpuBackend.ffnMoE(&s.ws, m, L, moe, nt),
            }
            trace.emit(s.trace_filter, il, "ffn_out", pos0, nt, CpuBackend.sliceX(&s.ws, nt, c.dim));

            CpuBackend.pleLayer(&s.ws, m, il, L, nt);
            if (L.layer_output_scale) |scale| CpuBackend.scaleResidual(&s.ws, m, scale, nt);
        }
    }

    if (gpu_batch_open) {
        try vk_ws.endBatch();
        gpu_batch_open = false;
    }
    if (x_on_gpu) {
        try vk_ws.downloadX(s.ws.x[0 .. nt * c.dim]);
    }

    if (n_logits > 0) {
        std.debug.assert(n_logits <= tokens.len and n_logits <= max_spec + 1);
        const start = tokens.len - n_logits;
        CpuBackend.lmHead(&s.ws, m, start, n_logits, s.disable_prune);
        trace.emit(s.trace_filter, null, "logits", pos0 + start, n_logits, CpuBackend.sliceLogits(&s.ws, n_logits, c.vocab));
    }
}

pub const State = struct {
    model: *const Model,
    ws: CpuBackend.Workspace,
    vk_ws: vk_backend.OptionalWorkspace = .{},
    ctx: usize,
    bmax: usize,
    /// Tokens currently held in the KV cache.
    pos: usize = 0,
    cache_type: CacheType,
    disable_prune: bool = false,
    trace_filter: trace.Filter = .off,

    pub fn init(gpa: Allocator, model: *const Model, pool: *Pool, ctx: usize, bmax: usize, cache_type: CacheType) !State {
        var ws = try CpuBackend.Workspace.init(gpa, model, pool, ctx, bmax, cache_type);
        errdefer ws.deinit();

        var vk_ws: vk_backend.OptionalWorkspace = .{};
        if (vk_backend.enabled) {
            if (model.vk_weights.ptr) |vw| {
                vk_ws.ptr = try vk_backend.VulkanWorkspace.create(gpa, vw, &model.cfg, model.n_attn_layers, ctx, ws.bmax);
            }
        }

        return .{
            .model = model,
            .ws = ws,
            .vk_ws = vk_ws,
            .ctx = ws.ctx,
            .bmax = ws.bmax,
            .pos = 0,
            .cache_type = cache_type,
            .disable_prune = false,
            .trace_filter = .off,
        };
    }

    pub fn deinit(s: *State) void {
        s.vk_ws.deinit();
        s.ws.deinit();
    }

    /// Forget the context (KV cache positions and convolution state).
    pub fn reset(s: *State) void {
        s.pos = 0;
        CpuBackend.reset(&s.ws);
    }

    /// Rewind KV cache position and convolution state after speculative rejection.
    pub fn rewind(s: *State, kept: usize, batch_len: usize) void {
        std.debug.assert(kept <= batch_len);
        std.debug.assert(batch_len - kept <= s.pos);
        std.debug.assert(s.model.n_conv_layers == 0 or batch_len <= max_spec + 1);
        s.pos -= (batch_len - kept);
        CpuBackend.rewind(&s.ws, s.model, kept, batch_len);
    }

    /// Short-conv state after the first `t` tokens of the last forward batch.
    pub fn convCheckpointState(s: *const State, t: usize) []const f32 {
        return CpuBackend.convCheckpointState(&s.ws, t);
    }

    /// Keep only the first `pos` cached tokens.
    pub fn truncate(s: *State, pos: usize, conv: []const f32) void {
        std.debug.assert(pos <= s.pos);
        s.pos = pos;
        CpuBackend.truncate(&s.ws, conv);
    }

    /// Start of one (attention layer, kv head) region in k_cache.
    pub inline fn cacheIndex(s: *const State, slot: usize, kh: usize) usize {
        return s.ws.cacheIndex(slot, kh);
    }

    /// Start of one (attention layer, kv head) region in v_cache.
    pub inline fn vCacheIndex(s: *const State, slot: usize, kh: usize) usize {
        return s.ws.vCacheIndex(slot, kh);
    }

    pub fn kvCacheBytes(s: *const State) usize {
        return s.ws.k_cache.len + s.ws.v_cache.len;
    }

    fn forwardBatch(s: *State, tokens: []const u32, n_logits: usize) !void {
        if (s.vk_ws.hasGpu()) {
            try forwardBatchHybrid(s, tokens, n_logits);
        } else {
            forwardBatchWith(CpuBackend, &s.ws, s.model, tokens, n_logits, s.pos, s.disable_prune, s.trace_filter);
        }
        s.pos += tokens.len;
    }

    /// Append tokens to the context and return logits for the last `n_logits` tokens.
    pub fn forwardN(s: *State, tokens: []const u32, n_logits: usize) ![]f32 {
        if (tokens.len == 0) {
            if (n_logits > 0) return error.TooManyLogits;
            return CpuBackend.logitsMut(&s.ws, 0, s.model.cfg.vocab);
        }
        for (tokens) |tok| if (tok >= s.model.cfg.vocab) return error.InvalidToken;
        if (s.pos + tokens.len > s.ctx) return error.ContextFull;
        if (n_logits > max_spec + 1 or n_logits > tokens.len) return error.TooManyLogits;
        if (tokens.len <= s.bmax) {
            try s.forwardBatch(tokens, n_logits);
            return CpuBackend.logitsMut(&s.ws, n_logits, s.model.cfg.vocab);
        }
        const no_logits_len = tokens.len - n_logits;
        var i: usize = 0;
        while (i < no_logits_len) {
            const n = @min(s.bmax, no_logits_len - i);
            try s.forwardBatch(tokens[i..][0..n], 0);
            i += n;
        }
        if (n_logits > 0) {
            try s.forwardBatch(tokens[no_logits_len..], n_logits);
        }
        return CpuBackend.logitsMut(&s.ws, n_logits, s.model.cfg.vocab);
    }

    /// Append tokens to the context and return logits of the last one.
    pub fn forward(s: *State, tokens: []const u32) ![]f32 {
        return s.forwardN(tokens, 1);
    }
};

test "State.forwardN matches sequential forward across attention and Gemma4 V-norm/RoPE" {
    const rope_mod = @import("../backend/cpu/rope.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const dim: usize = 32;
    const n_heads: usize = 2;
    const n_kv: usize = 1;
    const hd: usize = 16;
    const q_dim: usize = n_heads * hd;
    const kv_dim: usize = n_kv * hd;
    const ffn_dim: usize = 32;
    const vocab: usize = 32;

    var embd_w: [vocab * dim]f32 = undefined;
    var out_w: [vocab * dim]f32 = undefined;
    var wq_w: [q_dim * dim]f32 = undefined;
    var wk_w: [kv_dim * dim]f32 = undefined;
    var wv_w: [kv_dim * dim]f32 = undefined;
    var wo_w: [dim * q_dim]f32 = undefined;
    var wg_w: [ffn_dim * dim]f32 = undefined;
    var wu_w: [ffn_dim * dim]f32 = undefined;
    var wd_w: [dim * ffn_dim]f32 = undefined;

    for (&embd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.3;
    for (&out_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.2;
    for (&wq_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.2;
    for (&wk_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.2;
    for (&wv_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.19) * 0.2;
    for (&wo_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.23) * 0.2;
    for (&wg_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.29) * 0.2;
    for (&wu_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.31) * 0.2;
    for (&wd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.2;

    var ones32: [dim]f32 = @splat(1.0);
    var norm16: [hd]f32 = undefined;
    for (&norm16, 0..) |*v, i| v.* = 0.8 + 0.02 * @as(f32, @floatFromInt(i));

    const mk = struct {
        fn t(buf: []const f32, r: usize, c: usize) Tensor {
            return .{ .typ = .f32, .data = @ptrCast(buf.ptr), .rows = r, .cols = c, .row_bytes = c * @sizeOf(f32), .x8 = false };
        }
    }.t;

    for ([_]Arch{ .llama, .gemma4 }) |arch| {
        var inv_freq: [8]f32 = undefined;
        if (arch == .gemma4) {
            rope_mod.ropeFreqsDim(10000.0, 1.0, null, hd, &inv_freq);
        } else {
            rope_mod.ropeFreqs(10000.0, 1.0, null, &inv_freq);
        }
        var layers = [_]Layer{.{
            .attn_norm = &ones32,
            .ffn_norm = &ones32,
            .post_mix_norm = if (arch == .gemma4) &ones32 else null,
            .post_ffn_norm = if (arch == .gemma4) &ones32 else null,
            .mixer = .{ .attention = .{
                .wq = mk(&wq_w, q_dim, dim),
                .wk = mk(&wk_w, kv_dim, dim),
                .wv = mk(&wv_w, kv_dim, dim),
                .wo = mk(&wo_w, dim, q_dim),
                .q_norm = if (arch == .gemma4) &norm16 else null,
                .k_norm = if (arch == .gemma4) &norm16 else null,
                .n_kv_heads = n_kv,
                .kv_slot = 0,
                .head_dim = hd,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                .n_rot = hd,
                .v_norm = (arch == .gemma4),
            } },
            .ffn = .{ .dense = .{
                .w_gate = mk(&wg_w, ffn_dim, dim),
                .w_up = mk(&wu_w, ffn_dim, dim),
                .w_down = mk(&wd_w, dim, ffn_dim),
            } },
        }};
        const model: Model = .{
            .file = undefined,
            .cfg = .{
                .arch = arch,
                .dim = dim,
                .n_layers = 1,
                .n_heads = n_heads,
                .n_kv_heads = n_kv,
                .head_dim = hd,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
                .ffn_dim = ffn_dim,
                .vocab = vocab,
                .eps = 1e-5,
                .rope_base = 10000.0,
                .rope_scale = 1.0,
                .n_rot = hd,
                .rope_neox = true,
                .ctx_train = 64,
                .key_length_swa = hd,
                .n_rot_swa = hd,
                .rope_freq_dim = hd,
                .v_norm = (arch == .gemma4),
                .final_logit_softcapping = if (arch == .gemma4) 30.0 else 0,
                .gelu = (arch == .gemma4),
            },
            .embd = mk(&embd_w, vocab, dim),
            .output = mk(&out_w, vocab, dim),
            .out_norm = &ones32,
            .layers = &layers,
            .inv_freq = &inv_freq,
            .n_attn_layers = 1,
            .n_conv_layers = 0,
        };

        var st_batch = try State.init(gpa, &model, pool, 64, 16, .f16);
        defer st_batch.deinit();
        var st_seq = try State.init(gpa, &model, pool, 64, 16, .f16);
        defer st_seq.deinit();

        const empty = try st_batch.forwardN(&.{}, 0);
        try std.testing.expectEqual(@as(usize, 0), empty.len);

        const toks = [_]u32{ 1, 5, 3, 7 };
        const batch_logits = try st_batch.forwardN(&toks, toks.len);
        for (toks, 0..) |tok, idx| {
            const seq_logits = try st_seq.forward(&.{tok});
            for (seq_logits, batch_logits[idx * vocab ..][0..vocab]) |a, b| {
                try std.testing.expectApproxEqAbs(a, b, 1e-4);
            }
        }
    }
}

test "State shortConv forwardN, rewind, and convCheckpointState/truncate stay consistent" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 1, false);
    defer pool.destroy(gpa);

    const dim: usize = 16;
    const hd: usize = 8;
    const ffn_dim: usize = 16;
    const vocab: usize = 16;
    const taps: usize = 4;

    var embd_w: [vocab * dim]f32 = undefined;
    var out_w: [vocab * dim]f32 = undefined;
    var in_proj_w: [3 * dim * dim]f32 = undefined;
    var out_proj_w: [dim * dim]f32 = undefined;
    var kernel_w: [taps * dim]f32 = undefined;
    var wg_w: [ffn_dim * dim]f32 = undefined;
    var wu_w: [ffn_dim * dim]f32 = undefined;
    var wd_w: [dim * ffn_dim]f32 = undefined;

    for (&embd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.3;
    for (&out_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.09) * 0.2;
    for (&in_proj_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.07) * 0.2;
    for (&out_proj_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.2;
    for (&kernel_w, 0..) |*v, i| v.* = 0.2 + @sin(@as(f32, @floatFromInt(i)) * 0.15) * 0.15;
    for (&wg_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.17) * 0.2;
    for (&wu_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.21) * 0.2;
    for (&wd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.25) * 0.2;

    var ones16: [dim]f32 = @splat(1.0);
    var inv_freq: [4]f32 = undefined;
    ropeFreqs(10000.0, 1.0, null, &inv_freq);

    const mk = struct {
        fn t(buf: []const f32, r: usize, c: usize) Tensor {
            return .{ .typ = .f32, .data = @ptrCast(buf.ptr), .rows = r, .cols = c, .row_bytes = c * @sizeOf(f32), .x8 = false };
        }
    }.t;

    var layers = [_]Layer{.{
        .attn_norm = &ones16,
        .ffn_norm = &ones16,
        .mixer = .{ .shortconv = .{
            .in_proj = mk(&in_proj_w, 3 * dim, dim),
            .out_proj = mk(&out_proj_w, dim, dim),
            .kernel = &kernel_w,
            .slot = 0,
        } },
        .ffn = .{ .dense = .{
            .w_gate = mk(&wg_w, ffn_dim, dim),
            .w_up = mk(&wu_w, ffn_dim, dim),
            .w_down = mk(&wd_w, dim, ffn_dim),
        } },
    }};
    const model: Model = .{
        .file = undefined,
        .cfg = .{
            .arch = .lfm2,
            .dim = dim,
            .n_layers = 1,
            .n_heads = 2,
            .n_kv_heads = 1,
            .head_dim = hd,
            .q_dim = dim,
            .kv_dim = hd,
            .ffn_dim = ffn_dim,
            .vocab = vocab,
            .eps = 1e-5,
            .rope_base = 10000.0,
            .rope_scale = 1.0,
            .n_rot = hd,
            .rope_neox = true,
            .ctx_train = 32,
            .key_length_swa = hd,
            .conv_kernel = taps,
        },
        .embd = mk(&embd_w, vocab, dim),
        .output = mk(&out_w, vocab, dim),
        .out_norm = &ones16,
        .layers = &layers,
        .inv_freq = &inv_freq,
        .n_attn_layers = 0,
        .n_conv_layers = 1,
    };

    var st_batch = try State.init(gpa, &model, pool, 32, 16, .f16);
    defer st_batch.deinit();
    var st_seq = try State.init(gpa, &model, pool, 32, 16, .f16);
    defer st_seq.deinit();

    const toks = [_]u32{ 2, 4, 6, 8 };
    const b_raw = try st_batch.forwardN(&toks, toks.len);
    const batch_logits = try gpa.dupe(f32, b_raw);
    defer gpa.free(batch_logits);

    for (toks, 0..) |tok, idx| {
        const s_logits = try st_seq.forward(&.{tok});
        for (s_logits, batch_logits[idx * vocab ..][0..vocab]) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }

    // Rewind back to kept=2 tokens (pos=2) and re-run [6, 8]; must match steps 2..3
    const snap2 = try gpa.dupe(f32, st_batch.convCheckpointState(2));
    defer gpa.free(snap2);
    st_batch.rewind(2, 4);
    try std.testing.expectEqual(@as(usize, 2), st_batch.pos);
    const replay_logits = try st_batch.forwardN(&.{ 6, 8 }, 2);
    for (replay_logits, batch_logits[2 * vocab ..][0 .. 2 * vocab]) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-4);
    }

    // Truncate back to pos=2 via saved checkpoint and re-run token 6
    st_batch.truncate(2, snap2);
    try std.testing.expectEqual(@as(usize, 2), st_batch.pos);
    const tok6_logits = try st_batch.forward(&.{6});
    for (tok6_logits, batch_logits[2 * vocab ..][0..vocab]) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-4);
    }
}

test "ScalarRef forwardDenseStep matches synthetic 2-layer Model.State.forward" {
    const scalar_ref = @import("../backend/ref/scalar.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const dim: usize = 32;
    const n_heads: usize = 2;
    const n_kv: usize = 1;
    const hd: usize = 16;
    const q_dim: usize = n_heads * hd;
    const kv_dim: usize = n_kv * hd;
    const ffn_dim: usize = 64;
    const vocab: usize = 32;
    const n_layers: usize = 2;

    var embd_w: [vocab * dim]f32 = undefined;
    var out_w: [vocab * dim]f32 = undefined;
    var wq_w: [n_layers][q_dim * dim]f32 = undefined;
    var wk_w: [n_layers][kv_dim * dim]f32 = undefined;
    var wv_w: [n_layers][kv_dim * dim]f32 = undefined;
    var wo_w: [n_layers][dim * q_dim]f32 = undefined;
    var wg_w: [n_layers][ffn_dim * dim]f32 = undefined;
    var wu_w: [n_layers][ffn_dim * dim]f32 = undefined;
    var wd_w: [n_layers][dim * ffn_dim]f32 = undefined;

    for (&embd_w, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.11) * 0.3;
    for (&out_w, 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.07) * 0.2;
    for (0..n_layers) |l| {
        const off = @as(f32, @floatFromInt(l + 1));
        for (&wq_w[l], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.13 + off) * 0.2;
        for (&wk_w[l], 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.17 + off) * 0.2;
        for (&wv_w[l], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.19 + off) * 0.2;
        for (&wo_w[l], 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.23 + off) * 0.2;
        for (&wg_w[l], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.29 + off) * 0.2;
        for (&wu_w[l], 0..) |*v, i| v.* = @cos(@as(f32, @floatFromInt(i)) * 0.31 + off) * 0.2;
        for (&wd_w[l], 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37 + off) * 0.2;
    }

    var ones32: [dim]f32 = @splat(1.0);
    var inv_freq: [hd / 2]f32 = undefined;
    ropeFreqs(10000.0, 1.0, null, &inv_freq);

    const mk = struct {
        fn t(buf: []const f32, r: usize, c: usize) Tensor {
            return .{ .typ = .f32, .data = @ptrCast(buf.ptr), .rows = r, .cols = c, .row_bytes = c * @sizeOf(f32), .x8 = false };
        }
    }.t;

    var layers: [n_layers]Layer = undefined;
    for (0..n_layers) |l| {
        layers[l] = .{
            .attn_norm = &ones32,
            .ffn_norm = &ones32,
            .mixer = .{ .attention = .{
                .wq = mk(&wq_w[l], q_dim, dim),
                .wk = mk(&wk_w[l], kv_dim, dim),
                .wv = mk(&wv_w[l], kv_dim, dim),
                .wo = mk(&wo_w[l], dim, q_dim),
                .n_kv_heads = n_kv,
                .kv_slot = l,
                .head_dim = hd,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                .n_rot = hd,
                .v_norm = false,
            } },
            .ffn = .{ .dense = .{
                .w_gate = mk(&wg_w[l], ffn_dim, dim),
                .w_up = mk(&wu_w[l], ffn_dim, dim),
                .w_down = mk(&wd_w[l], dim, ffn_dim),
            } },
        };
    }

    const model: Model = .{
        .file = undefined,
        .cfg = .{
            .arch = .llama,
            .dim = dim,
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv,
            .head_dim = hd,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .ffn_dim = ffn_dim,
            .vocab = vocab,
            .eps = 1e-5,
            .rope_base = 10000.0,
            .rope_scale = 1.0,
            .n_rot = hd,
            .rope_neox = true,
            .ctx_train = 64,
            .key_length_swa = hd,
            .n_rot_swa = hd,
        },
        .embd = mk(&embd_w, vocab, dim),
        .output = mk(&out_w, vocab, dim),
        .out_norm = &ones32,
        .layers = &layers,
        .inv_freq = &inv_freq,
        .n_attn_layers = n_layers,
        .n_conv_layers = 0,
    };

    var st = try State.init(gpa, &model, pool, 64, 16, .f16);
    defer st.deinit();

    const toks = [_]u32{ 2, 9, 14, 5 };
    const got_logits = try st.forward(&toks);
    var ref_logits: [vocab]f32 = undefined;
    try scalar_ref.forwardDenseStep(gpa, &model, &toks, &ref_logits);

    var max_diff: f32 = 0.0;
    var best_got: usize = 0;
    var best_ref: usize = 0;
    for (0..vocab) |i| {
        const diff = @abs(got_logits[i] - ref_logits[i]);
        if (diff > max_diff) max_diff = diff;
        if (got_logits[i] > got_logits[best_got]) best_got = i;
        if (ref_logits[i] > ref_logits[best_ref]) best_ref = i;
    }
    try std.testing.expect(max_diff < 5e-3);
    try std.testing.expectEqual(best_ref, best_got);

    // Verify forwardModelDesc over RawTensor produces identical logits to forwardDenseStep
    const mkRaw = struct {
        fn t(buf: []const f32, r: usize, col_count: usize) RawTensor {
            return .{ .typ = .f32, .data = @ptrCast(buf.ptr), .rows = r, .cols = col_count, .row_bytes = col_count * @sizeOf(f32) };
        }
    }.t;
    var raw_layers: [n_layers]loader_mod.RawLayer = undefined;
    for (0..n_layers) |l| {
        raw_layers[l] = .{
            .attn_norm = &ones32,
            .ffn_norm = &ones32,
            .mixer = .{ .attention = .{
                .wq = mkRaw(&wq_w[l], q_dim, dim),
                .wk = mkRaw(&wk_w[l], kv_dim, dim),
                .wv = mkRaw(&wv_w[l], kv_dim, dim),
                .wo = mkRaw(&wo_w[l], dim, q_dim),
                .n_kv_heads = n_kv,
                .kv_slot = l,
                .head_dim = hd,
                .q_dim = q_dim,
                .kv_dim = kv_dim,
                .attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                .n_rot = hd,
                .v_norm = false,
            } },
            .ffn = .{ .dense = .{
                .w_gate = mkRaw(&wg_w[l], ffn_dim, dim),
                .w_up = mkRaw(&wu_w[l], ffn_dim, dim),
                .w_down = mkRaw(&wd_w[l], dim, ffn_dim),
            } },
        };
    }
    const desc: ModelDesc = .{
        .file = undefined,
        .cfg = model.cfg,
        .embd = mkRaw(&embd_w, vocab, dim),
        .output = mkRaw(&out_w, vocab, dim),
        .out_norm = &ones32,
        .layers = &raw_layers,
        .inv_freq = &inv_freq,
        .n_attn_layers = n_layers,
        .n_conv_layers = 0,
    };
    var desc_logits: [vocab]f32 = undefined;
    try scalar_ref.forwardModelDesc(gpa, &desc, &toks, &desc_logits);
    for (ref_logits, desc_logits) |a, b| {
        try std.testing.expectEqual(a, b);
    }
}
