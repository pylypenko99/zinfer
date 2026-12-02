//! Transformer runtime state and forward pass (Llama / Qwen2 / Qwen3 / Gemma / LFM2).
//!
//! Weight loading lives in `loader.zig`, matmul/norm/FFN dispatch in `matmul.zig`,
//! MoE routing and expert execution in `moe.zig`, LM-head pruning in `lm_head.zig`,
//! and KV-cache packing in `kv_quant.zig`.
const std = @import("std");
const gguf = @import("gguf.zig");
const quant = @import("quant.zig");
const kv_quant = @import("kv_quant.zig");
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;
const Allocator = std.mem.Allocator;

pub const rope_mod = @import("rope.zig");
pub const config_mod = @import("config.zig");
pub const attention_mod = @import("attention.zig");
pub const ffn_mod = @import("ffn.zig");
pub const matmul_mod = @import("matmul.zig");
pub const lm_head_mod = @import("lm_head.zig");
pub const moe_mod = @import("moe.zig");
pub const loader_mod = @import("loader.zig");

pub const rope = rope_mod;
pub const attention = attention_mod;
pub const ffn = ffn_mod;

pub const Arch = config_mod.Arch;
pub const CacheType = attention.CacheType;
pub const max_layers = config_mod.max_layers;
pub const max_active_experts = config_mod.max_active_experts;
pub const Config = config_mod.Config;
pub const LoadOptions = config_mod.LoadOptions;

pub const Tensor = matmul_mod.Tensor;
pub const Act = matmul_mod.Act;
pub const MatOut = matmul_mod.MatOut;
pub const FfnJob = matmul_mod.FfnJob;
pub const max_outs = matmul_mod.max_outs;
pub const V8f = matmul_mod.V8f;

pub const DenseFfn = moe_mod.DenseFfn;
pub const Expert = moe_mod.Expert;
pub const MoEFfn = moe_mod.MoEFfn;
pub const Ffn = moe_mod.Ffn;

pub const Attention = loader_mod.Attention;
pub const ShortConv = loader_mod.ShortConv;
pub const Layer = loader_mod.Layer;
pub const Model = loader_mod.Model;

// Re-exports from decomposed modules for backwards-compatibility
pub const kv_tile = attention.kv_tile;
pub const max_q = attention.max_q;
pub const max_head_dim = attention.max_head_dim;
pub const max_spec = attention.max_spec;
pub const max_flash_chunks = attention.max_flash_chunks;
pub const PartialStats = attention.PartialStats;
pub const fwhtSimd = attention.fwhtSimd;
pub const pmmScaleBlock32_q4 = attention.pmmScaleBlock32_q4;
pub const pmmScaleBlock32_q2 = attention.pmmScaleBlock32_q2;
pub const quantBlock32 = attention.quantBlock32;
pub const quantBlock32_q4 = attention.quantBlock32_q4;
pub const quantBlock32_q2 = attention.quantBlock32_q2;
pub const attendBlock = attention.attendBlock;
pub const attendBlockChunk = attention.attendBlockChunk;

pub const expV = ffn.expV;
pub const siluMulV = ffn.siluMulV;
pub const geluMulV = ffn.geluMulV;
pub const silu_mul = ffn.silu_mul;
pub const gelu_mul = ffn.gelu_mul;
pub const routeTopK = ffn.routeTopK;

pub const ropeFreqs = rope.ropeFreqs;
pub const ntkAwareBase = rope.ntkAwareBase;

const AttnJob = struct {
    st: *State,
    slot: usize,
    n_kv: usize,
    /// Sliding window length, 0 = full causal attention.
    window: usize,
    w_tiles: usize,
    pos0: usize,
    ntok: usize,
    block_q: usize,
    /// Query blocks per KV head.
    qblocks: usize,
    flash_chunks: usize = 1,
    chunk_tiles: usize = 0,
    tile_start: usize = 0,
    head_dim: usize,
    q_dim: usize,
    attn_scale: f32,
    chunks: Chunks,
};

fn attnWorker(job: *AttnJob, _: usize, _: usize) void {
    const st = job.st;
    const c = &st.model.cfg;
    const hd = job.head_dim;
    const q_dim = job.q_dim;
    const g = c.n_heads / job.n_kv;
    const scale = job.attn_scale;
    const nq_total = job.ntok * g;
    const bq = job.block_q;
    const is_flash = job.flash_chunks > 1;
    const qb_total = job.qblocks * job.flash_chunks;

    while (job.chunks.grab()) |range| for (range[0]..range[1]) |item| {
        const kh: usize = if (is_flash) item / qb_total else item / job.qblocks;
        const rem: usize = if (is_flash) item % qb_total else item % job.qblocks;
        const qb: usize = if (is_flash) rem / job.flash_chunks else rem;
        const c_idx: usize = if (is_flash) rem % job.flash_chunks else 0;

        const first = qb * bq;
        const nq = @min(bq, nq_total - first);
        const kt = st.k_cache.ptr + st.cacheIndex(job.slot, kh);
        const vr = st.v_cache.ptr + st.vCacheIndex(job.slot, kh);

        const t_start = if (is_flash) job.tile_start + c_idx * job.chunk_tiles else 0;
        const t_end = if (is_flash) t_start + job.chunk_tiles else std.math.maxInt(usize);

        switch (nq) {
            inline 1...max_q => |n| {
                var qp: [n][*]const f32 = undefined;
                var lo: [n]usize = undefined;
                var np: [n]usize = undefined;
                var op: [n][*]f32 = undefined;
                inline for (0..n) |i| {
                    // Queries of one KV head ordered (token, head in group).
                    const t = (first + i) / g;
                    const h = kh * g + (first + i) % g;
                    qp[i] = st.q.ptr + t * q_dim + h * hd;
                    np[i] = job.pos0 + t + 1;
                    lo[i] = if (job.window > 0 and np[i] > job.window) np[i] - job.window else 0;
                    op[i] = if (is_flash)
                        st.flash_o.ptr + c_idx * q_dim + h * hd
                    else
                        st.att.f.ptr + t * q_dim + h * hd;
                }
                if (is_flash) {
                    var ps: PartialStats = undefined;
                    switch (st.cache_type) {
                        inline else => |ct| attendBlockChunk(n, ct, hd, kt, vr, qp, lo, np, op, scale, job.window, job.w_tiles, t_start, t_end, &ps),
                    }
                    inline for (0..n) |i| {
                        const h = kh * g + (first + i) % g;
                        st.flash_m[c_idx * c.n_heads + h] = ps.m[i];
                        st.flash_l[c_idx * c.n_heads + h] = ps.l[i];
                    }
                } else {
                    switch (st.cache_type) {
                        inline else => |ct| attendBlockChunk(n, ct, hd, kt, vr, qp, lo, np, op, scale, job.window, job.w_tiles, 0, std.math.maxInt(usize), null),
                    }
                }
            },
            else => unreachable,
        }
    };
}

fn reduceFlashDecoding(s: *State, head_dim: usize, q_dim: usize, n_chunks: usize) void {
    const c = &s.model.cfg;
    attention.reduceFlashDecoding(s.att.f.ptr, s.flash_o.ptr, s.flash_m, s.flash_l, c.n_heads, head_dim, q_dim, n_chunks);
}

pub const State = struct {
    gpa: Allocator,
    model: *const Model,
    pool: *Pool,
    ctx: usize,
    bmax: usize,
    /// Tokens currently held in the KV cache.
    pos: usize = 0,

    x: []f32,
    xn: Act,
    att: Act,
    hb: Act,
    q: []f32,
    k: []f32,
    v: []f32,
    logits: []f32,
    rope_cs: []f32,
    rope_cs_swa: []f32,
    /// NTK-aware scaled inverse frequencies when context extends beyond training window
    inv_freq: []f32 = &.{},
    k_cache: []align(32) u8,
    v_cache: []align(32) u8,
    slot_offsets: []usize,
    slot_strides: []usize,
    v_slot_offsets: []usize,
    v_slot_strides: []usize,
    slot_tiles: []usize,
    cache_type: CacheType,
    ctx_pad: usize,
    /// Mixer / FFN output awaiting its post-norm (sandwich-norm models).
    tmp: []f32,
    /// Per-head attention gate logits [bmax][n_heads].
    gate: []f32,
    /// FlashDecoding partial outputs and accumulators [max_flash_chunks][q_dim]
    flash_o: []f32,
    flash_m: []f32,
    flash_l: []f32,
    /// MoE router logits, combined expert output, and batching scratch
    router_logits: []f32,
    moe_out: []f32,
    moe_act: Act = undefined,
    moe_counts: []u32 = &.{},
    moe_offsets: []u32 = &.{},
    moe_toks: []u32 = &.{},
    moe_weights: []f32 = &.{},
    moe_tmp_idx: []u32 = &.{},
    moe_tmp_w: []f32 = &.{},
    /// Gemma 4 Per-Layer Embeddings (PLE)
    inp_per_layer: []f32 = &.{},
    ple_proj: []f32 = &.{},
    ple_act: Act = undefined,
    /// Short conv scratch & checkpoints
    conv_in: []f32,
    conv_hist: []f32,
    conv_state: []f32,
    conv_checkpoint: []f32,
    coarse_scores: []f32 = &.{},
    cands: []u32 = &.{},
    disable_prune: bool = false,

    pub fn init(gpa: Allocator, model: *const Model, pool: *Pool, ctx: usize, bmax: usize, cache_type: CacheType) !State {
        const c = &model.cfg;
        const max_hd = @max(c.head_dim, c.key_length_swa);
        if (c.head_dim % 8 != 0 or c.key_length_swa % 8 != 0 or max_hd > max_head_dim) return error.UnsupportedHeadDim;
        if (cache_type != .f16 and (c.head_dim % 32 != 0 or c.key_length_swa % 32 != 0)) return error.UnsupportedHeadDim;
        const ck = struct {
            fn mul(a: usize, b: usize) !usize {
                return std.math.mul(usize, a, b) catch error.InvalidConfig;
            }
            fn add(a: usize, b: usize) !usize {
                return std.math.add(usize, a, b) catch error.InvalidConfig;
            }
        };
        const max_q_dim = try ck.mul(c.n_heads, max_hd);
        const max_kv_dim = try ck.mul(c.n_kv_heads, max_hd);
        var s: State = undefined;
        s.gpa = gpa;
        s.model = model;
        s.pool = pool;
        s.ctx = ctx;
        const batch_cap = @max(bmax, max_spec + 1);
        s.bmax = batch_cap;
        s.pos = 0;
        s.cache_type = cache_type;
        s.disable_prune = false;
        if (ctx > std.math.maxInt(usize) - (kv_tile - 1)) return error.InvalidConfig;
        s.ctx_pad = std.mem.alignForward(usize, ctx, kv_tile);
        const hist = if (c.conv_kernel > 0) c.conv_kernel - 1 else 0;
        const has_conv = model.n_conv_layers > 0;
        var has_post_norm = false;
        var has_attn_gate = false;
        var need_xn_q8k = false;
        var need_xn_q8b = (model.output_coarse != null);
        var need_att_q8k = false;
        var need_att_q8b = false;
        var need_hb_q8k = false;
        var need_hb_q8b = false;
        var need_moe_q8k = false;
        var need_moe_q8b = false;
        var need_ple_q8k = false;
        var need_ple_q8b = false;
        const trackKind = struct {
            fn f(typ: gguf.GgmlType, qk: *bool, qb: *bool) void {
                switch (quant.actKind(typ)) {
                    .q8k => qk.* = true,
                    .q8b => qb.* = true,
                    .f32 => {},
                }
            }
        }.f;
        trackKind(model.output.typ, &need_xn_q8k, &need_xn_q8b);
        if (model.per_layer_model_proj) |*p| trackKind(p.typ, &need_xn_q8k, &need_xn_q8b);
        for (model.layers) |*L| {
            if (L.post_mix_norm != null or L.post_ffn_norm != null or L.per_layer_post_norm != null) has_post_norm = true;
            switch (L.mixer) {
                .attention => |*A| {
                    trackKind(A.wq.typ, &need_xn_q8k, &need_xn_q8b);
                    if (A.wk) |*wk| trackKind(wk.typ, &need_xn_q8k, &need_xn_q8b);
                    if (A.wv) |*wv| trackKind(wv.typ, &need_xn_q8k, &need_xn_q8b);
                    if (A.gate) |*g| {
                        has_attn_gate = true;
                        trackKind(g.typ, &need_xn_q8k, &need_xn_q8b);
                    }
                    trackKind(A.wo.typ, &need_att_q8k, &need_att_q8b);
                },
                .shortconv => |*C| {
                    trackKind(C.in_proj.typ, &need_xn_q8k, &need_xn_q8b);
                    trackKind(C.out_proj.typ, &need_xn_q8k, &need_xn_q8b);
                },
            }
            switch (L.ffn) {
                .dense => |*d| {
                    trackKind(d.w_gate.typ, &need_xn_q8k, &need_xn_q8b);
                    trackKind(d.w_up.typ, &need_xn_q8k, &need_xn_q8b);
                    trackKind(d.w_down.typ, &need_hb_q8k, &need_hb_q8b);
                },
                .moe => |*moe| {
                    trackKind(moe.router.typ, &need_xn_q8k, &need_xn_q8b);
                    for (moe.experts) |*exp| {
                        trackKind(exp.w_gate.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(exp.w_up.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(exp.w_gate.typ, &need_moe_q8k, &need_moe_q8b);
                        trackKind(exp.w_up.typ, &need_moe_q8k, &need_moe_q8b);
                        trackKind(exp.w_down.typ, &need_hb_q8k, &need_hb_q8b);
                    }
                    if (moe.shared) |*sh| {
                        trackKind(sh.w_gate.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(sh.w_up.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(sh.w_down.typ, &need_hb_q8k, &need_hb_q8b);
                    }
                },
            }
            if (L.inp_gate) |*g| trackKind(g.typ, &need_xn_q8k, &need_xn_q8b);
            if (L.proj) |*p| trackKind(p.typ, &need_ple_q8k, &need_ple_q8b);
        }

        s.xn = try Act.initKind(gpa, c.dim, batch_cap, need_xn_q8k, need_xn_q8b);
        errdefer s.xn.deinit(gpa);
        s.att = try Act.initKind(gpa, max_q_dim, batch_cap, need_att_q8k, need_att_q8b);
        errdefer s.att.deinit(gpa);
        const max_ffn_dim = @max(c.ffn_dim, @max(c.expert_feed_forward_length, c.expert_shared_feed_forward_length));
        s.hb = try Act.initKind(gpa, max_ffn_dim, batch_cap, need_hb_q8k, need_hb_q8b);
        errdefer s.hb.deinit(gpa);
        const total_ple_dim = try ck.mul(c.n_layers, c.n_embd_per_layer);
        const bufs = .{
            .{ "x", try ck.mul(batch_cap, c.dim) },
            .{ "q", try ck.mul(batch_cap, max_q_dim) },
            .{ "k", try ck.mul(batch_cap, max_kv_dim) },
            .{ "v", try ck.mul(batch_cap, max_kv_dim) },
            .{ "logits", try ck.mul(max_spec + 1, c.vocab) },
            .{ "rope_cs", try ck.mul(batch_cap, c.n_rot) },
            .{ "rope_cs_swa", if (model.inv_freq_swa.len > 0) try ck.mul(batch_cap, if (c.arch == .gemma4) c.n_rot_swa else c.n_rot) else 0 },
            .{ "tmp", if (has_post_norm or c.n_experts > 0) try ck.mul(batch_cap, c.dim) else 0 },
            .{ "gate", if (has_attn_gate) try ck.mul(batch_cap, c.n_heads) else 0 },
            .{ "conv_in", if (has_conv) try ck.mul(batch_cap, try ck.mul(3, c.dim)) else 0 },
            .{ "conv_hist", if (has_conv) try ck.mul(try ck.add(hist, batch_cap), c.dim) else 0 },
            .{ "conv_state", try ck.mul(model.n_conv_layers, try ck.mul(hist, c.dim)) },
            .{ "conv_checkpoint", if (has_conv) try ck.mul(max_spec + 2, try ck.mul(model.n_conv_layers, try ck.mul(hist, c.dim))) else 0 },
            .{ "flash_o", try ck.mul(max_flash_chunks, max_q_dim) },
            .{ "flash_m", try ck.mul(max_flash_chunks, c.n_heads) },
            .{ "flash_l", try ck.mul(max_flash_chunks, c.n_heads) },
            .{ "router_logits", if (c.n_experts > 0) try ck.mul(batch_cap, c.n_experts) else 0 },
            .{ "moe_out", if (c.n_experts > 0) try ck.mul(batch_cap, c.dim) else 0 },
            .{ "inp_per_layer", if (c.n_embd_per_layer > 0) try ck.mul(batch_cap, total_ple_dim) else 0 },
            .{ "ple_proj", if (c.n_embd_per_layer > 0) try ck.mul(batch_cap, total_ple_dim) else 0 },
        };
        var done: usize = 0;
        errdefer inline for (bufs, 0..) |b, i| {
            if (i < done) gpa.free(@field(s, b[0]));
        };
        inline for (bufs) |b| {
            @field(s, b[0]) = try gpa.alloc(f32, b[1]);
            done += 1;
        }
        if (c.n_embd_per_layer > 0) {
            s.ple_act = try Act.initKind(gpa, c.n_embd_per_layer, batch_cap, need_ple_q8k, need_ple_q8b);
        }
        errdefer if (c.n_embd_per_layer > 0) s.ple_act.deinit(gpa);
        s.moe_counts = &.{};
        s.moe_offsets = &.{};
        s.moe_toks = &.{};
        s.moe_weights = &.{};
        s.moe_tmp_idx = &.{};
        s.moe_tmp_w = &.{};
        s.moe_act = .{ .n = 0, .f = &.{}, .q8k = &.{}, .q8b = &.{} };
        errdefer {
            if (s.moe_act.f.len > 0) s.moe_act.deinit(gpa);
            if (s.moe_counts.len > 0) gpa.free(s.moe_counts);
            if (s.moe_offsets.len > 0) gpa.free(s.moe_offsets);
            if (s.moe_toks.len > 0) gpa.free(s.moe_toks);
            if (s.moe_weights.len > 0) gpa.free(s.moe_weights);
            if (s.moe_tmp_idx.len > 0) gpa.free(s.moe_tmp_idx);
            if (s.moe_tmp_w.len > 0) gpa.free(s.moe_tmp_w);
        }
        if (c.n_experts > 0) {
            const k_cap = @min(c.n_experts_used, c.n_experts);
            const mk = try ck.mul(batch_cap, k_cap);
            s.moe_act = try Act.initKind(gpa, c.dim, batch_cap, need_moe_q8k, need_moe_q8b);
            s.moe_counts = try gpa.alloc(u32, c.n_experts);
            s.moe_offsets = try gpa.alloc(u32, c.n_experts + 1);
            s.moe_toks = try gpa.alloc(u32, mk);
            s.moe_weights = try gpa.alloc(f32, mk);
            s.moe_tmp_idx = try gpa.alloc(u32, mk);
            s.moe_tmp_w = try gpa.alloc(f32, mk);
        }
        @memset(s.conv_state, 0);

        s.slot_offsets = try gpa.alloc(usize, model.n_attn_layers);
        errdefer gpa.free(s.slot_offsets);
        s.slot_strides = try gpa.alloc(usize, model.n_attn_layers);
        errdefer gpa.free(s.slot_strides);
        s.v_slot_offsets = try gpa.alloc(usize, model.n_attn_layers);
        errdefer gpa.free(s.v_slot_offsets);
        s.v_slot_strides = try gpa.alloc(usize, model.n_attn_layers);
        errdefer gpa.free(s.v_slot_strides);
        s.slot_tiles = try gpa.alloc(usize, model.n_attn_layers);
        errdefer gpa.free(s.slot_tiles);

        const max_tiles = s.ctx_pad / kv_tile;
        var total_k_bytes: usize = 0;
        var total_v_bytes: usize = 0;
        for (model.layers) |*L| {
            switch (L.mixer) {
                .attention => |*A| {
                    if (A.has_kv) {
                        const is_swa = A.swa and c.swa_window > 0;
                        const tiles = if (is_swa and c.swa_window < s.ctx)
                            @min((try ck.add(try ck.add(c.swa_window, batch_cap), kv_tile - 1)) / kv_tile + 1, max_tiles)
                        else
                            max_tiles;
                        const k_tile_bytes = cache_type.kTileBytes(A.head_dim);
                        const v_tile_bytes = cache_type.vTileBytes(A.head_dim);
                        const k_head_bytes = try ck.mul(tiles, k_tile_bytes);
                        const v_head_bytes = try ck.mul(tiles, v_tile_bytes);
                        s.slot_tiles[A.kv_slot] = tiles;
                        s.slot_strides[A.kv_slot] = k_head_bytes;
                        s.slot_offsets[A.kv_slot] = total_k_bytes;
                        s.v_slot_strides[A.kv_slot] = v_head_bytes;
                        s.v_slot_offsets[A.kv_slot] = total_v_bytes;
                        total_k_bytes = try ck.add(total_k_bytes, try ck.mul(A.n_kv_heads, k_head_bytes));
                        total_v_bytes = try ck.add(total_v_bytes, try ck.mul(A.n_kv_heads, v_head_bytes));
                    }
                },
                .shortconv => {},
            }
        }

        s.k_cache = try gpa.alignedAlloc(u8, .@"32", total_k_bytes);
        errdefer gpa.free(s.k_cache);
        s.v_cache = try gpa.alignedAlloc(u8, .@"32", total_v_bytes);
        errdefer gpa.free(s.v_cache);
        s.coarse_scores = &.{};
        s.cands = &.{};
        errdefer if (s.coarse_scores.len > 0) gpa.free(s.coarse_scores);
        errdefer if (s.cands.len > 0) gpa.free(s.cands);
        if (model.output_coarse != null) {
            const n_groups = c.vocab / 8;
            s.coarse_scores = try gpa.alloc(f32, try ck.mul(max_spec + 1, n_groups));
            s.cands = try gpa.alloc(u32, 512 + 64);
        }

        // NTK-aware scaled RoPE for extended context beyond training length
        if (s.ctx > c.ctx_train and c.ctx_train > 0 and c.n_rot > 2 and model.inv_freq.len > 0) {
            const ntk_dim = if (c.arch == .gemma4) c.head_dim else c.n_rot;
            const base_ntk = rope_mod.ntkAwareBase(c.rope_base, s.ctx, c.ctx_train, ntk_dim);
            s.inv_freq = try gpa.alloc(f32, model.inv_freq.len);
            if (c.arch == .gemma4) {
                rope_mod.ropeFreqsDim(base_ntk, c.rope_scale, model.rope_factors, c.head_dim, s.inv_freq);
            } else {
                rope_mod.ropeFreqs(base_ntk, c.rope_scale, model.rope_factors, s.inv_freq);
            }
        } else {
            s.inv_freq = &.{};
        }

        return s;
    }

    pub fn deinit(s: *State) void {
        const gpa = s.gpa;
        s.xn.deinit(gpa);
        s.att.deinit(gpa);
        s.hb.deinit(gpa);
        if (s.model.cfg.n_embd_per_layer > 0) s.ple_act.deinit(gpa);
        if (s.moe_act.f.len > 0) s.moe_act.deinit(gpa);
        if (s.moe_counts.len > 0) gpa.free(s.moe_counts);
        if (s.moe_offsets.len > 0) gpa.free(s.moe_offsets);
        if (s.moe_toks.len > 0) gpa.free(s.moe_toks);
        if (s.moe_weights.len > 0) gpa.free(s.moe_weights);
        if (s.moe_tmp_idx.len > 0) gpa.free(s.moe_tmp_idx);
        if (s.moe_tmp_w.len > 0) gpa.free(s.moe_tmp_w);
        inline for (.{ "x", "q", "k", "v", "logits", "rope_cs", "rope_cs_swa", "tmp", "gate", "conv_in", "conv_hist", "conv_state", "conv_checkpoint", "flash_o", "flash_m", "flash_l", "router_logits", "moe_out", "inp_per_layer", "ple_proj" }) |name| gpa.free(@field(s, name));
        gpa.free(s.slot_offsets);
        gpa.free(s.slot_strides);
        gpa.free(s.v_slot_offsets);
        gpa.free(s.v_slot_strides);
        gpa.free(s.slot_tiles);
        gpa.free(s.k_cache);
        gpa.free(s.v_cache);
        if (s.coarse_scores.len > 0) gpa.free(s.coarse_scores);
        if (s.cands.len > 0) gpa.free(s.cands);
        if (s.inv_freq.len > 0) gpa.free(s.inv_freq);
    }

    /// Forget the context (KV cache positions and convolution state).
    pub fn reset(s: *State) void {
        s.pos = 0;
        @memset(s.conv_state, 0);
        @memset(s.conv_checkpoint, 0);
    }

    inline fn convCheckpoint(s: *State, t: usize, slot: usize) []f32 {
        const hist = s.model.cfg.conv_kernel - 1;
        const d = s.model.cfg.dim;
        const layer_sz = hist * d;
        const step_sz = s.model.n_conv_layers * layer_sz;
        return s.conv_checkpoint[t * step_sz + slot * layer_sz ..][0..layer_sz];
    }

    /// Rewind KV cache position and convolution state after speculative rejection.
    pub fn rewind(s: *State, kept: usize, batch_len: usize) void {
        std.debug.assert(kept <= batch_len);
        std.debug.assert(batch_len - kept <= s.pos);
        std.debug.assert(s.model.n_conv_layers == 0 or batch_len <= max_spec + 1);
        s.pos -= (batch_len - kept);
        if (s.model.n_conv_layers > 0 and s.conv_checkpoint.len > 0 and batch_len <= max_spec + 1) {
            const hist = s.model.cfg.conv_kernel - 1;
            const d = s.model.cfg.dim;
            const step_sz = s.model.n_conv_layers * hist * d;
            const src = s.conv_checkpoint[kept * step_sz ..][0..s.conv_state.len];
            @memcpy(s.conv_state, src);
        }
    }

    /// Short-conv state after the first `t` tokens of the last forward batch.
    pub fn convCheckpointState(s: *const State, t: usize) []const f32 {
        return s.conv_checkpoint[t * s.conv_state.len ..][0..s.conv_state.len];
    }

    /// Keep only the first `pos` cached tokens.
    pub fn truncate(s: *State, pos: usize, conv: []const f32) void {
        std.debug.assert(pos <= s.pos and conv.len == s.conv_state.len);
        s.pos = pos;
        @memcpy(s.conv_state, conv);
    }

    /// Start of one (attention layer, kv head) region in k_cache.
    pub inline fn cacheIndex(s: *const State, slot: usize, kh: usize) usize {
        return s.slot_offsets[slot] + kh * s.slot_strides[slot];
    }

    /// Start of one (attention layer, kv head) region in v_cache.
    pub inline fn vCacheIndex(s: *const State, slot: usize, kh: usize) usize {
        return s.v_slot_offsets[slot] + kh * s.v_slot_strides[slot];
    }

    inline fn matmul(s: *State, outs: []const MatOut, act: *Act) void {
        matmul_mod.matmul(s.pool, outs, act);
    }

    inline fn fusedNorm(s: *State, nt: usize, x_src: [*]const f32, w: []const f32, kind: quant.ActKind) void {
        matmul_mod.fusedNorm(s.pool, &s.xn, nt, x_src, s.model.cfg.dim, s.model.cfg.eps, w, kind);
    }

    fn ropeTables(s: *State, pos0: usize, ntok: usize) void {
        const m = s.model;
        const n_rot = m.cfg.n_rot;
        const freqs = if (s.inv_freq.len > 0) s.inv_freq else m.inv_freq;
        if (freqs.len > 0) {
            rope_mod.precomputeRopeTable(s.rope_cs, freqs, pos0, ntok, n_rot);
        }
        if (m.inv_freq_swa.len > 0) {
            const n_rot_swa = if (m.cfg.arch == .gemma4) m.cfg.n_rot_swa else n_rot;
            rope_mod.precomputeRopeTable(s.rope_cs_swa, m.inv_freq_swa, pos0, ntok, n_rot_swa);
        }
    }

    fn rope(s: *const State, v: []f32, t: usize, swa: bool, hd: usize, n_rot: usize) void {
        const c = &s.model.cfg;
        const cs = if (swa) s.rope_cs_swa[t * (if (c.arch == .gemma4) c.n_rot_swa else c.n_rot) ..] else s.rope_cs[t * c.n_rot ..];
        rope_mod.applyRope(v, cs, hd, n_rot, c.rope_neox);
    }

    fn prepKvHead(s: *State, A: *const Attention, nt: usize, pos0: usize, kh: usize) void {
        const c = &s.model.cfg;
        const hd = A.head_dim;
        const kv_dim = A.kv_dim;
        const is_swa = A.swa and c.swa_window > 0;
        const w_tiles = s.slot_tiles[A.kv_slot];
        const tb_k = s.cache_type.kTileBytes(hd);
        const tb_v = s.cache_type.vTileBytes(hd);
        const base_k = s.cacheIndex(A.kv_slot, kh);
        const base_v = s.vCacheIndex(A.kv_slot, kh);
        const fwht_kv = (s.cache_type == .q4_0 or s.cache_type == .q2_0 or s.cache_type == .q2_k) and (hd & (hd - 1)) == 0;

        for (0..nt) |t| {
            const kq = s.k[t * kv_dim + kh * hd ..][0..hd];
            const vq = s.v[t * kv_dim + kh * hd ..][0..hd];
            if (A.bk) |bk| {
                const bkh = bk[kh * hd ..][0..hd];
                for (kq, bkh) |*a, bb| a.* += bb;
            }
            if (A.bv) |bv| {
                const bvh = bv[kh * hd ..][0..hd];
                for (vq, bvh) |*a, bb| a.* += bb;
            }
            if (A.k_norm) |w| matmul_mod.rmsnorm(kq, kq, w, c.eps);
            if (c.arch == .gemma4) matmul_mod.rmsnorm(vq, vq, null, c.eps);
            s.rope(kq, t, A.swa, hd, A.n_rot);
            if (fwht_kv) fwhtSimd(kq);

            const p = pos0 + t;
            const tile = if (is_swa) (p / kv_tile) % w_tiles else p / kv_tile;
            const pl = p % kv_tile;
            const kt = s.k_cache.ptr + base_k + tile * tb_k;
            const vt = s.v_cache.ptr + base_v + tile * tb_v;

            switch (s.cache_type) {
                .q2_0 => {
                    kv_quant.packQ2KTile(kt, kq, hd, pl);
                    kv_quant.packQ2VTile(vt, vq, hd, pl);
                },
                .q2_k => {
                    kv_quant.packQ2KTile(kt, kq, hd, pl);
                    kv_quant.packQ4VTile(vt, vq, hd, pl);
                },
                .q4_0 => {
                    kv_quant.packQ4KTile(kt, kq, hd, pl);
                    kv_quant.packQ4VTile(vt, vq, hd, pl);
                },
                .q8_0 => {
                    var b: usize = 0;
                    while (b < hd / 32) : (b += 1) {
                        quantBlock32(kq[b * 32 ..][0..32], kt + b * 544 + pl, kv_tile, @ptrCast(kt + b * 544 + 512 + pl * 2));
                        quantBlock32(vq[b * 32 ..][0..32], vt + pl * hd + b * 32, 1, @ptrCast(vt + 16 * hd + b * 32 + pl * 2));
                    }
                },
                .f16 => {
                    const kt16: [*]align(1) f16 = @ptrCast(kt + pl * 2);
                    const vr16: [*]align(1) f16 = @ptrCast(vt + pl * hd * 2);
                    for (0..hd) |d| {
                        kt16[d * kv_tile] = @floatCast(kq[d]);
                        vr16[d] = @floatCast(vq[d]);
                    }
                },
            }
        }
    }

    /// Attention mixer for `nt` tokens of normalized input in `xn`.
    fn attentionMixer(s: *State, A: *const Attention, nt: usize, pos0: usize, dst: [*]f32, accumulate: bool) void {
        const c = &s.model.cfg;
        const hd = A.head_dim;
        const q_dim = A.q_dim;
        const kv_dim = A.kv_dim;
        var outs: [max_outs]MatOut = undefined;
        var n_outs: usize = 0;
        outs[n_outs] = .{ .w = &A.wq, .out = s.q.ptr, .stride = q_dim };
        n_outs += 1;
        if (A.has_kv) {
            outs[n_outs] = .{ .w = &A.wk.?, .out = s.k.ptr, .stride = kv_dim };
            n_outs += 1;
            outs[n_outs] = .{ .w = &A.wv.?, .out = s.v.ptr, .stride = kv_dim };
            n_outs += 1;
        }
        if (A.gate) |*g| {
            outs[n_outs] = .{ .w = g, .out = s.gate.ptr, .stride = c.n_heads };
            n_outs += 1;
        }
        s.matmul(outs[0..n_outs], &s.xn);

        const QPrepCtx = struct {
            st: *State,
            A: *const Attention,
            q_dim: usize,
            hd: usize,
            eps: f32,
            fwht_q: bool,
            fn work(ctx: *@This(), t: usize) void {
                const q = ctx.st.q[t * ctx.q_dim ..][0..ctx.q_dim];
                if (ctx.A.bq) |b| for (q, b) |*a, bb| {
                    a.* += bb;
                };
                if (ctx.A.q_norm) |w| {
                    var h: usize = 0;
                    while (h < q.len) : (h += ctx.hd) matmul_mod.rmsnorm(q[h..][0..ctx.hd], q[h..][0..ctx.hd], w, ctx.eps);
                }
                ctx.st.rope(q, t, ctx.A.swa, ctx.hd, ctx.A.n_rot);
                if (ctx.fwht_q) {
                    var h: usize = 0;
                    while (h < q.len) : (h += ctx.hd) fwhtSimd(q[h..][0..ctx.hd]);
                }
            }
        };
        var q_ctx: QPrepCtx = .{
            .st = s,
            .A = A,
            .q_dim = q_dim,
            .hd = hd,
            .eps = c.eps,
            .fwht_q = (s.cache_type == .q4_0 or s.cache_type == .q2_0 or s.cache_type == .q2_k) and (hd & (hd - 1)) == 0,
        };
        if (nt >= 8 and A.has_kv and s.pool.nth > 1) {
            const QKvJob = struct {
                q_ctx: *QPrepCtx,
                st: *State,
                A: *const Attention,
                nt: usize,
                pos0: usize,
                n_kv: usize,
                chunks: Chunks,
                fn run(j: *@This(), _: usize, _: usize) void {
                    while (j.chunks.grab()) |r| {
                        for (r[0]..r[1]) |item| {
                            if (item < j.n_kv) {
                                j.st.prepKvHead(j.A, j.nt, j.pos0, item);
                            } else {
                                QPrepCtx.work(j.q_ctx, item - j.n_kv);
                            }
                        }
                    }
                }
            };
            var qkv_job: QKvJob = .{
                .q_ctx = &q_ctx,
                .st = s,
                .A = A,
                .nt = nt,
                .pos0 = pos0,
                .n_kv = A.n_kv_heads,
                .chunks = .init(A.n_kv_heads + nt, 1),
            };
            s.pool.run(&qkv_job, QKvJob.run);
        } else {
            matmul_mod.parTokensWork(s.pool, nt, q_dim, &q_ctx, QPrepCtx.work);
            if (A.has_kv) {
                for (0..A.n_kv_heads) |kh| s.prepKvHead(A, nt, pos0, kh);
            }
        }

        const is_swa = A.swa and c.swa_window > 0;
        const w_tiles = s.slot_tiles[A.kv_slot];
        const g = c.n_heads / A.n_kv_heads;
        var bq: usize = max_q;
        while (bq > 1 and A.n_kv_heads * ((nt * g + bq - 1) / bq) < s.pool.nth) {
            bq /= 2;
        }
        const qblocks = (nt * g + bq - 1) / bq;
        var total_items = A.n_kv_heads * qblocks;
        var flash_chunks: usize = 1;
        var chunk_tiles: usize = 0;
        var tile_start: usize = 0;

        if (nt == 1 and s.pool.nth > 1) {
            const np = pos0 + 1;
            const lo = if (is_swa and np > c.swa_window) np - c.swa_window else 0;
            tile_start = lo / kv_tile;
            const tile_end = (np + kv_tile - 1) / kv_tile;
            const total_tiles = if (tile_end > tile_start) tile_end - tile_start else 0;
            if (total_tiles >= 32) {
                const target_tiles: usize = 16;
                flash_chunks = std.math.clamp((total_tiles + target_tiles - 1) / target_tiles, 1, max_flash_chunks);
                if (flash_chunks > 1) {
                    chunk_tiles = (total_tiles + flash_chunks - 1) / flash_chunks;
                    total_items = A.n_kv_heads * qblocks * flash_chunks;
                }
            }
        }

        const chunk = if (s.pool.nth > 1) std.math.clamp(total_items / (s.pool.nth * 4), 1, 8) else 1;
        var aj: AttnJob = .{
            .st = s,
            .slot = A.kv_slot,
            .n_kv = A.n_kv_heads,
            .window = if (is_swa) c.swa_window else 0,
            .w_tiles = w_tiles,
            .pos0 = pos0,
            .ntok = nt,
            .block_q = bq,
            .qblocks = qblocks,
            .flash_chunks = flash_chunks,
            .chunk_tiles = chunk_tiles,
            .tile_start = tile_start,
            .head_dim = A.head_dim,
            .q_dim = A.q_dim,
            .attn_scale = A.attn_scale,
            .chunks = .init(total_items, chunk),
        };
        s.pool.run(&aj, attnWorker);

        if (flash_chunks > 1) {
            reduceFlashDecoding(s, A.head_dim, A.q_dim, flash_chunks);
        }

        if (A.gate != null) {
            for (0..nt) |t| for (0..c.n_heads) |h| {
                const gv = 1.0 / (1.0 + @exp(-s.gate[t * c.n_heads + h]));
                for (s.att.f[t * q_dim + h * hd ..][0..hd]) |*a| a.* *= gv;
            };
        }
        s.att.reset(nt);
        s.att.n = A.q_dim;
        s.matmul(&.{.{ .w = &A.wo, .out = dst, .stride = c.dim, .accumulate = accumulate }}, &s.att);
    }

    /// LFM gated short convolution over `nt` tokens of normalized input in `xn`.
    fn shortConv(s: *State, C: *const ShortConv, nt: usize, dst: [*]f32, accumulate: bool) void {
        const c = &s.model.cfg;
        const d = c.dim;
        const taps = c.conv_kernel;
        const hist = taps - 1;
        s.matmul(&.{.{ .w = &C.in_proj, .out = s.conv_in.ptr, .stride = 3 * d }}, &s.xn);

        const state = s.conv_state[C.slot * hist * d ..][0 .. hist * d];
        @memcpy(s.conv_hist[0 .. hist * d], state);
        const BxCtx = struct {
            st: *State,
            hist: usize,
            d: usize,
            fn work(ctx: *@This(), t: usize) void {
                const bcx = ctx.st.conv_in[t * 3 * ctx.d ..];
                const row = ctx.st.conv_hist[(ctx.hist + t) * ctx.d ..][0..ctx.d];
                const b_in = bcx[0..ctx.d];
                const x_in = bcx[2 * ctx.d ..][0..ctx.d];
                var ch: usize = 0;
                while (ch + 8 <= ctx.d) : (ch += 8) {
                    const bv: V8f = b_in[ch..][0..8].*;
                    const xv: V8f = x_in[ch..][0..8].*;
                    row[ch..][0..8].* = bv * xv;
                }
                while (ch < ctx.d) : (ch += 1) row[ch] = b_in[ch] * x_in[ch];
            }
        };
        var bx_ctx: BxCtx = .{ .st = s, .hist = hist, .d = d };
        matmul_mod.parTokensWork(s.pool, nt, d, &bx_ctx, BxCtx.work);

        const ConvCtx = struct {
            st: *State,
            kernel: []const f32,
            d: usize,
            taps: usize,
            fn work(ctx: *@This(), t: usize) void {
                const cg = ctx.st.conv_in[t * 3 * ctx.d + ctx.d ..][0..ctx.d];
                const y = ctx.st.xn.f[t * ctx.d ..][0..ctx.d];
                var ch: usize = 0;
                while (ch + 8 <= ctx.d) : (ch += 8) {
                    var acc: V8f = @splat(0);
                    for (0..ctx.taps) |k| acc = @mulAdd(V8f, ctx.kernel[k * ctx.d + ch ..][0..8].*, ctx.st.conv_hist[(t + k) * ctx.d + ch ..][0..8].*, acc);
                    y[ch..][0..8].* = acc * @as(V8f, cg[ch..][0..8].*);
                }
                while (ch < ctx.d) : (ch += 1) {
                    var acc: f32 = 0;
                    for (0..ctx.taps) |k| acc += ctx.kernel[k * ctx.d + ch] * ctx.st.conv_hist[(t + k) * ctx.d + ch];
                    y[ch] = acc * cg[ch];
                }
            }
        };
        var conv_ctx: ConvCtx = .{ .st = s, .kernel = C.kernel, .d = d, .taps = taps };
        matmul_mod.parTokensWork(s.pool, nt, d * taps, &conv_ctx, ConvCtx.work);
        @memcpy(state, s.conv_hist[nt * d ..][0 .. hist * d]);
        if (s.conv_checkpoint.len > 0 and nt <= max_spec + 1) {
            for (0..nt + 1) |t| {
                @memcpy(s.convCheckpoint(t, C.slot), s.conv_hist[t * d ..][0 .. hist * d]);
            }
        }
        s.xn.reset(nt);
        s.matmul(&.{.{ .w = &C.out_proj, .out = dst, .stride = d, .accumulate = accumulate }}, &s.xn);
    }

    /// x += rmsnorm(tmp) * w for every token (sandwich norm residual).
    fn addNormed(s: *State, w: []const f32, nt: usize) void {
        const c = &s.model.cfg;
        const Ctx = struct {
            st: *State,
            w: []const f32,
            dim: usize,
            eps: f32,
            fn work(ctx: *@This(), t: usize) void {
                const y = ctx.st.tmp[t * ctx.dim ..][0..ctx.dim];
                matmul_mod.rmsnorm(y, y, ctx.w, ctx.eps);
                for (ctx.st.x[t * ctx.dim ..][0..ctx.dim], y) |*a, b| a.* += b;
            }
        };
        var ctx: Ctx = .{ .st = s, .w = w, .dim = c.dim, .eps = c.eps };
        matmul_mod.parTokensWork(s.pool, nt, c.dim, &ctx, Ctx.work);
    }

    fn forwardBatch(s: *State, tokens: []const u32, n_logits: usize) void {
        const m = s.model;
        const c = &m.cfg;
        const nt = tokens.len;
        const pos0 = s.pos;
        const TokSlice = @TypeOf(tokens);
        const EmbdCtx = struct {
            st: *State,
            embd: *const Tensor,
            tokens: TokSlice,
            dim: usize,
            embd_scale: f32,
            fn work(ctx: *@This(), t: usize) void {
                const xt = ctx.st.x[t * ctx.dim ..][0..ctx.dim];
                quant.dequantRow(ctx.embd.typ, ctx.embd.row(ctx.tokens[t]), xt);
                if (ctx.embd_scale != 1) for (xt) |*v| {
                    v.* *= ctx.embd_scale;
                };
            }
        };
        var embd_ctx: EmbdCtx = .{
            .st = s,
            .embd = &m.embd,
            .tokens = tokens,
            .dim = c.dim,
            .embd_scale = c.embd_scale,
        };
        matmul_mod.parTokensWork(s.pool, nt, c.dim, &embd_ctx, EmbdCtx.work);
        s.ropeTables(pos0, nt);

        // Gemma 4 Per-Layer Embeddings (PLE) input preparation
        if (m.tok_embd_per_layer) |*ple_embd| {
            const total_ple_dim = c.n_layers * c.n_embd_per_layer;
            const ple_scale = @sqrt(@as(f32, @floatFromInt(c.n_embd_per_layer)));
            const DequantCtx = struct {
                st: *State,
                ple_embd: @TypeOf(ple_embd),
                tokens: TokSlice,
                total_ple_dim: usize,
                ple_scale: f32,
                fn work(ctx: *@This(), t: usize) void {
                    const row_slice = ctx.st.inp_per_layer[t * ctx.total_ple_dim ..][0..ctx.total_ple_dim];
                    quant.dequantRow(ctx.ple_embd.typ, ctx.ple_embd.row(ctx.tokens[t]), row_slice);
                    for (row_slice) |*v| v.* *= ctx.ple_scale;
                }
            };
            var dq_ctx: DequantCtx = .{
                .st = s,
                .ple_embd = ple_embd,
                .tokens = tokens,
                .total_ple_dim = total_ple_dim,
                .ple_scale = ple_scale,
            };
            matmul_mod.parTokensWork(s.pool, nt, total_ple_dim, &dq_ctx, DequantCtx.work);

            if (m.per_layer_model_proj) |*proj| {
                s.xn.reset(nt);
                @memcpy(s.xn.f[0 .. nt * c.dim], s.x[0 .. nt * c.dim]);
                s.matmul(&.{.{ .w = proj, .out = s.ple_proj.ptr, .stride = total_ple_dim }}, &s.xn);

                const proj_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dim)));
                const inv_sqrt2: f32 = 1.0 / @sqrt(2.0);
                const ProjNorm = @TypeOf(m.per_layer_proj_norm);
                const ProjCtx = struct {
                    st: *State,
                    proj_norm: ProjNorm,
                    n_layers: usize,
                    ple_dim: usize,
                    total_ple_dim: usize,
                    proj_scale: f32,
                    inv_sqrt2: f32,
                    eps: f32,
                    fn work(ctx: *@This(), t: usize) void {
                        for (0..ctx.n_layers) |il| {
                            const off = t * ctx.total_ple_dim + il * ctx.ple_dim;
                            const prj_slice = ctx.st.ple_proj[off..][0..ctx.ple_dim];
                            for (prj_slice) |*v| v.* *= ctx.proj_scale;
                            if (ctx.proj_norm) |w| {
                                matmul_mod.rmsnorm(prj_slice, prj_slice, w, ctx.eps);
                            }
                            const inp_slice = ctx.st.inp_per_layer[off..][0..ctx.ple_dim];
                            for (inp_slice, prj_slice) |*inp, prj| {
                                inp.* = (inp.* + prj) * ctx.inv_sqrt2;
                            }
                        }
                    }
                };
                var prj_ctx: ProjCtx = .{
                    .st = s,
                    .proj_norm = m.per_layer_proj_norm,
                    .n_layers = c.n_layers,
                    .ple_dim = c.n_embd_per_layer,
                    .total_ple_dim = total_ple_dim,
                    .proj_scale = proj_scale,
                    .inv_sqrt2 = inv_sqrt2,
                    .eps = c.eps,
                };
                matmul_mod.parTokensWork(s.pool, nt, total_ple_dim, &prj_ctx, ProjCtx.work);
            }
        }

        for (m.layers, 0..) |*L, il| {
            const attn_kind = switch (L.mixer) {
                .attention => |*A| quant.actKind(A.wq.typ),
                .shortconv => |*C| quant.actKind(C.in_proj.typ),
            };
            s.fusedNorm(nt, s.x.ptr, L.attn_norm, attn_kind);
            // Without a post-norm the mixer output accumulates straight into x.
            const mix_direct = L.post_mix_norm == null;
            const mix_dst = if (mix_direct) s.x.ptr else s.tmp.ptr;
            switch (L.mixer) {
                .attention => |*A| s.attentionMixer(A, nt, pos0, mix_dst, mix_direct),
                .shortconv => |*C| s.shortConv(C, nt, mix_dst, mix_direct),
            }
            if (L.post_mix_norm) |w| s.addNormed(w, nt);

            switch (L.ffn) {
                .dense => |*d| {
                    const ffn_kind = quant.actKind(d.w_gate.typ);
                    s.fusedNorm(nt, s.x.ptr, L.ffn_norm, ffn_kind);
                    s.xn.prepare(quant.actKind(d.w_up.typ), s.pool);
                    const l_ffn = d.w_gate.rows;
                    const rc = matmul_mod.rowsChunk(l_ffn, s.pool.nth);
                    var fj: FfnJob = .{ .gate = &d.w_gate, .up = &d.w_up, .act = &s.xn, .out = s.hb.f, .ntok = nt, .rows_chunk = rc, .gelu = c.gelu, .chunks = .init((l_ffn + rc - 1) / rc, 1) };
                    s.pool.run(&fj, matmul_mod.ffnWorker);
                    s.hb.resetDim(l_ffn, nt);
                    const ffn_direct = L.post_ffn_norm == null;
                    s.matmul(&.{.{ .w = &d.w_down, .out = if (ffn_direct) s.x.ptr else s.tmp.ptr, .stride = c.dim, .accumulate = ffn_direct }}, &s.hb);
                    if (L.post_ffn_norm) |w| s.addNormed(w, nt);
                },
                .moe => |*moe| {
                    moe_mod.forwardMoE(.{
                        .pool = s.pool,
                        .dim = c.dim,
                        .ffn_dim = c.expert_feed_forward_length,
                        .n_exp = c.n_experts,
                        .k_exp = c.n_experts_used,
                        .eps = c.eps,
                        .gelu = c.gelu,
                        .expert_weights_scale = c.expert_weights_scale,
                        .norm_topk_prob = c.norm_topk_prob,
                        .x = s.x,
                        .xn = &s.xn,
                        .hb = &s.hb,
                        .tmp = s.tmp,
                        .router_logits = s.router_logits,
                        .moe_out = s.moe_out,
                        .moe_act = &s.moe_act,
                        .moe_counts = s.moe_counts,
                        .moe_offsets = s.moe_offsets,
                        .moe_toks = s.moe_toks,
                        .moe_weights = s.moe_weights,
                        .moe_tmp_idx = s.moe_tmp_idx,
                        .moe_tmp_w = s.moe_tmp_w,
                    }, moe, L.ffn_norm, L.post_ffn_norm, nt);
                },
            }

            // PLE layer projection (written directly into s.ple_act.f to avoid copy)
            if (L.inp_gate) |*gate| {
                const total_ple_dim = c.n_layers * c.n_embd_per_layer;
                s.xn.reset(nt);
                @memcpy(s.xn.f[0 .. nt * c.dim], s.x[0 .. nt * c.dim]);
                s.matmul(&.{.{ .w = gate, .out = s.ple_act.f.ptr, .stride = c.n_embd_per_layer }}, &s.xn);

                const GeluCtx = struct {
                    st: *State,
                    il: usize,
                    ple_dim: usize,
                    total_ple_dim: usize,
                    fn work(ctx: *@This(), t: usize) void {
                        const g_slice = ctx.st.ple_act.f[t * ctx.ple_dim ..][0..ctx.ple_dim];
                        const inp_slice = ctx.st.inp_per_layer[t * ctx.total_ple_dim + ctx.il * ctx.ple_dim ..][0..ctx.ple_dim];
                        gelu_mul(g_slice, g_slice, inp_slice);
                    }
                };
                var g_ctx: GeluCtx = .{
                    .st = s,
                    .il = il,
                    .ple_dim = c.n_embd_per_layer,
                    .total_ple_dim = total_ple_dim,
                };
                matmul_mod.parTokensWork(s.pool, nt, c.n_embd_per_layer, &g_ctx, GeluCtx.work);

                if (L.proj) |*proj| {
                    s.ple_act.reset(nt);
                    const ple_direct = L.per_layer_post_norm == null;
                    s.matmul(&.{.{ .w = proj, .out = if (ple_direct) s.x.ptr else s.tmp.ptr, .stride = c.dim, .accumulate = ple_direct }}, &s.ple_act);
                    if (L.per_layer_post_norm) |w| s.addNormed(w, nt);
                }
            }

            if (L.layer_output_scale) |scale| {
                const ScaleCtx = struct {
                    st: *State,
                    scale: f32,
                    dim: usize,
                    fn work(ctx: *@This(), t: usize) void {
                        const x_tok = ctx.st.x[t * ctx.dim ..][0..ctx.dim];
                        const sv: V8f = @splat(ctx.scale);
                        var d: usize = 0;
                        while (d + 8 <= ctx.dim) : (d += 8) {
                            const xv: V8f = x_tok[d..][0..8].*;
                            x_tok[d..][0..8].* = xv * sv;
                        }
                        while (d < ctx.dim) : (d += 1) x_tok[d] *= ctx.scale;
                    }
                };
                var s_ctx: ScaleCtx = .{ .st = s, .scale = scale, .dim = c.dim };
                matmul_mod.parTokensWork(s.pool, nt, c.dim, &s_ctx, ScaleCtx.work);
            }
        }
        s.pos += nt;

        if (n_logits > 0) {
            std.debug.assert(n_logits <= tokens.len and n_logits <= max_spec + 1);
            const start = tokens.len - n_logits;
            const out_kind = quant.actKind(m.output.typ);
            s.fusedNorm(n_logits, s.x.ptr + start * c.dim, m.out_norm, out_kind);
            if (m.output_coarse != null and !s.disable_prune) {
                lm_head_mod.outputCoarseToFineBatch(
                    s.pool,
                    &m.output,
                    m.output_coarse.?,
                    m.output_coarse_bytes,
                    &s.xn,
                    s.coarse_scores,
                    s.cands,
                    s.logits,
                    c.vocab,
                    n_logits,
                    c.final_logit_softcapping,
                );
            } else {
                s.matmul(&.{.{ .w = &m.output, .out = s.logits.ptr, .stride = c.vocab }}, &s.xn);
                if (c.final_logit_softcapping > 0) {
                    lm_head_mod.applySoftcap(s.pool, s.logits[0 .. n_logits * c.vocab], c.final_logit_softcapping);
                }
            }
        }
    }

    /// Append tokens to the context and return logits for the last `n_logits` tokens.
    pub fn forwardN(s: *State, tokens: []const u32, n_logits: usize) ![]f32 {
        if (tokens.len == 0) {
            if (n_logits > 0) return error.TooManyLogits;
            return s.logits[0..0];
        }
        for (tokens) |tok| if (tok >= s.model.cfg.vocab) return error.InvalidToken;
        if (s.pos + tokens.len > s.ctx) return error.ContextFull;
        if (n_logits > max_spec + 1 or n_logits > tokens.len) return error.TooManyLogits;
        if (tokens.len <= s.bmax) {
            s.forwardBatch(tokens, n_logits);
            return s.logits[0 .. n_logits * s.model.cfg.vocab];
        }
        const no_logits_len = tokens.len - n_logits;
        var i: usize = 0;
        while (i < no_logits_len) {
            const n = @min(s.bmax, no_logits_len - i);
            s.forwardBatch(tokens[i..][0..n], 0);
            i += n;
        }
        if (n_logits > 0) {
            s.forwardBatch(tokens[no_logits_len..], n_logits);
        }
        return s.logits[0 .. n_logits * s.model.cfg.vocab];
    }

    /// Append tokens to the context and return logits of the last one.
    pub fn forward(s: *State, tokens: []const u32) ![]f32 {
        return s.forwardN(tokens, 1);
    }
};

test "State.forwardN matches sequential forward across attention and Gemma4 V-norm/RoPE" {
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
    rope_mod.ropeFreqs(10000.0, 1.0, null, &inv_freq);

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
