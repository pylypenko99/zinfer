//! CPU SIMD backend (`CpuBackend`) and execution workspace (`CpuBackend.Workspace`).
//!
//! Owns all activation buffers (`Act`), KV caches, short-conv checkpoints, FlashDecoding
//! scratchpads, MoE scratchpads, and the worker `Pool`. Exposes fused macro-operations
//! so `arch/model.zig` executes layers without touching SIMD, `repack`, or `pool.zig`.

const std = @import("std");
const gguf = @import("../../core/gguf.zig");
const config_mod = @import("../../core/config.zig");
const tensor_mod = @import("../../core/tensor.zig");
const trace = @import("../../core/trace.zig");
const imatrix_mod = @import("../../core/imatrix.zig");

pub const pool_mod = @import("pool.zig");
pub const quant = @import("quant.zig");
pub const kv_quant = @import("kv_quant.zig");
pub const rope_mod = @import("rope.zig");
pub const ffn_mod = @import("ffn.zig");
pub const attention_mod = @import("attention.zig");
pub const matmul_mod = @import("matmul.zig");
pub const lm_head_mod = @import("lm_head.zig");
pub const moe_mod = @import("moe.zig");
pub const weights_mod = @import("weights.zig");

pub const Pool = pool_mod.Pool;
pub const Chunks = pool_mod.Chunks;
pub const defaultThreads = pool_mod.defaultThreads;
const Allocator = std.mem.Allocator;

pub const CacheType = attention_mod.CacheType;
pub const Tensor = matmul_mod.Tensor;
pub const Act = matmul_mod.Act;
pub const MatOut = matmul_mod.MatOut;
pub const FfnJob = matmul_mod.FfnJob;
pub const max_outs = matmul_mod.max_outs;
pub const V8f = matmul_mod.V8f;

pub const CpuModel = weights_mod.CpuModel;
pub const DenseFfn = weights_mod.DenseFfn;
pub const Expert = weights_mod.Expert;
pub const MoEFfn = weights_mod.MoEFfn;
pub const Ffn = weights_mod.Ffn;
pub const Attention = weights_mod.Attention;
pub const ShortConv = weights_mod.ShortConv;
pub const MlaAttention = weights_mod.MlaAttention;
pub const Layer = weights_mod.Layer;

pub const kv_tile = attention_mod.kv_tile;
pub const max_q = attention_mod.max_q;
pub const max_head_dim = attention_mod.max_head_dim;
pub const max_spec = attention_mod.max_spec;
pub const max_flash_chunks = attention_mod.max_flash_chunks;
pub const PartialStats = attention_mod.PartialStats;
pub const fwhtSimd = attention_mod.fwhtSimd;
pub const pmmScaleBlock32_q4 = attention_mod.pmmScaleBlock32_q4;
pub const pmmScaleBlock32_q2 = attention_mod.pmmScaleBlock32_q2;
pub const quantBlock32 = attention_mod.quantBlock32;
pub const quantBlock32_q4 = attention_mod.quantBlock32_q4;
pub const quantBlock32_q2 = attention_mod.quantBlock32_q2;
pub const attendBlock = attention_mod.attendBlock;
pub const attendBlockChunk = attention_mod.attendBlockChunk;

pub const expV = ffn_mod.expV;
pub const siluMulV = ffn_mod.siluMulV;
pub const geluMulV = ffn_mod.geluMulV;
pub const silu_mul = ffn_mod.silu_mul;
pub const gelu_mul = ffn_mod.gelu_mul;
pub const routeTopK = ffn_mod.routeTopK;

pub const ropeFreqs = rope_mod.ropeFreqs;
pub const ntkAwareBase = rope_mod.ntkAwareBase;

pub const CpuBackend = struct {
    const AttnJob = struct {
        ws: *Workspace,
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
        const ws = job.ws;
        const c = &ws.model.cfg;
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
            const kt = ws.k_cache.ptr + ws.cacheIndex(job.slot, kh);
            const vr = ws.v_cache.ptr + ws.vCacheIndex(job.slot, kh);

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
                        qp[i] = ws.q.ptr + t * q_dim + h * hd;
                        np[i] = job.pos0 + t + 1;
                        lo[i] = if (job.window > 0 and np[i] > job.window) np[i] - job.window else 0;
                        op[i] = if (is_flash)
                            ws.flash_o.ptr + c_idx * q_dim + h * hd
                        else
                            ws.att.f.ptr + t * q_dim + h * hd;
                    }
                    if (is_flash) {
                        var ps: PartialStats = undefined;
                        switch (ws.cache_type) {
                            inline else => |ct| attendBlockChunk(n, ct, hd, kt, vr, qp, lo, np, op, scale, job.window, job.w_tiles, t_start, t_end, &ps),
                        }
                        inline for (0..n) |i| {
                            const h = kh * g + (first + i) % g;
                            ws.flash_m[c_idx * c.n_heads + h] = ps.m[i];
                            ws.flash_l[c_idx * c.n_heads + h] = ps.l[i];
                        }
                    } else {
                        switch (ws.cache_type) {
                            inline else => |ct| attendBlockChunk(n, ct, hd, kt, vr, qp, lo, np, op, scale, job.window, job.w_tiles, 0, std.math.maxInt(usize), null),
                        }
                    }
                },
                else => unreachable,
            }
        };
    }

    pub const Workspace = struct {
        gpa: Allocator,
        model: *const CpuModel,
        pool: *Pool,
        ctx: usize,
        bmax: usize,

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
        imatrix: ?*imatrix_mod.ImatrixCollector = null,

        pub fn init(gpa: Allocator, model: *const CpuModel, pool: *Pool, ctx: usize, bmax: usize, cache_type: CacheType) !Workspace {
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
            var s: Workspace = undefined;
            s.gpa = gpa;
            s.model = model;
            s.pool = pool;
            s.imatrix = null;
            s.ctx = ctx;
            const batch_cap = @max(bmax, max_spec + 1);
            s.bmax = batch_cap;
            s.cache_type = cache_type;
            if (ctx > std.math.maxInt(usize) - (kv_tile - 1)) return error.InvalidConfig;
            s.ctx_pad = std.mem.alignForward(usize, ctx, kv_tile);
            const hist = if (c.conv_kernel > 0) c.conv_kernel - 1 else 0;
            const has_conv = model.n_conv_layers > 0;
            var has_post_norm = false;
            var has_attn_gate = false;
            var need_xn_q8k = false;
            var need_xn_q8b = (model.cpu_weights.output_coarse != null);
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
                    .mla => |*M| {
                        trackKind(M.wkv_a.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(M.wkv_b.typ, &need_xn_q8k, &need_xn_q8b);
                        if (M.wq_a) |*wa| trackKind(wa.typ, &need_xn_q8k, &need_xn_q8b);
                        if (M.wq_b) |*wb| trackKind(wb.typ, &need_xn_q8k, &need_xn_q8b);
                        if (M.wq) |*wq| trackKind(wq.typ, &need_xn_q8k, &need_xn_q8b);
                        trackKind(M.wo.typ, &need_att_q8k, &need_att_q8b);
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
                .{ "rope_cs_swa", if (model.inv_freq_swa.len > 0) try ck.mul(batch_cap, c.effectiveNRotSwa()) else 0 },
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
            s.ple_act = .{ .n = 0, .f = &.{}, .q8k = &.{}, .q8b = &.{} };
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
                    .shortconv, .mla => {},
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
            if (model.cpu_weights.output_coarse != null) {
                const n_groups = c.vocab / 8;
                s.coarse_scores = try gpa.alloc(f32, try ck.mul(max_spec + 1, n_groups));
                s.cands = try gpa.alloc(u32, 512 + 64);
            }

            // NTK-aware scaled RoPE for extended context beyond training length
            if (s.ctx > c.ctx_train and c.ctx_train > 0 and c.n_rot > 2 and model.inv_freq.len > 0) {
                const ntk_dim = c.effectiveRopeFreqDim();
                const base_ntk = rope_mod.ntkAwareBase(c.rope_base, s.ctx, c.ctx_train, ntk_dim);
                s.inv_freq = try gpa.alloc(f32, model.inv_freq.len);
                rope_mod.ropeFreqsDim(base_ntk, c.rope_scale, model.rope_factors, ntk_dim, s.inv_freq);
            } else {
                s.inv_freq = &.{};
            }

            return s;
        }

        pub fn deinit(s: *Workspace) void {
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

        /// Start of one (attention layer, kv head) region in k_cache.
        pub inline fn cacheIndex(s: *const Workspace, slot: usize, kh: usize) usize {
            return s.slot_offsets[slot] + kh * s.slot_strides[slot];
        }

        /// Start of one (attention layer, kv head) region in v_cache.
        pub inline fn vCacheIndex(s: *const Workspace, slot: usize, kh: usize) usize {
            return s.v_slot_offsets[slot] + kh * s.v_slot_strides[slot];
        }

        inline fn convCheckpoint(s: *Workspace, t: usize, slot: usize) []f32 {
            const hist = s.model.cfg.conv_kernel - 1;
            const d = s.model.cfg.dim;
            const layer_sz = hist * d;
            const step_sz = s.model.n_conv_layers * layer_sz;
            return s.conv_checkpoint[t * step_sz + slot * layer_sz ..][0..layer_sz];
        }

        inline fn matmul(s: *Workspace, outs: []const MatOut, act: *Act) void {
            if (s.imatrix) |im| {
                const x = act.f[0 .. act.ntok * act.n];
                for (outs) |o| im.record(@intFromPtr(o.w.data), x, act.ntok, act.n);
            }
            matmul_mod.matmul(s.pool, outs, act);
        }

        inline fn fusedNorm(s: *Workspace, nt: usize, x_src: [*]const f32, w: []const f32, kind: quant.ActKind) void {
            matmul_mod.fusedNorm(s.pool, &s.xn, nt, x_src, s.model.cfg.dim, s.model.cfg.eps, w, kind);
        }

        inline fn rope(s: *const Workspace, v: []f32, t: usize, swa: bool, hd: usize, n_rot: usize) void {
            const c = &s.model.cfg;
            const cs = if (swa) s.rope_cs_swa[t * c.effectiveNRotSwa() ..] else s.rope_cs[t * c.n_rot ..];
            rope_mod.applyRope(v, cs, hd, n_rot, c.rope_neox);
        }

        fn prepKvHead(s: *Workspace, A: *const Attention, nt: usize, pos0: usize, kh: usize) void {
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
                if (A.v_norm) matmul_mod.rmsnorm(vq, vq, null, c.eps);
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
    };

    pub inline fn sliceX(ws: *const Workspace, nt: usize, dim: usize) []const f32 {
        return ws.x[0 .. nt * dim];
    }

    pub inline fn sliceXn(ws: *const Workspace, nt: usize, dim: usize) []const f32 {
        return ws.xn.f[0 .. nt * dim];
    }

    pub inline fn sliceLogits(ws: *const Workspace, n_logits: usize, vocab: usize) []const f32 {
        return ws.logits[0 .. n_logits * vocab];
    }

    pub inline fn logitsMut(ws: *Workspace, n_logits: usize, vocab: usize) []f32 {
        return ws.logits[0 .. n_logits * vocab];
    }

    pub fn reset(ws: *Workspace) void {
        @memset(ws.conv_state, 0);
        @memset(ws.conv_checkpoint, 0);
    }

    pub fn rewind(ws: *Workspace, m: *const CpuModel, kept: usize, batch_len: usize) void {
        if (m.n_conv_layers > 0 and ws.conv_checkpoint.len > 0 and batch_len <= max_spec + 1) {
            const hist = m.cfg.conv_kernel - 1;
            const d = m.cfg.dim;
            const step_sz = m.n_conv_layers * hist * d;
            const src = ws.conv_checkpoint[kept * step_sz ..][0..ws.conv_state.len];
            @memcpy(ws.conv_state, src);
        }
    }

    pub fn truncate(ws: *Workspace, conv: []const f32) void {
        std.debug.assert(conv.len == ws.conv_state.len);
        @memcpy(ws.conv_state, conv);
    }

    pub fn convCheckpointState(ws: *const Workspace, t: usize) []const f32 {
        return ws.conv_checkpoint[t * ws.conv_state.len ..][0..ws.conv_state.len];
    }

    pub fn syncToHost(_: *Workspace) void {}
    pub fn syncToDevice(_: *Workspace) void {}

    pub fn embedTokens(ws: *Workspace, m: *const CpuModel, tokens: []const u32) void {
        const c = &m.cfg;
        const nt = tokens.len;
        const TokSlice = @TypeOf(tokens);
        const EmbdCtx = struct {
            ws: *Workspace,
            embd: *const Tensor,
            tokens: TokSlice,
            dim: usize,
            embd_scale: f32,
            fn work(ctx: *@This(), t: usize) void {
                const xt = ctx.ws.x[t * ctx.dim ..][0..ctx.dim];
                quant.dequantRow(ctx.embd.typ, ctx.embd.row(ctx.tokens[t]), xt);
                if (ctx.embd_scale != 1) for (xt) |*v| {
                    v.* *= ctx.embd_scale;
                };
            }
        };
        var embd_ctx: EmbdCtx = .{
            .ws = ws,
            .embd = &m.embd,
            .tokens = tokens,
            .dim = c.dim,
            .embd_scale = c.embd_scale,
        };
        matmul_mod.parTokensWork(ws.pool, nt, c.dim, &embd_ctx, EmbdCtx.work);
    }

    pub fn prepareRope(ws: *Workspace, m: *const CpuModel, pos0: usize, nt: usize) void {
        const n_rot = m.cfg.n_rot;
        const freqs = if (ws.inv_freq.len > 0) ws.inv_freq else m.inv_freq;
        if (freqs.len > 0) {
            rope_mod.precomputeRopeTable(ws.rope_cs, freqs, pos0, nt, n_rot);
        }
        if (m.inv_freq_swa.len > 0) {
            const n_rot_swa = m.cfg.effectiveNRotSwa();
            rope_mod.precomputeRopeTable(ws.rope_cs_swa, m.inv_freq_swa, pos0, nt, n_rot_swa);
        }
    }

    pub fn preparePle(ws: *Workspace, m: *const CpuModel, tokens: []const u32) void {
        const c = &m.cfg;
        const nt = tokens.len;
        const TokSlice = @TypeOf(tokens);
        if (m.tok_embd_per_layer) |*ple_embd| {
            const total_ple_dim = c.n_layers * c.n_embd_per_layer;
            const ple_scale = @sqrt(@as(f32, @floatFromInt(c.n_embd_per_layer)));
            const DequantCtx = struct {
                ws: *Workspace,
                ple_embd: @TypeOf(ple_embd),
                tokens: TokSlice,
                total_ple_dim: usize,
                ple_scale: f32,
                fn work(ctx: *@This(), t: usize) void {
                    const row_slice = ctx.ws.inp_per_layer[t * ctx.total_ple_dim ..][0..ctx.total_ple_dim];
                    quant.dequantRow(ctx.ple_embd.typ, ctx.ple_embd.row(ctx.tokens[t]), row_slice);
                    for (row_slice) |*v| v.* *= ctx.ple_scale;
                }
            };
            var dq_ctx: DequantCtx = .{
                .ws = ws,
                .ple_embd = ple_embd,
                .tokens = tokens,
                .total_ple_dim = total_ple_dim,
                .ple_scale = ple_scale,
            };
            matmul_mod.parTokensWork(ws.pool, nt, total_ple_dim, &dq_ctx, DequantCtx.work);

            if (m.per_layer_model_proj) |*proj| {
                ws.xn.reset(nt);
                @memcpy(ws.xn.f[0 .. nt * c.dim], ws.x[0 .. nt * c.dim]);
                ws.matmul(&.{.{ .w = proj, .out = ws.ple_proj.ptr, .stride = total_ple_dim }}, &ws.xn);

                const proj_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.dim)));
                const inv_sqrt2: f32 = 1.0 / @sqrt(2.0);
                const ProjNorm = @TypeOf(m.per_layer_proj_norm);
                const ProjCtx = struct {
                    ws: *Workspace,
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
                            const prj_slice = ctx.ws.ple_proj[off..][0..ctx.ple_dim];
                            for (prj_slice) |*v| v.* *= ctx.proj_scale;
                            if (ctx.proj_norm) |w| {
                                matmul_mod.rmsnorm(prj_slice, prj_slice, w, ctx.eps);
                            }
                            const inp_slice = ctx.ws.inp_per_layer[off..][0..ctx.ple_dim];
                            for (inp_slice, prj_slice) |*inp, prj| {
                                inp.* = (inp.* + prj) * ctx.inv_sqrt2;
                            }
                        }
                    }
                };
                var prj_ctx: ProjCtx = .{
                    .ws = ws,
                    .proj_norm = m.per_layer_proj_norm,
                    .n_layers = c.n_layers,
                    .ple_dim = c.n_embd_per_layer,
                    .total_ple_dim = total_ple_dim,
                    .proj_scale = proj_scale,
                    .inv_sqrt2 = inv_sqrt2,
                    .eps = c.eps,
                };
                matmul_mod.parTokensWork(ws.pool, nt, total_ple_dim, &prj_ctx, ProjCtx.work);
            }
        }
    }

    pub fn fusedNormForMixer(ws: *Workspace, _: *const CpuModel, L: *const Layer, nt: usize) void {
        const attn_kind = switch (L.mixer) {
            .attention => |*A| quant.actKind(A.wq.typ),
            .shortconv => |*C| quant.actKind(C.in_proj.typ),
            .mla => |*M| quant.actKind(M.wkv_a.typ),
        };
        ws.fusedNorm(nt, ws.x.ptr, L.attn_norm, attn_kind);
    }

    pub fn mlaMixer(
        _: *Workspace,
        _: *const CpuModel,
        _: usize,
        _: *const MlaAttention,
        _: usize,
        _: usize,
        _: bool,
        _: trace.Filter,
    ) void {
        unreachable;
    }

    pub fn attentionMixer(
        ws: *Workspace,
        m: *const CpuModel,
        il: usize,
        A: *const Attention,
        nt: usize,
        pos0: usize,
        mix_direct: bool,
        trace_filter: trace.Filter,
    ) void {
        const c = &m.cfg;
        const hd = A.head_dim;
        const q_dim = A.q_dim;
        const kv_dim = A.kv_dim;
        const dst = if (mix_direct) ws.x.ptr else ws.tmp.ptr;

        var outs: [max_outs]MatOut = undefined;
        var n_outs: usize = 0;
        outs[n_outs] = .{ .w = &A.wq, .out = ws.q.ptr, .stride = q_dim };
        n_outs += 1;
        if (A.has_kv) {
            outs[n_outs] = .{ .w = &A.wk.?, .out = ws.k.ptr, .stride = kv_dim };
            n_outs += 1;
            outs[n_outs] = .{ .w = &A.wv.?, .out = ws.v.ptr, .stride = kv_dim };
            n_outs += 1;
        }
        if (A.gate) |*g| {
            outs[n_outs] = .{ .w = g, .out = ws.gate.ptr, .stride = c.n_heads };
            n_outs += 1;
        }
        ws.matmul(outs[0..n_outs], &ws.xn);
        trace.emit(trace_filter, il, "qkv_q", pos0, nt, ws.q[0 .. nt * q_dim]);

        const QPrepCtx = struct {
            ws: *Workspace,
            A: *const Attention,
            q_dim: usize,
            hd: usize,
            eps: f32,
            fwht_q: bool,
            fn work(ctx: *@This(), t: usize) void {
                const q = ctx.ws.q[t * ctx.q_dim ..][0..ctx.q_dim];
                if (ctx.A.bq) |b| for (q, b) |*a, bb| {
                    a.* += bb;
                };
                if (ctx.A.q_norm) |w| {
                    var h: usize = 0;
                    while (h < q.len) : (h += ctx.hd) matmul_mod.rmsnorm(q[h..][0..ctx.hd], q[h..][0..ctx.hd], w, ctx.eps);
                }
                ctx.ws.rope(q, t, ctx.A.swa, ctx.hd, ctx.A.n_rot);
                if (ctx.fwht_q) {
                    var h: usize = 0;
                    while (h < q.len) : (h += ctx.hd) fwhtSimd(q[h..][0..ctx.hd]);
                }
            }
        };
        var q_ctx: QPrepCtx = .{
            .ws = ws,
            .A = A,
            .q_dim = q_dim,
            .hd = hd,
            .eps = c.eps,
            .fwht_q = (ws.cache_type == .q4_0 or ws.cache_type == .q2_0 or ws.cache_type == .q2_k) and (hd & (hd - 1)) == 0,
        };
        if (nt >= 8 and A.has_kv and ws.pool.nth > 1) {
            const QKvJob = struct {
                q_ctx: *QPrepCtx,
                ws: *Workspace,
                A: *const Attention,
                nt: usize,
                pos0: usize,
                n_kv: usize,
                chunks: Chunks,
                fn run(j: *@This(), _: usize, _: usize) void {
                    while (j.chunks.grab()) |r| {
                        for (r[0]..r[1]) |item| {
                            if (item < j.n_kv) {
                                j.ws.prepKvHead(j.A, j.nt, j.pos0, item);
                            } else {
                                QPrepCtx.work(j.q_ctx, item - j.n_kv);
                            }
                        }
                    }
                }
            };
            var qkv_job: QKvJob = .{
                .q_ctx = &q_ctx,
                .ws = ws,
                .A = A,
                .nt = nt,
                .pos0 = pos0,
                .n_kv = A.n_kv_heads,
                .chunks = .init(A.n_kv_heads + nt, 1),
            };
            ws.pool.run(&qkv_job, QKvJob.run);
        } else {
            matmul_mod.parTokensWork(ws.pool, nt, q_dim, &q_ctx, QPrepCtx.work);
            if (A.has_kv) {
                for (0..A.n_kv_heads) |kh| ws.prepKvHead(A, nt, pos0, kh);
            }
        }
        trace.emit(trace_filter, il, "q_rope", pos0, nt, ws.q[0 .. nt * q_dim]);

        const is_swa = A.swa and c.swa_window > 0;
        const w_tiles = ws.slot_tiles[A.kv_slot];
        const g = c.n_heads / A.n_kv_heads;
        var bq: usize = max_q;
        while (bq > 1 and A.n_kv_heads * ((nt * g + bq - 1) / bq) < ws.pool.nth) {
            bq /= 2;
        }
        const qblocks = (nt * g + bq - 1) / bq;
        var total_items = A.n_kv_heads * qblocks;
        var flash_chunks: usize = 1;
        var chunk_tiles: usize = 0;
        var tile_start: usize = 0;

        if (nt == 1 and ws.pool.nth > 1) {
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

        const chunk = if (ws.pool.nth > 1) std.math.clamp(total_items / (ws.pool.nth * 4), 1, 8) else 1;
        var aj: AttnJob = .{
            .ws = ws,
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
        ws.pool.run(&aj, attnWorker);

        if (flash_chunks > 1) {
            attention_mod.reduceFlashDecoding(ws.att.f.ptr, ws.flash_o.ptr, ws.flash_m, ws.flash_l, c.n_heads, A.head_dim, A.q_dim, flash_chunks);
        }

        if (A.gate != null) {
            for (0..nt) |t| for (0..c.n_heads) |h| {
                const gv = 1.0 / (1.0 + @exp(-ws.gate[t * c.n_heads + h]));
                for (ws.att.f[t * q_dim + h * hd ..][0..hd]) |*a| a.* *= gv;
            };
        }
        ws.att.reset(nt);
        ws.att.n = A.q_dim;
        ws.matmul(&.{.{ .w = &A.wo, .out = dst, .stride = c.dim, .accumulate = mix_direct }}, &ws.att);
    }

    pub fn shortConv(ws: *Workspace, m: *const CpuModel, C: *const ShortConv, nt: usize, mix_direct: bool) void {
        const c = &m.cfg;
        const d = c.dim;
        const taps = c.conv_kernel;
        const hist = taps - 1;
        const dst = if (mix_direct) ws.x.ptr else ws.tmp.ptr;
        ws.matmul(&.{.{ .w = &C.in_proj, .out = ws.conv_in.ptr, .stride = 3 * d }}, &ws.xn);

        const state = ws.conv_state[C.slot * hist * d ..][0 .. hist * d];
        @memcpy(ws.conv_hist[0 .. hist * d], state);
        const BxCtx = struct {
            ws: *Workspace,
            hist: usize,
            d: usize,
            fn work(ctx: *@This(), t: usize) void {
                const bcx = ctx.ws.conv_in[t * 3 * ctx.d ..];
                const row = ctx.ws.conv_hist[(ctx.hist + t) * ctx.d ..][0..ctx.d];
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
        var bx_ctx: BxCtx = .{ .ws = ws, .hist = hist, .d = d };
        matmul_mod.parTokensWork(ws.pool, nt, d, &bx_ctx, BxCtx.work);

        const ConvCtx = struct {
            ws: *Workspace,
            kernel: []const f32,
            d: usize,
            taps: usize,
            fn work(ctx: *@This(), t: usize) void {
                const cg = ctx.ws.conv_in[t * 3 * ctx.d + ctx.d ..][0..ctx.d];
                const y = ctx.ws.xn.f[t * ctx.d ..][0..ctx.d];
                var ch: usize = 0;
                while (ch + 8 <= ctx.d) : (ch += 8) {
                    var acc: V8f = @splat(0);
                    for (0..ctx.taps) |k| acc = @mulAdd(V8f, ctx.kernel[k * ctx.d + ch ..][0..8].*, ctx.ws.conv_hist[(t + k) * ctx.d + ch ..][0..8].*, acc);
                    y[ch..][0..8].* = acc * @as(V8f, cg[ch..][0..8].*);
                }
                while (ch < ctx.d) : (ch += 1) {
                    var acc: f32 = 0;
                    for (0..ctx.taps) |k| acc += ctx.kernel[k * ctx.d + ch] * ctx.ws.conv_hist[(t + k) * ctx.d + ch];
                    y[ch] = acc * cg[ch];
                }
            }
        };
        var conv_ctx: ConvCtx = .{ .ws = ws, .kernel = C.kernel, .d = d, .taps = taps };
        matmul_mod.parTokensWork(ws.pool, nt, d * taps, &conv_ctx, ConvCtx.work);
        @memcpy(state, ws.conv_hist[nt * d ..][0 .. hist * d]);
        if (ws.conv_checkpoint.len > 0 and nt <= max_spec + 1) {
            for (0..nt + 1) |t| {
                @memcpy(ws.convCheckpoint(t, C.slot), ws.conv_hist[t * d ..][0 .. hist * d]);
            }
        }
        ws.xn.reset(nt);
        ws.matmul(&.{.{ .w = &C.out_proj, .out = dst, .stride = d, .accumulate = mix_direct }}, &ws.xn);
    }

    pub fn addPostNorm(ws: *Workspace, m: *const CpuModel, w: []const f32, nt: usize) void {
        const c = &m.cfg;
        const Ctx = struct {
            ws: *Workspace,
            w: []const f32,
            dim: usize,
            eps: f32,
            fn work(ctx: *@This(), t: usize) void {
                const y = ctx.ws.tmp[t * ctx.dim ..][0..ctx.dim];
                matmul_mod.rmsnorm(y, y, ctx.w, ctx.eps);
                for (ctx.ws.x[t * ctx.dim ..][0..ctx.dim], y) |*a, b| a.* += b;
            }
        };
        var ctx: Ctx = .{ .ws = ws, .w = w, .dim = c.dim, .eps = c.eps };
        matmul_mod.parTokensWork(ws.pool, nt, c.dim, &ctx, Ctx.work);
    }

    pub fn ffnDense(
        ws: *Workspace,
        m: *const CpuModel,
        il: usize,
        L: *const Layer,
        d: *const DenseFfn,
        pos0: usize,
        nt: usize,
        trace_filter: trace.Filter,
    ) void {
        const c = &m.cfg;
        const ffn_kind = quant.actKind(d.w_gate.typ);
        ws.fusedNorm(nt, ws.x.ptr, L.ffn_norm, ffn_kind);
        trace.emit(trace_filter, il, "ffn_norm", pos0, nt, ws.xn.f[0 .. nt * c.dim]);
        if (ws.imatrix) |im| {
            const x = ws.xn.f[0 .. nt * c.dim];
            im.record(@intFromPtr(d.w_gate.data), x, nt, c.dim);
            im.record(@intFromPtr(d.w_up.data), x, nt, c.dim);
        }
        ws.xn.prepare(quant.actKind(d.w_up.typ), ws.pool);
        const l_ffn = d.w_gate.rows;
        const rc = matmul_mod.rowsChunk(l_ffn, ws.pool.nth);
        var fj: FfnJob = .{
            .gate = &d.w_gate,
            .up = &d.w_up,
            .act = &ws.xn,
            .out = ws.hb.f,
            .ntok = nt,
            .rows_chunk = rc,
            .gelu = c.gelu,
            .chunks = .init((l_ffn + rc - 1) / rc, 1),
        };
        ws.pool.run(&fj, matmul_mod.ffnWorker);
        ws.hb.resetDim(l_ffn, nt);
        const ffn_direct = L.post_ffn_norm == null;
        ws.matmul(&.{.{ .w = &d.w_down, .out = if (ffn_direct) ws.x.ptr else ws.tmp.ptr, .stride = c.dim, .accumulate = ffn_direct }}, &ws.hb);
        if (L.post_ffn_norm) |w| addPostNorm(ws, m, w, nt);
    }

    pub fn ffnMoE(ws: *Workspace, m: *const CpuModel, L: *const Layer, moe: *const MoEFfn, nt: usize) void {
        const c = &m.cfg;
        moe_mod.forwardMoE(.{
            .pool = ws.pool,
            .dim = c.dim,
            .ffn_dim = c.expert_feed_forward_length,
            .n_exp = c.n_experts,
            .k_exp = c.n_experts_used,
            .eps = c.eps,
            .gelu = c.gelu,
            .expert_weights_scale = c.expert_weights_scale,
            .norm_topk_prob = c.norm_topk_prob,
            .x = ws.x,
            .xn = &ws.xn,
            .hb = &ws.hb,
            .tmp = ws.tmp,
            .router_logits = ws.router_logits,
            .moe_out = ws.moe_out,
            .moe_act = &ws.moe_act,
            .moe_counts = ws.moe_counts,
            .moe_offsets = ws.moe_offsets,
            .moe_toks = ws.moe_toks,
            .moe_weights = ws.moe_weights,
            .moe_tmp_idx = ws.moe_tmp_idx,
            .moe_tmp_w = ws.moe_tmp_w,
        }, moe, L.ffn_norm, L.post_ffn_norm, nt);
    }

    pub fn pleLayer(ws: *Workspace, m: *const CpuModel, il: usize, L: *const Layer, nt: usize) void {
        const c = &m.cfg;
        if (L.inp_gate) |*gate| {
            const total_ple_dim = c.n_layers * c.n_embd_per_layer;
            ws.xn.reset(nt);
            @memcpy(ws.xn.f[0 .. nt * c.dim], ws.x[0 .. nt * c.dim]);
            ws.matmul(&.{.{ .w = gate, .out = ws.ple_act.f.ptr, .stride = c.n_embd_per_layer }}, &ws.xn);

            const GeluCtx = struct {
                ws: *Workspace,
                il: usize,
                ple_dim: usize,
                total_ple_dim: usize,
                fn work(ctx: *@This(), t: usize) void {
                    const g_slice = ctx.ws.ple_act.f[t * ctx.ple_dim ..][0..ctx.ple_dim];
                    const inp_slice = ctx.ws.inp_per_layer[t * ctx.total_ple_dim + ctx.il * ctx.ple_dim ..][0..ctx.ple_dim];
                    gelu_mul(g_slice, g_slice, inp_slice);
                }
            };
            var g_ctx: GeluCtx = .{
                .ws = ws,
                .il = il,
                .ple_dim = c.n_embd_per_layer,
                .total_ple_dim = total_ple_dim,
            };
            matmul_mod.parTokensWork(ws.pool, nt, c.n_embd_per_layer, &g_ctx, GeluCtx.work);

            if (L.proj) |*proj| {
                ws.ple_act.reset(nt);
                const ple_direct = L.per_layer_post_norm == null;
                ws.matmul(&.{.{ .w = proj, .out = if (ple_direct) ws.x.ptr else ws.tmp.ptr, .stride = c.dim, .accumulate = ple_direct }}, &ws.ple_act);
                if (L.per_layer_post_norm) |w| addPostNorm(ws, m, w, nt);
            }
        }
    }

    pub fn scaleResidual(ws: *Workspace, m: *const CpuModel, scale: f32, nt: usize) void {
        const c = &m.cfg;
        const ScaleCtx = struct {
            ws: *Workspace,
            scale: f32,
            dim: usize,
            fn work(ctx: *@This(), t: usize) void {
                const x_tok = ctx.ws.x[t * ctx.dim ..][0..ctx.dim];
                const sv: V8f = @splat(ctx.scale);
                var d: usize = 0;
                while (d + 8 <= ctx.dim) : (d += 8) {
                    const xv: V8f = x_tok[d..][0..8].*;
                    x_tok[d..][0..8].* = xv * sv;
                }
                while (d < ctx.dim) : (d += 1) x_tok[d] *= ctx.scale;
            }
        };
        var s_ctx: ScaleCtx = .{ .ws = ws, .scale = scale, .dim = c.dim };
        matmul_mod.parTokensWork(ws.pool, nt, c.dim, &s_ctx, ScaleCtx.work);
    }

    pub fn lmHead(ws: *Workspace, m: *const CpuModel, start: usize, n_logits: usize, disable_prune: bool) void {
        const c = &m.cfg;
        const out_kind = quant.actKind(m.output.typ);
        ws.fusedNorm(n_logits, ws.x.ptr + start * c.dim, m.out_norm, out_kind);
        if (m.cpu_weights.output_coarse != null and !disable_prune) {
            if (ws.imatrix) |im| {
                im.record(@intFromPtr(m.output.data), ws.xn.f[0 .. n_logits * c.dim], n_logits, c.dim);
            }
            lm_head_mod.outputCoarseToFineBatch(
                ws.pool,
                &m.output,
                m.cpu_weights.output_coarse.?,
                m.cpu_weights.output_coarse_bytes,
                &ws.xn,
                ws.coarse_scores,
                ws.cands,
                ws.logits,
                c.vocab,
                n_logits,
                c.final_logit_softcapping,
            );
        } else {
            ws.matmul(&.{.{ .w = &m.output, .out = ws.logits.ptr, .stride = c.vocab }}, &ws.xn);
            if (c.final_logit_softcapping > 0) {
                lm_head_mod.applySoftcap(ws.pool, ws.logits[0 .. n_logits * c.vocab], c.final_logit_softcapping);
            }
        }
    }
};
