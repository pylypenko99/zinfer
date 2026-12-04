//! CPU weight materialization, x8 repacking, coarse LM-head copy, and CPU `Model`.
//!
//! Takes a backend-agnostic `loader.ModelDesc` (zero-copy GGUF descriptors) and
//! prepares CPU-optimized `matmul.Tensor` layouts (`x8` repacking into 2MB huge-page
//! memory + 2-bit `output_coarse` for two-stage vocabulary pruning).

const std = @import("std");
const platform = @import("../../core/platform.zig");
const gguf = @import("../../core/gguf.zig");
const config_mod = @import("../../core/config.zig");
const tensor_mod = @import("../../core/tensor.zig");
const repack = @import("repack.zig");
const pool_mod = @import("pool.zig");
const matmul_mod = @import("matmul.zig");
const lm_head = @import("lm_head.zig");
const plan_mod = @import("../plan.zig");
pub const vk_backend = @import("../vulkan/backend.zig");

const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;
const Allocator = std.mem.Allocator;

pub const Tensor = matmul_mod.Tensor;
pub const RawTensor = tensor_mod.RawTensor;
pub const DenseFfn = tensor_mod.DenseFfnOf(Tensor);
pub const Expert = tensor_mod.ExpertOf(Tensor);
pub const MoEFfn = tensor_mod.MoEFfnOf(Tensor);
pub const Ffn = tensor_mod.FfnOf(Tensor);
pub const Attention = tensor_mod.AttentionOf(Tensor);
pub const ShortConv = tensor_mod.ShortConvOf(Tensor);
pub const MlaAttention = tensor_mod.MlaAttentionOf(Tensor);
pub const Layer = tensor_mod.LayerOf(Tensor);
pub const Config = config_mod.Config;
pub const LoadOptions = config_mod.LoadOptions;

pub const CpuWeights = struct {
    /// Anonymous huge-page region holding repacked matmul weights.
    weights: ?[]align(std.heap.page_size_min) u8 = null,
    /// 2-bit copy of the output weights (`repack.packCoarse` layout) for the
    /// coarse pass of two-stage vocab pruning; `output_coarse_bytes` per group.
    output_coarse: ?[]align(64) u8 = null,
    output_coarse_bytes: usize = 0,

    const RepackJob = struct { src: *const Tensor, dst: [*]u8, gbytes: usize, chunks: Chunks };

    fn repackWorker(j: *RepackJob, _: usize, _: usize) void {
        const t = j.src;
        const nb = t.cols / t.typ.layout().?.block;
        while (j.chunks.grab()) |range| for (range[0]..range[1]) |g| {
            var rows: [8][*]const u8 = undefined;
            for (&rows, 0..) |*p, i| p.* = t.row(g * 8 + i);
            repack.repackGroup(t.typ, rows, nb, j.dst + g * j.gbytes);
        };
    }

    pub fn deinit(self: *CpuWeights, gpa: Allocator) void {
        if (self.weights) |w| platform.freeAnonymous(w);
        if (self.output_coarse) |c| gpa.free(c);
        self.* = .{};
    }

    /// Move repacked matmul weights into one huge-page region while leaving
    /// non-repackable weights (and all weights when `!use_repack`) zero-copy in mmap.
    pub fn prepare(
        gpa: Allocator,
        ts: []*Tensor,
        embd: *const Tensor,
        tok_embd_per_layer: ?*const Tensor,
        output: *Tensor,
        file_map_len: usize,
        pool: *Pool,
        use_repack: bool,
        prune_vocab: bool,
    ) !CpuWeights {
        var cw: CpuWeights = .{};
        errdefer cw.deinit(gpa);

        var total: usize = 0;
        for (ts) |t| {
            if (use_repack and t.canRepack()) {
                total = std.math.add(usize, total, t.materializedBytes(true) catch return error.InvalidGguf) catch return error.InvalidGguf;
            }
        }
        if (total > 0) {
            if (file_map_len > 0) {
                const max_mat = std.math.add(usize, std.math.mul(usize, file_map_len, 4) catch std.math.maxInt(usize), 64 << 20) catch std.math.maxInt(usize);
                if (total > max_mat) return error.InvalidGguf;
            }
            const align_2m: usize = 2 << 20;
            if (total > std.math.maxInt(usize) - (align_2m - 1)) return error.InvalidGguf;
            const len = std.mem.alignForward(usize, total, align_2m);
            cw.weights = try platform.allocAnonymous(len);
        }

        // The 2-bit coarse copy of lm_head is quantized from the GGUF rows,
        // before the loop below repacks the output weights.
        if (prune_vocab and use_repack and output.canRepack() and output.cols % 32 == 0 and output.rows / 8 > 512 + 64) {
            const gbytes = repack.coarseGroupBytes(output.cols);
            const coarse_len = std.math.mul(usize, output.rows / 8, gbytes) catch return error.InvalidGguf;
            const coarse = try gpa.alignedAlloc(u8, .@"64", coarse_len);
            cw.output_coarse = coarse;
            cw.output_coarse_bytes = gbytes;
            const scratch_len = std.math.mul(usize, pool.nth * 8, output.cols) catch return error.InvalidGguf;
            const scratch = try gpa.alloc(f32, scratch_len);
            defer gpa.free(scratch);
            lm_head.buildOutputCoarse(pool, output, coarse.ptr, gbytes, scratch);
        }

        if (cw.weights) |region| {
            var off: usize = 0;
            for (ts) |t| {
                if (!(use_repack and t.canRepack())) continue;
                const dst = region.ptr + off;
                const orig = t.data[0 .. t.rows * t.row_bytes];
                off += t.materializedBytes(true) catch unreachable;
                const gbytes = repack.groupBytes(t.typ, t.cols);
                var job: RepackJob = .{ .src = t, .dst = dst, .gbytes = gbytes, .chunks = .init(t.rows / 8, 16) };
                pool.run(&job, repackWorker);
                t.data = dst;
                t.row_bytes = gbytes;
                t.x8 = true;
                if (file_map_len > 0 and orig.ptr != embd.data) platform.adviseDontNeed(orig);
            }
        }

        if (file_map_len > 0) {
            platform.adviseRandom(embd.data[0 .. embd.rows * embd.row_bytes]);
            if (tok_embd_per_layer) |ple| platform.adviseRandom(ple.data[0 .. ple.rows * ple.row_bytes]);
        }

        return cw;
    }
};

fn collectMatmulTensors(
    gpa: Allocator,
    layers: []Layer,
    per_layer_model_proj: *?Tensor,
    output: *Tensor,
    layer_backends: ?[]const plan_mod.LayerBackend,
) ![]*Tensor {
    var list: std.ArrayList(*Tensor) = .empty;
    errdefer list.deinit(gpa);
    for (layers, 0..) |*L, i| {
        if (layer_backends) |lb| {
            if (lb[i] == .vulkan) continue;
        }
        switch (L.mixer) {
            .attention => |*A| {
                try list.appendSlice(gpa, &.{ &A.wq, &A.wo });
                if (A.wk) |*wk| try list.append(gpa, wk);
                if (A.wv) |*wv| try list.append(gpa, wv);
                if (A.gate) |*g| try list.append(gpa, g);
            },
            .shortconv => |*C| try list.appendSlice(gpa, &.{ &C.in_proj, &C.out_proj }),
            .mla => |*M| {
                try list.appendSlice(gpa, &.{ &M.wkv_a, &M.wkv_b, &M.wo });
                if (M.wq_a) |*wa| try list.append(gpa, wa);
                if (M.wq_b) |*wb| try list.append(gpa, wb);
                if (M.wq) |*wq| try list.append(gpa, wq);
            },
        }
        switch (L.ffn) {
            .dense => |*d| try list.appendSlice(gpa, &.{ &d.w_gate, &d.w_up, &d.w_down }),
            .moe => |*m| {
                try list.append(gpa, &m.router);
                for (m.experts) |*exp| {
                    try list.appendSlice(gpa, &.{ &exp.w_gate, &exp.w_up, &exp.w_down });
                }
                if (m.shared) |*sh| {
                    try list.appendSlice(gpa, &.{ &sh.w_gate, &sh.w_up, &sh.w_down });
                }
            },
        }
        if (L.inp_gate) |*g| try list.append(gpa, g);
        if (L.proj) |*p| try list.append(gpa, p);
    }
    if (per_layer_model_proj.*) |*p| try list.append(gpa, p);
    try list.append(gpa, output);
    return list.toOwnedSlice(gpa);
}

fn convertDenseFfn(raw: tensor_mod.RawDenseFfn) DenseFfn {
    return .{
        .w_gate = Tensor.fromRaw(raw.w_gate),
        .w_up = Tensor.fromRaw(raw.w_up),
        .w_down = Tensor.fromRaw(raw.w_down),
    };
}

pub const CpuModel = struct {
    file: gguf.File,
    arch_prefix: []const u8 = "",
    cfg: Config,
    /// Token embeddings, read row-wise straight from the mapped file.
    embd: Tensor,
    output: Tensor,
    tok_embd_per_layer: ?Tensor = null,
    per_layer_model_proj: ?Tensor = null,
    per_layer_proj_norm: ?[]const f32 = null,
    out_norm: []const f32,
    layers: []Layer,
    n_initialized_layers: usize = 0,
    inv_freq: []f32,
    /// RoPE frequencies of sliding-window layers (empty when there are none).
    inv_freq_swa: []f32 = &.{},
    rope_factors: ?[]const f32 = null,
    n_attn_layers: usize = 0,
    n_conv_layers: usize = 0,
    owned: std.ArrayList([]f32) = .empty,
    cpu_weights: CpuWeights = .{},
    vk_weights: vk_backend.OptionalWeights = .{},

    pub inline fn gpuLayerCount(self: *const CpuModel) usize {
        return self.vk_weights.gpuLayerCount();
    }

    pub inline fn isGpuLayer(self: *const CpuModel, il: usize) bool {
        return self.vk_weights.isGpuLayer(il);
    }

    pub inline fn gpuDeviceName(self: *const CpuModel) []const u8 {
        return self.vk_weights.deviceName();
    }

    /// Consume a backend-agnostic `ModelDesc` and materialize CPU weights.
    /// On error, `desc` remains untouched so its caller retains ownership.
    pub fn fromDesc(gpa: Allocator, desc: anytype, pool: *Pool, opts: LoadOptions) !*CpuModel {
        const self = try gpa.create(CpuModel);
        errdefer gpa.destroy(self);

        const layers = try gpa.alloc(Layer, desc.layers.len);
        var n_init: usize = 0;
        errdefer {
            for (layers[0..n_init]) |*L| {
                switch (L.ffn) {
                    .dense => {},
                    .moe => |*m| gpa.free(m.experts),
                }
            }
            gpa.free(layers);
        }

        for (desc.layers, 0..) |*RL, i| {
            const mixer: @TypeOf(layers[i].mixer) = switch (RL.mixer) {
                .attention => |*RA| .{ .attention = .{
                    .wq = Tensor.fromRaw(RA.wq),
                    .wk = if (RA.wk) |wk| Tensor.fromRaw(wk) else null,
                    .wv = if (RA.wv) |wv| Tensor.fromRaw(wv) else null,
                    .wo = Tensor.fromRaw(RA.wo),
                    .gate = if (RA.gate) |g| Tensor.fromRaw(g) else null,
                    .bq = RA.bq,
                    .bk = RA.bk,
                    .bv = RA.bv,
                    .q_norm = RA.q_norm,
                    .k_norm = RA.k_norm,
                    .n_kv_heads = RA.n_kv_heads,
                    .swa = RA.swa,
                    .kv_slot = RA.kv_slot,
                    .head_dim = RA.head_dim,
                    .q_dim = RA.q_dim,
                    .kv_dim = RA.kv_dim,
                    .attn_scale = RA.attn_scale,
                    .n_rot = RA.n_rot,
                    .has_kv = RA.has_kv,
                    .v_norm = RA.v_norm,
                } },
                .shortconv => |*RC| .{ .shortconv = .{
                    .in_proj = Tensor.fromRaw(RC.in_proj),
                    .out_proj = Tensor.fromRaw(RC.out_proj),
                    .kernel = RC.kernel,
                    .slot = RC.slot,
                } },
                .mla => |*RM| .{ .mla = .{
                    .wq_a = if (RM.wq_a) |w| Tensor.fromRaw(w) else null,
                    .wq_b = if (RM.wq_b) |w| Tensor.fromRaw(w) else null,
                    .wq = if (RM.wq) |w| Tensor.fromRaw(w) else null,
                    .wkv_a = Tensor.fromRaw(RM.wkv_a),
                    .wkv_b = Tensor.fromRaw(RM.wkv_b),
                    .wo = Tensor.fromRaw(RM.wo),
                    .q_a_norm = RM.q_a_norm,
                    .kv_a_norm = RM.kv_a_norm,
                    .kv_slot = RM.kv_slot,
                    .kv_lora_rank = RM.kv_lora_rank,
                    .qk_nope_head_dim = RM.qk_nope_head_dim,
                    .qk_rope_head_dim = RM.qk_rope_head_dim,
                    .v_head_dim = RM.v_head_dim,
                    .attn_scale = RM.attn_scale,
                } },
            };

            const ffn: Ffn = switch (RL.ffn) {
                .dense => |RD| .{ .dense = convertDenseFfn(RD) },
                .moe => |*RM| blk: {
                    const experts = try gpa.alloc(Expert, RM.experts.len);
                    for (RM.experts, 0..) |re, ei| {
                        experts[ei] = .{
                            .w_gate = Tensor.fromRaw(re.w_gate),
                            .w_up = Tensor.fromRaw(re.w_up),
                            .w_down = Tensor.fromRaw(re.w_down),
                        };
                    }
                    break :blk .{ .moe = .{
                        .router = Tensor.fromRaw(RM.router),
                        .experts = experts,
                        .shared = if (RM.shared) |sh| convertDenseFfn(sh) else null,
                        .shared_gate = RM.shared_gate,
                    } };
                },
            };

            layers[i] = .{
                .attn_norm = RL.attn_norm,
                .ffn_norm = RL.ffn_norm,
                .post_mix_norm = RL.post_mix_norm,
                .post_ffn_norm = RL.post_ffn_norm,
                .mixer = mixer,
                .ffn = ffn,
                .inp_gate = if (RL.inp_gate) |g| Tensor.fromRaw(g) else null,
                .proj = if (RL.proj) |p| Tensor.fromRaw(p) else null,
                .per_layer_post_norm = RL.per_layer_post_norm,
                .layer_output_scale = RL.layer_output_scale,
            };
            n_init += 1;
        }

        const embd = Tensor.fromRaw(desc.embd);
        var output = Tensor.fromRaw(desc.output);
        const tok_embd_per_layer = if (desc.tok_embd_per_layer) |p| Tensor.fromRaw(p) else null;
        var per_layer_model_proj = if (desc.per_layer_model_proj) |p| Tensor.fromRaw(p) else null;

        var vk_w: vk_backend.OptionalWeights = .{};
        errdefer vk_w.deinit(gpa);
        var layer_backends_slice: ?[]const plan_mod.LayerBackend = null;
        if (vk_backend.enabled and opts.gpu_layers > 0) {
            const lb = try plan_mod.planLayerBackends(gpa, desc.layers, opts.gpu_layers, vk_backend.supportsLayer);
            var n_gpu: usize = 0;
            for (lb) |b| if (b == .vulkan) {
                n_gpu += 1;
            };
            if (n_gpu > 0) {
                errdefer gpa.free(lb);
                vk_w.ptr = try vk_backend.VulkanWeights.create(gpa, desc.layers, lb);
                layer_backends_slice = lb;
            } else {
                gpa.free(lb);
            }
        }

        const ts = try collectMatmulTensors(gpa, layers, &per_layer_model_proj, &output, layer_backends_slice);
        defer gpa.free(ts);

        const cw = try CpuWeights.prepare(
            gpa,
            ts,
            &embd,
            if (tok_embd_per_layer) |*p| p else null,
            &output,
            desc.file.map.len,
            pool,
            opts.repack,
            opts.prune_vocab,
        );

        // Nothing below can fail: transfer ownership of file/owned/rope buffers from desc.
        self.* = .{
            .file = desc.file,
            .arch_prefix = desc.arch_prefix,
            .cfg = desc.cfg,
            .embd = embd,
            .output = output,
            .tok_embd_per_layer = tok_embd_per_layer,
            .per_layer_model_proj = per_layer_model_proj,
            .per_layer_proj_norm = desc.per_layer_proj_norm,
            .out_norm = desc.out_norm,
            .layers = layers,
            .n_initialized_layers = layers.len,
            .inv_freq = desc.inv_freq,
            .inv_freq_swa = desc.inv_freq_swa,
            .rope_factors = desc.rope_factors,
            .n_attn_layers = desc.n_attn_layers,
            .n_conv_layers = desc.n_conv_layers,
            .owned = desc.owned,
            .cpu_weights = cw,
            .vk_weights = vk_w,
        };

        for (desc.layers[0..desc.n_initialized_layers]) |*RL| {
            switch (RL.ffn) {
                .dense => {},
                .moe => |*m| gpa.free(m.experts),
            }
        }
        if (desc.layers.len > 0) gpa.free(desc.layers);
        gpa.destroy(desc);

        return self;
    }

    pub fn deinit(self: *CpuModel, gpa: Allocator) void {
        for (self.owned.items) |b| gpa.free(b);
        self.owned.deinit(gpa);
        for (self.layers[0..self.n_initialized_layers]) |*L| {
            switch (L.ffn) {
                .dense => {},
                .moe => |*m| gpa.free(m.experts),
            }
        }
        if (self.layers.len > 0) gpa.free(self.layers);
        gpa.free(self.inv_freq);
        gpa.free(self.inv_freq_swa);
        self.cpu_weights.deinit(gpa);
        self.vk_weights.deinit(gpa);
        self.file.deinit(gpa);
    }

    pub fn destroy(self: *CpuModel, gpa: Allocator) void {
        self.deinit(gpa);
        gpa.destroy(self);
    }

    /// KV heads of layer `i`; 0 marks a short-convolution layer.
    pub fn layerKvHeads(self: *const CpuModel, i: usize) usize {
        return config_mod.layerKvHeads(&self.file, self.arch_prefix, i);
    }
};

pub const Model = CpuModel;

test "CpuWeights.prepare repacks raw tensors into x8 and matches ScalarRef" {
    const ref_scalar = @import("../ref/scalar.zig");
    const quant = @import("quant.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const rows: usize = 16;
    const cols: usize = 512;
    const nt: usize = 2;

    inline for ([_]gguf.GgmlType{ .q4_k, .q8_0 }) |typ| {
        const l = typ.layout().?;
        const nb = cols / l.block;
        const row_bytes = nb * l.bytes;

        var prng = std.Random.DefaultPrng.init(@as(u64, @backingInt(typ)) * 977 + 5);
        const r = prng.random();

        const raw_buf = try gpa.alignedAlloc(u8, .@"64", rows * row_bytes);
        defer gpa.free(raw_buf);
        r.bytes(raw_buf);
        const putF16 = struct {
            fn f(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.f;
        for (0..rows) |row| {
            const rb = raw_buf[row * row_bytes ..][0..row_bytes];
            for (0..nb) |b| {
                const blk = rb[b * l.bytes ..][0..l.bytes];
                switch (typ) {
                    .q4_k => {
                        putF16(blk[0..2], 0.02 + r.float(f32) * 0.04);
                        putF16(blk[2..4], 0.02 + r.float(f32) * 0.04);
                    },
                    .q8_0 => putF16(blk[0..2], 0.02 + r.float(f32) * 0.04),
                    else => unreachable,
                }
            }
        }

        const raw_t: RawTensor = .{
            .typ = typ,
            .data = raw_buf.ptr,
            .rows = rows,
            .cols = cols,
            .row_bytes = row_bytes,
        };

        // 1. use_repack = false keeps x8=false and allocates no region
        var t_no_repack = Tensor.fromRaw(raw_t);
        var ts_no = [_]*Tensor{&t_no_repack};
        var dummy_embd = Tensor.fromRaw(raw_t);
        var cw_no = try CpuWeights.prepare(gpa, &ts_no, &dummy_embd, null, &t_no_repack, 0, pool, false, false);
        defer cw_no.deinit(gpa);
        try std.testing.expect(!t_no_repack.x8);
        try std.testing.expect(cw_no.weights == null);

        // 2. use_repack = true moves tensor into huge-page x8 buffer and matches ScalarRef
        var t_x8 = Tensor.fromRaw(raw_t);
        var ts_yes = [_]*Tensor{&t_x8};
        var cw_yes = try CpuWeights.prepare(gpa, &ts_yes, &dummy_embd, null, &t_x8, 0, pool, true, false);
        defer cw_yes.deinit(gpa);
        try std.testing.expect(t_x8.x8);
        try std.testing.expect(cw_yes.weights != null);

        var act = try matmul_mod.Act.init(gpa, cols, nt);
        defer act.deinit(gpa);
        act.reset(nt);
        for (0..nt * cols) |i| act.f[i] = r.floatNorm(f32);

        const out_simd = try gpa.alloc(f32, nt * rows);
        defer gpa.free(out_simd);
        matmul_mod.matmul(pool, &.{.{ .w = &t_x8, .out = out_simd.ptr, .stride = rows }}, &act);

        const qact_f = try gpa.alloc(f32, nt * cols);
        defer gpa.free(qact_f);
        const kind = quant.actKind(typ);
        for (0..nt) |t| {
            switch (kind) {
                .q8k => {
                    const bs = act.q8k[t * (cols / 256) ..];
                    for (qact_f[t * cols ..][0..cols], 0..) |*d, i| d.* = bs[i / 256].d * @as(f32, @floatFromInt(bs[i / 256].qs[i % 256]));
                },
                .q8b => {
                    const bs = act.q8b[t * (cols / 32) ..];
                    for (qact_f[t * cols ..][0..cols], 0..) |*d, i| d.* = bs[i / 32].d * @as(f32, @floatFromInt(bs[i / 32].qs[i % 32]));
                },
                .f32 => unreachable,
            }
        }
        const out_ref = try gpa.alloc(f32, nt * rows);
        defer gpa.free(out_ref);
        ref_scalar.matmulRaw(typ, raw_buf.ptr, rows, cols, row_bytes, qact_f, nt, out_ref, rows, false);

        var wf: [cols]f32 = undefined;
        for (0..rows) |row| {
            quant.dequantRow(typ, raw_t.row(row), &wf);
            for (0..nt) |t| {
                var mag: f64 = 0.0;
                for (wf, act.f[t * cols ..][0..cols]) |wv, xv| mag += @abs(@as(f64, wv) * @as(f64, xv));
                const diff = @abs(@as(f64, out_simd[t * rows + row]) - @as(f64, out_ref[t * rows + row]));
                try std.testing.expect(diff <= 1e-4 * mag + 1e-4);
            }
        }
    }
}
