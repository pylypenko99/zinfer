//! GGUF model loading and backend-agnostic layer/tensor binding (`ModelDesc`).
//!
//! Zero dependency on CPU weight repacking, SIMD, or thread pools. Backend-specific
//! materialization (such as CPU x8 repacking and `output_coarse`) happens downstream
//! in `cpu_weights.zig` (or future GPU backends).

const std = @import("std");
const gguf = @import("../core/gguf.zig");
const config_mod = @import("../core/config.zig");
const tensor_mod = @import("../core/tensor.zig");
const quant = @import("../backend/cpu/quant.zig");
const rope_mod = @import("../backend/cpu/rope.zig");

const Allocator = std.mem.Allocator;

pub const RawTensor = tensor_mod.RawTensor;
pub const Config = config_mod.Config;
pub const LoadOptions = config_mod.LoadOptions;
pub const max_layers = config_mod.max_layers;

pub const DenseFfnOf = tensor_mod.DenseFfnOf;
pub const ExpertOf = tensor_mod.ExpertOf;
pub const MoEFfnOf = tensor_mod.MoEFfnOf;
pub const FfnOf = tensor_mod.FfnOf;
pub const AttentionOf = tensor_mod.AttentionOf;
pub const ShortConvOf = tensor_mod.ShortConvOf;
pub const MlaAttentionOf = tensor_mod.MlaAttentionOf;
pub const LayerOf = tensor_mod.LayerOf;

pub const RawDenseFfn = tensor_mod.RawDenseFfn;
pub const RawExpert = tensor_mod.RawExpert;
pub const RawMoEFfn = tensor_mod.RawMoEFfn;
pub const RawFfn = tensor_mod.RawFfn;
pub const RawAttention = tensor_mod.RawAttention;
pub const RawShortConv = tensor_mod.RawShortConv;
pub const RawMlaAttention = tensor_mod.RawMlaAttention;
pub const RawLayer = tensor_mod.RawLayer;

pub const ModelDesc = struct {
    file: gguf.File,
    arch_prefix: []const u8 = "",
    cfg: Config,
    /// Token embeddings, read row-wise straight from the mapped file.
    embd: RawTensor,
    output: RawTensor,
    tok_embd_per_layer: ?RawTensor = null,
    per_layer_model_proj: ?RawTensor = null,
    per_layer_proj_norm: ?[]const f32 = null,
    out_norm: []const f32,
    layers: []RawLayer,
    n_initialized_layers: usize = 0,
    inv_freq: []f32,
    /// RoPE frequencies of sliding-window layers (empty when there are none).
    inv_freq_swa: []f32 = &.{},
    rope_factors: ?[]const f32 = null,
    n_attn_layers: usize = 0,
    n_conv_layers: usize = 0,
    owned: std.ArrayList([]f32) = .empty,

    pub fn open(gpa: Allocator, io: std.Io, path: []const u8) !*ModelDesc {
        const self = try gpa.create(ModelDesc);
        errdefer gpa.destroy(self);
        self.* = .{
            .file = try gguf.File.open(gpa, io, path),
            .cfg = undefined,
            .embd = undefined,
            .output = undefined,
            .out_norm = &.{},
            .layers = &.{},
            .n_initialized_layers = 0,
            .inv_freq = &.{},
        };
        errdefer self.deinit(gpa);
        try self.readConfig();
        try self.bindTensors(gpa);
        try self.buildRope(gpa);
        return self;
    }

    pub fn deinit(self: *ModelDesc, gpa: Allocator) void {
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
        self.file.deinit(gpa);
    }

    pub fn destroy(self: *ModelDesc, gpa: Allocator) void {
        self.deinit(gpa);
        gpa.destroy(self);
    }

    fn readConfig(self: *ModelDesc) !void {
        const parsed = try config_mod.parse(&self.file);
        self.arch_prefix = parsed.arch_prefix;
        self.cfg = parsed.cfg;
    }

    /// KV heads of layer `i`; 0 marks a short-convolution layer. The GGUF
    /// value is either one integer or a per-layer array.
    pub fn layerKvHeads(self: *const ModelDesc, i: usize) usize {
        return config_mod.layerKvHeads(&self.file, self.arch_prefix, i);
    }

    fn layerIsSwa(self: *const ModelDesc, i: usize) bool {
        return config_mod.layerIsSwa(&self.file, self.arch_prefix, &self.cfg, i);
    }

    fn layerFfnDim(self: *const ModelDesc, i: usize) usize {
        return config_mod.layerFfnDim(&self.file, self.arch_prefix, &self.cfg, i);
    }

    fn optScalar(self: *ModelDesc, name: []const u8) ?f32 {
        const ti = self.file.tensors.get(name) orelse return null;
        if (ti.typ != .f32 or ti.nelems() != @as(?u64, 1) or ti.data.len < 4) return null;
        return @bitCast(std.mem.readInt(u32, ti.data[0..4], .little));
    }

    fn tensor(self: *ModelDesc, name: []const u8, cols: usize, rows: ?usize) !RawTensor {
        const ti = self.file.tensors.get(name) orelse {
            std.log.err("missing tensor {s}", .{name});
            return error.MissingTensor;
        };
        if (!quant.isSupported(ti.typ)) {
            std.log.err("tensor {s}: unsupported type {d} (supported: F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K)", .{ name, @backingInt(ti.typ) });
            return error.UnsupportedTensorType;
        }
        if (ti.dims[0] != cols or (rows != null and ti.dims[1] != rows.?) or ti.n_dims > 2) {
            std.log.err("tensor {s}: unexpected shape {any}", .{ name, ti.dims[0..ti.n_dims] });
            return error.BadTensorShape;
        }
        if (cols % 256 != 0 and quant.actKind(ti.typ) == .q8k) return error.BadTensorShape;
        return .{
            .typ = ti.typ,
            .data = ti.data.ptr,
            .rows = @intCast(ti.dims[1]),
            .cols = cols,
            .row_bytes = ti.typ.rowBytes(cols) orelse return error.BadTensorShape,
        };
    }

    fn vector(self: *ModelDesc, gpa: Allocator, name: []const u8, n: usize) ![]const f32 {
        const t = try self.tensor(name, n, 1);
        if (t.typ == .f32 and std.mem.isAligned(@intFromPtr(t.data), @alignOf(f32))) {
            return @as([*]const f32, @ptrCast(@alignCast(t.data)))[0..n];
        }
        const buf = try gpa.alloc(f32, n);
        errdefer gpa.free(buf);
        if (t.typ == .f32) {
            @memcpy(std.mem.sliceAsBytes(buf), t.data[0 .. n * 4]);
        } else {
            quant.dequantRow(t.typ, t.data, buf);
        }
        try self.owned.append(gpa, buf);
        return buf;
    }

    fn optVector(self: *ModelDesc, gpa: Allocator, name: []const u8, n: usize) !?[]const f32 {
        if (!self.file.tensors.contains(name)) return null;
        return try self.vector(gpa, name, n);
    }

    fn bindTensors(self: *ModelDesc, gpa: Allocator) !void {
        const c = &self.cfg;
        self.embd = try self.tensor("token_embd.weight", c.dim, null);
        if (self.embd.rows == 0 or self.embd.rows > std.math.maxInt(u32)) return error.InvalidConfig;
        c.vocab = self.embd.rows;
        self.output = if (self.file.tensors.contains("output.weight"))
            try self.tensor("output.weight", c.dim, c.vocab)
        else
            self.embd;
        self.out_norm = try self.vector(gpa, c.out_norm_name, c.dim);
        if (c.n_embd_per_layer > 0) {
            const total_ple_dim = std.math.mul(usize, c.n_embd_per_layer, c.n_layers) catch return error.InvalidConfig;
            self.tok_embd_per_layer = try self.tensor("per_layer_token_embd.weight", total_ple_dim, c.vocab);
            self.per_layer_model_proj = try self.tensor("per_layer_model_proj.weight", c.dim, total_ple_dim);
            self.per_layer_proj_norm = try self.vector(gpa, "per_layer_proj_norm.weight", c.n_embd_per_layer);
        }
        self.layers = try gpa.alloc(RawLayer, c.n_layers);
        @memset(std.mem.sliceAsBytes(self.layers), 0);
        self.n_initialized_layers = 0;
        if (c.n_layers > max_layers) return error.InvalidConfig;
        var nb: [256]u8 = undefined;
        var kv_source: [max_layers]usize = undefined;
        for (0..c.n_layers) |i| kv_source[i] = i;
        if (c.shared_kv_layers > 0 and c.n_layers > c.shared_kv_layers) {
            const first_shared = c.n_layers - c.shared_kv_layers;
            for (first_shared..c.n_layers) |i| {
                const is_swa = self.layerIsSwa(i);
                const my_kv = self.layerKvHeads(i);
                var src: usize = i;
                var j: usize = i;
                while (j > 0) {
                    j -= 1;
                    if (j < first_shared and self.layerKvHeads(j) == my_kv and my_kv > 0 and self.layerIsSwa(j) == is_swa) {
                        src = j;
                        break;
                    }
                }
                if (src == i) return error.InvalidConfig;
                kv_source[i] = src;
            }
        }
        var layer_kv_slots: [max_layers]?usize = @splat(null);
        for (self.layers, 0..) |*L, i| {
            const n = struct {
                fn f(buf: []u8, l: usize, comptime s: []const u8) []const u8 {
                    return std.fmt.bufPrint(buf, "blk.{d}." ++ s, .{l}) catch unreachable;
                }
            }.f;
            var experts_alloc: ?[]RawExpert = null;
            errdefer if (experts_alloc) |ex| gpa.free(ex);

            var layer_ffn: RawFfn = undefined;
            if (c.n_experts > 0) {
                const experts = try gpa.alloc(RawExpert, c.n_experts);
                experts_alloc = experts;
                const gate_exps_name = n(&nb, i, "ffn_gate_exps.weight");
                if (self.file.tensors.contains(gate_exps_name)) {
                    const g_info = self.file.tensors.get(gate_exps_name) orelse return error.MissingTensor;
                    const u_info = self.file.tensors.get(n(&nb, i, "ffn_up_exps.weight")) orelse return error.MissingTensor;
                    const d_info = self.file.tensors.get(n(&nb, i, "ffn_down_exps.weight")) orelse return error.MissingTensor;
                    if (!quant.isSupported(g_info.typ) or !quant.isSupported(u_info.typ) or !quant.isSupported(d_info.typ)) {
                        return error.UnsupportedTensorType;
                    }
                    if (g_info.n_dims != 3 or u_info.n_dims != 3 or d_info.n_dims != 3 or
                        g_info.dims[0] != c.dim or g_info.dims[1] != c.expert_feed_forward_length or g_info.dims[2] != c.n_experts or
                        u_info.dims[0] != c.dim or u_info.dims[1] != c.expert_feed_forward_length or u_info.dims[2] != c.n_experts or
                        d_info.dims[0] != c.expert_feed_forward_length or d_info.dims[1] != c.dim or d_info.dims[2] != c.n_experts)
                    {
                        return error.BadTensorShape;
                    }
                    if ((c.dim % 256 != 0 and (quant.actKind(g_info.typ) == .q8k or quant.actKind(u_info.typ) == .q8k)) or
                        (c.expert_feed_forward_length % 256 != 0 and quant.actKind(d_info.typ) == .q8k))
                    {
                        return error.BadTensorShape;
                    }
                    const g_row_bytes = g_info.typ.rowBytes(c.dim) orelse return error.BadTensorShape;
                    const u_row_bytes = u_info.typ.rowBytes(c.dim) orelse return error.BadTensorShape;
                    const d_row_bytes = d_info.typ.rowBytes(c.expert_feed_forward_length) orelse return error.BadTensorShape;
                    const g_slice_bytes = std.math.mul(usize, c.expert_feed_forward_length, g_row_bytes) catch return error.BadTensorShape;
                    const u_slice_bytes = std.math.mul(usize, c.expert_feed_forward_length, u_row_bytes) catch return error.BadTensorShape;
                    const d_slice_bytes = std.math.mul(usize, c.dim, d_row_bytes) catch return error.BadTensorShape;
                    const g_total = std.math.mul(usize, c.n_experts, g_slice_bytes) catch return error.BadTensorShape;
                    const u_total = std.math.mul(usize, c.n_experts, u_slice_bytes) catch return error.BadTensorShape;
                    const d_total = std.math.mul(usize, c.n_experts, d_slice_bytes) catch return error.BadTensorShape;
                    if (g_info.data.len < g_total or u_info.data.len < u_total or d_info.data.len < d_total) {
                        return error.BadTensorShape;
                    }

                    for (0..c.n_experts) |e| {
                        experts[e] = .{
                            .w_gate = .{
                                .typ = g_info.typ,
                                .data = g_info.data.ptr + e * g_slice_bytes,
                                .rows = c.expert_feed_forward_length,
                                .cols = c.dim,
                                .row_bytes = g_row_bytes,
                            },
                            .w_up = .{
                                .typ = u_info.typ,
                                .data = u_info.data.ptr + e * u_slice_bytes,
                                .rows = c.expert_feed_forward_length,
                                .cols = c.dim,
                                .row_bytes = u_row_bytes,
                            },
                            .w_down = .{
                                .typ = d_info.typ,
                                .data = d_info.data.ptr + e * d_slice_bytes,
                                .rows = c.dim,
                                .cols = c.expert_feed_forward_length,
                                .row_bytes = d_row_bytes,
                            },
                        };
                    }
                } else {
                    for (0..c.n_experts) |e| {
                        var eb: [96]u8 = undefined;
                        const ne = struct {
                            fn f(buf: []u8, l: usize, comptime s: []const u8, exp_idx: usize) []const u8 {
                                return std.fmt.bufPrint(buf, "blk.{d}." ++ s ++ ".{d}.weight", .{ l, exp_idx }) catch unreachable;
                            }
                        }.f;
                        experts[e] = .{
                            .w_gate = try self.tensor(ne(&eb, i, "ffn_gate", e), c.dim, c.expert_feed_forward_length),
                            .w_up = try self.tensor(ne(&eb, i, "ffn_up", e), c.dim, c.expert_feed_forward_length),
                            .w_down = try self.tensor(ne(&eb, i, "ffn_down", e), c.expert_feed_forward_length, c.dim),
                        };
                    }
                }
                const router = try self.tensor(n(&nb, i, "ffn_gate_inp.weight"), c.dim, c.n_experts);
                var nb_g: [256]u8 = undefined;
                var nb_u: [256]u8 = undefined;
                var nb_d: [256]u8 = undefined;
                const shared_gate_name = n(&nb_g, i, "ffn_gate_shexp.weight");
                const has_shared_shexp = self.file.tensors.contains(shared_gate_name);
                const has_shexp = has_shared_shexp or (c.n_shared_experts > 0 and self.file.tensors.contains(n(&nb_u, i, "ffn_gate.weight")));
                const shared: ?RawDenseFfn = if (has_shexp) blk: {
                    const sg_name = if (has_shared_shexp) shared_gate_name else n(&nb_g, i, "ffn_gate.weight");
                    const su_name = if (self.file.tensors.contains(n(&nb_u, i, "ffn_up_shexp.weight"))) n(&nb_u, i, "ffn_up_shexp.weight") else n(&nb_u, i, "ffn_up.weight");
                    const sd_name = if (self.file.tensors.contains(n(&nb_d, i, "ffn_down_shexp.weight"))) n(&nb_d, i, "ffn_down_shexp.weight") else n(&nb_d, i, "ffn_down.weight");
                    const sh_ffn_dim = c.expert_shared_feed_forward_length;
                    break :blk RawDenseFfn{
                        .w_gate = try self.tensor(sg_name, c.dim, sh_ffn_dim),
                        .w_up = try self.tensor(su_name, c.dim, sh_ffn_dim),
                        .w_down = try self.tensor(sd_name, sh_ffn_dim, c.dim),
                    };
                } else null;
                const shared_gate = try self.optVector(gpa, n(&nb_g, i, "ffn_gate_inp_shexp.weight"), c.dim);

                layer_ffn = .{ .moe = .{
                    .router = router,
                    .experts = experts,
                    .shared = shared,
                    .shared_gate = shared_gate,
                } };
            } else {
                const l_ffn_dim = self.layerFfnDim(i);
                layer_ffn = .{ .dense = .{
                    .w_gate = try self.tensor(n(&nb, i, "ffn_gate.weight"), c.dim, l_ffn_dim),
                    .w_up = try self.tensor(n(&nb, i, "ffn_up.weight"), c.dim, l_ffn_dim),
                    .w_down = try self.tensor(n(&nb, i, "ffn_down.weight"), l_ffn_dim, c.dim),
                } };
            }
            L.* = .{
                .attn_norm = try self.vector(gpa, n(&nb, i, "attn_norm.weight"), c.dim),
                .ffn_norm = try self.vector(gpa, n(&nb, i, "ffn_norm.weight"), c.dim),
                .post_mix_norm = try self.optVector(gpa, n(&nb, i, "post_attention_norm.weight"), c.dim),
                .post_ffn_norm = try self.optVector(gpa, n(&nb, i, "post_ffw_norm.weight"), c.dim),
                .mixer = undefined,
                .ffn = layer_ffn,
            };
            const kv = self.layerKvHeads(i);
            if (kv == 0) {
                L.mixer = .{ .shortconv = .{
                    .in_proj = try self.tensor(n(&nb, i, "shortconv.in_proj.weight"), c.dim, 3 * c.dim),
                    .out_proj = try self.tensor(n(&nb, i, "shortconv.out_proj.weight"), c.dim, c.dim),
                    .kernel = try self.convKernel(gpa, n(&nb, i, "shortconv.conv.weight")),
                    .slot = self.n_conv_layers,
                } };
                self.n_conv_layers += 1;
            } else {
                const is_swa = self.layerIsSwa(i);
                const is_shared = (c.shared_kv_layers > 0 and i >= c.n_layers - c.shared_kv_layers);
                const has_kv = !is_shared;
                const kv_slot: usize = if (has_kv) blk: {
                    const slot = self.n_attn_layers;
                    layer_kv_slots[i] = slot;
                    self.n_attn_layers += 1;
                    break :blk slot;
                } else layer_kv_slots[kv_source[i]] orelse return error.InvalidConfig;
                const l_hd = if (is_swa) c.effectiveHeadDimSwa() else c.head_dim;
                const l_q_dim = std.math.mul(usize, c.n_heads, l_hd) catch return error.InvalidConfig;
                const l_kv_dim = std.math.mul(usize, kv, l_hd) catch return error.InvalidConfig;
                const l_n_rot = if (is_swa) c.effectiveNRotSwa() else c.n_rot;
                const l_attn_scale: f32 = c.attn_scale_override orelse (1.0 / @sqrt(@as(f32, @floatFromInt(l_hd))));

                if (self.file.tensors.contains(n(&nb, i, "attn_kv_a_mqa.weight"))) {
                    std.log.err("DeepSeek MLA latent projections (attn_kv_a_mqa) detected on layer {d}. Full end-to-end MLA graph execution is under development.", .{i});
                    return error.UnsupportedArchitecture;
                }

                L.mixer = .{ .attention = .{
                    .wq = try self.tensor(n(&nb, i, "attn_q.weight"), c.dim, l_q_dim),
                    .wk = if (has_kv) try self.tensor(n(&nb, i, "attn_k.weight"), c.dim, l_kv_dim) else null,
                    .wv = if (has_kv) try self.tensor(n(&nb, i, "attn_v.weight"), c.dim, l_kv_dim) else null,
                    .wo = try self.tensor(n(&nb, i, "attn_output.weight"), l_q_dim, c.dim),
                    .gate = if (self.file.tensors.contains(n(&nb, i, "attn_gate.weight"))) try self.tensor(n(&nb, i, "attn_gate.weight"), c.dim, c.n_heads) else null,
                    .bq = try self.optVector(gpa, n(&nb, i, "attn_q.bias"), l_q_dim),
                    .bk = try self.optVector(gpa, n(&nb, i, "attn_k.bias"), l_kv_dim),
                    .bv = try self.optVector(gpa, n(&nb, i, "attn_v.bias"), l_kv_dim),
                    .q_norm = try self.optVector(gpa, n(&nb, i, "attn_q_norm.weight"), l_hd),
                    .k_norm = try self.optVector(gpa, n(&nb, i, "attn_k_norm.weight"), l_hd),
                    .n_kv_heads = kv,
                    .swa = is_swa,
                    .kv_slot = kv_slot,
                    .head_dim = l_hd,
                    .q_dim = l_q_dim,
                    .kv_dim = l_kv_dim,
                    .attn_scale = l_attn_scale,
                    .n_rot = l_n_rot,
                    .has_kv = has_kv,
                    .v_norm = c.v_norm,
                } };
            }
            if (c.n_embd_per_layer > 0) {
                L.inp_gate = if (self.file.tensors.contains(n(&nb, i, "inp_gate.weight"))) try self.tensor(n(&nb, i, "inp_gate.weight"), c.dim, c.n_embd_per_layer) else null;
                L.proj = if (self.file.tensors.contains(n(&nb, i, "proj.weight"))) try self.tensor(n(&nb, i, "proj.weight"), c.n_embd_per_layer, c.dim) else null;
                L.per_layer_post_norm = try self.optVector(gpa, n(&nb, i, "post_norm.weight"), c.dim);
            }
            L.layer_output_scale = self.optScalar(n(&nb, i, "layer_output_scale.weight"));
            experts_alloc = null;
            self.n_initialized_layers += 1;
        }
    }

    /// Short-conv taps, stored [channel][tap] in GGUF, transposed to [tap][channel].
    fn convKernel(self: *ModelDesc, gpa: Allocator, name: []const u8) ![]const f32 {
        const c = &self.cfg;
        var row: [64]f32 = undefined;
        if (c.conv_kernel > row.len) return error.InvalidConfig;
        const t = try self.tensor(name, c.conv_kernel, c.dim);
        const out = try gpa.alloc(f32, c.conv_kernel * c.dim);
        errdefer gpa.free(out);
        try self.owned.append(gpa, out);
        for (0..c.dim) |ch| {
            quant.dequantRow(t.typ, t.row(ch), row[0..c.conv_kernel]);
            for (0..c.conv_kernel) |k| out[k * c.dim + ch] = row[k];
        }
        return out;
    }

    fn buildRope(self: *ModelDesc, gpa: Allocator) !void {
        const c = &self.cfg;
        const half = c.n_rot / 2;
        const freq_dim = c.effectiveRopeFreqDim();
        self.inv_freq = try gpa.alloc(f32, half);
        if (self.file.tensors.get("rope_freqs.weight")) |rf_ti| {
            const rf_len: usize = @intCast(rf_ti.dims[0]);
            if (rf_len == freq_dim / 2 and rf_len != half) {
                self.rope_factors = (try self.vector(gpa, "rope_freqs.weight", freq_dim / 2))[0..half];
            } else {
                self.rope_factors = try self.vector(gpa, "rope_freqs.weight", half);
            }
        } else {
            self.rope_factors = null;
        }
        // rope_freqs factors belong to the full-attention layers only.
        rope_mod.ropeFreqsDim(c.rope_base, c.rope_scale, self.rope_factors, freq_dim, self.inv_freq);
        if (c.swa_window > 0) {
            const half_swa = c.effectiveNRotSwa() / 2;
            self.inv_freq_swa = try gpa.alloc(f32, half_swa);
            rope_mod.ropeFreqsDim(c.rope_base_swa, c.rope_scale_swa, null, c.effectiveRopeFreqDimSwa(), self.inv_freq_swa);
        }
    }
};
