//! GGUF model loading, layer binding, weight materialization, and x8 repacking.

const std = @import("std");
const platform = @import("platform.zig");
const gguf = @import("gguf.zig");
const config_mod = @import("config.zig");
const quant = @import("quant.zig");
const repack = @import("repack.zig");
const rope_mod = @import("rope.zig");
const pool_mod = @import("pool.zig");
const matmul_mod = @import("matmul.zig");
const lm_head = @import("lm_head.zig");
const moe_mod = @import("moe.zig");

const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;
const Allocator = std.mem.Allocator;

pub const Tensor = matmul_mod.Tensor;
pub const DenseFfn = moe_mod.DenseFfn;
pub const Expert = moe_mod.Expert;
pub const MoEFfn = moe_mod.MoEFfn;
pub const Ffn = moe_mod.Ffn;
pub const Config = config_mod.Config;
pub const LoadOptions = config_mod.LoadOptions;
pub const max_layers = config_mod.max_layers;

pub const Attention = struct {
    wq: Tensor,
    wk: ?Tensor = null,
    wv: ?Tensor = null,
    wo: Tensor,
    /// Per-head sigmoid output gate (LFM3).
    gate: ?Tensor = null,
    bq: ?[]const f32 = null,
    bk: ?[]const f32 = null,
    bv: ?[]const f32 = null,
    q_norm: ?[]const f32 = null,
    k_norm: ?[]const f32 = null,
    n_kv_heads: usize,
    /// Sliding-window layer: local RoPE base and a `swa_window` mask.
    swa: bool = false,
    /// Index of this layer's KV cache region.
    kv_slot: usize,
    head_dim: usize = 0,
    q_dim: usize = 0,
    kv_dim: usize = 0,
    attn_scale: f32 = 1.0,
    n_rot: usize = 0,
    has_kv: bool = true,
};

/// LFM gated short convolution: y = C * conv(B * x), all from one in_proj.
pub const ShortConv = struct {
    in_proj: Tensor,
    out_proj: Tensor,
    /// Depthwise causal kernel, transposed to [tap][channel].
    kernel: []const f32,
    /// Index of this layer's convolution state.
    slot: usize,
};

pub const Layer = struct {
    attn_norm: []const f32,
    ffn_norm: []const f32,
    /// Sandwich norms applied to the mixer / FFN output before the residual add.
    post_mix_norm: ?[]const f32 = null,
    post_ffn_norm: ?[]const f32 = null,
    mixer: union(enum) { attention: Attention, shortconv: ShortConv },
    ffn: Ffn,
    inp_gate: ?Tensor = null,
    proj: ?Tensor = null,
    per_layer_post_norm: ?[]const f32 = null,
    layer_output_scale: ?f32 = null,

    pub inline fn ffnUp(L: *const Layer) *const Tensor {
        return switch (L.ffn) {
            .dense => |*d| &d.w_up,
            .moe => |*m| if (m.experts.len > 0) &m.experts[0].w_up else if (m.shared) |*s| &s.w_up else &m.router,
        };
    }

    pub inline fn ffnDown(L: *const Layer) *const Tensor {
        return switch (L.ffn) {
            .dense => |*d| &d.w_down,
            .moe => |*m| if (m.experts.len > 0) &m.experts[0].w_down else if (m.shared) |*s| &s.w_down else &m.router,
        };
    }
};

pub const Model = struct {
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
    /// Anonymous huge-page region holding every matmul weight.
    weights: ?[]align(std.heap.page_size_min) u8 = null,
    /// 2-bit copy of the output weights (repack.packCoarse layout) for the
    /// coarse pass of two-stage vocab pruning; `output_coarse_bytes` per group.
    output_coarse: ?[]align(64) u8 = null,
    output_coarse_bytes: usize = 0,

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8, pool: *Pool, opts: LoadOptions) !*Model {
        const self = try gpa.create(Model);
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
        try self.materialize(gpa, pool, opts.repack, opts.prune_vocab);
        return self;
    }

    pub fn deinit(self: *Model, gpa: Allocator) void {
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
        if (self.weights) |w| platform.freeAnonymous(w);
        if (self.output_coarse) |c| gpa.free(c);
        self.file.deinit(gpa);
    }

    pub fn destroy(self: *Model, gpa: Allocator) void {
        self.deinit(gpa);
        gpa.destroy(self);
    }

    fn matmulTensors(self: *Model, gpa: Allocator) ![]*Tensor {
        var list: std.ArrayList(*Tensor) = .empty;
        errdefer list.deinit(gpa);
        for (self.layers) |*L| {
            switch (L.mixer) {
                .attention => |*A| {
                    try list.appendSlice(gpa, &.{ &A.wq, &A.wo });
                    if (A.wk) |*wk| try list.append(gpa, wk);
                    if (A.wv) |*wv| try list.append(gpa, wv);
                    if (A.gate) |*g| try list.append(gpa, g);
                },
                .shortconv => |*C| try list.appendSlice(gpa, &.{ &C.in_proj, &C.out_proj }),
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
        if (self.per_layer_model_proj) |*p| try list.append(gpa, p);
        try list.append(gpa, &self.output);
        return list.toOwnedSlice(gpa);
    }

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

    /// Move repacked matmul weights into one huge-page region while leaving
    /// non-repackable weights (and all weights when `!use_repack`) zero-copy in mmap.
    fn materialize(self: *Model, gpa: Allocator, pool: *Pool, use_repack: bool, prune_vocab: bool) !void {
        const ts = try self.matmulTensors(gpa);
        defer gpa.free(ts);
        var total: usize = 0;
        for (ts) |t| {
            if (use_repack and t.canRepack()) {
                total = std.math.add(usize, total, t.materializedBytes(true) catch return error.InvalidGguf) catch return error.InvalidGguf;
            }
        }
        if (total > 0) {
            const max_mat = std.math.add(usize, std.math.mul(usize, self.file.map.len, 4) catch std.math.maxInt(usize), 64 << 20) catch std.math.maxInt(usize);
            if (total > max_mat) return error.InvalidGguf;
            const align_2m: usize = 2 << 20;
            if (total > std.math.maxInt(usize) - (align_2m - 1)) return error.InvalidGguf;
            const len = std.mem.alignForward(usize, total, align_2m);
            self.weights = try platform.allocAnonymous(len);
        }
        // The 2-bit coarse copy of lm_head is quantized from the GGUF rows,
        // before the loop below repacks the output weights.
        if (prune_vocab and use_repack and self.output.canRepack() and self.output.cols % 32 == 0 and self.output.rows / 8 > 512 + 64) {
            const t = &self.output;
            const gbytes = repack.coarseGroupBytes(t.cols);
            const coarse_len = std.math.mul(usize, t.rows / 8, gbytes) catch return error.InvalidGguf;
            const coarse = try gpa.alignedAlloc(u8, .@"64", coarse_len);
            self.output_coarse = coarse;
            self.output_coarse_bytes = gbytes;
            const scratch_len = std.math.mul(usize, pool.nth * 8, t.cols) catch return error.InvalidGguf;
            const scratch = try gpa.alloc(f32, scratch_len);
            defer gpa.free(scratch);
            lm_head.buildOutputCoarse(pool, t, coarse.ptr, gbytes, scratch);
        }
        if (self.weights) |region| {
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
                if (orig.ptr != self.embd.data) platform.adviseDontNeed(orig);
            }
        }
        platform.adviseRandom(self.embd.data[0 .. self.embd.rows * self.embd.row_bytes]);
        if (self.tok_embd_per_layer) |*ple| platform.adviseRandom(ple.data[0 .. ple.rows * ple.row_bytes]);
    }

    fn readConfig(self: *Model) !void {
        const parsed = try config_mod.parse(&self.file);
        self.arch_prefix = parsed.arch_prefix;
        self.cfg = parsed.cfg;
    }

    /// KV heads of layer `i`; 0 marks a short-convolution layer. The GGUF
    /// value is either one integer or a per-layer array.
    pub fn layerKvHeads(self: *const Model, i: usize) usize {
        return config_mod.layerKvHeads(&self.file, self.arch_prefix, i);
    }

    fn layerIsSwa(self: *const Model, i: usize) bool {
        return config_mod.layerIsSwa(&self.file, self.arch_prefix, &self.cfg, i);
    }

    fn layerFfnDim(self: *const Model, i: usize) usize {
        return config_mod.layerFfnDim(&self.file, self.arch_prefix, &self.cfg, i);
    }

    fn optScalar(self: *Model, name: []const u8) ?f32 {
        const ti = self.file.tensors.get(name) orelse return null;
        if (ti.typ != .f32 or ti.nelems() != @as(?u64, 1) or ti.data.len < 4) return null;
        return @bitCast(std.mem.readInt(u32, ti.data[0..4], .little));
    }

    fn tensor(self: *Model, name: []const u8, cols: usize, rows: ?usize) !Tensor {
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

    fn vector(self: *Model, gpa: Allocator, name: []const u8, n: usize) ![]const f32 {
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

    fn optVector(self: *Model, gpa: Allocator, name: []const u8, n: usize) !?[]const f32 {
        if (!self.file.tensors.contains(name)) return null;
        return try self.vector(gpa, name, n);
    }

    fn bindTensors(self: *Model, gpa: Allocator) !void {
        const c = &self.cfg;
        self.embd = try self.tensor("token_embd.weight", c.dim, null);
        if (self.embd.rows == 0 or self.embd.rows > std.math.maxInt(u32)) return error.InvalidConfig;
        c.vocab = self.embd.rows;
        self.output = if (self.file.tensors.contains("output.weight"))
            try self.tensor("output.weight", c.dim, c.vocab)
        else
            self.embd;
        // LFM2 names its final norm token_embd_norm.
        self.out_norm = try self.vector(gpa, if (c.arch == .lfm2) "token_embd_norm.weight" else "output_norm.weight", c.dim);
        if (c.n_embd_per_layer > 0) {
            const total_ple_dim = std.math.mul(usize, c.n_embd_per_layer, c.n_layers) catch return error.InvalidConfig;
            self.tok_embd_per_layer = try self.tensor("per_layer_token_embd.weight", total_ple_dim, c.vocab);
            self.per_layer_model_proj = try self.tensor("per_layer_model_proj.weight", c.dim, total_ple_dim);
            self.per_layer_proj_norm = try self.vector(gpa, "per_layer_proj_norm.weight", c.n_embd_per_layer);
        }
        self.layers = try gpa.alloc(Layer, c.n_layers);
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
            var experts_alloc: ?[]Expert = null;
            errdefer if (experts_alloc) |ex| gpa.free(ex);

            var layer_ffn: Ffn = undefined;
            if (c.n_experts > 0) {
                const experts = try gpa.alloc(Expert, c.n_experts);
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
                const shared: ?DenseFfn = if (has_shexp) blk: {
                    const sg_name = if (has_shared_shexp) shared_gate_name else n(&nb_g, i, "ffn_gate.weight");
                    const su_name = if (self.file.tensors.contains(n(&nb_u, i, "ffn_up_shexp.weight"))) n(&nb_u, i, "ffn_up_shexp.weight") else n(&nb_u, i, "ffn_up.weight");
                    const sd_name = if (self.file.tensors.contains(n(&nb_d, i, "ffn_down_shexp.weight"))) n(&nb_d, i, "ffn_down_shexp.weight") else n(&nb_d, i, "ffn_down.weight");
                    const sh_ffn_dim = c.expert_shared_feed_forward_length;
                    break :blk DenseFfn{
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
                const l_hd = if (c.arch == .gemma4 and is_swa) c.key_length_swa else c.head_dim;
                const l_q_dim = std.math.mul(usize, c.n_heads, l_hd) catch return error.InvalidConfig;
                const l_kv_dim = std.math.mul(usize, kv, l_hd) catch return error.InvalidConfig;
                const l_n_rot = if (c.arch == .gemma4 and is_swa) c.n_rot_swa else c.n_rot;
                const l_attn_scale: f32 = if (c.arch == .gemma4)
                    1.0
                else if (c.arch == .gemma3)
                    c.attn_scale
                else
                    1.0 / @sqrt(@as(f32, @floatFromInt(l_hd)));

                if (c.arch == .deepseek2 or self.file.tensors.contains(n(&nb, i, "attn_kv_a_mqa.weight"))) {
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
    fn convKernel(self: *Model, gpa: Allocator, name: []const u8) ![]const f32 {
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

    fn buildRope(self: *Model, gpa: Allocator) !void {
        const c = &self.cfg;
        const half = c.n_rot / 2;
        self.inv_freq = try gpa.alloc(f32, half);
        if (self.file.tensors.get("rope_freqs.weight")) |rf_ti| {
            const rf_len: usize = @intCast(rf_ti.dims[0]);
            if (c.arch == .gemma4 and rf_len == c.head_dim / 2 and rf_len != half) {
                self.rope_factors = (try self.vector(gpa, "rope_freqs.weight", c.head_dim / 2))[0..half];
            } else {
                self.rope_factors = try self.vector(gpa, "rope_freqs.weight", half);
            }
        } else {
            self.rope_factors = null;
        }
        // rope_freqs factors belong to the full-attention layers only.
        if (c.arch == .gemma4) {
            rope_mod.ropeFreqsDim(c.rope_base, c.rope_scale, self.rope_factors, c.head_dim, self.inv_freq);
        } else {
            rope_mod.ropeFreqs(c.rope_base, c.rope_scale, self.rope_factors, self.inv_freq);
        }
        if (c.swa_window > 0) {
            const half_swa = if (c.arch == .gemma4) c.n_rot_swa / 2 else half;
            self.inv_freq_swa = try gpa.alloc(f32, half_swa);
            if (c.arch == .gemma4) {
                rope_mod.ropeFreqsDim(c.rope_base_swa, c.rope_scale_swa, null, c.key_length_swa, self.inv_freq_swa);
            } else {
                rope_mod.ropeFreqs(c.rope_base_swa, c.rope_scale_swa, null, self.inv_freq_swa);
            }
        }
    }
};
