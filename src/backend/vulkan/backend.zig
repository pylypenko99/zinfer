//! Vulkan 1.1 GPU compute backend (`VulkanBackend`, `VulkanWeights`, `VulkanWorkspace`).
//!
//! When built with `-Dvulkan=false` (default), compiles to zero-cost stubs with
//! zero `libc` or SPIR-V binary overhead.

const std = @import("std");
const build_options = @import("build_options");
const config_mod = @import("../../core/config.zig");
const gguf = @import("../../core/gguf.zig");
const trace = @import("../../core/trace.zig");
const plan_mod = @import("../plan.zig");

pub const enabled: bool = build_options.vulkan;

pub const OptionalWeights = if (enabled) struct {
    ptr: ?*VulkanWeights = null,

    pub fn deinit(self: *@This(), gpa: std.mem.Allocator) void {
        if (self.ptr) |p| {
            p.destroy(gpa);
            self.ptr = null;
        }
    }

    pub inline fn gpuLayerCount(self: *const @This()) usize {
        return if (self.ptr) |p| p.n_gpu_layers else 0;
    }

    pub inline fn isGpuLayer(self: *const @This(), il: usize) bool {
        return if (self.ptr) |p| p.layer_backends[il] == .vulkan else false;
    }

    pub inline fn deviceName(self: *const @This()) []const u8 {
        return if (self.ptr) |p| p.dev.name() else "";
    }
} else struct {
    pub fn deinit(_: *@This(), _: std.mem.Allocator) void {}
    pub inline fn gpuLayerCount(_: *const @This()) usize {
        return 0;
    }
    pub inline fn isGpuLayer(_: *const @This(), _: usize) bool {
        return false;
    }
    pub inline fn deviceName(_: *const @This()) []const u8 {
        return "";
    }
};

pub const OptionalWorkspace = if (enabled) struct {
    ptr: ?*VulkanWorkspace = null,

    pub fn deinit(self: *@This()) void {
        if (self.ptr) |p| {
            p.destroy();
            self.ptr = null;
        }
    }

    pub inline fn hasGpu(self: *const @This()) bool {
        return self.ptr != null;
    }
} else struct {
    pub fn deinit(_: *@This()) void {}
    pub inline fn hasGpu(_: *const @This()) bool {
        return false;
    }
};

pub fn supportsLayer(L: anytype) bool {
    if (!enabled) return false;
    if (L.inp_gate != null or L.proj != null or L.layer_output_scale != null) return false;
    switch (L.mixer) {
        .attention => |*A| {
            if (A.gate != null) return false;
            if (A.head_dim == 0 or A.head_dim > 512 or A.head_dim % 2 != 0) return false;
            if (!device_mod.supportsQuant(A.wq.typ) or !device_mod.supportsQuant(A.wo.typ)) return false;
            if (A.wk) |wk| if (!device_mod.supportsQuant(wk.typ)) return false;
            if (A.wv) |wv| if (!device_mod.supportsQuant(wv.typ)) return false;
        },
        .shortconv, .mla => return false,
    }
    switch (L.ffn) {
        .dense => |*d| {
            if (!device_mod.supportsQuant(d.w_gate.typ) or
                !device_mod.supportsQuant(d.w_up.typ) or
                !device_mod.supportsQuant(d.w_down.typ)) return false;
        },
        .moe => return false,
    }
    return true;
}

const device_mod = if (enabled) @import("device.zig") else struct {};
pub const Device = if (enabled) device_mod.Device else void;

const GgmlType = gguf.GgmlType;
const Config = config_mod.Config;
const LayerBackend = plan_mod.LayerBackend;
const Allocator = std.mem.Allocator;

pub const VulkanWeights = if (!enabled) struct {} else struct {
    const GpuBuf = device_mod.GpuBuf;

    pub const RawGpuMat = struct {
        buf: GpuBuf,
        typ: GgmlType,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    };

    pub const LayerWeights = struct {
        attn_norm: GpuBuf,
        ffn_norm: GpuBuf,
        post_mix_norm: ?GpuBuf = null,
        post_ffn_norm: ?GpuBuf = null,
        wq: RawGpuMat,
        wk: ?RawGpuMat = null,
        wv: ?RawGpuMat = null,
        wo: RawGpuMat,
        bq: ?GpuBuf = null,
        bk: ?GpuBuf = null,
        bv: ?GpuBuf = null,
        q_norm: ?GpuBuf = null,
        k_norm: ?GpuBuf = null,
        w_gate: RawGpuMat,
        w_up: RawGpuMat,
        w_down: RawGpuMat,
        kv_slot: usize,
        n_kv_heads: usize,
        head_dim: usize,
        q_dim: usize,
        kv_dim: usize,
        n_rot: usize,
        attn_scale: f32,
        swa: bool,
        has_kv: bool,
        v_norm: bool,

        fn deinit(self: *LayerWeights, dev: *const Device) void {
            self.attn_norm.deinit(dev);
            self.ffn_norm.deinit(dev);
            if (self.post_mix_norm) |*b| b.deinit(dev);
            if (self.post_ffn_norm) |*b| b.deinit(dev);
            self.wq.buf.deinit(dev);
            if (self.wk) |*m| m.buf.deinit(dev);
            if (self.wv) |*m| m.buf.deinit(dev);
            self.wo.buf.deinit(dev);
            if (self.bq) |*b| b.deinit(dev);
            if (self.bk) |*b| b.deinit(dev);
            if (self.bv) |*b| b.deinit(dev);
            if (self.q_norm) |*b| b.deinit(dev);
            if (self.k_norm) |*b| b.deinit(dev);
            self.w_gate.buf.deinit(dev);
            self.w_up.buf.deinit(dev);
            self.w_down.buf.deinit(dev);
        }
    };

    dev: *Device,
    layer_backends: []LayerBackend,
    layers: []?LayerWeights,
    n_gpu_layers: usize,

    fn uploadMat(dev: *Device, raw: anytype) !RawGpuMat {
        return .{
            .buf = try dev.allocUpload(raw.bytes()),
            .typ = raw.typ,
            .rows = raw.rows,
            .cols = raw.cols,
            .row_bytes = raw.row_bytes,
        };
    }

    pub fn create(gpa: Allocator, raw_layers: anytype, layer_backends: []LayerBackend) !*VulkanWeights {
        var n_gpu: usize = 0;
        for (layer_backends) |b| if (b == .vulkan) {
            n_gpu += 1;
        };

        const dev = try Device.init(gpa);
        errdefer dev.deinit();

        const vlayers = try gpa.alloc(?LayerWeights, raw_layers.len);
        @memset(vlayers, null);
        errdefer {
            for (vlayers) |*opt| if (opt.*) |*lw| lw.deinit(dev);
            gpa.free(vlayers);
        }

        for (raw_layers, 0..) |*RL, i| {
            if (layer_backends[i] != .vulkan) continue;
            const RA = switch (RL.mixer) {
                .attention => |*a| a,
                else => unreachable,
            };
            const RD = switch (RL.ffn) {
                .dense => |*d| d,
                else => unreachable,
            };

            var lw: LayerWeights = .{
                .attn_norm = try dev.allocUpload(std.mem.sliceAsBytes(RL.attn_norm)),
                .ffn_norm = try dev.allocUpload(std.mem.sliceAsBytes(RL.ffn_norm)),
                .post_mix_norm = if (RL.post_mix_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .post_ffn_norm = if (RL.post_ffn_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .wq = try uploadMat(dev, &RA.wq),
                .wk = if (RA.wk) |*wk| try uploadMat(dev, wk) else null,
                .wv = if (RA.wv) |*wv| try uploadMat(dev, wv) else null,
                .wo = try uploadMat(dev, &RA.wo),
                .bq = if (RA.bq) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .bk = if (RA.bk) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .bv = if (RA.bv) |b| try dev.allocUpload(std.mem.sliceAsBytes(b)) else null,
                .q_norm = if (RA.q_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .k_norm = if (RA.k_norm) |w| try dev.allocUpload(std.mem.sliceAsBytes(w)) else null,
                .w_gate = try uploadMat(dev, &RD.w_gate),
                .w_up = try uploadMat(dev, &RD.w_up),
                .w_down = try uploadMat(dev, &RD.w_down),
                .kv_slot = RA.kv_slot,
                .n_kv_heads = RA.n_kv_heads,
                .head_dim = RA.head_dim,
                .q_dim = RA.q_dim,
                .kv_dim = RA.kv_dim,
                .n_rot = RA.n_rot,
                .attn_scale = RA.attn_scale,
                .swa = RA.swa,
                .has_kv = RA.has_kv,
                .v_norm = RA.v_norm,
            };
            errdefer lw.deinit(dev);
            vlayers[i] = lw;
        }

        const self = try gpa.create(VulkanWeights);
        self.* = .{
            .dev = dev,
            .layer_backends = layer_backends,
            .layers = vlayers,
            .n_gpu_layers = n_gpu,
        };
        return self;
    }

    pub fn destroy(self: *VulkanWeights, gpa: Allocator) void {
        for (self.layers) |*opt| if (opt.*) |*lw| lw.deinit(self.dev);
        gpa.free(self.layers);
        gpa.free(self.layer_backends);
        self.dev.deinit();
        gpa.destroy(self);
    }
};

pub const VulkanWorkspace = if (!enabled) struct {} else struct {
    const GpuBuf = device_mod.GpuBuf;

    gpa: Allocator,
    dev: *Device,
    weights: *const VulkanWeights,
    ctx: usize,
    bmax: usize,
    dim: usize,
    max_q_dim: usize,
    max_kv_dim: usize,
    max_ffn_dim: usize,

    x: GpuBuf,
    xn: GpuBuf,
    q: GpuBuf,
    k: GpuBuf,
    v: GpuBuf,
    att: GpuBuf,
    hb: GpuBuf,
    hb2: GpuBuf,
    tmp: GpuBuf,
    rope_cs: GpuBuf,
    rope_cs_swa: GpuBuf,

    k_cache: GpuBuf,
    v_cache: GpuBuf,
    slot_u32_offsets: []u32,
    slot_max_pos: []u32,
    trace_scratch: []f32,

    pub fn create(gpa: Allocator, vw: *const VulkanWeights, cfg: *const Config, n_attn_layers: usize, ctx: usize, bmax: usize) !*VulkanWorkspace {
        const dev = vw.dev;
        const max_hd = @max(cfg.head_dim, cfg.effectiveHeadDimSwa());
        const max_q_dim = cfg.n_heads * max_hd;
        const max_kv_dim = cfg.n_kv_heads * max_hd;
        const max_ffn_dim = cfg.ffn_dim;

        var x = try dev.allocBuffer(bmax * cfg.dim * @sizeOf(f32));
        errdefer x.deinit(dev);
        var xn = try dev.allocBuffer(bmax * cfg.dim * @sizeOf(f32));
        errdefer xn.deinit(dev);
        var q = try dev.allocBuffer(bmax * max_q_dim * @sizeOf(f32));
        errdefer q.deinit(dev);
        var k = try dev.allocBuffer(bmax * max_kv_dim * @sizeOf(f32));
        errdefer k.deinit(dev);
        var v = try dev.allocBuffer(bmax * max_kv_dim * @sizeOf(f32));
        errdefer v.deinit(dev);
        var att = try dev.allocBuffer(bmax * max_q_dim * @sizeOf(f32));
        errdefer att.deinit(dev);
        var hb = try dev.allocBuffer(bmax * max_ffn_dim * @sizeOf(f32));
        errdefer hb.deinit(dev);
        var hb2 = try dev.allocBuffer(bmax * max_ffn_dim * @sizeOf(f32));
        errdefer hb2.deinit(dev);
        var tmp = try dev.allocBuffer(bmax * cfg.dim * @sizeOf(f32));
        errdefer tmp.deinit(dev);
        var rope_cs = try dev.allocBuffer(bmax * cfg.n_rot * @sizeOf(f32));
        errdefer rope_cs.deinit(dev);
        var rope_cs_swa = try dev.allocBuffer(@max(1, bmax * cfg.effectiveNRotSwa()) * @sizeOf(f32));
        errdefer rope_cs_swa.deinit(dev);

        const slot_u32_offsets = try gpa.alloc(u32, @max(1, n_attn_layers));
        errdefer gpa.free(slot_u32_offsets);
        @memset(slot_u32_offsets, 0);
        const slot_max_pos = try gpa.alloc(u32, @max(1, n_attn_layers));
        errdefer gpa.free(slot_max_pos);
        @memset(slot_max_pos, 0);

        var total_u32: usize = 0;
        for (vw.layers) |opt_lw| {
            if (opt_lw) |lw| {
                if (lw.has_kv) {
                    const is_swa = lw.swa and cfg.swa_window > 0;
                    const max_pos = if (is_swa and cfg.swa_window < ctx)
                        @min(cfg.swa_window + bmax + 16, ctx)
                    else
                        ctx;
                    slot_max_pos[lw.kv_slot] = @intCast(max_pos);
                    slot_u32_offsets[lw.kv_slot] = @intCast(total_u32);
                    total_u32 += lw.n_kv_heads * max_pos * (lw.head_dim / 2);
                }
            }
        }

        var k_cache = try dev.allocBuffer(@max(1, total_u32) * @sizeOf(u32));
        errdefer k_cache.deinit(dev);
        var v_cache = try dev.allocBuffer(@max(1, total_u32) * @sizeOf(u32));
        errdefer v_cache.deinit(dev);

        const trace_len = if (trace.enabled) @max(bmax * cfg.dim, bmax * max_q_dim) else 0;
        const trace_scratch = try gpa.alloc(f32, trace_len);
        errdefer gpa.free(trace_scratch);

        const self = try gpa.create(VulkanWorkspace);
        self.* = .{
            .gpa = gpa,
            .dev = dev,
            .weights = vw,
            .ctx = ctx,
            .bmax = bmax,
            .dim = cfg.dim,
            .max_q_dim = max_q_dim,
            .max_kv_dim = max_kv_dim,
            .max_ffn_dim = max_ffn_dim,
            .x = x,
            .xn = xn,
            .q = q,
            .k = k,
            .v = v,
            .att = att,
            .hb = hb,
            .hb2 = hb2,
            .tmp = tmp,
            .rope_cs = rope_cs,
            .rope_cs_swa = rope_cs_swa,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .slot_u32_offsets = slot_u32_offsets,
            .slot_max_pos = slot_max_pos,
            .trace_scratch = trace_scratch,
        };
        return self;
    }

    pub fn destroy(self: *VulkanWorkspace) void {
        const gpa = self.gpa;
        gpa.free(self.trace_scratch);
        gpa.free(self.slot_u32_offsets);
        gpa.free(self.slot_max_pos);
        self.v_cache.deinit(self.dev);
        self.k_cache.deinit(self.dev);
        self.rope_cs_swa.deinit(self.dev);
        self.rope_cs.deinit(self.dev);
        self.tmp.deinit(self.dev);
        self.hb2.deinit(self.dev);
        self.hb.deinit(self.dev);
        self.att.deinit(self.dev);
        self.v.deinit(self.dev);
        self.k.deinit(self.dev);
        self.q.deinit(self.dev);
        self.xn.deinit(self.dev);
        self.x.deinit(self.dev);
        gpa.destroy(self);
    }

    pub fn uploadX(self: *VulkanWorkspace, x_host: []const f32) !void {
        try self.x.upload(self.dev, std.mem.sliceAsBytes(x_host));
    }

    pub fn downloadX(self: *VulkanWorkspace, x_host: []f32) !void {
        try self.x.download(self.dev, std.mem.sliceAsBytes(x_host));
    }

    pub fn uploadRope(self: *VulkanWorkspace, cs_global: []const f32, cs_swa: []const f32) !void {
        if (cs_global.len > 0) try self.rope_cs.upload(self.dev, std.mem.sliceAsBytes(cs_global));
        if (cs_swa.len > 0) try self.rope_cs_swa.upload(self.dev, std.mem.sliceAsBytes(cs_swa));
    }

    fn dispatchMatmul(
        self: *VulkanWorkspace,
        mat: *const VulkanWeights.RawGpuMat,
        in_buf: GpuBuf,
        out_buf: GpuBuf,
        nt: usize,
        out_stride: usize,
        accumulate: bool,
    ) !void {
        const shader = device_mod.matmulShaderFor(mat.typ) orelse return error.UnsupportedTensorType;
        const push: device_mod.MatmulPush = .{
            .rows = @intCast(mat.rows),
            .cols = @intCast(mat.cols),
            .row_bytes = @intCast(mat.row_bytes),
            .nt = @intCast(nt),
            .out_stride = @intCast(out_stride),
            .accumulate = @intFromBool(accumulate),
            .w_byte_offset = 0,
        };
        try self.dev.dispatch(shader, &.{ mat.buf.buf, in_buf.buf, out_buf.buf }, std.mem.asBytes(&push), @intCast(mat.rows), @intCast(nt), 1);
    }

    fn emitGpuTrace(self: *VulkanWorkspace, filter: trace.Filter, il: usize, stage: []const u8, pos0: usize, nt: usize, buf: GpuBuf, elems: usize) !void {
        if (!trace.enabled) return;
        if (!filter.matches(il)) return;
        try self.dev.endAndSubmit();
        const dst = self.trace_scratch[0..elems];
        try buf.download(self.dev, std.mem.sliceAsBytes(dst));
        trace.emit(filter, il, stage, pos0, nt, dst);
        try self.dev.beginCmd();
    }

    pub fn beginBatch(self: *VulkanWorkspace) !void {
        try self.dev.beginCmd();
    }

    pub fn endBatch(self: *VulkanWorkspace) !void {
        try self.dev.endAndSubmit();
    }

    pub fn recordLayer(
        self: *VulkanWorkspace,
        cfg: *const Config,
        il: usize,
        nt: usize,
        pos0: usize,
        trace_filter: trace.Filter,
    ) !void {
        const lw = &(self.weights.layers[il] orelse return error.InvalidConfig);
        const dev = self.dev;
        const nt32: u32 = @intCast(nt);
        const dim32: u32 = @intCast(cfg.dim);

        // 1. Attn RMSNorm
        const p_anorm: device_mod.RmsnormPush = .{ .n_vecs = nt32, .dim = dim32, .has_weight = 1, .eps = cfg.eps };
        try dev.dispatch(.rmsnorm, &.{ self.x.buf, lw.attn_norm.buf, self.xn.buf }, std.mem.asBytes(&p_anorm), nt32, 1, 1);
        try self.emitGpuTrace(trace_filter, il, "attn_norm", pos0, nt, self.xn, nt * cfg.dim);

        // 2. Q / K / V projections + optional biases
        try self.dispatchMatmul(&lw.wq, self.xn, self.q, nt, lw.q_dim, false);
        if (lw.bq) |bq| {
            const pb: device_mod.AddBiasPush = .{ .nt = nt32, .dim = @intCast(lw.q_dim), .mode = 1 };
            try dev.dispatch(.add_bias, &.{ self.q.buf, bq.buf }, std.mem.asBytes(&pb), @intCast((lw.q_dim + 63) / 64), nt32, 1);
        }
        if (lw.has_kv) {
            try self.dispatchMatmul(&lw.wk.?, self.xn, self.k, nt, lw.kv_dim, false);
            if (lw.bk) |bk| {
                const pb: device_mod.AddBiasPush = .{ .nt = nt32, .dim = @intCast(lw.kv_dim), .mode = 1 };
                try dev.dispatch(.add_bias, &.{ self.k.buf, bk.buf }, std.mem.asBytes(&pb), @intCast((lw.kv_dim + 63) / 64), nt32, 1);
            }
            try self.dispatchMatmul(&lw.wv.?, self.xn, self.v, nt, lw.kv_dim, false);
            if (lw.bv) |bv| {
                const pb: device_mod.AddBiasPush = .{ .nt = nt32, .dim = @intCast(lw.kv_dim), .mode = 1 };
                try dev.dispatch(.add_bias, &.{ self.v.buf, bv.buf }, std.mem.asBytes(&pb), @intCast((lw.kv_dim + 63) / 64), nt32, 1);
            }
        }
        try self.emitGpuTrace(trace_filter, il, "qkv_q", pos0, nt, self.q, nt * lw.q_dim);

        // 3. Optional Q/K/V per-head norms
        const hd32: u32 = @intCast(lw.head_dim);
        if (lw.q_norm) |qn| {
            const nvecs: u32 = @intCast(nt * cfg.n_heads);
            const pqn: device_mod.RmsnormPush = .{ .n_vecs = nvecs, .dim = hd32, .has_weight = 1, .eps = cfg.eps };
            try dev.dispatch(.rmsnorm, &.{ self.q.buf, qn.buf, self.q.buf }, std.mem.asBytes(&pqn), nvecs, 1, 1);
        }
        if (lw.has_kv) {
            const kv_vecs: u32 = @intCast(nt * lw.n_kv_heads);
            if (lw.k_norm) |kn| {
                const pkn: device_mod.RmsnormPush = .{ .n_vecs = kv_vecs, .dim = hd32, .has_weight = 1, .eps = cfg.eps };
                try dev.dispatch(.rmsnorm, &.{ self.k.buf, kn.buf, self.k.buf }, std.mem.asBytes(&pkn), kv_vecs, 1, 1);
            }
            if (lw.v_norm) {
                const pvn: device_mod.RmsnormPush = .{ .n_vecs = kv_vecs, .dim = hd32, .has_weight = 0, .eps = cfg.eps };
                try dev.dispatch(.rmsnorm, &.{ self.v.buf, lw.attn_norm.buf, self.v.buf }, std.mem.asBytes(&pvn), kv_vecs, 1, 1);
            }
        }

        // 4. RoPE on Q and K
        const use_swa_cs = lw.swa and cfg.swa_window > 0;
        const cs_buf = if (use_swa_cs) self.rope_cs_swa.buf else self.rope_cs.buf;
        const cs_stride: u32 = @intCast(if (use_swa_cs) cfg.effectiveNRotSwa() else cfg.n_rot);
        const pq_rope: device_mod.RopePush = .{
            .nt = nt32,
            .n_heads = @intCast(cfg.n_heads),
            .head_dim = hd32,
            .n_rot = @intCast(lw.n_rot),
            .neox = @intFromBool(cfg.rope_neox),
            .cs_stride = cs_stride,
        };
        try dev.dispatch(.rope, &.{ self.q.buf, cs_buf }, std.mem.asBytes(&pq_rope), @intCast((cfg.n_heads * (lw.n_rot / 2) + 63) / 64), nt32, 1);
        if (lw.has_kv) {
            const pk_rope: device_mod.RopePush = .{
                .nt = nt32,
                .n_heads = @intCast(lw.n_kv_heads),
                .head_dim = hd32,
                .n_rot = @intCast(lw.n_rot),
                .neox = @intFromBool(cfg.rope_neox),
                .cs_stride = cs_stride,
            };
            try dev.dispatch(.rope, &.{ self.k.buf, cs_buf }, std.mem.asBytes(&pk_rope), @intCast((lw.n_kv_heads * (lw.n_rot / 2) + 63) / 64), nt32, 1);
        }
        try self.emitGpuTrace(trace_filter, il, "q_rope", pos0, nt, self.q, nt * lw.q_dim);

        // 5. Write K, V to f16 cache and attend
        const is_swa = lw.swa and cfg.swa_window > 0;
        const slot_off = self.slot_u32_offsets[lw.kv_slot];
        const slot_max = self.slot_max_pos[lw.kv_slot];
        if (lw.has_kv) {
            const pkw: device_mod.KvWritePush = .{
                .nt = nt32,
                .n_kv_heads = @intCast(lw.n_kv_heads),
                .head_dim = hd32,
                .pos0 = @intCast(pos0),
                .slot_max_pos = slot_max,
                .is_swa = @intFromBool(is_swa),
                .k_slot_u32_off = slot_off,
                .v_slot_u32_off = slot_off,
            };
            try dev.dispatch(.kv_write_f16, &.{ self.k.buf, self.v.buf, self.k_cache.buf, self.v_cache.buf }, std.mem.asBytes(&pkw), @intCast((lw.n_kv_heads * (lw.head_dim / 2) + 63) / 64), nt32, 1);
        }

        const patt: device_mod.AttnPush = .{
            .nt = nt32,
            .n_heads = @intCast(cfg.n_heads),
            .n_kv_heads = @intCast(lw.n_kv_heads),
            .head_dim = hd32,
            .pos0 = @intCast(pos0),
            .window = if (is_swa) @intCast(cfg.swa_window) else 0,
            .slot_max_pos = slot_max,
            .is_swa = @intFromBool(is_swa),
            .k_slot_u32_off = slot_off,
            .v_slot_u32_off = slot_off,
            .attn_scale = lw.attn_scale,
        };
        try dev.dispatch(.attention_f16, &.{ self.q.buf, self.k_cache.buf, self.v_cache.buf, self.att.buf }, std.mem.asBytes(&patt), @intCast(cfg.n_heads), nt32, 1);

        // 6. Output projection + optional post_mix_norm
        if (lw.post_mix_norm) |pmn| {
            try self.dispatchMatmul(&lw.wo, self.att, self.tmp, nt, cfg.dim, false);
            const p_pmn: device_mod.RmsnormPush = .{ .n_vecs = nt32, .dim = dim32, .has_weight = 1, .eps = cfg.eps };
            try dev.dispatch(.rmsnorm, &.{ self.tmp.buf, pmn.buf, self.tmp.buf }, std.mem.asBytes(&p_pmn), nt32, 1, 1);
            const padd: device_mod.AddBiasPush = .{ .nt = nt32, .dim = dim32, .mode = 0 };
            try dev.dispatch(.add_bias, &.{ self.x.buf, self.tmp.buf }, std.mem.asBytes(&padd), (dim32 + 63) / 64, nt32, 1);
        } else {
            try self.dispatchMatmul(&lw.wo, self.att, self.x, nt, cfg.dim, true);
        }
        try self.emitGpuTrace(trace_filter, il, "attn_out", pos0, nt, self.x, nt * cfg.dim);

        // 7. FFN RMSNorm
        const p_fnorm: device_mod.RmsnormPush = .{ .n_vecs = nt32, .dim = dim32, .has_weight = 1, .eps = cfg.eps };
        try dev.dispatch(.rmsnorm, &.{ self.x.buf, lw.ffn_norm.buf, self.xn.buf }, std.mem.asBytes(&p_fnorm), nt32, 1, 1);
        try self.emitGpuTrace(trace_filter, il, "ffn_norm", pos0, nt, self.xn, nt * cfg.dim);

        // 8. FFN Gate + Up + Activation + Down + optional post_ffn_norm
        const l_ffn = lw.w_gate.rows;
        try self.dispatchMatmul(&lw.w_gate, self.xn, self.hb, nt, l_ffn, false);
        try self.dispatchMatmul(&lw.w_up, self.xn, self.hb2, nt, l_ffn, false);

        const n_act: u32 = @intCast(nt * l_ffn);
        const psg: device_mod.SiluGeluPush = .{ .n = n_act, .is_gelu = @intFromBool(cfg.gelu) };
        try dev.dispatch(.silu_gelu_mul, &.{ self.hb.buf, self.hb2.buf }, std.mem.asBytes(&psg), (n_act + 63) / 64, 1, 1);

        if (lw.post_ffn_norm) |pfn| {
            try self.dispatchMatmul(&lw.w_down, self.hb, self.tmp, nt, cfg.dim, false);
            const p_pfn: device_mod.RmsnormPush = .{ .n_vecs = nt32, .dim = dim32, .has_weight = 1, .eps = cfg.eps };
            try dev.dispatch(.rmsnorm, &.{ self.tmp.buf, pfn.buf, self.tmp.buf }, std.mem.asBytes(&p_pfn), nt32, 1, 1);
            const padd: device_mod.AddBiasPush = .{ .nt = nt32, .dim = dim32, .mode = 0 };
            try dev.dispatch(.add_bias, &.{ self.x.buf, self.tmp.buf }, std.mem.asBytes(&padd), (dim32 + 63) / 64, nt32, 1);
        } else {
            try self.dispatchMatmul(&lw.w_down, self.hb, self.x, nt, cfg.dim, true);
        }
        try self.emitGpuTrace(trace_filter, il, "ffn_out", pos0, nt, self.x, nt * cfg.dim);
    }
};

test {
    if (enabled) {
        _ = device_mod;
    }
}
