//! Model architecture configuration parsed from GGUF metadata.

const std = @import("std");
const gguf = @import("gguf.zig");

pub const Arch = enum { llama, qwen2, qwen3, lfm2, lfm3, gemma3, gemma4, qwen2moe, mixtral, deepseek2 };
pub const max_layers = 256;
pub const max_active_experts = 256;

pub const Config = struct {
    arch: Arch,
    dim: usize,
    n_layers: usize,
    n_heads: usize,
    /// Largest KV head count of any attention layer.
    n_kv_heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    ffn_dim: usize,
    vocab: usize,
    eps: f32,
    rope_base: f32,
    rope_scale: f32,
    n_rot: usize,
    rope_neox: bool,
    ctx_train: usize,
    /// Sliding-window attention layers (0 = none): window size and RoPE base/scale.
    swa_window: usize = 0,
    rope_base_swa: f32 = 10000,
    rope_scale_swa: f32 = 1,
    key_length_swa: usize = 0,
    head_dim_swa: usize = 0,
    n_rot_swa: usize = 0,
    rope_freq_dim: usize = 0,
    rope_freq_dim_swa: usize = 0,
    final_logit_softcapping: f32 = 0,
    n_embd_per_layer: usize = 0,
    shared_kv_layers: usize = 0,
    /// Short-convolution layers (LFM): kernel length, 0 = none.
    conv_kernel: usize = 0,
    /// Token embeddings are multiplied by this (Gemma: sqrt(dim)).
    embd_scale: f32 = 1,
    /// Scale of the attention logits q.k.
    attn_scale: f32 = 1,
    attn_scale_override: ?f32 = null,
    /// Apply weightless RMSNorm to V heads before writing KV cache (Gemma 4).
    v_norm: bool = false,
    /// Name of final RMSNorm weight tensor before lm_head.
    out_norm_name: []const u8 = "output_norm.weight",
    /// GELU-gated FFN (Gemma) instead of SiLU.
    gelu: bool = false,
    /// MoE (Mixture of Experts) configuration (0 = dense model).
    n_experts: usize = 0,
    n_experts_used: usize = 0,
    n_shared_experts: usize = 0,
    expert_feed_forward_length: usize = 0,
    expert_shared_feed_forward_length: usize = 0,
    expert_weights_scale: f32 = 1.0,
    norm_topk_prob: bool = true,

    pub inline fn effectiveNRotSwa(c: *const Config) usize {
        return if (c.n_rot_swa > 0) c.n_rot_swa else c.n_rot;
    }

    pub inline fn effectiveHeadDimSwa(c: *const Config) usize {
        return if (c.head_dim_swa > 0) c.head_dim_swa else c.head_dim;
    }

    pub inline fn effectiveRopeFreqDim(c: *const Config) usize {
        return if (c.rope_freq_dim > 0) c.rope_freq_dim else c.n_rot;
    }

    pub inline fn effectiveRopeFreqDimSwa(c: *const Config) usize {
        return if (c.rope_freq_dim_swa > 0) c.rope_freq_dim_swa else c.effectiveNRotSwa();
    }
};

pub const LoadOptions = struct {
    /// Interleave weights for the x8 kernels (otherwise plain per-row kernels).
    repack: bool = true,
    /// Fast two-stage coarse-to-fine output projection on lm_head.
    prune_vocab: bool = true,
    /// Number of transformer layers to offload to Vulkan GPU (0 = CPU only).
    gpu_layers: usize = 0,
};

pub const ParsedConfig = struct {
    arch_prefix: []const u8,
    cfg: Config,
};

pub fn key(arch_prefix: []const u8, buf: []u8, comptime suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}." ++ suffix, .{arch_prefix}) catch unreachable;
}

fn arrayUint(a: gguf.Array, idx: usize) ?usize {
    return switch (a.elem) {
        .i32 => std.math.cast(usize, @max(0, a.item(i32, idx))),
        .u32 => std.math.cast(usize, a.item(u32, idx)),
        .u64 => std.math.cast(usize, a.item(u64, idx)),
        .i64 => std.math.cast(usize, @max(0, a.item(i64, idx))),
        .u16 => a.item(u16, idx),
        .u8 => a.item(u8, idx),
        else => null,
    };
}

fn castUint(v: u64) !usize {
    return std.math.cast(usize, v) orelse error.InvalidConfig;
}

pub fn parse(file: *const gguf.File) !ParsedConfig {
    const arch_s = file.getString("general.architecture") orelse return error.MissingArchitecture;
    const arch = std.meta.stringToEnum(Arch, arch_s) orelse if (std.mem.eql(u8, arch_s, "qwen2_moe"))
        Arch.qwen2moe
    else if (std.mem.eql(u8, arch_s, "gemma-4") or std.mem.eql(u8, arch_s, "gemma4"))
        Arch.gemma4
    else {
        std.log.err("unsupported architecture '{s}' (supported: llama, qwen2, qwen3, lfm2, lfm3, gemma3, gemma4, qwen2moe, mixtral, deepseek2)", .{arch_s});
        return error.UnsupportedArchitecture;
    };

    var kb: [128]u8 = undefined;
    const req = struct {
        fn u(f: *const gguf.File, k: []const u8) !usize {
            const raw = f.getUint(k) orelse {
                std.log.err("missing metadata key {s}", .{k});
                return error.MissingMetadata;
            };
            return castUint(raw);
        }
    }.u;

    const dim = try req(file, key(arch_s, &kb, "embedding_length"));
    const n_layers = try req(file, key(arch_s, &kb, "block_count"));
    const n_heads = try req(file, key(arch_s, &kb, "attention.head_count"));
    if (dim == 0 or n_layers == 0 or n_layers > max_layers or n_heads == 0) return error.InvalidConfig;

    var n_kv_heads: usize = 0;
    for (0..n_layers) |i| n_kv_heads = @max(n_kv_heads, layerKvHeads(file, arch_s, i));
    if (n_kv_heads == 0) return error.InvalidConfig;

    const ffn_dim = blk: {
        const k = key(arch_s, &kb, "feed_forward_length");
        if (file.getArray(k)) |a| {
            var max_ffn: usize = 0;
            for (0..a.len) |idx| max_ffn = @max(max_ffn, arrayUint(a, idx) orelse 0);
            break :blk max_ffn;
        }
        break :blk try req(file, k);
    };
    if (ffn_dim == 0) return error.InvalidConfig;

    const head_dim = try castUint(file.getUint(key(arch_s, &kb, "attention.key_length")) orelse dim / n_heads);
    const key_length_swa = try castUint(file.getUint(key(arch_s, &kb, "attention.key_length_swa")) orelse head_dim);
    if (head_dim == 0 or key_length_swa == 0) return error.InvalidConfig;

    const q_dim = std.math.mul(usize, n_heads, head_dim) catch return error.InvalidConfig;
    const kv_dim = std.math.mul(usize, n_kv_heads, head_dim) catch return error.InvalidConfig;
    _ = std.math.mul(usize, n_heads, key_length_swa) catch return error.InvalidConfig;
    _ = std.math.mul(usize, n_kv_heads, key_length_swa) catch return error.InvalidConfig;

    const n_rot = try castUint(file.getUint(key(arch_s, &kb, "rope.dimension_count")) orelse head_dim);
    const raw_n_rot_swa = try castUint(file.getUint(key(arch_s, &kb, "rope.dimension_count_swa")) orelse key_length_swa);
    var rope_scale: f32 = 1;
    if (file.getString(key(arch_s, &kb, "rope.scaling.type"))) |t| {
        if (std.mem.eql(u8, t, "linear")) {
            const factor: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "rope.scaling.factor")) orelse 1);
            if (!(factor > 0) or !std.math.isFinite(factor)) return error.InvalidConfig;
            rope_scale = 1.0 / factor;
        } else if (!std.mem.eql(u8, t, "none")) {
            std.log.warn("rope scaling '{s}' not implemented; long contexts may degrade", .{t});
        }
    }

    const conv_kernel = try castUint(file.getUint(key(arch_s, &kb, "shortconv.l_cache")) orelse 0);
    const shared_kv_layers = try castUint(file.getUint(key(arch_s, &kb, "attention.shared_kv_layers")) orelse 0);
    if (shared_kv_layers >= n_layers) return error.InvalidConfig;

    const n_experts = try castUint(file.getUint(key(arch_s, &kb, "expert_count")) orelse file.getUint("expert_count") orelse 0);
    const n_experts_used = try castUint(file.getUint(key(arch_s, &kb, "expert_used_count")) orelse file.getUint("expert_used_count") orelse @min(n_experts, 2));
    const n_shared_experts = try castUint(file.getUint(key(arch_s, &kb, "expert_shared_count")) orelse file.getUint("expert_shared_count") orelse 0);
    const expert_feed_forward_length = try castUint(file.getUint(key(arch_s, &kb, "expert_feed_forward_length")) orelse ffn_dim);
    const expert_shared_feed_forward_length = try castUint(file.getUint(key(arch_s, &kb, "expert_shared_feed_forward_length")) orelse ffn_dim);
    if (n_experts > 0 and (n_experts_used == 0 or n_experts_used > n_experts or n_experts_used > max_active_experts or expert_feed_forward_length == 0 or expert_shared_feed_forward_length == 0)) {
        return error.InvalidConfig;
    }

    var attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    if (arch == .gemma3 and n_layers == 62) {
        if (dim < n_heads) return error.InvalidConfig;
        // gemma_pytorch: the 27B scales queries by 1 / sqrt(dim / n_heads).
        attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim / n_heads)));
    }

    for (0..n_layers) |i| {
        const kv = layerKvHeads(file, arch_s, i);
        if (kv == 0 and conv_kernel < 2) return error.InvalidConfig;
        if (kv != 0 and n_heads % kv != 0) return error.InvalidConfig;
    }
    if (n_rot == 0 or n_rot > head_dim or n_rot % 2 != 0 or raw_n_rot_swa == 0 or raw_n_rot_swa > key_length_swa or raw_n_rot_swa % 2 != 0) return error.InvalidConfig;
    const eff_n_rot_swa = if (arch == .gemma4) raw_n_rot_swa else n_rot;

    const eps: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "attention.layer_norm_rms_epsilon")) orelse 1e-5);
    const rope_base: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "rope.freq_base")) orelse 10000);
    const rope_base_swa: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "rope.freq_base_swa")) orelse if (arch == .gemma3 or arch == .gemma4) 10000 else rope_base);
    if (!(eps >= 0) or !std.math.isFinite(eps)) return error.InvalidConfig;
    if (!(rope_base > 0) or !std.math.isFinite(rope_base)) return error.InvalidConfig;
    if (!(rope_base_swa > 0) or !std.math.isFinite(rope_base_swa)) return error.InvalidConfig;

    const final_logit_softcapping: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "final_logit_softcapping")) orelse 0);
    const expert_weights_scale: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "expert_weights_scale")) orelse 1.0);
    if (!(final_logit_softcapping >= 0) or !std.math.isFinite(final_logit_softcapping)) return error.InvalidConfig;
    if (!std.math.isFinite(expert_weights_scale)) return error.InvalidConfig;

    const norm_topk_prob = if (file.getBool(key(arch_s, &kb, "expert_weights_norm"))) |b|
        b
    else
        (arch != .qwen2moe and arch != .deepseek2);

    const cfg: Config = .{
        .arch = arch,
        .dim = dim,
        .n_layers = n_layers,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .head_dim = head_dim,
        .q_dim = q_dim,
        .kv_dim = kv_dim,
        .ffn_dim = ffn_dim,
        .vocab = 0, // Populated during tensor binding from token_embd.weight
        .eps = eps,
        .rope_base = rope_base,
        .rope_scale = rope_scale,
        .n_rot = n_rot,
        .rope_neox = arch != .llama,
        .ctx_train = try castUint(file.getUint(key(arch_s, &kb, "context_length")) orelse 4096),
        .swa_window = try castUint(file.getUint(key(arch_s, &kb, "attention.sliding_window")) orelse 0),
        .rope_base_swa = rope_base_swa,
        .rope_scale_swa = if (arch == .lfm2) rope_scale else 1,
        .key_length_swa = key_length_swa,
        .head_dim_swa = if (arch == .gemma4) key_length_swa else head_dim,
        .n_rot_swa = eff_n_rot_swa,
        .rope_freq_dim = if (arch == .gemma4) head_dim else n_rot,
        .rope_freq_dim_swa = if (arch == .gemma4) key_length_swa else eff_n_rot_swa,
        .final_logit_softcapping = final_logit_softcapping,
        .n_embd_per_layer = try castUint(file.getUint(key(arch_s, &kb, "embedding_length_per_layer_input")) orelse 0),
        .shared_kv_layers = shared_kv_layers,
        .conv_kernel = conv_kernel,
        .embd_scale = if (arch == .gemma3 or arch == .gemma4) @sqrt(@as(f32, @floatFromInt(dim))) else 1,
        .attn_scale = attn_scale,
        .attn_scale_override = if (arch == .gemma4) @as(f32, 1.0) else if (arch == .gemma3) attn_scale else null,
        .v_norm = (arch == .gemma4),
        .out_norm_name = if (arch == .lfm2) "token_embd_norm.weight" else "output_norm.weight",
        .gelu = (arch == .gemma3 or arch == .gemma4),
        .n_experts = n_experts,
        .n_experts_used = n_experts_used,
        .n_shared_experts = n_shared_experts,
        .expert_feed_forward_length = expert_feed_forward_length,
        .expert_shared_feed_forward_length = expert_shared_feed_forward_length,
        .expert_weights_scale = expert_weights_scale,
        .norm_topk_prob = norm_topk_prob,
    };
    for (0..n_layers) |i| {
        if (layerFfnDim(file, arch_s, &cfg, i) == 0) return error.InvalidConfig;
    }
    return .{
        .arch_prefix = arch_s,
        .cfg = cfg,
    };
}

/// KV heads of layer `i`; 0 marks a short-convolution layer. The GGUF
/// value is either one integer or a per-layer array.
pub fn layerKvHeads(file: *const gguf.File, arch_prefix: []const u8, i: usize) usize {
    var kb: [128]u8 = undefined;
    const k = key(arch_prefix, &kb, "attention.head_count_kv");
    if (file.getArray(k)) |a| {
        if (i >= a.len) return 0;
        return arrayUint(a, i) orelse 0;
    }
    const v = file.getUint(k) orelse (file.getUint(key(arch_prefix, &kb, "attention.head_count")) orelse 0);
    return std.math.cast(usize, v) orelse 0;
}

pub fn layerIsSwa(file: *const gguf.File, arch_prefix: []const u8, cfg: *const Config, i: usize) bool {
    if (cfg.swa_window == 0) return false;
    var kb: [128]u8 = undefined;
    const k = key(arch_prefix, &kb, "attention.sliding_window_pattern");
    if (file.getArray(k)) |a| return a.elem == .bool and i < a.len and a.item(u8, i) != 0;
    return switch (cfg.arch) {
        // Every attention layer is windowed.
        .lfm2 => true,
        // n - 1 local layers, then a global one (period 6 unless given).
        .gemma3 => blk: {
            const n = file.getUint(k) orelse 6;
            break :blk n == 0 or i % n < n - 1;
        },
        .gemma4 => blk: {
            const n = file.getUint(k) orelse break :blk false;
            break :blk n == 0 or i % n < n - 1;
        },
        else => false,
    };
}

pub fn layerFfnDim(file: *const gguf.File, arch_prefix: []const u8, cfg: *const Config, i: usize) usize {
    var kb: [128]u8 = undefined;
    const k = key(arch_prefix, &kb, "feed_forward_length");
    if (file.getArray(k)) |a| {
        if (i >= a.len) return cfg.ffn_dim;
        return arrayUint(a, i) orelse cfg.ffn_dim;
    }
    return cfg.ffn_dim;
}

test "Config defaults, LoadOptions, and key formatting" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("llama.embedding_length", key("llama", &buf, "embedding_length"));
    try std.testing.expectEqualStrings("gemma4.block_count", key("gemma4", &buf, "block_count"));

    const cfg: Config = .{
        .arch = .qwen3,
        .dim = 1024,
        .n_layers = 28,
        .n_heads = 16,
        .n_kv_heads = 8,
        .head_dim = 128,
        .q_dim = 2048,
        .kv_dim = 1024,
        .ffn_dim = 3072,
        .vocab = 151936,
        .eps = 1e-6,
        .rope_base = 1000000,
        .rope_scale = 1,
        .n_rot = 128,
        .rope_neox = true,
        .ctx_train = 32768,
    };
    try std.testing.expectEqual(@as(usize, 0), cfg.swa_window);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.embd_scale);
    try std.testing.expectEqual(@as(f32, 1.0), cfg.expert_weights_scale);
    try std.testing.expect(!cfg.gelu);
    try std.testing.expect(!cfg.v_norm);
    try std.testing.expectEqual(@as(?f32, null), cfg.attn_scale_override);
    try std.testing.expectEqualStrings("output_norm.weight", cfg.out_norm_name);
    try std.testing.expectEqual(@as(usize, 128), cfg.effectiveNRotSwa());
    try std.testing.expectEqual(@as(usize, 128), cfg.effectiveHeadDimSwa());
    try std.testing.expectEqual(@as(usize, 128), cfg.effectiveRopeFreqDim());
    try std.testing.expectEqual(@as(usize, 128), cfg.effectiveRopeFreqDimSwa());

    const opts: LoadOptions = .{};
    try std.testing.expect(opts.repack);
    try std.testing.expect(opts.prune_vocab);
}

test "Config.parse rejects invalid rope_base, eps, and n_experts_used" {
    const gpa = std.testing.allocator;
    const writeKvStr = struct {
        fn f(w: *std.Io.Writer, k: []const u8, v: []const u8) !void {
            try w.writeInt(u64, k.len, .little);
            try w.writeAll(k);
            try w.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
            try w.writeInt(u64, v.len, .little);
            try w.writeAll(v);
        }
    }.f;
    const writeKvU32 = struct {
        fn f(w: *std.Io.Writer, k: []const u8, v: u32) !void {
            try w.writeInt(u64, k.len, .little);
            try w.writeAll(k);
            try w.writeInt(u32, @backingInt(gguf.ValueType.u32), .little);
            try w.writeInt(u32, v, .little);
        }
    }.f;

    var buf: [512]u8 align(std.heap.page_size_min) = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little); // n_tensors
    try w.writeInt(u64, 9, .little); // n_kv
    try writeKvStr(&w, "general.architecture", "llama");
    try writeKvU32(&w, "llama.embedding_length", 64);
    try writeKvU32(&w, "llama.block_count", 1);
    try writeKvU32(&w, "llama.attention.head_count", 4);
    try writeKvU32(&w, "llama.attention.head_count_kv", 2);
    try writeKvU32(&w, "llama.feed_forward_length", 128);
    // invalid rope.freq_base = 0.0
    try w.writeInt(u64, "llama.rope.freq_base".len, .little);
    try w.writeAll("llama.rope.freq_base");
    try w.writeInt(u32, @backingInt(gguf.ValueType.f32), .little);
    try w.writeInt(u32, @bitCast(@as(f32, 0.0)), .little);
    // expert_used_count > expert_count
    try writeKvU32(&w, "llama.expert_count", 4);
    try writeKvU32(&w, "llama.expert_used_count", 8);
    const pad = std.mem.alignForward(usize, w.end, 32) - w.end;
    try w.splatByteAll(0, pad);

    const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
    var f: gguf.File = .{ .map = bytes };
    defer f.deinitTables(gpa);
    try f.parse(gpa);
    try std.testing.expectError(error.InvalidConfig, parse(&f));
}

test "Config.parse populates declarative Gemma4 and LFM2 fields" {
    const gpa = std.testing.allocator;
    const writeKvStr = struct {
        fn f(w: *std.Io.Writer, k: []const u8, v: []const u8) !void {
            try w.writeInt(u64, k.len, .little);
            try w.writeAll(k);
            try w.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
            try w.writeInt(u64, v.len, .little);
            try w.writeAll(v);
        }
    }.f;
    const writeKvU32 = struct {
        fn f(w: *std.Io.Writer, k: []const u8, v: u32) !void {
            try w.writeInt(u64, k.len, .little);
            try w.writeAll(k);
            try w.writeInt(u32, @backingInt(gguf.ValueType.u32), .little);
            try w.writeInt(u32, v, .little);
        }
    }.f;

    // Gemma 4 declarative config
    {
        var buf: [1024]u8 align(std.heap.page_size_min) = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 10, .little);
        try writeKvStr(&w, "general.architecture", "gemma4");
        try writeKvU32(&w, "gemma4.embedding_length", 128);
        try writeKvU32(&w, "gemma4.block_count", 2);
        try writeKvU32(&w, "gemma4.attention.head_count", 4);
        try writeKvU32(&w, "gemma4.attention.head_count_kv", 2);
        try writeKvU32(&w, "gemma4.feed_forward_length", 256);
        try writeKvU32(&w, "gemma4.attention.key_length", 64);
        try writeKvU32(&w, "gemma4.attention.key_length_swa", 32);
        try writeKvU32(&w, "gemma4.rope.dimension_count", 32);
        try writeKvU32(&w, "gemma4.rope.dimension_count_swa", 16);
        const pad = std.mem.alignForward(usize, w.end, 32) - w.end;
        try w.splatByteAll(0, pad);

        var f: gguf.File = .{ .map = buf[0..w.end] };
        defer f.deinitTables(gpa);
        try f.parse(gpa);
        const parsed = try parse(&f);
        try std.testing.expect(parsed.cfg.v_norm);
        try std.testing.expectEqual(@as(?f32, 1.0), parsed.cfg.attn_scale_override);
        try std.testing.expectEqualStrings("output_norm.weight", parsed.cfg.out_norm_name);
        try std.testing.expectEqual(@as(usize, 32), parsed.cfg.effectiveHeadDimSwa());
        try std.testing.expectEqual(@as(usize, 16), parsed.cfg.effectiveNRotSwa());
        try std.testing.expectEqual(@as(usize, 64), parsed.cfg.effectiveRopeFreqDim());
        try std.testing.expectEqual(@as(usize, 32), parsed.cfg.effectiveRopeFreqDimSwa());
    }

    // LFM2 declarative config
    {
        var buf: [512]u8 align(std.heap.page_size_min) = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 6, .little);
        try writeKvStr(&w, "general.architecture", "lfm2");
        try writeKvU32(&w, "lfm2.embedding_length", 64);
        try writeKvU32(&w, "lfm2.block_count", 1);
        try writeKvU32(&w, "lfm2.attention.head_count", 4);
        try writeKvU32(&w, "lfm2.attention.head_count_kv", 2);
        try writeKvU32(&w, "lfm2.feed_forward_length", 128);
        const pad = std.mem.alignForward(usize, w.end, 32) - w.end;
        try w.splatByteAll(0, pad);

        var f: gguf.File = .{ .map = buf[0..w.end] };
        defer f.deinitTables(gpa);
        try f.parse(gpa);
        const parsed = try parse(&f);
        try std.testing.expect(!parsed.cfg.v_norm);
        try std.testing.expectEqual(@as(?f32, null), parsed.cfg.attn_scale_override);
        try std.testing.expectEqualStrings("token_embd_norm.weight", parsed.cfg.out_norm_name);
    }
}
