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
    n_rot_swa: usize = 0,
    final_logit_softcapping: f32 = 0,
    n_embd_per_layer: usize = 0,
    shared_kv_layers: usize = 0,
    /// Short-convolution layers (LFM): kernel length, 0 = none.
    conv_kernel: usize = 0,
    /// Token embeddings are multiplied by this (Gemma: sqrt(dim)).
    embd_scale: f32 = 1,
    /// Scale of the attention logits q.k.
    attn_scale: f32 = 1,
    /// GELU-gated FFN (Gemma) instead of SiLU.
    gelu: bool = false,
    /// MoE (Mixture of Experts) configuration (0 = dense model).
    n_experts: usize = 0,
    n_experts_used: usize = 0,
    n_shared_experts: usize = 0,
    expert_feed_forward_length: usize = 0,
    expert_weights_scale: f32 = 1.0,
};

pub const LoadOptions = struct {
    /// Interleave weights for the x8 kernels (otherwise plain per-row kernels).
    repack: bool = true,
    /// Fast two-stage coarse-to-fine output projection on lm_head.
    prune_vocab: bool = true,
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
        .i32 => @intCast(@max(0, a.item(i32, idx))),
        .u32 => a.item(u32, idx),
        .u64 => a.item(u64, idx),
        .i64 => @intCast(@max(0, a.item(i64, idx))),
        .u16 => a.item(u16, idx),
        .u8 => a.item(u8, idx),
        else => null,
    };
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
            return @intCast(f.getUint(k) orelse {
                std.log.err("missing metadata key {s}", .{k});
                return error.MissingMetadata;
            });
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

    const head_dim: usize = @intCast(file.getUint(key(arch_s, &kb, "attention.key_length")) orelse dim / n_heads);
    const key_length_swa: usize = @intCast(file.getUint(key(arch_s, &kb, "attention.key_length_swa")) orelse head_dim);
    if (head_dim == 0 or key_length_swa == 0) return error.InvalidConfig;

    var n_rot: usize = @intCast(file.getUint(key(arch_s, &kb, "rope.dimension_count")) orelse head_dim);
    var n_rot_swa: usize = @intCast(file.getUint(key(arch_s, &kb, "rope.dimension_count_swa")) orelse key_length_swa);
    var rope_scale: f32 = 1;
    if (file.getString(key(arch_s, &kb, "rope.scaling.type"))) |t| {
        if (std.mem.eql(u8, t, "linear")) {
            rope_scale = @floatCast(1.0 / (file.getFloat(key(arch_s, &kb, "rope.scaling.factor")) orelse 1));
        } else if (!std.mem.eql(u8, t, "none")) {
            std.log.warn("rope scaling '{s}' not implemented; long contexts may degrade", .{t});
        }
    }

    const conv_kernel: usize = @intCast(file.getUint(key(arch_s, &kb, "shortconv.l_cache")) orelse 0);
    const shared_kv_layers: usize = @intCast(file.getUint(key(arch_s, &kb, "attention.shared_kv_layers")) orelse 0);
    if (shared_kv_layers >= n_layers) return error.InvalidConfig;
    if (arch == .gemma4) {
        n_rot = @min(@as(usize, 128), head_dim);
        n_rot_swa = @min(@as(usize, 256), key_length_swa);
    }

    const n_experts: usize = @intCast(file.getUint(key(arch_s, &kb, "expert_count")) orelse file.getUint("expert_count") orelse 0);
    const n_experts_used: usize = @intCast(file.getUint(key(arch_s, &kb, "expert_used_count")) orelse file.getUint("expert_used_count") orelse @min(n_experts, 2));
    const n_shared_experts: usize = @intCast(file.getUint(key(arch_s, &kb, "expert_shared_count")) orelse file.getUint("expert_shared_count") orelse 0);
    const expert_feed_forward_length: usize = @intCast(file.getUint(key(arch_s, &kb, "expert_feed_forward_length")) orelse ffn_dim);
    if (n_experts > 0 and (n_experts_used == 0 or n_experts_used > max_active_experts or expert_feed_forward_length == 0)) {
        return error.InvalidConfig;
    }

    var attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    if (arch == .gemma3 and n_layers == 62) {
        // gemma_pytorch: the 27B scales queries by 1 / sqrt(dim / n_heads).
        attn_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(dim / n_heads)));
    }

    for (0..n_layers) |i| {
        const kv = layerKvHeads(file, arch_s, i);
        if (kv == 0 and conv_kernel < 2) return error.InvalidConfig;
        if (kv != 0 and n_heads % kv != 0) return error.InvalidConfig;
    }
    if (n_rot > head_dim or n_rot % 2 != 0 or n_rot_swa > key_length_swa or n_rot_swa % 2 != 0) return error.InvalidConfig;

    const rope_base: f32 = @floatCast(file.getFloat(key(arch_s, &kb, "rope.freq_base")) orelse 10000);
    return .{
        .arch_prefix = arch_s,
        .cfg = .{
            .arch = arch,
            .dim = dim,
            .n_layers = n_layers,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .q_dim = n_heads * head_dim,
            .kv_dim = n_kv_heads * head_dim,
            .ffn_dim = ffn_dim,
            .vocab = 0, // Populated during tensor binding from token_embd.weight
            .eps = @floatCast(file.getFloat(key(arch_s, &kb, "attention.layer_norm_rms_epsilon")) orelse 1e-5),
            .rope_base = rope_base,
            .rope_scale = rope_scale,
            .n_rot = n_rot,
            .rope_neox = arch != .llama,
            .ctx_train = @intCast(file.getUint(key(arch_s, &kb, "context_length")) orelse 4096),
            .swa_window = @intCast(file.getUint(key(arch_s, &kb, "attention.sliding_window")) orelse 0),
            .rope_base_swa = @floatCast(file.getFloat(key(arch_s, &kb, "rope.freq_base_swa")) orelse if (arch == .gemma3 or arch == .gemma4) 10000 else rope_base),
            .rope_scale_swa = if (arch == .lfm2) rope_scale else 1,
            .key_length_swa = key_length_swa,
            .n_rot_swa = n_rot_swa,
            .final_logit_softcapping = @floatCast(file.getFloat(key(arch_s, &kb, "final_logit_softcapping")) orelse 0),
            .n_embd_per_layer = @intCast(file.getUint(key(arch_s, &kb, "embedding_length_per_layer_input")) orelse 0),
            .shared_kv_layers = shared_kv_layers,
            .conv_kernel = conv_kernel,
            .embd_scale = if (arch == .gemma3 or arch == .gemma4) @sqrt(@as(f32, @floatFromInt(dim))) else 1,
            .attn_scale = attn_scale,
            .gelu = (arch == .gemma3 or arch == .gemma4),
            .n_experts = n_experts,
            .n_experts_used = n_experts_used,
            .n_shared_experts = n_shared_experts,
            .expert_feed_forward_length = expert_feed_forward_length,
            .expert_weights_scale = @floatCast(file.getFloat(key(arch_s, &kb, "expert_weights_scale")) orelse 1.0),
        },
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
    return @intCast(file.getUint(k) orelse (file.getUint(key(arch_prefix, &kb, "attention.head_count")) orelse 0));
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

    const opts: LoadOptions = .{};
    try std.testing.expect(opts.repack);
    try std.testing.expect(opts.prune_vocab);
}
