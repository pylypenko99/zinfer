//! Backend-agnostic GGUF tensor and layer/FFN descriptors (`RawTensor`, `*Of(T)`).
//!
//! Zero dependency on CPU repacking, SIMD, or thread pools.

const std = @import("std");
const gguf = @import("gguf.zig");
const GgmlType = gguf.GgmlType;

pub const RawTensor = struct {
    typ: GgmlType,
    data: [*]const u8,
    rows: usize,
    cols: usize,
    /// Bytes per row in the raw GGUF layout.
    row_bytes: usize,

    pub inline fn row(t: *const RawTensor, r: usize) [*]const u8 {
        return t.data + r * t.row_bytes;
    }

    pub fn byteLen(t: *const RawTensor) !usize {
        return std.math.mul(usize, t.rows, t.row_bytes);
    }

    pub inline fn bytes(t: *const RawTensor) []const u8 {
        return t.data[0 .. t.rows * t.row_bytes];
    }
};

pub fn DenseFfnOf(comptime T: type) type {
    return struct {
        w_gate: T,
        w_up: T,
        w_down: T,
    };
}

pub fn ExpertOf(comptime T: type) type {
    return struct {
        w_gate: T,
        w_up: T,
        w_down: T,
    };
}

pub fn MoEFfnOf(comptime T: type) type {
    return struct {
        router: T,
        experts: []ExpertOf(T),
        shared: ?DenseFfnOf(T) = null,
        shared_gate: ?[]const f32 = null,
    };
}

pub fn FfnOf(comptime T: type) type {
    return union(enum) {
        dense: DenseFfnOf(T),
        moe: MoEFfnOf(T),
    };
}

pub fn AttentionOf(comptime T: type) type {
    return struct {
        wq: T,
        wk: ?T = null,
        wv: ?T = null,
        wo: T,
        /// Per-head sigmoid output gate (LFM3).
        gate: ?T = null,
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
        v_norm: bool = false,
    };
}

/// DeepSeek Multi-Head Latent Attention (MLA) descriptor.
pub fn MlaAttentionOf(comptime T: type) type {
    return struct {
        wq_a: ?T = null,
        wq_b: ?T = null,
        wq: ?T = null,
        wkv_a: T,
        wkv_b: T,
        wo: T,
        q_a_norm: ?[]const f32 = null,
        kv_a_norm: ?[]const f32 = null,
        kv_slot: usize,
        kv_lora_rank: usize,
        qk_nope_head_dim: usize,
        qk_rope_head_dim: usize,
        v_head_dim: usize,
        attn_scale: f32 = 1.0,
    };
}

/// LFM gated short convolution: y = C * conv(B * x), all from one in_proj.
pub fn ShortConvOf(comptime T: type) type {
    return struct {
        in_proj: T,
        out_proj: T,
        /// Depthwise causal kernel, transposed to [tap][channel].
        kernel: []const f32,
        /// Index of this layer's convolution state.
        slot: usize,
    };
}

pub fn LayerOf(comptime T: type) type {
    return struct {
        attn_norm: []const f32,
        ffn_norm: []const f32,
        /// Sandwich norms applied to the mixer / FFN output before the residual add.
        post_mix_norm: ?[]const f32 = null,
        post_ffn_norm: ?[]const f32 = null,
        mixer: union(enum) {
            attention: AttentionOf(T),
            shortconv: ShortConvOf(T),
            mla: MlaAttentionOf(T),
        },
        ffn: FfnOf(T),
        inp_gate: ?T = null,
        proj: ?T = null,
        per_layer_post_norm: ?[]const f32 = null,
        layer_output_scale: ?f32 = null,

        pub inline fn ffnUp(L: *const @This()) *const T {
            return switch (L.ffn) {
                .dense => |*d| &d.w_up,
                .moe => |*m| if (m.experts.len > 0) &m.experts[0].w_up else if (m.shared) |*s| &s.w_up else &m.router,
            };
        }

        pub inline fn ffnDown(L: *const @This()) *const T {
            return switch (L.ffn) {
                .dense => |*d| &d.w_down,
                .moe => |*m| if (m.experts.len > 0) &m.experts[0].w_down else if (m.shared) |*s| &s.w_down else &m.router,
            };
        }
    };
}

pub const RawDenseFfn = DenseFfnOf(RawTensor);
pub const RawExpert = ExpertOf(RawTensor);
pub const RawMoEFfn = MoEFfnOf(RawTensor);
pub const RawFfn = FfnOf(RawTensor);
pub const RawAttention = AttentionOf(RawTensor);
pub const RawShortConv = ShortConvOf(RawTensor);
pub const RawMlaAttention = MlaAttentionOf(RawTensor);
pub const RawLayer = LayerOf(RawTensor);

test "RawTensor row, bytes, byteLen, and overflow check" {
    const buf = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const t: RawTensor = .{
        .typ = .q4_0,
        .data = &buf,
        .rows = 3,
        .cols = 32,
        .row_bytes = 4,
    };

    try std.testing.expectEqual(@as(usize, 12), try t.byteLen());
    try std.testing.expectEqualSlices(u8, &buf, t.bytes());
    try std.testing.expectEqual(@as(u8, 1), t.row(0)[0]);
    try std.testing.expectEqual(@as(u8, 5), t.row(1)[0]);
    try std.testing.expectEqual(@as(u8, 9), t.row(2)[0]);

    const huge: RawTensor = .{
        .typ = .f32,
        .data = &buf,
        .rows = std.math.maxInt(usize),
        .cols = 2,
        .row_bytes = 2,
    };
    try std.testing.expectError(error.Overflow, huge.byteLen());
}
