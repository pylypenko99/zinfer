// rope.zig - Rotary Position Embedding (RoPE) and NTK-Aware Frequency Scaling
// Zero-dependency pure Zig module.

const std = @import("std");

/// Computes inverse frequencies for RoPE: \theta_i = base^(-2i/d) * scale.
/// If optional frequency factors (e.g. from rope_freqs.weight) are provided, divides by them.
pub fn ropeFreqs(base: f32, scale: f32, factors: ?[]const f32, out: []f32) void {
    std.debug.assert(base > 0);
    if (factors) |fr| std.debug.assert(fr.len >= out.len);
    const n_rot = out.len * 2;
    for (out, 0..) |*v, i| {
        const e = -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_rot));
        var w = std.math.pow(f64, base, e) * scale;
        if (factors) |fr| if (fr[i] != 0) {
            w /= fr[i];
        };
        v.* = @floatCast(w);
    }
}

/// Dynamically scales RoPE base frequency according to NTK-aware context extension:
/// \theta_{ntk} = \theta_{base} * \alpha^{d / (d - 2)}, where \alpha = ctx / ctx_train.
/// Prevents perplexity explosion and attention score degradation when context length
/// exceeds the original training sequence length.
pub fn ntkAwareBase(rope_base: f32, ctx: usize, ctx_train: usize, head_dim: usize) f32 {
    if (ctx > ctx_train and ctx_train > 0 and head_dim > 2) {
        const alpha = @as(f64, @floatFromInt(ctx)) / @as(f64, @floatFromInt(ctx_train));
        const exponent = @as(f64, @floatFromInt(head_dim)) / @as(f64, @floatFromInt(head_dim - 2));
        const scale = std.math.pow(f64, alpha, exponent);
        return @floatCast(@as(f64, rope_base) * scale);
    }
    return rope_base;
}

/// Precomputes cosine and sine tables for `ntok` tokens starting at position `pos0`.
/// Table layout per token: [half cos values, half sin values] where half = n_rot / 2.
pub fn precomputeRopeTable(table: []f32, freqs: []const f32, pos0: usize, ntok: usize, n_rot: usize) void {
    const half = n_rot / 2;
    std.debug.assert(n_rot % 2 == 0 and freqs.len <= half and table.len >= ntok * n_rot);
    for (0..ntok) |t| {
        const p: f64 = @floatFromInt(pos0 + t);
        const cs = table[t * n_rot ..];
        for (freqs, 0..) |f, i| {
            const a = p * @as(f64, f);
            cs[i] = @floatCast(@cos(a));
            cs[half + i] = @floatCast(@sin(a));
        }
    }
}

const V8f = @Vector(8, f32);

/// Applies 2D rotary embedding in-place to vector `v` of length (n_heads * hd).
/// Supports both NeoX style (split halves: [0..half] and [half..n_rot]) and
/// standard interleaved style (pairs: 2*i and 2*i+1).
pub fn applyRope(v: []f32, cs: []const f32, hd: usize, n_rot: usize, rope_neox: bool) void {
    const half = n_rot / 2;
    std.debug.assert(hd > 0 and v.len % hd == 0 and half * 2 <= hd and cs.len >= half * 2);
    var h: usize = 0;
    while (h < v.len) : (h += hd) {
        const x = v[h..][0..hd];
        if (rope_neox) {
            var i: usize = 0;
            while (i + 8 <= half) : (i += 8) {
                const a: V8f = x[i..][0..8].*;
                const b: V8f = x[half + i ..][0..8].*;
                const c: V8f = cs[i..][0..8].*;
                const s: V8f = cs[half + i ..][0..8].*;
                x[i..][0..8].* = @mulAdd(V8f, a, c, -(b * s));
                x[half + i ..][0..8].* = @mulAdd(V8f, a, s, b * c);
            }
            while (i < half) : (i += 1) {
                const a = x[i];
                const b = x[half + i];
                x[i] = a * cs[i] - b * cs[half + i];
                x[half + i] = a * cs[half + i] + b * cs[i];
            }
        } else {
            for (0..half) |i| {
                const ia = 2 * i;
                const ib = 2 * i + 1;
                const a = x[ia];
                const b = x[ib];
                x[ia] = a * cs[i] - b * cs[half + i];
                x[ib] = a * cs[half + i] + b * cs[i];
            }
        }
    }
}

// --------------------------------------------------------------------------
// Tests

test "RoPE mathematical reference and NTK-aware frequency scaling" {
    const head_dim = 128;
    const half = head_dim / 2;
    const base: f32 = 10000.0;

    var freqs: [half]f32 = undefined;
    ropeFreqs(base, 1.0, null, &freqs);

    // Verify monotonic frequency decrease
    try std.testing.expect(freqs[0] > freqs[half - 1]);
    try std.testing.expect(freqs[0] >= 0.99 and freqs[0] <= 1.01);

    // Verify NTK scaling preserves low frequencies while scaling base
    const ctx_train = 4096;
    const ctx_extended = 16384;
    const base_ntk = ntkAwareBase(base, ctx_extended, ctx_train, head_dim);
    try std.testing.expect(base_ntk > base);

    var freqs_ntk: [half]f32 = undefined;
    ropeFreqs(base_ntk, 1.0, null, &freqs_ntk);
    // Wavelength at lowest frequency is scaled
    try std.testing.expect(freqs_ntk[half - 1] < freqs[half - 1]);

    // Test RoPE orthogonal rotation preserves vector norm
    var table: [head_dim]f32 = undefined;
    precomputeRopeTable(&table, &freqs, 10, 1, head_dim);

    var v: [head_dim]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @sin(@as(f32, @floatFromInt(i + 1)));

    var norm_before: f32 = 0;
    for (v) |x| norm_before += x * x;

    applyRope(&v, &table, head_dim, head_dim, true);

    var norm_after: f32 = 0;
    for (v) |x| norm_after += x * x;

    try std.testing.expectApproxEqRel(norm_before, norm_after, 1e-4);
}

test "applyRope NeoX SIMD matches scalar reference for aligned and tail lengths" {
    const cases = [_]struct { hd: usize, n_rot: usize }{
        .{ .hd = 128, .n_rot = 128 },
        .{ .hd = 32, .n_rot = 20 },
    };
    var prng = std.Random.DefaultPrng.init(99);
    for (cases) |tc| {
        const half = tc.n_rot / 2;
        var freqs: [64]f32 = undefined;
        ropeFreqs(10000.0, 1.0, null, freqs[0..half]);
        var table: [128]f32 = undefined;
        precomputeRopeTable(table[0..tc.n_rot], freqs[0..half], 7, 1, tc.n_rot);

        const total = 2 * tc.hd;
        var v_simd: [256]f32 = undefined;
        var v_ref: [256]f32 = undefined;
        for (0..total) |idx| {
            const val = prng.random().floatNorm(f32);
            v_simd[idx] = val;
            v_ref[idx] = val;
        }

        applyRope(v_simd[0..total], table[0..tc.n_rot], tc.hd, tc.n_rot, true);

        // Scalar reference for NeoX
        var h: usize = 0;
        while (h < total) : (h += tc.hd) {
            const xr = v_ref[h..][0..tc.hd];
            for (0..half) |i| {
                const a = xr[i];
                const b = xr[i + half];
                xr[i] = a * table[i] - b * table[half + i];
                xr[i + half] = a * table[half + i] + b * table[i];
            }
        }
        for (0..total) |idx| {
            try std.testing.expectApproxEqAbs(v_ref[idx], v_simd[idx], 1e-5);
        }
    }
}
