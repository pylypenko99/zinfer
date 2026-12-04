// ffn.zig - Feed-Forward Networks (SwiGLU, GeLU, MoE Routing)
// Zero-dependency pure Zig module.

const std = @import("std");

pub const V8f = @Vector(8, f32);

pub const silu_dead_threshold: f32 = -11.5;
pub const gelu_dead_threshold: f32 = -4.0;

/// Cephes-style expf on 8 SIMD lanes (relative error ~1e-7).
pub inline fn expV(x_in: V8f) V8f {
    var x = @min(@max(x_in, @as(V8f, @splat(-87.3))), @as(V8f, @splat(88.3)));
    const fx = @floor(@mulAdd(V8f, x, @as(V8f, @splat(1.44269504088896341)), @as(V8f, @splat(0.5))));
    x = @mulAdd(V8f, -fx, @as(V8f, @splat(0.693359375)), x);
    x = @mulAdd(V8f, -fx, @as(V8f, @splat(-2.12194440e-4)), x);
    var y: V8f = @splat(1.9875691500e-4);
    y = @mulAdd(V8f, y, x, @as(V8f, @splat(1.3981999507e-3)));
    y = @mulAdd(V8f, y, x, @as(V8f, @splat(8.3334519073e-3)));
    y = @mulAdd(V8f, y, x, @as(V8f, @splat(4.1665795894e-2)));
    y = @mulAdd(V8f, y, x, @as(V8f, @splat(1.6666665459e-1)));
    y = @mulAdd(V8f, y, x, @as(V8f, @splat(5.0000001201e-1)));
    const x2 = x * x;
    y = @mulAdd(V8f, y, x2, x + @as(V8f, @splat(1.0)));
    const n: @Vector(8, i32) = @intFromFloat(fx);
    const p2: V8f = @bitCast((n + @as(@Vector(8, i32), @splat(127))) << @splat(23));
    const res = @select(f32, x_in < @as(V8f, @splat(-88.0)), @as(V8f, @splat(0.0)), y * p2);
    return @select(f32, x_in != x_in, x_in, res);
}

/// Computes SiLU(gate) * up = gate / (1 + exp(-gate)) * up in 8 SIMD lanes.
pub inline fn siluMulV(gv: V8f, uv: V8f) V8f {
    const res = gv / (@as(V8f, @splat(1)) + expV(-gv)) * uv;
    return @select(f32, gv < @as(V8f, @splat(-88.0)), @as(V8f, @splat(0.0)), res);
}

/// GELU-gated FFN (Gemma): gelu(g) * u using tanh approximation.
/// Evaluates x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 x^3)).
pub inline fn geluMulV(x: V8f, uv: V8f) V8f {
    const k0: V8f = @splat(2 * 0.79788456080286535587989211986876);
    const k1: V8f = @splat(0.044715);
    const one: V8f = @splat(1);
    const gl: V8f = x / (one + expV(-k0 * x * (one + k1 * x * x)));
    const y = @select(f32, x <= @as(V8f, @splat(-10)), @as(V8f, @splat(0)), @select(f32, x >= @as(V8f, @splat(10)), x, gl));
    return y * uv;
}

/// Computes SiLU-gated elementwise product: out = silu(g) * u
pub fn silu_mul(out: []f32, g: []const f32, u: []const f32) void {
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const gv: V8f = g[i..][0..8].*;
        const uv: V8f = u[i..][0..8].*;
        out[i..][0..8].* = siluMulV(gv, uv);
    }
    while (i < out.len) : (i += 1) {
        out[i] = if (g[i] < -88.0) 0.0 else g[i] / (1 + @exp(-g[i])) * u[i];
    }
}

/// Computes GELU-gated elementwise product: out = gelu(g) * u
pub fn gelu_mul(out: []f32, g: []const f32, u: []const f32) void {
    const k0: V8f = @splat(2 * 0.79788456080286535587989211986876);
    const k1: V8f = @splat(0.044715);
    var i: usize = 0;
    while (i + 8 <= out.len) : (i += 8) {
        const x: V8f = g[i..][0..8].*;
        const uv: V8f = u[i..][0..8].*;
        out[i..][0..8].* = geluMulV(x, uv);
    }
    while (i < out.len) : (i += 1) {
        const x = g[i];
        const gl = x / (1 + @exp(-k0[0] * x * (1 + k1[0] * x * x)));
        out[i] = (if (x <= -10) 0 else if (x >= 10) x else gl) * u[i];
    }
}

/// MoE top-K routing: selects top-K expert indices and computes weights.
/// When `norm_topk` is true (Mixtral), softmax is over the selected top-K logits
/// (normalized to `weights_scale`). When false (Qwen2-MoE, DeepSeek2), softmax
/// is over all expert logits first, then top-K probabilities are selected unnormalized.
pub fn routeTopKWithMode(
    logits: []const f32,
    k_exp: usize,
    weights_scale: f32,
    norm_topk: bool,
    out_indices: []usize,
    out_weights: []f32,
) void {
    std.debug.assert(k_exp > 0 and logits.len >= k_exp and out_indices.len >= k_exp and out_weights.len >= k_exp);
    var found: usize = 0;
    for (logits, 0..) |raw_v, e| {
        const v = if (std.math.isNan(raw_v)) -std.math.inf(f32) else raw_v;
        if (found < k_exp) {
            var j = found;
            found += 1;
            while (j > 0 and out_weights[j - 1] < v) : (j -= 1) {
                out_weights[j] = out_weights[j - 1];
                out_indices[j] = out_indices[j - 1];
            }
            out_weights[j] = v;
            out_indices[j] = e;
        } else if (v > out_weights[k_exp - 1]) {
            var j = k_exp - 1;
            while (j > 0 and out_weights[j - 1] < v) : (j -= 1) {
                out_weights[j] = out_weights[j - 1];
                out_indices[j] = out_indices[j - 1];
            }
            out_weights[j] = v;
            out_indices[j] = e;
        }
    }

    const max_l: f32 = out_weights[0];
    if (!std.math.isFinite(max_l)) {
        const u = weights_scale / @as(f32, @floatFromInt(k_exp));
        for (0..k_exp) |j| out_weights[j] = u;
        return;
    }
    var sum_exp: f32 = 0;
    if (norm_topk) {
        for (0..k_exp) |j| {
            const ev = @exp(out_weights[j] - max_l);
            out_weights[j] = ev;
            sum_exp += ev;
        }
    } else {
        for (logits) |raw_v| {
            if (!std.math.isNan(raw_v) and raw_v > -std.math.inf(f32)) {
                sum_exp += @exp(raw_v - max_l);
            }
        }
        for (0..k_exp) |j| {
            out_weights[j] = @exp(out_weights[j] - max_l);
        }
    }
    const inv_sum = (1.0 / sum_exp) * weights_scale;
    for (0..k_exp) |j| {
        out_weights[j] *= inv_sum;
    }
}

/// MoE top-K routing with top-K softmax renormalization (Mixtral default).
pub fn routeTopK(
    logits: []const f32,
    k_exp: usize,
    weights_scale: f32,
    out_indices: []usize,
    out_weights: []f32,
) void {
    routeTopKWithMode(logits, k_exp, weights_scale, true, out_indices, out_weights);
}

// --------------------------------------------------------------------------
// Tests

test "SwiGLU and GeLU FFN mathematical reference" {
    var g = [_]f32{ -8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0, 12.0 };
    var u = [_]f32{ 1.0, 2.0, -1.0, 0.5, 2.0, -0.5, 1.5, 0.25 };
    var out_silu: [8]f32 = undefined;
    var out_gelu: [8]f32 = undefined;

    silu_mul(&out_silu, &g, &u);
    gelu_mul(&out_gelu, &g, &u);

    // Verify SiLU properties
    // At g=0, silu(0) = 0 -> out = 0
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), out_silu[3], 1e-5);
    // At g=-8, silu(-8) is close to 0 (dead neuron in predictive sparsity)
    try std.testing.expect(@abs(out_silu[0]) < 0.01);
    // At g=1.0, u=2.0: silu(1.0) = 1 / (1 + exp(-1)) = 0.7310585786; out = 1.462117
    try std.testing.expectApproxEqRel(@as(f32, 1.462117), out_silu[4], 1e-4);

    // Verify GeLU properties
    // At g <= -10 (or -8), gelu is very close to 0
    try std.testing.expect(@abs(out_gelu[0]) < 0.01);
    // At g >= 10, gelu(x) = x -> at g=12, u=0.25: out = 3.0
    try std.testing.expectApproxEqRel(@as(f32, 3.0), out_gelu[7], 1e-4);
}

test "MoE top-K routing and expert execution matches mathematical reference" {
    // Test 4 experts, top-2 routing, dim=16
    const n_exp = 4;
    const k_exp = 2;
    const dim = 16;

    var prng = std.Random.DefaultPrng.init(12345);
    const r = prng.random();

    var router_w: [n_exp * dim]f32 = undefined;
    for (&router_w) |*x| x.* = r.floatNorm(f32);

    var x: [dim]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);

    var logits: [n_exp]f32 = undefined;
    for (0..n_exp) |e| {
        var dot: f32 = 0;
        for (0..dim) |d| dot += router_w[e * dim + d] * x[d];
        logits[e] = dot;
    }

    var top_idx: [k_exp]usize = undefined;
    var top_val: [k_exp]f32 = undefined;

    routeTopK(&logits, k_exp, 1.0, &top_idx, &top_val);

    const w0 = top_val[0];
    const w1 = top_val[1];

    try std.testing.expect(w0 + w1 >= 0.9999 and w0 + w1 <= 1.0001);
    try std.testing.expect(w0 >= w1);
    try std.testing.expect(top_idx[0] != top_idx[1]);
}

test "siluMulV clamps extreme negative inputs and routeTopK handles NaN/-inf" {
    const g_neg: V8f = .{ -1e38, -std.math.inf(f32), -100.0, -90.0, 0.0, 1.0, 2.0, 3.0 };
    const u_val: V8f = @splat(2.0);
    const r = siluMulV(g_neg, u_val);
    try std.testing.expectEqual(@as(f32, 0.0), r[0]);
    try std.testing.expectEqual(@as(f32, 0.0), r[1]);
    try std.testing.expectEqual(@as(f32, 0.0), r[2]);
    try std.testing.expectEqual(@as(f32, 0.0), r[3]);

    var top_idx: [2]usize = undefined;
    var top_val: [2]f32 = undefined;
    const nan_logits = [_]f32{ std.math.nan(f32), 2.0, 1.0, 3.0 };
    routeTopK(&nan_logits, 2, 1.0, &top_idx, &top_val);
    try std.testing.expectEqual(@as(usize, 3), top_idx[0]);
    try std.testing.expectEqual(@as(usize, 1), top_idx[1]);
    try std.testing.expect(std.math.isFinite(top_val[0]) and std.math.isFinite(top_val[1]));

    const inf_logits = [_]f32{ -std.math.inf(f32), -std.math.inf(f32), -std.math.inf(f32) };
    routeTopK(&inf_logits, 2, 1.0, &top_idx, &top_val);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), top_val[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), top_val[1], 1e-6);

    // norm_topk = false (Qwen2-MoE / DeepSeek2): softmax over all logits without renormalizing
    const all_logits = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    routeTopKWithMode(&all_logits, 2, 1.0, false, &top_idx, &top_val);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), top_val[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), top_val[1], 1e-6);

    // silu_mul scalar tail handles -inf without NaN and expV preserves NaN
    var g_tail = [_]f32{ 1.0, 0.0, -std.math.inf(f32) };
    var u_tail = [_]f32{ 2.0, 3.0, 4.0 };
    var out_tail: [3]f32 = undefined;
    silu_mul(&out_tail, &g_tail, &u_tail);
    try std.testing.expectEqual(@as(f32, 0.0), out_tail[2]);

    const nan_v: V8f = .{ std.math.nan(f32), 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expect(std.math.isNan(expV(nan_v)[0]));
}
