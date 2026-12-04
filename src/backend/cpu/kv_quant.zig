//! KV-cache quantization, FWHT rotation, and Polynomial Maximization Method (PMM) adaptive scaling.
//! Zero-dependency pure Zig module.

const std = @import("std");

pub const V8f = @Vector(8, f32);
pub const V8i32 = @Vector(8, i32);

/// Fast Walsh-Hadamard Transform (FWHT) for power-of-2 length vectors.
/// Rotates activations by orthogonal matrix H_d (H_d * H_d^T = I),
/// preserving all inner products and norms exactly (<H x, H y> == <x, y>)
/// while diffusing heavy-tail outlier dimensions into Gaussian statistics via CLT.
pub inline fn fwhtSimd(x: []f32) void {
    const n = x.len;
    std.debug.assert(n > 0 and (n & (n - 1)) == 0);
    const norm_s = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    if (n < 8) {
        var len: usize = 1;
        while (len < n) : (len *= 2) {
            var i: usize = 0;
            while (i < n) : (i += 2 * len) {
                for (0..len) |j| {
                    const u = x[i + j];
                    const v = x[i + len + j];
                    x[i + j] = u + v;
                    x[i + len + j] = u - v;
                }
            }
        }
        for (x) |*v| v.* *= norm_s;
        return;
    }

    const norm_v: V8f = @splat(norm_s);
    const s1: V8f = .{ 1, -1, 1, -1, 1, -1, 1, -1 };
    const s2: V8f = .{ 1, 1, -1, -1, 1, 1, -1, -1 };
    const s4: V8f = .{ 1, 1, 1, 1, -1, -1, -1, -1 };
    var idx: usize = 0;
    while (idx < n) : (idx += 8) {
        const u: V8f = x[idx..][0..8].*;
        const e1 = @shuffle(f32, u, undefined, [8]i32{ 0, 0, 2, 2, 4, 4, 6, 6 });
        const o1 = @shuffle(f32, u, undefined, [8]i32{ 1, 1, 3, 3, 5, 5, 7, 7 });
        const t1 = @mulAdd(V8f, o1, s1, e1);
        const e2 = @shuffle(f32, t1, undefined, [8]i32{ 0, 1, 0, 1, 4, 5, 4, 5 });
        const o2 = @shuffle(f32, t1, undefined, [8]i32{ 2, 3, 2, 3, 6, 7, 6, 7 });
        const t2 = @mulAdd(V8f, o2, s2, e2);
        const e4 = @shuffle(f32, t2, undefined, [8]i32{ 0, 1, 2, 3, 0, 1, 2, 3 });
        const o4 = @shuffle(f32, t2, undefined, [8]i32{ 4, 5, 6, 7, 4, 5, 6, 7 });
        const t3 = @mulAdd(V8f, o4, s4, e4);
        x[idx..][0..8].* = if (n == 8) t3 * norm_v else t3;
    }
    var len: usize = 8;
    while (len < n) : (len *= 2) {
        const last = (len * 2 == n);
        var i: usize = 0;
        while (i < n) : (i += 2 * len) {
            var j: usize = 0;
            while (j < len) : (j += 8) {
                const u: V8f = x[i + j ..][0..8].*;
                const v: V8f = x[i + len + j ..][0..8].*;
                if (last) {
                    x[i + j ..][0..8].* = (u + v) * norm_v;
                    x[i + len + j ..][0..8].* = (u - v) * norm_v;
                } else {
                    x[i + j ..][0..8].* = u + v;
                    x[i + len + j ..][0..8].* = u - v;
                }
            }
        }
    }
}

pub const PmmStats = struct { g2: f32, eta: f32 };

pub inline fn pmmStats(xs: *const [32]f32, amax: f32) PmmStats {
    const inv_a: V8f = @splat(1.0 / amax);
    var s1: V8f = @splat(0);
    inline for (0..4) |j| {
        const raw = @as(V8f, xs[j * 8 ..][0..8].*);
        const clean = @select(f32, raw == raw, raw, @as(V8f, @splat(0)));
        s1 += clean * inv_a;
    }
    const mu = @reduce(.Add, s1) / 32.0;
    const mu_v: V8f = @splat(mu);

    var s2: V8f = @splat(0);
    var s3: V8f = @splat(0);
    var s4: V8f = @splat(0);
    inline for (0..4) |j| {
        const raw = @as(V8f, xs[j * 8 ..][0..8].*);
        const clean = @select(f32, raw == raw, raw, @as(V8f, @splat(0)));
        const d = clean * inv_a - mu_v;
        const d2 = d * d;
        s2 += d2;
        s3 += d2 * d;
        s4 += d2 * d2;
    }
    const var_c = @max(@reduce(.Add, s2) / 32.0, 1e-12);
    const sigma = @sqrt(var_c);
    const c3 = @reduce(.Add, s3) / 32.0;
    const c4 = @reduce(.Add, s4) / 32.0 - 3.0 * var_c * var_c;

    const gamma3 = c3 / (sigma * var_c);
    const gamma4 = c4 / (var_c * var_c);
    const denom = 2.0 + gamma4;
    const g2 = if (denom > 1e-4) std.math.clamp(1.0 - (gamma3 * gamma3) / denom, 0.1, 1.0) else 1.0;

    const h2_denom = c4 + 2.0 * var_c * var_c;
    const h2 = if (h2_denom > 1e-12) -c3 / h2_denom else 0.0;
    const theta_shift = mu + h2 * var_c;
    const eta = @abs(theta_shift) / sigma;
    return .{ .g2 = g2, .eta = eta };
}

/// PMM (Polynomial Maximization Method) scale estimation for 4-bit block quantization.
/// Evaluates sample moments (m1..m4) and Kunchenko's non-Gaussian variance reduction
/// factor g2 = 1 - gamma3^2 / (2 + gamma4) with asymmetric shift \hat{\theta} = m1 + h2 * (m2c - c2)
/// where h2 = -c3 / (c4 + 2*c2^2), adapting the clipping boundary to skewed activation distributions.
pub inline fn pmmScaleBlock32_q4(xs: *const [32]f32, amax: f32) f32 {
    if (!(amax > 1e-12) or !std.math.isFinite(amax)) return 0;
    const st = pmmStats(xs, amax);
    const asym_penalty = std.math.clamp(0.035 * st.eta, 0.0, 0.05);
    const factor: f32 = std.math.clamp(0.935 + 0.035 * st.g2 - asym_penalty, 0.88, 0.98);
    return amax * factor;
}

/// PMM scale estimation for 2-bit block quantization (q2_0 / q2_k).
/// 2-bit quantization has only 4 levels (-3, -1, 1, 3); adapting the scale
/// to sample variance, kurtosis, and asymmetric shift prevents single outliers
/// from compressing all inner representations.
pub inline fn pmmScaleBlock32_q2(xs: *const [32]f32, amax: f32) f32 {
    if (!(amax > 1e-12) or !std.math.isFinite(amax)) return 0;
    const st = pmmStats(xs, amax);
    const asym_penalty = std.math.clamp(0.05 * st.eta, 0.0, 0.07);
    const factor: f32 = std.math.clamp(0.830 + 0.050 * st.g2 - asym_penalty, 0.75, 0.92);
    return amax * factor;
}

inline fn safeClampRound(v: V8f, lo: f32, hi: f32) V8i32 {
    const clean = @select(f32, v == v, v, @as(V8f, @splat(0)));
    const clamped = @min(@max(clean, @as(V8f, @splat(lo))), @as(V8f, @splat(hi)));
    return @intFromFloat(@round(clamped));
}

/// Quantize one 32-value block: max-abs i8 values written with stride
/// `stride` starting at `vals`, f16 scale at `sc`.
pub inline fn quantBlock32(xs: *const [32]f32, vals: [*]u8, stride: usize, sc: *align(1) f16) void {
    var amax: V8f = @splat(0);
    inline for (0..4) |j| amax = @max(amax, @abs(@as(V8f, xs[j * 8 ..][0..8].*)));
    const m_raw = @reduce(.Max, amax);
    if (!(m_raw > 1e-12) or !std.math.isFinite(m_raw)) {
        inline for (0..32) |i| vals[i * stride] = 0;
        sc.* = 0;
        return;
    }
    const m = @min(m_raw * 0.996, 65504.0 * 127.0);
    const inv = 127.0 / m;
    if (!std.math.isFinite(inv)) {
        inline for (0..32) |i| vals[i * stride] = 0;
        sc.* = 0;
        return;
    }
    const id: V8f = @splat(inv);
    sc.* = @floatCast(m / 127.0);
    inline for (0..4) |j| {
        const v = @as(V8f, xs[j * 8 ..][0..8].*) * id;
        const qc = safeClampRound(v, -127.0, 127.0);
        const qb: @Vector(8, i8) = @intCast(qc);
        inline for (0..8) |i| vals[(j * 8 + i) * stride] = @bitCast(qb[i]);
    }
}

/// Quantize one 32-value block to symmetric 4-bit nibbles:
/// values in [-7, 7] represented as 4-bit two's complement in [0, 15],
/// written to `q4[0..32]`, with f16 scale written to `sc`.
pub inline fn quantBlock32_q4(xs: *const [32]f32, q4: *[32]u8, sc: *align(1) f16) void {
    var amax: V8f = @splat(0);
    inline for (0..4) |j| amax = @max(amax, @abs(@as(V8f, xs[j * 8 ..][0..8].*)));
    const m_raw = @reduce(.Max, amax);
    if (!(m_raw > 1e-12) or !std.math.isFinite(m_raw)) {
        @memset(q4, 0);
        sc.* = 0;
        return;
    }
    const m_pmm = pmmScaleBlock32_q4(xs, m_raw);
    if (!(m_pmm > 1e-12) or !std.math.isFinite(m_pmm)) {
        @memset(q4, 0);
        sc.* = 0;
        return;
    }
    const m = @min(m_pmm, 65504.0 * 7.0);
    const id: V8f = @splat(7.0 / m);
    sc.* = @floatCast(m / 7.0);
    inline for (0..4) |j| {
        const v = @as(V8f, xs[j * 8 ..][0..8].*) * id;
        const qc = safeClampRound(v, -7.0, 7.0);
        const qb: @Vector(8, i8) = @intCast(qc);
        const qu: [8]u8 = @as(@Vector(8, u8), @bitCast(qb)) & @as(@Vector(8, u8), @splat(0x0F));
        q4[j * 8 ..][0..8].* = qu;
    }
}

/// Quantize one 32-value block to symmetric 2-bit levels:
/// values in {-3, -1, 1, 3} mapped to codes {0, 1, 2, 3},
/// written to `q2[0..32]`, with f16 scale written to `sc`.
pub inline fn quantBlock32_q2(xs: *const [32]f32, q2: *[32]u8, sc: *align(1) f16) void {
    var amax: V8f = @splat(0);
    inline for (0..4) |j| amax = @max(amax, @abs(@as(V8f, xs[j * 8 ..][0..8].*)));
    const m_raw = @reduce(.Max, amax);
    if (!(m_raw > 1e-12) or !std.math.isFinite(m_raw)) {
        @memset(q2, 1);
        sc.* = 0;
        return;
    }
    const m_pmm = pmmScaleBlock32_q2(xs, m_raw);
    if (!(m_pmm > 1e-12) or !std.math.isFinite(m_pmm)) {
        @memset(q2, 1);
        sc.* = 0;
        return;
    }
    const m = @min(m_pmm, 65504.0 * 3.0);
    const s = m / 3.0;
    sc.* = @floatCast(s);
    const id: V8f = @splat(1.0 / s);
    inline for (0..4) |j| {
        const v = @as(V8f, xs[j * 8 ..][0..8].*) * id;
        const mapped = v * @as(V8f, @splat(0.5)) + @as(V8f, @splat(1.5));
        const qc = safeClampRound(mapped, 0.0, 3.0);
        const qb: @Vector(8, u8) = @intCast(qc);
        q2[j * 8 ..][0..8].* = qb;
    }
}

/// Pack one rotated Key vector at tile position `pl` (0..15) into a Q2_K K-cache tile.
pub inline fn packQ2KTile(kt: [*]u8, kq: []const f32, hd: usize, pl: usize) void {
    const byte_idx = pl % 4;
    const shift: u3 = @intCast((pl / 4) * 2);
    const mask = ~(@as(u8, 0x03) << shift);
    var b: usize = 0;
    while (b < hd / 32) : (b += 1) {
        var q2_k: [32]u8 = undefined;
        var sc_k: f16 = undefined;
        quantBlock32_q2(kq[b * 32 ..][0..32], &q2_k, &sc_k);
        const k_bp = kt + b * 160;
        if (pl == 0) @memset(k_bp[0..128], 0);
        @as(*align(1) f16, @ptrCast(k_bp + 128 + pl * 2)).* = sc_k;
        inline for (0..32) |dp| {
            k_bp[dp * 4 + byte_idx] = (k_bp[dp * 4 + byte_idx] & mask) | (q2_k[dp] << shift);
        }
    }
}

/// Pack one rotated Key vector at tile position `pl` (0..15) into a Q4 K-cache tile.
pub inline fn packQ4KTile(kt: [*]u8, kq: []const f32, hd: usize, pl: usize) void {
    var b: usize = 0;
    while (b < hd / 32) : (b += 1) {
        var q4_k: [32]u8 = undefined;
        var sc_k: f16 = undefined;
        quantBlock32_q4(kq[b * 32 ..][0..32], &q4_k, &sc_k);
        const k_bp = kt + b * 288;
        if (pl == 0) @memset(k_bp[0..256], 0);
        @as(*align(1) f16, @ptrCast(k_bp + 256 + pl * 2)).* = sc_k;
        if (pl < 8) {
            inline for (0..32) |dp| k_bp[dp * 8 + pl] = (k_bp[dp * 8 + pl] & 0xF0) | q4_k[dp];
        } else {
            inline for (0..32) |dp| k_bp[dp * 8 + (pl - 8)] = (k_bp[dp * 8 + (pl - 8)] & 0x0F) | (q4_k[dp] << 4);
        }
    }
}

/// Pack one rotated Value vector at tile position `pl` (0..15) into a Q2 V-cache tile.
pub inline fn packQ2VTile(vt: [*]u8, vq: []const f32, hd: usize, pl: usize) void {
    var b: usize = 0;
    while (b < hd / 32) : (b += 1) {
        var q2_v: [32]u8 = undefined;
        var sc_v: f16 = undefined;
        quantBlock32_q2(vq[b * 32 ..][0..32], &q2_v, &sc_v);
        @as(*align(1) f16, @ptrCast(vt + 4 * hd + b * 32 + pl * 2)).* = sc_v;
        const v_dst = vt + pl * (hd / 4) + b * 8;
        const d0: @Vector(8, u8) = q2_v[0..8].*;
        const d1: @Vector(8, u8) = q2_v[8..16].*;
        const d2: @Vector(8, u8) = q2_v[16..24].*;
        const d3: @Vector(8, u8) = q2_v[24..32].*;
        const v_packed: [8]u8 = d0 | (d1 << @as(@Vector(8, u8), @splat(2))) | (d2 << @as(@Vector(8, u8), @splat(4))) | (d3 << @as(@Vector(8, u8), @splat(6)));
        @memcpy(v_dst[0..8], &v_packed);
    }
}

/// Pack one rotated Value vector at tile position `pl` (0..15) into a Q4 V-cache tile.
pub inline fn packQ4VTile(vt: [*]u8, vq: []const f32, hd: usize, pl: usize) void {
    var b: usize = 0;
    while (b < hd / 32) : (b += 1) {
        var q4_v: [32]u8 = undefined;
        var sc_v: f16 = undefined;
        quantBlock32_q4(vq[b * 32 ..][0..32], &q4_v, &sc_v);
        @as(*align(1) f16, @ptrCast(vt + 8 * hd + b * 32 + pl * 2)).* = sc_v;
        const v_dst = vt + pl * (hd / 2) + b * 16;
        const q_lo: @Vector(8, u8) = q4_v[0..8].*;
        const q_hi: @Vector(8, u8) = q4_v[8..16].*;
        const v0: [8]u8 = q_lo | (q_hi << @as(@Vector(8, u8), @splat(4)));
        const q_lo2: @Vector(8, u8) = q4_v[16..24].*;
        const q_hi2: @Vector(8, u8) = q4_v[24..32].*;
        const v1: [8]u8 = q_lo2 | (q_hi2 << @as(@Vector(8, u8), @splat(4)));
        @memcpy(v_dst[0..8], &v0);
        @memcpy(v_dst[8..16], &v1);
    }
}

test "PMM adaptive scale and asymmetric shift estimator on symmetric vs skewed data" {
    var sym_xs: [32]f32 = undefined;
    for (0..16) |i| {
        const val: f32 = @as(f32, @floatFromInt(i + 1)) * 0.1;
        sym_xs[i] = val;
        sym_xs[i + 16] = -val;
    }
    const sym_amax: f32 = 1.6;
    const s_q4 = pmmScaleBlock32_q4(&sym_xs, sym_amax);
    const s_q2 = pmmScaleBlock32_q2(&sym_xs, sym_amax);
    try std.testing.expect(s_q4 > 1.45 and s_q4 <= sym_amax);
    try std.testing.expect(s_q2 > 1.25 and s_q2 <= sym_amax);

    var skewed_xs: [32]f32 = undefined;
    for (0..31) |i| {
        skewed_xs[i] = @as(f32, @floatFromInt(i % 5)) * 0.2 - 0.2;
    }
    skewed_xs[31] = 6.0;
    const skew_amax: f32 = 6.0;

    const skew_s_q4 = pmmScaleBlock32_q4(&skewed_xs, skew_amax);
    const skew_s_q2 = pmmScaleBlock32_q2(&skewed_xs, skew_amax);

    const ratio_q4 = skew_s_q4 / skew_amax;
    const ratio_q2 = skew_s_q2 / skew_amax;
    try std.testing.expect(ratio_q4 < 0.95);
    try std.testing.expect(ratio_q2 < 0.85);

    var q2: [32]u8 = undefined;
    var sc_q2: f16 = undefined;
    quantBlock32_q2(&skewed_xs, &q2, &sc_q2);
    try std.testing.expect(sc_q2 > 0);

    var q4: [32]u8 = undefined;
    var sc_q4: f16 = undefined;
    quantBlock32_q4(&skewed_xs, &q4, &sc_q4);
    try std.testing.expect(sc_q4 > 0);
}

test "quantBlock32* handles tiny, subnormal, overflow, NaN, and Inf safely" {
    const cases = [_]f32{ 0.0, 1e-15, 1e-40, 1e10, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (cases) |val| {
        var xs: [32]f32 = @splat(0.0);
        xs[0] = val;
        if (std.math.isNan(val)) xs[1] = 1.0;

        var q8: [32]u8 = undefined;
        var sc8: f16 = undefined;
        quantBlock32(&xs, &q8, 1, &sc8);
        try std.testing.expect(std.math.isFinite(@as(f32, sc8)));

        var q4: [32]u8 = undefined;
        var sc4: f16 = undefined;
        quantBlock32_q4(&xs, &q4, &sc4);
        try std.testing.expect(std.math.isFinite(@as(f32, sc4)));
        for (q4) |b| try std.testing.expect(b <= 15);

        var q2: [32]u8 = undefined;
        var sc2: f16 = undefined;
        quantBlock32_q2(&xs, &q2, &sc2);
        try std.testing.expect(std.math.isFinite(@as(f32, sc2)));
        for (q2) |b| try std.testing.expect(b <= 3);
    }
}

test "PMM scale invariance across 1e-5..1e10 and fwhtSimd n=4" {
    var base_xs: [32]f32 = undefined;
    for (0..31) |i| base_xs[i] = @as(f32, @floatFromInt(i % 5)) * 0.2 - 0.2;
    base_xs[31] = 6.0;

    const r4_base = pmmScaleBlock32_q4(&base_xs, 6.0) / 6.0;
    const r2_base = pmmScaleBlock32_q2(&base_xs, 6.0) / 6.0;

    for ([_]f32{ 1e-5, 1e6, 1e10 }) |mult| {
        var scaled: [32]f32 = undefined;
        for (base_xs, 0..) |v, i| scaled[i] = v * mult;
        const amax = 6.0 * mult;
        const s4 = pmmScaleBlock32_q4(&scaled, amax);
        const s2 = pmmScaleBlock32_q2(&scaled, amax);
        try std.testing.expect(std.math.isFinite(s4));
        try std.testing.expect(std.math.isFinite(s2));
        try std.testing.expectApproxEqAbs(r4_base, s4 / amax, 1e-4);
        try std.testing.expectApproxEqAbs(r2_base, s2 / amax, 1e-4);
    }

    var v4 = [_]f32{ 1.0, -2.0, 3.0, -4.0 };
    fwhtSimd(&v4);
    var norm2: f32 = 0;
    for (v4) |x| norm2 += x * x;
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), norm2, 1e-4);
}
