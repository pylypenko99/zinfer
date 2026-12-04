//! Offline GGUF weight quantization with Kunchenko's Polynomial Maximization
//! Method (PMM), importance-weighted least squares (imatrix), and QuaRot
//! orthogonal Walsh-Hadamard rotation (FWHT).

const std = @import("std");
const gguf = @import("../../core/gguf.zig");
const quant = @import("quant.zig");
const kv_quant = @import("kv_quant.zig");
const pool_mod = @import("pool.zig");

const GgmlType = gguf.GgmlType;
const Pool = pool_mod.Pool;
const Chunks = pool_mod.Chunks;

pub const Preset = enum {
    f32,
    f16,
    q8_0,
    q6_k,
    q4_k_m,
    q4_k_s,
    q4_k,
    q4_0,
    q3_k_m,
    q3_k,
    q2_k,

    pub fn parse(raw: []const u8) ?Preset {
        const map = .{
            .{ "f32", Preset.f32 },
            .{ "f16", Preset.f16 },
            .{ "q8_0", Preset.q8_0 },
            .{ "q6_k", Preset.q6_k },
            .{ "q4_k_m", Preset.q4_k_m },
            .{ "q4_k_s", Preset.q4_k_s },
            .{ "q4_k", Preset.q4_k },
            .{ "q4_0", Preset.q4_0 },
            .{ "q3_k_m", Preset.q3_k_m },
            .{ "q3_k", Preset.q3_k },
            .{ "q2_k", Preset.q2_k },
        };
        inline for (map) |kv| {
            if (std.ascii.eqlIgnoreCase(raw, kv[0])) return kv[1];
        }
        return null;
    }

    pub fn fileType(self: Preset) u32 {
        return switch (self) {
            .f32 => 0,
            .f16 => 1,
            .q4_0 => 2,
            .q8_0 => 7,
            .q2_k => 10,
            .q3_k => 11,
            .q3_k_m => 12,
            .q4_k_s => 14,
            .q4_k, .q4_k_m => 15,
            .q6_k => 18,
        };
    }

    pub fn baseType(self: Preset) GgmlType {
        return switch (self) {
            .f32 => .f32,
            .f16 => .f16,
            .q8_0 => .q8_0,
            .q6_k => .q6_k,
            .q4_k_m, .q4_k_s, .q4_k => .q4_k,
            .q4_0 => .q4_0,
            .q3_k_m, .q3_k => .q3_k,
            .q2_k => .q2_k,
        };
    }
};

/// Select output `GgmlType` for a tensor under `preset`, matching llama.cpp-style
/// sensitivity upgrades for embeddings, LM head, `attn_v`, `attn_output`, and `ffn_down`.
pub fn chooseTensorType(preset: Preset, name: []const u8, ti: gguf.TensorInfo, n_layers: usize) GgmlType {
    if (ti.n_dims <= 1) return .f32;
    if (preset == .f32) return .f32;
    if (preset == .f16) return .f16;

    // Small 1D/router/conv tensors stay high-precision.
    if (std.mem.endsWith(u8, name, "shortconv.conv.weight") or
        std.mem.endsWith(u8, name, "ssm_conv1d.weight") or
        std.mem.endsWith(u8, name, "ffn_gate_inp.weight"))
    {
        return .f32;
    }

    var target = preset.baseType();
    if (std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "per_layer_model_proj.weight") or std.mem.eql(u8, name, "token_embd_per_layer.weight")) {
        target = switch (preset) {
            .q4_k_m, .q4_k_s, .q3_k_m => .q6_k,
            .q2_k => .q4_k,
            .q8_0 => .q8_0,
            else => preset.baseType(),
        };
    } else if (std.mem.eql(u8, name, "output.weight")) {
        target = switch (preset) {
            .q8_0 => .q8_0,
            else => .q6_k,
        };
    } else if (std.mem.startsWith(u8, name, "blk.")) {
        var layer_idx: usize = 0;
        var rest = name[4..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
            layer_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch 0;
            rest = rest[dot + 1 ..];
        }
        const is_edge = layer_idx < (n_layers / 8) or layer_idx >= n_layers -| (n_layers / 8);
        const is_v_out_down = std.mem.eql(u8, rest, "attn_v.weight") or
            std.mem.eql(u8, rest, "attn_output.weight") or
            std.mem.eql(u8, rest, "ffn_down.weight") or
            std.mem.eql(u8, rest, "ffn_down_exps.weight");

        switch (preset) {
            .q4_k_m => {
                if (is_v_out_down and (is_edge or (layer_idx & 1) == 0)) target = .q6_k;
            },
            .q3_k_m => {
                if (std.mem.eql(u8, rest, "attn_v.weight") or
                    std.mem.eql(u8, rest, "attn_output.weight") or
                    std.mem.eql(u8, rest, "ffn_down.weight"))
                {
                    target = if (is_edge and !std.mem.eql(u8, rest, "attn_output.weight")) .q6_k else .q4_k;
                }
            },
            .q2_k => {
                if (std.mem.eql(u8, rest, "attn_v.weight") or
                    (std.mem.eql(u8, rest, "ffn_down.weight") and is_edge))
                {
                    target = .q4_k;
                }
            },
            else => {},
        }
    }

    const cols = std.math.cast(usize, ti.dims[0]) orelse return .f16;
    const l = target.layout() orelse return .f16;
    if (cols % l.block == 0) return target;
    if (cols % 32 == 0) return if (preset == .q8_0 or target == .q6_k) .q8_0 else .q4_0;
    return .f16;
}

// ---------------------------------------------------------------------------
// Exact inverse scale bit-packers (matching `quant.scalesK4` and `quant.scalesQ3K`)

/// Pack 8 6-bit scales (`0..63`) and 8 6-bit mins (`0..63`) into 12 bytes
/// in the exact bit layout decoded by `quant.scalesK4`.
pub fn packScalesK4(scales: [8]u8, mins: [8]u8) [12]u8 {
    var out: [12]u8 = undefined;
    for (0..4) |j| {
        const sc_lo = scales[j] & 63;
        const mn_lo = mins[j] & 63;
        const sc_hi = scales[j + 4] & 63;
        const mn_hi = mins[j + 4] & 63;
        out[j] = sc_lo | ((sc_hi >> 4) << 6);
        out[j + 4] = mn_lo | ((mn_hi >> 4) << 6);
        out[j + 8] = (sc_hi & 15) | ((mn_hi & 15) << 4);
    }
    return out;
}

/// Pack 16 6-bit unsigned scales (`0..63`, storing `s + 32`) into 12 bytes
/// in the exact bit layout decoded by `quant.scalesQ3K`.
pub fn packScalesQ3K(scales: [16]u8) [12]u8 {
    var out: [12]u8 = undefined;
    for (0..4) |j| {
        const s0 = scales[j] & 63;
        const s4 = scales[j + 4] & 63;
        const s8 = scales[j + 8] & 63;
        const s12 = scales[j + 12] & 63;
        out[j] = (s0 & 15) | ((s8 & 15) << 4);
        out[j + 4] = (s4 & 15) | ((s12 & 15) << 4);
        out[j + 8] = ((s0 >> 4) & 3) |
            (((s4 >> 4) & 3) << 2) |
            (((s8 >> 4) & 3) << 4) |
            (((s12 >> 4) & 3) << 6);
    }
    return out;
}

// ---------------------------------------------------------------------------
// PMM (Kunchenko Polynomial Maximization Method) + Importance-Weighted LS

/// Compute weighted empirical cumulants (`g2`, `eta`) over `xs / amax`.
pub fn pmmWeightedStats(xs: []const f32, imp: ?[]const f32, amax: f32) kv_quant.PmmStats {
    if (!(amax > 1e-12) or xs.len == 0) return .{ .g2 = 1.0, .eta = 0.0 };
    const inv_a = 1.0 / @as(f64, amax);

    var w_sum: f64 = 0.0;
    var s1: f64 = 0.0;
    for (xs, 0..) |x, i| {
        const clean: f64 = if (std.math.isFinite(x)) x else 0.0;
        const w: f64 = if (imp) |iw| @max(@as(f64, iw[i]), 1e-6) else 1.0;
        w_sum += w;
        s1 += w * (clean * inv_a);
    }
    const mu = s1 / @max(w_sum, 1e-12);

    var s2: f64 = 0.0;
    var s3: f64 = 0.0;
    var s4: f64 = 0.0;
    for (xs, 0..) |x, i| {
        const clean: f64 = if (std.math.isFinite(x)) x else 0.0;
        const w: f64 = if (imp) |iw| @max(@as(f64, iw[i]), 1e-6) else 1.0;
        const d = clean * inv_a - mu;
        const d2 = d * d;
        s2 += w * d2;
        s3 += w * d2 * d;
        s4 += w * d2 * d2;
    }

    const inv_w = 1.0 / @max(w_sum, 1e-12);
    const var_c = @max(s2 * inv_w, 1e-12);
    const sigma = @sqrt(var_c);
    const c3 = s3 * inv_w;
    const c4 = s4 * inv_w - 3.0 * var_c * var_c;

    const gamma3 = c3 / (sigma * var_c);
    const gamma4 = c4 / (var_c * var_c);
    const denom = 2.0 + gamma4;
    const g2: f64 = if (denom > 1e-4) std.math.clamp(1.0 - (gamma3 * gamma3) / denom, 0.1, 1.0) else 1.0;

    const h2_denom = c4 + 2.0 * var_c * var_c;
    const h2: f64 = if (h2_denom > 1e-12) -c3 / h2_denom else 0.0;
    const theta_shift = mu + h2 * var_c;
    const eta = @abs(theta_shift) / sigma;

    return .{ .g2 = @floatCast(g2), .eta = @floatCast(eta) };
}

pub inline fn pmmInitClipRatio(st: kv_quant.PmmStats, n_bits: u4) f32 {
    return switch (n_bits) {
        2 => std.math.clamp(0.82 + 0.06 * st.g2 - std.math.clamp(0.05 * st.eta, 0.0, 0.08), 0.72, 0.94),
        3 => std.math.clamp(0.88 + 0.05 * st.g2 - std.math.clamp(0.04 * st.eta, 0.0, 0.06), 0.80, 0.96),
        else => std.math.clamp(0.93 + 0.04 * st.g2 - std.math.clamp(0.035 * st.eta, 0.0, 0.05), 0.86, 0.99),
    };
}

inline fn cleanFloat(x: f32) f32 {
    return if (std.math.isFinite(x)) x else 0.0;
}

inline fn weightAt(imp: ?[]const f32, i: usize) f32 {
    return if (imp) |iw| @max(cleanFloat(iw[i]), 1e-6) else 1.0;
}

/// Optimal symmetric scale `d` minimizing `sum_j imp_j * (x_j - d * q_j)^2`
/// with `q_j in [qmin, qmax]`.
pub fn findOptimalSymmetricScale(
    xs: []const f32,
    imp: ?[]const f32,
    qmin: i32,
    qmax: i32,
    n_bits: u4,
    use_pmm: bool,
) f32 {
    var w_sum: f64 = 0.0;
    var w_x2: f64 = 0.0;
    var amax: f32 = 0.0;
    var max_abs_neg: f32 = 0.0;
    var max_abs_pos: f32 = 0.0;
    for (xs, 0..) |raw_x, i| {
        const x = cleanFloat(raw_x);
        const w: f64 = weightAt(imp, i);
        w_sum += w;
        w_x2 += w * @as(f64, x) * @as(f64, x);
        const ax = @abs(x);
        if (ax > amax) amax = ax;
        if (x < 0 and -x > max_abs_neg) max_abs_neg = -x;
        if (x > 0 and x > max_abs_pos) max_abs_pos = x;
    }
    if (!(amax > 1e-12)) return 0.0;

    const abs_qmin: f32 = @floatFromInt(-qmin);
    const abs_qmax: f32 = @floatFromInt(qmax);
    const d_naive = @max(max_abs_neg / abs_qmin, max_abs_pos / abs_qmax);

    if (!use_pmm and imp == null) {
        return d_naive;
    }

    const st = pmmWeightedStats(xs, imp, amax);
    const clip_pmm = pmmInitClipRatio(st, n_bits);
    const sigma_w: f32 = @floatCast(@sqrt(w_x2 / @max(w_sum, 1e-12)));
    const q_span: f32 = 0.5 * (abs_qmin + abs_qmax);
    const d_sig2 = (2.2 * sigma_w) / q_span;
    const d_sig3 = (3.2 * sigma_w) / q_span;

    // Search centered around PMM clipping prediction, weighted-sigma anchors, and naive max.
    const candidates = [_]f32{
        d_sig2,
        d_sig3,
        d_naive * 0.72,
        d_naive * 0.80,
        d_naive * 0.86,
        d_naive * 0.91,
        d_naive * 0.95,
        d_naive * clip_pmm,
        d_naive * 0.99,
        d_naive,
    };
    var best_d: f32 = d_naive;
    var best_err: f64 = std.math.inf(f64);

    for (candidates) |d0| {
        if (!(d0 > 1e-15)) continue;
        var d = d0;
        // Two WLS coordinate-descent refinement iterations from candidate scale.
        for (0..2) |_| {
            const inv_d = 1.0 / d;
            var num: f64 = 0.0;
            var den: f64 = 0.0;
            for (xs, 0..) |raw_x, i| {
                const x = cleanFloat(raw_x);
                const w: f64 = weightAt(imp, i);
                const q_i: i32 = @intFromFloat(@round(std.math.clamp(x * inv_d, @as(f32, @floatFromInt(qmin)), @as(f32, @floatFromInt(qmax)))));
                const qf: f64 = @floatFromInt(q_i);
                num += w * @as(f64, x) * qf;
                den += w * qf * qf;
            }
            if (den > 1e-12 and num > 0.0) {
                d = @floatCast(num / den);
            }
        }
        const inv_d = 1.0 / d;
        var err: f64 = 0.0;
        for (xs, 0..) |raw_x, i| {
            const x = cleanFloat(raw_x);
            const w: f64 = weightAt(imp, i);
            const q_i: i32 = @intFromFloat(@round(std.math.clamp(x * inv_d, @as(f32, @floatFromInt(qmin)), @as(f32, @floatFromInt(qmax)))));
            const diff = @as(f64, x) - @as(f64, d) * @as(f64, @floatFromInt(q_i));
            err += w * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best_d = d;
        }
    }
    return best_d;
}

pub const AffineScaleMin = struct {
    scale: f32,
    min_neg: f32, // decoded x ≈ scale * q - min_neg, with scale >= 0, min_neg >= 0
};

/// Optimal non-negative `(scale, min_neg)` minimizing `sum_j imp_j * (x_j - (scale*q_j - min_neg))^2`
/// where `q_j in [0, qmax]`.
pub fn findOptimalAffineScaleMin(
    xs: []const f32,
    imp: ?[]const f32,
    qmax: u8,
    n_bits: u4,
    use_pmm: bool,
) AffineScaleMin {
    var w_sum: f64 = 0.0;
    var w_x: f64 = 0.0;
    var w_x2: f64 = 0.0;
    var min_x: f32 = std.math.inf(f32);
    var max_x: f32 = -std.math.inf(f32);
    var amax: f32 = 0.0;
    for (xs, 0..) |raw_x, i| {
        const x = cleanFloat(raw_x);
        const w: f64 = weightAt(imp, i);
        w_sum += w;
        w_x += w * @as(f64, x);
        w_x2 += w * @as(f64, x) * @as(f64, x);
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        const ax = @abs(x);
        if (ax > amax) amax = ax;
    }
    if (!(amax > 1e-12)) return .{ .scale = 0.0, .min_neg = 0.0 };

    const qmax_f: f32 = @floatFromInt(qmax);
    if (min_x > 0.0) min_x = 0.0;
    const naive_min_neg = -min_x;
    const naive_scale = (max_x + naive_min_neg) / qmax_f;

    if (!use_pmm and imp == null) {
        return .{ .scale = naive_scale, .min_neg = naive_min_neg };
    }

    const st = pmmWeightedStats(xs, imp, amax);
    const pmm_r = pmmInitClipRatio(st, n_bits);
    const mu_w: f64 = w_x / @max(w_sum, 1e-12);
    const var_w: f64 = @max(w_x2 / @max(w_sum, 1e-12) - mu_w * mu_w, 1e-12);
    const sigma_w: f64 = @sqrt(var_w);

    const Span = struct { lo_neg: f32, hi_pos: f32 };
    const sig_lo2: f32 = @floatCast(@max(0.0, -(mu_w - 2.2 * sigma_w)));
    const sig_hi2: f32 = @floatCast(@max(0.0, mu_w + 2.2 * sigma_w));
    const sig_lo3: f32 = @floatCast(@max(0.0, -(mu_w - 3.2 * sigma_w)));
    const sig_hi3: f32 = @floatCast(@max(0.0, mu_w + 3.2 * sigma_w));

    const spans = [_]Span{
        .{ .lo_neg = sig_lo2, .hi_pos = sig_hi2 },
        .{ .lo_neg = sig_lo3, .hi_pos = sig_hi3 },
        .{ .lo_neg = naive_min_neg * 0.72, .hi_pos = @max(max_x * 0.72, 0.0) },
        .{ .lo_neg = naive_min_neg * 0.85, .hi_pos = @max(max_x * 0.85, 0.0) },
        .{ .lo_neg = naive_min_neg * pmm_r, .hi_pos = @max(max_x * pmm_r, 0.0) },
        .{ .lo_neg = naive_min_neg * 0.95, .hi_pos = @max(max_x * 0.95, 0.0) },
        .{ .lo_neg = naive_min_neg, .hi_pos = @max(max_x, 0.0) },
    };

    var best: AffineScaleMin = .{ .scale = naive_scale, .min_neg = naive_min_neg };
    var best_err: f64 = std.math.inf(f64);

    for (spans) |sp| {
        var d = (sp.hi_pos + sp.lo_neg) / qmax_f;
        var m = sp.lo_neg;
        if (!(d > 1e-15)) continue;

        // Iterative 2x2 weighted least squares over `(d, -m)`.
        for (0..3) |_| {
            const inv_d = 1.0 / d;
            var sw: f64 = 0.0;
            var sq: f64 = 0.0;
            var sq2: f64 = 0.0;
            var sx: f64 = 0.0;
            var sxq: f64 = 0.0;
            for (xs, 0..) |raw_x, i| {
                const x = cleanFloat(raw_x);
                const w: f64 = weightAt(imp, i);
                const qi: i32 = @intFromFloat(@round(std.math.clamp((x + m) * inv_d, 0.0, qmax_f)));
                const qf: f64 = @floatFromInt(qi);
                sw += w;
                sq += w * qf;
                sq2 += w * qf * qf;
                sx += w * @as(f64, x);
                sxq += w * @as(f64, x) * qf;
            }
            const det = sw * sq2 - sq * sq;
            if (det > 1e-12) {
                const new_d = (sw * sxq - sq * sx) / det;
                const new_c = (sq2 * sx - sq * sxq) / det; // x ≈ new_d * q + new_c, m = -new_c >= 0
                if (new_d > 1e-12) {
                    if (new_c <= 0.0) {
                        d = @floatCast(new_d);
                        m = @floatCast(-new_c);
                    } else {
                        d = @floatCast(sxq / @max(sq2, 1e-12));
                        m = 0.0;
                    }
                }
            }
        }

        const inv_d = 1.0 / d;
        var err: f64 = 0.0;
        for (xs, 0..) |raw_x, i| {
            const x = cleanFloat(raw_x);
            const w: f64 = weightAt(imp, i);
            const qi: i32 = @intFromFloat(@round(std.math.clamp((x + m) * inv_d, 0.0, qmax_f)));
            const diff = @as(f64, x) - (@as(f64, d) * @as(f64, @floatFromInt(qi)) - @as(f64, m));
            err += w * diff * diff;
        }
        if (err < best_err) {
            best_err = err;
            best = .{ .scale = d, .min_neg = m };
        }
    }

    return best;
}

// ---------------------------------------------------------------------------
// Block quantizers (100% layout-compatible with `quant.dequantRow`)

pub fn quantizeBlockQ8_0(xs: *const [32]f32) quant.BlockQ8_0 {
    var amax: f32 = 0.0;
    for (xs) |raw_x| {
        const ax = @abs(cleanFloat(raw_x));
        if (ax > amax) amax = ax;
    }
    if (!(amax > 1e-12)) return .{ .d = 0, .qs = @splat(0) };
    const d_f16: f16 = @floatCast(amax / 127.0);
    const d = quant.f16f(d_f16);
    const inv_d: f32 = if (d > 1e-15) 1.0 / d else 0.0;

    var qs: [32]i8 = undefined;
    for (xs, 0..) |raw_x, i| {
        const v = std.math.clamp(@round(cleanFloat(raw_x) * inv_d), -127.0, 127.0);
        qs[i] = @intFromFloat(v);
    }
    return .{ .d = d_f16, .qs = qs };
}

pub fn quantizeBlockQ4_0(xs: *const [32]f32, imp: ?*const [32]f32, use_pmm: bool) quant.BlockQ4_0 {
    const d_opt = findOptimalSymmetricScale(xs, if (imp) |p| p[0..] else null, -8, 7, 4, use_pmm);
    if (!(d_opt > 1e-15)) return .{ .d = 0, .qs = @splat(0x88) };
    const d_f16: f16 = @floatCast(d_opt);
    const d = quant.f16f(d_f16);
    const inv_d: f32 = if (d > 1e-15) 1.0 / d else 0.0;

    var qs: [16]u8 = undefined;
    for (0..16) |l| {
        const q_lo: i32 = @intFromFloat(@round(std.math.clamp(cleanFloat(xs[l]) * inv_d, -8.0, 7.0)));
        const q_hi: i32 = @intFromFloat(@round(std.math.clamp(cleanFloat(xs[16 + l]) * inv_d, -8.0, 7.0)));
        const u_lo: u8 = @intCast(q_lo + 8);
        const u_hi: u8 = @intCast(q_hi + 8);
        qs[l] = u_lo | (u_hi << 4);
    }
    return .{ .d = d_f16, .qs = qs };
}

pub fn quantizeBlockQ4_K(xs: *const [256]f32, imp: ?*const [256]f32, use_pmm: bool) quant.BlockQ4_K {
    var sc_f: [8]f32 = undefined;
    var mn_f: [8]f32 = undefined;
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;

    for (0..8) |b| {
        const sub = xs[b * 32 ..][0..32];
        const sub_imp: ?[]const f32 = if (imp) |iw| iw[b * 32 ..][0..32] else null;
        const opt = findOptimalAffineScaleMin(sub, sub_imp, 15, 4, use_pmm);
        sc_f[b] = opt.scale;
        mn_f[b] = opt.min_neg;
        if (opt.scale > max_sc) max_sc = opt.scale;
        if (opt.min_neg > max_mn) max_mn = opt.min_neg;
    }

    const d_f16: f16 = if (max_sc > 1e-15) @floatCast(max_sc / 63.0) else 0;
    const dmin_f16: f16 = if (max_mn > 1e-15) @floatCast(max_mn / 63.0) else 0;
    const d = quant.f16f(d_f16);
    const dmin = quant.f16f(dmin_f16);
    const inv_d = if (d > 1e-15) 1.0 / d else 0.0;
    const inv_dm = if (dmin > 1e-15) 1.0 / dmin else 0.0;

    var sc_q: [8]u8 = undefined;
    var mn_q: [8]u8 = undefined;
    for (0..8) |b| {
        sc_q[b] = @intFromFloat(@round(std.math.clamp(sc_f[b] * inv_d, 0.0, 63.0)));
        mn_q[b] = @intFromFloat(@round(std.math.clamp(mn_f[b] * inv_dm, 0.0, 63.0)));
    }

    var qs: [128]u8 = undefined;
    for (0..4) |j| {
        const b0 = 2 * j;
        const b1 = 2 * j + 1;
        const d0 = d * @as(f32, @floatFromInt(sc_q[b0]));
        const m0 = dmin * @as(f32, @floatFromInt(mn_q[b0]));
        const d1 = d * @as(f32, @floatFromInt(sc_q[b1]));
        const m1 = dmin * @as(f32, @floatFromInt(mn_q[b1]));
        const inv0: f32 = if (d0 > 1e-15) 1.0 / d0 else 0.0;
        const inv1: f32 = if (d1 > 1e-15) 1.0 / d1 else 0.0;

        for (0..32) |l| {
            const x0 = cleanFloat(xs[j * 64 + l]);
            const x1 = cleanFloat(xs[j * 64 + 32 + l]);
            const q0: u8 = if (inv0 > 0) @intFromFloat(@round(std.math.clamp((x0 + m0) * inv0, 0.0, 15.0))) else 0;
            const q1: u8 = if (inv1 > 0) @intFromFloat(@round(std.math.clamp((x1 + m1) * inv1, 0.0, 15.0))) else 0;
            qs[j * 32 + l] = q0 | (q1 << 4);
        }
    }

    return .{
        .d = d_f16,
        .dmin = dmin_f16,
        .scales = packScalesK4(sc_q, mn_q),
        .qs = qs,
    };
}

pub fn quantizeBlockQ2_K(xs: *const [256]f32, imp: ?*const [256]f32, use_pmm: bool) quant.BlockQ2_K {
    var sc_f: [16]f32 = undefined;
    var mn_f: [16]f32 = undefined;
    var max_sc: f32 = 0.0;
    var max_mn: f32 = 0.0;

    for (0..16) |b| {
        const sub = xs[b * 16 ..][0..16];
        const sub_imp: ?[]const f32 = if (imp) |iw| iw[b * 16 ..][0..16] else null;
        const opt = findOptimalAffineScaleMin(sub, sub_imp, 3, 2, use_pmm);
        sc_f[b] = opt.scale;
        mn_f[b] = opt.min_neg;
        if (opt.scale > max_sc) max_sc = opt.scale;
        if (opt.min_neg > max_mn) max_mn = opt.min_neg;
    }

    const d_f16: f16 = if (max_sc > 1e-15) @floatCast(max_sc / 15.0) else 0;
    const dmin_f16: f16 = if (max_mn > 1e-15) @floatCast(max_mn / 15.0) else 0;
    const d = quant.f16f(d_f16);
    const dmin = quant.f16f(dmin_f16);
    const inv_d = if (d > 1e-15) 1.0 / d else 0.0;
    const inv_dm = if (dmin > 1e-15) 1.0 / dmin else 0.0;

    var scales: [16]u8 = undefined;
    var qs: [64]u8 = @splat(0);
    for (0..16) |b| {
        const sq: u8 = @intFromFloat(@round(std.math.clamp(sc_f[b] * inv_d, 0.0, 15.0)));
        const mq: u8 = @intFromFloat(@round(std.math.clamp(mn_f[b] * inv_dm, 0.0, 15.0)));
        scales[b] = sq | (mq << 4);
    }

    for (0..2) |half| {
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const b0 = half * 8 + 2 * j;
            const b1 = b0 + 1;
            const d0 = d * @as(f32, @floatFromInt(scales[b0] & 0xf));
            const m0 = dmin * @as(f32, @floatFromInt(scales[b0] >> 4));
            const d1 = d * @as(f32, @floatFromInt(scales[b1] & 0xf));
            const m1 = dmin * @as(f32, @floatFromInt(scales[b1] >> 4));
            const inv0: f32 = if (d0 > 1e-15) 1.0 / d0 else 0.0;
            const inv1: f32 = if (d1 > 1e-15) 1.0 / d1 else 0.0;

            for (0..16) |l| {
                const x0 = cleanFloat(xs[half * 128 + j * 32 + l]);
                const x1 = cleanFloat(xs[half * 128 + j * 32 + 16 + l]);
                const q0: u8 = if (inv0 > 0) @intFromFloat(@round(std.math.clamp((x0 + m0) * inv0, 0.0, 3.0))) else 0;
                const q1: u8 = if (inv1 > 0) @intFromFloat(@round(std.math.clamp((x1 + m1) * inv1, 0.0, 3.0))) else 0;
                qs[half * 32 + l] |= q0 << shift;
                qs[half * 32 + 16 + l] |= q1 << shift;
            }
        }
    }

    return .{ .scales = scales, .qs = qs, .d = d_f16, .dmin = dmin_f16 };
}

pub fn quantizeBlockQ3_K(xs: *const [256]f32, imp: ?*const [256]f32, use_pmm: bool) quant.BlockQ3_K {
    var sc_f: [16]f32 = undefined;
    var max_abs_sc: f32 = 0.0;

    for (0..16) |b| {
        const sub = xs[b * 16 ..][0..16];
        const sub_imp: ?[]const f32 = if (imp) |iw| iw[b * 16 ..][0..16] else null;
        const opt_d = findOptimalSymmetricScale(sub, sub_imp, -4, 3, 3, use_pmm);
        sc_f[b] = opt_d;
        if (@abs(opt_d) > max_abs_sc) max_abs_sc = @abs(opt_d);
    }

    const d_f16: f16 = if (max_abs_sc > 1e-15) @floatCast(max_abs_sc / 31.0) else 0;
    const d = quant.f16f(d_f16);
    const inv_d = if (d > 1e-15) 1.0 / d else 0.0;

    var sc_u: [16]u8 = undefined;
    var sc_signed: [16]i32 = undefined;
    for (0..16) |b| {
        const sq: i32 = @intFromFloat(@round(std.math.clamp(sc_f[b] * inv_d, -32.0, 31.0)));
        sc_signed[b] = sq;
        sc_u[b] = @intCast(sq + 32);
    }

    var hmask: [32]u8 = @splat(0);
    var qs: [64]u8 = @splat(0);
    for (0..2) |half| {
        for (0..4) |j| {
            const shift: u3 = @intCast(j * 2);
            const m_bit: u8 = @as(u8, 1) << @intCast(half * 4 + j);
            const b0 = half * 8 + 2 * j;
            const b1 = b0 + 1;
            const d0 = d * @as(f32, @floatFromInt(sc_signed[b0]));
            const d1 = d * @as(f32, @floatFromInt(sc_signed[b1]));
            const inv0: f32 = if (@abs(d0) > 1e-15) 1.0 / d0 else 0.0;
            const inv1: f32 = if (@abs(d1) > 1e-15) 1.0 / d1 else 0.0;

            for (0..16) |l| {
                const x0 = cleanFloat(xs[half * 128 + j * 32 + l]);
                const x1 = cleanFloat(xs[half * 128 + j * 32 + 16 + l]);
                const q0: i32 = if (inv0 != 0) @intFromFloat(@round(std.math.clamp(x0 * inv0, -4.0, 3.0))) else 0;
                const q1: i32 = if (inv1 != 0) @intFromFloat(@round(std.math.clamp(x1 * inv1, -4.0, 3.0))) else 0;

                const lo0: u8 = @intCast((q0 + 4) & 3);
                const lo1: u8 = @intCast((q1 + 4) & 3);
                qs[half * 32 + l] |= lo0 << shift;
                qs[half * 32 + 16 + l] |= lo1 << shift;
                if (q0 >= 0) hmask[l] |= m_bit;
                if (q1 >= 0) hmask[16 + l] |= m_bit;
            }
        }
    }

    return .{
        .hmask = hmask,
        .qs = qs,
        .scales = packScalesQ3K(sc_u),
        .d = d_f16,
    };
}

pub fn quantizeBlockQ6_K(xs: *const [256]f32, imp: ?*const [256]f32, use_pmm: bool) quant.BlockQ6_K {
    var sc_f: [16]f32 = undefined;
    var max_abs_sc: f32 = 0.0;

    for (0..16) |b| {
        const sub = xs[b * 16 ..][0..16];
        const sub_imp: ?[]const f32 = if (imp) |iw| iw[b * 16 ..][0..16] else null;
        const opt_d = findOptimalSymmetricScale(sub, sub_imp, -32, 31, 6, use_pmm);
        sc_f[b] = opt_d;
        if (@abs(opt_d) > max_abs_sc) max_abs_sc = @abs(opt_d);
    }

    const d_f16: f16 = if (max_abs_sc > 1e-15) @floatCast(max_abs_sc / 127.0) else 0;
    const d = quant.f16f(d_f16);
    const inv_d = if (d > 1e-15) 1.0 / d else 0.0;

    var scales: [16]i8 = undefined;
    for (0..16) |b| {
        scales[b] = @intFromFloat(@round(std.math.clamp(sc_f[b] * inv_d, -127.0, 127.0)));
    }

    var ql: [128]u8 = @splat(0);
    var qh: [64]u8 = @splat(0);
    for (0..2) |half| {
        const yy = xs[half * 128 ..][0..128];
        const sb_base = half * 8;
        const ql_h = ql[half * 64 ..][0..64];
        const qh_h = qh[half * 32 ..][0..32];

        for (0..32) |l| {
            const is = l / 16;
            const d0 = d * @as(f32, @floatFromInt(scales[sb_base + is]));
            const d1 = d * @as(f32, @floatFromInt(scales[sb_base + is + 2]));
            const d2 = d * @as(f32, @floatFromInt(scales[sb_base + is + 4]));
            const d3 = d * @as(f32, @floatFromInt(scales[sb_base + is + 6]));
            const inv0: f32 = if (@abs(d0) > 1e-15) 1.0 / d0 else 0.0;
            const inv1: f32 = if (@abs(d1) > 1e-15) 1.0 / d1 else 0.0;
            const inv2: f32 = if (@abs(d2) > 1e-15) 1.0 / d2 else 0.0;
            const inv3: f32 = if (@abs(d3) > 1e-15) 1.0 / d3 else 0.0;

            const q0: u8 = @intCast((if (inv0 != 0) @as(i32, @intFromFloat(@round(std.math.clamp(cleanFloat(yy[l]) * inv0, -32.0, 31.0)))) else 0) + 32);
            const q1: u8 = @intCast((if (inv1 != 0) @as(i32, @intFromFloat(@round(std.math.clamp(cleanFloat(yy[l + 32]) * inv1, -32.0, 31.0)))) else 0) + 32);
            const q2: u8 = @intCast((if (inv2 != 0) @as(i32, @intFromFloat(@round(std.math.clamp(cleanFloat(yy[l + 64]) * inv2, -32.0, 31.0)))) else 0) + 32);
            const q3: u8 = @intCast((if (inv3 != 0) @as(i32, @intFromFloat(@round(std.math.clamp(cleanFloat(yy[l + 96]) * inv3, -32.0, 31.0)))) else 0) + 32);

            ql_h[l] = (q0 & 0xf) | ((q2 & 0xf) << 4);
            ql_h[l + 32] = (q1 & 0xf) | ((q3 & 0xf) << 4);
            qh_h[l] = ((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) | (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6);
        }
    }

    return .{ .ql = ql, .qh = qh, .scales = scales, .d = d_f16 };
}

pub fn quantizeRow(
    dst_type: GgmlType,
    src: []const f32,
    imp: ?[]const f32,
    dst: []u8,
    use_pmm: bool,
) void {
    const n = src.len;
    switch (dst_type) {
        .f32 => {
            const out: [*]align(1) f32 = @ptrCast(dst.ptr);
            for (src, out[0..n]) |v, *o| o.* = v;
        },
        .f16 => {
            const out: [*]align(1) f16 = @ptrCast(dst.ptr);
            for (src, out[0..n]) |v, *o| o.* = @floatCast(v);
        },
        .q8_0 => {
            const out: [*]align(1) quant.BlockQ8_0 = @ptrCast(dst.ptr);
            for (0..n / 32) |b| out[b] = quantizeBlockQ8_0(src[b * 32 ..][0..32]);
        },
        .q4_0 => {
            const out: [*]align(1) quant.BlockQ4_0 = @ptrCast(dst.ptr);
            for (0..n / 32) |b| {
                const sub_imp: ?*const [32]f32 = if (imp) |iw| iw[b * 32 ..][0..32] else null;
                out[b] = quantizeBlockQ4_0(src[b * 32 ..][0..32], sub_imp, use_pmm);
            }
        },
        .q2_k => {
            const out: [*]align(1) quant.BlockQ2_K = @ptrCast(dst.ptr);
            for (0..n / 256) |b| {
                const sub_imp: ?*const [256]f32 = if (imp) |iw| iw[b * 256 ..][0..256] else null;
                out[b] = quantizeBlockQ2_K(src[b * 256 ..][0..256], sub_imp, use_pmm);
            }
        },
        .q3_k => {
            const out: [*]align(1) quant.BlockQ3_K = @ptrCast(dst.ptr);
            for (0..n / 256) |b| {
                const sub_imp: ?*const [256]f32 = if (imp) |iw| iw[b * 256 ..][0..256] else null;
                out[b] = quantizeBlockQ3_K(src[b * 256 ..][0..256], sub_imp, use_pmm);
            }
        },
        .q4_k => {
            const out: [*]align(1) quant.BlockQ4_K = @ptrCast(dst.ptr);
            for (0..n / 256) |b| {
                const sub_imp: ?*const [256]f32 = if (imp) |iw| iw[b * 256 ..][0..256] else null;
                out[b] = quantizeBlockQ4_K(src[b * 256 ..][0..256], sub_imp, use_pmm);
            }
        },
        .q6_k => {
            const out: [*]align(1) quant.BlockQ6_K = @ptrCast(dst.ptr);
            for (0..n / 256) |b| {
                const sub_imp: ?*const [256]f32 = if (imp) |iw| iw[b * 256 ..][0..256] else null;
                out[b] = quantizeBlockQ6_K(src[b * 256 ..][0..256], sub_imp, use_pmm);
            }
        },
        else => unreachable,
    }
}

pub fn quantizeMatrixParallel(
    pool: *Pool,
    dst_type: GgmlType,
    src: []const f32,
    rows: usize,
    cols: usize,
    imp: ?[]const f32,
    dst: []u8,
    use_pmm: bool,
) void {
    const row_bytes = dst_type.rowBytes(cols).?;
    const Job = struct {
        dst_type: GgmlType,
        src: []const f32,
        cols: usize,
        row_bytes: usize,
        imp: ?[]const f32,
        dst: []u8,
        use_pmm: bool,
        chunks: Chunks,
        fn run(j: *@This(), _: usize, _: usize) void {
            while (j.chunks.grab()) |range| {
                for (range[0]..range[1]) |r| {
                    quantizeRow(
                        j.dst_type,
                        j.src[r * j.cols ..][0..j.cols],
                        j.imp,
                        j.dst[r * j.row_bytes ..][0..j.row_bytes],
                        j.use_pmm,
                    );
                }
            }
        }
    };
    const chunk = if (pool.nth > 1) @max(1, rows / (pool.nth * 4)) else rows;
    var job: Job = .{
        .dst_type = dst_type,
        .src = src,
        .cols = cols,
        .row_bytes = row_bytes,
        .imp = imp,
        .dst = dst,
        .use_pmm = use_pmm,
        .chunks = .init(rows, chunk),
    };
    pool.run(&job, Job.run);
}

// ---------------------------------------------------------------------------
// Offline QuaRot FWHT & RMSNorm Folding

/// Largest power-of-2 divisor of `dim` (e.g. 576 -> 64, 2048 -> 2048).
pub fn fwhtBlockSize(dim: usize) usize {
    if (dim == 0) return 0;
    return @as(usize, 1) << @intCast(@ctz(dim));
}

fn fwhtStrided(ptr: [*]f32, n: usize, stride: usize) void {
    std.debug.assert(n > 0 and (n & (n - 1)) == 0);
    var len: usize = 1;
    while (len < n) : (len *= 2) {
        var i: usize = 0;
        while (i < n) : (i += 2 * len) {
            for (0..len) |j| {
                const a_idx = (i + j) * stride;
                const b_idx = (i + len + j) * stride;
                const u = ptr[a_idx];
                const v = ptr[b_idx];
                ptr[a_idx] = u + v;
                ptr[b_idx] = u - v;
            }
        }
    }
    const norm_s = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (0..n) |k| ptr[k * stride] *= norm_s;
}

/// Apply normalized block-diagonal FWHT along every row of a row-major `[rows, cols]` matrix.
pub fn applyFwhtRows(mat: []f32, rows: usize, cols: usize, block: usize) void {
    std.debug.assert(cols % block == 0 and block > 0 and (block & (block - 1)) == 0);
    for (0..rows) |r| {
        const row = mat[r * cols ..][0..cols];
        var c: usize = 0;
        while (c < cols) : (c += block) {
            kv_quant.fwhtSimd(row[c..][0..block]);
        }
    }
}

/// Apply normalized block-diagonal FWHT along every column of a row-major `[rows, cols]` matrix.
pub fn applyFwhtCols(mat: []f32, rows: usize, cols: usize, block: usize) void {
    std.debug.assert(rows % block == 0 and block > 0 and (block & (block - 1)) == 0);
    var r0: usize = 0;
    while (r0 < rows) : (r0 += block) {
        for (0..cols) |c| {
            fwhtStrided(mat.ptr + r0 * cols + c, block, cols);
        }
    }
}

/// Fold a 1D RMSNorm vector `norm[0..cols]` into matrix columns (`mat[r, c] *= scale`).
pub fn foldNormIntoRows(mat: []f32, rows: usize, cols: usize, norm: []const f32, add_one: bool) void {
    std.debug.assert(norm.len == cols);
    for (0..rows) |r| {
        const row = mat[r * cols ..][0..cols];
        for (row, norm) |*w, nw| {
            w.* *= if (add_one) (nw + 1.0) else nw;
        }
    }
}

/// Smooth column-importance weights inside each FWHT block after orthogonal mixing.
pub fn smoothImatrixForFwht(imp: []const f32, out: []f32, norm: ?[]const f32, add_one: bool, block: usize) void {
    std.debug.assert(imp.len == out.len and imp.len % block == 0);
    var c: usize = 0;
    while (c < imp.len) : (c += block) {
        var sum: f64 = 0.0;
        for (0..block) |j| {
            var v: f64 = imp[c + j];
            if (norm) |nw| {
                const g: f64 = if (add_one) @as(f64, nw[c + j]) + 1.0 else @as(f64, nw[c + j]);
                if (@abs(g) > 1e-6) v /= (g * g);
            }
            sum += v;
        }
        const mean: f32 = @floatCast(@max(sum / @as(f64, @floatFromInt(block)), 1e-8));
        for (0..block) |j| out[c + j] = mean;
    }
}

/// Compute relative L2 reconstruction error `||src - dequant(q)||_2 / ||src||_2`.
pub fn relativeRmse(dst_type: GgmlType, src: []const f32, qbytes: []const u8, cols: usize, tmp_deq: []f32) f64 {
    const rows = src.len / cols;
    const row_bytes = dst_type.rowBytes(cols).?;
    var err2: f64 = 0.0;
    var ref2: f64 = 0.0;
    for (0..rows) |r| {
        quant.dequantRow(dst_type, qbytes.ptr + r * row_bytes, tmp_deq);
        const srow = src[r * cols ..][0..cols];
        for (srow, tmp_deq) |s, d| {
            const sf: f64 = s;
            const df: f64 = d;
            const diff = sf - df;
            err2 += diff * diff;
            ref2 += sf * sf;
        }
    }
    return if (ref2 > 1e-18) @sqrt(err2 / ref2) else 0.0;
}

// ---------------------------------------------------------------------------
// Tests

test "packScalesK4 and packScalesQ3K are exact inverses of decoders" {
    const scales_k4 = [8]u8{ 0, 17, 63, 41, 5, 31, 48, 62 };
    const mins_k4 = [8]u8{ 63, 2, 19, 0, 33, 15, 44, 59 };
    const packed_k4 = packScalesK4(scales_k4, mins_k4);
    const decoded_k4 = quant.scalesK4(&packed_k4);
    try std.testing.expectEqualSlices(u8, &scales_k4, decoded_k4[0..8]);
    try std.testing.expectEqualSlices(u8, &mins_k4, decoded_k4[8..16]);

    const scales_q3 = [16]u8{ 0, 5, 15, 16, 31, 32, 47, 63, 1, 14, 29, 33, 40, 55, 60, 12 };
    const packed_q3 = packScalesQ3K(scales_q3);
    const decoded_q3 = quant.scalesQ3K(&packed_q3);
    try std.testing.expectEqualSlices(u8, &scales_q3, &decoded_q3);
}

test "quantize blocks match dequantRow and dotFloatRxN across all supported types" {
    var prng = std.Random.DefaultPrng.init(0x5a170001);
    const rng = prng.random();

    var src: [256]f32 = undefined;
    var act_f: [256]f32 = undefined;
    for (&src, &act_f) |*s, *a| {
        s.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;
        a.* = (rng.float(f32) * 2.0 - 1.0) * 1.2;
    }

    var q8k: [1]quant.Q8K = undefined;
    var q8b: [8]quant.Q8B = undefined;
    quant.quantizeQ8K(&act_f, &q8k);
    quant.quantizeQ8B(&act_f, &q8b);

    var deq: [256]f32 = undefined;
    var qbuf: [256 * 4]u8 = undefined;

    const cases = [_]struct { t: GgmlType, tol_rel: f64 }{
        .{ .t = .q8_0, .tol_rel = 0.02 },
        .{ .t = .q6_k, .tol_rel = 0.03 },
        .{ .t = .q4_k, .tol_rel = 0.09 },
        .{ .t = .q4_0, .tol_rel = 0.12 },
        .{ .t = .q3_k, .tol_rel = 0.22 },
        .{ .t = .q2_k, .tol_rel = 0.40 },
    };

    for (cases) |c| {
        const rb = c.t.rowBytes(256).?;
        quantizeRow(c.t, &src, null, qbuf[0..rb], true);
        quant.dequantRow(c.t, qbuf[0..rb].ptr, &deq);

        var err2: f64 = 0;
        var ref2: f64 = 0;
        var ref_dot: f64 = 0;
        for (src, deq, act_f) |s, d, a| {
            const df = @as(f64, s) - @as(f64, d);
            err2 += df * df;
            ref2 += @as(f64, s) * @as(f64, s);
            ref_dot += @as(f64, d) * @as(f64, a);
        }
        const rel = @sqrt(err2 / ref2);
        try std.testing.expect(rel < c.tol_rel);

        // Verify dot-product compatibility with inference kernels.
        switch (c.t) {
            inline .q8_0, .q4_0, .q2_k, .q3_k, .q4_k, .q6_k => |ct| {
                const act_ptr: [*]const u8 = switch (quant.actKind(ct)) {
                    .q8k => @ptrCast(&q8k),
                    .q8b => @ptrCast(&q8b),
                    .f32 => unreachable,
                };
                const dot = quant.dot(ct, qbuf[0..rb].ptr, act_ptr, 256);
                try std.testing.expect(@abs(@as(f64, dot) - ref_dot) < 1.5);
            },
            else => unreachable,
        }
    }
}

test "PMM + imatrix strictly beats naive amax quantization on heavy-tailed weights" {
    var prng = std.Random.DefaultPrng.init(0x9e3779b9);
    const rng = prng.random();

    var src: [256]f32 = undefined;
    var imp: [256]f32 = undefined;
    for (0..256) |i| {
        // Skewed Gaussian bulk with high-importance inner weights and a single large outlier
        const g = (rng.float(f32) + rng.float(f32) - 1.0) * 0.45 + 0.12;
        src[i] = g;
        imp[i] = if (i % 16 == 0) 0.1 else 3.5;
    }
    src[0] = 6.8; // outlier in low-importance index 0
    src[128] = -5.9;

    const types = [_]GgmlType{ .q2_k, .q3_k, .q4_k, .q4_0 };
    var buf_naive: [256]u8 = undefined;
    var buf_pmm: [256]u8 = undefined;
    var deq_naive: [256]f32 = undefined;
    var deq_pmm: [256]f32 = undefined;

    for (types) |t| {
        const rb = t.rowBytes(256).?;
        quantizeRow(t, &src, null, buf_naive[0..rb], false);
        quantizeRow(t, &src, &imp, buf_pmm[0..rb], true);
        quant.dequantRow(t, buf_naive[0..rb].ptr, &deq_naive);
        quant.dequantRow(t, buf_pmm[0..rb].ptr, &deq_pmm);

        var err_naive: f64 = 0;
        var err_pmm: f64 = 0;
        for (src, imp, deq_naive, deq_pmm) |x, w, dn, dp| {
            err_naive += @as(f64, w) * (@as(f64, x) - @as(f64, dn)) * (@as(f64, x) - @as(f64, dn));
            err_pmm += @as(f64, w) * (@as(f64, x) - @as(f64, dp)) * (@as(f64, x) - @as(f64, dp));
        }
        try std.testing.expect(err_pmm < err_naive);
    }
}

test "offline QuaRot FWHT + norm folding preserves transformer residual output" {
    const dim: usize = 64;
    const ffn: usize = 128;
    const block = fwhtBlockSize(dim);
    try std.testing.expectEqual(@as(usize, 64), block);

    var prng = std.Random.DefaultPrng.init(0x42424242);
    const rng = prng.random();

    var x0: [dim]f32 = undefined;
    var gamma: [dim]f32 = undefined;
    var w_in: [ffn * dim]f32 = undefined;
    var w_down: [dim * ffn]f32 = undefined;
    for (&x0, &gamma) |*x, *g| {
        x.* = rng.float(f32) * 2.0 - 1.0;
        g.* = 0.5 + rng.float(f32);
    }
    for (&w_in) |*w| w.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    for (&w_down) |*w| w.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;

    const runLayer = struct {
        fn call(x: [dim]f32, g: [dim]f32, wi: []const f32, wd: []const f32) [dim]f32 {
            var ss: f32 = 0;
            for (x) |v| ss += v * v;
            const scale = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(dim)) + 1e-5);
            var xn: [dim]f32 = undefined;
            for (0..dim) |j| xn[j] = x[j] * scale * g[j];

            var h: [ffn]f32 = undefined;
            for (0..ffn) |r| {
                var acc: f32 = 0;
                for (0..dim) |c| acc += wi[r * dim + c] * xn[c];
                h[r] = acc * (1.0 / (1.0 + @exp(-acc))); // SiLU gate
            }
            var out = x;
            for (0..dim) |r| {
                var acc: f32 = 0;
                for (0..ffn) |c| acc += wd[r * ffn + c] * h[c];
                out[r] += acc;
            }
            return out;
        }
    }.call;

    const y_orig = runLayer(x0, gamma, &w_in, &w_down);

    // Offline transform: x0' = H*x0, w_in' = fold(gamma) * H^T, gamma' = 1, w_down' = H * w_down
    var x0_rot = x0;
    kv_quant.fwhtSimd(&x0_rot);
    const gamma_ones: [dim]f32 = @splat(1.0);
    var w_in_rot = w_in;
    foldNormIntoRows(&w_in_rot, ffn, dim, &gamma, false);
    applyFwhtRows(&w_in_rot, ffn, dim, block);
    var w_down_rot = w_down;
    applyFwhtCols(&w_down_rot, dim, ffn, block);

    const y_rot = runLayer(x0_rot, gamma_ones, &w_in_rot, &w_down_rot);
    // Rotate reference output forward by H and compare
    var y_orig_rot = y_orig;
    kv_quant.fwhtSimd(&y_orig_rot);

    for (y_orig_rot, y_rot) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-4);
    }
}
