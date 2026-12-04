//! Pure scalar f32/f64 reference backend (`ScalarRef`) for differential verification.
//!
//! Zero SIMD, zero x8 repacking, zero thread pool: reads raw GGUF weight blocks
//! directly via `quant.dequantRow` and serves as the numerical oracle for CPU SIMD
//! and future GPU backends.

const std = @import("std");
const gguf = @import("../../core/gguf.zig");
const quant = @import("../cpu/quant.zig");
const GgmlType = gguf.GgmlType;

pub fn rmsnorm(out: []f32, x: []const f32, w: ?[]const f32, eps: f32) void {
    std.debug.assert(out.len == x.len);
    if (w) |wt| std.debug.assert(wt.len == x.len);
    if (x.len == 0) return;

    var sum_sq: f64 = 0.0;
    for (x) |v| {
        const vf: f64 = @floatCast(v);
        sum_sq += vf * vf;
    }
    const mean_sq = sum_sq / @as(f64, @floatFromInt(x.len));
    const scale = 1.0 / @sqrt(mean_sq + @as(f64, @floatCast(eps)));
    for (x, 0..) |v, i| {
        const w_val: f64 = if (w) |wt| @floatCast(wt[i]) else 1.0;
        out[i] = @floatCast(@as(f64, @floatCast(v)) * scale * w_val);
    }
}

pub fn siluMul(out: []f32, gate: []const f32, up: []const f32) void {
    std.debug.assert(out.len == gate.len and out.len == up.len);
    for (out, gate, up) |*o, g, u| {
        if (g < -88.0) {
            o.* = 0.0;
        } else {
            const gf: f64 = @floatCast(g);
            const uf: f64 = @floatCast(u);
            o.* = @floatCast((gf / (1.0 + @exp(-gf))) * uf);
        }
    }
}

pub fn geluMul(out: []f32, gate: []const f32, up: []const f32) void {
    std.debug.assert(out.len == gate.len and out.len == up.len);
    const k0: f64 = 2.0 * @sqrt(2.0 / std.math.pi);
    const k1: f64 = 0.044715;
    for (out, gate, up) |*o, g, u| {
        const xf: f64 = @floatCast(g);
        const uf: f64 = @floatCast(u);
        const y: f64 = if (xf <= -10.0)
            0.0
        else if (xf >= 10.0)
            xf
        else
            xf / (1.0 + @exp(-k0 * xf * (1.0 + k1 * xf * xf)));
        o.* = @floatCast(y * uf);
    }
}

pub fn applyRope(v: []f32, inv_freq: []const f32, pos: usize, head_dim: usize, n_rot: usize, neox: bool) void {
    std.debug.assert(n_rot % 2 == 0);
    const half = n_rot / 2;
    std.debug.assert(head_dim > 0 and v.len % head_dim == 0 and half * 2 <= head_dim and inv_freq.len <= half);
    const p: f64 = @floatFromInt(pos);

    var h: usize = 0;
    while (h < v.len) : (h += head_dim) {
        const x = v[h..][0..head_dim];
        for (0..half) |i| {
            const c: f64 = if (i < inv_freq.len) @cos(p * @as(f64, @floatCast(inv_freq[i]))) else 1.0;
            const s: f64 = if (i < inv_freq.len) @sin(p * @as(f64, @floatCast(inv_freq[i]))) else 0.0;
            if (neox) {
                const a: f64 = @floatCast(x[i]);
                const b: f64 = @floatCast(x[half + i]);
                x[i] = @floatCast(a * c - b * s);
                x[half + i] = @floatCast(a * s + b * c);
            } else {
                const a: f64 = @floatCast(x[2 * i]);
                const b: f64 = @floatCast(x[2 * i + 1]);
                x[2 * i] = @floatCast(a * c - b * s);
                x[2 * i + 1] = @floatCast(a * s + b * c);
            }
        }
    }
}

pub fn matvecRaw(
    typ: GgmlType,
    weight_data: [*]const u8,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: []const f32,
    out: []f32,
    accumulate: bool,
) void {
    const l = typ.layout().?;
    std.debug.assert(l.block <= 256 and cols % l.block == 0);
    std.debug.assert(x.len >= cols and out.len >= rows);

    const n_blocks = cols / l.block;
    var blk_f: [256]f32 = undefined;

    for (0..rows) |r| {
        const row_ptr = weight_data + r * row_bytes;
        var sum: f64 = 0.0;
        for (0..n_blocks) |b| {
            quant.dequantRow(typ, row_ptr + b * l.bytes, blk_f[0..l.block]);
            const x_blk = x[b * l.block ..][0..l.block];
            for (0..l.block) |k| {
                sum += @as(f64, @floatCast(blk_f[k])) * @as(f64, @floatCast(x_blk[k]));
            }
        }
        const y: f32 = @floatCast(sum);
        out[r] = if (accumulate) out[r] + y else y;
    }
}

pub fn matmulRaw(
    typ: GgmlType,
    weight_data: [*]const u8,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    x: []const f32,
    nt: usize,
    out: []f32,
    out_stride: usize,
    accumulate: bool,
) void {
    std.debug.assert(out_stride >= rows);
    for (0..nt) |t| {
        matvecRaw(
            typ,
            weight_data,
            rows,
            cols,
            row_bytes,
            x[t * cols ..][0..cols],
            out[t * out_stride ..][0..rows],
            accumulate,
        );
    }
}

pub fn attentionCausal(
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    out: []f32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    q_pos: usize,
    window: usize,
    attn_scale: f32,
) void {
    std.debug.assert(n_heads % n_kv_heads == 0);
    std.debug.assert(q.len >= n_heads * head_dim and out.len >= n_heads * head_dim);
    const g = n_heads / n_kv_heads;
    const kv_stride = n_kv_heads * head_dim;
    const k_end = @min(seq_len, q_pos + 1);
    const k_start = if (window > 0 and k_end > window) k_end - window else 0;
    const scale: f64 = @floatCast(attn_scale);

    for (0..n_heads) |h| {
        const kh = h / g;
        const qh = q[h * head_dim ..][0..head_dim];
        const oh = out[h * head_dim ..][0..head_dim];

        if (k_start >= k_end) {
            @memset(oh, 0.0);
            continue;
        }

        var max_score: f64 = -std.math.inf(f64);
        for (k_start..k_end) |p| {
            const kp = k_cache[p * kv_stride + kh * head_dim ..][0..head_dim];
            var dot_v: f64 = 0.0;
            for (0..head_dim) |d| {
                dot_v += @as(f64, @floatCast(qh[d])) * @as(f64, @floatCast(kp[d]));
            }
            const sc = dot_v * scale;
            if (sc > max_score) max_score = sc;
        }

        var sum_exp: f64 = 0.0;
        var acc: [256]f64 = @splat(0.0);
        std.debug.assert(head_dim <= acc.len);

        for (k_start..k_end) |p| {
            const kp = k_cache[p * kv_stride + kh * head_dim ..][0..head_dim];
            const vp = v_cache[p * kv_stride + kh * head_dim ..][0..head_dim];
            var dot_v: f64 = 0.0;
            for (0..head_dim) |d| {
                dot_v += @as(f64, @floatCast(qh[d])) * @as(f64, @floatCast(kp[d]));
            }
            const w = @exp(dot_v * scale - max_score);
            sum_exp += w;
            for (0..head_dim) |d| {
                acc[d] += w * @as(f64, @floatCast(vp[d]));
            }
        }

        const inv_sum = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
        for (0..head_dim) |d| {
            oh[d] = @floatCast(acc[d] * inv_sum);
        }
    }
}

/// Pure scalar f64 oracle for DeepSeek Multi-Head Latent Attention (MLA).
/// Decompresses cached latent `c_kv_cache[p]` via per-head `w_uk` / `w_uv` and
/// combines with shared rotary `k_rope_cache[p]`.
pub fn mlaAttentionCausal(
    q_nope: []const f32,
    q_rope: []const f32,
    c_kv_cache: []const f32,
    k_rope_cache: []const f32,
    w_uk: []const f32,
    w_uv: []const f32,
    out: []f32,
    n_heads: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    seq_len: usize,
    q_pos: usize,
    attn_scale: f32,
) void {
    std.debug.assert(q_nope.len >= n_heads * qk_nope_head_dim);
    std.debug.assert(q_rope.len >= n_heads * qk_rope_head_dim);
    std.debug.assert(out.len >= n_heads * v_head_dim);
    std.debug.assert(v_head_dim <= 512);

    const k_end = @min(seq_len, q_pos + 1);
    const scale: f64 = @floatCast(attn_scale);
    const wuk_head_stride = qk_nope_head_dim * kv_lora_rank;
    const wuv_head_stride = v_head_dim * kv_lora_rank;

    for (0..n_heads) |h| {
        const qn_h = q_nope[h * qk_nope_head_dim ..][0..qk_nope_head_dim];
        const qr_h = q_rope[h * qk_rope_head_dim ..][0..qk_rope_head_dim];
        const wuk_h = w_uk[h * wuk_head_stride ..][0..wuk_head_stride];
        const wuv_h = w_uv[h * wuv_head_stride ..][0..wuv_head_stride];
        const oh = out[h * v_head_dim ..][0..v_head_dim];

        if (k_end == 0) {
            @memset(oh, 0.0);
            continue;
        }

        var max_score: f64 = -std.math.inf(f64);
        for (0..k_end) |p| {
            const c_kv = c_kv_cache[p * kv_lora_rank ..][0..kv_lora_rank];
            const k_r = k_rope_cache[p * qk_rope_head_dim ..][0..qk_rope_head_dim];
            var dot_v: f64 = 0.0;
            for (0..qk_nope_head_dim) |d| {
                var kn_d: f64 = 0.0;
                const row = wuk_h[d * kv_lora_rank ..][0..kv_lora_rank];
                for (0..kv_lora_rank) |r| {
                    kn_d += @as(f64, @floatCast(row[r])) * @as(f64, @floatCast(c_kv[r]));
                }
                dot_v += @as(f64, @floatCast(qn_h[d])) * kn_d;
            }
            for (0..qk_rope_head_dim) |d| {
                dot_v += @as(f64, @floatCast(qr_h[d])) * @as(f64, @floatCast(k_r[d]));
            }
            const sc = dot_v * scale;
            if (sc > max_score) max_score = sc;
        }

        var sum_exp: f64 = 0.0;
        var acc: [512]f64 = @splat(0.0);
        for (0..k_end) |p| {
            const c_kv = c_kv_cache[p * kv_lora_rank ..][0..kv_lora_rank];
            const k_r = k_rope_cache[p * qk_rope_head_dim ..][0..qk_rope_head_dim];
            var dot_v: f64 = 0.0;
            for (0..qk_nope_head_dim) |d| {
                var kn_d: f64 = 0.0;
                const row = wuk_h[d * kv_lora_rank ..][0..kv_lora_rank];
                for (0..kv_lora_rank) |r| {
                    kn_d += @as(f64, @floatCast(row[r])) * @as(f64, @floatCast(c_kv[r]));
                }
                dot_v += @as(f64, @floatCast(qn_h[d])) * kn_d;
            }
            for (0..qk_rope_head_dim) |d| {
                dot_v += @as(f64, @floatCast(qr_h[d])) * @as(f64, @floatCast(k_r[d]));
            }
            const w = @exp(dot_v * scale - max_score);
            sum_exp += w;
            for (0..v_head_dim) |d| {
                var v_d: f64 = 0.0;
                const row = wuv_h[d * kv_lora_rank ..][0..kv_lora_rank];
                for (0..kv_lora_rank) |r| {
                    v_d += @as(f64, @floatCast(row[r])) * @as(f64, @floatCast(c_kv[r]));
                }
                acc[d] += w * v_d;
            }
        }

        const inv_sum = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;
        for (0..v_head_dim) |d| {
            oh[d] = @floatCast(acc[d] * inv_sum);
        }
    }
}

inline fn isRepackedTensor(t: anytype) bool {
    const T = @TypeOf(t);
    return @hasField(T, "x8") and t.x8;
}

pub const forwardDenseStep = forwardDense;
pub const forwardModelDesc = forwardDense;

pub fn forwardDense(
    gpa: std.mem.Allocator,
    m: anytype,
    tokens: []const u32,
    logits_out: []f32,
) !void {
    const c = &m.cfg;
    const nt = tokens.len;
    if (nt == 0) return;
    if (logits_out.len < c.vocab) return error.InvalidConfig;
    if (isRepackedTensor(m.embd) or isRepackedTensor(m.output)) return error.UnsupportedByScalarRef;
    if (m.tok_embd_per_layer != null or m.per_layer_model_proj != null) return error.UnsupportedByScalarRef;

    for (m.layers) |*L| {
        if (L.inp_gate != null or L.proj != null or L.layer_output_scale != null) return error.UnsupportedByScalarRef;
        switch (L.mixer) {
            .attention => |*A| {
                if (isRepackedTensor(A.wq) or isRepackedTensor(A.wo) or A.gate != null) return error.UnsupportedByScalarRef;
                if (A.wk) |wk| if (isRepackedTensor(wk)) return error.UnsupportedByScalarRef;
                if (A.wv) |wv| if (isRepackedTensor(wv)) return error.UnsupportedByScalarRef;
            },
            .shortconv, .mla => return error.UnsupportedByScalarRef,
        }
        switch (L.ffn) {
            .dense => |*d| {
                if (isRepackedTensor(d.w_gate) or isRepackedTensor(d.w_up) or isRepackedTensor(d.w_down)) return error.UnsupportedByScalarRef;
            },
            .moe => return error.UnsupportedByScalarRef,
        }
    }

    const max_hd = @max(c.head_dim, c.key_length_swa);
    const max_q_dim = c.n_heads * max_hd;
    const max_kv_dim = c.n_kv_heads * max_hd;
    const max_ffn_dim = blk: {
        var mx = c.ffn_dim;
        for (m.layers) |*L| {
            switch (L.ffn) {
                .dense => |*d| mx = @max(mx, d.w_gate.rows),
                .moe => {},
            }
        }
        break :blk mx;
    };

    const x = try gpa.alloc(f32, nt * c.dim);
    defer gpa.free(x);
    const xn = try gpa.alloc(f32, nt * c.dim);
    defer gpa.free(xn);
    const tmp = try gpa.alloc(f32, nt * c.dim);
    defer gpa.free(tmp);
    const q = try gpa.alloc(f32, nt * max_q_dim);
    defer gpa.free(q);
    const att = try gpa.alloc(f32, nt * max_q_dim);
    defer gpa.free(att);
    const gate = try gpa.alloc(f32, nt * max_ffn_dim);
    defer gpa.free(gate);
    const up = try gpa.alloc(f32, nt * max_ffn_dim);
    defer gpa.free(up);

    // Per-slot KV cache [n_slots][nt][max_kv_dim]
    var n_slots: usize = 0;
    for (m.layers) |*L| {
        switch (L.mixer) {
            .attention => |*A| {
                if (A.kv_slot + 1 > n_slots) n_slots = A.kv_slot + 1;
            },
            .shortconv, .mla => {},
        }
    }
    const k_caches = try gpa.alloc(f32, n_slots * nt * max_kv_dim);
    defer gpa.free(k_caches);
    const v_caches = try gpa.alloc(f32, n_slots * nt * max_kv_dim);
    defer gpa.free(v_caches);
    @memset(k_caches, 0);
    @memset(v_caches, 0);

    for (tokens, 0..) |tok, t| {
        if (tok >= c.vocab) return error.InvalidToken;
        const xt = x[t * c.dim ..][0..c.dim];
        quant.dequantRow(m.embd.typ, m.embd.row(tok), xt);
        if (c.embd_scale != 1.0) {
            for (xt) |*v| v.* *= c.embd_scale;
        }
    }

    for (m.layers) |*L| {
        for (0..nt) |t| {
            rmsnorm(xn[t * c.dim ..][0..c.dim], x[t * c.dim ..][0..c.dim], L.attn_norm, c.eps);
        }

        switch (L.mixer) {
            .attention => |*A| {
                const hd = A.head_dim;
                const q_dim = A.q_dim;
                const kv_dim = A.kv_dim;
                const k_slot = k_caches[A.kv_slot * nt * max_kv_dim ..][0 .. nt * kv_dim];
                const v_slot = v_caches[A.kv_slot * nt * max_kv_dim ..][0 .. nt * kv_dim];
                const freqs = if (A.swa and m.inv_freq_swa.len > 0) m.inv_freq_swa else m.inv_freq;

                matmulRaw(A.wq.typ, A.wq.data, A.wq.rows, A.wq.cols, A.wq.row_bytes, xn, nt, q, q_dim, false);
                if (A.has_kv) {
                    const wk = A.wk.?;
                    const wv = A.wv.?;
                    matmulRaw(wk.typ, wk.data, wk.rows, wk.cols, wk.row_bytes, xn, nt, k_slot, kv_dim, false);
                    matmulRaw(wv.typ, wv.data, wv.rows, wv.cols, wv.row_bytes, xn, nt, v_slot, kv_dim, false);
                }

                for (0..nt) |t| {
                    const qt = q[t * q_dim ..][0..q_dim];
                    if (A.bq) |bq| {
                        for (qt, bq) |*a, b| a.* += b;
                    }
                    if (A.q_norm) |qn| {
                        var h: usize = 0;
                        while (h < q_dim) : (h += hd) rmsnorm(qt[h..][0..hd], qt[h..][0..hd], qn, c.eps);
                    }
                    if (freqs.len > 0) applyRope(qt, freqs, t, hd, A.n_rot, c.rope_neox);

                    if (A.has_kv) {
                        const kt = k_slot[t * kv_dim ..][0..kv_dim];
                        const vt = v_slot[t * kv_dim ..][0..kv_dim];
                        if (A.bk) |bk| {
                            for (kt, bk) |*a, b| a.* += b;
                        }
                        if (A.bv) |bv| {
                            for (vt, bv) |*a, b| a.* += b;
                        }
                        var kh: usize = 0;
                        while (kh < kv_dim) : (kh += hd) {
                            if (A.k_norm) |kn| rmsnorm(kt[kh..][0..hd], kt[kh..][0..hd], kn, c.eps);
                            if (A.v_norm) rmsnorm(vt[kh..][0..hd], vt[kh..][0..hd], null, c.eps);
                        }
                        if (freqs.len > 0) applyRope(kt, freqs, t, hd, A.n_rot, c.rope_neox);
                    }
                }

                const window = if (A.swa and c.swa_window > 0) c.swa_window else 0;
                for (0..nt) |t| {
                    attentionCausal(
                        q[t * q_dim ..][0..q_dim],
                        k_slot,
                        v_slot,
                        att[t * q_dim ..][0..q_dim],
                        c.n_heads,
                        A.n_kv_heads,
                        hd,
                        nt,
                        t,
                        window,
                        A.attn_scale,
                    );
                }

                const mix_direct = L.post_mix_norm == null;
                const mix_dst = if (mix_direct) x else tmp;
                matmulRaw(A.wo.typ, A.wo.data, A.wo.rows, A.wo.cols, A.wo.row_bytes, att, nt, mix_dst, c.dim, mix_direct);
                if (L.post_mix_norm) |w| {
                    for (0..nt) |t| {
                        const yt = tmp[t * c.dim ..][0..c.dim];
                        rmsnorm(yt, yt, w, c.eps);
                        for (x[t * c.dim ..][0..c.dim], yt) |*a, b| a.* += b;
                    }
                }
            },
            .shortconv, .mla => unreachable,
        }

        switch (L.ffn) {
            .dense => |*d| {
                const l_ffn = d.w_gate.rows;
                for (0..nt) |t| {
                    rmsnorm(xn[t * c.dim ..][0..c.dim], x[t * c.dim ..][0..c.dim], L.ffn_norm, c.eps);
                }
                matmulRaw(d.w_gate.typ, d.w_gate.data, d.w_gate.rows, d.w_gate.cols, d.w_gate.row_bytes, xn, nt, gate, l_ffn, false);
                matmulRaw(d.w_up.typ, d.w_up.data, d.w_up.rows, d.w_up.cols, d.w_up.row_bytes, xn, nt, up, l_ffn, false);
                for (0..nt) |t| {
                    const gs = gate[t * l_ffn ..][0..l_ffn];
                    const us = up[t * l_ffn ..][0..l_ffn];
                    if (c.gelu) geluMul(gs, gs, us) else siluMul(gs, gs, us);
                }
                const ffn_direct = L.post_ffn_norm == null;
                const ffn_dst = if (ffn_direct) x else tmp;
                matmulRaw(d.w_down.typ, d.w_down.data, d.w_down.rows, d.w_down.cols, d.w_down.row_bytes, gate, nt, ffn_dst, c.dim, ffn_direct);
                if (L.post_ffn_norm) |w| {
                    for (0..nt) |t| {
                        const yt = tmp[t * c.dim ..][0..c.dim];
                        rmsnorm(yt, yt, w, c.eps);
                        for (x[t * c.dim ..][0..c.dim], yt) |*a, b| a.* += b;
                    }
                }
            },
            .moe => unreachable,
        }
    }

    const last_x = x[(nt - 1) * c.dim ..][0..c.dim];
    const last_xn = xn[0..c.dim];
    rmsnorm(last_xn, last_x, m.out_norm, c.eps);
    matvecRaw(m.output.typ, m.output.data, m.output.rows, m.output.cols, m.output.row_bytes, last_xn, logits_out[0..c.vocab], false);
    if (c.final_logit_softcapping > 0.0) {
        const cap: f64 = @floatCast(c.final_logit_softcapping);
        for (logits_out[0..c.vocab]) |*v| {
            const vf: f64 = @floatCast(v.*);
            v.* = @floatCast(cap * std.math.tanh(vf / cap));
        }
    }
}

// ---------------------------------------------------------------------------
// Differential tests against CPU SIMD modules

const repack = @import("../cpu/repack.zig");
const matmul_mod = @import("../cpu/matmul.zig");
const ffn_mod = @import("../cpu/ffn.zig");
const rope_mod = @import("../cpu/rope.zig");
const pool_mod = @import("../cpu/pool.zig");
const Pool = pool_mod.Pool;

fn dequantActRow(kind: quant.ActKind, act: *const matmul_mod.Act, t: usize, dst: []f32) void {
    switch (kind) {
        .f32 => @memcpy(dst, act.f[t * act.n ..][0..dst.len]),
        .q8k => {
            const bs = act.q8k[t * (act.n / 256) ..];
            for (dst, 0..) |*d, i| d.* = bs[i / 256].d * @as(f32, @floatFromInt(bs[i / 256].qs[i % 256]));
        },
        .q8b => {
            const bs = act.q8b[t * (act.n / 32) ..];
            for (dst, 0..) |*d, i| d.* = bs[i / 32].d * @as(f32, @floatFromInt(bs[i / 32].qs[i % 32]));
        },
    }
}

fn checkMatmulDifferential(comptime typ: GgmlType, gpa: std.mem.Allocator, pool: *Pool) !void {
    const rows: usize = 16;
    const cols: usize = 512;
    const nt: usize = 3;
    const l = typ.layout().?;
    const nb = cols / l.block;
    const row_bytes = nb * l.bytes;

    var prng = std.Random.DefaultPrng.init(@as(u64, @backingInt(typ)) * 7919 + 17);
    const r = prng.random();

    const raw_buf = try gpa.alignedAlloc(u8, .@"64", rows * row_bytes);
    defer gpa.free(raw_buf);
    r.bytes(raw_buf);

    const sane = struct {
        fn put(dst: []u8, v: f32) void {
            std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
        }
    }.put;

    for (0..rows) |row| {
        const rb = raw_buf[row * row_bytes ..][0..row_bytes];
        for (0..nb) |b| {
            const blk = rb[b * l.bytes ..][0..l.bytes];
            switch (typ) {
                .q4_0, .q5_0, .q8_0 => sane(blk[0..2], 0.01 + r.float(f32) * 0.05),
                .q4_1, .q5_1 => {
                    sane(blk[0..2], 0.01 + r.float(f32) * 0.05);
                    sane(blk[2..4], 0.01 + r.float(f32) * 0.05);
                },
                .q2_k => {
                    sane(blk[80..82], 0.01 + r.float(f32) * 0.05);
                    sane(blk[82..84], 0.01 + r.float(f32) * 0.05);
                },
                .q3_k => sane(blk[108..110], 0.01 + r.float(f32) * 0.05),
                .q4_k, .q5_k => {
                    sane(blk[0..2], 0.01 + r.float(f32) * 0.05);
                    sane(blk[2..4], 0.01 + r.float(f32) * 0.05);
                },
                .q6_k => sane(blk[208..210], 0.01 + r.float(f32) * 0.05),
                .f16 => for (0..l.block) |k| sane(blk[k * 2 ..][0..2], r.floatNorm(f32)),
                .f32 => std.mem.writeInt(u32, blk[0..4], @bitCast(r.floatNorm(f32)), .little),
                .bf16 => std.mem.writeInt(u16, blk[0..2], @truncate(@as(u32, @bitCast(r.floatNorm(f32))) >> 16), .little),
                else => unreachable,
            }
        }
    }

    var act = try matmul_mod.Act.init(gpa, cols, nt);
    defer act.deinit(gpa);
    act.reset(nt);
    for (0..nt * cols) |i| act.f[i] = r.floatNorm(f32);

    const out_simd = try gpa.alloc(f32, nt * rows);
    defer gpa.free(out_simd);
    const out_ref_f32 = try gpa.alloc(f32, nt * rows);
    defer gpa.free(out_ref_f32);
    const out_ref_qact = try gpa.alloc(f32, nt * rows);
    defer gpa.free(out_ref_qact);

    // Reference against unquantized f32 input
    matmulRaw(typ, raw_buf.ptr, rows, cols, row_bytes, act.f[0 .. nt * cols], nt, out_ref_f32, rows, false);

    // 1. Raw layout (x8 = false)
    const w_raw: matmul_mod.Tensor = .{
        .typ = typ,
        .data = raw_buf.ptr,
        .rows = rows,
        .cols = cols,
        .row_bytes = row_bytes,
        .x8 = false,
    };
    matmul_mod.matmul(pool, &.{.{ .w = &w_raw, .out = out_simd.ptr, .stride = rows }}, &act);

    // Reference against the exact quantized activation buffer used by CPU SIMD
    const qact_f = try gpa.alloc(f32, nt * cols);
    defer gpa.free(qact_f);
    const kind = quant.actKind(typ);
    for (0..nt) |t| dequantActRow(kind, &act, t, qact_f[t * cols ..][0..cols]);
    matmulRaw(typ, raw_buf.ptr, rows, cols, row_bytes, qact_f, nt, out_ref_qact, rows, false);

    // Compute per-(t, row) weight*x magnitude
    var wf: [cols]f32 = undefined;
    for (0..rows) |row| {
        quant.dequantRow(typ, raw_buf.ptr + row * row_bytes, &wf);
        for (0..nt) |t| {
            var mag: f64 = 0.0;
            const xt = act.f[t * cols ..][0..cols];
            for (wf, xt) |wv, xv| mag += @abs(@as(f64, wv) * @as(f64, xv));

            const got = out_simd[t * rows + row];
            const ref_q = out_ref_qact[t * rows + row];
            const ref_f = out_ref_f32[t * rows + row];
            try std.testing.expect(@abs(@as(f64, got) - @as(f64, ref_q)) <= 1e-4 * mag + 1e-4);
            const f32_tol = if (kind == .f32) 1e-4 * mag + 1e-4 else 3e-2 * mag + 1e-2;
            try std.testing.expect(@abs(@as(f64, got) - @as(f64, ref_f)) <= f32_tol);
        }
    }

    // 2. Repacked x8 layout (when supported)
    if (repack.supported(typ)) {
        const gbytes = repack.groupBytes(typ, cols);
        const x8_buf = try gpa.alignedAlloc(u8, .@"64", (rows / 8) * gbytes);
        defer gpa.free(x8_buf);
        var g: usize = 0;
        while (g < rows / 8) : (g += 1) {
            var rptrs: [8][*]const u8 = undefined;
            for (0..8) |k| rptrs[k] = raw_buf.ptr + (g * 8 + k) * row_bytes;
            repack.repackGroup(typ, rptrs, nb, x8_buf.ptr + g * gbytes);
        }
        const w_x8: matmul_mod.Tensor = .{
            .typ = typ,
            .data = x8_buf.ptr,
            .rows = rows,
            .cols = cols,
            .row_bytes = gbytes,
            .x8 = true,
        };
        matmul_mod.matmul(pool, &.{.{ .w = &w_x8, .out = out_simd.ptr, .stride = rows }}, &act);

        for (0..rows) |row| {
            quant.dequantRow(typ, raw_buf.ptr + row * row_bytes, &wf);
            for (0..nt) |t| {
                var mag: f64 = 0.0;
                const xt = act.f[t * cols ..][0..cols];
                for (wf, xt) |wv, xv| mag += @abs(@as(f64, wv) * @as(f64, xv));

                const got = out_simd[t * rows + row];
                const ref_q = out_ref_qact[t * rows + row];
                try std.testing.expect(@abs(@as(f64, got) - @as(f64, ref_q)) <= 1e-4 * mag + 1e-4);
            }
        }
    }
}

test "ScalarRef matmul matches CPU SIMD raw and x8 across all 13 GgmlTypes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    inline for (.{
        GgmlType.f32,
        GgmlType.f16,
        GgmlType.bf16,
        GgmlType.q4_0,
        GgmlType.q4_1,
        GgmlType.q5_0,
        GgmlType.q5_1,
        GgmlType.q8_0,
        GgmlType.q2_k,
        GgmlType.q3_k,
        GgmlType.q4_k,
        GgmlType.q5_k,
        GgmlType.q6_k,
    }) |typ| {
        try checkMatmulDifferential(typ, gpa, pool);
    }
}

test "ScalarRef rmsnorm matches matmul.rmsnorm and fusedNorm" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const pool = try Pool.create(gpa, io, 2, false);
    defer pool.destroy(gpa);

    const dim: usize = 512;
    const nt: usize = 2;
    var prng = std.Random.DefaultPrng.init(101);
    const r = prng.random();

    var x: [nt * dim]f32 = undefined;
    var w: [dim]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32) * 2.0;
    for (&w) |*v| v.* = 0.5 + r.float(f32);

    var out_ref: [dim]f32 = undefined;
    var out_simd: [dim]f32 = undefined;
    rmsnorm(&out_ref, x[0..dim], &w, 1e-5);
    matmul_mod.rmsnorm(&out_simd, x[0..dim], &w, 1e-5);
    for (out_ref, out_simd) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    rmsnorm(&out_ref, x[0..dim], null, 1e-5);
    matmul_mod.rmsnorm(&out_simd, x[0..dim], null, 1e-5);
    for (out_ref, out_simd) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    var act = try matmul_mod.Act.init(gpa, dim, nt);
    defer act.deinit(gpa);
    for ([_]quant.ActKind{ .f32, .q8k, .q8b }) |kind| {
        matmul_mod.fusedNorm(pool, &act, nt, &x, dim, 1e-5, &w, kind);
        for (0..nt) |t| {
            rmsnorm(&out_ref, x[t * dim ..][0..dim], &w, 1e-5);
            for (out_ref, act.f[t * dim ..][0..dim]) |a, b| {
                try std.testing.expectApproxEqAbs(a, b, 1e-5);
            }
        }
        switch (kind) {
            .f32 => {},
            .q8k => try std.testing.expect(act.have_q8k),
            .q8b => try std.testing.expect(act.have_q8b),
        }
    }
}

test "ScalarRef applyRope matches rope.zig for standard and NeoX styles" {
    const hd: usize = 64;
    const n_rot: usize = 64;
    const n_heads: usize = 3;
    const pos: usize = 17;

    var inv_freq: [n_rot / 2]f32 = undefined;
    rope_mod.ropeFreqs(10000.0, 1.0, null, &inv_freq);

    var cs: [n_rot]f32 = undefined;
    rope_mod.precomputeRopeTable(&cs, &inv_freq, pos, 1, n_rot);

    var prng = std.Random.DefaultPrng.init(202);
    const r = prng.random();
    var orig: [n_heads * hd]f32 = undefined;
    for (&orig) |*v| v.* = r.floatNorm(f32);

    for ([_]bool{ false, true }) |neox| {
        var v_ref = orig;
        var v_simd = orig;
        applyRope(&v_ref, &inv_freq, pos, hd, n_rot, neox);
        rope_mod.applyRope(&v_simd, &cs, hd, n_rot, neox);
        for (v_ref, v_simd) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    }
}

test "ScalarRef siluMul and geluMul match ffn.zig" {
    const n: usize = 73;
    var prng = std.Random.DefaultPrng.init(303);
    const r = prng.random();
    var g: [n]f32 = undefined;
    var u: [n]f32 = undefined;
    for (&g, &u) |*gv, *uv| {
        gv.* = r.floatNorm(f32) * 5.0;
        uv.* = r.floatNorm(f32);
    }

    var out_ref: [n]f32 = undefined;
    var out_simd: [n]f32 = undefined;

    siluMul(&out_ref, &g, &u);
    ffn_mod.silu_mul(&out_simd, &g, &u);
    for (out_ref, out_simd) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);

    geluMul(&out_ref, &g, &u);
    ffn_mod.gelu_mul(&out_simd, &g, &u);
    for (out_ref, out_simd) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}

test "ScalarRef mlaAttentionCausal matches materialized attentionCausal" {
    const n_heads: usize = 3;
    const kv_lora_rank: usize = 8;
    const qk_nope_dim: usize = 6;
    const qk_rope_dim: usize = 4;
    const head_dim: usize = qk_nope_dim + qk_rope_dim;
    const v_dim: usize = head_dim;
    const seq_len: usize = 5;
    const q_pos: usize = 3;
    const attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    var prng = std.Random.DefaultPrng.init(404);
    const rand = prng.random();

    var q_nope: [n_heads * qk_nope_dim]f32 = undefined;
    var q_rope: [n_heads * qk_rope_dim]f32 = undefined;
    var c_kv_cache: [seq_len * kv_lora_rank]f32 = undefined;
    var k_rope_cache: [seq_len * qk_rope_dim]f32 = undefined;
    var w_uk: [n_heads * qk_nope_dim * kv_lora_rank]f32 = undefined;
    var w_uv: [n_heads * v_dim * kv_lora_rank]f32 = undefined;

    for (&q_nope) |*v| v.* = rand.floatNorm(f32) * 0.5;
    for (&q_rope) |*v| v.* = rand.floatNorm(f32) * 0.5;
    for (&c_kv_cache) |*v| v.* = rand.floatNorm(f32) * 0.5;
    for (&k_rope_cache) |*v| v.* = rand.floatNorm(f32) * 0.5;
    for (&w_uk) |*v| v.* = rand.floatNorm(f32) * 0.3;
    for (&w_uv) |*v| v.* = rand.floatNorm(f32) * 0.3;

    var out_mla: [n_heads * v_dim]f32 = undefined;
    mlaAttentionCausal(
        &q_nope,
        &q_rope,
        &c_kv_cache,
        &k_rope_cache,
        &w_uk,
        &w_uv,
        &out_mla,
        n_heads,
        kv_lora_rank,
        qk_nope_dim,
        qk_rope_dim,
        v_dim,
        seq_len,
        q_pos,
        attn_scale,
    );

    // Explicitly materialize full [seq_len][n_heads][head_dim] K and V
    var q_full: [n_heads * head_dim]f32 = undefined;
    var k_full: [seq_len * n_heads * head_dim]f32 = undefined;
    var v_full: [seq_len * n_heads * v_dim]f32 = undefined;
    for (0..n_heads) |h| {
        @memcpy(q_full[h * head_dim ..][0..qk_nope_dim], q_nope[h * qk_nope_dim ..][0..qk_nope_dim]);
        @memcpy(q_full[h * head_dim + qk_nope_dim ..][0..qk_rope_dim], q_rope[h * qk_rope_dim ..][0..qk_rope_dim]);
    }
    for (0..seq_len) |p| {
        const c_kv = c_kv_cache[p * kv_lora_rank ..][0..kv_lora_rank];
        const k_r = k_rope_cache[p * qk_rope_dim ..][0..qk_rope_dim];
        for (0..n_heads) |h| {
            const kd = k_full[(p * n_heads + h) * head_dim ..][0..head_dim];
            const vd = v_full[(p * n_heads + h) * v_dim ..][0..v_dim];
            for (0..qk_nope_dim) |d| {
                var sum: f64 = 0.0;
                const row = w_uk[(h * qk_nope_dim + d) * kv_lora_rank ..][0..kv_lora_rank];
                for (0..kv_lora_rank) |r| sum += @as(f64, row[r]) * @as(f64, c_kv[r]);
                kd[d] = @floatCast(sum);
            }
            @memcpy(kd[qk_nope_dim..][0..qk_rope_dim], k_r);
            for (0..v_dim) |d| {
                var sum: f64 = 0.0;
                const row = w_uv[(h * v_dim + d) * kv_lora_rank ..][0..kv_lora_rank];
                for (0..kv_lora_rank) |r| sum += @as(f64, row[r]) * @as(f64, c_kv[r]);
                vd[d] = @floatCast(sum);
            }
        }
    }

    var out_std: [n_heads * v_dim]f32 = undefined;
    attentionCausal(&q_full, &k_full, &v_full, &out_std, n_heads, n_heads, head_dim, seq_len, q_pos, 0, attn_scale);

    for (out_mla, out_std) |a, b| {
        try std.testing.expectApproxEqAbs(a, b, 1e-5);
    }
}
