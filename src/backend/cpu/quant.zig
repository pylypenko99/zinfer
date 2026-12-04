//! Block formats, activation quantization and dot-product kernels.
//!
//! Weights stay in their GGUF block format. Activations are quantized once per
//! matmul to 8-bit (Q8K for K-quants, Q8B for 32-element formats) so the inner
//! loops are integer multiply-adds: vpmaddubsw/vpmaddwd via LLVM intrinsics on
//! AVX2 (LLVM can still fold loads and schedule them), portable vectors elsewhere.
const std = @import("std");
const builtin = @import("builtin");
const GgmlType = @import("../../core/gguf.zig").GgmlType;

pub const has_avx2 = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2);
pub const has_avx2_llvm = has_avx2 and builtin.zig_backend == .stage2_llvm;
const intr_cc: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .{ .x86_64_vectorcall = .{} } else .c;
pub const has_vnni = has_avx2_llvm and
    (std.Target.x86.featureSetHas(builtin.cpu.features, .avxvnni) or
        (std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vnni) and
            std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vl)));
/// 32 vector registers (EVEX ymm16-31): room for wider token groups.
pub const has_avx512vl = has_avx2 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx512vl);

/// VNNI dot-product step: acc += unsigned bytes of `u` x signed bytes of `s`,
/// four bytes per i32 lane (vpdpbusd). Bit-exact versus maddubs+maddwd(ones16).
pub inline fn dpbusd(acc: V8i32, u: V32u8, s: V32i8) V8i32 {
    const intr = struct {
        extern fn @"llvm.x86.avx512.vpdpbusd.256"(V8i32, V32i8, V32i8) callconv(intr_cc) V8i32;
    };
    return intr.@"llvm.x86.avx512.vpdpbusd.256"(acc, @bitCast(u), s);
}

pub const BlockQ4_0 = extern struct { d: f16, qs: [16]u8 };
pub const BlockQ4_1 = extern struct { d: f16, m: f16, qs: [16]u8 };
pub const BlockQ5_0 = extern struct { d: f16, qh: [4]u8, qs: [16]u8 };
pub const BlockQ5_1 = extern struct { d: f16, m: f16, qh: [4]u8, qs: [16]u8 };
pub const BlockQ8_0 = extern struct { d: f16, qs: [32]i8 };
pub const BlockQ2_K = extern struct { scales: [16]u8, qs: [64]u8, d: f16, dmin: f16 };
pub const BlockQ3_K = extern struct { hmask: [32]u8, qs: [64]u8, scales: [12]u8, d: f16 };
pub const BlockQ4_K = extern struct { d: f16, dmin: f16, scales: [12]u8, qs: [128]u8 };
pub const BlockQ5_K = extern struct { d: f16, dmin: f16, scales: [12]u8, qh: [32]u8, qs: [128]u8 };
pub const BlockQ6_K = extern struct { ql: [128]u8, qh: [64]u8, scales: [16]i8, d: f16 };

/// Activation block for K-quant weights: 256 values, bsums are sums of 16.
/// qs comes first and the block is 32-aligned so vector loads never split.
pub const Q8K = extern struct { qs: [256]i8 align(32), d: f32, bsums: [16]i16, bsums32: [8]i16 };
/// Activation block for 32-element weight formats; s = d * sum(qs).
pub const Q8B = extern struct { qs: [32]i8 align(32), d: f32, s: f32 };

comptime {
    std.debug.assert(@sizeOf(BlockQ4_0) == 18);
    std.debug.assert(@sizeOf(BlockQ4_1) == 20);
    std.debug.assert(@sizeOf(BlockQ5_0) == 22);
    std.debug.assert(@sizeOf(BlockQ5_1) == 24);
    std.debug.assert(@sizeOf(BlockQ8_0) == 34);
    std.debug.assert(@sizeOf(BlockQ2_K) == 84);
    std.debug.assert(@sizeOf(BlockQ3_K) == 110);
    std.debug.assert(@sizeOf(BlockQ4_K) == 144);
    std.debug.assert(@sizeOf(BlockQ5_K) == 176);
    std.debug.assert(@sizeOf(BlockQ6_K) == 210);
}

pub const ActKind = enum { f32, q8k, q8b };

pub fn actKind(t: GgmlType) ActKind {
    return switch (t) {
        .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => .q8k,
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0 => .q8b,
        else => .f32,
    };
}

pub fn isSupported(t: GgmlType) bool {
    return switch (t) {
        .f32, .f16, .bf16, .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

// ---------------------------------------------------------------------------
// SIMD helpers

pub const V32u8 = @Vector(32, u8);
pub const V32i8 = @Vector(32, i8);
pub const V16i16 = @Vector(16, i16);
pub const V8i16 = @Vector(8, i16);
pub const V8i32 = @Vector(8, i32);
pub const V8f = @Vector(8, f32);
pub const V16f = @Vector(16, f32);

fn evenOdd(comptime n: usize, comptime odd: bool) [n]i32 {
    var m: [n]i32 = undefined;
    for (&m, 0..) |*e, i| e.* = @intCast(2 * i + @intFromBool(odd));
    return m;
}

const even16 = evenOdd(16, false);
const odd16 = evenOdd(16, true);
const even8 = evenOdd(8, false);
const odd8 = evenOdd(8, true);

/// u8 x i8 -> pairwise-summed i16 with saturation (vpmaddubsw).
pub inline fn maddubs(a: V32u8, b: V32i8) V16i16 {
    if (has_avx2_llvm) {
        const intr = struct {
            extern fn @"llvm.x86.avx2.pmadd.ub.sw"(V32u8, V32i8) callconv(intr_cc) V16i16;
        };
        return intr.@"llvm.x86.avx2.pmadd.ub.sw"(a, b);
    }
    const ae: @Vector(16, i32) = @shuffle(u8, a, undefined, even16);
    const ao: @Vector(16, i32) = @shuffle(u8, a, undefined, odd16);
    const be: @Vector(16, i32) = @shuffle(i8, b, undefined, even16);
    const bo: @Vector(16, i32) = @shuffle(i8, b, undefined, odd16);
    const s = ae * be + ao * bo;
    return @intCast(@min(@max(s, @as(@Vector(16, i32), @splat(-32768))), @as(@Vector(16, i32), @splat(32767))));
}

/// i16 x i16 -> pairwise-summed i32 (vpmaddwd).
pub inline fn maddwd(a: V16i16, b: V16i16) V8i32 {
    if (has_avx2_llvm) {
        const intr = struct {
            extern fn @"llvm.x86.avx2.pmadd.wd"(V16i16, V16i16) callconv(intr_cc) V8i32;
        };
        return intr.@"llvm.x86.avx2.pmadd.wd"(a, b);
    }
    const ae: V8i32 = @shuffle(i16, a, undefined, even8);
    const ao: V8i32 = @shuffle(i16, a, undefined, odd8);
    const be: V8i32 = @shuffle(i16, b, undefined, even8);
    const bo: V8i32 = @shuffle(i16, b, undefined, odd8);
    return ae * be +% ao * bo;
}

pub inline fn toF(v: V8i32) V8f {
    return @floatFromInt(v);
}

const has_f16c = builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .f16c);

/// fp16 -> fp32. Plain @floatCast lowers to vpinsrw+vcvtph2ps and LLVM merges
/// into whatever register it likes (often the loop accumulator), creating a
/// false loop-carried dependency; vmovd fully overwrites the register.
pub inline fn f16f(h: f16) f32 {
    if (has_f16c) {
        return asm ("vmovd %[b], %[r]\n\tvcvtph2ps %[r], %[r]"
            : [r] "=&x" (-> f32),
            : [b] "r" (@as(u32, @as(u16, @bitCast(h)))),
        );
    }
    return @floatCast(h);
}

const ones16: V16i16 = @splat(1);

/// Decode the 12-byte packed 6-bit scales/mins of Q4_K/Q5_K: [0..8] scales, [8..16] mins.
pub inline fn scalesK4(s: *const [12]u8) [16]u8 {
    const kmask1: u32 = 0x3f3f3f3f;
    const kmask2: u32 = 0x0f0f0f0f;
    const kmask3: u32 = 0x03030303;
    var u: [4]u32 = .{
        std.mem.readInt(u32, s[0..4], .little),
        std.mem.readInt(u32, s[4..8], .little),
        std.mem.readInt(u32, s[8..12], .little),
        0,
    };
    u[3] = ((u[2] >> 4) & kmask2) | (((u[1] >> 6) & kmask3) << 4);
    const uaux = u[1] & kmask1;
    u[1] = (u[2] & kmask2) | (((u[0] >> 6) & kmask3) << 4);
    u[2] = uaux;
    u[0] &= kmask1;
    return @bitCast(u);
}

// ---------------------------------------------------------------------------
// Activation quantization

pub inline fn safeQuant8(v: V8f, id: V8f) V8i32 {
    const clean = @select(f32, v == v, v, @as(V8f, @splat(0)));
    const scaled = @min(@max(clean * id, @as(V8f, @splat(-127.0))), @as(V8f, @splat(127.0)));
    return @intFromFloat(@round(scaled));
}

pub fn quantizeQ8K(x: []const f32, out: []Q8K) void {
    std.debug.assert(x.len == out.len * 256);
    for (out, 0..) |*b, i| {
        const xs = x[i * 256 ..][0..256];
        var amax0: V8f = @splat(0);
        var amax1: V8f = @splat(0);
        var amax2: V8f = @splat(0);
        var amax3: V8f = @splat(0);
        inline for (0..8) |j| {
            amax0 = @max(amax0, @abs(@as(V8f, xs[(j * 4 + 0) * 8 ..][0..8].*)));
            amax1 = @max(amax1, @abs(@as(V8f, xs[(j * 4 + 1) * 8 ..][0..8].*)));
            amax2 = @max(amax2, @abs(@as(V8f, xs[(j * 4 + 2) * 8 ..][0..8].*)));
            amax3 = @max(amax3, @abs(@as(V8f, xs[(j * 4 + 3) * 8 ..][0..8].*)));
        }
        const amax = @max(@max(amax0, amax1), @max(amax2, amax3));
        const m = @reduce(.Max, amax);
        const inv = 127.0 / m;
        if (!(m > 0.0) or !std.math.isFinite(m) or !std.math.isFinite(inv)) {
            b.* = std.mem.zeroes(Q8K);
            continue;
        }
        const id: V8f = @splat(inv);
        b.d = m / 127.0;
        inline for (0..16) |j| {
            const v0: V8f = xs[j * 16 ..][0..8].*;
            const v1: V8f = xs[j * 16 + 8 ..][0..8].*;
            const q0 = safeQuant8(v0, id);
            const q1 = safeQuant8(v1, id);
            b.qs[j * 16 ..][0..8].* = @as(@Vector(8, i8), @intCast(q0));
            b.qs[j * 16 + 8 ..][0..8].* = @as(@Vector(8, i8), @intCast(q1));
            b.bsums[j] = @intCast(@reduce(.Add, q0 + q1));
        }
        inline for (0..8) |j| b.bsums32[j] = b.bsums[2 * j] + b.bsums[2 * j + 1];
    }
}

pub fn quantizeQ8B(x: []const f32, out: []Q8B) void {
    std.debug.assert(x.len == out.len * 32);
    for (out, 0..) |*b, i| {
        const xs = x[i * 32 ..][0..32];
        var amax: V8f = @splat(0);
        inline for (0..4) |j| amax = @max(amax, @abs(@as(V8f, xs[j * 8 ..][0..8].*)));
        const m = @reduce(.Max, amax);
        const inv = 127.0 / m;
        if (!(m > 0.0) or !std.math.isFinite(m) or !std.math.isFinite(inv)) {
            b.* = std.mem.zeroes(Q8B);
            continue;
        }
        const id: V8f = @splat(inv);
        b.d = m / 127.0;
        var sum: V8i32 = @splat(0);
        inline for (0..4) |j| {
            const q = safeQuant8(@as(V8f, xs[j * 8 ..][0..8].*), id);
            sum += q;
            b.qs[j * 8 ..][0..8].* = @as(@Vector(8, i8), @intCast(q));
        }
        b.s = b.d * @as(f32, @floatFromInt(@reduce(.Add, sum)));
    }
}

// ---------------------------------------------------------------------------
// Dot products: one weight row (nb blocks) against NT activation rows.
// NT == 1 is the generation path. For NT > 1 every weight block is unpacked
// once into small stack arrays and reused by all tokens, which keeps register
// pressure flat and lets the loads fold into vpmaddubsw/vpmaddwd.

const dup16: [16]i32 = .{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 };

/// 256 unpacked unsigned weights plus one scale vector per 32 values.
const Unpacked = struct {
    q: [8]V32u8 align(32),
    s: if (has_vnni) [8]V8i32 else [8]V16i16 align(32),

    inline fn setSplat(u: *Unpacked, comptime idx: usize, v: i16) void {
        if (has_vnni) {
            u.s[idx] = @splat(@as(i32, v));
        } else {
            u.s[idx] = @splat(v);
        }
    }

    inline fn setPair(u: *Unpacked, comptime idx: usize, scv: V16i16) void {
        if (has_vnni) {
            const sv: V8i16 = @shuffle(i16, scv, undefined, [8]i32{ 2 * idx, 2 * idx, 2 * idx, 2 * idx, 2 * idx + 1, 2 * idx + 1, 2 * idx + 1, 2 * idx + 1 });
            u.s[idx] = @intCast(sv);
        } else {
            u.s[idx] = scalePair(scv, idx);
        }
    }

    /// Integer dot of the unpacked block with one activation block.
    inline fn dot(u: *const Unpacked, y: *const Q8K) V8i32 {
        if (has_vnni) {
            var a: V8i32 = @splat(0);
            inline for (0..8) |j| {
                a += dpbusd(@splat(0), u.q[j], y.qs[j * 32 ..][0..32].*) * u.s[j];
            }
            return a;
        }
        var a: V8i32 = maddwd(maddubs(u.q[0], y.qs[0..32].*), u.s[0]);
        inline for (1..8) |j| a += maddwd(maddubs(u.q[j], y.qs[j * 32 ..][0..32].*), u.s[j]);
        return a;
    }
};

inline fn unpackK45(comptime is5: bool, x: anytype, sm: *const [16]u8, u: *Unpacked) void {
    const m4: V32u8 = @splat(0x0f);
    const one: V32u8 = @splat(1);
    inline for (0..4) |j| {
        const q: V32u8 = x.qs[j * 32 ..][0..32].*;
        var lo = q & m4;
        var hi = q >> @splat(4);
        if (is5) {
            const hb: V32u8 = x.qh;
            lo |= ((hb >> @splat(2 * j)) & one) << @splat(4);
            hi |= ((hb >> @splat(2 * j + 1)) & one) << @splat(4);
        }
        u.q[2 * j] = lo;
        u.q[2 * j + 1] = hi;
        u.setSplat(2 * j, @as(i16, sm[2 * j]));
        u.setSplat(2 * j + 1, @as(i16, sm[2 * j + 1]));
    }
}

fn dotK45(comptime is5: bool, comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]f32 {
    const B = if (is5) BlockQ5_K else BlockQ4_K;
    const w: [*]align(1) const B = @ptrCast(row);
    var accf: [NT]V8f = @splat(@splat(0));
    var u: Unpacked = undefined;
    for (0..nb) |i| {
        const x = &w[i];
        const sm = scalesK4(&x.scales);
        const mv: @Vector(8, i16) = @intCast(@as(@Vector(8, u8), sm[8..16].*));
        const mins: V16i16 = @shuffle(i16, mv, undefined, dup16);
        unpackK45(is5, x, &sm, &u);
        const d = f16f(x.d);
        const dmin = f16f(x.dmin);
        // Runtime loop on purpose: keeps the unpacked block in memory instead
        // of NT-way unrolling that spills registers.
        var t: usize = 0;
        while (t < NT) : (t += 1) {
            const y = &acts[t][i];
            const a = u.dot(y);
            accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(a), accf[t]);
            accf[t] = @mulAdd(V8f, @splat(-dmin * y.d), toF(maddwd(y.bsums, mins)), accf[t]);
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| r[t] = @reduce(.Add, accf[t]);
    return r;
}

/// Lanes 0..7 = v[2k], lanes 8..15 = v[2k+1].
inline fn scalePair(v: V16i16, comptime k: usize) V16i16 {
    return @shuffle(i16, v, undefined, [16]i32{ 2 * k, 2 * k, 2 * k, 2 * k, 2 * k, 2 * k, 2 * k, 2 * k, 2 * k + 1, 2 * k + 1, 2 * k + 1, 2 * k + 1, 2 * k + 1, 2 * k + 1, 2 * k + 1, 2 * k + 1 });
}

fn dotQ6K(comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]f32 {
    const w: [*]align(1) const BlockQ6_K = @ptrCast(row);
    const m4: V32u8 = @splat(0x0f);
    const m3: V32u8 = @splat(3);
    var accf: [NT]V8f = @splat(@splat(0));
    var u: Unpacked = undefined;
    for (0..nb) |i| {
        const x = &w[i];
        const scv: V16i16 = @intCast(@as(@Vector(16, i8), x.scales));
        inline for (0..2) |half| {
            const h: V32u8 = x.qh[half * 32 ..][0..32].*;
            const la: V32u8 = x.ql[half * 64 ..][0..32].*;
            const lb: V32u8 = x.ql[half * 64 + 32 ..][0..32].*;
            const o = half * 4;
            u.q[o + 0] = (la & m4) | ((h & m3) << @splat(4));
            u.q[o + 1] = (lb & m4) | (((h >> @splat(2)) & m3) << @splat(4));
            u.q[o + 2] = (la >> @splat(4)) | (((h >> @splat(4)) & m3) << @splat(4));
            u.q[o + 3] = (lb >> @splat(4)) | ((h >> @splat(6)) << @splat(4));
            inline for (0..4) |k| u.setPair(o + k, scv);
        }
        const d = f16f(x.d);
        var t: usize = 0;
        while (t < NT) : (t += 1) {
            const y = &acts[t][i];
            // Values are stored +32; remove the offset via the per-16 sums.
            const a = u.dot(y) - (maddwd(scv, y.bsums) << @splat(5));
            accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(a), accf[t]);
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| r[t] = @reduce(.Add, accf[t]);
    return r;
}

pub inline fn scalesQ3K(raw: *const [12]u8) [16]u8 {
    const a0 = std.mem.readInt(u32, raw[0..4], .little);
    const a1 = std.mem.readInt(u32, raw[4..8], .little);
    const a2 = std.mem.readInt(u32, raw[8..12], .little);
    const km1: u32 = 0x03030303;
    const km2: u32 = 0x0f0f0f0f;
    var out: [16]u8 = undefined;
    std.mem.writeInt(u32, out[0..4], (a0 & km2) | (((a2 >> 0) & km1) << 4), .little);
    std.mem.writeInt(u32, out[4..8], (a1 & km2) | (((a2 >> 2) & km1) << 4), .little);
    std.mem.writeInt(u32, out[8..12], ((a0 >> 4) & km2) | (((a2 >> 4) & km1) << 4), .little);
    std.mem.writeInt(u32, out[12..16], ((a1 >> 4) & km2) | (((a2 >> 6) & km1) << 4), .little);
    return out;
}

fn dotQ2K(comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]f32 {
    const w: [*]align(1) const BlockQ2_K = @ptrCast(row);
    const m2: V32u8 = @splat(3);
    const m4: @Vector(16, u8) = @splat(0x0f);
    var accf: [NT]V8f = @splat(@splat(0));
    var u: Unpacked = undefined;
    for (0..nb) |i| {
        const x = &w[i];
        const raw_sc: @Vector(16, u8) = x.scales;
        const scv: V16i16 = @intCast(raw_sc & m4);
        const mnv: V16i16 = @intCast(raw_sc >> @splat(4));
        inline for (0..2) |half| {
            const q_vec: V32u8 = x.qs[half * 32 ..][0..32].*;
            inline for (0..4) |j| {
                const shift: u3 = @intCast(j * 2);
                const idx = half * 4 + j;
                u.q[idx] = (q_vec >> @splat(shift)) & m2;
                u.setPair(idx, scv);
            }
        }
        const d = f16f(x.d);
        const dmin = f16f(x.dmin);
        var t: usize = 0;
        while (t < NT) : (t += 1) {
            const y = &acts[t][i];
            accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(u.dot(y)), accf[t]);
            accf[t] = @mulAdd(V8f, @splat(-dmin * y.d), toF(maddwd(y.bsums, mnv)), accf[t]);
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| r[t] = @reduce(.Add, accf[t]);
    return r;
}

fn dotQ3K(comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]f32 {
    const w: [*]align(1) const BlockQ3_K = @ptrCast(row);
    const m2: V32u8 = @splat(3);
    const four: V32u8 = @splat(4);
    const zero_v: V32u8 = @splat(0);
    var accf: [NT]V8f = @splat(@splat(0));
    var u: Unpacked = undefined;
    for (0..nb) |i| {
        const x = &w[i];
        const sc_u = scalesQ3K(&x.scales);
        const scv: V16i16 = @as(V16i16, @intCast(@as(@Vector(16, u8), sc_u))) - @as(V16i16, @splat(32));
        const hm: V32u8 = x.hmask;
        inline for (0..2) |half| {
            const q_vec: V32u8 = x.qs[half * 32 ..][0..32].*;
            inline for (0..4) |j| {
                const shift: u3 = @intCast(j * 2);
                const idx = half * 4 + j;
                const m_bit: V32u8 = @splat(@as(u8, 1) << @intCast(idx));
                u.q[idx] = ((q_vec >> @splat(shift)) & m2) | @select(u8, (hm & m_bit) != zero_v, four, zero_v);
                u.setPair(idx, scv);
            }
        }
        const d = f16f(x.d);
        var t: usize = 0;
        while (t < NT) : (t += 1) {
            const y = &acts[t][i];
            // Stored as u_q in 0..7 representing (u_q - 4); subtract 4 * bsums * scales.
            const a = u.dot(y) - (maddwd(scv, y.bsums) << @splat(2));
            accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(a), accf[t]);
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| r[t] = @reduce(.Add, accf[t]);
    return r;
}

const concat16: [32]i32 = blk: {
    var m: [32]i32 = undefined;
    for (0..16) |k| {
        m[k] = k;
        m[16 + k] = ~@as(i32, k);
    }
    break :blk m;
};

/// Block type of the 32-value "legacy" formats: Q4_0 / Q5_0 hold q - 8 /
/// q - 16 under one scale, Q4_1 / Q5_1 hold d * q + m; Q5 adds the 5th bit
/// of every value in `qh` (bit j for value j).
pub fn LegacyBlock(comptime t: GgmlType) type {
    return switch (t) {
        .q4_0 => BlockQ4_0,
        .q4_1 => BlockQ4_1,
        .q5_0 => BlockQ5_0,
        .q5_1 => BlockQ5_1,
        else => unreachable,
    };
}

/// 0x10 in lane j where bit j of a Q5 block's `qh` is set.
inline fn highBits(qh: [4]u8) V32u8 {
    const spread: [32]i32 = comptime blk: {
        var m: [32]i32 = undefined;
        for (&m, 0..) |*e, j| e.* = @intCast(j / 8);
        break :blk m;
    };
    const bit: V32u8 = comptime blk: {
        var m: [32]u8 = undefined;
        for (&m, 0..) |*e, j| e.* = @as(u8, 1) << @intCast(j % 8);
        break :blk m;
    };
    const h: @Vector(4, u8) = qh;
    const b: V32u8 = @shuffle(u8, h, undefined, spread);
    return @select(u8, (b & bit) == bit, @as(V32u8, @splat(0x10)), @as(V32u8, @splat(0)));
}

/// Unsigned x signed byte dot, partial sums of 4 lanes per i32.
inline fn dot32(q: V32u8, a: V32i8) V8i32 {
    if (has_vnni) return dpbusd(@splat(0), q, a);
    return maddwd(maddubs(q, a), ones16);
}

fn dotLegacy(comptime t: GgmlType, comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8B, nb: usize) [NT]f32 {
    const B = LegacyBlock(t);
    const w: [*]align(1) const B = @ptrCast(row);
    var accf: [NT]V8f = @splat(@splat(0));
    var off: [NT]f32 = @splat(0);
    for (0..nb) |i| {
        const x = &w[i];
        const qs: @Vector(16, u8) = x.qs;
        var q: V32u8 = @shuffle(u8, qs & @as(@Vector(16, u8), @splat(0x0f)), qs >> @splat(4), concat16);
        if (@hasField(B, "qh")) q |= highBits(x.qh);
        const d = f16f(x.d);
        // Block offset per unit of activation sum: the min, or the zero
        // point (-8 / -16) times the scale.
        const c = if (@hasField(B, "m")) f16f(x.m) else d * @as(f32, if (@hasField(B, "qh")) -16 else -8);
        inline for (0..NT) |k| {
            const y = &acts[k][i];
            accf[k] = @mulAdd(V8f, @splat(d * y.d), toF(dot32(q, y.qs)), accf[k]);
            off[k] += c * y.s;
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |k| r[k] = @reduce(.Add, accf[k]) + off[k];
    return r;
}

fn dotQ8_0(comptime NT: usize, row: [*]const u8, acts: [NT][*]const Q8B, nb: usize) [NT]f32 {
    const w: [*]align(1) const BlockQ8_0 = @ptrCast(row);
    var accf: [NT]V8f = @splat(@splat(0));
    for (0..nb) |i| {
        const x = &w[i];
        const xq: V32i8 = x.qs;
        const neg = xq < @as(V32i8, @splat(0));
        const ax: V32u8 = @abs(xq);
        const d = f16f(x.d);
        inline for (0..NT) |t| {
            const y = &acts[t][i];
            const yq: V32i8 = y.qs;
            const sy = @select(i8, neg, @as(V32i8, @splat(0)) -% yq, yq);
            if (has_vnni) {
                accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(dpbusd(@splat(0), ax, sy)), accf[t]);
            } else {
                accf[t] = @mulAdd(V8f, @splat(d * y.d), toF(maddwd(maddubs(ax, sy), ones16)), accf[t]);
            }
        }
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| r[t] = @reduce(.Add, accf[t]);
    return r;
}

fn dotF32N(comptime NT: usize, w: [*]align(1) const f32, acts: [NT][*]const f32, n: usize) [NT]f32 {
    var acc: [NT]V16f = @splat(@splat(0));
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const wv: V16f = w[i..][0..16].*;
        inline for (0..NT) |t| acc[t] = @mulAdd(V16f, wv, @as(V16f, acts[t][i..][0..16].*), acc[t]);
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| {
        var s = @reduce(.Add, acc[t]);
        var j = i;
        while (j < n) : (j += 1) s += w[j] * acts[t][j];
        r[t] = s;
    }
    return r;
}

fn dotF16N(comptime NT: usize, w: [*]align(1) const f16, acts: [NT][*]const f32, n: usize) [NT]f32 {
    var acc: [NT]V16f = @splat(@splat(0));
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const h: @Vector(16, f16) = w[i..][0..16].*;
        const wv: V16f = @floatCast(h);
        inline for (0..NT) |t| acc[t] = @mulAdd(V16f, wv, @as(V16f, acts[t][i..][0..16].*), acc[t]);
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| {
        var s = @reduce(.Add, acc[t]);
        var j = i;
        while (j < n) : (j += 1) s += f16f(w[j]) * acts[t][j];
        r[t] = s;
    }
    return r;
}

fn dotBF16N(comptime NT: usize, w: [*]align(1) const u16, acts: [NT][*]const f32, n: usize) [NT]f32 {
    var acc: [NT]V16f = @splat(@splat(0));
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const h: @Vector(16, u32) = @as(@Vector(16, u16), w[i..][0..16].*);
        const wv: V16f = @bitCast(h << @splat(16));
        inline for (0..NT) |t| acc[t] = @mulAdd(V16f, wv, @as(V16f, acts[t][i..][0..16].*), acc[t]);
    }
    var r: [NT]f32 = undefined;
    inline for (0..NT) |t| {
        var s = @reduce(.Add, acc[t]);
        var j = i;
        while (j < n) : (j += 1) s += bf16f(w[j]) * acts[t][j];
        r[t] = s;
    }
    return r;
}

inline fn bf16f(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

inline fn castActs(comptime T: type, comptime NT: usize, acts: [NT][*]const u8) [NT][*]const T {
    var r: [NT][*]const T = undefined;
    inline for (0..NT) |k| r[k] = @ptrCast(@alignCast(acts[k]));
    return r;
}

/// Dot products of one weight row of type `t` (n elements) with NT activation
/// rows already converted to `actKind(t)`.
pub inline fn dotN(comptime t: GgmlType, comptime NT: usize, row: [*]const u8, acts: [NT][*]const u8, n: usize) [NT]f32 {
    switch (t) {
        .q2_k => return dotQ2K(NT, row, castActs(Q8K, NT, acts), n / 256),
        .q3_k => return dotQ3K(NT, row, castActs(Q8K, NT, acts), n / 256),
        .q4_k => return dotK45(false, NT, row, castActs(Q8K, NT, acts), n / 256),
        .q5_k => return dotK45(true, NT, row, castActs(Q8K, NT, acts), n / 256),
        .q6_k => return dotQ6K(NT, row, castActs(Q8K, NT, acts), n / 256),
        .q4_0, .q4_1, .q5_0, .q5_1 => return dotLegacy(t, NT, row, castActs(Q8B, NT, acts), n / 32),
        .q8_0 => return dotQ8_0(NT, row, castActs(Q8B, NT, acts), n / 32),
        .f32, .f16, .bf16 => {
            const fp = castActs(f32, NT, acts);
            return switch (t) {
                .f32 => dotF32N(NT, @ptrCast(row), fp, n),
                .f16 => dotF16N(NT, @ptrCast(row), fp, n),
                .bf16 => dotBF16N(NT, @ptrCast(row), fp, n),
                else => unreachable,
            };
        },
        else => unreachable,
    }
}

pub inline fn dot(comptime t: GgmlType, row: [*]const u8, act: [*]const u8, n: usize) f32 {
    return dotN(t, 1, row, .{act}, n)[0];
}

inline fn loadFloat8(comptime t: GgmlType, row: [*]const u8, i: usize) V8f {
    return switch (t) {
        .f32 => @as([*]align(1) const f32, @ptrCast(row))[i..][0..8].*,
        .f16 => @as(V8f, @floatCast(@as(@Vector(8, f16), @as([*]align(1) const f16, @ptrCast(row))[i..][0..8].*))),
        .bf16 => blk: {
            const h: @Vector(8, u32) = @as(@Vector(8, u16), @as([*]align(1) const u16, @ptrCast(row))[i..][0..8].*);
            break :blk @bitCast(h << @splat(16));
        },
        else => unreachable,
    };
}

inline fn loadFloat1(comptime t: GgmlType, row: [*]const u8, i: usize) f32 {
    return switch (t) {
        .f32 => @as([*]align(1) const f32, @ptrCast(row))[i],
        .f16 => f16f(@as([*]align(1) const f16, @ptrCast(row))[i]),
        .bf16 => bf16f(@as([*]align(1) const u16, @ptrCast(row))[i]),
        else => unreachable,
    };
}

/// Register-tiled dot products of `R` float weight rows (`.f32`, `.f16`, or `.bf16`)
/// against `NT` activation vectors, keeping each activation vector load shared across `R` rows.
pub fn dotFloatRxN(comptime t: GgmlType, comptime R: usize, comptime NT: usize, rows: [R][*]const u8, acts: [NT][*]const u8, n: usize) [R][NT]f32 {
    const fp = castActs(f32, NT, acts);
    var acc: [R][NT]V8f = @splat(@splat(@splat(0)));
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        var wv: [R]V8f = undefined;
        inline for (0..R) |r| wv[r] = loadFloat8(t, rows[r], i);
        inline for (0..NT) |k| {
            const av: V8f = fp[k][i..][0..8].*;
            inline for (0..R) |r| acc[r][k] = @mulAdd(V8f, wv[r], av, acc[r][k]);
        }
    }
    var res: [R][NT]f32 = undefined;
    inline for (0..R) |r| {
        inline for (0..NT) |k| {
            var s = @reduce(.Add, acc[r][k]);
            var j = i;
            while (j < n) : (j += 1) s += loadFloat1(t, rows[r], j) * fp[k][j];
            res[r][k] = s;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Dequantization (embedding lookup, tests, non-matmul tensors).

pub fn dequantRow(t: GgmlType, src: [*]const u8, dst: []f32) void {
    const n = dst.len;
    switch (t) {
        .f32 => {
            const ws: [*]align(1) const f32 = @ptrCast(src);
            for (dst, ws[0..n]) |*d, s| d.* = s;
        },
        .f16 => for (dst, @as([*]align(1) const f16, @ptrCast(src))[0..n]) |*d, s| {
            d.* = f16f(s);
        },
        .bf16 => for (dst, @as([*]align(1) const u16, @ptrCast(src))[0..n]) |*d, s| {
            d.* = bf16f(s);
        },
        inline .q4_0, .q4_1, .q5_0, .q5_1 => |lt| {
            const B = LegacyBlock(lt);
            const bs: [*]align(1) const B = @ptrCast(src);
            const zero: i32 = if (@hasField(B, "m")) 0 else if (@hasField(B, "qh")) 16 else 8;
            for (0..n / 32) |i| {
                const x = &bs[i];
                const d = f16f(x.d);
                const m: f32 = if (@hasField(B, "m")) f16f(x.m) else 0;
                const qh: u32 = if (@hasField(B, "qh")) std.mem.readInt(u32, &x.qh, .little) else 0;
                for (0..16) |l| {
                    const lo: i32 = (x.qs[l] & 0xf) | @as(i32, @intCast((qh >> @intCast(l)) & 1)) << 4;
                    const hi: i32 = (x.qs[l] >> 4) | @as(i32, @intCast((qh >> @intCast(l + 16)) & 1)) << 4;
                    dst[i * 32 + l] = d * @as(f32, @floatFromInt(lo - zero)) + m;
                    dst[i * 32 + 16 + l] = d * @as(f32, @floatFromInt(hi - zero)) + m;
                }
            }
        },
        .q8_0 => {
            const bs: [*]align(1) const BlockQ8_0 = @ptrCast(src);
            for (0..n / 32) |i| {
                const d = f16f(bs[i].d);
                for (0..32) |l| dst[i * 32 + l] = d * @as(f32, @floatFromInt(bs[i].qs[l]));
            }
        },
        .q2_k => {
            const bs: [*]align(1) const BlockQ2_K = @ptrCast(src);
            for (0..n / 256) |i| {
                const x = &bs[i];
                const d = f16f(x.d);
                const dmin = f16f(x.dmin);
                const y = dst[i * 256 ..][0..256];
                for (0..2) |half| {
                    const qs = x.qs[half * 32 ..][0..32];
                    const sc = x.scales[half * 8 ..][0..8];
                    const yy = y[half * 128 ..][0..128];
                    for (0..4) |j| {
                        const shift: u3 = @intCast(j * 2);
                        const d1 = d * @as(f32, @floatFromInt(sc[2 * j] & 0xf));
                        const m1 = dmin * @as(f32, @floatFromInt(sc[2 * j] >> 4));
                        const d2 = d * @as(f32, @floatFromInt(sc[2 * j + 1] & 0xf));
                        const m2 = dmin * @as(f32, @floatFromInt(sc[2 * j + 1] >> 4));
                        for (0..16) |l| {
                            yy[j * 32 + l] = d1 * @as(f32, @floatFromInt((qs[l] >> shift) & 3)) - m1;
                            yy[j * 32 + 16 + l] = d2 * @as(f32, @floatFromInt((qs[16 + l] >> shift) & 3)) - m2;
                        }
                    }
                }
            }
        },
        .q3_k => {
            const bs: [*]align(1) const BlockQ3_K = @ptrCast(src);
            for (0..n / 256) |i| {
                const x = &bs[i];
                const d = f16f(x.d);
                const sc = scalesQ3K(&x.scales);
                const y = dst[i * 256 ..][0..256];
                for (0..2) |half| {
                    const qs = x.qs[half * 32 ..][0..32];
                    const is_base = half * 8;
                    const yy = y[half * 128 ..][0..128];
                    for (0..4) |j| {
                        const shift: u3 = @intCast(j * 2);
                        const m_bit: u8 = @as(u8, 1) << @intCast(half * 4 + j);
                        const dl1 = d * @as(f32, @floatFromInt(@as(i32, sc[is_base + 2 * j]) - 32));
                        const dl2 = d * @as(f32, @floatFromInt(@as(i32, sc[is_base + 2 * j + 1]) - 32));
                        for (0..16) |l| {
                            const q1: i32 = @as(i32, (qs[l] >> shift) & 3) - @as(i32, if ((x.hmask[l] & m_bit) != 0) 0 else 4);
                            const q2: i32 = @as(i32, (qs[16 + l] >> shift) & 3) - @as(i32, if ((x.hmask[16 + l] & m_bit) != 0) 0 else 4);
                            yy[j * 32 + l] = dl1 * @as(f32, @floatFromInt(q1));
                            yy[j * 32 + 16 + l] = dl2 * @as(f32, @floatFromInt(q2));
                        }
                    }
                }
            }
        },
        .q4_k, .q5_k => {
            const is5 = t == .q5_k;
            const bsz: usize = if (is5) 176 else 144;
            for (0..n / 256) |i| {
                const b = src + i * bsz;
                const d = f16f(@bitCast(std.mem.readInt(u16, b[0..2], .little)));
                const dmin = f16f(@bitCast(std.mem.readInt(u16, b[2..4], .little)));
                const sm = scalesK4(b[4..16]);
                const qh: []const u8 = if (is5) b[16..48] else &.{};
                const qs = if (is5) b[48..176] else b[16..144];
                const y = dst[i * 256 ..][0..256];
                for (0..4) |j| {
                    const d1 = d * @as(f32, @floatFromInt(sm[2 * j]));
                    const m1 = dmin * @as(f32, @floatFromInt(sm[8 + 2 * j]));
                    const d2 = d * @as(f32, @floatFromInt(sm[2 * j + 1]));
                    const m2 = dmin * @as(f32, @floatFromInt(sm[8 + 2 * j + 1]));
                    for (0..32) |l| {
                        var lo: u8 = qs[j * 32 + l] & 0xf;
                        var hi: u8 = qs[j * 32 + l] >> 4;
                        if (is5) {
                            lo |= ((qh[l] >> @intCast(2 * j)) & 1) << 4;
                            hi |= ((qh[l] >> @intCast(2 * j + 1)) & 1) << 4;
                        }
                        y[j * 64 + l] = d1 * @as(f32, @floatFromInt(lo)) - m1;
                        y[j * 64 + 32 + l] = d2 * @as(f32, @floatFromInt(hi)) - m2;
                    }
                }
            }
        },
        .q6_k => {
            const bs: [*]align(1) const BlockQ6_K = @ptrCast(src);
            for (0..n / 256) |i| {
                const x = &bs[i];
                const d = f16f(x.d);
                const y = dst[i * 256 ..][0..256];
                for (0..2) |half| {
                    const ql = x.ql[half * 64 ..];
                    const qh = x.qh[half * 32 ..];
                    const sc = x.scales[half * 8 ..];
                    const yy = y[half * 128 ..];
                    for (0..32) |l| {
                        const is = l / 16;
                        const q1: i32 = @as(i32, (ql[l] & 0xf) | ((qh[l] & 3) << 4)) - 32;
                        const q2: i32 = @as(i32, (ql[l + 32] & 0xf) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const q3: i32 = @as(i32, (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const q4: i32 = @as(i32, (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        yy[l] = d * @as(f32, @floatFromInt(sc[is] * q1));
                        yy[l + 32] = d * @as(f32, @floatFromInt(sc[is + 2] * q2));
                        yy[l + 64] = d * @as(f32, @floatFromInt(sc[is + 4] * q3));
                        yy[l + 96] = d * @as(f32, @floatFromInt(sc[is + 6] * q4));
                    }
                }
            }
        },
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Tests: every quantized kernel must match dequant(w) . dequant(act).

fn dequantAct(kind: ActKind, act: []const u8, dst: []f32) void {
    switch (kind) {
        .q8k => {
            const bs: [*]const Q8K = @ptrCast(@alignCast(act.ptr));
            for (dst, 0..) |*d, i| d.* = bs[i / 256].d * @as(f32, @floatFromInt(bs[i / 256].qs[i % 256]));
        },
        .q8b => {
            const bs: [*]const Q8B = @ptrCast(@alignCast(act.ptr));
            for (dst, 0..) |*d, i| d.* = bs[i / 32].d * @as(f32, @floatFromInt(bs[i / 32].qs[i % 32]));
        },
        .f32 => @memcpy(dst, @as([*]const f32, @ptrCast(@alignCast(act.ptr)))[0..dst.len]),
    }
}

fn checkKernel(comptime t: GgmlType) !void {
    return checkKernelWith(t, 0, 1024);
}

fn checkKernelWith(comptime t: GgmlType, comptime offset: usize, comptime n: usize) !void {
    const l = t.layout().?;
    var prng = std.Random.DefaultPrng.init(@backingInt(t) * 7919 + 1 + offset + n);
    const r = prng.random();

    var wbuf: [n * 4 + offset]u8 align(64) = undefined;
    const wbytes = wbuf[offset .. offset + n / l.block * l.bytes];
    r.bytes(wbytes);
    // Overwrite fp16 scale fields with sane values so results stay finite.
    const nb = n / l.block;
    for (0..nb) |b| {
        const blk = wbytes[b * l.bytes ..][0..l.bytes];
        const sane = struct {
            fn put(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.put;
        switch (t) {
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

    // NT activation rows, each checked against its own f64 reference.
    const NT = 3;
    var abuf: [NT][n / 256 * @sizeOf(Q8K) + n * 4]u8 align(64) = undefined;
    var ptrs: [NT][*]const u8 = undefined;
    const kind = actKind(t);
    var wf: [n]f32 = undefined;
    dequantRow(t, wbytes.ptr, &wf);
    var refs: [NT]f64 = undefined;
    var mags: [NT]f64 = undefined;
    for (0..NT) |k| {
        var x: [n]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32);
        switch (kind) {
            .q8k => quantizeQ8K(&x, @as([*]Q8K, @ptrCast(@alignCast(&abuf[k])))[0 .. n / 256]),
            .q8b => quantizeQ8B(&x, @as([*]Q8B, @ptrCast(@alignCast(&abuf[k])))[0 .. n / 32]),
            .f32 => @memcpy(@as([*]f32, @ptrCast(@alignCast(&abuf[k])))[0..n], &x),
        }
        ptrs[k] = &abuf[k];
        var af: [n]f32 = undefined;
        dequantAct(kind, &abuf[k], &af);
        refs[k] = 0;
        mags[k] = 0;
        for (wf, af) |a, b| {
            refs[k] += @as(f64, a) * b;
            mags[k] += @abs(@as(f64, a) * b);
        }
    }
    const multi = dotN(t, NT, wbytes.ptr, ptrs, n);
    for (0..NT) |k| {
        const single = dot(t, wbytes.ptr, ptrs[k], n);
        for ([_]f32{ single, multi[k] }) |got| {
            const err = @abs(@as(f64, got) - refs[k]);
            if (err > 1e-4 * mags[k] + 1e-5) {
                std.debug.print("{s}[{d}]: got {d} ref {d} (mag {d})\n", .{ @tagName(t), k, got, refs[k], mags[k] });
                return error.KernelMismatch;
            }
        }
    }
}

test "quantized kernels match dequantized reference" {
    inline for (.{ GgmlType.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .f16, .bf16, .f32 }) |t| try checkKernel(t);
}

test "Q8K quantization round-trips within half a step" {
    var x: [512]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(3);
    for (&x) |*v| v.* = prng.random().floatNorm(f32) * 3;
    var q: [2]Q8K = undefined;
    quantizeQ8K(&x, &q);
    for (x, 0..) |v, i| {
        const b = q[i / 256];
        const back = b.d * @as(f32, @floatFromInt(b.qs[i % 256]));
        try std.testing.expect(@abs(back - v) <= b.d * 0.5001);
    }
    var s: i32 = 0;
    for (q[1].qs[16..32]) |v| s += v;
    try std.testing.expectEqual(s, q[1].bsums[1]);
}

test "quantizeQ8K and quantizeQ8B handle subnormal, zero, NaN, and Inf safely" {
    const cases = [_]f32{ 0.0, 1e-40, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (cases) |val| {
        var xk: [256]f32 = @splat(0.0);
        xk[0] = val;
        if (std.math.isNan(val)) xk[1] = 1.0; // ensure NaN alongside finite nonzero
        var qk: [1]Q8K = undefined;
        quantizeQ8K(&xk, &qk);
        try std.testing.expect(std.math.isFinite(qk[0].d));

        var xb: [32]f32 = @splat(0.0);
        xb[0] = val;
        if (std.math.isNan(val)) xb[1] = 1.0;
        var qb: [1]Q8B = undefined;
        quantizeQ8B(&xb, &qb);
        try std.testing.expect(std.math.isFinite(qb[0].d));
        try std.testing.expect(std.math.isFinite(qb[0].s));
    }
}

test "unaligned weight rows and multi-token float dots match reference" {
    inline for (.{ GgmlType.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k, .f16, .bf16, .f32 }) |t| {
        try checkKernelWith(t, 1, 1024);
    }
    inline for (.{ GgmlType.f16, .bf16, .f32 }) |t| {
        try checkKernelWith(t, 1, 37);
    }
}

test "dotFloatRxN matches reference for R=2,4 NT=1,4 f32/f16/bf16 unaligned n=37" {
    const n = 37;
    const offset = 1;
    var prng = std.Random.DefaultPrng.init(42);
    const rand = prng.random();

    inline for ([_]GgmlType{ .f32, .f16, .bf16 }) |t| {
        const l = t.layout().?;
        const row_bytes = n / l.block * l.bytes;
        var wbufs: [4][n * 4 + offset]u8 align(64) = undefined;
        var rows: [4][*]const u8 = undefined;
        var wrefs: [4][n]f32 = undefined;
        for (0..4) |ri| {
            const wb = wbufs[ri][offset .. offset + row_bytes];
            for (0..n) |k| {
                const val = rand.floatNorm(f32);
                const dst = wb[k * l.bytes ..][0..l.bytes];
                switch (t) {
                    .f32 => std.mem.writeInt(u32, dst[0..4], @bitCast(val), .little),
                    .f16 => std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(val))), .little),
                    .bf16 => std.mem.writeInt(u16, dst[0..2], @truncate(@as(u32, @bitCast(val)) >> 16), .little),
                    else => unreachable,
                }
            }
            rows[ri] = wb.ptr;
            dequantRow(t, wb.ptr, &wrefs[ri]);
        }

        var act_bufs: [4][n]f32 align(64) = undefined;
        var act_ptrs: [4][*]const u8 = undefined;
        for (0..4) |k| {
            for (&act_bufs[k]) |*v| v.* = rand.floatNorm(f32);
            act_ptrs[k] = @ptrCast(&act_bufs[k]);
        }

        const r4x1 = dotFloatRxN(t, 4, 1, rows, .{act_ptrs[0]}, n);
        const r2x4 = dotFloatRxN(t, 2, 4, .{ rows[0], rows[1] }, act_ptrs, n);
        for (0..4) |ri| {
            var ref: f64 = 0;
            var mag: f64 = 0;
            for (0..n) |j| {
                ref += @as(f64, wrefs[ri][j]) * act_bufs[0][j];
                mag += @abs(@as(f64, wrefs[ri][j]) * act_bufs[0][j]);
            }
            try std.testing.expect(@abs(@as(f64, r4x1[ri][0]) - ref) <= 1e-4 * mag + 1e-5);
        }
        for (0..2) |ri| {
            for (0..4) |k| {
                var ref: f64 = 0;
                var mag: f64 = 0;
                for (0..n) |j| {
                    ref += @as(f64, wrefs[ri][j]) * act_bufs[k][j];
                    mag += @abs(@as(f64, wrefs[ri][j]) * act_bufs[k][j]);
                }
                try std.testing.expect(@abs(@as(f64, r2x4[ri][k]) - ref) <= 1e-4 * mag + 1e-5);
            }
        }
    }
}
