//! Row-interleaved ("x8") weight layouts and their GEMM kernels.
//!
//! At load time every quantized matmul weight is regrouped so that one 32-byte
//! vector holds 4 consecutive weights from each of 8 rows. A 4-byte slice of
//! the activation is broadcast to all lanes, so vpmaddubsw produces partial
//! sums for 8 output rows at once and the vector lanes *are* the rows: no
//! horizontal reductions, scales/mins apply to 8 rows per instruction, and
//! small-range formats accumulate several groups in i16 before widening.
//! The quantized bits are preserved exactly; only their order changes.
const std = @import("std");
const builtin = @import("builtin");
const quant = @import("quant.zig");

comptime {
    if (builtin.cpu.arch.endian() != .little) @compileError("repack requires little-endian target");
}
const GgmlType = @import("../../core/gguf.zig").GgmlType;
const Q8K = quant.Q8K;
const Q8B = quant.Q8B;
const V32u8 = quant.V32u8;
const V32i8 = quant.V32i8;
const V16i16 = quant.V16i16;
const V8i32 = quant.V8i32;
const V8f = quant.V8f;
const V8u32 = @Vector(8, u32);
const V16u16 = @Vector(16, u16);
const maddubs = quant.maddubs;
const maddwd = quant.maddwd;
const toF = quant.toF;

/// Unaligned vector load. Bitcasting a `[N]u8` copy instead makes Zig 0.17's
/// LLVM assemble the value byte by byte (~30 instructions per load).
inline fn loadVec(comptime V: type, p: [*]const u8) V {
    return @as(*align(1) const V, @ptrCast(p)).*;
}

// LLVM lowers vector select / negate to vpsignb on AVX2.

pub fn supported(t: GgmlType) bool {
    return switch (t) {
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

/// Bytes of one x8 block (8 rows x one source block).
pub fn blockBytes(t: GgmlType) usize {
    return switch (t) {
        .q4_0 => 144, // d[8]f16 | qs[4 k][8 r][4]
        .q4_1 => 160, // d[8] | m[8] | qs[4 k][8 r][4]
        .q5_0 => 176, // d[8] | qh[4 k][8 r] | qs[4 k][8 r][4]
        .q5_1 => 192, // d[8] | m[8] | qh[4 k][8 r] | qs[4 k][8 r][4]
        .q8_0 => 272, // d[8]f16 | qs[8 k][8 r][4]
        .q2_k => 800, // d[8] | dmin[8] | sc[16 s][8 r] | mn[16 s][8 r] | qs[2 c][8 k][8 r][4]
        .q3_k => 912, // d[8] | sc[16 s][8 r]i8 | hmask[8 k][8 r][4] | qs[2 c][8 k][8 r][4]
        .q4_k => 1184, // d[8] | dmin[8] | sc[8 j][8 r] | mn[8 j][8 r] | qs[4 c][8 k][8 r][4]
        .q5_k => 1440, // q4_k layout with qh[8 k][8 r][4] inserted before qs
        .q6_k => 1696, // d[8] | pad 16 | sc[16 s][8 r] | {ql_a, ql_b, qh}[2 n][8 k][8 r][4]
        else => unreachable,
    };
}

/// Bytes of 8 rows of `cols` elements.
pub fn groupBytes(t: GgmlType, cols: usize) usize {
    return cols / t.layout().?.block * blockBytes(t);
}

// ---------------------------------------------------------------------------
// Repacking

inline fn transpose8x8(r: [8]V8u32) [8]V8u32 {
    // Stage 1: 32-bit interleaves (unpacklo/hi epi32)
    const t0 = @shuffle(u32, r[0], r[1], [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t1 = @shuffle(u32, r[0], r[1], [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t2 = @shuffle(u32, r[2], r[3], [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t3 = @shuffle(u32, r[2], r[3], [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t4 = @shuffle(u32, r[4], r[5], [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t5 = @shuffle(u32, r[4], r[5], [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 });
    const t6 = @shuffle(u32, r[6], r[7], [8]i32{ 0, -1, 1, -2, 4, -5, 5, -6 });
    const t7 = @shuffle(u32, r[6], r[7], [8]i32{ 2, -3, 3, -4, 6, -7, 7, -8 });

    // Stage 2: 64-bit interleaves (unpacklo/hi epi64)
    const p0 = @shuffle(u32, t0, t2, [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 });
    const p1 = @shuffle(u32, t0, t2, [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 });
    const p2 = @shuffle(u32, t1, t3, [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 });
    const p3 = @shuffle(u32, t1, t3, [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 });
    const p4 = @shuffle(u32, t4, t6, [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 });
    const p5 = @shuffle(u32, t4, t6, [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 });
    const p6 = @shuffle(u32, t5, t7, [8]i32{ 0, 1, -1, -2, 4, 5, -5, -6 });
    const p7 = @shuffle(u32, t5, t7, [8]i32{ 2, 3, -3, -4, 6, 7, -7, -8 });

    // Stage 3: 128-bit lane permute across halves
    return .{
        @shuffle(u32, p0, p4, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 }),
        @shuffle(u32, p1, p5, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 }),
        @shuffle(u32, p2, p6, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 }),
        @shuffle(u32, p3, p7, [8]i32{ 0, 1, 2, 3, -1, -2, -3, -4 }),
        @shuffle(u32, p0, p4, [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 }),
        @shuffle(u32, p1, p5, [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 }),
        @shuffle(u32, p2, p6, [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 }),
        @shuffle(u32, p3, p7, [8]i32{ 4, 5, 6, 7, -5, -6, -7, -8 }),
    };
}

fn repackGroup_q4_k(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 144;
    const bb = 1184;
    for (0..nb) |b| {
        const o = dst + b * bb;
        var sm: [8][16]u8 = undefined;

        // 1. Pack d and dmin (32 bytes)
        const pack_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 };
        var w: [8]u32 = undefined;
        inline for (0..8) |r| {
            const xr = rows[r] + b * sb;
            w[r] = @as(*align(1) const u32, @ptrCast(xr)).*;
            sm[r] = quant.scalesK4(xr[4..16]);
        }
        const v_u16: V16u16 = @bitCast(@as(V8u32, w));
        const d_dmin: V16u16 = @shuffle(u16, v_u16, undefined, pack_mask);
        @as(*align(1) V16u16, @ptrCast(o)).* = d_dmin;

        // 2. Pack scales and mins (64 + 64 = 128 bytes)
        inline for (0..8) |j| {
            const sc_col = [8]u8{ sm[0][j], sm[1][j], sm[2][j], sm[3][j], sm[4][j], sm[5][j], sm[6][j], sm[7][j] };
            @as(*align(1) [8]u8, @ptrCast(o + 32 + j * 8)).* = sc_col;
            const mn_col = [8]u8{ sm[0][8 + j], sm[1][8 + j], sm[2][8 + j], sm[3][8 + j], sm[4][8 + j], sm[5][8 + j], sm[6][8 + j], sm[7][8 + j] };
            @as(*align(1) [8]u8, @ptrCast(o + 96 + j * 8)).* = mn_col;
        }

        // 3. Transpose qs (4 chunks of 8x8 u32 = 1024 bytes)
        inline for (0..4) |c| {
            const row_c = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[1] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[2] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[3] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[4] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[5] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[6] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[7] + b * sb + 16 + c * 32),
            };
            const cols = transpose8x8(row_c);
            inline for (0..8) |k| {
                @as(*align(1) V8u32, @ptrCast(o + 160 + (c * 8 + k) * 32)).* = cols[k];
            }
        }
    }
}

fn repackGroup_q5_k(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 176;
    const bb = 1440;
    for (0..nb) |b| {
        const o = dst + b * bb;
        var sm: [8][16]u8 = undefined;

        // 1. Pack d and dmin (32 bytes)
        const pack_mask = [16]i32{ 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15 };
        var w: [8]u32 = undefined;
        inline for (0..8) |r| {
            const xr = rows[r] + b * sb;
            w[r] = @as(*align(1) const u32, @ptrCast(xr)).*;
            sm[r] = quant.scalesK4(xr[4..16]);
        }
        const v_u16: V16u16 = @bitCast(@as(V8u32, w));
        const d_dmin: V16u16 = @shuffle(u16, v_u16, undefined, pack_mask);
        @as(*align(1) V16u16, @ptrCast(o)).* = d_dmin;

        // 2. Pack scales and mins (128 bytes)
        inline for (0..8) |j| {
            const sc_col = [8]u8{ sm[0][j], sm[1][j], sm[2][j], sm[3][j], sm[4][j], sm[5][j], sm[6][j], sm[7][j] };
            @as(*align(1) [8]u8, @ptrCast(o + 32 + j * 8)).* = sc_col;
            const mn_col = [8]u8{ sm[0][8 + j], sm[1][8 + j], sm[2][8 + j], sm[3][8 + j], sm[4][8 + j], sm[5][8 + j], sm[6][8 + j], sm[7][8 + j] };
            @as(*align(1) [8]u8, @ptrCast(o + 96 + j * 8)).* = mn_col;
        }

        // 3. Transpose qh (1 chunk of 8x8 u32 = 256 bytes)
        const row_qh = [8]V8u32{
            loadVec(V8u32, rows[0] + b * sb + 16),
            loadVec(V8u32, rows[1] + b * sb + 16),
            loadVec(V8u32, rows[2] + b * sb + 16),
            loadVec(V8u32, rows[3] + b * sb + 16),
            loadVec(V8u32, rows[4] + b * sb + 16),
            loadVec(V8u32, rows[5] + b * sb + 16),
            loadVec(V8u32, rows[6] + b * sb + 16),
            loadVec(V8u32, rows[7] + b * sb + 16),
        };
        const cols_qh = transpose8x8(row_qh);
        inline for (0..8) |k| {
            @as(*align(1) V8u32, @ptrCast(o + 160 + k * 32)).* = cols_qh[k];
        }

        // 4. Transpose qs (4 chunks of 8x8 u32 = 1024 bytes)
        inline for (0..4) |c| {
            const row_c = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[1] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[2] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[3] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[4] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[5] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[6] + b * sb + 48 + c * 32),
                loadVec(V8u32, rows[7] + b * sb + 48 + c * 32),
            };
            const cols = transpose8x8(row_c);
            inline for (0..8) |k| {
                @as(*align(1) V8u32, @ptrCast(o + 416 + (c * 8 + k) * 32)).* = cols[k];
            }
        }
    }
}

fn repackGroup_q6_k(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 210;
    const bb = 1696;
    for (0..nb) |b| {
        const o = dst + b * bb;

        // 1. Pack d (16 bytes) and zero pad (16 bytes)
        const d_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb + 208)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb + 208)).*,
        };
        @as(*align(1) @Vector(8, u16), @ptrCast(o[0..16])).* = d_vec;
        @memset(o[16..32], 0);

        // 2. Pack scales (16 scales * 8 rows = 128 bytes)
        inline for (0..16) |s| {
            const sc_col = [8]u8{
                (rows[0] + b * sb)[192 + s],
                (rows[1] + b * sb)[192 + s],
                (rows[2] + b * sb)[192 + s],
                (rows[3] + b * sb)[192 + s],
                (rows[4] + b * sb)[192 + s],
                (rows[5] + b * sb)[192 + s],
                (rows[6] + b * sb)[192 + s],
                (rows[7] + b * sb)[192 + s],
            };
            @as(*align(1) [8]u8, @ptrCast(o + 32 + s * 8)).* = sc_col;
        }

        // 3. Transpose {ql_a, ql_b, qh} (2 * 3 = 6 8x8 matrices = 1536 bytes)
        inline for (0..2) |n| {
            const row_qla = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 64 * n),
                loadVec(V8u32, rows[1] + b * sb + 64 * n),
                loadVec(V8u32, rows[2] + b * sb + 64 * n),
                loadVec(V8u32, rows[3] + b * sb + 64 * n),
                loadVec(V8u32, rows[4] + b * sb + 64 * n),
                loadVec(V8u32, rows[5] + b * sb + 64 * n),
                loadVec(V8u32, rows[6] + b * sb + 64 * n),
                loadVec(V8u32, rows[7] + b * sb + 64 * n),
            };
            const cols_qla = transpose8x8(row_qla);

            const row_qlb = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[1] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[2] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[3] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[4] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[5] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[6] + b * sb + 64 * n + 32),
                loadVec(V8u32, rows[7] + b * sb + 64 * n + 32),
            };
            const cols_qlb = transpose8x8(row_qlb);

            const row_qh = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[1] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[2] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[3] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[4] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[5] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[6] + b * sb + 128 + 32 * n),
                loadVec(V8u32, rows[7] + b * sb + 128 + 32 * n),
            };
            const cols_qh = transpose8x8(row_qh);

            inline for (0..8) |k| {
                const base = o + 160 + (n * 8 + k) * 96;
                @as(*align(1) V8u32, @ptrCast(base)).* = cols_qla[k];
                @as(*align(1) V8u32, @ptrCast(base + 32)).* = cols_qlb[k];
                @as(*align(1) V8u32, @ptrCast(base + 64)).* = cols_qh[k];
            }
        }
    }
}

fn repackGroup_q8_0(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 34;
    const bb = 272;
    for (0..nb) |b| {
        const o = dst + b * bb;

        // 1. Pack d (16 bytes)
        const d_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb)).*,
        };
        @as(*align(1) @Vector(8, u16), @ptrCast(o[0..16])).* = d_vec;

        // 2. Transpose qs (8x8 u32 = 256 bytes)
        const row_qs = [8]V8u32{
            loadVec(V8u32, rows[0] + b * sb + 2),
            loadVec(V8u32, rows[1] + b * sb + 2),
            loadVec(V8u32, rows[2] + b * sb + 2),
            loadVec(V8u32, rows[3] + b * sb + 2),
            loadVec(V8u32, rows[4] + b * sb + 2),
            loadVec(V8u32, rows[5] + b * sb + 2),
            loadVec(V8u32, rows[6] + b * sb + 2),
            loadVec(V8u32, rows[7] + b * sb + 2),
        };
        const cols = transpose8x8(row_qs);
        inline for (0..8) |k| {
            @as(*align(1) V8u32, @ptrCast(o + 16 + k * 32)).* = cols[k];
        }
    }
}

fn repackGroup_q4_0(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 18;
    const bb = 144;
    for (0..nb) |b| {
        const o = dst + b * bb;

        // 1. Pack d (16 bytes)
        const d_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb)).*,
        };
        @as(*align(1) @Vector(8, u16), @ptrCast(o[0..16])).* = d_vec;

        // 2. Pack qs (4 groups of 32 bytes = 128 bytes)
        inline for (0..4) |k| {
            const col = V8u32{
                @as(*align(1) const u32, @ptrCast(rows[0] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[1] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[2] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[3] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[4] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[5] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[6] + b * sb + 2 + k * 4)).*,
                @as(*align(1) const u32, @ptrCast(rows[7] + b * sb + 2 + k * 4)).*,
            };
            @as(*align(1) V8u32, @ptrCast(o + 16 + k * 32)).* = col;
        }
    }
}

fn repackGroup_legacy(t: GgmlType, rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const bb = blockBytes(t);
    const sb = t.layout().?.bytes;
    for (0..nb) |b| {
        const o = dst + b * bb;
        for (rows, 0..) |row, r| {
            const x = row + b * sb;
            const has_m = t != .q5_0;
            const has_h = t != .q4_1;
            @memcpy(o[r * 2 ..][0..2], x[0..2]);
            if (has_m) @memcpy(o[16 + r * 2 ..][0..2], x[2..4]);
            const qh_src: usize = if (has_m) 4 else 2;
            const qh_off: usize = if (has_m) 32 else 16;
            const qs_src = qh_src + @as(usize, if (has_h) 4 else 0);
            const qs_off = qh_off + @as(usize, if (has_h) 32 else 0);
            if (has_h) {
                const qh = std.mem.readInt(u32, x[qh_src..][0..4], .little);
                for (0..4) |k| o[qh_off + k * 8 + r] = @truncate(((qh >> @intCast(4 * k)) & 0xf) | ((qh >> @intCast(16 + 4 * k)) & 0xf) << 4);
            }
            for (0..4) |k| @memcpy(o[qs_off + (k * 8 + r) * 4 ..][0..4], x[qs_src + 4 * k ..][0..4]);
        }
    }
}

fn repackGroup_q2_k(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 84;
    const bb = 800;
    for (0..nb) |b| {
        const o = dst + b * bb;
        const d_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb + 80)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb + 80)).*,
        };
        const dmin_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb + 82)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb + 82)).*,
        };
        @as(*align(1) @Vector(8, u16), @ptrCast(o[0..16])).* = d_vec;
        @as(*align(1) @Vector(8, u16), @ptrCast(o[16..32])).* = dmin_vec;

        inline for (0..16) |s| {
            var sc_col: [8]u8 = undefined;
            var mn_col: [8]u8 = undefined;
            inline for (0..8) |r| {
                const raw = (rows[r] + b * sb)[s];
                sc_col[r] = raw & 0x0f;
                mn_col[r] = raw >> 4;
            }
            @as(*align(1) [8]u8, @ptrCast(o + 32 + s * 8)).* = sc_col;
            @as(*align(1) [8]u8, @ptrCast(o + 160 + s * 8)).* = mn_col;
        }

        inline for (0..2) |c| {
            const row_c = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[1] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[2] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[3] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[4] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[5] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[6] + b * sb + 16 + c * 32),
                loadVec(V8u32, rows[7] + b * sb + 16 + c * 32),
            };
            const cols = transpose8x8(row_c);
            inline for (0..8) |k| {
                @as(*align(1) V8u32, @ptrCast(o + 288 + (c * 8 + k) * 32)).* = cols[k];
            }
        }
    }
}

fn repackGroup_q3_k(rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    const sb = 110;
    const bb = 912;
    for (0..nb) |b| {
        const o = dst + b * bb;
        const d_vec = @Vector(8, u16){
            @as(*align(1) const u16, @ptrCast(rows[0] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[1] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[2] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[3] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[4] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[5] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[6] + b * sb + 108)).*,
            @as(*align(1) const u16, @ptrCast(rows[7] + b * sb + 108)).*,
        };
        @as(*align(1) @Vector(8, u16), @ptrCast(o[0..16])).* = d_vec;

        var sc_u: [8][16]u8 = undefined;
        inline for (0..8) |r| sc_u[r] = quant.scalesQ3K(@ptrCast(rows[r] + b * sb + 96));
        inline for (0..16) |s| {
            var sc_col: [8]i8 = undefined;
            inline for (0..8) |r| sc_col[r] = @intCast(@as(i16, sc_u[r][s]) - 32);
            @as(*align(1) [8]i8, @ptrCast(o + 16 + s * 8)).* = sc_col;
        }

        const row_h = [8]V8u32{
            loadVec(V8u32, rows[0] + b * sb),
            loadVec(V8u32, rows[1] + b * sb),
            loadVec(V8u32, rows[2] + b * sb),
            loadVec(V8u32, rows[3] + b * sb),
            loadVec(V8u32, rows[4] + b * sb),
            loadVec(V8u32, rows[5] + b * sb),
            loadVec(V8u32, rows[6] + b * sb),
            loadVec(V8u32, rows[7] + b * sb),
        };
        const cols_h = transpose8x8(row_h);
        inline for (0..8) |k| {
            @as(*align(1) V8u32, @ptrCast(o + 144 + k * 32)).* = cols_h[k];
        }

        inline for (0..2) |c| {
            const row_c = [8]V8u32{
                loadVec(V8u32, rows[0] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[1] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[2] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[3] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[4] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[5] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[6] + b * sb + 32 + c * 32),
                loadVec(V8u32, rows[7] + b * sb + 32 + c * 32),
            };
            const cols = transpose8x8(row_c);
            inline for (0..8) |k| {
                @as(*align(1) V8u32, @ptrCast(o + 400 + (c * 8 + k) * 32)).* = cols[k];
            }
        }
    }
}

/// Interleave 8 source rows (each `nb` blocks of type `t`) into `dst`.
pub fn repackGroup(t: GgmlType, rows: [8][*]const u8, nb: usize, dst: [*]u8) void {
    switch (t) {
        .q2_k => repackGroup_q2_k(rows, nb, dst),
        .q3_k => repackGroup_q3_k(rows, nb, dst),
        .q4_k => repackGroup_q4_k(rows, nb, dst),
        .q5_k => repackGroup_q5_k(rows, nb, dst),
        .q6_k => repackGroup_q6_k(rows, nb, dst),
        .q8_0 => repackGroup_q8_0(rows, nb, dst),
        .q4_0 => repackGroup_q4_0(rows, nb, dst),
        .q4_1, .q5_0, .q5_1 => repackGroup_legacy(t, rows, nb, dst),
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Kernel helpers

inline fn load32(p: [*]const u8) V32u8 {
    return p[0..32].*;
}

/// Broadcast 4 bytes to all 8 lanes (vpbroadcastd from memory).
inline fn bc4(p: [*]const i8) V32i8 {
    const v: @Vector(8, u32) = @splat(@as(*align(1) const u32, @ptrCast(p)).*);
    return @bitCast(v);
}

/// 8 fp16 values -> 8 floats.
inline fn halfs(p: [*]const u8) V8f {
    const h = loadVec(@Vector(8, f16), p);
    return @floatCast(h);
}

const dup_mask: [16]i32 = .{ 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7 };
const pair_mask: [16]i32 = .{ 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15 };

/// 8 per-row bytes -> i16 lanes (r, r) for vpmaddwd against row pair sums.
inline fn dupU8(p: [*]const u8) V16i16 {
    const v: @Vector(8, u8) = p[0..8].*;
    return @intCast(@shuffle(u8, v, undefined, dup_mask));
}

inline fn dupI8(p: [*]const u8) V16i16 {
    const v = loadVec(@Vector(8, i8), p);
    return @intCast(@shuffle(i8, v, undefined, dup_mask));
}

/// Two 8-byte per-row arrays a, b -> i16 lanes (a[r], b[r]).
inline fn pairU8(p: [*]const u8) V16i16 {
    const v: @Vector(16, u8) = p[0..16].*;
    return @intCast(@shuffle(u8, v, undefined, pair_mask));
}

inline fn pairI8(p: [*]const u8) V16i16 {
    const v = loadVec(@Vector(16, i8), p);
    return @intCast(@shuffle(i8, v, undefined, pair_mask));
}

inline fn dupU32(p: [*]const u8) V8i32 {
    const v: @Vector(8, u8) = p[0..8].*;
    return @intCast(v);
}

inline fn dupI32(p: [*]const u8) V8i32 {
    const v = loadVec(@Vector(8, i8), p);
    return @intCast(v);
}

/// a * sign(s): negate where s < 0 (vpsignb; zero lanes are irrelevant here).
inline fn applySign(a: V32i8, s: V32i8) V32i8 {
    if (quant.has_avx2_llvm) {
        const intr_cc: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .{ .x86_64_vectorcall = .{} } else .c;
        const intr = struct {
            extern fn @"llvm.x86.avx2.psign.b"(V32i8, V32i8) callconv(intr_cc) V32i8;
        };
        return intr.@"llvm.x86.avx2.psign.b"(a, s);
    }
    return @select(i8, s < @as(V32i8, @splat(0)), @as(V32i8, @splat(0)) -% a, a);
}

/// One byte per row (8 rows) -> lanes 4r..4r+3 of row r.
inline fn spreadRows(p: [*]const u8) V32u8 {
    const v: @Vector(8, u8) = p[0..8].*;
    return @shuffle(u8, v, undefined, [32]i32{ 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7 });
}

/// Bits of a spreadRows byte holding lane i's 5th bit: low-nibble value i,
/// high-nibble value i.
const h_lo: V32u8 = @bitCast(@as(@Vector(8, u32), @splat(0x08040201)));
const h_hi: V32u8 = @bitCast(@as(@Vector(8, u32), @splat(0x80402010)));

const ones16: V16i16 = @splat(1);
const m4: V32u8 = @splat(0x0f);

/// Hide a constant from the optimizer. Used as a loop bound so LLVM keeps the
/// group loop rolled: fully unrolled, it interleaves token-major, unpacks every
/// weight vector up front and spills them, roughly doubling load traffic.
inline fn hidden(n: usize) usize {
    var v = n;
    std.mem.doNotOptimizeAway(&v);
    return v;
}

/// Bytes ahead of the current block to prefetch. Hardware prefetchers stop at
/// 4 KiB page boundaries; streaming weights at full DRAM bandwidth during
/// generation needs a few KiB of explicit lookahead per thread.
const prefetch_distance = 4096;

/// Prefetch at most 8 cache lines `prefetch_distance` ahead of one block when
/// decoding (`NT == 1`), guarded so we never prefetch past `nb`.
inline fn prefetchBlockAhead(b: usize, nb: usize, blk: [*]const u8, comptime block_bytes: usize) void {
    const dist = comptime @max(1, prefetch_distance / block_bytes);
    if (b + dist >= nb) return;
    const target = blk + dist * block_bytes;
    const total_lines = (block_bytes + 63) / 64;
    const step = comptime @max(1, (total_lines + 7) / 8);
    comptime var l: usize = 0;
    inline while (l < total_lines) : (l += step) {
        @prefetch(target + l * 64, .{});
    }
}
// ---------------------------------------------------------------------------
// Kernels: one 8-row group (nb x8 blocks) against NT activation rows.
// Result lane r is row r.

fn gemvK45(comptime is5: bool, w: [*]const u8, act: [*]const Q8K, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    const BS = if (is5) 1440 else 1184;
    const qs_off = if (is5) 416 else 160;
    const flush_every = if (is5) 4 else 8;
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * BS;
        prefetchBlockAhead(b, nb, blk, BS);
        const y = &act[b];
        var acc: V8i32 = @splat(0);
        inline for (0..4) |c| {
            const mlo: V32u8 = @splat(@as(u8, 1) << @intCast(2 * c));
            const mhi: V32u8 = @splat(@as(u8, 2) << @intCast(2 * c));
            if (quant.has_vnni) {
                var slo: V8i32 = @splat(0);
                var shi: V8i32 = @splat(0);
                inline for (0..8) |k| {
                    const wv = load32(blk + qs_off + (c * 8 + k) * 32);
                    var lo = wv & m4;
                    var hi = wv >> @splat(4);
                    if (is5) {
                        const h = load32(blk + 160 + k * 32);
                        const sixteen: V32u8 = @splat(16);
                        const zero: V32u8 = @splat(0);
                        lo |= @select(u8, (h & mlo) == mlo, sixteen, zero);
                        hi |= @select(u8, (h & mhi) == mhi, sixteen, zero);
                    }
                    slo = quant.dpbusd(slo, lo, bc4(y.qs[64 * c + 4 * k ..].ptr));
                    shi = quant.dpbusd(shi, hi, bc4(y.qs[64 * c + 32 + 4 * k ..].ptr));
                }
                acc += slo * dupU32(blk + 32 + (2 * c) * 8) + shi * dupU32(blk + 32 + (2 * c + 1) * 8);
            } else {
                const scl = dupU8(blk + 32 + (2 * c) * 8);
                const sch = dupU8(blk + 32 + (2 * c + 1) * 8);
                inline for (0..8 / flush_every) |f| {
                    var slo0: V16i16 = @splat(0);
                    var slo1: V16i16 = @splat(0);
                    var shi0: V16i16 = @splat(0);
                    var shi1: V16i16 = @splat(0);
                    inline for (0..flush_every / 2) |pair| {
                        const k0 = f * flush_every + pair * 2;
                        const k1 = k0 + 1;

                        const wv0 = load32(blk + qs_off + (c * 8 + k0) * 32);
                        const wv1 = load32(blk + qs_off + (c * 8 + k1) * 32);
                        var lo0 = wv0 & m4;
                        var hi0 = wv0 >> @splat(4);
                        var lo1 = wv1 & m4;
                        var hi1 = wv1 >> @splat(4);

                        if (is5) {
                            const sixteen: V32u8 = @splat(16);
                            const zero: V32u8 = @splat(0);
                            const h0 = load32(blk + 160 + k0 * 32);
                            const h1 = load32(blk + 160 + k1 * 32);
                            lo0 |= @select(u8, (h0 & mlo) == mlo, sixteen, zero);
                            hi0 |= @select(u8, (h0 & mhi) == mhi, sixteen, zero);
                            lo1 |= @select(u8, (h1 & mlo) == mlo, sixteen, zero);
                            hi1 |= @select(u8, (h1 & mhi) == mhi, sixteen, zero);
                        }

                        slo0 +%= maddubs(lo0, bc4(y.qs[64 * c + 4 * k0 ..].ptr));
                        shi0 +%= maddubs(hi0, bc4(y.qs[64 * c + 32 + 4 * k0 ..].ptr));
                        slo1 +%= maddubs(lo1, bc4(y.qs[64 * c + 4 * k1 ..].ptr));
                        shi1 +%= maddubs(hi1, bc4(y.qs[64 * c + 32 + 4 * k1 ..].ptr));
                    }
                    const slo = slo0 +% slo1;
                    const shi = shi0 +% shi1;
                    acc += maddwd(slo, scl) + maddwd(shi, sch);
                }
            }
        }
        var mm: V8i32 = @splat(0);
        inline for (0..4) |p| {
            const mp = pairU8(blk + 96 + 2 * p * 8);
            mm += maddwd(mp, @bitCast(bc4(@ptrCast(&y.bsums32[2 * p]))));
        }
        const d8 = halfs(blk);
        const dmin8 = halfs(blk + 16);
        const yd: V8f = @splat(y.d);
        out = @mulAdd(V8f, d8 * yd, toF(acc), out);
        out = @mulAdd(V8f, -dmin8 * yd, toF(mm), out);
    }
    return out;
}

fn gemmK45(comptime is5: bool, comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    const BS = if (is5) 1440 else 1184;
    const qs_off = if (is5) 416 else 160;
    // Q4 values (<=15) allow 8 i16 accumulations per lane, Q5 (<=31) only 4.
    const flush_every = if (quant.has_vnni) 8 else if (is5) 4 else 8;
    var out: [NT]V8f = @splat(@splat(0));
    const n_chunks = hidden(4);
    const n_k = hidden(flush_every);
    for (0..nb) |b| {
        const blk = w + b * BS;
        var acc: [NT]V8i32 = @splat(@splat(0));
        var c: usize = 0;
        while (c < n_chunks) : (c += 1) {
            // Q5: bit 2c of qh is the 5th bit of the low nibbles, 2c+1 of the high.
            const mlo: V32u8 = @splat(@as(u8, 1) << @intCast(2 * c));
            const mhi: V32u8 = @splat(@as(u8, 2) << @intCast(2 * c));
            if (quant.has_vnni) {
                const scl = dupU32(blk + 32 + (2 * c) * 8);
                const sch = dupU32(blk + 32 + (2 * c + 1) * 8);
                var slo: [NT]V8i32 = @splat(@splat(0));
                var shi: [NT]V8i32 = @splat(@splat(0));
                var kk: usize = 0;
                while (kk < n_k) : (kk += 1) {
                    const wv = load32(blk + qs_off + (c * 8 + kk) * 32);
                    var lo = wv & m4;
                    var hi = wv >> @splat(4);
                    if (is5) {
                        const h = load32(blk + 160 + kk * 32);
                        const sixteen: V32u8 = @splat(16);
                        const zero: V32u8 = @splat(0);
                        lo |= @select(u8, (h & mlo) == mlo, sixteen, zero);
                        hi |= @select(u8, (h & mhi) == mhi, sixteen, zero);
                    }
                    inline for (0..NT) |t| {
                        const y = &acts[t][b];
                        slo[t] = quant.dpbusd(slo[t], lo, bc4(y.qs[64 * c + 4 * kk ..].ptr));
                        shi[t] = quant.dpbusd(shi[t], hi, bc4(y.qs[64 * c + 32 + 4 * kk ..].ptr));
                    }
                }
                inline for (0..NT) |t| acc[t] += slo[t] * scl + shi[t] * sch;
            } else {
                const scl = dupU8(blk + 32 + (2 * c) * 8);
                const sch = dupU8(blk + 32 + (2 * c + 1) * 8);
                inline for (0..8 / flush_every) |f| {
                    var slo: [NT]V16i16 = @splat(@splat(0));
                    var shi: [NT]V16i16 = @splat(@splat(0));
                    var kk: usize = 0;
                    while (kk < n_k) : (kk += 1) {
                        const k = f * flush_every + kk;
                        const wv = load32(blk + qs_off + (c * 8 + k) * 32);
                        var lo = wv & m4;
                        var hi = wv >> @splat(4);
                        if (is5) {
                            const h = load32(blk + 160 + k * 32);
                            const sixteen: V32u8 = @splat(16);
                            const zero: V32u8 = @splat(0);
                            lo |= @select(u8, (h & mlo) == mlo, sixteen, zero);
                            hi |= @select(u8, (h & mhi) == mhi, sixteen, zero);
                        }
                        inline for (0..NT) |t| {
                            const y = &acts[t][b];
                            slo[t] +%= maddubs(lo, bc4(y.qs[64 * c + 4 * k ..].ptr));
                            shi[t] +%= maddubs(hi, bc4(y.qs[64 * c + 32 + 4 * k ..].ptr));
                        }
                    }
                    inline for (0..NT) |t| acc[t] += maddwd(slo[t], scl) + maddwd(shi[t], sch);
                }
            }
        }
        // mins: sum_j mn[j][r] * bsums32[j], two sub-blocks per vpmaddwd
        var mm: [NT]V8i32 = @splat(@splat(0));
        inline for (0..4) |p| {
            const mp = pairU8(blk + 96 + 2 * p * 8);
            inline for (0..NT) |t| mm[t] += maddwd(mp, @bitCast(bc4(@ptrCast(&acts[t][b].bsums32[2 * p]))));
        }
        const d8 = halfs(blk);
        const dmin8 = halfs(blk + 16);
        inline for (0..NT) |t| {
            const yd: V8f = @splat(acts[t][b].d);
            out[t] = @mulAdd(V8f, d8 * yd, toF(acc[t]), out[t]);
            out[t] = @mulAdd(V8f, -dmin8 * yd, toF(mm[t]), out[t]);
        }
    }
    return out;
}

/// 6-bit value for output block m (0..3) of one 4-element group.
inline fn q6(comptime m: usize, la: V32u8, lb: V32u8, h: V32u8) V32u8 {
    const m30: V32u8 = @splat(0x30);
    return switch (m) {
        0 => (la & m4) | ((h & @as(V32u8, @splat(3))) << @splat(4)),
        1 => (lb & m4) | ((h << @splat(2)) & m30),
        2 => (la >> @splat(4)) | (h & m30),
        3 => (lb >> @splat(4)) | ((h >> @splat(2)) & m30),
        else => unreachable,
    };
}

fn gemvQ6K(w: [*]const u8, act: [*]const Q8K, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * 1696;
        prefetchBlockAhead(b, nb, blk, 1696);
        const y = &act[b];
        var acc: V8i32 = @splat(0);
        inline for (0..8) |p| {
            const sp = pairI8(blk + 32 + 2 * p * 8);
            acc -%= maddwd(sp, @bitCast(bc4(@ptrCast(&y.bsums[2 * p])))) << @splat(5);
        }
        inline for (0..2) |n| {
            inline for (0..2) |kh| {
                if (quant.has_vnni) {
                    var p32: [4]V8i32 = @splat(@splat(0));
                    inline for (0..2) |kp| {
                        const k = kh * 4 + 2 * kp;
                        const b0 = blk + 160 + (n * 8 + k) * 96;
                        const la0 = load32(b0);
                        const lb0 = load32(b0 + 32);
                        const h0 = load32(b0 + 64);
                        const la1 = load32(b0 + 96);
                        const lb1 = load32(b0 + 128);
                        const h1 = load32(b0 + 160);
                        inline for (0..4) |m| {
                            const a = y.qs[128 * n + 32 * m + 4 * k ..];
                            p32[m] = quant.dpbusd(p32[m], q6(m, la0, lb0, h0), bc4(a.ptr));
                            p32[m] = quant.dpbusd(p32[m], q6(m, la1, lb1, h1), bc4(a.ptr + 4));
                        }
                    }
                    inline for (0..4) |m| acc += p32[m] * dupI32(blk + 32 + (8 * n + 2 * m + kh) * 8);
                } else {
                    var sc: [4]V16i16 = undefined;
                    inline for (0..4) |m| sc[m] = dupI8(blk + 32 + (8 * n + 2 * m + kh) * 8);
                    inline for (0..2) |kp| {
                        const k = kh * 4 + 2 * kp;
                        const b0 = blk + 160 + (n * 8 + k) * 96;
                        const la0 = load32(b0);
                        const lb0 = load32(b0 + 32);
                        const h0 = load32(b0 + 64);
                        const la1 = load32(b0 + 96);
                        const lb1 = load32(b0 + 128);
                        const h1 = load32(b0 + 160);
                        inline for (0..4) |m| {
                            const q0 = q6(m, la0, lb0, h0);
                            const q1 = q6(m, la1, lb1, h1);
                            const a = y.qs[128 * n + 32 * m + 4 * k ..];
                            acc += maddwd(maddubs(q0, bc4(a.ptr)) +% maddubs(q1, bc4(a.ptr + 4)), sc[m]);
                        }
                    }
                }
            }
        }
        const d8 = halfs(blk);
        out = @mulAdd(V8f, d8 * @as(V8f, @splat(y.d)), toF(acc), out);
    }
    return out;
}

fn gemmQ6K(comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    var out: [NT]V8f = @splat(@splat(0));
    const n_half = hidden(2);
    const n_pairs = hidden(2);
    for (0..nb) |b| {
        const blk = w + b * 1696;
        var acc: [NT]V8i32 = @splat(@splat(0));
        // Stored values are q+32: subtract 32 * sum_s sc[s][r] * bsums[s].
        inline for (0..8) |p| {
            const sp = pairI8(blk + 32 + 2 * p * 8);
            inline for (0..NT) |t| acc[t] -%= maddwd(sp, @bitCast(bc4(@ptrCast(&acts[t][b].bsums[2 * p])))) << @splat(5);
        }
        var n: usize = 0;
        while (n < n_half) : (n += 1) {
            inline for (0..2) |kh| {
                // Split m=(0,2) using la and m=(1,3) using lb so fewer weight
                // and scale vectors stay live concurrently on 16-register AVX2.
                if (quant.has_vnni) {
                    var p0: [NT]V8i32 = @splat(@splat(0));
                    var p2: [NT]V8i32 = @splat(@splat(0));
                    var kp: usize = 0;
                    while (kp < n_pairs) : (kp += 1) {
                        const k = kh * 4 + 2 * kp;
                        const b0 = blk + 160 + (n * 8 + k) * 96;
                        const la0 = load32(b0);
                        const h0 = load32(b0 + 64);
                        const la1 = load32(b0 + 96);
                        const h1 = load32(b0 + 160);
                        const q0_0 = q6(0, la0, la0, h0);
                        const q0_1 = q6(0, la1, la1, h1);
                        const q2_0 = q6(2, la0, la0, h0);
                        const q2_1 = q6(2, la1, la1, h1);
                        inline for (0..NT) |t| {
                            const a0 = acts[t][b].qs[128 * n + 4 * k ..];
                            const a2 = acts[t][b].qs[128 * n + 64 + 4 * k ..];
                            p0[t] = quant.dpbusd(p0[t], q0_0, bc4(a0.ptr));
                            p0[t] = quant.dpbusd(p0[t], q0_1, bc4(a0.ptr + 4));
                            p2[t] = quant.dpbusd(p2[t], q2_0, bc4(a2.ptr));
                            p2[t] = quant.dpbusd(p2[t], q2_1, bc4(a2.ptr + 4));
                        }
                    }
                    const sc0 = dupI32(blk + 32 + (8 * n + 0 + kh) * 8);
                    const sc2 = dupI32(blk + 32 + (8 * n + 4 + kh) * 8);
                    inline for (0..NT) |t| acc[t] += p0[t] * sc0 + p2[t] * sc2;

                    var p1: [NT]V8i32 = @splat(@splat(0));
                    var p3: [NT]V8i32 = @splat(@splat(0));
                    kp = 0;
                    while (kp < n_pairs) : (kp += 1) {
                        const k = kh * 4 + 2 * kp;
                        const b0 = blk + 160 + (n * 8 + k) * 96;
                        const lb0 = load32(b0 + 32);
                        const h0 = load32(b0 + 64);
                        const lb1 = load32(b0 + 128);
                        const h1 = load32(b0 + 160);
                        const q1_0 = q6(1, lb0, lb0, h0);
                        const q1_1 = q6(1, lb1, lb1, h1);
                        const q3_0 = q6(3, lb0, lb0, h0);
                        const q3_1 = q6(3, lb1, lb1, h1);
                        inline for (0..NT) |t| {
                            const a1 = acts[t][b].qs[128 * n + 32 + 4 * k ..];
                            const a3 = acts[t][b].qs[128 * n + 96 + 4 * k ..];
                            p1[t] = quant.dpbusd(p1[t], q1_0, bc4(a1.ptr));
                            p1[t] = quant.dpbusd(p1[t], q1_1, bc4(a1.ptr + 4));
                            p3[t] = quant.dpbusd(p3[t], q3_0, bc4(a3.ptr));
                            p3[t] = quant.dpbusd(p3[t], q3_1, bc4(a3.ptr + 4));
                        }
                    }
                    const sc1 = dupI32(blk + 32 + (8 * n + 2 + kh) * 8);
                    const sc3 = dupI32(blk + 32 + (8 * n + 6 + kh) * 8);
                    inline for (0..NT) |t| acc[t] += p1[t] * sc1 + p3[t] * sc3;
                } else {
                    var kp: usize = 0;
                    while (kp < n_pairs) : (kp += 1) {
                        const k = kh * 4 + 2 * kp;
                        const b0 = blk + 160 + (n * 8 + k) * 96;
                        const la0 = load32(b0);
                        const h0 = load32(b0 + 64);
                        const la1 = load32(b0 + 96);
                        const h1 = load32(b0 + 160);
                        const sc0 = dupI8(blk + 32 + (8 * n + 0 + kh) * 8);
                        const sc2 = dupI8(blk + 32 + (8 * n + 4 + kh) * 8);
                        const q0_0 = q6(0, la0, la0, h0);
                        const q0_1 = q6(0, la1, la1, h1);
                        const q2_0 = q6(2, la0, la0, h0);
                        const q2_1 = q6(2, la1, la1, h1);
                        inline for (0..NT) |t| {
                            const a0 = acts[t][b].qs[128 * n + 4 * k ..];
                            const a2 = acts[t][b].qs[128 * n + 64 + 4 * k ..];
                            acc[t] += maddwd(maddubs(q0_0, bc4(a0.ptr)) +% maddubs(q0_1, bc4(a0.ptr + 4)), sc0);
                            acc[t] += maddwd(maddubs(q2_0, bc4(a2.ptr)) +% maddubs(q2_1, bc4(a2.ptr + 4)), sc2);
                        }
                        const lb0 = load32(b0 + 32);
                        const lb1 = load32(b0 + 128);
                        const sc1 = dupI8(blk + 32 + (8 * n + 2 + kh) * 8);
                        const sc3 = dupI8(blk + 32 + (8 * n + 6 + kh) * 8);
                        const q1_0 = q6(1, lb0, lb0, h0);
                        const q1_1 = q6(1, lb1, lb1, h1);
                        const q3_0 = q6(3, lb0, lb0, h0);
                        const q3_1 = q6(3, lb1, lb1, h1);
                        inline for (0..NT) |t| {
                            const a1 = acts[t][b].qs[128 * n + 32 + 4 * k ..];
                            const a3 = acts[t][b].qs[128 * n + 96 + 4 * k ..];
                            acc[t] += maddwd(maddubs(q1_0, bc4(a1.ptr)) +% maddubs(q1_1, bc4(a1.ptr + 4)), sc1);
                            acc[t] += maddwd(maddubs(q3_0, bc4(a3.ptr)) +% maddubs(q3_1, bc4(a3.ptr + 4)), sc3);
                        }
                    }
                }
            }
        }
        const d8 = halfs(blk);
        inline for (0..NT) |t| out[t] = @mulAdd(V8f, d8 * @as(V8f, @splat(acts[t][b].d)), toF(acc[t]), out[t]);
    }
    return out;
}

fn gemvQ2K(w: [*]const u8, act: [*]const Q8K, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    const m2: V32u8 = @splat(3);
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * 800;
        prefetchBlockAhead(b, nb, blk, 800);
        const y = &act[b];
        var acc: V8i32 = @splat(0);
        inline for (0..2) |c| {
            inline for (0..2) |kh| {
                if (quant.has_vnni) {
                    var s32: [4]V8i32 = @splat(@splat(0));
                    inline for (0..4) |kk| {
                        const k = kh * 4 + kk;
                        const wv = load32(blk + 288 + (c * 8 + k) * 32);
                        inline for (0..4) |j| {
                            const q = (wv >> @splat(@as(u3, @intCast(j * 2)))) & m2;
                            const idx = c * 4 + j;
                            s32[j] = quant.dpbusd(s32[j], q, bc4(y.qs[32 * idx + 4 * k ..].ptr));
                        }
                    }
                    inline for (0..4) |j| {
                        const idx = c * 4 + j;
                        acc += s32[j] * dupU32(blk + 32 + (2 * idx + kh) * 8);
                    }
                } else {
                    var s16: [4]V16i16 = @splat(@splat(0));
                    inline for (0..4) |kk| {
                        const k = kh * 4 + kk;
                        const wv = load32(blk + 288 + (c * 8 + k) * 32);
                        inline for (0..4) |j| {
                            const q = (wv >> @splat(@as(u3, @intCast(j * 2)))) & m2;
                            const idx = c * 4 + j;
                            s16[j] +%= maddubs(q, bc4(y.qs[32 * idx + 4 * k ..].ptr));
                        }
                    }
                    inline for (0..4) |j| {
                        const idx = c * 4 + j;
                        acc += maddwd(s16[j], dupU8(blk + 32 + (2 * idx + kh) * 8));
                    }
                }
            }
        }
        var mm: V8i32 = @splat(0);
        inline for (0..8) |p| {
            const mp = pairU8(blk + 160 + 2 * p * 8);
            mm += maddwd(mp, @bitCast(bc4(@ptrCast(&y.bsums[2 * p]))));
        }
        const d8 = halfs(blk);
        const dmin8 = halfs(blk + 16);
        const yd: V8f = @splat(y.d);
        out = @mulAdd(V8f, d8 * yd, toF(acc), out);
        out = @mulAdd(V8f, -dmin8 * yd, toF(mm), out);
    }
    return out;
}

fn gemmQ2K(comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    const m2: V32u8 = @splat(3);
    var out: [NT]V8f = @splat(@splat(0));
    const n_chunks = hidden(2);
    for (0..nb) |b| {
        const blk = w + b * 800;
        var acc: [NT]V8i32 = @splat(@splat(0));
        var c: usize = 0;
        while (c < n_chunks) : (c += 1) {
            inline for (0..2) |kh| {
                inline for (0..4) |j| {
                    const idx = c * 4 + j;
                    if (quant.has_vnni) {
                        var s32: [NT]V8i32 = @splat(@splat(0));
                        inline for (0..4) |kk| {
                            const k = kh * 4 + kk;
                            const wv = load32(blk + 288 + (c * 8 + k) * 32);
                            const q = (wv >> @splat(@as(u3, @intCast(j * 2)))) & m2;
                            inline for (0..NT) |t| s32[t] = quant.dpbusd(s32[t], q, bc4(acts[t][b].qs[32 * idx + 4 * k ..].ptr));
                        }
                        const sc = dupU32(blk + 32 + (2 * idx + kh) * 8);
                        inline for (0..NT) |t| acc[t] += s32[t] * sc;
                    } else {
                        var s16: [NT]V16i16 = @splat(@splat(0));
                        inline for (0..4) |kk| {
                            const k = kh * 4 + kk;
                            const wv = load32(blk + 288 + (c * 8 + k) * 32);
                            const q = (wv >> @splat(@as(u3, @intCast(j * 2)))) & m2;
                            inline for (0..NT) |t| s16[t] +%= maddubs(q, bc4(acts[t][b].qs[32 * idx + 4 * k ..].ptr));
                        }
                        const sc = dupU8(blk + 32 + (2 * idx + kh) * 8);
                        inline for (0..NT) |t| acc[t] += maddwd(s16[t], sc);
                    }
                }
            }
        }
        var mm: [NT]V8i32 = @splat(@splat(0));
        inline for (0..8) |p| {
            const mp = pairU8(blk + 160 + 2 * p * 8);
            inline for (0..NT) |t| mm[t] += maddwd(mp, @bitCast(bc4(@ptrCast(&acts[t][b].bsums[2 * p]))));
        }
        const d8 = halfs(blk);
        const dmin8 = halfs(blk + 16);
        inline for (0..NT) |t| {
            const yd: V8f = @splat(acts[t][b].d);
            out[t] = @mulAdd(V8f, d8 * yd, toF(acc[t]), out[t]);
            out[t] = @mulAdd(V8f, -dmin8 * yd, toF(mm[t]), out[t]);
        }
    }
    return out;
}

fn gemvQ3K(w: [*]const u8, act: [*]const Q8K, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    const m2: V32u8 = @splat(3);
    const four: V32u8 = @splat(4);
    const zero_v: V32u8 = @splat(0);
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * 912;
        prefetchBlockAhead(b, nb, blk, 912);
        const y = &act[b];
        var acc: V8i32 = @splat(0);
        inline for (0..8) |p| {
            const sp = pairI8(blk + 16 + 2 * p * 8);
            acc -%= maddwd(sp, @bitCast(bc4(@ptrCast(&y.bsums[2 * p])))) << @splat(2);
        }
        inline for (0..2) |c| {
            inline for (0..2) |kh| {
                if (quant.has_vnni) {
                    var s32: [4]V8i32 = @splat(@splat(0));
                    inline for (0..4) |kk| {
                        const k = kh * 4 + kk;
                        const hm = load32(blk + 144 + k * 32);
                        const wv = load32(blk + 400 + (c * 8 + k) * 32);
                        inline for (0..4) |j| {
                            const idx = c * 4 + j;
                            const m_bit: V32u8 = @splat(@as(u8, 1) << @intCast(idx));
                            const q = ((wv >> @splat(@as(u3, @intCast(j * 2)))) & m2) | @select(u8, (hm & m_bit) != zero_v, four, zero_v);
                            s32[j] = quant.dpbusd(s32[j], q, bc4(y.qs[32 * idx + 4 * k ..].ptr));
                        }
                    }
                    inline for (0..4) |j| {
                        const idx = c * 4 + j;
                        acc += s32[j] * dupI32(blk + 16 + (2 * idx + kh) * 8);
                    }
                } else {
                    var s16: [4]V16i16 = @splat(@splat(0));
                    inline for (0..4) |kk| {
                        const k = kh * 4 + kk;
                        const hm = load32(blk + 144 + k * 32);
                        const wv = load32(blk + 400 + (c * 8 + k) * 32);
                        inline for (0..4) |j| {
                            const idx = c * 4 + j;
                            const m_bit: V32u8 = @splat(@as(u8, 1) << @intCast(idx));
                            const q = ((wv >> @splat(@as(u3, @intCast(j * 2)))) & m2) | @select(u8, (hm & m_bit) != zero_v, four, zero_v);
                            s16[j] +%= maddubs(q, bc4(y.qs[32 * idx + 4 * k ..].ptr));
                        }
                    }
                    inline for (0..4) |j| {
                        const idx = c * 4 + j;
                        acc += maddwd(s16[j], dupI8(blk + 16 + (2 * idx + kh) * 8));
                    }
                }
            }
        }
        const d8 = halfs(blk);
        out = @mulAdd(V8f, d8 * @as(V8f, @splat(y.d)), toF(acc), out);
    }
    return out;
}

fn gemmQ3K(comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8K, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    const m2: V32u8 = @splat(3);
    const four: V32u8 = @splat(4);
    const zero_v: V32u8 = @splat(0);
    var out: [NT]V8f = @splat(@splat(0));
    const n_chunks = hidden(2);
    for (0..nb) |b| {
        const blk = w + b * 912;
        var acc: [NT]V8i32 = @splat(@splat(0));
        inline for (0..8) |p| {
            const sp = pairI8(blk + 16 + 2 * p * 8);
            inline for (0..NT) |t| acc[t] -%= maddwd(sp, @bitCast(bc4(@ptrCast(&acts[t][b].bsums[2 * p])))) << @splat(2);
        }
        var c: usize = 0;
        while (c < n_chunks) : (c += 1) {
            inline for (0..2) |kh| {
                inline for (0..4) |j| {
                    const idx = c * 4 + j;
                    const m_bit: V32u8 = @splat(@as(u8, 1) << @intCast(idx));
                    if (quant.has_vnni) {
                        var s32: [NT]V8i32 = @splat(@splat(0));
                        inline for (0..4) |kk| {
                            const k = kh * 4 + kk;
                            const hm = load32(blk + 144 + k * 32);
                            const wv = load32(blk + 400 + (c * 8 + k) * 32);
                            const q = ((wv >> @splat(@as(u3, @intCast(j * 2)))) & m2) | @select(u8, (hm & m_bit) != zero_v, four, zero_v);
                            inline for (0..NT) |t| s32[t] = quant.dpbusd(s32[t], q, bc4(acts[t][b].qs[32 * idx + 4 * k ..].ptr));
                        }
                        const sc = dupI32(blk + 16 + (2 * idx + kh) * 8);
                        inline for (0..NT) |t| acc[t] += s32[t] * sc;
                    } else {
                        var s16: [NT]V16i16 = @splat(@splat(0));
                        inline for (0..4) |kk| {
                            const k = kh * 4 + kk;
                            const hm = load32(blk + 144 + k * 32);
                            const wv = load32(blk + 400 + (c * 8 + k) * 32);
                            const q = ((wv >> @splat(@as(u3, @intCast(j * 2)))) & m2) | @select(u8, (hm & m_bit) != zero_v, four, zero_v);
                            inline for (0..NT) |t| s16[t] +%= maddubs(q, bc4(acts[t][b].qs[32 * idx + 4 * k ..].ptr));
                        }
                        const sc = dupI8(blk + 16 + (2 * idx + kh) * 8);
                        inline for (0..NT) |t| acc[t] += maddwd(s16[t], sc);
                    }
                }
            }
        }
        const d8 = halfs(blk);
        inline for (0..NT) |t| out[t] = @mulAdd(V8f, d8 * @as(V8f, @splat(acts[t][b].d)), toF(acc[t]), out[t]);
    }
    return out;
}

/// Q4_0, Q4_1, Q5_0, Q5_1: 32-value blocks, one scale per row, plus a min
/// (Q4_1, Q5_1) or a zero point of 8 / 16 folded into the scale.
fn gemvLegacy(comptime t: GgmlType, w: [*]const u8, act: [*]const Q8B, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    const has_m = t == .q4_1 or t == .q5_1;
    const has_h = t == .q5_0 or t == .q5_1;
    const BS = comptime blockBytes(t);
    const qh_off = if (has_m) 32 else 16;
    const qs_off = qh_off + if (has_h) 32 else 0;
    const sixteen: V32u8 = @splat(0x10);
    const zero: V32u8 = @splat(0);
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * BS;
        prefetchBlockAhead(b, nb, blk, BS);
        const y = &act[b];
        var s: V16i16 = @splat(0);
        var acc: V8i32 = @splat(0);
        inline for (0..2) |pair| {
            var sp: V16i16 = @splat(0);
            inline for (0..2) |sub| {
                const k = pair * 2 + sub;
                const wv = load32(blk + qs_off + k * 32);
                var lo = wv & m4;
                var hi = wv >> @splat(4);
                if (has_h) {
                    const hb = spreadRows(blk + qh_off + k * 8);
                    lo |= @select(u8, (hb & h_lo) == h_lo, sixteen, zero);
                    hi |= @select(u8, (hb & h_hi) == h_hi, sixteen, zero);
                }
                if (quant.has_vnni) {
                    acc = quant.dpbusd(acc, lo, bc4(y.qs[4 * k ..].ptr));
                    acc = quant.dpbusd(acc, hi, bc4(y.qs[16 + 4 * k ..].ptr));
                } else {
                    const p = maddubs(lo, bc4(y.qs[4 * k ..].ptr)) +% maddubs(hi, bc4(y.qs[16 + 4 * k ..].ptr));
                    if (has_h) sp +%= p else s +%= p;
                }
            }
            if (!quant.has_vnni and has_h) acc += maddwd(sp, ones16);
        }
        const d8 = halfs(blk);
        const c8: V8f = if (has_m) halfs(blk + 16) else d8 * @as(V8f, @splat(if (has_h) -16 else -8));
        const ints = if (quant.has_vnni or has_h) acc else maddwd(s, ones16);
        out = @mulAdd(V8f, d8 * @as(V8f, @splat(y.d)), toF(ints), out);
        out = @mulAdd(V8f, c8, @splat(y.s), out);
    }
    return out;
}

fn gemmLegacy(comptime t: GgmlType, comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8B, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    const has_m = t == .q4_1 or t == .q5_1;
    const has_h = t == .q5_0 or t == .q5_1;
    const BS = comptime blockBytes(t);
    const qh_off = if (has_m) 32 else 16;
    const qs_off = qh_off + if (has_h) 32 else 0;
    const sixteen: V32u8 = @splat(0x10);
    const zero: V32u8 = @splat(0);
    var out: [NT]V8f = @splat(@splat(0));
    const n_pairs = hidden(2);
    for (0..nb) |b| {
        const blk = w + b * BS;
        var s: [NT]V16i16 = @splat(@splat(0));
        var acc: [NT]V8i32 = @splat(@splat(0));
        var pair: usize = 0;
        while (pair < n_pairs) : (pair += 1) {
            var sp: [NT]V16i16 = @splat(@splat(0));
            inline for (0..2) |sub| {
                const k = pair * 2 + sub;
                const wv = load32(blk + qs_off + k * 32);
                var lo = wv & m4;
                var hi = wv >> @splat(4);
                if (has_h) {
                    const hb = spreadRows(blk + qh_off + k * 8);
                    lo |= @select(u8, (hb & h_lo) == h_lo, sixteen, zero);
                    hi |= @select(u8, (hb & h_hi) == h_hi, sixteen, zero);
                }
                inline for (0..NT) |tk| {
                    const y = &acts[tk][b];
                    if (quant.has_vnni) {
                        acc[tk] = quant.dpbusd(acc[tk], lo, bc4(y.qs[4 * k ..].ptr));
                        acc[tk] = quant.dpbusd(acc[tk], hi, bc4(y.qs[16 + 4 * k ..].ptr));
                    } else {
                        const p = maddubs(lo, bc4(y.qs[4 * k ..].ptr)) +% maddubs(hi, bc4(y.qs[16 + 4 * k ..].ptr));
                        if (has_h) sp[tk] +%= p else s[tk] +%= p;
                    }
                }
            }
            if (!quant.has_vnni and has_h) {
                inline for (0..NT) |tk| acc[tk] += maddwd(sp[tk], ones16);
            }
        }
        const d8 = halfs(blk);
        // Offset per unit of activation sum: the min, or the zero point times d.
        const c8: V8f = if (has_m) halfs(blk + 16) else d8 * @as(V8f, @splat(if (has_h) -16 else -8));
        inline for (0..NT) |tk| {
            const y = &acts[tk][b];
            const ints = if (quant.has_vnni or has_h) acc[tk] else maddwd(s[tk], ones16);
            out[tk] = @mulAdd(V8f, d8 * @as(V8f, @splat(y.d)), toF(ints), out[tk]);
            out[tk] = @mulAdd(V8f, c8, @splat(y.s), out[tk]);
        }
    }
    return out;
}

fn gemvQ8_0(w: [*]const u8, act: [*]const Q8B, nb: usize) V8f {
    @setEvalBranchQuota(100_000);
    var out: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * 272;
        prefetchBlockAhead(b, nb, blk, 272);
        const y = &act[b];
        var acc: V8i32 = @splat(0);
        inline for (0..8) |k| {
            const wv: V32i8 = @bitCast(load32(blk + 16 + k * 32));
            const aw: V32u8 = @abs(wv);
            const sa = applySign(bc4(y.qs[4 * k ..].ptr), wv);
            acc = if (quant.has_vnni) quant.dpbusd(acc, aw, sa) else acc + maddwd(maddubs(aw, sa), ones16);
        }
        const d8 = halfs(blk);
        out = @mulAdd(V8f, d8 * @as(V8f, @splat(y.d)), toF(acc), out);
    }
    return out;
}

fn gemmQ8_0(comptime NT: usize, w: [*]const u8, acts: [NT][*]const Q8B, nb: usize) [NT]V8f {
    @setEvalBranchQuota(100_000);
    var out: [NT]V8f = @splat(@splat(0));
    const n_k = hidden(8);
    for (0..nb) |b| {
        const blk = w + b * 272;
        var acc: [NT]V8i32 = @splat(@splat(0));
        var k: usize = 0;
        while (k < n_k) : (k += 1) {
            const wv: V32i8 = @bitCast(load32(blk + 16 + k * 32));
            const aw: V32u8 = @abs(wv);
            inline for (0..NT) |t| {
                const sa = applySign(bc4(acts[t][b].qs[4 * k ..].ptr), wv);
                acc[t] = if (quant.has_vnni) quant.dpbusd(acc[t], aw, sa) else acc[t] + maddwd(maddubs(aw, sa), ones16);
            }
        }
        const d8 = halfs(blk);
        inline for (0..NT) |t| out[t] = @mulAdd(V8f, d8 * @as(V8f, @splat(acts[t][b].d)), toF(acc[t]), out[t]);
    }
    return out;
}

inline fn castActs(comptime T: type, comptime NT: usize, acts: [NT][*]const u8) [NT][*]const T {
    var r: [NT][*]const T = undefined;
    inline for (0..NT) |k| r[k] = @ptrCast(@alignCast(acts[k]));
    return r;
}

/// 8 rows (one repacked group of `cols` elements) x NT activation rows.
pub inline fn gemm(comptime t: GgmlType, comptime NT: usize, group: [*]const u8, acts: [NT][*]const u8, cols: usize) [NT]V8f {
    if (NT == 1) {
        const v = switch (t) {
            .q2_k => gemvQ2K(group, @ptrCast(@alignCast(acts[0])), cols / 256),
            .q3_k => gemvQ3K(group, @ptrCast(@alignCast(acts[0])), cols / 256),
            .q4_k => gemvK45(false, group, @ptrCast(@alignCast(acts[0])), cols / 256),
            .q5_k => gemvK45(true, group, @ptrCast(@alignCast(acts[0])), cols / 256),
            .q6_k => gemvQ6K(group, @ptrCast(@alignCast(acts[0])), cols / 256),
            .q4_0, .q4_1, .q5_0, .q5_1 => gemvLegacy(t, group, @ptrCast(@alignCast(acts[0])), cols / 32),
            .q8_0 => gemvQ8_0(group, @ptrCast(@alignCast(acts[0])), cols / 32),
            else => unreachable,
        };
        return .{v};
    }
    return switch (t) {
        .q2_k => gemmQ2K(NT, group, castActs(Q8K, NT, acts), cols / 256),
        .q3_k => gemmQ3K(NT, group, castActs(Q8K, NT, acts), cols / 256),
        .q4_k => gemmK45(false, NT, group, castActs(Q8K, NT, acts), cols / 256),
        .q5_k => gemmK45(true, NT, group, castActs(Q8K, NT, acts), cols / 256),
        .q6_k => gemmQ6K(NT, group, castActs(Q8K, NT, acts), cols / 256),
        .q4_0, .q4_1, .q5_0, .q5_1 => gemmLegacy(t, NT, group, castActs(Q8B, NT, acts), cols / 32),
        .q8_0 => gemmQ8_0(NT, group, castActs(Q8B, NT, acts), cols / 32),
        else => unreachable,
    };
}

// ---------------------------------------------------------------------------
// 2-bit coarse copy of lm_head for vocab pruning
//
// Every weight becomes c * beta with c in {-3,-1,1,3}: Lloyd-Max thresholds
// for a Gaussian (0 and +-0.98 sigma) and a least-squares beta per row. Scoring
// all dimensions this coarsely ranks the true argmax far better than an exact
// dot over a quarter of them: over 3500 teacher-forced positions on
// Llama-3.2-1B and Qwen3-4B the winner's group never ranked below 249 (the
// fine pass takes 512), while the first-25%-of-dims score missed the argmax
// at 4-14% of positions.
//
// Per 8-row group and 32 dims: two 32-byte vectors, lane r holding row r.
// Byte j of a lane packs dims 4k+j (k = 0..3, 2 bits at shift 2k) of one
// 16-dim half, so shifting by 2k lines four consecutive dims up with a
// broadcast 4-byte activation slice. The 8 row scales (f32) follow the blocks.

/// Bytes of one 8-row group of `cols` elements in the coarse layout.
pub fn coarseGroupBytes(cols: usize) usize {
    return cols / 32 * 64 + 32;
}

/// Quantize 8 rows of equal length (a multiple of 32) into the coarse layout.
pub fn packCoarse(rows: [8][]const f32, dst: [*]u8) void {
    const cols = rows[0].len;
    std.debug.assert(cols > 0 and cols % 32 == 0);
    for (rows) |row| std.debug.assert(row.len == cols);
    const codes = dst[0 .. cols / 32 * 64];
    @memset(codes, 0);
    var scales: [8]f32 = undefined;
    for (rows, 0..) |row, r| {
        var ss: f64 = 0;
        for (row) |w| ss += @as(f64, w) * w;
        const t: f32 = @floatCast(0.9816 * @sqrt(ss / @as(f64, @floatFromInt(cols))));
        var wc: f64 = 0;
        var cc: f64 = 0;
        for (row, 0..) |w, d| {
            // Stored as u = (c + 3) / 2.
            const u: u8 = if (w < -t) 0 else if (w < 0) 1 else if (w < t) 2 else 3;
            const c: f64 = @floatFromInt(@as(i32, u) * 2 - 3);
            wc += c * w;
            cc += c * c;
            const e = d % 16;
            codes[d / 32 * 64 + (d % 32) / 16 * 32 + r * 4 + e % 4] |= u << @as(u3, @intCast(2 * (e / 4)));
        }
        scales[r] = if (cc > 0) @floatCast(wc / cc) else 0;
    }
    @memcpy(dst[codes.len..][0..32], std.mem.asBytes(&scales));
}

/// Coarse scores beta_r * sum_d c_rd * x_d of one group against a Q8B row;
/// `sum_s` is the sum of the row's per-block `s`.
pub fn coarseScores(w: [*]const u8, act: [*]const Q8B, nb: usize, sum_s: f32) V8f {
    const m2: V32u8 = @splat(3);
    var acc: V8f = @splat(0);
    for (0..nb) |b| {
        const blk = w + b * 64;
        prefetchBlockAhead(b, nb, blk, 64);
        const y = &act[b];
        if (quant.has_vnni) {
            var s32: V8i32 = @splat(0);
            inline for (0..2) |h| {
                const v = load32(blk + h * 32);
                inline for (0..4) |k| {
                    const u = (v >> @splat(2 * k)) & m2;
                    s32 = quant.dpbusd(s32, u, bc4(y.qs[16 * h + 4 * k ..].ptr));
                }
            }
            acc = @mulAdd(V8f, @splat(y.d), toF(s32), acc);
        } else {
            // u <= 3: eight vpmaddubsw pair sums stay below 8 * 762 in i16.
            var s: V16i16 = @splat(0);
            inline for (0..2) |h| {
                const v = load32(blk + h * 32);
                inline for (0..4) |k| {
                    const u = (v >> @splat(2 * k)) & m2;
                    s +%= maddubs(u, bc4(y.qs[16 * h + 4 * k ..].ptr));
                }
            }
            acc = @mulAdd(V8f, @splat(y.d), toF(maddwd(s, ones16)), acc);
        }
    }
    // sum c*x = 2 * sum u*x - 3 * sum x.
    const beta = loadVec(V8f, w + nb * 64);
    return beta * (acc * @as(V8f, @splat(2)) - @as(V8f, @splat(3 * sum_s)));
}

// ---------------------------------------------------------------------------

fn checkType(comptime t: GgmlType) !void {
    const cols = 512;
    const l = t.layout().?;
    const rb = cols / l.block * l.bytes;
    var prng = std.Random.DefaultPrng.init(@backingInt(t) + 17);
    const r = prng.random();
    var src: [8 * (512 / 32) * 34]u8 align(32) = undefined; // >= 8 * rb for every type
    r.bytes(src[0 .. 8 * rb]);
    for (0..8 * cols / l.block) |b| {
        const blk = src[b * l.bytes ..][0..l.bytes];
        const put = struct {
            fn f(p: []u8, v: f32) void {
                std.mem.writeInt(u16, p[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.f;
        switch (t) {
            .q4_0, .q5_0, .q8_0 => put(blk[0..2], 0.01 + r.float(f32) * 0.05),
            .q4_1, .q5_1 => {
                put(blk[0..2], 0.01 + r.float(f32) * 0.05);
                put(blk[2..4], 0.01 + r.float(f32) * 0.05);
            },
            .q2_k => {
                put(blk[80..82], 0.01 + r.float(f32) * 0.05);
                put(blk[82..84], 0.01 + r.float(f32) * 0.05);
            },
            .q3_k => put(blk[108..110], 0.01 + r.float(f32) * 0.05),
            .q4_k, .q5_k => {
                put(blk[0..2], 0.01 + r.float(f32) * 0.05);
                put(blk[2..4], 0.01 + r.float(f32) * 0.05);
            },
            .q6_k => put(blk[208..210], 0.01 + r.float(f32) * 0.05),
            else => unreachable,
        }
    }
    var rows: [8][*]const u8 = undefined;
    for (&rows, 0..) |*p, i| p.* = src[i * rb ..].ptr;
    var dst: [8 * (512 / 256) * 1696]u8 align(32) = undefined;
    repackGroup(t, rows, cols / l.block, &dst);

    const NT = 3;
    const kind = quant.actKind(t);
    var ak: [NT][cols / 256]Q8K = undefined;
    var ab: [NT][cols / 32]Q8B = undefined;
    var acts: [NT][*]const u8 = undefined;
    for (0..NT) |k| {
        var x: [cols]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32);
        quant.quantizeQ8K(&x, &ak[k]);
        quant.quantizeQ8B(&x, &ab[k]);
        acts[k] = if (kind == .q8k) @ptrCast(&ak[k]) else @ptrCast(&ab[k]);
    }
    const got = gemm(t, NT, &dst, acts, cols);
    const got1 = gemm(t, 1, &dst, acts[1..2].*, cols);
    for (0..NT) |k| {
        const g: [8]f32 = got[k];
        const g1: [8]f32 = got1[0];
        for (0..8) |row| {
            const want = quant.dot(t, rows[row], acts[k], cols);
            const tol = 1e-3 * @max(1.0, @abs(want));
            if (@abs(g[row] - want) > tol or (k == 1 and @abs(g1[row] - want) > tol)) {
                std.debug.print("{s} tok {d} row {d}: got {d} want {d}\n", .{ @tagName(t), k, row, g[row], want });
                return error.KernelMismatch;
            }
        }
    }
}

test "x8 kernels match per-row kernels" {
    inline for (.{ GgmlType.q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q2_k, .q3_k, .q4_k, .q5_k, .q6_k }) |t| try checkType(t);
}

test "2-bit coarse scores match the decoded weights" {
    const cols = 256;
    var prng = std.Random.DefaultPrng.init(7);
    const r = prng.random();
    var rows_f: [8][cols]f32 = undefined;
    var rows: [8][]const f32 = undefined;
    for (&rows_f, 0..) |*row, i| {
        const scale = 0.02 + 0.01 * @as(f32, @floatFromInt(i));
        for (row) |*v| v.* = r.floatNorm(f32) * scale;
        rows[i] = row;
    }
    var buf: [coarseGroupBytes(cols)]u8 align(32) = undefined;
    packCoarse(rows, &buf);

    var x: [cols]f32 = undefined;
    for (&x) |*v| v.* = r.floatNorm(f32);
    var act: [cols / 32]Q8B = undefined;
    quant.quantizeQ8B(&x, &act);
    var sum_s: f32 = 0;
    for (act) |a| sum_s += a.s;
    const got: [8]f32 = coarseScores(&buf, &act, cols / 32, sum_s);

    // Independent decode of the documented layout.
    const beta: [8]f32 = @bitCast(buf[cols / 32 * 64 ..][0..32].*);
    for (0..8) |row| {
        var want: f64 = 0;
        var err2: f64 = 0;
        var norm2: f64 = 0;
        for (0..cols) |d| {
            const e = d % 16;
            const byte = buf[d / 32 * 64 + (d % 32) / 16 * 32 + row * 4 + e % 4];
            const u = (byte >> @as(u3, @intCast(2 * (e / 4)))) & 3;
            const wq = beta[row] * @as(f32, @floatFromInt(@as(i32, u) * 2 - 3));
            const blk = act[d / 32];
            want += wq * blk.d * @as(f32, @floatFromInt(blk.qs[d % 32]));
            const diff = wq - rows_f[row][d];
            err2 += diff * diff;
            norm2 += rows_f[row][d] * rows_f[row][d];
        }
        try std.testing.expectApproxEqAbs(want, got[row], 1e-3 * @max(1.0, @abs(want)));
        // 2-bit Lloyd-Max keeps a Gaussian row within ~0.34 relative L2 error.
        try std.testing.expect(@sqrt(err2 / norm2) < 0.4);
    }
}
