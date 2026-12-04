//! Comptime-gated tensor tracing hooks for layer-by-layer numerical debugging.
//!
//! When built with `-Dtrace=false` (default), `enabled` is `false` at comptime,
//! so `emit` compiles to zero instructions in ReleaseFast.

const std = @import("std");
const build_options = @import("build_options");

pub const enabled: bool = build_options.trace;

pub const Filter = union(enum) {
    off,
    all,
    layer: usize,

    pub fn parse(s: []const u8) error{InvalidTraceFilter}!Filter {
        if (std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "none")) return .off;
        if (std.mem.eql(u8, s, "all")) return .all;
        const idx = std.fmt.parseInt(usize, s, 10) catch return error.InvalidTraceFilter;
        return .{ .layer = idx };
    }

    pub fn matches(f: Filter, layer: ?usize) bool {
        return switch (f) {
            .off => false,
            .all => true,
            .layer => |target| if (layer) |l| l == target else true,
        };
    }
};

pub const Stats = struct {
    len: usize,
    min: f32,
    max: f32,
    l2: f64,
    nan_count: usize,
    inf_count: usize,
    hash: u64,
    head: [4]f32,
    head_len: usize,
};

pub fn computeStats(data: []const f32) Stats {
    var min_v: f32 = 0.0;
    var max_v: f32 = 0.0;
    var seen_finite = false;
    var sum_sq: f64 = 0.0;
    var nan_count: usize = 0;
    var inf_count: usize = 0;
    var hash: u64 = 0xcbf29ce484222325;
    const fnv_prime: u64 = 0x100000001b3;

    var head: [4]f32 = .{ 0.0, 0.0, 0.0, 0.0 };
    const head_len = @min(data.len, 4);

    for (data, 0..) |v, i| {
        if (i < head_len) head[i] = v;
        if (std.math.isNan(v)) {
            nan_count += 1;
        } else if (std.math.isInf(v)) {
            inf_count += 1;
        } else {
            if (!seen_finite) {
                min_v = v;
                max_v = v;
                seen_finite = true;
            } else {
                if (v < min_v) min_v = v;
                if (v > max_v) max_v = v;
            }
            const vf: f64 = @floatCast(v);
            sum_sq += vf * vf;
        }
        // Canonicalize -0.0 to +0.0 so signed zero does not perturb tensor hashes.
        const bits: u32 = if (v == 0.0) 0 else @bitCast(v);
        inline for (0..4) |b| {
            hash ^= @as(u64, @as(u8, @truncate(bits >> @intCast(b * 8))));
            hash *%= fnv_prime;
        }
    }

    return .{
        .len = data.len,
        .min = min_v,
        .max = max_v,
        .l2 = @sqrt(sum_sq),
        .nan_count = nan_count,
        .inf_count = inf_count,
        .hash = hash,
        .head = head,
        .head_len = head_len,
    };
}

pub inline fn emit(filter: Filter, layer: ?usize, stage: []const u8, pos: usize, nt: usize, data: []const f32) void {
    if (!enabled) return;
    if (!filter.matches(layer)) return;

    const st = computeStats(data);
    var tag_buf: [16]u8 = undefined;
    const tag = if (layer) |l|
        std.fmt.bufPrint(&tag_buf, "L{d:0>2}", .{l}) catch "L??"
    else
        "L--";

    std.debug.print(
        "[trace {s} pos={d} nt={d} {s}] n={d} min={d:.5} max={d:.5} l2={d:.5} nan={d} inf={d} hash={x:0>16} head=[",
        .{ tag, pos, nt, stage, st.len, st.min, st.max, st.l2, st.nan_count, st.inf_count, st.hash },
    );
    for (0..st.head_len) |i| {
        if (i > 0) std.debug.print(", ", .{});
        std.debug.print("{d:.5}", .{st.head[i]});
    }
    std.debug.print("]\n", .{});
}

test "Filter.parse and Filter.matches handle off, all, layer, and invalid" {
    try std.testing.expectEqual(Filter.off, try Filter.parse("off"));
    try std.testing.expectEqual(Filter.off, try Filter.parse("none"));
    try std.testing.expectEqual(Filter.all, try Filter.parse("all"));
    try std.testing.expectEqual(Filter{ .layer = 0 }, try Filter.parse("0"));
    try std.testing.expectEqual(Filter{ .layer = 17 }, try Filter.parse("17"));
    try std.testing.expectError(error.InvalidTraceFilter, Filter.parse(""));
    try std.testing.expectError(error.InvalidTraceFilter, Filter.parse("-1"));
    try std.testing.expectError(error.InvalidTraceFilter, Filter.parse("abc"));

    const f_off: Filter = .off;
    const f_all: Filter = .all;
    try std.testing.expect(!f_off.matches(null));
    try std.testing.expect(!f_off.matches(0));
    try std.testing.expect(f_all.matches(null));
    try std.testing.expect(f_all.matches(5));

    const f3: Filter = .{ .layer = 3 };
    try std.testing.expect(f3.matches(null));
    try std.testing.expect(f3.matches(3));
    try std.testing.expect(!f3.matches(2));
}

test "computeStats handles normal, empty, NaN/Inf, and signed-zero hash stability" {
    const empty = computeStats(&.{});
    try std.testing.expectEqual(@as(usize, 0), empty.len);
    try std.testing.expectEqual(@as(f32, 0.0), empty.min);
    try std.testing.expectEqual(@as(f32, 0.0), empty.max);
    try std.testing.expectEqual(@as(f64, 0.0), empty.l2);
    try std.testing.expectEqual(@as(usize, 0), empty.head_len);

    const normal = computeStats(&.{ -2.0, 0.0, 3.0, 6.0, 1.0 });
    try std.testing.expectEqual(@as(usize, 5), normal.len);
    try std.testing.expectEqual(@as(f32, -2.0), normal.min);
    try std.testing.expectEqual(@as(f32, 6.0), normal.max);
    try std.testing.expectApproxEqAbs(@as(f64, @sqrt(50.0)), normal.l2, 1e-12);
    try std.testing.expectEqual(@as(usize, 0), normal.nan_count);
    try std.testing.expectEqual(@as(usize, 0), normal.inf_count);
    try std.testing.expectEqual(@as(usize, 4), normal.head_len);
    try std.testing.expectEqual(@as(f32, -2.0), normal.head[0]);
    try std.testing.expectEqual(@as(f32, 6.0), normal.head[3]);

    const mixed = computeStats(&.{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), 4.0 });
    try std.testing.expectEqual(@as(usize, 1), mixed.nan_count);
    try std.testing.expectEqual(@as(usize, 2), mixed.inf_count);
    try std.testing.expectEqual(@as(f32, 4.0), mixed.min);
    try std.testing.expectEqual(@as(f32, 4.0), mixed.max);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), mixed.l2, 1e-12);

    const only_nonfinite = computeStats(&.{ std.math.nan(f32), std.math.inf(f32) });
    try std.testing.expectEqual(@as(f32, 0.0), only_nonfinite.min);
    try std.testing.expectEqual(@as(f32, 0.0), only_nonfinite.max);
    try std.testing.expectEqual(@as(f64, 0.0), only_nonfinite.l2);

    const pos_zero = computeStats(&.{ 0.0, 1.5 });
    const neg_zero = computeStats(&.{ -0.0, 1.5 });
    try std.testing.expectEqual(pos_zero.hash, neg_zero.hash);
}
