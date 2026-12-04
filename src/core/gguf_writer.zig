//! Streaming GGUF v3 writer and raw metadata scanner.
//!
//! Preserves exact bit-for-bit GGUF KV entries from a mapped source file while
//! allowing targeted overrides/additions and writing streaming quantized tensors.

const std = @import("std");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

pub const KvValue = union(enum) {
    u32: u32,
    i32: i32,
    f32: f32,
    boolean: bool,
    string: []const u8,
};

pub const KvOverride = struct {
    key: []const u8,
    val: KvValue,
};

pub const RawKvEntry = struct {
    key: []const u8,
    raw: []const u8,
};

pub const TensorSpec = struct {
    name: []const u8,
    dims: [4]u64,
    n_dims: u32,
    typ: gguf.GgmlType,
    nbytes: usize,
};

const ScanCursor = struct {
    buf: []const u8,
    pos: usize = 0,

    fn int(c: *ScanCursor, comptime T: type) !T {
        const sz = @sizeOf(T);
        if (c.pos + sz > c.buf.len) return error.InvalidGguf;
        const v = std.mem.readInt(T, c.buf[c.pos..][0..sz], .little);
        c.pos += sz;
        return v;
    }

    fn bytes(c: *ScanCursor, n: usize) ![]const u8 {
        if (n > c.buf.len - c.pos) return error.InvalidGguf;
        const s = c.buf[c.pos..][0..n];
        c.pos += n;
        return s;
    }

    fn string(c: *ScanCursor) ![]const u8 {
        const n = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;
        return c.bytes(n);
    }

    fn skipValue(c: *ScanCursor, vt: gguf.ValueType) !void {
        switch (vt) {
            .u8, .i8, .bool => _ = try c.bytes(1),
            .u16, .i16 => _ = try c.bytes(2),
            .u32, .i32, .f32 => _ = try c.bytes(4),
            .u64, .i64, .f64 => _ = try c.bytes(8),
            .string => _ = try c.string(),
            .array => {
                const et: gguf.ValueType = @fromBackingInt(@intCast(try c.int(u32)));
                const n = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;
                switch (et) {
                    .u8, .i8, .bool => _ = try c.bytes(n),
                    .u16, .i16 => _ = try c.bytes(std.math.mul(usize, n, 2) catch return error.InvalidGguf),
                    .u32, .i32, .f32 => _ = try c.bytes(std.math.mul(usize, n, 4) catch return error.InvalidGguf),
                    .u64, .i64, .f64 => _ = try c.bytes(std.math.mul(usize, n, 8) catch return error.InvalidGguf),
                    .string => {
                        if (n > (c.buf.len - c.pos) / 8) return error.InvalidGguf;
                        for (0..n) |_| _ = try c.string();
                    },
                    else => return error.UnsupportedGgufArray,
                }
            },
            _ => return error.InvalidGguf,
        }
    }
};

/// Scan all raw serialized KV entries from a mapped GGUF buffer.
pub fn scanRawKvs(gpa: Allocator, map: []const u8) ![]RawKvEntry {
    var c: ScanCursor = .{ .buf = map };
    if (!std.mem.eql(u8, try c.bytes(4), "GGUF")) return error.NotGguf;
    const version = try c.int(u32);
    if (version < 2) return error.UnsupportedGgufVersion;
    _ = try c.int(u64); // n_tensors
    const n_kv = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;
    if (n_kv > (c.buf.len - c.pos) / 12) return error.InvalidGguf;

    const entries = try gpa.alloc(RawKvEntry, n_kv);
    errdefer gpa.free(entries);
    for (entries) |*e| {
        const start = c.pos;
        const key = try c.string();
        const vt: gguf.ValueType = @fromBackingInt(@intCast(try c.int(u32)));
        try c.skipValue(vt);
        e.* = .{ .key = key, .raw = map[start..c.pos] };
    }
    return entries;
}

pub const Writer = struct {
    fn writeString(w: *std.Io.Writer, s: []const u8, written: *usize) !void {
        try w.writeInt(u64, @intCast(s.len), .little);
        try w.writeAll(s);
        written.* += 8 + s.len;
    }

    fn writeZeros(w: *std.Io.Writer, n: usize, written: *usize) !void {
        const zeros: [64]u8 = @splat(0);
        var rem = n;
        while (rem > 0) {
            const take = @min(rem, zeros.len);
            try w.writeAll(zeros[0..take]);
            rem -= take;
        }
        written.* += n;
    }

    fn hasOverride(overrides: []const KvOverride, key: []const u8) bool {
        for (overrides) |ov| {
            if (std.mem.eql(u8, ov.key, key)) return true;
        }
        return false;
    }

    pub fn writeHeaderAndTable(
        w: *std.Io.Writer,
        raw_kvs: []const RawKvEntry,
        overrides: []const KvOverride,
        tensors: []const TensorSpec,
        alignment: usize,
    ) !void {
        std.debug.assert(alignment > 0 and std.math.isPowerOfTwo(alignment));

        var n_kept: usize = 0;
        for (raw_kvs) |kv| {
            if (!hasOverride(overrides, kv.key)) n_kept += 1;
        }

        var written: usize = 0;
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, @intCast(tensors.len), .little);
        try w.writeInt(u64, @intCast(n_kept + overrides.len), .little);
        written += 24;

        for (raw_kvs) |kv| {
            if (hasOverride(overrides, kv.key)) continue;
            try w.writeAll(kv.raw);
            written += kv.raw.len;
        }

        for (overrides) |ov| {
            try writeString(w, ov.key, &written);
            switch (ov.val) {
                .u32 => |v| {
                    try w.writeInt(u32, @backingInt(gguf.ValueType.u32), .little);
                    try w.writeInt(u32, v, .little);
                    written += 8;
                },
                .i32 => |v| {
                    try w.writeInt(u32, @backingInt(gguf.ValueType.i32), .little);
                    try w.writeInt(i32, v, .little);
                    written += 8;
                },
                .f32 => |v| {
                    try w.writeInt(u32, @backingInt(gguf.ValueType.f32), .little);
                    try w.writeInt(u32, @bitCast(v), .little);
                    written += 8;
                },
                .boolean => |v| {
                    try w.writeInt(u32, @backingInt(gguf.ValueType.bool), .little);
                    try w.writeByte(@intFromBool(v));
                    written += 5;
                },
                .string => |v| {
                    try w.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
                    written += 4;
                    try writeString(w, v, &written);
                },
            }
        }

        var cur_offset: u64 = 0;
        for (tensors) |t| {
            cur_offset = std.mem.alignForward(u64, cur_offset, alignment);
            try writeString(w, t.name, &written);
            try w.writeInt(u32, t.n_dims, .little);
            written += 4;
            for (0..t.n_dims) |d| {
                try w.writeInt(u64, t.dims[d], .little);
                written += 8;
            }
            try w.writeInt(u32, @backingInt(t.typ), .little);
            try w.writeInt(u64, cur_offset, .little);
            written += 12;
            cur_offset += @intCast(t.nbytes);
        }

        const aligned = std.mem.alignForward(usize, written, alignment);
        if (aligned > written) try writeZeros(w, aligned - written, &written);
    }

    pub fn writePaddedTensor(w: *std.Io.Writer, bytes: []const u8, alignment: usize) !void {
        try w.writeAll(bytes);
        try finishTensorPadding(w, bytes.len, alignment);
    }

    pub fn finishTensorPadding(w: *std.Io.Writer, nbytes: usize, alignment: usize) !void {
        const rem = nbytes & (alignment - 1);
        if (rem != 0) {
            var dummy: usize = 0;
            try writeZeros(w, alignment - rem, &dummy);
        }
    }
};

test "gguf_writer roundtrip preserves raw KVs, overrides, and tensor bytes" {
    const gpa = std.testing.allocator;
    var src_buf: [2048]u8 align(std.heap.page_size_min) = undefined;
    var sw: std.Io.Writer = .fixed(&src_buf);

    try sw.writeAll("GGUF");
    try sw.writeInt(u32, 3, .little);
    try sw.writeInt(u64, 2, .little); // n_tensors
    try sw.writeInt(u64, 5, .little); // n_kv

    // KV 0: string
    const writeStr = struct {
        fn call(w: *std.Io.Writer, s: []const u8) !void {
            try w.writeInt(u64, @intCast(s.len), .little);
            try w.writeAll(s);
        }
    }.call;

    try writeStr(&sw, "general.architecture");
    try sw.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
    try writeStr(&sw, "llama");

    // KV 1: u32 (will be overridden)
    try writeStr(&sw, "general.file_type");
    try sw.writeInt(u32, @backingInt(gguf.ValueType.u32), .little);
    try sw.writeInt(u32, 1, .little);

    // KV 2: f32
    try writeStr(&sw, "llama.rope.freq_base");
    try sw.writeInt(u32, @backingInt(gguf.ValueType.f32), .little);
    try sw.writeInt(u32, @bitCast(@as(f32, 10000.0)), .little);

    // KV 3: bool
    try writeStr(&sw, "tokenizer.ggml.add_bos_token");
    try sw.writeInt(u32, @backingInt(gguf.ValueType.bool), .little);
    try sw.writeByte(1);

    // KV 4: array(string)
    try writeStr(&sw, "tokenizer.ggml.tokens");
    try sw.writeInt(u32, @backingInt(gguf.ValueType.array), .little);
    try sw.writeInt(u32, @backingInt(gguf.ValueType.string), .little);
    try sw.writeInt(u64, 2, .little);
    try writeStr(&sw, "<unk>");
    try writeStr(&sw, "hello");

    // 2 tensors: 4 f32 (16B) and 8 f32 (32B)
    try writeStr(&sw, "t0");
    try sw.writeInt(u32, 1, .little);
    try sw.writeInt(u64, 4, .little);
    try sw.writeInt(u32, @backingInt(gguf.GgmlType.f32), .little);
    try sw.writeInt(u64, 0, .little);

    try writeStr(&sw, "t1");
    try sw.writeInt(u32, 2, .little);
    try sw.writeInt(u64, 4, .little);
    try sw.writeInt(u64, 2, .little);
    try sw.writeInt(u32, @backingInt(gguf.GgmlType.f32), .little);
    try sw.writeInt(u64, 32, .little);

    while (sw.end % 32 != 0) try sw.writeByte(0);
    const t0_data: [16]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    const t1_data: [32]u8 = @splat(0xaa);
    try sw.writeAll(&t0_data);
    while (sw.end % 32 != 0) try sw.writeByte(0);
    try sw.writeAll(&t1_data);

    const src_bytes: []align(std.heap.page_size_min) const u8 = src_buf[0..sw.end];
    const raw_kvs = try scanRawKvs(gpa, src_bytes);
    defer gpa.free(raw_kvs);
    try std.testing.expectEqual(@as(usize, 5), raw_kvs.len);

    var dst_buf: [2048]u8 align(std.heap.page_size_min) = undefined;
    var dw: std.Io.Writer = .fixed(&dst_buf);
    const overrides = [_]KvOverride{
        .{ .key = "general.file_type", .val = .{ .u32 = 15 } },
        .{ .key = "zinfer.quantizer", .val = .{ .string = "pmm-fwht" } },
    };
    const specs = [_]TensorSpec{
        .{ .name = "t0", .dims = .{ 4, 1, 1, 1 }, .n_dims = 1, .typ = .f32, .nbytes = 16 },
        .{ .name = "t1", .dims = .{ 4, 2, 1, 1 }, .n_dims = 2, .typ = .f32, .nbytes = 32 },
    };
    try Writer.writeHeaderAndTable(&dw, raw_kvs, &overrides, &specs, 32);
    try Writer.writePaddedTensor(&dw, &t0_data, 32);
    try Writer.writePaddedTensor(&dw, &t1_data, 32);

    var parsed: gguf.File = .{ .map = dst_buf[0..dw.end] };
    defer parsed.deinitTables(gpa);
    try parsed.parse(gpa);

    try std.testing.expectEqualStrings("llama", parsed.getString("general.architecture").?);
    try std.testing.expectEqual(@as(u64, 15), parsed.getUint("general.file_type").?);
    try std.testing.expectEqualStrings("pmm-fwht", parsed.getString("zinfer.quantizer").?);
    try std.testing.expectApproxEqAbs(@as(f64, 10000.0), parsed.getFloat("llama.rope.freq_base").?, 1e-6);
    try std.testing.expectEqual(true, parsed.getBool("tokenizer.ggml.add_bos_token").?);
    var sit = parsed.getArray("tokenizer.ggml.tokens").?.strings().?;
    try std.testing.expectEqualStrings("<unk>", sit.next().?);
    try std.testing.expectEqualStrings("hello", sit.next().?);

    const pt0 = parsed.tensors.get("t0").?;
    const pt1 = parsed.tensors.get("t1").?;
    try std.testing.expectEqualSlices(u8, &t0_data, pt0.data);
    try std.testing.expectEqualSlices(u8, &t1_data, pt1.data);
}
