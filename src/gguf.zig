//! Zero-copy GGUF reader. The file is memory-mapped; metadata strings and
//! tensor data are slices into the mapping.
const std = @import("std");
const platform = @import("platform.zig");

pub const GgmlType = enum(u32) {
    f32 = 0,
    f16 = 1,
    q4_0 = 2,
    q4_1 = 3,
    q5_0 = 6,
    q5_1 = 7,
    q8_0 = 8,
    q8_1 = 9,
    q2_k = 10,
    q3_k = 11,
    q4_k = 12,
    q5_k = 13,
    q6_k = 14,
    q8_k = 15,
    bf16 = 30,
    _,

    /// Elements per block and bytes per block; null for unsupported types.
    pub fn layout(t: GgmlType) ?struct { block: usize, bytes: usize } {
        return switch (t) {
            .f32 => .{ .block = 1, .bytes = 4 },
            .f16, .bf16 => .{ .block = 1, .bytes = 2 },
            .q4_0 => .{ .block = 32, .bytes = 18 },
            .q4_1 => .{ .block = 32, .bytes = 20 },
            .q5_0 => .{ .block = 32, .bytes = 22 },
            .q5_1 => .{ .block = 32, .bytes = 24 },
            .q8_0 => .{ .block = 32, .bytes = 34 },
            .q2_k => .{ .block = 256, .bytes = 84 },
            .q3_k => .{ .block = 256, .bytes = 110 },
            .q4_k => .{ .block = 256, .bytes = 144 },
            .q5_k => .{ .block = 256, .bytes = 176 },
            .q6_k => .{ .block = 256, .bytes = 210 },
            else => null,
        };
    }

    pub fn rowBytes(t: GgmlType, n: usize) ?usize {
        const l = t.layout() orelse return null;
        if (n % l.block != 0) return null;
        return std.math.mul(usize, n / l.block, l.bytes) catch null;
    }
};

pub const ValueType = enum(u32) {
    u8 = 0,
    i8 = 1,
    u16 = 2,
    i16 = 3,
    u32 = 4,
    i32 = 5,
    f32 = 6,
    bool = 7,
    string = 8,
    array = 9,
    u64 = 10,
    i64 = 11,
    f64 = 12,
    _,

    fn fixedSize(t: ValueType) ?usize {
        return switch (t) {
            .u8, .i8, .bool => 1,
            .u16, .i16 => 2,
            .u32, .i32, .f32 => 4,
            .u64, .i64, .f64 => 8,
            else => null,
        };
    }
};

pub const Array = struct {
    elem: ValueType,
    len: usize,
    /// Raw element bytes (for strings: length-prefixed sequence).
    data: []const u8,

    pub fn strings(a: Array) ?StringIter {
        if (a.elem != .string) return null;
        return .{ .data = a.data };
    }

    pub fn item(a: Array, comptime T: type, i: usize) T {
        const sz = @sizeOf(T);
        return std.mem.readInt(T, a.data[i * sz ..][0..sz], .little);
    }

    pub fn f32At(a: Array, i: usize) f32 {
        return @bitCast(a.item(u32, i));
    }
};

pub const StringIter = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn next(it: *StringIter) ?[]const u8 {
        if (it.pos > it.data.len or it.data.len - it.pos < 8) return null;
        const raw_n = std.mem.readInt(u64, it.data[it.pos..][0..8], .little);
        const n = std.math.cast(usize, raw_n) orelse return null;
        if (n > it.data.len - it.pos - 8) return null;
        const s = it.data[it.pos + 8 ..][0..n];
        it.pos += 8 + n;
        return s;
    }
};

pub const Value = union(enum) {
    int: i64,
    uint: u64,
    float: f64,
    boolean: bool,
    string: []const u8,
    array: Array,
};

pub const TensorInfo = struct {
    name: []const u8,
    dims: [4]u64,
    n_dims: u32,
    typ: GgmlType,
    offset: u64,
    data: []const u8 = &.{},

    /// Element count; null if the product overflows u64 (malformed file).
    pub fn nelems(t: TensorInfo) ?u64 {
        var n: u64 = 1;
        for (t.dims[0..t.n_dims]) |d| n = std.math.mul(u64, n, d) catch return null;
        return n;
    }
};

pub const File = struct {
    map: []align(std.heap.page_size_min) const u8,
    kv: std.StringHashMapUnmanaged(Value) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    data_offset: usize = 0,
    version: u32 = 0,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !File {
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const size = std.math.cast(usize, try file.length(io)) orelse return error.InvalidGguf;
        if (size < 24) return error.InvalidGguf;
        const map = try platform.mapFileReadOnly(file.handle, size);
        errdefer platform.unmapFile(map);
        var self: File = .{ .map = map };
        errdefer self.deinitTables(gpa);
        try self.parse(gpa);
        return self;
    }

    pub fn deinitTables(self: *File, gpa: std.mem.Allocator) void {
        self.kv.deinit(gpa);
        self.tensors.deinit(gpa);
    }

    pub fn deinit(self: *File, gpa: std.mem.Allocator) void {
        self.deinitTables(gpa);
        platform.unmapFile(self.map);
    }

    const Cursor = struct {
        buf: []const u8,
        pos: usize = 0,

        fn int(c: *Cursor, comptime T: type) !T {
            const sz = @sizeOf(T);
            if (c.pos + sz > c.buf.len) return error.InvalidGguf;
            const v = std.mem.readInt(T, c.buf[c.pos..][0..sz], .little);
            c.pos += sz;
            return v;
        }

        fn bytes(c: *Cursor, n: usize) ![]const u8 {
            if (n > c.buf.len - c.pos) return error.InvalidGguf;
            const s = c.buf[c.pos..][0..n];
            c.pos += n;
            return s;
        }

        fn string(c: *Cursor) ![]const u8 {
            return c.bytes(std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf);
        }

        fn value(c: *Cursor, t: ValueType) !Value {
            return switch (t) {
                .u8 => .{ .uint = try c.int(u8) },
                .u16 => .{ .uint = try c.int(u16) },
                .u32 => .{ .uint = try c.int(u32) },
                .u64 => .{ .uint = try c.int(u64) },
                .i8 => .{ .int = try c.int(i8) },
                .i16 => .{ .int = try c.int(i16) },
                .i32 => .{ .int = try c.int(i32) },
                .i64 => .{ .int = try c.int(i64) },
                .f32 => .{ .float = @as(f32, @bitCast(try c.int(u32))) },
                .f64 => .{ .float = @as(f64, @bitCast(try c.int(u64))) },
                .bool => .{ .boolean = (try c.int(u8)) != 0 },
                .string => .{ .string = try c.string() },
                .array => blk: {
                    const et: ValueType = @fromBackingInt(@intCast(try c.int(u32)));
                    const n: usize = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;
                    const start = c.pos;
                    if (et.fixedSize()) |sz| {
                        _ = try c.bytes(std.math.mul(usize, n, sz) catch return error.InvalidGguf);
                    } else if (et == .string) {
                        if (n > (c.buf.len - c.pos) / 8) return error.InvalidGguf;
                        for (0..n) |_| _ = try c.string();
                    } else return error.UnsupportedGgufArray;
                    break :blk .{ .array = .{ .elem = et, .len = n, .data = c.buf[start..c.pos] } };
                },
                _ => error.InvalidGguf,
            };
        }
    };

    pub fn parse(self: *File, gpa: std.mem.Allocator) !void {
        var c: Cursor = .{ .buf = self.map };
        if (!std.mem.eql(u8, try c.bytes(4), "GGUF")) return error.NotGguf;
        self.version = try c.int(u32);
        if (self.version < 2) return error.UnsupportedGgufVersion;
        const n_tensors = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;
        const n_kv = std.math.cast(usize, try c.int(u64)) orelse return error.InvalidGguf;

        if (n_kv > (c.buf.len - c.pos) / 12) return error.InvalidGguf;
        const kv_cap = std.math.cast(u32, n_kv) orelse return error.InvalidGguf;
        try self.kv.ensureTotalCapacity(gpa, kv_cap);
        for (0..n_kv) |_| {
            const key = try c.string();
            const t: ValueType = @fromBackingInt(@intCast(try c.int(u32)));
            self.kv.putAssumeCapacity(key, try c.value(t));
        }

        if (n_tensors > (c.buf.len - c.pos) / 24) return error.InvalidGguf;
        const t_cap = std.math.cast(u32, n_tensors) orelse return error.InvalidGguf;
        try self.tensors.ensureTotalCapacity(gpa, t_cap);
        for (0..n_tensors) |_| {
            var ti: TensorInfo = .{ .name = try c.string(), .dims = .{ 1, 1, 1, 1 }, .n_dims = try c.int(u32), .typ = undefined, .offset = undefined };
            if (ti.n_dims > 4) return error.InvalidGguf;
            for (0..ti.n_dims) |d| ti.dims[d] = try c.int(u64);
            ti.typ = @fromBackingInt(@intCast(try c.int(u32)));
            ti.offset = try c.int(u64);
            self.tensors.putAssumeCapacity(ti.name, ti);
        }

        const raw_align = self.getUint("general.alignment") orelse 32;
        const alignment = std.math.cast(usize, raw_align) orelse return error.InvalidGguf;
        if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidGguf;
        const aligned = std.math.add(usize, c.pos, alignment - 1) catch return error.InvalidGguf;
        self.data_offset = aligned & ~(alignment - 1);
        if (self.data_offset > self.map.len) return error.InvalidGguf;

        var it = self.tensors.valueIterator();
        while (it.next()) |ti| {
            const l = ti.typ.layout() orelse continue; // reported at use site
            const elems = ti.nelems() orelse return error.InvalidGguf;
            if (elems == 0) return error.InvalidGguf;
            const n: usize = std.math.cast(usize, elems) orelse return error.InvalidGguf;
            if (ti.dims[0] % l.block != 0 or n % l.block != 0) return error.InvalidGguf;
            const nbytes = std.math.mul(usize, n / l.block, l.bytes) catch return error.InvalidGguf;
            const start = std.math.add(usize, self.data_offset, std.math.cast(usize, ti.offset) orelse return error.InvalidGguf) catch return error.InvalidGguf;
            const end = std.math.add(usize, start, nbytes) catch return error.InvalidGguf;
            if (end > self.map.len) return error.TensorOutOfBounds;
            ti.data = self.map[start..end];
        }
    }

    pub fn get(self: *const File, key: []const u8) ?Value {
        return self.kv.get(key);
    }

    pub fn getUint(self: *const File, key: []const u8) ?u64 {
        return switch (self.get(key) orelse return null) {
            .uint => |v| v,
            .int => |v| if (v >= 0) @intCast(v) else null,
            else => null,
        };
    }

    pub fn getFloat(self: *const File, key: []const u8) ?f64 {
        return switch (self.get(key) orelse return null) {
            .float => |v| v,
            .uint => |v| @floatFromInt(v),
            .int => |v| @floatFromInt(v),
            else => null,
        };
    }

    pub fn getBool(self: *const File, key: []const u8) ?bool {
        return switch (self.get(key) orelse return null) {
            .boolean => |v| v,
            else => null,
        };
    }

    pub fn getString(self: *const File, key: []const u8) ?[]const u8 {
        return switch (self.get(key) orelse return null) {
            .string => |v| v,
            else => null,
        };
    }

    pub fn getArray(self: *const File, key: []const u8) ?Array {
        return switch (self.get(key) orelse return null) {
            .array => |v| v,
            else => null,
        };
    }

    /// Byte range holding all tensor data.
    pub fn tensorRegion(self: *const File) []const u8 {
        return self.map[self.data_offset..];
    }
};

test "tensor dims overflowing u64 are rejected" {
    const gpa = std.testing.allocator;
    var buf: [256]u8 align(std.heap.page_size_min) = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little); // version
    try w.writeInt(u64, 1, .little); // n_tensors
    try w.writeInt(u64, 0, .little); // n_kv
    try w.writeInt(u64, 4, .little); // name length
    try w.writeAll("boom");
    try w.writeInt(u32, 2, .little); // n_dims
    try w.writeInt(u64, 1 << 33, .little);
    try w.writeInt(u64, 1 << 33, .little);
    try w.writeInt(u32, @backingInt(GgmlType.f32), .little);
    try w.writeInt(u64, 0, .little); // offset
    const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];

    var f: File = .{ .map = bytes };
    defer f.deinitTables(gpa);
    try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
}

test "truncated and oversized GGUF inputs fail cleanly" {
    const gpa = std.testing.allocator;
    var buf: [256]u8 align(std.heap.page_size_min) = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.writeAll("GGUF");
    try w.writeInt(u32, 3, .little);
    try w.writeInt(u64, 0, .little); // n_tensors
    try w.writeInt(u64, 1, .little); // n_kv
    try w.writeInt(u64, 3, .little); // key length
    try w.writeAll("key");
    try w.writeInt(u32, @backingInt(ValueType.array), .little);
    try w.writeInt(u32, @backingInt(ValueType.string), .little); // element type
    try w.writeInt(u64, 2, .little); // element count
    try w.writeInt(u64, 1 << 40, .little); // first string claims 2^40 bytes
    try w.writeAll("ab");
    const full = w.buffered();

    // Every prefix of a malformed file must fail with an error, never crash.
    var len: usize = 0;
    while (len < full.len) : (len += 1) {
        const copy = try gpa.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), len);
        defer gpa.free(copy);
        @memcpy(copy, full[0..len]);
        var f: File = .{ .map = copy };
        defer f.deinitTables(gpa);
        try std.testing.expect(std.meta.isError(f.parse(gpa)));
    }
}

test "malformed GGUF counts, alignment, data_offset, and non-block tensors fail cleanly" {
    const gpa = std.testing.allocator;
    var buf: [256]u8 align(std.heap.page_size_min) = undefined;

    // 1. n_kv overflowing u32 / exceeding buffer capacity
    {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little); // n_tensors
        try w.writeInt(u64, (@as(u64, 1) << 32) + 1, .little); // n_kv
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }

    // 2. Invalid general.alignment values: 0, 3 (non-power-of-two), and 1 << 63 (overflow)
    for ([_]u64{ 0, 3, @as(u64, 1) << 63 }) |bad_align| {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little); // n_tensors
        try w.writeInt(u64, 1, .little); // n_kv
        const k = "general.alignment";
        try w.writeInt(u64, k.len, .little);
        try w.writeAll(k);
        try w.writeInt(u32, @backingInt(ValueType.u64), .little);
        try w.writeInt(u64, bad_align, .little);
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }

    // 3. data_offset > map.len (0 tensors, alignment larger than file)
    {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 1, .little);
        const k = "general.alignment";
        try w.writeInt(u64, k.len, .little);
        try w.writeAll(k);
        try w.writeInt(u32, @backingInt(ValueType.u64), .little);
        try w.writeInt(u64, 4096, .little);
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }

    // 4. q4_0 tensor with dims = [16] (not divisible by block size 32)
    {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 1, .little); // n_tensors
        try w.writeInt(u64, 0, .little); // n_kv
        try w.writeInt(u64, 1, .little);
        try w.writeAll("t");
        try w.writeInt(u32, 1, .little);
        try w.writeInt(u64, 16, .little);
        try w.writeInt(u32, @backingInt(GgmlType.q4_0), .little);
        try w.writeInt(u64, 0, .little);
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }

    // 5. zero-element tensor dims = [128, 0] rejected cleanly
    {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 1, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 1, .little);
        try w.writeAll("z");
        try w.writeInt(u32, 2, .little);
        try w.writeInt(u64, 128, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u32, @backingInt(GgmlType.f32), .little);
        try w.writeInt(u64, 0, .little);
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }

    // 6. oversized string array count fails immediately in O(1)
    {
        var w: std.Io.Writer = .fixed(&buf);
        try w.writeAll("GGUF");
        try w.writeInt(u32, 3, .little);
        try w.writeInt(u64, 0, .little);
        try w.writeInt(u64, 1, .little);
        try w.writeInt(u64, 1, .little);
        try w.writeAll("a");
        try w.writeInt(u32, @backingInt(ValueType.array), .little);
        try w.writeInt(u32, @backingInt(ValueType.string), .little);
        try w.writeInt(u64, 1000, .little);
        const bytes: []align(std.heap.page_size_min) const u8 = buf[0..w.end];
        var f: File = .{ .map = bytes };
        defer f.deinitTables(gpa);
        try std.testing.expectError(error.InvalidGguf, f.parse(gpa));
    }
}
