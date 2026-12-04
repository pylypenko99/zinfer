//! Importance matrix (imatrix) activation statistics collector and `.zimx` I/O.
//!
//! Collects per-column mean squared input activations E[x_j^2] for every 2D
//! linear projection weight matrix in a GGUF model, used during offline weight
//! quantization to minimize output perturbation delta(Wx) = sum_j imp_j (w_j - q_j)^2.

const std = @import("std");
const gguf = @import("gguf.zig");

const Allocator = std.mem.Allocator;

pub const file_magic: [4]u8 = .{ 'Z', 'I', 'M', 'X' };
pub const file_version: u32 = 1;

pub const Entry = struct {
    name: []u8,
    n_calls: u64 = 0,
    sum_sq: []f64,
};

pub const ImatrixData = struct {
    entries: std.ArrayListUnmanaged(Entry) = .empty,
    by_name: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn deinit(self: *ImatrixData, gpa: Allocator) void {
        for (self.entries.items) |e| {
            gpa.free(e.name);
            gpa.free(e.sum_sq);
        }
        self.entries.deinit(gpa);
        self.by_name.deinit(gpa);
    }

    pub fn entryCount(self: *const ImatrixData) usize {
        return self.entries.items.len;
    }

    /// Fill `out_f32` with normalized per-column importance weights (mean = 1.0).
    /// Returns false if `name` is absent, has zero calls, or column count differs.
    pub fn getImportance(self: *const ImatrixData, name: []const u8, out_f32: []f32) bool {
        const idx = self.by_name.get(name) orelse return false;
        const e = &self.entries.items[idx];
        if (e.n_calls == 0 or e.sum_sq.len != out_f32.len or out_f32.len == 0) return false;

        const inv_calls = 1.0 / @as(f64, @floatFromInt(e.n_calls));
        var mean: f64 = 0.0;
        for (e.sum_sq) |s| mean += @max(s * inv_calls, 1e-8);
        mean /= @as(f64, @floatFromInt(out_f32.len));
        const scale: f64 = if (mean > 1e-12) 1.0 / mean else 1.0;

        for (e.sum_sq, out_f32) |s, *dst| {
            const v = @max(s * inv_calls, 1e-8) * scale;
            dst.* = @floatCast(v);
        }
        return true;
    }

    pub fn save(self: *const ImatrixData, io: std.Io, path: []const u8) !void {
        const file = try std.Io.Dir.cwd().createFile(io, path, .{});
        defer file.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var writer = file.writer(io, &buf);
        const w = &writer.interface;

        try w.writeAll(&file_magic);
        try w.writeInt(u32, file_version, .little);
        try w.writeInt(u64, @intCast(self.entries.items.len), .little);

        for (self.entries.items) |e| {
            try w.writeInt(u32, @intCast(e.name.len), .little);
            try w.writeAll(e.name);
            try w.writeInt(u32, @intCast(e.sum_sq.len), .little);
            try w.writeInt(u64, e.n_calls, .little);
            for (e.sum_sq) |s| {
                try w.writeInt(u64, @bitCast(s), .little);
            }
        }
        try w.flush();
    }

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8) !ImatrixData {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(256 << 20));
        defer gpa.free(raw);
        return parseBytes(gpa, raw);
    }

    pub fn parseBytes(gpa: Allocator, raw: []const u8) !ImatrixData {
        if (raw.len < 16) return error.InvalidImatrix;
        if (!std.mem.eql(u8, raw[0..4], &file_magic)) return error.InvalidImatrix;
        const ver = std.mem.readInt(u32, raw[4..8], .little);
        if (ver != file_version) return error.UnsupportedImatrixVersion;
        const n_entries = std.math.cast(usize, std.mem.readInt(u64, raw[8..16], .little)) orelse return error.InvalidImatrix;

        var self: ImatrixData = .{};
        errdefer self.deinit(gpa);
        try self.entries.ensureTotalCapacity(gpa, n_entries);
        try self.by_name.ensureTotalCapacity(gpa, @intCast(n_entries));

        var pos: usize = 16;
        for (0..n_entries) |i| {
            if (pos + 4 > raw.len) return error.InvalidImatrix;
            const name_len = std.mem.readInt(u32, raw[pos..][0..4], .little);
            pos += 4;
            if (pos + name_len + 12 > raw.len) return error.InvalidImatrix;
            const name_slice = raw[pos..][0..name_len];
            pos += name_len;
            const n_cols = std.mem.readInt(u32, raw[pos..][0..4], .little);
            pos += 4;
            const n_calls = std.mem.readInt(u64, raw[pos..][0..8], .little);
            pos += 8;
            const sq_bytes = std.math.mul(usize, n_cols, 8) catch return error.InvalidImatrix;
            if (sq_bytes > raw.len - pos) return error.InvalidImatrix;

            const name = try gpa.dupe(u8, name_slice);
            errdefer gpa.free(name);
            const sum_sq = try gpa.alloc(f64, n_cols);
            errdefer gpa.free(sum_sq);
            for (sum_sq, 0..) |*dst, j| {
                const bits = std.mem.readInt(u64, raw[pos + j * 8 ..][0..8], .little);
                dst.* = @bitCast(bits);
            }
            pos += sq_bytes;

            self.entries.appendAssumeCapacity(.{ .name = name, .n_calls = n_calls, .sum_sq = sum_sq });
            self.by_name.putAssumeCapacity(name, i);
        }
        return self;
    }
};

pub const ImatrixCollector = struct {
    data: ImatrixData = .{},
    by_ptr: std.AutoHashMapUnmanaged(usize, usize) = .empty,

    pub fn initFromFile(gpa: Allocator, file: *const gguf.File) !ImatrixCollector {
        var self: ImatrixCollector = .{};
        errdefer self.deinit(gpa);

        var count: usize = 0;
        var it0 = file.tensors.valueIterator();
        while (it0.next()) |ti| {
            if (ti.n_dims == 2 and ti.data.len > 0) count += 1;
        }
        try self.data.entries.ensureTotalCapacity(gpa, count);
        try self.data.by_name.ensureTotalCapacity(gpa, @intCast(count));
        try self.by_ptr.ensureTotalCapacity(gpa, @intCast(count));

        var it = file.tensors.valueIterator();
        while (it.next()) |ti| {
            if (ti.n_dims != 2 or ti.data.len == 0) continue;
            const cols = std.math.cast(usize, ti.dims[0]) orelse continue;
            const name = try gpa.dupe(u8, ti.name);
            errdefer gpa.free(name);
            const sum_sq = try gpa.alloc(f64, cols);
            @memset(sum_sq, 0);

            const idx = self.data.entries.items.len;
            self.data.entries.appendAssumeCapacity(.{ .name = name, .n_calls = 0, .sum_sq = sum_sq });
            self.data.by_name.putAssumeCapacity(name, idx);
            try self.by_ptr.put(gpa, @intFromPtr(ti.data.ptr), idx);
        }
        return self;
    }

    pub fn deinit(self: *ImatrixCollector, gpa: Allocator) void {
        self.by_ptr.deinit(gpa);
        self.data.deinit(gpa);
    }

    pub fn record(self: *ImatrixCollector, data_ptr: usize, x: []const f32, ntok: usize, cols: usize) void {
        const idx = self.by_ptr.get(data_ptr) orelse return;
        const e = &self.data.entries.items[idx];
        if (e.sum_sq.len != cols or x.len < ntok * cols) return;
        for (0..ntok) |t| {
            const row = x[t * cols ..][0..cols];
            for (row, e.sum_sq) |v, *acc| {
                const vf: f64 = v;
                acc.* += vf * vf;
            }
        }
        e.n_calls += ntok;
    }

    pub fn populatedEntries(self: *const ImatrixCollector) usize {
        var n: usize = 0;
        for (self.data.entries.items) |e| {
            if (e.n_calls > 0) n += 1;
        }
        return n;
    }
};

test "imatrix collector accumulation and save/load roundtrip" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var fake_w: [32]u8 align(16) = @splat(0);
    var im: ImatrixCollector = .{};
    defer im.deinit(gpa);

    const name = try gpa.dupe(u8, "blk.0.attn_q.weight");
    const sum_sq = try gpa.alloc(f64, 4);
    @memset(sum_sq, 0);
    try im.data.entries.append(gpa, .{ .name = name, .n_calls = 0, .sum_sq = sum_sq });
    try im.data.by_name.put(gpa, name, 0);
    try im.by_ptr.put(gpa, @intFromPtr(&fake_w), 0);

    const x = [_]f32{ 1.0, 2.0, 0.0, 3.0, -1.0, 0.0, 4.0, 3.0 }; // 2 tokens x 4 cols
    im.record(@intFromPtr(&fake_w), &x, 2, 4);

    try std.testing.expectEqual(@as(u64, 2), im.data.entries.items[0].n_calls);
    // Col sum_sq: [1+1, 4+0, 0+16, 9+9] = [2, 4, 16, 18], per call = [1, 2, 8, 9], mean = 5.0
    var imp: [4]f32 = undefined;
    try std.testing.expect(im.data.getImportance("blk.0.attn_q.weight", &imp));
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), imp[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.4), imp[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6), imp[2], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.8), imp[3], 1e-5);

    const tmp_path = "test_imatrix_rt.zimx";
    defer std.Io.Dir.cwd().deleteFile(io, tmp_path) catch {};
    try im.data.save(io, tmp_path);

    var loaded = try ImatrixData.load(gpa, io, tmp_path);
    defer loaded.deinit(gpa);
    var imp2: [4]f32 = undefined;
    try std.testing.expect(loaded.getImportance("blk.0.attn_q.weight", &imp2));
    try std.testing.expectEqualSlices(f32, &imp, &imp2);
}
