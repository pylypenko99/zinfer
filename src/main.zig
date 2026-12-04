const std = @import("std");

pub fn main(init: std.process.Init) !void {
    return @import("runtime/main.zig").main(init);
}
