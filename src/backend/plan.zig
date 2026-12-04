//! Backend selection tags and atomic `shared_kv_layers`-aware offload planner.

const std = @import("std");

pub const BackendKind = enum {
    cpu,
    ref_scalar,
    vulkan,
};

pub const LayerBackend = enum {
    cpu,
    vulkan,
};

/// Assigns each layer to `.vulkan` or `.cpu` for hybrid `--gpu-layers` offload.
/// Enforces the atomic `shared_kv_layers` invariant: if any layer referencing a
/// given `kv_slot` remains on `.cpu`, all layers sharing that `kv_slot` are
/// demoted to `.cpu` so GPU and CPU never read/write the same KV slot concurrently.
pub fn planLayerBackends(
    gpa: std.mem.Allocator,
    layers: anytype,
    requested_gpu_layers: usize,
    comptime isLayerEligible: anytype,
) ![]LayerBackend {
    const plan = try gpa.alloc(LayerBackend, layers.len);
    errdefer gpa.free(plan);
    @memset(plan, .cpu);

    if (requested_gpu_layers == 0 or layers.len == 0) return plan;

    const limit = @min(requested_gpu_layers, layers.len);
    for (0..limit) |i| {
        if (isLayerEligible(&layers[i])) plan[i] = .vulkan;
    }

    var max_slot: usize = 0;
    var has_attn = false;
    for (layers) |*L| {
        switch (L.mixer) {
            .attention => |*A| {
                has_attn = true;
                if (A.kv_slot > max_slot) max_slot = A.kv_slot;
            },
            .shortconv, .mla => {},
        }
    }

    if (has_attn) {
        const slot_demoted = try gpa.alloc(bool, max_slot + 1);
        defer gpa.free(slot_demoted);
        @memset(slot_demoted, false);

        for (layers, 0..) |*L, i| {
            switch (L.mixer) {
                .attention => |*A| {
                    if (plan[i] == .cpu) slot_demoted[A.kv_slot] = true;
                },
                .shortconv, .mla => {},
            }
        }
        for (layers, 0..) |*L, i| {
            switch (L.mixer) {
                .attention => |*A| {
                    if (slot_demoted[A.kv_slot]) plan[i] = .cpu;
                },
                .shortconv, .mla => {},
            }
        }
    }

    return plan;
}

test "planLayerBackends handles basic, ineligible, and atomic shared_kv_layers demotion" {
    const MockLayer = struct {
        mixer: union(enum) {
            attention: struct { kv_slot: usize },
            shortconv: struct {},
            mla: struct {},
        },
        eligible: bool,
    };
    const isElig = struct {
        fn f(l: *const MockLayer) bool {
            return l.eligible;
        }
    }.f;

    const gpa = std.testing.allocator;

    // 1. Basic offload of 2 of 4 eligible layers
    {
        const layers = [_]MockLayer{
            .{ .mixer = .{ .attention = .{ .kv_slot = 0 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 1 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 2 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 3 } }, .eligible = true },
        };
        const p = try planLayerBackends(gpa, &layers, 2, isElig);
        defer gpa.free(p);
        try std.testing.expectEqualSlices(LayerBackend, &.{ .vulkan, .vulkan, .cpu, .cpu }, p);
    }

    // 2. Ineligible layer fallback inside requested range
    {
        const layers = [_]MockLayer{
            .{ .mixer = .{ .attention = .{ .kv_slot = 0 } }, .eligible = true },
            .{ .mixer = .{ .shortconv = .{} }, .eligible = false },
            .{ .mixer = .{ .attention = .{ .kv_slot = 1 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 2 } }, .eligible = true },
        };
        const p = try planLayerBackends(gpa, &layers, 3, isElig);
        defer gpa.free(p);
        try std.testing.expectEqualSlices(LayerBackend, &.{ .vulkan, .cpu, .vulkan, .cpu }, p);
    }

    // 3. Atomic shared_kv_layers: layer 1 owns kv_slot 1, layer 3 shares kv_slot 1
    {
        const layers = [_]MockLayer{
            .{ .mixer = .{ .attention = .{ .kv_slot = 0 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 1 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 2 } }, .eligible = true },
            .{ .mixer = .{ .attention = .{ .kv_slot = 1 } }, .eligible = true },
        };
        const p2 = try planLayerBackends(gpa, &layers, 2, isElig);
        defer gpa.free(p2);
        try std.testing.expectEqualSlices(LayerBackend, &.{ .vulkan, .cpu, .cpu, .cpu }, p2);

        const p4 = try planLayerBackends(gpa, &layers, 4, isElig);
        defer gpa.free(p4);
        try std.testing.expectEqualSlices(LayerBackend, &.{ .vulkan, .vulkan, .vulkan, .vulkan }, p4);
    }
}
