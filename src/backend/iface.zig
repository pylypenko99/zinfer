//! Comptime backend contract (`assertBackend`) and re-exported layer placement types.
//!
//! Keeps polymorphism at macro-operation / layer granularity so `comptime B: type`
//! compiles with zero virtual-dispatch overhead on homogeneous CPU or ScalarRef runs,
//! while `LayerBackend` prepares per-layer CPU/GPU dispatch.

const std = @import("std");
pub const plan = @import("plan.zig");
pub const cpu_backend = @import("cpu/backend.zig");
pub const CpuBackend = cpu_backend.CpuBackend;

pub const BackendKind = plan.BackendKind;
pub const LayerBackend = plan.LayerBackend;
pub const planLayerBackends = plan.planLayerBackends;

pub const required_backend_decls = [_][]const u8{
    "Workspace",
    "embedTokens",
    "prepareRope",
    "preparePle",
    "fusedNormForMixer",
    "attentionMixer",
    "shortConv",
    "mlaMixer",
    "addPostNorm",
    "ffnDense",
    "ffnMoE",
    "pleLayer",
    "scaleResidual",
    "lmHead",
    "reset",
    "rewind",
    "truncate",
    "convCheckpointState",
    "syncToHost",
    "syncToDevice",
    "sliceX",
    "sliceXn",
    "sliceLogits",
    "logitsMut",
};

pub fn assertBackend(comptime B: type) void {
    inline for (required_backend_decls) |decl| {
        if (!@hasDecl(B, decl)) {
            @compileError("Backend " ++ @typeName(B) ++ " is missing required declaration '" ++ decl ++ "'");
        }
    }
}

comptime {
    assertBackend(CpuBackend);
}

test "CpuBackend satisfies backend iface contract" {
    comptime assertBackend(CpuBackend);
    try std.testing.expectEqual(@as(usize, 24), required_backend_decls.len);
    _ = plan;
}
