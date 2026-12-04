const std = @import("std");

pub fn build(b: *std.Build) void {
    // Defaults to the host CPU (AVX2/FMA/F16C/... picked up automatically).
    const target = b.standardTargetOptions(.{});
    const release_mode: ?std.lang.Optimize = switch (b.graph.release_mode) {
        .off, .any => null,
        .fast => .fast,
        .safe => .safe,
        .small => .small,
    };
    const optimize = b.option(std.lang.Optimize, "optimize", "Optimization mode (default fast)") orelse release_mode orelse .fast;
    const test_optimize = b.option(std.lang.Optimize, "test-optimize", "Test optimization mode (default safe)") orelse .safe;
    const strip = b.option(bool, "strip", "Strip debug symbols");
    const trace = b.option(bool, "trace", "Enable comptime layer tensor tracing hooks (default false)") orelse false;
    const vulkan = b.option(bool, "vulkan", "Enable optional Vulkan GPU compute backend (default false)") orelse false;
    const need_libc = vulkan and target.result.os.tag != .windows;

    const opts = b.addOptions();
    opts.addOption(bool, "trace", trace);
    opts.addOption(bool, "vulkan", vulkan);

    const exe = b.addExecutable(.{
        .name = "zinfer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = need_libc,
        }),
    });
    exe.root_module.addOptions("build_options", opts);
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run zinfer").dependOn(&run.step);

    const tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/tests.zig"),
            .target = target,
            .optimize = test_optimize,
            .link_libc = need_libc,
        }),
    });
    tests.root_module.addOptions("build_options", opts);
    b.step("test", "Run unit tests").dependOn(&b.addRunArtifact(tests).step);
}
