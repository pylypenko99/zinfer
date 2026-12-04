test {
    // core
    _ = @import("core/platform.zig");
    _ = @import("core/gguf.zig");
    _ = @import("core/gguf_writer.zig");
    _ = @import("core/imatrix.zig");
    _ = @import("core/config.zig");
    _ = @import("core/tensor.zig");
    _ = @import("core/trace.zig");

    // backend
    _ = @import("backend/plan.zig");
    _ = @import("backend/iface.zig");
    _ = @import("backend/cpu/pool.zig");
    _ = @import("backend/cpu/quant.zig");
    _ = @import("backend/cpu/quantize.zig");
    _ = @import("backend/cpu/repack.zig");
    _ = @import("backend/cpu/kv_quant.zig");
    _ = @import("backend/cpu/rope.zig");
    _ = @import("backend/cpu/ffn.zig");
    _ = @import("backend/cpu/attention.zig");
    _ = @import("backend/cpu/matmul.zig");
    _ = @import("backend/cpu/lm_head.zig");
    _ = @import("backend/cpu/moe.zig");
    _ = @import("backend/cpu/weights.zig");
    _ = @import("backend/cpu/backend.zig");
    _ = @import("backend/ref/scalar.zig");
    _ = @import("backend/vulkan/backend.zig");

    // arch
    _ = @import("arch/loader.zig");
    _ = @import("arch/model.zig");

    // runtime
    _ = @import("runtime/tokenizer.zig");
    _ = @import("runtime/sampler.zig");
    _ = @import("runtime/gen.zig");
    _ = @import("runtime/grammar.zig");
    _ = @import("runtime/chat.zig");
    _ = @import("runtime/server.zig");
}
