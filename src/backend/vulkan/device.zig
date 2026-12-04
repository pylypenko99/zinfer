//! Vulkan 1.1 compute device, buffer/memory allocator, and embedded SPIR-V pipelines.

const std = @import("std");
const gguf = @import("../../core/gguf.zig");
const vk = @import("vk.zig");
const GgmlType = gguf.GgmlType;
const Allocator = std.mem.Allocator;

pub const ShaderId = enum(usize) {
    matmul_f32 = 0,
    matmul_f16 = 1,
    matmul_q8_0 = 2,
    matmul_q4_0 = 3,
    matmul_q5_0 = 4,
    matmul_q4_k = 5,
    matmul_q6_k = 6,
    rmsnorm = 7,
    rope = 8,
    silu_gelu_mul = 9,
    add_bias = 10,
    kv_write_f16 = 11,
    attention_f16 = 12,
};

const shader_bytes = [_][]const u8{
    @embedFile("shaders/matmul_f32.spv"),
    @embedFile("shaders/matmul_f16.spv"),
    @embedFile("shaders/matmul_q8_0.spv"),
    @embedFile("shaders/matmul_q4_0.spv"),
    @embedFile("shaders/matmul_q5_0.spv"),
    @embedFile("shaders/matmul_q4_k.spv"),
    @embedFile("shaders/matmul_q6_k.spv"),
    @embedFile("shaders/rmsnorm.spv"),
    @embedFile("shaders/rope.spv"),
    @embedFile("shaders/silu_gelu_mul.spv"),
    @embedFile("shaders/add_bias.spv"),
    @embedFile("shaders/kv_write_f16.spv"),
    @embedFile("shaders/attention_f16.spv"),
};

pub fn supportsQuant(t: GgmlType) bool {
    return matmulShaderFor(t) != null;
}

pub fn matmulShaderFor(t: GgmlType) ?ShaderId {
    return switch (t) {
        .f32 => .matmul_f32,
        .f16 => .matmul_f16,
        .q8_0 => .matmul_q8_0,
        .q4_0 => .matmul_q4_0,
        .q5_0 => .matmul_q5_0,
        .q4_k => .matmul_q4_k,
        .q6_k => .matmul_q6_k,
        else => null,
    };
}

pub const MatmulPush = extern struct {
    rows: u32,
    cols: u32,
    row_bytes: u32,
    nt: u32,
    out_stride: u32,
    accumulate: u32,
    w_byte_offset: u32,
};

pub const RmsnormPush = extern struct {
    n_vecs: u32,
    dim: u32,
    has_weight: u32,
    unused: u32 = 0,
    eps: f32,
};

pub const RopePush = extern struct {
    nt: u32,
    n_heads: u32,
    head_dim: u32,
    n_rot: u32,
    neox: u32,
    cs_stride: u32,
};

pub const SiluGeluPush = extern struct {
    n: u32,
    is_gelu: u32,
};

pub const AddBiasPush = extern struct {
    nt: u32,
    dim: u32,
    mode: u32,
    scale_bits: u32 = 0,
};

pub const KvWritePush = extern struct {
    nt: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos0: u32,
    slot_max_pos: u32,
    is_swa: u32,
    k_slot_u32_off: u32,
    v_slot_u32_off: u32,
};

pub const AttnPush = extern struct {
    nt: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    pos0: u32,
    window: u32,
    slot_max_pos: u32,
    is_swa: u32,
    k_slot_u32_off: u32,
    v_slot_u32_off: u32,
    attn_scale: f32,
};

pub const GpuBuf = struct {
    buf: vk.Buffer = vk.NULL_HANDLE,
    mem: vk.DeviceMemory = vk.NULL_HANDLE,
    size: u64 = 0,
    mapped: ?[*]u8 = null,

    pub fn deinit(self: *GpuBuf, dev: *const Device) void {
        if (self.mapped != null) {
            dev.d.unmapMemory(dev.dev, self.mem);
            self.mapped = null;
        }
        if (self.buf != vk.NULL_HANDLE) {
            dev.d.destroyBuffer(dev.dev, self.buf, null);
            self.buf = vk.NULL_HANDLE;
        }
        if (self.mem != vk.NULL_HANDLE) {
            dev.d.freeMemory(dev.dev, self.mem, null);
            self.mem = vk.NULL_HANDLE;
        }
        self.size = 0;
    }

    pub fn upload(self: *const GpuBuf, dev: *Device, data: []const u8) !void {
        if (data.len == 0) return;
        std.debug.assert(data.len <= self.size);
        if (self.mapped) |p| {
            @memcpy(p[0..data.len], data);
            return;
        }
        var stg = try dev.allocStaging(data.len);
        defer stg.deinit(dev);
        @memcpy(stg.mapped.?[0..data.len], data);
        try dev.copyBuffer(stg.buf, self.buf, data.len);
    }

    pub fn download(self: *const GpuBuf, dev: *Device, dst: []u8) !void {
        if (dst.len == 0) return;
        std.debug.assert(dst.len <= self.size);
        if (self.mapped) |p| {
            @memcpy(dst, p[0..dst.len]);
            return;
        }
        var stg = try dev.allocStaging(dst.len);
        defer stg.deinit(dev);
        try dev.copyBuffer(self.buf, stg.buf, dst.len);
        @memcpy(dst, stg.mapped.?[0..dst.len]);
    }
};

pub const Device = struct {
    gpa: Allocator,
    loader: vk.Loader,
    inst: vk.Instance,
    inst_d: vk.InstanceDispatch,
    phys: vk.PhysicalDevice,
    dev: vk.Device,
    d: vk.DeviceDispatch,
    queue: vk.Queue,
    queue_family: u32,
    mem_props: vk.PhysicalDeviceMemoryProperties,
    device_name: [256]u8 = @splat(0),
    device_name_len: usize = 0,
    cmd_pool: vk.CommandPool,
    cmd_buf: vk.CommandBuffer,
    fence: vk.Fence,
    desc_layout: vk.DescriptorSetLayout,
    pipe_layout: vk.PipelineLayout,
    desc_pool: vk.DescriptorPool,
    pipelines: [shader_bytes.len]vk.Pipeline,
    cmd_open: bool = false,

    pub fn init(gpa: Allocator) !*Device {
        var loader = try vk.Loader.open();
        errdefer loader.close();

        const app_info: vk.ApplicationInfo = .{
            .pApplicationName = "zinfer",
            .applicationVersion = 1,
            .pEngineName = "zinfer-vk",
            .engineVersion = 1,
            .apiVersion = vk.API_VERSION_1_1,
        };
        const inst_ci: vk.InstanceCreateInfo = .{
            .pApplicationInfo = &app_info,
        };
        var inst: vk.Instance = undefined;
        if (loader.createInstance(&inst_ci, null, &inst) != vk.SUCCESS) {
            return error.VulkanCreateInstanceFailed;
        }
        const inst_d = try loader.loadInstanceDispatch(inst);
        errdefer inst_d.destroyInstance(inst, null);

        var dev_count: u32 = 0;
        if (inst_d.enumeratePhysicalDevices(inst, &dev_count, null) != vk.SUCCESS or dev_count == 0) {
            return error.VulkanNoComputeDevice;
        }
        const devs = try gpa.alloc(vk.PhysicalDevice, dev_count);
        defer gpa.free(devs);
        if (inst_d.enumeratePhysicalDevices(inst, &dev_count, devs.ptr) != vk.SUCCESS) {
            return error.VulkanNoComputeDevice;
        }

        var best_phys: ?vk.PhysicalDevice = null;
        var best_qfam: u32 = 0;
        var best_score: i32 = -1;
        var best_props: vk.PhysicalDeviceProperties = .{};

        for (devs[0..dev_count]) |pd| {
            var props: vk.PhysicalDeviceProperties = .{};
            inst_d.getPhysicalDeviceProperties(pd, &props);

            var q_count: u32 = 0;
            inst_d.getPhysicalDeviceQueueFamilyProperties(pd, &q_count, null);
            if (q_count == 0) continue;
            const qprops = try gpa.alloc(vk.QueueFamilyProperties, q_count);
            defer gpa.free(qprops);
            inst_d.getPhysicalDeviceQueueFamilyProperties(pd, &q_count, qprops.ptr);

            var chosen_q: ?u32 = null;
            for (qprops[0..q_count], 0..) |qp, qi| {
                if ((qp.queueFlags & vk.QUEUE_COMPUTE_BIT) != 0 and qp.queueCount > 0) {
                    chosen_q = @intCast(qi);
                    break;
                }
            }
            if (chosen_q == null) continue;

            const score: i32 = switch (props.deviceType) {
                vk.PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 100,
                vk.PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 50,
                vk.PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 25,
                vk.PHYSICAL_DEVICE_TYPE_OTHER => 10,
                else => 1,
            };
            if (score > best_score) {
                best_score = score;
                best_phys = pd;
                best_qfam = chosen_q.?;
                best_props = props;
            }
        }
        const phys = best_phys orelse return error.VulkanNoComputeDevice;

        var mem_props: vk.PhysicalDeviceMemoryProperties = .{};
        inst_d.getPhysicalDeviceMemoryProperties(phys, &mem_props);

        const prio: f32 = 1.0;
        const q_ci: vk.DeviceQueueCreateInfo = .{
            .queueFamilyIndex = best_qfam,
            .pQueuePriorities = &prio,
        };
        const dev_ci: vk.DeviceCreateInfo = .{
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = @ptrCast(&q_ci),
        };
        var vk_dev: vk.Device = undefined;
        if (inst_d.createDevice(phys, &dev_ci, null, &vk_dev) != vk.SUCCESS) {
            return error.VulkanCreateDeviceFailed;
        }
        const dd = try vk.Loader.loadDeviceDispatch(&inst_d, vk_dev);
        errdefer dd.destroyDevice(vk_dev, null);

        var queue: vk.Queue = undefined;
        dd.getDeviceQueue(vk_dev, best_qfam, 0, &queue);

        var cmd_pool: vk.CommandPool = vk.NULL_HANDLE;
        if (dd.createCommandPool(vk_dev, &.{ .queueFamilyIndex = best_qfam }, null, &cmd_pool) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }
        errdefer dd.destroyCommandPool(vk_dev, cmd_pool, null);

        var cmd_buf: vk.CommandBuffer = undefined;
        if (dd.allocateCommandBuffers(vk_dev, &.{ .commandPool = cmd_pool }, @ptrCast(&cmd_buf)) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }

        var fence: vk.Fence = vk.NULL_HANDLE;
        if (dd.createFence(vk_dev, &.{}, null, &fence) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }
        errdefer dd.destroyFence(vk_dev, fence, null);

        var bindings: [6]vk.DescriptorSetLayoutBinding = undefined;
        for (&bindings, 0..) |*b, idx| b.* = .{ .binding = @intCast(idx) };
        var desc_layout: vk.DescriptorSetLayout = vk.NULL_HANDLE;
        if (dd.createDescriptorSetLayout(vk_dev, &.{
            .bindingCount = bindings.len,
            .pBindings = &bindings,
        }, null, &desc_layout) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }
        errdefer dd.destroyDescriptorSetLayout(vk_dev, desc_layout, null);

        const push_range: vk.PushConstantRange = .{ .size = 64 };
        var pipe_layout: vk.PipelineLayout = vk.NULL_HANDLE;
        if (dd.createPipelineLayout(vk_dev, &.{
            .setLayoutCount = 1,
            .pSetLayouts = @ptrCast(&desc_layout),
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = @ptrCast(&push_range),
        }, null, &pipe_layout) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }
        errdefer dd.destroyPipelineLayout(vk_dev, pipe_layout, null);

        const max_sets: u32 = 8192;
        const pool_size: vk.DescriptorPoolSize = .{ .descriptorCount = max_sets * 6 };
        var desc_pool: vk.DescriptorPool = vk.NULL_HANDLE;
        if (dd.createDescriptorPool(vk_dev, &.{
            .maxSets = max_sets,
            .poolSizeCount = 1,
            .pPoolSizes = @ptrCast(&pool_size),
        }, null, &desc_pool) != vk.SUCCESS) {
            return error.VulkanInitFailed;
        }
        errdefer dd.destroyDescriptorPool(vk_dev, desc_pool, null);

        var pipelines: [shader_bytes.len]vk.Pipeline = @splat(vk.NULL_HANDLE);
        errdefer for (pipelines) |p| if (p != vk.NULL_HANDLE) dd.destroyPipeline(vk_dev, p, null);

        for (shader_bytes, 0..) |code, si| {
            std.debug.assert(code.len % 4 == 0);
            const words = try gpa.alignedAlloc(u32, .@"4", code.len / 4);
            defer gpa.free(words);
            @memcpy(std.mem.sliceAsBytes(words), code);

            var sm: vk.ShaderModule = vk.NULL_HANDLE;
            if (dd.createShaderModule(vk_dev, &.{
                .codeSize = code.len,
                .pCode = words.ptr,
            }, null, &sm) != vk.SUCCESS) {
                return error.VulkanShaderInitFailed;
            }
            defer dd.destroyShaderModule(vk_dev, sm, null);

            const cp_ci: vk.ComputePipelineCreateInfo = .{
                .stage = .{ .module = sm },
                .layout = pipe_layout,
            };
            if (dd.createComputePipelines(vk_dev, vk.NULL_HANDLE, 1, @ptrCast(&cp_ci), null, @ptrCast(&pipelines[si])) != vk.SUCCESS) {
                return error.VulkanPipelineInitFailed;
            }
        }

        const self = try gpa.create(Device);
        var name_len: usize = 0;
        while (name_len < best_props.deviceName.len and best_props.deviceName[name_len] != 0) : (name_len += 1) {}
        self.* = .{
            .gpa = gpa,
            .loader = loader,
            .inst = inst,
            .inst_d = inst_d,
            .phys = phys,
            .dev = vk_dev,
            .d = dd,
            .queue = queue,
            .queue_family = best_qfam,
            .mem_props = mem_props,
            .device_name = best_props.deviceName,
            .device_name_len = name_len,
            .cmd_pool = cmd_pool,
            .cmd_buf = cmd_buf,
            .fence = fence,
            .desc_layout = desc_layout,
            .pipe_layout = pipe_layout,
            .desc_pool = desc_pool,
            .pipelines = pipelines,
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        for (self.pipelines) |p| if (p != vk.NULL_HANDLE) self.d.destroyPipeline(self.dev, p, null);
        self.d.destroyDescriptorPool(self.dev, self.desc_pool, null);
        self.d.destroyPipelineLayout(self.dev, self.pipe_layout, null);
        self.d.destroyDescriptorSetLayout(self.dev, self.desc_layout, null);
        self.d.destroyFence(self.dev, self.fence, null);
        self.d.destroyCommandPool(self.dev, self.cmd_pool, null);
        self.d.destroyDevice(self.dev, null);
        self.inst_d.destroyInstance(self.inst, null);
        self.loader.close();
        self.gpa.destroy(self);
    }

    pub fn name(self: *const Device) []const u8 {
        return self.device_name[0..self.device_name_len];
    }

    fn findMemType(self: *const Device, type_bits: u32, req: vk.Flags) ?u32 {
        for (0..self.mem_props.memoryTypeCount) |i| {
            const bit = @as(u32, 1) << @intCast(i);
            if ((type_bits & bit) != 0 and (self.mem_props.memoryTypes[i].propertyFlags & req) == req) {
                return @intCast(i);
            }
        }
        return null;
    }

    pub fn allocBuffer(self: *const Device, min_bytes: usize) !GpuBuf {
        // +4B tail guard ensures unaligned u32 reads in shaders stay strictly in-bounds.
        const alloc_bytes = std.mem.alignForward(u64, @as(u64, @max(min_bytes, 4)) + 4, 4);
        var buf: vk.Buffer = vk.NULL_HANDLE;
        if (self.d.createBuffer(self.dev, &.{
            .size = alloc_bytes,
            .usage = vk.BUFFER_USAGE_STORAGE_BUFFER_BIT | vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT,
        }, null, &buf) != vk.SUCCESS) {
            return error.VulkanAllocFailed;
        }
        errdefer self.d.destroyBuffer(self.dev, buf, null);

        var req: vk.MemoryRequirements = .{};
        self.d.getBufferMemoryRequirements(self.dev, buf, &req);

        const host_vis_local = vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const dev_local = vk.MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        const host_vis = vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT;

        var is_host_vis = true;
        const mtype = self.findMemType(req.memoryTypeBits, host_vis_local) orelse blk: {
            if (self.findMemType(req.memoryTypeBits, dev_local)) |idx| {
                is_host_vis = false;
                break :blk idx;
            }
            break :blk self.findMemType(req.memoryTypeBits, host_vis) orelse return error.VulkanAllocFailed;
        };

        var mem: vk.DeviceMemory = vk.NULL_HANDLE;
        if (self.d.allocateMemory(self.dev, &.{
            .allocationSize = req.size,
            .memoryTypeIndex = mtype,
        }, null, &mem) != vk.SUCCESS) {
            return error.VulkanAllocFailed;
        }
        errdefer self.d.freeMemory(self.dev, mem, null);

        if (self.d.bindBufferMemory(self.dev, buf, mem, 0) != vk.SUCCESS) {
            return error.VulkanAllocFailed;
        }

        var mapped: ?[*]u8 = null;
        if (is_host_vis) {
            var ptr: ?*anyopaque = null;
            if (self.d.mapMemory(self.dev, mem, 0, alloc_bytes, 0, &ptr) == vk.SUCCESS) {
                mapped = @ptrCast(ptr);
            }
        }

        return .{
            .buf = buf,
            .mem = mem,
            .size = alloc_bytes,
            .mapped = mapped,
        };
    }

    pub fn allocUpload(self: *Device, data: []const u8) !GpuBuf {
        var gb = try self.allocBuffer(data.len);
        errdefer gb.deinit(self);
        try gb.upload(self, data);
        return gb;
    }

    fn allocStaging(self: *const Device, min_bytes: usize) !GpuBuf {
        const alloc_bytes = std.mem.alignForward(u64, @as(u64, @max(min_bytes, 4)) + 4, 4);
        var buf: vk.Buffer = vk.NULL_HANDLE;
        if (self.d.createBuffer(self.dev, &.{
            .size = alloc_bytes,
            .usage = vk.BUFFER_USAGE_TRANSFER_SRC_BIT | vk.BUFFER_USAGE_TRANSFER_DST_BIT,
        }, null, &buf) != vk.SUCCESS) {
            return error.VulkanAllocFailed;
        }
        errdefer self.d.destroyBuffer(self.dev, buf, null);

        var req: vk.MemoryRequirements = .{};
        self.d.getBufferMemoryRequirements(self.dev, buf, &req);
        const mtype = self.findMemType(req.memoryTypeBits, vk.MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.MEMORY_PROPERTY_HOST_COHERENT_BIT) orelse return error.VulkanAllocFailed;

        var mem: vk.DeviceMemory = vk.NULL_HANDLE;
        if (self.d.allocateMemory(self.dev, &.{
            .allocationSize = req.size,
            .memoryTypeIndex = mtype,
        }, null, &mem) != vk.SUCCESS) {
            return error.VulkanAllocFailed;
        }
        errdefer self.d.freeMemory(self.dev, mem, null);
        if (self.d.bindBufferMemory(self.dev, buf, mem, 0) != vk.SUCCESS) return error.VulkanAllocFailed;

        var ptr: ?*anyopaque = null;
        if (self.d.mapMemory(self.dev, mem, 0, alloc_bytes, 0, &ptr) != vk.SUCCESS) return error.VulkanAllocFailed;

        return .{ .buf = buf, .mem = mem, .size = alloc_bytes, .mapped = @ptrCast(ptr) };
    }

    fn copyBuffer(self: *Device, src: vk.Buffer, dst: vk.Buffer, bytes: usize) !void {
        const was_open = self.cmd_open;
        if (!was_open) try self.beginCmd();
        const region: vk.BufferCopy = .{ .size = bytes };
        self.d.cmdCopyBuffer(self.cmd_buf, src, dst, 1, @ptrCast(&region));
        const barrier: vk.MemoryBarrier = .{
            .srcAccessMask = vk.ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = vk.ACCESS_SHADER_READ_BIT | vk.ACCESS_SHADER_WRITE_BIT | vk.ACCESS_TRANSFER_READ_BIT,
        };
        self.d.cmdPipelineBarrier(self.cmd_buf, vk.PIPELINE_STAGE_TRANSFER_BIT, vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk.PIPELINE_STAGE_TRANSFER_BIT, 0, 1, @ptrCast(&barrier), 0, null, 0, null);
        if (!was_open) try self.endAndSubmit();
    }

    pub fn beginCmd(self: *Device) !void {
        if (self.cmd_open) return;
        if (self.d.resetCommandBuffer(self.cmd_buf, 0) != vk.SUCCESS) return error.VulkanCommandFailed;
        if (self.d.beginCommandBuffer(self.cmd_buf, &.{}) != vk.SUCCESS) return error.VulkanCommandFailed;
        self.cmd_open = true;
    }

    pub fn dispatch(
        self: *Device,
        shader: ShaderId,
        bufs: []const vk.Buffer,
        push_bytes: []const u8,
        gx: u32,
        gy: u32,
        gz: u32,
    ) !void {
        if (gx == 0 or gy == 0 or gz == 0) return;
        std.debug.assert(self.cmd_open and bufs.len <= 6 and push_bytes.len <= 64);

        var dset: vk.DescriptorSet = vk.NULL_HANDLE;
        if (self.d.allocateDescriptorSets(self.dev, &.{
            .descriptorPool = self.desc_pool,
            .pSetLayouts = &self.desc_layout,
        }, &dset) != vk.SUCCESS) {
            return error.VulkanDescriptorFailed;
        }

        var buf_infos: [6]vk.DescriptorBufferInfo = undefined;
        var writes: [6]vk.WriteDescriptorSet = undefined;
        for (bufs, 0..) |b, i| {
            buf_infos[i] = .{ .buffer = b };
            writes[i] = .{
                .dstSet = dset,
                .dstBinding = @intCast(i),
                .pBufferInfo = &buf_infos[i],
            };
        }
        self.d.updateDescriptorSets(self.dev, @intCast(bufs.len), &writes, 0, null);

        self.d.cmdBindPipeline(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.pipelines[@backingInt(shader)]);
        self.d.cmdBindDescriptorSets(self.cmd_buf, vk.PIPELINE_BIND_POINT_COMPUTE, self.pipe_layout, 0, 1, @ptrCast(&dset), 0, null);
        if (push_bytes.len > 0) {
            self.d.cmdPushConstants(self.cmd_buf, self.pipe_layout, vk.SHADER_STAGE_COMPUTE_BIT, 0, @intCast(push_bytes.len), push_bytes.ptr);
        }
        self.d.cmdDispatch(self.cmd_buf, gx, gy, gz);

        const barrier: vk.MemoryBarrier = .{
            .srcAccessMask = vk.ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = vk.ACCESS_SHADER_READ_BIT | vk.ACCESS_SHADER_WRITE_BIT,
        };
        self.d.cmdPipelineBarrier(
            self.cmd_buf,
            vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            vk.PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0,
            1,
            @ptrCast(&barrier),
            0,
            null,
            0,
            null,
        );
    }

    pub fn endAndSubmit(self: *Device) !void {
        if (!self.cmd_open) return;
        if (self.d.endCommandBuffer(self.cmd_buf) != vk.SUCCESS) return error.VulkanCommandFailed;
        self.cmd_open = false;

        if (self.d.resetFences(self.dev, 1, @ptrCast(&self.fence)) != vk.SUCCESS) return error.VulkanSubmitFailed;
        const submit: vk.SubmitInfo = .{
            .pCommandBuffers = @ptrCast(&self.cmd_buf),
        };
        if (self.d.queueSubmit(self.queue, 1, @ptrCast(&submit), self.fence) != vk.SUCCESS) return error.VulkanSubmitFailed;
        if (self.d.waitForFences(self.dev, 1, @ptrCast(&self.fence), vk.TRUE, std.math.maxInt(u64)) != vk.SUCCESS) return error.VulkanWaitFailed;
        _ = self.d.resetDescriptorPool(self.dev, self.desc_pool, 0);
    }
};

// ---------------------------------------------------------------------------
// Differential unit tests against ScalarRef on live Vulkan device

fn initTestDevice(gpa: Allocator) !*Device {
    return Device.init(gpa) catch |e| switch (e) {
        error.VulkanLibraryNotFound, error.VulkanNoComputeDevice => return error.SkipZigTest,
        else => return e,
    };
}

test "Vulkan matmul shaders match ScalarRef across all 7 supported GgmlTypes" {
    const ref_scalar = @import("../ref/scalar.zig");
    const quant = @import("../cpu/quant.zig");
    const gpa = std.testing.allocator;
    const dev = try initTestDevice(gpa);
    defer dev.deinit();

    const rows: usize = 16;
    const cols: usize = 512;
    const nt: usize = 3;

    inline for ([_]GgmlType{ .f32, .f16, .q8_0, .q4_0, .q5_0, .q4_k, .q6_k }) |typ| {
        const l = typ.layout().?;
        const nb = cols / l.block;
        const row_bytes = nb * l.bytes;

        var prng = std.Random.DefaultPrng.init(@as(u64, @backingInt(typ)) * 6131 + 19);
        const r = prng.random();

        const w_bytes = try gpa.alloc(u8, rows * row_bytes);
        defer gpa.free(w_bytes);
        r.bytes(w_bytes);

        const sane = struct {
            fn put(dst: []u8, v: f32) void {
                std.mem.writeInt(u16, dst[0..2], @bitCast(@as(f16, @floatCast(v))), .little);
            }
        }.put;

        for (0..rows) |row| {
            const rb = w_bytes[row * row_bytes ..][0..row_bytes];
            for (0..nb) |b| {
                const blk = rb[b * l.bytes ..][0..l.bytes];
                switch (typ) {
                    .q4_0, .q5_0, .q8_0 => sane(blk[0..2], 0.01 + r.float(f32) * 0.05),
                    .q4_k => {
                        sane(blk[0..2], 0.01 + r.float(f32) * 0.05);
                        sane(blk[2..4], 0.01 + r.float(f32) * 0.05);
                    },
                    .q6_k => sane(blk[208..210], 0.01 + r.float(f32) * 0.05),
                    .f16 => for (0..l.block) |k| sane(blk[k * 2 ..][0..2], r.floatNorm(f32)),
                    .f32 => std.mem.writeInt(u32, blk[0..4], @bitCast(r.floatNorm(f32)), .little),
                    else => unreachable,
                }
            }
        }

        var x: [nt * cols]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32);

        var ref_out: [nt * rows]f32 = undefined;
        ref_scalar.matmulRaw(typ, w_bytes.ptr, rows, cols, row_bytes, &x, nt, &ref_out, rows, false);

        var gpu_w = try dev.allocUpload(w_bytes);
        defer gpu_w.deinit(dev);
        var gpu_x = try dev.allocUpload(std.mem.sliceAsBytes(&x));
        defer gpu_x.deinit(dev);
        var gpu_out = try dev.allocBuffer(nt * rows * @sizeOf(f32));
        defer gpu_out.deinit(dev);

        try dev.beginCmd();
        const push: MatmulPush = .{
            .rows = rows,
            .cols = cols,
            .row_bytes = @intCast(row_bytes),
            .nt = nt,
            .out_stride = rows,
            .accumulate = 0,
            .w_byte_offset = 0,
        };
        try dev.dispatch(matmulShaderFor(typ).?, &.{ gpu_w.buf, gpu_x.buf, gpu_out.buf }, std.mem.asBytes(&push), rows, nt, 1);
        try dev.endAndSubmit();

        var got_out: [nt * rows]f32 = undefined;
        try gpu_out.download(dev, std.mem.sliceAsBytes(&got_out));

        var wf: [cols]f32 = undefined;
        for (0..rows) |row| {
            quant.dequantRow(typ, w_bytes.ptr + row * row_bytes, &wf);
            for (0..nt) |t| {
                var mag: f64 = 0.0;
                for (wf, x[t * cols ..][0..cols]) |wv, xv| mag += @abs(@as(f64, wv) * @as(f64, xv));
                const diff = @abs(@as(f64, got_out[t * rows + row]) - @as(f64, ref_out[t * rows + row]));
                try std.testing.expect(diff <= 1e-3 * mag + 1e-3);
            }
        }

        // Verify accumulate = 1 adds cleanly onto existing buffer values
        try dev.beginCmd();
        const push_acc: MatmulPush = .{
            .rows = rows,
            .cols = cols,
            .row_bytes = @intCast(row_bytes),
            .nt = nt,
            .out_stride = rows,
            .accumulate = 1,
            .w_byte_offset = 0,
        };
        try dev.dispatch(matmulShaderFor(typ).?, &.{ gpu_w.buf, gpu_x.buf, gpu_out.buf }, std.mem.asBytes(&push_acc), rows, nt, 1);
        try dev.endAndSubmit();

        try gpu_out.download(dev, std.mem.sliceAsBytes(&got_out));
        for (0..rows) |row| {
            quant.dequantRow(typ, w_bytes.ptr + row * row_bytes, &wf);
            for (0..nt) |t| {
                var mag: f64 = 0.0;
                for (wf, x[t * cols ..][0..cols]) |wv, xv| mag += @abs(@as(f64, wv) * @as(f64, xv));
                const diff = @abs(@as(f64, got_out[t * rows + row]) - 2.0 * @as(f64, ref_out[t * rows + row]));
                try std.testing.expect(diff <= 2e-3 * mag + 1e-3);
            }
        }
    }
}

test "Vulkan rmsnorm, rope, silu_gelu_mul, and kv_write_f16+attention_f16 match ScalarRef" {
    const ref_scalar = @import("../ref/scalar.zig");
    const rope_mod = @import("../cpu/rope.zig");
    const gpa = std.testing.allocator;
    const dev = try initTestDevice(gpa);
    defer dev.deinit();

    var prng = std.Random.DefaultPrng.init(808);
    const r = prng.random();

    // 1. rmsnorm (weighted + weightless in-place)
    {
        const n_vecs: usize = 3;
        const dim: usize = 128;
        var x: [n_vecs * dim]f32 = undefined;
        var w: [dim]f32 = undefined;
        for (&x) |*v| v.* = r.floatNorm(f32) * 2.0;
        for (&w) |*v| v.* = 0.5 + r.float(f32);

        var gpu_x = try dev.allocUpload(std.mem.sliceAsBytes(&x));
        defer gpu_x.deinit(dev);
        var gpu_w = try dev.allocUpload(std.mem.sliceAsBytes(&w));
        defer gpu_w.deinit(dev);
        var gpu_out = try dev.allocBuffer(x.len * @sizeOf(f32));
        defer gpu_out.deinit(dev);

        try dev.beginCmd();
        const p1: RmsnormPush = .{ .n_vecs = n_vecs, .dim = dim, .has_weight = 1, .eps = 1e-5 };
        try dev.dispatch(.rmsnorm, &.{ gpu_x.buf, gpu_w.buf, gpu_out.buf }, std.mem.asBytes(&p1), n_vecs, 1, 1);
        try dev.endAndSubmit();

        var got: [n_vecs * dim]f32 = undefined;
        try gpu_out.download(dev, std.mem.sliceAsBytes(&got));
        for (0..n_vecs) |t| {
            var ref_v: [dim]f32 = undefined;
            ref_scalar.rmsnorm(&ref_v, x[t * dim ..][0..dim], &w, 1e-5);
            for (ref_v, got[t * dim ..][0..dim]) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }

        // In-place weightless
        try dev.beginCmd();
        const p2: RmsnormPush = .{ .n_vecs = n_vecs, .dim = dim, .has_weight = 0, .eps = 1e-5 };
        try dev.dispatch(.rmsnorm, &.{ gpu_x.buf, gpu_w.buf, gpu_x.buf }, std.mem.asBytes(&p2), n_vecs, 1, 1);
        try dev.endAndSubmit();

        try gpu_x.download(dev, std.mem.sliceAsBytes(&got));
        for (0..n_vecs) |t| {
            var ref_v: [dim]f32 = undefined;
            ref_scalar.rmsnorm(&ref_v, x[t * dim ..][0..dim], null, 1e-5);
            for (ref_v, got[t * dim ..][0..dim]) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }

    // 2. rope (standard and NeoX)
    {
        const nt: usize = 2;
        const n_heads: usize = 3;
        const hd: usize = 64;
        const n_rot: usize = 64;
        var inv_freq: [n_rot / 2]f32 = undefined;
        rope_mod.ropeFreqs(10000.0, 1.0, null, &inv_freq);
        var cs: [nt * n_rot]f32 = undefined;
        rope_mod.precomputeRopeTable(&cs, &inv_freq, 11, nt, n_rot);

        var orig: [nt * n_heads * hd]f32 = undefined;
        for (&orig) |*v| v.* = r.floatNorm(f32);

        for ([_]bool{ false, true }) |neox| {
            var ref_v = orig;
            for (0..nt) |t| ref_scalar.applyRope(ref_v[t * n_heads * hd ..][0 .. n_heads * hd], &inv_freq, 11 + t, hd, n_rot, neox);

            var gpu_v = try dev.allocUpload(std.mem.sliceAsBytes(&orig));
            defer gpu_v.deinit(dev);
            var gpu_cs = try dev.allocUpload(std.mem.sliceAsBytes(&cs));
            defer gpu_cs.deinit(dev);

            try dev.beginCmd();
            const pr: RopePush = .{
                .nt = nt,
                .n_heads = n_heads,
                .head_dim = hd,
                .n_rot = n_rot,
                .neox = @intFromBool(neox),
                .cs_stride = n_rot,
            };
            const gx: u32 = @intCast((n_heads * (n_rot / 2) + 63) / 64);
            try dev.dispatch(.rope, &.{ gpu_v.buf, gpu_cs.buf }, std.mem.asBytes(&pr), gx, nt, 1);
            try dev.endAndSubmit();

            var got: [nt * n_heads * hd]f32 = undefined;
            try gpu_v.download(dev, std.mem.sliceAsBytes(&got));
            for (ref_v, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }

    // 3. silu_gelu_mul
    {
        const n: usize = 137;
        var g: [n]f32 = undefined;
        var u: [n]f32 = undefined;
        for (&g, &u) |*gv, *uv| {
            gv.* = r.floatNorm(f32) * 5.0;
            uv.* = r.floatNorm(f32);
        }

        for ([_]bool{ false, true }) |is_gelu| {
            var ref_out: [n]f32 = undefined;
            if (is_gelu) ref_scalar.geluMul(&ref_out, &g, &u) else ref_scalar.siluMul(&ref_out, &g, &u);

            var gpu_g = try dev.allocUpload(std.mem.sliceAsBytes(&g));
            defer gpu_g.deinit(dev);
            var gpu_u = try dev.allocUpload(std.mem.sliceAsBytes(&u));
            defer gpu_u.deinit(dev);

            try dev.beginCmd();
            const ps: SiluGeluPush = .{ .n = n, .is_gelu = @intFromBool(is_gelu) };
            try dev.dispatch(.silu_gelu_mul, &.{ gpu_g.buf, gpu_u.buf }, std.mem.asBytes(&ps), (n + 63) / 64, 1, 1);
            try dev.endAndSubmit();

            var got: [n]f32 = undefined;
            try gpu_g.download(dev, std.mem.sliceAsBytes(&got));
            for (ref_out, got) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }

    // 4. kv_write_f16 + attention_f16 (causal + sliding window)
    {
        const seq_len: usize = 6;
        const n_heads: usize = 4;
        const n_kv: usize = 2;
        const hd: usize = 64;
        const slot_max: usize = 16;

        var q_all: [seq_len * n_heads * hd]f32 = undefined;
        var k_all: [seq_len * n_kv * hd]f32 = undefined;
        var v_all: [seq_len * n_kv * hd]f32 = undefined;
        for (&q_all) |*x| x.* = r.floatNorm(f32) * 0.5;
        for (&k_all) |*x| x.* = r.floatNorm(f32) * 0.5;
        for (&v_all) |*x| x.* = r.floatNorm(f32) * 0.5;

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        var gpu_q = try dev.allocUpload(std.mem.sliceAsBytes(&q_all));
        defer gpu_q.deinit(dev);
        var gpu_k = try dev.allocUpload(std.mem.sliceAsBytes(&k_all));
        defer gpu_k.deinit(dev);
        var gpu_v = try dev.allocUpload(std.mem.sliceAsBytes(&v_all));
        defer gpu_v.deinit(dev);
        var gpu_kc = try dev.allocBuffer(n_kv * slot_max * (hd / 2) * @sizeOf(u32));
        defer gpu_kc.deinit(dev);
        var gpu_vc = try dev.allocBuffer(n_kv * slot_max * (hd / 2) * @sizeOf(u32));
        defer gpu_vc.deinit(dev);
        var gpu_att = try dev.allocBuffer(q_all.len * @sizeOf(f32));
        defer gpu_att.deinit(dev);

        try dev.beginCmd();
        const kwp: KvWritePush = .{
            .nt = seq_len,
            .n_kv_heads = n_kv,
            .head_dim = hd,
            .pos0 = 0,
            .slot_max_pos = slot_max,
            .is_swa = 0,
            .k_slot_u32_off = 0,
            .v_slot_u32_off = 0,
        };
        try dev.dispatch(.kv_write_f16, &.{ gpu_k.buf, gpu_v.buf, gpu_kc.buf, gpu_vc.buf }, std.mem.asBytes(&kwp), @intCast((n_kv * (hd / 2) + 63) / 64), seq_len, 1);

        const ap: AttnPush = .{
            .nt = seq_len,
            .n_heads = n_heads,
            .n_kv_heads = n_kv,
            .head_dim = hd,
            .pos0 = 0,
            .window = 3,
            .slot_max_pos = slot_max,
            .is_swa = 0,
            .k_slot_u32_off = 0,
            .v_slot_u32_off = 0,
            .attn_scale = scale,
        };
        try dev.dispatch(.attention_f16, &.{ gpu_q.buf, gpu_kc.buf, gpu_vc.buf, gpu_att.buf }, std.mem.asBytes(&ap), n_heads, seq_len, 1);
        try dev.endAndSubmit();

        var got_att: [seq_len * n_heads * hd]f32 = undefined;
        try gpu_att.download(dev, std.mem.sliceAsBytes(&got_att));

        for (0..seq_len) |t| {
            var ref_att: [n_heads * hd]f32 = undefined;
            ref_scalar.attentionCausal(
                q_all[t * n_heads * hd ..][0 .. n_heads * hd],
                &k_all,
                &v_all,
                &ref_att,
                n_heads,
                n_kv,
                hd,
                seq_len,
                t,
                3,
                scale,
            );
            for (ref_att, got_att[t * n_heads * hd ..][0 .. n_heads * hd]) |a, b| {
                try std.testing.expectApproxEqAbs(a, b, 2e-3);
            }
        }
    }
}
