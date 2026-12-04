//! Minimal pure-Zig Vulkan 1.1 C ABI definitions and dynamic loader (`libvulkan.so.1` / `vulkan-1.dll`).
//!
//! Zero `@cImport` and zero compile-time header dependencies.

const std = @import("std");
const builtin = @import("builtin");

pub const cc: std.builtin.CallingConvention = if (builtin.os.tag == .windows) .winapi else .c;

pub const Bool32 = u32;
pub const Flags = u32;
pub const DeviceSize = u64;
pub const Result = i32;

pub const TRUE: Bool32 = 1;
pub const FALSE: Bool32 = 0;
pub const SUCCESS: Result = 0;
pub const WHOLE_SIZE: DeviceSize = std.math.maxInt(u64);

pub const API_VERSION_1_1: u32 = (1 << 22) | (1 << 12);

pub const Instance = *opaque {};
pub const PhysicalDevice = *opaque {};
pub const Device = *opaque {};
pub const Queue = *opaque {};
pub const CommandBuffer = *opaque {};

pub const DeviceMemory = u64;
pub const Buffer = u64;
pub const ShaderModule = u64;
pub const DescriptorSetLayout = u64;
pub const PipelineLayout = u64;
pub const DescriptorPool = u64;
pub const DescriptorSet = u64;
pub const Pipeline = u64;
pub const CommandPool = u64;
pub const Fence = u64;

pub const NULL_HANDLE: u64 = 0;

// Structure types
pub const STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

// Flags & enums
pub const QUEUE_COMPUTE_BIT: Flags = 0x00000002;
pub const QUEUE_TRANSFER_BIT: Flags = 0x00000004;

pub const PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

pub const MEMORY_PROPERTY_DEVICE_LOCAL_BIT: Flags = 0x00000001;
pub const MEMORY_PROPERTY_HOST_VISIBLE_BIT: Flags = 0x00000002;
pub const MEMORY_PROPERTY_HOST_COHERENT_BIT: Flags = 0x00000004;

pub const BUFFER_USAGE_TRANSFER_SRC_BIT: Flags = 0x00000001;
pub const BUFFER_USAGE_TRANSFER_DST_BIT: Flags = 0x00000002;
pub const BUFFER_USAGE_STORAGE_BUFFER_BIT: Flags = 0x00000020;

pub const SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const SHADER_STAGE_COMPUTE_BIT: Flags = 0x00000020;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: Flags = 0x00000002;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: Flags = 0x00000001;
pub const PIPELINE_STAGE_COMPUTE_SHADER_BIT: Flags = 0x00000800;
pub const PIPELINE_STAGE_TRANSFER_BIT: Flags = 0x00001000;
pub const ACCESS_SHADER_READ_BIT: Flags = 0x00000020;
pub const ACCESS_SHADER_WRITE_BIT: Flags = 0x00000040;
pub const ACCESS_TRANSFER_READ_BIT: Flags = 0x00000800;
pub const ACCESS_TRANSFER_WRITE_BIT: Flags = 0x00001000;

pub const ApplicationInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_APPLICATION_INFO,
    pNext: ?*const anyopaque = null,
    pApplicationName: ?[*:0]const u8 = null,
    applicationVersion: u32 = 0,
    pEngineName: ?[*:0]const u8 = null,
    engineVersion: u32 = 0,
    apiVersion: u32 = API_VERSION_1_1,
};

pub const InstanceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    pApplicationInfo: ?*const ApplicationInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
};

pub const PhysicalDeviceProperties = extern struct {
    apiVersion: u32 = 0,
    driverVersion: u32 = 0,
    vendorID: u32 = 0,
    deviceID: u32 = 0,
    deviceType: u32 = 0,
    deviceName: [256]u8 = @splat(0),
    pipelineCacheUUID: [16]u8 = @splat(0),
    _tail_limits_and_sparse: [768]u8 = @splat(0),
};

pub const QueueFamilyProperties = extern struct {
    queueFlags: Flags = 0,
    queueCount: u32 = 0,
    timestampValidBits: u32 = 0,
    minImageTransferGranularity: [3]u32 = .{ 0, 0, 0 },
};

pub const MemoryType = extern struct {
    propertyFlags: Flags = 0,
    heapIndex: u32 = 0,
};

pub const MemoryHeap = extern struct {
    size: DeviceSize = 0,
    flags: Flags = 0,
};

pub const PhysicalDeviceMemoryProperties = extern struct {
    memoryTypeCount: u32 = 0,
    memoryTypes: [32]MemoryType = @splat(.{}),
    memoryHeapCount: u32 = 0,
    memoryHeaps: [16]MemoryHeap = @splat(.{}),
};

pub const DeviceQueueCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    queueFamilyIndex: u32 = 0,
    queueCount: u32 = 1,
    pQueuePriorities: *const f32,
};

pub const DeviceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    queueCreateInfoCount: u32 = 0,
    pQueueCreateInfos: ?[*]const DeviceQueueCreateInfo = null,
    enabledLayerCount: u32 = 0,
    ppEnabledLayerNames: ?[*]const [*:0]const u8 = null,
    enabledExtensionCount: u32 = 0,
    ppEnabledExtensionNames: ?[*]const [*:0]const u8 = null,
    pEnabledFeatures: ?*const anyopaque = null,
};

pub const BufferCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_BUFFER_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    size: DeviceSize,
    usage: Flags,
    sharingMode: u32 = SHARING_MODE_EXCLUSIVE,
    queueFamilyIndexCount: u32 = 0,
    pQueueFamilyIndices: ?[*]const u32 = null,
};

pub const MemoryRequirements = extern struct {
    size: DeviceSize = 0,
    alignment: DeviceSize = 0,
    memoryTypeBits: u32 = 0,
};

pub const MemoryAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    allocationSize: DeviceSize,
    memoryTypeIndex: u32,
};

pub const ShaderModuleCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    codeSize: usize,
    pCode: [*]const u32,
};

pub const DescriptorSetLayoutBinding = extern struct {
    binding: u32,
    descriptorType: u32 = DESCRIPTOR_TYPE_STORAGE_BUFFER,
    descriptorCount: u32 = 1,
    stageFlags: Flags = SHADER_STAGE_COMPUTE_BIT,
    pImmutableSamplers: ?*const anyopaque = null,
};

pub const DescriptorSetLayoutCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    bindingCount: u32,
    pBindings: [*]const DescriptorSetLayoutBinding,
};

pub const PushConstantRange = extern struct {
    stageFlags: Flags = SHADER_STAGE_COMPUTE_BIT,
    offset: u32 = 0,
    size: u32,
};

pub const PipelineLayoutCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    setLayoutCount: u32,
    pSetLayouts: [*]const DescriptorSetLayout,
    pushConstantRangeCount: u32,
    pPushConstantRanges: ?[*]const PushConstantRange,
};

pub const PipelineShaderStageCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    stage: Flags = SHADER_STAGE_COMPUTE_BIT,
    module: ShaderModule,
    pName: [*:0]const u8 = "main",
    pSpecializationInfo: ?*const anyopaque = null,
};

pub const ComputePipelineCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    stage: PipelineShaderStageCreateInfo,
    layout: PipelineLayout,
    basePipelineHandle: Pipeline = NULL_HANDLE,
    basePipelineIndex: i32 = -1,
};

pub const DescriptorPoolSize = extern struct {
    type: u32 = DESCRIPTOR_TYPE_STORAGE_BUFFER,
    descriptorCount: u32,
};

pub const DescriptorPoolCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
    maxSets: u32,
    poolSizeCount: u32,
    pPoolSizes: [*]const DescriptorPoolSize,
};

pub const DescriptorSetAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    descriptorPool: DescriptorPool,
    descriptorSetCount: u32 = 1,
    pSetLayouts: *const DescriptorSetLayout,
};

pub const DescriptorBufferInfo = extern struct {
    buffer: Buffer,
    offset: DeviceSize = 0,
    range: DeviceSize = WHOLE_SIZE,
};

pub const WriteDescriptorSet = extern struct {
    sType: u32 = STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    pNext: ?*const anyopaque = null,
    dstSet: DescriptorSet,
    dstBinding: u32,
    dstArrayElement: u32 = 0,
    descriptorCount: u32 = 1,
    descriptorType: u32 = DESCRIPTOR_TYPE_STORAGE_BUFFER,
    pImageInfo: ?*const anyopaque = null,
    pBufferInfo: *const DescriptorBufferInfo,
    pTexelBufferView: ?*const anyopaque = null,
};

pub const CommandPoolCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
    queueFamilyIndex: u32,
};

pub const CommandBufferAllocateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    pNext: ?*const anyopaque = null,
    commandPool: CommandPool,
    level: u32 = COMMAND_BUFFER_LEVEL_PRIMARY,
    commandBufferCount: u32 = 1,
};

pub const CommandBufferBeginInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    pInheritanceInfo: ?*const anyopaque = null,
};

pub const MemoryBarrier = extern struct {
    sType: u32 = STRUCTURE_TYPE_MEMORY_BARRIER,
    pNext: ?*const anyopaque = null,
    srcAccessMask: Flags,
    dstAccessMask: Flags,
};

pub const BufferCopy = extern struct {
    srcOffset: DeviceSize = 0,
    dstOffset: DeviceSize = 0,
    size: DeviceSize,
};

pub const SubmitInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_SUBMIT_INFO,
    pNext: ?*const anyopaque = null,
    waitSemaphoreCount: u32 = 0,
    pWaitSemaphores: ?*const anyopaque = null,
    pWaitDstStageMask: ?*const Flags = null,
    commandBufferCount: u32 = 1,
    pCommandBuffers: [*]const CommandBuffer,
    signalSemaphoreCount: u32 = 0,
    pSignalSemaphores: ?*const anyopaque = null,
};

pub const FenceCreateInfo = extern struct {
    sType: u32 = STRUCTURE_TYPE_FENCE_CREATE_INFO,
    pNext: ?*const anyopaque = null,
    flags: Flags = 0,
};

// Function pointer types
pub const PfnVoidFunction = *const fn () callconv(cc) void;
pub const PfnGetInstanceProcAddr = *const fn (?Instance, [*:0]const u8) callconv(cc) ?PfnVoidFunction;
pub const PfnGetDeviceProcAddr = *const fn (Device, [*:0]const u8) callconv(cc) ?PfnVoidFunction;

pub const PfnCreateInstance = *const fn (*const InstanceCreateInfo, ?*const anyopaque, *Instance) callconv(cc) Result;
pub const PfnDestroyInstance = *const fn (Instance, ?*const anyopaque) callconv(cc) void;
pub const PfnEnumeratePhysicalDevices = *const fn (Instance, *u32, ?[*]PhysicalDevice) callconv(cc) Result;
pub const PfnGetPhysicalDeviceProperties = *const fn (PhysicalDevice, *PhysicalDeviceProperties) callconv(cc) void;
pub const PfnGetPhysicalDeviceQueueFamilyProperties = *const fn (PhysicalDevice, *u32, ?[*]QueueFamilyProperties) callconv(cc) void;
pub const PfnGetPhysicalDeviceMemoryProperties = *const fn (PhysicalDevice, *PhysicalDeviceMemoryProperties) callconv(cc) void;
pub const PfnCreateDevice = *const fn (PhysicalDevice, *const DeviceCreateInfo, ?*const anyopaque, *Device) callconv(cc) Result;

pub const PfnDestroyDevice = *const fn (Device, ?*const anyopaque) callconv(cc) void;
pub const PfnGetDeviceQueue = *const fn (Device, u32, u32, *Queue) callconv(cc) void;
pub const PfnCreateBuffer = *const fn (Device, *const BufferCreateInfo, ?*const anyopaque, *Buffer) callconv(cc) Result;
pub const PfnDestroyBuffer = *const fn (Device, Buffer, ?*const anyopaque) callconv(cc) void;
pub const PfnGetBufferMemoryRequirements = *const fn (Device, Buffer, *MemoryRequirements) callconv(cc) void;
pub const PfnAllocateMemory = *const fn (Device, *const MemoryAllocateInfo, ?*const anyopaque, *DeviceMemory) callconv(cc) Result;
pub const PfnFreeMemory = *const fn (Device, DeviceMemory, ?*const anyopaque) callconv(cc) void;
pub const PfnBindBufferMemory = *const fn (Device, Buffer, DeviceMemory, DeviceSize) callconv(cc) Result;
pub const PfnMapMemory = *const fn (Device, DeviceMemory, DeviceSize, DeviceSize, Flags, *?*anyopaque) callconv(cc) Result;
pub const PfnUnmapMemory = *const fn (Device, DeviceMemory) callconv(cc) void;
pub const PfnCreateShaderModule = *const fn (Device, *const ShaderModuleCreateInfo, ?*const anyopaque, *ShaderModule) callconv(cc) Result;
pub const PfnDestroyShaderModule = *const fn (Device, ShaderModule, ?*const anyopaque) callconv(cc) void;
pub const PfnCreateDescriptorSetLayout = *const fn (Device, *const DescriptorSetLayoutCreateInfo, ?*const anyopaque, *DescriptorSetLayout) callconv(cc) Result;
pub const PfnDestroyDescriptorSetLayout = *const fn (Device, DescriptorSetLayout, ?*const anyopaque) callconv(cc) void;
pub const PfnCreatePipelineLayout = *const fn (Device, *const PipelineLayoutCreateInfo, ?*const anyopaque, *PipelineLayout) callconv(cc) Result;
pub const PfnDestroyPipelineLayout = *const fn (Device, PipelineLayout, ?*const anyopaque) callconv(cc) void;
pub const PfnCreateComputePipelines = *const fn (Device, u64, u32, [*]const ComputePipelineCreateInfo, ?*const anyopaque, [*]Pipeline) callconv(cc) Result;
pub const PfnDestroyPipeline = *const fn (Device, Pipeline, ?*const anyopaque) callconv(cc) void;
pub const PfnCreateDescriptorPool = *const fn (Device, *const DescriptorPoolCreateInfo, ?*const anyopaque, *DescriptorPool) callconv(cc) Result;
pub const PfnDestroyDescriptorPool = *const fn (Device, DescriptorPool, ?*const anyopaque) callconv(cc) void;
pub const PfnResetDescriptorPool = *const fn (Device, DescriptorPool, Flags) callconv(cc) Result;
pub const PfnAllocateDescriptorSets = *const fn (Device, *const DescriptorSetAllocateInfo, *DescriptorSet) callconv(cc) Result;
pub const PfnUpdateDescriptorSets = *const fn (Device, u32, [*]const WriteDescriptorSet, u32, ?*const anyopaque) callconv(cc) void;
pub const PfnCreateCommandPool = *const fn (Device, *const CommandPoolCreateInfo, ?*const anyopaque, *CommandPool) callconv(cc) Result;
pub const PfnDestroyCommandPool = *const fn (Device, CommandPool, ?*const anyopaque) callconv(cc) void;
pub const PfnAllocateCommandBuffers = *const fn (Device, *const CommandBufferAllocateInfo, [*]CommandBuffer) callconv(cc) Result;
pub const PfnBeginCommandBuffer = *const fn (CommandBuffer, *const CommandBufferBeginInfo) callconv(cc) Result;
pub const PfnEndCommandBuffer = *const fn (CommandBuffer) callconv(cc) Result;
pub const PfnResetCommandBuffer = *const fn (CommandBuffer, Flags) callconv(cc) Result;
pub const PfnCmdBindPipeline = *const fn (CommandBuffer, u32, Pipeline) callconv(cc) void;
pub const PfnCmdBindDescriptorSets = *const fn (CommandBuffer, u32, PipelineLayout, u32, u32, [*]const DescriptorSet, u32, ?[*]const u32) callconv(cc) void;
pub const PfnCmdPushConstants = *const fn (CommandBuffer, PipelineLayout, Flags, u32, u32, *const anyopaque) callconv(cc) void;
pub const PfnCmdDispatch = *const fn (CommandBuffer, u32, u32, u32) callconv(cc) void;
pub const PfnCmdPipelineBarrier = *const fn (CommandBuffer, Flags, Flags, Flags, u32, ?[*]const MemoryBarrier, u32, ?*const anyopaque, u32, ?*const anyopaque) callconv(cc) void;
pub const PfnCmdCopyBuffer = *const fn (CommandBuffer, Buffer, Buffer, u32, [*]const BufferCopy) callconv(cc) void;
pub const PfnCreateFence = *const fn (Device, *const FenceCreateInfo, ?*const anyopaque, *Fence) callconv(cc) Result;
pub const PfnDestroyFence = *const fn (Device, Fence, ?*const anyopaque) callconv(cc) void;
pub const PfnWaitForFences = *const fn (Device, u32, [*]const Fence, Bool32, u64) callconv(cc) Result;
pub const PfnResetFences = *const fn (Device, u32, [*]const Fence) callconv(cc) Result;
pub const PfnQueueSubmit = *const fn (Queue, u32, [*]const SubmitInfo, Fence) callconv(cc) Result;

pub const InstanceDispatch = struct {
    destroyInstance: PfnDestroyInstance,
    enumeratePhysicalDevices: PfnEnumeratePhysicalDevices,
    getPhysicalDeviceProperties: PfnGetPhysicalDeviceProperties,
    getPhysicalDeviceQueueFamilyProperties: PfnGetPhysicalDeviceQueueFamilyProperties,
    getPhysicalDeviceMemoryProperties: PfnGetPhysicalDeviceMemoryProperties,
    createDevice: PfnCreateDevice,
    getDeviceProcAddr: PfnGetDeviceProcAddr,
};

pub const DeviceDispatch = struct {
    destroyDevice: PfnDestroyDevice,
    getDeviceQueue: PfnGetDeviceQueue,
    createBuffer: PfnCreateBuffer,
    destroyBuffer: PfnDestroyBuffer,
    getBufferMemoryRequirements: PfnGetBufferMemoryRequirements,
    allocateMemory: PfnAllocateMemory,
    freeMemory: PfnFreeMemory,
    bindBufferMemory: PfnBindBufferMemory,
    mapMemory: PfnMapMemory,
    unmapMemory: PfnUnmapMemory,
    createShaderModule: PfnCreateShaderModule,
    destroyShaderModule: PfnDestroyShaderModule,
    createDescriptorSetLayout: PfnCreateDescriptorSetLayout,
    destroyDescriptorSetLayout: PfnDestroyDescriptorSetLayout,
    createPipelineLayout: PfnCreatePipelineLayout,
    destroyPipelineLayout: PfnDestroyPipelineLayout,
    createComputePipelines: PfnCreateComputePipelines,
    destroyPipeline: PfnDestroyPipeline,
    createDescriptorPool: PfnCreateDescriptorPool,
    destroyDescriptorPool: PfnDestroyDescriptorPool,
    resetDescriptorPool: PfnResetDescriptorPool,
    allocateDescriptorSets: PfnAllocateDescriptorSets,
    updateDescriptorSets: PfnUpdateDescriptorSets,
    createCommandPool: PfnCreateCommandPool,
    destroyCommandPool: PfnDestroyCommandPool,
    allocateCommandBuffers: PfnAllocateCommandBuffers,
    beginCommandBuffer: PfnBeginCommandBuffer,
    endCommandBuffer: PfnEndCommandBuffer,
    resetCommandBuffer: PfnResetCommandBuffer,
    cmdBindPipeline: PfnCmdBindPipeline,
    cmdBindDescriptorSets: PfnCmdBindDescriptorSets,
    cmdPushConstants: PfnCmdPushConstants,
    cmdDispatch: PfnCmdDispatch,
    cmdPipelineBarrier: PfnCmdPipelineBarrier,
    cmdCopyBuffer: PfnCmdCopyBuffer,
    createFence: PfnCreateFence,
    destroyFence: PfnDestroyFence,
    waitForFences: PfnWaitForFences,
    resetFences: PfnResetFences,
    queueSubmit: PfnQueueSubmit,
};

const LibHandle = if (builtin.os.tag == .windows) struct {
    const HMODULE = *anyopaque;
    extern "kernel32" fn LoadLibraryA(lpLibFileName: [*:0]const u8) callconv(.winapi) ?HMODULE;
    extern "kernel32" fn GetProcAddress(hModule: HMODULE, lpProcName: [*:0]const u8) callconv(.winapi) ?*const anyopaque;
    extern "kernel32" fn FreeLibrary(hLibModule: HMODULE) callconv(.winapi) i32;

    handle: HMODULE,

    pub fn openZ(name: [*:0]const u8) !@This() {
        const h = LoadLibraryA(name) orelse return error.VulkanLibraryNotFound;
        return .{ .handle = h };
    }

    pub fn close(self: *@This()) void {
        _ = FreeLibrary(self.handle);
    }

    pub fn lookup(self: *@This(), comptime T: type, name: [:0]const u8) ?T {
        const raw = GetProcAddress(self.handle, name.ptr) orelse return null;
        return @ptrCast(raw);
    }
} else std.DynLib;

pub const Loader = struct {
    lib: LibHandle,
    getInstanceProcAddr: PfnGetInstanceProcAddr,
    createInstance: PfnCreateInstance,

    pub fn open() !Loader {
        const lib_names: []const [:0]const u8 = switch (builtin.os.tag) {
            .windows => &.{"vulkan-1.dll"},
            .macos => &.{ "libvulkan.1.dylib", "libMoltenVK.dylib" },
            else => &.{ "libvulkan.so.1", "libvulkan.so" },
        };
        var lib: LibHandle = blk: {
            for (lib_names) |name| {
                if (LibHandle.openZ(name.ptr)) |opened| break :blk opened else |_| {}
            }
            return error.VulkanLibraryNotFound;
        };
        errdefer lib.close();

        const gipa = lib.lookup(PfnGetInstanceProcAddr, "vkGetInstanceProcAddr") orelse return error.VulkanSymbolMissing;
        const raw_ci = gipa(null, "vkCreateInstance") orelse return error.VulkanSymbolMissing;
        return .{
            .lib = lib,
            .getInstanceProcAddr = gipa,
            .createInstance = @ptrCast(raw_ci),
        };
    }

    pub fn close(self: *Loader) void {
        self.lib.close();
    }

    fn loadInstFn(self: *const Loader, inst: Instance, comptime T: type, name: [*:0]const u8) !T {
        const raw = self.getInstanceProcAddr(inst, name) orelse return error.VulkanSymbolMissing;
        return @ptrCast(raw);
    }

    pub fn loadInstanceDispatch(self: *const Loader, inst: Instance) !InstanceDispatch {
        return .{
            .destroyInstance = try self.loadInstFn(inst, PfnDestroyInstance, "vkDestroyInstance"),
            .enumeratePhysicalDevices = try self.loadInstFn(inst, PfnEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices"),
            .getPhysicalDeviceProperties = try self.loadInstFn(inst, PfnGetPhysicalDeviceProperties, "vkGetPhysicalDeviceProperties"),
            .getPhysicalDeviceQueueFamilyProperties = try self.loadInstFn(inst, PfnGetPhysicalDeviceQueueFamilyProperties, "vkGetPhysicalDeviceQueueFamilyProperties"),
            .getPhysicalDeviceMemoryProperties = try self.loadInstFn(inst, PfnGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties"),
            .createDevice = try self.loadInstFn(inst, PfnCreateDevice, "vkCreateDevice"),
            .getDeviceProcAddr = try self.loadInstFn(inst, PfnGetDeviceProcAddr, "vkGetDeviceProcAddr"),
        };
    }

    pub fn loadDeviceDispatch(inst_d: *const InstanceDispatch, dev: Device) !DeviceDispatch {
        const load = struct {
            fn f(gdpa: PfnGetDeviceProcAddr, d: Device, comptime T: type, name: [*:0]const u8) !T {
                const raw = gdpa(d, name) orelse return error.VulkanSymbolMissing;
                return @ptrCast(raw);
            }
        }.f;
        const gdpa = inst_d.getDeviceProcAddr;
        return .{
            .destroyDevice = try load(gdpa, dev, PfnDestroyDevice, "vkDestroyDevice"),
            .getDeviceQueue = try load(gdpa, dev, PfnGetDeviceQueue, "vkGetDeviceQueue"),
            .createBuffer = try load(gdpa, dev, PfnCreateBuffer, "vkCreateBuffer"),
            .destroyBuffer = try load(gdpa, dev, PfnDestroyBuffer, "vkDestroyBuffer"),
            .getBufferMemoryRequirements = try load(gdpa, dev, PfnGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements"),
            .allocateMemory = try load(gdpa, dev, PfnAllocateMemory, "vkAllocateMemory"),
            .freeMemory = try load(gdpa, dev, PfnFreeMemory, "vkFreeMemory"),
            .bindBufferMemory = try load(gdpa, dev, PfnBindBufferMemory, "vkBindBufferMemory"),
            .mapMemory = try load(gdpa, dev, PfnMapMemory, "vkMapMemory"),
            .unmapMemory = try load(gdpa, dev, PfnUnmapMemory, "vkUnmapMemory"),
            .createShaderModule = try load(gdpa, dev, PfnCreateShaderModule, "vkCreateShaderModule"),
            .destroyShaderModule = try load(gdpa, dev, PfnDestroyShaderModule, "vkDestroyShaderModule"),
            .createDescriptorSetLayout = try load(gdpa, dev, PfnCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout"),
            .destroyDescriptorSetLayout = try load(gdpa, dev, PfnDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout"),
            .createPipelineLayout = try load(gdpa, dev, PfnCreatePipelineLayout, "vkCreatePipelineLayout"),
            .destroyPipelineLayout = try load(gdpa, dev, PfnDestroyPipelineLayout, "vkDestroyPipelineLayout"),
            .createComputePipelines = try load(gdpa, dev, PfnCreateComputePipelines, "vkCreateComputePipelines"),
            .destroyPipeline = try load(gdpa, dev, PfnDestroyPipeline, "vkDestroyPipeline"),
            .createDescriptorPool = try load(gdpa, dev, PfnCreateDescriptorPool, "vkCreateDescriptorPool"),
            .destroyDescriptorPool = try load(gdpa, dev, PfnDestroyDescriptorPool, "vkDestroyDescriptorPool"),
            .resetDescriptorPool = try load(gdpa, dev, PfnResetDescriptorPool, "vkResetDescriptorPool"),
            .allocateDescriptorSets = try load(gdpa, dev, PfnAllocateDescriptorSets, "vkAllocateDescriptorSets"),
            .updateDescriptorSets = try load(gdpa, dev, PfnUpdateDescriptorSets, "vkUpdateDescriptorSets"),
            .createCommandPool = try load(gdpa, dev, PfnCreateCommandPool, "vkCreateCommandPool"),
            .destroyCommandPool = try load(gdpa, dev, PfnDestroyCommandPool, "vkDestroyCommandPool"),
            .allocateCommandBuffers = try load(gdpa, dev, PfnAllocateCommandBuffers, "vkAllocateCommandBuffers"),
            .beginCommandBuffer = try load(gdpa, dev, PfnBeginCommandBuffer, "vkBeginCommandBuffer"),
            .endCommandBuffer = try load(gdpa, dev, PfnEndCommandBuffer, "vkEndCommandBuffer"),
            .resetCommandBuffer = try load(gdpa, dev, PfnResetCommandBuffer, "vkResetCommandBuffer"),
            .cmdBindPipeline = try load(gdpa, dev, PfnCmdBindPipeline, "vkCmdBindPipeline"),
            .cmdBindDescriptorSets = try load(gdpa, dev, PfnCmdBindDescriptorSets, "vkCmdBindDescriptorSets"),
            .cmdPushConstants = try load(gdpa, dev, PfnCmdPushConstants, "vkCmdPushConstants"),
            .cmdDispatch = try load(gdpa, dev, PfnCmdDispatch, "vkCmdDispatch"),
            .cmdPipelineBarrier = try load(gdpa, dev, PfnCmdPipelineBarrier, "vkCmdPipelineBarrier"),
            .cmdCopyBuffer = try load(gdpa, dev, PfnCmdCopyBuffer, "vkCmdCopyBuffer"),
            .createFence = try load(gdpa, dev, PfnCreateFence, "vkCreateFence"),
            .destroyFence = try load(gdpa, dev, PfnDestroyFence, "vkDestroyFence"),
            .waitForFences = try load(gdpa, dev, PfnWaitForFences, "vkWaitForFences"),
            .resetFences = try load(gdpa, dev, PfnResetFences, "vkResetFences"),
            .queueSubmit = try load(gdpa, dev, PfnQueueSubmit, "vkQueueSubmit"),
        };
    }
};
