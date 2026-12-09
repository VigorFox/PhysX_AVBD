// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "PxVulkanCompute.h"

#ifdef PX_AVBD_SLANG_VULKAN

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace physx { namespace gpudevice {

namespace {
template <typename T>
uint64_t toU64(T h)
{
	return reinterpret_cast<uint64_t>(h);
}
template <typename T>
T fromU64(uint64_t v)
{
	return reinterpret_cast<T>(v);
}

#if defined(_WIN32)
using LibHandle = HMODULE;
LibHandle openVulkanLoader() { return LoadLibraryA("vulkan-1.dll"); }
void closeVulkanLoader(LibHandle h) { if(h) FreeLibrary(h); }
void* loadSymbol(LibHandle h, const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); }
#else
using LibHandle = void*;
LibHandle openVulkanLoader()
{
	void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if(!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
	return h;
}
void closeVulkanLoader(LibHandle h) { if(h) dlclose(h); }
void* loadSymbol(LibHandle h, const char* name) { return dlsym(h, name); }
#endif
} // namespace

struct VulkanComputeDevice::Impl
{
	LibHandle loader = nullptr;
	PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
	PFN_vkCreateInstance vkCreateInstance = nullptr;
	PFN_vkDestroyInstance vkDestroyInstance = nullptr;
	PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
	PFN_vkGetPhysicalDeviceProperties vkGetPhysicalDeviceProperties = nullptr;
	PFN_vkGetPhysicalDeviceFeatures vkGetPhysicalDeviceFeatures = nullptr;
	PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
	PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
	PFN_vkCreateDevice vkCreateDevice = nullptr;
	PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

	PFN_vkDestroyDevice vkDestroyDevice = nullptr;
	PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
	PFN_vkCreateBuffer vkCreateBuffer = nullptr;
	PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
	PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
	PFN_vkAllocateMemory vkAllocateMemory = nullptr;
	PFN_vkFreeMemory vkFreeMemory = nullptr;
	PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
	PFN_vkMapMemory vkMapMemory = nullptr;
	PFN_vkUnmapMemory vkUnmapMemory = nullptr;
	PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
	PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
	PFN_vkCreateDescriptorSetLayout vkCreateDescriptorSetLayout = nullptr;
	PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout = nullptr;
	PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
	PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
	PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
	PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
	PFN_vkCreateDescriptorPool vkCreateDescriptorPool = nullptr;
	PFN_vkDestroyDescriptorPool vkDestroyDescriptorPool = nullptr;
	PFN_vkAllocateDescriptorSets vkAllocateDescriptorSets = nullptr;
	PFN_vkUpdateDescriptorSets vkUpdateDescriptorSets = nullptr;
	PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
	PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
	PFN_vkResetCommandPool vkResetCommandPool = nullptr;
	PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
	PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
	PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
	PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
	PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
	PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
	PFN_vkCmdBindDescriptorSets vkCmdBindDescriptorSets = nullptr;
	PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
	PFN_vkCmdDispatch vkCmdDispatch = nullptr;
	PFN_vkCreateFence vkCreateFence = nullptr;
	PFN_vkDestroyFence vkDestroyFence = nullptr;
	PFN_vkWaitForFences vkWaitForFences = nullptr;
	PFN_vkResetFences vkResetFences = nullptr;
	PFN_vkQueueSubmit vkQueueSubmit = nullptr;
	PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;

	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queueFamily = ~0u;
	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkPhysicalDeviceMemoryProperties memProps = {};

	uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const
	{
		for(uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
			if((typeBits & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & required) == required)
				return i;
		return ~0u;
	}
};

VulkanComputeDevice::VulkanComputeDevice() = default;
VulkanComputeDevice::~VulkanComputeDevice() { release(); }

bool VulkanComputeDevice::initialize(bool requireFloat64)
{
	if(mDevice) return true;
	mImpl = new Impl();
	mImpl->loader = openVulkanLoader();
	if(!mImpl->loader)
	{
		release();
		return false;
	}
	mImpl->vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
		loadSymbol(mImpl->loader, "vkGetInstanceProcAddr"));
	if(!mImpl->vkGetInstanceProcAddr)
	{
		release();
		return false;
	}
	mImpl->vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
		mImpl->vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
	if(!mImpl->vkCreateInstance)
	{
		release();
		return false;
	}

	VkApplicationInfo app = {};
	app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
	app.pApplicationName = "PhysX_AVBD_Vulkan";
	app.apiVersion = VK_API_VERSION_1_2;

	VkInstanceCreateInfo instInfo = {};
	instInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
	instInfo.pApplicationInfo = &app;
	VkResult r = mImpl->vkCreateInstance(&instInfo, nullptr, &mImpl->instance);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}

#define LOAD_INST(fn) \
	mImpl->fn = reinterpret_cast<PFN_##fn>(mImpl->vkGetInstanceProcAddr(mImpl->instance, #fn)); \
	if(!mImpl->fn) { release(); return false; }

	LOAD_INST(vkDestroyInstance)
	LOAD_INST(vkEnumeratePhysicalDevices)
	LOAD_INST(vkGetPhysicalDeviceProperties)
	LOAD_INST(vkGetPhysicalDeviceFeatures)
	LOAD_INST(vkGetPhysicalDeviceMemoryProperties)
	LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties)
	LOAD_INST(vkCreateDevice)
	LOAD_INST(vkGetDeviceProcAddr)
#undef LOAD_INST

	uint32_t deviceCount = 0;
	r = mImpl->vkEnumeratePhysicalDevices(mImpl->instance, &deviceCount, nullptr);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS || deviceCount == 0)
	{
		release();
		return false;
	}
	std::vector<VkPhysicalDevice> devices(deviceCount);
	r = mImpl->vkEnumeratePhysicalDevices(mImpl->instance, &deviceCount, devices.data());
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}

	const char* adapterFilter = std::getenv("PHYSX_AVBD_GPU_ADAPTER");
	auto containsInsensitive = [](const char* haystack, const char* needle) -> bool {
		if(!needle || !needle[0]) return true;
		if(!haystack) return false;
		const size_t nlen = std::strlen(needle);
		for(const char* p = haystack; *p; ++p)
		{
			size_t k = 0;
			while(k < nlen && p[k] &&
				std::tolower(static_cast<unsigned char>(p[k])) == std::tolower(static_cast<unsigned char>(needle[k])))
				++k;
			if(k == nlen) return true;
		}
		return false;
	};

	int bestScore = -1;
	for(VkPhysicalDevice dev : devices)
	{
		VkPhysicalDeviceProperties props = {};
		VkPhysicalDeviceFeatures feats = {};
		mImpl->vkGetPhysicalDeviceProperties(dev, &props);
		mImpl->vkGetPhysicalDeviceFeatures(dev, &feats);
		if(requireFloat64 && !feats.shaderFloat64) continue;
		if(!containsInsensitive(props.deviceName, adapterFilter)) continue;

		uint32_t qCount = 0;
		mImpl->vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, nullptr);
		std::vector<VkQueueFamilyProperties> families(qCount);
		mImpl->vkGetPhysicalDeviceQueueFamilyProperties(dev, &qCount, families.data());

		uint32_t chosenQueue = ~0u;
		for(uint32_t i = 0; i < qCount; ++i)
		{
			if(families[i].queueFlags & VK_QUEUE_COMPUTE_BIT)
			{
				// Prefer a dedicated compute queue if available; otherwise any compute queue.
				if(chosenQueue == ~0u || !(families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT))
					chosenQueue = i;
			}
		}
		if(chosenQueue == ~0u) continue;

		int score = 1;
		if(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score = 100;
		else if(props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score = 50;
		if(score > bestScore)
		{
			bestScore = score;
			mImpl->physical = dev;
			mImpl->queueFamily = chosenQueue;
			std::strncpy(mDeviceName, props.deviceName, sizeof(mDeviceName) - 1);
			mDeviceName[sizeof(mDeviceName) - 1] = '\0';
			mMinStorageOffsetAlign = props.limits.minStorageBufferOffsetAlignment > 0
				? static_cast<size_t>(props.limits.minStorageBufferOffsetAlignment) : 256;
			mMaxWorkGroupInvocations = props.limits.maxComputeWorkGroupInvocations;
			mMaxSharedMemorySize = props.limits.maxComputeSharedMemorySize;
			mSupportsFloat64 = feats.shaderFloat64 != VK_FALSE;
		}
	}
	if(!mImpl->physical)
	{
		release();
		return false;
	}

	mImpl->vkGetPhysicalDeviceMemoryProperties(mImpl->physical, &mImpl->memProps);

	const float priority = 1.0f;
	VkDeviceQueueCreateInfo queueInfo = {};
	queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
	queueInfo.queueFamilyIndex = mImpl->queueFamily;
	queueInfo.queueCount = 1;
	queueInfo.pQueuePriorities = &priority;

	VkPhysicalDeviceFeatures enabledFeatures = {};
	enabledFeatures.shaderFloat64 = mSupportsFloat64 ? VK_TRUE : VK_FALSE;

	VkDeviceCreateInfo devInfo = {};
	devInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
	devInfo.queueCreateInfoCount = 1;
	devInfo.pQueueCreateInfos = &queueInfo;
	devInfo.pEnabledFeatures = &enabledFeatures;

	r = mImpl->vkCreateDevice(mImpl->physical, &devInfo, nullptr, &mImpl->device);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}
	mDevice = toU64(mImpl->device);

#define LOAD_DEV(fn) \
	mImpl->fn = reinterpret_cast<PFN_##fn>(mImpl->vkGetDeviceProcAddr(mImpl->device, #fn)); \
	if(!mImpl->fn) { release(); return false; }

	LOAD_DEV(vkDestroyDevice)
	LOAD_DEV(vkGetDeviceQueue)
	LOAD_DEV(vkCreateBuffer)
	LOAD_DEV(vkDestroyBuffer)
	LOAD_DEV(vkGetBufferMemoryRequirements)
	LOAD_DEV(vkAllocateMemory)
	LOAD_DEV(vkFreeMemory)
	LOAD_DEV(vkBindBufferMemory)
	LOAD_DEV(vkMapMemory)
	LOAD_DEV(vkUnmapMemory)
	LOAD_DEV(vkCreateShaderModule)
	LOAD_DEV(vkDestroyShaderModule)
	LOAD_DEV(vkCreateDescriptorSetLayout)
	LOAD_DEV(vkDestroyDescriptorSetLayout)
	LOAD_DEV(vkCreatePipelineLayout)
	LOAD_DEV(vkDestroyPipelineLayout)
	LOAD_DEV(vkCreateComputePipelines)
	LOAD_DEV(vkDestroyPipeline)
	LOAD_DEV(vkCreateDescriptorPool)
	LOAD_DEV(vkDestroyDescriptorPool)
	LOAD_DEV(vkAllocateDescriptorSets)
	LOAD_DEV(vkUpdateDescriptorSets)
	LOAD_DEV(vkCreateCommandPool)
	LOAD_DEV(vkDestroyCommandPool)
	LOAD_DEV(vkResetCommandPool)
	LOAD_DEV(vkAllocateCommandBuffers)
	LOAD_DEV(vkBeginCommandBuffer)
	LOAD_DEV(vkEndCommandBuffer)
	LOAD_DEV(vkCmdCopyBuffer)
	LOAD_DEV(vkCmdPipelineBarrier)
	LOAD_DEV(vkCmdBindPipeline)
	LOAD_DEV(vkCmdBindDescriptorSets)
	LOAD_DEV(vkCmdPushConstants)
	LOAD_DEV(vkCmdDispatch)
	LOAD_DEV(vkCreateFence)
	LOAD_DEV(vkDestroyFence)
	LOAD_DEV(vkWaitForFences)
	LOAD_DEV(vkResetFences)
	LOAD_DEV(vkQueueSubmit)
	LOAD_DEV(vkDeviceWaitIdle)
#undef LOAD_DEV

	mImpl->vkGetDeviceQueue(mImpl->device, mImpl->queueFamily, 0, &mImpl->queue);

	VkCommandPoolCreateInfo poolInfo = {};
	poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	poolInfo.queueFamilyIndex = mImpl->queueFamily;
	poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	r = mImpl->vkCreateCommandPool(mImpl->device, &poolInfo, nullptr, &mImpl->cmdPool);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}

	VkCommandBufferAllocateInfo cmdAlloc = {};
	cmdAlloc.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	cmdAlloc.commandPool = mImpl->cmdPool;
	cmdAlloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	cmdAlloc.commandBufferCount = 1;
	r = mImpl->vkAllocateCommandBuffers(mImpl->device, &cmdAlloc, &mImpl->cmd);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}

	VkFenceCreateInfo fenceInfo = {};
	fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
	r = mImpl->vkCreateFence(mImpl->device, &fenceInfo, nullptr, &mImpl->fence);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		release();
		return false;
	}

	return true;
}

void VulkanComputeDevice::release()
{
	if(!mImpl) return;
	if(mImpl->device)
	{
		if(mImpl->vkDeviceWaitIdle) mImpl->vkDeviceWaitIdle(mImpl->device);
		if(mImpl->fence && mImpl->vkDestroyFence) mImpl->vkDestroyFence(mImpl->device, mImpl->fence, nullptr);
		if(mImpl->cmdPool && mImpl->vkDestroyCommandPool) mImpl->vkDestroyCommandPool(mImpl->device, mImpl->cmdPool, nullptr);
		if(mImpl->vkDestroyDevice) mImpl->vkDestroyDevice(mImpl->device, nullptr);
	}
	if(mImpl->instance && mImpl->vkDestroyInstance)
		mImpl->vkDestroyInstance(mImpl->instance, nullptr);
	if(mImpl->loader)
		closeVulkanLoader(mImpl->loader);
	delete mImpl;
	mImpl = nullptr;
	mDevice = 0;
}

bool VulkanComputeDevice::createBuffer(VulkanBuffer& out, size_t bytes, bool hostVisible)
{
	if(!mImpl || !mImpl->device) return false;
	const size_t allocSize = bytes < 256 ? 256 : ((bytes + 255u) & ~size_t(255u));
	VkBufferCreateInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size = allocSize;
	info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VkBuffer buf = VK_NULL_HANDLE;
	VkResult r = mImpl->vkCreateBuffer(mImpl->device, &info, nullptr, &buf);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;

	VkMemoryRequirements req = {};
	mImpl->vkGetBufferMemoryRequirements(mImpl->device, buf, &req);

	uint32_t memType = ~0u;
	if(hostVisible)
	{
		memType = mImpl->findMemoryType(req.memoryTypeBits,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
		if(memType == ~0u)
			memType = mImpl->findMemoryType(req.memoryTypeBits,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	}
	else
	{
		memType = mImpl->findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
		if(memType == ~0u)
			memType = mImpl->findMemoryType(req.memoryTypeBits,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	}
	if(memType == ~0u)
	{
		mImpl->vkDestroyBuffer(mImpl->device, buf, nullptr);
		return false;
	}

	VkMemoryAllocateInfo alloc = {};
	alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
	alloc.allocationSize = req.size;
	alloc.memoryTypeIndex = memType;

	VkDeviceMemory mem = VK_NULL_HANDLE;
	r = mImpl->vkAllocateMemory(mImpl->device, &alloc, nullptr, &mem);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		mImpl->vkDestroyBuffer(mImpl->device, buf, nullptr);
		return false;
	}

	r = mImpl->vkBindBufferMemory(mImpl->device, buf, mem, 0);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		mImpl->vkFreeMemory(mImpl->device, mem, nullptr);
		mImpl->vkDestroyBuffer(mImpl->device, buf, nullptr);
		return false;
	}

	void* mapped = nullptr;
	if(hostVisible)
	{
		r = mImpl->vkMapMemory(mImpl->device, mem, 0, VK_WHOLE_SIZE, 0, &mapped);
		mLastResult = static_cast<int32_t>(r);
		if(r != VK_SUCCESS)
		{
			mImpl->vkFreeMemory(mImpl->device, mem, nullptr);
			mImpl->vkDestroyBuffer(mImpl->device, buf, nullptr);
			return false;
		}
	}

	out.handle = toU64(buf);
	out.memory = toU64(mem);
	out.mapped = mapped;
	out.size = allocSize;
	out.hostVisible = hostVisible;
	return true;
}

void VulkanComputeDevice::destroyBuffer(VulkanBuffer& buf)
{
	if(!mImpl || !mImpl->device) return;
	if(buf.mapped && buf.memory)
		mImpl->vkUnmapMemory(mImpl->device, fromU64<VkDeviceMemory>(buf.memory));
	if(buf.handle)
		mImpl->vkDestroyBuffer(mImpl->device, fromU64<VkBuffer>(buf.handle), nullptr);
	if(buf.memory)
		mImpl->vkFreeMemory(mImpl->device, fromU64<VkDeviceMemory>(buf.memory), nullptr);
	buf = VulkanBuffer();
}

bool VulkanComputeDevice::createPipelineSet(const unsigned char* spvBytes, size_t spvSize,
	const char* const* entryNames, uint32_t entryCount,
	uint32_t set0Bindings, uint32_t set1Bindings, uint32_t pushConstantBytes,
	VulkanPipelineSet& out)
{
	if(!mImpl || !mImpl->device || !spvBytes || (spvSize & 3u) != 0 || entryCount > VulkanPipelineSet::kMaxEntries)
		return false;
	out = VulkanPipelineSet();
	out.entryCount = entryCount;
	out.set0Bindings = set0Bindings;
	out.set1Bindings = set1Bindings;

	VkShaderModuleCreateInfo smInfo = {};
	smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	smInfo.codeSize = spvSize;
	smInfo.pCode = reinterpret_cast<const uint32_t*>(spvBytes);
	VkShaderModule shaderModule = VK_NULL_HANDLE;
	VkResult r = mImpl->vkCreateShaderModule(mImpl->device, &smInfo, nullptr, &shaderModule);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;
	out.shaderModule = toU64(shaderModule);

	auto makeSetLayout = [&](uint32_t count, uint64_t& dst) -> bool {
		std::vector<VkDescriptorSetLayoutBinding> bindings(count);
		for(uint32_t i = 0; i < count; ++i)
		{
			bindings[i].binding = i;
			bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
			bindings[i].descriptorCount = 1;
			bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
		}
		VkDescriptorSetLayoutCreateInfo info = {};
		info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
		info.bindingCount = count;
		info.pBindings = count ? bindings.data() : nullptr;
		VkDescriptorSetLayout layout = VK_NULL_HANDLE;
		VkResult res = mImpl->vkCreateDescriptorSetLayout(mImpl->device, &info, nullptr, &layout);
		mLastResult = static_cast<int32_t>(res);
		if(res != VK_SUCCESS) return false;
		dst = toU64(layout);
		return true;
	};

	if(!makeSetLayout(set0Bindings, out.setLayout0) || !makeSetLayout(set1Bindings, out.setLayout1))
	{
		destroyPipelineSet(out);
		return false;
	}

	VkPushConstantRange pushRange = {};
	pushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
	pushRange.offset = 0;
	pushRange.size = pushConstantBytes;

	VkDescriptorSetLayout layouts[2] = {
		fromU64<VkDescriptorSetLayout>(out.setLayout0),
		fromU64<VkDescriptorSetLayout>(out.setLayout1)
	};
	VkPipelineLayoutCreateInfo plInfo = {};
	plInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	plInfo.setLayoutCount = 2;
	plInfo.pSetLayouts = layouts;
	plInfo.pushConstantRangeCount = pushConstantBytes ? 1u : 0u;
	plInfo.pPushConstantRanges = pushConstantBytes ? &pushRange : nullptr;

	VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
	r = mImpl->vkCreatePipelineLayout(mImpl->device, &plInfo, nullptr, &pipeLayout);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		destroyPipelineSet(out);
		return false;
	}
	out.pipelineLayout = toU64(pipeLayout);

	for(uint32_t i = 0; i < entryCount; ++i)
	{
		if(!entryNames[i]) continue;
		VkComputePipelineCreateInfo cpInfo = {};
		cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
		cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
		cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
		cpInfo.stage.module = shaderModule;
		cpInfo.stage.pName = entryNames[i];
		cpInfo.layout = pipeLayout;
		VkPipeline pipe = VK_NULL_HANDLE;
		r = mImpl->vkCreateComputePipelines(mImpl->device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &pipe);
		mLastResult = static_cast<int32_t>(r);
		if(r != VK_SUCCESS)
		{
			destroyPipelineSet(out);
			return false;
		}
		out.pipelines[i] = toU64(pipe);
	}

	VkDescriptorPoolSize poolSize = {};
	poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	poolSize.descriptorCount = set0Bindings + set1Bindings;
	VkDescriptorPoolCreateInfo dpInfo = {};
	dpInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	dpInfo.maxSets = 2;
	dpInfo.poolSizeCount = 1;
	dpInfo.pPoolSizes = &poolSize;
	VkDescriptorPool descPool = VK_NULL_HANDLE;
	r = mImpl->vkCreateDescriptorPool(mImpl->device, &dpInfo, nullptr, &descPool);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		destroyPipelineSet(out);
		return false;
	}
	out.descriptorPool = toU64(descPool);

	VkDescriptorSetAllocateInfo dsAlloc = {};
	dsAlloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	dsAlloc.descriptorPool = descPool;
	dsAlloc.descriptorSetCount = 2;
	dsAlloc.pSetLayouts = layouts;
	VkDescriptorSet sets[2] = {};
	r = mImpl->vkAllocateDescriptorSets(mImpl->device, &dsAlloc, sets);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		destroyPipelineSet(out);
		return false;
	}
	out.descriptorSet0 = toU64(sets[0]);
	out.descriptorSet1 = toU64(sets[1]);
	return true;
}

bool VulkanComputeDevice::replacePipelineEntry(VulkanPipelineSet& set, uint32_t entryIndex,
	const unsigned char* spvBytes, size_t spvSize, const char* entryName)
{
	if(!mImpl || !mImpl->device || entryIndex >= set.entryCount || !spvBytes || (spvSize & 3u) != 0)
		return false;
	VkShaderModuleCreateInfo smInfo = {};
	smInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	smInfo.codeSize = spvSize;
	smInfo.pCode = reinterpret_cast<const uint32_t*>(spvBytes);
	VkShaderModule sm = VK_NULL_HANDLE;
	VkResult r = mImpl->vkCreateShaderModule(mImpl->device, &smInfo, nullptr, &sm);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;

	VkComputePipelineCreateInfo cpInfo = {};
	cpInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
	cpInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	cpInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
	cpInfo.stage.module = sm;
	cpInfo.stage.pName = entryName;
	cpInfo.layout = fromU64<VkPipelineLayout>(set.pipelineLayout);
	VkPipeline pipe = VK_NULL_HANDLE;
	r = mImpl->vkCreateComputePipelines(mImpl->device, VK_NULL_HANDLE, 1, &cpInfo, nullptr, &pipe);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS)
	{
		mImpl->vkDestroyShaderModule(mImpl->device, sm, nullptr);
		return false;
	}
	if(set.pipelines[entryIndex])
		mImpl->vkDestroyPipeline(mImpl->device, fromU64<VkPipeline>(set.pipelines[entryIndex]), nullptr);
	if(set.extraModules[entryIndex])
		mImpl->vkDestroyShaderModule(mImpl->device, fromU64<VkShaderModule>(set.extraModules[entryIndex]), nullptr);
	set.pipelines[entryIndex] = toU64(pipe);
	set.extraModules[entryIndex] = toU64(sm);
	return true;
}

void VulkanComputeDevice::destroyPipelineSet(VulkanPipelineSet& set)
{
	if(!mImpl || !mImpl->device) return;
	for(uint32_t i = 0; i < VulkanPipelineSet::kMaxEntries; ++i)
	{
		if(set.pipelines[i]) mImpl->vkDestroyPipeline(mImpl->device, fromU64<VkPipeline>(set.pipelines[i]), nullptr);
		if(set.extraModules[i]) mImpl->vkDestroyShaderModule(mImpl->device, fromU64<VkShaderModule>(set.extraModules[i]), nullptr);
	}
	if(set.shaderModule) mImpl->vkDestroyShaderModule(mImpl->device, fromU64<VkShaderModule>(set.shaderModule), nullptr);
	if(set.descriptorPool) mImpl->vkDestroyDescriptorPool(mImpl->device, fromU64<VkDescriptorPool>(set.descriptorPool), nullptr);
	if(set.pipelineLayout) mImpl->vkDestroyPipelineLayout(mImpl->device, fromU64<VkPipelineLayout>(set.pipelineLayout), nullptr);
	if(set.setLayout1) mImpl->vkDestroyDescriptorSetLayout(mImpl->device, fromU64<VkDescriptorSetLayout>(set.setLayout1), nullptr);
	if(set.setLayout0) mImpl->vkDestroyDescriptorSetLayout(mImpl->device, fromU64<VkDescriptorSetLayout>(set.setLayout0), nullptr);
	set = VulkanPipelineSet();
}

void VulkanComputeDevice::updateStorageDescriptors(const VulkanPipelineSet& set, uint32_t setIndex,
	const VulkanBufferBinding* bindings, uint32_t count)
{
	if(!mImpl || !mImpl->device || !count) return;
	VkDescriptorSet dstSet = setIndex == 0
		? fromU64<VkDescriptorSet>(set.descriptorSet0)
		: fromU64<VkDescriptorSet>(set.descriptorSet1);
	VkDescriptorBufferInfo infos[32] = {};
	VkWriteDescriptorSet writes[32] = {};
	const uint32_t n = count < 32u ? count : 32u;
	for(uint32_t i = 0; i < n; ++i)
	{
		infos[i].buffer = fromU64<VkBuffer>(bindings[i].buffer->handle);
		infos[i].offset = bindings[i].offset;
		infos[i].range = bindings[i].range ? bindings[i].range : VK_WHOLE_SIZE;
		writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[i].dstSet = dstSet;
		writes[i].dstBinding = i;
		writes[i].descriptorCount = 1;
		writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
		writes[i].pBufferInfo = &infos[i];
	}
	mImpl->vkUpdateDescriptorSets(mImpl->device, n, writes, 0, nullptr);
}

bool VulkanComputeDevice::beginCommands()
{
	if(!mImpl || !mImpl->device) return false;
	VkResult r = mImpl->vkResetCommandPool(mImpl->device, mImpl->cmdPool, 0);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;
	VkCommandBufferBeginInfo info = {};
	info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	r = mImpl->vkBeginCommandBuffer(mImpl->cmd, &info);
	mLastResult = static_cast<int32_t>(r);
	return r == VK_SUCCESS;
}

void VulkanComputeDevice::cmdCopyBuffer(const VulkanBuffer& src, size_t srcOffset,
	const VulkanBuffer& dst, size_t dstOffset, size_t bytes)
{
	if(!bytes) return;
	VkBufferCopy region = {};
	region.srcOffset = srcOffset;
	region.dstOffset = dstOffset;
	region.size = bytes;
	mImpl->vkCmdCopyBuffer(mImpl->cmd, fromU64<VkBuffer>(src.handle), fromU64<VkBuffer>(dst.handle), 1, &region);
}

void VulkanComputeDevice::cmdTransferToComputeBarrier()
{
	VkMemoryBarrier mb = {};
	mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
	mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
	mImpl->vkCmdPipelineBarrier(mImpl->cmd,
		VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanComputeDevice::cmdComputeToComputeBarrier()
{
	VkMemoryBarrier mb = {};
	mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
	mImpl->vkCmdPipelineBarrier(mImpl->cmd,
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
		0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanComputeDevice::cmdComputeToTransferBarrier()
{
	VkMemoryBarrier mb = {};
	mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
	mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
	mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
	mImpl->vkCmdPipelineBarrier(mImpl->cmd,
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
		0, 1, &mb, 0, nullptr, 0, nullptr);
}

void VulkanComputeDevice::cmdBindDescriptors(const VulkanPipelineSet& set)
{
	VkDescriptorSet sets[2] = {
		fromU64<VkDescriptorSet>(set.descriptorSet0),
		fromU64<VkDescriptorSet>(set.descriptorSet1)
	};
	mImpl->vkCmdBindDescriptorSets(mImpl->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
		fromU64<VkPipelineLayout>(set.pipelineLayout), 0, 2, sets, 0, nullptr);
}

void VulkanComputeDevice::cmdDispatch(const VulkanPipelineSet& set, uint32_t entryIndex,
	uint32_t groupCountX, const void* pushData, uint32_t pushBytes)
{
	if(!groupCountX || entryIndex >= set.entryCount || !set.pipelines[entryIndex]) return;
	mImpl->vkCmdBindPipeline(mImpl->cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
		fromU64<VkPipeline>(set.pipelines[entryIndex]));
	if(pushData && pushBytes)
		mImpl->vkCmdPushConstants(mImpl->cmd, fromU64<VkPipelineLayout>(set.pipelineLayout),
			VK_SHADER_STAGE_COMPUTE_BIT, 0, pushBytes, pushData);
	mImpl->vkCmdDispatch(mImpl->cmd, groupCountX, 1, 1);
}

bool VulkanComputeDevice::submitAndWait()
{
	VkResult r = mImpl->vkEndCommandBuffer(mImpl->cmd);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;

	VkSubmitInfo submit = {};
	submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submit.commandBufferCount = 1;
	submit.pCommandBuffers = &mImpl->cmd;
	r = mImpl->vkQueueSubmit(mImpl->queue, 1, &submit, mImpl->fence);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;

	r = mImpl->vkWaitForFences(mImpl->device, 1, &mImpl->fence, VK_TRUE, UINT64_MAX);
	mLastResult = static_cast<int32_t>(r);
	if(r != VK_SUCCESS) return false;

	r = mImpl->vkResetFences(mImpl->device, 1, &mImpl->fence);
	mLastResult = static_cast<int32_t>(r);
	return r == VK_SUCCESS;
}

} } // namespace physx::gpudevice

#else

namespace physx { namespace gpudevice {
struct VulkanComputeDevice::Impl {};
VulkanComputeDevice::VulkanComputeDevice() = default;
VulkanComputeDevice::~VulkanComputeDevice() = default;
bool VulkanComputeDevice::initialize(bool) { return false; }
void VulkanComputeDevice::release() {}
bool VulkanComputeDevice::createBuffer(VulkanBuffer&, size_t, bool) { return false; }
void VulkanComputeDevice::destroyBuffer(VulkanBuffer&) {}
bool VulkanComputeDevice::createPipelineSet(const unsigned char*, size_t, const char* const*, uint32_t, uint32_t, uint32_t, uint32_t, VulkanPipelineSet&) { return false; }
bool VulkanComputeDevice::replacePipelineEntry(VulkanPipelineSet&, uint32_t, const unsigned char*, size_t, const char*) { return false; }
void VulkanComputeDevice::destroyPipelineSet(VulkanPipelineSet&) {}
void VulkanComputeDevice::updateStorageDescriptors(const VulkanPipelineSet&, uint32_t, const VulkanBufferBinding*, uint32_t) {}
bool VulkanComputeDevice::beginCommands() { return false; }
void VulkanComputeDevice::cmdCopyBuffer(const VulkanBuffer&, size_t, const VulkanBuffer&, size_t, size_t) {}
void VulkanComputeDevice::cmdTransferToComputeBarrier() {}
void VulkanComputeDevice::cmdComputeToComputeBarrier() {}
void VulkanComputeDevice::cmdComputeToTransferBarrier() {}
void VulkanComputeDevice::cmdBindDescriptors(const VulkanPipelineSet&) {}
void VulkanComputeDevice::cmdDispatch(const VulkanPipelineSet&, uint32_t, uint32_t, const void*, uint32_t) {}
bool VulkanComputeDevice::submitAndWait() { return false; }
} } // namespace physx::gpudevice

#endif // PX_AVBD_SLANG_VULKAN
