// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "VulkanCudaContext.h"

#if PX_SUPPORT_GPU_PHYSX

#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgSlangSpvPak.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxMath.h"
#include "foundation/PxUserAllocated.h"

#if defined(PX_PHYSX_SLANG_VULKAN)

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if PX_WINDOWS_FAMILY
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if PX_VC
#pragma warning(disable : 4191)
#endif

namespace physx
{

namespace
{

template <typename T>
inline size_t alignUpPow2(T v, size_t align)
{
	return (static_cast<size_t>(v) + (align - 1u)) & ~(align - 1u);
}

static bool spvUsesSubgroup(const uint32_t* words, size_t wordCount)
{
	if(!words || wordCount < 5 || words[0] != 0x07230203u)
		return false;
	for(size_t i = 5; i < wordCount;)
	{
		const uint32_t insn = words[i];
		const uint32_t wc = insn >> 16;
		const uint32_t op = insn & 0xFFFFu;
		if(wc == 0 || i + wc > wordCount || op == 54u) // OpFunction
			break;
		if(op == 17u && wc >= 2u) // OpCapability
		{
			const uint32_t cap = words[i + 1];
			// SpvCapabilityGroupNonUniform (61) .. SpvCapabilityGroupNonUniformQuad (68)
			if(cap >= 61u && cap <= 68u)
				return true;
		}
		i += wc;
	}
	return false;
}

inline bool containsInsensitive(const char* haystack, const char* needle)
{
	if(!needle || !needle[0])
		return true;
	if(!haystack)
		return false;
	const size_t nlen = std::strlen(needle);
	for(const char* p = haystack; *p; ++p)
	{
		size_t k = 0;
		while(k < nlen && p[k] &&
		      std::tolower(static_cast<unsigned char>(p[k])) ==
		          std::tolower(static_cast<unsigned char>(needle[k])))
		{
			++k;
		}
		if(k == nlen)
			return true;
	}
	return false;
}

#if PX_WINDOWS_FAMILY
using VkLibHandle = HMODULE;
inline VkLibHandle openVkLoader() { return LoadLibraryA("vulkan-1.dll"); }
// Leave vulkan-1.dll pinned through ExitProcess: unloading it triggers RtlFreeHeap
// inside nvrtum64.dll during LdrShutdownProcess after driver globals tear down.
inline void closeVkLoader(VkLibHandle h) { (void)h; }
inline void* loadVkSym(VkLibHandle h, const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); }
#else
using VkLibHandle = void*;
inline VkLibHandle openVkLoader()
{
	void* h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
	if(!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
	return h;
}
inline void closeVkLoader(VkLibHandle h) { if(h) dlclose(h); }
inline void* loadVkSym(VkLibHandle h, const char* name) { return dlsym(h, name); }
#endif

struct VkAllocRecord
{
	uint64_t deviceAddr = 0;
	size_t size = 0;
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	void* mapped = nullptr;
	bool hostVisible = false;
	bool ownBuffer = true;
};

struct VkKernelFunc
{
	PxgSpvEntryDesc meta = {};
	std::vector<PxgSpvParamDesc> params;
	VkShaderModule shaderModule = VK_NULL_HANDLE;
	VkPipeline pipeline = VK_NULL_HANDLE;
	const char* name = nullptr;
	uint32_t spvSize = 0;
	bool usesSubgroup = false;
	bool forceSg32 = false;
};

struct VkSlangModule
{
	std::vector<uint8_t> ownedBytes; // Empty when image points to static RCDATA
	const uint8_t* pakBase = nullptr;
	std::vector<VkShaderModule> shaderModules;
	std::unordered_map<std::string, VkKernelFunc*> functions;
	std::vector<VkKernelFunc*> funcList;
};

struct PendingReadback
{
	void* stagingSrc = nullptr;
	void* hostDst = nullptr;
	size_t bytes = 0;
};

struct StagingChunk
{
	VkBuffer buffer = VK_NULL_HANDLE;
	VkDeviceMemory memory = VK_NULL_HANDLE;
	uint8_t* mapped = nullptr;
	size_t capacity = 0;
	size_t used = 0;
};

struct CommandBatch
{
	VkCommandPool cmdPool = VK_NULL_HANDLE;
	VkCommandBuffer cmd = VK_NULL_HANDLE;
	VkFence fence = VK_NULL_HANDLE;
	VkQueryPool queryPool = VK_NULL_HANDLE;
	bool recording = false;
	bool empty = true;
	bool submitted = false;
	bool hasSgMode = false;
	bool batchForceSg32 = false;
	uint64_t endSeq = 0;
	VkPipeline boundPipeline = VK_NULL_HANDLE;
	std::vector<StagingChunk> staging;
	std::vector<PendingReadback> readbacks;
	std::vector<const char*> profNames;
	uint32_t profCount = 0;
};

struct VkStreamObj
{
	int priority = 0;
	uint64_t lastSeq = 0;
};

struct VkEventObj
{
	uint64_t seq = 0;
	unsigned int flags = 0;
};

struct VkCandidate
{
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	uint32_t queueFamily = ~0u;
	uint32_t hwIndex = 0;
	VkPhysicalDeviceProperties2 props2 = {};
	VkPhysicalDeviceSubgroupSizeControlProperties sgCtrlProps = {};
VkPhysicalDeviceFloatControlsProperties fcProps = {};
	VkPhysicalDeviceVulkan11Features v11 = {};
	VkPhysicalDeviceVulkan12Features v12 = {};
	VkPhysicalDeviceSubgroupSizeControlFeatures sgCtrlFeat = {};
	VkPhysicalDeviceFeatures2 f2 = {};
	VkPhysicalDeviceMemoryProperties memProps = {};
	bool hasSubgroupSizeControl = false;
	bool hasDeviceFault = false;
	bool hasRobustness2 = false;
	int score = 0;
};

} // namespace

struct VulkanBackendState
{
	std::recursive_mutex mutex;

	VkLibHandle loader = nullptr;
	PFN_vkGetInstanceProcAddr vkGetInstanceProcAddr = nullptr;
	PFN_vkEnumerateInstanceLayerProperties vkEnumerateInstanceLayerProperties = nullptr;
	PFN_vkCreateInstance vkCreateInstance = nullptr;
	PFN_vkDestroyInstance vkDestroyInstance = nullptr;
	PFN_vkEnumeratePhysicalDevices vkEnumeratePhysicalDevices = nullptr;
	PFN_vkEnumerateDeviceExtensionProperties vkEnumerateDeviceExtensionProperties = nullptr;
	PFN_vkGetPhysicalDeviceProperties2 vkGetPhysicalDeviceProperties2 = nullptr;
	PFN_vkGetPhysicalDeviceFeatures2 vkGetPhysicalDeviceFeatures2 = nullptr;
	PFN_vkGetPhysicalDeviceMemoryProperties vkGetPhysicalDeviceMemoryProperties = nullptr;
	PFN_vkGetPhysicalDeviceQueueFamilyProperties vkGetPhysicalDeviceQueueFamilyProperties = nullptr;
	PFN_vkCreateDevice vkCreateDevice = nullptr;
	PFN_vkGetDeviceProcAddr vkGetDeviceProcAddr = nullptr;

	PFN_vkDestroyDevice vkDestroyDevice = nullptr;
	PFN_vkGetDeviceQueue vkGetDeviceQueue = nullptr;
	PFN_vkCreateBuffer vkCreateBuffer = nullptr;
	PFN_vkDestroyBuffer vkDestroyBuffer = nullptr;
	PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements = nullptr;
	PFN_vkGetBufferDeviceAddress vkGetBufferDeviceAddress = nullptr;
	PFN_vkAllocateMemory vkAllocateMemory = nullptr;
	PFN_vkFreeMemory vkFreeMemory = nullptr;
	PFN_vkBindBufferMemory vkBindBufferMemory = nullptr;
	PFN_vkMapMemory vkMapMemory = nullptr;
	PFN_vkUnmapMemory vkUnmapMemory = nullptr;
	PFN_vkCreateShaderModule vkCreateShaderModule = nullptr;
	PFN_vkDestroyShaderModule vkDestroyShaderModule = nullptr;
	PFN_vkCreatePipelineLayout vkCreatePipelineLayout = nullptr;
	PFN_vkDestroyPipelineLayout vkDestroyPipelineLayout = nullptr;
	PFN_vkCreatePipelineCache vkCreatePipelineCache = nullptr;
	PFN_vkDestroyPipelineCache vkDestroyPipelineCache = nullptr;
	PFN_vkCreateComputePipelines vkCreateComputePipelines = nullptr;
	PFN_vkDestroyPipeline vkDestroyPipeline = nullptr;
	PFN_vkCreateCommandPool vkCreateCommandPool = nullptr;
	PFN_vkDestroyCommandPool vkDestroyCommandPool = nullptr;
	PFN_vkResetCommandPool vkResetCommandPool = nullptr;
	PFN_vkAllocateCommandBuffers vkAllocateCommandBuffers = nullptr;
	PFN_vkBeginCommandBuffer vkBeginCommandBuffer = nullptr;
	PFN_vkEndCommandBuffer vkEndCommandBuffer = nullptr;
	PFN_vkCmdCopyBuffer vkCmdCopyBuffer = nullptr;
	PFN_vkCmdFillBuffer vkCmdFillBuffer = nullptr;
	PFN_vkCmdPipelineBarrier vkCmdPipelineBarrier = nullptr;
	PFN_vkCmdBindPipeline vkCmdBindPipeline = nullptr;
	PFN_vkCmdPushConstants vkCmdPushConstants = nullptr;
	PFN_vkCmdDispatch vkCmdDispatch = nullptr;
	PFN_vkCmdDispatchIndirect vkCmdDispatchIndirect = nullptr;
	PFN_vkCreateFence vkCreateFence = nullptr;
	PFN_vkDestroyFence vkDestroyFence = nullptr;
	PFN_vkGetFenceStatus vkGetFenceStatus = nullptr;
	PFN_vkWaitForFences vkWaitForFences = nullptr;
	PFN_vkResetFences vkResetFences = nullptr;
	PFN_vkQueueSubmit vkQueueSubmit = nullptr;
	PFN_vkDeviceWaitIdle vkDeviceWaitIdle = nullptr;
	PFN_vkCreateQueryPool vkCreateQueryPool = nullptr;
	PFN_vkDestroyQueryPool vkDestroyQueryPool = nullptr;
	PFN_vkCmdResetQueryPool vkCmdResetQueryPool = nullptr;
	PFN_vkCmdWriteTimestamp vkCmdWriteTimestamp = nullptr;
	PFN_vkGetQueryPoolResults vkGetQueryPoolResults = nullptr;
#ifdef VK_EXT_DEVICE_FAULT_EXTENSION_NAME
	PFN_vkGetDeviceFaultInfoEXT vkGetDeviceFaultInfoEXT = nullptr;
#endif

	VkInstance instance = VK_NULL_HANDLE;
	VkPhysicalDevice physical = VK_NULL_HANDLE;
	VkDevice device = VK_NULL_HANDLE;
	VkQueue queue = VK_NULL_HANDLE;
	uint32_t queueFamily = ~0u;
	VkPhysicalDeviceMemoryProperties memProps = {};
	VkPipelineLayout sharedPipeLayout = VK_NULL_HANDLE;
	VkPipelineCache pipelineCache = VK_NULL_HANDLE;
	uint32_t maxPushConstantBytes = 256;

	std::string deviceName;
	bool isIntegrated = false;
	bool requiredSubgroupSize32 = false;
	bool computeFullSubgroups = false;
	size_t totalDeviceMem = 0;
	uint32_t maxSharedMem = 32768;
	uint32_t maxWorkgroupInvoc = 1024;
	uint32_t suballocAlign = 256;

	// Track all active device and pinned-host allocations
	std::map<uint64_t, VkAllocRecord> allocsByAddr;
	std::map<uintptr_t, uint64_t> allocsByHost;
	size_t allocatedDeviceBytes = 0;

	// Multi-batch command execution & staging ring
	static constexpr uint32_t kNumBatches = 4;
	CommandBatch batches[kNumBatches];
	uint32_t activeBatch = 0;
	uint64_t nextSeq = 1;
	uint64_t completedSeq = 0;
	bool dirtyComputeWrite = false;
	bool dirtyTransferWrite = false;
	bool indirectArgsStaged = false;

	// Registered Slang modules, streams, events
	std::vector<VkSlangModule*> modules;
	std::vector<VkStreamObj*> streams;
	std::vector<VkEventObj*> events;

	bool verbose = false;
	bool syncEach = false;
	bool profile = false;
	bool deviceLost = false;
	float timestampPeriodNs = 1.0f;
	static constexpr uint32_t kMaxProfQueries = 2048;
	struct ProfAccum { uint64_t count = 0; double totalMs = 0.0; };
	std::map<std::string, ProfAccum> profStats;

	struct RecentDispatch
	{
		const char* name = nullptr;
		uint64_t seq = 0;
		uint32_t grid[3] = {};
		uint32_t block[3] = {};
		uint32_t pcBytes = 0;
		uint8_t pc[160] = {};
	};
	static constexpr uint32_t kRecentDispatchCap = 16;
	RecentDispatch recentDispatches[kRecentDispatchCap] = {};
	uint32_t recentDispatchHead = 0;

	uint32_t findMemType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const
	{
		if(preferred)
		{
			for(uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
				if((typeBits & (1u << i)) &&
				   (memProps.memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred))
					return i;
		}
		for(uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
			if((typeBits & (1u << i)) &&
			   (memProps.memoryTypes[i].propertyFlags & required) == required)
				return i;
		return ~0u;
	}

	bool createBufferWithBDA(size_t bytes, VkMemoryPropertyFlags reqProps, VkMemoryPropertyFlags prefProps, VkAllocRecord& out)
	{
		const size_t allocSize = alignUpPow2(PxMax<size_t>(bytes, 256u), 256u);
		VkBufferCreateInfo binfo = {};
		binfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
		binfo.size = allocSize;
		binfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
		              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
		              VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		binfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

		VkBuffer buf = VK_NULL_HANDLE;
		if(vkCreateBuffer(device, &binfo, nullptr, &buf) != VK_SUCCESS)
			return false;

		VkMemoryRequirements memReq = {};
		vkGetBufferMemoryRequirements(device, buf, &memReq);
		uint32_t memType = findMemType(memReq.memoryTypeBits, reqProps, prefProps);
		if(memType == ~0u && (reqProps & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
		{
			// Fallback to host-visible coherent if dedicated device-local exhausted
			memType = findMemType(memReq.memoryTypeBits,
				VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
		}
		if(memType == ~0u)
		{
			vkDestroyBuffer(device, buf, nullptr);
			return false;
		}

		VkMemoryAllocateFlagsInfo flagsInfo = {};
		flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
		flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

		VkMemoryAllocateInfo ainfo = {};
		ainfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		ainfo.pNext = &flagsInfo;
		ainfo.allocationSize = alignUpPow2(memReq.size, 256u);
		ainfo.memoryTypeIndex = memType;

		VkDeviceMemory mem = VK_NULL_HANDLE;
		if(vkAllocateMemory(device, &ainfo, nullptr, &mem) != VK_SUCCESS)
		{
			vkDestroyBuffer(device, buf, nullptr);
			return false;
		}

		if(vkBindBufferMemory(device, buf, mem, 0) != VK_SUCCESS)
		{
			vkFreeMemory(device, mem, nullptr);
			vkDestroyBuffer(device, buf, nullptr);
			return false;
		}

		VkBufferDeviceAddressInfo addrInfo = {};
		addrInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
		addrInfo.buffer = buf;
		const uint64_t addr = vkGetBufferDeviceAddress(device, &addrInfo);
		if(!addr || (addr & 255ull) != 0)
		{
			vkFreeMemory(device, mem, nullptr);
			vkDestroyBuffer(device, buf, nullptr);
			return false;
		}

		void* mapped = nullptr;
		const bool isHost = (reqProps & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
		if(isHost)
		{
			if(vkMapMemory(device, mem, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS)
			{
				vkFreeMemory(device, mem, nullptr);
				vkDestroyBuffer(device, buf, nullptr);
				return false;
			}
		}

		out.deviceAddr = addr;
		out.size = allocSize;
		out.buffer = buf;
		out.memory = mem;
		out.mapped = mapped;
		out.hostVisible = isHost;
		out.ownBuffer = true;
		return true;
	}

	bool resolveDevicePtr(CUdeviceptr ptr, VkBuffer& outBuf, size_t& outOffset, VkAllocRecord** outRec = nullptr)
	{
		if(!ptr)
			return false;
		auto it = allocsByAddr.upper_bound(ptr);
		if(it == allocsByAddr.begin())
			return false;
		--it;
		if(ptr < it->first || ptr >= it->first + it->second.size)
			return false;
		outBuf = it->second.buffer;
		outOffset = static_cast<size_t>(ptr - it->first);
		if(outRec)
			*outRec = &it->second;
		return true;
	}

	bool resolveHostPtr(const void* p, CUdeviceptr& outDeviceAddr)
	{
		if(!p)
			return false;
		const uintptr_t u = reinterpret_cast<uintptr_t>(p);
		auto it = allocsByHost.upper_bound(u);
		if(it == allocsByHost.begin())
			return false;
		--it;
		auto recIt = allocsByAddr.find(it->second);
		if(recIt == allocsByAddr.end())
			return false;
		const size_t diff = static_cast<size_t>(u - it->first);
		if(diff >= recIt->second.size)
			return false;
		outDeviceAddr = recIt->second.deviceAddr + diff;
		return true;
	}

	// True when the whole [p, p+bytes) range is inside a registered pinned/mapped allocation.
	// Those destinations may be filled asynchronously; pageable destinations may not, because
	// CUDA makes cuMemcpyDtoHAsync to unregistered host memory complete before it returns and
	// PhysX relies on that (the GPU broadphase reads its descriptor back this way and then
	// waits on a GPU-written event instead of on the copy).
	bool isRegisteredHostRange(const void* p, size_t bytes) const
	{
		if(!p)
			return false;
		const uintptr_t u = reinterpret_cast<uintptr_t>(p);
		auto it = allocsByHost.upper_bound(u);
		if(it == allocsByHost.begin())
			return false;
		--it;
		auto recIt = allocsByAddr.find(it->second);
		if(recIt == allocsByAddr.end())
			return false;
		const size_t diff = static_cast<size_t>(u - it->first);
		return diff < recIt->second.size && bytes <= recIt->second.size - diff;
	}

	bool completeBatch(CommandBatch& b)
	{
		if(!b.submitted)
			return true;
		if(verbose)
		{
			std::fprintf(stderr, "[PXG_VK_BATCH] completeBatch begin idx=%td cmd=%p fence=%p endSeq=%llu\n",
				&b - batches, static_cast<void*>(b.cmd), static_cast<void*>(b.fence),
				static_cast<unsigned long long>(b.endSeq));
			std::fflush(stderr);
		}
		const VkResult wr = vkWaitForFences(device, 1, &b.fence, VK_TRUE, UINT64_MAX);
		if(wr != VK_SUCCESS)
		{
			deviceLost = true;
			std::fprintf(stderr, "[PXG_VK_ERR] vkWaitForFences failed r=%d endSeq=%llu\n",
				static_cast<int>(wr), static_cast<unsigned long long>(b.endSeq));
			logDeviceFaultInfo(wr);
			std::fflush(stderr);
			return false;
		}
		for(const PendingReadback& rb : b.readbacks)
		{
			if(rb.bytes && rb.hostDst && rb.stagingSrc)
				std::memcpy(rb.hostDst, rb.stagingSrc, rb.bytes);
		}
		if(profile && b.queryPool && b.profCount > 0 && vkGetQueryPoolResults)
		{
			std::vector<uint64_t> ts(size_t(b.profCount) * 2u, 0ull);
			if(vkGetQueryPoolResults(device, b.queryPool, 0, b.profCount * 2u,
				ts.size() * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
				VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS)
			{
				const double scaleMs = double(timestampPeriodNs) * 1.0e-6;
				for(uint32_t i = 0; i < b.profCount; ++i)
				{
					const uint64_t t0 = ts[size_t(i) * 2u];
					const uint64_t t1 = ts[size_t(i) * 2u + 1u];
					if(t1 >= t0 && b.profNames[i])
					{
						ProfAccum& acc = profStats[b.profNames[i]];
						acc.count += 1;
						acc.totalMs += double(t1 - t0) * scaleMs;
					}
				}
			}
			b.profCount = 0;
			b.profNames.clear();
		}
		b.readbacks.clear();
		for(StagingChunk& sc : b.staging)
			sc.used = 0;
		const VkResult rf = vkResetFences(device, 1, &b.fence);
		const VkResult rp = vkResetCommandPool(device, b.cmdPool, 0);
		if(verbose && (rf != VK_SUCCESS || rp != VK_SUCCESS))
		{
			std::fprintf(stderr, "[PXG_VK_ERR] reset rf=%d rp=%d\n", int(rf), int(rp));
			std::fflush(stderr);
		}
		if(b.endSeq > completedSeq)
			completedSeq = b.endSeq;
		b.submitted = false;
		b.recording = false;
		b.empty = true;
		b.hasSgMode = false;
		b.batchForceSg32 = false;
		b.boundPipeline = VK_NULL_HANDLE;
		b.endSeq = 0;
		return true;
	}

	void pollCompletedBatches()
	{
		if(deviceLost)
			return;
		std::vector<uint32_t> order;
		for(uint32_t i = 0; i < kNumBatches; ++i)
		{
			if(batches[i].submitted)
				order.push_back(i);
		}
		std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
			return batches[a].endSeq < batches[b].endSeq;
		});
		for(uint32_t idx : order)
		{
			CommandBatch& b = batches[idx];
			const VkResult st = vkGetFenceStatus(device, b.fence);
			if(st == VK_SUCCESS)
			{
				if(!completeBatch(b))
					break;
			}
			else if(st == VK_NOT_READY)
			{
				break;
			}
			else
			{
				deviceLost = true;
				std::fprintf(stderr, "[PXG_VK_ERR] vkGetFenceStatus failed r=%d endSeq=%llu\n",
					static_cast<int>(st), static_cast<unsigned long long>(b.endSeq));
				logDeviceFaultInfo(st);
				std::fflush(stderr);
				break;
			}
		}
	}

	bool waitSeq(uint64_t targetSeq)
	{
		if(deviceLost)
			return false;
		if(targetSeq <= completedSeq)
			return true;
		CommandBatch& cur = batches[activeBatch];
		if(cur.recording && !cur.empty && cur.endSeq >= completedSeq)
		{
			// Any unsubmitted active batch containing targetSeq (or prior) must be submitted
			if(!flushActiveBatch())
				return false;
		}
		// Complete batches in sequence order up to targetSeq
		std::vector<uint32_t> order;
		for(uint32_t i = 0; i < kNumBatches; ++i)
		{
			if(batches[i].submitted && batches[i].endSeq > completedSeq)
				order.push_back(i);
		}
		std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
			return batches[a].endSeq < batches[b].endSeq;
		});
		for(uint32_t idx : order)
		{
			if(!completeBatch(batches[idx]))
				return false;
			if(completedSeq >= targetSeq)
				break;
		}
		return completedSeq >= targetSeq;
	}

	bool waitAll()
	{
		if(deviceLost)
			return false;
		CommandBatch& cur = batches[activeBatch];
		if(cur.recording && !cur.empty)
		{
			if(!flushActiveBatch())
				return false;
		}
		std::vector<uint32_t> order;
		for(uint32_t i = 0; i < kNumBatches; ++i)
		{
			if(batches[i].submitted)
				order.push_back(i);
		}
		std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
			return batches[a].endSeq < batches[b].endSeq;
		});
		for(uint32_t idx : order)
			if(!completeBatch(batches[idx]))
				return false;
		return true;
	}

	bool ensureRecording()
	{
		if(deviceLost)
			return false;
		CommandBatch& b = batches[activeBatch];
		if(b.submitted)
		{
			if(!completeBatch(b))
				return false;
		}
		if(b.recording)
			return true;

		vkResetCommandPool(device, b.cmdPool, 0);
		VkCommandBufferBeginInfo bi = {};
		bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
		bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
		const VkResult br = vkBeginCommandBuffer(b.cmd, &bi);
		if(verbose)
		{
			std::fprintf(stderr, "[PXG_VK_BATCH] begin idx=%u cmd=%p br=%d\n",
				activeBatch, static_cast<void*>(b.cmd), int(br));
			std::fflush(stderr);
		}
		if(br != VK_SUCCESS)
			return false;
		b.recording = true;
		b.empty = true;
		b.hasSgMode = false;
		b.batchForceSg32 = false;
		b.boundPipeline = VK_NULL_HANDLE;
		b.profCount = 0;
		b.profNames.clear();
		if(profile && b.queryPool && vkCmdResetQueryPool)
			vkCmdResetQueryPool(b.cmd, b.queryPool, 0, kMaxProfQueries * 2u);
		dirtyComputeWrite = false;
		dirtyTransferWrite = false;
		indirectArgsStaged = false;
		return true;
	}

	void emitBarrierIfNeeded(VkPipelineStageFlags dstStage, VkAccessFlags dstAccess)
	{
		if(!dirtyComputeWrite && !dirtyTransferWrite)
			return;
		CommandBatch& b = batches[activeBatch];
		VkPipelineStageFlags srcStage = 0;
		VkAccessFlags srcAccess = 0;
		if(dirtyComputeWrite)
		{
			srcStage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
			srcAccess |= VK_ACCESS_SHADER_WRITE_BIT;
		}
		if(dirtyTransferWrite)
		{
			srcStage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
			srcAccess |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}
		VkMemoryBarrier mb = {};
		mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		// Also name the coarse MEMORY_READ/WRITE bits. The kernels here reach their buffers through
		// buffer device addresses, and some drivers do not make those writes visible to the next
		// dispatch when only the fine-grained SHADER_* bits are named, which shows up as a lost
		// device on the integrated adapter.
		mb.srcAccessMask = srcAccess | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		mb.dstAccessMask = dstAccess | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		vkCmdPipelineBarrier(b.cmd, srcStage, dstStage, 0, 1, &mb, 0, nullptr, 0, nullptr);
		dirtyComputeWrite = false;
		dirtyTransferWrite = false;
	}

	void logDeviceFaultInfo(VkResult r)
	{
		if(r == VK_ERROR_DEVICE_LOST)
		{
			std::fprintf(stderr, "[PXG_VK_RECENT] head=%u (oldest..newest):\n", recentDispatchHead);
			for(uint32_t i = 0; i < kRecentDispatchCap; ++i)
			{
				const RecentDispatch& rd = recentDispatches[(recentDispatchHead + i) % kRecentDispatchCap];
				if(!rd.name) continue;
				std::fprintf(stderr, "  seq=%llu %s grid=(%u,%u,%u) block=(%u,%u,%u)\n",
					static_cast<unsigned long long>(rd.seq), rd.name,
					rd.grid[0], rd.grid[1], rd.grid[2], rd.block[0], rd.block[1], rd.block[2]);
				if(rd.pcBytes > 0)
				{
					std::fprintf(stderr, "    pc(%u):", rd.pcBytes);
					const uint32_t nq = PxMin<uint32_t>(rd.pcBytes / 8u, 20u);
					for(uint32_t q = 0; q < nq; ++q)
					{
						uint64_t val = 0;
						std::memcpy(&val, rd.pc + q * 8u, 8u);
						std::fprintf(stderr, " [%u]=0x%llx", q * 8u, static_cast<unsigned long long>(val));
					}
					std::fprintf(stderr, "\n");
				}
			}
			std::fflush(stderr);
		}
#ifdef VK_EXT_DEVICE_FAULT_EXTENSION_NAME
		if(r == VK_ERROR_DEVICE_LOST && vkGetDeviceFaultInfoEXT)
		{
			VkDeviceFaultCountsEXT counts = {};
			counts.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT;
			const VkResult fc = vkGetDeviceFaultInfoEXT(device, &counts, nullptr);
			std::fprintf(stderr, "[PXG_VK_FAULT_QUERY] r=%d addrs=%u vendors=%u bin=%zu\n",
				static_cast<int>(fc), counts.addressInfoCount, counts.vendorInfoCount,
				static_cast<size_t>(counts.vendorBinarySize));
			std::fflush(stderr);
			if(fc == VK_SUCCESS)
			{
				std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
				std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
				std::vector<uint8_t> bin(counts.vendorBinarySize);
				VkDeviceFaultInfoEXT info = {};
				info.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT;
				info.pAddressInfos = addrs.empty() ? nullptr : addrs.data();
				info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
				info.pVendorBinaryData = bin.empty() ? nullptr : bin.data();
				if(vkGetDeviceFaultInfoEXT(device, &counts, &info) == VK_SUCCESS)
				{
					std::fprintf(stderr, "[PXG_VK_FAULT] desc=\"%s\" addrs=%u vendors=%u\n",
						info.description, counts.addressInfoCount, counts.vendorInfoCount);
					for(uint32_t ai = 0; ai < counts.addressInfoCount; ++ai)
					{
						const uint64_t faddr = addrs[ai].reportedAddress;
						VkBuffer fb = VK_NULL_HANDLE;
						size_t foff = 0;
						VkAllocRecord* frec = nullptr;
						const bool inAlloc = resolveDevicePtr(faddr, fb, foff, &frec);
						std::fprintf(stderr, "[PXG_VK_FAULT_ADDR] type=%d addr=0x%llx prec=%llu inAlloc=%d recSize=%zu off=%zu\n",
							int(addrs[ai].addressType),
							static_cast<unsigned long long>(faddr),
							static_cast<unsigned long long>(addrs[ai].addressPrecision),
							inAlloc ? 1 : 0, frec ? frec->size : size_t(0), foff);
						auto it = allocsByAddr.upper_bound(faddr);
						if(it != allocsByAddr.begin())
						{
							auto prev = std::prev(it);
							std::fprintf(stderr, "[PXG_VK_FAULT_PREV] base=0x%llx size=%zu end=0x%llx\n",
								static_cast<unsigned long long>(prev->first), prev->second.size,
								static_cast<unsigned long long>(prev->first + prev->second.size));
						}
						if(it != allocsByAddr.end())
						{
							std::fprintf(stderr, "[PXG_VK_FAULT_NEXT] base=0x%llx size=%zu\n",
								static_cast<unsigned long long>(it->first), it->second.size);
						}
						if(!inAlloc)
						{
							std::fprintf(stderr, "[PXG_VK_ALLOCS] total=%zu:", allocsByAddr.size());
							size_t printed = 0;
							for(const auto& kv : allocsByAddr)
							{
								if(printed++ >= 12) { std::fprintf(stderr, " ..."); break; }
								std::fprintf(stderr, " [0x%llx+%zu]", static_cast<unsigned long long>(kv.first), kv.second.size);
							}
							std::fprintf(stderr, "\n");
						}
					}
				}
			}
		}
#else
		PX_UNUSED(r);
#endif
	}

	std::vector<const void*> warnedWorkgroupFuncs;

	bool flushActiveBatch()
	{
		if(deviceLost)
			return false;
		CommandBatch& b = batches[activeBatch];
		if(!b.recording || b.empty)
			return true;

		// Make all prior GPU compute/transfer writes in this batch visible to subsequent
		// batches' shaders/transfers AND host readbacks unconditionally (even if an
		// earlier TRANSFER->COMPUTE barrier already cleared dirtyTransferWrite).
		VkMemoryBarrier mb = {};
		mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
		mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
			VK_ACCESS_HOST_READ_BIT | VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		vkCmdPipelineBarrier(
			b.cmd,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
			0, 1, &mb, 0, nullptr, 0, nullptr);
		dirtyComputeWrite = false;
		dirtyTransferWrite = false;

		b.recording = false;
		const VkResult er = vkEndCommandBuffer(b.cmd);
		if(verbose)
		{
			std::fprintf(stderr, "[PXG_VK_BATCH] flush idx=%u cmd=%p fence=%p endSeq=%llu er=%d\n",
				activeBatch, static_cast<void*>(b.cmd), static_cast<void*>(b.fence),
				static_cast<unsigned long long>(b.endSeq), int(er));
			std::fflush(stderr);
		}
		if(er != VK_SUCCESS)
			return false;

		VkSubmitInfo si = {};
		si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
		si.commandBufferCount = 1;
		si.pCommandBuffers = &b.cmd;
		const VkResult sr = vkQueueSubmit(queue, 1, &si, b.fence);
		if(sr != VK_SUCCESS)
		{
			deviceLost = true;
			std::fprintf(stderr, "[PXG_VK_ERR] vkQueueSubmit failed r=%d\n", static_cast<int>(sr));
			logDeviceFaultInfo(sr);
			std::fflush(stderr);
			return false;
		}

		b.submitted = true;
		activeBatch = (activeBatch + 1u) % kNumBatches;
		return true;
	}

	bool allocStaging(size_t bytes, VkBuffer& outBuf, size_t& outOff, void*& outMapped)
	{
		CommandBatch& b = batches[activeBatch];
		const size_t aligned = alignUpPow2(PxMax<size_t>(bytes, 16u), 16u);
		for(StagingChunk& sc : b.staging)
		{
			if(sc.used + aligned <= sc.capacity)
			{
				outBuf = sc.buffer;
				outOff = sc.used;
				outMapped = sc.mapped + sc.used;
				sc.used += aligned;
				return true;
			}
		}

		const size_t chunkBytes = PxMax<size_t>(size_t(4u) * 1024u * 1024u, alignUpPow2(aligned, 65536u));
		VkAllocRecord tmp;
		if(!createBufferWithBDA(chunkBytes,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			VK_MEMORY_PROPERTY_HOST_CACHED_BIT, tmp))
		{
			return false;
		}
		StagingChunk sc;
		sc.buffer = tmp.buffer;
		sc.memory = tmp.memory;
		sc.mapped = static_cast<uint8_t*>(tmp.mapped);
		sc.capacity = tmp.size;
		sc.used = aligned;
		b.staging.push_back(sc);

		outBuf = sc.buffer;
		outOff = 0;
		outMapped = sc.mapped;
		return true;
	}

	bool initVulkan(int requestedOrdinal, PxErrorCallback& errorCallback)
	{
		const char* envVerbose = std::getenv("PHYSX_VK_VERBOSE");
		verbose = envVerbose && envVerbose[0] && envVerbose[0] != '0';
		const char* envSync = std::getenv("PHYSX_VK_SYNC");
		syncEach = envSync && envSync[0] && envSync[0] != '0';
		const char* envProf = std::getenv("PHYSX_VK_PROFILE");
		profile = envProf && envProf[0] && envProf[0] != '0';

		loader = openVkLoader();
		if(!loader)
		{
			errorCallback.reportError(PxErrorCode::eDEBUG_WARNING, "Vulkan loader not found.", PX_FL);
			return false;
		}

		vkGetInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(loadVkSym(loader, "vkGetInstanceProcAddr"));
		if(!vkGetInstanceProcAddr)
			return false;

		vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
		vkEnumerateInstanceLayerProperties = reinterpret_cast<PFN_vkEnumerateInstanceLayerProperties>(
			vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceLayerProperties"));
		if(!vkCreateInstance)
			return false;

		std::vector<const char*> layers;
		const char* envVal = std::getenv("PHYSX_VK_VALIDATION");
		if(envVal && envVal[0] && envVal[0] != '0' && vkEnumerateInstanceLayerProperties)
		{
			uint32_t lc = 0;
			vkEnumerateInstanceLayerProperties(&lc, nullptr);
			std::vector<VkLayerProperties> avail(lc);
			vkEnumerateInstanceLayerProperties(&lc, avail.data());
			for(const auto& l : avail)
			{
				if(std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation") == 0)
				{
					layers.push_back("VK_LAYER_KHRONOS_validation");
					break;
				}
			}
		}

		VkApplicationInfo app = {};
		app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
		app.pApplicationName = "PhysXGpu_Vulkan";
		// Request the highest loader-supported version. Intel's ICD exposes a
		// reduced extension set (and an older code path) for 1.2 instances,
		// which hides e.g. VK_EXT_device_fault and destabilises compute.
		app.apiVersion = VK_API_VERSION_1_2;
		{
			PFN_vkEnumerateInstanceVersion enumVer = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
				vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
			uint32_t loaderVer = VK_API_VERSION_1_2;
			if(enumVer && enumVer(&loaderVer) == VK_SUCCESS && loaderVer > app.apiVersion)
				app.apiVersion = loaderVer;
		}

		VkInstanceCreateInfo ici = {};
		ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
		ici.pApplicationInfo = &app;
		ici.enabledLayerCount = static_cast<uint32_t>(layers.size());
		ici.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();

		// PHYSX_VK_SYNC_VALIDATION=1 turns on the validation layer's synchronization checks, which
		// report execution dependencies (missing barrier / wrong stage mask / write-after-read)
		// that plain validation does not see.
		std::vector<const char*> instExts;
		VkValidationFeaturesEXT validationFeatures = {};
		validationFeatures.sType = VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT;
		VkValidationFeatureEnableEXT enableSync = VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT;
		{
			const char* envSyncVal = std::getenv("PHYSX_VK_SYNC_VALIDATION");
			const bool wantSync = envSyncVal && envSyncVal[0] && envSyncVal[0] != '0' && !layers.empty();
			if(wantSync)
			{
				PFN_vkEnumerateInstanceExtensionProperties enumExt = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
					vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
				bool hasValidationFeatures = false;
				if(enumExt)
				{
					// VK_EXT_validation_features is provided by the validation layer, so it only
					// shows up when the enumeration is scoped to that layer.
					uint32_t ec = 0;
					enumExt(layers[0], &ec, nullptr);
					std::vector<VkExtensionProperties> avail(ec ? ec : 0);
					if(ec)
						enumExt(layers[0], &ec, avail.data());
					for(const auto& e : avail)
					{
						if(std::strcmp(e.extensionName, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME) == 0)
						{
							hasValidationFeatures = true;
							break;
						}
					}
				}
				if(hasValidationFeatures)
				{
					instExts.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
					validationFeatures.pEnabledValidationFeatures = &enableSync;
					validationFeatures.enabledValidationFeatureCount = 1;
					ici.pNext = &validationFeatures;
					std::fprintf(stderr, "[PXG_VK_SYNC_VALIDATION] enabled (VK_EXT_validation_features)\n");
					std::fflush(stderr);
				}
				else
				{
					std::fprintf(stderr, "[PXG_VK_SYNC_VALIDATION] NOT available: loader has no VK_EXT_validation_features\n");
					std::fflush(stderr);
				}
			}
			ici.enabledExtensionCount = static_cast<uint32_t>(instExts.size());
			ici.ppEnabledExtensionNames = instExts.empty() ? nullptr : instExts.data();
		}

		if(vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS)
		{
			errorCallback.reportError(PxErrorCode::eDEBUG_WARNING, "vkCreateInstance(VK 1.2) failed.", PX_FL);
			return false;
		}

#define LOAD_INST(fn) \
		fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn)); \
		if(!fn) return false;
		LOAD_INST(vkDestroyInstance)
		LOAD_INST(vkEnumeratePhysicalDevices)
		LOAD_INST(vkEnumerateDeviceExtensionProperties)
		LOAD_INST(vkGetPhysicalDeviceProperties2)
		LOAD_INST(vkGetPhysicalDeviceFeatures2)
		LOAD_INST(vkGetPhysicalDeviceMemoryProperties)
		LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties)
		LOAD_INST(vkCreateDevice)
		LOAD_INST(vkGetDeviceProcAddr)
#undef LOAD_INST

		uint32_t devCount = 0;
		if(vkEnumeratePhysicalDevices(instance, &devCount, nullptr) != VK_SUCCESS || devCount == 0)
			return false;
		std::vector<VkPhysicalDevice> pdevs(devCount);
		if(vkEnumeratePhysicalDevices(instance, &devCount, pdevs.data()) != VK_SUCCESS)
			return false;

		const char* adapterFilter = std::getenv("PHYSX_AVBD_GPU_ADAPTER");
		const char* vkDevEnv = std::getenv("PXG_VULKAN_DEVICE");
		int targetSlot = vkDevEnv && vkDevEnv[0] ? std::atoi(vkDevEnv) : requestedOrdinal;

		std::vector<VkCandidate> cands;
		for(uint32_t idx = 0; idx < devCount; ++idx)
		{
			VkCandidate c;
			c.physical = pdevs[idx];
			c.hwIndex = idx;

			uint32_t extCount = 0;
			if(vkEnumerateDeviceExtensionProperties(c.physical, nullptr, &extCount, nullptr) == VK_SUCCESS && extCount > 0)
			{
				std::vector<VkExtensionProperties> exts(extCount);
				if(vkEnumerateDeviceExtensionProperties(c.physical, nullptr, &extCount, exts.data()) == VK_SUCCESS)
				{
					for(const VkExtensionProperties& ep : exts)
					{
						if(std::strcmp(ep.extensionName, VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME) == 0)
							c.hasSubgroupSizeControl = true;
#ifdef VK_EXT_ROBUSTNESS_2_EXTENSION_NAME
						if(std::strcmp(ep.extensionName, VK_EXT_ROBUSTNESS_2_EXTENSION_NAME) == 0)
							c.hasRobustness2 = true;
#endif
#ifdef VK_EXT_DEVICE_FAULT_EXTENSION_NAME
						if(std::strcmp(ep.extensionName, VK_EXT_DEVICE_FAULT_EXTENSION_NAME) == 0)
							c.hasDeviceFault = true;
#endif
					}
				}
			}

			c.props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
			if(c.hasSubgroupSizeControl)
			{
				c.sgCtrlProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
				c.props2.pNext = &c.sgCtrlProps;
			}
			c.fcProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES;
			c.fcProps.pNext = c.props2.pNext;
			c.props2.pNext = &c.fcProps;
			vkGetPhysicalDeviceProperties2(c.physical, &c.props2);
			if(c.props2.properties.apiVersion < VK_API_VERSION_1_2)
				continue;

			c.v12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
			if(c.hasSubgroupSizeControl)
			{
				c.sgCtrlFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
				c.v12.pNext = &c.sgCtrlFeat;
			}
			c.v11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
			c.v11.pNext = &c.v12;
			c.f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
			c.f2.pNext = &c.v11;
			vkGetPhysicalDeviceFeatures2(c.physical, &c.f2);

			if(!c.v12.bufferDeviceAddress || !c.f2.features.shaderInt64)
				continue;

			uint32_t qCount = 0;
			vkGetPhysicalDeviceQueueFamilyProperties(c.physical, &qCount, nullptr);
			std::vector<VkQueueFamilyProperties> qfams(qCount);
			vkGetPhysicalDeviceQueueFamilyProperties(c.physical, &qCount, qfams.data());
			for(uint32_t q = 0; q < qCount; ++q)
			{
				if(qfams[q].queueFlags & VK_QUEUE_COMPUTE_BIT)
				{
					if(c.queueFamily == ~0u || !(qfams[q].queueFlags & VK_QUEUE_GRAPHICS_BIT))
						c.queueFamily = q;
				}
			}
			if(c.queueFamily == ~0u)
				continue;

			vkGetPhysicalDeviceMemoryProperties(c.physical, &c.memProps);
			if(c.props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) c.score = 100;
			else if(c.props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) c.score = 50;
			else c.score = 10;
			cands.push_back(c);
		}
		if(cands.empty())
			return false;

		// Deterministic order: discrete GPUs first, preserving driver index within same class
		std::stable_sort(cands.begin(), cands.end(), [](const VkCandidate& a, const VkCandidate& b) {
			return a.score > b.score;
		});

		const VkCandidate* chosen = nullptr;
		if(adapterFilter && adapterFilter[0])
		{
			for(const auto& c : cands)
			{
				if(containsInsensitive(c.props2.properties.deviceName, adapterFilter))
				{
					chosen = &c;
					break;
				}
			}
		}
		if(!chosen)
		{
			if(targetSlot < 0 || static_cast<size_t>(targetSlot) >= cands.size())
				targetSlot = 0;
			chosen = &cands[static_cast<size_t>(targetSlot)];
		}

		physical = chosen->physical;
		queueFamily = chosen->queueFamily;
		memProps = chosen->memProps;
		deviceName = chosen->props2.properties.deviceName;
		isIntegrated = chosen->props2.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
		requiredSubgroupSize32 = chosen->hasSubgroupSizeControl &&
			chosen->sgCtrlFeat.subgroupSizeControl == VK_TRUE &&
			chosen->sgCtrlProps.minSubgroupSize <= 32u &&
			chosen->sgCtrlProps.maxSubgroupSize >= 32u &&
			(chosen->sgCtrlProps.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0;
		computeFullSubgroups = requiredSubgroupSize32 && (chosen->sgCtrlFeat.computeFullSubgroups == VK_TRUE);
		maxSharedMem = chosen->props2.properties.limits.maxComputeSharedMemorySize;
		maxWorkgroupInvoc = chosen->props2.properties.limits.maxComputeWorkGroupInvocations;
		maxPushConstantBytes = PxMin<uint32_t>(256u, chosen->props2.properties.limits.maxPushConstantsSize);
		timestampPeriodNs = chosen->props2.properties.limits.timestampPeriod;

		totalDeviceMem = 0;
		for(uint32_t h = 0; h < memProps.memoryHeapCount; ++h)
		{
			if((memProps.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) || isIntegrated)
				totalDeviceMem = PxMax<size_t>(totalDeviceMem, static_cast<size_t>(memProps.memoryHeaps[h].size));
		}
		if(totalDeviceMem == 0 && memProps.memoryHeapCount > 0)
			totalDeviceMem = static_cast<size_t>(memProps.memoryHeaps[0].size);

		VkPhysicalDeviceSubgroupSizeControlFeatures enSgCtrl = {};
		enSgCtrl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
		if(requiredSubgroupSize32)
		{
			enSgCtrl.subgroupSizeControl = VK_TRUE;
			enSgCtrl.computeFullSubgroups = computeFullSubgroups ? VK_TRUE : VK_FALSE;
		}

		VkPhysicalDeviceVulkan12Features en12 = {};
		en12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
		en12.pNext = requiredSubgroupSize32 ? &enSgCtrl : nullptr;
		en12.bufferDeviceAddress = VK_TRUE;
		en12.shaderInt8 = chosen->v12.shaderInt8;
		en12.storagePushConstant8 = chosen->v12.storagePushConstant8;
		en12.storageBuffer8BitAccess = chosen->v12.storageBuffer8BitAccess;
		en12.uniformAndStorageBuffer8BitAccess = chosen->v12.uniformAndStorageBuffer8BitAccess;

		VkPhysicalDeviceVulkan11Features en11 = {};
		en11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
		en11.pNext = &en12;
		en11.storagePushConstant16 = chosen->v11.storagePushConstant16;
		en11.storageBuffer16BitAccess = chosen->v11.storageBuffer16BitAccess;
		en11.uniformAndStorageBuffer16BitAccess = chosen->v11.uniformAndStorageBuffer16BitAccess;

		VkPhysicalDeviceFeatures2 en2 = {};
		en2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
		en2.pNext = &en11;
		en2.features.shaderInt64 = VK_TRUE;
		en2.features.shaderInt16 = chosen->f2.features.shaderInt16;
		// CUDA tolerates out-of-bounds device accesses (they read as zero on most
		// drivers); Vulkan leaves them undefined, and Intel's driver turns them
		// into VK_ERROR_DEVICE_LOST. Request robust access so the portable Slang
		// kernels keep CUDA's in-bounds-or-zero semantics.
		en2.features.robustBufferAccess = chosen->f2.features.robustBufferAccess;

#ifdef VK_EXT_ROBUSTNESS_2_EXTENSION_NAME
		// Robustness2 strengthens the guarantee to buffer-device-address (BDA)
		// accesses, which is how every portable kernel dereferences memory.
		VkPhysicalDeviceRobustness2FeaturesEXT enRob2 = {};
		enRob2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
		bool enableRob2 = false;
		if(chosen->hasRobustness2)
		{
			VkPhysicalDeviceRobustness2FeaturesEXT qRob2 = {};
			qRob2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT;
			VkPhysicalDeviceFeatures2 qf = {};
			qf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
			qf.pNext = &qRob2;
			vkGetPhysicalDeviceFeatures2(physical, &qf);
			if(qRob2.robustBufferAccess2 || qRob2.nullDescriptor)
			{
				enRob2.robustBufferAccess2 = qRob2.robustBufferAccess2;
				enRob2.nullDescriptor = qRob2.nullDescriptor;
				enableRob2 = true;
			}
		}
#endif

		const float prio = 1.0f;
		VkDeviceQueueCreateInfo qci = {};
		qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
		qci.queueFamilyIndex = queueFamily;
		qci.queueCount = 1;
		qci.pQueuePriorities = &prio;

		std::vector<const char*> devExts;
		if(requiredSubgroupSize32)
			devExts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
		VkDeviceCreateInfo dci = {};
		dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
		dci.pNext = &en2;
#ifdef VK_EXT_ROBUSTNESS_2_EXTENSION_NAME
		if(enableRob2)
		{
			enRob2.pNext = const_cast<void*>(dci.pNext);
			dci.pNext = &enRob2;
			devExts.push_back(VK_EXT_ROBUSTNESS_2_EXTENSION_NAME);
		}
#endif
		dci.queueCreateInfoCount = 1;
		dci.pQueueCreateInfos = &qci;
#ifdef VK_EXT_DEVICE_FAULT_EXTENSION_NAME
		VkPhysicalDeviceFaultFeaturesEXT enFault = {};
		enFault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
		if(chosen->hasDeviceFault)
		{
			VkPhysicalDeviceFaultFeaturesEXT queryFault = {};
			queryFault.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
			VkPhysicalDeviceFeatures2 qf2 = {};
			qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
			qf2.pNext = &queryFault;
			vkGetPhysicalDeviceFeatures2(physical, &qf2);
			if(queryFault.deviceFault)
			{
				enFault.deviceFault = VK_TRUE;
				enFault.pNext = const_cast<void*>(dci.pNext);
				dci.pNext = &enFault;
				devExts.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
			}
		}
#endif
		dci.enabledExtensionCount = static_cast<uint32_t>(devExts.size());
		dci.ppEnabledExtensionNames = devExts.empty() ? nullptr : devExts.data();

		if(vkCreateDevice(physical, &dci, nullptr, &device) != VK_SUCCESS)
		{
			errorCallback.reportError(PxErrorCode::eDEBUG_WARNING, "vkCreateDevice failed for PhysXGpu Vulkan backend.", PX_FL);
			return false;
		}

#define LOAD_DEV(fn) \
		fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(device, #fn)); \
		if(!fn) return false;
		LOAD_DEV(vkDestroyDevice)
		LOAD_DEV(vkGetDeviceQueue)
		LOAD_DEV(vkCreateBuffer)
		LOAD_DEV(vkDestroyBuffer)
		LOAD_DEV(vkGetBufferMemoryRequirements)
		LOAD_DEV(vkGetBufferDeviceAddress)
		LOAD_DEV(vkAllocateMemory)
		LOAD_DEV(vkFreeMemory)
		LOAD_DEV(vkBindBufferMemory)
		LOAD_DEV(vkMapMemory)
		LOAD_DEV(vkUnmapMemory)
		LOAD_DEV(vkCreateShaderModule)
		LOAD_DEV(vkDestroyShaderModule)
		LOAD_DEV(vkCreatePipelineLayout)
		LOAD_DEV(vkDestroyPipelineLayout)
		LOAD_DEV(vkCreatePipelineCache)
		LOAD_DEV(vkDestroyPipelineCache)
		LOAD_DEV(vkCreateComputePipelines)
		LOAD_DEV(vkDestroyPipeline)
		LOAD_DEV(vkCreateCommandPool)
		LOAD_DEV(vkDestroyCommandPool)
		LOAD_DEV(vkResetCommandPool)
		LOAD_DEV(vkAllocateCommandBuffers)
		LOAD_DEV(vkBeginCommandBuffer)
		LOAD_DEV(vkEndCommandBuffer)
		LOAD_DEV(vkCmdCopyBuffer)
		LOAD_DEV(vkCmdFillBuffer)
		LOAD_DEV(vkCmdPipelineBarrier)
		LOAD_DEV(vkCmdBindPipeline)
		LOAD_DEV(vkCmdPushConstants)
		LOAD_DEV(vkCmdDispatch)
		LOAD_DEV(vkCmdDispatchIndirect)
		LOAD_DEV(vkCreateFence)
		LOAD_DEV(vkDestroyFence)
		LOAD_DEV(vkGetFenceStatus)
		LOAD_DEV(vkWaitForFences)
		LOAD_DEV(vkResetFences)
		LOAD_DEV(vkQueueSubmit)
		LOAD_DEV(vkDeviceWaitIdle)
#undef LOAD_DEV
		vkCreateQueryPool = reinterpret_cast<PFN_vkCreateQueryPool>(vkGetDeviceProcAddr(device, "vkCreateQueryPool"));
		vkDestroyQueryPool = reinterpret_cast<PFN_vkDestroyQueryPool>(vkGetDeviceProcAddr(device, "vkDestroyQueryPool"));
		vkCmdResetQueryPool = reinterpret_cast<PFN_vkCmdResetQueryPool>(vkGetDeviceProcAddr(device, "vkCmdResetQueryPool"));
		vkCmdWriteTimestamp = reinterpret_cast<PFN_vkCmdWriteTimestamp>(vkGetDeviceProcAddr(device, "vkCmdWriteTimestamp"));
		vkGetQueryPoolResults = reinterpret_cast<PFN_vkGetQueryPoolResults>(vkGetDeviceProcAddr(device, "vkGetQueryPoolResults"));
#ifdef VK_EXT_DEVICE_FAULT_EXTENSION_NAME
		vkGetDeviceFaultInfoEXT = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
			vkGetDeviceProcAddr(device, "vkGetDeviceFaultInfoEXT"));
#endif

		vkGetDeviceQueue(device, queueFamily, 0, &queue);

		VkPushConstantRange pcr = {};
		pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
		pcr.offset = 0;
		pcr.size = maxPushConstantBytes;

		VkPipelineLayoutCreateInfo plci = {};
		plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
		plci.pushConstantRangeCount = 1;
		plci.pPushConstantRanges = &pcr;
		if(vkCreatePipelineLayout(device, &plci, nullptr, &sharedPipeLayout) != VK_SUCCESS)
			return false;

		VkPipelineCacheCreateInfo pcci = {};
		pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
		if(vkCreatePipelineCache(device, &pcci, nullptr, &pipelineCache) != VK_SUCCESS)
			return false;

		for(uint32_t i = 0; i < kNumBatches; ++i)
		{
			CommandBatch& b = batches[i];
			VkCommandPoolCreateInfo cpci = {};
			cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
			cpci.queueFamilyIndex = queueFamily;
			cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
			if(vkCreateCommandPool(device, &cpci, nullptr, &b.cmdPool) != VK_SUCCESS)
				return false;
			VkCommandBufferAllocateInfo cbai = {};
			cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
			cbai.commandPool = b.cmdPool;
			cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
			cbai.commandBufferCount = 1;
			if(vkAllocateCommandBuffers(device, &cbai, &b.cmd) != VK_SUCCESS)
				return false;
			VkFenceCreateInfo fci = {};
			fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
			if(vkCreateFence(device, &fci, nullptr, &b.fence) != VK_SUCCESS)
				return false;
			if(profile && vkCreateQueryPool)
			{
				VkQueryPoolCreateInfo qpci = {};
				qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
				qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
				qpci.queryCount = kMaxProfQueries * 2u;
				if(vkCreateQueryPool(device, &qpci, nullptr, &b.queryPool) != VK_SUCCESS)
					b.queryPool = VK_NULL_HANDLE;
			}
		}

		if(verbose)
		{
			std::fprintf(stderr, "[PXG_VULKAN] device=\"%s\" integrated=%d sharedMem=%u maxPush=%u mem=%zuMB reqSg32=%d fullSg=%d hasExt=%d minSg=%u maxSg=%u stg=0x%x pc8=%d b8=%d b16=%d i16=%d\n",
				deviceName.c_str(), isIntegrated ? 1 : 0, maxSharedMem, maxPushConstantBytes,
				totalDeviceMem / (1024u * 1024u),
				requiredSubgroupSize32 ? 1 : 0, computeFullSubgroups ? 1 : 0,
				chosen->hasSubgroupSizeControl ? 1 : 0,
				chosen->sgCtrlProps.minSubgroupSize, chosen->sgCtrlProps.maxSubgroupSize,
				static_cast<unsigned>(chosen->sgCtrlProps.requiredSubgroupSizeStages),
				chosen->v12.storagePushConstant8 ? 1 : 0,
				chosen->v12.storageBuffer8BitAccess ? 1 : 0,
				chosen->v11.storageBuffer16BitAccess ? 1 : 0,
				chosen->f2.features.shaderInt16 ? 1 : 0);
			std::fprintf(stderr, "[PXG_VULKAN_FC] device=\"%s\" denormPreserve32=%u signedZeroInfNanPreserve32=%u roundingModeRTE32=%u denormFlushToZero32=%u\n",
				deviceName.c_str(),
				static_cast<unsigned>(chosen->fcProps.shaderDenormPreserveFloat32),
				static_cast<unsigned>(chosen->fcProps.shaderSignedZeroInfNanPreserveFloat32),
				static_cast<unsigned>(chosen->fcProps.shaderRoundingModeRTEFloat32),
				static_cast<unsigned>(chosen->fcProps.shaderDenormFlushToZeroFloat32));
			std::fflush(stderr);
		}
		return true;
	}

	void shutdown()
	{
		if(device)
		{
			waitAll();
			vkDeviceWaitIdle(device);
			if(profile && !profStats.empty())
			{
				std::vector<std::pair<std::string, ProfAccum>> rows(profStats.begin(), profStats.end());
				std::sort(rows.begin(), rows.end(), [](const std::pair<std::string, ProfAccum>& a,
					const std::pair<std::string, ProfAccum>& b) { return a.second.totalMs > b.second.totalMs; });
				double grandTotal = 0.0;
				uint64_t grandCalls = 0;
				for(const auto& r : rows) { grandTotal += r.second.totalMs; grandCalls += r.second.count; }
				std::fprintf(stderr, "[PXG_VK_PROFILE] totalGpuMs=%.3f totalDispatches=%llu\n",
					grandTotal, static_cast<unsigned long long>(grandCalls));
				const size_t limit = PxMin<size_t>(rows.size(), 30u);
				for(size_t i = 0; i < limit; ++i)
				{
					const double pct = grandTotal > 0.0 ? (100.0 * rows[i].second.totalMs / grandTotal) : 0.0;
					const double avgUs = rows[i].second.count ? (1000.0 * rows[i].second.totalMs / double(rows[i].second.count)) : 0.0;
					std::fprintf(stderr, "  %6.2f%% %8.3fms (%6llu calls, %6.1fus/call) %s\n",
						pct, rows[i].second.totalMs, static_cast<unsigned long long>(rows[i].second.count),
						avgUs, rows[i].first.c_str());
				}
				std::fflush(stderr);
			}

			for(VkSlangModule* m : modules)
			{
				for(VkKernelFunc* fn : m->funcList)
				{
					if(fn->pipeline) vkDestroyPipeline(device, fn->pipeline, nullptr);
					delete fn;
				}
				for(VkShaderModule sm : m->shaderModules)
					if(sm) vkDestroyShaderModule(device, sm, nullptr);
				delete m;
			}
			modules.clear();

			for(VkStreamObj* s : streams) delete s;
			streams.clear();
			for(VkEventObj* e : events) delete e;
			events.clear();

			for(auto& kv : allocsByAddr)
			{
				VkAllocRecord& r = kv.second;
				if(r.mapped && r.memory) vkUnmapMemory(device, r.memory);
				if(r.buffer) vkDestroyBuffer(device, r.buffer, nullptr);
				if(r.memory) vkFreeMemory(device, r.memory, nullptr);
			}
			allocsByAddr.clear();
			allocsByHost.clear();

			for(uint32_t i = 0; i < kNumBatches; ++i)
			{
				CommandBatch& b = batches[i];
				for(StagingChunk& sc : b.staging)
				{
					if(sc.mapped && sc.memory) vkUnmapMemory(device, sc.memory);
					if(sc.buffer) vkDestroyBuffer(device, sc.buffer, nullptr);
					if(sc.memory) vkFreeMemory(device, sc.memory, nullptr);
				}
				b.staging.clear();
				if(b.queryPool && vkDestroyQueryPool) vkDestroyQueryPool(device, b.queryPool, nullptr);
				if(b.fence) vkDestroyFence(device, b.fence, nullptr);
				if(b.cmdPool) vkDestroyCommandPool(device, b.cmdPool, nullptr);
			}

			if(pipelineCache) vkDestroyPipelineCache(device, pipelineCache, nullptr);
			if(sharedPipeLayout) vkDestroyPipelineLayout(device, sharedPipeLayout, nullptr);
			vkDestroyDevice(device, nullptr);
			device = VK_NULL_HANDLE;
		}
		if(instance && vkDestroyInstance)
		{
			vkDestroyInstance(instance, nullptr);
			instance = VK_NULL_HANDLE;
		}
		if(loader)
		{
			closeVkLoader(loader);
			loader = nullptr;
		}
	}
};

class VulkanCudaCtx : public PxCudaContext, public PxUserAllocated
{
public:
	VulkanBackendState& mState;
	PxCUresult mLastResult;
	bool mLaunchSynchronous;
	bool mIsInAbortMode;

	VulkanCudaCtx(VulkanBackendState& state, PxDeviceAllocatorCallback* deviceCb,
		PxPinnedHostAllocatorCallback* hostCb, bool launchSync)
		: mState(state)
		, mLastResult(CUDA_SUCCESS)
		, mLaunchSynchronous(launchSync)
		, mIsInAbortMode(false)
	{
		mDeviceAllocatorCallback = deviceCb;
		mPinnedHostAllocatorCallback = hostCb;
	}

	void release() PX_OVERRIDE PX_FINAL { PX_DELETE_THIS; }
	bool supportsHardwareTex3D() const PX_OVERRIDE PX_FINAL { return false; }
	bool isCudaBackend() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesCoherentPinnedEvent() const PX_OVERRIDE PX_FINAL { return false; }

	PxCUresult memAlloc(CUdeviceptr* dptr, size_t bytesize) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		*dptr = 0;
		if(mIsInAbortMode) return mLastResult;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkAllocRecord rec;
		if(!mState.createBufferWithBDA(bytesize, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, rec))
			return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
		mState.allocatedDeviceBytes += rec.size;
		mState.allocsByAddr[rec.deviceAddr] = rec;
		*dptr = rec.deviceAddr;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult memFree(CUdeviceptr dptr) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		auto it = mState.allocsByAddr.find(dptr);
		if(it == mState.allocsByAddr.end())
			return CUDA_ERROR_INVALID_VALUE;
		mState.waitAll();
		VkAllocRecord rec = it->second;
		mState.allocatedDeviceBytes -= PxMin(mState.allocatedDeviceBytes, rec.size);
		if(rec.mapped && rec.memory) mState.vkUnmapMemory(mState.device, rec.memory);
		if(rec.buffer) mState.vkDestroyBuffer(mState.device, rec.buffer, nullptr);
		if(rec.memory) mState.vkFreeMemory(mState.device, rec.memory, nullptr);
		mState.allocsByAddr.erase(it);
		return CUDA_SUCCESS;
	}

	PxCUresult memHostAlloc(void** pp, size_t bytesize, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(!pp) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		*pp = nullptr;
		if(mIsInAbortMode) return mLastResult;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkAllocRecord rec;
		if(!mState.createBufferWithBDA(bytesize,
			VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
			VK_MEMORY_PROPERTY_HOST_CACHED_BIT, rec))
		{
			return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
		}
		mState.allocsByAddr[rec.deviceAddr] = rec;
		mState.allocsByHost[reinterpret_cast<uintptr_t>(rec.mapped)] = rec.deviceAddr;
		*pp = rec.mapped;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult memFreeHost(void* p) PX_OVERRIDE PX_FINAL
	{
		if(!p) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		auto hit = mState.allocsByHost.find(reinterpret_cast<uintptr_t>(p));
		if(hit == mState.allocsByHost.end())
			return CUDA_ERROR_INVALID_VALUE;
		mState.waitAll();
		auto ait = mState.allocsByAddr.find(hit->second);
		if(ait != mState.allocsByAddr.end())
		{
			VkAllocRecord rec = ait->second;
			if(rec.mapped && rec.memory) mState.vkUnmapMemory(mState.device, rec.memory);
			if(rec.buffer) mState.vkDestroyBuffer(mState.device, rec.buffer, nullptr);
			if(rec.memory) mState.vkFreeMemory(mState.device, rec.memory, nullptr);
			mState.allocsByAddr.erase(ait);
		}
		mState.allocsByHost.erase(hit);
		return CUDA_SUCCESS;
	}

	PxCUresult memHostGetDevicePointer(CUdeviceptr* pdptr, void* p, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(!pdptr) return CUDA_ERROR_INVALID_VALUE;
		*pdptr = 0;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		CUdeviceptr dev = 0;
		if(!mState.resolveHostPtr(p, dev))
			return CUDA_ERROR_INVALID_VALUE;
		*pdptr = dev;
		return CUDA_SUCCESS;
	}

	PxCUresult moduleLoadDataEx(CUmodule* module, const void* image, unsigned int /*numOptions*/,
		PxCUjit_option* /*options*/, void** /*optionValues*/) PX_OVERRIDE PX_FINAL
	{
		if(!module || !image) return CUDA_ERROR_INVALID_VALUE;
		*module = nullptr;
		const PxgSpvPakHeader* hdr = reinterpret_cast<const PxgSpvPakHeader*>(image);
		if(hdr->magic != PXG_SPV_PAK_MAGIC || hdr->version != PXG_SPV_PAK_VERSION)
			return CUDA_ERROR_NO_BINARY_FOR_GPU;

		const uint8_t* base = reinterpret_cast<const uint8_t*>(image);
		const PxgSpvTuDesc* tus = reinterpret_cast<const PxgSpvTuDesc*>(base + hdr->tusOffset);
		const PxgSpvEntryDesc* entries = reinterpret_cast<const PxgSpvEntryDesc*>(base + hdr->entriesOffset);
		const PxgSpvParamDesc* params = reinterpret_cast<const PxgSpvParamDesc*>(base + hdr->paramsOffset);
		const char* strings = reinterpret_cast<const char*>(base + hdr->stringsOffset);
		const uint8_t* spvBase = base + hdr->spvDataOffset;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkSlangModule* mod = new VkSlangModule();
		mod->pakBase = nullptr;
		if(hdr->stringsSize > 0)
		{
			const uint8_t* strBytes = reinterpret_cast<const uint8_t*>(strings);
			mod->ownedBytes.assign(strBytes, strBytes + hdr->stringsSize);
		}
		const char* ownedStrings = mod->ownedBytes.empty()
			? ""
			: reinterpret_cast<const char*>(mod->ownedBytes.data());
		mod->shaderModules.resize(hdr->tuCount, VK_NULL_HANDLE);
		std::vector<bool> tuUsesSubgroup(hdr->tuCount, false);
		for(uint32_t t = 0; t < hdr->tuCount; ++t)
		{
			VkShaderModuleCreateInfo smci = {};
			smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
			smci.codeSize = tus[t].spvSize;
			smci.pCode = reinterpret_cast<const uint32_t*>(spvBase + tus[t].spvOffset);
			tuUsesSubgroup[t] = spvUsesSubgroup(smci.pCode, smci.codeSize / sizeof(uint32_t));
			if(mState.vkCreateShaderModule(mState.device, &smci, nullptr, &mod->shaderModules[t]) != VK_SUCCESS)
			{
				for(VkShaderModule s : mod->shaderModules)
					if(s) mState.vkDestroyShaderModule(mState.device, s, nullptr);
				delete mod;
				return CUDA_ERROR_UNKNOWN;
			}
		}

		for(uint32_t e = 0; e < hdr->entryCount; ++e)
		{
			const PxgSpvEntryDesc& ed = entries[e];
			if(ed.nameOffset >= hdr->stringsSize)
				continue;
			const char* ename = ownedStrings + ed.nameOffset;
			if(ed.tuIndex >= hdr->tuCount || ed.pushConstantBytes > mState.maxPushConstantBytes)
				continue;
			VkKernelFunc* kf = new VkKernelFunc();
			kf->meta = ed;
			kf->shaderModule = mod->shaderModules[ed.tuIndex];
			kf->name = ename;
			kf->spvSize = tus[ed.tuIndex].spvSize;
			kf->usesSubgroup = tuUsesSubgroup[ed.tuIndex];
			kf->forceSg32 = mState.requiredSubgroupSize32 && (kf->usesSubgroup || kf->spvSize < 56000u);
			kf->params.assign(params + ed.paramStart, params + ed.paramStart + ed.paramCount);
			mod->funcList.push_back(kf);
			mod->functions[ename] = kf;
		}
		mState.modules.push_back(mod);
		*module = reinterpret_cast<CUmodule>(mod);
		return CUDA_SUCCESS;
	}

	PxCUresult moduleGetFunction(CUfunction* hfunc, CUmodule hmod, const char* name) PX_OVERRIDE PX_FINAL
	{
		if(!hfunc || !hmod || !name) return CUDA_ERROR_INVALID_VALUE;
		*hfunc = nullptr;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkSlangModule* mod = reinterpret_cast<VkSlangModule*>(hmod);
		auto it = mod->functions.find(name);
		if(it == mod->functions.end())
			return CUDA_ERROR_INVALID_VALUE;
		*hfunc = reinterpret_cast<CUfunction>(it->second);
		return CUDA_SUCCESS;
	}

	PxCUresult moduleGetGlobal(CUdeviceptr* /*dptr*/, size_t* /*bytesize*/, CUmodule /*hmod*/, const char* /*name*/) PX_OVERRIDE PX_FINAL
	{
		return CUDA_ERROR_INVALID_VALUE;
	}

	PxCUresult moduleUnload(CUmodule hmod) PX_OVERRIDE PX_FINAL
	{
		if(!hmod) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkSlangModule* mod = reinterpret_cast<VkSlangModule*>(hmod);
		auto it = std::find(mState.modules.begin(), mState.modules.end(), mod);
		if(it == mState.modules.end())
			return CUDA_SUCCESS;
		mState.waitAll();
		for(VkKernelFunc* fn : mod->funcList)
		{
			if(fn->pipeline) mState.vkDestroyPipeline(mState.device, fn->pipeline, nullptr);
			delete fn;
		}
		for(VkShaderModule sm : mod->shaderModules)
			if(sm) mState.vkDestroyShaderModule(mState.device, sm, nullptr);
		mState.modules.erase(it);
		delete mod;
		return CUDA_SUCCESS;
	}

	PxCUresult streamCreate(CUstream* phStream, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		return streamCreateWithPriority(phStream, 0, 0);
	}

	PxCUresult streamCreateWithPriority(CUstream* phStream, unsigned int /*flags*/, int priority) PX_OVERRIDE PX_FINAL
	{
		if(!phStream) return CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkStreamObj* s = new VkStreamObj();
		s->priority = priority;
		mState.streams.push_back(s);
		*phStream = reinterpret_cast<CUstream>(s);
		return CUDA_SUCCESS;
	}

	PxCUresult streamFlush(CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.pollCompletedBatches();
		if(!mState.flushActiveBatch())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult streamQuery(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.pollCompletedBatches();
		mState.flushActiveBatch();
		VkStreamObj* s = reinterpret_cast<VkStreamObj*>(hStream);
		const uint64_t target = s ? s->lastSeq : (mState.nextSeq - 1u);
		return (target <= mState.completedSeq) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
	}

	PxCUresult streamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		if(hStream && hEvent)
		{
			std::lock_guard<std::recursive_mutex> lock(mState.mutex);
			VkStreamObj* s = reinterpret_cast<VkStreamObj*>(hStream);
			VkEventObj* ev = reinterpret_cast<VkEventObj*>(hEvent);
			if(ev->seq > s->lastSeq)
				s->lastSeq = ev->seq;
		}
		return CUDA_SUCCESS;
	}

	PxCUresult streamWaitEvent(CUstream hStream, CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		return streamWaitEvent(hStream, hEvent, 0);
	}

	PxCUresult streamDestroy(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(!hStream) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkStreamObj* s = reinterpret_cast<VkStreamObj*>(hStream);
		auto it = std::find(mState.streams.begin(), mState.streams.end(), s);
		if(it != mState.streams.end())
		{
			mState.streams.erase(it);
			delete s;
		}
		return CUDA_SUCCESS;
	}

	PxCUresult streamSynchronize(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkStreamObj* s = reinterpret_cast<VkStreamObj*>(hStream);
		const uint64_t target = s ? s->lastSeq : (mState.nextSeq - 1u);
		if(!mState.waitSeq(target))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult eventCreate(CUevent* phEvent, unsigned int Flags) PX_OVERRIDE PX_FINAL
	{
		if(!phEvent) return CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkEventObj* ev = new VkEventObj();
		ev->flags = Flags;
		mState.events.push_back(ev);
		*phEvent = reinterpret_cast<CUevent>(ev);
		return CUDA_SUCCESS;
	}

	PxCUresult eventRecord(CUevent hEvent, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkEventObj* ev = reinterpret_cast<VkEventObj*>(hEvent);
		VkStreamObj* s = reinterpret_cast<VkStreamObj*>(hStream);
		ev->seq = s ? s->lastSeq : (mState.nextSeq - 1u);
		return CUDA_SUCCESS;
	}

	PxCUresult eventQuery(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.pollCompletedBatches();
		VkEventObj* ev = reinterpret_cast<VkEventObj*>(hEvent);
		if(ev->seq <= mState.completedSeq)
			return CUDA_SUCCESS;
		CommandBatch& cur = mState.batches[mState.activeBatch];
		if(cur.recording && !cur.empty && cur.endSeq >= ev->seq)
			mState.flushActiveBatch();
		mState.pollCompletedBatches();
		return (ev->seq <= mState.completedSeq) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
	}

	PxCUresult eventSynchronize(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkEventObj* ev = reinterpret_cast<VkEventObj*>(hEvent);
		if(!mState.waitSeq(ev->seq))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult eventDestroy(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkEventObj* ev = reinterpret_cast<VkEventObj*>(hEvent);
		auto it = std::find(mState.events.begin(), mState.events.end(), ev);
		if(it != mState.events.end())
		{
			mState.events.erase(it);
			delete ev;
		}
		return CUDA_SUCCESS;
	}

	PxCUresult launchKernelImpl(
		CUfunction f,
		PxU32 gridDimX, PxU32 gridDimY, PxU32 gridDimZ,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ,
		PxU32 /*sharedMemBytes*/,
		CUstream hStream,
		PxCudaKernelParam* typedParams,
		size_t typedBytes,
		void** rawParams,
		CUdeviceptr indirectArgsPtr = 0)
	{
		if(mIsInAbortMode)
			return mLastResult;
		if(!f)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;
		const bool isIndirect = (indirectArgsPtr != 0);
		if(!isIndirect && (!gridDimX || !gridDimY || !gridDimZ))
			return CUDA_SUCCESS;

		VkKernelFunc* kf = reinterpret_cast<VkKernelFunc*>(f);
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		VkBuffer indirectBuf = VK_NULL_HANDLE;
		size_t indirectOff = 0;
		if(isIndirect)
		{
			VkAllocRecord* indRec = nullptr;
			if(!mState.vkCmdDispatchIndirect ||
				!mState.resolveDevicePtr(indirectArgsPtr, indirectBuf, indirectOff, &indRec) ||
				!indRec || (indirectOff & 3u) != 0u || indirectOff + 12u > indRec->size)
				return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(mState.verbose)
		{
			if(blockDimX != kf->meta.wgX || blockDimY != kf->meta.wgY || blockDimZ != kf->meta.wgZ)
			{
				if(std::find(mState.warnedWorkgroupFuncs.begin(), mState.warnedWorkgroupFuncs.end(), kf) == mState.warnedWorkgroupFuncs.end())
				{
					mState.warnedWorkgroupFuncs.push_back(kf);
					std::fprintf(stderr, "[PXG_VULKAN_WARN] workgroup mismatch on %s: host=(%u,%u,%u) spv=(%u,%u,%u)\n",
						kf->name, blockDimX, blockDimY, blockDimZ, kf->meta.wgX, kf->meta.wgY, kf->meta.wgZ);
					std::fflush(stderr);
				}
			}
		}

		if(!kf->pipeline)
		{
			if(mState.verbose)
			{
				std::fprintf(stderr, "[PXG_VK_PIPE] compiling %s (tu=%u mod=%p layout=%p cache=%p)\n",
					kf->name, kf->meta.tuIndex, static_cast<void*>(kf->shaderModule),
					static_cast<void*>(mState.sharedPipeLayout), static_cast<void*>(mState.pipelineCache));
				std::fflush(stderr);
			}
			VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSg = {};
			reqSg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
			reqSg.requiredSubgroupSize = 32u;

			VkComputePipelineCreateInfo cpci = {};
			cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
			cpci.basePipelineIndex = -1;
			cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
			cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
			cpci.stage.module = kf->shaderModule;
			cpci.stage.pName = kf->name;
			if(kf->forceSg32)
			{
				cpci.stage.pNext = &reqSg;
				const uint32_t wgTotal = kf->meta.wgX * kf->meta.wgY * kf->meta.wgZ;
				if(mState.computeFullSubgroups && wgTotal >= 32u && (wgTotal % 32u) == 0u)
					cpci.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
			}
			cpci.layout = mState.sharedPipeLayout;
			VkResult pr = mState.vkCreateComputePipelines(mState.device, mState.pipelineCache, 1, &cpci, nullptr, &kf->pipeline);
			if(pr != VK_SUCCESS || !kf->pipeline)
			{
				std::fprintf(stderr, "[PXG_VK_PIPE_ERR] %s pr=%d pipe=%p (retrying without cache)\n",
					kf->name, static_cast<int>(pr), static_cast<void*>(kf->pipeline));
				kf->pipeline = VK_NULL_HANDLE;
				pr = mState.vkCreateComputePipelines(mState.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &kf->pipeline);
				std::fprintf(stderr, "[PXG_VK_PIPE_RETRY] %s pr=%d pipe=%p\n",
					kf->name, static_cast<int>(pr), static_cast<void*>(kf->pipeline));
				std::fflush(stderr);
				if(pr != VK_SUCCESS || !kf->pipeline)
					return mLastResult = CUDA_ERROR_UNKNOWN;
			}
		}

		uint8_t pushBuf[256] = {};
		const uint32_t userCount = typedParams
			? static_cast<uint32_t>(typedBytes / sizeof(PxCudaKernelParam))
			: 64u;
		for(const PxgSpvParamDesc& p : kf->params)
		{
			if(uint32_t(p.offset) + p.size > sizeof(pushBuf))
				return mLastResult = CUDA_ERROR_INVALID_VALUE;
			switch(p.kind)
			{
			case PXG_SPV_PARAM_BLOCK_DIM_X:
			{
				const uint32_t v = blockDimX;
				std::memcpy(pushBuf + p.offset, &v, 4);
				break;
			}
			case PXG_SPV_PARAM_BLOCK_DIM_Y:
			{
				const uint32_t v = blockDimY;
				std::memcpy(pushBuf + p.offset, &v, 4);
				break;
			}
			case PXG_SPV_PARAM_GRID_DIM_X:
			{
				const uint32_t v = gridDimX;
				std::memcpy(pushBuf + p.offset, &v, 4);
				break;
			}
			case PXG_SPV_PARAM_GROUP_DIM_3:
			{
				const uint32_t v[3] = { blockDimX, blockDimY, blockDimZ };
				std::memcpy(pushBuf + p.offset, v, 12);
				break;
			}
			case PXG_SPV_PARAM_USER:
			default:
			{
				if(p.userIndex >= userCount)
					return mLastResult = CUDA_ERROR_INVALID_VALUE;
				const void* src = typedParams ? typedParams[p.userIndex].data : rawParams[p.userIndex];
				if(!src)
					return mLastResult = CUDA_ERROR_INVALID_VALUE;
				if(p.flags & PXG_SPV_FLAG_BOOL)
				{
					const size_t hsz = typedParams ? typedParams[p.userIndex].size : 1u;
					uint32_t bval = 0;
					if(hsz >= 4)
						bval = (*reinterpret_cast<const uint32_t*>(src) != 0u) ? 1u : 0u;
					else
						bval = (*reinterpret_cast<const uint8_t*>(src) != 0u) ? 1u : 0u;
					std::memcpy(pushBuf + p.offset, &bval, 4);
				}
				else
				{
					const size_t csz = typedParams
						? PxMin<size_t>(typedParams[p.userIndex].size, p.size)
						: static_cast<size_t>(p.size);
					std::memcpy(pushBuf + p.offset, src, csz);
				}
				break;
			}
			}
		}

		if(!mState.ensureRecording())
			return mLastResult = CUDA_ERROR_UNKNOWN;

		{
			CommandBatch& curB = mState.batches[mState.activeBatch];
			if(!curB.empty && curB.hasSgMode && curB.batchForceSg32 != kf->forceSg32)
			{
				// On Intel Xe-LP (integrated), huge non-subgroup kernels (>=100 KB, SIMD8/16 with
				// large per-thread scratch) cannot overlap in flight with SIMD32 batches without
				// triggering VK_ERROR_DEVICE_LOST; drain only on SIMD-mode transitions.
				const bool drained = mState.isIntegrated ? mState.waitAll() : mState.flushActiveBatch();
				if(!drained || !mState.ensureRecording())
					return mLastResult = CUDA_ERROR_UNKNOWN;
			}
		}

		CommandBatch& b = mState.batches[mState.activeBatch];
		b.hasSgMode = true;
		b.batchForceSg32 = kf->forceSg32;
		if(isIndirect && !mState.indirectArgsStaged)
		{
			mState.emitBarrierIfNeeded(
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
		}
		else
		{
			mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
		}
		if(!isIndirect)
			mState.indirectArgsStaged = false;

		if(b.boundPipeline != kf->pipeline)
		{
			mState.vkCmdBindPipeline(b.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kf->pipeline);
			b.boundPipeline = kf->pipeline;
		}
		if(mState.verbose)
		{
			std::fprintf(stderr,
				"[PXG_VK_LAUNCH] %s grid=(%u,%u,%u) ind=%d block=(%u,%u,%u) batch=%u cmd=%p rec=%d pipe=%p bound=%p pc=%u\n",
				kf->name, gridDimX, gridDimY, gridDimZ, isIndirect ? 1 : 0, blockDimX, blockDimY, blockDimZ,
				mState.activeBatch, static_cast<void*>(b.cmd), b.recording ? 1 : 0,
				static_cast<void*>(kf->pipeline), static_cast<void*>(b.boundPipeline),
				kf->meta.pushConstantBytes);
			std::fflush(stderr);
		}
		if(kf->meta.pushConstantBytes > 0)
		{
			const uint32_t pcSize = static_cast<uint32_t>(alignUpPow2(kf->meta.pushConstantBytes, 4u));
			mState.vkCmdPushConstants(b.cmd, mState.sharedPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pcSize, pushBuf);
		}
		const bool doProf = mState.profile && b.queryPool && mState.vkCmdWriteTimestamp &&
			b.profCount < VulkanBackendState::kMaxProfQueries;
		const uint32_t profSlot = doProf ? b.profCount : 0u;
		if(doProf)
		{
			mState.vkCmdWriteTimestamp(b.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, b.queryPool, profSlot * 2u);
		}
		if(isIndirect)
			mState.vkCmdDispatchIndirect(b.cmd, indirectBuf, static_cast<VkDeviceSize>(indirectOff));
		else
			mState.vkCmdDispatch(b.cmd, gridDimX, gridDimY, gridDimZ);
		if(doProf)
		{
			mState.vkCmdWriteTimestamp(b.cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, b.queryPool, profSlot * 2u + 1u);
			b.profNames.push_back(kf->name);
			++b.profCount;
		}

		const uint64_t seq = mState.nextSeq++;
		{
			VulkanBackendState::RecentDispatch& rd =
				mState.recentDispatches[mState.recentDispatchHead % VulkanBackendState::kRecentDispatchCap];
			rd.name = kf->name;
			rd.seq = seq;
			rd.grid[0] = gridDimX; rd.grid[1] = gridDimY; rd.grid[2] = gridDimZ;
			rd.block[0] = blockDimX; rd.block[1] = blockDimY; rd.block[2] = blockDimZ;
			rd.pcBytes = PxMin<uint32_t>(kf->meta.pushConstantBytes, uint32_t(sizeof(rd.pc)));
			if(rd.pcBytes > 0)
				std::memcpy(rd.pc, pushBuf, rd.pcBytes);
			++mState.recentDispatchHead;
		}
		b.empty = false;
		b.endSeq = seq;
		if(hStream)
			reinterpret_cast<VkStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyComputeWrite = true;

		if(mLaunchSynchronous || mState.syncEach)
		{
			if(!mState.waitSeq(seq))
				return mLastResult = CUDA_ERROR_UNKNOWN;
		}
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult launchKernel(
		CUfunction f,
		PxU32 gridDimX, PxU32 gridDimY, PxU32 gridDimZ,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ,
		PxU32 sharedMemBytes,
		CUstream hStream,
		PxCudaKernelParam* kernelParams,
		size_t kernelParamsSizeInBytes,
		void** /*extra*/,
		const char* /*file*/,
		int /*line*/) PX_OVERRIDE PX_FINAL
	{
		return launchKernelImpl(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
			sharedMemBytes, hStream, kernelParams, kernelParamsSizeInBytes, nullptr);
	}

	PxCUresult launchKernel(
		CUfunction f,
		PxU32 gridDimX, PxU32 gridDimY, PxU32 gridDimZ,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ,
		PxU32 sharedMemBytes,
		CUstream hStream,
		void** kernelParams,
		void** /*extra*/,
		const char* /*file*/,
		int /*line*/) PX_OVERRIDE PX_FINAL
	{
		return launchKernelImpl(f, gridDimX, gridDimY, gridDimZ, blockDimX, blockDimY, blockDimZ,
			sharedMemBytes, hStream, nullptr, 0, kernelParams);
	}

	bool supportsIndirectDispatch() const PX_OVERRIDE PX_FINAL
	{
		return mState.vkCmdDispatchIndirect != nullptr;
	}

	PxCUresult stageIndirectDispatchArgs(CUdeviceptr /*argsDevicePtr*/, size_t /*bytes*/, CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode)
			return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		if((mState.dirtyComputeWrite || mState.dirtyTransferWrite) && mState.ensureRecording())
		{
			mState.emitBarrierIfNeeded(
				VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
				VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
		}
		mState.indirectArgsStaged = true;
		return CUDA_SUCCESS;
	}

	PxCUresult launchKernelIndirect(
		CUfunction f,
		CUdeviceptr indirectArgsPtr,
		PxU32 blockDimX, PxU32 blockDimY, PxU32 blockDimZ,
		PxU32 sharedMemBytes,
		CUstream hStream,
		void** kernelParams,
		const char* /*file*/,
		int /*line*/) PX_OVERRIDE PX_FINAL
	{
		return launchKernelImpl(f, 0u, 1u, 1u, blockDimX, blockDimY, blockDimZ,
			sharedMemBytes, hStream, nullptr, 0, kernelParams, indirectArgsPtr);
	}

	PxCUresult memcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstHost || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		PxCUresult r = memcpyDtoHAsync(dstHost, srcDevice, ByteCount, nullptr);
		if(r != CUDA_SUCCESS) return r;
		if(!mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoHAsync(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0)
			return mLastResult;
		if(!dstHost || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		VkBuffer srcBuf = VK_NULL_HANDLE;
		size_t srcOff = 0;
		VkAllocRecord* srcRec = nullptr;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff, &srcRec) || !srcRec ||
			ByteCount > srcRec->size || srcOff > srcRec->size - ByteCount)
		{
			return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(!mState.ensureRecording())
		{
			return mLastResult = CUDA_ERROR_UNKNOWN;
		}

		CommandBatch& b = mState.batches[mState.activeBatch];
		// The copy reads srcBuf and writes its destination, so both access kinds must be made
		// available. Allowing only TRANSFER_WRITE leaves the read of a source that was written
		// earlier (by a compute dispatch, a fill or another copy) unsynchronised, which the
		// synchronization validator reports as SYNC-HAZARD-READ-AFTER-WRITE.
		mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);

		// A destination inside a registered pinned allocation is itself a host-visible,
		// host-coherent buffer, so the GPU can copy straight into it. That preserves CUDA's
		// stream ordering: the copy is complete before any later GPU work signals, and PhysX
		// relies on it (the GPU broadphase reads its descriptors back this way and then spins
		// on a GPU-written event instead of waiting on the copy).
		CUdeviceptr dstDevAddr = 0;
		VkBuffer dstBuf = VK_NULL_HANDLE;
		size_t dstOff = 0;
		VkAllocRecord* dstRec = nullptr;
		// The destination range must fit its buffer, not merely start inside it: a copy whose
		// size runs past the end is out of range for vkCmdCopyBuffer and faults the device.
		const bool direct = mState.resolveHostPtr(dstHost, dstDevAddr) &&
			mState.resolveDevicePtr(dstDevAddr, dstBuf, dstOff, &dstRec) && dstRec &&
			ByteCount <= dstRec->size && dstOff <= dstRec->size - ByteCount &&
			((dstOff | srcOff | ByteCount) & 3u) == 0u;

		if(direct)
		{
			VkBufferCopy region = { srcOff, dstOff, ByteCount };
			mState.vkCmdCopyBuffer(b.cmd, srcBuf, dstBuf, 1, &region);
		}
		else
		{
			// Vulkan requires vkCmdCopyBuffer offsets/sizes to be multiples of 4.
			// PhysX issues byte-granular readbacks (contact streams), so align the
			// device side down, copy through staging, and carry the delta on the
			// host side. A direct copy cannot express the delta.
			const size_t srcAligned = srcOff & ~size_t(3);
			const size_t srcDelta = srcOff - srcAligned;
			size_t copyBytes = alignUpPow2(ByteCount + srcDelta, 4);
			// Rounding up to 4 bytes can push the range past the end of the source allocation
			// when the request ends on its last bytes; never issue the transfer out of range.
			const size_t srcAvail = srcRec->size - srcAligned;
			if(copyBytes > srcAvail)
			{
				copyBytes = srcAvail & ~size_t(3);
				if(copyBytes < ByteCount + srcDelta)
					return mLastResult = CUDA_ERROR_INVALID_VALUE;
			}

			VkBuffer stBuf = VK_NULL_HANDLE;
			size_t stOff = 0;
			void* stMapped = nullptr;
			if(!mState.allocStaging(copyBytes, stBuf, stOff, stMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			VkBufferCopy region = { srcAligned, stOff, copyBytes };
			mState.vkCmdCopyBuffer(b.cmd, srcBuf, stBuf, 1, &region);
			b.readbacks.push_back({ static_cast<uint8_t*>(stMapped) + srcDelta, dstHost, ByteCount });
		}

		const uint64_t seq = mState.nextSeq++;
		b.empty = false;
		b.endSeq = seq;
		if(hStream)
			reinterpret_cast<VkStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyTransferWrite = true;
		mState.indirectArgsStaged = false;

		if(mLaunchSynchronous && !mState.waitSeq(seq))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		// A pageable destination has no GPU-visible buffer to land in, so the staged copy has
		// to be applied before returning: cuMemcpyDtoHAsync to unregistered host memory
		// completes synchronously.
		if(!direct && !mState.isRegisteredHostRange(dstHost, ByteCount) && !mState.waitSeq(seq))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcHost) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		PxCUresult r = memcpyHtoDAsync(dstDevice, srcHost, ByteCount, nullptr);
		if(r != CUDA_SUCCESS) return r;
		if(!mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	bool readAlignedRangeFromDevice(VkBuffer devBuf, size_t alignedOff, size_t alignedBytes, std::vector<uint8_t>& outHost)
	{
		outHost.resize(alignedBytes);
		if(!mState.waitAll() || !mState.ensureRecording())
			return false;
		VkBuffer stBuf = VK_NULL_HANDLE;
		size_t stOff = 0;
		void* stMapped = nullptr;
		if(!mState.allocStaging(alignedBytes, stBuf, stOff, stMapped))
			return false;
		CommandBatch& rb = mState.batches[mState.activeBatch];
		mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
		VkBufferCopy pre = { alignedOff, stOff, alignedBytes };
		mState.vkCmdCopyBuffer(rb.cmd, devBuf, stBuf, 1, &pre);
		rb.empty = false;
		rb.endSeq = mState.nextSeq++;
		mState.dirtyTransferWrite = true;
		if(!mState.waitAll())
			return false;
		std::memcpy(outHost.data(), stMapped, alignedBytes);
		return mState.ensureRecording();
	}

	PxCUresult memcpyHtoDAsync(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcHost) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		VkBuffer dstBuf = VK_NULL_HANDLE;
		size_t dstOff = 0;
		VkAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec) || !dstRec ||
			ByteCount > dstRec->size || dstOff > dstRec->size - ByteCount)
		{
			// A transfer that runs past the end of its buffer is undefined and faults the device
			// on some adapters; report the out-of-range request instead of issuing it.
			if(mState.verbose)
			{
				std::fprintf(stderr, "[PXG_VK_DST] range out of bounds ptr=%llx off=%zu bytes=%zu size=%zu\n",
					static_cast<unsigned long long>(dstDevice), dstOff, ByteCount,
					dstRec ? dstRec->size : size_t(0));
				std::fflush(stderr);
			}
			return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(!mState.ensureRecording())
			return mLastResult = CUDA_ERROR_UNKNOWN;

		mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

		if((dstOff & 3u) == 0u && (ByteCount & 3u) == 0u)
		{
			CommandBatch& b = mState.batches[mState.activeBatch];
			VkBuffer stBuf = VK_NULL_HANDLE;
			size_t stOff = 0;
			void* stMapped = nullptr;
			if(!mState.allocStaging(ByteCount, stBuf, stOff, stMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			std::memcpy(stMapped, srcHost, ByteCount);
			VkBufferCopy region = { stOff, dstOff, ByteCount };
			mState.vkCmdCopyBuffer(b.cmd, stBuf, dstBuf, 1, &region);
		}
		else
		{
			// Preserve neighboring bytes in sub-4B-aligned writes via boundary RMW.
			const size_t dstAligned = dstOff & ~size_t(3);
			const size_t dstDelta = dstOff - dstAligned;
			const size_t copyBytes = alignUpPow2(ByteCount + dstDelta, 4);
			if(dstAligned + copyBytes > dstRec->size)
				return mLastResult = CUDA_ERROR_INVALID_VALUE;

			std::vector<uint8_t> rmwHost;
			if(!readAlignedRangeFromDevice(dstBuf, dstAligned, copyBytes, rmwHost))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			std::memcpy(rmwHost.data() + dstDelta, srcHost, ByteCount);

			VkBuffer writeStBuf = VK_NULL_HANDLE;
			size_t writeStOff = 0;
			void* writeStMapped = nullptr;
			if(!mState.allocStaging(copyBytes, writeStBuf, writeStOff, writeStMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			std::memcpy(writeStMapped, rmwHost.data(), copyBytes);

			CommandBatch& wb = mState.batches[mState.activeBatch];
			mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			VkBufferCopy region = { writeStOff, dstAligned, copyBytes };
			mState.vkCmdCopyBuffer(wb.cmd, writeStBuf, dstBuf, 1, &region);
		}

		CommandBatch& activeB = mState.batches[mState.activeBatch];
		const uint64_t seq = mState.nextSeq++;
		activeB.empty = false;
		activeB.endSeq = seq;
		if(hStream)
			reinterpret_cast<VkStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyTransferWrite = true;
		mState.indirectArgsStaged = false;

		if(mLaunchSynchronous && !mState.waitSeq(seq))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		if(dstDevice == srcDevice) return CUDA_SUCCESS;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkBuffer srcBuf = VK_NULL_HANDLE, dstBuf = VK_NULL_HANDLE;
		size_t srcOff = 0, dstOff = 0;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff) ||
		   !mState.resolveDevicePtr(dstDevice, dstBuf, dstOff))
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		if(!mState.ensureRecording())
			return mLastResult = CUDA_ERROR_UNKNOWN;

		mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT,
			VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);

		// Vulkan requires 4-byte-aligned copy offsets/sizes.
		if(((srcOff | dstOff | ByteCount) & 3u) == 0u)
		{
			CommandBatch& b = mState.batches[mState.activeBatch];
			VkBufferCopy region = { srcOff, dstOff, ByteCount };
			mState.vkCmdCopyBuffer(b.cmd, srcBuf, dstBuf, 1, &region);
		}
		else
		{
			const size_t srcAligned = srcOff & ~size_t(3);
			const size_t dstAligned = dstOff & ~size_t(3);
			const size_t srcDelta = srcOff - srcAligned;
			const size_t dstDelta = dstOff - dstAligned;
			const size_t srcCopyBytes = alignUpPow2(ByteCount + srcDelta, 4);
			const size_t dstCopyBytes = alignUpPow2(ByteCount + dstDelta, 4);

			std::vector<uint8_t> srcHost;
			std::vector<uint8_t> dstHost;
			if(!readAlignedRangeFromDevice(srcBuf, srcAligned, srcCopyBytes, srcHost) ||
			   !readAlignedRangeFromDevice(dstBuf, dstAligned, dstCopyBytes, dstHost))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			std::memcpy(dstHost.data() + dstDelta, srcHost.data() + srcDelta, ByteCount);

			VkBuffer writeStBuf = VK_NULL_HANDLE;
			size_t writeStOff = 0;
			void* writeStMapped = nullptr;
			if(!mState.allocStaging(dstCopyBytes, writeStBuf, writeStOff, writeStMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			std::memcpy(writeStMapped, dstHost.data(), dstCopyBytes);

			CommandBatch& wb = mState.batches[mState.activeBatch];
			mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			VkBufferCopy fromSt = { writeStOff, dstAligned, dstCopyBytes };
			mState.vkCmdCopyBuffer(wb.cmd, writeStBuf, dstBuf, 1, &fromSt);
		}

		CommandBatch& activeB = mState.batches[mState.activeBatch];
		const uint64_t seq = mState.nextSeq++;
		activeB.empty = false;
		activeB.endSeq = seq;
		if(hStream)
			reinterpret_cast<VkStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyTransferWrite = true;
		mState.indirectArgsStaged = false;

		if(mLaunchSynchronous && !mState.waitSeq(seq))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		PxCUresult r = memcpyDtoDAsync(dstDevice, srcDevice, ByteCount, nullptr);
		if(r != CUDA_SUCCESS) return r;
		if(!mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyPeerAsync(CUdeviceptr /*dstDevice*/, CUcontext /*dstContext*/,
		CUdeviceptr /*srcDevice*/, CUcontext /*srcContext*/, size_t /*ByteCount*/, CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		return CUDA_ERROR_INVALID_VALUE;
	}

	PxCUresult memsetBytesImpl(CUdeviceptr dstDevice, uint32_t pattern32, uint8_t fillByte,
		size_t byteCount, CUstream hStream, bool isUniform32OrRepeatedByte)
	{
		if(mIsInAbortMode || byteCount == 0) return mLastResult;
		if(!dstDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		VkBuffer dstBuf = VK_NULL_HANDLE;
		size_t dstOff = 0;
		VkAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec) || !dstRec ||
			byteCount > dstRec->size || dstOff > dstRec->size - byteCount)
		{
			// A transfer that runs past the end of its buffer is undefined and faults the device
			// on some adapters; report the out-of-range request instead of issuing it.
			if(mState.verbose)
			{
				std::fprintf(stderr, "[PXG_VK_DST] range out of bounds ptr=%llx off=%zu bytes=%zu size=%zu\n",
					static_cast<unsigned long long>(dstDevice), dstOff, byteCount,
					dstRec ? dstRec->size : size_t(0));
				std::fflush(stderr);
			}
			return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(!mState.ensureRecording())
			return mLastResult = CUDA_ERROR_UNKNOWN;

		mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);

		if(isUniform32OrRepeatedByte && (dstOff & 3u) == 0 && (byteCount & 3u) == 0)
		{
			CommandBatch& b = mState.batches[mState.activeBatch];
			mState.vkCmdFillBuffer(b.cmd, dstBuf, dstOff, byteCount, pattern32);
		}
		else
		{
			// vkCmdCopyBuffer needs 4-byte-aligned offsets/sizes; read-modify-write
			// so neighboring bytes around unaligned ranges are preserved.
			const size_t dstAligned = dstOff & ~size_t(3);
			const size_t dstDelta = dstOff - dstAligned;
			const size_t copyBytes = alignUpPow2(byteCount + dstDelta, 4);
			if(dstAligned + copyBytes > dstRec->size)
				return mLastResult = CUDA_ERROR_INVALID_VALUE;

			std::vector<uint8_t> rmwHost;
			if(!readAlignedRangeFromDevice(dstBuf, dstAligned, copyBytes, rmwHost))
				return mLastResult = CUDA_ERROR_UNKNOWN;

			VkBuffer writeStBuf = VK_NULL_HANDLE;
			size_t writeStOff = 0;
			void* writeStMapped = nullptr;
			if(!mState.allocStaging(copyBytes, writeStBuf, writeStOff, writeStMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			uint8_t* stBase = static_cast<uint8_t*>(writeStMapped);
			std::memcpy(stBase, rmwHost.data(), copyBytes);
			if(isUniform32OrRepeatedByte && pattern32 != (uint32_t(fillByte) * 0x01010101u))
			{
				uint16_t* dst16 = reinterpret_cast<uint16_t*>(stBase + dstDelta);
				const uint16_t pat16 = uint16_t(pattern32 & 0xFFFFu);
				for(size_t i = 0; i < byteCount / 2u; ++i)
					dst16[i] = pat16;
			}
			else
			{
				std::memset(stBase + dstDelta, fillByte, byteCount);
			}
			CommandBatch& wb = mState.batches[mState.activeBatch];
			mState.emitBarrierIfNeeded(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
			VkBufferCopy region = { writeStOff, dstAligned, copyBytes };
			mState.vkCmdCopyBuffer(wb.cmd, writeStBuf, dstBuf, 1, &region);
		}

		CommandBatch& activeB = mState.batches[mState.activeBatch];
		const uint64_t seq = mState.nextSeq++;
		activeB.empty = false;
		activeB.endSeq = seq;
		if(hStream)
			reinterpret_cast<VkStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyTransferWrite = true;
		return CUDA_SUCCESS;
	}

	PxCUresult memsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		PxCUresult r = memsetBytesImpl(dstDevice, ui, uint8_t(ui & 0xFFu), N * 4u, hStream, true);
		if(r == CUDA_SUCCESS && mLaunchSynchronous && !mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return r;
	}

	PxCUresult memsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		const uint32_t pat = uint32_t(uc) * 0x01010101u;
		PxCUresult r = memsetBytesImpl(dstDevice, pat, uc, N, hStream, true);
		if(r == CUDA_SUCCESS && mLaunchSynchronous && !mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return r;
	}

	PxCUresult memsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		PxCUresult r = memsetBytesImpl(dstDevice, ui, uint8_t(ui & 0xFFu), N * 4u, nullptr, true);
		if(r == CUDA_SUCCESS && !mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return r;
	}

	PxCUresult memsetD16(CUdeviceptr dstDevice, unsigned short uh, size_t N) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		const uint32_t pat = uint32_t(uh) | (uint32_t(uh) << 16);
		PxCUresult r = memsetBytesImpl(dstDevice, pat, 0, N * 2u, nullptr, true);
		if(r == CUDA_SUCCESS && !mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return r;
	}

	PxCUresult memsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) PX_OVERRIDE PX_FINAL
	{
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		const uint32_t pat = uint32_t(uc) * 0x01010101u;
		PxCUresult r = memsetBytesImpl(dstDevice, pat, uc, N, nullptr, true);
		if(r == CUDA_SUCCESS && !mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return r;
	}

	PxCUresult getLastError() PX_OVERRIDE PX_FINAL { return mIsInAbortMode ? CUDA_ERROR_OUT_OF_MEMORY : mLastResult; }
	void setAbortMode(bool abort) PX_OVERRIDE PX_FINAL
	{
		mIsInAbortMode = abort;
		if(!abort && mLastResult == CUDA_ERROR_OUT_OF_MEMORY)
			mLastResult = CUDA_SUCCESS;
	}
	bool isInAbortMode() PX_OVERRIDE PX_FINAL { return mIsInAbortMode; }
};

class VulkanCudaCtxMgr : public PxCudaContextManager, public PxUserAllocated
{
public:
	VulkanBackendState mState;
	VulkanCudaCtx* mCtx;
	bool mIsValid;
	bool mUsingConcurrentStreams;
	volatile PxI32 mRefCount;
	char mDeviceName[128];

	VulkanCudaCtxMgr(const PxCudaContextManagerDesc& desc, PxErrorCallback& errorCallback, bool launchSynchronous)
		: mCtx(nullptr)
		, mIsValid(false)
		, mUsingConcurrentStreams(true)
		, mRefCount(1)
	{
		std::memset(mDeviceName, 0, sizeof(mDeviceName));
		int ordinal = desc.deviceOrdinal;
		if(ordinal < 0)
		{
			const char* envOrd = std::getenv("PHYSX_GPU_DEVICE");
			ordinal = envOrd && envOrd[0] ? std::atoi(envOrd) : 0;
		}
		if(!mState.initVulkan(ordinal, errorCallback))
		{
			mState.shutdown();
			return;
		}
		std::strncpy(mDeviceName, mState.deviceName.c_str(), sizeof(mDeviceName) - 1);
		mCtx = PX_NEW(VulkanCudaCtx)(mState, desc.deviceAllocator, desc.pinnedHostAllocator, launchSynchronous);
		mIsValid = true;
	}

	~VulkanCudaCtxMgr()
	{
		PX_ASSERT(mRefCount == 0);
		if(mCtx)
		{
			mCtx->release();
			mCtx = nullptr;
		}
		mState.shutdown();
	}

	void acquireContext() PX_OVERRIDE {}
	bool tryAcquireContext() PX_OVERRIDE { return mIsValid; }
	void releaseContext() PX_OVERRIDE {}
	CUcontext getContext() PX_OVERRIDE { return nullptr; }
	PxCudaContext* getCudaContext() PX_OVERRIDE { return mCtx; }
	bool contextIsValid() const PX_OVERRIDE { return mIsValid; }

	bool supportsArchSM10() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM11() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM12() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM13() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM20() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM30() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM35() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM50() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM52() const PX_OVERRIDE { return mIsValid; }
	bool supportsArchSM60() const PX_OVERRIDE { return mIsValid; }
	bool isIntegrated() const PX_OVERRIDE { return mIsValid && mState.isIntegrated; }
	bool canMapHostMemory() const PX_OVERRIDE { return mIsValid; }
	int getDriverVersion() const PX_OVERRIDE { return 12000; }
	size_t getDeviceTotalMemBytes() const PX_OVERRIDE { return mState.totalDeviceMem; }
	int getMultiprocessorCount() const PX_OVERRIDE { return 64; }
	unsigned int getClockRate() const PX_OVERRIDE { return 1000000u; }
	int getSharedMemPerBlock() const PX_OVERRIDE { return static_cast<int>(mState.maxSharedMem); }
	int getSharedMemPerMultiprocessor() const PX_OVERRIDE { return static_cast<int>(mState.maxSharedMem); }
	unsigned int getMaxThreadsPerBlock() const PX_OVERRIDE { return mState.maxWorkgroupInvoc; }
	const char* getDeviceName() const PX_OVERRIDE { return mIsValid ? mDeviceName : "Invalid"; }
	CUdevice getDevice() const PX_OVERRIDE { return mIsValid ? 0 : -1; }
	void setUsingConcurrentStreams(bool v) PX_OVERRIDE { mUsingConcurrentStreams = v; }
	bool getUsingConcurrentStreams() const PX_OVERRIDE { return mUsingConcurrentStreams; }

	void getDeviceMemoryInfo(size_t& free, size_t& total) const PX_OVERRIDE
	{
		total = mState.totalDeviceMem;
		free = (total > mState.allocatedDeviceBytes) ? (total - mState.allocatedDeviceBytes) : 0;
	}

	CUmodule* getCuModules() PX_OVERRIDE { return nullptr; }

	CUdeviceptr getMappedDevicePtr(void* pinnedHostBuffer) PX_OVERRIDE
	{
		CUdeviceptr dptr = 0;
		if(mCtx) mCtx->memHostGetDevicePointer(&dptr, pinnedHostBuffer, 0);
		return dptr;
	}

	void release() PX_OVERRIDE
	{
		if(PxAtomicDecrement(&mRefCount) == 0)
			PX_DELETE_THIS;
	}

protected:
	void* allocDeviceBufferInternal(PxU64 numBytes, const char* /*filename*/, PxI32 /*line*/) PX_OVERRIDE
	{
		if(!mCtx) return nullptr;
		CUdeviceptr ptr = 0;
		if(mCtx->memAlloc(&ptr, PxMax<PxU64>(1u, numBytes)) != CUDA_SUCCESS)
			return nullptr;
		return reinterpret_cast<void*>(ptr);
	}
	void* allocPinnedHostBufferInternal(PxU64 numBytes, const char* /*filename*/, PxI32 /*line*/) PX_OVERRIDE
	{
		if(!mCtx) return nullptr;
		void* p = nullptr;
		mCtx->memHostAlloc(&p, PxMax<PxU64>(1u, numBytes), CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE);
		return p;
	}
	void freeDeviceBufferInternal(void* deviceBuffer) PX_OVERRIDE
	{
		if(mCtx && deviceBuffer) mCtx->memFree(reinterpret_cast<CUdeviceptr>(deviceBuffer));
	}
	void freePinnedHostBufferInternal(void* pinnedHostBuffer) PX_OVERRIDE
	{
		if(mCtx && pinnedHostBuffer) mCtx->memFreeHost(pinnedHostBuffer);
	}
	void clearDeviceBufferAsyncInternal(void* deviceBuffer, PxU32 numBytes, CUstream stream, PxI32 value) PX_OVERRIDE
	{
		if(!mCtx || !deviceBuffer) return;
		if((numBytes & 3u) == 0)
			mCtx->memsetD32Async(reinterpret_cast<CUdeviceptr>(deviceBuffer), static_cast<unsigned int>(value), numBytes / 4u, stream);
		else
			mCtx->memsetD8Async(reinterpret_cast<CUdeviceptr>(deviceBuffer), static_cast<unsigned char>(value & 0xFF), numBytes, stream);
	}
	void copyDToHAsyncInternal(void* hostBuffer, const void* deviceBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoHAsync(hostBuffer, reinterpret_cast<CUdeviceptr>(deviceBuffer), numBytes, stream);
	}
	void copyHToDAsyncInternal(void* deviceBuffer, const void* hostBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyHtoDAsync(reinterpret_cast<CUdeviceptr>(deviceBuffer), hostBuffer, numBytes, stream);
	}
	void copyDToDAsyncInternal(void* dstDeviceBuffer, const void* srcDeviceBuffer, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer), reinterpret_cast<CUdeviceptr>(srcDeviceBuffer), numBytes, stream);
	}
	void copyDToHInternal(void* hostBuffer, const void* deviceBuffer, PxU32 numBytes) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyDtoH(hostBuffer, reinterpret_cast<CUdeviceptr>(deviceBuffer), numBytes);
	}
	void copyHToDInternal(void* deviceBuffer, const void* hostBuffer, PxU32 numBytes) PX_OVERRIDE
	{
		if(mCtx) mCtx->memcpyHtoD(reinterpret_cast<CUdeviceptr>(deviceBuffer), hostBuffer, numBytes);
	}
	void memsetD8AsyncInternal(void* dstDeviceBuffer, const PxU8& value, PxU32 numBytes, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memsetD8Async(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer), value, numBytes, stream);
	}
	void memsetD32AsyncInternal(void* dstDeviceBuffer, const PxU32& value, PxU32 numIntegers, CUstream stream) PX_OVERRIDE
	{
		if(mCtx) mCtx->memsetD32Async(reinterpret_cast<CUdeviceptr>(dstDeviceBuffer), value, numIntegers, stream);
	}
};

bool isVulkanBackendAvailable()
{
	VkLibHandle h = openVkLoader();
	if(!h) return false;
	closeVkLoader(h);
	return true;
}

PxCudaContextManager* createVulkanCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous)
{
	return PX_NEW(VulkanCudaCtxMgr)(desc, errorCallback, launchSynchronous);
}

void addVulkanBackendRef(PxCudaContextManager* mgr)
{
	if(mgr)
		PxAtomicIncrement(&static_cast<VulkanCudaCtxMgr*>(mgr)->mRefCount);
}

} // namespace physx

#else

namespace physx
{
bool isVulkanBackendAvailable() { return false; }
PxCudaContextManager* createVulkanCudaContextManager(const PxCudaContextManagerDesc&, PxErrorCallback&, bool)
{
	return nullptr;
}
void addVulkanBackendRef(PxCudaContextManager*) {}
} // namespace physx

#endif // PX_PHYSX_SLANG_VULKAN

#endif // PX_SUPPORT_GPU_PHYSX
