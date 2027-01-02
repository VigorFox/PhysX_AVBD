// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Apple Metal 3 PxCudaContext / PxCudaContextManager implementation for running
// PhysXGpu Slang compute kernels on macOS with Unified Memory Architecture (UMA)
// zero-copy host/device sharing.
//
// Key UMA & Metal 3 design points:
// - All device (memAlloc) and pinned host (memHostAlloc) allocations are backed
//   by 256-byte-aligned MTLStorageModeShared slab buffers so CPU and GPU share
//   the exact same physical memory pages with zero PCIe/DMA staging.
// - Kernels dereference native 64-bit MTLBuffer.gpuAddress pointers directly
//   (no mega-arena, no 32-bit pointer wrapping, no WGSL struct widening).
// - Residency is maintained in O(slabs) via useResources:count:usage: once per
//   MTLComputeCommandEncoder; raw-pointer hazards are fenced via
//   memoryBarrierWithScope:MTLBarrierScopeBuffers inside a single serial encoder.
// - Synchronous and idle-GPU transfers execute directly on unified memory with
//   zero staging buffers and zero command buffer submissions; busy-GPU transfers
//   use direct GPU-timeline blits for pinned UMA ranges and an in-encoder
//   compute fill kernel for memsetD32Async to avoid breaking compute passes.

#include "MetalCudaContext.h"

#if PX_SUPPORT_GPU_PHYSX && defined(PX_PHYSX_METAL) && PX_OSX

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContextManager.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgSlangMetalPak.h"
#include "foundation/PxAssert.h"
#include "foundation/PxAtomic.h"
#include "foundation/PxErrorCallback.h"
#include "foundation/PxFoundation.h"
#include "foundation/PxMath.h"
#include "foundation/PxUserAllocated.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace physx
{

namespace
{

template <typename T>
inline size_t alignUpPow2(T v, size_t align)
{
	return (static_cast<size_t>(v) + (align - 1u)) & ~(align - 1u);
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

static const char* kMetalUtilKernelSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct PxgMetalFillParams
{
    device uint* dst;
    uint pattern;
    uint count;
    uint _pad;
};
[[kernel]] void pxg_metal_fill_u32(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalFillParams& p [[buffer(0)]])
{
    if (tid < p.count)
        p.dst[tid] = p.pattern;
}

struct PxgMetalFill8Params
{
    device uchar* dst;
    uint pattern;
    uint count;
    uint _pad;
};
[[kernel]] void pxg_metal_fill_u8(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalFill8Params& p [[buffer(0)]])
{
    if (tid < p.count)
        p.dst[tid] = static_cast<uchar>(p.pattern & 0xFFu);
}

struct PxgMetalCopyParams
{
    device uint* dst;
    device const uint* src;
    uint count;
    uint _pad;
};
[[kernel]] void pxg_metal_copy_u32(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalCopyParams& p [[buffer(0)]])
{
    if (tid < p.count)
        p.dst[tid] = p.src[tid];
}

struct PxgMetalCopy4Params
{
    device uint4* dst;
    device const uint4* src;
    uint count;
    uint _pad;
};
[[kernel]] void pxg_metal_copy_u32x4(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalCopy4Params& p [[buffer(0)]])
{
    if (tid < p.count)
        p.dst[tid] = p.src[tid];
}

struct PxgMetalCopyBytesParams
{
    device uchar* dst;
    device const uchar* src;
    uint count;
    uint _pad;
};
[[kernel]] void pxg_metal_copy_bytes(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalCopyBytesParams& p [[buffer(0)]])
{
    if (tid < p.count)
        p.dst[tid] = p.src[tid];
}

struct PxgMetalInlineCopyParams
{
    device uchar* dst;
    uint count;
    uint aligned4;
};
[[kernel]] void pxg_metal_copy_inline(
    uint tid [[thread_position_in_grid]],
    constant PxgMetalInlineCopyParams& p [[buffer(0)]],
    constant uchar* payload [[buffer(1)]])
{
    if (p.aligned4 != 0u)
    {
        const uint n4 = p.count >> 2u;
        if (tid < n4)
            (reinterpret_cast<device uint*>(p.dst))[tid] = (reinterpret_cast<constant uint*>(payload))[tid];
    }
    else if (tid < p.count)
    {
        p.dst[tid] = payload[tid];
    }
}

struct PxgMetalScatterHeader
{
    uint numOps;
    uint _pad;
};
struct PxgMetalScatterCopyDesc
{
    ulong dstAddr;
    uint srcOff;
    uint byteCount;
};
[[kernel]] void pxg_metal_scatter_copy(
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    constant PxgMetalScatterHeader& hdr [[buffer(0)]],
    constant PxgMetalScatterCopyDesc* descs [[buffer(1)]],
    constant uchar* payload [[buffer(2)]])
{
    if (gid >= hdr.numOps)
        return;
    const PxgMetalScatterCopyDesc d = descs[gid];
    if (((d.dstAddr | d.srcOff | d.byteCount) & 3u) == 0u)
    {
        const uint n4 = d.byteCount >> 2u;
        device uint* dst4 = reinterpret_cast<device uint*>(d.dstAddr);
        constant uint* src4 = reinterpret_cast<constant uint*>(payload + d.srcOff);
        for (uint i = tid; i < n4; i += 64u)
            dst4[i] = src4[i];
    }
    else
    {
        device uchar* dst = reinterpret_cast<device uchar*>(d.dstAddr);
        constant uchar* src = payload + d.srcOff;
        for (uint i = tid; i < d.byteCount; i += 64u)
            dst[i] = src[i];
    }
}

struct PxgMetalScatterDevCopyDesc
{
    ulong dstAddr;
    ulong srcAddr;
    uint byteCount;
    uint _pad;
};
[[kernel]] void pxg_metal_scatter_devcopy(
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    constant PxgMetalScatterHeader& hdr [[buffer(0)]],
    constant PxgMetalScatterDevCopyDesc* descs [[buffer(1)]])
{
    if (gid >= hdr.numOps)
        return;
    const PxgMetalScatterDevCopyDesc d = descs[gid];
    if (((d.dstAddr | d.srcAddr | d.byteCount) & 15u) == 0u && d.byteCount >= 64u)
    {
        const uint n16 = d.byteCount >> 4u;
        device uint4* dst16 = reinterpret_cast<device uint4*>(d.dstAddr);
        device const uint4* src16 = reinterpret_cast<device const uint4*>(d.srcAddr);
        for (uint i = tid; i < n16; i += 64u)
            dst16[i] = src16[i];
    }
    else if (((d.dstAddr | d.srcAddr | d.byteCount) & 3u) == 0u)
    {
        const uint n4 = d.byteCount >> 2u;
        device uint* dst4 = reinterpret_cast<device uint*>(d.dstAddr);
        device const uint* src4 = reinterpret_cast<device const uint*>(d.srcAddr);
        for (uint i = tid; i < n4; i += 64u)
            dst4[i] = src4[i];
    }
    else
    {
        device uchar* dst = reinterpret_cast<device uchar*>(d.dstAddr);
        device const uchar* src = reinterpret_cast<device const uchar*>(d.srcAddr);
        for (uint i = tid; i < d.byteCount; i += 64u)
            dst[i] = src[i];
    }
}

struct PxgMetalScatterFillDesc
{
    ulong dstAddr;
    uint pattern;
    uint countU32;
};
[[kernel]] void pxg_metal_scatter_fill(
    uint gid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    constant PxgMetalScatterHeader& hdr [[buffer(0)]],
    constant PxgMetalScatterFillDesc* descs [[buffer(1)]])
{
    if (gid >= hdr.numOps)
        return;
    const PxgMetalScatterFillDesc d = descs[gid];
    device uint* dst = reinterpret_cast<device uint*>(d.dstAddr);
    for (uint i = tid; i < d.countU32; i += 64u)
        dst[i] = d.pattern;
}
)MSL";

struct PxgMetalScatterHeaderHost
{
	uint32_t numOps;
	uint32_t pad;
};

struct PxgMetalScatterCopyDescHost
{
	uint64_t dstAddr;
	uint32_t srcOff;
	uint32_t byteCount;
};

struct PxgMetalScatterDevCopyDescHost
{
	uint64_t dstAddr;
	uint64_t srcAddr;
	uint32_t byteCount;
	uint32_t pad;
};

struct PxgMetalScatterFillDescHost
{
	uint64_t dstAddr;
	uint32_t pattern;
	uint32_t countU32;
};

struct PxgMetalFillParamsHost
{
	uint64_t dst;
	uint32_t pattern;
	uint32_t count;
	uint32_t pad;
};

struct PxgMetalCopyParamsHost
{
	uint64_t dst;
	uint64_t src;
	uint32_t count;
	uint32_t pad;
};

struct PxgMetalInlineCopyParamsHost
{
	uint64_t dst;
	uint32_t count;
	uint32_t aligned4;
};

struct TransferWriteRange
{
	uint64_t begin;
	uint64_t end;
};

static uint64_t fnv1a64(const void* data, size_t len, uint64_t seed = 14695981039346656037ull)
{
	const uint8_t* p = static_cast<const uint8_t*>(data);
	uint64_t h = seed;
	for(size_t i = 0; i < len; ++i)
	{
		h ^= uint64_t(p[i]);
		h *= 1099511628211ull;
	}
	return h;
}

static uint32_t detectAppleGpuCoreCount(const std::string& devName, bool hasUnifiedMemory)
{
	const char* envCores = std::getenv("PHYSX_METAL_GPU_CORES");
	if(envCores && envCores[0])
	{
		const int v = std::atoi(envCores);
		if(v > 0 && v <= 256)
			return static_cast<uint32_t>(v);
	}

	// Dynamically query IOKit's IOAccelerator "gpu-core-count" property on macOS
	// (no extra framework link dependency required).
	void* iokit = dlopen("/System/Library/Frameworks/IOKit.framework/IOKit", RTLD_LAZY);
	if(iokit)
	{
		using FnMatching = CFMutableDictionaryRef (*)(const char*);
		using FnGetServices = int (*)(uint32_t, CFDictionaryRef, uint32_t*);
		using FnIterNext = uint32_t (*)(uint32_t);
		using FnCreateProp = CFTypeRef (*)(uint32_t, CFStringRef, CFAllocatorRef, uint32_t);
		using FnReleaseObj = int (*)(uint32_t);

		FnMatching fnMatching = reinterpret_cast<FnMatching>(dlsym(iokit, "IOServiceMatching"));
		FnGetServices fnGetServices = reinterpret_cast<FnGetServices>(dlsym(iokit, "IOServiceGetMatchingServices"));
		FnIterNext fnIterNext = reinterpret_cast<FnIterNext>(dlsym(iokit, "IOIteratorNext"));
		FnCreateProp fnCreateProp = reinterpret_cast<FnCreateProp>(dlsym(iokit, "IORegistryEntryCreateCFProperty"));
		FnReleaseObj fnReleaseObj = reinterpret_cast<FnReleaseObj>(dlsym(iokit, "IOObjectRelease"));

		uint32_t detected = 0;
		if(fnMatching && fnGetServices && fnIterNext && fnCreateProp && fnReleaseObj)
		{
			CFMutableDictionaryRef dict = fnMatching("IOAccelerator");
			uint32_t iter = 0;
			if(dict && fnGetServices(0u, dict, &iter) == 0 && iter != 0)
			{
				uint32_t svc = 0;
				while((svc = fnIterNext(iter)) != 0)
				{
					CFTypeRef prop = fnCreateProp(svc, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0u);
					if(prop)
					{
						if(CFGetTypeID(prop) == CFNumberGetTypeID())
						{
							int32_t n = 0;
							if(CFNumberGetValue(static_cast<CFNumberRef>(prop), kCFNumberSInt32Type, &n) && n > 0 && n <= 256)
								detected = PxMax<uint32_t>(detected, static_cast<uint32_t>(n));
						}
						CFRelease(prop);
					}
					fnReleaseObj(svc);
				}
				fnReleaseObj(iter);
			}
		}
		dlclose(iokit);
		if(detected > 0)
			return detected;
	}

	// Heuristic fallback by Apple GPU tier name when IOKit property is unavailable.
	if(containsInsensitive(devName.c_str(), "Ultra")) return 64u;
	if(containsInsensitive(devName.c_str(), "Max")) return 32u;
	if(containsInsensitive(devName.c_str(), "Pro")) return 16u;
	if(hasUnifiedMemory) return 10u;
	return 16u;
}

struct FreeBlock
{
	size_t offset = 0;
	size_t size = 0;
};

struct MetalSlab
{
	id<MTLBuffer> buffer = nil;
	uint64_t gpuBase = 0;
	uint8_t* cpuBase = nullptr;
	size_t capacity = 0;
	size_t liveBytes = 0;
	bool dedicated = false;
	std::vector<FreeBlock> freeList;
};

struct MetalAllocRecord
{
	uint64_t gpuAddr = 0;
	uint8_t* cpuPtr = nullptr;
	size_t size = 0;        // 256B-aligned usable allocation size
	id<MTLBuffer> buffer = nil;
	size_t bufferOffset = 0;
	MetalSlab* slab = nullptr;
	bool isPinned = false;
};

struct DeferredSlabFree
{
	MetalSlab* slab = nullptr;
	size_t offset = 0;
	size_t size = 0;
	uint64_t retireSeq = 0;
};

struct MetalKernelFunc
{
	PxgMetalEntryDesc meta = {};
	std::vector<PxgMetalParamDesc> params;
	id<MTLComputePipelineState> pipeline = nil;
	uint32_t maxPipeThreads = 0;
	const char* name = nullptr;
	uint32_t tuIndex = 0;
	bool usesSimdgroup = false;
	struct MetalSlangModule* owner = nullptr;
};

struct MetalSlangModule
{
	std::vector<uint8_t> pakStorage; // Full owned copy of PMTL binary so lazy MSL/metallib compile works
	std::vector<PxgMetalTuDesc> tus;
	std::vector<id<MTLLibrary>> libraries;
	std::unordered_map<std::string, MetalKernelFunc*> functions;
	std::vector<MetalKernelFunc*> funcList;
	const char* strings = nullptr;
	const uint8_t* blobBase = nullptr;
};

struct UploadChunk
{
	id<MTLBuffer> buffer = nil;
	uint64_t gpuBase = 0;
	uint8_t* mapped = nullptr;
	size_t capacity = 0;
	size_t used = 0;
};

struct MetalStreamObj
{
	uint64_t lastSeq = 0;
	int priority = 0;
};

struct MetalEventObj
{
	uint64_t seq = 0;
	unsigned int flags = 0;
};

struct MetalCommandBatch
{
	id<MTLCommandBuffer> cmdBuf = nil;
	id<MTLComputeCommandEncoder> computeEnc = nil;
	id<MTLBlitCommandEncoder> blitEnc = nil;
	id<MTLComputePipelineState> boundPipeline = nil;
	bool submitted = false;
	bool empty = true;
	uint32_t dispatchesInBatch = 0;
	uint64_t endSeq = 0;
	std::vector<UploadChunk> uploadChunks;
	std::vector<const char*> profNames;
};

struct MetalBackendState
{
	static constexpr uint32_t kNumBatches = 3;
	static constexpr size_t kDefaultSlabBytes = size_t(64u) * 1024u * 1024u;
	static constexpr size_t kAllocAlign = 256u;
	static constexpr size_t kInlineCopyMaxBytes = 3840u;

	std::recursive_mutex mutex;

	id<MTLDevice> device = nil;
	id<MTLCommandQueue> queue = nil;
	id<MTLLibrary> utilLib = nil;
	id<MTLComputePipelineState> fillPipe = nil;
	id<MTLComputePipelineState> fill8Pipe = nil;
	id<MTLComputePipelineState> copy32Pipe = nil;
	id<MTLComputePipelineState> copy128Pipe = nil;
	id<MTLComputePipelineState> copyBytesPipe = nil;
	id<MTLComputePipelineState> copyInlinePipe = nil;
	id<MTLComputePipelineState> scatterCopyPipe = nil;
	id<MTLComputePipelineState> scatterDevCopyPipe = nil;
	id<MTLComputePipelineState> scatterFillPipe = nil;

	// Coalesced UMA transfer queues: consecutive disjoint small inline uploads,
	// pinned device copies, and 32-bit fills collapse into 1 parallel Metal dispatch!
	static constexpr uint32_t kMaxScatterOps = 64u;
	static constexpr size_t kMaxScatterPayloadBytes = 3840u;
	static constexpr size_t kMaxScatterDevCopyBytes = 16384u;
	static constexpr size_t kMaxScatterFillBytes = 16384u;
	std::vector<PxgMetalScatterCopyDescHost> pendingScatterCopies;
	std::vector<uint8_t> pendingScatterPayload;
	std::vector<PxgMetalScatterDevCopyDescHost> pendingScatterDevCopies;
	std::vector<PxgMetalScatterFillDescHost> pendingScatterFills;
	std::vector<TransferWriteRange> pendingScatterWrites;
	std::vector<TransferWriteRange> pendingScatterReads;
	uint64_t pendingScatterMaxSeq = 0;

	// Persistent on-disk compiled pipeline binary archive (macOS 11+).
	id binaryArchive = nil;
	std::string binaryArchivePath;
	bool binaryArchiveEnabled = true;
	bool binaryArchiveLoaded = false;
	bool binaryArchiveDirty = false;

	std::string deviceName;
	bool hasUnifiedMemory = false;
	uint32_t gpuCoreCount = 16;
	size_t totalDeviceMem = 0;
	size_t maxSharedMem = 32768;
	uint32_t maxWorkgroupInvoc = 1024;
	size_t allocatedDeviceBytes = 0;
	size_t allocatedPinnedBytes = 0;

	bool verbose = false;
	bool syncEach = false;
	bool profile = false;
	bool kernelProfile = false;
	bool deferMidFrameSync = false;
	bool deviceLost = false;
	bool dirtyComputeWrite = false;
	bool dirtyTransferWrite = false;

	struct KernelProfEntry
	{
		uint64_t calls = 0;
		uint64_t totalWorkgroups = 0;
		double totalGpuMs = 0.0;
		double maxGpuMs = 0.0;
	};
	std::unordered_map<std::string, KernelProfEntry> kernelProf;
	const char* pendingProfKernel = nullptr;
	uint64_t pendingProfWorkgroups = 0;

	uint64_t nextSeq = 1;
	uint64_t completedSeq = 0;
	uint64_t completedReadbackGen = 0;
	uint32_t activeBatch = 0;
	MetalCommandBatch batches[kNumBatches];
	std::vector<TransferWriteRange> pendingTransferWrites;
	std::vector<TransferWriteRange> pendingTransferReads;

	// UMA slab pool + O(1) encoder residency table
	std::vector<MetalSlab*> slabs;
	std::vector<id<MTLResource>> residentSlabs;
	std::map<uint64_t, MetalAllocRecord> allocsByGpuAddr;
	std::map<uintptr_t, uint64_t> allocsByHostPtr;
	std::vector<DeferredSlabFree> deferredFrees;

	std::vector<MetalSlangModule*> modules;
	std::vector<MetalStreamObj*> streams;
	std::vector<MetalEventObj*> events;
	std::vector<const void*> warnedWorkgroupFuncs;

	// Recent dispatch ring buffer for instant fault diagnostics
	static constexpr uint32_t kRecentDispatchCap = 16;
	struct RecentDispatch
	{
		const char* name = nullptr;
		uint64_t seq = 0;
		uint32_t grid[3] = {};
		uint32_t block[3] = {};
		uint32_t paramBytes = 0;
		uint8_t params[256] = {};
	};
	RecentDispatch recentDispatches[kRecentDispatchCap] = {};
	uint32_t recentDispatchHead = 0;

	// UMA zero-copy telemetry (printed on PHYSX_METAL_PROFILE=1 or VERBOSE=1)
	uint64_t statUmaZeroCopyHtoDBytes = 0;
	uint64_t statUmaZeroCopyDtoHBytes = 0;
	uint64_t statUmaZeroCopyDtoDBytes = 0;
	uint64_t statUmaZeroCopyMemsetBytes = 0;
	uint64_t statDirectBlitBytes = 0;
	uint64_t statStagedUploadBytes = 0;
	uint64_t statUmaAliasNoOps = 0;
	uint64_t statDispatches = 0;
	uint64_t statBarriers = 0;
	uint64_t statBarriersElided = 0;
	uint64_t statSubmits = 0;
	uint64_t statComputeEncoders = 0;
	uint64_t statBlitEncoders = 0;
	uint64_t statInlineCopies = 0;
	uint64_t statInEncCopies = 0;
	uint64_t statInEncFills = 0;
	uint64_t statScatterOps = 0;
	uint64_t statScatterDispatches = 0;
	uint64_t statPsoCompiled = 0;
	uint64_t statPsoArchiveHits = 0;
	uint64_t statSubmitStreamSync = 0;
	uint64_t statSubmitEventSync = 0;
	uint64_t statSubmitStreamFlush = 0;
	uint64_t statSubmitQuery = 0;
	uint64_t statSubmitMemcpy = 0;
	uint64_t statSubmitOther = 0;
	double statGpuMs = 0.0;
	double statWaitMs = 0.0;
	double statEncodeMs = 0.0;

	bool hasPendingScatterOps() const
	{
		return !pendingScatterCopies.empty() || !pendingScatterDevCopies.empty() || !pendingScatterFills.empty();
	}

	bool rangeOverlapsPendingScatter(uint64_t begin, uint64_t end) const
	{
		if(begin >= end)
			return false;
		for(const TransferWriteRange& r : pendingScatterWrites)
		{
			if(begin < r.end && r.begin < end)
				return true;
		}
		return false;
	}

	bool rangeOverlapsPendingScatterReads(uint64_t begin, uint64_t end) const
	{
		if(begin >= end)
			return false;
		for(const TransferWriteRange& r : pendingScatterReads)
		{
			if(begin < r.end && r.begin < end)
				return true;
		}
		return false;
	}

	bool isGpuIdle()
	{
		if(hasPendingScatterOps())
			return false;
		pollCompletedBatches();
		for(uint32_t i = 0; i < kNumBatches; ++i)
		{
			if(batches[i].submitted || !batches[i].empty || batches[i].cmdBuf != nil)
				return false;
		}
		return true;
	}

	void rebuildResidentList()
	{
		residentSlabs.clear();
		residentSlabs.reserve(slabs.size());
		for(MetalSlab* s : slabs)
		{
			if(s && s->buffer != nil)
				residentSlabs.push_back(s->buffer);
		}
	}

	MetalSlab* createSlab(size_t bytes, bool dedicated)
	{
		@autoreleasepool
		{
			const size_t allocSize = alignUpPow2(PxMax<size_t>(bytes, kAllocAlign), 4096u);
			id<MTLBuffer> buf = [device newBufferWithLength:allocSize options:MTLResourceStorageModeShared];
			if(buf == nil)
				return nullptr;
			const uint64_t gpuBase = [buf gpuAddress];
			uint8_t* cpuBase = static_cast<uint8_t*>([buf contents]);
			if(gpuBase == 0 || !cpuBase || (gpuBase & (kAllocAlign - 1u)) != 0u ||
			   (reinterpret_cast<uintptr_t>(cpuBase) & (kAllocAlign - 1u)) != 0u)
			{
				[buf release];
				return nullptr;
			}
			MetalSlab* s = new MetalSlab();
			s->buffer = buf; // owned (+1)
			s->gpuBase = gpuBase;
			s->cpuBase = cpuBase;
			s->capacity = allocSize;
			s->liveBytes = 0;
			s->dedicated = dedicated;
			if(!dedicated)
				s->freeList.push_back({ 0u, allocSize });
			slabs.push_back(s);
			residentSlabs.push_back(s->buffer);

			// If a compute encoder is already open in the active batch, register immediately.
			MetalCommandBatch& b = batches[activeBatch];
			if(b.computeEnc != nil)
				[b.computeEnc useResource:s->buffer usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
			return s;
		}
	}

	void releaseSlabFreeBlock(MetalSlab* slab, size_t offset, size_t size)
	{
		if(!slab || slab->dedicated || size == 0)
			return;
		if(slab->liveBytes >= size)
			slab->liveBytes -= size;
		else
			slab->liveBytes = 0;

		auto& fl = slab->freeList;
		auto it = std::lower_bound(fl.begin(), fl.end(), offset,
			[](const FreeBlock& fb, size_t off) { return fb.offset < off; });
		it = fl.insert(it, FreeBlock{ offset, size });
		// Coalesce with next
		if(it + 1 != fl.end() && it->offset + it->size == (it + 1)->offset)
		{
			it->size += (it + 1)->size;
			fl.erase(it + 1);
		}
		// Coalesce with prev
		if(it != fl.begin())
		{
			auto prev = it - 1;
			if(prev->offset + prev->size == it->offset)
			{
				prev->size += it->size;
				fl.erase(it);
			}
		}
	}

	void recycleDeferredFrees()
	{
		if(deferredFrees.empty())
			return;
		size_t writeIdx = 0;
		for(size_t i = 0; i < deferredFrees.size(); ++i)
		{
			const DeferredSlabFree& df = deferredFrees[i];
			if(df.retireSeq <= completedSeq)
				releaseSlabFreeBlock(df.slab, df.offset, df.size);
			else
				deferredFrees[writeIdx++] = df;
		}
		deferredFrees.resize(writeIdx);
	}

	bool subAllocFromSlabs(size_t alignedSize, MetalAllocRecord& out)
	{
		for(MetalSlab* s : slabs)
		{
			if(s->dedicated)
				continue;
			for(size_t i = 0; i < s->freeList.size(); ++i)
			{
				FreeBlock& fb = s->freeList[i];
				if(fb.size >= alignedSize)
				{
					const size_t off = fb.offset;
					if(fb.size == alignedSize)
						s->freeList.erase(s->freeList.begin() + i);
					else
					{
						fb.offset += alignedSize;
						fb.size -= alignedSize;
					}
					s->liveBytes += alignedSize;
					out.gpuAddr = s->gpuBase + off;
					out.cpuPtr = s->cpuBase + off;
					out.size = alignedSize;
					out.buffer = s->buffer;
					out.bufferOffset = off;
					out.slab = s;
					return true;
				}
			}
		}
		return false;
	}

	bool allocateUmaBlock(size_t bytes, bool isPinned, MetalAllocRecord& out)
	{
		const size_t alignedSize = alignUpPow2(PxMax<size_t>(bytes, kAllocAlign), kAllocAlign);
		recycleDeferredFrees();

		if(alignedSize > kDefaultSlabBytes / 2u)
		{
			MetalSlab* s = createSlab(alignedSize, true);
			if(!s)
			{
				waitAll();
				recycleDeferredFrees();
				s = createSlab(alignedSize, true);
				if(!s)
					return false;
			}
			s->liveBytes = s->capacity;
			out.gpuAddr = s->gpuBase;
			out.cpuPtr = s->cpuBase;
			out.size = s->capacity;
			out.buffer = s->buffer;
			out.bufferOffset = 0;
			out.slab = s;
			out.isPinned = isPinned;
			return true;
		}

		if(!subAllocFromSlabs(alignedSize, out))
		{
			// Drain deferred frees before asking macOS for another 64 MB slab.
			if(!deferredFrees.empty())
			{
				pollCompletedBatches();
				recycleDeferredFrees();
			}
			if(!subAllocFromSlabs(alignedSize, out))
			{
				const size_t slabBytes = PxMax<size_t>(kDefaultSlabBytes, alignedSize);
				if(!createSlab(slabBytes, false))
				{
					waitAll();
					recycleDeferredFrees();
					if(!subAllocFromSlabs(alignedSize, out) && !createSlab(slabBytes, false))
						return false;
				}
				if(!subAllocFromSlabs(alignedSize, out))
					return false;
			}
		}
		out.isPinned = isPinned;
		return true;
	}

	bool resolveDevicePtr(CUdeviceptr ptr, id<MTLBuffer>& outBuf, size_t& outOffset,
		MetalAllocRecord** outRec = nullptr, size_t* outDeltaInRec = nullptr)
	{
		if(!ptr)
			return false;
		auto it = allocsByGpuAddr.upper_bound(ptr);
		if(it == allocsByGpuAddr.begin())
			return false;
		--it;
		if(ptr < it->first || ptr >= it->first + it->second.size)
			return false;
		const size_t delta = static_cast<size_t>(ptr - it->first);
		outBuf = it->second.buffer;
		outOffset = it->second.bufferOffset + delta;
		if(outRec)
			*outRec = &it->second;
		if(outDeltaInRec)
			*outDeltaInRec = delta;
		return true;
	}

	bool resolveHostPtr(const void* p, CUdeviceptr& outDeviceAddr) const
	{
		if(!p)
			return false;
		const uintptr_t u = reinterpret_cast<uintptr_t>(p);
		auto it = allocsByHostPtr.upper_bound(u);
		if(it == allocsByHostPtr.begin())
			return false;
		--it;
		auto recIt = allocsByGpuAddr.find(it->second);
		if(recIt == allocsByGpuAddr.end())
			return false;
		const size_t diff = static_cast<size_t>(u - it->first);
		if(diff >= recIt->second.size)
			return false;
		outDeviceAddr = recIt->second.gpuAddr + diff;
		return true;
	}

	bool isRegisteredHostRange(const void* p, size_t bytes) const
	{
		if(!p)
			return false;
		const uintptr_t u = reinterpret_cast<uintptr_t>(p);
		auto it = allocsByHostPtr.upper_bound(u);
		if(it == allocsByHostPtr.begin())
			return false;
		--it;
		auto recIt = allocsByGpuAddr.find(it->second);
		if(recIt == allocsByGpuAddr.end())
			return false;
		const size_t diff = static_cast<size_t>(u - it->first);
		return diff < recIt->second.size && bytes <= recIt->second.size - diff;
	}

	bool flushPendingScatterOps()
	{
		if(!hasPendingScatterOps())
			return true;
		id<MTLComputeCommandEncoder> enc = ensureComputeEncoder();
		if(enc == nil)
			return false;
		MetalCommandBatch& b = batches[activeBatch];

		// If prior compute wrote memory, or if any pending scatter reads/writes overlap
		// already-emitted pendingTransferWrites/Reads, emit one barrier before the coalesced burst.
		bool needBarrier = dirtyComputeWrite ||
			(pendingTransferWrites.size() + pendingScatterWrites.size() >= 128u) ||
			(pendingTransferReads.size() + pendingScatterReads.size() >= 128u);
		if(!needBarrier)
		{
			for(const TransferWriteRange& w : pendingScatterWrites)
			{
				if(rangeOverlapsPendingTransfer(w.begin, w.end) ||
				   rangeOverlapsPendingTransferReads(w.begin, w.end))
				{
					needBarrier = true;
					break;
				}
			}
		}
		if(!needBarrier)
		{
			for(const TransferWriteRange& r : pendingScatterReads)
			{
				if(rangeOverlapsPendingTransfer(r.begin, r.end))
				{
					needBarrier = true;
					break;
				}
			}
		}
		if(needBarrier)
		{
			if(dirtyComputeWrite || dirtyTransferWrite)
			{
				[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
				++statBarriers;
			}
			dirtyComputeWrite = false;
			dirtyTransferWrite = false;
			pendingTransferWrites.clear();
			pendingTransferReads.clear();
		}
		else if(dirtyTransferWrite)
		{
			++statBarriersElided;
		}

		if(!pendingScatterCopies.empty() && scatterCopyPipe != nil)
		{
			const uint32_t n = static_cast<uint32_t>(pendingScatterCopies.size());
			const size_t payloadBytes = alignUpPow2(PxMax<size_t>(pendingScatterPayload.size(), 4u), 4u);
			if(pendingScatterPayload.size() < payloadBytes)
				pendingScatterPayload.resize(payloadBytes, 0u);
			if(b.boundPipeline != scatterCopyPipe)
			{
				[enc setComputePipelineState:scatterCopyPipe];
				b.boundPipeline = scatterCopyPipe;
			}
			PxgMetalScatterHeaderHost hdr = { n, 0u };
			[enc setBytes:&hdr length:sizeof(hdr) atIndex:0];
			[enc setBytes:pendingScatterCopies.data()
			       length:(n * sizeof(PxgMetalScatterCopyDescHost))
			      atIndex:1];
			[enc setBytes:pendingScatterPayload.data()
			       length:payloadBytes
			      atIndex:2];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
			++statDispatches;
			++b.dispatchesInBatch;
			++statScatterDispatches;
			statScatterOps += n;
			if(profile && !kernelProfile)
			{
				auto& ke = kernelProf["__pxg_metal_scatter_copy"];
				ke.calls += 1;
				ke.totalWorkgroups += n;
			}
		}

		if(!pendingScatterDevCopies.empty() && scatterDevCopyPipe != nil)
		{
			const uint32_t n = static_cast<uint32_t>(pendingScatterDevCopies.size());
			if(b.boundPipeline != scatterDevCopyPipe)
			{
				[enc setComputePipelineState:scatterDevCopyPipe];
				b.boundPipeline = scatterDevCopyPipe;
			}
			PxgMetalScatterHeaderHost hdr = { n, 0u };
			[enc setBytes:&hdr length:sizeof(hdr) atIndex:0];
			[enc setBytes:pendingScatterDevCopies.data()
			       length:(n * sizeof(PxgMetalScatterDevCopyDescHost))
			      atIndex:1];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
			++statDispatches;
			++b.dispatchesInBatch;
			++statScatterDispatches;
			statScatterOps += n;
			if(profile && !kernelProfile)
			{
				auto& ke = kernelProf["__pxg_metal_scatter_devcopy"];
				ke.calls += 1;
				ke.totalWorkgroups += n;
			}
		}

		if(!pendingScatterFills.empty() && scatterFillPipe != nil)
		{
			const uint32_t n = static_cast<uint32_t>(pendingScatterFills.size());
			if(b.boundPipeline != scatterFillPipe)
			{
				[enc setComputePipelineState:scatterFillPipe];
				b.boundPipeline = scatterFillPipe;
			}
			PxgMetalScatterHeaderHost hdr = { n, 0u };
			[enc setBytes:&hdr length:sizeof(hdr) atIndex:0];
			[enc setBytes:pendingScatterFills.data()
			       length:(n * sizeof(PxgMetalScatterFillDescHost))
			      atIndex:1];
			[enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
			++statDispatches;
			++b.dispatchesInBatch;
			++statScatterDispatches;
			statScatterOps += n;
			if(profile && !kernelProfile)
			{
				auto& ke = kernelProf["__pxg_metal_scatter_fill"];
				ke.calls += 1;
				ke.totalWorkgroups += n;
			}
		}

		b.empty = false;
		if(pendingScatterMaxSeq > b.endSeq)
			b.endSeq = pendingScatterMaxSeq;
		pendingTransferWrites.insert(pendingTransferWrites.end(),
			pendingScatterWrites.begin(), pendingScatterWrites.end());
		pendingTransferReads.insert(pendingTransferReads.end(),
			pendingScatterReads.begin(), pendingScatterReads.end());
		dirtyTransferWrite = true;
		pendingScatterCopies.clear();
		pendingScatterPayload.clear();
		pendingScatterDevCopies.clear();
		pendingScatterFills.clear();
		pendingScatterWrites.clear();
		pendingScatterReads.clear();
		pendingScatterMaxSeq = 0;
		return true;
	}

	void endActiveEncoders(MetalCommandBatch& b)
	{
		if(hasPendingScatterOps() && &b == &batches[activeBatch] && !b.submitted)
			flushPendingScatterOps();
		if(b.computeEnc != nil)
		{
			[b.computeEnc endEncoding];
			[b.computeEnc release];
			b.computeEnc = nil;
			b.boundPipeline = nil;
		}
		if(b.blitEnc != nil)
		{
			[b.blitEnc endEncoding];
			[b.blitEnc release];
			b.blitEnc = nil;
		}
	}

	void logRecentDispatches() const
	{
		std::fprintf(stderr, "[PXG_METAL_RECENT] head=%u (oldest..newest):\n", recentDispatchHead);
		for(uint32_t i = 0; i < kRecentDispatchCap; ++i)
		{
			const RecentDispatch& rd = recentDispatches[(recentDispatchHead + i) % kRecentDispatchCap];
			if(!rd.name)
				continue;
			std::fprintf(stderr, "  seq=%llu %s grid=(%u,%u,%u) block=(%u,%u,%u) params=%uB\n",
				static_cast<unsigned long long>(rd.seq), rd.name,
				rd.grid[0], rd.grid[1], rd.grid[2], rd.block[0], rd.block[1], rd.block[2], rd.paramBytes);
		}
		std::fflush(stderr);
	}

	bool completeBatch(MetalCommandBatch& b)
	{
		if(!b.submitted)
			return true;
		@autoreleasepool
		{
			if(b.cmdBuf != nil)
			{
				const auto tWait0 = (profile || kernelProfile)
					? std::chrono::steady_clock::now()
					: std::chrono::steady_clock::time_point{};
				[b.cmdBuf waitUntilCompleted];
				if(profile || kernelProfile)
				{
					statWaitMs += std::chrono::duration<double, std::milli>(
						std::chrono::steady_clock::now() - tWait0).count();
				}
				const MTLCommandBufferStatus st = [b.cmdBuf status];
				if(st == MTLCommandBufferStatusError)
				{
					deviceLost = true;
					NSError* err = [b.cmdBuf error];
					std::fprintf(stderr, "[PXG_METAL_ERR] command buffer failed (endSeq=%llu): %s\n",
						static_cast<unsigned long long>(b.endSeq),
						err ? [[err localizedDescription] UTF8String] : "unknown");
					logRecentDispatches();
					std::fflush(stderr);
					[b.cmdBuf release];
					b.cmdBuf = nil;
					b.submitted = false;
					b.empty = true;
					return false;
				}
				if(profile || kernelProfile)
				{
					if(@available(macOS 10.15, *))
					{
						const CFTimeInterval gs = [b.cmdBuf GPUStartTime];
						const CFTimeInterval ge = [b.cmdBuf GPUEndTime];
						const double gpuMs = (ge > gs && gs > 0.0) ? ((ge - gs) * 1000.0) : 0.0;
						statGpuMs += gpuMs;
						if(kernelProfile && pendingProfKernel)
						{
							KernelProfEntry& ke = kernelProf[pendingProfKernel];
							ke.calls += 1;
							ke.totalWorkgroups += pendingProfWorkgroups;
							ke.totalGpuMs += gpuMs;
							if(gpuMs > ke.maxGpuMs)
								ke.maxGpuMs = gpuMs;
							pendingProfKernel = nullptr;
							pendingProfWorkgroups = 0;
						}
					}
				}
				[b.cmdBuf release];
				b.cmdBuf = nil;
			}
			for(UploadChunk& uc : b.uploadChunks)
				uc.used = 0;
			b.profNames.clear();
			if(b.endSeq > completedSeq)
				completedSeq = b.endSeq;
			++completedReadbackGen;
			b.submitted = false;
			b.empty = true;
			b.dispatchesInBatch = 0;
			b.endSeq = 0;
			b.boundPipeline = nil;
			recycleDeferredFrees();
			return true;
		}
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
			MetalCommandBatch& b = batches[idx];
			const MTLCommandBufferStatus st = b.cmdBuf ? [b.cmdBuf status] : MTLCommandBufferStatusCompleted;
			if(st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError)
			{
				if(!completeBatch(b))
					break;
			}
			else
			{
				break;
			}
		}
	}

	enum SubmitReason
	{
		kSubmitOther = 0,
		kSubmitStreamSync,
		kSubmitEventSync,
		kSubmitStreamFlush,
		kSubmitQuery,
		kSubmitMemcpy
	};

	bool flushActiveBatch(SubmitReason reason = kSubmitOther)
	{
		if(deviceLost)
			return false;
		MetalCommandBatch& b = batches[activeBatch];
		if(b.submitted)
			return true;
		if(hasPendingScatterOps())
		{
			if(!flushPendingScatterOps())
				return false;
		}
		if(b.cmdBuf == nil || b.empty)
		{
			endActiveEncoders(b);
			if(b.cmdBuf != nil)
			{
				[b.cmdBuf release];
				b.cmdBuf = nil;
			}
			return true;
		}
		@autoreleasepool
		{
			endActiveEncoders(b);
			[b.cmdBuf commit];
			++statSubmits;
			switch(reason)
			{
			case kSubmitStreamSync: ++statSubmitStreamSync; break;
			case kSubmitEventSync: ++statSubmitEventSync; break;
			case kSubmitStreamFlush: ++statSubmitStreamFlush; break;
			case kSubmitQuery: ++statSubmitQuery; break;
			case kSubmitMemcpy: ++statSubmitMemcpy; break;
			default: ++statSubmitOther; break;
			}
			b.submitted = true;
			dirtyComputeWrite = false;
			dirtyTransferWrite = false;
			pendingTransferWrites.clear();
			pendingTransferReads.clear();
			activeBatch = (activeBatch + 1u) % kNumBatches;
			return true;
		}
	}

	bool waitSeq(uint64_t targetSeq, SubmitReason reason = kSubmitOther)
	{
		if(deviceLost)
			return false;
		if(targetSeq <= completedSeq)
			return true;
		MetalCommandBatch& cur = batches[activeBatch];
		if(!cur.submitted && (hasPendingScatterOps() || (cur.cmdBuf != nil && !cur.empty && cur.endSeq >= completedSeq)))
		{
			if(!flushActiveBatch(reason))
				return false;
		}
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

	bool waitAll(SubmitReason reason = kSubmitOther)
	{
		if(deviceLost)
			return false;
		MetalCommandBatch& cur = batches[activeBatch];
		if(!cur.submitted && (hasPendingScatterOps() || (cur.cmdBuf != nil && !cur.empty)))
		{
			if(!flushActiveBatch(reason))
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
		{
			if(!completeBatch(batches[idx]))
				return false;
		}
		return true;
	}

	bool ensureCommandBuffer()
	{
		if(deviceLost)
			return false;
		MetalCommandBatch& b = batches[activeBatch];
		if(b.submitted)
		{
			if(!completeBatch(b))
				return false;
		}
		if(b.cmdBuf != nil)
			return true;
		@autoreleasepool
		{
			id<MTLCommandBuffer> cb = [queue commandBuffer];
			if(cb == nil)
				return false;
			b.cmdBuf = [cb retain];
			b.empty = true;
			b.dispatchesInBatch = 0;
			b.boundPipeline = nil;
			b.endSeq = 0;
			dirtyComputeWrite = false;
			dirtyTransferWrite = false;
			pendingTransferWrites.clear();
			pendingTransferReads.clear();
			return true;
		}
	}

	id<MTLComputeCommandEncoder> ensureComputeEncoder()
	{
		if(!ensureCommandBuffer())
			return nil;
		MetalCommandBatch& b = batches[activeBatch];
		if(b.computeEnc != nil)
			return b.computeEnc;
		@autoreleasepool
		{
			if(b.blitEnc != nil)
			{
				[b.blitEnc endEncoding];
				[b.blitEnc release];
				b.blitEnc = nil;
				// Ending a blit encoder implicitly synchronizes blit writes before the new compute encoder.
				dirtyTransferWrite = false;
			}
			id<MTLComputeCommandEncoder> enc = [b.cmdBuf computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
			if(enc == nil)
				return nil;
			b.computeEnc = [enc retain];
			b.boundPipeline = nil;
			++statComputeEncoders;
			// Make every slab buffer resident once per compute encoder so all 64-bit raw
			// device pointers (gpuAddress) are valid across every dispatch in this pass.
			if(!residentSlabs.empty())
			{
				[b.computeEnc useResources:residentSlabs.data()
				                     count:residentSlabs.size()
				                     usage:(MTLResourceUsageRead | MTLResourceUsageWrite)];
			}
			for(const UploadChunk& uc : b.uploadChunks)
			{
				if(uc.buffer != nil)
					[b.computeEnc useResource:uc.buffer usage:MTLResourceUsageRead];
			}
			// Starting a fresh compute encoder already synchronizes prior encoders in the command buffer.
			dirtyComputeWrite = false;
			dirtyTransferWrite = false;
			pendingTransferWrites.clear();
			pendingTransferReads.clear();
			return b.computeEnc;
		}
	}

	id<MTLBlitCommandEncoder> ensureBlitEncoder()
	{
		if(!ensureCommandBuffer())
			return nil;
		MetalCommandBatch& b = batches[activeBatch];
		if(hasPendingScatterOps() && !b.submitted)
		{
			if(!flushPendingScatterOps())
				return nil;
		}
		if(b.blitEnc != nil)
			return b.blitEnc;
		@autoreleasepool
		{
			if(b.computeEnc != nil)
			{
				[b.computeEnc endEncoding];
				[b.computeEnc release];
				b.computeEnc = nil;
				b.boundPipeline = nil;
				dirtyComputeWrite = false;
				dirtyTransferWrite = false;
				pendingTransferWrites.clear();
				pendingTransferReads.clear();
			}
			id<MTLBlitCommandEncoder> enc = [b.cmdBuf blitCommandEncoder];
			if(enc == nil)
				return nil;
			b.blitEnc = [enc retain];
			++statBlitEncoders;
			return b.blitEnc;
		}
	}

	void emitComputeBarrierIfNeeded(id<MTLComputeCommandEncoder> enc)
	{
		if(!dirtyComputeWrite && !dirtyTransferWrite)
			return;
		// Metal serial compute encoders track hazards only for directly bound buffers,
		// NOT for buffers accessed through raw 64-bit gpuAddress pointers (useResource:).
		[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
		++statBarriers;
		dirtyComputeWrite = false;
		dirtyTransferWrite = false;
		pendingTransferWrites.clear();
		pendingTransferReads.clear();
	}

	bool rangeOverlapsPendingTransfer(uint64_t begin, uint64_t end) const
	{
		if(begin >= end)
			return false;
		for(const TransferWriteRange& r : pendingTransferWrites)
		{
			if(begin < r.end && r.begin < end)
				return true;
		}
		return false;
	}

	bool rangeOverlapsPendingTransferReads(uint64_t begin, uint64_t end) const
	{
		if(begin >= end)
			return false;
		for(const TransferWriteRange& r : pendingTransferReads)
		{
			if(begin < r.end && r.begin < end)
				return true;
		}
		return false;
	}

	// Smart hazard-tracked barrier for consecutive in-encoder UMA copies & fills:
	// - Always fences after a regular compute kernel (dirtyComputeWrite) so WAR/WAW/RAW hold.
	// - Within a consecutive burst of transfers/fills, skips the full-GPU barrier whenever the
	//   source/destination ranges are strictly disjoint from pending transfer reads/writes, allowing
	//   Apple Silicon GPU cores to overlap independent descriptor uploads & clears in parallel.
	void emitTransferBarrierIfNeeded(id<MTLComputeCommandEncoder> enc,
		uint64_t readBegin, uint64_t readEnd, uint64_t writeBegin, uint64_t writeEnd)
	{
		const bool needBarrier = dirtyComputeWrite ||
			(pendingTransferWrites.size() >= 64u) ||
			(pendingTransferReads.size() >= 64u) ||
			rangeOverlapsPendingTransfer(readBegin, readEnd) ||
			rangeOverlapsPendingTransfer(writeBegin, writeEnd) ||
			rangeOverlapsPendingTransferReads(writeBegin, writeEnd);
		if(needBarrier)
		{
			if(dirtyComputeWrite || dirtyTransferWrite)
			{
				[enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
				++statBarriers;
			}
			dirtyComputeWrite = false;
			dirtyTransferWrite = false;
			pendingTransferWrites.clear();
			pendingTransferReads.clear();
		}
		else if(dirtyTransferWrite)
		{
			++statBarriersElided;
		}
	}

	bool allocUploadChunk(size_t bytes, id<MTLBuffer>& outBuf, size_t& outOff, uint64_t& outGpuAddr, void*& outMapped)
	{
		MetalCommandBatch& b = batches[activeBatch];
		const size_t aligned = alignUpPow2(PxMax<size_t>(bytes, 16u), 16u);
		for(UploadChunk& uc : b.uploadChunks)
		{
			if(uc.used + aligned <= uc.capacity)
			{
				outBuf = uc.buffer;
				outOff = uc.used;
				outGpuAddr = uc.gpuBase + uc.used;
				outMapped = uc.mapped + uc.used;
				uc.used += aligned;
				return true;
			}
		}
		@autoreleasepool
		{
			const size_t cap = PxMax<size_t>(size_t(4u) * 1024u * 1024u, alignUpPow2(aligned, 65536u));
			id<MTLBuffer> buf = [device newBufferWithLength:cap options:MTLResourceStorageModeShared];
			if(buf == nil)
				return false;
			UploadChunk uc;
			uc.buffer = buf; // owned (+1)
			uc.gpuBase = [buf gpuAddress];
			uc.mapped = static_cast<uint8_t*>([buf contents]);
			uc.capacity = cap;
			uc.used = aligned;
			if(b.computeEnc != nil)
				[b.computeEnc useResource:buf usage:MTLResourceUsageRead];
			b.uploadChunks.push_back(uc);
			outBuf = uc.buffer;
			outOff = 0;
			outGpuAddr = uc.gpuBase;
			outMapped = uc.mapped;
			return true;
		}
	}

	void openBinaryArchiveForPak(const uint8_t* pakBytes, size_t pakSize)
	{
		if(!binaryArchiveEnabled || binaryArchive != nil || device == nil || !pakBytes || pakSize == 0)
			return;
		if(@available(macOS 11.0, *))
		{
			@autoreleasepool
			{
				// Key the archive by device name + pak header & metadata (capped sample for speed).
				uint64_t h = fnv1a64(deviceName.data(), deviceName.size());
				const size_t sampleBytes = PxMin<size_t>(pakSize, size_t(256u) * 1024u);
				h = fnv1a64(pakBytes, sampleBytes, h);
				h = fnv1a64(&pakSize, sizeof(pakSize), h);

				NSString* tmpDir = NSTemporaryDirectory();
				if(tmpDir == nil || [tmpDir length] == 0)
					tmpDir = @"/tmp";
				NSString* fname = [NSString stringWithFormat:@"pxg_metal_pso_%016llx.metallib_archive",
					static_cast<unsigned long long>(h)];
				NSString* fullPath = [tmpDir stringByAppendingPathComponent:fname];
				binaryArchivePath = [fullPath UTF8String];

				NSURL* url = [NSURL fileURLWithPath:fullPath];
				MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
				const bool fileExists = [[NSFileManager defaultManager] fileExistsAtPath:fullPath];
				if(fileExists)
					bdesc.url = url;
				NSError* err = nil;
				id<MTLBinaryArchive> arch = [device newBinaryArchiveWithDescriptor:bdesc error:&err];
				if(arch == nil && fileExists)
				{
					// Corrupt or OS-upgraded archive: start fresh.
					bdesc.url = nil;
					err = nil;
					arch = [device newBinaryArchiveWithDescriptor:bdesc error:&err];
				}
				else if(arch != nil && fileExists)
				{
					binaryArchiveLoaded = true;
				}
				[bdesc release];
				if(arch != nil)
					binaryArchive = arch; // owned (+1)
			}
		}
	}

	void saveBinaryArchiveIfDirty()
	{
		if(!binaryArchiveDirty || binaryArchive == nil || binaryArchivePath.empty())
			return;
		if(@available(macOS 11.0, *))
		{
			@autoreleasepool
			{
				NSString* path = [NSString stringWithUTF8String:binaryArchivePath.c_str()];
				NSURL* url = [NSURL fileURLWithPath:path];
				NSError* err = nil;
				if([static_cast<id<MTLBinaryArchive>>(binaryArchive) serializeToURL:url error:&err])
					binaryArchiveDirty = false;
			}
		}
	}

	id<MTLComputePipelineState> ensureKernelPipeline(MetalKernelFunc* kf)
	{
		if(kf->pipeline != nil)
			return kf->pipeline;
		MetalSlangModule* mod = kf->owner;
		if(!mod || kf->tuIndex >= mod->tus.size())
			return nil;
		@autoreleasepool
		{
			id<MTLLibrary> lib = mod->libraries[kf->tuIndex];
			if(lib == nil)
			{
				const PxgMetalTuDesc& tu = mod->tus[kf->tuIndex];
				const uint8_t* ptr = mod->blobBase + tu.blobOffset;
				NSError* err = nil;
				if(tu.format == PXG_METAL_BLOB_METALLIB)
				{
					dispatch_data_t data = dispatch_data_create(
						ptr, tu.blobSize, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
					lib = [device newLibraryWithData:data error:&err];
					dispatch_release(data);
				}
				else
				{
					NSString* src = [[NSString alloc] initWithBytesNoCopy:const_cast<uint8_t*>(ptr)
					                                               length:tu.blobSize
					                                             encoding:NSUTF8StringEncoding
					                                         freeWhenDone:NO];
					MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
					opts.fastMathEnabled = NO;
#if defined(__MAC_14_0)
					if(@available(macOS 14.0, *))
						opts.languageVersion = MTLLanguageVersion3_1;
					else
#endif
						opts.languageVersion = MTLLanguageVersion3_0;
					lib = [device newLibraryWithSource:src options:opts error:&err];
					[opts release];
					[src release];
				}
				if(lib == nil)
				{
					std::fprintf(stderr, "[PXG_METAL_LIB_ERR] %s (tu=%u fmt=%u): %s\n",
						kf->name, kf->tuIndex, unsigned(tu.format),
						err ? [[err localizedDescription] UTF8String] : "unknown");
					std::fflush(stderr);
					return nil;
				}
				mod->libraries[kf->tuIndex] = lib; // owned (+1)
			}

			NSString* fnName = [NSString stringWithUTF8String:kf->name];
			id<MTLFunction> fn = [lib newFunctionWithName:fnName];
			if(fn == nil)
			{
				std::fprintf(stderr, "[PXG_METAL_FN_ERR] function '%s' not found in library (tu=%u)\n",
					kf->name, kf->tuIndex);
				std::fflush(stderr);
				return nil;
			}

			const uint32_t wgTotal = uint32_t(kf->meta.wgX) * uint32_t(kf->meta.wgY) * uint32_t(kf->meta.wgZ);
			MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
			desc.computeFunction = fn;
			desc.maxTotalThreadsPerThreadgroup = wgTotal;
			desc.threadGroupSizeIsMultipleOfThreadExecutionWidth = ((wgTotal >= 32u) && ((wgTotal % 32u) == 0u));
			if(@available(macOS 11.0, *))
			{
				if(binaryArchive != nil)
					desc.binaryArchives = @[ static_cast<id<MTLBinaryArchive>>(binaryArchive) ];
			}

			const auto tCompile0 = std::chrono::steady_clock::now();
			NSError* perr = nil;
			id<MTLComputePipelineState> pipe = [device newComputePipelineStateWithDescriptor:desc
			                                                                         options:MTLPipelineOptionNone
			                                                                      reflection:nil
			                                                                           error:&perr];
			if(pipe == nil)
			{
				// Retry without maxTotalThreadsPerThreadgroup constraint in case of extreme register pressure.
				desc.maxTotalThreadsPerThreadgroup = 0;
				NSError* perr2 = nil;
				pipe = [device newComputePipelineStateWithDescriptor:desc
				                                             options:MTLPipelineOptionNone
				                                          reflection:nil
				                                               error:&perr2];
				if(pipe == nil)
				{
					std::fprintf(stderr, "[PXG_METAL_PIPE_ERR] %s (wg=%u): %s\n",
						kf->name, wgTotal,
						perr2 ? [[perr2 localizedDescription] UTF8String]
						      : (perr ? [[perr localizedDescription] UTF8String] : "unknown"));
					std::fflush(stderr);
				}
			}
			if(pipe != nil)
			{
				++statPsoCompiled;
				const double compileMs = std::chrono::duration<double, std::milli>(
					std::chrono::steady_clock::now() - tCompile0).count();
				kf->maxPipeThreads = static_cast<uint32_t>([pipe maxTotalThreadsPerThreadgroup]);
				if(@available(macOS 11.0, *))
				{
					if(binaryArchive != nil)
					{
						if(binaryArchiveLoaded && compileMs < 1.5)
						{
							++statPsoArchiveHits;
						}
						else
						{
							desc.binaryArchives = nil;
							NSError* aerr = nil;
							if([static_cast<id<MTLBinaryArchive>>(binaryArchive)
							        addComputePipelineFunctionsWithDescriptor:desc
							                                            error:&aerr])
							{
								binaryArchiveDirty = true;
							}
						}
					}
				}
			}
			[desc release];
			[fn release];
			kf->pipeline = pipe; // owned (+1)
			return pipe;
		}
	}

	bool initMetal(int requestedOrdinal, PxErrorCallback& errorCallback)
	{
		@autoreleasepool
		{
			const char* envVerbose = std::getenv("PHYSX_METAL_VERBOSE");
			verbose = envVerbose && envVerbose[0] && envVerbose[0] != '0';
			const char* envSync = std::getenv("PHYSX_METAL_SYNC");
			syncEach = envSync && envSync[0] && envSync[0] != '0';
			const char* envProf = std::getenv("PHYSX_METAL_PROFILE");
			profile = envProf && envProf[0] && envProf[0] != '0';
			const char* envKProf = std::getenv("PHYSX_METAL_KERNEL_PROFILE");
			kernelProfile = envKProf && envKProf[0] && envKProf[0] != '0';
			if(kernelProfile)
				profile = true;
			const char* envArch = std::getenv("PHYSX_METAL_BINARY_ARCHIVE");
			if(envArch && envArch[0] && envArch[0] == '0')
				binaryArchiveEnabled = false;
			const char* envFilter = std::getenv("PHYSX_METAL_DEVICE_FILTER");

			NSArray<id<MTLDevice>>* allDevs = MTLCopyAllDevices();
			id<MTLDevice> chosen = nil;
			if(allDevs != nil && [allDevs count] > 0)
			{
				if(envFilter && envFilter[0])
				{
					for(id<MTLDevice> d in allDevs)
					{
						if(containsInsensitive([[d name] UTF8String], envFilter))
						{
							chosen = d;
							break;
						}
					}
				}
				if(chosen == nil && requestedOrdinal >= 0 &&
				   static_cast<NSUInteger>(requestedOrdinal) < [allDevs count])
				{
					chosen = [allDevs objectAtIndex:static_cast<NSUInteger>(requestedOrdinal)];
				}
				if(chosen == nil)
				{
					// Prefer Apple Silicon / unified-memory GPU when present.
					for(id<MTLDevice> d in allDevs)
					{
						if([d hasUnifiedMemory])
						{
							chosen = d;
							break;
						}
					}
					if(chosen == nil)
						chosen = [allDevs objectAtIndex:0];
				}
				device = [chosen retain];
				[allDevs release];
			}
			else
			{
				if(allDevs != nil)
					[allDevs release];
				device = MTLCreateSystemDefaultDevice(); // already +1
			}

			if(device == nil)
			{
				errorCallback.reportError(PxErrorCode::eINTERNAL_ERROR,
					"MetalCudaContext: no Metal GPU device available.", PX_FL);
				return false;
			}

			queue = [device newCommandQueue];
			if(queue == nil)
			{
				errorCallback.reportError(PxErrorCode::eINTERNAL_ERROR,
					"MetalCudaContext: failed to create MTLCommandQueue.", PX_FL);
				return false;
			}

			deviceName = [[device name] UTF8String];
			hasUnifiedMemory = ([device hasUnifiedMemory] == YES);
			gpuCoreCount = detectAppleGpuCoreCount(deviceName, hasUnifiedMemory);
			// Default deferred mid-frame BP/NP sync ON for UMA so BP -> NP -> Solver -> PostSolve
			// fuse into 1 command buffer submit per step with 0-frame pose readback lag.
			deferMidFrameSync = hasUnifiedMemory && !syncEach;
			if(const char* envDefer = std::getenv("PHYSX_METAL_DEFER_SYNC"))
			{
				if(envDefer[0])
					deferMidFrameSync = (envDefer[0] != '0') && !syncEach;
			}
			totalDeviceMem = static_cast<size_t>([device recommendedMaxWorkingSetSize]);
			if(totalDeviceMem == 0)
				totalDeviceMem = size_t(4ull) * 1024ull * 1024ull * 1024ull;
			maxSharedMem = static_cast<size_t>([device maxThreadgroupMemoryLength]);
			const MTLSize maxTg = [device maxThreadsPerThreadgroup];
			maxWorkgroupInvoc = static_cast<uint32_t>(PxMin<NSUInteger>(maxTg.width, 1024u));

			// Compile built-in UMA utility kernels so fills and copies stay inside the active
			// MTLComputeCommandEncoder with zero Compute <-> Blit encoder breaks.
			{
				NSString* src = [NSString stringWithUTF8String:kMetalUtilKernelSrc];
				MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
				NSError* err = nil;
				utilLib = [device newLibraryWithSource:src options:opts error:&err];
				[opts release];
				auto buildUtilPipe = [&](NSString* fnName) -> id<MTLComputePipelineState> {
					if(utilLib == nil) return nil;
					id<MTLFunction> fn = [utilLib newFunctionWithName:fnName];
					if(fn == nil) return nil;
					NSError* perr = nil;
					id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
					[fn release];
					return p;
				};
				fillPipe = buildUtilPipe(@"pxg_metal_fill_u32");
				fill8Pipe = buildUtilPipe(@"pxg_metal_fill_u8");
				copy32Pipe = buildUtilPipe(@"pxg_metal_copy_u32");
				copy128Pipe = buildUtilPipe(@"pxg_metal_copy_u32x4");
				copyBytesPipe = buildUtilPipe(@"pxg_metal_copy_bytes");
				copyInlinePipe = buildUtilPipe(@"pxg_metal_copy_inline");
				scatterCopyPipe = buildUtilPipe(@"pxg_metal_scatter_copy");
				scatterDevCopyPipe = buildUtilPipe(@"pxg_metal_scatter_devcopy");
				scatterFillPipe = buildUtilPipe(@"pxg_metal_scatter_fill");
			}

			std::fprintf(stderr,
				"[PXG_METAL] device=\"%s\" uma=%d gpuCores=%u deferSync=%d maxWorkingSet=%zuMB sharedMem=%zu maxTg=%u\n",
				deviceName.c_str(), hasUnifiedMemory ? 1 : 0, gpuCoreCount, deferMidFrameSync ? 1 : 0,
				totalDeviceMem / (1024u * 1024u), maxSharedMem, maxWorkgroupInvoc);
			std::fflush(stderr);
			return true;
		}
	}

	void shutdown()
	{
		@autoreleasepool
		{
			waitAll();
			saveBinaryArchiveIfDirty();
			if(profile || verbose)
			{
				std::fprintf(stderr,
					"[PXG_METAL_STATS] dispatches=%llu barriers=%llu(elided=%llu) submits=%llu"
					"(strSync=%llu evSync=%llu flush=%llu query=%llu memcpy=%llu other=%llu) "
					"encoders(comp=%llu blit=%llu) copies(inline=%llu inEnc=%llu fills=%llu scatter=%llu->%llu) "
					"time(gpu=%.2fms wait=%.2fms encode=%.2fms) "
					"pso(compiled=%llu archiveHits=%llu) gpuCores=%u deferSync=%d "
					"umaZeroCopy(H2D=%.2fMB D2H=%.2fMB D2D=%.2fMB memset=%.2fMB aliasNoOp=%llu) "
					"gpuBlit=%.2fMB stagedUpload=%.2fMB slabs=%zu\n",
					static_cast<unsigned long long>(statDispatches),
					static_cast<unsigned long long>(statBarriers),
					static_cast<unsigned long long>(statBarriersElided),
					static_cast<unsigned long long>(statSubmits),
					static_cast<unsigned long long>(statSubmitStreamSync),
					static_cast<unsigned long long>(statSubmitEventSync),
					static_cast<unsigned long long>(statSubmitStreamFlush),
					static_cast<unsigned long long>(statSubmitQuery),
					static_cast<unsigned long long>(statSubmitMemcpy),
					static_cast<unsigned long long>(statSubmitOther),
					static_cast<unsigned long long>(statComputeEncoders),
					static_cast<unsigned long long>(statBlitEncoders),
					static_cast<unsigned long long>(statInlineCopies),
					static_cast<unsigned long long>(statInEncCopies),
					static_cast<unsigned long long>(statInEncFills),
					static_cast<unsigned long long>(statScatterOps),
					static_cast<unsigned long long>(statScatterDispatches),
					statGpuMs, statWaitMs, statEncodeMs,
					static_cast<unsigned long long>(statPsoCompiled),
					static_cast<unsigned long long>(statPsoArchiveHits),
					gpuCoreCount, deferMidFrameSync ? 1 : 0,
					double(statUmaZeroCopyHtoDBytes) / (1024.0 * 1024.0),
					double(statUmaZeroCopyDtoHBytes) / (1024.0 * 1024.0),
					double(statUmaZeroCopyDtoDBytes) / (1024.0 * 1024.0),
					double(statUmaZeroCopyMemsetBytes) / (1024.0 * 1024.0),
					static_cast<unsigned long long>(statUmaAliasNoOps),
					double(statDirectBlitBytes) / (1024.0 * 1024.0),
					double(statStagedUploadBytes) / (1024.0 * 1024.0),
					slabs.size());
				if(!kernelProf.empty())
				{
					std::vector<std::pair<std::string, KernelProfEntry>> rows(kernelProf.begin(), kernelProf.end());
					std::sort(rows.begin(), rows.end(), [&](const auto& a, const auto& b) {
						return kernelProfile ? (a.second.totalGpuMs > b.second.totalGpuMs)
						                     : (a.second.calls > b.second.calls);
					});
					std::fprintf(stderr, "[PXG_METAL_KERNELS] top %zu of %zu (%s):\n",
						PxMin<size_t>(rows.size(), 30u), rows.size(),
						kernelProfile ? "isolated GPU ms" : "call count");
					const size_t lim = PxMin<size_t>(rows.size(), 30u);
					for(size_t i = 0; i < lim; ++i)
					{
						const auto& e = rows[i].second;
						const double avgUs = e.calls ? (e.totalGpuMs * 1000.0 / double(e.calls)) : 0.0;
						std::fprintf(stderr, "  %-46s calls=%6llu total=%.3fms avg=%7.1fus max=%7.1fus avgWGs=%.1f\n",
							rows[i].first.c_str(),
							static_cast<unsigned long long>(e.calls),
							e.totalGpuMs, avgUs, e.maxGpuMs * 1000.0,
							e.calls ? (double(e.totalWorkgroups) / double(e.calls)) : 0.0);
					}
				}
				std::fflush(stderr);
			}

			for(MetalSlangModule* mod : modules)
			{
				for(MetalKernelFunc* fn : mod->funcList)
				{
					if(fn->pipeline != nil)
						[fn->pipeline release];
					delete fn;
				}
				for(id<MTLLibrary> lib : mod->libraries)
				{
					if(lib != nil)
						[lib release];
				}
				delete mod;
			}
			modules.clear();

			for(MetalStreamObj* s : streams)
				delete s;
			streams.clear();

			for(MetalEventObj* ev : events)
				delete ev;
			events.clear();

			for(uint32_t i = 0; i < kNumBatches; ++i)
			{
				endActiveEncoders(batches[i]);
				if(batches[i].cmdBuf != nil)
				{
					[batches[i].cmdBuf release];
					batches[i].cmdBuf = nil;
				}
				for(UploadChunk& uc : batches[i].uploadChunks)
				{
					if(uc.buffer != nil)
						[uc.buffer release];
				}
				batches[i].uploadChunks.clear();
			}

			allocsByGpuAddr.clear();
			allocsByHostPtr.clear();
			deferredFrees.clear();
			residentSlabs.clear();
			for(MetalSlab* s : slabs)
			{
				if(s->buffer != nil)
					[s->buffer release];
				delete s;
			}
			slabs.clear();

			if(binaryArchive != nil) { [binaryArchive release]; binaryArchive = nil; }
			if(scatterFillPipe != nil) { [scatterFillPipe release]; scatterFillPipe = nil; }
			if(scatterDevCopyPipe != nil) { [scatterDevCopyPipe release]; scatterDevCopyPipe = nil; }
			if(scatterCopyPipe != nil) { [scatterCopyPipe release]; scatterCopyPipe = nil; }
			if(copyInlinePipe != nil) { [copyInlinePipe release]; copyInlinePipe = nil; }
			if(copyBytesPipe != nil) { [copyBytesPipe release]; copyBytesPipe = nil; }
			if(copy128Pipe != nil) { [copy128Pipe release]; copy128Pipe = nil; }
			if(copy32Pipe != nil) { [copy32Pipe release]; copy32Pipe = nil; }
			if(fill8Pipe != nil) { [fill8Pipe release]; fill8Pipe = nil; }
			if(fillPipe != nil) { [fillPipe release]; fillPipe = nil; }
			if(utilLib != nil) { [utilLib release]; utilLib = nil; }
			if(queue != nil) { [queue release]; queue = nil; }
			if(device != nil) { [device release]; device = nil; }
		}
	}
};

class MetalCudaCtx : public PxCudaContext, public PxUserAllocated
{
public:
	MetalBackendState& mState;
	bool mLaunchSynchronous;
	bool mIsInAbortMode;
	PxCUresult mLastResult;

	MetalCudaCtx(MetalBackendState& state,
		PxDeviceAllocatorCallback* devCb,
		PxPinnedHostAllocatorCallback* pinnedCb,
		bool launchSync)
		: mState(state)
		, mLaunchSynchronous(launchSync)
		, mIsInAbortMode(false)
		, mLastResult(CUDA_SUCCESS)
	{
		mDeviceAllocatorCallback = devCb;
		mPinnedHostAllocatorCallback = pinnedCb;
	}

	~MetalCudaCtx() {}

	void release() PX_OVERRIDE PX_FINAL { PX_DELETE_THIS; }

	bool supportsHardwareTex3D() const PX_OVERRIDE PX_FINAL { return false; }
	bool isCudaBackend() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesMetalBackend() const PX_OVERRIDE PX_FINAL { return true; }
	bool usesWgslLayout() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesCoherentPinnedEvent() const PX_OVERRIDE PX_FINAL { return false; }
	bool usesDeferredMidFrameSync() const PX_OVERRIDE PX_FINAL { return mState.deferMidFrameSync && !mLaunchSynchronous; }
	bool usesPipelinedReadback() const PX_OVERRIDE PX_FINAL { return false; }
	PxU64 getCompletedReadbackGeneration() const PX_OVERRIDE PX_FINAL { return mState.completedReadbackGen; }
	void flushPipelinedReadback() PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode)
			return;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.waitAll(MetalBackendState::kSubmitStreamSync);
	}
	bool supportsIndirectDispatch() const PX_OVERRIDE PX_FINAL { return true; }
	bool supportsUnifiedMemory() const PX_OVERRIDE PX_FINAL { return mState.hasUnifiedMemory; }

	void* getUnifiedHostPtr(CUdeviceptr dptr) const PX_OVERRIDE PX_FINAL
	{
		if(!dptr)
			return nullptr;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		auto it = mState.allocsByGpuAddr.upper_bound(dptr);
		if(it == mState.allocsByGpuAddr.begin())
			return nullptr;
		--it;
		if(dptr < it->first || dptr >= it->first + it->second.size)
			return nullptr;
		return it->second.cpuPtr + static_cast<size_t>(dptr - it->first);
	}

	PxCUresult memAlloc(CUdeviceptr* dptr, size_t bytesize) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		*dptr = 0;
		if(mIsInAbortMode) return mLastResult;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalAllocRecord rec;
		if(!mState.allocateUmaBlock(bytesize, false, rec))
			return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
		mState.allocsByGpuAddr[rec.gpuAddr] = rec;
		mState.allocatedDeviceBytes += rec.size;
		*dptr = rec.gpuAddr;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult memFree(CUdeviceptr dptr) PX_OVERRIDE PX_FINAL
	{
		if(!dptr) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		auto it = mState.allocsByGpuAddr.find(dptr);
		if(it == mState.allocsByGpuAddr.end())
			return CUDA_ERROR_INVALID_VALUE;
		MetalAllocRecord rec = it->second;
		mState.allocsByGpuAddr.erase(it);
		if(mState.allocatedDeviceBytes >= rec.size)
			mState.allocatedDeviceBytes -= rec.size;
		else
			mState.allocatedDeviceBytes = 0;

		if(rec.slab && rec.slab->dedicated)
		{
			mState.waitAll();
			auto sit = std::find(mState.slabs.begin(), mState.slabs.end(), rec.slab);
			if(sit != mState.slabs.end())
				mState.slabs.erase(sit);
			mState.rebuildResidentList();
			if(rec.slab->buffer != nil)
				[rec.slab->buffer release];
			delete rec.slab;
		}
		else if(rec.slab)
		{
			if(mState.isGpuIdle())
				mState.releaseSlabFreeBlock(rec.slab, rec.bufferOffset, rec.size);
			else
				mState.deferredFrees.push_back({ rec.slab, rec.bufferOffset, rec.size, mState.nextSeq - 1u });
		}
		return CUDA_SUCCESS;
	}

	PxCUresult memHostAlloc(void** pp, size_t bytesize, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(!pp) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		*pp = nullptr;
		if(mIsInAbortMode) return mLastResult;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalAllocRecord rec;
		if(!mState.allocateUmaBlock(bytesize, true, rec))
			return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
		mState.allocsByGpuAddr[rec.gpuAddr] = rec;
		mState.allocsByHostPtr[reinterpret_cast<uintptr_t>(rec.cpuPtr)] = rec.gpuAddr;
		mState.allocatedPinnedBytes += rec.size;
		*pp = rec.cpuPtr;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult memFreeHost(void* p) PX_OVERRIDE PX_FINAL
	{
		if(!p) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		auto hit = mState.allocsByHostPtr.find(reinterpret_cast<uintptr_t>(p));
		if(hit == mState.allocsByHostPtr.end())
			return CUDA_ERROR_INVALID_VALUE;
		const uint64_t gpuAddr = hit->second;
		mState.allocsByHostPtr.erase(hit);
		auto ait = mState.allocsByGpuAddr.find(gpuAddr);
		if(ait != mState.allocsByGpuAddr.end())
		{
			MetalAllocRecord rec = ait->second;
			mState.allocsByGpuAddr.erase(ait);
			if(mState.allocatedPinnedBytes >= rec.size)
				mState.allocatedPinnedBytes -= rec.size;
			else
				mState.allocatedPinnedBytes = 0;

			if(rec.slab && rec.slab->dedicated)
			{
				mState.waitAll();
				auto sit = std::find(mState.slabs.begin(), mState.slabs.end(), rec.slab);
				if(sit != mState.slabs.end())
					mState.slabs.erase(sit);
				mState.rebuildResidentList();
				if(rec.slab->buffer != nil)
					[rec.slab->buffer release];
				delete rec.slab;
			}
			else if(rec.slab)
			{
				if(mState.isGpuIdle())
					mState.releaseSlabFreeBlock(rec.slab, rec.bufferOffset, rec.size);
				else
					mState.deferredFrees.push_back({ rec.slab, rec.bufferOffset, rec.size, mState.nextSeq - 1u });
			}
		}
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
		const PxgMetalPakHeader* hdr = reinterpret_cast<const PxgMetalPakHeader*>(image);
		if(hdr->magic != PXG_METAL_PAK_MAGIC || hdr->version != PXG_METAL_PAK_VERSION)
			return CUDA_ERROR_NO_BINARY_FOR_GPU;

		const size_t totalBytes = size_t(hdr->blobDataOffset) + size_t(hdr->blobDataSize);
		const uint8_t* srcBytes = reinterpret_cast<const uint8_t*>(image);

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.openBinaryArchiveForPak(srcBytes, totalBytes);
		MetalSlangModule* mod = new MetalSlangModule();
		mod->pakStorage.assign(srcBytes, srcBytes + totalBytes);
		const uint8_t* base = mod->pakStorage.data();
		const PxgMetalTuDesc* tus = reinterpret_cast<const PxgMetalTuDesc*>(base + hdr->tusOffset);
		const PxgMetalEntryDesc* entries = reinterpret_cast<const PxgMetalEntryDesc*>(base + hdr->entriesOffset);
		const PxgMetalParamDesc* params = reinterpret_cast<const PxgMetalParamDesc*>(base + hdr->paramsOffset);
		mod->strings = reinterpret_cast<const char*>(base + hdr->stringsOffset);
		mod->blobBase = base + hdr->blobDataOffset;
		mod->tus.assign(tus, tus + hdr->tuCount);
		mod->libraries.resize(hdr->tuCount, nil);

		for(uint32_t e = 0; e < hdr->entryCount; ++e)
		{
			const PxgMetalEntryDesc& ed = entries[e];
			if(ed.nameOffset >= hdr->stringsSize || ed.tuIndex >= hdr->tuCount)
				continue;
			const char* ename = mod->strings + ed.nameOffset;
			MetalKernelFunc* kf = new MetalKernelFunc();
			kf->meta = ed;
			kf->name = ename;
			kf->tuIndex = ed.tuIndex;
			kf->usesSimdgroup = (mod->tus[ed.tuIndex].flags & PXG_METAL_TU_USES_SIMDGROUP) != 0;
			kf->owner = mod;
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
		MetalSlangModule* mod = reinterpret_cast<MetalSlangModule*>(hmod);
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
		MetalSlangModule* mod = reinterpret_cast<MetalSlangModule*>(hmod);
		auto it = std::find(mState.modules.begin(), mState.modules.end(), mod);
		if(it == mState.modules.end())
			return CUDA_SUCCESS;
		mState.waitAll();
		for(MetalKernelFunc* fn : mod->funcList)
		{
			if(fn->pipeline != nil)
				[fn->pipeline release];
			delete fn;
		}
		for(id<MTLLibrary> lib : mod->libraries)
		{
			if(lib != nil)
				[lib release];
		}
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
		MetalStreamObj* s = new MetalStreamObj();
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
		// On Apple Silicon UMA with deferred mid-frame sync, PhysX's legacy CUDA
		// streamFlush() hints (called after BP/NP/pre-solve) would needlessly split
		// a single simulation step into 3-4 separate MTLCommandBuffer commits and
		// MTLComputeCommandEncoder setups. Keep encoding into the single active
		// command buffer until streamSynchronize / eventSynchronize / readback!
		if(mState.deferMidFrameSync && !mState.syncEach && !mState.kernelProfile)
		{
			MetalCommandBatch& cur = mState.batches[mState.activeBatch];
			if(!cur.submitted && cur.dispatchesInBatch < 4096u)
				return CUDA_SUCCESS;
		}
		if(!mState.flushActiveBatch(MetalBackendState::kSubmitStreamFlush))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return CUDA_SUCCESS;
	}

	PxCUresult streamQuery(CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.pollCompletedBatches();
		MetalStreamObj* s = reinterpret_cast<MetalStreamObj*>(hStream);
		const uint64_t target = s ? s->lastSeq : (mState.nextSeq - 1u);
		if(target <= mState.completedSeq)
			return CUDA_SUCCESS;
		MetalCommandBatch& cur = mState.batches[mState.activeBatch];
		if(!cur.submitted &&
		   ((mState.hasPendingScatterOps() && mState.pendingScatterMaxSeq >= target) ||
		    (cur.cmdBuf != nil && !cur.empty && cur.endSeq >= target)))
			mState.flushActiveBatch(MetalBackendState::kSubmitQuery);
		mState.pollCompletedBatches();
		return (target <= mState.completedSeq) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
	}

	PxCUresult streamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int /*Flags*/) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode) return mLastResult;
		if(hStream && hEvent)
		{
			std::lock_guard<std::recursive_mutex> lock(mState.mutex);
			MetalStreamObj* s = reinterpret_cast<MetalStreamObj*>(hStream);
			MetalEventObj* ev = reinterpret_cast<MetalEventObj*>(hEvent);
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
		MetalStreamObj* s = reinterpret_cast<MetalStreamObj*>(hStream);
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
		MetalStreamObj* s = reinterpret_cast<MetalStreamObj*>(hStream);
		const uint64_t target = s ? s->lastSeq : (mState.nextSeq - 1u);
		if(!mState.waitSeq(target, MetalBackendState::kSubmitStreamSync))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult eventCreate(CUevent* phEvent, unsigned int Flags) PX_OVERRIDE PX_FINAL
	{
		if(!phEvent) return CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalEventObj* ev = new MetalEventObj();
		ev->flags = Flags;
		mState.events.push_back(ev);
		*phEvent = reinterpret_cast<CUevent>(ev);
		return CUDA_SUCCESS;
	}

	PxCUresult eventRecord(CUevent hEvent, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalEventObj* ev = reinterpret_cast<MetalEventObj*>(hEvent);
		MetalStreamObj* s = reinterpret_cast<MetalStreamObj*>(hStream);
		ev->seq = s ? s->lastSeq : (mState.nextSeq - 1u);
		return CUDA_SUCCESS;
	}

	PxCUresult eventQuery(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		mState.pollCompletedBatches();
		MetalEventObj* ev = reinterpret_cast<MetalEventObj*>(hEvent);
		if(ev->seq <= mState.completedSeq)
			return CUDA_SUCCESS;
		MetalCommandBatch& cur = mState.batches[mState.activeBatch];
		if(!cur.submitted &&
		   ((mState.hasPendingScatterOps() && mState.pendingScatterMaxSeq >= ev->seq) ||
		    (cur.cmdBuf != nil && !cur.empty && cur.endSeq >= ev->seq)))
			mState.flushActiveBatch(MetalBackendState::kSubmitQuery);
		mState.pollCompletedBatches();
		return (ev->seq <= mState.completedSeq) ? CUDA_SUCCESS : CUDA_ERROR_NOT_READY;
	}

	PxCUresult eventSynchronize(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent || mIsInAbortMode) return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalEventObj* ev = reinterpret_cast<MetalEventObj*>(hEvent);
		if(!mState.waitSeq(ev->seq, MetalBackendState::kSubmitEventSync))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		return mLastResult = CUDA_SUCCESS;
	}

	PxCUresult eventDestroy(CUevent hEvent) PX_OVERRIDE PX_FINAL
	{
		if(!hEvent) return CUDA_SUCCESS;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalEventObj* ev = reinterpret_cast<MetalEventObj*>(hEvent);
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

		MetalKernelFunc* kf = reinterpret_cast<MetalKernelFunc*>(f);
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		id<MTLBuffer> indirectBuf = nil;
		size_t indirectOff = 0;
		MetalAllocRecord* indRec = nullptr;
		size_t indDelta = 0;
		if(isIndirect)
		{
			if(!mState.resolveDevicePtr(indirectArgsPtr, indirectBuf, indirectOff, &indRec, &indDelta) ||
			   !indRec || (indirectOff & 3u) != 0u || indDelta + 12u > indRec->size)
				return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(mState.verbose)
		{
			if(blockDimX != kf->meta.wgX || blockDimY != kf->meta.wgY || blockDimZ != kf->meta.wgZ)
			{
				if(std::find(mState.warnedWorkgroupFuncs.begin(), mState.warnedWorkgroupFuncs.end(), kf) ==
				   mState.warnedWorkgroupFuncs.end())
				{
					mState.warnedWorkgroupFuncs.push_back(kf);
					std::fprintf(stderr, "[PXG_METAL_WARN] workgroup mismatch on %s: host=(%u,%u,%u) msl=(%u,%u,%u)\n",
						kf->name, blockDimX, blockDimY, blockDimZ, kf->meta.wgX, kf->meta.wgY, kf->meta.wgZ);
					std::fflush(stderr);
				}
			}
		}

		id<MTLComputePipelineState> pipe = mState.ensureKernelPipeline(kf);
		if(pipe == nil)
			return mLastResult = CUDA_ERROR_UNKNOWN;

		uint8_t paramBuf[512] = {};
		const uint32_t userCount = typedParams
			? static_cast<uint32_t>(typedBytes / sizeof(PxCudaKernelParam))
			: 64u;
		for(const PxgMetalParamDesc& p : kf->params)
		{
			if(uint32_t(p.offset) + p.size > sizeof(paramBuf))
				return mLastResult = CUDA_ERROR_INVALID_VALUE;
			switch(p.kind)
			{
			case PXG_METAL_PARAM_BLOCK_DIM_X:
			{
				const uint32_t v = blockDimX;
				std::memcpy(paramBuf + p.offset, &v, 4);
				break;
			}
			case PXG_METAL_PARAM_BLOCK_DIM_Y:
			{
				const uint32_t v = blockDimY;
				std::memcpy(paramBuf + p.offset, &v, 4);
				break;
			}
			case PXG_METAL_PARAM_GRID_DIM_X:
			{
				const uint32_t v = gridDimX;
				std::memcpy(paramBuf + p.offset, &v, 4);
				break;
			}
			case PXG_METAL_PARAM_GROUP_DIM_3:
			{
				// MSL uint3 is 16 bytes (16B aligned).
				const uint32_t v[4] = { blockDimX, blockDimY, blockDimZ, 0u };
				std::memcpy(paramBuf + p.offset, v, PxMin<size_t>(p.size, 16u));
				break;
			}
			case PXG_METAL_PARAM_USER:
			default:
			{
				if(p.userIndex >= userCount)
					return mLastResult = CUDA_ERROR_INVALID_VALUE;
				const void* src = typedParams ? typedParams[p.userIndex].data : rawParams[p.userIndex];
				if(!src)
					return mLastResult = CUDA_ERROR_INVALID_VALUE;
				if(p.flags & PXG_METAL_FLAG_BOOL)
				{
					const size_t hsz = typedParams ? typedParams[p.userIndex].size : 1u;
					uint32_t bval = 0;
					if(hsz >= 4)
						bval = (*reinterpret_cast<const uint32_t*>(src) != 0u) ? 1u : 0u;
					else
						bval = (*reinterpret_cast<const uint8_t*>(src) != 0u) ? 1u : 0u;
					if(p.size == 1u)
					{
						const uint8_t b1 = bval ? 1u : 0u;
						std::memcpy(paramBuf + p.offset, &b1, 1u);
					}
					else
					{
						std::memcpy(paramBuf + p.offset, &bval, PxMin<size_t>(p.size, 4u));
					}
				}
				else
				{
					const size_t csz = typedParams
						? PxMin<size_t>(typedParams[p.userIndex].size, p.size)
						: static_cast<size_t>(p.size);
					std::memcpy(paramBuf + p.offset, src, csz);
				}
				break;
			}
			}
		}

		const auto tEnc0 = mState.profile
			? std::chrono::steady_clock::now()
			: std::chrono::steady_clock::time_point{};
		if(mState.hasPendingScatterOps())
		{
			if(!mState.flushPendingScatterOps())
				return mLastResult = CUDA_ERROR_UNKNOWN;
		}
		id<MTLComputeCommandEncoder> enc = mState.ensureComputeEncoder();
		if(enc == nil)
			return mLastResult = CUDA_ERROR_UNKNOWN;

		MetalCommandBatch& b = mState.batches[mState.activeBatch];
		// Always barrier after prior compute/transfer writes (including between consecutive
		// indirect dispatches such as colored primal/dual sweeps).
		mState.emitComputeBarrierIfNeeded(enc);

		if(b.boundPipeline != pipe)
		{
			[enc setComputePipelineState:pipe];
			b.boundPipeline = pipe;
		}
		if(kf->meta.paramBytes > 0)
		{
			const size_t pcSize = alignUpPow2(kf->meta.paramBytes, 16u);
			[enc setBytes:paramBuf length:pcSize atIndex:kf->meta.entryBufIndex];
		}

		const MTLSize tgSize = MTLSizeMake(kf->meta.wgX, kf->meta.wgY, kf->meta.wgZ);
		const NSUInteger maxPipeThreads = kf->maxPipeThreads ? NSUInteger(kf->maxPipeThreads)
		                                                     : [pipe maxTotalThreadsPerThreadgroup];
		if(tgSize.width * tgSize.height * tgSize.depth > maxPipeThreads)
		{
			std::fprintf(stderr, "[PXG_METAL_TG_ERR] %s needs %zu threads/tg > pipeline max %zu\n",
				kf->name, size_t(tgSize.width * tgSize.height * tgSize.depth), size_t(maxPipeThreads));
			std::fflush(stderr);
			return mLastResult = CUDA_ERROR_INVALID_VALUE;
		}

		if(isIndirect)
		{
			[enc dispatchThreadgroupsWithIndirectBuffer:indirectBuf
			                       indirectBufferOffset:indirectOff
			                      threadsPerThreadgroup:tgSize];
		}
		else
		{
			[enc dispatchThreadgroups:MTLSizeMake(gridDimX, gridDimY, gridDimZ)
			    threadsPerThreadgroup:tgSize];
		}
		++mState.statDispatches;
		++b.dispatchesInBatch;
		const uint64_t wgCount = isIndirect ? 0ull : (uint64_t(gridDimX) * uint64_t(gridDimY) * uint64_t(gridDimZ));
		if(mState.profile)
		{
			mState.statEncodeMs += std::chrono::duration<double, std::milli>(
				std::chrono::steady_clock::now() - tEnc0).count();
			if(!mState.kernelProfile)
			{
				auto& ke = mState.kernelProf[kf->name];
				ke.calls += 1;
				ke.totalWorkgroups += wgCount;
			}
		}

		const uint64_t seq = mState.nextSeq++;
		{
			MetalBackendState::RecentDispatch& rd =
				mState.recentDispatches[mState.recentDispatchHead % MetalBackendState::kRecentDispatchCap];
			rd.name = kf->name;
			rd.seq = seq;
			rd.grid[0] = gridDimX; rd.grid[1] = gridDimY; rd.grid[2] = gridDimZ;
			rd.block[0] = blockDimX; rd.block[1] = blockDimY; rd.block[2] = blockDimZ;
			rd.paramBytes = PxMin<uint32_t>(kf->meta.paramBytes, uint32_t(sizeof(rd.params)));
			if(rd.paramBytes > 0)
				std::memcpy(rd.params, paramBuf, rd.paramBytes);
			++mState.recentDispatchHead;
		}
		b.empty = false;
		b.endSeq = seq;
		if(hStream)
			reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
		mState.dirtyComputeWrite = true;

		if(mState.kernelProfile)
		{
			uint64_t actualWgs = wgCount;
			if(isIndirect && indRec)
			{
				// Ensure prior kernel writing indirectArgs has completed so CPU read is exact.
				const uint32_t* ind = reinterpret_cast<const uint32_t*>(indRec->cpuPtr + indDelta);
				actualWgs = uint64_t(ind[0]) * uint64_t(ind[1]) * uint64_t(ind[2]);
			}
			if(actualWgs == 0ull)
			{
				auto& ke = mState.kernelProf[std::string(kf->name) + " (empty_ind)"];
				ke.calls += 1;
			}
			else
			{
				mState.pendingProfKernel = kf->name;
				mState.pendingProfWorkgroups = actualWgs;
				if(!mState.waitSeq(seq))
					return mLastResult = CUDA_ERROR_UNKNOWN;
			}
		}
		else if(mLaunchSynchronous || mState.syncEach)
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

	PxCUresult stageIndirectDispatchArgs(CUdeviceptr /*argsDevicePtr*/, size_t /*bytes*/, CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode)
			return mLastResult;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		MetalCommandBatch& b = mState.batches[mState.activeBatch];
		if(mState.hasPendingScatterOps())
		{
			if(!mState.flushPendingScatterOps())
				return mLastResult = CUDA_ERROR_UNKNOWN;
		}
		if(!b.submitted && b.computeEnc != nil && (mState.dirtyComputeWrite || mState.dirtyTransferWrite))
		{
			// Metal memoryBarrierWithScope:MTLBarrierScopeBuffers fences shader memory only,
			// NOT the GPU command processor's indirect dispatch argument fetch. Ending the
			// active compute encoder (within the same command buffer, zero commit) guarantees
			// indirect dispatch args written by prior compute shaders are visible to hardware.
			mState.endActiveEncoders(b);
		}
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

	// ---- In-Encoder UMA Transfer Helpers (Zero Compute <-> Blit Encoder Breaks) ----

	bool encodeInEncoderCopy(uint64_t srcGpuAddr, uint64_t dstGpuAddr, size_t byteCount,
		CUstream hStream, bool srcWrittenByGpu)
	{
		if(byteCount == 0 || byteCount > size_t(0xFFFFFFFFu))
			return false;

		// Coalesce consecutive disjoint small DtoD / pinned UMA copies into 1 parallel scatter dispatch!
		const bool canBatch = (!mLaunchSynchronous && !mState.syncEach && !mState.kernelProfile &&
			mState.scatterDevCopyPipe != nil && byteCount <= MetalBackendState::kMaxScatterDevCopyBytes);
		if(canBatch)
		{
			const bool conflict =
				mState.pendingScatterDevCopies.size() >= MetalBackendState::kMaxScatterOps ||
				(srcWrittenByGpu && mState.rangeOverlapsPendingScatter(srcGpuAddr, srcGpuAddr + byteCount)) ||
				mState.rangeOverlapsPendingScatter(dstGpuAddr, dstGpuAddr + byteCount) ||
				mState.rangeOverlapsPendingScatterReads(dstGpuAddr, dstGpuAddr + byteCount);
			if(conflict)
			{
				if(!mState.flushPendingScatterOps())
					return false;
			}
			mState.pendingScatterDevCopies.push_back({ dstGpuAddr, srcGpuAddr, static_cast<uint32_t>(byteCount), 0u });
			mState.pendingScatterWrites.push_back({ dstGpuAddr, dstGpuAddr + byteCount });
			if(srcWrittenByGpu)
				mState.pendingScatterReads.push_back({ srcGpuAddr, srcGpuAddr + byteCount });
			const uint64_t seq = mState.nextSeq++;
			if(seq > mState.pendingScatterMaxSeq)
				mState.pendingScatterMaxSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			++mState.statInEncCopies;
			return true;
		}

		if(mState.hasPendingScatterOps() && !mState.flushPendingScatterOps())
			return false;

		id<MTLComputeCommandEncoder> enc = mState.ensureComputeEncoder();
		if(enc == nil)
			return false;
		mState.emitTransferBarrierIfNeeded(
			enc,
			srcWrittenByGpu ? srcGpuAddr : 0ull,
			srcWrittenByGpu ? (srcGpuAddr + byteCount) : 0ull,
			dstGpuAddr,
			dstGpuAddr + byteCount);

		MetalCommandBatch& b = mState.batches[mState.activeBatch];
		const bool aligned16 = (((srcGpuAddr | dstGpuAddr | byteCount) & 15u) == 0u) && (byteCount >= 64u);
		const bool aligned4 = (((srcGpuAddr | dstGpuAddr | byteCount) & 3u) == 0u);
		id<MTLComputePipelineState> pipe = nil;
		uint32_t elems = 0u;
		if(aligned16 && mState.copy128Pipe != nil)
		{
			pipe = mState.copy128Pipe;
			elems = static_cast<uint32_t>(byteCount >> 4u);
		}
		else if(aligned4 && mState.copy32Pipe != nil)
		{
			pipe = mState.copy32Pipe;
			elems = static_cast<uint32_t>(byteCount >> 2u);
		}
		else if(mState.copyBytesPipe != nil)
		{
			pipe = mState.copyBytesPipe;
			elems = static_cast<uint32_t>(byteCount);
		}
		else
		{
			return false;
		}

		if(b.boundPipeline != pipe)
		{
			[enc setComputePipelineState:pipe];
			b.boundPipeline = pipe;
		}
		PxgMetalCopyParamsHost cp = { dstGpuAddr, srcGpuAddr, elems, 0u };
		[enc setBytes:&cp length:sizeof(cp) atIndex:0];
		const uint32_t tgW = 256u;
		const uint32_t gridW = (elems + tgW - 1u) / tgW;
		[enc dispatchThreadgroups:MTLSizeMake(gridW, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
		++mState.statDispatches;
		++b.dispatchesInBatch;
		++mState.statInEncCopies;
		if(mState.profile && !mState.kernelProfile)
		{
			auto& ke = mState.kernelProf["__pxg_metal_copy_inenc"];
			ke.calls += 1;
			ke.totalWorkgroups += gridW;
		}

		const uint64_t seq = mState.nextSeq++;
		b.empty = false;
		b.endSeq = seq;
		if(hStream)
			reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
		mState.pendingTransferWrites.push_back({ dstGpuAddr, dstGpuAddr + byteCount });
		if(srcWrittenByGpu)
			mState.pendingTransferReads.push_back({ srcGpuAddr, srcGpuAddr + byteCount });
		mState.dirtyTransferWrite = true;
		if(mState.kernelProfile)
		{
			mState.pendingProfKernel = "__pxg_metal_copy_inenc";
			mState.pendingProfWorkgroups = gridW;
			if(!mState.waitSeq(seq))
				return false;
		}
		else if(mLaunchSynchronous && !mState.waitSeq(seq))
			return false;
		return true;
	}

	bool encodeInEncoderInlineCopy(const void* srcHost, uint64_t dstGpuAddr, size_t byteCount, CUstream hStream)
	{
		if(byteCount > MetalBackendState::kInlineCopyMaxBytes || mState.copyInlinePipe == nil)
			return false;

		// Coalesce consecutive disjoint small HtoD descriptor/header uploads into 1 parallel scatter dispatch!
		const bool canBatch = (!mLaunchSynchronous && !mState.syncEach && !mState.kernelProfile &&
			mState.scatterCopyPipe != nil && byteCount <= 1024u);
		if(canBatch)
		{
			size_t srcOff = alignUpPow2(mState.pendingScatterPayload.size(), 4u);
			const bool conflict =
				mState.pendingScatterCopies.size() >= MetalBackendState::kMaxScatterOps ||
				(srcOff + byteCount) > MetalBackendState::kMaxScatterPayloadBytes ||
				mState.rangeOverlapsPendingScatter(dstGpuAddr, dstGpuAddr + byteCount) ||
				mState.rangeOverlapsPendingScatterReads(dstGpuAddr, dstGpuAddr + byteCount);
			if(conflict)
			{
				if(!mState.flushPendingScatterOps())
					return false;
				srcOff = 0u;
			}
			mState.pendingScatterPayload.resize(srcOff + byteCount, 0u);
			std::memcpy(mState.pendingScatterPayload.data() + srcOff, srcHost, byteCount);
			mState.pendingScatterCopies.push_back({ dstGpuAddr, static_cast<uint32_t>(srcOff), static_cast<uint32_t>(byteCount) });
			mState.pendingScatterWrites.push_back({ dstGpuAddr, dstGpuAddr + byteCount });
			const uint64_t seq = mState.nextSeq++;
			if(seq > mState.pendingScatterMaxSeq)
				mState.pendingScatterMaxSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			++mState.statInlineCopies;
			mState.statStagedUploadBytes += byteCount;
			return true;
		}

		if(mState.hasPendingScatterOps() && !mState.flushPendingScatterOps())
			return false;

		id<MTLComputeCommandEncoder> enc = mState.ensureComputeEncoder();
		if(enc == nil)
			return false;
		mState.emitTransferBarrierIfNeeded(enc, 0ull, 0ull, dstGpuAddr, dstGpuAddr + byteCount);

		MetalCommandBatch& b = mState.batches[mState.activeBatch];
		if(b.boundPipeline != mState.copyInlinePipe)
		{
			[enc setComputePipelineState:mState.copyInlinePipe];
			b.boundPipeline = mState.copyInlinePipe;
		}
		const bool aligned4 = (((dstGpuAddr | byteCount) & 3u) == 0u);
		const uint32_t countU32 = static_cast<uint32_t>(byteCount);
		const uint32_t workItems = aligned4 ? (countU32 >> 2u) : countU32;
		PxgMetalInlineCopyParamsHost ip = { dstGpuAddr, countU32, aligned4 ? 1u : 0u };
		[enc setBytes:&ip length:sizeof(ip) atIndex:0];
		[enc setBytes:srcHost length:byteCount atIndex:1];
		const uint32_t tgW = PxMin<uint32_t>(256u, PxMax<uint32_t>(32u, static_cast<uint32_t>(alignUpPow2(workItems, 32u))));
		const uint32_t gridW = (workItems + tgW - 1u) / tgW;
		[enc dispatchThreadgroups:MTLSizeMake(gridW, 1u, 1u)
		    threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
		++mState.statDispatches;
		++b.dispatchesInBatch;
		++mState.statInlineCopies;
		mState.statStagedUploadBytes += byteCount;
		if(mState.profile && !mState.kernelProfile)
		{
			auto& ke = mState.kernelProf["__pxg_metal_copy_inline"];
			ke.calls += 1;
			ke.totalWorkgroups += gridW;
		}

		const uint64_t seq = mState.nextSeq++;
		b.empty = false;
		b.endSeq = seq;
		if(hStream)
			reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
		mState.pendingTransferWrites.push_back({ dstGpuAddr, dstGpuAddr + byteCount });
		mState.dirtyTransferWrite = true;
		if(mState.kernelProfile)
		{
			mState.pendingProfKernel = "__pxg_metal_copy_inline";
			mState.pendingProfWorkgroups = gridW;
			if(!mState.waitSeq(seq))
				return false;
		}
		else if(mLaunchSynchronous && !mState.waitSeq(seq))
			return false;
		return true;
	}

	// ---- UMA Zero-Copy Transfers ----

	PxCUresult memcpyDtoH(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstHost || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		id<MTLBuffer> srcBuf = nil;
		size_t srcOff = 0, srcDelta = 0;
		MetalAllocRecord* srcRec = nullptr;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff, &srcRec, &srcDelta) || !srcRec ||
		   ByteCount > srcRec->size || srcDelta > srcRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;

		const uint8_t* srcCpu = srcRec->cpuPtr + srcDelta;
		if(dstHost == srcCpu)
			++mState.statUmaAliasNoOps;
		else
		{
			std::memcpy(dstHost, srcCpu, ByteCount);
			mState.statUmaZeroCopyDtoHBytes += ByteCount;
		}
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoHAsync(void* dstHost, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstHost || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		id<MTLBuffer> srcBuf = nil;
		size_t srcOff = 0, srcDelta = 0;
		MetalAllocRecord* srcRec = nullptr;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff, &srcRec, &srcDelta) || !srcRec ||
		   ByteCount > srcRec->size || srcDelta > srcRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		const uint8_t* srcCpu = srcRec->cpuPtr + srcDelta;
		const bool isRegistered = mState.isRegisteredHostRange(dstHost, ByteCount);

		// Fast path 1: GPU idle -> direct unified-memory read, zero blit, zero staging!
		if(mState.isGpuIdle())
		{
			if(dstHost == srcCpu)
				++mState.statUmaAliasNoOps;
			else
			{
				std::memcpy(dstHost, srcCpu, ByteCount);
				mState.statUmaZeroCopyDtoHBytes += ByteCount;
			}
			return CUDA_SUCCESS;
		}

		// Fast path 2: pageable/unregistered host destination (CUDA semantics: completes
		// before returning) -> wait for GPU then read directly from UMA buffer, zero staging/blit!
		if(!isRegistered)
		{
			if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			if(dstHost == srcCpu)
				++mState.statUmaAliasNoOps;
			else
			{
				std::memcpy(dstHost, srcCpu, ByteCount);
				mState.statUmaZeroCopyDtoHBytes += ByteCount;
			}
			return CUDA_SUCCESS;
		}

		// Fast path 3: aliasing UMA memory (dstHost already IS srcDevice)
		if(dstHost == srcCpu)
		{
			++mState.statUmaAliasNoOps;
			return CUDA_SUCCESS;
		}

		// Fast path 4: registered pinned UMA destination while GPU is busy -> keep everything
		// inside the active MTLComputeCommandEncoder via in-encoder UMA copy (ZERO blit break,
		// ZERO useResources: re-bind, ZERO intermediate staging buffer, arbitrary byte alignment!).
		CUdeviceptr dstDevAddr = 0;
		id<MTLBuffer> dstBuf = nil;
		size_t dstOff = 0, dstDelta = 0;
		MetalAllocRecord* dstRec = nullptr;
		const bool canDirectUma = mState.resolveHostPtr(dstHost, dstDevAddr) &&
			mState.resolveDevicePtr(dstDevAddr, dstBuf, dstOff, &dstRec, &dstDelta) && dstRec &&
			ByteCount <= dstRec->size && dstDelta <= dstRec->size - ByteCount;

		if(canDirectUma)
		{
			if(encodeInEncoderCopy(static_cast<uint64_t>(srcDevice), static_cast<uint64_t>(dstDevAddr),
				ByteCount, hStream, true))
			{
				mState.statDirectBlitBytes += ByteCount;
				return CUDA_SUCCESS;
			}
			// Fallback to blit encoder only if utility pipelines failed to compile.
			if(mState.hasUnifiedMemory || ((srcOff | dstOff | ByteCount) & 3u) == 0u)
			{
				id<MTLBlitCommandEncoder> blit = mState.ensureBlitEncoder();
				if(blit == nil)
					return mLastResult = CUDA_ERROR_UNKNOWN;
				[blit copyFromBuffer:srcBuf sourceOffset:srcOff toBuffer:dstBuf destinationOffset:dstOff size:ByteCount];
				mState.statDirectBlitBytes += ByteCount;

				MetalCommandBatch& b = mState.batches[mState.activeBatch];
				const uint64_t seq = mState.nextSeq++;
				b.empty = false;
				b.endSeq = seq;
				if(hStream)
					reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
				mState.dirtyTransferWrite = true;
				if(mLaunchSynchronous && !mState.waitSeq(seq))
					return mLastResult = CUDA_ERROR_UNKNOWN;
				return CUDA_SUCCESS;
			}
		}

		// Fallback for sub-4B unaligned pinned readback on discrete/Intel Mac: wait + direct UMA memcpy.
		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		std::memcpy(dstHost, srcCpu, ByteCount);
		mState.statUmaZeroCopyDtoHBytes += ByteCount;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyHtoD(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcHost) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		id<MTLBuffer> dstBuf = nil;
		size_t dstOff = 0, dstDelta = 0;
		MetalAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec, &dstDelta) || !dstRec ||
		   ByteCount > dstRec->size || dstDelta > dstRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;

		uint8_t* dstCpu = dstRec->cpuPtr + dstDelta;
		if(dstCpu == srcHost)
			++mState.statUmaAliasNoOps;
		else
		{
			std::memcpy(dstCpu, srcHost, ByteCount);
			mState.statUmaZeroCopyHtoDBytes += ByteCount;
		}
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyHtoDAsync(CUdeviceptr dstDevice, const void* srcHost, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcHost) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		std::lock_guard<std::recursive_mutex> lock(mState.mutex);

		id<MTLBuffer> dstBuf = nil;
		size_t dstOff = 0, dstDelta = 0;
		MetalAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec, &dstDelta) || !dstRec ||
		   ByteCount > dstRec->size || dstDelta > dstRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		uint8_t* dstCpu = dstRec->cpuPtr + dstDelta;

		// Fast path 1: Aliasing UMA memory
		if(dstCpu == srcHost)
		{
			++mState.statUmaAliasNoOps;
			return CUDA_SUCCESS;
		}

		// Fast path 2: GPU idle -> direct CPU write into unified memory (0 staging, 0 blit, 0 submit!)
		if(mState.isGpuIdle())
		{
			std::memcpy(dstCpu, srcHost, ByteCount);
			mState.statUmaZeroCopyHtoDBytes += ByteCount;
			return CUDA_SUCCESS;
		}

		// Fast path 3: GPU busy + small upload (<= 3840B, covers ~95% of PhysX descriptor &
		// table uploads) -> inline setBytes: inside the active MTLComputeCommandEncoder!
		// Zero upload-ring allocation, zero blit encoder break, zero useResources: re-bind.
		if(ByteCount <= MetalBackendState::kInlineCopyMaxBytes &&
		   encodeInEncoderInlineCopy(srcHost, static_cast<uint64_t>(dstDevice), ByteCount, hStream))
		{
			return CUDA_SUCCESS;
		}

		// Fast path 4: GPU busy + large registered pinned UMA source -> direct in-encoder GPU
		// copy from pinned slab to dstDevice with ZERO intermediate staging and ZERO blit break!
		if(mState.isRegisteredHostRange(srcHost, ByteCount))
		{
			CUdeviceptr srcDevAddr = 0;
			id<MTLBuffer> srcBuf = nil;
			size_t srcOff = 0, srcDelta = 0;
			MetalAllocRecord* srcRec = nullptr;
			if(mState.resolveHostPtr(srcHost, srcDevAddr) &&
			   mState.resolveDevicePtr(srcDevAddr, srcBuf, srcOff, &srcRec, &srcDelta) && srcRec &&
			   ByteCount <= srcRec->size && srcDelta <= srcRec->size - ByteCount)
			{
				if(encodeInEncoderCopy(static_cast<uint64_t>(srcDevAddr), static_cast<uint64_t>(dstDevice),
					ByteCount, hStream, true))
				{
					mState.statDirectBlitBytes += ByteCount;
					return CUDA_SUCCESS;
				}
			}
		}

		// Path 5: GPU busy + large pageable host source -> copy into per-batch UMA upload ring
		// and execute in-encoder UMA copy (ZERO Compute <-> Blit encoder break!).
		if(mState.ensureComputeEncoder() != nil)
		{
			id<MTLBuffer> upBuf = nil;
			size_t upOff = 0;
			uint64_t upGpuAddr = 0;
			void* upMapped = nullptr;
			if(!mState.allocUploadChunk(ByteCount, upBuf, upOff, upGpuAddr, upMapped))
				return mLastResult = CUDA_ERROR_OUT_OF_MEMORY;
			std::memcpy(upMapped, srcHost, ByteCount);

			if(upGpuAddr != 0 &&
			   encodeInEncoderCopy(upGpuAddr, static_cast<uint64_t>(dstDevice), ByteCount, hStream, false))
			{
				mState.statStagedUploadBytes += ByteCount;
				return CUDA_SUCCESS;
			}
			// Fallback to blit only if utility copy kernels were unavailable.
			if(mState.hasUnifiedMemory || ((dstOff | ByteCount) & 3u) == 0u)
			{
				id<MTLBlitCommandEncoder> blit = mState.ensureBlitEncoder();
				if(blit == nil)
					return mLastResult = CUDA_ERROR_UNKNOWN;
				[blit copyFromBuffer:upBuf sourceOffset:upOff toBuffer:dstBuf destinationOffset:dstOff size:ByteCount];
				mState.statStagedUploadBytes += ByteCount;

				MetalCommandBatch& b = mState.batches[mState.activeBatch];
				const uint64_t seq = mState.nextSeq++;
				b.empty = false;
				b.endSeq = seq;
				if(hStream)
					reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
				mState.dirtyTransferWrite = true;
				if(mLaunchSynchronous && !mState.waitSeq(seq))
					return mLastResult = CUDA_ERROR_UNKNOWN;
				return CUDA_SUCCESS;
			}
		}

		// Unaligned fallback on Intel Mac: wait + direct UMA memcpy.
		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		std::memcpy(dstCpu, srcHost, ByteCount);
		mState.statUmaZeroCopyHtoDBytes += ByteCount;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoDAsync(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		if(dstDevice == srcDevice) return CUDA_SUCCESS;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		id<MTLBuffer> srcBuf = nil, dstBuf = nil;
		size_t srcOff = 0, dstOff = 0, srcDelta = 0, dstDelta = 0;
		MetalAllocRecord* srcRec = nullptr;
		MetalAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff, &srcRec, &srcDelta) || !srcRec ||
		   !mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec, &dstDelta) || !dstRec ||
		   ByteCount > srcRec->size || srcDelta > srcRec->size - ByteCount ||
		   ByteCount > dstRec->size || dstDelta > dstRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		// Fast path: GPU idle -> direct CPU memmove in unified RAM (zero command buffer!)
		if(mState.isGpuIdle())
		{
			std::memmove(dstRec->cpuPtr + dstDelta, srcRec->cpuPtr + srcDelta, ByteCount);
			mState.statUmaZeroCopyDtoDBytes += ByteCount;
			return CUDA_SUCCESS;
		}

		// Non-overlapping busy-GPU DtoD -> keep inside active MTLComputeCommandEncoder (ZERO blit break!).
		const uint64_t sAddr = static_cast<uint64_t>(srcDevice);
		const uint64_t dAddr = static_cast<uint64_t>(dstDevice);
		const bool overlaps = (dAddr < sAddr + ByteCount) && (sAddr < dAddr + ByteCount);
		if(!overlaps && encodeInEncoderCopy(sAddr, dAddr, ByteCount, hStream, true))
		{
			mState.statDirectBlitBytes += ByteCount;
			return CUDA_SUCCESS;
		}

		if(!overlaps && (mState.hasUnifiedMemory || ((srcOff | dstOff | ByteCount) & 3u) == 0u))
		{
			id<MTLBlitCommandEncoder> blit = mState.ensureBlitEncoder();
			if(blit == nil)
				return mLastResult = CUDA_ERROR_UNKNOWN;
			[blit copyFromBuffer:srcBuf sourceOffset:srcOff toBuffer:dstBuf destinationOffset:dstOff size:ByteCount];
			mState.statDirectBlitBytes += ByteCount;

			MetalCommandBatch& b = mState.batches[mState.activeBatch];
			const uint64_t seq = mState.nextSeq++;
			b.empty = false;
			b.endSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			mState.dirtyTransferWrite = true;
			if(mLaunchSynchronous && !mState.waitSeq(seq))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			return CUDA_SUCCESS;
		}

		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		std::memmove(dstRec->cpuPtr + dstDelta, srcRec->cpuPtr + srcDelta, ByteCount);
		mState.statUmaZeroCopyDtoDBytes += ByteCount;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyDtoD(CUdeviceptr dstDevice, CUdeviceptr srcDevice, size_t ByteCount) PX_OVERRIDE PX_FINAL
	{
		if(mIsInAbortMode || ByteCount == 0) return mLastResult;
		if(!dstDevice || !srcDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;
		if(dstDevice == srcDevice) return CUDA_SUCCESS;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		id<MTLBuffer> srcBuf = nil, dstBuf = nil;
		size_t srcOff = 0, dstOff = 0, srcDelta = 0, dstDelta = 0;
		MetalAllocRecord* srcRec = nullptr;
		MetalAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(srcDevice, srcBuf, srcOff, &srcRec, &srcDelta) || !srcRec ||
		   !mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec, &dstDelta) || !dstRec ||
		   ByteCount > srcRec->size || srcDelta > srcRec->size - ByteCount ||
		   ByteCount > dstRec->size || dstDelta > dstRec->size - ByteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		if(!mState.waitAll(MetalBackendState::kSubmitMemcpy))
			return mLastResult = CUDA_ERROR_UNKNOWN;
		std::memmove(dstRec->cpuPtr + dstDelta, srcRec->cpuPtr + srcDelta, ByteCount);
		mState.statUmaZeroCopyDtoDBytes += ByteCount;
		return CUDA_SUCCESS;
	}

	PxCUresult memcpyPeerAsync(CUdeviceptr /*dstDevice*/, CUcontext /*dstContext*/,
		CUdeviceptr /*srcDevice*/, CUcontext /*srcContext*/, size_t /*ByteCount*/, CUstream /*hStream*/) PX_OVERRIDE PX_FINAL
	{
		return CUDA_ERROR_INVALID_VALUE;
	}

	PxCUresult memsetImpl(CUdeviceptr dstDevice, uint32_t pattern32, uint8_t fillByte,
		size_t byteCount, CUstream hStream, bool isUniformByte, bool is16Bit, bool synchronous)
	{
		if(mIsInAbortMode || byteCount == 0) return mLastResult;
		if(!dstDevice) return mLastResult = CUDA_ERROR_INVALID_VALUE;

		std::lock_guard<std::recursive_mutex> lock(mState.mutex);
		id<MTLBuffer> dstBuf = nil;
		size_t dstOff = 0, dstDelta = 0;
		MetalAllocRecord* dstRec = nullptr;
		if(!mState.resolveDevicePtr(dstDevice, dstBuf, dstOff, &dstRec, &dstDelta) || !dstRec ||
		   byteCount > dstRec->size || dstDelta > dstRec->size - byteCount)
			return mLastResult = CUDA_ERROR_INVALID_VALUE;

		auto cpuFill = [&]() {
			uint8_t* dstCpu = dstRec->cpuPtr + dstDelta;
			if(isUniformByte)
			{
				std::memset(dstCpu, fillByte, byteCount);
			}
			else if(is16Bit)
			{
				uint16_t* p16 = reinterpret_cast<uint16_t*>(dstCpu);
				const uint16_t pat16 = static_cast<uint16_t>(pattern32 & 0xFFFFu);
				const size_t n = byteCount / 2u;
				for(size_t i = 0; i < n; ++i)
					p16[i] = pat16;
			}
			else
			{
				uint32_t* p32 = reinterpret_cast<uint32_t*>(dstCpu);
				const size_t n = byteCount / 4u;
				for(size_t i = 0; i < n; ++i)
					p32[i] = pattern32;
			}
			mState.statUmaZeroCopyMemsetBytes += byteCount;
		};

		// Synchronous or GPU idle -> direct CPU fill in unified RAM (zero encoder/submit!)
		if(synchronous || mState.isGpuIdle())
		{
			if(synchronous && !mState.waitAll())
				return mLastResult = CUDA_ERROR_UNKNOWN;
			cpuFill();
			return CUDA_SUCCESS;
		}

		// GPU busy -> keep BOTH 4B-aligned and byte-granular fills inside the active
		// MTLComputeCommandEncoder with disjoint-transfer barrier elision (ZERO blit breaks!).
		const bool aligned4 = ((dstOff | byteCount) & 3u) == 0u;
		if(aligned4 && mState.fillPipe != nil && (isUniformByte || !is16Bit))
		{
			const uint64_t dAddr = static_cast<uint64_t>(dstDevice);
			// Coalesce consecutive disjoint small 32-bit fills into 1 parallel scatter dispatch!
			const bool canBatch = (!mLaunchSynchronous && !mState.syncEach && !mState.kernelProfile &&
				mState.scatterFillPipe != nil && byteCount <= MetalBackendState::kMaxScatterFillBytes);
			if(canBatch)
			{
				const bool conflict =
					mState.pendingScatterFills.size() >= MetalBackendState::kMaxScatterOps ||
					mState.rangeOverlapsPendingScatter(dAddr, dAddr + byteCount) ||
					mState.rangeOverlapsPendingScatterReads(dAddr, dAddr + byteCount);
				if(conflict)
				{
					if(!mState.flushPendingScatterOps())
						return mLastResult = CUDA_ERROR_UNKNOWN;
				}
				mState.pendingScatterFills.push_back({ dAddr, pattern32, static_cast<uint32_t>(byteCount / 4u) });
				mState.pendingScatterWrites.push_back({ dAddr, dAddr + byteCount });
				const uint64_t seq = mState.nextSeq++;
				if(seq > mState.pendingScatterMaxSeq)
					mState.pendingScatterMaxSeq = seq;
				if(hStream)
					reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
				++mState.statInEncFills;
				return CUDA_SUCCESS;
			}

			if(mState.hasPendingScatterOps() && !mState.flushPendingScatterOps())
				return mLastResult = CUDA_ERROR_UNKNOWN;
			id<MTLComputeCommandEncoder> enc = mState.ensureComputeEncoder();
			if(enc == nil)
				return mLastResult = CUDA_ERROR_UNKNOWN;
			mState.emitTransferBarrierIfNeeded(enc, 0ull, 0ull, dAddr, dAddr + byteCount);
			MetalCommandBatch& b = mState.batches[mState.activeBatch];
			if(b.boundPipeline != mState.fillPipe)
			{
				[enc setComputePipelineState:mState.fillPipe];
				b.boundPipeline = mState.fillPipe;
			}
			const uint32_t countU32 = static_cast<uint32_t>(byteCount / 4u);
			PxgMetalFillParamsHost fp = { dAddr, pattern32, countU32, 0u };
			[enc setBytes:&fp length:sizeof(fp) atIndex:0];
			const uint32_t tgW = 256u;
			const uint32_t gridW = (countU32 + tgW - 1u) / tgW;
			[enc dispatchThreadgroups:MTLSizeMake(gridW, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
			++mState.statDispatches;
			++b.dispatchesInBatch;
			++mState.statInEncFills;
			if(mState.profile && !mState.kernelProfile)
			{
				auto& ke = mState.kernelProf["__pxg_metal_fill_u32"];
				ke.calls += 1;
				ke.totalWorkgroups += gridW;
			}

			const uint64_t seq = mState.nextSeq++;
			b.empty = false;
			b.endSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			mState.pendingTransferWrites.push_back({ dAddr, dAddr + byteCount });
			mState.dirtyTransferWrite = true;
			if(mState.kernelProfile)
			{
				mState.pendingProfKernel = "__pxg_metal_fill_u32";
				mState.pendingProfWorkgroups = gridW;
				if(!mState.waitSeq(seq))
					return mLastResult = CUDA_ERROR_UNKNOWN;
			}
			else if(mLaunchSynchronous && !mState.waitSeq(seq))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			return CUDA_SUCCESS;
		}

		if(isUniformByte && mState.fill8Pipe != nil)
		{
			if(mState.hasPendingScatterOps() && !mState.flushPendingScatterOps())
				return mLastResult = CUDA_ERROR_UNKNOWN;
			id<MTLComputeCommandEncoder> enc = mState.ensureComputeEncoder();
			if(enc == nil)
				return mLastResult = CUDA_ERROR_UNKNOWN;
			const uint64_t dAddr = static_cast<uint64_t>(dstDevice);
			mState.emitTransferBarrierIfNeeded(enc, 0ull, 0ull, dAddr, dAddr + byteCount);
			MetalCommandBatch& b = mState.batches[mState.activeBatch];
			if(b.boundPipeline != mState.fill8Pipe)
			{
				[enc setComputePipelineState:mState.fill8Pipe];
				b.boundPipeline = mState.fill8Pipe;
			}
			const uint32_t countU8 = static_cast<uint32_t>(byteCount);
			PxgMetalFillParamsHost fp = { dAddr, static_cast<uint32_t>(fillByte), countU8, 0u };
			[enc setBytes:&fp length:sizeof(fp) atIndex:0];
			const uint32_t tgW = 256u;
			const uint32_t gridW = (countU8 + tgW - 1u) / tgW;
			[enc dispatchThreadgroups:MTLSizeMake(gridW, 1u, 1u)
			    threadsPerThreadgroup:MTLSizeMake(tgW, 1u, 1u)];
			++mState.statDispatches;
			++b.dispatchesInBatch;
			++mState.statInEncFills;
			if(mState.profile && !mState.kernelProfile)
			{
				auto& ke = mState.kernelProf["__pxg_metal_fill_u8"];
				ke.calls += 1;
				ke.totalWorkgroups += gridW;
			}

			const uint64_t seq = mState.nextSeq++;
			b.empty = false;
			b.endSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			mState.pendingTransferWrites.push_back({ dAddr, dAddr + byteCount });
			mState.dirtyTransferWrite = true;
			if(mState.kernelProfile)
			{
				mState.pendingProfKernel = "__pxg_metal_fill_u8";
				mState.pendingProfWorkgroups = gridW;
				if(!mState.waitSeq(seq))
					return mLastResult = CUDA_ERROR_UNKNOWN;
			}
			else if(mLaunchSynchronous && !mState.waitSeq(seq))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			return CUDA_SUCCESS;
		}

		// Fallback to Metal blit fillBuffer only if utility fill pipelines failed to compile.
		if(isUniformByte && (mState.hasUnifiedMemory || aligned4))
		{
			id<MTLBlitCommandEncoder> blit = mState.ensureBlitEncoder();
			if(blit == nil)
				return mLastResult = CUDA_ERROR_UNKNOWN;
			[blit fillBuffer:dstBuf range:NSMakeRange(dstOff, byteCount) value:fillByte];

			MetalCommandBatch& b = mState.batches[mState.activeBatch];
			const uint64_t seq = mState.nextSeq++;
			b.empty = false;
			b.endSeq = seq;
			if(hStream)
				reinterpret_cast<MetalStreamObj*>(hStream)->lastSeq = seq;
			mState.dirtyTransferWrite = true;
			if(mLaunchSynchronous && !mState.waitSeq(seq))
				return mLastResult = CUDA_ERROR_UNKNOWN;
			return CUDA_SUCCESS;
		}

		// Unaligned fallback: wait + direct UMA fill.
		if(!mState.waitAll())
			return mLastResult = CUDA_ERROR_UNKNOWN;
		cpuFill();
		return CUDA_SUCCESS;
	}

	PxCUresult memsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		const uint8_t b0 = static_cast<uint8_t>(ui & 0xFFu);
		const bool uniformByte = (ui == (uint32_t(b0) * 0x01010101u));
		return memsetImpl(dstDevice, ui, b0, N * 4u, hStream, uniformByte, false, false);
	}

	PxCUresult memsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N, CUstream hStream) PX_OVERRIDE PX_FINAL
	{
		const uint32_t pat = uint32_t(uc) * 0x01010101u;
		return memsetImpl(dstDevice, pat, uc, N, hStream, true, false, false);
	}

	PxCUresult memsetD32(CUdeviceptr dstDevice, unsigned int ui, size_t N) PX_OVERRIDE PX_FINAL
	{
		const uint8_t b0 = static_cast<uint8_t>(ui & 0xFFu);
		const bool uniformByte = (ui == (uint32_t(b0) * 0x01010101u));
		return memsetImpl(dstDevice, ui, b0, N * 4u, nullptr, uniformByte, false, true);
	}

	PxCUresult memsetD16(CUdeviceptr dstDevice, unsigned short uh, size_t N) PX_OVERRIDE PX_FINAL
	{
		const uint8_t b0 = static_cast<uint8_t>(uh & 0xFFu);
		const bool uniformByte = (uh == static_cast<uint16_t>((uint16_t(b0) << 8) | b0));
		const uint32_t pat = uint32_t(uh) | (uint32_t(uh) << 16);
		return memsetImpl(dstDevice, pat, b0, N * 2u, nullptr, uniformByte, true, true);
	}

	PxCUresult memsetD8(CUdeviceptr dstDevice, unsigned char uc, size_t N) PX_OVERRIDE PX_FINAL
	{
		const uint32_t pat = uint32_t(uc) * 0x01010101u;
		return memsetImpl(dstDevice, pat, uc, N, nullptr, true, false, true);
	}

	PxCUresult getLastError() PX_OVERRIDE PX_FINAL
	{
		return mIsInAbortMode ? PxCUresult(CUDA_ERROR_OUT_OF_MEMORY) : mLastResult;
	}

	void setAbortMode(bool abort) PX_OVERRIDE PX_FINAL
	{
		mIsInAbortMode = abort;
		if(!abort && mLastResult == CUDA_ERROR_OUT_OF_MEMORY)
			mLastResult = CUDA_SUCCESS;
	}

	bool isInAbortMode() PX_OVERRIDE PX_FINAL { return mIsInAbortMode; }
};

class MetalCudaCtxMgr : public PxCudaContextManager, public PxUserAllocated
{
public:
	MetalBackendState mState;
	MetalCudaCtx* mCtx;
	bool mIsValid;
	bool mUsingConcurrentStreams;
	volatile PxI32 mRefCount;
	char mDeviceName[128];

	MetalCudaCtxMgr(const PxCudaContextManagerDesc& desc, PxErrorCallback& errorCallback, bool launchSynchronous)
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
			ordinal = envOrd && envOrd[0] ? std::atoi(envOrd) : -1;
		}
		if(!mState.initMetal(ordinal, errorCallback))
		{
			mState.shutdown();
			return;
		}
		std::strncpy(mDeviceName, mState.deviceName.c_str(), sizeof(mDeviceName) - 1);
		mCtx = PX_NEW(MetalCudaCtx)(mState, desc.deviceAllocator, desc.pinnedHostAllocator, launchSynchronous);
		mIsValid = true;
	}

	~MetalCudaCtxMgr()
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
	bool isIntegrated() const PX_OVERRIDE { return mIsValid && mState.hasUnifiedMemory; }
	bool canMapHostMemory() const PX_OVERRIDE { return mIsValid; }
	int getDriverVersion() const PX_OVERRIDE { return 12000; }
	size_t getDeviceTotalMemBytes() const PX_OVERRIDE { return mState.totalDeviceMem; }
	int getMultiprocessorCount() const PX_OVERRIDE { return static_cast<int>(mState.gpuCoreCount); }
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
		const size_t used = mState.allocatedDeviceBytes + mState.allocatedPinnedBytes;
		free = (total > used) ? (total - used) : 0;
	}

	CUmodule* getCuModules() PX_OVERRIDE { return nullptr; }

	CUdeviceptr getMappedDevicePtr(void* pinnedHostBuffer) PX_OVERRIDE
	{
		CUdeviceptr dptr = 0;
		if(mCtx)
			mCtx->memHostGetDevicePointer(&dptr, pinnedHostBuffer, 0);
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
		if(mCtx && deviceBuffer)
			mCtx->memFree(reinterpret_cast<CUdeviceptr>(deviceBuffer));
	}
	void freePinnedHostBufferInternal(void* pinnedHostBuffer) PX_OVERRIDE
	{
		if(mCtx && pinnedHostBuffer)
			mCtx->memFreeHost(pinnedHostBuffer);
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

} // namespace

bool isMetalBackendAvailable()
{
	@autoreleasepool
	{
		NSArray<id<MTLDevice>>* allDevs = MTLCopyAllDevices();
		if(allDevs != nil)
		{
			const bool hasAny = ([allDevs count] > 0);
			[allDevs release];
			return hasAny;
		}
		id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
		if(dev == nil)
			return false;
		[dev release];
		return true;
	}
}

PxCudaContextManager* createMetalCudaContextManager(
	const PxCudaContextManagerDesc& desc,
	PxErrorCallback& errorCallback,
	bool launchSynchronous)
{
	return PX_NEW(MetalCudaCtxMgr)(desc, errorCallback, launchSynchronous);
}

void addMetalBackendRef(PxCudaContextManager* mgr)
{
	if(mgr)
		PxAtomicIncrement(&static_cast<MetalCudaCtxMgr*>(mgr)->mRefCount);
}

} // namespace physx

#endif // PX_SUPPORT_GPU_PHYSX && PX_PHYSX_METAL && PX_OSX
