// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "DyAvbdPredictionBatch.h"

#if defined(PX_AVBD_CUDA_PREDICTION) && PX_SUPPORT_GPU_PHYSX
#define PX_AVBD_CUDA_BACKEND 1
#else
#define PX_AVBD_CUDA_BACKEND 0
#endif

#if PX_AVBD_CUDA_BACKEND || defined(PX_AVBD_SLANG_VULKAN) || defined(PX_AVBD_SLANG_WEBGPU)
#if PX_AVBD_CUDA_BACKEND
#include "cudamanager/PxCudaDriverApi.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "DyAvbdPredictionPtx.h"
#ifdef PX_AVBD_SLANG_KERNELS
#include "DyAvbdSlangPtx.h"
#endif
#include "PxGpuCooperativeLaunch.h"
#endif
#ifdef PX_AVBD_SLANG_VULKAN
#include "PxVulkanCompute.h"
#include "DyAvbdSlangSpv.h"
#include "DyAvbdSlangTile256Spv.h"
#include "DyAvbdSlangNoF64Spv.h"
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
#include "PxWebGpuCompute.h"
#include "DyAvbdSlangWgsl.h"
#endif
#include "DyAvbdCudaContactTopology.h"
#include <cstring>
#include "foundation/PxBitUtils.h"
#include "foundation/PxTime.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace physx { namespace Dy {

namespace {
enum : PxU32
{
	AVBD_DEVICE_OK = 0u,
	AVBD_DEVICE_ERR_INVALID_VALUE = 1u,
	AVBD_DEVICE_ERR_OOM = 2u,
	AVBD_DEVICE_ERR_INVALID_CONTEXT = 201u,
	AVBD_DEVICE_ERR_UNKNOWN = 999u
};

template<class T> T* reserveSpan(size_t base, size_t& end, PxU32 count, size_t minAlign = 1)
{
	const size_t align = alignof(T) > minAlign ? alignof(T) : minAlign;
	end = (end + align - 1) & ~(align - size_t(1));
	const size_t address = base + end;
	end += size_t(count) * sizeof(T);
	return reinterpret_cast<T*>(address);
}

// The host shadow describes device input bytes, never physical history.
struct ResidentInput
{
#if PX_AVBD_CUDA_BACKEND
	CUdeviceptr device = 0;
	PxU32 capacity = 0;
#endif
	PxArray<AvbdInputChunk> shadow;

#if PX_AVBD_CUDA_BACKEND
	PxU32 reserve(PxCudaContext& cuda, PxU32 count, bool valid, CUstream stream)
	{
		if(count <= capacity) return 0;
		const PxU32 nextCapacity = PxMax(count, capacity + capacity/2);
		CUdeviceptr next = 0;
		PxU32 error = cuda.memAlloc(&next, size_t(nextCapacity)*sizeof(AvbdInputChunk)).value;
		if(!error && valid && !shadow.empty())
			error = cuda.memcpyDtoDAsync(next, device, size_t(shadow.size())*sizeof(AvbdInputChunk), stream).value;
		if(error) { if(next) cuda.memFree(next); return error; }
		if(device) cuda.memFree(device);
		device = next;
		capacity = nextCapacity;
		return 0;
	}
#endif
	void encode(PxU32 first, const void* src, PxU32 count, PxU32 known, PxArray<AvbdInputPatch>& out)
	{
		auto* dest = shadow.begin()+first;
		const auto* bytes = static_cast<const PxU8*>(src);
		if(first+count <= known && !std::memcmp(dest, bytes, size_t(count)*sizeof(*dest))) return;
		for(PxU32 j = 0; j < count; ++j, bytes += sizeof(*dest))
		{
			if(first+j < known && !std::memcmp(dest+j, bytes, sizeof(*dest))) continue;
			PxMemCopy(dest+j, bytes, sizeof(*dest));
			out.pushBack({dest[j], first+j});
		}
	}
};

struct ContactLayout
{
	AvbdContactStepView view;
	AvbdInputPatch* patches;
	size_t inputBytes, outputEnd, bytes;
	ContactLayout(size_t base, const AvbdContactBatch& batch, PxU32 patchCount, bool traceMotion, size_t spanAlign = 1) : bytes(0)
	{
		const PxU32 bodies = batch.bodies.size(), rows = batch.rows.size();
		view.input = reserveSpan<AvbdPredictionInput>(base, bytes, bodies, spanAlign);
		view.limits = reserveSpan<AvbdVelocityLimits>(base, bytes, bodies, spanAlign);
		patches = reserveSpan<AvbdInputPatch>(base, bytes, patchCount, spanAlign);
		view.invalid = reserveSpan<PxU32>(base, bytes, 1, spanAlign);
		inputBytes = bytes;
		view.poses = reserveSpan<PxTransform>(base, bytes, bodies, spanAlign);
		view.dual = reserveSpan<AvbdDeviceDual>(base, bytes, rows, spanAlign);
		view.velocity = reserveSpan<AvbdVelocityPair>(base, bytes, bodies, spanAlign);
		view.impulses = reserveSpan<PxReal>(base, bytes, rows, spanAlign);
		outputEnd = bytes;
		view.motion = reserveSpan<AvbdInertialMotion>(base, bytes, bodies, spanAlign);
		if(traceMotion) outputEnd = bytes;
		view.activeThrough = reserveSpan<PxU32>(base, bytes, 2, spanAlign);
		view.points = reserveSpan<AvbdVelocityPoint>(base, bytes, rows, spanAlign);
		view.material = reserveSpan<AvbdMaterialRow>(base, bytes, rows, spanAlign);
		view.previous = NULL; view.next = NULL;
		view.bounceThreshold = batch.bounceThreshold;
		// Only primal consumes the frozen mass metric. It stays on the device.
		view.metric = reserveSpan<AvbdInertialMetric>(base, bytes, bodies, spanAlign);
		view.dt = batch.dt;
		view.beta = batch.beta;
	}
};

#if PX_AVBD_CUDA_BACKEND && defined(PX_AVBD_SLANG_KERNELS)
// Slang's CUDA target lowers `RWStructuredBuffer<T>` to `StructuredBuffer<T>`,
// whose only state is the device pointer and the element count. The bound
// checks compile out under NDEBUG, so only the pointer is ever read.
template<class T> struct AvbdSlangBuffer
{
	void set(const T* pointer, size_t elements) { data = reinterpret_cast<CUdeviceptr>(pointer); count = elements; }
	CUdeviceptr data = 0;
	size_t count = 0;
};

// Member order must match `AvbdBuffers` in slang/abi.slang.
struct AvbdSlangBuffers
{
	AvbdSlangBuffer<AvbdPredictionInput> input;
	AvbdSlangBuffer<AvbdPredictionResult> output;
	AvbdSlangBuffer<AvbdDeviceContact> rows;
	AvbdSlangBuffer<PxU32> offsets;
	AvbdSlangBuffer<PxU32> incidences;
	AvbdSlangBuffer<PxU32> blocks;
	AvbdSlangBuffer<AvbdInertialMotion> motion;
	AvbdSlangBuffer<AvbdInertialMetric> metric;
	AvbdSlangBuffer<PxTransform> poses;
	AvbdSlangBuffer<AvbdDeviceDual> dual;
	AvbdSlangBuffer<PxU32> invalid;
	AvbdSlangBuffer<AvbdDeviceHistory> previous;
	AvbdSlangBuffer<AvbdDeviceHistory> next;
	AvbdSlangBuffer<AvbdVelocityLimits> limits;
	AvbdSlangBuffer<AvbdVelocityPair> velocity;
	AvbdSlangBuffer<AvbdVelocityPoint> points;
	AvbdSlangBuffer<AvbdMaterialRow> material;
	AvbdSlangBuffer<PxReal> impulses;
	AvbdSlangBuffer<PxU32> colorOffsets;
	AvbdSlangBuffer<PxU32> materialOrder;
	AvbdSlangBuffer<PxU32> islandOffsets;
	AvbdSlangBuffer<PxU32> tileLanes;
	AvbdSlangBuffer<PxU32> activeThrough;
	AvbdSlangBuffer<AvbdVelocityTile> tiles;
	AvbdSlangBuffer<PxU32> gridSync;
};

// `ParameterBlock<AvbdBuffers> gAvbd` lowers to one pointer; the row and graph
// patch stream is a separate global because the ABI block has no slot for it.
struct AvbdSlangGlobalParams
{
	CUdeviceptr gAvbd = 0;
	AvbdSlangBuffer<AvbdInputPatch> patches;
	AvbdSlangBuffer<AvbdInputChunk> rowChunks;
	AvbdSlangBuffer<AvbdInputChunk> graphChunks;
};
#endif

// `AvbdUniforms` in slang/abi.slang.
struct AvbdSlangUniforms
{
	PxVec3 gravity;
	PxReal dt = 0, beta = 0, bounceThreshold = 0;
};

enum Entry { Predict, ContactPredict, Condition, Primal, Dual, VelocityStart, VelocityPrepare, VelocityIslands, VelocityTiles, VelocityColor, VelocityCheck, VelocityGrid, VelocityFinish, EntryCount };
const char* const entryNames[] = {"avbdPredictRigidBatch", "avbdContactPredict", "avbdContactCondition",
	"avbdContactPrimal", "avbdContactDual", "avbdVelocityStart", "avbdVelocityPrepare",
	"avbdVelocityIslands", "avbdVelocityTiles", "avbdVelocityColor", "avbdVelocityCheck", "avbdVelocityGrid", "avbdVelocityFinish"};
}

class AvbdCudaPrediction : public PxUserAllocated
{
public:
	explicit AvbdCudaPrediction(PxCudaContextManager* ctx) : manager(ctx)
	{
#if defined(PX_AVBD_SLANG_KERNELS) || defined(PX_AVBD_SLANG_VULKAN) || defined(PX_AVBD_SLANG_WEBGPU)
		// Same-card A/B: PHYSX_AVBD_SLANG=1 runs Slang CUDA PTX;
		// PHYSX_AVBD_SLANG=vulkan runs Slang SPIR-V on gpudevice Vulkan;
		// PHYSX_AVBD_SLANG=webgpu runs Slang WGSL on gpudevice WebGPU.
		const char* backend = std::getenv("PHYSX_AVBD_SLANG");
		if(backend && backend[0] && backend[0] != '0')
		{
			useSlang = true;
#ifdef PX_AVBD_SLANG_VULKAN
			if(backend[0] == 'v' || backend[0] == 'V') useVulkan = true;
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
			if(backend[0] == 'w' || backend[0] == 'W') useWebGpu = true;
#endif
		}
#endif
	}
	~AvbdCudaPrediction()
	{
#ifdef PX_AVBD_SLANG_VULKAN
		if(useVulkan)
		{
			vk.destroyBuffer(vkStaging);
			vk.destroyBuffer(vkStepDevice);
			vk.destroyBuffer(vkRowBuf);
			vk.destroyBuffer(vkGraphBuf);
			vk.destroyBuffer(vkHistoryBuf[0]);
			vk.destroyBuffer(vkHistoryBuf[1]);
			vk.destroyBuffer(vkDummyBuf);
			vk.destroyPipelineSet(vkPipelines);
			vk.release();
		}
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
		if(useWebGpu)
		{
			wgpu.destroyBuffer(wgpuUniformBuf);
			wgpu.destroyBuffer(wgpuReadbackBuf);
			wgpu.destroyBuffer(wgpuStepDevice);
			wgpu.destroyBuffer(wgpuRowBuf);
			wgpu.destroyBuffer(wgpuGraphBuf);
			wgpu.destroyBuffer(wgpuHistoryBuf[0]);
			wgpu.destroyBuffer(wgpuHistoryBuf[1]);
			wgpu.destroyBuffer(wgpuDummyBuf);
			wgpu.destroyPipelineSet(wgpuPipelines);
			wgpu.release();
		}
#endif
#if PX_AVBD_CUDA_BACKEND
		if(manager && manager->contextIsValid())
		{
			PxScopedCudaLock lock(*manager);
			PxCudaContext& cuda = *manager->getCudaContext();
			if(stream) cuda.streamDestroy(stream);
			discardBuffers(cuda);
			if(gridSync) cuda.memFree(gridSync);
			if(rowInput.device) cuda.memFree(rowInput.device);
			if(graphInput.device) cuda.memFree(graphInput.device);
			for(CUdeviceptr buffer : history) if(buffer) cuda.memFree(buffer);
#ifdef PX_AVBD_SLANG_KERNELS
			if(slangBuffers) cuda.memFree(slangBuffers);
			if(slangParams) cuda.memFree(slangParams);
			if(slangModule) cuda.moduleUnload(slangModule);
#endif
			if(module) cuda.moduleUnload(module);
		}
#endif
		if(std::getenv("PHYSX_AVBD_CUDA_STATS"))
		{
			if(!assemblyUs.empty()) std::sort(assemblyUs.begin(), assemblyUs.end());
			const double p95 = assemblyUs.empty() ? 0 : assemblyUs[(size_t(assemblyUs.size())*95+99)/100-1];
			std::fprintf(stderr, "[AVBD_CUDA_PREDICTION] backend=%s launches=%llu bodies=%llu h2dBytes=%llu d2hBytes=%llu "
				"contactSteps=%llu contactRows=%llu sweeps=%llu primalBatches=%llu maxColors=%u velocitySteps=%llu historyReads=%llu velocityIslands=%llu coloredRows=%llu tileComponents=%llu multiBlockRows=%llu cooperativeBatches=%llu frontierBatches=%llu hostAssemblyP95Us=%.3f topologyReuses=%llu changedEdges=%llu repairedComponents=%llu rowPatchBytes=%llu graphPatchBytes=%llu hostPackSteps=%llu hostPackRanges=%llu directBodyUploads=%llu grownBodyPrefixes=%llu vkDispatches=%llu wgpuDispatches=%llu\n",
				useWebGpu ? "webgpu" : (useVulkan ? "vulkan" : (useSlang ? "slang" : "cuda")),
				launches, totalBodies, uploads, downloads, contactSteps, contactRows, sweeps, primalBatches, maxColors, contactSteps, historyReads, velocityIslands, coloredRows, tileComponents, multiBlockRows, cooperativeBatches, frontierBatches, p95, static_cast<unsigned long long>(schedule.reused), static_cast<unsigned long long>(schedule.changedEdges),
				static_cast<unsigned long long>(schedule.repairedComponents), static_cast<unsigned long long>(rowPatchBytes),
				static_cast<unsigned long long>(graphPatchBytes),hostPackSteps,hostPackRanges,directBodyUploads,grownBodyPrefixes,useWebGpu ? wgpuDispatches : vkDispatches,wgpuDispatches);
		}
	}

	AvbdCudaContactTopology schedule;

	// Compact the live set while retaining all surviving slots that still fit.
	// A reused integer slot conveys no witness identity or numerical history.
	template<class Lookup>
	void mapSlots(PxArray<PxU32>& map, PxU32 size, Lookup lookup)
	{
		used.clear(); used.resize(size, 0);
		map.resizeUninitialized(size);
		for(PxU32 i = 0; i < size; ++i)
		{
			const PxU32 old = lookup(i);
			if(old < size && !used[old]) { map[i] = old; used[old] = 1; }
			else map[i] = PX_MAX_U32;
		}
		PxU32 hole = 0;
		for(PxU32 i = 0; i < size; ++i)
			if(map[i] == PX_MAX_U32)
			{
				while(used[hole]) ++hole;
				map[i] = hole++;
			}
	}

	AvbdBodyUpload collectBodies(const PxU32* ordered, const PxNodeIndex* active, PxU32 count)
	{
        // Slots locate current inputs. Only the NP witness match authorizes force history.
        const auto key = [&](PxU32 i) { return active ? active[i].index() : ordered[i]; };
        bool sameBodies = count==bodyKeys.size();
        if(sameBodies && ordered) sameBodies=!std::memcmp(bodyKeys.begin(),ordered,count*sizeof(*ordered));
        else for(PxU32 i=0; sameBodies && i<count; ++i) sameBodies=bodyKeys[i]==key(i);
        if(!sameBodies)
        {
            PxHashMap<PxU32,PxU32> old;
            for(PxU32 i=0; i<bodyKeys.size(); ++i) old[bodyKeys[i]]=bodySlots[i];
            mapSlots(bodySlots,count,[&](PxU32 i) {
                const auto* match=old.find(key(i));
                return match ? match->second : PX_MAX_U32;
            });
            bodyKeys.resizeUninitialized(count);
            for(PxU32 i=0;i<count;++i) bodyKeys[i]=key(i);
        }
#ifdef PX_AVBD_SLANG_VULKAN
		if(useVulkan)
		{
			const size_t inputSpan = (size_t(count)*sizeof(AvbdPredictionInput) + vkAlign - 1) & ~(vkAlign - size_t(1));
			const size_t prefix = inputSpan + size_t(count)*sizeof(AvbdVelocityLimits);
			directBodyUpload = vkStaging.mapped && vkStaging.size >= prefix;
			if(directBodyUpload)
			{
				auto* base = static_cast<char*>(vkStaging.mapped);
				return {bodySlots.begin(), reinterpret_cast<AvbdPredictionInput*>(base),
					reinterpret_cast<AvbdVelocityLimits*>(base + inputSpan)};
			}
		}
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
		if(useWebGpu)
		{
			const size_t inputSpan = (size_t(count)*sizeof(AvbdPredictionInput) + wgpuAlign - 1) & ~(wgpuAlign - size_t(1));
			const size_t prefix = inputSpan + size_t(count)*sizeof(AvbdVelocityLimits);
			directBodyUpload = wgpuInputStaging.size() >= prefix;
			if(directBodyUpload)
			{
				auto* base = reinterpret_cast<char*>(wgpuInputStaging.begin());
				return {bodySlots.begin(), reinterpret_cast<AvbdPredictionInput*>(base),
					reinterpret_cast<AvbdVelocityLimits*>(base + inputSpan)};
			}
		}
#endif
#if PX_AVBD_CUDA_BACKEND
		if(!useVulkan && !useWebGpu)
		{
			const size_t prefix = size_t(count)*(sizeof(AvbdPredictionInput)+sizeof(AvbdVelocityLimits));
			directBodyUpload = host && hostCapacity >= prefix;
			if(directBodyUpload)
			{
				auto* input = static_cast<AvbdPredictionInput*>(host);
				return {bodySlots.begin(),input,reinterpret_cast<AvbdVelocityLimits*>(input+count)};
			}
		}
#else
		directBodyUpload = false;
#endif
		// The first frame (or a larger active set) may precede the first pinned allocation.
		collectedInputs.resizeUninitialized(count);
		collectedLimits.resizeUninitialized(count);
		return {bodySlots.begin(),collectedInputs.begin(),collectedLimits.begin()};
	}

	bool prepareTopology(const PxArray<AvbdSolverBody>& bodies, const AvbdRows& rows, const PxArray<AvbdContactWarm>& warm)
	{
		bool sameRows = rows.size() == committedRows.size();
		for(PxU32 i = 0; sameRows && i < rows.size(); ++i) sameRows = warm[i].deviceSlot == i;
		if(!sameRows || !mapsCurrent)
		{
			mapSlots(rowSlots,rows.size(),[&](PxU32 i) {
				const PxU32 old = warm[i].deviceSlot;
				return old < committedRows.size() ? committedRows[old] : PX_MAX_U32;
			});
			bool identity = true;
			for(PxU32 i = 0; i < rowSlots.size(); ++i) identity &= rowSlots[i] == i;
			rowsBySlot.clear();
			if(!identity)
			{
				rowsBySlot.resizeUninitialized(rowSlots.size());
				for(PxU32 i = 0; i < rowSlots.size(); ++i) rowsBySlot[rowSlots[i]] = i;
			}
			mapsCurrent = false;
		}
		return schedule.update(bodies.size(),rows,rowsBySlot,bodySlots);
	}

	PxU32 predict(AvbdPredictionBatch& batch)
	{
#ifdef PX_AVBD_SLANG_VULKAN
		if(useVulkan) return predictVulkan(batch);
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
		if(useWebGpu) return predictWebGpu(batch);
#endif
#if !PX_AVBD_CUDA_BACKEND
		PX_UNUSED(batch);
		return AVBD_DEVICE_ERR_INVALID_CONTEXT;
#else
		PxU32 count = 0;
		for(const auto& b : batch.bodies) count += b.core && !b.isKinematic;
		if(!count) return CUDA_SUCCESS;
		if(!manager || !manager->contextIsValid()) return CUDA_ERROR_INVALID_CONTEXT;
		PxScopedCudaLock lock(*manager);
		PxCudaContext& cuda = *manager->getCudaContext();
		const size_t inBytes = size_t(count) * sizeof(AvbdPredictionInput);
		const size_t outBytes = size_t(count) * sizeof(AvbdPredictionResult);
		PxU32 error = prepare(cuda, inBytes + outBytes);
		if(error) return error;
		auto* input = static_cast<AvbdPredictionInput*>(host);
		auto* result = reinterpret_cast<AvbdPredictionResult*>(input + count);
		PxU32 index = 0;
		for(const auto& b : batch.bodies)
			if(b.core && !b.isKinematic)
			{
				PX_PLACEMENT_NEW(input + index, AvbdPredictionInput)(avbdPredictionInput(b));
				PX_PLACEMENT_NEW(result + index, AvbdPredictionResult);
				++index;
			}
		CUdeviceptr output = device + inBytes;
		void* params[] = { &device, &output, &count, &batch.gravity, &batch.dt };
		error = cuda.memcpyHtoDAsync(device, host, inBytes, stream).value;
#ifdef PX_AVBD_SLANG_KERNELS
		if(!error && useSlang)
		{
			AvbdSlangUniforms uniforms;
			uniforms.gravity = batch.gravity;
			uniforms.dt = batch.dt;
			slangHost = AvbdSlangBuffers();
			slangHost.input.set(reinterpret_cast<const AvbdPredictionInput*>(device), count);
			slangHost.output.set(reinterpret_cast<const AvbdPredictionResult*>(output), count);
			error = cuda.memcpyHtoDAsync(slangBuffers, &slangHost, sizeof(slangHost), stream).value;
			AvbdSlangGlobalParams globals;
			globals.gAvbd = slangBuffers;
			if(!error) error = cuda.memcpyHtoDAsync(slangGlobal, &globals, sizeof(globals), stream).value;
			void* slangPredictParams[] = { &uniforms, &count };
			if(!error) error = launch(cuda, Predict, count, slangPredictParams);
		}
		else
#endif
		if(!error) error = launch(cuda, Predict, count, params);
		error = finish(cuda, error, inBytes, inBytes, outBytes);
		if(error) return error;
		index = 0;
		for(auto& b : batch.bodies)
			if(b.core && !b.isKinematic) avbdApplyPrediction(b, result[index++]);
		++launches;
		totalBodies += count;
		return CUDA_SUCCESS;
#endif
	}

	enum { RowChunks = sizeof(AvbdDeviceContact)/sizeof(AvbdInputChunk) };
	static_assert(RowChunks <= 32, "one dirty bit per contact chunk");
	struct StagedRow
	{
		AvbdDeviceContact input;
		PxU32 slot, dirty;
	};
	PxArray<StagedRow> staged;

	static AvbdDeviceContact contactInput(const PxArray<AvbdSolverBody>& bodies,
		AvbdRowConstRef r, const AvbdContactWarm& warm, AvbdCudaContactTopology::Ends end, PxU32 match)
	{
		const auto& s = r.scalar();
		PxReal radius[2] = {};
		if(s.sphereSupports & 1) radius[0] = s.n.dot(bodies[r.header().bodyA].qStart.rotate(warm.detectionRA-s.ogcRA));
		if(s.sphereSupports & 2) radius[1] = s.n.dot(bodies[r.header().bodyB].qStart.rotate(warm.detectionRB-s.ogcRB));
		return {{end.a, end.b}, {s.n, s.t0, s.t1},
			{s.ogcRA, s.ogcRB}, {s.rA, s.rB}, s.contactOffset, s.C0, s.tangentC0, s.tangentC1, s.mu,
			s.minLambda, s.restitution, {radius[0],radius[1]}, s.sphereSupports, PxU32((r.header().flags & eAVBD_ROW_FRESH)!=0), match, {PxVec3(s.lambda, s.lambdaT0, s.lambdaT1), PxVec3(s.rho, s.rhoT0, s.rhoT1), 0}, {0,0}};
	}

	// The packing tasks only read the last accepted mirror. A changed mapping
	// is resolved after topology preparation, before any patch reaches CUDA.
	void stageRow(const PxArray<AvbdSolverBody>& bodies, const AvbdRows& rows, const AvbdContactWarm& warm, PxU32 i)
	{
		if(staged.empty()) return;
		auto& out = staged[i];
		out.slot = warm.deviceSlot < committedRows.size() ? committedRows[warm.deviceSlot] : PX_MAX_U32;
		const bool known = residentValid && out.slot < rowInput.shadow.size()/RowChunks;
		const auto* old = known ? rowInput.shadow.begin() + size_t(out.slot)*RowChunks : NULL;
		const AvbdCudaContactTopology::Ends ends = {old ? old->words[0] : PX_MAX_U32, old ? old->words[1] : PX_MAX_U32};
		out.input = contactInput(bodies,rows[i],warm,ends,out.slot);
		out.dirty = 0;
		if(known)
		{
			const auto* bytes = reinterpret_cast<const PxU8*>(&out.input);
			for(PxU32 j=0; j<RowChunks; ++j)
				out.dirty |= PxU32(std::memcmp(old+j,bytes+j*sizeof(*old),sizeof(*old)) != 0) << j;
		}
	}

	PxU32 solve(AvbdContactBatch& batch)
	{
#ifdef PX_AVBD_SLANG_VULKAN
		if(useVulkan) return solveVulkan(batch);
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
		if(useWebGpu) return solveWebGpu(batch);
#endif
#if !PX_AVBD_CUDA_BACKEND
		PX_UNUSED(batch);
		return AVBD_DEVICE_ERR_INVALID_CONTEXT;
#else
		if(!manager || !manager->contextIsValid()) return CUDA_ERROR_INVALID_CONTEXT;
		PxScopedCudaLock lock(*manager);
		PxCudaContext& cuda = *manager->getCudaContext();
		const PxU32 write = 1 - committed;
		if(batch.times) batch.times->packStart = PxTime::getCurrentCounterValue();
		const bool traceMotion = std::getenv("PHYSX_AVBD_MOMENTUM_TRACE") != NULL;
		PxU32 bodies = batch.bodies.size(), rows = batch.rows.size();
		const PxU32 stride = sizeof(AvbdDeviceContact)/sizeof(AvbdInputChunk);
		if(rows > PX_MAX_U32/stride) return CUDA_ERROR_INVALID_VALUE;
		PxU32 error = prepare(cuda, 0);
		if(error) return error; // No resident input was touched by a rejected submission.
		const bool valid = residentValid;
		residentValid = false;
		const PxU32 knownRows = valid ? rowInput.shadow.size() : 0;
		const PxU32 knownGraph = valid ? graphInput.shadow.size() : 0;
		error = rowInput.reserve(cuda, rows*stride, valid, stream);
		if(!error) error = graphInput.reserve(cuda, schedule.words.size()/4, valid, stream);
		if(!error && historyCapacity[write] < batch.rows.size())
		{
			if(history[write]) cuda.memFree(history[write]);
			history[write] = 0;
			const PxU32 requested = PxMax(batch.rows.size(), historyCapacity[write] + historyCapacity[write]/2);
			historyCapacity[write] = 0;
			error = cuda.memAlloc(&history[write],size_t(requested)*sizeof(AvbdDeviceHistory)).value;
			if(!error) historyCapacity[write] = requested;
		}
		if(error) return error;
		PxU32 restored = 0;
		rowInput.shadow.resizeUninitialized(rows*stride);
		patches.clear();
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& warm = batch.warm[i];
			const PxU32 hostMatch = warm.deviceSlot;
			if(hostMatch != PX_MAX_U32 && hostMatch >= historyCount) return CUDA_ERROR_INVALID_VALUE;
			const PxU32 match = hostMatch == PX_MAX_U32 ? hostMatch : committedRows[hostMatch];
			restored += match != PX_MAX_U32;
			const PxU32 slot = rowSlots[i];
			const auto end = schedule.edges[slot];
			if(!staged.empty())
			{
				auto& prepared = staged[i];
				auto& row = prepared.input;
				const bool remapped = row.bodies[0]!=end.a || row.bodies[1]!=end.b;
				row.bodies[0]=end.a; row.bodies[1]=end.b;
				if(valid && prepared.slot == slot && slot < knownRows/stride)
				{
					PxU32 changed = prepared.dirty | PxU32(remapped);
					const auto* bytes = reinterpret_cast<const PxU8*>(&row);
					while(changed)
					{
						const PxU32 j = PxLowestSetBit(changed);
						const PxU32 index = slot*stride+j;
						auto& dst = rowInput.shadow[index];
						PxMemCopy(&dst,bytes + j*sizeof(dst),sizeof(dst));
						patches.pushBack({dst,index});
						changed &= changed-1;
					}
				}
				else rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
			else
			{
				const AvbdDeviceContact row = contactInput(batch.bodies,static_cast<const AvbdRows&>(batch.rows)[i],warm,end,match);
				rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
		}
		PxU32 rowPatches = patches.size();
		if(!valid || schedule.revision != uploadedRevision)
		{
			const PxU32 chunks = schedule.words.size()/4;
			graphInput.shadow.resizeUninitialized(chunks);
			if(!valid || schedule.rebased || schedule.revision != uploadedRevision+1)
				graphInput.encode(0, schedule.words.begin(), chunks, knownGraph, patches);
			else
				for(PxU32 c : schedule.changedChunks)
					graphInput.encode(c,schedule.words.begin()+4*c,1,knownGraph,patches);
		}
		PxU32 patchCount = patches.size();
		const ContactLayout layout(0,batch,patchCount,traceMotion);
		const size_t bodyPrefix = size_t(bodies)*(sizeof(AvbdPredictionInput)+sizeof(AvbdVelocityLimits));
		error = prepare(cuda, layout.bytes, layout.outputEnd, directBodyUpload ? bodyPrefix : 0);
		if(error) return error;
		ContactLayout staging(reinterpret_cast<size_t>(host), batch,patchCount,traceMotion), gpu(size_t(device), batch,patchCount,traceMotion);
		gpu.view.previous = reinterpret_cast<const AvbdDeviceHistory*>(history[committed]);
		gpu.view.next = reinterpret_cast<AvbdDeviceHistory*>(history[write]);
		gpu.view.rows = reinterpret_cast<AvbdDeviceContact*>(rowInput.device);
		schedule.bind(gpu.view, size_t(graphInput.device));
		auto& h = staging.view;
		if(patchCount) PxMemCopy(staging.patches, patches.begin(), size_t(patchCount)*sizeof(AvbdInputPatch));
		if(!directBodyUpload)
		{
			PxMemCopy(h.input,collectedInputs.begin(),size_t(bodies)*sizeof(*h.input));
			PxMemCopy(h.limits,collectedLimits.begin(),size_t(bodies)*sizeof(*h.limits));
		}
		*h.invalid = 0;
		if(batch.hostAssemblyStart)
		{
			const auto& f = PxTime::getBootCounterFrequency();
			const double us = double(PxTime::getCurrentCounterValue()-batch.hostAssemblyStart)*double(f.mNumerator)/double(f.mDenominator)*.01;
			if(assemblyUs.size()<128) assemblyUs.pushBack(us);
			else assemblyUs[contactSteps%128]=us;

		}
		if(batch.times) batch.times->uploadReady = PxTime::getCurrentCounterValue();
		error = cuda.memcpyHtoDAsync(device, host, staging.inputBytes, stream).value;
#ifdef PX_AVBD_SLANG_KERNELS
		AvbdSlangUniforms uniforms;
		uniforms.gravity = batch.gravity;
		uniforms.dt = batch.dt;
		uniforms.beta = batch.beta;
		uniforms.bounceThreshold = batch.bounceThreshold;
		if(!error && useSlang) error = bindSlang(cuda, gpu.view, gpu.patches, bodies, rows, patchCount);
#endif
		// The portable ABI takes `AvbdUniforms` in place of the step view and
		// drops the patch and barrier pointers, which are now block members.
		void* predictArgs[] = {&gpu.view, &bodies, &batch.gravity, &gpu.patches, &patchCount, &rowPatches};
		void* rowArgs[] = {&gpu.view, &rows};
		void** predict = predictArgs;
		void** row = rowArgs;
#ifdef PX_AVBD_SLANG_KERNELS
		void* slangPredictArgs[] = {&uniforms, &bodies, &batch.gravity, &patchCount, &rowPatches};
		void* slangRowArgs[] = {&uniforms, &rows};
		if(useSlang) { predict = slangPredictArgs; row = slangRowArgs; }
#endif
		if(!error) error = launch(cuda, ContactPredict, PxMax(bodies,patchCount), predict);
		if(!error) error = launch(cuda, Condition, rows, row);
		const PxU32 colors = schedule.primal.size() - 1;
		for(PxU32 sweep = 0; !error && sweep < batch.iterations; ++sweep)
		{
			for(PxU32 c = 0; !error && c < colors; ++c)
			{
				PxU32 begin = schedule.primal[c], count = schedule.primal[c + 1] - begin;
				void* args[] = {&gpu.view, &begin, &count};
#ifdef PX_AVBD_SLANG_KERNELS
				void* slangArgs[] = {&uniforms, &begin, &count};
				if(useSlang) { if(count) error = launch(cuda, Primal, count, slangArgs); }
				else
#endif
				if(count) error = launch(cuda, Primal, count, args);
			}
			if(!error) error = launch(cuda, Dual, rows, row);
		}
		void* bodyArgs[] = {&gpu.view, &bodies};
		void** body = bodyArgs;
#ifdef PX_AVBD_SLANG_KERNELS
		void* slangBodyArgs[] = {&uniforms, &bodies};
		if(useSlang) body = slangBodyArgs;
#endif
		if(!error) error = launch(cuda, VelocityStart, bodies, body);
		if(!error) error = launch(cuda, VelocityPrepare, rows, row);
		PxU32 islands = schedule.smallIslands;
		void* islandArgs[] = {&gpu.view, &islands};
		void** island = islandArgs;
#ifdef PX_AVBD_SLANG_KERNELS
		void* slangIslandArgs[] = {&uniforms, &islands};
		if(useSlang) island = slangIslandArgs;
#endif
		if(!error && islands) error = launch(cuda, VelocityIslands, islands, island);
		if(!error && schedule.tileCount)
		{
			void* args[] = {&gpu.view};
			void** tileArgs = args;
#ifdef PX_AVBD_SLANG_KERNELS
			void* slangTileArgs[] = {&uniforms};
			if(useSlang) tileArgs = slangTileArgs;
#endif
			const PxU32 lanes = (schedule.maxTileRows+31u) & ~31u;
			// A connected graph with R rows touches at most R+1 dynamic endpoints.
			// The Slang tile kernel keeps the endpoint table in static shared
			// memory, so it reserves no dynamic bytes.
			const PxU32 sharedBytes = useSlang ? 0u : (schedule.maxTileRows+1u)*sizeof(AvbdVelocityPair);
			error = cuda.launchKernel(activeKernels()[VelocityTiles],schedule.tileCount,1,1,lanes,1,1,
				sharedBytes,stream,tileArgs,NULL,PX_FL).value;
		}
		bool gridLaunched = false, singleBlock = false;
		if(!error && schedule.maxMultiWidth)
		{
			PxU32 colorCount = schedule.colors.size()-1;
			PxU32 gridBlocks = 1;
			void* cudaArgs[] = {&gpu.view,&colorCount};
			// The Slang grid kernel carries an explicit device barrier; the
			// reference uses cooperative_groups::this_grid(). The barrier
			// words are `gAvbd.gridSync` in the portable ABI.
			void* slangArgs[] = {&uniforms,&colorCount,&gridBlocks};
			void** args = useSlang ? slangArgs : cudaArgs;
			// Only one color is writable at a time. Expose every ready row
			// and use a block barrier when the entire frontier fits one CTA.
			if(schedule.maxMultiWidth <= 256)
			{
				const PxU32 lanes = (schedule.maxMultiWidth+31)&~31u;
				if(useSlang) error = cuda.memsetD8Async(gridSync, 0, 2*sizeof(PxU32), stream).value;
				if(!error) error = cuda.launchKernel(activeKernels()[VelocityGrid],1,1,1,lanes,1,1,0,stream,args,NULL,PX_FL).value;
				gridLaunched = singleBlock = !error;
			}
			else if(residentBlocks && cooperativeLaunch)
			{
				const PxU32 lanes = useSlang ? 128u : 32u;
				gridBlocks = 1+(schedule.maxMultiWidth-1)/lanes;
				if(useSlang) error = cuda.memsetD8Async(gridSync, 0, 2*sizeof(PxU32), stream).value;
				if(!error) error = cooperativeLaunch(*manager, activeKernels()[VelocityGrid], stream, lanes,
					gridBlocks, residentBlocks, args);
				gridLaunched = !error && residentBlocks;
			}
		}
		for(PxU32 phase = 0; !error && !gridLaunched && !schedule.colors.empty() && phase < 3; ++phase)
		{
			const PxU32 iterations = phase == 0 ? 1 : AVBD_MATERIAL_MAX_ITERS;
			for(PxU32 it = 1; !error && it <= iterations; ++it)
			{
				for(PxU32 c = 0; !error && c+1 < schedule.colors.size(); ++c)
				{
					PxU32 begin = schedule.colors[c], count = schedule.colors[c+1]-begin;
					void* args[] = {&gpu.view,&begin,&count,&phase,&it};
#ifdef PX_AVBD_SLANG_KERNELS
					void* slangArgs[] = {&uniforms,&begin,&count,&phase,&it};
					if(useSlang) { if(count) error = launch(cuda,VelocityColor,count,slangArgs); }
					else
#endif
					if(count) error = launch(cuda,VelocityColor,count,args);
				}
				if(!error && phase && (it & (it-1)) == 0 && it < iterations)
				{
					PxU32 begin = schedule.colors[0], count = rows-begin;
					void* args[] = {&gpu.view,&begin,&count,&phase,&it};
#ifdef PX_AVBD_SLANG_KERNELS
					void* slangArgs[] = {&uniforms,&begin,&count,&phase,&it};
					error = launch(cuda,VelocityCheck,count,useSlang ? slangArgs : args);
#else
					error = launch(cuda,VelocityCheck,count,args);
#endif
				}
			}
		}
		void* finishArgs[] = {&gpu.view,&bodies,&rows};
		void** finishPtr = finishArgs;
#ifdef PX_AVBD_SLANG_KERNELS
		void* slangFinishArgs[] = {&uniforms,&bodies,&rows};
		if(useSlang) finishPtr = slangFinishArgs;
#endif
		if(!error) error = launch(cuda,VelocityFinish,PxMax(bodies,rows),finishPtr);
		const size_t outStart = staging.inputBytes - sizeof(PxU32);
		if(batch.times) batch.times->enqueued = PxTime::getCurrentCounterValue();
		error = finish(cuda, error, staging.inputBytes, outStart, staging.outputEnd - outStart);
		if(error) return error;
		if(batch.times) batch.times->readbackReady = PxTime::getCurrentCounterValue();
		if(*h.invalid) { batch.invalidOutput = true; return CUDA_ERROR_INVALID_VALUE; }
		for(PxU32 i = 0; i < bodies; ++i)
		{
			auto& b = batch.bodies[i];
			const PxU32 slot = bodySlots[i];
			// DMA filled raw output storage. Materialize the wire values as
			// ordinary host objects at their single consumption point.
			PxTransform pose;
			AvbdVelocityPair velocity;
			PxMemCopy(&pose,h.poses+slot,sizeof(pose));
			PxMemCopy(&velocity,h.velocity+slot,sizeof(velocity));
			if(traceMotion)
			{
				AvbdInertialMotion motion;
				PxMemCopy(&motion,h.motion+slot,sizeof(motion));
				avbdApplyInertialMotion(b,motion);
			}
			b.p = pose.p;
			b.q = pose.q;
			b.outputLinVel = velocity.linear;
			b.outputAngVel = velocity.angular;
		}
		batch.materialImpulses = h.impulses;
		if(!rowsBySlot.empty())
		{
			reportImpulses.resizeUninitialized(rows);
			for(PxU32 i = 0; i < rows; ++i) reportImpulses[i] = h.impulses[rowSlots[i]];
			batch.materialImpulses = reportImpulses.begin();
		}
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& d = h.dual[rowSlots[i]];
			auto& s = batch.rows[i].scalar();
			auto& w = batch.warm[i];
			w.lambda = s.lambda = d.force.x;
			w.lambdaT0 = s.lambdaT0 = d.force.y;
			w.lambdaT1 = s.lambdaT1 = d.force.z;
			w.rho = s.rho = d.penalty.x;
			w.rhoT0 = s.rhoT0 = d.penalty.y;
			w.rhoT1 = s.rhoT1 = d.penalty.z;
			w.t0 = s.t0;
			w.t1 = s.t1;
			w.stick = PxU8(d.stick);
			w.deviceSlot = i;
		}
		++launches;
		totalBodies += bodies;
		committed = write;
		if(!mapsCurrent) { committedRows = rowSlots; mapsCurrent = true; }
		residentValid = true;
		uploadedRevision = schedule.revision;
		rowPatchBytes += size_t(rowPatches)*sizeof(AvbdInputPatch);
		graphPatchBytes += size_t(patchCount-rowPatches)*sizeof(AvbdInputPatch);
		historyCount = rows;
		historyReads += restored;
		velocityIslands += islands;
		coloredRows += rows-schedule.smallEnd;
		tileComponents += schedule.tileCount;
		cooperativeBatches += gridLaunched && !singleBlock;
		frontierBatches += singleBlock;
		if(!schedule.colors.empty()) multiBlockRows += rows-schedule.colors[0];
		directBodyUploads += directBodyUpload;
		hostPackSteps += batch.packRanges != 0;
		hostPackRanges += batch.packRanges;
		++contactSteps;
		contactRows += rows;
		sweeps += batch.iterations;
		primalBatches += colors * batch.iterations;
		maxColors = PxMax(maxColors, colors);
		if(batch.times) batch.times->scatterEnd = PxTime::getCurrentCounterValue();
		return CUDA_SUCCESS;
#endif
	}

private:
#if PX_AVBD_CUDA_BACKEND
	PxU32 prepare(PxCudaContext& cuda, size_t bytes, size_t hostBytes = 0, size_t preservePrefix = 0)
	{
		if(!hostBytes) hostBytes = bytes;
		if(cuda.isInAbortMode()) return cuda.getLastError().value;
		PxU32 error = 0;
		if(useSlang)
		{
#ifdef PX_AVBD_SLANG_KERNELS
			if(!slangModule) error = cuda.moduleLoadDataEx(&slangModule, avbdSlangPtx, 0, NULL, NULL).value;
			// Sense-reversing device barrier for the cooperative grid kernel.
			if(!error && !gridSync) error = cuda.memAlloc(&gridSync, 2*sizeof(PxU32)).value;
			// Portable ABI: the constant global params hold one pointer.
			if(!error && !slangGlobal)
			{
				size_t size = 0;
				error = cuda.moduleGetGlobal(&slangGlobal, &size, slangModule, "SLANG_globalParams").value;
			}
			if(!error && !slangBuffers) error = cuda.memAlloc(&slangBuffers, sizeof(AvbdSlangBuffers)).value;
			if(!error && !slangParams) error = cuda.memAlloc(&slangParams, sizeof(AvbdSlangGlobalParams)).value;
#endif
		}
		else if(!module) error = cuda.moduleLoadDataEx(&module, avbdPredictionPtx, 0, NULL, NULL).value;
		for(PxU32 i = 0; !error && i < EntryCount; ++i)
			if(!activeKernels()[i]) error = cuda.moduleGetFunction(&activeKernels()[i], useSlang ? slangModule : module, entryNames[i]).value;
		if(!error && !stream) error = cuda.streamCreate(&stream, 1).value;
		if(error || (capacity >= bytes && hostCapacity >= hostBytes)) return error;
		if(bytes > capacity)
		{
			const size_t requested = PxMax(bytes,capacity + capacity/2);
			if(device) cuda.memFree(device);
			device = 0;
			capacity = 0;
			error = cuda.memAlloc(&device,requested).value;
			if(error) return error;
			capacity = requested;
		}
		if(hostBytes > hostCapacity)
		{
			const size_t requested = PxMax(hostBytes,hostCapacity + hostCapacity/2);
			void* next = NULL;
			error = cuda.memHostAlloc(&next,requested,0).value;
			if(error) return error;
			if(preservePrefix)
			{
				PxMemCopy(next,host,preservePrefix);
				++grownBodyPrefixes;
			}
			if(host) cuda.memFreeHost(host);
			host = next;
			hostCapacity = requested;
		}
		return 0;
	}
	PxU32 launch(PxCudaContext& cuda, Entry id, PxU32 count, void** params)
	{
		const PxU32 lanes = !useSlang && (id == VelocityColor || id == VelocityCheck) ? 32u : 128u;
		return cuda.launchKernel(activeKernels()[id], 1 + (count - 1) / lanes, 1, 1,
			lanes, 1, 1, 0, stream, params, NULL, PX_FL).value;
	}
#ifdef PX_AVBD_SLANG_KERNELS
	// Publish the portable ABI block. Slang reaches every buffer through
	// `gAvbd`, so the pointer table is the only per-step device state. The
	// element counts are informational: the prelude's bound checks compile
	// out under NDEBUG.
	PxU32 bindSlang(PxCudaContext& cuda, const AvbdContactStepView& view, const AvbdInputPatch* patchStream,
		PxU32 bodies, PxU32 rows, PxU32 patchCount)
	{
		slangHost = AvbdSlangBuffers();
		slangHost.input.set(view.input, bodies);
		slangHost.rows.set(view.rows, rows);
		slangHost.offsets.set(view.offsets, 0);
		slangHost.incidences.set(view.incidences, 0);
		slangHost.blocks.set(view.blocks, 0);
		slangHost.motion.set(view.motion, bodies);
		slangHost.metric.set(view.metric, bodies);
		slangHost.poses.set(view.poses, bodies);
		slangHost.dual.set(view.dual, rows);
		slangHost.invalid.set(view.invalid, 1);
		slangHost.previous.set(view.previous, rows);
		slangHost.next.set(view.next, rows);
		slangHost.limits.set(view.limits, bodies);
		slangHost.velocity.set(view.velocity, bodies);
		slangHost.points.set(view.points, rows);
		slangHost.material.set(view.material, rows);
		slangHost.impulses.set(view.impulses, rows);
		slangHost.colorOffsets.set(view.colorOffsets, 0);
		slangHost.materialOrder.set(view.materialOrder, 0);
		slangHost.islandOffsets.set(view.islandOffsets, 0);
		slangHost.tileLanes.set(view.tileLanes, 0);
		slangHost.activeThrough.set(view.activeThrough, 2);
		slangHost.tiles.set(view.tiles, 0);
		slangHost.gridSync.set(reinterpret_cast<const PxU32*>(gridSync), 2);
		PxU32 error = cuda.memcpyHtoDAsync(slangBuffers, &slangHost, sizeof(slangHost), stream).value;
		AvbdSlangGlobalParams params;
		params.gAvbd = slangBuffers;
		params.patches.set(patchStream, patchCount);
		params.rowChunks.set(reinterpret_cast<const AvbdInputChunk*>(rowInput.device), 0);
		params.graphChunks.set(reinterpret_cast<const AvbdInputChunk*>(graphInput.device), 0);
		if(!error) error = cuda.memcpyHtoDAsync(slangGlobal, &params, sizeof(params), stream).value;
		return error;
	}
#endif
	CUfunction* activeKernels()
	{
#ifdef PX_AVBD_SLANG_KERNELS
		if(useSlang) return slangKernels;
#endif
		return kernels;
	}
	PxU32 finish(PxCudaContext& cuda, PxU32 error, size_t inBytes, size_t offset, size_t bytes)
	{
		if(!error) error = cuda.memcpyDtoHAsync(static_cast<char*>(host) + offset, device + offset, bytes, stream).value;
		const PxU32 wait = cuda.streamSynchronize(stream).value;
		if(error || wait) return error ? error : wait;
		if(cuda.isInAbortMode()) return cuda.getLastError().value;
		uploads += inBytes;
		downloads += bytes;
		return CUDA_SUCCESS;
	}
	void discardBuffers(PxCudaContext& cuda)
	{
		if(host) cuda.memFreeHost(host);
		if(device) cuda.memFree(device);
		host = NULL;
		device = 0;
		capacity = hostCapacity = 0;
	}
#endif
	PxCudaContextManager* manager;
#if PX_AVBD_CUDA_BACKEND
#ifdef PX_PHYSX_GPU_STATIC
	decltype(&::PxGpuLaunchCooperative1D) cooperativeLaunch = &::PxGpuLaunchCooperative1D;
#else
	decltype(&::PxGpuLaunchCooperative1D) cooperativeLaunch = g_PxGpuLaunchCooperative;
#endif
	PxU32 residentBlocks = PX_MAX_U32;
	CUmodule module = NULL;
	CUfunction kernels[EntryCount] = {};
	CUdeviceptr gridSync = 0;
#ifdef PX_AVBD_SLANG_KERNELS
	CUmodule slangModule = NULL;
	CUfunction slangKernels[EntryCount] = {};
	// Portable ABI: `SLANG_globalParams` holds one pointer to the buffer block.
	CUdeviceptr slangGlobal = 0, slangBuffers = 0, slangParams = 0;
	AvbdSlangBuffers slangHost;
#endif
#endif
	bool useSlang = false;
	bool useVulkan = false;
	bool useWebGpu = false;
#ifdef PX_AVBD_SLANG_VULKAN
	gpudevice::VulkanComputeDevice vk;
	gpudevice::VulkanPipelineSet vkPipelines;
	gpudevice::VulkanBuffer vkDummyBuf, vkStepDevice, vkStaging, vkRowBuf, vkGraphBuf, vkHistoryBuf[2];
	PxU32 vkRowCap = 0, vkGraphCap = 0;
	size_t vkAlign = 256;

	gpudevice::VulkanBufferBinding vkBind(const gpudevice::VulkanBuffer& buf, size_t offset, size_t range) const
	{
		if(!buf.handle || offset >= buf.size) return {&vkDummyBuf, 0, 16};
		const size_t avail = buf.size - offset;
		const size_t r = range ? (range < avail ? range : avail) : avail;
		if(!r) return {&vkDummyBuf, 0, 16};
		return {&buf, offset, r};
	}

	PxU32 prepareVulkan(size_t deviceBytes, size_t stagingBytes, size_t preservePrefix = 0)
	{
		if(!vk.isInitialized())
		{
			if(!vk.initialize(true) && !vk.initialize(false)) return AVBD_DEVICE_ERR_INVALID_VALUE;
			vkAlign = vk.minStorageBufferOffsetAlignment() > 256 ? vk.minStorageBufferOffsetAlignment() : 256;
			if(!vk.createBuffer(vkDummyBuf, 256, false)) return AVBD_DEVICE_ERR_OOM;
			const bool hasF64 = vk.supportsFloat64();
			const bool tile1024 = hasF64 && vk.maxComputeWorkGroupInvocations() >= 1024 && vk.maxComputeSharedMemorySize() >= 25600;
			const unsigned char* spvBytes = hasF64 ? avbdSlangSpv : avbdSlangNoF64Spv;
			const size_t spvSize = hasF64 ? avbdSlangSpvSize : avbdSlangNoF64SpvSize;
			const char* vkEntries[EntryCount] = {};
			for(PxU32 i = 0; i < EntryCount; ++i) vkEntries[i] = entryNames[i];
			vkEntries[VelocityGrid] = NULL; // CUDA-only cooperative grid kernel
			if(hasF64 && !tile1024) vkEntries[VelocityTiles] = NULL;
			if(!vk.createPipelineSet(spvBytes, spvSize, vkEntries, EntryCount, 3, 25, 64, vkPipelines))
				return AVBD_DEVICE_ERR_INVALID_VALUE;
			if(!hasF64)
			{
				schedule.maxTileCap = 256;
			}
			else if(!tile1024)
			{
				if(!vk.replacePipelineEntry(vkPipelines, VelocityTiles, avbdSlangTile256Spv, avbdSlangTile256SpvSize, "avbdVelocityTiles"))
					return AVBD_DEVICE_ERR_INVALID_VALUE;
				schedule.maxTileCap = 256;
			}
		}
		if(deviceBytes > vkStepDevice.size)
		{
			const size_t requested = PxMax(deviceBytes, vkStepDevice.size + vkStepDevice.size/2);
			gpudevice::VulkanBuffer next;
			if(!vk.createBuffer(next, requested, false)) return AVBD_DEVICE_ERR_OOM;
			vk.destroyBuffer(vkStepDevice);
			vkStepDevice = next;
		}
		if(stagingBytes > vkStaging.size)
		{
			const size_t requested = PxMax(stagingBytes, vkStaging.size + vkStaging.size/2);
			gpudevice::VulkanBuffer next;
			if(!vk.createBuffer(next, requested, true)) return AVBD_DEVICE_ERR_OOM;
			if(preservePrefix && vkStaging.mapped)
			{
				PxMemCopy(next.mapped, vkStaging.mapped, preservePrefix);
				++grownBodyPrefixes;
			}
			vk.destroyBuffer(vkStaging);
			vkStaging = next;
		}
		return AVBD_DEVICE_OK;
	}

	PxU32 reserveVulkanResident(gpudevice::VulkanBuffer& buf, PxU32& cap, PxU32 count, bool valid, const PxArray<AvbdInputChunk>& shadow)
	{
		if(count <= cap) return AVBD_DEVICE_OK;
		const PxU32 nextCap = PxMax(count, cap + cap/2);
		gpudevice::VulkanBuffer next;
		if(!vk.createBuffer(next, size_t(nextCap)*sizeof(AvbdInputChunk), false)) return AVBD_DEVICE_ERR_OOM;
		if(valid && !shadow.empty() && buf.handle)
		{
			if(!vk.beginCommands()) { vk.destroyBuffer(next); return AVBD_DEVICE_ERR_UNKNOWN; }
			vk.cmdCopyBuffer(buf, 0, next, 0, size_t(shadow.size())*sizeof(AvbdInputChunk));
			if(!vk.submitAndWait()) { vk.destroyBuffer(next); return AVBD_DEVICE_ERR_UNKNOWN; }
		}
		vk.destroyBuffer(buf);
		buf = next;
		cap = nextCap;
		return AVBD_DEVICE_OK;
	}

	PxU32 predictVulkan(AvbdPredictionBatch& batch)
	{
		PxU32 count = 0;
		for(const auto& b : batch.bodies) count += b.core && !b.isKinematic;
		if(!count) return AVBD_DEVICE_OK;
#if PX_AVBD_CUDA_BACKEND
		if(manager)
		{
			if(!manager->contextIsValid()) return AVBD_DEVICE_ERR_INVALID_CONTEXT;
			PxScopedCudaLock lock(*manager);
			PxCudaContext& cuda = *manager->getCudaContext();
			if(cuda.isInAbortMode()) return cuda.getLastError().value;
		}
#endif
		PxU32 error = prepareVulkan(0, 0);
		if(error) return error;
		const size_t inBytes = size_t(count) * sizeof(AvbdPredictionInput);
		const size_t outOffset = (inBytes + vkAlign - 1) & ~(vkAlign - size_t(1));
		const size_t outBytes = size_t(count) * sizeof(AvbdPredictionResult);
		error = prepareVulkan(outOffset + outBytes, outOffset + outBytes);
		if(error) return error;
		auto* input = static_cast<AvbdPredictionInput*>(vkStaging.mapped);
		auto* result = reinterpret_cast<AvbdPredictionResult*>(static_cast<char*>(vkStaging.mapped) + outOffset);
		PxU32 index = 0;
		for(const auto& b : batch.bodies)
			if(b.core && !b.isKinematic)
			{
				PX_PLACEMENT_NEW(input + index, AvbdPredictionInput)(avbdPredictionInput(b));
				PX_PLACEMENT_NEW(result + index, AvbdPredictionResult);
				++index;
			}
		gpudevice::VulkanBufferBinding set0[3] = {
			{&vkDummyBuf, 0, 16}, {&vkDummyBuf, 0, 16}, {&vkDummyBuf, 0, 16}
		};
		gpudevice::VulkanBufferBinding set1[25];
		for(PxU32 i = 0; i < 25; ++i) set1[i] = {&vkDummyBuf, 0, 16};
		set1[0] = vkBind(vkStepDevice, 0, inBytes);
		set1[1] = vkBind(vkStepDevice, outOffset, outBytes);
		vk.updateStorageDescriptors(vkPipelines, 0, set0, 3);
		vk.updateStorageDescriptors(vkPipelines, 1, set1, 25);

		struct { AvbdSlangUniforms u; PxU32 count; } push = {};
		push.u.gravity = batch.gravity;
		push.u.dt = batch.dt;
		push.count = count;

		if(!vk.beginCommands()) return AVBD_DEVICE_ERR_UNKNOWN;
		vk.cmdCopyBuffer(vkStaging, 0, vkStepDevice, 0, inBytes);
		vk.cmdTransferToComputeBarrier();
		vk.cmdBindDescriptors(vkPipelines);
		vk.cmdDispatch(vkPipelines, Predict, 1 + (count - 1)/128, &push, sizeof(push));
		++vkDispatches;
		vk.cmdComputeToTransferBarrier();
		vk.cmdCopyBuffer(vkStepDevice, outOffset, vkStaging, outOffset, outBytes);
		if(!vk.submitAndWait()) return AVBD_DEVICE_ERR_UNKNOWN;

		index = 0;
		for(auto& b : batch.bodies)
			if(b.core && !b.isKinematic) avbdApplyPrediction(b, result[index++]);
		++launches;
		totalBodies += count;
		uploads += inBytes;
		downloads += outBytes;
		return AVBD_DEVICE_OK;
	}

	PxU32 solveVulkan(AvbdContactBatch& batch)
	{
#if PX_AVBD_CUDA_BACKEND
		if(manager)
		{
			if(!manager->contextIsValid()) return AVBD_DEVICE_ERR_INVALID_CONTEXT;
			PxScopedCudaLock lock(*manager);
			PxCudaContext& cuda = *manager->getCudaContext();
			if(cuda.isInAbortMode()) return cuda.getLastError().value;
		}
#endif
		const PxU32 write = 1 - committed;
		if(batch.times) batch.times->packStart = PxTime::getCurrentCounterValue();
		const bool traceMotion = std::getenv("PHYSX_AVBD_MOMENTUM_TRACE") != NULL;
		const PxU32 bodies = batch.bodies.size(), rows = batch.rows.size();
		const PxU32 stride = sizeof(AvbdDeviceContact)/sizeof(AvbdInputChunk);
		if(rows > PX_MAX_U32/stride) return AVBD_DEVICE_ERR_INVALID_VALUE;
		PxU32 error = prepareVulkan(0, 0);
		if(error) return error;
		const bool valid = residentValid;
		residentValid = false;
		const PxU32 knownRows = valid ? rowInput.shadow.size() : 0;
		const PxU32 knownGraph = valid ? graphInput.shadow.size() : 0;
		error = reserveVulkanResident(vkRowBuf, vkRowCap, rows*stride, valid, rowInput.shadow);
		if(!error) error = reserveVulkanResident(vkGraphBuf, vkGraphCap, schedule.words.size()/4, valid, graphInput.shadow);
		if(!error && historyCapacity[write] < batch.rows.size())
		{
			const PxU32 requested = PxMax(batch.rows.size(), historyCapacity[write] + historyCapacity[write]/2);
			gpudevice::VulkanBuffer next;
			if(!vk.createBuffer(next, size_t(requested)*sizeof(AvbdDeviceHistory), false)) return AVBD_DEVICE_ERR_OOM;
			vk.destroyBuffer(vkHistoryBuf[write]);
			vkHistoryBuf[write] = next;
			historyCapacity[write] = requested;
		}
		if(error) return error;

		PxU32 restored = 0;
		rowInput.shadow.resizeUninitialized(rows*stride);
		patches.clear();
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& warm = batch.warm[i];
			const PxU32 hostMatch = warm.deviceSlot;
			if(hostMatch != PX_MAX_U32 && hostMatch >= historyCount) return AVBD_DEVICE_ERR_INVALID_VALUE;
			const PxU32 match = hostMatch == PX_MAX_U32 ? hostMatch : committedRows[hostMatch];
			restored += match != PX_MAX_U32;
			const PxU32 slot = rowSlots[i];
			const auto end = schedule.edges[slot];
			if(!staged.empty())
			{
				auto& prepared = staged[i];
				auto& row = prepared.input;
				const bool remapped = row.bodies[0]!=end.a || row.bodies[1]!=end.b;
				row.bodies[0]=end.a; row.bodies[1]=end.b;
				if(valid && prepared.slot == slot && slot < knownRows/stride)
				{
					PxU32 changed = prepared.dirty | PxU32(remapped);
					const auto* bytes = reinterpret_cast<const PxU8*>(&row);
					while(changed)
					{
						const PxU32 j = PxLowestSetBit(changed);
						const PxU32 index = slot*stride+j;
						auto& dst = rowInput.shadow[index];
						PxMemCopy(&dst,bytes + j*sizeof(dst),sizeof(dst));
						patches.pushBack({dst,index});
						changed &= changed-1;
					}
				}
				else rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
			else
			{
				const AvbdDeviceContact row = contactInput(batch.bodies,static_cast<const AvbdRows&>(batch.rows)[i],warm,end,match);
				rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
		}
		const PxU32 rowPatches = patches.size();
		if(!valid || schedule.revision != uploadedRevision)
		{
			const PxU32 chunks = schedule.words.size()/4;
			graphInput.shadow.resizeUninitialized(chunks);
			if(!valid || schedule.rebased || schedule.revision != uploadedRevision+1)
				graphInput.encode(0, schedule.words.begin(), chunks, knownGraph, patches);
			else
				for(PxU32 c : schedule.changedChunks)
					graphInput.encode(c,schedule.words.begin()+4*c,1,knownGraph,patches);
		}
		const PxU32 patchCount = patches.size();
		const ContactLayout layout(0, batch, patchCount, traceMotion, vkAlign);
		const size_t inputSpan = (size_t(bodies)*sizeof(AvbdPredictionInput) + vkAlign - 1) & ~(vkAlign - size_t(1));
		const size_t bodyPrefix = inputSpan + size_t(bodies)*sizeof(AvbdVelocityLimits);
		error = prepareVulkan(layout.bytes, layout.outputEnd, directBodyUpload ? bodyPrefix : 0);
		if(error) return error;

		ContactLayout staging(reinterpret_cast<size_t>(vkStaging.mapped), batch, patchCount, traceMotion, vkAlign);
		auto& h = staging.view;
		if(patchCount) PxMemCopy(staging.patches, patches.begin(), size_t(patchCount)*sizeof(AvbdInputPatch));
		if(!directBodyUpload)
		{
			PxMemCopy(h.input, collectedInputs.begin(), size_t(bodies)*sizeof(*h.input));
			PxMemCopy(h.limits, collectedLimits.begin(), size_t(bodies)*sizeof(*h.limits));
		}
		*h.invalid = 0;
		if(batch.hostAssemblyStart)
		{
			const auto& f = PxTime::getBootCounterFrequency();
			const double us = double(PxTime::getCurrentCounterValue()-batch.hostAssemblyStart)*double(f.mNumerator)/double(f.mDenominator)*.01;
			if(assemblyUs.size()<128) assemblyUs.pushBack(us);
			else assemblyUs[contactSteps%128]=us;
		}
		if(batch.times) batch.times->uploadReady = PxTime::getCurrentCounterValue();

		// Update Descriptor Set 0 (patch stream + chunk views) and Set 1 (AvbdBuffers).
		const auto off = [](const void* p) { return reinterpret_cast<size_t>(p); };
		gpudevice::VulkanBufferBinding set0[3] = {
			vkBind(vkStepDevice, off(layout.patches), size_t(patchCount)*sizeof(AvbdInputPatch)),
			vkBind(vkRowBuf, 0, vkRowBuf.size),
			vkBind(vkGraphBuf, 0, vkGraphBuf.size)
		};
		gpudevice::VulkanBufferBinding set1[25] = {
			vkBind(vkStepDevice, off(layout.view.input), size_t(bodies)*sizeof(AvbdPredictionInput)),
			{&vkDummyBuf, 0, 16}, // output (only used in predict)
			vkBind(vkRowBuf, 0, vkRowBuf.size),
			vkBind(vkGraphBuf, size_t(schedule.offsetIndex)*4, 0),
			vkBind(vkGraphBuf, size_t(schedule.incidentIndex)*4, 0),
			vkBind(vkGraphBuf, size_t(schedule.blockIndex)*4, 0),
			vkBind(vkStepDevice, off(layout.view.motion), size_t(bodies)*sizeof(AvbdInertialMotion)),
			vkBind(vkStepDevice, off(layout.view.metric), size_t(bodies)*sizeof(AvbdInertialMetric)),
			vkBind(vkStepDevice, off(layout.view.poses), size_t(bodies)*sizeof(PxTransform)),
			vkBind(vkStepDevice, off(layout.view.dual), size_t(rows)*sizeof(AvbdDeviceDual)),
			vkBind(vkStepDevice, off(layout.view.invalid), sizeof(PxU32)),
			vkBind(vkHistoryBuf[committed], 0, vkHistoryBuf[committed].size),
			vkBind(vkHistoryBuf[write], 0, vkHistoryBuf[write].size),
			vkBind(vkStepDevice, off(layout.view.limits), size_t(bodies)*sizeof(AvbdVelocityLimits)),
			vkBind(vkStepDevice, off(layout.view.velocity), size_t(bodies)*sizeof(AvbdVelocityPair)),
			vkBind(vkStepDevice, off(layout.view.points), size_t(rows)*sizeof(AvbdVelocityPoint)),
			vkBind(vkStepDevice, off(layout.view.material), size_t(rows)*sizeof(AvbdMaterialRow)),
			vkBind(vkStepDevice, off(layout.view.impulses), size_t(rows)*sizeof(PxReal)),
			vkBind(vkGraphBuf, size_t(schedule.colorIndex)*4, 0),
			vkBind(vkGraphBuf, size_t(schedule.orderIndex)*4, 0),
			vkBind(vkGraphBuf, size_t(schedule.islandIndex)*4, 0),
			vkBind(vkGraphBuf, size_t(schedule.rowColorIndex)*4, 0),
			vkBind(vkStepDevice, off(layout.view.activeThrough), 2*sizeof(PxU32)),
			vkBind(vkGraphBuf, size_t(schedule.tileIndex)*4, 0),
			{&vkDummyBuf, 0, 16} // gridSync (unused in Vulkan)
		};
		vk.updateStorageDescriptors(vkPipelines, 0, set0, 3);
		vk.updateStorageDescriptors(vkPipelines, 1, set1, 25);

		AvbdSlangUniforms uniforms;
		uniforms.gravity = batch.gravity;
		uniforms.dt = batch.dt;
		uniforms.beta = batch.beta;
		uniforms.bounceThreshold = batch.bounceThreshold;

		struct Push1 { AvbdSlangUniforms u; PxU32 a; };
		struct Push2 { AvbdSlangUniforms u; PxU32 a, b; };
		struct Push4 { AvbdSlangUniforms u; PxU32 a, b, c, d; };
		struct PushPredict { AvbdSlangUniforms u; PxU32 count; PxVec3 gravity; PxU32 patchCount; PxU32 rowPatches; };

		auto dispatch128 = [&](Entry entry, PxU32 n, const void* push, PxU32 pushBytes) {
			if(!n) return;
			vk.cmdDispatch(vkPipelines, entry, 1 + (n - 1)/128, push, pushBytes);
			++vkDispatches;
		};

		if(!vk.beginCommands()) return AVBD_DEVICE_ERR_UNKNOWN;
		vk.cmdCopyBuffer(vkStaging, 0, vkStepDevice, 0, layout.inputBytes);
		vk.cmdTransferToComputeBarrier();
		vk.cmdBindDescriptors(vkPipelines);

		{
			PushPredict p = {uniforms, bodies, batch.gravity, patchCount, rowPatches};
			dispatch128(ContactPredict, PxMax(bodies, patchCount), &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		{
			Push1 p = {uniforms, rows};
			dispatch128(Condition, rows, &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		const PxU32 colors = schedule.primal.size() - 1;
		for(PxU32 sweep = 0; sweep < batch.iterations; ++sweep)
		{
			for(PxU32 c = 0; c < colors; ++c)
			{
				const PxU32 begin = schedule.primal[c], count = schedule.primal[c + 1] - begin;
				if(count)
				{
					Push2 p = {uniforms, begin, count};
					dispatch128(Primal, count, &p, sizeof(p));
					vk.cmdComputeToComputeBarrier();
				}
			}
			Push1 p = {uniforms, rows};
			dispatch128(Dual, rows, &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		{
			Push1 p = {uniforms, bodies};
			dispatch128(VelocityStart, bodies, &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		{
			Push1 p = {uniforms, rows};
			dispatch128(VelocityPrepare, rows, &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		const PxU32 islands = schedule.smallIslands;
		if(islands)
		{
			Push1 p = {uniforms, islands};
			dispatch128(VelocityIslands, islands, &p, sizeof(p));
			vk.cmdComputeToComputeBarrier();
		}
		if(schedule.tileCount)
		{
			vk.cmdDispatch(vkPipelines, VelocityTiles, schedule.tileCount, &uniforms, sizeof(uniforms));
			++vkDispatches;
			vk.cmdComputeToComputeBarrier();
		}
		// Vulkan never uses cooperative grid spin; multi-block components always
		// run the portable multi-pass avbdVelocityColor + avbdVelocityCheck path.
		for(PxU32 phase = 0; !schedule.colors.empty() && phase < 3; ++phase)
		{
			const PxU32 iterations = phase == 0 ? 1 : AVBD_MATERIAL_MAX_ITERS;
			for(PxU32 it = 1; it <= iterations; ++it)
			{
				for(PxU32 c = 0; c + 1 < schedule.colors.size(); ++c)
				{
					const PxU32 begin = schedule.colors[c], count = schedule.colors[c + 1] - begin;
					if(count)
					{
						Push4 p = {uniforms, begin, count, phase, it};
						dispatch128(VelocityColor, count, &p, sizeof(p));
						vk.cmdComputeToComputeBarrier();
					}
				}
				if(phase && (it & (it - 1)) == 0 && it < iterations)
				{
					const PxU32 begin = schedule.colors[0], count = rows - begin;
					if(count)
					{
						Push4 p = {uniforms, begin, count, phase, it};
						dispatch128(VelocityCheck, count, &p, sizeof(p));
						vk.cmdComputeToComputeBarrier();
					}
				}
			}
		}
		{
			Push2 p = {uniforms, bodies, rows};
			dispatch128(VelocityFinish, PxMax(bodies, rows), &p, sizeof(p));
		}
		const size_t outStart = off(layout.view.invalid);
		const size_t outBytes = layout.outputEnd - outStart;
		vk.cmdComputeToTransferBarrier();
		vk.cmdCopyBuffer(vkStepDevice, outStart, vkStaging, outStart, outBytes);

		if(batch.times) batch.times->enqueued = PxTime::getCurrentCounterValue();
		if(!vk.submitAndWait()) return AVBD_DEVICE_ERR_UNKNOWN;
		if(batch.times) batch.times->readbackReady = PxTime::getCurrentCounterValue();
		uploads += layout.inputBytes;
		downloads += outBytes;

		if(*h.invalid) { batch.invalidOutput = true; return AVBD_DEVICE_ERR_INVALID_VALUE; }
		for(PxU32 i = 0; i < bodies; ++i)
		{
			auto& b = batch.bodies[i];
			const PxU32 slot = bodySlots[i];
			PxTransform pose;
			AvbdVelocityPair velocity;
			PxMemCopy(&pose, h.poses+slot, sizeof(pose));
			PxMemCopy(&velocity, h.velocity+slot, sizeof(velocity));
			if(traceMotion)
			{
				AvbdInertialMotion motion;
				PxMemCopy(&motion, h.motion+slot, sizeof(motion));
				avbdApplyInertialMotion(b, motion);
			}
			b.p = pose.p;
			b.q = pose.q;
			b.outputLinVel = velocity.linear;
			b.outputAngVel = velocity.angular;
		}
		batch.materialImpulses = h.impulses;
		if(!rowsBySlot.empty())
		{
			reportImpulses.resizeUninitialized(rows);
			for(PxU32 i = 0; i < rows; ++i) reportImpulses[i] = h.impulses[rowSlots[i]];
			batch.materialImpulses = reportImpulses.begin();
		}
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& d = h.dual[rowSlots[i]];
			auto& s = batch.rows[i].scalar();
			auto& w = batch.warm[i];
			w.lambda = s.lambda = d.force.x;
			w.lambdaT0 = s.lambdaT0 = d.force.y;
			w.lambdaT1 = s.lambdaT1 = d.force.z;
			w.rho = s.rho = d.penalty.x;
			w.rhoT0 = s.rhoT0 = d.penalty.y;
			w.rhoT1 = s.rhoT1 = d.penalty.z;
			w.t0 = s.t0;
			w.t1 = s.t1;
			w.stick = PxU8(d.stick);
			w.deviceSlot = i;
		}
		++launches;
		totalBodies += bodies;
		committed = write;
		if(!mapsCurrent) { committedRows = rowSlots; mapsCurrent = true; }
		residentValid = true;
		uploadedRevision = schedule.revision;
		rowPatchBytes += size_t(rowPatches)*sizeof(AvbdInputPatch);
		graphPatchBytes += size_t(patchCount-rowPatches)*sizeof(AvbdInputPatch);
		historyCount = rows;
		historyReads += restored;
		velocityIslands += islands;
		coloredRows += rows-schedule.smallEnd;
		tileComponents += schedule.tileCount;
		if(!schedule.colors.empty()) multiBlockRows += rows-schedule.colors[0];
		directBodyUploads += directBodyUpload;
		hostPackSteps += batch.packRanges != 0;
		hostPackRanges += batch.packRanges;
		++contactSteps;
		contactRows += rows;
		sweeps += batch.iterations;
		primalBatches += colors * batch.iterations;
		maxColors = PxMax(maxColors, colors);
		if(batch.times) batch.times->scatterEnd = PxTime::getCurrentCounterValue();
		return AVBD_DEVICE_OK;
	}
#endif
#ifdef PX_AVBD_SLANG_WEBGPU
	gpudevice::WebGpuComputeDevice wgpu;
	gpudevice::WebGpuPipelineSet wgpuPipelines;
	gpudevice::WebGpuBuffer wgpuDummyBuf, wgpuUniformBuf, wgpuStepDevice, wgpuReadbackBuf, wgpuRowBuf, wgpuGraphBuf, wgpuHistoryBuf[2];
	PxArray<PxU8> wgpuInputStaging, wgpuOutputStaging, wgpuUniformHost;
	PxU32 wgpuRowCap = 0, wgpuGraphCap = 0;
	size_t wgpuAlign = 256, wgpuUniformAlign = 256;

	gpudevice::WebGpuBufferBinding wgpuDummySlot(PxU32 slotIndex) const
	{
		return {&wgpuDummyBuf, size_t(slotIndex) * 256u, 256u};
	}

	gpudevice::WebGpuBufferBinding wgpuBindSlice(const gpudevice::WebGpuBuffer& buf, size_t offset, size_t bytes, PxU32 slotIndex) const
	{
		if(!bytes || !buf.handle || offset >= buf.size) return wgpuDummySlot(slotIndex);
		const size_t avail = buf.size - offset;
		const size_t r = bytes < avail ? bytes : avail;
		if(!r) return wgpuDummySlot(slotIndex);
		return {&buf, offset, r};
	}

	gpudevice::WebGpuBufferBinding wgpuBindWhole(const gpudevice::WebGpuBuffer& buf, PxU32 slotIndex) const
	{
		if(!buf.handle || !buf.size) return wgpuDummySlot(slotIndex);
		return {&buf, 0, buf.size};
	}

	PxU32 appendWgslUniform(Entry entry, const AvbdSlangUniforms& u,
		PxU32 s0 = 0, PxU32 s1 = 0, PxU32 s2 = 0, PxU32 s3 = 0, const PxVec3* predictGravity = nullptr)
	{
		const auto& meta = gAvbdWgslKernels[entry];
		const PxU32 dynOffset = wgpuUniformHost.size();
		const PxU32 slotBytes = PxU32((size_t(meta.uniformBytes) > wgpuUniformAlign ? size_t(meta.uniformBytes) : wgpuUniformAlign));
		const PxU32 alignedSlot = (slotBytes + PxU32(wgpuUniformAlign) - 1u) & ~(PxU32(wgpuUniformAlign) - 1u);
		wgpuUniformHost.resize(dynOffset + alignedSlot, 0);
		PxU8* base = wgpuUniformHost.begin() + dynOffset;
		const PxU32 uOff = meta.uniformsOffset;
		PxMemCopy(base + uOff + 0u, &u.gravity, sizeof(PxVec3));
		PxMemCopy(base + uOff + 16u, &u.dt, sizeof(float));
		PxMemCopy(base + uOff + 20u, &u.beta, sizeof(float));
		PxMemCopy(base + uOff + 24u, &u.bounceThreshold, sizeof(float));
		const PxU32 scalars[4] = {s0, s1, s2, s3};
		for(PxU32 i = 0; i < 4; ++i)
		{
			if(meta.scalarOffsets[i] != 0xffffu)
				PxMemCopy(base + meta.scalarOffsets[i], &scalars[i], sizeof(PxU32));
		}
		if(predictGravity && meta.predictGravityOffset != 0xffffu)
			PxMemCopy(base + meta.predictGravityOffset, predictGravity, sizeof(PxVec3));
		return dynOffset;
	}

	PxU32 prepareWebGpu(size_t deviceBytes, size_t inputStagingBytes, size_t readbackBytes, size_t preservePrefix = 0)
	{
		if(!wgpu.isInitialized())
		{
			if(!wgpu.initialize()) return AVBD_DEVICE_ERR_INVALID_VALUE;
			wgpuAlign = wgpu.minStorageBufferOffsetAlignment() > 256 ? wgpu.minStorageBufferOffsetAlignment() : 256;
			wgpuUniformAlign = wgpu.minUniformBufferOffsetAlignment() > 256 ? wgpu.minUniformBufferOffsetAlignment() : 256;
			schedule.maxTileCap = 256;
			if(!wgpu.createBuffer(wgpuDummyBuf, 8192, gpudevice::WebGpuComputeDevice::eStorage))
				return AVBD_DEVICE_ERR_OOM;
			gpudevice::WebGpuKernelDesc descs[EntryCount] = {};
			gpudevice::WebGpuBindingSlot slotStorage[EntryCount][gpudevice::WebGpuPipelineSet::kMaxSlotsPerKernel] = {};
			for(PxU32 i = 0; i < EntryCount; ++i)
			{
				const auto& meta = gAvbdWgslKernels[i];
				descs[i].entryName = meta.entryName;
				descs[i].wgslCode = meta.wgslCode;
				descs[i].bindingCount = meta.bindingCount;
				for(PxU32 s = 0; s < meta.bindingCount; ++s)
				{
					slotStorage[i][s].group = meta.bindings[s].group;
					slotStorage[i][s].binding = meta.bindings[s].binding;
					slotStorage[i][s].slot = meta.bindings[s].slot;
					slotStorage[i][s].isUniform = meta.bindings[s].isUniform != 0;
				}
				descs[i].bindings = meta.bindingCount ? slotStorage[i] : nullptr;
			}
			if(!wgpu.createPipelineSet(descs, EntryCount, PxU32(wgpuUniformAlign), wgpuPipelines))
				return AVBD_DEVICE_ERR_INVALID_VALUE;
		}
		if(deviceBytes > wgpuStepDevice.size)
		{
			const size_t requested = PxMax(deviceBytes, wgpuStepDevice.size + wgpuStepDevice.size/2);
			gpudevice::WebGpuBuffer next;
			const uint32_t flags = gpudevice::WebGpuComputeDevice::eStorage |
				gpudevice::WebGpuComputeDevice::eCopySrc | gpudevice::WebGpuComputeDevice::eCopyDst;
			if(!wgpu.createBuffer(next, requested, flags)) return AVBD_DEVICE_ERR_OOM;
			wgpu.destroyBuffer(wgpuStepDevice);
			wgpuStepDevice = next;
		}
		if(inputStagingBytes > wgpuInputStaging.size())
		{
			const PxU32 curSize = wgpuInputStaging.size();
			const PxU32 requested = PxMax(PxU32(inputStagingBytes), curSize + curSize/2);
			PxArray<PxU8> next;
			next.resizeUninitialized(requested);
			if(preservePrefix && curSize >= preservePrefix)
			{
				PxMemCopy(next.begin(), wgpuInputStaging.begin(), preservePrefix);
				++grownBodyPrefixes;
			}
			wgpuInputStaging.swap(next);
		}
		if(readbackBytes > wgpuReadbackBuf.size)
		{
			const size_t requested = PxMax(readbackBytes, wgpuReadbackBuf.size + wgpuReadbackBuf.size/2);
			gpudevice::WebGpuBuffer next;
			const uint32_t flags = gpudevice::WebGpuComputeDevice::eCopyDst | gpudevice::WebGpuComputeDevice::eMapRead;
			if(!wgpu.createBuffer(next, requested, flags)) return AVBD_DEVICE_ERR_OOM;
			wgpu.destroyBuffer(wgpuReadbackBuf);
			wgpuReadbackBuf = next;
		}
		if(readbackBytes > wgpuOutputStaging.size())
			wgpuOutputStaging.resizeUninitialized(PxU32(readbackBytes));
		return AVBD_DEVICE_OK;
	}

	PxU32 ensureWebGpuUniformBuffer(size_t bytes)
	{
		if(bytes <= wgpuUniformBuf.size) return AVBD_DEVICE_OK;
		const size_t requested = PxMax(bytes, wgpuUniformBuf.size + wgpuUniformBuf.size/2);
		gpudevice::WebGpuBuffer next;
		const uint32_t flags = gpudevice::WebGpuComputeDevice::eUniform | gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!wgpu.createBuffer(next, requested, flags)) return AVBD_DEVICE_ERR_OOM;
		wgpu.destroyBuffer(wgpuUniformBuf);
		wgpuUniformBuf = next;
		return AVBD_DEVICE_OK;
	}

	PxU32 reserveWebGpuResident(gpudevice::WebGpuBuffer& buf, PxU32& cap, PxU32 count, bool valid, const PxArray<AvbdInputChunk>& shadow)
	{
		if(count <= cap) return AVBD_DEVICE_OK;
		const PxU32 nextCap = PxMax(count, cap + cap/2);
		gpudevice::WebGpuBuffer next;
		const uint32_t flags = gpudevice::WebGpuComputeDevice::eStorage |
			gpudevice::WebGpuComputeDevice::eCopySrc | gpudevice::WebGpuComputeDevice::eCopyDst;
		if(!wgpu.createBuffer(next, size_t(nextCap)*sizeof(AvbdInputChunk), flags)) return AVBD_DEVICE_ERR_OOM;
		if(valid && !shadow.empty() && buf.handle)
		{
			if(!wgpu.beginCommands()) { wgpu.destroyBuffer(next); return AVBD_DEVICE_ERR_UNKNOWN; }
			wgpu.cmdCopyBuffer(buf, 0, next, 0, size_t(shadow.size())*sizeof(AvbdInputChunk));
			if(!wgpu.submitAndWait()) { wgpu.destroyBuffer(next); return AVBD_DEVICE_ERR_UNKNOWN; }
		}
		wgpu.destroyBuffer(buf);
		buf = next;
		cap = nextCap;
		return AVBD_DEVICE_OK;
	}

	PxU32 predictWebGpu(AvbdPredictionBatch& batch)
	{
		PxU32 count = 0;
		for(const auto& b : batch.bodies) count += b.core && !b.isKinematic;
		if(!count) return AVBD_DEVICE_OK;
#if PX_AVBD_CUDA_BACKEND
		if(manager)
		{
			if(!manager->contextIsValid()) return AVBD_DEVICE_ERR_INVALID_CONTEXT;
			PxScopedCudaLock lock(*manager);
			PxCudaContext& cuda = *manager->getCudaContext();
			if(cuda.isInAbortMode()) return cuda.getLastError().value;
		}
#endif
		PxU32 error = prepareWebGpu(0, 0, 0);
		if(error) return error;
		const size_t inBytes = size_t(count) * sizeof(AvbdPredictionInput);
		const size_t outOffset = (inBytes + wgpuAlign - 1) & ~(wgpuAlign - size_t(1));
		const size_t outBytes = size_t(count) * sizeof(AvbdPredictionResult);
		error = prepareWebGpu(outOffset + outBytes, inBytes, outBytes);
		if(error) return error;
		auto* input = reinterpret_cast<AvbdPredictionInput*>(wgpuInputStaging.begin());
		PxU32 index = 0;
		for(const auto& b : batch.bodies)
			if(b.core && !b.isKinematic)
				PX_PLACEMENT_NEW(input + index++, AvbdPredictionInput)(avbdPredictionInput(b));

		AvbdSlangUniforms uniforms;
		uniforms.gravity = batch.gravity;
		uniforms.dt = batch.dt;
		wgpuUniformHost.clear();
		const PxU32 uOff = appendWgslUniform(Predict, uniforms, count);
		error = ensureWebGpuUniformBuffer(wgpuUniformHost.size());
		if(error) return error;

		gpudevice::WebGpuBufferBinding set0[3] = {
			wgpuDummySlot(25), wgpuDummySlot(26), wgpuDummySlot(27)
		};
		gpudevice::WebGpuBufferBinding set1[25];
		for(PxU32 i = 0; i < 25; ++i) set1[i] = wgpuDummySlot(i);
		set1[0] = wgpuBindSlice(wgpuStepDevice, 0, inBytes, 0);
		set1[1] = wgpuBindSlice(wgpuStepDevice, outOffset, outBytes, 1);

		if(!wgpu.updateBindGroups(wgpuPipelines, wgpuUniformBuf, set1, 25, set0, 100, 3))
			return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.writeBuffer(wgpuStepDevice, 0, wgpuInputStaging.begin(), inBytes)) return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.writeBuffer(wgpuUniformBuf, 0, wgpuUniformHost.begin(), wgpuUniformHost.size())) return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.beginCommands()) return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.beginComputePass()) return AVBD_DEVICE_ERR_UNKNOWN;
		wgpu.cmdDispatch(wgpuPipelines, Predict, 1 + (count - 1)/128, uOff);
		wgpu.endComputePass();
		wgpu.cmdCopyBuffer(wgpuStepDevice, outOffset, wgpuReadbackBuf, 0, outBytes);
		if(!wgpu.submitAndWait()) return AVBD_DEVICE_ERR_UNKNOWN;
		++wgpuDispatches;
		if(!wgpu.readBuffer(wgpuReadbackBuf, 0, wgpuOutputStaging.begin(), outBytes)) return AVBD_DEVICE_ERR_UNKNOWN;

		const auto* result = reinterpret_cast<const AvbdPredictionResult*>(wgpuOutputStaging.begin());
		index = 0;
		for(auto& b : batch.bodies)
			if(b.core && !b.isKinematic) avbdApplyPrediction(b, result[index++]);
		++launches;
		totalBodies += count;
		uploads += inBytes;
		downloads += outBytes;
		return AVBD_DEVICE_OK;
	}

	PxU32 solveWebGpu(AvbdContactBatch& batch)
	{
#if PX_AVBD_CUDA_BACKEND
		if(manager)
		{
			if(!manager->contextIsValid()) return AVBD_DEVICE_ERR_INVALID_CONTEXT;
			PxScopedCudaLock lock(*manager);
			PxCudaContext& cuda = *manager->getCudaContext();
			if(cuda.isInAbortMode()) return cuda.getLastError().value;
		}
#endif
		const PxU32 write = 1 - committed;
		if(batch.times) batch.times->packStart = PxTime::getCurrentCounterValue();
		const bool traceMotion = std::getenv("PHYSX_AVBD_MOMENTUM_TRACE") != NULL;
		const PxU32 bodies = batch.bodies.size(), rows = batch.rows.size();
		const PxU32 stride = sizeof(AvbdDeviceContact)/sizeof(AvbdInputChunk);
		if(rows > PX_MAX_U32/stride) return AVBD_DEVICE_ERR_INVALID_VALUE;
		PxU32 error = prepareWebGpu(0, 0, 0);
		if(error) return error;
		const bool valid = residentValid;
		residentValid = false;
		const PxU32 knownRows = valid ? rowInput.shadow.size() : 0;
		const PxU32 knownGraph = valid ? graphInput.shadow.size() : 0;
		error = reserveWebGpuResident(wgpuRowBuf, wgpuRowCap, rows*stride, valid, rowInput.shadow);
		if(!error) error = reserveWebGpuResident(wgpuGraphBuf, wgpuGraphCap, schedule.words.size()/4, valid, graphInput.shadow);
		if(!error && historyCapacity[write] < batch.rows.size())
		{
			const PxU32 requested = PxMax(batch.rows.size(), historyCapacity[write] + historyCapacity[write]/2);
			gpudevice::WebGpuBuffer next;
			const uint32_t flags = gpudevice::WebGpuComputeDevice::eStorage |
				gpudevice::WebGpuComputeDevice::eCopySrc | gpudevice::WebGpuComputeDevice::eCopyDst;
			if(!wgpu.createBuffer(next, size_t(requested)*sizeof(AvbdDeviceHistory), flags)) return AVBD_DEVICE_ERR_OOM;
			wgpu.destroyBuffer(wgpuHistoryBuf[write]);
			wgpuHistoryBuf[write] = next;
			historyCapacity[write] = requested;
		}
		if(error) return error;

		PxU32 restored = 0;
		rowInput.shadow.resizeUninitialized(rows*stride);
		patches.clear();
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& warm = batch.warm[i];
			const PxU32 hostMatch = warm.deviceSlot;
			if(hostMatch != PX_MAX_U32 && hostMatch >= historyCount) return AVBD_DEVICE_ERR_INVALID_VALUE;
			const PxU32 match = hostMatch == PX_MAX_U32 ? hostMatch : committedRows[hostMatch];
			restored += match != PX_MAX_U32;
			const PxU32 slot = rowSlots[i];
			const auto end = schedule.edges[slot];
			if(!staged.empty())
			{
				auto& prepared = staged[i];
				auto& row = prepared.input;
				const bool remapped = row.bodies[0]!=end.a || row.bodies[1]!=end.b;
				row.bodies[0]=end.a; row.bodies[1]=end.b;
				if(valid && prepared.slot == slot && slot < knownRows/stride)
				{
					PxU32 changed = prepared.dirty | PxU32(remapped);
					const auto* bytes = reinterpret_cast<const PxU8*>(&row);
					while(changed)
					{
						const PxU32 j = PxLowestSetBit(changed);
						const PxU32 index = slot*stride+j;
						auto& dst = rowInput.shadow[index];
						PxMemCopy(&dst,bytes + j*sizeof(dst),sizeof(dst));
						patches.pushBack({dst,index});
						changed &= changed-1;
					}
				}
				else rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
			else
			{
				const AvbdDeviceContact row = contactInput(batch.bodies,static_cast<const AvbdRows&>(batch.rows)[i],warm,end,match);
				rowInput.encode(slot*stride,&row,stride,knownRows,patches);
			}
		}
		const PxU32 rowPatches = patches.size();
		if(!valid || schedule.revision != uploadedRevision)
		{
			const PxU32 chunks = schedule.words.size()/4;
			graphInput.shadow.resizeUninitialized(chunks);
			if(!valid || schedule.rebased || schedule.revision != uploadedRevision+1)
				graphInput.encode(0, schedule.words.begin(), chunks, knownGraph, patches);
			else
				for(PxU32 c : schedule.changedChunks)
					graphInput.encode(c,schedule.words.begin()+4*c,1,knownGraph,patches);
		}
		const PxU32 patchCount = patches.size();
		const ContactLayout layout(0, batch, patchCount, traceMotion, wgpuAlign);
		const auto off = [](const void* p) { return reinterpret_cast<size_t>(p); };
		const size_t inputSpan = (size_t(bodies)*sizeof(AvbdPredictionInput) + wgpuAlign - 1) & ~(wgpuAlign - size_t(1));
		const size_t bodyPrefix = inputSpan + size_t(bodies)*sizeof(AvbdVelocityLimits);
		const size_t outStart = off(layout.view.invalid);
		const size_t outBytes = layout.outputEnd - outStart;
		error = prepareWebGpu(layout.bytes, layout.inputBytes, outBytes, directBodyUpload ? bodyPrefix : 0);
		if(error) return error;

		ContactLayout staging(reinterpret_cast<size_t>(wgpuInputStaging.begin()), batch, patchCount, traceMotion, wgpuAlign);
		auto& h = staging.view;
		if(patchCount) PxMemCopy(staging.patches, patches.begin(), size_t(patchCount)*sizeof(AvbdInputPatch));
		if(!directBodyUpload)
		{
			PxMemCopy(h.input, collectedInputs.begin(), size_t(bodies)*sizeof(*h.input));
			PxMemCopy(h.limits, collectedLimits.begin(), size_t(bodies)*sizeof(*h.limits));
		}
		*h.invalid = 0;
		if(batch.hostAssemblyStart)
		{
			const auto& f = PxTime::getBootCounterFrequency();
			const double us = double(PxTime::getCurrentCounterValue()-batch.hostAssemblyStart)*double(f.mNumerator)/double(f.mDenominator)*.01;
			if(assemblyUs.size()<128) assemblyUs.pushBack(us);
			else assemblyUs[contactSteps%128]=us;
		}
		if(batch.times) batch.times->uploadReady = PxTime::getCurrentCounterValue();

		const PxU32 wordCount = schedule.words.size();
		const auto graphSpanBytes = [&](PxU32 firstWord, PxU32 endWord) -> size_t {
			return endWord > firstWord ? size_t(endWord - firstWord) * 4u : 0u;
		};
		gpudevice::WebGpuBufferBinding set0[3] = {
			wgpuBindSlice(wgpuStepDevice, off(layout.patches), size_t(patchCount)*sizeof(AvbdInputPatch), 25),
			wgpuBindWhole(wgpuRowBuf, 26),
			wgpuBindWhole(wgpuGraphBuf, 27)
		};
		gpudevice::WebGpuBufferBinding set1[25] = {
			wgpuBindSlice(wgpuStepDevice, off(layout.view.input), size_t(bodies)*sizeof(AvbdPredictionInput), 0),
			wgpuDummySlot(1), // output (predict only)
			wgpuBindWhole(wgpuRowBuf, 2),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.offsetIndex)*4, graphSpanBytes(schedule.offsetIndex, schedule.incidentIndex), 3),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.incidentIndex)*4, graphSpanBytes(schedule.incidentIndex, schedule.blockIndex), 4),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.blockIndex)*4, graphSpanBytes(schedule.blockIndex, schedule.colorIndex), 5),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.motion), size_t(bodies)*sizeof(AvbdInertialMotion), 6),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.metric), size_t(bodies)*sizeof(AvbdInertialMetric), 7),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.poses), size_t(bodies)*sizeof(PxTransform), 8),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.dual), size_t(rows)*sizeof(AvbdDeviceDual), 9),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.invalid), sizeof(PxU32), 10),
			wgpuBindWhole(wgpuHistoryBuf[committed], 11),
			wgpuBindWhole(wgpuHistoryBuf[write], 12),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.limits), size_t(bodies)*sizeof(AvbdVelocityLimits), 13),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.velocity), size_t(bodies)*sizeof(AvbdVelocityPair), 14),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.points), size_t(rows)*sizeof(AvbdVelocityPoint), 15),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.material), size_t(rows)*sizeof(AvbdMaterialRow), 16),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.impulses), size_t(rows)*sizeof(PxReal), 17),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.colorIndex)*4, graphSpanBytes(schedule.colorIndex, schedule.tileIndex), 18),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.orderIndex)*4, graphSpanBytes(schedule.orderIndex, schedule.islandIndex), 19),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.islandIndex)*4, graphSpanBytes(schedule.islandIndex, wordCount), 20),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.rowColorIndex)*4, graphSpanBytes(schedule.rowColorIndex, schedule.orderIndex), 21),
			wgpuBindSlice(wgpuStepDevice, off(layout.view.activeThrough), 2*sizeof(PxU32), 22),
			wgpuBindSlice(wgpuGraphBuf, size_t(schedule.tileIndex)*4, graphSpanBytes(schedule.tileIndex, schedule.rowColorIndex), 23),
			wgpuDummySlot(24) // gridSync (CUDA only)
		};

		AvbdSlangUniforms uniforms;
		uniforms.gravity = batch.gravity;
		uniforms.dt = batch.dt;
		uniforms.beta = batch.beta;
		uniforms.bounceThreshold = batch.bounceThreshold;

		struct WgpuDispatch { Entry entry; PxU32 groups; PxU32 dynOffset; };
		PxArray<WgpuDispatch> dispatches;
		wgpuUniformHost.clear();
		auto queue128 = [&](Entry entry, PxU32 n, PxU32 s0, PxU32 s1 = 0, PxU32 s2 = 0, PxU32 s3 = 0, const PxVec3* g = nullptr) {
			if(!n) return;
			dispatches.pushBack({entry, 1u + (n - 1u)/128u, appendWgslUniform(entry, uniforms, s0, s1, s2, s3, g)});
		};

		queue128(ContactPredict, PxMax(bodies, patchCount), bodies, patchCount, rowPatches, 0, &batch.gravity);
		queue128(Condition, rows, rows);
		const PxU32 colors = schedule.primal.size() - 1;
		for(PxU32 sweep = 0; sweep < batch.iterations; ++sweep)
		{
			for(PxU32 c = 0; c < colors; ++c)
			{
				const PxU32 begin = schedule.primal[c], count = schedule.primal[c + 1] - begin;
				if(count) queue128(Primal, count, begin, count);
			}
			queue128(Dual, rows, rows);
		}
		queue128(VelocityStart, bodies, bodies);
		queue128(VelocityPrepare, rows, rows);
		const PxU32 islands = schedule.smallIslands;
		if(islands) queue128(VelocityIslands, islands, islands);
		if(schedule.tileCount)
			dispatches.pushBack({VelocityTiles, schedule.tileCount, appendWgslUniform(VelocityTiles, uniforms)});
		for(PxU32 phase = 0; !schedule.colors.empty() && phase < 3; ++phase)
		{
			const PxU32 iterations = phase == 0 ? 1 : AVBD_MATERIAL_MAX_ITERS;
			for(PxU32 it = 1; it <= iterations; ++it)
			{
				for(PxU32 c = 0; c + 1 < schedule.colors.size(); ++c)
				{
					const PxU32 begin = schedule.colors[c], count = schedule.colors[c + 1] - begin;
					if(count) queue128(VelocityColor, count, begin, count, phase, it);
				}
				if(phase && (it & (it - 1)) == 0 && it < iterations)
				{
					const PxU32 begin = schedule.colors[0], count = rows - begin;
					if(count) queue128(VelocityCheck, count, begin, count, phase, it);
				}
			}
		}
		queue128(VelocityFinish, PxMax(bodies, rows), bodies, rows);

		error = ensureWebGpuUniformBuffer(wgpuUniformHost.size());
		if(error) return error;
		if(!wgpu.updateBindGroups(wgpuPipelines, wgpuUniformBuf, set1, 25, set0, 100, 3))
			return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.writeBuffer(wgpuStepDevice, 0, wgpuInputStaging.begin(), layout.inputBytes))
			return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.writeBuffer(wgpuUniformBuf, 0, wgpuUniformHost.begin(), wgpuUniformHost.size()))
			return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.beginCommands()) return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.beginComputePass()) return AVBD_DEVICE_ERR_UNKNOWN;
		for(const auto& d : dispatches)
		{
			wgpu.cmdDispatch(wgpuPipelines, d.entry, d.groups, d.dynOffset);
			++wgpuDispatches;
		}
		wgpu.endComputePass();
		wgpu.cmdCopyBuffer(wgpuStepDevice, outStart, wgpuReadbackBuf, 0, outBytes);

		if(batch.times) batch.times->enqueued = PxTime::getCurrentCounterValue();
		if(!wgpu.submitAndWait()) return AVBD_DEVICE_ERR_UNKNOWN;
		if(!wgpu.readBuffer(wgpuReadbackBuf, 0, wgpuOutputStaging.begin(), outBytes)) return AVBD_DEVICE_ERR_UNKNOWN;
		if(batch.times) batch.times->readbackReady = PxTime::getCurrentCounterValue();
		uploads += layout.inputBytes;
		downloads += outBytes;

		const PxU8* outBase = wgpuOutputStaging.begin();
		if(*reinterpret_cast<const PxU32*>(outBase)) { batch.invalidOutput = true; return AVBD_DEVICE_ERR_INVALID_VALUE; }
		const auto* posesOut = reinterpret_cast<const PxTransform*>(outBase + (off(layout.view.poses) - outStart));
		const auto* dualOut = reinterpret_cast<const AvbdDeviceDual*>(outBase + (off(layout.view.dual) - outStart));
		const auto* velocityOut = reinterpret_cast<const AvbdVelocityPair*>(outBase + (off(layout.view.velocity) - outStart));
		const auto* impulsesOut = reinterpret_cast<const PxReal*>(outBase + (off(layout.view.impulses) - outStart));
		const auto* motionOut = traceMotion ? reinterpret_cast<const AvbdInertialMotion*>(outBase + (off(layout.view.motion) - outStart)) : nullptr;

		for(PxU32 i = 0; i < bodies; ++i)
		{
			auto& b = batch.bodies[i];
			const PxU32 slot = bodySlots[i];
			PxTransform pose;
			AvbdVelocityPair velocity;
			PxMemCopy(&pose, posesOut + slot, sizeof(pose));
			PxMemCopy(&velocity, velocityOut + slot, sizeof(velocity));
			if(motionOut)
			{
				AvbdInertialMotion motion;
				PxMemCopy(&motion, motionOut + slot, sizeof(motion));
				avbdApplyInertialMotion(b, motion);
			}
			b.p = pose.p;
			b.q = pose.q;
			b.outputLinVel = velocity.linear;
			b.outputAngVel = velocity.angular;
		}
		batch.materialImpulses = impulsesOut;
		if(!rowsBySlot.empty())
		{
			reportImpulses.resizeUninitialized(rows);
			for(PxU32 i = 0; i < rows; ++i) reportImpulses[i] = impulsesOut[rowSlots[i]];
			batch.materialImpulses = reportImpulses.begin();
		}
		for(PxU32 i = 0; i < rows; ++i)
		{
			const auto& d = dualOut[rowSlots[i]];
			auto& s = batch.rows[i].scalar();
			auto& w = batch.warm[i];
			w.lambda = s.lambda = d.force.x;
			w.lambdaT0 = s.lambdaT0 = d.force.y;
			w.lambdaT1 = s.lambdaT1 = d.force.z;
			w.rho = s.rho = d.penalty.x;
			w.rhoT0 = s.rhoT0 = d.penalty.y;
			w.rhoT1 = s.rhoT1 = d.penalty.z;
			w.t0 = s.t0;
			w.t1 = s.t1;
			w.stick = PxU8(d.stick);
			w.deviceSlot = i;
		}
		++launches;
		totalBodies += bodies;
		committed = write;
		if(!mapsCurrent) { committedRows = rowSlots; mapsCurrent = true; }
		residentValid = true;
		uploadedRevision = schedule.revision;
		rowPatchBytes += size_t(rowPatches)*sizeof(AvbdInputPatch);
		graphPatchBytes += size_t(patchCount-rowPatches)*sizeof(AvbdInputPatch);
		historyCount = rows;
		historyReads += restored;
		velocityIslands += islands;
		coloredRows += rows-schedule.smallEnd;
		tileComponents += schedule.tileCount;
		if(!schedule.colors.empty()) multiBlockRows += rows-schedule.colors[0];
		directBodyUploads += directBodyUpload;
		hostPackSteps += batch.packRanges != 0;
		hostPackRanges += batch.packRanges;
		++contactSteps;
		contactRows += rows;
		sweeps += batch.iterations;
		primalBatches += colors * batch.iterations;
		maxColors = PxMax(maxColors, colors);
		if(batch.times) batch.times->scatterEnd = PxTime::getCurrentCounterValue();
		return AVBD_DEVICE_OK;
	}
#endif
	unsigned long long vkDispatches = 0;
	unsigned long long wgpuDispatches = 0;
#if PX_AVBD_CUDA_BACKEND
	CUstream stream = NULL;
	CUdeviceptr device = 0;
	void* host = NULL;
	size_t capacity = 0, hostCapacity = 0;
	CUdeviceptr history[2] = {};
#endif
	PxU32 historyCapacity[2] = {}, historyCount = 0, committed = 0;
	unsigned long long historyReads = 0, velocityIslands = 0, coloredRows = 0, tileComponents = 0, multiBlockRows = 0, cooperativeBatches = 0, frontierBatches = 0;
	unsigned long long launches = 0, totalBodies = 0, uploads = 0, downloads = 0;
	unsigned long long hostPackSteps = 0, hostPackRanges = 0, directBodyUploads = 0, grownBodyPrefixes = 0;
	unsigned long long contactSteps = 0, contactRows = 0, sweeps = 0, primalBatches = 0;
	PxArray<PxU32> bodyKeys;
	PxArray<AvbdPredictionInput> collectedInputs;
	PxArray<AvbdVelocityLimits> collectedLimits;
	bool directBodyUpload = false;
	PxArray<PxU32> bodySlots, rowSlots, rowsBySlot, committedRows;
	PxArray<PxU8> used;
	PxArray<PxReal> reportImpulses;
	bool mapsCurrent = false;
	ResidentInput rowInput, graphInput;
	PxArray<AvbdInputPatch> patches;
	bool residentValid = false;
	PxU64 uploadedRevision = 0, rowPatchBytes = 0, graphPatchBytes = 0;
	PxU32 maxColors = 0;
	PxArray<double> assemblyUs;
};

AvbdBodyUpload avbdCollectCudaBodies(AvbdCudaPrediction* state, const PxU32* ordered, const PxNodeIndex* active, PxU32 count)
{
	return state->collectBodies(ordered,active,count);
}
void avbdSizeCudaRowStaging(AvbdCudaPrediction* state, PxU32 count)
{
	state->staged.resizeUninitialized(count);
}
void avbdStageCudaRow(AvbdCudaPrediction* state, const PxArray<AvbdSolverBody>& bodies,
	const AvbdRows& rows, const AvbdContactWarm& warm, PxU32 i)
{
	state->stageRow(bodies,rows,warm,i);
}

bool avbdPrepareCudaTopology(AvbdCudaPrediction* state, const PxArray<AvbdSolverBody>& bodies,
	const AvbdRows& rows, const PxArray<AvbdContactWarm>& warm)
{
	return state && state->prepareTopology(bodies, rows, warm);
}

static void launchPrediction(void* args)
{
	auto& batch = *static_cast<AvbdPredictionBatch*>(args);
	batch.deviceError = batch.state ? batch.state->predict(batch) : AVBD_DEVICE_ERR_OOM;
}
static void launchContactStep(void* args)
{
	auto& batch = *static_cast<AvbdContactBatch*>(args);
	batch.deviceError = batch.state ? batch.state->solve(batch) : AVBD_DEVICE_ERR_OOM;
}

AvbdCudaPrediction* avbdBindCudaPrediction(KernelTable& table, PxCudaContextManager* manager)
{
	bool allowNoCuda = false;
#if defined(PX_AVBD_SLANG_VULKAN) || defined(PX_AVBD_SLANG_WEBGPU)
	const char* noCuda = std::getenv("PHYSX_AVBD_DEVICE_NO_CUDA");
	const char* backend = std::getenv("PHYSX_AVBD_SLANG");
	if(noCuda && noCuda[0] && noCuda[0] != '0' && backend)
	{
		if(backend[0] == 'v' || backend[0] == 'V' || backend[0] == 'w' || backend[0] == 'W')
			allowNoCuda = true;
	}
#endif
	if(!manager && !allowNoCuda) return NULL;
#if !PX_AVBD_CUDA_BACKEND
	if(!allowNoCuda) return NULL;
#endif
	table.bound[PREDICT_INERTIAL] = launchPrediction;
	table.bound[AVBD_RIGID_CONTACT_STEP] = launchContactStep;
	return PX_NEW(AvbdCudaPrediction)(manager);
}
void avbdReleaseCudaPrediction(AvbdCudaPrediction* state) { PX_DELETE(state); }
} }
#else
namespace physx { namespace Dy {
AvbdBodyUpload avbdCollectCudaBodies(AvbdCudaPrediction*, const PxU32*, const PxNodeIndex*, PxU32) { return {}; }
void avbdSizeCudaRowStaging(AvbdCudaPrediction*, PxU32) {}
void avbdStageCudaRow(AvbdCudaPrediction*, const PxArray<AvbdSolverBody>&, const AvbdRows&, const AvbdContactWarm&, PxU32) {}
bool avbdPrepareCudaTopology(AvbdCudaPrediction*, const PxArray<AvbdSolverBody>&, const AvbdRows&, const PxArray<AvbdContactWarm>&) { return false; }
AvbdCudaPrediction* avbdBindCudaPrediction(KernelTable&, PxCudaContextManager*) { return NULL; }
void avbdReleaseCudaPrediction(AvbdCudaPrediction*) {}
} }
#endif
