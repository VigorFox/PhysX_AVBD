// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

#include "DyAvbdPredictionBatch.h"

#if defined(PX_AVBD_CUDA_PREDICTION) && PX_SUPPORT_GPU_PHYSX
#include <cuda.h>
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "DyAvbdPredictionPtx.h"
#include "PxGpuCooperativeLaunch.h"
#include "DyAvbdCudaContactTopology.h"
#include <cstring>
#include "foundation/PxBitUtils.h"
#include "foundation/PxTime.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace physx { namespace Dy {

namespace {
template<class T> T* reserveSpan(size_t base, size_t& end, PxU32 count)
{
	end = (end + alignof(T) - 1) & ~(alignof(T) - size_t(1));
	const size_t address = base + end;
	end += size_t(count) * sizeof(T);
	return reinterpret_cast<T*>(address);
}

// The host shadow describes device input bytes, never physical history.
struct ResidentInput
{
	CUdeviceptr device = 0;
	PxU32 capacity = 0;
	PxArray<AvbdInputChunk> shadow;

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
	ContactLayout(size_t base, const AvbdContactBatch& batch, PxU32 patchCount, bool traceMotion) : bytes(0)
	{
		const PxU32 bodies = batch.bodies.size(), rows = batch.rows.size();
		view.input = reserveSpan<AvbdPredictionInput>(base, bytes, bodies);
		view.limits = reserveSpan<AvbdVelocityLimits>(base, bytes, bodies);
		patches = reserveSpan<AvbdInputPatch>(base, bytes, patchCount);
		view.invalid = reserveSpan<PxU32>(base, bytes, 1);
		inputBytes = bytes;
		view.poses = reserveSpan<PxTransform>(base, bytes, bodies);
		view.dual = reserveSpan<AvbdDeviceDual>(base, bytes, rows);
		view.velocity = reserveSpan<AvbdVelocityPair>(base, bytes, bodies);
		view.impulses = reserveSpan<PxReal>(base, bytes, rows);
		outputEnd = bytes;
		view.motion = reserveSpan<AvbdInertialMotion>(base, bytes, bodies);
		if(traceMotion) outputEnd = bytes;
		view.activeThrough = reserveSpan<PxU32>(base, bytes, 2);
		view.points = reserveSpan<AvbdVelocityPoint>(base, bytes, rows);
		view.material = reserveSpan<AvbdMaterialRow>(base, bytes, rows);
		view.previous = NULL; view.next = NULL;
		view.bounceThreshold = batch.bounceThreshold;
		// Only primal consumes the frozen mass metric. It stays on the device.
		view.metric = reserveSpan<AvbdInertialMetric>(base, bytes, bodies);
		view.dt = batch.dt;
		view.beta = batch.beta;
	}
};

enum Entry { Predict, ContactPredict, Condition, Primal, Dual, VelocityStart, VelocityPrepare, VelocityIslands, VelocityTiles, VelocityColor, VelocityCheck, VelocityGrid, VelocityFinish, EntryCount };
const char* const entryNames[] = {"avbdPredictRigidBatch", "avbdContactPredict", "avbdContactCondition",
	"avbdContactPrimal", "avbdContactDual", "avbdVelocityStart", "avbdVelocityPrepare",
	"avbdVelocityIslands", "avbdVelocityTiles", "avbdVelocityColor", "avbdVelocityCheck", "avbdVelocityGrid", "avbdVelocityFinish"};
}

class AvbdCudaPrediction : public PxUserAllocated
{
public:
	explicit AvbdCudaPrediction(PxCudaContextManager& ctx) : manager(ctx) {}
	~AvbdCudaPrediction()
	{
		if(!manager.contextIsValid()) return;
		PxScopedCudaLock lock(manager);
		PxCudaContext& cuda = *manager.getCudaContext();
		if(stream) cuda.streamDestroy(stream);
		discardBuffers(cuda);
		if(rowInput.device) cuda.memFree(rowInput.device);
		if(graphInput.device) cuda.memFree(graphInput.device);
		for(CUdeviceptr buffer : history) if(buffer) cuda.memFree(buffer);
		if(module) cuda.moduleUnload(module);
		if(std::getenv("PHYSX_AVBD_CUDA_STATS"))
		{
			if(!assemblyUs.empty()) std::sort(assemblyUs.begin(), assemblyUs.end());
			const double p95 = assemblyUs.empty() ? 0 : assemblyUs[(size_t(assemblyUs.size())*95+99)/100-1];
			std::fprintf(stderr, "[AVBD_CUDA_PREDICTION] launches=%llu bodies=%llu h2dBytes=%llu d2hBytes=%llu "
				"contactSteps=%llu contactRows=%llu sweeps=%llu primalBatches=%llu maxColors=%u velocitySteps=%llu historyReads=%llu velocityIslands=%llu coloredRows=%llu tileComponents=%llu multiBlockRows=%llu cooperativeBatches=%llu frontierBatches=%llu hostAssemblyP95Us=%.3f topologyReuses=%llu changedEdges=%llu repairedComponents=%llu rowPatchBytes=%llu graphPatchBytes=%llu hostPackSteps=%llu hostPackRanges=%llu directBodyUploads=%llu grownBodyPrefixes=%llu\n",
				launches, totalBodies, uploads, downloads, contactSteps, contactRows, sweeps, primalBatches, maxColors, contactSteps, historyReads, velocityIslands, coloredRows, tileComponents, multiBlockRows, cooperativeBatches, frontierBatches, p95, static_cast<unsigned long long>(schedule.reused), static_cast<unsigned long long>(schedule.changedEdges),
				static_cast<unsigned long long>(schedule.repairedComponents), static_cast<unsigned long long>(rowPatchBytes),
				static_cast<unsigned long long>(graphPatchBytes),hostPackSteps,hostPackRanges,directBodyUploads,grownBodyPrefixes);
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
		const size_t prefix = size_t(count)*(sizeof(AvbdPredictionInput)+sizeof(AvbdVelocityLimits));
		directBodyUpload = host && hostCapacity >= prefix;
		if(directBodyUpload)
		{
			auto* input = static_cast<AvbdPredictionInput*>(host);
			return {bodySlots.begin(),input,reinterpret_cast<AvbdVelocityLimits*>(input+count)};
		}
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
		PxU32 count = 0;
		for(const auto& b : batch.bodies) count += b.core && !b.isKinematic;
		if(!count) return CUDA_SUCCESS;
		if(!manager.contextIsValid()) return CUDA_ERROR_INVALID_CONTEXT;
		PxScopedCudaLock lock(manager);
		PxCudaContext& cuda = *manager.getCudaContext();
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
		if(!error) error = launch(cuda, Predict, count, params);
		error = finish(cuda, error, inBytes, inBytes, outBytes);
		if(error) return error;
		index = 0;
		for(auto& b : batch.bodies)
			if(b.core && !b.isKinematic) avbdApplyPrediction(b, result[index++]);
		++launches;
		totalBodies += count;
		return CUDA_SUCCESS;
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
		if(!manager.contextIsValid()) return CUDA_ERROR_INVALID_CONTEXT;
		PxScopedCudaLock lock(manager);
		PxCudaContext& cuda = *manager.getCudaContext();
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
		void* predictArgs[] = {&gpu.view, &bodies, &batch.gravity, &gpu.patches, &patchCount, &rowPatches};
		void* rowArgs[] = {&gpu.view, &rows};
		if(!error) error = launch(cuda, ContactPredict, PxMax(bodies,patchCount), predictArgs);
		if(!error) error = launch(cuda, Condition, rows, rowArgs);
		const PxU32 colors = schedule.primal.size() - 1;
		for(PxU32 sweep = 0; !error && sweep < batch.iterations; ++sweep)
		{
			for(PxU32 c = 0; !error && c < colors; ++c)
			{
				PxU32 begin = schedule.primal[c], count = schedule.primal[c + 1] - begin;
				void* args[] = {&gpu.view, &begin, &count};
				if(count) error = launch(cuda, Primal, count, args);
			}
			if(!error) error = launch(cuda, Dual, rows, rowArgs);
		}
		void* bodyArgs[] = {&gpu.view, &bodies};
		if(!error) error = launch(cuda, VelocityStart, bodies, bodyArgs);
		if(!error) error = launch(cuda, VelocityPrepare, rows, rowArgs);
		PxU32 islands = schedule.smallIslands;
		void* islandArgs[] = {&gpu.view, &islands};
		if(!error && islands) error = launch(cuda, VelocityIslands, islands, islandArgs);
		if(!error && schedule.tileCount)
		{
			void* args[] = {&gpu.view};
			const PxU32 lanes = (schedule.maxTileRows+31u) & ~31u;
			// A connected graph with R rows touches at most R+1 dynamic endpoints.
			const PxU32 sharedBytes = (schedule.maxTileRows+1u)*sizeof(AvbdVelocityPair);
			error = cuda.launchKernel(kernels[VelocityTiles],schedule.tileCount,1,1,lanes,1,1,
				sharedBytes,stream,args,NULL,PX_FL).value;
		}
		bool gridLaunched = false, singleBlock = false;
		if(!error && schedule.maxMultiWidth)
		{
			PxU32 colorCount = schedule.colors.size()-1;
			void* args[] = {&gpu.view,&colorCount};
			// Only one color is writable at a time. Expose every ready row
			// and use a block barrier when the entire frontier fits one CTA.
			if(schedule.maxMultiWidth <= 256)
			{
				const PxU32 lanes = (schedule.maxMultiWidth+31)&~31u;
				error = cuda.launchKernel(kernels[VelocityGrid],1,1,1,lanes,1,1,0,stream,args,NULL,PX_FL).value;
				gridLaunched = singleBlock = !error;
			}
			else if(residentBlocks && cooperativeLaunch)
			{
				error = cooperativeLaunch(manager, kernels[VelocityGrid], stream, 32,
					1+(schedule.maxMultiWidth-1)/32, residentBlocks, args);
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
					if(count) error = launch(cuda,VelocityColor,count,args,32);
				}
				if(!error && phase && (it & (it-1)) == 0 && it < iterations)
				{
					PxU32 begin = schedule.colors[0], count = rows-begin;
					void* args[] = {&gpu.view,&begin,&count,&phase,&it};
					error = launch(cuda,VelocityCheck,count,args,32);
				}
			}
		}
		void* finishArgs[] = {&gpu.view,&bodies,&rows};
		if(!error) error = launch(cuda,VelocityFinish,PxMax(bodies,rows),finishArgs);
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
	}

private:
	PxU32 prepare(PxCudaContext& cuda, size_t bytes, size_t hostBytes = 0, size_t preservePrefix = 0)
	{
		if(!hostBytes) hostBytes = bytes;
		if(cuda.isInAbortMode()) return cuda.getLastError().value;
		PxU32 error = 0;
		if(!module) error = cuda.moduleLoadDataEx(&module, avbdPredictionPtx, 0, NULL, NULL).value;
		for(PxU32 i = 0; !error && i < EntryCount; ++i)
			if(!kernels[i]) error = cuda.moduleGetFunction(&kernels[i], module, entryNames[i]).value;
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
	PxU32 launch(PxCudaContext& cuda, Entry id, PxU32 count, void** params, PxU32 lanes = 128)
	{
		return cuda.launchKernel(kernels[id], 1 + (count - 1) / lanes, 1, 1,
			lanes, 1, 1, 0, stream, params, NULL, PX_FL).value;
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
	PxCudaContextManager& manager;
#ifdef PX_PHYSX_GPU_STATIC
	decltype(&::PxGpuLaunchCooperative1D) cooperativeLaunch = &::PxGpuLaunchCooperative1D;
#else
	decltype(&::PxGpuLaunchCooperative1D) cooperativeLaunch = g_PxGpuLaunchCooperative;
#endif
	PxU32 residentBlocks = PX_MAX_U32;
	CUmodule module = NULL;
	CUfunction kernels[EntryCount] = {};
	CUstream stream = NULL;
	CUdeviceptr device = 0;
	void* host = NULL;
	size_t capacity = 0, hostCapacity = 0;
	CUdeviceptr history[2] = {};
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
	batch.deviceError = batch.state ? batch.state->predict(batch) : PxU32(CUDA_ERROR_OUT_OF_MEMORY);
}
static void launchContactStep(void* args)
{
	auto& batch = *static_cast<AvbdContactBatch*>(args);
	batch.deviceError = batch.state ? batch.state->solve(batch) : PxU32(CUDA_ERROR_OUT_OF_MEMORY);
}

AvbdCudaPrediction* avbdBindCudaPrediction(KernelTable& table, PxCudaContextManager* manager)
{
	if(!manager) return NULL;
	table.bound[PREDICT_INERTIAL] = launchPrediction;
	table.bound[AVBD_RIGID_CONTACT_STEP] = launchContactStep;
	return PX_NEW(AvbdCudaPrediction)(*manager);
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
