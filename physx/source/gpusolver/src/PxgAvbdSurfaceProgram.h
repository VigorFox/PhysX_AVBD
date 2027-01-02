// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2008-2026 NVIDIA Corporation. All rights reserved.

#ifndef PXG_AVBD_SURFACE_PROGRAM_H
#define PXG_AVBD_SURFACE_PROGRAM_H

#define PX_AVBD_CUDA_SURFACE 1
#include "PxgAvbdCudaSolverCore.h"
#include "avbd/surface/SurfaceBasisCook.h"
#include "avbd/surface/SurfaceTable.h"
#include "PxgAvbdVolumeCook.h"
#include "PxgSolverCoreDesc.h"
#include "PxgCudaUtils.h"
#include "PxgHeapMemAllocator.h"
#include "PxgNarrowphaseCore.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgFEMCloth.h"
#include "PxgFEMClothCore.h"
#include "PxgSoftBodyCore.h"
#include "PxgPBDParticleSystemCore.h"
#include "PxgSimulationCore.h"
#include "PxgSimulationController.h"
#include "PxgCudaMemoryAllocator.h"
#include "DyDeformableSurface.h"
#include "DyDeformableVolume.h"
#include "foundation/PxArray.h"
#include "foundation/PxUserAllocated.h"
#include <cstdlib>
#include <cstdio>

namespace physx
{
// Route B scene-wide batched GPU nodal deformable program (cloths + Neo-Hookean volumes)
// coupled directly into the unified AVBD outer primal-dual loop via AvbdGpuCouplingRow CSR.
struct PxgAvbdCudaSolverCore::SurfaceProgram : public PxUserAllocated
{
	PX_NOCOPY(SurfaceProgram)
public:
	static constexpr PxU32 kCompactClothMaxVerts = 1024u;

	struct ClothAsset : public PxUserAllocated
	{
		PX_NOCOPY(ClothAsset)
	public:
		SurfaceTable table = {};
		PxArray<void*> allocations;
		PxArray<void*> ogcAllocations;
		size_t ogcAllocatedBytes = 0u;
		PxU32 ogcMaxFeatCap = 0u;
		bool ogcAtCeiling = false;
		PxArray<PxU32> hostColorCounts;
		PxgTypedCudaBuffer<PxU32> totals;
		PxgTypedCudaBuffer<PxU32> flagsBuf; // [0]=dynamicCount, [1]=femAttachCount, [2]=solvedStandalone
		const PxTriangleMesh* bakedMesh = NULL;
		PxReal youngs = 0.f, poissons = 0.f, bend = 0.f, thickness = 0.f;
		PxU32 slot = PX_MAX_U32;
		PxU32 grid = 0u;
		PxU32 epochs = 0u;
		bool disableSelfCollision = false;
		bool seen = false;

		explicit ClothAsset(PxgHeapMemoryAllocator& alloc)
			: totals(alloc, PxsHeapStats::eSOLVER)
			, flagsBuf(alloc, PxsHeapStats::eSOLVER)
		{
		}

		void releaseOgcAllocations(PxgHeapMemoryAllocator& alloc)
		{
			for (PxU32 i = 0u; i < ogcAllocations.size(); ++i)
				alloc.deallocate(ogcAllocations[i]);
			ogcAllocations.clear();
			ogcAllocatedBytes = 0u;
			table.features = NULL;
			table.featNrmGap = NULL;
			table.featIdsA = NULL;
			table.featIdsB = NULL;
			table.forceFeats = NULL;
			table.featFlrA = NULL;
			table.featFlrB = NULL;
			table.featNext = NULL;
			table.pairs = NULL;
			table.planes = NULL;
			table.planeRows = NULL;
			table.forceRefs = NULL;
			table.planeShift = NULL;
			table.featureCapacity = 0u;
			table.pairCapacity = 0u;
		}

		void releaseAllocations(PxgHeapMemoryAllocator& alloc)
		{
			releaseOgcAllocations(alloc);
			for (PxU32 i = 0u; i < allocations.size(); ++i)
				alloc.deallocate(allocations[i]);
			allocations.clear();
			hostColorCounts.clear();
			bakedMesh = NULL;
			ogcMaxFeatCap = 0u;
			ogcAtCeiling = false;
			grid = 0u;
		}
	};

	struct VolumeAsset : public PxUserAllocated
	{
		PX_NOCOPY(VolumeAsset)
	public:
		AvbdVolumeCook cook;
		const PxTetrahedronMesh* simMesh = NULL;
		const void* auxData = NULL;
		PxU32 slot = PX_MAX_U32;
		PxU32 vertCount = 0u;
		PxU32 tetCount = 0u;
		PxU32 cookVersion = 0u;
		PxU32 epochs = 0u;
		bool seen = false;
		VolumeAsset() {}
	};

	PxgAvbdCudaSolverCore& solver;
	PxgHeapMemoryAllocator& deviceAlloc;

	// Resolved CUDA kernel functions.
	CUfunction writeRange = NULL;
	CUfunction surfaceBeginAll = NULL;
	CUfunction surfaceCompileAll = NULL;
	CUfunction femFemCompile = NULL;
	CUfunction surfacePrepareBatch = NULL;
	CUfunction surfaceIterBatch = NULL;
	CUfunction surfacePrepareCoop = NULL;
	CUfunction surfaceIterCoop = NULL;
	CUfunction surfacePrepBvh = NULL;
	CUfunction surfacePrepOgc = NULL;
	CUfunction surfacePrepSeed = NULL;
	CUfunction surfaceIterRecenter = NULL;
	CUfunction surfaceIterNode = NULL;
	CUfunction surfaceIterNodeLean = NULL;
	CUfunction surfaceIterResidual = NULL;
	CUfunction surfaceIterResidualLean = NULL;
	CUfunction surfaceIterBasis = NULL;
	CUfunction surfaceRestrict = NULL;
	CUfunction surfaceIterDual = NULL;
	CUfunction surfacePublishAll = NULL;
	CUfunction volBeginVerts = NULL;
	CUfunction volBeginTets = NULL;
	CUfunction volAdmitHat = NULL;
	CUfunction volCompileContacts = NULL;
	CUfunction volDedupContacts = NULL;
	CUfunction volCompileAttach = NULL;
	CUfunction volMacroBalance = NULL;
	CUfunction volPrimalColor = NULL;
	CUfunction volPrimalFused = NULL;
	CUfunction volCertifyTets = NULL;
	CUfunction volPublishVerts = NULL;
	CUfunction volSyncColl = NULL;
	CUfunction softCoupleReset = NULL;
	CUfunction softCoupleCsr = NULL;
	CUfunction softCoupleSyncFem = NULL;
	CUfunction softCoupleDual = NULL;
	CUfunction particleFemPrepare = NULL;
	CUfunction particleFemResetLoads = NULL;
	CUfunction particleFemAccumLoads = NULL;
	CUfunction particleFemProject = NULL;

	// Surface scene-wide device buffers.
	PxgTypedCudaBuffer<float> queryDistances;
	PxgTypedCudaBuffer<SurfaceRigidRow> rows;
	PxgTypedCudaBuffer<SurfaceTable> activeClothTablesDev;
	PxgTypedCudaBuffer<PxU32> clothSlotToActiveDev;
	PxgTypedCudaBuffer<PxU32> compactClothIndicesDev;
	PxgTypedCudaBuffer<PxU32> activeClothVertOffsetsDev;
	PxgTypedCudaBuffer<PxU32> activeClothSlotsDev;
	PxgTypedCudaBuffer<AvbdGpuParticleFemDesc> particleFemDescDev;
	PxgTypedCudaBuffer<AvbdGpuParticleFemContactRow> particleFemRowsDev;
	PxgTypedCudaBuffer<PxU32> particleFemCountDev;
	PxgTypedCudaBuffer<AvbdGpuParticleFemVertLoad> particleFemLoadsDev;
	PxU32 mParticleFemRowCap = 0u;
	PxU32 mParticleFemRowBlocks = 0u;
	PxU32 mParticleFemVertBlocks = 0u;
	PxU32 mTotalActiveClothVerts = 0u;
	bool mParticleFemActive = false;
	PxArray<PxU32> mHostActiveClothVertOffsets;
	PxArray<PxU32> mHostActiveClothSlots;
	PxgTypedCudaBuffer<AvbdFemContactNp> femNpDev;
	AvbdFemContactNp* femNpHost = NULL;

	// Global batched volume SoA pool device buffers.
	AvbdGlobalVolumePool volPool = {};
	PxgTypedCudaBuffer<AvbdGlobalVolumePool> volPoolDev;
	PxArray<void*> volPoolAllocations;
	PxgTypedCudaBuffer<AvbdVolumeActorDesc> volActorsDev;
	PxArray<AvbdVolumeActorDesc> hostVolActors;
	PxArray<AvbdVolumeActorDesc> uploadedVolActors;
	AvbdGlobalVolumePool uploadedVolPool = {};
	bool volPoolUploaded = false;
	PxArray<PxU32> hostVolColorCounts;
	PxU64 volPoolTopologyHash = 0ull;
	PxU32 mMaxActiveClothVerts = 0u;
	bool volPoolHasStartMetrics = false;

	PxArray<ClothAsset*> mCloths;
	PxArray<VolumeAsset*> mVolumes;
	PxArray<PxU32> mActiveClothIndices;
	PxArray<PxU32> mActiveVolumeIndices;
	PxArray<PxU32> mCompactClothLocalIndices;
	PxArray<PxU32> mLargeClothLocalIndices;
	PxArray<SurfaceTable> mHostActiveClothTables;
	PxArray<PxU32> mHostClothSlotToActive;
	PxArray<PxU32> mUploadedClothSlotToActive;
	PxArray<PxU32> mUploadedCompactClothIds;
	bool mClothMapsUploaded = false;
	bool mHasFemContacts = false;
	bool mHasDynamicRigids = false;
	bool mHasRigidClothAttach = false;

	const PxgFEMCloth* clothBuffer = NULL;
	PxgSoftBody* softBodies = NULL;
	PxU32* mappedFailure = NULL; // [0]: cloth failure, [1]: volume failure, [2]: cloth proactive OGC grow mask
	volatile PxU32* deviceClothFailure = NULL;
	volatile PxU32* deviceVolumeFailure = NULL;
	PxU32 mNumClothSlots = 0u;
	PxU32 mNumSoftBodySlots = 0u;
	PxU32 mTotalCouplingEst = 256u;
	PxU32 mFemAttachCap = 16u;
	PxU32 mNbFemAttachments = 0u;
	PxU32 mClothRejectedCount = 0u;
	bool fatalError = false, failed = false, prepared = false, released = false;

	bool check(CUresult err, const char* op)
	{
		if (err == CUDA_SUCCESS)
			return true;
		fatalError = true;
		failed = true;
		const char* detail = NULL;
		if (cuGetErrorString)
			cuGetErrorString(err, &detail);
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
			"Native AVBD nodal %s failed (%s)", op, detail ? detail : "GPU error");
		return false;
	}

	template<class T> T* allocateInto(PxArray<void*>& list, size_t count, const T* src = NULL)
	{
		const size_t bytes = sizeof(T) * count;
		if (bytes == 0u)
			return NULL;
		void* mem = deviceAlloc.allocate(bytes, PxsHeapStats::eSOLVER, PX_FL);
		if (!mem)
		{
			fatalError = true;
			failed = true;
			PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL,
				"Native AVBD nodal cache allocation failed (%llu bytes)", static_cast<unsigned long long>(bytes));
			return NULL;
		}
		list.pushBack(mem);
		const CUdeviceptr ptr = reinterpret_cast<CUdeviceptr>(mem);
		if (src && !check(solver.mCudaContext->memcpyHtoD(ptr, src, bytes), "asset upload"))
			return NULL;
		return reinterpret_cast<T*>(ptr);
	}

	bool ensureMappedStatus()
	{
		if (mappedFailure)
			return true;
		mappedFailure = PX_PINNED_MEMORY_ALLOC_FLAGS(PxU32, *solver.mCudaContextManager, 3,
			CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
		if (!mappedFailure)
		{
			fatalError = true;
			failed = true;
			PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL, "Native AVBD nodal status allocation failed");
			return false;
		}
		mappedFailure[0] = 0u;
		mappedFailure[1] = 0u;
		mappedFailure[2] = 0u;
		CUdeviceptr deviceStatus = 0;
		if (!check(solver.mCudaContext->memHostGetDevicePointer(&deviceStatus, mappedFailure, 0), "status mapping"))
			return false;
		deviceClothFailure = reinterpret_cast<volatile PxU32*>(deviceStatus);
		deviceVolumeFailure = reinterpret_cast<volatile PxU32*>(deviceStatus + sizeof(PxU32));
		return true;
	}

	size_t ogcBytesPerFeature() const
	{
		const bool isCuda = solver.mCudaContext->isCudaBackend();
		// Non-CUDA forceFeats is compacted to 5 * float4 (80B; cSum UNORM16 packed in id1.zw).
		// table.pairs is aliased onto table.planes (disjoint lifetimes), adding 0 bytes.
		const size_t featStructBytes = isCuda
			? sizeof(SurfaceFeature)
			: (size_t(10u) * sizeof(SurfacePosition) + size_t(6u) * sizeof(PxU32));
		return featStructBytes + sizeof(float) +
			size_t(6u) * (sizeof(float4) + sizeof(PxU32) + sizeof(PxU32));
	}

	PxU32 computeOgcMaxFit(PxU32 ceilingCap, size_t reclaimedBytes) const
	{
		size_t freeMem = 0u, totalMem = 0u;
		solver.mCudaContextManager->getDeviceMemoryInfo(freeMem, totalMem);
		if (freeMem == 0u)
			return ceilingCap;
		const size_t availMem = freeMem + reclaimedBytes;
		// Keep 40% of availMem (capped at 80 MB on large arenas) reserved for subsequent
		// PhysX GPU runtime allocations (matches 256 MB mobile safety + 768 MB desktop headroom).
		const size_t minReserve = PxMin<size_t>((availMem * 40u) / 100u, size_t(80u) * 1024u * 1024u);
		const size_t maxOgcBudget = (availMem > minReserve) ? (availMem - minReserve) : 0u;
		const size_t bpf = ogcBytesPerFeature();
		const PxU32 fitFeat = PxU32(PxMin<size_t>(ceilingCap, maxOgcBudget / bpf));
		return PxMax(1024u, fitFeat);
	}

	bool allocateOgcBuffers(ClothAsset& asset, PxU32 desiredFeatCap, const char*& failReason)
	{
		const bool isCuda = solver.mCudaContext->isCudaBackend();
		SurfaceTable& table = asset.table;
		const PxU32 maxCap = asset.ogcMaxFeatCap;
		const PxU32 fitCap = computeOgcMaxFit(maxCap, asset.ogcAllocatedBytes);
		const PxU32 featureCap = PxClamp(desiredFeatCap, PxMin(1024u, fitCap), fitCap);
		// Disjoint lifetimes: table.pairs (uint2, 8B) aliases table.planes (float4, 16B) at 0 extra bytes,
		// yielding 12 * featureCap pair slots inside 6 * featureCap * 16B.
		const PxU32 pairCap = 12u * featureCap;
		asset.releaseOgcAllocations(deviceAlloc);

		table.featureCapacity = featureCap;
		table.pairCapacity = pairCap;
		const size_t maxIncidence = size_t(6u) * table.featureCapacity;
		if (isCuda)
		{
			table.features = allocateInto<SurfaceFeature>(asset.ogcAllocations, table.featureCapacity);
		}
		else
		{
			table.features = NULL;
			table.featNrmGap = allocateInto<SurfacePosition>(asset.ogcAllocations, table.featureCapacity);
			table.featIdsA = allocateInto<SurfaceIndices>(asset.ogcAllocations, table.featureCapacity);
			table.featIdsB = allocateInto<SurfaceIndices>(asset.ogcAllocations, table.featureCapacity);
			table.forceFeats = allocateInto<SurfacePosition>(asset.ogcAllocations, size_t(5u) * table.featureCapacity);
			table.featFlrA = allocateInto<SurfacePosition>(asset.ogcAllocations, table.featureCapacity);
			table.featFlrB = allocateInto<SurfacePosition>(asset.ogcAllocations, table.featureCapacity);
			table.featNext = allocateInto<PxU32>(asset.ogcAllocations, maxIncidence);
		}
		table.planes = allocateInto<float4>(asset.ogcAllocations, maxIncidence);
		table.pairs = reinterpret_cast<uint2*>(table.planes);
		table.planeRows = allocateInto<PxU32>(asset.ogcAllocations, maxIncidence);
		table.forceRefs = allocateInto<PxU32>(asset.ogcAllocations, maxIncidence);
		table.planeShift = allocateInto<float>(asset.ogcAllocations, table.featureCapacity);
		if (failed)
		{
			failReason = "ogc_alloc";
			return false;
		}
		asset.ogcAllocatedBytes = size_t(featureCap) * ogcBytesPerFeature();
		asset.ogcAtCeiling = (featureCap >= maxCap) || (featureCap >= (fitCap * 95u) / 100u);
		return true;
	}

	bool configureCoopGrid(CUfunction fn, PxU32 count, PxU32& outGrid)
	{
		if (count <= kCompactClothMaxVerts || !solver.mCudaContext->isCudaBackend())
		{
			outGrid = 1u;
			return true;
		}
		int blocks = 0, sms = 0;
		if (!check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, fn, 128, 0), "cooperative occupancy") ||
			!check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, solver.mCudaContextManager->getDevice()), "device query"))
			return false;
		outGrid = PxMin(PxU32(sms * blocks), (count + 127u) / 128u);
		return outGrid != 0u;
	}

	bool resolveCouplingKernels()
	{
		if (softCoupleReset && softCoupleCsr && softCoupleSyncFem && softCoupleDual && femFemCompile &&
			particleFemPrepare && particleFemResetLoads && particleFemAccumLoads && particleFemProject)
			return !failed;
		auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
		softCoupleReset = wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_COUPLE_RESET);
		softCoupleCsr = wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_COUPLE_CSR);
		softCoupleSyncFem = wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_COUPLE_SYNC_FEM);
		softCoupleDual = wrangler->getCuFunction(PxgKernelIds::AVBD_SOFT_COUPLE_DUAL);
		femFemCompile = wrangler->getCuFunction(PxgKernelIds::AVBD_FEM_FEM_COMPILE);
		particleFemPrepare = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_FEM_PREPARE);
		particleFemResetLoads = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_FEM_RESET_LOADS);
		particleFemAccumLoads = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_FEM_ACCUM_LOADS);
		particleFemProject = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_FEM_PROJECT);
		if (softCoupleReset && softCoupleCsr && softCoupleSyncFem && softCoupleDual && femFemCompile &&
			particleFemPrepare && particleFemResetLoads && particleFemAccumLoads && particleFemProject)
			return true;
		fatalError = true;
		failed = true;
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD soft-rigid coupling kernels are unavailable.");
		return false;
	}

	bool resolveSurfaceKernels()
	{
		const bool needPhaseKernels = !solver.mCudaContext->isCudaBackend();
		const bool havePhaseKernels = surfacePrepBvh && surfacePrepOgc && surfacePrepSeed &&
			surfaceIterRecenter && surfaceIterNode && surfaceIterNodeLean &&
			surfaceIterResidual && surfaceIterResidualLean &&
			surfaceIterBasis && surfaceRestrict && surfaceIterDual;
		if (writeRange && surfaceBeginAll && surfaceCompileAll && surfacePrepareBatch &&
			surfaceIterBatch && surfacePrepareCoop && surfaceIterCoop && surfacePublishAll &&
			(!needPhaseKernels || havePhaseKernels))
			return !fatalError;
		auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
		writeRange = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_QUERY);
		surfaceBeginAll = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_BEGIN_ALL);
		surfaceCompileAll = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_COMPILE_ALL);
		surfacePrepareBatch = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PREPARE_BATCH);
		surfaceIterBatch = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_BATCH);
		surfacePrepareCoop = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PREPARE_COOP);
		surfaceIterCoop = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_COOP);
		if (needPhaseKernels)
		{
			surfacePrepBvh = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PREP_BVH);
			surfacePrepOgc = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PREP_OGC);
			surfacePrepSeed = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PREP_SEED);
			surfaceIterRecenter = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_RECENTER);
			surfaceIterNode = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_NODE);
			surfaceIterNodeLean = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_NODE_LEAN);
			surfaceIterResidual = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_RESIDUAL);
			surfaceIterResidualLean = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_RESIDUAL_LEAN);
			surfaceIterBasis = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_BASIS);
			surfaceRestrict = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_RESTRICT);
			surfaceIterDual = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_ITER_DUAL);
		}
		surfacePublishAll = wrangler->getCuFunction(PxgKernelIds::AVBD_SURFACE_PUBLISH_ALL);
		const bool resolvedPhaseKernels = surfacePrepBvh && surfacePrepOgc && surfacePrepSeed &&
			surfaceIterRecenter && surfaceIterNode && surfaceIterNodeLean &&
			surfaceIterResidual && surfaceIterResidualLean &&
			surfaceIterBasis && surfaceRestrict && surfaceIterDual;
		if (writeRange && surfaceBeginAll && surfaceCompileAll && surfacePrepareBatch &&
			surfaceIterBatch && surfacePrepareCoop && surfaceIterCoop && surfacePublishAll &&
			(!needPhaseKernels || resolvedPhaseKernels))
			return resolveCouplingKernels();
		fatalError = true;
		failed = true;
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD surface kernels are unavailable.");
		return false;
	}

	bool resolveVolumeKernels()
	{
		if (volBeginVerts && volBeginTets && volAdmitHat && volCompileContacts && volDedupContacts &&
			volCompileAttach && volMacroBalance && volPrimalColor && volPrimalFused && volCertifyTets && volPublishVerts && volSyncColl)
			return !fatalError;
		auto* wrangler = solver.mGpuKernelWranglerManager->getKernelWrangler();
		volBeginVerts = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_BEGIN_VERTS);
		volBeginTets = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_BEGIN_TETS);
		volAdmitHat = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_ADMIT_HAT);
		volCompileContacts = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_COMPILE_CONTACTS);
		volDedupContacts = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_DEDUP_CONTACTS);
		volCompileAttach = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_COMPILE_ATTACH);
		volMacroBalance = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_MACRO_BALANCE);
		volPrimalColor = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_PRIMAL_COLOR);
		volPrimalFused = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_PRIMAL_FUSED);
		volCertifyTets = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_CERTIFY_TETS);
		volPublishVerts = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_PUBLISH_VERTS);
		volSyncColl = wrangler->getCuFunction(PxgKernelIds::AVBD_VOLUME_SYNC_COLL);
		if (volBeginVerts && volBeginTets && volAdmitHat && volCompileContacts && volDedupContacts &&
			volCompileAttach && volMacroBalance && volPrimalColor && volPrimalFused && volCertifyTets && volPublishVerts && volSyncColl)
			return resolveCouplingKernels();
		fatalError = true;
		failed = true;
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD volume kernels are unavailable.");
		return false;
	}

	void releaseVolumePoolAllocations()
	{
		for (PxU32 i = 0u; i < volPoolAllocations.size(); ++i)
			deviceAlloc.deallocate(volPoolAllocations[i]);
		volPoolAllocations.clear();
		volPool = {};
		volPoolTopologyHash = 0ull;
		volPoolHasStartMetrics = false;
		volPoolUploaded = false;
		uploadedVolActors.clear();
	}

	ClothAsset* findOrCreateCloth(PxU32 slot)
	{
		for (PxU32 i = 0u; i < mCloths.size(); ++i)
			if (mCloths[i]->slot == slot)
				return mCloths[i];
		ClothAsset* asset = PX_NEW(ClothAsset)(deviceAlloc);
		asset->slot = slot;
		mCloths.pushBack(asset);
		return asset;
	}

	VolumeAsset* findOrCreateVolume(PxU32 slot)
	{
		for (PxU32 i = 0u; i < mVolumes.size(); ++i)
			if (mVolumes[i]->slot == slot)
				return mVolumes[i];
		VolumeAsset* asset = PX_NEW(VolumeAsset)();
		asset->slot = slot;
		mVolumes.pushBack(asset);
		return asset;
	}

	bool bindClothSlot(PxgSimulationController& controller, PxU32 slot, PxU32& outAssetIndex, const char*& failReason)
	{
		auto* surface = controller.getBodySimManager().mDeformableSurfaces[slot];
		const auto* mesh = surface ? surface->getTriangleMesh() : NULL;
		if (!mesh || surface->getCore().materialHandles.size() != 1)
			{ failReason = "mesh_or_mat_count"; return false; }
		PxgGpuNarrowphaseCore* npCore = solver.mGpuContext->getNarrowphaseCore();
		const PxU16 gpuMatIdx = npCore ? npCore->findFEMClothMaterialIndex(surface->getCore().materialHandles[0]) : PX_INVALID_U16;
		if (gpuMatIdx == PX_INVALID_U16)
			{ failReason = "mat_index"; return false; }
		auto& material = npCore->mGpuFEMClothMaterialManager.getCPUMaterialData()[gpuMatIdx];
		const auto& core = surface->getCore();
		const bool disableSelfCollision = core.bodyFlags.isSet(PxDeformableBodyFlag::eDISABLE_SELF_COLLISION);
		if (core.linearDamping < 0.f || !PxIsFinite(core.linearDamping) ||
			core.nbCollisionSubsteps != 1 || core.nbCollisionPairUpdatesPerTimestep > 1 ||
			!(material.elasticityDamping >= 0.f && PxIsFinite(material.elasticityDamping)) ||
			!(material.bendingDamping >= 0.f && PxIsFinite(material.bendingDamping)))
			{ failReason = "core_or_damping"; return false; }

		if (!resolveSurfaceKernels() || !ensureMappedStatus())
			{ failReason = "kernels_or_status"; return false; }

		ClothAsset* asset = findOrCreateCloth(slot);
		asset->seen = true;
		outAssetIndex = PX_MAX_U32;
		for (PxU32 i = 0u; i < mCloths.size(); ++i)
			if (mCloths[i] == asset) { outAssetIndex = i; break; }

		SurfaceTable& table = asset->table;
		table.elasticDamp = material.elasticityDamping;
		table.bendDamp = material.bendingDamping;

		const bool cacheValid = (asset->bakedMesh == mesh) && (table.slot == slot) &&
			(asset->youngs == material.youngs) && (asset->poissons == material.poissons) &&
			(asset->bend == material.bendingStiffness) && (asset->thickness == material.thickness) &&
			(asset->disableSelfCollision == disableSelfCollision);

		if (!cacheValid)
		{
			if (asset->bakedMesh || !asset->allocations.empty())
				asset->releaseAllocations(deviceAlloc);
			asset->youngs = material.youngs;
			asset->poissons = material.poissons;
			asset->bend = material.bendingStiffness;
			asset->thickness = material.thickness;
			asset->disableSelfCollision = disableSelfCollision;
			SurfaceCook cook;
			if (!cook.build(*mesh, material))
				{ failReason = "surface_cook"; return false; }
			const bool isCuda = solver.mCudaContext->isCudaBackend();
			table = {};
			table.mu = cook.mu;
			table.lambda = cook.lambda;
			table.elasticDamp = material.elasticityDamping;
			table.bendDamp = material.bendingDamping;
			table.failure = deviceClothFailure;
			table.slot = slot;
			table.count = mesh->getNbVertices();
			if (isCuda)
			{
				table.elements = allocateInto(asset->allocations, cook.elements.size(), cook.elements.begin());
				table.refs = allocateInto(asset->allocations, cook.refs.size(), cook.refs.begin());
				table.offsets = allocateInto(asset->allocations, cook.offsets.size(), cook.offsets.begin());
			}
			table.order = allocateInto(asset->allocations, cook.order.size(), cook.order.begin());
			table.colorEnds = allocateInto(asset->allocations, cook.colorEnds.size(), cook.colorEnds.begin());
			table.colors = PxU32(cook.colorEnds.size() - 1);
			asset->hostColorCounts.resize(table.colors);
			for (PxU32 c = 0u; c < table.colors; ++c)
				asset->hostColorCounts[c] = cook.colorEnds[c + 1u] - cook.colorEnds[c];
			table.radius = material.thickness;
			// Uniform mesh-scale-consistent OGC separation without an arbitrary 4096-vertex cliff.
			table.ogcSep = PxMin(material.thickness, 0.45f * cook.minEdge);
			table.faces = mesh->getNbTriangles();
			table.disableSelfCollision = disableSelfCollision ? 1u : 0u;
			table.seeds = allocateInto<PxVec3>(asset->allocations, table.count);
			table.snapshot = allocateInto<PxVec3>(asset->allocations, table.count);
			table.nodeColor = allocateInto(asset->allocations, cook.colors.size(), cook.colors.begin());
			table.heads = allocateInto<PxU32>(asset->allocations, table.count);
			table.coupleHeads = allocateInto<PxU32>(asset->allocations, table.count);
			table.femAttachHeads = allocateInto<PxU32>(asset->allocations, table.count);
			table.state = allocateInto<SurfaceState>(asset->allocations, table.count);
			table.vertStiff = allocateInto(asset->allocations, cook.vertStiff.size(), cook.vertStiff.begin());
			table.residual = allocateInto<PxVec3>(asset->allocations, table.count);
			table.supportNormals = allocateInto<PxVec3>(asset->allocations, table.count);
			if (!disableSelfCollision)
			{
				table.leaves = 1u;
				while (table.leaves < (table.faces + 7u) / 8u)
					table.leaves *= 2u;
				table.boxes = allocateInto<SurfaceBox>(asset->allocations, 2u * table.leaves);
				table.faceBoxes = allocateInto<SurfaceBox>(asset->allocations, table.faces);
				table.selfHeads = allocateInto<PxU32>(asset->allocations, table.count);
				table.featureCount = allocateInto<PxU32>(asset->allocations, 3u);
				table.forceFeatCount = table.featureCount ? (table.featureCount + 1u) : NULL;
				table.pairCount = allocateInto<unsigned long long>(asset->allocations, 1u);
				table.planeRanges = allocateInto<uint4>(asset->allocations, table.count);
				table.planeCount = allocateInto<PxU32>(asset->allocations, 1u);
			}
			// Dynamic V-cycle coarse hierarchy depth scaled to mesh vertex count (1..kMaxSurfaceLevels).
			const PxU32 nbLevels = (table.count > 32768u) ? 5u
				: ((table.count > 8192u) ? 4u
				: ((table.count >= 64u) ? 3u
				: ((table.count >= 16u) ? 2u : 1u)));
			table.numLevels = PxMin(nbLevels, SurfaceTable::kMaxSurfaceLevels);
			for (PxU32 k = 0u; k < table.numLevels; ++k)
			{
				SurfaceBasisCook basis;
				if (!basis.build(*mesh, cook, 2u << k))
					{ failReason = "basis_cook"; return false; }
				auto& l = table.levels[k];
				l.count = PxU32(basis.stiffness.size());
				l.interpolation = allocateInto(asset->allocations, basis.interpolation.size(), basis.interpolation.begin());
				l.terms = allocateInto(asset->allocations, basis.terms.size(), basis.terms.begin());
				l.offsets = allocateInto(asset->allocations, basis.offsets.size(), basis.offsets.begin());
				l.stiffness = allocateInto(asset->allocations, l.count, basis.stiffness.begin());
				l.diagonal = allocateInto(asset->allocations, l.count, basis.diagonal.begin());
				l.delta = allocateInto<PxVec3>(asset->allocations, l.count);
				if (isCuda)
				{
					l.centers = allocateInto<PxVec3>(asset->allocations, l.count);
					l.rotations = allocateInto<PxVec3>(asset->allocations, l.count);
				}
				if (failed) { failReason = "level_alloc"; return false; }
			}
			asset->totals.allocate(8u * sizeof(PxU32), PX_FL);
			asset->flagsBuf.allocate(3u * sizeof(PxU32), PX_FL);
			if (failed) { failReason = "static_alloc"; return false; }

			PX_COMPILE_TIME_ASSERT(sizeof(SurfaceTable) == 960u);
			// Separate 16-byte aligned triangle & hinge CSR buffers for branch-free GPU primal loops.
			PxArray<PxU32> elemToKindIdx(cook.elements.size(), PX_MAX_U32);
			PxArray<SurfaceIndices> hTriNodes, hHingeNodes;
			PxArray<SurfacePosition> hTriShape, hTriMat, hHingeRest;
			hTriNodes.reserve(table.faces);
			hTriShape.reserve(table.faces);
			hTriMat.reserve(table.faces);
			hHingeNodes.reserve(cook.elements.size() > table.faces ? (cook.elements.size() - table.faces) : 1u);
			hHingeRest.reserve(cook.elements.size() > table.faces ? (cook.elements.size() - table.faces) : 1u);
			for (PxU32 ei = 0u; ei < cook.elements.size(); ++ei)
			{
				const SurfaceElement& e = cook.elements[ei];
				if (e.isMembrane())
				{
					elemToKindIdx[ei] = hTriNodes.size();
					SurfaceIndices tn = { e.node[0], e.node[1], e.node[2], 0u };
					SurfacePosition ts = { e.mem.s1x, e.mem.s1y, 0.0f, e.mem.s2y };
					SurfacePosition tm = { 2.0f * cook.mu * e.mem.area, cook.lambda * e.mem.area, cook.mu * e.mem.area, e.mem.area };
					hTriNodes.pushBack(tn);
					hTriShape.pushBack(ts);
					hTriMat.pushBack(tm);
				}
				else
				{
					elemToKindIdx[ei] = hHingeNodes.size();
					SurfaceIndices hn = { e.node[0], e.node[1], e.node[2], e.node[3] };
					SurfacePosition hr = { e.hinge.bend * e.hinge.length, e.hinge.restCos, e.hinge.restSin, e.hinge.length };
					hHingeNodes.pushBack(hn);
					hHingeRest.pushBack(hr);
				}
			}
			PxArray<PxU32> hTriOffsets(table.count + 1u, 0u), hHingeOffsets(table.count + 1u, 0u);
			PxArray<PxU32> hTriRefs, hHingeRefs;
			hTriRefs.reserve(cook.refs.size());
			hHingeRefs.reserve(cook.refs.size());
			for (PxU32 v = 0u; v < table.count; ++v)
			{
				hTriOffsets[v] = hTriRefs.size();
				hHingeOffsets[v] = hHingeRefs.size();
				for (PxU32 j = cook.offsets[v]; j < cook.offsets[v + 1u]; ++j)
				{
					const PxU32 ref = cook.refs[j];
					const PxU32 ei = ref >> 2u;
					const PxU32 corner = ref & 3u;
					const PxU32 ki = elemToKindIdx[ei];
					if (cook.elements[ei].isMembrane())
						hTriRefs.pushBack((ki << 2u) | corner);
					else
						hHingeRefs.pushBack((ki << 2u) | corner);
				}
			}
			hTriOffsets[table.count] = hTriRefs.size();
			hHingeOffsets[table.count] = hHingeRefs.size();

			table.triOffsets = allocateInto(asset->allocations, hTriOffsets.size(), hTriOffsets.begin());
			table.triRefs = hTriRefs.empty() ? NULL : allocateInto(asset->allocations, hTriRefs.size(), hTriRefs.begin());
			table.triNodes = hTriNodes.empty() ? NULL : allocateInto(asset->allocations, hTriNodes.size(), hTriNodes.begin());
			table.triShape = hTriShape.empty() ? NULL : allocateInto(asset->allocations, hTriShape.size(), hTriShape.begin());
			table.triMat = hTriMat.empty() ? NULL : allocateInto(asset->allocations, hTriMat.size(), hTriMat.begin());
			table.hingeOffsets = allocateInto(asset->allocations, hHingeOffsets.size(), hHingeOffsets.begin());
			table.hingeRefs = hHingeRefs.empty() ? NULL : allocateInto(asset->allocations, hHingeRefs.size(), hHingeRefs.begin());
			table.hingeNodes = hHingeNodes.empty() ? NULL : allocateInto(asset->allocations, hHingeNodes.size(), hHingeNodes.begin());
			table.hingeRest = hHingeRest.empty() ? NULL : allocateInto(asset->allocations, hHingeRest.size(), hHingeRest.begin());
			table.startInvMass = allocateInto<SurfacePosition>(asset->allocations, table.count);
			table.hatPos = allocateInto<SurfacePosition>(asset->allocations, table.count);
			table.snapshot4 = allocateInto<SurfacePosition>(asset->allocations, table.count);

			if (!disableSelfCollision)
			{
				table.selfCounts = allocateInto<PxU32>(asset->allocations, table.count);
				// Dynamic OGC self-collision working buffers: start lightweight (8 * verts, min 4096)
				// and grow proactively on demand up to 32 * verts (bounded by arena reserve) when
				// GPU signals >60% utilization via mappedFailure[2] or overflow bit (1u << 16).
				const PxU32 ceilingCap = 32u * table.count;
				if (ceilingCap > (PX_MAX_U32 >> 5u))
					{ failReason = "feature_cap_overflow"; return false; }
				asset->ogcMaxFeatCap = ceilingCap;
				const PxU32 initFeatCap = PxMax(4096u, 8u * table.count);
				if (!allocateOgcBuffers(*asset, initFeatCap, failReason))
					return false;
			}
			else
			{
				table.selfCounts = NULL;
				asset->ogcMaxFeatCap = 0u;
				asset->ogcAtCeiling = true;
			}
			size_t freeMem = 0u, totalMem = 0u;
			solver.mCudaContextManager->getDeviceMemoryInfo(freeMem, totalMem);

			table.diagnostics = reinterpret_cast<PxU32*>(asset->totals.getDevicePtr());
			PxU32* fPtr = reinterpret_cast<PxU32*>(asset->flagsBuf.getDevicePtr());
			table.dynamicCount = fPtr + 0;
			table.femAttachCount = fPtr + 1;
			table.solvedStandalone = fPtr + 2;
			if (!check(solver.mCudaContext->memsetD32Async(asset->totals.getDevicePtr(), 0u, 8u, solver.mStream), "reset counters"))
				return false;
			if (!disableSelfCollision)
			{
				if (!check(solver.mCudaContext->memsetD32Async(CUdeviceptr(table.featureCount), 0u, 3u, solver.mStream), "reset feature counts") ||
					!check(solver.mCudaContext->memsetD32Async(CUdeviceptr(table.planeRanges), 0u, table.count * 4u, solver.mStream), "reset plane ranges") ||
					!check(solver.mCudaContext->memsetD32Async(CUdeviceptr(table.selfCounts), 0u, table.count, solver.mStream), "reset self counts"))
					return false;
			}
			if (!configureCoopGrid(surfacePrepareCoop, table.count, asset->grid))
				return false;
			asset->bakedMesh = mesh;
			if (solver.mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_SURFACE_STATS))
				std::printf("[NATIVE_SURFACE_ASSET] slot=%u vertices=%u faces=%u materialRows=%u colors=%u levels=%u selfColl=%u blocks=%u featCap=%u pairCap=%u freeMB=%u\n",
					slot, table.count, mesh->getNbTriangles(), cook.elements.size(), table.colors, table.numLevels,
					disableSelfCollision ? 0u : 1u, asset->grid, table.featureCapacity, table.pairCapacity,
					PxU32(freeMem / (1024u * 1024u)));
		}
		return !failed && asset->grid > 0u;
	}

	bool bindVolumeSlot(PxgSimulationController& controller, PxU32 slot, PxU32& outAssetIndex)
	{
		auto* body = controller.getBodySimManager().mDeformableVolumes[slot];
		if (!body || !body->getSimulationMesh() || !body->getAuxData())
			return false;
		const auto& c = body->getCore();
		// Route B relaxed admission gates: accepts any solverIterationCounts >= 1,
		// any finite maxLinearVelocity > 0, optional speculative CCD, and self-collision flags.
		if (c.materialHandles.size() != 1 || c.cpuMaterialModel != PxDeformableVolumeMaterialModel::eNEO_HOOKEAN ||
			!(c.cpuElasticityDamping >= 0.f && PxIsFinite(c.cpuElasticityDamping)) ||
			!(c.linearDamping >= 0.f && PxIsFinite(c.linearDamping)) ||
			c.kinematicTarget || c.volumeFlags ||
			c.bodyFlags.isSet(PxDeformableBodyFlag::eKINEMATIC) ||
			(c.solverIterationCounts & 255u) < 1u ||
			!(c.maxLinearVelocity > 0.f && PxIsFinite(c.maxLinearVelocity)))
			return false;
		const PxReal E = c.cpuYoungs, nu = c.cpuPoissons;
		if (!(E > 0.f && PxIsFinite(E) && nu > -1.f && nu < 0.5f))
			return false;

		if (!resolveVolumeKernels() || !ensureMappedStatus())
			return false;

		VolumeAsset* asset = findOrCreateVolume(slot);
		asset->seen = true;
		outAssetIndex = PX_MAX_U32;
		for (PxU32 i = 0u; i < mVolumes.size(); ++i)
			if (mVolumes[i] == asset) { outAssetIndex = i; break; }

		const PxTetrahedronMesh* simMesh = body->getSimulationMesh();
		const void* auxData = body->getAuxData();
		const bool cacheValid = (asset->vertCount != 0u) && (asset->simMesh == simMesh) &&
			(asset->auxData == auxData) && (asset->slot == slot) &&
			(asset->vertCount == simMesh->getNbVertices()) && (asset->tetCount == simMesh->getNbTetrahedrons());

		if (!cacheValid)
		{
			if (!asset->cook.build(*simMesh, *static_cast<Gu::DeformableVolumeAuxData*>(body->getAuxData())))
				return false;
			asset->simMesh = simMesh;
			asset->auxData = auxData;
			asset->vertCount = simMesh->getNbVertices();
			asset->tetCount = simMesh->getNbTetrahedrons();
			++asset->cookVersion;
			if (solver.mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_VOLUME_STATS))
				std::printf("[NATIVE_VOLUME_ASSET] slot=%u vertices=%u tets=%u vertexColors=%u\n",
					slot, asset->vertCount, asset->tetCount, asset->cook.nbColors);
		}
		return !failed && asset->cook.nbColors > 0u;
	}

	bool rebuildGlobalVolumePoolIfNeeded(PxgSimulationController& controller)
	{
		const PxU32 nbAct = mActiveVolumeIndices.size();
		if (nbAct == 0u)
		{
			volPool.nbActiveActors = 0u;
			volPool.totalVerts = 0u;
			volPool.totalTets = 0u;
			volPool.nbColors = 0u;
			return true;
		}

		const auto& simMgr = controller.getBodySimManager();
		bool anyElasticDamp = false;
		PxU64 hash = 14695981039346656037ull;
		auto mix = [&](PxU32 v)
		{
			hash ^= PxU64(v);
			hash *= 1099511628211ull;
		};
		mix(nbAct);
		mix(mNumSoftBodySlots);
		for (PxU32 a = 0u; a < nbAct; ++a)
		{
			const VolumeAsset& va = *mVolumes[mActiveVolumeIndices[a]];
			const auto& core = simMgr.mDeformableVolumes[va.slot]->getCore();
			if (core.cpuElasticityDamping > 0.f)
				anyElasticDamp = true;
			mix(va.slot);
			mix(va.cookVersion);
			mix(va.vertCount);
			mix(va.tetCount);
		}
		mix(anyElasticDamp ? 1u : 0u);

		if (hash == volPoolTopologyHash && volPool.nbActiveActors == nbAct &&
			volPoolHasStartMetrics == anyElasticDamp && volPool.totalVerts > 0u)
			return true;

		releaseVolumePoolAllocations();

		PxU32 totalVerts = 0u;
		PxU32 totalTets = 0u;
		PxU32 maxColors = 0u;
		for (PxU32 a = 0u; a < nbAct; ++a)
		{
			const VolumeAsset& va = *mVolumes[mActiveVolumeIndices[a]];
			totalVerts += va.vertCount;
			totalTets += va.tetCount;
			maxColors = PxMax(maxColors, va.cook.nbColors);
		}
		if (totalVerts == 0u || totalTets == 0u || maxColors == 0u)
			return false;

		PxArray<Dy::AvbdNodalVolumeElement> gElems;
		PxArray<PxU32> gTetActor;
		PxArray<PxU32> gVertTetOffsets;
		PxArray<PxU32> gVertTetRefs;
		PxArray<PxU32> gVertActor;
		PxArray<PxU32> gVertLocalId;
		PxArray<PxU32> gSlotToActive;
		PxArray<PxU32> gColorOffsets;
		PxArray<PxU32> gColorOrder;

		gElems.resize(totalTets);
		gTetActor.resize(totalTets);
		gVertTetOffsets.resize(totalVerts + 1u, 0u);
		gVertTetRefs.resize(4u * totalTets);
		gVertActor.resize(totalVerts);
		gVertLocalId.resize(totalVerts);
		gSlotToActive.resize(PxMax(1u, mNumSoftBodySlots), PX_MAX_U32);
		hostVolColorCounts.forceSize_Unsafe(0);
		hostVolColorCounts.resize(maxColors, 0u);

		PxU32 vBase = 0u;
		PxU32 tBase = 0u;
		PxU32 refBase = 0u;
		for (PxU32 a = 0u; a < nbAct; ++a)
		{
			const VolumeAsset& va = *mVolumes[mActiveVolumeIndices[a]];
			if (va.slot < gSlotToActive.size())
				gSlotToActive[va.slot] = a;
			for (PxU32 k = 0u; k < va.tetCount; ++k)
			{
				Dy::AvbdNodalVolumeElement e = va.cook.elements[k];
				for (PxU32 j = 0u; j < 4u; ++j)
					e.nodes[j] += vBase;
				gElems[tBase + k] = e;
				gTetActor[tBase + k] = a;
			}
			for (PxU32 v = 0u; v < va.vertCount; ++v)
			{
				gVertActor[vBase + v] = a;
				gVertLocalId[vBase + v] = v;
				gVertTetOffsets[vBase + v] = refBase + va.cook.vertexTetOffsets[v];
			}
			const PxU32 nbRefs = va.cook.vertexTetRefs.size();
			for (PxU32 r = 0u; r < nbRefs; ++r)
			{
				const PxU32 packed = va.cook.vertexTetRefs[r];
				gVertTetRefs[refBase + r] = (((packed >> 2) + tBase) << 2) | (packed & 3u);
			}
			for (PxU32 c = 0u; c < va.cook.nbColors; ++c)
				hostVolColorCounts[c] += (va.cook.vertexColorEnds[c + 1u] - va.cook.vertexColorEnds[c]);

			vBase += va.vertCount;
			tBase += va.tetCount;
			refBase += nbRefs;
		}
		gVertTetOffsets[totalVerts] = refBase;

		gColorOffsets.resize(maxColors + 1u, 0u);
		PxArray<PxU32> writeCursor;
		writeCursor.resize(maxColors, 0u);
		for (PxU32 c = 0u; c < maxColors; ++c)
		{
			gColorOffsets[c + 1u] = gColorOffsets[c] + hostVolColorCounts[c];
			writeCursor[c] = gColorOffsets[c];
		}
		gColorOrder.resize(totalVerts);
		vBase = 0u;
		for (PxU32 a = 0u; a < nbAct; ++a)
		{
			const VolumeAsset& va = *mVolumes[mActiveVolumeIndices[a]];
			for (PxU32 c = 0u; c < va.cook.nbColors; ++c)
			{
				const PxU32 beg = va.cook.vertexColorEnds[c];
				const PxU32 end = va.cook.vertexColorEnds[c + 1u];
				for (PxU32 idx = beg; idx < end; ++idx)
					gColorOrder[writeCursor[c]++] = vBase + va.cook.vertexOrder[idx];
			}
			vBase += va.vertCount;
		}

		volPool = {};
		volPool.elements = allocateInto(volPoolAllocations, totalTets, gElems.begin());
		volPool.tetActor = allocateInto(volPoolAllocations, totalTets, gTetActor.begin());
		volPool.vertexTetOffsets = allocateInto(volPoolAllocations, totalVerts + 1u, gVertTetOffsets.begin());
		volPool.vertexTetRefs = allocateInto(volPoolAllocations, gVertTetRefs.size(), gVertTetRefs.begin());
		volPool.vertexActor = allocateInto(volPoolAllocations, totalVerts, gVertActor.begin());
		volPool.vertexLocalId = allocateInto(volPoolAllocations, totalVerts, gVertLocalId.begin());
		volPool.globalColorOrder = allocateInto(volPoolAllocations, totalVerts, gColorOrder.begin());
		volPool.globalColorOffsets = allocateInto(volPoolAllocations, maxColors + 1u, gColorOffsets.begin());
		volPool.slotToActive = allocateInto(volPoolAllocations, gSlotToActive.size(), gSlotToActive.begin());
		volPool.posStart = allocateInto<PxVec3>(volPoolAllocations, totalVerts);
		volPool.posCurr = allocateInto<PxVec3>(volPoolAllocations, totalVerts);
		volPool.posHat = allocateInto<PxVec3>(volPoolAllocations, totalVerts);
		volPool.invMass = allocateInto<PxReal>(volPoolAllocations, totalVerts);
		volPool.vertStiff = allocateInto<PxReal>(volPoolAllocations, totalVerts);
		volPool.coupleHeads = allocateInto<PxU32>(volPoolAllocations, totalVerts);
		volPool.femAttachHeads = allocateInto<PxU32>(volPoolAllocations, totalVerts);
		volPool.tetMinJ = allocateInto<PxReal>(volPoolAllocations, totalTets);
		volPool.startMetrics = anyElasticDamp ? allocateInto<PxMat33>(volPoolAllocations, totalTets) : NULL;
		volPool.actorInvalid = allocateInto<PxU32>(volPoolAllocations, nbAct);
		volPool.actorHatBad = allocateInto<PxU32>(volPoolAllocations, nbAct);
		volPool.failure = deviceVolumeFailure;
		volPool.totalVerts = totalVerts;
		volPool.totalTets = totalTets;
		volPool.nbColors = maxColors;
		volPool.nbActiveActors = nbAct;
		volPool.numSoftBodySlots = mNumSoftBodySlots;

		volActorsDev.allocate(size_t(nbAct) * sizeof(AvbdVolumeActorDesc), PX_FL);
		volPool.actors = reinterpret_cast<const AvbdVolumeActorDesc*>(volActorsDev.getDevicePtr());

		volPoolTopologyHash = hash;
		volPoolHasStartMetrics = anyElasticDamp;
		return !failed;
	}

	void checkVolumeResult()
	{
		if (!mVolumes.empty() && mappedFailure && *static_cast<volatile PxU32*>(mappedFailure + 1))
		{
			const PxU32 reason = mappedFailure[1];
			mappedFailure[1] = 0u;
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"AVBD device volume step not published (contact 1, material 2, local solve 4, determinant 8, capacity 16, NP 32, status %u).", reason);
		}
	}

	bool hasActiveCloths() const { return !mActiveClothIndices.empty(); }
	bool hasActiveVolumes() const { return !mActiveVolumeIndices.empty(); }
	bool hasLargeCloths() const { return !mLargeClothLocalIndices.empty(); }
	bool hasActiveFemAttachments() const { return mNbFemAttachments > 0u || mHasFemContacts; }

	struct LoopGraphState
	{
		CUdeviceptr activeClothTablesPtr;
		CUdeviceptr compactClothIdsPtr;
		CUdeviceptr clothBufferPtr;
		CUdeviceptr volPoolDevPtr;
		CUdeviceptr volPosCurrPtr;
		PxU64 volTopologyHash;
		PxU32 nbCompactCloths;
		PxU32 numClothSlots;
		PxU32 volTotalVerts;
		PxU32 volNbColors;
		PxU32 couplingBlocks;
		CUdeviceptr particleFemDescPtr;
		PxU32 particleFemRowBlocks;
		PxU32 particleFemVertBlocks;
	};

	LoopGraphState getLoopGraphState() const
	{
		LoopGraphState st = {};
		st.activeClothTablesPtr = mCompactClothLocalIndices.empty() ? 0 : activeClothTablesDev.getDevicePtr();
		st.compactClothIdsPtr = mCompactClothLocalIndices.empty() ? 0 : compactClothIndicesDev.getDevicePtr();
		st.clothBufferPtr = mActiveClothIndices.empty() ? 0 : reinterpret_cast<CUdeviceptr>(clothBuffer);
		st.volPoolDevPtr = (volPool.nbActiveActors > 0u) ? volPoolDev.getDevicePtr() : 0;
		st.volPosCurrPtr = (volPool.nbActiveActors > 0u) ? reinterpret_cast<CUdeviceptr>(volPool.posCurr) : 0;
		st.volTopologyHash = (volPool.nbActiveActors > 0u) ? volPoolTopologyHash : 0ull;
		st.nbCompactCloths = mCompactClothLocalIndices.size();
		st.numClothSlots = mActiveClothIndices.empty() ? 0u : mNumClothSlots;
		st.volTotalVerts = (volPool.nbActiveActors > 0u) ? volPool.totalVerts : 0u;
		st.volNbColors = (volPool.nbActiveActors > 0u) ? volPool.nbColors : 0u;
		st.couplingBlocks = PxClamp((PxMax(mTotalCouplingEst, mFemAttachCap) + 255u) / 256u, 1u, solver.scaleSmBlocks(3u, AVBD_GPU_MAX_COOP_BLOCKS));
		st.particleFemDescPtr = mParticleFemActive ? particleFemDescDev.getDevicePtr() : 0;
		st.particleFemRowBlocks = mParticleFemActive ? mParticleFemRowBlocks : 0u;
		st.particleFemVertBlocks = mParticleFemActive ? mParticleFemVertBlocks : 0u;
		return st;
	}

	SurfaceProgram(PxgAvbdCudaSolverCore& owner, PxgAllocatorDesc& alloc)
		: solver(owner)
		, deviceAlloc(alloc.deviceAlloc)
		, queryDistances(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, rows(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, activeClothTablesDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, clothSlotToActiveDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, compactClothIndicesDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, activeClothVertOffsetsDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, activeClothSlotsDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, particleFemDescDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, particleFemRowsDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, particleFemCountDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, particleFemLoadsDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, femNpDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, volPoolDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
		, volActorsDev(alloc.deviceAlloc, PxsHeapStats::eSOLVER)
	{
	}

	~SurfaceProgram() { release(); }

	CUdeviceptr queryRange(CUdeviceptr base, size_t bytes, CUstream stream)
	{
		if (fatalError)
			return 0;
		auto* ctrl = solver.mGpuContext->getSimulationController();
		PxU32 n = ctrl->getNbActiveFEMCloths();
		if (!n)
			return base;
		if (!resolveSurfaceKernels())
			return 0;
		auto* sim = ctrl->getSimulationCore();
		queryDistances.allocate(bytes, PX_FL);
		CUdeviceptr dst = queryDistances.getDevicePtr(), cloth = sim->getFEMClothBuffer().getDevicePtr(),
			ids = sim->getActiveFEMClothBuffer().getDevicePtr(), elems = sim->getFEMClothElementIndexBuffer().getDevicePtr(),
			travel = ctrl->getFEMClothCore()->getSpeculativeCCDContactOffset().mPtr;
		void* args[] = { &cloth, &ids, &elems, &travel, &dst, &n };
		if (!check(solver.mCudaContext->memcpyDtoDAsync(dst, base, bytes, stream), "NP query table") ||
			!check(solver.mCudaContext->launchKernel(writeRange, (n + 63u) / 64u, 1u, 1u, 64u, 1u, 1u, 0u, stream, args, NULL, PX_FL), "swept NP range"))
			return 0;
		return dst;
	}

	void prepare()
	{
		auto* controller = solver.mGpuContext->getSimulationController();
		prepared = false;
		failed = fatalError;
		mActiveClothIndices.clear();
		mActiveVolumeIndices.clear();
		mCompactClothLocalIndices.clear();
		mLargeClothLocalIndices.clear();
		mHasFemContacts = false;
		if (fatalError)
			return;

		PxU32 clothStatus = 0u;
		PxU32 growMask = 0u;
		if (mappedFailure)
		{
			clothStatus = *static_cast<volatile PxU32*>(mappedFailure);
			growMask = *static_cast<volatile PxU32*>(mappedFailure + 2);
		}
		const PxU32 clothFailureReason = clothStatus & 0xFFFFu;
		const bool capOverflow = ((clothFailureReason & 0xEu) != 0u) || ((clothStatus & (1u << 16)) != 0u);
		if (clothStatus != 0u)
			mappedFailure[0] = 0u;
		if (clothFailureReason != 0u)
		{
			++mClothRejectedCount;
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"CUDA surface rejected the previous step (reason=0x%x); the last valid positions were retained.", clothFailureReason);
		}
		if ((growMask != 0u || capOverflow) && !mCloths.empty())
		{
			bool anyNeedGrow = false;
			for (PxU32 i = 0u; i < mCloths.size(); ++i)
			{
				ClothAsset* a = mCloths[i];
				if (!a->bakedMesh || a->disableSelfCollision || a->ogcAtCeiling)
					continue;
				const bool flagged = capOverflow || ((growMask & (1u << (a->slot & 31u))) != 0u);
				if (flagged && a->table.featureCapacity < a->ogcMaxFeatCap)
				{
					const PxU32 fitCap = computeOgcMaxFit(a->ogcMaxFeatCap, a->ogcAllocatedBytes);
					if (fitCap > a->table.featureCapacity + PxMax(1024u, a->table.featureCapacity / 8u))
					{
						anyNeedGrow = true;
						break;
					}
					else
					{
						a->ogcAtCeiling = true;
					}
				}
			}
			if (anyNeedGrow)
			{
				if (solver.mStream)
					solver.mCudaContext->streamSynchronize(solver.mStream);
				if (mappedFailure)
					mappedFailure[2] = 0u;
				for (PxU32 i = 0u; i < mCloths.size(); ++i)
				{
					ClothAsset* a = mCloths[i];
					if (!a->bakedMesh || a->disableSelfCollision || a->ogcAtCeiling)
						continue;
					const bool flagged = capOverflow || ((growMask & (1u << (a->slot & 31u))) != 0u);
					if (!flagged || a->table.featureCapacity >= a->ogcMaxFeatCap)
						continue;
					const PxU32 oldCap = a->table.featureCapacity;
					const PxU32 fitCap = computeOgcMaxFit(a->ogcMaxFeatCap, a->ogcAllocatedBytes);
					const PxU32 targetCap = PxMin(fitCap, PxMax(oldCap * 2u, oldCap + 4096u));
					if (targetCap > oldCap + PxMax(1024u, oldCap / 8u))
					{
						const char* growErr = "ogc_grow";
						if (!allocateOgcBuffers(*a, targetCap, growErr))
							return;
						if (solver.mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_SURFACE_STATS))
							std::printf("[NATIVE_SURFACE_OGC_GROW] slot=%u featCap=%u->%u pairCap=%u\n",
								a->slot, oldCap, a->table.featureCapacity, a->table.pairCapacity);
					}
					else
					{
						a->ogcAtCeiling = true;
					}
				}
			}
			else if (mappedFailure)
			{
				mappedFailure[2] = 0u;
			}
		}

		const PxU32 nbCloths = controller->getNbActiveFEMCloths();
		const PxU32 nbVolumes = controller->getNbActiveSoftBodies();
		if (!nbCloths && !nbVolumes)
			return;

		if (!resolveCouplingKernels())
			return;

		auto* simCore = controller->getSimulationCore();
		mNumClothSlots = controller->getNbFEMCloths();
		mNumSoftBodySlots = controller->getNbSoftBodies();
		const PxU32 nbRigidClothAtt = simCore->getNbActiveRigidClothAttachments();
		const PxU32 nbRigidVolAtt = simCore->getNbRigidSoftBodyAttachments();
		const PxU32 nbCC = simCore->getNbActiveClothClothAttachments();
		const PxU32 nbVV = simCore->getNbSoftBodySoftBodyAttachments();
		const PxU32 nbCV = simCore->getNbClothSoftBodyAttachments();
		mNbFemAttachments = nbCC + nbVV + nbCV;

		PxU32 clothContactCap = 0u;
		PxU32 volContactCap = 0u;
		PxU32 vvContactCap = 0u;
		PxU32 cvContactCap = 0u;
		if (nbCloths > 0u)
			clothContactCap = controller->getFEMClothCore()->getMaxContacts();
		if (nbVolumes > 0u)
		{
			auto* sbCore = controller->getSoftBodyCore();
			volContactCap = PxU32(sbCore->getRigidContactInfos().getSize() / sizeof(PxgFemOtherContactInfo));
			vvContactCap = PxU32(sbCore->getVolumeContactOrVTContactInfos().getSize() / sizeof(PxgFemFemContactInfo));
			if (nbCloths > 0u)
				cvContactCap = PxU32(sbCore->getClothVsSoftBodyContactInfos().getSize() / sizeof(PxgFemFemContactInfo));
		}

		const PxU32 estRows = clothContactCap + volContactCap + nbRigidClothAtt + nbRigidVolAtt;
		mTotalCouplingEst = PxMax(256u, estRows);
		mFemAttachCap = PxMax(16u, mNbFemAttachments + vvContactCap + cvContactCap);
		solver.bindSoftCouplingBuffers(mTotalCouplingEst, mFemAttachCap);

		AvbdGpuCouplingRow* couplingRowsPtr = solver.mSharedDesc->iterativeData.softCouplingRows;
		AvbdGpuFemAttachRow* femAttachRowsPtr = solver.mSharedDesc->iterativeData.softFemAttachRows;
		const PxU32 numRigid = PxMax(1u, solver.mTotalBodies);
		const PxU32 bodyOffset = 1u + (solver.mGpuContext ? solver.mGpuContext->mKinematicCount : 0u);
		mHasDynamicRigids = (solver.mTotalBodies > bodyOffset) || (solver.mNbActiveArticulations > 0u);
		mHasRigidClothAttach = (nbRigidClothAtt > 0u);

		for (PxU32 i = 0u; i < mCloths.size(); ++i) mCloths[i]->seen = false;
		for (PxU32 i = 0u; i < mVolumes.size(); ++i) mVolumes[i]->seen = false;

		if (nbCloths > 0u)
		{
			auto* np = controller->getFEMClothCore();
			clothBuffer = reinterpret_cast<const PxgFEMCloth*>(simCore->getFEMClothBuffer().getDevicePtr());
			synchronizeStreams(solver.mCudaContext, np->getStream(), solver.mStream);
			rows.allocate(size_t(PxMax(1u, clothContactCap)) * sizeof(SurfaceRigidRow), PX_FL);

			const PxU32* activeCloths = controller->getActiveFEMCloths();
			for (PxU32 i = 0u; i < nbCloths; ++i)
			{
				PxU32 assetIdx = PX_MAX_U32;
				const char* reason = "unknown";
				if (!bindClothSlot(*controller, activeCloths[i], assetIdx, reason))
				{
					mActiveClothIndices.clear();
					mCompactClothLocalIndices.clear();
					mLargeClothLocalIndices.clear();
					failed = true;
					PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
						"CUDA AVBD cloth rejected (slot=%u reason=%s).", activeCloths[i], reason);
					return;
				}
				ClothAsset& asset = *mCloths[assetIdx];
				asset.table.capacity = clothContactCap;
				asset.table.nrRows = reinterpret_cast<const PxU32*>(np->getRigidContactCount().getDevicePtr());
				asset.table.rows = reinterpret_cast<SurfaceRigidRow*>(rows.getDevicePtr());
				asset.table.couplingRows = couplingRowsPtr;
				asset.table.femAttachRows = femAttachRowsPtr;
				asset.table.numRigidBodies = numRigid;
				asset.table.hasJoints = (solver.mPairs.count > 0u || solver.mNbActiveArticulations > 0u) ? 1u : 0u;
				asset.table.attachRows = NULL;
				asset.table.attachHeads = NULL;
				asset.table.attachCount = 0u;
				const PxU32 localIdx = mActiveClothIndices.size();
				mActiveClothIndices.pushBack(assetIdx);
				if (asset.table.count <= kCompactClothMaxVerts)
					mCompactClothLocalIndices.pushBack(localIdx);
				else
					mLargeClothLocalIndices.pushBack(localIdx);
			}
		}

		if (nbVolumes > 0u)
		{
			auto* np = controller->getSoftBodyCore();
			softBodies = simCore->getSoftBodyBuffer().getTypedPtr();
			synchronizeStreams(solver.mCudaContext, np->getStream(), solver.mStream);

			const PxU32* activeVols = controller->getActiveSoftBodies();
			for (PxU32 i = 0u; i < nbVolumes; ++i)
			{
				PxU32 assetIdx = PX_MAX_U32;
				if (!bindVolumeSlot(*controller, activeVols[i], assetIdx))
				{
					mActiveClothIndices.clear();
					mActiveVolumeIndices.clear();
					mCompactClothLocalIndices.clear();
					mLargeClothLocalIndices.clear();
					failed = true;
					PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
						"AVBD device volume requires Neo-Hookean mesh, nonnegative damping, finite maxLinearVelocity, and non-kinematic body.");
					return;
				}
				mActiveVolumeIndices.pushBack(assetIdx);
			}
		}

		// Retire cached assets whose actors were removed from the scene.
		const auto& simMgr = controller->getBodySimManager();
		for (PxU32 i = mCloths.size(); i-- > 0u;)
		{
			ClothAsset* a = mCloths[i];
			if (!a->seen && (a->slot >= simMgr.mDeformableSurfaces.size() || simMgr.mDeformableSurfaces[a->slot] == NULL))
			{
				a->releaseAllocations(deviceAlloc);
				PX_DELETE(a);
				mCloths.remove(i);
				for (PxU32 k = 0u; k < mActiveClothIndices.size(); ++k)
					if (mActiveClothIndices[k] > i) --mActiveClothIndices[k];
			}
		}
		for (PxU32 i = mVolumes.size(); i-- > 0u;)
		{
			VolumeAsset* a = mVolumes[i];
			if (!a->seen && (a->slot >= simMgr.mDeformableVolumes.size() || simMgr.mDeformableVolumes[a->slot] == NULL))
			{
				PX_DELETE(a);
				mVolumes.remove(i);
				for (PxU32 k = 0u; k < mActiveVolumeIndices.size(); ++k)
					if (mActiveVolumeIndices[k] > i) --mActiveVolumeIndices[k];
			}
		}

		if (!mActiveVolumeIndices.empty())
		{
			if (!rebuildGlobalVolumePoolIfNeeded(*controller))
			{
				failed = true;
				return;
			}
		}
		else
		{
			volPool.nbActiveActors = 0u;
			volPool.totalVerts = 0u;
			volPool.totalTets = 0u;
			volPool.nbColors = 0u;
		}

		mHasFemContacts = !mActiveVolumeIndices.empty() &&
			((simMgr.mActiveSelfCollisionSoftBodiesStaging.size() > 0) ||
			 (mActiveVolumeIndices.size() >= 2u) ||
			 !mActiveClothIndices.empty());

		prepared = (!mActiveClothIndices.empty() || !mActiveVolumeIndices.empty()) && !failed;
	}

	bool prepareStep(const PxVec3& gravity, PxgPBDParticleSystemCore* particleCore = NULL, PxReal particleOuterItersF = 4.0f)
	{
		if (failed || !prepared)
			return false;
		mParticleFemActive = false;
		mTotalActiveClothVerts = 0u;
		auto* controller = solver.mGpuContext->getSimulationController();
		auto* simCore = controller->getSimulationCore();
		const auto& simMgr = controller->getBodySimManager();
		const PxU32 numRigid = PxMax(1u, solver.mTotalBodies);
		const PxU32 hasJoints = (solver.mPairs.count > 0u || solver.mNbActiveArticulations > 0u) ? 1u : 0u;

		// Pre-allocate unified per-FEM-vertex particle-fluid load buffer so activeClothTablesDev
		// and volPoolDev bind valid pointers on their single upload.
		const bool hasActiveParticles = (particleCore != NULL &&
			simMgr.mActivePBDParticleSystems.size() > 0u &&
			particleCore->getMaxParticles() > 0u &&
			particleCore->getNbTotalParticleSystems() > 0u);
		mHostActiveClothVertOffsets.forceSize_Unsafe(0);
		mHostActiveClothSlots.forceSize_Unsafe(0);
		PxU32 cVertCursor = 0u;
		for (PxU32 i = 0u; i < mActiveClothIndices.size(); ++i)
		{
			const ClothAsset& ca = *mCloths[mActiveClothIndices[i]];
			mHostActiveClothVertOffsets.pushBack(cVertCursor);
			mHostActiveClothSlots.pushBack(ca.slot);
			cVertCursor += ca.table.count;
		}
		mHostActiveClothVertOffsets.pushBack(cVertCursor);
		mTotalActiveClothVerts = cVertCursor;
		const PxU32 totalFemVerts = mTotalActiveClothVerts + ((volPool.nbActiveActors > 0u) ? volPool.totalVerts : 0u);
		const AvbdGpuParticleFemVertLoad* pfLoadsBase = NULL;
		if (hasActiveParticles && totalFemVerts > 0u)
		{
			const size_t needBytes = size_t(totalFemVerts) * sizeof(AvbdGpuParticleFemVertLoad);
			if (particleFemLoadsDev.getSize() < needBytes)
				particleFemLoadsDev.allocate(needBytes, PX_FL);
			pfLoadsBase = reinterpret_cast<const AvbdGpuParticleFemVertLoad*>(particleFemLoadsDev.getDevicePtr());
		}

		// 1) Reset unified coupling counters and per-body coupling counts.
		{
			const PxU32 resetBlocks = PxMax(1u, (numRigid + 255u) / 256u);
			void* resetArgs[] = { &solver.mSharedDescd };
			if (!check(solver.mCudaContext->launchKernel(softCoupleReset, resetBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, resetArgs, NULL, PX_FL), "reset coupling"))
				return false;
		}

		// 2) Upload active cloth tables & compile ALL cloths in 2 scene-wide launches.
		if (!mActiveClothIndices.empty())
		{
			const PxU32 nbAct = mActiveClothIndices.size();
			mHostActiveClothTables.forceSize_Unsafe(0);
			mHostActiveClothTables.reserve(nbAct);
			mHostClothSlotToActive.forceSize_Unsafe(0);
			mHostClothSlotToActive.resize(PxMax(1u, mNumClothSlots), PX_MAX_U32);
			mMaxActiveClothVerts = 0u;
			for (PxU32 i = 0u; i < nbAct; ++i)
			{
				ClothAsset& asset = *mCloths[mActiveClothIndices[i]];
				SurfaceTable& t = asset.table;
				t.hasJoints = hasJoints;
				t.epoch = asset.epochs;
				const auto* surf = simMgr.mDeformableSurfaces[t.slot];
				t.gravity = (surf && (surf->getCore().actorFlags & PxActorFlag::eDISABLE_GRAVITY)) ? PxVec3(0.f) : gravity;
				t.linearDamping = surf ? PxMax(0.f, surf->getCore().linearDamping) : 0.f;
				t.maxLinearVelocity = surf ? surf->getCore().maxLinearVelocity : PX_MAX_REAL;
				t.particleFemLoads = pfLoadsBase ? (pfLoadsBase + mHostActiveClothVertOffsets[i]) : NULL;
				mHostActiveClothTables.pushBack(t);
				mMaxActiveClothVerts = PxMax(mMaxActiveClothVerts, t.count);
				if (t.slot < mHostClothSlotToActive.size())
					mHostClothSlotToActive[t.slot] = i;
			}
			activeClothTablesDev.allocate(size_t(nbAct) * sizeof(SurfaceTable), PX_FL);
			const CUdeviceptr prevSlotPtr = clothSlotToActiveDev.getDevicePtr();
			clothSlotToActiveDev.allocate(size_t(mHostClothSlotToActive.size()) * sizeof(PxU32), PX_FL);
			const bool slotMapChanged = !mClothMapsUploaded || prevSlotPtr != clothSlotToActiveDev.getDevicePtr() ||
				mUploadedClothSlotToActive.size() != mHostClothSlotToActive.size() ||
				(mHostClothSlotToActive.size() > 0u &&
				 memcmp(mUploadedClothSlotToActive.begin(), mHostClothSlotToActive.begin(),
					size_t(mHostClothSlotToActive.size()) * sizeof(PxU32)) != 0);
			if (!check(solver.mCudaContext->memcpyHtoDAsync(activeClothTablesDev.getDevicePtr(), mHostActiveClothTables.begin(),
					size_t(nbAct) * sizeof(SurfaceTable), solver.mStream), "upload cloth tables"))
				return false;
			if (slotMapChanged)
			{
				if (!check(solver.mCudaContext->memcpyHtoDAsync(clothSlotToActiveDev.getDevicePtr(), mHostClothSlotToActive.begin(),
						size_t(mHostClothSlotToActive.size()) * sizeof(PxU32), solver.mStream), "upload cloth slot map"))
					return false;
				mUploadedClothSlotToActive = mHostClothSlotToActive;
			}
			if (!mCompactClothLocalIndices.empty())
			{
				const CUdeviceptr prevCompactPtr = compactClothIndicesDev.getDevicePtr();
				compactClothIndicesDev.allocate(size_t(mCompactClothLocalIndices.size()) * sizeof(PxU32), PX_FL);
				const bool compactChanged = !mClothMapsUploaded || prevCompactPtr != compactClothIndicesDev.getDevicePtr() ||
					mUploadedCompactClothIds.size() != mCompactClothLocalIndices.size() ||
					memcmp(mUploadedCompactClothIds.begin(), mCompactClothLocalIndices.begin(),
						size_t(mCompactClothLocalIndices.size()) * sizeof(PxU32)) != 0;
				if (compactChanged)
				{
					if (!check(solver.mCudaContext->memcpyHtoDAsync(compactClothIndicesDev.getDevicePtr(), mCompactClothLocalIndices.begin(),
						size_t(mCompactClothLocalIndices.size()) * sizeof(PxU32), solver.mStream), "upload compact cloth ids"))
						return false;
					mUploadedCompactClothIds = mCompactClothLocalIndices;
				}
			}
			mClothMapsUploaded = true;

			CUdeviceptr tablesPtr = activeClothTablesDev.getDevicePtr();
			PxU32 nbActArg = nbAct;
			CUdeviceptr clothPtr = simCore->getFEMClothBuffer().getDevicePtr();
			const PxU32 beginBlocksX = PxMax(1u, (mMaxActiveClothVerts + 255u) / 256u);
			void* beginArgs[] = { &tablesPtr, &nbActArg, &clothPtr, &solver.mSharedDescd };
			if (!check(solver.mCudaContext->launchKernel(surfaceBeginAll, beginBlocksX, nbAct, 1u, 256u, 1u, 1u, 0u, solver.mStream, beginArgs, NULL, PX_FL), "surface begin all"))
				return false;

			auto* np = controller->getFEMClothCore();
			PxU32 clothSlotsArg = mNumClothSlots;
			CUdeviceptr countPtr = np->getRigidContactCount().getDevicePtr();
			PxU32 capArg = np->getMaxContacts();
			CUdeviceptr infosPtr = np->getRigidContactInfos().getDevicePtr();
			CUdeviceptr pointsPtr = np->getRigidContacts().getDevicePtr();
			CUdeviceptr normalsPtr = np->getRigidNormalPens().getDevicePtr();
			CUdeviceptr baryPtr = np->getRigidBarycentrics().getDevicePtr();
			CUdeviceptr mapPtr = solver.getSolverBodyIndices().mPtr;
			PxU32 bodiesArg = numRigid;
			CUdeviceptr rowsOutPtr = rows.getDevicePtr();
			CUdeviceptr slotMapPtr = clothSlotToActiveDev.getDevicePtr();
			auto* materials = solver.mGpuContext->getNarrowphaseCore();
			const auto& rigidBuffer = materials->mGpuMaterialManager.mGpuMaterialBuffer;
			const auto& clothMaterials = materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
			CUdeviceptr rigidData = rigidBuffer.getDevicePtr();
			CUdeviceptr clothData = clothMaterials.getDevicePtr();
			PxU32 rigidCount = PxU32(rigidBuffer.getSize() / sizeof(PxsMaterialData));
			PxU32 clothCount = PxU32(clothMaterials.getSize() / sizeof(PxsDeformableSurfaceMaterialData));
			PxU32 nbAttArg = simCore->getNbActiveRigidClothAttachments();
			CUdeviceptr rawAttArg = nbAttArg ? simCore->getRigidClothAttachments().mPtr : 0;
			CUdeviceptr actAttArg = nbAttArg ? simCore->getActiveRigidClothAttachments().mPtr : 0;
			void* compArgs[] = {
				&clothPtr, &clothSlotsArg, &countPtr, &capArg, &infosPtr, &pointsPtr, &normalsPtr, &baryPtr,
				&mapPtr, &bodiesArg, &rowsOutPtr, &tablesPtr, &slotMapPtr, &nbActArg, &solver.mSharedDescd,
				&rigidData, &rigidCount, &clothData, &clothCount,
				&rawAttArg, &actAttArg, &nbAttArg
			};
			const PxU32 surfCompileBlocks = PxClamp((PxMax(capArg, nbAttArg) + 127u) / 128u, 1u, solver.scaleSmBlocks(4u, AVBD_GPU_MAX_COOP_BLOCKS));
			if (!check(solver.mCudaContext->launchKernel(surfaceCompileAll, surfCompileBlocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, compArgs, NULL, PX_FL), "surface compile all"))
				return false;
		}

		// 3) Upload per-frame volume actor metadata & compile ALL active volumes in GlobalVolumePool.
		if (!mActiveVolumeIndices.empty())
		{
			const PxU32 nbAct = mActiveVolumeIndices.size();
			hostVolActors.forceSize_Unsafe(0);
			hostVolActors.reserve(nbAct);
			PxU32 vBase = 0u, tBase = 0u;
			for (PxU32 a = 0u; a < nbAct; ++a)
			{
				const VolumeAsset& va = *mVolumes[mActiveVolumeIndices[a]];
				const auto& c = simMgr.mDeformableVolumes[va.slot]->getCore();
				const PxReal E = c.cpuYoungs, nu = c.cpuPoissons;
				AvbdVolumeActorDesc desc = {};
				desc.gravity = (c.actorFlags & PxActorFlag::eDISABLE_GRAVITY) ? PxVec3(0.f) : gravity;
				desc.mu = E / (2.f * (1.f + nu));
				desc.lambda = E * nu / ((1.f + nu) * (1.f - 2.f * nu));
				desc.linearDamping = c.linearDamping;
				desc.elasticityDamping = c.cpuElasticityDamping;
				desc.maxLinearVelocity = c.maxLinearVelocity;
				desc.slot = va.slot;
				desc.vertexBase = vBase;
				desc.vertexCount = va.vertCount;
				desc.tetBase = tBase;
				desc.tetCount = va.tetCount;
				desc.hasElasticDamp = (c.cpuElasticityDamping > 0.f) ? 1u : 0u;
				hostVolActors.pushBack(desc);
				vBase += va.vertCount;
				tBase += va.tetCount;
			}
			const bool actorsChanged = !volPoolUploaded || uploadedVolActors.size() != hostVolActors.size() ||
				(hostVolActors.size() > 0u &&
				 memcmp(uploadedVolActors.begin(), hostVolActors.begin(), size_t(nbAct) * sizeof(AvbdVolumeActorDesc)) != 0);
			if (actorsChanged)
			{
				if (!check(solver.mCudaContext->memcpyHtoDAsync(volActorsDev.getDevicePtr(), hostVolActors.begin(),
					size_t(nbAct) * sizeof(AvbdVolumeActorDesc), solver.mStream), "upload volume actors"))
					return false;
				uploadedVolActors = hostVolActors;
			}

			auto* np = controller->getSoftBodyCore();
			auto* materials = solver.mGpuContext->getNarrowphaseCore();
			const auto& rigidMatBuf = materials->mGpuMaterialManager.mGpuMaterialBuffer;
			const auto& softMatBuf = materials->mGpuFEMMaterialManager.mGpuMaterialBuffer;
			volPool.np.info = np->getRigidContactInfos().getTypedPtr();
			volPool.np.points = np->getRigidContacts().getTypedPtr();
			volPool.np.normals = np->getRigidNormalPens().getTypedPtr();
			volPool.np.barycentrics = np->getRigidBarycentrics().getTypedPtr();
			volPool.np.rigidMaterials = reinterpret_cast<const PxsMaterialData*>(rigidMatBuf.getDevicePtr());
			volPool.np.volumeMaterials = reinterpret_cast<const PxsDeformableVolumeMaterialData*>(softMatBuf.getDevicePtr());
			volPool.np.rigidMaterialCount = PxU32(rigidMatBuf.getSize() / sizeof(PxsMaterialData));
			volPool.np.volumeMaterialCount = PxU32(softMatBuf.getSize() / sizeof(PxsDeformableVolumeMaterialData));
			volPool.np.capacity = PxU32(np->getRigidContactInfos().getSize() / sizeof(PxgFemOtherContactInfo));
			volPool.rigidContacts = np->getRigidContactCount().getTypedPtr();
			volPool.volumeContacts = np->getVolumeContactOrVTContactCount().getTypedPtr();
			volPool.numRigidBodies = numRigid;
			volPool.solverIndices = reinterpret_cast<const PxU32*>(solver.getSolverBodyIndices().mPtr);
			volPool.nbRigidAttach = simCore->getNbRigidSoftBodyAttachments();
			volPool.rawAttach = volPool.nbRigidAttach ? reinterpret_cast<const PxgFEMRigidAttachment*>(simCore->getRigidSoftBodyAttachments().mPtr) : NULL;
			volPool.activeAttachIds = volPool.nbRigidAttach ? reinterpret_cast<const PxU32*>(simCore->getActiveRigidSoftBodyAttachments().mPtr) : NULL;
			volPool.particleFemLoads = pfLoadsBase ? (pfLoadsBase + mTotalActiveClothVerts) : NULL;
			const CUdeviceptr prevPoolPtr = volPoolDev.getDevicePtr();
			volPoolDev.allocate(sizeof(AvbdGlobalVolumePool), PX_FL);
			const bool poolChanged = !volPoolUploaded || prevPoolPtr != volPoolDev.getDevicePtr() ||
				memcmp(&uploadedVolPool, &volPool, sizeof(AvbdGlobalVolumePool)) != 0;
			if (poolChanged)
			{
				if (!check(solver.mCudaContext->memcpyHtoDAsync(volPoolDev.getDevicePtr(), &volPool, sizeof(AvbdGlobalVolumePool), solver.mStream), "upload volume pool desc"))
					return false;
				uploadedVolPool = volPool;
			}
			volPoolUploaded = true;

			CUdeviceptr poolPtr = volPoolDev.getDevicePtr();
			const PxU32 vertBlocks = PxMax(1u, (volPool.totalVerts + 255u) / 256u);
			const PxU32 tetBlocks = PxMax(1u, (volPool.totalTets + 255u) / 256u);
			void* bvArgs[] = { &poolPtr, &softBodies, &solver.mSharedDescd };
			void* btArgs[] = { &poolPtr };
			if (!check(solver.mCudaContext->launchKernel(volBeginVerts, vertBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, bvArgs, NULL, PX_FL), "volume begin verts") ||
				!check(solver.mCudaContext->launchKernel(volBeginTets, tetBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, btArgs, NULL, PX_FL), "volume begin tets") ||
				!check(solver.mCudaContext->launchKernel(volAdmitHat, vertBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, btArgs, NULL, PX_FL), "volume admit hat"))
				return false;

			const PxU32 volContactBlocks = PxClamp((volPool.np.capacity + 127u) / 128u, 1u, solver.scaleSmBlocks(3u, AVBD_GPU_MAX_COOP_BLOCKS));
			void* vcArgs[] = { &poolPtr, &softBodies, &solver.mSharedDescd };
			void* vdArgs[] = { &poolPtr, &solver.mSharedDescd };
			if (!check(solver.mCudaContext->launchKernel(volCompileContacts, volContactBlocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, vcArgs, NULL, PX_FL), "volume compile contacts") ||
				!check(solver.mCudaContext->launchKernel(volDedupContacts, volContactBlocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, vdArgs, NULL, PX_FL), "volume dedup contacts"))
				return false;

			if (volPool.nbRigidAttach > 0u)
			{
				const PxU32 attBlocks = PxClamp((volPool.nbRigidAttach + 127u) / 128u, 1u, solver.scaleSmBlocks(2u, AVBD_GPU_MAX_COOP_BLOCKS));
				if (!check(solver.mCudaContext->launchKernel(volCompileAttach, attBlocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, vcArgs, NULL, PX_FL), "volume compile attach"))
					return false;
			}
		}

		// 4) Compile ALL FEM-FEM bilateral attachments (cloth-cloth, volume-volume, cloth-volume)
		//    and FEM-FEM unilateral contacts (volume-volume, volume self-collision, cloth-volume).
		const PxU32 nbCC = simCore->getNbActiveClothClothAttachments();
		const PxU32 nbVV = simCore->getNbSoftBodySoftBodyAttachments();
		const PxU32 nbCV = simCore->getNbClothSoftBodyAttachments();
		const bool hasFemContactStreams = mHasFemContacts;
		if (nbCC > 0u || nbVV > 0u || nbCV > 0u || hasFemContactStreams)
		{
			CUdeviceptr clothsPtr = mActiveClothIndices.empty() ? 0 : simCore->getFEMClothBuffer().getDevicePtr();
			PxU32 numClothsArg = mNumClothSlots;
			CUdeviceptr cTablesPtr = mActiveClothIndices.empty() ? 0 : activeClothTablesDev.getDevicePtr();
			CUdeviceptr cSlotMapPtr = mActiveClothIndices.empty() ? 0 : clothSlotToActiveDev.getDevicePtr();
			PxU32 nbActClothsArg = mActiveClothIndices.size();
			CUdeviceptr sbPtr = mActiveVolumeIndices.empty() ? 0 : simCore->getSoftBodyBuffer().getDevicePtr();
			CUdeviceptr ccPtr = nbCC ? simCore->getClothClothAttachments().mPtr : 0;
			CUdeviceptr ccAct = nbCC ? simCore->getActiveClothClothAttachments().mPtr : 0;
			PxU32 nbCCArg = nbCC;
			CUdeviceptr vvPtr = nbVV ? simCore->getSoftBodySoftBodyAttachments().mPtr : 0;
			CUdeviceptr vvAct = nbVV ? simCore->getActiveSoftBodySoftAttachments().mPtr : 0;
			PxU32 nbVVArg = nbVV;
			CUdeviceptr cvPtr = nbCV ? simCore->getClothSoftBodyAttachments().mPtr : 0;
			CUdeviceptr cvAct = nbCV ? simCore->getActiveClothSoftBodyAttachments().mPtr : 0;
			PxU32 nbCVArg = nbCV;

			AvbdFemContactNp femNp = {};
			if (hasFemContactStreams)
			{
				auto* sbCore = controller->getSoftBodyCore();
				auto* materials = solver.mGpuContext->getNarrowphaseCore();
				const auto& softMatBuf = materials->mGpuFEMMaterialManager.mGpuMaterialBuffer;
				femNp.vvInfo = sbCore->getVolumeContactOrVTContactInfos().getTypedPtr();
				femNp.vvNormalPen = sbCore->getFemNormalPens().getTypedPtr();
				femNp.vvBary0 = sbCore->getFemBarycentrics0().getTypedPtr();
				femNp.vvBary1 = sbCore->getFemBarycentrics1().getTypedPtr();
				femNp.vvCount = sbCore->getVolumeContactOrVTContactCount().getTypedPtr();
				femNp.vvCapacity = PxU32(sbCore->getVolumeContactOrVTContactInfos().getSize() / sizeof(PxgFemFemContactInfo));
				femNp.volMaterials = reinterpret_cast<const PxsDeformableVolumeMaterialData*>(softMatBuf.getDevicePtr());
				femNp.volMaterialCount = PxU32(softMatBuf.getSize() / sizeof(PxsDeformableVolumeMaterialData));
				if (!mActiveClothIndices.empty())
				{
					const auto& clothMatBuf = materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
					femNp.cvInfo = sbCore->getClothVsSoftBodyContactInfos().getTypedPtr();
					femNp.cvNormalPen = sbCore->getClothVsSoftBodyNormalPens().getTypedPtr();
					femNp.cvBary0 = sbCore->getClothVsSoftBodyBarycentrics0().getTypedPtr();
					femNp.cvBary1 = sbCore->getClothVsSoftBodyBarycentrics1().getTypedPtr();
					femNp.cvCount = sbCore->getClothVsSoftBodyContactCount().getTypedPtr();
					femNp.cvCapacity = PxU32(sbCore->getClothVsSoftBodyContactInfos().getSize() / sizeof(PxgFemFemContactInfo));
					femNp.clothMaterials = reinterpret_cast<const PxsDeformableSurfaceMaterialData*>(clothMatBuf.getDevicePtr());
					femNp.clothMaterialCount = PxU32(clothMatBuf.getSize() / sizeof(PxsDeformableSurfaceMaterialData));
				}
			}

			if (!femNpHost)
			{
				femNpDev.allocate(sizeof(AvbdFemContactNp), PX_FL);
				femNpHost = PX_PINNED_MEMORY_ALLOC(AvbdFemContactNp, *solver.mCudaContextManager, 1);
			}
			CUdeviceptr femNpPtr = femNpDev.getDevicePtr();
			if (femNpHost && femNpPtr)
			{
				*femNpHost = femNp;
				if (!check(solver.mCudaContext->memcpyHtoDAsync(femNpPtr, femNpHost, sizeof(AvbdFemContactNp), solver.mStream), "upload fem contact np desc"))
					return false;
			}
			CUdeviceptr poolPtr = (volPool.nbActiveActors > 0u) ? volPoolDev.getDevicePtr() : 0;

			void* ffArgs[] = {
				&solver.mSharedDescd,
				&clothsPtr, &numClothsArg, &cTablesPtr, &cSlotMapPtr, &nbActClothsArg,
				&sbPtr, &poolPtr,
				&ccPtr, &ccAct, &nbCCArg,
				&vvPtr, &vvAct, &nbVVArg,
				&cvPtr, &cvAct, &nbCVArg,
				&femNpPtr
			};
			const PxU32 ffWork = PxMax(PxMax(nbCC, PxMax(nbVV, nbCV)), hasFemContactStreams ? 2048u : 0u);
			const PxU32 ffBlocks = PxClamp((ffWork + 127u) / 128u, 1u, solver.scaleSmBlocks(3u, AVBD_GPU_MAX_COOP_BLOCKS));
			if (!check(solver.mCudaContext->launchKernel(femFemCompile, ffBlocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, ffArgs, NULL, PX_FL), "compile FEM-FEM attach"))
				return false;
		}

		// 5) Build per-rigid-body soft-coupling CSR (1 non-cooperative block).
		{
			void* csrArgs[] = { &solver.mSharedDescd };
			if (!check(solver.mCudaContext->launchKernel(softCoupleCsr, 1u, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, csrArgs, NULL, PX_FL), "build soft coupling CSR"))
				return false;
		}

		// 5b) Compile particle <-> cloth & particle <-> softbody contacts BEFORE surfacePrepareBatch
		//     so any cloth touching fluid increments femAttachCount and joins the unified 4-iter loop.
		if (hasActiveParticles && totalFemVerts > 0u)
		{
			const PxU32 nbTotalPS = particleCore->getNbTotalParticleSystems();
			if (!mActiveClothIndices.empty())
			{
				activeClothVertOffsetsDev.allocate(size_t(mHostActiveClothVertOffsets.size()) * sizeof(PxU32), PX_FL);
				activeClothSlotsDev.allocate(size_t(mHostActiveClothSlots.size()) * sizeof(PxU32), PX_FL);
				if (!check(solver.mCudaContext->memcpyHtoDAsync(activeClothVertOffsetsDev.getDevicePtr(),
						mHostActiveClothVertOffsets.begin(), size_t(mHostActiveClothVertOffsets.size()) * sizeof(PxU32), solver.mStream), "upload cloth vert offsets") ||
					!check(solver.mCudaContext->memcpyHtoDAsync(activeClothSlotsDev.getDevicePtr(),
						mHostActiveClothSlots.begin(), size_t(mHostActiveClothSlots.size()) * sizeof(PxU32), solver.mStream), "upload cloth slots"))
					return false;
			}

			auto* clothCore = !mActiveClothIndices.empty() ? controller->getFEMClothCore() : NULL;
			auto* sbCore = (volPool.nbActiveActors > 0u) ? controller->getSoftBodyCore() : NULL;
			const PxU32 clothCap = clothCore ? PxU32(clothCore->getParticleContactInfos().getSize() / sizeof(PxgFemOtherContactInfo)) : 0u;
			const PxU32 volCap = sbCore ? PxU32(sbCore->getParticleContactInfos().getSize() / sizeof(PxgFemOtherContactInfo)) : 0u;
			const PxU32 needRows = PxMax(256u, clothCap + volCap);
			if (needRows > mParticleFemRowCap)
			{
				const PxU32 newCap = PxMax(needRows, mParticleFemRowCap * 2u);
				particleFemRowsDev.allocate(size_t(newCap) * sizeof(AvbdGpuParticleFemContactRow), PX_FL);
				mParticleFemRowCap = newCap;
			}
			if (!particleFemCountDev.getDevicePtr())
				particleFemCountDev.allocate(sizeof(PxU32), PX_FL);
			if (!particleFemDescDev.getDevicePtr())
				particleFemDescDev.allocate(sizeof(AvbdGpuParticleFemDesc), PX_FL);

			auto* materials = solver.mGpuContext->getNarrowphaseCore();
			const auto& clothMatBuf = materials->mGpuFEMClothMaterialManager.mGpuMaterialBuffer;
			const auto& softMatBuf = materials->mGpuFEMMaterialManager.mGpuMaterialBuffer;

			AvbdGpuParticleFemDesc pfDesc = {};
			pfDesc.particleSystems = reinterpret_cast<PxgParticleSystem*>(particleCore->getParticleSystemBuffer().getDevicePtr());
			pfDesc.nbTotalParticleSystems = nbTotalPS;

			pfDesc.cloths = !mActiveClothIndices.empty() ? reinterpret_cast<PxgFEMCloth*>(simCore->getFEMClothBuffer().getDevicePtr()) : NULL;
			pfDesc.clothTables = !mActiveClothIndices.empty() ? reinterpret_cast<const SurfaceTable*>(activeClothTablesDev.getDevicePtr()) : NULL;
			pfDesc.clothSlotToActive = !mActiveClothIndices.empty() ? reinterpret_cast<const PxU32*>(clothSlotToActiveDev.getDevicePtr()) : NULL;
			pfDesc.activeClothVertOffsets = !mActiveClothIndices.empty() ? reinterpret_cast<const PxU32*>(activeClothVertOffsetsDev.getDevicePtr()) : NULL;
			pfDesc.activeClothSlots = !mActiveClothIndices.empty() ? reinterpret_cast<const PxU32*>(activeClothSlotsDev.getDevicePtr()) : NULL;
			pfDesc.nbActiveCloths = mActiveClothIndices.size();
			pfDesc.numClothSlots = mNumClothSlots;
			pfDesc.totalClothVerts = mTotalActiveClothVerts;

			pfDesc.softBodies = (volPool.nbActiveActors > 0u) ? softBodies : NULL;
			pfDesc.volPool = (volPool.nbActiveActors > 0u) ? reinterpret_cast<const AvbdGlobalVolumePool*>(volPoolDev.getDevicePtr()) : NULL;
			pfDesc.totalFemVerts = totalFemVerts;

			if (clothCore && clothCap > 0u)
			{
				pfDesc.clothContactInfos = clothCore->getParticleContactInfos().getTypedPtr();
				pfDesc.clothNormalPens = clothCore->getParticleNormalPens().getTypedPtr();
				pfDesc.clothBarycentrics = clothCore->getParticleBarycentrics().getTypedPtr();
				pfDesc.clothContactCount = clothCore->getParticleContactCount().getTypedPtr();
				pfDesc.clothContactCapacity = clothCap;
			}
			if (sbCore && volCap > 0u)
			{
				pfDesc.volContactInfos = sbCore->getParticleContactInfos().getTypedPtr();
				pfDesc.volNormalPens = sbCore->getParticleNormalPens().getTypedPtr();
				pfDesc.volBarycentrics = sbCore->getParticleBarycentrics().getTypedPtr();
				pfDesc.volContactCount = sbCore->getParticleContactCount().getTypedPtr();
				pfDesc.volContactCapacity = volCap;
			}
			pfDesc.clothMaterials = reinterpret_cast<const PxsDeformableSurfaceMaterialData*>(clothMatBuf.getDevicePtr());
			pfDesc.clothMaterialCount = PxU32(clothMatBuf.getSize() / sizeof(PxsDeformableSurfaceMaterialData));
			pfDesc.volMaterials = reinterpret_cast<const PxsDeformableVolumeMaterialData*>(softMatBuf.getDevicePtr());
			pfDesc.volMaterialCount = PxU32(softMatBuf.getSize() / sizeof(PxsDeformableVolumeMaterialData));

			pfDesc.rows = reinterpret_cast<AvbdGpuParticleFemContactRow*>(particleFemRowsDev.getDevicePtr());
			pfDesc.rowCount = reinterpret_cast<PxU32*>(particleFemCountDev.getDevicePtr());
			pfDesc.rowCapacity = mParticleFemRowCap;
			pfDesc.vertLoads = reinterpret_cast<AvbdGpuParticleFemVertLoad*>(particleFemLoadsDev.getDevicePtr());

			if (!check(solver.mCudaContext->memcpyHtoDAsync(particleFemDescDev.getDevicePtr(), &pfDesc,
					sizeof(AvbdGpuParticleFemDesc), solver.mStream), "upload particle-FEM desc") ||
				!check(solver.mCudaContext->memsetD32Async(particleFemCountDev.getDevicePtr(), 0u, 1u, solver.mStream), "zero particle-FEM count"))
				return false;

			CUdeviceptr descPtr = particleFemDescDev.getDevicePtr();
			mParticleFemRowBlocks = PxClamp((needRows + 255u) / 256u, 1u, solver.scaleSmBlocks(4u, AVBD_GPU_MAX_COOP_BLOCKS));
			mParticleFemVertBlocks = PxClamp((totalFemVerts + 255u) / 256u, 1u, solver.scaleSmBlocks(4u, AVBD_GPU_MAX_COOP_BLOCKS));
			PxReal outerItersArg = particleOuterItersF;
			void* prepArgs[] = { &descPtr, &solver.mSharedDescd, &outerItersArg };
			void* resetArgs[] = { &descPtr };
			if (!check(solver.mCudaContext->launchKernel(particleFemPrepare, mParticleFemRowBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, prepArgs, NULL, PX_FL), "particle-FEM prepare") ||
				!check(solver.mCudaContext->launchKernel(particleFemResetLoads, mParticleFemVertBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, resetArgs, NULL, PX_FL), "particle-FEM reset loads init"))
				return false;
			mParticleFemActive = true;
		}

		// 6) Prepare surfaces (uncoupled compact sheets finish in 4 substeps; coupled/large sheets build OGC + seed).
		if (!mCompactClothLocalIndices.empty())
		{
			const bool hostCoupledCompact = !solver.mCudaContext->isCudaBackend() &&
				(mHasDynamicRigids || mHasRigidClothAttach || hasActiveFemAttachments() || mParticleFemActive);
			if (hostCoupledCompact && surfacePrepareCoop)
			{
				for (PxU32 ci = 0u; ci < mCompactClothLocalIndices.size(); ++ci)
				{
					const PxU32 localIdx = mCompactClothLocalIndices[ci];
					CUdeviceptr tablePtr = activeClothTablesDev.getDevicePtr() + size_t(localIdx) * sizeof(SurfaceTable);
					void* prepArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer };
					if (!check(solver.mCudaContext->launchKernel(surfacePrepareCoop, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, prepArgs, NULL, PX_FL), "surface prepare coupled compact"))
						return false;
				}
			}
			else
			{
				CUdeviceptr tablesPtr = activeClothTablesDev.getDevicePtr();
				CUdeviceptr compactPtr = compactClothIndicesDev.getDevicePtr();
				PxU32 nbCompact = mCompactClothLocalIndices.size();
				void* prepArgs[] = { &solver.mSharedDescd, &tablesPtr, &compactPtr, &nbCompact, &clothBuffer };
				if (!check(solver.mCudaContext->launchKernel(surfacePrepareBatch, nbCompact, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, prepArgs, NULL, PX_FL), "surface prepare batch"))
					return false;
			}
		}
		for (PxU32 li = 0u; li < mLargeClothLocalIndices.size(); ++li)
		{
			const PxU32 localIdx = mLargeClothLocalIndices[li];
			ClothAsset& asset = *mCloths[mActiveClothIndices[localIdx]];
			CUdeviceptr tablePtr = activeClothTablesDev.getDevicePtr() + size_t(localIdx) * sizeof(SurfaceTable);
			if (!solver.mCudaContext->isCudaBackend() && surfacePrepBvh && surfacePrepOgc && surfacePrepSeed && surfaceRestrict)
			{
				const SurfaceTable& t = asset.table;
				auto runBvh = [&](PxU32 phase, PxU32 param, PxU32 workItems, PxU32 maxBlocks) -> bool
				{
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 255u) / 256u, 1u, maxBlocks);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase, &param };
					return check(solver.mCudaContext->launchKernel(surfacePrepBvh, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface prep bvh");
				};
				auto runRestrict = [&](PxU32 mode, PxU32 lvlIdx) -> bool
				{
					const PxU32 clusters = PxMax(1u, t.levels[lvlIdx].count);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &mode, &lvlIdx };
					return check(solver.mCudaContext->launchKernel(surfaceRestrict, clusters, 1u, 1u, 32u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface prep restrict");
				};
				auto runOgc = [&](PxU32 phase, PxU32 workItems, PxU32 maxBlocks) -> bool
				{
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 255u) / 256u, 1u, maxBlocks);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase };
					return check(solver.mCudaContext->launchKernel(surfacePrepOgc, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface prep ogc");
				};
				auto runSeed = [&](PxU32 phase, PxU32 workItems, PxU32 maxBlocks) -> bool
				{
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 63u) / 64u, 1u, maxBlocks);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase };
					return check(solver.mCudaContext->launchKernel(surfacePrepSeed, blocks, 1u, 1u, 64u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface prep seed");
				};
				auto runRecPrep = [&](PxU32 phase, PxU32 param, PxU32 workItems) -> bool
				{
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 255u) / 256u, 1u, 1024u);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase, &param };
					return check(solver.mCudaContext->launchKernel(surfaceIterRecenter, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface prep seed non-atomic");
				};
				const PxU32 topLvl = (t.numLevels > 0u) ? (t.numLevels - 1u) : 0u;
				if (!runBvh(0u, 0u, 1u, 1u) ||
					!runRestrict(1u, topLvl) ||
					!runBvh(1u, 0u, t.count, 512u) ||
					!runBvh(2u, 0u, t.count, 512u) ||
					!runRestrict(2u, 0u) ||
					!runBvh(4u, 0u, t.count, 512u))
					return false;
				if (t.disableSelfCollision == 0u)
				{
					if (!runOgc(0u, t.faces, 1024u) ||
						!runBvh(5u, 0u, t.leaves, 512u))
						return false;
					for (PxU32 base = t.leaves >> 1u; base > 0u; base >>= 1u)
					{
						if (base <= 128u)
						{
							if (!runBvh(6u, base, 256u, 1u))
								return false;
							break;
						}
						if (!runBvh(6u, base, base, 512u))
							return false;
					}
					if (!runOgc(1u, t.faces, 1024u) ||
						!runOgc(2u, t.faces * 4u, 2048u) ||
						!runSeed(0u, t.count, 2048u))
						return false;
				}
				if (!runRecPrep(5u, 0u, t.count))
					return false;
			}
			else
			{
				void* prepArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer };
				const CUresult res = (asset.grid == 1u || !solver.mCudaContext->isCudaBackend())
					? CUresult(solver.mCudaContext->launchKernel(surfacePrepareCoop, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, prepArgs, NULL, PX_FL))
					: cuLaunchCooperativeKernel(surfacePrepareCoop, asset.grid, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, prepArgs);
				if (!check(res, "surface prepare coop"))
					return false;
			}
		}

		return !failed;
	}

	bool stepIteration(PxU32 iterIdx, PxU32 totalIters, bool syncCouplingFem, const PxU32* bodyJointOffsets = NULL)
	{
		if (failed)
			return false;

		// 1) Surface primal + static/OGC dual (skips standalone-finished sheets).
		if (!mCompactClothLocalIndices.empty())
		{
			CUdeviceptr tablesPtr = activeClothTablesDev.getDevicePtr();
			CUdeviceptr compactPtr = compactClothIndicesDev.getDevicePtr();
			PxU32 nbCompact = mCompactClothLocalIndices.size();
			PxU32 itArg = iterIdx;
			PxU32 totArg = totalIters;
			void* iterArgs[] = { &solver.mSharedDescd, &tablesPtr, &compactPtr, &nbCompact, &clothBuffer, &itArg, &totArg };
			if (!check(solver.mCudaContext->launchKernel(surfaceIterBatch, nbCompact, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, iterArgs, NULL, PX_FL), "surface iter batch"))
				return false;
		}
		for (PxU32 li = 0u; li < mLargeClothLocalIndices.size(); ++li)
		{
			const PxU32 localIdx = mLargeClothLocalIndices[li];
			ClothAsset& asset = *mCloths[mActiveClothIndices[localIdx]];
			CUdeviceptr tablePtr = activeClothTablesDev.getDevicePtr() + size_t(localIdx) * sizeof(SurfaceTable);
			if (!solver.mCudaContext->isCudaBackend() && surfaceIterRecenter && surfaceIterNode &&
				surfaceIterResidual && surfaceIterBasis && surfaceRestrict && surfaceIterDual)
			{
				const SurfaceTable& t = asset.table;
				const PxU32 featWork = PxMax(t.count, t.faces * 4u);
				const bool useLean = (t.elasticDamp == 0.0f) && (t.bendDamp == 0.0f) &&
					(t.attachCount == 0u) && !mHasDynamicRigids && !mHasRigidClothAttach &&
					!hasActiveFemAttachments() && !mParticleFemActive && surfaceIterNodeLean && surfaceIterResidualLean;
				auto runRec = [&](PxU32 phase, PxU32 param, PxU32 workItems) -> bool
				{
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 255u) / 256u, 1u, 1024u);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase, &param };
					return check(solver.mCudaContext->launchKernel(surfaceIterRecenter, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface iter recenter");
				};
				auto runResidual = [&]() -> bool
				{
					const PxU32 threads = useLean ? 64u : 256u;
					const PxU32 blocks = PxClamp((PxMax(1u, t.count) + threads - 1u) / threads, 1u, 2048u);
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer };
					return check(solver.mCudaContext->launchKernel(useLean ? surfaceIterResidualLean : surfaceIterResidual, blocks, 1u, 1u, threads, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface iter residual");
				};
				auto runNode = [&](PxU32 colorIdx, PxU32 workItems) -> bool
				{
					if (useLean)
					{
						// On Apple Silicon Metal, 1 SIMD-group (32 lanes) doubles workgroup count across
						// GPU cores for mid-sized cloths (e.g. 32x32 = 272 verts/color -> 9 WGs vs 5 WGs).
						const PxU32 leanThreads = solver.mCudaContext->usesMetalBackend() ? 32u : 64u;
						const PxU32 blocks = PxClamp((PxMax(1u, workItems) + leanThreads - 1u) / leanThreads, 1u, 2048u);
						void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &colorIdx };
						return check(solver.mCudaContext->launchKernel(surfaceIterNodeLean, blocks, 1u, 1u, leanThreads, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface iter node lean");
					}
					const PxU32 blocks = PxClamp((PxMax(1u, workItems) + 127u) / 128u, 1u, 1024u);
					PxU32 phase1 = 1u;
					void* args[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &phase1, &colorIdx };
					return check(solver.mCudaContext->launchKernel(surfaceIterNode, blocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, args, NULL, PX_FL), "surface iter node");
				};
				auto runBasis = [&](PxU32 lvlIdx) -> bool
				{
					PxU32 mode0 = 0u, p1 = 1u;
					const PxU32 clusters = PxMax(1u, t.levels[lvlIdx].count);
					const PxU32 bV = PxClamp((PxMax(1u, t.count) + 63u) / 64u, 1u, 2048u);
					void* rArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &mode0, &lvlIdx };
					void* pArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &p1, &lvlIdx };
					return runResidual() &&
						check(solver.mCudaContext->launchKernel(surfaceRestrict, clusters, 1u, 1u, 32u, 1u, 1u, 0u, solver.mStream, rArgs, NULL, PX_FL), "surface iter restrict") &&
						check(solver.mCudaContext->launchKernel(surfaceIterBasis, bV, 1u, 1u, 64u, 1u, 1u, 0u, solver.mStream, pArgs, NULL, PX_FL), "surface iter prolong") &&
						runRec(3u, 0u, t.count);
				};
				if (iterIdx == 0u && t.disableSelfCollision == 0u)
				{
					if (!runRec(0u, 0u, featWork) || !runRec(1u, 0u, t.count) ||
						!runRec(0u, 0u, featWork) || !runRec(1u, 0u, t.count) ||
						!runRec(0u, 0u, featWork))
						return false;
				}
				const bool finalIter = (iterIdx + 1u >= totalIters);
				// Pre-smoothed fine-to-coarse V-cycle: colored 3x3 GS runs before coarse
				// basis on non-final iterations (spans 2 -> 4 -> 8 -> ...) so raw OGC-clipped
				// seed residuals do not alias into coarse hem kicks; final iteration runs
				// span-2 basis before colored GS polish prior to BDF velocity writeback.
				PxU32 numLevels = PxMax(1u, t.numLevels);
				while (numLevels > 1u && t.levels[numLevels - 1u].count < 16u)
					--numLevels;
				if (finalIter)
				{
					if (!runBasis(0u))
						return false;
					if (t.disableSelfCollision == 0u && !runRec(0u, 0u, featWork))
						return false;
				}
				const bool revColors = ((iterIdx & 1u) != 0u);
				for (PxU32 ci = 0u; ci < t.colors; ++ci)
				{
					const PxU32 c = revColors ? (t.colors - 1u - ci) : ci;
					const PxU32 cWork = (c < asset.hostColorCounts.size()) ? asset.hostColorCounts[c] : t.count;
					if (cWork > 0u)
					{
						if (!runNode(c, cWork) || !runRec(4u, c, cWork))
							return false;
					}
				}
				if (!finalIter)
				{
					if (!runBasis(iterIdx % numLevels))
						return false;
				}
				{
					// Non-final iters fuse OGC dual + post-GS recenter (flags=3);
					// final iter or self-collision-disabled cloths update only rigid/attach duals (flags=0).
					PxU32 dualFlags = (finalIter || t.disableSelfCollision != 0u) ? 0u : 3u;
					const PxU32 dualWork = (dualFlags == 0u) ? PxMax(t.count, t.attachCount) : featWork;
					const PxU32 dualBlocks = PxClamp((PxMax(1u, dualWork) + 255u) / 256u, 1u, 1024u);
					void* dArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &dualFlags };
					if (!check(solver.mCudaContext->launchKernel(surfaceIterDual, dualBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, dArgs, NULL, PX_FL), "surface iter dual"))
						return false;
				}
			}
			else
			{
				PxU32 itArg = iterIdx;
				PxU32 totArg = totalIters;
				void* iterArgs[] = { &solver.mSharedDescd, &tablePtr, &clothBuffer, &itArg, &totArg };
				const CUresult res = (asset.grid == 1u || !solver.mCudaContext->isCudaBackend())
					? CUresult(solver.mCudaContext->launchKernel(surfaceIterCoop, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, iterArgs, NULL, PX_FL))
					: cuLaunchCooperativeKernel(surfaceIterCoop, asset.grid, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, iterArgs);
				if (!check(res, "surface iter coop"))
					return false;
			}
		}

		// 2) Volume 6-DOF/12-DOF macro-balance + global vertex-colored 3x3 AVBD primal sweeps.
		if (volPool.nbActiveActors > 0u && volPool.nbColors > 0u)
		{
			CUdeviceptr poolPtr = volPoolDev.getDevicePtr();
			const PxU32* jOffArg = bodyJointOffsets;
			void* macroArgs[] = { &poolPtr, &solver.mSharedDescd, &jOffArg };
			if (!check(solver.mCudaContext->launchKernel(volMacroBalance, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, macroArgs, NULL, PX_FL), "volume macro balance pre"))
				return false;

			PxU32 volSweeps = (totalIters <= 4u) ? 4u : ((volPool.totalVerts <= 64u || totalIters < 8u) ? 2u : 1u);
			const PxU32 volFusedVertCap = PxMax(2048u, solver.mSmCount * 64u);
			if (volPool.totalVerts <= volFusedVertCap)
			{
				PxU32 parityArg = iterIdx & 1u;
				void* vArgs[] = { &poolPtr, &solver.mSharedDescd, &volSweeps, &parityArg };
				if (!check(solver.mCudaContext->launchKernel(volPrimalFused, 1u, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, vArgs, NULL, PX_FL), "volume primal fused"))
					return false;
			}
			else
			{
				for (PxU32 sw = 0u; sw < volSweeps; ++sw)
				{
					const bool rev = (((sw + iterIdx) & 1u) != 0u);
					for (PxU32 ci = 0u; ci < volPool.nbColors; ++ci)
					{
						const PxU32 c = rev ? (volPool.nbColors - 1u - ci) : ci;
						const PxU32 cCount = hostVolColorCounts[c];
						if (cCount == 0u)
							continue;
						PxU32 colArg = c;
						const PxU32 blocks = PxMax(1u, (cCount + 127u) / 128u);
						void* vArgs[] = { &poolPtr, &solver.mSharedDescd, &colArg };
						if (!check(solver.mCudaContext->launchKernel(volPrimalColor, blocks, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, vArgs, NULL, PX_FL), "volume primal color"))
							return false;
					}
				}
			}

			if (!check(solver.mCudaContext->launchKernel(volMacroBalance, 1u, 1u, 1u, 128u, 1u, 1u, 0u, solver.mStream, macroArgs, NULL, PX_FL), "volume macro balance post"))
				return false;
		}

		// 3) Sync live FEM positions onto AvbdGpuCouplingRow & AvbdGpuFemAttachRow before rigid/joint/RC primal.
		if (syncCouplingFem)
		{
			const PxgFEMCloth* cPtr = mActiveClothIndices.empty() ? NULL : clothBuffer;
			PxU32 nCloths = mNumClothSlots;
			const PxVec3* vPosPtr = (volPool.nbActiveActors > 0u) ? volPool.posCurr : NULL;
			PxU32 vVerts = volPool.totalVerts;
			const PxU32 blocks = PxClamp((PxMax(mTotalCouplingEst, mFemAttachCap) + 255u) / 256u, 1u, solver.scaleSmBlocks(3u, AVBD_GPU_MAX_COOP_BLOCKS));
			void* sArgs[] = { &solver.mSharedDescd, &cPtr, &nCloths, &vPosPtr, &vVerts };
			if (!check(solver.mCudaContext->launchKernel(softCoupleSyncFem, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, sArgs, NULL, PX_FL), "sync coupling fem"))
				return false;
		}
		return !failed;
	}

	bool accumParticleFemLoads(PxReal timeAlpha)
	{
		if (failed || !mParticleFemActive)
			return !failed;
		CUdeviceptr descPtr = particleFemDescDev.getDevicePtr();
		PxReal alphaArg = timeAlpha;
		void* resetArgs[] = { &descPtr };
		void* accumArgs[] = { &descPtr, &alphaArg };
		return check(solver.mCudaContext->launchKernel(particleFemResetLoads, mParticleFemVertBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, resetArgs, NULL, PX_FL), "particle-FEM reset loads") &&
			check(solver.mCudaContext->launchKernel(particleFemAccumLoads, mParticleFemRowBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, accumArgs, NULL, PX_FL), "particle-FEM accum loads");
	}

	bool projectParticleFem(PxReal timeAlpha, PxReal invOuterIters)
	{
		if (failed || !mParticleFemActive)
			return !failed;
		CUdeviceptr descPtr = particleFemDescDev.getDevicePtr();
		PxReal alphaArg = timeAlpha;
		PxReal invNArg = invOuterIters;
		void* pfArgs[] = { &descPtr, &solver.mSharedDescd, &alphaArg, &invNArg };
		return check(solver.mCudaContext->launchKernel(particleFemProject, mParticleFemRowBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, pfArgs, NULL, PX_FL), "particle-FEM project");
	}

	bool updateCouplingDuals(PxReal contactGrow, PxReal attachGrow)
	{
		if (failed)
			return false;
		const PxgFEMCloth* cPtr = mActiveClothIndices.empty() ? NULL : clothBuffer;
		PxU32 nCloths = mNumClothSlots;
		const PxVec3* vPosPtr = (volPool.nbActiveActors > 0u) ? volPool.posCurr : NULL;
		PxU32 vVerts = volPool.totalVerts;
		PxReal cGrow = contactGrow;
		PxReal aGrow = attachGrow;
		const PxU32 blocks = PxClamp((PxMax(mTotalCouplingEst, mFemAttachCap) + 255u) / 256u, 1u, solver.scaleSmBlocks(3u, AVBD_GPU_MAX_COOP_BLOCKS));
		void* dArgs[] = { &solver.mSharedDescd, &cPtr, &nCloths, &vPosPtr, &vVerts, &cGrow, &aGrow };
		return check(solver.mCudaContext->launchKernel(softCoupleDual, blocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, dArgs, NULL, PX_FL), "update coupling dual");
	}

	bool publishStep()
	{
		if (failed)
			return false;
		auto* controller = solver.mGpuContext->getSimulationController();

		if (!mActiveClothIndices.empty())
		{
			CUdeviceptr tablesPtr = activeClothTablesDev.getDevicePtr();
			PxU32 nbAct = mActiveClothIndices.size();
			const PxU32 pubBlocksX = PxMax(1u, (mMaxActiveClothVerts + 255u) / 256u);
			void* pubArgs[] = { &solver.mSharedDescd, &tablesPtr, &nbAct, &clothBuffer };
			if (!check(solver.mCudaContext->launchKernel(surfacePublishAll, pubBlocksX, nbAct, 1u, 256u, 1u, 1u, 0u, solver.mStream, pubArgs, NULL, PX_FL), "surface publish all"))
				return false;
			for (PxU32 i = 0u; i < nbAct; ++i)
				++mCloths[mActiveClothIndices[i]]->epochs;
			synchronizeStreams(solver.mCudaContext, solver.mStream, controller->getFEMClothCore()->getStream());
			controller->getFEMClothCore()->signalPostSolve();
		}

		if (volPool.nbActiveActors > 0u)
		{
			CUdeviceptr poolPtr = volPoolDev.getDevicePtr();
			const PxU32 tetBlocks = PxMax(1u, (volPool.totalTets + 255u) / 256u);
			const PxU32 vertBlocks = PxMax(1u, (volPool.totalVerts + 255u) / 256u);
			void* certArgs[] = { &poolPtr };
			void* pubArgs[] = { &poolPtr, &softBodies, &solver.mSharedDescd };
			void* syncArgs[] = { &poolPtr, &softBodies };
			if (!check(solver.mCudaContext->launchKernel(volCertifyTets, tetBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, certArgs, NULL, PX_FL), "volume certify tets") ||
				!check(solver.mCudaContext->launchKernel(volPublishVerts, vertBlocks, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, pubArgs, NULL, PX_FL), "volume publish verts") ||
				!check(solver.mCudaContext->launchKernel(volSyncColl, volPool.nbActiveActors, 1u, 1u, 256u, 1u, 1u, 0u, solver.mStream, syncArgs, NULL, PX_FL), "volume sync coll"))
				return false;
			for (PxU32 i = 0u; i < mActiveVolumeIndices.size(); ++i)
				++mVolumes[mActiveVolumeIndices[i]]->epochs;
			synchronizeStreams(solver.mCudaContext, solver.mStream, controller->getSoftBodyCore()->getStream());
			controller->getSoftBodyCore()->signalPostSolve();
		}
		return !failed;
	}

	void release()
	{
		if (released)
			return;
		released = true;

		if (solver.mStream && (!mCloths.empty() || !mVolumes.empty()))
		{
			const CUresult sync = solver.mCudaContext->streamSynchronize(solver.mStream);
			for (PxU32 i = 0u; i < mCloths.size(); ++i)
			{
				ClothAsset* a = mCloths[i];
				if (a->totals.getDevicePtr())
				{
					PxU32 stats[8] = {};
					const CUresult read = CUresult(solver.mCudaContext->memcpyDtoH(stats, a->totals.getDevicePtr(), sizeof(stats)));
					if (solver.mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_SURFACE_STATS))
					{
						std::printf("[NATIVE_SURFACE_ROWS] slot=%u epochs=%u vertex=%u face=%u inactive=%u invalid=%u status=%d read=%d\n",
							a->slot, a->epochs, stats[0], stats[1], stats[2], stats[3], int(sync), int(read));
						std::printf("[NATIVE_OGC] slot=%u maxFeatures=%u activeFrames=%u contact=%u topology=%u\n",
							a->slot, stats[4], stats[5], stats[6], stats[7]);
					}
					if (stats[3] || mClothRejectedCount || sync || read)
						PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "CUDA surface diagnostics failed.");
				}
			}
			for (PxU32 i = 0u; i < mVolumes.size(); ++i)
			{
				VolumeAsset* a = mVolumes[i];
				if (a->vertCount && solver.mAvbdConfig.flags.isSet(PxAvbdConfigFlag::eLOG_VOLUME_STATS))
					std::printf("[NATIVE_VOLUME] slot=%u launches=%u vertices=%u tets=%u vertexColors=%u\n",
						a->slot, a->epochs, a->vertCount, a->tetCount, a->cook.nbColors);
			}
		}

		releaseVolumePoolAllocations();
		if (femNpHost)
		{
			PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager, femNpHost);
			femNpHost = NULL;
		}
		if (mappedFailure)
		{
			PX_PINNED_MEMORY_FREE(*solver.mCudaContextManager, mappedFailure);
			mappedFailure = NULL;
			deviceClothFailure = NULL;
			deviceVolumeFailure = NULL;
		}
		for (PxU32 i = 0u; i < mCloths.size(); ++i)
		{
			mCloths[i]->releaseAllocations(deviceAlloc);
			PX_DELETE(mCloths[i]);
		}
		mCloths.clear();
		for (PxU32 i = 0u; i < mVolumes.size(); ++i)
			PX_DELETE(mVolumes[i]);
		mVolumes.clear();
		mActiveClothIndices.clear();
		mActiveVolumeIndices.clear();
		mCompactClothLocalIndices.clear();
		mLargeClothLocalIndices.clear();
		mUploadedClothSlotToActive.clear();
		mUploadedCompactClothIds.clear();
		mClothMapsUploaded = false;
		mHasFemContacts = false;
		mClothRejectedCount = 0u;
		prepared = false;
	}
};
}

#endif // PXG_AVBD_SURFACE_PROGRAM_H
