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

#include "PxgAvbdCudaSolverCore.h"
#include "PxgCommonDefines.h"
#include "PxgSolverConstraintDesc.h"
#include "PxgSolverBody.h"
#include "PxgConstraint.h"
#include "PxgFrictionPatch.h"
#include "foundation/PxVec3.h"
#include "PxgContext.h"
#include "common/PxProfileZone.h"
#include "CudaKernelWrangler.h"
#include "cudamanager/PxCudaContextManager.h"
#include "PxGpuCooperativeLaunch.h"
#include "PxgSolverKernelIndices.h"
#include "PxgSolverCoreDesc.h"
#include "PxgRadixSortDesc.h"
#include "PxgPartitionNode.h"
#include "PxSceneDesc.h"
#include "PxgSolverConstraintBlock1D.h"
#include "PxgConstraintBlock.h"
#include "PxgCudaUtils.h"
#include "PxgSimulationController.h"
#include "PxgArticulationCore.h"
#include "PxgSimulationCore.h"
#include "PxgKernelWrangler.h"
#include "PxgKernelIndices.h"
#include "PxgConstraintWriteBack.h"
#include "PxgSolverConstraint1D.h"
#include "PxgIslandContext.h"
#include "DyConstraintPrep.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgNarrowphaseCore.h"
#include "PxgBucket.h"
#include "PxgContactManager.h"
#include "PxgConvexConvexShape.h"
#include "PxsTransformCache.h"
#include "PxgAvbdSurfaceProgram.h"

#define AVBD_GPU_DEBUG 0

using namespace physx;

PxgAvbdCudaSolverCore::PxgAvbdCudaSolverCore(PxgCudaKernelWranglerManager* gpuKernelWrangler, PxCudaContextManager* cudaContextManager,
	PxgGpuContext* dynamicContext, PxgAllocatorDesc& allocDesc, const PxGpuDynamicsMemoryConfig& init) :
	PxgSolverCore(gpuKernelWrangler, cudaContextManager, dynamicContext, allocDesc),
	mSurface(PX_NEW(SurfaceProgram)(*this, allocDesc)),
	mMaxRigidContactCount(init.maxRigidContactCount),
	mMaxForceBufferElems(init.maxRigidContactCount * 2u),
	mMaxAvbdRows(0),
	mMaxPatchMeta(0),
	mEdgeWarmCapacity(0),
	mNbTruePartitions(0),
	mTotalManagers(0),
	mTotalContactBatches(0),
	mGraphResidentBlocks(PX_MAX_U32),
	mPrimalResidentBlocks(PX_MAX_U32),
	mVelResidentBlocks(PX_MAX_U32),
	mVelMaxDynamicSharedBytes(0u),
	mUnsupportedFeaturesErrorReported(false),
	mForceThresholdStream(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mTmpForceThresholdStream(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mConstraint1DBatchIndices(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mContactBatchIndices(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiContactBatchIndices(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiConstraint1dBatchIndices(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAccumulatedForceObjectPairs(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mExceededForceElements(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mForceChangeThresholdElements(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mThresholdStreamAccumulatedForce(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mBlocksThresholdStreamAccumulatedForce(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mThresholdStreamWriteIndex(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mBlocksThresholdStreamWriteIndex(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mThresholdStreamWriteable(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mIslandIds(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mIslandStaticTouchCount(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdLivePoses(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodiesPrimal(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodiesCold(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdRowsPrimal(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdRowsCold(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdDuals(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelNormalCoreRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelNormalAngRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelTangentRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelStateRW(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPackedNormalCoreRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPackedNormalAngRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPackedTangentRO(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPackedStateRW(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelocities(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdPatchMeta(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodyRowCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodyOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodyWriteCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodyRowIndices(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBodyColors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBlockSums(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdBlockContactCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdContactBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdColorCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdColorRoundCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdColorOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdColorCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdColorBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdOverflowBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelBodyHasStatic(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelStaticBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelStaticBodySpans(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelBodyEpoch(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartPatchCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartRowCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartPatchOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartSingleRowBases(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartBases(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartPatchCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPartRowCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdVelPackedPatchSpans(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdPartitionBatchOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mAvbdCounters(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEdgeWarmCount{ PxgTypedCudaBuffer<PxU32>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
		PxgTypedCudaBuffer<PxU32>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER) },
	mEdgeWarmClaimed(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEdgeWarmData{ PxgTypedCudaBuffer<AvbdGpuWarmEntry>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
		PxgTypedCudaBuffer<AvbdGpuWarmEntry>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER) },
	mSharedDesc(NULL)
{
	mCudaContextManager->acquireContext();

	mCompressedContacts.allocate(init.maxRigidContactCount * sizeof(PxContact), PX_FL);
	mCompressedPatches.allocate(init.maxRigidPatchCount * sizeof(PxContactPatch), PX_FL);
	mForceBuffer.allocate(mMaxForceBufferElems * sizeof(PxReal), PX_FL);
	mFrictionPatches.allocate(init.maxRigidPatchCount * sizeof(PxFrictionPatch), PX_FL);

	// Fixed-size cooperative scratch buffers.
	mAvbdBlockSums.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COOP_BLOCKS, PX_FL);
	mAvbdBlockContactCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COOP_BLOCKS, PX_FL);
	mAvbdColorCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLORS, PX_FL);
	mAvbdColorRoundCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLOR_ROUNDS, PX_FL);
	mAvbdColorOffsets.allocate(sizeof(PxU32) * (AVBD_GPU_MAX_COLORS + 1u), PX_FL);
	mAvbdColorCursors.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLORS, PX_FL);
	mAvbdCounters.allocate(sizeof(AvbdGpuCounters), PX_FL);

	mCudaContextManager->releaseContext();
}

PxgAvbdCudaSolverCore::~PxgAvbdCudaSolverCore()
{
}

void PxgAvbdCudaSolverCore::createStreams()
{
	CUresult result = mCudaContext->streamCreate(&mStream, CU_STREAM_NON_BLOCKING);
	if (result != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU Create Stream fail!!\n");

	result = mCudaContext->streamCreate(&mStream2, CU_STREAM_NON_BLOCKING);
	if (result != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU Create Stream fail!!\n");

	mCudaContext->eventCreate(&mEventDmaBack, CU_EVENT_DISABLE_TIMING);
	mCudaContext->eventCreate(&mIntegrateEvent, CU_EVENT_DISABLE_TIMING);

	mGpuContext->getArticulationCore()->setSolverStream(mStream);

	mEventMapped = PX_PINNED_MEMORY_ALLOC_FLAGS(PxU32, *mCudaContextManager, 1, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
	if (!mEventMapped)
	{
		PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL, "PxgAvbdCudaSolverCore: failed to allocate pinned event");
		mCudaContext->setAbortMode(true);
	}
}

void PxgAvbdCudaSolverCore::releaseStreams()
{
	mSurface->release();
	PX_DELETE(mSurface);
	mCudaContext->streamDestroy(mStream);
	mCudaContext->streamDestroy(mStream2);
	mCudaContext->eventDestroy(mEventDmaBack);
	mCudaContext->eventDestroy(mIntegrateEvent);
	PX_PINNED_MEMORY_FREE(*mCudaContextManager, mEventMapped);
}

void PxgAvbdCudaSolverCore::syncSimulationController()
{
	PxgSimulationCore* core = mGpuContext->getSimulationCore();
	synchronizeStreams(mCudaContext, core->getStream(), mStream);
}

void PxgAvbdCudaSolverCore::ensureEdgeWarmCapacity(PxU32 totalEdges)
{
	const PxU32 needed = PxMax(1u, totalEdges);
	if (needed <= mEdgeWarmCapacity)
		return;

	const PxU32 oldCap = mEdgeWarmCapacity;
	const PxU32 newCap = PxMax(needed, oldCap * 2u);
	mEdgeWarmCount[0].allocateCopyOldDataAsync(newCap * sizeof(PxU32), mCudaContext, mStream, PX_FL);
	mEdgeWarmCount[1].allocateCopyOldDataAsync(newCap * sizeof(PxU32), mCudaContext, mStream, PX_FL);
	mEdgeWarmData[0].allocateCopyOldDataAsync(size_t(newCap) * AVBD_GPU_MAX_WARM_PER_EDGE * sizeof(AvbdGpuWarmEntry), mCudaContext, mStream, PX_FL);
	mEdgeWarmData[1].allocateCopyOldDataAsync(size_t(newCap) * AVBD_GPU_MAX_WARM_PER_EDGE * sizeof(AvbdGpuWarmEntry), mCudaContext, mStream, PX_FL);
	mEdgeWarmClaimed.allocate(newCap * sizeof(PxU32), PX_FL);

	const PxU32 tail = newCap - oldCap;
	if (tail > 0)
	{
		mCudaContext->memsetD32Async(mEdgeWarmCount[0].getDevicePtr() + oldCap * sizeof(PxU32), 0, tail, mStream);
		mCudaContext->memsetD32Async(mEdgeWarmCount[1].getDevicePtr() + oldCap * sizeof(PxU32), 0, tail, mStream);
	}
	mEdgeWarmCapacity = newCap;
}

bool PxgAvbdCudaSolverCore::launchCoop1D(CUfunction fn, PxU32 blockDim, PxU32 wantedBlocks, PxU32& cachedResidentBlocks, void** args, const char* name, PxU32 sharedMemBytes)
{
	if (wantedBlocks <= 1u)
	{
		CUresult res = mCudaContext->launchKernel(fn, 1, 1, 1, blockDim, 1, 1, sharedMemBytes, mStream, args, NULL, PX_FL);
		if (res != CUDA_SUCCESS)
		{
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU single-block launch %s failed (%d)!\n", name, int(res));
			return false;
		}
		return true;
	}

	const PxU32 err = ::PxGpuLaunchCooperative1D(*mCudaContextManager, fn, mStream, blockDim, wantedBlocks, cachedResidentBlocks, args);
	if (err != 0u || cachedResidentBlocks == 0u)
	{
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU cooperative launch %s failed (err=%u resident=%u)!\n", name, err, cachedResidentBlocks);
		return false;
	}
	return true;
}

void PxgAvbdCudaSolverCore::constructSolverSharedDesc(PxgSolverSharedDesc<IterativeSolveDataAvbd>& sharedDesc, const PxgConstantData& cData,
	const PxReal lengthScale, Cm::UnAlignedSpatialVector* deferredZ, PxU32* articulationDirty,
	uint4* articulationSlabMask)
{
	IterativeSolveDataAvbd& iterativeData = sharedDesc.iterativeData;

	iterativeData.blockConstraintBatch = reinterpret_cast<PxgBlockConstraintBatch*>(mBlockConstraintBatches.getDevicePtr());
	iterativeData.livePoses = reinterpret_cast<AvbdGpuLivePose*>(mAvbdLivePoses.getDevicePtr());
	iterativeData.bodiesPrimal = reinterpret_cast<AvbdGpuBodyPrimal*>(mAvbdBodiesPrimal.getDevicePtr());
	iterativeData.bodiesCold = reinterpret_cast<AvbdGpuBodyCold*>(mAvbdBodiesCold.getDevicePtr());
	iterativeData.rowsPrimal = reinterpret_cast<AvbdGpuRowPrimal*>(mAvbdRowsPrimal.getDevicePtr());
	iterativeData.rowsCold = reinterpret_cast<AvbdGpuRowCold*>(mAvbdRowsCold.getDevicePtr());
	iterativeData.duals = reinterpret_cast<AvbdGpuDual*>(mAvbdDuals.getDevicePtr());
	iterativeData.velNormalCoreRO = reinterpret_cast<AvbdGpuVelNormalCoreRO*>(mAvbdVelNormalCoreRO.getDevicePtr());
	iterativeData.velNormalAngRO = reinterpret_cast<AvbdGpuVelNormalAngRO*>(mAvbdVelNormalAngRO.getDevicePtr());
	iterativeData.velTangentRO = reinterpret_cast<AvbdGpuVelTangentRO*>(mAvbdVelTangentRO.getDevicePtr());
	iterativeData.velStateRW = reinterpret_cast<AvbdGpuVelStateRW*>(mAvbdVelStateRW.getDevicePtr());
	iterativeData.velPackedNormalCoreRO = reinterpret_cast<AvbdGpuVelNormalCoreRO*>(mAvbdVelPackedNormalCoreRO.getDevicePtr());
	iterativeData.velPackedNormalAngRO = reinterpret_cast<AvbdGpuVelNormalAngRO*>(mAvbdVelPackedNormalAngRO.getDevicePtr());
	iterativeData.velPackedTangentRO = reinterpret_cast<AvbdGpuVelTangentRO*>(mAvbdVelPackedTangentRO.getDevicePtr());
	iterativeData.velPackedStateRW = reinterpret_cast<AvbdGpuVelStateRW*>(mAvbdVelPackedStateRW.getDevicePtr());
	iterativeData.velocities = reinterpret_cast<Dy::AvbdVelocityPair*>(mAvbdVelocities.getDevicePtr());
	iterativeData.patchMeta = reinterpret_cast<AvbdGpuPatchMeta*>(mAvbdPatchMeta.getDevicePtr());
	iterativeData.bodyRowCounts = reinterpret_cast<PxU32*>(mAvbdBodyRowCounts.getDevicePtr());
	iterativeData.bodyOffsets = reinterpret_cast<PxU32*>(mAvbdBodyOffsets.getDevicePtr());
	iterativeData.bodyWriteCursors = reinterpret_cast<PxU32*>(mAvbdBodyWriteCursors.getDevicePtr());
	iterativeData.bodyRowIndices = reinterpret_cast<PxU32*>(mAvbdBodyRowIndices.getDevicePtr());
	iterativeData.bodyColors = reinterpret_cast<PxU32*>(mAvbdBodyColors.getDevicePtr());

	iterativeData.blockSums = reinterpret_cast<PxU32*>(mAvbdBlockSums.getDevicePtr());
	iterativeData.blockContactCounts = reinterpret_cast<PxU32*>(mAvbdBlockContactCounts.getDevicePtr());
	iterativeData.contactBodies = reinterpret_cast<PxU32*>(mAvbdContactBodies.getDevicePtr());
	iterativeData.colorCounts = reinterpret_cast<PxU32*>(mAvbdColorCounts.getDevicePtr());
	iterativeData.colorRoundCounts = reinterpret_cast<PxU32*>(mAvbdColorRoundCounts.getDevicePtr());
	iterativeData.colorOffsets = reinterpret_cast<PxU32*>(mAvbdColorOffsets.getDevicePtr());
	iterativeData.colorCursors = reinterpret_cast<PxU32*>(mAvbdColorCursors.getDevicePtr());
	iterativeData.colorBodies = reinterpret_cast<PxU32*>(mAvbdColorBodies.getDevicePtr());
	iterativeData.overflowBodies = reinterpret_cast<PxU32*>(mAvbdOverflowBodies.getDevicePtr());

	iterativeData.velBodyHasStatic = reinterpret_cast<PxU32*>(mAvbdVelBodyHasStatic.getDevicePtr());
	iterativeData.velStaticBodies = reinterpret_cast<PxU32*>(mAvbdVelStaticBodies.getDevicePtr());
	iterativeData.velStaticBodySpans = reinterpret_cast<AvbdGpuSpan*>(mAvbdVelStaticBodySpans.getDevicePtr());
	iterativeData.velBodyEpoch = reinterpret_cast<PxU32*>(mAvbdVelBodyEpoch.getDevicePtr());
	iterativeData.velPartPatchCounts = reinterpret_cast<PxU32*>(mAvbdVelPartPatchCounts.getDevicePtr());
	iterativeData.velPartRowCounts = reinterpret_cast<PxU32*>(mAvbdVelPartRowCounts.getDevicePtr());
	iterativeData.velPartPatchOffsets = reinterpret_cast<PxU32*>(mAvbdVelPartPatchOffsets.getDevicePtr());
	iterativeData.velPartSingleRowBases = reinterpret_cast<PxU32*>(mAvbdVelPartSingleRowBases.getDevicePtr());
	iterativeData.velPartBases = reinterpret_cast<AvbdGpuSpan*>(mAvbdVelPartBases.getDevicePtr());
	iterativeData.velPartPatchCursors = reinterpret_cast<PxU32*>(mAvbdVelPartPatchCursors.getDevicePtr());
	iterativeData.velPartRowCursors = reinterpret_cast<PxU32*>(mAvbdVelPartRowCursors.getDevicePtr());
	iterativeData.velPackedPatchSpans = reinterpret_cast<AvbdGpuSpan*>(mAvbdVelPackedPatchSpans.getDevicePtr());

	iterativeData.partitionBatchOffsets = reinterpret_cast<PxU32*>(mAvbdPartitionBatchOffsets.getDevicePtr());
	PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
	if (npCore)
	{
		const PxgGpuContactManagers& convexCms = npCore->getExistingGpuContactManagers(GPU_BUCKET_ID::eConvex);
		iterativeData.cmInputs = reinterpret_cast<const PxgContactManagerInput*>(convexCms.mContactManagerInputData.getDevicePtr());
		iterativeData.numGpuCmInputs = PxU32(convexCms.mContactManagerInputData.getSize() / sizeof(PxgContactManagerInput));
		iterativeData.gpuShapes = reinterpret_cast<const PxgShape*>(npCore->getGpuShapeManager().mGpuShapesBuffer.getDevicePtr());
		iterativeData.gpuShapeNodes = reinterpret_cast<const PxNodeIndex*>(npCore->getGpuShapeManager().mGpuShapesRemapTableBuffer.getDevicePtr());
		iterativeData.gpuTransformCache = reinterpret_cast<const PxsCachedTransform*>(npCore->getTransformCache().getDevicePtr());
	}
	else
	{
		iterativeData.cmInputs = NULL;
		iterativeData.numGpuCmInputs = 0u;
		iterativeData.gpuShapes = NULL;
		iterativeData.gpuShapeNodes = NULL;
		iterativeData.gpuTransformCache = NULL;
	}
	iterativeData.edgeWarmCountPrev = reinterpret_cast<PxU32*>(mEdgeWarmCount[1 - mCurrentIndex].getDevicePtr());
	iterativeData.edgeWarmCountCurr = reinterpret_cast<PxU32*>(mEdgeWarmCount[mCurrentIndex].getDevicePtr());
	iterativeData.edgeWarmClaimed = reinterpret_cast<PxU32*>(mEdgeWarmClaimed.getDevicePtr());
	iterativeData.edgeWarmPrev = reinterpret_cast<AvbdGpuWarmEntry*>(mEdgeWarmData[1 - mCurrentIndex].getDevicePtr());
	iterativeData.edgeWarmCurr = reinterpret_cast<AvbdGpuWarmEntry*>(mEdgeWarmData[mCurrentIndex].getDevicePtr());
	iterativeData.counters = reinterpret_cast<AvbdGpuCounters*>(mAvbdCounters.getDevicePtr());

	iterativeData.maxRows = mMaxAvbdRows;
	iterativeData.maxEdgeWarm = mEdgeWarmCapacity;
	iterativeData.maxForceBufferElems = mMaxForceBufferElems;
	iterativeData.maxPatchMeta = mMaxPatchMeta;
	iterativeData.bodyOffset = 1u + mGpuContext->mKinematicCount;
	iterativeData.nbTruePartitions = mNbTruePartitions;
	iterativeData.totalContactBatches = mTotalContactBatches;
	const PxReal safeLengthScale = PxMax(lengthScale, 1.0e-6f);
	iterativeData.beta = AVBD_GPU_BETA / safeLengthScale;
	iterativeData.bounceThreshold = cData.bounceThresholdF32;
	iterativeData.lengthScale = safeLengthScale;

	sharedDesc.stepDt = cData.dt;
	sharedDesc.stepInvDtF32 = cData.invDtF32;
	sharedDesc.lengthScale = lengthScale;
	sharedDesc.invDtF32 = cData.invDtF32;

	constructSolverSharedDescCommon(sharedDesc, cData, deferredZ, articulationDirty, articulationSlabMask);
}

void PxgAvbdCudaSolverCore::constructConstraitPrepareDesc(PxgConstraintPrepareDesc& prepareDesc, const PxU32 numDynamicConstraintBatchHeader,
	const PxU32 numStaticConstraintBatchHeaders, const PxU32 numDynamic1dConstraintBatches, const PxU32 numStatic1dConstraintBatches,
	const PxU32 numDynamicContactBatches, const PxU32 numStaticContactBatches,
	const PxU32 numArti1dConstraintBatches, const PxU32 numArtiContactBatches,
	const PxU32 numArtiStatic1dConstraintBatches, const PxU32 numArtiStaticContactBatches,
	const PxU32 numArtiSelf1dConstraintBatches, const PxU32 numArtiSelfContactBatches, const PxgConstantData& cData,
	PxU32 totalCurrentEdges, PxU32 totalPreviousEdges, PxU32 totalBodies)
{
	prepareDesc.contactConstraintBatchIndices = reinterpret_cast<PxU32*>(mContactBatchIndices.getDevicePtr());
	prepareDesc.jointConstraintBatchIndices = reinterpret_cast<PxU32*>(mConstraint1DBatchIndices.getDevicePtr());
	prepareDesc.artiContactConstraintBatchIndices = reinterpret_cast<PxU32*>(mArtiContactBatchIndices.getDevicePtr());
	prepareDesc.artiJointConstraintBatchIndices = reinterpret_cast<PxU32*>(mArtiConstraint1dBatchIndices.getDevicePtr());

	prepareDesc.blockContactCurrentPrepPool = reinterpret_cast<PxgBlockContactData*>(mConstraintContactPrepBlockPool.getDevicePtr());
	prepareDesc.blockCurrentAnchorPatches = reinterpret_cast<PxgBlockFrictionAnchorPatch*>(mFrictionAnchorPatchBlockStream[mCurrentIndex].getDevicePtr());
	prepareDesc.blockPreviousAnchorPatches = reinterpret_cast<PxgBlockFrictionAnchorPatch*>(mFrictionAnchorPatchBlockStream[1 - mCurrentIndex].getDevicePtr());
	prepareDesc.blockCurrentFrictionIndices = reinterpret_cast<PxgBlockFrictionIndex*>(mFrictionIndexStream[mCurrentIndex].getDevicePtr());
	prepareDesc.blockPreviousFrictionIndices = reinterpret_cast<PxgBlockFrictionIndex*>(mFrictionIndexStream[1 - mCurrentIndex].getDevicePtr());

	prepareDesc.solverConstantData = reinterpret_cast<PxgSolverConstraintManagerConstants*>(mSolverConstantData.getDevicePtr());
	prepareDesc.blockJointPrepPool = reinterpret_cast<PxgBlockConstraint1DData*>(mConstraint1DPrepBlockPool.getDevicePtr());
	prepareDesc.blockJointPrepPool0 = reinterpret_cast<PxgBlockConstraint1DVelocities*>(mConstraint1DPrepBlockPoolVel.getDevicePtr());
	prepareDesc.blockJointPrepPool1 = reinterpret_cast<PxgBlockConstraint1DParameters*>(mConstraint1DPrepBlockPoolPar.getDevicePtr());
	prepareDesc.solverBodyDataPool = reinterpret_cast<PxgSolverBodyData*>(mSolverBodyDataPool.getDevicePtr());
	prepareDesc.solverBodyTxIDataPool = reinterpret_cast<PxgSolverTxIData*>(mSolverTxIDataPool.getDevicePtr());
	prepareDesc.blockWorkUnit = reinterpret_cast<PxgBlockWorkUnit*>(mBlockWorkUnits.getDevicePtr());
	prepareDesc.blockContactPoints = reinterpret_cast<PxgBlockContactPoint*>(mGpuContactBlockBuffer.getDevicePtr());
	prepareDesc.contactManagerOutputBase = reinterpret_cast<PxsContactManagerOutput*>(mGpuContactManagerOutputBase);

	prepareDesc.constraintUniqueIndices = reinterpret_cast<PxU32*>(mConstraintUniqueIndices);
	prepareDesc.artiConstraintUniqueIndices = reinterpret_cast<PxU32*>(mArtiConstraintUniqueIndices);
	prepareDesc.artiContactUniqueIndices = reinterpret_cast<PxU32*>(mArtiContactUniqueIndices);

	prepareDesc.currentAnchorPatches = reinterpret_cast<PxgFrictionAnchorPatch*>(mFrictionAnchorPatchStream[mCurrentIndex].getDevicePtr());
	prepareDesc.previousAnchorPatches = reinterpret_cast<PxgFrictionAnchorPatch*>(mFrictionAnchorPatchStream[1 - mCurrentIndex].getDevicePtr());
	prepareDesc.body2WorldPool = reinterpret_cast<PxAlignedTransform*>(mOutBody2WorldPool.getDevicePtr());

	prepareDesc.numBatches = numDynamicConstraintBatchHeader;
	prepareDesc.numStaticBatches = numStaticConstraintBatchHeaders;
	prepareDesc.num1dConstraintBatches = numDynamic1dConstraintBatches;
	prepareDesc.numContactBatches = numDynamicContactBatches;
	prepareDesc.numStatic1dConstraintBatches = numStatic1dConstraintBatches;
	prepareDesc.numStaticContactBatches = numStaticContactBatches;
	prepareDesc.numArtiStatic1dConstraintBatches = numArtiStatic1dConstraintBatches;
	prepareDesc.numArtiStaticContactBatches = numArtiStaticContactBatches;
	prepareDesc.numArtiSelf1dConstraintBatches = numArtiSelf1dConstraintBatches;
	prepareDesc.numArtiSelfContactBatches = numArtiSelfContactBatches;
	prepareDesc.numArtiContactBatches = numArtiContactBatches;
	prepareDesc.numArti1dConstraintBatches = numArti1dConstraintBatches;

	prepareDesc.bounceThresholdF32 = cData.bounceThresholdF32;
	prepareDesc.frictionOffsetThreshold = cData.frictionOffsetThreshold;
	prepareDesc.correlationDistance = cData.correlationDistance;
	prepareDesc.ccdMaxSeparation = cData.ccdMaxSeparation;
	prepareDesc.biasCoefficients = cData.biasCoefficients;
	prepareDesc.totalPreviousEdges = totalPreviousEdges;
	prepareDesc.totalCurrentEdges = totalCurrentEdges;

	prepareDesc.articContactIndex = 0;
	prepareDesc.articJointIndex = 0;
	prepareDesc.totalBodyCount = totalBodies;
	prepareDesc.nbElementsPerBody = 3;
}

void PxgAvbdCudaSolverCore::constructSolverDesc(PxgSolverCoreDesc& scDesc, PxU32 numIslands, PxU32 numSolverBodies, PxU32 numConstraintBatchHeader,
	PxU32 numArticConstraints, PxU32 numSlabs, bool enableStabilization)
{
	scDesc.thresholdStreamAccumulatedForce = reinterpret_cast<PxReal*>(mThresholdStreamAccumulatedForce.getDevicePtr());
	scDesc.thresholdStreamAccumulatedForceBetweenBlocks = reinterpret_cast<PxReal*>(mBlocksThresholdStreamAccumulatedForce.getDevicePtr());

	scDesc.thresholdStreamWriteIndex = reinterpret_cast<PxU32*>(mThresholdStreamWriteIndex.getDevicePtr());
	scDesc.thresholdStreamWriteIndexBetweenBlocks = reinterpret_cast<PxU32*>(mBlocksThresholdStreamWriteIndex.getDevicePtr());
	scDesc.thresholdStreamWriteable = reinterpret_cast<bool*>(mThresholdStreamWriteable.getDevicePtr());

	scDesc.thresholdStream = reinterpret_cast<Dy::ThresholdStreamElement*>(mForceThresholdStream.getDevicePtr());
	scDesc.tmpThresholdStream = reinterpret_cast<Dy::ThresholdStreamElement*>(mTmpForceThresholdStream.getDevicePtr());

	scDesc.accumulatedForceObjectPairs = reinterpret_cast<PxReal*>(mAccumulatedForceObjectPairs.getDevicePtr());

	scDesc.exceededForceElements = reinterpret_cast<Dy::ThresholdStreamElement*>(mExceededForceElements[mCurrentIndex].getDevicePtr());
	scDesc.prevExceededForceElements = reinterpret_cast<Dy::ThresholdStreamElement*>(mExceededForceElements[1 - mCurrentIndex].getDevicePtr());

	scDesc.forceChangeThresholdElements = reinterpret_cast<Dy::ThresholdStreamElement*>(mForceChangeThresholdElements.getDevicePtr());

	PxgSolverCore::constructSolverDesc(scDesc, numIslands, numSolverBodies, numConstraintBatchHeader, numArticConstraints, numSlabs, enableStabilization);
}

void PxgAvbdCudaSolverCore::gpuMemDMAUpContactData(PxgPinnedHostLinearMemoryAllocator* compressedContactsHostMemoryAllocator,
	PxU32 compressedContactStreamUpperPartSize,
	PxU32 compressedContactStreamLowerPartSize,
	PxgPinnedHostLinearMemoryAllocator* compressedPatchesHostMemoryAllocator,
	PxU32 compressedPatchStreamUpperPartSize,
	PxU32 compressedPatchStreamLowerPartSize,
	PxU32 totalContactManagers,
	const PartitionIndexData* partitionIndexData,
	const PartitionNodeData* partitionNodeData,
	const PxgSolverConstraintManagerConstants* constantData,
	PxU32 constantDataCount,
	PxU32 partitionIndexDataCount,
	const PxU32* partitionConstraintBatchStartIndices,
	const PxU32* partitionArticConstraintBatchStartIndices,
	const PxU32* partitionJointBatchCounts,
	const PxU32* partitionArtiJointBatchCounts,
	PxU32 nbPartitions, const PxU32* destroyedEdges, PxU32 nbDestroyedEdges,
	const PxU32* npIndexArray, PxU32 npIndexArraySize,
	PxU32 totalNumJoints,
	const PxU32* islandIds, const PxU32* nodeInteractionCounts, PxU32 nbNodes, const PxU32* islandStaticTouchCount, PxU32 nbIslands)
{
	PX_PROFILE_ZONE("PxgAvbdCudaSolverCore.gpuMemDMAUpContactData", 0);
	PX_UNUSED(compressedPatchStreamLowerPartSize);
	PX_UNUSED(compressedContactStreamLowerPartSize);

	CUdeviceptr compressedContactsd = mCompressedContacts.getDevicePtr();
	CUdeviceptr compressedPatchesd = mCompressedPatches.getDevicePtr();

	mDestroyedEdgeIndices.allocate(sizeof(PxU32) * nbDestroyedEdges, PX_FL);
	mConstraintWriteBackBuffer.allocate(sizeof(PxgConstraintWriteback) * totalNumJoints, PX_FL);

	mForceThresholdStream.allocate(sizeof(Dy::ThresholdStreamElement) * totalContactManagers, PX_FL);
	mTmpForceThresholdStream.allocate(sizeof(Dy::ThresholdStreamElement) * totalContactManagers, PX_FL);

	mPartitionIndexData.allocate(sizeof(PartitionIndexData) * partitionIndexDataCount, PX_FL);
	mPartitionNodeData.allocate(sizeof(PartitionNodeData) * partitionIndexDataCount, PX_FL);
	mSolverConstantData.allocate(sizeof(PxgSolverConstraintManagerConstants) * constantDataCount, PX_FL);
	mPartitionStartBatchIndices.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
	mPartitionArticulationStartBatchIndices.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
	mPartitionJointBatchCounts.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
	mPartitionArtiJointBatchCounts.allocate(sizeof(PxU32) * nbPartitions, PX_FL);

	mNpIndexArray.allocate(sizeof(PxU32) * npIndexArraySize, PX_FL);

	mIslandIds.allocate(nbNodes * sizeof(PxU32), PX_FL);
	mIslandStaticTouchCount.allocate(nbIslands * sizeof(PxU32), PX_FL);
	allocateNodeInteractionCounts(nbNodes);

	ensureEdgeWarmCapacity(mGpuContext->mTotalEdges);

	mTotalContactManagers = totalContactManagers;

	PX_ASSERT((size_t)compressedContactsHostMemoryAllocator->mTotalSize >= compressedContactStreamUpperPartSize + compressedContactStreamLowerPartSize);
	PX_ASSERT((size_t)compressedPatchesHostMemoryAllocator->mTotalSize >= compressedPatchStreamUpperPartSize + compressedPatchStreamLowerPartSize);

	mCudaContext->memcpyHtoDAsync(compressedContactsd + compressedContactsHostMemoryAllocator->mTotalSize
		- (size_t)compressedContactStreamUpperPartSize,
		compressedContactsHostMemoryAllocator->mStart
		+ compressedContactsHostMemoryAllocator->mTotalSize
		- (size_t)compressedContactStreamUpperPartSize,
		(size_t)compressedContactStreamUpperPartSize, mStream);
	mCudaContext->memcpyHtoDAsync(compressedPatchesd + compressedPatchesHostMemoryAllocator->mTotalSize
		- (size_t)compressedPatchStreamUpperPartSize,
		compressedPatchesHostMemoryAllocator->mStart
		+ compressedPatchesHostMemoryAllocator->mTotalSize
		- (size_t)compressedPatchStreamUpperPartSize,
		(size_t)compressedPatchStreamUpperPartSize, mStream);

	mCudaContext->memcpyHtoDAsync(mPartitionIndexData.getDevicePtr(), partitionIndexData, sizeof(PartitionIndexData) * partitionIndexDataCount, mStream);
	mCudaContext->memcpyHtoDAsync(mPartitionNodeData.getDevicePtr(), partitionNodeData, sizeof(PartitionNodeData) * partitionIndexDataCount, mStream);
	mCudaContext->memcpyHtoDAsync(mSolverConstantData.getDevicePtr(), constantData, sizeof(PxgSolverConstraintManagerConstants) * constantDataCount, mStream);
	mCudaContext->memcpyHtoDAsync(mPartitionStartBatchIndices.getDevicePtr(), partitionConstraintBatchStartIndices, sizeof(PxU32) * nbPartitions, mStream);
	mCudaContext->memcpyHtoDAsync(mPartitionArticulationStartBatchIndices.getDevicePtr(), partitionArticConstraintBatchStartIndices, sizeof(PxU32) * nbPartitions, mStream);
	mCudaContext->memcpyHtoDAsync(mPartitionJointBatchCounts.getDevicePtr(), partitionJointBatchCounts, sizeof(PxU32) * nbPartitions, mStream);
	mCudaContext->memcpyHtoDAsync(mPartitionArtiJointBatchCounts.getDevicePtr(), partitionArtiJointBatchCounts, sizeof(PxU32) * nbPartitions, mStream);
	mCudaContext->memcpyHtoDAsync(mNpIndexArray.getDevicePtr(), npIndexArray, npIndexArraySize * sizeof(PxU32), mStream);
	mCudaContext->memcpyHtoDAsync(mIslandIds.getDevicePtr(), islandIds, nbNodes * sizeof(PxU32), mStream);
	mCudaContext->memcpyHtoDAsync(mIslandStaticTouchCount.getDevicePtr(), islandStaticTouchCount, sizeof(PxU32) * nbIslands, mStream);
	uploadNodeInteractionCounts(nodeInteractionCounts, nbNodes);

	mCudaContext->memcpyHtoDAsync(mDestroyedEdgeIndices.getDevicePtr(), destroyedEdges, nbDestroyedEdges * sizeof(PxU32), mStream);

	const PxU32 nbBlocksRequired = (nbDestroyedEdges + PxgKernelBlockDim::CLEAR_FRICTION_PATCH_COUNTS - 1) / PxgKernelBlockDim::CLEAR_FRICTION_PATCH_COUNTS;
	if (nbBlocksRequired > 0)
	{
		const CUfunction avbdClearWarmFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLEAR_DESTROYED_WARM);
		CUdeviceptr warmCountPrevPtr = mEdgeWarmCount[1 - mCurrentIndex].getDevicePtr();
		CUdeviceptr destroyedIndicesPtr = mDestroyedEdgeIndices.getDevicePtr();
		PxCudaKernelParam avbdClearParams[] =
		{
			PX_CUDA_KERNEL_PARAM(warmCountPrevPtr),
			PX_CUDA_KERNEL_PARAM(destroyedIndicesPtr),
			PX_CUDA_KERNEL_PARAM(nbDestroyedEdges),
			PX_CUDA_KERNEL_PARAM(mEdgeWarmCapacity)
		};
		CUresult result = mCudaContext->launchKernel(avbdClearWarmFn, nbBlocksRequired, 1, 1, PxgKernelBlockDim::CLEAR_FRICTION_PATCH_COUNTS, 1, 1, 0, mStream, avbdClearParams, sizeof(avbdClearParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
		PX_UNUSED(result);
	}
}

void PxgAvbdCudaSolverCore::gpuMemDmaUpBodyData(Cm::PinnableArray<PxgSolverBodyData>& solverBodyDataPool,
	Cm::PinnableArray<PxgSolverTxIData>& solverTxIDataPool,
	const PxU32 /*numSolverBodies*/,
	const PxU32 /*totalNumRigidBatches*/, const PxU32 /*totalNumArticBatches*/,
	const PxU32 /*nbSlabs*/, const PxU32 nbStaticSlabs, const PxU32 maxNumStaticPartitions)
{
	PX_PROFILE_ZONE("AvbdGpu.gpuMemDmaUpBodyData", 0);

	const PxU32 nbStaticKinematic = solverBodyDataPool.size();
	mCudaContext->memcpyHtoDAsync(mSolverBodyDataPool.getDevicePtr(), solverBodyDataPool.begin(), sizeof(PxgSolverBodyData) * nbStaticKinematic, mStream);
	mCudaContext->memcpyHtoDAsync(mSolverTxIDataPool.getDevicePtr(), solverTxIDataPool.begin(), sizeof(PxgSolverTxIData) * nbStaticKinematic, mStream);

	mSolverBodyOutputVelocityOffset = 0;
	mNbStaticRigidSlabs = nbStaticSlabs;
	mMaxNumStaticPartitions = maxNumStaticPartitions;
}

void PxgAvbdCudaSolverCore::allocateSolverBodyBuffers(const PxU32 numSolverBodies,
	Cm::PinnableArray<PxNodeIndex>& islandNodeIndices,
	const PxU32 /*numActiveActiculations*/, const PxU32 /*maxArticulationLinks*/)
{
	allocateSolverBodyBuffersCommon(numSolverBodies, islandNodeIndices);

	const PxU32 solverBodies = PxMax(1u, PxMax(numSolverBodies, mGpuContext->mSolverBodyPool.size()));
	mAvbdLivePoses.allocate(sizeof(AvbdGpuLivePose) * solverBodies, PX_FL);
	mAvbdBodiesPrimal.allocate(sizeof(AvbdGpuBodyPrimal) * solverBodies, PX_FL);
	mAvbdBodiesCold.allocate(sizeof(AvbdGpuBodyCold) * solverBodies, PX_FL);
	mAvbdVelocities.allocate(sizeof(Dy::AvbdVelocityPair) * solverBodies, PX_FL);
	mAvbdBodyRowCounts.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdBodyOffsets.allocate(sizeof(PxU32) * (solverBodies + 1u), PX_FL);
	mAvbdBodyWriteCursors.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdBodyColors.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdContactBodies.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdColorBodies.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdOverflowBodies.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdVelBodyHasStatic.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdVelStaticBodies.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mAvbdVelStaticBodySpans.allocate(sizeof(AvbdGpuSpan) * solverBodies, PX_FL);
	mAvbdVelBodyEpoch.allocate(sizeof(PxU32) * solverBodies, PX_FL);
}

PxU32 PxgAvbdCudaSolverCore::getDescriptorsAllocationSize()
{
	const PxU32 alignment = 16;
	const PxU32 sharedDescSize = sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>) + alignment;
	const PxU32 solverCoreDescSize = sizeof(PxgSolverCoreDesc) + alignment;
	const PxU32 prepareDescSize = sizeof(PxgConstraintPrepareDesc) + alignment;
	const PxU32 prePrepDescSize = sizeof(PxgPrePrepDesc) + alignment;
	const PxU32 rsDescSize = (sizeof(PxgRadixSortDesc) * 2) + alignment;
	return sharedDescSize + solverCoreDescSize + prepareDescSize + prePrepDescSize + rsDescSize;
}

void PxgAvbdCudaSolverCore::allocatePinnedDescriptors(PxgPinnedHostLinearMemoryAllocator& hostAllocator)
{
	mSharedDesc = reinterpret_cast<PxgSolverSharedDesc<IterativeSolveDataAvbd>*>(hostAllocator.allocate(sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), 16));
	mSolverCoreDesc = reinterpret_cast<PxgSolverCoreDesc*>(hostAllocator.allocate(sizeof(PxgSolverCoreDesc), 16));
	mPrepareDesc = reinterpret_cast<PxgConstraintPrepareDesc*>(hostAllocator.allocate(sizeof(PxgConstraintPrepareDesc), 16));
	mPrePrepDesc = reinterpret_cast<PxgPrePrepDesc*>(hostAllocator.allocate(sizeof(PxgPrePrepDesc), 16));
	mRsDesc = reinterpret_cast<PxgRadixSortDesc*>(hostAllocator.allocate(sizeof(PxgRadixSortDesc) * 2, 16));
}

void PxgAvbdCudaSolverCore::gpuMemDMAUp(PxgPinnedHostLinearMemoryAllocator& hostAllocator,
	const PxgConstraintPrePrepData& data,
	const PxU32 numSolverBodies, PxgConstraintBatchHeader* constraintBatchHeaders,
	PxgIslandContext* islandContextPool, const PxU32 numIslands, const PxgPartitionData& pData,
	const PxU32 numConstraintBatchHeader, const PxU32 numStaticConstraintBatchHeader,
	const PxU32 numArticConstraintBatchHeader,
	const PxU32 numArtiStaticConstraintBatchHeader, const PxU32 numArtiSelfConstraintBatchHeader, const PxgConstantData& cData,
	const PxU32 numContactBlockes, const PxU32 /*numFrictionBlockes*/,
	const PxU32 /*numArtiContactBlocks*/, const PxU32 /*numArtiFrictionBlocks*/,
	const PxU32 totalCurrentEdges, const PxU32 totalPreviousEdges, const PxU32 numSlabs, const PxU32 maxNbPartitions,
	const bool enableStabilization, PxU8* cpuContactPatchStreamBase, PxU8* cpuContactStreamBase, PxU8* cpuForceStreamBase, PxsContactManagerOutputIterator& outputIterator,
	const PxU32 totalActiveBodyCount, const PxU32 activeBodyStartIndex, const PxU32 nbArticulations, Cm::UnAlignedSpatialVector* deferredZ,
	PxU32* articulationDirty, uint4* articulationSlabMask, Sc::ShapeInteraction** shapeInteractions, PxReal* restDistances,
	PxsTorsionalFrictionData* torsionalData,
	PxU32* artiStaticContactIndices, const PxU32 artiStaticContactIndSize, PxU32* artiStaticJointIndices, PxU32 artiStaticJointSize,
	PxU32* artiStaticContactCounts, PxU32* artiStaticJointCounts,
	PxU32* artiSelfContactIndices, const PxU32 artiSelfContactIndSize, PxU32* artiSelfJointIndices, PxU32 artiSelfJointSize,
	PxU32* artiSelfContactCounts, PxU32* artiSelfJointCounts,
	PxU32* rigidStaticContactIndices, const PxU32 rigidStaticContactIndSize, PxU32* rigidStaticJointIndices, const PxU32 rigidStaticJointSize,
	PxU32* rigidStaticContactCounts, PxU32* rigidStaticJointCounts, const PxReal lengthScale, bool hasForceThresholds)
{
	PX_PROFILE_ZONE("AvbdGpu.DMAUp", 0);

	// Surface eligibility is checked when the native NP stream is bound.
	PxgBodySimManager& bodySimManager = mGpuContext->getSimulationController()->getBodySimManager();
	const bool hasNonRigid =
		bodySimManager.mActivePBDParticleSystems.size() > 0 ||
		bodySimManager.mActiveSoftbodies.size() > 0;
	const bool hasUnsupportedConstraints =
		data.nbTotalRigidJoints > 0 || data.num1dConstraintBatches > 0 || data.numStatic1dConstraintBatches > 0 ||
		pData.numTotalConstraints > 0 || pData.numTotalStaticConstraints > 0 ||
		nbArticulations > 0 || data.numArtiContactsBatches > 0 || data.numArti1dConstraintBatches > 0 ||
		data.numArtiStaticContactsBatches > 0 || data.numArtiStatic1dConstraintBatches > 0 ||
		data.numArtiSelfContactsBatches > 0 || data.numArtiSelf1dConstraintBatches > 0 || hasNonRigid;

	if (hasUnsupportedConstraints)
	{
		if (!mUnsupportedFeaturesErrorReported)
		{
			PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
				"GPU AVBD does not support joints, articulations, deformable volumes or particle systems on eENABLE_GPU_DYNAMICS.");
			mUnsupportedFeaturesErrorReported = true;
		}
	}

	mDataBuffer.allocate((PxU32)hostAllocator.mCurrentSize, PX_FL);
	CUdeviceptr dataBufferd = mDataBuffer.getDevicePtr();
	mContactUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.contactUniqueIndices) - hostAllocator.mStart);
	mConstraintUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.constraintUniqueIndices) - hostAllocator.mStart);
	mArtiConstraintUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.artiConstraintUniqueindices) - hostAllocator.mStart);
	mArtiContactUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.artiContactUniqueIndices) - hostAllocator.mStart);
	mConstraintBatchHeaders = dataBufferd + (reinterpret_cast<PxU8*>(constraintBatchHeaders) - hostAllocator.mStart);

	mArtiStaticConstraintUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticConstraintUniqueIndices) - hostAllocator.mStart);
	mArtiStaticContactUniqueIndices = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticContactUniqueIndices) - hostAllocator.mStart);
	mArtiStaticConstraintStartIndex = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticConstraintStartIndex) - hostAllocator.mStart);
	mArtiStaticConstraintCount = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticConstraintCount) - hostAllocator.mStart);
	mArtiStaticContactStartIndex = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticContactStartIndex) - hostAllocator.mStart);
	mArtiStaticContactCount = dataBufferd + (reinterpret_cast<PxU8*>(data.artiStaticContactCount) - hostAllocator.mStart);

	const PxU32 numDynamicContactBatches = data.numContactBatches;
	const PxU32 numTotalRigidContactBatches = numDynamicContactBatches + data.numStaticContactBatches;
	const PxU32 numDynamic1DConstraintBatches = data.num1dConstraintBatches;
	const PxU32 numTotalRigid1DConstraintBatches = numDynamic1DConstraintBatches + data.numStatic1dConstraintBatches;
	const PxU32 numArtiContactBatches = data.numArtiContactsBatches + data.numArtiStaticContactsBatches + data.numArtiSelfContactsBatches;
	const PxU32 numArti1dConstraintBatches = data.numArti1dConstraintBatches + data.numArtiStatic1dConstraintBatches + data.numArtiSelf1dConstraintBatches;
	const PxU32 totalNum1DConstraintBatches = numTotalRigid1DConstraintBatches + numArti1dConstraintBatches;
	const PxU32 totalContactBatches = numTotalRigidContactBatches + numArtiContactBatches;
	mTotalContactBatches = numTotalRigidContactBatches;

	// Build exact non-empty body-disjoint contact batch offsets per true partition and upload once for device loops.
	const PxU32 nbRawPartitions = mGpuContext->mIncrementalPartition.getNbPartitions();
	mTruePartitionContactBatchOffsets.forceSize_Unsafe(0);
	mTruePartitionContactBatchOffsets.reserve(nbRawPartitions + 1u);
	mTruePartitionContactBatchOffsets.pushBack(0u);
	for (PxU32 p = 0; p < nbRawPartitions; ++p)
	{
		const Partition& part = mGpuContext->mIncrementalPartition.getPartitionSlabs()[p / PXG_BATCH_SIZE]->mPartitions[p & (PXG_BATCH_SIZE - 1)];
		const PxU32 nbContacts = part.mPartitionIndices[PxgEdgeType::eCONTACT_MANAGER].size();
		const PxU32 nbBatches = (nbContacts + PXG_BATCH_SIZE - 1u) / PXG_BATCH_SIZE;
		if (nbBatches > 0u)
			mTruePartitionContactBatchOffsets.pushBack(mTruePartitionContactBatchOffsets.back() + nbBatches);
	}
	const PxU32 nbTruePartitions = mTruePartitionContactBatchOffsets.size() - 1u;
	mNbTruePartitions = nbTruePartitions;
	PX_ASSERT(mTruePartitionContactBatchOffsets.back() == numDynamicContactBatches);
	mAvbdPartitionBatchOffsets.allocate(sizeof(PxU32) * PxMax(1u, mTruePartitionContactBatchOffsets.size()), PX_FL);
	mCudaContext->memcpyHtoDAsync(mAvbdPartitionBatchOffsets.getDevicePtr(), mTruePartitionContactBatchOffsets.begin(),
		sizeof(PxU32) * mTruePartitionContactBatchOffsets.size(), mStream);
	mAvbdVelPartPatchCounts.allocate(sizeof(PxU32) * PxMax(1u, nbTruePartitions), PX_FL);
	mAvbdVelPartRowCounts.allocate(sizeof(PxU32) * PxMax(1u, nbTruePartitions), PX_FL);
	mAvbdVelPartPatchOffsets.allocate(sizeof(PxU32) * PxMax(2u, nbTruePartitions + 1u), PX_FL);
	mAvbdVelPartSingleRowBases.allocate(sizeof(PxU32) * PxMax(1u, nbTruePartitions), PX_FL);
	mAvbdVelPartBases.allocate(sizeof(AvbdGpuSpan) * PxMax(1u, nbTruePartitions), PX_FL);
	mAvbdVelPartPatchCursors.allocate(sizeof(PxU32) * PxMax(1u, nbTruePartitions), PX_FL);
	mAvbdVelPartRowCursors.allocate(sizeof(PxU32) * PxMax(1u, nbTruePartitions), PX_FL);

	mBlockConstraintBatches.allocate(sizeof(PxgBlockConstraintBatch) * (totalContactBatches + totalNum1DConstraintBatches), PX_FL);

	mIslandContextPool = dataBufferd + (reinterpret_cast<PxU8*>(islandContextPool) - hostAllocator.mStart);
	mSolverCoreDescd = dataBufferd + (reinterpret_cast<PxU8*>(mSolverCoreDesc) - hostAllocator.mStart);
	mSharedDescd = dataBufferd + (reinterpret_cast<PxU8*>(mSharedDesc) - hostAllocator.mStart);
	mPrepareDescd = dataBufferd + (reinterpret_cast<PxU8*>(mPrepareDesc) - hostAllocator.mStart);
	mPrePrepDescd = dataBufferd + (reinterpret_cast<PxU8*>(mPrePrepDesc) - hostAllocator.mStart);
	mRadixSortDescd[0] = dataBufferd + (reinterpret_cast<PxU8*>(&mRsDesc[0]) - hostAllocator.mStart);
	mRadixSortDescd[1] = dataBufferd + (reinterpret_cast<PxU8*>(&mRsDesc[1]) - hostAllocator.mStart);

	mConstraint1DBatchIndices.allocate(numTotalRigid1DConstraintBatches * sizeof(PxU32), PX_FL);
	mContactBatchIndices.allocate(numTotalRigidContactBatches * sizeof(PxU32), PX_FL);
	mArtiContactBatchIndices.allocate(numArtiContactBatches * sizeof(PxU32), PX_FL);
	mArtiConstraint1dBatchIndices.allocate(numArti1dConstraintBatches * sizeof(PxU32), PX_FL);

	mSolverBodyReferences.allocate(totalActiveBodyCount * numSlabs * sizeof(PxgSolverReferences), PX_FL);
	mBlockWorkUnits.allocate(sizeof(PxgBlockWorkUnit) * totalContactBatches, PX_FL);

	mConstraintsPerPartition.allocate(sizeof(PxU32) * pData.numConstraintsPerPartition, PX_FL);
	mArtiConstraintsPerPartition.allocate(sizeof(PxU32) * pData.numArtiConstraintsPerPartition, PX_FL);

	mConstraintContactPrepBlockPool.allocate(sizeof(PxgBlockContactData) * totalContactBatches, PX_FL);
	mConstraint1DPrepBlockPool.allocate(sizeof(PxgBlockConstraint1DData) * totalNum1DConstraintBatches, PX_FL);
	mConstraint1DPrepBlockPoolVel.allocate(Dy::MAX_CONSTRAINT_ROWS * totalNum1DConstraintBatches * sizeof(PxgBlockConstraint1DVelocities), PX_FL);
	mConstraint1DPrepBlockPoolPar.allocate(Dy::MAX_CONSTRAINT_ROWS * totalNum1DConstraintBatches * sizeof(PxgBlockConstraint1DParameters), PX_FL);

	mConstraintDataPool.allocate(data.nbTotalRigidJoints * sizeof(PxgConstraintData), PX_FL);
	mConstraintRowPool.allocate(data.nbTotalRigidJoints * sizeof(Px1DConstraint) * Dy::MAX_CONSTRAINT_ROWS, PX_FL);
	mArtiConstraintDataPool.allocate(data.nbTotalArtiJoints * sizeof(PxgConstraintData), PX_FL);
	mArtiConstraintRowPool.allocate(data.nbTotalArtiJoints * sizeof(Px1DConstraint) * Dy::MAX_CONSTRAINT_ROWS, PX_FL);

	mGpuContactBlockBuffer.allocate(numContactBlockes * sizeof(PxgBlockContactPoint), PX_FL);

	if (hasForceThresholds)
	{
		mThresholdStreamAccumulatedForce.allocate(sizeof(PxReal) * totalContactBatches * 32, PX_FL);
		mBlocksThresholdStreamAccumulatedForce.allocate(PxgKernelGridDim::COMPUTE_ACCUMULATED_THRESHOLDSTREAM * sizeof(PxReal), PX_FL);
		mAccumulatedForceObjectPairs.allocate(sizeof(PxReal) * totalContactBatches * 32, PX_FL);
		mExceededForceElements[mCurrentIndex].allocate(sizeof(Dy::ThresholdStreamElement) * totalContactBatches * 32, PX_FL);

		mThresholdStreamWriteIndex.allocate(sizeof(PxU32) * (totalContactBatches * 32 + mNbPrevExceededForceElements * 2), PX_FL);
		mBlocksThresholdStreamWriteIndex.allocate(PxgKernelGridDim::COMPUTE_ACCUMULATED_THRESHOLDSTREAM * sizeof(PxU32), PX_FL);
		mThresholdStreamWriteable.allocate(sizeof(bool) * (totalContactBatches * 32 + mNbPrevExceededForceElements * 2), PX_FL);
		mForceChangeThresholdElements.allocate(sizeof(Dy::ThresholdStreamElement) * (totalContactBatches * 32 + mNbPrevExceededForceElements * 2), PX_FL);

		mRadixSort.allocate(totalContactBatches);
	}

	mRigidStaticContactIndices.allocate(rigidStaticContactIndSize * sizeof(PxU32), PX_FL);
	mRigidStaticJointIndices.allocate(rigidStaticJointSize * sizeof(PxU32), PX_FL);
	mRigidStaticContactCounts.allocate(islandContextPool->mBodyCount * sizeof(PxU32), PX_FL);
	mRigidStaticJointCounts.allocate(islandContextPool->mBodyCount * sizeof(PxU32), PX_FL);
	mRigidStaticContactStartIndices.allocate(islandContextPool->mBodyCount * sizeof(PxU32), PX_FL);
	mRigidStaticJointStartIndices.allocate(islandContextPool->mBodyCount * sizeof(PxU32), PX_FL);

	const PxU32 numBlocks = 32;
	mTempContactUniqueIndicesBlockBuffer.allocate(numBlocks * sizeof(PxU32), PX_FL);
	mTempConstraintUniqueIndicesBlockBuffer.allocate(numBlocks * sizeof(PxU32), PX_FL);
	mTempContactHeaderBlockBuffer.allocate(numBlocks * sizeof(PxU32), PX_FL);
	mTempConstraintHeaderBlockBuffer.allocate(numBlocks * sizeof(PxU32), PX_FL);

	mCudaContext->memcpyHtoDAsync(mRigidStaticContactIndices.getDevicePtr(), rigidStaticContactIndices, sizeof(PxU32) * rigidStaticContactIndSize, mStream);
	mCudaContext->memcpyHtoDAsync(mRigidStaticJointIndices.getDevicePtr(), rigidStaticJointIndices, sizeof(PxU32) * rigidStaticJointSize, mStream);
	mCudaContext->memcpyHtoDAsync(mRigidStaticContactCounts.getDevicePtr(), rigidStaticContactCounts, sizeof(PxU32) * islandContextPool->mBodyCount, mStream);
	mCudaContext->memcpyHtoDAsync(mRigidStaticJointCounts.getDevicePtr(), rigidStaticJointCounts, sizeof(PxU32) * islandContextPool->mBodyCount, mStream);

	mArtiStaticContactIndices.allocate(artiStaticContactIndSize * sizeof(PxU32), PX_FL);
	mArtiStaticJointIndices.allocate(artiStaticJointSize * sizeof(PxU32), PX_FL);
	mArtiStaticContactCounts.allocate(nbArticulations * sizeof(PxU32), PX_FL);
	mArtiStaticJointCounts.allocate(nbArticulations * sizeof(PxU32), PX_FL);
	mArtiSelfContactIndices.allocate(artiSelfContactIndSize * sizeof(PxU32), PX_FL);
	mArtiSelfJointIndices.allocate(artiSelfJointSize * sizeof(PxU32), PX_FL);
	mArtiSelfContactCounts.allocate(nbArticulations * sizeof(PxU32), PX_FL);
	mArtiSelfJointCounts.allocate(nbArticulations * sizeof(PxU32), PX_FL);

	mCudaContext->memcpyHtoDAsync(mArtiStaticContactIndices.getDevicePtr(), artiStaticContactIndices, sizeof(PxU32) * artiStaticContactIndSize, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiStaticJointIndices.getDevicePtr(), artiStaticJointIndices, sizeof(PxU32) * artiStaticJointSize, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiStaticContactCounts.getDevicePtr(), artiStaticContactCounts, sizeof(PxU32) * nbArticulations, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiStaticJointCounts.getDevicePtr(), artiStaticJointCounts, sizeof(PxU32) * nbArticulations, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiSelfContactIndices.getDevicePtr(), artiSelfContactIndices, sizeof(PxU32) * artiSelfContactIndSize, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiSelfJointIndices.getDevicePtr(), artiSelfJointIndices, sizeof(PxU32) * artiSelfJointSize, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiSelfContactCounts.getDevicePtr(), artiSelfContactCounts, sizeof(PxU32) * nbArticulations, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiSelfJointCounts.getDevicePtr(), artiSelfJointCounts, sizeof(PxU32) * nbArticulations, mStream);

	const PxU32 totalManagers = pData.numTotalContacts + pData.numTotalStaticContacts;
	mTotalManagers = totalManagers;
	const PxU32 patchUpper = numTotalRigidContactBatches * 32u;
	mMaxPatchMeta = PxMax(1u, patchUpper);
	mMaxAvbdRows = PxMax(1024u, PxMin(mMaxRigidContactCount, PxMax(totalManagers * 16u, patchUpper * 4u)));

	mAvbdRowsPrimal.allocate(sizeof(AvbdGpuRowPrimal) * mMaxAvbdRows, PX_FL);
	mAvbdRowsCold.allocate(sizeof(AvbdGpuRowCold) * mMaxAvbdRows, PX_FL);
	mAvbdDuals.allocate(sizeof(AvbdGpuDual) * mMaxAvbdRows, PX_FL);
	mAvbdVelNormalCoreRO.allocate(sizeof(AvbdGpuVelNormalCoreRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelNormalAngRO.allocate(sizeof(AvbdGpuVelNormalAngRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelTangentRO.allocate(sizeof(AvbdGpuVelTangentRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelStateRW.allocate(sizeof(AvbdGpuVelStateRW) * mMaxAvbdRows, PX_FL);
	mAvbdVelPackedNormalCoreRO.allocate(sizeof(AvbdGpuVelNormalCoreRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelPackedNormalAngRO.allocate(sizeof(AvbdGpuVelNormalAngRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelPackedTangentRO.allocate(sizeof(AvbdGpuVelTangentRO) * mMaxAvbdRows, PX_FL);
	mAvbdVelPackedStateRW.allocate(sizeof(AvbdGpuVelStateRW) * mMaxAvbdRows, PX_FL);
	mAvbdBodyRowIndices.allocate(sizeof(PxU32) * mMaxAvbdRows * 2u, PX_FL);
	mAvbdPatchMeta.allocate(sizeof(AvbdGpuPatchMeta) * mMaxPatchMeta, PX_FL);
	mAvbdVelPackedPatchSpans.allocate(sizeof(AvbdGpuSpan) * mMaxPatchMeta, PX_FL);

	ensureEdgeWarmCapacity(mGpuContext->mTotalEdges);

	constructConstraintPrePrepDesc(*mPrePrepDesc, numConstraintBatchHeader, numStaticConstraintBatchHeader, numArticConstraintBatchHeader, numArtiStaticConstraintBatchHeader,
		numArtiSelfConstraintBatchHeader, pData, reinterpret_cast<PxContact*>(cpuContactStreamBase), reinterpret_cast<PxContactPatch*>(cpuContactPatchStreamBase),
		reinterpret_cast<PxReal*>(cpuForceStreamBase), data.nbGpuRigidJoints, data.nbGpuArtiJoints, data.nbTotalArtiJoints, outputIterator, maxNbPartitions, totalActiveBodyCount, nbArticulations,
		activeBodyStartIndex, shapeInteractions, restDistances, torsionalData, 3, numSlabs);

	constructSolverSharedDesc(*mSharedDesc, cData, lengthScale, deferredZ, articulationDirty, articulationSlabMask);

	constructConstraitPrepareDesc(*mPrepareDesc, numConstraintBatchHeader, numStaticConstraintBatchHeader,
		numDynamic1DConstraintBatches, data.numStatic1dConstraintBatches, numDynamicContactBatches, data.numStaticContactBatches,
		data.numArti1dConstraintBatches, data.numArtiContactsBatches, data.numArtiStatic1dConstraintBatches, data.numArtiStaticContactsBatches,
		data.numArtiSelf1dConstraintBatches, data.numArtiSelfContactsBatches, cData, totalCurrentEdges, totalPreviousEdges, numSolverBodies);

	constructSolverDesc(*mSolverCoreDesc, numIslands, numSolverBodies, numConstraintBatchHeader,
		numArticConstraintBatchHeader, numSlabs, enableStabilization);

	mRadixSort.constructRadixSortDesc(mRsDesc);

	mCudaContext->memcpyHtoDAsync(mConstraintsPerPartition.getDevicePtr(), pData.constraintsPerPartition, sizeof(PxU32) * pData.numConstraintsPerPartition, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiConstraintsPerPartition.getDevicePtr(), pData.artiConstraintsPerPartition, sizeof(PxU32) * pData.numArtiConstraintsPerPartition, mStream);
	mCudaContext->memcpyHtoDAsync(mConstraint1DBatchIndices.getDevicePtr(), data.constraint1DBatchIndices, sizeof(PxU32) * numDynamic1DConstraintBatches, mStream);
	mCudaContext->memcpyHtoDAsync(mContactBatchIndices.getDevicePtr(), data.constraintContactBatchIndices, sizeof(PxU32) * numDynamicContactBatches, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiContactBatchIndices.getDevicePtr(), data.artiConstraintContactBatchIndices, sizeof(PxU32) * numArtiContactBatches, mStream);
	mCudaContext->memcpyHtoDAsync(mArtiConstraint1dBatchIndices.getDevicePtr(), data.artiConstraint1dBatchindices, sizeof(PxU32) * numArti1dConstraintBatches, mStream);

	mCudaContext->memcpyHtoDAsync(dataBufferd, hostAllocator.mStart, (size_t)hostAllocator.mCurrentSize, mStream);
	mCudaContext->memsetD32Async(mSolverBodyReferences.getDevicePtr(), 0xFFFFFFFF, totalActiveBodyCount * numSlabs, mStream);
}

void PxgAvbdCudaSolverCore::gpuMemDMAbackSolverData(PxU8* forceBufferPool, PxU32 forceBufferOffset, PxU32 forceBufferUpperPartSize,
	PxU32 forceBufferLowerPartSize, Dy::ThresholdStreamElement* changedElems, bool hasForceThresholds, Dy::ConstraintWriteback* constraintWriteBack,
	const PxU32 writeBackSize, bool copyAllToHost)
{
	PX_PROFILE_ZONE("AvbdGpu.DMABackSolverData", 0);

	const bool needsCopyWriteback = (copyAllToHost || mGpuContext->enforceConstraintWriteBackToHostCopy()) && (writeBackSize > 0u);
	const bool needsCopyForce = copyAllToHost && (forceBufferUpperPartSize > 0u || forceBufferLowerPartSize > 0u) &&
		(!mGpuContext->getNarrowphaseCore() || mGpuContext->getNarrowphaseCore()->needsHostContactStreamReadback());
	if (!needsCopyWriteback && !needsCopyForce && !hasForceThresholds)
		return;

	synchronizeStreams(mCudaContext, mStream, mStream2, mEventDmaBack);

	if (needsCopyWriteback)
		mCudaContext->memcpyDtoHAsync(reinterpret_cast<void*>(constraintWriteBack), mConstraintWriteBackBuffer.getDevicePtr(), writeBackSize * sizeof(Dy::ConstraintWriteback), mStream2);
	if (needsCopyForce)
	{
		if (forceBufferUpperPartSize)
			mCudaContext->memcpyDtoHAsync(forceBufferPool + forceBufferOffset, mForceBuffer.getDevicePtr() + forceBufferOffset, forceBufferUpperPartSize, mStream2);
		if (forceBufferLowerPartSize)
			mCudaContext->memcpyDtoHAsync(forceBufferPool, mForceBuffer.getDevicePtr(), forceBufferLowerPartSize, mStream2);
	}

	if (hasForceThresholds)
	{
		mCudaContext->memcpyDtoHAsync(mSolverCoreDesc, mSolverCoreDescd, sizeof(PxgSolverCoreDesc), mStream2);

		CUdeviceptr pDeviceAddress = 0;
		CUresult result = mCudaContext->memHostGetDevicePointer(&pDeviceAddress, changedElems, 0);
		PX_ASSERT(result == CUDA_SUCCESS);

		CUfunction function = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::DMA_CHANGED_ELEMS);
		PxCudaKernelParam kernelParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(pDeviceAddress)
		};
		result = mCudaContext->launchKernel(function, PxgKernelGridDim::DMA_CHANGED_ELEMS, 1, 1, PxgKernelBlockDim::DMA_CHANGED_ELEMS, 1, 1, 0, mStream2, kernelParams, sizeof(kernelParams), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU dmaBackChangedElems fail to launch!!\n");
	}
}

void PxgAvbdCudaSolverCore::syncDmaBack(PxU32& nbChangedThresholdElements)
{
	PX_PROFILE_ZONE("AvbdGpu.DMABackBodies.Sync", 0);
	mCudaContextManager->acquireContext();
	volatile PxU32* pEvent = mEventMapped;
	if (!spinWait(*pEvent, 0.1f))
		mCudaContext->streamSynchronize(mStream);

	PX_ASSERT(PxU32(mSolverCoreDesc->sharedThresholdStreamIndex) >= mSolverCoreDesc->nbExceededThresholdElements);

	nbChangedThresholdElements = mSolverCoreDesc->nbForceChangeElements;
	mNbPrevExceededForceElements = mSolverCoreDesc->nbExceededThresholdElements;

	if (mCudaContext->isInAbortMode())
	{
		nbChangedThresholdElements = 0;
		mNbPrevExceededForceElements = 0;
	}

	mCudaContextManager->releaseContext();
}

void PxgAvbdCudaSolverCore::acquireContext()
{
	mCudaContextManager->acquireContext();
}

void PxgAvbdCudaSolverCore::releaseContext()
{
	mCudaContextManager->releaseContext();
}

void PxgAvbdCudaSolverCore::resetVelocities(bool /*isTGS*/)
{
}

void PxgAvbdCudaSolverCore::preIntegration(const PxU32 offset, const PxU32 nbSolverBodies, const PxReal dt, const PxVec3& gravity)
{
	PX_PROFILE_ZONE("AvbdGpu.PreIntegration", 0);

	PxgSimulationCore* simulationCore = mGpuContext->getSimulationCore();
	CUdeviceptr solverBodyDatad = mSolverBodyDataPool.getDevicePtr();
	CUdeviceptr solverBodySleepDatad = mSolverBodySleepDataPool.getDevicePtr();
	CUdeviceptr solverTxIDatad = mSolverTxIDataPool.getDevicePtr();
	PxgDevicePointer<PxgBodySim> bodySimd = simulationCore->getBodySimBufferDevicePtr();
	CUdeviceptr islandNodeIndices = mIslandNodeIndices2.getDevicePtr();
	CUdeviceptr outTransforms = mOutBody2WorldPool.getDevicePtr();
	CUdeviceptr velocityOutd = mOutVelocityPool.getDevicePtr();
	CUdeviceptr solverBodyIndices = mSolverBodyIndices.getDevicePtr();
	CUdeviceptr livePosesd = mAvbdLivePoses.getDevicePtr();
	CUdeviceptr bodiesPrimald = mAvbdBodiesPrimal.getDevicePtr();
	CUdeviceptr bodiesColdd = mAvbdBodiesCold.getDevicePtr();
	CUdeviceptr bodyRowCountsd = mAvbdBodyRowCounts.getDevicePtr();
	CUdeviceptr countersd = mAvbdCounters.getDevicePtr();
	CUdeviceptr colorCountsd = mAvbdColorCounts.getDevicePtr();
	CUdeviceptr colorRoundCountsd = mAvbdColorRoundCounts.getDevicePtr();
	CUdeviceptr velBodyHasStaticd = mAvbdVelBodyHasStatic.getDevicePtr();
	CUdeviceptr edgeWarmCountCurrd = mEdgeWarmCount[mCurrentIndex].getDevicePtr();
	CUdeviceptr edgeWarmClaimedd = mEdgeWarmClaimed.getDevicePtr();
	const PxU32 warmEdges = PxMax(1u, mEdgeWarmCapacity);

	const CUfunction preIntAllFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_PRE_INTEGRATION_ALL);
	const PxU32 bodyBlocks = PxMax(1u, (nbSolverBodies + AVBD_GPU_BLOCK_DIM - 1u) / AVBD_GPU_BLOCK_DIM);
	const PxU32 warmBlocks = PxMin(256u, (warmEdges + AVBD_GPU_BLOCK_DIM - 1u) / AVBD_GPU_BLOCK_DIM);
	const PxU32 nbBlocks = PxMax(bodyBlocks, warmBlocks);
	PxCudaKernelParam kernelParams[] =
	{
		PX_CUDA_KERNEL_PARAM(offset),
		PX_CUDA_KERNEL_PARAM(nbSolverBodies),
		PX_CUDA_KERNEL_PARAM(warmEdges),
		PX_CUDA_KERNEL_PARAM(dt),
		PX_CUDA_KERNEL_PARAM(gravity),
		PX_CUDA_KERNEL_PARAM(solverBodyDatad),
		PX_CUDA_KERNEL_PARAM(solverBodySleepDatad),
		PX_CUDA_KERNEL_PARAM(solverTxIDatad),
		PX_CUDA_KERNEL_PARAM(bodySimd),
		PX_CUDA_KERNEL_PARAM(islandNodeIndices),
		PX_CUDA_KERNEL_PARAM(outTransforms),
		PX_CUDA_KERNEL_PARAM(velocityOutd),
		PX_CUDA_KERNEL_PARAM(solverBodyIndices),
		PX_CUDA_KERNEL_PARAM(livePosesd),
		PX_CUDA_KERNEL_PARAM(bodiesPrimald),
		PX_CUDA_KERNEL_PARAM(bodiesColdd),
		PX_CUDA_KERNEL_PARAM(bodyRowCountsd),
		PX_CUDA_KERNEL_PARAM(countersd),
		PX_CUDA_KERNEL_PARAM(colorCountsd),
		PX_CUDA_KERNEL_PARAM(colorRoundCountsd),
		PX_CUDA_KERNEL_PARAM(velBodyHasStaticd),
		PX_CUDA_KERNEL_PARAM(edgeWarmCountCurrd),
		PX_CUDA_KERNEL_PARAM(edgeWarmClaimedd)
	};
	CUresult result = mCudaContext->launchKernel(preIntAllFn, nbBlocks, 1, 1, AVBD_GPU_BLOCK_DIM, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	if (result != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuPreIntegrationAllLaunch fail!!\n");
#if AVBD_GPU_DEBUG
	if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuPreIntegrationAllLaunch!\n");
#endif
}

void PxgAvbdCudaSolverCore::jointConstraintBlockPrePrepParallel(PxU32 /*nbConstraintBatches*/)
{
}

void PxgAvbdCudaSolverCore::jointConstraintPrepareParallel(PxU32 /*nbJointBatches*/)
{
}

void PxgAvbdCudaSolverCore::artiJointConstraintPrepare(PxU32 /*nbArtiJointBatches*/)
{
}

void PxgAvbdCudaSolverCore::artiContactConstraintPrepare(PxU32 /*nbArtiContactBatches*/)
{
}

CUdeviceptr PxgAvbdCudaSolverCore::surfaceContactDistances(CUdeviceptr distances, size_t bytes, CUstream stream)
{
	return mSurface->queryRange(distances, bytes, stream);
}

void PxgAvbdCudaSolverCore::nonRigidConstraintPrepare(PxU32 /*nbArticulations*/)
{
	mSurface->prepare();
}

void PxgAvbdCudaSolverCore::contactConstraintPrepareParallel(PxU32 nbContactBatches)
{
	PX_PROFILE_ZONE("AvbdGpu.ContactPrepare", 0);

	// 1) Build hot/cold AVBD contact rows directly from unpacked GPU NP contact batches (4 warps per block).
	if (nbContactBatches > 0)
	{
		const CUfunction buildFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_BUILD_CONTACTS);
		PxCudaKernelParam buildParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mPrePrepDescd),
			PX_CUDA_KERNEL_PARAM(mPrepareDescd),
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd)
		};
		const PxU32 warpsPerBlock = PxgKernelBlockDim::CONSTRAINT_PREPREP_BLOCK / 32u;
		const PxU32 nbBlocks = (nbContactBatches + warpsPerBlock - 1u) / warpsPerBlock;
		CUresult result = mCudaContext->launchKernel(buildFn, nbBlocks, 1, 1, PxgKernelBlockDim::CONSTRAINT_PREPREP_BLOCK, 1, 1, 0, mStream, buildParams, sizeof(buildParams), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuBuildContactsLaunch fail!!\n");
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuBuildContactsLaunch!\n");
#endif
	}

	// 2) Single cooperative kernel: prefix-sum CSR offsets + CSR scatter + first-fit coloring + dense color bucket compaction.
	{
		const CUfunction graphFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_GRAPH_AND_COLOR_COOP);
		const bool smallGraph = (mGpuContext->mBodyCount <= 512u && mTotalManagers <= 1536u);
		const PxU32 work = PxMax(mSolverCoreDesc->numSolverBodies, mTotalManagers);
		const PxU32 wantedBlocks = smallGraph ? 1u : PxClamp((work + AVBD_GPU_BLOCK_DIM - 1u) / AVBD_GPU_BLOCK_DIM, 1u, 64u);
		void* args[] = { &mSolverCoreDescd, &mSharedDescd };
		launchCoop1D(graphFn, AVBD_GPU_BLOCK_DIM, wantedBlocks, mGraphResidentBlocks, args, "avbdGpuGraphAndColorCoopLaunch");
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuGraphAndColorCoopLaunch!\n");
#endif
	}
}

void PxgAvbdCudaSolverCore::solveContactMultiBlockParallel(PxgIslandContext* islandContexts, const PxU32 numIslands, const PxU32 /*maxPartitions*/,
	Cm::PinnableArray<PxU32>& /*constraintsPerPartition*/, Cm::PinnableArray<PxU32>& /*artiConstraintsPerPartition*/, const PxVec3& /*gravity*/,
	const bool /*solveArticulationContactLast*/)
{
	PX_PROFILE_ZONE("AvbdGpu.Solve", 0);
	PX_UNUSED(islandContexts);
	PX_UNUSED(numIslands);

	// The sheet specialization currently accepts prescribed supports only.
	// Its cooperative kernel includes the same four-round rigid loop.
	if (mSurface->failed) return;
	if (mSurface->prepared)
	{
		mSurface->launch();
		return;
	}

	const PxU32 nbDynamicBodies = mGpuContext->mBodyCount;
	if (nbDynamicBodies == 0)
		return;

	// Cooperative Launch 1: All 4 Primal + Dual AVBD iterations across dense color buckets.
	{
		const CUfunction primalDualFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_PRIMAL_DUAL_COOP);
		const bool smallPrimal = (nbDynamicBodies <= 512u && mTotalManagers <= 1536u);
		const PxU32 numSolverBodies = mSolverCoreDesc->numSolverBodies;
		const PxU32 useSharedPose = (smallPrimal && numSolverBodies <= AVBD_GPU_SHARED_VEL_MAX_BODIES) ? 1u : 0u;
		const PxU32 primalBlockDim = smallPrimal ? AVBD_GPU_BLOCK_DIM : AVBD_GPU_PRIMAL_BLOCK_DIM;
		const PxU32 sharedPoseBytes = useSharedPose ? (numSolverBodies * sizeof(AvbdGpuLivePose)) : 0u;
		const PxU32 work = nbDynamicBodies;
		const PxU32 minBlocks = (nbDynamicBodies >= 1024u) ? 24u : ((nbDynamicBodies >= 256u) ? 16u : 1u);
		const PxU32 maxBlocks = (nbDynamicBodies <= 4096u) ? 24u : 96u;
		const PxU32 wantedBlocks = smallPrimal ? 1u : PxClamp((work + primalBlockDim - 1u) / primalBlockDim, minBlocks, maxBlocks);
		PxU32 shPoseFlag = useSharedPose;
		void* args[] = { &mSolverCoreDescd, &mSharedDescd, &shPoseFlag };
		launchCoop1D(primalDualFn, primalBlockDim, wantedBlocks, mPrimalResidentBlocks, args, "avbdGpuPrimalDualCoopLaunch", sharedPoseBytes);
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuPrimalDualCoopLaunch!\n");
#endif
	}

	// Ordinary Launch 2: Velocity Start -> Split Velocity Prepare -> Active Row Counting.
	{
		const CUfunction velPrepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_VELOCITY_PREPARE);
		const PxU32 work = PxMax(mSolverCoreDesc->numSolverBodies, mTotalManagers * 4u);
		const PxU32 nbBlocks = PxClamp((work + AVBD_GPU_BLOCK_DIM - 1u) / AVBD_GPU_BLOCK_DIM, 1u, AVBD_GPU_MAX_COOP_BLOCKS);
		PxCudaKernelParam velPrepParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd)
		};
		CUresult res = mCudaContext->launchKernel(velPrepFn, nbBlocks, 1, 1, AVBD_GPU_BLOCK_DIM, 1, 1, 0, mStream, velPrepParams, sizeof(velPrepParams), 0, PX_FL);
		if (res != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuVelocityPrepareLaunch fail!!\n");
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuVelocityPrepareLaunch!\n");
#endif
	}

	// Cooperative Launch 3: Coalesced Active-Only Partitioned Velocity Solve -> Writeback.
	{
		const CUfunction velSolveFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_VELOCITY_SOLVE_COOP);
		if (mVelMaxDynamicSharedBytes == 0u)
		{
			int maxOptIn = 48 * 1024;
			int staticBytes = 0;
			cuDeviceGetAttribute(&maxOptIn, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, mCudaContextManager->getDevice());
			cuFuncGetAttribute(&staticBytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, velSolveFn);
			const int safeBudget = (maxOptIn > staticBytes + 1024) ? (maxOptIn - staticBytes - 1024) : (48 * 1024);
			const PxU32 optInCap = AVBD_GPU_SHARED_VEL_OPTIN_MAX_BODIES * PxU32(sizeof(Dy::AvbdVelocityPair));
			const PxU32 targetOptIn = PxMin(PxU32(safeBudget), optInCap);
			if (targetOptIn > 48u * 1024u &&
				cuFuncSetAttribute(velSolveFn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(targetOptIn)) == CUDA_SUCCESS)
			{
				mVelMaxDynamicSharedBytes = targetOptIn;
			}
			else
			{
				mVelMaxDynamicSharedBytes = AVBD_GPU_SHARED_VEL_MAX_BODIES * PxU32(sizeof(Dy::AvbdVelocityPair));
			}
		}
		const PxU32 numSolverBodies = mSolverCoreDesc->numSolverBodies;
		const PxU32 sharedBytesNeeded = numSolverBodies * PxU32(sizeof(Dy::AvbdVelocityPair));
		const bool singleBlockVel = (nbDynamicBodies <= 768u && mTotalManagers <= 3072u && sharedBytesNeeded <= mVelMaxDynamicSharedBytes);
		const PxU32 useSharedVel = singleBlockVel ? 1u : 0u;
		const PxU32 velBlockDim = singleBlockVel ? AVBD_GPU_VEL_SINGLE_BLOCK_DIM : AVBD_GPU_VEL_BLOCK_DIM;
		const PxU32 sharedBytes = useSharedVel ? sharedBytesNeeded : 0u;
		const PxU32 maxVelBlocks = (nbDynamicBodies <= 4096u) ? 24u : 96u;
		const PxU32 work = PxMax(numSolverBodies, mTotalManagers);
		const PxU32 wantedBlocks = singleBlockVel ? 1u : PxClamp((work + velBlockDim - 1u) / velBlockDim, 1u, maxVelBlocks);
		PxU32 shVelFlag = useSharedVel;
		void* args[] = { &mPrepareDescd, &mSolverCoreDescd, &mSharedDescd, &shVelFlag };
		launchCoop1D(velSolveFn, velBlockDim, wantedBlocks, mVelResidentBlocks, args, "avbdGpuVelocitySolveCoopLaunch", sharedBytes);
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuVelocitySolveCoopLaunch!\n");
#endif
	}

#if AVBD_GPU_DEBUG
	CUresult syncRes = mCudaContext->streamSynchronize(mStream);
	if (syncRes != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU solve stream sync failed!\n");
#endif
}

void PxgAvbdCudaSolverCore::radixSort(const PxU32 nbPasses)
{
	CUdeviceptr solverDescd = mSolverCoreDescd;
	CUfunction radixFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RADIXSORT_SINGLEBLOCK);
	CUfunction calculateRanksFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RADIXSORT_CALCULATERANKS);

	PxU32 startBit = 0;
	for (PxU32 i = 0; i < nbPasses; ++i)
	{
		const PxU32 descIndex = (i & 1);
		CUdeviceptr rsDesc = mRadixSortDescd[descIndex];
		PxCudaKernelParam radixSortKernelParams[] =
		{
			PX_CUDA_KERNEL_PARAM(solverDescd),
			PX_CUDA_KERNEL_PARAM(rsDesc),
			PX_CUDA_KERNEL_PARAM(startBit)
		};
		CUresult resultR = mCudaContext->launchKernel(radixFunction, PxgKernelGridDim::RADIXSORT, 1, 1, PxgKernelBlockDim::RADIXSORT, 1, 1, 0, mStream, radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
		PX_ASSERT(resultR == CUDA_SUCCESS);
		resultR = mCudaContext->launchKernel(calculateRanksFunction, PxgKernelGridDim::RADIXSORT, 1, 1, PxgKernelBlockDim::RADIXSORT, 1, 1, 0, mStream, radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
		PX_UNUSED(resultR);
		PX_ASSERT(resultR == CUDA_SUCCESS);
		startBit += 4;
	}
}

void PxgAvbdCudaSolverCore::accumulatedForceThresholdStream(PxU32 maxNodes)
{
	PX_PROFILE_ZONE("AvbdGpu.AccumulatedForceThresholdStream", 0);

	PxU32 highestBit = PxHighestSetBit(maxNodes) + 1;
	PxU32 nbPasses = (highestBit + 3) / 4;
	if (nbPasses & 1)
		nbPasses++;

	CUresult result = mCudaContext->memcpyDtoDAsync(reinterpret_cast<CUdeviceptr>(mSolverCoreDesc->tmpThresholdStream), reinterpret_cast<CUdeviceptr>(mSolverCoreDesc->thresholdStream), sizeof(Dy::ThresholdStreamElement) * mTotalContactManagers, mStream);
	PX_UNUSED(result);
	PX_ASSERT(result == CUDA_SUCCESS);

	CUdeviceptr rsDescd = mRadixSortDescd[0];
	PxCudaKernelParam kernelParams0[] =
	{
		PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
		PX_CUDA_KERNEL_PARAM(rsDescd)
	};

	CUfunction kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::INITIALIZE_INPUT_AND_RANKS_B);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::INITIALIZE_INPUT_AND_RANKS, 1, 1, PxgKernelBlockDim::INITIALIZE_INPUT_AND_RANKS, 1, 1, 0, mStream, kernelParams0, sizeof(kernelParams0), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);
	radixSort(nbPasses);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::INITIALIZE_INPUT_AND_RANKS_A);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::INITIALIZE_INPUT_AND_RANKS, 1, 1, PxgKernelBlockDim::INITIALIZE_INPUT_AND_RANKS, 1, 1, 0, mStream, kernelParams0, sizeof(kernelParams0), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);
	radixSort(nbPasses);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::REORGANIZE_THRESHOLDSTREAM);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::REORGANIZE_THRESHOLDSTREAM, 1, 1, PxgKernelBlockDim::REORGANIZE_THRESHOLDSTREAM, 1, 1, 0, mStream, kernelParams0, sizeof(kernelParams0), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(mSolverCoreDescd) };

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::COMPUTE_ACCUMULATED_THRESHOLDSTREAM);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::COMPUTE_ACCUMULATED_THRESHOLDSTREAM, 1, 1, PxgKernelBlockDim::COMPUTE_ACCUMULATED_THRESHOLDSTREAM, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::OUTPUT_ACCUMULATED_THRESHOLDSTREAM);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::OUTPUT_ACCUMULATED_THRESHOLDSTREAM, 1, 1, PxgKernelBlockDim::OUTPUT_ACCUMULATED_THRESHOLDSTREAM, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::WRITEOUT_ACCUMULATEDFORCEPEROBJECT);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::WRITEOUT_ACCUMULATEDFORCEPEROBJECT, 1, 1, PxgKernelBlockDim::WRITEOUT_ACCUMULATEDFORCEPEROBJECT, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	{
		PxCudaKernelParam exceededForceKernelParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd),
		};
		kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::COMPUTE_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE);
		result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::COMPUTE_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE, 1, 1, PxgKernelBlockDim::COMPUTE_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE, 1, 1, 0, mStream, exceededForceKernelParams, sizeof(exceededForceKernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
	}

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::OUTPUT_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::OUTPUT_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE, 1, 1, PxgKernelBlockDim::OUTPUT_EXCEEDEDFORCE_THRESHOLDELEMENT_INDICE, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	result = mCudaContext->memsetD32Async(mThresholdStreamWriteIndex.getDevicePtr(), 1, (mNbPrevExceededForceElements * 2 + mPrepareDesc->numContactBatches * 32), mStream);
	PX_ASSERT(result == CUDA_SUCCESS);

	if (mNbPrevExceededForceElements > 0)
	{
		kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::SET_THRESHOLDELEMENT_MASK);
		result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::SET_THRESHOLDELEMENT_MASK, 1, 1, PxgKernelBlockDim::SET_THRESHOLDELEMENT_MASK, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
	}

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::COMPUTE_THRESHOLDELEMENT_MASK_INDICES);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::COMPUTE_THRESHOLDELEMENT_MASK_INDICES, 1, 1, PxgKernelBlockDim::COMPUTE_THRESHOLDELEMENT_MASK_INDICES, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::OUTPUT_THRESHOLDELEMENT_MASK_INDICES);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::OUTPUT_THRESHOLDELEMENT_MASK_INDICES, 1, 1, PxgKernelBlockDim::OUTPUT_THRESHOLDELEMENT_MASK_INDICES, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);

	kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CREATE_FORCECHANGE_THRESHOLDELEMENTS);
	result = mCudaContext->launchKernel(kernelFunction, PxgKernelGridDim::CREATE_FORCECHANGE_THRESHOLDELEMENTS, 1, 1, PxgKernelBlockDim::CREATE_FORCECHANGE_THRESHOLDELEMENTS, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
	PX_ASSERT(result == CUDA_SUCCESS);
}

void PxgAvbdCudaSolverCore::integrateCoreParallel(const PxU32 offset, const PxU32 nbSolverBodies)
{
	PX_PROFILE_ZONE("AvbdGpu.Integrate", 0);

	const CUfunction kernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_INTEGRATE_CORE_PARALLEL);
	CUdeviceptr islandIds = mIslandIds.getDevicePtr();
	CUdeviceptr islandStaticTouchCounts = mIslandStaticTouchCount.getDevicePtr();
	CUdeviceptr nodeInteractionCounts = mNodeInteractionCounts.getDevicePtr();

	PxCudaKernelParam kernelParams[] =
	{
		PX_CUDA_KERNEL_PARAM(offset),
		PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
		PX_CUDA_KERNEL_PARAM(mSharedDescd),
		PX_CUDA_KERNEL_PARAM(islandIds),
		PX_CUDA_KERNEL_PARAM(islandStaticTouchCounts),
		PX_CUDA_KERNEL_PARAM(nodeInteractionCounts)
	};

	const PxU32 nbBlocks = (nbSolverBodies - offset + PxgKernelBlockDim::INTEGRATE_CORE_PARALLEL - 1u) / PxgKernelBlockDim::INTEGRATE_CORE_PARALLEL;
	if (nbBlocks)
	{
		CUresult result = mCudaContext->launchKernel(kernelFunction, nbBlocks, 1, 1, PxgKernelBlockDim::INTEGRATE_CORE_PARALLEL, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU integrateCoreParallel fail to launch kernel!!\n");
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after integrateCoreParallel!\n");
#endif
	}
}

void PxgAvbdCudaSolverCore::getDataStreamBase(void*& contactStreamBase, void*& patchStreamBase, void*& forceAndIndexStreamBase)
{
	contactStreamBase = reinterpret_cast<void*>(mCompressedContacts.getDevicePtr());
	patchStreamBase = reinterpret_cast<void*>(mCompressedPatches.getDevicePtr());
	forceAndIndexStreamBase = reinterpret_cast<void*>(mForceBuffer.getDevicePtr());
}
