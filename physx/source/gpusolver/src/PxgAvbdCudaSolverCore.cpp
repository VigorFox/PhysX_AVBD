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
#include "DyIslandManager.h"
#include "DyFeatherstoneArticulation.h"
#include "cudamanager/PxCudaContext.h"
#include "PxgNarrowphaseCore.h"
#include "PxgBucket.h"
#include "PxgContactManager.h"
#include "PxgConvexConvexShape.h"
#include "PxsTransformCache.h"
#include "PxgPBDParticleSystemCore.h"
#include "PxgParticleSystemCoreKernelIndices.h"
#include "PxgAvbdSurfaceProgram.h"

#define AVBD_GPU_DEBUG 0

using namespace physx;

PxgAvbdCudaSolverCore::PxgAvbdCudaSolverCore(PxgCudaKernelWranglerManager* gpuKernelWrangler, PxCudaContextManager* cudaContextManager,
	PxgGpuContext* dynamicContext, PxgAllocatorDesc& allocDesc, const PxGpuDynamicsMemoryConfig& init,
	bool isEmbedded) :
	PxgSolverCore(gpuKernelWrangler, cudaContextManager, dynamicContext, allocDesc),
	mSurface(isEmbedded ? NULL : PX_NEW(SurfaceProgram)(*this, allocDesc)),
	mMaxRigidContactCount(init.maxRigidContactCount),
	mMaxForceBufferElems(init.maxRigidContactCount * 2u),
	mMaxAvbdRows(0),
	mMaxPatchMeta(0),
	mEdgeWarmCapacity(0),
	mNbTruePartitions(0),
	mTotalManagers(0),
	mTotalContactBatches(0),
	mMaxPositionIterations(4u),
	mNumRigidBodies(0),
	mTotalBodies(0),
	mNbActiveArticulations(0),
	mTotalArtiLinks(0),
	mTotalArticulationCapacity(0),
	mGraphResidentBlocks(PX_MAX_U32),
	mPrimalResidentBlocks(PX_MAX_U32),
	mVelResidentBlocks(PX_MAX_U32),
	mJointSetupResidentBlocks(PX_MAX_U32),
	mPairResidentBlocks(PX_MAX_U32),
	mCoupledJointResidentBlocks(PX_MAX_U32),
	mGeneralJointResidentBlocks(PX_MAX_U32),
	mEmbedPrepareResidentBlocks(PX_MAX_U32),
	mEmbedStepResidentBlocks(PX_MAX_U32),
	mEmbedVelResidentBlocks(PX_MAX_U32),
	mFsInitResidentBlocks(PX_MAX_U32),
	mFsStepResidentBlocks(PX_MAX_U32),
	mVelMaxDynamicSharedBytes(0u),
	mUnsupportedFeaturesErrorReported(false),
	mArtiPreIntegrated(false),
	mUseFeatherstoneCoupling(!isEmbedded && dynamicContext && dynamicContext->supportsReducedCoordinateArticulations()),
	mIsEmbedded(isEmbedded),
	mEmbeddedActive(false),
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
	mSoftCouplingRows(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftFemAttachRows(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingCounters(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingRowIds(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mSoftCouplingCapacity(0u),
	mSoftFemAttachCapacity(0u),
	mParticleContactRows(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mParticleRigidWrenches(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mParticleDynContactCounter(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mParticleContactCapacity(0u),
	mParticleStartEvent(NULL),
	mParticleDoneEvent(NULL),
	mPairWork(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairHistory(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairState(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairBodyJointCount(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairBodyJointIds(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairBodyGroupId(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairGroups(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairJointRows(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairPorts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairNets32(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mPairNets128(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenJointRows(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenScratch1d(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenBodyJointOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenBodyJointCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenBodyJointIds(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenActiveBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenBodyColors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenColorCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenColorRoundCounts(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenColorOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenColorCursors(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenColorBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenOverflowBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenChebyPrevP(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenChebyPrevPrevP(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenChebyPrevQ(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mGenChebyPrevPrevQ(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiLinkBase(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiActiveLinkOffsets(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiLinkOwner(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiProxies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mArtiAnyScaleBoosted(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mHistorySlots(0u),
	mPublishedSlots(0u),
	mEdgeWarmCount{ PxgTypedCudaBuffer<PxU32>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
		PxgTypedCudaBuffer<PxU32>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER) },
	mEdgeWarmClaimed(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEdgeWarmData{ PxgTypedCudaBuffer<AvbdGpuWarmEntry>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
		PxgTypedCudaBuffer<AvbdGpuWarmEntry>(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER) },
	mEmbedBodies(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEmbedJointExtra(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEmbeddedSharedDescDev(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mEmbeddedSharedDescHost(NULL),
	mFixedSolverCoreDescDev(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mFixedSharedDescDev(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mFixedPrePrepDescDev(allocDesc.deviceAlloc, PxsHeapStats::eSOLVER),
	mFsLoopGraphExec(NULL),
	mFsLoopGraphValid(false),
	mUnifiedNodalGraphExec(NULL),
	mUnifiedNodalGraphValid(false),
	mUnifiedNodalGraphCaptures(0u),
	mSharedDesc(NULL)
{
	PxMemZero(&mFsLoopGraphKey, sizeof(mFsLoopGraphKey));
	PxMemZero(&mUnifiedNodalGraphKey, sizeof(mUnifiedNodalGraphKey));
	mCudaContextManager->acquireContext();

	if (!mIsEmbedded)
	{
		mCompressedContacts.allocate(init.maxRigidContactCount * sizeof(PxContact), PX_FL);
		mCompressedPatches.allocate(init.maxRigidPatchCount * sizeof(PxContactPatch), PX_FL);
		mForceBuffer.allocate(mMaxForceBufferElems * sizeof(PxReal), PX_FL);
		mFixedSolverCoreDescDev.allocate(sizeof(PxgSolverCoreDesc), PX_FL);
		mFixedSharedDescDev.allocate(sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), PX_FL);
		mFixedPrePrepDescDev.allocate(sizeof(PxgPrePrepDesc), PX_FL);
		// AVBD correlates material history via mEdgeWarmData; skip legacy mFrictionPatches allocation.
	}
	else
	{
		mEmbeddedSharedDescDev.allocate(sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), PX_FL);
		mEmbeddedSharedDescHost = PX_PINNED_MEMORY_ALLOC(PxgSolverSharedDesc<IterativeSolveDataAvbd>, *mCudaContextManager, 1);
	}

	// Fixed-size cooperative scratch buffers.
	mAvbdBlockSums.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COOP_BLOCKS, PX_FL);
	mAvbdBlockContactCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COOP_BLOCKS, PX_FL);
	mAvbdColorCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLORS, PX_FL);
	mAvbdColorRoundCounts.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLOR_ROUNDS, PX_FL);
	mAvbdColorOffsets.allocate(sizeof(PxU32) * (AVBD_GPU_MAX_COLORS + 1u), PX_FL);
	mAvbdColorCursors.allocate(sizeof(PxU32) * AVBD_GPU_MAX_COLORS, PX_FL);
	mAvbdCounters.allocate(sizeof(AvbdGpuCounters), PX_FL);
	mPairState.allocate(sizeof(nativeJoint::DeviceState), PX_FL);

	mCudaContextManager->releaseContext();
}

PxgAvbdCudaSolverCore::~PxgAvbdCudaSolverCore()
{
	if (mEmbeddedSharedDescHost || mFsLoopGraphExec || mUnifiedNodalGraphExec || mSurface)
	{
		mCudaContextManager->acquireContext();
		releaseFsLoopGraph();
		if (mSurface)
		{
			mSurface->release();
			PX_DELETE(mSurface);
			mSurface = NULL;
		}
		if (mEmbeddedSharedDescHost)
		{
			PX_PINNED_MEMORY_FREE(*mCudaContextManager, mEmbeddedSharedDescHost);
			mEmbeddedSharedDescHost = NULL;
		}
		mCudaContextManager->releaseContext();
	}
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
	mCudaContext->eventCreate(&mParticleStartEvent, CU_EVENT_DISABLE_TIMING);
	mCudaContext->eventCreate(&mParticleDoneEvent, CU_EVENT_DISABLE_TIMING);

	mGpuContext->getArticulationCore()->setSolverStream(mStream);

	// The ordinary API reads back the padded force ranges; keep them initialized.
	mCudaContext->memsetD32Async(mForceBuffer.getDevicePtr(), 0, mMaxForceBufferElems, mStream);

	mEventMapped = PX_PINNED_MEMORY_ALLOC_FLAGS(PxU32, *mCudaContextManager, 2, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP);
	CUdeviceptr report = 0;
	if (mEventMapped && mCudaContext->memHostGetDevicePointer(&report, mEventMapped, 0) == CUDA_SUCCESS)
	{
		mEventMapped[0] = 0u;
		mEventMapped[1] = 0u;
		mPairs.status = reinterpret_cast<volatile PxU32*>(report) + 1;
	}
	else
	{
		PxGetFoundation().error(PxErrorCode::eOUT_OF_MEMORY, PX_FL, "PxgAvbdCudaSolverCore: failed to allocate pinned event");
		mCudaContext->setAbortMode(true);
	}
}

void PxgAvbdCudaSolverCore::releaseFsLoopGraph()
{
	if (mFsLoopGraphExec)
	{
		cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(mFsLoopGraphExec));
		mFsLoopGraphExec = NULL;
	}
	mFsLoopGraphValid = false;
	if (mUnifiedNodalGraphExec)
	{
		cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(mUnifiedNodalGraphExec));
		mUnifiedNodalGraphExec = NULL;
	}
	mUnifiedNodalGraphValid = false;
}

void PxgAvbdCudaSolverCore::releaseStreams()
{
	releaseFsLoopGraph();
	if (mSurface)
	{
		mSurface->release();
		PX_DELETE(mSurface);
		mSurface = NULL;
	}
	if (mStream)
	{
		mCudaContext->streamDestroy(mStream);
		mStream = NULL;
	}
	if (mStream2)
	{
		mCudaContext->streamDestroy(mStream2);
		mStream2 = NULL;
	}
	if (mEventDmaBack)
	{
		mCudaContext->eventDestroy(mEventDmaBack);
		mEventDmaBack = NULL;
	}
	if (mIntegrateEvent)
	{
		mCudaContext->eventDestroy(mIntegrateEvent);
		mIntegrateEvent = NULL;
	}
	if (mParticleStartEvent)
	{
		mCudaContext->eventDestroy(mParticleStartEvent);
		mParticleStartEvent = NULL;
	}
	if (mParticleDoneEvent)
	{
		mCudaContext->eventDestroy(mParticleDoneEvent);
		mParticleDoneEvent = NULL;
	}
	if (mEventMapped)
	{
		PX_PINNED_MEMORY_FREE(*mCudaContextManager, mEventMapped);
		mEventMapped = NULL;
	}
	mPairs.status = NULL;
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
	mEdgeWarmCount[0].allocateCopyOldDataZeroNewAsync(newCap * sizeof(PxU32), mCudaContext, mStream, PX_FL);
	mEdgeWarmCount[1].allocateCopyOldDataZeroNewAsync(newCap * sizeof(PxU32), mCudaContext, mStream, PX_FL);
	mEdgeWarmData[0].allocateCopyOldDataZeroNewAsync(size_t(newCap) * AVBD_GPU_MAX_WARM_PER_EDGE * sizeof(AvbdGpuWarmEntry), mCudaContext, mStream, PX_FL);
	mEdgeWarmData[1].allocateCopyOldDataZeroNewAsync(size_t(newCap) * AVBD_GPU_MAX_WARM_PER_EDGE * sizeof(AvbdGpuWarmEntry), mCudaContext, mStream, PX_FL);
	mEdgeWarmClaimed.allocate(newCap * sizeof(PxU32), PX_FL);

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

	const PxU32 err = physx::PxgLaunchCooperative1D(*mCudaContextManager, fn, mStream, blockDim, wantedBlocks, cachedResidentBlocks, args);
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

	iterativeData.artiCoreDesc = mGpuContext->getArticulationCore()
		? reinterpret_cast<PxgArticulationCoreDesc*>(mGpuContext->getArticulationCore()->getArticulationCoreDescd())
		: NULL;
	iterativeData.artiLinkBase = mTotalArticulationCapacity ? reinterpret_cast<PxU32*>(mArtiLinkBase.getDevicePtr()) : NULL;
	iterativeData.artiActiveLinkOffsets = mNbActiveArticulations ? reinterpret_cast<PxU32*>(mArtiActiveLinkOffsets.getDevicePtr()) : NULL;
	iterativeData.artiLinkOwner = mTotalArtiLinks ? reinterpret_cast<PxU32*>(mArtiLinkOwner.getDevicePtr()) : NULL;
	iterativeData.artiProxies = (mUseFeatherstoneCoupling && mTotalArtiLinks) ? reinterpret_cast<AvbdGpuArtiProxy*>(mArtiProxies.getDevicePtr()) : NULL;
	iterativeData.artiAnyScaleBoosted = mUseFeatherstoneCoupling ? reinterpret_cast<PxU32*>(mArtiAnyScaleBoosted.getDevicePtr()) : NULL;
	iterativeData.useFeatherstoneCoupling = mUseFeatherstoneCoupling ? 1u : 0u;
	iterativeData.numRigidBodies = mNumRigidBodies;
	iterativeData.totalBodies = mTotalBodies;
	iterativeData.nbActiveArticulations = mNbActiveArticulations;
	iterativeData.totalArtiLinks = mTotalArtiLinks;
	iterativeData.totalArticulationCapacity = mTotalArticulationCapacity;
	// Reserved slots kept zeroed to preserve IterativeSolveDataAvbd byte offsets for slang-gpu ABI compatibility.
	iterativeData.totalRigidContactBatches = 0u;
	iterativeData.totalArtiContactBatches = 0u;

	iterativeData.maxRows = mMaxAvbdRows;
	iterativeData.maxEdgeWarm = mEdgeWarmCapacity;
	iterativeData.maxForceBufferElems = mMaxForceBufferElems;
	iterativeData.maxPatchMeta = mMaxPatchMeta;
	iterativeData.bodyOffset = 1u + mGpuContext->mKinematicCount;
	iterativeData.nbTruePartitions = mNbTruePartitions;
	iterativeData.totalContactBatches = mTotalContactBatches;
	iterativeData.maxPositionIterations = mMaxPositionIterations;
	const PxReal safeLengthScale = PxMax(lengthScale, 1.0e-6f);
	iterativeData.beta = AVBD_GPU_BETA / safeLengthScale;
	iterativeData.bounceThreshold = cData.bounceThresholdF32;
	iterativeData.lengthScale = safeLengthScale;

	iterativeData.softCouplingRows = NULL;
	iterativeData.softFemAttachRows = NULL;
	iterativeData.softCouplingCounters = NULL;
	iterativeData.softCouplingCounts = NULL;
	iterativeData.softCouplingOffsets = NULL;
	iterativeData.softCouplingCursors = NULL;
	iterativeData.softCouplingRowIds = NULL;
	iterativeData.softCouplingCapacity = 0u;
	iterativeData.softFemAttachCapacity = 0u;
	iterativeData.particleContactRows = NULL;
	iterativeData.particleRigidWrenches = NULL;
	iterativeData.particleContactCount = NULL;
	iterativeData.particleDynContactCounter = NULL;
	iterativeData.particleContactCapacity = 0u;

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
	mPairs.dense = (mGpuContext->mJointInput == PxgGpuContext::eDENSE_SLOTS) ? 1u : 0u;
	if (mGpuContext->mRigidJointDataChanged)
		++mPairs.revision;
	mPairs.nodes = nbNodes;
	mPairs.edges = PxMin(PxMin(constantDataCount, npIndexArraySize), partitionIndexDataCount);
	mPairs.writebacks = totalNumJoints;
	if (totalNumJoints > mPublishedSlots)
	{
		mConstraintWriteBackBuffer.allocateCopyOldDataZeroNewAsync(sizeof(PxgConstraintWriteback) * totalNumJoints, mCudaContext, mStream, PX_FL);
		mPublishedSlots = totalNumJoints;
	}

	mForceThresholdStream.allocate(sizeof(Dy::ThresholdStreamElement) * totalContactManagers, PX_FL);
	mTmpForceThresholdStream.allocate(sizeof(Dy::ThresholdStreamElement) * totalContactManagers, PX_FL);

	if (!mPairs.dense)
	{
		mPartitionIndexData.allocate(sizeof(PartitionIndexData) * partitionIndexDataCount, PX_FL);
		mPartitionNodeData.allocate(sizeof(PartitionNodeData) * partitionIndexDataCount, PX_FL);
		mSolverConstantData.allocate(sizeof(PxgSolverConstraintManagerConstants) * constantDataCount, PX_FL);
		mPartitionStartBatchIndices.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
		mPartitionArticulationStartBatchIndices.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
		mPartitionJointBatchCounts.allocate(sizeof(PxU32) * nbPartitions, PX_FL);
		mPartitionArtiJointBatchCounts.allocate(sizeof(PxU32) * nbPartitions, PX_FL);

		mNpIndexArray.allocate(sizeof(PxU32) * npIndexArraySize, PX_FL);
	}

	mIslandIds.allocate(nbNodes * sizeof(PxU32), PX_FL);
	mIslandStaticTouchCount.allocate(nbIslands * sizeof(PxU32), PX_FL);
	allocateNodeInteractionCounts(nbNodes);

	ensureEdgeWarmCapacity(mPairs.dense ? 1u : mGpuContext->mTotalEdges);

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

	if (!mPairs.dense)
	{
		mCudaContext->memcpyHtoDAsync(mPartitionIndexData.getDevicePtr(), partitionIndexData, sizeof(PartitionIndexData) * partitionIndexDataCount, mStream);
		mCudaContext->memcpyHtoDAsync(mPartitionNodeData.getDevicePtr(), partitionNodeData, sizeof(PartitionNodeData) * partitionIndexDataCount, mStream);
		mCudaContext->memcpyHtoDAsync(mSolverConstantData.getDevicePtr(), constantData, sizeof(PxgSolverConstraintManagerConstants) * constantDataCount, mStream);
		mCudaContext->memcpyHtoDAsync(mPartitionStartBatchIndices.getDevicePtr(), partitionConstraintBatchStartIndices, sizeof(PxU32) * nbPartitions, mStream);
		mCudaContext->memcpyHtoDAsync(mPartitionArticulationStartBatchIndices.getDevicePtr(), partitionArticConstraintBatchStartIndices, sizeof(PxU32) * nbPartitions, mStream);
		mCudaContext->memcpyHtoDAsync(mPartitionJointBatchCounts.getDevicePtr(), partitionJointBatchCounts, sizeof(PxU32) * nbPartitions, mStream);
		mCudaContext->memcpyHtoDAsync(mPartitionArtiJointBatchCounts.getDevicePtr(), partitionArtiJointBatchCounts, sizeof(PxU32) * nbPartitions, mStream);
		mCudaContext->memcpyHtoDAsync(mNpIndexArray.getDevicePtr(), npIndexArray, npIndexArraySize * sizeof(PxU32), mStream);
	}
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
	const PxU32 numActiveActiculations, const PxU32 maxArticulationLinks)
{
	allocateSolverBodyBuffersCommon(numSolverBodies, islandNodeIndices);

	if (mUseFeatherstoneCoupling && numActiveActiculations > 0u && maxArticulationLinks > 0u)
		mOutArtiVelocityPool.allocate(sizeof(float4) * numActiveActiculations * maxArticulationLinks * 2u, PX_FL);

	const PxU32 rigidBodies = PxMax(1u, PxMax(numSolverBodies, mGpuContext->mSolverBodyPool.size()));
	const PxU32 artiLinksUpper = numActiveActiculations * maxArticulationLinks;
	const PxU32 solverBodies = rigidBodies + artiLinksUpper;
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
	mSoftCouplingCounts.allocate(sizeof(PxU32) * solverBodies, PX_FL);
	mSoftCouplingOffsets.allocate(sizeof(PxU32) * (solverBodies + 1u), PX_FL);
	mSoftCouplingCursors.allocate(sizeof(PxU32) * solverBodies, PX_FL);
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

void PxgAvbdCudaSolverCore::prepareArticulationBinding(const PxgBodySimManager& bodySimManager,
	PxU32 numSolverBodies, PxU32 nbArticulations)
{
	// Build compacted active articulation link maps for the unified AVBD body table (Featherstone RC coupling).
	mArtiPreIntegrated = false;
	mNumRigidBodies = numSolverBodies;
	mNbActiveArticulations = nbArticulations;
	mTotalArticulationCapacity = bodySimManager.mTotalNumArticulations;
	mHostArtiActiveLinkOffsets.forceSize_Unsafe(0);
	mHostArtiLinkOwner.forceSize_Unsafe(0);
	if (nbArticulations > 0u)
	{
		const IG::IslandSim& sim = mGpuContext->getIslandManager().getAccurateIslandSim();
		const PxU32 artiStart = mGpuContext->mArticulationStartIndex;
		mHostArtiActiveLinkOffsets.reserve(nbArticulations + 1u);
		PxU32 linkCursor = 0u;
		for (PxU32 a = 0u; a < nbArticulations; ++a)
		{
			mHostArtiActiveLinkOffsets.pushBack(linkCursor);
			const PxNodeIndex nodeIdx = mGpuContext->mActiveNodeIndex[artiStart + a];
			const Dy::FeatherstoneArticulation* artic = getArticulationFromIG(sim, nodeIdx);
			const PxU32 nLinks = artic ? artic->getArticulationData().getLinkCount() : 0u;
			for (PxU32 l = 0u; l < nLinks; ++l)
			{
				const PxU32 packed = (a << 16) | (l & 0xFFFFu);
				mHostArtiLinkOwner.pushBack(packed);
			}
			linkCursor += nLinks;
		}
		mHostArtiActiveLinkOffsets.pushBack(linkCursor);
	}
	mTotalArtiLinks = mHostArtiLinkOwner.size();
	mTotalBodies = numSolverBodies + mTotalArtiLinks;

	if (mTotalArticulationCapacity > 0u)
	{
		mArtiLinkBase.allocate(mTotalArticulationCapacity * sizeof(PxU32), PX_FL);
		mCudaContext->memsetD32Async(mArtiLinkBase.getDevicePtr(), 0xFFFFFFFFu, mTotalArticulationCapacity, mStream);
	}
	if (nbArticulations > 0u)
	{
		mArtiActiveLinkOffsets.allocate((nbArticulations + 1u) * sizeof(PxU32), PX_FL);
		mCudaContext->memcpyHtoDAsync(mArtiActiveLinkOffsets.getDevicePtr(), mHostArtiActiveLinkOffsets.begin(),
			(nbArticulations + 1u) * sizeof(PxU32), mStream);
	}
	if (mTotalArtiLinks > 0u)
	{
		mArtiLinkOwner.allocate(mTotalArtiLinks * sizeof(PxU32), PX_FL);
		mCudaContext->memcpyHtoDAsync(mArtiLinkOwner.getDevicePtr(), mHostArtiLinkOwner.begin(),
			mTotalArtiLinks * sizeof(PxU32), mStream);
		if (mUseFeatherstoneCoupling)
		{
			mArtiProxies.allocate(mTotalArtiLinks * sizeof(AvbdGpuArtiProxy), PX_FL);
			mArtiAnyScaleBoosted.allocate(sizeof(PxU32), PX_FL);
		}
	}
}

void PxgAvbdCudaSolverCore::bindGeneralJointDeviceBuffers(PxU32 safeJoints, PxU32 safeBodies, PxU32 maxGenRefs)
{
	mPairWork.allocate(safeJoints * sizeof(nativeJoint::Work), PX_FL);
	mPairBodyJointCount.allocate(safeBodies * sizeof(PxU32), PX_FL);
	mGenJointRows.allocate(safeJoints * sizeof(nativeJoint::GeneralJointRows), PX_FL);
	mGenScratch1d.allocate(safeJoints * nativeJoint::kMaxGenRowsPerJoint * sizeof(Px1DConstraint), PX_FL);
	mGenBodyJointOffsets.allocate((safeBodies + 1u) * sizeof(PxU32), PX_FL);
	mGenBodyJointCursors.allocate(safeBodies * sizeof(PxU32), PX_FL);
	mGenBodyJointIds.allocate(maxGenRefs * sizeof(PxU32), PX_FL);
	mGenActiveBodies.allocate(safeBodies * sizeof(PxU32), PX_FL);
	mGenBodyColors.allocate(safeBodies * sizeof(PxU32), PX_FL);
	mGenColorCounts.allocate(nativeJoint::kMaxGenColors * sizeof(PxU32), PX_FL);
	mGenColorRoundCounts.allocate(nativeJoint::kMaxGenColorRounds * sizeof(PxU32), PX_FL);
	mGenColorOffsets.allocate((nativeJoint::kMaxGenColors + 1u) * sizeof(PxU32), PX_FL);
	mGenColorCursors.allocate(nativeJoint::kMaxGenColors * sizeof(PxU32), PX_FL);
	mGenColorBodies.allocate(safeBodies * sizeof(PxU32), PX_FL);
	mGenOverflowBodies.allocate(safeBodies * sizeof(PxU32), PX_FL);

	mPairs.work = reinterpret_cast<nativeJoint::Work*>(mPairWork.getDevicePtr());
	mPairs.bodyJointCount = reinterpret_cast<PxU32*>(mPairBodyJointCount.getDevicePtr());
	mPairs.genRows = reinterpret_cast<nativeJoint::GeneralJointRows*>(mGenJointRows.getDevicePtr());
	mPairs.genScratch1d = reinterpret_cast<Px1DConstraint*>(mGenScratch1d.getDevicePtr());
	mPairs.genBodyJointOffsets = reinterpret_cast<PxU32*>(mGenBodyJointOffsets.getDevicePtr());
	mPairs.genBodyJointCursors = reinterpret_cast<PxU32*>(mGenBodyJointCursors.getDevicePtr());
	mPairs.genBodyJointIds = reinterpret_cast<PxU32*>(mGenBodyJointIds.getDevicePtr());
	mPairs.genActiveBodies = reinterpret_cast<PxU32*>(mGenActiveBodies.getDevicePtr());
	mPairs.genBodyColors = reinterpret_cast<PxU32*>(mGenBodyColors.getDevicePtr());
	mPairs.genColorCounts = reinterpret_cast<PxU32*>(mGenColorCounts.getDevicePtr());
	mPairs.genColorRoundCounts = reinterpret_cast<PxU32*>(mGenColorRoundCounts.getDevicePtr());
	mPairs.genColorOffsets = reinterpret_cast<PxU32*>(mGenColorOffsets.getDevicePtr());
	mPairs.genColorCursors = reinterpret_cast<PxU32*>(mGenColorCursors.getDevicePtr());
	mPairs.genColorBodies = reinterpret_cast<PxU32*>(mGenColorBodies.getDevicePtr());
	mPairs.genOverflowBodies = reinterpret_cast<PxU32*>(mGenOverflowBodies.getDevicePtr());
	mPairs.maxGenJointRefs = maxGenRefs;
}

void PxgAvbdCudaSolverCore::bindSoftCouplingBuffers(PxU32 rowCapacity, PxU32 femAttachCapacity)
{
	if (!mSharedDesc)
		return;
	const PxU32 needRows = PxMax(256u, rowCapacity);
	if (needRows > mSoftCouplingCapacity)
	{
		const PxU32 newCap = PxMax(needRows, mSoftCouplingCapacity * 2u);
		mSoftCouplingRows.allocate(size_t(newCap) * sizeof(AvbdGpuCouplingRow), PX_FL);
		mSoftCouplingRowIds.allocate(size_t(newCap) * sizeof(PxU32), PX_FL);
		mSoftCouplingCapacity = newCap;
	}
	const PxU32 needFem = PxMax(16u, femAttachCapacity);
	if (needFem > mSoftFemAttachCapacity)
	{
		const PxU32 newCap = PxMax(needFem, mSoftFemAttachCapacity * 2u);
		mSoftFemAttachRows.allocate(size_t(newCap) * sizeof(AvbdGpuFemAttachRow), PX_FL);
		mSoftFemAttachCapacity = newCap;
	}
	if (!mSoftCouplingCounters.getDevicePtr())
		mSoftCouplingCounters.allocate(sizeof(AvbdCouplingCounters), PX_FL);

	const PxU32 safeBodies = PxMax(1u, mTotalBodies);
	if (mSoftCouplingCounts.getSize() < size_t(safeBodies) * sizeof(PxU32))
	{
		mSoftCouplingCounts.allocate(size_t(safeBodies) * sizeof(PxU32), PX_FL);
		mSoftCouplingOffsets.allocate(size_t(safeBodies + 1u) * sizeof(PxU32), PX_FL);
		mSoftCouplingCursors.allocate(size_t(safeBodies) * sizeof(PxU32), PX_FL);
	}

	IterativeSolveDataAvbd& iter = mSharedDesc->iterativeData;
	iter.softCouplingRows = reinterpret_cast<AvbdGpuCouplingRow*>(mSoftCouplingRows.getDevicePtr());
	iter.softFemAttachRows = reinterpret_cast<AvbdGpuFemAttachRow*>(mSoftFemAttachRows.getDevicePtr());
	iter.softCouplingCounters = reinterpret_cast<AvbdCouplingCounters*>(mSoftCouplingCounters.getDevicePtr());
	iter.softCouplingCounts = reinterpret_cast<PxU32*>(mSoftCouplingCounts.getDevicePtr());
	iter.softCouplingOffsets = reinterpret_cast<PxU32*>(mSoftCouplingOffsets.getDevicePtr());
	iter.softCouplingCursors = reinterpret_cast<PxU32*>(mSoftCouplingCursors.getDevicePtr());
	iter.softCouplingRowIds = reinterpret_cast<PxU32*>(mSoftCouplingRowIds.getDevicePtr());
	iter.softCouplingCapacity = mSoftCouplingCapacity;
	iter.softFemAttachCapacity = mSoftFemAttachCapacity;

	mCudaContext->memcpyHtoDAsync(mSharedDescd, mSharedDesc, sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), mStream);
}

void PxgAvbdCudaSolverCore::bindParticleCouplingBuffers(PxU32 contactCapacity, CUdeviceptr contactCountDevPtr)
{
	const PxU32 needContacts = PxMax(256u, contactCapacity);
	if (needContacts > mParticleContactCapacity)
	{
		const PxU32 newCap = PxMax(needContacts, mParticleContactCapacity * 2u);
		mParticleContactRows.allocate(size_t(newCap) * sizeof(AvbdGpuParticleContactRow), PX_FL);
		mParticleContactCapacity = newCap;
	}
	const PxU32 safeBodies = PxMax(1u, mTotalBodies);
	if (mParticleRigidWrenches.getSize() < size_t(safeBodies) * sizeof(AvbdGpuParticleRigidWrench))
		mParticleRigidWrenches.allocate(size_t(safeBodies) * sizeof(AvbdGpuParticleRigidWrench), PX_FL);
	if (!mParticleDynContactCounter.getDevicePtr())
		mParticleDynContactCounter.allocate(sizeof(PxU32), PX_FL);

	IterativeSolveDataAvbd& iter = mSharedDesc->iterativeData;
	iter.particleContactRows = reinterpret_cast<AvbdGpuParticleContactRow*>(mParticleContactRows.getDevicePtr());
	iter.particleRigidWrenches = reinterpret_cast<AvbdGpuParticleRigidWrench*>(mParticleRigidWrenches.getDevicePtr());
	iter.particleContactCount = reinterpret_cast<PxU32*>(contactCountDevPtr);
	iter.particleDynContactCounter = reinterpret_cast<PxU32*>(mParticleDynContactCounter.getDevicePtr());
	iter.particleContactCapacity = mParticleContactCapacity;

	mCudaContext->memcpyHtoDAsync(mSharedDescd, mSharedDesc, sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), mStream);
}

void PxgAvbdCudaSolverCore::ensureNativeJointDeviceBuffers(const PxgConstraintPrePrepData& data,
	const PxgPartitionData& pData, PxU32 nbArticulations, bool hasUnsupportedConstraints, bool hasActiveDeformables)
{
	const PxU32 rigidJointCount = pData.numTotalConstraints + pData.numTotalStaticConstraints;
	const PxU32 artiExtJointCount = pData.numTotalArtiConstraints + pData.numTotalArtiStaticConstraints + pData.numTotalArtiSelfConstraints;
	mPairs.rigidJointCount = rigidJointCount;
	mPairs.staticCount = pData.numTotalStaticConstraints;
	mPairs.artiExtJointCount = artiExtJointCount;
	mPairs.artiIntJointCount = 0u;
	mPairs.count = rigidJointCount + artiExtJointCount;
	mPairs.totalRigidJoints = data.nbTotalRigidJoints;
	mPairs.totalArtiJoints = data.nbTotalArtiJoints;
	mPairs.maxArtiLinks = 1u;
	mPairs.totalArtiHistorySlots = 0u;
	mPairs.artiHistory = NULL;
	mPairs.artiJointOwner = NULL;
	mPairs.unsupported = PxU32(hasUnsupportedConstraints);

	const PxU32 totalD6History = data.nbGpuRigidJoints + data.nbGpuArtiJoints;
	if (totalD6History > mHistorySlots)
	{
		mPairHistory.allocateCopyOldDataZeroNewAsync(totalD6History * sizeof(nativeJoint::History), mCudaContext, mStream, PX_FL);
		mHistorySlots = totalD6History;
	}
	const PxU32 totalManagersPreview = pData.numTotalContacts + pData.numTotalStaticContacts +
		pData.numTotalArtiContacts + pData.numTotalArtiStaticContacts + pData.numTotalArtiSelfContacts;
	mPairs.state = reinterpret_cast<nativeJoint::DeviceState*>(mPairState.getDevicePtr());

	if (mPairs.count > 0u || nbArticulations > 0u || hasActiveDeformables)
	{
		const PxU32 safeCount = PxMax(1u, mPairs.count);
		const PxU32 safeBodies = PxMax(1u, mTotalBodies);
		const PxU32 maxGroups = PxMax(1u, PxMin(safeBodies, safeCount * 2u + totalManagersPreview * 2u));
		const PxU32 maxGenRefs = PxMax(1u, safeCount * 2u);

		bindGeneralJointDeviceBuffers(safeCount, safeBodies, maxGenRefs);

		mPairBodyJointIds.allocate(safeBodies * nativeJoint::kMaxJointsPerGroup * sizeof(PxU32), PX_FL);
		mPairBodyGroupId.allocate(safeBodies * sizeof(PxU32), PX_FL);
		mPairGroups.allocate(maxGroups * sizeof(nativeJoint::CoupledGroup), PX_FL);
		mPairJointRows.allocate(safeCount * sizeof(nativeJoint::CoupledJointRows), PX_FL);
		mGenChebyPrevP.allocate(safeBodies * sizeof(PxVec3), PX_FL);
		mGenChebyPrevPrevP.allocate(safeBodies * sizeof(PxVec3), PX_FL);
		mGenChebyPrevQ.allocate(safeBodies * sizeof(PxQuat), PX_FL);
		mGenChebyPrevPrevQ.allocate(safeBodies * sizeof(PxQuat), PX_FL);

		mPairs.history = reinterpret_cast<nativeJoint::History*>(mPairHistory.getDevicePtr());
		mPairs.bodyJointIds = reinterpret_cast<PxU32*>(mPairBodyJointIds.getDevicePtr());
		mPairs.bodyGroupId = reinterpret_cast<PxU32*>(mPairBodyGroupId.getDevicePtr());
		mPairs.groups = reinterpret_cast<nativeJoint::CoupledGroup*>(mPairGroups.getDevicePtr());
		mPairs.jointRows = reinterpret_cast<nativeJoint::CoupledJointRows*>(mPairJointRows.getDevicePtr());
		mPairs.genChebyPrevP = reinterpret_cast<PxVec3*>(mGenChebyPrevP.getDevicePtr());
		mPairs.genChebyPrevPrevP = reinterpret_cast<PxVec3*>(mGenChebyPrevPrevP.getDevicePtr());
		mPairs.genChebyPrevQ = reinterpret_cast<PxQuat*>(mGenChebyPrevQ.getDevicePtr());
		mPairs.genChebyPrevPrevQ = reinterpret_cast<PxQuat*>(mGenChebyPrevPrevQ.getDevicePtr());
		mPairs.maxGroups = maxGroups;

		if (totalManagersPreview > 0u)
		{
			const PxU32 maxPorts = maxGroups;
			const PxU32 maxNets32 = PxMax(1u, PxMin(mPairs.count, totalManagersPreview));
			const PxU32 maxNets128 = PxMax(1u, (totalManagersPreview + 31u) / 32u);
			mPairPorts.allocate(maxPorts * sizeof(Dy::jointLane::PortResponse<4>), PX_FL);
			mPairNets32.allocate(maxNets32 * sizeof(nativeJoint::CoupledNet<32>), PX_FL);
			mPairNets128.allocate(maxNets128 * sizeof(nativeJoint::CoupledNet<128>), PX_FL);
			mPairs.ports = reinterpret_cast<Dy::jointLane::PortResponse<4>*>(mPairPorts.getDevicePtr());
			mPairs.nets32 = reinterpret_cast<nativeJoint::CoupledNet<32>*>(mPairNets32.getDevicePtr());
			mPairs.nets128 = reinterpret_cast<nativeJoint::CoupledNet<128>*>(mPairNets128.getDevicePtr());
			mPairs.maxPorts = maxPorts;
			mPairs.maxNets32 = maxNets32;
			mPairs.maxNets128 = maxNets128;
		}
		else
		{
			mPairs.ports = NULL;
			mPairs.nets32 = NULL;
			mPairs.nets128 = NULL;
			mPairs.maxPorts = 0u;
			mPairs.maxNets32 = 0u;
			mPairs.maxNets128 = 0u;
		}
	}
	else
	{
		mPairs.work = NULL;
		mPairs.bodyJointCount = NULL;
		mPairs.bodyJointIds = NULL;
		mPairs.bodyGroupId = NULL;
		mPairs.groups = NULL;
		mPairs.jointRows = NULL;
		mPairs.genRows = NULL;
		mPairs.genScratch1d = NULL;
		mPairs.genBodyJointOffsets = NULL;
		mPairs.genBodyJointCursors = NULL;
		mPairs.genBodyJointIds = NULL;
		mPairs.genActiveBodies = NULL;
		mPairs.genBodyColors = NULL;
		mPairs.genColorCounts = NULL;
		mPairs.genColorRoundCounts = NULL;
		mPairs.genColorOffsets = NULL;
		mPairs.genColorCursors = NULL;
		mPairs.genColorBodies = NULL;
		mPairs.genOverflowBodies = NULL;
		mPairs.genChebyPrevP = NULL;
		mPairs.genChebyPrevPrevP = NULL;
		mPairs.genChebyPrevQ = NULL;
		mPairs.genChebyPrevPrevQ = NULL;
		mPairs.ports = NULL;
		mPairs.nets32 = NULL;
		mPairs.nets128 = NULL;
		mPairs.maxGroups = 0u;
		mPairs.maxPorts = 0u;
		mPairs.maxNets32 = 0u;
		mPairs.maxNets128 = 0u;
		mPairs.maxGenJointRefs = 0u;
	}
}

void PxgAvbdCudaSolverCore::uploadTruePartitionBatchOffsets(PxU32 numDynamicContactBatches)
{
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
	PX_UNUSED(numDynamicContactBatches);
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
}

void PxgAvbdCudaSolverCore::gpuMemDMAUp(PxgPinnedHostLinearMemoryAllocator& hostAllocator,
	const PxgConstraintPrePrepData& data,
	const PxU32 numSolverBodies, PxgConstraintBatchHeader* constraintBatchHeaders,
	PxgIslandContext* islandContextPool, const PxU32 numIslands, const PxgPartitionData& pData,
	const PxU32 numConstraintBatchHeader, const PxU32 numStaticConstraintBatchHeader,
	const PxU32 numArticConstraintBatchHeader,
	const PxU32 numArtiStaticConstraintBatchHeader, const PxU32 numArtiSelfConstraintBatchHeader, const PxgConstantData& cData,
	const PxU32 numContactBlockes, const PxU32 /*numFrictionBlockes*/,
	const PxU32 numArtiContactBlocks, const PxU32 /*numArtiFrictionBlocks*/,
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

	// Nodal eligibility is checked when the native NP stream is bound.
	PxgBodySimManager& bodySimManager = mGpuContext->getSimulationController()->getBodySimManager();
	const bool hasUnsupportedConstraints = false;
	const bool hasActiveParticles = bodySimManager.mActivePBDParticleSystems.size() > 0;
	const bool hasActiveDeformables = bodySimManager.mActiveFEMCloths.size() > 0 || bodySimManager.mActiveSoftbodies.size() > 0 || hasActiveParticles;

	prepareArticulationBinding(bodySimManager, numSolverBodies, nbArticulations);
	ensureNativeJointDeviceBuffers(data, pData, nbArticulations, hasUnsupportedConstraints, hasActiveDeformables);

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
	mTotalContactBatches = totalContactBatches;
	PxU32 maxPosIters = 4u;
	for (PxU32 i = 0u; i < numIslands; ++i)
		maxPosIters = PxMax(maxPosIters, PxU32(PxMax(1, islandContextPool[i].mNumPositionIterations)));
	if (hasActiveParticles)
	{
		PxgPBDParticleSystemCore* particleCore = static_cast<PxgPBDParticleSystemCore*>(mGpuContext->mGpuPBDParticleSystemCore);
		if (particleCore)
		{
			PxI32 pPosIters = 1, pVelIters = 1;
			particleCore->getMaxIterationCount(bodySimManager, pPosIters, pVelIters);
			maxPosIters = PxMax(maxPosIters, PxU32(PxMax(1, pPosIters)));
		}
	}
	mMaxPositionIterations = maxPosIters;

	uploadTruePartitionBatchOffsets(numDynamicContactBatches);

	mBlockConstraintBatches.allocate(sizeof(PxgBlockConstraintBatch) * (totalContactBatches + totalNum1DConstraintBatches), PX_FL);

	mIslandContextPool = dataBufferd + (reinterpret_cast<PxU8*>(islandContextPool) - hostAllocator.mStart);
	mSolverCoreDescd = mFixedSolverCoreDescDev.getDevicePtr();
	mSharedDescd = mFixedSharedDescDev.getDevicePtr();
	mPrepareDescd = dataBufferd + (reinterpret_cast<PxU8*>(mPrepareDesc) - hostAllocator.mStart);
	mPrePrepDescd = mFixedPrePrepDescDev.getDevicePtr();
	mRadixSortDescd[0] = dataBufferd + (reinterpret_cast<PxU8*>(&mRsDesc[0]) - hostAllocator.mStart);
	mRadixSortDescd[1] = dataBufferd + (reinterpret_cast<PxU8*>(&mRsDesc[1]) - hostAllocator.mStart);

	mConstraint1DBatchIndices.allocate(numTotalRigid1DConstraintBatches * sizeof(PxU32), PX_FL);
	mContactBatchIndices.allocate(numTotalRigidContactBatches * sizeof(PxU32), PX_FL);
	mArtiContactBatchIndices.allocate(numArtiContactBatches * sizeof(PxU32), PX_FL);
	mArtiConstraint1dBatchIndices.allocate(numArti1dConstraintBatches * sizeof(PxU32), PX_FL);

	mSolverBodyReferences.allocate(totalActiveBodyCount * numSlabs * sizeof(PxgSolverReferences), PX_FL);
	mBlockWorkUnits.allocate(sizeof(PxgBlockWorkUnit) * totalContactBatches, PX_FL);

	mConstraintContactPrepBlockPool.allocate(sizeof(PxgBlockContactData) * totalContactBatches, PX_FL);
	mConstraint1DPrepBlockPool.allocate(sizeof(PxgBlockConstraint1DData) * totalNum1DConstraintBatches, PX_FL);
	mConstraint1DPrepBlockPoolVel.allocate(Dy::MAX_CONSTRAINT_ROWS * totalNum1DConstraintBatches * sizeof(PxgBlockConstraint1DVelocities), PX_FL);
	mConstraint1DPrepBlockPoolPar.allocate(Dy::MAX_CONSTRAINT_ROWS * totalNum1DConstraintBatches * sizeof(PxgBlockConstraint1DParameters), PX_FL);

	if (!mPairs.dense)
	{
		mConstraintDataPool.allocate(data.nbTotalRigidJoints * sizeof(PxgConstraintData), PX_FL);
		mConstraintRowPool.allocate(data.nbTotalRigidJoints * sizeof(Px1DConstraint) * Dy::MAX_CONSTRAINT_ROWS, PX_FL);
	}
	mArtiConstraintDataPool.allocate(data.nbTotalArtiJoints * sizeof(PxgConstraintData), PX_FL);
	mArtiConstraintRowPool.allocate(data.nbTotalArtiJoints * sizeof(Px1DConstraint) * Dy::MAX_CONSTRAINT_ROWS, PX_FL);

	mGpuContactBlockBuffer.allocate((numContactBlockes + numArtiContactBlocks) * sizeof(PxgBlockContactPoint), PX_FL);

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

	const PxU32 totalManagers = pData.numTotalContacts + pData.numTotalStaticContacts +
		pData.numTotalArtiContacts + pData.numTotalArtiStaticContacts + pData.numTotalArtiSelfContacts;
	mTotalManagers = totalManagers;
	const PxU32 patchUpper = totalContactBatches * 32u;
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

	ensureEdgeWarmCapacity(mPairs.dense ? 1u : mGpuContext->mTotalEdges);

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

	if (!mPairs.dense)
	{
		mCudaContext->memcpyHtoDAsync(mConstraint1DBatchIndices.getDevicePtr(), data.constraint1DBatchIndices, sizeof(PxU32) * numDynamic1DConstraintBatches, mStream);
		mCudaContext->memcpyHtoDAsync(mContactBatchIndices.getDevicePtr(), data.constraintContactBatchIndices, sizeof(PxU32) * numDynamicContactBatches, mStream);
		mCudaContext->memcpyHtoDAsync(mArtiContactBatchIndices.getDevicePtr(), data.artiConstraintContactBatchIndices, sizeof(PxU32) * numArtiContactBatches, mStream);
		mCudaContext->memcpyHtoDAsync(mArtiConstraint1dBatchIndices.getDevicePtr(), data.artiConstraint1dBatchindices, sizeof(PxU32) * numArti1dConstraintBatches, mStream);
	}

	mCudaContext->memcpyHtoDAsync(dataBufferd, hostAllocator.mStart, (size_t)hostAllocator.mCurrentSize, mStream);
	mCudaContext->memcpyHtoDAsync(mSolverCoreDescd, mSolverCoreDesc, sizeof(PxgSolverCoreDesc), mStream);
	mCudaContext->memcpyHtoDAsync(mSharedDescd, mSharedDesc, sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), mStream);
	mCudaContext->memcpyHtoDAsync(mPrePrepDescd, mPrePrepDesc, sizeof(PxgPrePrepDesc), mStream);
	if (!mPairs.dense)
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
	mSurface->checkVolumeResult();

	if (mEventMapped && mEventMapped[1])
	{
		PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
			"AVBD GPU step rejected before publication (domain %u).", mEventMapped[1]);
		mEventMapped[1] = 0u;
	}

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

void PxgAvbdCudaSolverCore::preIntegrateArticulationsIfNeeded()
{
	if (mArtiPreIntegrated || mNbActiveArticulations == 0u || mTotalArtiLinks == 0u)
		return;
	mArtiPreIntegrated = true;

	if (mUseFeatherstoneCoupling)
	{
		PX_PROFILE_ZONE("AvbdGpu.FeatherstonePrepare", 0);
		const PxReal dt = mSharedDesc->dt;
		const PxReal invDt = mSharedDesc->invDtF32;
		const PxReal artiBias = (mGpuContext->mIslandContextPool && mGpuContext->mNumIslandContextPool > 0)
			? mGpuContext->mIslandContextPool[0].mBiasCoefficients.articulation : 0.8f;

		// Pre-solve internal constraints (drives, limits, tendons, mimic joints) in one fused launch
		// so AVBD iteration 0 sees the exact post-drive animated velocity target.
		PxgArticulationCore* artiCore = mGpuContext->getArticulationCore();
		if (artiCore)
			artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, 2u, false, false);

		const CUfunction fsPrepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_PREPARE);
		const PxU32 nbBlocks = PxMax(1u, (mTotalArtiLinks + 127u) / 128u);
		PxCudaKernelParam params[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd)
		};
		CUresult result = mCudaContext->launchKernel(fsPrepFn, nbBlocks, 1, 1, 128u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuFeatherstonePrepareLaunch fail!!\n");
		return;
	}

	PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
		"GPU AVBD requires Featherstone coupling for reduced-coordinate articulations.");
}

void PxgAvbdCudaSolverCore::constraintPrePrepParallel(PxU32 nbConstraintBatches, PxU32 nbD6Joints, PxU32 numBodies)
{
	preIntegrateArticulationsIfNeeded();
	PxgSolverCore::constraintPrePrepParallel(nbConstraintBatches, nbD6Joints, numBodies);
}

void PxgAvbdCudaSolverCore::nonRigidConstraintPrepare(PxU32 /*nbArticulations*/)
{
	preIntegrateArticulationsIfNeeded();
	mSurface->prepare();
}

void PxgAvbdCudaSolverCore::dispatchGraphAndColorStage()
{
	const CUfunction graphFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_GRAPH_AND_COLOR_COOP);
	const bool smallGraph = ((mGpuContext->mBodyCount + mTotalArtiLinks) <= 512u && mTotalManagers <= 1536u);
	const PxU32 work = PxMax(mTotalBodies, mTotalManagers);
	const PxU32 maxGraphBlocks = (mTotalBodies <= 4096u) ? 24u : 64u;
	const PxU32 wantedBlocks = smallGraph ? 1u : PxClamp((work + AVBD_GPU_BLOCK_DIM - 1u) / AVBD_GPU_BLOCK_DIM, 1u, maxGraphBlocks);
	void* args[] = { &mSolverCoreDescd, &mSharedDescd };
	launchCoop1D(graphFn, AVBD_GPU_BLOCK_DIM, wantedBlocks, mGraphResidentBlocks, args, "avbdGpuGraphAndColorCoopLaunch");
#if AVBD_GPU_DEBUG
	if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuGraphAndColorCoopLaunch!\n");
#endif
}

void PxgAvbdCudaSolverCore::contactConstraintPrepareParallel(PxU32 /*nbContactBatches*/)
{
	PX_PROFILE_ZONE("AvbdGpu.ContactPrepare", 0);

	if (mPairs.dense)
		return; // predictor initialized an empty contact CSR

	// 1) Build hot/cold AVBD contact rows directly from unpacked GPU NP rigid + articulation contact batches (4 warps per block).
	const PxU32 allContactBatches = mTotalContactBatches;
	if (allContactBatches > 0)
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
		const PxU32 nbBlocks = (allContactBatches + warpsPerBlock - 1u) / warpsPerBlock;
		CUresult result = mCudaContext->launchKernel(buildFn, nbBlocks, 1, 1, PxgKernelBlockDim::CONSTRAINT_PREPREP_BLOCK, 1, 1, 0, mStream, buildParams, sizeof(buildParams), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuBuildContactsLaunch fail!!\n");
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuBuildContactsLaunch!\n");
#endif
	}

	// 2) Single cooperative kernel: prefix-sum CSR offsets + CSR scatter + first-fit coloring + dense color bucket compaction.
	dispatchGraphAndColorStage();
}

PxgAvbdCudaSolverCore::GpuStepPlan PxgAvbdCudaSolverCore::buildStepPlan() const
{
	GpuStepPlan plan = {};
	plan.nbDynamicBodies = mGpuContext->mBodyCount + mTotalArtiLinks;
	plan.numSolverBodies = mTotalBodies;
	plan.totalManagers = mTotalManagers;
	plan.jointCount = mPairs.count;
	plan.nbActiveArticulations = mNbActiveArticulations;
	plan.maxPositionIterations = mMaxPositionIterations;
	plan.hasDenseJointInput = (mPairs.dense != 0u);
	plan.hasUnsupportedConstraints = (mPairs.unsupported != 0u);
	plan.hasSelfArtiJoints = (mPrePrepDesc != NULL && mPrePrepDesc->numTotalSelfArtiConstraints != 0u);
	plan.hasPreparedNodal = (mSurface != NULL && mSurface->prepared);
	PxgSimulationController* simCtrl = mGpuContext ? mGpuContext->getSimulationController() : NULL;
	plan.hasActiveParticles = (simCtrl != NULL && simCtrl->getPBDParticleSystemCore() != NULL &&
		simCtrl->getBodySimManager().mActivePBDParticleSystems.size() > 0u);

	if (mUseFeatherstoneCoupling && plan.nbActiveArticulations > 0u)
		plan.route = eGPU_ROUTE_FEATHERSTONE_RC;
	else if (plan.jointCount > 0u || plan.hasUnsupportedConstraints || plan.nbActiveArticulations > 0u)
		plan.route = eGPU_ROUTE_NATIVE_JOINTS_ABC;
	else
		plan.route = eGPU_ROUTE_RIGID_ONLY;
	return plan;
}

nativeJoint::Program PxgAvbdCudaSolverCore::makeFeatherstoneStepProgram() const
{
	nativeJoint::Program stepPairs = mPairs;
	// Zero Setup/Init/Commit-only scalar fields not read by avbdGpuFeatherstoneStepCoopLaunch
	// (including revision, which increments whenever a D6 drive target is animated each frame)
	// so the CUDA Graph signature stays invariant across frames.
	stepPairs.revision = 0u;
	stepPairs.dense = 0u;
	stepPairs.nodes = 0u;
	stepPairs.edges = 0u;
	stepPairs.writebacks = 0u;
	stepPairs.rigidJointCount = 0u;
	stepPairs.staticCount = 0u;
	stepPairs.artiExtJointCount = 0u;
	stepPairs.artiIntJointCount = 0u;
	stepPairs.totalRigidJoints = 0u;
	stepPairs.totalArtiJoints = 0u;
	stepPairs.maxGroups = 0u;
	stepPairs.maxPorts = 0u;
	stepPairs.maxNets32 = 0u;
	stepPairs.maxNets128 = 0u;
	stepPairs.maxGenJointRefs = 0u;
	stepPairs.unsupported = 0u;
	return stepPairs;
}

bool PxgAvbdCudaSolverCore::dispatchUnifiedNodalCoupledStage(const GpuStepPlan& plan, const PxVec3& gravity, PxReal artiBias)
{
	const bool hasNodal = plan.hasPreparedNodal;
	const bool hasParticles = plan.hasActiveParticles;
	if (!hasNodal && !hasParticles)
		return true;
	if (hasNodal && (!mSurface || mSurface->failed))
		return false;

	if (plan.hasUnsupportedConstraints)
	{
		if (mSurface) mSurface->failed = true;
		PxGetFoundation().error(PxErrorCode::eINVALID_OPERATION, PX_FL,
			"Unsupported constraints with native deformable surface, volume, or particle system.");
		return false;
	}

	// Shared unified 4-iteration outer budget (AVBD_GPU_ITERATIONS = 4u at default posIters = 4,
	// respecting higher user-configured position iteration counts up to 32, e.g. high-cohesion PBF).
	// Needed up-front so substepped particle contact prep scales rho_sub = outerIters * m_p / h^2.
	const PxU32 outerIters = PxClamp(plan.maxPositionIterations, AVBD_GPU_ITERATIONS, 32u);
	const PxReal outerItersF = PxReal(outerIters);

	// 1a) Single cross-stream sync from PBD particle narrowphase/self-collision onto solver mStream
	// BEFORE mSurface->prepareStep so particle-cloth / particle-softbody contacts see fresh particle states.
	PxgPBDParticleSystemCore* particleCore = hasParticles ? mGpuContext->getSimulationController()->getPBDParticleSystemCore() : NULL;
	CUdeviceptr particleSystemsd = 0;
	CUdeviceptr activeParticleSystemsd = 0;
	PxU32 nbActiveParticleSystems = 0u;
	PxU32 particleMaxCount = 0u;
	PxU32 particleBlocks = 0u;
	PxU32 particleContactBlocks = 0u;
	auto* wrangler = mGpuKernelWranglerManager->getKernelWrangler();

	if (hasParticles && particleCore)
	{
		nbActiveParticleSystems = mGpuContext->getSimulationController()->getBodySimManager().mActivePBDParticleSystems.size();
		particleMaxCount = particleCore->getMaxParticles();
		if (nbActiveParticleSystems > 0u && particleMaxCount > 0u)
		{
			CUstream particleStream = particleCore->getStream();
			synchronizeStreams(mCudaContext, particleStream, mStream, mParticleStartEvent);

			particleSystemsd = particleCore->getParticleSystemBuffer().getDevicePtr();
			activeParticleSystemsd = particleCore->getActiveParticleSystemBuffer().getDevicePtr();
			CUdeviceptr rawContactsd = particleCore->getParticleContacts().getDevicePtr();
			CUdeviceptr rawContactCountd = particleCore->getParticleContactCount().getDevicePtr();
			const PxU32 maxParticleContacts = particleCore->getMaxContacts();

			bindParticleCouplingBuffers(maxParticleContacts, rawContactCountd);

			particleBlocks = (particleMaxCount + PxgParticleSystemKernelBlockDim::PS_SOLVE - 1u) / PxgParticleSystemKernelBlockDim::PS_SOLVE;
			particleContactBlocks = PxClamp((maxParticleContacts + 255u) / 256u, 1u, 256u);

			if (particleCore->hasNonZeroFluidBoundaryScale())
			{
				const CUfunction staticDensityFn = wrangler->getCuFunction(PxgKernelIds::PS_ACCUMULATE_STATIC_DENSITY);
				PxCudaKernelParam sdParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd)
				};
				if (mCudaContext->launchKernel(staticDensityFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, sdParams, sizeof(sdParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}

			// Zero particleRigidWrenches in a dedicated launch BEFORE prepareContacts to guarantee
			// race-free accumulation of per-body contact counts and total touching fluid stiffness.
			if (mTotalBodies > 0u)
			{
				const CUfunction resetWrenchesInitFn = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_RESET_WRENCHES);
				const PxU32 initResetBlocks = PxClamp((mTotalBodies + 255u) / 256u, 1u, 64u);
				PxCudaKernelParam initResetParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
				if (mCudaContext->launchKernel(resetWrenchesInitFn, initResetBlocks, 1, 1, 256u, 1, 1, 0, mStream,
					initResetParams, sizeof(initResetParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}

			const CUfunction prepPartContactsFn = wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_PREPARE_CONTACTS);
			PxReal outerItersArg = outerItersF;
			PxCudaKernelParam pcPrepParams[] =
			{
				PX_CUDA_KERNEL_PARAM(particleSystemsd),
				PX_CUDA_KERNEL_PARAM(rawContactsd),
				PX_CUDA_KERNEL_PARAM(rawContactCountd),
				PX_CUDA_KERNEL_PARAM(mPrePrepDescd),
				PX_CUDA_KERNEL_PARAM(mSharedDescd),
				PX_CUDA_KERNEL_PARAM(outerItersArg)
			};
			if (mCudaContext->launchKernel(prepPartContactsFn, particleContactBlocks, 1, 1, 256u, 1, 1, 0, mStream, pcPrepParams, sizeof(pcPrepParams), 0, PX_FL) != CUDA_SUCCESS)
				return false;
		}
		else
		{
			particleCore = NULL;
		}
	}
	const bool activeParticleWork = (particleCore != NULL && particleBlocks > 0u);

	// 1b) Prepare all active cloths, global volume pool, soft-rigid coupling rows, FEM-FEM rows,
	// particle-FEM contact rows, and rigid CSR.
	if (hasNodal && !mSurface->prepareStep(gravity, activeParticleWork ? particleCore : NULL, outerItersF))
		return false;

	const bool hasDynRigids = (plan.nbDynamicBodies > 0u);
	const bool hasArti = (mUseFeatherstoneCoupling && plan.nbActiveArticulations > 0u);
	const bool hasFemAtt = hasNodal && mSurface->hasActiveFemAttachments();
	const bool hasSelfJoints = plan.hasSelfArtiJoints;
	const PxU32 numSolverBodies = plan.numSolverBodies;
	const PxU32 genWork = PxMax(numSolverBodies, PxMax(plan.jointCount, plan.totalManagers));
	const PxU32 generalBlocks = (genWork <= 256u) ? 1u : PxClamp((genWork + 127u) / 128u, 1u, 96u);
	const PxU32 artiBlocks = PxMax(1u, (plan.nbActiveArticulations + 31u) / 32u);
	const PxU32 linkBlocks = PxMax(1u, (mTotalArtiLinks + 127u) / 128u);
	const PxReal dt = mSharedDesc->dt;
	const PxReal invDt = mSharedDesc->invDtF32;

	nativeJoint::Program stepPairs = makeFeatherstoneStepProgram();
	PxgArticulationCore* artiCore = hasArti ? mGpuContext->getArticulationCore() : NULL;

	// 2) Build combined joint + rigid contact + soft coupling graph and coloring on device.
	if (hasDynRigids)
	{
		mPairs.pre = reinterpret_cast<const PxgPrePrepDesc*>(mPrePrepDescd);
		void* pairParams[] = { &mSolverCoreDescd, &mSharedDescd, &mPairs };

		const CUfunction setupFn = wrangler->getCuFunction(PxgKernelIds::AVBD_JOINT_SETUP_COOP);
		const bool smallSetup = (plan.jointCount <= 1024u && numSolverBodies <= 4096u && plan.totalManagers <= 1024u);
		const PxU32 setupBlocks = smallSetup ? 1u : PxClamp((PxMax(plan.jointCount, numSolverBodies) + 127u) / 128u, 1u, 32u);
		if (!launchCoop1D(setupFn, 128u, setupBlocks, mJointSetupResidentBlocks, pairParams, "avbdGpuJointSetupCoopLaunch"))
		{
			mCudaContext->setAbortMode(true);
			return false;
		}

		const CUfunction fsInitFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_INIT_COOP);
		if (!launchCoop1D(fsInitFn, 128u, generalBlocks, mFsInitResidentBlocks, pairParams, "avbdGpuFeatherstoneInitCoopLaunch"))
		{
			mCudaContext->setAbortMode(true);
			return false;
		}
		stepPairs = makeFeatherstoneStepProgram();

		// Autonomous GPU island split: solve all pure rigid-contact islands (pairLane == 0)
		// directly on the fast 4-iteration contact lane without coupling overhead.
		dispatchRigidPrimalDualStage(plan);
	}

	const CUfunction fsStepFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_COOP);
	const CUfunction fsRefloorFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_REFLOOR);
	const CUfunction fsPrimalColFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_PRIMAL_COLOR);
	const CUfunction fsPrimalTailFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_PRIMAL_TAIL);
	const CUfunction fsRefreshFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_REFRESH);
	const CUfunction fsDualFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_DUAL);
	const CUfunction fsHarvestFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_HARVEST);
	const CUfunction fsAdaptFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_ADAPT);
	const CUfunction fsSyncFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_SYNC);
	const CUfunction fsCommitFn = wrangler->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_COMMIT);
	const CUfunction psAvbdSubstepPredictFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::PS_AVBD_SUBSTEP_PREDICT) : NULL;
	const CUfunction psAvbdCalcDensityFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::PS_AVBD_CALC_DENSITY) : NULL;
	const CUfunction psAvbdSolveDensityOneWayFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::PS_AVBD_SOLVE_DENSITY_ONEWAY) : NULL;
	const CUfunction psAvbdApplyDensityOneWayFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::PS_AVBD_APPLY_DENSITY_ONEWAY) : NULL;
	const CUfunction psAvbdFinalizeVelFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::PS_AVBD_FINALIZE_VELOCITY) : NULL;
	const CUfunction psAvbdResetWrenchesFn = (activeParticleWork && hasDynRigids) ? wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_RESET_WRENCHES) : NULL;
	const CUfunction psAvbdAccumWrenchesFn = (activeParticleWork && hasDynRigids) ? wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_ACCUM_WRENCHES) : NULL;
	const CUfunction psAvbdProjectContactsFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_PROJECT_CONTACTS) : NULL;
	const CUfunction psAvbdApplyContactsFn = activeParticleWork ? wrangler->getCuFunction(PxgKernelIds::AVBD_PARTICLE_APPLY_CONTACTS) : NULL;
	const PxU32 wrenchResetBlocks = hasDynRigids ? PxClamp((numSolverBodies + 255u) / 256u, 1u, 64u) : 1u;

	const PxU32 innerSweeps = (plan.jointCount > 0u) ? 4u : (hasArti ? 2u : 1u);
	const PxU32 artiInnerSweeps = (outerIters <= AVBD_GPU_ITERATIONS) ? 2u : 1u;
	const PxReal couplingContactGrow = (outerIters <= AVBD_GPU_ITERATIONS) ? 2.5f : 1.5f;
	const PxReal couplingAttachGrow = (outerIters <= AVBD_GPU_ITERATIONS) ? 2.5f : 1.25f;
	// Substepped PBF bias coefficient matching PhysX TGS (min(0.9, 2 / sqrt(N))) with exact
	// Jacobi mass-splitting for unconditional stability across all iteration counts (4..32).
	const PxReal particlePbfCoeff = PxMin(0.9f, 2.0f / PxSqrt(outerItersF));
	const PxReal invOuterIters = 1.0f / outerItersF;
	PxU32 innerSweepsArg = innerSweeps;
	void* stepParams[] = { &mSolverCoreDescd, &mSharedDescd, &stepPairs, &innerSweepsArg };

	// 3) Single Unified Outer Primal-Dual Loop across Surface, Volume, Particles, Rigid, Joint, and RC Articulation.
	const PxU32* volBodyJointOffsets = (hasDynRigids && plan.jointCount > 0u) ? stepPairs.genBodyJointOffsets : NULL;
	auto emitUnifiedOuterLoop = [&]() -> bool
	{
		for (PxU32 it = 0u; it < outerIters; ++it)
		{
			PxReal invOuterItersArg = invOuterIters;
			PxReal timeAlphaArg = PxReal(it + 1u) * invOuterIters;

			if (activeParticleWork)
			{
				PxVec3 gravArg = gravity;
				PxU32 isFirstSubstep = (it == 0u) ? 1u : 0u;
				PxCudaKernelParam predParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(gravArg),
					PX_CUDA_KERNEL_PARAM(invOuterItersArg),
					PX_CUDA_KERNEL_PARAM(isFirstSubstep)
				};
				if (mCudaContext->launchKernel(psAvbdSubstepPredictFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, predParams, sizeof(predParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;

				// Evaluate diffuse foam potentials on the first substep (matching PhysX TGS)
				// before density projection smooths out velocity divergence.
				PxU32 computePotentials = (it == 0u) ? 1u : 0u;
				PxCudaKernelParam calcParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(computePotentials)
				};
				if (mCudaContext->launchKernel(psAvbdCalcDensityFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, calcParams, sizeof(calcParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;

				PxReal coeffArg = particlePbfCoeff;
				PxCudaKernelParam solveParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(coeffArg),
					PX_CUDA_KERNEL_PARAM(invOuterItersArg)
				};
				if (mCudaContext->launchKernel(psAvbdSolveDensityOneWayFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, solveParams, sizeof(solveParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;

				PxCudaKernelParam applyDensParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(invOuterItersArg),
					PX_CUDA_KERNEL_PARAM(timeAlphaArg)
				};
				if (mCudaContext->launchKernel(psAvbdApplyDensityOneWayFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, applyDensParams, sizeof(applyDensParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}

			if (hasNodal && activeParticleWork && !mSurface->accumParticleFemLoads(timeAlphaArg))
				return false;

			if (hasNodal && !mSurface->stepIteration(it, outerIters, hasDynRigids || hasFemAtt, volBodyJointOffsets))
				return false;

			if (activeParticleWork && hasDynRigids)
			{
				PxCudaKernelParam resetParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
				if (mCudaContext->launchKernel(psAvbdResetWrenchesFn, wrenchResetBlocks, 1, 1,
					256u, 1, 1, 0, mStream, resetParams, sizeof(resetParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;

				PxCudaKernelParam accumParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(timeAlphaArg)
				};
				if (mCudaContext->launchKernel(psAvbdAccumWrenchesFn, particleContactBlocks, 1, 1,
					256u, 1, 1, 0, mStream, accumParams, sizeof(accumParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}

			if (hasDynRigids)
			{
				if (hasArti)
				{
					if (hasSelfJoints)
					{
						if (!launchCoop1D(fsStepFn, 128u, generalBlocks, mFsStepResidentBlocks, stepParams, "avbdGpuFeatherstoneStepCoopLaunch"))
						{
							mCudaContext->setAbortMode(true);
							return false;
						}
					}
					else
					{
						{
							PxCudaKernelParam refloorParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs) };
							if (mCudaContext->launchKernel(fsRefloorFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, refloorParams, sizeof(refloorParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						for (PxU32 sw = 0u; sw < innerSweeps; ++sw)
						{
							for (PxU32 c = 0u; c < 2u; ++c)
							{
								PxU32 colArg = c;
								PxCudaKernelParam colParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(colArg) };
								if (mCudaContext->launchKernel(fsPrimalColFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, colParams, sizeof(colParams), 0, PX_FL) != CUDA_SUCCESS)
									return false;
							}
							{
								PxU32 startCol = 2u;
								PxCudaKernelParam tailParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(startCol) };
								if (mCudaContext->launchKernel(fsPrimalTailFn, 1u, 1, 1, 128u, 1, 1, 0, mStream, tailParams, sizeof(tailParams), 0, PX_FL) != CUDA_SUCCESS)
									return false;
							}
							if (plan.jointCount > 0u)
							{
								PxCudaKernelParam refParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs) };
								if (mCudaContext->launchKernel(fsRefreshFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, refParams, sizeof(refParams), 0, PX_FL) != CUDA_SUCCESS)
									return false;
							}
							{
								PxU32 isLast = (sw + 1u == innerSweeps) ? 1u : 0u;
								PxCudaKernelParam dualParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(isLast) };
								if (mCudaContext->launchKernel(fsDualFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, dualParams, sizeof(dualParams), 0, PX_FL) != CUDA_SUCCESS)
									return false;
							}
						}
					}

					{
						PxCudaKernelParam harvestParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
						if (mCudaContext->launchKernel(fsHarvestFn, artiBlocks, 1, 1, 32u, 1, 1, 0, mStream, harvestParams, sizeof(harvestParams), 0, PX_FL) != CUDA_SUCCESS)
							return false;
					}
					artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, artiInnerSweeps, false, false);
					{
						PxCudaKernelParam adaptParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
						if (mCudaContext->launchKernel(fsAdaptFn, artiBlocks, 1, 1, 32u, 1, 1, 0, mStream, adaptParams, sizeof(adaptParams), 0, PX_FL) != CUDA_SUCCESS)
							return false;
					}
					artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, artiInnerSweeps, true, false);
					if (hasSelfJoints)
					{
						PxU32 loopOnly = 0u;
						void* loopParams[] = { &mSolverCoreDescd, &mSharedDescd, &stepPairs, &loopOnly };
						if (!launchCoop1D(fsStepFn, 128u, generalBlocks, mFsStepResidentBlocks, loopParams, "avbdGpuFeatherstoneStepCoopLaunch"))
							return false;
						artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, 0u, true, false);
					}
					if (it + 1u < outerIters)
					{
						PxU32 allowSnap = 1u;
						PxCudaKernelParam syncParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(allowSnap) };
						if (mCudaContext->launchKernel(fsSyncFn, linkBlocks, 1, 1, 128u, 1, 1, 0, mStream, syncParams, sizeof(syncParams), 0, PX_FL) != CUDA_SUCCESS)
							return false;
					}
				}
				else
				{
					for (PxU32 sw = 0u; sw < innerSweeps; ++sw)
					{
						for (PxU32 c = 0u; c < 2u; ++c)
						{
							PxU32 colArg = c;
							PxCudaKernelParam colParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(colArg) };
							if (mCudaContext->launchKernel(fsPrimalColFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, colParams, sizeof(colParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						{
							PxU32 startCol = 2u;
							PxCudaKernelParam tailParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(startCol) };
							if (mCudaContext->launchKernel(fsPrimalTailFn, 1u, 1, 1, 128u, 1, 1, 0, mStream, tailParams, sizeof(tailParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						if (plan.jointCount > 0u)
						{
							PxCudaKernelParam refParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs) };
							if (mCudaContext->launchKernel(fsRefreshFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, refParams, sizeof(refParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						{
							PxU32 isLast = (sw + 1u == innerSweeps) ? 1u : 0u;
							PxCudaKernelParam dualParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(isLast) };
							if (mCudaContext->launchKernel(fsDualFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, dualParams, sizeof(dualParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
					}
				}
			}

			if (activeParticleWork)
			{
				PxCudaKernelParam projParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(timeAlphaArg),
					PX_CUDA_KERNEL_PARAM(invOuterItersArg)
				};
				if (mCudaContext->launchKernel(psAvbdProjectContactsFn, particleContactBlocks, 1, 1,
					256u, 1, 1, 0, mStream, projParams, sizeof(projParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;

				if (hasNodal && !mSurface->projectParticleFem(timeAlphaArg, invOuterItersArg))
					return false;

				PxCudaKernelParam applyParams[] =
				{
					PX_CUDA_KERNEL_PARAM(particleSystemsd),
					PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(invOuterItersArg)
				};
				if (mCudaContext->launchKernel(psAvbdApplyContactsFn, particleBlocks, nbActiveParticleSystems, 1,
					PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, applyParams, sizeof(applyParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}

			if (hasNodal && !mSurface->updateCouplingDuals(couplingContactGrow, couplingAttachGrow))
				return false;
		}
		return true;
	};

	// Capture the entire non-cooperative unified outer loop into a dt-invariant CUDA Graph.
	// Every kernel inside the loop reads dt/invDt from device mSharedDescd, so variable-dt
	// frames reuse the cached graph with zero recaptures.
	const bool canCaptureGraph = (!hasNodal || !mSurface->hasLargeCloths()) && !(hasArti && hasSelfJoints);
	bool launchedViaGraph = false;
	if (canCaptureGraph)
	{
		const SurfaceProgram::LoopGraphState surfState = hasNodal ? mSurface->getLoopGraphState() : SurfaceProgram::LoopGraphState{};
		UnifiedNodalGraphKey graphKey;
		PxMemZero(&graphKey, sizeof(graphKey));
		graphKey.sharedDescd = mSharedDescd;
		graphKey.artiCoreDescd = hasArti ? artiCore->getArticulationCoreDescd() : 0;
		graphKey.activeClothTablesPtr = surfState.activeClothTablesPtr;
		graphKey.compactClothIdsPtr = surfState.compactClothIdsPtr;
		graphKey.clothBufferPtr = surfState.clothBufferPtr;
		graphKey.volPoolDevPtr = surfState.volPoolDevPtr;
		graphKey.volPosCurrPtr = surfState.volPosCurrPtr;
		graphKey.volTopologyHash = surfState.volTopologyHash;
		graphKey.stepPairs = stepPairs;
		graphKey.nbCompactCloths = surfState.nbCompactCloths;
		graphKey.numClothSlots = surfState.numClothSlots;
		graphKey.volTotalVerts = surfState.volTotalVerts;
		graphKey.volNbColors = surfState.volNbColors;
		graphKey.couplingBlocks = surfState.couplingBlocks;
		graphKey.generalBlocks = generalBlocks;
		graphKey.artiBlocks = artiBlocks;
		graphKey.linkBlocks = linkBlocks;
		graphKey.nbActiveArticulations = hasArti ? artiCore->getNbActiveArticulations() : 0u;
		graphKey.outerIters = outerIters;
		graphKey.innerSweeps = innerSweeps;
		graphKey.hasDynRigids = hasDynRigids ? 1u : 0u;
		graphKey.hasArti = hasArti ? 1u : 0u;
		graphKey.hasJoints = (plan.jointCount > 0u) ? 1u : 0u;
		graphKey.hasFemAtt = hasFemAtt ? 1u : 0u;
		graphKey.hasTendonsOrMimics = (hasArti && artiCore->hasAvbdTendonsOrMimics()) ? 1u : 0u;
		graphKey.hasPreparedNodal = hasNodal ? 1u : 0u;
		graphKey.hasActiveParticles = activeParticleWork ? 1u : 0u;
		graphKey.particleSystemsPtr = particleSystemsd;
		graphKey.activeParticleSystemsPtr = activeParticleSystemsd;
		graphKey.nbActiveParticleSystems = nbActiveParticleSystems;
		graphKey.particleBlocks = particleBlocks;
		graphKey.particleContactBlocks = particleContactBlocks;
		graphKey.particleFemDescPtr = surfState.particleFemDescPtr;
		graphKey.particleFemRowBlocks = surfState.particleFemRowBlocks;
		graphKey.particleFemVertBlocks = surfState.particleFemVertBlocks;
		graphKey.artiBias = artiBias;
		graphKey.gravity = gravity;

		if (!mUnifiedNodalGraphValid || memcmp(&mUnifiedNodalGraphKey, &graphKey, sizeof(UnifiedNodalGraphKey)) != 0)
		{
			if (mUnifiedNodalGraphExec)
			{
				cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(mUnifiedNodalGraphExec));
				mUnifiedNodalGraphExec = NULL;
			}
			mUnifiedNodalGraphValid = false;
			if (cuStreamBeginCapture(mStream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS)
			{
				const bool recOk = emitUnifiedOuterLoop();
				CUgraph capturedGraph = NULL;
				const CUresult endRes = cuStreamEndCapture(mStream, &capturedGraph);
				if (recOk && endRes == CUDA_SUCCESS && capturedGraph != NULL)
				{
					CUgraphExec exec = NULL;
					if (cuGraphInstantiate(&exec, capturedGraph, 0ull) == CUDA_SUCCESS && exec != NULL)
					{
						mUnifiedNodalGraphExec = exec;
						mUnifiedNodalGraphKey = graphKey;
						mUnifiedNodalGraphValid = true;
						++mUnifiedNodalGraphCaptures;
						if (std::getenv("PHYSX_AVBD_GRAPH_STATS"))
							std::printf("[AVBD_UNIFIED_GRAPH] capture=%u outerIters=%u cloths=%u volVerts=%u rigids=%u arti=%u\n",
								mUnifiedNodalGraphCaptures, outerIters, surfState.nbCompactCloths,
								surfState.volTotalVerts, hasDynRigids ? 1u : 0u, hasArti ? 1u : 0u);
					}
				}
				if (capturedGraph != NULL)
					cuGraphDestroy(capturedGraph);
			}
		}

		if (mUnifiedNodalGraphValid && mUnifiedNodalGraphExec != NULL)
		{
			if (cuGraphLaunch(reinterpret_cast<CUgraphExec>(mUnifiedNodalGraphExec), mStream) == CUDA_SUCCESS)
				launchedViaGraph = true;
			else
			{
				cuGraphExecDestroy(reinterpret_cast<CUgraphExec>(mUnifiedNodalGraphExec));
				mUnifiedNodalGraphExec = NULL;
				mUnifiedNodalGraphValid = false;
			}
		}
	}

	if (!launchedViaGraph)
	{
		if (!emitUnifiedOuterLoop())
			return false;
	}

	// 4) Unified step-end publication across Surface, Volume, Particles, Rigid, Joint, and RC Articulation.
	if (hasNodal && !mSurface->publishStep())
		return false;

	if (activeParticleWork)
	{
		PxCudaKernelParam finParams[] =
		{
			PX_CUDA_KERNEL_PARAM(particleSystemsd),
			PX_CUDA_KERNEL_PARAM(activeParticleSystemsd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd)
		};
		if (mCudaContext->launchKernel(psAvbdFinalizeVelFn, particleBlocks, nbActiveParticleSystems, 1,
			PxgParticleSystemKernelBlockDim::PS_SOLVE, 1, 1, 0, mStream, finParams, sizeof(finParams), 0, PX_FL) != CUDA_SUCCESS)
			return false;

		// Single cross-stream sync back to particleCore->getStream() so doPostSolveTask's
		// integrateSystems (vorticity, XSPH, diffuse, ps_integrateLaunch, user buffer copy) sees final states.
		CUstream particleStream = particleCore->getStream();
		synchronizeStreams(mCudaContext, mStream, particleStream, mParticleDoneEvent);
	}

	if (hasDynRigids)
	{
		const PxU32 commitBlocks = PxClamp((PxMax(numSolverBodies, plan.jointCount) + 127u) / 128u, 1u, 64u);
		PxCudaKernelParam commitParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd),
			PX_CUDA_KERNEL_PARAM(mPairs)
		};
		if (mCudaContext->launchKernel(fsCommitFn, commitBlocks, 1, 1, 128u, 1, 1, 0, mStream, commitParams, sizeof(commitParams), 0, PX_FL) != CUDA_SUCCESS)
		{
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuFeatherstoneCommitLaunch fail!!\n");
			return false;
		}
		if (hasArti)
		{
			artiCore->saveVelocities();
			artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, 2u, false, true);
		}
	}
	return true;
}

bool PxgAvbdCudaSolverCore::dispatchFeatherstoneCoupledStage(const GpuStepPlan& plan, PxReal artiBias)
{
	const PxU32 numSolverBodies = plan.numSolverBodies;
	mPairs.pre = reinterpret_cast<const PxgPrePrepDesc*>(mPrePrepDescd);
	void* pairParams[] = { &mSolverCoreDescd, &mSharedDescd, &mPairs };

	const bool hasSelfJoints = plan.hasSelfArtiJoints;
	const bool pureStaticArti = (plan.jointCount == 0u && !hasSelfJoints && mPrepareDesc != NULL &&
		mPrepareDesc->numContactBatches == 0u && mPrepareDesc->numStaticContactBatches == 0u &&
		mPrepareDesc->numArtiContactBatches == 0u && mPrepareDesc->numArtiSelfContactBatches == 0u);
	const PxU32 genWork = PxMax(numSolverBodies, PxMax(plan.jointCount, plan.totalManagers));
	const PxU32 generalBlocks = (genWork <= 256u) ? 1u : PxClamp((genWork + 127u) / 128u, 1u, 96u);

	if (!pureStaticArti)
	{
		const CUfunction setupFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_JOINT_SETUP_COOP);
		const bool smallSetup = (plan.jointCount <= 1024u && numSolverBodies <= 4096u && plan.totalManagers <= 1024u);
		const PxU32 setupBlocks = smallSetup ? 1u : PxClamp((PxMax(plan.jointCount, numSolverBodies) + 127u) / 128u, 1u, 32u);
		if (!launchCoop1D(setupFn, 128u, setupBlocks, mJointSetupResidentBlocks, pairParams, "avbdGpuJointSetupCoopLaunch"))
		{
			mCudaContext->setAbortMode(true);
			return false;
		}

		const CUfunction fsInitFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_INIT_COOP);
		if (!launchCoop1D(fsInitFn, 128u, generalBlocks, mFsInitResidentBlocks, pairParams, "avbdGpuFeatherstoneInitCoopLaunch"))
		{
			mCudaContext->setAbortMode(true);
			return false;
		}

		// Autonomous GPU island split: solve all pure rigid-contact islands (pairLane == 0)
		// on the fast 4-iteration lane before running the coupled Featherstone loop.
		dispatchRigidPrimalDualStage(plan);
	}

	const CUfunction fsStepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_COOP);
	const CUfunction fsRefloorFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_REFLOOR);
	const CUfunction fsPrimalColFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_PRIMAL_COLOR);
	const CUfunction fsPrimalTailFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_PRIMAL_TAIL);
	const CUfunction fsRefreshFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_REFRESH);
	const CUfunction fsDualFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STEP_DUAL);
	const CUfunction fsStaticStepHarvestFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_STATIC_STEP_HARVEST);
	const CUfunction fsHarvestFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_HARVEST);
	const CUfunction fsAdaptFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_ADAPT);
	const CUfunction fsSyncFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_SYNC);
	const CUfunction fsCommitFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_FEATHERSTONE_COMMIT);

	const PxReal dt = mSharedDesc->dt;
	const PxReal invDt = mSharedDesc->invDtF32;
	// Shared unified 4-iteration outer budget (AVBD_GPU_ITERATIONS = 4u at default posIters = 4).
	const PxU32 outerIters = PxClamp(plan.maxPositionIterations, AVBD_GPU_ITERATIONS, 16u);
	PxU32 innerSweeps = (plan.jointCount > 0u) ? 4u : 2u;
	const PxU32 artiPreSweeps = (outerIters <= AVBD_GPU_ITERATIONS) ? 2u : 1u;
	nativeJoint::Program stepPairs = makeFeatherstoneStepProgram();
	void* stepParams[] = { &mSolverCoreDescd, &mSharedDescd, &stepPairs, &innerSweeps };
	const PxU32 artiBlocks = PxMax(1u, (plan.nbActiveArticulations + 31u) / 32u);
	const PxU32 linkBlocks = PxMax(1u, (mTotalArtiLinks + 127u) / 128u);
	PxgArticulationCore* artiCore = mGpuContext->getArticulationCore();

	// The existing host partition count identifies same-tree joints without
	// a device readback. Cross-tree and rigid attachments need no projection.
	const bool useNonCoopStep = pureStaticArti || (generalBlocks > 1u && !hasSelfJoints);
	auto emitFeatherstoneOuterLoop = [&]() -> bool
	{
		for (PxU32 it = 0u; it < outerIters; ++it)
		{
			if (pureStaticArti)
			{
				PxU32 doSyncFirst = (it > 0u) ? 1u : 0u;
				PxCudaKernelParam fusedParams[] =
				{
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(doSyncFirst)
				};
				if (mCudaContext->launchKernel(fsStaticStepHarvestFn, linkBlocks, 1, 1, 128u, 1, 1, 0, mStream, fusedParams, sizeof(fusedParams), 0, PX_FL) != CUDA_SUCCESS)
					return false;
			}
			else
			{
				if (!useNonCoopStep)
				{
					if (!launchCoop1D(fsStepFn, 128u, generalBlocks, mFsStepResidentBlocks, stepParams, "avbdGpuFeatherstoneStepCoopLaunch"))
						return false;
				}
				else
				{
					{
						PxCudaKernelParam refloorParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs) };
						if (mCudaContext->launchKernel(fsRefloorFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, refloorParams, sizeof(refloorParams), 0, PX_FL) != CUDA_SUCCESS)
							return false;
					}
					const PxU32 sweeps = PxMax(1u, innerSweeps);
					const PxU32 kWideColors = 2u;
					for (PxU32 sw = 0u; sw < sweeps; ++sw)
					{
						for (PxU32 c = 0u; c < kWideColors; ++c)
						{
							PxU32 colArg = c;
							PxCudaKernelParam colParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(colArg) };
							if (mCudaContext->launchKernel(fsPrimalColFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, colParams, sizeof(colParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						{
							PxU32 startCol = kWideColors;
							PxCudaKernelParam tailParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(startCol) };
							if (mCudaContext->launchKernel(fsPrimalTailFn, 1u, 1, 1, 128u, 1, 1, 0, mStream, tailParams, sizeof(tailParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						if (plan.jointCount > 0u)
						{
							PxCudaKernelParam refParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs) };
							if (mCudaContext->launchKernel(fsRefreshFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, refParams, sizeof(refParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
						{
							PxU32 isLast = (sw + 1u == sweeps) ? 1u : 0u;
							PxCudaKernelParam dualParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd), PX_CUDA_KERNEL_PARAM(stepPairs), PX_CUDA_KERNEL_PARAM(isLast) };
							if (mCudaContext->launchKernel(fsDualFn, generalBlocks, 1, 1, 128u, 1, 1, 0, mStream, dualParams, sizeof(dualParams), 0, PX_FL) != CUDA_SUCCESS)
								return false;
						}
					}
				}

				{
					PxCudaKernelParam harvestParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
					CUresult res = mCudaContext->launchKernel(fsHarvestFn, artiBlocks, 1, 1, 32u, 1, 1, 0, mStream, harvestParams, sizeof(harvestParams), 0, PX_FL);
					if (res != CUDA_SUCCESS)
						return false;
				}
			}

			artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, artiPreSweeps, false, false);

			{
				PxCudaKernelParam adaptParams[] = { PX_CUDA_KERNEL_PARAM(mSharedDescd) };
				CUresult res = mCudaContext->launchKernel(fsAdaptFn, artiBlocks, 1, 1, 32u, 1, 1, 0, mStream, adaptParams, sizeof(adaptParams), 0, PX_FL);
				if (res != CUDA_SUCCESS)
					return false;
			}

			const PxU32 adaptSweeps = (pureStaticArti && (it + 1u < outerIters)) ? 1u : artiPreSweeps;
			artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, adaptSweeps, true, false);

			if (hasSelfJoints)
			{
				PxU32 loopOnly = 0;
				void* loopParams[] = { &mSolverCoreDescd, &mSharedDescd, &stepPairs, &loopOnly };
				if (!launchCoop1D(fsStepFn, 128u, generalBlocks, mFsStepResidentBlocks, loopParams, "avbdGpuFeatherstoneStepCoopLaunch"))
					return false;
				artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, 0u, true, false);
			}

			if (!pureStaticArti && (it + 1u < outerIters))
			{
				PxU32 allowSnap = 1u;
				PxCudaKernelParam syncParams[] =
				{
					PX_CUDA_KERNEL_PARAM(mSharedDescd),
					PX_CUDA_KERNEL_PARAM(allowSnap)
				};
				CUresult res = mCudaContext->launchKernel(fsSyncFn, linkBlocks, 1, 1, 128u, 1, 1, 0, mStream, syncParams, sizeof(syncParams), 0, PX_FL);
				if (res != CUDA_SUCCESS)
					return false;
			}
		}
		return true;
	};

	FsLoopGraphKey graphKey;
	PxMemZero(&graphKey, sizeof(graphKey));
	graphKey.solverCoreDescd = mSolverCoreDescd;
	graphKey.sharedDescd = mSharedDescd;
	graphKey.artiCoreDescd = artiCore->getArticulationCoreDescd();
	graphKey.stepPairs = stepPairs;
	graphKey.generalBlocks = generalBlocks;
	graphKey.artiBlocks = artiBlocks;
	graphKey.linkBlocks = linkBlocks;
	graphKey.nbActiveArticulations = artiCore->getNbActiveArticulations();
	graphKey.outerIters = outerIters;
	graphKey.innerSweeps = innerSweeps;
	graphKey.hasJoints = (plan.jointCount > 0u) ? 1u : 0u;
	graphKey.hasSelfJoints = hasSelfJoints ? 1u : 0u;
	graphKey.pureStaticArti = pureStaticArti ? 1u : 0u;
	graphKey.hasTendonsOrMimics = artiCore->hasAvbdTendonsOrMimics() ? 1u : 0u;
	graphKey.artiBias = artiBias;

	bool launchedViaGraph = false;
	const bool canCaptureGraph = (generalBlocks == 1u) || useNonCoopStep;
	if (!mFsLoopGraphValid || memcmp(&mFsLoopGraphKey, &graphKey, sizeof(FsLoopGraphKey)) != 0)
	{
		releaseFsLoopGraph();
		if (canCaptureGraph &&
			cuStreamBeginCapture(mStream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS)
		{
			const bool recOk = emitFeatherstoneOuterLoop();
			CUgraph capturedGraph = NULL;
			const CUresult endRes = cuStreamEndCapture(mStream, &capturedGraph);
			if (recOk && endRes == CUDA_SUCCESS && capturedGraph != NULL)
			{
				CUgraphExec exec = NULL;
				if (cuGraphInstantiate(&exec, capturedGraph, 0ull) == CUDA_SUCCESS && exec != NULL)
				{
					mFsLoopGraphExec = exec;
					mFsLoopGraphKey = graphKey;
					mFsLoopGraphValid = true;
				}
			}
			if (capturedGraph != NULL)
				cuGraphDestroy(capturedGraph);
		}
	}

	if (mFsLoopGraphValid && mFsLoopGraphExec != NULL)
	{
		if (cuGraphLaunch(reinterpret_cast<CUgraphExec>(mFsLoopGraphExec), mStream) == CUDA_SUCCESS)
			launchedViaGraph = true;
		else
			releaseFsLoopGraph();
	}

	if (!launchedViaGraph)
	{
		if (!emitFeatherstoneOuterLoop())
		{
			mCudaContext->setAbortMode(true);
			return false;
		}
	}

	{
		const PxU32 commitBlocks = PxClamp((PxMax(numSolverBodies, plan.jointCount) + 127u) / 128u, 1u, 64u);
		PxCudaKernelParam commitParams[] =
		{
			PX_CUDA_KERNEL_PARAM(mSolverCoreDescd),
			PX_CUDA_KERNEL_PARAM(mSharedDescd),
			PX_CUDA_KERNEL_PARAM(mPairs)
		};
		CUresult res = mCudaContext->launchKernel(fsCommitFn, commitBlocks, 1, 1, 128u, 1, 1, 0, mStream, commitParams, sizeof(commitParams), 0, PX_FL);
		if (res != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuFeatherstoneCommitLaunch fail!!\n");
	}

	artiCore->saveVelocities();
	const PxU32 velSweeps = (pureStaticArti && plan.maxPositionIterations <= 4u) ? 1u : 2u;
	artiCore->solveAvbdInternalAndFlush(dt, invDt, artiBias, mSharedDescd, velSweeps, false, true);
	return true;
}

bool PxgAvbdCudaSolverCore::dispatchNativeJointsStage(const GpuStepPlan& plan)
{
	const PxU32 numSolverBodies = plan.numSolverBodies;
	mPairs.pre = reinterpret_cast<const PxgPrePrepDesc*>(mPrePrepDescd);
	void* pairParams[] = { &mSolverCoreDescd, &mSharedDescd, &mPairs };

	const CUfunction setupFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_JOINT_SETUP_COOP);
	const bool smallSetup = (plan.jointCount <= 1024u && numSolverBodies <= 4096u && plan.totalManagers <= 1024u);
	const PxU32 setupBlocks = smallSetup ? 1u : PxClamp((PxMax(plan.jointCount, numSolverBodies) + 127u) / 128u, 1u, 32u);
	if (!launchCoop1D(setupFn, 128u, setupBlocks, mJointSetupResidentBlocks, pairParams, "avbdGpuJointSetupCoopLaunch"))
	{
		mCudaContext->setAbortMode(true);
		return false;
	}

	if (plan.jointCount > 0u || plan.nbActiveArticulations > 0u)
	{
		const bool hostGuaranteedGeneral = (mPairs.staticCount > 0u || mPairs.artiExtJointCount > 0u || plan.nbActiveArticulations > 0u);
		if (plan.jointCount > 0u && !hostGuaranteedGeneral)
		{
			const CUfunction pairFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_ACTIVE_PAIRS);
			const PxU32 pairBlocks = (plan.jointCount <= 128u && plan.totalManagers <= 512u) ? 1u
				: PxClamp((PxMax(plan.jointCount, plan.totalManagers) + 127u) / 128u, 1u, 96u);
			if (!launchCoop1D(pairFn, 128u, pairBlocks, mPairResidentBlocks, pairParams, "avbdGpuActivePairs"))
			{
				mCudaContext->setAbortMode(true);
				return false;
			}

			const CUfunction coupledFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_COUPLED_JOINT_COOP);
			const PxU32 coupledBlocks = (plan.jointCount <= 4u && plan.totalManagers <= 32u) ? 1u
				: PxClamp(PxMax(plan.jointCount, (plan.totalManagers + 31u) / 32u), 1u, 48u);
			if (!launchCoop1D(coupledFn, 128u, coupledBlocks, mCoupledJointResidentBlocks, pairParams, "avbdGpuCoupledJointCoopLaunch"))
			{
				mCudaContext->setAbortMode(true);
				return false;
			}
		}

		const PxU32 genWork = PxMax(numSolverBodies, PxMax(plan.jointCount, plan.totalManagers));
		const PxU32 minGenBlocks = (genWork >= 768u) ? 24u : 1u;
		const PxU32 generalBlocks = (genWork <= 256u) ? 1u : PxClamp((genWork + 127u) / 128u, minGenBlocks, 96u);

		const CUfunction generalFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_GENERAL_JOINT_COOP);
		if (!launchCoop1D(generalFn, 128u, generalBlocks, mGeneralJointResidentBlocks, pairParams, "avbdGpuGeneralJointCoopLaunch"))
		{
			mCudaContext->setAbortMode(true);
			return false;
		}
	}
	return true;
}

void PxgAvbdCudaSolverCore::dispatchRigidPrimalDualStage(const GpuStepPlan& plan)
{
	const CUfunction primalDualFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_PRIMAL_DUAL_COOP);
	const bool smallPrimal = (plan.nbDynamicBodies <= 512u && plan.totalManagers <= 1536u);
	const PxU32 numSolverBodies = plan.numSolverBodies;
	const PxU32 useSharedPose = (smallPrimal && numSolverBodies <= AVBD_GPU_SHARED_VEL_MAX_BODIES) ? 1u : 0u;
	const PxU32 primalBlockDim = smallPrimal ? AVBD_GPU_BLOCK_DIM : AVBD_GPU_PRIMAL_BLOCK_DIM;
	const PxU32 sharedPoseBytes = useSharedPose ? (numSolverBodies * sizeof(AvbdGpuLivePose)) : 0u;
	const PxU32 work = plan.nbDynamicBodies;
	const PxU32 minBlocks = (plan.nbDynamicBodies >= 1024u) ? 24u : ((plan.nbDynamicBodies >= 256u) ? 16u : 1u);
	const PxU32 maxBlocks = (plan.nbDynamicBodies <= 4096u) ? 24u : 96u;
	const PxU32 wantedBlocks = smallPrimal ? 1u : PxClamp((work + primalBlockDim - 1u) / primalBlockDim, minBlocks, maxBlocks);
	PxU32 shPoseFlag = useSharedPose;
	void* args[] = { &mSolverCoreDescd, &mSharedDescd, &shPoseFlag };
	launchCoop1D(primalDualFn, primalBlockDim, wantedBlocks, mPrimalResidentBlocks, args, "avbdGpuPrimalDualCoopLaunch", sharedPoseBytes);
}

void PxgAvbdCudaSolverCore::ensureVelocitySharedMemoryBudget(CUfunction velSolveFn)
{
	if (mVelMaxDynamicSharedBytes != 0u)
		return;
	int maxOptIn = 48 * 1024;
	int staticBytes = 0;
	cuDeviceGetAttribute(&maxOptIn, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, mCudaContextManager->getDevice());
	cuFuncGetAttribute(&staticBytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, velSolveFn);
	const int safeBudget = (maxOptIn > staticBytes + 1024) ? (maxOptIn - staticBytes - 1024) : (48 * 1024);
	const PxU32 perBodyBytes = PxU32(sizeof(Dy::AvbdVelocityPair) + sizeof(PxU32));
	const PxU32 optInCap = AVBD_GPU_SHARED_VEL_OPTIN_MAX_BODIES * perBodyBytes + 16u;
	const PxU32 targetOptIn = PxMin(PxU32(safeBudget), optInCap);
	if (targetOptIn > 48u * 1024u &&
		cuFuncSetAttribute(velSolveFn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, int(targetOptIn)) == CUDA_SUCCESS)
	{
		mVelMaxDynamicSharedBytes = targetOptIn;
	}
	else
	{
		mVelMaxDynamicSharedBytes = PxMin(PxU32(safeBudget), AVBD_GPU_SHARED_VEL_MAX_BODIES * perBodyBytes + 16u);
	}
}

void PxgAvbdCudaSolverCore::dispatchVelocitySolveStage(const GpuStepPlan& plan)
{
	// Ordinary Launch 2: Velocity Start -> Split Velocity Prepare -> Active Row Counting.
	{
		const CUfunction velPrepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_VELOCITY_PREPARE);
		const PxU32 work = PxMax(plan.numSolverBodies, plan.totalManagers * 4u);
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

	if (plan.hasDenseJointInput)
		return; // no active contact velocity rows

	// Cooperative Launch 3: Coalesced Active-Only Partitioned Velocity Solve -> Writeback.
	{
		const CUfunction velSolveFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_VELOCITY_SOLVE_COOP);
		ensureVelocitySharedMemoryBudget(velSolveFn);

		const PxU32 numSolverBodies = plan.numSolverBodies;
		const PxU32 velBytesAligned = (numSolverBodies * PxU32(sizeof(Dy::AvbdVelocityPair)) + 15u) & ~15u;
		const PxU32 sharedBytesNeeded = velBytesAligned + numSolverBodies * PxU32(sizeof(PxU32));
		const bool singleBlockVel = (plan.nbDynamicBodies <= AVBD_GPU_SHARED_VEL_OPTIN_MAX_BODIES &&
			plan.totalManagers <= 16384u && sharedBytesNeeded <= mVelMaxDynamicSharedBytes);
		const PxU32 useSharedVel = singleBlockVel ? 1u : 0u;
		const PxU32 velBlockDim = singleBlockVel ? AVBD_GPU_VEL_SINGLE_BLOCK_DIM : AVBD_GPU_VEL_BLOCK_DIM;
		const PxU32 sharedBytes = useSharedVel ? sharedBytesNeeded : 0u;
		const PxU32 maxVelBlocks = (plan.nbDynamicBodies <= 4096u) ? 24u : 96u;
		const PxU32 work = PxMax(numSolverBodies, plan.totalManagers);
		const PxU32 wantedBlocks = singleBlockVel ? 1u : PxClamp((work + velBlockDim - 1u) / velBlockDim, 1u, maxVelBlocks);
		PxU32 shVelFlag = useSharedVel;
		void* args[] = { &mPrepareDescd, &mSolverCoreDescd, &mSharedDescd, &shVelFlag };
		launchCoop1D(velSolveFn, velBlockDim, wantedBlocks, mVelResidentBlocks, args, "avbdGpuVelocitySolveCoopLaunch", sharedBytes);
#if AVBD_GPU_DEBUG
		if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after avbdGpuVelocitySolveCoopLaunch!\n");
#endif
	}
}

void PxgAvbdCudaSolverCore::solveContactMultiBlockParallel(PxgIslandContext* islandContexts, const PxU32 numIslands, const PxU32 /*maxPartitions*/,
	Cm::PinnableArray<PxU32>& /*constraintsPerPartition*/, Cm::PinnableArray<PxU32>& /*artiConstraintsPerPartition*/, const PxVec3& gravity,
	const bool /*solveArticulationContactLast*/)
{
	PX_PROFILE_ZONE("AvbdGpu.Solve", 0);

	const GpuStepPlan plan = buildStepPlan();
	const PxReal artiBias = (islandContexts && numIslands > 0u)
		? islandContexts[0].mBiasCoefficients.articulation : 0.8f;

	if (plan.hasPreparedNodal || plan.hasActiveParticles)
	{
		if (!dispatchUnifiedNodalCoupledStage(plan, gravity, artiBias))
			return;
		if (plan.nbDynamicBodies > 0u)
			dispatchVelocitySolveStage(plan);
		return;
	}

	if (plan.nbDynamicBodies == 0u)
		return;

	// Cooperative Launch 1: Route-specific Primal + Dual AVBD stage.
	switch (plan.route)
	{
	case eGPU_ROUTE_FEATHERSTONE_RC:
		if (!dispatchFeatherstoneCoupledStage(plan, artiBias))
			return;
		break;
	case eGPU_ROUTE_NATIVE_JOINTS_ABC:
		if (!dispatchNativeJointsStage(plan))
			return;
		break;
	case eGPU_ROUTE_RIGID_ONLY:
	default:
		dispatchRigidPrimalDualStage(plan);
		break;
	}
#if AVBD_GPU_DEBUG
	if (mCudaContext->streamSynchronize(mStream) != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU sync fail after primal/dual stage!\n");
#endif

	dispatchVelocitySolveStage(plan);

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
	if (mSurface->failed)
		return;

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

	const PxU32 nbBlocks = (nbSolverBodies > offset)
		? ((nbSolverBodies - offset + PxgKernelBlockDim::INTEGRATE_CORE_PARALLEL - 1u) / PxgKernelBlockDim::INTEGRATE_CORE_PARALLEL)
		: 0u;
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

void PxgAvbdCudaSolverCore::prepareEmbeddedFrame(PxgSolverCore& primaryCore, bool isTGS, PxU32 bodyOffset, PxU32 nbSolverBodies,
	PxReal stepDt, PxReal totalDt, PxReal lengthScale)
{
	PX_PROFILE_ZONE("AvbdGpu.EmbeddedPrepareFrame", 0);
	mEmbeddedActive = false;
	if (!mIsEmbedded || !mEmbeddedSharedDescHost || nbSolverBodies == 0u || totalDt <= 0.0f || stepDt <= 0.0f)
		return;

	mStream = primaryCore.getStream();

	PxgSimulationController* simController = mGpuContext->getSimulationController();
	PxgBodySimManager& bodySimManager = simController->getBodySimManager();
	PxgJointManager& jointManager = simController->getJointManager();

	const PxU32 rigidJointCount = mGpuContext->mIncrementalPartition.getTotalConstraints() + bodySimManager.mTotalStaticRBJoints;
	if (rigidJointCount == 0u)
		return;

	if (mGpuContext->mRigidJointDataChanged)
		++mPairs.revision;

	const PxU32 gpuRigidJoints = jointManager.getGpuNbRigidConstraints();
	const PxU32 cpuRigidJoints = jointManager.getCpuNbRigidConstraints();
	const PxU32 writeBackCount = mGpuContext->getConstraintWriteBackPool().size();
	const PxU32 constantDataCount = mGpuContext->mIncrementalPartition.getSolverConstants().size();
	const PxU32 npIndexArraySize = mGpuContext->mIncrementalPartition.getNpIndexArray().size();
	const PxU32 partitionIndexDataCount = mGpuContext->mIncrementalPartition.getPartitionIndexArray().size();
	const PxU32 nbNodes = mGpuContext->mIslandIds.size();

	const PxU32 safeBodies = PxMax(1u, nbSolverBodies);
	const PxU32 safeJoints = PxMax(1u, rigidJointCount);
	const PxU32 maxGenRefs = PxMax(1u, safeJoints * 2u);

	mNumRigidBodies = nbSolverBodies;
	mTotalBodies = nbSolverBodies;

	mAvbdLivePoses.allocate(sizeof(AvbdGpuLivePose) * safeBodies, PX_FL);
	mAvbdBodiesPrimal.allocate(sizeof(AvbdGpuBodyPrimal) * safeBodies, PX_FL);
	mAvbdBodiesCold.allocate(sizeof(AvbdGpuBodyCold) * safeBodies, PX_FL);
	mEmbedBodies.allocate(sizeof(nativeJoint::EmbeddedBody) * safeBodies, PX_FL);

	const PxU32 neededHist = PxMax(writeBackCount, gpuRigidJoints);
	if (neededHist > mHistorySlots)
	{
		mPairHistory.allocateCopyOldDataZeroNewAsync(neededHist * sizeof(nativeJoint::History), mCudaContext, mStream, PX_FL);
		mHistorySlots = neededHist;
	}

	bindGeneralJointDeviceBuffers(safeJoints, safeBodies, maxGenRefs);
	mEmbedJointExtra.allocate(safeJoints * sizeof(nativeJoint::EmbeddedJointExtra), PX_FL);

	mPairs.pre = reinterpret_cast<const PxgPrePrepDesc*>(primaryCore.getPrePrepDescDeviceptr());
	mPairs.history = reinterpret_cast<nativeJoint::History*>(mPairHistory.getDevicePtr());
	mPairs.state = reinterpret_cast<nativeJoint::DeviceState*>(mPairState.getDevicePtr());
	mPairs.embedBodies = reinterpret_cast<nativeJoint::EmbeddedBody*>(mEmbedBodies.getDevicePtr());
	mPairs.embedExtra = reinterpret_cast<nativeJoint::EmbeddedJointExtra*>(mEmbedJointExtra.getDevicePtr());
	mPairs.historySlots = mHistorySlots;
	mPairs.dense = 0u;
	mPairs.nodes = nbNodes;
	mPairs.edges = PxMin(PxMin(constantDataCount, npIndexArraySize), partitionIndexDataCount);
	mPairs.writebacks = writeBackCount;
	mPairs.rigidJointCount = rigidJointCount;
	mPairs.staticCount = bodySimManager.mTotalStaticRBJoints;
	mPairs.artiExtJointCount = 0u;
	mPairs.artiIntJointCount = 0u;
	mPairs.count = rigidJointCount;
	mPairs.totalRigidJoints = gpuRigidJoints + cpuRigidJoints;
	mPairs.totalArtiJoints = 0u;
	mPairs.unsupported = 0u;

	PxgConstantData cData = {};
	cData.dt = totalDt;
	cData.invDtF32 = 1.0f / totalDt;

	PxMemZero(mEmbeddedSharedDescHost, sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>));
	constructSolverSharedDesc(*mEmbeddedSharedDescHost, cData, lengthScale, NULL, NULL, NULL);
	mEmbeddedSharedDescHost->dt = totalDt;
	mEmbeddedSharedDescHost->invDtF32 = 1.0f / totalDt;
	mEmbeddedSharedDescHost->stepDt = stepDt;
	mEmbeddedSharedDescHost->stepInvDtF32 = 1.0f / stepDt;
	mEmbeddedSharedDescHost->iterativeData.bodyOffset = bodyOffset;
	mEmbeddedSharedDescHost->iterativeData.numRigidBodies = nbSolverBodies;
	mEmbeddedSharedDescHost->iterativeData.totalBodies = nbSolverBodies;

	mCudaContext->memcpyHtoDAsync(mEmbeddedSharedDescDev.getDevicePtr(), mEmbeddedSharedDescHost,
		sizeof(PxgSolverSharedDesc<IterativeSolveDataAvbd>), mStream);

	CUdeviceptr solverCoreDescd = primaryCore.getSolverCoreDescDeviceptr();
	CUdeviceptr embeddedSharedDescd = mEmbeddedSharedDescDev.getDevicePtr();
	PxU32 isTgsU32 = isTGS ? 1u : 0u;
	PxU32 bodyOffsetArg = bodyOffset;
	PxU32 nbBodiesArg = nbSolverBodies;

	const CUfunction prepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_EMBEDDED_PREPARE_COOP);
	const PxU32 work = PxMax(nbSolverBodies, rigidJointCount);
	const PxU32 nbBlocks = (work <= 256u) ? 1u : PxClamp((work + 127u) / 128u, 1u, 32u);
	void* args[] = { &solverCoreDescd, &embeddedSharedDescd, &mPairs, &isTgsU32, &bodyOffsetArg, &nbBodiesArg };
	if (launchCoop1D(prepFn, 128u, nbBlocks, mEmbedPrepareResidentBlocks, args, "avbdGpuEmbeddedPrepareCoop"))
		mEmbeddedActive = true;
}

void PxgAvbdCudaSolverCore::solveEmbeddedStep(PxgSolverCore& primaryCore, CUdeviceptr primaryVelPool,
	bool isTGS, PxU32 iterIdx, PxU32 posIters)
{
	PX_PROFILE_ZONE("AvbdGpu.EmbeddedStep", 0);
	if (!mEmbeddedActive)
		return;

	mStream = primaryCore.getStream();
	CUdeviceptr solverCoreDescd = primaryCore.getSolverCoreDescDeviceptr();
	CUdeviceptr embeddedSharedDescd = mEmbeddedSharedDescDev.getDevicePtr();
	PxU32 isTgsU32 = isTGS ? 1u : 0u;
	PxU32 iterIdxArg = iterIdx;
	PxU32 posItersArg = posIters;

	const CUfunction stepFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_EMBEDDED_STEP_COOP);
	const PxU32 work = PxMax(mTotalBodies, mPairs.rigidJointCount);
	const PxU32 nbBlocks = (work <= 256u) ? 1u : PxClamp((work + 127u) / 128u, 1u, 32u);
	void* args[] = { &solverCoreDescd, &primaryVelPool, &embeddedSharedDescd, &mPairs, &isTgsU32, &iterIdxArg, &posItersArg };
	launchCoop1D(stepFn, 128u, nbBlocks, mEmbedStepResidentBlocks, args, "avbdGpuEmbeddedStepCoop");
}

void PxgAvbdCudaSolverCore::solveEmbeddedVelIter(PxgSolverCore& primaryCore, CUdeviceptr primaryVelPool, bool isTGS)
{
	PX_PROFILE_ZONE("AvbdGpu.EmbeddedVelIter", 0);
	if (!mEmbeddedActive)
		return;

	mStream = primaryCore.getStream();
	CUdeviceptr solverCoreDescd = primaryCore.getSolverCoreDescDeviceptr();
	CUdeviceptr embeddedSharedDescd = mEmbeddedSharedDescDev.getDevicePtr();
	PxU32 isTgsU32 = isTGS ? 1u : 0u;

	const CUfunction velFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_EMBEDDED_VEL_ITER_COOP);
	const PxU32 work = PxMax(mTotalBodies, mPairs.rigidJointCount);
	const PxU32 nbBlocks = (work <= 256u) ? 1u : PxClamp((work + 127u) / 128u, 1u, 32u);
	void* args[] = { &solverCoreDescd, &primaryVelPool, &embeddedSharedDescd, &mPairs, &isTgsU32 };
	launchCoop1D(velFn, 128u, nbBlocks, mEmbedVelResidentBlocks, args, "avbdGpuEmbeddedVelIterCoop");
}

void PxgAvbdCudaSolverCore::writebackEmbeddedAndSaveHistory(PxgSolverCore& primaryCore)
{
	PX_PROFILE_ZONE("AvbdGpu.EmbeddedWriteback", 0);
	if (!mEmbeddedActive || mPairs.rigidJointCount == 0u)
		return;

	mStream = primaryCore.getStream();
	CUdeviceptr solverCoreDescd = primaryCore.getSolverCoreDescDeviceptr();
	CUdeviceptr embeddedSharedDescd = mEmbeddedSharedDescDev.getDevicePtr();

	const CUfunction wbFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_EMBEDDED_WRITEBACK);
	const PxU32 nbBlocks = (mPairs.rigidJointCount + 127u) / 128u;
	PxCudaKernelParam wbParams[] =
	{
		PX_CUDA_KERNEL_PARAM(solverCoreDescd),
		PX_CUDA_KERNEL_PARAM(embeddedSharedDescd),
		PX_CUDA_KERNEL_PARAM(mPairs)
	};
	CUresult res = mCudaContext->launchKernel(wbFn, nbBlocks, 1, 1, 128u, 1, 1, 0, mStream, wbParams, sizeof(wbParams), 0, PX_FL);
	if (res != CUDA_SUCCESS)
		PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "AVBD GPU avbdGpuEmbeddedWritebackLaunch fail!!\n");
	mEmbeddedActive = false;
}

void PxgAvbdCudaSolverCore::getDataStreamBase(void*& contactStreamBase, void*& patchStreamBase, void*& forceAndIndexStreamBase)
{
	contactStreamBase = reinterpret_cast<void*>(mCompressedContacts.getDevicePtr());
	patchStreamBase = reinterpret_cast<void*>(mCompressedPatches.getDevicePtr());
	forceAndIndexStreamBase = reinterpret_cast<void*>(mForceBuffer.getDevicePtr());
}
