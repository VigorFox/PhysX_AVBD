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
// Copyright (c) 2004-2008 AGEIA Technologies, Inc. All rights reserved.
// Copyright (c) 2001-2004 NovodeX AG. All rights reserved.

#include "PxgFEMClothCore.h"
#include <cstdlib>
#include <cstdio>
#include "CudaKernelWrangler.h"
#include "DyDeformableSurface.h"
#include "GuTriangleMesh.h"
#include "PxgArticulationCore.h"
#include "PxgContext.h"
#include "PxgCudaBroadPhaseSap.h"
#include "PxgSimulationCore.h"
#include "PxgCudaSolverCore.h"
#include "PxgCudaUtils.h"
#include "PxgCudaHelpers.h"
#include "PxgFEMCloth.h"
#include "PxgFEMClothCoreKernelIndices.h"
#include "PxgKernelIndices.h"
#include "PxgKernelWrangler.h"
#include "PxgNarrowphaseCore.h"
#include "PxgNpKernelIndices.h"
#include "PxgNphaseImplementationContext.h"
#include "PxgPBDParticleSystemCore.h"
#include "PxgRadixSortKernelIndices.h"
#include "PxgSimulationController.h"
#include "PxgSoftBodyCoreKernelIndices.h"
#include "PxsContext.h"
#include "common/PxProfileZone.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "foundation/PxAssert.h"

#include "PxDeformableSurfaceFlag.h"
#include "PxsRigidBody.h"
#include "PxsTransformCache.h"
#include "PxvGeometry.h"
#include "PxgShapeSimManager.h"
#include "PxShape.h"
#include "geometry/PxSphereGeometry.h"
#include "geometry/PxPlaneGeometry.h"
#include "geometry/PxCapsuleGeometry.h"
#include "geometry/PxBoxGeometry.h"
#include "foundation/PxHashSet.h"
#include <algorithm>
#include "avbd/surface/SurfaceBasisCook.h"

#define CLOTH_GPU_DEBUG 0

namespace physx
{
	extern "C" void initFEMClothKernels0();
	extern "C" void initFEMClothKernels1();
	extern "C" void initFEMClothKernels2();

	void createPxgFEMCloth()
	{
	#if !PX_PHYSX_GPU_EXPORTS && !defined(PX_PHYSX_NO_CUDA)
		// this call is needed to force PhysXSimulationControllerGpu linkage as Static Library!
		initFEMClothKernels0();
		initFEMClothKernels1();
		initFEMClothKernels2();
	#endif
	}

	PxgFEMClothCore::PxgFEMClothCore(PxgCudaKernelWranglerManager* gpuKernelWrangler,
									 PxCudaContextManager* cudaContextManager,
									 PxgAllocatorDesc& allocDesc, PxgSimulationController* simController,
									 PxgGpuContext* gpuContext, PxU32 maxContacts, const PxU32 collisionStackSize, bool isTGS)
	: PxgFEMCore(gpuKernelWrangler, cudaContextManager, allocDesc, simController, gpuContext, maxContacts, collisionStackSize,
				 isTGS, PxsHeapStats::eSHARED_FEMCLOTH), 
		mUpdateClothContactPairs(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mSolveRigidEvent(NULL),
		mConstraintPrepParticleEvent(NULL),
		mSolveParticleEvent(NULL),
		mPostSolveCallback(NULL),
		mIsAVBD(gpuContext ? (gpuContext->getSolverType() == PxSolverType::eAVBD) : false),
		mAvbdCacheValid(false),
		mAvbdHasPrevStep(false),
		mAvbdTotalVerts(0),
		mAvbdTotalTris(0),
		mAvbdTotalHinges(0),
		mAvbdMaxColors(0),
		mAvbdGlobalDescBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdClothMetasBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdClothIdToSlotBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdXStartBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdXHatBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdXDcdBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdXColorSnapBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdMinBoundBitsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertColorsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdColorVertOrderBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdTriVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdTriDmInvBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdTriMatBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertTriOffsetsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertTriRefsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdHingeVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdHingeRestBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertHingeOffsetsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertHingeRefsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertTetherOffsetsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdTetherDataBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdBasisDataBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdBasisScratchBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdSweepBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertContactCountsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdVertContactRefsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcCountsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcWeightsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcNormalC0Buf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcTan0MuBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcTan1RadiusBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcRigidSlipStiffBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcDualStateBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcRigidMetaBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdObstaclesBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdObstacleDualStateBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdHandledObsNodesBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdBpContactDistBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdNpContactDistBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mAvbdOgcCapacity(0),
		mAvbdMaxContactsPerVert(64),
		mAvbdMaxObsPerVert(8),
		mAvbdObstacleCapacity(0),
		mAvbdNbObstacles(0),
		mOgcCacheValid(false),
		mOgcHasValidEpoch(false),
		mOgcTotalVerts(0),
		mOgcMaxTris(0),
		mOgcCachedTotalCloths(0),
		mOgcPairCapacity(0),
		mOgcActiveSlot(0),
		mOgcDirtyStamp(0),
		mOgcNbLeaves(0),
		mOgcMaxDirtyVerts(0),
		mOgcMaxDirtyTris(0),
		mOgcVertBaseBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcClothInfoBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcLeafListBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcVertBoundBitsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcPairVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcPairWeightsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcActiveVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcActiveRhsActWBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcActiveInvMassBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcPairNormalRadiusBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcPairCountBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcRefitPosBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcCheckedPosBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcShellMotionBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcMembraneStencilBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcMembranePredictBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcHingeBoundsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcDirtyMetaBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcDirtyVertsBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcEscapedLeavesBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH),
		mOgcWarmIndicesBuf(allocDesc.deviceAlloc, PxsHeapStats::eSHARED_FEMCLOTH)
	{
		mCudaContextManager->acquireContext();
		mGpuContext->mGpuFEMClothCore = this;
		if (mIsAVBD && !mCudaContext->isCudaBackend())
			mContactCountsPrevTimestep.resize(ContactCounts::eCOUNT + 4u, 0u);

		int leastPriority, mostPriority;
		mCudaContext->ctxGetStreamPriorityRange(&leastPriority, &mostPriority);

		mCudaContext->streamCreateWithPriority(&mStream, CU_STREAM_NON_BLOCKING, leastPriority);

		mUpdateClothContactPairs.allocate(sizeof(PxU32), PX_FL);

		// Currently unused.
		//mFemConstraintBuf.allocate(((maxContacts + 31) / 32) * sizeof(PxgClothConstraintBlock), PX_FL);

		mCudaContext->eventCreate(&mSolveRigidEvent, CU_EVENT_DISABLE_TIMING);
		mCudaContext->eventCreate(&mConstraintPrepParticleEvent, CU_EVENT_DISABLE_TIMING);
		mCudaContext->eventCreate(&mSolveParticleEvent, CU_EVENT_DISABLE_TIMING);

		mCudaContextManager->releaseContext();
	}

	PxgFEMClothCore::~PxgFEMClothCore()
	{
		mCudaContextManager->acquireContext();

		mCudaContext->eventDestroy(mSolveRigidEvent);
		mSolveRigidEvent = NULL;

		mCudaContext->eventDestroy(mConstraintPrepParticleEvent);
		mConstraintPrepParticleEvent = NULL;

		mCudaContext->eventDestroy(mSolveParticleEvent);
		mSolveParticleEvent = NULL;

		releaseAvbdClothCache();
		releaseOgcClothCache();

		mCudaContextManager->releaseContext();
	}

	void PxgFEMClothCore::preIntegrateSystems(PxU32 nbActiveFEMCloths, const PxVec3& gravity, PxReal dt)
	{
		// integrateSystems run on the broad phase stream so we don't need to have an extra event to sync in updateBounds
		CUstream bpStream = mGpuContext->mGpuBp->getBpStream();
		PxgSimulationCore* core = mSimController->getSimulationCore();

		PxgCudaBuffer& femClothsBuffer = core->getFEMClothBuffer();
		PxgFEMCloth* femClothsd = reinterpret_cast<PxgFEMCloth*>(femClothsBuffer.getDevicePtr());
		PxU32* activeIndices = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());
		const PxU32 maxClothVerts = core->getMaxClothVerts();

		preIntegrateSystem(femClothsd, activeIndices, nbActiveFEMCloths, maxClothVerts, gravity, dt, bpStream);
	}

	void PxgFEMClothCore::preIntegrateSystem(PxgFEMCloth* femClothsd, PxU32* activeFemCloths, PxU32 nbActiveFemCloths,
											 PxU32 maxVertices, const PxVec3& gravity, PxReal dt, CUstream bpStream)
	{
		if(nbActiveFemCloths)
		{
			const PxU32 totalNumFemCloths = mGpuContext->getSimulationCore()->getNumTotalFEMCloths();

			// mSpeculativeCCDContactOffset is used for refitting the bound.
			// Note: Contact distance is *not* affected by mSpeculativeCCDContactOffset, as it can easily lead to contact buffer overflow.
			mSpeculativeCCDContactOffset.allocate(totalNumFemCloths * sizeof(PxReal), PX_FL);

			// Initialize mSpeculativeCCDContactOffset.
			PxgDevicePointer<PxReal> speculativeCCDContactOffsetd = mSpeculativeCCDContactOffset.getTypedDevicePtr();
			mCudaContext->memsetD32Async(speculativeCCDContactOffsetd.mPtr, 0, totalNumFemCloths * sizeof(PxReal) / sizeof(PxU32), bpStream);

			const bool externalForcesEveryTgsIterationEnabled = mGpuContext->isExternalForcesEveryTgsIterationEnabled() && mGpuContext->isTGS();

			PxgSimulationCore* core = mSimController->getSimulationCore();
			const PxU32 nbCollisionPairUpdatesPerTimestep = mIsTGS ? core->getMaxNbCollisionPairUpdatesPerTimestep() : 1;

			// If nbCollisionPairUpdatesPerTimestep is zero, update collision pairs adaptively and automatically. 
			// Otherwise, update the contact pairs "nbCollisionPairUpdatesPerTimestep" times per time step.
			const bool adaptiveCollisionPairUpdate = nbCollisionPairUpdatesPerTimestep == 0 || mGpuContext->getSolverType()==PxSolverType::eAVBD;

			PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();
			
			PxgDevicePointer<PxU32> VTContactCountsd = mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxU32> EEContactCountsd = mEEContactCountBuffer.getTypedDevicePtr();

			if (mIsAVBD && !mCudaContext->isCudaBackend())
			{
				if (ensureAvbdClothCache(gravity, dt, false))
				{
					CUfunction avbdPreIntFn =
						mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_PREINTEGRATE);
					CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();
					const PxU32 numThreads = 256u;
					const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + numThreads - 1u) / numThreads);
					PxCudaKernelParam kernelParams[] = {
						PX_CUDA_KERNEL_PARAM(avbdDescd),
						PX_CUDA_KERNEL_PARAM(speculativeCCDContactOffsetd),
						PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
						PX_CUDA_KERNEL_PARAM(VTContactCountsd),
						PX_CUDA_KERNEL_PARAM(EEContactCountsd)
					};
					CUresult result = mCudaContext->launchKernel(avbdPreIntFn, numBlocks, 1, 1, numThreads, 1, 1, 0, bpStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				}
				return;
			}

			CUfunction preIntegrateKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_PREINTEGRATION);

			const PxU32 numThreadsPerWarp = 32;
			const PxU32 numWarpsPerBlock = PxgFEMClothKernelBlockDim::CLOTH_PREINTEGRATION / numThreadsPerWarp;
			const PxU32 numBlocks = (maxVertices + PxgFEMClothKernelBlockDim::CLOTH_PREINTEGRATION - 1) /
									PxgFEMClothKernelBlockDim::CLOTH_PREINTEGRATION;

			const bool keepStepStartPose = mIsTGS || mIsAVBD;
			PxCudaKernelParam kernelParams[] =
			{ 
				PX_CUDA_KERNEL_PARAM(femClothsd), 
				PX_CUDA_KERNEL_PARAM(activeFemCloths),
				PX_CUDA_KERNEL_PARAM(gravity),
				PX_CUDA_KERNEL_PARAM(dt),
				PX_CUDA_KERNEL_PARAM(keepStepStartPose),
				PX_CUDA_KERNEL_PARAM(speculativeCCDContactOffsetd),
				PX_CUDA_KERNEL_PARAM(externalForcesEveryTgsIterationEnabled),
				PX_CUDA_KERNEL_PARAM(adaptiveCollisionPairUpdate),
				PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
				PX_CUDA_KERNEL_PARAM(VTContactCountsd),
				PX_CUDA_KERNEL_PARAM(EEContactCountsd)
			};

			CUresult result = mCudaContext->launchKernel(preIntegrateKernelFunction, numBlocks, nbActiveFemCloths, 1, numThreadsPerWarp,
														 numWarpsPerBlock, 1, 0, bpStream, kernelParams, sizeof(kernelParams), 0, PX_FL);

			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			// AVBD uses the swept search radius with one DCD refresh per step.
			if (mIsAVBD && mCudaContext->isCudaBackend() &&
				mCudaContext->memsetD8Async(updateClothContactPairsd.mPtr, 1, 1, bpStream) != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "CUDA surface bound refresh failed.");
	#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(bpStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_preIntegrateLaunch kernel fail!\n");
	#endif

			prepareOgcClothRigidDistances(bpStream);
		}
	}

	void PxgFEMClothCore::prepRigidAttachmentConstraints(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd, PxReal /*invDt*/,
		PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream stream)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();

		const PxU32 nbRigidAttachments = simCore->getNbActiveRigidClothAttachments();

		if(nbRigidAttachments)
		{
			PxgDevicePointer<PxgFEMCloth> clothesd = simCore->getFEMClothBuffer().getTypedDevicePtr();
			PxgDevicePointer<PxgFEMRigidAttachment> rigidAttachments = simCore->getRigidClothAttachments();
			PxgDevicePointer<PxU32> activeRigidAttachments = simCore->getActiveRigidClothAttachments();
			PxgDevicePointer<PxgFEMRigidAttachmentConstraint> constraintsd = simCore->getClothRigidConstraints();
			PxgDevicePointer<PxNodeIndex> rigidAttachmentIds = simCore->getClothRigidAttachmentIds();
			PxgDevicePointer<float4> deltaVd = mRigidDeltaVelBuf.getTypedDevicePtr();
			PX_ASSERT(simCore->getNbActiveRigidClothAttachments() * 2 <= mRigidDeltaVelBuf.getNbElements());

			// prepare primitive constraints sorted by particle id
			{
				const CUfunction prepAttachmentKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
					PxgKernelIds::CLOTH_RIGID_ATTACHMENT_CONSTRAINT_PREP);
				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd),
													 PX_CUDA_KERNEL_PARAM(rigidAttachments),
													 PX_CUDA_KERNEL_PARAM(activeRigidAttachments),
													 PX_CUDA_KERNEL_PARAM(rigidAttachmentIds),
													 PX_CUDA_KERNEL_PARAM(nbRigidAttachments),
													 PX_CUDA_KERNEL_PARAM(constraintsd),
													 PX_CUDA_KERNEL_PARAM(prePrepDescd),
													 PX_CUDA_KERNEL_PARAM(prepDescd),
													 PX_CUDA_KERNEL_PARAM(sharedDescd),
													 PX_CUDA_KERNEL_PARAM(deltaVd) };

				const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION;
				const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_UPDATEROTATION;
				CUresult result =
					mCudaContext->launchKernel(prepAttachmentKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1, 1, 0,
											   stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(stream);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU cloth_rigidAttachmentPrepareLaunch kernel fail!\n");
				PX_ASSERT(result == CUDA_SUCCESS);

	#endif
			}
		}
	}

	void PxgFEMClothCore::prepClothAttachmentConstraints(CUstream stream)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		const PxU32 nbClothAttachments = simCore->getNbActiveClothClothAttachments();

		if(nbClothAttachments)
		{
			PxgDevicePointer<PxgFEMFEMAttachment> clothAttachments = simCore->getClothClothAttachments();
			PxgDevicePointer<PxU32> activeClothAttachments = simCore->getActiveClothClothAttachments();
			PxgDevicePointer<PxgFEMFEMAttachmentConstraint> constraintsd = simCore->getClothClothConstraints();
			// PxgDevicePointer<float4> clothesd = simCore->getFEMClothBuffer().getTypedDevicePtr();
			// PxgDevicePointer<PxU32> clothAttachmentIds = simCore->getClothClothAttachmentIds();

			// prepare primitive constraints sorted by particle id
			{
				const CUfunction prepAttachmentKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
					PxgKernelIds::FEM_ATTACHMENT_CONSTRAINT_PREP);

				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothAttachments),
													 PX_CUDA_KERNEL_PARAM(activeClothAttachments),
													 PX_CUDA_KERNEL_PARAM(nbClothAttachments),
													 PX_CUDA_KERNEL_PARAM(constraintsd) };

				const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION;
				const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_UPDATEROTATION;
				CUresult result =
					mCudaContext->launchKernel(prepAttachmentKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1, 1, 0,
											   stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(stream);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU cloth_rigidAttachmentPrepareLaunch kernel fail!\n");
				PX_ASSERT(result == CUDA_SUCCESS);

	#endif
			}
		}
	}

	void PxgFEMClothCore::prepRigidContactConstraint(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd, PxReal invDt,
													 PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream solverStream, PxU32 numSolverBodies, PxU32 numArticulations)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> femClothesd = simCore->getFEMClothBuffer().getTypedDevicePtr();

		// prepare rigid body vs cloth contacts
		{
			PxgDevicePointer<float4> contactsd = mRigidSortedContactPointBuf.getTypedDevicePtr();
			PxgDevicePointer<float4> normalpensd = mRigidSortedContactNormalPenBuf.getTypedDevicePtr();
			PxgDevicePointer<float4> barycentricsd = mRigidSortedContactBarycentricBuf.getTypedDevicePtr();
			PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mRigidSortedContactInfoBuf.getTypedDevicePtr();

			PxgDevicePointer<PxU32> totalContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();

			PxgDevicePointer<PxgFemRigidConstraintBlock> constraintsd = mRigidConstraintBuf.getTypedDevicePtr();

			PxgDevicePointer<PxReal> rigidLambdaNs = mRigidFEMAppliedForcesBuf.getTypedDevicePtr();

			// OMPE-42519: per-link buckets for articulations (was per-articulation);
			// see matching change in PxgSoftBodyCore.
			const PxU32 maxLinksPerArti = mSimController->getSimulationCore()->getMaxArticulationLinks();
			const PxU32 femRefCountElems = numSolverBodies + numArticulations * maxLinksPerArti;
			if (mFemRigidReferenceCount.getNbElements() != femRefCountElems)
			{
				mFemRigidReferenceCount.allocateElements(femRefCountElems, PX_FL);
			}

			const CUfunction rigidContactPrepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_RIGID_CONTACTPREPARE);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd),	  PX_CUDA_KERNEL_PARAM(contactsd),
												 PX_CUDA_KERNEL_PARAM(normalpensd),	  PX_CUDA_KERNEL_PARAM(barycentricsd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd), PX_CUDA_KERNEL_PARAM(totalContactCountsd),
												 PX_CUDA_KERNEL_PARAM(constraintsd),  PX_CUDA_KERNEL_PARAM(prePrepDescd),
												 PX_CUDA_KERNEL_PARAM(prepDescd),	  PX_CUDA_KERNEL_PARAM(rigidLambdaNs),
												 PX_CUDA_KERNEL_PARAM(invDt),		  PX_CUDA_KERNEL_PARAM(sharedDescd),
												 PX_CUDA_KERNEL_PARAM(mIsTGS) };

			const PxU32 contactGridDim = mCudaContext->isCudaBackend() ? PxU32(PxgSoftBodyKernelGridDim::SB_UPDATEROTATION) : 128u;
			CUresult result = mCudaContext->launchKernel(
				rigidContactPrepKernelFunction, contactGridDim, 1, 1,
				PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, solverStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(solverStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU cloth_rigidContactPrepareLaunch kernel fail!\n");

			int bob = 0;
			PX_UNUSED(bob);
	#endif
		}
	}

	// prepare soft body vs particle system contact constraints
	void PxgFEMClothCore::prepClothParticleConstraint()
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> clothsd = simCore->getFEMClothBuffer().getTypedDevicePtr();

		PxgPBDParticleSystemCore* particleCore = mSimController->getPBDParticleSystemCore();

		if(particleCore)
		{
			CUdeviceptr particlesystemsd = particleCore->getParticleSystemBuffer().getDevicePtr();

			PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mParticleSortedContactInfoBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxU32> totalContactCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();

			{
				PxgDevicePointer<float4> contactsd = mParticleSortedContactPointBuffer.getTypedDevicePtr();
				PxgDevicePointer<float4> normalpensd = mParticleSortedContactNormalPenBuffer.getTypedDevicePtr();
				PxgDevicePointer<float4> barycentricd = mParticleSortedContactBarycentricBuffer.getTypedDevicePtr();

				PxgDevicePointer<PxgFEMParticleConstraintBlock> constraintsd = mParticleConstraintBuf.getTypedDevicePtr();
				PxgDevicePointer<float4> clothAppliedForced = mParticleAppliedFEMForcesBuf.getTypedDevicePtr();
				PxgDevicePointer<float4> particleAppliedForced = mParticleAppliedParticleForcesBuf.getTypedDevicePtr();

				const CUfunction femContactPrepKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
					PxgKernelIds::CLOTH_PARTICLE_CONTACTPREPARE);

				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothsd),
													 PX_CUDA_KERNEL_PARAM(particlesystemsd),
													 PX_CUDA_KERNEL_PARAM(contactsd),
													 PX_CUDA_KERNEL_PARAM(normalpensd),
													 PX_CUDA_KERNEL_PARAM(barycentricd),
													 PX_CUDA_KERNEL_PARAM(contactInfosd),
													 PX_CUDA_KERNEL_PARAM(totalContactCountsd),
													 PX_CUDA_KERNEL_PARAM(constraintsd),
													 PX_CUDA_KERNEL_PARAM(clothAppliedForced),
													 PX_CUDA_KERNEL_PARAM(particleAppliedForced) };

				CUresult result = mCudaContext->launchKernel(
					femContactPrepKernelFunction, PxgSoftBodyKernelGridDim::SB_UPDATEROTATION, 1, 1,
					PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(mStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sb_particleContactPrepareLaunch first pass kernel fail!\n");
	#endif
			}

			// PxgParticleSystemCore* particleSystemCore = mSimController->getParticleSystemCore();
			// CUstream particleStream = particleSystemCore->getStream();
			// compute start and end index for sorted contact based on particle id
			{
				////particley stream need to wait till soft body vs particle constraint
				// mCudaContext->streamWaitEvent(particleStream, mConstraintPrepSoftBodyParticleEvent);

				// PxgDevicePointer<float4> contactsd = mSPSortedContactPointBuffer.getTypedDevicePtr();
				PxgDevicePointer<PxU32> blockOffsetd = mTempBlockCellsHistogramBuf.getTypedDevicePtr();
				CUdeviceptr offsetd = mTempCellsHistogramBuf.getDevicePtr();
				PxgDevicePointer<PxU32> pairCountd = mTempHistogramCountBuf.getTypedDevicePtr();
				PxgDevicePointer<PxU32> startd = mTempContactBuf.getTypedDevicePtr();
				PxgDevicePointer<PxU32> endd = mTempContactRemapBuf.getTypedDevicePtr();

				// compute blockOffset and offset array for particle
				{
					const CUfunction findStartEndFirstKernelFunction =
						mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
							PxgKernelIds::PS_FIND_RANGESTARTEND_FEM_FIRST);

					PxCudaKernelParam kernelParams[] = {
						PX_CUDA_KERNEL_PARAM(particlesystemsd),
						PX_CUDA_KERNEL_PARAM(contactInfosd),
						PX_CUDA_KERNEL_PARAM(totalContactCountsd),
						PX_CUDA_KERNEL_PARAM(blockOffsetd),
						PX_CUDA_KERNEL_PARAM(offsetd),
					};

					const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_ACCUMULATE_DELTA;
					const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA;
					CUresult result =
						mCudaContext->launchKernel(findStartEndFirstKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1,
												   1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
	#if CLOTH_GPU_DEBUG
					result = mCudaContext->streamSynchronize(mStream);
					if(result != CUDA_SUCCESS)
						PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
												"GPU ps_findStartEndParticleFirst kernel fail!\n");

	#endif
				}

				// compute start and end range for particle
				{
					const CUfunction findStartEndSecondKernelFunction =
						mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
							PxgKernelIds::PS_RANGESTARTEND_FEM_SECONE);

					PxCudaKernelParam kernelParams[] = {
						PX_CUDA_KERNEL_PARAM(contactInfosd), PX_CUDA_KERNEL_PARAM(totalContactCountsd),
						PX_CUDA_KERNEL_PARAM(blockOffsetd),  PX_CUDA_KERNEL_PARAM(offsetd),
						PX_CUDA_KERNEL_PARAM(pairCountd),    PX_CUDA_KERNEL_PARAM(startd),
						PX_CUDA_KERNEL_PARAM(endd)
					};

					const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_ACCUMULATE_DELTA;
					const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA;
					CUresult result =
						mCudaContext->launchKernel(findStartEndSecondKernelFunction, numBlocks, 1, 1, numThreadsPerBlock,
												   1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
	#if CLOTH_GPU_DEBUG
					result = mCudaContext->streamSynchronize(mStream);
					if(result != CUDA_SUCCESS)
						PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
												"GPU ps_findStartEndParticleSecond kernel fail!\n");

	#endif
				}
			}
		}

		mCudaContext->eventRecord(mConstraintPrepParticleEvent, mStream);
	}

	void PxgFEMClothCore::prepClothContactConstraint(bool isVT)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> clothesd = simCore->getFEMClothBuffer().getTypedDevicePtr();
		{
			PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
				isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();

			PxgDevicePointer<PxU32> totalContactCountsd =
				isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();

			PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

			const CUfunction clothContactPrepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_CLOTH_CONTACTPREPARE);

			PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
			CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(totalContactCountsd),
												 PX_CUDA_KERNEL_PARAM(mMaxContacts),
												 PX_CUDA_KERNEL_PARAM(materials),
												 PX_CUDA_KERNEL_PARAM(updateClothContactPairsd) };

			const PxU32 contactGridDim = mCudaContext->isCudaBackend() ? PxU32(PxgSoftBodyKernelGridDim::SB_UPDATEROTATION) : 128u;
			CUresult result = mCudaContext->launchKernel(
				clothContactPrepKernelFunction, contactGridDim, 1, 1,
				PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU cloth_clothContactPrepareLaunch first pass kernel fail!\n");

			PxU32 numContacts;
			mCudaContext->memcpyDtoH(&numContacts, totalContactCountsd, sizeof(PxU32));

			if(numContacts > 0)
			{
				int bob = 0;
				PX_UNUSED(bob);
			}
	#endif
		}
	}

	void PxgFEMClothCore::refitBound(PxU32 nbActiveFEMCloths, CUstream stream)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothesd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeFemClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		PxgCudaBuffer& clothElementIndexBuffer = core->getFEMClothElementIndexBuffer();
		PxU32* clothElementIndexsd = reinterpret_cast<PxU32*>(clothElementIndexBuffer.getDevicePtr());

		CUdeviceptr boundsd = mGpuContext->mGpuBp->getBoundsBuffer().getDevicePtr();
		CUdeviceptr contactDistd = mGpuContext->mGpuBp->getContactDistBuffer().getDevicePtr();

		PxgDevicePointer<PxReal> speculativeCCDContactOffsetd = mSpeculativeCCDContactOffset.getTypedDevicePtr();
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		const PxU32 numBlocks = nbActiveFEMCloths;
		const PxU32 numThreadsPerWarp = 32;
		const PxU32 numWarpsPerBlock = SB_REFIT_WAPRS_PER_BLOCK;
		const PxReal maxNbCollisionPairUpdatesPerTimestep =
			static_cast<PxReal>(core->getMaxNbCollisionPairUpdatesPerTimestep());

		if (nbActiveFEMCloths && hasOgcSelfCollisionEnabled() && mOgcCacheValid && mOgcNbLeaves > 0u &&
			mOgcCachedTotalCloths == mSimController->getBodySimManager().mTotalNumFEMCloths &&
			nbActiveFEMCloths == mOgcHostActiveIds.size())
		{
			CUdeviceptr ogcLeafListd = mOgcLeafListBuf.getDevicePtr();
			CUdeviceptr ogcInfod = mOgcClothInfoBuf.getDevicePtr();
			const PxU32 refitModeBp = 1u;
			const PxU32 leafBlocks = PxClamp<PxU32>(mOgcNbLeaves, 1u, 65535u);

			CUfunction refitLeavesFn =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_LEAVES);
			PxCudaKernelParam rlParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothesd),
				PX_CUDA_KERNEL_PARAM(ogcLeafListd),
				PX_CUDA_KERNEL_PARAM(mOgcNbLeaves),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
				PX_CUDA_KERNEL_PARAM(refitModeBp)
			};
			CUresult result = mCudaContext->launchKernel(refitLeavesFn, leafBlocks, 1u, 1u, 32u, 1, 1, 0, stream,
				rlParams, sizeof(rlParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			CUfunction refitIntFn =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_INTERNAL);
			PxCudaKernelParam riParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothesd),
				PX_CUDA_KERNEL_PARAM(activeFemClothsd),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
				PX_CUDA_KERNEL_PARAM(speculativeCCDContactOffsetd),
				PX_CUDA_KERNEL_PARAM(boundsd),
				PX_CUDA_KERNEL_PARAM(clothElementIndexsd),
				PX_CUDA_KERNEL_PARAM(maxNbCollisionPairUpdatesPerTimestep),
				PX_CUDA_KERNEL_PARAM(refitModeBp)
			};
			result = mCudaContext->launchKernel(refitIntFn, numBlocks, 1u, 1u, 512u, 1, 1, 0, stream,
				riParams, sizeof(riParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
			return;
		}

		const CUfunction refitBoundKernelFunction =
			mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_REFIT_BOUND);

		if(numBlocks)
		{
			PxCudaKernelParam kernelParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothesd),
				PX_CUDA_KERNEL_PARAM(activeFemClothsd),
				PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
				PX_CUDA_KERNEL_PARAM(contactDistd),
				PX_CUDA_KERNEL_PARAM(speculativeCCDContactOffsetd),
				PX_CUDA_KERNEL_PARAM(boundsd),
				PX_CUDA_KERNEL_PARAM(clothElementIndexsd),
				PX_CUDA_KERNEL_PARAM(maxNbCollisionPairUpdatesPerTimestep),
				PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
			};

			CUresult result =
				mCudaContext->launchKernel(refitBoundKernelFunction, numBlocks, 1, 1, numThreadsPerWarp, numWarpsPerBlock,
										   1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(stream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_refitBoundLaunch kernel fail!\n");

	#endif
		}
	}

	void PxgFEMClothCore::resetClothVsNonclothContactCounts()
	{
		// total contact count for particle and cloth
		PxgDevicePointer<PxU32> totalParticleContactCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();
		mCudaContext->memsetD32Async(totalParticleContactCountsd.mPtr, 0, 1, mStream);

		// total contact count for rigid body and cloth
		PxgDevicePointer<PxU32> totalRigidContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();
		mCudaContext->memsetD32Async(totalRigidContactCountsd.mPtr, 0, 1, mStream);

		mCudaContext->memsetD32Async(mStackSizeNeededOnDevice.getDevicePtr(), 0, 1, mStream);
	}

	void PxgFEMClothCore::checkBufferOverflows()
	{
		if (mContactCountsPrevTimestep.size() > ContactCounts::eCOUNT)
		{
			const PxU32* counts = &mContactCountsPrevTimestep[ContactCounts::eCOUNT];
			if (counts[1])
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
					"Slang AVBD surface step failed (mask %u, rows %u, capacity %u, refs per vertex %u)",
					counts[1], counts[0], mAvbdOgcCapacity, mAvbdMaxContactsPerVert);
#if !defined(__EMSCRIPTEN__)
			if (mAvbdBasisCount[0] && std::getenv("PHYSX_AVBD_SURFACE_STATS"))
			{
				std::printf("[SLANG_SURFACE_ROWS] nodes=%u analytic=%u rows=%u np=%u error=%u sweptPairs=%u faces=%u\n",
					mAvbdHandledObsNodesHost.size(), mAvbdNbObstacles, counts[0], counts[3], counts[1], counts[2], mAvbdTotalTris);
			}
			else if (std::getenv("PHYSX_AVBD_SURFACE_STATS"))
			{
				PxReal sigma = 0;
				PxMemCopy(&sigma, &counts[2], sizeof(sigma));
				std::printf("[SLANG_SURFACE_ROWS] nodes=%u analytic=%u rows=%u np=%u error=%u sigma=%g vt=%u ee=%u\n",
					mAvbdHandledObsNodesHost.size(), mAvbdNbObstacles, counts[0], counts[3], counts[1], double(sigma),
					mContactCountsPrevTimestep[ContactCounts::eVOLUME_CONTACTOR_VT],
					mContactCountsPrevTimestep[ContactCounts::eEDGE_EDGE]);
			}
#endif
		}
		PxU32 contactCountNeeded =
			PxMax(mContactCountsPrevTimestep[ContactCounts::ePARTICLE],
				  PxMax(mContactCountsPrevTimestep[ContactCounts::eRIGID],
						PxMax(mContactCountsPrevTimestep[ContactCounts::eVOLUME_CONTACTOR_VT],
							  mContactCountsPrevTimestep[ContactCounts::eEDGE_EDGE])));

		if (contactCountNeeded >= mMaxContacts) 
		{
			PxGetFoundation().error(::physx::PxErrorCode::eINTERNAL_ERROR, PX_FL, "Deformable surface contact buffer overflow detected, please increase PxGpuDynamicsMemoryConfig::maxDeformableSurfaceContacts to at least %u\n", contactCountNeeded);
		}

		if (mStackSizeNeededPinned.get() > mCollisionStackSizeBytes)
		{
			PxGetFoundation().error(::physx::PxErrorCode::eINTERNAL_ERROR, PX_FL, "PxGpuDynamicsMemoryConfig::collisionStackSize buffer overflow detected, please increase its size to at least %i in the scene desc! Contacts have been dropped.\n", mStackSizeNeededPinned.get());
		}

#if PX_ENABLE_SIM_STATS
		mContactCountStats = PxMax(mContactCountStats, contactCountNeeded);
		mGpuContext->getSimStats().mGpuDynamicsDeformableSurfaceContacts = mContactCountStats;

		mCollisionStackSizeBytesStats = PxMax(mStackSizeNeededPinned.get(), mCollisionStackSizeBytesStats);
		mGpuContext->getSimStats().mGpuDynamicsCollisionStackSize = PxMax(mCollisionStackSizeBytesStats, mGpuContext->getSimStats().mGpuDynamicsCollisionStackSize); // max because we also write this from other places.
#else
		PX_CATCH_UNDEFINED_ENABLE_SIM_STATS
#endif
	}

	void PxgFEMClothCore::updateClothContactPairValidity(bool forceUpdateClothContactPairs, bool adaptiveCollisionPairUpdate, PxReal dt)
	{
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();
		PxgDevicePointer<PxU32> VTContactCountsd = mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> EEContactCountsd = mEEContactCountBuffer.getTypedDevicePtr();

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgCudaBuffer& femClothBuffer = core->getFEMClothBuffer();
		PxgFEMCloth* femClothsd = reinterpret_cast<PxgFEMCloth*>(femClothBuffer.getDevicePtr());

		CUdeviceptr activeFEMClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		const PxU32 maxClothVerts = core->getMaxClothVerts();
		const PxU32 nbActiveFEMCloths = mSimController->getNbActiveFEMCloths();

		// Update contact validity
		{
			CUfunction updateValidityKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_UPDATE_CLOTH_CONTACT_VALIDITY);

			const PxU32 numBlocks = (maxClothVerts + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;

			{
				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd),
													 PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
													 PX_CUDA_KERNEL_PARAM(adaptiveCollisionPairUpdate),
													 PX_CUDA_KERNEL_PARAM(forceUpdateClothContactPairs),
													 PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
													 PX_CUDA_KERNEL_PARAM(VTContactCountsd),
													 PX_CUDA_KERNEL_PARAM(EEContactCountsd),
													 PX_CUDA_KERNEL_PARAM(dt) };

				CUresult result = mCudaContext->launchKernel(updateValidityKernelFunction, numBlocks, nbActiveFEMCloths, 1,
															 PxgFEMClothKernelBlockDim::CLOTH_STEP, 1, 1, 0, mStream, kernelParams,
															 sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(mStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_updateClothContactValidityLaunch kernel fail!\n");
#endif
			}
		}
	}

	void PxgFEMClothCore::selfCollision(bool isVT)
	{
		const PxU32 nbActiveClothes = mSimController->getNbActiveFEMCloths();

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgCudaBuffer& clothesBuffer = core->getFEMClothBuffer();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(clothesBuffer.getDevicePtr());
		PxReal* contactDistd = reinterpret_cast<PxReal*>(mGpuContext->mGpuBp->getContactDistBuffer().getDevicePtr());
		PxU32* activeClothesd = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());

		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalNumContactsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();

		PxgDevicePointer<PxgNonRigidFilterPair> pairs = core->getClothClothVertTriFilters();
		const PxU32 nbPairs = core->getNbClothClothVertTriFilters();
		PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;

		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();
		PxCudaKernelParam selfCollisionKernelParams[] = { PX_CUDA_KERNEL_PARAM(mMaxContacts),
														  PX_CUDA_KERNEL_PARAM(activeClothesd),
														  PX_CUDA_KERNEL_PARAM(contactDistd),
														  PX_CUDA_KERNEL_PARAM(clothesd),
														  PX_CUDA_KERNEL_PARAM(pairs),
														  PX_CUDA_KERNEL_PARAM(nbPairs),
														  PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
														  PX_CUDA_KERNEL_PARAM(contactInfosd),
														  PX_CUDA_KERNEL_PARAM(totalNumContactsd) };

		{
			CUfunction selfCollisionFunction =
				isVT ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_VT)
					 : mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_EE);

			const PxU32 maxClothTriangles = core->getMaxClothTrianglesWithActiveEdges();
			const PxU32 maxClothVerts = core->getMaxClothVerts();
			const PxU32 numBlocks = isVT ? (maxClothVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
										 : (maxClothTriangles + numWarpsPerBlock - 1) / numWarpsPerBlock;

			CUresult result =
				mCudaContext->launchKernel(selfCollisionFunction, numBlocks, nbActiveClothes, 1, WARP_SIZE, numWarpsPerBlock, 1, 0, mStream,
										   selfCollisionKernelParams, sizeof(selfCollisionKernelParams), 0, PX_FL);

			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU cloth_selfCollisionMidphaseLaunch fail to launch kernel!!\n");

#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_selfCollisionMidphaseLaunch fail!!\n");
#endif
		}
	}

	void PxgFEMClothCore::differentClothCollision(bool isVT)
	{
		GPU_BUCKET_ID::Enum type = GPU_BUCKET_ID::eFemCloths;
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgContactManagers& managers = npCore->getExistingContactManagers(type);
		PxgGpuContactManagers& gpuManagers = npCore->getExistingGpuContactManagers(type);
		const PxU32 numTests = managers.mCpuContactManagerMapping.size();

		if(numTests)
		{
			const PxReal toleranceLength = npCore->mNphaseImplContext->getToleranceLength();

			const PxgContactManagerInput* cmInputs =
				reinterpret_cast<const PxgContactManagerInput*>(gpuManagers.mContactManagerInputData.getDevicePtr());
			PX_ASSERT(cmInputs);

			const PxsCachedTransform* transformCached = reinterpret_cast<PxsCachedTransform*>(npCore->mGpuTransformCache.getDevicePtr());
			const PxReal* contactDistanced = reinterpret_cast<PxReal*>(npCore->mGpuContactDistance.getDevicePtr());
			PX_ASSERT(transformCached);

			PxgShape* gpuShapes = reinterpret_cast<PxgShape*>(npCore->mGpuShapesManager.mGpuShapesBuffer.getDevicePtr());

			PxgSimulationCore* core = mSimController->getSimulationCore();
			PxgDevicePointer<PxgFEMCloth> femClothesd = core->getFEMClothBuffer().getTypedDevicePtr();
			PxgDevicePointer<PxgNonRigidFilterPair> filterVertTriPairs = core->getClothClothVertTriFilters();
			const PxU32 nbFilterVertTriPairs = core->getNbClothClothVertTriFilters();

			CUresult result;
			PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
				isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxU32> totalNumCountsd =
				isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();

			PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(mMaxContacts),
												 PX_CUDA_KERNEL_PARAM(toleranceLength),
												 PX_CUDA_KERNEL_PARAM(cmInputs),
												 PX_CUDA_KERNEL_PARAM(transformCached),
												 PX_CUDA_KERNEL_PARAM(contactDistanced),
												 PX_CUDA_KERNEL_PARAM(gpuShapes),
												 PX_CUDA_KERNEL_PARAM(femClothesd),
												 PX_CUDA_KERNEL_PARAM(filterVertTriPairs),
												 PX_CUDA_KERNEL_PARAM(nbFilterVertTriPairs),
												 PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(totalNumCountsd) };

			const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;

			{
				CUfunction fcCollisionKernelFunction = isVT ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
																  PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_VT)
															: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
																  PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_EE);
				const PxU32 maxClothTriangles = core->getMaxClothTrianglesWithActiveEdges();
				const PxU32 maxClothVerts = core->getMaxClothVerts();
				const PxU32 numBlocks = isVT ? (2 * maxClothVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
											 : (maxClothTriangles + numWarpsPerBlock - 1) / numWarpsPerBlock;

				// each warp deal with one test.
				result = mCudaContext->launchKernel(fcCollisionKernelFunction, numBlocks, numTests, 1, WARP_SIZE, numWarpsPerBlock, 1, 0,
													mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);

				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU cloth_differentClothCollisionLaunch fail to launch kernel!!\n");

#if GPU_NP_DEBUG

				result = mCudaContext->streamSynchronize(mStream);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_differentClothCollisionLaunch kernel fail!!!\n");

#endif
			}
		}
	}

	void PxgFEMClothCore::clampContactCounts()
	{
		// AD: we might want to do this with one kernel for all cloths.
		PxgDevicePointer<PxU32> totalFemNumCountsd = mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalRigidNumCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalParticleNumCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();

		// This might exceed the max contact size, we need to clamp the contact count after contact gen
		PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(totalFemNumCountsd),
											 PX_CUDA_KERNEL_PARAM(totalRigidNumCountsd),
											 PX_CUDA_KERNEL_PARAM(totalParticleNumCountsd),
											 PX_CUDA_KERNEL_PARAM(mMaxContacts) };

		CUfunction clampCountactCountFun =
			mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLAMP_MAX_VALUES);

		CUresult resultR = mCudaContext->launchKernel(clampCountactCountFun, 1, 1, 1, 1, 1, 1, 0, mStream, kernelParams,
													  sizeof(kernelParams), 0, PX_FL);
		if(resultR != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU clampMaxValues fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
		CUresult result = mCudaContext->streamSynchronize(mStream);
		if(result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU clampMaxValues fail!!\n");
	#endif
	}

	void PxgFEMClothCore::sortContacts(PxU32 nbActiveFemCloths)
	{
		clampContactCounts();

		// we need 2x rsDesc on the host fem cloth. The reason for this is that, while the sorting occurs synchronously
		// on the same stream on the device, the host-side buffers could get changed prior to the DMAs having occurred
		// due to device latency
		const PxU32 nbRequired = (nbActiveFemCloths) + 2u;
		mRSDesc.resize(nbRequired * 2u);

		mRadixCountTotalBuf.allocate(mRadixCountSize * nbRequired, PX_FL);

		for(PxU32 i = 0; i < 2; ++i)
		{
			mRadixSortDescBuf[i].allocate(sizeof(PxgRadixSortBlockDesc) * nbRequired, PX_FL);
		}

		// total number of rigid vs fem cloth contacts
		PxgDevicePointer<PxU32> totalRFContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();

		// total number of particle vs fem cloth contacts
		PxgDevicePointer<PxU32> totalPFContactCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();

		// sort contacts based on rigid id
		PxgDevicePointer<PxU32> inputKeyd = mTempContactByRigidBitBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU32> inputRankd = mContactRemapSortedByRigidBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU32> outputKeyd = mTempContactBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU32> outputRankd = mTempContactRemapBuf.getTypedDevicePtr();

		const bool hasParticles = mSimController->getBodySimManager().mActivePBDParticleSystems.size() > 0;

		updateGPURadixSortBlockDesc(mStream, inputKeyd, inputRankd, outputKeyd, outputRankd,
									mRadixCountTotalBuf.getDevicePtr(), totalRFContactCountsd,
									&mRSDesc[2 * nbActiveFemCloths], mRadixSortDescBuf[0].getDevicePtr(),
									mRadixSortDescBuf[1].getDevicePtr());

		if(hasParticles)
		{
			// sorted contacts based on particle id
			PxgDevicePointer<PxU32> inputKeyd2 = mTempContactByParticleBitBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> inputRankd2 = mContactRemapSortedByParticleBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> outputKeyd2 = mTempContactBuf2.getTypedDevicePtr();
			PxgDevicePointer<PxU32> outputRankd2 = mTempContactRemapBuf2.getTypedDevicePtr();

			updateGPURadixSortBlockDesc(mStream, inputKeyd2, inputRankd2, outputKeyd2, outputRankd2,
										mRadixCountTotalBuf.getDevicePtr() + mRadixCountSize, totalPFContactCountsd,
										&mRSDesc[2 * nbActiveFemCloths + 2],
										mRadixSortDescBuf[0].getDevicePtr() + sizeof(PxgRadixSortBlockDesc),
										mRadixSortDescBuf[1].getDevicePtr() + sizeof(PxgRadixSortBlockDesc));
		}

		PxgCudaBuffer* radixSortDescBuf = mRadixSortDescBuf.begin();

		CUfunction radixFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_MULTIBLOCK);
		CUfunction calculateRanksFunction =
			mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_CALCULATERANKS_MULTIBLOCK);

		{
			PxU32 startBit = 0;
			const PxU32 numPass = 8;
			const PxU32 sortGridDimY = hasParticles ? 2u : 1u;

			for(PxU32 i = 0; i < numPass; ++i)
			{
				const PxU32 descIndex = i & 1;

				CUdeviceptr rsDesc = radixSortDescBuf[descIndex].getDevicePtr();

				PxCudaKernelParam radixSortKernelParams[] = { PX_CUDA_KERNEL_PARAM(rsDesc), PX_CUDA_KERNEL_PARAM(startBit) };

				CUresult resultR = mCudaContext->launchKernel(radixFunction, PxgRadixSortKernelGridDim::RADIX_SORT, sortGridDimY, 1,
															  PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
															  radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU fem cloth sortContacts fail to launch kernel!!\n");

				resultR = mCudaContext->launchKernel(calculateRanksFunction, PxgRadixSortKernelGridDim::RADIX_SORT, sortGridDimY, 1,
													 PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
													 radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU fem cloth sortContacts fail to launch kernel!!\n");

				startBit += 4;
			}
	#if CLOTH_GPU_DEBUG
			CUresult result = mCudaContext->streamSynchronize(mStream);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU sortFemClothContacts fail!!\n");
	#endif
		}

		PxgDevicePointer<PxNodeIndex> contactByRigidd = mContactByRigidBuf.getTypedDevicePtr();
		const bool hasArticulations = mSimController->getBodySimManager().mTotalNumArticulations > 0;

		if(hasArticulations)
		{
			// copy the higher 32 bit to the temp contact rigid index buffer
			PxgDevicePointer<PxU32> tempContactByRigidd = mTempContactByRigidBitBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> rankd = mContactRemapSortedByRigidBuf.getTypedDevicePtr();

			CUfunction copyFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_COPY_HIGH_32BITS);

			PxCudaKernelParam copyKernelParams[] = { PX_CUDA_KERNEL_PARAM(contactByRigidd),
													 PX_CUDA_KERNEL_PARAM(tempContactByRigidd), PX_CUDA_KERNEL_PARAM(rankd),
													 PX_CUDA_KERNEL_PARAM(totalRFContactCountsd) };

			CUresult resultR = mCudaContext->launchKernel(copyFunction, 32, 1, 1, PxgRadixSortKernelBlockDim::RADIX_SORT, 1,
														  1, 0, mStream, copyKernelParams, sizeof(copyKernelParams), 0, PX_FL);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU radixSortCopyBits fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
			resultR = mCudaContext->streamSynchronize(mStream);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopyBits fail!!\n");
	#endif

			// sort tempContactByRidid again
			PxU32 startBit = 0;
			const PxU32 numPass = 8;

			for(PxU32 i = 0; i < numPass; ++i)
			{
				const PxU32 descIndex = i & 1;

				CUdeviceptr rsDesc = radixSortDescBuf[descIndex].getDevicePtr();

				PxCudaKernelParam radixSortKernelParams[] = { PX_CUDA_KERNEL_PARAM(rsDesc), PX_CUDA_KERNEL_PARAM(startBit) };

				resultR = mCudaContext->launchKernel(radixFunction, PxgRadixSortKernelGridDim::RADIX_SORT, 1, 1,
															  PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
															  radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sortParticleContacts fail to launch kernel!!\n");

				resultR = mCudaContext->launchKernel(calculateRanksFunction, PxgRadixSortKernelGridDim::RADIX_SORT, 1, 1,
													 PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
													 radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sortParticleContacts fail to launch kernel!!\n");

				startBit += 4;
			}
		}

		{
			// copy the original rigidId to the sorted buffer based on mContactRemapSortedByRigidBuf
			PxgDevicePointer<PxNodeIndex> outContactByRigidd = mContactSortedByRigidBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> rankd = mContactRemapSortedByRigidBuf.getTypedDevicePtr();

			CUfunction copyFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_COPY_VALUE);

			PxCudaKernelParam copyKernelParams[] = { PX_CUDA_KERNEL_PARAM(contactByRigidd),
													 PX_CUDA_KERNEL_PARAM(outContactByRigidd), PX_CUDA_KERNEL_PARAM(rankd),
													 PX_CUDA_KERNEL_PARAM(totalRFContactCountsd) };

			CUresult resultR = mCudaContext->launchKernel(copyFunction, 32, 1, 1, PxgRadixSortKernelBlockDim::RADIX_SORT, 1,
														  1, 0, mStream, copyKernelParams, sizeof(copyKernelParams), 0, PX_FL);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopy fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
			resultR = mCudaContext->streamSynchronize(mStream);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopy fail!!\n");
	#endif
		}

		reorderRigidContacts();

		if(hasParticles)
		{
			CUdeviceptr contactByParticled = mContactSortedByParticleBuf.getDevicePtr();

		{
			// copy the higher 32 bit to the team contact particle buffer
			CUdeviceptr tempContactByParticled = mTempContactByParticleBitBuf.getDevicePtr();
			CUdeviceptr rankd = mContactRemapSortedByParticleBuf.getDevicePtr();

			CUfunction copyFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_COPY_HIGH_32BITS);

			PxCudaKernelParam copyKernelParams[] = { PX_CUDA_KERNEL_PARAM(contactByParticled),
													 PX_CUDA_KERNEL_PARAM(tempContactByParticled),
													 PX_CUDA_KERNEL_PARAM(rankd),
													 PX_CUDA_KERNEL_PARAM(totalPFContactCountsd) };

			CUresult resultR = mCudaContext->launchKernel(copyFunction, 32, 1, 1, PxgRadixSortKernelBlockDim::RADIX_SORT, 1,
														  1, 0, mStream, copyKernelParams, sizeof(copyKernelParams), 0, PX_FL);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU radixSortCopyBits fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
			resultR = mCudaContext->streamSynchronize(mStream);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopyBits fail!!\n");
	#endif
		}

		{
			// sort tempContactByParticled again
			PxU32 startBit = 0;
			const PxU32 numPass = 8;

			const PxU32 descSize = sizeof(PxgRadixSortBlockDesc);

			for(PxU32 i = 0; i < numPass; ++i)
			{
				const PxU32 descIndex = i & 1;

				CUdeviceptr rsDesc = radixSortDescBuf[descIndex].getDevicePtr() + descSize;

				PxCudaKernelParam radixSortKernelParams[] = { PX_CUDA_KERNEL_PARAM(rsDesc), PX_CUDA_KERNEL_PARAM(startBit) };

				CUresult resultR = mCudaContext->launchKernel(radixFunction, PxgRadixSortKernelGridDim::RADIX_SORT, 1, 1,
															  PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
															  radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sortParticleContacts fail to launch kernel!!\n");

				resultR = mCudaContext->launchKernel(calculateRanksFunction, PxgRadixSortKernelGridDim::RADIX_SORT, 1, 1,
													 PxgRadixSortKernelBlockDim::RADIX_SORT, 1, 1, 0, mStream,
													 radixSortKernelParams, sizeof(radixSortKernelParams), 0, PX_FL);
				if(resultR != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sortParticleContacts fail to launch kernel!!\n");

				startBit += 4;
			}
		}

		{
			// copy the original rigidId to the sorted buffer based on mContactRemapSortedByRigidBuf
			CUdeviceptr outContactByParticled = mContactSortedByParticleBuf.getDevicePtr();
			CUdeviceptr rankd = mContactRemapSortedByParticleBuf.getDevicePtr();

			CUfunction copyFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::RS_COPY_VALUE);

			PxCudaKernelParam copyKernelParams[] = { PX_CUDA_KERNEL_PARAM(contactByParticled),
													 PX_CUDA_KERNEL_PARAM(outContactByParticled), PX_CUDA_KERNEL_PARAM(rankd),
													 PX_CUDA_KERNEL_PARAM(totalPFContactCountsd) };

			CUresult resultR = mCudaContext->launchKernel(copyFunction, 32, 1, 1, PxgRadixSortKernelBlockDim::RADIX_SORT, 1,
														  1, 0, mStream, copyKernelParams, sizeof(copyKernelParams), 0, PX_FL);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopy fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
			resultR = mCudaContext->streamSynchronize(mStream);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU radixSortCopy fail!!\n");
	#endif
		}

		{
			PxgDevicePointer<float4> contactsd = mParticleContactPointBuffer.getTypedDevicePtr();
			PxgDevicePointer<float4> normPensd = mParticleContactNormalPenBuffer.getTypedDevicePtr();
			PxgDevicePointer<float4> barycentricsd = mParticleContactBarycentricBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxgFemOtherContactInfo> infosd = mParticleContactInfoBuffer.getTypedDevicePtr();
			PxgDevicePointer<float4> sortedContactsd = mParticleSortedContactPointBuffer.getTypedDevicePtr();
			PxgDevicePointer<float4> sortedNormPensd = mParticleSortedContactNormalPenBuffer.getTypedDevicePtr();
			PxgDevicePointer<float4> sortedBarycentricsd = mParticleSortedContactBarycentricBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxgFemOtherContactInfo> sortedInfosd = mParticleSortedContactInfoBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxU32> remapByParticleId = mContactRemapSortedByParticleBuf.getTypedDevicePtr();

			CUfunction reorderFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::SB_REORDER_PS_CONTACTS);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(contactsd),
												 PX_CUDA_KERNEL_PARAM(normPensd),
												 PX_CUDA_KERNEL_PARAM(barycentricsd),
												 PX_CUDA_KERNEL_PARAM(infosd),
												 PX_CUDA_KERNEL_PARAM(totalPFContactCountsd),
												 PX_CUDA_KERNEL_PARAM(remapByParticleId),
												 PX_CUDA_KERNEL_PARAM(sortedContactsd),
												 PX_CUDA_KERNEL_PARAM(sortedNormPensd),
												 PX_CUDA_KERNEL_PARAM(sortedBarycentricsd),
												 PX_CUDA_KERNEL_PARAM(sortedInfosd) };

			CUresult resultR = mCudaContext->launchKernel(reorderFunction, PxgSoftBodyKernelGridDim::SB_REORDERCONTACTS, 1,
														  1, PxgSoftBodyKernelBlockDim::SB_REORDERCONTACTS, 1, 1, 0,
														  mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU fc_reorderPSContactsLaunch fail to launch kernel!!\n");

	#if CLOTH_GPU_DEBUG
			resultR = mCudaContext->streamSynchronize(mStream);
			if(resultR != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU fc_reorderParticleContactsLaunch fail!!\n");
	#endif
		}
		}
	}

	void PxgFEMClothCore::preIteration()
	{
		const PxU32 nbActiveFEMCloths = mSimController->getNbActiveFEMCloths();
		if(nbActiveFEMCloths == 0)
			return;

		const PxU32* activeFEMCloths = mSimController->getActiveFEMCloths();
		PxgFEMCloth* femCloths = mSimController->getFEMCloths();

		for(PxU32 i = 0; i < nbActiveFEMCloths; ++i)
		{
			PxgFEMCloth& femCloth = femCloths[activeFEMCloths[i]];
			const PxU32 nbSharedTriangles = femCloth.mNbTriangles - femCloth.mNbNonSharedTriangles;

			if(femCloth.mNbNonSharedTriangles)
			{
				mCudaContext->memsetD32Async((CUdeviceptr)femCloth.mOrderedNonSharedTriangleLambdas, 0,
					(sizeof(float2) * femCloth.mNbNonSharedTriangles) / sizeof(PxU32), mStream);
			}

			if (femCloth.mNbSharedTrianglePairs)
			{
				mCudaContext->memsetD32Async((CUdeviceptr)femCloth.mOrderedSharedTriangleLambdas, 0,
					(sizeof(float2) * nbSharedTriangles) / sizeof(PxU32), mStream);

				mCudaContext->memsetD32Async((CUdeviceptr)femCloth.mSharedBendingLambdas, 0,
					(sizeof(float) * femCloth.mNbSharedTrianglePairs) / sizeof(PxU32), mStream);
			}

			if (femCloth.mNbNonSharedTrianglePairs)
			{
				mCudaContext->memsetD32Async((CUdeviceptr)femCloth.mNonSharedBendingLambdas, 0,
					(sizeof(float) * femCloth.mNbNonSharedTrianglePairs) / sizeof(PxU32), mStream);
			}
		}
	}

	void PxgFEMClothCore::constraintPrep(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgConstraintPrepareDesc> prepDescd, PxReal invDt,
										 PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, CUstream solverStream, PxU32 numSolverBodies, PxU32 numArticulations)
	{
		PxgBodySimManager& bodySimManager = mSimController->getBodySimManager();

		const PxU32 nbActiveFemCloths = bodySimManager.mActiveFEMCloths.size();

		if(nbActiveFemCloths == 0)
			return;

		const PxU32 nbActiveParticleSystems = bodySimManager.mActivePBDParticleSystems.size();
		if(nbActiveParticleSystems != 0)
			prepClothParticleConstraint();

		// cloth contact constraints prep is done in solve()

		// wait for sorting to have completed on mStream before primitivePrep can run
		synchronizeStreams(mCudaContext, solverStream, mStream);

		// wait for DMA of prePrepDescd and prepDescd before rigid body vs soft body constraint prep can run
		synchronizeStreams(mCudaContext, mStream, solverStream);

		prepRigidContactConstraint(prePrepDescd, prepDescd, invDt, sharedDescd, solverStream, numSolverBodies, numArticulations);

		prepRigidAttachmentConstraints(prePrepDescd, prepDescd, invDt, sharedDescd, solverStream);

		prepClothAttachmentConstraints(solverStream);

		synchronizeStreams(mCudaContext, solverStream, mStream);
		mAvbdHasPrevStep = true;
	}

	void PxgFEMClothCore::finalizeVelocities(PxReal dt)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if(nbActiveFEMCloths == 0)
			return;

		const PxU32 totalCloths = mSimController->getBodySimManager().mTotalNumFEMCloths;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgCudaBuffer& femClothBuffer = core->getFEMClothBuffer();
		PxgFEMCloth* femClothsd = reinterpret_cast<PxgFEMCloth*>(femClothBuffer.getDevicePtr());

		PxU32* stateChangedHost = core->getActiveClothStateChangedMap().getWords();
		void* stateChanged = stateChangedHost ? getMappedDevicePtr(mCudaContext, stateChangedHost) : NULL;
		PxgDevicePointer<PxReal> wakeCountersGPU = core->getActiveClothWakeCountsGPU();
		PxReal* wakeCountersCPU = core->getActiveClothWakeCountsCPU();

		CUdeviceptr activeFEMClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		const PxU32 maxClothVerts = core->getMaxClothVerts();

		const PxReal invDt = 1.f / dt;

		const bool alwaysRunVelocityAveraging = mIsTGS && !mGpuContext->isExternalForcesEveryTgsIterationEnabled();

		{
			CUfunction finalizeKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_FINALIZE_VELOCITIES);

			const PxU32 numBlocks =
				(maxClothVerts + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;

			{
				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd),
													 PX_CUDA_KERNEL_PARAM(activeFEMClothsd), PX_CUDA_KERNEL_PARAM(invDt),
													 PX_CUDA_KERNEL_PARAM(dt), PX_CUDA_KERNEL_PARAM(alwaysRunVelocityAveraging) };

				CUresult result = mCudaContext->launchKernel(finalizeKernelFunction, numBlocks, nbActiveFEMCloths, 1,
															 PxgFEMClothKernelBlockDim::CLOTH_STEP, 1, 1, 0, mStream,
															 kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(mStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU cloth_finalizeVelocitiesLaunch kernel fail!\n");
	#endif
			}
		}


		if(!mGpuContext->isSleepingDisabled())
		{
			CUfunction sleepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SLEEPING);

			const PxU32 numBlocks =
				(nbActiveFEMCloths + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;

			const PxReal resetCounter = 0.4f;
			{
				PxCudaKernelParam kernelParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),       PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
					PX_CUDA_KERNEL_PARAM(activeFEMClothsd), PX_CUDA_KERNEL_PARAM(dt),
					PX_CUDA_KERNEL_PARAM(resetCounter),     PX_CUDA_KERNEL_PARAM(wakeCountersGPU),
					PX_CUDA_KERNEL_PARAM(stateChanged)
				};

				CUresult result =
					mCudaContext->launchKernel(sleepKernelFunction, numBlocks, 1, 1, PxgFEMClothKernelBlockDim::CLOTH_STEP,
											   1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(mStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_sleeping kernel fail!\n");
	#endif
			}

			mCudaContext->memcpyDtoHAsync(wakeCountersCPU, wakeCountersGPU.mPtr,
										  totalCloths * sizeof(PxReal), mStream);
		}

		// record event - wait in host code before reading wake counters/state changed...
		mCudaContext->eventRecord(mFinalizeEvent, mStream);

		if (mPostSolveCallback)
			mPostSolveCallback->onPostSolve(mFinalizeEvent);
	}

	void PxgFEMClothCore::syncCloths()
	{
		PX_PROFILE_ZONE("PxgFEMClothCore::syncCloths", 0);
		mCudaContextManager->acquireContext();
		mCudaContext->eventSynchronize(mFinalizeEvent);
		mCudaContextManager->releaseContext();
	}

	void PxgFEMClothCore::onClothRemoved()
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();

		// Clear the GPU wake/sleep changed map so that createActivatedDeactivatedLists does not
		// iterate stale bits left by GPU kernels that ran before this cloth was removed.
		Cm::PinnableBitMap& clothChangedMap = core->getActiveClothStateChangedMap();
		clothChangedMap.clear();

		// Reset element-level cloth-cloth contact counts on GPU. This invalidates all VT and EE
		// contacts generated by the previous frame's differentClothCollision / selfCollision.
		// The next solver iteration will regenerate contacts from scratch using the cleaned-up
		// eFemCloths bucket (which no longer contains the removed cloth's CMs).
		PxgDevicePointer<PxU32> vtCountd = mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> eeCountd = mEEContactCountBuffer.getTypedDevicePtr();
		mCudaContext->memsetD32Async(vtCountd.mPtr, 0, 1, mStream);
		mCudaContext->memsetD32Async(eeCountd.mPtr, 0, 1, mStream);
		mAvbdCacheValid = false;
		mAvbdHasPrevStep = false;
		mOgcCacheValid = false;
	}

	void PxgFEMClothCore::createActivatedDeactivatedLists()
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		Cm::PinnableBitMap& clothChangedMap = core->getActiveClothStateChangedMap();

		PxArray<Dy::DeformableSurface*>& deformableSurfaces = mSimController->getBodySimManager().mDeformableSurfaces;

		PxgBodySimManager& bodyManager = mSimController->getBodySimManager();

		PxReal* wakeCounters = core->getActiveClothWakeCountsCPU();

		mActivatingDeformableSurfaces.forceSize_Unsafe(0);
		mDeactivatingDeformableSurfaces.forceSize_Unsafe(0);

		Cm::PinnableBitMap::Iterator iter(clothChangedMap);

		const PxU32 nbActiveFEMCloths = bodyManager.mActiveFEMCloths.size();
		const PxU32 nbDeformableSurfaces = deformableSurfaces.size();

		PxU32 dirtyIdx;
		while((dirtyIdx = iter.getNext()) != Cm::PinnableBitMap::Iterator::DONE)
		{
			// clothChangedMap is sized to the total number of FEM cloths ever registered; the active
			// list may have been compacted after removeActor. Bounds-check as a safety net - onClothRemoved
			// clears the map on removal, so this should not normally trigger.
			if(dirtyIdx >= nbActiveFEMCloths)
				continue;

			PxU32 idx = bodyManager.mActiveFEMCloths[dirtyIdx];
			if(idx >= nbDeformableSurfaces)
				continue;

			Dy::DeformableSurface* surface = deformableSurfaces[idx];
			if(!surface)
				continue;

			if(wakeCounters[idx] == 0.f)
				mDeactivatingDeformableSurfaces.pushBack(surface);
			else
				mActivatingDeformableSurfaces.pushBack(surface);
		}

		clothChangedMap.clear();
	}

	void PxgFEMClothCore::solve(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
								PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
								PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, PxReal dt, CUstream solverStream, const PxU32 iter,
								const PxU32 maxIter, const bool isVelocityIteration, const PxVec3& gravity,
								const PxReal particleCollisionBiasCoefficient, const PxReal rigidAttachmentBiasCoefficient)
	{
		PX_UNUSED(isVelocityIteration);

		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if(nbActiveFEMCloths == 0)
			return;

		// Ensure the relation v = (x - x0) / dt is maintained at all times, where x0 is:
		// TGS: The position at the beginning of each sub-timestep.
		// PGS: The position at the beginning of the entire time step.
		// Any velocity changes or filtering, if needed, are handled separately in solve_velocity().
		solve_position(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, dt, solverStream, iter, maxIter, gravity,
			particleCollisionBiasCoefficient, rigidAttachmentBiasCoefficient);

		// Apply additional velocity changes or filtering, such as cloth internal energy damping.
		solve_velocity(iter, maxIter, dt);

		synchronizeStreams(mCudaContext, mStream, solverStream);
	}

	// Ensure the relation v = (x - x0) / dt is maintained at all times.
	// Any velocity changes or filtering, if needed, are handled separately in solve_velocity().
	void PxgFEMClothCore::solve_position(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
										 PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
										 PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, PxReal dt, CUstream solverStream,
										 const PxU32 iter, const PxU32 maxIter, const PxVec3& gravity, 
										 const PxReal particleCollisionBiasCoefficient, const PxReal rigidAttachmentBiasCoefficient)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();

		PxgSimulationCore* core = mSimController->getSimulationCore();
		const bool useOgcSelfCollision = hasOgcSelfCollisionEnabled();

		if(useOgcSelfCollision)
		{
			prepareOgcClothCollision(nbActiveFEMCloths, dt, iter, maxIter, (!mOgcHasValidEpoch || iter == 0u));
			mOgcHasValidEpoch = true;

			if(mIsTGS)
				step(dt, mStream, nbActiveFEMCloths, gravity, false, false, mOgcCacheValid);
		}
		else
		{
			mOgcHasValidEpoch = false;
			const PxU32 nbCollisionPairUpdatesPerTimestep = mIsTGS ? core->getMaxNbCollisionPairUpdatesPerTimestep() : 1;
			const bool adaptiveCollisionPairUpdate = nbCollisionPairUpdatesPerTimestep == 0;
			bool forceUpdateClothContactPairs = (iter == 0u);
			if(mIsTGS && adaptiveCollisionPairUpdate)
			{
				forceUpdateClothContactPairs = false;
				mCudaContext->memsetD32Async(mUpdateClothContactPairs.getDevicePtr(), 0, 1u, mStream);
			}
			else if(mIsTGS)
			{
				const PxU32 divisor = PxMax(1u, 1u + (maxIter - 1u) / nbCollisionPairUpdatesPerTimestep);
				forceUpdateClothContactPairs = (iter % divisor) == 0u;
			}

			if(mIsTGS)
				step(dt, mStream, nbActiveFEMCloths, gravity, adaptiveCollisionPairUpdate, forceUpdateClothContactPairs);

			prepareClothClothCollision(forceUpdateClothContactPairs, adaptiveCollisionPairUpdate, dt);
			solveClothClothCollision(nbActiveFEMCloths, dt);
		}

		PxgFEMCloth* femClothsd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxgDevicePointer<PxU32> activeFEMClothsd = core->getActiveFEMClothBuffer().getTypedDevicePtr();

		// Cloth-only: solve shell membrane/bending & attachments first, then cloth-cloth self-collision
		{
			solveShellEnergy(femClothsd, activeFEMClothsd, nbActiveFEMCloths, dt, mIsTGS && useOgcSelfCollision && mOgcCacheValid, iter);

			solveClothAttachmentDelta();

			applyExternalDelta(nbActiveFEMCloths, dt, mStream);

			if(useOgcSelfCollision)
				solveOgcClothCollision(nbActiveFEMCloths, dt, mIsTGS ? 2u : 3u, 0u, !mIsTGS);
		}

		// Interaction with rigid body.
		{
			synchronizeStreams(mCudaContext, mStream, solverStream);

			queryRigidAttachmentReferenceCount(solverStream);
			queryRigidContactReferenceCount(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, solverStream, dt);

			solveClothRigidAttachment(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, solverStream, dt,
				rigidAttachmentBiasCoefficient);
			solveClothRigidContacts(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, solverStream, dt);

			mCudaContext->streamWaitEvent(mStream, mSolveRigidEvent);

			if(useOgcSelfCollision)
				clampOgcClothBounds(nbActiveFEMCloths, 1.0f, mStream);

			applyExternalDelta(nbActiveFEMCloths, dt, mStream);

			if(mIsTGS && useOgcSelfCollision)
			{
				const bool lastIter = (iter + 1u >= maxIter);
				solveOgcClothCollision(nbActiveFEMCloths, dt, 2u, 2u, true);
				if(lastIter)
				{
					// Finish the final self-contact projection against the rigid contacts.
					synchronizeStreams(mCudaContext, mStream, solverStream);
					queryRigidContactReferenceCount(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, solverStream, dt);
					solveClothRigidContacts(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, solverStream, dt);
					mCudaContext->streamWaitEvent(mStream, mSolveRigidEvent);
					clampOgcClothBounds(nbActiveFEMCloths, 0.0f, mStream);
					applyExternalDelta(nbActiveFEMCloths, dt, mStream);
				}
			}
		}

		// Interaction with particle system: outdated
		{
			const PxU32 nbActiveParticleSystem = mSimController->getBodySimManager().mActivePBDParticleSystems.size();

			if(nbActiveParticleSystem > 0)
			{
				PxgPBDParticleSystemCore* particleCore = mSimController->getPBDParticleSystemCore();
				if(particleCore)
				{
					CUstream particleStream = particleCore->getStream();

					// Solve soft body vs particle contact in soft body stream
					solveParticleContactsOutputClothDelta(particleStream, particleCollisionBiasCoefficient);

					// Solve soft body vs particle contact in particle stream
					solveParticleContactsOutputParticleDelta(particleStream, particleCollisionBiasCoefficient);

					// FEM cloth stream need to wait till soft body vs particle finish in the particle stream
					mCudaContext->streamWaitEvent(mStream, mSolveParticleEvent);

					// Force particle stream to wait for FEM cloth body stream to finish before updating particle states
					synchronizeStreams(mCudaContext, mStream, particleStream);

					// This function is going to update the pos and vel for the FEM verts
					applyExternalDelta(nbActiveFEMCloths, dt, mStream);
				}
			}
		}
	}

	// Apply additional velocity changes or filtering, such as cloth internal energy damping.
	void PxgFEMClothCore::solve_velocity(PxU32 iter, PxU32 maxIter, PxReal dt)
	{
		if (!mIsTGS && iter != maxIter - 1)
			return;

		// Hinge damping is baked with the rest mesh. In-plane damping reads the
		// current material table, including edits made after cloth creation.
		const PxsDeformableSurfaceMaterialData* materials =
			mGpuContext->getNarrowphaseCore()->mGpuFEMClothMaterialManager.getCPUMaterialData();
		const PxU32 nbActiveFEMCloths = mSimController->getNbActiveFEMCloths();
		const PxU32* active = mSimController->getActiveFEMCloths();
		for (PxU32 i = 0; i < nbActiveFEMCloths; ++i)
		{
			const PxU32 material = mSimController->getFEMClothData(active[i]).mMaterialForDampingCheck;
			if (material == PX_INVALID_U32 || materials[material].elasticityDamping != 0.0f)
			{
				applyDamping(nbActiveFEMCloths, dt, mStream);
				break;
			}
		}
	}

	void PxgFEMClothCore::step(PxReal dt, CUstream stream, PxU32 nbActiveFEMCloths, const PxVec3& gravity, bool adaptiveCollisionPairUpdate, bool forceUpdateClothContactPairs, bool ogc)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgCudaBuffer& femClothBuffer = core->getFEMClothBuffer();
		PxgFEMCloth* femClothsd = reinterpret_cast<PxgFEMCloth*>(femClothBuffer.getDevicePtr());

		PxgDevicePointer<PxU32> VTContactCountsd = mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> EEContactCountsd = mEEContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		CUdeviceptr activeFEMClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		const PxU32 maxClothVerts = core->getMaxClothVerts();

		CUdeviceptr bases = ogc ? mOgcVertBaseBuf.getDevicePtr() : 0;
		CUdeviceptr bounds = ogc ? mOgcShellMotionBuf.getDevicePtr() : 0;
		const PxU32 motionStride = shellMotionStride();
		if (bounds)
		{
			// Initialize to the maximum positive float or the largest ordered key.
			mCudaContext->memsetD32Async(bounds, motionStride == 1u ? 0x7f7fffffu : 0xffffffffu,
				size_t(mOgcTotalVerts) * motionStride, stream);
			const PxU32 hinges = core->getMaxNbSharedTrianglePairs() + core->getMaxNbNonSharedTrianglePairs();
			if (hinges)
			{
				const PxU32 maskWords = (hinges + 31u) / 32u;
				CUdeviceptr hingeBounds = mOgcHingeBoundsBuf.getDevicePtr();
				CUfunction boundsFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_SHELL_BOUNDS);
				PxCudaKernelParam boundsParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
					PX_CUDA_KERNEL_PARAM(hingeBounds) };
				CUresult res = mCudaContext->launchKernel(boundsFn, maskWords, nbActiveFEMCloths, 1, 32, 1, 1,
					0, stream, boundsParams, sizeof(boundsParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				CUfunction reduceFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REDUCE_SHELL_BOUNDS);
				PxCudaKernelParam reduceParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
					PX_CUDA_KERNEL_PARAM(bases), PX_CUDA_KERNEL_PARAM(hingeBounds), PX_CUDA_KERNEL_PARAM(bounds),
					PX_CUDA_KERNEL_PARAM(dt), PX_CUDA_KERNEL_PARAM(motionStride) };
				res = mCudaContext->launchKernel(reduceFn, (maskWords + 127u) / 128u, nbActiveFEMCloths, 1, 128, 1, 1,
					0, stream, reduceParams, sizeof(reduceParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
		}

		const bool externalForcesEveryTgsIterationEnabled = mGpuContext->isExternalForcesEveryTgsIterationEnabled() && mGpuContext->isTGS();

		{
			CUfunction stepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_STEP);

			const PxU32 numBlocks =
				(maxClothVerts + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;

			{
				PxCudaKernelParam kernelParams[] = { 
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(activeFEMClothsd), 
					PX_CUDA_KERNEL_PARAM(dt),
					PX_CUDA_KERNEL_PARAM(gravity),
					PX_CUDA_KERNEL_PARAM(externalForcesEveryTgsIterationEnabled),
					PX_CUDA_KERNEL_PARAM(adaptiveCollisionPairUpdate),
					PX_CUDA_KERNEL_PARAM(forceUpdateClothContactPairs),
					PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
					PX_CUDA_KERNEL_PARAM(VTContactCountsd),
					PX_CUDA_KERNEL_PARAM(EEContactCountsd),
					PX_CUDA_KERNEL_PARAM(bases),
					PX_CUDA_KERNEL_PARAM(bounds), PX_CUDA_KERNEL_PARAM(motionStride)
				};

				CUresult result = mCudaContext->launchKernel(stepKernelFunction, numBlocks, nbActiveFEMCloths, 1,
															 PxgFEMClothKernelBlockDim::CLOTH_STEP, 1, 1, 0, stream,
															 kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(stream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU step kernel fail!\n");
	#endif
			}
		}
	}

	void PxgFEMClothCore::solveNonSharedTriangles(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd,
												  PxU32 nbActiveFEMCloths, PxReal dt)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

		const PxU32 maxNonSharedPartitions = core->getMaxNonSharedTrianglePartitions();
		const PxU32 maxNonSharedTrianglesPerPartition = core->getMaxNonSharedTrianglesPerPartition();
		const PxU32 numThreadsPerBlock = PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL;
		const PxU32 numBlocks = (maxNonSharedTrianglesPerPartition + numThreadsPerBlock - 1) / numThreadsPerBlock;

		const PxU32 firstClusterId = core->getMaxNonSharedTriangleClusterId();

		// Solving for partitions with many elements (>= PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
		for(PxU32 i = 0; i < firstClusterId; ++i)
		{
			CUfunction solveTriEnergyFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_NONSHARED_TRIANGLE_ENERGY_SOLVE);

			PxCudaKernelParam solvetriEnergyKernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
															   PX_CUDA_KERNEL_PARAM(materials),	 PX_CUDA_KERNEL_PARAM(dt),
															   PX_CUDA_KERNEL_PARAM(i),			 PX_CUDA_KERNEL_PARAM(mIsTGS) };

			CUresult partitionResult = mCudaContext->launchKernel(solveTriEnergyFunction, numBlocks, nbActiveFEMCloths, 1,
																  PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL, 1, 1, 0, mStream,
																  solvetriEnergyKernelParams, sizeof(solvetriEnergyKernelParams), 0, PX_FL);
			PX_ASSERT(partitionResult == CUDA_SUCCESS);
			PX_UNUSED(partitionResult);
		}

		// A single workgroup per cloth processes the small trailing partitions in order.
		if(firstClusterId < maxNonSharedPartitions)
		{
			CUfunction solveTriEnergyFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
				PxgKernelIds::CLOTH_SIM_NONSHARED_TRIANGLE_ENERGY_SOLVE_CLUSTER);

			PxCudaKernelParam solvetriEnergyKernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd),	 PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
															   PX_CUDA_KERNEL_PARAM(materials),		 PX_CUDA_KERNEL_PARAM(dt),
															   PX_CUDA_KERNEL_PARAM(firstClusterId), PX_CUDA_KERNEL_PARAM(mIsTGS) };

			CUresult partitionResult = mCudaContext->launchKernel(solveTriEnergyFunction, 1u, nbActiveFEMCloths, 1,
																  PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL, 1, 1, 0, mStream,
																  solvetriEnergyKernelParams, sizeof(solvetriEnergyKernelParams), 0, PX_FL);
			PX_ASSERT(partitionResult == CUDA_SUCCESS);
			PX_UNUSED(partitionResult);
		}

#if CLOTH_GPU_DEBUG
		CUresult result = mCudaContext->streamSynchronize(mStream);
		PX_ASSERT(result == CUDA_SUCCESS);
		if(result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_solveNonSharedTriangleEnergyLaunch kernel fail!\n");
#endif
	}

	void PxgFEMClothCore::solveTrianglePairs(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd, PxU32 nbActiveFEMCloths,
		PxReal dt, bool isSharedTrianglePair, bool ogc, PxU32 iteration)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

		// Initialize the fine solve from a frozen, symmetric coarse projection.
		// Only the existing average kernel commits the total shell displacement.
		CUdeviceptr predicted = 0;
		if (isSharedTrianglePair && ogc && nbActiveFEMCloths == 1 && mOgcStencilVerts)
		{
			predicted = mOgcMembranePredictBuf.getDevicePtr();
			const CUdeviceptr stencil = mOgcMembraneStencilBuf.getDevicePtr();
			// A single active sheet has vertex base zero in the OGC cache.
			const CUdeviceptr shellBounds = mOgcShellMotionBuf.getDevicePtr();
			const PxU32 level = iteration % 3u;
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_MEMBRANE_PREDICT);
			PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
				PX_CUDA_KERNEL_PARAM(materials), PX_CUDA_KERNEL_PARAM(dt), PX_CUDA_KERNEL_PARAM(stencil),
				PX_CUDA_KERNEL_PARAM(level), PX_CUDA_KERNEL_PARAM(predicted), PX_CUDA_KERNEL_PARAM(shellBounds) };
			CUresult result = mCudaContext->launchKernel(fn, (mOgcStencilVerts + 255u)/256u, 1, 1, 256u, 1, 1, 0, mStream,
				params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}

		const PxU32 maxTrianglePairsPerPartition =
			isSharedTrianglePair ? core->getMaxSharedTrianglePairsPerPartition() : core->getMaxNonSharedTrianglePairsPerPartition();
		const PxU32 maxPartitions =
			isSharedTrianglePair ? core->getMaxSharedTrianglePairPartitions() : core->getMaxNonSharedTrianglePairPartitions();
		const PxU32 firstClusterId =
			isSharedTrianglePair ? core->getMaxSharedTrianglePairClusterId() : core->getMaxNonSharedTrianglePairClusterId();

		// Solving for constraints
		{
			const PxU32 numThreadsPerBlock = PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL;
			const PxU32 numBlocks = (maxTrianglePairsPerPartition + numThreadsPerBlock - 1) / numThreadsPerBlock;

			// Solving for partitions with many elements (>= PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
			for (PxU32 i = 0; i < firstClusterId; ++i)
			{
				CUfunction triPairEnergyFunction =
					mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_TRIANGLEPAIR_ENERGY_SOLVE);

				PxCudaKernelParam solveTriPairEnergyKernelParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
					PX_CUDA_KERNEL_PARAM(materials),  PX_CUDA_KERNEL_PARAM(dt),
					PX_CUDA_KERNEL_PARAM(i),		  PX_CUDA_KERNEL_PARAM(isSharedTrianglePair),
					PX_CUDA_KERNEL_PARAM(mIsTGS), PX_CUDA_KERNEL_PARAM(predicted)
				};

				CUresult partitionResult = mCudaContext->launchKernel(
					triPairEnergyFunction, numBlocks, nbActiveFEMCloths, 1, numThreadsPerBlock, 1, 1, 0, mStream,
					solveTriPairEnergyKernelParams, sizeof(solveTriPairEnergyKernelParams), 0, PX_FL);
				PX_ASSERT(partitionResult == CUDA_SUCCESS);
				PX_UNUSED(partitionResult);
			}

			// A single workgroup per cloth processes the small trailing partitions in order.
			if (firstClusterId < maxPartitions)
			{
				CUfunction triPairEnergyFunction =
					mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_TRIANGLEPAIR_ENERGY_SOLVE_CLUSTER);

				PxCudaKernelParam solveTriPairEnergyKernelParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd), PX_CUDA_KERNEL_PARAM(materials),
					PX_CUDA_KERNEL_PARAM(dt),		  PX_CUDA_KERNEL_PARAM(firstClusterId),	  PX_CUDA_KERNEL_PARAM(isSharedTrianglePair),
					PX_CUDA_KERNEL_PARAM(mIsTGS), PX_CUDA_KERNEL_PARAM(predicted)
				};

				CUresult partitionResult = mCudaContext->launchKernel(
					triPairEnergyFunction, 1, nbActiveFEMCloths, 1, numThreadsPerBlock, 1, 1, 0, mStream,
					solveTriPairEnergyKernelParams, sizeof(solveTriPairEnergyKernelParams), 0, PX_FL);
				PX_ASSERT(partitionResult == CUDA_SUCCESS);
				PX_UNUSED(partitionResult);
			}

#if CLOTH_GPU_DEBUG
			CUresult result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if (result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_solveTrianglePairEnergyLaunch kernel fail!\n");
#endif
		}

		// Combining results
		{
			const PxU32 maxClothVerts = core->getMaxClothVerts();
			const PxU32 numThreadsPerBlock = PxgFEMClothKernelBlockDim::CLOTH_STEP;
			const PxU32 numBlocks = (maxClothVerts + numThreadsPerBlock - 1) / numThreadsPerBlock;
			const PxReal dtInv = 1.f / dt;

			CUdeviceptr bases = ogc ? mOgcVertBaseBuf.getDevicePtr() : 0;
			CUdeviceptr bounds = ogc ? mOgcShellMotionBuf.getDevicePtr() : 0;
			const PxU32 motionStride = shellMotionStride();
			CUfunction averageVertsFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SIM_TRIANGLEPAIR_AVERAGE_VERTS);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(activeFEMClothsd),
												 PX_CUDA_KERNEL_PARAM(dtInv), PX_CUDA_KERNEL_PARAM(isSharedTrianglePair),
				PX_CUDA_KERNEL_PARAM(bases), PX_CUDA_KERNEL_PARAM(bounds), PX_CUDA_KERNEL_PARAM(motionStride) };

			CUresult result =
				mCudaContext->launchKernel(averageVertsFunction, numBlocks, nbActiveFEMCloths, 1, numThreadsPerBlock, 1, 1,
					0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);

			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if (result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_averageTrianglePairVertsLaunch kernel fail!\n");
#endif
		}
	}

	void PxgFEMClothCore::solveShellEnergy(PxgFEMCloth* femClothsd, PxgDevicePointer<PxU32> activeFEMClothsd, PxU32 nbActiveFEMCloths,
										   PxReal dt, bool ogc, PxU32 iteration)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		const PxU32 maxNonSharedTriangles = core->getMaxNbNonSharedTriangles();		
		const PxU32 maxSharedTrianglePairs = core->getMaxNbSharedTrianglePairs();
		const PxU32 maxNonSharedTrianglePairs = core->getMaxNbNonSharedTrianglePairs();

		// Solving for non-shared triangle constraints
		if(maxNonSharedTriangles > 0)
		{
			solveNonSharedTriangles(femClothsd, activeFEMClothsd, nbActiveFEMCloths, dt);
		} 

		// Solving for shared triangle-pair constraints
		if(maxSharedTrianglePairs > 0)
		{
			const bool isSharedTrianglePairs = true;
			solveTrianglePairs(femClothsd, activeFEMClothsd, nbActiveFEMCloths, dt, isSharedTrianglePairs, ogc, iteration);
		}

		const bool hasActiveBendingPairs = core->hasActiveBendingPairs();

		// Solving for non-shared triangle-pair constraints
		if(maxNonSharedTrianglePairs > 0 && hasActiveBendingPairs)
		{
			const bool isSharedTrianglePairs = false;
			solveTrianglePairs(femClothsd, activeFEMClothsd, nbActiveFEMCloths, dt, isSharedTrianglePairs, ogc, iteration);
		}
	}

	void PxgFEMClothCore::queryRigidContactReferenceCount(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd,
														  PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
														  PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
														  PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream,
														  PxReal dt)
	{
		PxgDevicePointer<PxU32> femRigidContactCount = mFemRigidReferenceCount.getDevicePtr();
		mCudaContext->memsetD32Async(femRigidContactCount.mPtr, 0, mFemRigidReferenceCount.getNbElements(), solverStream);

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> femClothesd = core->getFEMClothBuffer().getTypedDevicePtr();

		PxgDevicePointer<PxU32> totalContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();

		const CUfunction kernelFunction =
			mIsTGS ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_QUERY_RIGID_CLOTH_REFERENCE_COUNT_TGS)
				   : mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_QUERY_RIGID_CLOTH_REFERENCE_COUNT);

		PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mRigidSortedContactInfoBuf.getTypedDevicePtr();
		PxgDevicePointer<PxgFemRigidConstraintBlock> constraintsd = mRigidConstraintBuf.getTypedDevicePtr();

		PxgDevicePointer<PxReal> lambdaNs = mRigidFEMAppliedForcesBuf.getTypedDevicePtr();

		PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd),
											 PX_CUDA_KERNEL_PARAM(contactInfosd),
											 PX_CUDA_KERNEL_PARAM(constraintsd),
											 PX_CUDA_KERNEL_PARAM(totalContactCountsd),
											 PX_CUDA_KERNEL_PARAM(prePrepDescd),
											 PX_CUDA_KERNEL_PARAM(solverCoreDescd),
											 PX_CUDA_KERNEL_PARAM(artiCoreDescd),
											 PX_CUDA_KERNEL_PARAM(sharedDescd),
											 PX_CUDA_KERNEL_PARAM(dt),
											 PX_CUDA_KERNEL_PARAM(lambdaNs),
											 PX_CUDA_KERNEL_PARAM(femRigidContactCount) };

		const PxU32 contactGridDim = mCudaContext->isCudaBackend() ? PxU32(PxgSoftBodyKernelGridDim::SB_UPDATEROTATION) : 128u;
		CUresult result = mCudaContext->launchKernel(kernelFunction, contactGridDim, 1, 1,
													 PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, solverStream, kernelParams,
													 sizeof(kernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
		PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
		result = mCudaContext->streamSynchronize(solverStream);
		PX_ASSERT(result == CUDA_SUCCESS);
		if(result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
									"GPU cloth_queryRigidClothContactReferenceCountLaunch kernel fail!\n");
#endif
	}

	// Pre-count per-vertex refCount for rigid-cloth attachments. Bumps
	// cloth.mDeltaPos[v].w; the modified cloth_solveRigidClothAttachment{,TGS}
	// kernels read .w as the per-vertex Jacobi mass-splitting factor, for
	// both PGS and TGS. Pairs with queryRigidContactReferenceCount in the
	// merged refcount phase: both pre-counts bump the same .w, both solves
	// read the combined count.
	void PxgFEMClothCore::queryRigidAttachmentReferenceCount(CUstream solverStream)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		const PxU32 nbRigidAttachments = simCore->getNbActiveRigidClothAttachments();
		if(nbRigidAttachments == 0)
			return;

		PxgDevicePointer<PxgFEMCloth> femClothesd = simCore->getFEMClothBuffer().getTypedDevicePtr();
		PxgDevicePointer<PxgFEMRigidAttachmentConstraint> constraintsd = simCore->getClothRigidConstraints();

		const CUfunction kernelFunction =
			mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_QUERY_RIGID_CLOTH_ATTACHMENT_REFERENCE_COUNT);

		PxCudaKernelParam kernelParams[] = {
			PX_CUDA_KERNEL_PARAM(femClothesd),
			PX_CUDA_KERNEL_PARAM(constraintsd),
			PX_CUDA_KERNEL_PARAM(nbRigidAttachments)
		};

		CUresult result = mCudaContext->launchKernel(kernelFunction, PxgSoftBodyKernelGridDim::SB_UPDATEROTATION, 1, 1,
			PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, solverStream, kernelParams,
			sizeof(kernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
		PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
		result = mCudaContext->streamSynchronize(solverStream);
		PX_ASSERT(result == CUDA_SUCCESS);
		if(result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
									"GPU cloth_queryRigidClothAttachmentReferenceCountLaunch kernel fail!\n");
#endif
	}

	// solve cloth vs rigid body contact
	void PxgFEMClothCore::solveClothRigidContacts(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd,
												  PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
												  PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
												  PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream, PxReal dt)
	{
		PxgDevicePointer<PxU32> totalContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();

		{
			const CUfunction solveOutputRigidDeltaKernelFunction =
				mIsTGS ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_RIGID_CLOTH_COLLISION_TGS)
					   : mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_RIGID_CLOTH_COLLISION);

			PxgSimulationCore* core = mSimController->getSimulationCore();
			PxgDevicePointer<PxgFEMCloth> femClothesd = core->getFEMClothBuffer().getTypedDevicePtr();

			PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
			CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();
			PxsMaterialData* rigidBodyMaterials =
				reinterpret_cast<PxsMaterialData*>(npCore->mGpuMaterialManager.mGpuMaterialBuffer.getDevicePtr());

			PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mRigidSortedContactInfoBuf.getTypedDevicePtr();
			PxgDevicePointer<PxgFemRigidConstraintBlock> constraintsd = mRigidConstraintBuf.getTypedDevicePtr();

			PxgDevicePointer<float4> deltaVd = mRigidDeltaVelBuf.getTypedDevicePtr();
			PxgDevicePointer<PxReal> lambdaNs = mRigidFEMAppliedForcesBuf.getTypedDevicePtr();

			PxgDevicePointer<PxU32> femRigidContactCount = mFemRigidReferenceCount.getDevicePtr();

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(constraintsd),
												 PX_CUDA_KERNEL_PARAM(totalContactCountsd),
												 PX_CUDA_KERNEL_PARAM(prePrepDescd),
												 PX_CUDA_KERNEL_PARAM(solverCoreDescd),
												 PX_CUDA_KERNEL_PARAM(artiCoreDescd),
												 PX_CUDA_KERNEL_PARAM(sharedDescd),
												 PX_CUDA_KERNEL_PARAM(deltaVd),
												 PX_CUDA_KERNEL_PARAM(lambdaNs),
												 PX_CUDA_KERNEL_PARAM(femRigidContactCount),
												 PX_CUDA_KERNEL_PARAM(dt),
												 PX_CUDA_KERNEL_PARAM(materials),
												 PX_CUDA_KERNEL_PARAM(rigidBodyMaterials) };

			const PxU32 contactGridDim = mCudaContext->isCudaBackend() ? PxU32(PxgSoftBodyKernelGridDim::SB_UPDATEROTATION) : 128u;
			CUresult result = mCudaContext->launchKernel(solveOutputRigidDeltaKernelFunction, contactGridDim,
														 1, 1, PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, solverStream,
														 kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			mCudaContext->eventRecord(mSolveRigidEvent, solverStream);

#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_solveRigidClothCollisionLaunch kernel fail!\n");

			int bob = 0;
			PX_UNUSED(bob);
#endif
		}

		// accumulate velocity delta for rigid body and impulse delta for articulation link
		accumulateRigidDeltas(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, mRigidSortedRigidIdBuf.getDevicePtr(),
							  mRigidTotalContactCountBuf.getDevicePtr(), solverStream, mIsTGS);

		// if the contact is between articulation and soft body, after accumulated all the related contact's
		// impulse, we need to propagate the accumulated impulse to the articulation block solver
		mGpuContext->mGpuArticulationCore->pushImpulse(solverStream);
	}

	void PxgFEMClothCore::solveClothRigidAttachment(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd,
													PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
													PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd,
													PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, CUstream solverStream, PxReal dt,
													const PxReal biasCoefficient)
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();

		const PxU32 nbRigidAttachments = simCore->getNbActiveRigidClothAttachments();

		if(nbRigidAttachments)
		{
			PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(simCore->getFEMClothBuffer().getDevicePtr());

			PxgDevicePointer<PxgFEMRigidAttachmentConstraint> constraintsd = simCore->getClothRigidConstraints();
			PxgDevicePointer<float4> deltaVd = mRigidDeltaVelBuf.getTypedDevicePtr();

			{
				const CUfunction solvePCRigidKernelFunction =
					mIsTGS
						? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_RIGID_CLOTH_ATTACHMENT_TGS)
						: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_RIGID_CLOTH_ATTACHMENT);

				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd),
													 PX_CUDA_KERNEL_PARAM(constraintsd),
													 PX_CUDA_KERNEL_PARAM(nbRigidAttachments),
													 PX_CUDA_KERNEL_PARAM(prePrepDescd),
													 PX_CUDA_KERNEL_PARAM(solverCoreDescd),
													 PX_CUDA_KERNEL_PARAM(artiCoreDescd),
													 PX_CUDA_KERNEL_PARAM(sharedDescd),
													 PX_CUDA_KERNEL_PARAM(dt),
													 PX_CUDA_KERNEL_PARAM(biasCoefficient),
													 PX_CUDA_KERNEL_PARAM(deltaVd) };

				const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION;
				const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_UPDATEROTATION;
				CUresult result = mCudaContext->launchKernel(solvePCRigidKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1, 1, 0,
															 solverStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(solverStream);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU cloth_solveRigidClothAttachmentLaunch kernel fail!\n");

#endif
			}

			mCudaContext->eventRecord(mSolveRigidEvent, solverStream);

			PxgDevicePointer<PxNodeIndex> rigidAttachmentIds = simCore->getClothRigidAttachmentIds();
			PxgDevicePointer<PxU32> totalRigidAttachmentsd = simCore->getGpuClothRigidCounter();

			accumulateRigidDeltas(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd, rigidAttachmentIds, totalRigidAttachmentsd,
								  solverStream, mIsTGS);

			// OMPE-42519: flush mScratchImpulse so a same-iter contact-path pushImpulse doesn't read stale link velocity.
			mGpuContext->mGpuArticulationCore->pushImpulse(solverStream);
		}
	}

	void PxgFEMClothCore::solveClothAttachmentDelta()
	{
		PxgSimulationCore* simCore = mSimController->getSimulationCore();

		const PxU32 nbClothAttachments = simCore->getNbActiveClothClothAttachments();

		if(nbClothAttachments)
		{
			PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(simCore->getFEMClothBuffer().getDevicePtr());

			PxgDevicePointer<PxgFEMFEMAttachmentConstraint> constraintsd = simCore->getClothClothConstraints();

			{
				const CUfunction solveClothAttachmentKernelFunction =
					mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
						PxgKernelIds::CLOTH_SOLVE_ATTACHMENT_CLOTH_CLOTH_DELTA);

				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd), PX_CUDA_KERNEL_PARAM(constraintsd),
													 PX_CUDA_KERNEL_PARAM(nbClothAttachments) };

				const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION;
				const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_UPDATEROTATION;
				CUresult result =
					mCudaContext->launchKernel(solveClothAttachmentKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1,
											   1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
				result = mCudaContext->streamSynchronize(mStream);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sb_solveOutputAttachmentSoftDeltaVLaunchTGS kernel fail!\n");
	#endif
			}
		}
	}

	void PxgFEMClothCore::prepareClothClothCollision(bool forceUpdateClothContactPairs, bool adaptiveCollisionPairUpdate, PxReal dt)
	{
		if(forceUpdateClothContactPairs || adaptiveCollisionPairUpdate)
		{
			updateClothContactPairValidity(forceUpdateClothContactPairs, adaptiveCollisionPairUpdate, dt);

			const PxU32 nbActiveFEMCloths = mSimController->getNbActiveFEMCloths();
			refitBound(nbActiveFEMCloths, mStream);

			// Perform midphase contact pair generation. true: VT, false: EE.
			selfCollision(true);
			differentClothCollision(true);

			selfCollision(false);
			differentClothCollision(false);

			prepClothContactConstraint(true);
			prepClothContactConstraint(false);
		}
	}

	void PxgFEMClothCore::solveClothClothCollision(PxU32 nbActiveFEMCloths, PxReal dt)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		const PxU32 nbCollisionSubsteps = core->getMaxNbCollisionSubsteps();

		for(PxU32 subIt = 0; subIt < nbCollisionSubsteps; ++subIt)
		{
			bool isVT = true; // Vertex-triangle pair
			solveClothContactsOutputClothDelta(dt, isVT);
			applyExternalDelta(nbActiveFEMCloths, dt, mStream);

			isVT = false; // Edge-edge pair
			solveClothContactsOutputClothDelta(dt, isVT);
			applyExternalDelta(nbActiveFEMCloths, dt, mStream);
		}
	}

	void PxgFEMClothCore::solveClothContactsOutputClothDelta(PxReal dt, bool isVT)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxgDevicePointer<PxU32> contactCountsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();

		const PxU32 contactGridDim = mCudaContext->isCudaBackend() ? PxU32(PxgSoftBodyKernelGridDim::SB_UPDATEROTATION) : 128u;

		// Query cloth vs cloth contacts
		{
			const CUfunction solveOutputClothDeltaKernelFunction =
				isVT ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_QUERY_CLOTH_CONTACT_VT_COUNT)
					 : mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_QUERY_CLOTH_CONTACT_EE_COUNT);
			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd), PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(contactCountsd) };

			CUresult result = mCudaContext->launchKernel(solveOutputClothDeltaKernelFunction, contactGridDim,
														 1, 1, PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, mStream, kernelParams,
														 sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_queryClothClothContactCountLaunch kernel fail!\n");
#endif
		}

		// Solve cloth vs cloth contacts
		{
			const CUfunction solveOutputClothDeltaKernelFunction =
				isVT ? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_CLOTH_VT_COLLISION)
					 : mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SOLVE_CLOTH_EE_COLLISION);
			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd), PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(contactCountsd), PX_CUDA_KERNEL_PARAM(dt) };

			CUresult result = mCudaContext->launchKernel(solveOutputClothDeltaKernelFunction, contactGridDim,
														 1, 1, PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, mStream, kernelParams,
														 sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU cloth_solveClothClothDeltaLaunch kernel fail!\n");
#endif
		}
	}

	void PxgFEMClothCore::applyDamping(PxU32 nbActiveFemCloths, PxReal dt, CUstream stream)
	{
		//Velocity adjustment after position adjustment as described in algorithm 2 in "Detailed Rigid Body Simulation with Extended Position Based Dynamics"

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* femClothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxU32* activeFemClothsd = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());

		//Accumulate in-plane damping
		{
			const PxU32 maxNbTriangles = core->getMaxNbSharedTrianglePairs() * 2 + core->getMaxNbNonSharedTriangles();

			const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_SOLVETETRA;
			const PxU32 numBlocks = (maxNbTriangles + numThreadsPerBlock - 1) / numThreadsPerBlock;

			PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
			CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

			//PxReal inPlaneDamping = 1.0f /dt;// 0.1f;

			const CUfunction kernel =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_IN_PLANE_DAMPING);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd), PX_CUDA_KERNEL_PARAM(activeFemClothsd),
												 PX_CUDA_KERNEL_PARAM(materials), PX_CUDA_KERNEL_PARAM(dt) };

			CUresult result =
				mCudaContext->launchKernel(kernel, numBlocks, nbActiveFemCloths, 1, numThreadsPerBlock,
					1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}

		//Accumulate bending damping
		{
			PxU32 maxNbTrianglePairs = core->getMaxNbSharedTrianglePairs() + core->getMaxNbNonSharedTrianglePairs(); // nbMaxSharedTrianglePairs + nbMaxNonSharedTrianglePairs;

			const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_SOLVETETRA;
			const PxU32 numBlocks = (maxNbTrianglePairs + numThreadsPerBlock - 1) / numThreadsPerBlock;

			//PxReal bendingDamping = 1.0f / dt;// 1.0f / dt;//0.1f;

			const CUfunction kernel =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_BENDING_DAMPING);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd), PX_CUDA_KERNEL_PARAM(activeFemClothsd),
												 /*PX_CUDA_KERNEL_PARAM(bendingDamping),*/ PX_CUDA_KERNEL_PARAM(dt) };

			CUresult result =
				mCudaContext->launchKernel(kernel, numBlocks, nbActiveFemCloths, 1, numThreadsPerBlock,
					1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}

		//Apply the accumulated velocity change due to damping
		{
			const PxU32 maxVerts = core->getMaxClothVerts();

			const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_SOLVETETRA;
			const PxU32 numBlocks = (maxVerts + numThreadsPerBlock - 1) / numThreadsPerBlock;

			const CUfunction kernel =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_APPLY_ACCUMULATED_DAMPING);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd), PX_CUDA_KERNEL_PARAM(activeFemClothsd) };

			CUresult result =
				mCudaContext->launchKernel(kernel, numBlocks, nbActiveFemCloths, 1, numThreadsPerBlock,
					1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::applyExternalDelta(PxU32 nbActiveFemCloths, PxReal dt, CUstream stream)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* femClothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxU32* activeFemClothsd = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());

		const PxU32 maxVerts = core->getMaxClothVerts();

		const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_SOLVETETRA;
		const PxU32 numBlocks = (maxVerts + numThreadsPerBlock - 1) / numThreadsPerBlock;

		{
			const CUfunction applyDeltaKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_APPLY_EXTERNAL_DELTAS);

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(femClothesd), PX_CUDA_KERNEL_PARAM(activeFemClothsd),
												 PX_CUDA_KERNEL_PARAM(dt) };

			CUresult result =
				mCudaContext->launchKernel(applyDeltaKernelFunction, numBlocks, nbActiveFemCloths, 1, numThreadsPerBlock,
										   1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
			result = mCudaContext->streamSynchronize(mStream);
			PX_ASSERT(result == CUDA_SUCCESS);
			if(result != CUDA_SUCCESS)
				PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
										"GPU cloth_applyExternalDeltasLaunch kernel fail!\n");
	#endif
		}
	}

	// solve cloth vs. particle contact and output to cloth delta buffer
	void PxgFEMClothCore::solveParticleContactsOutputClothDelta(CUstream particleStream, const PxReal biasCoefficient)
	{
		PxgPBDParticleSystemCore* particleCore = mSimController->getPBDParticleSystemCore();

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());

		PxgDevicePointer<PxgParticleSystem> particlesystemsd = particleCore->getParticleSystemBuffer().getTypedDevicePtr();

		PxgDevicePointer<PxU32> totalParticleContactCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();

		synchronizeStreams(mCudaContext, mStream, particleStream);

		// solve cloth vs. particle contact in the cloth stream and update delta and applied force for soft body
		{
			const CUfunction solveOutputClothDeltaKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_PARTICLE_CLOTH_DELTA);

			PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mParticleSortedContactInfoBuffer.getTypedDevicePtr();
			PxgDevicePointer<PxgFEMParticleConstraintBlock> constraintsd = mParticleConstraintBuf.getTypedDevicePtr();

			PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
			CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

			PxgDevicePointer<float4> appliedForced = mParticleAppliedFEMForcesBuf.getTypedDevicePtr();

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd),
												 PX_CUDA_KERNEL_PARAM(particlesystemsd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(constraintsd),
												 PX_CUDA_KERNEL_PARAM(totalParticleContactCountsd),
												 PX_CUDA_KERNEL_PARAM(appliedForced),
												 PX_CUDA_KERNEL_PARAM(materials),
												 PX_CUDA_KERNEL_PARAM(biasCoefficient) };

			CUresult result = mCudaContext->launchKernel(
				solveOutputClothDeltaKernelFunction, PxgSoftBodyKernelGridDim::SB_UPDATEROTATION, 1, 1,
				PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

	#if CLOTH_GPU_DEBUG
			PxU32 numSoftCount;
			mCudaContext->memcpyDtoH(&numSoftCount, totalParticleContactCountsd, sizeof(PxU32));

			if(numSoftCount > 0)
			{
				result = mCudaContext->streamSynchronize(mStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sb_solveOutputSSDeltaVLaunch kernel fail!\n");
			}
	#endif
		}
	}

	// solve cloth vs particle contact and output to particle delta buffer
	void PxgFEMClothCore::solveParticleContactsOutputParticleDelta(CUstream particleStream, const PxReal biasCoefficient)
	{
		// solve soft body vs particle contact in the particle system stream and update selfCollision delta for particle
		// system
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());

		PxgParticleSystemCore* particleSystemCore = mSimController->getPBDParticleSystemCore();

		PxgDevicePointer<PxgParticleSystem> particlesystemsd = particleSystemCore->getParticleSystemBuffer().getTypedDevicePtr();

		PxgDevicePointer<PxgFemOtherContactInfo> contactInfosd = mParticleSortedContactInfoBuffer.getTypedDevicePtr();

		PxgDevicePointer<float4> deltaVd = particleSystemCore->getDeltaVelParticle();

		PxgDevicePointer<PxU32> totalParticleContactCountsd = mParticleTotalContactCountBuffer.getTypedDevicePtr();

	#if CLOTH_GPU_DEBUG
		PxU32 numContacts;
		mCudaContext->memcpyDtoH(&numContacts, totalParticleContactCountsd, sizeof(PxU32));
	#endif

		{
			// particley stream need to wait till cloth vs particle constraint prep finish in cloth stream
			mCudaContext->streamWaitEvent(particleStream, mConstraintPrepParticleEvent);

			const CUfunction solveOutputParticleDeltaKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_PARTICLE_PARTICLE_DELTA);

			PxgDevicePointer<PxgFEMParticleConstraintBlock> constraintsd = mParticleConstraintBuf.getTypedDevicePtr();

			PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
			CUdeviceptr materials = npCore->mGpuFEMClothMaterialManager.mGpuMaterialBuffer.getDevicePtr();

			PxgDevicePointer<float4> appliedForced = mParticleAppliedParticleForcesBuf.getTypedDevicePtr();

			PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(clothesd),
												 PX_CUDA_KERNEL_PARAM(particlesystemsd),
												 PX_CUDA_KERNEL_PARAM(contactInfosd),
												 PX_CUDA_KERNEL_PARAM(constraintsd),
												 PX_CUDA_KERNEL_PARAM(totalParticleContactCountsd),
												 PX_CUDA_KERNEL_PARAM(deltaVd),
												 PX_CUDA_KERNEL_PARAM(appliedForced),
												 PX_CUDA_KERNEL_PARAM(materials),
												 PX_CUDA_KERNEL_PARAM(biasCoefficient) };

			CUresult result = mCudaContext->launchKernel(solveOutputParticleDeltaKernelFunction,
														 PxgSoftBodyKernelGridDim::SB_UPDATEROTATION, 1, 1,
														 PxgSoftBodyKernelBlockDim::SB_UPDATEROTATION, 1, 1, 0,
														 particleStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			mCudaContext->eventRecord(mSolveParticleEvent, particleStream);

	#if CLOTH_GPU_DEBUG

			if(numContacts > 0)
			{
				result = mCudaContext->streamSynchronize(particleStream);
				PX_ASSERT(result == CUDA_SUCCESS);
				if(result != CUDA_SUCCESS)
					PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL,
											"GPU sb_solveOutputSSDeltaVLaunch kernel fail!\n");

				PxArray<PxVec4> deltaV;
				deltaV.reserve(numContacts);
				deltaV.forceSize_Unsafe(numContacts);

				mCudaContext->memcpyDtoH(deltaV.begin(), deltaVd, sizeof(float4) * numContacts);

				int bob;
				PX_UNUSED(bob);
			}
	#endif
		}

		{
			// those temp buffer store the start and end index for the particle vs soft body range sorted by particle id
			PxgDevicePointer<PxU32> pairCountd = mTempHistogramCountBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> startd = mTempContactBuf.getTypedDevicePtr();
			PxgDevicePointer<PxU32> endd = mTempContactRemapBuf.getTypedDevicePtr();

			// accumulate deltaV changes for particle
			{
				const CUfunction accumulatedDeltaVKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
					PxgKernelIds::PS_ACCUMULATE_FEM_PARTICLE_DELTA);

				PxCudaKernelParam kernelParams[] = { PX_CUDA_KERNEL_PARAM(particlesystemsd),
													 PX_CUDA_KERNEL_PARAM(contactInfosd),
													 PX_CUDA_KERNEL_PARAM(pairCountd),
													 PX_CUDA_KERNEL_PARAM(startd),
													 PX_CUDA_KERNEL_PARAM(endd),
													 PX_CUDA_KERNEL_PARAM(deltaVd) };

				const PxU32 numThreadsPerBlock = PxgSoftBodyKernelBlockDim::SB_ACCUMULATE_DELTA;
				const PxU32 numBlocks = PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA;
				CUresult result =
					mCudaContext->launchKernel(accumulatedDeltaVKernelFunction, numBlocks, 1, 1, numThreadsPerBlock, 1, 1,
											   0, particleStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
			}

			// synchronizeStreams(mCudaContext, particleStream, mStream);
		}
	}

	bool PxgFEMClothCore::updateUserData(Cm::PinnableArray<PxgFEMCloth>& femClothPool, PxArray<PxU32>& femClothNodeIndexPool,
										 const PxU32* activeFEMCloths, PxU32 nbActiveFEMCloths, void** bodySimsLL)
	{
		bool anyDirty = false;
		for(PxU32 i = 0; i < nbActiveFEMCloths; ++i)
		{
			PxgFEMCloth& femCloth = femClothPool[activeFEMCloths[i]];
			PxU32 nodeIndex = femClothNodeIndexPool[femCloth.mGpuRemapIndex];
			Dy::DeformableSurface* dyDeformableSurface = reinterpret_cast<Dy::DeformableSurface*>(bodySimsLL[nodeIndex]);
			Dy::DeformableSurfaceCore& dyDeformableSurfaceCore = dyDeformableSurface->getCore();

			if(dyDeformableSurfaceCore.dirty)
			{
				femCloth.mLinearDamping = dyDeformableSurfaceCore.linearDamping;
				femCloth.mMaxLinearVelocity = dyDeformableSurfaceCore.maxLinearVelocity;
				femCloth.mPenBiasClamp = dyDeformableSurfaceCore.maxPenetrationBias;

				femCloth.mSettlingThreshold = dyDeformableSurfaceCore.settlingThreshold;
				femCloth.mSleepThreshold = dyDeformableSurfaceCore.sleepThreshold;
				femCloth.mSettlingDamping = dyDeformableSurfaceCore.settlingDamping;
				femCloth.mSelfCollisionFilterDistance = dyDeformableSurfaceCore.selfCollisionFilterDistance;

				femCloth.mActorFlags = dyDeformableSurfaceCore.actorFlags;
				femCloth.mBodyFlags = dyDeformableSurfaceCore.bodyFlags;
				femCloth.mSurfaceFlags = dyDeformableSurfaceCore.surfaceFlags;

				femCloth.mNbCollisionPairUpdatesPerTimestep = dyDeformableSurfaceCore.nbCollisionPairUpdatesPerTimestep;
				femCloth.mNbCollisionSubsteps = dyDeformableSurfaceCore.nbCollisionSubsteps;

				anyDirty = true;
				dyDeformableSurfaceCore.dirty = false;
			}

			if (dyDeformableSurfaceCore.dirtyFlags)
			{
				if (dyDeformableSurfaceCore.dirtyFlags.isSet(PxDeformableSurfaceDataFlag::ePOSITION_INVMASS))
				{
					// An external position write starts a new trajectory. Restore the initial history
					// (contact.w == 0) before pre-integration so XPBD cannot treat a reset as motion.
					CUstream bpStream = mGpuContext->mGpuBp->getBpStream();
					const size_t wordCount = sizeof(float4) * femCloth.mNbVerts / sizeof(PxU32);
					mCudaContext->memsetD32Async(reinterpret_cast<CUdeviceptr>(femCloth.mPrevPositionInContactOffset), 0, wordCount, bpStream);
					mCudaContext->memsetD32Async(reinterpret_cast<CUdeviceptr>(femCloth.mPrevPositionInRestOffset), 0, wordCount, bpStream);
				}
				dyDeformableSurfaceCore.dirtyFlags = PxDeformableSurfaceDataFlags(0);
			}
		}

		return anyDirty;
	}

	/*******************************************************************************
	 *
	 *
	 * Triangle partition
	 *
	 *
	 ******************************************************************************/

#define FEMCLOTH_TEMP_PARTITION_SIZE 32

	PxU32 computeTrianglePartition(const uint4& triangle, const PxU32 partitionStartIndex, PxU32* partitionProgresses)
	{
		PxU32 partitionA = partitionProgresses[triangle.x];
		PxU32 partitionB = partitionProgresses[triangle.y];
		PxU32 partitionC = partitionProgresses[triangle.z];

		const PxU32 combinedMask = (~partitionA & ~partitionB & ~partitionC);
		PxU32 availablePartition = combinedMask == 0 ? FEMCLOTH_TEMP_PARTITION_SIZE : PxLowestSetBit(combinedMask);

		if(availablePartition == FEMCLOTH_TEMP_PARTITION_SIZE)
		{
			return 0xFFFFFFFF;
		}

		const PxU32 partitionBit = (1u << availablePartition);
		partitionA |= partitionBit;
		partitionB |= partitionBit;
		partitionC |= partitionBit;

		availablePartition += partitionStartIndex;

		partitionProgresses[triangle.x] = partitionA;
		partitionProgresses[triangle.y] = partitionB;
		partitionProgresses[triangle.z] = partitionC;

		return availablePartition;
	}

	void classifyTriangles(const uint4* const triangles, const PxArray<PxU32>& activeTriangles, PxU32 nbVerts, PxU32* partitionProgresses,
						   PxU32* tempTriangles, PxArray<PxU32>& trianglesPerPartition)
	{
		// initialize the partition progress counter to be zero
		PxMemZero(partitionProgresses, sizeof(PxU32) * nbVerts);
		PxU32 nbUnpartitionedTriangles = 0;

		for(PxU32 it = 0; it < activeTriangles.size(); ++it)
		{
			const PxU32 i = activeTriangles[it];
			const uint4& triangle = triangles[i];
			const PxU32 availablePartition = computeTrianglePartition(triangle, 0, partitionProgresses);

			if(availablePartition == 0xFFFFFFFF)
			{
				tempTriangles[nbUnpartitionedTriangles++] = it;
				continue;
			}

			trianglesPerPartition[availablePartition]++;
		}

		PxU32 partitionStartIndex = 0;
		while(nbUnpartitionedTriangles > 0)
		{
			// initialize the partition progress counter to be zero
			PxMemZero(partitionProgresses, sizeof(PxU32) * nbVerts);

			partitionStartIndex += FEMCLOTH_TEMP_PARTITION_SIZE;

			// keep partitioning the un-partitioned constraints and blat the whole thing to 0!
			trianglesPerPartition.resize(FEMCLOTH_TEMP_PARTITION_SIZE + trianglesPerPartition.size());
			PxMemZero(trianglesPerPartition.begin() + partitionStartIndex, sizeof(PxU32) * FEMCLOTH_TEMP_PARTITION_SIZE);

			PxU32 newNbUnpartitionedConstraints = 0;

			for(PxU32 i = 0; i < nbUnpartitionedTriangles; ++i)
			{
				const PxU32 triangleInd = tempTriangles[i];
				const uint4& triangle = triangles[activeTriangles[triangleInd]];
				const PxU32 availablePartition = computeTrianglePartition(triangle, partitionStartIndex, partitionProgresses);

				if(availablePartition == 0xFFFFFFFF)
				{
					tempTriangles[newNbUnpartitionedConstraints++] = triangleInd;
					continue;
				}

				trianglesPerPartition[availablePartition]++;
			}

			nbUnpartitionedTriangles = newNbUnpartitionedConstraints;
		}
	}

	void writeTriangles(const uint4* const triangles, const PxArray<PxU32>& activeTriangles, const PxU32 numVerts,
						PxU32* partitionProgresses, PxU32* tempTriangles, PxArray<PxU32>& orderedTriangles, PxU32* accumulatedTrianglesPerPartition)
	{
		// initialize the partition progress counter to be zero
		PxMemZero(partitionProgresses, sizeof(PxU32) * numVerts);

		PxU32 numUnpartitionedTriangles = 0;

		for(PxU32 it = 0; it < activeTriangles.size(); ++it)
		{
			const PxU32 i = activeTriangles[it];
			const uint4& triangle = triangles[i];

			const PxU32 availablePartition = computeTrianglePartition(triangle, 0, partitionProgresses);

			if(availablePartition == 0xFFFFFFFF)
			{
				tempTriangles[numUnpartitionedTriangles++] = it;
				continue;
			}

			// output triangle
			orderedTriangles[accumulatedTrianglesPerPartition[availablePartition]++] = it;
		}

		PxU32 partitionStartIndex = 0;

		while(numUnpartitionedTriangles > 0)
		{
			// initialize the partition progress counter to be zero
			PxMemZero(partitionProgresses, sizeof(PxU32) * numVerts);

			partitionStartIndex += FEMCLOTH_TEMP_PARTITION_SIZE;

			PxU32 newNumUnpartitionedConstraints = 0;

			for(PxU32 i = 0; i < numUnpartitionedTriangles; ++i)
			{
				const PxU32 triangleInd = tempTriangles[i];
				const uint4& triangle = triangles[activeTriangles[triangleInd]];

				const PxU32 availablePartition = computeTrianglePartition(triangle, partitionStartIndex, partitionProgresses);

				if(availablePartition == 0xFFFFFFFF)
				{
					tempTriangles[newNumUnpartitionedConstraints++] = triangleInd;
					continue;
				}

				// output triangles
				orderedTriangles[accumulatedTrianglesPerPartition[availablePartition]++] = triangleInd;
			}

			numUnpartitionedTriangles = newNumUnpartitionedConstraints;
		}
	}

	void PxgFEMClothCore::partitionTriangleSimData(PxgFEMCloth& femCloth, PxgFEMClothData& clothData, PxArray<PxU32>& orderedTriangles,
												   const PxArray<PxU32>& activeTriangles)
	{
		Cm::VirtualAllocatorCallback& hostAlloc = mAllocDesc.hostAlloc;

		if (activeTriangles.empty())
		{
			clothData.mMaxNbNonSharedTrisPerPartition = 0;
			femCloth.mNbNonSharedTriPartitions = 0;
			femCloth.mNonSharedTriClusterId = 0;
			return;
		}

		const PxU32 nbTriangles = activeTriangles.size();
		const PxU32 nbVerts = femCloth.mNbVerts;

		orderedTriangles.reserve(activeTriangles.size());
		orderedTriangles.forceSize_Unsafe(activeTriangles.size());

		// each vert has a partition progress counter
		PxU32* partitionProgresses = PX_ALLOCATE(PxU32, nbVerts, "partitionProgress");

		// this store the triangle index for the unpartitioned triangles
		PxU32* tempTriangles = PX_ALLOCATE(PxU32, nbTriangles, "tempTriangles");

		PxArray<PxU32> trianglesPerPartition;
		trianglesPerPartition.reserve(FEMCLOTH_TEMP_PARTITION_SIZE);
		trianglesPerPartition.forceSize_Unsafe(FEMCLOTH_TEMP_PARTITION_SIZE);

		PxMemZero(trianglesPerPartition.begin(), sizeof(PxU32) * FEMCLOTH_TEMP_PARTITION_SIZE);

		classifyTriangles(femCloth.mTriangleVertexIndices, activeTriangles, nbVerts, partitionProgresses, tempTriangles,
			trianglesPerPartition);

		// compute number of partitions
		PxU32 maxPartition = 0;
		for (PxU32 a = 0; a < trianglesPerPartition.size(); ++a, ++maxPartition)
		{
			if (trianglesPerPartition[a] == 0)
				break;
		}

		femCloth.mNonSharedTriAccumulatedPartitionsCP =
			reinterpret_cast<PxU32*>(hostAlloc.allocate(sizeof(PxU32) * maxPartition, PxsHeapStats::eSIMULATION_FEMCLOTH, PX_FL));

		// compute run sum
		PxU32 accumulation = 0;
		PxU32 maxTrianglesPerPartition = 0;
		PxU32 clusterId = maxPartition;

		for (PxU32 a = 0; a < maxPartition; ++a)
		{
			PxU32 count = trianglesPerPartition[a];
			femCloth.mNonSharedTriAccumulatedPartitionsCP[a] = accumulation;
			accumulation += count;

			maxTrianglesPerPartition = PxMax(count, maxTrianglesPerPartition);

			if (clusterId == maxPartition && count < PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
			{
				clusterId = a;
			}
			if (count >= PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
			{
				clusterId = maxPartition;
			}
		}

		femCloth.mNonSharedTriClusterId = clusterId;

		PX_ASSERT(accumulation == nbTriangles);

		femCloth.mNbNonSharedTriPartitions = maxPartition;
		clothData.mMaxNbNonSharedTrisPerPartition = maxTrianglesPerPartition;

		writeTriangles(femCloth.mTriangleVertexIndices, activeTriangles, nbVerts, partitionProgresses, tempTriangles, orderedTriangles,
			femCloth.mNonSharedTriAccumulatedPartitionsCP);

		//printf("DEBUG PRINTING Non-Shared Triangle Partitions: %i Triangles: %i, First Cluster Id: %i\n", maxPartition, activeTriangles.size(), clusterId);

		PX_FREE(partitionProgresses);
		PX_FREE(tempTriangles);
	}

	/*******************************************************************************
	 *
	 *
	 * Triangle-pair partition
	 *
	 *
	 ******************************************************************************/

	PxU32 computeTrianglePairPartition(const uint4& vertexIndices, const PxU32 partitionStartIndex, PxU32* partitionProgresses)
	{
		PxU32 partitionA = partitionProgresses[vertexIndices.x];
		PxU32 partitionB = partitionProgresses[vertexIndices.y];
		PxU32 partitionC = partitionProgresses[vertexIndices.z];
		PxU32 partitionD = partitionProgresses[vertexIndices.w];

		const PxU32 combinedMask = (~partitionA & ~partitionB & ~partitionC & ~partitionD);
		PxU32 availablePartition = combinedMask == 0 ? FEMCLOTH_TEMP_PARTITION_SIZE : PxLowestSetBit(combinedMask);

		if(availablePartition == FEMCLOTH_TEMP_PARTITION_SIZE)
		{
			return 0xFFFFFFFF;
		}

		const PxU32 partitionBit = (1u << availablePartition);
		partitionA |= partitionBit;
		partitionB |= partitionBit;
		partitionC |= partitionBit;
		partitionD |= partitionBit;

		availablePartition += partitionStartIndex;

		partitionProgresses[vertexIndices.x] = partitionA;
		partitionProgresses[vertexIndices.y] = partitionB;
		partitionProgresses[vertexIndices.z] = partitionC;
		partitionProgresses[vertexIndices.w] = partitionD;

		return availablePartition;
	}

	void classifyTrianglePairs(const PxArray<uint4>& trianglePairVertices, const PxArray<PxU32>& activeTrianglePairs, PxU32 nbVerts,
							   PxU32* partitionProgresses, PxU32* tempTrianglePairs, PxArray<PxU32>& trianglePairsPerPartition)
	{
		// initialize the partition progress counter to be zero
		PxMemZero(partitionProgresses, sizeof(PxU32) * nbVerts);
		PxU32 nbUnpartitionedTrianglePairs = 0;

		for(PxU32 it = 0; it < activeTrianglePairs.size(); ++it)
		{
			const PxU32 i = activeTrianglePairs[it];
			const uint4& vertexIndices = trianglePairVertices[i];
			const PxU32 availablePartition = computeTrianglePairPartition(vertexIndices, 0, partitionProgresses);

			if(availablePartition == 0xFFFFFFFF)
			{
				tempTrianglePairs[nbUnpartitionedTrianglePairs++] = it;
				continue;
			}

			trianglePairsPerPartition[availablePartition]++;
		}

		PxU32 partitionStartIndex = 0;
		while(nbUnpartitionedTrianglePairs > 0)
		{
			// initialize the partition progress counter to be zero
			PxMemZero(partitionProgresses, sizeof(PxU32) * nbVerts);

			partitionStartIndex += FEMCLOTH_TEMP_PARTITION_SIZE;

			// keep partitioning the un-partitioned constraints and blat the whole thing to 0!
			trianglePairsPerPartition.resize(FEMCLOTH_TEMP_PARTITION_SIZE + trianglePairsPerPartition.size());
			PxMemZero(trianglePairsPerPartition.begin() + partitionStartIndex, sizeof(PxU32) * FEMCLOTH_TEMP_PARTITION_SIZE);

			PxU32 newNbUnpartitionedConstraints = 0;

			for(PxU32 i = 0; i < nbUnpartitionedTrianglePairs; ++i)
			{
				const PxU32 trianglePairInd = tempTrianglePairs[i];
				const uint4& vertexIndices = trianglePairVertices[activeTrianglePairs[trianglePairInd]];
				const PxU32 availablePartition =
					computeTrianglePairPartition(vertexIndices, partitionStartIndex, partitionProgresses);

				if(availablePartition == 0xFFFFFFFF)
				{
					tempTrianglePairs[newNbUnpartitionedConstraints++] = trianglePairInd;
					continue;
				}

				trianglePairsPerPartition[availablePartition]++;
			}

			nbUnpartitionedTrianglePairs = newNbUnpartitionedConstraints;
		}
	}

	void writeTrianglePairs(const PxArray<uint4>& trianglePairVertices, const PxArray<PxU32>& activeTrianglePairs, const PxU32 numVerts,
							PxU32* partitionProgresses, PxU32* tempTrianglePairs, PxArray<PxU32>& orderedTrianglePairs,
							PxU32* accumulatedTrianglePairsPerPartition)
	{
		// initialize the partition progress counter to be zero
		PxMemZero(partitionProgresses, sizeof(PxU32) * numVerts);

		PxU32 numUnpartitionedTrianglePairs = 0;

		for(PxU32 it = 0; it < activeTrianglePairs.size(); ++it)
		{
			const PxU32 i = activeTrianglePairs[it];
			const uint4& vertexIndices = trianglePairVertices[i];
			const PxU32 availablePartition = computeTrianglePairPartition(vertexIndices, 0, partitionProgresses);

			if(availablePartition == 0xFFFFFFFF)
			{
				tempTrianglePairs[numUnpartitionedTrianglePairs++] = it;
				continue;
			}

			// output triangle-pair
			orderedTrianglePairs[accumulatedTrianglePairsPerPartition[availablePartition]++] = it;
		}

		PxU32 partitionStartIndex = 0;

		while(numUnpartitionedTrianglePairs > 0)
		{
			// initialize the partition progress counter to be zero
			PxMemZero(partitionProgresses, sizeof(PxU32) * numVerts);

			partitionStartIndex += FEMCLOTH_TEMP_PARTITION_SIZE;

			PxU32 newNumUnpartitionedConstraints = 0;

			for(PxU32 i = 0; i < numUnpartitionedTrianglePairs; ++i)
			{
				const PxU32 trianglePairInd = tempTrianglePairs[i];
				const uint4& vertexIndices = trianglePairVertices[activeTrianglePairs[trianglePairInd]];

				const PxU32 availablePartition =
					computeTrianglePairPartition(vertexIndices, partitionStartIndex, partitionProgresses);

				if(availablePartition == 0xFFFFFFFF)
				{
					tempTrianglePairs[newNumUnpartitionedConstraints++] = trianglePairInd;
					continue;
				}

				// output triangles
				orderedTrianglePairs[accumulatedTrianglePairsPerPartition[availablePartition]++] = trianglePairInd;
			}

			numUnpartitionedTrianglePairs = newNumUnpartitionedConstraints;
		}
	}

	PxU32* trianglePairPartitions(PxgFEMCloth& femCloth, PxArray<PxU32>& orderedTrianglePairs, const PxArray<PxU32>& activeTrianglePairs,
								  const PxArray<uint4>& trianglePairVertexIndices, bool isSharedTrianglePair)
	{
		const PxU32 nbTrianglePairs = activeTrianglePairs.size();
		const PxU32 nbVerts = femCloth.mNbVerts;

		// each vert has a partition progress counter
		PxU32* partitionProgresses = PX_ALLOCATE(PxU32, nbVerts, "partitionProgress");

		// this store the triangle-pair index for the unpartitioned triangle-pairs
		PxU32* tempTrianglePairs = PX_ALLOCATE(PxU32, nbTrianglePairs, "tempTrianglePairs");

		PxArray<PxU32> trianglePairsPerPartition;
		trianglePairsPerPartition.reserve(FEMCLOTH_TEMP_PARTITION_SIZE);
		trianglePairsPerPartition.forceSize_Unsafe(FEMCLOTH_TEMP_PARTITION_SIZE);

		PxMemZero(trianglePairsPerPartition.begin(), sizeof(PxU32) * FEMCLOTH_TEMP_PARTITION_SIZE);

		classifyTrianglePairs(trianglePairVertexIndices, activeTrianglePairs, nbVerts, partitionProgresses,
							  tempTrianglePairs, trianglePairsPerPartition);

		// compute number of partitions
		PxU32 maxPartition = 0;
		for(PxU32 a = 0; a < trianglePairsPerPartition.size(); ++a, ++maxPartition)
		{
			if(trianglePairsPerPartition[a] == 0)
				break;
		}

		PxU32* accumulatedTrianglePairsPerPartition =
			PX_ALLOCATE(PxU32, maxPartition, "accumulatedTrianglePairsPerPartition");

		// compute run sum
		PxU32 accumulation = 0;
		for(PxU32 a = 0; a < maxPartition; ++a)
		{
			PxU32 count = trianglePairsPerPartition[a];
			accumulatedTrianglePairsPerPartition[a] = accumulation;
			accumulation += count;
		}

		PX_ASSERT(accumulation == nbTrianglePairs);

		if(isSharedTrianglePair)
		{
			femCloth.mNbSharedTriPairPartitions = maxPartition;
			writeTrianglePairs(trianglePairVertexIndices, activeTrianglePairs, nbVerts, partitionProgresses, tempTrianglePairs,
							   orderedTrianglePairs, accumulatedTrianglePairsPerPartition);
		}
		else
		{
			femCloth.mNbNonSharedTriPairPartitions = maxPartition;
			writeTrianglePairs(trianglePairVertexIndices, activeTrianglePairs, nbVerts, partitionProgresses, tempTrianglePairs,
							   orderedTrianglePairs, accumulatedTrianglePairsPerPartition);
		}

		PX_FREE(partitionProgresses);
		PX_FREE(tempTrianglePairs);

		return accumulatedTrianglePairsPerPartition;
	}

	void combineTrianglePairPartitions(PxgFEMCloth& femCloth, PxArray<PxU32>& orderedTrianglePairs,
									   PxU32* accumulatedTrianglePairsPerPartition, PxgFEMClothData& clothData, PxU32 maximumPartitions,
									   const PxArray<PxU32>& activeTrianglePairs, const PxArray<uint4>& trianglePairVertexIndices,
									   bool isSharedTrianglePair, Cm::VirtualAllocatorCallback& hostAlloc)
	{
		const PxU32 nbTrianglePairs = activeTrianglePairs.size();
		const PxU32 nbVerts = femCloth.mNbVerts;

		PxU32 nbPartitions;
		PxU32* combineAccumulatedTrianglePairsPerPartition;
		//PxU32* orderedTrianglePairs;
		PxU32* accumulatedCopiesEachVerts;
		PxU32* remapOutput;

		if(isSharedTrianglePair)
		{
			nbPartitions = femCloth.mNbSharedTriPairPartitions;
			femCloth.mSharedTriPairAccumulatedPartitionsCP =
				reinterpret_cast<PxU32*>(hostAlloc.allocate(sizeof(PxU32) * nbPartitions, PxsHeapStats::eSIMULATION_FEMCLOTH, PX_FL));

			combineAccumulatedTrianglePairsPerPartition = femCloth.mSharedTriPairAccumulatedPartitionsCP;
			accumulatedCopiesEachVerts = femCloth.mSharedTriPairAccumulatedCopiesCP;
		}
		else
		{
			nbPartitions = femCloth.mNbNonSharedTriPairPartitions;
			femCloth.mNonSharedTriPairAccumulatedPartitionsCP =
				reinterpret_cast<PxU32*>(hostAlloc.allocate(sizeof(PxU32) * nbPartitions, PxsHeapStats::eSIMULATION_FEMCLOTH, PX_FL));

			combineAccumulatedTrianglePairsPerPartition = femCloth.mNonSharedTriPairAccumulatedPartitionsCP;
			accumulatedCopiesEachVerts = femCloth.mNonSharedTriPairAccumulatedCopiesCP;
		}

		maximumPartitions = PxMin(maximumPartitions, nbPartitions);

		PxArray<PxU32> tempOrderedTrianglePairs;
		tempOrderedTrianglePairs.reserve(orderedTrianglePairs.size());
		tempOrderedTrianglePairs.forceSize_Unsafe(orderedTrianglePairs.size());

		const PxU32 maxAccumulatedCP = (nbPartitions + maximumPartitions - 1) / maximumPartitions;

		const PxU32 partitionArraySize = maxAccumulatedCP * maximumPartitions;
		const PxU32 nbPartitionTables = partitionArraySize * nbVerts;

		PxU32* tempPartitionTablePerVert = PX_ALLOCATE(PxU32, nbPartitionTables, "tempPartitionTablePerVert");
		PxU32* tempRemapTablePerVert = PX_ALLOCATE(PxU32, nbPartitionTables, "tempRemapTablePerVert");

		// initialize partitionTablePerVert
		for(PxU32 i = 0; i < nbPartitionTables; ++i)
		{
			tempPartitionTablePerVert[i] = 0xffffffff;
			tempRemapTablePerVert[i] = 0xffffffff;
		}

		PxU32 maxTrianglePairsPerPartition = 0;
		PxU32 count = 0;
		PxU32 clusterId = maximumPartitions;

		for(PxU32 i = 0; i < maximumPartitions; ++i)
		{
			PxU32 totalTrianglePairs = 0;
			for(PxU32 j = 0; j < maxAccumulatedCP; ++j)
			{
				PxU32 partitionId = i + maximumPartitions * j;
				if(partitionId < nbPartitions)
				{
					const PxU32 startInd = partitionId == 0 ? 0 : accumulatedTrianglePairsPerPartition[partitionId - 1];
					const PxU32 endInd = accumulatedTrianglePairsPerPartition[partitionId];

					for(PxU32 k = startInd; k < endInd; ++k)
					{
						const PxU32 trianglePairInd = orderedTrianglePairs[k];
						tempOrderedTrianglePairs[count] = trianglePairInd;

						PxU32 index = i * maxAccumulatedCP + j;

						const uint4& vertexIndices = trianglePairVertexIndices[activeTrianglePairs[trianglePairInd]];
						tempPartitionTablePerVert[vertexIndices.x * partitionArraySize + index] = count;
						tempPartitionTablePerVert[vertexIndices.y * partitionArraySize + index] = count + nbTrianglePairs;
						tempPartitionTablePerVert[vertexIndices.z * partitionArraySize + index] = count + nbTrianglePairs * 2;
						tempPartitionTablePerVert[vertexIndices.w * partitionArraySize + index] = count + nbTrianglePairs * 3;
						count++;
					}

					totalTrianglePairs += (endInd - startInd);
				}
			}

			combineAccumulatedTrianglePairsPerPartition[i] = count;
			maxTrianglePairsPerPartition = PxMax(maxTrianglePairsPerPartition, totalTrianglePairs);

			if (clusterId == maximumPartitions && totalTrianglePairs < PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
			{
				clusterId = i;
			}
			if (totalTrianglePairs >= PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
			{
				clusterId = maximumPartitions;
			}
		}

		PX_ASSERT(count == nbTrianglePairs);

		PxMemCopy(orderedTrianglePairs.begin(), &tempOrderedTrianglePairs[0], sizeof(PxU32) * tempOrderedTrianglePairs.size());

		const PxU32 totalNumVerts = nbTrianglePairs * 4;

		PxU32* tempNumCopiesEachVerts = PX_ALLOCATE(PxU32, nbVerts, "numCopiesEachVerts");
		PxMemZero(tempNumCopiesEachVerts, sizeof(PxU32) * nbVerts);

		bool* tempHasOccupied = PX_ALLOCATE(bool, partitionArraySize, "tempHasOccupied");

		// compute num of copies and remap index
		for(PxU32 i = 0; i < nbVerts; ++i)
		{
			PxMemZero(tempHasOccupied, sizeof(bool) * partitionArraySize);

			PxU32* partitionTable = &tempPartitionTablePerVert[i * partitionArraySize];
			PxU32* remapTable = &tempRemapTablePerVert[i * partitionArraySize];
			for(PxU32 j = 0; j < maximumPartitions; ++j)
			{
				const PxU32 startInd = j * maxAccumulatedCP;
				PxU32 nextStartInd = (j + 1) * maxAccumulatedCP;

				for(PxU32 k = 0; k < maxAccumulatedCP; ++k)
				{
					const PxU32 index = startInd + k;
					if(partitionTable[index] != 0xffffffff)
					{
						bool found = false;
						for(PxU32 h = nextStartInd; h < partitionArraySize; ++h)
						{
							const PxU32 remapInd = partitionTable[h];
							if(remapInd != 0xffffffff && !tempHasOccupied[h])
							{
								// find it
								remapTable[index] = remapInd;
								found = true;
								tempHasOccupied[h] = true;
								nextStartInd++;

								break;
							}
						}

						if(!found)
						{
							tempNumCopiesEachVerts[i]++;
						}
					}
				}
			}
		}

		// compute runSum for the copies
		PxU32 totalCopies = 0;
		for(PxU32 i = 0; i < nbVerts; ++i)
		{
			totalCopies += tempNumCopiesEachVerts[i];
			accumulatedCopiesEachVerts[i] = totalCopies;
		}

		if(isSharedTrianglePair)
		{
			clothData.mMaxNbSharedTriPairsPerPartition = maxTrianglePairsPerPartition;
			femCloth.mNbSharedTriPairPartitions = PxMin(maximumPartitions, femCloth.mNbSharedTriPairPartitions);

			clothData.mSharedTriPairRemapOutputSize = totalNumVerts + totalCopies;

			femCloth.mSharedTriPairRemapOutputCP = reinterpret_cast<PxU32*>(
				hostAlloc.allocate(sizeof(PxU32) * clothData.mSharedTriPairRemapOutputSize, PxsHeapStats::eSIMULATION_FEMCLOTH, PX_FL));

			remapOutput = femCloth.mSharedTriPairRemapOutputCP;
			femCloth.mSharedTriPairClusterId = clusterId;
			//printf("DEBUG PRINTING Shared Tripair Partitions: %i Tripairs: %i, First Cluster: %i\n", nbPartitions, activeTrianglePairs.size(), clusterId);
		}
		else
		{
			clothData.mMaxNbNonSharedTriPairsPerPartition = maxTrianglePairsPerPartition;
			femCloth.mNbNonSharedTriPairPartitions = PxMin(maximumPartitions, femCloth.mNbNonSharedTriPairPartitions);
			clothData.mNonSharedTriPairRemapOutputSize = totalNumVerts + totalCopies;

			femCloth.mNonSharedTriPairRemapOutputCP = reinterpret_cast<PxU32*>(
				hostAlloc.allocate(sizeof(PxU32) * clothData.mNonSharedTriPairRemapOutputSize, PxsHeapStats::eSIMULATION_FEMCLOTH, PX_FL));

			remapOutput = femCloth.mNonSharedTriPairRemapOutputCP;
			femCloth.mNonSharedTriPairClusterId = clusterId;
			//printf("DEBUG PRINTING Non-Shared Tripair Partitions: %i Tripairs: %i, First Cluster: %i\n", nbPartitions, activeTrianglePairs.size(), clusterId);
		}

		for(PxU32 i = 0; i < nbVerts; ++i)
		{
			const PxU32 index = i * partitionArraySize;
			PxU32* partitionTable = &tempPartitionTablePerVert[index];
			PxU32* remapTable = &tempRemapTablePerVert[index];

			PxU32 accumulatedCount = 0;
			for(PxU32 j = 0; j < partitionArraySize; ++j)
			{
				const PxU32 vertInd = partitionTable[j];
				if(vertInd != 0xffffffff)
				{
					PxU32 remapInd = remapTable[j];

					// this remap is in the accumulation buffer
					if(remapInd == 0xffffffff)
					{
						const PxU32 start = (i == 0) ? 0 : accumulatedCopiesEachVerts[i - 1];
						remapInd = totalNumVerts + start + accumulatedCount;
						accumulatedCount++;
					}
					remapOutput[vertInd] = remapInd;
				}
			}
		}

		PX_FREE(tempNumCopiesEachVerts);
		PX_FREE(tempHasOccupied);
		PX_FREE(tempPartitionTablePerVert);
		PX_FREE(tempRemapTablePerVert);
	}

	void PxgFEMClothCore::partitionTrianglePairSimData(PxgFEMCloth& femCloth, PxgFEMClothData& clothData, PxU32 maximumPartitions,
													   PxArray<PxU32>& orderedTrianglePairs, const PxArray<PxU32>& activeTrianglePairs,
													   const PxArray<uint4>& trianglePairVertexIndices, bool isSharedTrianglePair)
	{
		if (activeTrianglePairs.empty())
		{
			if (isSharedTrianglePair)
			{
				clothData.mMaxNbSharedTriPairsPerPartition = 0;
				femCloth.mNbSharedTriPairPartitions = 0;
				clothData.mSharedTriPairRemapOutputSize = 0;
				femCloth.mSharedTriPairClusterId = 0;
			}
			else
			{
				clothData.mMaxNbNonSharedTriPairsPerPartition = 0;
				femCloth.mNbNonSharedTriPairPartitions = 0;
				clothData.mNonSharedTriPairRemapOutputSize = 0;
				femCloth.mNonSharedTriPairClusterId = 0;
			}

			return;
		}

		orderedTrianglePairs.reserve(activeTrianglePairs.size());
		orderedTrianglePairs.forceSize_Unsafe(activeTrianglePairs.size());

		PxU32* accumulatedTrianglePairsPerPartition = trianglePairPartitions(femCloth, orderedTrianglePairs, activeTrianglePairs, trianglePairVertexIndices, isSharedTrianglePair);

		combineTrianglePairPartitions(femCloth, orderedTrianglePairs, accumulatedTrianglePairsPerPartition, clothData, maximumPartitions,
									  activeTrianglePairs, trianglePairVertexIndices, isSharedTrianglePair, mAllocDesc.hostAlloc);

		PX_FREE(accumulatedTrianglePairsPerPartition);
	}

	void PxgFEMClothCore::drawContacts(PxRenderOutput& out)
	{
		PX_UNUSED(out);
	}

	namespace
	{
		struct PxgAvbdClothMeta
		{
			PxU64 mPositionInvMassPtr;
			PxU64 mVelocityInvMassPtr;
			PxU64 mAccumulatedDeltaPosPtr;
			PxU64 mDeltaPosPtr;
			PxU64 mRestPositionPtr;
			PxU64 mTriangleVertexIndicesPtr;
			PxU32 mVertBase;
			PxU32 mNbVerts;
			PxU32 mTriBase;
			PxU32 mNbTris;
			PxU32 mHingeBase;
			PxU32 mNbHinges;
			PxU32 mElementIndex;
			PxU32 mGpuRemapIndex;
			PxReal mRestOffset;
			PxReal mContactOffset;
			PxReal mSelfFilterDist;
			PxReal mLinearDamping;
			PxReal mMaxLinearVelocity;
			PxReal mDynamicFriction;
			PxReal mOgcRadius;
			PxReal mCharEdgeLen;
			PxReal mSelfQueryDist;
			PxReal mInterHalfRadius;
			PxReal mArealStiff;
			PxReal mMaxSubDisp;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdClothMeta) == 128);
		PX_COMPILE_TIME_ASSERT(sizeof(PxgFEMCloth) == 400 && PX_OFFSET_OF(PxgFEMCloth, mIsActive) == 380);

		struct PxgAvbdAnalyticObstacle
		{
			float4 mPosType;
			float4 mQuat;
			float4 mGeomFriction;
			float4 mLinVelRest;
			float4 mAngVelFlags;
			float4 mComPad;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdAnalyticObstacle) == 96);

		struct PxgAvbdGlobalDesc
		{
			PxU64 mClothMetas;
			PxU64 mClothIdToSlot;
			PxU64 mXStart;
			PxU64 mXHat;
			PxU64 mXDcd;
			PxU64 mXColorSnap;
			PxU64 mMinBoundBits;
			PxU64 mVertColors;
			PxU64 mColorVertOrder;
			PxU64 mTriVerts;
			PxU64 mTriDmInv;
			PxU64 mTriMat;
			PxU64 mVertTriOffsets;
			PxU64 mVertTriRefs;
			PxU64 mHingeVerts;
			PxU64 mHingeRest;
			PxU64 mVertHingeOffsets;
			PxU64 mVertHingeRefs;
			PxU64 mVertContactCounts;
			PxU64 mVertContactRefs;
			PxU64 mOgcCounts;
			PxU64 mOgcVerts;
			PxU64 mOgcWeights;
			PxU64 mOgcNormalC0;
			PxU64 mOgcTan0Mu;
			PxU64 mOgcTan1Radius;
			PxU64 mOgcRigidSlipStiff;
			PxU64 mOgcDualState;
			PxU64 mOgcRigidMeta;
			PxU64 mObstacles;
			PxU64 mObstacleDualState;
			PxU32 mNbActiveCloths;
			PxU32 mTotalVerts;
			PxU32 mTotalTris;
			PxU32 mTotalHinges;
			PxU32 mMaxOgcContacts;
			PxU32 mNbObstacles;
			PxU32 mMaxContactsPerVert;
			PxU32 mMaxObsPerVert;
			PxReal mGravityX;
			PxReal mGravityY;
			PxReal mGravityZ;
			PxReal mDt;
			PxReal mGamma;
			PxReal mSheetRadius;
			PxReal mPenBeta;
			PxReal mPenMax;
			PxU64  mHandledObsNodes;
			PxU32  mNbHandledObsNodes;
			PxU32  mAvbdFlags;
			PxReal mMaxSubEpochDisp;
			PxU32  mRigidMaterialCount;
			PxU64  mVertTetherOffsets;
			PxU64  mTetherData;
			PxU64  mBasisData;
			PxU64  mBasisScratch;
		};
		PX_COMPILE_TIME_ASSERT(sizeof(PxgAvbdGlobalDesc) == 368);

		static PX_FORCE_INLINE PxU32 packAvbdBitFloat(PxReal v)
		{
			PxU32 u;
			PxMemCopy(&u, &v, sizeof(u));
			return u;
		}

		// All offsets are in uint4 records. Each level has a header, per-support
		// ranges/stiffness, the transpose stencil, and two records per vertex.
		static void packAvbdLevel(PxArray<uint4>& data, const SurfaceBasisCook& level, PxU32 index)
		{
			uint4 header = {};
			header.x = data.size();
			header.w = level.stiffness.size();
			for (PxU32 i = 0; i < header.w; ++i)
				data.pushBack(uint4{level.offsets[i], level.offsets[i+1], packAvbdBitFloat(level.stiffness[i]), 0u});
			header.y = data.size();
			for (const auto& t : level.terms)
				data.pushBack(uint4{t.vertex, packAvbdBitFloat(t.weight), 0u, 0u});
			header.z = data.size();
			for (const auto& p : level.interpolation)
			{
				data.pushBack(uint4{p.id[0], p.id[1], p.id[2], p.id[3]});
				data.pushBack(uint4{packAvbdBitFloat(p.w[0]), packAvbdBitFloat(p.w[1]),
					packAvbdBitFloat(p.w[2]), packAvbdBitFloat(p.w[3])});
			}
			data[index] = header;
		}

		struct AvbdEdgeKey
		{
			PxU32 vMin;
			PxU32 vMax;
			PxU32 triIdx;
			PxU32 oppVert;
			PxU8  sameOrder; // 1 if tri edge runs vMin -> vMax, 0 if vMax -> vMin
		};
	}

	void PxgFEMClothCore::releaseAvbdClothCache()
	{
		mAvbdGlobalDescBuf.deallocate();
		mAvbdClothMetasBuf.deallocate();
		mAvbdClothIdToSlotBuf.deallocate();
		mAvbdXStartBuf.deallocate();
		mAvbdXHatBuf.deallocate();
		mAvbdXDcdBuf.deallocate();
		mAvbdXColorSnapBuf.deallocate();
		mAvbdMinBoundBitsBuf.deallocate();
		mAvbdVertColorsBuf.deallocate();
		mAvbdColorVertOrderBuf.deallocate();
		mAvbdTriVertsBuf.deallocate();
		mAvbdTriDmInvBuf.deallocate();
		mAvbdTriMatBuf.deallocate();
		mAvbdVertTriOffsetsBuf.deallocate();
		mAvbdVertTriRefsBuf.deallocate();
		mAvbdHingeVertsBuf.deallocate();
		mAvbdHingeRestBuf.deallocate();
		mAvbdVertHingeOffsetsBuf.deallocate();
		mAvbdVertHingeRefsBuf.deallocate();
		mAvbdVertTetherOffsetsBuf.deallocate();
		mAvbdTetherDataBuf.deallocate();
		mAvbdBasisDataBuf.deallocate();
		mAvbdBasisScratchBuf.deallocate();
		mAvbdSweepBuf.deallocate();
		mAvbdLeaves = 0;
		PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
		mAvbdVertContactCountsBuf.deallocate();
		mAvbdVertContactRefsBuf.deallocate();
		mAvbdOgcCountsBuf.deallocate();
		mAvbdOgcVertsBuf.deallocate();
		mAvbdOgcWeightsBuf.deallocate();
		mAvbdOgcNormalC0Buf.deallocate();
		mAvbdOgcTan0MuBuf.deallocate();
		mAvbdOgcTan1RadiusBuf.deallocate();
		mAvbdOgcRigidSlipStiffBuf.deallocate();
		mAvbdOgcDualStateBuf.deallocate();
		mAvbdOgcRigidMetaBuf.deallocate();
		mAvbdObstaclesBuf.deallocate();
		mAvbdObstacleDualStateBuf.deallocate();
		mAvbdHandledObsNodesBuf.deallocate();
		mAvbdBpContactDistBuf.deallocate();
		mAvbdNpContactDistBuf.deallocate();
		mAvbdClothsMetaHost.clear();
		mAvbdColorOffsets.clear();
		mAvbdHandledObsNodesHost.clear();
		mAvbdCacheValid = false;
		mAvbdHasPrevStep = false;
		mOgcCacheValid = false;
		mAvbdTotalVerts = 0;
		mAvbdTotalTris = 0;
		mAvbdTotalHinges = 0;
		mAvbdMaxColors = 0;
		mAvbdOgcCapacity = 0;
		mAvbdMaxContactsPerVert = 64;
		mAvbdMaxObsPerVert = 8;
		mAvbdObstacleCapacity = 0;
		mAvbdNbObstacles = 0;
	}

	bool PxgFEMClothCore::ensureAvbdClothCache(const PxVec3& gravity, PxReal dt, bool uploadStaticData)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		if (!nbActive)
			return false;

		const PxU32* activeCloths = mSimController->getActiveFEMCloths();
		PxgFEMCloth* femCloths = mSimController->getFEMCloths();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxsDeformableSurfaceMaterialData* materials = npCore->mGpuFEMClothMaterialManager.getCPUMaterialData();

		bool needsRebuild = !mAvbdCacheValid || (mAvbdClothsMetaHost.size() != nbActive);
		const PxsDeformableSurfaceMaterialData* sheetMaterial = NULL;
		SheetMaterialKey cookMaterial = {};
		if (nbActive == 1 && activeCloths[0] < bodySim.mDeformableSurfaces.size())
		{
			auto* surface = bodySim.mDeformableSurfaces[activeCloths[0]];
			if (surface && surface->getCore().materialHandles.size() == 1)
			{
				const auto& mat = materials[surface->getCore().materialHandles[0]];
				cookMaterial = SheetMaterialKey{mat.youngs, mat.poissons, mat.thickness, mat.bendingStiffness,
					mat.dynamicFriction, surface->getCore().surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING),
					mat.elasticityDamping == 0 && mat.bendingDamping == 0};
				if (cookMaterial.undamped)
					sheetMaterial = &mat;
			}
			needsRebuild |= !(mAvbdCookMaterial == cookMaterial);
		}
		if (!needsRebuild)
		{
			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || mAvbdClothsMetaHost[c].gpuRemapIndex != remapId || mAvbdClothsMetaHost[c].surface != surf ||
					mAvbdClothsMetaHost[c].mesh != mesh || mAvbdClothsMetaHost[c].nbVerts != mesh->getNbVerticesFast() ||
					mAvbdClothsMetaHost[c].nbTris != mesh->getNbTrianglesFast())
				{
					needsRebuild = true;
					break;
				}
			}
		}

		CUstream stream = uploadStaticData ? mStream : mGpuContext->mGpuBp->getBpStream();
		const PxU32 targetMaxObsPerVert = PxClamp<PxU32>(PxMax<PxU32>(2u, mAvbdNbObstacles), 2u, 32u);

		if (needsRebuild)
		{
			mAvbdHasPrevStep = false;
			mAvbdClothsMetaHost.resize(nbActive);
			mAvbdTotalVerts = 0;
			mAvbdTotalTris = 0;
			mAvbdTotalHinges = 0;

			mAvbdCookMaterial = cookMaterial;
			PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
			PxArray<uint4> basisData;
			SurfaceCook sheet;
			PxArray<uint4> triVertsHost;
			PxArray<float4> triDmInvHost;
			PxArray<float4> triMatHost;
			PxArray<uint4> hingeVertsHost;
			PxArray<float4> hingeRestHost;

			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh)
					return false;

				// The donor chart is defined on one planar rest mesh. Other meshes
				// retain the existing Slang discretization and coloring.
				if (sheetMaterial && mesh->getNbVerticesFast() && sheet.build(*mesh, *sheetMaterial))
				{
					basisData.resize(3);
					for (PxU32 i = 0; i < 3; ++i)
					{
						SurfaceBasisCook level;
						if (!level.build(*mesh, sheet, 2u << i))
						{
							basisData.clear();
							PxMemZero(mAvbdBasisCount, sizeof(mAvbdBasisCount));
							break;
						}
						packAvbdLevel(basisData, level, i);
						mAvbdBasisCount[i] = level.stiffness.size();
					}
				}

				const PxgFEMCloth& fc = femCloths[remapId];
				const Dy::DeformableSurfaceCore& dyCore = surf->getCore();
				const PxU16* matHandles = dyCore.materialHandles.begin();
				const PxU32 nbMatHandles = dyCore.materialHandles.size();
				const bool flatten = dyCore.surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_FLATTENING);

				const PxU32 nbVerts = mesh->getNbVerticesFast();
				const PxU32 nbTris = mesh->getNbTrianglesFast();
				const PxVec3* restVerts = mesh->getVerticesFast();
				const bool has16Bit = mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
				const PxU16* tris16 = has16Bit ? static_cast<const PxU16*>(mesh->getTrianglesFast()) : NULL;
				const PxU32* tris32 = !has16Bit ? static_cast<const PxU32*>(mesh->getTrianglesFast()) : NULL;
				const bool perTriMat = mesh->hasPerTriangleMaterials();

				AvbdClothHostMeta& hm = mAvbdClothsMetaHost[c];
				hm.surface = surf;
				hm.mesh = mesh;
				hm.nbVerts = nbVerts;
				hm.nbTris = nbTris;
				hm.elementIndex = fc.mElementIndex;
				hm.gpuRemapIndex = remapId;
				hm.vertBase = mAvbdTotalVerts;
				hm.triBase = mAvbdTotalTris;
				hm.hingeBase = mAvbdTotalHinges;
				hm.nbHinges = 0;
				hm.charEdgeLen = 0.05f;
				hm.arealStiff = 1.0e4f;

				if (mAvbdBasisCount[0])
				{
					// SurfaceCook emits triangles first, then four-corner hinges.
					// Convert the shared rest data to the existing Slang CSR layout.
					PxReal area = 0;
					for (const auto& e : sheet.elements)
					{
						if (e.rest.kind == Dy::AvbdNodalShellRest::Membrane)
						{
							triVertsHost.pushBack(uint4{e.node[0], e.node[1], e.node[2], c});
							triDmInvHost.pushBack(float4{e.rest.shape[1].x, e.rest.shape[1].y,
								e.rest.shape[2].x, e.rest.shape[2].y});
							triMatHost.pushBack(float4{e.rest.area, e.mu, e.lambda, sheetMaterial->dynamicFriction});
							area += e.rest.area;
						}
						else
						{
							hingeVertsHost.pushBack(uint4{e.node[0], e.node[1], e.node[2], e.node[3]});
							hingeRestHost.pushBack(float4{e.rest.length, flatten ? 1.f : e.rest.restCos,
								flatten ? 0.f : e.rest.restSin, e.bend*e.rest.length});
							++hm.nbHinges;
						}
					}
					hm.charEdgeLen = PxSqrt(2.f*area/PxReal(nbTris));
					hm.arealStiff = sheetMaterial->youngs*sheetMaterial->thickness;
					mAvbdTotalVerts += nbVerts;
					mAvbdTotalTris += nbTris;
					mAvbdTotalHinges += hm.nbHinges;
					continue;
				}

				PxArray<AvbdEdgeKey> edges;
				edges.reserve(nbTris * 3u);
				PxArray<PxReal> triAreas(nbTris, 0.0f);
				PxArray<PxsDeformableSurfaceMaterialData> triMatsCopy(nbTris);
				PxReal totalRestArea = 0.0f;
				PxReal areaWeightedEt = 0.0f;

				for (PxU32 t = 0; t < nbTris; ++t)
				{
					const PxU32 lv0 = has16Bit ? PxU32(tris16[3 * t + 0]) : tris32[3 * t + 0];
					const PxU32 lv1 = has16Bit ? PxU32(tris16[3 * t + 1]) : tris32[3 * t + 1];
					const PxU32 lv2 = has16Bit ? PxU32(tris16[3 * t + 2]) : tris32[3 * t + 2];

					const PxU32 gv0 = hm.vertBase + lv0;
					const PxU32 gv1 = hm.vertBase + lv1;
					const PxU32 gv2 = hm.vertBase + lv2;

					const PxU16 localMatIdx = perTriMat ? mesh->getTriangleMaterialIndex(t) : 0u;
					const PxU16 globalMatIdx = (nbMatHandles > 0)
						? matHandles[PxMin<PxU32>(localMatIdx, nbMatHandles - 1u)]
						: 0u;
					const PxsDeformableSurfaceMaterialData& mat = materials[globalMatIdx];
					triMatsCopy[t] = mat;

					const PxVec3& r0 = restVerts[lv0];
					const PxVec3& r1 = restVerts[lv1];
					const PxVec3& r2 = restVerts[lv2];
					const PxVec3 e = r1 - r0;
					const PxVec3 f = r2 - r0;
					const PxReal eLen = e.magnitude();
					const PxVec3 crossEF = e.cross(f);
					const PxReal det = crossEF.magnitude();
					const PxReal restArea = 0.5f * det;
					triAreas[t] = restArea;

					PxReal dmInv00 = 0.f, dmInv01 = 0.f, dmInv10 = 0.f, dmInv11 = 0.f;
					if (eLen > 1e-8f && det > 1e-12f)
					{
						const PxVec3 u0 = e / eLen;
						const PxVec3 n = crossEF / det;
						const PxVec3 u1 = n.cross(u0);
						const PxReal fx = f.dot(u0);
						const PxReal fy = f.dot(u1);
						const PxReal det2 = eLen * fy;
						if (PxAbs(det2) > 1e-12f)
						{
							dmInv00 = 1.0f / eLen;
							dmInv01 = -fx / det2;
							dmInv10 = 0.0f;
							dmInv11 = eLen / det2;
						}
					}

					const PxReal nu = PxClamp(mat.poissons, -0.95f, 0.495f);
					const PxReal Et = PxMax(mat.youngs, 0.0f) * PxMax(mat.thickness, 1e-5f);
					const PxReal mu = Et / (2.0f * (1.0f + nu));
					const PxReal lambda = Et * nu / (1.0f - nu * nu);
					totalRestArea += restArea;
					areaWeightedEt += restArea * Et;

					uint4 tv; tv.x = gv0; tv.y = gv1; tv.z = gv2; tv.w = c;
					triVertsHost.pushBack(tv);
					float4 dm; dm.x = dmInv00; dm.y = dmInv01; dm.z = dmInv10; dm.w = dmInv11;
					triDmInvHost.pushBack(dm);
					float4 tm; tm.x = restArea; tm.y = mu; tm.z = lambda; tm.w = mat.dynamicFriction;
					triMatHost.pushBack(tm);

					const PxU32 lverts[3] = { lv0, lv1, lv2 };
					for (PxU32 k = 0; k < 3; ++k)
					{
						const PxU32 a = lverts[k];
						const PxU32 b = lverts[(k + 1) % 3];
						const PxU32 opp = lverts[(k + 2) % 3];
						AvbdEdgeKey ek;
						ek.sameOrder = (a < b) ? 1u : 0u;
						ek.vMin = PxMin(a, b);
						ek.vMax = PxMax(a, b);
						ek.triIdx = t;
						ek.oppVert = opp;
						edges.pushBack(ek);
					}
				}

				std::sort(edges.begin(), edges.end(), [](const AvbdEdgeKey& a, const AvbdEdgeKey& b) {
					if (a.vMin != b.vMin) return a.vMin < b.vMin;
					if (a.vMax != b.vMax) return a.vMax < b.vMax;
					return a.triIdx < b.triIdx;
				});

				for (PxU32 idx = 0; idx + 1 < edges.size(); )
				{
					if (edges[idx].vMin == edges[idx + 1].vMin && edges[idx].vMax == edges[idx + 1].vMax)
					{
						const AvbdEdgeKey& k0 = edges[idx];
						const AvbdEdgeKey& k1 = edges[idx + 1];
						const PxU32 e0 = k0.sameOrder ? k0.vMin : k0.vMax;
						const PxU32 e1 = k0.sameOrder ? k0.vMax : k0.vMin;
						const PxU32 opp0 = k0.oppVert;
						const PxU32 opp1 = k1.oppVert;

						const PxVec3& rE0 = restVerts[e0];
						const PxVec3& rE1 = restVerts[e1];
						const PxVec3& rO0 = restVerts[opp0];
						const PxVec3& rO1 = restVerts[opp1];
						const PxVec3 h = rE1 - rE0;
						const PxReal hLen = h.magnitude();
						if (hLen > 1e-7f)
						{
							const PxVec3 axis = h / hLen;
							const PxVec3 n0 = h.cross(rO0 - rE0);
							const PxVec3 n1 = (rO1 - rE0).cross(h);
							const PxReal n0Len = n0.magnitude();
							const PxReal n1Len = n1.magnitude();
							if (n0Len > 1e-8f && n1Len > 1e-8f)
							{
								const PxVec3 un0 = n0 / n0Len;
								const PxVec3 un1 = n1 / n1Len;
								const PxReal restCos = flatten ? 1.0f : PxClamp(un0.dot(un1), -1.0f, 1.0f);
								const PxReal restSin = flatten ? 0.0f : axis.dot(un0.cross(un1));

								const PxsDeformableSurfaceMaterialData& m0 = triMatsCopy[k0.triIdx];
								const PxsDeformableSurfaceMaterialData& m1 = triMatsCopy[k1.triIdx];
								const PxReal inBend = 0.5f * (m0.bendingStiffness + m1.bendingStiffness);
								const PxReal thick = 0.5f * (m0.thickness + m1.thickness);
								const PxReal dualLen = 2.0f * (triAreas[k0.triIdx] + triAreas[k1.triIdx]) / (3.0f * hLen);
								const PxReal kFlex = (inBend > 0.0f && dualLen > 1e-8f)
									? (inBend * thick * thick * thick) * (hLen / dualLen)
									: 0.0f;

								uint4 hv;
								hv.x = hm.vertBase + opp0;
								hv.y = hm.vertBase + opp1;
								hv.z = hm.vertBase + e0;
								hv.w = hm.vertBase + e1;
								hingeVertsHost.pushBack(hv);

								float4 hr;
								hr.x = hLen;
								hr.y = restCos;
								hr.z = restSin;
								hr.w = kFlex;
								hingeRestHost.pushBack(hr);
								++hm.nbHinges;
							}
						}
						idx += 2;
					}
					else
					{
						++idx;
					}
				}

				hm.charEdgeLen = (nbTris > 0u && totalRestArea > 1.0e-12f) ? PxSqrt(2.0f * totalRestArea / PxReal(nbTris)) : 0.05f;
				hm.arealStiff = (totalRestArea > 1.0e-12f) ? (areaWeightedEt / totalRestArea) : 1.0e4f;
				mAvbdTotalVerts += nbVerts;
				mAvbdTotalTris += nbTris;
				mAvbdTotalHinges += hm.nbHinges;
			}

			// Build vertex-to-tri and vertex-to-hinge CSR + vertex graph coloring
			PxArray<PxU32> triCounts(mAvbdTotalVerts, 0u);
			for (PxU32 t = 0; t < mAvbdTotalTris; ++t)
			{
				const uint4& tv = triVertsHost[t];
				++triCounts[tv.x];
				++triCounts[tv.y];
				++triCounts[tv.z];
			}
			PxArray<PxU32> vertTriOffsets(mAvbdTotalVerts + 1u, 0u);
			for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				vertTriOffsets[v + 1u] = vertTriOffsets[v] + triCounts[v];

			PxArray<PxU32> triWriteCursor = vertTriOffsets;
			PxArray<PxU32> vertTriRefs(vertTriOffsets[mAvbdTotalVerts]);
			for (PxU32 t = 0; t < mAvbdTotalTris; ++t)
			{
				const uint4& tv = triVertsHost[t];
				vertTriRefs[triWriteCursor[tv.x]++] = (t << 2u) | 0u;
				vertTriRefs[triWriteCursor[tv.y]++] = (t << 2u) | 1u;
				vertTriRefs[triWriteCursor[tv.z]++] = (t << 2u) | 2u;
			}

			PxArray<PxU32> hingeCounts(mAvbdTotalVerts, 0u);
			for (PxU32 h = 0; h < mAvbdTotalHinges; ++h)
			{
				const uint4& hv = hingeVertsHost[h];
				++hingeCounts[hv.x];
				++hingeCounts[hv.y];
				++hingeCounts[hv.z];
				++hingeCounts[hv.w];
			}
			PxArray<PxU32> vertHingeOffsets(mAvbdTotalVerts + 1u, 0u);
			for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				vertHingeOffsets[v + 1u] = vertHingeOffsets[v] + hingeCounts[v];

			PxArray<PxU32> hingeWriteCursor = vertHingeOffsets;
			PxArray<PxU32> vertHingeRefs(PxMax<PxU32>(1u, vertHingeOffsets[mAvbdTotalVerts]), 0u);
			for (PxU32 h = 0; h < mAvbdTotalHinges; ++h)
			{
				const uint4& hv = hingeVertsHost[h];
				vertHingeRefs[hingeWriteCursor[hv.x]++] = (h << 2u) | 0u;
				vertHingeRefs[hingeWriteCursor[hv.y]++] = (h << 2u) | 1u;
				vertHingeRefs[hingeWriteCursor[hv.z]++] = (h << 2u) | 2u;
				vertHingeRefs[hingeWriteCursor[hv.w]++] = (h << 2u) | 3u;
			}

			// Cooked multi-hop unilateral tension tethers (4-hop & 12-hop along rest-space rays)
			// evaluated against color-synchronized xColorSnap so 4 outer iterations cover the drape radius.
			PxArray<PxU32> vertTetherOffsets(mAvbdTotalVerts + 1u, 0u);
			PxArray<float4> tetherDataHost;
			if (!mAvbdBasisCount[0])
			{
				PxArray<PxU32> adjOffsets(mAvbdTotalVerts + 1u, 0u);
				PxArray<PxU32> adjNeighbors;
				adjNeighbors.reserve(mAvbdTotalVerts * 6u);
				PxArray<PxVec3> allRestVerts(mAvbdTotalVerts, PxVec3(0.0f));
				PxArray<PxReal> vertArealStiff(mAvbdTotalVerts, 0.0f);
				PxArray<PxU32> vertClothNb(mAvbdTotalVerts, 0u);

				for (PxU32 c = 0; c < nbActive; ++c)
				{
					const PxU32 vBeg = mAvbdClothsMetaHost[c].vertBase;
					const PxU32 nbV = mAvbdClothsMetaHost[c].nbVerts;
					const PxReal aStiff = mAvbdClothsMetaHost[c].arealStiff;
					const PxVec3* meshVerts = mAvbdClothsMetaHost[c].mesh ? mAvbdClothsMetaHost[c].mesh->getVerticesFast() : NULL;
					for (PxU32 lv = 0; lv < nbV; ++lv)
					{
						allRestVerts[vBeg + lv] = meshVerts ? meshVerts[lv] : PxVec3(0.0f);
						vertArealStiff[vBeg + lv] = aStiff;
						vertClothNb[vBeg + lv] = nbV;
					}
				}

				PxArray<PxU32> localNbs;
				localNbs.reserve(16u);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				{
					adjOffsets[v] = adjNeighbors.size();
					localNbs.forceSize_Unsafe(0);
					for (PxU32 it = vertTriOffsets[v]; it < vertTriOffsets[v + 1u]; ++it)
					{
						const uint4& tv = triVertsHost[vertTriRefs[it] >> 2u];
						const PxU32 vs[3] = { tv.x, tv.y, tv.z };
						for (PxU32 k = 0; k < 3u; ++k)
						{
							const PxU32 nb = vs[k];
							if (nb == v) continue;
							bool seen = false;
							for (PxU32 j = 0; j < localNbs.size(); ++j)
							{
								if (localNbs[j] == nb) { seen = true; break; }
							}
							if (!seen) localNbs.pushBack(nb);
						}
					}
					for (PxU32 j = 0; j < localNbs.size(); ++j)
						adjNeighbors.pushBack(localNbs[j]);
				}
				adjOffsets[mAvbdTotalVerts] = adjNeighbors.size();

				tetherDataHost.reserve(mAvbdTotalVerts * 12u);
				PxU32 addedTargets[12];
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
				{
					vertTetherOffsets[v] = tetherDataHost.size();
					const PxReal aStiff = vertArealStiff[v];
					if (vertClothNb[v] < 256u || aStiff <= 0.0f)
						continue;

					const PxU32 nBeg = adjOffsets[v];
					const PxU32 nEnd = adjOffsets[v + 1u];
					const PxU32 rayLim = PxMin<PxU32>(6u, nEnd - nBeg);
					PxU32 nbAdded = 0u;
					const PxVec3 pStart = allRestVerts[v];

					for (PxU32 r = 0; r < rayLim; ++r)
					{
						const PxU32 firstNb = adjNeighbors[nBeg + r];
						const PxVec3 d0 = allRestVerts[firstNb] - pStart;
						const PxReal len0 = d0.magnitude();
						if (len0 <= 1.0e-6f) continue;

						PxU32 prev = v;
						PxU32 cur = firstNb;
						PxVec3 dir = d0 / len0;
						PxReal arcLen = len0;

						for (PxU32 hop = 2u; hop <= 12u; ++hop)
						{
							const PxU32 cBeg = adjOffsets[cur];
							const PxU32 cEnd = adjOffsets[cur + 1u];
							PxU32 bestNb = 0xffffffffu;
							PxReal bestDot = 0.25f;
							PxReal bestLen = 0.0f;
							PxVec3 bestDir(0.0f);
							const PxVec3 pCur = allRestVerts[cur];
							for (PxU32 j = cBeg; j < cEnd; ++j)
							{
								const PxU32 candNb = adjNeighbors[j];
								if (candNb == prev || candNb == v) continue;
								const PxVec3 seg = allRestVerts[candNb] - pCur;
								const PxReal segL = seg.magnitude();
								if (segL <= 1.0e-6f) continue;
								const PxVec3 segDir = seg / segL;
								const PxReal align = segDir.dot(dir);
								if (align > bestDot)
								{
									bestDot = align;
									bestNb = candNb;
									bestLen = segL;
									bestDir = segDir;
								}
							}
							if (bestNb == 0xffffffffu) break;
							arcLen += bestLen;
							dir = bestDir;
							prev = cur;
							cur = bestNb;

							if (hop == 4u || hop == 12u)
							{
								bool dup = false;
								for (PxU32 a = 0; a < nbAdded; ++a)
								{
									if (addedTargets[a] == cur) { dup = true; break; }
								}
								if (!dup && nbAdded < 12u)
								{
									addedTargets[nbAdded++] = cur;
									const PxReal maxLen = 1.004f * arcLen;
									const PxReal kStiff = (hop == 4u) ? (0.28f * aStiff / 4.0f) : (0.22f * aStiff / 12.0f);
									const PxU32 packedTarget = cur;
									float targetBits = 0.0f;
									PxMemCopy(&targetBits, &packedTarget, sizeof(targetBits));
									tetherDataHost.pushBack(make_float4(targetBits, maxLen, kStiff, 0.0f));
								}
							}
						}
					}
				}
				vertTetherOffsets[mAvbdTotalVerts] = tetherDataHost.size();
			}

			PxArray<PxU32> colorVertOrder, vertColors;
			if (mAvbdBasisCount[0])
			{
				mAvbdColorOffsets = sheet.colorEnds;
				mAvbdMaxColors = sheet.colorEnds.size() - 1;
				colorVertOrder = sheet.order;
				vertColors = sheet.colors;
			}
			else
			{
				// Greedy vertex coloring across 1-ring (triangles) so every color is 1-ring GS-independent;
				// 2-ring opposite hinge wings and OGC contacts read mAvbdXColorSnapBuf.
				vertColors.resize(mAvbdTotalVerts, 0xffffffffu);
				PxArray<PxU32> usedMark(64u, 0xffffffffu);
				mAvbdMaxColors = 0u;

				for (PxU32 c = 0; c < nbActive; ++c)
				{
					const PxU32 vBeg = mAvbdClothsMetaHost[c].vertBase;
					const PxU32 vEnd = vBeg + mAvbdClothsMetaHost[c].nbVerts;
					for (PxU32 v = vBeg; v < vEnd; ++v)
					{
						for (PxU32 it = vertTriOffsets[v]; it < vertTriOffsets[v + 1u]; ++it)
						{
							const uint4& tv = triVertsHost[vertTriRefs[it] >> 2u];
							const PxU32 vs[3] = { tv.x, tv.y, tv.z };
							for (PxU32 k = 0; k < 3; ++k)
							{
								if (vs[k] != v && vertColors[vs[k]] != 0xffffffffu)
								{
									const PxU32 cIdx = vertColors[vs[k]];
									if (cIdx >= usedMark.size())
										usedMark.resize(cIdx + 16u, 0xffffffffu);
									usedMark[cIdx] = v;
								}
							}
						}
						PxU32 chosen = 0u;
						while (chosen < usedMark.size() && usedMark[chosen] == v)
							++chosen;
						vertColors[v] = chosen;
						if (chosen + 1u > mAvbdMaxColors)
							mAvbdMaxColors = chosen + 1u;
					}
				}
				mAvbdMaxColors = PxMax<PxU32>(1u, mAvbdMaxColors);

				PxArray<PxU32> colorCounts(mAvbdMaxColors, 0u);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
					++colorCounts[vertColors[v]];

				mAvbdColorOffsets.resize(mAvbdMaxColors + 1u);
				mAvbdColorOffsets[0] = 0u;
				for (PxU32 c = 0; c < mAvbdMaxColors; ++c)
					mAvbdColorOffsets[c + 1u] = mAvbdColorOffsets[c] + colorCounts[c];

				PxArray<PxU32> colorCursor = mAvbdColorOffsets;
				colorVertOrder.resize(mAvbdTotalVerts);
				for (PxU32 v = 0; v < mAvbdTotalVerts; ++v)
					colorVertOrder[colorCursor[vertColors[v]]++] = v;
			}

			// Allocate and upload GPU static & dynamic buffers
			const PxU32 nbTotalCloths = PxMax<PxU32>(1u, core->getNumTotalFEMCloths());
			PxArray<PxU32> clothIdToSlot(nbTotalCloths, 0xffffffffu);
			for (PxU32 c = 0; c < nbActive; ++c)
			{
				const PxU32 rid = mAvbdClothsMetaHost[c].gpuRemapIndex;
				if (rid < nbTotalCloths)
					clothIdToSlot[rid] = c;
			}

			if (mAvbdBasisCount[0])
			{
				mAvbdBasisDataBuf.allocate(basisData.size() * sizeof(uint4), PX_FL);
				mAvbdBasisScratchBuf.allocate((2u * mAvbdTotalVerts + 3u * mAvbdBasisCount[0]) * sizeof(float4), PX_FL);
				mCudaContext->memcpyHtoDAsync(mAvbdBasisDataBuf.getDevicePtr(), basisData.begin(), basisData.size() * sizeof(uint4), stream);
			}
			mAvbdGlobalDescBuf.allocate(sizeof(PxgAvbdGlobalDesc), PX_FL);
			mAvbdClothMetasBuf.allocate(PxMax<PxU32>(1u, nbActive) * sizeof(PxgAvbdClothMeta), PX_FL);
			mAvbdClothIdToSlotBuf.allocate(nbTotalCloths * sizeof(PxU32), PX_FL);

			const PxU32 vCap = PxMax<PxU32>(1u, mAvbdTotalVerts);
			const PxU32 tCap = PxMax<PxU32>(1u, mAvbdTotalTris);
			const PxU32 hCap = PxMax<PxU32>(1u, mAvbdTotalHinges);

			mAvbdXStartBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXHatBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXDcdBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdXColorSnapBuf.allocate(vCap * sizeof(float4), PX_FL);
			mAvbdVertColorsBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdColorVertOrderBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdTriVertsBuf.allocate(tCap * sizeof(uint4), PX_FL);
			mAvbdTriDmInvBuf.allocate(tCap * sizeof(float4), PX_FL);
			mAvbdTriMatBuf.allocate(tCap * sizeof(float4), PX_FL);
			mAvbdVertTriOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdVertTriRefsBuf.allocate(PxMax<PxU32>(1u, vertTriRefs.size()) * sizeof(PxU32), PX_FL);
			mAvbdHingeVertsBuf.allocate(hCap * sizeof(uint4), PX_FL);
			mAvbdHingeRestBuf.allocate(hCap * sizeof(float4), PX_FL);
			mAvbdVertHingeOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdVertHingeRefsBuf.allocate(PxMax<PxU32>(1u, vertHingeRefs.size()) * sizeof(PxU32), PX_FL);
			mAvbdVertTetherOffsetsBuf.allocate((mAvbdTotalVerts + 1u) * sizeof(PxU32), PX_FL);
			mAvbdTetherDataBuf.allocate(PxMax<PxU32>(1u, tetherDataHost.size()) * sizeof(float4), PX_FL);
			mAvbdVertContactCountsBuf.allocate(vCap * sizeof(PxU32), PX_FL);
			mAvbdMaxObsPerVert = targetMaxObsPerVert;
			mAvbdMaxContactsPerVert = (vCap <= 65536u) ? 128u : 64u;
			mAvbdObstacleDualStateBuf.allocate(vCap * mAvbdMaxObsPerVert * sizeof(float4), PX_FL);

			// The sheet compiler also emits three vertex/opposite-edge tests
			// per face, independently of the NP and swept-pair contact pool.
			// Budget their rows before applying the chart's per-vertex limit.
			const PxU64 sheetRows = PxU64(mMaxContacts) + 3ull*tCap;
			mAvbdOgcCapacity = mAvbdBasisCount[0] ? PxU32(PxMin<PxU64>(sheetRows, 32ull*vCap)) :
				PxMin<PxU32>(PxMax<PxU32>(65536u, mMaxContacts), PxClamp<PxU32>(vCap * 32u, 131072u, 262144u));
			const PxU64 rigidBytes = PxU64(vCap)*mAvbdMaxContactsPerVert*sizeof(PxU32);
			bool sharedRefs = false;
			if (mAvbdBasisCount[0])
			{
				mAvbdLeaves = 1;
				while (8u*mAvbdLeaves < tCap) mAvbdLeaves *= 2;
				// One swept box per face and heap node, six compact pairs per row.
				const PxU64 boxes = tCap + 2u*mAvbdLeaves;
				// Particle sorting has finished on mStream. Keep the rigid
				// references in the prefix. The tail holds boxes and pairs
				// until SheetCompile returns, then SheetPack overwrites it
				// with at most six uint references per row. The live link
				// lists stay in mAvbdMinBoundBitsBuf throughout the pack.
				const PxU64 bytes = 32u*boxes + 8ull*6u*mAvbdOgcCapacity;
				sharedRefs = rigidBytes + bytes <= mTempCellsHistogramBuf.getSize();
				if (bytes > mTempCellsHistogramBuf.getSize() && bytes > mAvbdSweepBuf.getSize())
					mAvbdSweepBuf.allocate(bytes, PX_FL);
			}
			const PxU32 corners = mAvbdBasisCount[0] ? 6u*mAvbdOgcCapacity : 0u;
			mAvbdMinBoundBitsBuf.allocate(((mAvbdBasisCount[0] ? 3u : 1u)*vCap + corners)*sizeof(PxU32), PX_FL);
			if (sharedRefs)
				mAvbdVertContactRefsBuf.deallocate();
			else
				mAvbdVertContactRefsBuf.allocate(rigidBytes + PxU64(corners)*sizeof(PxU32), PX_FL);
			mAvbdOgcCountsBuf.allocate(5u * sizeof(PxU32), PX_FL);
			mAvbdOgcVertsBuf.allocate(mAvbdOgcCapacity * sizeof(uint4), PX_FL);
			mAvbdOgcWeightsBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcNormalC0Buf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcTan0MuBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcTan1RadiusBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcRigidSlipStiffBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcDualStateBuf.allocate(mAvbdOgcCapacity * sizeof(float4), PX_FL);
			mAvbdOgcRigidMetaBuf.allocate(mAvbdOgcCapacity * sizeof(uint4), PX_FL);

			mCudaContext->memcpyHtoDAsync(mAvbdClothIdToSlotBuf.getDevicePtr(), clothIdToSlot.begin(), clothIdToSlot.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdVertColorsBuf.getDevicePtr(), vertColors.begin(), vertColors.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdColorVertOrderBuf.getDevicePtr(), colorVertOrder.begin(), colorVertOrder.size() * sizeof(PxU32), stream);
			if (mAvbdTotalTris > 0)
			{
				mCudaContext->memcpyHtoDAsync(mAvbdTriVertsBuf.getDevicePtr(), triVertsHost.begin(), mAvbdTotalTris * sizeof(uint4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdTriDmInvBuf.getDevicePtr(), triDmInvHost.begin(), mAvbdTotalTris * sizeof(float4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdTriMatBuf.getDevicePtr(), triMatHost.begin(), mAvbdTotalTris * sizeof(float4), stream);
			}
			mCudaContext->memcpyHtoDAsync(mAvbdVertTriOffsetsBuf.getDevicePtr(), vertTriOffsets.begin(), vertTriOffsets.size() * sizeof(PxU32), stream);
			if (!vertTriRefs.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdVertTriRefsBuf.getDevicePtr(), vertTriRefs.begin(), vertTriRefs.size() * sizeof(PxU32), stream);
			if (mAvbdTotalHinges > 0)
			{
				mCudaContext->memcpyHtoDAsync(mAvbdHingeVertsBuf.getDevicePtr(), hingeVertsHost.begin(), mAvbdTotalHinges * sizeof(uint4), stream);
				mCudaContext->memcpyHtoDAsync(mAvbdHingeRestBuf.getDevicePtr(), hingeRestHost.begin(), mAvbdTotalHinges * sizeof(float4), stream);
			}
			mCudaContext->memcpyHtoDAsync(mAvbdVertHingeOffsetsBuf.getDevicePtr(), vertHingeOffsets.begin(), vertHingeOffsets.size() * sizeof(PxU32), stream);
			if (!vertHingeRefs.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdVertHingeRefsBuf.getDevicePtr(), vertHingeRefs.begin(), vertHingeRefs.size() * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mAvbdVertTetherOffsetsBuf.getDevicePtr(), vertTetherOffsets.begin(), vertTetherOffsets.size() * sizeof(PxU32), stream);
			if (!tetherDataHost.empty())
				mCudaContext->memcpyHtoDAsync(mAvbdTetherDataBuf.getDevicePtr(), tetherDataHost.begin(), tetherDataHost.size() * sizeof(float4), stream);

			mCudaContext->memsetD32Async(mAvbdOgcCountsBuf.getDevicePtr(), 0, 4u, stream);
			mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0, (vCap * mAvbdMaxObsPerVert * sizeof(float4)) / sizeof(PxU32), stream);
			mAvbdCacheValid = true;
		}
		else
		{
			const PxU32 vCap = PxMax<PxU32>(1u, mAvbdTotalVerts);
			const PxU64 reqObsBytes = PxU64(vCap) * targetMaxObsPerVert * sizeof(float4);
			if (targetMaxObsPerVert > mAvbdMaxObsPerVert || mAvbdObstacleDualStateBuf.getSize() < reqObsBytes)
			{
				mAvbdMaxObsPerVert = targetMaxObsPerVert;
				mAvbdObstacleDualStateBuf.allocate(reqObsBytes, PX_FL);
				mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0, PxU32(reqObsBytes / sizeof(PxU32)), stream);
			}
		}

		// Refresh per-cloth metadata every call so runtime material/damping/buffer updates take effect
		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		const PxReal gravMag = gravity.magnitude();
		const PxReal maxSubEpochDisp = PxMax(0.02f, 30.0f * dtSafe + 0.5f * gravMag * dtSafe * dtSafe);
		PxArray<PxgAvbdClothMeta> metasGpu(nbActive);
		for (PxU32 c = 0; c < nbActive; ++c)
		{
			const AvbdClothHostMeta& hm = mAvbdClothsMetaHost[c];
			const PxgFEMCloth& fc = femCloths[hm.gpuRemapIndex];
			const Dy::DeformableSurfaceCore& dyCore = hm.surface->getCore();
			const PxU16* matHandles = dyCore.materialHandles.begin();
			const PxU32 nbMatHandles = dyCore.materialHandles.size();
			const PxReal matFric = (nbMatHandles > 0) ? materials[matHandles[0]].dynamicFriction : 0.25f;
			const PxReal hChar = PxMax(hm.charEdgeLen, 1.0e-4f);

			PxgAvbdClothMeta& gm = metasGpu[c];
			gm.mPositionInvMassPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mPosition_InvMass));
			gm.mVelocityInvMassPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mVelocity_InvMass));
			gm.mAccumulatedDeltaPosPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mAccumulatedDeltaPos));
			gm.mDeltaPosPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mDeltaPos));
			gm.mRestPositionPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mRestPosition));
			gm.mTriangleVertexIndicesPtr = static_cast<PxU64>(reinterpret_cast<uintptr_t>(fc.mTriangleVertexIndices));
			gm.mVertBase = hm.vertBase;
			gm.mNbVerts = hm.nbVerts;
			gm.mTriBase = hm.triBase;
			gm.mNbTris = hm.nbTris;
			gm.mHingeBase = hm.hingeBase;
			gm.mNbHinges = hm.nbHinges;
			gm.mElementIndex = fc.mElementIndex;
			gm.mGpuRemapIndex = hm.gpuRemapIndex;
			gm.mRestOffset = PxMax(fc.mRestDistance, 1.0e-4f);
			gm.mContactOffset = PxMax(fc.mOriginalContactOffset, gm.mRestOffset * 1.5f);
			gm.mSelfFilterDist = fc.mSelfCollisionFilterDistance;
			gm.mLinearDamping = dyCore.linearDamping;
			gm.mMaxLinearVelocity = dyCore.maxLinearVelocity;
			gm.mDynamicFriction = matFric;
			gm.mOgcRadius = PxMax(gm.mRestOffset, PxMin(0.12f * hChar, 3.0f * gm.mRestOffset));
			gm.mCharEdgeLen = hChar;
			const PxReal relCap = PxClamp(PxMax(1.60f * gm.mOgcRadius, 0.72f * hChar), 1.0e-3f, maxSubEpochDisp);
			gm.mSelfQueryDist = PxMax(2.4f * gm.mOgcRadius, PxMax(gm.mContactOffset * 2.0f, 2.85f * relCap));
			gm.mInterHalfRadius = PxMax(gm.mContactOffset, 1.35f * gm.mOgcRadius + 1.15f * relCap);
			gm.mArealStiff = hm.arealStiff;
			gm.mMaxSubDisp = relCap;
		}
		mCudaContext->memcpyHtoDAsync(mAvbdClothMetasBuf.getDevicePtr(), metasGpu.begin(), nbActive * sizeof(PxgAvbdClothMeta), stream);

		PxgAvbdGlobalDesc gdesc;
		PxMemZero(&gdesc, sizeof(gdesc));
		gdesc.mClothMetas = static_cast<PxU64>(mAvbdClothMetasBuf.getDevicePtr());
		gdesc.mClothIdToSlot = static_cast<PxU64>(mAvbdClothIdToSlotBuf.getDevicePtr());
		gdesc.mXStart = static_cast<PxU64>(mAvbdXStartBuf.getDevicePtr());
		gdesc.mXHat = static_cast<PxU64>(mAvbdXHatBuf.getDevicePtr());
		gdesc.mXDcd = static_cast<PxU64>(mAvbdXDcdBuf.getDevicePtr());
		gdesc.mXColorSnap = static_cast<PxU64>(mAvbdXColorSnapBuf.getDevicePtr());
		gdesc.mMinBoundBits = static_cast<PxU64>(mAvbdMinBoundBitsBuf.getDevicePtr());
		gdesc.mVertColors = static_cast<PxU64>(mAvbdVertColorsBuf.getDevicePtr());
		gdesc.mColorVertOrder = static_cast<PxU64>(mAvbdColorVertOrderBuf.getDevicePtr());
		gdesc.mTriVerts = static_cast<PxU64>(mAvbdTriVertsBuf.getDevicePtr());
		gdesc.mTriDmInv = static_cast<PxU64>(mAvbdTriDmInvBuf.getDevicePtr());
		gdesc.mTriMat = static_cast<PxU64>(mAvbdTriMatBuf.getDevicePtr());
		gdesc.mVertTriOffsets = static_cast<PxU64>(mAvbdVertTriOffsetsBuf.getDevicePtr());
		gdesc.mVertTriRefs = static_cast<PxU64>(mAvbdVertTriRefsBuf.getDevicePtr());
		gdesc.mHingeVerts = static_cast<PxU64>(mAvbdHingeVertsBuf.getDevicePtr());
		gdesc.mHingeRest = static_cast<PxU64>(mAvbdHingeRestBuf.getDevicePtr());
		gdesc.mVertHingeOffsets = static_cast<PxU64>(mAvbdVertHingeOffsetsBuf.getDevicePtr());
		gdesc.mVertHingeRefs = static_cast<PxU64>(mAvbdVertHingeRefsBuf.getDevicePtr());
		gdesc.mVertContactCounts = static_cast<PxU64>(mAvbdVertContactCountsBuf.getDevicePtr());
		gdesc.mVertContactRefs = static_cast<PxU64>(mAvbdVertContactRefsBuf.getSize() ?
			mAvbdVertContactRefsBuf.getDevicePtr() : mTempCellsHistogramBuf.getDevicePtr());
		gdesc.mOgcCounts = static_cast<PxU64>(mAvbdOgcCountsBuf.getDevicePtr());
		gdesc.mOgcVerts = static_cast<PxU64>(mAvbdOgcVertsBuf.getDevicePtr());
		gdesc.mOgcWeights = static_cast<PxU64>(mAvbdOgcWeightsBuf.getDevicePtr());
		gdesc.mOgcNormalC0 = static_cast<PxU64>(mAvbdOgcNormalC0Buf.getDevicePtr());
		gdesc.mOgcTan0Mu = static_cast<PxU64>(mAvbdOgcTan0MuBuf.getDevicePtr());
		gdesc.mOgcTan1Radius = static_cast<PxU64>(mAvbdOgcTan1RadiusBuf.getDevicePtr());
		gdesc.mOgcRigidSlipStiff = static_cast<PxU64>(mAvbdOgcRigidSlipStiffBuf.getDevicePtr());
		gdesc.mOgcDualState = static_cast<PxU64>(mAvbdOgcDualStateBuf.getDevicePtr());
		gdesc.mOgcRigidMeta = static_cast<PxU64>(mAvbdOgcRigidMetaBuf.getDevicePtr());
		gdesc.mObstacles = static_cast<PxU64>(mAvbdObstaclesBuf.getDevicePtr());
		gdesc.mObstacleDualState = static_cast<PxU64>(mAvbdObstacleDualStateBuf.getDevicePtr());
		gdesc.mNbActiveCloths = nbActive;
		gdesc.mTotalVerts = mAvbdTotalVerts;
		gdesc.mTotalTris = mAvbdTotalTris;
		gdesc.mTotalHinges = mAvbdTotalHinges;
		gdesc.mMaxOgcContacts = mAvbdOgcCapacity;
		gdesc.mNbObstacles = mAvbdNbObstacles;
		gdesc.mMaxContactsPerVert = mAvbdMaxContactsPerVert;
		gdesc.mMaxObsPerVert = mAvbdMaxObsPerVert;
		gdesc.mGravityX = gravity.x;
		gdesc.mGravityY = gravity.y;
		gdesc.mGravityZ = gravity.z;
		gdesc.mDt = dtSafe;
		gdesc.mGamma = 0.42f;
		gdesc.mSheetRadius = mAvbdBasisCount[0] ? mAvbdCookMaterial.thickness : 0.f;
		gdesc.mPenBeta = 4.0f;
		gdesc.mPenMax = 1.5e8f;
		gdesc.mHandledObsNodes = static_cast<PxU64>(mAvbdHandledObsNodesBuf.getDevicePtr());
		gdesc.mNbHandledObsNodes = mAvbdHandledObsNodesHost.size();
		gdesc.mRigidMaterialCount = PxU32(npCore->mGpuMaterialManager.mGpuMaterialBuffer.getSize() / sizeof(PxsMaterialData));
		gdesc.mAvbdFlags = mAvbdHasPrevStep ? 1u : 0u;
		gdesc.mMaxSubEpochDisp = maxSubEpochDisp;
		gdesc.mVertTetherOffsets = static_cast<PxU64>(mAvbdVertTetherOffsetsBuf.getDevicePtr());
		gdesc.mTetherData = static_cast<PxU64>(mAvbdTetherDataBuf.getDevicePtr());
		gdesc.mBasisData = mAvbdBasisCount[0] ? static_cast<PxU64>(mAvbdBasisDataBuf.getDevicePtr()) : 0;
		gdesc.mBasisScratch = mAvbdBasisCount[0] ? static_cast<PxU64>(mAvbdBasisScratchBuf.getDevicePtr()) : 0;


		mCudaContext->memcpyHtoDAsync(mAvbdGlobalDescBuf.getDevicePtr(), &gdesc, sizeof(gdesc), stream);
		return true;
	}

	void PxgFEMClothCore::uploadAvbdAnalyticObstacles(CUstream stream, PxReal dt)
	{
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgShapeManager& sm = npCore->mGpuShapesManager;
		PxsTransformCache& tcCache = npCore->mNphaseImplContext->getContext().getTransformCache();
		PxgSimulationCore* simCore = mSimController->getSimulationCore();
		PxgShapeSimManager& shapeSimMgr = simCore->mPxgShapeSimManager;
		PxgBodySimManager& bodySimMgr = mSimController->getBodySimManager();
		const PxsMaterialData* matDataBase = reinterpret_cast<const PxsMaterialData*>(npCore->mGpuMaterialManager.getCPUMaterialDataRaw());
		const PxU32 nbMats = npCore->mGpuMaterialManager.getCPUMaterialByteSize() / PxU32(sizeof(PxsMaterialData));

		struct AvbdNodeStatus
		{
			PxNodeIndex node;
			bool allAnalytic;
		};
		struct AvbdCandObs
		{
			PxU32 nodeSlot;
			PxgAvbdAnalyticObstacle ao;
		};

		// The sheet program consumes NP witnesses for planes and spheres. All
		// shapes of a single node have the same prescribed rigid motion.
		bool prescribed = mAvbdBasisCount[0] != 0;
		PxArray<AvbdNodeStatus> nodeStatuses;
		PxArray<AvbdCandObs> candidates;
		PxArray<PxgAvbdAnalyticObstacle> obs;
		mAvbdHandledObsNodesHost.forceSize_Unsafe(0);

		const PxI32 maxTcId = sm.mMaxTransformCacheID;
		const PxI32 tcCapacity = PxI32(sm.mHostTransformCacheIdToActorTableMapped.capacity());
		const PxI32 remapCap = PxI32(sm.mHostShapesRemapTableMapped.capacity());
		const PxI32 simCap = PxI32(shapeSimMgr.getTotalNbShapes());
		const PxI32 limit = PxMin(PxMin(maxTcId, tcCapacity - 1), PxMin(remapCap - 1, simCap - 1));
		const PxgShapeSimData* shapeSims = shapeSimMgr.getShapeSimData();

		for (PxI32 tc = 0; tc <= limit; ++tc)
		{
			if (!sm.mHostTransformCacheIdToActorTableMapped[tc])
				continue;

			const PxgShapeSimData& simData = shapeSims[tc];
			const PxsShapeCore* shapeCore = simData.mShapeCore;
			if (!shapeCore || simData.mElementIndex_GPU == PX_INVALID_U32)
				continue;
			if (shapeCore->mShapeCoreFlags.isSet(PxShapeCoreFlag::eDEFORMABLE_SURFACE_SHAPE) ||
				shapeCore->mShapeCoreFlags.isSet(PxShapeCoreFlag::eDEFORMABLE_VOLUME_SHAPE))
				continue;
			if (!(shapeCore->mShapeFlags & PxShapeFlag::eSIMULATION_SHAPE))
				continue;

			const PxNodeIndex nodeIdx = sm.mHostShapesRemapTableMapped[tc];
			if (!nodeIdx.isStaticBody() && nodeIdx.isArticulation())
				continue;

			bool isKinematic = false;
			PxVec3 linVel(0.0f), angVel(0.0f), comPos(0.0f);
			PxTransform wp(PxIdentity);

			if (nodeIdx.isStaticBody())
			{
				if (PxU32(tc) >= tcCache.getTotalSize())
					continue;
				wp = tcCache.getTransformCache(PxU32(tc)).transform;
				comPos = wp.p;
			}
			else
			{
				if (nodeIdx.index() >= bodySimMgr.mBodies.size())
					continue;
				const PxsRigidBody* rb = reinterpret_cast<const PxsRigidBody*>(bodySimMgr.mBodies[nodeIdx.index()]);
				if (!rb || !rb->isKinematic())
					continue;

				const PxsBodyCore& bc = rb->getCore();
				isKinematic = true;
				linVel = bc.linearVelocity;
				angVel = bc.angularVelocity;

				PxTransform bodyEnd = bc.body2World;
				bodyEnd.p += linVel * dt;
				const PxReal w2 = angVel.magnitudeSquared();
				if (w2 > 1.0e-12f)
				{
					const PxReal wLen = PxSqrt(w2);
					bodyEnd.q = (PxQuat(wLen * dt, angVel / wLen) * bodyEnd.q).getNormalized();
				}
				comPos = bodyEnd.p;
				const PxTransform actorEnd = bc.hasIdtBody2Actor()
					? bodyEnd
					: (bodyEnd * bc.getBody2Actor().getInverse());
				wp = actorEnd * shapeCore->getTransform();
			}

			PxU32 nodeSlot = 0xffffffffu;
			for (PxU32 n = 0; n < nodeStatuses.size(); ++n)
			{
				if (nodeStatuses[n].node == nodeIdx)
				{
					nodeSlot = n;
					break;
				}
			}
			if (nodeSlot == 0xffffffffu)
			{
				nodeSlot = nodeStatuses.size();
				AvbdNodeStatus ns;
				ns.node = nodeIdx;
				ns.allAnalytic = true;
				nodeStatuses.pushBack(ns);
			}

			const PxGeometry& geom = shapeCore->mGeometry.getGeometry();
			const PxGeometryType::Enum gt = geom.getType();
			PxU32 typeCode = 0xffffffffu;
			float p0 = 0.f, p1 = 0.f, p2 = 0.f;
			if (gt == PxGeometryType::ePLANE)
				typeCode = 0u;
			else if (gt == PxGeometryType::eSPHERE)
			{
				typeCode = 1u;
				p0 = static_cast<const PxSphereGeometry&>(geom).radius;
			}
			else if (gt == PxGeometryType::eCAPSULE)
			{
				typeCode = 2u;
				const PxCapsuleGeometry& cg = static_cast<const PxCapsuleGeometry&>(geom);
				p0 = cg.radius;
				p1 = cg.halfHeight;
			}
			else if (gt == PxGeometryType::eBOX)
			{
				typeCode = 3u;
				const PxBoxGeometry& bg = static_cast<const PxBoxGeometry&>(geom);
				p0 = bg.halfExtents.x;
				p1 = bg.halfExtents.y;
				p2 = bg.halfExtents.z;
			}
			else
			{
				nodeStatuses[nodeSlot].allAnalytic = false;
				continue;
			}

			prescribed = prescribed && typeCode <= 1u;
			PxReal friction = 0.5f;
			const PxU32 gpuShapeId = npCore->getShapeIndex(*shapeCore);
			if (gpuShapeId < sm.mHostShapesMapped.capacity() && matDataBase)
			{
				const PxU32 matIdx = sm.mHostShapesMapped[gpuShapeId].materialIndex;
				if (matIdx < nbMats)
					friction = matDataBase[matIdx].dynamicFriction;
			}

			PxgAvbdAnalyticObstacle ao;
			PxReal typeAsFloat = 0.0f;
			PxMemCopy(&typeAsFloat, &typeCode, sizeof(typeAsFloat));
			ao.mPosType = float4{ wp.p.x, wp.p.y, wp.p.z, typeAsFloat };
			ao.mQuat = float4{ wp.q.x, wp.q.y, wp.q.z, wp.q.w };
			ao.mGeomFriction = float4{ p0, p1, p2, friction };
			ao.mLinVelRest = float4{ linVel.x, linVel.y, linVel.z, shapeCore->mRestOffset };
			const PxU32 flagBits = isKinematic ? 1u : 0u;
			PxReal flagAsFloat = 0.0f;
			PxMemCopy(&flagAsFloat, &flagBits, sizeof(flagAsFloat));
			ao.mAngVelFlags = float4{ angVel.x, angVel.y, angVel.z, flagAsFloat };
			ao.mComPad = float4{ comPos.x, comPos.y, comPos.z, 0.0f };

			AvbdCandObs cand;
			cand.nodeSlot = nodeSlot;
			cand.ao = ao;
			candidates.pushBack(cand);
		}

		for (PxU32 n = 0; n < nodeStatuses.size(); ++n)
		{
			if (!nodeStatuses[n].allAnalytic)
				continue;
			PxU32 countForNode = 0u;
			for (PxU32 k = 0; k < candidates.size(); ++k)
			{
				if (candidates[k].nodeSlot == n)
					++countForNode;
			}
			if (countForNode == 0u || (!prescribed && obs.size() + countForNode > 32u))
				continue;
			for (PxU32 k = 0; k < candidates.size(); ++k)
			{
				if (candidates[k].nodeSlot != n)
					continue;
				PxgAvbdAnalyticObstacle ao = candidates[k].ao;
				if (prescribed)
				{
					// Store one start-to-end rotation per support, indexed by
					// mHandledObsNodes. The NP witness supplies the geometry.
					const PxVec3 omega(ao.mAngVelFlags.x, ao.mAngVelFlags.y, ao.mAngVelFlags.z);
					const PxReal speed = omega.magnitude();
					const PxQuat dq = speed > 0.f ? PxQuat(speed * dt, omega / speed) : PxQuat(PxIdentity);
					ao.mQuat = float4{dq.x, dq.y, dq.z, dq.w};
				}
				obs.pushBack(ao);
				if (prescribed)
					break;
			}
			mAvbdHandledObsNodesHost.pushBack(nodeStatuses[n].node);
		}

		// With NP supports there are no per-vertex analytic forces or duals.
		mAvbdNbObstacles = prescribed ? 0u : obs.size();
		if (obs.size() > mAvbdObstacleCapacity)
		{
			mAvbdObstacleCapacity = PxMax<PxU32>(16u, obs.size());
			mAvbdObstaclesBuf.allocate(mAvbdObstacleCapacity * sizeof(PxgAvbdAnalyticObstacle), PX_FL);
		}
		else if (mAvbdObstacleCapacity == 0u)
		{
			mAvbdObstacleCapacity = 16u;
			mAvbdObstaclesBuf.allocate(mAvbdObstacleCapacity * sizeof(PxgAvbdAnalyticObstacle), PX_FL);
		}
		if (!obs.empty())
			mCudaContext->memcpyHtoDAsync(mAvbdObstaclesBuf.getDevicePtr(), obs.begin(), obs.size() * sizeof(PxgAvbdAnalyticObstacle), stream);

		const PxU32 handledCap = PxMax<PxU32>(16u, mAvbdHandledObsNodesHost.size());
		if (mAvbdHandledObsNodesBuf.getSize() < handledCap * sizeof(PxU64))
			mAvbdHandledObsNodesBuf.allocate(handledCap * sizeof(PxU64), PX_FL);
		if (!mAvbdHandledObsNodesHost.empty())
		{
			PxArray<PxU64> rawIds(mAvbdHandledObsNodesHost.size());
			for (PxU32 i = 0; i < mAvbdHandledObsNodesHost.size(); ++i)
				rawIds[i] = mAvbdHandledObsNodesHost[i].getInd();
			mCudaContext->memcpyHtoDAsync(mAvbdHandledObsNodesBuf.getDevicePtr(), rawIds.begin(), rawIds.size() * sizeof(PxU64), stream);
		}
	}

	// The rigid NP passes run on the same cloth stream, before the VT/EE
	// query reuses this scratch. Leave the Scene contact distances untouched.
	CUdeviceptr PxgFEMClothCore::surfaceQueryDistances(CUdeviceptr distances, size_t bytes, CUstream stream)
	{
		if (!needsSweptSurfaceWitnesses() || !mSimController->getNbActiveFEMCloths() || !bytes)
			return distances;
		if (mAvbdNpContactDistBuf.getSize() < bytes)
			mAvbdNpContactDistBuf.allocate(bytes, PX_FL);
		CUdeviceptr dst = mAvbdNpContactDistBuf.getDevicePtr();
		CUdeviceptr desc = mAvbdGlobalDescBuf.getDevicePtr();
		CUdeviceptr travel = mSpeculativeCCDContactOffset.getDevicePtr();
		const PxU32 count = PxU32(bytes / sizeof(PxReal));
		const PxU32 noBp = 0;
		PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(desc), PX_CUDA_KERNEL_PARAM(dst),
			PX_CUDA_KERNEL_PARAM(noBp), PX_CUDA_KERNEL_PARAM(dst), PX_CUDA_KERNEL_PARAM(count), PX_CUDA_KERNEL_PARAM(travel) };
		CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_INFLATE_CONTACT_DIST);
		if (mCudaContext->memcpyDtoDAsync(dst, distances, bytes, stream) != CUDA_SUCCESS ||
			mCudaContext->launchKernel(fn, 1, 1, 1, 256, 1, 1, 0, stream, args, sizeof(args), 0, PX_FL) != CUDA_SUCCESS)
		{
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "Slang AVBD surface query failed");
			return 0;
		}
		return dst;
	}

	void PxgFEMClothCore::prepareAvbdCollisionDistances(CUstream stream)
	{
		PxgCudaBuffer& bpDistSrc = mGpuContext->mGpuBp->getContactDistBuffer();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgCudaBuffer& npDistSrc = npCore->mGpuContactDistance;

		const PxU64 bpBytes = bpDistSrc.getSize();
		const PxU64 npBytes = npDistSrc.getSize();
		if (bpBytes > 0)
		{
			if (mAvbdBpContactDistBuf.getSize() < bpBytes)
				mAvbdBpContactDistBuf.allocate(bpBytes, PX_FL);
			mCudaContext->memcpyDtoDAsync(mAvbdBpContactDistBuf.getDevicePtr(), bpDistSrc.getDevicePtr(), bpBytes, stream);
		}
		if (npBytes > 0)
		{
			if (mAvbdNpContactDistBuf.getSize() < npBytes)
				mAvbdNpContactDistBuf.allocate(npBytes, PX_FL);
			mCudaContext->memcpyDtoDAsync(mAvbdNpContactDistBuf.getDevicePtr(), npDistSrc.getDevicePtr(), npBytes, stream);
		}

		const PxU32 nbActive = mAvbdClothsMetaHost.size();
		const PxU32 bpElems = PxU32(bpBytes / sizeof(PxReal));
		const PxU32 npElems = PxU32(npBytes / sizeof(PxReal));
		if (nbActive > 0 && (bpElems > 0 || npElems > 0))
		{
			CUfunction inflateFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_INFLATE_CONTACT_DIST);
			CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();
			CUdeviceptr bpOutd = mAvbdBpContactDistBuf.getDevicePtr();
			CUdeviceptr npOutd = mAvbdNpContactDistBuf.getDevicePtr();
			CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(bpOutd),
				PX_CUDA_KERNEL_PARAM(bpElems),
				PX_CUDA_KERNEL_PARAM(npOutd),
				PX_CUDA_KERNEL_PARAM(npElems),
				PX_CUDA_KERNEL_PARAM(specOffd)
			};
			const PxU32 numBlocks = PxMax(1u, (nbActive + 255u) / 256u);
			CUresult result = mCudaContext->launchKernel(inflateFn, numBlocks, 1, 1, 256u, 1, 1, 0, stream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::selfCollisionAVBD(bool isVT)
	{
		const PxU32 nbActiveClothes = mSimController->getNbActiveFEMCloths();
		if (!nbActiveClothes || mAvbdBpContactDistBuf.getSize() == 0)
		{
			selfCollision(isVT);
			return;
		}

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgFEMCloth* clothesd = reinterpret_cast<PxgFEMCloth*>(core->getFEMClothBuffer().getDevicePtr());
		PxReal* contactDistd = reinterpret_cast<PxReal*>(mAvbdBpContactDistBuf.getDevicePtr());
		PxU32* activeClothesd = reinterpret_cast<PxU32*>(core->getActiveFEMClothBuffer().getDevicePtr());

		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalNumContactsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();

		PxgDevicePointer<PxgNonRigidFilterPair> pairs = core->getClothClothVertTriFilters();
		const PxU32 nbPairs = core->getNbClothClothVertTriFilters();
		const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(mMaxContacts),
			PX_CUDA_KERNEL_PARAM(activeClothesd),
			PX_CUDA_KERNEL_PARAM(contactDistd),
			PX_CUDA_KERNEL_PARAM(clothesd),
			PX_CUDA_KERNEL_PARAM(pairs),
			PX_CUDA_KERNEL_PARAM(nbPairs),
			PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
			PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(totalNumContactsd)
		};

		CUfunction fn = isVT
			? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_VT)
			: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SELFCOLLISION_MIDPHASE_EE);
		const PxU32 maxTris = core->getMaxClothTrianglesWithActiveEdges();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 numBlocks = isVT ? (maxVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
									 : (maxTris + numWarpsPerBlock - 1) / numWarpsPerBlock;
		if (numBlocks > 0)
		{
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, nbActiveClothes, 1, WARP_SIZE, numWarpsPerBlock, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::differentClothCollisionAVBD(bool isVT)
	{
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		PxgContactManagers& managers = npCore->getExistingContactManagers(GPU_BUCKET_ID::eFemCloths);
		PxgGpuContactManagers& gpuManagers = npCore->getExistingGpuContactManagers(GPU_BUCKET_ID::eFemCloths);
		const PxU32 numTests = managers.mCpuContactManagerMapping.size();
		if (!numTests)
			return;

		if (mAvbdNpContactDistBuf.getSize() == 0)
		{
			differentClothCollision(isVT);
			return;
		}

		const PxReal toleranceLength = npCore->mNphaseImplContext->getToleranceLength();
		const PxgContactManagerInput* cmInputs = reinterpret_cast<const PxgContactManagerInput*>(gpuManagers.mContactManagerInputData.getDevicePtr());
		const PxsCachedTransform* transformCached = reinterpret_cast<PxsCachedTransform*>(npCore->mGpuTransformCache.getDevicePtr());
		const PxReal* contactDistanced = reinterpret_cast<const PxReal*>(mAvbdNpContactDistBuf.getDevicePtr());
		PxgShape* gpuShapes = reinterpret_cast<PxgShape*>(npCore->mGpuShapesManager.mGpuShapesBuffer.getDevicePtr());

		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgDevicePointer<PxgFEMCloth> femClothesd = core->getFEMClothBuffer().getTypedDevicePtr();
		PxgDevicePointer<PxgNonRigidFilterPair> filterVertTriPairs = core->getClothClothVertTriFilters();
		const PxU32 nbFilterVertTriPairs = core->getNbClothClothVertTriFilters();
		PxgDevicePointer<PxgFemFemContactInfo> contactInfosd =
			isVT ? mVolumeContactOrVTContactInfoBuffer.getTypedDevicePtr() : mEEContactInfoBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU32> totalNumCountsd =
			isVT ? mVolumeContactOrVTContactCountBuffer.getTypedDevicePtr() : mEEContactCountBuffer.getTypedDevicePtr();
		PxgDevicePointer<PxU8> updateClothContactPairsd = mUpdateClothContactPairs.getTypedDevicePtr();

		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(mMaxContacts),
			PX_CUDA_KERNEL_PARAM(toleranceLength),
			PX_CUDA_KERNEL_PARAM(cmInputs),
			PX_CUDA_KERNEL_PARAM(transformCached),
			PX_CUDA_KERNEL_PARAM(contactDistanced),
			PX_CUDA_KERNEL_PARAM(gpuShapes),
			PX_CUDA_KERNEL_PARAM(femClothesd),
			PX_CUDA_KERNEL_PARAM(filterVertTriPairs),
			PX_CUDA_KERNEL_PARAM(nbFilterVertTriPairs),
			PX_CUDA_KERNEL_PARAM(updateClothContactPairsd),
			PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(totalNumCountsd)
		};

		CUfunction fn = isVT
			? mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_VT)
			: mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_DIFFERENTCLOTHCOLLISION_MIDPHASE_EE);
		const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
		const PxU32 maxTris = core->getMaxClothTrianglesWithActiveEdges();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 numBlocks = isVT ? (2 * maxVerts + numWarpsPerBlock - 1) / numWarpsPerBlock
									 : (maxTris + numWarpsPerBlock - 1) / numWarpsPerBlock;
		if (numBlocks > 0)
		{
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, numTests, 1, WARP_SIZE, numWarpsPerBlock, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}
	}

	void PxgFEMClothCore::solveAVBD(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd,
									PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd,
									PxReal dt, CUstream solverStream, const PxVec3& gravity)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if (nbActiveFEMCloths == 0)
			return;

		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		synchronizeStreams(mCudaContext, mStream, solverStream);

		const PxU32 prevNbObstacles = mAvbdNbObstacles;
		uploadAvbdAnalyticObstacles(mStream, dtSafe);
		if (!ensureAvbdClothCache(gravity, dtSafe, true) || mAvbdTotalVerts == 0u)
		{
			synchronizeStreams(mCudaContext, solverStream, mStream);
			return;
		}

		// Reset obstacle AL dual states only on first step or obstacle-count change so persistent contact pressure warm-starts across steps
		if (!mAvbdHasPrevStep || mAvbdNbObstacles != prevNbObstacles)
		{
			mCudaContext->memsetD32Async(mAvbdObstacleDualStateBuf.getDevicePtr(), 0,
				(mAvbdTotalVerts * mAvbdMaxObsPerVert * sizeof(float4)) / sizeof(PxU32), mStream);
		}

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();
		CUdeviceptr vtInfosd = mVolumeContactOrVTContactInfoBuffer.getDevicePtr();
		CUdeviceptr eeInfosd = mEEContactInfoBuffer.getDevicePtr();
		CUdeviceptr vtCountsd = mVolumeContactOrVTContactCountBuffer.getDevicePtr();
		CUdeviceptr eeCountsd = mEEContactCountBuffer.getDevicePtr();

		// Set per-cloth self-collision & inter-cloth query distances from adaptive mesh/step geometry
		if (!mAvbdBasisCount[0])
			prepareAvbdCollisionDistances(mStream);

		const PxU32 compileBlocks = PxClamp<PxU32>((mMaxContacts / 4u + 255u) / 256u, 32u, 1024u);
		const PxU32 rigidCompileBlocks = PxClamp<PxU32>((mMaxContacts / 8u + 255u) / 256u, 16u, 512u);
		const PxU32 dualBlocks = PxClamp<PxU32>((PxMax<PxU32>(mAvbdTotalVerts, mAvbdOgcCapacity / 2u) + 255u) / 256u, 16u, 1024u);

		auto launchInitBounds = [&](PxU32 subEpoch)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_INIT_BOUNDS);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(subEpoch) };
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		auto launchCompileClothContacts = [&](CUdeviceptr infos, CUdeviceptr cntPtr, PxU32 isEE, PxU32 refreshOnly)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_COMPILE_CLOTH_CONTACTS);
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(infos),
				PX_CUDA_KERNEL_PARAM(cntPtr),
				PX_CUDA_KERNEL_PARAM(isEE),
				PX_CUDA_KERNEL_PARAM(refreshOnly)
			};
			CUresult result = mCudaContext->launchKernel(fn, compileBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		auto launchWarmPredict = [&](PxU32 refreshOnly)
		{
			CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_WARM_PREDICT);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(refreshOnly) };
			CUresult result = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		};

		// Sub-epoch 0: DCD at x^t
		{
			mCudaContext->memsetD32Async(vtCountsd, 0, 1u, mStream);
			mCudaContext->memsetD32Async(eeCountsd, 0, 1u, mStream);
			if (!mAvbdBasisCount[0])
			{
				updateClothContactPairValidity(true, false, dtSafe);
				refitBound(nbActiveFEMCloths, mStream);
				selfCollisionAVBD(true);
				differentClothCollisionAVBD(true);
				selfCollisionAVBD(false);
				differentClothCollisionAVBD(false);
				prepClothContactConstraint(true);
				prepClothContactConstraint(false);
				clampContactCounts();
			}
			launchInitBounds(0u);
			const bool supports = !mAvbdNbObstacles && !mAvbdHandledObsNodesHost.empty();
			if (supports || (mSimController->getBodySimManager().mTotalNumBodies > 0u && mRigidDeltaVelBuf.getSize() > 0u))
			{
				if (mRigidDeltaVelBuf.getSize())
					mCudaContext->memsetD32Async(mRigidDeltaVelBuf.getDevicePtr(), 0,
						PxMin<PxU64>(mRigidDeltaVelBuf.getSize() / sizeof(PxU32), PxU64(mMaxContacts) * 4u), mStream);
				CUfunction compRigidFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_COMPILE_RIGID_CONTACTS);
				CUdeviceptr rigidPts = supports ? mRigidContactPointBuf.getDevicePtr() : mRigidSortedContactPointBuf.getDevicePtr();
				CUdeviceptr rigidNPs = supports ? mRigidContactNormalPenBuf.getDevicePtr() : mRigidSortedContactNormalPenBuf.getDevicePtr();
				CUdeviceptr rigidBarys = supports ? mRigidContactBarycentricBuf.getDevicePtr() : mRigidSortedContactBarycentricBuf.getDevicePtr();
				CUdeviceptr rigidInfos = supports ? mRigidContactInfoBuf.getDevicePtr() : mRigidSortedContactInfoBuf.getDevicePtr();
				CUdeviceptr rigidCnt = mRigidTotalContactCountBuf.getDevicePtr();
				PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
				CUdeviceptr rigidMats = npCore->mGpuMaterialManager.mGpuMaterialBuffer.getDevicePtr();
				PxCudaKernelParam rParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(rigidPts),
					PX_CUDA_KERNEL_PARAM(rigidNPs),
					PX_CUDA_KERNEL_PARAM(rigidBarys),
					PX_CUDA_KERNEL_PARAM(rigidInfos),
					PX_CUDA_KERNEL_PARAM(rigidCnt),
					PX_CUDA_KERNEL_PARAM(prePrepDescd),
					PX_CUDA_KERNEL_PARAM(solverCoreDescd),
					PX_CUDA_KERNEL_PARAM(artiCoreDescd),
					PX_CUDA_KERNEL_PARAM(sharedDescd),
					PX_CUDA_KERNEL_PARAM(rigidMats)
				};
				CUresult result = mCudaContext->launchKernel(compRigidFn, rigidCompileBlocks, 1, 1, 256u, 1, 1, 0, mStream, rParams, sizeof(rParams), 0, PX_FL);
				PX_ASSERT(result == CUDA_SUCCESS);
				PX_UNUSED(result);
			}

			if (mAvbdBasisCount[0])
			{
				auto* kernels = mGpuKernelWranglerManager->getKernelWrangler();
				CUdeviceptr scratch = mAvbdSweepBuf.getSize() ? mAvbdSweepBuf.getDevicePtr() : mTempCellsHistogramBuf.getDevicePtr();
				if (!mAvbdVertContactRefsBuf.getSize())
					scratch = mTempCellsHistogramBuf.getDevicePtr() + PxU64(mAvbdTotalVerts)*mAvbdMaxContactsPerVert*sizeof(PxU32);
				PxU32 leaves = mAvbdLeaves;
				const PxU32 pairCapacity = 6u*mAvbdOgcCapacity;
				auto sweep = [&](CUfunction fn, PxU32 items, PxU32 arg)
				{
					PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(scratch),
						PX_CUDA_KERNEL_PARAM(leaves), PX_CUDA_KERNEL_PARAM(arg) };
					CUresult result = mCudaContext->launchKernel(fn, (items+255u)/256u, 1, 1, 256u, 1, 1, 0,
						mStream, args, sizeof(args), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				};
				launchWarmPredict(0u); // freeze support prefix and inertial endpoints
				CUfunction bounds = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_BOUNDS);
				sweep(bounds, mAvbdTotalTris, 0u);
				for (PxU32 base=leaves; base; base/=2u)
					sweep(bounds, base, base);
				sweep(kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_PAIRS), mAvbdTotalTris, pairCapacity);
				sweep(kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_COMPILE), compileBlocks*256u, pairCapacity);
				CUfunction pack = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_PACK);
				PxCudaKernelParam packArgs[] = { PX_CUDA_KERNEL_PARAM(avbdDescd) };
				CUresult packed = mCudaContext->launchKernel(pack, (mAvbdTotalVerts+255u)/256u, 1, 1, 256u, 1, 1, 0,
					mStream, packArgs, sizeof(packArgs), 0, PX_FL);
				PX_ASSERT(packed == CUDA_SUCCESS);
				PX_UNUSED(packed);
				CUfunction recenter = kernels->getCuFunction(PxgKernelIds::AVBD_CLOTH_SHEET_RECENTER);
				for (PxU32 phase=1u; phase<=2u; ++phase)
				{
					launchWarmPredict(phase);
					PxCudaKernelParam args[] = { PX_CUDA_KERNEL_PARAM(avbdDescd) };
					CUresult result = mCudaContext->launchKernel(recenter, dualBlocks, 1, 1, 256u, 1, 1, 0,
						mStream, args, sizeof(args), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				}
			}
			else
			{
				launchInitBounds(1u);
				launchCompileClothContacts(vtInfosd, vtCountsd, 0u, 0u);
				launchCompileClothContacts(eeInfosd, eeCountsd, 1u, 0u);
				launchWarmPredict(0u);
			}
		}

		// Fixed 4-iteration colored GS primal + shared OGC dual update from step-start DCD(x^t)
		static const PxU32 kAvbdIterations = 4u;
		CUfunction snapFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_COLOR_SNAPSHOT);
		CUfunction primalFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
			PxgKernelIds::AVBD_CLOTH_COLOR_PRIMAL);
		CUfunction dualFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_OGC_DUAL_UPDATE);
		CUdeviceptr rigidDeltaVd = mRigidDeltaVelBuf.getDevicePtr();

		{
			const PxU32 initSnapBeg = 0u;
			const PxU32 initSnapCount = mAvbdTotalVerts;
			const PxU32 initSnapOrder = 0u;
			const PxU32 initSnapBlocks = PxMax(1u, (initSnapCount + 255u) / 256u);
			PxCudaKernelParam initSnapParams[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(initSnapBeg),
				PX_CUDA_KERNEL_PARAM(initSnapCount),
				PX_CUDA_KERNEL_PARAM(initSnapOrder)
			};
			CUresult initSRes = mCudaContext->launchKernel(snapFn, initSnapBlocks, 1, 1, 256u, 1, 1, 0, mStream, initSnapParams, sizeof(initSnapParams), 0, PX_FL);
			PX_ASSERT(initSRes == CUDA_SUCCESS);
			PX_UNUSED(initSRes);
		}

		PxU32 lastActiveColor = 0u;
		for (PxU32 c = 0u; c < mAvbdMaxColors; ++c)
		{
			if (mAvbdColorOffsets[c + 1u] > mAvbdColorOffsets[c])
				lastActiveColor = c;
		}

		for (PxU32 iter = 0u; iter < kAvbdIterations; ++iter)
		{
			for (PxU32 c = 0u; c < mAvbdMaxColors; ++c)
			{
				const PxU32 cBeg = mAvbdColorOffsets[c];
				const PxU32 cEnd = mAvbdColorOffsets[c + 1u];
				const PxU32 cCount = cEnd - cBeg;
				if (!cCount)
					continue;

				const PxU32 colorBlocks = PxMax(1u, (cCount + 255u) / 256u);
				PxCudaKernelParam pParams[] = {
					PX_CUDA_KERNEL_PARAM(avbdDescd),
					PX_CUDA_KERNEL_PARAM(cBeg),
					PX_CUDA_KERNEL_PARAM(cCount),
					PX_CUDA_KERNEL_PARAM(iter)
				};
				CUresult pRes = mCudaContext->launchKernel(primalFn, colorBlocks, 1, 1, 256u, 1, 1, 0, mStream, pParams, sizeof(pParams), 0, PX_FL);
				PX_ASSERT(pRes == CUDA_SUCCESS);
				PX_UNUSED(pRes);

				if (mAvbdBasisCount[0] || !(iter + 1u == kAvbdIterations && c == lastActiveColor))
				{
					const PxU32 snapOrder = 1u;
					PxCudaKernelParam snapParams[] = {
						PX_CUDA_KERNEL_PARAM(avbdDescd),
						PX_CUDA_KERNEL_PARAM(cBeg),
						PX_CUDA_KERNEL_PARAM(cCount),
						PX_CUDA_KERNEL_PARAM(snapOrder)
					};
					CUresult sRes = mCudaContext->launchKernel(snapFn, colorBlocks, 1, 1, 256u, 1, 1, 0, mStream, snapParams, sizeof(snapParams), 0, PX_FL);
					PX_ASSERT(sRes == CUDA_SUCCESS);
					PX_UNUSED(sRes);
				}
			}

			if (mAvbdBasisCount[0])
			{
				// Same four primal iterations as SurfaceBasis.cuh. Each dispatch
				// boundary replaces a grid barrier. The dual sees the final iterate.
				const PxU32 level = iter % 3u;
				auto launchBasis = [&](CUfunction fn, PxU32 blocks, PxU32 threads)
				{
					PxCudaKernelParam args[] = {PX_CUDA_KERNEL_PARAM(avbdDescd), PX_CUDA_KERNEL_PARAM(level)};
					CUresult result = mCudaContext->launchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, mStream, args, sizeof(args), 0, PX_FL);
					PX_ASSERT(result == CUDA_SUCCESS);
					PX_UNUSED(result);
				};
				auto* wrangler = mGpuKernelWranglerManager->getKernelWrangler();
				const PxU32 blocks = (mAvbdTotalVerts + 255u) / 256u;
				launchBasis(wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_RESIDUAL), blocks, 256u);
				launchBasis(wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_RESTRICT), mAvbdBasisCount[level], 32u);
				launchBasis(wrangler->getCuFunction(PxgKernelIds::AVBD_CLOTH_PROLONG), blocks, 256u);
			}

			const PxU32 dualBlocksLaunch = dualBlocks;
			PxCudaKernelParam dParams[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(prePrepDescd),
				PX_CUDA_KERNEL_PARAM(solverCoreDescd),
				PX_CUDA_KERNEL_PARAM(sharedDescd),
				PX_CUDA_KERNEL_PARAM(artiCoreDescd),
				PX_CUDA_KERNEL_PARAM(rigidDeltaVd),
				PX_CUDA_KERNEL_PARAM(iter)
			};
			CUresult dRes = mCudaContext->launchKernel(dualFn, dualBlocksLaunch, 1, 1, 256u, 1, 1, 0, mStream, dParams, sizeof(dParams), 0, PX_FL);
			PX_ASSERT(dRes == CUDA_SUCCESS);
			PX_UNUSED(dRes);
		}

		// Publish errors from both compilation and nodal factorization.
		PxgCudaHelpers::copyDToHAsync(*mCudaContext, &mContactCountsPrevTimestep[ContactCounts::eCOUNT],
			reinterpret_cast<PxU32*>(mAvbdOgcCountsBuf.getDevicePtr()), 4u, mStream);

		// Accumulate any dynamic rigid velocity deltas on final iteration
		if (mSimController->getBodySimManager().mTotalNumBodies > 0u && mRigidDeltaVelBuf.getSize() > 0u)
		{
			mCudaContext->eventRecord(mSolveRigidEvent, mStream);
			mCudaContext->streamWaitEvent(solverStream, mSolveRigidEvent);
			accumulateRigidDeltas(prePrepDescd, solverCoreDescd, sharedDescd, artiCoreDescd,
				mRigidSortedRigidIdBuf.getDevicePtr(), mRigidTotalContactCountBuf.getDevicePtr(), mStream, false);
		}

		synchronizeStreams(mCudaContext, solverStream, mStream);
		mAvbdHasPrevStep = true;
	}

	void PxgFEMClothCore::releaseOgcClothCache()
	{
		mOgcVertBaseBuf.deallocate();
		mOgcClothInfoBuf.deallocate();
		mOgcLeafListBuf.deallocate();
		mOgcVertBoundBitsBuf.deallocate();
		mOgcPairVertsBuf.deallocate();
		mOgcPairWeightsBuf.deallocate();
		mOgcActiveVertsBuf.deallocate();
		mOgcActiveRhsActWBuf.deallocate();
		mOgcActiveInvMassBuf.deallocate();
		mOgcPairNormalRadiusBuf.deallocate();
		mOgcPairCountBuf.deallocate();
		mOgcRefitPosBuf.deallocate();
		mOgcCheckedPosBuf.deallocate();
		mOgcShellMotionBuf.deallocate();
		mOgcMembraneStencilBuf.deallocate();
		mOgcMembranePredictBuf.deallocate();
		mOgcStencilVerts = 0;
		mOgcStencilMesh = NULL;
		mOgcHingeBoundsBuf.deallocate();
		mOgcDirtyMetaBuf.deallocate();
		mOgcDirtyVertsBuf.deallocate();
		mOgcEscapedLeavesBuf.deallocate();
		mOgcWarmIndicesBuf.deallocate();
		mOgcHostSurfaces.clear();
		mOgcHostVertCounts.clear();
		mOgcHostTriCounts.clear();
		mOgcHostActiveIds.clear();
		mOgcCacheValid = false;
		mOgcHasValidEpoch = false;
		mOgcTotalVerts = 0u;
		mOgcMaxTris = 0u;
		mOgcCachedTotalCloths = 0u;
		mOgcPairCapacity = 0u;
		mOgcActiveSlot = 0u;
		mOgcDirtyStamp = 0u;
		mOgcNbLeaves = 0u;
		mOgcMaxDirtyVerts = 0u;
		mOgcMaxDirtyTris = 0u;
	}

	// Form straight chains of actual mesh edges. A chord can only be in
	// tension if its fine path is stretched. Never bridge a cut or a seam.
	static void cookMembraneStencil(const Gu::TriangleMesh& mesh, PxArray<uint2>& table)
	{
		const PxU32 n = mesh.getNbVerticesFast();
		const PxVec3* p = mesh.getVerticesFast();
		const bool small = mesh.getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
		const void* indices = mesh.getTrianglesFast();
		auto vertex = [&](PxU32 i) { return small ? PxU32(static_cast<const PxU16*>(indices)[i]) : static_cast<const PxU32*>(indices)[i]; };
		PxArray<PxU32> offsets(n+1, 0u);
		const PxU32 count = mesh.getNbTrianglesFast()*3u;
		for (PxU32 i = 0; i < count; ++i) offsets[vertex(i)+1] += 2;
		for (PxU32 i = 1; i <= n; ++i) offsets[i] += offsets[i-1];
		auto cursor = offsets;
		PxArray<PxU32> adj(offsets.back(), 0u);
		for (PxU32 i = 0; i < count; ++i)
		{
			const PxU32 a = vertex(i), b = vertex(i%3==2 ? i-2 : i+1);
			adj[cursor[a]++] = b;
			adj[cursor[b]++] = a;
		}
		for (PxU32 v = 0; v < n; ++v)
		{
			PxU32* first = adj.begin()+offsets[v];
			PxU32* last = adj.begin()+offsets[v+1];
			std::sort(first, last);
			cursor[v] = PxU32(std::unique(first,last)-adj.begin());
		}
		table.resize(3u*n);
		PxArray<uint2> rows[3];
		for (PxU32 v = 0; v < n; ++v)
		{
			for (auto& row : rows) row.clear();
			for (PxU32 j = offsets[v]; j < cursor[v]; ++j)
			{
				PxU32 u = adj[j];
				const PxVec3 edge = p[u]-p[v];
				const PxReal lengthSq = edge.magnitudeSquared();
				if (lengthSq == 0) continue;
				for (PxU32 hop = 2; hop <= 8; ++hop)
				{
					PxU32 next = PX_MAX_U32;
					for (PxU32 k = offsets[u]; k < cursor[u]; ++k)
					{
						const PxU32 w = adj[k];
						if ((p[w]-p[u]-edge).magnitudeSquared() <= 1.e-8f*lengthSq)
						{
							if (next != PX_MAX_U32) { next = PX_MAX_U32; break; }
							next = w;
						}
					}
					if (next == PX_MAX_U32) break;
					u = next;
					if (hop == 2 || hop == 4 || hop == 8)
						rows[hop == 2 ? 0 : hop == 4 ? 1 : 2].pushBack(uint2{u,0u});
				}
			}
			for (PxU32 l = 0; l < 3; ++l)
			{
				table[l*n+v] = uint2{table.size(), rows[l].size()};
				for (const auto& item : rows[l]) table.pushBack(item);
			}
		}
		for (PxU32 l = 0; l < 3; ++l)
			for (PxU32 v = 0; v < n; ++v)
			{
				const uint2 row = table[l*n+v];
				for (PxU32 j = row.x; j < row.x+row.y; ++j)
				{
					const uint2 other = table[l*n+table[j].x];
					for (PxU32 k = other.x; k < other.x+other.y; ++k)
						if (table[k].x == v)
						{
							// A sliding strip of span s shares each fine edge with s
							// translated strips. Partition their contribution before
							// taking the symmetric endpoint average.
							const PxReal span = PxReal(2u << l);
							table[j].y = packAvbdBitFloat(1.f/(span*PxMax(row.y, other.y)));
							break;
						}
				}
			}
	}

	bool PxgFEMClothCore::ensureOgcClothCache(CUstream stream)
	{
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		const PxU32 totalCloths = PxMax<PxU32>(1u, core->getNumTotalFEMCloths());
		if (!nbActive)
			return false;

		const PxU32* activeCloths = mSimController->getActiveFEMCloths();
		PxgFEMCloth* femCloths = mSimController->getFEMCloths();

		bool needsRebuild = !mOgcCacheValid || (mOgcCachedTotalCloths != totalCloths) || (mOgcHostActiveIds.size() != nbActive);
		if (!needsRebuild)
		{
			for (PxU32 c = 0u; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || mOgcHostActiveIds[c] != remapId || remapId >= mOgcHostSurfaces.size() ||
					mOgcHostSurfaces[remapId] != surf || mOgcHostVertCounts[remapId] != mesh->getNbVerticesFast() ||
					mOgcHostTriCounts[remapId] != mesh->getNbTrianglesFast() ||
					(mOgcStencilMesh && (mesh != mOgcStencilMesh || surf->getCore().materialHandles.size() != 1)))
				{
					needsRebuild = true;
					break;
				}
			}
		}

		if (needsRebuild)
		{
			mOgcStencilVerts = 0;
			mOgcStencilMesh = NULL;
			PxArray<uint2> membraneStencil;
			mOgcHostSurfaces.resize(totalCloths);
			mOgcHostVertCounts.resize(totalCloths);
			mOgcHostTriCounts.resize(totalCloths);
			mOgcHostActiveIds.resize(nbActive);

			PxArray<PxU32> vertBaseHost(totalCloths, 0u);
			PxArray<float4> clothInfoHost(totalCloths);
			PxArray<uint2> ogcLeavesHost;
			PxArray<PxU32> hingeOffsets(totalCloths, 0u);
			size_t shellWords = totalCloths;
			for (PxU32 i = 0u; i < totalCloths; ++i)
			{
				mOgcHostSurfaces[i] = NULL;
				mOgcHostVertCounts[i] = 0u;
				mOgcHostTriCounts[i] = 0u;
				clothInfoHost[i] = float4{ 0.01f, 0.05f, 0.04f, 0.016f };
			}

			mOgcTotalVerts = 0u;
			mOgcMaxTris = 0u;
			PxU32 totalTris = 0u;
			for (PxU32 c = 0u; c < nbActive; ++c)
			{
				const PxU32 remapId = activeCloths[c];
				mOgcHostActiveIds[c] = remapId;
				Dy::DeformableSurface* surf = (remapId < bodySim.mDeformableSurfaces.size()) ? bodySim.mDeformableSurfaces[remapId] : NULL;
				Gu::TriangleMesh* mesh = surf ? static_cast<Gu::TriangleMesh*>(surf->getTriangleMesh()) : NULL;
				if (!surf || !mesh || remapId >= totalCloths)
					return false;

				const PxU32 nbVerts = mesh->getNbVerticesFast();
				const PxU32 nbTris = mesh->getNbTrianglesFast();
				const PxVec3* restVerts = mesh->getVerticesFast();
				const bool has16Bit = mesh->getTriangleMeshFlags().isSet(PxTriangleMeshFlag::e16_BIT_INDICES);
				const PxU16* tris16 = has16Bit ? static_cast<const PxU16*>(mesh->getTrianglesFast()) : NULL;
				const PxU32* tris32 = !has16Bit ? static_cast<const PxU32*>(mesh->getTrianglesFast()) : NULL;

				PxReal totalRestArea = 0.0f;
				for (PxU32 t = 0u; t < nbTris; ++t)
				{
					const PxU32 i0 = has16Bit ? PxU32(tris16[3 * t + 0]) : tris32[3 * t + 0];
					const PxU32 i1 = has16Bit ? PxU32(tris16[3 * t + 1]) : tris32[3 * t + 1];
					const PxU32 i2 = has16Bit ? PxU32(tris16[3 * t + 2]) : tris32[3 * t + 2];
					const PxVec3 e = restVerts[i1] - restVerts[i0];
					const PxVec3 f = restVerts[i2] - restVerts[i0];
					totalRestArea += 0.5f * e.cross(f).magnitude();
				}

				const PxReal hChar = (nbTris > 0u && totalRestArea > 1.0e-12f) ? PxSqrt(2.0f * totalRestArea / PxReal(nbTris)) : 0.05f;
				const PxReal restOff = PxMax(1.0e-4f, femCloths[remapId].mRestDistance);
				const PxReal rOgc = PxMax(restOff, PxMin(0.12f * hChar, 3.0f * restOff));

				if (mIsTGS && nbActive == 1 && nbTris && femCloths[remapId].mRestPosition && surf->getCore().materialHandles.size() == 1)
				{
					mOgcStencilMesh = mesh;
					cookMembraneStencil(*mesh, membraneStencil);
					if (membraneStencil.size() > 3u*nbVerts)
						mOgcStencilVerts = nbVerts;
				}
				mOgcHostSurfaces[remapId] = surf;
				mOgcHostVertCounts[remapId] = nbVerts;
				mOgcHostTriCounts[remapId] = nbTris;
				vertBaseHost[remapId] = mOgcTotalVerts;
				hingeOffsets[remapId] = PxU32(shellWords);
				const size_t hinges = femCloths[remapId].mNbTrianglePairs;
				shellWords += hinges + (hinges + 31u) / 32u;
				if (shellWords > PX_MAX_U32 / sizeof(PxU32))
					return false;
				clothInfoHost[remapId] = float4{ rOgc, hChar, PxMax(2.6f * rOgc, 2.0f * femCloths[remapId].mOriginalContactOffset), 0.40f * PxMax(2.6f * rOgc, 2.0f * femCloths[remapId].mOriginalContactOffset) };
				mOgcTotalVerts += nbVerts;
				totalTris += nbTris;
				mOgcMaxTris = PxMax(mOgcMaxTris, nbTris);

				Gu::BV32Tree* bv32Tree = mesh->mGRB_BV32Tree;
				if (bv32Tree && bv32Tree->mPackedNodes)
				{
					for (PxU32 n = 0u; n < bv32Tree->mNbPackedNodes; ++n)
					{
						const Gu::BV32DataPacked& pn = bv32Tree->mPackedNodes[n];
						for (PxU32 s = 0u; s < pn.mNbNodes; ++s)
						{
							if (pn.isLeaf(s))
								ogcLeavesHost.pushBack(uint2{ remapId, (n << 5u) | s });
						}
					}
				}
			}

			const PxU32 vCap = PxMax<PxU32>(1u, mOgcTotalVerts);
			const PxU32 pairCapFloor = PxMax<PxU32>(65536u, mMaxContacts);
			mOgcPairCapacity = PxClamp<PxU32>(vCap * 16u, 65536u, pairCapFloor);
			mOgcNbLeaves = ogcLeavesHost.size();
			mOgcMaxDirtyVerts = 0u;
			mOgcMaxDirtyTris = 0u;

			if (mOgcStencilVerts)
			{
				mOgcMembraneStencilBuf.allocate(membraneStencil.size()*sizeof(uint2), PX_FL);
				mOgcMembranePredictBuf.allocate(mOgcStencilVerts*sizeof(float4), PX_FL);
				mCudaContext->memcpyHtoDAsync(mOgcMembraneStencilBuf.getDevicePtr(), membraneStencil.begin(),
					membraneStencil.size()*sizeof(uint2), stream);
			}
			mOgcVertBaseBuf.allocate(totalCloths * sizeof(PxU32), PX_FL);
			mOgcClothInfoBuf.allocate(totalCloths * sizeof(float4), PX_FL);
			// Ordinary and midpoint refresh modes, then the escaped leaf count and (leaf, mask) entries.
			mOgcEscapedLeavesBuf.allocate((2u * size_t(mOgcNbLeaves) + 3u) * sizeof(PxU32), PX_FL);
			mOgcLeafListBuf.allocate(PxMax<PxU32>(1u, mOgcNbLeaves) * sizeof(uint2), PX_FL);
			mOgcVertBoundBitsBuf.allocate(size_t(vCap) * sizeof(float4), PX_FL);
			mOgcRefitPosBuf.allocate(vCap * sizeof(float4), PX_FL);
			mOgcShellMotionBuf.allocate(size_t(vCap) * shellMotionStride() * sizeof(PxU32), PX_FL);
			mOgcHingeBoundsBuf.allocate(shellWords * sizeof(PxU32), PX_FL);
			mCudaContext->memcpyHtoDAsync(mOgcHingeBoundsBuf.getDevicePtr(), hingeOffsets.begin(), totalCloths * sizeof(PxU32), stream);
			mOgcPairVertsBuf.allocate(mOgcPairCapacity * sizeof(uint4), PX_FL);
			mOgcPairWeightsBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcActiveVertsBuf.allocate(mOgcPairCapacity * sizeof(uint4), PX_FL);
			mOgcActiveRhsActWBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcActiveInvMassBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcPairNormalRadiusBuf.allocate(mOgcPairCapacity * sizeof(float4), PX_FL);
			mOgcPairCountBuf.allocate(8u * sizeof(PxU32), PX_FL);
			mOgcWarmIndicesBuf.allocate(2u * mOgcPairCapacity * sizeof(PxU32), PX_FL);

			mCudaContext->memsetD32Async(mOgcVertBoundBitsBuf.getDevicePtr(), 0u, size_t(vCap) * 4u, stream);
			mCudaContext->memsetD32Async(mOgcPairCountBuf.getDevicePtr(), 0u, 8u, stream);

			if (mOgcNbLeaves > 0u)
				mCudaContext->memcpyHtoDAsync(mOgcLeafListBuf.getDevicePtr(), ogcLeavesHost.begin(), mOgcNbLeaves * sizeof(uint2), stream);
			mCudaContext->memcpyHtoDAsync(mOgcVertBaseBuf.getDevicePtr(), vertBaseHost.begin(), totalCloths * sizeof(PxU32), stream);
			mCudaContext->memcpyHtoDAsync(mOgcClothInfoBuf.getDevicePtr(), clothInfoHost.begin(), totalCloths * sizeof(float4), stream);
			mOgcCachedTotalCloths = totalCloths;
			mOgcCacheValid = true;
			mOgcHasValidEpoch = false;
			mOgcActiveSlot = 0u;
			mOgcDirtyStamp = 0u;
		}
		return mOgcTotalVerts > 0u;
	}

	void PxgFEMClothCore::prepareOgcClothRigidDistances(CUstream stream)
	{
		if (mIsAVBD || mCudaContext->isCudaBackend())
			return;
		const PxU32 nbActive = mSimController->getNbActiveFEMCloths();
		if (!nbActive || mSpeculativeCCDContactOffset.getSize() == 0)
			return;
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		const PxU32 npElems = npCore ? PxU32(npCore->mGpuContactDistance.getSize() / sizeof(PxReal)) : 0u;
		if (!npElems)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcInfod = 0;
		CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
		CUdeviceptr bpOutd = 0;
		const PxU32 bpElems = 0u;
		CUdeviceptr npOutd = npCore->mGpuContactDistance.getDevicePtr();
		const PxU32 mode = 0u;
		CUdeviceptr updatePairsd = 0;

		CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_PREPARE_DISTANCES);
		PxCudaKernelParam params[] = {
			PX_CUDA_KERNEL_PARAM(femClothsd),
			PX_CUDA_KERNEL_PARAM(activeClothsd),
			PX_CUDA_KERNEL_PARAM(nbActive),
			PX_CUDA_KERNEL_PARAM(ogcInfod),
			PX_CUDA_KERNEL_PARAM(specOffd),
			PX_CUDA_KERNEL_PARAM(bpOutd),
			PX_CUDA_KERNEL_PARAM(bpElems),
			PX_CUDA_KERNEL_PARAM(npOutd),
			PX_CUDA_KERNEL_PARAM(npElems),
			PX_CUDA_KERNEL_PARAM(mode),
			PX_CUDA_KERNEL_PARAM(updatePairsd)
		};
		const PxU32 numBlocks = PxMax(1u, (nbActive + 63u) / 64u);
		CUresult res = mCudaContext->launchKernel(fn, numBlocks, 1, 1, 64u, 1, 1, 0, stream, params, sizeof(params), 0, PX_FL);
		PX_ASSERT(res == CUDA_SUCCESS);
		PX_UNUSED(res);
	}

	void PxgFEMClothCore::prepareOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal subDt, PxU32 iter, PxU32 maxIter, bool forceRefresh)
	{
		if (!nbActiveFEMCloths || !ensureOgcClothCache(mStream))
			return;

		forceRefresh = forceRefresh || !mOgcHasValidEpoch;
		PxgSimulationCore* core = mSimController->getSimulationCore();
		PxgGpuNarrowphaseCore* npCore = mGpuContext->getNarrowphaseCore();
		const PxU32 numDiffClothTests = npCore ? npCore->getExistingContactManagers(GPU_BUCKET_ID::eFemCloths).mCpuContactManagerMapping.size() : 0u;
		const PxU32 nbEpochs = mIsTGS ? PxMin<PxU32>(2u, PxMax<PxU32>(1u, maxIter)) : 1u;
		const PxU32 refreshStride = mIsTGS ? PxMax<PxU32>(1u, maxIter / nbEpochs) : PxMax<PxU32>(1u, maxIter);
		if (numDiffClothTests > 0u && !forceRefresh && ((iter % refreshStride) != 0u))
			return;

		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcInfod = mOgcClothInfoBuf.getDevicePtr();
		CUdeviceptr ogcLeafListd = mOgcLeafListBuf.getDevicePtr();
		CUdeviceptr epochBounds = mOgcRefitPosBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		CUdeviceptr ogcPairCountd = mOgcPairCountBuf.getDevicePtr();
		CUdeviceptr ogcPairVertsd = mOgcPairVertsBuf.getDevicePtr();
		CUdeviceptr ogcPairNRd = mOgcPairNormalRadiusBuf.getDevicePtr();
		CUdeviceptr specOffd = mSpeculativeCCDContactOffset.getDevicePtr();
		CUdeviceptr updatePairsd = mUpdateClothContactPairs.getDevicePtr();
		CUdeviceptr vtInfosd = mVolumeContactOrVTContactInfoBuffer.getDevicePtr();
		CUdeviceptr vtCountd = mVolumeContactOrVTContactCountBuffer.getDevicePtr();
		CUdeviceptr eeInfosd = mEEContactInfoBuffer.getDevicePtr();
		CUdeviceptr eeCountd = mEEContactCountBuffer.getDevicePtr();
		CUdeviceptr bpOutd = mGpuContext->mGpuBp ? mGpuContext->mGpuBp->getContactDistBuffer().getDevicePtr() : 0;
		const PxU32 bpElems = mGpuContext->mGpuBp ? PxU32(mGpuContext->mGpuBp->getContactDistBuffer().getSize() / sizeof(PxReal)) : 0u;
		CUdeviceptr npOutd = (numDiffClothTests > 0u && npCore) ? npCore->mGpuContactDistance.getDevicePtr() : 0;
		const PxU32 npElems = (numDiffClothTests > 0u && npCore) ? PxU32(npCore->mGpuContactDistance.getSize() / sizeof(PxReal)) : 0u;
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 vertBlocks = PxMax(1u, (maxVerts + 255u) / 256u);
		const PxReal subDtSafe = PxMax(subDt, 1.0e-5f);
		const PxReal epochDtSafe = (numDiffClothTests > 0u)
			? PxMax(subDtSafe * PxReal(mIsTGS ? PxMin<PxU32>(refreshStride, maxIter - iter) : 1u), 1.0e-5f)
			: (subDtSafe * PxReal(PxMax<PxU32>(1u, maxIter)));
		const PxU32 compileBlocks = PxClamp<PxU32>((mMaxContacts / 4u + 255u) / 256u, 64u, 256u);
		CUdeviceptr nullPtr = 0;

		CUdeviceptr refreshModes = mOgcEscapedLeavesBuf.getDevicePtr();
		// The speculative offset is fixed by preIntegrate for the entire frame.
		if (iter > 0u && !forceRefresh && numDiffClothTests == 0u)
		{
			const bool midpoint = iter == PxMax(1u, maxIter / 2u);
			CUdeviceptr substepMode = refreshModes + (midpoint ? sizeof(PxU32) : 0u);

			{
				CUfunction initFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_INIT_EPOCH);
				const PxReal zeroPredDt = 0.0f;
				const PxU32 predModeOff = 0u;
				PxCudaKernelParam iParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(activeClothsd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(epochBounds),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(substepMode),
					PX_CUDA_KERNEL_PARAM(vtCountd),
					PX_CUDA_KERNEL_PARAM(eeCountd),
					PX_CUDA_KERNEL_PARAM(zeroPredDt),
					PX_CUDA_KERNEL_PARAM(predModeOff)
				};
				CUresult res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, iParams, sizeof(iParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}

			if (mOgcNbLeaves > 0u)
			{
				CUfunction leafFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_SELF_MIDPHASE_LEAF);
				const PxReal leafEpochDt = subDtSafe * 2.0f;
				const PxReal bv32PadScale = 1.25f * PxReal(iter) / PxReal(PxMax<PxU32>(1u, maxIter));
				const PxU32 leafBlocks = PxClamp<PxU32>(mOgcNbLeaves, 1u, 65535u);
				CUdeviceptr escaped = refreshModes + 2u * sizeof(PxU32);
				if (midpoint)
				{
					CUfunction findFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_FIND_ESCAPED_LEAVES);
					PxCudaKernelParam params[] = { PX_CUDA_KERNEL_PARAM(femClothsd), PX_CUDA_KERNEL_PARAM(ogcLeafListd),
						PX_CUDA_KERNEL_PARAM(mOgcNbLeaves), PX_CUDA_KERNEL_PARAM(ogcVertBased), PX_CUDA_KERNEL_PARAM(epochBounds),
						PX_CUDA_KERNEL_PARAM(leafEpochDt), PX_CUDA_KERNEL_PARAM(substepMode), PX_CUDA_KERNEL_PARAM(escaped) };
					CUresult res = mCudaContext->launchKernel(findFn, leafBlocks, 1, 1, 32, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
					PX_ASSERT(res == CUDA_SUCCESS);
					PX_UNUSED(res);
				}
				PxCudaKernelParam lParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcLeafListd),
					PX_CUDA_KERNEL_PARAM(mOgcNbLeaves),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(leafEpochDt),
					PX_CUDA_KERNEL_PARAM(substepMode),
					PX_CUDA_KERNEL_PARAM(bv32PadScale),
					PX_CUDA_KERNEL_PARAM(escaped)
				};
				CUresult res = mCudaContext->launchKernel(leafFn, PxMin(512u, leafBlocks), 1u, 1u, 32u, 1, 1, 0, mStream, lParams, sizeof(lParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
			return;
		}

		// 2. Update adaptive query distances at frame/epoch start
		if (forceRefresh || iter == 0u)
		{
			CUfunction prepDistFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_PREPARE_DISTANCES);
			const PxU32 mode = (numDiffClothTests > 0u) ? PxMax<PxU32>(1u, nbEpochs) : 1u;
			PxCudaKernelParam dParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(specOffd),
				PX_CUDA_KERNEL_PARAM(bpOutd),
				PX_CUDA_KERNEL_PARAM(bpElems),
				PX_CUDA_KERNEL_PARAM(npOutd),
				PX_CUDA_KERNEL_PARAM(npElems),
				PX_CUDA_KERNEL_PARAM(mode),
				PX_CUDA_KERNEL_PARAM(refreshModes)
			};
			CUresult res = mCudaContext->launchKernel(prepDistFn, 1u, 1, 1, 64u, 1, 1, 0, mStream, dParams, sizeof(dParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}

		// 3. Full warp-per-primitive pass (iter == 0 with predicted-midpoint BV32, or multi-cloth mid-frame refit)
		mCudaContext->memsetD32Async(updatePairsd, 1u, 1u, mStream);
		const bool usePredMidphase = (iter == 0u && numDiffClothTests == 0u && mOgcNbLeaves > 0u);
		const PxReal predDt = usePredMidphase ? (0.50f * epochDtSafe) : 0.0f;
		const PxU32 predModeInit = usePredMidphase ? 1u : 0u;
		CUfunction initFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_INIT_EPOCH);
		{
			PxCudaKernelParam iParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcVertBased),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(epochBounds),
				PX_CUDA_KERNEL_PARAM(ogcPairCountd),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(vtCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(predDt),
				PX_CUDA_KERNEL_PARAM(predModeInit)
			};
			CUresult res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, iParams, sizeof(iParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}
		auto compilePairs = [&](PxU32 predictedMidphase)
		{
			CUfunction compileFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_COMPILE_PAIRS);
			for (PxU32 isEE = 0u; isEE <= 1u; ++isEE)
			{
				CUdeviceptr infosd = (isEE == 0u) ? vtInfosd : eeInfosd;
				CUdeviceptr cntd = (isEE == 0u) ? vtCountd : eeCountd;
				PxCudaKernelParam cParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(infosd),
					PX_CUDA_KERNEL_PARAM(cntd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcInfod),
					PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(isEE),
					PX_CUDA_KERNEL_PARAM(predictedMidphase),
					PX_CUDA_KERNEL_PARAM(mMaxContacts),
					PX_CUDA_KERNEL_PARAM(epochDtSafe),
					PX_CUDA_KERNEL_PARAM(updatePairsd)
				};
				CUresult res = mCudaContext->launchKernel(compileFn, compileBlocks, 1u, 1u, 256u, 1, 1, 0, mStream, cParams, sizeof(cParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
		};
		if (usePredMidphase)
		{
			const PxU32 refitModePred = 0u;
			const PxReal zeroF = 0.0f;
			CUfunction refitLeavesFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_LEAVES);
			const PxU32 leafBlocks = PxClamp<PxU32>(mOgcNbLeaves, 1u, 65535u);
			PxCudaKernelParam rlParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(ogcLeafListd),
				PX_CUDA_KERNEL_PARAM(mOgcNbLeaves),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(refitModePred)
			};
			CUresult res = mCudaContext->launchKernel(refitLeavesFn, leafBlocks, 1u, 1u, 32u, 1, 1, 0, mStream, rlParams, sizeof(rlParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);

			CUfunction refitIntFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_REFIT_INTERNAL);
			PxCudaKernelParam riParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(nullPtr),
				PX_CUDA_KERNEL_PARAM(zeroF),
				PX_CUDA_KERNEL_PARAM(refitModePred)
			};
			res = mCudaContext->launchKernel(refitIntFn, nbActiveFEMCloths, 1u, 1u, 512u, 1, 1, 0, mStream, riParams, sizeof(riParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);

			{
				const PxU32 numWarpsPerBlock = MIDPHASE_WARPS_PER_BLOCK;
				const PxU32 maxClothVerts = core->getMaxClothVerts();
				const PxU32 maxClothActiveEdgeTris = core->getMaxClothTrianglesWithActiveEdges();
				const PxU32 vtBlocks = PxMax(1u, (maxClothVerts + numWarpsPerBlock - 1u) / numWarpsPerBlock);
				const PxU32 eeBlocks = PxMax(1u, (maxClothActiveEdgeTris + numWarpsPerBlock - 1u) / numWarpsPerBlock);

				for (PxU32 isEE = 0u; isEE <= 1u; ++isEE)
				{
					CUdeviceptr count = isEE ? eeCountd : vtCountd;
					CUdeviceptr infos = isEE ? eeInfosd : vtInfosd;
					PxCudaKernelParam params[] = {
						PX_CUDA_KERNEL_PARAM(activeClothsd),
						PX_CUDA_KERNEL_PARAM(femClothsd),
						PX_CUDA_KERNEL_PARAM(ogcInfod),
						PX_CUDA_KERNEL_PARAM(count),
						PX_CUDA_KERNEL_PARAM(infos),
						PX_CUDA_KERNEL_PARAM(mMaxContacts),
						PX_CUDA_KERNEL_PARAM(updatePairsd)
					};
					CUfunction fn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(
						PxU16(isEE ? PxgKernelIds::CLOTH_OGC_MIDPHASE_EE : PxgKernelIds::CLOTH_OGC_MIDPHASE_VT));
					res = mCudaContext->launchKernel(fn, isEE ? eeBlocks : vtBlocks, nbActiveFEMCloths, 1u,
						WARP_SIZE, numWarpsPerBlock, 1u, 0, mStream, params, sizeof(params), 0, PX_FL);
					PX_ASSERT(res == CUDA_SUCCESS);
					PX_UNUSED(res);
				}
				compilePairs(1u);
			}

			const PxReal zeroPredDt = 0.0f;
			const PxU32 predModeRestore = 2u;
			PxCudaKernelParam rParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(activeClothsd),
				PX_CUDA_KERNEL_PARAM(ogcVertBased),
				PX_CUDA_KERNEL_PARAM(ogcInfod),
				PX_CUDA_KERNEL_PARAM(epochBounds),
				PX_CUDA_KERNEL_PARAM(ogcPairCountd),
				PX_CUDA_KERNEL_PARAM(updatePairsd),
				PX_CUDA_KERNEL_PARAM(vtCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(zeroPredDt),
				PX_CUDA_KERNEL_PARAM(predModeRestore)
			};
			res = mCudaContext->launchKernel(initFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, mStream, rParams, sizeof(rParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
			return;
		}
		else if (iter > 0u)
		{
			refitBound(nbActiveFEMCloths, mStream);
		}

		selfCollision(true);
		selfCollision(false);
		if (numDiffClothTests > 0u)
		{
			differentClothCollision(true);
			differentClothCollision(false);
		}
		clampContactCounts();
		{
			CUfunction clampFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLAMP_MAX_VALUES);
			PxCudaKernelParam clParams[] = {
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(eeCountd),
				PX_CUDA_KERNEL_PARAM(mMaxContacts)
			};
			CUresult res = mCudaContext->launchKernel(clampFn, 1, 1, 1, 1, 1, 1, 0, mStream, clParams, sizeof(clParams), 0, PX_FL);
			PX_ASSERT(res == CUDA_SUCCESS);
			PX_UNUSED(res);
		}

		compilePairs(0u);
	}

	bool PxgFEMClothCore::hasOgcSelfCollisionEnabled() const
	{
		if (mCudaContext->isCudaBackend())
			return false;
		PxgBodySimManager& bodySim = mSimController->getBodySimManager();
		const Cm::PinnableArray<PxU32>& activeCloths = bodySim.mActiveFEMCloths;
		const PxArray<Dy::DeformableSurface*>& surfaces = bodySim.mDeformableSurfaces;
		for (PxU32 i = 0u; i < activeCloths.size(); ++i)
		{
			const PxU32 idx = activeCloths[i];
			if (idx < surfaces.size() && surfaces[idx] &&
				surfaces[idx]->getCore().surfaceFlags.isSet(PxDeformableSurfaceFlag::eENABLE_OGC_SELF_COLLISION))
			{
				return true;
			}
		}
		return false;
	}

	void PxgFEMClothCore::solveOgcClothCollision(PxU32 nbActiveFEMCloths, PxReal dt, PxU32 numPasses, PxU32 warmStartMode, bool clearWarmAtEnd)
	{
		if (!nbActiveFEMCloths || !mOgcCacheValid)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		const PxU32 nbPasses = PxMax(numPasses, core->getMaxNbCollisionSubsteps());
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcPairCountd = mOgcPairCountBuf.getDevicePtr();
		CUdeviceptr ogcPairVertsd = mOgcPairVertsBuf.getDevicePtr();
		CUdeviceptr ogcPairWeightsd = mOgcPairWeightsBuf.getDevicePtr();
		CUdeviceptr ogcActiveVertsd = mOgcActiveVertsBuf.getDevicePtr();
		CUdeviceptr ogcActiveRhsActWd = mOgcActiveRhsActWBuf.getDevicePtr();
		CUdeviceptr ogcActiveInvMassd = mOgcActiveInvMassBuf.getDevicePtr();
		CUdeviceptr ogcPairNRd = mOgcPairNormalRadiusBuf.getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		CUdeviceptr ogcWarmIndicesd = mOgcWarmIndicesBuf.getDevicePtr();
		CUfunction filterFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_FILTER_ACTIVE_PAIRS);
		CUfunction solveFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_SOLVE_CONTACTS);
		const PxU32 filterBlocks = PxClamp<PxU32>((mOgcPairCapacity / 4u + 255u) / 256u, 32u, 64u);

		for (PxU32 subIt = 0u; subIt < nbPasses; ++subIt)
		{
			const PxU32 warmMode = (subIt == 0u) ? warmStartMode : ((warmStartMode == 0u) ? 1u : 3u);
			const PxU32 clearWarm = (clearWarmAtEnd && (subIt + 1u == nbPasses)) ? 1u : 0u;
			// The first warm list can contain almost as many candidates as the raw list.
			const PxU32 curFilterBlocks = warmMode == 3u ? PxMin<PxU32>(filterBlocks, 48u) : filterBlocks;
			const PxU32 curSolveBlocks = 24u;
			{
				PxCudaKernelParam fParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcPairVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairNRd),
					PX_CUDA_KERNEL_PARAM(ogcVertBased),
					PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairWeightsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveRhsActWd),
					PX_CUDA_KERNEL_PARAM(ogcActiveInvMassd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(ogcWarmIndicesd),
					PX_CUDA_KERNEL_PARAM(mOgcActiveSlot),
					PX_CUDA_KERNEL_PARAM(warmMode)
				};
				CUresult res = mCudaContext->launchKernel(filterFn, curFilterBlocks, 1, 1, 256u, 1, 1, 0, mStream, fParams, sizeof(fParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}

			for (PxU32 passMode = 0u; passMode <= 1u; ++passMode)
			{
				PxCudaKernelParam sParams[] = {
					PX_CUDA_KERNEL_PARAM(femClothsd),
					PX_CUDA_KERNEL_PARAM(ogcPairCountd),
					PX_CUDA_KERNEL_PARAM(ogcActiveVertsd),
					PX_CUDA_KERNEL_PARAM(ogcPairWeightsd),
					PX_CUDA_KERNEL_PARAM(ogcActiveRhsActWd),
					PX_CUDA_KERNEL_PARAM(ogcActiveInvMassd),
					PX_CUDA_KERNEL_PARAM(mOgcPairCapacity),
					PX_CUDA_KERNEL_PARAM(passMode),
					PX_CUDA_KERNEL_PARAM(mOgcActiveSlot),
					PX_CUDA_KERNEL_PARAM(clearWarm)
				};
				CUresult res = mCudaContext->launchKernel(solveFn, curSolveBlocks, 1, 1, 256u, 1, 1, 0, mStream, sParams, sizeof(sParams), 0, PX_FL);
				PX_ASSERT(res == CUDA_SUCCESS);
				PX_UNUSED(res);
			}
			applyExternalDelta(nbActiveFEMCloths, dt, mStream);
			mOgcActiveSlot ^= 1u;
		}
	}

	void PxgFEMClothCore::clampOgcClothBounds(PxU32 nbActiveFEMCloths, PxReal invDt, CUstream stream)
	{
		if (!nbActiveFEMCloths || !mOgcCacheValid)
			return;

		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr ogcVertBased = mOgcVertBaseBuf.getDevicePtr();
		CUdeviceptr ogcBoundBitsd = mOgcVertBoundBitsBuf.getDevicePtr();
		const PxU32 maxVerts = core->getMaxClothVerts();
		const PxU32 vertBlocks = PxMax(1u, (maxVerts + 255u) / 256u);

		CUfunction clampFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_OGC_CLAMP_BOUNDS);
		PxCudaKernelParam cParams[] = {
			PX_CUDA_KERNEL_PARAM(femClothsd),
			PX_CUDA_KERNEL_PARAM(activeClothsd),
			PX_CUDA_KERNEL_PARAM(ogcVertBased),
			PX_CUDA_KERNEL_PARAM(ogcBoundBitsd),
			PX_CUDA_KERNEL_PARAM(invDt)
		};
		CUresult res = mCudaContext->launchKernel(clampFn, vertBlocks, nbActiveFEMCloths, 1, 256u, 1, 1, 0, stream, cParams, sizeof(cParams), 0, PX_FL);
		PX_ASSERT(res == CUDA_SUCCESS);
		PX_UNUSED(res);
	}

	void PxgFEMClothCore::finalizeVelocitiesAVBD(PxReal dt)
	{
		const PxU32 nbActiveFEMCloths = mSimController->getBodySimManager().mActiveFEMCloths.size();
		if (nbActiveFEMCloths == 0)
			return;

		const PxReal dtSafe = (dt > 0.0f) ? dt : (1.0f / 60.0f);
		const PxU32 totalCloths = mSimController->getBodySimManager().mTotalNumFEMCloths;
		PxgSimulationCore* core = mSimController->getSimulationCore();
		CUdeviceptr femClothsd = core->getFEMClothBuffer().getDevicePtr();
		CUdeviceptr activeFEMClothsd = core->getActiveFEMClothBuffer().getDevicePtr();
		CUdeviceptr avbdDescd = mAvbdGlobalDescBuf.getDevicePtr();

		if (mAvbdTotalVerts > 0u)
		{
			CUfunction bdfFn = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::AVBD_CLOTH_BDF_FINALIZE);
			const PxU32 numBlocks = PxMax(1u, (mAvbdTotalVerts + 255u) / 256u);
			PxCudaKernelParam params[] = {
				PX_CUDA_KERNEL_PARAM(avbdDescd),
				PX_CUDA_KERNEL_PARAM(femClothsd),
				PX_CUDA_KERNEL_PARAM(dtSafe)
			};
			CUresult result = mCudaContext->launchKernel(bdfFn, numBlocks, 1, 1, 256u, 1, 1, 0, mStream, params, sizeof(params), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);
		}

		if (!mGpuContext->isSleepingDisabled())
		{
			PxU32* stateChangedHost = core->getActiveClothStateChangedMap().getWords();
			void* stateChanged = stateChangedHost ? getMappedDevicePtr(mCudaContext, stateChangedHost) : NULL;
			PxgDevicePointer<PxReal> wakeCountersGPU = core->getActiveClothWakeCountsGPU();
			PxReal* wakeCountersCPU = core->getActiveClothWakeCountsCPU();

			CUfunction sleepKernelFunction =
				mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::CLOTH_SLEEPING);
			const PxU32 numBlocks = (nbActiveFEMCloths + PxgFEMClothKernelBlockDim::CLOTH_STEP - 1) / PxgFEMClothKernelBlockDim::CLOTH_STEP;
			const PxReal resetCounter = 0.4f;
			PxCudaKernelParam kernelParams[] = {
				PX_CUDA_KERNEL_PARAM(femClothsd),       PX_CUDA_KERNEL_PARAM(nbActiveFEMCloths),
				PX_CUDA_KERNEL_PARAM(activeFEMClothsd), PX_CUDA_KERNEL_PARAM(dtSafe),
				PX_CUDA_KERNEL_PARAM(resetCounter),     PX_CUDA_KERNEL_PARAM(wakeCountersGPU),
				PX_CUDA_KERNEL_PARAM(stateChanged)
			};
			CUresult result = mCudaContext->launchKernel(sleepKernelFunction, numBlocks, 1, 1, PxgFEMClothKernelBlockDim::CLOTH_STEP,
				1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
			PX_ASSERT(result == CUDA_SUCCESS);
			PX_UNUSED(result);

			mCudaContext->memcpyDtoHAsync(wakeCountersCPU, wakeCountersGPU.mPtr, totalCloths * sizeof(PxReal), mStream);
		}

		mCudaContext->eventRecord(mFinalizeEvent, mStream);

		if (mPostSolveCallback)
			mPostSolveCallback->onPostSolve(mFinalizeEvent);
	}

} // namespace physx
