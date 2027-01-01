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

#include "PxgFEMCore.h"
#include "PxgContext.h"
#include "PxgSimulationCoreDesc.h"
#include "PxNodeIndex.h"
#include "cudamanager/PxCudaContext.h"
#include "cudamanager/PxCudaContextManager.h"
#include "PxgKernelWrangler.h"
#include "CudaKernelWrangler.h"
#include "PxgKernelIndices.h"
#include "PxgRadixSortKernelIndices.h"
#include "PxgSoftBodyCoreKernelIndices.h"
#include "PxgCudaHelpers.h"

#define FEM_GPU_DEBUG 0

using namespace physx;

PxgFEMCore::PxgFEMCore(PxgCudaKernelWranglerManager* gpuKernelWrangler, PxCudaContextManager* cudaContextManager,
	PxgAllocatorDesc& allocDesc, PxgSimulationController* simController, PxgGpuContext* gpuContext,
	const PxU32 maxContacts, const PxU32 collisionStackSize, bool isTGS, PxsHeapStats::Enum statType) :
	PxgNonRigidCore(gpuKernelWrangler, cudaContextManager, allocDesc, simController, gpuContext, maxContacts, collisionStackSize, statType),
	mRigidContactPointBuf(allocDesc.deviceAlloc, statType),
	mRigidContactNormalPenBuf(allocDesc.deviceAlloc, statType),
	mRigidContactBarycentricBuf(allocDesc.deviceAlloc, statType),
	mRigidContactInfoBuf(allocDesc.deviceAlloc, statType),
	mRigidTotalContactCountBuf(allocDesc.deviceAlloc, statType),
	mRigidPrevContactCountBuf(allocDesc.deviceAlloc, statType),
	mRigidSortedContactPointBuf(allocDesc.deviceAlloc, statType),
	mRigidSortedContactNormalPenBuf(allocDesc.deviceAlloc, statType),
	mRigidSortedContactBarycentricBuf(allocDesc.deviceAlloc, statType),
	mRigidSortedRigidIdBuf(allocDesc.deviceAlloc, statType),
	mRigidSortedContactInfoBuf(allocDesc.deviceAlloc, statType),
	mFemRigidReferenceCount(allocDesc.deviceAlloc, statType),
	mFemContactPointBuffer(allocDesc.deviceAlloc, statType),
	mFemContactNormalPenBuffer(allocDesc.deviceAlloc, statType),
	mFemContactBarycentric0Buffer(allocDesc.deviceAlloc, statType),
	mFemContactBarycentric1Buffer(allocDesc.deviceAlloc, statType),
	mVolumeContactOrVTContactInfoBuffer(allocDesc.deviceAlloc, statType),
	mEEContactInfoBuffer(allocDesc.deviceAlloc, statType),
	mVolumeContactOrVTContactCountBuffer(allocDesc.deviceAlloc, statType),
	mEEContactCountBuffer(allocDesc.deviceAlloc, statType),
	mPrevFemContactCountBuffer(allocDesc.deviceAlloc, statType),
	mSpeculativeCCDContactOffset(allocDesc.deviceAlloc, statType),
	mParticleContactPointBuffer(allocDesc.deviceAlloc, statType),
	mParticleContactNormalPenBuffer(allocDesc.deviceAlloc, statType),
	mParticleContactBarycentricBuffer(allocDesc.deviceAlloc, statType),
	mParticleContactInfoBuffer(allocDesc.deviceAlloc, statType),
	mParticleTotalContactCountBuffer(allocDesc.deviceAlloc, statType),
	mPrevParticleContactCountBuffer(allocDesc.deviceAlloc, statType),
	mParticleSortedContactPointBuffer(allocDesc.deviceAlloc, statType),
	mParticleSortedContactBarycentricBuffer(allocDesc.deviceAlloc, statType),
	mParticleSortedContactNormalPenBuffer(allocDesc.deviceAlloc, statType),
	mParticleSortedContactInfoBuffer(allocDesc.deviceAlloc, statType),
	mRigidConstraintBuf(allocDesc.deviceAlloc, statType),
	mFemConstraintBuf(allocDesc.deviceAlloc, statType),
	mParticleConstraintBuf(allocDesc.deviceAlloc, statType),
	mRigidFEMAppliedForcesBuf(allocDesc.deviceAlloc, statType),
	mFemAppliedForcesBuf(allocDesc.deviceAlloc, statType),
	mParticleAppliedFEMForcesBuf(allocDesc.deviceAlloc, statType),
	mParticleAppliedParticleForcesBuf(allocDesc.deviceAlloc, statType),
	mRigidDeltaVelBuf(allocDesc.deviceAlloc, statType),
	mTempBlockDeltaVelBuf(allocDesc.deviceAlloc, statType),
	mTempBlockRigidIdBuf(allocDesc.deviceAlloc, statType),
	mTempCellsHistogramBuf(allocDesc.deviceAlloc, statType),
	mTempBlockCellsHistogramBuf(allocDesc.deviceAlloc, statType),
	mTempHistogramCountBuf(allocDesc.deviceAlloc, statType),
	mIsTGS(isTGS),
	mContactCountsPrevTimestep(allocDesc.hostAlloc, statType)
#if PX_ENABLE_SIM_STATS
	, mContactCountStats(0)
#else
	PX_CATCH_UNDEFINED_ENABLE_SIM_STATS
#endif
	, mFinalizeEvent(NULL)
{
	mCudaContextManager->acquireContext();

	mContactCountsPrevTimestep.resize(ContactCounts::eCOUNT, 0);

	// Slang AVBD cloth/softbody consumes unsorted NP rigid/VT/EE/particle streams directly and
	// never runs XPBD radix-sort or XPBD rigid/particle constraint prep passes.
	const bool isAvbdSlang = gpuContext &&
		(gpuContext->getSolverType() == PxSolverType::eAVBD) && !mCudaContext->isCudaBackend();
	const bool leanAvbdCloth = (statType == PxsHeapStats::eSHARED_FEMCLOTH) && isAvbdSlang;
	const bool leanAvbdFem = ((statType == PxsHeapStats::eSHARED_FEMCLOTH) ||
		(statType == PxsHeapStats::eSHARED_SOFTBODY)) && isAvbdSlang;
	const PxU32 xpbdContacts = leanAvbdFem ? 1u : maxContacts;
	const PxU32 femFemContacts = leanAvbdCloth ? 1u : maxContacts;

	//fem vs rigid contact buffer
	mRigidContactPointBuf.allocateElements(maxContacts, PX_FL);
	mRigidContactNormalPenBuf.allocateElements(maxContacts, PX_FL);
	mRigidContactBarycentricBuf.allocateElements(maxContacts, PX_FL);
	mRigidContactInfoBuf.allocateElements(maxContacts, PX_FL);

	// Initialize rigid contact info buffer to zero (no contacts)
	mCudaContextManager->getCudaContext()->memsetD8(mRigidContactInfoBuf.getDevicePtr(), static_cast<unsigned char>(0x0), mRigidContactInfoBuf.getSize());

	mRigidSortedContactPointBuf.allocateElements(xpbdContacts, PX_FL);
	mRigidSortedContactNormalPenBuf.allocateElements(xpbdContacts, PX_FL);
	mRigidSortedContactBarycentricBuf.allocateElements(xpbdContacts, PX_FL);
	mRigidSortedContactInfoBuf.allocateElements(xpbdContacts, PX_FL);
	
	//PxNodeIndex is sizeof(PxU64)
	mRigidSortedRigidIdBuf.allocateElements(xpbdContacts, PX_FL);

	mRigidTotalContactCountBuf.allocateElements(1, PX_FL);
	mRigidPrevContactCountBuf.allocateElements(1, PX_FL);

	//fem vs fem contact buffer
	mFemContactPointBuffer.allocateElements(femFemContacts, PX_FL);
	mFemContactNormalPenBuffer.allocateElements(femFemContacts, PX_FL);
	mFemContactBarycentric0Buffer.allocateElements(femFemContacts, PX_FL);
	mFemContactBarycentric1Buffer.allocateElements(femFemContacts, PX_FL);

	mVolumeContactOrVTContactInfoBuffer.allocateElements(maxContacts, PX_FL);
	// Volumes never emit edge-edge pairs (saves 16 MB per softbody core).
	const PxU32 eeContacts = (statType == PxsHeapStats::eSHARED_SOFTBODY) ? 1u : maxContacts;
	mEEContactInfoBuffer.allocateElements(eeContacts, PX_FL);
	mVolumeContactOrVTContactCountBuffer.allocateElements(1, PX_FL);
	mEEContactCountBuffer.allocateElements(1, PX_FL);
	// The first cloth sort can precede a VT refresh. Volumes never emit
	// edge-edge pairs, but the shared statistics copy reads both counters.
	mCudaContext->memsetD32(mVolumeContactOrVTContactCountBuffer.getDevicePtr(), 0, 1);
	mCudaContext->memsetD32(mEEContactCountBuffer.getDevicePtr(), 0, 1);
	mPrevFemContactCountBuffer.allocateElements(1, PX_FL);

	//fem vs particle contact buffer
	mParticleContactPointBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleContactNormalPenBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleContactBarycentricBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleContactInfoBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleTotalContactCountBuffer.allocateElements(1, PX_FL);
	mPrevParticleContactCountBuffer.allocateElements(1, PX_FL);

	mParticleSortedContactPointBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleSortedContactNormalPenBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleSortedContactBarycentricBuffer.allocateElements(xpbdContacts, PX_FL);
	mParticleSortedContactInfoBuffer.allocateElements(xpbdContacts, PX_FL);

	////KS - this will now store an array of 3 floats - normal force + 2* friction force
	mRigidFEMAppliedForcesBuf.allocateElements(xpbdContacts, PX_FL);
	mFemAppliedForcesBuf.allocateElements(xpbdContacts, PX_FL);
	mParticleAppliedFEMForcesBuf.allocateElements(xpbdContacts, PX_FL);
	mParticleAppliedParticleForcesBuf.allocateElements(xpbdContacts, PX_FL);

	//linear and angular delta change for rigid body
	mRigidDeltaVelBuf.allocateElements(xpbdContacts * 2, PX_FL);

	mTempBlockDeltaVelBuf.allocateElements(2 * PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA, PX_FL);
	mTempBlockRigidIdBuf.allocateElements(PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA, PX_FL);

	// mTempCellsHistogramBuf is allocated lazily via ensureTempCellsHistogram() only when
	// particle-vs-FEM contact range finding actually runs (saves 64 MB per FEM core).
	mTempBlockCellsHistogramBuf.allocateElements(32, PX_FL);
	mTempHistogramCountBuf.allocateElements(1, PX_FL);

	//KS - we divide by 32 because this is a block data format
	mRigidConstraintBuf.allocateElements((xpbdContacts + 31) / 32, PX_FL);
	mParticleConstraintBuf.allocateElements((xpbdContacts + 31) / 32, PX_FL);

	mCudaContext->eventCreate(&mFinalizeEvent, CU_EVENT_DISABLE_TIMING);

	mCudaContextManager->releaseContext();
}

PxgFEMCore::~PxgFEMCore()
{
	mCudaContextManager->acquireContext();
	mCudaContext->eventDestroy(mFinalizeEvent);
	mFinalizeEvent = NULL;
	mCudaContextManager->releaseContext();
}

void PxgFEMCore::copyContactCountsToHost()
{
	PxgCudaHelpers::copyDToHAsync(*mCudaContextManager->getCudaContext(), &mContactCountsPrevTimestep[ContactCounts::eRIGID], reinterpret_cast<PxU32*>(getRigidContactCount().getDevicePtr()), 1, mStream);
	PxgCudaHelpers::copyDToHAsync(*mCudaContextManager->getCudaContext(), &mContactCountsPrevTimestep[ContactCounts::eVOLUME_CONTACTOR_VT], reinterpret_cast<PxU32*>(getVolumeContactOrVTContactCount().getDevicePtr()), 1, mStream);
	PxgCudaHelpers::copyDToHAsync(*mCudaContextManager->getCudaContext(), &mContactCountsPrevTimestep[ContactCounts::eEDGE_EDGE], reinterpret_cast<PxU32*>(getEEContactCount().getDevicePtr()), 1, mStream);
	PxgCudaHelpers::copyDToHAsync(*mCudaContextManager->getCudaContext(), &mContactCountsPrevTimestep[ContactCounts::ePARTICLE], reinterpret_cast<PxU32*>(getParticleContactCount().getDevicePtr()), 1, mStream);

	PxgCudaHelpers::copyDToHAsync(*mCudaContextManager->getCudaContext(), mStackSizeNeededPinned.data(), mStackSizeNeededOnDevice.getTypedPtr(), 1, mStream);
}

void PxgFEMCore::reserveRigidDeltaVelBuf(PxU32 newCapacity)
{
	PxU32 newCapacityElts = PxMax(mMaxContacts, newCapacity) * 2;
	mRigidDeltaVelBuf.allocateElements(newCapacityElts, PX_FL);
}

void PxgFEMCore::reorderRigidContacts()
{
	{
		PxgDevicePointer<PxU32> totalContactCountsd = mRigidTotalContactCountBuf.getTypedDevicePtr();

		//rigid body and fem contacts
		PxgDevicePointer<float4> contactsd = mRigidContactPointBuf.getTypedDevicePtr();
		PxgDevicePointer<float4> normPensd = mRigidContactNormalPenBuf.getTypedDevicePtr();
		PxgDevicePointer<float4> barycentricsd = mRigidContactBarycentricBuf.getTypedDevicePtr();
		PxgDevicePointer<PxgFemOtherContactInfo> infosd = mRigidContactInfoBuf.getTypedDevicePtr();
		PxgDevicePointer<float4> sortedContactsd = mRigidSortedContactPointBuf.getTypedDevicePtr();
		PxgDevicePointer<float4> sortedNormPensd = mRigidSortedContactNormalPenBuf.getTypedDevicePtr();
		PxgDevicePointer<float4> sortedBarycentricsd = mRigidSortedContactBarycentricBuf.getTypedDevicePtr();
		PxgDevicePointer<PxgFemOtherContactInfo> sortedInfosd = mRigidSortedContactInfoBuf.getTypedDevicePtr();

		//sortedInfosd already store the rigid id. However, we are sharing the code with the particle system
		//for rigid delta accumulation so we need to store the sorted rigid id as a PxU32 array. 
		PxgDevicePointer<PxU64> sortedRigidsIdd = mRigidSortedRigidIdBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU32> remapByRigidd = mContactRemapSortedByRigidBuf.getTypedDevicePtr();

		CUfunction reorderFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::FEM_REORDER_RS_CONTACTS);

		PxCudaKernelParam kernelParams[] =
		{
			PX_CUDA_KERNEL_PARAM(contactsd),
			PX_CUDA_KERNEL_PARAM(normPensd),
			PX_CUDA_KERNEL_PARAM(barycentricsd),
			PX_CUDA_KERNEL_PARAM(infosd),
			PX_CUDA_KERNEL_PARAM(totalContactCountsd),
			PX_CUDA_KERNEL_PARAM(remapByRigidd),
			PX_CUDA_KERNEL_PARAM(sortedContactsd),
			PX_CUDA_KERNEL_PARAM(sortedNormPensd),
			PX_CUDA_KERNEL_PARAM(sortedBarycentricsd),
			PX_CUDA_KERNEL_PARAM(sortedInfosd),
			PX_CUDA_KERNEL_PARAM(sortedRigidsIdd)
		};

		CUresult  result = mCudaContext->launchKernel(reorderFunction, PxgSoftBodyKernelGridDim::SB_REORDERCONTACTS, 1, 1, PxgSoftBodyKernelBlockDim::SB_REORDERCONTACTS, 1, 1, 0, mStream, kernelParams, sizeof(kernelParams), 0, PX_FL);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU sb_reorderRSContactsLaunch fail to launch kernel!!\n");
#if FEM_GPU_DEBUG
		result = mCudaContext->streamSynchronize(mStream);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU sb_reorderRSContactsLaunch fail!!\n");
#endif
	}
}

void PxgFEMCore::accumulateRigidDeltas(PxgDevicePointer<PxgPrePrepDesc> prePrepDescd, PxgDevicePointer<PxgSolverCoreDesc> solverCoreDescd, PxgDevicePointer<PxgSolverSharedDescBase> sharedDescd, 
	PxgDevicePointer<PxgArticulationCoreDesc> artiCoreDescd, PxgDevicePointer<PxNodeIndex> rigidIdsd, PxgDevicePointer<PxU32> numIdsd, CUstream stream, bool isTGS)
{
	PX_UNUSED(rigidIdsd);

	{
		//CUdeviceptr contactInfosd = mRSSortedContactInfoBuffer.getDevicePtr();
		PxgDevicePointer<float4> deltaVd = mRigidDeltaVelBuf.getTypedDevicePtr();
		PxgDevicePointer<PxVec4> blockDeltaVd = mTempBlockDeltaVelBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU64> blockRigidIdd = mTempBlockRigidIdBuf.getTypedDevicePtr();

		const CUfunction rigidFirstKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::ACCUMULATE_DELTAVEL_RIGIDBODY_FIRST);

		PxCudaKernelParam kernelParams[] =
		{
			//PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(rigidIdsd),
			PX_CUDA_KERNEL_PARAM(numIdsd),
			PX_CUDA_KERNEL_PARAM(deltaVd),
			PX_CUDA_KERNEL_PARAM(blockDeltaVd),
			PX_CUDA_KERNEL_PARAM(blockRigidIdd)
		};

		CUresult result = mCudaContext->launchKernel(rigidFirstKernelFunction, PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA, 1, 1, PxgSoftBodyKernelBlockDim::SB_ACCUMULATE_DELTA, 1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
		PX_UNUSED(result);

#if FEM_GPU_DEBUG
		result = mCudaContext->streamSynchronize(stream);
		PX_ASSERT(result == CUDA_SUCCESS);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU fem accumulateDeltaVRigidFirstLaunch kernel fail!\n");

		int bob = 0;
		PX_UNUSED(bob);
#endif
	}

	{
		//CUdeviceptr contactInfosd = mRSSortedContactInfoBuffer.getDevicePtr();
		PxgDevicePointer<float4> deltaVd = mRigidDeltaVelBuf.getTypedDevicePtr();
		PxgDevicePointer<PxVec4> blockDeltaVd = mTempBlockDeltaVelBuf.getTypedDevicePtr();
		PxgDevicePointer<PxU64> blockRigidIdd = mTempBlockRigidIdBuf.getTypedDevicePtr();

		const CUfunction rigidSecondKernelFunction = mGpuKernelWranglerManager->getKernelWrangler()->getCuFunction(PxgKernelIds::ACCUMULATE_DELTAVEL_RIGIDBODY_SECOND);

		PxCudaKernelParam kernelParams[] =
		{
			//PX_CUDA_KERNEL_PARAM(contactInfosd),
			PX_CUDA_KERNEL_PARAM(rigidIdsd),
			PX_CUDA_KERNEL_PARAM(numIdsd),
			PX_CUDA_KERNEL_PARAM(deltaVd),
			PX_CUDA_KERNEL_PARAM(blockDeltaVd),
			PX_CUDA_KERNEL_PARAM(blockRigidIdd),
			PX_CUDA_KERNEL_PARAM(prePrepDescd),
			PX_CUDA_KERNEL_PARAM(solverCoreDescd),
			PX_CUDA_KERNEL_PARAM(artiCoreDescd),
			PX_CUDA_KERNEL_PARAM(sharedDescd),
			PX_CUDA_KERNEL_PARAM(isTGS)
		};

		CUresult result = mCudaContext->launchKernel(rigidSecondKernelFunction, PxgSoftBodyKernelGridDim::SB_ACCUMULATE_DELTA, 1, 1, PxgSoftBodyKernelBlockDim::SB_ACCUMULATE_DELTA, 1, 1, 0, stream, kernelParams, sizeof(kernelParams), 0, PX_FL);
		PX_ASSERT(result == CUDA_SUCCESS);
		PX_UNUSED(result);

#if FEM_GPU_DEBUG
		result = mCudaContext->streamSynchronize(stream);
		PX_ASSERT(result == CUDA_SUCCESS);
		if (result != CUDA_SUCCESS)
			PxGetFoundation().error(PxErrorCode::eINTERNAL_ERROR, PX_FL, "GPU fem accumulateDeltaVRigidSecondLaunch kernel fail!\n");

		int bob = 0;
		PX_UNUSED(bob);
#endif
	}
}

PxgCudaBuffer& PxgFEMCore::ensureTempCellsHistogram()
{
	const size_t needBytes = PxMax<size_t>(size_t(mMaxContacts) * sizeof(PxU32), size_t(256u) * 1024u);
	if (mTempCellsHistogramBuf.getSize() < needBytes)
		mTempCellsHistogramBuf.allocate(needBytes, PX_FL);
	return mTempCellsHistogramBuf;
}

void PxgFEMCore::ensureParticleContactBuffers()
{
	const size_t needPts = size_t(mMaxContacts) * sizeof(float4);
	if (mParticleContactPointBuffer.getSize() < needPts)
	{
		mParticleContactPointBuffer.allocateElements(mMaxContacts, PX_FL);
		mParticleContactNormalPenBuffer.allocateElements(mMaxContacts, PX_FL);
		mParticleContactBarycentricBuffer.allocateElements(mMaxContacts, PX_FL);
		mParticleContactInfoBuffer.allocateElements(mMaxContacts, PX_FL);
	}
}

PxgFEMContactWriter PxgFEMCore::createContactWriter(bool useParticleForSorting)
{
	//Ensure a rigid index has the same size as an encoded particle index
	PX_COMPILE_TIME_ASSERT(sizeof(PxNodeIndex) == sizeof(PxU64));

	PxgFEMContactWriter writer;
	if (useParticleForSorting)
	{
		ensureParticleContactBuffers();
		writer.outPoint = getParticleContacts().getTypedPtr();
		writer.outNormalPen = getParticleNormalPens().getTypedPtr();
		writer.outBarycentric = getParticleBarycentrics().getTypedPtr();
		writer.outContactInfo = getParticleContactInfos().getTypedPtr();
		writer.totalContactCount = getParticleContactCount().getTypedPtr();

		writer.contactByX = getContactSortedByParticle().getTypedPtr();
		writer.tempContactByX = getTempContactByParticle().getTypedPtr();
		writer.contactIndexSortedByX = getContactRemapSortedByParticle().getTypedPtr();
		writer.contactSortedByX = NULL; //Does not exist for particles
	}
	else
	{
		writer.outPoint = getRigidContacts().getTypedPtr();
		writer.outNormalPen = getRigidNormalPens().getTypedPtr();
		writer.outBarycentric = getRigidBarycentrics().getTypedPtr();
		writer.outContactInfo = getRigidContactInfos().getTypedPtr();
		writer.totalContactCount = getRigidContactCount().getTypedPtr();

		writer.contactByX = reinterpret_cast<PxU64*>(getContactByRigid().getTypedPtr());
		writer.tempContactByX = getTempContactByRigid().getTypedPtr();
		writer.contactIndexSortedByX = getContactRemapSortedByRigid().getTypedPtr();
		writer.contactSortedByX = reinterpret_cast<PxU32*>(getContactSortedByRigid().getTypedPtr());
	}
	writer.maxNumContacts = mMaxContacts;
	return writer;
}
