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

#include "PxgKernelWrangler.h"
#include "CudaKernelWrangler.h"
#include "foundation/PxAllocator.h"
#include "cudamanager/PxCudaContext.h"
#if defined(PX_GPU_SLANG_COMMON) && !defined(PX_PHYSX_NO_CUDA)
#include "PxgSlangPtx.h"
#endif

using namespace physx;

static const char* kernelNames[]
{
#define KERNEL_DEF(id, name) name,
#include "PxgKernelNames.h"
#undef KERNEL_DEF
};

#ifdef PX_GPU_SLANG_COMMON
static const char* const sGpuCommonSlangEntries[] =
{
	"MemCopyBalanced",
	"clampMaxValue",
	"clampMaxValues",
	"radixSortMultiBlockLaunch",
	"radixSortMultiCalculateRanksLaunch",
	"radixSortMultiBlockLaunchWithoutCount",
	"radixSortMultiCalculateRanksLaunchWithoutCount",
	"radixSortMultiBlockLaunchWithCount",
	"radixSortMultiCalculateRanksLaunchWithCount",
	"radixSortCopyHigh32Bits",
	"radixSortDoubleCopyHigh32Bits",
	"radixSortCopy",
	"radixSortDoubleCopy",
	"radixSortCopyBits2",
	"radixSortCopy2",
	"interleaveBuffers",
	"normalVectorsAreaWeighted",
	"zeroNormals",
	"normalizeNormals",
	"interpolateSkinnedClothVertices",
	"interpolateSkinnedSoftBodyVertices"
};
#endif

#if defined(PX_GPU_SLANG_BROADPHASE) && !defined(PX_PHYSX_NO_CUDA)
namespace physx
{
	extern const unsigned char* getPxgBroadphaseSlangPtx();
}

static const char* const sGpuBroadphaseSlangEntries[] =
{
	"translateAABBsLaunch",
	"markRemovedPairsLaunch",
	"markRemovedPairsProjectionsLaunch",
	"markCreatedPairsLaunch",
	"initializeSapBox1DLaunch",
	"markUpdatedPairsLaunch",
	"markUpdatedPairsLaunch2",
	"computeEndPtsHistogram",
	"outputEndPtsHistogram",
	"createRegionsKernel",
	"computeStartRegionsHistogram",
	"outputStartRegionsHistogram",
	"computeRegionsHistogram",
	"outputRegionsHistogram",
	"writeOutStartAndActiveRegionHistogram",
	"computeStartAndActiveRegionHistogram",
	"outputOrderedActiveRegionHistogram",
	"writeOutOverlapChecksForInsertedBoundsRegionsHistogram",
	"computeOverlapChecksForRegionsHistogram",
	"outputOverlapChecksForRegionHistogram",
	"performIncrementalSAP",
	"generateFoundPairsForNewBoundsRegion",
	"clearNewFlagLaunch",
	"computeIncrementalComparisonHistograms_Stage1",
	"computeIncrementalComparisonHistograms_Stage2",
	"initializeRadixRanks",
	"updateHandles",
	"accumulateReportsStage_1",
	"accumulateReportsStage_2",
	"copyReports",
	"bpSignalComplete",
	"updateDirtyAggregate",
	"clearDirtyAggregates",
	"markAggregateBoundsUpdatedBitmap",
	"updateAggregateBounds",
	"sortAndUpdateAggregateProjections",
	"doSelfCollision",
	"doAggPairCollisions",
	"aggCopyReports",
	"addAggPairsStage1",
	"addAggPairsStage2",
	"removeAggPairsStage1",
	"removeAggPairsStage2",
	"removeAggPairsStage3",
	"markAddedAndDeletedAggregatedBounds"
};
#endif

PxgCudaKernelWranglerManager::PxgCudaKernelWranglerManager(PxCudaContextManager& cudaContextManager, PxErrorCallback& errorCallback)
{
	mCudaContextManager = &cudaContextManager;
#if defined(PX_GPU_SLANG_COMMON) || defined(PX_GPU_SLANG_BROADPHASE)
	SlangModuleOverride overrides[2] = {};
	uint32_t numOverrides = 0;
#if defined(PX_GPU_SLANG_COMMON) && !defined(PX_PHYSX_NO_CUDA)
	overrides[numOverrides].name = "gpucommon";
	overrides[numOverrides].ptx = pxgSlangPtx;
	overrides[numOverrides].entries = sGpuCommonSlangEntries;
	overrides[numOverrides].entryCount = uint32_t(sizeof(sGpuCommonSlangEntries) / sizeof(sGpuCommonSlangEntries[0]));
	++numOverrides;
#endif
#if defined(PX_GPU_SLANG_BROADPHASE) && !defined(PX_PHYSX_NO_CUDA)
	overrides[numOverrides].name = "gpubroadphase";
	overrides[numOverrides].ptx = getPxgBroadphaseSlangPtx();
	overrides[numOverrides].entries = sGpuBroadphaseSlangEntries;
	overrides[numOverrides].entryCount = uint32_t(sizeof(sGpuBroadphaseSlangEntries) / sizeof(sGpuBroadphaseSlangEntries[0]));
	++numOverrides;
#endif
	mKernelWrangler = PX_NEW(KernelWrangler)(cudaContextManager, errorCallback, kernelNames, sizeof(kernelNames) / sizeof(char*),
		overrides, numOverrides);
#else
	mKernelWrangler = PX_NEW(KernelWrangler)(cudaContextManager, errorCallback, kernelNames, sizeof(kernelNames) / sizeof(char*));
#endif
}

PxgCudaKernelWranglerManager::~PxgCudaKernelWranglerManager()
{
	PX_DELETE(mKernelWrangler);
}
