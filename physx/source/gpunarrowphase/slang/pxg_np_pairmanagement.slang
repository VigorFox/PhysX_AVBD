// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/pairManagement.cu (7 kernels).
//
// ABI deltas: the reference reads blockIdx.x / blockDim.x / gridDim.x
// directly; Slang has no grid-dimension builtin, so every grid-stride entry
// takes the group dimensions as system values plus an explicit `gridBlocks`.

#ifndef PXG_NP_PAIRMANAGEMENT_SLANG_H
#define PXG_NP_PAIRMANAGEMENT_SLANG_H

#include "pxg_np_reduction.slang"

groupshared float pxgNpInitializeManifoldsSourceData[4096 / 4];

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage1(uint pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    pxgNpInitializeKeepDropBufferWgsl(d.mTempAccumulator, d.mNbPairs, d.mNbToRemove,
        groupThreadId, groupId, uint3(32u, 16u, 1u), pxgGridDimX());
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage2(uint pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    pxgNpMarkKeepDropBuffWgsl(d.mRemoveIndices, d.mNbToRemove, d.mTempAccumulator,
        d.mNbPairs, groupThreadId, groupId, uint3(32u, 16u, 1u), pxgGridDimX());
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage3(uint pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    pxgNpScanKernel1of2Wgsl(d.mTempAccumulator, d.mNbPairs,
        d.mBlockSharedAccumulator, groupThreadId, groupId, uint3(32u, 16u, 1u), pxgGridDimX());
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage4(uint pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    pxgNpScanKernel2of2Wgsl(d.mTempAccumulator, d.mNbPairs,
        d.mBlockSharedAccumulator, groupThreadId, groupId, uint3(32u, 16u, 1u), pxgGridDimX());
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage1(PxgPairManagementData* pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgNpInitializeKeepDropBuffer(pairData->mTempAccumulator, pairData->mNbPairs, pairData->mNbToRemove,
        groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage2(PxgPairManagementData* pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgNpMarkKeepDropBuff(pairData->mRemoveIndices, pairData->mNbToRemove, pairData->mTempAccumulator,
        pairData->mNbPairs, groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage3(PxgPairManagementData* pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgNpScanKernel1of2(pairData->mTempAccumulator, pairData->mNbPairs,
        pairData->mBlockSharedAccumulator, groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage4(PxgPairManagementData* pairData,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgNpScanKernel2of2(pairData->mTempAccumulator, pairData->mNbPairs,
        pairData->mBlockSharedAccumulator, groupThreadId, groupId, groupDim, gridBlocks);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage5(uint pairData, uint copyManifold,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    const uint globalRunSumBuffer = d.mTempAccumulator;
    const uint totalSize = d.mNbPairs;
    const uint nbToSwap = pxgNpGetNbSwapsRequiredWgsl(globalRunSumBuffer, totalSize, d.mNbToRemove);
    const uint gridBlocks = pxgGridDimX();
    const uint blockStride = 512u / 16u;
    const uint startPair = (groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y + groupId.x * 512u) / 16u;

    for (uint i = startPair; i < nbToSwap; i += gridBlocks * blockStride)
    {
        uint srcIndex, dstIndex;
        pxgNpGetSwapIndicesWgsl(globalRunSumBuffer, totalSize, i, nbToSwap, dstIndex, srcIndex);

        if (dstIndex >= totalSize || srcIndex >= totalSize)
            continue;

        if ((groupThreadId.x & 15u) == 0u)
        {
            pxgArenaStUint4(d.mContactManagerInputData + dstIndex * 16u,
                pxgArenaLdUint4(d.mContactManagerInputData + srcIndex * 16u));

            const uint outDst = d.mContactManagerOutputData + dstIndex * 48u;
            const uint outSrc = d.mContactManagerOutputData + srcIndex * 48u;
            pxgArenaStUint4(outDst + 0u, pxgArenaLdUint4(outSrc + 0u));
            pxgArenaStUint4(outDst + 16u, pxgArenaLdUint4(outSrc + 16u));
            pxgArenaStUint4(outDst + 32u, pxgArenaLdUint4(outSrc + 32u));

            pxgArenaStUint2(d.mCpuContactManagerMapping + dstIndex * 8u,
                pxgArenaLdUint2(d.mCpuContactManagerMapping + srcIndex * 8u));
            pxgArenaStUint2(d.mShapeInteractions + dstIndex * 8u,
                pxgArenaLdUint2(d.mShapeInteractions + srcIndex * 8u));
            pxgArenaSetU(d.mRestDistances + dstIndex * 4u,
                pxgArenaU(d.mRestDistances + srcIndex * 4u));
            pxgArenaStUint2(d.mTorsionalData + dstIndex * 8u,
                pxgArenaLdUint2(d.mTorsionalData + srcIndex * 8u));
        }

        if (copyManifold != 0u)
        {
            const uint dst = d.mPersistentContactManagersLo + dstIndex * 256u;
            const uint src = d.mPersistentContactManagersLo + srcIndex * 256u;
            const uint lane16 = groupThreadId.x & 15u;
            pxgArenaStUint4(dst + lane16 * 16u, pxgArenaLdUint4(src + lane16 * 16u));
        }
    }
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage5_CvxTri(uint pairData, uint copyManifold,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const PxgPairManagementDataWgsl d = pxgArenaLdPairManagementDataWgsl(pairData);
    const uint globalRunSumBuffer = d.mTempAccumulator;
    const uint totalSize = d.mNbPairs;
    const uint nbToSwap = pxgNpGetNbSwapsRequiredWgsl(globalRunSumBuffer, totalSize, d.mNbToRemove);
    const uint gridBlocks = pxgGridDimX();
    const uint warpsPerBlock = 16u;
    const uint startWarp = groupThreadId.y + groupId.x * warpsPerBlock;

    for (uint i = startWarp; i < nbToSwap; i += gridBlocks * warpsPerBlock)
    {
        uint srcIndex, dstIndex;
        pxgNpGetSwapIndicesWgsl(globalRunSumBuffer, totalSize, i, nbToSwap, dstIndex, srcIndex);

        if (dstIndex >= totalSize || srcIndex >= totalSize)
            continue;

        if (groupThreadId.x == 0u)
        {
            pxgArenaStUint4(d.mContactManagerInputData + dstIndex * 16u,
                pxgArenaLdUint4(d.mContactManagerInputData + srcIndex * 16u));

            const uint outDst = d.mContactManagerOutputData + dstIndex * 48u;
            const uint outSrc = d.mContactManagerOutputData + srcIndex * 48u;
            pxgArenaStUint4(outDst + 0u, pxgArenaLdUint4(outSrc + 0u));
            pxgArenaStUint4(outDst + 16u, pxgArenaLdUint4(outSrc + 16u));
            pxgArenaStUint4(outDst + 32u, pxgArenaLdUint4(outSrc + 32u));

            pxgArenaStUint2(d.mCpuContactManagerMapping + dstIndex * 8u,
                pxgArenaLdUint2(d.mCpuContactManagerMapping + srcIndex * 8u));
            pxgArenaStUint2(d.mShapeInteractions + dstIndex * 8u,
                pxgArenaLdUint2(d.mShapeInteractions + srcIndex * 8u));
            pxgArenaSetU(d.mRestDistances + dstIndex * 4u,
                pxgArenaU(d.mRestDistances + srcIndex * 4u));
            pxgArenaStUint2(d.mTorsionalData + dstIndex * 8u,
                pxgArenaLdUint2(d.mTorsionalData + srcIndex * 8u));
        }

        if (copyManifold != 0u)
        {
            const uint dst = d.mPersistentContactManagersLo + dstIndex * 1216u;
            const uint src = d.mPersistentContactManagersLo + srcIndex * 1216u;
            for (uint j = groupThreadId.x; j < 76u; j += PXG_WARP_SIZE)
                pxgArenaStUint4(dst + j * 16u, pxgArenaLdUint4(src + j * 16u));
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage5(PxgPairManagementData* pairData, bool copyManifold,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    uint* globalRunSumBuffer = pairData->mTempAccumulator;
    const uint totalSize = pairData->mNbPairs;
    const uint nbToSwap = pxgNpGetNbSwapsRequired(globalRunSumBuffer, totalSize, pairData->mNbToRemove);
    PxgContactManagerInput* inputData = pairData->mContactManagerInputData;
    PxsContactManagerOutput* outputData = pairData->mContactManagerOutputData;
    PxgPersistentContactManifold* manifolds = (PxgPersistentContactManifold*)pairData->mPersistentContactManagers;
    uint64_t* cms = pairData->mCpuContactManagerMapping;
    uint64_t* sis = pairData->mShapeInteractions;
    float* rest = pairData->mRestDistances;
    PxsTorsionalFrictionData* torsional = pairData->mTorsionalData;

    for (uint i = (groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
             groupId.x * groupDim.x * groupDim.y) / 16u;
         i < nbToSwap; i += ((groupDim.x * groupDim.y * gridBlocks) / 16u))
    {
        uint srcIndex, dstIndex;
        pxgNpGetSwapIndices(globalRunSumBuffer, totalSize, i, nbToSwap, dstIndex, srcIndex);

        // Never move a pair from or to a slot outside this bucket.
        if (dstIndex >= totalSize || srcIndex >= totalSize)
            continue;

        if ((groupThreadId.x & 15u) == 0u)
        {
            inputData[dstIndex] = inputData[srcIndex];
            outputData[dstIndex] = outputData[srcIndex];
            cms[dstIndex] = cms[srcIndex];
            sis[dstIndex] = sis[srcIndex];
            rest[dstIndex] = rest[srcIndex];
            torsional[dstIndex] = torsional[srcIndex];
        }

        if (copyManifold)
        {
            float4* dst = (float4*)(&manifolds[dstIndex]);
            float4* src = (float4*)(&manifolds[srcIndex]);

            const uint nbFloat4 = 256u / 16u;

            for (uint idx = groupThreadId.x & 15u; idx < nbFloat4; idx += 16u)
                dst[idx] = src[idx];
        }
    }
}

[shader("compute")]
[numthreads(32, 16, 1)]
void removeContactManagers_Stage5_CvxTri(PxgPairManagementData* pairData, bool copyManifold,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    uint* globalRunSumBuffer = pairData->mTempAccumulator;
    const uint totalSize = pairData->mNbPairs;
    const uint nbToSwap = pxgNpGetNbSwapsRequired(globalRunSumBuffer, totalSize, pairData->mNbToRemove);
    PxgContactManagerInput* inputData = pairData->mContactManagerInputData;
    PxsContactManagerOutput* outputData = pairData->mContactManagerOutputData;
    PxgPersistentContactMultiManifold* manifolds = (PxgPersistentContactMultiManifold*)pairData->mPersistentContactManagers;
    uint64_t* cms = pairData->mCpuContactManagerMapping;
    uint64_t* sis = pairData->mShapeInteractions;
    float* rest = pairData->mRestDistances;
    PxsTorsionalFrictionData* torsional = pairData->mTorsionalData;

    for (uint i = (groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
             groupId.x * groupDim.x * groupDim.y) / PXG_WARP_SIZE;
         i < nbToSwap; i += ((groupDim.x * groupDim.y * gridBlocks) / PXG_WARP_SIZE))
    {
        uint srcIndex, dstIndex;
        pxgNpGetSwapIndices(globalRunSumBuffer, totalSize, i, nbToSwap, dstIndex, srcIndex);

        // Never move a pair from or to a slot outside this bucket.
        if (dstIndex >= totalSize || srcIndex >= totalSize)
            continue;

        if (groupThreadId.x == 0u)
        {
            inputData[dstIndex] = inputData[srcIndex];
            outputData[dstIndex] = outputData[srcIndex];
            cms[dstIndex] = cms[srcIndex];
            sis[dstIndex] = sis[srcIndex];
            rest[dstIndex] = rest[srcIndex];
            torsional[dstIndex] = torsional[srcIndex];
        }

        if (copyManifold)
        {
            float4* dst = (float4*)(&manifolds[dstIndex]);
            float4* src = (float4*)(&manifolds[srcIndex]);

            for (uint j = groupThreadId.x; j < 1216u / 16u; j += PXG_WARP_SIZE)
            {
                dst[j] = src[j];
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void initializeManifolds(uint destination, uint source, uint dataSize, uint nbTimesToReplicate,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint groupDimX = 512u;
    const uint gridBlocks = pxgGridDimX();

    const uint nbThreadsPerElement = dataSize / 16u;
    const uint nbPerBlock = groupDimX / nbThreadsPerElement;
    const uint MaxThreadIdx = nbPerBlock * nbThreadsPerElement;

    const uint nbBlocksRequired = (nbTimesToReplicate + nbPerBlock - 1u) / nbPerBlock;

    if (groupThreadId.x < nbThreadsPerElement)
    {
        const float4 value = pxgArenaLdFloat4(source + groupThreadId.x * 16u);
        pxgNpInitializeManifoldsSourceData[groupThreadId.x] = value.x;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + nbThreadsPerElement] = value.y;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + 2u * nbThreadsPerElement] = value.z;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + 3u * nbThreadsPerElement] = value.w;
    }

    const uint threadReadIdx = groupThreadId.x % nbThreadsPerElement;

    GroupMemoryBarrierWithGroupSync();

    for (uint a = groupId.x; a < nbBlocksRequired; a += gridBlocks)
    {
        const uint startBlockIdx = nbPerBlock * a;

        const uint idx = startBlockIdx + groupThreadId.x / nbThreadsPerElement;

        if (groupThreadId.x < MaxThreadIdx && idx < nbTimesToReplicate)
        {
            pxgArenaStFloat4(destination + (startBlockIdx * nbThreadsPerElement + groupThreadId.x) * 16u,
                float4(
                    pxgNpInitializeManifoldsSourceData[threadReadIdx],
                    pxgNpInitializeManifoldsSourceData[threadReadIdx + nbThreadsPerElement],
                    pxgNpInitializeManifoldsSourceData[threadReadIdx + 2u * nbThreadsPerElement],
                    pxgNpInitializeManifoldsSourceData[threadReadIdx + 3u * nbThreadsPerElement]));
        }
    }
}
#else
[shader("compute")]
[numthreads(512, 1, 1)]
void initializeManifolds(float4* destination, float4* source, uint dataSize, uint nbTimesToReplicate,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint MaxStructureSize = 4096u;

    const uint nbThreadsPerElement = dataSize / 16u;
    const uint nbPerBlock = groupDim.x / nbThreadsPerElement;
    const uint MaxThreadIdx = nbPerBlock * nbThreadsPerElement;

    const uint nbBlocksRequired = (nbTimesToReplicate + nbPerBlock - 1u) / nbPerBlock;

    if (groupThreadId.x < nbThreadsPerElement)
    {
        const float4 value = source[groupThreadId.x];
        pxgNpInitializeManifoldsSourceData[groupThreadId.x] = value.x;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + nbThreadsPerElement] = value.y;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + 2u * nbThreadsPerElement] = value.z;
        pxgNpInitializeManifoldsSourceData[groupThreadId.x + 3u * nbThreadsPerElement] = value.w;
    }

    const uint threadReadIdx = groupThreadId.x % nbThreadsPerElement;

    GroupMemoryBarrierWithGroupSync();

    for (uint a = groupId.x; a < nbBlocksRequired; a += gridBlocks)
    {
        const uint startBlockIdx = nbPerBlock * a;
        float4* startPtr = destination + startBlockIdx * nbThreadsPerElement;

        const uint idx = startBlockIdx + groupThreadId.x / nbThreadsPerElement;

        if (groupThreadId.x < MaxThreadIdx && idx < nbTimesToReplicate)
        {
            startPtr[groupThreadId.x] = float4(
                pxgNpInitializeManifoldsSourceData[threadReadIdx],
                pxgNpInitializeManifoldsSourceData[threadReadIdx + nbThreadsPerElement],
                pxgNpInitializeManifoldsSourceData[threadReadIdx + 2u * nbThreadsPerElement],
                pxgNpInitializeManifoldsSourceData[threadReadIdx + 3u * nbThreadsPerElement]);
        }
    }
}
#endif

#endif
