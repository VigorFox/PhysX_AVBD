// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/compressOutputContacts.cu (3 kernels).
//
// ABI deltas: `compressContactStage1/2` read blockDim.x and gridDim.x; Slang
// has no grid-dimension builtin, so both take the group dimensions and the
// block count explicitly.

#ifndef PXG_NP_COMPRESS_SLANG_H
#define PXG_NP_COMPRESS_SLANG_H

#include "pxg_np_reduction.slang"

groupshared uint pxgNpCompressWarpAccum[8];
groupshared uint pxgNpCompressBlockHistogram[32];
groupshared uint pxgNpCompressAccum;

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void compressContactStage1(uint outputData, uint numTotalPairs, uint gBlockNumPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint warpPerBlock = PXG_NP_COMPRESS_CONTACT_BLOCK / PXG_WARP_SIZE;
    const uint block_size = PXG_NP_COMPRESS_CONTACT_GRID;
    const uint groupDimX = PXG_NP_COMPRESS_CONTACT_BLOCK;

    const uint totalBlockRequired = (numTotalPairs + (groupDimX - 1u)) / groupDimX;
    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (idx == 0u)
    {
        pxgNpCompressAccum = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * groupDimX + idx + numIterationPerBlock * groupId.x * groupDimX;

        uint nbContacts = 0u;
        if (workIndex < numTotalPairs)
        {
            // nbContacts in x64 PxsContactManagerOutput (48 B) is uint16_t at byte offset 36.
            nbContacts = pxgArenaLdU16(outputData + workIndex * 48u + 36u);
        }

        const uint contactAccum = countbits(pxgBallot(nbContacts != 0u));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgNpCompressWarpAccum[warpIndex] = contactAccum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < warpPerBlock; ++w)
                sum += pxgNpCompressWarpAccum[w];
            pxgNpCompressAccum = pxgNpCompressAccum + sum;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (idx == 0u)
    {
        pxgArenaSetU(gBlockNumPairs + groupId.x * 4u, pxgNpCompressAccum);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void compressContactStage1(PxsContactManagerOutput* outputData, uint numTotalPairs, uint* gBlockNumPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpPerBlock = PXG_NP_COMPRESS_CONTACT_BLOCK / PXG_WARP_SIZE;

    const uint block_size = PXG_NP_COMPRESS_CONTACT_GRID;

    const uint totalBlockRequired = (numTotalPairs + (groupDim.x - 1u)) / groupDim.x;

    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;

    const uint idx = groupThreadId.x;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (idx == (PXG_WARP_SIZE - 1u))
    {
        pxgNpCompressAccum = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * groupDim.x + idx + numIterationPerBlock * groupId.x * groupDim.x;

        uint nbContacts = 0u;

        if (workIndex < numTotalPairs)
        {
            nbContacts = uint(outputData[workIndex].nbContacts);
        }

        const uint contactAccum = countbits(pxgBallot(nbContacts != 0u));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgNpCompressWarpAccum[warpIndex] = contactAccum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < warpPerBlock)
        {
            const uint value = pxgNpCompressWarpAccum[idx];

            const uint res = pxgNpWarpReductionU32(value);

            if (idx == (warpPerBlock - 1u))
            {
                pxgNpCompressAccum = pxgNpCompressAccum + res;
            }
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (idx == (warpPerBlock - 1u))
    {
        gBlockNumPairs[groupId.x] = pxgNpCompressAccum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void compressContactStage2(uint inputData,
    uint outputData,
    uint numTotalPairs,
    uint shapeToRigidRemapTable,
    uint transformCacheIdToActorTable,
    uint gBlockNumPairs,
    uint2 cpuCompressedPatchesBase,
    uint2 cpuCompressedContactsBase,
    uint2 cpuForceBufferBase,
    uint gpuCompressedPatchesBase,
    uint gpuCompressedContactsBase,
    uint gpuForceBufferBase,
    uint gpuFrictionPatchesBase,
    uint numPairs,
    uint outputPatchs,
    uint maxOutputPatches,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint warpPerBlock = PXG_NP_COMPRESS_CONTACT_BLOCK / PXG_WARP_SIZE;
    const uint block_size = PXG_NP_COMPRESS_CONTACT_GRID;
    const uint groupDimX = PXG_NP_COMPRESS_CONTACT_BLOCK;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (idx == 0u)
    {
        pxgNpCompressAccum = 0u;
        uint sum = 0u;
        for (uint b = 0u; b < block_size; ++b)
        {
            const uint blockNumPairs = pxgArenaU(gBlockNumPairs + b * 4u);
            pxgNpCompressBlockHistogram[b] = sum;
            sum += blockNumPairs;
        }
        pxgArenaSetU(numPairs, sum);
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numTotalPairs + (groupDimX - 1u)) / groupDimX;
    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;
    const uint blockStartIndex = pxgNpCompressBlockHistogram[groupId.x];

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * groupDimX + idx + numIterationPerBlock * groupId.x * groupDimX;

        uint nbContacts = 0u;
        if (workIndex < numTotalPairs)
        {
            nbContacts = pxgArenaLdU16(outputData + workIndex * 48u + 36u);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint contactMask = pxgBallot(nbContacts != 0u);
        const uint contactAccum = countbits(contactMask);
        const uint offset = countbits(contactMask & threadMask);
        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgNpCompressWarpAccum[warpIndex] = contactAccum;
        }

        const uint prevAccum = pxgNpCompressAccum;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < warpPerBlock; ++w)
            {
                const uint cur = pxgNpCompressWarpAccum[w];
                pxgNpCompressWarpAccum[w] = sum;
                sum += cur;
            }
            pxgNpCompressAccum = pxgNpCompressAccum + sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (nbContacts > 0u)
        {
            const uint inAddr = inputData + workIndex * 16u;
            const uint transformCacheRef0 = pxgArenaU(inAddr + 8u);
            const uint transformCacheRef1 = pxgArenaU(inAddr + 12u);

            const PxsContactManagerOutputWgsl cmOutput =
                pxgArenaLdContactManagerOutputWgsl(outputData + workIndex * 48u);
            const uint index = offset + prevAccum + pxgNpCompressWarpAccum[warpIndex] + blockStartIndex;

            if (index < maxOutputPatches)
            {
                const bool hasPatches = (cmOutput.contactPatches.x != 0u) || (cmOutput.contactPatches.y != 0u);
                const bool hasPoints = (cmOutput.contactPoints.x != 0u) || (cmOutput.contactPoints.y != 0u);
                const bool hasForces = (cmOutput.contactForces.x != 0u) || (cmOutput.contactForces.y != 0u);
                const uint patchStartIndex = hasPatches
                    ? (cmOutput.contactPatches.x - cpuCompressedPatchesBase.x) : 0u;
                const uint contactIndex = hasPoints
                    ? (cmOutput.contactPoints.x - cpuCompressedContactsBase.x) : 0u;
                uint forceIndex = 0xFFFFFFFFu;
                if (hasForces)
                    forceIndex = (cmOutput.contactForces.x - cpuForceBufferBase.x) / 4u;

                const uint outAddr = outputPatchs + index * 80u;
                const uint kTagHi = 0x57000000u;

                const uint gpPatch = gpuCompressedPatchesBase + patchStartIndex;
                const uint gpPoint = gpuCompressedContactsBase + contactIndex;
                const uint gpForce = forceIndex != 0xFFFFFFFFu
                    ? (gpuForceBufferBase + forceIndex * 4u) : 0u;
                const uint gpFric = gpuFrictionPatchesBase != 0u
                    ? (gpuFrictionPatchesBase + (patchStartIndex / 64u) * 52u) : 0u;

                pxgArenaStUint2(outAddr + 0u, uint2(gpPatch, gpPatch != 0u ? kTagHi : 0u));
                pxgArenaStUint2(outAddr + 8u, uint2(gpPoint, gpPoint != 0u ? kTagHi : 0u));
                pxgArenaStUint2(outAddr + 16u, uint2(gpForce, gpForce != 0u ? kTagHi : 0u));
                pxgArenaStUint2(outAddr + 24u, uint2(gpFric, gpFric != 0u ? kTagHi : 0u));

                pxgArenaSetU(outAddr + 32u, transformCacheRef0);
                pxgArenaSetU(outAddr + 36u, transformCacheRef1);
                pxgArenaStUint2(outAddr + 40u, pxgArenaLdUint2(shapeToRigidRemapTable + transformCacheRef0 * 8u));
                pxgArenaStUint2(outAddr + 48u, pxgArenaLdUint2(shapeToRigidRemapTable + transformCacheRef1 * 8u));
                pxgArenaStUint2(outAddr + 56u, pxgArenaLdUint2(transformCacheIdToActorTable + transformCacheRef0 * 8u));
                pxgArenaStUint2(outAddr + 64u, pxgArenaLdUint2(transformCacheIdToActorTable + transformCacheRef1 * 8u));
                pxgArenaSetU(outAddr + 72u,
                    (cmOutput.nbContacts & 0xFFFFu) | ((cmOutput.nbPatches & 0xFFFFu) << 16u));
                pxgArenaSetU(outAddr + 76u, 0u);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateFrictionPatches(
    uint pairCount,
    uint2 startContactPatches,
    uint2 startFrictionPatches,
    uint outputs,
    uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint threadIndex = dispatchThreadId.x;

    if (threadIndex < pairCount)
    {
        const uint outAddr = outputs + threadIndex * 48u;
        const uint2 cp = pxgArenaLdUint2(outAddr + 0u);
        const bool hasCp = (cp.x != 0u) || (cp.y != 0u);
        const uint fricOff = ((cp.x - startContactPatches.x) / 64u) * 52u;
        pxgArenaStUint2(outAddr + 24u, hasCp ? pxgAddU64(startFrictionPatches, fricOff) : uint2(0u, 0u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void compressContactStage2(PxgContactManagerInput* inputData,
    PxsContactManagerOutput* outputData,
    uint numTotalPairs,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint64_t* transformCacheIdToActorTable,
    uint* gBlockNumPairs,
    uint8_t* cpuCompressedPatchesBase,
    uint8_t* cpuCompressedContactsBase,
    float* cpuForceBufferBase,
    uint8_t* gpuCompressedPatchesBase,
    uint8_t* gpuCompressedContactsBase,
    float* gpuForceBufferBase,
    uint8_t* gpuFrictionPatchesBase,
    uint* numPairs,
    PxGpuContactPair* outputPatchs,
    uint maxOutputPatches,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpPerBlock = PXG_NP_COMPRESS_CONTACT_BLOCK / PXG_WARP_SIZE;
    const uint block_size = PXG_NP_COMPRESS_CONTACT_GRID;

    const uint idx = groupThreadId.x;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (idx == (PXG_WARP_SIZE - 1u))
    {
        pxgNpCompressAccum = 0u;
    }

    if (warpIndex == 0u && threadIndexInWarp < block_size)
    {
        const uint blockNumPairs = gBlockNumPairs[threadIndexInWarp];

        const uint result = pxgNpWarpScanExclusiveU32(blockNumPairs) + blockNumPairs;
        pxgNpCompressBlockHistogram[threadIndexInWarp] = result - blockNumPairs;

        if (threadIndexInWarp == block_size - 1u)
        {
            (*numPairs) = result;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numTotalPairs + (groupDim.x - 1u)) / groupDim.x;

    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;

    const uint blockStartIndex = pxgNpCompressBlockHistogram[groupId.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * groupDim.x + idx + numIterationPerBlock * groupId.x * groupDim.x;

        uint nbContacts = 0u;

        if (workIndex < numTotalPairs)
        {
            nbContacts = uint(outputData[workIndex].nbContacts);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint contactMask = pxgBallot(nbContacts != 0u);
        const uint contactAccum = countbits(contactMask);
        const uint offset = countbits(contactMask & threadMask);
        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgNpCompressWarpAccum[warpIndex] = contactAccum;
        }

        const uint prevAccum = pxgNpCompressAccum;

        GroupMemoryBarrierWithGroupSync();

        if (idx < warpPerBlock)
        {
            const uint value = pxgNpCompressWarpAccum[idx];

            const uint res = pxgNpWarpScanExclusiveU32(value) + value;

            pxgNpCompressWarpAccum[idx] = res - value;

            if (idx == warpPerBlock - 1u)
            {
                pxgNpCompressAccum = pxgNpCompressAccum + res;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (nbContacts > 0u)
        {
            const PxgContactManagerInput cmInput = inputData[workIndex];
            const PxsContactManagerOutput cmOutput = outputData[workIndex];
            const uint index = offset + prevAccum + pxgNpCompressWarpAccum[warpIndex] + blockStartIndex;

            if (index < maxOutputPatches)
            {
                const uint patchStartIndex = pxgPtrDiffU8(cmOutput.contactPatches, cpuCompressedPatchesBase);
                const uint contactIndex = pxgPtrDiffU8(cmOutput.contactPoints, cpuCompressedContactsBase);
                uint forceIndex = 0xFFFFFFFFu;
                if (cmOutput.contactForces != (float*)0)
                    forceIndex = pxgPtrDiffF32(cmOutput.contactForces, cpuForceBufferBase);

                PxGpuContactPair* contact = &outputPatchs[index];

                const uint transformCacheRef0 = cmInput.transformCacheRef0;
                const uint transformCacheRef1 = cmInput.transformCacheRef1;
                contact->transformCacheRef0 = transformCacheRef0;
                contact->transformCacheRef1 = transformCacheRef1;
                contact->nodeIndex0 = shapeToRigidRemapTable[transformCacheRef0];
                contact->nodeIndex1 = shapeToRigidRemapTable[transformCacheRef1];
                // The reference offsets the base pointer by a PxU32; the
                // 0xFFFFFFFF sentinel must stay an unsigned 64-bit offset.
                contact->contactForces = gpuForceBufferBase + (uint64_t)forceIndex;
                contact->frictionPatches = gpuFrictionPatchesBase != (uint8_t*)0
                    ? (gpuFrictionPatchesBase + patchStartIndex / 64u * 52u) : (uint8_t*)0;
                contact->contactPatches = gpuCompressedPatchesBase + patchStartIndex;
                contact->contactPoints = gpuCompressedContactsBase + contactIndex;
                contact->nbPatches = cmOutput.nbPatches;
                contact->nbContacts = cmOutput.nbContacts;
                contact->actor0 = transformCacheIdToActorTable[transformCacheRef0];
                contact->actor1 = transformCacheIdToActorTable[transformCacheRef1];
            }
        }
    }
}

// update frictionPatches CPU pointers from contactPatches CPU pointers
[shader("compute")]
[numthreads(256, 1, 1)]
void updateFrictionPatches(
    uint pairCount,
    uint8_t* startContactPatches,
    uint8_t* startFrictionPatches,
    PxsContactManagerOutput* outputs,
    uint3 dispatchThreadId : SV_DispatchThreadID)
{
    const uint threadIndex = dispatchThreadId.x;

    if (threadIndex < pairCount)
    {
        PxsContactManagerOutput* output = &outputs[threadIndex];
        output->frictionPatches = startFrictionPatches +
            pxgPtrDiffU8(output->contactPatches, startContactPatches) * 52u / 64u;
    }
}
#endif

#endif
