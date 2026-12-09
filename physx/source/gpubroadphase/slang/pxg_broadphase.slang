// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpubroadphase/src/CUDA/broadphase.cu and aggregate.cu.
//
// Entry names and parameter order match the reference kernels. The only ABI
// deltas are the explicit grid dimensions (Slang exposes no gridDim builtin)
// and the thread/group indices, which arrive as system-value semantics.
//
// Mapping notes:
//   threadIdx.x + blockDim.x * blockIdx.x  -> SV_DispatchThreadID.x
//   blockIdx.y                             -> SV_GroupID.y
//   blockDim.x * gridDim.x (stride)        -> PXG_BP_*_BLOCK * gridBlocks
//   __shared__                             -> file-scope groupshared
//   __syncthreads()                        -> GroupMemoryBarrierWithGroupSync()
//   __syncwarp()                           -> AllMemoryBarrierWithWaveSync() (fence only)
//   __ballot_sync / __popc                 -> pxgBallot / countbits
//   __shfl_sync / __shfl_up_sync / xor     -> pxgShfl / pxgShflUp / pxgShflXor
//   atomicAdd / atomicOr / atomicAnd       -> InterlockedAdd / Or / And
//   reinterpret_cast                       -> C-style casts
//   assert / printf                        -> dropped (debug-only in the reference)

#ifndef PXG_BROADPHASE_SLANG_H
#define PXG_BROADPHASE_SLANG_H

#include "pxg_broadphase_runtime.slang"

static const uint PXG_BP_BLOCK_SIZE = 32u;
static const uint PXG_BP_AXIS_X = 0u;
static const uint PXG_BP_AXIS_Y = 1u;
static const uint PXG_BP_AXIS_Z = 2u;
static const uint PXG_BP_REGION_SIZE_PER_AXIS = 4u;
static const uint PXG_BP_TOTAL_REGION_SIZE = 64u;
static const uint PXG_BP_WARP_PERBLOCK_SIZE_16 = 16u;

// PT: shared objects (like ground planes) get bounds covering the entire
// space. encodeFloat(-PX_MAX_BOUNDS_EXTENTS) & ~1 and
// (encodeFloat(PX_MAX_BOUNDS_EXTENTS) & ~1) | 1.
static const uint PXG_BP_ENCODED_MIN_EXTENT = 0x01800000u;
static const uint PXG_BP_ENCODED_MAX_EXTENT = 0xfe7fffffu;

// sizeof(PxgAggregate) on a 64-bit host; the ABI gate pins this.
static const uint PXG_BP_SIZEOF_AGGREGATE = 136u;

// ---------------------------------------------------------------------------
// Shared scratch. Slang groupshared arrays are file scope, so every device
// routine owns a distinct buffer.

groupshared uint pxgBpFpWarpEndPtsAccum[8];
groupshared uint pxgBpFpAccumStart;
groupshared uint pxgBpFpAccumEnd;
groupshared uint pxgBpFpAccumEnd2;

groupshared uint pxgBpSpBlockEndPtHistogram[32];
groupshared uint pxgBpSpBlockTotalEndPtHistogram[32];
groupshared uint pxgBpSpBlockStartPtHistogram[32];
groupshared uint pxgBpSpBlockAccum[2];

groupshared uint pxgBpHistogram[256];
groupshared uint pxgBpHistogramWarpAccumulator[8];
groupshared uint pxgBpHistogramBlockAccumulator;

groupshared uint pxgBpOutputHistogramBlockAccum[32];

groupshared uint pxgBpActiveStartHistogram[512];
groupshared uint pxgBpActiveStartWarpAccumulator[16];
groupshared uint pxgBpActiveBlockAccumulator;
groupshared uint pxgBpStartBlockAccumulator;

groupshared uint64_t pxgBpOverlapPairCount[256];
groupshared uint64_t pxgBpOverlapPairWarpCount[8];
groupshared uint64_t pxgBpOverlapAccum;

// WGSL has no 64-bit integers. The overlap-check counts are bounded by the
// arena's 32-bit byte address space, so the 32-bit mirrors are exact.
#if PXG_WGSL
groupshared uint pxgBpOverlapPairWarpCountWgsl[8];
groupshared uint pxgBpOverlapAccumWgsl;
groupshared uint pxgBpOverlapAxisAccumWgsl[32];
#endif

groupshared uint64_t pxgBpOverlapAxisAccum[32];

groupshared uint pxgBpIncSapFoundLostAccumulator[2 * 256];
groupshared uint pxgBpIncSapFoundAccum[2 * 8];
groupshared uint pxgBpIncSapBaseWriteIndex[2];

groupshared uint pxgBpFoundPairsCount[256];
groupshared uint pxgBpFoundPairsWarpCount[8];
groupshared uint pxgBpFoundStartIndex;

groupshared uint pxgBpIncCmpComparisons0[256];
groupshared uint pxgBpIncCmpComparisons1[256];
groupshared uint pxgBpIncCmpComparisons2[256];
groupshared uint pxgBpIncCmpBlockAccum0[8];
groupshared uint pxgBpIncCmpBlockAccum1[8];
groupshared uint pxgBpIncCmpBlockAccum2[8];
groupshared uint pxgBpIncCmpAccum0;
groupshared uint pxgBpIncCmpAccum1;
groupshared uint pxgBpIncCmpAccum2;

groupshared uint pxgBpIncCmp2BlockAccum0[32];
groupshared uint pxgBpIncCmp2BlockAccum1[32];
groupshared uint pxgBpIncCmp2BlockAccum2[32];

groupshared uint pxgBpReportWarpAccum[8];
groupshared uint pxgBpReportAccum;
groupshared uint pxgBpReportBlockHistogram[32];

// ---------------------------------------------------------------------------
// broadphase.cu helpers

bool pxgBpFiltering(uint groupId, uint otherGroupId, uint envId, uint otherEnvId)
{
    // Group IDs filter shapes of the same actor; environment IDs filter
    // RL-style scenes. An invalid environment ID collides with everything.
    return (groupId != otherGroupId) &&
        ((envId == otherEnvId) || (envId == PXG_MAX_U32) || (otherEnvId == PXG_MAX_U32));
}

uint pxgBpEncodeFloat(float f)
{
    const uint i = asuint(f);
    return (i & 0x80000000u) != 0u ? ~i : (i | 0x80000000u);
}

void pxgBpClearHandles(uint handle, PxgSapBox1D* boxSapBox1D, uint* boxHandle)
{
    const PxgSapBox1D sapBox = boxSapBox1D[handle];
    const uint minIndex = sapBox.mMinMax[0];
    const uint maxIndex = sapBox.mMinMax[1];

    boxHandle[minIndex] = pxgBpMarkDeleted(boxHandle[minIndex]);
    boxHandle[maxIndex] = pxgBpMarkDeleted(boxHandle[maxIndex]);
}

void pxgBpClearPairs(uint handle, PxgSapBox1D* boxSapBox1D, uint* boxProjection)
{
    PxgSapBox1D sapBox = boxSapBox1D[handle];
    const uint minIndex = sapBox.mMinMax[0];
    const uint maxIndex = sapBox.mMinMax[1];

    boxProjection[minIndex] = PXG_BP_INVALID_PROJECTION;
    boxProjection[maxIndex] = PXG_BP_INVALID_PROJECTION;

    sapBox.mMinMax[0] = PXG_BP_INVALID_SAP_BOX;
    sapBox.mMinMax[1] = PXG_BP_INVALID_SAP_BOX;
    boxSapBox1D[handle] = sapBox;
}

bool pxgBpIsSeparatedBeforeAxis(uint axis, PxgIntegerAABB aabb0, PxgIntegerAABB aabb1)
{
    if (axis == 2u)
    {
        if (!aabb0.intersects1D(aabb1, 1u))
            return true;
        if (!aabb0.intersects1D(aabb1, 0u))
            return true;
        return false;
    }
    if (axis == 1u)
    {
        if (!aabb0.intersects1D(aabb1, 0u))
            return true;
        return false;
    }
    return false;
}

void pxgBpUpdatePair(uint handle, uint otherHandle, PxgBroadPhasePair* report, uint index)
{
    report[index] = pxgBroadPhasePair(handle, otherHandle);
}

#if PXG_WGSL
void pxgBpUpdatePairWgsl(uint handle, uint otherHandle, uint report, uint index)
{
    pxgArenaStBroadPhasePair(report + index * PXG_BP_PAIR_STRIDE, pxgBroadPhasePair(handle, otherHandle));
}

// WGSL has no 64-bit integers. The overlap-check prefix sums are bounded by the
// arena's 32-bit byte address space (8 bytes per entry), so the low word is
// exact for every scene the arena can address.
uint pxgBpBinarySearchPrefixWgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = pxgArenaU(data + pos * 8u);
        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }
    return left != 0u ? left - 1u : 0u;
}
#endif

// ---------------------------------------------------------------------------
// Kernels: broadphase.cu

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void translateAABBsLaunch(uint inArray, uint outArray, uint contactDistances,
    uint envIds, uint boxesCapacity, uint nbBitsShiftX, uint nbBitsShiftY,
    uint nbBitsShiftZ, uint nbBitsEnvIDX, uint nbBitsEnvIDY, uint nbBitsEnvIDZ,
    uint3 tid : SV_DispatchThreadID)
{
    // Translate the bounds from float to PxgIntegerAABB, using 8 threads per AABB.
    const uint globalThreadIndex = tid.x;
    const uint boxIndex = globalThreadIndex >> 3;

    if (boxIndex < boxesCapacity)
    {
        const uint shifts[6] = { nbBitsShiftX, nbBitsShiftY, nbBitsShiftZ,
            nbBitsShiftX, nbBitsShiftY, nbBitsShiftZ };
        const uint envIdShifts[6] = { nbBitsEnvIDX, nbBitsEnvIDY, nbBitsEnvIDZ,
            nbBitsEnvIDX, nbBitsEnvIDY, nbBitsEnvIDZ };

        const float contactDistance = pxgArenaF(contactDistances + boxIndex * 4u);
        const uint a = tid.x & 7u;
        if (a < 6u)
        {
            // Read the input coordinate that needs translating: min (a<3) or max (a>=3).
            const float inVal = pxgArenaF(inArray + boxIndex * 24u + a * 4u);

            // mask = 0 for min, mask = 1 for max.
            const uint mask = a < 3u ? 0u : 1u;
            const float projection = a < 3u ? inVal - contactDistance : inVal + contactDistance;

            const uint shift = shifts[a];
            const uint envIdShift = envIdShifts[a];

            const uint b = (pxgBpEncodeFloat(projection) >> shift) & (~1u);
            uint outVal = b | mask;

            if (envIds != 0u && envIdShift != 0u)
            {
                const uint envId = pxgArenaU(envIds + boxIndex * 4u);
                if (envId != PXG_MAX_U32)
                    outVal |= envId << (32u - envIdShift);
                else
                    outVal = mask != 0u ? PXG_BP_ENCODED_MAX_EXTENT : PXG_BP_ENCODED_MIN_EXTENT;
            }

            pxgArenaSetU(outArray + boxIndex * 24u + a * 4u, outVal);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void translateAABBsLaunch(PxgBounds3* inArray, PxgIntegerAABB* outArray, float* contactDistances,
    uint* envIds, uint boxesCapacity, uint8_t nbBitsShiftX, uint8_t nbBitsShiftY,
    uint8_t nbBitsShiftZ, uint8_t nbBitsEnvIDX, uint8_t nbBitsEnvIDY, uint8_t nbBitsEnvIDZ,
    uint3 tid : SV_DispatchThreadID)
{
    // Translate the bounds from float to PxgIntegerAABB, using 8 threads per AABB.
    const uint globalThreadIndex = tid.x;
    const uint boxIndex = globalThreadIndex >> 3;

    if (boxIndex < boxesCapacity)
    {
        const uint shifts[6] = { uint(nbBitsShiftX), uint(nbBitsShiftY), uint(nbBitsShiftZ),
            uint(nbBitsShiftX), uint(nbBitsShiftY), uint(nbBitsShiftZ) };
        const uint envIdShifts[6] = { uint(nbBitsEnvIDX), uint(nbBitsEnvIDY), uint(nbBitsEnvIDZ),
            uint(nbBitsEnvIDX), uint(nbBitsEnvIDY), uint(nbBitsEnvIDZ) };

        const float contactDistance = contactDistances[boxIndex];
        const uint a = tid.x & 7u;
        if (a < 6u)
        {
            // Read the input coordinate that needs translating: min (a<3) or max (a>=3).
            const float inVal = ((float*)(inArray + boxIndex))[a];

            // mask = 0 for min, mask = 1 for max.
            const uint mask = a < 3u ? 0u : 1u;
            const float projection = a < 3u ? inVal - contactDistance : inVal + contactDistance;

            const uint shift = shifts[a];
            const uint envIdShift = envIdShifts[a];

            const uint b = (pxgBpEncodeFloat(projection) >> shift) & (~1u);
            uint outVal = b | mask;

            if (envIds != nullptr && envIdShift != 0u)
            {
                const uint envId = envIds[boxIndex];
                if (envId != PXG_MAX_U32)
                    outVal |= envId << (32u - envIdShift);
                else
                    outVal = mask != 0u ? PXG_BP_ENCODED_MAX_EXTENT : PXG_BP_ENCODED_MIN_EXTENT;
            }

            outArray[boxIndex].mMinMax[a] = outVal;
        }
    }
}
#endif

#if PXG_WGSL
void pxgBpClearHandlesWgsl(uint handle, uint boxSapBox1D, uint boxHandle)
{
    const PxgSapBox1D sapBox = pxgArenaLdSapBox1D(boxSapBox1D + handle * PXG_BP_SAPBOX_STRIDE);
    const uint minIndex = sapBox.mMinMax[0];
    const uint maxIndex = sapBox.mMinMax[1];

    pxgArenaSetU(boxHandle + minIndex * 4u, pxgBpMarkDeleted(pxgArenaU(boxHandle + minIndex * 4u)));
    pxgArenaSetU(boxHandle + maxIndex * 4u, pxgBpMarkDeleted(pxgArenaU(boxHandle + maxIndex * 4u)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void markRemovedPairsLaunch(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numRemovedHandleSize = b.numRemovedHandles;

    // Mark this in the previous frame's handles. Then, after sorting, we use the
    // ranks to create the current sorted handle list from the previous handle list.
    const uint boxHandleX = b.boxHandles[1][0];
    const uint boxHandleY = b.boxHandles[1][1];
    const uint boxHandleZ = b.boxHandles[1][2];

    const uint boxSapBox1DX = b.boxSapBox1D[0];
    const uint boxSapBox1DY = b.boxSapBox1D[1];
    const uint boxSapBox1DZ = b.boxSapBox1D[2];

    const uint bounds = b.oldIntegerBounds;

    const uint removedHandles = b.updateData_removedHandles;

    PxgIntegerAABB empty;
    empty.mMinMax[0] = 0xff7fffffu;
    empty.mMinMax[1] = 0xff7fffffu;
    empty.mMinMax[2] = 0xff7fffffu;
    empty.mMinMax[3] = 0x00800000u;
    empty.mMinMax[4] = 0x00800000u;
    empty.mMinMax[5] = 0x00800000u;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numRemovedHandleSize; i += stride)
    {
        const uint handle = pxgArenaU(removedHandles + i * 4u);
        pxgBpClearHandlesWgsl(handle, boxSapBox1DX, boxHandleX);
        pxgBpClearHandlesWgsl(handle, boxSapBox1DY, boxHandleY);
        pxgBpClearHandlesWgsl(handle, boxSapBox1DZ, boxHandleZ);

        pxgArenaStIntegerAABB(bounds + handle * PXG_BP_AABB_STRIDE, empty);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void markRemovedPairsLaunch(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numRemovedHandleSize = bpDesc->numRemovedHandles;

    // Mark this in the previous frame's handles. Then, after sorting, we use the
    // ranks to create the current sorted handle list from the previous handle list.
    uint* boxHandleX = bpDesc->boxHandles[1][0];
    uint* boxHandleY = bpDesc->boxHandles[1][1];
    uint* boxHandleZ = bpDesc->boxHandles[1][2];

    PxgSapBox1D* boxSapBox1DX = bpDesc->boxSapBox1D[0];
    PxgSapBox1D* boxSapBox1DY = bpDesc->boxSapBox1D[1];
    PxgSapBox1D* boxSapBox1DZ = bpDesc->boxSapBox1D[2];

    PxgIntegerAABB* bounds = bpDesc->oldIntegerBounds;

    uint* removedHandles = bpDesc->updateData_removedHandles;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numRemovedHandleSize; i += stride)
    {
        const uint handle = removedHandles[i];
        pxgBpClearHandles(handle, boxSapBox1DX, boxHandleX);
        pxgBpClearHandles(handle, boxSapBox1DY, boxHandleY);
        pxgBpClearHandles(handle, boxSapBox1DZ, boxHandleZ);

        bounds[handle].setEmpty();
    }
}
#endif

#if PXG_WGSL
void pxgBpClearPairsWgsl(uint handle, uint boxSapBox1D, uint boxProjection)
{
    PxgSapBox1D sapBox = pxgArenaLdSapBox1D(boxSapBox1D + handle * PXG_BP_SAPBOX_STRIDE);
    const uint minIndex = sapBox.mMinMax[0];
    const uint maxIndex = sapBox.mMinMax[1];

    pxgArenaSetU(boxProjection + minIndex * 4u, PXG_BP_INVALID_PROJECTION);
    pxgArenaSetU(boxProjection + maxIndex * 4u, PXG_BP_INVALID_PROJECTION);

    sapBox.mMinMax[0] = PXG_BP_INVALID_SAP_BOX;
    sapBox.mMinMax[1] = PXG_BP_INVALID_SAP_BOX;
    pxgArenaStSapBox1D(boxSapBox1D + handle * PXG_BP_SAPBOX_STRIDE, sapBox);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void markRemovedPairsProjectionsLaunch(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    // After incremental sap, mark the removed pairs' projections as
    // PXG_INVALID_BP_PROJECTION so the second sort shuffles them to the end.
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numRemovedHandleSize = b.numRemovedHandles;

    const uint boxProjectionX = b.boxProjections[0];
    const uint boxProjectionY = b.boxProjections[1];
    const uint boxProjectionZ = b.boxProjections[2];

    const uint boxSapBox1DX = b.boxSapBox1D[0];
    const uint boxSapBox1DY = b.boxSapBox1D[1];
    const uint boxSapBox1DZ = b.boxSapBox1D[2];

    const uint removedHandles = b.updateData_removedHandles;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numRemovedHandleSize; i += stride)
    {
        const uint handle = pxgArenaU(removedHandles + i * 4u);
        pxgBpClearPairsWgsl(handle, boxSapBox1DX, boxProjectionX);
        pxgBpClearPairsWgsl(handle, boxSapBox1DY, boxProjectionY);
        pxgBpClearPairsWgsl(handle, boxSapBox1DZ, boxProjectionZ);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void markRemovedPairsProjectionsLaunch(PxgBroadPhaseDesc* bpDesc,
    uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    // After incremental sap, mark the removed pairs' projections as
    // PXG_INVALID_BP_PROJECTION so the second sort shuffles them to the end.
    const uint numRemovedHandleSize = bpDesc->numRemovedHandles;

    uint* boxProjectionX = bpDesc->boxProjections[0];
    uint* boxProjectionY = bpDesc->boxProjections[1];
    uint* boxProjectionZ = bpDesc->boxProjections[2];

    PxgSapBox1D* boxSapBox1DX = bpDesc->boxSapBox1D[0];
    PxgSapBox1D* boxSapBox1DY = bpDesc->boxSapBox1D[1];
    PxgSapBox1D* boxSapBox1DZ = bpDesc->boxSapBox1D[2];

    uint* removedHandles = bpDesc->updateData_removedHandles;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numRemovedHandleSize; i += stride)
    {
        const uint handle = removedHandles[i];
        pxgBpClearPairs(handle, boxSapBox1DX, boxProjectionX);
        pxgBpClearPairs(handle, boxSapBox1DY, boxProjectionY);
        pxgBpClearPairs(handle, boxSapBox1DZ, boxProjectionZ);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void markCreatedPairsLaunch(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numCreatedHandleSize = b.numCreatedHandles;

    // Removed handles are only marked as deleted, so newly created handles are
    // appended at the position of the previous handles.
    const uint numInitialHandles = b.numPreviousHandles;
    const uint startIndex = numInitialHandles;

    const uint createdHandles = b.updateData_createdHandles;

    const uint boxProjectionsX = b.boxProjections[PXG_BP_AXIS_X];
    const uint boxProjectionsY = b.boxProjections[PXG_BP_AXIS_Y];
    const uint boxProjectionsZ = b.boxProjections[PXG_BP_AXIS_Z];

    const uint boxHandlesX = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint boxHandlesY = b.boxHandles[0][PXG_BP_AXIS_Y];
    const uint boxHandlesZ = b.boxHandles[0][PXG_BP_AXIS_Z];

    const uint boxBoundsMinMax = b.newIntegerBounds;
    const uint oldBounds = b.oldIntegerBounds;

    PxgIntegerAABB empty;
    empty.mMinMax[0] = 0xff7fffffu;
    empty.mMinMax[1] = 0xff7fffffu;
    empty.mMinMax[2] = 0xff7fffffu;
    empty.mMinMax[3] = 0x00800000u;
    empty.mMinMax[4] = 0x00800000u;
    empty.mMinMax[5] = 0x00800000u;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numCreatedHandleSize; i += stride)
    {
        const uint handle = pxgArenaU(createdHandles + i * 4u);

        const PxgIntegerAABB iaabb = pxgArenaLdIntegerAABB(boxBoundsMinMax + handle * PXG_BP_AABB_STRIDE);

        const uint index = startIndex + i;

        const uint2 startEndHandle = uint2(pxgBpCreateHandle(handle, true, true),
            pxgBpCreateHandle(handle, false, true));

        const uint2 projectionX = uint2(iaabb.getMin(0u), iaabb.getMax(0u));
        const uint2 projectionY = uint2(iaabb.getMin(1u), iaabb.getMax(1u));
        const uint2 projectionZ = uint2(iaabb.getMin(2u), iaabb.getMax(2u));

        // uint2 arrays index at 8-byte stride.
        pxgArenaSetU(boxProjectionsX + index * 8u, projectionX.x);
        pxgArenaSetU(boxProjectionsX + index * 8u + 4u, projectionX.y);
        pxgArenaSetU(boxProjectionsY + index * 8u, projectionY.x);
        pxgArenaSetU(boxProjectionsY + index * 8u + 4u, projectionY.y);
        pxgArenaSetU(boxProjectionsZ + index * 8u, projectionZ.x);
        pxgArenaSetU(boxProjectionsZ + index * 8u + 4u, projectionZ.y);

        pxgArenaSetU(boxHandlesX + index * 8u, startEndHandle.x);
        pxgArenaSetU(boxHandlesX + index * 8u + 4u, startEndHandle.y);
        pxgArenaSetU(boxHandlesY + index * 8u, startEndHandle.x);
        pxgArenaSetU(boxHandlesY + index * 8u + 4u, startEndHandle.y);
        pxgArenaSetU(boxHandlesZ + index * 8u, startEndHandle.x);
        pxgArenaSetU(boxHandlesZ + index * 8u + 4u, startEndHandle.y);

        pxgArenaStIntegerAABB(oldBounds + handle * PXG_BP_AABB_STRIDE, empty);
    }

    // Pad the handles to a multiple of 4 for the radix sort.
    const uint numExistingProjections = numCreatedHandleSize + startIndex;
    const uint remainingProjections = numExistingProjections & 1u;

    if (tid.x < remainingProjections)
    {
        const uint index = numExistingProjections + tid.x;

        pxgArenaSetU(boxProjectionsX + index * 8u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxProjectionsX + index * 8u + 4u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxHandlesX + index * 8u, PXG_BP_INVALID_HANDLE);
        pxgArenaSetU(boxHandlesX + index * 8u + 4u, PXG_BP_INVALID_HANDLE);
        pxgArenaSetU(boxProjectionsY + index * 8u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxProjectionsY + index * 8u + 4u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxHandlesY + index * 8u, PXG_BP_INVALID_HANDLE);
        pxgArenaSetU(boxHandlesY + index * 8u + 4u, PXG_BP_INVALID_HANDLE);
        pxgArenaSetU(boxProjectionsZ + index * 8u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxProjectionsZ + index * 8u + 4u, PXG_BP_INVALID_PROJECTION);
        pxgArenaSetU(boxHandlesZ + index * 8u, PXG_BP_INVALID_HANDLE);
        pxgArenaSetU(boxHandlesZ + index * 8u + 4u, PXG_BP_INVALID_HANDLE);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void markCreatedPairsLaunch(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numCreatedHandleSize = bpDesc->numCreatedHandles;

    // Removed handles are only marked as deleted, so newly created handles are
    // appended at the position of the previous handles.
    const uint numInitialHandles = bpDesc->numPreviousHandles;
    const uint startIndex = numInitialHandles;

    uint* createdHandles = bpDesc->updateData_createdHandles;

    uint2* boxProjectionsX = (uint2*)(bpDesc->boxProjections[PXG_BP_AXIS_X]);
    uint2* boxProjectionsY = (uint2*)(bpDesc->boxProjections[PXG_BP_AXIS_Y]);
    uint2* boxProjectionsZ = (uint2*)(bpDesc->boxProjections[PXG_BP_AXIS_Z]);

    uint2* boxHandlesX = (uint2*)(bpDesc->boxHandles[0][PXG_BP_AXIS_X]);
    uint2* boxHandlesY = (uint2*)(bpDesc->boxHandles[0][PXG_BP_AXIS_Y]);
    uint2* boxHandlesZ = (uint2*)(bpDesc->boxHandles[0][PXG_BP_AXIS_Z]);

    PxgIntegerAABB* boxBoundsMinMax = bpDesc->newIntegerBounds;
    PxgIntegerAABB* oldBounds = bpDesc->oldIntegerBounds;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numCreatedHandleSize; i += stride)
    {
        const uint handle = createdHandles[i];

        const PxgIntegerAABB iaabb = boxBoundsMinMax[handle];

        const uint index = startIndex + i;

        const uint2 startEndHandle = uint2(pxgBpCreateHandle(handle, true, true),
            pxgBpCreateHandle(handle, false, true));

        const uint2 projectionX = uint2(iaabb.getMin(0u), iaabb.getMax(0u));
        const uint2 projectionY = uint2(iaabb.getMin(1u), iaabb.getMax(1u));
        const uint2 projectionZ = uint2(iaabb.getMin(2u), iaabb.getMax(2u));

        boxProjectionsX[index] = projectionX;
        boxProjectionsY[index] = projectionY;
        boxProjectionsZ[index] = projectionZ;

        boxHandlesX[index] = startEndHandle;
        boxHandlesY[index] = startEndHandle;
        boxHandlesZ[index] = startEndHandle;

        oldBounds[handle].setEmpty();
    }

    // Pad the handles to a multiple of 4 for the radix sort.
    const uint numExistingProjections = numCreatedHandleSize + startIndex;
    const uint remainingProjections = numExistingProjections & 1u;

    if (tid.x < remainingProjections)
    {
        const uint index = numExistingProjections + tid.x;

        boxProjectionsX[index] = uint2(PXG_BP_INVALID_PROJECTION, PXG_BP_INVALID_PROJECTION);
        boxHandlesX[index] = uint2(PXG_BP_INVALID_HANDLE, PXG_BP_INVALID_HANDLE);
        boxProjectionsY[index] = uint2(PXG_BP_INVALID_PROJECTION, PXG_BP_INVALID_PROJECTION);
        boxHandlesY[index] = uint2(PXG_BP_INVALID_HANDLE, PXG_BP_INVALID_HANDLE);
        boxProjectionsZ[index] = uint2(PXG_BP_INVALID_PROJECTION, PXG_BP_INVALID_PROJECTION);
        boxHandlesZ[index] = uint2(PXG_BP_INVALID_HANDLE, PXG_BP_INVALID_HANDLE);
    }
}
#endif

#if PXG_WGSL
// WGSL has no pointers and no `bool` in a uniform block, so the descriptor is a
// 32-bit arena offset and `isNew` is a u32.
[shader("compute")]
[numthreads(256, 1, 1)]
void initializeSapBox1DLaunch(uint bpDesc, uint numHandles, uint isNew,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numProjections = numHandles * 2u;
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const uint boxHandlesX = b.boxHandles[0][0];
    const uint boxHandlesY = b.boxHandles[0][1];
    const uint boxHandlesZ = b.boxHandles[0][2];

    const uint boxSapBox1DX = isNew != 0u ? b.boxNewSapBox1D[0] : b.boxSapBox1D[0];
    const uint boxSapBox1DY = isNew != 0u ? b.boxNewSapBox1D[1] : b.boxSapBox1D[1];
    const uint boxSapBox1DZ = isNew != 0u ? b.boxNewSapBox1D[2] : b.boxSapBox1D[2];

    if (tid.x < numProjections)
    {
        const uint i = tid.x;
        const uint sortedHandleX = pxgArenaU(boxHandlesX + i * 4u);
        const uint sortedHandleY = pxgArenaU(boxHandlesY + i * 4u);
        const uint sortedHandleZ = pxgArenaU(boxHandlesZ + i * 4u);

        const uint handleX = pxgBpGetHandle(sortedHandleX);
        const uint handleY = pxgBpGetHandle(sortedHandleY);
        const uint handleZ = pxgBpGetHandle(sortedHandleZ);

        // Store the single slot directly: two projections of the same handle are
        // written by different threads, and a struct copy would turn this into a
        // racing load-modify-store.
        pxgArenaSetU(boxSapBox1DX + handleX * PXG_BP_SAPBOX_STRIDE +
            (pxgBpIsStartProjection(sortedHandleX) ? 0u : 4u), i);
        pxgArenaSetU(boxSapBox1DY + handleY * PXG_BP_SAPBOX_STRIDE +
            (pxgBpIsStartProjection(sortedHandleY) ? 0u : 4u), i);
        pxgArenaSetU(boxSapBox1DZ + handleZ * PXG_BP_SAPBOX_STRIDE +
            (pxgBpIsStartProjection(sortedHandleZ) ? 0u : 4u), i);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void initializeSapBox1DLaunch(PxgBroadPhaseDesc* bpDesc, uint numHandles, bool isNew,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numProjections = numHandles * 2u;
    uint* boxHandlesX = bpDesc->boxHandles[0][0];
    uint* boxHandlesY = bpDesc->boxHandles[0][1];
    uint* boxHandlesZ = bpDesc->boxHandles[0][2];

    PxgSapBox1D* boxSapBox1DX = isNew ? bpDesc->boxNewSapBox1D[0] : bpDesc->boxSapBox1D[0];
    PxgSapBox1D* boxSapBox1DY = isNew ? bpDesc->boxNewSapBox1D[1] : bpDesc->boxSapBox1D[1];
    PxgSapBox1D* boxSapBox1DZ = isNew ? bpDesc->boxNewSapBox1D[2] : bpDesc->boxSapBox1D[2];

    if (tid.x < numProjections)
    {
        const uint i = tid.x;
        const uint sortedHandleX = boxHandlesX[i];
        const uint sortedHandleY = boxHandlesY[i];
        const uint sortedHandleZ = boxHandlesZ[i];

        const uint handleX = pxgBpGetHandle(sortedHandleX);
        const uint handleY = pxgBpGetHandle(sortedHandleY);
        const uint handleZ = pxgBpGetHandle(sortedHandleZ);

        // Store the single slot directly: two projections of the same handle are
        // written by different threads, and a struct copy would turn this into a
        // racing load-modify-store.
        boxSapBox1DX[handleX].mMinMax[pxgBpIsStartProjection(sortedHandleX) ? 0u : 1u] = i;
        boxSapBox1DY[handleY].mMinMax[pxgBpIsStartProjection(sortedHandleY) ? 0u : 1u] = i;
        boxSapBox1DZ[handleZ].mMinMax[pxgBpIsStartProjection(sortedHandleZ) ? 0u : 1u] = i;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void markUpdatedPairsLaunch(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numElements = b.aabbMngr_changedHandleBitMapWordCounts * 32u;

    const uint changedAABBMgrHandles = b.aabbMngr_changedHandleMap;

    const uint addedHandles = b.aabbMngr_addedHandleMap;
    const uint removedHandles = b.aabbMngr_removedHandleMap;

    const uint boxProjectionX = b.boxProjections[PXG_BP_AXIS_X];
    const uint boxProjectionY = b.boxProjections[PXG_BP_AXIS_Y];
    const uint boxProjectionZ = b.boxProjections[PXG_BP_AXIS_Z];

    const uint box1dX = b.boxSapBox1D[PXG_BP_AXIS_X];
    const uint box1dY = b.boxSapBox1D[PXG_BP_AXIS_Y];
    const uint box1dZ = b.boxSapBox1D[PXG_BP_AXIS_Z];

    const uint newBounds = b.newIntegerBounds;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    const uint stride = 256u * gridBlocks;
    for (uint handle = tid.x; handle < numElements; handle += stride)
    {
        const uint word = handle / 32u;
        const uint mask = pxgArenaU(changedAABBMgrHandles + word * 4u);

        const uint addedBoundMask = pxgArenaU(addedHandles + word * 4u);
        const uint removedBoundMask = pxgArenaU(removedHandles + word * 4u);

        const uint addedOrRemoved = addedBoundMask | removedBoundMask;

        if (((mask & (~addedOrRemoved)) & (1u << threadIndexInWarp)) != 0u)
        {
            const PxgIntegerAABB iaabb = pxgArenaLdIntegerAABB(newBounds + handle * PXG_BP_AABB_STRIDE);

            const PxgSapBox1D sapBoxX = pxgArenaLdSapBox1D(box1dX + handle * PXG_BP_SAPBOX_STRIDE);
            const PxgSapBox1D sapBoxY = pxgArenaLdSapBox1D(box1dY + handle * PXG_BP_SAPBOX_STRIDE);
            const PxgSapBox1D sapBoxZ = pxgArenaLdSapBox1D(box1dZ + handle * PXG_BP_SAPBOX_STRIDE);

            const uint minX = iaabb.getMin(PXG_BP_AXIS_X);
            const uint maxX = iaabb.getMax(PXG_BP_AXIS_X);

            const uint minY = iaabb.getMin(PXG_BP_AXIS_Y);
            const uint maxY = iaabb.getMax(PXG_BP_AXIS_Y);

            const uint minZ = iaabb.getMin(PXG_BP_AXIS_Z);
            const uint maxZ = iaabb.getMax(PXG_BP_AXIS_Z);

            pxgArenaSetU(boxProjectionX + sapBoxX.mMinMax[0] * 4u, minX);
            pxgArenaSetU(boxProjectionX + sapBoxX.mMinMax[1] * 4u, maxX);

            pxgArenaSetU(boxProjectionY + sapBoxY.mMinMax[0] * 4u, minY);
            pxgArenaSetU(boxProjectionY + sapBoxY.mMinMax[1] * 4u, maxY);

            pxgArenaSetU(boxProjectionZ + sapBoxZ.mMinMax[0] * 4u, minZ);
            pxgArenaSetU(boxProjectionZ + sapBoxZ.mMinMax[1] * 4u, maxZ);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void markUpdatedPairsLaunch(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numElements = bpDesc->aabbMngr_changedHandleBitMapWordCounts * 32u;

    uint* changedAABBMgrHandles = bpDesc->aabbMngr_changedHandleMap;

    uint* addedHandles = bpDesc->aabbMngr_addedHandleMap;
    uint* removedHandles = bpDesc->aabbMngr_removedHandleMap;

    uint* boxProjectionX = bpDesc->boxProjections[PXG_BP_AXIS_X];
    uint* boxProjectionY = bpDesc->boxProjections[PXG_BP_AXIS_Y];
    uint* boxProjectionZ = bpDesc->boxProjections[PXG_BP_AXIS_Z];

    PxgSapBox1D* box1dX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];
    PxgSapBox1D* box1dY = bpDesc->boxSapBox1D[PXG_BP_AXIS_Y];
    PxgSapBox1D* box1dZ = bpDesc->boxSapBox1D[PXG_BP_AXIS_Z];

    PxgIntegerAABB* newBounds = bpDesc->newIntegerBounds;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    const uint stride = 256u * gridBlocks;
    for (uint handle = tid.x; handle < numElements; handle += stride)
    {
        const uint word = handle / 32u;
        const uint mask = changedAABBMgrHandles[word];

        const uint addedBoundMask = addedHandles[word];
        const uint removedBoundMask = removedHandles[word];

        const uint addedOrRemoved = addedBoundMask | removedBoundMask;

        if (((mask & (~addedOrRemoved)) & (1u << threadIndexInWarp)) != 0u)
        {
            const PxgIntegerAABB iaabb = newBounds[handle];

            const PxgSapBox1D sapBoxX = box1dX[handle];
            const PxgSapBox1D sapBoxY = box1dY[handle];
            const PxgSapBox1D sapBoxZ = box1dZ[handle];

            const uint minX = iaabb.getMin(PXG_BP_AXIS_X);
            const uint maxX = iaabb.getMax(PXG_BP_AXIS_X);

            const uint minY = iaabb.getMin(PXG_BP_AXIS_Y);
            const uint maxY = iaabb.getMax(PXG_BP_AXIS_Y);

            const uint minZ = iaabb.getMin(PXG_BP_AXIS_Z);
            const uint maxZ = iaabb.getMax(PXG_BP_AXIS_Z);

            boxProjectionX[sapBoxX.mMinMax[0]] = minX;
            boxProjectionX[sapBoxX.mMinMax[1]] = maxX;

            boxProjectionY[sapBoxY.mMinMax[0]] = minY;
            boxProjectionY[sapBoxY.mMinMax[1]] = maxY;

            boxProjectionZ[sapBoxZ.mMinMax[0]] = minZ;
            boxProjectionZ[sapBoxZ.mMinMax[1]] = maxZ;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void markUpdatedPairsLaunch2(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint nbUpdatedHandles = b.numUpdatedHandles;
    const uint updatedHandles = b.updateData_updatedHandles;

    const uint boxProjectionX = b.boxProjections[PXG_BP_AXIS_X];
    const uint boxProjectionY = b.boxProjections[PXG_BP_AXIS_Y];
    const uint boxProjectionZ = b.boxProjections[PXG_BP_AXIS_Z];

    const uint box1dX = b.boxSapBox1D[PXG_BP_AXIS_X];
    const uint box1dY = b.boxSapBox1D[PXG_BP_AXIS_Y];
    const uint box1dZ = b.boxSapBox1D[PXG_BP_AXIS_Z];

    const uint newBounds = b.newIntegerBounds;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < nbUpdatedHandles; i += stride)
    {
        const uint handle = pxgArenaU(updatedHandles + i * 4u);

        const PxgIntegerAABB iaabb = pxgArenaLdIntegerAABB(newBounds + handle * PXG_BP_AABB_STRIDE);

        const PxgSapBox1D sapBoxX = pxgArenaLdSapBox1D(box1dX + handle * PXG_BP_SAPBOX_STRIDE);
        const PxgSapBox1D sapBoxY = pxgArenaLdSapBox1D(box1dY + handle * PXG_BP_SAPBOX_STRIDE);
        const PxgSapBox1D sapBoxZ = pxgArenaLdSapBox1D(box1dZ + handle * PXG_BP_SAPBOX_STRIDE);

        const uint minX = iaabb.getMin(PXG_BP_AXIS_X);
        const uint maxX = iaabb.getMax(PXG_BP_AXIS_X);

        const uint minY = iaabb.getMin(PXG_BP_AXIS_Y);
        const uint maxY = iaabb.getMax(PXG_BP_AXIS_Y);

        const uint minZ = iaabb.getMin(PXG_BP_AXIS_Z);
        const uint maxZ = iaabb.getMax(PXG_BP_AXIS_Z);

        pxgArenaSetU(boxProjectionX + sapBoxX.mMinMax[0] * 4u, minX);
        pxgArenaSetU(boxProjectionX + sapBoxX.mMinMax[1] * 4u, maxX);

        pxgArenaSetU(boxProjectionY + sapBoxY.mMinMax[0] * 4u, minY);
        pxgArenaSetU(boxProjectionY + sapBoxY.mMinMax[1] * 4u, maxY);

        pxgArenaSetU(boxProjectionZ + sapBoxZ.mMinMax[0] * 4u, minZ);
        pxgArenaSetU(boxProjectionZ + sapBoxZ.mMinMax[1] * 4u, maxZ);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void markUpdatedPairsLaunch2(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint nbUpdatedHandles = bpDesc->numUpdatedHandles;
    uint* updatedHandles = bpDesc->updateData_updatedHandles;

    uint* boxProjectionX = bpDesc->boxProjections[PXG_BP_AXIS_X];
    uint* boxProjectionY = bpDesc->boxProjections[PXG_BP_AXIS_Y];
    uint* boxProjectionZ = bpDesc->boxProjections[PXG_BP_AXIS_Z];

    PxgSapBox1D* box1dX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];
    PxgSapBox1D* box1dY = bpDesc->boxSapBox1D[PXG_BP_AXIS_Y];
    PxgSapBox1D* box1dZ = bpDesc->boxSapBox1D[PXG_BP_AXIS_Z];

    PxgIntegerAABB* newBounds = bpDesc->newIntegerBounds;

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < nbUpdatedHandles; i += stride)
    {
        const uint handle = updatedHandles[i];

        const PxgIntegerAABB iaabb = newBounds[handle];

        const PxgSapBox1D sapBoxX = box1dX[handle];
        const PxgSapBox1D sapBoxY = box1dY[handle];
        const PxgSapBox1D sapBoxZ = box1dZ[handle];

        const uint minX = iaabb.getMin(PXG_BP_AXIS_X);
        const uint maxX = iaabb.getMax(PXG_BP_AXIS_X);

        const uint minY = iaabb.getMin(PXG_BP_AXIS_Y);
        const uint maxY = iaabb.getMax(PXG_BP_AXIS_Y);

        const uint minZ = iaabb.getMin(PXG_BP_AXIS_Z);
        const uint maxZ = iaabb.getMax(PXG_BP_AXIS_Z);

        boxProjectionX[sapBoxX.mMinMax[0]] = minX;
        boxProjectionX[sapBoxX.mMinMax[1]] = maxX;

        boxProjectionY[sapBoxY.mMinMax[0]] = minY;
        boxProjectionY[sapBoxY.mMinMax[1]] = maxY;

        boxProjectionZ[sapBoxZ.mMinMax[0]] = minZ;
        boxProjectionZ[sapBoxZ.mMinMax[1]] = maxZ;
    }
}
#endif

#if PXG_WGSL
void pxgBpFirstPassEndPtsHistogramWgsl(uint boxHandles, uint numHandles, uint blocksEndPtsAccum,
    uint blocksStartPtsAccum, uint endPtsHistogram, uint startPtsHistogram,
    uint endPtsHistogram2, uint blocksEndPtsAccum2, uint3 gid, uint3 tid, uint gridBlocks,
    bool enabled = true)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_ENDPT_HISTOGRAM / WARP_SIZE
    const uint uniformHandles = pxgWgUniform(numHandles);
    const bool uniformEnabled = pxgWgUniformB(enabled);

    const uint numProjections = uniformEnabled ? (uniformHandles * 2u) : 0u;

    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = uniformEnabled
        ? ((totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE)
        : 0u;

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == 0u)
    {
        pxgBpFpAccumEnd = 0u;
        pxgBpFpAccumEnd2 = 0u;
        pxgBpFpAccumStart = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        uint start = 0u;
        uint end = 0u;
        uint end2 = 0u;
        if (workIndex < numProjections)
        {
            const uint sortedHandle = pxgArenaU(boxHandles + workIndex * 4u);

            end2 = 1u - uint(pxgBpIsStartProjection(sortedHandle));
            if (!pxgBpIsDeletedProjection(sortedHandle))
            {
                start = 1u - end2;
                end = end2;
            }
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint startAccum = countbits(pxgBallot(start != 0u) & threadMask);
        const uint endAccum = countbits(pxgBallot(end != 0u) & threadMask);
        const uint end2Accum = countbits(pxgBallot(end2 != 0u) & threadMask);

        // 10 bits per counter: a warp produces at most 32 of each, and there
        // are 8 warps per block, so 256 fits without carry between fields.
        const uint val = (start << 20) | (end << 10) | end2;
        const uint endPtAccum = (startAccum << 20) | (endAccum << 10) | end2Accum;

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpFpWarpEndPtsAccum[warpIndex] = endPtAccum + val;

        const uint prevAccumEnd = pxgBpFpAccumEnd;
        const uint prevAccumEnd2 = pxgBpFpAccumEnd2;
        const uint prevAccumStart = pxgBpFpAccumStart;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint accum = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v = pxgBpFpWarpEndPtsAccum[w];
                pxgBpFpWarpEndPtsAccum[w] = accum;
                accum += v;
            }
            pxgBpFpAccumEnd2 += (accum & ((1u << 10) - 1u));
            pxgBpFpAccumEnd += ((accum >> 10) & ((1u << 10) - 1u));
            pxgBpFpAccumStart += accum >> 20;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < numProjections)
        {
            const uint accumulation = endPtAccum + pxgBpFpWarpEndPtsAccum[warpIndex];

            const uint endCount = ((accumulation >> 10) & ((1u << 10) - 1u)) + prevAccumEnd;
            const uint startCount = (accumulation >> 20) + prevAccumStart;

            if (endPtsHistogram2 != 0u)
            {
                const uint end2Count = (accumulation & ((1u << 10) - 1u)) + prevAccumEnd2;
                pxgArenaSetU(endPtsHistogram2 + workIndex * 4u, end2Count);
            }
            pxgArenaSetU(endPtsHistogram + workIndex * 4u, endCount);
            pxgArenaSetU(startPtsHistogram + workIndex * 4u, startCount);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (enabled && idx == 0u)
    {
        if (blocksEndPtsAccum2 != 0u)
            pxgArenaSetU(blocksEndPtsAccum2 + gid.x * 4u, pxgBpFpAccumEnd2);
        pxgArenaSetU(blocksEndPtsAccum + gid.x * 4u, pxgBpFpAccumEnd);
        pxgArenaSetU(blocksStartPtsAccum + gid.x * 4u, pxgBpFpAccumStart);
    }
}
#else
void pxgBpFirstPassEndPtsHistogram(uint* boxHandles, uint numHandles, uint* blocksEndPtsAccum,
    uint* blocksStartPtsAccum, uint* endPtsHistogram, uint* startPtsHistogram,
    uint* endPtsHistogram2, uint* blocksEndPtsAccum2, uint3 gid, uint3 tid, uint gridBlocks)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_ENDPT_HISTOGRAM / WARP_SIZE

    const uint numProjections = numHandles * 2u;

    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == (WARP_PERBLOCK_SIZE - 1u))
    {
        pxgBpFpAccumEnd = 0u;
        pxgBpFpAccumEnd2 = 0u;
        pxgBpFpAccumStart = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        uint start = 0u;
        uint end = 0u;
        uint end2 = 0u;
        if (workIndex < numProjections)
        {
            const uint sortedHandle = boxHandles[workIndex];

            end2 = 1u - uint(pxgBpIsStartProjection(sortedHandle));
            if (!pxgBpIsDeletedProjection(sortedHandle))
            {
                start = 1u - end2;
                end = end2;
            }
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint startAccum = countbits(pxgBallot(start != 0u) & threadMask);
        const uint endAccum = countbits(pxgBallot(end != 0u) & threadMask);
        const uint end2Accum = countbits(pxgBallot(end2 != 0u) & threadMask);

        // 10 bits per counter: a warp produces at most 32 of each, and there
        // are 8 warps per block, so 256 fits.
        const uint val = (start << 20) | (end << 10) | end2;
        const uint endPtAccum = (startAccum << 20) | (endAccum << 10) | end2Accum;

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpFpWarpEndPtsAccum[warpIndex] = endPtAccum + val;

        const uint prevAccumEnd = pxgBpFpAccumEnd;
        const uint prevAccumEnd2 = pxgBpFpAccumEnd2;
        const uint prevAccumStart = pxgBpFpAccumStart;

        GroupMemoryBarrierWithGroupSync();

        const uint mask_idx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const uint value = pxgBpFpWarpEndPtsAccum[threadIndexInWarp];

            const uint res = pxgBpWarpScanAdd(WARP_PERBLOCK_SIZE, threadIndexInWarp, value, value);
            if (threadIndexInWarp < WARP_PERBLOCK_SIZE)
                pxgBpFpWarpEndPtsAccum[threadIndexInWarp] = res;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                const uint accum = res + value;
                pxgBpFpAccumEnd2 += (accum & ((1u << 10) - 1u));
                pxgBpFpAccumEnd += ((accum >> 10) & ((1u << 10) - 1u));
                pxgBpFpAccumStart += accum >> 20;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < numProjections)
        {
            const uint accumulation = endPtAccum + pxgBpFpWarpEndPtsAccum[warpIndex];

            const uint endCount = ((accumulation >> 10) & ((1u << 10) - 1u)) + prevAccumEnd;
            const uint startCount = (accumulation >> 20) + prevAccumStart;

            if (endPtsHistogram2 != nullptr)
            {
                const uint end2Count = (accumulation & ((1u << 10) - 1u)) + prevAccumEnd2;
                endPtsHistogram2[workIndex] = end2Count;
            }
            endPtsHistogram[workIndex] = endCount;
            startPtsHistogram[workIndex] = startCount;
        }
    }

    if (idx == (WARP_PERBLOCK_SIZE - 1u))
    {
        if (blocksEndPtsAccum2 != nullptr)
            blocksEndPtsAccum2[gid.x] = pxgBpFpAccumEnd2;
        blocksEndPtsAccum[gid.x] = pxgBpFpAccumEnd;
        blocksStartPtsAccum[gid.x] = pxgBpFpAccumStart;
    }
}
#endif

#if PXG_WGSL
void pxgBpSecondPassEndPtsHistogramWgsl(uint blockEndPtHistogram, uint endPtsHistogram,
    uint orderedEndPtsHandles, uint orderedHandles, uint blockStartPtHistogram,
    uint startPtsHistogram, uint orderedStartPtsHandles, uint numHandles,
    uint totalEndPtsHistogram, uint blockTotalEndPtHistogram, uint3 gid, uint3 tid,
    bool enabled = true)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_ENDPT_HISTOGRAM / WARP_SIZE
    const uint idx = tid.x;

    if (enabled && idx == 0u)
    {
        uint sumEnd = 0u;
        uint sumStart = 0u;
        uint sumTotal = 0u;
        for (uint b = 0u; b < PXG_BP_BLOCK_SIZE; ++b)
        {
            const uint vEnd = pxgArenaU(blockEndPtHistogram + b * 4u);
            pxgBpSpBlockEndPtHistogram[b] = sumEnd;
            sumEnd += vEnd;

            const uint vStart = pxgArenaU(blockStartPtHistogram + b * 4u);
            pxgBpSpBlockStartPtHistogram[b] = sumStart;
            sumStart += vStart;

            if (totalEndPtsHistogram != 0u)
            {
                const uint vTotal = pxgArenaU(blockTotalEndPtHistogram + b * 4u);
                pxgBpSpBlockTotalEndPtHistogram[b] = sumTotal;
                sumTotal += vTotal;
            }
        }
        pxgBpSpBlockAccum[0] = pxgBpSpBlockEndPtHistogram[gid.x];
        pxgBpSpBlockAccum[1] = pxgBpSpBlockStartPtHistogram[gid.x];
    }

    const uint numProjections = enabled ? (numHandles * 2u) : 0u;
    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = enabled
        ? ((totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE)
        : 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < numProjections)
        {
            const uint sortedHandle = pxgArenaU(orderedHandles + workIndex * 4u);
            const uint startProjection = pxgBpIsStartProjection(sortedHandle) ? 1u : 0u;
            const bool isNewOrDeleted = pxgBpIsDeletedProjection(sortedHandle);

            const uint startVal = pxgArenaU(startPtsHistogram + workIndex * 4u);
            const uint endVal = pxgArenaU(endPtsHistogram + workIndex * 4u);

            const uint outIndex =
                ((startProjection != 0u) ? startVal : endVal) + pxgBpSpBlockAccum[startProjection];
            const uint outIndex2 =
                ((startProjection != 0u) ? endVal : startVal) + pxgBpSpBlockAccum[1u - startProjection];

            if (startProjection != 0u)
            {
                pxgArenaSetU(startPtsHistogram + workIndex * 4u, outIndex);
                pxgArenaSetU(endPtsHistogram + workIndex * 4u, outIndex2);
            }
            else
            {
                pxgArenaSetU(endPtsHistogram + workIndex * 4u, outIndex);
                pxgArenaSetU(startPtsHistogram + workIndex * 4u, outIndex2);
            }

            if (!isNewOrDeleted)
            {
                if (startProjection != 0u)
                    pxgArenaSetU(orderedStartPtsHandles + outIndex * 4u, pxgBpGetHandle(sortedHandle));
                else
                    pxgArenaSetU(orderedEndPtsHandles + outIndex * 4u, pxgBpGetHandle(sortedHandle));
            }

            if (totalEndPtsHistogram != 0u)
            {
                const uint outIndexTotalEnd =
                    pxgArenaU(totalEndPtsHistogram + workIndex * 4u) + pxgBpSpBlockTotalEndPtHistogram[gid.x];
                pxgArenaSetU(totalEndPtsHistogram + workIndex * 4u, outIndexTotalEnd);
            }
        }
    }
}
#else
void pxgBpSecondPassEndPtsHistogram(uint* blockEndPtHistogram, uint* endPtsHistogram,
    uint* orderedEndPtsHandles, uint* orderedHandles, uint* blockStartPtHistogram,
    uint* startPtsHistogram, uint* orderedStartPtsHandles, uint numHandles,
    uint* totalEndPtsHistogram, uint* blockTotalEndPtHistogram, uint3 gid, uint3 tid)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_ENDPT_HISTOGRAM / WARP_SIZE

    const uint idx = tid.x;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    {
        const uint mask_warpIndex = pxgBallot(warpIndex == 0u && threadIndexInWarp < PXG_BP_BLOCK_SIZE);
        if (warpIndex == 0u && threadIndexInWarp < PXG_BP_BLOCK_SIZE)
        {
            const uint valEnd = blockEndPtHistogram[threadIndexInWarp];
            const uint resEnd = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, valEnd, valEnd);
            if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
                pxgBpSpBlockEndPtHistogram[threadIndexInWarp] = resEnd;
        }
    }
    {
        const uint mask_warpIndex = pxgBallot(warpIndex == 1u && threadIndexInWarp < PXG_BP_BLOCK_SIZE);
        if (warpIndex == 1u && threadIndexInWarp < PXG_BP_BLOCK_SIZE)
        {
            const uint valStart = blockStartPtHistogram[threadIndexInWarp];
            const uint resStart = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, valStart, valStart);
            if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
                pxgBpSpBlockStartPtHistogram[threadIndexInWarp] = resStart;
        }
    }
    {
        const uint mask_warpIndex =
            pxgBallot(warpIndex == 2u && threadIndexInWarp < PXG_BP_BLOCK_SIZE && totalEndPtsHistogram != nullptr);
        if (warpIndex == 2u && threadIndexInWarp < PXG_BP_BLOCK_SIZE && totalEndPtsHistogram != nullptr)
        {
            const uint valStart = blockTotalEndPtHistogram[threadIndexInWarp];
            const uint resTotal = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, valStart, valStart);
            if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
                pxgBpSpBlockTotalEndPtHistogram[threadIndexInWarp] = resTotal;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid.x == 0u)
    {
        pxgBpSpBlockAccum[0] = pxgBpSpBlockEndPtHistogram[gid.x];
        pxgBpSpBlockAccum[1] = pxgBpSpBlockStartPtHistogram[gid.x];
    }

    const uint numProjections = numHandles * 2u;

    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < numProjections)
        {
            const uint sortedHandle = orderedHandles[workIndex];
            const uint startProjection = pxgBpIsStartProjection(sortedHandle) ? 1u : 0u;
            const bool isNewOrDeleted = pxgBpIsDeletedProjection(sortedHandle);

            const uint outIndex =
                ((startProjection != 0u) ? startPtsHistogram[workIndex] : endPtsHistogram[workIndex]) +
                pxgBpSpBlockAccum[startProjection];
            const uint outIndex2 =
                ((startProjection != 0u) ? endPtsHistogram[workIndex] : startPtsHistogram[workIndex]) +
                pxgBpSpBlockAccum[1u - startProjection];

            if (startProjection != 0u)
            {
                startPtsHistogram[workIndex] = outIndex;
                endPtsHistogram[workIndex] = outIndex2;
            }
            else
            {
                endPtsHistogram[workIndex] = outIndex;
                startPtsHistogram[workIndex] = outIndex2;
            }

            if (!isNewOrDeleted)
            {
                if (startProjection != 0u)
                    orderedStartPtsHandles[outIndex] = pxgBpGetHandle(sortedHandle);
                else
                    orderedEndPtsHandles[outIndex] = pxgBpGetHandle(sortedHandle);
            }

            if (totalEndPtsHistogram != nullptr)
            {
                const uint outIndexTotalEnd =
                    totalEndPtsHistogram[workIndex] + pxgBpSpBlockTotalEndPtHistogram[gid.x];
                totalEndPtsHistogram[workIndex] = outIndexTotalEnd;
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeEndPtsHistogram(uint bpDesc, uint isIncremental,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint axis = gid.y;
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    // isIncremental is uniform across the block.
    if (isIncremental != 0u)
    {
        const uint numHandles = b.numPreviousHandles;
        const uint currentBoxHandles = b.boxHandles[0][axis];
        pxgBpFirstPassEndPtsHistogramWgsl(currentBoxHandles, numHandles,
            b.blockEndPtHistogram[0][axis], b.blockStartPtHistogram[0][axis],
            b.endPtHistogram[0][axis], b.startPtHistogram[0][axis],
            b.totalEndPtHistogram[axis], b.blockTotalEndPtHistogram[axis], gid, tid, gridBlocks, true);

        // Re-scan the end points for removal (called uniformly with enabled flag).
        const uint previousBoxHandles = b.boxHandles[1][axis];
        pxgBpFirstPassEndPtsHistogramWgsl(previousBoxHandles, b.numPreviousHandles,
            b.blockEndPtHistogram[1][axis], b.blockStartPtHistogram[1][axis],
            b.endPtHistogram[1][axis], b.startPtHistogram[1][axis], 0u, 0u, gid,
            tid, gridBlocks, b.numRemovedHandles != 0u);
    }
    else
    {
        const uint numHandles =
            b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;

        const uint currentBoxHandles = b.boxHandles[0][axis];
        pxgBpFirstPassEndPtsHistogramWgsl(currentBoxHandles, numHandles,
            b.blockEndPtHistogram[0][axis], b.blockStartPtHistogram[0][axis],
            b.endPtHistogram[0][axis], b.startPtHistogram[0][axis],
            b.totalEndPtHistogram[axis], b.blockTotalEndPtHistogram[axis], gid, tid, gridBlocks, true);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeEndPtsHistogram(PxgBroadPhaseDesc* bpDesc, bool isIncremental,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint axis = gid.y;

    // isIncremental is uniform across the block.
    if (isIncremental)
    {
        // Incremental sap does not generate pairs for newly inserted pairs, so
        // the CPU code defers the insertion until after the incremental sap.
        const uint numHandles = bpDesc->numPreviousHandles;

        uint* currentBoxHandles = bpDesc->boxHandles[0][axis];
        pxgBpFirstPassEndPtsHistogram(currentBoxHandles, numHandles, bpDesc->blockEndPtHistogram[0][axis],
            bpDesc->blockStartPtHistogram[0][axis], bpDesc->endPtHistogram[0][axis],
            bpDesc->startPtHistogram[0][axis], bpDesc->totalEndPtHistogram[axis],
            bpDesc->blockTotalEndPtHistogram[axis], gid, tid, gridBlocks);

        // Re-scan the end points for removal.
        if (bpDesc->numRemovedHandles != 0u)
        {
            uint* previousBoxHandles = bpDesc->boxHandles[1][axis];
            pxgBpFirstPassEndPtsHistogram(previousBoxHandles, bpDesc->numPreviousHandles,
                bpDesc->blockEndPtHistogram[1][axis], bpDesc->blockStartPtHistogram[1][axis],
                bpDesc->endPtHistogram[1][axis], bpDesc->startPtHistogram[1][axis], nullptr, nullptr, gid,
                tid, gridBlocks);
        }
    }
    else
    {
        const uint numHandles =
            bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;

        uint* currentBoxHandles = bpDesc->boxHandles[0][axis];
        pxgBpFirstPassEndPtsHistogram(currentBoxHandles, numHandles, bpDesc->blockEndPtHistogram[0][axis],
            bpDesc->blockStartPtHistogram[0][axis], bpDesc->endPtHistogram[0][axis],
            bpDesc->startPtHistogram[0][axis], bpDesc->totalEndPtHistogram[axis],
            bpDesc->blockTotalEndPtHistogram[axis], gid, tid, gridBlocks);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputEndPtsHistogram(uint bpDesc, uint isIncremental,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint axis = gid.y;
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    if (isIncremental != 0u)
    {
        const uint numHandles = b.numPreviousHandles;
        const uint currentBoxHandles = b.boxHandles[0][axis];
        pxgBpSecondPassEndPtsHistogramWgsl(b.blockEndPtHistogram[0][axis],
            b.endPtHistogram[0][axis], b.endPointHandles[0][axis], currentBoxHandles,
            b.blockStartPtHistogram[0][axis], b.startPtHistogram[0][axis],
            b.startPointHandles[0][axis], numHandles, b.totalEndPtHistogram[axis],
            b.blockTotalEndPtHistogram[axis], gid, tid, true);

        // Re-scan the end points for removal (called uniformly with enabled flag).
        const uint previousBoxHandles = b.boxHandles[1][axis];
        pxgBpSecondPassEndPtsHistogramWgsl(b.blockEndPtHistogram[1][axis],
            b.endPtHistogram[1][axis], b.endPointHandles[1][axis], previousBoxHandles,
            b.blockStartPtHistogram[1][axis], b.startPtHistogram[1][axis],
            b.startPointHandles[1][axis], b.numPreviousHandles, 0u, 0u, gid, tid,
            b.numRemovedHandles != 0u);
    }
    else
    {
        const uint numHandles =
            b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;

        const uint currentBoxHandles = b.boxHandles[0][axis];
        pxgBpSecondPassEndPtsHistogramWgsl(b.blockEndPtHistogram[0][axis],
            b.endPtHistogram[0][axis], b.endPointHandles[0][axis], currentBoxHandles,
            b.blockStartPtHistogram[0][axis], b.startPtHistogram[0][axis],
            b.startPointHandles[0][axis], numHandles, b.totalEndPtHistogram[axis],
            b.blockTotalEndPtHistogram[axis], gid, tid, true);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputEndPtsHistogram(PxgBroadPhaseDesc* bpDesc, bool isIncremental,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint axis = gid.y;

    if (isIncremental)
    {
        const uint numHandles = bpDesc->numPreviousHandles;

        uint* currentBoxHandles = bpDesc->boxHandles[0][axis];
        pxgBpSecondPassEndPtsHistogram(bpDesc->blockEndPtHistogram[0][axis],
            bpDesc->endPtHistogram[0][axis], bpDesc->endPointHandles[0][axis], currentBoxHandles,
            bpDesc->blockStartPtHistogram[0][axis], bpDesc->startPtHistogram[0][axis],
            bpDesc->startPointHandles[0][axis], numHandles, bpDesc->totalEndPtHistogram[axis],
            bpDesc->blockTotalEndPtHistogram[axis], gid, tid);

        // Re-scan the end points for removal.
        if (bpDesc->numRemovedHandles != 0u)
        {
            uint* previousBoxHandles = bpDesc->boxHandles[1][axis];
            pxgBpSecondPassEndPtsHistogram(bpDesc->blockEndPtHistogram[1][axis],
                bpDesc->endPtHistogram[1][axis], bpDesc->endPointHandles[1][axis], previousBoxHandles,
                bpDesc->blockStartPtHistogram[1][axis], bpDesc->startPtHistogram[1][axis],
                bpDesc->startPointHandles[1][axis], bpDesc->numPreviousHandles, nullptr, nullptr, gid, tid);
        }
    }
    else
    {
        const uint numHandles =
            bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;

        uint* currentBoxHandles = bpDesc->boxHandles[0][axis];
        pxgBpSecondPassEndPtsHistogram(bpDesc->blockEndPtHistogram[0][axis],
            bpDesc->endPtHistogram[0][axis], bpDesc->endPointHandles[0][axis], currentBoxHandles,
            bpDesc->blockStartPtHistogram[0][axis], bpDesc->startPtHistogram[0][axis],
            bpDesc->startPointHandles[0][axis], numHandles, bpDesc->totalEndPtHistogram[axis],
            bpDesc->blockTotalEndPtHistogram[axis], gid, tid);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void createRegionsKernel(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint endPtsHistogramX = b.totalEndPtHistogram[PXG_BP_AXIS_X];
    const uint endPtsHistogramY = b.totalEndPtHistogram[PXG_BP_AXIS_Y];
    const uint endPtsHistogramZ = b.totalEndPtHistogram[PXG_BP_AXIS_Z];

    const uint handlesX = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint sapBoxX = b.boxSapBox1D[PXG_BP_AXIS_X];
    const uint sapBoxY = b.boxSapBox1D[PXG_BP_AXIS_Y];
    const uint sapBoxZ = b.boxSapBox1D[PXG_BP_AXIS_Z];

    const uint regionRange = b.regionRange;

    const uint startRegionAccum = b.startRegionAccum;
    const uint regionAccum = b.regionAccum;

    const uint numHandles =
        b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;

    const uint numProjections = numHandles * 2u;

    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    const uint elementsPerRegions = (numHandles + (PXG_BP_REGION_SIZE_PER_AXIS - 1u)) /
        PXG_BP_REGION_SIZE_PER_AXIS;

    const uint idx = tid.x;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;
        if (workIndex < numProjections)
        {
            const uint sortedHandle = pxgArenaU(handlesX + workIndex * 4u);
            uint regionCount = 0u;
            if (pxgBpIsStartProjection(sortedHandle))
            {
                const uint handle = pxgBpGetHandle(sortedHandle);

                // Region index on the x axis.
                const PxgSapBox1D sapX = pxgArenaLdSapBox1D(sapBoxX + handle * PXG_BP_SAPBOX_STRIDE);
                const uint startIndex = sapX.mMinMax[0];
                const uint endIndex = sapX.mMinMax[1];

                const uint startIndexX = pxgArenaU(endPtsHistogramX + startIndex * 4u);
                const uint endIndexX = pxgArenaU(endPtsHistogramX + endIndex * 4u);
                const uint sRegionX = startIndexX / elementsPerRegions;
                const uint eRegionX = endIndexX / elementsPerRegions;

                // Region index on the y axis.
                const PxgSapBox1D sapY = pxgArenaLdSapBox1D(sapBoxY + handle * PXG_BP_SAPBOX_STRIDE);
                uint startIndexY = sapY.mMinMax[0];
                uint endIndexY = sapY.mMinMax[1];

                startIndexY = pxgArenaU(endPtsHistogramY + startIndexY * 4u);
                endIndexY = pxgArenaU(endPtsHistogramY + endIndexY * 4u);
                const uint sRegionY = startIndexY / elementsPerRegions;
                const uint eRegionY = endIndexY / elementsPerRegions;

                // Region index on the z axis.
                const PxgSapBox1D sapZ = pxgArenaLdSapBox1D(sapBoxZ + handle * PXG_BP_SAPBOX_STRIDE);
                uint startIndexZ = sapZ.mMinMax[0];
                uint endIndexZ = sapZ.mMinMax[1];
                startIndexZ = pxgArenaU(endPtsHistogramZ + startIndexZ * 4u);
                endIndexZ = pxgArenaU(endPtsHistogramZ + endIndexZ * 4u);
                const uint sRegionZ = startIndexZ / elementsPerRegions;
                const uint eRegionZ = endIndexZ / elementsPerRegions;

                PxgIntegerRegionWgsl range =
                    pxgArenaLdIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE);
                range.minRange = uint4(sRegionX, sRegionY, sRegionZ, 0u);
                range.maxRange = uint4(eRegionX, eRegionY, eRegionZ, 0u);
                pxgArenaStIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE, range);

                const uint yzRegionAccum = (eRegionY - sRegionY + 1u) * (eRegionZ - sRegionZ + 1u);
                pxgArenaSetU(startRegionAccum + startIndex * 4u, yzRegionAccum);
                pxgArenaSetU(startRegionAccum + endIndex * 4u, 0u);

                if (eRegionX >= sRegionX)
                    regionCount = (eRegionX - sRegionX + 1u) * yzRegionAccum;
            }
            pxgArenaSetU(regionAccum + workIndex * 4u, regionCount);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void createRegionsKernel(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* endPtsHistogramX = bpDesc->totalEndPtHistogram[PXG_BP_AXIS_X];
    uint* endPtsHistogramY = bpDesc->totalEndPtHistogram[PXG_BP_AXIS_Y];
    uint* endPtsHistogramZ = bpDesc->totalEndPtHistogram[PXG_BP_AXIS_Z];

    uint* handlesX = bpDesc->boxHandles[0][PXG_BP_AXIS_X];
    PxgSapBox1D* sapBoxX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];
    PxgSapBox1D* sapBoxY = bpDesc->boxSapBox1D[PXG_BP_AXIS_Y];
    PxgSapBox1D* sapBoxZ = bpDesc->boxSapBox1D[PXG_BP_AXIS_Z];

    PxgIntegerRegion* regionRange = bpDesc->regionRange;

    uint* startRegionAccum = bpDesc->startRegionAccum;
    uint* regionAccum = bpDesc->regionAccum;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint numProjections = numHandles * 2u;

    const uint totalBlockRequired = (numProjections + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    const uint elementsPerRegions = (numHandles + (PXG_BP_REGION_SIZE_PER_AXIS - 1u)) /
        PXG_BP_REGION_SIZE_PER_AXIS;

    const uint idx = tid.x;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;
        if (workIndex < numProjections)
        {
            const uint sortedHandle = handlesX[workIndex];
            uint regionCount = 0u;
            if (pxgBpIsStartProjection(sortedHandle))
            {
                const uint handle = pxgBpGetHandle(sortedHandle);

                // Region index on the x axis.
                const PxgSapBox1D sapX = sapBoxX[handle];
                const uint startIndex = sapX.mMinMax[0];
                const uint endIndex = sapX.mMinMax[1];

                const uint startIndexX = endPtsHistogramX[startIndex];
                const uint endIndexX = endPtsHistogramX[endIndex];
                const uint sRegionX = startIndexX / elementsPerRegions;
                const uint eRegionX = endIndexX / elementsPerRegions;

                // Region index on the y axis.
                const PxgSapBox1D sapY = sapBoxY[handle];
                uint startIndexY = sapY.mMinMax[0];
                uint endIndexY = sapY.mMinMax[1];

                startIndexY = endPtsHistogramY[startIndexY];
                endIndexY = endPtsHistogramY[endIndexY];
                const uint sRegionY = startIndexY / elementsPerRegions;
                const uint eRegionY = endIndexY / elementsPerRegions;

                // Region index on the z axis.
                const PxgSapBox1D sapZ = sapBoxZ[handle];
                uint startIndexZ = sapZ.mMinMax[0];
                uint endIndexZ = sapZ.mMinMax[1];
                startIndexZ = endPtsHistogramZ[startIndexZ];
                endIndexZ = endPtsHistogramZ[endIndexZ];
                const uint sRegionZ = startIndexZ / elementsPerRegions;
                const uint eRegionZ = endIndexZ / elementsPerRegions;

                PxgIntegerRegion range = regionRange[handle];
                range.minRange = uint4(sRegionX, sRegionY, sRegionZ, 0u);
                range.maxRange = uint4(eRegionX, eRegionY, eRegionZ, 0u);
                regionRange[handle] = range;

                const uint yzRegionAccum = (eRegionY - sRegionY + 1u) * (eRegionZ - sRegionZ + 1u);
                startRegionAccum[startIndex] = yzRegionAccum;
                startRegionAccum[endIndex] = 0u;

                if (eRegionX >= sRegionX)
                    regionCount = (eRegionX - sRegionX + 1u) * yzRegionAccum;
            }
            regionAccum[workIndex] = regionCount;
        }
    }
}
#endif

#if PXG_WGSL
void pxgBpComputeHistogramWgsl(uint histogram, uint blockHistogram, uint maxWorkIndex, uint gridBlocks,
    uint3 gid, uint3 tid)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_START_REGION_HISTOGRAM / WARP_SIZE

    const uint nbBlocksRequired = (maxWorkIndex + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint idx = tid.x;

    if (tid.x == 0u)
        pxgBpHistogramBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + nbIterationsPerBlock * gid.x * 256u;

        uint histVal = 0u;
        if (workIndex < maxWorkIndex)
            histVal = pxgArenaU(histogram + workIndex * 4u);

        const uint accumVal = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, histVal, histVal);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpHistogramWarpAccumulator[warpIndex] = accumVal + histVal;

        const uint prevBlockAccumulator = pxgBpHistogramBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v = pxgBpHistogramWarpAccumulator[w];
                pxgBpHistogramWarpAccumulator[w] = sum;
                sum += v;
            }
            pxgBpHistogramBlockAccumulator += sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < maxWorkIndex)
        {
            pxgArenaSetU(histogram + workIndex * 4u,
                accumVal + prevBlockAccumulator + pxgBpHistogramWarpAccumulator[warpIndex]);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (tid.x == 0u)
        pxgArenaSetU(blockHistogram + gid.x * 4u, pxgBpHistogramBlockAccumulator);
}

void pxgBpOutputHistogramWgsl(uint histogram, uint blockHistogram, uint totalAccumulation,
    uint maxWorkIndex, uint gridBlocks, uint3 gid, uint3 tid)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_OUTPUT_START_REGION_HISTOGRAM / WARP_SIZE
    const uint idx = tid.x;

    if (idx == 0u)
    {
        uint sum = 0u;
        for (uint b = 0u; b < PXG_BP_BLOCK_SIZE; ++b)
        {
            const uint v = pxgArenaU(blockHistogram + b * 4u);
            pxgBpOutputHistogramBlockAccum[b] = sum;
            sum += v;
        }
        pxgArenaSetU(totalAccumulation, sum);
    }

    const uint totalBlockRequired = (maxWorkIndex + 256u - 1u) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgBpOutputHistogramBlockAccum[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < maxWorkIndex)
            pxgArenaSetU(histogram + workIndex * 4u,
                pxgArenaU(histogram + workIndex * 4u) + blockAccum);
    }
}
#else
void pxgBpComputeHistogram(uint* histogram, uint* blockHistogram, uint maxWorkIndex, uint gridBlocks,
    uint3 gid, uint3 tid)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_START_REGION_HISTOGRAM / WARP_SIZE

    const uint nbBlocksRequired = (maxWorkIndex + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint idx = tid.x;

    if (tid.x == 0u)
        pxgBpHistogramBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + nbIterationsPerBlock * gid.x * 256u;

        uint histVal = 0u;
        if (workIndex < maxWorkIndex)
            histVal = histogram[workIndex];

        const uint accumVal = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, histVal, histVal);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpHistogramWarpAccumulator[warpIndex] = accumVal + histVal;

        const uint prevBlockAccumulator = pxgBpHistogramBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        const uint mask_idx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const uint value = pxgBpHistogramWarpAccumulator[threadIndexInWarp];

            const uint output = pxgBpWarpScanAdd(WARP_PERBLOCK_SIZE, threadIndexInWarp, value, value);
            if (threadIndexInWarp < WARP_PERBLOCK_SIZE)
                pxgBpHistogramWarpAccumulator[idx] = output;
            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
                pxgBpHistogramBlockAccumulator += (output + value);
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < maxWorkIndex)
        {
            histogram[workIndex] =
                accumVal + prevBlockAccumulator + pxgBpHistogramWarpAccumulator[warpIndex];
        }
    }

    if (tid.x == 0u)
        blockHistogram[gid.x] = pxgBpHistogramBlockAccumulator;
}

void pxgBpOutputHistogram(uint* histogram, uint* blockHistogram, uint* totalAccumulation,
    uint maxWorkIndex, uint gridBlocks, uint3 gid, uint3 tid)
{
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_OUTPUT_START_REGION_HISTOGRAM / WARP_SIZE

    const uint idx = tid.x;
    const uint globalThreadIndex = tid.x;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    uint val = 0u;
    uint res = 0u;
    const uint mask_idx = pxgBallot(idx < PXG_BP_BLOCK_SIZE);
    if (idx < PXG_BP_BLOCK_SIZE)
    {
        val = blockHistogram[idx];
        res = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, val, val);
        if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
            pxgBpOutputHistogramBlockAccum[idx] = res;
    }

    if (globalThreadIndex == (PXG_BP_BLOCK_SIZE - 1u))
        *totalAccumulation = res + val;

    const uint totalBlockRequired = (maxWorkIndex + 256u - 1u) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgBpOutputHistogramBlockAccum[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < maxWorkIndex)
            histogram[workIndex] = histogram[workIndex] + blockAccum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeStartRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint startRegionAccum = b.startRegionAccum;
    const uint blockStartRegionAccum = b.blockStartRegionAccum;

    const uint numHandles =
        pxgWgUniform(b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles);
    const uint nbProjections = numHandles * 2u;

    pxgBpComputeHistogramWgsl(startRegionAccum, blockStartRegionAccum, nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void outputStartRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint startRegionAccum = b.startRegionAccum;
    const uint blockStartRegionAccum = b.blockStartRegionAccum;
    const uint numHandles =
        b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    // startRegionAccumTotal lives at x64 offset 440.
    pxgBpOutputHistogramWgsl(startRegionAccum, blockStartRegionAccum, bpDesc + 440u,
        nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void computeRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint regionAccum = b.regionAccum;
    const uint blockRegionAccum = b.blockRegionAccum;

    const uint numHandles =
        pxgWgUniform(b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles);
    const uint nbProjections = numHandles * 2u;

    pxgBpComputeHistogramWgsl(regionAccum, blockRegionAccum, nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void outputRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint regionAccum = b.regionAccum;
    const uint blockRegionAccum = b.blockRegionAccum;

    const uint numHandles =
        b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    // regionAccumTotal lives at x64 offset 464.
    pxgBpOutputHistogramWgsl(regionAccum, blockRegionAccum, bpDesc + 464u, nbProjections,
        gridBlocks, gid, tid);
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeStartRegionsHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* startRegionAccum = bpDesc->startRegionAccum;
    uint* blockStartRegionAccum = bpDesc->blockStartRegionAccum;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    pxgBpComputeHistogram(startRegionAccum, blockStartRegionAccum, nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void outputStartRegionsHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* startRegionAccum = bpDesc->startRegionAccum;
    uint* blockStartRegionAccum = bpDesc->blockStartRegionAccum;
    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    pxgBpOutputHistogram(startRegionAccum, blockStartRegionAccum, &bpDesc->startRegionAccumTotal,
        nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void computeRegionsHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* regionAccum = bpDesc->regionAccum;
    uint* blockRegionAccum = bpDesc->blockRegionAccum;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    pxgBpComputeHistogram(regionAccum, blockRegionAccum, nbProjections, gridBlocks, gid, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void outputRegionsHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* regionAccum = bpDesc->regionAccum;
    uint* blockRegionAccum = bpDesc->blockRegionAccum;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    pxgBpOutputHistogram(regionAccum, blockRegionAccum, &bpDesc->regionAccumTotal, nbProjections,
        gridBlocks, gid, tid);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void writeOutStartAndActiveRegionHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint startRegionAccum = b.startRegionAccum;

    const uint regionRange = b.regionRange;

    const uint numHandles = b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint totalComparision = b.startRegionAccumTotal;

    const uint nbBlocksRequired = (totalComparision + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint sortedHandles = b.boxHandles[0][PXG_BP_AXIS_X];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * 256u + tid.x + nbIterationsPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint pos = pxgBpBinarySearchU32Wgsl(startRegionAccum, nbProjections, workIndex);

            const uint sortedHandle = pxgArenaU(sortedHandles + pos * 4u);
            const uint handle = pxgBpGetHandle(sortedHandle);
            const uint offset = workIndex - pxgArenaU(startRegionAccum + pos * 4u);

            const PxgIntegerRegionWgsl range =
                pxgArenaLdIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE);
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = (offset / nbZRegions) + sRegionY;

            const uint regionIndex = sRegionX + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS);

            const uint regionStartOffset = regionIndex * nbProjections;

            const uint activeRegionsHistogram = b.activeRegionsHistogram + regionStartOffset * 4u;
            const uint startRegionsHistogram = b.startRegionsHistogram + regionStartOffset * 4u;

            pxgArenaSetU(startRegionsHistogram + pos * 4u, 1u);
            pxgArenaSetU(activeRegionsHistogram + pos * 4u,
                pxgBpIsNewProjection(sortedHandle) ? 1u : 0u);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void writeOutStartAndActiveRegionHistogram(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* startRegionAccum = bpDesc->startRegionAccum;

    PxgIntegerRegion* regionRange = bpDesc->regionRange;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint totalComparision = bpDesc->startRegionAccumTotal;

    const uint nbBlocksRequired = (totalComparision + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    uint* sortedHandles = bpDesc->boxHandles[0][PXG_BP_AXIS_X];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * 256u + tid.x + nbIterationsPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint pos = pxgBpBinarySearchU32(startRegionAccum, nbProjections, workIndex);

            const uint sortedHandle = sortedHandles[pos];
            const uint handle = pxgBpGetHandle(sortedHandle);
            const uint offset = workIndex - startRegionAccum[pos];

            const PxgIntegerRegion range = regionRange[handle];
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = (offset / nbZRegions) + sRegionY;

            const uint regionIndex = sRegionX + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS);

            const uint regionStartOffset = regionIndex * nbProjections;

            uint* activeRegionsHistogram = &bpDesc->activeRegionsHistogram[regionStartOffset];
            uint* startRegionsHistogram = &bpDesc->startRegionsHistogram[regionStartOffset];

            startRegionsHistogram[pos] = 1u;
            activeRegionsHistogram[pos] = pxgBpIsNewProjection(sortedHandle) ? 1u : 0u;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void computeStartAndActiveRegionHistogram(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numHandles = pxgWgUniform(b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles);
    const uint nbProjections = numHandles * 2u;

    const uint nbIterationsPerBlock = (nbProjections + 512u - 1u) / 512u;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint idx = tid.x;

    for (uint a = gid.x; a < PXG_BP_TOTAL_REGION_SIZE; a += gridBlocks)
    {
        if (tid.x == 0u)
        {
            pxgBpActiveBlockAccumulator = 0u;
            pxgBpStartBlockAccumulator = 0u;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint regionStartOffset = a * nbProjections;

        const uint activeRegionsHistogram = b.activeRegionsHistogram + regionStartOffset * 4u;
        const uint startRegionsHistogram = b.startRegionsHistogram + regionStartOffset * 4u;

        for (uint i = 0; i < nbIterationsPerBlock; ++i)
        {
            const uint workIndex = i * PXG_WARP_SIZE * PXG_BP_WARP_PERBLOCK_SIZE_16 + idx;

            uint activeHistVal = 0u;
            uint startHistVal = 0u;
            if (workIndex < nbProjections)
            {
                activeHistVal = pxgArenaU(activeRegionsHistogram + workIndex * 4u);
                startHistVal = pxgArenaU(startRegionsHistogram + workIndex * 4u);
            }
            const uint combinedVal = (startHistVal << 16) | activeHistVal;

            const uint startAccumVal =
                pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, combinedVal, combinedVal);

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgBpActiveStartWarpAccumulator[warpIndex] = startAccumVal + combinedVal;

            const uint prevActiveBlockAccumulator = pxgBpActiveBlockAccumulator;
            const uint prevStartBlockAccumulator = pxgBpStartBlockAccumulator;

            GroupMemoryBarrierWithGroupSync();

            if (idx == 0u)
            {
                uint res = 0u;
                for (uint w = 0u; w < PXG_BP_WARP_PERBLOCK_SIZE_16; ++w)
                {
                    const uint v = pxgBpActiveStartWarpAccumulator[w];
                    pxgBpActiveStartWarpAccumulator[w] = res;
                    res += v;
                }
                pxgBpStartBlockAccumulator += (res >> 16);
                pxgBpActiveBlockAccumulator += (res & 0xFFFFu);
            }

            GroupMemoryBarrierWithGroupSync();

            if (workIndex < nbProjections)
            {
                const uint warpAccum = startAccumVal + pxgBpActiveStartWarpAccumulator[warpIndex];
                const uint activeAccum = warpAccum & 0xFFFFu;
                const uint startAccum = warpAccum >> 16;

                const uint activeIndex = activeAccum + prevActiveBlockAccumulator;
                const uint startIndex = startAccum + prevStartBlockAccumulator;

                pxgArenaSetU(activeRegionsHistogram + workIndex * 4u, activeIndex);
                pxgArenaSetU(startRegionsHistogram + workIndex * 4u, startIndex);
            }

            GroupMemoryBarrierWithGroupSync();
        }
    }
}
#else
[shader("compute")]
[numthreads(512, 1, 1)]
void computeStartAndActiveRegionHistogram(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint nbIterationsPerBlock = (nbProjections + 512u - 1u) / 512u;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint idx = tid.x;

    for (uint a = gid.x; a < PXG_BP_TOTAL_REGION_SIZE; a += gridBlocks)
    {
        if (tid.x == 0u)
        {
            pxgBpActiveBlockAccumulator = 0u;
            pxgBpStartBlockAccumulator = 0u;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint regionStartOffset = a * nbProjections;

        uint* activeRegionsHistogram = &bpDesc->activeRegionsHistogram[regionStartOffset];
        uint* startRegionsHistogram = &bpDesc->startRegionsHistogram[regionStartOffset];

        for (uint i = 0; i < nbIterationsPerBlock; ++i)
        {
            const uint workIndex = i * PXG_WARP_SIZE * PXG_BP_WARP_PERBLOCK_SIZE_16 + idx;

            uint activeHistVal = 0u;
            uint startHistVal = 0u;
            if (workIndex < nbProjections)
            {
                activeHistVal = activeRegionsHistogram[workIndex];
                startHistVal = startRegionsHistogram[workIndex];
            }
            const uint combinedVal = (startHistVal << 16) | activeHistVal;

            const uint startAccumVal =
                pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, combinedVal, combinedVal);

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgBpActiveStartWarpAccumulator[warpIndex] = startAccumVal + combinedVal;

            const uint prevActiveBlockAccumulator = pxgBpActiveBlockAccumulator;
            const uint prevStartBlockAccumulator = pxgBpStartBlockAccumulator;

            GroupMemoryBarrierWithGroupSync();

            if (warpIndex == 0u)
            {
                const uint mask_threadIndexInWarp =
                    pxgBallot(threadIndexInWarp < PXG_BP_WARP_PERBLOCK_SIZE_16);
                if (threadIndexInWarp < PXG_BP_WARP_PERBLOCK_SIZE_16)
                {
                    const uint value = pxgBpActiveStartWarpAccumulator[threadIndexInWarp];

                    const uint output = pxgBpWarpScanAdd(PXG_BP_WARP_PERBLOCK_SIZE_16,
                        threadIndexInWarp, value, value);
                    pxgBpActiveStartWarpAccumulator[threadIndexInWarp] = output;

                    if (threadIndexInWarp == (PXG_BP_WARP_PERBLOCK_SIZE_16 - 1u))
                    {
                        const uint res = output + value;
                        pxgBpStartBlockAccumulator += (res >> 16);
                        pxgBpActiveBlockAccumulator += (res & 0xFFFFu);
                    }
                }
            }

            GroupMemoryBarrierWithGroupSync();

            if (workIndex < nbProjections)
            {
                const uint warpAccum = startAccumVal + pxgBpActiveStartWarpAccumulator[warpIndex];
                const uint activeAccum = warpAccum & 0xFFFFu;
                const uint startAccum = warpAccum >> 16;

                const uint activeIndex = activeAccum + prevActiveBlockAccumulator;
                const uint startIndex = startAccum + prevStartBlockAccumulator;

                activeRegionsHistogram[workIndex] = activeIndex;
                startRegionsHistogram[workIndex] = startIndex;
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputOrderedActiveRegionHistogram(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint startRegionAccum = b.startRegionAccum;

    const uint regionRange = b.regionRange;

    const uint numHandles = b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint totalComparision = b.startRegionAccumTotal;

    const uint nbBlocksRequired = (totalComparision + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint sortedHandles = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint sapBoxes = b.boxSapBox1D[PXG_BP_AXIS_X];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * 256u + tid.x + nbIterationsPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint pos = pxgBpBinarySearchU32Wgsl(startRegionAccum, nbProjections, workIndex);

            const uint sortedHandle = pxgArenaU(sortedHandles + pos * 4u);
            const uint handle = pxgBpGetHandle(sortedHandle);
            const uint offset = workIndex - pxgArenaU(startRegionAccum + pos * 4u);

            const PxgIntegerRegionWgsl range =
                pxgArenaLdIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE);
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = (offset / nbZRegions) + sRegionY;

            const uint regionIndex = sRegionX + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS);

            const uint regionStartOffset = regionIndex * nbProjections;

            const uint startRegionsHistogram = b.startRegionsHistogram + regionStartOffset * 4u;
            const uint orderedStartHandles = b.orderedStartRegionHandles + regionStartOffset * 4u;

            const PxgSapBox1D sapBox = pxgArenaLdSapBox1D(sapBoxes + handle * PXG_BP_SAPBOX_STRIDE);

            const uint startProjIndex = sapBox.mMinMax[0];
            const uint startIndex = pxgArenaU(startRegionsHistogram + startProjIndex * 4u);

            if (eRegionZ >= sRegionZ)
            {
                pxgArenaSetU(orderedStartHandles + startIndex * 4u, handle);
                if (pxgBpIsNewProjection(sortedHandle))
                {
                    const uint activeRegionsHistogram = b.activeRegionsHistogram + regionStartOffset * 4u;
                    const uint orderedActiveHandles = b.orderedActiveRegionHandles + regionStartOffset * 4u;
                    const uint activeIndex = pxgArenaU(activeRegionsHistogram + startProjIndex * 4u);
                    pxgArenaSetU(orderedActiveHandles + activeIndex * 4u, handle);
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputOrderedActiveRegionHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    uint* startRegionAccum = bpDesc->startRegionAccum;

    PxgIntegerRegion* regionRange = bpDesc->regionRange;

    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint totalComparision = bpDesc->startRegionAccumTotal;

    const uint nbBlocksRequired = (totalComparision + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    uint* sortedHandles = bpDesc->boxHandles[0][PXG_BP_AXIS_X];
    PxgSapBox1D* sapBoxes = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * 256u + tid.x + nbIterationsPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint pos = pxgBpBinarySearchU32(startRegionAccum, nbProjections, workIndex);

            const uint sortedHandle = sortedHandles[pos];
            const uint handle = pxgBpGetHandle(sortedHandle);
            const uint offset = workIndex - startRegionAccum[pos];

            const PxgIntegerRegion range = regionRange[handle];
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = (offset / nbZRegions) + sRegionY;

            const uint regionIndex = sRegionX + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS);

            const uint regionStartOffset = regionIndex * nbProjections;

            uint* startRegionsHistogram = &bpDesc->startRegionsHistogram[regionStartOffset];
            uint* orderedStartHandles = &bpDesc->orderedStartRegionHandles[regionStartOffset];

            const PxgSapBox1D sapBox = sapBoxes[handle];

            const uint startProjIndex = sapBox.mMinMax[0];
            const uint startIndex = startRegionsHistogram[startProjIndex];

            if (eRegionZ >= sRegionZ)
            {
                orderedStartHandles[startIndex] = handle;
                if (pxgBpIsNewProjection(sortedHandle))
                {
                    uint* activeRegionsHistogram = &bpDesc->activeRegionsHistogram[regionStartOffset];
                    uint* orderedActiveHandles = &bpDesc->orderedActiveRegionHandles[regionStartOffset];
                    const uint activeIndex = activeRegionsHistogram[startProjIndex];
                    orderedActiveHandles[activeIndex] = handle;
                }
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void writeOutOverlapChecksForInsertedBoundsRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numHandles = b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint boxSapBox1DX = b.boxSapBox1D[PXG_BP_AXIS_X];

    const uint overlapChecks = b.overlapChecksRegion;

    const uint handleRegiones = b.overlapChecksHandleRegiones;

    const uint regionRange = b.regionRange;

    const uint regionAccum = b.regionAccum;

    const uint handles = b.boxHandles[0][PXG_BP_AXIS_X];

    const uint idx = tid.x;

    const uint totalComparision = b.regionAccumTotal;

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint boxStartIndexX = pxgBpBinarySearchU32Wgsl(regionAccum, nbProjections, workIndex);

            const uint offset = workIndex - pxgArenaU(regionAccum + boxStartIndexX * 4u);
            const uint sortedHandle = pxgArenaU(handles + boxStartIndexX * 4u);
            const uint handle = pxgBpGetHandle(sortedHandle);

            const bool isNew = pxgBpIsNewProjection(sortedHandle);

            const PxgSapBox1D sapBoxX = pxgArenaLdSapBox1D(boxSapBox1DX + handle * PXG_BP_SAPBOX_STRIDE);
            const uint boxEndIndexX = sapBoxX.mMinMax[1];

            const PxgIntegerRegionWgsl range =
                pxgArenaLdIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE);
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionY = maxRange.y;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint nbYRegions = (eRegionY - sRegionY) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = ((offset / nbZRegions) % nbYRegions) + sRegionY;
            const uint xRegion = (offset / (nbZRegions * nbYRegions)) + sRegionX;

            const uint regionIndex = (xRegion + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                                         zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS)) *
                nbProjections;

            const uint startEndPtHistogram = isNew ? (b.startRegionsHistogram + regionIndex * 4u)
                                                   : (b.activeRegionsHistogram + regionIndex * 4u);

            const uint regionStartIndex = pxgArenaU(startEndPtHistogram + (boxStartIndexX + 1u) * 4u);
            const uint regionEndIndex = pxgArenaU(startEndPtHistogram + boxEndIndexX * 4u);

            PxgHandleRegion hr = pxgArenaLdHandleRegion(handleRegiones + workIndex * 8u);
            hr.handleIndex = handle;
            hr.regionIndex = regionIndex;
            pxgArenaStHandleRegion(handleRegiones + workIndex * 8u, hr);
            // Low word of the uint64_t overlap count; the arena's 32-bit byte
            // address space bounds the value, so the high word is zero.
            pxgArenaSetU(overlapChecks + workIndex * 8u, regionEndIndex - regionStartIndex);
            pxgArenaSetU(overlapChecks + workIndex * 8u + 4u, 0u);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void writeOutOverlapChecksForInsertedBoundsRegionsHistogram(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    PxgSapBox1D* boxSapBox1DX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];

    uint64_t* overlapChecks = bpDesc->overlapChecksRegion;

    PxgHandleRegion* handleRegiones = bpDesc->overlapChecksHandleRegiones;

    PxgIntegerRegion* regionRange = bpDesc->regionRange;

    uint* regionAccum = bpDesc->regionAccum;

    uint* handles = bpDesc->boxHandles[0][PXG_BP_AXIS_X];

    const uint idx = tid.x;

    const uint totalComparision = bpDesc->regionAccumTotal;

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
        {
            const uint boxStartIndexX = pxgBpBinarySearchU32(regionAccum, nbProjections, workIndex);

            const uint offset = workIndex - regionAccum[boxStartIndexX];
            const uint sortedHandle = handles[boxStartIndexX];
            const uint handle = pxgBpGetHandle(sortedHandle);

            const bool isNew = pxgBpIsNewProjection(sortedHandle);

            const PxgSapBox1D sapBoxX = boxSapBox1DX[handle];
            const uint boxEndIndexX = sapBoxX.mMinMax[1];

            const PxgIntegerRegion range = regionRange[handle];
            const uint4 minRange = range.minRange;
            const uint4 maxRange = range.maxRange;

            const uint sRegionX = minRange.x;
            const uint sRegionY = minRange.y;
            const uint sRegionZ = minRange.z;
            const uint eRegionY = maxRange.y;
            const uint eRegionZ = maxRange.z;

            const uint nbZRegions = (eRegionZ - sRegionZ) + 1u;
            const uint nbYRegions = (eRegionY - sRegionY) + 1u;
            const uint zRegion = (offset % nbZRegions) + sRegionZ;
            const uint yRegion = ((offset / nbZRegions) % nbYRegions) + sRegionY;
            const uint xRegion = (offset / (nbZRegions * nbYRegions)) + sRegionX;

            const uint regionIndex = (xRegion + yRegion * PXG_BP_REGION_SIZE_PER_AXIS +
                                         zRegion * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS)) *
                nbProjections;

            uint* startEndPtHistogram = isNew ? (&bpDesc->startRegionsHistogram[regionIndex])
                                              : (&bpDesc->activeRegionsHistogram[regionIndex]);

            const uint regionStartIndex = startEndPtHistogram[boxStartIndexX + 1u];
            const uint regionEndIndex = startEndPtHistogram[boxEndIndexX];

            PxgHandleRegion hr = handleRegiones[workIndex];
            hr.handleIndex = handle;
            hr.regionIndex = regionIndex;
            handleRegiones[workIndex] = hr;
            overlapChecks[workIndex] = uint64_t(regionEndIndex - regionStartIndex);
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeOverlapChecksForRegionsHistogram(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_OVERLAPCHECKS_HISTOGRAM / WARP_SIZE

    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const uint blockOverlapChecks = b.blockOverlapChecksRegion;
    const uint overlapChecks = b.overlapChecksRegion;

    const uint idx = tid.x;
    const uint warpIndexInBlock = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    const uint totalComparision = pxgWgUniform(b.regionAccumTotal);

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    if (idx == 0u)
        pxgBpOverlapAccumWgsl = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        uint nbComparision = 0u;
        if (workIndex < totalComparision)
            nbComparision = pxgArenaU(overlapChecks + workIndex * 8u);

        const uint pairCount =
            pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, nbComparision, nbComparision);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpOverlapPairWarpCountWgsl[warpIndexInBlock] = pairCount + nbComparision;

        const uint prevAccum = pxgBpOverlapAccumWgsl;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v = pxgBpOverlapPairWarpCountWgsl[w];
                pxgBpOverlapPairWarpCountWgsl[w] = sum;
                sum += v;
            }
            pxgBpOverlapAccumWgsl += sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < totalComparision)
        {
            pxgArenaSetU(overlapChecks + workIndex * 8u,
                pairCount + pxgBpOverlapPairWarpCountWgsl[warpIndexInBlock] + prevAccum);
            pxgArenaSetU(overlapChecks + workIndex * 8u + 4u, 0u);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (idx == 0u)
    {
        pxgArenaSetU(blockOverlapChecks + gid.x * 8u, pxgBpOverlapAccumWgsl);
        pxgArenaSetU(blockOverlapChecks + gid.x * 8u + 4u, 0u);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeOverlapChecksForRegionsHistogram(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_OVERLAPCHECKS_HISTOGRAM / WARP_SIZE

    uint64_t* blockOverlapChecks = bpDesc->blockOverlapChecksRegion;
    uint64_t* overlapChecks = bpDesc->overlapChecksRegion;

    const uint idx = tid.x;
    const uint warpIndexInBlock = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    const uint totalComparision = bpDesc->regionAccumTotal;

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    if (idx == (WARP_PERBLOCK_SIZE - 1u))
        pxgBpOverlapAccum = 0ull;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + numIterationPerBlock * gid.x * 256u;

        uint64_t nbComparision = 0ull;
        if (workIndex < totalComparision)
            nbComparision = overlapChecks[workIndex];

        const uint64_t pairCount =
            pxgBpWarpScanAdd64(PXG_WARP_SIZE, threadIndexInWarp, nbComparision, nbComparision);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpOverlapPairWarpCount[warpIndexInBlock] = pairCount + nbComparision;

        GroupMemoryBarrierWithGroupSync();

        uint64_t value = 0ull;
        uint64_t res = 0ull;
        const uint mask_idx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            value = pxgBpOverlapPairWarpCount[idx];

            res = pxgBpWarpScanAdd64(WARP_PERBLOCK_SIZE, threadIndexInWarp, value, value);
            if (threadIndexInWarp < WARP_PERBLOCK_SIZE)
                pxgBpOverlapPairWarpCount[idx] = res;
        }

        const uint64_t prevAccum = pxgBpOverlapAccum;

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < totalComparision)
        {
            overlapChecks[workIndex] = pairCount + pxgBpOverlapPairWarpCount[warpIndexInBlock] + prevAccum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx == (WARP_PERBLOCK_SIZE - 1u))
            pxgBpOverlapAccum += (res + value);
    }

    if (idx == (WARP_PERBLOCK_SIZE - 1u))
    {
        blockOverlapChecks[gid.x] = pxgBpOverlapAccum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputOverlapChecksForRegionHistogram(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint globalThreadIndex = tid.x;

    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const uint blockOverlapChecks = b.blockOverlapChecksRegion;
    const uint overlapChecks = b.overlapChecksRegion;

    if (idx == 0u)
    {
        uint sum = 0u;
        for (uint bIdx = 0u; bIdx < PXG_BP_BLOCK_SIZE; ++bIdx)
        {
            const uint v = pxgArenaU(blockOverlapChecks + bIdx * 8u);
            pxgBpOverlapAxisAccumWgsl[bIdx] = sum;
            sum += v;
        }
        pxgArenaSetU(bpDesc + 400u, sum); // overlapChecksTotalRegion low word
        pxgArenaSetU(bpDesc + 404u, 0u);  // overlapChecksTotalRegion high word
    }

    const uint totalComparision = b.regionAccumTotal;

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgBpOverlapAxisAccumWgsl[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
            pxgArenaSetU(overlapChecks + workIndex * 8u,
                pxgArenaU(overlapChecks + workIndex * 8u) + blockAccum);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputOverlapChecksForRegionHistogram(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint globalThreadIndex = tid.x;

    uint64_t* blockOverlapChecks = bpDesc->blockOverlapChecksRegion;
    uint64_t* overlapChecks = bpDesc->overlapChecksRegion;

    uint64_t res = 0ull;
    uint64_t val = 0ull;
    const uint mask_idx = pxgBallot(idx < PXG_BP_BLOCK_SIZE);
    if (idx < PXG_BP_BLOCK_SIZE)
    {
        val = blockOverlapChecks[idx];
        res = pxgBpWarpScanAdd64(PXG_BP_BLOCK_SIZE, threadIndexInWarp, val, val);
        if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
            pxgBpOverlapAxisAccum[idx] = res;
    }

    if (globalThreadIndex == (PXG_BP_BLOCK_SIZE - 1u))
    {
        bpDesc->overlapChecksTotalRegion = res + val;
    }

    const uint totalComparision = bpDesc->regionAccumTotal;

    const uint totalBlockRequired = (totalComparision + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (PXG_BP_BLOCK_SIZE - 1u)) / PXG_BP_BLOCK_SIZE;

    GroupMemoryBarrierWithGroupSync();

    const uint64_t blockAccum = pxgBpOverlapAxisAccum[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        if (workIndex < totalComparision)
            overlapChecks[workIndex] = overlapChecks[workIndex] + blockAccum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void performIncrementalSAP(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint axis = gid.y;
    const uint totalCmpsThisAxis = pxgWgUniform(pxgArenaU(bpDesc + 912u + axis * 4u));
    const uint nbBlocksRequired = (totalCmpsThisAxis + 256u - 1u) / 256u;
    if (gid.x >= nbBlocksRequired)
        return;

    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_INCREMENTAL_SAP / WARP_SIZE

    const uint numHandles = pxgArenaU(bpDesc + 256u);
    const uint nbProjections = numHandles * 2u;
    const uint max_found_lost_pair = pxgArenaU(bpDesc + 924u);

    const uint groupIds = pxgArenaU(bpDesc + 112u);
    const uint envIds = pxgArenaU(bpDesc + 120u);
    const uint newIntegerBounds = pxgArenaU(bpDesc + 104u);
    const uint oldIntegerBounds = pxgArenaU(bpDesc + 128u);
    const uint foundPairReport = pxgArenaU(bpDesc + 280u);
    const uint lostPairReport = pxgArenaU(bpDesc + 288u);

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    const uint histogram = pxgArenaU(bpDesc + 832u + axis * 8u);
    const uint boxRanks = pxgArenaU(bpDesc + 808u + axis * 8u);
    const uint sortedHandles = pxgArenaU(bpDesc + 208u + axis * 8u);
    const uint endPtHist0 = pxgArenaU(bpDesc + 472u + axis * 8u);
    const uint endPtHist1 = pxgArenaU(bpDesc + 496u + axis * 8u);
    const uint endPtHandles0 = pxgArenaU(bpDesc + 568u + axis * 8u);
    const uint endPtHandles1 = pxgArenaU(bpDesc + 592u + axis * 8u);
    const uint startPtHist0 = pxgArenaU(bpDesc + 664u + axis * 8u);
    const uint startPtHist1 = pxgArenaU(bpDesc + 688u + axis * 8u);
    const uint startPtHandles0 = pxgArenaU(bpDesc + 760u + axis * 8u);
    const uint startPtHandles1 = pxgArenaU(bpDesc + 784u + axis * 8u);

    for (uint blockId = gid.x; blockId < nbBlocksRequired; blockId += gridBlocks)
    {
        const uint workId = blockId * 256u + tid.x;

        uint handle = 0xFFFFFFFFu;
        uint otherHandle = 0xFFFFFFFFu;
        uint foundOrLostID = 0u;
        uint foundOrLostPair = 0u;
        uint downPass = 0u;
        if (workId < totalCmpsThisAxis)
        {
            // Stage 1: work out which projection we're processing.
            const uint index = pxgBpBinarySearchU32Wgsl(histogram, nbProjections, workId);

            const uint sortedHandle = pxgArenaU(sortedHandles + index * 4u);

            const uint isStartHandle = pxgBpIsStartProjection(sortedHandle) ? 1u : 0u;

            handle = pxgBpGetHandle(sortedHandle);

            const uint groupId = pxgArenaU(groupIds + handle * 4u);
            const uint envId = envIds != 0u ? pxgArenaU(envIds + handle * 4u) : PXG_MAX_U32;

            const uint offset = workId - pxgArenaU(histogram + index * 4u);

            const uint prevIndex = pxgArenaU(boxRanks + index * 4u);

            downPass = prevIndex > index ? 1u : 0u;

            const uint startIndex = downPass != 0u ? index : prevIndex + 1u;

            const uint willFindPair = (1u - isStartHandle) ^ downPass;

            // Up sweeps sweep against the previous sorted handle list, down
            // sweeps against the new one. This avoids missing any pairs.
            const uint startEndAccum = isStartHandle != 0u
                ? (downPass != 0u ? endPtHist1 : endPtHist0)
                : (downPass != 0u ? startPtHist1 : startPtHist0);
            const uint startEndHandles = isStartHandle != 0u
                ? (downPass != 0u ? endPtHandles1 : endPtHandles0)
                : (downPass != 0u ? startPtHandles1 : startPtHandles0);

            const uint handleIndex = pxgArenaU(startEndAccum + startIndex * 4u) + offset;
            otherHandle = pxgArenaU(startEndHandles + handleIndex * 4u);

            const uint otherGroupId = pxgArenaU(groupIds + otherHandle * 4u);
            const uint otherEnvId = envIds != 0u ? pxgArenaU(envIds + otherHandle * 4u) : PXG_MAX_U32;
            if (pxgBpFiltering(groupId, otherGroupId, envId, otherEnvId))
            {
                // Found/lost logic is inverted between up and down sweeps, so
                // swap the new/old bounds to keep the overlap logic correct.
                const uint aabbs0 = willFindPair != 0u ? newIntegerBounds : oldIntegerBounds;
                const uint aabbs1 = willFindPair != 0u ? oldIntegerBounds : newIntegerBounds;

                const PxgIntegerAABB aabb = pxgArenaLdIntegerAABB(aabbs0 + handle * PXG_BP_AABB_STRIDE);
                const PxgIntegerAABB oldAABB = pxgArenaLdIntegerAABB(aabbs1 + handle * PXG_BP_AABB_STRIDE);

                const PxgIntegerAABB otherAABB = pxgArenaLdIntegerAABB(aabbs0 + otherHandle * PXG_BP_AABB_STRIDE);
                const PxgIntegerAABB otherOldAABB =
                    pxgArenaLdIntegerAABB(aabbs1 + otherHandle * PXG_BP_AABB_STRIDE);

                if (aabb.intersects(otherAABB) && !oldAABB.intersects1D(otherOldAABB, axis))
                {
                    if (!pxgBpIsSeparatedBeforeAxis(axis, oldAABB, otherOldAABB))
                    {
                        foundOrLostID = 1u - willFindPair;
                        foundOrLostPair = 1u;
                    }
                }
            }
        }

        const uint val0 = foundOrLostID == 0u ? foundOrLostPair : 0u;
        const uint val1 = foundOrLostID == 0u ? 0u : foundOrLostPair;

        const uint res0 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, val0, val0);
        pxgBpIncSapFoundLostAccumulator[tid.x] = res0;
        const uint res1 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, val1, val1);
        pxgBpIncSapFoundLostAccumulator[256u + tid.x] = res1;

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgBpIncSapFoundAccum[warpIndex] = res0 + val0;
            pxgBpIncSapFoundAccum[8u + warpIndex] = res1 + val1;
        }

        GroupMemoryBarrierWithGroupSync();

        if (tid.x < 2u)
        {
            const uint base = tid.x * 8u;
            uint totalAccum = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v = pxgBpIncSapFoundAccum[base + w];
                pxgBpIncSapFoundAccum[base + w] = totalAccum;
                totalAccum += v;
            }
            if (totalAccum > 0u)
            {
                // sharedFoundPairIndex@260, sharedLostPairIndex@264.
                pxgBpIncSapBaseWriteIndex[tid.x] =
                    pxgArenaAtomicAddU(bpDesc + (tid.x == 0u ? 260u : 264u), totalAccum);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (foundOrLostPair != 0u)
        {
            const uint writeIndex = pxgBpIncSapBaseWriteIndex[foundOrLostID] +
                pxgBpIncSapFoundLostAccumulator[foundOrLostID * 256u + tid.x] +
                pxgBpIncSapFoundAccum[foundOrLostID * 8u + warpIndex];

            if (writeIndex < max_found_lost_pair)
            {
                if (foundOrLostID == 0u)
                    pxgBpUpdatePairWgsl(handle, otherHandle, foundPairReport, writeIndex);
                else
                    pxgBpUpdatePairWgsl(handle, otherHandle, lostPairReport, writeIndex);
            }
        }

        // Make sure all writes complete before the next loop iteration.
        GroupMemoryBarrierWithGroupSync();
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void performIncrementalSAP(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_INCREMENTAL_SAP / WARP_SIZE

    const uint numHandles = bpDesc->numPreviousHandles;
    const uint nbProjections = numHandles * 2u;

    const uint max_found_lost_pair = bpDesc->max_found_lost_pairs;

    uint* groupIds = bpDesc->updateData_groups;
    uint* envIds = bpDesc->updateData_envIDs;

    // Loop over all 3 axes, do incremental swaps, produce results.
    uint nbBlocksProcessed = 0u;
    uint blockId = gid.x;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    const uint axis = gid.y;
    {
        const uint totalCmpsThisAxis = bpDesc->totalIncrementalComparisons[axis];
        const uint nbBlocksRequired = (totalCmpsThisAxis + 256u - 1u) / 256u;
        const uint blockStartIndex = nbBlocksProcessed;
        const uint blockEndIndex = blockStartIndex + nbBlocksRequired;
        uint* histogram = bpDesc->incrementalComparisons[axis];

        uint* boxRanks = bpDesc->boxProjectionRanks[axis];
        uint* sortedHandles = bpDesc->boxHandles[0][axis];

        for (; blockId < blockEndIndex; blockId += gridBlocks)
        {
            const uint workId = (blockId - blockStartIndex) * 256u + tid.x;

            uint handle = 0xFFFFFFFFu;
            uint otherHandle = 0xFFFFFFFFu;
            uint foundOrLostID = 0u;
            uint foundOrLostPair = 0u;
            uint downPass = 0u;
            if (workId < totalCmpsThisAxis)
            {
                // Stage 1: work out which projection we're processing.
                const uint index = pxgBpBinarySearchU32(histogram, nbProjections, workId);

                const uint sortedHandle = sortedHandles[index];

                const uint isStartHandle = pxgBpIsStartProjection(sortedHandle) ? 1u : 0u;

                handle = pxgBpGetHandle(sortedHandle);

                const uint groupId = groupIds[handle];
                const uint envId = envIds != nullptr ? envIds[handle] : PXG_MAX_U32;

                const uint offset = workId - histogram[index];

                const uint prevIndex = boxRanks[index];

                downPass = prevIndex > index ? 1u : 0u;

                const uint startIndex = downPass != 0u ? index : prevIndex + 1u;

                const uint willFindPair = (1u - isStartHandle) ^ downPass;

                // Up sweeps sweep against the previous sorted handle list, down
                // sweeps against the new one. This avoids missing any pairs.
                uint* startEndAccum = isStartHandle != 0u
                    ? bpDesc->endPtHistogram[downPass][axis]
                    : bpDesc->startPtHistogram[downPass][axis];
                uint* startEndHandles = isStartHandle != 0u
                    ? bpDesc->endPointHandles[downPass][axis]
                    : bpDesc->startPointHandles[downPass][axis];

                const uint handleIndex = startEndAccum[startIndex] + offset;
                otherHandle = startEndHandles[handleIndex];

                const uint otherGroupId = groupIds[otherHandle];
                const uint otherEnvId = envIds != nullptr ? envIds[otherHandle] : PXG_MAX_U32;
                if (pxgBpFiltering(groupId, otherGroupId, envId, otherEnvId))
                {
                    // Found/lost logic is inverted between up and down sweeps, so
                    // swap the new/old bounds to keep the overlap logic correct.
                    PxgIntegerAABB* aabbs0 = willFindPair != 0u ? bpDesc->newIntegerBounds : bpDesc->oldIntegerBounds;
                    PxgIntegerAABB* aabbs1 = willFindPair != 0u ? bpDesc->oldIntegerBounds : bpDesc->newIntegerBounds;

                    const PxgIntegerAABB aabb = aabbs0[handle];
                    const PxgIntegerAABB oldAABB = aabbs1[handle];

                    const PxgIntegerAABB otherAABB = aabbs0[otherHandle];
                    const PxgIntegerAABB otherOldAABB = aabbs1[otherHandle];

                    if (aabb.intersects(otherAABB) && !oldAABB.intersects1D(otherOldAABB, axis))
                    {
                        if (!pxgBpIsSeparatedBeforeAxis(axis, oldAABB, otherOldAABB))
                        {
                            foundOrLostID = 1u - willFindPair;
                            foundOrLostPair = 1u;
                        }
                    }
                }
            }

            const uint val0 = foundOrLostID == 0u ? foundOrLostPair : 0u;
            const uint val1 = foundOrLostID == 0u ? 0u : foundOrLostPair;

            const uint res0 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, val0, val0);
            pxgBpIncSapFoundLostAccumulator[tid.x] = res0;
            const uint res1 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, val1, val1);
            pxgBpIncSapFoundLostAccumulator[256u + tid.x] = res1;

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            {
                pxgBpIncSapFoundAccum[warpIndex] = res0 + val0;
                pxgBpIncSapFoundAccum[8u + warpIndex] = res1 + val1;
            }

            GroupMemoryBarrierWithGroupSync();

            const uint mask_warpIndex = pxgBallot(warpIndex < 2u && threadIndexInWarp < WARP_PERBLOCK_SIZE);
            if (warpIndex < 2u && threadIndexInWarp < WARP_PERBLOCK_SIZE)
            {
                const uint value = pxgBpIncSapFoundAccum[warpIndex * 8u + threadIndexInWarp];

                const uint scanOut = pxgBpWarpScanAdd(WARP_PERBLOCK_SIZE, threadIndexInWarp, value, value);
                pxgBpIncSapFoundAccum[warpIndex * 8u + threadIndexInWarp] = scanOut;
                const uint totalAccum = scanOut + value;

                if (totalAccum > 0u && threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
                {
                    // Atomic add and reserve space.
                    if (warpIndex == 0u)
                        pxgBpIncSapBaseWriteIndex[0] = pxgAtomicAddU32(&bpDesc->sharedFoundPairIndex, totalAccum);
                    else
                        pxgBpIncSapBaseWriteIndex[1] = pxgAtomicAddU32(&bpDesc->sharedLostPairIndex, totalAccum);
                }
            }

            GroupMemoryBarrierWithGroupSync();

            if (foundOrLostPair != 0u)
            {
                const uint writeIndex = pxgBpIncSapBaseWriteIndex[foundOrLostID] +
                    pxgBpIncSapFoundLostAccumulator[foundOrLostID * 256u + tid.x] +
                    pxgBpIncSapFoundAccum[foundOrLostID * 8u + warpIndex];

                if (writeIndex < max_found_lost_pair)
                {
                    if (foundOrLostID == 0u)
                        pxgBpUpdatePair(handle, otherHandle, bpDesc->foundPairReport, writeIndex);
                    else
                        pxgBpUpdatePair(handle, otherHandle, bpDesc->lostPairReport, writeIndex);
                }
            }

            // Make sure all writes complete before the next loop iteration.
            GroupMemoryBarrierWithGroupSync();
        }

        nbBlocksProcessed += nbBlocksRequired;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void generateFoundPairsForNewBoundsRegion(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const uint numHandles = b.numPreviousHandles + b.numCreatedHandles - b.numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    const uint newBounds = b.newIntegerBounds;
    const uint reports = b.foundPairReport;

    const uint WARP_PERBLOCK_SIZE = 8u; // BP_GENERATE_FOUNDPAIR_NEWBOUNDS / WARP_SIZE

    const uint regionRange = b.regionRange;

    const uint boxGroups = b.updateData_groups;
    const uint boxEnvIDs = b.updateData_envIDs;

    const uint boxSapBox1DX = b.boxSapBox1D[PXG_BP_AXIS_X];
    const uint boxHandles = b.boxHandles[0][PXG_BP_AXIS_X];

    const uint warpIndexInBlock = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    const uint overlapChecks = b.overlapChecksRegion;
    const uint overlCheckesSize = b.regionAccumTotal;

    const uint handleRegions = b.overlapChecksHandleRegiones;

    const uint totalPair = pxgWgUniform(b.overlapChecksTotalRegionLo);

    const uint totalBlockRequired = (totalPair + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (gridBlocks - 1u)) / gridBlocks;

    const uint max_found_lost_pair = b.max_found_lost_pairs;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + tid.x + numIterationPerBlock * gid.x * 256u;

        uint foundCount = 0u;

        uint handle = 0xFFFFFFFFu;
        uint otherHandle = 0xFFFFFFFFu;

        if (workIndex < totalPair)
        {
            const uint index = pxgBpBinarySearchPrefixWgsl(overlapChecks, overlCheckesSize, workIndex);

            const PxgHandleRegion hr = pxgArenaLdHandleRegion(handleRegions + index * 8u);
            handle = hr.handleIndex;

            const PxgIntegerRegionWgsl range = pxgArenaLdIntegerRegion(regionRange + handle * PXG_BP_REGION_STRIDE);

            const uint regionIndex = hr.regionIndex;

            const PxgSapBox1D sapBoxX = pxgArenaLdSapBox1D(boxSapBox1DX + handle * PXG_BP_SAPBOX_STRIDE);
            const uint boxStartIndexX = sapBoxX.mMinMax[0];
            const uint boxEndIndexX = sapBoxX.mMinMax[1];

            const bool isNew = pxgBpIsNewProjection(pxgArenaU(boxHandles + boxStartIndexX * 4u));

            const uint offset = workIndex - pxgArenaU(overlapChecks + index * 8u);

            const uint regionStartIndex = isNew
                ? pxgArenaU(b.startRegionsHistogram + (regionIndex + boxStartIndexX + 1u) * 4u)
                : pxgArenaU(b.activeRegionsHistogram + (regionIndex + boxStartIndexX + 1u) * 4u);

            const uint regionEndIndex = isNew
                ? pxgArenaU(b.startRegionsHistogram + (regionIndex + boxEndIndexX) * 4u)
                : pxgArenaU(b.activeRegionsHistogram + (regionIndex + boxEndIndexX) * 4u);

            if (regionEndIndex > regionStartIndex)
            {
                const uint otherIndex = regionStartIndex + offset;

                if (otherIndex < regionEndIndex)
                {
                    const uint group = pxgArenaU(boxGroups + handle * 4u);
                    const uint envID = boxEnvIDs != 0u ? pxgArenaU(boxEnvIDs + handle * 4u) : PXG_MAX_U32;

                    otherHandle = isNew
                        ? pxgArenaU(b.orderedStartRegionHandles + (regionIndex + otherIndex) * 4u)
                        : pxgArenaU(b.orderedActiveRegionHandles + (regionIndex + otherIndex) * 4u);

                    const uint4 minRange = range.minRange;

                    const PxgIntegerRegionWgsl otherRange =
                        pxgArenaLdIntegerRegion(regionRange + otherHandle * PXG_BP_REGION_STRIDE);
                    const uint4 otherMinRange = otherRange.minRange;

                    const uint x = max(minRange.x, otherMinRange.x);
                    const uint y = max(minRange.y, otherMinRange.y);
                    const uint z = max(minRange.z, otherMinRange.z);

                    const uint otherRegionIndex = (x + y * PXG_BP_REGION_SIZE_PER_AXIS +
                                                      z * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS)) *
                        nbProjections;

                    if (regionIndex == otherRegionIndex)
                    {
                        const uint otherGroup = pxgArenaU(boxGroups + otherHandle * 4u);
                        const uint otherEnvID =
                            boxEnvIDs != 0u ? pxgArenaU(boxEnvIDs + otherHandle * 4u) : PXG_MAX_U32;
                        if (pxgBpFiltering(group, otherGroup, envID, otherEnvID))
                        {
                            const PxgIntegerAABB iaabb =
                                pxgArenaLdIntegerAABB(newBounds + handle * PXG_BP_AABB_STRIDE);
                            const PxgIntegerAABB iotherAABB =
                                pxgArenaLdIntegerAABB(newBounds + otherHandle * PXG_BP_AABB_STRIDE);

                            foundCount = iaabb.intersects(iotherAABB) ? 1u : 0u;
                        }
                    }
                }
            }
        }

        const uint res = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, foundCount, foundCount);
        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgBpFoundPairsWarpCount[warpIndexInBlock] = res + foundCount;
        }

        GroupMemoryBarrierWithGroupSync();

        if (tid.x == 0u)
        {
            uint totalOverlapPairs = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v = pxgBpFoundPairsWarpCount[w];
                pxgBpFoundPairsWarpCount[w] = totalOverlapPairs;
                totalOverlapPairs += v;
            }
            if (totalOverlapPairs > 0u)
                pxgBpFoundStartIndex = pxgArenaAtomicAddU(bpDesc + 260u, totalOverlapPairs); // sharedFoundPairIndex
        }

        GroupMemoryBarrierWithGroupSync();

        if (foundCount != 0u)
        {
            const uint foundOffset = res + pxgBpFoundPairsWarpCount[warpIndexInBlock];
            const uint position = pxgBpFoundStartIndex + foundOffset;
            if (position < max_found_lost_pair)
                pxgBpUpdatePairWgsl(handle, otherHandle, reports, position);
        }

        // sFoundPairsWarpCount is read in the next loop iteration.
        GroupMemoryBarrierWithGroupSync();
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void generateFoundPairsForNewBoundsRegion(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numHandles =
        bpDesc->numPreviousHandles + bpDesc->numCreatedHandles - bpDesc->numRemovedHandles;
    const uint nbProjections = numHandles * 2u;

    PxgIntegerAABB* newBounds = bpDesc->newIntegerBounds;
    PxgBroadPhasePair* reports = bpDesc->foundPairReport;

    const uint WARP_PERBLOCK_SIZE = 8u; // BP_GENERATE_FOUNDPAIR_NEWBOUNDS / WARP_SIZE

    PxgIntegerRegion* regionRange = bpDesc->regionRange;

    uint* boxGroups = bpDesc->updateData_groups;
    uint* boxEnvIDs = bpDesc->updateData_envIDs;

    PxgSapBox1D* boxSapBox1DX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];
    uint* boxHandles = bpDesc->boxHandles[0][PXG_BP_AXIS_X];

    const uint warpIndexInBlock = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    uint64_t* overlapChecks = bpDesc->overlapChecksRegion;
    const uint overlCheckesSize = bpDesc->regionAccumTotal;

    PxgHandleRegion* handleRegions = bpDesc->overlapChecksHandleRegiones;

    const uint64_t totalPair = bpDesc->overlapChecksTotalRegion;

    const uint64_t totalBlockRequired = (totalPair + (256u - 1u)) / 256u;
    const uint64_t numIterationPerBlock = (totalBlockRequired + (gridBlocks - 1u)) / uint64_t(gridBlocks);

    const uint max_found_lost_pair = bpDesc->max_found_lost_pairs;

    for (uint64_t i = 0; i < numIterationPerBlock; ++i)
    {
        const uint64_t workIndex =
            i * 256u + uint64_t(tid.x) + numIterationPerBlock * uint64_t(gid.x) * 256u;

        uint foundCount = 0u;

        uint handle = 0xFFFFFFFFu;
        uint otherHandle = 0xFFFFFFFFu;

        if (workIndex < totalPair)
        {
            const uint index = pxgBpBinarySearchU64(overlapChecks, overlCheckesSize, workIndex);

            handle = handleRegions[index].handleIndex;

            const PxgIntegerRegion range = regionRange[handle];

            const uint regionIndex = handleRegions[index].regionIndex;

            const PxgSapBox1D sapBoxX = boxSapBox1DX[handle];
            const uint boxStartIndexX = sapBoxX.mMinMax[0];
            const uint boxEndIndexX = sapBoxX.mMinMax[1];

            const bool isNew = pxgBpIsNewProjection(boxHandles[boxStartIndexX]);

            const uint64_t offset = workIndex - overlapChecks[index];

            const uint regionStartIndex = isNew
                ? bpDesc->startRegionsHistogram[regionIndex + boxStartIndexX + 1u]
                : bpDesc->activeRegionsHistogram[regionIndex + boxStartIndexX + 1u];
            const uint regionEndIndex = isNew
                ? bpDesc->startRegionsHistogram[regionIndex + boxEndIndexX]
                : bpDesc->activeRegionsHistogram[regionIndex + boxEndIndexX];

            if (regionEndIndex > regionStartIndex)
            {
                const uint64_t otherIndex = uint64_t(regionStartIndex) + offset;

                if (otherIndex < uint64_t(regionEndIndex))
                {
                    const uint group = boxGroups[handle];
                    const uint envID = boxEnvIDs != nullptr ? boxEnvIDs[handle] : PXG_MAX_U32;

                    otherHandle = isNew
                        ? bpDesc->orderedStartRegionHandles[uint64_t(regionIndex) + otherIndex]
                        : bpDesc->orderedActiveRegionHandles[uint64_t(regionIndex) + otherIndex];

                    const uint4 minRange = range.minRange;

                    const PxgIntegerRegion otherRange = regionRange[otherHandle];
                    const uint4 otherMinRange = otherRange.minRange;

                    const uint x = max(minRange.x, otherMinRange.x);
                    const uint y = max(minRange.y, otherMinRange.y);
                    const uint z = max(minRange.z, otherMinRange.z);

                    const uint otherRegionIndex = (x + y * PXG_BP_REGION_SIZE_PER_AXIS +
                                                      z * (PXG_BP_REGION_SIZE_PER_AXIS * PXG_BP_REGION_SIZE_PER_AXIS)) *
                        nbProjections;

                    if (regionIndex == otherRegionIndex)
                    {
                        const uint otherGroup = boxGroups[otherHandle];
                        const uint otherEnvID = boxEnvIDs != nullptr ? boxEnvIDs[otherHandle] : PXG_MAX_U32;
                        if (pxgBpFiltering(group, otherGroup, envID, otherEnvID))
                        {
                            const PxgIntegerAABB iaabb = newBounds[handle];
                            const PxgIntegerAABB iotherAABB = newBounds[otherHandle];

                            foundCount = iaabb.intersects(iotherAABB) ? 1u : 0u;
                        }
                    }
                }
            }
        }

        const uint res = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, foundCount, foundCount);
        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgBpFoundPairsWarpCount[warpIndexInBlock] = res + foundCount;
        }

        GroupMemoryBarrierWithGroupSync();

        uint totalRes = 0u;
        uint value = 0u;
        const uint mask_threadIdx = pxgBallot(tid.x < WARP_PERBLOCK_SIZE);
        if (tid.x < WARP_PERBLOCK_SIZE)
        {
            value = pxgBpFoundPairsWarpCount[tid.x];

            totalRes = pxgBpWarpScanAdd(WARP_PERBLOCK_SIZE, threadIndexInWarp, value, value);
            if (threadIndexInWarp < WARP_PERBLOCK_SIZE)
                pxgBpFoundPairsWarpCount[tid.x] = totalRes;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint totalOverlapPairs = totalRes + value;
        if (tid.x == (WARP_PERBLOCK_SIZE - 1u) && totalOverlapPairs > 0u)
            pxgBpFoundStartIndex = pxgAtomicAddU32(&bpDesc->sharedFoundPairIndex, totalOverlapPairs);

        GroupMemoryBarrierWithGroupSync();

        if (foundCount != 0u)
        {
            const uint foundOffset = res + pxgBpFoundPairsWarpCount[warpIndexInBlock];
            const uint position = pxgBpFoundStartIndex + foundOffset;
            if (position < max_found_lost_pair)
                pxgBpUpdatePair(handle, otherHandle, reports, position);
        }

        // sFoundPairsWarpCount is read in the next loop iteration.
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void clearNewFlagLaunch(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numCreatedHandleSize = b.numCreatedHandles;

    const uint createdHandles = b.updateData_createdHandles;

    const uint boxSapBox1DX = b.boxSapBox1D[PXG_BP_AXIS_X];
    const uint boxSapBox1DY = b.boxSapBox1D[PXG_BP_AXIS_Y];
    const uint boxSapBox1DZ = b.boxSapBox1D[PXG_BP_AXIS_Z];

    const uint boxHandlesX = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint boxHandlesY = b.boxHandles[0][PXG_BP_AXIS_Y];
    const uint boxHandlesZ = b.boxHandles[0][PXG_BP_AXIS_Z];

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numCreatedHandleSize; i += stride)
    {
        const uint objectHandle = pxgArenaU(createdHandles + i * 4u);

        const uint startHandle = pxgBpCreateHandle(objectHandle, true, false);
        const uint endHandle = pxgBpCreateHandle(objectHandle, false, false);

        const PxgSapBox1D bx = pxgArenaLdSapBox1D(boxSapBox1DX + objectHandle * PXG_BP_SAPBOX_STRIDE);
        pxgArenaSetU(boxHandlesX + bx.mMinMax[0] * 4u, startHandle);
        pxgArenaSetU(boxHandlesX + bx.mMinMax[1] * 4u, endHandle);

        const PxgSapBox1D by = pxgArenaLdSapBox1D(boxSapBox1DY + objectHandle * PXG_BP_SAPBOX_STRIDE);
        pxgArenaSetU(boxHandlesY + by.mMinMax[0] * 4u, startHandle);
        pxgArenaSetU(boxHandlesY + by.mMinMax[1] * 4u, endHandle);

        const PxgSapBox1D bz = pxgArenaLdSapBox1D(boxSapBox1DZ + objectHandle * PXG_BP_SAPBOX_STRIDE);
        pxgArenaSetU(boxHandlesZ + bz.mMinMax[0] * 4u, startHandle);
        pxgArenaSetU(boxHandlesZ + bz.mMinMax[1] * 4u, endHandle);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void clearNewFlagLaunch(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numCreatedHandleSize = bpDesc->numCreatedHandles;

    uint* createdHandles = bpDesc->updateData_createdHandles;

    PxgSapBox1D* boxSapBox1DX = bpDesc->boxSapBox1D[PXG_BP_AXIS_X];
    PxgSapBox1D* boxSapBox1DY = bpDesc->boxSapBox1D[PXG_BP_AXIS_Y];
    PxgSapBox1D* boxSapBox1DZ = bpDesc->boxSapBox1D[PXG_BP_AXIS_Z];

    uint* boxHandlesX = bpDesc->boxHandles[0][PXG_BP_AXIS_X];
    uint* boxHandlesY = bpDesc->boxHandles[0][PXG_BP_AXIS_Y];
    uint* boxHandlesZ = bpDesc->boxHandles[0][PXG_BP_AXIS_Z];

    const uint stride = 256u * gridBlocks;
    for (uint i = tid.x; i < numCreatedHandleSize; i += stride)
    {
        const uint objectHandle = createdHandles[i];

        const uint startHandle = pxgBpCreateHandle(objectHandle, true, false);
        const uint endHandle = pxgBpCreateHandle(objectHandle, false, false);

        boxHandlesX[boxSapBox1DX[objectHandle].mMinMax[0]] = startHandle;
        boxHandlesX[boxSapBox1DX[objectHandle].mMinMax[1]] = endHandle;

        boxHandlesY[boxSapBox1DY[objectHandle].mMinMax[0]] = startHandle;
        boxHandlesY[boxSapBox1DY[objectHandle].mMinMax[1]] = endHandle;

        boxHandlesZ[boxSapBox1DZ[objectHandle].mMinMax[0]] = startHandle;
        boxHandlesZ[boxSapBox1DZ[objectHandle].mMinMax[1]] = endHandle;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeIncrementalComparisonHistograms_Stage1(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS1 / WARP_SIZE

    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const uint numHandles = pxgWgUniform(b.numPreviousHandles);
    const uint nbProjections = numHandles * 2u;

    const uint projectionRanks0 = b.boxProjectionRanks[PXG_BP_AXIS_X];
    const uint projectionRanks1 = b.boxProjectionRanks[PXG_BP_AXIS_Y];
    const uint projectionRanks2 = b.boxProjectionRanks[PXG_BP_AXIS_Z];

    const uint sortedHandles0 = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint sortedHandles1 = b.boxHandles[0][PXG_BP_AXIS_Y];
    const uint sortedHandles2 = b.boxHandles[0][PXG_BP_AXIS_Z];

    const uint incComparisons0 = b.incrementalComparisons[PXG_BP_AXIS_X];
    const uint incComparisons1 = b.incrementalComparisons[PXG_BP_AXIS_Y];
    const uint incComparisons2 = b.incrementalComparisons[PXG_BP_AXIS_Z];

    if (tid.x == 4u)
    {
        pxgBpIncCmpAccum0 = 0u;
        pxgBpIncCmpAccum1 = 0u;
        pxgBpIncCmpAccum2 = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint nbBlocksRequired = (nbProjections + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        uint comparisons0 = 0u;
        uint comparisons1 = 0u;
        uint comparisons2 = 0u;

        const int blockId = int(gid.x * nbIterationsPerBlock + i);
        const int readIdx = blockId * 256 + int(tid.x);

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);

            // Ranks view all 3 axes as a single flattened array.
            const uint rank0 = pxgArenaU(projectionRanks0 + readIdxU * 4u);
            const uint rank1 = pxgArenaU(projectionRanks1 + readIdxU * 4u);
            const uint rank2 = pxgArenaU(projectionRanks2 + readIdxU * 4u);

            const uint sortedHandle0 = pxgArenaU(sortedHandles0 + readIdxU * 4u);
            const uint sortedHandle1 = pxgArenaU(sortedHandles1 + readIdxU * 4u);
            const uint sortedHandle2 = pxgArenaU(sortedHandles2 + readIdxU * 4u);

            const uint isDownPass0 = readIdxU <= rank0 ? 1u : 0u;
            const uint isDownPass1 = readIdxU <= rank1 ? 1u : 0u;
            const uint isDownPass2 = readIdxU <= rank2 ? 1u : 0u;

            const uint isStartHandle0 = pxgBpIsStartProjection(sortedHandle0) ? 1u : 0u;
            const uint isStartHandle1 = pxgBpIsStartProjection(sortedHandle1) ? 1u : 0u;
            const uint isStartHandle2 = pxgBpIsStartProjection(sortedHandle2) ? 1u : 0u;

            // When processing the previous list, clamp rank within the size of
            // the previous list to avoid overrunning a buffer.
            const uint start0 = isDownPass0 != 0u ? readIdxU : rank0 + 1u;
            const uint end0 = isDownPass0 != 0u ? min(rank0, nbProjections - 1u) : readIdxU;
            const uint start1 = isDownPass1 != 0u ? readIdxU : rank1 + 1u;
            const uint end1 = isDownPass1 != 0u ? min(rank1, nbProjections - 1u) : readIdxU;
            const uint start2 = isDownPass2 != 0u ? readIdxU : rank2 + 1u;
            const uint end2 = isDownPass2 != 0u ? min(rank2, nbProjections - 1u) : readIdxU;

            const uint startEndAccum0 = isStartHandle0 != 0u
                ? b.endPtHistogram[isDownPass0][0u]
                : b.startPtHistogram[isDownPass0][0u];
            const uint startEndAccum1 = isStartHandle1 != 0u
                ? b.endPtHistogram[isDownPass1][1u]
                : b.startPtHistogram[isDownPass1][1u];
            const uint startEndAccum2 = isStartHandle2 != 0u
                ? b.endPtHistogram[isDownPass2][2u]
                : b.startPtHistogram[isDownPass2][2u];

            // New projections are excluded from the incremental SAP.
            if (!pxgBpIsDeletedProjection(sortedHandle0))
                comparisons0 =
                    pxgArenaU(startEndAccum0 + end0 * 4u) - pxgArenaU(startEndAccum0 + start0 * 4u);
            if (!pxgBpIsDeletedProjection(sortedHandle1))
                comparisons1 =
                    pxgArenaU(startEndAccum1 + end1 * 4u) - pxgArenaU(startEndAccum1 + start1 * 4u);
            if (!pxgBpIsDeletedProjection(sortedHandle2))
                comparisons2 =
                    pxgArenaU(startEndAccum2 + end2 * 4u) - pxgArenaU(startEndAccum2 + start2 * 4u);
        }

        const uint res0 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons0, comparisons0);
        const uint res1 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons1, comparisons1);
        const uint res2 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons2, comparisons2);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgBpIncCmpBlockAccum0[warpIndex] = res0 + comparisons0;
            pxgBpIncCmpBlockAccum1[warpIndex] = res1 + comparisons1;
            pxgBpIncCmpBlockAccum2[warpIndex] = res2 + comparisons2;
        }

        const uint accum0 = pxgBpIncCmpAccum0;
        const uint accum1 = pxgBpIncCmpAccum1;
        const uint accum2 = pxgBpIncCmpAccum2;

        GroupMemoryBarrierWithGroupSync();

        if (tid.x == 0u)
        {
            uint sum0 = 0u;
            uint sum1 = 0u;
            uint sum2 = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v0 = pxgBpIncCmpBlockAccum0[w];
                pxgBpIncCmpBlockAccum0[w] = sum0;
                sum0 += v0;

                const uint v1 = pxgBpIncCmpBlockAccum1[w];
                pxgBpIncCmpBlockAccum1[w] = sum1;
                sum1 += v1;

                const uint v2 = pxgBpIncCmpBlockAccum2[w];
                pxgBpIncCmpBlockAccum2[w] = sum2;
                sum2 += v2;
            }
            pxgBpIncCmpAccum0 += sum0;
            pxgBpIncCmpAccum1 += sum1;
            pxgBpIncCmpAccum2 += sum2;
        }

        GroupMemoryBarrierWithGroupSync();

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);
            pxgArenaSetU(incComparisons0 + readIdxU * 4u, accum0 + res0 + pxgBpIncCmpBlockAccum0[warpIndex]);
            pxgArenaSetU(incComparisons1 + readIdxU * 4u, accum1 + res1 + pxgBpIncCmpBlockAccum1[warpIndex]);
            pxgArenaSetU(incComparisons2 + readIdxU * 4u, accum2 + res2 + pxgBpIncCmpBlockAccum2[warpIndex]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid.x == 0u)
    {
        pxgArenaSetU(b.incrementalBlockComparisons[0] + gid.x * 4u, pxgBpIncCmpAccum0);
        pxgArenaSetU(b.incrementalBlockComparisons[1] + gid.x * 4u, pxgBpIncCmpAccum1);
        pxgArenaSetU(b.incrementalBlockComparisons[2] + gid.x * 4u, pxgBpIncCmpAccum2);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeIncrementalComparisonHistograms_Stage1(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint WARP_PERBLOCK_SIZE = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS1 / WARP_SIZE

    const uint numHandles = bpDesc->numPreviousHandles;
    const uint nbProjections = numHandles * 2u;

    uint* projectionRanks0 = bpDesc->boxProjectionRanks[PXG_BP_AXIS_X];
    uint* projectionRanks1 = bpDesc->boxProjectionRanks[PXG_BP_AXIS_Y];
    uint* projectionRanks2 = bpDesc->boxProjectionRanks[PXG_BP_AXIS_Z];

    uint* sortedHandles0 = bpDesc->boxHandles[0][PXG_BP_AXIS_X];
    uint* sortedHandles1 = bpDesc->boxHandles[0][PXG_BP_AXIS_Y];
    uint* sortedHandles2 = bpDesc->boxHandles[0][PXG_BP_AXIS_Z];

    uint* incComparisons0 = bpDesc->incrementalComparisons[PXG_BP_AXIS_X];
    uint* incComparisons1 = bpDesc->incrementalComparisons[PXG_BP_AXIS_Y];
    uint* incComparisons2 = bpDesc->incrementalComparisons[PXG_BP_AXIS_Z];

    if (tid.x == 4u)
    {
        pxgBpIncCmpAccum0 = 0u;
        pxgBpIncCmpAccum1 = 0u;
        pxgBpIncCmpAccum2 = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint nbBlocksRequired = (nbProjections + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        uint comparisons0 = 0u;
        uint comparisons1 = 0u;
        uint comparisons2 = 0u;

        const int blockId = int(gid.x * nbIterationsPerBlock + i);
        const int readIdx = blockId * 256 + int(tid.x);

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);

            // Ranks view all 3 axes as a single flattened array.
            const uint rank0 = projectionRanks0[readIdxU];
            const uint rank1 = projectionRanks1[readIdxU];
            const uint rank2 = projectionRanks2[readIdxU];

            const uint sortedHandle0 = sortedHandles0[readIdxU];
            const uint sortedHandle1 = sortedHandles1[readIdxU];
            const uint sortedHandle2 = sortedHandles2[readIdxU];

            const uint isDownPass0 = readIdxU <= rank0 ? 1u : 0u;
            const uint isDownPass1 = readIdxU <= rank1 ? 1u : 0u;
            const uint isDownPass2 = readIdxU <= rank2 ? 1u : 0u;

            const uint isStartHandle0 = pxgBpIsStartProjection(sortedHandle0) ? 1u : 0u;
            const uint isStartHandle1 = pxgBpIsStartProjection(sortedHandle1) ? 1u : 0u;
            const uint isStartHandle2 = pxgBpIsStartProjection(sortedHandle2) ? 1u : 0u;

            // When processing the previous list, clamp rank within the size of
            // the previous list to avoid overrunning a buffer.
            const uint start0 = isDownPass0 != 0u ? readIdxU : rank0 + 1u;
            const uint end0 = isDownPass0 != 0u ? min(rank0, nbProjections - 1u) : readIdxU;
            const uint start1 = isDownPass1 != 0u ? readIdxU : rank1 + 1u;
            const uint end1 = isDownPass1 != 0u ? min(rank1, nbProjections - 1u) : readIdxU;
            const uint start2 = isDownPass2 != 0u ? readIdxU : rank2 + 1u;
            const uint end2 = isDownPass2 != 0u ? min(rank2, nbProjections - 1u) : readIdxU;

            uint* startEndAccum0 = isStartHandle0 != 0u
                ? bpDesc->endPtHistogram[isDownPass0][0u]
                : bpDesc->startPtHistogram[isDownPass0][0u];
            uint* startEndAccum1 = isStartHandle1 != 0u
                ? bpDesc->endPtHistogram[isDownPass1][1u]
                : bpDesc->startPtHistogram[isDownPass1][1u];
            uint* startEndAccum2 = isStartHandle2 != 0u
                ? bpDesc->endPtHistogram[isDownPass2][2u]
                : bpDesc->startPtHistogram[isDownPass2][2u];

            // New projections are excluded from the incremental SAP.
            if (!pxgBpIsDeletedProjection(sortedHandle0))
                comparisons0 = startEndAccum0[end0] - startEndAccum0[start0];
            if (!pxgBpIsDeletedProjection(sortedHandle1))
                comparisons1 = startEndAccum1[end1] - startEndAccum1[start1];
            if (!pxgBpIsDeletedProjection(sortedHandle2))
                comparisons2 = startEndAccum2[end2] - startEndAccum2[start2];
        }

        const uint res0 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons0, comparisons0);
        const uint res1 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons1, comparisons1);
        const uint res2 = pxgBpWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, comparisons2, comparisons2);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgBpIncCmpBlockAccum0[warpIndex] = res0 + comparisons0;
            pxgBpIncCmpBlockAccum1[warpIndex] = res1 + comparisons1;
            pxgBpIncCmpBlockAccum2[warpIndex] = res2 + comparisons2;
        }

        const uint accum0 = pxgBpIncCmpAccum0;
        const uint accum1 = pxgBpIncCmpAccum1;
        const uint accum2 = pxgBpIncCmpAccum2;

        GroupMemoryBarrierWithGroupSync();

        if (tid.x == 0u)
        {
            uint sum0 = 0u;
            uint sum1 = 0u;
            uint sum2 = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint v0 = pxgBpIncCmpBlockAccum0[w];
                pxgBpIncCmpBlockAccum0[w] = sum0;
                sum0 += v0;

                const uint v1 = pxgBpIncCmpBlockAccum1[w];
                pxgBpIncCmpBlockAccum1[w] = sum1;
                sum1 += v1;

                const uint v2 = pxgBpIncCmpBlockAccum2[w];
                pxgBpIncCmpBlockAccum2[w] = sum2;
                sum2 += v2;
            }
            pxgBpIncCmpAccum0 += sum0;
            pxgBpIncCmpAccum1 += sum1;
            pxgBpIncCmpAccum2 += sum2;
        }

        GroupMemoryBarrierWithGroupSync();

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);
            incComparisons0[readIdxU] = accum0 + res0 + pxgBpIncCmpBlockAccum0[warpIndex];
            incComparisons1[readIdxU] = accum1 + res1 + pxgBpIncCmpBlockAccum1[warpIndex];
            incComparisons2[readIdxU] = accum2 + res2 + pxgBpIncCmpBlockAccum2[warpIndex];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    GroupMemoryBarrierWithGroupSync();

    if (tid.x == 0u)
    {
        bpDesc->incrementalBlockComparisons[0][gid.x] = pxgBpIncCmpAccum0;
        bpDesc->incrementalBlockComparisons[1][gid.x] = pxgBpIncCmpAccum1;
        bpDesc->incrementalBlockComparisons[2][gid.x] = pxgBpIncCmpAccum2;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeIncrementalComparisonHistograms_Stage2(uint bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint numHandles = b.numPreviousHandles;
    const uint nbProjections = numHandles * 2u;

    const uint incComparisons0 = b.incrementalComparisons[0];
    const uint incComparisons1 = b.incrementalComparisons[1];
    const uint incComparisons2 = b.incrementalComparisons[2];

    const uint incBlockComparisons0 = b.incrementalBlockComparisons[0];
    const uint incBlockComparisons1 = b.incrementalBlockComparisons[1];
    const uint incBlockComparisons2 = b.incrementalBlockComparisons[2];

    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    if (tid.x == 0u)
    {
        uint sum0 = 0u;
        uint sum1 = 0u;
        uint sum2 = 0u;
        for (uint bIdx = 0u; bIdx < PXG_BP_BLOCK_SIZE; ++bIdx)
        {
            const uint v0 = pxgArenaU(incBlockComparisons0 + bIdx * 4u);
            pxgBpIncCmp2BlockAccum0[bIdx] = sum0;
            sum0 += v0;

            const uint v1 = pxgArenaU(incBlockComparisons1 + bIdx * 4u);
            pxgBpIncCmp2BlockAccum1[bIdx] = sum1;
            sum1 += v1;

            const uint v2 = pxgArenaU(incBlockComparisons2 + bIdx * 4u);
            pxgBpIncCmp2BlockAccum2[bIdx] = sum2;
            sum2 += v2;
        }
        if (gid.x == 0u)
        {
            // totalIncrementalComparisons[0..2] at x64 offsets 912, 916, 920.
            pxgArenaSetU(bpDesc + 912u, sum0);
            pxgArenaSetU(bpDesc + 916u, sum1);
            pxgArenaSetU(bpDesc + 920u, sum2);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint nbBlocksRequired = (nbProjections + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockAccumulation0 = pxgBpIncCmp2BlockAccum0[gid.x];
    const uint blockAccumulation1 = pxgBpIncCmp2BlockAccum1[gid.x];
    const uint blockAccumulation2 = pxgBpIncCmp2BlockAccum2[gid.x];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const int blockId = int(gid.x * nbIterationsPerBlock + i);
        const int readIdx = blockId * 256 + int(tid.x);

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);
            pxgArenaSetU(incComparisons0 + readIdxU * 4u,
                pxgArenaU(incComparisons0 + readIdxU * 4u) + blockAccumulation0);
            pxgArenaSetU(incComparisons1 + readIdxU * 4u,
                pxgArenaU(incComparisons1 + readIdxU * 4u) + blockAccumulation1);
            pxgArenaSetU(incComparisons2 + readIdxU * 4u,
                pxgArenaU(incComparisons2 + readIdxU * 4u) + blockAccumulation2);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeIncrementalComparisonHistograms_Stage2(PxgBroadPhaseDesc* bpDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint numHandles = bpDesc->numPreviousHandles;
    const uint nbProjections = numHandles * 2u;

    uint* incComparisons0 = bpDesc->incrementalComparisons[0];
    uint* incComparisons1 = bpDesc->incrementalComparisons[1];
    uint* incComparisons2 = bpDesc->incrementalComparisons[2];

    uint* incBlockComparisons0 = bpDesc->incrementalBlockComparisons[0];
    uint* incBlockComparisons1 = bpDesc->incrementalBlockComparisons[1];
    uint* incBlockComparisons2 = bpDesc->incrementalBlockComparisons[2];

    const uint warpIndex = tid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);

    if (warpIndex == 0u)
    {
        const uint mask_threadIndexInWarp = pxgBallot(threadIndexInWarp < PXG_BP_BLOCK_SIZE);
        if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
        {
            const uint val = incBlockComparisons0[threadIndexInWarp];

            const uint res = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, val, val);
            pxgBpIncCmp2BlockAccum0[threadIndexInWarp] = res;
            if (threadIndexInWarp == (PXG_BP_BLOCK_SIZE - 1u) && gid.x == 0u)
                bpDesc->totalIncrementalComparisons[0] = res + val;
        }
    }
    else if (warpIndex == 1u)
    {
        const uint mask_threadIndexInWarp = pxgBallot(threadIndexInWarp < PXG_BP_BLOCK_SIZE);
        if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
        {
            const uint val = incBlockComparisons1[threadIndexInWarp];

            const uint res = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, val, val);
            pxgBpIncCmp2BlockAccum1[threadIndexInWarp] = res;
            if (threadIndexInWarp == (PXG_BP_BLOCK_SIZE - 1u) && gid.x == 0u)
                bpDesc->totalIncrementalComparisons[1] = res + val;
        }
    }
    else if (warpIndex == 2u)
    {
        const uint mask_threadIndexInWarp = pxgBallot(threadIndexInWarp < PXG_BP_BLOCK_SIZE);
        if (threadIndexInWarp < PXG_BP_BLOCK_SIZE)
        {
            const uint val = incBlockComparisons2[threadIndexInWarp];

            const uint res = pxgBpWarpScanAdd(PXG_BP_BLOCK_SIZE, threadIndexInWarp, val, val);
            pxgBpIncCmp2BlockAccum2[threadIndexInWarp] = res;
            if (threadIndexInWarp == (PXG_BP_BLOCK_SIZE - 1u) && gid.x == 0u)
                bpDesc->totalIncrementalComparisons[2] = res + val;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint nbBlocksRequired = (nbProjections + 256u - 1u) / 256u;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockAccumulation0 = pxgBpIncCmp2BlockAccum0[gid.x];
    const uint blockAccumulation1 = pxgBpIncCmp2BlockAccum1[gid.x];
    const uint blockAccumulation2 = pxgBpIncCmp2BlockAccum2[gid.x];

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const int blockId = int(gid.x * nbIterationsPerBlock + i);
        const int readIdx = blockId * 256 + int(tid.x);

        if (readIdx < int(nbProjections))
        {
            const uint readIdxU = uint(readIdx);
            incComparisons0[readIdxU] = incComparisons0[readIdxU] + blockAccumulation0;
            incComparisons1[readIdxU] = incComparisons1[readIdxU] + blockAccumulation1;
            incComparisons2[readIdxU] = incComparisons2[readIdxU] + blockAccumulation2;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void initializeRadixRanks(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint nbProjections = b.numPreviousHandles * 2u;
    const uint nbProjectionsOver4 = (nbProjections + 3u) / 4u;

    const uint globalThreadIdx = tid.x;

    const uint projectionRanksX = b.boxProjectionRanks[0];
    const uint projectionRanksY = b.boxProjectionRanks[1];
    const uint projectionRanksZ = b.boxProjectionRanks[2];

    const uint stride = 256u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbProjectionsOver4; i += stride)
    {
        const uint fourI = 4u * i;
        const uint4 ranks = uint4(fourI, fourI + 1u, fourI + 2u, fourI + 3u);
        pxgArenaStUint4(projectionRanksX + i * 16u, ranks);
        pxgArenaStUint4(projectionRanksY + i * 16u, ranks);
        pxgArenaStUint4(projectionRanksZ + i * 16u, ranks);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void initializeRadixRanks(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint nbProjections = bpDesc->numPreviousHandles * 2u;
    const uint nbProjectionsOver4 = (nbProjections + 3u) / 4u;

    const uint globalThreadIdx = tid.x;

    uint4* projectionRanksX = (uint4*)(bpDesc->boxProjectionRanks[0]);
    uint4* projectionRanksY = (uint4*)(bpDesc->boxProjectionRanks[1]);
    uint4* projectionRanksZ = (uint4*)(bpDesc->boxProjectionRanks[2]);

    const uint stride = 256u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbProjectionsOver4; i += stride)
    {
        const uint fourI = 4u * i;
        projectionRanksX[i] = uint4(fourI, fourI + 1u, fourI + 2u, fourI + 3u);
        projectionRanksY[i] = uint4(fourI, fourI + 1u, fourI + 2u, fourI + 3u);
        projectionRanksZ[i] = uint4(fourI, fourI + 1u, fourI + 2u, fourI + 3u);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void updateHandles(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint nbProjections = b.numPreviousHandles * 2u;

    const uint globalThreadIdx = tid.x;

    const uint handlesX = b.boxHandles[0][PXG_BP_AXIS_X];
    const uint handlesY = b.boxHandles[0][PXG_BP_AXIS_Y];
    const uint handlesZ = b.boxHandles[0][PXG_BP_AXIS_Z];

    const uint tmpHandlesX = b.boxHandles[1][PXG_BP_AXIS_X];
    const uint tmpHandlesY = b.boxHandles[1][PXG_BP_AXIS_Y];
    const uint tmpHandlesZ = b.boxHandles[1][PXG_BP_AXIS_Z];

    const uint projectionRanksX = b.boxProjectionRanks[PXG_BP_AXIS_X];
    const uint projectionRanksY = b.boxProjectionRanks[PXG_BP_AXIS_Y];
    const uint projectionRanksZ = b.boxProjectionRanks[PXG_BP_AXIS_Z];

    const uint stride = 256u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbProjections; i += stride)
    {
        const uint projX = pxgArenaU(projectionRanksX + i * 4u);
        const uint projY = pxgArenaU(projectionRanksY + i * 4u);
        const uint projZ = pxgArenaU(projectionRanksZ + i * 4u);

        pxgArenaSetU(handlesX + i * 4u, pxgArenaU(tmpHandlesX + projX * 4u));
        pxgArenaSetU(handlesY + i * 4u, pxgArenaU(tmpHandlesY + projY * 4u));
        pxgArenaSetU(handlesZ + i * 4u, pxgArenaU(tmpHandlesZ + projZ * 4u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void updateHandles(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint nbProjections = bpDesc->numPreviousHandles * 2u;

    const uint globalThreadIdx = tid.x;

    uint* handlesX = bpDesc->boxHandles[0][PXG_BP_AXIS_X];
    uint* handlesY = bpDesc->boxHandles[0][PXG_BP_AXIS_Y];
    uint* handlesZ = bpDesc->boxHandles[0][PXG_BP_AXIS_Z];

    uint* tmpHandlesX = bpDesc->boxHandles[1][PXG_BP_AXIS_X];
    uint* tmpHandlesY = bpDesc->boxHandles[1][PXG_BP_AXIS_Y];
    uint* tmpHandlesZ = bpDesc->boxHandles[1][PXG_BP_AXIS_Z];

    uint* projectionRanksX = bpDesc->boxProjectionRanks[PXG_BP_AXIS_X];
    uint* projectionRanksY = bpDesc->boxProjectionRanks[PXG_BP_AXIS_Y];
    uint* projectionRanksZ = bpDesc->boxProjectionRanks[PXG_BP_AXIS_Z];

    const uint stride = 256u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbProjections; i += stride)
    {
        const uint projX = projectionRanksX[i];
        const uint projY = projectionRanksY[i];
        const uint projZ = projectionRanksZ[i];

        handlesX[i] = tmpHandlesX[projX];
        handlesY[i] = tmpHandlesY[projY];
        handlesZ[i] = tmpHandlesZ[projZ];
    }
}
#endif

// aggFoundPairs blockIdx.y == 0, aggLostPairs blockIdx.y == 2
// actorFoundPairs blockIdx.y == 1, actorLostPairs blockIdx.y == 3
#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateReportsStage_1(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint nbPairs = pxgWgUniform((gid.y / 2u == 0u) ? b.sharedFoundPairIndex : b.sharedLostPairIndex);

    const uint pairs = (gid.y / 2u == 0u) ? b.foundPairReport : b.lostPairReport;

    const bool outputAggReport = ((gid.y % 2u) == 0u);

    const uint maxPairs = b.max_found_lost_pairs;
    const uint nbPairsSafe = min(nbPairs, maxPairs);

    const uint volumeData = b.aabbMngr_volumeData;

    const uint warpPerBlock = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS1 / WARP_SIZE

    const uint block_size = 32u; // PxgBPKernelGridDim::BP_COMPUTE_INCREMENTAL_CMP_COUNTS1

    const uint totalBlockRequired = (nbPairs + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == (PXG_WARP_SIZE - 1u))
        pxgBpReportAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        bool isAgg = false;
        bool isActor = false;

        if (workIndex < nbPairsSafe)
        {
            const PxgBroadPhasePair pair =
                pxgArenaLdBroadPhasePair(pairs + workIndex * PXG_BP_PAIR_STRIDE);

            const bool isSingleActorA = volumeData != 0u
                ? pxgVolumeDataIsSingleActorWgsl(pxgArenaLdVolumeData(volumeData + pair.mVolA * 16u))
                : true;
            const bool isSingleActorB = volumeData != 0u
                ? pxgVolumeDataIsSingleActorWgsl(pxgArenaLdVolumeData(volumeData + pair.mVolB * 16u))
                : true;

            if (!(isSingleActorA && isSingleActorB))
                isAgg = true;
            else
                isActor = true;
        }

        // There is an aggregate or an actor.
        const bool valToBallot = outputAggReport ? isAgg : isActor;
        const uint accum = countbits(pxgBallot(valToBallot));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpReportWarpAccum[warpIndex] = accum;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint res = 0u;
            for (uint w = 0u; w < warpPerBlock; ++w)
                res += pxgBpReportWarpAccum[w];
            pxgBpReportAccum += res;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (idx == 0u)
    {
        // aggReportBlock[2]@880, actorReportBlock[2]@896 are arrays of 8-byte pointers.
        if (outputAggReport)
            pxgArenaSetU(pxgArenaU(bpDesc + 880u + (gid.y / 2u) * 8u) + gid.x * 4u, pxgBpReportAccum);
        else
            pxgArenaSetU(pxgArenaU(bpDesc + 896u + (gid.y / 2u) * 8u) + gid.x * 4u, pxgBpReportAccum);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateReportsStage_1(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint nbPairs = (gid.y / 2u == 0u) ? bpDesc->sharedFoundPairIndex : bpDesc->sharedLostPairIndex;

    PxgBroadPhasePair* pairs =
        (gid.y / 2u == 0u) ? bpDesc->foundPairReport : bpDesc->lostPairReport;

    const bool outputAggReport = ((gid.y % 2u) == 0u);

    const uint maxPairs = bpDesc->max_found_lost_pairs;
    const uint nbPairsSafe = min(nbPairs, maxPairs);

    PxgVolumeData* volumeData = bpDesc->aabbMngr_volumeData;

    const uint warpPerBlock = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS1 / WARP_SIZE

    const uint block_size = 32u; // PxgBPKernelGridDim::BP_COMPUTE_INCREMENTAL_CMP_COUNTS1

    const uint totalBlockRequired = (nbPairs + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (block_size - 1u)) / block_size;

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == (PXG_WARP_SIZE - 1u))
        pxgBpReportAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        bool isAgg = false;
        bool isActor = false;

        if (workIndex < nbPairsSafe)
        {
            const PxgBroadPhasePair pair = pairs[workIndex];

            const bool isSingleActorA =
                volumeData != nullptr ? pxgVolumeDataIsSingleActor(volumeData[pair.mVolA]) : true;
            const bool isSingleActorB =
                volumeData != nullptr ? pxgVolumeDataIsSingleActor(volumeData[pair.mVolB]) : true;

            if (!(isSingleActorA && isSingleActorB))
                isAgg = true;
            else
                isActor = true;
        }

        // There is an aggregate or an actor.
        const bool valToBallot = outputAggReport ? isAgg : isActor;
        const uint accum = countbits(pxgBallot(valToBallot));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpReportWarpAccum[warpIndex] = accum;

        GroupMemoryBarrierWithGroupSync();

        const uint mask_idx = pxgBallot(threadIndexInWarp < warpPerBlock);
        if (idx < warpPerBlock)
        {
            const uint value = pxgBpReportWarpAccum[idx];

            const uint res = pxgWarpReductionAdd(value);

            if (idx == (warpPerBlock - 1u))
                pxgBpReportAccum += res;
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (idx == (warpPerBlock - 1u))
    {
        if (outputAggReport)
            bpDesc->aggReportBlock[(gid.y / 2u)][gid.x] = pxgBpReportAccum;
        else
            bpDesc->actorReportBlock[(gid.y / 2u)][gid.x] = pxgBpReportAccum;
    }
}
#endif

// aggFoundPairs blockIdx.y == 0, aggLostPairs blockIdx.y == 2
// actorFoundPairs blockIdx.y == 1, actorLostPairs blockIdx.y == 3
#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateReportsStage_2(uint bpDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint warpPerBlock = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS2 / WARP_SIZE
    const uint numBlocks = 32u;   // PxgBPKernelGridDim::BP_COMPUTE_INCREMENTAL_CMP_COUNTS2

    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);

    const bool outputAggReport = ((gid.y % 2u) == 0u);

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == 0u)
    {
        pxgBpReportAccum = 0u;
        uint sum = 0u;
        for (uint bIdx = 0u; bIdx < numBlocks; ++bIdx)
        {
            const uint blockNumPairs = outputAggReport
                ? pxgArenaU(b.aggReportBlock[gid.y / 2u] + bIdx * 4u)
                : pxgArenaU(b.actorReportBlock[gid.y / 2u] + bIdx * 4u);
            pxgBpReportBlockHistogram[bIdx] = sum;
            sum += blockNumPairs;
        }
        if (gid.y == 0u)
            pxgArenaSetU(bpDesc + 268u, sum); // sharedFoundAggPairIndex
        else if (gid.y == 2u)
            pxgArenaSetU(bpDesc + 272u, sum); // sharedLostAggPairIndex
    }

    GroupMemoryBarrierWithGroupSync();

    uint nbPairs;
    uint pairs;
    uint aggOrActorPairs;
    uint maxPairs;

    if (gid.y == 0u)
    {
        nbPairs = b.sharedFoundPairIndex;
        pairs = b.foundPairReport;
        maxPairs = b.max_found_lost_agg_pairs;
        aggOrActorPairs = b.foundAggPairReport;
    }
    else if (gid.y == 1u)
    {
        nbPairs = b.sharedFoundPairIndex;
        pairs = b.foundPairReport;
        maxPairs = b.max_found_lost_pairs;
        aggOrActorPairs = b.foundActorPairReport;
    }
    else if (gid.y == 2u)
    {
        nbPairs = b.sharedLostPairIndex;
        pairs = b.lostPairReport;
        maxPairs = b.max_found_lost_agg_pairs;
        aggOrActorPairs = b.lostAggPairReport;
    }
    else
    {
        nbPairs = b.sharedLostPairIndex;
        pairs = b.lostPairReport;
        maxPairs = b.max_found_lost_pairs;
        aggOrActorPairs = b.lostActorPairReport;
    }

    // The pairs buffer is sized according to max_found_lost_pairs; the
    // aggregate count is not considered.
    nbPairs = pxgWgUniform(nbPairs);
    const uint nbPairsSafe = min(nbPairs, b.max_found_lost_pairs);

    const uint volumeData = b.aabbMngr_volumeData;

    const uint totalBlockRequired = (nbPairs + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (numBlocks - 1u)) / numBlocks;

    const uint blockStartIndex = pxgBpReportBlockHistogram[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        bool isAgg = false;
        bool isActor = false;

        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (workIndex < nbPairsSafe)
        {
            pair = pxgArenaLdBroadPhasePair(pairs + workIndex * PXG_BP_PAIR_STRIDE);

            const bool isSingleActorA = volumeData != 0u
                ? pxgVolumeDataIsSingleActorWgsl(pxgArenaLdVolumeData(volumeData + pair.mVolA * 16u))
                : true;
            const bool isSingleActorB = volumeData != 0u
                ? pxgVolumeDataIsSingleActorWgsl(pxgArenaLdVolumeData(volumeData + pair.mVolB * 16u))
                : true;

            if (!(isSingleActorA && isSingleActorB))
                isAgg = true;
            else
                isActor = true;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const bool valToBallot = outputAggReport ? isAgg : isActor;

        const uint mask = pxgBallot(valToBallot);

        const uint accum = countbits(mask);

        const uint offset = countbits(mask & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpReportWarpAccum[warpIndex] = accum;

        const uint prevAccum = pxgBpReportAccum;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < warpPerBlock; ++w)
            {
                const uint v = pxgBpReportWarpAccum[w];
                pxgBpReportWarpAccum[w] = sum;
                sum += v;
            }
            pxgBpReportAccum += sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbPairs)
        {
            const uint index = offset + prevAccum + pxgBpReportWarpAccum[warpIndex] + blockStartIndex;

            if (outputAggReport)
            {
                if (isAgg && index < maxPairs)
                    pxgArenaStBroadPhasePair(aggOrActorPairs + index * PXG_BP_PAIR_STRIDE, pair);
            }
            else
            {
                if (isActor && index < maxPairs)
                    pxgArenaStBroadPhasePair(aggOrActorPairs + index * PXG_BP_PAIR_STRIDE, pair);
            }
        }

        // sWarpAccum is written before the first sync in the next iteration.
        GroupMemoryBarrierWithGroupSync();
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void accumulateReportsStage_2(PxgBroadPhaseDesc* bpDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint warpPerBlock = 8u; // BP_COMPUTE_INCREMENTAL_CMP_COUNTS2 / WARP_SIZE
    const uint numBlocks = 32u;   // PxgBPKernelGridDim::BP_COMPUTE_INCREMENTAL_CMP_COUNTS2

    const bool outputAggReport = ((gid.y % 2u) == 0u);

    const uint idx = tid.x;
    const uint threadIndexInWarp = tid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = tid.x / PXG_WARP_SIZE;

    if (idx == (PXG_WARP_SIZE - 1u))
        pxgBpReportAccum = 0u;

    // Accumulate num pairs per block and compute the exclusive run sum.
    const uint mask_idx = pxgBallot(threadIndexInWarp < numBlocks);
    if (warpIndex == 0u && threadIndexInWarp < numBlocks)
    {
        uint blockNumPairs;
        if (outputAggReport)
            blockNumPairs = bpDesc->aggReportBlock[(gid.y / 2u)][threadIndexInWarp];
        else
            blockNumPairs = bpDesc->actorReportBlock[(gid.y / 2u)][threadIndexInWarp];

        const uint result = pxgWarpScanAdd(blockNumPairs);
        // Store the exclusive run sum.
        pxgBpReportBlockHistogram[threadIndexInWarp] = result - blockNumPairs;

        if (threadIndexInWarp == numBlocks - 1u)
        {
            if (gid.y / 2u == 0u)
            {
                if (gid.y == 0u)
                    bpDesc->sharedFoundAggPairIndex = result;
            }
            else
            {
                if (gid.y == 2u)
                    bpDesc->sharedLostAggPairIndex = result;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint nbPairs;
    PxgBroadPhasePair* pairs;
    PxgBroadPhasePair* aggOrActorPairs;
    uint maxPairs;

    if (gid.y == 0u)
    {
        nbPairs = bpDesc->sharedFoundPairIndex;
        pairs = bpDesc->foundPairReport;
        maxPairs = bpDesc->max_found_lost_agg_pairs;
        aggOrActorPairs = bpDesc->foundAggPairReport;
    }
    else if (gid.y == 1u)
    {
        nbPairs = bpDesc->sharedFoundPairIndex;
        pairs = bpDesc->foundPairReport;
        maxPairs = bpDesc->max_found_lost_pairs;
        aggOrActorPairs = bpDesc->foundActorPairReport;
    }
    else if (gid.y == 2u)
    {
        nbPairs = bpDesc->sharedLostPairIndex;
        pairs = bpDesc->lostPairReport;
        maxPairs = bpDesc->max_found_lost_agg_pairs;
        aggOrActorPairs = bpDesc->lostAggPairReport;
    }
    else
    {
        nbPairs = bpDesc->sharedLostPairIndex;
        pairs = bpDesc->lostPairReport;
        maxPairs = bpDesc->max_found_lost_pairs;
        aggOrActorPairs = bpDesc->lostActorPairReport;
    }

    // The pairs buffer is sized according to max_found_lost_pairs; the
    // aggregate count is not considered.
    const uint nbPairsSafe = min(nbPairs, bpDesc->max_found_lost_pairs);

    PxgVolumeData* volumeData = bpDesc->aabbMngr_volumeData;

    const uint totalBlockRequired = (nbPairs + (256u - 1u)) / 256u;
    const uint numIterationPerBlock = (totalBlockRequired + (numBlocks - 1u)) / numBlocks;

    const uint blockStartIndex = pxgBpReportBlockHistogram[gid.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * 256u + idx + numIterationPerBlock * gid.x * 256u;

        bool isAgg = false;
        bool isActor = false;

        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (workIndex < nbPairsSafe)
        {
            pair = pairs[workIndex];

            const bool isSingleActorA =
                volumeData != nullptr ? pxgVolumeDataIsSingleActor(volumeData[pair.mVolA]) : true;
            const bool isSingleActorB =
                volumeData != nullptr ? pxgVolumeDataIsSingleActor(volumeData[pair.mVolB]) : true;

            if (!(isSingleActorA && isSingleActorB))
                isAgg = true;
            else
                isActor = true;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const bool valToBallot = outputAggReport ? isAgg : isActor;

        const uint mask = pxgBallot(valToBallot);

        const uint accum = countbits(mask);

        const uint offset = countbits(mask & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgBpReportWarpAccum[warpIndex] = accum;

        const uint prevAccum = pxgBpReportAccum;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex == 0u)
        {
            const uint value = (threadIndexInWarp < warpPerBlock) ? pxgBpReportWarpAccum[threadIndexInWarp] : 0u;

            const uint res = pxgWarpScanAdd(value);

            if (threadIndexInWarp < warpPerBlock)
                pxgBpReportWarpAccum[threadIndexInWarp] = res - value;

            if (threadIndexInWarp == warpPerBlock - 1u)
                pxgBpReportAccum += res;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbPairs)
        {
            const uint index = offset + prevAccum + pxgBpReportWarpAccum[warpIndex] + blockStartIndex;

            if (outputAggReport)
            {
                if (isAgg && index < maxPairs)
                    aggOrActorPairs[index] = pair;
            }
            else
            {
                if (isActor && index < maxPairs)
                    aggOrActorPairs[index] = pair;
            }
        }

        // sWarpAccum is written before the first sync in the next iteration.
        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void copyReports(uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint max_found_lost_pairs = b.max_found_lost_pairs;

    // sharedFoundPairIndex holds the number of pairs needed, coming from the
    // part of the broadphase that does not know about aggregates.
    // sharedFoundAggPairIndex is already corrected and holds the actual number
    // of aggregate pairs in the list, so the actor count is the difference.
    const uint nbCreatedPairs =
        min(b.sharedFoundPairIndex, max_found_lost_pairs) - b.sharedFoundAggPairIndex;
    const uint nbLostPairs =
        min(b.sharedLostPairIndex, max_found_lost_pairs) - b.sharedLostAggPairIndex;

    const uint foundReports = b.foundActorPairReport;
    const uint lostReports = b.lostActorPairReport;

    const uint foundReportMap = b.foundPairReportMap;
    const uint lostReportMap = b.lostPairReportMap;

    const uint idx = tid.x;

    const bool foundOverflow = (b.sharedFoundPairIndex > max_found_lost_pairs);
    const bool lostOverflow = (b.sharedLostPairIndex > max_found_lost_pairs);
    if (tid.x == 0u && tid.y == 0u)
        pxgArenaStU8(bpDesc + 932u, (foundOverflow || lostOverflow) ? 1u : 0u);

    const uint nbCreateElements = (nbCreatedPairs * 8u) / 4u;
    const uint nbLostElements = (nbLostPairs * 8u) / 4u;

    const uint stride = 256u * gridBlocks;
    for (uint i = idx; i < nbCreateElements; i += stride)
        pxgArenaSetU(foundReportMap + i * 4u, pxgArenaU(foundReports + i * 4u));

    for (uint i = idx; i < nbLostElements; i += stride)
        pxgArenaSetU(lostReportMap + i * 4u, pxgArenaU(lostReports + i * 4u));
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void copyReports(PxgBroadPhaseDesc* bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint max_found_lost_pairs = bpDesc->max_found_lost_pairs;

    // sharedFoundPairIndex holds the number of pairs needed, coming from the
    // part of the broadphase that does not know about aggregates.
    // sharedFoundAggPairIndex is already corrected and holds the actual number
    // of aggregate pairs in the list, so the actor count is the difference.
    const uint nbCreatedPairs =
        min(bpDesc->sharedFoundPairIndex, max_found_lost_pairs) - bpDesc->sharedFoundAggPairIndex;
    const uint nbLostPairs =
        min(bpDesc->sharedLostPairIndex, max_found_lost_pairs) - bpDesc->sharedLostAggPairIndex;

    uint* foundReports = (uint*)(bpDesc->foundActorPairReport);
    uint* lostReports = (uint*)(bpDesc->lostActorPairReport);

    uint* foundReportMap = (uint*)(bpDesc->foundPairReportMap);
    uint* lostReportMap = (uint*)(bpDesc->lostPairReportMap);

    const uint idx = tid.x;

    const bool foundOverflow = (bpDesc->sharedFoundPairIndex > max_found_lost_pairs);
    const bool lostOverflow = (bpDesc->sharedLostPairIndex > max_found_lost_pairs);
    if (tid.x == 0u && tid.y == 0u)
        bpDesc->found_lost_pairs_overflow_flags = (foundOverflow || lostOverflow) ? uint8_t(1) : uint8_t(0);

    const uint nbCreateElements = (nbCreatedPairs * 8u) / 4u;
    const uint nbLostElements = (nbLostPairs * 8u) / 4u;

    const uint stride = 256u * gridBlocks;
    for (uint i = idx; i < nbCreateElements; i += stride)
        foundReportMap[i] = foundReports[i];

    for (uint i = idx; i < nbLostElements; i += stride)
        lostReportMap[i] = lostReports[i];
}
#endif

// Note: this kernel is also used during test time to check that GPU asserts work.
#if PXG_WGSL
// WGSL has no pointers: `signal` is a 32-bit arena byte offset.
[shader("compute")]
[numthreads(1, 1, 1)]
void bpSignalComplete(uint signal)
{
    pxgArenaSetU(signal, 1u);
}
#else
[shader("compute")]
[numthreads(1, 1, 1)]
void bpSignalComplete(uint* signal)
{
    *signal = 1u;
}
#endif

#endif
