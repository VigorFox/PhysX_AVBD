// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpubroadphase/src/CUDA/aggregate.cu.
//
// Entry names and parameter order match the reference kernels. See
// pxg_broadphase.slang for the portability mapping; the same ABI deltas apply
// (explicit grid dimension, thread/group indices as system values).
//
// Deviations from the reference:
//   - binarySearch1<T> and getIthBitBruteForce are dead code in the reference
//     (only commented-out call sites) and are not ported.
//   - __syncwarp() becomes pxgWaveBarrier(); the reference relies on the
//     warp being converged there, and Slang has no warp-level barrier.

#ifndef PXG_AGGREGATE_SLANG_H
#define PXG_AGGREGATE_SLANG_H

#include "pxg_broadphase.slang"

static const uint PXG_BP_AGGREGATE_REMOVE_WARPS = 32u; // BP_AGGREGATE_REMOVE / WARP_SIZE
static const uint PXG_BP_RADIX_SIZE = 16u;
static const uint PXG_BP_RADIX_ACCUM_SIZE = 8u;
static const float PXG_BP_MAX_F32 = 3.402823466e+38f;

groupshared uint pxgBpAggShComparisons[2 * 32];
groupshared uint pxgBpAggShStartIdx[2 * 32];

groupshared uint pxgBpAggRadixExclusiveRunsum[2 * PXG_BP_RADIX_SIZE];

groupshared uint pxgBpAggRemoveShWarpSum[32];

// ---------------------------------------------------------------------------
// PxBounds3 helpers

PxgBounds3 pxgBpBounds3Empty()
{
    PxgBounds3 b;
    b.minimum = pxgVec3(PXG_BP_MAX_F32, PXG_BP_MAX_F32, PXG_BP_MAX_F32);
    b.maximum = pxgVec3(-PXG_BP_MAX_F32, -PXG_BP_MAX_F32, -PXG_BP_MAX_F32);
    return b;
}

bool pxgBpAggregateIsValid(PxgAggregate agg)
{
    return (agg.size > 0u) && (agg.mIndex != 0xFFFFFFFFu);
}

#if PXG_WGSL
bool pxgBpAggregateIsValid(PxgAggregateWgsl agg)
{
    return (agg.size > 0u) && (agg.mIndex != 0xFFFFFFFFu);
}

bool pxgBpAggregateSelfCollisionWgsl(PxgAggregateWgsl agg)
{
    return (agg.filterHint & 1u) != 0u;
}
#endif

// PxGetAggregateSelfCollisionBit: the LSB of the filter hint.
bool pxgBpAggregateSelfCollision(PxgAggregate agg)
{
    return (agg.filterHint & 1u) != 0u;
}

// ---------------------------------------------------------------------------
// Radix sort (RadixSort.cuh, single-warp flavour)

struct PxgBpRadixAccum
{
    uint radixAccum[PXG_BP_RADIX_ACCUM_SIZE];
};

uint4 pxgBpGetRadix4(uint4 input, uint startBit)
{
    uint4 radix;
    radix.x = (input.x >> startBit) & 0xFu;
    radix.y = (input.y >> startBit) & 0xFu;
    radix.z = (input.z >> startBit) & 0xFu;
    radix.w = (input.w >> startBit) & 0xFu;
    return radix;
}

uint pxgBpGetRadix1(uint input, uint startBit)
{
    return (input >> startBit) & 0xFu;
}

uint pxgBpSanitizeKeys(inout uint4 keyValue, uint id, uint count)
{
    const uint goodVals = count - id;
    if (goodVals < 4u)
    {
        const uint badVals = 4u - goodVals;
        if (badVals >= 3u) keyValue.y = 0xffffffffu;
        if (badVals >= 2u) keyValue.z = 0xffffffffu;
        if (badVals >= 1u) keyValue.w = 0xffffffffu;
    }
    return goodVals;
}

#if PXG_WGSL
// WGSL has no pointers: every device pointer is a 32-bit arena byte offset.
void pxgBpRadixSortWarpWgsl(uint gInputKeys, uint idx, uint count, uint stride, uint startBit,
    uint startIdx, uint totalCount, inout PxgBpRadixAccum radixAccum)
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = pxgArenaLdUint4(gInputKeys + gInputIdx * 16u);

        pxgBpSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgBpGetRadix4(keyValue, startBit);

        // Each radixAccum entry holds two 16-bit counters.
        for (uint bit = 0; bit < 16u; bit += 2u)
        {
            uint accum = (radix.x - bit) < 2u ? (1u << ((radix.x - bit) << 4u)) : 0u;
            accum += (radix.y - bit) < 2u ? (1u << ((radix.y - bit) << 4u)) : 0u;
            accum += (radix.z - bit) < 2u ? (1u << ((radix.z - bit) << 4u)) : 0u;
            accum += (radix.w - bit) < 2u ? (1u << ((radix.w - bit) << 4u)) : 0u;

            radixAccum.radixAccum[bit / 2u] += accum;
        }
    }
}
#else
void pxgBpRadixSortWarp(uint4* gInputKeys, uint idx, uint count, uint stride, uint startBit,
    uint startIdx, uint totalCount, inout PxgBpRadixAccum radixAccum)
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = gInputKeys[gInputIdx];

        pxgBpSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgBpGetRadix4(keyValue, startBit);

        // Each radixAccum entry holds two 16-bit counters.
        for (uint bit = 0; bit < 16u; bit += 2u)
        {
            uint accum = (radix.x - bit) < 2u ? (1u << ((radix.x - bit) << 4u)) : 0u;
            accum += (radix.y - bit) < 2u ? (1u << ((radix.y - bit) << 4u)) : 0u;
            accum += (radix.z - bit) < 2u ? (1u << ((radix.z - bit) << 4u)) : 0u;
            accum += (radix.w - bit) < 2u ? (1u << ((radix.w - bit) << 4u)) : 0u;

            radixAccum.radixAccum[bit / 2u] += accum;
        }
    }
}
#endif

#if PXG_WGSL
void pxgBpRadixSortPassSingleWarpWgsl(uint gInputKeys, uint gInputRanks, uint gNumOfKeys,
    uint numUint4, uint gOutputKeys, uint gOutputRanks, uint startBit, uint radixRunsumBaseOffset,
    uint3 tid)
{
    const uint numUint4Uniform = pxgWgUniform(numUint4);
    PxgBpRadixAccum radixAccum;
    for (uint i = 0; i < PXG_BP_RADIX_ACCUM_SIZE; ++i)
        radixAccum.radixAccum[i] = 0u;

    pxgBpRadixSortWarpWgsl(gInputKeys, tid.x, numUint4Uniform, PXG_WARP_SIZE, startBit, 0u, gNumOfKeys, radixAccum);

    uint accumValue = 0u;

    for (uint i = 0; i < PXG_BP_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];
        const uint val = pxgWarpReductionAdd(accum);
        const uint v0 = val & 0xFFFFu;
        const uint v1 = val >> 16;

        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + i] = accumValue;
        accumValue += v0;
        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + i + 1u] = accumValue;
        accumValue += v1;
    }

    // Now output the elements in order from the input buffer to the output buffer.
    pxgWaveBarrier();

    for (uint i = 0; i < numUint4Uniform; i += PXG_WARP_SIZE)
    {
        const uint inputKeyIndex = i + tid.x;
        // All threads enter this stage because we need warp-synchronous behaviour.
        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;

        if (inputKeyIndex < numUint4Uniform)
        {
            keyIndex = pxgArenaLdUint4(gInputRanks + inputKeyIndex * 16u);

            keyValue = pxgArenaLdUint4(gInputKeys + inputKeyIndex * 16u);

            pxgBpSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgBpGetRadix4(keyValue, startBit);
        }
        else
        {
            // Pad with a large enough radix (eight 4-bit passes).
            radix.x = radix.y = radix.z = radix.w = 0xffu;
        }

        for (uint j = 0; j < PXG_BP_RADIX_SIZE; j += 4u)
        {
            const uint radixRankX = (radix.x - j);
            const uint radixRankY = (radix.y - j);
            const uint radixRankZ = (radix.z - j);
            const uint radixRankW = (radix.w - j);
            const uint accum0 = radixRankX < 4u ? (1u << (radixRankX << 3u)) : 0u;
            const uint accum1 = radixRankY < 4u ? (1u << (radixRankY << 3u)) : 0u;
            const uint accum2 = radixRankZ < 4u ? (1u << (radixRankZ << 3u)) : 0u;
            const uint accum3 = radixRankW < 4u ? (1u << (radixRankW << 3u)) : 0u;

            const uint accum = accum0 + accum1 + accum2 + accum3;

            uint val = pxgWarpScanAdd(accum);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            // Take off how many I have so I have my local offset.
            val -= accum;

            if (accum != 0u)
            {
                // We have something in this radix range: output it.
                if (radixRankX < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.x] + ((val >> (radixRankX << 3u)) & 0xFFu);
                    val += (1u << (radixRankX << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.x);
                    pxgArenaSetU(gOutputRanks + outputIndex * 4u, keyIndex.x);
                }

                if (radixRankY < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.y] + ((val >> (radixRankY << 3u)) & 0xFFu);
                    val += (1u << (radixRankY << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.y);
                    pxgArenaSetU(gOutputRanks + outputIndex * 4u, keyIndex.y);
                }

                if (radixRankZ < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.z] + ((val >> (radixRankZ << 3u)) & 0xFFu);
                    val += (1u << (radixRankZ << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.z);
                    pxgArenaSetU(gOutputRanks + outputIndex * 4u, keyIndex.z);
                }

                if (radixRankW < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.w] + ((val >> (radixRankW << 3u)) & 0xFFu);
                    val += (1u << (radixRankW << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.w);
                    pxgArenaSetU(gOutputRanks + outputIndex * 4u, keyIndex.w);
                }
            }

            pxgWaveBarrier();

            if (tid.x == 0u)
            {
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j] += (val2 & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 1u] += ((val2 >> 8) & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 2u] += ((val2 >> 16) & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 3u] += ((val2 >> 24) & 0xFFu);
            }

            pxgWaveBarrier();
        }
    }
}
#else
void pxgBpRadixSortPassSingleWarp(uint4* gInputKeys, uint4* gInputRanks, uint gNumOfKeys,
    uint numUint4, uint* gOutputKeys, uint* gOutputRanks, uint startBit, uint radixRunsumBaseOffset,
    uint3 tid)
{
    PxgBpRadixAccum radixAccum;
    for (uint i = 0; i < PXG_BP_RADIX_ACCUM_SIZE; ++i)
        radixAccum.radixAccum[i] = 0u;

    pxgBpRadixSortWarp(gInputKeys, tid.x, numUint4, PXG_WARP_SIZE, startBit, 0u, gNumOfKeys, radixAccum);

    uint accumValue = 0u;

    for (uint i = 0; i < PXG_BP_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];
        const uint val = pxgWarpReductionAdd(accum);
        const uint v0 = val & 0xFFFFu;
        const uint v1 = val >> 16;

        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + i] = accumValue;
        accumValue += v0;
        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + i + 1u] = accumValue;
        accumValue += v1;
    }

    // Now output the elements in order from the input buffer to the output buffer.
    pxgWaveBarrier();

    for (uint i = 0; i < numUint4; i += PXG_WARP_SIZE)
    {
        const uint inputKeyIndex = i + tid.x;
        // All threads enter this stage because we need warp-synchronous behaviour.
        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;

        if (inputKeyIndex < numUint4)
        {
            keyIndex = gInputRanks[inputKeyIndex];

            keyValue = gInputKeys[inputKeyIndex];

            pxgBpSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgBpGetRadix4(keyValue, startBit);
        }
        else
        {
            // Pad with a large enough radix (eight 4-bit passes).
            radix.x = radix.y = radix.z = radix.w = 0xffu;
        }

        for (uint j = 0; j < PXG_BP_RADIX_SIZE; j += 4u)
        {
            const uint radixRankX = (radix.x - j);
            const uint radixRankY = (radix.y - j);
            const uint radixRankZ = (radix.z - j);
            const uint radixRankW = (radix.w - j);
            const uint accum0 = radixRankX < 4u ? (1u << (radixRankX << 3u)) : 0u;
            const uint accum1 = radixRankY < 4u ? (1u << (radixRankY << 3u)) : 0u;
            const uint accum2 = radixRankZ < 4u ? (1u << (radixRankZ << 3u)) : 0u;
            const uint accum3 = radixRankW < 4u ? (1u << (radixRankW << 3u)) : 0u;

            const uint accum = accum0 + accum1 + accum2 + accum3;

            uint val = pxgWarpScanAdd(accum);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            // Take off how many I have so I have my local offset.
            val -= accum;

            if (accum != 0u)
            {
                // We have something in this radix range: output it.
                if (radixRankX < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.x] + ((val >> (radixRankX << 3u)) & 0xFFu);
                    val += (1u << (radixRankX << 3u));
                    gOutputKeys[outputIndex] = keyValue.x;
                    gOutputRanks[outputIndex] = keyIndex.x;
                }

                if (radixRankY < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.y] + ((val >> (radixRankY << 3u)) & 0xFFu);
                    val += (1u << (radixRankY << 3u));
                    gOutputKeys[outputIndex] = keyValue.y;
                    gOutputRanks[outputIndex] = keyIndex.y;
                }

                if (radixRankZ < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.z] + ((val >> (radixRankZ << 3u)) & 0xFFu);
                    val += (1u << (radixRankZ << 3u));
                    gOutputKeys[outputIndex] = keyValue.z;
                    gOutputRanks[outputIndex] = keyIndex.z;
                }

                if (radixRankW < 4u)
                {
                    const uint outputIndex =
                        pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + radix.w] + ((val >> (radixRankW << 3u)) & 0xFFu);
                    val += (1u << (radixRankW << 3u));
                    gOutputKeys[outputIndex] = keyValue.w;
                    gOutputRanks[outputIndex] = keyIndex.w;
                }
            }

            pxgWaveBarrier();

            if (tid.x == 0u)
            {
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j] += (val2 & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 1u] += ((val2 >> 8) & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 2u] += ((val2 >> 16) & 0xFFu);
                pxgBpAggRadixExclusiveRunsum[radixRunsumBaseOffset + j + 3u] += ((val2 >> 24) & 0xFFu);
            }

            pxgWaveBarrier();
        }
    }
}
#endif

#if PXG_WGSL
void pxgBpRadixSortSingleWarpWgsl(uint gInputKeys, uint gInputRanks, uint gNumOfKeys, uint numUint4,
    uint gTempKeys, uint gTempRanks, uint nbPasses, uint3 tid)
{
    uint k0 = gInputKeys;
    uint k1 = gTempKeys;

    uint r0 = gInputRanks;
    uint r1 = gTempRanks;

    const uint radixRunsumBaseOffset = tid.y * PXG_BP_RADIX_SIZE;

    for (uint i = 0, startBit = 0u; i < nbPasses; ++i, startBit += 4u)
    {
        pxgBpRadixSortPassSingleWarpWgsl(k0, r0, gNumOfKeys, numUint4, k1, r1, startBit,
            radixRunsumBaseOffset, tid);
        // Swap buffers.
        uint t = k0;
        k0 = k1;
        k1 = t;
        t = r0;
        r0 = r1;
        r1 = t;
    }
}
#else
void pxgBpRadixSortSingleWarp(uint4* gInputKeys, uint4* gInputRanks, uint gNumOfKeys, uint numUint4,
    uint4* gTempKeys, uint4* gTempRanks, uint nbPasses, uint3 tid)
{
    uint4* k0 = gInputKeys;
    uint4* k1 = gTempKeys;

    uint4* r0 = gInputRanks;
    uint4* r1 = gTempRanks;

    const uint radixRunsumBaseOffset = tid.y * PXG_BP_RADIX_SIZE;

    for (uint i = 0, startBit = 0u; i < nbPasses; ++i, startBit += 4u)
    {
        pxgBpRadixSortPassSingleWarp(k0, r0, gNumOfKeys, numUint4, (uint*)k1, (uint*)r1, startBit,
            radixRunsumBaseOffset, tid);
        // Swap buffers.
        uint4* t = k0;
        k0 = k1;
        k1 = t;
        t = r0;
        r0 = r1;
        r1 = t;
    }
}
#endif

// ---------------------------------------------------------------------------
// Bitmap helpers

uint pxgBpGetIthBit(uint mask, uint i)
{
    // The ith set bit cannot be before bit i in this word, so we can
    // warm-start the binary search.
    //
    // Shift amounts are only defined for 0..31, and an out-of-range i also made
    // (upper - lower) underflow, turning this search into a near-infinite loop. Clamp the
    // warm start so the search always converges inside the word.
    uint lower = i < 32u ? i : 31u;
    uint upper = 32u;

    uint nbBits = countbits(mask & ((2u << lower) - 1u));
    const uint bitTarget = lower + 1u;

    while ((upper - lower) > 1u)
    {
        const uint midPoint = (lower + upper) / 2u;
        nbBits = countbits(mask & ((2u << midPoint) - 1u));

        const uint active = mask & (1u << midPoint);

        if (nbBits > bitTarget || (active == 0u && nbBits == bitTarget))
            upper = midPoint;
        else
            lower = midPoint;
    }

    return lower;
}

uint pxgBpGetIndex(uint* startMasks, uint startIdx, uint targetIndex, uint baseIndex)
{
    const uint startWord = startIdx / PXG_WARP_SIZE;

    uint mask = ~((1u << (startIdx & 31u)) - 1u);

    uint count = 0u;

    // How many after this one we want to process. targetIndex is a host/GPU-supplied work
    // index and can be below baseIndex, which would wrap and leave the loop below unable to
    // reach `target`; saturate instead of spinning.
    const uint target = targetIndex >= baseIndex ? targetIndex - baseIndex : 0u;

    uint w = startWord;

    uint maskedResult = startMasks[w] & mask;

    for (;; ++w)
    {
        const uint newCount = count + countbits(maskedResult);

        // Also stop when the word contributes nothing: the masks are exhausted, so `count` can
        // never reach `target` and the loop would never terminate.
        if (newCount > target || newCount == count)
            break;

        count = newCount;
        maskedResult = startMasks[w + 1u];
    }

    // We found the word and have the masked result to find the offset.
    const uint offset = target - count;

    const uint bit = pxgBpGetIthBit(maskedResult, offset);

    return w * PXG_WARP_SIZE + bit;
}

bool pxgBpGeneratePairs(uint i, uint nbBounds, uint* comparisons, PxgSapBox1D* sapBox1D,
    uint* startMasks, uint* sortedHandles, PxgIntegerAABB* currBounds, PxgIntegerAABB* prevBounds,
    uint* boundsId, uint* groupId, inout PxgBroadPhasePair pair)
{
    // First stage: do the prev comparisons to find out if we lost self-collisions.
    const uint idx = pxgBpBinarySearchU32(comparisons, nbBounds, i);

    // idx = the bounds we're processing, offset = the number of comparisons
    // after that we need to process.
    const uint startIdx = sapBox1D[idx].mMinMax[0];
    const uint boundsIdx = boundsId[idx];

    const uint index = pxgBpGetIndex(startMasks, startIdx + 1u, i, comparisons[idx]);

    const uint compareHandle = sortedHandles[index];
    const uint handle = pxgBpGetHandle(compareHandle);
    const uint otherBoundsIdx = boundsId[handle];

    // Skip based on BP groups.
    if (groupId[otherBoundsIdx] != groupId[boundsIdx])
    {
        // Test whether bounds overlap on all axes.
        if (currBounds[otherBoundsIdx].intersects(currBounds[boundsIdx]))
        {
            // We have an intersection; now see if it was not present in the old
            // bounds. If not, report this pair.
            if (!prevBounds[otherBoundsIdx].intersects(prevBounds[boundsIdx]))
            {
                pair.mVolA = min(boundsIdx, otherBoundsIdx);
                pair.mVolB = max(boundsIdx, otherBoundsIdx);
                return true;
            }
        }
    }
    return false;
}

void pxgBpGenerateAllPairs(PxgAggregate agg, uint totalComparisons, uint nbBounds,
    PxgBroadPhasePair* pairs, uint* sharedIndex, PxgIntegerAABB* bounds, PxgIntegerAABB* prevBounds,
    uint* groupIds, uint isLostPair, uint maxPairs, uint3 tid)
{
    uint* comparisons = agg.comparisons[isLostPair];

    for (uint i = 0; i < totalComparisons; i += PXG_WARP_SIZE)
    {
        const uint idx = tid.x + i;

        bool generatedPair = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();
        if (idx < totalComparisons)
        {
            generatedPair = pxgBpGeneratePairs(idx, nbBounds, comparisons, agg.sapBox1D[isLostPair],
                agg.startMasks[isLostPair], agg.sortedHandles[isLostPair], bounds, prevBounds,
                agg.boundIndices[isLostPair], groupIds, pair);
        }

        const uint mask = pxgBallot(generatedPair);

        const uint nbPairs = countbits(mask);

        uint outIndex = 0u;
        if (tid.x == 0u && nbPairs != 0u)
        {
            outIndex = pxgAtomicAddU32(sharedIndex, nbPairs);
        }

        outIndex = pxgShfl(outIndex, 0u);

        if (generatedPair)
        {
            const uint offset = pxgWarpScanExclusiveMask(mask, tid.x) + outIndex;
            if (offset < maxPairs)
                pairs[offset] = pair;
        }
    }
}

uint pxgBpCountComparisons(PxgIntegerAABB objBound, uint* sortedProjections, uint nbProjections,
    uint* startMasks, out uint outStartIdx, out uint outEndIdx, uint isFirst)
{
    // Find the index in which the start and end projection values should exist.
    const uint startIdx = pxgBpBSearchFirstProjection(sortedProjections, nbProjections, objBound.mMinMax[0]);
    const uint endIdx = pxgBpBinarySearchU32(sortedProjections, nbProjections, objBound.mMinMax[3]);

    // Now we can calculate the number of bits between them.
    const uint startWordId = startIdx / 32u;
    const uint endWordId = endIdx / 32u;

    uint w = startMasks[startWordId] & (~((1u << (startIdx & 31u)) - 1u));
    uint totalComparisons = 0u;
    for (uint i = startWordId; i < endWordId; w = startMasks[++i])
    {
        totalComparisons += countbits(w);
    }

    w &= ((2u << (endIdx & 31u)) - 1u);

    totalComparisons += countbits(w);
    outStartIdx = startIdx;
    outEndIdx = endIdx;
    return totalComparisons;
}

void pxgBpBoxPruningProjection(PxgIntegerAABB* bounds, PxgIntegerAABB* oldBounds, uint* objBoundIndices,
    uint nbObj, uint* sortedProjections, uint nbProjections, uint* sortedHandles, uint* startMasks,
    uint* boundIndices, uint* groupIds, PxgBroadPhasePair* pairs, uint* sharedIndex, bool findLostPairs,
    uint isFirst, bool isNew, uint maxPairs, uint3 tid)
{
    for (uint i = 0; i < nbObj; i += PXG_WARP_SIZE)
    {
        const uint objId = i + tid.x;

        uint startIdx = 0u;
        uint endIdx = 0u;
        uint count = 0u;

        if (objId < nbObj)
        {
            const uint handle = objBoundIndices[objId];
            count = pxgBpCountComparisons(bounds[handle], sortedProjections, nbProjections, startMasks,
                startIdx, endIdx, isFirst);
        }

        // Now we need to do a run sum.
        uint inclusiveSum = pxgWarpScanAdd(count);

        const uint totalCount = pxgShfl(inclusiveSum, 31u);
        inclusiveSum -= count;

        pxgBpAggShComparisons[tid.y * 32u + tid.x] = inclusiveSum;
        pxgBpAggShStartIdx[tid.y * 32u + tid.x] = startIdx;
        pxgWaveBarrier();

        // Now we go round the loop x times.
        for (uint b = 0; b < totalCount; b += PXG_WARP_SIZE)
        {
            const uint cmpId = b + tid.x;

            bool hasContact = false;
            PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

            if (cmpId < totalCount)
            {
                uint bsLeft = 0u;
                uint bsRight = 32u;
                const uint bsBase = tid.y * 32u;
                while (bsLeft < bsRight)
                {
                    const uint bsPos = (bsLeft + bsRight) / 2u;
                    if (pxgBpAggShComparisons[bsBase + bsPos] <= cmpId)
                        bsLeft = bsPos + 1u;
                    else
                        bsRight = bsPos;
                }
                const uint idx = bsLeft != 0u ? bsLeft - 1u : 0u;

                // Now we know which entry we're in: pull data from that link.
                const uint objId2 = i + idx;

                const uint handle = objBoundIndices[objId2];

                const uint startIdx2 = pxgBpAggShStartIdx[tid.y * 32u + idx];

                const uint index = pxgBpGetIndex(startMasks, startIdx2, cmpId,
                    pxgBpAggShComparisons[tid.y * 32u + idx]);

                const uint otherId = pxgBpGetHandle(sortedHandles[index]);

                const uint otherHandle = boundIndices[otherId];

                // Now we know which index we need to read, and which original
                // bounds we are comparing: do the collision test.
                if (groupIds[handle] != groupIds[otherHandle])
                {
                    // If foundPairs: these are the current bounds. If lostPairs:
                    // these are the bounds from the last step, and an
                    // invalidated bound returns no intersection.
                    if (bounds[handle].intersects(bounds[otherHandle]))
                    {
                        if (!(oldBounds[handle].intersects(oldBounds[otherHandle])))
                        {
                            if (isFirst != 0u ||
                                bounds[handle].mMinMax[0] != bounds[otherHandle].mMinMax[0])
                            {
                                hasContact = true;
                                pair.mVolA = min(handle, otherHandle);
                                pair.mVolB = max(handle, otherHandle);
                            }
                        }
                    }
                }
            }

            const uint contactMask = pxgBallot(hasContact);
            const uint nbPairs = countbits(contactMask);

            if (nbPairs != 0u)
            {
                uint outIndex = 0u;
                if (tid.x == 0u)
                {
                    outIndex = pxgAtomicAddU32(sharedIndex, nbPairs);
                }

                outIndex = pxgShfl(outIndex, 0u);

                if (hasContact)
                {
                    const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;

                    if (offset < maxPairs)
                        pairs[offset] = pair;
                }
            }
        }

        // Reads and writes of shComparisons in loops must be guarded.
        pxgWaveBarrier();
    }
}

void pxgBpBipartiteBoxPruning(uint* sortedProjections0, uint* sortedProjections1,
    uint* sortedHandles0, uint* sortedHandles1, uint* startMask0, uint* startMask1,
    uint* boundIndices0, uint* boundIndices1, PxgIntegerAABB* bounds, PxgIntegerAABB* oldBounds,
    uint* groupIds, uint nbObj0, uint nbObj1, PxgBroadPhasePair* pairs, uint* sharedIndex, bool isLost,
    bool isNew, uint maxPairs, uint3 tid)
{
    // A bipartite projection box pruning algorithm projects list 0 onto list 1
    // and then list 1 onto list 0.
    pxgBpBoxPruningProjection(bounds, oldBounds, boundIndices0, nbObj0, sortedProjections1, nbObj1 * 2u,
        sortedHandles1, startMask1, boundIndices1, groupIds, pairs, sharedIndex, isLost, 1u, isNew,
        maxPairs, tid);

    pxgBpBoxPruningProjection(bounds, oldBounds, boundIndices1, nbObj1, sortedProjections0, nbObj0 * 2u,
        sortedHandles0, startMask0, boundIndices0, groupIds, pairs, sharedIndex, isLost, 0u, isNew,
        maxPairs, tid);
}

bool pxgBpTestBitmap(uint actorHandle, uint* bitmap)
{
    const uint word = actorHandle / 32u;
    const uint mask = bitmap[word];
    return (mask & (1u << (actorHandle & 31u))) != 0u;
}

#if PXG_WGSL
bool pxgBpTestBitmapWgsl(uint actorHandle, uint bitmap)
{
    const uint word = actorHandle / 32u;
    const uint mask = pxgArenaU(bitmap + word * 4u);
    return (mask & (1u << (actorHandle & 31u))) != 0u;
}
#endif

// ---------------------------------------------------------------------------
// Kernels: aggregate.cu

// Each warp copies one aggregate.
#if PXG_WGSL
// WGSL has no pointers: every device pointer is a 32-bit arena byte offset, so
// the aggregate arrays are indexed by `PXG_BP_AGGREGATE_STRIDE`.
[shader("compute")]
[numthreads(32, 16, 1)]
void updateDirtyAggregate(uint aggregates, uint numAggregates, uint dirtyAggregateIndices,
    uint dirtyAggregates, uint numDirtyAggregates, uint dirtyBoundIndices,
    uint dirtyBoundStartIndices, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint globalWarpIndex = gid.x * 16u + tid.y;

    if (globalWarpIndex < numDirtyAggregates)
    {
        const uint index = pxgArenaU(dirtyAggregateIndices + globalWarpIndex * 4u);
        const uint agg = aggregates + index * PXG_BP_AGGREGATE_STRIDE;
        const uint dirtyAgg = dirtyAggregates + globalWarpIndex * PXG_BP_AGGREGATE_STRIDE;

        const PxgAggregateWgsl dirty = pxgArenaLdAggregateWgsl(dirtyAgg);
        const uint dBoundIndices = dirty.updateBoundIndices;

        const uint startIndex = pxgArenaU(dirtyBoundStartIndices + globalWarpIndex * 4u);
        const uint size = dirty.size;

        for (uint i = tid.x; i < size; i += PXG_WARP_SIZE)
        {
            const uint ind = startIndex + i;
            pxgArenaSetU(dBoundIndices + i * 4u, pxgArenaU(dirtyBoundIndices + ind * 4u));
        }

        const PxgAggregateWgsl a = pxgArenaLdAggregateWgsl(agg);
        if (a.isNew != 0u)
        {
            // Copy the whole aggregate, word by word (136 bytes = 34 words).
            for (uint w = tid.x; w < PXG_BP_SIZEOF_AGGREGATE / 4u; w += PXG_WARP_SIZE)
                pxgArenaSetU(agg + w * 4u, pxgArenaU(dirtyAgg + w * 4u));
        }
        else if (tid.x == 0u)
        {
            // Only update selectively when this is not new, to avoid breaking the
            // double-buffering and writing stale data. x64 offsets: updateBoundIndices@0,
            // prevSize@108, mIndex@112, size@116, filterHint@120.
            pxgArenaSetU(agg + 108u, a.size); // prevSize = size
            pxgArenaStUint2(agg + 0u, pxgArenaLdUint2(dirtyAgg + 0u));
            pxgArenaSetU(agg + 112u, dirty.mIndex); // copy the index to catch invalidations
            pxgArenaSetU(agg + 116u, dirty.size);
            pxgArenaSetU(agg + 120u, dirty.filterHint);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void updateDirtyAggregate(PxgAggregate* aggregates, uint numAggregates, uint* dirtyAggregateIndices,
    PxgAggregate* dirtyAggregates, uint numDirtyAggregates, uint* dirtyBoundIndices,
    uint* dirtyBoundStartIndices, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint globalWarpIndex = gid.x * 16u + tid.y;

    if (globalWarpIndex < numDirtyAggregates)
    {
        const uint index = dirtyAggregateIndices[globalWarpIndex];
        PxgAggregate* agg = &aggregates[index];
        PxgAggregate* dirtyAgg = &dirtyAggregates[globalWarpIndex];

        uint* dBoundIndices = dirtyAgg->updateBoundIndices;

        const uint startIndex = dirtyBoundStartIndices[globalWarpIndex];
        const uint size = dirtyAgg->size;

        for (uint i = tid.x; i < size; i += PXG_WARP_SIZE)
        {
            const uint ind = startIndex + i;
            dBoundIndices[i] = dirtyBoundIndices[ind];
        }

        if (agg->isNew != 0u)
        {
            uint* sAgg = (uint*)dirtyAgg;
            uint* dAgg = (uint*)agg;

            pxgBpWarpCopyU32(dAgg, sAgg, PXG_BP_SIZEOF_AGGREGATE, tid.x);
        }
        else
        {
            // Only update selectively when this is not new, to avoid breaking the
            // double-buffering and writing stale data.
            if (tid.x == 0u)
            {
                // prevSize always has to reflect the double-buffering: it is
                // initialized with size on add, fixed up here before the update,
                // and re-synced during clearDirty.
                agg->prevSize = agg->size;

                agg->updateBoundIndices = dirtyAgg->updateBoundIndices;
                agg->mIndex = dirtyAgg->mIndex; // copy the index to catch invalidations
                agg->size = dirtyAgg->size;
                agg->filterHint = dirtyAgg->filterHint;
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void clearDirtyAggregates(uint aggregates, uint numAggregates, uint dirtyAggregateIndices,
    uint numDirtyAggregates, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint globalWarpIndex = gid.x * 16u + tid.y;

    if (globalWarpIndex < numDirtyAggregates)
    {
        const uint index = pxgArenaU(dirtyAggregateIndices + globalWarpIndex * 4u);
        const uint agg = aggregates + index * PXG_BP_AGGREGATE_STRIDE;

        if (tid.x == 0u)
        {
            const PxgAggregateWgsl a = pxgArenaLdAggregateWgsl(agg);
            pxgArenaStU8(agg + 128u, 0u);     // isNew = 0
            pxgArenaSetU(agg + 108u, a.size); // prevSize = size
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void clearDirtyAggregates(PxgAggregate* aggregates, uint numAggregates, uint* dirtyAggregateIndices,
    uint numDirtyAggregates, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint globalWarpIndex = gid.x * 16u + tid.y;

    if (globalWarpIndex < numDirtyAggregates)
    {
        const uint index = dirtyAggregateIndices[globalWarpIndex];
        PxgAggregate* agg = &aggregates[index];

        if (tid.x == 0u)
        {
            agg->isNew = 0u;
            agg->prevSize = agg->size;
        }
    }
}
#endif

// The kernel below assumes the bitmap word size is 32.
#if PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void markAggregateBoundsUpdatedBitmap(uint aggDesc, uint changedAABBMgrHandles,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const PxgAggregateDescWgsl d = pxgArenaLdAggregateDescWgsl(aggDesc);
    const uint aggregates = d.aggregates;
    const uint nbAggregates = d.numAgregates;

    const uint warpIdx = tid.y + gid.x * 8u;

    if (warpIdx < nbAggregates)
    {
        const PxgAggregateWgsl agg = pxgArenaLdAggregateWgsl(aggregates + warpIdx * PXG_BP_AGGREGATE_STRIDE);

        if (pxgBpAggregateIsValid(agg))
        {
            if (tid.x == 0u)
            {
                const uint bit = 1u << (agg.mIndex % 32u);
                pxgArenaAtomicOr(changedAABBMgrHandles + (agg.mIndex / 32u) * 4u, bit);
            }

            const uint boundInds = agg.updateBoundIndices;
            const uint nbBounds = agg.size;
            for (uint id = tid.x; id < nbBounds; id += PXG_WARP_SIZE)
            {
                const uint idx = pxgArenaU(boundInds + id * 4u);
                const uint bit = 1u << (idx % 32u);
                pxgArenaAtomicAnd(changedAABBMgrHandles + (idx / 32u) * 4u, ~bit);
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void markAggregateBoundsUpdatedBitmap(PxgAggregateDesc* aggDesc, uint* changedAABBMgrHandles,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    PxgAggregate* aggregates = aggDesc->aggregates;
    const uint nbAggregates = aggDesc->numAgregates;

    const uint warpIdx = tid.y + gid.x * 8u;

    if (warpIdx < nbAggregates)
    {
        const PxgAggregate agg = aggregates[warpIdx];

        if (pxgBpAggregateIsValid(agg))
        {
            if (tid.x == 0u)
            {
                const uint bit = 1u << (agg.mIndex % 32u);
                InterlockedOr(changedAABBMgrHandles[agg.mIndex / 32u], bit);
            }

            uint* boundInds = agg.updateBoundIndices;
            const uint nbBounds = agg.size;
            for (uint id = tid.x; id < nbBounds; id += PXG_WARP_SIZE)
            {
                const uint idx = boundInds[id];
                const uint bit = 1u << (idx % 32u);
                InterlockedAnd(changedAABBMgrHandles[idx / 32u], ~bit);
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void updateAggregateBounds(uint aggDesc, uint bounds, uint contactDistance,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const PxgAggregateDescWgsl ad = pxgArenaLdAggregateDescWgsl(aggDesc);
    const uint aggregates = ad.aggregates;
    const uint nbAggregates = ad.numAgregates;

    for (uint w = 0u; w < 16u; ++w)
    {
        const uint warpIdx = w + gid.x * 16u;
        bool validAgg = false;
        PxgAggregateWgsl agg;
        PxgBounds3 aggBounds = pxgBpBounds3Empty();

        if (warpIdx < nbAggregates)
        {
            agg = pxgArenaLdAggregateWgsl(aggregates + warpIdx * PXG_BP_AGGREGATE_STRIDE);
            validAgg = pxgBpAggregateIsValid(agg);
            if (validAgg)
            {
                const uint boundInds = agg.updateBoundIndices;
                const uint nbBounds = agg.size;

                for (uint id = tid.x; id < nbBounds; id += PXG_WARP_SIZE)
                {
                    const uint idx = pxgArenaU(boundInds + id * 4u);
                    const PxgBounds3 b3 = pxgArenaLdBounds3(bounds + idx * 24u);
                    const float inflate = asfloat(pxgArenaU(contactDistance + idx * 4u));
                    aggBounds.minimum =
                        pxgMinimum(aggBounds.minimum, b3.minimum - pxgVec3(inflate, inflate, inflate));
                    aggBounds.maximum =
                        pxgMaximum(aggBounds.maximum, b3.maximum + pxgVec3(inflate, inflate, inflate));
                }
            }
        }

        // Now do a warp reduction to compute the total bounds (unconditional across all 32 lanes).
        for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius *= 2u)
        {
            aggBounds.minimum.x = min(pxgShflXor(aggBounds.minimum.x, reductionRadius), aggBounds.minimum.x);
            aggBounds.minimum.y = min(pxgShflXor(aggBounds.minimum.y, reductionRadius), aggBounds.minimum.y);
            aggBounds.minimum.z = min(pxgShflXor(aggBounds.minimum.z, reductionRadius), aggBounds.minimum.z);
            aggBounds.maximum.x = max(pxgShflXor(aggBounds.maximum.x, reductionRadius), aggBounds.maximum.x);
            aggBounds.maximum.y = max(pxgShflXor(aggBounds.maximum.y, reductionRadius), aggBounds.maximum.y);
            aggBounds.maximum.z = max(pxgShflXor(aggBounds.maximum.z, reductionRadius), aggBounds.maximum.z);
        }

        if (validAgg && tid.x == 0u)
            pxgArenaStBounds3(bounds + agg.mIndex * 24u, aggBounds);
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void updateAggregateBounds(PxgAggregateDesc* aggDesc, PxgBounds3* bounds, float* contactDistance,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    PxgAggregate* aggregates = aggDesc->aggregates;
    const uint nbAggregates = aggDesc->numAgregates;

    const uint warpIdx = tid.y + gid.x * 16u;

    if (warpIdx < nbAggregates)
    {
        const PxgAggregate agg = aggregates[warpIdx];
        if (pxgBpAggregateIsValid(agg))
        {
            uint* boundInds = agg.updateBoundIndices;
            const uint nbBounds = agg.size;

            PxgBounds3 aggBounds = pxgBpBounds3Empty();
            for (uint id = tid.x; id < nbBounds; id += PXG_WARP_SIZE)
            {
                const uint idx = boundInds[id];
                // Not an ideal load pattern, but hopefully not an issue.
                const PxgBounds3 b3 = bounds[idx];
                const float inflate = contactDistance[idx];
                aggBounds.minimum =
                    pxgMinimum(aggBounds.minimum, b3.minimum - pxgVec3(inflate, inflate, inflate));
                aggBounds.maximum =
                    pxgMaximum(aggBounds.maximum, b3.maximum + pxgVec3(inflate, inflate, inflate));
            }

            // Now do a warp reduction to compute the total bounds.
            for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius *= 2u)
            {
                aggBounds.minimum.x = min(pxgShflXor(aggBounds.minimum.x, reductionRadius), aggBounds.minimum.x);
                aggBounds.minimum.y = min(pxgShflXor(aggBounds.minimum.y, reductionRadius), aggBounds.minimum.y);
                aggBounds.minimum.z = min(pxgShflXor(aggBounds.minimum.z, reductionRadius), aggBounds.minimum.z);
                aggBounds.maximum.x = max(pxgShflXor(aggBounds.maximum.x, reductionRadius), aggBounds.maximum.x);
                aggBounds.maximum.y = max(pxgShflXor(aggBounds.maximum.y, reductionRadius), aggBounds.maximum.y);
                aggBounds.maximum.z = max(pxgShflXor(aggBounds.maximum.z, reductionRadius), aggBounds.maximum.z);
            }

            if (tid.x == 0u)
            {
                bounds[agg.mIndex] = aggBounds;
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sortAndUpdateAggregateProjections(uint desc, uint aggDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const PxgAggregateDescWgsl ad = pxgArenaLdAggregateDescWgsl(aggDesc);
    const uint nbAggregates = ad.numAgregates;
    const uint aggregates = ad.aggregates;

    const PxgBroadPhaseDescWgsl bd = pxgArenaLdBroadPhaseDescWgsl(desc);
    const uint iAABB = bd.newIntegerBounds;

    for (uint w = 0u; w < 2u; ++w)
    {
        const uint globalWarpIndex = w + 2u * gid.x;
        bool validAgg = false;
        uint agg = 0u;
        PxgAggregateWgsl av;
        uint numBounds = 0u;
        uint boundIndices = 0u;
        uint projections = 0u;
        uint handles = 0u;
        uint sapBox1D = 0u;
        uint startMasks = 0u;

        if (globalWarpIndex < nbAggregates)
        {
            agg = aggregates + globalWarpIndex * PXG_BP_AGGREGATE_STRIDE;
            av = pxgArenaLdAggregateWgsl(agg);
            validAgg = pxgBpAggregateIsValid(av);
            if (validAgg)
            {
                numBounds = av.size;
                boundIndices = av.boundIndices[1];
                projections = av.sortedProjections[1];
                handles = av.sortedHandles[1];
                sapBox1D = av.sapBox1D[1];
                startMasks = av.startMasks[1];

                if (tid.x == 0u)
                {
                    // Flip double-buffered 8-byte device pointers using x64 offsets.
                    pxgArenaStPtr(agg + 32u, av.sortedProjections[0]);
                    pxgArenaStPtr(agg + 24u, projections);
                    pxgArenaStPtr(agg + 48u, av.sortedHandles[0]);
                    pxgArenaStPtr(agg + 40u, handles);
                    pxgArenaStPtr(agg + 64u, av.sapBox1D[0]);
                    pxgArenaStPtr(agg + 56u, sapBox1D);
                    pxgArenaStPtr(agg + 80u, av.startMasks[0]);
                    pxgArenaStPtr(agg + 72u, startMasks);
                    pxgArenaStPtr(agg + 96u, av.comparisons[0]);
                    pxgArenaStPtr(agg + 88u, av.comparisons[1]);
                    pxgArenaStPtr(agg + 16u, av.boundIndices[0]);
                    pxgArenaStPtr(agg + 8u, boundIndices);
                }
            }
        }

        pxgWaveBarrier();

        const uint nbProjections = validAgg ? (numBounds * 2u) : 0u;

        const uint oddMask = (tid.x & 1u);
        const uint offset = oddMask * 3u;
        for (uint i = tid.x; i < nbProjections; i += PXG_WARP_SIZE)
        {
            const uint id = i / 2u;
            const uint handle = pxgArenaU(av.updateBoundIndices + id * 4u);
            const uint minMax = pxgArenaU(iAABB + handle * PXG_BP_AABB_STRIDE + offset * 4u);

            pxgArenaSetU(projections + i * 4u, minMax);

            const uint startEndHandle = pxgBpCreateHandle(id, oddMask == 0u, false);
            pxgArenaSetU(handles + i * 4u, startEndHandle);

            if ((i % 2u) == 0u)
                pxgArenaSetU(boundIndices + id * 4u, pxgArenaU(av.updateBoundIndices + id * 4u));
        }

        pxgWaveBarrier();

        const uint nbUint4s = validAgg ? ((nbProjections + 3u) / 4u) : 0u;

        // With nbUint4s == 0, pxgBpRadixSortSingleWarpWgsl skips global memory loops
        // while keeping all 32 lanes aligned on internal warp/group barriers.
        pxgBpRadixSortSingleWarpWgsl(projections, handles, nbProjections, nbUint4s,
            projections + nbUint4s * 16u, handles + nbUint4s * 16u, 8u, tid);

        pxgWaveBarrier();

        for (uint i = 0u; i < nbProjections; i += PXG_WARP_SIZE)
        {
            const uint idx = i + tid.x;
            bool isStart = false;
            if (idx < nbProjections)
            {
                const uint sortedHandle = pxgArenaU(handles + idx * 4u);
                const uint handle = pxgBpGetHandle(sortedHandle);
                isStart = pxgBpIsStartProjection(sortedHandle);
                pxgArenaSetU(sapBox1D + handle * PXG_BP_SAPBOX_STRIDE + (isStart ? 0u : 4u), idx);
            }

            const uint startMask = pxgBallot(isStart);

            if (tid.x == 0u)
                pxgArenaSetU(startMasks + (i / 32u) * 4u, startMask);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void sortAndUpdateAggregateProjections(PxgBroadPhaseDesc* desc, PxgAggregateDesc* aggDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint globalWarpIndex = tid.y + 2u * gid.x;
    const uint nbAggregates = aggDesc->numAgregates;
    PxgAggregate* aggregates = aggDesc->aggregates;

    PxgIntegerAABB* iAABB = desc->newIntegerBounds;

    if (globalWarpIndex < nbAggregates)
    {
        PxgAggregate* agg = &aggregates[globalWarpIndex];

        // Check to see if we need to update it.
        if (pxgBpAggregateIsValid(*agg))
        {
            const uint numBounds = agg->size;

            uint* boundIndices = agg->boundIndices[1];
            uint* projections = agg->sortedProjections[1];
            uint* handles = agg->sortedHandles[1];
            PxgSapBox1D* sapBox1D = agg->sapBox1D[1];
            uint* startMasks = agg->startMasks[1];

            if (tid.x == 0u)
            {
                // Flip buffers: projections[1] always stores the previous
                // projections if the pair is active.
                agg->sortedProjections[1] = agg->sortedProjections[0];
                agg->sortedProjections[0] = projections;
                agg->sortedHandles[1] = agg->sortedHandles[0];
                agg->sortedHandles[0] = handles;
                agg->sapBox1D[1] = agg->sapBox1D[0];
                agg->sapBox1D[0] = sapBox1D;

                agg->startMasks[1] = agg->startMasks[0];
                agg->startMasks[0] = startMasks;

                uint* comp = agg->comparisons[1];
                agg->comparisons[1] = agg->comparisons[0];
                agg->comparisons[0] = comp;

                agg->boundIndices[1] = agg->boundIndices[0];
                agg->boundIndices[0] = boundIndices;
            }

            pxgWaveBarrier();

            const uint nbProjections = numBounds * 2u;

            const uint oddMask = (tid.x & 1u);
            const uint offset = oddMask * 3u;
            for (uint i = tid.x; i < nbProjections; i += PXG_WARP_SIZE)
            {
                const uint id = i / 2u;

                // Keep the most up-to-date boundIndices info in boundIndices[0].
                // We need to maintain the double-buffering: the old boundIndices
                // array is still needed for one step.
                const uint handle = agg->updateBoundIndices[id];

                const uint minMax = iAABB[handle].mMinMax[offset];

                projections[i] = minMax;

                // We only use the start/end info in that handle.
                const uint startEndHandle = pxgBpCreateHandle(id, oddMask == 0u, false);

                handles[i] = startEndHandle;

                if ((i % 2u) == 0u)
                    boundIndices[id] = agg->updateBoundIndices[id];
            }

            // Make sure all writes have completed and are visible.
            pxgWaveBarrier();

            const uint nbUint4s = (nbProjections + 3u) / 4u;

            // Now sort.
            pxgBpRadixSortSingleWarp((uint4*)projections, (uint4*)handles, nbProjections, nbUint4s,
                (uint4*)projections + nbUint4s, (uint4*)handles + nbUint4s, 8u, tid);

            pxgWaveBarrier();

            // Compute a histogram run sum for the number of start projections,
            // used by both agg self-collision and agg-agg/agg-actor collision.
            for (uint i = 0; i < nbProjections; i += PXG_WARP_SIZE)
            {
                const uint idx = i + tid.x;
                bool isStart = false;
                if (idx < nbProjections)
                {
                    const uint sortedHandle = handles[idx];

                    // Not actually a handle, but an index into the local list of
                    // bounds. Good enough.
                    const uint handle = pxgBpGetHandle(sortedHandle);

                    isStart = pxgBpIsStartProjection(sortedHandle);

                    // Direct slot store: a struct copy would be a racing
                    // load-modify-store between the two projections.
                    sapBox1D[handle].mMinMax[isStart ? 0u : 1u] = idx;
                }

                const uint startMask = pxgBallot(isStart);

                if (tid.x == 0u)
                {
                    startMasks[i / 32u] = startMask;
                }
            }
        }
    }
}

#endif

#if PXG_WGSL
uint pxgBpGetIndexWgsl(uint startMasks, uint startIdx, uint targetIndex, uint baseIndex)
{
    const uint startWord = startIdx / PXG_WARP_SIZE;

    uint mask = ~((1u << (startIdx & 31u)) - 1u);

    uint count = 0u;

    // How many after this one we want to process. targetIndex is a host/GPU-supplied work
    // index and can be below baseIndex, which would wrap and leave the loop below unable to
    // reach `target`; saturate instead of spinning.
    const uint target = targetIndex >= baseIndex ? targetIndex - baseIndex : 0u;

    uint w = startWord;

    uint maskedResult = pxgArenaU(startMasks + w * 4u) & mask;

    for (;; ++w)
    {
        const uint newCount = count + countbits(maskedResult);

        // Also stop when the word contributes nothing: the masks are exhausted, so `count` can
        // never reach `target` and the loop would never terminate.
        if (newCount > target || newCount == count)
            break;

        count = newCount;
        maskedResult = pxgArenaU(startMasks + (w + 1u) * 4u);
    }

    // We found the word and have the masked result to find the offset.
    const uint offset = target - count;

    const uint bit = pxgBpGetIthBit(maskedResult, offset);

    return w * PXG_WARP_SIZE + bit;
}

bool pxgBpGeneratePairsWgsl(uint i, uint nbBounds, uint comparisons, uint sapBox1D,
    uint startMasks, uint sortedHandles, uint currBounds, uint prevBounds,
    uint boundsId, uint groupId, inout PxgBroadPhasePair pair)
{
    // First stage: do the prev comparisons to find out if we lost self-collisions.
    const uint idx = pxgBpBinarySearchU32Wgsl(comparisons, nbBounds, i);

    // idx = the bounds we're processing, offset = the number of comparisons
    // after that we need to process.
    const uint startIdx = pxgArenaU(sapBox1D + idx * PXG_BP_SAPBOX_STRIDE);
    const uint boundsIdx = pxgArenaU(boundsId + idx * 4u);

    const uint index = pxgBpGetIndexWgsl(startMasks, startIdx + 1u, i,
        pxgArenaU(comparisons + idx * 4u));

    const uint compareHandle = pxgArenaU(sortedHandles + index * 4u);
    const uint handle = pxgBpGetHandle(compareHandle);
    const uint otherBoundsIdx = pxgArenaU(boundsId + handle * 4u);

    // Skip based on BP groups.
    if (pxgArenaU(groupId + otherBoundsIdx * 4u) != pxgArenaU(groupId + boundsIdx * 4u))
    {
        const PxgIntegerAABB other = pxgArenaLdIntegerAABB(currBounds + otherBoundsIdx * PXG_BP_AABB_STRIDE);
        const PxgIntegerAABB self = pxgArenaLdIntegerAABB(currBounds + boundsIdx * PXG_BP_AABB_STRIDE);

        // Test whether bounds overlap on all axes.
        if (other.intersects(self))
        {
            const PxgIntegerAABB otherPrev = pxgArenaLdIntegerAABB(prevBounds + otherBoundsIdx * PXG_BP_AABB_STRIDE);
            const PxgIntegerAABB selfPrev = pxgArenaLdIntegerAABB(prevBounds + boundsIdx * PXG_BP_AABB_STRIDE);

            // We have an intersection; now see if it was not present in the old
            // bounds. If not, report this pair.
            if (!otherPrev.intersects(selfPrev))
            {
                pair.mVolA = min(boundsIdx, otherBoundsIdx);
                pair.mVolB = max(boundsIdx, otherBoundsIdx);
                return true;
            }
        }
    }
    return false;
}

void pxgBpGenerateAllPairsWgsl(PxgAggregateWgsl agg, uint totalComparisons, uint nbBounds,
    uint pairs, uint sharedIndex, uint bounds, uint prevBounds,
    uint groupIds, uint isLostPair, uint maxPairs, uint3 tid)
{
    const uint comparisons = agg.comparisons[isLostPair];

    for (uint i = 0; i < totalComparisons; i += PXG_WARP_SIZE)
    {
        const uint idx = tid.x + i;

        bool generatedPair = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();
        if (idx < totalComparisons)
        {
            generatedPair = pxgBpGeneratePairsWgsl(idx, nbBounds, comparisons, agg.sapBox1D[isLostPair],
                agg.startMasks[isLostPair], agg.sortedHandles[isLostPair], bounds, prevBounds,
                agg.boundIndices[isLostPair], groupIds, pair);
        }

        const uint mask = pxgBallot(generatedPair);

        const uint nbPairs = countbits(mask);

        uint outIndex = 0u;
        if (tid.x == 0u && nbPairs != 0u)
            outIndex = pxgArenaAtomicAddU(sharedIndex, nbPairs);

        outIndex = pxgShfl(outIndex, 0u);

        if (generatedPair)
        {
            const uint offset = pxgWarpScanExclusiveMask(mask, tid.x) + outIndex;
            if (offset < maxPairs)
                pxgArenaStBroadPhasePair(pairs + offset * PXG_BP_PAIR_STRIDE, pair);
        }
    }
}

// sharedPairIndex[0] = sharedFoundPairIndex (aggDesc+32), sharedPairIndex[1] = sharedLostPairIndex (aggDesc+36)
[shader("compute")]
[numthreads(32, 1, 1)]
void doSelfCollision(uint desc, uint aggDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const PxgAggregateDescWgsl ad = pxgArenaLdAggregateDescWgsl(aggDesc);
    const uint nbAggregates = ad.numAgregates;
    const uint aggregates = ad.aggregates;
    const PxgBroadPhaseDescWgsl bd = pxgArenaLdBroadPhaseDescWgsl(desc);
    const uint iAABB = bd.newIntegerBounds;
    const uint iOldAABB = bd.oldIntegerBounds;
    const uint maxPairs = ad.max_found_lost_pairs;

    for (uint w = 0u; w < 16u; ++w)
    {
        const uint globalWarpIndex = w + 16u * gid.x;
        const bool inBounds = globalWarpIndex < nbAggregates;
        const uint agg = aggregates + globalWarpIndex * PXG_BP_AGGREGATE_STRIDE;

        uint totalCount = 0u;
        PxgAggregateWgsl av;
        bool activeSelf = false;
        uint numBounds = 0u;
        uint comparisons = 0u;

        if (inBounds)
        {
            av = pxgArenaLdAggregateWgsl(agg);
            activeSelf = pxgBpAggregateIsValid(av) && pxgBpAggregateSelfCollisionWgsl(av);
            if (activeSelf)
            {
                numBounds = av.size;
                const uint sapBox1D = av.sapBox1D[0];
                const uint startMasks = av.startMasks[0];
                comparisons = av.comparisons[0];

                for (uint i = tid.x; i < numBounds; i += PXG_WARP_SIZE)
                {
                    const PxgSapBox1D box = pxgArenaLdSapBox1D(sapBox1D + i * PXG_BP_SAPBOX_STRIDE);
                    const uint startIdx = box.mMinMax[0];
                    const uint endIdx = box.mMinMax[1];

                    const uint startWord = startIdx / PXG_WARP_SIZE;
                    const uint endWord = endIdx / PXG_WARP_SIZE;

                    uint mask = ~((2u << (startIdx & 31u)) - 1u);
                    uint count = 0u;

                    for (uint wd = startWord; wd < endWord; ++wd)
                    {
                        count += countbits(pxgArenaU(startMasks + wd * 4u) & mask);
                        mask = 0xFFFFFFFFu;
                    }

                    mask &= ((2u << (endIdx & 31u)) - 1u);
                    count += countbits(pxgArenaU(startMasks + endWord * 4u) & mask);

                    pxgArenaSetU(comparisons + i * 4u, count);
                }
            }
        }

        pxgWaveBarrier();

        // Pair run sum; when !activeSelf, numBounds == 0 so loop executes 0 iterations.
        for (uint i = 0u; i < numBounds; i += PXG_WARP_SIZE)
        {
            const uint idx = i + tid.x;
            uint count = 0u;
            if (idx < numBounds)
                count = pxgArenaU(comparisons + idx * 4u);

            const uint inclusiveSum = pxgWarpScanAdd(count);

            const uint offset = inclusiveSum - count + totalCount;
            if (idx < numBounds)
                pxgArenaSetU(comparisons + idx * 4u, offset);

            totalCount += pxgShfl(inclusiveSum, 31u);
        }

        pxgWaveBarrier();

        const uint lostComparisons = (activeSelf && av.isNew == 0u) ? av.prevComparisons : 0u;
        pxgBpGenerateAllPairsWgsl(av, lostComparisons, av.prevSize, ad.lostPairReport,
            aggDesc + 36u, iOldAABB, iAABB, bd.updateData_groups, 1u,
            maxPairs, tid);

        const uint foundComparisons = activeSelf ? totalCount : 0u;
        pxgBpGenerateAllPairsWgsl(av, foundComparisons, av.size, ad.foundPairReport,
            aggDesc + 32u, iAABB, iOldAABB, bd.updateData_groups, 0u, maxPairs,
            tid);

        // prevComparisons is only about self collisions.
        if (inBounds && tid.x == 0u)
            pxgArenaSetU(agg + 104u, totalCount); // prevComparisons
    }
}
#else
// sharedPairIndex[0] = sharedFoundPairIndex, sharedPairIndex[1] = sharedLostPairIndex
[shader("compute")]
[numthreads(32, 16, 1)]
void doSelfCollision(PxgBroadPhaseDesc* desc, PxgAggregateDesc* aggDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint nbAggregates = aggDesc->numAgregates;
    PxgAggregate* aggregates = aggDesc->aggregates;

    const uint globalWarpIndex = tid.y + 16u * gid.x;

    if (globalWarpIndex < nbAggregates)
    {
        PxgIntegerAABB* iAABB = desc->newIntegerBounds;
        PxgIntegerAABB* iOldAABB = desc->oldIntegerBounds;
        PxgAggregate* agg = &aggregates[globalWarpIndex];

        const uint maxPairs = aggDesc->max_found_lost_pairs;

        // Check to see if we need to update it.
        uint totalCount = 0u;

        if (pxgBpAggregateIsValid(*agg) && pxgBpAggregateSelfCollision(*agg))
        {
            const uint numBounds = agg->size;

            PxgSapBox1D* sapBox1D = agg->sapBox1D[0];
            uint* startMasks = agg->startMasks[0];
            uint* comparisons = agg->comparisons[0];

            for (uint i = tid.x; i < numBounds; i += PXG_WARP_SIZE)
            {
                const uint startIdx = sapBox1D[i].mMinMax[0];
                const uint endIdx = sapBox1D[i].mMinMax[1];

                const uint startWord = startIdx / PXG_WARP_SIZE;
                const uint endWord = endIdx / PXG_WARP_SIZE;

                uint mask = ~((2u << (startIdx & 31u)) - 1u);

                uint count = 0u;

                for (uint w = startWord; w < endWord; ++w)
                {
                    count += countbits(startMasks[w] & mask);
                    mask = 0xFFFFFFFFu;
                }

                mask &= ((2u << (endIdx & 31u)) - 1u);

                count += countbits(startMasks[endWord] & mask);

                comparisons[i] = count;
            }

            pxgWaveBarrier();

            // Now do the pair run sum.
            for (uint i = 0; i < numBounds; i += PXG_WARP_SIZE)
            {
                const uint idx = i + tid.x;
                uint count = 0u;
                if (idx < numBounds)
                {
                    count = comparisons[idx];
                }

                const uint inclusiveSum = pxgWarpScanAdd(count);

                const uint offset = inclusiveSum - count + totalCount;
                if (idx < numBounds)
                    comparisons[idx] = offset;

                totalCount += pxgShfl(inclusiveSum, 31u);
            }

            pxgWaveBarrier();

            // Find lost pairs by finding all previous pairs and comparing them
            // to see if they are missing now.
            if (agg->isNew == 0u)
            {
                pxgBpGenerateAllPairs(*agg, agg->prevComparisons, agg->prevSize, aggDesc->lostPairReport,
                    &aggDesc->sharedLostPairIndex, iOldAABB, iAABB, desc->updateData_groups, 1u,
                    maxPairs, tid);
            }

            // Find found pairs by finding all current pairs and comparing them to
            // see if they were not present last frame.
            pxgBpGenerateAllPairs(*agg, totalCount, agg->size, aggDesc->foundPairReport,
                &aggDesc->sharedFoundPairIndex, iAABB, iOldAABB, desc->updateData_groups, 0u, maxPairs,
                tid);
        }

        // prevComparisons is only about self collisions.
        if (tid.x == 0u)
        {
            agg->prevComparisons = totalCount;
        }
    }
}
#endif

#if PXG_WGSL
uint pxgBpCountComparisonsWgsl(PxgIntegerAABB objBound, uint sortedProjections, uint nbProjections,
    uint startMasks, out uint outStartIdx, out uint outEndIdx, uint isFirst)
{
    // Find the index in which the start and end projection values should exist.
    const uint startIdx = pxgBpBSearchFirstProjectionWgsl(sortedProjections, nbProjections, objBound.mMinMax[0]);
    const uint endIdx = pxgBpBinarySearchU32Wgsl(sortedProjections, nbProjections, objBound.mMinMax[3]);

    // Now we can calculate the number of bits between them.
    const uint startWordId = startIdx / 32u;
    const uint endWordId = endIdx / 32u;

    uint w = pxgArenaU(startMasks + startWordId * 4u) & (~((1u << (startIdx & 31u)) - 1u));
    uint totalComparisons = 0u;
    for (uint i = startWordId; i < endWordId;)
    {
        totalComparisons += countbits(w);
        ++i;
        w = pxgArenaU(startMasks + i * 4u);
    }

    w &= ((2u << (endIdx & 31u)) - 1u);

    totalComparisons += countbits(w);
    outStartIdx = startIdx;
    outEndIdx = endIdx;
    return totalComparisons;
}

void pxgBpBoxPruningProjectionWgsl(uint bounds, uint oldBounds, uint objBoundIndices,
    uint nbObj, uint sortedProjections, uint nbProjections, uint sortedHandles, uint startMasks,
    uint boundIndices, uint groupIds, uint pairs, uint sharedIndex, bool findLostPairs,
    uint isFirst, bool isNew, uint maxPairs, uint3 tid)
{
    const uint nbObjUniform = pxgWgUniform(nbObj);
    for (uint i = 0; i < nbObjUniform; i += PXG_WARP_SIZE)
    {
        const uint objId = i + tid.x;

        uint startIdx = 0u;
        uint endIdx = 0u;
        uint count = 0u;

        if (objId < nbObjUniform)
        {
            const uint handle = pxgArenaU(objBoundIndices + objId * 4u);
            count = pxgBpCountComparisonsWgsl(
                pxgArenaLdIntegerAABB(bounds + handle * PXG_BP_AABB_STRIDE), sortedProjections,
                nbProjections, startMasks, startIdx, endIdx, isFirst);
        }

        // Now we need to do a run sum.
        uint inclusiveSum = pxgWarpScanAdd(count);

        const uint totalCount = pxgShfl(inclusiveSum, 31u);
        inclusiveSum -= count;

        pxgBpAggShComparisons[tid.y * 32u + tid.x] = inclusiveSum;
        pxgBpAggShStartIdx[tid.y * 32u + tid.x] = startIdx;
        pxgWaveBarrier();

        // Now we go round the loop x times.
        for (uint b = 0; b < totalCount; b += PXG_WARP_SIZE)
        {
            const uint cmpId = b + tid.x;

            bool hasContact = false;
            PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

            if (cmpId < totalCount)
            {
                uint bsLeft = 0u;
                uint bsRight = 32u;
                const uint bsBase = tid.y * 32u;
                while (bsLeft < bsRight)
                {
                    const uint bsPos = (bsLeft + bsRight) / 2u;
                    if (pxgBpAggShComparisons[bsBase + bsPos] <= cmpId)
                        bsLeft = bsPos + 1u;
                    else
                        bsRight = bsPos;
                }
                const uint idx = bsLeft != 0u ? bsLeft - 1u : 0u;

                // Now we know which entry we're in: pull data from that link.
                const uint objId2 = i + idx;

                const uint handle = pxgArenaU(objBoundIndices + objId2 * 4u);

                const uint startIdx2 = pxgBpAggShStartIdx[tid.y * 32u + idx];

                const uint index = pxgBpGetIndexWgsl(startMasks, startIdx2, cmpId,
                    pxgBpAggShComparisons[tid.y * 32u + idx]);

                const uint otherId = pxgBpGetHandle(pxgArenaU(sortedHandles + index * 4u));

                const uint otherHandle = pxgArenaU(boundIndices + otherId * 4u);

                // Now we know which index we need to read, and which original
                // bounds we are comparing: do the collision test.
                if (pxgArenaU(groupIds + handle * 4u) != pxgArenaU(groupIds + otherHandle * 4u))
                {
                    // If foundPairs: these are the current bounds. If lostPairs:
                    // these are the bounds from the last step, and an
                    // invalidated bound returns no intersection.
                    const PxgIntegerAABB bHandle = pxgArenaLdIntegerAABB(bounds + handle * PXG_BP_AABB_STRIDE);
                    const PxgIntegerAABB bOther = pxgArenaLdIntegerAABB(bounds + otherHandle * PXG_BP_AABB_STRIDE);
                    if (bHandle.intersects(bOther))
                    {
                        const PxgIntegerAABB oHandle =
                            pxgArenaLdIntegerAABB(oldBounds + handle * PXG_BP_AABB_STRIDE);
                        const PxgIntegerAABB oOther =
                            pxgArenaLdIntegerAABB(oldBounds + otherHandle * PXG_BP_AABB_STRIDE);
                        if (!(oHandle.intersects(oOther)))
                        {
                            if (isFirst != 0u || bHandle.mMinMax[0] != bOther.mMinMax[0])
                            {
                                hasContact = true;
                                pair.mVolA = min(handle, otherHandle);
                                pair.mVolB = max(handle, otherHandle);
                            }
                        }
                    }
                }
            }

            const uint contactMask = pxgBallot(hasContact);
            const uint nbPairs = countbits(contactMask);

            uint outIndex = 0u;
            if (tid.x == 0u && nbPairs != 0u)
                outIndex = pxgArenaAtomicAddU(sharedIndex, nbPairs);

            outIndex = pxgShfl(outIndex, 0u);

            if (hasContact)
            {
                const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;

                if (offset < maxPairs)
                    pxgArenaStBroadPhasePair(pairs + offset * PXG_BP_PAIR_STRIDE, pair);
            }
        }

        // Reads and writes of shComparisons in loops must be guarded.
        pxgWaveBarrier();
    }
}

void pxgBpBipartiteBoxPruningWgsl(uint sortedProjections0, uint sortedProjections1,
    uint sortedHandles0, uint sortedHandles1, uint startMask0, uint startMask1,
    uint boundIndices0, uint boundIndices1, uint bounds, uint oldBounds,
    uint groupIds, uint nbObj0, uint nbObj1, uint pairs, uint sharedIndex, bool isLost,
    bool isNew, uint maxPairs, uint3 tid)
{
    // A bipartite projection box pruning algorithm projects list 0 onto list 1
    // and then list 1 onto list 0.
    pxgBpBoxPruningProjectionWgsl(bounds, oldBounds, boundIndices0, nbObj0, sortedProjections1, nbObj1 * 2u,
        sortedHandles1, startMask1, boundIndices1, groupIds, pairs, sharedIndex, isLost, 1u, isNew,
        maxPairs, tid);

    pxgBpBoxPruningProjectionWgsl(bounds, oldBounds, boundIndices1, nbObj1, sortedProjections0, nbObj0 * 2u,
        sortedHandles0, startMask0, boundIndices0, groupIds, pairs, sharedIndex, isLost, 0u, isNew,
        maxPairs, tid);
}

void pxgBpBoxPruningSingleOntoAggWgsl(bool enabled, uint bounds, uint oldBounds,
    uint simpleHandle, uint sortedProjections, uint nbProjections, uint sortedHandles,
    uint startMasks, uint boundIndices, uint groupIds, uint pairs,
    uint sharedIndex, uint isFirst, uint maxPairs, uint3 tid)
{
    uint startIdx = 0u;
    uint endIdx = 0u;
    uint totalCount = 0u;
    if (enabled && tid.x == 0u)
    {
        totalCount = pxgBpCountComparisonsWgsl(
            pxgArenaLdIntegerAABB(bounds + simpleHandle * PXG_BP_AABB_STRIDE), sortedProjections,
            nbProjections, startMasks, startIdx, endIdx, isFirst);
    }
    totalCount = pxgWgUniform(pxgShfl(totalCount, 0u));
    startIdx = pxgShfl(startIdx, 0u);

    for (uint b = 0; b < totalCount; b += PXG_WARP_SIZE)
    {
        const uint cmpId = b + tid.x;
        bool hasContact = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (cmpId < totalCount)
        {
            const uint index = pxgBpGetIndexWgsl(startMasks, startIdx, cmpId, 0u);
            const uint otherId = pxgBpGetHandle(pxgArenaU(sortedHandles + index * 4u));
            const uint otherHandle = pxgArenaU(boundIndices + otherId * 4u);

            if (pxgArenaU(groupIds + simpleHandle * 4u) != pxgArenaU(groupIds + otherHandle * 4u))
            {
                const PxgIntegerAABB bSimple = pxgArenaLdIntegerAABB(bounds + simpleHandle * PXG_BP_AABB_STRIDE);
                const PxgIntegerAABB bOther = pxgArenaLdIntegerAABB(bounds + otherHandle * PXG_BP_AABB_STRIDE);
                if (bSimple.intersects(bOther))
                {
                    const PxgIntegerAABB oSimple =
                        pxgArenaLdIntegerAABB(oldBounds + simpleHandle * PXG_BP_AABB_STRIDE);
                    const PxgIntegerAABB oOther =
                        pxgArenaLdIntegerAABB(oldBounds + otherHandle * PXG_BP_AABB_STRIDE);
                    if (!(oSimple.intersects(oOther)))
                    {
                        if (isFirst != 0u || bSimple.mMinMax[0] != bOther.mMinMax[0])
                        {
                            hasContact = true;
                            pair.mVolA = min(simpleHandle, otherHandle);
                            pair.mVolB = max(simpleHandle, otherHandle);
                        }
                    }
                }
            }
        }

        const uint contactMask = pxgBallot(hasContact);
        const uint nbPairs = countbits(contactMask);
        uint outIndex = 0u;
        if (tid.x == 0u && nbPairs != 0u)
            outIndex = pxgArenaAtomicAddU(sharedIndex, nbPairs);
        outIndex = pxgShfl(outIndex, 0u);
        if (hasContact)
        {
            const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;
            if (offset < maxPairs)
                pxgArenaStBroadPhasePair(pairs + offset * PXG_BP_PAIR_STRIDE, pair);
        }
    }
}

void pxgBpBoxPruningAggOntoSingleWgsl(uint bounds, uint oldBounds,
    uint objBoundIndices, uint nbObj, uint simpleHandle, uint groupIds,
    uint pairs, uint sharedIndex, uint isFirst, uint maxPairs, uint3 tid)
{
    const uint nbObjUniform = pxgWgUniform(nbObj);
    PxgIntegerAABB simpleBound;
    PxgIntegerAABB simpleOldBound;
    uint simpleMinX = 0u;
    uint simpleGroup = 0u;
    if (nbObjUniform != 0u)
    {
        simpleBound = pxgArenaLdIntegerAABB(bounds + simpleHandle * PXG_BP_AABB_STRIDE);
        simpleMinX = simpleBound.mMinMax[0];
        simpleGroup = pxgArenaU(groupIds + simpleHandle * 4u);
        simpleOldBound = pxgArenaLdIntegerAABB(oldBounds + simpleHandle * PXG_BP_AABB_STRIDE);
    }

    for (uint i = 0; i < nbObjUniform; i += PXG_WARP_SIZE)
    {
        const uint objId = i + tid.x;
        bool hasContact = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (objId < nbObj)
        {
            const uint handle = pxgArenaU(objBoundIndices + objId * 4u);
            const PxgIntegerAABB bHandle = pxgArenaLdIntegerAABB(bounds + handle * PXG_BP_AABB_STRIDE);
            // Single shape has startMask = 1 (bit 0 only), so countComparisons
            // hits bit 0 iff handle.minX <= simpleMinX.
            if (bHandle.mMinMax[0] <= simpleMinX && pxgArenaU(groupIds + handle * 4u) != simpleGroup)
            {
                if (bHandle.intersects(simpleBound))
                {
                    const PxgIntegerAABB oHandle =
                        pxgArenaLdIntegerAABB(oldBounds + handle * PXG_BP_AABB_STRIDE);
                    if (!(oHandle.intersects(simpleOldBound)))
                    {
                        if (isFirst != 0u || bHandle.mMinMax[0] != simpleMinX)
                        {
                            hasContact = true;
                            pair.mVolA = min(handle, simpleHandle);
                            pair.mVolB = max(handle, simpleHandle);
                        }
                    }
                }
            }
        }

        const uint contactMask = pxgBallot(hasContact);
        const uint nbPairs = countbits(contactMask);
        uint outIndex = 0u;
        if (tid.x == 0u && nbPairs != 0u)
            outIndex = pxgArenaAtomicAddU(sharedIndex, nbPairs);
        outIndex = pxgShfl(outIndex, 0u);
        if (hasContact)
        {
            const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;
            if (offset < maxPairs)
                pxgArenaStBroadPhasePair(pairs + offset * PXG_BP_PAIR_STRIDE, pair);
        }
    }
}
#endif

void pxgBpBoxPruningSingleOntoAgg(PxgIntegerAABB* bounds, PxgIntegerAABB* oldBounds,
    uint simpleHandle, uint* sortedProjections, uint nbProjections, uint* sortedHandles,
    uint* startMasks, uint* boundIndices, uint* groupIds, PxgBroadPhasePair* pairs,
    uint* sharedIndex, uint isFirst, uint maxPairs, uint3 tid)
{
    uint startIdx = 0u;
    uint endIdx = 0u;
    uint totalCount = 0u;
    if (tid.x == 0u)
    {
        totalCount = pxgBpCountComparisons(bounds[simpleHandle], sortedProjections, nbProjections,
            startMasks, startIdx, endIdx, isFirst);
    }
    totalCount = pxgWgUniform(pxgShfl(totalCount, 0u));
    startIdx = pxgShfl(startIdx, 0u);

    for (uint b = 0; b < totalCount; b += PXG_WARP_SIZE)
    {
        const uint cmpId = b + tid.x;
        bool hasContact = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (cmpId < totalCount)
        {
            const uint index = pxgBpGetIndex(startMasks, startIdx, cmpId, 0u);
            const uint otherId = pxgBpGetHandle(sortedHandles[index]);
            const uint otherHandle = boundIndices[otherId];

            if (groupIds[simpleHandle] != groupIds[otherHandle])
            {
                if (bounds[simpleHandle].intersects(bounds[otherHandle]))
                {
                    if (!(oldBounds[simpleHandle].intersects(oldBounds[otherHandle])))
                    {
                        if (isFirst != 0u ||
                            bounds[simpleHandle].mMinMax[0] != bounds[otherHandle].mMinMax[0])
                        {
                            hasContact = true;
                            pair.mVolA = min(simpleHandle, otherHandle);
                            pair.mVolB = max(simpleHandle, otherHandle);
                        }
                    }
                }
            }
        }

        const uint contactMask = pxgBallot(hasContact);
        const uint nbPairs = countbits(contactMask);
        if (nbPairs != 0u)
        {
            uint outIndex = 0u;
            if (tid.x == 0u)
                outIndex = pxgAtomicAddU32(sharedIndex, nbPairs);
            outIndex = pxgShfl(outIndex, 0u);
            if (hasContact)
            {
                const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;
                if (offset < maxPairs)
                    pairs[offset] = pair;
            }
        }
    }
}

void pxgBpBoxPruningAggOntoSingle(PxgIntegerAABB* bounds, PxgIntegerAABB* oldBounds,
    uint* objBoundIndices, uint nbObj, uint simpleHandle, uint* groupIds,
    PxgBroadPhasePair* pairs, uint* sharedIndex, uint isFirst, uint maxPairs, uint3 tid)
{
    const PxgIntegerAABB simpleBound = bounds[simpleHandle];
    const uint simpleMinX = simpleBound.mMinMax[0];
    const uint simpleGroup = groupIds[simpleHandle];
    const PxgIntegerAABB simpleOldBound = oldBounds[simpleHandle];

    for (uint i = 0; i < nbObj; i += PXG_WARP_SIZE)
    {
        const uint objId = i + tid.x;
        bool hasContact = false;
        PxgBroadPhasePair pair = pxgBroadPhasePairDefault();

        if (objId < nbObj)
        {
            const uint handle = objBoundIndices[objId];
            // Single shape has startMask = 1 (bit 0 only), so countComparisons
            // hits bit 0 iff handle.minX <= simpleMinX.
            if (bounds[handle].mMinMax[0] <= simpleMinX && groupIds[handle] != simpleGroup)
            {
                if (bounds[handle].intersects(simpleBound))
                {
                    if (!(oldBounds[handle].intersects(simpleOldBound)))
                    {
                        if (isFirst != 0u || bounds[handle].mMinMax[0] != simpleMinX)
                        {
                            hasContact = true;
                            pair.mVolA = min(handle, simpleHandle);
                            pair.mVolB = max(handle, simpleHandle);
                        }
                    }
                }
            }
        }

        const uint contactMask = pxgBallot(hasContact);
        const uint nbPairs = countbits(contactMask);
        if (nbPairs != 0u)
        {
            uint outIndex = 0u;
            if (tid.x == 0u)
                outIndex = pxgAtomicAddU32(sharedIndex, nbPairs);
            outIndex = pxgShfl(outIndex, 0u);
            if (hasContact)
            {
                const uint offset = countbits(contactMask & ((1u << tid.x) - 1u)) + outIndex;
                if (offset < maxPairs)
                    pairs[offset] = pair;
            }
        }
    }
}

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void doAggPairCollisions(uint desc, uint aggDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgAggregateDescWgsl ad = pxgArenaLdAggregateDescWgsl(aggDesc);
    const PxgBroadPhaseDescWgsl bd = pxgArenaLdBroadPhaseDescWgsl(desc);

    const uint pairs = ad.aggPairs;
    const uint nbAggregatePairs = pxgWgUniform(min(pxgArenaU(ad.aggPairCount), ad.max_agg_pairs));
    const uint maxFoundLostPairs = ad.max_found_lost_pairs;
    const uint gRemovedHandles = bd.aabbMngr_removedHandleMap;
    const uint aggBitmap = ad.removeBitmap;
    const uint bounds = bd.newIntegerBounds;
    const uint oldBounds = bd.oldIntegerBounds;
    const uint groupIds = bd.updateData_groups;
    const uint volumeData = bd.aabbMngr_volumeData;
    const uint aggregates = ad.aggregates;
    const uint foundCounterAddr = aggDesc + 32u;
    const uint lostCounterAddr = aggDesc + 36u;

    for (uint w = 0u; w < 2u; ++w)
    {
        const uint globalWarpIndex = w + 2u * gid.x;
        for (uint i = globalWarpIndex; i < nbAggregatePairs; i += 2u * gridBlocks)
        {
            const PxgAggregatePair pair = pxgArenaLdAggregatePair(pairs + i * PXG_BP_AGGREGATE_PAIR_STRIDE);
            bool activePair = (pair.isDead == 0u);
            bool removedEarly = false;
            bool shouldRemove = false;

            if (activePair)
            {
                const bool isValid0 = (!pxgBpTestBitmapWgsl(pair.actorHandle0, gRemovedHandles));
                const bool isValid1 = (!pxgBpTestBitmapWgsl(pair.actorHandle1, gRemovedHandles));
                if (!isValid0 || !isValid1)
                {
                    if (tid.x == 0u)
                        pxgArenaSetU(aggBitmap + i * 4u, 1u);
                    activePair = false;
                    removedEarly = true;
                }
            }

            bool isAggregate0 = false;
            bool isAggregate1 = false;
            PxgAggregateWgsl agg0;
            PxgAggregateWgsl agg1;
            uint singleHandle = 0u;
            PxgAggregateWgsl targetAgg;

            if (activePair)
            {
                shouldRemove = !pxgArenaLdIntegerAABB(bounds + pair.actorHandle0 * PXG_BP_AABB_STRIDE)
                                    .intersects(pxgArenaLdIntegerAABB(bounds + pair.actorHandle1 * PXG_BP_AABB_STRIDE));

                const PxgVolumeDataWgsl vd0 = pxgArenaLdVolumeData(volumeData + pair.actorHandle0 * 16u);
                const PxgVolumeDataWgsl vd1 = pxgArenaLdVolumeData(volumeData + pair.actorHandle1 * 16u);
                isAggregate0 = pxgVolumeDataIsAggregateWgsl(vd0);
                isAggregate1 = pxgVolumeDataIsAggregateWgsl(vd1);

                if (isAggregate0 && isAggregate1)
                {
                    agg0 = pxgArenaLdAggregateWgsl(aggregates + pxgVolumeDataGetAggregateWgsl(vd0) * PXG_BP_AGGREGATE_STRIDE);
                    agg1 = pxgArenaLdAggregateWgsl(aggregates + pxgVolumeDataGetAggregateWgsl(vd1) * PXG_BP_AGGREGATE_STRIDE);
                }
                else if (!isAggregate0 && isAggregate1)
                {
                    singleHandle = pair.actorHandle0;
                    targetAgg = pxgArenaLdAggregateWgsl(aggregates + pxgVolumeDataGetAggregateWgsl(vd1) * PXG_BP_AGGREGATE_STRIDE);
                }
                else if (isAggregate0 && !isAggregate1)
                {
                    singleHandle = pair.actorHandle1;
                    targetAgg = pxgArenaLdAggregateWgsl(aggregates + pxgVolumeDataGetAggregateWgsl(vd0) * PXG_BP_AGGREGATE_STRIDE);
                }
            }

            const bool runBip = activePair && isAggregate0 && isAggregate1;
            pxgBpBipartiteBoxPruningWgsl(agg0.sortedProjections[0], agg1.sortedProjections[0],
                agg0.sortedHandles[0], agg1.sortedHandles[0], agg0.startMasks[0], agg1.startMasks[0],
                agg0.boundIndices[0], agg1.boundIndices[0], bounds, oldBounds, groupIds,
                runBip ? agg0.size : 0u, runBip ? agg1.size : 0u,
                ad.foundPairReport, foundCounterAddr, false, pair.isNew != 0u,
                maxFoundLostPairs, tid);

            const bool runBipLost = runBip && (pair.isNew == 0u);
            pxgBpBipartiteBoxPruningWgsl(agg0.sortedProjections[1], agg1.sortedProjections[1],
                agg0.sortedHandles[1], agg1.sortedHandles[1], agg0.startMasks[1], agg1.startMasks[1],
                agg0.boundIndices[1], agg1.boundIndices[1], oldBounds, bounds, groupIds,
                runBipLost ? agg0.prevSize : 0u, runBipLost ? agg1.prevSize : 0u,
                ad.lostPairReport, lostCounterAddr, true, false, maxFoundLostPairs, tid);

            const bool runSingleAgg = activePair && (isAggregate0 != isAggregate1);
            const uint singleFirstFound = (!isAggregate0 && isAggregate1) ? 1u : 0u;
            pxgBpBoxPruningSingleOntoAggWgsl(runSingleAgg, bounds, oldBounds, singleHandle,
                targetAgg.sortedProjections[0], targetAgg.size * 2u, targetAgg.sortedHandles[0],
                targetAgg.startMasks[0], targetAgg.boundIndices[0], groupIds,
                ad.foundPairReport, foundCounterAddr, singleFirstFound, maxFoundLostPairs, tid);
            pxgBpBoxPruningAggOntoSingleWgsl(bounds, oldBounds, targetAgg.boundIndices[0],
                runSingleAgg ? targetAgg.size : 0u, singleHandle, groupIds,
                ad.foundPairReport, foundCounterAddr, 1u - singleFirstFound, maxFoundLostPairs, tid);

            const bool runSingleAggLost = runSingleAgg && (pair.isNew == 0u);
            pxgBpBoxPruningSingleOntoAggWgsl(runSingleAggLost, oldBounds, bounds, singleHandle,
                targetAgg.sortedProjections[1], targetAgg.prevSize * 2u, targetAgg.sortedHandles[1],
                targetAgg.startMasks[1], targetAgg.boundIndices[1], groupIds,
                ad.lostPairReport, lostCounterAddr, singleFirstFound, maxFoundLostPairs, tid);
            pxgBpBoxPruningAggOntoSingleWgsl(oldBounds, bounds, targetAgg.boundIndices[1],
                runSingleAggLost ? targetAgg.prevSize : 0u, singleHandle, groupIds,
                ad.lostPairReport, lostCounterAddr, 1u - singleFirstFound, maxFoundLostPairs, tid);

            pxgWaveBarrier();

            if (!removedEarly && tid.x == 0u)
            {
                if (activePair)
                    pxgArenaStU8(pairs + i * PXG_BP_AGGREGATE_PAIR_STRIDE + 8u, 0u); // isNew = 0
                pxgArenaSetU(aggBitmap + i * 4u, shouldRemove ? 1u : 0u);
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void doAggPairCollisions(PxgBroadPhaseDesc* desc, PxgAggregateDesc* aggDesc,
    uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint globalWarpIndex = tid.y + 2u * gid.x;

    PxgAggregatePair* pairs = aggDesc->aggPairs;
    const uint nbAggregatePairs = min(*aggDesc->aggPairCount, aggDesc->max_agg_pairs);

    const uint maxFoundLostPairs = aggDesc->max_found_lost_pairs;

    uint* gRemovedHandles = desc->aabbMngr_removedHandleMap;

    uint* aggBitmap = aggDesc->removeBitmap;

    for (uint i = globalWarpIndex; i < nbAggregatePairs; i += 2u * gridBlocks)
    {
        const PxgAggregatePair pair = pairs[i];
        bool shouldRemove = false;
        if (pair.isDead == 0u)
        {
            PxgIntegerAABB* bounds = desc->newIntegerBounds;
            PxgVolumeData* volumeData = desc->aabbMngr_volumeData;
            PxgAggregate* aggregates = aggDesc->aggregates;

            const bool isValid0 = (!pxgBpTestBitmap(pair.actorHandle0, gRemovedHandles));
            const bool isValid1 = (!pxgBpTestBitmap(pair.actorHandle1, gRemovedHandles));

            if (!isValid0 || !isValid1)
            {
                if (tid.x == 0u)
                    aggBitmap[i] = 1u;

                pxgWaveBarrier();
                continue;
            }

            shouldRemove = !bounds[pair.actorHandle0].intersects(bounds[pair.actorHandle1]);

            const bool isAggregate0 = pxgVolumeDataIsAggregate(volumeData[pair.actorHandle0]);
            const bool isAggregate1 = pxgVolumeDataIsAggregate(volumeData[pair.actorHandle1]);

            PxgIntegerAABB* oldBounds = desc->oldIntegerBounds;
            uint* groupIds = desc->updateData_groups;

            if (isAggregate0 && isAggregate1)
            {
                PxgAggregate* agg0 = &aggregates[pxgVolumeDataGetAggregate(volumeData[pair.actorHandle0])];
                PxgAggregate* agg1 = &aggregates[pxgVolumeDataGetAggregate(volumeData[pair.actorHandle1])];

                pxgBpBipartiteBoxPruning(agg0->sortedProjections[0], agg1->sortedProjections[0],
                    agg0->sortedHandles[0], agg1->sortedHandles[0], agg0->startMasks[0], agg1->startMasks[0],
                    agg0->boundIndices[0], agg1->boundIndices[0], bounds, oldBounds, groupIds,
                    agg0->size, agg1->size, aggDesc->foundPairReport, &aggDesc->sharedFoundPairIndex,
                    false, pair.isNew != 0u, maxFoundLostPairs, tid);

                if (pair.isNew == 0u)
                {
                    pxgBpBipartiteBoxPruning(agg0->sortedProjections[1], agg1->sortedProjections[1],
                        agg0->sortedHandles[1], agg1->sortedHandles[1], agg0->startMasks[1], agg1->startMasks[1],
                        agg0->boundIndices[1], agg1->boundIndices[1], oldBounds, bounds, groupIds,
                        agg0->prevSize, agg1->prevSize, aggDesc->lostPairReport, &aggDesc->sharedLostPairIndex,
                        true, false, maxFoundLostPairs, tid);
                }
            }
            else if (!isAggregate0 && isAggregate1)
            {
                PxgAggregate* agg1 = &aggregates[pxgVolumeDataGetAggregate(volumeData[pair.actorHandle1])];
                const uint h0 = pair.actorHandle0;

                pxgBpBoxPruningSingleOntoAgg(bounds, oldBounds, h0, agg1->sortedProjections[0],
                    agg1->size * 2u, agg1->sortedHandles[0], agg1->startMasks[0], agg1->boundIndices[0],
                    groupIds, aggDesc->foundPairReport, &aggDesc->sharedFoundPairIndex, 1u, maxFoundLostPairs, tid);
                pxgBpBoxPruningAggOntoSingle(bounds, oldBounds, agg1->boundIndices[0], agg1->size, h0,
                    groupIds, aggDesc->foundPairReport, &aggDesc->sharedFoundPairIndex, 0u, maxFoundLostPairs, tid);

                if (pair.isNew == 0u)
                {
                    pxgBpBoxPruningSingleOntoAgg(oldBounds, bounds, h0, agg1->sortedProjections[1],
                        agg1->prevSize * 2u, agg1->sortedHandles[1], agg1->startMasks[1], agg1->boundIndices[1],
                        groupIds, aggDesc->lostPairReport, &aggDesc->sharedLostPairIndex, 1u, maxFoundLostPairs, tid);
                    pxgBpBoxPruningAggOntoSingle(oldBounds, bounds, agg1->boundIndices[1], agg1->prevSize, h0,
                        groupIds, aggDesc->lostPairReport, &aggDesc->sharedLostPairIndex, 0u, maxFoundLostPairs, tid);
                }
            }
            else if (isAggregate0 && !isAggregate1)
            {
                PxgAggregate* agg0 = &aggregates[pxgVolumeDataGetAggregate(volumeData[pair.actorHandle0])];
                const uint h1 = pair.actorHandle1;

                pxgBpBoxPruningAggOntoSingle(bounds, oldBounds, agg0->boundIndices[0], agg0->size, h1,
                    groupIds, aggDesc->foundPairReport, &aggDesc->sharedFoundPairIndex, 1u, maxFoundLostPairs, tid);
                pxgBpBoxPruningSingleOntoAgg(bounds, oldBounds, h1, agg0->sortedProjections[0],
                    agg0->size * 2u, agg0->sortedHandles[0], agg0->startMasks[0], agg0->boundIndices[0],
                    groupIds, aggDesc->foundPairReport, &aggDesc->sharedFoundPairIndex, 0u, maxFoundLostPairs, tid);

                if (pair.isNew == 0u)
                {
                    pxgBpBoxPruningAggOntoSingle(oldBounds, bounds, agg0->boundIndices[1], agg0->prevSize, h1,
                        groupIds, aggDesc->lostPairReport, &aggDesc->sharedLostPairIndex, 1u, maxFoundLostPairs, tid);
                    pxgBpBoxPruningSingleOntoAgg(oldBounds, bounds, h1, agg0->sortedProjections[1],
                        agg0->prevSize * 2u, agg0->sortedHandles[1], agg0->startMasks[1], agg0->boundIndices[1],
                        groupIds, aggDesc->lostPairReport, &aggDesc->sharedLostPairIndex, 0u, maxFoundLostPairs, tid);
                }
            }

            pxgWaveBarrier();

            if (tid.x == 0u)
            {
                pairs[i].isNew = 0u;
            }
        }

        if (tid.x == 0u)
        {
            aggBitmap[i] = shouldRemove ? 1u : 0u;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void aggCopyReports(uint aggDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgAggregateDescWgsl d = pxgArenaLdAggregateDescWgsl(aggDesc);
    const uint nbCreatedPairs = d.sharedFoundPairIndex;
    const uint nbLostPairs = d.sharedLostPairIndex;

    const uint foundReports = d.foundPairReport;
    const uint lostReports = d.lostPairReport;

    const uint foundReportMap = d.foundPairReportMap;
    const uint lostReportMap = d.lostPairReportMap;

    const uint max_found_lost_pairs = d.max_found_lost_pairs;

    const uint idx = tid.x;

    const bool foundOverflow = (nbCreatedPairs > max_found_lost_pairs);
    const bool lostOverflow = (nbLostPairs > max_found_lost_pairs);
    if (tid.x == 0u && gid.x == 0u)
    {
        // A "fake" overflow is possible in the addAggPairs stage if there are
        // too many candidate pairs from the broadphase.
        pxgArenaStU8(aggDesc + 128u,
            (d.found_pairs_overflow_flags != 0u || foundOverflow) ? 1u : 0u);
        pxgArenaStU8(aggDesc + 129u, lostOverflow ? 1u : 0u);
    }

    const uint tNbCreatedPairs = foundOverflow ? max_found_lost_pairs : nbCreatedPairs;
    const uint tNbLostPairs = lostOverflow ? max_found_lost_pairs : nbLostPairs;

    const uint nbCreateElements = (tNbCreatedPairs * 8u) / 4u;
    const uint nbLostElements = (tNbLostPairs * 8u) / 4u;

    const uint stride = 256u * gridBlocks;
    for (uint i = idx; i < nbCreateElements; i += stride)
        pxgArenaSetU(foundReportMap + i * 4u, pxgArenaU(foundReports + i * 4u));

    for (uint i = idx; i < nbLostElements; i += stride)
        pxgArenaSetU(lostReportMap + i * 4u, pxgArenaU(lostReports + i * 4u));
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void aggCopyReports(PxgAggregateDesc* aggDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint nbCreatedPairs = aggDesc->sharedFoundPairIndex;
    const uint nbLostPairs = aggDesc->sharedLostPairIndex;

    uint* foundReports = (uint*)(aggDesc->foundPairReport);
    uint* lostReports = (uint*)(aggDesc->lostPairReport);

    uint* foundReportMap = (uint*)(aggDesc->foundPairReportMap);
    uint* lostReportMap = (uint*)(aggDesc->lostPairReportMap);

    const uint max_found_lost_pairs = aggDesc->max_found_lost_pairs;

    const uint idx = tid.x;

    const bool foundOverflow = (nbCreatedPairs > max_found_lost_pairs);
    const bool lostOverflow = (nbLostPairs > max_found_lost_pairs);
    if (tid.x == 0u && gid.x == 0u)
    {
        // A "fake" overflow is possible in the addAggPairs stage if there are
        // too many candidate pairs from the broadphase.
        aggDesc->found_pairs_overflow_flags = (aggDesc->found_pairs_overflow_flags != 0u || foundOverflow) ? uint8_t(1) : uint8_t(0);
        aggDesc->lost_pairs_overflow_flags = lostOverflow ? uint8_t(1) : uint8_t(0);
    }

    const uint tNbCreatedPairs = foundOverflow ? max_found_lost_pairs : nbCreatedPairs;
    const uint tNbLostPairs = lostOverflow ? max_found_lost_pairs : nbLostPairs;

    const uint nbCreateElements = (tNbCreatedPairs * 8u) / 4u;
    const uint nbLostElements = (tNbLostPairs * 8u) / 4u;

    const uint stride = 256u * gridBlocks;
    for (uint i = idx; i < nbCreateElements; i += stride)
        foundReportMap[i] = foundReports[i];

    for (uint i = idx; i < nbLostElements; i += stride)
        lostReportMap[i] = lostReports[i];
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void addAggPairsStage1(uint aggDesc, uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const PxgAggregateDescWgsl a = pxgArenaLdAggregateDescWgsl(aggDesc);

    const uint foundAddPairs = b.foundAggPairReport;
    const uint nbFoundAggPairs = b.sharedFoundAggPairIndex;
    const uint nbFoundPairsSafe = min(nbFoundAggPairs, a.max_found_lost_pairs);

    const uint globalThreadIdx = tid.x;

    // PxgFreeBufferList { uint numFreeIndices; uint maxIndex; }
    const uint numFreeIndices = pxgArenaU(a.freeBufferList);
    const uint maxIndex = pxgArenaU(a.freeBufferList + 4u);
    const uint freeIndices = a.freeIndices;

    const uint aggPairs = a.aggPairs;
    const uint maxAggPairs = a.max_agg_pairs;

    const uint stride = 1024u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbFoundPairsSafe; i += stride)
    {
        // Where do we get the entry ID from.
        uint index = 0u;
        if (i < numFreeIndices)
        {
            const uint freeIndex = (numFreeIndices - i - 1u);
            index = pxgArenaU(freeIndices + freeIndex * 4u);
        }
        else
        {
            const uint offset = i - numFreeIndices;
            index = maxIndex + offset;
        }

        if (index < maxAggPairs)
        {
            const PxgBroadPhasePair src =
                pxgArenaLdBroadPhasePair(foundAddPairs + i * PXG_BP_PAIR_STRIDE);
            const uint p = aggPairs + index * PXG_BP_AGGREGATE_PAIR_STRIDE;
            pxgArenaSetU(p + 0u, src.mVolA);
            pxgArenaSetU(p + 4u, src.mVolB);
            pxgArenaSetU(p + 8u, 1u); // isNew=1, isDead=0, pad=0
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addAggPairsStage2(uint aggDesc, uint bpDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIdx = tid.x;

    if (globalThreadIdx == 0u)
    {
        const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
        const PxgAggregateDescWgsl a = pxgArenaLdAggregateDescWgsl(aggDesc);

        const uint nbFoundAggPairs = b.sharedFoundAggPairIndex;
        const uint nbFoundAggPairsSafe = min(nbFoundAggPairs, a.max_found_lost_pairs);
        const uint nbFreeInds = pxgArenaU(a.freeBufferList);
        uint newFreeInds = 0u;
        uint numToIncrement = 0u;

        if (nbFreeInds >= nbFoundAggPairsSafe)
            newFreeInds = nbFreeInds - nbFoundAggPairsSafe;
        else
            numToIncrement = nbFoundAggPairsSafe - nbFreeInds;

        pxgArenaSetU(a.freeBufferList, newFreeInds);

        uint maxIndex = pxgArenaU(a.freeBufferList + 4u) + numToIncrement;

        // aggPairOverflowCount is pinned memory, aggPairCount is device memory.
        pxgArenaSetU(aggDesc + 120u, maxIndex);

        if (maxIndex > a.max_agg_pairs)
        {
            pxgArenaStU8(aggDesc + 130u, 1u); // agg_pairs_overflow_flags
            maxIndex = a.max_agg_pairs;
        }

        pxgArenaSetU(a.freeBufferList + 4u, maxIndex);
        pxgArenaSetU(a.aggPairCount, maxIndex);

        // The aggregate found pairs count can already overflow in the regular
        // broadphase, because any found pair with an aggregate takes a slot.
        if (nbFoundAggPairs > a.max_found_lost_pairs)
        {
            pxgArenaStU8(aggDesc + 128u, 1u);              // found_pairs_overflow_flags
            pxgArenaSetU(aggDesc + 124u, nbFoundAggPairs); // foundCandidatePairOverflowCount
        }
    }
}
#else
[shader("compute")]
[numthreads(1024, 1, 1)]
void addAggPairsStage1(PxgAggregateDesc* aggDesc, PxgBroadPhaseDesc* bpDesc,
    uint3 tid : SV_DispatchThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    PxgBroadPhasePair* foundAddPairs = bpDesc->foundAggPairReport;
    const uint nbFoundAggPairs = bpDesc->sharedFoundAggPairIndex;
    const uint nbFoundPairsSafe = min(nbFoundAggPairs, aggDesc->max_found_lost_pairs);

    const uint globalThreadIdx = tid.x;

    const uint numFreeIndices = aggDesc->freeBufferList->numFreeIndices;
    const uint maxIndex = aggDesc->freeBufferList->maxIndex;
    uint* freeIndices = aggDesc->freeIndices;

    PxgAggregatePair* aggPairs = aggDesc->aggPairs;

    const uint maxAggPairs = aggDesc->max_agg_pairs;

    const uint stride = 1024u * gridBlocks;
    for (uint i = globalThreadIdx; i < nbFoundPairsSafe; i += stride)
    {
        // Where do we get the entry ID from.
        uint index = 0u;
        if (i < numFreeIndices)
        {
            const uint freeIndex = (numFreeIndices - i - 1u);
            index = freeIndices[freeIndex];
        }
        else
        {
            const uint offset = i - numFreeIndices;
            index = maxIndex + offset;
        }

        if (index < maxAggPairs)
        {
            aggPairs[index].actorHandle0 = foundAddPairs[i].mVolA;
            aggPairs[index].actorHandle1 = foundAddPairs[i].mVolB;
            aggPairs[index].isNew = 1u;
            aggPairs[index].isDead = 0u;
            aggPairs[index].pad = 0; // keep uninitialized-memory reports readable
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void addAggPairsStage2(PxgAggregateDesc* aggDesc, PxgBroadPhaseDesc* bpDesc,
    uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIdx = tid.x;

    if (globalThreadIdx == 0u)
    {
        const uint nbFoundAggPairs = bpDesc->sharedFoundAggPairIndex;
        const uint nbFoundAggPairsSafe = min(nbFoundAggPairs, aggDesc->max_found_lost_pairs);
        const uint nbFreeInds = aggDesc->freeBufferList->numFreeIndices;
        uint newFreeInds = 0u;
        uint numToIncrement = 0u;

        if (nbFreeInds >= nbFoundAggPairsSafe)
            newFreeInds = nbFreeInds - nbFoundAggPairsSafe;
        else
            numToIncrement = nbFoundAggPairsSafe - nbFreeInds;

        aggDesc->freeBufferList->numFreeIndices = newFreeInds;

        uint maxIndex = aggDesc->freeBufferList->maxIndex + numToIncrement;

        // aggPairOverflowCount is pinned memory, aggPairCount is device memory.
        aggDesc->aggPairOverflowCount = maxIndex;

        if (maxIndex > aggDesc->max_agg_pairs)
        {
            aggDesc->agg_pairs_overflow_flags = 1u;
            maxIndex = aggDesc->max_agg_pairs;
        }

        aggDesc->freeBufferList->maxIndex = maxIndex;
        *aggDesc->aggPairCount = maxIndex;

        // The aggregate found pairs count can already overflow in the regular
        // broadphase, because any found pair with an aggregate takes a slot.
        if (nbFoundAggPairs > aggDesc->max_found_lost_pairs)
        {
            aggDesc->found_pairs_overflow_flags = 1u;
            aggDesc->foundCandidatePairOverflowCount = nbFoundAggPairs;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 32, 1)]
void removeAggPairsStage1(uint aggDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgAggregateDescWgsl a = pxgArenaLdAggregateDescWgsl(aggDesc);
    // Compute a run sum of all removed pairs and the total number of pairs removed.
    const uint nbAggregatePairs = pxgWgUniform(pxgArenaU(a.aggPairCount));
    const uint nbAggPairMasks = nbAggregatePairs;
    const uint aggBitmap = a.removeBitmap;
    const uint aggHisto = a.removeHistogram;

    const uint nbWarpsPerWave = PXG_BP_AGGREGATE_REMOVE_WARPS * gridBlocks;
    const uint nbWarpsRequired = ((nbAggPairMasks + 31u) / 32u);
    const uint globalWarpIndex = tid.y + gid.x * 32u;
    const uint nbIterations = (nbWarpsRequired + nbWarpsPerWave - 1u) / nbWarpsPerWave;

    for (uint i = 0; i < nbIterations; ++i)
    {
        const uint idx = i * nbWarpsPerWave + globalWarpIndex;
        const uint thIdx = idx * PXG_WARP_SIZE + tid.x;

        uint remove = 0u;
        if (thIdx < nbAggPairMasks)
            remove = pxgArenaU(aggBitmap + thIdx * 4u);

        const uint mask = pxgBallot(remove != 0u);

        if (tid.x == 0u)
            pxgBpAggRemoveShWarpSum[tid.y] = countbits(mask);

        GroupMemoryBarrierWithGroupSync();

        // Workgroup-uniform accumulation across the 32 warp sums.
        if (tid.x == 0u && tid.y == 0u)
        {
            uint blockCount = 0u;
            for (uint w = 0u; w < PXG_BP_AGGREGATE_REMOVE_WARPS; ++w)
                blockCount += pxgBpAggRemoveShWarpSum[w];
            pxgArenaSetU(aggHisto + (gid.x + i * gridBlocks) * 4u, blockCount);
        }

        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(32, 32, 1)]
void removeAggPairsStage2(uint aggDesc, uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    const PxgAggregateDescWgsl a = pxgArenaLdAggregateDescWgsl(aggDesc);
    // Compute a run sum of all removed pairs and the total number of pairs removed.
    const uint nbAggregatePairs = pxgWgUniform(pxgArenaU(a.aggPairCount));
    const uint aggPairs = a.aggPairs;
    const uint nbAggPairMasks = nbAggregatePairs;
    const uint aggBitmap = a.removeBitmap;
    const uint aggHisto = a.removeHistogram;
    const uint numFreeInds = pxgArenaU(a.freeBufferList);
    const uint freeIndices = a.freeIndices;

    const uint nbWarpsPerWave = PXG_BP_AGGREGATE_REMOVE_WARPS * gridBlocks;
    const uint nbWarpsRequired = ((nbAggPairMasks + 31u) / 32u);
    const uint globalWarpIndex = tid.y + gid.x * 32u;
    const uint nbIterations = (nbWarpsRequired + nbWarpsPerWave - 1u) / nbWarpsPerWave;

    GroupMemoryBarrierWithGroupSync();

    uint accum = 0u;

    for (uint i = 0; i < nbIterations; ++i)
    {
        const uint idx = i * nbWarpsPerWave + globalWarpIndex;
        const uint thIdx = idx * PXG_WARP_SIZE + tid.x;

        // Do the run sum for the next 32 blocks of work, accumulating the summation.
        const uint val = pxgArenaU(aggHisto + (tid.x + i * 32u) * 4u);
        const uint blockSum = pxgWarpScanAdd(val);
        const uint totalBlockSum = pxgShfl(blockSum, 31u);
        const uint blockOffset = pxgShfl(blockSum - val, gid.x) + accum;

        accum += totalBlockSum;

        uint remove = 0u;
        if (thIdx < nbAggPairMasks)
            remove = pxgArenaU(aggBitmap + thIdx * 4u);

        const uint removeMask = pxgBallot(remove != 0u);
        const uint offsetInWarp = countbits(removeMask & ((1u << tid.x) - 1u));

        if (tid.x == 31u)
            pxgBpAggRemoveShWarpSum[tid.y] = countbits(removeMask);

        GroupMemoryBarrierWithGroupSync();

        // Now do a block accumulation.
        const uint ws = pxgBpAggRemoveShWarpSum[tid.x];
        const uint blockCount = pxgWarpScanAdd(ws);
        const uint warpOffset = pxgShfl(blockCount - ws, tid.y);

        const uint outputIndex = blockOffset + warpOffset + offsetInWarp;

        if (remove != 0u)
        {
            // Get the index we need to remove. PxgAggregatePair { a0, a1, isNew@8(u8), isDead@9(u8), pad@10(u16) }.
            pxgArenaStU8(aggPairs + thIdx * PXG_BP_AGGREGATE_PAIR_STRIDE + 9u, 1u);
            pxgArenaSetU(freeIndices + (numFreeInds + outputIndex) * 4u, thIdx);
        }
    }

    if (tid.x == 0u && tid.y == 0u && gid.x == 0u)
        pxgArenaSetU(aggDesc + 88u, accum); // nbRemoved
}
#else
[shader("compute")]
[numthreads(32, 32, 1)]
void removeAggPairsStage1(PxgAggregateDesc* aggDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    // Compute a run sum of all removed pairs and the total number of pairs removed.
    const uint nbAggregatePairs = *aggDesc->aggPairCount;
    const uint nbAggPairMasks = nbAggregatePairs;
    uint* aggBitmap = aggDesc->removeBitmap;
    uint* aggHisto = aggDesc->removeHistogram;

    const uint nbWarpsPerWave = PXG_BP_AGGREGATE_REMOVE_WARPS * gridBlocks;

    const uint nbWarpsRequired = ((nbAggPairMasks + 31u) / 32u);

    const uint globalWarpIndex = tid.y + gid.x * 32u;

    const uint nbIterations = (nbWarpsRequired + nbWarpsPerWave - 1u) / nbWarpsPerWave;

    for (uint i = 0; i < nbIterations; ++i)
    {
        const uint idx = i * nbWarpsPerWave + globalWarpIndex;

        const uint thIdx = idx * PXG_WARP_SIZE + tid.x;

        uint remove = 0u;
        if (thIdx < nbAggPairMasks)
            remove = aggBitmap[thIdx];

        const uint mask = pxgBallot(remove != 0u);

        if (tid.x == 0u)
            pxgBpAggRemoveShWarpSum[tid.y] = countbits(mask);

        GroupMemoryBarrierWithGroupSync();

        // Now do a block accumulation, then output the block accumulation.
        if (tid.y == 0u)
        {
            // Only the first warp does this.
            const uint ws = pxgBpAggRemoveShWarpSum[tid.x];
            const uint blockCount = pxgWarpReductionAdd(ws);
            if (tid.x == 0u)
                aggHisto[gid.x + i * gridBlocks] = blockCount;
        }
    }
}

[shader("compute")]
[numthreads(32, 32, 1)]
void removeAggPairsStage2(PxgAggregateDesc* aggDesc, uint3 gid : SV_GroupID,
    uint3 tid : SV_GroupThreadID)
{
    const uint gridBlocks = pxgGridDimX();
    // Compute a run sum of all removed pairs and the total number of pairs removed.
    const uint nbAggregatePairs = *aggDesc->aggPairCount;
    PxgAggregatePair* aggPairs = aggDesc->aggPairs;
    const uint nbAggPairMasks = nbAggregatePairs;
    uint* aggBitmap = aggDesc->removeBitmap;
    uint* aggHisto = aggDesc->removeHistogram;
    const uint numFreeInds = aggDesc->freeBufferList->numFreeIndices;
    uint* freeIndices = aggDesc->freeIndices;

    const uint nbWarpsPerWave = PXG_BP_AGGREGATE_REMOVE_WARPS * gridBlocks;

    const uint nbWarpsRequired = ((nbAggPairMasks + 31u) / 32u);

    const uint globalWarpIndex = tid.y + gid.x * 32u;

    const uint nbIterations = (nbWarpsRequired + nbWarpsPerWave - 1u) / nbWarpsPerWave;

    GroupMemoryBarrierWithGroupSync();

    uint accum = 0u;

    for (uint i = 0; i < nbIterations; ++i)
    {
        const uint idx = i * nbWarpsPerWave + globalWarpIndex;

        const uint thIdx = idx * PXG_WARP_SIZE + tid.x;

        // Do the run sum for the next 32 blocks of work, accumulating the summation.
        const uint val = aggHisto[tid.x + i * 32u];

        const uint blockSum = pxgWarpScanAdd(val);

        const uint totalBlockSum = pxgShfl(blockSum, 31u);

        // The offset is stored in the thread corresponding to our block index.
        const uint blockOffset = pxgShfl(blockSum - val, gid.x) + accum;

        accum += totalBlockSum;

        uint remove = 0u;
        if (thIdx < nbAggPairMasks)
            remove = aggBitmap[thIdx];

        const uint removeMask = pxgBallot(remove != 0u);
        const uint offsetInWarp = countbits(removeMask & ((1u << tid.x) - 1u));

        if (tid.x == 31u)
            pxgBpAggRemoveShWarpSum[tid.y] = countbits(removeMask);

        GroupMemoryBarrierWithGroupSync();

        // Now do a block accumulation.
        const uint ws = pxgBpAggRemoveShWarpSum[tid.x];
        const uint blockCount = pxgWarpScanAdd(ws);
        const uint warpOffset = pxgShfl(blockCount - ws, tid.y);

        const uint outputIndex = blockOffset + warpOffset + offsetInWarp;

        if (remove != 0u)
        {
            // Get the index we need to remove.
            aggPairs[thIdx].isDead = 1u;
            freeIndices[numFreeInds + outputIndex] = thIdx;
        }
    }

    if (tid.x == 0u && tid.y == 0u && gid.x == 0u)
    {
        aggDesc->nbRemoved = accum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void removeAggPairsStage3(uint aggDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIdx = tid.x;

    if (globalThreadIdx == 0u)
    {
        const PxgAggregateDescWgsl d = pxgArenaLdAggregateDescWgsl(aggDesc);
        // PxgFreeBufferList { uint numFreeIndices; uint maxIndex; }
        const uint freeList = d.freeBufferList;
        pxgArenaSetU(freeList, pxgArenaU(freeList) + d.nbRemoved);
    }
}

[shader("compute")]
[numthreads(128, 2, 1)]
void markAddedAndDeletedAggregatedBounds(uint bpDesc, uint aggDesc,
    uint deletedAggregatedBounds, uint numDeletedAggregatedBounds, uint addedAggregatedBounds,
    uint numAddedAggregatedBounds, uint3 tid : SV_DispatchThreadID)
{
    // threadIdx.y == 0 -> addedAggregatedBounds, threadIdx.y == 1 -> deletedAggregatedBounds
    const uint globalThreadIdx = tid.x;
    const uint maxCount = tid.y != 0u ? numDeletedAggregatedBounds : numAddedAggregatedBounds;

    const PxgBroadPhaseDescWgsl b = pxgArenaLdBroadPhaseDescWgsl(bpDesc);
    const uint bounds = b.newIntegerBounds;
    const uint oldBounds = b.oldIntegerBounds;
    const uint src = tid.y != 0u ? deletedAggregatedBounds : addedAggregatedBounds;

    if (globalThreadIdx < maxCount)
    {
        const uint handle = pxgArenaU(src + globalThreadIdx * 4u);

        PxgIntegerAABB empty;
        empty.mMinMax[0] = 0xff7fffffu;
        empty.mMinMax[1] = 0xff7fffffu;
        empty.mMinMax[2] = 0xff7fffffu;
        empty.mMinMax[3] = 0x00800000u;
        empty.mMinMax[4] = 0x00800000u;
        empty.mMinMax[5] = 0x00800000u;

        if (tid.y == 1u) // invalidate both for deleted bounds
            pxgArenaStIntegerAABB(bounds + handle * PXG_BP_AABB_STRIDE, empty);

        pxgArenaStIntegerAABB(oldBounds + handle * PXG_BP_AABB_STRIDE, empty);
    }
}
#else
[shader("compute")]
[numthreads(32, 1, 1)]
void removeAggPairsStage3(PxgAggregateDesc* aggDesc, uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIdx = tid.x;

    if (globalThreadIdx == 0u)
    {
        const uint nbRemoved = aggDesc->nbRemoved;
        aggDesc->freeBufferList->numFreeIndices += nbRemoved;
    }
}

[shader("compute")]
[numthreads(128, 2, 1)]
void markAddedAndDeletedAggregatedBounds(PxgBroadPhaseDesc* bpDesc, PxgAggregateDesc* aggDesc,
    uint* deletedAggregatedBounds, uint numDeletedAggregatedBounds, uint* addedAggregatedBounds,
    uint numAddedAggregatedBounds, uint3 tid : SV_DispatchThreadID)
{
    // threadIdx.y == 0 -> addedAggregatedBounds, threadIdx.y == 1 -> deletedAggregatedBounds
    const uint globalThreadIdx = tid.x;
    const uint maxCount = tid.y != 0u ? numDeletedAggregatedBounds : numAddedAggregatedBounds;

    PxgIntegerAABB* bounds = bpDesc->newIntegerBounds;
    PxgIntegerAABB* oldBounds = bpDesc->oldIntegerBounds;
    uint* src = tid.y != 0u ? deletedAggregatedBounds : addedAggregatedBounds;

    if (globalThreadIdx < maxCount)
    {
        const uint handle = src[globalThreadIdx];

        if (tid.y == 1u) // invalidate both for deleted bounds
        {
            bounds[handle].setEmpty();
        }

        oldBounds[handle].setEmpty();
    }
}
#endif

#endif
