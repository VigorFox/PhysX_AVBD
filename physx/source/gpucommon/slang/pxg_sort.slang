// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpucommon/src/CUDA/RadixSort.cuh and radixSortImpl.cu.
//
// ABI delta vs the CUDA reference: the grid-stride copy kernels in
// pxg_sort_copy.slang take an explicit grid dimension because Slang exposes
// no gridDim builtin. Every sort entry keeps the reference parameter list.

#ifndef PXG_SLANG_SORT_H
#define PXG_SLANG_SORT_H

#include "pxg_runtime.slang"

static const uint PXG_RADIX_SIZE = 16u;
static const uint PXG_RADIX_ACCUM_SIZE = 8u;
#if defined(PXG_TARGET_METAL)
// Apple Silicon (e.g. M4 AGX) hits a ~680x register-spill cliff at 1024 threads/TG
// for high-register radix-sort kernels. 512 threads/TG keeps PXG_WARP_PERBLOCK_SIZE
// == PXG_RADIX_SIZE == 16, halves threadgroup memory (~11 KB), eliminates spilling,
// and produces the exact same 16x32 gRadixCount layout.
static const uint PXG_RADIX_SORT_BLOCK = 512u;
#else
static const uint PXG_RADIX_SORT_BLOCK = 1024u;
#endif
static const uint PXG_RADIX_SORT_GRID = 32u;
static const uint PXG_WARP_PERBLOCK_SIZE = PXG_RADIX_SORT_BLOCK / PXG_WARP_SIZE;

// PxgRadixSortDesc / PxgRadixSortBlockDesc in PxgRadixSortDesc.h.
// WGSL has no pointers, so the WebGPU mirror stores 32-bit arena byte offsets.
#if PXG_WGSL
struct PxgRadixSortDesc
{
    uint inputKeys;
    uint inputRanks;
    uint outputKeys;
    uint outputRanks;
    uint radixBlockCounts;
    uint count;
};

struct PxgRadixSortBlockDesc
{
    uint inputKeys;
    uint inputRanks;
    uint outputKeys;
    uint outputRanks;
    uint radixBlockCounts;
    uint count;
    uint numKeys;
};
#else
struct PxgRadixSortDesc
{
    uint* inputKeys;
    uint* inputRanks;
    uint* outputKeys;
    uint* outputRanks;
    uint* radixBlockCounts;
    uint count;
};

struct PxgRadixSortBlockDesc
{
    uint* inputKeys;
    uint* inputRanks;
    uint* outputKeys;
    uint* outputRanks;
    uint* radixBlockCounts;
    uint count;
    uint* numKeys;
};
#endif

struct PxgRadixAccum
{
    uint radixAccum[PXG_RADIX_ACCUM_SIZE];
};

uint4 pxgGetRadix(uint4 input, uint startBit)
{
    uint4 radix;
    radix.x = (input.x >> startBit) & 0xFu;
    radix.y = (input.y >> startBit) & 0xFu;
    radix.z = (input.z >> startBit) & 0xFu;
    radix.w = (input.w >> startBit) & 0xFu;
    return radix;
}

uint pxgGetRadix(uint input, uint startBit)
{
    return (input >> startBit) & 0xFu;
}

// Pads the tail of the last uint4 with 0xffffffff so every lane sees a
// maximal key. Returns the number of valid keys.
uint pxgSanitizeKeys(inout uint4 keyValue, uint id, uint count)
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

// Accumulate each warp's radix histogram. radixAccum is half the size of
// RADIX_SIZE: every entry holds two 16-bit counters.
#if PXG_WGSL
// WGSL has no pointers: every device pointer is a 32-bit byte offset into
// `gPxgArena`, so each helper below takes offsets and indexes the arena.
uint4 pxgReadRadixGroupWgsl(uint src, uint group, uint count)
{
    const uint start = group * 4u;
    if (start >= count)
        return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    if (count - start >= 4u)
        return pxgArenaLdUint4(src + group * 16u);
    const uint base = src + group * 16u;
    return uint4(
        pxgArenaU(base + 0u),
        (count - start) > 1u ? pxgArenaU(base + 4u) : 0xFFFFFFFFu,
        (count - start) > 2u ? pxgArenaU(base + 8u) : 0xFFFFFFFFu,
        0xFFFFFFFFu);
}

void pxgRadixSortWarp(uint gInputKeys, uint idx, uint count, uint stride,
    uint startBit, uint startIdx, uint totalCount, inout PxgRadixAccum radixAccum)
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = pxgReadRadixGroupWgsl(gInputKeys, gInputIdx, totalCount);

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix(keyValue, startBit);

        [unroll]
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
uint4 pxgReadRadixGroup(uint4* src, uint group, uint count)
{
    const uint start = group * 4u;
    if (start >= count)
        return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    if (count - start >= 4u)
        return src[group];
    uint* words = (uint*)(src + group);
    return uint4(
        words[0],
        (count - start) > 1u ? words[1] : 0xFFFFFFFFu,
        (count - start) > 2u ? words[2] : 0xFFFFFFFFu,
        0xFFFFFFFFu);
}

void pxgRadixSortWarp(uint4* gInputKeys, uint idx, uint count, uint stride,
    uint startBit, uint startIdx, uint totalCount, inout PxgRadixAccum radixAccum)
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = pxgReadRadixGroup(gInputKeys, gInputIdx, totalCount);

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix(keyValue, startBit);

        [unroll]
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

// Exclusive scan across the warps of a block. `idx` is the global thread index
// (threadIdx.x in the reference); the reference relies on __shfl_sync taking
// the source lane modulo the warp width.
uint pxgScanRadixWarps(uint idx, uint threadIndexInWarp, uint originalVal, uint value)
{
    const uint radixIndex = threadIndexInWarp & (PXG_WARP_PERBLOCK_SIZE - 1u);

    uint val = originalVal;
    for (uint a = 1u; a < PXG_WARP_PERBLOCK_SIZE; a *= 2u)
    {
        const uint temp = pxgShflUp(val, a);
        if (radixIndex >= a) val += temp;
    }
    return val - value;
}

// ---------------------------------------------------------------------------
// Shared scratch. Slang groupshared arrays are file scope, so each device
// routine owns a distinct buffer (indexed directly so SPIR-V preserves the
// Workgroup storage class with zero PhysicalStorageBuffer pointer casts).

groupshared uint pxgSortSingleBlockSum[PXG_RADIX_SIZE * PXG_WARP_PERBLOCK_SIZE];
groupshared uint pxgSortBetweenBlocksSum[PXG_RADIX_SIZE];
groupshared uint pxgSortBetweenBlocks[PXG_RADIX_SIZE * PXG_RADIX_SORT_GRID];
groupshared uint pxgSortRadixSum[PXG_RADIX_SIZE * PXG_WARP_PERBLOCK_SIZE];
groupshared uint pxgSortRadixSumSum[PXG_RADIX_SIZE];
groupshared uint pxgSortRadixCount[PXG_RADIX_SIZE];
// Share a single 16 KB workgroup staging array between keys and ranks so total
// workgroup shared memory stays <= 21 KB (fits Intel UHD 770 32 KB Vulkan/WebGPU cap).
groupshared uint pxgSortScratch[PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE * 4u];

#if PXG_WGSL
void pxgScanRadixes(uint idx, uint warpIndexInBlock, uint threadIndexInWarp, uint gData, uint gridBlocks)
{
    for (uint base = 0u; base < PXG_RADIX_SIZE; base += PXG_WARP_PERBLOCK_SIZE)
    {
        const uint i = base + warpIndexInBlock;
        const uint radixSumIndex = i * gridBlocks + threadIndexInWarp;
        const uint value = (i < PXG_RADIX_SIZE) ? pxgArenaU(gData + radixSumIndex * 4u) : 0u;

        const uint output = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, value, value);
        if (i < PXG_RADIX_SIZE)
        {
            pxgSortBetweenBlocks[radixSumIndex] = output;

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgSortBetweenBlocksSum[i] = output + value;
        }
    }
}
#else
void pxgScanRadixes(uint idx, uint warpIndexInBlock, uint threadIndexInWarp, uint* gData, uint gridBlocks)
{
    for (uint i = warpIndexInBlock; i < PXG_RADIX_SIZE; i += PXG_WARP_PERBLOCK_SIZE)
    {
        const uint radixSumIndex = i * gridBlocks + threadIndexInWarp;
        const uint value = gData[radixSumIndex];

        const uint output = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, value, value);
        pxgSortBetweenBlocks[radixSumIndex] = output;

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgSortBetweenBlocksSum[i] = output + value;
    }
}
#endif

#if PXG_WGSL
void pxgRadixSortSingleBlock(uint gInputKeys, uint gInputRanks, uint gNumKeys,
    uint startBit, uint gRadixCount, uint3 gid, uint3 gtid)
{
    const uint nbBlocks = PXG_RADIX_SORT_GRID;

    // The number of input keys is random. This algorithm sorts four keys per
    // uint4, so round up.
    const uint numKeys = (gNumKeys + 3u) / 4u;
    const uint totalBlockRequired = (numKeys + (PXG_RADIX_SORT_BLOCK - 1u)) / PXG_RADIX_SORT_BLOCK;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint idx = gtid.x;

    PxgRadixAccum radixAccum;
    for (uint i = 0; i < PXG_RADIX_ACCUM_SIZE; ++i)
        radixAccum.radixAccum[i] = 0u;

    const uint inputKeyIndex = min(numIterationPerBlock * gid.x * PXG_RADIX_SORT_BLOCK, numKeys);
    const uint endIndex = min(inputKeyIndex + numIterationPerBlock * PXG_RADIX_SORT_BLOCK, numKeys);
    const uint count = endIndex - inputKeyIndex;
    pxgRadixSortWarp(gInputKeys, idx, count, PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE, startBit,
        inputKeyIndex, gNumKeys, radixAccum);

    uint accumValue = 0u;
    [unroll]
    for (uint i = 0; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];
        const uint val = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, accum, accumValue);
        const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

        if (threadIndexInWarp < 2u)
        {
            pxgSortSingleBlockSum[(i + threadIndexInWarp) * PXG_WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                (val2 >> (threadIndexInWarp * 16u)) & 0xFFFFu;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    {
        const bool activeWarp = warpIndexInBlock < (PXG_WARP_PERBLOCK_SIZE / 2u);
        const uint originalValue = activeWarp ? pxgSortSingleBlockSum[idx] : 0u;
        const uint output = pxgScanRadixWarps(idx, threadIndexInWarp, originalValue, 0u);

        if (activeWarp && (idx & (PXG_WARP_PERBLOCK_SIZE - 1u)) == (PXG_WARP_PERBLOCK_SIZE - 1u))
        {
            const uint gRadixIndex = gid.x + idx / PXG_WARP_PERBLOCK_SIZE * PXG_RADIX_SORT_GRID;
            pxgArenaSetU(gRadixCount + gRadixIndex * 4u, output);
        }
    }
}
#else
void pxgRadixSortSingleBlock(uint4* gInputKeys, uint4* gInputRanks, uint gNumKeys,
    uint startBit, uint* gRadixCount, uint3 gid, uint3 gtid)
{
    const uint nbBlocks = PXG_RADIX_SORT_GRID;

    // The number of input keys is random. This algorithm sorts four keys per
    // uint4, so round up.
    const uint numKeys = (gNumKeys + 3u) / 4u;
    const uint totalBlockRequired = (numKeys + (PXG_RADIX_SORT_BLOCK - 1u)) / PXG_RADIX_SORT_BLOCK;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint idx = gtid.x;

    PxgRadixAccum radixAccum;
    for (uint i = 0; i < PXG_RADIX_ACCUM_SIZE; ++i)
        radixAccum.radixAccum[i] = 0u;

    const uint inputKeyIndex = min(numIterationPerBlock * gid.x * PXG_RADIX_SORT_BLOCK, numKeys);
    const uint endIndex = min(inputKeyIndex + numIterationPerBlock * PXG_RADIX_SORT_BLOCK, numKeys);
    const uint count = endIndex - inputKeyIndex;
    pxgRadixSortWarp(gInputKeys, idx, count, PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE, startBit,
        inputKeyIndex, gNumKeys, radixAccum);

    uint accumValue = 0u;
    [unroll]
    for (uint i = 0; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];
        const uint val = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, accum, accumValue);
        const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

        if (threadIndexInWarp < 2u)
        {
            pxgSortSingleBlockSum[(i + threadIndexInWarp) * PXG_WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                (val2 >> (threadIndexInWarp * 16u)) & 0xFFFFu;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (warpIndexInBlock < (PXG_WARP_PERBLOCK_SIZE / 2u))
    {
        const uint originalValue = pxgSortSingleBlockSum[idx];
        const uint output = pxgScanRadixWarps(idx, threadIndexInWarp, originalValue, 0u);

        if ((idx & (PXG_WARP_PERBLOCK_SIZE - 1u)) == (PXG_WARP_PERBLOCK_SIZE - 1u))
        {
            const uint gRadixIndex = gid.x + idx / PXG_WARP_PERBLOCK_SIZE * PXG_RADIX_SORT_GRID;
            gRadixCount[gRadixIndex] = output;
        }
    }
}
#endif

#if PXG_WGSL
void pxgRadixSortCalculateRanks(uint gInputKeys, uint gInputRanks, uint gNumOfKeys,
    uint startBit, uint gRadixCount, uint gOutputKeys, uint gOutputRanks, uint3 gid, uint3 gtid)
{
    const uint nbBlocks = PXG_RADIX_SORT_GRID;

    // The CPU passes an array of PxU32, so four keys per uint4.
    const uint numKeys = (gNumOfKeys + 3u) / 4u;
    const uint idx = gtid.x;
    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);

    pxgScanRadixes(idx, warpIndexInBlock, threadIndexInWarp, gRadixCount, PXG_RADIX_SORT_GRID);

    GroupMemoryBarrierWithGroupSync();

    // Accumulate each radix across the warps of this block.
    {
        const uint value = (idx < PXG_RADIX_SIZE) ? pxgSortBetweenBlocksSum[idx] : 0u;
        const uint output = pxgWarpScanAdd(PXG_RADIX_SIZE, threadIndexInWarp, value, value);
        if (idx < PXG_RADIX_SIZE)
            pxgSortBetweenBlocksSum[idx] = output + pxgSortBetweenBlocks[idx * nbBlocks + gid.x];
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numKeys + (PXG_RADIX_SORT_BLOCK - 1u)) / PXG_RADIX_SORT_BLOCK;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    for (uint it = 0; it < numIterationPerBlock; ++it)
    {
        const uint inputKeyIndex = it * PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * PXG_RADIX_SORT_BLOCK;

        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;
        uint4 radixOffset;

        radixOffset.x = radixOffset.y = radixOffset.z = radixOffset.w = 0u;

        if (inputKeyIndex < numKeys)
        {
            keyIndex = pxgReadRadixGroupWgsl(gInputRanks, inputKeyIndex, gNumOfKeys);
            keyValue = pxgReadRadixGroupWgsl(gInputKeys, inputKeyIndex, gNumOfKeys);

            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgGetRadix(keyValue, startBit);
        }
        else
        {
            // Pad with a large enough radix (eight 4-bit passes).
            radix.x = radix.y = radix.z = radix.w = 0xffu;
        }

        for (uint i = 0; i < PXG_RADIX_SIZE; i += 4u)
        {
            uint accum = (radix.x - i) < 4u ? (1u << ((radix.x - i) << 3u)) : 0u;
            accum += (radix.y - i) < 4u ? (1u << ((radix.y - i) << 3u)) : 0u;
            accum += (radix.z - i) < 4u ? (1u << ((radix.z - i) << 3u)) : 0u;
            accum += (radix.w - i) < 4u ? (1u << ((radix.w - i) << 3u)) : 0u;

            uint val = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, accum, 0u);
            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            if (threadIndexInWarp < 4u)
            {
                pxgSortRadixSum[(i + threadIndexInWarp) * PXG_WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                    (val2 >> (8u * threadIndexInWarp)) & 0xFFu;
            }

            val -= accum;

            // Radix offset inside a warp. Guard shifts >= 32 (SPIR-V/WGSL UB on shifts >= bit width).
            if ((radix.x - i) < 4u)
            {
                const uint shiftBits = (radix.x - i) << 3u;
                radixOffset.x |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.y - i) < 4u)
            {
                const uint shiftBits = (radix.y - i) << 3u;
                radixOffset.y |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.z - i) < 4u)
            {
                const uint shiftBits = (radix.z - i) << 3u;
                radixOffset.z |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.w - i) < 4u)
            {
                const uint shiftBits = (radix.w - i) << 3u;
                radixOffset.w |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint lastRadixSum = 0u;
        if (idx < PXG_RADIX_SIZE)
        {
            lastRadixSum = pxgSortRadixSum[idx * PXG_WARP_PERBLOCK_SIZE + (PXG_WARP_PERBLOCK_SIZE - 1u)];
        }
        GroupMemoryBarrierWithGroupSync();

        {
            const bool activeWarp = warpIndexInBlock < (PXG_WARP_PERBLOCK_SIZE / 2u);
            const uint tempVal = activeWarp ? pxgSortRadixSum[idx] : 0u;
            const uint scanned = pxgScanRadixWarps(idx, threadIndexInWarp, tempVal, tempVal);
            if (activeWarp)
                pxgSortRadixSum[idx] = scanned;
        }

        GroupMemoryBarrierWithGroupSync();

        {
            const uint value = (idx < PXG_RADIX_SIZE)
                ? (pxgSortRadixSum[idx * PXG_WARP_PERBLOCK_SIZE + (PXG_WARP_PERBLOCK_SIZE - 1u)] + lastRadixSum)
                : 0u;
            const uint sumSum = pxgWarpScanAdd(PXG_RADIX_SIZE, threadIndexInWarp, value, value);
            if (idx < PXG_RADIX_SIZE)
            {
                pxgSortRadixCount[idx] = value;
                pxgSortRadixSumSum[idx] = sumSum;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (idx < (PXG_WARP_PERBLOCK_SIZE * PXG_RADIX_SIZE))
        {
            pxgSortRadixSum[idx] += pxgSortRadixSumSum[idx / PXG_WARP_PERBLOCK_SIZE];
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
            pxgSortRadixSumSum[idx] = pxgSortBetweenBlocksSum[idx] - pxgSortRadixSumSum[idx];

        if (inputKeyIndex < numKeys)
        {
            // Radix offset between warps inside a block.
            radixOffset.x += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.x) + warpIndexInBlock];
            radixOffset.y += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.y) + warpIndexInBlock];
            radixOffset.z += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.z) + warpIndexInBlock];
            radixOffset.w += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.w) + warpIndexInBlock];

            pxgSortScratch[radixOffset.x] = keyValue.x;
            pxgSortScratch[radixOffset.y] = keyValue.y;
            pxgSortScratch[radixOffset.z] = keyValue.z;
            pxgSortScratch[radixOffset.w] = keyValue.w;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint baseInputKeyIndex = inputKeyIndex - idx;
        uint savedWriteIdx[4];
        savedWriteIdx[0] = 0u;
        savedWriteIdx[1] = 0u;
        savedWriteIdx[2] = 0u;
        savedWriteIdx[3] = 0u;

        if (baseInputKeyIndex < numKeys)
        {
            const uint keysToProcess = min(PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE * 4u,
                (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint k = 0u, a = idx; a < keysToProcess; ++k, a += PXG_RADIX_SORT_BLOCK)
            {
                const uint key = pxgSortScratch[a];
                const uint radixValue = pxgGetRadix(key, startBit);
                const uint writeIndex = a + pxgSortRadixSumSum[radixValue];
                savedWriteIdx[k] = writeIndex;
                pxgArenaSetU(gOutputKeys + writeIndex * 4u, key);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (inputKeyIndex < numKeys)
        {
            pxgSortScratch[radixOffset.x] = keyIndex.x;
            pxgSortScratch[radixOffset.y] = keyIndex.y;
            pxgSortScratch[radixOffset.z] = keyIndex.z;
            pxgSortScratch[radixOffset.w] = keyIndex.w;
        }

        GroupMemoryBarrierWithGroupSync();

        if (baseInputKeyIndex < numKeys)
        {
            const uint keysToProcess = min(PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE * 4u,
                (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint k = 0u, a = idx; a < keysToProcess; ++k, a += PXG_RADIX_SORT_BLOCK)
            {
                pxgArenaSetU(gOutputRanks + savedWriteIdx[k] * 4u, pxgSortScratch[a]);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
        {
            pxgSortBetweenBlocksSum[idx] += pxgSortRadixCount[idx];
        }
    }
}
#else
void pxgRadixSortCalculateRanks(uint4* gInputKeys, uint4* gInputRanks, uint gNumOfKeys,
    uint startBit, uint* gRadixCount, uint* gOutputKeys, uint* gOutputRanks, uint3 gid, uint3 gtid)
{
    const uint nbBlocks = PXG_RADIX_SORT_GRID;

    // The CPU passes an array of PxU32, so four keys per uint4.
    const uint numKeys = (gNumOfKeys + 3u) / 4u;
    const uint idx = gtid.x;
    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);

    pxgScanRadixes(idx, warpIndexInBlock, threadIndexInWarp, gRadixCount, PXG_RADIX_SORT_GRID);

    GroupMemoryBarrierWithGroupSync();

    // Accumulate each radix across the warps of this block.
    {
        const uint value = (idx < PXG_RADIX_SIZE) ? pxgSortBetweenBlocksSum[idx] : 0u;
        const uint output = pxgWarpScanAdd(PXG_RADIX_SIZE, threadIndexInWarp, value, value);
        if (idx < PXG_RADIX_SIZE)
            pxgSortBetweenBlocksSum[idx] = output + pxgSortBetweenBlocks[idx * nbBlocks + gid.x];
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numKeys + (PXG_RADIX_SORT_BLOCK - 1u)) / PXG_RADIX_SORT_BLOCK;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    for (uint it = 0; it < numIterationPerBlock; ++it)
    {
        const uint inputKeyIndex = it * PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * PXG_RADIX_SORT_BLOCK;

        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;
        uint4 radixOffset;

        radixOffset.x = radixOffset.y = radixOffset.z = radixOffset.w = 0u;

        if (inputKeyIndex < numKeys)
        {
            keyIndex = pxgReadRadixGroup(gInputRanks, inputKeyIndex, gNumOfKeys);
            keyValue = pxgReadRadixGroup(gInputKeys, inputKeyIndex, gNumOfKeys);

            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgGetRadix(keyValue, startBit);
        }
        else
        {
            // Pad with a large enough radix (eight 4-bit passes).
            radix.x = radix.y = radix.z = radix.w = 0xffu;
        }

        for (uint i = 0; i < PXG_RADIX_SIZE; i += 4u)
        {
            uint accum = (radix.x - i) < 4u ? (1u << ((radix.x - i) << 3u)) : 0u;
            accum += (radix.y - i) < 4u ? (1u << ((radix.y - i) << 3u)) : 0u;
            accum += (radix.z - i) < 4u ? (1u << ((radix.z - i) << 3u)) : 0u;
            accum += (radix.w - i) < 4u ? (1u << ((radix.w - i) << 3u)) : 0u;

            uint val = pxgWarpScanAdd(PXG_WARP_SIZE, threadIndexInWarp, accum, 0u);
            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            if (threadIndexInWarp < 4u)
            {
                pxgSortRadixSum[(i + threadIndexInWarp) * PXG_WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                    (val2 >> (8u * threadIndexInWarp)) & 0xFFu;
            }

            val -= accum;

            // Radix offset inside a warp. Guard shifts >= 32 (SPIR-V/WGSL UB on shifts >= bit width).
            if ((radix.x - i) < 4u)
            {
                const uint shiftBits = (radix.x - i) << 3u;
                radixOffset.x |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.y - i) < 4u)
            {
                const uint shiftBits = (radix.y - i) << 3u;
                radixOffset.y |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.z - i) < 4u)
            {
                const uint shiftBits = (radix.z - i) << 3u;
                radixOffset.z |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.w - i) < 4u)
            {
                const uint shiftBits = (radix.w - i) << 3u;
                radixOffset.w |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint lastRadixSum = 0u;
        if (idx < PXG_RADIX_SIZE)
        {
            lastRadixSum = pxgSortRadixSum[idx * PXG_WARP_PERBLOCK_SIZE + (PXG_WARP_PERBLOCK_SIZE - 1u)];
        }
        GroupMemoryBarrierWithGroupSync();

        {
            const bool activeWarp = warpIndexInBlock < (PXG_WARP_PERBLOCK_SIZE / 2u);
            const uint tempVal = activeWarp ? pxgSortRadixSum[idx] : 0u;
            const uint scanned = pxgScanRadixWarps(idx, threadIndexInWarp, tempVal, tempVal);
            if (activeWarp)
                pxgSortRadixSum[idx] = scanned;
        }

        GroupMemoryBarrierWithGroupSync();

        {
            const uint value = (idx < PXG_RADIX_SIZE)
                ? (pxgSortRadixSum[idx * PXG_WARP_PERBLOCK_SIZE + (PXG_WARP_PERBLOCK_SIZE - 1u)] + lastRadixSum)
                : 0u;
            const uint sumSum = pxgWarpScanAdd(PXG_RADIX_SIZE, threadIndexInWarp, value, value);
            if (idx < PXG_RADIX_SIZE)
            {
                pxgSortRadixCount[idx] = value;
                pxgSortRadixSumSum[idx] = sumSum;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        if (idx < (PXG_WARP_PERBLOCK_SIZE * PXG_RADIX_SIZE))
        {
            pxgSortRadixSum[idx] += pxgSortRadixSumSum[idx / PXG_WARP_PERBLOCK_SIZE];
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
            pxgSortRadixSumSum[idx] = pxgSortBetweenBlocksSum[idx] - pxgSortRadixSumSum[idx];

        if (inputKeyIndex < numKeys)
        {
            // Radix offset between warps inside a block.
            radixOffset.x += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.x) + warpIndexInBlock];
            radixOffset.y += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.y) + warpIndexInBlock];
            radixOffset.z += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.z) + warpIndexInBlock];
            radixOffset.w += pxgSortRadixSum[(PXG_WARP_PERBLOCK_SIZE * radix.w) + warpIndexInBlock];

            pxgSortScratch[radixOffset.x] = keyValue.x;
            pxgSortScratch[radixOffset.y] = keyValue.y;
            pxgSortScratch[radixOffset.z] = keyValue.z;
            pxgSortScratch[radixOffset.w] = keyValue.w;
        }

        GroupMemoryBarrierWithGroupSync();

        const uint baseInputKeyIndex = inputKeyIndex - idx;
        uint savedWriteIdx[4];
        savedWriteIdx[0] = 0u;
        savedWriteIdx[1] = 0u;
        savedWriteIdx[2] = 0u;
        savedWriteIdx[3] = 0u;

        if (baseInputKeyIndex < numKeys)
        {
            const uint keysToProcess = min(PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE * 4u,
                (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint k = 0u, a = idx; a < keysToProcess; ++k, a += PXG_RADIX_SORT_BLOCK)
            {
                const uint key = pxgSortScratch[a];
                const uint radixValue = pxgGetRadix(key, startBit);
                const uint writeIndex = a + pxgSortRadixSumSum[radixValue];
                savedWriteIdx[k] = writeIndex;
                gOutputKeys[writeIndex] = key;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (inputKeyIndex < numKeys)
        {
            pxgSortScratch[radixOffset.x] = keyIndex.x;
            pxgSortScratch[radixOffset.y] = keyIndex.y;
            pxgSortScratch[radixOffset.z] = keyIndex.z;
            pxgSortScratch[radixOffset.w] = keyIndex.w;
        }

        GroupMemoryBarrierWithGroupSync();

        if (baseInputKeyIndex < numKeys)
        {
            const uint keysToProcess = min(PXG_WARP_SIZE * PXG_WARP_PERBLOCK_SIZE * 4u,
                (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint k = 0u, a = idx; a < keysToProcess; ++k, a += PXG_RADIX_SORT_BLOCK)
            {
                gOutputRanks[savedWriteIdx[k]] = pxgSortScratch[a];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
        {
            pxgSortBetweenBlocksSum[idx] += pxgSortRadixCount[idx];
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Kernels

#if PXG_WGSL
// `desc` is a byte offset into the arena; every descriptor field is too.
PxgRadixSortDesc pxgArenaLdRadixSortDesc(uint w)
{
    PxgRadixSortDesc d;
    d.inputKeys = pxgArenaU(w + 0u);
    d.inputRanks = pxgArenaU(w + 8u);
    d.outputKeys = pxgArenaU(w + 16u);
    d.outputRanks = pxgArenaU(w + 24u);
    d.radixBlockCounts = pxgArenaU(w + 32u);
    d.count = pxgArenaU(w + 40u);
    return d;
}

PxgRadixSortBlockDesc pxgArenaLdRadixSortBlockDesc(uint w)
{
    PxgRadixSortBlockDesc d;
    d.inputKeys = pxgArenaU(w + 0u);
    d.inputRanks = pxgArenaU(w + 8u);
    d.outputKeys = pxgArenaU(w + 16u);
    d.outputRanks = pxgArenaU(w + 24u);
    d.radixBlockCounts = pxgArenaU(w + 32u);
    d.count = pxgArenaU(w + 40u);
    d.numKeys = pxgArenaU(w + 48u);
    return d;
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiBlockLaunch(uint desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortBlockDesc d = pxgArenaLdRadixSortBlockDesc(desc + gid.y * 56u);
    const uint numKeys = pxgWgUniform(pxgArenaU(d.numKeys));
    pxgRadixSortSingleBlock(d.inputKeys, d.inputRanks, numKeys, gStartBit, d.radixBlockCounts, gid, gtid);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiCalculateRanksLaunch(uint desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortBlockDesc d = pxgArenaLdRadixSortBlockDesc(desc + gid.y * 56u);
    const uint numKeys = pxgWgUniform(pxgArenaU(d.numKeys));
    pxgRadixSortCalculateRanks(d.inputKeys, d.inputRanks, numKeys, gStartBit, d.radixBlockCounts,
        d.outputKeys, d.outputRanks, gid, gtid);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiBlockLaunchWithoutCount(uint desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortDesc d = pxgArenaLdRadixSortDesc(desc + gid.y * 48u);
    pxgRadixSortSingleBlock(d.inputKeys, d.inputRanks, d.count, gStartBit, d.radixBlockCounts, gid, gtid);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiCalculateRanksLaunchWithoutCount(uint desc, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortDesc d = pxgArenaLdRadixSortDesc(desc + gid.y * 48u);
    const uint numKeys = pxgWgUniform(d.count);
    pxgRadixSortCalculateRanks(d.inputKeys, d.inputRanks, numKeys, gStartBit, d.radixBlockCounts,
        d.outputKeys, d.outputRanks, gid, gtid);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiBlockLaunchWithCount(uint desc, uint numKeys, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortDesc d = pxgArenaLdRadixSortDesc(desc + gid.y * 48u);
    pxgRadixSortSingleBlock(d.inputKeys, d.inputRanks, numKeys, gStartBit, d.radixBlockCounts, gid, gtid);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortMultiCalculateRanksLaunchWithCount(uint desc, uint numKeys, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgRadixSortDesc d = pxgArenaLdRadixSortDesc(desc + gid.y * 48u);
    pxgRadixSortCalculateRanks(d.inputKeys, d.inputRanks, numKeys, gStartBit, d.radixBlockCounts,
        d.outputKeys, d.outputRanks, gid, gtid);
}

#else

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiBlockLaunch(PxgRadixSortBlockDesc* desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    const uint numKeys = *desc[gid.y].numKeys;

    pxgRadixSortSingleBlock(gInputKeys, gInputRanks, numKeys, gStartBit, gRadixCount, gid, gtid);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiCalculateRanksLaunch(PxgRadixSortBlockDesc* desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gOutputKeys = desc[gid.y].outputKeys;
    uint* gOutputRanks = desc[gid.y].outputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    const uint numKeys = *desc[gid.y].numKeys;

    pxgRadixSortCalculateRanks(gInputKeys, gInputRanks, numKeys, gStartBit, gRadixCount, gOutputKeys,
        gOutputRanks, gid, gtid);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiBlockLaunchWithoutCount(PxgRadixSortDesc* desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    pxgRadixSortSingleBlock(gInputKeys, gInputRanks, desc[gid.y].count, gStartBit, gRadixCount, gid, gtid);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiCalculateRanksLaunchWithoutCount(PxgRadixSortDesc* desc, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gOutputKeys = desc[gid.y].outputKeys;
    uint* gOutputRanks = desc[gid.y].outputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    pxgRadixSortCalculateRanks(gInputKeys, gInputRanks, desc[gid.y].count, gStartBit, gRadixCount,
        gOutputKeys, gOutputRanks, gid, gtid);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiBlockLaunchWithCount(PxgRadixSortDesc* desc, uint numKeys, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    pxgRadixSortSingleBlock(gInputKeys, gInputRanks, numKeys, gStartBit, gRadixCount, gid, gtid);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(512, 1, 1)]
#else
[numthreads(1024, 1, 1)]
#endif
void radixSortMultiCalculateRanksLaunchWithCount(PxgRadixSortDesc* desc, uint numKeys, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc[gid.y].inputKeys;
    uint4* gInputRanks = (uint4*)desc[gid.y].inputRanks;
    uint* gOutputKeys = desc[gid.y].outputKeys;
    uint* gOutputRanks = desc[gid.y].outputRanks;
    uint* gRadixCount = desc[gid.y].radixBlockCounts;

    pxgRadixSortCalculateRanks(gInputKeys, gInputRanks, numKeys, gStartBit, gRadixCount, gOutputKeys,
        gOutputRanks, gid, gtid);
}

#endif // PXG_WGSL

#endif
