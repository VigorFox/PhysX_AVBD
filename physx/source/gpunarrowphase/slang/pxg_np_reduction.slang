// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpucommon/src/CUDA/reduction.cuh and SparseRemove.cuh, limited
// to the primitives the narrowphase kernels use.
//
// The reference templates are instantiated at their narrowphase call sites
// (blockSize = 512, gridSize = 32), so the shared scratch is file scope.

#ifndef PXG_NP_REDUCTION_SLANG_H
#define PXG_NP_REDUCTION_SLANG_H

#include "pxg_np_runtime.slang"

// reduction.cuh: warpScanExclusive<AddOpPxU32, PxU32>.
uint pxgNpWarpScanExclusiveU32(uint input)
{
    uint output = 0u;
    const uint idxInGroup = pxgLaneIndex();

    for (uint reductionRadius = 1; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
    {
        const uint val = pxgShflUp(input, reductionRadius);

        if (idxInGroup >= reductionRadius)
        {
            input = input + val;
            output = output + val;
        }
    }

    return output;
}

// reduction.cuh: warpReduction<AddOpPxU32, PxU32>.
uint pxgNpWarpReductionU32(uint input)
{
    for (uint reductionRadius = PXG_WARP_SIZE >> 1; reductionRadius > 0; reductionRadius >>= 1)
    {
        const uint val = pxgShflXor(input, reductionRadius);
        input = input + val;
    }

    return input;
}

// reduction.cuh: binarySearch (largest index s.t. data[index] <= value).
uint pxgNpBinarySearchU32(uint* data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = data[pos];

        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }

    return left != 0u ? left - 1u : 0u;
}

#if PXG_WGSL
uint pxgNpBinarySearchU32Wgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const uint element = pxgArenaU(data + pos * 4u);

        if (element <= value)
            left = pos + 1u;
        else
            right = pos;
    }

    return left != 0u ? left - 1u : 0u;
}
#endif

// ---------------------------------------------------------------------------
// reduction.cuh: scanKernel1of2 / scanKernel2of2, instantiated for
// blockSize = 512, gridSize = 32.

static const uint PXG_NP_SCAN_BLOCK_SIZE = 512u;
static const uint PXG_NP_SCAN_GRID_SIZE = 32u;
static const uint PXG_NP_SCAN_WARPS_PER_BLOCK = PXG_NP_SCAN_BLOCK_SIZE >> PXG_LOG2_WARP_SIZE;

groupshared uint pxgNpScanCrossWarpAccumulator[PXG_NP_SCAN_WARPS_PER_BLOCK];
groupshared uint pxgNpScanAccum;
groupshared uint pxgNpScanBlockAccum[PXG_NP_SCAN_GRID_SIZE];

void pxgNpScanKernel1of2(uint* globalRunSumBuffer, uint totalCount, uint* crossBlockTotalAccumulator,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        pxgNpScanAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint nbThreads = PXG_NP_SCAN_BLOCK_SIZE;
    const uint totalCountUniform = pxgWgUniform(totalCount);

    const uint nbBlocksRequired = (totalCountUniform + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;
    const uint threadIndexInWarp = groupThreadId.x;
    const uint warpIndexInBlock = groupThreadId.y;

    for (uint i = 0; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        uint val = 0u;

        if (threadIndex < totalCount)
            val = globalRunSumBuffer[threadIndex];

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgNpScanCrossWarpAccumulator[warpIndexInBlock] = res + val;

        const uint prevAccum = pxgNpScanAccum;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndexInBlock == 0u)
        {
            uint val2 = 0u;

            if (threadIndexInWarp < PXG_NP_SCAN_WARPS_PER_BLOCK)
                val2 = pxgNpScanCrossWarpAccumulator[threadIndexInWarp];

            const uint res2 = pxgNpWarpScanExclusiveU32(val2);

            if (threadIndexInWarp < PXG_NP_SCAN_WARPS_PER_BLOCK)
                pxgNpScanCrossWarpAccumulator[threadIndexInWarp] = res2;

            if (threadIndexInWarp == (PXG_NP_SCAN_WARPS_PER_BLOCK - 1u))
                pxgNpScanAccum = pxgNpScanAccum + (res2 + val2);
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndex < totalCount)
            globalRunSumBuffer[threadIndex] = res + (pxgNpScanCrossWarpAccumulator[warpIndexInBlock] + prevAccum);
    }

    if ((groupThreadId.y * PXG_WARP_SIZE + groupThreadId.x) == (PXG_NP_SCAN_WARPS_PER_BLOCK - 1u))
        crossBlockTotalAccumulator[groupId.x] = pxgNpScanAccum;
}

void pxgNpScanKernel2of2(uint* globalRunSumBuffer, uint totalCount, uint* crossBlockTotalAccumulator,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint nbThreads = groupDim.x * groupDim.y;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;

    const uint threadIndexInWarp = groupThreadId.x;

    if (groupThreadId.y == 0u)
    {
        uint val = 0u;

        if (groupThreadId.x < PXG_NP_SCAN_GRID_SIZE)
            val = crossBlockTotalAccumulator[threadIndexInWarp];

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (groupThreadId.x < PXG_NP_SCAN_GRID_SIZE)
            pxgNpScanBlockAccum[threadIndexInWarp] = res;

        if (groupThreadId.x == PXG_NP_SCAN_GRID_SIZE - 1u && groupId.x == 0u)
        {
            // writeTotalF: the reference uses WriteValueNOPFunctor here.
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint accumulation = pxgNpScanBlockAccum[groupId.x];

    for (uint i = 0; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        if (threadIndex < totalCount)
        {
            const uint val = globalRunSumBuffer[threadIndex] + accumulation;
            globalRunSumBuffer[threadIndex] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// SparseRemove.cuh

void pxgNpInitializeKeepDropBuffer(uint* globalRunSumBuffer, uint totalCount, uint nbToRemove,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    // nbToRemove comes from the host and can exceed totalCount when the removal list still
    // references pairs that are no longer in this bucket. Clamp it so the subtraction cannot
    // wrap; an underflowed newArraySize marks every entry removable.
    const uint clampedRemove = nbToRemove < totalCount ? nbToRemove : totalCount;
    const uint newArraySize = totalCount - clampedRemove;
    const uint globalThreadIdx = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
        groupId.x * groupDim.x * groupDim.y;

    for (uint i = globalThreadIdx; i < totalCount; i += groupDim.x * groupDim.y * gridBlocks)
    {
        globalRunSumBuffer[i] = i < newArraySize ? 0u : 1u;
    }
}

void pxgNpMarkKeepDropBuff(uint* removeIndex, uint nbToRemove, uint* globalRunSumBuffer, uint totalCount,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint clampedRemove = nbToRemove < totalCount ? nbToRemove : totalCount;
    const uint newArraySize = totalCount - clampedRemove;
    const uint globalThreadIdx = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
        groupId.x * groupDim.x * groupDim.y;

    for (uint i = globalThreadIdx; i < clampedRemove; i += groupDim.x * groupDim.y * gridBlocks)
    {
        // removeIndex is host data; a stale entry can point past the bucket, so bound the write
        // rather than corrupting the accumulator (and the buffer beyond it).
        const uint index = removeIndex[i];
        if (index >= totalCount)
            continue;
        const uint mask = index < newArraySize ? 1u : 0u;
        globalRunSumBuffer[index] = mask;
    }
}

#if PXG_WGSL
void pxgNpScanKernel1of2Wgsl(uint globalRunSumBuffer, uint totalCount, uint crossBlockTotalAccumulator,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        pxgNpScanAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint nbThreads = PXG_NP_SCAN_BLOCK_SIZE;
    const uint totalCountUniform = pxgWgUniform(totalCount);

    const uint nbBlocksRequired = (totalCountUniform + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;
    const uint threadIndexInWarp = groupThreadId.x;
    const uint warpIndexInBlock = groupThreadId.y;

    for (uint i = 0; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        uint val = 0u;

        if (threadIndex < totalCount)
            val = pxgArenaU(globalRunSumBuffer + threadIndex * 4u);

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgNpScanCrossWarpAccumulator[warpIndexInBlock] = res + val;

        const uint prevAccum = pxgNpScanAccum;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < PXG_NP_SCAN_WARPS_PER_BLOCK; ++w)
            {
                const uint cur = pxgNpScanCrossWarpAccumulator[w];
                pxgNpScanCrossWarpAccumulator[w] = sum;
                sum += cur;
            }
            pxgNpScanAccum = pxgNpScanAccum + sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndex < totalCount)
            pxgArenaSetU(globalRunSumBuffer + threadIndex * 4u,
                res + (pxgNpScanCrossWarpAccumulator[warpIndexInBlock] + prevAccum));
    }

    if ((groupThreadId.y * PXG_WARP_SIZE + groupThreadId.x) == (PXG_NP_SCAN_WARPS_PER_BLOCK - 1u))
        pxgArenaSetU(crossBlockTotalAccumulator + groupId.x * 4u, pxgNpScanAccum);
}

void pxgNpScanKernel2of2Wgsl(uint globalRunSumBuffer, uint totalCount, uint crossBlockTotalAccumulator,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint nbThreads = groupDim.x * groupDim.y;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;

    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        uint sum = 0u;
        for (uint w = 0u; w < PXG_NP_SCAN_GRID_SIZE; ++w)
        {
            const uint cur = pxgArenaU(crossBlockTotalAccumulator + w * 4u);
            pxgNpScanBlockAccum[w] = sum;
            sum += cur;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const uint accumulation = pxgNpScanBlockAccum[groupId.x];

    for (uint i = 0; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        if (threadIndex < totalCount)
        {
            const uint val = pxgArenaU(globalRunSumBuffer + threadIndex * 4u) + accumulation;
            pxgArenaSetU(globalRunSumBuffer + threadIndex * 4u, val);
        }
    }
}

uint pxgNpGetNbSwapsRequiredWgsl(uint globalRunSumBuffer, uint originalCount, uint nbToRemove)
{
    if (originalCount == 0u)
        return 0u;
    const uint clampedRemove = nbToRemove < originalCount ? nbToRemove : originalCount;
    const uint newTotalSize = originalCount - clampedRemove;
    const uint nbToSwap = pxgArenaU(globalRunSumBuffer + newTotalSize * 4u);
    return nbToSwap < originalCount ? nbToSwap : originalCount;
}

void pxgNpGetSwapIndicesWgsl(uint globalRunSumBuffer, uint totalSize, uint indexToFind,
    uint totalSwapsRequired, out uint destIndex, out uint srcIndex)
{
    destIndex = pxgNpBinarySearchU32Wgsl(globalRunSumBuffer, totalSize, indexToFind);
    srcIndex = pxgNpBinarySearchU32Wgsl(globalRunSumBuffer, totalSize, indexToFind + totalSwapsRequired);
}

void pxgNpInitializeKeepDropBufferWgsl(uint globalRunSumBuffer, uint totalCount, uint nbToRemove,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    // nbToRemove comes from the host and can exceed totalCount when the removal list still
    // references pairs that are no longer in this bucket. Clamp it so the subtraction cannot
    // wrap; an underflowed newArraySize marks every entry removable.
    const uint clampedRemove = nbToRemove < totalCount ? nbToRemove : totalCount;
    const uint newArraySize = totalCount - clampedRemove;
    const uint globalThreadIdx = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
        groupId.x * groupDim.x * groupDim.y;

    for (uint i = globalThreadIdx; i < totalCount; i += groupDim.x * groupDim.y * gridBlocks)
    {
        pxgArenaSetU(globalRunSumBuffer + i * 4u, i < newArraySize ? 0u : 1u);
    }
}

void pxgNpMarkKeepDropBuffWgsl(uint removeIndex, uint nbToRemove, uint globalRunSumBuffer, uint totalCount,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint clampedRemove = nbToRemove < totalCount ? nbToRemove : totalCount;
    const uint newArraySize = totalCount - clampedRemove;
    const uint globalThreadIdx = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
        groupId.x * groupDim.x * groupDim.y;

    for (uint i = globalThreadIdx; i < clampedRemove; i += groupDim.x * groupDim.y * gridBlocks)
    {
        // removeIndex is host data; a stale entry can point past the bucket, so bound the write
        // rather than corrupting the accumulator (and the buffer beyond it).
        const uint index = pxgArenaU(removeIndex + i * 4u);
        if (index >= totalCount)
            continue;
        const uint mask = index < newArraySize ? 1u : 0u;
        pxgArenaSetU(globalRunSumBuffer + index * 4u, mask);
    }
}
#endif

uint pxgNpGetNbSwapsRequired(uint* globalRunSumBuffer, uint originalCount, uint nbToRemove)
{
    // An empty bucket has no element to read, and no swap can concern more entries than the
    // bucket holds: an over-large scan total would drive the move loop (and its writes) past
    // the end of the pair arrays, which faults on adapters that guard tightly.
    if (originalCount == 0u)
        return 0u;
    const uint clampedRemove = nbToRemove < originalCount ? nbToRemove : originalCount;
    const uint newTotalSize = originalCount - clampedRemove;
    const uint nbToSwap = globalRunSumBuffer[newTotalSize];
    return nbToSwap < originalCount ? nbToSwap : originalCount;
}

void pxgNpGetSwapIndices(uint* globalRunSumBuffer, uint totalSize, uint indexToFind,
    uint totalSwapsRequired, out uint destIndex, out uint srcIndex)
{
    destIndex = pxgNpBinarySearchU32(globalRunSumBuffer, totalSize, indexToFind);
    srcIndex = pxgNpBinarySearchU32(globalRunSumBuffer, totalSize, indexToFind + totalSwapsRequired);
}

#endif
