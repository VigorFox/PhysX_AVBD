// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the radix-sort copy kernels in radixSortImpl.cu.
// Parameter lists match the native PhysX host launch sites via pxgGridDimX /
// pxgBlockDimX (zero ABI delta).

#ifndef PXG_SLANG_SORT_COPY_H
#define PXG_SLANG_SORT_COPY_H

#include "pxg_sort.slang"

static const uint PXG_RADIX_SORT_COPY_BLOCK = 1024u;

#if PXG_WGSL
// WGSL has no 64-bit integers (wgpu-native exposes no shader-int64), so a
// uint64_t in the arena is two 32-bit words, low first. Every copy below is a
// word move, so no 64-bit arithmetic is needed.

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopyHigh32Bits(uint inValue, uint outValue, uint rank, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = pxgArenaU(numKeys);
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index = pxgArenaU(rank + workIndex * 4u);
        pxgArenaSetU(outValue + workIndex * 4u, pxgArenaU(inValue + index * 8u + 4u));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortDoubleCopyHigh32Bits(uint inValue0, uint outValue0, uint rank0,
    uint inValue1, uint outValue1, uint rank1, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = pxgArenaU(numKeys);
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index0 = pxgArenaU(rank0 + workIndex * 4u);
        pxgArenaSetU(outValue0 + workIndex * 4u, pxgArenaU(inValue0 + index0 * 8u + 4u));

        const uint index1 = pxgArenaU(rank1 + workIndex * 4u);
        pxgArenaSetU(outValue1 + workIndex * 4u, pxgArenaU(inValue1 + index1 * 8u + 4u));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopy(uint inValue, uint outValue, uint rank, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = pxgArenaU(numKeys);
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index = pxgArenaU(rank + workIndex * 4u);
        pxgArenaSetU(outValue + workIndex * 8u, pxgArenaU(inValue + index * 8u));
        pxgArenaSetU(outValue + workIndex * 8u + 4u, pxgArenaU(inValue + index * 8u + 4u));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortDoubleCopy(uint inValue0, uint outValue0, uint rank0,
    uint inValue1, uint outValue1, uint rank1, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = pxgArenaU(numKeys);
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index0 = pxgArenaU(rank0 + workIndex * 4u);
        pxgArenaSetU(outValue0 + workIndex * 8u, pxgArenaU(inValue0 + index0 * 8u));
        pxgArenaSetU(outValue0 + workIndex * 8u + 4u, pxgArenaU(inValue0 + index0 * 8u + 4u));

        const uint index1 = pxgArenaU(rank1 + workIndex * 4u);
        pxgArenaSetU(outValue1 + workIndex * 8u, pxgArenaU(inValue1 + index1 * 8u));
        pxgArenaSetU(outValue1 + workIndex * 8u + 4u, pxgArenaU(inValue1 + index1 * 8u + 4u));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopyBits2(uint inValue, uint outValue, uint rank, uint numKeys, uint lowBit,
    uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIndex = tid.x;

    if (globalThreadIndex < numKeys)
    {
        const uint index = pxgArenaU(rank + globalThreadIndex * 4u);

        // This is an aggregate; the node index should be 0xffffffff.
        if (index == 0xffffffffu)
        {
            pxgArenaSetU(outValue + globalThreadIndex * 4u, 0xffffffffu);
        }
        else
        {
            // lowBit selects the low word, otherwise the high word. WGSL has no
            // bool in a uniform block, so the flag is a u32.
            const uint word = (lowBit != 0u) ? 0u : 4u;
            pxgArenaSetU(outValue + globalThreadIndex * 4u, pxgArenaU(inValue + index * 8u + word));
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopy2(uint inValue, uint outValue, uint rank, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIndex = tid.x;

    if (globalThreadIndex < numKeys)
    {
        const uint index = pxgArenaU(rank + globalThreadIndex * 4u);
        const bool aggregate = (index == 0xffffffffu);
        const uint lo = aggregate ? 0xffffffffu : pxgArenaU(inValue + index * 8u);
        const uint hi = aggregate ? 0xffffffffu : pxgArenaU(inValue + index * 8u + 4u);
        pxgArenaSetU(outValue + globalThreadIndex * 8u, lo);
        pxgArenaSetU(outValue + globalThreadIndex * 8u + 4u, hi);
    }
}

#else

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopyHigh32Bits(uint64_t* inValue, uint* outValue, uint* rank, uint* numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = *numKeys;
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index = rank[workIndex];
        outValue[workIndex] = uint(inValue[index] >> 32ull);
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortDoubleCopyHigh32Bits(uint64_t* inValue0, uint* outValue0, uint* rank0,
    uint64_t* inValue1, uint* outValue1, uint* rank1, uint* numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = *numKeys;
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index0 = rank0[workIndex];
        outValue0[workIndex] = uint(inValue0[index0] >> 32ull);

        const uint index1 = rank1[workIndex];
        outValue1[workIndex] = uint(inValue1[index1] >> 32ull);
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopy(uint64_t* inValue, uint64_t* outValue, uint* rank, uint* numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = *numKeys;
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index = rank[workIndex];
        outValue[workIndex] = inValue[index];
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortDoubleCopy(uint64_t* inValue0, uint64_t* outValue0, uint* rank0,
    uint64_t* inValue1, uint64_t* outValue1, uint* rank1, uint* numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint numElems = *numKeys;
    const uint totalThreads = pxgBlockDimX(PXG_RADIX_SORT_COPY_BLOCK) * pxgGridDimX();

    for (uint workIndex = tid.x; workIndex < numElems; workIndex += totalThreads)
    {
        const uint index0 = rank0[workIndex];
        outValue0[workIndex] = inValue0[index0];

        const uint index1 = rank1[workIndex];
        outValue1[workIndex] = inValue1[index1];
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopyBits2(uint64_t* inValue, uint* outValue, uint* rank, uint numKeys, bool lowBit,
    uint3 tid : SV_DispatchThreadID)
{
    const uint64_t lowerMask = 0x00000000ffffffffull;
    const uint globalThreadIndex = tid.x;

    if (globalThreadIndex < numKeys)
    {
        const uint index = rank[globalThreadIndex];

        // This is an aggregate; the node index should be 0xffffffff.
        if (index == 0xffffffffu)
            outValue[globalThreadIndex] = 0xffffffffu;
        else
            outValue[globalThreadIndex] = lowBit ? uint(inValue[index] & lowerMask) : uint(inValue[index] >> 32ull);
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void radixSortCopy2(uint64_t* inValue, uint64_t* outValue, uint* rank, uint numKeys,
    uint3 tid : SV_DispatchThreadID)
{
    const uint globalThreadIndex = tid.x;

    if (globalThreadIndex < numKeys)
    {
        const uint index = rank[globalThreadIndex];
        const bool aggregate = (index == 0xffffffffu);
        outValue[globalThreadIndex] = aggregate ? 0xffffffffffffffffull : inValue[index];
    }
}

#endif // PXG_WGSL

#endif
