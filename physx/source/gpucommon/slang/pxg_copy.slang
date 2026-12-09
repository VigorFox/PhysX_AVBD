// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpucommon/src/CUDA/MemCopyBalanced.cu.
// Entry names and parameter order match the reference kernels.

#ifndef PXG_SLANG_COPY_H
#define PXG_SLANG_COPY_H

#include "pxg_runtime.slang"
#include "pxg_wgsl_gpucommon_arena.slang"

static const uint PXG_COPY_KERNEL_WARPS_PER_BLOCK = 4u;

groupshared PxgCopyDesc pxgCopyDesc[PXG_COPY_KERNEL_WARPS_PER_BLOCK];

#if PXG_WGSL
// WGSL: `desc` is a byte offset into the arena, `copy.source`/`copy.dest` are
// byte offsets into the same arena, so the copy is a word loop over it.
void pxgCopyBalanced(uint desc, uint count, uint3 gid, uint3 gtid)
{
    if (gid.x < count)
    {
        const uint idxInWarp = gtid.x;
        const uint warpIdxInBlock = gtid.y;

        if (idxInWarp == 0u)
        {
            pxgCopyDesc[warpIdxInBlock] = pxgArenaLdCopyDesc(desc + gid.x * uint(sizeof(PxgCopyDesc)));
        }

        GroupMemoryBarrierWithGroupSync();

        const PxgCopyDesc copy = pxgCopyDesc[warpIdxInBlock];
        const uint srcWord = copy.source >> 2;
        const uint dstWord = copy.dest >> 2;
        const uint size = copy.bytes >> 2; // bytes -> 32-bit words

        const uint groupThreadIdx = gtid.x + gtid.y * PXG_WARP_SIZE;

        for (uint a = groupThreadIdx; a < size; a += PXG_WARP_SIZE * PXG_COPY_KERNEL_WARPS_PER_BLOCK)
        {
            const uint sourceVal = gPxgArena[srcWord + a].load();
            gPxgArena[dstWord + a].store(sourceVal);
        }
    }
}

[shader("compute")]
[numthreads(32, 4, 1)]
void MemCopyBalanced(uint desc, uint count, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgCopyBalanced(desc, count, gid, gtid);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void clampMaxValue(uint value, uint maxValue)
{
    const uint v = pxgArenaU(value);
    if (v > maxValue)
        pxgArenaSetU(value, maxValue);
}

// Temporary clamping for contact counts: will be generalized in the future.
[shader("compute")]
[numthreads(1, 1, 1)]
void clampMaxValues(uint value0, uint value1, uint value2, uint maxValue)
{
    if (pxgArenaU(value0) > maxValue) pxgArenaSetU(value0, maxValue);
    if (pxgArenaU(value1) > maxValue) pxgArenaSetU(value1, maxValue);
    if (pxgArenaU(value2) > maxValue) pxgArenaSetU(value2, maxValue);
}

#else

void pxgCopyBalanced(PxgCopyDesc* desc, uint count, uint3 gid, uint3 gtid)
{
    if (gid.x < count)
    {
        const uint idxInWarp = gtid.x;
        const uint warpIdxInBlock = gtid.y;

        if (idxInWarp == 0u)
        {
            pxgCopyDesc[warpIdxInBlock] = desc[gid.x];
        }

        GroupMemoryBarrierWithGroupSync();

        const PxgCopyDesc copy = pxgCopyDesc[warpIdxInBlock];
        uint* srcPtr = (uint*)copy.source;
        uint* dstPtr = (uint*)copy.dest;
        const uint size = uint(copy.bytes / 4ull); // bytes -> 32-bit words

        const uint groupThreadIdx = gtid.x + gtid.y * PXG_WARP_SIZE;

        for (uint a = groupThreadIdx; a < size; a += PXG_WARP_SIZE * PXG_COPY_KERNEL_WARPS_PER_BLOCK)
        {
            const uint sourceVal = srcPtr[a];
            dstPtr[a] = sourceVal;
        }
    }
}

[shader("compute")]
[numthreads(32, 4, 1)]
void MemCopyBalanced(PxgCopyDesc* desc, uint count, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgCopyBalanced(desc, count, gid, gtid);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void clampMaxValue(uint* value, uint maxValue)
{
    if (*value > maxValue)
        *value = maxValue;
}

// Temporary clamping for contact counts: will be generalized in the future.
[shader("compute")]
[numthreads(1, 1, 1)]
void clampMaxValues(uint* value0, uint* value1, uint* value2, uint maxValue)
{
    if (*value0 > maxValue)
        *value0 = maxValue;
    if (*value1 > maxValue)
        *value1 = maxValue;
    if (*value2 > maxValue)
        *value2 = maxValue;
}

#endif // PXG_WGSL

#endif
