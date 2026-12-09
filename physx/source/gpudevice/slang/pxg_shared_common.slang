// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Compile gate for the shared device foundation. Every module includes
// pxg_runtime.slang / pxg_shared_math.slang; this unit proves both targets
// accept them and that the helpers link.

#include "pxg_shared_types.slang"

[shader("compute")]
[numthreads(256, 1, 1)]
void pxgSharedMathProbe(uint* out, float4 particlePos, PxgBounds3 bounds, float cellWidth,
    uint3 gridSize, uint3 tid : SV_DispatchThreadID)
{
    const int3 pos = pxgCalcGridPos(particlePos, cellWidth);
    const uint hash = pxgCalcGridHash(pos, gridSize);
    const uint hashPeriodic = pxgCalcGridHashPeriodic(pos, int3(gridSize), int3(gridSize));

    int3 rMin;
    int3 rMax;
    pxgCalcGridRange(rMin, rMax, bounds, cellWidth);
    const uint3 rangeSize = pxgCalcWrappedGridRangeSize(rMin, rMax, gridSize);
    const uint3 offset = pxgCalcGridOffsetInRange(rangeSize, tid.x);

    float v;
    const int maxIdx = pxgMaxIndex(particlePos.x, PXG_FULL_MASK, v);
    const int minIdx = pxgMinIndex(particlePos.y, PXG_FULL_MASK, v);

    const PxgVec3 shuffled = pxgShuffleVec3(PXG_FULL_MASK, pxgVec3(1.0f, 2.0f, 3.0f), 0, PXG_WARP_SIZE);
    const float4 shuffled4 = pxgShuffleFloat4(PXG_FULL_MASK, particlePos, 0);
    const PxgVec3 wmin = pxgWarpShuffleMin(pxgVec3(1.0f, 2.0f, 3.0f));
    const PxgVec3 wmax = pxgWarpShuffleMax(pxgVec3(1.0f, 2.0f, 3.0f));

    out[tid.x] = hash + hashPeriodic + offset.x + uint(maxIdx) + uint(minIdx) +
        uint(shuffled.x) + uint(shuffled4.x) + uint(wmin.x) + uint(wmax.x) +
        uint(pxgSplatX(1.0f, 0u)) + pxgPackXFlags(true, 1u);
}
