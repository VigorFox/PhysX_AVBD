// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Shared device math used by every PhysX GPU module.
//
// Ported from the module-local CUDA device headers so one Slang definition
// serves gpucommon / gpubroadphase / gpusolver / gpuarticulation /
// gpunarrowphase / gpusimulationcontroller:
//   gpucommon/src/CUDA/gridCal.cuh
//   gpucommon/src/CUDA/utils.cuh
//   gpucommon/src/CUDA/shuffle.cuh
//
// Everything here is a pure function of its arguments plus the warp builtins
// re-exported by pxg_runtime.slang, so it compiles unchanged for CUDA, SPIR-V
// and DXIL.

#ifndef PXG_SLANG_SHARED_MATH_H
#define PXG_SLANG_SHARED_MATH_H

#include "pxg_runtime.slang"

// PxBounds3 mirror.
struct PxgBounds3
{
    PxgVec3 minimum;
    PxgVec3 maximum;
};

#if PXG_WGSL
PxgBounds3 pxgArenaLdBounds3(uint w)
{
    PxgBounds3 b;
    b.minimum = pxgArenaLdVec3(w);
    b.maximum = pxgArenaLdVec3(w + 12u);
    return b;
}
void pxgArenaStBounds3(uint w, PxgBounds3 b)
{
    pxgArenaStVec3(w, b.minimum);
    pxgArenaStVec3(w + 12u, b.maximum);
}
#endif

// ---------------------------------------------------------------------------
// Grid helpers (gridCal.cuh)

static const float PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_PGS = 1.0f;
static const float PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_TGS = 0.5f;
static const float PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_DIFFUSE = 1.0f;

int3 pxgCalcGridPos(float4 particlePos, float cellWidth)
{
    int3 gridPos;
    const float invCellWidth = 1.0f / cellWidth;
    gridPos.x = int(floor(particlePos.x * invCellWidth));
    gridPos.y = int(floor(particlePos.y * invCellWidth));
    gridPos.z = int(floor(particlePos.z * invCellWidth));
    return gridPos;
}

uint pxgExpandBits10(uint v)
{
    v = (v | (v << 16u)) & 0x030000FFu;
    v = (v | (v <<  8u)) & 0x0300F00Fu;
    v = (v | (v <<  4u)) & 0x030C30C3u;
    v = (v | (v <<  2u)) & 0x09249249u;
    return v;
}

// Grid address from position (wrap-around).
// Uses 3D Morton (Z-order) bijection for power-of-2 cubic grids (<= 1024^3) to maximize
// L1/L2 spatial locality across 3x3x3 neighborhood lookups, falling back to linear layout otherwise.
uint pxgCalcGridHash(int3 gridPos, uint3 gridSize)
{
    const uint ux = uint(gridPos.x) & (gridSize.x - 1u);
    const uint uy = uint(gridPos.y) & (gridSize.y - 1u);
    const uint uz = uint(gridPos.z) & (gridSize.z - 1u);

    if (gridSize.x == gridSize.y && gridSize.y == gridSize.z &&
        gridSize.x <= 1024u && (gridSize.x & (gridSize.x - 1u)) == 0u)
    {
        return pxgExpandBits10(ux) | (pxgExpandBits10(uy) << 1u) | (pxgExpandBits10(uz) << 2u);
    }

    return ((uz * gridSize.y) * gridSize.x) + (uy * gridSize.x) + ux;
}

uint pxgCalcGridHashPeriodic(int3 gridPos, int3 gridSize, int3 periodGridSize)
{
    // With periodic boundaries gridPos is >= 0 for a particle; neighbouring
    // cells wrap with a simple range check, and the hash uses the original grid.
    if (gridPos.x < 0)
        gridPos.x += periodGridSize.x;
    else if (gridPos.x >= periodGridSize.x)
        gridPos.x -= periodGridSize.x;

    if (gridPos.y < 0)
        gridPos.y += periodGridSize.y;
    else if (gridPos.y >= periodGridSize.y)
        gridPos.y -= periodGridSize.y;

    if (gridPos.z < 0)
        gridPos.z += periodGridSize.z;
    else if (gridPos.z >= periodGridSize.z)
        gridPos.z -= periodGridSize.z;

    return ((uint(gridPos.z) * uint(gridSize.y)) * uint(gridSize.x)) +
        (uint(gridPos.y) * uint(gridSize.x)) + uint(gridPos.x);
}

// Clamps a global grid range to the wrapped grid size.
uint3 pxgCalcWrappedGridRangeSize(int3 gridRangeMin, int3 gridRangeMax, uint3 gridSize)
{
    const uint x = uint(clamp(gridRangeMax.x - gridRangeMin.x + 1, 0, int(gridSize.x)));
    const uint y = uint(clamp(gridRangeMax.y - gridRangeMin.y + 1, 0, int(gridSize.y)));
    const uint z = uint(clamp(gridRangeMax.z - gridRangeMin.z + 1, 0, int(gridSize.z)));
    return uint3(x, y, z);
}

// Maps a linear cell offset to a 3D offset inside a grid range.
uint3 pxgCalcGridOffsetInRange(uint3 gridRangeSize, uint offset)
{
    const uint x = offset % gridRangeSize.x;
    const uint y = (offset / gridRangeSize.x) % gridRangeSize.y;
    const uint z = offset / (gridRangeSize.x * gridRangeSize.y);
    return uint3(x, y, z);
}

void pxgCalcGridRange(out int3 gridPosMin, out int3 gridPosMax, PxgBounds3 bounds, float cellWidth)
{
    const float4 mn = float4(bounds.minimum.x, bounds.minimum.y, bounds.minimum.z, 0.0f);
    const float4 mx = float4(bounds.maximum.x, bounds.maximum.y, bounds.maximum.z, 0.0f);
    gridPosMin = pxgCalcGridPos(mn, cellWidth);
    gridPosMax = pxgCalcGridPos(mx, cellWidth);
}

// ---------------------------------------------------------------------------
// Warp index helpers (nputils.cuh / shuffle.cuh)

// Returns the lane index of the maximum value among `mask`; `v` receives it.
int pxgMaxIndex(float value, uint mask, out float v)
{
    v = (mask & (1u << pxgLaneIndex())) != 0u ? value : -3.402823466e+38f;
#if PXG_WGSL
    v = pxgWarpReductionMaxWgsl(v);
#else
    v = pxgWarpReductionMax(v);
#endif
    return int(pxgLowestSetIndex(pxgBallot(v == value) & mask));
}

int pxgMinIndex(float value, uint mask, out float v)
{
    v = (mask & (1u << pxgLaneIndex())) != 0u ? value : 3.402823466e+38f;
#if PXG_WGSL
    v = pxgWarpReductionMinWgsl(v);
#else
    v = pxgWarpReductionMin(v);
#endif
    return int(pxgLowestSetIndex(pxgBallot(v == value) & mask));
}

// ---------------------------------------------------------------------------
// Warp-vector helpers (shuffle.cuh). Every lane holds one component.

PxgVec3 pxgShuffleVec3(uint syncMask, PxgVec3 v, int i, uint width)
{
    return pxgVec3(pxgShfl(v.x, uint(i)), pxgShfl(v.y, uint(i)), pxgShfl(v.z, uint(i)));
}

float4 pxgShuffleFloat4(uint syncMask, float4 v, int lane)
{
    return float4(pxgShfl(v.x, uint(lane)), pxgShfl(v.y, uint(lane)),
        pxgShfl(v.z, uint(lane)), pxgShfl(v.w, uint(lane)));
}

PxgVec3 pxgWarpShuffleMin(PxgVec3 v)
{
    for (uint reductionRadius = 1; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
    {
        v.x = min(v.x, pxgShflXor(v.x, reductionRadius));
        v.y = min(v.y, pxgShflXor(v.y, reductionRadius));
        v.z = min(v.z, pxgShflXor(v.z, reductionRadius));
    }
    return v;
}

PxgVec3 pxgWarpShuffleMax(PxgVec3 v)
{
    for (uint reductionRadius = 1; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
    {
        v.x = max(v.x, pxgShflXor(v.x, reductionRadius));
        v.y = max(v.y, pxgShflXor(v.y, reductionRadius));
        v.z = max(v.z, pxgShflXor(v.z, reductionRadius));
    }
    return v;
}

// ---------------------------------------------------------------------------
// Warp-vector component selection (utils.cuh)

// Splats component `i` of a warp-vector held one component per lane.
float pxgSplatX(float v, uint i)
{
    return pxgShfl(v, i);
}

// Packs the sign bits of `pred` for lanes 0..n-1 into a mask.
uint pxgPackXFlags(uint pred, uint n)
{
    return pxgBallot(pred);
}

#endif
