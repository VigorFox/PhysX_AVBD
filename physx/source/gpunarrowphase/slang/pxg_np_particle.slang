// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the particle-collision device layers and the kernels they
// unblock:
//   gpunarrowphase/src/CUDA/particleCollision.cuh
//   gpunarrowphase/src/CUDA/sdfCollision.cuh
//   geomutils/include/GuIntersectionTetrahedronTetrahedron.h
//   geomutils/include/GuDistancePointTetrahedron.h (PointOutsideOfPlane4)
//   geomutils/include/GuDistancePointTriangle.h (closestPtPointBaryTriangle)
//   gpunarrowphase/src/CUDA/cudaParticleSystem.cu             (7 kernels)
//   gpunarrowphase/src/CUDA/softbodySoftbodyMidPhase.cu       (5 kernels)
//   gpunarrowphase/src/CUDA/particleSystemMeshMidphase.cu     (2 kernels)
//   gpunarrowphase/src/CUDA/particleSystemHFMidPhaseCG.cu     (1 kernel)
//
// Kept in its own translation unit (`pxg_np_particle_common.slang`) so it can
// be developed in parallel with the convex/triangle, deformable and GJK/EPA
// layers. Everything that is also defined by `pxg_np_bv32.slang` or
// `pxg_np_deformable.slang` is re-declared here with a `pxgPart` prefix rather
// than included, so the translation units can be merged by inclusion *or*
// linked side by side without duplicate symbols.
//
// `bv32TreeTraversal` needs a per-warp `__shared__` stack separated by
// `__syncwarp()`. Slang has no warp barrier and `AllMemoryBarrierWithWaveSync()` is a
// fence, so the traversal is restructured the same way as `pxg_np_bv32.slang`:
// block-uniform loop bound plus a `WaveShuffle` pop whenever the iteration
// pushed a child.
//
// `SparseSDFTexture` samples a `cudaTextureObject_t` through `tex3D<float>`.
// Slang has no filtered 3D-texture builtin, so the sample is an
// `__extern_cpp` declaration that the CUDA translation unit binds to the CUDA
// runtime API (see tools/pxg_np_particle_slang_kernels.cu).
//
// Not ported: `particleConvexCore` / `ps_convexCollisionLaunch` /
// `ps_convexDiffuseCollisionLaunch` need `GuRefGjkEpa.h` and
// `squawk::gjk` / `squawk::epa`, which belong to the GJK/EPA layer
// (`pxg_np_gjk.slang`). `particlePrimitiveCollision` therefore has no
// `eCONVEXCORE` case, and the two convex-particle kernels are not migrated.

#ifndef PXG_NP_PARTICLE_SLANG_H
#define PXG_NP_PARTICLE_SLANG_H

#include "pxg_np_reduction.slang"
#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"
#include "pxg_np_convextri.slang"

// Upper bound on the warps per block used by the midphase / particle launches.
static const uint PXG_PART_MAX_WARPS = 2u;
// Per-warp DFS stack. The reference sizes this as 32 * tree depth.
static const uint PXG_PART_STACK_SIZE = 320u;

groupshared int pxgPartBv32NodeStack[PXG_PART_MAX_WARPS * PXG_PART_STACK_SIZE];
groupshared uint pxgPartBv32WarpActive[PXG_PART_MAX_WARPS];

// Per-warp contact staging for `ps_meshCollisonLaunch`. The reference keeps
// this in `PsMidphaseScratch`; it is lane-indexed, so it has to stay in shared
// memory.
groupshared PxgVec3 pxgPartShLocalContacts[PXG_PART_MAX_WARPS][32][6];
groupshared float pxgPartShLocalContactDepths[PXG_PART_MAX_WARPS][32][6];

// Block-wide scratch for the SDF midphase helpers (findInteresting*).
groupshared uint pxgPartSdfOffset;
groupshared uint pxgPartSdfWarpCount[32];
groupshared uint pxgPartSdfGlobalOffset;
groupshared uint pxgPartSdfCurS;
groupshared uint pxgPartSdfNbItemsS;

// Block-wide scratch for ps_primitivesBoundFirstPassLaunch.
static const uint PXG_PART_BOUNDCELL_BLOCK = 512u;
static const uint PXG_PART_BOUNDCELL_WARPS = 16u;
groupshared uint pxgPartBoundWarpAccumulator[PXG_PART_BOUNDCELL_WARPS];
groupshared uint pxgPartBoundBlockAccumulator;
static const uint PXG_PART_BOUNDCELL_GRID = 32u;
groupshared uint pxgPartBoundBlockAccum[PXG_PART_BOUNDCELL_GRID];
groupshared uint pxgPartBoundTotalPairs;

// Block-wide scratch for ps_primitivesCollisionLaunch.
static const uint PXG_PART_PS_COLLISION_BLOCK = 256u;
static const uint PXG_PART_PS_COLLISION_WARPS = PXG_PART_PS_COLLISION_BLOCK / 32u;
groupshared uint pxgPartShWorkIndices[PXG_PART_PS_COLLISION_BLOCK];
groupshared uint pxgPartShWarpSum[PXG_PART_PS_COLLISION_WARPS];
groupshared uint pxgPartShWorkCount;
groupshared uint pxgPartShRangeMax;
groupshared uint pxgPartShTotalComp;

// Block-wide scratch for ps_heightfieldCollisonLaunch.
static const uint PXG_PART_PS_HEIGHTFIELD_BLOCK = 64u;
groupshared float4 pxgPartTempContacts[PXG_PART_PS_HEIGHTFIELD_BLOCK][6];

static const uint PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD = 1u << 3;
static const uint PXG_PART_EMPTY_CELL = 0xffffffffu;

// ---------------------------------------------------------------------------
// reduction.cuh helpers that the reference instantiates at these call sites.

uint pxgPartWarpScanExclusive(uint input)
{
    uint output = 0u;
    const uint idxInGroup = pxgLaneIndex();

    for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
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

// threadBlockScanExclusive<NbWarps>(numElementsFromCallingThread, totalSum)
uint pxgPartThreadBlockScanExclusive(uint numElementsFromCallingThread, out uint totalSum,
    uint numWarps, uint groupThreadIndex)
{
    const uint threadIndexInWarp = groupThreadIndex & 31u;
    const uint warpIndex = groupThreadIndex >> 5u;

    // reduction.cuh's `warpScan` is the *inclusive* scan.
    const uint perWarpInclusiveScan = pxgPartWarpScanExclusive(numElementsFromCallingThread) +
        numElementsFromCallingThread;

    if (threadIndexInWarp == 31u)
        pxgPartSdfWarpCount[warpIndex] = perWarpInclusiveScan;

    GroupMemoryBarrierWithGroupSync();

    const uint warpCount = threadIndexInWarp < numWarps ? pxgPartSdfWarpCount[threadIndexInWarp] : 0u;

    const uint total = pxgPartWarpScanExclusive(warpCount) + warpCount;

    const uint carryExclusiveScan = pxgShfl(total, warpIndex) - pxgPartSdfWarpCount[warpIndex];

    totalSum = pxgShfl(total, 31u);

    return carryExclusiveScan + perWarpInclusiveScan - numElementsFromCallingThread;
}

// globalScanExclusive<NbWarps>(threadContributesElement, atomicCounter)
uint pxgPartGlobalScanExclusive(bool threadContributesElement, uint* atomicCounter, uint numWarps,
    uint groupThreadIndex)
{
    GroupMemoryBarrierWithGroupSync();

    uint threadBlockTotalSum;
    const uint indexInThreadBlock = pxgPartThreadBlockScanExclusive(
        threadContributesElement ? 1u : 0u, threadBlockTotalSum, numWarps,
        groupThreadIndex);

    if (groupThreadIndex == 0u)
        pxgPartSdfGlobalOffset = pxgAtomicAddU32(atomicCounter, threadBlockTotalSum);

    GroupMemoryBarrierWithGroupSync();

    return indexInThreadBlock + pxgPartSdfGlobalOffset;
}

// ---------------------------------------------------------------------------
// GuIntersectionTetrahedronTetrahedron.h

struct PxgPartPlane
{
    PxgVec3 n;
    float d;
};

struct PxgPartTetrahedron
{
    PxgVec3 verts[4];
    PxgPartPlane planes[4];
    PxgVec3 centroid;
};

// PxPlane(p0, p1, p2)
PxgPartPlane pxgPartPlaneFromPoints(PxgVec3 p0, PxgVec3 p1, PxgVec3 p2)
{
    PxgPartPlane p;
    p.n = pxgNormalized(pxgCross(p1 - p0, p2 - p0));
    p.d = -pxgDot(p0, p.n);
    return p;
}

float pxgPartPlaneDistance(PxgPartPlane p, PxgVec3 v) { return pxgDot(p.n, v) + p.d; }

PxgPartPlane pxgPartCreatePlane(PxgVec3 pa, PxgVec3 pb, PxgVec3 pc, PxgVec3 pd)
{
    PxgPartPlane plane = pxgPartPlaneFromPoints(pa, pb, pc);
    const float distance = pxgPartPlaneDistance(plane, pd);
    if (distance > 0.f)
    {
        plane.n = -plane.n;
        plane.d = -plane.d;
    }
    return plane;
}

void pxgPartConstructTetrahedron(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 d,
    inout PxgPartTetrahedron tet)
{
    tet.verts[0] = a;
    tet.verts[1] = b;
    tet.verts[2] = c;
    tet.verts[3] = d;
    tet.planes[0] = pxgPartCreatePlane(a, b, c, d);
    tet.planes[1] = pxgPartCreatePlane(a, b, d, c);
    tet.planes[2] = pxgPartCreatePlane(a, c, d, b);
    tet.planes[3] = pxgPartCreatePlane(b, c, d, a);
    tet.centroid = (a + b + c) * (1.f / 3.f);
}

float pxgPartMinProjectTet(PxgPartPlane plane, PxgPartTetrahedron tet)
{
    return min(pxgDot(plane.n, tet.verts[0]),
        min(pxgDot(plane.n, tet.verts[1]),
            min(pxgDot(plane.n, tet.verts[2]), pxgDot(plane.n, tet.verts[3])))) + plane.d;
}

float pxgPartTestSeparatingAxis(PxgVec3 axis, PxgPartTetrahedron tet0, PxgPartTetrahedron tet1)
{
    float min0 = pxgDot(tet0.verts[0], axis);
    float max0 = min0;
    float min1 = pxgDot(tet1.verts[0], axis);
    float max1 = min1;
    for (uint i = 1u; i < 4u; ++i)
    {
        const float proj0 = pxgDot(tet0.verts[i], axis);
        const float proj1 = pxgDot(tet1.verts[i], axis);

        min0 = min(proj0, min0);
        max0 = max(proj0, max0);
        min1 = min(proj1, min1);
        max1 = max(proj1, max1);
    }

    return max(min1 - max0, min0 - max1);
}

float pxgPartSatIntersect(bool TDoCross, PxgPartTetrahedron tet0, PxgPartTetrahedron tet1,
    float tolerance)
{
    float sep = pxgPartMinProjectTet(tet0.planes[0], tet1);
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet0.planes[1], tet1));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet0.planes[2], tet1));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet0.planes[3], tet1));
    if (sep > tolerance)
        return sep;

    sep = max(sep, pxgPartMinProjectTet(tet1.planes[0], tet0));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet1.planes[1], tet0));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet1.planes[2], tet0));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTet(tet1.planes[3], tet0));
    if (sep > tolerance)
        return sep;

    if (TDoCross)
    {
        PxgVec3 axes0[6];
        PxgVec3 axes1[6];

        axes0[0] = tet0.verts[1] - tet0.verts[0];
        axes0[1] = tet0.verts[2] - tet0.verts[0];
        axes0[2] = tet0.verts[3] - tet0.verts[0];
        axes0[3] = tet0.verts[2] - tet0.verts[1];
        axes0[4] = tet0.verts[3] - tet0.verts[1];
        axes0[5] = tet0.verts[3] - tet0.verts[2];

        axes1[0] = tet1.verts[1] - tet1.verts[0];
        axes1[1] = tet1.verts[2] - tet1.verts[0];
        axes1[2] = tet1.verts[3] - tet1.verts[0];
        axes1[3] = tet1.verts[2] - tet1.verts[1];
        axes1[4] = tet1.verts[3] - tet1.verts[1];
        axes1[5] = tet1.verts[3] - tet1.verts[2];

        for (uint i = 0; i < 6u; ++i)
        {
            const PxgVec3 axis0 = axes0[i];
            for (uint j = 0; j < 6u; ++j)
            {
                const PxgVec3 axis1 = axes1[j];
                PxgVec3 sepAxis = pxgCross(axis0, axis1);
                const float magSq = pxgMagnitudeSquared(sepAxis);
                if (magSq > 1e-5f)
                {
                    sepAxis = sepAxis * (1.f / sqrt(magSq));
                    const float tSep = pxgPartTestSeparatingAxis(sepAxis, tet0, tet1);
                    sep = max(sep, tSep);
                    if (sep > tolerance)
                        return sep;
                }
            }
        }
    }

    return sep;
}

// ---------------------------------------------------------------------------
// GuDistancePointTetrahedron.h / GuDistancePointTriangle.h

PxgVec4 pxgPartPointOutsideOfPlane4(PxgVec3 p, PxgVec3 _a, PxgVec3 _b, PxgVec3 _c, PxgVec3 _d)
{
    const PxgVec3 ap = p - _a;
    const PxgVec3 ab = _b - _a;
    const PxgVec3 ac = _c - _a;
    const PxgVec3 ad = _d - _a;

    const PxgVec3 v0 = pxgCross(ab, ac);
    const float signa0 = pxgDot(v0, ap);
    const float signd0 = pxgDot(v0, ad);

    const PxgVec3 v1 = pxgCross(ac, ad);
    const float signa1 = pxgDot(v1, ap);
    const float signd1 = pxgDot(v1, ab);

    const PxgVec3 v2 = pxgCross(ad, ab);
    const float signa2 = pxgDot(v2, ap);
    const float signd2 = pxgDot(v2, ac);

    const PxgVec3 bd = _d - _b;
    const PxgVec3 bc = _c - _b;

    const PxgVec3 v3 = pxgCross(bd, bc);
    const float signd3 = pxgDot(v3, p - _b);
    const float signa3 = pxgDot(v3, _a - _b);

    return pxgVec4(signa0 * signd0, signa1 * signd1, signa2 * signd2, signa3 * signd3);
}

bool pxgPartIsPointOutsideOfPlane4(PxgVec3 p, PxgVec3 _a, PxgVec3 _b, PxgVec3 _c, PxgVec3 _d)
{
    const PxgVec4 r = pxgPartPointOutsideOfPlane4(p, _a, _b, _c, _d);
    return ((r.x >= 0.f) && (r.y >= 0.f) && (r.z >= 0.f) && (r.w >= 0.f));
}

// Gu::closestPtPointTriangle2(p, a, b, c, ab, ac). Local copy: the deformable
// translation unit carries its own and must not be included twice.
PxgVec3 pxgPartClosestPtPointTriangle2(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 ab,
    PxgVec3 ac)
{
    const PxgVec3 ap = p - a;
    const float d1 = pxgDot(ab, ap);
    const float d2 = pxgDot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
        return a;

    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
        return b;

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / (d1 - d3);
        return a + ab * v;
    }

    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
        return c;

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / (d2 - d6);
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    return a + ab * v + ac * w;
}

PxgVec3 pxgPartClosestPtPointTetrahedron(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 d)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ad = d - a;
    const PxgVec3 bc = c - b;
    const PxgVec3 bd = d - b;

    PxgVec3 bestClosestPt = pxgPartClosestPtPointTriangle2(p, a, b, c, ab, ac);
    PxgVec3 diff = bestClosestPt - p;
    float bestSqDist = pxgDot(diff, diff);

    PxgVec3 closestPt = pxgPartClosestPtPointTriangle2(p, a, c, d, ac, ad);
    diff = closestPt - p;
    float sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    closestPt = pxgPartClosestPtPointTriangle2(p, a, d, b, ad, ab);
    diff = closestPt - p;
    sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    closestPt = pxgPartClosestPtPointTriangle2(p, b, d, c, bd, bc);
    diff = closestPt - p;
    sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    return bestClosestPt;
}

// Gu::closestPtPointBaryTriangle(c): closest point on the unit barycentric
// triangle (1,0,0), (0,1,0), (0,0,1).
PxgVec3 pxgPartClosestPtPointBaryTriangle(PxgVec3 c)
{
    const float third = 1.0f / 3.0f;
    const float shift = third * (c.x + c.y + c.z - 1.0f);
    c = c - pxgVec3(shift, shift, shift);

    // Two negative: return positive vertex.
    if (c.y < 0.0f && c.z < 0.0f)
        return pxgVec3(1.0f, 0.0f, 0.0f);

    if (c.x < 0.0f && c.z < 0.0f)
        return pxgVec3(0.0f, 1.0f, 0.0f);

    if (c.x < 0.0f && c.y < 0.0f)
        return pxgVec3(0.0f, 0.0f, 1.0f);

    // One negative: return projection onto line if it is on the edge, or the largest
    // vertex otherwise.
    if (c.x < 0.0f)
    {
        const float d = c.x * 0.5f;
        const float y = c.y + d;
        const float z = c.z + d;
        if (y > 1.0f)
            return pxgVec3(0.0f, 1.0f, 0.0f);
        if (z > 1.0f)
            return pxgVec3(0.0f, 0.0f, 1.0f);
        return pxgVec3(0.0f, y, z);
    }
    if (c.y < 0.0f)
    {
        const float d = c.y * 0.5f;
        const float x = c.x + d;
        const float z = c.z + d;
        if (x > 1.0f)
            return pxgVec3(1.0f, 0.0f, 0.0f);
        if (z > 1.0f)
            return pxgVec3(0.0f, 0.0f, 1.0f);
        return pxgVec3(x, 0.0f, z);
    }
    if (c.z < 0.0f)
    {
        const float d = c.z * 0.5f;
        const float x = c.x + d;
        const float y = c.y + d;
        if (x > 1.0f)
            return pxgVec3(1.0f, 0.0f, 0.0f);
        if (y > 1.0f)
            return pxgVec3(0.0f, 1.0f, 0.0f);
        return pxgVec3(x, y, 0.0f);
    }
    return c;
}

// ---------------------------------------------------------------------------
// particleCollision.cuh

bool pxgPartContactPointBox(out PxgVec3 normal, out float dist, PxgVec3 pointPos,
    PxgTransform boxToWorld, PxgVec3 halfBoxExtents, float maxDist)
{
    const PxgVec3 relPointPos = pxgQuatRotateInv(boxToWorld.q, pointPos - boxToWorld.p);

    const PxgVec3 closestPos = pxgVec3(clamp(relPointPos.x, -halfBoxExtents.x, halfBoxExtents.x),
        clamp(relPointPos.y, -halfBoxExtents.y, halfBoxExtents.y),
        clamp(relPointPos.z, -halfBoxExtents.z, halfBoxExtents.z));

    if (maxDist < PXG_MAX_REAL)
    {
        const float maxDistSq = maxDist * maxDist;
        const float distSq = pxgMagnitudeSquared(relPointPos - closestPos);
        if (distSq > maxDistSq)
            return false;
    }

    // Check whether the point is inside the aabb.
    const bool bX = halfBoxExtents.x >= abs(relPointPos.x);
    const bool bY = halfBoxExtents.y >= abs(relPointPos.y);
    const bool bZ = halfBoxExtents.z >= abs(relPointPos.z);

    const bool isInside = bX && bY && bZ;
    if (isInside)
    {
        // Dist from embedded point to box surface along 3 dimensions.
        const PxgVec3 distToSurface = halfBoxExtents - pxgVec3(abs(closestPos.x), abs(closestPos.y),
            abs(closestPos.z));

        // Assume z is the smallest element of the distToSurface.
        normal = closestPos.z >= 0.f ? pxgVec3(0.f, 0.f, 1.f) : pxgVec3(0.f, 0.f, -1.f);
        dist = -distToSurface.z;
        // Find smallest element of distToSurface.
        if (distToSurface.x <= distToSurface.y && distToSurface.x <= distToSurface.z)
        {
            normal = closestPos.x >= 0.f ? pxgVec3(1.f, 0.f, 0.f) : pxgVec3(-1.0f, 0.f, 0.f);
            dist = -distToSurface.x;
        }
        else if (distToSurface.y <= distToSurface.z)
        {
            normal = closestPos.y >= 0.f ? pxgVec3(0.f, 1.f, 0.f) : pxgVec3(0.f, -1.f, 0.f);
            dist = -distToSurface.y;
        }
    }
    else
    {
        normal = relPointPos - closestPos;
        dist = pxgNormalize(normal);
    }
    normal = pxgQuatRotate(boxToWorld.q, normal);
    return true;
}

bool pxgPartContactPointSphere(out PxgVec3 normal, out float dist, PxgVec3 pointPos,
    PxgVec3 spherePos, float sphereRadius, float maxDist)
{
    const PxgVec3 relPointPos = pointPos - spherePos;
    const float distCenterSq = pxgMagnitudeSquared(relPointPos);
    if (maxDist < PXG_MAX_REAL)
    {
        const float maxDistCenter = maxDist + sphereRadius;
        const float maxDistCenterSq = maxDistCenter * maxDistCenter;
        if (distCenterSq > maxDistCenterSq)
            return false;
    }
    const float distCenter = sqrt(distCenterSq);
    normal = (distCenter > PXG_EPS_REAL) ? relPointPos * (1.0f / distCenter)
                                         : pxgVec3(1.0f, 0.0f, 0.0f);
    dist = distCenter - sphereRadius;
    return true;
}

// sphereCollision.cuh: distancePointSegmentSquared(a, b, p, param)
float pxgPartDistancePointSegmentSquared(PxgVec3 a, PxgVec3 b, PxgVec3 p, out float param)
{
    const PxgVec3 ap = p - a;
    const PxgVec3 ab = b - a;

    const float nom = pxgDot(ap, ab);
    const float denom = pxgDot(ab, ab);
    const float tValue = clamp(nom / denom, 0.f, 1.f);
    const float t = denom > 0.f ? tValue : 0.f;
    const PxgVec3 v = ap - ab * t;
    param = t;
    return pxgDot(v, v);
}

bool pxgPartContactPointCapsule(out PxgVec3 normal, out float dist, PxgVec3 pointPos,
    PxgVec3 capsulePos, PxgVec3 capsuleDir, float capsuleRadius, float capsuleHalfHeight,
    float maxDist)
{
    const PxgVec3 capsuleAxisVec = capsuleDir * capsuleHalfHeight;
    const PxgVec3 relPointPos = pointPos - capsulePos;
    float t;
    const float distSegmentSq = pxgPartDistancePointSegmentSquared(-capsuleAxisVec, capsuleAxisVec,
        relPointPos, t);
    if (maxDist < PXG_MAX_REAL)
    {
        const float maxDistSegment = maxDist + capsuleRadius;
        const float maxDistSegmentSq = maxDistSegment * maxDistSegment;
        if (distSegmentSq > maxDistSegmentSq)
            return false;
    }
    const PxgVec3 distSegmentVec = relPointPos - capsuleAxisVec * (2.0f * t - 1.0f);
    const float distSegment = sqrt(distSegmentSq);
    normal = (distSegment > PXG_EPS_REAL) ? (distSegmentVec * (1.0f / distSegment))
                                          : pxgVec3(1.0f, 0.0f, 0.0f);
    dist = distSegment - capsuleRadius;
    return true;
}

// GuDistancePointTriangle.h: distancePointTriangleSquared
float pxgPartDistancePointTriangleSquared(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    out PxgVec3 closestP)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    closestP = pxgPartClosestPtPointTriangle2(p, a, b, c, ab, ac);
    return pxgMagnitudeSquared(p - closestP);
}

bool pxgPartParticleTriangleTest(out PxgVec3 normal, out float distance, PxgVec3 particlePos,
    PxgVec3 cVolumePos, float cVolumeRadius, PxgVec3 triV0, PxgVec3 triV1, PxgVec3 triV2,
    bool enableCCD)
{
    const PxgVec3 triNormal = pxgNormalized(pxgCross(triV1 - triV0, triV2 - triV0));
    const float cVolumeRadiusSq = cVolumeRadius * cVolumeRadius;

    // Contact volume test.
    const float cVolumePosPlaneDist = pxgDot(cVolumePos - triV0, triNormal);
    PxgVec3 closestPos;
    if (cVolumePosPlaneDist < cVolumeRadius)
    {
        float distSq = pxgPartDistancePointTriangleSquared(cVolumePos, triV0, triV1, triV2, closestPos);
        if (distSq <= cVolumeRadiusSq)
        {
            // Intersection test.
            // Back face culling with respect to current particle position.
            const float particlePosPlaneDist = pxgDot(particlePos - triV0, triNormal);
            if (particlePosPlaneDist > 0.0f)
            {
                if (enableCCD)
                {
                    // In case of CCD we replace the closest and distance from the contact
                    // volume with the corresponding from the current particle position.
                    distSq = pxgPartDistancePointTriangleSquared(particlePos, triV0, triV1, triV2,
                        closestPos);
                }
                // Assumes particlePos == cVolumePos if enableCCD == false.
                const PxgVec3 distVec = particlePos - closestPos;
                normal = (distSq > 0.0f) ? distVec * rsqrt(distSq) : triNormal;
                distance = sqrt(distSq);
                return true;
            }
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh

struct PxgPartLinearTex3DHeader
{
    uint width;
    uint height;
    uint depth;
    uint format; // 0 = float32, 1 = uint8 norm [0,1], 2 = uint16 norm [0,1]
};

float pxgPartReadLinearTexel3D(uint64_t dataAddr, uint fmt, uint idx)
{
    if (fmt == 0u)
        return ((float*)dataAddr)[idx];
    if (fmt == 1u)
        return float(((uint8_t*)dataAddr)[idx]) * (1.0f / 255.0f);
    return float(((uint16_t*)dataAddr)[idx]) * (1.0f / 65535.0f);
}

// CUDA compiles to native `tex3D<float>`; SPIR-V/WGSL execute trilinear
// clamp-to-edge sampling on the linear `PxgPartLinearTex3DHeader` buffer.
__target_intrinsic(cuda, "tex3D<float>($0, $1, $2, $3)")
float pxgPartTex3D(uint64_t texObj, float x, float y, float z)
{
    if (texObj == 0ull)
        return 0.0f;
    const PxgPartLinearTex3DHeader h = *(PxgPartLinearTex3DHeader*)texObj;
    if (h.width == 0u || h.height == 0u || h.depth == 0u)
        return 0.0f;

    const float px = clamp(x - 0.5f, 0.0f, float(h.width - 1u));
    const float py = clamp(y - 0.5f, 0.0f, float(h.height - 1u));
    const float pz = clamp(z - 0.5f, 0.0f, float(h.depth - 1u));

    const uint x0 = uint(floor(px));
    const uint y0 = uint(floor(py));
    const uint z0 = uint(floor(pz));
    const uint x1 = min(x0 + 1u, h.width - 1u);
    const uint y1 = min(y0 + 1u, h.height - 1u);
    const uint z1 = min(z0 + 1u, h.depth - 1u);

    const float tx = px - float(x0);
    const float ty = py - float(y0);
    const float tz = pz - float(z0);

    const uint64_t dataAddr = texObj + 16ull;
    const uint planeStride = h.width * h.height;
    const uint yOff0 = y0 * h.width;
    const uint yOff1 = y1 * h.width;
    const uint zOff0 = z0 * planeStride;
    const uint zOff1 = z1 * planeStride;

    const float c000 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff0 + yOff0 + x0);
    const float c100 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff0 + yOff0 + x1);
    const float c010 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff0 + yOff1 + x0);
    const float c110 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff0 + yOff1 + x1);
    const float c001 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff1 + yOff0 + x0);
    const float c101 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff1 + yOff0 + x1);
    const float c011 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff1 + yOff1 + x0);
    const float c111 = pxgPartReadLinearTexel3D(dataAddr, h.format, zOff1 + yOff1 + x1);

    const float c00 = c000 + (c100 - c000) * tx;
    const float c10 = c010 + (c110 - c010) * tx;
    const float c01 = c001 + (c101 - c001) * tx;
    const float c11 = c011 + (c111 - c011) * tx;
    const float c0 = c00 + (c10 - c00) * ty;
    const float c1 = c01 + (c11 - c01) * ty;
    return c0 + (c1 - c0) * tz;
}

struct PxgPartSdfDims
{
    uint x;
    uint y;
    uint z;
    uint w;
};

struct PxgPartSparseSDFTexture
{
    // Dense info - for coarse resolution background grid.
    PxgVec3 sdfBoxLower;
    float sdfDx;
    PxgVec3 sdfBoxHigher;
    float invSdfDx;
    uint64_t texture;

    // Sparse info - for high resolution in narrow band around isolevel 0.
    uint64_t textureSubgrids;

    uint3 coarseSize;
    uint subgridSize;

    uint* subgridStartSlots;

    float fineToCoarse; // Inverse of subgridSize

    PxgPartSdfDims sdfDims;
    float subgridsMinSdfValue;
    float subgridsSdfValueRange;
};

PxgPartSparseSDFTexture pxgPartSdfTextureInitialize(PxgTriangleMesh mesh)
{
    PxgPartSparseSDFTexture t;

    t.texture = mesh.mTexObject;

    const float margin = mesh.subgridSize == 0u ? 0.5f : 0.0f;
    t.sdfBoxLower = mesh.meshLower + pxgVec3(mesh.spacing, mesh.spacing, mesh.spacing) * margin;
    t.sdfBoxHigher = mesh.meshLower + pxgVec3((float(mesh.sdfDims.x) - margin) * mesh.spacing,
        (float(mesh.sdfDims.y) - margin) * mesh.spacing,
        (float(mesh.sdfDims.z) - margin) * mesh.spacing);
    t.invSdfDx = 1.f / mesh.spacing;
    t.sdfDx = mesh.spacing;

    t.textureSubgrids = mesh.mTexObjectSparse;
    t.subgridStartSlots = mesh.subgridStarts;
    t.sdfDims.x = mesh.sdfDims.x;
    t.sdfDims.y = mesh.sdfDims.y;
    t.sdfDims.z = mesh.sdfDims.z;
    t.sdfDims.w = mesh.sdfDims.w;
    t.coarseSize.x = mesh.sdfDims.x / max(1u, mesh.subgridSize);
    t.coarseSize.y = mesh.sdfDims.y / max(1u, mesh.subgridSize);
    t.coarseSize.z = mesh.sdfDims.z / max(1u, mesh.subgridSize);
    t.subgridSize = mesh.subgridSize;
    t.fineToCoarse = 1.0f / float(mesh.subgridSize);

    t.subgridsMinSdfValue = mesh.subgridsMinSdfValue;
    t.subgridsSdfValueRange = mesh.subgridsMaxSdfValue - mesh.subgridsMinSdfValue;

    return t;
}

float pxgPartSdfApplySubgridSdfScale(PxgPartSparseSDFTexture t, float rawSdfValue)
{
    return rawSdfValue * t.subgridsSdfValueRange + t.subgridsMinSdfValue;
}

float pxgPartSdfSample(PxgPartSparseSDFTexture t, PxgVec3 f)
{
    if (t.subgridSize == 0u)
    {
        // Dense sdf.
        return pxgPartTex3D(t.texture, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);
    }
    else
    {
        const uint xBase = clamp(uint(f.x * t.fineToCoarse), 0u, t.coarseSize.x - 1u);
        const uint yBase = clamp(uint(f.y * t.fineToCoarse), 0u, t.coarseSize.y - 1u);
        const uint zBase = clamp(uint(f.z * t.fineToCoarse), 0u, t.coarseSize.z - 1u);

        const uint i = zBase * t.coarseSize.x * t.coarseSize.y + yBase * t.coarseSize.x + xBase;
        const uint startSlot = t.subgridStartSlots[i];
        if (startSlot == 0xFFFFFFFFu)
        {
            // Evaluate coarse.
            f = f * t.fineToCoarse;
            // +0.5: Align with texel center.
            return pxgPartTex3D(t.texture, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);
        }
        else
        {
            f.x = clamp(f.x - float(xBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));
            f.y = clamp(f.y - float(yBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));
            f.z = clamp(f.z - float(zBase * t.subgridSize), 0.0f, float(t.subgridSize + 1u));

            // Transform to subgrid storage location in 3D texture.
            uint triple = startSlot;
            f.x += float(triple & 1023u) * float(t.subgridSize + 1u);
            triple = triple >> 10;
            f.y += float(triple & 1023u) * float(t.subgridSize + 1u);
            triple = triple >> 10;
            f.z += float(triple & 1023u) * float(t.subgridSize + 1u);

            // +0.5: Align with texel center.
            const float v = pxgPartTex3D(t.textureSubgrids, f.x + 0.5f, f.y + 0.5f, f.z + 0.5f);

            return pxgPartSdfApplySubgridSdfScale(t, v);
        }
    }
}

float pxgPartSdfDistance(PxgPartSparseSDFTexture t, PxgVec3 localPos)
{
    // Clamp to SDF support.
    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);

    const float diffMag = pxgMagnitude(localPos - clampedGridPt);
    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    return pxgPartSdfSample(t, f) + diffMag;
}

PxgVec3 pxgPartVolumeGrad(PxgPartSparseSDFTexture t, PxgVec3 localPos)
{
    PxgVec3 grad;

    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);

    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    if (f.x >= 1.0f && f.x <= float(t.sdfDims.x) - 2.0f &&
        f.y >= 1.0f && f.y <= float(t.sdfDims.y) - 2.0f &&
        f.z >= 1.0f && f.z <= float(t.sdfDims.z) - 2.0f)
    {
        grad.x = pxgPartSdfSample(t, pxgVec3(f.x + 1.0f, f.y, f.z)) -
            pxgPartSdfSample(t, pxgVec3(f.x - 1.0f, f.y, f.z));
        grad.y = pxgPartSdfSample(t, pxgVec3(f.x, f.y + 1.0f, f.z)) -
            pxgPartSdfSample(t, pxgVec3(f.x, f.y - 1.0f, f.z));
        grad.z = pxgPartSdfSample(t, pxgVec3(f.x, f.y, f.z + 1.0f)) -
            pxgPartSdfSample(t, pxgVec3(f.x, f.y, f.z - 1.0f));
        return grad;
    }

    grad.x = pxgPartSdfDistance(t, localPos + pxgVec3(t.sdfDx, 0.f, 0.f)) -
        pxgPartSdfDistance(t, localPos - pxgVec3(t.sdfDx, 0.f, 0.f));
    grad.y = pxgPartSdfDistance(t, localPos + pxgVec3(0.f, t.sdfDx, 0.f)) -
        pxgPartSdfDistance(t, localPos - pxgVec3(0.f, t.sdfDx, 0.f));
    grad.z = pxgPartSdfDistance(t, localPos + pxgVec3(0.f, 0.f, t.sdfDx)) -
        pxgPartSdfDistance(t, localPos - pxgVec3(0.f, 0.f, t.sdfDx));

    return grad;
}

float pxgPartSdfSampleWithGrad(PxgPartSparseSDFTexture t, PxgVec3 localPos, PxgVec3 sdfGradient,
    out PxgVec3 dir, float tolerance)
{
    const PxgVec3 clampedGridPt = pxgMinimum(pxgMaximum(localPos, t.sdfBoxLower), t.sdfBoxHigher);

    const PxgVec3 diff = localPos - clampedGridPt;

    const PxgVec3 f = pxgMul(clampedGridPt - t.sdfBoxLower,
        pxgVec3(t.invSdfDx, t.invSdfDx, t.invSdfDx));

    const float dist = pxgPartSdfSample(t, f);

    if (dist < tolerance)
    {
        // Estimate the contact direction based on the SDF; if we are outside the SDF
        // support, add in the distance to the point.
        dir = pxgNormalized(pxgNormalizedDivide(sdfGradient) * abs(dist) + diff);
        return dist + pxgDot(dir, diff);
    }

    return PXG_MAX_REAL;
}

static const float PXG_PART_INV_GR = 0.6180339887498948482045868343656381177203091798057628621354486227f;

float pxgPartDoVertexSDFCollision(PxgPartSparseSDFTexture t, PxgVec3 v, out PxgVec3 dir,
    float tolerance)
{
    PxgVec3 sdfGradient = pxgPartVolumeGrad(t, v);

    if (pxgNormalizeDivide(sdfGradient) == 0.0f)
    {
        // We ran into a discontinuity e. g. the exact center of a cube. Just pick an
        // arbitrary gradient of unit length to move out of the discontinuity.
        sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));
    }

    return pxgPartSdfSampleWithGrad(t, v, sdfGradient, dir, tolerance);
}

float pxgPartDoSegmentSDFCollision(PxgPartSparseSDFTexture t, PxgVec3 v0, PxgVec3 v1,
    out PxgVec3 point, out PxgVec3 dir, float tolerance, out float tOut)
{
    // Golden section search.
    float a = 0.0f;
    float b = 1.0f;
    float c = b - (b - a) * PXG_PART_INV_GR;
    float d = a + (b - a) * PXG_PART_INV_GR;
    for (uint iter = 0; iter < 16u; ++iter)
    {
        const PxgVec3 pC = v0 * (1.0f - c) + v1 * c;
        const float distC = pxgPartSdfDistance(t, pC);

        const PxgVec3 pD = v0 * (1.0f - d) + v1 * d;
        const float distD = pxgPartSdfDistance(t, pD);

        if (distC < distD)
            b = d;
        else
            a = c;

        c = b - (b - a) * PXG_PART_INV_GR;
        d = a + (b - a) * PXG_PART_INV_GR;
    }

    tOut = 0.5f * (a + b);
    const PxgVec3 p = v0 * (1.0f - tOut) + v1 * tOut;

    PxgVec3 sdfGradient = pxgPartVolumeGrad(t, p);
    if (pxgNormalizeDivide(sdfGradient) == 0.0f)
    {
        sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));
    }

    point = p;
    return pxgPartSdfSampleWithGrad(t, p, sdfGradient, dir, tolerance);
}

float pxgPartDoTetrahedronSDFCollision(PxgPartSparseSDFTexture t, PxgVec3 v0, PxgVec3 v1,
    PxgVec3 v2, PxgVec3 v3, out PxgVec3 point, out PxgVec3 dir, float tolerance)
{
    const PxgVec3 center = (v0 + v1 + v2 + v3) * 0.25f;
    PxgVec3 p = center;

    float dist = pxgPartSdfDistance(t, p);

    const float d0 = pxgPartSdfDistance(t, v0);
    const float d1 = pxgPartSdfDistance(t, v1);
    const float d2 = pxgPartSdfDistance(t, v2);
    const float d3 = pxgPartSdfDistance(t, v3);

    PxgVec4 uvw = pxgVec4(0.f, 0.f, 0.f, 0.f);

    if (d0 < d1 && d0 < d2 && d0 < d3 && d0 < dist)
    {
        dist = d0;
        p = v0;
        uvw.x = 1.f;
    }
    else if (d1 < d2 && d1 < d3 && d1 < dist)
    {
        dist = d1;
        p = v1;
        uvw.y = 1.f;
    }
    else if (d2 < d3 && d2 < dist)
    {
        dist = d2;
        p = v2;
        uvw.z = 1.f;
    }
    else if (d3 < dist)
    {
        dist = d3;
        p = v3;
        uvw.w = 1.f;
    }
    else
        uvw = pxgVec4(0.25f, 0.25f, 0.25f, 0.25f);

    const float difference = sqrt(max(max(pxgMagnitudeSquared(v0 - p), pxgMagnitudeSquared(v1 - p)),
        max(pxgMagnitudeSquared(v2 - p), pxgMagnitudeSquared(v3 - p))));

    const float eps = 1e-4;
    const float toleranceSq = 1e-3f * 1e-3f;

    PxgVec3 sdfGradient;
    float step = 1.f / (2.f * difference);

    for (uint iter = 0; iter < 16u; ++iter)
    {
        sdfGradient = pxgPartVolumeGrad(t, p);

        // Why do we normalize the gradient here?
        if (pxgNormalizeDivide(sdfGradient) == 0.0f)
        {
            sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));
        }

        const float dfdu = pxgDot(sdfGradient, v0 - p);
        const float dfdv = pxgDot(sdfGradient, v1 - p);
        const float dfdw = pxgDot(sdfGradient, v2 - p);
        const float dfd4 = pxgDot(sdfGradient, v3 - p);

        PxgVec4 newUVW = uvw;

        newUVW.x -= step * dfdu;
        newUVW.y -= step * dfdv;
        newUVW.z -= step * dfdw;
        newUVW.w -= step * dfd4;

        step = step * 0.8f;

        if (((newUVW.x <= -eps || newUVW.x >= 1.f + eps) || (newUVW.y <= -eps || newUVW.y >= 1.f + eps) ||
            (newUVW.z <= -eps || newUVW.z >= 1.f + eps) || (newUVW.w <= -eps || newUVW.w >= 1.f + eps)))
        {
            const PxgVec3 cp = pxgPartClosestPtPointTetrahedron(
                pxgVec3(newUVW.x, newUVW.y, newUVW.z), pxgVec3(1.0f, 0.0f, 0.0f),
                pxgVec3(0.0f, 1.0f, 0.0f), pxgVec3(0.f, 0.f, 1.f), pxgVec3(0.0f, 0.0f, 0.0f));
            newUVW.x = cp.x;
            newUVW.y = cp.y;
            newUVW.z = cp.z;
            newUVW.w = 1.0f - cp.x - cp.y - cp.z;
        }

        p = v0 * newUVW.x + v1 * newUVW.y + v2 * newUVW.z + v3 * newUVW.w;

        const PxgVec3 duvw = pxgVec3(uvw.x - newUVW.x, uvw.y - newUVW.y, uvw.z - newUVW.z);
        const float dw = uvw.w - newUVW.w;
        if (pxgMagnitudeSquared(duvw) + dw * dw < toleranceSq)
            break;

        uvw = newUVW;
    }

    sdfGradient = pxgPartVolumeGrad(t, p);

    point = p;

    dist = pxgPartSdfSampleWithGrad(t, p, sdfGradient, dir, tolerance);
    return dist;
}

float pxgPartDoTriangleSDFCollision(PxgPartSparseSDFTexture t, PxgVec3 v0, PxgVec3 v1, PxgVec3 v2,
    out PxgVec3 point, out PxgVec3 dir, float tolerance)
{
    const float third = 1.f / 3.f;
    const PxgVec3 center = (v0 + v1 + v2) * third;
    PxgVec3 p = center;

    float dist = pxgPartSdfDistance(t, p);

    const float d0 = pxgPartSdfDistance(t, v0);
    const float d1 = pxgPartSdfDistance(t, v1);
    const float d2 = pxgPartSdfDistance(t, v2);

    PxgVec3 uvw = pxgVec3(0.f, 0.f, 0.f);

    // Choose starting iterate among centroid and triangle vertices.
    if (d0 < d1 && d0 < d2 && d0 < dist)
    {
        p = v0;
        uvw.x = 1.f;
    }
    else if (d1 < d2 && d1 < dist)
    {
        p = v1;
        uvw.y = 1.f;
    }
    else if (d2 < dist)
    {
        p = v2;
        uvw.z = 1.f;
    }
    else
        uvw = pxgVec3(third, third, third);

    const float difference = sqrt(max(pxgMagnitudeSquared(v0 - p),
        max(pxgMagnitudeSquared(v1 - p), pxgMagnitudeSquared(v2 - p))));

    const float toleranceSq = 1e-3f * 1e-3f;

    PxgVec3 sdfGradient;
    float step = 1.f / (2.f * difference);

    for (uint iter = 0; iter < 16u; ++iter)
    {
        sdfGradient = pxgPartVolumeGrad(t, p);

        if (pxgNormalizeDivide(sdfGradient) == 0.0f)
        {
            sdfGradient = pxgVec3(0.571846586f, 0.705545099f, 0.418566116f);
        }

        const float dfdu = pxgDot(sdfGradient, v0 - p);
        const float dfdv = pxgDot(sdfGradient, v1 - p);
        const float dfdw = pxgDot(sdfGradient, v2 - p);

        PxgVec3 newUVW = uvw;

        newUVW.x -= step * dfdu;
        newUVW.y -= step * dfdv;
        newUVW.z -= step * dfdw;

        step = step * 0.8f;

        newUVW = pxgPartClosestPtPointBaryTriangle(newUVW);

        p = v0 * newUVW.x + v1 * newUVW.y + v2 * newUVW.z;

        if (pxgMagnitudeSquared(uvw - newUVW) < toleranceSq)
            break;

        uvw = newUVW;
    }

    sdfGradient = pxgPartVolumeGrad(t, p);

    point = p;

    dist = pxgPartSdfSampleWithGrad(t, p, sdfGradient, dir, tolerance);
    return dist;
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh: shared-index buffering.

// Returns the new number of elements in the buffer.
uint pxgPartAddIndexToBuffer(bool threadEmitsElement, uint index, uint nbElementsInBuffer,
    inout uint offset, uint targetCount, uint numWarps,
    uint groupThreadIndex)
{
    uint total;
    const uint exclusiveSum = pxgPartThreadBlockScanExclusive(threadEmitsElement ? 1u : 0u, total,
        numWarps, groupThreadIndex);

    if (threadEmitsElement)
    {
        const uint writeOffset = nbElementsInBuffer + exclusiveSum;

        if (writeOffset < targetCount)
            pxgPartTriangleIndicesS[writeOffset] = index;
        if (writeOffset == (targetCount - 1u))
        {
            // The thread that added the last element writes the new offset.
            offset = index + 1u;
        }
    }

    return min(total + nbElementsInBuffer, targetCount);
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh: findInteresting* (SDF narrow-band culling).

uint pxgPartFindInterestingTets(uint nbTets, uint4* tetIndices, float4* tetVerts,
    PxgMeshScale scale1, float tolerance, PxgPartSparseSDFTexture sdfMesh1, PxgTransform aToB,
    inout uint startIndex, uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;

    if (threadIdxX == 0u)
        pxgPartSdfOffset = startIndex;

    GroupMemoryBarrierWithGroupSync();

    uint sharedIndicesCount = 0u;
    for (uint i = startIndex; (i < nbTets);)
    {
        const uint ind = i + threadIdxX;
        i += groupDim.x;

        bool addToBuffer = false;
        if (ind < nbTets)
        {
            const uint4 tet = tetIndices[ind];
            const PxgVec3 a = pxgTransformPoint(aToB, pxgFloat4ToVec3(tetVerts[tet.x]));
            const PxgVec3 b = pxgTransformPoint(aToB, pxgFloat4ToVec3(tetVerts[tet.y]));
            const PxgVec3 c = pxgTransformPoint(aToB, pxgFloat4ToVec3(tetVerts[tet.z]));
            const PxgVec3 d = pxgTransformPoint(aToB, pxgFloat4ToVec3(tetVerts[tet.w]));

            const PxgVec3 centroid = (a + b + c + d) * 0.25f;

            const float distInSDFSpace1 = pxgPartSdfDistance(sdfMesh1,
                pxgShape2Vertex(centroid, scale1.scale, scale1.rotation));

            float boundingSphereRadius = sqrt(max(
                max(pxgMagnitudeSquared(a - centroid), pxgMagnitudeSquared(b - centroid)),
                max(pxgMagnitudeSquared(c - centroid), pxgMagnitudeSquared(d - centroid))));

            boundingSphereRadius /= min(scale1.scale.x, min(scale1.scale.y, scale1.scale.z));
            addToBuffer = distInSDFSpace1 < (boundingSphereRadius + tolerance);
        }

        GroupMemoryBarrierWithGroupSync();
        sharedIndicesCount = pxgPartAddIndexToBuffer(addToBuffer, ind, sharedIndicesCount,
            pxgPartSdfOffset, 1024u, numWarps, threadIdxX);
    }

    GroupMemoryBarrierWithGroupSync();

    if (startIndex != pxgPartSdfOffset)
        startIndex = pxgPartSdfOffset;
    else
        startIndex = nbTets;

    return sharedIndicesCount;
}

uint pxgPartFindInterestingVertices(uint nbVertices, float4* positions, PxgMeshScale scale1,
    float tolerance, PxgPartSparseSDFTexture sdfMesh1, PxgTransform aToB, inout uint startIndex,
    uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;

    if (threadIdxX == 0u)
        pxgPartSdfOffset = startIndex;

    GroupMemoryBarrierWithGroupSync();

    uint sharedIndicesCount = 0u;
    for (uint i = startIndex; (i < nbVertices);)
    {
        const uint ind = i + threadIdxX;
        i += groupDim.x;

        bool addToBuffer = false;
        if (ind < nbVertices)
        {
            const PxgVec3 v = pxgTransformPoint(aToB, pxgFloat4ToVec3(positions[ind]));
            const float distInSDFSpace1 = pxgPartSdfDistance(sdfMesh1,
                pxgShape2Vertex(v, scale1.scale, scale1.rotation));
            addToBuffer = distInSDFSpace1 < tolerance;
        }

        GroupMemoryBarrierWithGroupSync();
        sharedIndicesCount = pxgPartAddIndexToBuffer(addToBuffer, ind, sharedIndicesCount,
            pxgPartSdfOffset, 1024u, numWarps, threadIdxX);
    }

    GroupMemoryBarrierWithGroupSync();

    if (startIndex != pxgPartSdfOffset)
        startIndex = pxgPartSdfOffset;
    else
        startIndex = nbVertices;

    return sharedIndicesCount;
}

// ---------------------------------------------------------------------------
// bv32Traversal.cuh (particle-local copy; see the file header).

interface PxgPartBv32Traverser
{
    [mutating] void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp);
    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx);
};

void pxgPartBv32TreeTraversal<T : PxgPartBv32Traverser>(PxgBV32DataPacked* bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    const uint idxInWarp = WaveGetLaneIndex();

    // Publish the per-warp state so the loop bound is block-uniform.
    if (idxInWarp == 0u)
        pxgPartBv32WarpActive[warpId] = active ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = active;

    for (;;)
    {
        uint anyActive = 0u;
        for (uint w = 0u; w < numWarps; ++w)
            anyActive |= pxgPartBv32WarpActive[w];

        if (anyActive == 0u)
            break;

        if (pxgPartBv32WarpActive[warpId] != 0u)
        {
            const PxgBV32DataPacked node = bv32PackedNodes[currentNodeIndex >> 6];

            bool pushed = false;
            uint pushLane = 0u;
            uint pushedValue = 0u;

            if ((currentNodeIndex & 1u) != 0u)
            {
                // Leaf: every lane checks one primitive.
                const uint leafOffset = (currentNodeIndex >> 1) & 31u;
                const uint nbPrimitives = pxgBv32GetNbReferencedPrimitives(node, leafOffset);
                const uint primStartIndex = pxgBv32GetPrimitiveStartIndex(node, leafOffset);

                uint primitiveIdx = 0xffffffffu;
                if (idxInWarp < nbPrimitives)
                    primitiveIdx = idxInWarp + primStartIndex;

                callback.intersectPrimitiveFullWarp(primitiveIdx, idxInWarp);
            }
            else
            {
                // Branch: every lane tests one child box.
                const uint nbChildren = node.mNbNodes;

                PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
                PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
                const bool hasBox = idxInWarp < nbChildren;
                if (hasBox)
                {
                    mn = pxgVec3(node.mMin[idxInWarp].x, node.mMin[idxInWarp].y,
                        node.mMin[idxInWarp].z);
                    mx = pxgVec3(node.mMax[idxInWarp].x, node.mMax[idxInWarp].y,
                        node.mMax[idxInWarp].z);
                }

                const bool intersect = callback.intersectBoxFullWarp(hasBox, mn, mx);

                // Masking with 0xFFFFFFC0 clears the 6 lowest bits so the leaf marker
                // (idxInWarp << 1 | 1) can be masked in.
                uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1) | 1u;

                bool isValidNode = false;
                if (idxInWarp < nbChildren)
                {
                    isValidNode = intersect;

                    if (isValidNode && pxgBv32IsLeaf(node, idxInWarp) == 0u)
                        currentIndex = pxgBv32GetChildOffset(node, idxInWarp) << 6;
                }

                const uint resultWarp = pxgBallot(isValidNode);
                const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
                const uint validCount = countbits(resultWarp);

                if (isValidNode)
                    pxgPartBv32NodeStack[stackBase + nbStack + offset] = int(currentIndex);

                nbStack += validCount;

                pushed = validCount > 0u;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
            }

            // Pop. When this iteration pushed, the new top is the last value pushed, so
            // broadcast it from that lane instead of re-reading shared memory (which
            // would race with the write above).
            const uint shuffled = pxgShfl(pushedValue, pushLane);
            const uint stacked = uint(pxgPartBv32NodeStack[stackBase + (nbStack > 0u ? nbStack - 1u : 0u)]);

            if (nbStack > 0u)
            {
                currentNodeIndex = pushed ? shuffled : stacked;
                nbStack -= 1u;
            }
            else
            {
                haveNode = false;
            }

            if (!haveNode && idxInWarp == 0u)
                pxgPartBv32WarpActive[warpId] = 0u;
        }

        // Separates this iteration's stack writes from the next read and publishes
        // pxgPartBv32WarpActive. Every warp in the block reaches it.
        GroupMemoryBarrierWithGroupSync();
    }
}

// Copies `stackItemToPush` into `stackPtr` at the next warp-wide free slot.
void pxgPartPushOntoStackFullWarp(bool threadPushesElement, uint* atomicCounter, uint4* stackPtr,
    uint stackSize, uint4 stackItemToPush)
{
    const uint idxInWarp = WaveGetLaneIndex();

    const uint resultWarp = pxgBallot(threadPushesElement);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u; // -32 to prevent wrap-around
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgAtomicAddU32(atomicCounter, validCount);

    const uint stackIndex = pxgShfl(startIndex, 0u) + offset;

    if (threadPushesElement && (stackIndex < stackSize))
        stackPtr[stackIndex] = stackItemToPush;
}

// ---------------------------------------------------------------------------
// PxgParticleSystem mirror (PxgParticleSystem.h + PxParticleGpu.h).

struct PxgPartGpuParticleData
{
    float mGridCellWidth;
    uint mGridSizeX;
    uint mGridSizeY;
    uint mGridSizeZ;

    float mParticleContactDistance;
    float mParticleContactDistanceInv;
    float mParticleContactDistanceSq;

    uint mNumParticles;
    uint mMaxParticles;
    uint mMaxNeighborhood;
    uint mMaxDiffuseParticles;
    uint mNumParticleBuffers;
};

struct PxgPartParticleSystem
{
    // PxGpuParticleSystem base.
    float4* mUnsortedPositions_InvMass;
    float4* mUnsortedVelocities;
    uint* mUnsortedPhaseArray;
    float4* mSortedPositions_InvMass;
    float4* mSortedVelocities;
    uint* mSortedPhaseArray;
    uint* mUnsortedToSortedMapping;
    uint* mSortedToUnsortedMapping;
    uint* mParticleSelfCollisionCount;
    uint* mCollisionIndex;
    uint64_t mParticleMaterials;
    PxgPartGpuParticleData mCommonData;

    // PxgParticleSystem.
    float4* mOriginPos_InvMass;
    uint* mGridParticleHash;

    float4* mAccumDeltaP;
    float4* mSortedDeltaP;
    uint* mCellStart;
    uint* mCellEnd;
    PxgParticleCollisionHeader* mCollisionHeaders;

    float2* mDensityCollisionImpulses;
    PxgParticleContactInfo* mOneWayContactInfos;
    float2* mOneWayForces;
    PxgNodeIndex* mOneWayNodeIndex;
    float4* mOneWaySurfaceVelocity;
    uint* mOneWayContactCount;

    float4* mRestArray;

    PxgParticleSystemData mData;

    float* mDensity;
    float* mStaticDensity;
    float4* mSurfaceNormal;
    float4* mDelta;
    float4* mCurl;

    float4* mNormalArray;

    float4* mSortedOriginPos_InvMass;

    PxgParticleSimBuffer* mParticleSimBuffers;
    uint* mParticleBufferRunsum;
    uint* mParticleBufferSortedUniqueIds;
    uint* mParticleBufferSortedUniqueIdsOriginalIndex;

    PxgParticleDiffuseSimBuffer* mDiffuseSimBuffers;

    uint mNumDiffuseBuffers;

    int* mNumDiffuseParticles;
    float4* mDiffusePosition_LifeTime;
    float4* mDiffuseVelocity;
    float2* mDiffusePotentials;
    uint* mDiffuseCellStart;
    uint* mDiffuseCellEnd;
    uint* mDiffuseGridParticleHash;
    float4* mDiffuseOriginPos_LifeTime;
    float4* mDiffuseSortedPos_LifeTime;
    float4* mDiffuseSortedOriginPos_LifeTime;
    float4* mDiffuseSortedVel;
    uint* mDiffuseSortedToUnsortedMapping;
    uint* mDiffuseUnsortedToSortedMapping;
    PxgParticleContactInfo* mDiffuseOneWayContactInfos;
    float* mDiffuseOneWayForces;
    PxgNodeIndex* mDiffuseOneWayNodeIndex;
    uint* mDiffuseOneWayContactCount;

    PxgPBDParticleMaterialDerived* mDerivedPBDMaterialData;
    uint mParticleMaterialStride;

    uint16_t* mPhaseGroupToMaterialHandle;
};

// PxgDeformableContactInfo.h
struct PxgPartFemFemContactInfo
{
    uint64_t pairInd0;
    uint pairInd1;
    uint auxInd;
};

struct PxgPartFemOtherContactInfo
{
    uint64_t pairInd0; // Rigid/Particle
    uint pairInd1; // Fem id
    uint rigidMatInd_isInCollision;
};

struct PxgPartSoftBodyContactWriter
{
    float4* outPoint;
    float4* outNormalPen;
    float4* outBarycentric0;
    float4* outBarycentric1;
    PxgPartFemFemContactInfo* outContactInfo;
    uint* totalContactCount;
    uint maxContacts;
};

struct PxgPartFEMContactWriter
{
    float4* outPoint;
    float4* outNormalPen;
    float4* outBarycentric;
    PxgPartFemOtherContactInfo* outContactInfo;
    uint* totalContactCount;

    uint64_t* contactByX;
    uint* tempContactByX;
    uint* contactIndexSortedByX;
    uint* contactSortedByX;

    uint maxNumContacts;
};

// PxgSimulationCoreDesc.h
static const uint PXG_PART_BITSHIFT_ELEMENT_ID = 20u;
static const uint PXG_PART_BITSHIFT_TET_ID = 20u;
static const uint PXG_PART_MAX_NB_DEFORMABLE_SURFACE_TRI = 0x000fffffu;
static const uint PXG_PART_MAX_NB_DEFORMABLE_VOLUME_TET = 0x000fffffu;

uint pxgPartEncodeSoftBodyIndex(uint softBodyId, uint tetId)
{
    return (softBodyId << PXG_PART_BITSHIFT_TET_ID) | tetId;
}

uint64_t pxgPartEncodeParticleIndex(uint particleSystemId, uint particleId)
{
    return (uint64_t(particleSystemId) << 32ull) | uint64_t(particleId);
}

uint pxgPartGetParticleIndex(uint64_t compressedId) { return uint(compressedId & 0xffffffffull); }

// deformableElementFilter.cuh: binary search over the sorted non-rigid filter pairs.
bool pxgPartFindNonRigidPair(PxgNonRigidFilterPair* pairs, uint nbPairs, PxgNonRigidFilterPair pair,
    bool ignoreIndex2)
{
    uint l = 0u;
    uint r = nbPairs;

    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgNonRigidFilterPair p = pairs[mid];

        uint cmp;
        if (pair.index0 < p.index0)
            cmp = 0xffffffffu;
        else if (pair.index0 > p.index0)
            cmp = 1u;
        else if (pair.index1 < p.index1)
            cmp = 0xffffffffu;
        else if (pair.index1 > p.index1)
            cmp = 1u;
        else if (pair.index2 < p.index2)
            cmp = 0xffffffffu;
        else if (pair.index2 > p.index2)
            cmp = 1u;
        else
            cmp = 0u;

        if (cmp == 0u ||
            (ignoreIndex2 && pair.index0 == p.index0 && pair.index1 == p.index1))
            return true;
        if (int(cmp) < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

bool pxgPartFindNonRigid(PxgNonRigidFilterPair* pairs, uint nbPairs, uint compressedId0,
    uint compressedId1)
{
    PxgNonRigidFilterPair pair;
    pair.index0 = compressedId0;
    pair.index1 = compressedId1;
    pair.index2 = 0u;
    return pxgPartFindNonRigidPair(pairs, nbPairs, pair, true);
}

// deformableElementFilter.cuh: binary search over the sorted rigid filter pairs.
bool pxgPartFindRigidPair(PxgRigidFilterPair* pairs, uint nbPairs, PxgRigidFilterPair pair,
    bool ignoreIndex2)
{
    uint l = 0u;
    uint r = nbPairs;

    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgRigidFilterPair p = pairs[mid];

        uint cmp;
        if (pair.index0 < p.index0)
            cmp = 0xffffffffu;
        else if (pair.index0 > p.index0)
            cmp = 1u;
        else if (pair.index1 < p.index1)
            cmp = 0xffffffffu;
        else if (pair.index1 > p.index1)
            cmp = 1u;
        else if (pair.index2 < p.index2)
            cmp = 0xffffffffu;
        else if (pair.index2 > p.index2)
            cmp = 1u;
        else
            cmp = 0u;

        if (cmp == 0u ||
            (ignoreIndex2 && pair.index0 == p.index0 && pair.index1 == p.index1))
            return true;
        if (int(cmp) < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

bool pxgPartFindRigid(PxgRigidFilterPair* pairs, uint nbPairs, uint64_t rigidId,
    uint compressedParticleId)
{
    PxgRigidFilterPair pair;
    pair.index0 = rigidId;
    pair.index1 = uint64_t(compressedParticleId);
    pair.index2 = 0u;
    return pxgPartFindRigidPair(pairs, nbPairs, pair, true);
}

// gridCal.cuh: getParticleSpeculativeContactVolume
float pxgPartGetParticleSpeculativeContactVolume(out PxgVec3 cVolumePos, PxgVec3 currentPos,
    PxgVec3 predictedPos, float contactDist, bool isDiffuse, bool isTGS)
{
    static const float sScaleInvPGS = 1.0f / 1.0f;
    static const float sScaleInvTGS = 1.0f / 0.5f;
    static const float sScaleInvDiffuse = 1.0f / 1.0f;

    float scaleInv;
    if (isDiffuse)
        scaleInv = sScaleInvDiffuse;
    else
        scaleInv = isTGS ? sScaleInvTGS : sScaleInvPGS;

    const PxgVec3 cVolumeOffset = (predictedPos - currentPos) * scaleInv * 0.5f;
    cVolumePos = currentPos + cVolumeOffset;
    return pxgMagnitude(cVolumeOffset) + contactDist;
}

// PxBounds3 helpers.
PxgBounds3 pxgPartCombine(PxgBounds3 bound0, PxgBounds3 bound1)
{
    PxgBounds3 overlapBound;
    overlapBound.minimum = pxgMaximum(bound0.minimum, bound1.minimum);
    overlapBound.maximum = pxgMinimum(bound0.maximum, bound1.maximum);
    return overlapBound;
}

bool pxgPartBoundsIsValid(PxgBounds3 b)
{
    return (b.minimum.x <= b.maximum.x) && (b.minimum.y <= b.maximum.y) &&
        (b.minimum.z <= b.maximum.z);
}

PxgBounds3 pxgPartBoundsFattenFast(PxgBounds3 b, float distance)
{
    PxgBounds3 r;
    r.minimum = b.minimum - pxgVec3(distance, distance, distance);
    r.maximum = b.maximum + pxgVec3(distance, distance, distance);
    return r;
}

PxgBounds3 pxgPartTetBoundingBox(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 v3)
{
    PxgBounds3 r;
    r.minimum = pxgVec3(min(min(v0.x, v1.x), min(v2.x, v3.x)),
        min(min(v0.y, v1.y), min(v2.y, v3.y)),
        min(min(v0.z, v1.z), min(v2.z, v3.z)));
    r.maximum = pxgVec3(max(max(v0.x, v1.x), max(v2.x, v3.x)),
        max(max(v0.y, v1.y), max(v2.y, v3.y)),
        max(max(v0.z, v1.z), max(v2.z, v3.z)));
    return r;
}

PxgBounds3 pxgPartBoundsBasisExtent(PxgVec3 center, PxgMat33 basis, PxgVec3 extent)
{
    const PxgVec3 c0 = basis.column0 * extent.x;
    const PxgVec3 c1 = basis.column1 * extent.y;
    const PxgVec3 c2 = basis.column2 * extent.z;

    const PxgVec3 w = pxgVec3(abs(c0.x) + abs(c1.x) + abs(c2.x),
        abs(c0.y) + abs(c1.y) + abs(c2.y), abs(c0.z) + abs(c1.z) + abs(c2.z));

    PxgBounds3 b;
    b.minimum = center - w;
    b.maximum = center + w;
    return b;
}

// PxBounds3::transformFast(const PxTransform&)
PxgBounds3 pxgPartBoundsTransformFast(PxgTransform t, PxgBounds3 b)
{
    const PxgVec3 center = (b.minimum + b.maximum) * 0.5f;
    const PxgVec3 extents = (b.maximum - b.minimum) * 0.5f;
    return pxgPartBoundsBasisExtent(pxgTransformPoint(t, center), pxgMat33FromQuat(t.q), extents);
}

// PxTransform::getInverse()
PxgTransform pxgPartTransformInverse(PxgTransform t)
{
    PxgTransform r;
    r.q = pxgQuatConjugate(t.q);
    r.p = pxgQuatRotateInv(t.q, -t.p);
    return r;
}

// heightfieldUtil.cuh: getTriangle(PxVec3&, PxVec3&, PxVec3&, uint4*, ...)
#if !PXG_WGSL
void pxgPartGetTriangle(out PxgVec3 triLocV0, out PxgVec3 triLocV1, out PxgVec3 triLocV2,
    uint4* adjacencyIndices, uint triangleIndex, PxgMeshScale scale, uint rows, uint columns,
    PxHeightFieldSample* samples)
{
    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.0f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.0f)
        wrongHanded = !wrongHanded;

    uint tVert0;
    uint tVert1;
    uint tVert2;
    pxgHfGetTriangleVertexIndices(triangleIndex, tVert0, tVert1, tVert2, columns, samples);

    if (adjacencyIndices != (uint4*)0)
    {
        uint tAdjInd0;
        uint tAdjInd1;
        uint tAdjInd2;
        pxgHfGetTriangleAdjacencyIndices(triangleIndex, tAdjInd0, tAdjInd1, tAdjInd2, rows, columns,
            samples);

        adjacencyIndices->x = wrongHanded ? tAdjInd2 : tAdjInd0;
        adjacencyIndices->y = tAdjInd1;
        adjacencyIndices->z = wrongHanded ? tAdjInd0 : tAdjInd2;
    }

    const PxgVec3 vertex0 = pxgHfGetVertex(tVert0, columns, samples);
    const PxgVec3 vertex1 = pxgHfGetVertex(wrongHanded ? tVert2 : tVert1, columns, samples);
    const PxgVec3 vertex2 = pxgHfGetVertex(wrongHanded ? tVert1 : tVert2, columns, samples);

    triLocV0 = pxgHf2ShapeP(vertex0, rowScale, heightScale, columnScale);
    triLocV1 = pxgHf2ShapeP(vertex1, rowScale, heightScale, columnScale);
    triLocV2 = pxgHf2ShapeP(vertex2, rowScale, heightScale, columnScale);
}
#endif

uint pxgPartCalcGridHashInBounds(PxgBounds3 bounds, float cellWidth, uint cellOffset,
    uint3 wrappedGridSize)
{
    int3 gridPosMin;
    int3 gridPosMax;
    pxgCalcGridRange(gridPosMin, gridPosMax, bounds, cellWidth);
    const uint3 rangeSize = pxgCalcWrappedGridRangeSize(gridPosMin, gridPosMax, wrappedGridSize);
    const uint3 offset = pxgCalcGridOffsetInRange(rangeSize, cellOffset);
    const int3 gridPos = int3(gridPosMin.x + int(offset.x), gridPosMin.y + int(offset.y),
        gridPosMin.z + int(offset.z));
    return pxgCalcGridHash(gridPos, wrappedGridSize);
}

// triangleMesh.cuh: readTriangleMesh(const PxgShape&, PxgTriangleMesh&)
void pxgPartReadTriangleMesh(PxgShape trimeshShape, out PxgTriangleMesh triangleMesh)
{
    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    const uint4 nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes = *(uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    triangleMesh.numVerts = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x;
    triangleMesh.numTris = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;
    triangleMesh.numBv32TreeNodes = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.z;
    triangleMesh.nbPackedNodes = nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.w;

    triangleMesh.bv32PackedNodes = uint64_t(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 1168u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.w;

    triangleMesh.trimeshVerts = (float4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x;

    triangleMesh.indices = (uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;

    trimeshGeomPtr = trimeshGeomPtr + 16u * nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y;

    triangleMesh.trimeshFaceRemap = (uint*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y * 4u;

    trimeshGeomPtr = trimeshGeomPtr + (nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.x + 1u) * 4u;

    trimeshGeomPtr = trimeshGeomPtr + (nbVerts_nbTris_nbAdjVertsTotal_nbBv32TreeNodes.y * 3u) * 4u;

    trimeshGeomPtr = (uint8_t*)(((uint64_t)trimeshGeomPtr + 15ull) & ~15ull);

    const uint4 sdfDims = *(uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    const uint numSdfs = sdfDims.x * sdfDims.y * sdfDims.z;

    triangleMesh.sdfDims = sdfDims;

    if (numSdfs != 0u)
    {
        const float4 meshLower_spacing = *(float4*)(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 16u;
        const uint4 sizeInfo = *(uint4*)(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 16u;

        triangleMesh.meshLower = pxgVec3(meshLower_spacing.x, meshLower_spacing.y,
            meshLower_spacing.z);
        triangleMesh.spacing = meshLower_spacing.w;

        triangleMesh.subgridSize = sizeInfo.x;
        triangleMesh.subgridsMinSdfValue = asfloat(sizeInfo.y);
        triangleMesh.subgridsMaxSdfValue = asfloat(sizeInfo.z);

        triangleMesh.mTexObject = *(uint64_t*)(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 8u;
        triangleMesh.mTexObjectSparse = *(uint64_t*)(trimeshGeomPtr);
        trimeshGeomPtr = trimeshGeomPtr + 8u;

        triangleMesh.subgridStarts = (uint*)(trimeshGeomPtr);

        trimeshGeomPtr = trimeshGeomPtr + 4u * sizeInfo.w;
    }
    else
        triangleMesh.mTexObject = 0ull;
}

// PxgParticleContactWriter::writeContact
void pxgPartWriteParticleContact(PxgParticleContactWriter writer, uint index, PxgVec4 normalPen,
    uint64_t compressedParticleIndex, PxgNodeIndex rigidId)
{
    if (index < writer.maxContacts)
    {
        writer.contactByRigid[index] = rigidId.mInd;
        writer.tempContactByRigid[index] = uint(rigidId.mInd & 0xffffffffull);
        writer.contactIndexSortedByRigid[index] = index;

        writer.contactSortedByParticle[index] = compressedParticleIndex;
        writer.tempContactByParticle[index] = pxgPartGetParticleIndex(compressedParticleIndex);
        writer.contactIndexSortedByParticle[index] = index;

        PxgParticlePrimitiveContact* contact = writer.particleContacts + index;
        contact->normal_pen = normalPen;
        contact->rigidId = rigidId.mInd;
        contact->particleId = compressedParticleIndex;
    }
}

// PxgSoftBodyContactWriter::writeContact
void pxgPartWriteSoftBodyContact(PxgPartSoftBodyContactWriter writer, uint index, float4 contact,
    float4 normalPen, float4 barycentric0, float4 barycentric1, uint pairId0, uint pairId1)
{
    if (index >= writer.maxContacts)
        return;

    writer.outPoint[index] = contact;
    writer.outNormalPen[index] = normalPen;

    writer.outBarycentric0[index] = barycentric0;
    writer.outBarycentric1[index] = barycentric1;

    writer.outContactInfo[index].pairInd0 = uint64_t(pairId0);
    writer.outContactInfo[index].pairInd1 = pairId1;
}

// PxgFEMContactWriter::writeContactNoBarycentric
void pxgPartWriteFemContactNoBarycentric(PxgPartFEMContactWriter writer, uint index, float4 contact,
    float4 normalPen, uint64_t pairInd0, uint pairInd1, uint64_t rigidId)
{
    if (index >= writer.maxNumContacts)
        return;

    writer.contactByX[index] = rigidId;
    writer.tempContactByX[index] = uint(rigidId & 0xffffffffull);
    writer.contactIndexSortedByX[index] = index;

    writer.outPoint[index] = contact;
    writer.outNormalPen[index] = normalPen;
    writer.outContactInfo[index].pairInd0 = pairInd0;
    writer.outContactInfo[index].pairInd1 = pairInd1;
}

// ---------------------------------------------------------------------------
// particleCollision.cuh: particlePrimitiveCollision
//
// `eCONVEXCORE` is not ported: it needs `GuRefGjkEpa` from the GJK/EPA layer.

bool pxgPartParticlePrimitiveCollision(PxgVec3 particlePos, PxgVec3 cVolumePos, float cVolumeRadius,
    PxgTransform shapeTransform, uint shapeType, PxgVec3 shapeScale, bool enableCCD,
    out PxgVec3 normal, out float dist)
{
    bool intersect = false;
    switch (shapeType)
    {
    case PXG_GEOMETRY_PLANE:
    {
        // PxPlane(1, 0, 0, 0).transform(shapeTransform)
        PxgPartPlane plane;
        plane.n = pxgQuatRotate(shapeTransform.q, pxgVec3(1.f, 0.f, 0.f));
        plane.d = 0.f - pxgDot(shapeTransform.p, plane.n);
        dist = pxgPartPlaneDistance(plane, cVolumePos);
        if (dist <= cVolumeRadius)
        {
            // Intersection test.
            if (enableCCD)
            {
                // In case of CCD we replace the dist from the contact volume with the
                // corresponding from the current particle position.
                dist = pxgPartPlaneDistance(plane, particlePos);
            }
            normal = plane.n;
            intersect = true;
        }
        break;
    }
    case PXG_GEOMETRY_SPHERE:
    {
        const PxgVec3 spherePos = shapeTransform.p;
        const float sphereRadius = shapeScale.x;
        // Contact volume test.
        intersect = pxgPartContactPointSphere(normal, dist, cVolumePos, spherePos, sphereRadius,
            cVolumeRadius);
        if (intersect)
        {
            // Intersection test.
            if (enableCCD)
            {
                pxgPartContactPointSphere(normal, dist, particlePos, spherePos, sphereRadius,
                    PXG_MAX_REAL);
            }
        }
        break;
    }
    case PXG_GEOMETRY_CAPSULE:
    {
        const float capsuleRadius = shapeScale.y;
        const float capsuleHalfHeight = shapeScale.x;
        const PxgVec3 capsuleDir = pxgMat33FromQuat(shapeTransform.q).column0;
        const PxgVec3 capsulePos = shapeTransform.p;
        intersect = pxgPartContactPointCapsule(normal, dist, cVolumePos, capsulePos, capsuleDir,
            capsuleRadius, capsuleHalfHeight, cVolumeRadius);
        if (intersect)
        {
            if (enableCCD)
            {
                pxgPartContactPointCapsule(normal, dist, particlePos, capsulePos, capsuleDir,
                    capsuleRadius, capsuleHalfHeight, PXG_MAX_REAL);
            }
        }
        break;
    }
    case PXG_GEOMETRY_BOX:
    {
        const PxgVec3 boxHalfExtents = shapeScale;
        const PxgTransform boxToWorld = shapeTransform;

        intersect = pxgPartContactPointBox(normal, dist, cVolumePos, boxToWorld, boxHalfExtents,
            cVolumeRadius);
        if (intersect)
        {
            if (enableCCD)
                pxgPartContactPointBox(normal, dist, particlePos, boxToWorld, boxHalfExtents,
                    PXG_MAX_REAL);
        }
        break;
    }
    default:
        break;
    }

    return intersect;
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: ps_primitivesBoundFirstPassLaunch

#if PXG_WGSL
// Partial view of PxgParticleSystem: grid fields read by the bound-cell kernels
// (x64 host ABI: mCommonData @88 -> mGridCellWidth @88, mGridSizeX/Y/Z @92..100, stride 608 B).
struct PxgPartParticleSystemWgsl
{
    float mGridCellWidth;
    uint mGridSizeX;
    uint mGridSizeY;
    uint mGridSizeZ;
    uint mMaxDiffuseParticles;
    uint mNumParticles;
    uint mFlags;
    uint mSortedPositions_InvMass;
    uint mSortedOriginPos_InvMass;
    uint mNumDiffuseParticles;
    uint mDiffuseSortedPos_LifeTime;
    uint mDiffuseSortedOriginPos_LifeTime;
    uint mDiffuseOneWayContactInfos;
    uint mDiffuseOneWayForces;
    uint mDiffuseOneWayNodeIndex;
    uint mDiffuseOneWayContactCount;
    uint mOneWayContactInfos;
    uint mOneWayNodeIndex;
    uint mOneWayContactCount;
    uint mCellStart;
    uint mCellEnd;
    uint mDiffuseCellStart;
    uint mDiffuseCellEnd;
};

PxgPartParticleSystemWgsl pxgArenaLdPartParticleSystemWgsl(uint w)
{
    PxgPartParticleSystemWgsl d;
    d.mGridCellWidth = asfloat(pxgArenaU(w + 88u));
    d.mGridSizeX = pxgArenaU(w + 92u);
    d.mGridSizeY = pxgArenaU(w + 96u);
    d.mGridSizeZ = pxgArenaU(w + 100u);
    d.mMaxDiffuseParticles = pxgArenaU(w + 128u);
    d.mNumParticles = pxgArenaU(w + 116u);
    d.mFlags = pxgArenaU(w + 312u);
    d.mSortedPositions_InvMass = pxgArenaU(w + 24u);
    d.mSortedOriginPos_InvMass = pxgArenaU(w + 392u);
    d.mNumDiffuseParticles = pxgArenaU(w + 448u);
    d.mDiffuseSortedPos_LifeTime = pxgArenaU(w + 512u);
    d.mDiffuseSortedOriginPos_LifeTime = pxgArenaU(w + 520u);
    d.mDiffuseOneWayContactInfos = pxgArenaU(w + 552u);
    d.mDiffuseOneWayForces = pxgArenaU(w + 560u);
    d.mDiffuseOneWayNodeIndex = pxgArenaU(w + 568u);
    d.mDiffuseOneWayContactCount = pxgArenaU(w + 576u);
    d.mOneWayContactInfos = pxgArenaU(w + 200u);
    d.mOneWayNodeIndex = pxgArenaU(w + 216u);
    d.mOneWayContactCount = pxgArenaU(w + 232u);
    d.mCellStart = pxgArenaU(w + 168u);
    d.mCellEnd = pxgArenaU(w + 176u);
    d.mDiffuseCellStart = pxgArenaU(w + 480u);
    d.mDiffuseCellEnd = pxgArenaU(w + 488u);
    return d;
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void ps_primitivesBoundFirstPassLaunch(
    uint numTests,
    uint cmInputs,
    uint shapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint particleSystems,
    uint blockOffsets,
    uint offsets,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint groupDimX = PXG_PART_BOUNDCELL_BLOCK;
    const uint gridBlocks = pxgGridDimX();
    // numWarpsPerBlock cannot be larger than 32.
    const uint numWarpsPerBlock = groupDimX / PXG_WARP_SIZE;

    const uint nbBlocksRequired = (numTests + groupDimX - 1u) / groupDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgPartBoundBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * groupDimX + idx + nbIterationsPerBlock * groupId.x * groupDimX;

        uint cellNumCount = 0u;
        if (workIndex < numTests)
        {
            PxgShapeWgsl particleShape;
            PxgShapeWgsl rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, workIndex,
                shapes, particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleInd = particleShape.particleOrSoftbodyId;

            const PxgPartParticleSystemWgsl particleSystem =
                pxgArenaLdPartParticleSystemWgsl(particleSystems + particleInd * 608u);
            const float cellWidth = particleSystem.mGridCellWidth;
            const uint3 wrappedGridSize =
                uint3(particleSystem.mGridSizeX, particleSystem.mGridSizeY, particleSystem.mGridSizeZ);

            const float cDistance =
                pxgArenaF(contactDistance + particleCacheRef * 4u) + pxgArenaF(contactDistance + rigidCacheRef * 4u);

            const PxgBounds3 bound0 = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);
            const PxgBounds3 bound1 = pxgArenaLdBounds3(bounds + particleCacheRef * 24u);

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            if (pxgPartBoundsIsValid(overlapBound))
            {
                overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

                int3 gridPosMin;
                int3 gridPosMax;
                pxgCalcGridRange(gridPosMin, gridPosMax, overlapBound, cellWidth);

                const uint3 rangeSize = pxgCalcWrappedGridRangeSize(gridPosMin, gridPosMax,
                    wrappedGridSize);
                cellNumCount = rangeSize.x * rangeSize.y * rangeSize.z;
            }
        }

        const uint offset = pxgPartWarpScanExclusive(cellNumCount);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgPartBoundWarpAccumulator[warpIndex] = offset + cellNumCount;

        const uint prevBlockAccumulator = pxgPartBoundBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < numWarpsPerBlock; ++w)
            {
                const uint cur = pxgPartBoundWarpAccumulator[w];
                pxgPartBoundWarpAccumulator[w] = sum;
                sum += cur;
            }
            pxgPartBoundBlockAccumulator += sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < numTests)
        {
            // Now output both offsets.
            pxgArenaSetU(offsets + workIndex * 4u,
                offset + prevBlockAccumulator + pxgPartBoundWarpAccumulator[warpIndex]);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (groupThreadId.x == 0u)
        pxgArenaSetU(blockOffsets + groupId.x * 4u, pxgPartBoundBlockAccumulator);
}
#else
[shader("compute")]
[numthreads(512, 1, 1)]
void ps_primitivesBoundFirstPassLaunch(
    uint numTests,
    PxgContactManagerInput* cmInputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgPartParticleSystem* particleSystems,
    uint* blockOffsets,
    uint* offsets,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // numWarpsPerBlock cannot be larger than 32.
    const uint numWarpsPerBlock = groupDim.x / PXG_WARP_SIZE;

    const uint nbBlocksRequired = (numTests + groupDim.x - 1u) / groupDim.x;
    // gridDim should be 32.
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgPartBoundBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * groupDim.x + idx + nbIterationsPerBlock * groupId.x * groupDim.x;

        uint cellNumCount = 0u;
        if (workIndex < numTests)
        {
            PxgShape particleShape;
            PxgShape rigidShape;
            uint particleCacheRef;
            uint rigidCacheRef;
            pxgLoadShapePair(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, workIndex,
                shapes, particleShape, particleCacheRef, rigidShape, rigidCacheRef);

            const uint particleInd = particleShape.particleOrSoftbodyId;

            const PxgPartParticleSystem particleSystem = particleSystems[particleInd];
            const float cellWidth = particleSystem.mCommonData.mGridCellWidth;
            const uint3 wrappedGridSize = uint3(particleSystem.mCommonData.mGridSizeX,
                particleSystem.mCommonData.mGridSizeY, particleSystem.mCommonData.mGridSizeZ);

            const float cDistance = contactDistance[particleCacheRef] + contactDistance[rigidCacheRef];

            const PxgBounds3 bound0 = bounds[rigidCacheRef];
            const PxgBounds3 bound1 = bounds[particleCacheRef];

            PxgBounds3 overlapBound = pxgPartCombine(bound0, bound1);
            if (pxgPartBoundsIsValid(overlapBound))
            {
                overlapBound = pxgPartBoundsFattenFast(overlapBound, cDistance);

                int3 gridPosMin;
                int3 gridPosMax;
                pxgCalcGridRange(gridPosMin, gridPosMax, overlapBound, cellWidth);

                const uint3 rangeSize = pxgCalcWrappedGridRangeSize(gridPosMin, gridPosMax,
                    wrappedGridSize);
                cellNumCount = rangeSize.x * rangeSize.y * rangeSize.z;
            }
        }

        const uint offset = pxgPartWarpScanExclusive(cellNumCount);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgPartBoundWarpAccumulator[warpIndex] = offset + cellNumCount;

        const uint prevBlockAccumulator = pxgPartBoundBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex == 0u)
        {
            const uint tOffset = threadIndexInWarp < numWarpsPerBlock
                ? pxgPartBoundWarpAccumulator[threadIndexInWarp] : 0u;

            const uint output = pxgPartWarpScanExclusive(tOffset);

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgPartBoundBlockAccumulator += (output + tOffset);

            if (threadIndexInWarp < numWarpsPerBlock)
                pxgPartBoundWarpAccumulator[threadIndexInWarp] = output;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < numTests)
        {
            // Now output both offsets.
            offsets[workIndex] = offset + prevBlockAccumulator +
                pxgPartBoundWarpAccumulator[warpIndex];
        }
    }

    if (groupThreadId.x == 0u)
        blockOffsets[groupId.x] = pxgPartBoundBlockAccumulator;
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: ps_primitivesBoundSecondPassLaunch

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void ps_primitivesBoundSecondPassLaunch(
    uint numTests,
    uint blockOffsets,
    uint offsets,
    uint totalNumPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint idx = groupThreadId.x;
    const uint groupDimX = PXG_PART_BOUNDCELL_BLOCK;
    const uint gridBlocks = pxgGridDimX();

    if (idx == 0u)
    {
        uint sum = 0u;
        for (uint b = 0u; b < PXG_PART_BOUNDCELL_GRID; ++b)
        {
            const uint val = pxgArenaU(blockOffsets + b * 4u);
            pxgPartBoundBlockAccum[b] = sum;
            sum += val;
        }
        pxgPartBoundTotalPairs = sum;
    }

    const uint totalBlockRequired = (numTests + (PXG_PART_BOUNDCELL_BLOCK - 1u)) /
        PXG_PART_BOUNDCELL_BLOCK;

    const uint numIterationPerBlock = (totalBlockRequired + (gridBlocks - 1u)) / gridBlocks;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgPartBoundBlockAccum[groupId.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_PART_BOUNDCELL_BLOCK + idx +
            numIterationPerBlock * groupId.x * groupDimX;

        if (workIndex < numTests)
            pxgArenaSetU(offsets + workIndex * 4u, pxgArenaU(offsets + workIndex * 4u) + blockAccum);
    }

    if (groupId.x == 0u && idx == 0u)
        pxgArenaSetU(totalNumPairs, pxgPartBoundTotalPairs);
}
#else
[shader("compute")]
[numthreads(512, 1, 1)]
void ps_primitivesBoundSecondPassLaunch(
    uint numTests,
    uint* blockOffsets,
    uint* offsets,
    uint* totalNumPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint idx = groupThreadId.x;

    uint val = 0u;
    if (idx < PXG_PART_BOUNDCELL_GRID)
        val = blockOffsets[idx];

    const uint res = pxgPartWarpScanExclusive(val);

    if (idx < PXG_PART_BOUNDCELL_GRID)
        pxgPartBoundBlockAccum[idx] = res;

    if (idx == (PXG_PART_BOUNDCELL_GRID - 1u))
        pxgPartBoundTotalPairs = res + val;

    const uint totalBlockRequired = (numTests + (PXG_PART_BOUNDCELL_BLOCK - 1u)) /
        PXG_PART_BOUNDCELL_BLOCK;

    const uint numIterationPerBlock = (totalBlockRequired + (gridBlocks - 1u)) / gridBlocks;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgPartBoundBlockAccum[groupId.x];

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_PART_BOUNDCELL_BLOCK + idx +
            numIterationPerBlock * groupId.x * groupDim.x;

        if (workIndex < numTests)
            offsets[workIndex] = offsets[workIndex] + blockAccum;
    }

    if (groupId.x == 0u && idx == 0u)
        *totalNumPairs = pxgPartBoundTotalPairs;
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psPrimitivesCollision / psDiffusePrimitivesCollision

struct PxgPartCellData
{
    uint gridHash;
    PxgPartParticleSystem* particleSystem;
    float cDistance;
    float restDistance;
    PxgShape particleShape;
    PxgShape rigidShape;
    uint particleCacheRef;
    uint rigidCacheRef;
    uint particleSystemId;
};

#if !PXG_WGSL
void pxgPartCellDataUpdate(inout PxgPartCellData d, uint workIndex, uint numTests,
    PxgContactManagerInput* cmInputs, PxgShape* shapes, PxgBounds3* bounds, float* contactDistance,
    float* restDistances, uint* startIndices, PxgPartParticleSystem* particleSystems)
{
    const uint pos = pxgNpBinarySearchU32(startIndices, numTests, workIndex);

    // Start index for the thread groups.
    const uint startIndex = startIndices[pos];

    PxgShape particleShape;
    PxgShape rigidShape;
    uint particleCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePair(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos, shapes,
        particleShape, particleCacheRef, rigidShape, rigidCacheRef);

    d.particleShape = particleShape;
    d.rigidShape = rigidShape;
    d.particleCacheRef = particleCacheRef;
    d.rigidCacheRef = rigidCacheRef;
    d.particleSystemId = particleShape.particleOrSoftbodyId;
    d.particleSystem = particleSystems + d.particleSystemId;

    d.cDistance = contactDistance[particleCacheRef] + contactDistance[rigidCacheRef];
    d.restDistance = restDistances[pos];

    PxgBounds3 overlapBound = pxgPartCombine(bounds[particleCacheRef], bounds[rigidCacheRef]);
    overlapBound = pxgPartBoundsFattenFast(overlapBound, d.cDistance);

    const PxgPartParticleSystem ps = *d.particleSystem;
    const float cellWidth = ps.mCommonData.mGridCellWidth;
    const uint offset = workIndex - startIndex;
    const uint3 wrappedGridSize = uint3(ps.mCommonData.mGridSizeX, ps.mCommonData.mGridSizeY,
        ps.mCommonData.mGridSizeZ);

    d.gridHash = pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);
}
#endif

#if !PXG_WGSL
void pxgPartPrimitivesCollision(bool isTGS, uint gridHash, PxgShape shape0, PxgShape shape1,
    uint transformCacheRef0, uint transformCacheRef1, PxsCachedTransform* transformCache,
    PxgPartParticleSystem* psPtr, uint particleSystemId, float cDistance, float restDistance,
    PxsMaterialData* materials, uint workIndex, uint totalComparision,
    PxgNodeIndex* shapeToRigidRemapTable, PxgParticleContactWriter writer)
{
    uint startIndex = 0xFFFFFFFFu;
    uint endIndex = 0u;

    float4* currentPositions = (float4*)0;
    float4* predictedPositions = (float4*)0;
    bool enableCCD = false;
    uint type0 = 0u;
    PxgVec3 scale0 = pxgVec3(0.f, 0.f, 0.f);
    uint range = 0u;
    PxgTransform transform0;
    transform0.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    transform0.p = pxgVec3(0.f, 0.f, 0.f);
    PxgNodeIndex rigidId;
    rigidId.mInd = 0ull;

    if (workIndex < totalComparision)
    {
        transform0 = transformCache[transformCacheRef0].transform;
        type0 = shape0.type;
        scale0 = shape0.scale.scale;

        uint* cellStart = psPtr->mCellStart;
        uint* cellEnd = psPtr->mCellEnd;
        currentPositions = psPtr->mSortedOriginPos_InvMass;
        predictedPositions = psPtr->mSortedPositions_InvMass;
        enableCCD = (psPtr->mData.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

        // Get the start of bucket for this cell.
        startIndex = cellStart[gridHash]; // startIndex might be EMPTY_CELL

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            // Get the end of bucket for this cell.
            endIndex = cellEnd[gridHash];

            range = endIndex - startIndex;
        }

        rigidId = shapeToRigidRemapTable[transformCacheRef0];
    }

    const uint threadIndexInWarp = WaveGetLaneIndex();

    range = pxgWarpReductionMax(range);

    range = pxgShfl(range, PXG_WARP_SIZE - 1u);

    for (uint ind = 0; ind < range; ind++)
    {
        bool intersect = false;
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        uint64_t compressedParticleIndex = 0ull;

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            const uint particleIndex = startIndex + ind;
            if (particleIndex < endIndex)
            {
                const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[particleIndex]);

                PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
                float cVolumeRadius;
                if (enableCCD)
                {
                    const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[particleIndex]);
                    cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                        predictedPos, cDistance, false, isTGS);
                }
                else
                {
                    cVolumeRadius = cDistance;
                    cVolumePos = currentPos;
                }

                compressedParticleIndex = pxgPartEncodeParticleIndex(particleSystemId, particleIndex);
                intersect = pxgPartParticlePrimitiveCollision(currentPos, cVolumePos, cVolumeRadius,
                    transform0, type0, scale0, enableCCD, normal, distance);
            }
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(intersect);
        const uint nbToLock = countbits(mask);
        const uint contactIndex = countbits(mask & threadMask);

        int contactStartIndex = 0;
        if (threadIndexInWarp == 0u && nbToLock != 0u)
            contactStartIndex = pxgAtomicAddI32((int*)writer.numTotalContacts, int(nbToLock));

        contactStartIndex = int(pxgShfl(uint(contactStartIndex), 0u));

        // Write to particle primitives contact buffer.
        if (intersect)
        {
            const uint index = uint(contactStartIndex) + contactIndex;
            pxgPartWriteParticleContact(writer, index,
                pxgVec4(normal.x, normal.y, normal.z, distance - restDistance),
                compressedParticleIndex, rigidId);
        }
    }
}
#endif

#if !PXG_WGSL
void pxgPartDiffusePrimitivesCollision(bool isTGS, uint gridHash, PxgShape shape0, PxgShape shape1,
    uint transformCacheRef0, uint transformCacheRef1, PxsCachedTransform* transformCache,
    PxgPartParticleSystem* psPtr, uint particleSystemId, float cDistance, float restDistance,
    PxsMaterialData* materials, uint workIndex, uint totalComparision,
    PxgNodeIndex* shapeToRigidRemapTable)
{
    uint startIndex = PXG_PART_EMPTY_CELL;
    uint endIndex = 0u;

    float4* currentPositions = (float4*)0;
    float4* predictedPositions = (float4*)0;
    bool enableCCD = false;
    uint type0 = 0u;
    PxgVec3 scale0 = pxgVec3(0.f, 0.f, 0.f);
    uint range = 0u;
    PxgTransform transform0;
    transform0.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    transform0.p = pxgVec3(0.f, 0.f, 0.f);

    PxgNodeIndex rigidId;
    rigidId.mInd = 0ull;

    if (workIndex < totalComparision)
    {
        transform0 = transformCache[transformCacheRef0].transform;
        type0 = shape0.type;
        scale0 = shape0.scale.scale;

        uint* cellStart = psPtr->mDiffuseCellStart;
        uint* cellEnd = psPtr->mDiffuseCellEnd;

        currentPositions = psPtr->mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = psPtr->mDiffuseSortedPos_LifeTime;

        const PxgParticleSystemData data = psPtr->mData;
        enableCCD = (data.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

        // If there is no diffuse particles or is not using PBD, skip this function.
        if (psPtr->mCommonData.mMaxDiffuseParticles == 0u)
            return;

        // Get the start of bucket for this cell.
        startIndex = cellStart[gridHash]; // startIndex might be 0xFFFFFFFF

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            // Get the end of bucket for this cell.
            endIndex = cellEnd[gridHash];

            range = endIndex - startIndex;
        }

        rigidId = shapeToRigidRemapTable[transformCacheRef0];
    }

    PxgParticleContactInfo* infos = (PxgParticleContactInfo*)0;
    float* impulses = (float*)0;
    PxgNodeIndex* nodeIndices = (PxgNodeIndex*)0;
    uint* counts = (uint*)0;
    uint numParticles = 0u;

    if (range != 0u)
    {
        infos = psPtr->mDiffuseOneWayContactInfos;
        impulses = psPtr->mDiffuseOneWayForces;
        nodeIndices = psPtr->mDiffuseOneWayNodeIndex;
        counts = psPtr->mDiffuseOneWayContactCount;
        numParticles = uint(*psPtr->mNumDiffuseParticles);
    }

    for (uint ind = 0; ind < range; ind++)
    {
        bool intersect = false;
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        uint particleIndex = 0xFFFFFFFFu;

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            particleIndex = startIndex + ind;

            if (particleIndex < endIndex)
            {
                const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[particleIndex]);

                PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
                float cVolumeRadius;
                if (enableCCD)
                {
                    const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[particleIndex]);
                    cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                        predictedPos, cDistance, true, isTGS);
                }
                else
                {
                    cVolumeRadius = cDistance;
                    cVolumePos = currentPos;
                }

                intersect = pxgPartParticlePrimitiveCollision(currentPos, cVolumePos, cVolumeRadius,
                    transform0, type0, scale0, enableCCD, normal, distance);

                if (intersect)
                {
                    const uint index = pxgAtomicAddU32(counts + particleIndex, 1u);

                    if (index < PXG_MAX_STATIC_CONTACTS_PER_PARTICLE)
                    {
                        const uint outputIndex = particleIndex + index * numParticles;
                        const float4 normalPen = float4(normal.x, normal.y, normal.z,
                            distance - restDistance);
                        infos[outputIndex].mNormal_PenW = normalPen;
                        impulses[outputIndex] = 0.f;
                        nodeIndices[outputIndex] = rigidId;
                    }
                }
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_primitivesCollisionLaunch(
    bool isTGS,
    uint numTests,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    float* restDistances,
    PxsMaterialData* materials,
    uint* startIndices,
    uint* totalNumPairs,
    PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgParticleContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint totalComparision = *totalNumPairs;

    const uint NumWarps = groupDim.x / PXG_WARP_SIZE;

    const uint threadIndexInWarp = groupThreadId.x & 31u;

    uint workCount = 0u;

    for (uint i = 0; i < totalComparision; i += groupDim.x * gridBlocks)
    {
        uint workIndex = i + groupThreadId.x + groupId.x * groupDim.x;

        PxgPartCellData data;
        data.gridHash = 0u;
        data.particleSystem = (PxgPartParticleSystem*)0;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;
        uint range = 0u;

        if (workIndex < totalComparision)
        {
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs,
                shapes, bounds, contactDistance, restDistances, startIndices, particleSystems);

            uint* cellStart = data.particleSystem->mCellStart;
            uint* cellEnd = data.particleSystem->mCellEnd;
            const uint gridHash = data.gridHash;

            // Get the start of bucket for this cell.
            const uint cellStartIndex = cellStart[gridHash]; // cellStartIndex might be 0xFFFFFFFF

            if (cellStartIndex != PXG_PART_EMPTY_CELL)
            {
                // Get the end of bucket for this cell.
                const uint cellEndIndex = cellEnd[gridHash];

                range = cellEndIndex - cellStartIndex;
            }
        }

        // Now we have "range", which tells us if this workIndex is interesting.
        const uint rangeMask = pxgBallot(range != 0u);

        const uint count = countbits(rangeMask);

        if (threadIndexInWarp == 0u)
            pxgPartShWarpSum[groupThreadId.x / 32u] = count;

        GroupMemoryBarrierWithGroupSync();

        uint warpCount = 0u;
        if (threadIndexInWarp < NumWarps)
            warpCount = pxgPartShWarpSum[threadIndexInWarp];

        const uint inclusiveScan = pxgPartWarpScanExclusive(warpCount) + warpCount;

        const uint totalBlock = pxgShfl(inclusiveScan, 31u);

        uint blockRunSum = inclusiveScan + workCount - warpCount;

        blockRunSum = pxgShfl(blockRunSum, groupThreadId.x / 32u);

        uint overflowIndex = 0xFFFFFFFFu;
        if (range != 0u)
        {
            const uint outIndex = blockRunSum + pxgWarpScanExclusiveMask(rangeMask, threadIndexInWarp);

            if (outIndex < PXG_PART_PS_COLLISION_BLOCK)
            {
                pxgPartShWorkIndices[outIndex] = workIndex;
            }
            else
                overflowIndex = outIndex - PXG_PART_PS_COLLISION_BLOCK;
        }

        GroupMemoryBarrierWithGroupSync();

        workCount = workCount + totalBlock;

        if (workCount >= PXG_PART_PS_COLLISION_BLOCK)
        {
            const uint thisWorkIndex = workIndex;

            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            pxgPartPrimitivesCollision(isTGS, data.gridHash, data.rigidShape, data.particleShape,
                data.rigidCacheRef, data.particleCacheRef, transformCache, data.particleSystem,
                data.particleSystemId, data.cDistance, data.restDistance, materials, workIndex,
                totalComparision, shapeToRigidRemapTable, writer);

            workCount -= PXG_PART_PS_COLLISION_BLOCK;

            if (overflowIndex != 0xFFFFFFFFu)
                pxgPartShWorkIndices[overflowIndex] = thisWorkIndex;
        }
    }

    if (workCount != 0u)
    {
        uint workIndex = 0xFFFFFFFFu;
        PxgPartCellData data;
        data.gridHash = 0u;
        data.particleSystem = (PxgPartParticleSystem*)0;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;

        if (groupThreadId.x < workCount)
        {
            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs,
                shapes, bounds, contactDistance, restDistances, startIndices, particleSystems);
        }

        pxgPartPrimitivesCollision(isTGS, data.gridHash, data.rigidShape, data.particleShape,
            data.rigidCacheRef, data.particleCacheRef, transformCache, data.particleSystem,
            data.particleSystemId, data.cDistance, data.restDistance, materials, workIndex,
            totalComparision, shapeToRigidRemapTable, writer);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_primitivesDiffuseCollisionLaunch(
    bool isTGS,
    uint numTests,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    float* restDistances,
    PxsMaterialData* materials,
    uint* startIndices,
    uint* totalNumPairs,
    PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint totalComparision = *totalNumPairs;

    const uint NumWarps = groupDim.x / PXG_WARP_SIZE;

    const uint threadIndexInWarp = groupThreadId.x & 31u;

    uint workCount = 0u;

    for (uint i = 0; i < totalComparision; i += groupDim.x * gridBlocks)
    {
        uint workIndex = i + groupThreadId.x + groupId.x * groupDim.x;

        uint range = 0u;
        PxgPartCellData data;
        data.gridHash = 0u;
        data.particleSystem = (PxgPartParticleSystem*)0;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;

        if (workIndex < totalComparision)
        {
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs,
                shapes, bounds, contactDistance, restDistances, startIndices, particleSystems);

            uint* cellStart = data.particleSystem->mDiffuseCellStart;
            uint* cellEnd = data.particleSystem->mDiffuseCellEnd;

            // If there is no diffuse particles or is not using PBD, skip this function.
            if (data.particleSystem->mCommonData.mMaxDiffuseParticles != 0u)
            {
                const uint gridHash = data.gridHash;

                // Get the start of bucket for this cell.
                const uint startIndex = cellStart[gridHash]; // startIndex might be EMPTY_CELL

                if (startIndex != PXG_PART_EMPTY_CELL)
                {
                    // Get the end of bucket for this cell.
                    const uint endIndex = cellEnd[gridHash];

                    range = endIndex - startIndex;
                }
            }
        }

        // Now we have "range", which tells us if this workIndex is interesting.
        const uint rangeMask = pxgBallot(range != 0u);

        const uint count = countbits(rangeMask);

        if (threadIndexInWarp == 0u)
            pxgPartShWarpSum[groupThreadId.x / 32u] = count;

        GroupMemoryBarrierWithGroupSync();

        uint warpCount = 0u;
        if (threadIndexInWarp < NumWarps)
            warpCount = pxgPartShWarpSum[threadIndexInWarp];

        const uint inclusiveScan = pxgPartWarpScanExclusive(warpCount) + warpCount;

        const uint totalBlock = pxgShfl(inclusiveScan, 31u);

        uint blockRunSum = inclusiveScan + workCount - warpCount;

        blockRunSum = pxgShfl(blockRunSum, groupThreadId.x / 32u);

        uint overflowIndex = 0xFFFFFFFFu;
        if (range != 0u)
        {
            const uint outIndex = blockRunSum + pxgWarpScanExclusiveMask(rangeMask, threadIndexInWarp);

            if (outIndex < PXG_PART_PS_COLLISION_BLOCK)
            {
                pxgPartShWorkIndices[outIndex] = workIndex;
            }
            else
                overflowIndex = outIndex - PXG_PART_PS_COLLISION_BLOCK;
        }

        GroupMemoryBarrierWithGroupSync();

        workCount = workCount + totalBlock;

        if (workCount >= PXG_PART_PS_COLLISION_BLOCK)
        {
            const uint thisWorkIndex = workIndex;

            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            pxgPartDiffusePrimitivesCollision(isTGS, data.gridHash, data.rigidShape,
                data.particleShape, data.rigidCacheRef, data.particleCacheRef, transformCache,
                data.particleSystem, data.particleSystemId, data.cDistance, data.restDistance,
                materials, workIndex, totalComparision, shapeToRigidRemapTable);

            workCount -= PXG_PART_PS_COLLISION_BLOCK;

            if (overflowIndex != 0xFFFFFFFFu)
                pxgPartShWorkIndices[overflowIndex] = thisWorkIndex;
        }
    }

    if (workCount != 0u)
    {
        uint workIndex = 0xFFFFFFFFu;
        PxgPartCellData data;
        data.gridHash = 0u;
        data.particleSystem = (PxgPartParticleSystem*)0;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;

        if (groupThreadId.x < workCount)
        {
            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdate(data, workIndex, numTests, cmInputs,
                shapes, bounds, contactDistance, restDistances, startIndices, particleSystems);
        }

        pxgPartDiffusePrimitivesCollision(isTGS, data.gridHash, data.rigidShape, data.particleShape,
            data.rigidCacheRef, data.particleCacheRef, transformCache, data.particleSystem,
                data.particleSystemId, data.cDistance, data.restDistance, materials, workIndex,
            totalComparision, shapeToRigidRemapTable);
    }
}
#endif

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: ps_reorderPrimitiveContactsLaunch

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_reorderPrimitiveContactsLaunch(
    uint particleContacts,
    uint numParticleContacts,
    uint remapByRigid,
    uint remapByParticle,
    uint sortedContactsByRigid,
    uint sortedContactsByParticle,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint groupDimX = 256u;
    const uint gridBlocks = pxgGridDimX();
    const uint totalThreads = groupDimX * gridBlocks;
    const uint totalNumContacts = pxgArenaU(numParticleContacts);

    const uint numIternations = (totalNumContacts + totalThreads - 1u) / totalThreads;

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * groupDimX + i * totalThreads;
        if (index >= totalNumContacts)
            return;

        pxgArenaStParticlePrimitiveContactWgsl(sortedContactsByParticle + index * 32u,
            pxgArenaLdParticlePrimitiveContactWgsl(
                particleContacts + pxgArenaU(remapByParticle + index * 4u) * 32u));
        pxgArenaStParticlePrimitiveContactWgsl(sortedContactsByRigid + index * 32u,
            pxgArenaLdParticlePrimitiveContactWgsl(
                particleContacts + pxgArenaU(remapByRigid + index * 4u) * 32u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_reorderPrimitiveContactsLaunch(
    PxgParticlePrimitiveContact* particleContacts,
    int* numParticleContacts,
    uint* remapByRigid,
    uint* remapByParticle,
    PxgParticlePrimitiveContact* sortedContactsByRigid,
    PxgParticlePrimitiveContact* sortedContactsByParticle,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint totalNumContacts = uint(*numParticleContacts);

    const uint numIternations = (totalNumContacts + groupDim.x * gridBlocks - 1u) / groupDim.x *
        gridBlocks;

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * groupDim.x + i * groupDim.x * gridBlocks;
        if (index >= totalNumContacts)
            return;

        sortedContactsByParticle[index] = particleContacts[remapByParticle[index]];
        sortedContactsByRigid[index] = particleContacts[remapByRigid[index]];
    }
}
#endif

// ---------------------------------------------------------------------------
// particleSystemMeshMidphase.cu: PsTreeContactGenTraverser

struct PxgPartPsTreeContactGenTraverser : PxgPartBv32Traverser
{
    uint warpIdx;

    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    PxgTransform meshToWorld;
    PxgMeshScale trimeshScale;
    PxgBV32DataPacked* bv32PackedNodes;
    float4* currentPositions;
    float4* predictedPositions;
    bool enableCCD;

    uint globalParticleIndex;
    uint numParticles;
    PxgVec3 cVolumePosVertexSpace;
    float cVolumeRadius;
    PxgVec3 cVolumePosShapeSpace;
    PxgVec3 particlePosShapeSpace;
    uint currentNodeActiveParticles;
    uint contactCount;

    [mutating]
    void initialize(uint numParticles_, uint globalParticleIndex_, bool isDiffuse, bool isTGS,
        float contactDist)
    {
        numParticles = numParticles_;
        globalParticleIndex = globalParticleIndex_;
        contactCount = 0u;

        if (globalParticleIndex < numParticles)
        {
            const PxgMeshScale trimeshScale_ = trimeshScale;
            const PxgTransform meshToWorld_ = meshToWorld;
            const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[globalParticleIndex]);
            particlePosShapeSpace = pxgQuatRotateInv(meshToWorld_.q, currentPos - meshToWorld_.p);

            if (enableCCD)
            {
                const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[globalParticleIndex]);
                PxgVec3 cVolumePos;
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, contactDist, isDiffuse, isTGS);
                cVolumePosShapeSpace = pxgQuatRotateInv(meshToWorld_.q, cVolumePos - meshToWorld_.p);
            }
            else
            {
                cVolumePosShapeSpace = particlePosShapeSpace;
                cVolumeRadius = contactDist;
            }
            cVolumePosVertexSpace = pxgShape2Vertex(cVolumePosShapeSpace, trimeshScale_.scale,
                trimeshScale_.rotation);
        }

        // Initialize all valid particles as active particle.
        currentNodeActiveParticles = pxgBallot(globalParticleIndex < numParticles);
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 cMin, PxgVec3 cMax)
    {
        const PxgMeshScale trimeshScale_ = trimeshScale;

        PxgVec3 sCVolumePosVertexSpace;
        float sCVolumeRadius;

        uint newActiveParticles = 0u;
        for (uint i = currentNodeActiveParticles; i != 0u; i = pxgClearLowestSetBit(i))
        {
            const uint pIndexInWarp = (i == 0u) ? 0u : pxgLowestSetIndex(i);

            sCVolumePosVertexSpace.x = pxgShfl(cVolumePosVertexSpace.x, pIndexInWarp);
            sCVolumePosVertexSpace.y = pxgShfl(cVolumePosVertexSpace.y, pIndexInWarp);
            sCVolumePosVertexSpace.z = pxgShfl(cVolumePosVertexSpace.z, pIndexInWarp);
            sCVolumeRadius = pxgShfl(cVolumeRadius, pIndexInWarp);

            if (hasBox)
            {
                const PxgVec3 closestVertexSpace = pxgMaximum(cMin, pxgMinimum(cMax,
                    sCVolumePosVertexSpace));
                const PxgVec3 distVecVertexSpace = closestVertexSpace - sCVolumePosVertexSpace;
                const PxgVec3 distVec = pxgVertex2Shape(distVecVertexSpace, trimeshScale_.scale,
                    trimeshScale_.rotation);
                const float distSq = pxgMagnitudeSquared(distVec);

                if (distSq < sCVolumeRadius * sCVolumeRadius)
                {
                    newActiveParticles |= 1u << pIndexInWarp;
                }
            }
        }
        return newActiveParticles != 0u;
    }

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        const PxgMeshScale trimeshScale_ = trimeshScale;
        const PxgTransform meshToWorld_ = meshToWorld;

        PxgVec3 sParticlePosShapeSpace;
        PxgVec3 sCVolumePosShapeSpace;
        float sCVolumeRadius;

        for (uint i = currentNodeActiveParticles; i != 0u; i = pxgClearLowestSetBit(i))
        {
            const uint pIndexInWarp = (i == 0u) ? 0u : pxgLowestSetIndex(i);

            sParticlePosShapeSpace.x = pxgShfl(particlePosShapeSpace.x, pIndexInWarp);
            sParticlePosShapeSpace.y = pxgShfl(particlePosShapeSpace.y, pIndexInWarp);
            sParticlePosShapeSpace.z = pxgShfl(particlePosShapeSpace.z, pIndexInWarp);

            sCVolumePosShapeSpace.x = pxgShfl(cVolumePosShapeSpace.x, pIndexInWarp);
            sCVolumePosShapeSpace.y = pxgShfl(cVolumePosShapeSpace.y, pIndexInWarp);
            sCVolumePosShapeSpace.z = pxgShfl(cVolumePosShapeSpace.z, pIndexInWarp);
            sCVolumeRadius = pxgShfl(cVolumeRadius, pIndexInWarp);

            bool intersect = false;
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
            float distance = PXG_MAX_REAL;
            uint triangleIdx = 0xffffffffu;

            if (primitiveIndex != 0xFFFFFFFFu)
            {
                triangleIdx = primitiveIndex;

                const uint4 triIdx = trimeshTriIndices[triangleIdx];

                PxgVec3 triV0;
                PxgVec3 triV1;
                PxgVec3 triV2;
                triV0 = pxgVertex2Shape(pxgFloat4ToVec3(trimeshVerts[triIdx.x]), trimeshScale_.scale,
                    trimeshScale_.rotation);
                triV1 = pxgVertex2Shape(pxgFloat4ToVec3(trimeshVerts[triIdx.y]), trimeshScale_.scale,
                    trimeshScale_.rotation);
                triV2 = pxgVertex2Shape(pxgFloat4ToVec3(trimeshVerts[triIdx.z]), trimeshScale_.scale,
                    trimeshScale_.rotation);

                const PxgMeshScaling meshScale = pxgMeshScalingCreate(trimeshScale_.scale,
                    trimeshScale_.rotation);

                if (meshScale.flipNormal)
                    pxgSwapVec3(triV1, triV2);

                PxgVec3 normalShapeSpace;
                intersect = pxgPartParticleTriangleTest(normalShapeSpace, distance,
                    sParticlePosShapeSpace, sCVolumePosShapeSpace, sCVolumeRadius, triV0, triV1,
                    triV2, enableCCD);

                if (intersect)
                {
                    normal = pxgQuatRotate(meshToWorld_.q, normalShapeSpace);
                }
            }

            // Push the triangle into stack ptr.
            const uint resultWarp = pxgBallot(intersect);
            const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
            const uint validCount = countbits(resultWarp);

            // However many contacts the particle already had...
            const uint contactStartIndex = pxgShfl(contactCount, pIndexInWarp);

            if (idxInWarp == pIndexInWarp)
                contactCount += validCount;

            bool failedWrite = false;
            if (intersect)
            {
                const uint index = contactStartIndex + offset;

                if (index < 6u)
                {
                    // If we have space for this contact (otherwise, we drop it!).
                    pxgPartShLocalContacts[warpIdx][pIndexInWarp][index] = normal;
                    pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][index] = distance;
                }
                else
                    failedWrite = true;
            }

            const uint failMask = pxgBallot(failedWrite);

            if (failMask != 0u)
            {
                float outSep = -PXG_MAX_REAL;
                if (idxInWarp < 6u)
                    outSep = pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][idxInWarp];

                for (uint f = failMask; f != 0u; f = pxgClearLowestSetBit(f))
                {
                    const uint index = pxgLowestSetIndex(f);
                    const float depth = pxgShfl(distance, index);

                    const uint candidateSwapMask = pxgBallot(depth < outSep);
                    if (candidateSwapMask != 0u)
                    {
                        float bestVal;
                        const uint bestIndex = uint(pxgMaxIndex(outSep, PXG_FULL_MASK, bestVal));

                        if (idxInWarp == index)
                        {
                            pxgPartShLocalContacts[warpIdx][pIndexInWarp][bestIndex] = normal;
                            pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][bestIndex] = distance;
                        }
                        if (idxInWarp == bestIndex)
                            outSep = depth;
                    }
                }

                if (idxInWarp == pIndexInWarp)
                    contactCount = 6u;
            }
        }
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp, uint particleSystemId, PxgNodeIndex rigidId,
        PxgParticleContactInfo* oneWayContactInfos, PxgNodeIndex* oneWayContactNodeIndices,
        uint* oneWayContactCounts, PxgParticleContactWriter writer, bool isDiffuseParticlesThread,
        float restDist)
    {
        uint id = 0u;
        if (globalParticleIndex < numParticles)
        {
            if ((rigidId.mInd & 0xffffffffull) == 0xffffffffull && (rigidId.mInd >> 32ull) == 0xffffffffull)
            {
                if (contactCount != 0u)
                {
                    const uint startIndex = pxgAtomicAddU32(oneWayContactCounts + globalParticleIndex,
                        contactCount);

                    const uint endIndex = min(12u, startIndex + contactCount);

                    for (uint i = startIndex; i < endIndex; i++, id++)
                    {
                        const PxgVec3 normal = pxgPartShLocalContacts[warpIdx][idxInWarp][id];
                        const float penetration = pxgPartShLocalContactDepths[warpIdx][idxInWarp][id] -
                            restDist;
                        const uint outputIndex = globalParticleIndex + i * numParticles;
                        oneWayContactInfos[outputIndex].mNormal_PenW = float4(normal.x, normal.y,
                            normal.z, penetration);
                        oneWayContactNodeIndices[outputIndex] = rigidId;
                    }
                }
            }
        }

        const uint remaining = contactCount - id;

        if (pxgAny(remaining != 0u))
        {
            const uint count = pxgPartWarpScanExclusive(remaining) + remaining;

            uint startIndex = 0xFFFFFFFFu;
            if (idxInWarp == 31u)
                startIndex = pxgAtomicAddU32(writer.numTotalContacts, count);

            startIndex = pxgShfl(startIndex, 31u);

            if (globalParticleIndex < numParticles)
            {
                startIndex = startIndex + count - remaining;

                if (remaining != 0u && !isDiffuseParticlesThread)
                {
                    const uint64_t compressedParticleIndex = pxgPartEncodeParticleIndex(
                        particleSystemId, globalParticleIndex);

                    for (uint i = id, index = startIndex; i < contactCount; ++i, ++index)
                    {
                        const PxgVec3 normal = pxgPartShLocalContacts[warpIdx][idxInWarp][i];
                        const float penetration = pxgPartShLocalContactDepths[warpIdx][idxInWarp][i] -
                            restDist;
                        pxgPartWriteParticleContact(writer, index,
                            pxgVec4(normal.x, normal.y, normal.z, penetration),
                            compressedParticleIndex, rigidId);
                    }
                }
            }
        }
    }
};

#if !PXG_WGSL
void pxgPartPsMeshMidphaseCollision(bool isTGS, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, float* contactDistance,
    float* restDistances, PxgShape* gpuShapes, PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable, PxgParticleContactWriter writer, uint numWarpsPerBlock,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    // Thread index in warp.
    const uint idxInWarp = groupThreadId.x;
    // Warp index.
    const uint warpIdx = groupThreadId.y;

    const uint cmIdx = groupId.y;
    const bool isDiffuseParticlesThread = groupId.z == 1u;

    PxgShape trimeshShape;
    PxgShape shape;
    uint trimeshTransformId;
    uint particleTransformId;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PARTICLE_SYSTEM, cmInputs, cmIdx,
        gpuShapes, trimeshShape, trimeshTransformId, shape, particleTransformId);

    PxsCachedTransform trimeshTransformCached;
    pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + trimeshTransformId);

    const float contactDist = contactDistance[trimeshTransformId] + contactDistance[particleTransformId];
    const float restDist = restDistances[cmIdx];

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[trimeshTransformId];

    const uint particleSystemId = shape.particleOrSoftbodyId;
    const PxgPartParticleSystem particleSystem = particleSystems[particleSystemId];

    // If there is no diffuse particles or is not using PBD, skip this function.
    if (isDiffuseParticlesThread && (particleSystem.mCommonData.mMaxDiffuseParticles == 0u))
        return;

    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    PxgBV32DataPacked* bv32PackedNodes;
    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    {
        uint8_t* geomPtr = (uint8_t*)trimeshGeomPtr;
        pxgReadTriangleMesh2(geomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    }

    float4* currentPositions;
    float4* predictedPositions;
    if (isDiffuseParticlesThread)
    {
        currentPositions = particleSystem.mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = particleSystem.mDiffuseSortedPos_LifeTime;
    }
    else
    {
        currentPositions = particleSystem.mSortedOriginPos_InvMass;
        predictedPositions = particleSystem.mSortedPositions_InvMass;
    }

    uint numParticles;
    PxgParticleContactInfo* oneWayContactInfos;
    PxgNodeIndex* oneWayNodeIndices;
    uint* oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        numParticles = uint(*particleSystem.mNumDiffuseParticles);
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        numParticles = particleSystem.mCommonData.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    const uint nbWarpsRequired = (numParticles + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE;
    const uint totalNumWarps = gridBlocks * numWarpsPerBlock;
    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIdx + numWarpsPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint particleIndex = idxInWarp + workIndex * PXG_WARP_SIZE;

            PxgPartPsTreeContactGenTraverser traverser;
            traverser.warpIdx = warpIdx;
            traverser.trimeshVerts = trimeshVerts;
            traverser.trimeshTriIndices = trimeshTriIndices;
            traverser.meshToWorld = trimeshTransformCached.transform;
            traverser.trimeshScale = trimeshShape.scale;
            traverser.bv32PackedNodes = bv32PackedNodes;
            traverser.currentPositions = currentPositions;
            traverser.predictedPositions = predictedPositions;
            traverser.enableCCD = (particleSystem.mData.mFlags &
                PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;
            traverser.numParticles = 0u;
            traverser.globalParticleIndex = 0u;
            traverser.cVolumePosVertexSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.cVolumeRadius = 0.f;
            traverser.cVolumePosShapeSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.particlePosShapeSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.currentNodeActiveParticles = 0u;
            traverser.contactCount = 0u;

            traverser.initialize(numParticles, particleIndex, isDiffuseParticlesThread, isTGS,
                contactDist);

            pxgPartBv32TreeTraversal<PxgPartPsTreeContactGenTraverser>(bv32PackedNodes,
                warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, true,
                traverser);

            traverser.finalizeFullWarp(idxInWarp, particleSystemId, rigidId, oneWayContactInfos,
                oneWayNodeIndices, oneWayContactCounts, writer, isDiffuseParticlesThread, restDist);
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void ps_meshCollisonLaunch(
    bool isTGS,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgParticleContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartPsMeshMidphaseCollision(isTGS, tolerenceLength, cmInputs, transformCache, contactDistance,
        restDistances, gpuShapes, particleSystems, shapeToRigidRemapTable, writer, groupDim.y,
        groupThreadId, groupId, groupDim, gridBlocks);
}
#endif

// ---------------------------------------------------------------------------
// particleSystemMeshMidphase.cu: psSdfMeshMidphaseCollision

groupshared uint pxgPartTriangleIndicesS[1024];

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_sdfMeshCollisonLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgParticleContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.x;
    const bool isDiffuseParticlesThread = groupId.y == 1u;

    PxgShape trimeshShape;
    PxgShape shape;
    uint trimeshTransformId;
    uint particleTransformId;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PARTICLE_SYSTEM, cmInputs, cmIdx,
        gpuShapes, trimeshShape, trimeshTransformId, shape, particleTransformId);

    PxsCachedTransform trimeshTransformCached;
    pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + trimeshTransformId);

    const float contactDist = contactDistance[trimeshTransformId] + contactDistance[particleTransformId];
    const float restDist = restDistances[cmIdx];

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[trimeshTransformId];

    const uint particleSystemId = shape.particleOrSoftbodyId;
    const PxgPartParticleSystem particleSystem = particleSystems[particleSystemId];

    // If there is no diffuse particles or is not using PBD, skip this function.
    if (isDiffuseParticlesThread && (particleSystem.mCommonData.mMaxDiffuseParticles == 0u))
        return;

    PxgTriangleMesh triangleMesh;
    pxgPartReadTriangleMesh(trimeshShape, triangleMesh);

    // The reference stores the texture in shared memory; every lane can build its own
    // copy from the warp-wide mesh read.
    const PxgPartSparseSDFTexture sdfTexture = pxgPartSdfTextureInitialize(triangleMesh);

    float4* positions;
    float4* positionsPrev;
    if (isDiffuseParticlesThread)
    {
        positions = particleSystem.mDiffuseSortedPos_LifeTime;
        positionsPrev = particleSystem.mDiffuseSortedOriginPos_LifeTime;
    }
    else
    {
        positions = particleSystem.mSortedPositions_InvMass;
        positionsPrev = particleSystem.mSortedOriginPos_InvMass;
    }

    uint numParticles;
    PxgParticleContactInfo* oneWayContactInfos;
    PxgNodeIndex* oneWayNodeIndices;
    uint* oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        numParticles = uint(*particleSystem.mNumDiffuseParticles);
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        numParticles = particleSystem.mCommonData.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    const float cullScale = contactDist / min(min(abs(trimeshShape.scale.scale.x),
        abs(trimeshShape.scale.scale.y)), abs(trimeshShape.scale.scale.z));

    const PxgTransform trimeshToWorld = trimeshTransformCached.transform;
    const PxgTransform particleToTrimeshTransform = pxgPartTransformInverse(trimeshToWorld);

    const bool enableCCD = (particleSystem.mData.mFlags &
        PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    uint i = 0u;
    while (i < numParticles)
    {
        const uint nbFoundVertices = pxgPartFindInterestingVertices(numParticles, positions,
            trimeshShape.scale, cullScale, sdfTexture, particleToTrimeshTransform, i,
            groupDim.x / PXG_WARP_SIZE, groupThreadId, groupDim);

        bool candidateContact = false;
        PxgVec3 pos = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        float finalSep = 0.f;
        PxgVec3 posPrev = pxgVec3(0.f, 0.f, 0.f);
        float startDist;

        const uint ind = groupThreadId.x < nbFoundVertices
            ? pxgPartTriangleIndicesS[groupThreadId.x] : numParticles;

        if (ind < numParticles)
        {
            pos = pxgTransformPoint(particleToTrimeshTransform, pxgFloat4ToVec3(positions[ind]));
            const PxgVec3 v = pxgShape2Vertex(pos, trimeshShape.scale.scale,
                trimeshShape.scale.rotation);

            posPrev = pxgTransformPoint(particleToTrimeshTransform, pxgFloat4ToVec3(positionsPrev[ind]));

            PxgVec3 dirPrev;
            startDist = pxgPartDoVertexSDFCollision(sdfTexture,
                pxgShape2Vertex(posPrev, trimeshShape.scale.scale, trimeshShape.scale.rotation),
                dirPrev, cullScale);
            PxgVec3 dir;
            distance = pxgPartDoVertexSDFCollision(sdfTexture, v, dir, cullScale);

            if (distance < cullScale || startDist < cullScale)
            {
                dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);
                dirPrev = pxgVertex2ShapeNormalVector(dirPrev, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);

                float m = pxgMagnitudeSquared(dir);
                if (m > 0.0f)
                {
                    m = 1.0f / sqrt(m);
                    distance = distance * m;
                    startDist = startDist * m;
                    dir = dir * m;
                    dirPrev = dirPrev * m;
                }

                if (startDist < contactDist)
                {
                    normal = dirPrev;
                    finalSep = startDist - restDist;
                    candidateContact = true;
                }
                if (!candidateContact && distance > 0.f)
                {
                    if (distance < contactDist)
                    {
                        normal = dir;
                        finalSep = (distance - restDist) + pxgDot(normal, posPrev - pos);
                        candidateContact = true;
                    }
                }
                if (enableCCD && !candidateContact)
                {
                    if (distance < 0.f)
                    {
                        const PxgVec3 d = pxgNormalized(pos - posPrev);

                        const float displacement = -max(0.f, startDist - restDist) / pxgDot(dir, d);

                        const PxgVec3 pt = posPrev + d * displacement;

                        distance = pxgPartDoVertexSDFCollision(sdfTexture,
                            pxgShape2Vertex(pxgTransformPoint(particleToTrimeshTransform, pt),
                                trimeshShape.scale.scale, trimeshShape.scale.rotation), dir, cullScale);
                        dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                            trimeshShape.scale.rotation);
                        if (m > 0.0f)
                        {
                            distance = distance * m;
                            dir = dir * m;
                        }

                        if (distance < contactDist)
                        {
                            normal = dir;
                            finalSep = (distance - restDist) + pxgDot(normal, posPrev - pt);
                            candidateContact = true;
                        }
                    }
                }
            }
        }

        if ((rigidId.mInd & 0xffffffffull) == 0xffffffffull && (rigidId.mInd >> 32ull) == 0xffffffffull)
        {
            if (candidateContact)
            {
                const uint startIndex = pxgAtomicAddU32(oneWayContactCounts + ind, 1u);

                const uint outputIndex = ind + (startIndex) * numParticles;
                if (startIndex < 12u)
                {
                    oneWayContactInfos[outputIndex].mNormal_PenW = float4(normal.x, normal.y,
                        normal.z, finalSep);
                    oneWayNodeIndices[outputIndex] = rigidId;
                    candidateContact = false; // Contact is stored, so it is not a candidate anymore.
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusive(candidateContact, writer.numTotalContacts,
            groupDim.x / PXG_WARP_SIZE, groupThreadId.x);

        if (candidateContact && !isDiffuseParticlesThread)
        {
            normal = pxgQuatRotate(trimeshToWorld.q, normal);

            const PxgVec4 normalPen = pxgVec4(normal.x, normal.y, normal.z, finalSep);

            pxgPartWriteParticleContact(writer, contactIndex, normalPen,
                pxgPartEncodeParticleIndex(particleSystemId, ind), rigidId);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// particleSystemHFMidPhaseCG.cu: ps_heightfieldCollisonLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void ps_heightfieldCollisonLaunch(
    bool isTGS,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    float* restDistances,
    PxgShape* gpuShapes,
    PxgPartParticleSystem* particleSystems,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgParticleContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    const bool isDiffuseParticlesThread = groupId.z == 1u;

    PxgShape particleShape;
    PxgShape heightfieldShape;
    uint particleCacheRef;
    uint heightfieldCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
        gpuShapes, particleShape, particleCacheRef, heightfieldShape, heightfieldCacheRef);

    PxsCachedTransform heightfieldTransformCache;
    pxgCachedTransformReadWarp(heightfieldTransformCache, transformCache + heightfieldCacheRef);

    const float contactDist = contactDistance[particleCacheRef] + contactDistance[heightfieldCacheRef];

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[heightfieldCacheRef];

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgPartParticleSystem particleSystem = particleSystems[particleSystemId];

    const PxgTransform heightfieldTransform = heightfieldTransformCache.transform;
    const float restDist = restDistances[cmIdx];
    const bool enableCCD = (particleSystem.mData.mFlags &
        PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    float4* currentPositions;
    float4* predictedPositions;
    uint numParticles;
    PxgParticleContactInfo* oneWayContactInfos;
    PxgNodeIndex* oneWayContactNodeIndices;
    uint* oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        // If there is no diffuse particles or is not using PBD, deactivate collision
        // handling from this kernel.
        const bool isDiffuseParticlesActive = (particleSystem.mCommonData.mMaxDiffuseParticles > 0u);
        currentPositions = particleSystem.mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = particleSystem.mDiffuseSortedPos_LifeTime;
        numParticles = isDiffuseParticlesActive ? uint(*particleSystem.mNumDiffuseParticles) : 0u;
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayContactNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        currentPositions = particleSystem.mSortedOriginPos_InvMass;
        predictedPositions = particleSystem.mSortedPositions_InvMass;
        numParticles = particleSystem.mCommonData.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayContactNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    if (isDiffuseParticlesThread && numParticles == 0u)
        return;

    for (uint globalThreadIndex = groupId.x * groupDim.x + groupThreadId.x;
        globalThreadIndex < numParticles;
        globalThreadIndex += gridBlocks * groupDim.x)
    {
        const uint particleIndex = globalThreadIndex;

        const PxgVec3 currentPos = pxgFloat4ToVec3(currentPositions[particleIndex]);
        PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
        float cVolumeRadius;
        if (enableCCD)
        {
            const PxgVec3 predictedPos = pxgFloat4ToVec3(predictedPositions[particleIndex]);
            cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                predictedPos, contactDist, isDiffuseParticlesThread, isTGS);
        }
        else
        {
            cVolumePos = currentPos;
            cVolumeRadius = contactDist;
        }

        const PxgVec3 cVolumeRadius3 = pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
        const PxgVec3 minBound = cVolumePos - cVolumeRadius3;
        const PxgVec3 maxBound = cVolumePos + cVolumeRadius3;
        PxgBounds3 worldBound;
        worldBound.minimum = minBound;
        worldBound.maximum = maxBound;

        const float oneOverHeightScale = 1.f / heightfieldShape.scale.scale.y;
        const float oneOverRowScale = 1.f / abs(heightfieldShape.scale.scale.x);
        const float oneOverlColScale = 1.f / abs(heightfieldShape.scale.scale.z);

        // Bound is in world space, we need to transform the bound to the local space of
        // the height field.
        PxgBounds3 localBound = pxgPartBoundsTransformFast(
            pxgPartTransformInverse(heightfieldTransform), worldBound);

        localBound.minimum.x *= oneOverRowScale;
        localBound.minimum.y *= oneOverHeightScale;
        localBound.minimum.z *= oneOverlColScale;

        localBound.maximum.x *= oneOverRowScale;
        localBound.maximum.y *= oneOverHeightScale;
        localBound.maximum.z *= oneOverlColScale;

        // Row scale.
        if (heightfieldShape.scale.scale.x < 0.f)
        {
            // Swap min and max row scale.
            const float temp = localBound.minimum.x;
            localBound.minimum.x = localBound.maximum.x;
            localBound.maximum.x = temp;
        }

        // Col scale.
        if (heightfieldShape.scale.scale.z < 0.f)
        {
            const float swap = localBound.minimum.z;
            localBound.minimum.z = localBound.maximum.z;
            localBound.maximum.z = swap;
        }

        uint* heightfieldData = (uint*)heightfieldShape.hullOrMeshPtr;
        const uint nbRows = heightfieldData[0];
        const uint nbCols = heightfieldData[1];
        PxHeightFieldSample* samples = (PxHeightFieldSample*)(&heightfieldData[2]);

        if ((localBound.minimum.x > float(nbRows - 1u)) || (localBound.minimum.z > float(nbCols - 1u))
            || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f))
        {
            return;
        }

        const uint minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
        const uint maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
        const uint minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
        const uint maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

        if ((2u * (maxColumn - minColumn) * (maxRow - minRow)) == 0u)
        {
            return;
        }

        const PxgVec3 cVolumePosShapeSpace = pxgQuatRotateInv(heightfieldTransform.q,
            cVolumePos - heightfieldTransform.p);
        const PxgVec3 particlePosShapeSpace = pxgQuatRotateInv(heightfieldTransform.q,
            currentPos - heightfieldTransform.p);

        const float miny = localBound.minimum.y;
        const float maxy = localBound.maximum.y;

        const uint columnSpan = maxColumn - minColumn;

        // How many static contacts this particle already has.
        uint contactCounts = 0u;

        // We have two materials corresponding to one vertexIndex, so each thread will deal
        // with one of the materials.
        const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

        for (uint j = 0; j < totalNumProcessed; ++j)
        {
            uint triangleIdx = 0xFFFFFFFFu;

            const uint index = j / 2u;
            const uint vertexIndex = (minRow + index / columnSpan) * nbCols +
                (minColumn + index % columnSpan);
            const float h0 = pxgHfGetHeight(vertexIndex, samples);
            const float h1 = pxgHfGetHeight(vertexIndex + 1u, samples);
            const float h2 = pxgHfGetHeight(vertexIndex + nbCols, samples);
            const float h3 = pxgHfGetHeight(vertexIndex + nbCols + 1u, samples);
            const bool con0 = maxy < h0 && maxy < h1 && maxy < h2 && maxy < h3;
            const bool con1 = miny > h0 && miny > h1 && miny > h2 && miny > h3;

            if (!(con0 || con1))
            {
                const PxHeightFieldSample sample = pxgHfGetSample(vertexIndex, samples);

                const bool isMaterial1 = (j & 1u) ? true : false;
                const uint material = isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
                if (material != PXG_HF_MATERIAL_HOLE)
                {
                    triangleIdx = isMaterial1 ? ((vertexIndex << 1u) + 1u) : (vertexIndex << 1u);

                    PxgVec3 triV0;
                    PxgVec3 triV1;
                    PxgVec3 triV2;
                    pxgPartGetTriangle(triV0, triV1, triV2, (uint4*)0, triangleIdx,
                        heightfieldShape.scale, nbRows, nbCols, samples);

                    PxgVec3 normalShapeSpace;
                    float distance;
                    const bool intersect = pxgPartParticleTriangleTest(normalShapeSpace, distance,
                        particlePosShapeSpace, cVolumePosShapeSpace, cVolumeRadius, triV0, triV1,
                        triV2, enableCCD);

                    // This code still misses a logic from the triangle mesh near phase, which
                    // also selects the best contact if there are more than
                    // MaxStaticContactsPerMesh.
                    if (intersect && contactCounts < 6u)
                    {
                        const PxgVec3 normal = pxgQuatRotate(heightfieldTransform.q, normalShapeSpace);
                        pxgPartTempContacts[groupThreadId.x][contactCounts++] = float4(normal.x,
                            normal.y, normal.z, distance - restDist);
                    }
                }
            }
        }

        contactCounts = min(contactCounts, 6u);
        uint contactWritten = 0u;
        if ((rigidId.mInd & 0xffffffffull) == 0xffffffffull && (rigidId.mInd >> 32ull) == 0xffffffffull)
        {
            if (contactCounts != 0u)
            {
                const uint contactIndex = pxgAtomicAddU32(oneWayContactCounts + particleIndex,
                    contactCounts);
                const uint endIndex = min(contactIndex + contactCounts, 12u);
                for (uint k = contactIndex, src = 0u; k < endIndex; k++, src++)
                {
                    const uint outputIndex = particleIndex + k * numParticles;
                    oneWayContactInfos[outputIndex].mNormal_PenW = pxgPartTempContacts[groupThreadId.x][src];
                    oneWayContactNodeIndices[outputIndex] = rigidId;
                }
            }
            contactWritten = min(contactCounts, 12u);
            oneWayContactCounts[particleIndex] = contactWritten;
        }

        const uint remaining = contactCounts - contactWritten;
        if ((remaining > 0u) && !isDiffuseParticlesThread)
        {
            const uint64_t compressedParticleIndex = pxgPartEncodeParticleIndex(particleSystemId,
                particleIndex);
            const uint contactStartIndex = pxgAtomicAddU32(writer.numTotalContacts, remaining);
            const uint contactEndIndex = contactStartIndex + remaining;
            for (uint contactIndex = contactStartIndex, src = 0u; contactIndex < contactEndIndex;
                contactIndex++, src++)
            {
                const float4 contact = pxgPartTempContacts[groupThreadId.x][src];
                pxgPartWriteParticleContact(writer, contactIndex,
                    pxgVec4(contact.x, contact.y, contact.z, contact.w), compressedParticleIndex,
                    rigidId);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu

static const uint PXG_PART_DEFORMABLE_DISABLE_SELF_COLLISION = 1u << 0;
static const uint PXG_PART_DEFORMABLE_KINEMATIC = 1u << 2;

// softbodySoftbodyMidPhase.cu: closestPtTetrahedron
void pxgPartClosestPtTetrahedronHint(PxgVec3 point, uint8_t hint, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    PxgVec3 d, out PxgVec3 normal, out PxgVec3 closestP, inout float sqDist)
{
    const PxgVec3 ac = c - a;
    const PxgVec3 ab = b - a;
    const PxgVec3 ad = d - a;

    if ((hint & 1u) != 0u) // 0111
    {
        const PxgVec3 tPoint = pxgPartClosestPtPointTriangle2(point, a, b, c, ab, ac);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ac, ab));
            if (pxgDot(ad, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 2u) != 0u) // 1011
    {
        const PxgVec3 tPoint = pxgPartClosestPtPointTriangle2(point, a, b, d, ab, ad);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ab, ad));
            if (pxgDot(ac, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 4u) != 0u) // 1101
    {
        const PxgVec3 tPoint = pxgPartClosestPtPointTriangle2(point, a, c, d, ac, ad);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(ac, ad));
            if (pxgDot(ab, normal) < 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }

    if ((hint & 8u) != 0u) // 1110
    {
        const PxgVec3 bd = d - b;
        const PxgVec3 bc = c - b;
        const PxgVec3 tPoint = pxgPartClosestPtPointTriangle2(point, b, c, d, bc, bd);
        const PxgVec3 v = tPoint - point;
        const float tSqDist = pxgMagnitudeSquared(v);
        if (tSqDist < sqDist)
        {
            normal = pxgNormalized(pxgCross(bc, bd));
            if (pxgDot(ab, normal) > 0.f)
                normal = -normal;

            closestP = tPoint;
            sqDist = tSqDist;
        }
    }
}

bool pxgPartComputeTetBoundWithTetrahedron(PxgVec3 worldV0, PxgVec3 worldV1, PxgVec3 worldV2,
    PxgVec3 worldV3, out PxgBounds3 tetBound, out PxgPartTetrahedron tet)
{
    if (!pxgIsValidTet(worldV0, worldV1, worldV2, worldV3))
        return false;

    tetBound = pxgPartTetBoundingBox(worldV0, worldV1, worldV2, worldV3);

    // The reference writes this through per-warp shared memory guarded by
    // `threadIdx.x == 0` + `__syncwarp()`; every lane computes the same value, so the
    // port keeps it in registers.
    pxgPartConstructTetrahedron(worldV0, worldV1, worldV2, worldV3, tet);
    return true;
}

// softbodySoftbodyMidPhase.cu: SbMeshTreeTraverser (soft body self collision).
struct PxgPartSbTraverser : PxgPartBv32Traverser
{
    float4* meshVerts;
    uint4* meshVertsIndices;
    PxgBV32DataPacked* bv32PackedNodes;

    uint softbodyId;
    PxgVec3 point;
    PxgVec3 restP;
    uint vertIdx;
    float distance;
    uint* vertToSuraceTetRemap;
    uint8_t* surfaceTetHint;
    float4* restTetVerts;
    PxgPartSoftBodyContactWriter writer;

    float* tetraStresses;
    float filterDistanceSq;
    float selfCollisionStressTolerance;
    PxgNonRigidFilterPair* pairs;
    uint nbPairs;
    uint numTets;

    float bestDist;
    PxgVec3 bestClosestP;
    PxgVec3 bestNormal;
    uint bestPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        // Bound primitiveIndex against the softbody's actual tet count.
        // Same defect class as Bug 6156209 / OMPE-92966 (cloth side): the previous
        // != 0xFFFFFFFF guard let any value in [numTets, 0xFFFFFFFE] reach
        // PxEncodeSoftBodyIndex (20-bit field) and OOB-read meshVertsIndices[].
        if (primitiveIndex < numTets)
        {
            bool bHasCollision = false;
            bool inside = false;

            float dist = PXG_MAX_REAL;
            PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

            const uint4 tetIdx1 = meshVertsIndices[primitiveIndex];

            const uint8_t hint = surfaceTetHint[primitiveIndex];

            // Don't generate contacts with neighbour vert.
            if (hint != 0u && (!((tetIdx1.x == vertIdx) || (tetIdx1.y == vertIdx) ||
                (tetIdx1.z == vertIdx) || (tetIdx1.w == vertIdx))))
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId, primitiveIndex);
                // If we found the tetrahedron index in the attachment list, we don't need
                // to generate contacts between the rigid body and the tetrahedron.
                const bool filterPairs = pxgPartFindNonRigid(pairs, nbPairs, softBodyMask0,
                    softBodyMask1);
                if (!filterPairs)
                {
                    PxgVec3 a = pxgFloat4ToVec3(meshVerts[tetIdx1.x]);
                    PxgVec3 b = pxgFloat4ToVec3(meshVerts[tetIdx1.y]);
                    PxgVec3 c = pxgFloat4ToVec3(meshVerts[tetIdx1.z]);
                    PxgVec3 d = pxgFloat4ToVec3(meshVerts[tetIdx1.w]);

                    if (pxgIsValidTet(a, b, c, d))
                    {
                        inside = pxgPartIsPointOutsideOfPlane4(point, a, b, c, d);

                        float sqDist2 = PXG_MAX_REAL;
                        pxgPartClosestPtTetrahedronHint(point, hint, a, b, c, d, normal, closestP,
                            sqDist2);

                        PxgVec3 v = point - closestP;
                        normal = -normal;

                        if (inside)
                        {
                            bHasCollision = true;
                            dist = pxgDot(v, normal);
                        }
                        else if (pxgDot(v, normal) > 0.f)
                        {
                            dist = pxgNormalizeDivide(v);

                            if (pxgDot(normal, v) > 0.707f)
                                normal = v;
                            bHasCollision = dist < distance;
                        }

                        if (bHasCollision)
                        {
                            a = pxgFloat4ToVec3(restTetVerts[tetIdx1.x]);
                            b = pxgFloat4ToVec3(restTetVerts[tetIdx1.y]);
                            c = pxgFloat4ToVec3(restTetVerts[tetIdx1.z]);
                            d = pxgFloat4ToVec3(restTetVerts[tetIdx1.w]);

                            PxgVec3 newNorm;
                            PxgVec3 newClosestP;
                            float newSqDist = PXG_MAX_REAL;

                            const bool inside2 = pxgPartIsPointOutsideOfPlane4(restP, a, b, c, d);

                            pxgPartClosestPtTetrahedronHint(restP, 0xfu, a, b, c, d, newNorm,
                                newClosestP, newSqDist);

                            bHasCollision = !inside2 && newSqDist > filterDistanceSq;

                            if (bHasCollision)
                            {
                                const float stress = tetraStresses[primitiveIndex];

                                if (stress > selfCollisionStressTolerance)
                                    bHasCollision = false;
                            }
                        }
                    }
                }
            }

            if (bHasCollision && dist < bestDist)
            {
                bestDist = dist;
                bestNormal = normal;
                bestClosestP = closestP;
                bestPrimIndex = primitiveIndex;
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(mx, point));

            if (pxgMagnitudeSquared(closest - point) < distance * distance)
                return true;

            return false;
        }
        else
            return false;
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp)
    {
        float sep;
        const uint winnerLane = uint(pxgMinIndex(bestDist, PXG_FULL_MASK, sep));

        if (winnerLane == idxInWarp && bestDist < distance)
        {
            const uint index = pxgAtomicAddU32(writer.totalContactCount, 1u);

            const float pen = bestDist;
            const uint tetrahedronIdx0 = vertToSuraceTetRemap[vertIdx];
            const uint pairId0 = pxgPartEncodeSoftBodyIndex(softbodyId, tetrahedronIdx0);
            const uint pairId1 = pxgPartEncodeSoftBodyIndex(softbodyId, bestPrimIndex);

            pxgPartWriteSoftBodyContact(writer, index,
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f),
                float4(bestNormal.x, bestNormal.y, bestNormal.z, pen),
                float4(point.x, point.y, point.z, 0.f),
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f), pairId0, pairId1);
        }
    }
};

// softbodySoftbodyMidPhase.cu: SbSbMeshTreeTraverser (soft body vs soft body).
struct PxgPartSbSbTraverser : PxgPartBv32Traverser
{
    float4* meshVerts;
    uint4* meshVertsIndices;
    PxgBV32DataPacked* bv32PackedNodes;

    uint softbodyId0;
    uint softbodyId1;
    PxgVec3 point;
    uint vertIdx;
    float distance;
    uint* vertToSurfaceTetRemap0;
    uint8_t* surfaceTetHint1;
    PxgPartSoftBodyContactWriter writer;
    PxgNonRigidFilterPair* pairs;
    uint nbPairs;
    uint numTets;

    float bestDist;
    PxgVec3 bestClosestP;
    PxgVec3 bestNormal;
    uint bestPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        // See PxgPartSbTraverser for the bound rationale.
        if (primitiveIndex < numTets)
        {
            bool bHasCollision = false;
            bool inside = false;

            float dist = PXG_MAX_REAL;
            PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

            const uint4 tetIdx1 = meshVertsIndices[primitiveIndex];

            const uint8_t hint = surfaceTetHint1[primitiveIndex];

            // Generate contact if the tetrahedron is a surface tet.
            if (hint != 0u)
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId0, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId1, primitiveIndex);

                // If we found the tetrahedron index in the attachment list, we don't need
                // to generate contacts between the rigid body and the tetrahedron.
                if (!pxgPartFindNonRigid(pairs, nbPairs, softBodyMask0, softBodyMask1))
                {
                    const PxgVec3 a = pxgFloat4ToVec3(meshVerts[tetIdx1.x]);
                    const PxgVec3 b = pxgFloat4ToVec3(meshVerts[tetIdx1.y]);
                    const PxgVec3 c = pxgFloat4ToVec3(meshVerts[tetIdx1.z]);
                    const PxgVec3 d = pxgFloat4ToVec3(meshVerts[tetIdx1.w]);

                    if (pxgIsValidTet(a, b, c, d))
                    {
                        inside = pxgPartIsPointOutsideOfPlane4(point, a, b, c, d);

                        float sqDist2 = PXG_MAX_REAL;
                        pxgPartClosestPtTetrahedronHint(point, hint, a, b, c, d, normal, closestP,
                            sqDist2);

                        PxgVec3 v = point - closestP;

                        if (inside)
                        {
                            normal = -normal;
                            dist = pxgDot(v, normal);
                            bHasCollision = true;
                        }
                        else if (pxgDot(v, normal) < 0.f)
                        {
                            dist = pxgNormalizeDivide(v);
                            normal = pxgDot(v, normal) < -0.707f ? v : -normal;
                            bHasCollision = dist < distance;
                        }
                    }
                }
            }

            if (bHasCollision && dist < bestDist)
            {
                bestDist = dist;
                bestNormal = normal;
                bestClosestP = closestP;
                bestPrimIndex = primitiveIndex;
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(mx, point));

            if (pxgMagnitudeSquared(closest - point) < distance * distance)
                return true;

            return false;
        }
        else
            return false;
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp)
    {
        float sep;
        const uint winnerLane = uint(pxgMinIndex(bestDist, PXG_FULL_MASK, sep));

        if (winnerLane == idxInWarp && bestDist < distance)
        {
            const uint index = pxgAtomicAddU32(writer.totalContactCount, 1u);

            const float pen = bestDist;
            const uint tetrahedronIdx0 = vertToSurfaceTetRemap0[vertIdx];
            const uint pairId0 = pxgPartEncodeSoftBodyIndex(softbodyId0, tetrahedronIdx0);
            const uint pairId1 = pxgPartEncodeSoftBodyIndex(softbodyId1, bestPrimIndex);

            pxgPartWriteSoftBodyContact(writer, index,
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f),
                float4(bestNormal.x, bestNormal.y, bestNormal.z, pen),
                float4(point.x, point.y, point.z, 0.f),
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f), pairId0, pairId1);
        }
    }
};

// softbodySoftbodyMidPhase.cu: TriangleLeafBoundMinMaxTraverser

// `satIntersect` is called with a triangle in the second slot; the triangle is
// carried as a degenerate tetrahedron so the shared `minProject` shape applies.
PxgPartTetrahedron pxgPartTetrahedronFromVerts(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    PxgPartTetrahedron t;
    t.verts[0] = v0;
    t.verts[1] = v1;
    t.verts[2] = v2;
    t.verts[3] = v2;
    t.planes[0] = pxgPartPlaneFromPoints(v0, v1, v2);
    t.planes[1] = t.planes[0];
    t.planes[2] = t.planes[0];
    t.planes[3] = t.planes[0];
    t.centroid = (v0 + v1 + v2) * (1.f / 3.f);
    return t;
}

float pxgPartMinProjectTri(PxgPartPlane plane, PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    return min(pxgPartPlaneDistance(plane, v0),
        min(pxgPartPlaneDistance(plane, v1), pxgPartPlaneDistance(plane, v2)));
}

// The triangle overload of `satIntersect` never uses its `TDoCross` parameter:
// it only projects the four planes of `tet0` onto the triangle.
float pxgPartSatIntersectTriangle(PxgPartTetrahedron tet0, PxgVec3 v0, PxgVec3 v1, PxgVec3 v2,
    float tolerance)
{
    const PxgPartPlane plane = pxgPartPlaneFromPoints(v0, v1, v2);

    float sep = pxgPartMinProjectTri(plane, v0, v1, v2);
    if (sep > tolerance)
        return sep;

    sep = max(sep, pxgPartMinProjectTri(tet0.planes[0], v0, v1, v2));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTri(tet0.planes[1], v0, v1, v2));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTri(tet0.planes[2], v0, v1, v2));
    if (sep > tolerance)
        return sep;
    sep = max(sep, pxgPartMinProjectTri(tet0.planes[3], v0, v1, v2));
    if (sep > tolerance)
        return sep;

    return sep;
}

struct PxgPartTriangleLeafBoundMinMaxTraverser : PxgPartBv32Traverser
{
    float4* meshVerts;
    uint4* meshVertsIndices;
    PxgBV32DataPacked* bv32PackedNodes;

    PxgPartTetrahedron mTet;
    PxgVec3 tMin;
    float mBestDistance;
    PxgVec3 tMax;
    float mContactDistance;
    uint mPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex != 0xFFFFFFFFu)
        {
            const uint4 triIdx = meshVertsIndices[primitiveIndex];

            const PxgVec3 v0 = pxgFloat4ToVec3(meshVerts[triIdx.x]);
            const PxgVec3 v1 = pxgFloat4ToVec3(meshVerts[triIdx.y]);
            const PxgVec3 v2 = pxgFloat4ToVec3(meshVerts[triIdx.z]);

            const PxgPartPlane triPlane = pxgPartPlaneFromPoints(v0, v1, v2);

            if (pxgPartPlaneDistance(triPlane, mTet.centroid) >= 0.f)
            {
                // This version of intersectTets is fully accurate.
                const float separation = pxgPartSatIntersectTriangle(mTet, v0, v1, v2,
                    min(mBestDistance, mContactDistance));

                if (separation < mBestDistance)
                {
                    mBestDistance = separation;
                    mPrimIndex = primitiveIndex;
                }
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgVec3 displacement;
            if (mn.x > tMax.x)
                displacement.x = mn.x - tMax.x;
            else if (mx.x < tMin.x)
                displacement.x = mx.x - tMin.x;
            else
                displacement.x = 0.f;

            if (mn.y > tMax.y)
                displacement.y = mn.y - tMax.y;
            else if (mx.y < tMin.y)
                displacement.y = mx.y - tMin.y;
            else
                displacement.y = 0.f;

            if (mn.z > tMax.z)
                displacement.z = mn.z - tMax.z;
            else if (mx.z < tMin.z)
                displacement.z = mx.z - tMin.z;
            else
                displacement.z = 0.f;

            return pxgMagnitudeSquared(displacement) < mContactDistance * mContactDistance;
        }
        else
            return false;
    }
};

void pxgPartWriteMidphasePairs(inout PxgPartTriangleLeafBoundMinMaxTraverser op, uint cmIdx,
    uint tetrahedronIdx, float contactDist, uint stackSize, uint4* tStackPtr,
    uint* midphasePairsNum, uint3 groupThreadId)
{
    const uint MaxContacts = 4u;

    const uint mask = pxgBallot(op.mBestDistance < contactDist);

    const uint count = min(countbits(mask), MaxContacts);

    if (count != 0u)
    {
        uint index = 0u;
        if (groupThreadId.x == 0u)
            index = pxgAtomicAddU32(midphasePairsNum, count);

        index = pxgShfl(index, 0u);

        float bestSep = -1.f;
        for (uint i = 0u; i < count && bestSep < contactDist; i++)
        {
            const uint winnerLane = uint(pxgMinIndex(op.mBestDistance, PXG_FULL_MASK, bestSep));

            if (groupThreadId.x == winnerLane)
            {
                if (op.mBestDistance < contactDist)
                {
                    if ((index + i) < stackSize)
                        tStackPtr[index + i] = uint4(cmIdx, tetrahedronIdx, op.mPrimIndex, 0u);
                    op.mBestDistance = PXG_MAX_REAL;
                }
            }
        }
    }
}

#if !PXG_WGSL
void pxgPartSbSbMidphaseCore(float tolerenceLength, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgBounds3* bounds, float* contactDistance,
    PxgShape* gpuShapes, PxgSoftBody* softbodies, PxgPartSoftBodyContactWriter writer,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    // We do bidirectional collision (A to B and B to A). This is to ensure we don't
    // miss contacts when we have a soft body with an insufficiently tessellated
    // tetrahedron mesh.
    const bool flip = groupId.z != 0u;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

    PxgShape shape0;
    PxgShape shape1;
    pxgShapeReadWarp(shape0, gpuShapes + (flip ? npWorkItem.shapeRef1 : npWorkItem.shapeRef0));
    pxgShapeReadWarp(shape1, gpuShapes + (flip ? npWorkItem.shapeRef0 : npWorkItem.shapeRef1));

    const PxgSoftBody softbody0 = softbodies[shape0.particleOrSoftbodyId];
    const PxgSoftBody softbody1 = softbodies[shape1.particleOrSoftbodyId];

    uint8_t* tetmeshGeomPtr = (uint8_t*)softbody1.mTetMeshData;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

    const float contactDist = contactDistance[npWorkItem.transformCacheRef0] +
        contactDistance[npWorkItem.transformCacheRef1];

    const uint nbVerts = softbody0.mNumVerts;

    const uint NbWarps = groupDim.y * gridBlocks;

    uint* vertToSurfaceTetRemap0 = softbody0.mSurfaceVertToTetRemap;
    float4* tetVerts = softbody0.mPosition_InvMass;

    uint8_t* surfaceVertsHint = softbody0.mSurfaceVertsHint;

    uint8_t* surfaceTetHint1 = softbody1.mTetMeshSurfaceHint;

    PxgNonRigidFilterPair* pairs = softbody0.mFilteringPairs;
    const uint nbFilterPairs = softbody0.mNumFilterPairs;

    const uint numIterations = (nbVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint vertIdx = globalWarpIdx + it * NbWarps;
        const bool active = vertIdx < nbVerts;

        PxgPartSbSbTraverser t;
        t.meshVerts = softbody1.mPosition_InvMass;
        t.meshVertsIndices = softbody1.mTetIndices;
        t.bv32PackedNodes = bv32PackedNodes;
        t.softbodyId0 = shape0.particleOrSoftbodyId;
        t.softbodyId1 = shape1.particleOrSoftbodyId;
        t.point = pxgVec3(0.f, 0.f, 0.f);
        t.vertIdx = vertIdx;
        t.distance = contactDist;
        t.vertToSurfaceTetRemap0 = (uint*)vertToSurfaceTetRemap0;
        t.surfaceTetHint1 = (uint8_t*)surfaceTetHint1;
        t.writer = writer;
        t.pairs = pairs;
        t.nbPairs = nbFilterPairs;
        t.numTets = softbody1.mNumTets;
        t.bestDist = PXG_MAX_REAL;
        t.bestClosestP = pxgVec3(0.f, 0.f, 0.f);
        t.bestNormal = pxgVec3(0.f, 0.f, 0.f);
        t.bestPrimIndex = 0u;

        bool run = active;
        if (active)
        {
            // Avoid generating contacts if the tetrahedron isn't a surface vert.
            const uint8_t hint = surfaceVertsHint[vertIdx];
            run = hint != 0u;

            if (run)
            {
                const float4 vertf = tetVerts[vertIdx];
                t.point = pxgVec3(vertf.x, vertf.y, vertf.z);

                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(shape0.particleOrSoftbodyId,
                    vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(shape1.particleOrSoftbodyId,
                    PXG_PART_MAX_NB_DEFORMABLE_VOLUME_TET);
                // If we found the tetrahedron index in the filtering list, we don't need
                // to generate contacts between the rigid body and the tetrahedron.
                run = !pxgPartFindNonRigid(pairs, nbFilterPairs, softBodyMask0, softBodyMask1);
            }
        }

        pxgPartBv32TreeTraversal<PxgPartSbSbTraverser>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, t);

        if (run)
            t.finalizeFullWarp(groupThreadId.x);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_sbMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgPartSoftBodyContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartSbSbMidphaseCore(tolerenceLength, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, softbodies, writer, groupThreadId, groupId, groupDim, gridBlocks);
}
#endif

#if !PXG_WGSL
void pxgPartSbSelfCollisionMidphaseCore(uint* activeSoftbodies, float* contactDistance,
    PxgSoftBody* softbodies, PxgPartSoftBodyContactWriter writer, uint3 groupThreadId,
    uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint softbodyId = activeSoftbodies[cmIdx];

    const PxgSoftBody softbody = softbodies[softbodyId];

    if ((uint(softbody.mBodyFlags) & PXG_PART_DEFORMABLE_DISABLE_SELF_COLLISION) != 0u ||
        (uint(softbody.mBodyFlags) & PXG_PART_DEFORMABLE_KINEMATIC) != 0u)
        return;

    const uint numVerts = softbody.mNumVerts;

    const float selfCollisionDistance = softbody.mSelfCollisionFilterDistance;
    const float selfCollisionStressTolerance = softbody.mSelfCollisionStressTolerance;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    uint8_t* tetmeshGeomPtr = (uint8_t*)softbody.mTetMeshData;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

    const uint elementInd = softbody.mElementIndex;

    const float contactDist = contactDistance[elementInd] * 2.f;

    const uint NbWarps = groupDim.y * gridBlocks;

    float4* tetVerts = softbody.mPosition_InvMass;

    uint8_t* surfaceVertsHint = softbody.mSurfaceVertsHint;
    uint* vertToSurfaceTetRemap = softbody.mSurfaceVertToTetRemap;
    float4* restTetVerts = softbody.mRestPosition;
    float* tetraStresses = softbody.mTetraStressCoefficient;

    PxgNonRigidFilterPair* pairs = softbody.mFilteringPairs;
    const uint nbFilterPairs = softbody.mNumFilterPairs;

    uint8_t* surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint numIterations = (numVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint vertIdx = globalWarpIdx + it * NbWarps;
        const bool active = vertIdx < numVerts;

        PxgPartSbTraverser t;
        t.meshVerts = softbody.mPosition_InvMass;
        t.meshVertsIndices = softbody.mTetIndices;
        t.bv32PackedNodes = bv32PackedNodes;
        t.softbodyId = softbodyId;
        t.point = pxgVec3(0.f, 0.f, 0.f);
        t.restP = pxgVec3(0.f, 0.f, 0.f);
        t.vertIdx = vertIdx;
        t.distance = contactDist;
        t.vertToSuraceTetRemap = (uint*)vertToSurfaceTetRemap;
        t.surfaceTetHint = (uint8_t*)surfaceHint;
        t.restTetVerts = (float4*)restTetVerts;
        t.writer = writer;
        t.tetraStresses = (float*)tetraStresses;
        t.filterDistanceSq = selfCollisionDistance * selfCollisionDistance;
        t.selfCollisionStressTolerance = selfCollisionStressTolerance;
        t.pairs = pairs;
        t.nbPairs = nbFilterPairs;
        t.numTets = softbody.mNumTets;
        t.bestDist = PXG_MAX_REAL;
        t.bestClosestP = pxgVec3(0.f, 0.f, 0.f);
        t.bestNormal = pxgVec3(0.f, 0.f, 0.f);
        t.bestPrimIndex = 0u;

        bool run = active;
        if (active)
        {
            // Avoid generating contacts if the tetrahedron isn't a surface tetrahedron.
            const uint8_t hint = surfaceVertsHint[vertIdx];
            run = hint != 0u;

            if (run)
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId,
                    PXG_PART_MAX_NB_DEFORMABLE_VOLUME_TET);
                // If we found the tetrahedron index in the filtering list, we don't need
                // to generate contacts between the rigid body and the tetrahedron.
                run = !pxgPartFindNonRigid(pairs, nbFilterPairs, softBodyMask0, softBodyMask1);

                if (run)
                {
                    const float4 vertf = tetVerts[vertIdx];
                    const float4 restf = restTetVerts[vertIdx];
                    t.point = pxgVec3(vertf.x, vertf.y, vertf.z);
                    t.restP = pxgVec3(restf.x, restf.y, restf.z);
                }
            }
        }

        pxgPartBv32TreeTraversal<PxgPartSbTraverser>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, t);

        if (run)
            t.finalizeFullWarp(groupThreadId.x);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_selfCollisionMidphaseGeneratePairsLaunch(
    uint* activeSoftbodies,
    float* contactDistance,
    PxgSoftBody* softbodies,
    PxgPartSoftBodyContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartSbSelfCollisionMidphaseCore(activeSoftbodies, contactDistance, softbodies, writer,
        groupThreadId, groupId, groupDim, gridBlocks);
}
#endif

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_sdfMeshMidphaseGeneratePairsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_sdfMeshMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    float* restDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgNodeIndex* shapeToRigidRemapTable,
    PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs,
    PxgPartFEMContactWriter writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.x;

    PxgShape softbodyShape;
    PxgShape trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    PxsCachedTransform trimeshTransformCache;
    pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

    const PxgNodeIndex rigidId = shapeToRigidRemapTable[trimeshCacheRef];

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const PxgSoftBody softbody = softbodies[softbodyShape.particleOrSoftbodyId];

    PxgTriangleMesh triangleMesh;
    pxgPartReadTriangleMesh(trimeshShape, triangleMesh);

    const PxgPartSparseSDFTexture sdfTexture = pxgPartSdfTextureInitialize(triangleMesh);

    const float worldContactDist = contactDistance[softbodyCacheRef] + contactDistance[trimeshCacheRef];
    // Use the smallest meshScale component to transform worldContactDist to the mesh space.
    const float cullScale = worldContactDist / min(min(abs(trimeshScale.scale.x),
        abs(trimeshScale.scale.y)), abs(trimeshScale.scale.z));

    const float restDist = restDistance[cmIdx];

    const uint nbTets = softbody.mNumTets;

    const PxgTransform softbodyToTrimeshTransform = pxgPartTransformInverse(trimeshToWorld);

    uint4* tetIndices = softbody.mTetIndices;
    float4* tetVerts = softbody.mPosition_InvMass;

    uint i = 0u;
    while (i < nbTets)
    {
        const uint nbFoundTets = pxgPartFindInterestingTets(nbTets, (uint4*)tetIndices,
            (float4*)tetVerts, trimeshShape.scale, cullScale, sdfTexture, softbodyToTrimeshTransform,
            i, groupDim.x / PXG_WARP_SIZE, groupThreadId, groupDim);

        const uint ind = groupThreadId.x < nbFoundTets
            ? pxgPartTriangleIndicesS[groupThreadId.x] : nbTets;

        float sep = 0.f;
        PxgVec3 contactDir = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 contactPos = pxgVec3(0.f, 0.f, 0.f);
        bool candidateContact = false;
        uint pairId1 = 0u;

        if (ind < nbTets)
        {
            const uint4 tet = tetIndices[ind];
            const PxgVec3 v0 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(tetVerts[tet.x])), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v1 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(tetVerts[tet.y])), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v2 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(tetVerts[tet.z])), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v3 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(tetVerts[tet.w])), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);

            sep = pxgPartDoTetrahedronSDFCollision(sdfTexture, v0, v1, v2, v3, contactPos,
                contactDir, cullScale);

            if (sep < cullScale)
            {
                contactDir = pxgVertex2ShapeNormalVector(contactDir, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);
                float m = pxgMagnitudeSquared(contactDir);

                if (m > 0.0f)
                {
                    m = 1.0f / sqrt(m);
                    sep = sep * m;
                    contactDir = contactDir * m;
                }

                candidateContact = sep < worldContactDist;

                if (candidateContact)
                {
                    contactPos = pxgTransformPoint(trimeshToWorld,
                        pxgVertex2Shape(contactPos, trimeshShape.scale.scale,
                            trimeshShape.scale.rotation));

                    contactDir = pxgQuatRotate(trimeshToWorld.q, contactDir);

                    pairId1 = pxgPartEncodeSoftBodyIndex(softbodyShape.particleOrSoftbodyId, ind);
                    // If we found the tetrahedron index in the attachment list, we don't
                    // need to generate contacts between the rigid body and the tetrahedron.
                    if (pxgPartFindRigid(filterPairs, nbFilterPairs, rigidId.mInd, pairId1))
                        candidateContact = false;
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusive(candidateContact,
            writer.totalContactCount, groupDim.x / PXG_WARP_SIZE, groupThreadId.x);

        if (candidateContact)
        {
            const uint64_t pairId0 = rigidId.mInd;

            pxgPartWriteFemContactNoBarycentric(writer, contactIndex,
                float4(contactPos.x, contactPos.y, contactPos.z, restDist),
                float4(contactDir.x, contactDir.y, contactDir.z, sep), pairId0, pairId1,
                rigidId.mInd);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_meshMidphaseGeneratePairsLaunch

#if !PXG_WGSL
void pxgPartSbMeshMidphaseCore(float toleranceLength, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgBounds3* bounds, float* contactDistance,
    PxgShape* gpuShapes, PxgSoftBody* softbodies, uint stackSizeBytes, uint8_t* stackPtr,
    uint* midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShape softbodyShape;
    PxgShape trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    PxsCachedTransform trimeshTransformCache;
    pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const PxgSoftBody softbody = softbodies[softbodyShape.particleOrSoftbodyId];

    uint8_t* triGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;
    PxgBV32DataPacked* bv32PackedNodes;
    float4* meshVerts;
    uint4* meshVertsIndices;
    pxgReadTriangleMesh2(triGeomPtr, bv32PackedNodes, meshVerts, meshVertsIndices);

    const float worldContactDist = contactDistance[softbodyCacheRef] + contactDistance[trimeshCacheRef];
    // Use the smallest meshScale component to transform worldContactDist to the mesh space.
    const float contactDist = worldContactDist / min(min(abs(trimeshScale.scale.x),
        abs(trimeshScale.scale.y)), abs(trimeshScale.scale.z));

    const uint nbTets = softbody.mNumTets;

    const uint NbWarps = groupDim.y * gridBlocks;

    uint4* tetIndices = softbody.mTetIndices;
    float4* tetVerts = softbody.mPosition_InvMass;
    uint8_t* surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbTets + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint tetrahedronIdx = globalWarpIdx + it * NbWarps;
        const bool active = tetrahedronIdx < nbTets;

        PxgPartTriangleLeafBoundMinMaxTraverser op;
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;
        op.bv32PackedNodes = bv32PackedNodes;
        op.mTet = pxgPartTetrahedronFromVerts(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.mPrimIndex = 0xffffffffu;

        bool run = active;
        if (active)
        {
            // Avoid generating contacts if the tetrahedron isn't a surface tetrahedron.
            const uint8_t hint = surfaceHint[tetrahedronIdx];
            run = hint != 0u;

            if (run)
            {
                const uint4 tetIdx = tetIndices[tetrahedronIdx];

                const PxgVec3 worldV0 = pxgFloat4ToVec3(tetVerts[tetIdx.x]);
                const PxgVec3 worldV1 = pxgFloat4ToVec3(tetVerts[tetIdx.y]);
                const PxgVec3 worldV2 = pxgFloat4ToVec3(tetVerts[tetIdx.z]);
                const PxgVec3 worldV3 = pxgFloat4ToVec3(tetVerts[tetIdx.w]);

                // Transform those points to triangle vertex space.
                const PxgVec3 v0 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV0 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v1 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV1 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v2 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV2 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v3 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV3 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);

                PxgBounds3 tetBoundInTrimeshVertexSpace;
                PxgPartTetrahedron tet;
                run = pxgPartComputeTetBoundWithTetrahedron(v0, v1, v2, v3,
                    tetBoundInTrimeshVertexSpace, tet);

                op.tMin = tetBoundInTrimeshVertexSpace.minimum;
                op.tMax = tetBoundInTrimeshVertexSpace.maximum;
                op.mTet = tet;
            }
        }

        pxgPartBv32TreeTraversal<PxgPartTriangleLeafBoundMinMaxTraverser>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, op);

        pxgPartWriteMidphasePairs(op, cmIdx, tetrahedronIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_meshMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartSbMeshMidphaseCore(tolerenceLength, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, softbodies, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId, groupId,
        groupDim, gridBlocks);
}
#endif

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_clothMidphaseGeneratePairsLaunch

#if !PXG_WGSL
void pxgPartSbClothMidphaseCore(float toleranceLength, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgBounds3* bounds, float* contactDistance,
    PxgShape* gpuShapes, PxgSoftBody* softbodies, PxgFEMCloth* clothes, uint stackSizeBytes,
    uint8_t* stackPtr, uint* midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShape softbodyShape;
    PxgShape clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    PxsCachedTransform clothTransformCache;
    pxgCachedTransformReadWarp(clothTransformCache, transformCache + clothCacheRef);

    const PxgTransform clothToWorld = clothTransformCache.transform;

    const PxgSoftBody softbody = softbodies[softbodyShape.particleOrSoftbodyId];
    const PxgFEMCloth cloth = clothes[clothShape.particleOrSoftbodyId];

    uint8_t* triGeomPtr = (uint8_t*)cloth.mTriMeshData;
    triGeomPtr = triGeomPtr + 16u;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(triGeomPtr);

    float4* meshVerts = cloth.mPosition_InvMass;
    uint4* meshVertsIndices = cloth.mTriangleVertexIndices;

    const float contactDist = contactDistance[softbodyCacheRef] + contactDistance[clothCacheRef];

    const uint nbTets = softbody.mNumTets;

    const uint NbWarps = groupDim.y * gridBlocks;

    uint4* tetIndices = softbody.mTetIndices;
    float4* tetVerts = softbody.mPosition_InvMass;
    uint8_t* surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbTets + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint tetrahedronIdx = globalWarpIdx + it * NbWarps;
        const bool active = tetrahedronIdx < nbTets;

        PxgPartTriangleLeafBoundMinMaxTraverser op;
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;
        op.bv32PackedNodes = bv32PackedNodes;
        op.mTet = pxgPartTetrahedronFromVerts(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.mPrimIndex = 0xffffffffu;

        bool run = active;
        if (active)
        {
            // Avoid generating contacts if the tetrahedron isn't a surface tetrahedron.
            const uint8_t hint = surfaceHint[tetrahedronIdx];
            run = hint != 0u;

            if (run)
            {
                const uint4 tetIdx = tetIndices[tetrahedronIdx];

                const PxgVec3 worldV0 = pxgFloat4ToVec3(tetVerts[tetIdx.x]);
                const PxgVec3 worldV1 = pxgFloat4ToVec3(tetVerts[tetIdx.y]);
                const PxgVec3 worldV2 = pxgFloat4ToVec3(tetVerts[tetIdx.z]);
                const PxgVec3 worldV3 = pxgFloat4ToVec3(tetVerts[tetIdx.w]);

                // Transform those points to triangle vertex space.
                const PxgVec3 v0 = pxgQuatRotateInv(clothToWorld.q, worldV0 - clothToWorld.p);
                const PxgVec3 v1 = pxgQuatRotateInv(clothToWorld.q, worldV1 - clothToWorld.p);
                const PxgVec3 v2 = pxgQuatRotateInv(clothToWorld.q, worldV2 - clothToWorld.p);
                const PxgVec3 v3 = pxgQuatRotateInv(clothToWorld.q, worldV3 - clothToWorld.p);

                PxgBounds3 tetBoundInTrimeshVertexSpace;
                PxgPartTetrahedron tet;
                run = pxgPartComputeTetBoundWithTetrahedron(v0, v1, v2, v3,
                    tetBoundInTrimeshVertexSpace, tet);

                op.tMin = tetBoundInTrimeshVertexSpace.minimum;
                op.tMax = tetBoundInTrimeshVertexSpace.maximum;
                op.mTet = tet;
            }
        }

        pxgPartBv32TreeTraversal<PxgPartTriangleLeafBoundMinMaxTraverser>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, op);

        pxgPartWriteMidphasePairs(op, cmIdx, tetrahedronIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_clothMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgFEMCloth* clothes,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartSbClothMidphaseCore(tolerenceLength, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, softbodies, clothes, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId,
        groupId, groupDim, gridBlocks);
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI midphase traversal framework.
//
// `pxgPartBv32TreeTraversal` walks a `PxgBV32DataPacked` tree through device
// pointers; WGSL has none, so the WGSL variant takes the tree as a 32-bit
// arena byte offset and loads each node with `pxgArenaLdBV32DataPacked`. The
// per-warp stack (`pxgPartBv32NodeStack`) and the active mask
// (`pxgPartBv32WarpActive`) are plain groupshared arrays and are shared.

// PxgSoftBodyContactWriter (56 B) in host layout.
struct PxgPartSoftBodyContactWriterWgsl
{
    uint outPoint;
    uint outPointHi;
    uint outNormalPen;
    uint outNormalPenHi;
    uint outBarycentric0;
    uint outBarycentric0Hi;
    uint outBarycentric1;
    uint outBarycentric1Hi;
    uint outContactInfo;
    uint outContactInfoHi;
    uint totalContactCount;
    uint totalContactCountHi;
    uint maxContacts;
    uint pad0;
};

void pxgPartWriteSoftBodyContactWgsl(PxgPartSoftBodyContactWriterWgsl writer, uint index,
    float4 contact, float4 normalPen, float4 barycentric0, float4 barycentric1, uint pairId0,
    uint pairId1)
{
    if (index >= writer.maxContacts)
        return;

    pxgArenaStFloat4(writer.outPoint + index * 16u, contact);
    pxgArenaStFloat4(writer.outNormalPen + index * 16u, normalPen);
    pxgArenaStFloat4(writer.outBarycentric0 + index * 16u, barycentric0);
    pxgArenaStFloat4(writer.outBarycentric1 + index * 16u, barycentric1);

    pxgArenaSetU(writer.outContactInfo + index * 16u, pairId0);
    pxgArenaSetU(writer.outContactInfo + index * 16u + 4u, 0u);
    pxgArenaSetU(writer.outContactInfo + index * 16u + 8u, pairId1);
}

// PxgFEMContactWriter (80 B) in host layout.
struct PxgPartFEMContactWriterWgsl
{
    uint outPoint;
    uint outPointHi;
    uint outNormalPen;
    uint outNormalPenHi;
    uint outBarycentric;
    uint outBarycentricHi;
    uint outContactInfo;
    uint outContactInfoHi;
    uint totalContactCount;
    uint totalContactCountHi;
    uint contactByX;
    uint contactByXHi;
    uint tempContactByX;
    uint tempContactByXHi;
    uint contactIndexSortedByX;
    uint contactIndexSortedByXHi;
    uint contactSortedByX;
    uint contactSortedByXHi;
    uint maxNumContacts;
    uint pad0;
};

void pxgPartWriteFemContactNoBarycentricWgsl(PxgPartFEMContactWriterWgsl writer, uint index,
    float4 contact, float4 normalPen, uint pairInd0Lo, uint pairInd0Hi, uint pairInd1,
    uint rigidIdLo, uint rigidIdHi)
{
    if (index >= writer.maxNumContacts)
        return;

    pxgArenaSetU(writer.contactByX + index * 8u, rigidIdLo);
    pxgArenaSetU(writer.contactByX + index * 8u + 4u, rigidIdHi);
    pxgArenaSetU(writer.tempContactByX + index * 4u, rigidIdLo);
    pxgArenaSetU(writer.contactIndexSortedByX + index * 4u, index);

    pxgArenaStFloat4(writer.outPoint + index * 16u, contact);
    pxgArenaStFloat4(writer.outNormalPen + index * 16u, normalPen);
    pxgArenaSetU(writer.outContactInfo + index * 16u, pairInd0Lo);
    pxgArenaSetU(writer.outContactInfo + index * 16u + 4u, pairInd0Hi);
    pxgArenaSetU(writer.outContactInfo + index * 16u + 8u, pairInd1);
}

// PxgParticleContactWriter (72 B) in host layout.
struct PxgParticleContactWriterWgsl
{
    uint particleContacts;
    uint particleContactsHi;
    uint numTotalContacts;
    uint numTotalContactsHi;
    uint contactSortedByParticle;
    uint contactSortedByParticleHi;
    uint tempContactByParticle;
    uint tempContactByParticleHi;
    uint contactIndexSortedByParticle;
    uint contactIndexSortedByParticleHi;
    uint contactByRigid;
    uint contactByRigidHi;
    uint tempContactByRigid;
    uint tempContactByRigidHi;
    uint contactIndexSortedByRigid;
    uint contactIndexSortedByRigidHi;
    uint maxContacts;
    uint pad0;
};

void pxgPartWriteParticleContactWgsl(PxgParticleContactWriterWgsl writer, uint index,
    PxgVec4 normalPen, uint compressedLo, uint compressedHi, uint rigidIdLo, uint rigidIdHi)
{
    if (index < writer.maxContacts)
    {
        pxgArenaSetU(writer.contactByRigid + index * 8u, rigidIdLo);
        pxgArenaSetU(writer.contactByRigid + index * 8u + 4u, rigidIdHi);
        pxgArenaSetU(writer.tempContactByRigid + index * 4u, rigidIdLo);
        pxgArenaSetU(writer.contactIndexSortedByRigid + index * 4u, index);

        pxgArenaSetU(writer.contactSortedByParticle + index * 8u, compressedLo);
        pxgArenaSetU(writer.contactSortedByParticle + index * 8u + 4u, compressedHi);
        pxgArenaSetU(writer.tempContactByParticle + index * 4u, compressedLo);
        pxgArenaSetU(writer.contactIndexSortedByParticle + index * 4u, index);

        const uint contact = writer.particleContacts + index * 32u;
        pxgArenaSetF(contact + 0u, normalPen.x);
        pxgArenaSetF(contact + 4u, normalPen.y);
        pxgArenaSetF(contact + 8u, normalPen.z);
        pxgArenaSetF(contact + 12u, normalPen.w);
        pxgArenaSetU(contact + 16u, rigidIdLo);
        pxgArenaSetU(contact + 20u, rigidIdHi);
        pxgArenaSetU(contact + 24u, compressedLo);
        pxgArenaSetU(contact + 28u, compressedHi);
    }
}

// deformableElementFilter.cuh: binary search over the sorted non-rigid filter
// pairs, arena form.
bool pxgPartFindNonRigidWgsl(uint pairs, uint nbPairs, uint compressedId0, uint compressedId1)
{
    uint l = 0u;
    uint r = nbPairs;
    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const uint p0Lo = pxgArenaU(pairs + mid * 16u + 0u);
        const uint p0Hi = pxgArenaU(pairs + mid * 16u + 4u);
        const uint p1 = pxgArenaU(pairs + mid * 16u + 8u);
        const uint p2 = pxgArenaU(pairs + mid * 16u + 12u);

        int cmp = 0;
        if (p0Hi != 0u)
            cmp = 1;
        else if (p0Lo < compressedId0)
            cmp = -1;
        else if (p0Lo > compressedId0)
            cmp = 1;
        else if (p1 < compressedId1)
            cmp = -1;
        else if (p1 > compressedId1)
            cmp = 1;
        else if (p2 > 0u)
            cmp = 1;

        if (cmp == 0 || (p0Hi == 0u && p0Lo == compressedId0 && p1 == compressedId1))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

// bv32Traversal.cuh: generic traversal over arena offsets.
void pxgPartBv32TreeTraversalWgsl<T : PxgPartBv32Traverser>(uint bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        const uint nodeOff = bv32PackedNodes + (currentNodeIndex >> 6) * 1168u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1) & 31u;
            const uint leafData = pxgBv32LdDataWgsl(nodeOff, leafOffset);
            const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
            const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            callback.intersectPrimitiveFullWarp(primitiveIdx, idxInWarp);
        }
        else
        {
            const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);

            PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
            const bool hasBox = idxInWarp < nbChildren;
            if (hasBox)
            {
                mn = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
                mx = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
            }

            const bool intersect = callback.intersectBoxFullWarp(hasBox, mn, mx);

            uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1) | 1u;

            bool isValidNode = false;
            if (idxInWarp < nbChildren)
            {
                isValidNode = intersect;

                if (isValidNode)
                {
                    const uint childData = pxgBv32LdDataWgsl(nodeOff, idxInWarp);
                    if (pxgBv32DataIsLeaf(childData) == 0u)
                        currentIndex = pxgBv32DataGetChildOffset(childData) << 6;
                }
            }

            const uint resultWarp = pxgBallot(isValidNode);
            const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
            const uint validCount = countbits(resultWarp);

            if (isValidNode)
                pxgPartBv32NodeStack[stackBase + nbStack + offset] = int(currentIndex);

            nbStack += validCount;

            pushed = validCount > 0u;
            pushLane = uint(firstbithigh(resultWarp));
            pushedValue = currentIndex;
        }

        const uint shuffled = pxgShfl(pushedValue, pushLane);
        const uint stacked =
            uint(pxgPartBv32NodeStack[stackBase + (nbStack > 0u ? nbStack - 1u : 0u)]);

        if (nbStack > 0u)
        {
            currentNodeIndex = pushed ? shuffled : stacked;
            nbStack -= 1u;
        }
        else
        {
            haveNode = false;
        }
    }
}

// Copies `stackItemToPush` into `stackPtr` at the next warp-wide free slot.
void pxgPartPushOntoStackFullWarpWgsl(bool threadPushesElement, uint atomicCounter, uint stackPtr,
    uint stackSize, uint4 stackItemToPush)
{
    const uint idxInWarp = pxgLaneIndex();

    const uint resultWarp = pxgBallot(threadPushesElement);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgArenaAtomicAddU(atomicCounter, validCount);

    const uint stackIndex = pxgShfl(startIndex, 0u) + offset;

    if (threadPushesElement && (stackIndex < stackSize))
        pxgArenaStUint4(stackPtr + stackIndex * 16u, stackItemToPush);
}

// ---------------------------------------------------------------------------
// SbMeshTreeTraverser (soft body self collision), arena form.

struct PxgPartSbTraverserWgsl : PxgPartBv32Traverser
{
    uint meshVerts;
    uint meshVertsIndices;
    uint bv32PackedNodes;

    uint softbodyId;
    PxgVec3 point;
    PxgVec3 restP;
    uint vertIdx;
    float distance;
    uint vertToSuraceTetRemap;
    uint surfaceTetHint;
    uint restTetVerts;
    PxgPartSoftBodyContactWriterWgsl writer;

    uint tetraStresses;
    float filterDistanceSq;
    float selfCollisionStressTolerance;
    uint pairs;
    uint nbPairs;
    uint numTets;

    float bestDist;
    PxgVec3 bestClosestP;
    PxgVec3 bestNormal;
    uint bestPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex < numTets)
        {
            bool bHasCollision = false;
            bool inside = false;

            float dist = PXG_MAX_REAL;
            PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

            const uint4 tetIdx1 = pxgArenaLdUint4(meshVertsIndices + primitiveIndex * 16u);

            const uint hint = pxgArenaLdU8(surfaceTetHint + primitiveIndex);

            if (hint != 0u && (!((tetIdx1.x == vertIdx) || (tetIdx1.y == vertIdx) ||
                (tetIdx1.z == vertIdx) || (tetIdx1.w == vertIdx))))
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId, primitiveIndex);
                const bool filterPairs =
                    pxgPartFindNonRigidWgsl(pairs, nbPairs, softBodyMask0, softBodyMask1);
                if (!filterPairs)
                {
                    PxgVec3 a = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.x * 16u));
                    PxgVec3 b = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.y * 16u));
                    PxgVec3 c = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.z * 16u));
                    PxgVec3 d = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.w * 16u));

                    if (pxgIsValidTet(a, b, c, d))
                    {
                        inside = pxgPartIsPointOutsideOfPlane4(point, a, b, c, d);

                        float sqDist2 = PXG_MAX_REAL;
                        pxgPartClosestPtTetrahedronHint(point, uint8_t(hint), a, b, c, d, normal,
                            closestP, sqDist2);

                        PxgVec3 v = point - closestP;
                        normal = -normal;

                        if (inside)
                        {
                            bHasCollision = true;
                            dist = pxgDot(v, normal);
                        }
                        else if (pxgDot(v, normal) > 0.f)
                        {
                            dist = pxgNormalizeDivide(v);

                            if (pxgDot(normal, v) > 0.707f)
                                normal = v;
                            bHasCollision = dist < distance;
                        }

                        if (bHasCollision)
                        {
                            a = pxgFloat4ToVec3(pxgArenaLdFloat4(restTetVerts + tetIdx1.x * 16u));
                            b = pxgFloat4ToVec3(pxgArenaLdFloat4(restTetVerts + tetIdx1.y * 16u));
                            c = pxgFloat4ToVec3(pxgArenaLdFloat4(restTetVerts + tetIdx1.z * 16u));
                            d = pxgFloat4ToVec3(pxgArenaLdFloat4(restTetVerts + tetIdx1.w * 16u));

                            PxgVec3 newNorm;
                            PxgVec3 newClosestP;
                            float newSqDist = PXG_MAX_REAL;

                            const bool inside2 = pxgPartIsPointOutsideOfPlane4(restP, a, b, c, d);

                            pxgPartClosestPtTetrahedronHint(restP, 0xfu, a, b, c, d, newNorm,
                                newClosestP, newSqDist);

                            bHasCollision = !inside2 && newSqDist > filterDistanceSq;

                            if (bHasCollision)
                            {
                                const float stress =
                                    pxgArenaF(tetraStresses + primitiveIndex * 4u);

                                if (stress > selfCollisionStressTolerance)
                                    bHasCollision = false;
                            }
                        }
                    }
                }
            }

            if (bHasCollision && dist < bestDist)
            {
                bestDist = dist;
                bestNormal = normal;
                bestClosestP = closestP;
                bestPrimIndex = primitiveIndex;
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(mx, point));

            if (pxgMagnitudeSquared(closest - point) < distance * distance)
                return true;

            return false;
        }
        else
            return false;
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp)
    {
        float sep;
        const uint winnerLane = uint(pxgMinIndex(bestDist, PXG_FULL_MASK, sep));

        if (winnerLane == idxInWarp && bestDist < distance)
        {
            const uint index = pxgScratchAtomicAddU(0u, 1u);

            const float pen = bestDist;
            const uint tetrahedronIdx0 = pxgArenaU(vertToSuraceTetRemap + vertIdx * 4u);
            const uint pairId0 = pxgPartEncodeSoftBodyIndex(softbodyId, tetrahedronIdx0);
            const uint pairId1 = pxgPartEncodeSoftBodyIndex(softbodyId, bestPrimIndex);

            pxgPartWriteSoftBodyContactWgsl(writer, index,
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f),
                float4(bestNormal.x, bestNormal.y, bestNormal.z, pen),
                float4(point.x, point.y, point.z, 0.f),
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f), pairId0, pairId1);
        }
    }
};

// ---------------------------------------------------------------------------
// SbSbMeshTreeTraverser (soft body vs soft body), arena form.

struct PxgPartSbSbTraverserWgsl : PxgPartBv32Traverser
{
    uint meshVerts;
    uint meshVertsIndices;
    uint bv32PackedNodes;

    uint softbodyId0;
    uint softbodyId1;
    PxgVec3 point;
    uint vertIdx;
    float distance;
    uint vertToSurfaceTetRemap0;
    uint surfaceTetHint1;
    PxgPartSoftBodyContactWriterWgsl writer;
    uint pairs;
    uint nbPairs;
    uint numTets;

    float bestDist;
    PxgVec3 bestClosestP;
    PxgVec3 bestNormal;
    uint bestPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex < numTets)
        {
            bool bHasCollision = false;
            bool inside = false;

            float dist = PXG_MAX_REAL;
            PxgVec3 closestP = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);

            const uint4 tetIdx1 = pxgArenaLdUint4(meshVertsIndices + primitiveIndex * 16u);

            const uint hint = pxgArenaLdU8(surfaceTetHint1 + primitiveIndex);

            if (hint != 0u)
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId0, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId1, primitiveIndex);

                if (!pxgPartFindNonRigidWgsl(pairs, nbPairs, softBodyMask0, softBodyMask1))
                {
                    const PxgVec3 a = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.x * 16u));
                    const PxgVec3 b = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.y * 16u));
                    const PxgVec3 c = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.z * 16u));
                    const PxgVec3 d = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx1.w * 16u));

                    if (pxgIsValidTet(a, b, c, d))
                    {
                        inside = pxgPartIsPointOutsideOfPlane4(point, a, b, c, d);

                        float sqDist2 = PXG_MAX_REAL;
                        pxgPartClosestPtTetrahedronHint(point, uint8_t(hint), a, b, c, d, normal,
                            closestP, sqDist2);

                        PxgVec3 v = point - closestP;

                        if (inside)
                        {
                            normal = -normal;
                            dist = pxgDot(v, normal);
                            bHasCollision = true;
                        }
                        else if (pxgDot(v, normal) < 0.f)
                        {
                            dist = pxgNormalizeDivide(v);
                            normal = pxgDot(v, normal) < -0.707f ? v : -normal;
                            bHasCollision = dist < distance;
                        }
                    }
                }
            }

            if (bHasCollision && dist < bestDist)
            {
                bestDist = dist;
                bestNormal = normal;
                bestClosestP = closestP;
                bestPrimIndex = primitiveIndex;
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(mx, point));

            if (pxgMagnitudeSquared(closest - point) < distance * distance)
                return true;

            return false;
        }
        else
            return false;
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp)
    {
        float sep;
        const uint winnerLane = uint(pxgMinIndex(bestDist, PXG_FULL_MASK, sep));

        if (winnerLane == idxInWarp && bestDist < distance)
        {
            const uint index = pxgScratchAtomicAddU(0u, 1u);

            const float pen = bestDist;
            const uint tetrahedronIdx0 = pxgArenaU(vertToSurfaceTetRemap0 + vertIdx * 4u);
            const uint pairId0 = pxgPartEncodeSoftBodyIndex(softbodyId0, tetrahedronIdx0);
            const uint pairId1 = pxgPartEncodeSoftBodyIndex(softbodyId1, bestPrimIndex);

            pxgPartWriteSoftBodyContactWgsl(writer, index,
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f),
                float4(bestNormal.x, bestNormal.y, bestNormal.z, pen),
                float4(point.x, point.y, point.z, 0.f),
                float4(bestClosestP.x, bestClosestP.y, bestClosestP.z, 0.f), pairId0, pairId1);
        }
    }
};

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sbSbMidphaseCore, arena form.

void pxgPartSbSbMidphaseCoreWgsl(float tolerenceLength, uint cmInputs, uint transformCache,
    uint bounds, uint contactDistance, uint gpuShapes, uint softbodies,
    PxgPartSoftBodyContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const bool flip = groupId.z != 0u;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    const PxgContactManagerInputWgsl npWorkItem =
        pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

    const PxgShapeWgsl shape0 =
        pxgArenaLdShapeWgsl(gpuShapes + (flip ? npWorkItem.shapeRef1 : npWorkItem.shapeRef0) * 48u);
    const PxgShapeWgsl shape1 =
        pxgArenaLdShapeWgsl(gpuShapes + (flip ? npWorkItem.shapeRef0 : npWorkItem.shapeRef1) * 48u);

    const PxgSoftBodyWgsl softbody0 =
        pxgArenaLdSoftBodyWgsl(softbodies + shape0.particleOrSoftbodyId * 432u);
    const PxgSoftBodyWgsl softbody1 =
        pxgArenaLdSoftBodyWgsl(softbodies + shape1.particleOrSoftbodyId * 432u);

    const uint bv32PackedNodes = softbody1.mTetMeshDataLo + 16u;

    const float contactDist = pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);

    const uint NbWarps = groupDim.y * gridBlocks;

    const uint vertToSurfaceTetRemap0 = softbody0.mSurfaceVertToTetRemap;
    const uint tetVerts = softbody0.mPosition_InvMass;

    const uint surfaceVertsHint = softbody0.mSurfaceVertsHint;

    const uint surfaceTetHint1 = softbody1.mTetMeshSurfaceHint;

    const uint pairs = softbody0.mFilteringPairs;
    const uint nbFilterPairs = softbody0.mNumFilterPairs;

    const uint numVerts = softbody0.mNumVerts;

    const uint numIterations = (numVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint vertIdx = globalWarpIdx + it * NbWarps;
        const bool active = vertIdx < numVerts;

        PxgPartSbSbTraverserWgsl t;
        t.meshVerts = softbody1.mPosition_InvMass;
        t.meshVertsIndices = softbody1.mTetIndices;
        t.bv32PackedNodes = bv32PackedNodes;
        t.softbodyId0 = shape0.particleOrSoftbodyId;
        t.softbodyId1 = shape1.particleOrSoftbodyId;
        t.point = pxgVec3(0.f, 0.f, 0.f);
        t.vertIdx = vertIdx;
        t.distance = contactDist;
        t.vertToSurfaceTetRemap0 = vertToSurfaceTetRemap0;
        t.surfaceTetHint1 = surfaceTetHint1;
        t.writer = writer;
        t.pairs = pairs;
        t.nbPairs = nbFilterPairs;
        t.numTets = softbody1.mNumTets;
        t.bestDist = PXG_MAX_REAL;
        t.bestClosestP = pxgVec3(0.f, 0.f, 0.f);
        t.bestNormal = pxgVec3(0.f, 0.f, 0.f);
        t.bestPrimIndex = 0u;

        bool run = active;
        if (active)
        {
            const uint hint = pxgArenaLdU8(surfaceVertsHint + vertIdx);
            run = hint != 0u;

            if (run)
            {
                const float4 vertf = pxgArenaLdFloat4(tetVerts + vertIdx * 16u);
                t.point = pxgVec3(vertf.x, vertf.y, vertf.z);

                const uint softBodyMask0 =
                    pxgPartEncodeSoftBodyIndex(shape0.particleOrSoftbodyId, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(shape1.particleOrSoftbodyId,
                    PXG_PART_MAX_NB_DEFORMABLE_VOLUME_TET);
                run = !pxgPartFindNonRigidWgsl(pairs, nbFilterPairs, softBodyMask0, softBodyMask1);
            }
        }

        pxgPartBv32TreeTraversalWgsl<PxgPartSbSbTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, t);

        if (run)
            t.finalizeFullWarp(groupThreadId.x);
    }
}

void sb_sbMidphaseGeneratePairsLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, PxgPartSoftBodyContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgPartSbSbMidphaseCoreWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, softbodies, writer, groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_sbMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    PxgPartSoftBodyContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_sbMidphaseGeneratePairsLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, softbodies, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sbSelfCollisionMidphaseCore, arena form.

void pxgPartSbSelfCollisionMidphaseCoreWgsl(uint activeSoftbodies, uint contactDistance,
    uint softbodies, PxgPartSoftBodyContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId,
    uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint softbodyId = pxgArenaU(activeSoftbodies + cmIdx * 4u);

    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    if ((softbody.mBodyFlags & PXG_PART_DEFORMABLE_DISABLE_SELF_COLLISION) != 0u ||
        (softbody.mBodyFlags & PXG_PART_DEFORMABLE_KINEMATIC) != 0u)
        return;

    const uint numVerts = softbody.mNumVerts;

    const float selfCollisionDistance = softbody.mSelfCollisionFilterDistance;
    const float selfCollisionStressTolerance = softbody.mSelfCollisionStressTolerance;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    const uint bv32PackedNodes = softbody.mTetMeshDataLo + 16u;

    const uint elementInd = softbody.mElementIndex;

    const float contactDist = pxgArenaF(contactDistance + elementInd * 4u) * 2.f;

    const uint NbWarps = groupDim.y * gridBlocks;

    const uint tetVerts = softbody.mPosition_InvMass;

    const uint surfaceVertsHint = softbody.mSurfaceVertsHint;
    const uint vertToSurfaceTetRemap = softbody.mSurfaceVertToTetRemap;
    const uint restTetVerts = softbody.mRestPosition;
    const uint tetraStresses = softbody.mTetraStressCoefficient;

    const uint pairs = softbody.mFilteringPairs;
    const uint nbFilterPairs = softbody.mNumFilterPairs;

    const uint surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint numIterations = (numVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint vertIdx = globalWarpIdx + it * NbWarps;
        const bool active = vertIdx < numVerts;

        PxgPartSbTraverserWgsl t;
        t.meshVerts = softbody.mPosition_InvMass;
        t.meshVertsIndices = softbody.mTetIndices;
        t.bv32PackedNodes = bv32PackedNodes;
        t.softbodyId = softbodyId;
        t.point = pxgVec3(0.f, 0.f, 0.f);
        t.restP = pxgVec3(0.f, 0.f, 0.f);
        t.vertIdx = vertIdx;
        t.distance = contactDist;
        t.vertToSuraceTetRemap = vertToSurfaceTetRemap;
        t.surfaceTetHint = surfaceHint;
        t.restTetVerts = restTetVerts;
        t.writer = writer;
        t.tetraStresses = tetraStresses;
        t.filterDistanceSq = selfCollisionDistance * selfCollisionDistance;
        t.selfCollisionStressTolerance = selfCollisionStressTolerance;
        t.pairs = pairs;
        t.nbPairs = nbFilterPairs;
        t.numTets = softbody.mNumTets;
        t.bestDist = PXG_MAX_REAL;
        t.bestClosestP = pxgVec3(0.f, 0.f, 0.f);
        t.bestNormal = pxgVec3(0.f, 0.f, 0.f);
        t.bestPrimIndex = 0u;

        bool run = active;
        if (active)
        {
            const uint hint = pxgArenaLdU8(surfaceVertsHint + vertIdx);
            run = hint != 0u;

            if (run)
            {
                const uint softBodyMask0 = pxgPartEncodeSoftBodyIndex(softbodyId, vertIdx);
                const uint softBodyMask1 = pxgPartEncodeSoftBodyIndex(softbodyId,
                    PXG_PART_MAX_NB_DEFORMABLE_VOLUME_TET);
                run = !pxgPartFindNonRigidWgsl(pairs, nbFilterPairs, softBodyMask0, softBodyMask1);

                if (run)
                {
                    const float4 vertf = pxgArenaLdFloat4(tetVerts + vertIdx * 16u);
                    const float4 restf = pxgArenaLdFloat4(restTetVerts + vertIdx * 16u);
                    t.point = pxgVec3(vertf.x, vertf.y, vertf.z);
                    t.restP = pxgVec3(restf.x, restf.y, restf.z);
                }
            }
        }

        pxgPartBv32TreeTraversalWgsl<PxgPartSbTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, t);

        if (run)
            t.finalizeFullWarp(groupThreadId.x);
    }
}

void sb_selfCollisionMidphaseGeneratePairsLaunch_WarpBodyWgsl(uint activeSoftbodies, uint contactDistance, uint softbodies, PxgPartSoftBodyContactWriterWgsl writer, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgPartSbSelfCollisionMidphaseCoreWgsl(activeSoftbodies, contactDistance, softbodies, writer,
        groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_selfCollisionMidphaseGeneratePairsLaunch(
    uint activeSoftbodies,
    uint contactDistance,
    uint softbodies,
    PxgPartSoftBodyContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_selfCollisionMidphaseGeneratePairsLaunch_WarpBodyWgsl(activeSoftbodies, contactDistance, softbodies, writer, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}


// ---------------------------------------------------------------------------
// TriangleLeafBoundMinMaxTraverser, arena form.

struct PxgPartTriangleLeafBoundMinMaxTraverserWgsl : PxgPartBv32Traverser
{
    uint meshVerts;
    uint meshVertsIndices;
    uint bv32PackedNodes;

    PxgPartTetrahedron mTet;
    PxgVec3 tMin;
    float mBestDistance;
    PxgVec3 tMax;
    float mContactDistance;
    uint mPrimIndex;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex != 0xFFFFFFFFu)
        {
            const uint4 triIdx = pxgArenaLdUint4(meshVertsIndices + primitiveIndex * 16u);

            const PxgVec3 v0 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.x * 16u));
            const PxgVec3 v1 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.y * 16u));
            const PxgVec3 v2 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.z * 16u));

            const PxgPartPlane triPlane = pxgPartPlaneFromPoints(v0, v1, v2);

            if (pxgPartPlaneDistance(triPlane, mTet.centroid) >= 0.f)
            {
                const float separation = pxgPartSatIntersectTriangle(mTet, v0, v1, v2,
                    min(mBestDistance, mContactDistance));

                if (separation < mBestDistance)
                {
                    mBestDistance = separation;
                    mPrimIndex = primitiveIndex;
                }
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgVec3 displacement;
            if (mn.x > tMax.x)
                displacement.x = mn.x - tMax.x;
            else if (mx.x < tMin.x)
                displacement.x = mx.x - tMin.x;
            else
                displacement.x = 0.f;

            if (mn.y > tMax.y)
                displacement.y = mn.y - tMax.y;
            else if (mx.y < tMin.y)
                displacement.y = mx.y - tMin.y;
            else
                displacement.y = 0.f;

            if (mn.z > tMax.z)
                displacement.z = mn.z - tMax.z;
            else if (mx.z < tMin.z)
                displacement.z = mx.z - tMin.z;
            else
                displacement.z = 0.f;

            return pxgMagnitudeSquared(displacement) < mContactDistance * mContactDistance;
        }
        else
            return false;
    }
};

void pxgPartWriteMidphasePairsWgsl(inout PxgPartTriangleLeafBoundMinMaxTraverserWgsl op,
    uint cmIdx, uint tetrahedronIdx, float contactDist, uint stackSize, uint tStackPtr,
    uint midphasePairsNum, uint3 groupThreadId)
{
    const uint MaxContacts = 4u;

    const uint mask = pxgBallot(op.mBestDistance < contactDist);

    const uint count = min(countbits(mask), MaxContacts);

    if (count != 0u)
    {
        uint index = 0u;
        if (groupThreadId.x == 0u)
            index = pxgArenaAtomicAddU(midphasePairsNum, count);

        index = pxgShfl(index, 0u);

        float bestSep = -1.f;
        for (uint i = 0u; i < count && bestSep < contactDist; i++)
        {
            const uint winnerLane = uint(pxgMinIndex(op.mBestDistance, PXG_FULL_MASK, bestSep));

            if (groupThreadId.x == winnerLane)
            {
                if (op.mBestDistance < contactDist)
                {
                    if ((index + i) < stackSize)
                        pxgArenaStUint4(tStackPtr + (index + i) * 16u,
                            uint4(cmIdx, tetrahedronIdx, op.mPrimIndex, 0u));
                    op.mBestDistance = PXG_MAX_REAL;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_meshMidphaseGeneratePairsLaunch, arena form.

void pxgPartSbMeshMidphaseCoreWgsl(float toleranceLength, uint cmInputs, uint transformCache,
    uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, uint stackSizeBytes,
    uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    const PxsCachedTransformWgsl trimeshTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const PxgSoftBodyWgsl softbody =
        pxgArenaLdSoftBodyWgsl(softbodies + softbodyShape.particleOrSoftbodyId * 432u);

    uint triGeomPtr = trimeshShape.hullOrMeshPtrLo;
    uint bv32PackedNodes;
    uint meshVerts;
    uint meshVertsIndices;
    pxgReadTriangleMesh2Wgsl(triGeomPtr, bv32PackedNodes, meshVerts, meshVertsIndices);

    const float worldContactDist = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + trimeshCacheRef * 4u);
    const float contactDist = worldContactDist / min(min(abs(trimeshScale.scale.x),
        abs(trimeshScale.scale.y)), abs(trimeshScale.scale.z));

    const uint nbTets = softbody.mNumTets;

    const uint NbWarps = groupDim.y * gridBlocks;

    const uint tetIndices = softbody.mTetIndices;
    const uint tetVerts = softbody.mPosition_InvMass;
    const uint surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint stackSize = stackSizeBytes / 16u;
    const uint tStackPtr = stackPtr;

    const uint numIterations = (nbTets + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint tetrahedronIdx = globalWarpIdx + it * NbWarps;
        const bool active = tetrahedronIdx < nbTets;

        PxgPartTriangleLeafBoundMinMaxTraverserWgsl op;
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;
        op.bv32PackedNodes = bv32PackedNodes;
        op.mTet = pxgPartTetrahedronFromVerts(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.mPrimIndex = 0xffffffffu;

        bool run = active;
        if (active)
        {
            const uint hint = pxgArenaLdU8(surfaceHint + tetrahedronIdx);
            run = hint != 0u;

            if (run)
            {
                const uint4 tetIdx = pxgArenaLdUint4(tetIndices + tetrahedronIdx * 16u);

                const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.x * 16u));
                const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.y * 16u));
                const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.z * 16u));
                const PxgVec3 worldV3 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.w * 16u));

                const PxgVec3 v0 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV0 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v1 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV1 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v2 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV2 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);
                const PxgVec3 v3 = pxgShape2Vertex(pxgQuatRotateInv(trimeshToWorld.q,
                    worldV3 - trimeshToWorld.p), trimeshScale.scale, trimeshScale.rotation);

                PxgBounds3 tetBoundInTrimeshVertexSpace;
                PxgPartTetrahedron tet;
                run = pxgPartComputeTetBoundWithTetrahedron(v0, v1, v2, v3,
                    tetBoundInTrimeshVertexSpace, tet);

                op.tMin = tetBoundInTrimeshVertexSpace.minimum;
                op.tMax = tetBoundInTrimeshVertexSpace.maximum;
                op.mTet = tet;
            }
        }

        pxgPartBv32TreeTraversalWgsl<PxgPartTriangleLeafBoundMinMaxTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, op);

        pxgPartWriteMidphasePairsWgsl(op, cmIdx, tetrahedronIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}

void sb_meshMidphaseGeneratePairsLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgPartSbMeshMidphaseCoreWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, softbodies, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId, groupId,
        groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_meshMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_meshMidphaseGeneratePairsLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, softbodies, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_clothMidphaseGeneratePairsLaunch, arena form.

void pxgPartSbClothMidphaseCoreWgsl(float toleranceLength, uint cmInputs, uint transformCache,
    uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, uint clothes,
    uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId,
    uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl clothShape;
    uint softbodyCacheRef;
    uint clothCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

    const PxsCachedTransformWgsl clothTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + clothCacheRef * 32u);

    const PxgTransform clothToWorld = clothTransformCache.transform;

    const PxgSoftBodyWgsl softbody =
        pxgArenaLdSoftBodyWgsl(softbodies + softbodyShape.particleOrSoftbodyId * 432u);
    const PxgFEMClothWgsl cloth =
        pxgArenaLdFEMClothWgsl(clothes + clothShape.particleOrSoftbodyId * 400u);

    const uint bv32PackedNodes = cloth.mTriMeshDataLo + 16u;

    const uint meshVerts = cloth.mPosition_InvMass;
    const uint meshVertsIndices = cloth.mTriangleVertexIndices;

    const float contactDist = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + clothCacheRef * 4u);

    const uint nbTets = softbody.mNumTets;

    const uint NbWarps = groupDim.y * gridBlocks;

    const uint tetIndices = softbody.mTetIndices;
    const uint tetVerts = softbody.mPosition_InvMass;
    const uint surfaceHint = softbody.mTetMeshSurfaceHint;

    const uint stackSize = stackSizeBytes / 16u;
    const uint tStackPtr = stackPtr;

    const uint numIterations = (nbTets + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint tetrahedronIdx = globalWarpIdx + it * NbWarps;
        const bool active = tetrahedronIdx < nbTets;

        PxgPartTriangleLeafBoundMinMaxTraverserWgsl op;
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;
        op.bv32PackedNodes = bv32PackedNodes;
        op.mTet = pxgPartTetrahedronFromVerts(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.mPrimIndex = 0xffffffffu;

        bool run = active;
        if (active)
        {
            const uint hint = pxgArenaLdU8(surfaceHint + tetrahedronIdx);
            run = hint != 0u;

            if (run)
            {
                const uint4 tetIdx = pxgArenaLdUint4(tetIndices + tetrahedronIdx * 16u);

                const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.x * 16u));
                const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.y * 16u));
                const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.z * 16u));
                const PxgVec3 worldV3 = pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.w * 16u));

                const PxgVec3 v0 = pxgQuatRotateInv(clothToWorld.q, worldV0 - clothToWorld.p);
                const PxgVec3 v1 = pxgQuatRotateInv(clothToWorld.q, worldV1 - clothToWorld.p);
                const PxgVec3 v2 = pxgQuatRotateInv(clothToWorld.q, worldV2 - clothToWorld.p);
                const PxgVec3 v3 = pxgQuatRotateInv(clothToWorld.q, worldV3 - clothToWorld.p);

                PxgBounds3 tetBoundInTrimeshVertexSpace;
                PxgPartTetrahedron tet;
                run = pxgPartComputeTetBoundWithTetrahedron(v0, v1, v2, v3,
                    tetBoundInTrimeshVertexSpace, tet);

                op.tMin = tetBoundInTrimeshVertexSpace.minimum;
                op.tMax = tetBoundInTrimeshVertexSpace.maximum;
                op.mTet = tet;
            }
        }

        pxgPartBv32TreeTraversalWgsl<PxgPartTriangleLeafBoundMinMaxTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, run, op);

        pxgPartWriteMidphasePairsWgsl(op, cmIdx, tetrahedronIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}

void sb_clothMidphaseGeneratePairsLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, uint clothes, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgPartSbClothMidphaseCoreWgsl(tolerenceLength, cmInputs, transformCache, bounds,
        contactDistance, gpuShapes, softbodies, clothes, stackSizeBytes, stackPtr, midphasePairsNum,
        groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_clothMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    uint clothes,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        sb_clothMidphaseGeneratePairsLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, softbodies, clothes, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}


void pxgPartEncodeParticleIndexWgsl(uint particleSystemId, uint particleId, out uint lo,
    out uint hi)
{
    lo = particleId;
    hi = particleSystemId;
}

// ---------------------------------------------------------------------------
// particleSystemMeshMidphase.cu: PsTreeContactGenTraverser, arena form.

struct PxgPartPsTreeContactGenTraverserWgsl : PxgPartBv32Traverser
{
    uint warpIdx;

    uint trimeshVerts;
    uint trimeshTriIndices;
    PxgTransform meshToWorld;
    PxgMeshScale trimeshScale;
    uint bv32PackedNodes;
    uint currentPositions;
    uint predictedPositions;
    bool enableCCD;

    uint globalParticleIndex;
    uint numParticles;
    PxgVec3 cVolumePosVertexSpace;
    float cVolumeRadius;
    PxgVec3 cVolumePosShapeSpace;
    PxgVec3 particlePosShapeSpace;
    uint currentNodeActiveParticles;
    uint contactCount;

    [mutating]
    void initialize(uint numParticles_, uint globalParticleIndex_, bool isDiffuse, bool isTGS,
        float contactDist)
    {
        numParticles = numParticles_;
        globalParticleIndex = globalParticleIndex_;
        contactCount = 0u;

        if (globalParticleIndex < numParticles)
        {
            const PxgMeshScale trimeshScale_ = trimeshScale;
            const PxgTransform meshToWorld_ = meshToWorld;
            const PxgVec3 currentPos =
                pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + globalParticleIndex * 16u));
            particlePosShapeSpace = pxgQuatRotateInv(meshToWorld_.q, currentPos - meshToWorld_.p);

            if (enableCCD)
            {
                const PxgVec3 predictedPos = pxgFloat4ToVec3(
                    pxgArenaLdFloat4(predictedPositions + globalParticleIndex * 16u));
                PxgVec3 cVolumePos;
                cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                    predictedPos, contactDist, isDiffuse, isTGS);
                cVolumePosShapeSpace = pxgQuatRotateInv(meshToWorld_.q, cVolumePos - meshToWorld_.p);
            }
            else
            {
                cVolumePosShapeSpace = particlePosShapeSpace;
                cVolumeRadius = contactDist;
            }
            cVolumePosVertexSpace = pxgShape2Vertex(cVolumePosShapeSpace, trimeshScale_.scale,
                trimeshScale_.rotation);
        }

        currentNodeActiveParticles = pxgBallot(globalParticleIndex < numParticles);
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 cMin, PxgVec3 cMax)
    {
        const PxgMeshScale trimeshScale_ = trimeshScale;

        PxgVec3 sCVolumePosVertexSpace;
        float sCVolumeRadius;

        uint newActiveParticles = 0u;
        for (uint i = currentNodeActiveParticles; i != 0u; i = pxgClearLowestSetBit(i))
        {
            const uint pIndexInWarp = (i == 0u) ? 0u : pxgLowestSetIndex(i);

            sCVolumePosVertexSpace.x = pxgShfl(cVolumePosVertexSpace.x, pIndexInWarp);
            sCVolumePosVertexSpace.y = pxgShfl(cVolumePosVertexSpace.y, pIndexInWarp);
            sCVolumePosVertexSpace.z = pxgShfl(cVolumePosVertexSpace.z, pIndexInWarp);
            sCVolumeRadius = pxgShfl(cVolumeRadius, pIndexInWarp);

            if (hasBox)
            {
                const PxgVec3 closestVertexSpace = pxgMaximum(cMin, pxgMinimum(cMax,
                    sCVolumePosVertexSpace));
                const PxgVec3 distVecVertexSpace = closestVertexSpace - sCVolumePosVertexSpace;
                const PxgVec3 distVec = pxgVertex2Shape(distVecVertexSpace, trimeshScale_.scale,
                    trimeshScale_.rotation);
                const float distSq = pxgMagnitudeSquared(distVec);

                if (distSq < sCVolumeRadius * sCVolumeRadius)
                {
                    newActiveParticles |= 1u << pIndexInWarp;
                }
            }
        }
        return newActiveParticles != 0u;
    }

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        const PxgMeshScale trimeshScale_ = trimeshScale;
        const PxgTransform meshToWorld_ = meshToWorld;

        PxgVec3 sParticlePosShapeSpace;
        PxgVec3 sCVolumePosShapeSpace;
        float sCVolumeRadius;

        for (uint i = currentNodeActiveParticles; i != 0u; i = pxgClearLowestSetBit(i))
        {
            const uint pIndexInWarp = (i == 0u) ? 0u : pxgLowestSetIndex(i);

            sParticlePosShapeSpace.x = pxgShfl(particlePosShapeSpace.x, pIndexInWarp);
            sParticlePosShapeSpace.y = pxgShfl(particlePosShapeSpace.y, pIndexInWarp);
            sParticlePosShapeSpace.z = pxgShfl(particlePosShapeSpace.z, pIndexInWarp);

            sCVolumePosShapeSpace.x = pxgShfl(cVolumePosShapeSpace.x, pIndexInWarp);
            sCVolumePosShapeSpace.y = pxgShfl(cVolumePosShapeSpace.y, pIndexInWarp);
            sCVolumePosShapeSpace.z = pxgShfl(cVolumePosShapeSpace.z, pIndexInWarp);
            sCVolumeRadius = pxgShfl(cVolumeRadius, pIndexInWarp);

            bool intersect = false;
            PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
            float distance = PXG_MAX_REAL;
            uint triangleIdx = 0xffffffffu;

            if (primitiveIndex != 0xFFFFFFFFu)
            {
                triangleIdx = primitiveIndex;

                const uint4 triIdx = pxgArenaLdUint4(trimeshTriIndices + triangleIdx * 16u);

                PxgVec3 triV0;
                PxgVec3 triV1;
                PxgVec3 triV2;
                triV0 = pxgVertex2Shape(
                    pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.x * 16u)),
                    trimeshScale_.scale, trimeshScale_.rotation);
                triV1 = pxgVertex2Shape(
                    pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.y * 16u)),
                    trimeshScale_.scale, trimeshScale_.rotation);
                triV2 = pxgVertex2Shape(
                    pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.z * 16u)),
                    trimeshScale_.scale, trimeshScale_.rotation);

                const PxgMeshScaling meshScale = pxgMeshScalingCreate(trimeshScale_.scale,
                    trimeshScale_.rotation);

                if (meshScale.flipNormal)
                    pxgSwapVec3(triV1, triV2);

                PxgVec3 normalShapeSpace;
                intersect = pxgPartParticleTriangleTest(normalShapeSpace, distance,
                    sParticlePosShapeSpace, sCVolumePosShapeSpace, sCVolumeRadius, triV0, triV1,
                    triV2, enableCCD);

                if (intersect)
                {
                    normal = pxgQuatRotate(meshToWorld_.q, normalShapeSpace);
                }
            }

            const uint resultWarp = pxgBallot(intersect);
            const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
            const uint validCount = countbits(resultWarp);

            const uint contactStartIndex = pxgShfl(contactCount, pIndexInWarp);

            if (idxInWarp == pIndexInWarp)
                contactCount += validCount;

            bool failedWrite = false;
            if (intersect)
            {
                const uint index = contactStartIndex + offset;

                if (index < 6u)
                {
                    pxgPartShLocalContacts[warpIdx][pIndexInWarp][index] = normal;
                    pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][index] = distance;
                }
                else
                    failedWrite = true;
            }

            const uint failMask = pxgBallot(failedWrite);

            if (failMask != 0u)
            {
                float outSep = -PXG_MAX_REAL;
                if (idxInWarp < 6u)
                    outSep = pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][idxInWarp];

                for (uint f = failMask; f != 0u; f = pxgClearLowestSetBit(f))
                {
                    const uint index = pxgLowestSetIndex(f);
                    const float depth = pxgShfl(distance, index);

                    const uint candidateSwapMask = pxgBallot(depth < outSep);
                    if (candidateSwapMask != 0u)
                    {
                        float bestVal;
                        const uint bestIndex = uint(pxgMaxIndex(outSep, PXG_FULL_MASK, bestVal));

                        if (idxInWarp == index)
                        {
                            pxgPartShLocalContacts[warpIdx][pIndexInWarp][bestIndex] = normal;
                            pxgPartShLocalContactDepths[warpIdx][pIndexInWarp][bestIndex] = distance;
                        }
                        if (idxInWarp == bestIndex)
                            outSep = depth;
                    }
                }

                if (idxInWarp == pIndexInWarp)
                    contactCount = 6u;
            }
        }
    }

    [mutating]
    void finalizeFullWarp(uint idxInWarp, uint particleSystems, uint particleSystemId, uint rigidIdLo, uint rigidIdHi,
        uint oneWayContactInfos, uint oneWayContactNodeIndices, uint oneWayContactCounts,
        PxgParticleContactWriterWgsl writer, bool isDiffuseParticlesThread, float restDist)
    {
        uint id = 0u;
        if (globalParticleIndex < numParticles)
        {
            if (rigidIdLo == 0xffffffffu && rigidIdHi == 0xffffffffu)
            {
                if (contactCount != 0u)
                {
                    uint startIndex = 0u;
                    if (isDiffuseParticlesThread)
                    {
                        const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleSystemId, globalParticleIndex);
                        startIndex = pxgScratchAtomicAddU(scratchSlot, contactCount);
                    }
                    else
                    {
                        startIndex = pxgArenaAtomicAddU(
                            oneWayContactCounts + globalParticleIndex * 4u, contactCount);
                    }

                    const uint endIndex = min(12u, startIndex + contactCount);

                    for (uint i = startIndex; i < endIndex; i++, id++)
                    {
                        const PxgVec3 normal = pxgPartShLocalContacts[warpIdx][idxInWarp][id];
                        const float penetration =
                            pxgPartShLocalContactDepths[warpIdx][idxInWarp][id] - restDist;
                        const uint outputIndex = globalParticleIndex + i * numParticles;
                        pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 0u, normal.x);
                        pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 4u, normal.y);
                        pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 8u, normal.z);
                        pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 12u, penetration);
                        pxgArenaSetU(oneWayContactNodeIndices + outputIndex * 8u, rigidIdLo);
                        pxgArenaSetU(oneWayContactNodeIndices + outputIndex * 8u + 4u, rigidIdHi);
                    }
                }
            }
        }

        const uint remaining = contactCount - id;

        if (pxgAny(remaining != 0u))
        {
            const uint count = pxgPartWarpScanExclusive(remaining) + remaining;

            uint startIndex = 0xFFFFFFFFu;
            if (idxInWarp == 31u)
                startIndex = pxgArenaAtomicAddU(writer.numTotalContacts, count);

            startIndex = pxgShfl(startIndex, 31u);

            if (globalParticleIndex < numParticles)
            {
                startIndex = startIndex + count - remaining;

                if (remaining != 0u && !isDiffuseParticlesThread)
                {
                    uint compressedLo;
                    uint compressedHi;
                    pxgPartEncodeParticleIndexWgsl(particleSystemId, globalParticleIndex,
                        compressedLo, compressedHi);

                    for (uint i = id, index = startIndex; i < contactCount; ++i, ++index)
                    {
                        const PxgVec3 normal = pxgPartShLocalContacts[warpIdx][idxInWarp][i];
                        const float penetration =
                            pxgPartShLocalContactDepths[warpIdx][idxInWarp][i] - restDist;
                        pxgPartWriteParticleContactWgsl(writer, index,
                            pxgVec4(normal.x, normal.y, normal.z, penetration), compressedLo,
                            compressedHi, rigidIdLo, rigidIdHi);
                    }
                }
            }
        }
    }
};

void pxgPartPsMeshMidphaseCollisionWgsl(bool isTGS, float toleranceLength, uint cmInputs,
    uint transformCache, uint contactDistance, uint restDistances, uint gpuShapes,
    uint particleSystems, uint shapeToRigidRemapTable, PxgParticleContactWriterWgsl writer,
    uint numWarpsPerBlock, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint idxInWarp = groupThreadId.x;
    const uint warpIdx = groupThreadId.y;

    const uint cmIdx = groupId.y;
    const bool isDiffuseParticlesThread = groupId.z == 1u;

    PxgShapeWgsl trimeshShape;
    PxgShapeWgsl shape;
    uint trimeshTransformId;
    uint particleTransformId;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PARTICLE_SYSTEM, cmInputs, cmIdx,
        gpuShapes, trimeshShape, trimeshTransformId, shape, particleTransformId);

    const PxsCachedTransformWgsl trimeshTransformCached =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshTransformId * 32u);

    const float contactDist = pxgArenaF(contactDistance + trimeshTransformId * 4u) +
        pxgArenaF(contactDistance + particleTransformId * 4u);
    const float restDist = pxgArenaF(restDistances + cmIdx * 4u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshTransformId * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshTransformId * 8u + 4u);

    const uint particleSystemId = shape.particleOrSoftbodyId;
    const PxgPartParticleSystemWgsl particleSystem =
        pxgArenaLdPartParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    if (pxgWgUniformB(isDiffuseParticlesThread && (particleSystem.mMaxDiffuseParticles == 0u)))
        return;

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

    uint bv32PackedNodes;
    uint trimeshVerts;
    uint trimeshTriIndices;
    {
        uint geomPtr = trimeshGeomPtr;
        pxgReadTriangleMesh2Wgsl(geomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    }

    uint currentPositions;
    uint predictedPositions;
    if (isDiffuseParticlesThread)
    {
        currentPositions = particleSystem.mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = particleSystem.mDiffuseSortedPos_LifeTime;
    }
    else
    {
        currentPositions = particleSystem.mSortedOriginPos_InvMass;
        predictedPositions = particleSystem.mSortedPositions_InvMass;
    }

    uint numParticles;
    uint oneWayContactInfos;
    uint oneWayNodeIndices;
    uint oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        numParticles = pxgArenaU(particleSystem.mNumDiffuseParticles);
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        numParticles = particleSystem.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    const uint nbWarpsRequired = (numParticles + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE;
    const uint totalNumWarps = gridBlocks * numWarpsPerBlock;
    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIdx + numWarpsPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint particleIndex = idxInWarp + workIndex * PXG_WARP_SIZE;

            PxgPartPsTreeContactGenTraverserWgsl traverser;
            traverser.warpIdx = warpIdx;
            traverser.trimeshVerts = trimeshVerts;
            traverser.trimeshTriIndices = trimeshTriIndices;
            traverser.meshToWorld = trimeshTransformCached.transform;
            traverser.trimeshScale = trimeshShape.scale;
            traverser.bv32PackedNodes = bv32PackedNodes;
            traverser.currentPositions = currentPositions;
            traverser.predictedPositions = predictedPositions;
            traverser.enableCCD =
                (particleSystem.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;
            traverser.numParticles = 0u;
            traverser.globalParticleIndex = 0u;
            traverser.cVolumePosVertexSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.cVolumeRadius = 0.f;
            traverser.cVolumePosShapeSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.particlePosShapeSpace = pxgVec3(0.f, 0.f, 0.f);
            traverser.currentNodeActiveParticles = 0u;
            traverser.contactCount = 0u;

            traverser.initialize(numParticles, particleIndex, isDiffuseParticlesThread, isTGS,
                contactDist);

            pxgPartBv32TreeTraversalWgsl<PxgPartPsTreeContactGenTraverserWgsl>(bv32PackedNodes,
                warpIdx * PXG_PART_STACK_SIZE, warpIdx, groupDim.y, true, traverser);

            traverser.finalizeFullWarp(idxInWarp, particleSystems, particleSystemId, rigidIdLo, rigidIdHi,
                oneWayContactInfos, oneWayNodeIndices, oneWayContactCounts, writer,
                isDiffuseParticlesThread, restDist);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ps_meshCollisonLaunch(
    uint isTGS,
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistances,
    uint gpuShapes,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    PxgParticleContactWriterWgsl writer,
    uint numWarpsPerBlock,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgPartPsMeshMidphaseCollisionWgsl(isTGS != 0u, tolerenceLength, cmInputs, transformCache,
        contactDistance, restDistances, gpuShapes, particleSystems, shapeToRigidRemapTable, writer,
        numWarpsPerBlock, groupThreadId, groupId, groupDim, gridBlocks);
}


#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: psPrimitivesCollision / psDiffusePrimitivesCollision,
// arena forms.

struct PxgPartCellDataWgsl
{
    uint gridHash;
    uint particleSystem;
    float cDistance;
    float restDistance;
    PxgShapeWgsl particleShape;
    PxgShapeWgsl rigidShape;
    uint particleCacheRef;
    uint rigidCacheRef;
    uint particleSystemId;
    PxgPartParticleSystemWgsl ps;
};

PxgPartParticleSystemWgsl pxgPartZeroParticleSystemWgsl()
{
    PxgPartParticleSystemWgsl ps;
    ps.mGridCellWidth = 0.f;
    ps.mGridSizeX = 0u;
    ps.mGridSizeY = 0u;
    ps.mGridSizeZ = 0u;
    ps.mMaxDiffuseParticles = 0u;
    ps.mNumParticles = 0u;
    ps.mFlags = 0u;
    ps.mSortedPositions_InvMass = 0u;
    ps.mSortedOriginPos_InvMass = 0u;
    ps.mNumDiffuseParticles = 0u;
    ps.mDiffuseSortedPos_LifeTime = 0u;
    ps.mDiffuseSortedOriginPos_LifeTime = 0u;
    ps.mDiffuseOneWayContactInfos = 0u;
    ps.mDiffuseOneWayForces = 0u;
    ps.mDiffuseOneWayNodeIndex = 0u;
    ps.mDiffuseOneWayContactCount = 0u;
    ps.mOneWayContactInfos = 0u;
    ps.mOneWayNodeIndex = 0u;
    ps.mOneWayContactCount = 0u;
    ps.mCellStart = 0u;
    ps.mCellEnd = 0u;
    ps.mDiffuseCellStart = 0u;
    ps.mDiffuseCellEnd = 0u;
    return ps;
}

void pxgPartCellDataUpdateWgsl(inout PxgPartCellDataWgsl d, uint workIndex, uint numTests,
    uint cmInputs, uint shapes, uint bounds, uint contactDistance, uint restDistances,
    uint startIndices, uint particleSystems)
{
    const uint pos = pxgNpBinarySearchU32Wgsl(startIndices, numTests, workIndex);

    const uint startIndex = pxgArenaU(startIndices + pos * 4u);

    PxgShapeWgsl particleShape;
    PxgShapeWgsl rigidShape;
    uint particleCacheRef;
    uint rigidCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, 0xffffffffu, cmInputs, pos, shapes,
        particleShape, particleCacheRef, rigidShape, rigidCacheRef);

    d.particleShape = particleShape;
    d.rigidShape = rigidShape;
    d.particleCacheRef = particleCacheRef;
    d.rigidCacheRef = rigidCacheRef;
    d.particleSystemId = particleShape.particleOrSoftbodyId;
    d.particleSystem = particleSystems + d.particleSystemId * 608u;

    d.cDistance = pxgArenaF(contactDistance + particleCacheRef * 4u) +
        pxgArenaF(contactDistance + rigidCacheRef * 4u);
    d.restDistance = pxgArenaF(restDistances + pos * 4u);

    PxgBounds3 overlapBound = pxgPartCombine(
        pxgArenaLdBounds3(bounds + particleCacheRef * 24u),
        pxgArenaLdBounds3(bounds + rigidCacheRef * 24u));
    overlapBound = pxgPartBoundsFattenFast(overlapBound, d.cDistance);

    const PxgPartParticleSystemWgsl ps = pxgArenaLdPartParticleSystemWgsl(d.particleSystem);
    d.ps = ps;
    const float cellWidth = ps.mGridCellWidth;
    const uint offset = workIndex - startIndex;
    const uint3 wrappedGridSize = uint3(ps.mGridSizeX, ps.mGridSizeY, ps.mGridSizeZ);

    d.gridHash = pxgPartCalcGridHashInBounds(overlapBound, cellWidth, offset, wrappedGridSize);
}

void pxgPartPrimitivesCollisionWgsl(bool isTGS, uint gridHash, PxgShapeWgsl shape0,
    PxgShapeWgsl shape1, uint transformCacheRef0, uint transformCacheRef1, uint transformCache,
    PxgPartParticleSystemWgsl ps, uint particleSystemId, float cDistance, float restDistance, uint materials,
    uint workIndex, uint totalComparision, uint shapeToRigidRemapTable,
    PxgParticleContactWriterWgsl writer, uint groupThreadIdx)
{
    uint startIndex = 0xFFFFFFFFu;
    uint endIndex = 0u;

    uint currentPositions = 0u;
    uint predictedPositions = 0u;
    bool enableCCD = false;
    uint type0 = 0u;
    PxgVec3 scale0 = pxgVec3(0.f, 0.f, 0.f);
    uint range = 0u;
    PxgTransform transform0;
    transform0.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    transform0.p = pxgVec3(0.f, 0.f, 0.f);
    uint rigidIdLo = 0u;
    uint rigidIdHi = 0u;

    if (workIndex < totalComparision)
    {
        transform0 = pxgArenaLdCachedTransformWgsl(transformCache + transformCacheRef0 * 32u).transform;
        type0 = shape0.type;
        scale0 = shape0.scale.scale;

        const uint cellStart = ps.mCellStart;
        const uint cellEnd = ps.mCellEnd;
        currentPositions = ps.mSortedOriginPos_InvMass;
        predictedPositions = ps.mSortedPositions_InvMass;
        enableCCD = (ps.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

        startIndex = pxgArenaU(cellStart + gridHash * 4u);

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            endIndex = pxgArenaU(cellEnd + gridHash * 4u);
            range = endIndex - startIndex;
        }

        rigidIdLo = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u);
        rigidIdHi = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u + 4u);
    }

    const uint threadIndexInWarp = pxgLaneIndex();

    const uint myWarpRange = pxgShfl(pxgWarpReductionMax(range), PXG_WARP_SIZE - 1u);
    if (threadIndexInWarp == 0u)
        pxgPartShWarpSum[groupThreadIdx >> 5u] = myWarpRange;
    GroupMemoryBarrierWithGroupSync();
    if (groupThreadIdx == 0u)
    {
        uint maxR = 0u;
        for (uint w = 0u; w < PXG_PART_PS_COLLISION_WARPS; ++w)
            maxR = max(maxR, pxgPartShWarpSum[w]);
        pxgPartShRangeMax = maxR;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint ind = 0u; ind < pxgPartShRangeMax; ind++)
    {
        bool intersect = false;
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        uint compressedLo = 0u;
        uint compressedHi = 0u;

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            const uint particleIndex = startIndex + ind;
            if (particleIndex < endIndex)
            {
                const PxgVec3 currentPos =
                    pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + particleIndex * 16u));

                PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
                float cVolumeRadius;
                if (enableCCD)
                {
                    const PxgVec3 predictedPos =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(predictedPositions + particleIndex * 16u));
                    cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                        predictedPos, cDistance, false, isTGS);
                }
                else
                {
                    cVolumeRadius = cDistance;
                    cVolumePos = currentPos;
                }

                pxgPartEncodeParticleIndexWgsl(particleSystemId, particleIndex, compressedLo,
                    compressedHi);
                intersect = pxgPartParticlePrimitiveCollision(currentPos, cVolumePos, cVolumeRadius,
                    transform0, type0, scale0, enableCCD, normal, distance);
            }
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(intersect);
        const uint nbToLock = countbits(mask);
        const uint contactIndex = countbits(mask & threadMask);

        int contactStartIndex = 0;
        if (threadIndexInWarp == 0u && nbToLock != 0u)
            contactStartIndex = int(pxgScratchAtomicAddU(0u, nbToLock));

        contactStartIndex = int(pxgShfl(uint(contactStartIndex), 0u));

        if (intersect)
        {
            const uint index = uint(contactStartIndex) + contactIndex;
            pxgPartWriteParticleContactWgsl(writer, index,
                pxgVec4(normal.x, normal.y, normal.z, distance - restDistance), compressedLo,
                compressedHi, rigidIdLo, rigidIdHi);
        }
    }
}

void pxgPartDiffusePrimitivesCollisionWgsl(bool isTGS, uint gridHash, PxgShapeWgsl shape0,
    PxgShapeWgsl shape1, uint transformCacheRef0, uint transformCacheRef1, uint transformCache,
    uint particleSystems, PxgPartParticleSystemWgsl ps, uint particleSystemId, float cDistance, float restDistance, uint materials,
    uint workIndex, uint totalComparision, uint shapeToRigidRemapTable)
{
    uint startIndex = PXG_PART_EMPTY_CELL;
    uint endIndex = 0u;

    uint currentPositions = 0u;
    uint predictedPositions = 0u;
    bool enableCCD = false;
    uint type0 = 0u;
    PxgVec3 scale0 = pxgVec3(0.f, 0.f, 0.f);
    uint range = 0u;
    PxgTransform transform0;
    transform0.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    transform0.p = pxgVec3(0.f, 0.f, 0.f);
    uint rigidIdLo = 0u;
    uint rigidIdHi = 0u;

    if (workIndex < totalComparision)
    {
        transform0 = pxgArenaLdCachedTransformWgsl(transformCache + transformCacheRef0 * 32u).transform;
        type0 = shape0.type;
        scale0 = shape0.scale.scale;

        const uint cellStart = ps.mDiffuseCellStart;
        const uint cellEnd = ps.mDiffuseCellEnd;

        currentPositions = ps.mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = ps.mDiffuseSortedPos_LifeTime;

        enableCCD = (ps.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

        if (ps.mMaxDiffuseParticles == 0u)
            return;

        startIndex = pxgArenaU(cellStart + gridHash * 4u);

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            endIndex = pxgArenaU(cellEnd + gridHash * 4u);
            range = endIndex - startIndex;
        }

        rigidIdLo = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u);
        rigidIdHi = pxgArenaU(shapeToRigidRemapTable + transformCacheRef0 * 8u + 4u);
    }

    uint infos = 0u;
    uint impulses = 0u;
    uint nodeIndices = 0u;
    uint counts = 0u;
    uint numParticles = 0u;

    if (range != 0u)
    {
        infos = ps.mDiffuseOneWayContactInfos;
        impulses = ps.mDiffuseOneWayForces;
        nodeIndices = ps.mDiffuseOneWayNodeIndex;
        counts = ps.mDiffuseOneWayContactCount;
        numParticles = pxgArenaU(ps.mNumDiffuseParticles);
    }

    for (uint ind = 0; ind < range; ind++)
    {
        bool intersect = false;
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        uint particleIndex = 0xFFFFFFFFu;

        if (startIndex != PXG_PART_EMPTY_CELL)
        {
            particleIndex = startIndex + ind;

            if (particleIndex < endIndex)
            {
                const PxgVec3 predictedPos =
                    pxgFloat4ToVec3(pxgArenaLdFloat4(predictedPositions + particleIndex * 16u));

                PxgVec3 testPos = predictedPos;
                PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
                float cVolumeRadius;
                if (enableCCD)
                {
                    const PxgVec3 currentPos =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + particleIndex * 16u));
                    testPos = currentPos;
                    cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                        predictedPos, cDistance, true, isTGS);
                }
                else
                {
                    cVolumeRadius = cDistance;
                    cVolumePos = predictedPos;
                }

                intersect = pxgPartParticlePrimitiveCollision(testPos, cVolumePos, cVolumeRadius,
                    transform0, type0, scale0, enableCCD, normal, distance);

                if (intersect)
                {
                    const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleSystemId, particleIndex);
                    const uint index = pxgScratchAtomicAddU(scratchSlot, 1u);

                    if (index < PXG_MAX_STATIC_CONTACTS_PER_PARTICLE)
                    {
                        const uint outputIndex = particleIndex + index * numParticles;
                        const float4 normalPen =
                            float4(normal.x, normal.y, normal.z, distance - restDistance);
                        pxgArenaSetF(infos + outputIndex * 16u + 0u, normalPen.x);
                        pxgArenaSetF(infos + outputIndex * 16u + 4u, normalPen.y);
                        pxgArenaSetF(infos + outputIndex * 16u + 8u, normalPen.z);
                        pxgArenaSetF(infos + outputIndex * 16u + 12u, normalPen.w);
                        pxgArenaSetF(impulses + outputIndex * 4u, 0.f);
                        pxgArenaSetU(nodeIndices + outputIndex * 8u, rigidIdLo);
                        pxgArenaSetU(nodeIndices + outputIndex * 8u + 4u, rigidIdHi);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// cudaParticleSystem.cu: the two launches, arena forms.

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_primitivesCollisionLaunch(
    uint isTGS,
    uint numTests,
    float toleranceLength,
    uint cmInputs,
    uint shapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint restDistances,
    uint materials,
    uint startIndices,
    uint totalNumPairs,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    PxgParticleContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint NumWarps = groupDim.x / PXG_WARP_SIZE;

    const uint threadIndexInWarp = groupThreadId.x & 31u;

    if (groupThreadId.x == 0u)
    {
        pxgPartShWorkCount = 0u;
        pxgPartShTotalComp = pxgArenaU(totalNumPairs);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint totalComparision = pxgWgUniform(pxgPartShTotalComp);

    for (uint i = 0u; i < totalComparision; i += groupDim.x * gridBlocks)
    {
        uint workIndex = i + groupThreadId.x + groupId.x * groupDim.x;

        PxgPartCellDataWgsl data;
        data.gridHash = 0u;
        data.particleSystem = 0u;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;
        data.ps = pxgPartZeroParticleSystemWgsl();

        uint range = 0u;

        if (workIndex < totalComparision)
        {
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            const uint cellStart = data.ps.mCellStart;
            const uint cellEnd = data.ps.mCellEnd;
            const uint gridHash = data.gridHash;

            const uint cellStartIndex = pxgArenaU(cellStart + gridHash * 4u);

            if (cellStartIndex != PXG_PART_EMPTY_CELL)
            {
                const uint cellEndIndex = pxgArenaU(cellEnd + gridHash * 4u);
                range = cellEndIndex - cellStartIndex;
            }
        }

        const uint rangeMask = pxgBallot(range != 0u);

        const uint count = countbits(rangeMask);

        if (threadIndexInWarp == 0u)
            pxgPartShWarpSum[groupThreadId.x / 32u] = count;

        GroupMemoryBarrierWithGroupSync();

        uint warpCount = 0u;
        if (threadIndexInWarp < NumWarps)
            warpCount = pxgPartShWarpSum[threadIndexInWarp];

        const uint inclusiveScan = pxgPartWarpScanExclusive(warpCount) + warpCount;

        const uint totalBlock = pxgShfl(inclusiveScan, 31u);

        uint blockRunSum = inclusiveScan + pxgPartShWorkCount - warpCount;

        blockRunSum = pxgShfl(blockRunSum, groupThreadId.x / 32u);

        uint overflowIndex = 0xFFFFFFFFu;
        if (range != 0u)
        {
            const uint outIndex = blockRunSum + pxgWarpScanExclusiveMask(rangeMask, threadIndexInWarp);

            if (outIndex < PXG_PART_PS_COLLISION_BLOCK)
            {
                pxgPartShWorkIndices[outIndex] = workIndex;
            }
            else
                overflowIndex = outIndex - PXG_PART_PS_COLLISION_BLOCK;
        }

        if (groupThreadId.x == 0u)
            pxgPartShWorkCount = pxgPartShWorkCount + totalBlock;

        GroupMemoryBarrierWithGroupSync();

        if (pxgWgUniformB(pxgPartShWorkCount >= PXG_PART_PS_COLLISION_BLOCK))
        {
            const uint thisWorkIndex = workIndex;

            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            pxgPartPrimitivesCollisionWgsl(isTGS != 0u, data.gridHash, data.rigidShape,
                data.particleShape, data.rigidCacheRef, data.particleCacheRef, transformCache,
                data.ps, data.particleSystemId, data.cDistance, data.restDistance,
                materials, workIndex, totalComparision, shapeToRigidRemapTable, writer, groupThreadId.x);

            if (groupThreadId.x == 0u)
                pxgPartShWorkCount -= PXG_PART_PS_COLLISION_BLOCK;
            GroupMemoryBarrierWithGroupSync();

            if (overflowIndex != 0xFFFFFFFFu)
                pxgPartShWorkIndices[overflowIndex] = thisWorkIndex;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (pxgWgUniformB(pxgPartShWorkCount != 0u))
    {
        uint workIndex = 0xFFFFFFFFu;
        PxgPartCellDataWgsl data;
        data.gridHash = 0u;
        data.particleSystem = 0u;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;
        data.ps = pxgPartZeroParticleSystemWgsl();

        if (groupThreadId.x < pxgPartShWorkCount)
        {
            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);
        }

        pxgPartPrimitivesCollisionWgsl(isTGS != 0u, data.gridHash, data.rigidShape,
            data.particleShape, data.rigidCacheRef, data.particleCacheRef, transformCache,
            data.ps, data.particleSystemId, data.cDistance, data.restDistance,
            materials, workIndex, totalComparision, shapeToRigidRemapTable, writer, groupThreadId.x);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_primitivesDiffuseCollisionLaunch(
    uint isTGS,
    uint numTests,
    float toleranceLength,
    uint cmInputs,
    uint shapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint restDistances,
    uint materials,
    uint startIndices,
    uint totalNumPairs,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint NumWarps = groupDim.x / PXG_WARP_SIZE;

    const uint threadIndexInWarp = groupThreadId.x & 31u;

    if (groupThreadId.x == 0u)
    {
        pxgPartShWorkCount = 0u;
        pxgPartShTotalComp = pxgArenaU(totalNumPairs);
    }
    GroupMemoryBarrierWithGroupSync();

    const uint totalComparision = pxgWgUniform(pxgPartShTotalComp);

    for (uint i = 0u; i < totalComparision; i += groupDim.x * gridBlocks)
    {
        uint workIndex = i + groupThreadId.x + groupId.x * groupDim.x;

        uint range = 0u;
        PxgPartCellDataWgsl data;
        data.gridHash = 0u;
        data.particleSystem = 0u;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;
        data.ps = pxgPartZeroParticleSystemWgsl();

        if (workIndex < totalComparision)
        {
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            if (data.ps.mMaxDiffuseParticles != 0u)
            {
                const uint gridHash = data.gridHash;

                const uint startIndex = pxgArenaU(data.ps.mDiffuseCellStart + gridHash * 4u);

                if (startIndex != PXG_PART_EMPTY_CELL)
                {
                    const uint endIndex = pxgArenaU(data.ps.mDiffuseCellEnd + gridHash * 4u);
                    range = endIndex - startIndex;
                }
            }
        }

        const uint rangeMask = pxgBallot(range != 0u);

        const uint count = countbits(rangeMask);

        if (threadIndexInWarp == 0u)
            pxgPartShWarpSum[groupThreadId.x / 32u] = count;

        GroupMemoryBarrierWithGroupSync();

        uint warpCount = 0u;
        if (threadIndexInWarp < NumWarps)
            warpCount = pxgPartShWarpSum[threadIndexInWarp];

        const uint inclusiveScan = pxgPartWarpScanExclusive(warpCount) + warpCount;

        const uint totalBlock = pxgShfl(inclusiveScan, 31u);

        uint blockRunSum = inclusiveScan + pxgPartShWorkCount - warpCount;

        blockRunSum = pxgShfl(blockRunSum, groupThreadId.x / 32u);

        uint overflowIndex = 0xFFFFFFFFu;
        if (range != 0u)
        {
            const uint outIndex = blockRunSum + pxgWarpScanExclusiveMask(rangeMask, threadIndexInWarp);

            if (outIndex < PXG_PART_PS_COLLISION_BLOCK)
            {
                pxgPartShWorkIndices[outIndex] = workIndex;
            }
            else
                overflowIndex = outIndex - PXG_PART_PS_COLLISION_BLOCK;
        }

        if (groupThreadId.x == 0u)
            pxgPartShWorkCount = pxgPartShWorkCount + totalBlock;

        GroupMemoryBarrierWithGroupSync();

        if (pxgWgUniformB(pxgPartShWorkCount >= PXG_PART_PS_COLLISION_BLOCK))
        {
            const uint thisWorkIndex = workIndex;

            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);

            pxgPartDiffusePrimitivesCollisionWgsl(isTGS != 0u, data.gridHash, data.rigidShape,
                data.particleShape, data.rigidCacheRef, data.particleCacheRef, transformCache,
                particleSystems, data.ps, data.particleSystemId, data.cDistance, data.restDistance,
                materials, workIndex, totalComparision, shapeToRigidRemapTable);

            if (groupThreadId.x == 0u)
                pxgPartShWorkCount -= PXG_PART_PS_COLLISION_BLOCK;
            GroupMemoryBarrierWithGroupSync();

            if (overflowIndex != 0xFFFFFFFFu)
                pxgPartShWorkIndices[overflowIndex] = thisWorkIndex;
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (pxgWgUniformB(pxgPartShWorkCount != 0u))
    {
        uint workIndex = 0xFFFFFFFFu;
        PxgPartCellDataWgsl data;
        data.gridHash = 0u;
        data.particleSystem = 0u;
        data.cDistance = 0.f;
        data.restDistance = 0.f;
        data.particleCacheRef = 0u;
        data.rigidCacheRef = 0u;
        data.particleSystemId = 0u;
        data.ps = pxgPartZeroParticleSystemWgsl();

        if (groupThreadId.x < pxgPartShWorkCount)
        {
            workIndex = pxgPartShWorkIndices[groupThreadId.x];
            pxgPartCellDataUpdateWgsl(data, workIndex, numTests, cmInputs, shapes, bounds,
                contactDistance, restDistances, startIndices, particleSystems);
        }

        pxgPartDiffusePrimitivesCollisionWgsl(isTGS != 0u, data.gridHash, data.rigidShape,
            data.particleShape, data.rigidCacheRef, data.particleCacheRef, transformCache,
            particleSystems, data.ps, data.particleSystemId, data.cDistance, data.restDistance,
            materials, workIndex, totalComparision, shapeToRigidRemapTable);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// heightfieldUtil.cuh: getTriangle, arena form.

void pxgPartGetTriangleWgsl(out PxgVec3 triLocV0, out PxgVec3 triLocV1, out PxgVec3 triLocV2,
    uint adjacencyIndices, uint triangleIndex, PxgMeshScale scale, uint rows, uint columns,
    uint samples)
{
    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.0f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.0f)
        wrongHanded = !wrongHanded;

    uint tVert0;
    uint tVert1;
    uint tVert2;
    pxgHfGetTriangleVertexIndicesWgsl(triangleIndex, tVert0, tVert1, tVert2, columns, samples);

    if (adjacencyIndices != 0u)
    {
        uint tAdjInd0;
        uint tAdjInd1;
        uint tAdjInd2;
        pxgHfGetTriangleAdjacencyIndicesWgsl(triangleIndex, tAdjInd0, tAdjInd1, tAdjInd2, rows,
            columns, samples);

        pxgArenaSetU(adjacencyIndices + 0u, wrongHanded ? tAdjInd2 : tAdjInd0);
        pxgArenaSetU(adjacencyIndices + 4u, tAdjInd1);
        pxgArenaSetU(adjacencyIndices + 8u, wrongHanded ? tAdjInd0 : tAdjInd2);
    }

    const PxgVec3 vertex0 = pxgHfGetVertexWgsl(tVert0, columns, samples);
    const PxgVec3 vertex1 = pxgHfGetVertexWgsl(wrongHanded ? tVert2 : tVert1, columns, samples);
    const PxgVec3 vertex2 = pxgHfGetVertexWgsl(wrongHanded ? tVert1 : tVert2, columns, samples);

    triLocV0 = pxgHf2ShapeP(vertex0, rowScale, heightScale, columnScale);
    triLocV1 = pxgHf2ShapeP(vertex1, rowScale, heightScale, columnScale);
    triLocV2 = pxgHf2ShapeP(vertex2, rowScale, heightScale, columnScale);
}

// ---------------------------------------------------------------------------
// particleSystemHFMidPhaseCG.cu: ps_heightfieldCollisonLaunch, arena form.

[shader("compute")]
[numthreads(64, 1, 1)]
void ps_heightfieldCollisonLaunch(
    uint isTGS,
    float toleranceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistances,
    uint gpuShapes,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    PxgParticleContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    const bool isDiffuseParticlesThread = groupId.z == 1u;

    PxgShapeWgsl particleShape;
    PxgShapeWgsl heightfieldShape;
    uint particleCacheRef;
    uint heightfieldCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
        gpuShapes, particleShape, particleCacheRef, heightfieldShape, heightfieldCacheRef);

    const PxsCachedTransformWgsl heightfieldTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + heightfieldCacheRef * 32u);

    const float contactDist = pxgArenaF(contactDistance + particleCacheRef * 4u) +
        pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + heightfieldCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + heightfieldCacheRef * 8u + 4u);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgPartParticleSystemWgsl particleSystem =
        pxgArenaLdPartParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    const PxgTransform heightfieldTransform = heightfieldTransformCache.transform;
    const float restDist = pxgArenaF(restDistances + cmIdx * 4u);
    const bool enableCCD = (particleSystem.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    uint currentPositions;
    uint predictedPositions;
    uint numParticles;
    uint oneWayContactInfos;
    uint oneWayContactNodeIndices;
    uint oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        const bool isDiffuseParticlesActive = (particleSystem.mMaxDiffuseParticles > 0u);
        currentPositions = particleSystem.mDiffuseSortedOriginPos_LifeTime;
        predictedPositions = particleSystem.mDiffuseSortedPos_LifeTime;
        numParticles = isDiffuseParticlesActive ? pxgArenaU(particleSystem.mNumDiffuseParticles) : 0u;
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayContactNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        currentPositions = particleSystem.mSortedOriginPos_InvMass;
        predictedPositions = particleSystem.mSortedPositions_InvMass;
        numParticles = particleSystem.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayContactNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    if (isDiffuseParticlesThread && numParticles == 0u)
        return;

    for (uint globalThreadIndex = groupId.x * groupDim.x + groupThreadId.x;
        globalThreadIndex < numParticles;
        globalThreadIndex += gridBlocks * groupDim.x)
    {
        const uint particleIndex = globalThreadIndex;

        const PxgVec3 currentPos =
            pxgFloat4ToVec3(pxgArenaLdFloat4(currentPositions + particleIndex * 16u));
        PxgVec3 cVolumePos = pxgVec3(0.f, 0.f, 0.f);
        float cVolumeRadius;
        if (enableCCD)
        {
            const PxgVec3 predictedPos =
                pxgFloat4ToVec3(pxgArenaLdFloat4(predictedPositions + particleIndex * 16u));
            cVolumeRadius = pxgPartGetParticleSpeculativeContactVolume(cVolumePos, currentPos,
                predictedPos, contactDist, isDiffuseParticlesThread, isTGS != 0u);
        }
        else
        {
            cVolumePos = currentPos;
            cVolumeRadius = contactDist;
        }

        const PxgVec3 cVolumeRadius3 = pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
        const PxgVec3 minBound = cVolumePos - cVolumeRadius3;
        const PxgVec3 maxBound = cVolumePos + cVolumeRadius3;
        PxgBounds3 worldBound;
        worldBound.minimum = minBound;
        worldBound.maximum = maxBound;

        const float oneOverHeightScale = 1.f / heightfieldShape.scale.scale.y;
        const float oneOverRowScale = 1.f / abs(heightfieldShape.scale.scale.x);
        const float oneOverlColScale = 1.f / abs(heightfieldShape.scale.scale.z);

        PxgBounds3 localBound = pxgPartBoundsTransformFast(
            pxgPartTransformInverse(heightfieldTransform), worldBound);

        localBound.minimum.x *= oneOverRowScale;
        localBound.minimum.y *= oneOverHeightScale;
        localBound.minimum.z *= oneOverlColScale;

        localBound.maximum.x *= oneOverRowScale;
        localBound.maximum.y *= oneOverHeightScale;
        localBound.maximum.z *= oneOverlColScale;

        if (heightfieldShape.scale.scale.x < 0.f)
        {
            const float temp = localBound.minimum.x;
            localBound.minimum.x = localBound.maximum.x;
            localBound.maximum.x = temp;
        }

        if (heightfieldShape.scale.scale.z < 0.f)
        {
            const float swap = localBound.minimum.z;
            localBound.minimum.z = localBound.maximum.z;
            localBound.maximum.z = swap;
        }

        const uint heightfieldData = heightfieldShape.hullOrMeshPtrLo;
        const uint nbRows = pxgArenaU(heightfieldData + 0u);
        const uint nbCols = pxgArenaU(heightfieldData + 4u);
        const uint samples = heightfieldData + 8u;

        if ((localBound.minimum.x > float(nbRows - 1u)) || (localBound.minimum.z > float(nbCols - 1u))
            || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f))
        {
            return;
        }

        const uint minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
        const uint maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
        const uint minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
        const uint maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

        if ((2u * (maxColumn - minColumn) * (maxRow - minRow)) == 0u)
        {
            return;
        }

        const PxgVec3 cVolumePosShapeSpace = pxgQuatRotateInv(heightfieldTransform.q,
            cVolumePos - heightfieldTransform.p);
        const PxgVec3 particlePosShapeSpace = pxgQuatRotateInv(heightfieldTransform.q,
            currentPos - heightfieldTransform.p);

        const float miny = localBound.minimum.y;
        const float maxy = localBound.maximum.y;

        const uint columnSpan = maxColumn - minColumn;

        uint contactCounts = 0u;

        const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

        for (uint j = 0; j < totalNumProcessed; ++j)
        {
            uint triangleIdx = 0xFFFFFFFFu;

            const uint index = j / 2u;
            const uint vertexIndex =
                (minRow + index / columnSpan) * nbCols + (minColumn + index % columnSpan);
            const float h0 = pxgHfGetHeightWgsl(vertexIndex, samples);
            const float h1 = pxgHfGetHeightWgsl(vertexIndex + 1u, samples);
            const float h2 = pxgHfGetHeightWgsl(vertexIndex + nbCols, samples);
            const float h3 = pxgHfGetHeightWgsl(vertexIndex + nbCols + 1u, samples);
            const bool con0 = maxy < h0 && maxy < h1 && maxy < h2 && maxy < h3;
            const bool con1 = miny > h0 && miny > h1 && miny > h2 && miny > h3;

            if (!(con0 || con1))
            {
                const PxHeightFieldSample sample = pxgHfGetSampleWgsl(vertexIndex, samples);

                const bool isMaterial1 = (j & 1u) ? true : false;
                const uint material =
                    isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
                if (material != PXG_HF_MATERIAL_HOLE)
                {
                    triangleIdx = isMaterial1 ? ((vertexIndex << 1u) + 1u) : (vertexIndex << 1u);

                    PxgVec3 triV0;
                    PxgVec3 triV1;
                    PxgVec3 triV2;
                    pxgPartGetTriangleWgsl(triV0, triV1, triV2, 0u, triangleIdx,
                        heightfieldShape.scale, nbRows, nbCols, samples);

                    PxgVec3 normalShapeSpace;
                    float distance;
                    const bool intersect = pxgPartParticleTriangleTest(normalShapeSpace, distance,
                        particlePosShapeSpace, cVolumePosShapeSpace, cVolumeRadius, triV0, triV1,
                        triV2, enableCCD);

                    if (intersect && contactCounts < 6u)
                    {
                        const PxgVec3 normal =
                            pxgQuatRotate(heightfieldTransform.q, normalShapeSpace);
                        pxgPartTempContacts[groupThreadId.x][contactCounts++] = float4(normal.x,
                            normal.y, normal.z, distance - restDist);
                    }
                }
            }
        }

        contactCounts = min(contactCounts, 6u);
        uint contactWritten = 0u;
        if (rigidIdLo == 0xffffffffu && rigidIdHi == 0xffffffffu)
        {
            if (contactCounts != 0u)
            {
                uint contactIndex = 0u;
                if (isDiffuseParticlesThread)
                {
                    const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleSystemId, particleIndex);
                    contactIndex = pxgScratchAtomicAddU(scratchSlot, contactCounts);
                }
                else
                {
                    contactIndex =
                        pxgArenaAtomicAddU(oneWayContactCounts + particleIndex * 4u, contactCounts);
                }
                const uint endIndex = min(contactIndex + contactCounts, 12u);
                for (uint k = contactIndex, src = 0u; k < endIndex; k++, src++)
                {
                    const uint outputIndex = particleIndex + k * numParticles;
                    const float4 c = pxgPartTempContacts[groupThreadId.x][src];
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 0u, c.x);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 4u, c.y);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 8u, c.z);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 12u, c.w);
                    pxgArenaSetU(oneWayContactNodeIndices + outputIndex * 8u, rigidIdLo);
                    pxgArenaSetU(oneWayContactNodeIndices + outputIndex * 8u + 4u, rigidIdHi);
                }
            }
            contactWritten = min(contactCounts, 12u);
            pxgArenaSetU(oneWayContactCounts + particleIndex * 4u, contactWritten);
        }

        const uint remaining = contactCounts - contactWritten;
        if ((remaining > 0u) && !isDiffuseParticlesThread)
        {
            uint compressedLo;
            uint compressedHi;
            pxgPartEncodeParticleIndexWgsl(particleSystemId, particleIndex, compressedLo,
                compressedHi);

            const uint contactStartIndex = pxgArenaAtomicAddU(writer.numTotalContacts, remaining);
            const uint contactEndIndex = contactStartIndex + remaining;
            for (uint contactIndex = contactStartIndex, src = 0u; contactIndex < contactEndIndex;
                contactIndex++, src++)
            {
                const float4 contact = pxgPartTempContacts[groupThreadId.x][src];
                pxgPartWriteParticleContactWgsl(writer, contactIndex,
                    pxgVec4(contact.x, contact.y, contact.z, contact.w), compressedLo, compressedHi,
                    rigidIdLo, rigidIdHi);
            }
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sdfCollision.cuh / particleSystemMeshMidphase.cu, arena forms.

float pxgPartDoVertexSDFCollisionWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 v, out PxgVec3 dir,
    float tolerance)
{
    PxgVec3 sdfGradient = pxgPartVolumeGradWgsl(t, v);

    if (pxgNormalizeDivide(sdfGradient) == 0.0f)
        sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));

    return pxgPartSdfSampleWithGradWgsl(t, v, sdfGradient, dir, tolerance);
}

uint pxgPartFindInterestingVerticesWgsl(uint nbVertices, uint positions, PxgMeshScale scale1,
    float tolerance, PxgPartSparseSDFTextureWgsl sdfMesh1, PxgTransform aToB, inout uint startIndex,
    uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;

    if (threadIdxX == 0u)
    {
        pxgPartSdfOffset = startIndex;
        pxgPartSdfCurS = startIndex;
        pxgPartSdfNbItemsS = nbVertices;
    }

    GroupMemoryBarrierWithGroupSync();

    uint sharedIndicesCount = 0u;
    while (pxgWgUniformB(pxgPartSdfCurS < pxgPartSdfNbItemsS))
    {
        const uint ind = pxgWgUniform(pxgPartSdfCurS) + threadIdxX;
        if (threadIdxX == 0u)
            pxgPartSdfCurS += groupDim.x;

        bool addToBuffer = false;
        if (ind < nbVertices)
        {
            const PxgVec3 v =
                pxgTransformPoint(aToB, pxgFloat4ToVec3(pxgArenaLdFloat4(positions + ind * 16u)));
            const float distInSDFSpace1 =
                pxgPartSdfDistanceWgsl(sdfMesh1, pxgShape2Vertex(v, scale1.scale, scale1.rotation));
            addToBuffer = distInSDFSpace1 < tolerance;
        }

        GroupMemoryBarrierWithGroupSync();
        sharedIndicesCount = pxgPartAddIndexToBuffer(addToBuffer, ind, sharedIndicesCount,
            pxgPartSdfOffset, 1024u, numWarps, threadIdxX);
    }

    GroupMemoryBarrierWithGroupSync();

    startIndex = pxgWgUniform(startIndex != pxgPartSdfOffset ? pxgPartSdfOffset : nbVertices);

    return sharedIndicesCount;
}

// particleSystemMeshMidphase.cu: ps_sdfMeshCollisonLaunch, arena form.

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_sdfMeshCollisonLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint restDistances,
    uint gpuShapes,
    uint particleSystems,
    uint shapeToRigidRemapTable,
    PxgParticleContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.x;
    const bool isDiffuseParticlesThread = groupId.y == 1u;

    PxgShapeWgsl trimeshShape;
    PxgShapeWgsl shape;
    uint trimeshTransformId;
    uint particleTransformId;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_PARTICLE_SYSTEM, cmInputs, cmIdx,
        gpuShapes, trimeshShape, trimeshTransformId, shape, particleTransformId);

    const PxsCachedTransformWgsl trimeshTransformCached =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshTransformId * 32u);

    const float contactDist = pxgArenaF(contactDistance + trimeshTransformId * 4u) +
        pxgArenaF(contactDistance + particleTransformId * 4u);
    const float restDist = pxgArenaF(restDistances + cmIdx * 4u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshTransformId * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshTransformId * 8u + 4u);

    const uint particleSystemId = shape.particleOrSoftbodyId;
    const PxgPartParticleSystemWgsl particleSystem =
        pxgArenaLdPartParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    if (pxgWgUniformB(isDiffuseParticlesThread && (particleSystem.mMaxDiffuseParticles == 0u)))
        return;

    PxgTriangleMeshWgsl triangleMesh;
    pxgPartReadTriangleMeshWgsl(trimeshShape, triangleMesh);

    const PxgPartSparseSDFTextureWgsl sdfTexture = pxgPartSdfTextureInitializeWgsl(triangleMesh);

    uint positions;
    uint positionsPrev;
    if (isDiffuseParticlesThread)
    {
        positions = particleSystem.mDiffuseSortedPos_LifeTime;
        positionsPrev = particleSystem.mDiffuseSortedOriginPos_LifeTime;
    }
    else
    {
        positions = particleSystem.mSortedPositions_InvMass;
        positionsPrev = particleSystem.mSortedOriginPos_InvMass;
    }

    uint numParticles;
    uint oneWayContactInfos;
    uint oneWayNodeIndices;
    uint oneWayContactCounts;

    if (isDiffuseParticlesThread)
    {
        numParticles = pxgArenaU(particleSystem.mNumDiffuseParticles);
        oneWayContactInfos = particleSystem.mDiffuseOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mDiffuseOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mDiffuseOneWayContactCount;
    }
    else
    {
        numParticles = particleSystem.mNumParticles;
        oneWayContactInfos = particleSystem.mOneWayContactInfos;
        oneWayNodeIndices = particleSystem.mOneWayNodeIndex;
        oneWayContactCounts = particleSystem.mOneWayContactCount;
    }

    const float cullScale = contactDist / min(min(abs(trimeshShape.scale.scale.x),
        abs(trimeshShape.scale.scale.y)), abs(trimeshShape.scale.scale.z));

    const PxgTransform trimeshToWorld = trimeshTransformCached.transform;
    const PxgTransform particleToTrimeshTransform = pxgPartTransformInverse(trimeshToWorld);

    const bool enableCCD =
        (particleSystem.mFlags & PXG_PARTICLE_FLAG_ENABLE_SPECULATIVE_CCD) != 0u;

    if (groupThreadId.x == 0u)
    {
        pxgPartSdfCurS = 0u;
        pxgPartSdfNbItemsS = numParticles;
    }
    GroupMemoryBarrierWithGroupSync();

    while (pxgWgUniformB(pxgPartSdfCurS < pxgPartSdfNbItemsS))
    {
        uint i = pxgWgUniform(pxgPartSdfCurS);
        const uint nbFoundVertices = pxgPartFindInterestingVerticesWgsl(numParticles, positions,
            trimeshShape.scale, cullScale, sdfTexture, particleToTrimeshTransform, i,
            groupDim.x / PXG_WARP_SIZE, groupThreadId, groupDim);
        if (groupThreadId.x == 0u)
            pxgPartSdfCurS = i;
        GroupMemoryBarrierWithGroupSync();

        bool candidateContact = false;
        PxgVec3 pos = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 normal = pxgVec3(0.f, 0.f, 0.f);
        float distance = 0.f;
        float finalSep = 0.f;
        PxgVec3 posPrev = pxgVec3(0.f, 0.f, 0.f);
        float startDist;
        float m = 1.0f;

        const uint ind = groupThreadId.x < nbFoundVertices
            ? pxgPartTriangleIndicesS[groupThreadId.x] : numParticles;

        if (ind < numParticles)
        {
            pos = pxgTransformPoint(particleToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(positions + ind * 16u)));
            const PxgVec3 v = pxgShape2Vertex(pos, trimeshShape.scale.scale,
                trimeshShape.scale.rotation);

            posPrev = pxgTransformPoint(particleToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(positionsPrev + ind * 16u)));

            PxgVec3 dirPrev;
            startDist = pxgPartDoVertexSDFCollisionWgsl(sdfTexture,
                pxgShape2Vertex(posPrev, trimeshShape.scale.scale, trimeshShape.scale.rotation),
                dirPrev, cullScale);
            PxgVec3 dir;
            distance = pxgPartDoVertexSDFCollisionWgsl(sdfTexture, v, dir, cullScale);

            if (distance < cullScale || startDist < cullScale)
            {
                dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);
                dirPrev = pxgVertex2ShapeNormalVector(dirPrev, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);

                m = pxgMagnitudeSquared(dir);
                if (m > 0.0f)
                {
                    m = 1.0f / sqrt(m);
                    distance = distance * m;
                    startDist = startDist * m;
                    dir = dir * m;
                    dirPrev = dirPrev * m;
                }

                if (startDist < contactDist)
                {
                    normal = dirPrev;
                    finalSep = startDist - restDist;
                    candidateContact = true;
                }
                if (!candidateContact && distance > 0.f)
                {
                    if (distance < contactDist)
                    {
                        normal = dir;
                        finalSep = (distance - restDist) + pxgDot(normal, posPrev - pos);
                        candidateContact = true;
                    }
                }
                if (enableCCD && !candidateContact)
                {
                    if (distance < 0.f)
                    {
                        const PxgVec3 d = pxgNormalized(pos - posPrev);

                        const float displacement = -max(0.f, startDist - restDist) / pxgDot(dir, d);

                        const PxgVec3 pt = posPrev + d * displacement;

                        distance = pxgPartDoVertexSDFCollisionWgsl(sdfTexture,
                            pxgShape2Vertex(pxgTransformPoint(particleToTrimeshTransform, pt),
                                trimeshShape.scale.scale, trimeshShape.scale.rotation), dir, cullScale);
                        dir = pxgVertex2ShapeNormalVector(dir, trimeshShape.scale.scale,
                            trimeshShape.scale.rotation);
                        if (m > 0.0f)
                        {
                            distance = distance * m;
                            dir = dir * m;
                        }

                        if (distance < contactDist)
                        {
                            normal = dir;
                            finalSep = (distance - restDist) + pxgDot(normal, posPrev - pt);
                            candidateContact = true;
                        }
                    }
                }
            }
        }

        if (rigidIdLo == 0xffffffffu && rigidIdHi == 0xffffffffu)
        {
            if (candidateContact)
            {
                uint startIndex = 0u;
                if (isDiffuseParticlesThread)
                {
                    const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleSystemId, ind);
                    startIndex = pxgScratchAtomicAddU(scratchSlot, 1u);
                }
                else
                {
                    startIndex = pxgArenaAtomicAddU(oneWayContactCounts + ind * 4u, 1u);
                }

                const uint outputIndex = ind + startIndex * numParticles;
                if (startIndex < 12u)
                {
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 0u, normal.x);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 4u, normal.y);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 8u, normal.z);
                    pxgArenaSetF(oneWayContactInfos + outputIndex * 16u + 12u, finalSep);
                    pxgArenaSetU(oneWayNodeIndices + outputIndex * 8u, rigidIdLo);
                    pxgArenaSetU(oneWayNodeIndices + outputIndex * 8u + 4u, rigidIdHi);
                    candidateContact = false;
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusiveWgsl(candidateContact ? 1u : 0u,
            writer.numTotalContacts, groupDim.x / PXG_WARP_SIZE, groupThreadId.x);

        if (candidateContact && !isDiffuseParticlesThread)
        {
            normal = pxgQuatRotate(trimeshToWorld.q, normal);

            const PxgVec4 normalPen = pxgVec4(normal.x, normal.y, normal.z, finalSep);

            uint particleLo;
            uint particleHi;
            pxgPartEncodeParticleIndexWgsl(particleSystemId, ind, particleLo, particleHi);

            pxgPartWriteParticleContactWgsl(writer, contactIndex, normalPen, particleLo, particleHi,
                rigidIdLo, rigidIdHi);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sdfCollision.cuh: segment / tetrahedron SDF collision, arena forms.

float pxgPartDoSegmentSDFCollisionWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 v0, PxgVec3 v1,
    out PxgVec3 point, out PxgVec3 dir, float tolerance, out float tOut)
{
    float a = 0.0f;
    float b = 1.0f;
    float c = b - (b - a) * PXG_PART_INV_GR;
    float d = a + (b - a) * PXG_PART_INV_GR;
    for (uint iter = 0; iter < 16u; ++iter)
    {
        const PxgVec3 pC = v0 * (1.0f - c) + v1 * c;
        const float distC = pxgPartSdfDistanceWgsl(t, pC);

        const PxgVec3 pD = v0 * (1.0f - d) + v1 * d;
        const float distD = pxgPartSdfDistanceWgsl(t, pD);

        if (distC < distD)
            b = d;
        else
            a = c;

        c = b - (b - a) * PXG_PART_INV_GR;
        d = a + (b - a) * PXG_PART_INV_GR;
    }

    tOut = 0.5f * (a + b);
    const PxgVec3 p = v0 * (1.0f - tOut) + v1 * tOut;

    PxgVec3 sdfGradient = pxgPartVolumeGradWgsl(t, p);
    if (pxgNormalizeDivide(sdfGradient) == 0.0f)
        sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));

    point = p;
    return pxgPartSdfSampleWithGradWgsl(t, p, sdfGradient, dir, tolerance);
}

float pxgPartDoTetrahedronSDFCollisionWgsl(PxgPartSparseSDFTextureWgsl t, PxgVec3 v0, PxgVec3 v1,
    PxgVec3 v2, PxgVec3 v3, out PxgVec3 point, out PxgVec3 dir, float tolerance)
{
    const PxgVec3 center = (v0 + v1 + v2 + v3) * 0.25f;
    PxgVec3 p = center;

    float dist = pxgPartSdfDistanceWgsl(t, p);

    const float d0 = pxgPartSdfDistanceWgsl(t, v0);
    const float d1 = pxgPartSdfDistanceWgsl(t, v1);
    const float d2 = pxgPartSdfDistanceWgsl(t, v2);
    const float d3 = pxgPartSdfDistanceWgsl(t, v3);

    PxgVec4 uvw = pxgVec4(0.f, 0.f, 0.f, 0.f);

    if (d0 < d1 && d0 < d2 && d0 < d3 && d0 < dist)
    {
        dist = d0;
        p = v0;
        uvw.x = 1.f;
    }
    else if (d1 < d2 && d1 < d3 && d1 < dist)
    {
        dist = d1;
        p = v1;
        uvw.y = 1.f;
    }
    else if (d2 < d3 && d2 < dist)
    {
        dist = d2;
        p = v2;
        uvw.z = 1.f;
    }
    else if (d3 < dist)
    {
        dist = d3;
        p = v3;
        uvw.w = 1.f;
    }
    else
        uvw = pxgVec4(0.25f, 0.25f, 0.25f, 0.25f);

    const float difference = sqrt(max(max(pxgMagnitudeSquared(v0 - p), pxgMagnitudeSquared(v1 - p)),
        max(pxgMagnitudeSquared(v2 - p), pxgMagnitudeSquared(v3 - p))));

    const float eps = 1e-4;
    const float toleranceSq = 1e-3f * 1e-3f;

    PxgVec3 sdfGradient;
    float step = 1.f / (2.f * difference);

    for (uint iter = 0; iter < 16u; ++iter)
    {
        sdfGradient = pxgPartVolumeGradWgsl(t, p);

        if (pxgNormalizeDivide(sdfGradient) == 0.0f)
            sdfGradient = pxgNormalized(pxgVec3(0.5448762f, 0.672269f, 0.398825f));

        const float dfdu = pxgDot(sdfGradient, v0 - p);
        const float dfdv = pxgDot(sdfGradient, v1 - p);
        const float dfdw = pxgDot(sdfGradient, v2 - p);
        const float dfd4 = pxgDot(sdfGradient, v3 - p);

        PxgVec4 newUVW = uvw;

        newUVW.x -= step * dfdu;
        newUVW.y -= step * dfdv;
        newUVW.z -= step * dfdw;
        newUVW.w -= step * dfd4;

        step = step * 0.8f;

        if (((newUVW.x <= -eps || newUVW.x >= 1.f + eps) || (newUVW.y <= -eps || newUVW.y >= 1.f + eps) ||
            (newUVW.z <= -eps || newUVW.z >= 1.f + eps) || (newUVW.w <= -eps || newUVW.w >= 1.f + eps)))
        {
            const PxgVec3 cp = pxgPartClosestPtPointTetrahedron(
                pxgVec3(newUVW.x, newUVW.y, newUVW.z), pxgVec3(1.0f, 0.0f, 0.0f),
                pxgVec3(0.0f, 1.0f, 0.0f), pxgVec3(0.f, 0.f, 1.f), pxgVec3(0.0f, 0.0f, 0.0f));
            newUVW.x = cp.x;
            newUVW.y = cp.y;
            newUVW.z = cp.z;
            newUVW.w = 1.0f - cp.x - cp.y - cp.z;
        }

        p = v0 * newUVW.x + v1 * newUVW.y + v2 * newUVW.z + v3 * newUVW.w;

        const PxgVec3 duvw = pxgVec3(uvw.x - newUVW.x, uvw.y - newUVW.y, uvw.z - newUVW.z);
        const float dw = uvw.w - newUVW.w;
        if (pxgMagnitudeSquared(duvw) + dw * dw < toleranceSq)
            break;

        uvw = newUVW;
    }

    sdfGradient = pxgPartVolumeGradWgsl(t, p);

    point = p;

    dist = pxgPartSdfSampleWithGradWgsl(t, p, sdfGradient, dir, tolerance);
    return dist;
}

uint pxgPartFindInterestingTetsWgsl(uint nbTets, uint tetIndices, uint tetVerts,
    PxgMeshScale scale1, float tolerance, PxgPartSparseSDFTextureWgsl sdfMesh1, PxgTransform aToB,
    inout uint startIndex, uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;

    if (threadIdxX == 0u)
    {
        pxgPartSdfOffset = startIndex;
        pxgPartSdfCurS = startIndex;
        pxgPartSdfNbItemsS = nbTets;
    }

    GroupMemoryBarrierWithGroupSync();

    uint sharedIndicesCount = 0u;
    while (pxgWgUniformB(pxgPartSdfCurS < pxgPartSdfNbItemsS))
    {
        const uint ind = pxgWgUniform(pxgPartSdfCurS) + threadIdxX;
        if (threadIdxX == 0u)
            pxgPartSdfCurS += groupDim.x;

        bool addToBuffer = false;
        if (ind < nbTets)
        {
            const uint4 tet = pxgArenaLdUint4(tetIndices + ind * 16u);
            const PxgVec3 a =
                pxgTransformPoint(aToB, pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.x * 16u)));
            const PxgVec3 b =
                pxgTransformPoint(aToB, pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.y * 16u)));
            const PxgVec3 c =
                pxgTransformPoint(aToB, pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.z * 16u)));
            const PxgVec3 d =
                pxgTransformPoint(aToB, pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.w * 16u)));

            const PxgVec3 centroid = (a + b + c + d) * 0.25f;

            const float distInSDFSpace1 =
                pxgPartSdfDistanceWgsl(sdfMesh1, pxgShape2Vertex(centroid, scale1.scale,
                    scale1.rotation));

            float boundingSphereRadius = sqrt(max(
                max(pxgMagnitudeSquared(a - centroid), pxgMagnitudeSquared(b - centroid)),
                max(pxgMagnitudeSquared(c - centroid), pxgMagnitudeSquared(d - centroid))));

            boundingSphereRadius /= min(scale1.scale.x, min(scale1.scale.y, scale1.scale.z));
            addToBuffer = distInSDFSpace1 < (boundingSphereRadius + tolerance);
        }

        GroupMemoryBarrierWithGroupSync();
        sharedIndicesCount = pxgPartAddIndexToBuffer(addToBuffer, ind, sharedIndicesCount,
            pxgPartSdfOffset, 1024u, numWarps, threadIdxX);
    }

    GroupMemoryBarrierWithGroupSync();

    startIndex = pxgWgUniform(startIndex != pxgPartSdfOffset ? pxgPartSdfOffset : nbTets);

    return sharedIndicesCount;
}

bool pxgPartFindRigidWgsl(uint pairs, uint nbPairs, uint rigidIdLo, uint rigidIdHi,
    uint compressedParticleId)
{
    uint l = 0u;
    uint r = nbPairs;
    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const uint p0Lo = pxgArenaU(pairs + mid * 32u + 0u);
        const uint p0Hi = pxgArenaU(pairs + mid * 32u + 4u);
        const uint p1Lo = pxgArenaU(pairs + mid * 32u + 8u);
        const uint p1Hi = pxgArenaU(pairs + mid * 32u + 12u);
        const uint p2 = pxgArenaU(pairs + mid * 32u + 16u);

        int cmp = 0;
        if (p0Lo < rigidIdLo || (p0Lo == rigidIdLo && p0Hi < rigidIdHi))
            cmp = -1;
        else if (p0Lo > rigidIdLo || (p0Lo == rigidIdLo && p0Hi > rigidIdHi))
            cmp = 1;
        else if (p1Lo < compressedParticleId)
            cmp = -1;
        else if (p1Lo > compressedParticleId)
            cmp = 1;
        else if (p1Hi != 0u || p2 > 0u)
            cmp = 1;

        if (cmp == 0 || (p0Lo == rigidIdLo && p0Hi == rigidIdHi && p1Lo == compressedParticleId &&
                            p1Hi == 0u))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

// ---------------------------------------------------------------------------
// softbodySoftbodyMidPhase.cu: sb_sdfMeshMidphaseGeneratePairsLaunch, arena form.

[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_sdfMeshMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint restDistance,
    uint gpuShapes,
    uint softbodies,
    uint shapeToRigidRemapTable,
    uint filterPairs,
    uint nbFilterPairs,
    PxgPartFEMContactWriterWgsl writer,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.x;

    PxgShapeWgsl softbodyShape;
    PxgShapeWgsl trimeshShape;
    uint softbodyCacheRef;
    uint trimeshCacheRef;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, softbodyShape, softbodyCacheRef, trimeshShape, trimeshCacheRef);

    const PxsCachedTransformWgsl trimeshTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);

    const uint rigidIdLo = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u);
    const uint rigidIdHi = pxgArenaU(shapeToRigidRemapTable + trimeshCacheRef * 8u + 4u);

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;

    const PxgSoftBodyWgsl softbody =
        pxgArenaLdSoftBodyWgsl(softbodies + softbodyShape.particleOrSoftbodyId * 432u);

    PxgTriangleMeshWgsl triangleMesh;
    pxgPartReadTriangleMeshWgsl(trimeshShape, triangleMesh);

    const PxgPartSparseSDFTextureWgsl sdfTexture = pxgPartSdfTextureInitializeWgsl(triangleMesh);

    const float worldContactDist = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
        pxgArenaF(contactDistance + trimeshCacheRef * 4u);
    const float cullScale = worldContactDist / min(min(abs(trimeshScale.scale.x),
        abs(trimeshScale.scale.y)), abs(trimeshScale.scale.z));

    const float restDist = pxgArenaF(restDistance + cmIdx * 4u);

    const uint nbTets = softbody.mNumTets;

    const PxgTransform softbodyToTrimeshTransform = pxgPartTransformInverse(trimeshToWorld);

    const uint tetIndices = softbody.mTetIndices;
    const uint tetVerts = softbody.mPosition_InvMass;

    if (groupThreadId.x == 0u)
    {
        pxgPartSdfCurS = 0u;
        pxgPartSdfNbItemsS = nbTets;
    }
    GroupMemoryBarrierWithGroupSync();

    while (pxgWgUniformB(pxgPartSdfCurS < pxgPartSdfNbItemsS))
    {
        uint i = pxgWgUniform(pxgPartSdfCurS);
        const uint nbFoundTets = pxgPartFindInterestingTetsWgsl(nbTets, tetIndices, tetVerts,
            trimeshShape.scale, cullScale, sdfTexture, softbodyToTrimeshTransform, i,
            groupDim.x / PXG_WARP_SIZE, groupThreadId, groupDim);
        if (groupThreadId.x == 0u)
            pxgPartSdfCurS = i;
        GroupMemoryBarrierWithGroupSync();

        const uint ind = groupThreadId.x < nbFoundTets
            ? pxgPartTriangleIndicesS[groupThreadId.x] : nbTets;

        float sep = 0.f;
        PxgVec3 contactDir = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 contactPos = pxgVec3(0.f, 0.f, 0.f);
        bool candidateContact = false;
        uint pairId1 = 0u;

        if (ind < nbTets)
        {
            const uint4 tet = pxgArenaLdUint4(tetIndices + ind * 16u);
            const PxgVec3 v0 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.x * 16u))), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v1 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.y * 16u))), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v2 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.z * 16u))), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);
            const PxgVec3 v3 = pxgShape2Vertex(pxgTransformPoint(softbodyToTrimeshTransform,
                pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tet.w * 16u))), trimeshShape.scale.scale,
                trimeshShape.scale.rotation);

            sep = pxgPartDoTetrahedronSDFCollisionWgsl(sdfTexture, v0, v1, v2, v3, contactPos,
                contactDir, cullScale);

            if (sep < cullScale)
            {
                contactDir = pxgVertex2ShapeNormalVector(contactDir, trimeshShape.scale.scale,
                    trimeshShape.scale.rotation);
                float m = pxgMagnitudeSquared(contactDir);

                if (m > 0.0f)
                {
                    m = 1.0f / sqrt(m);
                    sep = sep * m;
                    contactDir = contactDir * m;
                }

                candidateContact = sep < worldContactDist;

                if (candidateContact)
                {
                    contactPos = pxgTransformPoint(trimeshToWorld,
                        pxgVertex2Shape(contactPos, trimeshShape.scale.scale,
                            trimeshShape.scale.rotation));

                    contactDir = pxgQuatRotate(trimeshToWorld.q, contactDir);

                    pairId1 = pxgPartEncodeSoftBodyIndex(softbodyShape.particleOrSoftbodyId, ind);
                    if (pxgPartFindRigidWgsl(filterPairs, nbFilterPairs, rigidIdLo, rigidIdHi,
                            pairId1))
                        candidateContact = false;
                }
            }
        }

        const uint contactIndex = pxgPartGlobalScanExclusiveWgsl(candidateContact ? 1u : 0u,
            writer.totalContactCount, groupDim.x / PXG_WARP_SIZE, groupThreadId.x);

        if (candidateContact)
        {
            pxgPartWriteFemContactNoBarycentricWgsl(writer, contactIndex,
                float4(contactPos.x, contactPos.y, contactPos.z, restDist),
                float4(contactDir.x, contactDir.y, contactDir.z, sep), rigidIdLo, rigidIdHi, pairId1,
                rigidIdLo, rigidIdHi);
        }
    }
}
#endif


#endif
