// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/bv32Traversal.cuh plus the midphase
// kernels that drive it.
//
// `bv32TreeTraversal` in the reference separates a per-warp `__shared__` stack
// write from its read with `__syncwarp()`. Slang has no warp barrier and
// `AllMemoryBarrierWithWaveSync()` is `__threadfence_block()` (a fence, not an execution
// barrier), so the traversal is restructured instead:
//
//   * The loop bound is made block-uniform (`pxgBv32WarpActive`), so every warp
//     in the block reaches the same `GroupMemoryBarrierWithGroupSync()`.
//   * The pop is resolved with `WaveShuffle` whenever the current iteration
//     pushed a child, so the same-iteration write/read pair never touches
//     shared memory. Only the "no child was pushed" case reads the stack, and
//     that value was written in an earlier iteration, which the loop barrier
//     orders.
//
// This file is its own translation unit (`pxg_np_bv32_common.slang`) so it can
// be developed in parallel with the convex/triangle layer.

#ifndef PXG_NP_BV32_SLANG_H
#define PXG_NP_BV32_SLANG_H

#include "pxg_np_reduction.slang"
#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"

// Upper bound on the warps per block used by the midphase launches.
static const uint PXG_BV32_MAX_WARPS = 8u;
// Per-warp DFS stack. The reference sizes this as 32 * tree depth.
static const uint PXG_BV32_STACK_SIZE = 320u;

groupshared int pxgBv32NodeStack[PXG_BV32_MAX_WARPS * PXG_BV32_STACK_SIZE];
groupshared uint pxgBv32WarpActive[PXG_BV32_MAX_WARPS];

// ---------------------------------------------------------------------------
// PxPlane mirror (foundation/PxPlane.h).

struct PxgPlane
{
    PxgVec3 n;
    float d;
};

// PxPlane(p0, p1, p2)
PxgPlane pxgPlaneFromPoints(PxgVec3 p0, PxgVec3 p1, PxgVec3 p2)
{
    PxgPlane p;
    p.n = pxgNormalized(pxgCross(p1 - p0, p2 - p0));
    p.d = -pxgDot(p0, p.n);
    return p;
}

float pxgPlaneDistance(PxgPlane p, PxgVec3 v) { return pxgDot(p.n, v) + p.d; }

// ---------------------------------------------------------------------------
// GuIntersectionTriangleBoxRef.h

bool pxgPlaneBoxOverlap(PxgVec3 normal, float d, PxgVec3 maxbox)
{
    PxgVec3 vmin;
    PxgVec3 vmax;

    vmin.x = normal.x > 0.0f ? -maxbox.x : maxbox.x;
    vmax.x = normal.x > 0.0f ? maxbox.x : -maxbox.x;
    vmin.y = normal.y > 0.0f ? -maxbox.y : maxbox.y;
    vmax.y = normal.y > 0.0f ? maxbox.y : -maxbox.y;
    vmin.z = normal.z > 0.0f ? -maxbox.z : maxbox.z;
    vmax.z = normal.z > 0.0f ? maxbox.z : -maxbox.z;

    if (pxgDot(normal, vmin) + d > 0.0f)
        return false;
    if (pxgDot(normal, vmax) + d >= 0.0f)
        return true;
    return false;
}

// Gu::intersectTriangleBox_RefImpl<bDoVertexChecks>
bool pxgIntersectTriangleBoxRefImpl(bool bDoVertexChecks, PxgVec3 boxcenter, PxgVec3 extents,
    PxgVec3 tp0, PxgVec3 tp1, PxgVec3 tp2)
{
    const PxgVec3 v0 = tp0 - boxcenter;
    const PxgVec3 v1 = tp1 - boxcenter;
    const PxgVec3 v2 = tp2 - boxcenter;

    if (bDoVertexChecks)
    {
        if (abs(v0.x) <= extents.x && abs(v0.y) <= extents.y && abs(v0.z) <= extents.z)
            return true;
        if (abs(v1.x) <= extents.x && abs(v1.y) <= extents.y && abs(v1.z) <= extents.z)
            return true;
        if (abs(v2.x) <= extents.x && abs(v2.y) <= extents.y && abs(v2.z) <= extents.z)
            return true;
    }

    const PxgVec3 e0 = v1 - v0;
    const PxgVec3 e1 = v2 - v1;
    const PxgVec3 e2 = v0 - v2;

    float minimum;
    float maximum;
    float rad;
    float p0;
    float p1;
    float p2;

    // Bullet 3: test the 9 tests first.
    float fex = abs(e0.x);
    float fey = abs(e0.y);
    float fez = abs(e0.z);

    // AXISTEST_X01(e0.z, e0.y, fez, fey)
    p0 = e0.z * v0.y - e0.y * v0.z;
    p2 = e0.z * v2.y - e0.y * v2.z;
    minimum = min(p0, p2);
    maximum = max(p0, p2);
    rad = fez * extents.y + fey * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Y02(e0.z, e0.x, fez, fex)
    p0 = -e0.z * v0.x + e0.x * v0.z;
    p2 = -e0.z * v2.x + e0.x * v2.z;
    minimum = min(p0, p2);
    maximum = max(p0, p2);
    rad = fez * extents.x + fex * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Z12(e0.y, e0.x, fey, fex)
    p1 = e0.y * v1.x - e0.x * v1.y;
    p2 = e0.y * v2.x - e0.x * v2.y;
    minimum = min(p1, p2);
    maximum = max(p1, p2);
    rad = fey * extents.x + fex * extents.y;
    if (minimum > rad || maximum < -rad)
        return false;

    fex = abs(e1.x);
    fey = abs(e1.y);
    fez = abs(e1.z);

    // AXISTEST_X01(e1.z, e1.y, fez, fey)
    p0 = e1.z * v0.y - e1.y * v0.z;
    p2 = e1.z * v2.y - e1.y * v2.z;
    minimum = min(p0, p2);
    maximum = max(p0, p2);
    rad = fez * extents.y + fey * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Y02(e1.z, e1.x, fez, fex)
    p0 = -e1.z * v0.x + e1.x * v0.z;
    p2 = -e1.z * v2.x + e1.x * v2.z;
    minimum = min(p0, p2);
    maximum = max(p0, p2);
    rad = fez * extents.x + fex * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Z0(e1.y, e1.x, fey, fex)
    p0 = e1.y * v0.x - e1.x * v0.y;
    p1 = e1.y * v1.x - e1.x * v1.y;
    minimum = min(p0, p1);
    maximum = max(p0, p1);
    rad = fey * extents.x + fex * extents.y;
    if (minimum > rad || maximum < -rad)
        return false;

    fex = abs(e2.x);
    fey = abs(e2.y);
    fez = abs(e2.z);

    // AXISTEST_X2(e2.z, e2.y, fez, fey)
    p0 = e2.z * v0.y - e2.y * v0.z;
    p1 = e2.z * v1.y - e2.y * v1.z;
    minimum = min(p0, p1);
    maximum = max(p0, p1);
    rad = fez * extents.y + fey * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Y1(e2.z, e2.x, fez, fex)
    p0 = -e2.z * v0.x + e2.x * v0.z;
    p1 = -e2.z * v1.x + e2.x * v1.z;
    minimum = min(p0, p1);
    maximum = max(p0, p1);
    rad = fez * extents.x + fex * extents.z;
    if (minimum > rad || maximum < -rad)
        return false;

    // AXISTEST_Z12(e2.y, e2.x, fey, fex)
    p1 = e2.y * v1.x - e2.x * v1.y;
    p2 = e2.y * v2.x - e2.x * v2.y;
    minimum = min(p1, p2);
    maximum = max(p1, p2);
    rad = fey * extents.x + fex * extents.y;
    if (minimum > rad || maximum < -rad)
        return false;

    // Bullet 1: test overlap in the {x,y,z}-directions.
    minimum = min(v0.x, min(v1.x, v2.x));
    maximum = max(v0.x, max(v1.x, v2.x));
    if (minimum > extents.x || maximum < -extents.x)
        return false;

    minimum = min(v0.y, min(v1.y, v2.y));
    maximum = max(v0.y, max(v1.y, v2.y));
    if (minimum > extents.y || maximum < -extents.y)
        return false;

    minimum = min(v0.z, min(v1.z, v2.z));
    maximum = max(v0.z, max(v1.z, v2.z));
    if (minimum > extents.z || maximum < -extents.z)
        return false;

    // Bullet 2: test if the box intersects the plane of the triangle.
    const PxgVec3 normal = pxgCross(e0, e1);
    const float d = -pxgDot(normal, v0);
    if (!pxgPlaneBoxOverlap(normal, d, extents))
        return false;

    return true;
}

// ---------------------------------------------------------------------------
// midphaseAllocate.cuh (bv32-local copies so this translation unit stays
// independent of pxg_np_convexmidphase.slang).

uint pxgBv32PairMemRequirement()
{
    return 16u + 16u + 4u + 4u + 4u + 4u + 8u;
}

uint pxgBv32CalculateMaxPairs(uint stackSizeBytes, uint numContactManagers)
{
    const uint afterPairPadding = 3u * (pxgBv32PairMemRequirement() - 8u);
    const uint afterTriangleIndexPadding = numContactManagers * 6u * 4u;
    const uint additionalPadding = afterPairPadding + afterTriangleIndexPadding;
    return (stackSizeBytes - additionalPadding) / pxgBv32PairMemRequirement();
}

// ---------------------------------------------------------------------------
// PxBounds3 / PxMeshScale helpers (bv32-local copies).

PxgBounds3 pxgBv32BoundsBasisExtent(PxgVec3 center, PxgMat33 basis, PxgVec3 extent)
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

PxgVec3 pxgBv32BoundsCenter(PxgBounds3 b) { return (b.minimum + b.maximum) * 0.5f; }
PxgVec3 pxgBv32BoundsExtents(PxgBounds3 b) { return (b.maximum - b.minimum) * 0.5f; }

PxgBounds3 pxgBv32BoundsTransformFast(PxgMat33 m, PxgBounds3 b)
{
    return pxgBv32BoundsBasisExtent(pxgMat33Transform(m, pxgBv32BoundsCenter(b)), m,
        pxgBv32BoundsExtents(b));
}

PxgBounds3 pxgBv32BoundsFattenFast(PxgBounds3 b, float distance)
{
    PxgBounds3 r;
    r.minimum = b.minimum - pxgVec3(distance, distance, distance);
    r.maximum = b.maximum + pxgVec3(distance, distance, distance);
    return r;
}

// PxMeshScale::toMat33()
PxgMat33 pxgBv32MeshScaleToMat33(PxgMeshScale s)
{
    const PxgMat33 rot = pxgMat33FromQuat(s.rotation);
    PxgMat33 trans = pxgMat33Transpose(rot);
    trans.column0 = trans.column0 * s.scale.x;
    trans.column1 = trans.column1 * s.scale.y;
    trans.column2 = trans.column2 * s.scale.z;
    return pxgMat33Multiply(trans, rot);
}

// PxMeshScale::getInverse()
PxgMeshScale pxgBv32MeshScaleInverse(PxgMeshScale s)
{
    PxgMeshScale r;
    r.scale = pxgVec3(1.0f / s.scale.x, 1.0f / s.scale.y, 1.0f / s.scale.z);
    r.rotation = s.rotation;
    return r;
}

PxgTransform pxgBv32TransformIdentity()
{
    PxgTransform t;
    t.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    t.p = pxgVec3(0.f, 0.f, 0.f);
    return t;
}

PxgMeshScale pxgBv32MeshScaleIdentity()
{
    PxgMeshScale s;
    s.scale = pxgVec3(1.f, 1.f, 1.f);
    s.rotation = pxgQuat(0.f, 0.f, 0.f, 1.f);
    return s;
}

PxgBounds3 pxgBv32BoundsEmpty()
{
    PxgBounds3 b;
    b.minimum = pxgVec3(3.402823466e+38f, 3.402823466e+38f, 3.402823466e+38f);
    b.maximum = pxgVec3(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
    return b;
}

// PxBounds3::intersects(const PxBounds3&)
bool pxgBv32BoundsIntersect(PxgBounds3 a, PxgBounds3 b)
{
    return !(b.minimum.x > a.maximum.x || b.maximum.x < a.minimum.x ||
        b.minimum.y > a.maximum.y || b.maximum.y < a.minimum.y ||
        b.minimum.z > a.maximum.z || b.maximum.z < a.minimum.z);
}

// deformableCollision.cuh: tetBoundingBox
PxgBounds3 pxgBv32TetBoundingBox(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 v3)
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

// deformableCollision.cuh: triBoundingBox
PxgBounds3 pxgBv32TriBoundingBox(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    PxgBounds3 r;
    r.minimum = pxgVec3(min(min(v0.x, v1.x), v2.x), min(min(v0.y, v1.y), v2.y),
        min(min(v0.z, v1.z), v2.z));
    r.maximum = pxgVec3(max(max(v0.x, v1.x), v2.x), max(max(v0.y, v1.y), v2.y),
        max(max(v0.z, v1.z), v2.z));
    return r;
}

// PxTransform::transformInv(const PxTransform& src)
PxgTransform pxgTransformInvTransform(PxgTransform t, PxgTransform src)
{
    const PxgQuat qinv = pxgQuatConjugate(t.q);
    PxgTransform r;
    r.p = pxgQuatRotate(qinv, src.p - t.p);
    r.q = qinv * src.q;
    return r;
}

// ---------------------------------------------------------------------------
// bv32Traversal.cuh

interface PxgBv32Traverser
{
    // Called on leaf nodes. `primitiveIndex` is 0xFFFFFFFF when the lane has no
    // primitive to check. A full warp participates.
    [mutating] void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp);
    // Called to decide whether the traversal descends into a child box.
    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx);
};

// `numWarps` must equal the block's y extent; `warpId` is the y index.
void pxgBv32TreeTraversal<T : PxgBv32Traverser>(PxgBV32DataPacked* bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    const uint idxInWarp = WaveGetLaneIndex();

    // Publish the per-warp state so the loop bound is block-uniform.
    if (idxInWarp == 0u)
        pxgBv32WarpActive[warpId] = active ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = active;

    for (;;)
    {
        uint anyActive = 0u;
        for (uint w = 0u; w < numWarps; ++w)
            anyActive |= pxgBv32WarpActive[w];

        if (anyActive == 0u)
            break;

        if (pxgBv32WarpActive[warpId] != 0u)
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
                    mn = pxgVec3(node.mMin[idxInWarp].x, node.mMin[idxInWarp].y, node.mMin[idxInWarp].z);
                    mx = pxgVec3(node.mMax[idxInWarp].x, node.mMax[idxInWarp].y, node.mMax[idxInWarp].z);
                }

                const bool intersect = callback.intersectBoxFullWarp(hasBox, mn, mx);

                // Masking with 0xFFFFFFC0 clears the 6 lowest bits so the leaf
                // marker (idxInWarp << 1 | 1) can be masked in.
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
                    pxgBv32NodeStack[stackBase + nbStack + offset] = int(currentIndex);

                nbStack += validCount;

                pushed = validCount > 0u;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
            }

            // Pop. When this iteration pushed, the new top is the last value
            // pushed, so broadcast it from that lane instead of re-reading
            // shared memory (which would race with the write above).
            const uint shuffled = pxgShfl(pushedValue, pushLane);
            const uint stacked = uint(pxgBv32NodeStack[stackBase + (nbStack > 0u ? nbStack - 1u : 0u)]);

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
                pxgBv32WarpActive[warpId] = 0u;
        }

        // Separates this iteration's stack writes from the next read and
        // publishes pxgBv32WarpActive. Every warp in the block reaches it.
        GroupMemoryBarrierWithGroupSync();
    }
}

// Copies `stackItemToPush` into `stackPtr` at the next warp-wide free slot.
void pxgBv32PushOntoStackFullWarp(bool threadPushesElement, uint* atomicCounter,
    uint4* stackPtr, uint stackSize, uint4 stackItemToPush)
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

#if PXG_WGSL
void pxgBv32PushOntoStackFullWarpWgsl(bool threadPushesElement, uint atomicCounter,
    uint stackPtr, uint stackSize, uint4 stackItemToPush, uint idxInWarp)
{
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

void pxgBv32PushOntoStackFullWarpScratchWgsl(bool threadPushesElement, uint scratchSlot,
    uint stackPtr, uint stackSize, uint4 stackItemToPush, uint idxInWarp)
{
    const uint resultWarp = pxgBallot(threadPushesElement);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgScratchAtomicAddU(scratchSlot, validCount);

    const uint stackIndex = pxgShfl(startIndex, 0u) + offset;

    if (threadPushesElement && (stackIndex < stackSize))
        pxgArenaStUint4(stackPtr + stackIndex * 16u, stackItemToPush);
}
#endif

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu

struct PxgBv32MidphaseTraverser : PxgBv32Traverser
{
    PxgVec3 pMin;
    PxgVec3 pMax;
    PxgVec3 shapeCoMInTrimeshVertexSpace;
    uint4* stackBasePtr;
    uint* nbPairsFound;
    uint cmIdx;
    uint shapeMeshIndex;
    uint maxPairs;

    PxgVec3 center;
    PxgVec3 inflatedExtents;
    PxgTransform meshToWorld;
    PxgMeshScale trimeshScale;
    PxgBV32DataPacked* bv32PackedNodes;
    float4* trimeshVerts;
    uint4* trimeshTriIndices;

    uint nbPairsPerCM;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        bool primitiveIntersects = false;
        if (primitiveIndex != 0xffffffffu)
        {
            const uint4 triIdx = trimeshTriIndices[primitiveIndex];

            const PxgVec3 triV0 = pxgFloat4ToVec3(trimeshVerts[triIdx.x]);
            const PxgVec3 triV1 = pxgFloat4ToVec3(trimeshVerts[triIdx.y]);
            const PxgVec3 triV2 = pxgFloat4ToVec3(trimeshVerts[triIdx.z]);

            const PxgPlane triPlane = pxgPlaneFromPoints(triV0, triV1, triV2);

            if (pxgPlaneDistance(triPlane, shapeCoMInTrimeshVertexSpace) >= 0.f)
            {
                const PxgVec3 worldSpaceP0 = pxgTransformPoint(meshToWorld,
                    pxgVertex2Shape(triV0, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 worldSpaceP1 = pxgTransformPoint(meshToWorld,
                    pxgVertex2Shape(triV1, trimeshScale.scale, trimeshScale.rotation));
                const PxgVec3 worldSpaceP2 = pxgTransformPoint(meshToWorld,
                    pxgVertex2Shape(triV2, trimeshScale.scale, trimeshScale.rotation));

                primitiveIntersects = pxgIntersectTriangleBoxRefImpl(true, center, inflatedExtents,
                    worldSpaceP0, worldSpaceP1, worldSpaceP2);
            }
        }

        const uint resultWarp = pxgBallot(primitiveIntersects);
        const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
        uint validCount = countbits(resultWarp);

        uint prevNbPairs = 0xffffffffu;
        if (idxInWarp == 0u && validCount > 0u)
            prevNbPairs = pxgAtomicAddU32(nbPairsFound, validCount);

        prevNbPairs = pxgShfl(prevNbPairs, 0u);

        if (primitiveIntersects && ((prevNbPairs + offset) < maxPairs))
        {
            stackBasePtr[prevNbPairs + offset] = uint4(cmIdx, primitiveIndex,
                nbPairsPerCM + offset, shapeMeshIndex);
        }

        if ((validCount > 0u) && ((validCount + prevNbPairs) >= maxPairs))
            validCount = max(maxPairs, prevNbPairs) - prevNbPairs;

        nbPairsPerCM += validCount;
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            return !(mn.x > pMax.x || pMin.x > mx.x || mn.y > pMax.y || pMin.y > mx.y ||
                mn.z > pMax.z || pMin.z > mx.z);
        }
        return false;
    }
};

void pxgBv32MidphaseCore(uint numNPWorkItems, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, PxgBounds3* bounds,
    float* contactDistance, PxgShape* gpuShapes, PxgConvexMeshPair* cvxTrimeshPair,
    PxgPersistentContactMultiManifold* multiManifolds, PxsContactManagerOutput* cmOutputs,
    uint8_t* stackPtr, uint* stackOffset, uint* midphasePairsNum, uint* midphasePairsNumPadded,
    uint maxPairs, uint3 groupThreadId, uint3 groupId, uint3 groupDim)
{
    const uint idxInWarp = groupThreadId.x;
    const uint warpIdx = groupThreadId.y;
    const uint cmIdx = warpIdx + groupId.x * groupDim.y;

    const bool active = cmIdx < numNPWorkItems;

    PxgBv32MidphaseTraverser t;
    t.pMin = pxgVec3(0.f, 0.f, 0.f);
    t.pMax = pxgVec3(0.f, 0.f, 0.f);
    t.shapeCoMInTrimeshVertexSpace = pxgVec3(0.f, 0.f, 0.f);
    t.stackBasePtr = (uint4*)stackPtr;
    t.nbPairsFound = stackOffset;
    t.cmIdx = cmIdx;
    t.shapeMeshIndex = 0u;
    t.maxPairs = maxPairs;
    t.center = pxgVec3(0.f, 0.f, 0.f);
    t.inflatedExtents = pxgVec3(0.f, 0.f, 0.f);
    t.meshToWorld = pxgBv32TransformIdentity();
    t.trimeshScale = pxgBv32MeshScaleIdentity();
    t.bv32PackedNodes = (PxgBV32DataPacked*)0;
    t.trimeshVerts = (float4*)0;
    t.trimeshTriIndices = (uint4*)0;
    t.nbPairsPerCM = 0u;

    bool fullContactGen = false;
    PxgTransform shapeToMeshNoScale = pxgBv32TransformIdentity();
    uint shapeMaterialIndex = 0u;
    uint trimeshMaterialIndex = 0u;

    if (active)
    {
        PxgContactManagerInput npWorkItem;
        pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

        uint transformCacheRef0 = npWorkItem.transformCacheRef0;
        uint transformCacheRef1 = npWorkItem.transformCacheRef1;
        uint shapeRef0 = npWorkItem.shapeRef0;
        uint shapeRef1 = npWorkItem.shapeRef1;

        const bool swap = gpuShapes[shapeRef0].type == PXG_GEOMETRY_TRIANGLEMESH;

        if (swap)
        {
            pxgSwapU32(transformCacheRef0, transformCacheRef1);
            pxgSwapU32(shapeRef0, shapeRef1);
        }

        PxgShape shape;
        pxgShapeReadWarp(shape, gpuShapes + shapeRef0);

        PxsCachedTransform transformCached;
        PxsCachedTransform trimeshTransformCached;
        pxgCachedTransformReadWarp(transformCached, transformCache + transformCacheRef0);
        pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + transformCacheRef1);

        shapeToMeshNoScale = pxgTransformInvTransform(trimeshTransformCached.transform,
            transformCached.transform);

        float ratio;
        float minMargin;
        float breakingThresholdRatio;
        if (shape.type == PXG_GEOMETRY_SPHERE)
        {
            minMargin = shape.scale.scale.x;
            ratio = 0.02f;
            breakingThresholdRatio = 0.05f;
        }
        else if (shape.type == PXG_GEOMETRY_CAPSULE)
        {
            minMargin = shape.scale.scale.y;
            ratio = 0.02f;
            breakingThresholdRatio = 0.05f;
        }
        else
        {
            uint8_t* hullPtr = (uint8_t*)shape.hullOrMeshPtr;

            const float4 extents4_f = *(float4*)(hullPtr + 16u * 2u);
            minMargin = pxgCalculatePCMConvexMargin(extents4_f, shape.scale.scale, toleranceLength);
            ratio = 0.2f;
            breakingThresholdRatio = 0.8f;
        }

        bool lostContacts = false;

        const bool invalidate = pxgInvalidateManifold(shapeToMeshNoScale, multiManifolds + cmIdx,
            minMargin, ratio);

        if (!invalidate)
        {
            const float projectBreakingThreshold = minMargin * breakingThresholdRatio;

            lostContacts = pxgRefreshManifolds(shapeToMeshNoScale, projectBreakingThreshold,
                multiManifolds + cmIdx);
        }

        fullContactGen = invalidate || lostContacts;

        PxgShape trimeshShape;
        pxgShapeReadWarp(trimeshShape, gpuShapes + shapeRef1);

        t.meshToWorld = trimeshTransformCached.transform;
        t.trimeshScale = trimeshShape.scale;
        trimeshMaterialIndex = trimeshShape.materialIndex;
        shapeMaterialIndex = shape.materialIndex;

        if (fullContactGen)
        {
            const PxgMeshScale trimeshScale = trimeshShape.scale;

            PxgVec3 shapeCoMInTrimeshVertexSpace;
            if (shape.type == PXG_GEOMETRY_SPHERE || shape.type == PXG_GEOMETRY_CAPSULE)
            {
                const PxgVec3 sphereCoM = transformCached.transform.p;
                shapeCoMInTrimeshVertexSpace = pxgShape2Vertex(
                    pxgTransformInvPoint(trimeshTransformCached.transform, sphereCoM),
                    trimeshScale.scale, trimeshScale.rotation);
            }
            else
            {
                uint8_t* convexGeomPtr = (uint8_t*)shape.hullOrMeshPtr;

                const float4 cvxCoM = *(float4*)(convexGeomPtr);
                shapeCoMInTrimeshVertexSpace = pxgShape2Vertex(
                    pxgTransformPoint(shapeToMeshNoScale,
                        pxgVertex2Shape(pxgVec3(cvxCoM.x, cvxCoM.y, cvxCoM.z), shape.scale.scale,
                            shape.scale.rotation)),
                    trimeshScale.scale, trimeshScale.rotation);
            }

            PxgBounds3 aabb;
            pxgBoundsReadWarp(aabb, bounds + transformCacheRef0);
            const float contactDist = contactDistance[transformCacheRef0] +
                contactDistance[transformCacheRef1];

            t.inflatedExtents = pxgBv32BoundsExtents(aabb) + pxgVec3(contactDist, contactDist, contactDist);
            t.center = pxgBv32BoundsCenter(aabb);

            const PxgTransform trimeshTransf = trimeshTransformCached.transform;

            aabb.minimum = aabb.minimum - trimeshTransf.p;
            aabb.maximum = aabb.maximum - trimeshTransf.p;

            const PxgMat33 worldToTrimeshVertex = pxgMat33Multiply(
                pxgBv32MeshScaleToMat33(pxgBv32MeshScaleInverse(trimeshScale)),
                pxgMat33FromQuat(pxgQuatConjugate(trimeshTransf.q)));
            PxgBounds3 aabb_trimeshVertexSpace = pxgBv32BoundsFattenFast(aabb, contactDist);
            aabb_trimeshVertexSpace = pxgBv32BoundsTransformFast(worldToTrimeshVertex,
                aabb_trimeshVertexSpace);

            uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

            PxgBV32DataPacked* bv32PackedNodes;
            float4* trimeshVerts;
            uint4* trimeshTriIndices;
            pxgReadTriangleMesh2(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);

            t.pMin = aabb_trimeshVertexSpace.minimum;
            t.pMax = aabb_trimeshVertexSpace.maximum;
            t.shapeCoMInTrimeshVertexSpace = shapeCoMInTrimeshVertexSpace;
            t.bv32PackedNodes = bv32PackedNodes;
            t.trimeshVerts = trimeshVerts;
            t.trimeshTriIndices = trimeshTriIndices;
            t.shapeMeshIndex = shapeRef1;
        }
    }

    // The traversal is block-uniform: every warp in the block reaches the same
    // barriers, so inactive warps must call it too.
    pxgBv32TreeTraversal<PxgBv32MidphaseTraverser>(t.bv32PackedNodes,
        warpIdx * PXG_BV32_STACK_SIZE, warpIdx, groupDim.y,
        active && fullContactGen, t);

    uint nbPairsPerCM = 0u;
    if (active)
        nbPairsPerCM = t.nbPairsPerCM;

    uint prevIntermArraysOffset = 0xffffffffu;
    uint prevIntermArraysPaddedOffset = 0xffffffffu;
    if (idxInWarp == 0u && nbPairsPerCM > 0u)
    {
        prevIntermArraysOffset = pxgAtomicAddU32(midphasePairsNum, nbPairsPerCM);
        prevIntermArraysPaddedOffset = pxgAtomicAddU32(midphasePairsNumPadded,
            ((nbPairsPerCM + 3u) & (~3u)) * 2u);
    }

    prevIntermArraysOffset = pxgShfl(prevIntermArraysOffset, 0u);
    prevIntermArraysPaddedOffset = pxgShfl(prevIntermArraysPaddedOffset, 0u);

    if (active)
    {
        PxgConvexMeshPair pairInfo;
        pairInfo.aToB = shapeToMeshNoScale;
        pairInfo.cmIndex = int(cmIdx);
        pairInfo.startIndex = int(prevIntermArraysOffset);
        pairInfo.count = fullContactGen ? int(nbPairsPerCM) : int(PXG_CONVEX_TRIMESH_CACHED);
        pairInfo.roundedStartIndex = int(prevIntermArraysPaddedOffset);
        pairInfo.materialIndices = uint2(shapeMaterialIndex, trimeshMaterialIndex);

        pxgConvexMeshPairWriteWarp(cvxTrimeshPair + cmIdx, pairInfo);
    }
}

#if PXG_WGSL
void pxgBv32MidphaseCoreWgsl(uint numNPWorkItems, float toleranceLength,
    uint cmInputs, uint transformCache, uint bounds,
    uint contactDistance, uint gpuShapes, uint cvxTrimeshPair,
    uint multiManifolds, uint cmOutputs,
    uint stackPtr, uint stackOffset, uint midphasePairsNum, uint midphasePairsNumPadded,
    uint maxPairs, uint idxInWarp, uint cmIdx)
{
    PxgVec3 pMin = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 pMax = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 shapeCoMInTrimeshVertexSpace = pxgVec3(0.f, 0.f, 0.f);
    uint shapeMeshIndex = 0u;
    PxgVec3 center = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 inflatedExtents = pxgVec3(0.f, 0.f, 0.f);
    PxgTransform meshToWorld = pxgBv32TransformIdentity();
    PxgMeshScale trimeshScale = pxgBv32MeshScaleIdentity();
    uint bv32PackedNodes = 0u;
    uint trimeshVerts = 0u;
    uint trimeshTriIndices = 0u;
    uint nbPairsPerCM = 0u;

    bool fullContactGen = false;
    PxgTransform shapeToMeshNoScale = pxgBv32TransformIdentity();
    uint shapeMaterialIndex = 0u;
    uint trimeshMaterialIndex = 0u;

    const uint cmInAddr = cmInputs + cmIdx * 16u;
    uint shapeRef0 = pxgArenaU(cmInAddr + 0u);
    uint shapeRef1 = pxgArenaU(cmInAddr + 4u);
    uint transformCacheRef0 = pxgArenaU(cmInAddr + 8u);
    uint transformCacheRef1 = pxgArenaU(cmInAddr + 12u);

    if (pxgArenaU(gpuShapes + shapeRef0 * 48u + 40u) == PXG_GEOMETRY_TRIANGLEMESH)
    {
        pxgSwapU32(transformCacheRef0, transformCacheRef1);
        pxgSwapU32(shapeRef0, shapeRef1);
    }

    const PxgShapeWgsl shape = pxgArenaLdShapeWgsl(gpuShapes + shapeRef0 * 48u);
    const PxsCachedTransform transformCached =
        pxgArenaLdCachedTransform(transformCache + transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + transformCacheRef1 * 32u);

    shapeToMeshNoScale = pxgTransformInvTransform(trimeshTransformCached.transform,
        transformCached.transform);

    float ratio;
    float minMargin;
    float breakingThresholdRatio;
    if (shape.type == PXG_GEOMETRY_SPHERE)
    {
        minMargin = shape.scale.scale.x;
        ratio = 0.02f;
        breakingThresholdRatio = 0.05f;
    }
    else if (shape.type == PXG_GEOMETRY_CAPSULE)
    {
        minMargin = shape.scale.scale.y;
        ratio = 0.02f;
        breakingThresholdRatio = 0.05f;
    }
    else
    {
        const float4 extents4_f = pxgArenaLdFloat4(shape.hullOrMeshPtrLo + 32u);
        minMargin = pxgCalculatePCMConvexMargin(extents4_f, shape.scale.scale, toleranceLength);
        ratio = 0.2f;
        breakingThresholdRatio = 0.8f;
    }

    const uint manifoldAddr = multiManifolds + cmIdx * 1216u;
    bool lostContacts = false;
    const bool invalidate = pxgInvalidateManifoldWgsl(shapeToMeshNoScale, manifoldAddr, minMargin, ratio);
    if (!invalidate)
    {
        const float projectBreakingThreshold = minMargin * breakingThresholdRatio;
        lostContacts = pxgRefreshManifoldsWgsl(shapeToMeshNoScale, projectBreakingThreshold, manifoldAddr);
    }

    fullContactGen = invalidate || lostContacts;

    const PxgShapeWgsl trimeshShape = pxgArenaLdShapeWgsl(gpuShapes + shapeRef1 * 48u);
    meshToWorld = trimeshTransformCached.transform;
    trimeshScale = trimeshShape.scale;
    trimeshMaterialIndex = trimeshShape.materialIndex;
    shapeMaterialIndex = shape.materialIndex;

    if (fullContactGen)
    {
        if (shape.type == PXG_GEOMETRY_SPHERE || shape.type == PXG_GEOMETRY_CAPSULE)
        {
            const PxgVec3 sphereCoM = transformCached.transform.p;
            shapeCoMInTrimeshVertexSpace = pxgShape2Vertex(
                pxgTransformInvPoint(trimeshTransformCached.transform, sphereCoM),
                trimeshScale.scale, trimeshScale.rotation);
        }
        else
        {
            const float4 cvxCoM = pxgArenaLdFloat4(shape.hullOrMeshPtrLo);
            shapeCoMInTrimeshVertexSpace = pxgShape2Vertex(
                pxgTransformPoint(shapeToMeshNoScale,
                    pxgVertex2Shape(pxgVec3(cvxCoM.x, cvxCoM.y, cvxCoM.z), shape.scale.scale,
                        shape.scale.rotation)),
                trimeshScale.scale, trimeshScale.rotation);
        }

        PxgBounds3 aabb = pxgArenaLdBounds3(bounds + transformCacheRef0 * 24u);
        const float contactDist =
            pxgArenaF(contactDistance + transformCacheRef0 * 4u) +
            pxgArenaF(contactDistance + transformCacheRef1 * 4u);

        inflatedExtents = pxgBv32BoundsExtents(aabb) + pxgVec3(contactDist, contactDist, contactDist);
        center = pxgBv32BoundsCenter(aabb);

        const PxgTransform trimeshTransf = trimeshTransformCached.transform;
        aabb.minimum = aabb.minimum - trimeshTransf.p;
        aabb.maximum = aabb.maximum - trimeshTransf.p;

        const PxgMat33 worldToTrimeshVertex = pxgMat33Multiply(
            pxgBv32MeshScaleToMat33(pxgBv32MeshScaleInverse(trimeshScale)),
            pxgMat33FromQuat(pxgQuatConjugate(trimeshTransf.q)));
        PxgBounds3 aabb_trimeshVertexSpace = pxgBv32BoundsFattenFast(aabb, contactDist);
        aabb_trimeshVertexSpace = pxgBv32BoundsTransformFast(worldToTrimeshVertex, aabb_trimeshVertexSpace);

        uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;
        pxgReadTriangleMesh2Wgsl(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);

        pMin = aabb_trimeshVertexSpace.minimum;
        pMax = aabb_trimeshVertexSpace.maximum;
        shapeMeshIndex = shapeRef1;

        uint currentNodeIndex = 0u;
        uint2 dfsStack[16];
        uint stackDepth = 0u;
        bool haveNode = true;

        while (haveNode)
        {
            const uint nodeOff = bv32PackedNodes + (currentNodeIndex >> 6) * 1168u;
            const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

            bool pushed = false;
            uint pushLane = 0u;
            uint pushedValue = 0u;
            uint remMask = 0u;

            if ((currentNodeIndex & 1u) != 0u)
            {
                const uint leafOffset = (currentNodeIndex >> 1) & 31u;
                const uint leafData = pxgBv32LdDataWgsl(nodeOff, leafOffset);
                const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
                const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);

                uint primitiveIdx = 0xffffffffu;
                if (idxInWarp < nbPrimitives)
                    primitiveIdx = idxInWarp + primStartIndex;

                bool primitiveIntersects = false;
                if (primitiveIdx != 0xffffffffu)
                {
                    const uint4 triIdx = pxgArenaLdUint4(trimeshTriIndices + primitiveIdx * 16u);
                    const PxgVec3 triV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.x * 16u));
                    const PxgVec3 triV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.y * 16u));
                    const PxgVec3 triV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(trimeshVerts + triIdx.z * 16u));

                    const PxgPlane triPlane = pxgPlaneFromPoints(triV0, triV1, triV2);
                    if (pxgPlaneDistance(triPlane, shapeCoMInTrimeshVertexSpace) >= 0.f)
                    {
                        const PxgVec3 worldSpaceP0 = pxgTransformPoint(meshToWorld,
                            pxgVertex2Shape(triV0, trimeshScale.scale, trimeshScale.rotation));
                        const PxgVec3 worldSpaceP1 = pxgTransformPoint(meshToWorld,
                            pxgVertex2Shape(triV1, trimeshScale.scale, trimeshScale.rotation));
                        const PxgVec3 worldSpaceP2 = pxgTransformPoint(meshToWorld,
                            pxgVertex2Shape(triV2, trimeshScale.scale, trimeshScale.rotation));

                        primitiveIntersects = pxgIntersectTriangleBoxRefImpl(true, center, inflatedExtents,
                            worldSpaceP0, worldSpaceP1, worldSpaceP2);
                    }
                }

                const uint resultWarp = pxgBallot(primitiveIntersects);
                const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
                uint validCount = countbits(resultWarp);

                uint prevNbPairs = 0xffffffffu;
                if (idxInWarp == 0u && validCount > 0u)
                    prevNbPairs = pxgArenaAtomicAddU(stackOffset, validCount);

                prevNbPairs = pxgShfl(prevNbPairs, 0u);

                if (primitiveIntersects && ((prevNbPairs + offset) < maxPairs))
                {
                    pxgArenaStUint4(stackPtr + (prevNbPairs + offset) * 16u,
                        uint4(cmIdx, primitiveIdx, nbPairsPerCM + offset, shapeMeshIndex));
                }

                if ((validCount > 0u) && ((validCount + prevNbPairs) >= maxPairs))
                    validCount = max(maxPairs, prevNbPairs) - prevNbPairs;

                nbPairsPerCM += validCount;
            }
            else
            {
                const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);
                bool intersect = false;
                if (idxInWarp < nbChildren)
                {
                    const PxgVec3 mn = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
                    const PxgVec3 mx = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
                    intersect = !(mn.x > pMax.x || pMin.x > mx.x || mn.y > pMax.y || pMin.y > mx.y ||
                        mn.z > pMax.z || pMin.z > mx.z);
                }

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
                if (resultWarp != 0u)
                {
                    pushed = true;
                    pushLane = uint(firstbithigh(resultWarp));
                    pushedValue = currentIndex;
                    remMask = resultWarp & ~(1u << (pushLane & 31u));
                }
            }

            const uint shuffled = pxgShfl(pushedValue, pushLane);

            if (pushed)
            {
                if (remMask != 0u && stackDepth < 16u)
                {
                    dfsStack[stackDepth] = uint2(parentBase, remMask);
                    stackDepth += 1u;
                }
                currentNodeIndex = shuffled;
            }
            else if (stackDepth > 0u)
            {
                stackDepth -= 1u;
                const uint2 top = dfsStack[stackDepth];
                const uint popParentBase = top.x;
                const uint popMask = top.y;
                const uint popChild = uint(firstbithigh(popMask));
                const uint nextRem = popMask & ~(1u << (popChild & 31u));
                if (nextRem != 0u)
                {
                    dfsStack[stackDepth] = uint2(popParentBase, nextRem);
                    stackDepth += 1u;
                }
                const uint popParentOff = bv32PackedNodes + (popParentBase >> 6) * 1168u;
                const uint popChildData = pxgBv32LdDataWgsl(popParentOff, popChild);
                if (pxgBv32DataIsLeaf(popChildData) == 0u)
                    currentNodeIndex = pxgBv32DataGetChildOffset(popChildData) << 6;
                else
                    currentNodeIndex = popParentBase | (popChild << 1) | 1u;
            }
            else
            {
                haveNode = false;
            }
        }
    }

    uint prevIntermArraysOffset = 0xffffffffu;
    uint prevIntermArraysPaddedOffset = 0xffffffffu;
    if (idxInWarp == 0u && nbPairsPerCM > 0u)
    {
        prevIntermArraysOffset = pxgArenaAtomicAddU(midphasePairsNum, nbPairsPerCM);
        prevIntermArraysPaddedOffset = pxgArenaAtomicAddU(midphasePairsNumPadded,
            ((nbPairsPerCM + 3u) & (~3u)) * 2u);
    }

    prevIntermArraysOffset = pxgShfl(prevIntermArraysOffset, 0u);
    prevIntermArraysPaddedOffset = pxgShfl(prevIntermArraysPaddedOffset, 0u);

    PxgConvexMeshPair pairInfo;
    pairInfo.aToB = shapeToMeshNoScale;
    pairInfo.cmIndex = int(cmIdx);
    pairInfo.startIndex = int(prevIntermArraysOffset);
    pairInfo.count = fullContactGen ? int(nbPairsPerCM) : int(PXG_CONVEX_TRIMESH_CACHED);
    pairInfo.roundedStartIndex = int(prevIntermArraysPaddedOffset);
    pairInfo.pad = 0;
    pairInfo.materialIndices = uint2(shapeMaterialIndex, trimeshMaterialIndex);

    pxgArenaStConvexMeshPair(cvxTrimeshPair + cmIdx * 56u, pairInfo);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void midphaseGeneratePairs(
    uint numContactManagers,
    float toleranceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint cvxTrimeshPair,
    uint multiManifolds,
    uint cmOutputs,
    uint stackPtr,
    uint stackOffset,
    uint midphasePairsNum,
    uint midphasePairsNumPadded,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint maxPairs = pxgBv32CalculateMaxPairs(stackSizeBytes, numContactManagers);
    const uint idxInWarp = groupThreadId.x & 31u;

    for (uint warpIdx = 0u; warpIdx < 2u; ++warpIdx)
    {
        const uint cmIdx = warpIdx + groupId.x * 2u;
        if (cmIdx >= numContactManagers)
            continue;

        pxgBv32MidphaseCoreWgsl(numContactManagers, toleranceLength, cmInputs, transformCache, bounds,
            contactDistance, gpuShapes, cvxTrimeshPair, multiManifolds, cmOutputs, stackPtr,
            stackOffset, midphasePairsNum, midphasePairsNumPadded, maxPairs, idxInWarp, cmIdx);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void midphaseGeneratePairs(
    uint numContactManagers,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgPersistentContactMultiManifold* multiManifolds,
    PxsContactManagerOutput* cmOutputs,
    uint8_t* stackPtr,
    uint* stackOffset,
    uint* midphasePairsNum,
    uint* midphasePairsNumPadded,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint maxPairs = pxgBv32CalculateMaxPairs(stackSizeBytes, numContactManagers);

    pxgBv32MidphaseCore(numContactManagers, toleranceLength, cmInputs, transformCache, bounds,
        contactDistance, gpuShapes, cvxTrimeshPair, multiManifolds, cmOutputs, stackPtr,
        stackOffset, midphasePairsNum, midphasePairsNumPadded, maxPairs, groupThreadId, groupId,
        groupDim);
}
#endif

// ---------------------------------------------------------------------------
// softbodyMidPhase.cu

struct PxgBv32SoftbodyTreeTraverser : PxgBv32Traverser
{
    PxgBounds3 mBox;
    uint stackSize;
    uint4* stackPtr;
    uint* midphasePairsNum;
    uint cmIdx;

    float4* tetmeshVerts;
    uint4* tetmeshTetIndices;
    uint8_t* tetmeshSurfaceHint;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        bool intersect = false;
        if (primitiveIndex != 0xffffffffu)
        {
            const uint8_t hint = tetmeshSurfaceHint[primitiveIndex];

            if (hint != 0u)
            {
                const uint4 tetIdx = tetmeshTetIndices[primitiveIndex];

                const PxgVec3 worldV0 = pxgFloat4ToVec3(tetmeshVerts[tetIdx.x]);
                const PxgVec3 worldV1 = pxgFloat4ToVec3(tetmeshVerts[tetIdx.y]);
                const PxgVec3 worldV2 = pxgFloat4ToVec3(tetmeshVerts[tetIdx.z]);
                const PxgVec3 worldV3 = pxgFloat4ToVec3(tetmeshVerts[tetIdx.w]);

                if (pxgIsValidTet(worldV0, worldV1, worldV2, worldV3))
                {
                    intersect = pxgBv32BoundsIntersect(
                        pxgBv32TetBoundingBox(worldV0, worldV1, worldV2, worldV3), mBox);
                }
            }
        }

        pxgBv32PushOntoStackFullWarp(intersect, midphasePairsNum, stackPtr, stackSize,
            uint4(cmIdx, primitiveIndex, 0u, 0u));
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgBv32BoundsIntersect(mBox, b);
        }
        return false;
    }
};

void pxgBv32SoftbodyMidphaseCore(uint numNPWorkItems, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, PxgBounds3* bounds,
    float* contactDistance, PxgShape* gpuShapes, PxgSoftBody* softbodies, uint stackSizeBytes,
    uint8_t* stackPtr, uint* midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim)
{
    const uint warpIdx = groupThreadId.y;
    const uint cmIdx = warpIdx + groupId.x * groupDim.y;

    const bool active = cmIdx < numNPWorkItems;

    PxgBv32SoftbodyTreeTraverser t;
    t.mBox = pxgBv32BoundsEmpty();
    t.stackSize = stackSizeBytes / 16u;
    t.stackPtr = (uint4*)stackPtr;
    t.midphasePairsNum = midphasePairsNum;
    t.cmIdx = cmIdx;
    t.tetmeshVerts = (float4*)0;
    t.tetmeshTetIndices = (uint4*)0;
    t.tetmeshSurfaceHint = (uint8_t*)0;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)0;

    if (active)
    {
        PxgShape softbodyShape;
        PxgShape rigidShape;
        uint softbodyCacheRef;
        uint rigidCacheRef;
        pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            softbodyShape, softbodyCacheRef, rigidShape, rigidCacheRef);

        const uint softbodyId = softbodyShape.particleOrSoftbodyId;
        const PxgSoftBody softbody = softbodies[softbodyId];

        uint8_t* tetmeshGeomPtr = (uint8_t*)softbody.mTetMeshData;

        const uint4 nbVerts_nbTets_maxDepth_nbBv32TreeNodes = *(uint4*)(tetmeshGeomPtr);
        tetmeshGeomPtr = tetmeshGeomPtr + 16u;

        t.tetmeshVerts = softbody.mPosition_InvMass;
        t.tetmeshTetIndices = softbody.mTetIndices;
        t.tetmeshSurfaceHint = softbody.mTetMeshSurfaceHint;

        const uint nbBv32PackedNodes = nbVerts_nbTets_maxDepth_nbBv32TreeNodes.w;

        bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

        PxgBounds3 aabb;
        pxgBoundsReadWarp(aabb, bounds + rigidCacheRef);
        const float contactDist = contactDistance[softbodyCacheRef] + contactDistance[rigidCacheRef];
        aabb = pxgBv32BoundsFattenFast(aabb, contactDist);

        t.mBox = aabb;
    }

    pxgBv32TreeTraversal<PxgBv32SoftbodyTreeTraverser>(bv32PackedNodes,
        warpIdx * PXG_BV32_STACK_SIZE, warpIdx, groupDim.y, active, t);
}

#if PXG_WGSL
struct PxgSoftBodyBv32Wgsl
{
    uint mTetMeshDataLo;
    uint mTetMeshSurfaceHint;
    uint mTetIndices;
    uint mPosition_InvMass;
};

PxgSoftBodyBv32Wgsl pxgArenaLdSoftBodyBv32Wgsl(uint w)
{
    PxgSoftBodyBv32Wgsl d;
    d.mTetMeshDataLo = pxgArenaU(w + 0u);
    d.mTetMeshSurfaceHint = pxgArenaU(w + 8u);
    d.mTetIndices = pxgArenaU(w + 16u);
    d.mPosition_InvMass = pxgArenaU(w + 64u);
    return d;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_midphaseGeneratePairsLaunch(
    uint numWorkItems,
    float toleranceLength,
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
    uint3 groupId : SV_GroupID)
{
    const uint idxInWarp = groupThreadId.x & 31u;
    const uint stackSize = stackSizeBytes / 16u;

    for (uint warpIdx = 0u; warpIdx < 2u; ++warpIdx)
    {
        const uint cmIdx = warpIdx + groupId.x * 2u;
        if (cmIdx >= numWorkItems)
            continue;

        PxgShapeWgsl softbodyShape;
        PxgShapeWgsl rigidShape;
        uint softbodyCacheRef;
        uint rigidCacheRef;
        pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            softbodyShape, softbodyCacheRef, rigidShape, rigidCacheRef);

        const uint softbodyId = softbodyShape.particleOrSoftbodyId;
        const PxgSoftBodyBv32Wgsl softbody = pxgArenaLdSoftBodyBv32Wgsl(softbodies + softbodyId * 432u);
        const uint bv32PackedNodes = softbody.mTetMeshDataLo + 16u;

        PxgBounds3 aabb = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);
        const float contactDist =
            pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
            pxgArenaF(contactDistance + rigidCacheRef * 4u);
        aabb = pxgBv32BoundsFattenFast(aabb, contactDist);

        uint currentNodeIndex = 0u;
        uint2 dfsStack[16];
        uint stackDepth = 0u;
        bool haveNode = true;

        while (haveNode)
        {
            const uint nodeOff = bv32PackedNodes + (currentNodeIndex >> 6) * 1168u;
            const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

            bool pushed = false;
            uint pushLane = 0u;
            uint pushedValue = 0u;
            uint remMask = 0u;

            if ((currentNodeIndex & 1u) != 0u)
            {
                const uint leafOffset = (currentNodeIndex >> 1) & 31u;
                const uint leafData = pxgBv32LdDataWgsl(nodeOff, leafOffset);
                const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
                const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);

                uint primitiveIdx = 0xffffffffu;
                if (idxInWarp < nbPrimitives)
                    primitiveIdx = idxInWarp + primStartIndex;

                bool intersect = false;
                if (primitiveIdx != 0xffffffffu)
                {
                    const uint hint = pxgArenaLdU8(softbody.mTetMeshSurfaceHint + primitiveIdx);
                    if (hint != 0u)
                    {
                        const uint4 tetIdx = pxgArenaLdUint4(softbody.mTetIndices + primitiveIdx * 16u);
                        const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(softbody.mPosition_InvMass + tetIdx.x * 16u));
                        const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(softbody.mPosition_InvMass + tetIdx.y * 16u));
                        const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(softbody.mPosition_InvMass + tetIdx.z * 16u));
                        const PxgVec3 worldV3 = pxgFloat4ToVec3(pxgArenaLdFloat4(softbody.mPosition_InvMass + tetIdx.w * 16u));

                        if (pxgIsValidTet(worldV0, worldV1, worldV2, worldV3))
                        {
                            intersect = pxgBv32BoundsIntersect(
                                pxgBv32TetBoundingBox(worldV0, worldV1, worldV2, worldV3), aabb);
                        }
                    }
                }

                pxgBv32PushOntoStackFullWarpWgsl(intersect, midphasePairsNum, stackPtr, stackSize,
                    uint4(cmIdx, primitiveIdx, 0u, 0u), idxInWarp);
            }
            else
            {
                const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);
                bool intersect = false;
                if (idxInWarp < nbChildren)
                {
                    PxgBounds3 b;
                    b.minimum = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
                    b.maximum = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
                    intersect = pxgBv32BoundsIntersect(aabb, b);
                }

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
                if (resultWarp != 0u)
                {
                    pushed = true;
                    pushLane = uint(firstbithigh(resultWarp));
                    pushedValue = currentIndex;
                    remMask = resultWarp & ~(1u << (pushLane & 31u));
                }
            }

            const uint shuffled = pxgShfl(pushedValue, pushLane);

            if (pushed)
            {
                if (remMask != 0u && stackDepth < 16u)
                {
                    dfsStack[stackDepth] = uint2(parentBase, remMask);
                    stackDepth += 1u;
                }
                currentNodeIndex = shuffled;
            }
            else if (stackDepth > 0u)
            {
                stackDepth -= 1u;
                const uint2 top = dfsStack[stackDepth];
                const uint popParentBase = top.x;
                const uint popMask = top.y;
                const uint popChild = uint(firstbithigh(popMask));
                const uint nextRem = popMask & ~(1u << (popChild & 31u));
                if (nextRem != 0u)
                {
                    dfsStack[stackDepth] = uint2(popParentBase, nextRem);
                    stackDepth += 1u;
                }
                const uint popParentOff = bv32PackedNodes + (popParentBase >> 6) * 1168u;
                const uint popChildData = pxgBv32LdDataWgsl(popParentOff, popChild);
                if (pxgBv32DataIsLeaf(popChildData) == 0u)
                    currentNodeIndex = pxgBv32DataGetChildOffset(popChildData) << 6;
                else
                    currentNodeIndex = popParentBase | (popChild << 1) | 1u;
            }
            else
            {
                haveNode = false;
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_midphaseGeneratePairsLaunch(
    uint numWorkItems,
    float toleranceLength,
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
    pxgBv32SoftbodyMidphaseCore(numWorkItems, toleranceLength, cmInputs, transformCache, bounds,
        contactDistance, gpuShapes, softbodies, stackSizeBytes, stackPtr, midphasePairsNum,
        groupThreadId, groupId, groupDim);
}
#endif

// ---------------------------------------------------------------------------
// femClothMidPhase.cu

struct PxgBv32ClothTreeTraverser : PxgBv32Traverser
{
    PxgBounds3 mBox;
    uint4* stackPtr;
    uint* midphasePairsNum;
    uint cmIdx;
    uint stackSize;

    float4* meshVerts;
    uint4* meshVertsIndices;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        bool intersect = false;
        if (primitiveIndex != 0xffffffffu)
        {
            const uint4 triIdx = meshVertsIndices[primitiveIndex];

            const PxgVec3 worldV0 = pxgFloat4ToVec3(meshVerts[triIdx.x]);
            const PxgVec3 worldV1 = pxgFloat4ToVec3(meshVerts[triIdx.y]);
            const PxgVec3 worldV2 = pxgFloat4ToVec3(meshVerts[triIdx.z]);

            intersect = pxgBv32BoundsIntersect(pxgBv32TriBoundingBox(worldV0, worldV1, worldV2), mBox);
        }

        pxgBv32PushOntoStackFullWarp(intersect, midphasePairsNum, stackPtr, stackSize,
            uint4(cmIdx, primitiveIndex, 0u, 0u));
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgBv32BoundsIntersect(mBox, b);
        }
        return false;
    }
};

void pxgBv32ClothMidphaseCore(uint numNPWorkItems, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, PxgBounds3* bounds,
    float* contactDistance, PxgShape* gpuShapes, PxgFEMCloth* femClothes, uint8_t* stackPtr,
    uint* midphasePairsNum, uint stackSize, uint3 groupThreadId, uint3 groupId, uint3 groupDim)
{
    const uint idxInWarp = groupThreadId.x & 31u;
    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;

    if (cmIdx >= numNPWorkItems)
        return;

    PxgShape clothShape;
    PxgShape rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    const uint femClothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth femCloth = femClothes[femClothId];
    uint8_t* trimeshGeomPtr = (uint8_t*)femCloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    float4* meshVerts = femCloth.mPosition_InvMass;
    uint4* meshVertsIndices = femCloth.mTriangleVertexIndices;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    PxgBounds3 aabb;
    pxgBoundsReadWarp(aabb, bounds + rigidCacheRef);
    const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];
    aabb = pxgBv32BoundsFattenFast(aabb, contactDist);

    const uint nbRootChildren = bv32PackedNodes[0].mNbNodes;
    if (shardIdx >= nbRootChildren)
        return;

    PxgBounds3 rootBox;
    rootBox.minimum = pxgVec3(bv32PackedNodes[0].mMin[shardIdx].x, bv32PackedNodes[0].mMin[shardIdx].y, bv32PackedNodes[0].mMin[shardIdx].z);
    rootBox.maximum = pxgVec3(bv32PackedNodes[0].mMax[shardIdx].x, bv32PackedNodes[0].mMax[shardIdx].y, bv32PackedNodes[0].mMax[shardIdx].z);
    if (!pxgBv32BoundsIntersect(aabb, rootBox))
        return;

    uint currentNodeIndex = (pxgBv32IsLeaf(bv32PackedNodes[0], shardIdx) != 0u)
        ? ((shardIdx << 1) | 1u)
        : (pxgBv32GetChildOffset(bv32PackedNodes[0], shardIdx) << 6);

    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        const uint nodeSlot = currentNodeIndex >> 6;
        const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;
        uint remMask = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1) & 31u;
            const PxgBV32DataPacked leafNode = bv32PackedNodes[nodeSlot];
            const uint nbPrimitives = pxgBv32GetNbReferencedPrimitives(leafNode, leafOffset);
            const uint primStartIndex = pxgBv32GetPrimitiveStartIndex(leafNode, leafOffset);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            bool intersect = false;
            if (primitiveIdx != 0xffffffffu)
            {
                const uint4 triIdx = meshVertsIndices[primitiveIdx];
                const PxgVec3 worldV0 = pxgFloat4ToVec3(meshVerts[triIdx.x]);
                const PxgVec3 worldV1 = pxgFloat4ToVec3(meshVerts[triIdx.y]);
                const PxgVec3 worldV2 = pxgFloat4ToVec3(meshVerts[triIdx.z]);

                intersect = pxgBv32BoundsIntersect(pxgBv32TriBoundingBox(worldV0, worldV1, worldV2), aabb);
            }

            pxgBv32PushOntoStackFullWarp(intersect, midphasePairsNum, (uint4*)stackPtr, stackSize,
                uint4(cmIdx, primitiveIdx, 0u, 0u));
        }
        else
        {
            const uint nbChildren = bv32PackedNodes[nodeSlot].mNbNodes;
            bool intersect = false;
            if (idxInWarp < nbChildren)
            {
                PxgBounds3 b;
                b.minimum = pxgVec3(bv32PackedNodes[nodeSlot].mMin[idxInWarp].x, bv32PackedNodes[nodeSlot].mMin[idxInWarp].y, bv32PackedNodes[nodeSlot].mMin[idxInWarp].z);
                b.maximum = pxgVec3(bv32PackedNodes[nodeSlot].mMax[idxInWarp].x, bv32PackedNodes[nodeSlot].mMax[idxInWarp].y, bv32PackedNodes[nodeSlot].mMax[idxInWarp].z);
                intersect = pxgBv32BoundsIntersect(aabb, b);
            }

            uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1) | 1u;
            bool isValidNode = false;
            if (idxInWarp < nbChildren)
            {
                isValidNode = intersect;
                if (isValidNode)
                {
                    const PxgBV32DataPacked branchNode = bv32PackedNodes[nodeSlot];
                    if (pxgBv32IsLeaf(branchNode, idxInWarp) == 0u)
                        currentIndex = pxgBv32GetChildOffset(branchNode, idxInWarp) << 6;
                }
            }

            const uint resultWarp = pxgBallot(isValidNode);
            if (resultWarp != 0u)
            {
                pushed = true;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
                remMask = resultWarp & ~(1u << (pushLane & 31u));
            }
        }

        const uint shuffled = pxgShfl(pushedValue, pushLane);

        if (pushed)
        {
            if (remMask != 0u && stackDepth < 16u)
            {
                dfsStack[stackDepth] = uint2(parentBase, remMask);
                stackDepth += 1u;
            }
            currentNodeIndex = shuffled;
        }
        else if (stackDepth > 0u)
        {
            stackDepth -= 1u;
            const uint2 top = dfsStack[stackDepth];
            const uint popParentBase = top.x;
            const uint popMask = top.y;
            const uint popChild = uint(firstbithigh(popMask));
            const uint nextRem = popMask & ~(1u << (popChild & 31u));
            if (nextRem != 0u)
            {
                dfsStack[stackDepth] = uint2(popParentBase, nextRem);
                stackDepth += 1u;
            }
            const PxgBV32DataPacked popNode = bv32PackedNodes[popParentBase >> 6];
            if (pxgBv32IsLeaf(popNode, popChild) == 0u)
                currentNodeIndex = pxgBv32GetChildOffset(popNode, popChild) << 6;
            else
                currentNodeIndex = popParentBase | (popChild << 1) | 1u;
        }
        else
        {
            haveNode = false;
        }
    }
}

#if PXG_WGSL
struct PxgFEMClothBv32Wgsl
{
    uint mTriMeshDataLo;
    uint mPosition_InvMass;
    uint mTriangleVertexIndices;
};

PxgFEMClothBv32Wgsl pxgArenaLdFEMClothBv32Wgsl(uint w)
{
    PxgFEMClothBv32Wgsl d;
    d.mTriMeshDataLo = pxgArenaU(w + 0u);
    d.mPosition_InvMass = pxgArenaU(w + 16u);
    d.mTriangleVertexIndices = pxgArenaU(w + 72u);
    return d;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_midphaseGeneratePairsLaunch(
    uint numWorkItems,
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint femClothes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint idxInWarp = groupThreadId.x & 31u;
    const uint stackSize = stackSizeBytes / 16u;

    const uint cmIdx = groupId.x >> 5u;
    const uint shardIdx = groupId.x & 31u;
    if (cmIdx >= numWorkItems)
        return;

    PxgShapeWgsl clothShape;
    PxgShapeWgsl rigidShape;
    uint clothCacheRef;
    uint rigidCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
        clothShape, clothCacheRef, rigidShape, rigidCacheRef);

    const uint femClothId = clothShape.particleOrSoftbodyId;
    const PxgFEMClothBv32Wgsl femCloth = pxgArenaLdFEMClothBv32Wgsl(femClothes + femClothId * 400u);
    const uint bv32PackedNodes = femCloth.mTriMeshDataLo + 16u;

    PxgBounds3 aabb = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);
    const float contactDist =
        pxgArenaF(contactDistance + clothCacheRef * 4u) +
        pxgArenaF(contactDistance + rigidCacheRef * 4u);
    aabb = pxgBv32BoundsFattenFast(aabb, contactDist);

    const uint nbRootChildren = pxgBv32LdNbNodesWgsl(bv32PackedNodes);
    if (shardIdx >= nbRootChildren)
        return;

    PxgBounds3 rootBox;
    rootBox.minimum = pxgBv32LdMinWgsl(bv32PackedNodes, shardIdx);
    rootBox.maximum = pxgBv32LdMaxWgsl(bv32PackedNodes, shardIdx);
    if (!pxgBv32BoundsIntersect(aabb, rootBox))
        return;

    const uint rootChildData = pxgBv32LdDataWgsl(bv32PackedNodes, shardIdx);
    uint currentNodeIndex = (pxgBv32DataIsLeaf(rootChildData) != 0u)
        ? ((shardIdx << 1) | 1u)
        : (pxgBv32DataGetChildOffset(rootChildData) << 6);

    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        const uint nodeOff = bv32PackedNodes + (currentNodeIndex >> 6) * 1168u;
        const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;
        uint remMask = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1) & 31u;
            const uint leafData = pxgBv32LdDataWgsl(nodeOff, leafOffset);
            const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
            const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            bool intersect = false;
            if (primitiveIdx != 0xffffffffu)
            {
                const uint4 triIdx = pxgArenaLdUint4(femCloth.mTriangleVertexIndices + primitiveIdx * 16u);
                const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(femCloth.mPosition_InvMass + triIdx.x * 16u));
                const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(femCloth.mPosition_InvMass + triIdx.y * 16u));
                const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(femCloth.mPosition_InvMass + triIdx.z * 16u));

                intersect = pxgBv32BoundsIntersect(pxgBv32TriBoundingBox(worldV0, worldV1, worldV2), aabb);
            }

            pxgBv32PushOntoStackFullWarpScratchWgsl(intersect, 0u, stackPtr, stackSize,
                uint4(cmIdx, primitiveIdx, 0u, 0u), idxInWarp);
        }
        else
        {
            const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);
            bool intersect = false;
            if (idxInWarp < nbChildren)
            {
                PxgBounds3 b;
                b.minimum = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
                b.maximum = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
                intersect = pxgBv32BoundsIntersect(aabb, b);
            }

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
            if (resultWarp != 0u)
            {
                pushed = true;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
                remMask = resultWarp & ~(1u << (pushLane & 31u));
            }
        }

        const uint shuffled = pxgShfl(pushedValue, pushLane);

        if (pushed)
        {
            if (remMask != 0u && stackDepth < 16u)
            {
                dfsStack[stackDepth] = uint2(parentBase, remMask);
                stackDepth += 1u;
            }
            currentNodeIndex = shuffled;
        }
        else if (stackDepth > 0u)
        {
            stackDepth -= 1u;
            const uint2 top = dfsStack[stackDepth];
            const uint popParentBase = top.x;
            const uint popMask = top.y;
            const uint popChild = uint(firstbithigh(popMask));
            const uint nextRem = popMask & ~(1u << (popChild & 31u));
            if (nextRem != 0u)
            {
                dfsStack[stackDepth] = uint2(popParentBase, nextRem);
                stackDepth += 1u;
            }
            const uint popParentOff = bv32PackedNodes + (popParentBase >> 6) * 1168u;
            const uint popChildData = pxgBv32LdDataWgsl(popParentOff, popChild);
            if (pxgBv32DataIsLeaf(popChildData) == 0u)
                currentNodeIndex = pxgBv32DataGetChildOffset(popChildData) << 6;
            else
                currentNodeIndex = popParentBase | (popChild << 1) | 1u;
        }
        else
        {
            haveNode = false;
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_midphaseGeneratePairsLaunch(
    uint numWorkItems,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgBv32ClothMidphaseCore(numWorkItems, tolerenceLength, cmInputs, transformCache, bounds,
        contactDistance, gpuShapes, femClothes, stackPtr, midphasePairsNum,
        stackSizeBytes / 16u, groupThreadId, groupId, groupDim);
}
#endif

#endif
