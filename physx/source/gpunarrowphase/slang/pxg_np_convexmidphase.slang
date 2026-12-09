// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/convexHFMidphase.cu (1 kernel) and
// convexMeshPostProcess.cu (3 kernels), plus the device helpers they need
// (midphaseAllocate.cuh, RadixSort.cuh, triangle.cuh).
//
// The reference keeps its per-warp scratch in `__shared__` and synchronises it
// with `__syncwarp()`. Slang has no warp barrier (`AllMemoryBarrierWithWaveSync()` is
// `__threadfence_block()`), so every scratch value that the reference
// round-trips through shared memory is kept in a register here: all of them
// are warp-uniform (they come from warp-wide reads or warp reductions), so the
// shared-memory round trip is redundant.

#ifndef PXG_NP_CONVEXMIDPHASE_SLANG_H
#define PXG_NP_CONVEXMIDPHASE_SLANG_H

#include "pxg_np_reduction.slang"
#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"

static const uint PXG_MIDPHASE_WARPS_PER_BLOCK = 2u;
static const uint PXG_NP_TRIMESH_WARPS_PER_BLOCK = 2u;

// triangle.cuh
static const uint PXG_BOUNDARY = 0xffffffffu;
static const uint PXG_NONCONVEX_FLAG = 0x80000000u;
static const uint PXG_TRIANGLE_SEARCH_FACE_CONTACT = 0x80000000u;
static const uint PXG_TRIANGLE_SEARCH_EDGE_CONTACT = 0xc0000000u;

bool pxgIsActiveEdge(uint edgeIndex)
{
    return edgeIndex == PXG_BOUNDARY || (edgeIndex & PXG_NONCONVEX_FLAG) == 0u;
}

bool pxgIsBoundaryEdge(uint edgeIndex) { return edgeIndex == PXG_BOUNDARY; }

// ---------------------------------------------------------------------------
// midphaseAllocate.cuh

uint pxgCalculateConvexMeshPairMemRequirement()
{
    return 16u                                     // uint4 sPairsGPU
        + 16u                                      // ConvexTriNormalAndIndex
        + 4u                                       // ConvexTriContacts
        + 4u                                       // PxReal maxDepth
        + 4u                                       // ConvexTriIntermediateData
        + 4u                                       // secondPass indices
        + 8u;                                      // triangle indices + radix sort data
}

uint pxgCalculateAdditionalPadding(uint numContactManagers)
{
    const uint afterPairPadding = 3u * (pxgCalculateConvexMeshPairMemRequirement() - 8u);
    const uint afterTriangleIndexPadding = numContactManagers * 6u * 4u;
    return afterPairPadding + afterTriangleIndexPadding;
}

uint pxgCalculateMaxPairs(uint stackSizeBytes, uint numContactManagers)
{
    const uint additionalPadding = pxgCalculateAdditionalPadding(numContactManagers);
    const uint memAvailableAfterPadding = stackSizeBytes - additionalPadding;
    return memAvailableAfterPadding / pxgCalculateConvexMeshPairMemRequirement();
}

// ---------------------------------------------------------------------------
// PxBounds3 / PxTransform helpers (foundation/PxBounds3.h).

PxgTransform pxgTransformGetInverse(PxgTransform t)
{
    PxgTransform r;
    r.q = pxgQuatConjugate(t.q);
    r.p = pxgQuatRotateInv(t.q, -t.p);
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

// PxBounds3::basisExtent
PxgBounds3 pxgBoundsBasisExtent(PxgVec3 center, PxgMat33 basis, PxgVec3 extent)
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

PxgVec3 pxgBoundsCenter(PxgBounds3 b) { return (b.minimum + b.maximum) * 0.5f; }
PxgVec3 pxgBoundsExtents(PxgBounds3 b) { return (b.maximum - b.minimum) * 0.5f; }

// PxBounds3::transformFast(PxTransform, PxBounds3)
PxgBounds3 pxgBoundsTransformFast(PxgTransform transform, PxgBounds3 bounds)
{
    return pxgBoundsBasisExtent(pxgTransformPoint(transform, pxgBoundsCenter(bounds)),
        pxgMat33FromQuat(transform.q), pxgBoundsExtents(bounds));
}

// PxBounds3::fattenFast
PxgBounds3 pxgBoundsFattenFast(PxgBounds3 b, float distance)
{
    PxgBounds3 r;
    r.minimum = b.minimum - pxgVec3(distance, distance, distance);
    r.maximum = b.maximum + pxgVec3(distance, distance, distance);
    return r;
}

// ---------------------------------------------------------------------------
// RadixSort.cuh: radixSortSingleWarpKeysOnly.
//
// `radixExclusiveRunsum` is per-warp shared memory in the reference, but every
// value written into it is warp-uniform (`warpReduction` / `__shfl_sync` of
// lane 31), so a per-lane register array reproduces it without the
// `__syncwarp()` pair the reference needs.

static const uint PXG_RADIX_SIZE = 16u;
static const uint PXG_RADIX_ACCUM_SIZE = 8u;

uint4 pxgGetRadix(uint4 input, uint startBit)
{
    return uint4((input.x >> startBit) & 0xFu, (input.y >> startBit) & 0xFu,
        (input.z >> startBit) & 0xFu, (input.w >> startBit) & 0xFu);
}

uint pxgGetRadixU32(uint input, uint startBit) { return (input >> startBit) & 0xFu; }

uint pxgSanitizeKeys(inout uint4 keyValue, uint id, uint count)
{
    const uint goodVals = count - id;
    if (goodVals < 4u)
    {
        const uint badVals = 4u - goodVals;
        if (badVals >= 3u)
            keyValue.y = 0xffffffffu;
        if (badVals >= 2u)
            keyValue.z = 0xffffffffu;
        if (badVals >= 1u)
            keyValue.w = 0xffffffffu;
    }
    return goodVals;
}

void pxgRadixSortWarp(uint4* gInputKeys, uint idx, uint count, uint stride, uint startBit,
    uint startIdx, uint totalCount, inout uint radixAccum[8])
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = gInputKeys[gInputIdx];

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix(keyValue, startBit);

        for (uint bit = 0u; bit < 16u; bit += 2u)
        {
            uint accum = (radix.x - bit) < 2u ? (1u << ((radix.x - bit) << 4u)) : 0u;
            accum += (radix.y - bit) < 2u ? (1u << ((radix.y - bit) << 4u)) : 0u;
            accum += (radix.z - bit) < 2u ? (1u << ((radix.z - bit) << 4u)) : 0u;
            accum += (radix.w - bit) < 2u ? (1u << ((radix.w - bit) << 4u)) : 0u;

            radixAccum[bit / 2u] += accum;
        }
    }
}

#if PXG_WGSL
void pxgRadixSortWarpWgsl(uint gInputKeys, uint idx, uint count, uint stride, uint startBit,
    uint startIdx, uint totalCount, inout uint radixAccum[8])
{
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = pxgArenaLdUint4(gInputKeys + gInputIdx * 16u);

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix(keyValue, startBit);

        for (uint bit = 0u; bit < 16u; bit += 2u)
        {
            uint accum = (radix.x - bit) < 2u ? (1u << ((radix.x - bit) << 4u)) : 0u;
            accum += (radix.y - bit) < 2u ? (1u << ((radix.y - bit) << 4u)) : 0u;
            accum += (radix.z - bit) < 2u ? (1u << ((radix.z - bit) << 4u)) : 0u;
            accum += (radix.w - bit) < 2u ? (1u << ((radix.w - bit) << 4u)) : 0u;

            radixAccum[bit / 2u] += accum;
        }
    }
}
#endif

void pxgRadixSortPassSingleWarpKeysOnly(uint4* gInputKeys, uint gNumOfKeys, uint numUint4,
    uint* gOutputKeys, uint startBit)
{
    uint radixAccum[PXG_RADIX_ACCUM_SIZE];
    for (uint i = 0u; i < PXG_RADIX_ACCUM_SIZE; ++i)
        radixAccum[i] = 0u;

    pxgRadixSortWarp(gInputKeys, WaveGetLaneIndex(), numUint4, PXG_WARP_SIZE, startBit, 0u,
        gNumOfKeys, radixAccum);

    uint radixExclusiveRunsum[PXG_RADIX_SIZE];
    uint accumValue = 0u;

    for (uint i = 0u; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum[i / 2u];
        const uint val = pxgNpWarpReductionU32(accum);
        const uint v0 = val & 0xFFFFu;
        const uint v1 = val >> 16;

        radixExclusiveRunsum[i] = accumValue;
        accumValue += v0;
        radixExclusiveRunsum[i + 1u] = accumValue;
        accumValue += v1;
    }

    for (uint i = 0u; i < numUint4; i += PXG_WARP_SIZE)
    {
        const uint inputKeyIndex = i + WaveGetLaneIndex();

        uint4 keyValue;
        uint4 radix;

        if (inputKeyIndex < numUint4)
        {
            keyValue = gInputKeys[inputKeyIndex];
            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);
            radix = pxgGetRadix(keyValue, startBit);
        }
        else
        {
            radix = uint4(0xffu, 0xffu, 0xffu, 0xffu);
        }

        for (uint j = 0u; j < PXG_RADIX_SIZE; j += 4u)
        {
            const uint radixRankX = radix.x - j;
            const uint radixRankY = radix.y - j;
            const uint radixRankZ = radix.z - j;
            const uint radixRankW = radix.w - j;

            const uint accum0 = radixRankX < 4u ? (1u << (radixRankX << 3u)) : 0u;
            const uint accum1 = radixRankY < 4u ? (1u << (radixRankY << 3u)) : 0u;
            const uint accum2 = radixRankZ < 4u ? (1u << (radixRankZ << 3u)) : 0u;
            const uint accum3 = radixRankW < 4u ? (1u << (radixRankW << 3u)) : 0u;

            const uint accum = accum0 + accum1 + accum2 + accum3;

            uint val = pxgWarpScanAdd(accum);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            val -= accum;

            if (accum != 0u)
            {
                if (radixRankX < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.x] + ((val >> (radixRankX << 3u)) & 0xFFu);
                    val += (1u << (radixRankX << 3u));
                    gOutputKeys[outputIndex] = keyValue.x;
                }

                if (radixRankY < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.y] + ((val >> (radixRankY << 3u)) & 0xFFu);
                    val += (1u << (radixRankY << 3u));
                    gOutputKeys[outputIndex] = keyValue.y;
                }

                if (radixRankZ < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.z] + ((val >> (radixRankZ << 3u)) & 0xFFu);
                    val += (1u << (radixRankZ << 3u));
                    gOutputKeys[outputIndex] = keyValue.z;
                }

                if (radixRankW < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.w] + ((val >> (radixRankW << 3u)) & 0xFFu);
                    val += (1u << (radixRankW << 3u));
                    gOutputKeys[outputIndex] = keyValue.w;
                }
            }

            // `val2` is lane 31's inclusive scan, i.e. warp-uniform, so every
            // lane applies the same update to its own copy.
            radixExclusiveRunsum[j] += (val2 & 0xFFu);
            radixExclusiveRunsum[j + 1u] += ((val2 >> 8) & 0xFFu);
            radixExclusiveRunsum[j + 2u] += ((val2 >> 16) & 0xFFu);
            radixExclusiveRunsum[j + 3u] += ((val2 >> 24) & 0xFFu);
        }
    }
}

#if PXG_WGSL
void pxgRadixSortPassSingleWarpKeysOnlyWgsl(uint gInputKeys, uint gNumOfKeys, uint numUint4,
    uint gOutputKeys, uint startBit)
{
    uint radixAccum[PXG_RADIX_ACCUM_SIZE];
    for (uint i = 0u; i < PXG_RADIX_ACCUM_SIZE; ++i)
        radixAccum[i] = 0u;

    pxgRadixSortWarpWgsl(gInputKeys, pxgLaneIndex(), numUint4, PXG_WARP_SIZE, startBit, 0u,
        gNumOfKeys, radixAccum);

    uint radixExclusiveRunsum[PXG_RADIX_SIZE];
    uint accumValue = 0u;

    for (uint i = 0u; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum[i / 2u];
        const uint val = pxgNpWarpReductionU32(accum);
        const uint v0 = val & 0xFFFFu;
        const uint v1 = val >> 16;

        radixExclusiveRunsum[i] = accumValue;
        accumValue += v0;
        radixExclusiveRunsum[i + 1u] = accumValue;
        accumValue += v1;
    }

    for (uint i = 0u; i < numUint4; i += PXG_WARP_SIZE)
    {
        const uint inputKeyIndex = i + pxgLaneIndex();

        uint4 keyValue;
        uint4 radix;

        if (inputKeyIndex < numUint4)
        {
            keyValue = pxgArenaLdUint4(gInputKeys + inputKeyIndex * 16u);
            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);
            radix = pxgGetRadix(keyValue, startBit);
        }
        else
        {
            radix = uint4(0xffu, 0xffu, 0xffu, 0xffu);
        }

        for (uint j = 0u; j < PXG_RADIX_SIZE; j += 4u)
        {
            const uint radixRankX = radix.x - j;
            const uint radixRankY = radix.y - j;
            const uint radixRankZ = radix.z - j;
            const uint radixRankW = radix.w - j;

            const uint accum0 = radixRankX < 4u ? (1u << (radixRankX << 3u)) : 0u;
            const uint accum1 = radixRankY < 4u ? (1u << (radixRankY << 3u)) : 0u;
            const uint accum2 = radixRankZ < 4u ? (1u << (radixRankZ << 3u)) : 0u;
            const uint accum3 = radixRankW < 4u ? (1u << (radixRankW << 3u)) : 0u;

            const uint accum = accum0 + accum1 + accum2 + accum3;

            uint val = pxgWarpScanAddWgsl(accum);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            val -= accum;

            if (accum != 0u)
            {
                if (radixRankX < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.x] + ((val >> (radixRankX << 3u)) & 0xFFu);
                    val += (1u << (radixRankX << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.x);
                }

                if (radixRankY < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.y] + ((val >> (radixRankY << 3u)) & 0xFFu);
                    val += (1u << (radixRankY << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.y);
                }

                if (radixRankZ < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.z] + ((val >> (radixRankZ << 3u)) & 0xFFu);
                    val += (1u << (radixRankZ << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.z);
                }

                if (radixRankW < 4u)
                {
                    const uint outputIndex = radixExclusiveRunsum[radix.w] + ((val >> (radixRankW << 3u)) & 0xFFu);
                    val += (1u << (radixRankW << 3u));
                    pxgArenaSetU(gOutputKeys + outputIndex * 4u, keyValue.w);
                }
            }

            // `val2` is lane 31's inclusive scan, i.e. warp-uniform, so every
            // lane applies the same update to its own copy.
            radixExclusiveRunsum[j] += (val2 & 0xFFu);
            radixExclusiveRunsum[j + 1u] += ((val2 >> 8) & 0xFFu);
            radixExclusiveRunsum[j + 2u] += ((val2 >> 16) & 0xFFu);
            radixExclusiveRunsum[j + 3u] += ((val2 >> 24) & 0xFFu);
        }
    }
}

void pxgRadixSortSingleWarpKeysOnlyWgsl(uint gInputKeys, uint gNumOfKeys, uint numUint4,
    uint gTempKeys, uint nbPasses)
{
    uint k0 = gInputKeys;
    uint k1 = gTempKeys;

    for (uint i = 0u, startBit = 0u; i < nbPasses; ++i, startBit += 4u)
    {
        pxgRadixSortPassSingleWarpKeysOnlyWgsl(k0, gNumOfKeys, numUint4, k1, startBit);

        const uint t = k0;
        k0 = k1;
        k1 = t;
    }
}
#endif

void pxgRadixSortSingleWarpKeysOnly(uint4* gInputKeys, uint gNumOfKeys, uint numUint4,
    uint4* gTempKeys, uint nbPasses)
{
    uint4* k0 = gInputKeys;
    uint4* k1 = gTempKeys;

    for (uint i = 0u, startBit = 0u; i < nbPasses; ++i, startBit += 4u)
    {
        pxgRadixSortPassSingleWarpKeysOnly(k0, gNumOfKeys, numUint4, (uint*)k1, startBit);

        uint4* t = k0;
        k0 = k1;
        k1 = t;
    }
}

// ---------------------------------------------------------------------------
// convexHFMidphase.cu

void pxgHeightfieldMidphaseCore(uint numContactManagers, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, PxgBounds3* bounds,
    float* contactDistance, PxgShape* gpuShapes, PxgConvexMeshPair* cvxTrimeshPair,
    PxgPersistentContactMultiManifold* multiManifolds, PxsContactManagerOutput* cmOutputs,
    uint4* stackBasePtr, uint* nbPairsFound, uint* midphasePairsNum,
    uint* midphasePairsNumPadded, uint maxPairs, uint3 groupThreadId, uint3 groupId,
    uint3 groupDim)
{
    const uint idxInWarp = groupThreadId.x;
    const uint warpIdx = groupThreadId.y;

    const uint cmIdx = warpIdx + groupId.x * groupDim.y;

    uint nbPairsPerCM = 0u;

    if (cmIdx < numContactManagers)
    {
        PxgContactManagerInput npWorkItem;
        pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

        PxsCachedTransform transformCached;
        PxsCachedTransform heightfieldTransformCached;
        pxgCachedTransformReadWarp(transformCached, transformCache + npWorkItem.transformCacheRef0);
        pxgCachedTransformReadWarp(heightfieldTransformCached, transformCache + npWorkItem.transformCacheRef1);

        const PxgTransform shapeToHeightfieldNoScale =
            pxgTransformInvTransform(heightfieldTransformCached.transform, transformCached.transform);

        PxgShape shape;
        pxgShapeReadWarp(shape, gpuShapes + npWorkItem.shapeRef0);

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

        const bool invalidate = pxgInvalidateManifold(shapeToHeightfieldNoScale,
            &multiManifolds[cmIdx], minMargin, ratio);

        if (!invalidate)
        {
            const float projectBreakingThreshold = minMargin * breakingThresholdRatio;

            lostContacts = pxgRefreshManifolds(shapeToHeightfieldNoScale, projectBreakingThreshold,
                multiManifolds + cmIdx);
        }

        const bool fullContactGen = invalidate || lostContacts;

        PxgShape heightFieldShape;
        pxgShapeReadWarp(heightFieldShape, gpuShapes + npWorkItem.shapeRef1);

        if (fullContactGen)
        {
            uint* heightfieldData = (uint*)heightFieldShape.hullOrMeshPtr;
            const uint nbRows = heightfieldData[0];
            const uint nbCols = heightfieldData[1];
            PxHeightFieldSample* samples = (PxHeightFieldSample*)(&heightfieldData[2]);

            const float oneOverHeightScale = 1.f / heightFieldShape.scale.scale.y;
            const float oneOverRowScale = 1.f / abs(heightFieldShape.scale.scale.x);
            const float oneOverlColScale = 1.f / abs(heightFieldShape.scale.scale.z);

            PxgBounds3 worldBound;
            pxgBoundsReadWarp(worldBound, bounds + npWorkItem.transformCacheRef0);

            PxgBounds3 localBound = pxgBoundsTransformFast(
                pxgTransformGetInverse(heightfieldTransformCached.transform), worldBound);
            const float contactDist = contactDistance[npWorkItem.transformCacheRef0] +
                contactDistance[npWorkItem.transformCacheRef1];
            localBound = pxgBoundsFattenFast(localBound, contactDist);

            localBound.minimum.x *= oneOverRowScale;
            localBound.minimum.y *= oneOverHeightScale;
            localBound.minimum.z *= oneOverlColScale;

            localBound.maximum.x *= oneOverRowScale;
            localBound.maximum.y *= oneOverHeightScale;
            localBound.maximum.z *= oneOverlColScale;

            if (heightFieldShape.scale.scale.x < 0.f)
            {
                const float temp = localBound.minimum.x;
                localBound.minimum.x = localBound.maximum.x;
                localBound.maximum.x = temp;
            }

            if (heightFieldShape.scale.scale.z < 0.f)
            {
                const float swap = localBound.minimum.z;
                localBound.minimum.z = localBound.maximum.z;
                localBound.maximum.z = swap;
            }

            bool boundsDontOverlap = false;

            if ((localBound.minimum.x > float(nbRows) - 1.f) || (localBound.minimum.z > float(nbCols) - 1.f)
                || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f))
            {
                boundsDontOverlap = true;
            }

            if (!boundsDontOverlap)
            {
                const uint minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
                const uint maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
                const uint minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
                const uint maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

                bool noTriangles = false;

                if ((2u * (maxColumn - minColumn) * (maxRow - minRow)) == 0u)
                    noTriangles = true;

                if (!noTriangles)
                {
                    const float miny = localBound.minimum.y;
                    const float maxy = localBound.maximum.y;

                    const uint columnSpan = maxColumn - minColumn;

                    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;
                    for (uint i = 0u; i < totalNumProcessed; i += PXG_WARP_SIZE)
                    {
                        bool result = false;
                        uint triangleIndex = 0xffffffffu;

                        const uint workIndex = idxInWarp + i;

                        if (workIndex < totalNumProcessed)
                        {
                            const uint index = workIndex / 2u;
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

                                const bool isMaterial1 = (workIndex & 1u) != 0u;
                                const uint material = isMaterial1 ? uint(sample.materialIndex1)
                                    : uint(sample.materialIndex0);
                                if (material != PXG_HF_MATERIAL_HOLE)
                                {
                                    triangleIndex = isMaterial1 ? ((vertexIndex << 1) + 1u)
                                        : (vertexIndex << 1);
                                    result = true;
                                }
                            }
                        }

                        const uint resultWarp = pxgBallot(result);
                        const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
                        uint validCount = countbits(resultWarp);

                        uint prevNbPairs = 0xffffffffu;
                        if (idxInWarp == 0u && validCount > 0u)
                            prevNbPairs = pxgAtomicAddU32(nbPairsFound, validCount);

                        prevNbPairs = pxgShfl(prevNbPairs, 0u);

                        if (result && (prevNbPairs + offset) < maxPairs)
                        {
                            stackBasePtr[prevNbPairs + offset] = uint4(cmIdx, triangleIndex,
                                nbPairsPerCM + offset, npWorkItem.shapeRef1);
                        }

                        if ((validCount > 0u) && ((validCount + prevNbPairs) >= maxPairs))
                            validCount = max(maxPairs, prevNbPairs) - prevNbPairs;

                        nbPairsPerCM += validCount;
                    }
                }
            }
        }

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

        PxgConvexMeshPair pairInfo;
        pairInfo.aToB = shapeToHeightfieldNoScale;
        pairInfo.cmIndex = int(cmIdx);
        pairInfo.startIndex = int(prevIntermArraysOffset);
        pairInfo.count = fullContactGen ? int(nbPairsPerCM) : int(PXG_CONVEX_TRIMESH_CACHED);
        pairInfo.roundedStartIndex = int(prevIntermArraysPaddedOffset);
        pairInfo.materialIndices = uint2(shape.materialIndex, heightFieldShape.materialIndex);

        pxgConvexMeshPairWriteWarp(cvxTrimeshPair + cmIdx, pairInfo);
    }
}

#if PXG_WGSL
void pxgHeightfieldMidphaseCoreWgsl(uint numContactManagers, float toleranceLength,
    uint cmInputs, uint transformCache, uint bounds,
    uint contactDistance, uint gpuShapes, uint cvxTrimeshPair,
    uint multiManifolds, uint cmOutputs,
    uint stackBasePtr, uint nbPairsFound, uint midphasePairsNum,
    uint midphasePairsNumPadded, uint maxPairs, uint idxInWarp, uint cmIdx)
{
    uint nbPairsPerCM = 0u;

    if (cmIdx < numContactManagers)
    {
        const uint cmInAddr = cmInputs + cmIdx * 16u;
        const uint shapeRef0 = pxgArenaU(cmInAddr + 0u);
        const uint shapeRef1 = pxgArenaU(cmInAddr + 4u);
        const uint cacheRef0 = pxgArenaU(cmInAddr + 8u);
        const uint cacheRef1 = pxgArenaU(cmInAddr + 12u);

        const PxsCachedTransform transformCached =
            pxgArenaLdCachedTransform(transformCache + cacheRef0 * 32u);
        const PxsCachedTransform heightfieldTransformCached =
            pxgArenaLdCachedTransform(transformCache + cacheRef1 * 32u);

        const PxgTransform shapeToHeightfieldNoScale =
            pxgTransformInvTransform(heightfieldTransformCached.transform, transformCached.transform);

        const PxgShapeWgsl shape = pxgArenaLdShapeWgsl(gpuShapes + shapeRef0 * 48u);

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

        bool lostContacts = false;
        const uint manifoldAddr = multiManifolds + cmIdx * 1216u;
        const bool invalidate = pxgInvalidateManifoldWgsl(shapeToHeightfieldNoScale,
            manifoldAddr, minMargin, ratio);

        if (!invalidate)
        {
            const float projectBreakingThreshold = minMargin * breakingThresholdRatio;
            lostContacts = pxgRefreshManifoldsWgsl(shapeToHeightfieldNoScale, projectBreakingThreshold,
                manifoldAddr);
        }

        const bool fullContactGen = invalidate || lostContacts;
        const PxgShapeWgsl heightFieldShape = pxgArenaLdShapeWgsl(gpuShapes + shapeRef1 * 48u);

        if (fullContactGen)
        {
            const uint heightfieldData = heightFieldShape.hullOrMeshPtrLo;
            const uint nbRows = pxgArenaU(heightfieldData + 0u);
            const uint nbCols = pxgArenaU(heightfieldData + 4u);
            const uint samples = heightfieldData + 8u;

            const float oneOverHeightScale = 1.f / heightFieldShape.scale.scale.y;
            const float oneOverRowScale = 1.f / abs(heightFieldShape.scale.scale.x);
            const float oneOverlColScale = 1.f / abs(heightFieldShape.scale.scale.z);

            const PxgBounds3 worldBound = pxgArenaLdBounds3(bounds + cacheRef0 * 24u);

            PxgBounds3 localBound = pxgBoundsTransformFast(
                pxgTransformGetInverse(heightfieldTransformCached.transform), worldBound);
            const float contactDist =
                pxgArenaF(contactDistance + cacheRef0 * 4u) +
                pxgArenaF(contactDistance + cacheRef1 * 4u);
            localBound = pxgBoundsFattenFast(localBound, contactDist);

            localBound.minimum.x *= oneOverRowScale;
            localBound.minimum.y *= oneOverHeightScale;
            localBound.minimum.z *= oneOverlColScale;

            localBound.maximum.x *= oneOverRowScale;
            localBound.maximum.y *= oneOverHeightScale;
            localBound.maximum.z *= oneOverlColScale;

            if (heightFieldShape.scale.scale.x < 0.f)
            {
                const float temp = localBound.minimum.x;
                localBound.minimum.x = localBound.maximum.x;
                localBound.maximum.x = temp;
            }

            if (heightFieldShape.scale.scale.z < 0.f)
            {
                const float swap = localBound.minimum.z;
                localBound.minimum.z = localBound.maximum.z;
                localBound.maximum.z = swap;
            }

            const bool boundsDontOverlap =
                (localBound.minimum.x > float(nbRows) - 1.f) || (localBound.minimum.z > float(nbCols) - 1.f)
                || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f);

            if (!boundsDontOverlap)
            {
                const uint minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
                const uint maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
                const uint minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
                const uint maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

                const bool noTriangles = (2u * (maxColumn - minColumn) * (maxRow - minRow)) == 0u;

                if (!noTriangles)
                {
                    const float miny = localBound.minimum.y;
                    const float maxy = localBound.maximum.y;
                    const uint columnSpan = maxColumn - minColumn;
                    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

                    for (uint i = 0u; i < totalNumProcessed; i += PXG_WARP_SIZE)
                    {
                        bool result = false;
                        uint triangleIndex = 0xffffffffu;
                        const uint workIndex = idxInWarp + i;

                        if (workIndex < totalNumProcessed)
                        {
                            const uint index = workIndex / 2u;
                            const uint vertexIndex = (minRow + index / columnSpan) * nbCols +
                                (minColumn + index % columnSpan);
                            const float h0 = pxgHfGetHeightWgsl(vertexIndex, samples);
                            const float h1 = pxgHfGetHeightWgsl(vertexIndex + 1u, samples);
                            const float h2 = pxgHfGetHeightWgsl(vertexIndex + nbCols, samples);
                            const float h3 = pxgHfGetHeightWgsl(vertexIndex + nbCols + 1u, samples);
                            const bool con0 = maxy < h0 && maxy < h1 && maxy < h2 && maxy < h3;
                            const bool con1 = miny > h0 && miny > h1 && miny > h2 && miny > h3;

                            if (!(con0 || con1))
                            {
                                const PxHeightFieldSample sample = pxgHfGetSampleWgsl(vertexIndex, samples);
                                const bool isMaterial1 = (workIndex & 1u) != 0u;
                                const uint material = isMaterial1 ? sample.materialIndex1 : sample.materialIndex0;
                                if (material != PXG_HF_MATERIAL_HOLE)
                                {
                                    triangleIndex = isMaterial1 ? ((vertexIndex << 1) + 1u)
                                        : (vertexIndex << 1);
                                    result = true;
                                }
                            }
                        }

                        const uint resultWarp = pxgBallot(result);
                        const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
                        uint validCount = countbits(resultWarp);

                        uint prevNbPairs = 0xffffffffu;
                        if (idxInWarp == 0u && validCount > 0u)
                            prevNbPairs = pxgArenaAtomicAddU(nbPairsFound, validCount);

                        prevNbPairs = pxgShfl(prevNbPairs, 0u);

                        if (result && (prevNbPairs + offset) < maxPairs)
                        {
                            pxgArenaStUint4(stackBasePtr + (prevNbPairs + offset) * 16u,
                                uint4(cmIdx, triangleIndex, nbPairsPerCM + offset, shapeRef1));
                        }

                        if ((validCount > 0u) && ((validCount + prevNbPairs) >= maxPairs))
                            validCount = max(maxPairs, prevNbPairs) - prevNbPairs;

                        nbPairsPerCM += validCount;
                    }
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
        pairInfo.aToB = shapeToHeightfieldNoScale;
        pairInfo.cmIndex = int(cmIdx);
        pairInfo.startIndex = int(prevIntermArraysOffset);
        pairInfo.count = fullContactGen ? int(nbPairsPerCM) : int(PXG_CONVEX_TRIMESH_CACHED);
        pairInfo.roundedStartIndex = int(prevIntermArraysPaddedOffset);
        pairInfo.pad = 0;
        pairInfo.materialIndices = uint2(shape.materialIndex, heightFieldShape.materialIndex);

        pxgArenaStConvexMeshPair(cvxTrimeshPair + cmIdx * 56u, pairInfo);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexHeightFieldMidphase(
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
    const uint maxPairs = pxgCalculateMaxPairs(stackSizeBytes, numContactManagers);
    const uint idxInWarp = groupThreadId.x & 31u;

    for (uint warpIdx = 0u; warpIdx < PXG_MIDPHASE_WARPS_PER_BLOCK; ++warpIdx)
    {
        const uint cmIdx = warpIdx + groupId.x * PXG_MIDPHASE_WARPS_PER_BLOCK;
        pxgHeightfieldMidphaseCoreWgsl(numContactManagers, toleranceLength, cmInputs, transformCache, bounds,
            contactDistance, gpuShapes, cvxTrimeshPair, multiManifolds, cmOutputs, stackPtr,
            stackOffset, midphasePairsNum, midphasePairsNumPadded, maxPairs, idxInWarp, cmIdx);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexHeightFieldMidphase(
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
    const uint maxPairs = pxgCalculateMaxPairs(stackSizeBytes, numContactManagers);

    pxgHeightfieldMidphaseCore(numContactManagers, toleranceLength, cmInputs, transformCache, bounds,
        contactDistance, gpuShapes, cvxTrimeshPair, multiManifolds, cmOutputs, (uint4*)stackPtr,
        stackOffset, midphasePairsNum, midphasePairsNumPadded, maxPairs, groupThreadId, groupId,
        groupDim);
}
#endif

// ---------------------------------------------------------------------------
// convexMeshPostProcess.cu

bool pxgFindTriangle(uint* orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | 0x80000000u;
    const uint index = pxgNpBinarySearchU32(orderedTriangleIndices, count, targetIndex);
    return index < count && orderedTriangleIndices[index] == targetIndex;
}

bool pxgFindFaceContactTriangle(uint* orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | PXG_TRIANGLE_SEARCH_FACE_CONTACT;
    const uint index = pxgNpBinarySearchU32(orderedTriangleIndices, count, targetIndex);
    return index < count && orderedTriangleIndices[index] == targetIndex;
}

bool pxgFindEdgeContactTriangle(uint* orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    const uint index = pxgNpBinarySearchU32(orderedTriangleIndices, count, targetIndex);
    return index < count && orderedTriangleIndices[index] == targetIndex;
}

#if PXG_WGSL
bool pxgFindFaceContactTriangleWgsl(uint orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | PXG_TRIANGLE_SEARCH_FACE_CONTACT;
    const uint index = pxgNpBinarySearchU32Wgsl(orderedTriangleIndices, count, targetIndex);
    return index < count && pxgArenaU(orderedTriangleIndices + index * 4u) == targetIndex;
}

bool pxgFindEdgeContactTriangleWgsl(uint orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    const uint index = pxgNpBinarySearchU32Wgsl(orderedTriangleIndices, count, targetIndex);
    return index < count && pxgArenaU(orderedTriangleIndices + index * 4u) == targetIndex;
}
#endif

#if PXG_WGSL
void pxgConvexTrimeshPostProcessCoreWgsl(uint cvxTrimeshPair, uint cvxTriNIPtr,
    uint cvxTriIntermDataPtr, uint orderedCvxTriIntermDataPtr, uint cvxTriSecondPassPairsPtr,
    uint gpuShapes, uint pairsGPU, uint nbSecondPassPairs, uint globalThreadIndex)
{
    const uint cvxTriSecondPassPairs = pxgArenaU(cvxTriSecondPassPairsPtr);
    const uint cvxTriNI = pxgArenaU(cvxTriNIPtr);

    const uint pairIdxPlusMask = pxgArenaU(cvxTriSecondPassPairs + globalThreadIndex * 4u);
    const uint pairIdx = pairIdxPlusMask & 0x1fffffffu;

    const uint4 curPair = pxgArenaLdUint4(pairsGPU + pairIdx * 16u);

    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;
    const uint shapeID = curPair.w;

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + cmIdx * 56u);
    const uint nbPairsPerCM = uint(pair.count);

    const uint pairStartIndex = uint(pair.startIndex);
    const uint orderedPairStartIndex = uint(pair.roundedStartIndex);
    const uint convexTriPairOffset = pairStartIndex + testOffset;

    const PxgConvexTriNormalAndIndex cvxni =
        pxgArenaLdConvexTriNormalAndIndex(cvxTriNI + convexTriPairOffset * 16u);
    const uint nbContacts = pxgCtniGetNbContacts(uint(cvxni.index));

    if (nbContacts == 0u)
        return;

    const PxgShapeWgsl trimeshShape = pxgArenaLdShapeWgsl(gpuShapes + shapeID * 48u);

    const uint orderedTriIndices = pxgArenaU(orderedCvxTriIntermDataPtr) + orderedPairStartIndex * 4u;

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;

    const uint4 trimesh_nbVerts_nbTris_nbAdjVertsTotal = pxgArenaLdUint4(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    trimeshGeomPtr = trimeshGeomPtr + 1168u * trimesh_nbVerts_nbTris_nbAdjVertsTotal.w;

    const uint numVerts = trimesh_nbVerts_nbTris_nbAdjVertsTotal.x;
    const uint numTris = trimesh_nbVerts_nbTris_nbAdjVertsTotal.y;

    trimeshGeomPtr = trimeshGeomPtr + 16u * numVerts;
    const uint trimeshTriIndices = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 16u * numTris;

    const uint trimeshTriAdjacencies = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 16u * numTris;

    trimeshGeomPtr = trimeshGeomPtr + 4u * numTris; // mGRB_faceRemap

    const uint accumulatedTriangleRefs = trimeshGeomPtr;
    trimeshGeomPtr = trimeshGeomPtr + 4u * (numVerts + 1u);

    const uint triangleReferences = trimeshGeomPtr;

    uint4 adjTriangles = pxgArenaLdUint4(trimeshTriAdjacencies + triangleIdx * 16u);
    uint4 indices = pxgArenaLdUint4(trimeshTriIndices + triangleIdx * 16u);

    const PxgVec3 scale = trimeshShape.scale.scale;
    const bool flipNormal = (scale.x * scale.y * scale.z) < 0.0f;
    if (flipNormal)
    {
        pxgSwapU32(adjTriangles.x, adjTriangles.z);
        pxgSwapU32(indices.y, indices.z);
    }

    const uint mask = pairIdxPlusMask & PXG_CTID_eMASK;

    bool needsProcessing = false;

    uint triangleIndex = 0xffffffffu;
    uint vertexIdx = 0xffffffffu;
    uint2 adjTriangles2;

    if (mask == PXG_CTID_eV0)
    {
        vertexIdx = indices.x;
        adjTriangles2 = uint2(adjTriangles.x, adjTriangles.z);
    }
    else if (mask == PXG_CTID_eV1)
    {
        vertexIdx = indices.y;
        adjTriangles2 = uint2(adjTriangles.x, adjTriangles.y);
    }
    else if (mask == PXG_CTID_eV2)
    {
        vertexIdx = indices.z;
        adjTriangles2 = uint2(adjTriangles.y, adjTriangles.z);
    }
    else if (mask == PXG_CTID_eE01)
    {
        triangleIndex = adjTriangles.x;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }
    else if (mask == PXG_CTID_eE12)
    {
        triangleIndex = adjTriangles.y;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }
    else if (mask == PXG_CTID_eE02)
    {
        triangleIndex = adjTriangles.z;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }

    if (triangleIndex != 0xffffffffu)
    {
        needsProcessing = pxgIsBoundaryEdge(triangleIndex) ||
            !pxgFindFaceContactTriangleWgsl(orderedTriIndices, triangleIndex, nbPairsPerCM);
    }
    else if (vertexIdx != 0xffffffffu)
    {
        needsProcessing = true;

        if (!(pxgIsBoundaryEdge(adjTriangles2.x) && pxgIsBoundaryEdge(adjTriangles2.y)))
        {
            const uint startIdx = pxgArenaU(accumulatedTriangleRefs + vertexIdx * 4u);
            const uint endIdx = pxgArenaU(accumulatedTriangleRefs + (vertexIdx + 1u) * 4u);

            for (uint idx = startIdx; idx < endIdx; ++idx)
            {
                const uint triIdx = pxgArenaU(triangleReferences + idx * 4u);

                if (pxgFindFaceContactTriangleWgsl(orderedTriIndices, triIdx, nbPairsPerCM) ||
                    pxgFindEdgeContactTriangleWgsl(orderedTriIndices, triIdx, nbPairsPerCM))
                {
                    needsProcessing = false;
                    break;
                }
            }
        }
    }

    if (!needsProcessing)
    {
        pxgArenaSetU(cvxTriNI + convexTriPairOffset * 16u + 12u, cvxni.index & 0x0ffffff);
    }
}
#else
void pxgConvexTrimeshPostProcessCore(PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr, PxgConvexTriIntermediateData** cvxTriIntermDataPtr,
    uint** orderedCvxTriIntermDataPtr, uint** cvxTriSecondPassPairsPtr, PxgShape* gpuShapes,
    uint4* pairsGPU, uint* nbSecondPassPairs, uint globalThreadIndex)
{
    uint* cvxTriSecondPassPairs = *cvxTriSecondPassPairsPtr;
    PxgConvexTriNormalAndIndex* cvxTriNI = *cvxTriNIPtr;

    const uint pairIdxPlusMask = cvxTriSecondPassPairs[globalThreadIndex];
    const uint pairIdx = pairIdxPlusMask & 0x1fffffffu;

    const uint4 curPair = pairsGPU[pairIdx];

    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;
    const uint shapeID = curPair.w;

    PxgConvexMeshPair pair = cvxTrimeshPair[cmIdx];
    const uint nbPairsPerCM = uint(pair.count);

    const uint pairStartIndex = uint(pair.startIndex);
    const uint orderedPairStartIndex = uint(pair.roundedStartIndex);
    const uint convexTriPairOffset = pairStartIndex + testOffset;

    PxgConvexTriNormalAndIndex cvxni = cvxTriNI[convexTriPairOffset];
    const uint nbContacts = pxgCtniGetNbContacts(uint(cvxni.index));

    if (nbContacts == 0u)
        return;

    PxgShape trimeshShape = gpuShapes[shapeID];

    uint* orderedTriIndices = (*orderedCvxTriIntermDataPtr) + orderedPairStartIndex;

    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    const uint4 trimesh_nbVerts_nbTris_nbAdjVertsTotal = *(uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u;

    trimeshGeomPtr = trimeshGeomPtr + 1168u * trimesh_nbVerts_nbTris_nbAdjVertsTotal.w;

    const uint numVerts = trimesh_nbVerts_nbTris_nbAdjVertsTotal.x;
    const uint numTris = trimesh_nbVerts_nbTris_nbAdjVertsTotal.y;

    trimeshGeomPtr = trimeshGeomPtr + 16u * numVerts;
    uint4* trimeshTriIndices = (uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u * numTris;

    uint4* trimeshTriAdjacencies = (uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16u * numTris;

    trimeshGeomPtr = trimeshGeomPtr + 4u * numTris; // mGRB_faceRemap

    uint* accumulatedTriangleRefs = (uint*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 4u * (numVerts + 1u);

    uint* triangleReferences = (uint*)(trimeshGeomPtr);

    uint4 adjTriangles = trimeshTriAdjacencies[triangleIdx];
    uint4 indices = trimeshTriIndices[triangleIdx];

    const PxgVec3 scale = trimeshShape.scale.scale;
    const bool flipNormal = (scale.x * scale.y * scale.z) < 0.0f;
    if (flipNormal)
    {
        pxgSwapU32(adjTriangles.x, adjTriangles.z);
        pxgSwapU32(indices.y, indices.z);
    }

    const uint mask = pairIdxPlusMask & PXG_CTID_eMASK;

    bool needsProcessing = false;

    uint triangleIndex = 0xffffffffu;
    uint vertexIdx = 0xffffffffu;
    uint2 adjTriangles2;

    if (mask == PXG_CTID_eV0)
    {
        vertexIdx = indices.x;
        adjTriangles2 = uint2(adjTriangles.x, adjTriangles.z);
    }
    else if (mask == PXG_CTID_eV1)
    {
        vertexIdx = indices.y;
        adjTriangles2 = uint2(adjTriangles.x, adjTriangles.y);
    }
    else if (mask == PXG_CTID_eV2)
    {
        vertexIdx = indices.z;
        adjTriangles2 = uint2(adjTriangles.y, adjTriangles.z);
    }
    else if (mask == PXG_CTID_eE01)
    {
        triangleIndex = adjTriangles.x;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }
    else if (mask == PXG_CTID_eE12)
    {
        triangleIndex = adjTriangles.y;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }
    else if (mask == PXG_CTID_eE02)
    {
        triangleIndex = adjTriangles.z;
        if (triangleIndex == 0xffffffffu)
            needsProcessing = true;
    }

    if (triangleIndex != 0xffffffffu)
    {
        needsProcessing = pxgIsBoundaryEdge(triangleIndex) ||
            !pxgFindFaceContactTriangle(orderedTriIndices, triangleIndex, nbPairsPerCM);
    }
    else if (vertexIdx != 0xffffffffu)
    {
        needsProcessing = true;

        if (!(pxgIsBoundaryEdge(adjTriangles2.x) && pxgIsBoundaryEdge(adjTriangles2.y)))
        {
            const uint startIdx = accumulatedTriangleRefs[vertexIdx];
            const uint endIdx = accumulatedTriangleRefs[vertexIdx + 1u];

            for (uint idx = startIdx; idx < endIdx; ++idx)
            {
                const uint triIdx = triangleReferences[idx];

                if (pxgFindFaceContactTriangle(orderedTriIndices, triIdx, nbPairsPerCM) ||
                    pxgFindEdgeContactTriangle(orderedTriIndices, triIdx, nbPairsPerCM))
                {
                    needsProcessing = false;
                    break;
                }
            }
        }
    }

    if (!needsProcessing)
        cvxTriNI[convexTriPairOffset].index = cvxni.index & 0x0ffffff;
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void convexTrimeshPostProcess(uint cvxTrimeshPair, uint cvxTriNIPtr, uint cvxTriIntermPtr,
    uint orderedCvxTriIntermPtr, uint cvxTriSecondPassPairsPtr, uint stackPtr, uint nbSecondPassPairs,
    uint shapes, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint nbTpProcess = pxgArenaU(nbSecondPassPairs);
    const uint sPairsGPU = stackPtr;
    const uint tid = groupThreadId.x + groupThreadId.y * 32u;
    const uint stride = pxgGridDimX() * 64u;

    for (uint globalThreadIdx = groupId.x * 64u + tid; globalThreadIdx < nbTpProcess;
        globalThreadIdx += stride)
    {
        pxgConvexTrimeshPostProcessCoreWgsl(cvxTrimeshPair, cvxTriNIPtr, cvxTriIntermPtr,
            orderedCvxTriIntermPtr, cvxTriSecondPassPairsPtr, shapes, sPairsGPU, nbSecondPassPairs,
            globalThreadIdx);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexTrimeshPostProcess(
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr,
    PxgConvexTriIntermediateData** cvxTriIntermPtr,
    uint** orderedCvxTriIntermPtr,
    uint** cvxTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbSecondPassPairs,
    PxgShape* shapes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbTpProcess = *nbSecondPassPairs;

    uint4* sPairsGPU = (uint4*)stackPtr;

    for (uint globalThreadIdx = groupId.x * groupDim.x + groupThreadId.x; globalThreadIdx < nbTpProcess;
        globalThreadIdx += gridBlocks * groupDim.x)
    {
        pxgConvexTrimeshPostProcessCore(cvxTrimeshPair, cvxTriNIPtr, cvxTriIntermPtr,
            orderedCvxTriIntermPtr, cvxTriSecondPassPairsPtr, shapes, sPairsGPU, nbSecondPassPairs,
            globalThreadIdx);
    }
}
#endif

void pxgConvexHeightfieldPostProcessCore(PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr, PxgConvexTriIntermediateData** cvxTriIntermDataPtr,
    uint** orderedCvxTriIntermDataPtr, uint** cvxTriSecondPassPairsPtr, PxgShape* gpuShapes,
    uint4* pairsGPU, uint* nbSecondPassPairs, uint globalThreadIndex)
{
    uint* cvxTriSecondPassPairs = *cvxTriSecondPassPairsPtr;
    PxgConvexTriNormalAndIndex* cvxTriNI = *cvxTriNIPtr;

    const uint pairIdxPlusMask = cvxTriSecondPassPairs[globalThreadIndex];
    const uint pairIdx = pairIdxPlusMask & 0x1fffffffu;

    const uint4 curPair = pairsGPU[pairIdx];

    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;
    const uint shapeID = curPair.w;

    PxgConvexMeshPair pair = cvxTrimeshPair[cmIdx];
    const uint nbPairsPerCM = uint(pair.count);
    const uint pairStartIndex = uint(pair.startIndex);
    const uint orderedPairStartIndex = uint(pair.roundedStartIndex);
    const uint convexTriPairOffset = pairStartIndex + testOffset;

    PxgConvexTriNormalAndIndex cvxni = cvxTriNI[convexTriPairOffset];
    const uint nbContacts = pxgCtniGetNbContacts(uint(cvxni.index));

    if (nbContacts == 0u)
        return;

    PxgShape heightFieldShape = gpuShapes[shapeID];

    const PxgVec3 scale = heightFieldShape.scale.scale;

    const float rowScale = scale.x;
    const float columnScale = scale.z;
    PxgVec3 handedness = pxgVec3(1.0f, 1.0f, 1.0f);
    bool wrongHanded = false;
    if (columnScale < 0.f)
    {
        wrongHanded = !wrongHanded;
        handedness.z = -1.0f;
    }
    if (rowScale < 0.f)
    {
        wrongHanded = !wrongHanded;
        handedness.x = -1.0f;
    }

    uint* orderedTriIndices = (*orderedCvxTriIntermDataPtr) + orderedPairStartIndex;

    uint* heightfieldData = (uint*)heightFieldShape.hullOrMeshPtr;
    const uint nbRows = heightfieldData[0];
    const uint nbCols = heightfieldData[1];
    PxHeightFieldSample* samples = (PxHeightFieldSample*)(&heightfieldData[2]);

    uint tVertexIndices[3];
    uint adjacencyIndices[3];

    if (wrongHanded)
    {
        pxgHfGetTriangleVertexIndices(triangleIdx, tVertexIndices[0], tVertexIndices[2],
            tVertexIndices[1], nbCols, samples);
        pxgHfGetTriangleAdjacencyIndices(triangleIdx, adjacencyIndices[2], adjacencyIndices[1],
            adjacencyIndices[0], nbRows, nbCols, samples);
    }
    else
    {
        pxgHfGetTriangleVertexIndices(triangleIdx, tVertexIndices[0], tVertexIndices[1],
            tVertexIndices[2], nbCols, samples);
        pxgHfGetTriangleAdjacencyIndices(triangleIdx, adjacencyIndices[0], adjacencyIndices[1],
            adjacencyIndices[2], nbRows, nbCols, samples);
    }

    bool needsProcessing = false;

    uint triangleIndex = 0xffffffffu;
    uint vertexIdx = 0xffffffffu;

    const uint mask = pairIdxPlusMask & PXG_CTID_eMASK;

    if (mask == PXG_CTID_eV0)
        vertexIdx = tVertexIndices[0];
    else if (mask == PXG_CTID_eV1)
        vertexIdx = tVertexIndices[1];
    else if (mask == PXG_CTID_eV2)
        vertexIdx = tVertexIndices[2];
    else if (mask == PXG_CTID_eE01)
        triangleIndex = adjacencyIndices[0];
    else if (mask == PXG_CTID_eE12)
        triangleIndex = adjacencyIndices[1];
    else if (mask == PXG_CTID_eE02)
        triangleIndex = adjacencyIndices[2];

    if (triangleIndex != 0xffffffffu)
    {
        needsProcessing = pxgIsActiveEdge(triangleIndex) &&
            !pxgFindTriangle(orderedTriIndices, triangleIndex, nbPairsPerCM);
    }
    else if (vertexIdx != 0xffffffffu)
    {
        const uint cellIdx = triangleIdx / 2u;

        const uint column = cellIdx % nbCols;
        const uint row = cellIdx / nbCols;
        const uint startRow = max(row, 1u) - 1u;
        const uint endRow = min(row, nbRows - 2u) + 1u;
        const uint startCol = max(column, 1u) - 1u;
        const uint endCol = min(column, nbCols - 2u) + 1u;

        needsProcessing = true;

        for (uint r = startRow; r <= endRow && needsProcessing; r++)
        {
            for (uint c = startCol; c <= endCol; ++c)
            {
                const uint cell = r * nbCols + c;

                uint triIdx = cell * 2u;
                if (wrongHanded)
                    pxgHfGetTriangleVertexIndices(triIdx, tVertexIndices[0], tVertexIndices[2],
                        tVertexIndices[1], nbCols, samples);
                else
                    pxgHfGetTriangleVertexIndices(triIdx, tVertexIndices[0], tVertexIndices[1],
                        tVertexIndices[2], nbCols, samples);

                if (tVertexIndices[0] == vertexIdx || tVertexIndices[1] == vertexIdx ||
                    tVertexIndices[2] == vertexIdx)
                {
                    if (pxgFindTriangle(orderedTriIndices, triIdx, nbPairsPerCM))
                    {
                        needsProcessing = false;
                        break;
                    }
                }

                triIdx = triIdx + 1u;
                if (wrongHanded)
                    pxgHfGetTriangleVertexIndices(triIdx, tVertexIndices[0], tVertexIndices[2],
                        tVertexIndices[1], nbCols, samples);
                else
                    pxgHfGetTriangleVertexIndices(triIdx, tVertexIndices[0], tVertexIndices[1],
                        tVertexIndices[2], nbCols, samples);

                if (tVertexIndices[0] == vertexIdx || tVertexIndices[1] == vertexIdx ||
                    tVertexIndices[2] == vertexIdx)
                {
                    if (pxgFindTriangle(orderedTriIndices, triIdx, nbPairsPerCM))
                    {
                        needsProcessing = false;
                        break;
                    }
                }
            }
        }
    }

    if (!needsProcessing)
        cvxTriNI[convexTriPairOffset].index = cvxni.index & 0x0ffffff;
}

#if PXG_WGSL
bool pxgFindTriangleWgsl(uint orderedTriangleIndices, uint targetIndexWithMask, uint count)
{
    const uint targetIndex = targetIndexWithMask | 0x80000000u;
    const uint index = pxgNpBinarySearchU32Wgsl(orderedTriangleIndices, count, targetIndex);
    return index < count && pxgArenaU(orderedTriangleIndices + index * 4u) == targetIndex;
}

void pxgConvexHeightfieldPostProcessCoreWgsl(uint cvxTrimeshPair,
    uint cvxTriNIPtr, uint cvxTriIntermDataPtr,
    uint orderedCvxTriIntermDataPtr, uint cvxTriSecondPassPairsPtr, uint gpuShapes,
    uint pairsGPU, uint nbSecondPassPairs, uint globalThreadIndex)
{
    const uint cvxTriSecondPassPairs = pxgArenaU(cvxTriSecondPassPairsPtr);
    const uint cvxTriNI = pxgArenaU(cvxTriNIPtr);

    const uint pairIdxPlusMask = pxgArenaU(cvxTriSecondPassPairs + globalThreadIndex * 4u);
    const uint pairIdx = pairIdxPlusMask & 0x1fffffffu;

    const uint4 curPair = pxgArenaLdUint4(pairsGPU + pairIdx * 16u);
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;
    const uint shapeID = curPair.w;

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + cmIdx * 56u);
    const uint nbPairsPerCM = uint(pair.count);
    const uint pairStartIndex = uint(pair.startIndex);
    const uint orderedPairStartIndex = uint(pair.roundedStartIndex);
    const uint convexTriPairOffset = pairStartIndex + testOffset;

    const PxgConvexTriNormalAndIndex cvxni =
        pxgArenaLdConvexTriNormalAndIndex(cvxTriNI + convexTriPairOffset * 16u);
    const uint nbContacts = pxgCtniGetNbContacts(uint(cvxni.index));

    if (nbContacts == 0u)
        return;

    const PxgShapeWgsl heightFieldShape = pxgArenaLdShapeWgsl(gpuShapes + shapeID * 48u);
    const PxgVec3 scale = heightFieldShape.scale.scale;
    const float rowScale = scale.x;
    const float columnScale = scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.f)
        wrongHanded = !wrongHanded;

    const uint orderedTriIndices = pxgArenaU(orderedCvxTriIntermDataPtr) + orderedPairStartIndex * 4u;

    const uint heightfieldData = heightFieldShape.hullOrMeshPtrLo;
    const uint nbRows = pxgArenaU(heightfieldData + 0u);
    const uint nbCols = pxgArenaU(heightfieldData + 4u);
    const uint samples = heightfieldData + 8u;

    uint tVertexIndices[3];
    uint adjacencyIndices[3];

    if (wrongHanded)
    {
        pxgHfGetTriangleVertexIndicesWgsl(triangleIdx, tVertexIndices[0], tVertexIndices[2],
            tVertexIndices[1], nbCols, samples);
        pxgHfGetTriangleAdjacencyIndicesWgsl(triangleIdx, adjacencyIndices[2], adjacencyIndices[1],
            adjacencyIndices[0], nbRows, nbCols, samples);
    }
    else
    {
        pxgHfGetTriangleVertexIndicesWgsl(triangleIdx, tVertexIndices[0], tVertexIndices[1],
            tVertexIndices[2], nbCols, samples);
        pxgHfGetTriangleAdjacencyIndicesWgsl(triangleIdx, adjacencyIndices[0], adjacencyIndices[1],
            adjacencyIndices[2], nbRows, nbCols, samples);
    }

    bool needsProcessing = false;
    uint triangleIndex = 0xffffffffu;
    uint vertexIdx = 0xffffffffu;

    const uint mask = pairIdxPlusMask & PXG_CTID_eMASK;
    if (mask == PXG_CTID_eV0)
        vertexIdx = tVertexIndices[0];
    else if (mask == PXG_CTID_eV1)
        vertexIdx = tVertexIndices[1];
    else if (mask == PXG_CTID_eV2)
        vertexIdx = tVertexIndices[2];
    else if (mask == PXG_CTID_eE01)
        triangleIndex = adjacencyIndices[0];
    else if (mask == PXG_CTID_eE12)
        triangleIndex = adjacencyIndices[1];
    else if (mask == PXG_CTID_eE02)
        triangleIndex = adjacencyIndices[2];

    if (triangleIndex != 0xffffffffu)
    {
        needsProcessing = pxgIsActiveEdge(triangleIndex) &&
            !pxgFindTriangleWgsl(orderedTriIndices, triangleIndex, nbPairsPerCM);
    }
    else if (vertexIdx != 0xffffffffu)
    {
        const uint cellIdx = triangleIdx / 2u;
        const uint column = cellIdx % nbCols;
        const uint row = cellIdx / nbCols;
        const uint startRow = max(row, 1u) - 1u;
        const uint endRow = min(row, nbRows - 2u) + 1u;
        const uint startCol = max(column, 1u) - 1u;
        const uint endCol = min(column, nbCols - 2u) + 1u;

        needsProcessing = true;

        for (uint r = startRow; r <= endRow && needsProcessing; r++)
        {
            for (uint c = startCol; c <= endCol; ++c)
            {
                const uint cell = r * nbCols + c;
                uint triIdx = cell * 2u;
                if (wrongHanded)
                    pxgHfGetTriangleVertexIndicesWgsl(triIdx, tVertexIndices[0], tVertexIndices[2],
                        tVertexIndices[1], nbCols, samples);
                else
                    pxgHfGetTriangleVertexIndicesWgsl(triIdx, tVertexIndices[0], tVertexIndices[1],
                        tVertexIndices[2], nbCols, samples);

                if (tVertexIndices[0] == vertexIdx || tVertexIndices[1] == vertexIdx ||
                    tVertexIndices[2] == vertexIdx)
                {
                    if (pxgFindTriangleWgsl(orderedTriIndices, triIdx, nbPairsPerCM))
                    {
                        needsProcessing = false;
                        break;
                    }
                }

                triIdx = triIdx + 1u;
                if (wrongHanded)
                    pxgHfGetTriangleVertexIndicesWgsl(triIdx, tVertexIndices[0], tVertexIndices[2],
                        tVertexIndices[1], nbCols, samples);
                else
                    pxgHfGetTriangleVertexIndicesWgsl(triIdx, tVertexIndices[0], tVertexIndices[1],
                        tVertexIndices[2], nbCols, samples);

                if (tVertexIndices[0] == vertexIdx || tVertexIndices[1] == vertexIdx ||
                    tVertexIndices[2] == vertexIdx)
                {
                    if (pxgFindTriangleWgsl(orderedTriIndices, triIdx, nbPairsPerCM))
                    {
                        needsProcessing = false;
                        break;
                    }
                }
            }
        }
    }

    if (!needsProcessing)
        pxgArenaSetU(cvxTriNI + convexTriPairOffset * 16u + 12u, uint(cvxni.index) & 0x0ffffffu);
}

[shader("compute")]
[numthreads(32, 2, 1)]
void convexHeightfieldPostProcess(
    uint cvxTrimeshPair,
    uint cvxTriNIPtr,
    uint cvxTriIntermPtr,
    uint orderedCvxTriIntermPtr,
    uint cvxTriSecondPassPairsPtr,
    uint stackPtr,
    uint nbSecondPassPairs,
    uint shapes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint sPairsGPU = stackPtr;
    const uint nbTpProcess = pxgArenaU(nbSecondPassPairs);
    const uint tid = groupThreadId.x + groupThreadId.y * 32u;
    const uint stride = pxgGridDimX() * 64u;

    for (uint globalThreadIdx = groupId.x * 64u + tid; globalThreadIdx < nbTpProcess;
        globalThreadIdx += stride)
    {
        pxgConvexHeightfieldPostProcessCoreWgsl(cvxTrimeshPair, cvxTriNIPtr, cvxTriIntermPtr,
            orderedCvxTriIntermPtr, cvxTriSecondPassPairsPtr, shapes, sPairsGPU, nbSecondPassPairs,
            globalThreadIdx);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexHeightfieldPostProcess(
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr,
    PxgConvexTriIntermediateData** cvxTriIntermPtr,
    uint** orderedCvxTriIntermPtr,
    uint** cvxTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbSecondPassPairs,
    PxgShape* shapes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    uint4* sPairsGPU = (uint4*)stackPtr;

    const uint nbTpProcess = *nbSecondPassPairs;

    for (uint globalThreadIdx = groupId.x * groupDim.x + groupThreadId.x; globalThreadIdx < nbTpProcess;
        globalThreadIdx += gridBlocks * groupDim.x)
    {
        pxgConvexHeightfieldPostProcessCore(cvxTrimeshPair, cvxTriNIPtr, cvxTriIntermPtr,
            orderedCvxTriIntermPtr, cvxTriSecondPassPairsPtr, shapes, sPairsGPU, nbSecondPassPairs,
            globalThreadIdx);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sortTriangleIndices(uint cvxTrimeshPair, uint orderedCvxTriIntermPtr, uint nbPairs,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lane = groupThreadId.x;
    for (uint w = 0u; w < 2u; ++w)
    {
        const uint globalWarpIndex = w + groupId.x * 2u;
        if (globalWarpIndex >= nbPairs)
            continue;

        const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + globalWarpIndex * 56u);
        const uint nbTriangles = uint(pair.count);
        const uint startIndex = uint(pair.roundedStartIndex);

        if (nbTriangles == 0u || nbTriangles == 0xffffffffu)
            continue;

        const uint nbUint4s = (nbTriangles + 3u) / 4u;
        const uint base = pxgArenaU(orderedCvxTriIntermPtr) + startIndex * 4u + (lane & 0u);
        pxgRadixSortSingleWarpKeysOnlyWgsl(base, nbTriangles, nbUint4s, base + nbUint4s * 16u, 8u);
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void sortTriangleIndices(
    PxgConvexMeshPair* cvxTrimeshPair,
    uint** orderedCvxTriIntermPtr,
    uint nbPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalWarpIndex = groupThreadId.y + groupId.x * groupDim.y;

    if (globalWarpIndex >= nbPairs)
        return;

    const uint nbTriangles = uint(cvxTrimeshPair[globalWarpIndex].count);
    const uint startIndex = uint(cvxTrimeshPair[globalWarpIndex].roundedStartIndex);

    if (nbTriangles == 0u || nbTriangles == 0xffffffffu)
        return;

    const uint nbUint4s = (nbTriangles + 3u) / 4u;

    uint4* base = (uint4*)((*orderedCvxTriIntermPtr) + startIndex);
    pxgRadixSortSingleWarpKeysOnly(base, nbTriangles, nbUint4s, base + nbUint4s, 8u);
}
#endif

#endif
