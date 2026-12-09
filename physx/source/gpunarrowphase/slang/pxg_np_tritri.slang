// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/convexMeshMidphase.cu: the SDF-driven
// triangle/triangle contact generator (`triangleTriangleCollision`) plus the
// `PxgPatchWriter` / `contactReduction`-driven patch-clustering helpers it
// shares with the mesh/mesh path.
//
// The reference keeps its scratch in `__shared__` and separates the phases
// with `__syncwarp()` and numbered `bar.sync` barriers. Slang has no warp
// barrier (`AllMemoryBarrierWithWaveSync()` is a fence, not an execution barrier), so
// every `__syncwarp()` becomes `AllMemoryBarrierWithWaveSync()`. The numbered
// block barriers become `GroupMemoryBarrierWithGroupSync()`: every warp of the
// block executes the same barrier sequence, so one barrier is equivalent to the
// reference's five.
//
// `SparseSDFTexture` samples a `cudaTextureObject_t` through `tex3D<float>`.
// Slang has no filtered 3D-texture builtin; the sample is the
// `__target_intrinsic` declaration from `pxg_np_particle.slang`, which the
// CUDA translation unit binds to the CUDA runtime API (see
// tools/pxg_np_tritri_slang_kernels.cu). Every other target keeps the
// fallback body, so this file still compiles for SPIR-V.
//
// Everything that is also defined by `pxg_np_particle.slang` or
// `pxg_np_convextri.slang` is re-declared here with a `pxgTt` prefix so the
// translation units can be merged by inclusion *or* linked side by side
// without duplicate symbols.

#ifndef PXG_NP_TRITRI_SLANG_H
#define PXG_NP_TRITRI_SLANG_H

#include "pxg_np_particle.slang"

#if PXG_WGSL
// The DX12 WebGPU adapter caps workgroup storage at 32768 B. The reference
// needs ~43768 B at 1024 threads / 128 patches, so the WGSL path uses a
// 512-thread block and 64 patches to fit; the CUDA/SPIR-V path keeps the
// reference capacities.
static const uint PXG_TT_BLOCK_SIZE = 512u;
static const uint PXG_TT_MAX_MESH_MESH_PATCHES2 = 64u;
#else
static const uint PXG_TT_BLOCK_SIZE = 1024u;
static const uint PXG_TT_MAX_MESH_MESH_PATCHES2 = PXG_MAX_MESH_MESH_PATCHES;
#endif
static const uint PXG_TT_WARP_SIZE = 32u;
static const uint PXG_TT_NUM_WARPS = PXG_TT_BLOCK_SIZE / PXG_TT_WARP_SIZE;
static const uint PXG_TT_MESH_MESH_CONTACT_LIMIT = 6u;
static const float PXG_TT_PATCH_ACCEPTANCE_EPS2 = 0.85f;
static const float PXG_TT_PATCH_ACCEPTANCE_EPS3 = 0.9995f;

// `groupshared` variables are file scope in Slang, so every `__shared__`
// buffer of the reference is a single file-scope array here.
groupshared uint pxgTtSdfOffset;
groupshared uint pxgTtPatchByteOffsetS;
groupshared uint pxgTtContactByteOffsetS;
groupshared uint pxgTtForceAndIndiceByteOffsetS;
groupshared uint pxgTtPatchStartIndexS[PXG_TT_MAX_MESH_MESH_PATCHES2];
groupshared PxgVec4 pxgTtTempPointsS[33u * PXG_TT_MESH_MESH_CONTACT_LIMIT];
groupshared uint pxgTtCountersS[PXG_TT_NUM_WARPS];
groupshared float pxgTtShMinSepS[PXG_TT_NUM_WARPS];
#if !PXG_WGSL
groupshared uint2 pxgTtTriangleIndicesS[PXG_TT_BLOCK_SIZE];
groupshared uint2 pxgTtTrianglesToSubdivideS[256];
#endif
groupshared uint pxgTtNumTrianglesToSubdivideS;
groupshared uint pxgTtAnyKeepS;
#if PXG_WGSL
groupshared uint pxgTtRunOuterSWgsl;
groupshared uint pxgTtCurTriSWgsl;
groupshared uint pxgTtNbTrisSWgsl;
groupshared uint pxgTtSubdivPerThreadSWgsl;
groupshared uint pxgTtTotalSumSWgsl;
groupshared uint pxgTtHasAnyContactsSWgsl;
groupshared uint pxgTtNbPatchesSWgsl;
groupshared int pxgTtRemainSWgsl;
groupshared uint pxgTtMinIBlockSWgsl;
groupshared uint pxgTtTotalContactsSWgsl;
#endif

// Block-wide copies of the per-pair inputs the reference keeps in `__shared__`.
groupshared PxgShape pxgTtShape0S;
groupshared PxgShape pxgTtShape1S;
groupshared PxsCachedTransform pxgTtTransform0S;
groupshared PxsCachedTransform pxgTtTransform1S;

// ---------------------------------------------------------------------------
// reduction.cuh: threadBlockCountAndBroadcast.

uint pxgTtThreadBlockCountAndBroadcast(bool threadContributesElement, uint groupThreadIndex)
{
    const uint threadIndexInWarp = groupThreadIndex & 31u;
    const uint warpIndex = groupThreadIndex >> 5u;

    const uint perWarpCount = countbits(pxgBallot(threadContributesElement));

    if (threadIndexInWarp == 0u)
        pxgTtCountersS[warpIndex] = perWarpCount;

    GroupMemoryBarrierWithGroupSync();

    return pxgNpWarpReductionU32(threadIndexInWarp < PXG_TT_NUM_WARPS ? pxgTtCountersS[threadIndexInWarp] : 0u);
}

// PxVec4::getXYZ().
PxgVec3 pxgTtVec4XYZ(PxgVec4 v) { return pxgVec3(v.x, v.y, v.z); }

// ---------------------------------------------------------------------------
// GuTriangleRefinement.h: recursive sub-triangle indexing. Each subdivision
// step turns one triangle into four; the id is (level << 26) | index.

void pxgTtGetSubTriangle4(uint id, inout PxgVec3 baryA, inout PxgVec3 baryB,
    inout PxgVec3 baryC)
{
    const PxgVec3 ab = 0.5f * (baryA + baryB);
    const PxgVec3 bc = 0.5f * (baryB + baryC);
    const PxgVec3 ca = 0.5f * (baryC + baryA);

    switch (id)
    {
    case 0u:
        baryB = ab;
        baryC = ca;
        break;
    case 1u:
        baryA = ab;
        baryC = bc;
        break;
    case 2u:
        baryA = ca;
        baryB = bc;
        break;
    default:
        baryA = ab;
        baryB = bc;
        baryC = ca;
        break;
    }
}

void pxgTtGetSubTriangle(inout PxgVec3 a, inout PxgVec3 b, inout PxgVec3 c, uint id,
    uint numSubdivisionSteps)
{
    for (uint i = 0u; i < numSubdivisionSteps; ++i)
    {
        const uint j = numSubdivisionSteps - i - 1u;
        uint local = id >> (2u * j);
        local = local & 3u;
        pxgTtGetSubTriangle4(local, a, b, c);
    }
}

uint pxgTtEncodeSubdivisionId(uint subdivisionLevel, uint subTriangleIndex)
{
    // 4 bits for the subdivision level, the rest for the index.
    const uint shift = 30u - 4u;
    return (subdivisionLevel << shift) | subTriangleIndex;
}

void pxgTtDecodeSubdivisionId(uint encodedId, out uint subdivisionLevel,
    out uint subTriangleIndex)
{
    const uint shift = 30u - 4u;
    subdivisionLevel = encodedId >> shift;
    subTriangleIndex = encodedId & ((1u << shift) - 1u);
}

// Increases the subdivision level by one and selects the sub-triangle that the
// extra level of subdivision created.
uint pxgTtElevateSubdivisionId(uint encodedId, uint subTriangle)
{
    uint subdivisionLevel;
    uint subTriangleIndex;
    pxgTtDecodeSubdivisionId(encodedId, subdivisionLevel, subTriangleIndex);

    return pxgTtEncodeSubdivisionId(subdivisionLevel + 1u, 4u * subTriangleIndex + subTriangle);
}

void pxgTtGetSubTriangleEncoded(inout PxgVec3 a, inout PxgVec3 b, inout PxgVec3 c,
    uint encodedSubIndex)
{
    uint subdivisionLevel;
    uint subTriangleIndex;
    pxgTtDecodeSubdivisionId(encodedSubIndex, subdivisionLevel, subTriangleIndex);
    pxgTtGetSubTriangle(a, b, c, subTriangleIndex, subdivisionLevel);
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh: triangle vertices in the collision space of the SDF mesh.

void pxgTtGetTriangleVertices(uint4* meshInd, float4* meshVerts, PxgMeshScale scale,
    PxgTransform t, uint triangleIndex, uint encodedSubIndex, out PxgVec3 a, out PxgVec3 b,
    out PxgVec3 c)
{
    const uint4 inds = meshInd[triangleIndex];

    a = pxgTransformPoint(t, pxgVertex2Shape(pxgFloat4ToVec3(meshVerts[inds.x]), scale.scale,
        scale.rotation));
    b = pxgTransformPoint(t, pxgVertex2Shape(pxgFloat4ToVec3(meshVerts[inds.y]), scale.scale,
        scale.rotation));
    c = pxgTransformPoint(t, pxgVertex2Shape(pxgFloat4ToVec3(meshVerts[inds.z]), scale.scale,
        scale.rotation));

    if (encodedSubIndex > 0u)
        pxgTtGetSubTriangleEncoded(a, b, c, encodedSubIndex);
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh: shared-index buffering.

#if !PXG_WGSL
// Returns the new number of elements in the buffer.
uint pxgTtAddIndexToBuffer(bool threadEmitsElement, uint2 index, uint nbElementsInBuffer,
    inout uint offset, uint targetCount, uint numWarps, uint groupThreadIndex)
{
    uint total;
    const uint exclusiveSum = pxgPartThreadBlockScanExclusive(threadEmitsElement ? 1u : 0u,
        total, numWarps, groupThreadIndex);

    if (threadEmitsElement)
    {
        const uint writeOffset = nbElementsInBuffer + exclusiveSum;

        if (writeOffset < targetCount)
            pxgTtTriangleIndicesS[writeOffset] = index;
        if (writeOffset == (targetCount - 1u))
        {
            // The thread that added the last element writes the new offset.
            offset = index.x + 1u;
        }
    }

    return min(total + nbElementsInBuffer, targetCount);
}
#endif

// TargetCount is the maximal size of sharedSubdivisionIndices.
uint pxgTtAddToRefinementBuffer(bool addToBuffer, uint ind, uint subInd,
    uint nbElementsInBuffer, uint maxRefinementLevel, uint numWarps, uint groupThreadIndex)
{
    uint subdivisionLevel;
    uint subTriangleIndex;
    pxgTtDecodeSubdivisionId(subInd, subdivisionLevel, subTriangleIndex);

    // Make sure the upper limit of refinement is never exceeded.
    const bool emit = addToBuffer && subdivisionLevel < maxRefinementLevel;

    uint total;
    const uint exclusiveSum = pxgPartThreadBlockScanExclusive(emit ? 1u : 0u, total,
        numWarps, groupThreadIndex);

    if (emit)
    {
        const uint writeOffset = nbElementsInBuffer + exclusiveSum;

        if (writeOffset < 256u)
        {
#if PXG_WGSL
            pxgTtTrianglesToSubdivideSWgsl[writeOffset][0] = ind;
            pxgTtTrianglesToSubdivideSWgsl[writeOffset][1] = subInd;
#else
            pxgTtTrianglesToSubdivideS[writeOffset] = uint2(ind, subInd);
#endif
        }
    }

    return min(total + nbElementsInBuffer, 256u);
}

float pxgTtTriangleRadiusSquared(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    const float third = 1.0f / 3.0f;
    const PxgVec3 center = third * (v0 + v1 + v2);
    return max(max(pxgMagnitudeSquared(v1 - v0), pxgMagnitudeSquared(v2 - v1)),
        pxgMagnitudeSquared(v0 - v2));
}

float pxgTtSdfRadiusSquared(PxgPartSparseSDFTexture sdfTexture)
{
    return pxgMagnitudeSquared(sdfTexture.sdfBoxHigher - sdfTexture.sdfBoxLower);
}

// ---------------------------------------------------------------------------
// sdfCollision.cuh: findInterestingTrianglesA (SDF narrow-band culling).

#if !PXG_WGSL
uint pxgTtFindInterestingTrianglesA(uint mesh0NbPrimitives, uint4* mesh0Ind, float4* mesh0Verts,
    PxgMeshScale scale0, PxgMeshScale scale1, float tolerance, PxgPartSparseSDFTexture sdfMesh1,
    PxgTransform aToB, inout uint startIndex, uint nbSubdivisionIndices,
    uint numWarps, uint3 groupThreadId, uint3 groupDim)
{
    const uint threadIdxX = groupThreadId.x;
    const uint targetCount = min(groupDim.x, PXG_TT_BLOCK_SIZE);

    if (threadIdxX == 0u)
        pxgTtSdfOffset = startIndex;

    GroupMemoryBarrierWithGroupSync();

    const uint nbPrimitives = mesh0NbPrimitives;
    uint sharedIndicesCount = 0u;

    for (uint i = startIndex;
        (i < nbPrimitives || nbSubdivisionIndices > 0u) && sharedIndicesCount < targetCount;)
    {
        uint ind;
        uint subdivisionLevel = 0u;

        if (threadIdxX < 4u * nbSubdivisionIndices)
        {
            const uint2 v = pxgTtTrianglesToSubdivideS[threadIdxX >> 2u];
            ind = v.x;
            subdivisionLevel = pxgTtElevateSubdivisionId(v.y, threadIdxX & 3u);
        }
        else
        {
            ind = i + threadIdxX - min(targetCount, 4u * nbSubdivisionIndices);
        }

        // All sub-division triangles are consumed in the first run because of
        // the limited size of sharedSubdivisionIndices.
        i += groupDim.x - min(targetCount, 4u * nbSubdivisionIndices);
        nbSubdivisionIndices = 0u;

        bool addToBuffer = false;
        if (ind < nbPrimitives)
        {
            PxgVec3 v0;
            PxgVec3 v1;
            PxgVec3 v2;
            pxgTtGetTriangleVertices(mesh0Ind, mesh0Verts, scale0, aToB, ind, subdivisionLevel, v0,
                v1, v2);

            const float third = 1.f / 3.f;
            const PxgVec3 centroid = (v0 + v1 + v2) * third;

            const float distInSDFSpace1 = pxgPartSdfDistance(sdfMesh1,
                pxgShape2Vertex(centroid, scale1.scale, scale1.rotation));
            float boundingSphereRadius = sqrt(max(pxgMagnitudeSquared(v0 - centroid),
                max(pxgMagnitudeSquared(v1 - centroid), pxgMagnitudeSquared(v2 - centroid))));
            boundingSphereRadius /= min(scale1.scale.x, min(scale1.scale.y, scale1.scale.z));

            addToBuffer = distInSDFSpace1 < (boundingSphereRadius + tolerance);
        }

        GroupMemoryBarrierWithGroupSync();
        sharedIndicesCount = pxgTtAddIndexToBuffer(addToBuffer, uint2(ind, subdivisionLevel),
            sharedIndicesCount, pxgTtSdfOffset, targetCount, numWarps, threadIdxX);
    }

    GroupMemoryBarrierWithGroupSync();

    if (startIndex != pxgTtSdfOffset)
        startIndex = pxgTtSdfOffset;
    else
        startIndex = nbPrimitives;

    return sharedIndicesCount;
}
#endif

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu: patch / contact clustering.

struct PxgTtPatch
{
    PxgVec4 KeepPoints[PXG_TT_MESH_MESH_CONTACT_LIMIT]; // The w component is the separation.
    PxgVec3 Normal;
    float Deepest;
    uint PointCount;
};

struct PxgTtContact
{
    PxgVec3 pos;
    float separation;
    PxgVec3 normal;
    uint8_t candidateContact;
};

groupshared PxgTtPatch pxgTtPatchesS[PXG_TT_MAX_MESH_MESH_PATCHES2];

void pxgTtMarkAsProcessed(inout PxgTtContact contact)
{
    contact.candidateContact = 0u;
    contact.separation = PXG_MAX_REAL;
    contact.normal = pxgVec3Zero();
}

#if PXG_WGSL
// Workgroup-uniform 32-lane contact reduction for multi-warp [numthreads(512, 1, 1)]:
// every warp executes the exact same collective barrier/shuffle sequence.
int pxgTtContactReduce2BlockWgsl(PxgVec3 pointRaw, float separation, PxgVec3 normal, int allMask,
    float clusterBias)
{
    const PxgVec3 point0 = pointRaw - normal * pxgDot(pointRaw, normal);
    const float distToOrigin = pxgMagnitude(point0);
    const float initialPointCriteria = distToOrigin;
    const float distanceAdjustment = -separation;

    float v, w;
    const uint threadIndexInWarp = pxgLaneIndex();
    const uint newCount = countbits(uint(allMask));
    const bool needReduce = newCount > PXG_TT_MESH_MESH_CONTACT_LIMIT;
    const uint activeMask = needReduce ? uint(allMask) : 0xFFFFFFFFu;

    const PxgVec3 point = point0;

    const int i0 = pxgMaxIndex(initialPointCriteria + distanceAdjustment, activeMask, v);
    int mask = 1 << i0;
    const float dist = pxgMagnitude(pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u) - point);
    const uint m1 = activeMask & ~uint(mask);
    const int i1 = pxgMaxIndex(dist + distanceAdjustment, m1 != 0u ? m1 : 1u, v);
    if (m1 != 0u)
        mask |= 1 << i1;

    const PxgVec3 dir = pxgCross(normal,
        pxgShuffleVec3(PXG_FULL_MASK, point, i1, 32u) - pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u));

    const float d = pxgDot(dir, point - pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u));

    const uint m2 = activeMask & ~uint(mask);
    const int f = pxgMaxIndex(d + distanceAdjustment, m2 != 0u ? m2 : 1u, v);
    if (m2 != 0u)
        mask |= (1 << f);

    const uint m3 = activeMask & ~uint(mask);
    const int g = pxgMinIndex(d - distanceAdjustment, m3 != 0u ? m3 : 1u, w);
    if (m3 != 0u)
        mask |= (1 << g);

    const bool predicate = (countbits(uint(mask)) == 4u);
    const uint m4 = activeMask & ~uint(mask);
    const int i4 = pxgMinIndex(separation, (predicate && m4 != 0u) ? m4 : 1u, v);
    if (predicate && m4 != 0u)
        mask |= (1 << i4);

    float sep = separation;
    if ((mask & (1 << int(threadIndexInWarp))) != 0)
        sep -= clusterBias;

    int nbClusters = 0;
    int label = -1;
    float bestDist = PXG_MAX_REAL;
    for (uint b = 0u; b < 5u; ++b)
    {
        const uint curM = uint(mask);
        const int cand = (curM != 0u) ? int(pxgLowestSetIndex(curM)) : 0;
        const PxgVec3 candPt = pxgShuffleVec3(PXG_FULL_MASK, point, cand, 32u);
        if (curM != 0u)
        {
            const float dd = pxgMagnitudeSquared(point - candPt);
            if (dd < bestDist)
            {
                bestDist = dd;
                label = nbClusters;
            }
            nbClusters++;
            mask &= (mask - 1);
        }
    }

    int outMask = 0;
    for (int c = 0; c < int(PXG_TT_MESH_MESH_CONTACT_LIMIT); ++c)
    {
        const int cluster = int(pxgBallot(label == c)) & int(activeMask);
        const uint rem = activeMask & ~uint(outMask);
        const bool isClusterPass = c < nbClusters;
        const uint pickMask = isClusterPass
            ? ((cluster != 0) ? uint(cluster) : 1u)
            : ((rem != 0u) ? rem : 1u);
        const int picked = pxgMinIndex(sep, pickMask, v);
        if (isClusterPass)
        {
            if (cluster != 0)
                outMask |= (1 << picked);
        }
        else if (rem != 0u)
        {
            outMask |= (1 << picked);
        }
    }

    return needReduce ? outMask : allMask;
}

int pxgTtPickMaxScalarWgsl(float valArr[32], uint umask)
{
    float best = -PXG_MAX_REAL;
    int bestIdx = -1;
    for (uint i = 0u; i < 32u; ++i)
    {
        if ((umask & (1u << i)) != 0u && valArr[i] > best)
        {
            best = valArr[i];
            bestIdx = int(i);
        }
    }
    return bestIdx;
}

int pxgTtPickMinScalarWgsl(float valArr[32], uint umask)
{
    float best = PXG_MAX_REAL;
    int bestIdx = -1;
    for (uint i = 0u; i < 32u; ++i)
    {
        if ((umask & (1u << i)) != 0u && valArr[i] < best)
        {
            best = valArr[i];
            bestIdx = int(i);
        }
    }
    return bestIdx;
}

int pxgTtReduce32ScalarWgsl(PxgVec3 ptArr[32], float sepArr[32], PxgVec3 nor, int allMask, float clusterBias)
{
    uint countAll = countbits(uint(allMask));
    if (countAll <= PXG_TT_MESH_MESH_CONTACT_LIMIT)
        return allMask;

    PxgVec3 proj[32];
    float dist0[32];
    for (uint i = 0u; i < 32u; ++i)
    {
        proj[i] = ptArr[i] - nor * pxgDot(ptArr[i], nor);
        dist0[i] = pxgMagnitude(proj[i]);
    }

    float score[32];
    for (uint i = 0u; i < 32u; ++i)
        score[i] = dist0[i] - sepArr[i];
    const int i0 = pxgTtPickMaxScalarWgsl(score, uint(allMask));
    int mask = (i0 >= 0) ? (1 << i0) : 0;

    if (i0 >= 0)
    {
        for (uint i = 0u; i < 32u; ++i)
            score[i] = pxgMagnitude(proj[uint(i0)] - proj[i]) - sepArr[i];
        const int i1 = pxgTtPickMaxScalarWgsl(score, uint(allMask) & ~uint(mask));
        if (i1 >= 0)
        {
            mask |= (1 << i1);
            const PxgVec3 dir = pxgCross(nor, proj[uint(i1)] - proj[uint(i0)]);
            float dplus[32];
            float dminus[32];
            for (uint i = 0u; i < 32u; ++i)
            {
                const float d = pxgDot(dir, proj[i] - proj[uint(i0)]);
                dplus[i] = d - sepArr[i];
                dminus[i] = d + sepArr[i];
            }
            const int f = pxgTtPickMaxScalarWgsl(dplus, uint(allMask) & ~uint(mask));
            if (f >= 0) mask |= (1 << f);
            const int g = pxgTtPickMinScalarWgsl(dminus, uint(allMask) & ~uint(mask));
            if (g >= 0) mask |= (1 << g);
        }
    }

    if (countbits(uint(mask)) == 4u)
    {
        const int i4 = pxgTtPickMinScalarWgsl(sepArr, uint(allMask) & ~uint(mask));
        if (i4 >= 0) mask |= (1 << i4);
    }

    float sepBiased[32];
    for (uint i = 0u; i < 32u; ++i)
        sepBiased[i] = ((mask & (1 << int(i))) != 0) ? (sepArr[i] - clusterBias) : sepArr[i];

    int label[32];
    for (uint i = 0u; i < 32u; ++i)
        label[i] = -1;
    int nbClusters = 0;
    for (uint i = 0u; i < 32u; ++i)
        dist0[i] = PXG_MAX_REAL;
    for (int m = mask; m != 0; nbClusters++, m &= (m - 1))
    {
        const uint ci = firstbitlow(uint(m));
        for (uint i = 0u; i < 32u; ++i)
        {
            const float dd = pxgMagnitudeSquared(proj[i] - proj[ci]);
            if (dd < dist0[i])
            {
                dist0[i] = dd;
                label[i] = nbClusters;
            }
        }
    }

    int outMask = 0;
    for (int c = 0; c < nbClusters; ++c)
    {
        uint cmask = 0u;
        for (uint i = 0u; i < 32u; ++i)
        {
            if (label[i] == c && (uint(allMask) & (1u << i)) != 0u)
                cmask |= (1u << i);
        }
        if (cmask != 0u)
        {
            const int p = pxgTtPickMinScalarWgsl(sepBiased, cmask);
            if (p >= 0) outMask |= (1 << p);
        }
    }
    for (uint c = uint(nbClusters); c < PXG_TT_MESH_MESH_CONTACT_LIMIT; ++c)
    {
        const uint rem = uint(allMask) & ~uint(outMask);
        if (rem == 0u)
            break;
        const int p = pxgTtPickMinScalarWgsl(sepBiased, rem);
        if (p >= 0) outMask |= (1 << p);
    }
    return outMask;
}

void pxgTtReduceContactsSingleThreadWgsl(bool patchCreationMode, uint index, uint totalContacts,
    PxgVec3 nor, float clusterBias)
{
    uint currentContactMask = 0u;
    PxgVec3 pA[32];
    float sep[32];
    bool hasContact[32];
    for (uint i = 0u; i < 32u; ++i)
    {
        pA[i] = pxgVec3Zero();
        sep[i] = 0.0f;
        hasContact[i] = false;
    }

    const uint maxCounter = 100u;
    uint counter2 = 0u;
    for (uint c = 0u; c < totalContacts && counter2 < maxCounter;)
    {
        ++counter2;
        const uint readMask = ~currentContactMask;
        uint prefix = 0u;
        for (uint lane = 0u; lane < 32u; ++lane)
        {
            const bool maskBit = (readMask & (1u << lane)) != 0u;
            const bool needsContact = patchCreationMode ? maskBit : !hasContact[lane];
            const uint readIndex = c + prefix;
            if (maskBit)
                ++prefix;
            if (needsContact && readIndex < totalContacts)
            {
                const PxgVec4 p = pxgTtTempPointsS[readIndex];
                pA[lane] = pxgTtVec4XYZ(p);
                sep[lane] = p.w;
                hasContact[lane] = true;
            }
        }
        c += countbits(readMask);

        uint mask = 0u;
        for (uint lane = 0u; lane < 32u; ++lane)
        {
            if (hasContact[lane])
                mask |= (1u << lane);
        }
        currentContactMask = uint(pxgTtReduce32ScalarWgsl(pA, sep, nor, int(mask), clusterBias));
        for (uint lane = 0u; lane < 32u; ++lane)
            hasContact[lane] = (currentContactMask & (1u << lane)) != 0u;
    }

    float deepest = PXG_MAX_REAL;
    uint nbContacts = 0u;
    for (uint lane = 0u; lane < 32u; ++lane)
    {
        if ((currentContactMask & (1u << lane)) != 0u)
        {
            deepest = min(deepest, sep[lane]);
            pxgTtPatchesS[index].KeepPoints[nbContacts++] =
                pxgVec4(pA[lane].x, pA[lane].y, pA[lane].z, sep[lane]);
        }
    }
    pxgTtPatchesS[index].Deepest = deepest;
    pxgTtPatchesS[index].PointCount = nbContacts;
}
#endif

// Must be called by full warps.
void pxgTtReduceContactsSingleWarp(bool patchCreationMode, uint index, uint totalContacts,
    PxgVec3 nor, float clusterBias)
{
    const uint threadIndexInWarp = WaveGetLaneIndex();

    uint currentContactMask = 0u;

    PxgVec3 pA = pxgVec3Zero();
    float sep = 0.0f;
    bool hasContact = false;

    uint nbContacts = 0u;

    const uint maxCounter = 100u;
    uint counter2 = 0u;
    for (uint c = 0u; c < totalContacts && counter2 < maxCounter;)
    {
        ++counter2;

        // Calculate my read index (where I'm offset from...).
        const uint readMask = ~currentContactMask;
        const bool needsContact = patchCreationMode
            ? ((readMask & (1u << threadIndexInWarp)) != 0u) : !hasContact;
        const uint readIndex = c + pxgWarpScanExclusiveMask(readMask, threadIndexInWarp);

        if (needsContact && readIndex < totalContacts)
        {
            const PxgVec4 p = pxgTtTempPointsS[readIndex];
            pA = pxgTtVec4XYZ(p);
            sep = p.w;
            hasContact = true;
        }

        c += countbits(readMask);

        // Mask every thread that has a contact.
        currentContactMask = pxgBallot(hasContact);
        currentContactMask = uint(pxgContactReduce2(true, true, PXG_TT_MESH_MESH_CONTACT_LIMIT,
            false, pA, sep, nor, int(currentContactMask), clusterBias));
        hasContact = (currentContactMask & (1u << threadIndexInWarp)) != 0u;
    }

    // Find the deepest penetration value. Don't write patches[index].Deepest
    // directly: it lives in shared memory and minIndex needs a register.
    float deepest;
    pxgMinIndex(sep, currentContactMask, deepest);
    pxgTtPatchesS[index].Deepest = deepest;

    nbContacts = countbits(currentContactMask);

    // Now output to the retained patch.
    if (threadIndexInWarp == 0u)
        pxgTtPatchesS[index].PointCount = nbContacts;

    if ((currentContactMask & (1u << threadIndexInWarp)) != 0u)
    {
        const uint offset = pxgWarpScanExclusiveMask(currentContactMask, threadIndexInWarp);
        pxgTtPatchesS[index].KeepPoints[offset] = pxgVec4(pA.x, pA.y, pA.z, sep);
    }
}

struct PxgTtPatchWriter
{
    PxContactPatch* patches;
    float4* contacts;
};

PxgTtPatchWriter pxgTtCreatePatchWriterFullThreadBlock(uint pairIndex,
    PxsContactManagerOutput* cmOutputs, uint8_t* contactStream, uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters, uint* touchChangeFlags,
    uint* patchChangeFlags, uint8_t* startContactPatches, uint8_t* startContactPoints,
    uint8_t* startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    uint numPatchesToKeep, uint totalNumContacts, uint groupThreadIndex)
{
    if (groupThreadIndex == 0u)
    {
        pxgTtPatchByteOffsetS = 0xFFFFFFFFu;
        pxgTtContactByteOffsetS = 0xFFFFFFFFu;
        pxgTtForceAndIndiceByteOffsetS = 0xFFFFFFFFu;
    }

    GroupMemoryBarrierWithGroupSync();

    PxsContactManagerOutput* output = cmOutputs + pairIndex;

    const uint allflags = ((uint*)(&output->allflagsStart))[0];
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (numPatchesToKeep != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    bool overflow = false;

    if (groupThreadIndex == 0u)
    {
        if (totalNumContacts != 0u)
        {
            pxgTtPatchByteOffsetS = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes,
                64u * numPatchesToKeep);
            pxgTtContactByteOffsetS = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes,
                16u * totalNumContacts);
            pxgTtForceAndIndiceByteOffsetS = pxgAtomicAddU32(
                &patchAndContactCounters->forceAndIndiceBytes, 4u * totalNumContacts);

            if (pxgTtPatchByteOffsetS + 64u * numPatchesToKeep > patchBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
                pxgTtPatchByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if (pxgTtContactByteOffsetS + 16u * totalNumContacts > contactBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
                pxgTtContactByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if ((pxgTtForceAndIndiceByteOffsetS + 4u * totalNumContacts * 2u) > forceBytesLimit)
            {
                InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
                pxgTtForceAndIndiceByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if (overflow)
            {
                numPatchesToKeep = 0u;
                totalNumContacts = 0u;

                statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                statusFlags |= PXG_CM_eHAS_NO_TOUCH;
            }
        }

        {
            const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
            const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
            const bool currentlyHasTouch = numPatchesToKeep != 0u;

            const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
            touchChangeFlags[pairIndex] = change ? 1u : 0u;
            patchChangeFlags[pairIndex] = (prevPatches != numPatchesToKeep) ? 1u : 0u;
        }

        {
            ((uint*)(&output->allflagsStart))[0] = pxgMergeU16(
                pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatchesToKeep, 0u));
            output->nbContacts = uint16_t(totalNumContacts);

            if (!overflow)
            {
                output->contactForces = (float*)(startContactForces + pxgTtForceAndIndiceByteOffsetS);
                output->contactPatches = startContactPatches + pxgTtPatchByteOffsetS;
                output->contactPoints = startContactPoints + pxgTtContactByteOffsetS;
            }
            else
            {
                output->contactForces = (float*)0;
                output->contactPatches = (uint8_t*)0;
                output->contactPoints = (uint8_t*)0;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    PxgTtPatchWriter result;
    result.patches = pxgTtPatchByteOffsetS != 0xFFFFFFFFu
        ? (PxContactPatch*)(patchStream + pxgTtPatchByteOffsetS) : (PxContactPatch*)0;
    result.contacts = pxgTtContactByteOffsetS != 0xFFFFFFFFu
        ? (float4*)(contactStream + pxgTtContactByteOffsetS) : (float4*)0;

    return result;
}

struct PxgTtContactMaterialProperties
{
    float staticFriction;
    float dynamicFriction;
    float combinedRestitution;
    float damping;
    uint materialFlags;
    uint materialIndex0;
    uint materialIndex1;
};

void pxgTtGetContactMaterialProperties(PxgShape shape0, PxgShape shape1,
    PxsMaterialData* materials, out PxgTtContactMaterialProperties result)
{
    pxgCombineMaterialsIndexed(materials, shape0.materialIndex, shape1.materialIndex,
        result.staticFriction, result.dynamicFriction, result.combinedRestitution,
        result.materialFlags, result.damping);
    result.materialIndex0 = shape0.materialIndex;
    result.materialIndex1 = shape1.materialIndex;
}

void pxgTtWriteContactPatch(PxgTtPatchWriter writer, uint patchIndex, uint startContactIndex,
    PxgVec3 patchNormal, uint nbContactPoints, PxgTtContactMaterialProperties cmp)
{
    if (writer.patches != (PxContactPatch*)0)
    {
        PxContactPatch* patch = &writer.patches[patchIndex];
        patch->normal = patchNormal;
        patch->nbContacts = uint8_t(nbContactPoints);
        patch->startContactIndex = uint16_t(startContactIndex);
        patch->staticFriction = cmp.staticFriction;
        patch->dynamicFriction = cmp.dynamicFriction;
        patch->damping = cmp.damping;
        patch->restitution = cmp.combinedRestitution;
        patch->materialIndex0 = uint16_t(cmp.materialIndex0);
        patch->materialIndex1 = uint16_t(cmp.materialIndex1);
        patch->materialFlags = uint8_t(cmp.materialFlags);
        patch->mMassModification[0] = 1.f;
        patch->mMassModification[1] = 1.f;
        patch->mMassModification[2] = 1.f;
        patch->mMassModification[3] = 1.f;
        patch->internalFlags = 0u;
    }
}

void pxgTtWritePatchesAndContacts(PxsCachedTransform transform0, PxsCachedTransform transform1,
    PxgShape shape0, PxgShape shape1, bool isFlipped, uint pairIndex,
    PxsContactManagerOutput* cmOutputs, PxsMaterialData* materials, uint8_t* contactStream,
    uint8_t* patchStream, PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags, uint8_t* startContactPatches,
    uint8_t* startContactPoints, uint8_t* startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint numPatchesToKeep,
    uint groupThreadIndex)
{
    uint count = 0u;
    if (groupThreadIndex < numPatchesToKeep)
        count = pxgTtPatchesS[groupThreadIndex].PointCount;

    uint totalSum;
    const uint id = pxgPartThreadBlockScanExclusive(count, totalSum,
        PXG_TT_NUM_WARPS, groupThreadIndex);
    if (groupThreadIndex < PXG_TT_MAX_MESH_MESH_PATCHES2)
        pxgTtPatchStartIndexS[groupThreadIndex] = id;

    // No need for a barrier here: createPatchWriterFullThreadBlock has one.

    const PxgTtPatchWriter patchWriter = pxgTtCreatePatchWriterFullThreadBlock(pairIndex,
        cmOutputs, contactStream, patchStream, patchAndContactCounters, touchChangeFlags,
        patchChangeFlags, startContactPatches, startContactPoints, startContactForces,
        patchBytesLimit, contactBytesLimit, forceBytesLimit, numPatchesToKeep, totalSum,
        groupThreadIndex);

    if (groupThreadIndex < numPatchesToKeep)
    {
        PxgTtContactMaterialProperties contactMaterialProperties;
        pxgTtGetContactMaterialProperties(isFlipped ? shape1 : shape0, isFlipped ? shape0 : shape1,
            materials, contactMaterialProperties);

        const PxgTtPatch p = pxgTtPatchesS[groupThreadIndex];
        const PxgVec3 normal = pxgQuatRotate(transform1.transform.q, p.Normal);
        pxgTtWriteContactPatch(patchWriter, groupThreadIndex,
            pxgTtPatchStartIndexS[groupThreadIndex], isFlipped ? normal : -normal, p.PointCount,
            contactMaterialProperties);
    }

    const uint patchIndex = (groupThreadIndex / PXG_TT_MESH_MESH_CONTACT_LIMIT);
    if (patchIndex < numPatchesToKeep)
    {
        const PxgTtPatch patch = pxgTtPatchesS[patchIndex];
        const uint idx = groupThreadIndex % PXG_TT_MESH_MESH_CONTACT_LIMIT;
        if (idx < patch.PointCount)
        {
            const uint writeIndex = pxgTtPatchStartIndexS[patchIndex] + idx;
            const PxgVec4 p = patch.KeepPoints[idx];
            const PxgVec3 pos = pxgTransformPoint(transform1.transform, pxgTtVec4XYZ(p));
            if (patchWriter.contacts != (float4*)0)
                patchWriter.contacts[writeIndex] = float4(pos.x, pos.y, pos.z, p.w);
        }
    }
}

// Must be called by full warps.
void pxgTtTryToAssignContactToExistingPatch(uint p, inout PxgTtContact contact, float clusterBias,
    inout int remainingContacts, uint groupThreadIndex)
{
    const uint threadIndexInWarp = groupThreadIndex & 31u;
    const uint warpIndex = groupThreadIndex / 32u;

    const PxgVec3 patchNormal = pxgTtPatchesS[p].Normal;

    const float proj = pxgDot(contact.normal, patchNormal);

    // Normals are very close, this point is now a candidate for an existing
    // patch...
    const bool accept2 = proj > PXG_TT_PATCH_ACCEPTANCE_EPS2;
    const bool accept = proj > PXG_TT_PATCH_ACCEPTANCE_EPS3;

    // Don't move the definition of keepAny below to work on accept2 since it
    // will cause artificial friction!
    uint reduceMask = pxgBallot(accept);

    if (threadIndexInWarp == 0u && reduceMask != 0u)
        pxgTtAnyKeepS = 1u;

    // syncthreads() but with an explicit barrier number to make sure we really
    // have the whole block waiting here.
    GroupMemoryBarrierWithGroupSync();

    // Attention - we branch on a shared memory variable. Proper synchronization
    // needs to be enforced, for all we know some warp could be waiting right
    // after that last barrier while another one is already around the loop!
    if (pxgWgUniformB(pxgTtAnyKeepS != 0u))
    {
#if PXG_WGSL
        reduceMask = uint(pxgTtContactReduce2BlockWgsl(contact.pos, contact.separation, patchNormal,
            int(reduceMask), clusterBias));
#else
        reduceMask = uint(pxgContactReduce2(true, true, PXG_TT_MESH_MESH_CONTACT_LIMIT, false,
            contact.pos, contact.separation, patchNormal, int(reduceMask), clusterBias));
#endif

        const uint nbUsed = pxgTtThreadBlockCountAndBroadcast(accept2, groupThreadIndex);
        GroupMemoryBarrierWithGroupSync(); // Sync for countersS reuse.

        remainingContacts -= int(nbUsed);
#if PXG_WGSL
        if (groupThreadIndex == 0u)
            pxgTtRemainSWgsl = remainingContacts;
#endif

        uint totalContacts;
        const bool threadEmitsElement = (reduceMask & (1u << threadIndexInWarp)) != 0u;
        uint offset = pxgPartThreadBlockScanExclusive(threadEmitsElement ? 1u : 0u, totalContacts,
            PXG_TT_NUM_WARPS, groupThreadIndex);
        // No sync for countersS reuse because we sync below after setting the
        // tempPoints.

        const uint prevPointCount = pxgTtPatchesS[p].PointCount;

        // We should always have contacts because if the reduceMask of all warps
        // is 0, we should never end up in here.
        if (groupThreadIndex < prevPointCount)
            pxgTtTempPointsS[groupThreadIndex] = pxgTtPatchesS[p].KeepPoints[groupThreadIndex];

        // Now append more stuff.
        offset += prevPointCount;

        if (threadEmitsElement)
            pxgTtTempPointsS[offset] = pxgVec4(contact.pos.x, contact.pos.y, contact.pos.z,
                contact.separation);

        // Don't access patch->PointCount after the barrier: reduceContactsSingleWarp
        // potentially changed it.
        totalContacts += prevPointCount;
        GroupMemoryBarrierWithGroupSync();

        // Now we have up to 198 contacts that we need to reduce. For now, let's
        // do this by reducing with a single warp, consuming all the contacts...
#if PXG_WGSL
        if (groupThreadIndex == 0u)
            pxgTtReduceContactsSingleThreadWgsl(false, p, totalContacts, patchNormal, clusterBias);
#else
        if (warpIndex == 0u)
            pxgTtReduceContactsSingleWarp(false, p, totalContacts, patchNormal, clusterBias);
#endif

        if (accept2)
            pxgTtMarkAsProcessed(contact);
    }

    // We need a barrier to make sure that all threads have executed the if
    // above. Otherwise we might change the flag and not all the threads will
    // do the same thing.
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadIndex == 0u)
        pxgTtAnyKeepS = 0u;

    // We need to make sure all the warps are in the same iteration because of
    // the scratchpads! We could also have runaway warps messing with the
    // shared memory anyKeepS.
    GroupMemoryBarrierWithGroupSync();
}

// Must be called by full warps.
void pxgTtCreateNewPatches(inout PxgTtContact contact, float clusterBias,
    inout int remainingContacts, inout uint numPatchesToKeep, uint groupThreadIndex)
{
    const uint threadIndexInWarp = groupThreadIndex & 31u;
    const uint warpIndex = groupThreadIndex / 32u;

    // When we get here, we have the remaining set of contacts that were not
    // consumed by existing patches, so try to make new patches...
#if PXG_WGSL
    if (groupThreadIndex == 0u)
    {
        pxgTtRemainSWgsl = remainingContacts;
        pxgTtNbPatchesSWgsl = numPatchesToKeep;
        pxgTtHasAnyContactsSWgsl = remainingContacts > 0 ? 1u : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    while (pxgWgUniformB(pxgTtHasAnyContactsSWgsl != 0u && (pxgTtNbPatchesSWgsl < PXG_TT_MAX_MESH_MESH_PATCHES2)))
    {
        if (groupThreadIndex == 0u)
            pxgTtHasAnyContactsSWgsl = 0u;
#else
    bool hasAnyContacts = remainingContacts > 0;

    while (hasAnyContacts && (numPatchesToKeep < PXG_TT_MAX_MESH_MESH_PATCHES2))
    {
        hasAnyContacts = false;
#endif

        // Adds/removes a tiny bias based on projection onto average normal.
        float minSep = contact.separation;

        const uint candidateMask = pxgBallot(contact.candidateContact != 0u);

        const uint nbWarpContacts = countbits(candidateMask);

        const uint minI = uint(pxgMinIndex(minSep, candidateMask, minSep));

        if (threadIndexInWarp == 0u)
        {
            pxgTtShMinSepS[warpIndex] = minSep;
            pxgTtCountersS[warpIndex] = nbWarpContacts;
        }

        // syncthreads() but with an explicit barrier number to make sure we
        // really have the whole block waiting here.
        GroupMemoryBarrierWithGroupSync();

        // Now, find the smallest separation across all threads...
        minSep = threadIndexInWarp < PXG_TT_NUM_WARPS ? pxgTtShMinSepS[threadIndexInWarp] : PXG_MAX_REAL;
        const uint warpMask = PXG_TT_NUM_WARPS >= 32u ? PXG_FULL_MASK : ((1u << PXG_TT_NUM_WARPS) - 1u);
        const uint minIBlock = uint(pxgMinIndex(minSep, warpMask, minSep));

        // Attention, if on shared memory again!
#if PXG_WGSL
        if (groupThreadIndex == 0u)
            pxgTtMinIBlockSWgsl = minIBlock;
        GroupMemoryBarrierWithGroupSync();
        if (pxgWgUniformB(pxgTtCountersS[pxgTtMinIBlockSWgsl] != 0u))
        {
            if (groupThreadIndex == 0u)
                pxgTtHasAnyContactsSWgsl = 1u;
#else
        if (pxgTtCountersS[minIBlock] != 0u)
        {
            hasAnyContacts = true;
#endif
            bool myNormal = false;
            if (warpIndex == minIBlock && threadIndexInWarp == minI)
            {
                myNormal = true;
                pxgTtPatchesS[numPatchesToKeep].Normal = contact.normal;
            }

            // __syncthreads() but with an explicit barrier number to make sure
            // we really have the whole block entering the if and waiting here.
            GroupMemoryBarrierWithGroupSync();

            const PxgVec3 patchNormal = pxgTtPatchesS[numPatchesToKeep].Normal;

            // Now place any candidate contacts into the reduction buffer...
            bool accept = false;
            bool accept2 = false;
            if (contact.candidateContact != 0u)
            {
                const float proj = pxgDot(contact.normal, patchNormal);
                accept2 = proj > PXG_TT_PATCH_ACCEPTANCE_EPS2;
                accept = proj > PXG_TT_PATCH_ACCEPTANCE_EPS3 || myNormal;
            }

            // Now let's output to the temp accum buffer, then run reduction on
            // it.
            uint reduceMask = pxgBallot(accept);
#if PXG_WGSL
            reduceMask = uint(pxgTtContactReduce2BlockWgsl(contact.pos, contact.separation,
                patchNormal, int(reduceMask), clusterBias));
#else
            reduceMask = uint(pxgContactReduce2(true, true, PXG_TT_MESH_MESH_CONTACT_LIMIT, false,
                contact.pos, contact.separation, patchNormal, int(reduceMask), clusterBias));
#endif

            // Now we have a mask of how many contacts match this patch...
            uint totalContacts;
            const bool threadEmitsElement = (reduceMask & (1u << threadIndexInWarp)) != 0u;
            const uint offset = pxgPartThreadBlockScanExclusive(threadEmitsElement ? 1u : 0u,
                totalContacts, PXG_TT_NUM_WARPS, groupThreadIndex);
            // Sync for countersS reuse is covered by the end-of-loop barrier.

#if PXG_WGSL
            if (groupThreadIndex == 0u)
                pxgTtTotalContactsSWgsl = totalContacts;
            GroupMemoryBarrierWithGroupSync();
            if (pxgWgUniformB(pxgTtTotalContactsSWgsl != 0u))
#else
            if (totalContacts != 0u)
#endif
            {
                if (threadEmitsElement)
                    pxgTtTempPointsS[offset] = pxgVec4(contact.pos.x, contact.pos.y, contact.pos.z,
                        contact.separation);

                GroupMemoryBarrierWithGroupSync();

                // Now we have up to 192 contacts that we need to reduce. For
                // now, let's do this by reducing with a single warp, consuming
                // all the contacts...
#if PXG_WGSL
                if (groupThreadIndex == 0u)
                    pxgTtReduceContactsSingleThreadWgsl(true, numPatchesToKeep, pxgTtTotalContactsSWgsl,
                        patchNormal, clusterBias);
#else
                if (warpIndex == 0u)
                    pxgTtReduceContactsSingleWarp(true, numPatchesToKeep, totalContacts,
                        patchNormal, clusterBias);
#endif

                GroupMemoryBarrierWithGroupSync();

                if (pxgTtPatchesS[numPatchesToKeep].PointCount != 0u)
                    numPatchesToKeep++;
#if PXG_WGSL
                if (groupThreadIndex == 0u)
                    pxgTtNbPatchesSWgsl = numPatchesToKeep;
#endif
            }

            if (accept2)
                pxgTtMarkAsProcessed(contact);
        }

        // We need to sync here as well because otherwise the if condition might
        // be overwritten by warps running ahead. Even though we already have a
        // blocking wait inside the if, remember that the if condition could be
        // false, and if we don't block here a warp could run ahead and make it
        // true before everyone is past the branch.
        GroupMemoryBarrierWithGroupSync();
    }
}

// ---------------------------------------------------------------------------
// PxTransform::transformInv(const PxTransform& src)

PxgTransform pxgTtTransformInvTransform(PxgTransform t, PxgTransform src)
{
    const PxgQuat qinv = pxgQuatConjugate(t.q);
    PxgTransform r;
    r.p = pxgQuatRotate(qinv, src.p - t.p);
    r.q = qinv * src.q;
    return r;
}

float pxgTtSign(float a)
{
    return (a > 0.0f ? 1.0f : 0.0f) - (a < 0.0f ? 1.0f : 0.0f);
}

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu: doTriangleTriangleCollision.

#if !PXG_WGSL
void pxgTtDoTriangleTriangleCollision(PxsCachedTransform transform0,
    PxsCachedTransform transform1, PxgTriangleMesh mesh0, PxgTriangleMesh mesh1, PxgShape shape0,
    PxgShape shape1, float contactDistance, bool isFlipped, uint pairIndex,
    PxsContactManagerOutput* cmOutputs, PxsMaterialData* materials, uint8_t* contactStream,
    uint8_t* patchStream, PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags, uint8_t* startContactPatches,
    uint8_t* startContactPoints, uint8_t* startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, float clusterBias, bool generateContacts,
    uint groupThreadIndex)
{
    PxgPartSparseSDFTexture sdfTexture = pxgPartSdfTextureInitialize(mesh1);

    if (groupThreadIndex == 0u)
        pxgTtNumTrianglesToSubdivideS = 0u;

    uint numPatchesToKeep = 0u;

    const PxgTransform aToB = pxgTtTransformInvTransform(transform1.transform, transform0.transform);

    if (groupThreadIndex == 0u)
        pxgTtAnyKeepS = 0u;

    GroupMemoryBarrierWithGroupSync();

    uint totalGenerated = 0u;

    // mesh0 is first the triangle mesh while mesh1 is first the SDF mesh. In
    // the second loop iteration it is the other way round.
    for (uint outer = 0u; outer < 2u && generateContacts; outer++)
    {
        float cullScale = contactDistance;
        uint nbTriangles = 0u;

        if (outer == 0u)
        {
            nbTriangles = mesh0.numTris;
            cullScale /= min(shape1.scale.scale.x,
                min(shape1.scale.scale.y, shape1.scale.scale.z));
            sdfTexture = pxgPartSdfTextureInitialize(mesh1);
        }
        else
        {
            if (mesh0.mTexObject != 0ull)
            {
                nbTriangles = mesh1.numTris;
                cullScale /= min(shape0.scale.scale.x,
                    min(shape0.scale.scale.y, shape0.scale.scale.z));
                sdfTexture = pxgPartSdfTextureInitialize(mesh0);
            }
            else
                break;
        }
        GroupMemoryBarrierWithGroupSync();

        const uint maxRefinementLevel = 8u;
        const float refinementRatioSquared = 16.f * 16.f;

        uint numTrianglesToSubdividePerThread = 0u;

        for (uint i = 0u; (i < nbTriangles || pxgTtNumTrianglesToSubdivideS > 0u);)
        {
            PxgTtContact contact;
            contact.pos = pxgVec3Zero();
            contact.separation = PXG_MAX_REAL;
            contact.normal = pxgVec3Zero();
            contact.candidateContact = 0u;

            uint nbFoundTriangles = 0u;

            if (outer == 0u)
            {
                nbFoundTriangles = pxgTtFindInterestingTrianglesA(mesh0.numTris, mesh0.indices,
                    mesh0.trimeshVerts, shape0.scale, shape1.scale, cullScale, sdfTexture, aToB,
                    i, numTrianglesToSubdividePerThread,
                    PXG_TT_NUM_WARPS,
                    uint3(groupThreadIndex, 0u, 0u), uint3(PXG_TT_BLOCK_SIZE, 1u, 1u));
            }
            else
            {
                nbFoundTriangles = pxgTtFindInterestingTrianglesA(mesh1.numTris, mesh1.indices,
                    mesh1.trimeshVerts, shape1.scale, shape0.scale, cullScale, sdfTexture,
                    pxgPartTransformInverse(aToB), i,
                    numTrianglesToSubdividePerThread,
                    PXG_TT_NUM_WARPS, uint3(groupThreadIndex, 0u, 0u),
                    uint3(PXG_TT_BLOCK_SIZE, 1u, 1u));
            }
            numTrianglesToSubdividePerThread = 0u;

            const uint ind = groupThreadIndex < nbFoundTriangles
                ? pxgTtTriangleIndicesS[groupThreadIndex].x : nbTriangles;
            const uint subInd = groupThreadIndex < nbFoundTriangles
                ? pxgTtTriangleIndicesS[groupThreadIndex].y : 0u;

            bool needsRefinement = false;
            if (ind < nbTriangles)
            {
                if (outer == 0u)
                {
                    PxgVec3 v0;
                    PxgVec3 v1;
                    PxgVec3 v2;
                    pxgTtGetTriangleVertices(mesh0.indices, mesh0.trimeshVerts, shape0.scale, aToB,
                        ind, subInd, v0, v1, v2);
                    v0 = pxgShape2Vertex(v0, shape1.scale.scale, shape1.scale.rotation);
                    v1 = pxgShape2Vertex(v1, shape1.scale.scale, shape1.scale.rotation);
                    v2 = pxgShape2Vertex(v2, shape1.scale.scale, shape1.scale.rotation);

                    PxgVec3 dir;
                    float sep = pxgPartDoTriangleSDFCollision(sdfTexture, v0, v1, v2,
                        contact.pos, dir, cullScale);

                    if (mesh0.mTexObject == 0ull)
                    {
                        // Check if the triangle needs subdivision.
                        const float triRadius2 = pxgTtTriangleRadiusSquared(v0, v1, v2);
                        const float sdfRadius2 = pxgTtSdfRadiusSquared(sdfTexture);
                        needsRefinement = triRadius2 * refinementRatioSquared > sdfRadius2;
                    }

                    contact.pos = pxgVertex2Shape(contact.pos, shape1.scale.scale,
                        shape1.scale.rotation);

                    if (sep < cullScale)
                    {
                        // dir.normalize(); // dir already normalized.

                        dir = pxgVertex2ShapeNormalVector(dir, shape1.scale.scale,
                            shape1.scale.rotation);

                        float m = pxgMagnitudeSquared(dir);

                        if (mesh0.mTexObject == 0ull)
                        {
                            // Only one of the objects has an SDF. This should
                            // only happen if we're colliding against a flat,
                            // floor-like static triangle mesh because in the
                            // following, the contact normal will be defined as
                            // the triangle normal.

                            // Use the triangle's normal as direction instead of
                            // the direction from the SDF collision. But still
                            // use the magnitude from the original dir to
                            // compute the separation.
                            const PxgVec3 n = pxgCross(v1 - v0, v2 - v0);
                            const PxgVec3 sdfBoxCenter = 0.5f * (sdfTexture.sdfBoxHigher +
                                sdfTexture.sdfBoxLower);
                            const float triangleNormalSign = -pxgTtSign(pxgDot(sdfBoxCenter - v0, n));
                            PxgVec3 dir2 = triangleNormalSign * pxgVertex2ShapeNormalVector(n,
                                shape1.scale.scale, shape1.scale.rotation);
                            if (pxgMagnitudeSquared(dir2) > 1e-8f)
                            {
                                pxgNormalizeDivide(dir2);
                                dir = dir2 * sqrt(m);
                            }
                        }

                        if (m > 0.0f)
                        {
                            m = 1.0f / sqrt(m);
                            sep = sep * m;
                            dir = dir * m;
                        }

                        contact.candidateContact = sep < contactDistance ? 1u : 0u;

                        if (contact.candidateContact != 0u)
                        {
                            contact.separation = sep;
                            contact.normal = -dir;
                        }
                    }
                }
                else
                {
                    const uint4 inds = mesh1.indices[ind];
                    const PxgVec3 v0 = pxgVertex2Shape(
                        pxgFloat4ToVec3(mesh1.trimeshVerts[inds.x]), shape1.scale.scale,
                        shape1.scale.rotation);
                    const PxgVec3 v1 = pxgVertex2Shape(
                        pxgFloat4ToVec3(mesh1.trimeshVerts[inds.y]), shape1.scale.scale,
                        shape1.scale.rotation);
                    const PxgVec3 v2 = pxgVertex2Shape(
                        pxgFloat4ToVec3(mesh1.trimeshVerts[inds.z]), shape1.scale.scale,
                        shape1.scale.rotation);

                    PxgVec3 dir;
                    float sep = pxgPartDoTriangleSDFCollision(sdfTexture,
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v0), shape0.scale.scale,
                            shape0.scale.rotation),
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v1), shape0.scale.scale,
                            shape0.scale.rotation),
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v2), shape0.scale.scale,
                            shape0.scale.rotation),
                        contact.pos, dir, cullScale);

                    contact.pos = pxgTransformPoint(aToB,
                        pxgVertex2Shape(contact.pos, shape0.scale.scale, shape0.scale.rotation));

                    if (sep < cullScale)
                    {
                        // dir.normalize();

                        dir = pxgVertex2ShapeNormalVector(dir, shape0.scale.scale,
                            shape0.scale.rotation);

                        float m = pxgMagnitudeSquared(dir);
                        if (m > 0.0f)
                        {
                            m = 1.0f / sqrt(m);
                            sep = sep * m;
                            dir = dir * m;
                        }

                        contact.candidateContact = sep < contactDistance ? 1u : 0u;

                        if (contact.candidateContact != 0u)
                        {
                            contact.separation = sep;
                            contact.normal = pxgQuatRotate(aToB.q, dir);
                        }
                    }
                }
            }

            const uint newBufferCount = pxgTtAddToRefinementBuffer(needsRefinement, ind, subInd, 0u,
                maxRefinementLevel, PXG_TT_NUM_WARPS, groupThreadIndex);
            if (groupThreadIndex == 0u)
                pxgTtNumTrianglesToSubdivideS = newBufferCount;

            const uint generatedThisIter = pxgTtThreadBlockCountAndBroadcast(
                contact.candidateContact != 0u, groupThreadIndex);
            // We need to sync because the function needs to complete for all
            // warps before any warp attempts to reuse the countersS memory.
            GroupMemoryBarrierWithGroupSync();

            totalGenerated += generatedThisIter;
            int remainingContacts = int(generatedThisIter);

            // Do this after threadBlockCountAndBroadcast because that method
            // synchronizes the threads.
            numTrianglesToSubdividePerThread = pxgTtNumTrianglesToSubdivideS;

            // First, iterate through existing patches to see if we have any
            // interesting contacts for those patches...
            for (uint p = 0u; (p < numPatchesToKeep) && (remainingContacts > 0); ++p)
            {
                pxgTtTryToAssignContactToExistingPatch(p, contact,
                    clusterBias, remainingContacts, groupThreadIndex);
            }

            pxgTtCreateNewPatches(contact, clusterBias,
                remainingContacts, numPatchesToKeep, groupThreadIndex);
        }
    }

    // Final step - output the contact patches and contact points...
    pxgTtWritePatchesAndContacts(transform0, transform1, shape0, shape1, isFlipped, pairIndex,
        cmOutputs, materials, contactStream, patchStream, patchAndContactCounters,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit, numPatchesToKeep,
        groupThreadIndex);
}

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu: triangleTriangleCollision.

[shader("compute")]
[numthreads(PXG_TT_BLOCK_SIZE, 1, 1)]
void triangleTriangleCollision(uint numWorkItems, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistances, PxgShape* gpuShapes,
    PxsContactManagerOutput* cmOutputs, uint8_t* overlaps, PxsMaterialData* materials,
    uint8_t* contactStream, uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters, uint* touchChangeFlags,
    uint* patchChangeFlags, uint8_t* startContactPatches, uint8_t* startContactPoints,
    uint8_t* startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    float clusterBias, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint pairIdx = groupId.x;

    if (pairIdx >= numWorkItems)
        return;

    // Now read in the shapes and transforms etc.
    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, pairIdx);

    const uint transformCacheRef0 = npWorkItem.transformCacheRef0;
    const uint transformCacheRef1 = npWorkItem.transformCacheRef1;
    const uint shapeRef0 = npWorkItem.shapeRef0;
    const uint shapeRef1 = npWorkItem.shapeRef1;

    if (groupThreadId.x < 32u)
    {
        pxgShapeReadWarp(pxgTtShape0S, gpuShapes + shapeRef0);
        pxgShapeReadWarp(pxgTtShape1S, gpuShapes + shapeRef1);
        pxgCachedTransformReadWarp(pxgTtTransform0S, transformCache + transformCacheRef0);
        pxgCachedTransformReadWarp(pxgTtTransform1S, transformCache + transformCacheRef1);
    }

    GroupMemoryBarrierWithGroupSync();

    const PxgShape shape0 = pxgTtShape0S;
    const PxgShape shape1 = pxgTtShape1S;
    const PxsCachedTransform transform0 = pxgTtTransform0S;
    const PxsCachedTransform transform1 = pxgTtTransform1S;
    PxgTriangleMesh mesh0;
    PxgTriangleMesh mesh1;
    pxgPartReadTriangleMesh(shape0, mesh0);
    pxgPartReadTriangleMesh(shape1, mesh1);

    const float contactDistance = contactDistances[transformCacheRef0] +
        contactDistances[transformCacheRef1];

    const bool doFirst = mesh0.mTexObject != 0ull && (mesh1.mTexObject == 0ull
        || ((mesh0.sdfDims.w == 0u) && (mesh1.sdfDims.w != 0u))
        || ((mesh1.sdfDims.w == mesh0.sdfDims.w) && mesh1.numVerts < mesh0.numVerts));

    if (doFirst)
    {
        pxgTtDoTriangleTriangleCollision(transform1, transform0, mesh1, mesh0, shape1,
            shape0, contactDistance, true, pairIdx, cmOutputs, materials, contactStream,
            patchStream, patchAndContactCounters, touchChangeFlags, patchChangeFlags,
            startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
            contactBytesLimit, forceBytesLimit, clusterBias, overlaps[pairIdx] != 0u,
            groupThreadId.x);
    }
    else
    {
        pxgTtDoTriangleTriangleCollision(transform0, transform1, mesh0, mesh1, shape0,
            shape1, contactDistance, false, pairIdx, cmOutputs, materials, contactStream,
            patchStream, patchAndContactCounters, touchChangeFlags, patchChangeFlags,
            startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
            contactBytesLimit, forceBytesLimit, clusterBias, overlaps[pairIdx] != 0u,
            groupThreadId.x);
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI variants of the triangle/triangle midphase.
//
// PxContactPatch, PxgPatchAndContactCounters and PxsContactManagerOutput carry
// device pointers; WGSL has none, so the WGSL path writes through 32-bit arena
// byte offsets.

// PxContactPatch (64 B on a 64-bit host).
struct PxContactPatchWgsl
{
    float4 mMassModification; // 0
    PxgVec3 normal; // 16
    float restitution; // 28
    float dynamicFriction; // 32
    float staticFriction; // 36
    float damping; // 40
    uint startContactIndex; // 44 (u16)
    uint nbContacts; // 46 (u8)
    uint materialFlags; // 47 (u8)
    uint internalFlags; // 48 (u16)
    uint materialIndex0; // 50 (u16)
    uint materialIndex1; // 52 (u16)
};

void pxgArenaStContactPatchWgsl(uint w, PxContactPatchWgsl p)
{
    pxgArenaStFloat4(w + 0u, p.mMassModification);
    pxgArenaSetF(w + 16u, p.normal.x);
    pxgArenaSetF(w + 20u, p.normal.y);
    pxgArenaSetF(w + 24u, p.normal.z);
    pxgArenaSetF(w + 28u, p.restitution);
    pxgArenaSetF(w + 32u, p.dynamicFriction);
    pxgArenaSetF(w + 36u, p.staticFriction);
    pxgArenaSetF(w + 40u, p.damping);
    pxgArenaSetU(w + 44u, (p.startContactIndex & 0xffffu) | ((p.nbContacts & 0xffu) << 16u) |
        ((p.materialFlags & 0xffu) << 24u));
    pxgArenaSetU(w + 48u, (p.internalFlags & 0xffffu) | ((p.materialIndex0 & 0xffffu) << 16u));
    pxgArenaSetU(w + 52u, p.materialIndex1 & 0xffffu);
}

// PxgPatchAndContactCounters (16 B).
struct PxgPatchAndContactCountersWgsl
{
    uint patchesBytes;
    uint contactsBytes;
    uint forceAndIndiceBytes;
    uint overflowError;
};

struct PxgTtPatchWriterWgsl
{
    uint patches; // arena offset, 0xFFFFFFFF = null
    uint contacts;
};

PxgTtPatchWriterWgsl pxgTtCreatePatchWriterFullThreadBlockWgsl(uint pairIndex, uint cmOutputs,
    uint contactStream, uint patchStream, uint patchAndContactCounters, uint touchChangeFlags,
    uint patchChangeFlags, uint startContactPatches, uint startContactPoints,
    uint startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    uint numPatchesToKeep, uint totalNumContacts, uint groupThreadIndex)
{
    if (groupThreadIndex == 0u)
    {
        pxgTtPatchByteOffsetS = 0xFFFFFFFFu;
        pxgTtContactByteOffsetS = 0xFFFFFFFFu;
        pxgTtForceAndIndiceByteOffsetS = 0xFFFFFFFFu;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint output = cmOutputs + pairIndex * 48u;

    const uint allflags = pxgArenaU(output + 32u);
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (numPatchesToKeep != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    bool overflow = false;

    if (groupThreadIndex == 0u)
    {
        if (totalNumContacts != 0u)
        {
            pxgTtPatchByteOffsetS =
                pxgArenaAtomicAddU(patchAndContactCounters + 0u, 64u * numPatchesToKeep);
            pxgTtContactByteOffsetS =
                pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * totalNumContacts);
            pxgTtForceAndIndiceByteOffsetS =
                pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * totalNumContacts);

            if (pxgTtPatchByteOffsetS + 64u * numPatchesToKeep > patchBytesLimit)
            {
                pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_PATCH_BUFFER);
                pxgTtPatchByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if (pxgTtContactByteOffsetS + 16u * totalNumContacts > contactBytesLimit)
            {
                pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
                pxgTtContactByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if ((pxgTtForceAndIndiceByteOffsetS + 4u * totalNumContacts * 2u) > forceBytesLimit)
            {
                pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
                pxgTtForceAndIndiceByteOffsetS = 0xFFFFFFFFu;
                overflow = true;
            }

            if (overflow)
            {
                numPatchesToKeep = 0u;
                totalNumContacts = 0u;

                statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                statusFlags |= PXG_CM_eHAS_NO_TOUCH;
            }
        }

        {
            const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
            const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
            const bool currentlyHasTouch = numPatchesToKeep != 0u;

            const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
            pxgArenaSetU(touchChangeFlags + pairIndex * 4u, change ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + pairIndex * 4u,
                (prevPatches != numPatchesToKeep) ? 1u : 0u);
        }

        {
            pxgArenaSetU(output + 32u, pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags),
                pxgMergeU8U8(numPatchesToKeep, 0u)));
            pxgArenaSetU(output + 36u, (totalNumContacts & 0xffffu) |
                (pxgArenaU(output + 36u) & 0xffff0000u));

            if (!overflow && totalNumContacts != 0u)
            {
                pxgArenaSetU(output + 16u, startContactForces + pxgTtForceAndIndiceByteOffsetS);
                pxgArenaSetU(output + 20u, 0u);
                pxgArenaSetU(output + 0u, startContactPatches + pxgTtPatchByteOffsetS);
                pxgArenaSetU(output + 4u, 0u);
                pxgArenaSetU(output + 8u, startContactPoints + pxgTtContactByteOffsetS);
                pxgArenaSetU(output + 12u, 0u);
            }
            else
            {
                pxgArenaSetU(output + 16u, 0u);
                pxgArenaSetU(output + 20u, 0u);
                pxgArenaSetU(output + 0u, 0u);
                pxgArenaSetU(output + 4u, 0u);
                pxgArenaSetU(output + 8u, 0u);
                pxgArenaSetU(output + 12u, 0u);
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    PxgTtPatchWriterWgsl result;
    result.patches = pxgTtPatchByteOffsetS != 0xFFFFFFFFu
        ? patchStream + pxgTtPatchByteOffsetS : 0xFFFFFFFFu;
    result.contacts = pxgTtContactByteOffsetS != 0xFFFFFFFFu
        ? contactStream + pxgTtContactByteOffsetS : 0xFFFFFFFFu;

    return result;
}

struct PxgTtContactMaterialPropertiesWgsl
{
    float staticFriction;
    float dynamicFriction;
    float combinedRestitution;
    float damping;
    uint materialFlags;
    uint materialIndex0;
    uint materialIndex1;
};

void pxgTtGetContactMaterialPropertiesWgsl(PxgShapeWgsl shape0, PxgShapeWgsl shape1,
    uint materials, out PxgTtContactMaterialPropertiesWgsl result)
{
    pxgCombineMaterialsIndexedWgsl(materials, shape0.materialIndex, shape1.materialIndex,
        result.staticFriction, result.dynamicFriction, result.combinedRestitution,
        result.materialFlags, result.damping);
    result.materialIndex0 = shape0.materialIndex;
    result.materialIndex1 = shape1.materialIndex;
}

void pxgTtWriteContactPatchWgsl(PxgTtPatchWriterWgsl writer, uint patchIndex,
    uint startContactIndex, PxgVec3 patchNormal, uint nbContactPoints,
    PxgTtContactMaterialPropertiesWgsl cmp)
{
    if (writer.patches != 0xFFFFFFFFu)
    {
        PxContactPatchWgsl patch;
        patch.normal = patchNormal;
        patch.nbContacts = nbContactPoints;
        patch.startContactIndex = startContactIndex;
        patch.staticFriction = cmp.staticFriction;
        patch.dynamicFriction = cmp.dynamicFriction;
        patch.damping = cmp.damping;
        patch.restitution = cmp.combinedRestitution;
        patch.materialIndex0 = cmp.materialIndex0;
        patch.materialIndex1 = cmp.materialIndex1;
        patch.materialFlags = cmp.materialFlags;
        patch.mMassModification = float4(1.f, 1.f, 1.f, 1.f);
        patch.internalFlags = 0u;

        pxgArenaStContactPatchWgsl(writer.patches + patchIndex * 64u, patch);
    }
}

void pxgTtWritePatchesAndContactsWgsl(PxsCachedTransformWgsl transform0,
    PxsCachedTransformWgsl transform1, PxgShapeWgsl shape0, PxgShapeWgsl shape1, bool isFlipped,
    uint pairIndex, uint cmOutputs, uint materials, uint contactStream, uint patchStream,
    uint patchAndContactCounters, uint touchChangeFlags, uint patchChangeFlags,
    uint startContactPatches, uint startContactPoints, uint startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit, uint numPatchesToKeep,
    uint groupThreadIndex)
{
    uint count = 0u;
    if (groupThreadIndex < numPatchesToKeep)
        count = pxgTtPatchesS[groupThreadIndex].PointCount;

    uint totalSum;
    const uint id = pxgPartThreadBlockScanExclusive(count, totalSum,
        PXG_TT_NUM_WARPS, groupThreadIndex);
    if (groupThreadIndex < PXG_TT_MAX_MESH_MESH_PATCHES2)
        pxgTtPatchStartIndexS[groupThreadIndex] = id;

    const PxgTtPatchWriterWgsl patchWriter = pxgTtCreatePatchWriterFullThreadBlockWgsl(pairIndex,
        cmOutputs, contactStream, patchStream, patchAndContactCounters, touchChangeFlags,
        patchChangeFlags, startContactPatches, startContactPoints, startContactForces,
        patchBytesLimit, contactBytesLimit, forceBytesLimit, numPatchesToKeep, totalSum,
        groupThreadIndex);

    if (groupThreadIndex < numPatchesToKeep)
    {
        PxgTtContactMaterialPropertiesWgsl contactMaterialProperties;
        pxgTtGetContactMaterialPropertiesWgsl(isFlipped ? shape1 : shape0,
            isFlipped ? shape0 : shape1, materials, contactMaterialProperties);

        const PxgTtPatch p = pxgTtPatchesS[groupThreadIndex];
        const PxgVec3 normal = pxgQuatRotate(transform1.transform.q, p.Normal);
        pxgTtWriteContactPatchWgsl(patchWriter, groupThreadIndex,
            pxgTtPatchStartIndexS[groupThreadIndex], isFlipped ? normal : -normal, p.PointCount,
            contactMaterialProperties);
    }

    const uint patchIndex = (groupThreadIndex / PXG_TT_MESH_MESH_CONTACT_LIMIT);
    if (patchIndex < numPatchesToKeep)
    {
        const PxgTtPatch patch = pxgTtPatchesS[patchIndex];
        const uint idx = groupThreadIndex % PXG_TT_MESH_MESH_CONTACT_LIMIT;
        if (idx < patch.PointCount)
        {
            const uint writeIndex = pxgTtPatchStartIndexS[patchIndex] + idx;
            const PxgVec4 p = patch.KeepPoints[idx];
            const PxgVec3 pos = pxgTransformPoint(transform1.transform, pxgTtVec4XYZ(p));
            if (patchWriter.contacts != 0xFFFFFFFFu)
                pxgArenaStFloat4(patchWriter.contacts + writeIndex * 16u,
                    float4(pos.x, pos.y, pos.z, p.w));
        }
    }
}

float pxgTtSdfRadiusSquaredWgsl(PxgPartSparseSDFTextureWgsl sdfTexture)
{
    return pxgMagnitudeSquared(sdfTexture.sdfBoxHigher - sdfTexture.sdfBoxLower);
}

// convexMeshMidphase.cu: doTriangleTriangleCollision, arena form.
void pxgTtDoTriangleTriangleCollisionWgsl(PxsCachedTransformWgsl transform0,
    PxsCachedTransformWgsl transform1, PxgTriangleMeshWgsl mesh0, PxgTriangleMeshWgsl mesh1,
    PxgShapeWgsl shape0, PxgShapeWgsl shape1, float contactDistance, bool isFlipped,
    uint pairIndex, uint cmOutputs, uint materials, uint contactStream, uint patchStream,
    uint patchAndContactCounters, uint touchChangeFlags, uint patchChangeFlags,
    uint startContactPatches, uint startContactPoints, uint startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit, float clusterBias,
    bool generateContacts, uint groupThreadIndex)
{
    PxgPartSparseSDFTextureWgsl sdfTexture = pxgPartSdfTextureInitializeWgsl(mesh1);

    if (groupThreadIndex == 0u)
        pxgTtNumTrianglesToSubdivideS = 0u;

    uint numPatchesToKeep = 0u;

    const PxgTransform aToB = pxgTtTransformInvTransform(transform1.transform, transform0.transform);

    if (groupThreadIndex == 0u)
    {
        pxgTtAnyKeepS = 0u;
        pxgTtRunOuterSWgsl = generateContacts ? 1u : 0u;
        pxgTtNbPatchesSWgsl = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    uint totalGenerated = 0u;

    for (uint outer = 0u; outer < 2u; outer++)
    {
        if (pxgWgUniformB(pxgTtRunOuterSWgsl == 0u))
            break;
        float cullScale = contactDistance;
        uint nbTriangles = 0u;

        if (outer == 0u)
        {
            nbTriangles = mesh0.numTris;
            cullScale /= min(shape1.scale.scale.x,
                min(shape1.scale.scale.y, shape1.scale.scale.z));
            sdfTexture = pxgPartSdfTextureInitializeWgsl(mesh1);
            if (groupThreadIndex == 0u)
            {
                pxgTtCurTriSWgsl = 0u;
                pxgTtNbTrisSWgsl = nbTriangles;
            }
        }
        else
        {
            if (mesh0.mTexObject != 0u)
            {
                nbTriangles = mesh1.numTris;
                cullScale /= min(shape0.scale.scale.x,
                    min(shape0.scale.scale.y, shape0.scale.scale.z));
                sdfTexture = pxgPartSdfTextureInitializeWgsl(mesh0);
                if (groupThreadIndex == 0u)
                {
                    pxgTtCurTriSWgsl = 0u;
                    pxgTtNbTrisSWgsl = nbTriangles;
                }
            }
            else
            {
                if (groupThreadIndex == 0u)
                {
                    pxgTtCurTriSWgsl = 0u;
                    pxgTtNbTrisSWgsl = 0u;
                    pxgTtRunOuterSWgsl = 0u;
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        const uint maxRefinementLevel = 8u;
        const float refinementRatioSquared = 16.f * 16.f;

        uint numTrianglesToSubdividePerThread = 0u;

        for (uint i = 0u; pxgWgUniformB(pxgTtRunOuterSWgsl != 0u && (pxgTtCurTriSWgsl < pxgTtNbTrisSWgsl || pxgTtNumTrianglesToSubdivideS > 0u));)
        {
            PxgTtContact contact;
            contact.pos = pxgVec3Zero();
            contact.separation = PXG_MAX_REAL;
            contact.normal = pxgVec3Zero();
            contact.candidateContact = 0u;

            uint nbFoundTriangles = 0u;

            if (outer == 0u)
            {
                nbFoundTriangles = pxgTtFindInterestingTrianglesAWgsl(mesh0.numTris, mesh0.indices,
                    mesh0.trimeshVerts, shape0.scale, shape1.scale, cullScale, sdfTexture, aToB,
                    i, numTrianglesToSubdividePerThread, PXG_TT_NUM_WARPS,
                    uint3(groupThreadIndex, 0u, 0u), uint3(PXG_TT_BLOCK_SIZE, 1u, 1u));
            }
            else
            {
                nbFoundTriangles = pxgTtFindInterestingTrianglesAWgsl(mesh1.numTris, mesh1.indices,
                    mesh1.trimeshVerts, shape1.scale, shape0.scale, cullScale, sdfTexture,
                    pxgPartTransformInverse(aToB), i, numTrianglesToSubdividePerThread,
                    PXG_TT_NUM_WARPS, uint3(groupThreadIndex, 0u, 0u),
                    uint3(PXG_TT_BLOCK_SIZE, 1u, 1u));
            }
            numTrianglesToSubdividePerThread = 0u;

            const uint ind = groupThreadIndex < nbFoundTriangles
                ? pxgTtTriangleIndicesSWgsl[groupThreadIndex][0] : nbTriangles;
            const uint subInd = groupThreadIndex < nbFoundTriangles
                ? pxgTtTriangleIndicesSWgsl[groupThreadIndex][1] : 0u;

            bool needsRefinement = false;
            if (ind < nbTriangles)
            {
                if (outer == 0u)
                {
                    PxgVec3 v0;
                    PxgVec3 v1;
                    PxgVec3 v2;
                    pxgTtGetTriangleVerticesWgsl(mesh0.indices, mesh0.trimeshVerts, shape0.scale,
                        aToB, ind, subInd, v0, v1, v2);
                    v0 = pxgShape2Vertex(v0, shape1.scale.scale, shape1.scale.rotation);
                    v1 = pxgShape2Vertex(v1, shape1.scale.scale, shape1.scale.rotation);
                    v2 = pxgShape2Vertex(v2, shape1.scale.scale, shape1.scale.rotation);

                    PxgVec3 dir;
                    float sep = pxgPartDoTriangleSDFCollisionWgsl(sdfTexture, v0, v1, v2,
                        contact.pos, dir, cullScale);

                    if (mesh0.mTexObject == 0u)
                    {
                        const float triRadius2 = pxgTtTriangleRadiusSquared(v0, v1, v2);
                        const float sdfRadius2 = pxgTtSdfRadiusSquaredWgsl(sdfTexture);
                        needsRefinement = triRadius2 * refinementRatioSquared > sdfRadius2;
                    }

                    contact.pos = pxgVertex2Shape(contact.pos, shape1.scale.scale,
                        shape1.scale.rotation);

                    if (sep < cullScale)
                    {
                        dir = pxgVertex2ShapeNormalVector(dir, shape1.scale.scale,
                            shape1.scale.rotation);

                        float m = pxgMagnitudeSquared(dir);

                        if (mesh0.mTexObject == 0u)
                        {
                            const PxgVec3 n = pxgCross(v1 - v0, v2 - v0);
                            const PxgVec3 sdfBoxCenter = 0.5f * (sdfTexture.sdfBoxHigher +
                                sdfTexture.sdfBoxLower);
                            const float triangleNormalSign = -pxgTtSign(pxgDot(sdfBoxCenter - v0, n));
                            PxgVec3 dir2 = triangleNormalSign * pxgVertex2ShapeNormalVector(n,
                                shape1.scale.scale, shape1.scale.rotation);
                            if (pxgMagnitudeSquared(dir2) > 1e-8f)
                            {
                                pxgNormalizeDivide(dir2);
                                dir = dir2 * sqrt(m);
                            }
                        }

                        if (m > 0.0f)
                        {
                            m = 1.0f / sqrt(m);
                            sep = sep * m;
                            dir = dir * m;
                        }

                        contact.candidateContact = sep < contactDistance ? 1u : 0u;

                        if (contact.candidateContact != 0u)
                        {
                            contact.separation = sep;
                            contact.normal = -dir;
                        }
                    }
                }
                else
                {
                    const uint4 inds = pxgArenaLdUint4(mesh1.indices + ind * 16u);
                    const PxgVec3 v0 = pxgVertex2Shape(
                        pxgFloat4ToVec3(pxgArenaLdFloat4(mesh1.trimeshVerts + inds.x * 16u)),
                        shape1.scale.scale, shape1.scale.rotation);
                    const PxgVec3 v1 = pxgVertex2Shape(
                        pxgFloat4ToVec3(pxgArenaLdFloat4(mesh1.trimeshVerts + inds.y * 16u)),
                        shape1.scale.scale, shape1.scale.rotation);
                    const PxgVec3 v2 = pxgVertex2Shape(
                        pxgFloat4ToVec3(pxgArenaLdFloat4(mesh1.trimeshVerts + inds.z * 16u)),
                        shape1.scale.scale, shape1.scale.rotation);

                    PxgVec3 dir;
                    float sep = pxgPartDoTriangleSDFCollisionWgsl(sdfTexture,
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v0), shape0.scale.scale,
                            shape0.scale.rotation),
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v1), shape0.scale.scale,
                            shape0.scale.rotation),
                        pxgShape2Vertex(pxgTransformInvPoint(aToB, v2), shape0.scale.scale,
                            shape0.scale.rotation),
                        contact.pos, dir, cullScale);

                    contact.pos = pxgTransformPoint(aToB,
                        pxgVertex2Shape(contact.pos, shape0.scale.scale, shape0.scale.rotation));

                    if (sep < cullScale)
                    {
                        dir = pxgVertex2ShapeNormalVector(dir, shape0.scale.scale,
                            shape0.scale.rotation);

                        float m = pxgMagnitudeSquared(dir);
                        if (m > 0.0f)
                        {
                            m = 1.0f / sqrt(m);
                            sep = sep * m;
                            dir = dir * m;
                        }

                        contact.candidateContact = sep < contactDistance ? 1u : 0u;

                        if (contact.candidateContact != 0u)
                        {
                            contact.separation = sep;
                            contact.normal = pxgQuatRotate(aToB.q, dir);
                        }
                    }
                }
            }

            const uint newBufferCount = pxgTtAddToRefinementBuffer(needsRefinement, ind, subInd, 0u,
                maxRefinementLevel, PXG_TT_NUM_WARPS, groupThreadIndex);
            if (groupThreadIndex == 0u)
                pxgTtNumTrianglesToSubdivideS = newBufferCount;

            const uint generatedThisIter = pxgTtThreadBlockCountAndBroadcast(
                contact.candidateContact != 0u, groupThreadIndex);
            if (groupThreadIndex == 0u)
            {
                pxgTtCurTriSWgsl = i;
                pxgTtRemainSWgsl = int(generatedThisIter);
            }
            GroupMemoryBarrierWithGroupSync();

            totalGenerated += generatedThisIter;
            int remainingContacts = int(generatedThisIter);

            numTrianglesToSubdividePerThread = pxgTtNumTrianglesToSubdivideS;

            for (uint p = 0u; pxgWgUniformB((p < pxgTtNbPatchesSWgsl) && (pxgTtRemainSWgsl > 0)); ++p)
            {
                pxgTtTryToAssignContactToExistingPatch(p, contact,
                    clusterBias, remainingContacts, groupThreadIndex);
            }

            pxgTtCreateNewPatches(contact, clusterBias,
                remainingContacts, numPatchesToKeep, groupThreadIndex);
        }
    }

    pxgTtWritePatchesAndContactsWgsl(transform0, transform1, shape0, shape1, isFlipped, pairIndex,
        cmOutputs, materials, contactStream, patchStream, patchAndContactCounters,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit, numPatchesToKeep,
        groupThreadIndex);
}

groupshared PxgShapeWgsl pxgTtShape0SWgsl;
groupshared PxgShapeWgsl pxgTtShape1SWgsl;
groupshared PxsCachedTransformWgsl pxgTtTransform0SWgsl;
groupshared PxsCachedTransformWgsl pxgTtTransform1SWgsl;

[shader("compute")]
[numthreads(PXG_TT_BLOCK_SIZE, 1, 1)]
void triangleTriangleCollision(
    uint numWorkItems,
    uint cmInputs,
    uint transformCache,
    uint contactDistances,
    uint gpuShapes,
    uint cmOutputs,
    uint overlaps,
    uint materials,
    uint contactStream,
    uint patchStream,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint startContactPatches,
    uint startContactPoints,
    uint startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float clusterBias,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint pairIdx = groupId.x;

    if (pairIdx >= numWorkItems)
        return;

    const PxgContactManagerInputWgsl npWorkItem =
        pxgArenaLdContactManagerInputWgsl(cmInputs + pairIdx * 16u);

    const uint transformCacheRef0 = npWorkItem.transformCacheRef0;
    const uint transformCacheRef1 = npWorkItem.transformCacheRef1;
    const uint shapeRef0 = npWorkItem.shapeRef0;
    const uint shapeRef1 = npWorkItem.shapeRef1;

    if (groupThreadId.x < 32u)
    {
        pxgShapeReadWarpWgsl(pxgTtShape0SWgsl, gpuShapes + shapeRef0 * 48u);
        pxgShapeReadWarpWgsl(pxgTtShape1SWgsl, gpuShapes + shapeRef1 * 48u);
        pxgCachedTransformReadWarpWgsl(pxgTtTransform0SWgsl, transformCache + transformCacheRef0 * 32u);
        pxgCachedTransformReadWarpWgsl(pxgTtTransform1SWgsl, transformCache + transformCacheRef1 * 32u);
    }

    GroupMemoryBarrierWithGroupSync();

    const PxgShapeWgsl shape0 = pxgTtShape0SWgsl;
    const PxgShapeWgsl shape1 = pxgTtShape1SWgsl;
    const PxsCachedTransformWgsl transform0 = pxgTtTransform0SWgsl;
    const PxsCachedTransformWgsl transform1 = pxgTtTransform1SWgsl;
    PxgTriangleMeshWgsl mesh0;
    PxgTriangleMeshWgsl mesh1;
    pxgPartReadTriangleMeshWgsl(shape0, mesh0);
    pxgPartReadTriangleMeshWgsl(shape1, mesh1);

    const float contactDistance = pxgArenaF(contactDistances + transformCacheRef0 * 4u) +
        pxgArenaF(contactDistances + transformCacheRef1 * 4u);

    const bool doFirst = mesh0.mTexObject != 0u && (mesh1.mTexObject == 0u
        || ((mesh0.sdfDims.w == 0u) && (mesh1.sdfDims.w != 0u))
        || ((mesh1.sdfDims.w == mesh0.sdfDims.w) && mesh1.numVerts < mesh0.numVerts));

    const PxsCachedTransformWgsl triTransform0 = doFirst ? transform1 : transform0;
    const PxsCachedTransformWgsl triTransform1 = doFirst ? transform0 : transform1;
    const PxgTriangleMeshWgsl triMesh0 = doFirst ? mesh1 : mesh0;
    const PxgTriangleMeshWgsl triMesh1 = doFirst ? mesh0 : mesh1;
    const PxgShapeWgsl triShape0 = doFirst ? shape1 : shape0;
    const PxgShapeWgsl triShape1 = doFirst ? shape0 : shape1;

    pxgTtDoTriangleTriangleCollisionWgsl(triTransform0, triTransform1, triMesh0, triMesh1,
        triShape0, triShape1, contactDistance, doFirst, pairIdx, cmOutputs, materials,
        contactStream, patchStream, patchAndContactCounters, touchChangeFlags, patchChangeFlags,
        startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
        contactBytesLimit, forceBytesLimit, clusterBias, pxgArenaLdU8(overlaps + pairIdx) != 0u,
        groupThreadId.x);
}
#endif


#endif
