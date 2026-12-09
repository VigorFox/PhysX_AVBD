// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device helpers shared by the narrowphase mesh kernels:
//   gpucommon/src/CUDA/contactReduction.cuh
//   gpunarrowphase/src/CUDA/manifold.cuh
//   gpunarrowphase/src/CUDA/triangleMesh.cuh
//   gpunarrowphase/src/CUDA/heightfieldUtil.cuh
//   geomutils/src/mesh/GuBV32.h (BV32DataPacked)

#ifndef PXG_NP_DEVICE_SLANG_H
#define PXG_NP_DEVICE_SLANG_H

#include "pxg_np_types.slang"

// ---------------------------------------------------------------------------
// Gu::BV32DataPacked -- 1168 bytes, 16-byte aligned.

static const uint PXG_GU_BV4_CHILD_OFFSET_SHIFT_COUNT = 11u;

struct PxgBV32DataPacked
{
    PxgVec4 mMin[32];
    PxgVec4 mMax[32];
    uint mData[32];
    uint mNbNodes;
    uint mDepth;
    uint padding[2];
};

#if PXG_WGSL
// PxgBV32DataPacked is all 32-bit (1168 bytes), so the packed struct is reused.
PxgBV32DataPacked pxgArenaLdBV32DataPacked(uint w)
{
    PxgBV32DataPacked d;
    for (uint i = 0u; i < 32u; ++i)
    {
        d.mMin[i].x = asfloat(pxgArenaU(w + i * 16u + 0u));
        d.mMin[i].y = asfloat(pxgArenaU(w + i * 16u + 4u));
        d.mMin[i].z = asfloat(pxgArenaU(w + i * 16u + 8u));
        d.mMin[i].w = asfloat(pxgArenaU(w + i * 16u + 12u));
        d.mMax[i].x = asfloat(pxgArenaU(w + 512u + i * 16u + 0u));
        d.mMax[i].y = asfloat(pxgArenaU(w + 512u + i * 16u + 4u));
        d.mMax[i].z = asfloat(pxgArenaU(w + 512u + i * 16u + 8u));
        d.mMax[i].w = asfloat(pxgArenaU(w + 512u + i * 16u + 12u));
        d.mData[i] = pxgArenaU(w + 1024u + i * 4u);
    }
    d.mNbNodes = pxgArenaU(w + 1152u);
    d.mDepth = pxgArenaU(w + 1156u);
    d.padding[0] = pxgArenaU(w + 1160u);
    d.padding[1] = pxgArenaU(w + 1164u);
    return d;
}

PxgVec3 pxgBv32LdMinWgsl(uint nodeOff, uint index) { return pxgArenaLdVec3(nodeOff + index * 16u); }
PxgVec3 pxgBv32LdMaxWgsl(uint nodeOff, uint index) { return pxgArenaLdVec3(nodeOff + 512u + index * 16u); }
uint pxgBv32LdDataWgsl(uint nodeOff, uint index) { return pxgArenaU(nodeOff + 1024u + index * 4u); }
uint pxgBv32LdNbNodesWgsl(uint nodeOff) { return pxgArenaU(nodeOff + 1152u); }
uint pxgBv32DataIsLeaf(uint dataWord) { return dataWord & 1u; }
uint pxgBv32DataGetNbReferencedPrimitives(uint dataWord) { return (dataWord >> 1) & 63u; }
uint pxgBv32DataGetPrimitiveStartIndex(uint dataWord) { return dataWord >> 7; }
uint pxgBv32DataGetChildOffset(uint dataWord) { return dataWord >> PXG_GU_BV4_CHILD_OFFSET_SHIFT_COUNT; }
#endif

uint pxgBv32IsLeaf(PxgBV32DataPacked n, uint index) { return n.mData[index] & 1u; }
uint pxgBv32GetNbReferencedPrimitives(PxgBV32DataPacked n, uint index) { return (n.mData[index] >> 1) & 63u; }
uint pxgBv32GetPrimitiveStartIndex(PxgBV32DataPacked n, uint index) { return n.mData[index] >> 7; }
uint pxgBv32GetChildOffset(PxgBV32DataPacked n, uint index) { return n.mData[index] >> PXG_GU_BV4_CHILD_OFFSET_SHIFT_COUNT; }
uint pxgBv32GetNbChildren(PxgBV32DataPacked n, uint index)
{
    return (n.mData[index] & ((1u << PXG_GU_BV4_CHILD_OFFSET_SHIFT_COUNT) - 1u)) >> 1;
}

struct PxgBV32DataDepthInfo
{
    uint offset;
    uint count;
};

// ---------------------------------------------------------------------------
// triangleMesh.cuh: readTriangleMesh

uint4 pxgReadTriangleMesh1(inout uint8_t* trimeshGeomPtr, out PxgBV32DataPacked* bv32PackedNodes,
    out float4* trimeshVerts)
{
    const uint4 trimesh_nbVerts_nbTris_nbAdjVertsTotal = *(uint4*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 16;

    bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);
    trimeshGeomPtr = trimeshGeomPtr + 1168 * trimesh_nbVerts_nbTris_nbAdjVertsTotal.w;

    trimeshVerts = (float4*)(trimeshGeomPtr);

    return trimesh_nbVerts_nbTris_nbAdjVertsTotal;
}

uint4 pxgReadTriangleMesh2(inout uint8_t* trimeshGeomPtr, out PxgBV32DataPacked* bv32PackedNodes,
    out float4* trimeshVerts, out uint4* trimeshTriIndices)
{
    const uint4 result = pxgReadTriangleMesh1(trimeshGeomPtr, bv32PackedNodes, trimeshVerts);

    trimeshGeomPtr = trimeshGeomPtr + 16 * result.x;
    trimeshTriIndices = (uint4*)(trimeshGeomPtr);

    return result;
}

uint4 pxgReadTriangleMesh3(inout uint8_t* trimeshGeomPtr, out float4* trimeshVerts, out uint4* trimeshTriIndices,
    out uint4* trimeshTriAdjacencies)
{
    PxgBV32DataPacked* bv32PackedNodes;
    const uint4 result = pxgReadTriangleMesh2(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);

    trimeshGeomPtr = trimeshGeomPtr + 16 * result.y;
    trimeshTriAdjacencies = (uint4*)(trimeshGeomPtr);

    return result;
}

uint4 pxgReadTriangleMesh4(inout uint8_t* trimeshGeomPtr, out float4* trimeshVerts, out uint4* trimeshTriIndices,
    out uint4* trimeshTriAdjacencies, out uint* trimeshFaceRemap)
{
    const uint4 result = pxgReadTriangleMesh3(trimeshGeomPtr, trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies);

    trimeshGeomPtr = trimeshGeomPtr + 16 * result.y;
    trimeshFaceRemap = (uint*)(trimeshGeomPtr);

    return result;
}

// ---------------------------------------------------------------------------
// heightfieldUtil.cuh

uint pxgHfGetMinRow(float x, uint rows) { return uint(clamp(int(floor(x)), 0, int(rows) - 2)); }
uint pxgHfGetMaxRow(float x, uint rows) { return uint(clamp(int(ceil(x)), 0, int(rows) - 1)); }
uint pxgHfGetMinColumn(float z, uint columns) { return uint(clamp(int(floor(z)), 0, int(columns) - 2)); }
uint pxgHfGetMaxColumn(float z, uint columns) { return uint(clamp(int(ceil(z)), 0, int(columns) - 1)); }
bool pxgHfIsValidVertex(uint vertexIndex, uint rows, uint columns) { return vertexIndex < rows * columns; }
bool pxgHfIsFirstTriangle(uint triangleIndex) { return (triangleIndex & 0x1u) == 0u; }

PxHeightFieldSample pxgHfGetSample(uint vertexIndex, PxHeightFieldSample* samples) { return samples[vertexIndex]; }
float pxgHfGetHeight(uint vertexIndex, PxHeightFieldSample* samples) { return float(samples[vertexIndex].height); }
uint16_t pxgHfGetMaterialIndex0(uint vertexIndex, PxHeightFieldSample* samples) { return uint16_t(samples[vertexIndex].materialIndex0); }
uint16_t pxgHfGetMaterialIndex1(uint vertexIndex, PxHeightFieldSample* samples) { return uint16_t(samples[vertexIndex].materialIndex1); }
bool pxgHfIsZerothVertexShared(uint vertexIndex, PxHeightFieldSample* samples)
{
    return (samples[vertexIndex].materialIndex1 & 0x80u) != 0u;
}

PxgVec3 pxgHfGetVertex(uint vertexIndex, uint columns, PxHeightFieldSample* samples)
{
    const uint row = vertexIndex / columns;
    const uint column = vertexIndex % columns;
    return pxgVec3(float(row), pxgHfGetHeight(vertexIndex, samples), float(column));
}

PxgVec3 pxgHf2ShapeP(PxgVec3 v, float rowScale, float heightScale, float columnScale)
{
    return pxgVec3(v.x * rowScale, v.y * heightScale, v.z * columnScale);
}

void pxgHfGetTriangleVertexIndices(uint triangleIndex, out uint vertexIndex0, out uint vertexIndex1,
    out uint vertexIndex2, uint columns, PxHeightFieldSample* samples)
{
    const uint cell = triangleIndex >> 1;
    if (pxgHfIsZerothVertexShared(cell, samples))
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            vertexIndex0 = cell + columns;
            vertexIndex1 = cell;
            vertexIndex2 = cell + columns + 1u;
        }
        else
        {
            vertexIndex0 = cell + 1u;
            vertexIndex1 = cell + columns + 1u;
            vertexIndex2 = cell;
        }
    }
    else
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            vertexIndex0 = cell;
            vertexIndex1 = cell + 1u;
            vertexIndex2 = cell + columns;
        }
        else
        {
            vertexIndex0 = cell + columns + 1u;
            vertexIndex1 = cell + columns;
            vertexIndex2 = cell + 1u;
        }
    }
}

void pxgHfGetTriangleAdjacencyIndices(uint triangleIndex, out uint adjacencyIndex0,
    out uint adjacencyIndex1, out uint adjacencyIndex2, uint rows, uint columns,
    PxHeightFieldSample* samples)
{
    const uint cell = triangleIndex >> 1;
    if (pxgHfIsZerothVertexShared(cell, samples))
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex + 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;

            if ((cell % columns) != 0u)
                adjacencyIndex0 = triangleIndex - 1u;

            if ((cell / columns) != rows - 2u)
                adjacencyIndex2 = ((cell + columns) * 2u) + 1u;
        }
        else
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex - 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;

            if ((cell % columns) < (columns - 2u))
                adjacencyIndex0 = triangleIndex + 1u;

            if (cell >= columns - 1u)
                adjacencyIndex2 = (cell - columns) * 2u;
        }
    }
    else
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex + 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;

            if (cell >= columns - 1u)
                adjacencyIndex0 = ((cell - columns) * 2u) + 1u;

            if ((cell % columns) != 0u)
                adjacencyIndex2 = triangleIndex - 1u;
        }
        else
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex - 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;

            if ((cell / columns) != rows - 2u)
                adjacencyIndex0 = (cell + columns) * 2u;

            if ((cell % columns) < (columns - 2u))
                adjacencyIndex2 = triangleIndex + 1u;
        }
    }
}

// ---------------------------------------------------------------------------
// contactReduction.cuh

int pxgContactReduceShared(bool TClustering, bool TKeepAnotherDeepestForPCM, uint TMaxPoints,
    bool TDoDupeTest, PxgVec3 pointRaw, float separation, PxgVec3 normal, int allMask,
    float clusterBias, float distanceAdjustment, float initialPointCriteria)
{
    float v, w;
    const uint threadIndexInWarp = pxgLaneIndex();

    if (TDoDupeTest)
    {
        bool imADupe = false;
        for (uint m = uint(allMask); m != 0u; m = pxgClearLowestSetBit(m))
        {
            const int i = int(pxgLowestSetIndex(m));
            const float d = pxgMagnitudeSquared(pxgShuffleVec3(PXG_FULL_MASK, pointRaw, i, 32u) - pointRaw);
            const float sep = pxgShfl(separation, uint(i));
            if (d < 1e-8f && (sep < separation || (sep == separation && uint(i) > threadIndexInWarp)))
            {
                imADupe = true;
            }
        }
        allMask &= ~int(pxgBallot(imADupe));
    }

    const uint newCount = countbits(uint(allMask));

    if (newCount <= TMaxPoints)
        return allMask;

    const PxgVec3 point = pointRaw - normal * pxgDot(pointRaw, normal);

    const int i0 = pxgMaxIndex(initialPointCriteria + distanceAdjustment, uint(allMask), v);
    int mask = 1 << i0;
    const float dist = pxgMagnitude(pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u) - point);
    const int i1 = pxgMaxIndex(dist + distanceAdjustment, uint(allMask & ~mask), v);
    mask |= 1 << i1;

    const PxgVec3 dir = pxgCross(normal,
        pxgShuffleVec3(PXG_FULL_MASK, point, i1, 32u) - pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u));

    const float d = pxgDot(dir, point - pxgShuffleVec3(PXG_FULL_MASK, point, i0, 32u));

    const int f = pxgMaxIndex(d + distanceAdjustment, uint(allMask & ~mask), v);
    mask |= (1 << f);

    const int g = pxgMinIndex(d - distanceAdjustment, uint(allMask & ~mask), w);

    mask |= (1 << g);

    const bool predicate = TKeepAnotherDeepestForPCM && (countbits(uint(mask)) == 4u);

    if (predicate && TMaxPoints > 4u)
    {
        const int i4 = pxgMinIndex(separation, uint(allMask & ~mask), v);
        mask |= (1 << i4);
    }

    if (TClustering)
    {
        float sep = separation;
        if ((mask & (1 << int(threadIndexInWarp))) != 0)
            sep -= clusterBias;

        int nbClusters = 0;
        int label = -1;
        for (float t = PXG_MAX_REAL; mask != 0; nbClusters++, mask &= (mask - 1))
        {
            const float dd = pxgMagnitudeSquared(point -
                pxgShuffleVec3(PXG_FULL_MASK, point, int(pxgLowestSetIndex(uint(mask))), 32u));
            if (dd < t)
            {
                t = dd;
                label = nbClusters;
            }
        }

        mask = 0;

        for (int i = 0; i < nbClusters; i++)
        {
            const int cluster = int(pxgBallot(label == i)) & allMask;
            if (cluster != 0)
                mask |= 1 << pxgMinIndex(sep, uint(cluster), v);
        }

        for (uint i = uint(nbClusters); i < TMaxPoints; i++)
            mask |= 1 << pxgMinIndex(sep, uint(allMask & ~mask), v);
    }
    else
    {
        const uint count = countbits(uint(mask));

        for (uint i = count; i < TMaxPoints; ++i)
            mask |= 1 << pxgMinIndex(separation, uint(allMask & ~mask), v);
    }

    return mask;
}

int pxgContactReduce(bool TClustering, bool TKeepAnotherDeepestForPCM, uint TMaxPoints, bool TDoDupeTest,
    PxgVec3 pointRaw, float separation, PxgVec3 normal, int allMask, float clusterBias)
{
    return pxgContactReduceShared(TClustering, TKeepAnotherDeepestForPCM, TMaxPoints, TDoDupeTest,
        pointRaw, separation, normal, allMask, clusterBias, 0.0f, separation);
}

int pxgContactReduce2(bool TClustering, bool TKeepAnotherDeepestForPCM, uint TMaxPoints, bool TDoDupeTest,
    PxgVec3 pointRaw, float separation, PxgVec3 normal, int allMask, float clusterBias)
{
    const PxgVec3 point = pointRaw - normal * pxgDot(pointRaw, normal);
    const float distToOrigin = pxgMagnitude(point);
    return pxgContactReduceShared(TClustering, TKeepAnotherDeepestForPCM, TMaxPoints, TDoDupeTest,
        pointRaw, separation, normal, allMask, clusterBias, -separation, distToOrigin);
}

// ---------------------------------------------------------------------------
// manifold.cuh

bool pxgRefreshManifolds(PxgTransform aToB, float projectBreakingThreshold,
    PxgPersistentContactMultiManifold* multiManifold)
{
    const uint threadIdxInWarp = WaveGetLaneIndex();
    const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;
    const uint numManifolds = multiManifold->mNbManifolds;

    const uint i = threadIdxInWarp;
    {
        bool lostContact = false;

        const uint curManifoldIdx = i / PXG_SUBMANIFOLD_MAX_CONTACTS;

        if (curManifoldIdx < numManifolds)
        {
            const uint nbContacts = multiManifold->mNbContacts[curManifoldIdx];
            const uint curContactIdx = i % PXG_SUBMANIFOLD_MAX_CONTACTS;

            if (curContactIdx < nbContacts)
            {
                float penNew;
                PxgManifoldContact* curContact = &multiManifold->mContacts[curManifoldIdx][curContactIdx];

                const PxgVec3 pointA = curContact->pointA;
                const PxgVec3 pointB = curContact->pointB;

                const PxgVec3 localAInB = pxgTransformPoint(aToB, pointA);
                const PxgVec3 v = localAInB - pointB;

                const PxgVec3 normal = curContact->normal;
                const float penOld = curContact->penetration;
                penNew = pxgDot(v, normal);

                const PxgVec3 projectedPoint = localAInB - normal * penOld;
                const PxgVec3 projectedDifference = pointB - projectedPoint;

                const float distance2d = pxgMagnitudeSquared(projectedDifference);

                curContact->penetration = penNew;

                if (distance2d > sqProjectBreakingThreshold)
                    lostContact = true;
            }
        }

        if (pxgAny(lostContact))
        {
            if (threadIdxInWarp == 0u)
                multiManifold->mNbManifolds = 0u;
            return true;
        }
    }

    return false;
}

bool pxgInvalidateManifold(PxgTransform aToB, PxgPersistentContactMultiManifold* multiManifold,
    float minMargin, float ratio)
{
    PxgAlignedTransform prevRelativeTransform;
    pxgAlignedTransformReadWarp(prevRelativeTransform, &multiManifold->mRelativeTransform);

    const float thresholdP = minMargin * ratio;
    const float thresholdQ = 0.9998f;

    const PxgVec3 maxTransfPosDelta_delta = aToB.p -
        pxgVec3(prevRelativeTransform.p.x, prevRelativeTransform.p.y, prevRelativeTransform.p.z);
    const PxgVec3 maxTransfPosDelta_absDelta = pxgVec3(abs(maxTransfPosDelta_delta.x),
        abs(maxTransfPosDelta_delta.y), abs(maxTransfPosDelta_delta.z));

    const float deltaP = max(maxTransfPosDelta_absDelta.x,
        max(maxTransfPosDelta_absDelta.y, maxTransfPosDelta_absDelta.z));
    const float deltaQ = pxgQuatDot(aToB.q, pxgQuat(prevRelativeTransform.q.q.x,
        prevRelativeTransform.q.q.y, prevRelativeTransform.q.q.z, prevRelativeTransform.q.q.w));

    if ((deltaP > thresholdP) || (deltaQ < thresholdQ))
        return true;

    return false;
}

#if PXG_WGSL
uint4 pxgReadTriangleMesh1Wgsl(inout uint trimeshGeomPtr, out uint bv32PackedNodes, out uint trimeshVerts)
{
    const uint4 counts = pxgArenaLdUint4(trimeshGeomPtr);
    trimeshGeomPtr += 16u;
    bv32PackedNodes = trimeshGeomPtr;
    trimeshGeomPtr += 1168u * counts.w;
    trimeshVerts = trimeshGeomPtr;
    return counts;
}

uint4 pxgReadTriangleMesh2Wgsl(inout uint trimeshGeomPtr, out uint bv32PackedNodes, out uint trimeshVerts,
    out uint trimeshTriIndices)
{
    const uint4 result = pxgReadTriangleMesh1Wgsl(trimeshGeomPtr, bv32PackedNodes, trimeshVerts);
    trimeshGeomPtr += 16u * result.x;
    trimeshTriIndices = trimeshGeomPtr;
    return result;
}

uint4 pxgReadTriangleMesh3Wgsl(inout uint trimeshGeomPtr, out uint trimeshVerts,
    out uint trimeshTriIndices, out uint trimeshTriAdjacencies)
{
    uint bv32PackedNodes;
    const uint4 result = pxgReadTriangleMesh2Wgsl(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    trimeshGeomPtr += 16u * result.y;
    trimeshTriAdjacencies = trimeshGeomPtr;
    return result;
}

uint4 pxgReadTriangleMesh4Wgsl(inout uint trimeshGeomPtr, out uint trimeshVerts,
    out uint trimeshTriIndices, out uint trimeshTriAdjacencies, out uint trimeshFaceRemap)
{
    const uint4 result = pxgReadTriangleMesh3Wgsl(trimeshGeomPtr, trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies);
    trimeshGeomPtr += 16u * result.y;
    trimeshFaceRemap = trimeshGeomPtr;
    return result;
}

PxHeightFieldSample pxgHfGetSampleWgsl(uint vertexIndex, uint samples)
{
    const uint w = pxgArenaU(samples + vertexIndex * 4u);
    PxHeightFieldSample s;
    s.height = asint(w << 16u) >> 16;
    s.materialIndex0 = (w >> 16u) & 0xFFu;
    s.materialIndex1 = (w >> 24u) & 0xFFu;
    return s;
}

float pxgHfGetHeightWgsl(uint vertexIndex, uint samples)
{
    const uint w = pxgArenaU(samples + vertexIndex * 4u);
    return float(asint(w << 16u) >> 16);
}

PxgVec3 pxgHfGetVertexWgsl(uint vertexIndex, uint columns, uint samples)
{
    const uint row = vertexIndex / columns;
    const uint column = vertexIndex % columns;
    return pxgVec3(float(row), pxgHfGetHeightWgsl(vertexIndex, samples), float(column));
}

bool pxgHfIsZerothVertexSharedWgsl(uint vertexIndex, uint samples)
{
    const uint w = pxgArenaU(samples + vertexIndex * 4u);
    return ((w >> 24u) & 0x80u) != 0u;
}

void pxgHfGetTriangleVertexIndicesWgsl(uint triangleIndex, out uint vertexIndex0, out uint vertexIndex1,
    out uint vertexIndex2, uint columns, uint samples)
{
    const uint cell = triangleIndex >> 1;
    if (pxgHfIsZerothVertexSharedWgsl(cell, samples))
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            vertexIndex0 = cell + columns;
            vertexIndex1 = cell;
            vertexIndex2 = cell + columns + 1u;
        }
        else
        {
            vertexIndex0 = cell + 1u;
            vertexIndex1 = cell + columns + 1u;
            vertexIndex2 = cell;
        }
    }
    else
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            vertexIndex0 = cell;
            vertexIndex1 = cell + 1u;
            vertexIndex2 = cell + columns;
        }
        else
        {
            vertexIndex0 = cell + columns + 1u;
            vertexIndex1 = cell + columns;
            vertexIndex2 = cell + 1u;
        }
    }
}

void pxgHfGetTriangleAdjacencyIndicesWgsl(uint triangleIndex, out uint adjacencyIndex0,
    out uint adjacencyIndex1, out uint adjacencyIndex2, uint rows, uint columns, uint samples)
{
    const uint cell = triangleIndex >> 1;
    if (pxgHfIsZerothVertexSharedWgsl(cell, samples))
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex + 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;
            if ((cell % columns) != 0u)
                adjacencyIndex0 = triangleIndex - 1u;
            if ((cell / columns) != rows - 2u)
                adjacencyIndex2 = ((cell + columns) * 2u) + 1u;
        }
        else
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex - 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;
            if ((cell % columns) < (columns - 2u))
                adjacencyIndex0 = triangleIndex + 1u;
            if (cell >= columns - 1u)
                adjacencyIndex2 = (cell - columns) * 2u;
        }
    }
    else
    {
        if (pxgHfIsFirstTriangle(triangleIndex))
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex + 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;
            if (cell >= columns - 1u)
                adjacencyIndex0 = ((cell - columns) * 2u) + 1u;
            if ((cell % columns) != 0u)
                adjacencyIndex2 = triangleIndex - 1u;
        }
        else
        {
            adjacencyIndex0 = PXG_HF_BOUNDARY;
            adjacencyIndex1 = triangleIndex - 1u;
            adjacencyIndex2 = PXG_HF_BOUNDARY;
            if ((cell / columns) != rows - 2u)
                adjacencyIndex0 = (cell + columns) * 2u;
            if ((cell % columns) < (columns - 2u))
                adjacencyIndex2 = triangleIndex + 1u;
        }
    }
}

PxgManifoldContact pxgArenaLdManifoldContact(uint w)
{
    PxgManifoldContact c;
    c.pointA = pxgArenaLdVec3(w + 0u);
    c.pointB = pxgArenaLdVec3(w + 12u);
    c.normal = pxgArenaLdVec3(w + 24u);
    c.penetration = pxgArenaF(w + 36u);
    c.triIndex = pxgArenaU(w + 40u);
    c.pad = pxgArenaU(w + 44u);
    return c;
}

void pxgArenaStManifoldContact(uint w, PxgManifoldContact c)
{
    pxgArenaStVec3(w + 0u, c.pointA);
    pxgArenaStVec3(w + 12u, c.pointB);
    pxgArenaStVec3(w + 24u, c.normal);
    pxgArenaSetF(w + 36u, c.penetration);
    pxgArenaSetU(w + 40u, c.triIndex);
    pxgArenaSetU(w + 44u, c.pad);
}

bool pxgRefreshManifoldsWgsl(PxgTransform aToB, float projectBreakingThreshold, uint multiManifoldAddr)
{
    const uint threadIdxInWarp = pxgLaneIndex();
    const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;
    const uint numManifolds = pxgArenaU(multiManifoldAddr + 1200u);

    const uint i = threadIdxInWarp;
    bool lostContact = false;
    const uint curManifoldIdx = i / PXG_SUBMANIFOLD_MAX_CONTACTS;

    if (curManifoldIdx < numManifolds)
    {
        const uint nbContacts = pxgArenaU(multiManifoldAddr + 1152u + curManifoldIdx * 4u);
        const uint curContactIdx = i % PXG_SUBMANIFOLD_MAX_CONTACTS;

        if (curContactIdx < nbContacts)
        {
            const uint contactAddr = multiManifoldAddr + (curManifoldIdx * 6u + curContactIdx) * 48u;
            const PxgVec3 pointA = pxgArenaLdVec3(contactAddr + 0u);
            const PxgVec3 pointB = pxgArenaLdVec3(contactAddr + 12u);
            const PxgVec3 normal = pxgArenaLdVec3(contactAddr + 24u);
            const float penOld = pxgArenaF(contactAddr + 36u);

            const PxgVec3 localAInB = pxgTransformPoint(aToB, pointA);
            const PxgVec3 v = localAInB - pointB;
            const float penNew = pxgDot(v, normal);

            const PxgVec3 projectedPoint = localAInB - normal * penOld;
            const PxgVec3 projectedDifference = pointB - projectedPoint;
            const float distance2d = pxgMagnitudeSquared(projectedDifference);

            pxgArenaSetF(contactAddr + 36u, penNew);

            if (distance2d > sqProjectBreakingThreshold)
                lostContact = true;
        }
    }

    if (pxgBallot(lostContact) != 0u)
    {
        if (threadIdxInWarp == 0u)
            pxgArenaSetU(multiManifoldAddr + 1200u, 0u);
        return true;
    }

    return false;
}

bool pxgInvalidateManifoldWgsl(PxgTransform aToB, uint multiManifoldAddr, float minMargin, float ratio)
{
    const float4 q = pxgArenaLdFloat4(multiManifoldAddr + 1168u);
    const float4 p = pxgArenaLdFloat4(multiManifoldAddr + 1184u);

    const float thresholdP = minMargin * ratio;
    const float thresholdQ = 0.9998f;

    const PxgVec3 delta = aToB.p - pxgVec3(p.x, p.y, p.z);
    const float deltaP = max(abs(delta.x), max(abs(delta.y), abs(delta.z)));
    const float deltaQ = pxgQuatDot(aToB.q, pxgQuat(q.x, q.y, q.z, q.w));

    return (deltaP > thresholdP) || (deltaQ < thresholdQ);
}
#endif

#endif
