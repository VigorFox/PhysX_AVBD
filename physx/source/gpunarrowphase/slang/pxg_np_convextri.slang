// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/convexTriangle.cuh: the convex/triangle
// SAT + polyClip contact-generation core.
//
// The reference keeps its per-warp scratch in `__shared__` and separates the
// phases with `__syncwarp()`. Two portability constraints apply:
//   * `AllMemoryBarrierWithWaveSync()` is `__threadfence_block()` - a fence, not an
//     execution barrier - and is *not* a `__syncwarp()` substitute. The
//     phase boundaries therefore use `AllMemoryBarrierWithWaveSync()`, which
//     emits `__syncwarp()` for CUDA and `OpControlBarrier` with Subgroup
//     scope for SPIR-V. Substituting a fence here makes the A/B fail roughly
//     one run in three;
//   * the contact buffer is a dedicated `groupshared` array instead of
//     aliasing the scratch. The reference re-uses the scratch bytes for
//     `s_contactsTransposed` and relies on `volatile` to defeat the compiler's
//     aliasing assumptions; a separate buffer is both cheaper than debugging
//     that and only 512 bytes per warp.
//
// `supportTriangleWarp` / `supportConvexWarp` are only reachable from the
// commented-out `satEdgeCrossDirection2` variant in the reference and are not
// ported.

#ifndef PXG_NP_CONVEXTRI_SLANG_H
#define PXG_NP_CONVEXTRI_SLANG_H

#include "pxg_np_convexmidphase.slang"
#include "pxg_np_sphere.slang"
#include "pxg_np_gjk.slang"
#include "pxg_np_deformable.slang"

// triangle.cuh
static const uint PXG_TRI_FEATURE_IDX = 0x7fffffffu;
static const uint PXG_EDGE_FEATURE_IDX = 0x80000000u;

// ---------------------------------------------------------------------------
// cudaNpCommon.h hull-descriptor bit fields.

uint pxgCvxGetNbVerts(uint val) { return pxgU16High(pxgU32Low(val)); }
uint pxgCvxGetNbEdges(uint val) { return pxgU32High(val); }
uint pxgCvxGetNbPolygons(uint val) { return pxgU16Low(pxgU32Low(val)); }
uint pxgCvxGetVRef8(uint val) { return pxgU32High(val); }
uint pxgCvxGetMinIndex(uint val) { return pxgU16Low(pxgU32Low(val)); }

// PxPlane: `distance(p)` is `p.dot(n) + d`.
struct PxgCvxPlane
{
    PxgVec3 n;
    float d;
};

PxgCvxPlane pxgCvxPlane(PxgVec3 n, float d)
{
    PxgCvxPlane p;
    p.n = n;
    p.d = d;
    return p;
}

// PxPlane(const PxVec3& point, const PxVec3& normal)
PxgCvxPlane pxgCvxPlaneFromPointNormal(PxgVec3 point, PxgVec3 normal)
{
    return pxgCvxPlane(normal, -pxgDot(point, normal));
}

float pxgCvxPlaneDistance(PxgCvxPlane p, PxgVec3 v) { return pxgDot(v, p.n) + p.d; }

// ---------------------------------------------------------------------------
// reduction.cuh: warpReduction<MaxOpFloat/MinOpFloat, PxReal> with the winning
// lane. `lowestSetIndex(__ballot_sync(mask, best == input))` is `firstbitlow`,
// which returns 0xffffffff when the ballot is empty (the reference's
// `__ffs(v) - 1`).

float pxgCvxWarpMaxLane(float input, out uint winnerLane)
{
    const float best = pxgWarpReductionMax(input);
    winnerLane = firstbitlow(pxgBallot(best == input));
    return best;
}

float pxgCvxWarpMinLane(float input, out uint winnerLane)
{
    const float best = pxgWarpReductionMin(input);
    winnerLane = firstbitlow(pxgBallot(best == input));
    return best;
}

// nputils.cuh: shuffleDot.
float pxgCvxShuffleDot(PxgVec3 v0, uint shuffle0, PxgVec3 v1)
{
    return pxgShfl(v0.x, shuffle0) * v1.x + pxgShfl(v0.y, shuffle0) * v1.y +
        pxgShfl(v0.z, shuffle0) * v1.z;
}

PxgVec3 pxgCvxShuffleVec3(PxgVec3 v, uint lane)
{
    return pxgShuffleVec3(PXG_FULL_MASK, v, int(lane), 32u);
}

// ---------------------------------------------------------------------------
// ConvexScratch / ConvexMeshScratch. The layout mirrors the reference so the
// per-warp shared footprint stays at 1996 of the 2048 bytes the reference
// asserts.

struct PxgConvexScratch
{
    uint64_t convexPtrA;
    uint nbEdgesNbHullVerticesNbPolygons;

    PxgVec3 convexScale;
    PxgQuat convexScaleRot;

    PxgVec3 convexCenterOfMass; // shape space

    float contactDist;
    float restDist;

    PxgVec3 triangleLocNormal;
    PxgVec3 triLocVerts[3];

    uint8_t threadIds[32];

    // The adjacent triangle indices are carried in the edge buffer so the pair
    // can be post-processed.
    uint triAdjTrisIdx[3];

    PxgVec3 convexPlaneN[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    float convexPlaneD[PXG_CONVEX_MAX_VERTICES_POLYGONS];

    PxgVec3 convexScaledVerts[PXG_CONVEX_MAX_VERTICES_POLYGONS];
};

struct PxgConvexMeshScratch
{
    PxgConvexScratch convex;

    PxgTransform trimeshToConvexTransform;

    uint64_t trimeshVerts;
    uint64_t trimeshTriIndices;

    // Only valid for mesh contact generation: maps the CPU triangle index to the
    // GPU triangle index. Height fields have no remap table.
    uint64_t trimeshFaceRemap;
};

// ConvexScratch::getVertices / getPlanes / ... Each sub-buffer is derived from
// the cooked hull blob with the reference's `sizeof(...)`-based strides.

uint64_t pxgCvxVertsBytes(uint hullDesc) { return 16ull * uint64_t(pxgCvxGetNbVerts(hullDesc)); }
uint64_t pxgCvxPolygonsBytes(uint hullDesc) { return 16ull * uint64_t(pxgCvxGetNbPolygons(hullDesc)); }
uint64_t pxgCvxEdgesBytes(uint hullDesc) { return 6ull * uint64_t(pxgCvxGetNbEdges(hullDesc)); }

float4* pxgCvxGetVertices(uint64_t convexPtrA)
{
    // float4 centerOfMass, uint4 hullDesc, float4 pad
    return (float4*)(convexPtrA + 16ull + 16ull + 16ull);
}

float4* pxgCvxGetPlanes(uint64_t convexPtrA, uint hullDesc)
{
    return (float4*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc));
}

uint* pxgCvxGetPolyDescs(uint64_t convexPtrA, uint hullDesc)
{
    return (uint*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc) + pxgCvxPolygonsBytes(hullDesc));
}

uint16_t* pxgCvxGetVerticesByEdges16(uint64_t convexPtrA, uint hullDesc)
{
    return (uint16_t*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc) +
        (16ull + 4ull) * uint64_t(pxgCvxGetNbPolygons(hullDesc)));
}

uint8_t* pxgCvxGetFacesByEdges8(uint64_t convexPtrA, uint hullDesc)
{
    return (uint8_t*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc) +
        (16ull + 4ull) * uint64_t(pxgCvxGetNbPolygons(hullDesc)) + 2ull * 2ull * uint64_t(pxgCvxGetNbEdges(hullDesc)));
}

uint8_t* pxgCvxGetFacesByVertices8(uint64_t convexPtrA, uint hullDesc)
{
    return (uint8_t*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc) +
        (16ull + 4ull) * uint64_t(pxgCvxGetNbPolygons(hullDesc)) +
        (2ull + 1ull) * 2ull * uint64_t(pxgCvxGetNbEdges(hullDesc)));
}

uint8_t* pxgCvxGetVertexData8(uint64_t convexPtrA, uint hullDesc)
{
    return (uint8_t*)(convexPtrA + 48ull + pxgCvxVertsBytes(hullDesc) +
        (16ull + 4ull) * uint64_t(pxgCvxGetNbPolygons(hullDesc)) +
        (2ull + 1ull) * 2ull * uint64_t(pxgCvxGetNbEdges(hullDesc)) + 3ull * uint64_t(pxgCvxGetNbVerts(hullDesc)));
}

static const uint PXG_CVX_TRI_WARPS_PER_BLOCK = 8u;

groupshared PxgConvexMeshScratch pxgCvxTriScratch[PXG_CVX_TRI_WARPS_PER_BLOCK];
groupshared float pxgCvxTriContacts[PXG_CVX_TRI_WARPS_PER_BLOCK][4u * PXG_NUM_TMP_CONTACTS_PER_PAIR];

// Shared per-warp convex/triangle scratch handle so callers don't take
// `PhysicalStorageBuffer` pointers into `groupshared` memory.
interface IPxgCvxScratch
{
    uint64_t getConvexPtrA();
    uint getHullDesc();
    PxgVec3 getConvexScale();
    PxgQuat getConvexScaleRot();
    PxgVec3 getConvexCoM();
    float getContactDist();
    PxgVec3 getTriangleLocNormal();
    PxgVec3 getTriLocVert(uint idx);
    uint getTriAdjTriIdx(uint idx);
    PxgVec3 getScaledVert(uint idx);
    PxgVec3 getPlaneN(uint idx);
    float getPlaneD(uint idx);
    [mutating] void setPlane(uint idx, PxgVec3 n, float d);
};

struct PxgCvxTriScratchRef : IPxgCvxScratch
{
    uint warpIdx;

    uint64_t getConvexPtrA() { return pxgCvxTriScratch[warpIdx].convex.convexPtrA; }
    uint getHullDesc() { return pxgCvxTriScratch[warpIdx].convex.nbEdgesNbHullVerticesNbPolygons; }
    PxgVec3 getConvexScale() { return pxgCvxTriScratch[warpIdx].convex.convexScale; }
    PxgQuat getConvexScaleRot() { return pxgCvxTriScratch[warpIdx].convex.convexScaleRot; }
    PxgVec3 getConvexCoM() { return pxgCvxTriScratch[warpIdx].convex.convexCenterOfMass; }
    float getContactDist() { return pxgCvxTriScratch[warpIdx].convex.contactDist; }
    PxgVec3 getTriangleLocNormal() { return pxgCvxTriScratch[warpIdx].convex.triangleLocNormal; }
    PxgVec3 getTriLocVert(uint idx) { return pxgCvxTriScratch[warpIdx].convex.triLocVerts[idx]; }
    uint getTriAdjTriIdx(uint idx) { return pxgCvxTriScratch[warpIdx].convex.triAdjTrisIdx[idx]; }
    PxgVec3 getScaledVert(uint idx) { return pxgCvxTriScratch[warpIdx].convex.convexScaledVerts[idx]; }
    PxgVec3 getPlaneN(uint idx) { return pxgCvxTriScratch[warpIdx].convex.convexPlaneN[idx]; }
    float getPlaneD(uint idx) { return pxgCvxTriScratch[warpIdx].convex.convexPlaneD[idx]; }
    [mutating] void setPlane(uint idx, PxgVec3 n, float d)
    {
        pxgCvxTriScratch[warpIdx].convex.convexPlaneN[idx] = n;
        pxgCvxTriScratch[warpIdx].convex.convexPlaneD[idx] = d;
    }
};

// ---------------------------------------------------------------------------
// SAT: convex face normals.

bool pxgSatConvexFaceNormals<T : IPxgCvxScratch>(inout T s, inout uint feature,
    inout PxgVec3 faceNormal, inout float separation)
{
    float _separation = -PXG_MAX_REAL;
    uint _feature = 0u;
    PxgVec3 _faceNormal = faceNormal;

    const uint64_t convexPtrA = s.getConvexPtrA();
    const uint hullDesc = s.getHullDesc();
    const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);
    uint* polyDescs = pxgCvxGetPolyDescs(convexPtrA, hullDesc);
    float4* planes = pxgCvxGetPlanes(convexPtrA, hullDesc);

    const float contactDist = s.getContactDist();
    const PxgVec3 triV0 = s.getTriLocVert(0u);
    const PxgVec3 triV1 = s.getTriLocVert(1u);
    const PxgVec3 triV2 = s.getTriLocVert(2u);

    bool disjoint = false;

    // In the local space of polyData0.
    for (uint i = WaveGetLaneIndex(); i < nbPolygons0; i += PXG_WARP_SIZE)
    {
        const uint polygonData = polyDescs[i];
        const float4 polygonf4 = planes[i];
        const PxgVec3 minVertConv = s.getScaledVert(pxgCvxGetMinIndex(polygonData));

        const float planeDist = polygonf4.w;
        const PxgVec3 vertexSpacePlaneNormal = pxgVec3(polygonf4.x, polygonf4.y, polygonf4.z);

        // Transform the plane normal to shape space.
        const PxgVec3 convexScale = s.getConvexScale();
        const PxgQuat convexScaleRot = s.getConvexScaleRot();

        const PxgVec3 rawPlaneNormal =
            pxgVertex2ShapeNormalVector(vertexSpacePlaneNormal, convexScale, convexScaleRot);

        const float invMagnitude = 1.0f / pxgMagnitude(rawPlaneNormal);
        const PxgVec3 shapeSpacePlaneNormal = rawPlaneNormal * invMagnitude;

        const float min0 = pxgDot(shapeSpacePlaneNormal, minVertConv);
        const float max0 = -planeDist * invMagnitude;

        // Triangle pre-scaled.
        const float d0 = pxgDot(triV0, shapeSpacePlaneNormal);
        const float d1 = pxgDot(triV1, shapeSpacePlaneNormal);
        const float d2 = pxgDot(triV2, shapeSpacePlaneNormal);

        const float max1 = max(d0, max(d1, d2));
        const float min1 = min(d0, min(d1, d2));

        if ((min1 > max0 + contactDist) || (min0 > max1 + contactDist))
        {
            disjoint = true;
            break;
        }

        s.setPlane(i, shapeSpacePlaneNormal, -max0);

        const float tempSeparation = min1 - max0;

        if ((i < nbPolygons0) && (_separation < tempSeparation))
        {
            _separation = tempSeparation;
            _feature = i;
            _faceNormal = shapeSpacePlaneNormal;
        }
    }

    if (pxgAny(disjoint))
        return false;

    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);

    _feature = pxgShfl(_feature, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);

        faceNormal = _faceNormal;
        separation = _separation;
        feature = _feature;
    }

    return true;
}

// ---------------------------------------------------------------------------
// SAT: triangle normal.

bool pxgSatTriangleNormal<T : IPxgCvxScratch>(T s, inout uint feature, inout PxgVec3 faceNormal,
    inout float separation)
{
    float _separation = separation;

    const uint nbConvexVertices = pxgCvxGetNbVerts(s.getHullDesc());

    const PxgVec3 n0 = s.getTriangleLocNormal();
    const float triProj = pxgDot(n0, s.getTriLocVert(0u));

    float min1 = PXG_MAX_REAL;
    float max1 = -PXG_MAX_REAL;

    // min/max projections onto the triangle normal.
    for (uint i = WaveGetLaneIndex(); i < nbConvexVertices; i += PXG_WARP_SIZE)
    {
        const float dist = pxgDot(s.getScaledVert(i), n0);
        max1 = max(dist, max1);
        min1 = min(dist, min1);
    }

    // Projection across all warps.
    min1 = WaveActiveMin(min1);
    max1 = WaveActiveMax(max1);

    const float contactDist = s.getContactDist();
    const bool isSeparated = (min1 > triProj + contactDist) || (triProj > max1 + contactDist);

    if (isSeparated)
        return false;

    _separation = min1 - triProj;

    if (separation < _separation)
    {
        faceNormal = -n0;
        separation = _separation;
        feature = PXG_TRI_FEATURE_IDX;
    }

    return true;
}

// ---------------------------------------------------------------------------
// SAT: edge-edge.

bool pxgIsMinkowskiFace(PxgVec3 A, PxgVec3 B, PxgVec3 B_x_A, PxgVec3 C, PxgVec3 D, PxgVec3 D_x_C)
{
    // Two edges build a face on the Minkowski sum if the associated arcs AB and
    // CD intersect on the Gauss map. The arcs are defined by the adjacent face
    // normals of each edge.
    const float CBA = pxgDot(C, B_x_A);
    const float DBA = pxgDot(D, B_x_A);
    const float ADC = pxgDot(A, D_x_C);
    const float BDC = pxgDot(B, D_x_C);

    // Intersection test: CBA * DBA < 0 && ADC * BDC < 0.
    // Hemisphere test: CBA * BDC > 0.
    return CBA * DBA < 0.0f && ADC * BDC < 0.0f && CBA * BDC > 0.0f;
}

bool pxgIsEdgePairPassed(PxgVec3 convexNormal0, PxgVec3 convexNormal1, PxgVec3 convexEdge,
    PxgVec3 convexVertex, PxgVec3 triNormal0, PxgVec3 triEdge, PxgVec3 triVertex,
    PxgVec3 convexCenterOfMass, float contactDist, inout PxgVec3 faceNormal, inout float separation)
{
    if (!pxgIsMinkowskiFace(convexNormal0, convexNormal1, convexEdge, -triNormal0, triNormal0, triEdge))
        return true;

    PxgVec3 normal = pxgCross(convexEdge, triEdge);

    // Check for the edge-parallel case.
    const float eps = 1e-6f;
    if (abs(normal.x) < eps || abs(normal.y) < eps || abs(normal.z) < eps)
        return true;

    normal = pxgNormalized(normal);

    if (pxgDot(normal, convexVertex - convexCenterOfMass) < 0.0f)
        normal = -normal; // Point from the convex hull to the triangle.

    const float dist = pxgDot(normal, triVertex - convexVertex);

    if (dist > contactDist)
        return false;

    if (separation < dist)
    {
        separation = dist;
        faceNormal = normal;
    }

    return true;
}

bool pxgSatEdgeCrossDirection<T : IPxgCvxScratch>(T s, inout uint feature, inout PxgVec3 faceNormal,
    inout float separation)
{
    PxgVec3 _faceNormal = faceNormal;
    float _separation = separation;

    const uint64_t convexPtrA = s.getConvexPtrA();
    const uint hullDesc = s.getHullDesc();
    const uint numConvexEdges = pxgCvxGetNbEdges(hullDesc);

    uint16_t* verticesByEdges16 = pxgCvxGetVerticesByEdges16(convexPtrA, hullDesc);
    uint8_t* facesByEdges8 = pxgCvxGetFacesByEdges8(convexPtrA, hullDesc);
    float4* planes = pxgCvxGetPlanes(convexPtrA, hullDesc);
    float4* vertices = pxgCvxGetVertices(convexPtrA);
    const PxgVec3 convexCoM = s.getConvexCoM();
    const PxgVec3 triLocNormal = s.getTriangleLocNormal();
    const float contactDist = s.getContactDist();

    bool isPassed = true;
    for (uint it = 0; it < numConvexEdges * 3u; it += PXG_WARP_SIZE)
    {
        const uint index = it + WaveGetLaneIndex();

        if (index < numConvexEdges * 3u)
        {
            const uint convexEdgeIdx = index / 3u;

            // Exploits little-endianness, as the reference does.
            const uint vIndices = *(uint*)(verticesByEdges16 + 2u * convexEdgeIdx);
            const uint v0idx1 = pxgU32Low(vIndices);
            const uint v1idx1 = pxgU32High(vIndices);

            const uint fIndices = *(uint16_t*)(facesByEdges8 + 2u * convexEdgeIdx);
            const uint f10 = pxgU16Low(fIndices);
            const uint f11 = pxgU16High(fIndices);

            const float4 vertex10 = vertices[v0idx1];
            const float4 vertex11 = vertices[v1idx1];
            const PxgVec3 convexScale = s.getConvexScale();
            const PxgQuat convexScaleRot = s.getConvexScaleRot();
            const PxgVec3 convexVertex = pxgVertex2Shape(pxgVec3(vertex10.x, vertex10.y, vertex10.z),
                convexScale, convexScaleRot);
            PxgVec3 convexEdge = convexVertex - pxgVertex2Shape(
                pxgVec3(vertex11.x, vertex11.y, vertex11.z), convexScale, convexScaleRot);
            pxgNormalize(convexEdge);

            const float4 cvxPlane0 = planes[f10];
            const float4 cvxPlane1 = planes[f11];

            const PxgVec3 convexNormal0 = pxgVertex2ShapeNormalVector(
                -pxgVec3(cvxPlane0.x, cvxPlane0.y, cvxPlane0.z), convexScale, convexScaleRot);
            const PxgVec3 convexNormal1 = pxgVertex2ShapeNormalVector(
                -pxgVec3(cvxPlane1.x, cvxPlane1.y, cvxPlane1.z), convexScale, convexScaleRot);

            const uint vStartIndex = index % 3u;
            const uint vEndIndex = (vStartIndex + 1u) % 3u;

            const PxgVec3 triLocVert = s.getTriLocVert(vStartIndex);
            const PxgVec3 triEdge = pxgNormalized(s.getTriLocVert(vEndIndex) - triLocVert);

            isPassed = pxgIsEdgePairPassed(convexNormal0, convexNormal1, convexEdge, convexVertex,
                triLocNormal, triEdge, triLocVert, convexCoM, contactDist, _faceNormal, _separation);
        }

        if (pxgAny(!isPassed))
            break;
    }

    if (pxgAny(!isPassed))
        return false;

    // Projection across all warps.
    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);

        faceNormal = _faceNormal;
        separation = _separation;
        feature = PXG_EDGE_FEATURE_IDX;
    }

    return true;
}

// ---------------------------------------------------------------------------
// Support functions.

void pxgSupportConvex<T : IPxgCvxScratch>(T s, uint nbVerts, PxgVec3 dir, out float minVal,
    out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;

    for (uint i = 0; i < nbVerts; ++i)
    {
        const float d = pxgDot(s.getScaledVert(i), dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

void pxgSupportTriangle<T : IPxgCvxScratch>(T s, PxgVec3 dir, out float minVal, out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;

    for (uint i = 0; i < 3u; ++i)
    {
        const float d = pxgDot(s.getTriLocVert(i), dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

// ---------------------------------------------------------------------------
// SAT: the production edge-cross variant.

bool pxgSatEdgeCrossDirection2<T : IPxgCvxScratch>(T s, inout uint feature, inout PxgVec3 faceNormal,
    inout float separation)
{
    PxgVec3 _faceNormal = faceNormal;
    float _separation = separation;

    const uint64_t convexPtrA = s.getConvexPtrA();
    const uint hullDesc = s.getHullDesc();
    const uint numConvexEdges = pxgCvxGetNbEdges(hullDesc);
    const uint numVertices = pxgCvxGetNbVerts(hullDesc);

    uint16_t* verticesByEdges16 = pxgCvxGetVerticesByEdges16(convexPtrA, hullDesc);
    uint8_t* facesByEdges8 = pxgCvxGetFacesByEdges8(convexPtrA, hullDesc);

    const PxgVec3 shapeNormal = s.getTriangleLocNormal();
    const float contactDist = s.getContactDist();

    bool isPassed = true;
    for (uint it = 0; it < numConvexEdges * 3u; it += PXG_WARP_SIZE)
    {
        const uint index = it + WaveGetLaneIndex();

        if (index < numConvexEdges * 3u)
        {
            const uint vStartIndex = index % 3u;

            if (pxgIsActiveEdge(s.getTriAdjTriIdx(vStartIndex)))
            {
                const uint vEndIndex = (vStartIndex + 1u) % 3u;

                const uint convexEdgeIdx = index / 3u;

                // Exploits little-endianness, as the reference does.
                const uint vIndices = *(uint*)(verticesByEdges16 + 2u * convexEdgeIdx);
                const uint v0idx1 = pxgU32Low(vIndices);
                const uint v1idx1 = pxgU32High(vIndices);

                const uint fIndices = *(uint16_t*)(facesByEdges8 + 2u * convexEdgeIdx);

                const uint f10 = pxgU16Low(fIndices);
                const uint f11 = pxgU16High(fIndices);

                if (pxgDot(shapeNormal, s.getPlaneN(f10)) < 0.0f ||
                    pxgDot(shapeNormal, s.getPlaneN(f11)) < 0.0f)
                {
                    const PxgVec3 convexEdge = s.getScaledVert(v0idx1) - s.getScaledVert(v1idx1);

                    const PxgVec3 triEdge = s.getTriLocVert(vEndIndex) - s.getTriLocVert(vStartIndex);
                    const PxgVec3 v = pxgCross(convexEdge, triEdge);

                    if (pxgMagnitudeSquared(v) > 1e-10f)
                    {
                        const PxgVec3 shapeSpaceV = pxgNormalized(v);

                        float minTri, maxTri;
                        float minConv, maxConv;

                        pxgSupportTriangle(s, shapeSpaceV, minTri, maxTri);

                        pxgSupportConvex(s, numVertices, shapeSpaceV, minConv, maxConv);

                        const float tempOverlap0 = minTri - maxConv;
                        const float tempOverlap1 = minConv - maxTri;

                        if (minConv > (maxTri + contactDist) || minTri > (maxConv + contactDist))
                        {
                            isPassed = false;
                        }
                        else
                        {
                            if (_separation < tempOverlap0)
                            {
                                _separation = tempOverlap0;
                                _faceNormal = shapeSpaceV;
                            }

                            if (_separation < tempOverlap1)
                            {
                                _separation = tempOverlap1;
                                _faceNormal = -shapeSpaceV;
                            }
                        }
                    }
                }
            }
        }

        if (pxgAny(!isPassed))
            return false;
    }

    // Projection across all warps.
    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);

        faceNormal = _faceNormal;
        separation = _separation;
        feature = PXG_EDGE_FEATURE_IDX;
    }

    return true;
}

// ---------------------------------------------------------------------------
// convexMeshSAT. `doEdgeEdge` is a runtime flag because femClothPrimitives.cu
// instantiates the reference at both `false` and `true`.

bool pxgConvexMeshSAT<T : IPxgCvxScratch>(bool doEdgeEdge, inout T s, inout uint featureIndex,
    inout float separation, inout PxgVec3 minNormal)
{
    bool passedSAT = pxgSatConvexFaceNormals(s, featureIndex, minNormal, separation);

    // satConvexFaceNormals writes into s_scratch; the fence keeps the
    // convexPlaneN/D writes visible to satEdgeCrossDirection2 below.
    pxgWaveBarrier();

    if (!passedSAT)
        return false;

    passedSAT = pxgSatTriangleNormal(s, featureIndex, minNormal, separation);

    if (!passedSAT)
        return false;

    if (doEdgeEdge)
    {
        passedSAT = pxgSatEdgeCrossDirection2(s, featureIndex, minNormal, separation);

        if (!passedSAT)
            return false;
    }

    return true;
}

// ---------------------------------------------------------------------------
// polyClip contact accumulation.
//
// Points are generated where
//   * a vertex of one poly is inside the other, including on an edge (nb
//     coincident verts generate two contacts),
//   * two poly edges, not including their endpoints, cross.
//
// The early outs are not an optimisation: with two polys exactly on top of one
// another they stop the points from being generated multiple times.

void pxgAddContacts(int flags, PxgVec3 pos, float sep, float maxSep, uint warpIdx,
    inout int nbContacts)
{
    // Inverting the test covers NaNs.
    flags &= int(pxgBallot(!(sep > maxSep)));

    const uint lane = WaveGetLaneIndex();
    const int index = int(pxgWarpScanExclusiveMask(uint(flags), lane)) + nbContacts;

    const bool add = (flags & (1 << int(lane))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR);

    if (add)
    {
        pxgCvxTriContacts[warpIdx][4 * index + 0] = pos.x;
        pxgCvxTriContacts[warpIdx][4 * index + 1] = pos.y;
        pxgCvxTriContacts[warpIdx][4 * index + 2] = pos.z;
        pxgCvxTriContacts[warpIdx][4 * index + 3] = sep;
    }

    nbContacts += int(countbits(pxgBallot(add)));
}

// plane0 is convex, plane1 is triangle.
int pxgPolyClip(PxgCvxPlane plane0, PxgVec3 v0, uint nbVerts0, PxgCvxPlane plane1, PxgVec3 v1,
    PxgVec3 axis, float maxSep, uint triEdgeMask, uint warpIdx, uint initContacts)
{
    const uint tI = WaveGetLaneIndex();

    const float dnom0 = pxgDot(plane1.n, axis);
    const float dnom1 = pxgDot(plane0.n, axis);
    const float t0 = pxgCvxPlaneDistance(plane1, v0);
    const float t1 = pxgCvxPlaneDistance(plane0, v1);

    // If the distance is over the other poly plane and larger than contactDist
    // the contact has to be dropped, otherwise phantom contacts appear.
    const float s0 = ((t0 > maxSep) || (dnom0 == 0.0f)) ? PXG_MAX_REAL : -t0 / dnom0;
    const float s1 = ((t1 > maxSep) || (dnom1 == 0.0f)) ? PXG_MAX_REAL : t1 / dnom1;

    // Each element represents a point of poly 0: the nth bit is the status
    // regarding the nth plane of poly0.
    int in0 = 0, out0 = 0;
    // Each element represents a plane of poly 1: the nth bit is the status
    // regarding the nth point of poly1.
    int in1 = 0, out1 = 0;

    int nbContacts = int(initContacts);

    // Points of poly1 against planes of poly 0.

    const PxgVec3 e0 = pxgCvxShuffleVec3(v0, tI + 1u == nbVerts0 ? 0u : tI + 1u) - v0;
    const PxgVec3 e0planeN = pxgCross(e0, axis);
    const float e0planeD = pxgDot(e0planeN, v0);

    // Each thread tests each triangle vert against the same plane of poly0, then
    // sets the bit of the corresponding lane.
    for (int j = 0, bj = 1; j < 3; j++, bj <<= 1)
    {
        // shuffleDot takes a different triangle vert to compute the distance.
        const float t = pxgCvxShuffleDot(v1, uint(j), e0planeN) - e0planeD;
        in1 |= (t < 0.0f ? bj : 0);
        out1 |= (t > 0.0f ? bj : 0);
    }

    if (tI >= nbVerts0)
        in1 = out1 = 0;

    int b = ~out1 & int(pxgShflXor(uint(~out1), 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    // b is the bit map for the 3 verts of the triangle: keep the last 3 bits and
    // clear everything else.
    pxgAddContacts(b & 7, v1 - s1 * axis, s1, maxSep, warpIdx, nbContacts);

    if (!pxgAny(out1 != 0)) // All poly1 points inside poly0, so done.
        return nbContacts;

    in1 |= in1 << 3;
    out1 |= out1 << 3; // Save poly1's edge crosses.
    const int e1cross = ((in1 & (out1 >> 1)) | ((in1 >> 1) & out1)) & 7;
    // e1cross &= triEdgeMask;

    // Points of poly0 against planes of poly 1.

    const PxgVec3 e1 = pxgCvxShuffleVec3(v1, tI + 1u == 3u ? 0u : tI + 1u) - v1;
    const PxgVec3 e1planeN = pxgCross(axis, e1);
    const float e1planeD = pxgDot(e1planeN, v1);

    for (int j = 0; j < int(nbVerts0); j++)
    {
        const float t = pxgCvxShuffleDot(v0, uint(j), e1planeN) - e1planeD;
        const int inBits = int(pxgBallot(t < 0.0f));
        const int outBits = int(pxgBallot(t > 0.0f));
        if (j == int(tI))
        {
            in0 = inBits;
            out0 = outBits;
        }
    }

    in0 &= (1 << 3) - 1;
    out0 &= (1 << 3) - 1;
    pxgAddContacts(int(pxgBallot(out0 == 0)) & ((1 << int(nbVerts0)) - 1), v0, s0, maxSep,
        warpIdx, nbContacts);

    if (!pxgAny(out0 != 0)) // All poly0 points inside poly1, so done.
        return nbContacts;

    const int in0p = int(pxgShfl(uint(in0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    const int out0p = int(pxgShfl(uint(out0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    const int e0cross = (in0 & out0p) | (in0p & out0); // Poly0's edge crosses.

    // Edge-edge crossings.
    const int c = e0cross & e1cross;

    int a = c | int(pxgShflXor(uint(c), 16u));
    a |= int(pxgShflXor(uint(a), 8u));
    a |= int(pxgShflXor(uint(a), 4u));
    a |= int(pxgShflXor(uint(a), 2u));
    a |= int(pxgShflXor(uint(a), 1u));

    for (; a != 0; a &= (a - 1))
    {
        const int index = int(firstbitlow(uint(a)));
        const PxgVec3 m = pxgCvxShuffleVec3(e1planeN, uint(index));

        // Ray trace from an edge of the polygon to a triangle plane.
        const float denom = pxgDot(m, e0);
        const PxgVec3 triVert0 = pxgCvxShuffleVec3(v1, uint(index));
        const float lambda = pxgDot(triVert0 - v0, m) / denom;
        const PxgVec3 p = v0 + lambda * e0;
        // Project the point onto the triangle.
        const float t = -pxgDot(p - triVert0, plane1.n);

        const float sep = (denom == 0.0f || dnom0 == 0.0f) ? PXG_MAX_REAL : t / dnom0;

        const uint lowestBit = uint(a) & (~uint(a) + 1u);
        pxgAddContacts(int(pxgBallot((uint(c) & lowestBit) != 0u)), p, sep, maxSep,
            warpIdx, nbContacts);
    }

    return nbContacts;
}

// ---------------------------------------------------------------------------
// Contact post-processing helpers.

bool pxgDelayGenerateContact<T : IPxgCvxScratch>(T s, PxgVec3 minNormal, uint featureIndex)
{
    // The minimum separating axis is the face normal of one of the polygons in
    // the convex hull.
    if (featureIndex != PXG_EDGE_FEATURE_IDX && featureIndex != PXG_TRI_FEATURE_IDX)
    {
        // Whether this convex hull needs post processing: contacts are generated
        // anyway and the pair is pushed to the second pass buffer.
        const PxgVec3 triLocNormal = -s.getTriangleLocNormal();
        const float cosTheta = pxgDot(minNormal, triLocNormal);
        const float threshold = 0.707106781f; // about 45 degrees

        return cosTheta < threshold;
    }

    return false;
}

uint pxgSelectPolygonFeatureIndex<T : IPxgCvxScratch>(T s, PxgVec3 minNormal, uint featureIndex,
    inout uint polyIndex2)
{
    // If featureIndex is one of the polygon face indices we are done. Otherwise
    // a polygon face index has to be chosen.
    uint polyFaceIndex = featureIndex;

    if (featureIndex == PXG_TRI_FEATURE_IDX || featureIndex == PXG_EDGE_FEATURE_IDX)
    {
        const uint64_t convexPtrA = s.getConvexPtrA();
        const uint hullDesc = s.getHullDesc();
        const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);

        float minProj = -PXG_MAX_REAL;

        uint bestConvexFaceIndex = 0u;

        for (uint i = WaveGetLaneIndex(); i < nbPolygons0; i += PXG_WARP_SIZE)
        {
            const float proj = pxgDot(minNormal, s.getPlaneN(i));
            if (minProj < proj)
            {
                minProj = proj;
                bestConvexFaceIndex = i;
            }
        }

        uint winnerLane;
        minProj = pxgCvxWarpMaxLane(minProj, winnerLane);
        polyFaceIndex = pxgShfl(bestConvexFaceIndex, winnerLane);

        // Now loop over the edges to find out whether there is an edge normal
        // that is better. If there is, both faces that contribute to that edge
        // are chosen, so contacts are generated with two faces rather than one.
        //
        // Additionally the best neighbour of polyFaceIndex is retrieved: the one
        // whose normal is closest to polyFaceIndex's. Outputting the two faces
        // directly was found to greatly reduce the contact-generation jitter
        // that appears when the winning face flips to its neighbour.
        const uint nbEdges = pxgCvxGetNbEdges(hullDesc);

        uint closestEdge = 0xffffffffu;
        float maxDpSq = minProj * minProj;

        float maxDpSq2 = -10.0f;

        uint8_t* facesByEdges8 = pxgCvxGetFacesByEdges8(convexPtrA, hullDesc);
        for (uint i = WaveGetLaneIndex(); i < nbEdges; i += PXG_WARP_SIZE)
        {
            const uint index = i * 2u;
            const uint f0 = uint(facesByEdges8[index]);
            const uint f1 = uint(facesByEdges8[index + 1u]);

            const PxgVec3 edgeN = s.getPlaneN(f0) + s.getPlaneN(f1);
            const float enMagSq = pxgDot(edgeN, edgeN);
            const float dp = pxgDot(edgeN, minNormal);
            const float sqDp = dp * dp;

            if ((f0 == polyFaceIndex || f1 == polyFaceIndex) && (sqDp > maxDpSq2))
            {
                maxDpSq2 = sqDp;
                polyIndex2 = f0 == polyFaceIndex ? f1 : f0;
            }

            if (dp > 0.0f && sqDp > (maxDpSq * enMagSq))
            {
                maxDpSq = sqDp / enMagSq;
                closestEdge = i;
            }
        }

        // Reduce to get the answer.
        maxDpSq = pxgCvxWarpMaxLane(maxDpSq, winnerLane);
        closestEdge = pxgShfl(closestEdge, winnerLane);

        if (closestEdge != 0xffffffffu)
        {
            // A better edge than the faces was found: pick both faces.
            const uint index = closestEdge * 2u;
            const uint f0 = uint(facesByEdges8[index]);
            const uint f1 = uint(facesByEdges8[index + 1u]);

            const float dp0 = pxgDot(s.getPlaneN(f0), minNormal);
            const float dp1 = pxgDot(s.getPlaneN(f1), minNormal);

            if (dp0 > dp1)
            {
                polyFaceIndex = f0;
                polyIndex2 = f1;
            }
            else
            {
                polyFaceIndex = f1;
                polyIndex2 = f0;
            }
        }
        else
        {
            // No edge contact, so the best "polyIndex2" has to be retrieved from
            // all participating threads.
            maxDpSq2 = pxgCvxWarpMaxLane(maxDpSq2, winnerLane);
            polyIndex2 = pxgShfl(polyIndex2, winnerLane);
        }
    }

    return polyFaceIndex;
}

void pxgBarycentricCoordinates(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, out float v, out float w)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;

    const PxgVec3 n = pxgCross(ab, ac);

    const PxgVec3 ap = a - p;
    const PxgVec3 bp = b - p;
    const PxgVec3 cp = c - p;

    const PxgVec3 bCrossC = pxgCross(bp, cp);
    const PxgVec3 cCrossA = pxgCross(cp, ap);
    const PxgVec3 aCrossB = pxgCross(ap, bp);

    const float va = pxgDot(n, bCrossC); // edge region of BC
    const float vb = pxgDot(n, cCrossA); // edge region of AC
    const float vc = pxgDot(n, aCrossB); // edge region of AB
    const float totalArea = va + vb + vc;
    const float denom = totalArea == 0.0f ? 0.0f : 1.0f / totalArea;
    v = vb * denom;
    w = vc * denom;
}

uint pxgGetTriangleMaskFromBarycentrics(float v, float w)
{
    uint mask = 0u;

    const float upperBound = 0.97f;
    const float u = 1.0f - v - w;

    if (v > upperBound)
        mask = PXG_CTID_eV1;
    else if (w > upperBound)
        mask = PXG_CTID_eV2;
    else if (u > upperBound)
        mask = PXG_CTID_eV0;
    else if ((v + u) > upperBound)
        mask = PXG_CTID_eE01; // 0-1 edge
    else if ((u + w) > upperBound)
        mask = PXG_CTID_eE02; // 0-2 edge
    else if ((w + v) > upperBound)
        mask = PXG_CTID_eE12; // 1-2 edge

    return mask;
}

uint pxgGetTriangleActiveMaskFromNormal(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 n)
{
    const PxgVec3 e01 = pxgNormalized(v1 - v0);
    const PxgVec3 e02 = pxgNormalized(v2 - v0);
    const PxgVec3 e12 = pxgNormalized(v2 - v1);
    const float d01 = pxgDot(e01, n);
    const float d02 = pxgDot(e02, n);
    const float d12 = pxgDot(e12, n);
    const PxgVec3 tn = pxgNormalized(pxgCross(e01, e02));
    const float eps = 0.0174f; // around 89 degrees

    if (d01 < -eps && d02 < -eps)
        return PXG_CTID_eV0;

    if (d01 > eps && d12 < -eps)
        return PXG_CTID_eV1;

    if (d02 > eps && d12 > eps)
        return PXG_CTID_eV2;

    if (pxgDot(pxgNormalized(pxgCross(tn, e01)), n) < -eps)
        return PXG_CTID_eE01;

    if (pxgDot(pxgNormalized(pxgCross(tn, e02)), n) > eps)
        return PXG_CTID_eE02;

    if (pxgDot(pxgNormalized(pxgCross(tn, e12)), n) < -eps)
        return PXG_CTID_eE12;

    return 0u;
}

uint pxgGetTriangleActiveMask(PxgVec3 pa, PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    float v, w;
    pxgBarycentricCoordinates(pa, v0, v1, v2, v, w);
    return pxgGetTriangleMaskFromBarycentrics(v, w);
}

// ---------------------------------------------------------------------------
// Per-warp scratch. `groupshared` arrays are file scope in Slang, so the
// per-warp slices are declared once and indexed by the warp id.
//
// The contact buffer is separate from the scratch (see the file header); the
// reference re-uses the scratch bytes for it.

// midphaseAllocate.cuh: the stack pointers the midphase hands to the core
// narrowphase kernels, packed as `uint64_t` handles inside `groupshared` so
// SPIR-V never sees device pointers in Workgroup storage or `&groupshared`.
struct PxgMidphasePtrs
{
    uint64_t ni;
    uint64_t contacts;
    uint64_t maxDepth;
    uint64_t interm;
    uint64_t orderedInterm;
    uint64_t secondPassPairs;
    uint64_t pairsGPU;
};

groupshared PxgMidphasePtrs pxgCvxTriMidphasePtrs;

#if PXG_WGSL
PxgContactManagerInput pxgArenaLdContactManagerInput(uint w)
{
    PxgContactManagerInput d;
    d.shapeRef0 = pxgArenaU(w + 0u);
    d.shapeRef1 = pxgArenaU(w + 4u);
    d.transformCacheRef0 = pxgArenaU(w + 8u);
    d.transformCacheRef1 = pxgArenaU(w + 12u);
    return d;
}

uint pxgCvxVertsBytesWgsl(uint hullDesc) { return 16u * pxgCvxGetNbVerts(hullDesc); }
uint pxgCvxPolygonsBytesWgsl(uint hullDesc) { return 16u * pxgCvxGetNbPolygons(hullDesc); }

uint pxgCvxGetVerticesOffWgsl(uint convexPtrA) { return convexPtrA + 48u; }
uint pxgCvxGetPlanesOffWgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + pxgCvxVertsBytesWgsl(hullDesc);
}
uint pxgCvxGetPolyDescsOffWgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + pxgCvxVertsBytesWgsl(hullDesc) + pxgCvxPolygonsBytesWgsl(hullDesc);
}
uint pxgCvxGetVerticesByEdges16OffWgsl(uint convexPtrA, uint hullDesc)
{
    return convexPtrA + 48u + pxgCvxVertsBytesWgsl(hullDesc) + 20u * pxgCvxGetNbPolygons(hullDesc);
}
uint pxgCvxGetFacesByEdges8OffWgsl(uint convexPtrA, uint hullDesc)
{
    return pxgCvxGetVerticesByEdges16OffWgsl(convexPtrA, hullDesc) + 4u * pxgCvxGetNbEdges(hullDesc);
}
uint pxgCvxGetVertexData8OffWgsl(uint convexPtrA, uint hullDesc)
{
    return pxgCvxGetVerticesByEdges16OffWgsl(convexPtrA, hullDesc) +
        6u * pxgCvxGetNbEdges(hullDesc) + 3u * pxgCvxGetNbVerts(hullDesc);
}

struct PxgConvexScratchWgsl
{
    uint convexPtrA;
    uint nbEdgesNbHullVerticesNbPolygons;
    PxgVec3 convexScale;
    PxgQuat convexScaleRot;
    PxgVec3 convexCenterOfMass;
    float contactDist;
    float restDist;
    PxgVec3 triangleLocNormal;
    PxgVec3 triLocVerts[3];
    uint triAdjTrisIdx[3];
    PxgVec3 convexPlaneN[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    float convexPlaneD[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgVec3 convexScaledVerts[PXG_CONVEX_MAX_VERTICES_POLYGONS];
};

struct PxgConvexMeshScratchWgsl
{
    PxgConvexScratchWgsl convex;
    PxgTransform trimeshToConvexTransform;
    uint trimeshVerts;
    uint trimeshTriIndices;
    uint trimeshFaceRemap;
};

groupshared PxgConvexMeshScratchWgsl pxgCvxTriScratchWgsl;
groupshared float pxgCvxTriContactsWgsl[4u * PXG_NUM_TMP_CONTACTS_PER_PAIR];

struct PxgMidphasePtrsWgsl
{
    uint ni;
    uint contacts;
    uint maxDepth;
    uint interm;
    uint orderedInterm;
    uint secondPassPairs;
    uint pairsGPU;
};

groupshared PxgMidphasePtrsWgsl pxgCvxTriMidphasePtrsWgsl;

PxgMidphasePtrsWgsl pxgMidphaseAllocatePtrsWgsl(uint stackPtr, uint numpairsAfterMPUnpadded,
    uint numPaddedPairsAfterMP)
{
    const uint numPairsAfterMP = (numpairsAfterMPUnpadded + 3u) & (~3u);
    uint cur = stackPtr;
    PxgMidphasePtrsWgsl p;
    p.pairsGPU = cur; cur += numPairsAfterMP * 16u;
    p.ni = cur; cur += numPairsAfterMP * 16u;
    p.contacts = cur; cur += numPairsAfterMP * 4u;
    p.orderedInterm = cur; cur += numPaddedPairsAfterMP * 4u;
    p.maxDepth = cur; cur += numPairsAfterMP * 4u;
    p.interm = cur; cur += numPairsAfterMP * 4u;
    p.secondPassPairs = cur;
    return p;
}

bool pxgSatConvexFaceNormalsWgsl(inout uint feature, inout PxgVec3 faceNormal, inout float separation)
{
    float _separation = -PXG_MAX_REAL;
    uint _feature = 0u;
    PxgVec3 _faceNormal = faceNormal;

    const uint convexPtrA = pxgCvxTriScratchWgsl.convex.convexPtrA;
    const uint hullDesc = pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);
    const uint polyDescsOff = pxgCvxGetPolyDescsOffWgsl(convexPtrA, hullDesc);
    const uint planesOff = pxgCvxGetPlanesOffWgsl(convexPtrA, hullDesc);

    const float contactDist = pxgCvxTriScratchWgsl.convex.contactDist;
    const PxgVec3 triV0 = pxgCvxTriScratchWgsl.convex.triLocVerts[0];
    const PxgVec3 triV1 = pxgCvxTriScratchWgsl.convex.triLocVerts[1];
    const PxgVec3 triV2 = pxgCvxTriScratchWgsl.convex.triLocVerts[2];
    const PxgVec3 convexScale = pxgCvxTriScratchWgsl.convex.convexScale;
    const PxgQuat convexScaleRot = pxgCvxTriScratchWgsl.convex.convexScaleRot;

    bool disjoint = false;
    const uint lane = pxgLaneIndex();

    for (uint i = lane; i < nbPolygons0; i += PXG_WARP_SIZE)
    {
        const uint polygonData = pxgArenaU(polyDescsOff + i * 4u);
        const float4 polygonf4 = pxgArenaLdFloat4(planesOff + i * 16u);
        const PxgVec3 minVertConv =
            pxgCvxTriScratchWgsl.convex.convexScaledVerts[pxgCvxGetMinIndex(polygonData)];

        const float planeDist = polygonf4.w;
        const PxgVec3 vertexSpacePlaneNormal = pxgVec3(polygonf4.x, polygonf4.y, polygonf4.z);
        const PxgVec3 rawPlaneNormal =
            pxgVertex2ShapeNormalVector(vertexSpacePlaneNormal, convexScale, convexScaleRot);
        const float invMagnitude = 1.0f / pxgMagnitude(rawPlaneNormal);
        const PxgVec3 shapeSpacePlaneNormal = rawPlaneNormal * invMagnitude;

        const float min0 = pxgDot(shapeSpacePlaneNormal, minVertConv);
        const float max0 = -planeDist * invMagnitude;

        const float d0 = pxgDot(triV0, shapeSpacePlaneNormal);
        const float d1 = pxgDot(triV1, shapeSpacePlaneNormal);
        const float d2 = pxgDot(triV2, shapeSpacePlaneNormal);

        const float max1 = max(d0, max(d1, d2));
        const float min1 = min(d0, min(d1, d2));

        if ((min1 > max0 + contactDist) || (min0 > max1 + contactDist))
        {
            disjoint = true;
            break;
        }

        pxgCvxTriScratchWgsl.convex.convexPlaneN[i] = shapeSpacePlaneNormal;
        pxgCvxTriScratchWgsl.convex.convexPlaneD[i] = -max0;

        const float tempSeparation = min1 - max0;
        if (_separation < tempSeparation)
        {
            _separation = tempSeparation;
            _feature = i;
            _faceNormal = shapeSpacePlaneNormal;
        }
    }

    if (pxgAny(disjoint))
        return false;

    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);
    _feature = pxgShfl(_feature, winnerLane);

    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);
        faceNormal = _faceNormal;
        separation = _separation;
        feature = _feature;
    }

    return true;
}

bool pxgSatTriangleNormalWgsl(inout uint feature, inout PxgVec3 faceNormal, inout float separation)
{
    const uint hullDesc = pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbConvexVertices = pxgCvxGetNbVerts(hullDesc);

    const PxgVec3 n0 = pxgCvxTriScratchWgsl.convex.triangleLocNormal;
    const float triProj = pxgDot(n0, pxgCvxTriScratchWgsl.convex.triLocVerts[0]);

    float min1 = PXG_MAX_REAL;
    float max1 = -PXG_MAX_REAL;

    for (uint i = pxgLaneIndex(); i < nbConvexVertices; i += PXG_WARP_SIZE)
    {
        const float dist = pxgDot(pxgCvxTriScratchWgsl.convex.convexScaledVerts[i], n0);
        max1 = max(dist, max1);
        min1 = min(dist, min1);
    }

    min1 = pxgWarpReductionMin(min1);
    max1 = pxgWarpReductionMax(max1);

    const float contactDist = pxgCvxTriScratchWgsl.convex.contactDist;
    if ((min1 > triProj + contactDist) || (triProj > max1 + contactDist))
        return false;

    const float _separation = min1 - triProj;
    if (separation < _separation)
    {
        faceNormal = -n0;
        separation = _separation;
        feature = PXG_TRI_FEATURE_IDX;
    }

    return true;
}

void pxgSupportConvexWgsl(uint nbVerts, PxgVec3 dir, out float minVal, out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;
    for (uint i = 0u; i < nbVerts; ++i)
    {
        const float d = pxgDot(pxgCvxTriScratchWgsl.convex.convexScaledVerts[i], dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

void pxgSupportTriangleWgsl(PxgVec3 dir, out float minVal, out float maxVal)
{
    minVal = PXG_MAX_REAL;
    maxVal = -PXG_MAX_REAL;
    for (uint i = 0u; i < 3u; ++i)
    {
        const float d = pxgDot(pxgCvxTriScratchWgsl.convex.triLocVerts[i], dir);
        minVal = min(d, minVal);
        maxVal = max(d, maxVal);
    }
}

bool pxgSatEdgeCrossDirection2Wgsl(inout uint feature, inout PxgVec3 faceNormal, inout float separation)
{
    PxgVec3 _faceNormal = faceNormal;
    float _separation = separation;

    const uint convexPtrA = pxgCvxTriScratchWgsl.convex.convexPtrA;
    const uint hullDesc = pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint numConvexEdges = pxgCvxGetNbEdges(hullDesc);
    const uint numVertices = pxgCvxGetNbVerts(hullDesc);

    const uint verticesByEdges16Off = pxgCvxGetVerticesByEdges16OffWgsl(convexPtrA, hullDesc);
    const uint facesByEdges8Off = pxgCvxGetFacesByEdges8OffWgsl(convexPtrA, hullDesc);

    const PxgVec3 shapeNormal = pxgCvxTriScratchWgsl.convex.triangleLocNormal;
    const float contactDist = pxgCvxTriScratchWgsl.convex.contactDist;

    bool isPassed = true;
    const uint lane = pxgLaneIndex();
    for (uint it = 0u; it < numConvexEdges * 3u; it += PXG_WARP_SIZE)
    {
        const uint index = it + lane;
        if (index < numConvexEdges * 3u)
        {
            const uint vStartIndex = index % 3u;
            if (pxgIsActiveEdge(pxgCvxTriScratchWgsl.convex.triAdjTrisIdx[vStartIndex]))
            {
                const uint vEndIndex = (vStartIndex + 1u) % 3u;
                const uint convexEdgeIdx = index / 3u;

                const uint vIndices = pxgArenaU(verticesByEdges16Off + 4u * convexEdgeIdx);
                const uint v0idx1 = vIndices & 0xffffu;
                const uint v1idx1 = vIndices >> 16u;

                const uint f10 = pxgArenaLdU8(facesByEdges8Off + 2u * convexEdgeIdx);
                const uint f11 = pxgArenaLdU8(facesByEdges8Off + 2u * convexEdgeIdx + 1u);

                if (pxgDot(shapeNormal, pxgCvxTriScratchWgsl.convex.convexPlaneN[f10]) < 0.0f ||
                    pxgDot(shapeNormal, pxgCvxTriScratchWgsl.convex.convexPlaneN[f11]) < 0.0f)
                {
                    const PxgVec3 convexEdge =
                        pxgCvxTriScratchWgsl.convex.convexScaledVerts[v0idx1] -
                        pxgCvxTriScratchWgsl.convex.convexScaledVerts[v1idx1];
                    const PxgVec3 triEdge =
                        pxgCvxTriScratchWgsl.convex.triLocVerts[vEndIndex] -
                        pxgCvxTriScratchWgsl.convex.triLocVerts[vStartIndex];
                    const PxgVec3 v = pxgCross(convexEdge, triEdge);

                    if (pxgMagnitudeSquared(v) > 1e-10f)
                    {
                        const PxgVec3 shapeSpaceV = pxgNormalized(v);
                        float minTri, maxTri;
                        float minConv, maxConv;
                        pxgSupportTriangleWgsl(shapeSpaceV, minTri, maxTri);
                        pxgSupportConvexWgsl(numVertices, shapeSpaceV, minConv, maxConv);

                        const float tempOverlap0 = minTri - maxConv;
                        const float tempOverlap1 = minConv - maxTri;

                        if (minConv > (maxTri + contactDist) || minTri > (maxConv + contactDist))
                        {
                            isPassed = false;
                        }
                        else
                        {
                            if (_separation < tempOverlap0)
                            {
                                _separation = tempOverlap0;
                                _faceNormal = shapeSpaceV;
                            }
                            if (_separation < tempOverlap1)
                            {
                                _separation = tempOverlap1;
                                _faceNormal = -shapeSpaceV;
                            }
                        }
                    }
                }
            }
        }

        if (pxgAny(!isPassed))
            return false;
    }

    uint winnerLane;
    _separation = pxgCvxWarpMaxLane(_separation, winnerLane);
    if (separation < _separation)
    {
        _faceNormal = pxgCvxShuffleVec3(_faceNormal, winnerLane);
        faceNormal = _faceNormal;
        separation = _separation;
        feature = PXG_EDGE_FEATURE_IDX;
    }

    return true;
}

bool pxgConvexMeshSATWgsl(bool doEdgeEdge, inout uint featureIndex, inout float separation,
    inout PxgVec3 minNormal)
{
    bool passedSAT = pxgSatConvexFaceNormalsWgsl(featureIndex, minNormal, separation);
    GroupMemoryBarrierWithGroupSync();
    if (!passedSAT)
        return false;

    passedSAT = pxgSatTriangleNormalWgsl(featureIndex, minNormal, separation);
    if (!passedSAT)
        return false;

    if (doEdgeEdge)
    {
        passedSAT = pxgSatEdgeCrossDirection2Wgsl(featureIndex, minNormal, separation);
        if (!passedSAT)
            return false;
    }

    return true;
}

void pxgAddContactsWgsl(int flags, PxgVec3 pos, float sep, float maxSep, inout int nbContacts)
{
    flags &= int(pxgBallot(!(sep > maxSep)));
    const uint lane = pxgLaneIndex();
    const int index = int(pxgWarpScanExclusiveMask(uint(flags), lane)) + nbContacts;
    const bool add = (flags & (1 << int(lane))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR);
    if (add)
    {
        pxgCvxTriContactsWgsl[4 * index + 0] = pos.x;
        pxgCvxTriContactsWgsl[4 * index + 1] = pos.y;
        pxgCvxTriContactsWgsl[4 * index + 2] = pos.z;
        pxgCvxTriContactsWgsl[4 * index + 3] = sep;
    }
    nbContacts += int(countbits(pxgBallot(add)));
}

int pxgPolyClipWgsl(PxgCvxPlane plane0, PxgVec3 v0, uint nbVerts0, PxgCvxPlane plane1, PxgVec3 v1,
    PxgVec3 axis, float maxSep, uint triEdgeMask, uint initContacts)
{
    const uint tI = pxgLaneIndex();
    const float dnom0 = pxgDot(plane1.n, axis);
    const float dnom1 = pxgDot(plane0.n, axis);
    const float t0 = pxgCvxPlaneDistance(plane1, v0);
    const float t1 = pxgCvxPlaneDistance(plane0, v1);

    const float s0 = ((t0 > maxSep) || (dnom0 == 0.0f)) ? PXG_MAX_REAL : -t0 / dnom0;
    const float s1 = ((t1 > maxSep) || (dnom1 == 0.0f)) ? PXG_MAX_REAL : t1 / dnom1;

    int in0 = 0, out0 = 0;
    int in1 = 0, out1 = 0;
    int nbContacts = int(initContacts);

    const PxgVec3 e0 = pxgCvxShuffleVec3(v0, tI + 1u == nbVerts0 ? 0u : tI + 1u) - v0;
    const PxgVec3 e0planeN = pxgCross(e0, axis);
    const float e0planeD = pxgDot(e0planeN, v0);

    for (int j = 0, bj = 1; j < 3; j++, bj <<= 1)
    {
        const float t = pxgCvxShuffleDot(v1, uint(j), e0planeN) - e0planeD;
        in1 |= (t < 0.0f ? bj : 0);
        out1 |= (t > 0.0f ? bj : 0);
    }

    if (tI >= nbVerts0)
        in1 = out1 = 0;

    int b = ~out1 & int(pxgShflXor(uint(~out1), 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    pxgAddContactsWgsl(b & 7, v1 - s1 * axis, s1, maxSep, nbContacts);

    if (!pxgAny(out1 != 0))
        return nbContacts;

    in1 |= in1 << 3;
    out1 |= out1 << 3;
    const int e1cross = ((in1 & (out1 >> 1)) | ((in1 >> 1) & out1)) & 7;

    const PxgVec3 e1 = pxgCvxShuffleVec3(v1, tI + 1u == 3u ? 0u : tI + 1u) - v1;
    const PxgVec3 e1planeN = pxgCross(axis, e1);
    const float e1planeD = pxgDot(e1planeN, v1);

    for (int j = 0; j < int(nbVerts0); j++)
    {
        const float t = pxgCvxShuffleDot(v0, uint(j), e1planeN) - e1planeD;
        const int inBits = int(pxgBallot(t < 0.0f));
        const int outBits = int(pxgBallot(t > 0.0f));
        if (j == int(tI))
        {
            in0 = inBits;
            out0 = outBits;
        }
    }

    in0 &= (1 << 3) - 1;
    out0 &= (1 << 3) - 1;
    pxgAddContactsWgsl(int(pxgBallot(out0 == 0)) & ((1 << int(nbVerts0)) - 1), v0, s0, maxSep,
        nbContacts);

    if (!pxgAny(out0 != 0))
        return nbContacts;

    const int in0p = int(pxgShfl(uint(in0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    const int out0p = int(pxgShfl(uint(out0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    const int e0cross = (in0 & out0p) | (in0p & out0);

    const int c = e0cross & e1cross;
    int a = c | int(pxgShflXor(uint(c), 16u));
    a |= int(pxgShflXor(uint(a), 8u));
    a |= int(pxgShflXor(uint(a), 4u));
    a |= int(pxgShflXor(uint(a), 2u));
    a |= int(pxgShflXor(uint(a), 1u));

    for (; a != 0; a &= (a - 1))
    {
        const int index = int(firstbitlow(uint(a)));
        const PxgVec3 m = pxgCvxShuffleVec3(e1planeN, uint(index));
        const float denom = pxgDot(m, e0);
        const PxgVec3 triVert0 = pxgCvxShuffleVec3(v1, uint(index));
        const float lambda = pxgDot(triVert0 - v0, m) / denom;
        const PxgVec3 p = v0 + lambda * e0;
        const float t = -pxgDot(p - triVert0, plane1.n);
        const float sep = (denom == 0.0f || dnom0 == 0.0f) ? PXG_MAX_REAL : t / dnom0;
        const uint lowestBit = uint(a) & (~uint(a) + 1u);
        pxgAddContactsWgsl(int(pxgBallot((uint(c) & lowestBit) != 0u)), p, sep, maxSep, nbContacts);
    }

    return nbContacts;
}

bool pxgDelayGenerateContactWgsl(PxgVec3 minNormal, uint featureIndex)
{
    if (featureIndex != PXG_EDGE_FEATURE_IDX && featureIndex != PXG_TRI_FEATURE_IDX)
    {
        const PxgVec3 triLocNormal = -pxgCvxTriScratchWgsl.convex.triangleLocNormal;
        const float cosTheta = pxgDot(minNormal, triLocNormal);
        return cosTheta < 0.707106781f;
    }
    return false;
}

uint pxgSelectPolygonFeatureIndexWgsl(PxgVec3 minNormal, uint featureIndex, inout uint polyIndex2)
{
    uint polyFaceIndex = featureIndex;
    if (featureIndex == PXG_TRI_FEATURE_IDX || featureIndex == PXG_EDGE_FEATURE_IDX)
    {
        const uint convexPtrA = pxgCvxTriScratchWgsl.convex.convexPtrA;
        const uint hullDesc = pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons;
        const uint nbPolygons0 = pxgCvxGetNbPolygons(hullDesc);
        const uint lane = pxgLaneIndex();

        float minProj = -PXG_MAX_REAL;
        uint bestConvexFaceIndex = 0u;
        for (uint i = lane; i < nbPolygons0; i += PXG_WARP_SIZE)
        {
            const float proj = pxgDot(minNormal, pxgCvxTriScratchWgsl.convex.convexPlaneN[i]);
            if (minProj < proj)
            {
                minProj = proj;
                bestConvexFaceIndex = i;
            }
        }

        uint winnerLane;
        minProj = pxgCvxWarpMaxLane(minProj, winnerLane);
        polyFaceIndex = pxgShfl(bestConvexFaceIndex, winnerLane);

        const uint nbEdges = pxgCvxGetNbEdges(hullDesc);
        uint closestEdge = 0xffffffffu;
        float maxDpSq = minProj * minProj;
        float maxDpSq2 = -10.0f;

        const uint facesByEdges8Off = pxgCvxGetFacesByEdges8OffWgsl(convexPtrA, hullDesc);
        for (uint i = lane; i < nbEdges; i += PXG_WARP_SIZE)
        {
            const uint f0 = pxgArenaLdU8(facesByEdges8Off + i * 2u);
            const uint f1 = pxgArenaLdU8(facesByEdges8Off + i * 2u + 1u);

            const PxgVec3 edgeN =
                pxgCvxTriScratchWgsl.convex.convexPlaneN[f0] +
                pxgCvxTriScratchWgsl.convex.convexPlaneN[f1];
            const float enMagSq = pxgDot(edgeN, edgeN);
            const float dp = pxgDot(edgeN, minNormal);
            const float sqDp = dp * dp;

            if ((f0 == polyFaceIndex || f1 == polyFaceIndex) && (sqDp > maxDpSq2))
            {
                maxDpSq2 = sqDp;
                polyIndex2 = f0 == polyFaceIndex ? f1 : f0;
            }

            if (dp > 0.0f && sqDp > (maxDpSq * enMagSq))
            {
                maxDpSq = sqDp / enMagSq;
                closestEdge = i;
            }
        }

        maxDpSq = pxgCvxWarpMaxLane(maxDpSq, winnerLane);
        closestEdge = pxgShfl(closestEdge, winnerLane);

        if (closestEdge != 0xffffffffu)
        {
            const uint f0 = pxgArenaLdU8(facesByEdges8Off + closestEdge * 2u);
            const uint f1 = pxgArenaLdU8(facesByEdges8Off + closestEdge * 2u + 1u);
            const float dp0 = pxgDot(pxgCvxTriScratchWgsl.convex.convexPlaneN[f0], minNormal);
            const float dp1 = pxgDot(pxgCvxTriScratchWgsl.convex.convexPlaneN[f1], minNormal);

            if (dp0 > dp1)
            {
                polyFaceIndex = f0;
                polyIndex2 = f1;
            }
            else
            {
                polyFaceIndex = f1;
                polyIndex2 = f0;
            }
        }
        else
        {
            maxDpSq2 = pxgCvxWarpMaxLane(maxDpSq2, winnerLane);
            polyIndex2 = pxgShfl(polyIndex2, winnerLane);
        }
    }
    return polyFaceIndex;
}
#endif

// midphaseAllocate.cuh

PxgMidphasePtrs pxgMidphaseAllocatePtrs(uint8_t* stackPtr, uint numpairsAfterMPUnpadded,
    uint numPaddedPairsAfterMP)
{
    // Pad up to a multiple of 4 so the addresses stay 16-byte aligned.
    const uint numPairsAfterMP = (numpairsAfterMPUnpadded + 3u) & (~3u);

    uint8_t* newGpuIntermStackPtr = stackPtr;

    PxgMidphasePtrs p;

    // The pairs already exist (written by the midphase kernel), so this
    // allocation only makes sure everything else lands behind them.
    p.pairsGPU = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPairsAfterMP * 16u;

    p.ni = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPairsAfterMP * 16u;

    p.contacts = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPairsAfterMP * 4u;

    p.orderedInterm = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPaddedPairsAfterMP * 4u;

    p.maxDepth = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPairsAfterMP * 4u;

    p.interm = uint64_t(newGpuIntermStackPtr);
    newGpuIntermStackPtr = newGpuIntermStackPtr + numPairsAfterMP * 4u;

    p.secondPassPairs = uint64_t(newGpuIntermStackPtr);
    return p;
}

// PxQuat::getBasisVector0
PxgVec3 pxgQuatGetBasisVector0(PxgQuat q)
{
    const float x2 = q.x * 2.0f;
    const float w2 = q.w * 2.0f;
    return pxgVec3((q.w * w2) - 1.0f + q.x * x2, (q.z * w2) + q.y * x2, (-q.y * w2) + q.z * x2);
}

// ---------------------------------------------------------------------------
// distanceSegmentSegment.cuh is already ported by pxg_np_sphere.slang.

// ---------------------------------------------------------------------------
// sphereTriangle.cuh

bool pxgIsEdgeNonconvex(uint adjEdgeIndex)
{
    return (adjEdgeIndex != PXG_BOUNDARY) && (adjEdgeIndex & PXG_NONCONVEX_FLAG) != 0u;
}

float pxgDistancePointTriangleSquared(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, uint4 adjIdxs,
    out PxgVec3 closestP, out bool generateContact, out bool faceContact, out uint mask)
{
    faceContact = false;
    mask = 0u;

    // Check if P is in the vertex region outside A.
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ap = p - a;
    const float d1 = pxgDot(ab, ap);
    const float d2 = pxgDot(ac, ap);
    if (d1 < 0.0f && d2 < 0.0f)
    {
        mask = PXG_CTID_eV0;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.x) || !pxgIsEdgeNonconvex(adjIdxs.z);
        closestP = a;
        return pxgMagnitudeSquared(ap); // Barycentric coords 1,0,0
    }

    // Check if P is in the vertex region outside B.
    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 > 0.0f && d4 < d3)
    {
        mask = PXG_CTID_eV1;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.x) || !pxgIsEdgeNonconvex(adjIdxs.y);
        closestP = b;
        return pxgMagnitudeSquared(bp); // Barycentric coords 0,1,0
    }

    // Check if P is in the vertex region outside C.
    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 > 0.0f && d5 < d6)
    {
        mask = PXG_CTID_eV2;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.y) || !pxgIsEdgeNonconvex(adjIdxs.z);
        closestP = c;
        return pxgMagnitudeSquared(cp); // Barycentric coords 0,0,1
    }

    const float vc = d1 * d4 - d3 * d2;
    const float vb = d5 * d2 - d1 * d6;
    const float va = d3 * d6 - d5 * d4;

    const float edgeTol = (va + vb + vc) * 1e-5f;

    // Check if P is in the edge region of AB: return the projection of P onto AB.
    if (vc < 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        mask = PXG_CTID_eE01;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.x) || vc > -edgeTol;
        const float v = d1 / (d1 - d3);
        closestP = a + v * ab; // barycentric coords (1-v, v, 0)
        return pxgMagnitudeSquared(closestP - p);
    }

    // Check if P is in the edge region of AC.
    if (vb < 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        mask = PXG_CTID_eE02;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.z) || vb > -edgeTol;
        const float w = d2 / (d2 - d6);
        closestP = a + w * ac; // barycentric coords (1-w, 0, w)
        return pxgMagnitudeSquared(closestP - p);
    }

    // Check if P is in the edge region of BC.
    if (va < 0.0f && d4 >= d3 && d5 >= d6)
    {
        mask = PXG_CTID_eE12;
        generateContact = !pxgIsEdgeNonconvex(adjIdxs.y) || va > -edgeTol;
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        closestP = b + w * (c - b); // barycentric coords (0, 1-w, w)
        return pxgMagnitudeSquared(closestP - p);
    }

    generateContact = true;
    faceContact = true;

    // P is inside the face region: compute Q through its barycentric coords.
    closestP = a + (ab * vb + ac * vc) / (va + vb + vc);
    return pxgMagnitudeSquared(closestP - p);
}

// ---------------------------------------------------------------------------
// capsuleTriangle.cuh

static const uint PXG_ETD_CONVEX_EDGE_01 = 1u << 3;
static const uint PXG_ETD_CONVEX_EDGE_12 = 1u << 4;
static const uint PXG_ETD_CONVEX_EDGE_20 = 1u << 5;

bool pxgSelectNormal(float u, float v, uint triFlags)
{
    const float zero = 1e-6f;
    const float one = 0.999999f;

    if (zero > u)
    {
        if (zero > v)
        {
            // Vertex 0
            if ((triFlags & (PXG_ETD_CONVEX_EDGE_01 | PXG_ETD_CONVEX_EDGE_20)) == 0u)
                return true;
        }
        else if (v > one)
        {
            // Vertex 2
            if ((triFlags & (PXG_ETD_CONVEX_EDGE_12 | PXG_ETD_CONVEX_EDGE_20)) == 0u)
                return true;
        }
        else
        {
            // Edge 0-2
            if ((triFlags & PXG_ETD_CONVEX_EDGE_20) == 0u)
                return true;
        }
    }
    else if (u > one)
    {
        if (zero > v)
        {
            // Vertex 1
            if ((triFlags & (PXG_ETD_CONVEX_EDGE_01 | PXG_ETD_CONVEX_EDGE_12)) == 0u)
                return true;
        }
    }
    else
    {
        if (zero > v)
        {
            // Edge 0-1
            if ((triFlags & PXG_ETD_CONVEX_EDGE_01) == 0u)
                return true;
        }
        else
        {
            const float threshold = 0.9999f;
            const float temp = u + v;
            if (temp >= threshold)
            {
                // Edge 1-2
                if ((triFlags & PXG_ETD_CONVEX_EDGE_12) == 0u)
                    return true;
            }
            else
            {
                // Face
                return true;
            }
        }
    }
    return false;
}

bool pxgIsValidTriangleBarycentricCoord(float v, float w)
{
    const float eps = 1e-6f;
    const float zero = -eps;
    const float one = 1.0f + eps;

    return (v >= zero && v <= one) && (w >= zero && w <= one) && ((v + w) <= one);
}

// t is the barycentric coordinate of the segment; u/v are the barycentric
// coordinates of the triangle.
float pxgDistanceSegmentTriangleSquared(PxgVec3 p, PxgVec3 q, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    out float t, out float u, out float v)
{
    const PxgVec3 pq = q - p;
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 bc = c - b;
    const PxgVec3 ap = p - a;
    const PxgVec3 aq = q - a;

    // Used to calculate the barycentric coordinate.
    const float d00 = pxgDot(ab, ab);
    const float d01 = pxgDot(ab, ac);
    const float d11 = pxgDot(ac, ac);
    const float tDenom = d00 * d11 - d01 * d01;

    const float bdenom = tDenom > 0.0f ? 1.0f / tDenom : PXG_MAX_REAL;

    const PxgVec3 n = pxgNormalized(pxgCross(ab, ac));

    // Closest point of p to the triangle plane abc.
    const float dist3 = pxgDot(ap, n);
    const float sqDist3 = dist3 * dist3;

    // Closest point of q to the triangle plane abc.
    const float dist4 = pxgDot(aq, n);
    const float sqDist4 = dist4 * dist4;

    const float dMul = dist3 * dist4;

    // Intersect with the plane.
    if (dMul <= 0.0f)
    {
        const float nom = -pxgDot(n, ap);
        const float denom = 1.0f / pxgDot(n, pq);
        const float t0 = nom * denom;
        const PxgVec3 ip = p + pq * t0;
        const PxgVec3 v2 = ip - a;
        const float d20 = pxgDot(v2, ab);
        const float d21 = pxgDot(v2, ac);
        const float v00 = (d11 * d20 - d01 * d21) * bdenom;
        const float w00 = (d00 * d21 - d01 * d20) * bdenom;
        if (pxgIsValidTriangleBarycentricCoord(v00, w00))
        {
            t = t0;
            u = v00;
            v = w00;
            return 0.0f;
        }
    }

    const PxgVec3 closestP31 = p - n * dist3;

    // Barycentric coordinate of the projection of p.
    const PxgVec3 pV20 = closestP31 - a;
    const float pD20 = pxgDot(pV20, ab);
    const float pD21 = pxgDot(pV20, ac);
    const float v0 = (d11 * pD20 - d01 * pD21) * bdenom;
    const float w0 = (d00 * pD21 - d01 * pD20) * bdenom;

    // Check whether closestP3 is inside the triangle.
    const bool con0 = pxgIsValidTriangleBarycentricCoord(v0, w0);

    const PxgVec3 closestP41 = q - n * dist4;

    // Barycentric coordinate of the projection of q.
    const PxgVec3 qV20 = closestP41 - a;
    const float qD20 = pxgDot(qV20, ab);
    const float qD21 = pxgDot(qV20, ac);
    const float v1 = (d11 * qD20 - d01 * qD21) * bdenom;
    const float w1 = (d00 * qD21 - d01 * qD20) * bdenom;

    const bool con1 = pxgIsValidTriangleBarycentricCoord(v1, w1);

    if (con0 && con1)
    {
        // Both projection points are interior.
        if (sqDist4 > sqDist3)
        {
            t = 0.0f;
            u = v0;
            v = w0;

            return sqDist3;
        }
        else
        {
            t = 1.0f;
            u = v1;
            v = w1;

            return sqDist4;
        }
    }
    else
    {
        float t00, t01, t02;
        float t10, t11, t12;

        pxgDistanceSegmentSegmentSquared(p, pq, a, ab, t00, t10);
        pxgDistanceSegmentSegmentSquared(p, pq, b, bc, t01, t11);
        pxgDistanceSegmentSegmentSquared(p, pq, a, ac, t02, t12);

        const PxgVec3 closestP00 = p + pq * t00;
        const PxgVec3 closestP01 = a + ab * t10;
        PxgVec3 tempV = closestP00 - closestP01;
        const float sqDist0 = pxgDot(tempV, tempV);

        const PxgVec3 closestP10 = p + pq * t01;
        const PxgVec3 closestP11 = b + bc * t11;
        tempV = closestP10 - closestP11;
        const float sqDist1 = pxgDot(tempV, tempV);

        const PxgVec3 closestP20 = p + pq * t02;
        const PxgVec3 closestP21 = a + ac * t12;
        tempV = closestP20 - closestP21;
        const float sqDist2 = pxgDot(tempV, tempV);

        // edge ab
        const float u10 = t10;
        const float v10 = 0.0f;

        // edge bc
        const float u11 = 1.0f - t11;
        const float v11 = t11;

        // edge ac
        const float u12 = 0.0f;
        const float v12 = t12;

        float sqDistPE;
        float uEdge, vEdge, tSeg;
        if (sqDist1 > sqDist0 && sqDist2 > sqDist0)
        {
            // edge ab
            sqDistPE = sqDist0;
            uEdge = u10;
            vEdge = v10;
            tSeg = t00;
        }
        else if (sqDist2 > sqDist1)
        {
            // edge bc
            sqDistPE = sqDist1;
            uEdge = u11;
            vEdge = v11;
            tSeg = t01;
        }
        else
        {
            // edge ac
            sqDistPE = sqDist2;
            uEdge = u12;
            vEdge = v12;
            tSeg = t02;
        }

        if (con0)
        {
            // p's projection point is an interior point.
            if (sqDistPE > sqDist3)
            {
                t = 0.0f;
                u = v0;
                v = w0;
                return sqDist3;
            }
            else
            {
                t = tSeg;
                u = uEdge;
                v = vEdge;
                return sqDistPE;
            }
        }
        else if (con1)
        {
            // q's projection point is an interior point.
            if (sqDistPE > sqDist4)
            {
                t = 1.0f;
                u = v1;
                v = w1;
                return sqDist4;
            }
            else
            {
                t = tSeg;
                u = uEdge;
                v = vEdge;
                return sqDistPE;
            }
        }
        else
        {
            t = tSeg;
            u = uEdge;
            v = vEdge;
            return sqDistPE;
        }
    }
}

uint pxgGenerateContacts(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 planeNormal, PxgVec3 normal,
    PxgVec3 p, PxgVec3 q, float inflatedRadius, out PxgVec3 outContacts[2], out float outPen[2])
{
    outContacts[0] = pxgVec3(0.0f, 0.0f, 0.0f);
    outContacts[1] = pxgVec3(0.0f, 0.0f, 0.0f);
    outPen[0] = 0.0f;
    outPen[1] = 0.0f;

    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ap = p - a;
    const PxgVec3 aq = q - a;

    // Used to calculate the barycentric coordinate.
    const float d00 = pxgDot(ab, ab);
    const float d01 = pxgDot(ab, ac);
    const float d11 = pxgDot(ac, ac);
    const float tdenom = (d00 * d11 - d01 * d01);
    const float bdenom = (tdenom > 0.0f) ? (1.0f / tdenom) : PXG_MAX_REAL;

    // Intersection point of p with the triangle plane abc.
    const float inomp = pxgDot(planeNormal, -ap);
    const float ideom = pxgDot(planeNormal, normal);

    const float ipt = ideom > 0.0f ? -(inomp / ideom) : PXG_MAX_REAL;

    const PxgVec3 closestP31 = p - normal * ipt;

    // Barycentric coordinate of the projection of p.
    const PxgVec3 pV20 = closestP31 - a;
    const float pD20 = pxgDot(pV20, ab);
    const float pD21 = pxgDot(pV20, ac);
    const float v0 = (d11 * pD20 - d01 * pD21) * bdenom;
    const float w0 = (d00 * pD21 - d01 * pD20) * bdenom;

    // Check whether closestP3 is inside the triangle.
    const bool con0 = pxgIsValidTriangleBarycentricCoord(v0, w0);

    uint numContacts = 0u;

    if (con0 && (inflatedRadius > ipt))
    {
        outContacts[numContacts] = p;
        outPen[numContacts] = ipt;
        numContacts++;
    }

    const float inomq = pxgDot(planeNormal, -aq);

    const float iqt = ideom > 0.0f ? -(inomq / ideom) : PXG_MAX_REAL;

    const PxgVec3 closestP41 = q - normal * iqt;

    // Barycentric coordinate of the projection of q.
    const PxgVec3 qV20 = closestP41 - a;
    const float qD20 = pxgDot(qV20, ab);
    const float qD21 = pxgDot(qV20, ac);
    const float v1 = (d11 * qD20 - d01 * qD21) * bdenom;
    const float w1 = (d00 * qD21 - d01 * qD20) * bdenom;

    const bool con1 = pxgIsValidTriangleBarycentricCoord(v1, w1);

    if (con1 && (inflatedRadius > iqt))
    {
        outContacts[numContacts] = q;
        outPen[numContacts] = iqt;
        numContacts++;
    }

    return numContacts;
}

void pxgGenerateEE(PxgVec3 p, PxgVec3 q, float sqInflatedRadius, PxgVec3 normal, PxgVec3 a, PxgVec3 b,
    inout PxgVec3 outContacts[2], inout float outPen[2], inout uint numContacts)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 n = pxgCross(ab, normal);
    const float d = pxgDot(n, a);
    const float np = pxgDot(n, p);
    const float nq = pxgDot(n, q);
    const float signP = np - d;
    const float signQ = nq - d;
    const float temp = signP * signQ;
    if (temp > 0.0f)
        return; // Both points on the same side of the plane: no intersection.

    // If the colliding edge (p3,p4) and the plane are parallel, no collision.
    const PxgVec3 pq = q - p;
    const float npq = pxgDot(n, pq);
    if (npq == 0.0f)
        return;

    // Intersection point on segment pq.
    const float segTValue = (d - np) / npq;
    const PxgVec3 localPointA = p + pq * segTValue;

    // A normal perpendicular to the ray localPointA + normal: 2D segment-segment
    // intersection.
    const PxgVec3 perNormal = pxgCross(normal, pq);
    const PxgVec3 ap = localPointA - a;
    const float nom = pxgDot(perNormal, ap);
    const float denom = pxgDot(perNormal, ab);

    const float tValue = nom / denom;
    if (tValue > 1.0f || tValue < 0.0f)
        return;

    const PxgVec3 v = ap - ab * tValue;
    const float sqDist = pxgDot(v, v);

    if (sqInflatedRadius > sqDist)
    {
        const float signedDist = pxgDot(v, normal);
        outContacts[numContacts] = localPointA;
        outPen[numContacts] = signedDist;
        numContacts++;
    }
}

void pxgGenerateEEContacts(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 normal, PxgVec3 p, PxgVec3 q,
    float sqInflatedRadius, inout PxgVec3 outContacts[2], inout float outPens[2],
    inout uint numContacts)
{
    if (numContacts < 2u)
        pxgGenerateEE(p, q, sqInflatedRadius, normal, a, b, outContacts, outPens, numContacts);
    if (numContacts < 2u)
        pxgGenerateEE(p, q, sqInflatedRadius, normal, b, c, outContacts, outPens, numContacts);
    if (numContacts < 2u)
        pxgGenerateEE(p, q, sqInflatedRadius, normal, a, c, outContacts, outPens, numContacts);
}

// ---------------------------------------------------------------------------
// convexMesh.cu

#if PXG_WGSL
void pxgGetShapeSpaceVertsWgsl(out PxgVec3 v0, out PxgVec3 v1, out PxgVec3 v2, PxgMeshScaling meshScale,
    uint triangleIdx, uint trimeshTriIndices, uint trimeshVerts)
{
    const uint4 triIndices = pxgArenaLdUint4(trimeshTriIndices + triangleIdx * 16u);
    const float4 triV0_f4 = pxgArenaLdFloat4(trimeshVerts + triIndices.x * 16u);
    const float4 triV1_f4 = pxgArenaLdFloat4(trimeshVerts + triIndices.y * 16u);
    const float4 triV2_f4 = pxgArenaLdFloat4(trimeshVerts + triIndices.z * 16u);
    PxgVec3 triV0 = pxgVec3(triV0_f4.x, triV0_f4.y, triV0_f4.z);
    PxgVec3 triV1 = pxgVec3(triV1_f4.x, triV1_f4.y, triV1_f4.z);
    PxgVec3 triV2 = pxgVec3(triV2_f4.x, triV2_f4.y, triV2_f4.z);
    pxgScalingGetShapeSpaceVert(meshScale, triV0, triV1, triV2, v0, v1, v2);
}

void pxgConvexTriangleContactGenWgsl(uint convexTriPairOffset, uint convexTriPairOffsetPadded,
    uint remapCpuTriangleIdx, uint triangleIdx, uint globalWarpIndex, uint nbSecondPassPairs,
    uint tempConvexTriContacts, uint tempContactSize, uint pTempContactIndex)
{
    const uint lane = pxgLaneIndex();

    float separation = -PXG_MAX_REAL;
    PxgVec3 minNormal = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    uint featureIndex = 0xffffffffu;

    const uint convexPtrA = pxgCvxTriScratchWgsl.convex.convexPtrA;
    const uint hullDesc = pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbVerts = pxgCvxGetNbVerts(hullDesc);
    const uint vertsOff = pxgCvxGetVerticesOffWgsl(convexPtrA);

    for (uint i = lane; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const float4 v = pxgArenaLdFloat4(vertsOff + i * 16u);
        pxgCvxTriScratchWgsl.convex.convexScaledVerts[i] = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z),
            pxgCvxTriScratchWgsl.convex.convexScale, pxgCvxTriScratchWgsl.convex.convexScaleRot);
    }

    GroupMemoryBarrierWithGroupSync();

    const bool isSATPassed =
        pxgConvexMeshSATWgsl(true, featureIndex, separation, minNormal);

    float maxSeparation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    bool delayContacts = false;

    GroupMemoryBarrierWithGroupSync();

    PxgVec3 verts0 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 verts1 = pxgVec3(0.0f, 0.0f, 0.0f);

    if (pxgWgUniformB(isSATPassed))
    {
        delayContacts = pxgDelayGenerateContactWgsl(minNormal, featureIndex);

        uint faceIndex2 = 0xffffffffu;
        const uint faceIndex1 = pxgSelectPolygonFeatureIndexWgsl(minNormal, featureIndex, faceIndex2);

        uint numContactsGenerated = 0u;
        const float orthoEps = 1e-6f;
        const PxgCvxPlane triPlane = pxgCvxPlaneFromPointNormal(
            pxgCvxTriScratchWgsl.convex.triLocVerts[0],
            pxgCvxTriScratchWgsl.convex.triangleLocNormal);

        if (lane < 3u)
            verts1 = pxgCvxTriScratchWgsl.convex.triLocVerts[lane];

        const uint vertexData8Off = pxgCvxGetVertexData8OffWgsl(convexPtrA, hullDesc);
        const uint polyDescsOff = pxgCvxGetPolyDescsOffWgsl(convexPtrA, hullDesc);
        const float contactDist = pxgCvxTriScratchWgsl.convex.contactDist;

        PxgCvxPlane plane0 = pxgCvxPlane(pxgCvxTriScratchWgsl.convex.convexPlaneN[faceIndex1],
            pxgCvxTriScratchWgsl.convex.convexPlaneD[faceIndex1]);
        PxgCvxPlane plane1 = pxgCvxPlane(pxgVec3(0.0f, 0.0f, 0.0f), 0.0f);
        if (faceIndex2 != 0xffffffffu)
        {
            plane1 = pxgCvxPlane(pxgCvxTriScratchWgsl.convex.convexPlaneN[faceIndex2],
                pxgCvxTriScratchWgsl.convex.convexPlaneD[faceIndex2]);
        }

        GroupMemoryBarrierWithGroupSync();

        for (uint faceIndex = faceIndex1; faceIndex != 0xffffffffu;)
        {
            const uint polyDesc = pxgArenaU(polyDescsOff + faceIndex * 4u);
            const bool predicate = (abs(pxgDot(minNormal, plane0.n)) >= orthoEps &&
                abs(pxgDot(minNormal, triPlane.n)) >= orthoEps);

            if (predicate)
            {
                const uint polyNbVerts = pxgCvxGetNbVerts(polyDesc);
                if (lane < polyNbVerts)
                {
                    const uint vIdx = pxgArenaLdU8(vertexData8Off + pxgCvxGetVRef8(polyDesc) + lane);
                    verts0 = pxgCvxTriScratchWgsl.convex.convexScaledVerts[vIdx];
                }

                numContactsGenerated = uint(pxgPolyClipWgsl(plane0, verts0, polyNbVerts,
                    triPlane, verts1, minNormal, contactDist, 0xffffffffu, numContactsGenerated));
            }

            faceIndex = faceIndex2;
            faceIndex2 = 0xffffffffu;
            plane0 = plane1;
        }

        GroupMemoryBarrierWithGroupSync();

        if (numContactsGenerated != 0u)
        {
            PxgVec3 pa = pxgVec3(0.0f, 0.0f, 0.0f);
            float sep = 0.0f;

            if (lane < numContactsGenerated)
            {
                pa = pxgVec3(pxgCvxTriContactsWgsl[4u * lane + 0u],
                    pxgCvxTriContactsWgsl[4u * lane + 1u],
                    pxgCvxTriContactsWgsl[4u * lane + 2u]);
                sep = pxgCvxTriContactsWgsl[4u * lane + 3u];
            }

            int mask = (1 << int(numContactsGenerated)) - 1;
            if (numContactsGenerated > PXG_CVX_TRI_MAX_CONTACTS)
            {
                mask = pxgContactReduce(false, true, PXG_CVX_TRI_MAX_CONTACTS, true, pa, sep,
                    minNormal, mask, 0.0f);
            }

            maxSeparation = (mask & (1 << int(lane))) != 0 ? sep : PXG_MAX_REAL;
            maxSeparation = pxgWarpReductionMin(maxSeparation);

            nbOutputContacts = countbits(uint(mask));
            uint startIndex = 0u;
            if (lane == 0u)
            {
                startIndex = pxgArenaAtomicAddU(pTempContactIndex, nbOutputContacts);
                pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.contacts + convexTriPairOffset * 4u, startIndex);
            }
            startIndex = pxgShfl(startIndex, 0u);

            if ((startIndex + nbOutputContacts) < tempContactSize)
            {
                if ((mask & (1 << int(lane))) != 0)
                {
                    const uint index = pxgWarpScanExclusiveMask(uint(mask), lane);
                    pxgArenaStFloat4(tempConvexTriContacts + (startIndex + index) * 16u,
                        float4(pa.x, pa.y, pa.z, sep));
                }
            }
            else
            {
                nbOutputContacts = 0u;
            }
        }

        delayContacts = delayContacts && (numContactsGenerated != 0u);
    }

    const PxgVec3 verts2 = pxgCvxShuffleVec3(verts1, 1u);
    const PxgVec3 verts3 = pxgCvxShuffleVec3(verts1, 2u);

    if (lane == 0u)
    {
        pxgArenaSetF(pxgCvxTriMidphasePtrsWgsl.maxDepth + convexTriPairOffset * 4u, maxSeparation);

        if (delayContacts)
        {
            const uint startIndex = pxgArenaAtomicAddU(nbSecondPassPairs, 1u);
            const PxgVec3 pa = pxgVec3(pxgCvxTriContactsWgsl[0], pxgCvxTriContactsWgsl[1],
                pxgCvxTriContactsWgsl[2]);
            const uint mask = pxgGetTriangleActiveMask(pa, verts1, verts2, verts3);
            pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.secondPassPairs + startIndex * 4u,
                globalWarpIndex | mask);
        }

        pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.interm + convexTriPairOffset * 4u, triangleIdx);
        const uint mask = (nbOutputContacts != 0u && !delayContacts) ? (1u << 31) : 0u;
        pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.orderedInterm + convexTriPairOffsetPadded * 4u,
            mask | triangleIdx);

        const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;
        const uint niAddr = pxgCvxTriMidphasePtrsWgsl.ni + convexTriPairOffset * 16u;
        pxgArenaStVec3(niAddr, minNormal);
        pxgArenaSetU(niAddr + 12u,
            delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + remapCpuTriangleIdx);
    }
}

void pxgConvexTrimeshNarrowphaseCoreWgsl(uint globalWarpIndex, PxgShapeWgsl convexShape,
    PxgShapeWgsl trimeshShape, uint transformCacheRef0, uint transformCacheRef1, uint4 curPair,
    uint transformCache, uint contactDistance, uint cvxTrimeshPair, uint nbSecondPassPairs,
    uint tempConvexTriContacts, uint tempContactSize, uint pTempContactIndex)
{
    const uint lane = pxgLaneIndex();
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform convexTransformCached = pxgArenaLdCachedTransform(transformCache + transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached = pxgArenaLdCachedTransform(transformCache + transformCacheRef1 * 32u);
    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + cmIdx * 56u);
    const uint convexTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint convexTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        pxgCvxTriScratchWgsl.convex.convexScale = convexShape.scale.scale;
        pxgCvxTriScratchWgsl.convex.convexScaleRot = convexShape.scale.rotation;
        pxgCvxTriScratchWgsl.trimeshToConvexTransform =
            pxgTransformInvTransform(convexTransformCached.transform, trimeshTransformCached.transform);
        pxgCvxTriScratchWgsl.convex.contactDist =
            pxgArenaF(contactDistance + transformCacheRef0 * 4u) +
            pxgArenaF(contactDistance + transformCacheRef1 * 4u);

        const uint convexPtrA = convexShape.hullOrMeshPtrLo;
        pxgCvxTriScratchWgsl.convex.convexPtrA = convexPtrA;

        const float4 hull0_com = pxgArenaLdFloat4(convexPtrA);
        pxgCvxTriScratchWgsl.convex.convexCenterOfMass = pxgVertex2Shape(
            pxgVec3(hull0_com.x, hull0_com.y, hull0_com.z),
            convexShape.scale.scale, convexShape.scale.rotation);

        const uint4 tmp = pxgArenaLdUint4(convexPtrA + 16u);
        pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;
        uint trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies, trimeshFaceRemap;
        pxgReadTriangleMesh4Wgsl(trimeshGeomPtr, trimeshVerts, trimeshTriIndices,
            trimeshTriAdjacencies, trimeshFaceRemap);

        pxgCvxTriScratchWgsl.trimeshVerts = trimeshVerts;
        pxgCvxTriScratchWgsl.trimeshTriIndices = trimeshTriIndices;
        pxgCvxTriScratchWgsl.trimeshFaceRemap = trimeshFaceRemap;

        const uint4 triAdjTriIndices = pxgArenaLdUint4(trimeshTriAdjacencies + triangleIdx * 16u);
        pxgCvxTriScratchWgsl.convex.triAdjTrisIdx[0] = triAdjTriIndices.x;
        pxgCvxTriScratchWgsl.convex.triAdjTrisIdx[1] = triAdjTriIndices.y;
        pxgCvxTriScratchWgsl.convex.triAdjTrisIdx[2] = triAdjTriIndices.z;
    }

    GroupMemoryBarrierWithGroupSync();

    if (lane < 3u)
    {
        const PxgMeshScale scale = trimeshShape.scale;
        const bool flipNormal = ((scale.scale.x * scale.scale.y * scale.scale.z) < 0.0f);
        uint writeIndex = lane;
        if (lane > 0u && flipNormal)
            writeIndex = lane ^ 3u;

        const uint triVertIdx = pxgArenaU(pxgCvxTriScratchWgsl.trimeshTriIndices + triangleIdx * 16u + lane * 4u);
        const float4 triV_f4 = pxgArenaLdFloat4(pxgCvxTriScratchWgsl.trimeshVerts + triVertIdx * 16u);
        PxgVec3 triV = pxgVec3(triV_f4.x, triV_f4.y, triV_f4.z);
        triV = pxgVertex2Shape(triV, trimeshShape.scale.scale, trimeshShape.scale.rotation);

        pxgCvxTriScratchWgsl.convex.triLocVerts[writeIndex] =
            pxgTransformPoint(pxgCvxTriScratchWgsl.trimeshToConvexTransform, triV);
    }

    GroupMemoryBarrierWithGroupSync();

    if (lane == 0u)
    {
        pxgCvxTriScratchWgsl.convex.triangleLocNormal = pxgNormalized(pxgCross(
            pxgCvxTriScratchWgsl.convex.triLocVerts[1] - pxgCvxTriScratchWgsl.convex.triLocVerts[0],
            pxgCvxTriScratchWgsl.convex.triLocVerts[2] - pxgCvxTriScratchWgsl.convex.triLocVerts[0]));
    }

    GroupMemoryBarrierWithGroupSync();

    const uint remapCpuTriangleIdx = pxgArenaU(pxgCvxTriScratchWgsl.trimeshFaceRemap + triangleIdx * 4u);

    pxgConvexTriangleContactGenWgsl(convexTriPairOffset, convexTriPairOffsetPadded,
        remapCpuTriangleIdx, triangleIdx, globalWarpIndex, nbSecondPassPairs,
        tempConvexTriContacts, tempContactSize, pTempContactIndex);
}

uint pxgSphereTrimeshNarrowphaseCoreWgsl(uint globalThreadIndex, PxgContactManagerInput npWorkItem,
    PxgShapeWgsl sphereShape, PxgShapeWgsl trimeshShape, uint4 curPair,
    uint transformCache, uint contactDistance, uint sphereTrimeshPair,
    inout PxgVec3 outContact, inout float outSep, inout uint outMask)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform sphereTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef1 * 32u);

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(sphereTrimeshPair + cmIdx * 56u);
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    const float contactDist =
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);
    const float sphereRadius = sphereShape.scale.scale.x;

    const PxgVec3 sphereCenterInTriMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, sphereTransformCached.transform.p);

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;
    uint trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies, trimeshFaceRemap;
    pxgReadTriangleMesh4Wgsl(trimeshGeomPtr, trimeshVerts, trimeshTriIndices,
        trimeshTriAdjacencies, trimeshFaceRemap);

    const PxgMeshScale scale = trimeshShape.scale;
    const PxgMeshScaling meshScale = pxgMeshScalingCreate(scale.scale, scale.rotation);

    PxgVec3 v0, v1, v2;
    pxgGetShapeSpaceVertsWgsl(v0, v1, v2, meshScale, triangleIdx, trimeshTriIndices, trimeshVerts);

    const PxgVec3 n = pxgNormalized(pxgCross(v1 - v0, v2 - v0));
    uint4 triAdjTriIndices = pxgArenaLdUint4(trimeshTriAdjacencies + triangleIdx * 16u);
    if (meshScale.flipNormal)
        pxgSwapU32(triAdjTriIndices.x, triAdjTriIndices.z);

    const uint remapCpuTriangleIdx = pxgArenaU(trimeshFaceRemap + triangleIdx * 4u);
    const float inflatedRadius = sphereRadius + contactDist;
    const float d = pxgDot(v0, n);
    const float dist0 = pxgDot(sphereCenterInTriMesh, n) - d;

    float separation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    bool delayContacts = false;
    bool edgeContact = false;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);

    if (dist0 >= 0.0f)
    {
        PxgVec3 closestP;
        bool generateContact = false;
        bool faceContact = false;
        uint mask;
        const float sqDist = pxgDistancePointTriangleSquared(sphereCenterInTriMesh, v0, v1, v2,
            triAdjTriIndices, closestP, generateContact, faceContact, mask);

        const float sqInflatedSphereRadius = inflatedRadius * inflatedRadius;
        if (sqInflatedSphereRadius > sqDist && generateContact)
        {
            patchNormal = n;
            if (!faceContact)
                patchNormal = pxgNormalized(sphereCenterInTriMesh - closestP);

            const float cosTheta = pxgDot(patchNormal, n);
            delayContacts = cosTheta <= 0.996f;
            if (delayContacts)
            {
                outMask = mask | globalThreadIndex;
                edgeContact = pxgCtidIsEdgeContact(mask);
            }

            nbOutputContacts = 1u;
            separation = sqrt(sqDist);
            outSep = separation;
            outContact = pxgVec3(0.0f, 0.0f, 0.0f);
        }
    }

    pxgArenaSetF(pxgCvxTriMidphasePtrsWgsl.maxDepth + sphereTriPairOffset * 4u, separation);
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.interm + sphereTriPairOffset * 4u, triangleIdx);

    uint orderedTriangleIdx = triangleIdx;
    if (nbOutputContacts != 0u)
    {
        if (!delayContacts)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_FACE_CONTACT;
        else if (edgeContact)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    }
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.orderedInterm + sphereTriPairOffsetPadded * 4u, orderedTriangleIdx);

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;
    const PxgVec3 worldNormal = pxgQuatRotate(trimeshTransformCached.transform.q, -patchNormal);
    const uint niAddr = pxgCvxTriMidphasePtrsWgsl.ni + sphereTriPairOffset * 16u;
    pxgArenaStVec3(niAddr, pxgQuatRotateInv(sphereTransformCached.transform.q, worldNormal));
    pxgArenaSetU(niAddr + 12u,
        delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + remapCpuTriangleIdx);

    return nbOutputContacts;
}

uint pxgCapsuleTrimeshNarrowphaseCoreWgsl(uint globalThreadIndex, PxgContactManagerInput npWorkItem,
    PxgShapeWgsl capsuleShape, PxgShapeWgsl trimeshShape, uint4 curPair,
    uint transformCache, uint contactDistance, uint sphereTrimeshPair,
    inout PxgVec3 contacts[2], inout float separations[2], inout uint outMask)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform capsuleTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef1 * 32u);

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(sphereTrimeshPair + cmIdx * 56u);
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    const float contactDist =
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);
    const float capsuleRadius = capsuleShape.scale.scale.y;
    const float capsuleHalfHeight = capsuleShape.scale.scale.x;

    const PxgTransform meshToCapsule = pxgTransformInvTransform(capsuleTransformCached.transform,
        trimeshTransformCached.transform);

    const PxgVec3 tmp = pxgQuatGetBasisVector0(capsuleTransformCached.transform.q) * capsuleHalfHeight;
    const PxgVec3 capsuleCenterInMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, capsuleTransformCached.transform.p);
    const PxgVec3 capsuleDirInMesh = pxgQuatRotateInv(trimeshTransformCached.transform.q, tmp);

    const PxgVec3 p0 = capsuleCenterInMesh + capsuleDirInMesh;
    const PxgVec3 p1 = capsuleCenterInMesh - capsuleDirInMesh;

    uint trimeshGeomPtr = trimeshShape.hullOrMeshPtrLo;
    uint trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies, trimeshFaceRemap;
    pxgReadTriangleMesh4Wgsl(trimeshGeomPtr, trimeshVerts, trimeshTriIndices,
        trimeshTriAdjacencies, trimeshFaceRemap);

    const PxgMeshScale scale = trimeshShape.scale;
    const PxgMeshScaling meshScale = pxgMeshScalingCreate(scale.scale, scale.rotation);

    PxgVec3 v0, v1, v2;
    pxgGetShapeSpaceVertsWgsl(v0, v1, v2, meshScale, triangleIdx, trimeshTriIndices, trimeshVerts);

    const PxgVec3 triNormal = pxgNormalized(pxgCross(v1 - v0, v2 - v0));
    const float inflatedRadius = capsuleRadius + contactDist;
    const float dist = pxgDot(capsuleCenterInMesh - v0, triNormal);

    float separation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    bool delayContacts = false;
    bool edgeContact = false;

    if (dist >= 0.0f)
    {
        float t, u, v;
        const float sqDist = pxgDistanceSegmentTriangleSquared(p0, p1, v0, v1, v2, t, u, v);
        const float sqInflatedRadius = inflatedRadius * inflatedRadius;

        if (sqInflatedRadius > sqDist)
        {
            if (sqDist < PXG_EPS_REAL)
            {
                patchNormal = triNormal;
            }
            else
            {
                const PxgVec3 pointOnSegment = p0 + (p1 - p0) * t;
                const PxgVec3 pointOnTriangle = v0 * (1.0f - u - v) + v1 * u + v2 * v;
                patchNormal = pxgNormalized(pointOnSegment - pointOnTriangle);

                const float cosTheta = pxgDot(patchNormal, triNormal);
                delayContacts = cosTheta <= 0.996f;
            }

            if (delayContacts)
            {
                const uint mask = pxgGetTriangleActiveMaskFromNormal(v0, v1, v2, patchNormal);
                outMask = mask | globalThreadIndex;
                edgeContact = pxgCtidIsEdgeContact(mask);
            }

            nbOutputContacts = pxgGenerateContacts(v0, v1, v2, triNormal, patchNormal, p0, p1,
                inflatedRadius, contacts, separations);

            pxgGenerateEEContacts(v0, v1, v2, patchNormal, p0, p1, sqInflatedRadius, contacts,
                separations, nbOutputContacts);

            for (uint i = 0u; i < nbOutputContacts; ++i)
            {
                contacts[i] = pxgTransformPoint(meshToCapsule, contacts[i]);
                separation = min(separation, separations[i]);
            }
        }
    }

    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.interm + sphereTriPairOffset * 4u, triangleIdx);

    uint orderedTriangleIdx = triangleIdx;
    if (nbOutputContacts != 0u)
    {
        if (!delayContacts)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_FACE_CONTACT;
        else if (edgeContact)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    }
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.orderedInterm + sphereTriPairOffsetPadded * 4u, orderedTriangleIdx);
    pxgArenaSetF(pxgCvxTriMidphasePtrsWgsl.maxDepth + sphereTriPairOffset * 4u, separation);

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;
    const uint niAddr = pxgCvxTriMidphasePtrsWgsl.ni + sphereTriPairOffset * 16u;
    pxgArenaStVec3(niAddr, pxgQuatRotate(meshToCapsule.q, -patchNormal));
    pxgArenaSetU(niAddr + 12u,
        delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}
#endif

void pxgGetShapeSpaceVerts(out PxgVec3 v0, out PxgVec3 v1, out PxgVec3 v2, PxgMeshScaling meshScale,
    uint triangleIdx, uint4* trimeshTriIndices, float4* trimeshVerts)
{
    const uint4 triIndices = trimeshTriIndices[triangleIdx];

    const float4 triV0_f4 = trimeshVerts[triIndices.x];
    const float4 triV1_f4 = trimeshVerts[triIndices.y];
    const float4 triV2_f4 = trimeshVerts[triIndices.z];

    PxgVec3 triV0 = pxgVec3(triV0_f4.x, triV0_f4.y, triV0_f4.z);
    PxgVec3 triV1 = pxgVec3(triV1_f4.x, triV1_f4.y, triV1_f4.z);
    PxgVec3 triV2 = pxgVec3(triV2_f4.x, triV2_f4.y, triV2_f4.z);

    pxgScalingGetShapeSpaceVert(meshScale, triV0, triV1, triV2, v0, v1, v2);
}

void pxgConvexTrimeshNarrowphaseCore(uint globalWarpIndex, PxgShape convexShape, PxgShape trimeshShape,
    uint transformCacheRef0, uint transformCacheRef1, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair, PxgMidphasePtrs midphasePtrs, uint* nbPairsGlobal,
    uint* nbSecondPassPairs, uint warpIdx, PxgConvexTriContact* tempConvexTriContacts,
    uint tempContactSize, uint* pTempContactIndex)
{
    // One warp handles one triangle - convex pair.
    const uint lane = WaveGetLaneIndex();

    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    PxsCachedTransform convexTransformCached;
    pxgCachedTransformReadWarp(convexTransformCached, transformCache + transformCacheRef0);
    PxsCachedTransform trimeshTransformCached;
    pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + transformCacheRef1);

    const PxgConvexMeshPair pair = cvxTrimeshPair[cmIdx];
    const uint convexTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint convexTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    pxgWaveBarrier();

    if (lane == 0u)
    {
        pxgCvxTriScratch[warpIdx].convex.convexScale = convexShape.scale.scale;
        pxgCvxTriScratch[warpIdx].convex.convexScaleRot = convexShape.scale.rotation;

        // The transforms already include bodyTM/relTM.
        pxgCvxTriScratch[warpIdx].trimeshToConvexTransform =
            pxgTransformInvTransform(convexTransformCached.transform, trimeshTransformCached.transform);

        pxgCvxTriScratch[warpIdx].convex.contactDist =
            contactDistance[transformCacheRef0] + contactDistance[transformCacheRef1];

        uint8_t* convexPtrA = (uint8_t*)convexShape.hullOrMeshPtr;
        pxgCvxTriScratch[warpIdx].convex.convexPtrA = convexShape.hullOrMeshPtr;

        const float4 hull0_centerOfMass_f4 = *(float4*)(convexPtrA);
        const PxgVec3 hull0_centerOfMass =
            pxgVec3(hull0_centerOfMass_f4.x, hull0_centerOfMass_f4.y, hull0_centerOfMass_f4.z);
        // Transform the CoM into shape space.
        pxgCvxTriScratch[warpIdx].convex.convexCenterOfMass = pxgVertex2Shape(hull0_centerOfMass,
            convexShape.scale.scale, convexShape.scale.rotation);

        const uint4 tmp = *(uint4*)(convexPtrA + 16);
        pxgCvxTriScratch[warpIdx].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;

        // Geometries: triangle mesh.
        uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

        float4* trimeshVerts;
        uint4* trimeshTriIndices;
        uint4* trimeshTriAdjacencies;
        uint* trimeshFaceRemap;
        pxgReadTriangleMesh4(trimeshGeomPtr, trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies,
            trimeshFaceRemap);

        pxgCvxTriScratch[warpIdx].trimeshVerts = uint64_t(trimeshVerts);
        pxgCvxTriScratch[warpIdx].trimeshTriIndices = uint64_t(trimeshTriIndices);
        pxgCvxTriScratch[warpIdx].trimeshFaceRemap = uint64_t(trimeshFaceRemap);

        const uint4 triAdjTriIndices = trimeshTriAdjacencies[triangleIdx];

        pxgCvxTriScratch[warpIdx].convex.triAdjTrisIdx[0] = triAdjTriIndices.x;
        pxgCvxTriScratch[warpIdx].convex.triAdjTrisIdx[1] = triAdjTriIndices.y;
        pxgCvxTriScratch[warpIdx].convex.triAdjTrisIdx[2] = triAdjTriIndices.z;
    }

    pxgWaveBarrier();

    if (lane < 3u)
    {
        const PxgMeshScale scale = trimeshShape.scale;
        const bool flipNormal = ((scale.scale.x * scale.scale.y * scale.scale.z) < 0.0f);
        uint writeIndex = lane;
        if (lane > 0u && flipNormal)
            writeIndex = lane ^ 3u;

        const uint triVertIdx =
            ((uint*)((uint4*)pxgCvxTriScratch[warpIdx].trimeshTriIndices + triangleIdx))[lane];

        const float4 triV_f4 = ((float4*)pxgCvxTriScratch[warpIdx].trimeshVerts)[triVertIdx];

        PxgVec3 triV = pxgVec3(triV_f4.x, triV_f4.y, triV_f4.z);

        triV = pxgVertex2Shape(triV, trimeshShape.scale.scale, trimeshShape.scale.rotation);

        pxgCvxTriScratch[warpIdx].convex.triLocVerts[writeIndex] =
            pxgTransformPoint(pxgCvxTriScratch[warpIdx].trimeshToConvexTransform, triV);
    }

    pxgWaveBarrier();

    if (lane == 0u)
    {
        pxgCvxTriScratch[warpIdx].convex.triangleLocNormal = pxgNormalized(pxgCross(
            pxgCvxTriScratch[warpIdx].convex.triLocVerts[1] - pxgCvxTriScratch[warpIdx].convex.triLocVerts[0],
            pxgCvxTriScratch[warpIdx].convex.triLocVerts[2] - pxgCvxTriScratch[warpIdx].convex.triLocVerts[0]));
    }

    pxgWaveBarrier();

    const uint remapCpuTriangleIdx = ((uint*)pxgCvxTriScratch[warpIdx].trimeshFaceRemap)[triangleIdx];

    pxgConvexTriangleContactGen(warpIdx, midphasePtrs, convexTriPairOffset,
        convexTriPairOffsetPadded, remapCpuTriangleIdx, triangleIdx, globalWarpIndex,
        nbSecondPassPairs, tempConvexTriContacts, tempContactSize, pTempContactIndex);
}

uint pxgSphereTrimeshNarrowphaseCore(uint globalThreadIndex, PxgContactManagerInput npWorkItem,
    PxgShape sphereShape, PxgShape trimeshShape, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, PxgConvexMeshPair* sphereTrimeshPair,
    PxgMidphasePtrs midphasePtrs, uint* nbPairsGlobal, uint* nbSecondPassPairs,
    inout PxgVec3 outContact, inout float outSep, inout uint outMask)
{
    // Pair and stackPtr come from the convexMeshMidphase kernel.
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform sphereTransformCached = transformCache[npWorkItem.transformCacheRef0];
    const PxsCachedTransform trimeshTransformCached = transformCache[npWorkItem.transformCacheRef1];

    const PxgConvexMeshPair pair = sphereTrimeshPair[cmIdx];
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    // Shapes
    const float contactDist =
        contactDistance[npWorkItem.transformCacheRef0] + contactDistance[npWorkItem.transformCacheRef1];

    const float sphereRadius = sphereShape.scale.scale.x;

    // Geometries: sphere.
    const PxgVec3 sphereCenterInTriMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, sphereTransformCached.transform.p);

    // Geometries: triangle mesh.
    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    uint4* trimeshTriAdjacencies;
    uint* trimeshFaceRemap;
    pxgReadTriangleMesh4(trimeshGeomPtr, trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies,
        trimeshFaceRemap);

    const PxgMeshScale scale = trimeshShape.scale;
    const PxgMeshScaling meshScale = pxgMeshScalingCreate(scale.scale, scale.rotation);

    PxgVec3 v0, v1, v2;
    pxgGetShapeSpaceVerts(v0, v1, v2, meshScale, triangleIdx, trimeshTriIndices, trimeshVerts);

    const PxgVec3 n = pxgNormalized(pxgCross(v1 - v0, v2 - v0));

    uint4 triAdjTriIndices = trimeshTriAdjacencies[triangleIdx];
    if (meshScale.flipNormal)
        pxgSwapU32(triAdjTriIndices.x, triAdjTriIndices.z);

    const uint remapCpuTriangleIdx = trimeshFaceRemap[triangleIdx];

    const float inflatedRadius = sphereRadius + contactDist;

    const float d = pxgDot(v0, n);
    const float dist0 = pxgDot(sphereCenterInTriMesh, n) - d;

    float separation = PXG_MAX_REAL;

    uint nbOutputContacts = 0u;
    bool delayContacts = false;
    bool edgeContact = false;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);

    if (dist0 >= 0.0f)
    {
        PxgVec3 closestP;
        // sphereCenter is in the local space of the triangle mesh.
        bool generateContact = false;
        bool faceContact = false;

        uint mask;
        const float sqDist = pxgDistancePointTriangleSquared(sphereCenterInTriMesh, v0, v1, v2,
            triAdjTriIndices, closestP, generateContact, faceContact, mask);

        const float sqInflatedSphereRadius = inflatedRadius * inflatedRadius;
        // Sphere overlap with the triangle.
        if (sqInflatedSphereRadius > sqDist && generateContact)
        {
            patchNormal = n;
            if (!faceContact)
                patchNormal = pxgNormalized(sphereCenterInTriMesh - closestP);

            const float cosTheta = pxgDot(patchNormal, n);
            const float tolerance = 0.996f; // around 5 degrees

            // Two normal projections less than 5 degrees apart: generate contacts.
            delayContacts = cosTheta <= tolerance;
            if (delayContacts)
            {
                // No need to compute the mask, distancePointTriangleSquared
                // already produced it.
                outMask = mask | globalThreadIndex;

                // Is this an edge contact?
                edgeContact = pxgCtidIsEdgeContact(mask);
            }

            nbOutputContacts = 1u;
            separation = sqrt(sqDist);

            outSep = separation;
            outContact = pxgVec3(0.0f, 0.0f, 0.0f);
        }
    }

    float* sphereTriMaxDepth = (float*)midphasePtrs.maxDepth;
    sphereTriMaxDepth[sphereTriPairOffset] = separation;

    PxgConvexTriIntermediateData* sphereTriInterm = (PxgConvexTriIntermediateData*)midphasePtrs.interm;
    uint* orderedSphereTriInterm = (uint*)midphasePtrs.orderedInterm;
    sphereTriInterm[sphereTriPairOffset].gpuTriIndex = triangleIdx;

    // Bits 30 and 31 are used for the search flags.
    uint orderedTriangleIdx = triangleIdx;
    if (nbOutputContacts != 0u)
    {
        if (!delayContacts) // not delayed -> face contact
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_FACE_CONTACT;
        else if (edgeContact)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    }

    orderedSphereTriInterm[sphereTriPairOffsetPadded] = orderedTriangleIdx;

    PxgConvexTriNormalAndIndex* sphereTriNI = (PxgConvexTriNormalAndIndex*)midphasePtrs.ni;

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;

    // Rotate the normal into A space.
    const PxgVec3 worldNormal = pxgQuatRotate(trimeshTransformCached.transform.q, -patchNormal);
    sphereTriNI[sphereTriPairOffset].normal =
        pxgQuatRotateInv(sphereTransformCached.transform.q, worldNormal);
    sphereTriNI[sphereTriPairOffset].index =
        int(delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + remapCpuTriangleIdx);

    return nbOutputContacts;
}

uint pxgCapsuleTrimeshNarrowphaseCore(uint globalThreadIndex, PxgContactManagerInput npWorkItem,
    PxgShape capsuleShape, PxgShape trimeshShape, uint4 curPair,
    PxsCachedTransform* transformCache, float* contactDistance, PxgConvexMeshPair* sphereTrimeshPair,
    PxgMidphasePtrs midphasePtrs, uint* nbSecondPassPairs,
    inout PxgVec3 contacts[2], inout float separations[2], inout uint outMask)
{
    // Pair and stackPtr come from the convexMeshMidphase kernel.
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform capsuleTransformCached = transformCache[npWorkItem.transformCacheRef0];
    const PxsCachedTransform trimeshTransformCached = transformCache[npWorkItem.transformCacheRef1];

    const PxgConvexMeshPair pair = sphereTrimeshPair[cmIdx];
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    // Shapes
    const float contactDist =
        contactDistance[npWorkItem.transformCacheRef0] + contactDistance[npWorkItem.transformCacheRef1];

    const float capsuleRadius = capsuleShape.scale.scale.y;
    const float capsuleHalfHeight = capsuleShape.scale.scale.x;

    // Geometries: capsule.
    const PxgTransform meshToCapsule = pxgTransformInvTransform(capsuleTransformCached.transform,
        trimeshTransformCached.transform);

    // Capsule in triangle-mesh space.
    const PxgVec3 tmp = pxgQuatGetBasisVector0(capsuleTransformCached.transform.q) * capsuleHalfHeight;
    const PxgVec3 capsuleCenterInMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, capsuleTransformCached.transform.p);
    const PxgVec3 capsuleDirInMesh = pxgQuatRotateInv(trimeshTransformCached.transform.q, tmp);

    // Geometries: capsule in mesh local space.
    const PxgVec3 p0 = capsuleCenterInMesh + capsuleDirInMesh;
    const PxgVec3 p1 = capsuleCenterInMesh - capsuleDirInMesh;

    // Geometries: triangle mesh.
    uint8_t* trimeshGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;

    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    uint4* trimeshTriAdjacencies;
    uint* trimeshFaceRemap;
    pxgReadTriangleMesh4(trimeshGeomPtr, trimeshVerts, trimeshTriIndices, trimeshTriAdjacencies,
        trimeshFaceRemap);

    const PxgMeshScale scale = trimeshShape.scale;
    const PxgMeshScaling meshScale = pxgMeshScalingCreate(scale.scale, scale.rotation);

    PxgVec3 v0, v1, v2;
    pxgGetShapeSpaceVerts(v0, v1, v2, meshScale, triangleIdx, trimeshTriIndices, trimeshVerts);

    const PxgVec3 triNormal = pxgNormalized(pxgCross(v1 - v0, v2 - v0));

    const float inflatedRadius = capsuleRadius + contactDist;

    const float dist = pxgDot(capsuleCenterInMesh - v0, triNormal);

    float separation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    bool delayContacts = false;
    bool edgeContact = false;

    if (dist >= 0.0f)
    {
        float t, u, v;
        const float sqDist = pxgDistanceSegmentTriangleSquared(p0, p1, v0, v1, v2, t, u, v);

        const float sqInflatedRadius = inflatedRadius * inflatedRadius;

        // Capsule overlap with the triangle.
        if (sqInflatedRadius > sqDist)
        {
            if (sqDist < PXG_EPS_REAL)
            {
                // The segment intersects the triangle.
                patchNormal = triNormal;
            }
            else
            {
                const PxgVec3 pointOnSegment = p0 + (p1 - p0) * t;
                const PxgVec3 pointOnTriangle = v0 * (1.0f - u - v) + v1 * u + v2 * v;
                patchNormal = pxgNormalized(pointOnSegment - pointOnTriangle);

                const float cosTheta = pxgDot(patchNormal, triNormal);
                const float tolerance = 0.996f; // around 5 degrees

                delayContacts = cosTheta <= tolerance;
            }

            if (delayContacts)
            {
                const uint mask = pxgGetTriangleActiveMaskFromNormal(v0, v1, v2, patchNormal);
                outMask = mask | globalThreadIndex;

                // Is this an edge contact?
                edgeContact = pxgCtidIsEdgeContact(mask);
            }

            nbOutputContacts = pxgGenerateContacts(v0, v1, v2, triNormal, patchNormal, p0, p1,
                inflatedRadius, contacts, separations);

            pxgGenerateEEContacts(v0, v1, v2, patchNormal, p0, p1, sqInflatedRadius, contacts,
                separations, nbOutputContacts);

            for (uint i = 0; i < nbOutputContacts; ++i)
            {
                // Transform the contact back to capsule space.
                contacts[i] = pxgTransformPoint(meshToCapsule, contacts[i]);
                separation = min(separation, separations[i]);
            }
        }
    }

    PxgConvexTriIntermediateData* sphereTriInterm = (PxgConvexTriIntermediateData*)midphasePtrs.interm;
    uint* orderedSphereTriInterm = (uint*)midphasePtrs.orderedInterm;
    sphereTriInterm[sphereTriPairOffset].gpuTriIndex = triangleIdx;

    // Bits 30 and 31 are used for the search flags.
    uint orderedTriangleIdx = triangleIdx;
    if (nbOutputContacts != 0u)
    {
        if (!delayContacts) // not delayed -> face contact
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_FACE_CONTACT;
        else if (edgeContact)
            orderedTriangleIdx |= PXG_TRIANGLE_SEARCH_EDGE_CONTACT;
    }

    orderedSphereTriInterm[sphereTriPairOffsetPadded] = orderedTriangleIdx;

    float* capsuleTriMaxDepth = (float*)midphasePtrs.maxDepth;
    capsuleTriMaxDepth[sphereTriPairOffset] = separation;

    PxgConvexTriNormalAndIndex* sphereTriNI = (PxgConvexTriNormalAndIndex*)midphasePtrs.ni;

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;

    // Rotate the normal into A space.
    sphereTriNI[sphereTriPairOffset].normal = pxgQuatRotate(meshToCapsule.q, -patchNormal);
    sphereTriNI[sphereTriPairOffset].index =
        int(delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void convexTrimeshNarrowphase(
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint cvxTrimeshPair,
    uint cvxTriNIPtr,
    uint cvxTriContactsPtr,
    uint cvxTriMaxDepthPtr,
    uint cvxTriIntermPtr,
    uint orderedCvxTriIntermPtr,
    uint cvxTriSecondPassPairsPtr,
    uint stackPtr,
    uint nbPairsGlobal,
    uint nbPaddedPairsGlobal,
    uint nbSecondPassPairs,
    uint stackSizeBytes,
    uint tempConvexTriContacts,
    uint pTempContactIndex,
    uint maxTempMemRequirement,
    uint midPhasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint nbPairs = pxgWgUniform(pxgArenaU(nbPairsGlobal));
    const uint nbPaddedPairs = pxgArenaU(nbPaddedPairsGlobal);

    if (groupThreadId.x == 0u)
    {
        pxgCvxTriMidphasePtrsWgsl = pxgMidphaseAllocatePtrsWgsl(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u && maxTempMemRequirement != 0u)
        {
            pxgArenaAtomicMaxU(maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * pxgArenaU(midPhasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupId.x == 0u)
    {
        pxgArenaStPtr(cvxTriNIPtr, pxgCvxTriMidphasePtrsWgsl.ni);
        pxgArenaStPtr(cvxTriContactsPtr, pxgCvxTriMidphasePtrsWgsl.contacts);
        pxgArenaStPtr(cvxTriMaxDepthPtr, pxgCvxTriMidphasePtrsWgsl.maxDepth);
        pxgArenaStPtr(cvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.interm);
        pxgArenaStPtr(orderedCvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.orderedInterm);
        pxgArenaStPtr(cvxTriSecondPassPairsPtr, pxgCvxTriMidphasePtrsWgsl.secondPassPairs);
    }

    const uint gridBlocks = pxgGridDimX();
    for (uint base = groupId.x * 2u; base < nbPairs; base += gridBlocks * 2u)
    {
        for (uint w = 0u; w < 2u; ++w)
        {
            const uint globalWarpIndex = base + w;
            if (globalWarpIndex >= nbPairs)
                break;

            const uint4 curPair = pxgArenaLdUint4(pxgCvxTriMidphasePtrsWgsl.pairsGPU + globalWarpIndex * 16u);
            const uint cmIdx = curPair.x;
            const PxgContactManagerInput npWorkItem = pxgArenaLdContactManagerInput(cmInputs + cmIdx * 16u);

            uint transformCacheRef0 = npWorkItem.transformCacheRef0;
            uint transformCacheRef1 = npWorkItem.transformCacheRef1;
            const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
            const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

            PxgShapeWgsl shape = shape0;
            PxgShapeWgsl trimeshShape = shape1;
            if (shape0.type == PXG_GEOMETRY_TRIANGLEMESH)
            {
                const uint tmpRef = transformCacheRef0;
                transformCacheRef0 = transformCacheRef1;
                transformCacheRef1 = tmpRef;
                shape = shape1;
                trimeshShape = shape0;
            }

            pxgConvexTrimeshNarrowphaseCoreWgsl(globalWarpIndex, shape, trimeshShape,
                transformCacheRef0, transformCacheRef1, curPair, transformCache, contactDistance,
                cvxTrimeshPair, nbSecondPassPairs, tempConvexTriContacts, stackSizeBytes / 16u,
                pTempContactIndex);

            GroupMemoryBarrierWithGroupSync();
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sphereTrimeshNarrowphase(
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint sphereTrimeshPair,
    uint sphereTriNIPtr,
    uint sphereTriContactsPtr,
    uint sphereTriMaxDepthPtr,
    uint sphereTriIntermPtr,
    uint orderedSphereTriIntermPtr,
    uint sphereTriSecondPassPairsPtr,
    uint stackPtr,
    uint nbPairsGlobal,
    uint nbPaddedPairsGlobal,
    uint nbSecondPassPairs,
    uint stackSizeBytes,
    uint tempConvexTriContacts,
    uint pTempContactIndex,
    uint maxTempMemRequirement,
    uint midPhasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint nbPairs = pxgWgUniform(pxgArenaU(nbPairsGlobal));
    const uint nbPaddedPairs = pxgArenaU(nbPaddedPairsGlobal);

    if (groupThreadId.x == 0u)
    {
        pxgCvxTriMidphasePtrsWgsl = pxgMidphaseAllocatePtrsWgsl(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u && maxTempMemRequirement != 0u)
        {
            pxgArenaAtomicMaxU(maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * pxgArenaU(midPhasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupId.x == 0u)
    {
        pxgArenaStPtr(sphereTriNIPtr, pxgCvxTriMidphasePtrsWgsl.ni);
        pxgArenaStPtr(sphereTriContactsPtr, pxgCvxTriMidphasePtrsWgsl.contacts);
        pxgArenaStPtr(sphereTriMaxDepthPtr, pxgCvxTriMidphasePtrsWgsl.maxDepth);
        pxgArenaStPtr(sphereTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.interm);
        pxgArenaStPtr(orderedSphereTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.orderedInterm);
        pxgArenaStPtr(sphereTriSecondPassPairsPtr, pxgCvxTriMidphasePtrsWgsl.secondPassPairs);
    }

    const uint lane = groupThreadId.x & 31u;
    const uint gridBlocks = pxgGridDimX();
    for (uint i = 0u; i < nbPairs; i += gridBlocks * 64u)
    {
        for (uint w = 0u; w < 2u; ++w)
        {
            const uint globalThreadIndex = groupId.x * 64u + w * 32u + lane + i;
            uint nbContacts = 0u;
            uint outMask = 0u;
            uint4 curPair = uint4(0u, 0u, 0u, 0u);

            PxgVec3 shContacts[2];
            shContacts[0] = pxgVec3(0.0f, 0.0f, 0.0f);
            shContacts[1] = pxgVec3(0.0f, 0.0f, 0.0f);
            float shSeparations[2];
            shSeparations[0] = 0.0f;
            shSeparations[1] = 0.0f;

            if (globalThreadIndex < nbPairs)
            {
                curPair = pxgArenaLdUint4(pxgCvxTriMidphasePtrsWgsl.pairsGPU + globalThreadIndex * 16u);
                const uint cmIdx = curPair.x;
                PxgContactManagerInput npWorkItem = pxgArenaLdContactManagerInput(cmInputs + cmIdx * 16u);
                PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
                PxgShapeWgsl trimeshShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);
                uint type0 = shape0.type;

                if (type0 == PXG_GEOMETRY_TRIANGLEMESH)
                {
                    pxgSwapU32(npWorkItem.shapeRef0, npWorkItem.shapeRef1);
                    pxgSwapU32(npWorkItem.transformCacheRef0, npWorkItem.transformCacheRef1);
                    const PxgShapeWgsl tmpS = shape0;
                    shape0 = trimeshShape;
                    trimeshShape = tmpS;
                    type0 = shape0.type;
                }

                if (type0 == PXG_GEOMETRY_SPHERE)
                {
                    nbContacts = pxgSphereTrimeshNarrowphaseCoreWgsl(globalThreadIndex, npWorkItem, shape0,
                        trimeshShape, curPair, transformCache, contactDistance, sphereTrimeshPair,
                        shContacts[0], shSeparations[0], outMask);
                }
                else
                {
                    nbContacts = pxgCapsuleTrimeshNarrowphaseCoreWgsl(globalThreadIndex, npWorkItem, shape0,
                        trimeshShape, curPair, transformCache, contactDistance, sphereTrimeshPair,
                        shContacts, shSeparations, outMask);
                }
            }

            const uint outMaskWriteMask = pxgBallot(outMask != 0u);
            const uint count = countbits(outMaskWriteMask);
            uint startIndex = 0u;
            const uint inclusiveSum = pxgWarpScanAdd(nbContacts);
            const uint totalContacts = pxgShfl(inclusiveSum, 31u);

            if (totalContacts != 0u)
            {
                if (count != 0u)
                {
                    if (lane == 0u)
                        startIndex = pxgArenaAtomicAddU(nbSecondPassPairs, count);
                    startIndex = pxgShfl(startIndex, 0u);
                    if (outMask != 0u)
                    {
                        const uint offset = pxgWarpScanExclusiveMask(outMaskWriteMask, lane);
                        pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.secondPassPairs + (startIndex + offset) * 4u,
                            outMask);
                    }
                }

                if (lane == 31u)
                    startIndex = pxgArenaAtomicAddU(pTempContactIndex, inclusiveSum);
                startIndex = pxgShfl(startIndex, 31u);
                startIndex += inclusiveSum - nbContacts;

                for (uint c = 0u; c < nbContacts; ++c)
                {
                    pxgArenaStFloat4(tempConvexTriContacts + (startIndex + c) * 16u,
                        float4(shContacts[c].x, shContacts[c].y, shContacts[c].z, shSeparations[c]));
                }

                if (nbContacts != 0u)
                {
                    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(sphereTrimeshPair + curPair.x * 56u);
                    const uint sphereTriPairOffset = uint(pair.startIndex) + curPair.z;
                    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.contacts + sphereTriPairOffset * 4u, startIndex);
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexTrimeshNarrowphase(
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr,
    PxgConvexTriContacts** cvxTriContactsPtr,
    float** cvxTriMaxDepthPtr,
    PxgConvexTriIntermediateData** cvxTriIntermPtr,
    uint** orderedCvxTriIntermPtr,
    uint** cvxTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbPairsGlobal,
    uint* nbPaddedPairsGlobal,
    uint* nbSecondPassPairs,
    uint stackSizeBytes,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    uint* maxTempMemRequirement,
    uint* midPhasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // The midphase already checked for overflow.
    const uint nbPairs = *nbPairsGlobal;
    const uint nbPaddedPairs = *nbPaddedPairsGlobal;

    // Each block assigns the corresponding pointers from the stack memory.
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        pxgCvxTriMidphasePtrs = pxgMidphaseAllocatePtrs(stackPtr, nbPairs, nbPaddedPairs);

        if (groupId.x == 0u)
        {
            InterlockedMax(*maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * (*midPhasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // The first block writes the pointers back to global memory.
    if (groupThreadId.x == 0u && groupThreadId.y == 0u && groupId.x == 0u)
    {
        *cvxTriNIPtr = (PxgConvexTriNormalAndIndex*)pxgCvxTriMidphasePtrs.ni;
        *cvxTriContactsPtr = (PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts;
        *cvxTriMaxDepthPtr = (float*)pxgCvxTriMidphasePtrs.maxDepth;
        *cvxTriIntermPtr = (PxgConvexTriIntermediateData*)pxgCvxTriMidphasePtrs.interm;
        *orderedCvxTriIntermPtr = (uint*)pxgCvxTriMidphasePtrs.orderedInterm;
        *cvxTriSecondPassPairsPtr = (uint*)pxgCvxTriMidphasePtrs.secondPassPairs;
    }

    // One warp handles one convexMeshPair: one convex against one mesh triangle.
    for (uint globalWarpIndex = groupId.x * groupDim.y + groupThreadId.y; globalWarpIndex < nbPairs;
        globalWarpIndex += gridBlocks * groupDim.y)
    {
        const uint4 curPair = ((uint4*)pxgCvxTriMidphasePtrs.pairsGPU)[globalWarpIndex];
        const uint cmIdx = curPair.x;

        PxgContactManagerInput npWorkItem;
        pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

        uint transformCacheRef0 = npWorkItem.transformCacheRef0;
        uint transformCacheRef1 = npWorkItem.transformCacheRef1;

        PxgShape shape0;
        PxgShape shape1;
        pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);
        pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

        PxgShape shape = shape0;
        PxgShape trimeshShape = shape1;

        pxgWaveBarrier();

        if (shape0.type == PXG_GEOMETRY_TRIANGLEMESH)
        {
            const uint tmpRef = transformCacheRef0;
            transformCacheRef0 = transformCacheRef1;
            transformCacheRef1 = tmpRef;

            shape = shape1;
            trimeshShape = shape0;
        }

        pxgConvexTrimeshNarrowphaseCore(globalWarpIndex, shape, trimeshShape, transformCacheRef0,
            transformCacheRef1, curPair, transformCache, contactDistance, gpuShapes,
            cvxTrimeshPair, pxgCvxTriMidphasePtrs, nbPairsGlobal, nbSecondPassPairs,
            groupThreadId.y, tempConvexTriContacts, stackSizeBytes / 16u, pTempContactIndex);
    }
}

[shader("compute")]
[numthreads(32, 2, 1)]
void sphereTrimeshNarrowphase(
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgConvexMeshPair* sphereTrimeshPair,
    PxgConvexTriNormalAndIndex** sphereTriNIPtr,
    PxgConvexTriContacts** sphereTriContactsPtr,
    float** sphereTriMaxDepthPtr,
    PxgConvexTriIntermediateData** sphereTriIntermPtr,
    uint** orderedSphereTriIntermPtr,
    uint** sphereTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbPairsGlobal,
    uint* nbPaddedPairsGlobal,
    uint* nbSecondPassPairs,
    uint stackSizeBytes,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    uint* maxTempMemRequirement,
    uint* midPhasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbPairs = *nbPairsGlobal;
    const uint nbPaddedPairs = *nbPaddedPairsGlobal;

    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        pxgCvxTriMidphasePtrs = pxgMidphaseAllocatePtrs(stackPtr, nbPairs, nbPaddedPairs);

        if (groupId.x == 0u)
        {
            InterlockedMax(*maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * (*midPhasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupThreadId.y == 0u && groupId.x == 0u)
    {
        *sphereTriNIPtr = (PxgConvexTriNormalAndIndex*)pxgCvxTriMidphasePtrs.ni;
        *sphereTriContactsPtr = (PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts;
        *sphereTriMaxDepthPtr = (float*)pxgCvxTriMidphasePtrs.maxDepth;
        *sphereTriIntermPtr = (PxgConvexTriIntermediateData*)pxgCvxTriMidphasePtrs.interm;
        *orderedSphereTriIntermPtr = (uint*)pxgCvxTriMidphasePtrs.orderedInterm;
        *sphereTriSecondPassPairsPtr = (uint*)pxgCvxTriMidphasePtrs.secondPassPairs;
    }

    // Each thread handles one pair. The reference indexes with `blockDim.x`
    // (not the flattened block size), so both warps of the block cover the same
    // pairs.
    for (uint i = 0; i < nbPairs; i += gridBlocks * groupDim.x)
    {
        const uint globalThreadIndex = groupId.x * groupDim.x + groupThreadId.x + i;

        uint nbContacts = 0u;
        uint outMask = 0u;
        uint4 curPair = uint4(0u, 0u, 0u, 0u);

        PxgVec3 shContacts[2];
        shContacts[0] = pxgVec3(0.0f, 0.0f, 0.0f);
        shContacts[1] = pxgVec3(0.0f, 0.0f, 0.0f);
        float shSeparations[2];
        shSeparations[0] = 0.0f;
        shSeparations[1] = 0.0f;

        if (globalThreadIndex < nbPairs)
        {
            curPair = ((uint4*)pxgCvxTriMidphasePtrs.pairsGPU)[globalThreadIndex];

            const uint cmIdx = curPair.x;

            PxgContactManagerInput npWorkItem = cmInputs[cmIdx];

            // Plain loads: the guard is divergent, so no warp shuffle may be
            // used to broadcast the shapes here.
            PxgShape shape0 = gpuShapes[npWorkItem.shapeRef0];
            PxgShape trimeshShape = gpuShapes[npWorkItem.shapeRef1];
            uint type0 = shape0.type;

            const bool flip = type0 == PXG_GEOMETRY_TRIANGLEMESH;

            if (flip)
            {
                pxgSwapU32(npWorkItem.shapeRef0, npWorkItem.shapeRef1);
                pxgSwapU32(npWorkItem.transformCacheRef0, npWorkItem.transformCacheRef1);

                pxgSwapShape(shape0, trimeshShape);

                type0 = shape0.type;
            }

            if (type0 == PXG_GEOMETRY_SPHERE)
            {
                nbContacts = pxgSphereTrimeshNarrowphaseCore(globalThreadIndex, npWorkItem, shape0,
                    trimeshShape, curPair, transformCache, contactDistance, sphereTrimeshPair,
                    pxgCvxTriMidphasePtrs, nbPairsGlobal, nbSecondPassPairs, shContacts[0],
                    shSeparations[0], outMask);
            }
            else
            {
                nbContacts = pxgCapsuleTrimeshNarrowphaseCore(globalThreadIndex, npWorkItem, shape0,
                    trimeshShape, curPair, transformCache, contactDistance, sphereTrimeshPair,
                    pxgCvxTriMidphasePtrs, nbSecondPassPairs, shContacts, shSeparations,
                    outMask);
            }
        }

        const uint outMaskWriteMask = pxgBallot(outMask != 0u);
        const uint count = countbits(outMaskWriteMask);
        uint startIndex = 0u;

        const uint threadIndexInWarp = groupThreadId.x & 31u;

        // Now output the contacts.
        const uint inclusiveSum = pxgWarpScanAdd(nbContacts);

        const uint totalContacts = pxgShfl(inclusiveSum, 31u);

        if (totalContacts != 0u)
        {
            if (count != 0u)
            {
                if (threadIndexInWarp == 0u)
                    startIndex = pxgAtomicAddU32(nbSecondPassPairs, count);

                startIndex = pxgShfl(startIndex, 0u);

                if (outMask != 0u)
                {
                    const uint offset = pxgWarpScanExclusiveMask(outMaskWriteMask, threadIndexInWarp);
                    ((uint*)pxgCvxTriMidphasePtrs.secondPassPairs)[startIndex + offset] = outMask;
                }
            }

            if (threadIndexInWarp == 31u)
                startIndex = pxgAtomicAddU32(pTempContactIndex, inclusiveSum);

            startIndex = pxgShfl(startIndex, 31u);

            startIndex += inclusiveSum - nbContacts;

            for (uint i = 0u; i < nbContacts; ++i)
            {
                tempConvexTriContacts[startIndex + i].contact_sepW = float4(shContacts[i].x,
                    shContacts[i].y, shContacts[i].z, shSeparations[i]);
            }

            if (nbContacts != 0u)
            {
                const uint cmIdx = curPair.x;
                const uint testOffset = curPair.z;

                const PxgConvexMeshPair pair = sphereTrimeshPair[cmIdx];
                const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;

                ((PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts)[sphereTriPairOffset].index = startIndex;
            }
        }
    }
}
#endif

// This re-uses the s_scratch memory to store the contacts in the reference, so
// s_scratch gets trashed.
void pxgConvexTriangleContactGen(uint warpIdx, PxgMidphasePtrs midphasePtrs,
    uint convexTriPairOffset, uint convexTriPairOffsetPadded, uint remapCpuTriangleIdx,
    uint triangleIdx, uint globalWarpIndex, uint* nbSecondPassPairs,
    PxgConvexTriContact* tempConvexTriContacts, uint tempContactSize, uint* pTempContactIndex)
{
    // This collides the whole convex against one triangle.
    const uint lane = WaveGetLaneIndex();

    // SAT
    float separation = -PXG_MAX_REAL;
    PxgVec3 minNormal = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    uint featureIndex = 0xffffffffu;

    const uint64_t convexPtrA = pxgCvxTriScratch[warpIdx].convex.convexPtrA;
    const uint hullDesc = pxgCvxTriScratch[warpIdx].convex.nbEdgesNbHullVerticesNbPolygons;
    const uint nbVerts = pxgCvxGetNbVerts(hullDesc);

    for (uint i = lane; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const float4 v = pxgCvxGetVertices(convexPtrA)[i];
        pxgCvxTriScratch[warpIdx].convex.convexScaledVerts[i] = pxgVertex2Shape(pxgVec3(v.x, v.y, v.z),
            pxgCvxTriScratch[warpIdx].convex.convexScale, pxgCvxTriScratch[warpIdx].convex.convexScaleRot);
    }

    pxgWaveBarrier();

    PxgCvxTriScratchRef sRef = { warpIdx };
    const bool isSATPassed =
        pxgConvexMeshSAT(true, sRef, featureIndex, separation, minNormal);


    float maxSeparation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    bool delayContacts = false;

    pxgWaveBarrier(); // convexPlaneN/D is written in convexMeshSAT and read below

    PxgVec3 verts0 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 verts1 = pxgVec3(0.0f, 0.0f, 0.0f);

    if (pxgWgUniformB(isSATPassed))
    {
        // If delayContacts is true this pair might generate edge contacts and
        // needs post processing (check whether the neighbour triangle already
        // generated contacts with this convex hull). Reloading all pair data
        // would be very expensive, so contacts are generated anyway and thrown
        // away after the condition check.
        delayContacts = pxgDelayGenerateContact(sRef, minNormal, featureIndex);

        // Select the best polygon face.
        uint faceIndex2 = 0xffffffffu;
        const uint faceIndex1 = pxgSelectPolygonFeatureIndex(sRef, minNormal, featureIndex, faceIndex2);

        uint numContactsGenerated = 0u;

        PxgConvexTriContacts* cvxTriContacts = (PxgConvexTriContacts*)midphasePtrs.contacts;

        const float orthoEps = 1e-6f;

        const PxgCvxPlane triPlane =
            pxgCvxPlaneFromPointNormal(pxgCvxTriScratch[warpIdx].convex.triLocVerts[0],
                pxgCvxTriScratch[warpIdx].convex.triangleLocNormal);

        if (lane < 3u)
            verts1 = pxgCvxTriScratch[warpIdx].convex.triLocVerts[lane];

        uint8_t* vertexData8 = pxgCvxGetVertexData8(convexPtrA, hullDesc);

        uint* polyDescs = pxgCvxGetPolyDescs(convexPtrA, hullDesc);

        const float contactDist = pxgCvxTriScratch[warpIdx].convex.contactDist;

        PxgCvxPlane plane0 = pxgCvxPlane(pxgCvxTriScratch[warpIdx].convex.convexPlaneN[faceIndex1],
            pxgCvxTriScratch[warpIdx].convex.convexPlaneD[faceIndex1]);
        PxgCvxPlane plane1 = pxgCvxPlane(pxgVec3(0.0f, 0.0f, 0.0f), 0.0f);
        if (faceIndex2 != 0xffffffffu)
        {
            plane1 = pxgCvxPlane(pxgCvxTriScratch[warpIdx].convex.convexPlaneN[faceIndex2],
                pxgCvxTriScratch[warpIdx].convex.convexPlaneD[faceIndex2]);
        }

        pxgWaveBarrier();

        for (uint faceIndex = faceIndex1; faceIndex != 0xffffffffu;)
        {
            const uint polyDesc = polyDescs[faceIndex];

            const bool predicate = (abs(pxgDot(minNormal, plane0.n)) >= orthoEps &&
                abs(pxgDot(minNormal, triPlane.n)) >= orthoEps);

            if (predicate)
            {
                if (lane < pxgCvxGetNbVerts(polyDesc))
                {
                    verts0 = pxgCvxTriScratch[warpIdx].convex.convexScaledVerts[
                        vertexData8[pxgCvxGetVRef8(polyDesc) + lane]];
                }

                const uint triEdgeMask = 0xffffffffu;
                numContactsGenerated = uint(pxgPolyClip(plane0, verts0, pxgCvxGetNbVerts(polyDesc),
                    triPlane, verts1, minNormal, contactDist, triEdgeMask, warpIdx,
                    numContactsGenerated));
            }

            faceIndex = faceIndex2;
            faceIndex2 = 0xffffffffu;
            plane0 = plane1;
        }

        // Make sure the shared memory writes are visible.
        pxgWaveBarrier();


        if (numContactsGenerated != 0u)
        {
            PxgVec3 pa = pxgVec3(0.0f, 0.0f, 0.0f);
            float sep = 0.0f;

            if (lane < numContactsGenerated)
            {
                pa = pxgVec3(pxgCvxTriContacts[warpIdx][4u * lane + 0u],
                    pxgCvxTriContacts[warpIdx][4u * lane + 1u],
                    pxgCvxTriContacts[warpIdx][4u * lane + 2u]);
                sep = pxgCvxTriContacts[warpIdx][4u * lane + 3u];
            }

            int mask = (1 << int(numContactsGenerated)) - 1;

            if (numContactsGenerated > PXG_CVX_TRI_MAX_CONTACTS)
                mask = pxgContactReduce(false, true, PXG_CVX_TRI_MAX_CONTACTS, true, pa, sep,
                    minNormal, mask, 0.0f);

            maxSeparation = (mask & (1 << int(lane))) != 0 ? sep : PXG_MAX_REAL;
            maxSeparation = WaveActiveMin(maxSeparation);

            nbOutputContacts = countbits(uint(mask));

            uint startIndex = 0u;

            if (lane == 0u)
            {
                startIndex = pxgAtomicAddU32(pTempContactIndex, nbOutputContacts);
                cvxTriContacts[convexTriPairOffset].index = startIndex;
            }

            startIndex = pxgShfl(startIndex, 0u);

            if ((startIndex + nbOutputContacts) < tempContactSize)
            {
                if ((mask & (1 << int(lane))) != 0)
                {
                    const int index = int(pxgWarpScanExclusiveMask(uint(mask), lane));

                    float4* contactBuf = (float4*)(tempConvexTriContacts + startIndex);
                    contactBuf[index] = float4(pa.x, pa.y, pa.z, sep);
                }
            }
            else
            {
                nbOutputContacts = 0u;
            }
        }

        delayContacts = delayContacts && (numContactsGenerated != 0u);
    }

    PxgConvexTriNormalAndIndex* cvxTriNI = (PxgConvexTriNormalAndIndex*)midphasePtrs.ni;
    PxgConvexTriIntermediateData* cvxTriInterm = (PxgConvexTriIntermediateData*)midphasePtrs.interm;
    uint* orderedCvxTriInterm = (uint*)midphasePtrs.orderedInterm;

    // Warp-wide reads, so every lane holds the value.
    const PxgVec3 verts2 = pxgCvxShuffleVec3(verts1, 1u);
    const PxgVec3 verts3 = pxgCvxShuffleVec3(verts1, 2u);

    if (lane == 0u)
    {
        float* cvxTriMaxDepth = (float*)midphasePtrs.maxDepth;
        cvxTriMaxDepth[convexTriPairOffset] = maxSeparation;

        if (delayContacts)
        {
            uint* convTriSecondPairPass = (uint*)midphasePtrs.secondPassPairs;
            const uint startIndex = pxgAtomicAddU32(nbSecondPassPairs, 1u);

            // The flag is based on the barycentrics of the first contact.
            const PxgVec3 pa =
                pxgVec3(pxgCvxTriContacts[warpIdx][0], pxgCvxTriContacts[warpIdx][1],
                    pxgCvxTriContacts[warpIdx][2]);

            const uint mask = pxgGetTriangleActiveMask(pa, verts1, verts2, verts3);

            convTriSecondPairPass[startIndex] = globalWarpIndex | mask;
        }

        cvxTriInterm[convexTriPairOffset].gpuTriIndex = triangleIdx;
        const uint mask = (nbOutputContacts != 0u && !delayContacts) ? 1u << 31 : 0u;
        orderedCvxTriInterm[convexTriPairOffsetPadded] = mask | triangleIdx;
    }

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;

    PxgConvexTriNormalAndIndex normalIndex;
    normalIndex.normal = minNormal;
    normalIndex.index =
        int(delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + remapCpuTriangleIdx);
    pxgConvexTriNormalAndIndexWriteWarp(cvxTriNI + convexTriPairOffset, normalIndex);
}

// ---------------------------------------------------------------------------
// foundation/PxVec3.h, PxMat33.h, PxMat34.h, PxBounds3.h helpers the box-box
// path needs. pxg_runtime.slang only mirrors the arithmetic operators.

PxgVec3 pxgCvxVec3Abs(PxgVec3 v) { return pxgVec3(abs(v.x), abs(v.y), abs(v.z)); }
float pxgCvxMaxElement(PxgVec3 v) { return max(v.x, max(v.y, v.z)); }
float pxgCvxMinElement(PxgVec3 v) { return min(v.x, min(v.y, v.z)); }

PxgVec3 pxgCvxMat33Get(PxgMat33 m, uint i) { return i == 0u ? m.column0 : (i == 1u ? m.column1 : m.column2); }

void pxgCvxMat33Set(inout PxgMat33 m, uint i, PxgVec3 v)
{
    if (i == 0u)
        m.column0 = v;
    else if (i == 1u)
        m.column1 = v;
    else
        m.column2 = v;
}

// PxMat33::transformTranspose
PxgVec3 pxgCvxMat33TransformTranspose(PxgMat33 m, PxgVec3 v)
{
    return pxgVec3(pxgDot(m.column0, v), pxgDot(m.column1, v), pxgDot(m.column2, v));
}

struct PxgCvxMat34
{
    PxgMat33 m;
    PxgVec3 p;
};

// PxMat34(const PxTransform&)
PxgCvxMat34 pxgCvxMat34FromTransform(PxgTransform t)
{
    PxgCvxMat34 r;
    r.m = pxgMat33FromQuat(t.q);
    r.p = t.p;
    return r;
}

// PxMat34::transform
PxgVec3 pxgCvxMat34Transform(PxgCvxMat34 t, PxgVec3 v)
{
    return pxgMat33Transform(t.m, v) + t.p;
}

// PxMat34::transformTranspose(const PxMat34&)
PxgCvxMat34 pxgCvxMat34TransformTranspose(PxgCvxMat34 t, PxgCvxMat34 other)
{
    PxgCvxMat34 r;
    r.m.column0 = pxgCvxMat33TransformTranspose(t.m, other.m.column0);
    r.m.column1 = pxgCvxMat33TransformTranspose(t.m, other.m.column1);
    r.m.column2 = pxgCvxMat33TransformTranspose(t.m, other.m.column2);
    r.p = pxgCvxMat33TransformTranspose(t.m, other.p - t.p);
    return r;
}

// PxBounds3::include
void pxgCvxBoundsInclude(inout PxgBounds3 b, PxgVec3 v)
{
    b.minimum = pxgMinimum(b.minimum, v);
    b.maximum = pxgMaximum(b.maximum, v);
}

// nputils.cuh: minIndex4. The source lane is taken modulo the warp width.
uint pxgCvxMinIndex4(float v, uint mask, uint threadIndexInGroup)
{
    const uint lane = WaveGetLaneIndex();

    float minV = v;

    const float minV_m1 = pxgShfl(minV, (lane - 1u) & 31u);
    if (threadIndexInGroup > 0u)
        minV = min(minV, minV_m1);

    const float minV_m2 = pxgShfl(minV, (lane - 2u) & 31u);
    if (threadIndexInGroup > 2u)
        minV = min(minV, minV_m2);

    // The last thread (idx 3) of the group knows the min; send it back to all.
    minV = pxgShfl(minV, lane | 3u);

    return firstbitlow(pxgBallot(minV == v) & mask);
}

// __all_sync / __any_sync restricted to a 4-lane group.
bool pxgCvxAllInGroup(uint groupMask, bool pred) { return (pxgBallot(pred) & groupMask) == groupMask; }
bool pxgCvxAnyInGroup(uint groupMask, bool pred) { return (pxgBallot(pred) & groupMask) != 0u; }

// ---------------------------------------------------------------------------
// cudaBox.cu

PxgVec3 pxgGetIncidentPolygon4(inout PxgVec3 faceNormal, PxgVec3 axis, PxgCvxMat34 transf1To0,
    PxgVec3 extents, uint threadIndexInGroup, uint groupStartThreadIndex, uint groupMask)
{
    float d = 0.0f;
    float absd = 0.0f;

    if (threadIndexInGroup < 3u)
    {
        // Incident face for b.
        d = pxgDot(pxgCvxMat33Get(transf1To0.m, threadIndexInGroup), axis);
        absd = abs(d);
    }

    const float s0 = (threadIndexInGroup == 0u || threadIndexInGroup == 3u) ? -1.0f : 1.0f;
    const float s1 = (threadIndexInGroup & 2u) != 0u ? 1.0f : -1.0f;

    PxgVec3 sign = pxgVec3(0.0f, 0.0f, 0.0f);

    const float absd0 = pxgShfl(absd, groupStartThreadIndex);
    const float absd1 = pxgShfl(absd, groupStartThreadIndex + 1u);
    const float absd2 = pxgShfl(absd, groupStartThreadIndex + 2u);

    if (absd0 >= absd1 && absd0 >= absd2)
    {
        // The incident face is on u0.
        sign.x = pxgShfl(d, groupStartThreadIndex) > 0.0f ? -1.0f : 1.0f;
        sign.y = s0;
        sign.z = s1;

        faceNormal = transf1To0.m.column0 * sign.x;
    }
    else if (absd1 >= absd2)
    {
        // The incident face is on u1.
        sign.y = pxgShfl(d, groupStartThreadIndex + 1u) > 0.0f ? -1.0f : 1.0f;
        sign.x = s0;
        sign.z = s1;
        faceNormal = transf1To0.m.column1 * sign.y;
    }
    else
    {
        // The incident face is on u2.
        sign.z = pxgShfl(d, groupStartThreadIndex + 2u) > 0.0f ? -1.0f : 1.0f;
        sign.x = s0;
        sign.y = s1;
        faceNormal = transf1To0.m.column2 * sign.z;
    }

    const PxgVec3 vert = pxgMul(extents, sign);

    return pxgCvxMat34Transform(transf1To0, vert);
}

bool pxgContains(uint vertsBase, uint numVerts, PxgVec3 p, PxgBounds3 bounds)
{
    if (p.x < bounds.minimum.x || p.x > bounds.maximum.x || p.y < bounds.minimum.y || p.y > bounds.maximum.y)
        return false;

    const float tx = p.x;
    const float ty = p.y;

    const float eps = 1e-6f;
    const float zero = 0.0f;
    uint intersectionPoints = 0u;

    uint i = 0u;
    uint j = numVerts - 1u;

    for (; i < numVerts; j = i++)
    {
        const float jy = pxgBoxBoxShVerts[vertsBase + j].y;
        const float iy = pxgBoxBoxShVerts[vertsBase + i].y;

        const float jx = pxgBoxBoxShVerts[vertsBase + j].x;
        const float ix = pxgBoxBoxShVerts[vertsBase + i].x;

        // If p is one of the end points we return intersect.
        const bool con0 = (tx == jx && ty == jy);
        const bool con1 = (tx == ix && ty == iy);

        if (con0 || con1)
            return true;

        const bool yflag0 = jy > ty;
        const bool yflag1 = iy > ty;

        // The ray intersects this segment only when p's y is between the two
        // segment y values.
        if (yflag0 != yflag1)
        {
            const float jix = ix - jx;
            const float jiy = iy - jy;
            const float jty = ty - jy;
            const float part1 = jty * jix;
            const float part2 = (jx + eps) * jiy;
            const float part3 = tx * jiy;

            const bool comp = jiy > zero;
            const float tmp = part1 + part2;
            const float comp1 = comp ? tmp : part3;
            const float comp2 = comp ? part3 : tmp;

            if (comp1 >= comp2)
            {
                if (intersectionPoints == 1u)
                    return false;

                intersectionPoints++;
            }
        }
    }
    return intersectionPoints > 0u;
}

PxgBounds3 pxgCalculateBounds4(PxgVec3 pt, uint syncMask)
{
    PxgBounds3 bounds;
    bounds.minimum = pt;
    bounds.maximum = pt;

    const PxgVec3 val = pxgVec3(pxgShflXor(pt.x, 1u), pxgShflXor(pt.y, 1u), pxgShflXor(pt.z, 1u));
    pxgCvxBoundsInclude(bounds, val);

    bounds.minimum = pxgMinimum(bounds.minimum,
        pxgVec3(pxgShflXor(bounds.minimum.x, 2u), pxgShflXor(bounds.minimum.y, 2u),
            pxgShflXor(bounds.minimum.z, 2u)));

    bounds.maximum = pxgMaximum(bounds.maximum,
        pxgVec3(pxgShflXor(bounds.maximum.x, 2u), pxgShflXor(bounds.maximum.y, 2u),
            pxgShflXor(bounds.maximum.z, 2u)));

    return bounds;
}

// p0 and d are in the local space of the AABB.
bool pxgIntersectSegmentAABB(PxgVec3 p0, PxgVec3 d, PxgVec3 maxV, PxgVec3 minV, out float tmin,
    out float tmax)
{
    const float eps = 1e-6f;
    const PxgVec3 absV = pxgCvxVec3Abs(d);
    const float fMax = PXG_MAX_REAL;

    float tminf = 0.0f;
    float tmaxf = 1.0f;

    const bool isParallelX = eps > absV.x;
    const bool isParallelY = eps > absV.y;
    const bool isParallelZ = eps > absV.z;

    if ((isParallelX && (p0.x > maxV.x || p0.x < minV.x)) ||
        (isParallelY && (p0.y > maxV.y || p0.y < minV.y)) ||
        (isParallelZ && (p0.z > maxV.z || p0.z < minV.z)))
        return false;

    const PxgVec3 odd = pxgVec3(1.0f / d.x, 1.0f / d.y, 1.0f / d.z);
    const PxgVec3 t1 = pxgVec3(isParallelX ? 0.0f : (minV.x - p0.x) * odd.x,
        isParallelY ? 0.0f : (minV.y - p0.y) * odd.y,
        isParallelZ ? 0.0f : (minV.z - p0.z) * odd.z);

    const PxgVec3 t2 = pxgVec3(isParallelX ? fMax : (maxV.x - p0.x) * odd.x,
        isParallelY ? fMax : (maxV.y - p0.y) * odd.y,
        isParallelZ ? fMax : (maxV.z - p0.z) * odd.z);

    const PxgVec3 tt1 = pxgMinimum(t1, t2);
    const PxgVec3 tt2 = pxgMaximum(t1, t2);

    const float ft1 = pxgCvxMaxElement(tt1);
    const float ft2 = pxgCvxMinElement(tt2);

    tminf = max(ft1, tminf);
    tmaxf = min(tmaxf, ft2);

    tmin = tminf;
    tmax = tmaxf;

    const bool con0 = tminf > tmaxf;
    const bool con1 = tminf > 1.0f;

    return !(con0 || con1);
}

// pts, faceNormal and the contact normal are in the local space of new space.
uint pxgCalculateContacts(float extentX_, float extentY_, PxgVec3 pt, uint vertsBase,
    PxgVec3 incidentFaceNormalInNew, PxgVec3 localNormal, float contactDist, uint groupMask,
    uint threadIndexInGroup, uint groupThreadStartIndex, uint localContactsBase)
{
    const float maxV = PXG_MAX_REAL;

    const float extentX = 1.00001f * extentX_;
    const float extentY = 1.00001f * extentY_;

    const float nExtentX = -extentX;
    const float nExtentY = -extentY;

    bool pPenetration = false;
    bool pArea = false;

    const PxgVec3 ext = pxgVec3(extentX, extentY, maxV);
    const PxgVec3 negExt = pxgVec3(nExtentX, nExtentY, -contactDist - 1e-7f);

    uint count = 0u;

    // Projection point of pts.
    {
        const float z = -pt.z;
        if (contactDist > z)
        {
            pPenetration = true;
            if (ext.x >= abs(pt.x) && ext.y >= abs(pt.y))
            {
                pArea = true;
                pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup] =
                    pxgVec4(pt.x, pt.y, pt.z, z);

                count = 1u;
            }
            else
            {
                pArea = false;
            }
        }
        else
        {
            pPenetration = false;
            pArea = false;
        }
    }

    // All points of A in B, so exit.
    if (pxgCvxAllInGroup(groupMask, pArea))
        return count;

    const PxgBounds3 bounds = pxgCalculateBounds4(pt, groupMask);

    bool pArea2 = false;

    {
        const float denom = incidentFaceNormalInNew.z;
        {
            const PxgVec3 q0 = pxgVec3((threadIndexInGroup == 0u || threadIndexInGroup == 3u) ? -extentX : extentX,
                (threadIndexInGroup & 2u) != 0u ? -extentY : extentY, 0.0f);

            float t = 0.0f;

            if (pxgContains(vertsBase, 4u, q0, bounds))
            {
                const float nom = pxgDot(incidentFaceNormalInNew, pxgBoxBoxShVerts[vertsBase] - q0);
                t = nom / denom;

                if (contactDist > (-t))
                {
                    pArea2 = true;
                    pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + count * 4u] =
                        pxgVec4(q0.x, q0.y, t, -t);

                    count++;
                }
            }
        }
    }

    // All points of B inside A, so exit.
    if (pxgCvxAllInGroup(groupMask, pArea2))
        return count;

    {
        const uint rStart = threadIndexInGroup;
        const uint rEnd = (threadIndexInGroup + 1u) & 3u;
        const PxgVec3 p0 = pxgBoxBoxShVerts[vertsBase + rStart];
        const PxgVec3 p1 = pxgBoxBoxShVerts[vertsBase + rEnd];

        const bool pPenStart = pxgShfl(uint(pPenetration), groupThreadStartIndex + rStart) != 0u;
        const bool pPenEnd = pxgShfl(uint(pPenetration), groupThreadStartIndex + rEnd) != 0u;
        const bool pAreaStart = pxgShfl(uint(pArea), groupThreadStartIndex + rStart) != 0u;
        const bool pAreaEnd = pxgShfl(uint(pArea), groupThreadStartIndex + rEnd) != 0u;

        if (pPenStart || pPenEnd)
        {
            const bool con0 = pPenStart && pAreaStart;
            const bool con1 = pPenEnd && pAreaEnd;
            if (!(con0 && con1))
            {
                // Intersect the t value with the x plane.
                const PxgVec3 p0p1 = p1 - p0;

                float tmin, tmax;
                if (pxgIntersectSegmentAABB(p0, p0p1, ext, negExt, tmin, tmax))
                {
                    if (!con0)
                    {
                        const PxgVec3 intersectP = p0 + p0p1 * tmin;
                        pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + count * 4u] =
                            pxgVec4(intersectP.x, intersectP.y, intersectP.z, -intersectP.z);
                        count++;
                    }
                    if (!con1)
                    {
                        const PxgVec3 intersectP = p0 + p0p1 * tmax;
                        pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + count * 4u] =
                            pxgVec4(intersectP.x, intersectP.y, intersectP.z, -intersectP.z);
                        count++;
                    }
                }
            }
        }
    }

    return count;
}

// Given a winning edge pair (ua_i of box0, ub_j of box1), emit a single
// world-space edge-edge contact at the midpoint of the closest points on the two
// edges. Normal = -(ua x ub) normalized, oriented box1 -> box0 to match PhysX's
// face-face `mtd` convention (impulse separates box0 along +normal).
//
// Called only by thread 0 of a 4-thread group; other threads produce 0.
PxgVec4 pxgComputeEdgeEdgeContactWorld(PxgVec3 box0Extent, PxgVec3 box1Extent, PxgCvxMat34 transform0,
    PxgCvxMat34 transform1, uint uaIdx, uint ubIdx, float edgeMargin, float contactDist,
    out PxgVec3 outNormalWorld)
{
    const PxgVec3 uaAxis = pxgCvxMat33Get(transform0.m, uaIdx); // unit
    const PxgVec3 ubAxis = pxgCvxMat33Get(transform1.m, ubIdx); // unit

    // Unit axis along ua x ub, oriented box0 -> box1 for closest-edge selection.
    PxgVec3 dir01 = pxgCross(uaAxis, ubAxis);
    const float mag2 = pxgMagnitudeSquared(dir01);
    if (mag2 < 1e-6f)
    {
        // Edges parallel or nearly parallel: degenerate, signal the caller to fall through.
        outNormalWorld = pxgVec3(0.0f, 1.0f, 0.0f);
        return pxgVec4(0.0f, 0.0f, 0.0f, PXG_MAX_REAL);
    }
    // Match the CPU reference (intrinsics::recipSqrt == 1.0f / sqrt(a)); rsqrt() is a lower
    // precision vendor-specific approximation whose ULP error differs between IHVs.
    dir01 = dir01 * (1.0f / sqrt(mag2));
    if (pxgDot(dir01, transform1.p - transform0.p) < 0.0f)
        dir01 = -dir01;
    // PhysX contact normal convention (matching `mtd` in pxgDoBoxBoxGenerateContacts): box1 -> box0.
    outNormalWorld = -dir01;

    // Out of box0's 4 edges parallel to uaAxis, pick the one on the +dir01 side
    // (closest to box1). Analogously for box1, pick the edge on the -dir01 side.
    const uint ja = (uaIdx == 0u) ? 1u : ((uaIdx == 1u) ? 2u : 0u);
    const uint ka = (uaIdx == 0u) ? 2u : ((uaIdx == 1u) ? 0u : 1u);
    const uint jb = (ubIdx == 0u) ? 1u : ((ubIdx == 1u) ? 2u : 0u);
    const uint kb = (ubIdx == 0u) ? 2u : ((ubIdx == 1u) ? 0u : 1u);
    const PxgVec3 axJa = pxgCvxMat33Get(transform0.m, ja);
    const PxgVec3 axKa = pxgCvxMat33Get(transform0.m, ka);
    const PxgVec3 axJb = pxgCvxMat33Get(transform1.m, jb);
    const PxgVec3 axKb = pxgCvxMat33Get(transform1.m, kb);
    const float exA = pxgGet(box0Extent, uaIdx);
    const float exB = pxgGet(box1Extent, ubIdx);

    const float exJa = pxgGet(box0Extent, ja);
    const float exKa = pxgGet(box0Extent, ka);
    const float exJb = pxgGet(box1Extent, jb);
    const float exKb = pxgGet(box1Extent, kb);
    const float sJa = (pxgDot(dir01, axJa) >= 0.0f) ? exJa : -exJa;
    const float sKa = (pxgDot(dir01, axKa) >= 0.0f) ? exKa : -exKa;
    const float sJb = (pxgDot(dir01, axJb) <= 0.0f) ? exJb : -exJb;
    const float sKb = (pxgDot(dir01, axKb) <= 0.0f) ? exKb : -exKb;

    const PxgVec3 off0 = axJa * sJa + axKa * sKa;
    const PxgVec3 off1 = axJb * sJb + axKb * sKb;

    // Parameterise each edge as start + s*dir with s in [0, 1].
    const PxgVec3 dir0 = uaAxis * (2.0f * exA);
    const PxgVec3 dir1 = ubAxis * (2.0f * exB);
    const PxgVec3 start0 = transform0.p + off0 - uaAxis * exA;
    const PxgVec3 start1 = transform1.p + off1 - ubAxis * exB;

    float s, t;
    pxgDistanceSegmentSegmentSquared(start0, dir0, start1, dir1, s, t);

    const PxgVec3 c0 = start0 + dir0 * s;
    const PxgVec3 c1 = start1 + dir1 * t;
    const PxgVec3 contactPoint = (c0 + c1) * 0.5f;
    // Exact signed separation along unit dir01 (< 0 for interpenetration, > 0 for gap).
    const float separation = pxgDot(c1 - c0, dir01);
    if (separation > contactDist)
        return pxgVec4(0.0f, 0.0f, 0.0f, PXG_MAX_REAL);

    return pxgVec4(contactPoint.x, contactPoint.y, contactPoint.z, separation);
}

static const uint PXG_BOXBOX_NUM_WARPS = 2u;

groupshared PxgVec4 pxgBoxBoxTempBuff[PXG_BOXBOX_NUM_WARPS * 32u * 3u];
groupshared PxgVec3 pxgBoxBoxShVerts[32u * PXG_BOXBOX_NUM_WARPS];

uint pxgDoBoxBoxGenerateContacts(PxgVec3 box0Extent, PxgVec3 box1Extent, PxgCvxMat34 transform0,
    PxgCvxMat34 transform1, float contactDist, out PxgVec3 normal,
    uint threadIndexInGroup, uint groupMask, uint blockThreadId)
{
    // 4 threads per pair.
    const uint groupStartIndex = WaveGetLaneIndex() & (~3u);
    const uint sharedVertsBase = blockThreadId & (~3u);

    const uint localContactsBase = sharedVertsBase * 3u;

    const PxgCvxMat34 transform1To0 = pxgCvxMat34TransformTranspose(transform0, transform1);
    const PxgMat33 rot1To0 = transform1To0.m;
    const PxgMat33 rot0To1 = pxgMat33Transpose(rot1To0);

    const PxgVec3 uEps = pxgVec3(1e-6f, 1e-6f, 1e-6f);

    float t = 0.0f;
    PxgVec3 col = pxgVec3(0.0f, 0.0f, 0.0f);

    float ea = 0.0f;
    float eb = 0.0f;

    if (threadIndexInGroup < 3u)
    {
        t = pxgGet(transform1To0.p, threadIndexInGroup);
        col = pxgCvxMat33Get(rot1To0, threadIndexInGroup);

        const PxgVec3 absV = pxgCvxVec3Abs(pxgCvxMat33Get(rot0To1, threadIndexInGroup)) + uEps;
        pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup] =
            pxgVec4(absV.x, absV.y, absV.z, 0.0f);
        ea = pxgGet(box0Extent, threadIndexInGroup);
        eb = pxgGet(box1Extent, threadIndexInGroup);
    }

    GroupMemoryBarrierWithGroupSync();

    float sign = 0.0f;
    float minOverlap = PXG_MAX_REAL;

    float ra = 0.0f;
    float rb = 0.0f;
    float radiusSum = PXG_MAX_REAL;

    float s = 0.0f;
    float overlap = 1.0f;

    if (threadIndexInGroup < 3u)
    {
        const PxgVec4 a4 = pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup];
        rb = pxgDot(pxgVec3(a4.x, a4.y, a4.z), box1Extent);

        radiusSum = ea + rb;
        s = t;
        overlap = radiusSum - abs(s) + contactDist;
    }

    bool activePair = !pxgCvxAnyInGroup(groupMask, 0.0f > overlap);

    sign = s;
    minOverlap = overlap;
    uint feature = threadIndexInGroup;

    const PxgVec3 abs1To0Col = pxgCvxVec3Abs(col) + uEps;

    // ub0
    if (activePair && threadIndexInGroup < 3u)
    {
        s = pxgDot(transform1To0.p, pxgCvxMat33Get(rot1To0, threadIndexInGroup));

        ra = pxgDot(abs1To0Col, box0Extent);

        radiusSum = ra + eb;
        overlap = radiusSum - abs(s) + contactDist;
    }

    if (activePair && pxgCvxAnyInGroup(groupMask, 0.0f > overlap))
        activePair = false;

    if (minOverlap > overlap)
    {
        minOverlap = overlap;
        sign = s;
        feature += 3u;
    }

    // Each thread tracks the smallest edge-axis margin it has seen. ubIdx is
    // implicitly threadIndexInGroup; uaIdx is the block (0..2).
    float bestEdgeMarginT = PXG_MAX_REAL;
    uint bestEdgeUaIdxT = 0u;

    float absSign = 0.0f;

    // ua0 X ub0
    if (activePair && threadIndexInGroup < 3u)
    {
        // B into A's space, ua0Xub0[0,-b3, b2]
        absSign = abs((col.y * transform1To0.p.z) - (col.z * transform1To0.p.y));

        const float vtemp0 = abs1To0Col.z * box0Extent.y;
        const float vtemp1 = abs1To0Col.y * box0Extent.z;
        ra = vtemp0 + vtemp1;

        // A into B's space, ua0Xub0[0, a3, -a2]
        const PxgVec4 abs0 = pxgBoxBoxTempBuff[localContactsBase + 0u];
        const float vtemp01 = pxgGet(pxgVec3(abs0.x, abs0.y, abs0.z), threadIndexInGroup == 2u ? 1u : 2u) * pxgGet(box1Extent, threadIndexInGroup == 0u ? 1u : 0u);
        const float vtemp02 = pxgGet(pxgVec3(abs0.x, abs0.y, abs0.z), threadIndexInGroup == 0u ? 1u : 0u) * pxgGet(box1Extent, threadIndexInGroup == 2u ? 1u : 2u);
        rb = vtemp01 + vtemp02;
        radiusSum = ra + rb + contactDist;

        // Block tests ua0 x ub[threadIdx]; compare unit-length edge overlap margin.
        const float lenSq = col.y * col.y + col.z * col.z;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 0u;
            }
        }
    }
    if (activePair && pxgCvxAnyInGroup(groupMask, absSign > radiusSum))
        activePair = false;

    // ua1 X ub0
    if (activePair && threadIndexInGroup < 3u)
    {
        // B into A's space, ua1Xub0[b3, 0, -b1]
        absSign = abs((col.z * transform1To0.p.x) - (col.x * transform1To0.p.z));

        const float vtemp0 = abs1To0Col.z * box0Extent.x;
        const float vtemp1 = abs1To0Col.x * box0Extent.z;
        ra = vtemp0 + vtemp1;

        const PxgVec4 abs1 = pxgBoxBoxTempBuff[localContactsBase + 1u];
        const float vtemp01 = pxgGet(pxgVec3(abs1.x, abs1.y, abs1.z), threadIndexInGroup == 2u ? 1u : 2u) * pxgGet(box1Extent, threadIndexInGroup == 0u ? 1u : 0u);
        const float vtemp02 = pxgGet(pxgVec3(abs1.x, abs1.y, abs1.z), threadIndexInGroup == 0u ? 1u : 0u) * pxgGet(box1Extent, threadIndexInGroup == 2u ? 1u : 2u);
        rb = vtemp01 + vtemp02;

        radiusSum = ra + rb + contactDist;

        const float lenSq = col.x * col.x + col.z * col.z;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 1u;
            }
        }
    }
    if (activePair && pxgCvxAnyInGroup(groupMask, absSign > radiusSum))
        activePair = false;

    // ua2 X ub0
    if (activePair && threadIndexInGroup < 3u)
    {
        absSign = abs((col.x * transform1To0.p.y) - (col.y * transform1To0.p.x));

        const float vtemp0 = abs1To0Col.y * box0Extent.x;
        const float vtemp1 = abs1To0Col.x * box0Extent.y;
        ra = vtemp0 + vtemp1;

        const PxgVec4 abs2 = pxgBoxBoxTempBuff[localContactsBase + 2u];
        const float vtemp01 = pxgGet(pxgVec3(abs2.x, abs2.y, abs2.z), threadIndexInGroup == 2u ? 1u : 2u) * pxgGet(box1Extent, threadIndexInGroup == 0u ? 1u : 0u);
        const float vtemp02 = pxgGet(pxgVec3(abs2.x, abs2.y, abs2.z), threadIndexInGroup == 0u ? 1u : 0u) * pxgGet(box1Extent, threadIndexInGroup == 2u ? 1u : 2u);
        rb = vtemp01 + vtemp02;

        radiusSum = ra + rb + contactDist;

        const float lenSq = col.x * col.x + col.y * col.y;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 2u;
            }
        }
    }
    if (activePair && pxgCvxAnyInGroup(groupMask, absSign > radiusSum))
        activePair = false;

    PxgCvxMat34 newTransformV;
    PxgVec3 incidentFaceNormalInNew = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 localNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 point = pxgVec3(0.0f, 0.0f, 0.0f);
    float e0 = 0.0f;
    float e1 = 0.0f;
    normal = pxgVec3(0.0f, 0.0f, 0.0f);

    if (activePair)
    {
        const float min0 = pxgShfl(minOverlap, groupStartIndex);
        const float min1 = pxgShfl(minOverlap, groupStartIndex + 1u);
        const float min2 = pxgShfl(minOverlap, groupStartIndex + 2u);

        if (min0 <= min1 && min0 <= min2)
        {
            feature = pxgShfl(feature, groupStartIndex);
            sign = pxgShfl(sign, groupStartIndex);
        }
        else if (min1 <= min2)
        {
            feature = pxgShfl(feature, groupStartIndex + 1u);
            sign = pxgShfl(sign, groupStartIndex + 1u);
        }
        else
        {
            feature = pxgShfl(feature, groupStartIndex + 2u);
            sign = pxgShfl(sign, groupStartIndex + 2u);
        }

        // Now all threads in the group have the same feature and sign values.
        PxgVec3 mtd = pxgVec3(0.0f, 0.0f, 0.0f);

        const PxgVec3 axis00 = transform0.m.column0;
        const PxgVec3 axis01 = transform0.m.column1;
        const PxgVec3 axis02 = transform0.m.column2;
        const PxgVec3 axis10 = transform1.m.column0;
        const PxgVec3 axis11 = transform1.m.column1;
        const PxgVec3 axis12 = transform1.m.column2;

        switch (feature)
        {
        case 0u: // ua0
        {
            if (0.0f >= sign)
            {
                mtd = axis00;
                newTransformV.m.column0 = -axis02;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = axis00;
            }
            else
            {
                const PxgVec3 nAxis00 = -axis00;
                mtd = nAxis00;
                newTransformV.m.column0 = axis02;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = nAxis00;
            }
            newTransformV.p = transform0.p - mtd * box0Extent.x;
            e0 = box0Extent.z;
            e1 = box0Extent.y;
            break;
        }
        case 1u: // ua1
        {
            if (0.0f >= sign)
            {
                mtd = axis01;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = -axis02;
                newTransformV.m.column2 = axis01;
            }
            else
            {
                const PxgVec3 nAxis01 = -axis01;
                mtd = nAxis01;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = axis02;
                newTransformV.m.column2 = nAxis01;
            }
            newTransformV.p = transform0.p - mtd * box0Extent.y;
            e0 = box0Extent.x;
            e1 = box0Extent.z;
            break;
        }
        case 2u: // ua2
        {
            if (0.0f >= sign)
            {
                mtd = axis02;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = axis02;
            }
            else
            {
                const PxgVec3 nAxis02 = -axis02;
                mtd = nAxis02;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = -axis01;
                newTransformV.m.column2 = nAxis02;
            }

            newTransformV.p = transform0.p - mtd * box0Extent.z;
            e0 = box0Extent.x;
            e1 = box0Extent.y;

            break;
        }
        case 3u: // ub0
        {
            if (0.0f >= sign)
            {
                mtd = axis10;
                newTransformV.m.column0 = axis12;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = -axis10;
            }
            else
            {
                mtd = -axis10;
                newTransformV.m.column0 = -axis12;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = axis10;
            }

            newTransformV.p = transform1.p + mtd * box1Extent.x;

            e0 = box1Extent.z;
            e1 = box1Extent.y;

            break;
        }
        case 4u: // ub1
        {
            if (0.0f >= sign)
            {
                mtd = axis11;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = axis12;
                newTransformV.m.column2 = -axis11;
            }
            else
            {
                mtd = -axis11;

                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = -axis12;
                newTransformV.m.column2 = axis11;
            }

            newTransformV.p = transform1.p + mtd * box1Extent.y;

            e0 = box1Extent.x;
            e1 = box1Extent.z;

            break;
        }
        case 5u: // ub2
        {
            if (0.0f >= sign)
            {
                mtd = axis12;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = -axis11;
                newTransformV.m.column2 = -axis12;
            }
            else
            {
                mtd = -axis12;

                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = axis12;
            }

            newTransformV.p = transform1.p + mtd * box1Extent.z;

            e0 = box1Extent.x;
            e1 = box1Extent.y;

            break;
        }
        default:
            activePair = false;
            break;
        }

        if (activePair)
        {
            const PxgCvxMat34 transform1ToNew =
                pxgCvxMat34TransformTranspose(newTransformV, feature < 3u ? transform1 : transform0);
            localNormal = pxgCvxMat33TransformTranspose(newTransformV.m, mtd);
            point = pxgGetIncidentPolygon4(incidentFaceNormalInNew,
                feature < 3u ? -localNormal : localNormal, transform1ToNew,
                feature < 3u ? box1Extent : box0Extent, threadIndexInGroup, groupStartIndex, groupMask);

            pxgBoxBoxShVerts[blockThreadId] = point;

            normal = mtd;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint totalContacts = 0u;
    uint count = 0u;
    bool edgeEdgeWon = false;
    PxgVec4 origContacts0 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    PxgVec4 origContacts1 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    PxgVec4 origContacts2 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);

    if (activePair)
    {
        // Every thread stores up to 3 contacts here:
        // pxgBoxBoxTempBuff[localContactsBase + 4*contactNbOfThread + threadIndexInGroup].
        count = pxgCalculateContacts(e0, e1, point, sharedVertsBase,
            incidentFaceNormalInNew, localNormal, contactDist, groupMask, threadIndexInGroup,
            groupStartIndex, localContactsBase);

        // Fallback: if face-face clipping produced 0 contacts across the whole group
        // but SAT already confirmed the pair is overlapping, emit one edge-edge
        // contact at the closest points of the winning edge pair.
        uint groupContactCount = count;
        groupContactCount += pxgShflXor(groupContactCount, 1u);
        groupContactCount += pxgShflXor(groupContactCount, 2u);
        if (groupContactCount == 0u)
        {
            // Resolve the winning edge pair now that we know we need it.
            const float em0 = pxgShfl(bestEdgeMarginT, groupStartIndex);
            const float em1 = pxgShfl(bestEdgeMarginT, groupStartIndex + 1u);
            const float em2 = pxgShfl(bestEdgeMarginT, groupStartIndex + 2u);
            uint winUb = 0u;
            float winEdgeMargin = em0;
            if (em1 < winEdgeMargin)
            {
                winUb = 1u;
                winEdgeMargin = em1;
            }
            if (em2 < winEdgeMargin)
            {
                winUb = 2u;
                winEdgeMargin = em2;
            }
            const uint winUa = pxgShfl(bestEdgeUaIdxT, groupStartIndex + winUb);

            PxgVec4 worldContact = pxgVec4(0.0f, 0.0f, 0.0f, PXG_MAX_REAL);
            PxgVec3 worldNormal = pxgVec3(0.0f, 1.0f, 0.0f);
            if (threadIndexInGroup == 0u && winEdgeMargin < PXG_MAX_REAL)
            {
                worldContact = pxgComputeEdgeEdgeContactWorld(box0Extent, box1Extent, transform0,
                    transform1, winUa, winUb, winEdgeMargin, contactDist, worldNormal);
            }
            const float wBroadcast = pxgShfl(worldContact.w, groupStartIndex);
            if (wBroadcast < PXG_MAX_REAL)
            {
                normal = pxgVec3(pxgShfl(worldNormal.x, groupStartIndex),
                    pxgShfl(worldNormal.y, groupStartIndex), pxgShfl(worldNormal.z, groupStartIndex));
                if (threadIndexInGroup == 0u)
                    pxgBoxBoxTempBuff[localContactsBase + 0u] = worldContact;
                totalContacts = 1u;
                edgeEdgeWon = true;
            }
        }

        if (!edgeEdgeWon)
        {
            // Now every thread has between zero and three contacts.
            // runningContacts is the inclusive cumulative sum of count for the group.
            uint runningContacts = count;
            {
                const uint c0 = pxgShfl(count, (WaveGetLaneIndex() - 1u) & 31u);
                if (threadIndexInGroup > 0u)
                    runningContacts += c0;

                const uint c1 = pxgShfl(runningContacts, (WaveGetLaneIndex() - 2u) & 31u);
                if (threadIndexInGroup > 1u)
                    runningContacts += c1;
            }
            totalContacts = pxgShfl(runningContacts, WaveGetLaneIndex() | 3u);

            // origContacts are the contacts of this thread in local space.
            origContacts0 = pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + 0u];
            origContacts1 = pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + 4u];
            origContacts2 = pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup + 8u];
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const bool doReduce = activePair && !edgeEdgeWon && totalContacts > PXG_MAX_NUM_POINTS_PER_CONTACT_PATCH;
    if (activePair && !edgeEdgeWon && totalContacts <= PXG_MAX_NUM_POINTS_PER_CONTACT_PATCH)
    {
        uint runningContacts = count;
        {
            const uint c0 = pxgShfl(count, (WaveGetLaneIndex() - 1u) & 31u);
            if (threadIndexInGroup > 0u)
                runningContacts += c0;

            const uint c1 = pxgShfl(runningContacts, (WaveGetLaneIndex() - 2u) & 31u);
            if (threadIndexInGroup > 1u)
                runningContacts += c1;
        }
        // Store all contacts, every thread its own (zero to three), transformed
        // back into global space.
        for (uint i = 0u; i < count; i++)
        {
            const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
            const PxgVec3 transformedContact = pxgCvxMat34Transform(newTransformV, pxgVec3(oc.x, oc.y, oc.z));
            pxgBoxBoxTempBuff[localContactsBase + runningContacts - count + i] =
                pxgVec4(transformedContact.x, transformedContact.y, transformedContact.z, oc.w);
        }
    }

    // Contact reduction step 1: find then store the deepest contact at position 0.
    if (doReduce)
    {
        uint deepestContactIdxThisThread = 0xffffffffu;
        float deepestContactThisThread = PXG_MAX_REAL;
        for (uint i = 0u; i < count; i++)
        {
            const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
            if (oc.w < deepestContactThisThread)
            {
                deepestContactIdxThisThread = i;
                deepestContactThisThread = oc.w;
            }
        }
        const uint deepestIdx = pxgCvxMinIndex4(deepestContactThisThread, groupMask, threadIndexInGroup);
        if ((WaveGetLaneIndex() & 31u) == deepestIdx)
        {
            pxgBoxBoxTempBuff[localContactsBase + 0u] = deepestContactIdxThisThread == 0u ? origContacts0 :
                (deepestContactIdxThisThread == 1u ? origContacts1 : origContacts2);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    PxgVec3 deepestPt = pxgVec3(0.0f, 0.0f, 0.0f);
    if (doReduce)
    {
        const PxgVec4 d0 = pxgBoxBoxTempBuff[localContactsBase + 0u];
        deepestPt = pxgVec3(d0.x, d0.y, d0.z);

        // Contact reduction step 2: find then store the point furthest away from the deepest.
        const PxgVec3 deepestPtPlane =
            deepestPt - incidentFaceNormalInNew * pxgDot(deepestPt, incidentFaceNormalInNew);

        uint furthestContactIdxThisThread = 0xffffffffu;
        float furthestContactThisThread = -PXG_MAX_REAL;
        for (uint i = 0u; i < count; i++)
        {
            const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
            const float distSq =
                pxgMagnitudeSquared(deepestPtPlane - pxgVec3(oc.x, oc.y, oc.z));
            if (distSq > furthestContactThisThread)
            {
                furthestContactIdxThisThread = i;
                furthestContactThisThread = distSq;
            }
        }
        const uint furthestIdx =
            pxgCvxMinIndex4(-furthestContactThisThread, groupMask, threadIndexInGroup);
        if ((WaveGetLaneIndex() & 31u) == furthestIdx)
        {
            pxgBoxBoxTempBuff[localContactsBase + 1u] = furthestContactIdxThisThread == 0u ? origContacts0 :
                (furthestContactIdxThisThread == 1u ? origContacts1 : origContacts2);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (doReduce)
    {
        const PxgVec4 d1 = pxgBoxBoxTempBuff[localContactsBase + 1u];
        const PxgVec3 furthestPt = pxgVec3(d1.x, d1.y, d1.z);

        // Contact reduction step 3: two points furthest to either side of line in plane.
        const PxgVec3 dir = pxgCross(incidentFaceNormalInNew, furthestPt - deepestPt);

        uint maxIdxThisThread = 0xffffffffu;
        uint minIdxThisThread = 0xffffffffu;
        float maxThisThread = -PXG_MAX_REAL;
        float minThisThread = PXG_MAX_REAL;
        for (uint i = 0u; i < count; i++)
        {
            const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
            const float dist = pxgDot(dir, pxgVec3(oc.x, oc.y, oc.z) - deepestPt);
            if (dist > maxThisThread)
            {
                maxIdxThisThread = i;
                maxThisThread = dist;
            }
            if (dist < minThisThread)
            {
                minIdxThisThread = i;
                minThisThread = dist;
            }
        }
        const uint minIdx = pxgCvxMinIndex4(minThisThread, groupMask, threadIndexInGroup);
        const uint maxIdx = pxgCvxMinIndex4(-maxThisThread, groupMask, threadIndexInGroup);

        if ((WaveGetLaneIndex() & 31u) == minIdx)
        {
            pxgBoxBoxTempBuff[localContactsBase + 2u] = minIdxThisThread == 0u ? origContacts0 :
                (minIdxThisThread == 1u ? origContacts1 : origContacts2);
        }
        if ((WaveGetLaneIndex() & 31u) == maxIdx)
        {
            pxgBoxBoxTempBuff[localContactsBase + 3u] = maxIdxThisThread == 0u ? origContacts0 :
                (maxIdxThisThread == 1u ? origContacts1 : origContacts2);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (doReduce)
    {
        // Step 4: Exactly 4 contacts are stored; convert them into global space.
        totalContacts = 4u;
        const PxgVec4 localSpaceContact = pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup];
        const PxgVec3 transformed =
            pxgCvxMat34Transform(newTransformV, pxgVec3(localSpaceContact.x, localSpaceContact.y, localSpaceContact.z));
        pxgBoxBoxTempBuff[localContactsBase + threadIndexInGroup] =
            pxgVec4(transformed.x, transformed.y, transformed.z, localSpaceContact.w);
    }

    return activePair ? totalContacts : 0u;
}

#if PXG_WGSL
groupshared uint pxgBox4Scratch[64];
groupshared PxgVec4 pxgBoxBoxTempBuffWgsl[192];
groupshared PxgVec3 pxgBoxBoxShVertsWgsl[64];

uint pxgBox4ShflU(uint value, uint srcLane, uint pairSlot, uint lane)
{
    const uint sBase = pairSlot * 4u;
    pxgBox4Scratch[sBase + lane] = value;
    GroupMemoryBarrierWithGroupSync();
    const uint result = pxgBox4Scratch[sBase + (srcLane & 3u)];
    GroupMemoryBarrierWithGroupSync();
    return result;
}

float pxgBox4ShflF(float value, uint srcLane, uint pairSlot, uint lane)
{
    return asfloat(pxgBox4ShflU(asuint(value), srcLane, pairSlot, lane));
}

uint pxgBox4ShflXorU(uint value, uint mask, uint pairSlot, uint lane)
{
    return pxgBox4ShflU(value, lane ^ mask, pairSlot, lane);
}

float pxgBox4ShflXorF(float value, uint mask, uint pairSlot, uint lane)
{
    return pxgBox4ShflF(value, lane ^ mask, pairSlot, lane);
}

uint pxgBox4Ballot(bool pred, uint pairSlot, uint lane)
{
    const uint sBase = pairSlot * 4u;
    pxgBox4Scratch[sBase + lane] = pred ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    const uint mask =
        (pxgBox4Scratch[sBase + 0u] != 0u ? 1u : 0u) |
        (pxgBox4Scratch[sBase + 1u] != 0u ? 2u : 0u) |
        (pxgBox4Scratch[sBase + 2u] != 0u ? 4u : 0u) |
        (pxgBox4Scratch[sBase + 3u] != 0u ? 8u : 0u);
    GroupMemoryBarrierWithGroupSync();
    return mask;
}

bool pxgBox4All(bool pred, uint pairSlot, uint lane) { return pxgBox4Ballot(pred, pairSlot, lane) == 0xfu; }
bool pxgBox4Any(bool pred, uint pairSlot, uint lane) { return pxgBox4Ballot(pred, pairSlot, lane) != 0u; }

bool pxgBox64Any(bool pred, uint fullTid)
{
    pxgBox4Scratch[fullTid] = pred ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    if (fullTid < 8u)
    {
        uint m = 0u;
        [unroll]
        for (uint k = 0u; k < 8u; ++k)
            m |= pxgBox4Scratch[fullTid * 8u + k];
        pxgBox4Scratch[fullTid] = m;
    }
    GroupMemoryBarrierWithGroupSync();
    uint anyVal = 0u;
    if (fullTid == 0u)
    {
        anyVal = pxgBox4Scratch[0] | pxgBox4Scratch[1] | pxgBox4Scratch[2] | pxgBox4Scratch[3] |
                 pxgBox4Scratch[4] | pxgBox4Scratch[5] | pxgBox4Scratch[6] | pxgBox4Scratch[7];
    }
    return pxgWgUniform(anyVal) != 0u;
}

uint pxgBox4MinIndex4(float v, uint pairSlot, uint lane)
{
    const uint sBase = pairSlot * 4u;
    pxgBox4Scratch[sBase + lane] = asuint(v);
    GroupMemoryBarrierWithGroupSync();
    const float v0 = asfloat(pxgBox4Scratch[sBase + 0u]);
    const float v1 = asfloat(pxgBox4Scratch[sBase + 1u]);
    const float v2 = asfloat(pxgBox4Scratch[sBase + 2u]);
    const float v3 = asfloat(pxgBox4Scratch[sBase + 3u]);
    GroupMemoryBarrierWithGroupSync();
    const float minV = min(min(v0, v1), min(v2, v3));
    if (v0 == minV) return 0u;
    if (v1 == minV) return 1u;
    if (v2 == minV) return 2u;
    return 3u;
}

PxgVec3 pxgGetIncidentPolygon4Wgsl(inout PxgVec3 faceNormal, PxgVec3 axis, PxgCvxMat34 transf1To0,
    PxgVec3 extents, uint pairSlot, uint lane)
{
    float d = 0.0f;
    if (lane < 3u)
        d = pxgDot(pxgCvxMat33Get(transf1To0.m, lane), axis);

    const uint sBase = pairSlot * 4u;
    pxgBox4Scratch[sBase + lane] = asuint(d);
    GroupMemoryBarrierWithGroupSync();
    const float d0 = asfloat(pxgBox4Scratch[sBase + 0u]);
    const float d1 = asfloat(pxgBox4Scratch[sBase + 1u]);
    const float d2 = asfloat(pxgBox4Scratch[sBase + 2u]);
    GroupMemoryBarrierWithGroupSync();

    const float absd0 = abs(d0);
    const float absd1 = abs(d1);
    const float absd2 = abs(d2);

    const float s0 = (lane == 0u || lane == 3u) ? -1.0f : 1.0f;
    const float s1 = (lane & 2u) != 0u ? 1.0f : -1.0f;

    PxgVec3 sign = pxgVec3(0.0f, 0.0f, 0.0f);
    if (absd0 >= absd1 && absd0 >= absd2)
    {
        sign.x = d0 > 0.0f ? -1.0f : 1.0f;
        sign.y = s0;
        sign.z = s1;
        faceNormal = transf1To0.m.column0 * sign.x;
    }
    else if (absd1 >= absd2)
    {
        sign.y = d1 > 0.0f ? -1.0f : 1.0f;
        sign.x = s0;
        sign.z = s1;
        faceNormal = transf1To0.m.column1 * sign.y;
    }
    else
    {
        sign.z = d2 > 0.0f ? -1.0f : 1.0f;
        sign.x = s0;
        sign.y = s1;
        faceNormal = transf1To0.m.column2 * sign.z;
    }

    return pxgCvxMat34Transform(transf1To0, pxgMul(extents, sign));
}

bool pxgContainsWgsl(uint numVerts, PxgVec3 p, PxgBounds3 bounds, uint pairSlot)
{
    if (p.x < bounds.minimum.x || p.x > bounds.maximum.x || p.y < bounds.minimum.y || p.y > bounds.maximum.y)
        return false;

    const uint vBase = pairSlot * 4u;
    const float tx = p.x;
    const float ty = p.y;
    const float eps = 1e-6f;
    uint intersectionPoints = 0u;
    uint i = 0u;
    uint j = numVerts - 1u;

    for (; i < numVerts; j = i++)
    {
        const float jy = pxgBoxBoxShVertsWgsl[vBase + j].y;
        const float iy = pxgBoxBoxShVertsWgsl[vBase + i].y;
        const float jx = pxgBoxBoxShVertsWgsl[vBase + j].x;
        const float ix = pxgBoxBoxShVertsWgsl[vBase + i].x;

        if ((tx == jx && ty == jy) || (tx == ix && ty == iy))
            return true;

        if ((jy > ty) != (iy > ty))
        {
            const float jix = ix - jx;
            const float jiy = iy - jy;
            const float jty = ty - jy;
            const float part3 = tx * jiy;
            const float tmp = jty * jix + (jx + eps) * jiy;
            const bool comp = jiy > 0.0f;
            const float comp1 = comp ? tmp : part3;
            const float comp2 = comp ? part3 : tmp;
            if (comp1 >= comp2)
            {
                if (intersectionPoints == 1u)
                    return false;
                intersectionPoints++;
            }
        }
    }
    return intersectionPoints > 0u;
}

PxgBounds3 pxgCalculateBounds4Wgsl(uint pairSlot)
{
    const uint vBase = pairSlot * 4u;
    const PxgVec3 v0 = pxgBoxBoxShVertsWgsl[vBase + 0u];
    const PxgVec3 v1 = pxgBoxBoxShVertsWgsl[vBase + 1u];
    const PxgVec3 v2 = pxgBoxBoxShVertsWgsl[vBase + 2u];
    const PxgVec3 v3 = pxgBoxBoxShVertsWgsl[vBase + 3u];
    PxgBounds3 bounds;
    bounds.minimum = pxgMinimum(pxgMinimum(v0, v1), pxgMinimum(v2, v3));
    bounds.maximum = pxgMaximum(pxgMaximum(v0, v1), pxgMaximum(v2, v3));
    return bounds;
}

uint pxgCalculateContactsWgsl(float extentX_, float extentY_, PxgVec3 pt,
    PxgVec3 incidentFaceNormalInNew, float contactDist, bool activePair, uint pairSlot, uint lane)
{
    const uint tempBase = pairSlot * 12u;
    const uint vertBase = pairSlot * 4u;
    const uint scratchBase = pairSlot * 4u;
    const float extentX = 1.00001f * extentX_;
    const float extentY = 1.00001f * extentY_;
    const PxgVec3 ext = pxgVec3(extentX, extentY, PXG_MAX_REAL);
    const PxgVec3 negExt = pxgVec3(-extentX, -extentY, -contactDist - 1e-7f);

    bool pPenetration = false;
    bool pArea = false;
    uint count = 0u;

    if (activePair)
    {
        const float z = -pt.z;
        if (contactDist > z)
        {
            pPenetration = true;
            if (ext.x >= abs(pt.x) && ext.y >= abs(pt.y))
            {
                pArea = true;
                pxgBoxBoxTempBuffWgsl[tempBase + lane] = pxgVec4(pt.x, pt.y, pt.z, z);
                count = 1u;
            }
        }
    }

    const bool done1 = pxgBox4All(pArea, pairSlot, lane);
    const PxgBounds3 bounds = pxgCalculateBounds4Wgsl(pairSlot);
    bool pArea2 = false;
    if (activePair && !done1)
    {
        const float denom = incidentFaceNormalInNew.z;
        const PxgVec3 q0 = pxgVec3((lane == 0u || lane == 3u) ? -extentX : extentX,
            (lane & 2u) != 0u ? -extentY : extentY, 0.0f);
        if (pxgContainsWgsl(4u, q0, bounds, pairSlot))
        {
            const float nom = pxgDot(incidentFaceNormalInNew, pxgBoxBoxShVertsWgsl[vertBase + 0u] - q0);
            const float t = nom / denom;
            if (contactDist > (-t))
            {
                pArea2 = true;
                pxgBoxBoxTempBuffWgsl[tempBase + lane + count * 4u] = pxgVec4(q0.x, q0.y, t, -t);
                count++;
            }
        }
    }

    const bool done2 = pxgBox4All(pArea2, pairSlot, lane);

    const uint rStart = lane;
    const uint rEnd = (lane + 1u) & 3u;
    pxgBox4Scratch[scratchBase + lane] = (pPenetration ? 1u : 0u) | (pArea ? 2u : 0u);
    GroupMemoryBarrierWithGroupSync();
    const uint flagsStart = pxgBox4Scratch[scratchBase + rStart];
    const uint flagsEnd = pxgBox4Scratch[scratchBase + rEnd];
    GroupMemoryBarrierWithGroupSync();

    if (activePair && !done1 && !done2)
    {
        const PxgVec3 p0 = pxgBoxBoxShVertsWgsl[vertBase + rStart];
        const PxgVec3 p1 = pxgBoxBoxShVertsWgsl[vertBase + rEnd];

        const bool pPenStart = (flagsStart & 1u) != 0u;
        const bool pPenEnd = (flagsEnd & 1u) != 0u;
        const bool pAreaStart = (flagsStart & 2u) != 0u;
        const bool pAreaEnd = (flagsEnd & 2u) != 0u;

        if (pPenStart || pPenEnd)
        {
            const bool con0 = pPenStart && pAreaStart;
            const bool con1 = pPenEnd && pAreaEnd;
            if (!(con0 && con1))
            {
                const PxgVec3 p0p1 = p1 - p0;
                float tmin, tmax;
                if (pxgIntersectSegmentAABB(p0, p0p1, ext, negExt, tmin, tmax))
                {
                    if (!con0)
                    {
                        const PxgVec3 intersectP = p0 + p0p1 * tmin;
                        pxgBoxBoxTempBuffWgsl[tempBase + lane + count * 4u] =
                            pxgVec4(intersectP.x, intersectP.y, intersectP.z, -intersectP.z);
                        count++;
                    }
                    if (!con1)
                    {
                        const PxgVec3 intersectP = p0 + p0p1 * tmax;
                        pxgBoxBoxTempBuffWgsl[tempBase + lane + count * 4u] =
                            pxgVec4(intersectP.x, intersectP.y, intersectP.z, -intersectP.z);
                        count++;
                    }
                }
            }
        }
    }

    return count;
}

uint pxgDoBoxBoxGenerateContactsWgsl(PxgVec3 box0Extent, PxgVec3 box1Extent, PxgCvxMat34 transform0,
    PxgCvxMat34 transform1, float contactDist, out PxgVec3 normal, bool activeWork,
    uint fullTid, uint pairSlot, uint lane)
{
    const uint tempBase = pairSlot * 12u;
    const uint vertBase = pairSlot * 4u;

    const PxgCvxMat34 transform1To0 = pxgCvxMat34TransformTranspose(transform0, transform1);
    const PxgMat33 rot1To0 = transform1To0.m;
    const PxgMat33 rot0To1 = pxgMat33Transpose(rot1To0);
    const PxgVec3 uEps = pxgVec3(1e-6f, 1e-6f, 1e-6f);

    float t = 0.0f;
    PxgVec3 col = pxgVec3(0.0f, 0.0f, 0.0f);
    float ea = 0.0f;
    float eb = 0.0f;

    if (activeWork && lane < 3u)
    {
        t = pxgGet(transform1To0.p, lane);
        col = pxgCvxMat33Get(rot1To0, lane);
        const PxgVec3 absV = pxgCvxVec3Abs(pxgCvxMat33Get(rot0To1, lane)) + uEps;
        pxgBoxBoxTempBuffWgsl[tempBase + lane] = pxgVec4(absV.x, absV.y, absV.z, 0.0f);
        ea = pxgGet(box0Extent, lane);
        eb = pxgGet(box1Extent, lane);
    }

    GroupMemoryBarrierWithGroupSync();

    float sign = 0.0f;
    float minOverlap = PXG_MAX_REAL;
    float s = 0.0f;
    float overlap = 1.0f;

    if (activeWork && lane < 3u)
    {
        const PxgVec4 a4 = pxgBoxBoxTempBuffWgsl[tempBase + lane];
        const float rb = pxgDot(pxgVec3(a4.x, a4.y, a4.z), box1Extent);
        s = t;
        overlap = ea + rb - abs(s) + contactDist;
    }

    bool activePair = activeWork;
    if (pxgBox4Any(activePair && (0.0f > overlap), pairSlot, lane))
        activePair = false;
    sign = s;
    minOverlap = overlap;
    uint feature = lane;

    const PxgVec3 abs1To0Col = pxgCvxVec3Abs(col) + uEps;

    if (activePair && lane < 3u)
    {
        s = pxgDot(transform1To0.p, pxgCvxMat33Get(rot1To0, lane));
        const float ra = pxgDot(abs1To0Col, box0Extent);
        overlap = ra + eb - abs(s) + contactDist;
    }

    if (pxgBox4Any(activePair && (0.0f > overlap), pairSlot, lane))
        activePair = false;

    if (activePair && (minOverlap > overlap))
    {
        minOverlap = overlap;
        sign = s;
        feature += 3u;
    }

    if (!pxgBox64Any(activePair, fullTid))
    {
        normal = pxgVec3Zero();
        return 0u;
    }

    float bestEdgeMarginT = PXG_MAX_REAL;
    uint bestEdgeUaIdxT = 0u;
    float absSign = 0.0f;
    float radiusSum = PXG_MAX_REAL;

    if (activePair && lane < 3u)
    {
        absSign = abs((col.y * transform1To0.p.z) - (col.z * transform1To0.p.y));
        const float ra = abs1To0Col.z * box0Extent.y + abs1To0Col.y * box0Extent.z;
        const PxgVec4 abs0 = pxgBoxBoxTempBuffWgsl[tempBase + 0u];
        const PxgVec3 abs0v = pxgVec3(abs0.x, abs0.y, abs0.z);
        const float rb =
            pxgGet(abs0v, lane == 2u ? 1u : 2u) * pxgGet(box1Extent, lane == 0u ? 1u : 0u) +
            pxgGet(abs0v, lane == 0u ? 1u : 0u) * pxgGet(box1Extent, lane == 2u ? 1u : 2u);
        radiusSum = ra + rb + contactDist;
        const float lenSq = col.y * col.y + col.z * col.z;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 0u;
            }
        }
    }
    if (pxgBox4Any(activePair && (absSign > radiusSum), pairSlot, lane))
        activePair = false;

    if (activePair && lane < 3u)
    {
        absSign = abs((col.z * transform1To0.p.x) - (col.x * transform1To0.p.z));
        const float ra = abs1To0Col.z * box0Extent.x + abs1To0Col.x * box0Extent.z;
        const PxgVec4 abs1 = pxgBoxBoxTempBuffWgsl[tempBase + 1u];
        const PxgVec3 abs1v = pxgVec3(abs1.x, abs1.y, abs1.z);
        const float rb =
            pxgGet(abs1v, lane == 2u ? 1u : 2u) * pxgGet(box1Extent, lane == 0u ? 1u : 0u) +
            pxgGet(abs1v, lane == 0u ? 1u : 0u) * pxgGet(box1Extent, lane == 2u ? 1u : 2u);
        radiusSum = ra + rb + contactDist;
        const float lenSq = col.x * col.x + col.z * col.z;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 1u;
            }
        }
    }
    if (pxgBox4Any(activePair && (absSign > radiusSum), pairSlot, lane))
        activePair = false;

    if (activePair && lane < 3u)
    {
        absSign = abs((col.x * transform1To0.p.y) - (col.y * transform1To0.p.x));
        const float ra = abs1To0Col.y * box0Extent.x + abs1To0Col.x * box0Extent.y;
        const PxgVec4 abs2 = pxgBoxBoxTempBuffWgsl[tempBase + 2u];
        const PxgVec3 abs2v = pxgVec3(abs2.x, abs2.y, abs2.z);
        const float rb =
            pxgGet(abs2v, lane == 2u ? 1u : 2u) * pxgGet(box1Extent, lane == 0u ? 1u : 0u) +
            pxgGet(abs2v, lane == 0u ? 1u : 0u) * pxgGet(box1Extent, lane == 2u ? 1u : 2u);
        radiusSum = ra + rb + contactDist;
        const float lenSq = col.x * col.x + col.y * col.y;
        if (lenSq > 1e-6f)
        {
            const float margin = (ra + rb - absSign) / sqrt(lenSq) + contactDist;
            if (margin < bestEdgeMarginT)
            {
                bestEdgeMarginT = margin;
                bestEdgeUaIdxT = 2u;
            }
        }
    }
    if (pxgBox4Any(activePair && (absSign > radiusSum), pairSlot, lane))
        activePair = false;

    if (!pxgBox64Any(activePair, fullTid))
    {
        normal = pxgVec3Zero();
        return 0u;
    }

    const float min0 = pxgBox4ShflF(minOverlap, 0u, pairSlot, lane);
    const float min1 = pxgBox4ShflF(minOverlap, 1u, pairSlot, lane);
    const float min2 = pxgBox4ShflF(minOverlap, 2u, pairSlot, lane);

    uint srcFeat = 2u;
    if (min0 <= min1 && min0 <= min2)
        srcFeat = 0u;
    else if (min1 <= min2)
        srcFeat = 1u;

    feature = pxgBox4ShflU(feature, srcFeat, pairSlot, lane);
    sign = pxgBox4ShflF(sign, srcFeat, pairSlot, lane);

    PxgCvxMat34 newTransformV;
    newTransformV.m = pxgMat33Identity();
    newTransformV.p = pxgVec3Zero();
    PxgVec3 incidentFaceNormalInNew = pxgVec3Zero();
    PxgVec3 point = pxgVec3Zero();
    float e0 = 0.0f;
    float e1 = 0.0f;
    normal = pxgVec3Zero();

    PxgCvxMat34 transform1ToNew;
    transform1ToNew.m = pxgMat33Identity();
    transform1ToNew.p = pxgVec3Zero();
    PxgVec3 localNormal = pxgVec3Zero();
    PxgVec3 mtd = pxgVec3Zero();

    if (activePair)
    {
        const PxgVec3 axis00 = transform0.m.column0;
        const PxgVec3 axis01 = transform0.m.column1;
        const PxgVec3 axis02 = transform0.m.column2;
        const PxgVec3 axis10 = transform1.m.column0;
        const PxgVec3 axis11 = transform1.m.column1;
        const PxgVec3 axis12 = transform1.m.column2;

        switch (feature)
        {
        case 0u:
            if (0.0f >= sign)
            {
                mtd = axis00;
                newTransformV.m.column0 = -axis02;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = axis00;
            }
            else
            {
                mtd = -axis00;
                newTransformV.m.column0 = axis02;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = -axis00;
            }
            newTransformV.p = transform0.p - mtd * box0Extent.x;
            e0 = box0Extent.z;
            e1 = box0Extent.y;
            break;
        case 1u:
            if (0.0f >= sign)
            {
                mtd = axis01;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = -axis02;
                newTransformV.m.column2 = axis01;
            }
            else
            {
                mtd = -axis01;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = axis02;
                newTransformV.m.column2 = -axis01;
            }
            newTransformV.p = transform0.p - mtd * box0Extent.y;
            e0 = box0Extent.x;
            e1 = box0Extent.z;
            break;
        case 2u:
            if (0.0f >= sign)
            {
                mtd = axis02;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = axis01;
                newTransformV.m.column2 = axis02;
            }
            else
            {
                mtd = -axis02;
                newTransformV.m.column0 = axis00;
                newTransformV.m.column1 = -axis01;
                newTransformV.m.column2 = -axis02;
            }
            newTransformV.p = transform0.p - mtd * box0Extent.z;
            e0 = box0Extent.x;
            e1 = box0Extent.y;
            break;
        case 3u:
            if (0.0f >= sign)
            {
                mtd = axis10;
                newTransformV.m.column0 = axis12;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = -axis10;
            }
            else
            {
                mtd = -axis10;
                newTransformV.m.column0 = -axis12;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = axis10;
            }
            newTransformV.p = transform1.p + mtd * box1Extent.x;
            e0 = box1Extent.z;
            e1 = box1Extent.y;
            break;
        case 4u:
            if (0.0f >= sign)
            {
                mtd = axis11;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = axis12;
                newTransformV.m.column2 = -axis11;
            }
            else
            {
                mtd = -axis11;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = -axis12;
                newTransformV.m.column2 = axis11;
            }
            newTransformV.p = transform1.p + mtd * box1Extent.y;
            e0 = box1Extent.x;
            e1 = box1Extent.z;
            break;
        case 5u:
            if (0.0f >= sign)
            {
                mtd = axis12;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = -axis11;
                newTransformV.m.column2 = -axis12;
            }
            else
            {
                mtd = -axis12;
                newTransformV.m.column0 = axis10;
                newTransformV.m.column1 = axis11;
                newTransformV.m.column2 = axis12;
            }
            newTransformV.p = transform1.p + mtd * box1Extent.z;
            e0 = box1Extent.x;
            e1 = box1Extent.y;
            break;
        default:
            activePair = false;
            break;
        }

        if (activePair)
        {
            transform1ToNew =
                pxgCvxMat34TransformTranspose(newTransformV, feature < 3u ? transform1 : transform0);
            localNormal = pxgCvxMat33TransformTranspose(newTransformV.m, mtd);
        }
    }

    point = pxgGetIncidentPolygon4Wgsl(incidentFaceNormalInNew,
        feature < 3u ? -localNormal : localNormal, transform1ToNew,
        feature < 3u ? box1Extent : box0Extent, pairSlot, lane);
    if (activePair)
    {
        pxgBoxBoxShVertsWgsl[vertBase + lane] = point;
        normal = mtd;
    }

    GroupMemoryBarrierWithGroupSync();

    uint totalContacts = 0u;
    uint count = 0u;
    bool edgeEdgeWon = false;
    PxgVec4 origContacts0 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    PxgVec4 origContacts1 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    PxgVec4 origContacts2 = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);

    count = pxgCalculateContactsWgsl(e0, e1, point, incidentFaceNormalInNew, contactDist, activePair, pairSlot, lane);

    uint groupContactCount = count;
    groupContactCount += pxgBox4ShflXorU(groupContactCount, 1u, pairSlot, lane);
    groupContactCount += pxgBox4ShflXorU(groupContactCount, 2u, pairSlot, lane);

    if (pxgBox64Any(activePair && (groupContactCount == 0u), fullTid))
    {
        const float em0 = pxgBox4ShflF(bestEdgeMarginT, 0u, pairSlot, lane);
        const float em1 = pxgBox4ShflF(bestEdgeMarginT, 1u, pairSlot, lane);
        const float em2 = pxgBox4ShflF(bestEdgeMarginT, 2u, pairSlot, lane);
        uint winUb = 0u;
        float winEdgeMargin = em0;
        if (em1 < winEdgeMargin)
        {
            winUb = 1u;
            winEdgeMargin = em1;
        }
        if (em2 < winEdgeMargin)
        {
            winUb = 2u;
            winEdgeMargin = em2;
        }
        const uint winUa = pxgBox4ShflU(bestEdgeUaIdxT, winUb, pairSlot, lane);

        PxgVec4 worldContact = pxgVec4(0.0f, 0.0f, 0.0f, PXG_MAX_REAL);
        PxgVec3 worldNormal = pxgVec3(0.0f, 1.0f, 0.0f);
        if (activePair && groupContactCount == 0u && lane == 0u && winEdgeMargin < PXG_MAX_REAL)
        {
            worldContact = pxgComputeEdgeEdgeContactWorld(box0Extent, box1Extent, transform0,
                transform1, winUa, winUb, winEdgeMargin, contactDist, worldNormal);
        }
        const float wBroadcast = pxgBox4ShflF(worldContact.w, 0u, pairSlot, lane);
        const PxgVec3 wnBroadcast = pxgVec3(
            pxgBox4ShflF(worldNormal.x, 0u, pairSlot, lane),
            pxgBox4ShflF(worldNormal.y, 0u, pairSlot, lane),
            pxgBox4ShflF(worldNormal.z, 0u, pairSlot, lane));
        if (activePair && groupContactCount == 0u && wBroadcast < PXG_MAX_REAL)
        {
            normal = wnBroadcast;
            if (lane == 0u)
                pxgBoxBoxTempBuffWgsl[tempBase + 0u] = worldContact;
            totalContacts = 1u;
            edgeEdgeWon = true;
        }
    }

    const uint sBase = pairSlot * 4u;
    pxgBox4Scratch[sBase + lane] = count;
    GroupMemoryBarrierWithGroupSync();
    const uint cnt0 = pxgBox4Scratch[sBase + 0u];
    const uint cnt1 = pxgBox4Scratch[sBase + 1u];
    const uint cnt2 = pxgBox4Scratch[sBase + 2u];
    const uint cnt3 = pxgBox4Scratch[sBase + 3u];
    GroupMemoryBarrierWithGroupSync();
    const uint summedContacts = cnt0 + cnt1 + cnt2 + cnt3;
    uint runningContacts = cnt0;
    if (lane >= 1u) runningContacts += cnt1;
    if (lane >= 2u) runningContacts += cnt2;
    if (lane >= 3u) runningContacts += cnt3;

    if (activePair && !edgeEdgeWon)
    {
        totalContacts = summedContacts;
        origContacts0 = pxgBoxBoxTempBuffWgsl[tempBase + lane + 0u];
        origContacts1 = pxgBoxBoxTempBuffWgsl[tempBase + lane + 4u];
        origContacts2 = pxgBoxBoxTempBuffWgsl[tempBase + lane + 8u];
    }

    GroupMemoryBarrierWithGroupSync();

    const bool doReduce = activePair && !edgeEdgeWon && totalContacts > PXG_MAX_NUM_POINTS_PER_CONTACT_PATCH;
    if (activePair && !edgeEdgeWon && totalContacts <= PXG_MAX_NUM_POINTS_PER_CONTACT_PATCH)
    {
        for (uint i = 0u; i < count; i++)
        {
            const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
            const PxgVec3 transformed = pxgCvxMat34Transform(newTransformV, pxgVec3(oc.x, oc.y, oc.z));
            pxgBoxBoxTempBuffWgsl[tempBase + runningContacts - count + i] =
                pxgVec4(transformed.x, transformed.y, transformed.z, oc.w);
        }
    }

    if (pxgBox64Any(doReduce, fullTid))
    {
        uint deepestIdxThis = 0xffffffffu;
        float deepestThis = PXG_MAX_REAL;
        if (doReduce)
        {
            for (uint i = 0u; i < count; i++)
            {
                const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
                if (oc.w < deepestThis)
                {
                    deepestIdxThis = i;
                    deepestThis = oc.w;
                }
            }
        }
        const uint deepestIdx = pxgBox4MinIndex4(deepestThis, pairSlot, lane);
        if (doReduce && lane == deepestIdx)
        {
            pxgBoxBoxTempBuffWgsl[tempBase + 0u] = deepestIdxThis == 0u ? origContacts0 :
                (deepestIdxThis == 1u ? origContacts1 : origContacts2);
        }

        GroupMemoryBarrierWithGroupSync();

        PxgVec3 deepestPt = pxgVec3Zero();
        uint furthestIdxThis = 0xffffffffu;
        float furthestThis = -PXG_MAX_REAL;
        if (doReduce)
        {
            const PxgVec4 d0 = pxgBoxBoxTempBuffWgsl[tempBase + 0u];
            deepestPt = pxgVec3(d0.x, d0.y, d0.z);
            const PxgVec3 deepestPtPlane =
                deepestPt - incidentFaceNormalInNew * pxgDot(deepestPt, incidentFaceNormalInNew);

            for (uint i = 0u; i < count; i++)
            {
                const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
                const float distSq = pxgMagnitudeSquared(deepestPtPlane - pxgVec3(oc.x, oc.y, oc.z));
                if (distSq > furthestThis)
                {
                    furthestIdxThis = i;
                    furthestThis = distSq;
                }
            }
        }
        const uint furthestIdx = pxgBox4MinIndex4(-furthestThis, pairSlot, lane);
        if (doReduce && lane == furthestIdx)
        {
            pxgBoxBoxTempBuffWgsl[tempBase + 1u] = furthestIdxThis == 0u ? origContacts0 :
                (furthestIdxThis == 1u ? origContacts1 : origContacts2);
        }

        GroupMemoryBarrierWithGroupSync();

        uint maxIdxThis = 0xffffffffu;
        uint minIdxThis = 0xffffffffu;
        float maxThis = -PXG_MAX_REAL;
        float minThis = PXG_MAX_REAL;
        if (doReduce)
        {
            const PxgVec4 d1 = pxgBoxBoxTempBuffWgsl[tempBase + 1u];
            const PxgVec3 furthestPt = pxgVec3(d1.x, d1.y, d1.z);
            const PxgVec3 dir = pxgCross(incidentFaceNormalInNew, furthestPt - deepestPt);

            for (uint i = 0u; i < count; i++)
            {
                const PxgVec4 oc = i == 0u ? origContacts0 : (i == 1u ? origContacts1 : origContacts2);
                const float dist = pxgDot(dir, pxgVec3(oc.x, oc.y, oc.z) - deepestPt);
                if (dist > maxThis)
                {
                    maxIdxThis = i;
                    maxThis = dist;
                }
                if (dist < minThis)
                {
                    minIdxThis = i;
                    minThis = dist;
                }
            }
        }
        const uint minIdx = pxgBox4MinIndex4(minThis, pairSlot, lane);
        const uint maxIdx = pxgBox4MinIndex4(-maxThis, pairSlot, lane);
        if (doReduce)
        {
            if (lane == minIdx)
            {
                pxgBoxBoxTempBuffWgsl[tempBase + 2u] = minIdxThis == 0u ? origContacts0 :
                    (minIdxThis == 1u ? origContacts1 : origContacts2);
            }
            if (lane == maxIdx)
            {
                pxgBoxBoxTempBuffWgsl[tempBase + 3u] = maxIdxThis == 0u ? origContacts0 :
                    (maxIdxThis == 1u ? origContacts1 : origContacts2);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (doReduce)
        {
            totalContacts = 4u;
            const PxgVec4 localSpaceContact = pxgBoxBoxTempBuffWgsl[tempBase + lane];
            const PxgVec3 transformed = pxgCvxMat34Transform(newTransformV,
                pxgVec3(localSpaceContact.x, localSpaceContact.y, localSpaceContact.z));
            pxgBoxBoxTempBuffWgsl[tempBase + lane] = pxgVec4(transformed.x, transformed.y, transformed.z,
                localSpaceContact.w);
        }
    }

    return activePair ? totalContacts : 0u;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void boxBoxNphase_Kernel(
    uint numTests,
    uint cmInputs,
    uint cmOutputs,
    uint shapes,
    uint transformCache,
    uint contactDistance,
    uint materials,
    uint contactStream,
    uint patchStream,
    uint patchAndContactCounters,
    uint touchChangeFlags,
    uint patchChangeFlags,
    uint2 startContactPatches,
    uint2 startContactPoints,
    uint2 startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float toleranceLength,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    if (numTests == 0u || (groupId.x * 16u) >= numTests)
        return;

    const uint pairInBlock = groupThreadId.x >> 2u;
    const uint lane = groupThreadId.x & 3u;
    const uint workIndex = groupId.x * 16u + pairInBlock;
    const bool activeWork = workIndex < numTests;

    PxgVec3 box0Extent = pxgVec3Zero();
    PxgVec3 box1Extent = pxgVec3Zero();
    PxgCvxMat34 transform0;
    transform0.m = pxgMat33Identity();
    transform0.p = pxgVec3Zero();
    PxgCvxMat34 transform1;
    transform1.m = pxgMat33Identity();
    transform1.p = pxgVec3Zero();
    float cDistance = 0.0f;
    PxgShapeWgsl shape0;
    shape0.materialIndex = 0u;
    PxgShapeWgsl shape1;
    shape1.materialIndex = 0u;

    if (activeWork)
    {
        const PxgContactManagerInput contactInput = pxgArenaLdContactManagerInput(cmInputs + workIndex * 16u);
        const PxsCachedTransform transformCache0 =
            pxgArenaLdCachedTransform(transformCache + contactInput.transformCacheRef0 * 32u);
        const PxsCachedTransform transformCache1 =
            pxgArenaLdCachedTransform(transformCache + contactInput.transformCacheRef1 * 32u);

        cDistance =
            pxgArenaF(contactDistance + contactInput.transformCacheRef0 * 4u) +
            pxgArenaF(contactDistance + contactInput.transformCacheRef1 * 4u);

        shape0 = pxgArenaLdShapeWgsl(shapes + contactInput.shapeRef0 * 48u);
        shape1 = pxgArenaLdShapeWgsl(shapes + contactInput.shapeRef1 * 48u);

        box0Extent = shape0.scale.scale;
        box1Extent = shape1.scale.scale;
        transform0 = pxgCvxMat34FromTransform(transformCache0.transform);
        transform1 = pxgCvxMat34FromTransform(transformCache1.transform);
    }

    PxgVec3 normal = pxgVec3Zero();
    const uint nbContacts = pxgDoBoxBoxGenerateContactsWgsl(box0Extent, box1Extent, transform0,
        transform1, cDistance, normal, activeWork, groupThreadId.x, pairInBlock, lane);

    GroupMemoryBarrierWithGroupSync();

    uint contactByteOffset = 0xffffffffu;
    if (activeWork && lane == 3u)
    {
        contactByteOffset = pxgSetContactPointAndForcePointersScratchWgsl(cmOutputs,
            contactBytesLimit, forceBytesLimit, startContactPoints, startContactForces,
            workIndex, nbContacts);

        const uint patchIndex = pxgRegisterContactPatchScratchWgsl(cmOutputs,
            touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit,
            workIndex, nbContacts);

        if (nbContacts != 0u)
        {
            pxgInsertIntoPatchStreamWgsl(materials, patchStream, shape0, shape1, patchIndex, normal,
                nbContacts);
        }
    }

    contactByteOffset = pxgBox4ShflU(contactByteOffset, 3u, pairInBlock, lane);

    if (activeWork && contactByteOffset != 0xffffffffu)
    {
        const uint tempBase = pairInBlock * 12u;
        for (uint i = lane; i < nbContacts; i += 4u)
        {
            const PxgVec4 c = pxgBoxBoxTempBuffWgsl[tempBase + i];
            pxgArenaStFloat4(contactStream + contactByteOffset + i * 16u,
                float4(c.x, c.y, c.z, c.w));
        }
    }
}
#else
// Box vs box collision detection. The launch config puts 4 threads on one
// box-box pair.
[shader("compute")]
[numthreads(64, 1, 1)]
void boxBoxNphase_Kernel(
    uint numTests,
    PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs,
    PxgShape* shapes,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxsMaterialData* materials,
    uint8_t* contactStream,
    uint8_t* patchStream,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags,
    uint* patchChangeFlags,
    uint8_t* startContactPatches,
    uint8_t* startContactPoints,
    uint8_t* startContactForces,
    uint patchBytesLimit,
    uint contactBytesLimit,
    uint forceBytesLimit,
    float toleranceLength,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint globalThreadIndex = groupId.x * groupDim.x + groupThreadId.x;
    const uint workIndex = globalThreadIndex / 4u; // 4 threads per pair

    if (numTests == 0u)
        return;

    const bool isPairActive = (workIndex < numTests);
    const uint safeWorkIndex = isPairActive ? workIndex : 0u;

    const PxgContactManagerInput contactInput = cmInputs[safeWorkIndex];

    const uint transformCacheRef0 = contactInput.transformCacheRef0;
    const uint transformCacheRef1 = contactInput.transformCacheRef1;

    const PxsCachedTransform transformCache0 = transformCache[transformCacheRef0];
    const PxsCachedTransform transformCache1 = transformCache[transformCacheRef1];

    const float cDistance =
        contactDistance[transformCacheRef0] + contactDistance[transformCacheRef1];

    const PxgShape shape0 = shapes[contactInput.shapeRef0];
    const PxgShape shape1 = shapes[contactInput.shapeRef1];

    const PxgVec3 box0Extent = shape0.scale.scale;
    const PxgVec3 box1Extent = shape1.scale.scale;

    const PxgCvxMat34 transform0 = pxgCvxMat34FromTransform(transformCache0.transform);
    const PxgCvxMat34 transform1 = pxgCvxMat34FromTransform(transformCache1.transform);

    // One group consists of 4 threads that collaboratively check one box-box
    // pair.
    const uint threadIndexInGroup = groupThreadId.x & 3u;
    const uint threadGroupInWarp = (groupThreadId.x & 31u) >> 2u;
    const uint groupMask = 0xfu << (threadGroupInWarp * 4u);

    const uint threadGroupStartIndex = groupThreadId.x & (~3u);

    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    const uint nbContacts = pxgDoBoxBoxGenerateContacts(box0Extent, box1Extent, transform0,
        transform1, cDistance, normal, threadIndexInGroup, groupMask, groupThreadId.x);

    // Now output the contacts.
    GroupMemoryBarrierWithGroupSync();

    uint contactByteOffset = 0xffffffffu;

    if (isPairActive && threadIndexInGroup == 3u)
    {
        contactByteOffset = pxgSetContactPointAndForcePointers(cmOutputs, patchAndContactCounters,
            startContactPoints, startContactForces, contactBytesLimit, forceBytesLimit, workIndex,
            nbContacts);

        const uint patchIndex = pxgRegisterContactPatch(cmOutputs, patchAndContactCounters,
            touchChangeFlags, patchChangeFlags, startContactPatches, patchBytesLimit, workIndex,
            nbContacts);

        if (nbContacts != 0u)
        {
            pxgInsertIntoPatchStream(materials, patchStream, shape0, shape1, patchIndex, normal,
                nbContacts);
        }
    }

    contactByteOffset = pxgShfl(contactByteOffset, (threadGroupStartIndex + 3u) & 31u);

    // Write point and penetration to the contact stream.
    if (isPairActive && contactByteOffset != 0xffffffffu)
    {
        PxgVec4* baseContactStream = (PxgVec4*)(contactStream + contactByteOffset);
        for (uint i = threadIndexInGroup; i < nbContacts; i += 4u)
        {
            baseContactStream[i] = pxgBoxBoxTempBuff[3u * threadGroupStartIndex + i];
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// convexHeightfield.cu

static const uint PXG_HF_NO_BOUNDARY_EDGES = 1u << 0; // PxHeightFieldFlag::eNO_BOUNDARY_EDGES

struct PxgCvxTriangle
{
    PxgVec3 verts[3];
};

// PxgTriangle::denormalizedNormal
PxgVec3 pxgCvxTriangleDenormalizedNormal(PxgCvxTriangle t)
{
    return pxgCross(t.verts[1] - t.verts[0], t.verts[2] - t.verts[0]);
}

void pxgCvxGetTriangle(out PxgCvxTriangle triLoc, bool computeAdj, out uint3 adjacencyIndices,
    uint triangleIndex, PxgMeshScale scale, uint rows, uint columns, PxHeightFieldSample* samples)
{
    adjacencyIndices = uint3(0u, 0u, 0u);

    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    PxgVec3 handedness = pxgVec3(1.0f, 1.0f, 1.0f); // inverts normal coords per heightfield scale
    bool wrongHanded = false;
    if (columnScale < 0.0f)
    {
        wrongHanded = !wrongHanded;
        handedness.z = -1.0f;
    }
    if (rowScale < 0.0f)
    {
        wrongHanded = !wrongHanded;
        handedness.x = -1.0f;
    }

    uint tVertexIndices[3];
    {
        uint v0, v1, v2;
        pxgHfGetTriangleVertexIndices(triangleIndex, v0, v1, v2, columns, samples);
        tVertexIndices[0] = v0;
        tVertexIndices[wrongHanded ? 2u : 1u] = v1;
        tVertexIndices[wrongHanded ? 1u : 2u] = v2;
    }

    if (computeAdj)
    {
        uint a0, a1, a2;
        pxgHfGetTriangleAdjacencyIndices(triangleIndex, a0, a1, a2, rows, columns, samples);
        if (wrongHanded)
            adjacencyIndices = uint3(a2, a1, a0);
        else
            adjacencyIndices = uint3(a0, a1, a2);
    }

    for (uint vi = 0; vi < 3u; vi++)
    {
        const PxgVec3 vertex = pxgHfGetVertex(tVertexIndices[vi], columns, samples);
        triLoc.verts[vi] = pxgHf2ShapeP(vertex, rowScale, heightScale, columnScale);
    }
}

// heightfieldUtil.cuh: the PxVec3/uint4 overload of getTriangle.
void pxgCvxGetTriangleVerts(out PxgVec3 triLocV0, out PxgVec3 triLocV1, out PxgVec3 triLocV2,
    bool computeAdj, out uint4 adjacencyIndices, uint triangleIndex, PxgMeshScale scale, uint rows,
    uint columns, PxHeightFieldSample* samples)
{
    adjacencyIndices = uint4(0u, 0u, 0u, 0u);

    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.0f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.0f)
        wrongHanded = !wrongHanded;

    uint tVert0, tVert1, tVert2;
    pxgHfGetTriangleVertexIndices(triangleIndex, tVert0, tVert1, tVert2, columns, samples);

    if (computeAdj)
    {
        uint tAdjInd0, tAdjInd1, tAdjInd2;
        pxgHfGetTriangleAdjacencyIndices(triangleIndex, tAdjInd0, tAdjInd1, tAdjInd2, rows, columns,
            samples);

        adjacencyIndices.x = wrongHanded ? tAdjInd2 : tAdjInd0;
        adjacencyIndices.y = tAdjInd1;
        adjacencyIndices.z = wrongHanded ? tAdjInd0 : tAdjInd2;
    }

    const PxgVec3 vertex0 = pxgHfGetVertex(tVert0, columns, samples);
    const PxgVec3 vertex1 = pxgHfGetVertex(wrongHanded ? tVert2 : tVert1, columns, samples);
    const PxgVec3 vertex2 = pxgHfGetVertex(wrongHanded ? tVert1 : tVert2, columns, samples);

    triLocV0 = pxgHf2ShapeP(vertex0, rowScale, heightScale, columnScale);
    triLocV1 = pxgHf2ShapeP(vertex1, rowScale, heightScale, columnScale);
    triLocV2 = pxgHf2ShapeP(vertex2, rowScale, heightScale, columnScale);
}

void pxgBuildTriangleInformations(uint triangleIdx, PxgShape heightfieldShape, uint warpIdx,
    PxgTransform trimeshToConvexTransform)
{
    uint* heightfieldGeomPtr = (uint*)heightfieldShape.hullOrMeshPtr;

    const uint rows = *heightfieldGeomPtr++;
    const uint columns = *heightfieldGeomPtr++;
    PxHeightFieldSample* samples = (PxHeightFieldSample*)heightfieldGeomPtr;

    uint3 adjacencyIndices;
    PxgCvxTriangle triLocal; // height field local space triangle
    pxgCvxGetTriangle(triLocal, true, adjacencyIndices, triangleIdx, heightfieldShape.scale, rows,
        columns, (PxHeightFieldSample*)samples);

    const PxgVec3 triNormal = pxgCvxTriangleDenormalizedNormal(triLocal);
    const PxgVec3 triangleLocNormal = pxgNormalized(pxgQuatRotate(trimeshToConvexTransform.q, triNormal));

    const uint lane = WaveGetLaneIndex();
    if (lane < 1u)
    {
        pxgCvxTriScratch[warpIdx].convex.triangleLocNormal = triangleLocNormal;
        pxgCvxTriScratch[warpIdx].trimeshToConvexTransform = trimeshToConvexTransform;
        pxgCvxTriScratch[warpIdx].trimeshVerts = 0ull;
    }

    if (lane < 3u)
    {
        const uint adjIdx =
            (lane == 0u) ? adjacencyIndices.x : ((lane == 1u) ? adjacencyIndices.y : adjacencyIndices.z);
        const PxgVec3 triVert =
            (lane == 0u) ? triLocal.verts[0] : ((lane == 1u) ? triLocal.verts[1] : triLocal.verts[2]);

        // Assign the adjacent triangle indices to the scratch memory.
        pxgCvxTriScratch[warpIdx].convex.triAdjTrisIdx[lane] = adjIdx;

        // Assign the triangle vertices in the local space of the convex hull.
        pxgCvxTriScratch[warpIdx].convex.triLocVerts[lane] =
            pxgTransformPoint(trimeshToConvexTransform, triVert);
    }
}

void pxgConvexHeightfieldNarrowphaseCore(uint globalWarpIndex, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair, PxgMidphasePtrs midphasePtrs, uint* nbPairsGlobal,
    uint* nbSecondPassPairs, PxgConvexTriContact* tempConvexTriContacts, uint tempContactSize,
    uint* pTempContactIndex, uint warpIdx)
{
    const uint lane = WaveGetLaneIndex();

    // Pair
    const uint4 curPair = ((uint4*)midphasePtrs.pairsGPU)[globalWarpIndex];

    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

    PxsCachedTransform convexTransformCached;
    PxsCachedTransform trimeshTransformCached;

    pxgCachedTransformReadWarp(convexTransformCached, transformCache + npWorkItem.transformCacheRef0);
    pxgCachedTransformReadWarp(trimeshTransformCached, transformCache + npWorkItem.transformCacheRef1);

    const PxgTransform trimeshToConvexTransform =
        pxgTransformInvTransform(convexTransformCached.transform, trimeshTransformCached.transform);

    PxgShape convexShape;
    PxgShape heightfieldShape;
    pxgShapeReadWarp(convexShape, gpuShapes + npWorkItem.shapeRef0);
    pxgShapeReadWarp(heightfieldShape, gpuShapes + npWorkItem.shapeRef1);

    pxgBuildTriangleInformations(triangleIdx, heightfieldShape, warpIdx, trimeshToConvexTransform);

    const PxgConvexMeshPair pair = cvxTrimeshPair[cmIdx];
    const uint convexTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint convexTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    if (lane == 0u)
    {
        pxgCvxTriScratch[warpIdx].convex.convexScale = convexShape.scale.scale;
        pxgCvxTriScratch[warpIdx].convex.convexScaleRot = convexShape.scale.rotation;

        pxgCvxTriScratch[warpIdx].convex.contactDist =
            contactDistance[npWorkItem.transformCacheRef0] + contactDistance[npWorkItem.transformCacheRef1];
        pxgCvxTriScratch[warpIdx].trimeshToConvexTransform = trimeshToConvexTransform;

        uint8_t* convexPtrA = (uint8_t*)convexShape.hullOrMeshPtr;
        pxgCvxTriScratch[warpIdx].convex.convexPtrA = convexShape.hullOrMeshPtr;

        const float4 hull0_centerOfMass_f4 = *(float4*)(convexPtrA);
        const PxgVec3 hull0_centerOfMass =
            pxgVec3(hull0_centerOfMass_f4.x, hull0_centerOfMass_f4.y, hull0_centerOfMass_f4.z);
        // Transform the CoM into shape space.
        pxgCvxTriScratch[warpIdx].convex.convexCenterOfMass = pxgVertex2Shape(hull0_centerOfMass,
            convexShape.scale.scale, convexShape.scale.rotation);

        const uint4 tmp = *(uint4*)(convexPtrA + 16);
        pxgCvxTriScratch[warpIdx].convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;
    }

    pxgWaveBarrier();

    // Height fields have no CPU remap triangle index.
    pxgConvexTriangleContactGen(warpIdx, midphasePtrs, convexTriPairOffset,
        convexTriPairOffsetPadded, triangleIdx, triangleIdx, globalWarpIndex, nbSecondPassPairs,
        tempConvexTriContacts, tempContactSize, pTempContactIndex);
}

#if PXG_WGSL
void pxgCvxGetTriangleWgsl(out PxgCvxTriangle triLoc, bool computeAdj, out uint3 adjacencyIndices,
    uint triangleIndex, PxgMeshScale scale, uint rows, uint columns, uint samples)
{
    adjacencyIndices = uint3(0u, 0u, 0u);
    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.0f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.0f)
        wrongHanded = !wrongHanded;

    uint tVertexIndices[3];
    {
        uint v0, v1, v2;
        pxgHfGetTriangleVertexIndicesWgsl(triangleIndex, v0, v1, v2, columns, samples);
        tVertexIndices[0] = v0;
        tVertexIndices[wrongHanded ? 2u : 1u] = v1;
        tVertexIndices[wrongHanded ? 1u : 2u] = v2;
    }

    if (computeAdj)
    {
        uint a0, a1, a2;
        pxgHfGetTriangleAdjacencyIndicesWgsl(triangleIndex, a0, a1, a2, rows, columns, samples);
        if (wrongHanded)
            adjacencyIndices = uint3(a2, a1, a0);
        else
            adjacencyIndices = uint3(a0, a1, a2);
    }

    for (uint vi = 0u; vi < 3u; vi++)
    {
        const PxgVec3 vertex = pxgHfGetVertexWgsl(tVertexIndices[vi], columns, samples);
        triLoc.verts[vi] = pxgHf2ShapeP(vertex, rowScale, heightScale, columnScale);
    }
}

void pxgCvxGetTriangleVertsWgsl(out PxgVec3 triLocV0, out PxgVec3 triLocV1, out PxgVec3 triLocV2,
    bool computeAdj, out uint4 adjacencyIndices, uint triangleIndex, PxgMeshScale scale, uint rows,
    uint columns, uint samples)
{
    adjacencyIndices = uint4(0u, 0u, 0u, 0u);
    const float rowScale = scale.scale.x;
    const float heightScale = scale.scale.y;
    const float columnScale = scale.scale.z;
    bool wrongHanded = false;
    if (columnScale < 0.0f)
        wrongHanded = !wrongHanded;
    if (rowScale < 0.0f)
        wrongHanded = !wrongHanded;

    uint tVert0, tVert1, tVert2;
    pxgHfGetTriangleVertexIndicesWgsl(triangleIndex, tVert0, tVert1, tVert2, columns, samples);

    if (computeAdj)
    {
        uint tAdjInd0, tAdjInd1, tAdjInd2;
        pxgHfGetTriangleAdjacencyIndicesWgsl(triangleIndex, tAdjInd0, tAdjInd1, tAdjInd2, rows,
            columns, samples);
        adjacencyIndices.x = wrongHanded ? tAdjInd2 : tAdjInd0;
        adjacencyIndices.y = tAdjInd1;
        adjacencyIndices.z = wrongHanded ? tAdjInd0 : tAdjInd2;
    }

    const PxgVec3 vertex0 = pxgHfGetVertexWgsl(tVert0, columns, samples);
    const PxgVec3 vertex1 = pxgHfGetVertexWgsl(wrongHanded ? tVert2 : tVert1, columns, samples);
    const PxgVec3 vertex2 = pxgHfGetVertexWgsl(wrongHanded ? tVert1 : tVert2, columns, samples);

    triLocV0 = pxgHf2ShapeP(vertex0, rowScale, heightScale, columnScale);
    triLocV1 = pxgHf2ShapeP(vertex1, rowScale, heightScale, columnScale);
    triLocV2 = pxgHf2ShapeP(vertex2, rowScale, heightScale, columnScale);
}

void pxgBuildTriangleInformationsWgsl(uint triangleIdx, PxgShapeWgsl heightfieldShape,
    PxgTransform trimeshToConvexTransform)
{
    const uint heightfieldGeomPtr = heightfieldShape.hullOrMeshPtrLo;
    const uint rows = pxgArenaU(heightfieldGeomPtr + 0u);
    const uint columns = pxgArenaU(heightfieldGeomPtr + 4u);
    const uint samples = heightfieldGeomPtr + 8u;

    uint3 adjacencyIndices;
    PxgCvxTriangle triLocal;
    pxgCvxGetTriangleWgsl(triLocal, true, adjacencyIndices, triangleIdx, heightfieldShape.scale, rows,
        columns, samples);

    const PxgVec3 triNormal = pxgCvxTriangleDenormalizedNormal(triLocal);
    const PxgVec3 triangleLocNormal = pxgNormalized(pxgQuatRotate(trimeshToConvexTransform.q, triNormal));

    const uint lane = pxgLaneIndex();
    if (lane < 1u)
    {
        pxgCvxTriScratchWgsl.convex.triangleLocNormal = triangleLocNormal;
        pxgCvxTriScratchWgsl.trimeshToConvexTransform = trimeshToConvexTransform;
        pxgCvxTriScratchWgsl.trimeshVerts = 0u;
    }

    if (lane < 3u)
    {
        const uint adjIdx =
            (lane == 0u) ? adjacencyIndices.x : ((lane == 1u) ? adjacencyIndices.y : adjacencyIndices.z);
        const PxgVec3 triVert =
            (lane == 0u) ? triLocal.verts[0] : ((lane == 1u) ? triLocal.verts[1] : triLocal.verts[2]);

        pxgCvxTriScratchWgsl.convex.triAdjTrisIdx[lane] = adjIdx;
        pxgCvxTriScratchWgsl.convex.triLocVerts[lane] =
            pxgTransformPoint(trimeshToConvexTransform, triVert);
    }
}

void pxgConvexHeightfieldNarrowphaseCoreWgsl(uint globalWarpIndex, uint cmInputs,
    uint transformCache, uint contactDistance, uint gpuShapes, uint cvxTrimeshPair,
    uint nbSecondPassPairs, uint tempConvexTriContacts, uint tempContactSize, uint pTempContactIndex)
{
    const uint lane = pxgLaneIndex();
    const uint4 curPair = pxgArenaLdUint4(pxgCvxTriMidphasePtrsWgsl.pairsGPU + globalWarpIndex * 16u);
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxgContactManagerInput npWorkItem = pxgArenaLdContactManagerInput(cmInputs + cmIdx * 16u);
    const PxsCachedTransform convexTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef1 * 32u);
    const PxgTransform trimeshToConvexTransform =
        pxgTransformInvTransform(convexTransformCached.transform, trimeshTransformCached.transform);

    const PxgShapeWgsl convexShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
    const PxgShapeWgsl heightfieldShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    pxgBuildTriangleInformationsWgsl(triangleIdx, heightfieldShape, trimeshToConvexTransform);

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + cmIdx * 56u);
    const uint convexTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint convexTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    if (lane == 0u)
    {
        pxgCvxTriScratchWgsl.convex.convexScale = convexShape.scale.scale;
        pxgCvxTriScratchWgsl.convex.convexScaleRot = convexShape.scale.rotation;
        pxgCvxTriScratchWgsl.convex.contactDist =
            pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
            pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);
        pxgCvxTriScratchWgsl.trimeshToConvexTransform = trimeshToConvexTransform;

        const uint convexPtrA = convexShape.hullOrMeshPtrLo;
        pxgCvxTriScratchWgsl.convex.convexPtrA = convexPtrA;

        const float4 hull0_com = pxgArenaLdFloat4(convexPtrA);
        pxgCvxTriScratchWgsl.convex.convexCenterOfMass = pxgVertex2Shape(
            pxgVec3(hull0_com.x, hull0_com.y, hull0_com.z),
            convexShape.scale.scale, convexShape.scale.rotation);

        const uint4 tmp = pxgArenaLdUint4(convexPtrA + 16u);
        pxgCvxTriScratchWgsl.convex.nbEdgesNbHullVerticesNbPolygons = tmp.x;
    }

    GroupMemoryBarrierWithGroupSync();

    pxgConvexTriangleContactGenWgsl(convexTriPairOffset, convexTriPairOffsetPadded,
        triangleIdx, triangleIdx, globalWarpIndex, nbSecondPassPairs,
        tempConvexTriContacts, tempContactSize, pTempContactIndex);
}

uint pxgSphereHeightfieldNarrowphaseCoreWgsl(uint globalThreadIndex, uint transformCache,
    uint contactDistance, uint gpuShapes, uint sphereTrimeshPair, uint4 curPair,
    PxgContactManagerInput npWorkItem, PxgShapeWgsl sphereShape,
    inout PxgVec3 outContact, inout float outSep, inout uint outMask)
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform sphereTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef1 * 32u);
    const PxgShapeWgsl heightfieldShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    const uint heightfieldGeomPtr = heightfieldShape.hullOrMeshPtrLo;
    const uint rows = pxgArenaU(heightfieldGeomPtr + 0u);
    const uint columns = pxgArenaU(heightfieldGeomPtr + 4u);
    const uint samples = heightfieldGeomPtr + 8u;

    uint4 triAdjTriIndices;
    PxgVec3 triLocV0, triLocV1, triLocV2;
    pxgCvxGetTriangleVertsWgsl(triLocV0, triLocV1, triLocV2, true, triAdjTriIndices, triangleIdx,
        heightfieldShape.scale, rows, columns, samples);

    const PxgVec3 triNormal = pxgNormalized(pxgCross(triLocV1 - triLocV0, triLocV2 - triLocV0));

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(sphereTrimeshPair + cmIdx * 56u);
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    const float contactDist =
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);
    const float sphereRadius = sphereShape.scale.scale.x;

    const PxgVec3 sphereCenterInTriMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, sphereTransformCached.transform.p);
    const float inflatedRadius = sphereRadius + contactDist;
    const float dist = pxgDot(sphereCenterInTriMesh - triLocV0, triNormal);

    float separation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3Zero();
    PxgVec3 closestP = pxgVec3Zero();
    bool generateContact = false;
    bool faceContact = false;
    bool delayContacts = false;
    uint mask = 0u;
    const float sqDist = pxgDistancePointTriangleSquared(sphereCenterInTriMesh, triLocV0, triLocV1,
        triLocV2, triAdjTriIndices, closestP, generateContact, faceContact, mask);

    const float sqInflatedSphereRadius = inflatedRadius * inflatedRadius;
    if (dist >= 0.0f && sqInflatedSphereRadius > sqDist && generateContact)
    {
        uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
        switch (mask)
        {
        case PXG_CTID_eE01:
        {
            PxgVec3 a0, a1, a2;
            pxgCvxGetTriangleVertsWgsl(a0, a1, a2, false, unusedAdj, triAdjTriIndices.x,
                heightfieldShape.scale, rows, columns, samples);
            const PxgVec3 adjN = pxgNormalized(pxgCross(a1 - a0, a2 - a0));
            generateContact = (pxgDot(adjN, triLocV2 - a0) < 0.0f);
            break;
        }
        case PXG_CTID_eE12:
        {
            PxgVec3 a0, a1, a2;
            pxgCvxGetTriangleVertsWgsl(a0, a1, a2, false, unusedAdj, triAdjTriIndices.y,
                heightfieldShape.scale, rows, columns, samples);
            const PxgVec3 adjN = pxgNormalized(pxgCross(a1 - a0, a2 - a0));
            generateContact = (pxgDot(adjN, triLocV0 - a0) < 0.0f);
            break;
        }
        case PXG_CTID_eE02:
        {
            PxgVec3 a0, a1, a2;
            pxgCvxGetTriangleVertsWgsl(a0, a1, a2, false, unusedAdj, triAdjTriIndices.z,
                heightfieldShape.scale, rows, columns, samples);
            const PxgVec3 adjN = pxgNormalized(pxgCross(a1 - a0, a2 - a0));
            generateContact = (pxgDot(adjN, triLocV1 - a0) < 0.0f);
            break;
        }
        default:
            break;
        }

        if (generateContact)
        {
            patchNormal = triNormal;
            if (!faceContact)
                patchNormal = pxgNormalized(sphereCenterInTriMesh - closestP);

            const float cosTheta = pxgDot(patchNormal, triNormal);
            delayContacts = cosTheta <= 0.996f;
            if (delayContacts)
                outMask = globalThreadIndex | mask;

            nbOutputContacts = 1u;
            separation = sqrt(sqDist);
            outContact = pxgVec3Zero();
            outSep = separation;
        }
    }

    pxgArenaSetF(pxgCvxTriMidphasePtrsWgsl.maxDepth + sphereTriPairOffset * 4u, separation);
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.interm + sphereTriPairOffset * 4u, triangleIdx);
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.orderedInterm + sphereTriPairOffsetPadded * 4u,
        (nbOutputContacts != 0u && !delayContacts) ? (0x80000000u | triangleIdx) : triangleIdx);

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;
    const PxgVec3 worldNormal = pxgQuatRotate(trimeshTransformCached.transform.q, -patchNormal);
    const uint niAddr = pxgCvxTriMidphasePtrsWgsl.ni + sphereTriPairOffset * 16u;
    pxgArenaStVec3(niAddr, pxgQuatRotateInv(sphereTransformCached.transform.q, worldNormal));
    pxgArenaSetU(niAddr + 12u,
        delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}

uint pxgComputeTriangleFlagsWgsl(PxgCvxTriangle currentTriangle, PxgVec3 triNormal, uint3 adjTriIndices,
    uint flags, PxgMeshScale scale, uint rows, uint columns, uint samples)
{
    const bool boundaryCollisions = (flags & PXG_HF_NO_BOUNDARY_EDGES) == 0u;
    uint triFlags = 0u;
    const uint nextInd[3] = { 2u, 0u, 1u };
    uint3 unusedAdj = uint3(0u, 0u, 0u);
    for (uint a = 0u; a < 3u; ++a)
    {
        const uint adjIdx = a == 0u ? adjTriIndices.x : (a == 1u ? adjTriIndices.y : adjTriIndices.z);
        if (adjIdx != 0xffffffffu)
        {
            PxgCvxTriangle adjTri;
            pxgCvxGetTriangleWgsl(adjTri, false, unusedAdj, adjIdx, scale, rows, columns, samples);

            PxgVec3 adjNormal = pxgCvxTriangleDenormalizedNormal(adjTri);
            const uint otherIndex = nextInd[a];
            const float projD = pxgDot(adjNormal, currentTriangle.verts[otherIndex] - adjTri.verts[0]);
            if (projD < 0.0f)
            {
                adjNormal = pxgNormalized(adjNormal);
                if (pxgDot(adjNormal, triNormal) < 0.997f)
                    triFlags |= (1u << (a + 3u));
            }
            else if (boundaryCollisions)
            {
                triFlags |= (1u << (a + 3u));
            }
            else
            {
                triFlags |= (1u << a);
            }
        }
    }
    return triFlags & 0xffu;
}

uint pxgCapsuleHeightfieldNarrowphaseCoreWgsl(uint transformCache, uint contactDistance, uint gpuShapes,
    uint sphereTrimeshPair, uint4 curPair, PxgContactManagerInput npWorkItem, PxgShapeWgsl capsuleShape,
    inout PxgVec3 contacts[2], inout float separations[2])
{
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform capsuleTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef0 * 32u);
    const PxsCachedTransform trimeshTransformCached =
        pxgArenaLdCachedTransform(transformCache + npWorkItem.transformCacheRef1 * 32u);
    const PxgShapeWgsl heightfieldShape = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    const uint heightfieldGeomPtr = heightfieldShape.hullOrMeshPtrLo;
    const uint rows = pxgArenaU(heightfieldGeomPtr + 0u);
    const uint columns = pxgArenaU(heightfieldGeomPtr + 4u);
    const uint samples = heightfieldGeomPtr + 8u;
    const uint flags = (samples + rows * columns * 4u) & 0xffffu;

    uint3 adjTriIndices;
    PxgCvxTriangle currentTriangle;
    pxgCvxGetTriangleWgsl(currentTriangle, true, adjTriIndices, triangleIdx, heightfieldShape.scale,
        rows, columns, samples);

    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(sphereTrimeshPair + cmIdx * 56u);
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    const float contactDist =
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);
    const float capsuleRadius = capsuleShape.scale.scale.y;
    const float capsuleHalfHeight = capsuleShape.scale.scale.x;

    const PxgTransform heighfieldToCapsule =
        pxgTransformInvTransform(capsuleTransformCached.transform, trimeshTransformCached.transform);

    const PxgVec3 tmp = pxgQuatGetBasisVector0(capsuleTransformCached.transform.q) * capsuleHalfHeight;
    const PxgVec3 capsuleCenterInMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, capsuleTransformCached.transform.p);
    const PxgVec3 p0 = capsuleCenterInMesh + tmp;
    const PxgVec3 p1 = capsuleCenterInMesh - tmp;

    const float inflatedRadius = capsuleRadius + contactDist;
    const PxgVec3 triNormal = pxgNormalized(pxgCvxTriangleDenormalizedNormal(currentTriangle));
    const float dist = pxgDot(capsuleCenterInMesh - currentTriangle.verts[0], triNormal);

    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3Zero();
    float t, u, v;
    const float sqDist = pxgDistanceSegmentTriangleSquared(p0, p1, currentTriangle.verts[0],
        currentTriangle.verts[1], currentTriangle.verts[2], t, u, v);

    const float sqInflatedRadius = inflatedRadius * inflatedRadius;
    float separation = PXG_MAX_REAL;
    bool deferred = false;
    if (dist >= 0.0f && sqInflatedRadius > sqDist)
    {
        const uint triFlags = pxgComputeTriangleFlagsWgsl(currentTriangle, triNormal, adjTriIndices,
            flags, heightfieldShape.scale, rows, columns, samples);

        if (pxgSelectNormal(u, v, triFlags))
        {
            patchNormal = triNormal;
        }
        else if (sqDist > 0.0f)
        {
            patchNormal = triNormal;
        }
        else
        {
            const PxgVec3 pointOnSegment = p0 + (p1 - p0) * t;
            const float w = 1.0f - (u + v);
            const PxgVec3 pointOnTriangle = currentTriangle.verts[0] * w +
                currentTriangle.verts[1] * u + currentTriangle.verts[2] * v;
            patchNormal = pxgNormalized(pointOnSegment - pointOnTriangle);
            deferred = true;
        }

        nbOutputContacts = pxgGenerateContacts(currentTriangle.verts[0], currentTriangle.verts[1],
            currentTriangle.verts[2], triNormal, patchNormal, p0, p1, inflatedRadius, contacts,
            separations);

        pxgGenerateEEContacts(currentTriangle.verts[0], currentTriangle.verts[1],
            currentTriangle.verts[2], patchNormal, p0, p1, sqInflatedRadius, contacts, separations,
            nbOutputContacts);

        for (uint i = 0u; i < nbOutputContacts; ++i)
        {
            contacts[i] = pxgTransformPoint(heighfieldToCapsule, contacts[i]);
            separation = min(separation, separations[i]);
        }
    }

    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.interm + sphereTriPairOffset * 4u, triangleIdx);
    const uint deferMask = (nbOutputContacts != 0u && !deferred) ? (1u << 31) : 0u;
    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.orderedInterm + sphereTriPairOffsetPadded * 4u,
        deferMask | triangleIdx);
    pxgArenaSetF(pxgCvxTriMidphasePtrsWgsl.maxDepth + sphereTriPairOffset * 4u, separation);

    const uint niAddr = pxgCvxTriMidphasePtrsWgsl.ni + sphereTriPairOffset * 16u;
    pxgArenaStVec3(niAddr, pxgQuatRotate(heighfieldToCapsule.q, -patchNormal));
    pxgArenaSetU(niAddr + 12u, (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexHeightfieldNarrowphase(
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint cvxTrimeshPair,
    uint cvxTriNIPtr,
    uint cvxTriContactsPtr,
    uint cvxTriMaxDepthPtr,
    uint cvxTriIntermPtr,
    uint orderedCvxTriIntermPtr,
    uint cvxTriSecondPassPairsPtr,
    uint stackPtr,
    uint nbPairsGlobal,
    uint nbPaddedPairsGlobal,
    uint nbSecondPassPairs,
    uint stackSizeBytes,
    uint tempConvexTriContacts,
    uint pTempContactIndex,
    uint maxTempMemRequirement,
    uint midphasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint nbPairs = pxgWgUniform(pxgArenaU(nbPairsGlobal));
    const uint nbPaddedPairs = pxgArenaU(nbPaddedPairsGlobal);

    if (groupThreadId.x == 0u)
    {
        pxgCvxTriMidphasePtrsWgsl = pxgMidphaseAllocatePtrsWgsl(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u && maxTempMemRequirement != 0u)
        {
            pxgArenaAtomicMaxU(maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * pxgArenaU(midphasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupId.x == 0u)
    {
        pxgArenaStPtr(cvxTriNIPtr, pxgCvxTriMidphasePtrsWgsl.ni);
        pxgArenaStPtr(cvxTriContactsPtr, pxgCvxTriMidphasePtrsWgsl.contacts);
        pxgArenaStPtr(cvxTriMaxDepthPtr, pxgCvxTriMidphasePtrsWgsl.maxDepth);
        pxgArenaStPtr(cvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.interm);
        pxgArenaStPtr(orderedCvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.orderedInterm);
        pxgArenaStPtr(cvxTriSecondPassPairsPtr, pxgCvxTriMidphasePtrsWgsl.secondPassPairs);
    }

    const uint gridBlocks = pxgGridDimX();
    for (uint base = groupId.x * 2u; base < nbPairs; base += gridBlocks * 2u)
    {
        for (uint w = 0u; w < 2u; ++w)
        {
            const uint globalWarpIndex = base + w;
            if (globalWarpIndex >= nbPairs)
                break;

            pxgConvexHeightfieldNarrowphaseCoreWgsl(globalWarpIndex, cmInputs, transformCache,
                contactDistance, gpuShapes, cvxTrimeshPair, nbSecondPassPairs,
                tempConvexTriContacts, stackSizeBytes / 16u, pTempContactIndex);

            GroupMemoryBarrierWithGroupSync();
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sphereHeightfieldNarrowphase(
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint cvxTrimeshPair,
    uint cvxTriNIPtr,
    uint cvxTriContactsPtr,
    uint cvxTriMaxDepthPtr,
    uint cvxTriIntermPtr,
    uint orderedCvxTriIntermPtr,
    uint cvxTriSecondPassPairsPtr,
    uint stackPtr,
    uint nbPairsGlobal,
    uint nbPaddedPairsGlobal,
    uint nbSecondPassPairs,
    uint stackSizeBytes,
    uint tempConvexTriContacts,
    uint pTempContactIndex,
    uint maxTempMemRequirement,
    uint midphasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint nbPairs = pxgWgUniform(pxgArenaU(nbPairsGlobal));
    const uint nbPaddedPairs = pxgArenaU(nbPaddedPairsGlobal);

    if (groupThreadId.x == 0u)
    {
        pxgCvxTriMidphasePtrsWgsl = pxgMidphaseAllocatePtrsWgsl(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u && maxTempMemRequirement != 0u)
        {
            pxgArenaAtomicMaxU(maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * pxgArenaU(midphasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupId.x == 0u)
    {
        pxgArenaStPtr(cvxTriNIPtr, pxgCvxTriMidphasePtrsWgsl.ni);
        pxgArenaStPtr(cvxTriContactsPtr, pxgCvxTriMidphasePtrsWgsl.contacts);
        pxgArenaStPtr(cvxTriMaxDepthPtr, pxgCvxTriMidphasePtrsWgsl.maxDepth);
        pxgArenaStPtr(cvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.interm);
        pxgArenaStPtr(orderedCvxTriIntermPtr, pxgCvxTriMidphasePtrsWgsl.orderedInterm);
        pxgArenaStPtr(cvxTriSecondPassPairsPtr, pxgCvxTriMidphasePtrsWgsl.secondPassPairs);
    }

    const uint lane = groupThreadId.x & 31u;
    const uint gridBlocks = pxgGridDimX();
    for (uint i = 0u; i < nbPairs; i += gridBlocks * 64u)
    {
        for (uint w = 0u; w < 2u; ++w)
        {
            const uint globalThreadIndex = groupId.x * 64u + w * 32u + lane + i;
            uint nbContacts = 0u;
            uint outMask = 0u;
            uint4 curPair = uint4(0u, 0u, 0u, 0u);

            PxgVec3 shContacts[2];
            shContacts[0] = pxgVec3Zero();
            shContacts[1] = pxgVec3Zero();
            float shSeparations[2];
            shSeparations[0] = 0.0f;
            shSeparations[1] = 0.0f;

            if (globalThreadIndex < nbPairs)
            {
                curPair = pxgArenaLdUint4(pxgCvxTriMidphasePtrsWgsl.pairsGPU + globalThreadIndex * 16u);
                const PxgContactManagerInput npWorkItem =
                    pxgArenaLdContactManagerInput(cmInputs + curPair.x * 16u);
                const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
                const uint type0 = shape0.type;
                if (type0 == PXG_GEOMETRY_SPHERE)
                {
                    nbContacts = pxgSphereHeightfieldNarrowphaseCoreWgsl(globalThreadIndex,
                        transformCache, contactDistance, gpuShapes, cvxTrimeshPair, curPair,
                        npWorkItem, shape0, shContacts[0], shSeparations[0], outMask);
                }
                else if (type0 == PXG_GEOMETRY_CAPSULE)
                {
                    nbContacts = pxgCapsuleHeightfieldNarrowphaseCoreWgsl(transformCache,
                        contactDistance, gpuShapes, cvxTrimeshPair, curPair, npWorkItem, shape0,
                        shContacts, shSeparations);
                }
            }

            const uint outMaskWriteMask = pxgBallot(outMask != 0u);
            const uint count = countbits(outMaskWriteMask);
            uint startIndex = 0u;
            const uint inclusiveSum = pxgWarpScanAdd(nbContacts);
            const uint totalContacts = pxgShfl(inclusiveSum, 31u);

            if (totalContacts != 0u)
            {
                if (count != 0u)
                {
                    if (lane == 0u)
                        startIndex = pxgArenaAtomicAddU(nbSecondPassPairs, count);
                    startIndex = pxgShfl(startIndex, 0u);
                    if (outMask != 0u)
                    {
                        const uint offset = pxgWarpScanExclusiveMask(outMaskWriteMask, lane);
                        pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.secondPassPairs + (startIndex + offset) * 4u,
                            outMask);
                    }
                }

                if (lane == 31u)
                    startIndex = pxgArenaAtomicAddU(pTempContactIndex, inclusiveSum);
                startIndex = pxgShfl(startIndex, 31u);
                startIndex += inclusiveSum - nbContacts;

                for (uint c = 0u; c < nbContacts; ++c)
                {
                    pxgArenaStFloat4(tempConvexTriContacts + (startIndex + c) * 16u,
                        float4(shContacts[c].x, shContacts[c].y, shContacts[c].z, shSeparations[c]));
                }

                if (nbContacts != 0u)
                {
                    const PxgConvexMeshPair pair = pxgArenaLdConvexMeshPair(cvxTrimeshPair + curPair.x * 56u);
                    const uint sphereTriPairOffset = uint(pair.startIndex) + curPair.z;
                    pxgArenaSetU(pxgCvxTriMidphasePtrsWgsl.contacts + sphereTriPairOffset * 4u, startIndex);
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void convexHeightfieldNarrowphase(
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr,
    PxgConvexTriContacts** cvxTriContactsPtr,
    float** cvxTriMaxDepthPtr,
    PxgConvexTriIntermediateData** cvxTriIntermPtr,
    uint** orderedCvxTriIntermPtr,
    uint** cvxTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbPairsGlobal,
    uint* nbPaddedPairsGlobal,
    uint* nbSecondPassPairs,
    uint stackSizeBytes,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    uint* maxTempMemRequirement,
    uint* midphasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbPairs = *nbPairsGlobal;
    const uint nbPaddedPairs = *nbPaddedPairsGlobal;

    // Each block assigns the corresponding pointers from the stack memory.
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        pxgCvxTriMidphasePtrs = pxgMidphaseAllocatePtrs(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u)
        {
            InterlockedMax(*maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * (*midphasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupThreadId.y == 0u && groupId.x == 0u)
    {
        *cvxTriNIPtr = (PxgConvexTriNormalAndIndex*)pxgCvxTriMidphasePtrs.ni;
        *cvxTriContactsPtr = (PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts;
        *cvxTriMaxDepthPtr = (float*)pxgCvxTriMidphasePtrs.maxDepth;
        *cvxTriIntermPtr = (PxgConvexTriIntermediateData*)pxgCvxTriMidphasePtrs.interm;
        *orderedCvxTriIntermPtr = (uint*)pxgCvxTriMidphasePtrs.orderedInterm;
        *cvxTriSecondPassPairsPtr = (uint*)pxgCvxTriMidphasePtrs.secondPassPairs;
    }

    for (uint globalWarpIndex = groupId.x * groupDim.y + groupThreadId.y; globalWarpIndex < nbPairs;
        globalWarpIndex += gridBlocks * groupDim.y)
    {
        pxgConvexHeightfieldNarrowphaseCore(globalWarpIndex, cmInputs, transformCache,
            contactDistance, gpuShapes, cvxTrimeshPair, pxgCvxTriMidphasePtrs, nbPairsGlobal,
            nbSecondPassPairs, tempConvexTriContacts, stackSizeBytes / 16u, pTempContactIndex,
            groupThreadId.y);
    }
}

uint pxgSphereHeightfieldNarrowphaseCore(uint globalThreadIndex, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgConvexMeshPair* sphereTrimeshPair, PxgMidphasePtrs midphasePtrs, uint4 curPair,
    PxgContactManagerInput npWorkItem, PxgShape sphereShape, uint* nbPairsGlobal,
    uint* nbSecondPassPairs, inout PxgVec3 outContact, inout float outSep, inout uint outMask)
{
    // Pair
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform sphereTransformCached = transformCache[npWorkItem.transformCacheRef0];
    const PxsCachedTransform trimeshTransformCached = transformCache[npWorkItem.transformCacheRef1];

    const PxgShape heightfieldShape = gpuShapes[npWorkItem.shapeRef1];

    // buildTriangleInformations
    uint* heightfieldGeomPtr = (uint*)heightfieldShape.hullOrMeshPtr;

    const uint rows = *heightfieldGeomPtr++;
    const uint columns = *heightfieldGeomPtr++;
    PxHeightFieldSample* samples = (PxHeightFieldSample*)heightfieldGeomPtr;

    uint4 triAdjTriIndices;
    PxgVec3 triLocV0, triLocV1, triLocV2;
    pxgCvxGetTriangleVerts(triLocV0, triLocV1, triLocV2, true, triAdjTriIndices, triangleIdx,
        heightfieldShape.scale, rows, columns, (PxHeightFieldSample*)samples);

    const PxgVec3 triNormal = pxgNormalized(pxgCross(triLocV1 - triLocV0, triLocV2 - triLocV0));

    const PxgConvexMeshPair pair = sphereTrimeshPair[cmIdx];
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    // Shapes
    const float contactDist =
        contactDistance[npWorkItem.transformCacheRef0] + contactDistance[npWorkItem.transformCacheRef1];
    const float sphereRadius = sphereShape.scale.scale.x;

    // Geometries: sphere.
    const PxgVec3 sphereCenterInTriMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, sphereTransformCached.transform.p);

    const float inflatedRadius = sphereRadius + contactDist;

    const float dist = pxgDot(sphereCenterInTriMesh - triLocV0, triNormal);

    float separation = PXG_MAX_REAL;
    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 closestP = pxgVec3(0.0f, 0.0f, 0.0f);
    // sphereCenter is in the local space of the triangle mesh.
    bool generateContact = false;
    bool faceContact = false;
    bool delayContacts = false;
    uint mask = 0u;
    const float sqDist = pxgDistancePointTriangleSquared(sphereCenterInTriMesh, triLocV0, triLocV1,
        triLocV2, triAdjTriIndices, closestP, generateContact, faceContact, mask);

    const float sqInflatedSphereRadius = inflatedRadius * inflatedRadius;
    // Sphere overlap with the triangles.
    if (dist >= 0.0f && sqInflatedSphereRadius > sqDist && generateContact)
    {
        uint4 unusedAdj = uint4(0u, 0u, 0u, 0u);
        switch (mask)
        {
        case PXG_CTID_eE01:
        {
            PxgVec3 triLocV0Adj, triLocV1Adj, triLocV2Adj;
            pxgCvxGetTriangleVerts(triLocV0Adj, triLocV1Adj, triLocV2Adj, false, unusedAdj,
                triAdjTriIndices.x, heightfieldShape.scale, rows, columns,
                (PxHeightFieldSample*)samples);
            const PxgVec3 triNormalAdj =
                pxgNormalized(pxgCross(triLocV1Adj - triLocV0Adj, triLocV2Adj - triLocV0Adj));

            generateContact = (pxgDot(triNormalAdj, triLocV2 - triLocV0Adj) < 0.0f);

            break;
        }
        case PXG_CTID_eE12:
        {
            PxgVec3 triLocV0Adj, triLocV1Adj, triLocV2Adj;
            pxgCvxGetTriangleVerts(triLocV0Adj, triLocV1Adj, triLocV2Adj, false, unusedAdj,
                triAdjTriIndices.y, heightfieldShape.scale, rows, columns,
                (PxHeightFieldSample*)samples);
            const PxgVec3 triNormalAdj =
                pxgNormalized(pxgCross(triLocV1Adj - triLocV0Adj, triLocV2Adj - triLocV0Adj));

            generateContact = (pxgDot(triNormalAdj, triLocV0 - triLocV0Adj) < 0.0f);

            break;
        }
        case PXG_CTID_eE02:
        {
            PxgVec3 triLocV0Adj, triLocV1Adj, triLocV2Adj;
            pxgCvxGetTriangleVerts(triLocV0Adj, triLocV1Adj, triLocV2Adj, false, unusedAdj,
                triAdjTriIndices.z, heightfieldShape.scale, rows, columns,
                (PxHeightFieldSample*)samples);
            const PxgVec3 triNormalAdj =
                pxgNormalized(pxgCross(triLocV1Adj - triLocV0Adj, triLocV2Adj - triLocV0Adj));

            generateContact = (pxgDot(triNormalAdj, triLocV1 - triLocV0Adj) < 0.0f);
            break;
        }
        default:
            break;
        }

        if (generateContact)
        {
            patchNormal = triNormal;
            if (!faceContact)
                patchNormal = pxgNormalized(sphereCenterInTriMesh - closestP);

            const float cosTheta = pxgDot(patchNormal, triNormal);
            const float tolerance = 0.996f; // around 5 degrees

            // Two normal projections less than 5 degrees apart: generate contacts.
            delayContacts = cosTheta <= tolerance;
            if (delayContacts)
            {
                outMask = globalThreadIndex | mask;
            }

            nbOutputContacts = 1u;
            separation = sqrt(sqDist);

            outContact = pxgVec3(0.0f, 0.0f, 0.0f);
            outSep = separation;
        }
    }

    float* sphereTriMaxDepth = (float*)midphasePtrs.maxDepth;
    sphereTriMaxDepth[sphereTriPairOffset] = separation;

    PxgConvexTriIntermediateData* sphereTriInterm = (PxgConvexTriIntermediateData*)midphasePtrs.interm;
    uint* orderedSphereTriInterm = (uint*)midphasePtrs.orderedInterm;
    sphereTriInterm[sphereTriPairOffset].gpuTriIndex = triangleIdx;
    orderedSphereTriInterm[sphereTriPairOffsetPadded] =
        (nbOutputContacts != 0u && !delayContacts) ? (0x80000000u | triangleIdx) : triangleIdx;

    PxgConvexTriNormalAndIndex* sphereTriNI = (PxgConvexTriNormalAndIndex*)midphasePtrs.ni;

    const uint delayContactMask = delayContacts ? PXG_CTNI_DEFERRED_CONTACT_MASK : 0u;

    // Rotate the normal into A space.
    const PxgVec3 worldNormal = pxgQuatRotate(trimeshTransformCached.transform.q, -patchNormal);
    sphereTriNI[sphereTriPairOffset].normal =
        pxgQuatRotateInv(sphereTransformCached.transform.q, worldNormal);
    sphereTriNI[sphereTriPairOffset].index =
        int(delayContactMask + (nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}

uint pxgComputeTriangleFlags(PxgCvxTriangle currentTriangle, PxgVec3 triNormal, uint3 adjTriIndices,
    uint16_t flags, PxgMeshScale scale, uint rows, uint columns, PxHeightFieldSample* samples)
{
    const bool boundaryCollisions = (flags & PXG_HF_NO_BOUNDARY_EDGES) == 0u;
    uint8_t triFlags = 0u;
    const uint nextInd[3] = { 2u, 0u, 1u };
    // Fill in the triangle flags.
    uint3 unusedAdj = uint3(0u, 0u, 0u);
    for (uint a = 0; a < 3u; ++a)
    {
        const uint adjIdx = a == 0u ? adjTriIndices.x : (a == 1u ? adjTriIndices.y : adjTriIndices.z);
        if (adjIdx != 0xffffffffu)
        {
            PxgCvxTriangle adjTri;

            pxgCvxGetTriangle(adjTri, false, unusedAdj, adjIdx, scale, rows, columns, samples);

            PxgVec3 adjNormal = pxgCvxTriangleDenormalizedNormal(adjTri);
            const uint otherIndex = nextInd[a];
            const float projD = pxgDot(adjNormal, currentTriangle.verts[otherIndex] - adjTri.verts[0]);
            if (projD < 0.0f)
            {
                adjNormal = pxgNormalized(adjNormal);

                const float proj = pxgDot(adjNormal, triNormal);

                if (proj < 0.997f)
                {
                    triFlags |= uint8_t(1u << (a + 3u));
                }
            }
            else if (boundaryCollisions)
            {
                triFlags |= uint8_t(1u << (a + 3u)); // Mark the boundary edge active.
            }
            else
            {
                triFlags |= uint8_t(1u << a); // Mark as silhouette edge.
            }
        }
    }

    return uint(triFlags);
}

uint pxgCapsuleHeightfieldNarrowphaseCore(uint globalThreadIndex, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistance, PxgShape* gpuShapes,
    PxgConvexMeshPair* sphereTrimeshPair, PxgMidphasePtrs midphasePtrs, uint4 curPair,
    PxgContactManagerInput npWorkItem, PxgShape capsuleShape, inout PxgVec3 contacts[2],
    inout float separations[2])
{
    // Pair
    const uint cmIdx = curPair.x;
    const uint triangleIdx = curPair.y;
    const uint testOffset = curPair.z;

    const PxsCachedTransform capsuleTransformCached = transformCache[npWorkItem.transformCacheRef0];
    const PxsCachedTransform trimeshTransformCached = transformCache[npWorkItem.transformCacheRef1];

    const PxgShape heightfieldShape = gpuShapes[npWorkItem.shapeRef1];

    // buildTriangleInformations
    uint* heightfieldGeomPtr = (uint*)heightfieldShape.hullOrMeshPtr;

    const uint rows = *heightfieldGeomPtr++;
    const uint columns = *heightfieldGeomPtr++;
    PxHeightFieldSample* samples = (PxHeightFieldSample*)heightfieldGeomPtr;

    heightfieldGeomPtr = heightfieldGeomPtr + rows * columns;

    // The reference reinterprets the *pointer variable* here, so the flags are
    // the low 16 bits of the sample-buffer address. Reproduced as-is so the A/B
    // matches.
    const uint16_t flags = uint16_t(uint64_t(heightfieldGeomPtr));

    uint3 adjTriIndices;
    PxgCvxTriangle currentTriangle; // height field local space triangle
    pxgCvxGetTriangle(currentTriangle, true, adjTriIndices, triangleIdx, heightfieldShape.scale,
        rows, columns, (PxHeightFieldSample*)samples);

    const PxgConvexMeshPair pair = sphereTrimeshPair[cmIdx];
    const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;
    const uint sphereTriPairOffsetPadded = uint(pair.roundedStartIndex) + testOffset;

    // Shapes
    const float contactDist =
        contactDistance[npWorkItem.transformCacheRef0] + contactDistance[npWorkItem.transformCacheRef1];
    const float capsuleRadius = capsuleShape.scale.scale.y;
    const float capsuleHalfHeight = capsuleShape.scale.scale.x;

    const PxgTransform heighfieldToCapsule =
        pxgTransformInvTransform(capsuleTransformCached.transform, trimeshTransformCached.transform);

    const PxgVec3 tmp = pxgQuatGetBasisVector0(capsuleTransformCached.transform.q) * capsuleHalfHeight;
    const PxgVec3 capsuleCenterInMesh =
        pxgTransformInvPoint(trimeshTransformCached.transform, capsuleTransformCached.transform.p);
    const PxgVec3 capsuleDirInMesh = pxgQuatRotateInv(trimeshTransformCached.transform.q, tmp);
    // Geometries: capsule in height-field local space.
    const PxgVec3 p0 = capsuleCenterInMesh + tmp;
    const PxgVec3 p1 = capsuleCenterInMesh - tmp;

    const float inflatedRadius = capsuleRadius + contactDist;

    const PxgVec3 triNormal = pxgNormalized(pxgCvxTriangleDenormalizedNormal(currentTriangle));

    const float dist = pxgDot(capsuleCenterInMesh - currentTriangle.verts[0], triNormal);

    uint nbOutputContacts = 0u;
    PxgVec3 patchNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 closestP = pxgVec3(0.0f, 0.0f, 0.0f);
    // sphereCenter is in the local space of the triangle mesh.

    float t, u, v;
    const float sqDist = pxgDistanceSegmentTriangleSquared(p0, p1, currentTriangle.verts[0],
        currentTriangle.verts[1], currentTriangle.verts[2], t, u, v);

    const float sqInflatedRadius = inflatedRadius * inflatedRadius;
    float separation = PXG_MAX_REAL;
    bool deferred = false;
    // Capsule overlap with the triangles.
    if (dist >= 0.0f && sqInflatedRadius > sqDist)
    {
        const uint triFlags = pxgComputeTriangleFlags(currentTriangle, triNormal, adjTriIndices,
            flags, heightfieldShape.scale, rows, columns, (PxHeightFieldSample*)samples);

        if (pxgSelectNormal(u, v, triFlags))
        {
            patchNormal = triNormal;
        }
        else
        {
            if (sqDist > 0.0f)
            {
                // The segment intersects the triangle.
                patchNormal = triNormal;
            }
            else
            {
                // Edge normal.
                const PxgVec3 pq = p1 - p0;
                const PxgVec3 pointOnSegment = p0 + pq * t;
                const float w = 1.0f - (u + v);
                const PxgVec3 pointOnTriangle = currentTriangle.verts[0] * w +
                    currentTriangle.verts[1] * u + currentTriangle.verts[2] * v;
                patchNormal = pxgNormalized(pointOnSegment - pointOnTriangle);
                deferred = true;
            }
        }

        nbOutputContacts = pxgGenerateContacts(currentTriangle.verts[0], currentTriangle.verts[1],
            currentTriangle.verts[2], triNormal, patchNormal, p0, p1, inflatedRadius, contacts,
            separations);

        pxgGenerateEEContacts(currentTriangle.verts[0], currentTriangle.verts[1],
            currentTriangle.verts[2], patchNormal, p0, p1, sqInflatedRadius, contacts, separations,
            nbOutputContacts);

        for (uint i = 0; i < nbOutputContacts; ++i)
        {
            // Transform the contact back to capsule space.
            contacts[i] = pxgTransformPoint(heighfieldToCapsule, contacts[i]);
            separation = min(separation, separations[i]);
        }
    }

    PxgConvexTriIntermediateData* sphereTriInterm = (PxgConvexTriIntermediateData*)midphasePtrs.interm;
    uint* orderedSphereTriInterm = (uint*)midphasePtrs.orderedInterm;
    sphereTriInterm[sphereTriPairOffset].gpuTriIndex = triangleIdx;
    const uint deferMask = (nbOutputContacts != 0u && !deferred) ? 1u << 31 : 0u;
    orderedSphereTriInterm[sphereTriPairOffsetPadded] = deferMask | triangleIdx;

    float* capsuleTriMaxDepth = (float*)midphasePtrs.maxDepth;
    capsuleTriMaxDepth[sphereTriPairOffset] = separation;

    PxgConvexTriNormalAndIndex* sphereTriNI = (PxgConvexTriNormalAndIndex*)midphasePtrs.ni;

    // Rotate the normal into A space.
    sphereTriNI[sphereTriPairOffset].normal = pxgQuatRotate(heighfieldToCapsule.q, -patchNormal);
    sphereTriNI[sphereTriPairOffset].index =
        int((nbOutputContacts << PXG_CTNI_NB_CONTACTS_SHIFT) + triangleIdx);

    return nbOutputContacts;
}

[shader("compute")]
[numthreads(32, 2, 1)]
void sphereHeightfieldNarrowphase(
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgConvexMeshPair* cvxTrimeshPair,
    PxgConvexTriNormalAndIndex** cvxTriNIPtr,
    PxgConvexTriContacts** cvxTriContactsPtr,
    float** cvxTriMaxDepthPtr,
    PxgConvexTriIntermediateData** cvxTriIntermPtr,
    uint** orderedCvxTriIntermPtr,
    uint** cvxTriSecondPassPairsPtr,
    uint8_t* stackPtr,
    uint* nbPairsGlobal,
    uint* nbPaddedPairsGlobal,
    uint* nbSecondPassPairs,
    uint stackSizeBytes,
    PxgConvexTriContact* tempConvexTriContacts,
    uint* pTempContactIndex,
    uint* maxTempMemRequirement,
    uint* midphasePairsNeeded,
    uint nbContactManagers,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbPairs = *nbPairsGlobal;
    const uint nbPaddedPairs = *nbPaddedPairsGlobal;

    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        pxgCvxTriMidphasePtrs = pxgMidphaseAllocatePtrs(stackPtr, nbPairs, nbPaddedPairs);
        if (groupId.x == 0u)
        {
            InterlockedMax(*maxTempMemRequirement,
                pxgCalculateConvexMeshPairMemRequirement() * (*midphasePairsNeeded) +
                    pxgCalculateAdditionalPadding(nbContactManagers));
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u && groupThreadId.y == 0u && groupId.x == 0u)
    {
        *cvxTriNIPtr = (PxgConvexTriNormalAndIndex*)pxgCvxTriMidphasePtrs.ni;
        *cvxTriContactsPtr = (PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts;
        *cvxTriMaxDepthPtr = (float*)pxgCvxTriMidphasePtrs.maxDepth;
        *cvxTriIntermPtr = (PxgConvexTriIntermediateData*)pxgCvxTriMidphasePtrs.interm;
        *orderedCvxTriIntermPtr = (uint*)pxgCvxTriMidphasePtrs.orderedInterm;
        *cvxTriSecondPassPairsPtr = (uint*)pxgCvxTriMidphasePtrs.secondPassPairs;
    }

    // Each thread handles one pair; the reference indexes with `blockDim.x`.
    for (uint i = 0; i < nbPairs; i += gridBlocks * groupDim.x)
    {
        const uint globalThreadIndex = groupId.x * groupDim.x + groupThreadId.x + i;

        uint nbContacts = 0u;
        uint outMask = 0u;
        uint4 curPair = uint4(0u, 0u, 0u, 0u);

        PxgVec3 shContacts[2];
        shContacts[0] = pxgVec3(0.0f, 0.0f, 0.0f);
        shContacts[1] = pxgVec3(0.0f, 0.0f, 0.0f);
        float shSeparations[2];
        shSeparations[0] = 0.0f;
        shSeparations[1] = 0.0f;

        if (globalThreadIndex < nbPairs)
        {
            // Pair
            curPair = ((uint4*)pxgCvxTriMidphasePtrs.pairsGPU)[globalThreadIndex];

            const PxgContactManagerInput npWorkItem = cmInputs[curPair.x];
            const PxgShape shape0 = gpuShapes[npWorkItem.shapeRef0];
            const uint type0 = shape0.type;
            if (type0 == PXG_GEOMETRY_SPHERE)
            {
                nbContacts = pxgSphereHeightfieldNarrowphaseCore(globalThreadIndex, cmInputs,
                    transformCache, contactDistance, gpuShapes, cvxTrimeshPair, pxgCvxTriMidphasePtrs,
                    curPair, npWorkItem, shape0, nbPairsGlobal, nbSecondPassPairs, shContacts[0],
                    shSeparations[0], outMask);
            }
            else if (type0 == PXG_GEOMETRY_CAPSULE)
            {
                nbContacts = pxgCapsuleHeightfieldNarrowphaseCore(globalThreadIndex, cmInputs,
                    transformCache, contactDistance, gpuShapes, cvxTrimeshPair, pxgCvxTriMidphasePtrs,
                    curPair, npWorkItem, shape0, shContacts, shSeparations);
            }
        }

        const uint outMaskWriteMask = pxgBallot(outMask != 0u);
        const uint count = countbits(outMaskWriteMask);
        uint startIndex = 0u;

        const uint threadIndexInWarp = groupThreadId.x & 31u;

        // Now output the contacts.
        const uint inclusiveSum = pxgWarpScanAdd(nbContacts);

        const uint totalContacts = pxgShfl(inclusiveSum, 31u);

        if (totalContacts != 0u)
        {
            if (count != 0u)
            {
                if (threadIndexInWarp == 0u)
                    startIndex = pxgAtomicAddU32(nbSecondPassPairs, count);

                startIndex = pxgShfl(startIndex, 0u);

                if (outMask != 0u)
                {
                    const uint offset = pxgWarpScanExclusiveMask(outMaskWriteMask, threadIndexInWarp);
                    ((uint*)pxgCvxTriMidphasePtrs.secondPassPairs)[startIndex + offset] = outMask;
                }
            }

            if (threadIndexInWarp == 31u)
                startIndex = pxgAtomicAddU32(pTempContactIndex, inclusiveSum);

            startIndex = pxgShfl(startIndex, 31u);

            startIndex += inclusiveSum - nbContacts;

            for (uint i = 0u; i < nbContacts; ++i)
            {
                tempConvexTriContacts[startIndex + i].contact_sepW = float4(shContacts[i].x,
                    shContacts[i].y, shContacts[i].z, shSeparations[i]);
            }

            if (nbContacts != 0u)
            {
                const uint cmIdx = curPair.x;
                const uint testOffset = curPair.z;

                const PxgConvexMeshPair pair = cvxTrimeshPair[cmIdx];
                const uint sphereTriPairOffset = uint(pair.startIndex) + testOffset;

                ((PxgConvexTriContacts*)pxgCvxTriMidphasePtrs.contacts)[sphereTriPairOffset].index = startIndex;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// softbodyPrimitives.cu: the contact reorder / remap kernels.
//
// PxgDeformableContactInfo.h mirrors (gpusimulationcontroller/include).

struct PxgFemFemContactInfo
{
    uint64_t pairInd0;
    uint32_t pairInd1;
    uint32_t auxInd;
};

#if PXG_WGSL
struct PxgFemFemContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint auxInd;
};

PxgFemFemContactInfoWgsl pxgArenaLdFemFemContactInfoWgsl(uint w)
{
    PxgFemFemContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.auxInd = pxgArenaU(w + 12u);
    return d;
}
void pxgArenaStFemFemContactInfoWgsl(uint w, PxgFemFemContactInfoWgsl d)
{
    pxgArenaSetU(w + 0u, d.pairInd0Lo);
    pxgArenaSetU(w + 4u, d.pairInd0Hi);
    pxgArenaSetU(w + 8u, d.pairInd1);
    pxgArenaSetU(w + 12u, d.auxInd);
}
#endif

struct PxgFemOtherContactInfo
{
    uint64_t pairInd0; // rigid / particle
    uint32_t pairInd1; // FEM id
    uint32_t rigidMatInd_isInCollision;
};

#if PXG_WGSL
struct PxgFemOtherContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint rigidMatInd_isInCollision;
};

PxgFemOtherContactInfoWgsl pxgArenaLdFemOtherContactInfoWgsl(uint w)
{
    PxgFemOtherContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.rigidMatInd_isInCollision = pxgArenaU(w + 12u);
    return d;
}
void pxgArenaStFemOtherContactInfoWgsl(uint w, PxgFemOtherContactInfoWgsl d)
{
    pxgArenaSetU(w + 0u, d.pairInd0Lo);
    pxgArenaSetU(w + 4u, d.pairInd0Hi);
    pxgArenaSetU(w + 8u, d.pairInd1);
    pxgArenaSetU(w + 12u, d.rigidMatInd_isInCollision);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void fem_reorderRigidContactsLaunch(
    uint contacts,
    uint normalpens,
    uint barycentrics,
    uint contactInfos,
    uint numContacts,
    uint remapByRigid,
    uint sortedContacts,
    uint sortedNormalPens,
    uint sortedBarycentrics,
    const uint sortedContactInfos,
    const uint sortedRigidIds,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint totalNumContacts = pxgArenaU(numContacts);
    const uint totalThreads = 256u * pxgGridDimX();
    const uint numIternations = (totalNumContacts + totalThreads - 1u) / totalThreads;

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * 256u + i * totalThreads;
        if (index >= totalNumContacts)
            return;

        const uint remapIndex = pxgArenaU(remapByRigid + index * 4u);

        pxgArenaStFloat4(sortedContacts + index * 16u, pxgArenaLdFloat4(contacts + remapIndex * 16u));
        pxgArenaStFloat4(sortedNormalPens + index * 16u, pxgArenaLdFloat4(normalpens + remapIndex * 16u));
        pxgArenaStFloat4(sortedBarycentrics + index * 16u, pxgArenaLdFloat4(barycentrics + remapIndex * 16u));

        const PxgFemOtherContactInfoWgsl contactInfo =
            pxgArenaLdFemOtherContactInfoWgsl(contactInfos + remapIndex * 16u);

        const uint rigidIdLo = contactInfo.pairInd0Lo;

        pxgArenaStFemOtherContactInfoWgsl(sortedContactInfos + index * 16u, contactInfo);
        pxgArenaSetU(sortedRigidIds + index * 8u, rigidIdLo);
        pxgArenaSetU(sortedRigidIds + index * 8u + 4u, contactInfo.pairInd0Hi);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void fem_reorderRigidContactsLaunch(
    float4* contacts,
    float4* normalpens,
    float4* barycentrics,
    PxgFemOtherContactInfo* contactInfos,
    uint* numContacts,
    uint* remapByRigid,
    float4* sortedContacts,
    float4* sortedNormalPens,
    float4* sortedBarycentrics,
    PxgFemOtherContactInfo* sortedContactInfos,
    uint64_t* sortedRigidIds,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint totalNumContacts = *numContacts;

    const uint numIternations =
        (totalNumContacts + groupDim.x * gridBlocks - 1u) / (groupDim.x * gridBlocks);

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * groupDim.x + i * groupDim.x * gridBlocks;
        if (index >= totalNumContacts)
            return;

        const uint remapIndex = remapByRigid[index];

        sortedContacts[index] = contacts[remapIndex];
        sortedNormalPens[index] = normalpens[remapIndex];
        sortedBarycentrics[index] = barycentrics[remapIndex];

        const PxgFemOtherContactInfo contactInfo = contactInfos[remapIndex];

        const uint64_t rigidId = contactInfo.pairInd0;

        sortedContactInfos[index] = contactInfo;
        sortedRigidIds[index] = rigidId;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_reorderPSContactsLaunch(
    uint contacts,
    uint normalpens,
    uint barycentrics,
    uint contactInfos,
    uint numContacts,
    uint remapByRigid,
    uint sortedContacts,
    uint sortedNormalPens,
    uint sortedBarycentrics,
    uint sortedContactInfos,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint totalNumContacts = pxgArenaU(numContacts);
    const uint totalThreads = 256u * pxgGridDimX();
    const uint numIternations = (totalNumContacts + totalThreads - 1u) / totalThreads;

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * 256u + i * totalThreads;
        if (index >= totalNumContacts)
            return;

        const uint remapIndex = pxgArenaU(remapByRigid + index * 4u);

        pxgArenaStFloat4(sortedContacts + index * 16u, pxgArenaLdFloat4(contacts + remapIndex * 16u));
        pxgArenaStFloat4(sortedNormalPens + index * 16u, pxgArenaLdFloat4(normalpens + remapIndex * 16u));
        pxgArenaStFloat4(sortedBarycentrics + index * 16u, pxgArenaLdFloat4(barycentrics + remapIndex * 16u));
        pxgArenaStFemFemContactInfoWgsl(sortedContactInfos + index * 16u,
            pxgArenaLdFemFemContactInfoWgsl(contactInfos + remapIndex * 16u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_reorderPSContactsLaunch(
    float4* contacts,
    float4* normalpens,
    float4* barycentrics,
    PxgFemFemContactInfo* contactInfos,
    uint* numContacts,
    uint* remapByRigid,
    float4* sortedContacts,
    float4* sortedNormalPens,
    float4* sortedBarycentrics,
    PxgFemFemContactInfo* sortedContactInfos,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint totalNumContacts = *numContacts;

    const uint numIternations =
        (totalNumContacts + groupDim.x * gridBlocks - 1u) / (groupDim.x * gridBlocks);

    for (uint i = 0; i < numIternations; ++i)
    {
        const uint index = groupThreadId.x + groupId.x * groupDim.x + i * groupDim.x * gridBlocks;
        if (index >= totalNumContacts)
            return;

        const uint remapIndex = remapByRigid[index];

        sortedContacts[index] = contacts[remapIndex];
        sortedNormalPens[index] = normalpens[remapIndex];
        sortedBarycentrics[index] = barycentrics[remapIndex];
        sortedContactInfos[index] = contactInfos[remapIndex];
    }
}
#endif

// ---------------------------------------------------------------------------
// Deformable index encoding (PxgSimulationCoreDesc.h).

static const uint PXG_BITSHIFT_TET_ID = 20u;
static const uint PXG_BITSHIFT_ELEMENT_ID = 20u;
static const uint PXG_MAX_NB_DEFORMABLE_VOLUME_TET = (1u << PXG_BITSHIFT_TET_ID) - 1u;
static const uint PXG_MAX_NB_DEFORMABLE_SURFACE_TRI = (1u << PXG_BITSHIFT_ELEMENT_ID) - 1u;

uint pxgCvxEncodeSoftBodyIndex(uint softBodyId, uint tetId)
{
    return (softBodyId << PXG_BITSHIFT_TET_ID) | tetId;
}

uint pxgCvxGetSoftBodyElementIndex(uint compressedId)
{
    return PXG_MAX_NB_DEFORMABLE_VOLUME_TET & compressedId;
}

uint pxgCvxGetSoftBodyId(uint compressedId) { return compressedId >> PXG_BITSHIFT_TET_ID; }

uint pxgCvxEncodeClothIndex(uint clothId, uint elementId)
{
    return (clothId << PXG_BITSHIFT_ELEMENT_ID) | elementId;
}

uint pxgCvxGetClothElementIndex(uint compressedId)
{
    return PXG_MAX_NB_DEFORMABLE_SURFACE_TRI & compressedId;
}

uint pxgCvxGetClothId(uint compressedId) { return compressedId >> PXG_BITSHIFT_ELEMENT_ID; }

// ---------------------------------------------------------------------------
// GuDistancePointTetrahedron.h

PxgVec3 pxgCvxClosestPtPointTetrahedron(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 d)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ad = d - a;
    const PxgVec3 bc = c - b;
    const PxgVec3 bd = d - b;

    // point to face 0, 1, 2
    PxgVec3 bestClosestPt = pxgDefClosestPtPointTriangle2(p, a, b, c, ab, ac);
    PxgVec3 diff = bestClosestPt - p;
    float bestSqDist = pxgDot(diff, diff);

    // 0, 2, 3
    PxgVec3 closestPt = pxgDefClosestPtPointTriangle2(p, a, c, d, ac, ad);
    diff = closestPt - p;
    float sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    // 0, 3, 1
    closestPt = pxgDefClosestPtPointTriangle2(p, a, d, b, ad, ab);
    diff = closestPt - p;
    sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    // 1, 3, 2
    closestPt = pxgDefClosestPtPointTriangle2(p, b, d, c, bd, bc);
    diff = closestPt - p;
    sqDist = pxgDot(diff, diff);
    if (sqDist < bestSqDist)
    {
        bestClosestPt = closestPt;
        bestSqDist = sqDist;
    }

    return bestClosestPt;
}

// ---------------------------------------------------------------------------
// convexNpCommon.h: TetCollideScratch + tetPrimitivesCollide2.

struct PxgTetCollideScratch
{
    PxgVec3 vA[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgVec3 vB[4];
    PxgSchlockGjkCachedData cachedData;
    PxgSchlockGjkOutput gjkOutput;

    PxgQuat rot0;
    PxgVec3 scale0;

    float contactDistance;
    float inSphereRadius0;
    float inSphereRadius1;

    PxgVec3 searchDir;

    uint8_t nbVertices0;
    uint8_t nbVertices1;

    uint tetIndex0;
    uint tetIndex1;
};

uint pxgTetPrimitivesCollide2<T : IPxgEpaBuffers>(T ctx, PxgVec3 searchDir, float contactDistance,
    float inSphereRadius0, float inSphereRadius1, uint nbVertices0, uint nbVertices1)
{
    const float convergenceRatio = 1.0f - 0.000225f;

    PxgVec3 initialDir = pxgVec3(1.0f, 0.0f, 0.0f);

    if (pxgMagnitudeSquared(searchDir) > 0.0f)
        initialDir = searchDir;

    uint gjkResult = pxgWgUniform(pxgGjk(ctx, nbVertices0, nbVertices1, initialDir, contactDistance,
        convergenceRatio));

    pxgWaveBarrier();

    if (gjkResult == PXG_GJK_RESULT_DISTANT)
        return PXG_GJK_RESULT_DISTANT;

    const bool separated = (gjkResult == PXG_GJK_RESULT_CLOSE);
    const bool anomaly =
        separated && pxgDot(ctx.getOutputClosestPointDir(), ctx.getOutputDirection()) < 0.999f;

    uint result = PXG_GJK_RESULT_CLOSE;

    if (pxgWgUniformB(!separated || anomaly))
    {
        uint epaResult = pxgEpa(ctx, nbVertices0, nbVertices1, convergenceRatio,
            0.5f * (inSphereRadius0 + inSphereRadius1));

        result = epaResult;

        pxgWaveBarrier();

        if (pxgWgUniformB(ctx.isOutputDegenerate()))
        {
            // Re-run GJK/EPA with another configuration.
            if (pxgLaneIndex() == 0u)
                ctx.setCacheSize(0u);
            pxgWaveBarrier();

            initialDir = pxgVec3(0.0f, 1.0f, 0.0f);

            gjkResult = pxgGjk(ctx, nbVertices0, nbVertices1, initialDir, contactDistance,
                convergenceRatio);

            pxgWaveBarrier();

            epaResult = pxgEpa(ctx, nbVertices0, nbVertices1, convergenceRatio,
                0.5f * (inSphereRadius0 + inSphereRadius1));

            result = epaResult;
        }
        pxgWaveBarrier();
    }
    return result;
}

// ---------------------------------------------------------------------------
// PxgDeformableContactInfo.h writers.

struct PxgSoftBodyContactWriter
{
    float4* outPoint;
    float4* outNormalPen;
    float4* outBarycentric0;
    float4* outBarycentric1;
    PxgFemFemContactInfo* outContactInfo;
    uint* totalContactCount;
    uint maxContacts;
};

bool pxgSoftBodyWriteContact(PxgSoftBodyContactWriter* w, uint index, float4 contact,
    float4 normalPen, float4 barycentric0, float4 barycentric1, uint pairId0, uint pairId1)
{
    if (index >= w->maxContacts)
        return false;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;

    w->outBarycentric0[index] = barycentric0;
    w->outBarycentric1[index] = barycentric1;

    w->outContactInfo[index].pairInd0 = uint64_t(pairId0);
    w->outContactInfo[index].pairInd1 = pairId1;

    return true;
}

struct PxgFEMContactWriter
{
    float4* outPoint;
    float4* outNormalPen;
    float4* outBarycentric;
    PxgFemOtherContactInfo* outContactInfo;
    uint* totalContactCount;

    // Sorting buffers. X is either Rigid or Particle.
    uint64_t* contactByX; // value
    uint* tempContactByX; // the lower 32 bits of the value
    uint* contactIndexSortedByX; // rank
    uint* contactSortedByX;

    uint maxNumContacts;
};

bool pxgFemWriteContactCore(PxgFEMContactWriter* w, uint index, float4 contact, float4 normalPen,
    uint64_t rigidId)
{
    if (index >= w->maxNumContacts)
        return false;

    w->contactByX[index] = rigidId;
    w->tempContactByX[index] = uint(rigidId & 0xffffffffull);
    w->contactIndexSortedByX[index] = index;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;

    return true;
}

bool pxgFemWriteContactNoBarycentric(PxgFEMContactWriter* w, uint index, float4 contact,
    float4 normalPen, uint64_t pairInd0, uint pairInd1, uint64_t rigidId)
{
    if (index >= w->maxNumContacts)
        return false;

    w->contactByX[index] = rigidId;
    w->tempContactByX[index] = uint(rigidId & 0xffffffffull);
    w->contactIndexSortedByX[index] = index;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;
    w->outContactInfo[index].pairInd0 = pairInd0;
    w->outContactInfo[index].pairInd1 = pairInd1;

    return true;
}

bool pxgFemWriteContact(PxgFEMContactWriter* w, uint index, float4 contact, float4 normalPen,
    float4 barycentric, uint64_t pairInd0, uint pairInd1, uint64_t id)
{
    if (index >= w->maxNumContacts)
        return false;

    pxgFemWriteContactNoBarycentric(w, index, contact, normalPen, pairInd0, pairInd1, id);
    w->outBarycentric[index] = barycentric;

    return true;
}

bool pxgFemWriteRigidVsDeformableContactNoBarycentric(PxgFEMContactWriter* w, uint index,
    float4 contact, float4 normalPen, uint64_t pairInd0, uint pairInd1, uint64_t rigidId,
    uint rigidBodyMaterialId)
{
    if (index >= w->maxNumContacts)
        return false;

    w->contactByX[index] = rigidId;
    w->tempContactByX[index] = uint(rigidId & 0xffffffffull);
    w->contactIndexSortedByX[index] = index;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;
    w->outContactInfo[index].pairInd0 = pairInd0;
    w->outContactInfo[index].pairInd1 = pairInd1;
    w->outContactInfo[index].rigidMatInd_isInCollision =
        (w->outContactInfo[index].rigidMatInd_isInCollision & 0x80000000u) |
        (rigidBodyMaterialId & 0x7fffffffu);
    w->outContactInfo[index].rigidMatInd_isInCollision &= ~0x80000000u;

    return true;
}

bool pxgFemWriteRigidVsDeformableContact(PxgFEMContactWriter* w, uint index, float4 contact,
    float4 normalPen, float4 barycentric, uint64_t pairInd0, uint pairInd1,
    uint rigidMaterialIndex, uint64_t rigidId)
{
    const bool result = pxgFemWriteContactCore(w, index, contact, normalPen, rigidId);
    if (result)
    {
        w->outBarycentric[index] = barycentric;
        w->outContactInfo[index].pairInd0 = pairInd0;
        w->outContactInfo[index].pairInd1 = pairInd1;
        w->outContactInfo[index].rigidMatInd_isInCollision =
            (w->outContactInfo[index].rigidMatInd_isInCollision & 0x80000000u) |
            (rigidMaterialIndex & 0x7fffffffu);
        w->outContactInfo[index].rigidMatInd_isInCollision &= ~0x80000000u;
    }
    return result;
}

bool pxgFemWriteRigidVsDeformableContact32(PxgFEMContactWriter* w, uint index, float4 contact,
    float4 normalPen, float4 barycentric, uint64_t pairInd0, uint pairInd1,
    uint rigidMaterialIndex, uint contactSortedByRigid_)
{
    if (index >= w->maxNumContacts)
        return false;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;
    w->outBarycentric[index] = barycentric;

    w->outContactInfo[index].pairInd0 = pairInd0;
    w->outContactInfo[index].pairInd1 = pairInd1;
    w->outContactInfo[index].rigidMatInd_isInCollision =
        (w->outContactInfo[index].rigidMatInd_isInCollision & 0x80000000u) |
        (rigidMaterialIndex & 0x7fffffffu);
    w->outContactInfo[index].rigidMatInd_isInCollision &= ~0x80000000u;

    w->contactSortedByX[index] = contactSortedByRigid_;
    w->contactIndexSortedByX[index] = index;

    return true;
}

bool pxgFemWriteContact32(PxgFEMContactWriter* w, uint index, float4 contact, float4 normalPen,
    float4 barycentric, uint64_t pairInd0, uint pairInd1, uint contactSortedByRigid_)
{
    if (index >= w->maxNumContacts)
        return false;

    w->outPoint[index] = contact;
    w->outNormalPen[index] = normalPen;
    w->outBarycentric[index] = barycentric;
    w->outContactInfo[index].pairInd0 = pairInd0;
    w->outContactInfo[index].pairInd1 = pairInd1;

    w->contactSortedByX[index] = contactSortedByRigid_;
    w->contactIndexSortedByX[index] = index;

    return true;
}

// ---------------------------------------------------------------------------
// softbodyPrimitives.cu: contact remap-to-simulation kernels.

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sb_other_contact_remap_to_simLaunch(
    uint softbodies,
    uint maxNumContacts,
    uint point,
    uint outBarycentric,
    uint outContactInfo,
    uint totalContactCount,
    uint prevContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint idxInWarp = groupThreadId.x;
    uint numContacts = 0u;
    uint startIndex = 0u;
    if (idxInWarp == 0u)
    {
        numContacts = pxgArenaU(totalContactCount);
        if (numContacts > maxNumContacts)
        {
            numContacts = maxNumContacts;
            if (groupId.x == 0u)
                pxgArenaSetU(totalContactCount, maxNumContacts);
        }
        startIndex = prevContactCount != 0u ? pxgArenaU(prevContactCount) : 0u;
    }
    numContacts = pxgShfl(numContacts, 0u);
    startIndex = pxgShfl(startIndex, 0u);
    const uint totalWarps = 16u * pxgGridDimX();

    for (uint warpIdx = 0u; warpIdx < 16u; ++warpIdx)
    {
        const uint globalWarpIdx = warpIdx + groupId.x * 16u;
        for (uint contactIndex = globalWarpIdx + startIndex; contactIndex < numContacts;
            contactIndex += totalWarps)
        {
            const float4 pt4 = pxgArenaLdFloat4(point + contactIndex * 16u);
            const PxgVec3 contact = pxgVec3(pt4.x, pt4.y, pt4.z);

            const PxgFemOtherContactInfoWgsl contactInfo =
                pxgArenaLdFemOtherContactInfoWgsl(outContactInfo + contactIndex * 16u);
            const uint pairInd1 = contactInfo.pairInd1;
            const uint softbodyId = pxgCvxGetSoftBodyId(pairInd1);
            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
            const uint tetInd = pxgCvxGetSoftBodyElementIndex(pairInd1);

            const uint endInd = pxgArenaU(softbody.mTetsAccumulatedRemapColToSim + tetInd * 4u);
            const uint startInd = (tetInd != 0u)
                ? pxgArenaU(softbody.mTetsAccumulatedRemapColToSim + (tetInd - 1u) * 4u) : 0u;
            const uint range = (endInd > startInd) ? (endInd - startInd) : 0u;
            const uint nbIterations = pxgShfl((range + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE, 0u);

            uint simTetInd = 0xffffffffu;
            float4 barycentric = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sqDist = PXG_MAX_REAL;
            uint foundMask = 0u;

            for (uint j = 0u; j < nbIterations && foundMask == 0u; ++j)
            {
                bool intersect = false;
                const uint workIndex = idxInWarp + j * PXG_WARP_SIZE;
                if (workIndex < range)
                {
                    const uint tmpSimTetInd = pxgArenaU(softbody.mTetsRemapColToSim + (startInd + workIndex) * 4u);
                    const uint4 simTet = pxgArenaLdUint4(softbody.mSimTetIndices + tmpSimTetInd * 16u);
                    const float4 v0 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.x * 16u);
                    const float4 v1 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.y * 16u);
                    const float4 v2 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.z * 16u);
                    const float4 v3 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.w * 16u);

                    const PxgVec3 a = pxgVec3(v0.x, v0.y, v0.z);
                    const PxgVec3 b = pxgVec3(v1.x, v1.y, v1.z);
                    const PxgVec3 c = pxgVec3(v2.x, v2.y, v2.z);
                    const PxgVec3 d = pxgVec3(v3.x, v3.y, v3.z);

                    float4 tmpBarycentric;
                    intersect = pxgDefComputeTetBarycentric(a, b, c, d, contact, tmpBarycentric, 1e-5f);
                    if (!intersect)
                    {
                        const PxgVec3 tmpClosest = pxgCvxClosestPtPointTetrahedron(contact, a, b, c, d);
                        const PxgVec3 v = contact - tmpClosest;
                        const float tmpDist = pxgDot(v, v);
                        if (tmpDist < sqDist)
                        {
                            sqDist = tmpDist;
                            simTetInd = tmpSimTetInd;
                            pxgDefComputeTetBarycentric(a, b, c, d, tmpClosest, barycentric, 1e-5f);
                        }
                    }
                    else
                    {
                        simTetInd = tmpSimTetInd;
                        barycentric = tmpBarycentric;
                        sqDist = 0.0f;
                    }
                }

                const uint resultWarp = pxgBallot(intersect);
                if (resultWarp != 0u)
                {
                    const uint firstThreadIntersect = firstbitlow(resultWarp);
                    if (idxInWarp == firstThreadIntersect)
                    {
                        const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                        pxgArenaSetU(outContactInfo + contactIndex * 16u + 8u, newPairInd);
                        pxgArenaStFloat4(outBarycentric + contactIndex * 16u, barycentric);
                    }
                    foundMask = resultWarp;
                }
            }

            if (foundMask == 0u)
            {
                uint winnerLane;
                sqDist = pxgCvxWarpMinLane(sqDist, winnerLane);
                if (idxInWarp == winnerLane)
                {
                    barycentric = clamp(barycentric, float4(0.0f, 0.0f, 0.0f, 0.0f),
                        float4(1.0f, 1.0f, 1.0f, 1.0f));
                    const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                    pxgArenaSetU(outContactInfo + contactIndex * 16u + 8u, newPairInd);
                    pxgArenaStFloat4(outBarycentric + contactIndex * 16u, barycentric);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_fem_contact_remap_to_simLaunch(
    uint softbodies,
    uint outBarycentric0,
    uint outBarycentric1,
    uint outContactInfo,
    uint totalContactCount,
    uint prevContactCount,
    uint maxNbContacts,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint idxInWarp = groupThreadId.x;
    const uint pairIndex = groupId.y;

    uint numContacts = 0u;
    uint startOffset = 0u;
    if (idxInWarp == 0u)
    {
        numContacts = pxgArenaU(totalContactCount);
        if (numContacts > maxNbContacts)
        {
            numContacts = maxNbContacts;
            if (groupId.x == 0u)
                pxgArenaSetU(totalContactCount, maxNbContacts);
        }
        startOffset = pxgArenaU(prevContactCount);
    }
    numContacts = pxgShfl(numContacts, 0u);
    startOffset = pxgShfl(startOffset, 0u);
    const uint totalWarps = 16u * pxgGridDimX();

    for (uint warpIdx = 0u; warpIdx < 16u; ++warpIdx)
    {
        const uint globalWarpIdx = warpIdx + groupId.x * 16u;
        for (uint contactIndex = globalWarpIdx + startOffset; contactIndex < numContacts;
            contactIndex += totalWarps)
        {
            const PxgFemFemContactInfoWgsl contactInfo =
                pxgArenaLdFemFemContactInfoWgsl(outContactInfo + contactIndex * 16u);
            const uint pairInd = (pairIndex == 1u) ? contactInfo.pairInd0Lo : contactInfo.pairInd1;
            const uint remapBarycentric = (pairIndex == 1u) ? outBarycentric0 : outBarycentric1;

            const float4 tBarycentric = pxgArenaLdFloat4(remapBarycentric + contactIndex * 16u);
            const PxgVec3 contact = pxgVec3(tBarycentric.x, tBarycentric.y, tBarycentric.z);

            const uint softbodyId = pxgCvxGetSoftBodyId(pairInd);
            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
            const uint tetInd = pxgCvxGetSoftBodyElementIndex(pairInd);

            const uint endInd = pxgArenaU(softbody.mTetsAccumulatedRemapColToSim + tetInd * 4u);
            const uint startInd = (tetInd != 0u)
                ? pxgArenaU(softbody.mTetsAccumulatedRemapColToSim + (tetInd - 1u) * 4u) : 0u;
            const uint range = (endInd > startInd) ? (endInd - startInd) : 0u;
            const uint nbIterations = pxgShfl((range + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE, 0u);

            uint simTetInd = 0xffffffffu;
            float4 barycentric = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float sqDist = PXG_MAX_REAL;
            uint winnerLane = 0xffffffffu;
            uint foundMask = 0u;

            for (uint j = 0u; j < nbIterations && foundMask == 0u; ++j)
            {
                bool intersect = false;
                const uint workIndex = idxInWarp + j * PXG_WARP_SIZE;
                if (workIndex < range)
                {
                    const uint tmpSimTetInd = pxgArenaU(softbody.mTetsRemapColToSim + (startInd + workIndex) * 4u);
                    const uint4 simTet = pxgArenaLdUint4(softbody.mSimTetIndices + tmpSimTetInd * 16u);
                    const float4 v0 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.x * 16u);
                    const float4 v1 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.y * 16u);
                    const float4 v2 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.z * 16u);
                    const float4 v3 = pxgArenaLdFloat4(softbody.mSimPosition_InvMass + simTet.w * 16u);

                    const PxgVec3 a = pxgVec3(v0.x, v0.y, v0.z);
                    const PxgVec3 b = pxgVec3(v1.x, v1.y, v1.z);
                    const PxgVec3 c = pxgVec3(v2.x, v2.y, v2.z);
                    const PxgVec3 d = pxgVec3(v3.x, v3.y, v3.z);

                    if (pxgIsValidTet(a, b, c, d))
                    {
                        float4 tmpBarycentric;
                        intersect = pxgDefComputeTetBarycentric(a, b, c, d, contact, tmpBarycentric, 1e-5f);
                        if (!intersect)
                        {
                            const PxgVec3 tmpClosest = pxgCvxClosestPtPointTetrahedron(contact, a, b, c, d);
                            const PxgVec3 v = contact - tmpClosest;
                            const float tmpDist = pxgDot(v, v);
                            if (tmpDist < sqDist)
                            {
                                sqDist = tmpDist;
                                simTetInd = tmpSimTetInd;
                                pxgDefComputeTetBarycentric(a, b, c, d, tmpClosest, barycentric, 1e-5f);
                            }
                        }
                        else
                        {
                            simTetInd = tmpSimTetInd;
                            barycentric = tmpBarycentric;
                        }
                    }
                }

                const uint resultWarp = pxgBallot(intersect);
                if (resultWarp != 0u)
                {
                    const uint firstThreadIntersect = firstbitlow(resultWarp);
                    if (idxInWarp == firstThreadIntersect)
                    {
                        const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                        if (pairIndex == 1u)
                        {
                            pxgArenaSetU(outContactInfo + contactIndex * 16u + 0u, newPairInd);
                            pxgArenaSetU(outContactInfo + contactIndex * 16u + 4u, 0u);
                        }
                        else
                        {
                            pxgArenaSetU(outContactInfo + contactIndex * 16u + 8u, newPairInd);
                        }
                        pxgArenaStFloat4(remapBarycentric + contactIndex * 16u, barycentric);
                    }
                    foundMask = resultWarp;
                }
            }

            if (foundMask == 0u)
            {
                sqDist = pxgCvxWarpMinLane(sqDist, winnerLane);
                if (idxInWarp == winnerLane)
                {
                    barycentric = clamp(barycentric, float4(0.0f, 0.0f, 0.0f, 0.0f),
                        float4(1.0f, 1.0f, 1.0f, 1.0f));
                    const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                    if (pairIndex == 1u)
                    {
                        pxgArenaSetU(outContactInfo + contactIndex * 16u + 0u, newPairInd);
                        pxgArenaSetU(outContactInfo + contactIndex * 16u + 4u, 0u);
                    }
                    else
                    {
                        pxgArenaSetU(outContactInfo + contactIndex * 16u + 8u, newPairInd);
                    }
                    pxgArenaStFloat4(remapBarycentric + contactIndex * 16u, barycentric);
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void sb_other_contact_remap_to_simLaunch(
    PxgSoftBody* softbodies,
    uint maxNumContacts,
    float4* point,
    float4* outBarycentric,
    PxgFemOtherContactInfo* outContactInfo,
    uint* totalContactCount,
    uint* prevContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIdx = groupThreadId.y;
    if (warpIdx >= groupDim.y)
        return;
    const uint idxInWarp = groupThreadId.x;

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;

    uint numContacts = *totalContactCount;

    if (numContacts > maxNumContacts)
    {
        numContacts = maxNumContacts;
        if (idxInWarp == 0u && globalWarpIdx == 0u)
            *totalContactCount = maxNumContacts;
    }

    const uint startIndex = prevContactCount != (uint*)0 ? *prevContactCount : 0u;

    // Each warp remaps the contacts from the collision mesh to the simulation mesh.
    for (uint contactIndex = globalWarpIdx + startIndex; contactIndex < numContacts;
        contactIndex += gridBlocks * groupDim.y)
    {
        const PxgVec3 contact = pxgVec3(point[contactIndex].x, point[contactIndex].y,
            point[contactIndex].z);

        PxgFemOtherContactInfo* contactInfo = &outContactInfo[contactIndex];

        const uint pairInd1 = contactInfo->pairInd1;

        const uint softbodyId = pxgCvxGetSoftBodyId(pairInd1);
        PxgSoftBody* softbody = &softbodies[softbodyId];
        const uint tetInd = pxgCvxGetSoftBodyElementIndex(pairInd1);

        uint4* simTetrahedrons = softbody->mSimTetIndices;
        float4* simVerts = softbody->mSimPosition_InvMass;
        uint* tetRemapColToSim = softbody->mTetsRemapColToSim;
        uint* tetAccumulatedRemap = softbody->mTetsAccumulatedRemapColToSim;

        const uint endInd = tetAccumulatedRemap[tetInd];
        const uint startInd = (tetInd != 0u) ? tetAccumulatedRemap[tetInd - 1u] : 0u;
        const uint range = endInd - startInd;

        const uint nbIterations = (range + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE;

        // Result variables.
        uint simTetInd = 0xffffffffu;
        float4 barycentric = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sqDist = PXG_MAX_REAL;
        bool valid = false;

        for (uint j = 0; j < nbIterations; ++j)
        {
            bool intersect = false;

            const uint workIndex = idxInWarp + j * PXG_WARP_SIZE;
            if (workIndex < range)
            {
                const uint index = startInd + workIndex;
                const uint tmpSimTetInd = tetRemapColToSim[index];
                const uint4 simTet = simTetrahedrons[tmpSimTetInd];
                const float4 v0 = simVerts[simTet.x];
                const float4 v1 = simVerts[simTet.y];
                const float4 v2 = simVerts[simTet.z];
                const float4 v3 = simVerts[simTet.w];

                const PxgVec3 a = pxgVec3(v0.x, v0.y, v0.z);
                const PxgVec3 b = pxgVec3(v1.x, v1.y, v1.z);
                const PxgVec3 c = pxgVec3(v2.x, v2.y, v2.z);
                const PxgVec3 d = pxgVec3(v3.x, v3.y, v3.z);

                float4 tmpBarycentric;

                intersect = pxgDefComputeTetBarycentric(a, b, c, d, contact, tmpBarycentric, 1e-5f);

                if (!intersect)
                {
                    const PxgVec3 tmpClosest = pxgCvxClosestPtPointTetrahedron(contact, a, b, c, d);
                    const PxgVec3 v = contact - tmpClosest;
                    const float tmpDist = pxgDot(v, v);
                    if (tmpDist < sqDist)
                    {
                        sqDist = tmpDist;
                        simTetInd = tmpSimTetInd;
                        pxgDefComputeTetBarycentric(a, b, c, d, tmpClosest, barycentric, 1e-5f);
                    }
                }
                else
                {
                    simTetInd = tmpSimTetInd;
                    barycentric = tmpBarycentric;
                    sqDist = 0.0f;
                }
            }

            const uint resultWarp = pxgBallot(intersect);

            // If any of the candidate sim tets overlap, take the first one and abort.
            if (resultWarp != 0u)
            {
                const uint firstThreadIntersect = firstbitlow(resultWarp);
                if (idxInWarp == firstThreadIntersect)
                {
                    const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                    outContactInfo[contactIndex].pairInd1 = newPairInd;
                    outBarycentric[contactIndex] = barycentric;
                }

                valid = true;
                break;
            }
        }

        if (!valid)
        {
            // If no contact intersects, keep the shortest distance.
            uint winnerLane;
            sqDist = pxgCvxWarpMinLane(sqDist, winnerLane);

            if (idxInWarp == winnerLane)
            {
                barycentric.x = clamp(barycentric.x, 0.0f, 1.0f);
                barycentric.y = clamp(barycentric.y, 0.0f, 1.0f);
                barycentric.z = clamp(barycentric.z, 0.0f, 1.0f);
                barycentric.w = clamp(barycentric.w, 0.0f, 1.0f);

                const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                outContactInfo[contactIndex].pairInd1 = newPairInd;
                outBarycentric[contactIndex] = barycentric;
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 16, 1)]
void sb_fem_contact_remap_to_simLaunch(
    PxgSoftBody* softbodies,
    float4* outBarycentric0,
    float4* outBarycentric1,
    PxgFemFemContactInfo* outContactInfo,
    uint* totalContactCount,
    uint* prevContactCount,
    uint maxNbContacts,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIdx = groupThreadId.y;
    if (warpIdx >= groupDim.y)
        return;
    const uint idxInWarp = groupThreadId.x;
    // First grid reads pairInd0, second grid reads pairInd1.
    const uint pairIndex = groupId.y;

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;

    uint numContacts = *totalContactCount;
    if (numContacts > maxNbContacts)
    {
        numContacts = maxNbContacts;
        if (idxInWarp == 0u && globalWarpIdx == 0u)
            *totalContactCount = maxNbContacts;
    }
    const uint startOffset = *prevContactCount;

    // Each warp remaps the contacts from the collision mesh to the simulation mesh.
    for (uint contactIndex = globalWarpIdx + startOffset; contactIndex < numContacts;
        contactIndex += gridBlocks * groupDim.y)
    {
        const PxgFemFemContactInfo contactInfo = outContactInfo[contactIndex];

        uint64_t pairInd = contactInfo.pairInd1;
        float4* remapBarycentric = outBarycentric1;
        if (pairIndex == 1u)
        {
            pairInd = contactInfo.pairInd0;
            remapBarycentric = outBarycentric0;
        }

        // The contacts are stored in the barycentric array.
        const float4 tBarycentric = remapBarycentric[contactIndex];
        const PxgVec3 contact = pxgVec3(tBarycentric.x, tBarycentric.y, tBarycentric.z);

        const uint softbodyId = pxgCvxGetSoftBodyId(uint(pairInd));
        PxgSoftBody* softbody = &softbodies[softbodyId];
        const uint tetInd = pxgCvxGetSoftBodyElementIndex(uint(pairInd));

        uint4* simTetrahedrons = softbody->mSimTetIndices;
        float4* simVerts = softbody->mSimPosition_InvMass;
        uint* tetRemapColToSim = softbody->mTetsRemapColToSim;
        uint* tetAccumulatedRemap = softbody->mTetsAccumulatedRemapColToSim;

        const uint endInd = tetAccumulatedRemap[tetInd];
        const uint startInd = (tetInd != 0u) ? tetAccumulatedRemap[tetInd - 1u] : 0u;
        const uint range = endInd - startInd;

        const uint nbIterations = (range + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE;

        uint simTetInd = 0xffffffffu;
        float4 barycentric = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sqDist = PXG_MAX_REAL;
        uint winnerLane = 0xffffffffu;
        bool valid = false;
        bool hasTet = false;
        for (uint j = 0; j < nbIterations; ++j)
        {
            bool intersect = false;

            const uint workIndex = idxInWarp + j * PXG_WARP_SIZE;
            if (workIndex < range)
            {
                const uint index = startInd + workIndex;
                const uint tmpSimTetInd = tetRemapColToSim[index];
                const uint4 simTet = simTetrahedrons[tmpSimTetInd];
                const float4 v0 = simVerts[simTet.x];
                const float4 v1 = simVerts[simTet.y];
                const float4 v2 = simVerts[simTet.z];
                const float4 v3 = simVerts[simTet.w];

                const PxgVec3 a = pxgVec3(v0.x, v0.y, v0.z);
                const PxgVec3 b = pxgVec3(v1.x, v1.y, v1.z);
                const PxgVec3 c = pxgVec3(v2.x, v2.y, v2.z);
                const PxgVec3 d = pxgVec3(v3.x, v3.y, v3.z);

                if (pxgIsValidTet(a, b, c, d))
                {
                    hasTet = true;
                    float4 tmpBarycentric;

                    intersect = pxgDefComputeTetBarycentric(a, b, c, d, contact, tmpBarycentric, 1e-5f);

                    if (!intersect)
                    {
                        const PxgVec3 tmpClosest = pxgCvxClosestPtPointTetrahedron(contact, a, b, c, d);
                        const PxgVec3 v = contact - tmpClosest;
                        const float tmpDist = pxgDot(v, v);
                        if (tmpDist < sqDist)
                        {
                            sqDist = tmpDist;
                            simTetInd = tmpSimTetInd;
                            pxgDefComputeTetBarycentric(a, b, c, d, tmpClosest, barycentric, 1e-5f);
                        }
                    }
                    else
                    {
                        simTetInd = tmpSimTetInd;
                        barycentric = tmpBarycentric;
                    }
                }
            }

            const uint resultWarp = pxgBallot(intersect);

            if (resultWarp != 0u)
            {
                const uint firstThreadIntersect = firstbitlow(resultWarp);
                if (idxInWarp == firstThreadIntersect)
                {
                    const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                    if (pairIndex == 1u)
                        outContactInfo[contactIndex].pairInd0 = uint64_t(newPairInd);
                    else
                        outContactInfo[contactIndex].pairInd1 = newPairInd;
                    remapBarycentric[contactIndex] = barycentric;
                }

                valid = true;
                break;
            }
        }

        if (!valid)
        {
            // If none of the contacts intersect, keep the shortest distance.
            sqDist = pxgCvxWarpMinLane(sqDist, winnerLane);

            if (idxInWarp == winnerLane)
            {
                barycentric.x = clamp(barycentric.x, 0.0f, 1.0f);
                barycentric.y = clamp(barycentric.y, 0.0f, 1.0f);
                barycentric.z = clamp(barycentric.z, 0.0f, 1.0f);
                barycentric.w = clamp(barycentric.w, 0.0f, 1.0f);

                const uint newPairInd = pxgCvxEncodeSoftBodyIndex(softbodyId, simTetInd);
                if (pairIndex == 1u)
                    outContactInfo[contactIndex].pairInd0 = uint64_t(newPairInd);
                else
                    outContactInfo[contactIndex].pairInd1 = newPairInd;
                remapBarycentric[contactIndex] = barycentric;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sphereCollision.cuh

// 0 is sphere, 1 is sphere; point = [x, y, z, pen].
uint pxgCvxSphereSphere(PxgTransform transform0, PxgTransform transform1, float r0, float r1,
    float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 p0 = transform0.p;
    const PxgVec3 p1 = transform1.p;

    const PxgVec3 _delta = p0 - p1;
    const float distanceSq = pxgDot(_delta, _delta);
    const float radiusSum = r0 + r1;
    const float inflatedSum = radiusSum + contactDist;

    if ((inflatedSum * inflatedSum) > distanceSq)
    {
        const float eps = 1e-4f;
        const float dist = sqrt(distanceSq);
        const PxgVec3 normal = (eps >= dist) ? pxgVec3(1.0f, 0.0f, 0.0f) : (_delta * (1.0f / dist));
        const PxgVec3 point = p1 + (normal * r1);
        const float pen = dist - radiusSum;

        outPointPen = float4(point.x, point.y, point.z, pen);
        outNormal = normal;

        return 1u;
    }

    outPointPen = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    return 0u;
}

uint pxgCvxSphereSpherePoint(PxgVec3 p0, PxgVec3 p1, float r0, float r1, float contactDist,
    out float4 outNormalPen)
{
    const PxgVec3 _delta = p0 - p1;
    const float distanceSq = pxgDot(_delta, _delta);
    const float radiusSum = r0 + r1;
    const float inflatedSum = radiusSum + contactDist;

    if ((inflatedSum * inflatedSum) > distanceSq)
    {
        const float eps = 1e-4f;
        const float dist = sqrt(distanceSq);
        const PxgVec3 normal = (eps >= dist) ? pxgVec3(1.0f, 0.0f, 0.0f) : (_delta * (1.0f / dist));
        const float pen = dist - radiusSum;

        outNormalPen = float4(normal.x, normal.y, normal.z, pen);

        return 1u;
    }

    outNormalPen = float4(0.0f, 0.0f, 0.0f, 0.0f);
    return 0u;
}

float pxgCvxDistancePointSegmentSquared(PxgVec3 a, PxgVec3 b, PxgVec3 p, out float param)
{
    const PxgVec3 ap = p - a;
    const PxgVec3 ab = b - a;

    const float nom = pxgDot(ap, ab);
    const float denom = pxgDot(ab, ab);
    const float tValue = clamp(nom / denom, 0.0f, 1.0f);
    const float t = denom > 0.0f ? tValue : 0.0f;
    const PxgVec3 v = ap - (ab * t);
    param = t;
    return pxgDot(v, v);
}

// Shared body of the three spherebox overloads. `worldSpace` selects whether
// the normal / contact point are rotated / transformed into world space (the
// two transform overloads) or left in box space (the local-space overload).
void pxgCvxSphereBoxCore(PxgVec3 sphereOrigin, PxgVec3 sphereCenter, float sphereRadius,
    PxgVec3 boxExtents, float contactDist, PxgTransform transform1, bool worldSpace, out uint result,
    out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 nBoxExtents = -boxExtents;

    const float inflatedSum = sphereRadius + contactDist;
    const float sqInflatedSum = inflatedSum * inflatedSum;

    const float x = clamp(sphereCenter.x, nBoxExtents.x, boxExtents.x);
    const float y = clamp(sphereCenter.y, nBoxExtents.y, boxExtents.y);
    const float z = clamp(sphereCenter.z, nBoxExtents.z, boxExtents.z);
    const PxgVec3 p = pxgVec3(x, y, z);
    const PxgVec3 v = sphereCenter - p;
    const float lengthSq = pxgDot(v, v);

    result = 0u;
    outPointPen = float4(0.0f, 0.0f, 0.0f, 0.0f);
    outNormal = pxgVec3(0.0f, 0.0f, 0.0f);

    if (sqInflatedSum > lengthSq) // intersect
    {
        // Check whether the sphere center is inside the box.
        const bool bX = boxExtents.x >= abs(sphereCenter.x);
        const bool bY = boxExtents.y >= abs(sphereCenter.y);
        const bool bZ = boxExtents.z >= abs(sphereCenter.z);

        const bool bInsideBox = bX && bY && bZ;
        if (bInsideBox) // sphere center inside the box
        {
            // Pick directions and sign.
            const PxgVec3 absP = pxgVec3(abs(p.x), abs(p.y), abs(p.z));
            const PxgVec3 distToSurface = boxExtents - absP;

            // Assume z is the smallest element of distToSurface.
            PxgVec3 localNorm = p.z >= 0.0f ? pxgVec3(0.0f, 0.0f, 1.0f) : pxgVec3(0.0f, 0.0f, -1.0f);
            float dist = -distToSurface.z;
            if (distToSurface.x <= distToSurface.y && distToSurface.x <= distToSurface.z)
            {
                localNorm = p.x >= 0.0f ? pxgVec3(1.0f, 0.0f, 0.0f) : pxgVec3(-1.0f, 0.0f, 0.0f);
                dist = -distToSurface.x;
            }
            else if (distToSurface.y <= distToSurface.z)
            {
                localNorm = p.y >= 0.0f ? pxgVec3(0.0f, 1.0f, 0.0f) : pxgVec3(0.0f, -1.0f, 0.0f);
                dist = -distToSurface.y;
            }

            // Separation so far is just the embedding of the center point; the
            // radius still has to be pushed out.
            const PxgVec3 normal = worldSpace ? pxgQuatRotate(transform1.q, localNorm) : localNorm;
            const float penetration = dist - sphereRadius;
            const PxgVec3 point = sphereOrigin - normal * dist;

            outPointPen = float4(point.x, point.y, point.z, penetration);
            outNormal = normal;
        }
        else
        {
            // Closest point from the center to the box surface.
            // Match the CPU reference: sqrt() plus a division, rather than the vendor-specific
            // low-precision rsqrt() approximation.
            const float length = sqrt(lengthSq);
            const float recipLength = 1.0f / length;
            const PxgVec3 locNorm = v * recipLength;
            const float penetration = length - sphereRadius;
            const PxgVec3 normal = worldSpace ? pxgQuatRotate(transform1.q, locNorm) : locNorm;
            const PxgVec3 point = worldSpace ? pxgTransformPoint(transform1, p) : p;

            outPointPen = float4(point.x, point.y, point.z, penetration);
            outNormal = normal;
        }
        result = 1u;
    }
}

// 0 is sphere, 1 is box.
uint pxgCvxSphereBox(PxgTransform transform0, PxgTransform transform1, float sphereRadius,
    PxgVec3 boxExtents, float contactDist, out float4 outPointPen, out PxgVec3 outNormal)
{
    const PxgVec3 sphereOrigin = transform0.p;
    const PxgVec3 sphereCenter = pxgTransformInvPoint(transform1, sphereOrigin);

    uint result;
    pxgCvxSphereBoxCore(sphereOrigin, sphereCenter, sphereRadius, boxExtents, contactDist,
        transform1, true, result, outPointPen, outNormal);
    return result;
}

uint pxgCvxSphereBoxPoint(PxgVec3 sphereOrigin, PxgTransform transform1, float sphereRadius,
    PxgVec3 boxExtents, float contactDist, out float4 outNormalPen)
{
    const PxgVec3 sphereCenter = pxgTransformInvPoint(transform1, sphereOrigin);

    uint result;
    PxgVec3 normal;
    float4 pointPen;
    pxgCvxSphereBoxCore(sphereOrigin, sphereCenter, sphereRadius, boxExtents, contactDist,
        transform1, true, result, pointPen, normal);
    outNormalPen = float4(normal.x, normal.y, normal.z, pointPen.w);
    return result;
}

// Sphere is in the local space of the box; the normal is in the box frame.
uint pxgCvxSphereBoxLocal(PxgVec3 sphereCenter, float sphereRadius, PxgVec3 boxExtents,
    float contactDist, out float4 outNormalPen)
{
    uint result;
    PxgVec3 normal;
    float4 pointPen;
    pxgCvxSphereBoxCore(sphereCenter, sphereCenter, sphereRadius, boxExtents, contactDist,
        pxgTransformIdentity(), false, result, pointPen, normal);
    outNormalPen = float4(normal.x, normal.y, normal.z, pointPen.w);
    return result;
}

// ---------------------------------------------------------------------------
// deformableElementFilter.cuh

bool pxgCvxFilterFind(PxgRigidFilterPair* pairs, uint nbPairs, PxgRigidFilterPair pair,
    bool ignoreIndex2)
{
    // Binary search.
    uint l = 0u;
    uint r = nbPairs;

    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgRigidFilterPair p = pairs[mid];

        int cmp = 0;
        if (pair.index0 < p.index0)
            cmp = -1;
        else if (pair.index0 > p.index0)
            cmp = 1;
        else if (pair.index1 < p.index1)
            cmp = -1;
        else if (pair.index1 > p.index1)
            cmp = 1;
        else if (pair.index2 < p.index2)
            cmp = -1;
        else if (pair.index2 > p.index2)
            cmp = 1;

        if (cmp == 0 || (ignoreIndex2 && pair.index0 == p.index0 && pair.index1 == p.index1))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

bool pxgCvxFilterFindRigid(PxgRigidFilterPair* pairs, uint nbPairs, uint64_t rigidId,
    uint compressedParticleId)
{
    PxgRigidFilterPair pair;
    pair.index0 = rigidId;
    pair.index1 = uint64_t(compressedParticleId);
    pair.index2 = 0u;
    return pxgCvxFilterFind(pairs, nbPairs, pair, true);
}

uint pxgCvxFilterFindRange(uint value, uint* values, uint length)
{
    if (length == 0u)
        return 0u;

    uint l = 0u;
    uint r = length;
    while (l < r)
    {
        const uint m = (l + r) / 2u;
        if (values[m] > value)
            r = m;
        else
            l = m + 1u;
    }
    return r - 1u;
}

#endif
