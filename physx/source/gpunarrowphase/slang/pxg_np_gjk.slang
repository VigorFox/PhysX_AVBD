// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the squawk GJK/EPA stack:
//   gpunarrowphase/include/schlockShared.h
//   gpunarrowphase/src/CUDA/gjk.cuh
//   gpunarrowphase/src/CUDA/epa.cuh
// plus the kernels that drive it (cudaGJKEPA.cu, convexCoreCollision.cu,
// convexMeshMidphase.cu).
//
// The reference stores the simplex as one `PxReal` per lane, so a four-vertex
// simplex plus its four normals is exactly one warp. Every `__shfl_sync` in the
// reference is a `WaveShuffle` here; `__shfl_up_sync` becomes an explicit
// modulo lane index, and `__syncwarp()` becomes `AllMemoryBarrierWithWaveSync()`
// (Slang has no warp execution barrier, and `AllMemoryBarrierWithWaveSync()` is only a
// fence).
//
// This file is its own translation unit (`pxg_np_gjk_common.slang`) so it can
// be developed in parallel with the convex/triangle, deformable and particle
// layers.

#ifndef PXG_NP_GJK_SLANG_H
#define PXG_NP_GJK_SLANG_H

#include "pxg_np_reduction.slang"
#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"
#include "pxg_np_convexmidphase.slang"

// ---------------------------------------------------------------------------
// Warp helpers the reference gets from nputils.cuh / utils.cuh / shuffle.cuh.

static const uint PXG_GJK_DEGENERATE = 0xffffu;

// __shfl_down_sync(m, v, d)
uint pxgShflDownU32(uint value, uint delta)
{
    return pxgShfl(value, (pxgLaneIndex() + delta) & (PXG_WARP_SIZE - 1u));
}

float pxgShflDown(float value, uint delta)
{
    return pxgShfl(value, (pxgLaneIndex() + delta) & (PXG_WARP_SIZE - 1u));
}

// __shfl_up_sync(m, v, d)
float pxgShflUpF32(float value, uint delta)
{
    return pxgShfl(value, (pxgLaneIndex() - delta) & (PXG_WARP_SIZE - 1u));
}

// nputils.cuh: dot() over a warp-vector, result valid on the x lane of each
// four-lane group.
float pxgGjkDot(float a, float b)
{
    const float x = a * b;
    return x + pxgShflDown(x, 1u) + pxgShflDown(x, 2u);
}

// nputils.cuh: cross() over two warp-vectors.
float pxgGjkCross(float a, float b, uint cp0, uint cp1)
{
    return pxgShfl(a, cp0) * pxgShfl(b, cp1) - pxgShfl(a, cp1) * pxgShfl(b, cp0);
}

// nputils.cuh: splatV()
float pxgSplatV(uint index, float v)
{
    return pxgShfl(v, (index << 2) | (pxgLaneIndex() & 3u));
}

// nputils.cuh: splatX()
float pxgSplatX(float a)
{
    return pxgShfl(a, pxgLaneIndex() & 28u);
}

// nputils.cuh: magnitude()
float pxgGjkMagnitude(float x)
{
    return pxgSplatX(sqrt(pxgGjkDot(x, x)));
}

// utils.cuh: lowestSetBit()
uint pxgLowestSetBit(uint val) { return val & (0u - val); }

// utils.cuh: highestSetIndex() == 31 - __clz(val). `firstbithigh` already
// returns that bit index, so no further arithmetic is needed.
uint pxgHighestSetIndex(uint val) { return uint(firstbithigh(val)); }

// nputils.cuh: packXFlags<N>()
uint pxgPackXFlags2(uint a)
{
    return pxgBallot(pxgShfl(a, (pxgLaneIndex() << 2) & (PXG_WARP_SIZE - 1u)) != 0u) & 0x3u;
}

uint pxgPackXFlags3(uint a)
{
    return pxgBallot(pxgShfl(a, (pxgLaneIndex() << 2) & (PXG_WARP_SIZE - 1u)) != 0u) & 0x7u;
}

bool pxgAnyX2(uint a) { return pxgPackXFlags2(a) != 0u; }
bool pxgAnyX3(uint a) { return pxgPackXFlags3(a) != 0u; }
bool pxgAllX3(uint a) { return pxgPackXFlags3(a) == 0x7u; }

int pxgNext3(int x) { return x == 2 ? 0 : x + 1; }
int pxgPrev3(int x) { return x == 0 ? 2 : x - 1; }

#if !PXG_WGSL
// nputils.cuh: loadV3Unsafe() -- the 4th component is the padding lane.
float pxgLoadV3Unsafe(PxgVec3* v)
{
    return ((float*)v)[pxgLaneIndex() & 3u];
}

// nputils.cuh: storeV3()
void pxgStoreV3(PxgVec3* v, uint index, float value)
{
    const uint lane = index << 2;
    const uint tI = pxgLaneIndex();
    if (tI >= lane && tI < lane + 3u)
        ((float*)v)[tI & 3u] = value;
}
#endif

// nputils.cuh: shuffleDot()
float pxgShuffleDot(PxgVec3 v0, uint shuffle0, PxgVec3 v1)
{
    return pxgShfl(v0.x, shuffle0) * v1.x + pxgShfl(v0.y, shuffle0) * v1.y +
        pxgShfl(v0.z, shuffle0) * v1.z;
}

// reduction.cuh: warpReduction<MinOpFloat, float>(mask, input, winnerLaneIndex)
float pxgWarpReductionMinLane(float value, out uint winnerLane)
{
    float best = value;
    for (uint reductionRadius = PXG_WARP_SIZE >> 1; reductionRadius > 0u; reductionRadius >>= 1)
        best = min(best, pxgShflXor(best, reductionRadius));
    winnerLane = pxgLowestSetIndex(pxgBallot(best == value));
    return best;
}

float pxgWarpReductionMaxLane(float value, out uint winnerLane)
{
    float best = value;
    for (uint reductionRadius = PXG_WARP_SIZE >> 1; reductionRadius > 0u; reductionRadius >>= 1)
        best = max(best, pxgShflXor(best, reductionRadius));
    winnerLane = pxgLowestSetIndex(pxgBallot(best == value));
    return best;
}

// PxPlane mirror (foundation/PxPlane.h).
struct PxgSchlockPlane
{
    PxgVec3 n;
    float d;
};

float pxgSchlockPlaneDistance(PxgSchlockPlane p, PxgVec3 v) { return pxgDot(p.n, v) + p.d; }

// cudaNpCommon.h: convex hull poly-data bit fields.
uint pxgGetNbVerts(uint val) { return (val >> 8) & 0xffu; }
uint pxgGetNbPolygons(uint val) { return val & 0xffu; }
uint pxgGetNbEdges(uint val) { return val >> 16; }
uint pxgGetVRef8(uint val) { return val >> 16; }

// PxTransform::isValid() / identity.
bool pxgTransformIsValid(PxgTransform t)
{
    return isfinite(t.p.x) && isfinite(t.p.y) && isfinite(t.p.z) && isfinite(t.q.x) &&
        isfinite(t.q.y) && isfinite(t.q.z) && isfinite(t.q.w);
}

PxgTransform pxgTransformIdentity()
{
    PxgTransform t;
    t.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    t.p = pxgVec3(0.0f, 0.0f, 0.0f);
    return t;
}

void pxgSwapShape(inout PxgShape a, inout PxgShape b)
{
    const PxgShape t = a;
    a = b;
    b = t;
}

// PxsContactManagerOutputCounts -- four PxU8 flags.
struct PxsContactManagerOutputCounts
{
    uint8_t nbPatches;
    uint8_t prevPatches;
    uint8_t statusFlag;
    uint8_t unused;
};

#if PXG_WGSL
// Pack the four PxU8 flags at exact x64 host byte offsets (4 bytes total).
struct PxsContactManagerOutputCountsWgsl
{
    uint nbPatches;
    uint prevPatches;
    uint statusFlag;
    uint unused;
};

void pxgArenaStContactManagerOutputCountsWgsl(uint w, PxsContactManagerOutputCountsWgsl d)
{
    const uint packed = (d.nbPatches & 0xffu)
        | ((d.prevPatches & 0xffu) << 8u)
        | ((d.statusFlag & 0xffu) << 16u)
        | ((d.unused & 0xffu) << 24u);
    pxgArenaSetU(w, packed);
}
#endif

// cudaNpCommon.h: invalidate_BoxConvex(), with the threshold table selected by
// index instead of by pointer (Slang cannot take the address of a static const
// array).
bool pxgGjkInvalidateBoxConvex(PxgVec3 curRelPos, PxgQuat curQuatA, PxgQuat curQuatB,
    PxgVec3 preRelPos, PxgQuat preRelQuatA, PxgQuat preRelQuatB, float minMargin, float radiusA,
    float radiusB, uint manifold_NumContacts, uint thresholdSet)
{
    const float ratio = thresholdSet == 0u
        ? pxgLocalInvalidateThresholdsConvex[manifold_NumContacts]
        : (thresholdSet == 1u ? pxgLocalInvalidateThresholdsSphere[manifold_NumContacts]
            : pxgLocalInvalidateThresholdsConvex[manifold_NumContacts]);
    const float thresholdP = minMargin * ratio;
    const float deltaP = pxgMaxTransformPositionDelta(curRelPos, preRelPos);

    const float thresholdQ = thresholdSet == 0u
        ? pxgLocalInvalidateQuatThresholdsConvex[manifold_NumContacts]
        : (thresholdSet == 1u ? pxgLocalInvalidateQuatThresholdsSphere[manifold_NumContacts]
            : pxgLocalInvalidateQuatThresholdsConvexPlane[manifold_NumContacts]);
    const float deltaQA = pxgQuatDot(curQuatA, preRelQuatA);
    const float deltaQB = pxgQuatDot(curQuatB, preRelQuatB);

    bool generateContacts = (deltaP > thresholdP) || (thresholdQ > deltaQA) || (thresholdQ > deltaQB);
    if (!generateContacts)
    {
        const float aRadian = deltaQA < 1.0f ? acos(deltaQA) : 0.0f;
        const float bRadian = deltaQB < 1.0f ? acos(deltaQB) : 0.0f;

        const float travelDistA = aRadian * radiusA;
        const float travelDistB = bRadian * radiusB;

        generateContacts = (travelDistA > thresholdP) || (travelDistB > thresholdP);
    }
    return generateContacts;
}

#if PXG_WGSL
PxgContactManagerInput pxgArenaLdContactManagerInputGjk(uint w)
{
    PxgContactManagerInput d;
    d.shapeRef0 = pxgArenaU(w + 0u);
    d.shapeRef1 = pxgArenaU(w + 4u);
    d.transformCacheRef0 = pxgArenaU(w + 8u);
    d.transformCacheRef1 = pxgArenaU(w + 12u);
    return d;
}

void pxgArenaAtomicSetU8Gjk(uint byteAddr, uint val8)
{
    const uint wordAddr = byteAddr & ~3u;
    const uint shift = (byteAddr & 3u) * 8u;
    pxgArenaAtomicAnd(wordAddr, ~(0xffu << shift));
    if ((val8 & 0xffu) != 0u)
        pxgArenaAtomicOr(wordAddr, (val8 & 0xffu) << shift);
}

bool pxgGjkInvalidateBoxConvexWgsl(PxgVec3 curRelPos, PxgQuat curQuatA, PxgQuat curQuatB,
    PxgVec3 preRelPos, PxgQuat preRelQuatA, PxgQuat preRelQuatB, float minMargin, float radiusA,
    float radiusB, uint manifold_NumContacts, uint thresholdSet)
{
    const float ratio = thresholdSet == 0u
        ? pxgLocalInvalidateThresholdsConvex[manifold_NumContacts]
        : (thresholdSet == 1u ? pxgLocalInvalidateThresholdsSphere[manifold_NumContacts]
            : pxgLocalInvalidateThresholdsConvex[manifold_NumContacts]);
    const float thresholdP = minMargin * ratio;
    const float deltaP = pxgMaxTransformPositionDelta(curRelPos, preRelPos);

    const float thresholdQ = thresholdSet == 0u
        ? pxgLocalInvalidateQuatThresholdsConvex[manifold_NumContacts]
        : (thresholdSet == 1u ? pxgLocalInvalidateQuatThresholdsSphere[manifold_NumContacts]
            : pxgLocalInvalidateQuatThresholdsConvexPlane[manifold_NumContacts]);
    const float deltaQA = pxgQuatDot(curQuatA, preRelQuatA);
    const float deltaQB = pxgQuatDot(curQuatB, preRelQuatB);

    bool generateContacts = (deltaP > thresholdP) || (thresholdQ > deltaQA) || (thresholdQ > deltaQB);
    if (!generateContacts)
    {
        const float aRadian = deltaQA < 1.0f ? acos(deltaQA) : 0.0f;
        const float bRadian = deltaQB < 1.0f ? acos(deltaQB) : 0.0f;

        const float travelDistA = aRadian * radiusA;
        const float travelDistB = bRadian * radiusB;

        generateContacts = (travelDistA > thresholdP) || (travelDistB > thresholdP);
    }
    return generateContacts;
}
#endif

// ---------------------------------------------------------------------------
// schlockShared.h

static const uint PXG_EPA_MAX_VERTS = 18u;
static const uint PXG_EPA_MAX_FACES = 2u * PXG_EPA_MAX_VERTS - 4u;

uint pxgSchlockEncodeIndices(uint a, uint b) { return 0x3f800000u | (b << 8) | a; }
uint pxgSchlockAIndex(uint indices) { return indices & 0xffu; }
uint pxgSchlockBIndex(uint indices) { return (indices >> 8) & 0xffu; }

struct PxgSchlockCachedVertex
{
    PxgVec3 v;
    uint indices;
};

PxgVec3 pxgSchlockCachedVertexGetV(PxgSchlockCachedVertex c) { return pxgVec3(c.v.x, c.v.y, c.v.z); }
uint pxgSchlockCachedVertexA(PxgSchlockCachedVertex c) { return pxgSchlockAIndex(c.indices); }
uint pxgSchlockCachedVertexB(PxgSchlockCachedVertex c) { return pxgSchlockBIndex(c.indices); }

struct PxgSchlockGjkCachedData
{
    PxgSchlockCachedVertex vertices[4];
    PxgVec3 normals[4];
    float normalsD[4];
    uint size;
};

// GjkResult::Enum
static const uint PXG_GJK_RESULT_DISTANT = 0u;
static const uint PXG_GJK_RESULT_CLOSE = 1u;
static const uint PXG_GJK_RESULT_OVERLAP = 2u;

struct PxgSchlockGjkOutput
{
    PxgVec3 direction;
    float lowerBound;
    float upperBound;
    PxgVec3 closestPointA;
    PxgVec3 closestPointB;
    uint8_t degenerate;
    PxgVec3 closestPointDir;
};

// schlockShared.h: barycentrics()
void pxgSchlockBarycentrics(PxgVec3 a, PxgVec3 b, PxgVec3 c, out float u, out float v,
    out float w, PxgVec3 p)
{
    const PxgVec3 m = pxgCross(b - a, c - a);
    const PxgVec3 ma = pxgVec3(abs(m.x), abs(m.y), abs(m.z));
    const PxgVec3 a1 = pxgCross(b - p, c - p);
    const PxgVec3 a2 = pxgCross(c - p, a - p);

    float d;
    if (ma.x >= ma.y && ma.x >= ma.z)
    {
        d = 1.0f / m.x;
        u = a1.x * d;
        v = a2.x * d;
    }
    else if (ma.y >= ma.z)
    {
        d = 1.0f / m.y;
        u = a1.y * d;
        v = a2.y * d;
    }
    else
    {
        d = 1.0f / m.z;
        u = a1.z * d;
        v = a2.z * d;
    }

    w = 1.0f - u - v;
}

// schlockShared.h: Vec3I8 -- three packed bytes.
uint pxgVec3I8Make(int a, int b, int c)
{
    return uint(a) | (uint(b) << 8) | (uint(c) << 16);
}

uint pxgVec3I8Get(uint v, uint i) { return (v >> (i << 3)) & 0xffu; }

uint pxgVec3I8Set(uint v, uint i, uint value)
{
    return (v & ~(0xffu << (i << 3))) | (value << (i << 3));
}

int pxgVec3I8GetInt(uint v) { return int(v); }

// ---------------------------------------------------------------------------
// gjk.cuh

float pxgGjkSetNormal0(float z, float nV, uint index)
{
    const float tmpV = pxgSplatV(index, nV);
    const uint tI = pxgLaneIndex();
    return (tI < 16u || tI > 19u) ? z : tmpV;
}

float pxgGjkSetNormal123(float z, float nV)
{
    const float tmpV = pxgShflUpF32(nV, 20u);
    return pxgLaneIndex() < 20u ? z : tmpV;
}

float pxgGetVec3Comp(PxgVec3 v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : v.z);
}

void pxgSetVec3Comp(inout PxgVec3 v, uint i, float val)
{
    if (i == 0u)
        v.x = val;
    else if (i == 1u)
        v.y = val;
    else
        v.z = val;
}

float pxgSchlockCachedDataGetFloat(PxgSchlockGjkCachedData d, uint idx)
{
    if (idx < 16u)
    {
        const uint vi = idx >> 2;
        const uint c = idx & 3u;
        const PxgSchlockCachedVertex cv = d.vertices[vi];
        return c < 3u ? pxgGetVec3Comp(cv.v, c) : asfloat(cv.indices);
    }
    if (idx < 28u)
    {
        const uint ni = (idx - 16u) / 3u;
        const uint c = (idx - 16u) % 3u;
        return pxgGetVec3Comp(d.normals[ni], c);
    }
    return d.normalsD[idx - 28u];
}

interface IPxgGjkBuffers
{
    PxgVec3 getVA(uint i);
    PxgVec3 getVB(uint i);

    uint getCacheSize();
    void setCacheSize(uint s);
    PxgSchlockCachedVertex getCacheVertex(uint i);
    void setCacheVertex(uint i, PxgSchlockCachedVertex v);
    void setCacheNormal(uint i, PxgVec3 n);
    void setCacheNormalD(uint i, float d);
    float loadCacheFloat(uint idx);

    void setOutputDirection(PxgVec3 dir);
    void setOutputBounds(float lowerBound, float upperBound);
    void setOutputDegenerate(uint8_t degenerate);
    void setOutputClosestPointDir(PxgVec3 dir);
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b);
    PxgVec3 getOutputDirection();
    PxgVec3 getOutputClosestPointDir();
    bool isOutputDegenerate();
};

interface IPxgEpaBuffers : IPxgGjkBuffers
{
    PxgVec3 getEpaVertex(uint i);
    void setEpaVertex(uint i, PxgVec3 v);
    uint16_t getEpaIndex(uint i);
    void setEpaIndex(uint i, uint16_t idx);
    PxgVec3 getEpaBestDir();
    void setEpaBestDir(PxgVec3 d);
    uint8_t getEpaLoop(uint i);
    void setEpaLoop(uint i, uint8_t v);
    uint8_t getEpaEdge(uint i);
    void setEpaEdge(uint i, uint8_t v);
    uint8_t getEpaNext(uint i);
    void setEpaNext(uint i, uint8_t v);
};

float pxgGjkLoadSimplex<T : IPxgGjkBuffers>(T ctx)
{
    return ctx.loadCacheFloat(pxgLaneIndex());
}

void pxgGjkStoreSimplex<T : IPxgGjkBuffers>(T ctx, float z)
{
    const uint tI = pxgLaneIndex();
    const uint k4 = (tI >= 4u && tI < 8u) ? (tI - 4u) : 0u;
    const uint base = (tI < 4u) ? (tI << 2) : (16u + k4 * 3u);
    const uint l3 = (tI < 4u) ? (base + 3u) : 0u;

    const float v0 = pxgShfl(z, base);
    const float v1 = pxgShfl(z, base + 1u);
    const float v2 = pxgShfl(z, base + 2u);
    const float v3 = pxgShfl(z, l3);

    if (tI < 4u)
    {
        PxgSchlockCachedVertex cv;
        cv.v = pxgVec3(v0, v1, v2);
        cv.indices = asuint(v3);
        ctx.setCacheVertex(tI, cv);
    }
    else if (tI < 8u)
    {
        ctx.setCacheNormal(tI - 4u, pxgVec3(v0, v1, v2));
    }
    else if (tI >= 28u)
    {
        ctx.setCacheNormalD(tI - 28u, z);
    }
}

uint pxgGjkClosestPointTri(inout float zV, float cV, out float closestPoint)
{
    const uint tI = pxgLaneIndex();
    const uint cp0I = (tI & 28u) | uint(pxgNext3(int(tI & 3u)));
    const uint cp1I = (tI & 28u) | uint(pxgPrev3(int(tI & 3u)));

    closestPoint = 0.0f;
    const float eV = cV - zV;
    const float lD = pxgSplatX(pxgGjkDot(eV, eV));
    if (pxgAnyX2(lD == 0.0f ? 1u : 0u))
        return PXG_GJK_DEGENERATE;

    const float tmp = pxgShflXor(eV, 4u);
    const float shortEdgeV = pxgShflXor(lD, 4u) < lD ? tmp : eV;
    const float mV = pxgGjkCross(pxgShflXor(zV, 4u) - zV, shortEdgeV, cp0I, cp1I);

    const float pS = pxgGjkDot(eV, cV);
    const uint uS = (pxgGjkDot(pxgGjkCross(mV, eV, cp0I, cp1I), cV) <= 0.0f) ? 1u : 0u;

    if (!pxgAnyX2(uS))
    {
        const float projD = pxgShfl(pxgGjkDot(mV, cV), 0u);
        closestPoint = pxgSplatV(0u, mV * projD / pxgSplatX(pxgGjkDot(mV, mV)));
        const uint flip = projD < 0.0f ? 1u : 0u;
        const float mV2 = (tI & 3u) == 3u ? projD : mV;
        zV = pxgGjkSetNormal0(zV, mV2, flip);
        return flip != 0u ? 0x0123u : 0x1023u;
    }

    // __ffs returns 0 for no bit, 1 for lsb.
    uint eid = firstbitlow(pxgPackXFlags2(uS & (pS > 0.0f ? 1u : 0u))) + 1u;
    if (eid != 0u)
    {
        eid = eid - 1u;
        closestPoint = pxgSplatV(eid, cV - eV * pxgSplatX(pS) / lD);
        return (eid << 8) | 0x22u;
    }

    closestPoint = cV;
    return 0x0021u;
}

uint pxgGjkClosestPointTet(inout float zV, float dV, out float closestPoint)
{
    closestPoint = 0.0f;

    const float n0V = pxgSplatV(4u, zV);
    if (pxgShfl(uint(pxgGjkDot(n0V, dV) > pxgGjkDot(n0V, zV) ? 1u : 0u), 0u) != 0u)
        return PXG_GJK_DEGENERATE;

    const uint tI = pxgLaneIndex();
    const uint cp0I = (tI & 28u) | uint(pxgNext3(int(tI & 3u)));
    const uint cp1I = (tI & 28u) | uint(pxgPrev3(int(tI & 3u)));
    const uint vNextI = tI > 7u ? tI - 8u : tI + 4u;
    const uint vPrevI = tI < 4u ? tI + 8u : tI - 4u;
    const float eV = dV - zV;
    const float lD = pxgSplatX(pxgGjkDot(eV, eV));
    if (pxgAnyX3(lD == 0.0f ? 1u : 0u))
        return PXG_GJK_DEGENERATE;

    const float tmp = pxgShfl(eV, vNextI);
    const float shortEdgeV = pxgShfl(lD, vNextI) < lD ? tmp : eV;
    float nV = pxgGjkCross(shortEdgeV, pxgShfl(zV, vNextI) - zV, cp0I, cp1I);
    const float aS = pxgGjkDot(nV, dV);
    const float gS = pxgGjkDot(pxgShfl(zV, vPrevI), nV);

    if (pxgAnyX3(aS <= gS ? 1u : 0u))
        return PXG_GJK_DEGENERATE;

    const float tmpV = pxgShflUpF32(aS, 3u);
    nV = (tI & 3u) == 3u ? tmpV : nV;

    if (pxgAllX3(aS > 0.0f ? 1u : 0u))
    {
        zV = pxgGjkSetNormal123(zV, nV);
        return 0x2104u;
    }

    const float pS = pxgGjkDot(eV, dV);
    if (pxgAllX3(pS <= 0.0f ? 1u : 0u))
    {
        closestPoint = dV;
        return 0x2131u;
    }

    const uint uiS = (pxgGjkDot(pxgGjkCross(eV, nV, cp0I, cp1I), dV) <= 0.0f) ? 1u : 0u;
    const uint ujS = (pxgGjkDot(pxgGjkCross(pxgShfl(eV, vNextI), nV, cp0I, cp1I), dV) > 0.0f) ? 1u : 0u;

    uint eid = firstbitlow(pxgPackXFlags3(uiS & pxgShfl(ujS, vPrevI) & (pS >= 0.0f ? 1u : 0u))) + 1u;
    if (eid != 0u)
    {
        eid = eid - 1u;
        closestPoint = pxgSplatV(eid, dV - eV * pxgSplatX(pS / lD));
        return (eid << 8) | 0x32u;
    }

    uint fid = firstbitlow(pxgPackXFlags3((uiS == 0u ? 1u : 0u) & (ujS == 0u ? 1u : 0u) &
        (aS <= 0.0f ? 1u : 0u))) + 1u;
    if (fid != 0u)
    {
        fid = fid - 1u;
        closestPoint = pxgSplatV(fid, nV * pxgSplatX(aS / pxgGjkDot(nV, nV)));
        zV = pxgGjkSetNormal0(zV, -nV, fid);
        return (uint(pxgNext3(int(fid))) << 12) | (fid << 8) | 0x33u;
    }

    return PXG_GJK_DEGENERATE;
}

uint pxgGjkSupportIndex<T : IPxgGjkBuffers>(T ctx, bool useB, uint nbVertices, float dir)
{
    int bestN = -1;
    float bestDist = -PXG_MAX_REAL;
    const uint tI = pxgLaneIndex();
    const float x = pxgShfl(dir, 0u);
    const float y = pxgShfl(dir, 1u);
    const float z = pxgShfl(dir, 2u);

    for (uint i = 0u; i < nbVertices; i += PXG_WARP_SIZE)
    {
        const int n = int(i + tI);
        float d = -PXG_MAX_REAL;
        if (n < int(nbVertices))
        {
            const PxgVec3 vn = useB ? ctx.getVB(uint(n)) : ctx.getVA(uint(n));
            d = x * vn.x + y * vn.y + z * vn.z;
        }
        float e;
        e = max(d, pxgShflXor(d, 16u));
        e = max(e, pxgShflXor(e, 8u));
        e = max(e, pxgShflXor(e, 4u));
        e = max(e, pxgShflXor(e, 2u));
        e = max(e, pxgShflXor(e, 1u));

        if (e > bestDist)
        {
            bestDist = e;
            bestN = int(i) + int(firstbitlow(pxgBallot(e == d)));
        }
    }

    return uint(bestN);
}

uint pxgGjk<T : IPxgGjkBuffers>(T ctx, uint nbA, uint nbB, PxgVec3 initialUnitDir, float minSep,
    float convergenceRatio)
{
    const uint tI = pxgLaneIndex();

    int cacheMask = (1 << int(ctx.getCacheSize())) - 1;
    // cacheData->size is written further below.
    pxgWaveBarrier();

    float simplexV = pxgGjkLoadSimplex(ctx);

    bool degenerate = false;
    bool restart = true;
    bool warmStarted = false;
    float backupSimplexV = 0.0f;
    int size = 0;
    int backupSize = 0;
    float closestPointV = 0.0f;
    float backupClosestV = 0.0f;
    float upperBound = PXG_MAX_REAL;
    float lowerBound = -PXG_MAX_REAL;
    float cm = 0.0f;

    while (restart)
    {
        restart = false;
        warmStarted = false;
        size = 0;
        backupSize = 0;

        if (cacheMask != 0)
        {
            closestPointV = pxgSplatV(0u, simplexV);
        }
        else
        {
            if ((tI & 3u) == 0u)
                closestPointV = initialUnitDir.x;
            else if ((tI & 3u) == 1u)
                closestPointV = initialUnitDir.y;
            else if ((tI & 3u) == 2u)
                closestPointV = initialUnitDir.z;
            else
                closestPointV = PXG_MAX_REAL;
        }

        upperBound = PXG_MAX_REAL;
        lowerBound = -PXG_MAX_REAL;
        cm = pxgGjkMagnitude(closestPointV);

        do
        {
            const float dV = closestPointV / cm;
            float supportVertexV = 0.0f;

            // Find a warm start entry that can be added to the simplex because
            // it is closer than the closest feature.
            int candidates = 0;
            if (cacheMask != 0)
            {
                const uint flag = pxgGjkDot(dV, simplexV) < upperBound ? 1u : 0u;
                candidates = int(pxgBallot(pxgShfl(flag, tI << 2) != 0u) & uint(cacheMask));
            }

            if (candidates != 0)
            {
                warmStarted = true;
                cacheMask &= ~(int(pxgLowestSetBit(uint(candidates))) * 2 - 1);
                supportVertexV = pxgSplatV(pxgLowestSetIndex(uint(candidates)), simplexV);
                if ((tI >> 2) == uint(size))
                    simplexV = supportVertexV;
            }
            else
            {
                cacheMask = 0;
                const uint indexA = pxgGjkSupportIndex(ctx, false, nbA, -dV);
                const uint indexB = pxgGjkSupportIndex(ctx, true, nbB, dV);
                const PxgVec3 ptDiff = ctx.getVA(indexA) - ctx.getVB(indexB);
                supportVertexV = ((tI & 3u) == 0u) ? ptDiff.x
                    : (((tI & 3u) == 1u) ? ptDiff.y
                        : (((tI & 3u) == 2u) ? ptDiff.z : 0.0f));
                if ((tI >> 2) == uint(size))
                {
                    simplexV = (tI & 3u) < 3u
                        ? supportVertexV
                        : asfloat(int(pxgSchlockEncodeIndices(indexA, indexB)));
                }
                const float lb = pxgSplatX(pxgGjkDot(dV, supportVertexV));
                if (lb > lowerBound)
                {
                    const PxgVec3 outDir = pxgVec3(pxgShfl(-dV, 0u), pxgShfl(-dV, 1u),
                        pxgShfl(-dV, 2u));
                    if (tI == 0u)
                        ctx.setOutputDirection(outDir);
                    lowerBound = lb;
                    if (lowerBound > minSep || lowerBound >= upperBound * convergenceRatio)
                        break;
                }
            }

            // f is the feature index: (i2<<12 | i1<<8 | i0<<4 | size)
            uint f = 0u;
            float pointV = 0.0f;
            if (size == 0)
            {
                // A bit is required for the 0,1 cases so they do not trash the
                // cached verts, which also live in the simplex.
                f = 0x2101u;
                pointV = supportVertexV;
            }
            else if (size == 1)
            {
                const float aV = pxgSplatV(0u, simplexV);
                const float lV = supportVertexV - aV;
                const float m = pxgSplatX(pxgGjkDot(lV, lV));
                const float x = -pxgSplatX(pxgGjkDot(aV, lV));
                if (m == 0.0f)
                {
                    // FAIL: coincident vertex
                    f = PXG_GJK_DEGENERATE;
                    pointV = 0.0f;
                }
                else if (x < m)
                {
                    f = 0x2102u;
                    pointV = aV + lV * x / m;
                }
                else
                {
                    f = 0x2111u;
                    pointV = supportVertexV;
                }
            }
            else if (size == 2)
            {
                f = pxgGjkClosestPointTri(simplexV, supportVertexV, pointV);
            }
            else
            {
                f = pxgGjkClosestPointTet(simplexV, supportVertexV, pointV);
            }

            cm = pxgGjkMagnitude(pointV);
            const int newSize = int(f & 0xfu);
            degenerate = (f == PXG_GJK_DEGENERATE) || (cm >= upperBound && newSize <= size);
            if (degenerate)
            {
                if (!warmStarted)
                    break;
                cacheMask = 0;
                restart = true;
                break;
            }

            // Local minima happen. Continue so long as either the simplex size
            // increases or the upper bound decreases.
            backupSize = cm >= upperBound ? size : 0;
            if (backupSize != 0)
            {
                backupSimplexV = simplexV;
                backupClosestV = closestPointV;
            }
            else
            {
                upperBound = cm;
            }

            closestPointV = pointV;
            size = newSize;
            const uint sourceIndex = (f >> ((tI & 28u) + 4u)) & 0xfu;
            const float tmp = pxgShfl(simplexV, (sourceIndex << 2) | (tI & 3u));
            if (tI < 12u)
                simplexV = tmp;
        } while (upperBound > 0.0f && lowerBound < upperBound * convergenceRatio);
    }

    if (backupSize > 0)
    {
        simplexV = backupSimplexV;
        closestPointV = backupClosestV;
        size = backupSize;
    }

    pxgWaveBarrier();
    pxgGjkStoreSimplex(ctx, simplexV);

    if (tI == 0u)
    {
        ctx.setOutputDegenerate(uint8_t(degenerate ? 1u : 0u));
        ctx.setOutputBounds(lowerBound, upperBound);
        ctx.setCacheSize(uint(size));
    }

    pxgWaveBarrier();

    if (upperBound == 0.0f)
        return PXG_GJK_RESULT_OVERLAP;

    if (lowerBound > minSep)
        return PXG_GJK_RESULT_DISTANT;

    const PxgSchlockCachedVertex cv0 = ctx.getCacheVertex(0u);
    const PxgSchlockCachedVertex cv1 = ctx.getCacheVertex(1u);
    const PxgSchlockCachedVertex cv2 = ctx.getCacheVertex(2u);
    const uint a0 = pxgSchlockCachedVertexA(cv0);
    const uint a1 = pxgSchlockCachedVertexA(cv1);
    const uint a2 = pxgSchlockCachedVertexA(cv2);

    const PxgVec3 closestPoint = pxgVec3(closestPointV, pxgShfl(closestPointV, 1u),
        pxgShfl(closestPointV, 2u));

    if (tI == 0u)
    {
        const PxgVec3 closestPointDir = -pxgNormalizedDivide(closestPoint);
        ctx.setOutputClosestPointDir(closestPointDir);

        PxgVec3 cpA;
        float p, q, r;
        if (size == 3)
        {
            pxgSchlockBarycentrics(pxgSchlockCachedVertexGetV(cv0),
                pxgSchlockCachedVertexGetV(cv1),
                pxgSchlockCachedVertexGetV(cv2), p, q, r, closestPoint);
            cpA = ctx.getVA(a0) * p + ctx.getVA(a1) * q + ctx.getVA(a2) * r;
        }
        else if (size == 2)
        {
            const PxgVec3 d = pxgSchlockCachedVertexGetV(cv1) -
                pxgSchlockCachedVertexGetV(cv0);
            const float q2 = -pxgDot(pxgSchlockCachedVertexGetV(cv0), d) /
                pxgMagnitudeSquared(d);
            cpA = ctx.getVA(a0) * (1.0f - q2) + ctx.getVA(a1) * q2;
        }
        else
        {
            cpA = ctx.getVA(a0);
        }

        ctx.setOutputClosestPoints(cpA, cpA + closestPointDir * upperBound);
    }

    return PXG_GJK_RESULT_CLOSE;
}

// ---------------------------------------------------------------------------
// epa.cuh

struct PxgEpaScratch
{
    PxgVec3 vertices[PXG_EPA_MAX_VERTS];
    PxgVec3 bestDir;
    float bestDist;
    uint16_t indices[PXG_EPA_MAX_VERTS];
    uint8_t loop[PXG_EPA_MAX_VERTS];
    uint8_t edges[PXG_EPA_MAX_VERTS];
    uint8_t next[PXG_EPA_MAX_VERTS];
};

static const uint pxgEpaStartVertices4[4] = { 0x00020100u, 0x00000103u, 0x00010203u, 0x00020003u };

static const uint pxgEpaStartAdjacencies4[4] = { 0x00010302u, 0x00020300u, 0x00030100u, 0x00010200u };

static const uint pxgEpaStartVertices3[2] = { 0x00020100u, 0x00020001u };

static const uint pxgEpaStartAdjacency3[2] = { 0x00010101u, 0x00000000u };

uint pxgEpaSupportIndex<T : IPxgEpaBuffers>(T ctx, bool useB, uint nbVertices, PxgVec3 dir)
{
    int bestN = -1;
    float bestDist = -PXG_MAX_REAL;
    const uint tI = pxgLaneIndex();

    for (uint i = 0u; i < nbVertices; i += PXG_WARP_SIZE)
    {
        const int n = int(i + tI);
        float d = -PXG_MAX_REAL;
        if (n < int(nbVertices))
        {
            const PxgVec3 vn = useB ? ctx.getVB(uint(n)) : ctx.getVA(uint(n));
            d = pxgDot(dir, vn);
        }
        float e;
        e = max(d, pxgShflXor(d, 16u));
        e = max(e, pxgShflXor(e, 8u));
        e = max(e, pxgShflXor(e, 4u));
        e = max(e, pxgShflXor(e, 2u));
        e = max(e, pxgShflXor(e, 1u));

        if (e > bestDist)
        {
            bestDist = e;
            bestN = int(i) + int(firstbitlow(pxgBallot(e == d)));
        }
    }

    return uint(bestN);
}

bool pxgEpaReplaceTriangle<T : IPxgEpaBuffers>(T ctx, int nbVertices, int triIndex, float lowerBound,
    inout PxgVec3 normal, inout float distance, inout uint v, inout uint a, inout int liveB,
    float releps)
{
    const uint tI = pxgLaneIndex();
    // A 'B' suffix marks a bitmap where each bit represents a lane (and
    // therefore a triangle).
    const int laneB = 1 << int(tI);
    const PxgVec3 apex = ctx.getEpaVertex(uint(nbVertices - 1));

    // Triangles that are silhouetted by the new vertex are threatened, but not
    // yet killed.
    const bool threatened = (liveB & laneB) != 0 && (pxgDot(normal, apex) - distance >= releps);
    const uint threatenedB = pxgBallot(threatened);

    if (pxgWgUniformB(threatenedB == 0u || int(threatenedB) == liveB ||
        (threatenedB & (1u << uint(triIndex))) == 0u))
    {
        return false;
    }

    // The threatened set is not guaranteed connected, so flood fill to find
    // killB, a bitmap of tris to remove.
    const uint b0B = 1u << pxgVec3I8Get(a, 0u);
    const uint b1B = 1u << pxgVec3I8Get(a, 1u);
    const uint b2B = 1u << pxgVec3I8Get(a, 2u);
    // nbr = threatened neighbors of threatened triangles
    uint killB = 1u << uint(triIndex);
    const uint nbr = (b0B | b1B | b2B) & (threatened ? threatenedB : 0u);

    // Flood the threatened triangles to find the killed ones.
    for (uint pB = 0u; pB != killB;)
    {
        pB = killB;
        killB |= pxgBallot((nbr & killB) != 0u);
    }

    // Every triangle that is not alive, plus the triangles we want to kill.
    const uint deadB = (~uint(liveB)) | killB;

    // d0, d1, d2 denote for each triangle whether the corresponding edge is a
    // silhouette edge.
    const int alive = laneB & int(~deadB);
    const int d0 = (alive != 0 && (b0B & deadB) != 0u) ? 1 : 0;
    const int d1 = (alive != 0 && (b1B & deadB) != 0u) ? 1 : 0;
    const int d2 = (alive != 0 && (b2B & deadB) != 0u) ? 1 : 0;

    // Write the silhouette edges into the loop buffer.
    const int v0 = int(pxgVec3I8Get(v, 0u));
    const int v1 = int(pxgVec3I8Get(v, 1u));
    const int v2 = int(pxgVec3I8Get(v, 2u));
    int z = 0;

    // epaS->edges is the adjacency for the new cone tri on this edge, and also
    // where the cone triangle writes back its index for later fixup.
    if (d0 != 0)
    {
        z = v2;
        ctx.setEpaNext(uint(v2), uint8_t(v1));
        ctx.setEpaEdge(uint(v2), uint8_t(tI));
    }
    if (d1 != 0)
    {
        z = v0;
        ctx.setEpaNext(uint(v0), uint8_t(v2));
        ctx.setEpaEdge(uint(v0), uint8_t(tI));
    }
    if (d2 != 0)
    {
        z = v1;
        ctx.setEpaNext(uint(v1), uint8_t(v0));
        ctx.setEpaEdge(uint(v1), uint8_t(tI));
    }

    const uint d0d1d2B = pxgBallot((d0 | d1 | d2) != 0);
    if (pxgWgUniformB(d0d1d2B == 0u))
        return false;

    // Pick a loop vert from the lowest indexed triangle that has one.
    const int loopStart = int(pxgShfl(uint(z), pxgLowestSetIndex(d0d1d2B)));
    int nbLoop = 0;

    pxgWaveBarrier();

    if (tI == 0u)
    {
        ctx.setEpaLoop(uint(nbLoop++), uint8_t(loopStart));
        for (int vertex = int(ctx.getEpaNext(uint(loopStart))); vertex != loopStart;
            vertex = int(ctx.getEpaNext(uint(vertex))))
        {
            if (vertex >= int(PXG_EPA_MAX_VERTS))
            {
                nbLoop = -1;
                break;
            }

            if (nbLoop >= int(PXG_EPA_MAX_VERTS) - 1)
            {
                nbLoop = -1;
                break;
            }

            ctx.setEpaLoop(uint(nbLoop++), uint8_t(vertex));
        }
    }

    nbLoop = int(pxgShfl(uint(nbLoop), 0u));

    if (pxgWgUniformB(nbLoop != int(countbits(pxgBallot(d0 != 0)) + countbits(pxgBallot(d1 != 0)) +
        countbits(pxgBallot(d2 != 0)))))
    {
        return false;
    }

    pxgWaveBarrier();

    // Make the cone with the nbLoop least non-survivors.
    const int coneIndex = int(countbits(deadB & (uint(laneB) - 1u)));
    const uint coneB = pxgBallot((deadB & uint(laneB)) != 0u && coneIndex < nbLoop);
    bool fail = false;
    if ((coneB & uint(laneB)) != 0u)
    {
        const int cv0 = nbVertices - 1;
        const int cv1 = int(ctx.getEpaLoop(uint(coneIndex)));
        const int cv2 = int(ctx.getEpaLoop(uint(coneIndex + 1 == nbLoop ? 0 : coneIndex + 1)));
        v = pxgVec3I8Make(cv0, cv1, cv2);

        a = pxgVec3I8Set(a, 0u, uint(ctx.getEpaEdge(uint(cv1))));
        // Previous bit in the active mask, wrapping around.
        a = pxgVec3I8Set(a, 1u, pxgLowestSetIndex(coneB &
            ~(coneIndex + 1 == nbLoop ? 0u : 2u * uint(laneB) - 1u)));
        // Next bit in the active mask, wrapping around.
        a = pxgVec3I8Set(a, 2u, pxgHighestSetIndex(coneB &
            ((coneIndex == 0 ? 0u : uint(laneB)) - 1u)));

        // Write our index back into the buffer for later fixup.
        ctx.setEpaEdge(uint(cv1), uint8_t(tI));

        const PxgVec3 p0 = ctx.getEpaVertex(uint(cv0));
        const PxgVec3 p1 = ctx.getEpaVertex(uint(cv1));
        const PxgVec3 p2 = ctx.getEpaVertex(uint(cv2));
        const PxgVec3 e01 = p1 - p0;
        const PxgVec3 e02 = p2 - p0;
        PxgVec3 n;
        if (pxgMagnitudeSquared(e01) < pxgMagnitudeSquared(e02))
            n = pxgCross(e01, p2 - p1);
        else
            n = pxgCross(e02, p2 - p1);

        const float nm = pxgMagnitude(n);
        normal = n / nm;
        distance = pxgDot(normal, p0);
        fail = (nm == 0.0f) || (lowerBound > 0.0f && (distance - lowerBound) < -1e-4f);
    }

    pxgWaveBarrier();

    // ... to fix up the silhouette adjacency with the new tris.
    if (d0 != 0)
        a = pxgVec3I8Set(a, 0u, uint(ctx.getEpaEdge(pxgVec3I8Get(v, 2u))));
    if (d1 != 0)
        a = pxgVec3I8Set(a, 1u, uint(ctx.getEpaEdge(pxgVec3I8Get(v, 0u))));
    if (d2 != 0)
        a = pxgVec3I8Set(a, 2u, uint(ctx.getEpaEdge(pxgVec3I8Get(v, 1u))));

    liveB = int((uint(liveB) & ~deadB) | coneB);
    return pxgBallot(fail) == 0u;
}

void pxgEpaStart4<T : IPxgEpaBuffers>(T ctx, out uint a, out uint v, out PxgVec3 normal,
    out float distance)
{
    const uint tI = pxgLaneIndex();
    const float input = pxgGjkLoadSimplex(ctx);
    const uint base4 = (tI & 3u) * 4u;
    const PxgVec3 initVert = pxgVec3(pxgShfl(input, base4), pxgShfl(input, base4 + 1u),
        pxgShfl(input, base4 + 2u));
    const uint16_t initIdx = uint16_t(asint(pxgShfl(input, base4 + 3u)));
    if (tI < 4u)
    {
        ctx.setEpaVertex(tI, initVert);
        ctx.setEpaIndex(tI, initIdx);
    }

    const float d = pxgGjkDot(input, input);
    const float m = pxgShfl(1.0f / sqrt(d), (tI * 4u + 16u) & (PXG_WARP_SIZE - 1u));

    normal.x = pxgShfl(input, (tI * 4u + 16u) & (PXG_WARP_SIZE - 1u)) * m;
    normal.y = pxgShfl(input, (tI * 4u + 17u) & (PXG_WARP_SIZE - 1u)) * m;
    normal.z = pxgShfl(input, (tI * 4u + 18u) & (PXG_WARP_SIZE - 1u)) * m;
    distance = pxgShfl(input, (tI * 4u + 19u) & (PXG_WARP_SIZE - 1u)) * m;

    a = 0u;
    v = 0u;
    if (tI < 4u)
    {
        a = pxgEpaStartAdjacencies4[tI];
        v = pxgEpaStartVertices4[tI];
    }
}

// Find a new support point in either the positive or negative direction
// furthest from the reference point. This is a super-rare case.
void pxgEpaNewPoint<T : IPxgEpaBuffers>(T ctx, uint nbA, uint nbB, PxgVec3 dir, PxgVec3 ref,
    uint dstIdx)
{
    const uint indexAp = pxgEpaSupportIndex(ctx, false, nbA, dir);
    const uint indexBp = pxgEpaSupportIndex(ctx, true, nbB, -dir);
    const uint indexAn = pxgEpaSupportIndex(ctx, false, nbA, -dir);
    const uint indexBn = pxgEpaSupportIndex(ctx, true, nbB, dir);
    const PxgVec3 vp = ctx.getVA(indexAp) - ctx.getVB(indexBp);
    const PxgVec3 vn = ctx.getVA(indexAn) - ctx.getVB(indexBn);

    if (pxgLaneIndex() == 0u)
    {
        if (abs(pxgDot(vp - ref, dir)) > abs(pxgDot(vn - ref, dir)))
        {
            ctx.setEpaVertex(dstIdx, vp);
            ctx.setEpaIndex(dstIdx, uint16_t((indexBp << 8) | indexAp));
        }
        else
        {
            ctx.setEpaVertex(dstIdx, vn);
            ctx.setEpaIndex(dstIdx, uint16_t((indexBn << 8) | indexAn));
        }
    }
}

void pxgEpaStart123<T : IPxgEpaBuffers>(T ctx, uint nbA, uint nbB, out uint a, out uint v,
    out PxgVec3 normal, out float distance)
{
    const uint tI = pxgLaneIndex();
    const float input = pxgGjkLoadSimplex(ctx);
    const uint base4 = (tI & 3u) * 4u;
    const PxgVec3 initVert = pxgVec3(pxgShfl(input, base4), pxgShfl(input, base4 + 1u),
        pxgShfl(input, base4 + 2u));
    const uint16_t initIdx = uint16_t(asint(pxgShfl(input, base4 + 3u)));
    if (tI < 4u)
    {
        ctx.setEpaVertex(tI, initVert);
        ctx.setEpaIndex(tI, initIdx);
    }

    // S->vertices is written above and read below.
    pxgWaveBarrier();

    const PxgVec3 vertex0 = ctx.getEpaVertex(0u);

    if (ctx.getCacheSize() < 2u)
    {
        pxgEpaNewPoint(ctx, nbA, nbB, pxgVec3(1.0f, 0.0f, 0.0f), vertex0, 1u);
    }

    // S->vertices is written (inside newPoint) above and read below.
    pxgWaveBarrier();
    const PxgVec3 vertex1 = ctx.getEpaVertex(1u);

    if (ctx.getCacheSize() < 3u)
    {
        const PxgVec3 dir = vertex1 - vertex0;
        const PxgVec3 s = pxgCross(
            abs(dir.x) < abs(dir.y) ? pxgVec3(1.0f, 0.0f, 0.0f) : pxgVec3(0.0f, 1.0f, 0.0f), dir);
        pxgEpaNewPoint(ctx, nbA, nbB, s, vertex0, 2u);
    }

    // S->vertices is written (inside newPoint) above and read below.
    pxgWaveBarrier();
    const PxgVec3 vertex2 = ctx.getEpaVertex(2u);

    const PxgVec3 e01 = vertex1 - vertex0;
    const PxgVec3 e12 = vertex2 - vertex1;
    const PxgVec3 e02 = vertex2 - vertex0;

    if (pxgMagnitude(e01) <= pxgMagnitude(e02))
        normal = pxgCross(e01, e12);
    else
        normal = pxgCross(e02, e12);

    // Exact IEEE sqrt + division. The EPA triangle normal becomes the contact normal, and a
    // 1-ULP difference there propagates into the separation and then into the solver. The
    // Newton-corrected reciprocal sqrt used by pxgNormalizedDivide is accurate but not
    // bit-identical across vendors, while OpSqrt/OpFDiv are correctly rounded.
    {
        const float lenSq = pxgMagnitudeSquared(normal);
        if (lenSq > 1e-30f)
        {
            const float len = sqrt(lenSq);
            normal = pxgVec3(normal.x / len, normal.y / len, normal.z / len);
        }
    }

    distance = pxgDot(normal, vertex0);

    a = 0u;
    v = 0u;
    if (tI < 2u)
    {
        v = pxgEpaStartVertices3[tI];
        a = pxgEpaStartAdjacency3[tI];
    }
    if (tI == 1u)
    {
        normal = -normal;
        distance = -distance;
    }
}

uint pxgEpa<T : IPxgEpaBuffers>(T ctx, uint nbA, uint nbB, float convergenceRatio,
    float relEpsBase)
{
    const uint tI = pxgLaneIndex();
    const float releps = relEpsBase * (1.0f - convergenceRatio);

    // Per-triangle adjacencies and vertex indices, normal, distance.
    uint a = 0u;
    uint v = 0u;
    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    float distance = 0.0f;
    uint bestVerts = 0u;

    float lowerBound = -PXG_MAX_REAL;
    float upperBound = PXG_MAX_REAL;
    int nbVertices;
    int liveTriangles;

    const bool b = pxgWgUniformB(ctx.getCacheSize() == 4u);

    if (b)
    {
        pxgEpaStart4(ctx, a, v, normal, distance);
        nbVertices = 4;
        // This is a tetrahedron so there are 4 triangles, hence 0xf (1111).
        liveTriangles = 0xf;
    }
    else
    {
        pxgEpaStart123(ctx, nbA, nbB, a, v, normal, distance);
        nbVertices = 3;
        // This is a double-sided triangle so there are 2 triangles, hence 0x3.
        liveTriangles = 0x3;
    }

    pxgWaveBarrier();

    bool nondegenerate = true;
    while (pxgWgUniformB(nondegenerate && nbVertices < int(PXG_EPA_MAX_VERTS)))
    {
        float t = (liveTriangles & (1 << int(tI))) != 0 ? distance : PXG_MAX_REAL;
        // Get the shortest distance triangle.
        float e;
        e = min(t, pxgShflXor(t, 16u));
        e = min(e, pxgShflXor(e, 8u));
        e = min(e, pxgShflXor(e, 4u));
        e = min(e, pxgShflXor(e, 2u));
        e = min(e, pxgShflXor(e, 1u));

        const uint f = pxgBallot(e == t);
        const int triIndex = int(pxgLowestSetIndex(f));

        // Get the normal from the shortest distance triangle.
        const PxgVec3 d = pxgVec3(pxgShfl(normal.x, uint(triIndex)), pxgShfl(normal.y, uint(triIndex)),
            pxgShfl(normal.z, uint(triIndex)));
        // Get the support vertex.
        const uint indexA = pxgEpaSupportIndex(ctx, false, nbA, d);
        const uint indexB = pxgEpaSupportIndex(ctx, true, nbB, -d);
        const PxgVec3 supportVertex = ctx.getVA(indexA) - ctx.getVB(indexB);

        // Calculate the distance from the origin to the support vertex.
        const float thisFrameUb = pxgDot(supportVertex, d);

        // Found the MTD, EPA terminates.
        if (pxgWgUniformB(abs(thisFrameUb - e) <= releps))
        {
            upperBound = thisFrameUb;
            lowerBound = e;
            bestVerts = pxgShfl(v, uint(triIndex));

            if (tI == 0u)
                ctx.setEpaBestDir(d);

            break;
        }

        // All remaining tris are worse than the best candidate, EPA terminates.
        if (pxgWgUniformB(e > upperBound))
            break;

        const float ub = min(upperBound, thisFrameUb);
        if (ub < upperBound)
        {
            upperBound = ub;
            lowerBound = e;
            bestVerts = pxgShfl(v, uint(triIndex));

            if (tI == 0u)
                ctx.setEpaBestDir(d);
        }

        // Save off the new vertex.
        if (tI == 0u)
        {
            ctx.setEpaVertex(uint(nbVertices), supportVertex);
            ctx.setEpaIndex(uint(nbVertices), uint16_t((indexB << 8) | indexA));
        }

        pxgWaveBarrier();

        nbVertices = nbVertices + 1;
        nondegenerate = pxgEpaReplaceTriangle(ctx, nbVertices, triIndex, e, normal, distance, v, a,
            liveTriangles, releps);
    }

    if (tI == 0u)
        ctx.setOutputDegenerate(nondegenerate ? 0u : 1u);

    pxgWaveBarrier();

    const PxgVec3 bestDir = ctx.getEpaBestDir();
    const PxgVec3 closestPoint = bestDir * lowerBound;

    if (tI == 0u)
    {
        ctx.setOutputDirection(bestDir);
        ctx.setOutputBounds(lowerBound, upperBound);

        const int v0 = int(pxgVec3I8Get(bestVerts, 0u));
        const int v1 = int(pxgVec3I8Get(bestVerts, 1u));
        const int v2 = int(pxgVec3I8Get(bestVerts, 2u));
        float u, vv, w;
        pxgSchlockBarycentrics(ctx.getEpaVertex(uint(v0)), ctx.getEpaVertex(uint(v1)),
            ctx.getEpaVertex(uint(v2)), u, vv, w, closestPoint);
        const PxgVec3 cpA = ctx.getVA(pxgSchlockAIndex(ctx.getEpaIndex(uint(v0)))) * u +
            ctx.getVA(pxgSchlockAIndex(ctx.getEpaIndex(uint(v1)))) * vv +
            ctx.getVA(pxgSchlockAIndex(ctx.getEpaIndex(uint(v2)))) * w;
        ctx.setOutputClosestPoints(cpA, cpA - closestPoint);
    }

    return lowerBound < 0.0f ? PXG_GJK_RESULT_CLOSE : PXG_GJK_RESULT_OVERLAP;
}

// ===========================================================================
// cudaGJKEPA.cu
// ===========================================================================

static const uint PXG_GJK_EPA_WARPS_PER_BLOCK = 1u;
static const uint PXG_CONVEX_PLANE_WARPS_PER_BLOCK = 4u;
static const uint PXG_MAX_CONVEX_CONTACTS = 4u;

// PxContact -- 16 bytes.
struct PxgGjkContact
{
    PxgVec3 contact;
    float separation;
};

struct PxgTemporaryContacts
{
    PxgVec3 pos[PXG_NUM_TMP_CONTACTS_PER_PAIR];
    float sep[PXG_NUM_TMP_CONTACTS_PER_PAIR];
};

// Typed per-warp EPA and clip scratch buffers replacing the reference union.
groupshared PxgEpaScratch pxgCollideEpaScratch[PXG_GJK_EPA_WARPS_PER_BLOCK];
groupshared PxgTemporaryContacts pxgCollideTempContacts[PXG_GJK_EPA_WARPS_PER_BLOCK];

int pxgWriteContacts(float4* manifoldNormalPen, float4* manifoldA, float4* manifoldB, int mask,
    PxgVec3 pa, PxgVec3 pb, PxgVec3 n, float sep)
{
    const uint tI = pxgLaneIndex();
    if ((mask & (1 << int(tI))) != 0)
    {
        const int index = int(pxgWarpScanExclusiveMask(uint(mask), tI));
        manifoldNormalPen[index] = float4(n.x, n.y, n.z, sep);
        manifoldA[index] = float4(pa.x, pa.y, pa.z, 0.0f);
        manifoldB[index] = float4(pb.x, pb.y, pb.z, 0.0f);
    }

    return int(countbits(uint(mask)));
}

void pxgGjkAddContacts(int flags, PxgVec3 pos, float sep, float maxSep, uint warpIdx,
    inout int nbContacts)
{
    const uint tI = pxgLaneIndex();
    flags &= int(pxgBallot(sep < maxSep));

    const int index = int(countbits(uint(flags & ((1 << int(tI)) - 1)))) + nbContacts;
    if ((flags & (1 << int(tI))) != 0 && index < int(PXG_NUM_TMP_CONTACTS_PER_PAIR))
    {
        pxgCollideTempContacts[warpIdx].pos[index] = pos;
        pxgCollideTempContacts[warpIdx].sep[index] = sep;
    }

    nbContacts += int(countbits(uint(flags)));
}

int pxgPolyClip(PxgSchlockPlane plane0, PxgVec3 v0, uint nbVerts0, PxgSchlockPlane plane1,
    PxgVec3 v1, uint nbVerts1, PxgVec3 axis, float contactDist, uint warpIdx)
{
    const uint tI = pxgLaneIndex();

    // The plane projections onto the axis.
    const float s0 = -pxgSchlockPlaneDistance(plane1, v0) / pxgDot(plane1.n, axis);
    const float s1 = pxgSchlockPlaneDistance(plane0, v1);

    // Each element represents a point of poly 0 - the nth bit is status
    // regarding the nth plane of poly0.
    int in0 = 0;
    int out0 = 0;
    // Each element represents a plane of poly 1 - the nth bit is status
    // regarding the nth point of poly1.
    int in1 = 0;
    int out1 = 0;

    int nbContacts = 0;

    // Points of poly1 against planes of poly 0.
    const PxgVec3 nextVert = pxgShuffleVec3(PXG_FULL_MASK, v0,
        int(tI + 1u == nbVerts0 ? 0u : tI + 1u), PXG_WARP_SIZE);
    const PxgVec3 e0 = nextVert - v0;
    const PxgVec3 e0planeN = pxgCross(e0, axis);
    const float e0planeD = pxgDot(e0planeN, v0);
    for (int j = 0, bj = 1; j < int(nbVerts1); j++, bj <<= 1)
    {
        const PxgVec3 vert = pxgShuffleVec3(PXG_FULL_MASK, v1, j, PXG_WARP_SIZE);
        const float d = pxgDot(vert, e0planeN);
        const float t = d - e0planeD;
        in1 |= (t < 0.0f ? bj : 0);
        out1 |= (t > 0.0f ? bj : 0);
    }

    if (tI >= nbVerts0)
        in1 = out1 = 0;

    int b = (~out1) & int(pxgShflXor(uint(~out1), 16u));
    b &= int(pxgShflXor(uint(b), 8u));
    b &= int(pxgShflXor(uint(b), 4u));
    b &= int(pxgShflXor(uint(b), 2u));
    b &= int(pxgShflXor(uint(b), 1u));

    pxgGjkAddContacts(b & ((1 << int(nbVerts1)) - 1), v1 - axis * s1, s1, contactDist, warpIdx,
        nbContacts);

    // All poly1 points inside poly0, so done.
    if (!pxgAny(out1 != 0))
        return nbContacts;

    // Save poly1's edge crosses.
    in1 |= in1 << int(nbVerts1);
    out1 |= out1 << int(nbVerts1);
    const int e1cross = (in1 & (out1 >> 1)) | ((in1 >> 1) & out1);

    // Points of poly0 against planes of poly 1.
    const PxgVec3 e1 = pxgShuffleVec3(PXG_FULL_MASK, v1, int(tI + 1u == nbVerts1 ? 0u : tI + 1u),
        PXG_WARP_SIZE) - v1;
    const PxgVec3 e1planeN = pxgCross(axis, e1);
    const float e1planeD = pxgDot(e1planeN, v1);

    for (int j = 0; j < int(nbVerts0); j++)
    {
        const float t = pxgShuffleDot(v0, uint(j), e1planeN) - e1planeD;
        const int inV = int(pxgBallot(t < 0.0f));
        const int outV = int(pxgBallot(t > 0.0f));
        if (j == int(tI))
        {
            in0 = inV;
            out0 = outV;
        }
    }

    in0 &= (1 << int(nbVerts1)) - 1;
    out0 &= (1 << int(nbVerts1)) - 1;
    pxgGjkAddContacts(int(pxgBallot(out0 == 0)) & ((1 << int(nbVerts0)) - 1), v0, s0, contactDist,
        warpIdx, nbContacts);

    // All poly0 points inside poly1, so done.
    if (!pxgAny(out0 != 0))
        return nbContacts;

    const int in0p = int(pxgShfl(uint(in0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    const int out0p = int(pxgShfl(uint(out0), tI + 1u == nbVerts0 ? 0u : tI + 1u));
    // Get poly0's edge crosses.
    const int e0cross = (in0 & out0p) | (in0p & out0);

    // Edge-edge crossings.
    const int c = e0cross & e1cross;

    const float s0d = pxgShfl(s0, tI + 1u == nbVerts0 ? 0u : tI + 1u) - s0;

    int a = c | int(pxgShflXor(uint(c), 16u));
    a |= int(pxgShflXor(uint(a), 8u));
    a |= int(pxgShflXor(uint(a), 4u));
    a |= int(pxgShflXor(uint(a), 2u));
    a |= int(pxgShflXor(uint(a), 1u));

    for (; a != 0; a &= (a - 1))
    {
        const int index = int(pxgLowestSetIndex(uint(a)));
        const PxgVec3 m = pxgShuffleVec3(PXG_FULL_MASK, e1planeN, index, PXG_WARP_SIZE);
        // If m and e0 are perpendicular, m.dot(e0) is zero and lambda becomes
        // NaN. This causes a bug in the BP.
        const float mDote0 = pxgDot(m, e0);

        const float lambda = -(pxgDot(m, v0) - pxgShfl(e1planeD, uint(index))) / mDote0;

        const PxgVec3 point = v0 + e0 * lambda;
        // If mDote0 is zero the separation is PX_MAX_F32, which discards the
        // contact in addContacts.
        const float sep = (mDote0 != 0.0f) ? s0 + lambda * s0d : PXG_MAX_REAL;

        pxgGjkAddContacts(int(pxgBallot((c & int(pxgLowestSetBit(uint(a)))) != 0)), point, sep,
            contactDist, warpIdx, nbContacts);
    }

    return nbContacts;
}

// contactReduction.cuh: reduce<TClustering, TKeepAnotherDeepestForPCM,
// TMaxPoints>(point, separation, normal, nbContacts, allMask).
int pxgGjkReduce(bool TClustering, bool TKeepAnotherDeepestForPCM, uint TMaxPoints, PxgVec3 point,
    float separation, PxgVec3 normal, int nbContacts, int allMask)
{
    float v, w;
    int mask;

    // p0 - deepest contact
    const int i0 = pxgMinIndex(separation, uint(allMask), v);
    mask = 1 << i0;

    // p1 - furthest from p0, when projected onto normal plane
    const int i1 = pxgMaxIndex(pxgMagnitudeSquared(pxgShuffleVec3(PXG_FULL_MASK, point, i0,
        PXG_WARP_SIZE) - point), uint(allMask & ~mask), v);
    mask |= 1 << i1;

    // Now we have the p0-p1 edge. We try to find the point furthest from it in
    // the normal plane: the 2 extreme points, one to the right and one to the
    // left.
    const PxgVec3 dir = pxgCross(normal, pxgShuffleVec3(PXG_FULL_MASK, point, i1, PXG_WARP_SIZE) -
        pxgShuffleVec3(PXG_FULL_MASK, point, i0, PXG_WARP_SIZE));

    const float d = pxgDot(dir, point - pxgShuffleVec3(PXG_FULL_MASK, point, i0, PXG_WARP_SIZE));

    const int f = pxgMaxIndex(d, uint(allMask & ~mask), v);
    mask |= (1 << f);

    int g = pxgMinIndex(d, uint(allMask & ~mask), w);

    if (pxgShfl(d, uint(f)) * pxgShfl(d, uint(g)) > 0.0f)
    {
        // We need to pick again...
        g = pxgMaxIndex(d, uint(allMask & ~mask), v);
    }

    mask |= (1 << g);

    // Post-cull clustering for mesh collisions.
    if (TClustering)
    {
        int nbClusters = 0;
        int label = 0;
        for (float t = PXG_MAX_REAL; mask != 0; nbClusters++, mask &= (mask - 1))
        {
            const float dd = pxgMagnitudeSquared(point - pxgShuffleVec3(PXG_FULL_MASK, point,
                int(pxgLowestSetIndex(uint(mask))), PXG_WARP_SIZE));
            if (dd < t)
            {
                t = dd;
                label = nbClusters;
            }
        }

        for (int i = 0; i < nbClusters; i++)
        {
            const int cluster = int(pxgBallot(label == i)) & allMask;
            if (cluster != 0)
                mask |= 1 << pxgMinIndex(separation, uint(cluster), v);
        }

        for (uint i = uint(nbClusters); i < TMaxPoints; i++)
            mask |= 1 << pxgMinIndex(separation, uint(allMask & ~mask), v);
    }

    return mask;
}

// Calculate the local normal in the manifold. The manifold has at most 4
// contacts.
PxgVec3 pxgCalculateLocalNormal(float4* manifoldNormalPen, uint8_t numContacts)
{
    const uint tI = pxgLaneIndex();
    PxgVec3 localNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    if (tI < numContacts)
    {
        const float4 localNormal4 = manifoldNormalPen[tI];
        localNormal = pxgVec3(localNormal4.x, localNormal4.y, localNormal4.z);
    }

    const uint mask_tI = pxgBallot(tI < PXG_MAX_PCM_CONTACTS);
    if (tI < PXG_MAX_PCM_CONTACTS)
    {
        localNormal += pxgShuffleVec3(mask_tI, localNormal, int(tI + 1u), PXG_MAX_PCM_CONTACTS);
        localNormal += pxgShuffleVec3(mask_tI, localNormal, int(tI + 2u), PXG_MAX_PCM_CONTACTS);
    }

    // The reference needs a __syncwarp() here; Slang has no warp barrier, and
    // the reduction above is warp-uniform, so the broadcast below is enough.
    pxgWaveBarrier();

    localNormal = pxgShuffleVec3(PXG_FULL_MASK, localNormal, 0, PXG_WARP_SIZE);

    return pxgNormalizedDivide(localNormal);
}

// If a new point and the existing point's distance are within some replace
// breaking threshold, replace the existing point with the new one.
void pxgAddManifoldPoint(PxgVec3 localPointA, PxgVec3 localPointB, PxgVec3 normal, float sep,
    float replaceBreakingThreshold, float4* manifoldNormalPen, float4* manifoldA, float4* manifoldB,
    inout uint8_t numContacts)
{
    const uint tI = pxgLaneIndex();

    bool match = false;
    if (tI < numContacts)
    {
        const float4 b = manifoldB[tI];
        const float4 a = manifoldA[tI];
        const float sqReplaceBreakingThreshold = replaceBreakingThreshold * replaceBreakingThreshold;
        const bool bMatch = pxgMagnitudeSquared(pxgVec3(b.x, b.y, b.z) - localPointB) <
            sqReplaceBreakingThreshold;
        const bool aMatch = pxgMagnitudeSquared(pxgVec3(a.x, a.y, a.z) - localPointA) <
            sqReplaceBreakingThreshold;
        match = aMatch || bMatch;
    }

    const uint matches = pxgBallot(match);

    if (matches != 0u || numContacts < 4u)
    {
        const uint index = matches != 0u ? pxgLowestSetIndex(matches) : numContacts;

        if (matches == 0u)
            numContacts = uint8_t(numContacts + 1u);

        if (tI == 0u)
        {
            manifoldNormalPen[index] = float4(normal.x, normal.y, normal.z, sep);
            manifoldA[index] = float4(localPointA.x, localPointA.y, localPointA.z, 0.0f);
            manifoldB[index] = float4(localPointB.x, localPointB.y, localPointB.z, 0.0f);
        }

        return;
    }

    if (tI < 4u)
    {
        const float4 a = manifoldA[tI];
        const float4 np = manifoldNormalPen[tI];
        const float4 b = manifoldB[tI];
        localPointA = pxgVec3(a.x, a.y, a.z);
        localPointB = pxgVec3(b.x, b.y, b.z);
        normal = pxgVec3(np.x, np.y, np.z);
        sep = np.w;
    }

    const int result = pxgGjkReduce(false, false, 4u, localPointB, sep, normal, 5, 0x1f);
    numContacts = uint8_t(pxgWriteContacts(manifoldNormalPen, manifoldA, manifoldB, result,
        localPointA, localPointB, normal, sep));
}

PxgVec3 pxgLoadNormal(float4 p, PxgVec3 scale, PxgQuat rot)
{
    return pxgNormalizedDivide(pxgShape2Vertex(pxgVec3(p.x, p.y, p.z), scale, rot));
}

int pxgGetPolygonIndexFromLocalWitness(uint polyData_NbPolygons, float4* pPolygonPlanes,
    PxgVec3 scale, PxgQuat rot, PxgVec3 witnessPt, PxgVec3 n, float radius, float toleranceLength)
{
    const float margin = radius * 0.01f;
    const float lowerEps = toleranceLength * 1e-2f;
    const float upperEps = toleranceLength * 5e-2f;
    const float tolerance = clamp(margin, lowerEps, upperEps);

    const uint threadIdxInGroup = pxgLaneIndex();

    // witnessPt is in shape space, so transform the vertex space.
    const PxgVec3 localWitness = pxgShape2Vertex(witnessPt, scale, rot);

    float bestProjection = PXG_MAX_REAL;
    float minDist = PXG_MAX_REAL;
    float maxDist = -PXG_MAX_REAL;
    uint index = 0u;

    for (uint i = threadIdxInGroup; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pPolygonPlanes[i];
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };
        const float pd = pxgSchlockPlaneDistance(plane, localWitness);
        // The hull planes are stored in vertex space, so `pd` is a vertex-space distance while
        // `tolerance` is a world-space length. A native box is a unit hull with the half-extents
        // in `scale`, so the two differ by |shape2Vertex(plane.n)|; comparing them directly
        // rejects planes that are actually within tolerance and picks the wrong polygon.
        const float planeScale = sqrt(pxgMagnitudeSquared(
            pxgShape2Vertex(plane.n, scale, rot)));
        const float toleranceDist = pd >= -tolerance * planeScale ? pd : PXG_MAX_REAL;

        minDist = min(toleranceDist, minDist);
        if (toleranceDist > maxDist)
        {
            maxDist = toleranceDist;
            index = i;
        }
    }

    uint minDistLane;
    minDist = pxgWarpReductionMinLane(minDist, minDistLane);

    if (minDist == PXG_MAX_REAL)
    {
        uint maxDistLane;
        maxDist = pxgWarpReductionMaxLane(maxDist, maxDistLane);
        index = pxgShfl(index, maxDistLane);
        return int(index);
    }

    for (uint i = threadIdxInGroup; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pPolygonPlanes[i];
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };
        const float pd = pxgSchlockPlaneDistance(plane, localWitness);
        const float planeScale = sqrt(pxgMagnitudeSquared(
            pxgShape2Vertex(plane.n, scale, rot)));
        const float toleranceDist = pd >= -tolerance * planeScale ? pd : PXG_MAX_REAL;

        // Choose the plane most anti-aligned with the contact normal across the whole
        // in-tolerance band, not just the planes within `tolerance` of the deepest one. A
        // witness that sits exactly on a box edge ties at `pd == 0` for two faces, and the
        // narrow band then leaves only faces perpendicular to the contact normal, so the
        // manifold entry is written with a normal that cannot reproduce the point offset.
        // Lowest index wins an exact tie, so the result is adapter independent.
        if (toleranceDist != PXG_MAX_REAL)
        {
            const PxgVec3 planeN = pxgNormalizedDivide(pxgShape2Vertex(plane.n, scale, rot));
            const float proj = pxgDot(planeN, n);

            if (bestProjection > proj)
            {
                index = i;
                bestProjection = proj;
            }
        }
    }

    uint bestProjLane;
    bestProjection = pxgWarpReductionMinLane(bestProjection, bestProjLane);

    index = pxgShfl(index, bestProjLane);
    return int(index);
}

struct PxgCollideScratch
{
    PxgVec3 vA[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgVec3 vB[PXG_CONVEX_MAX_VERTICES_POLYGONS];
    PxgSchlockGjkCachedData cachedData;
    PxgSchlockGjkOutput gjkOutput;

    PxgQuat rot0;
    PxgVec3 scale0;

    PxgQuat rot1;
    PxgVec3 scale1;

    PxgTransform aToB;
    PxgTransform tB;

#if PXG_WGSL
    uint manifoldContactPointsLocalNormalPen;
    uint manifoldContactPointsA;
    uint manifoldContactPointsB;

    uint convexPtr0;
    uint convexPtr1;
#else
    uint64_t manifoldContactPointsLocalNormalPen;
    uint64_t manifoldContactPointsA;
    uint64_t manifoldContactPointsB;

    uint64_t convexPtr0;
    uint64_t convexPtr1;
#endif

    uint8_t nbVertices0;
    uint8_t nbPolygons0;
    uint16_t nbEdges0;
    uint8_t nbVertices1;
    uint8_t nbPolygons1;
    uint16_t nbEdges1;

    float contactDistance;
    float toleranceLength;
    float replaceBreakingThreshold;

    uint initialNbContacts;

    float inSphereRadius0;
    float inSphereRadius1;
    uint shape0MaterialIndex;
    uint shape1MaterialIndex;

    uint type0;
    uint type1;
};

groupshared PxgCollideScratch pxgCollideScratch[PXG_GJK_EPA_WARPS_PER_BLOCK];

struct PxgCollideGjkBuffers : IPxgEpaBuffers
{
    uint warpIdx;

    PxgVec3 getVA(uint i) { return pxgCollideScratch[warpIdx].vA[i]; }
    PxgVec3 getVB(uint i) { return pxgCollideScratch[warpIdx].vB[i]; }

    uint getCacheSize() { return pxgCollideScratch[warpIdx].cachedData.size; }
    void setCacheSize(uint s) { pxgCollideScratch[warpIdx].cachedData.size = s; }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        return pxgCollideScratch[warpIdx].cachedData.vertices[i];
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        pxgCollideScratch[warpIdx].cachedData.vertices[i] = v;
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        pxgCollideScratch[warpIdx].cachedData.normals[i] = n;
    }
    void setCacheNormalD(uint i, float d)
    {
        pxgCollideScratch[warpIdx].cachedData.normalsD[i] = d;
    }
    float loadCacheFloat(uint idx)
    {
        return pxgSchlockCachedDataGetFloat(pxgCollideScratch[warpIdx].cachedData, idx);
    }

    void setOutputDirection(PxgVec3 dir)
    {
        pxgCollideScratch[warpIdx].gjkOutput.direction = dir;
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        pxgCollideScratch[warpIdx].gjkOutput.lowerBound = lowerBound;
        pxgCollideScratch[warpIdx].gjkOutput.upperBound = upperBound;
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        pxgCollideScratch[warpIdx].gjkOutput.degenerate = degenerate;
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        pxgCollideScratch[warpIdx].gjkOutput.closestPointDir = dir;
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        pxgCollideScratch[warpIdx].gjkOutput.closestPointA = a;
        pxgCollideScratch[warpIdx].gjkOutput.closestPointB = b;
    }
    PxgVec3 getOutputDirection() { return pxgCollideScratch[warpIdx].gjkOutput.direction; }
    PxgVec3 getOutputClosestPointDir()
    {
        return pxgCollideScratch[warpIdx].gjkOutput.closestPointDir;
    }
    bool isOutputDegenerate() { return pxgCollideScratch[warpIdx].gjkOutput.degenerate != 0u; }

    PxgVec3 getEpaVertex(uint i) { return pxgCollideEpaScratch[warpIdx].vertices[i]; }
    void setEpaVertex(uint i, PxgVec3 v) { pxgCollideEpaScratch[warpIdx].vertices[i] = v; }
    uint16_t getEpaIndex(uint i) { return pxgCollideEpaScratch[warpIdx].indices[i]; }
    void setEpaIndex(uint i, uint16_t idx) { pxgCollideEpaScratch[warpIdx].indices[i] = idx; }
    PxgVec3 getEpaBestDir() { return pxgCollideEpaScratch[warpIdx].bestDir; }
    void setEpaBestDir(PxgVec3 d) { pxgCollideEpaScratch[warpIdx].bestDir = d; }
    uint8_t getEpaLoop(uint i) { return pxgCollideEpaScratch[warpIdx].loop[i]; }
    void setEpaLoop(uint i, uint8_t v) { pxgCollideEpaScratch[warpIdx].loop[i] = v; }
    uint8_t getEpaEdge(uint i) { return pxgCollideEpaScratch[warpIdx].edges[i]; }
    void setEpaEdge(uint i, uint8_t v) { pxgCollideEpaScratch[warpIdx].edges[i] = v; }
    uint8_t getEpaNext(uint i) { return pxgCollideEpaScratch[warpIdx].next[i]; }
    void setEpaNext(uint i, uint8_t v) { pxgCollideEpaScratch[warpIdx].next[i] = v; }
};

void pxgCollideScratchClear(uint warpIdx)
{
    if (pxgLaneIndex() == 0u)
        pxgCollideScratch[warpIdx].cachedData.size = 0u;
    pxgWaveBarrier();
}

uint pxgRunGJK(PxgVec3 initialDir, inout uint persistentContactManifoldMoreDataW,
    uint warpIdx, float convergenceRatio)
{
    PxgCollideGjkBuffers ctx;
    ctx.warpIdx = warpIdx;
    const uint gjkResult = pxgGjk(ctx, uint(pxgCollideScratch[warpIdx].nbVertices0),
        uint(pxgCollideScratch[warpIdx].nbVertices1), initialDir,
        pxgCollideScratch[warpIdx].contactDistance, convergenceRatio);

    pxgWaveBarrier();

    const uint tI = pxgLaneIndex();
    uint warmStartAIndices = 0u;
    uint warmStartBIndices = 0u;

    if (tI < pxgCollideScratch[warpIdx].cachedData.size)
    {
        const PxgSchlockCachedVertex cv = pxgCollideScratch[warpIdx].cachedData.vertices[tI];
        const uint aIndex = pxgSchlockCachedVertexA(cv);
        warmStartAIndices |= (aIndex << (tI << 3));
        const uint bIndex = pxgSchlockCachedVertexB(cv);
        warmStartBIndices |= (bIndex << (tI << 3));
    }

    warmStartAIndices = pxgWarpReductionOr(warmStartAIndices);
    warmStartBIndices = pxgWarpReductionOr(warmStartBIndices);

    pxgWaveBarrier();

    // The reference hands the three warm-start words back through lanes 13..15
    // of the caller's per-warp word.
    if (tI >= 13u && tI < 16u)
    {
        persistentContactManifoldMoreDataW = tI == 13u ? pxgCollideScratch[warpIdx].cachedData.size
            : (tI == 14u ? warmStartAIndices : warmStartBIndices);
    }

    return gjkResult;
}

bool pxgIntersectRayPolyhedron(PxgVec3 a, PxgVec3 dir, uint threadIndexInWarp,
    uint warpIdx, out float tEnter, out float tExit)
{
    const float eps = 1e-7f;
    float tFirst = 0.0f;
    float tLast = PXG_MAX_REAL;

    float4* pPolygonPlanes1 = (float4*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1));

    const uint nbPolygons = uint(pxgCollideScratch[warpIdx].nbPolygons1);

    for (uint i = 0; i < nbPolygons; i += PXG_WARP_SIZE)
    {
        const uint k = i + threadIndexInWarp;

        bool separation = false;

        if (k < nbPolygons)
        {
            const float4 plane = pPolygonPlanes1[k];
            const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);

            const float d = plane.w;

            const float denominator = pxgDot(n, dir);
            const float distToPlane = pxgDot(n, a) + d;

            if (abs(denominator) < eps)
            {
                separation = distToPlane > 0.0f;
            }
            else
            {
                const float tTemp = -distToPlane / denominator;

                // denominator < 0 means the ray is entering the halfspace,
                // denominator > 0 means it is exiting.
                const bool con = 0.0f > denominator;
                const bool con0 = tTemp > tFirst;
                const bool con1 = tLast > tTemp;

                tFirst = (con && con0) ? tTemp : tFirst;
                tLast = (con1 && (!con)) ? tTemp : tLast;
            }
        }

        if (pxgAny(separation))
            return false;

        tFirst = pxgWarpReductionMax(tFirst);
        tLast = pxgWarpReductionMin(tLast);

        if (tFirst > tLast)
            return false;
    }

    // Calculate the intersection p in local space.
    tEnter = tFirst;
    tExit = tLast;

    return true;
}

uint pxgGeneratedFaceContacts(uint warpIdx, uint threadIndexInWarp)
{
    float tEnter = 0.0f;
    float tExit = 0.0f;
    const float inflatedRadius = pxgCollideScratch[warpIdx].contactDistance;
    const PxgVec3 dir = -pxgCollideScratch[warpIdx].gjkOutput.direction;

    const PxgVec3 vertexSpaceDir = pxgShape2Vertex(-dir, pxgCollideScratch[warpIdx].scale1,
        pxgCollideScratch[warpIdx].rot1);
    const PxgVec3 p0 = pxgShape2Vertex(pxgCollideScratch[warpIdx].vA[0],
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
    const PxgVec3 p1 = pxgShape2Vertex(pxgCollideScratch[warpIdx].vA[1],
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);

    uint numContacts = 0u;

    if (pxgIntersectRayPolyhedron(p0, vertexSpaceDir, threadIndexInWarp, warpIdx, tEnter, tExit) &&
        inflatedRadius >= tEnter)
    {
        if (threadIndexInWarp == 0u)
        {
            const PxgVec3 localVa = pxgCollideScratch[warpIdx].vA[0];
            const PxgVec3 va = pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, localVa);
            const PxgVec3 vb = pxgCollideScratch[warpIdx].vA[0] - dir * tEnter;
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA)[numContacts] =
                float4(va.x, va.y, va.z, 0.0f);
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB)[numContacts] =
                float4(vb.x, vb.y, vb.z, 0.0f);
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen)[numContacts] =
                float4(dir.x, dir.y, dir.z, tEnter);
        }
        numContacts++;
    }

    if (pxgIntersectRayPolyhedron(p1, vertexSpaceDir, threadIndexInWarp, warpIdx, tEnter, tExit) &&
        inflatedRadius >= tEnter)
    {
        if (threadIndexInWarp == 0u)
        {
            const PxgVec3 localVa = pxgCollideScratch[warpIdx].vA[1];
            const PxgVec3 va = pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, localVa);
            const PxgVec3 vb = pxgCollideScratch[warpIdx].vA[1] - dir * tEnter;
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA)[numContacts] =
                float4(va.x, va.y, va.z, 0.0f);
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB)[numContacts] =
                float4(vb.x, vb.y, vb.z, 0.0f);
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen)[numContacts] =
                float4(dir.x, dir.y, dir.z, tEnter);
        }
        numContacts++;
    }

    return numContacts;
}

bool pxgGenerateEE(PxgVec3 p, PxgVec3 q, PxgVec3 normal, PxgVec3 a, PxgVec3 b, PxgTransform aToB,
    float inflatedRadius, out PxgVec3 glocalPointA, out PxgVec3 glocalPointB,
    out PxgVec4 glocalNormalPen)
{
    const float expandedRatio = 0.005f;
    const PxgVec3 ab = b - a;
    const PxgVec3 n = pxgCross(ab, normal);
    const float d = pxgDot(n, a);
    const float np = pxgDot(n, p);
    const float nq = pxgDot(n, q);
    const float signP = np - d;
    const float signQ = nq - d;
    const float temp = signP * signQ;
    if (temp > 0.0f)
        return false;

    // If the colliding edge (p3,p4) and the plane are parallel, no collision.
    const PxgVec3 pq = q - p;
    const float npq = pxgDot(n, pq);
    if (npq == 0.0f)
        return false;

    // Calculate the intersection point in segment pq with plane n(x - a).
    const float segTValue = (d - np) / npq;
    const PxgVec3 localPointA = pq * segTValue + p;

    // ab, localPointA and normal are in the same plane, so a 2D segment/segment
    // intersection is enough.
    const PxgVec3 perNormal = pxgCross(normal, pq);
    const PxgVec3 ap = localPointA - a;
    const float nom = pxgDot(perNormal, ap);
    const float denom = pxgDot(perNormal, ab);

    const float tValue = nom / denom;

    const float maxV = 1.0f + expandedRatio;
    const float minV = -expandedRatio;
    if (tValue > maxV || minV > tValue)
        return false;

    const PxgVec3 v = ap - ab * tValue;
    const float signedDist = pxgDot(v, normal);
    if (inflatedRadius >= signedDist)
    {
        glocalPointB = localPointA - v;
        glocalPointA = pxgTransformInvPoint(aToB, localPointA);
        glocalNormalPen = pxgVec4(normal.x, normal.y, normal.z, signedDist);
        return true;
    }

    return false;
}

uint pxgGeneratedContactsEEContacts(uint warpIdx, uint threadIndexInWarp,
    uint numContactsIn)
{
    const PxgVec3 normal = pxgCollideScratch[warpIdx].gjkOutput.direction;

    float4* pPolygonPlanes1 = (float4*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1));

    uint* vRef8NbVertsMinIndex1 = (uint*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbPolygons1));

    uint8_t* polyData1_vertexData8 = (uint8_t*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1) +
        (sizeof(float4) + sizeof(uint)) * uint(pxgCollideScratch[warpIdx].nbPolygons1) +
        (sizeof(uint16_t) + sizeof(uint8_t)) * 2u * uint(pxgCollideScratch[warpIdx].nbEdges1) +
        sizeof(uint8_t) * 3u * uint(pxgCollideScratch[warpIdx].nbVertices1));

    const uint nbPolygons = uint(pxgCollideScratch[warpIdx].nbPolygons1);

    const int bestPlaneBIdx = pxgGetPolygonIndexFromLocalWitness(nbPolygons, (float4*)pPolygonPlanes1,
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1,
        pxgCollideScratch[warpIdx].gjkOutput.closestPointB, normal,
        pxgCollideScratch[warpIdx].inSphereRadius1, pxgCollideScratch[warpIdx].toleranceLength);

    const uint polyDesc1 = vRef8NbVertsMinIndex1[bestPlaneBIdx];

    const uint nbVerts = uint(pxgGetNbVerts(polyDesc1));

    const float inflatedRadius = pxgCollideScratch[warpIdx].contactDistance;

    uint numContacts = numContactsIn;

    for (uint i = 0; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const uint start = i + threadIndexInWarp;
        PxgVec3 localPointA = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 localPointB = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec4 localNormalPen = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        bool hasContacts = false;
        if (start < nbVerts)
        {
            const uint end = (start + 1u) % nbVerts;

            const PxgVec3 v0 = pxgCollideScratch[warpIdx].vB[polyData1_vertexData8[uint(pxgGetVRef8(polyDesc1)) + start]];
            const PxgVec3 v1 = pxgCollideScratch[warpIdx].vB[polyData1_vertexData8[uint(pxgGetVRef8(polyDesc1)) + end]];

            hasContacts = pxgGenerateEE(pxgCollideScratch[warpIdx].vA[0],
                pxgCollideScratch[warpIdx].vA[1], normal, v0, v1,
                pxgCollideScratch[warpIdx].aToB, inflatedRadius, localPointA, localPointB,
                localNormalPen);
        }

        const uint mask = pxgBallot(hasContacts);

        if (hasContacts)
        {
            const uint offset = pxgWarpScanExclusiveMask(mask, pxgLaneIndex());
            if (offset < 4u)
            {
                ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA)[numContacts + offset] =
                    float4(localPointA.x, localPointA.y, localPointA.z, 0.0f);
                ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB)[numContacts + offset] =
                    float4(localPointB.x, localPointB.y, localPointB.z, 0.0f);
                ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen)[numContacts + offset] =
                    float4(-localNormalPen.x, -localNormalPen.y, -localNormalPen.z,
                        -localNormalPen.w);
            }
        }
        numContacts = min(numContacts + countbits(mask), 4u);
    }

    return numContacts;
}

bool pxgGenerateConvexContacts(uint warpIdx, inout uint8_t numManifoldContacts)
{
    const PxgVec3 normal = pxgCollideScratch[warpIdx].gjkOutput.direction;

    float4* pPolygonPlanes0 = (float4*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr0) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices0));

    uint* vRef8NbVertsMinIndex0 = (uint*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr0) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices0) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbPolygons0));

    uint8_t* polyData0_vertexData8 = (uint8_t*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr0) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices0) +
        (sizeof(float4) + sizeof(uint)) * uint(pxgCollideScratch[warpIdx].nbPolygons0) +
        (sizeof(uint16_t) + sizeof(uint8_t)) * 2u * uint(pxgCollideScratch[warpIdx].nbEdges0) +
        sizeof(uint8_t) * 3u * uint(pxgCollideScratch[warpIdx].nbVertices0));

    float4* pPolygonPlanes1 = (float4*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1));

    uint* vRef8NbVertsMinIndex1 = (uint*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbPolygons1));

    uint8_t* polyData1_vertexData8 = (uint8_t*)(((uint8_t*)pxgCollideScratch[warpIdx].convexPtr1) +
        sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * uint(pxgCollideScratch[warpIdx].nbVertices1) +
        (sizeof(float4) + sizeof(uint)) * uint(pxgCollideScratch[warpIdx].nbPolygons1) +
        (sizeof(uint16_t) + sizeof(uint8_t)) * 2u * uint(pxgCollideScratch[warpIdx].nbEdges1) +
        sizeof(uint8_t) * 3u * uint(pxgCollideScratch[warpIdx].nbVertices1));

    // The GJK/EPA contacts must be added to the manifold first. If the number of
    // contacts after GJK/EPA is still less than the initial number, a full
    // contact gen is needed; otherwise contacts would be lost forever.
    const PxgVec3 witnessA = pxgCollideScratch[warpIdx].gjkOutput.closestPointA;
    const PxgVec3 witnessB = pxgCollideScratch[warpIdx].gjkOutput.closestPointB;

    // Calculate the local normal before GJK/EPA add to the manifold, using the
    // number of contacts after refresh.
    PxgVec3 localNor = pxgVec3(0.0f, 0.0f, 0.0f);
    if (pxgWgUniformB(numManifoldContacts != 0u))
    {
        localNor = pxgCalculateLocalNormal(
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen),
            numManifoldContacts);
    }

    pxgAddManifoldPoint(pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, witnessA), witnessB,
        -normal, pxgDot(witnessB - witnessA, normal),
        pxgCollideScratch[warpIdx].replaceBreakingThreshold,
        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen),
        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA),
        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB), numManifoldContacts);

    // After refreshing the contacts and generating a GJK/EPA contact, if the
    // number of contacts is still less than the original, too many were lost
    // and all contacts must be regenerated.
    const bool fullContactGen = (pxgCollideScratch[warpIdx].initialNbContacts > 1u) ||
        (0.707106781f > pxgDot(localNor, -normal)) || (numManifoldContacts < 4u);

    if (pxgWgUniformB(fullContactGen))
    {
        const PxgVec3 normalIn0 = pxgQuatRotateInv(pxgCollideScratch[warpIdx].aToB.q, -normal);
        const int bestPlaneAIdx = pxgGetPolygonIndexFromLocalWitness(
            uint(pxgCollideScratch[warpIdx].nbPolygons0), (float4*)pPolygonPlanes0,
            pxgCollideScratch[warpIdx].scale0, pxgCollideScratch[warpIdx].rot0,
            pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB,
                pxgCollideScratch[warpIdx].gjkOutput.closestPointA),
            normalIn0, pxgCollideScratch[warpIdx].inSphereRadius0,
            pxgCollideScratch[warpIdx].toleranceLength);

        const int bestPlaneBIdx = pxgGetPolygonIndexFromLocalWitness(
            uint(pxgCollideScratch[warpIdx].nbPolygons1), (float4*)pPolygonPlanes1,
            pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1,
            pxgCollideScratch[warpIdx].gjkOutput.closestPointB, normal,
            pxgCollideScratch[warpIdx].inSphereRadius1,
            pxgCollideScratch[warpIdx].toleranceLength);

        const float4 referencePolygon = pPolygonPlanes1[bestPlaneBIdx];
        PxgSchlockPlane referencePolygon_plane;
        {
            const PxgVec3 unnormalized = pxgShape2Vertex(
                pxgVec3(referencePolygon.x, referencePolygon.y, referencePolygon.z),
                pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
            const float len = sqrt(pxgMagnitudeSquared(unnormalized));
            referencePolygon_plane.n = unnormalized / len;
            // Hull planes are stored in vertex space, so a shape whose scale is not 1 (a native
            // box is a unit hull with the half-extents in scale) has its offset in vertex space
            // too. Dividing by the same factor the normal was normalized with puts both halves of
            // the plane in world space; without it the clip plane sits 1/scale too far out and
            // the box-vs-convex manifold is generated against the wrong face.
            referencePolygon_plane.d = referencePolygon.w / len;
        }

        const float4 incidentPolygon = pPolygonPlanes0[bestPlaneAIdx];
        PxgSchlockPlane incidentPolygon_plane;
        {
            const PxgVec3 unnormalized = pxgShape2Vertex(
                pxgVec3(incidentPolygon.x, incidentPolygon.y, incidentPolygon.z),
                pxgCollideScratch[warpIdx].scale0, pxgCollideScratch[warpIdx].rot0);
            const float len = sqrt(pxgMagnitudeSquared(unnormalized));
            incidentPolygon_plane.n = unnormalized / len;
            incidentPolygon_plane.d = incidentPolygon.w / len;
        }

        const float referenceProject = abs(pxgDot(referencePolygon_plane.n, normal));
        const float incidentProject = abs(pxgDot(incidentPolygon_plane.n, normalIn0));

        const uint polyDesc0 = vRef8NbVertsMinIndex0[bestPlaneAIdx];
        const uint polyDesc1 = vRef8NbVertsMinIndex1[bestPlaneBIdx];

        // Transform incidentPolygon_plane into referencePolygon_plane space.
        incidentPolygon_plane.n = pxgQuatRotate(pxgCollideScratch[warpIdx].aToB.q,
            incidentPolygon_plane.n);
        incidentPolygon_plane.d = incidentPolygon_plane.d -
            pxgDot(pxgCollideScratch[warpIdx].aToB.p, incidentPolygon_plane.n);

        const float orthoEps = 1e-6f;

        if (abs(pxgDot(normal, referencePolygon_plane.n)) >= orthoEps &&
            abs(pxgDot(normal, incidentPolygon_plane.n)) >= orthoEps)
        {
            const uint tI = pxgLaneIndex();
            PxgVec3 verts0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 verts1 = pxgVec3(0.0f, 0.0f, 0.0f);

            if (tI < uint(pxgGetNbVerts(polyDesc0)))
            {
                verts0 = pxgCollideScratch[warpIdx].vA[polyData0_vertexData8[uint(pxgGetVRef8(polyDesc0)) + tI]];
            }

            if (tI < uint(pxgGetNbVerts(polyDesc1)))
            {
                verts1 = pxgCollideScratch[warpIdx].vB[polyData1_vertexData8[uint(pxgGetVRef8(polyDesc1)) + tI]];
            }

            if (referenceProject > incidentProject)
            {
                const int nbContacts = pxgPolyClip(referencePolygon_plane, verts1,
                    uint(pxgGetNbVerts(polyDesc1)), incidentPolygon_plane, verts0,
                    uint(pxgGetNbVerts(polyDesc0)), referencePolygon_plane.n,
                    pxgCollideScratch[warpIdx].contactDistance, warpIdx);

                pxgWaveBarrier();

                if (nbContacts != 0)
                {
                    PxgVec3 pb = pxgVec3(0.0f, 0.0f, 0.0f);
                    float sep = 0.0f;

                    if (tI < uint(nbContacts))
                    {
                        pb = pxgCollideTempContacts[warpIdx].pos[tI];
                        sep = pxgCollideTempContacts[warpIdx].sep[tI];
                    }

                    int mask = (1 << nbContacts) - 1;

                    if (nbContacts > 4)
                        mask = pxgGjkReduce(false, false, 4u, pb, sep, referencePolygon_plane.n,
                            nbContacts, mask);

                    const PxgVec3 pa = pb + referencePolygon_plane.n * sep;

                    numManifoldContacts = uint8_t(pxgWriteContacts(
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen),
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA),
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB), mask,
                        pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, pa), pb,
                        referencePolygon_plane.n, sep));

                    return true;
                }
            }
            else
            {
                // Both planes are in the B space.
                const PxgSchlockPlane referencePlane = incidentPolygon_plane;
                const PxgSchlockPlane incidentPlane = referencePolygon_plane;

                const int nbContacts = pxgPolyClip(referencePlane, verts0,
                    uint(pxgGetNbVerts(polyDesc0)), incidentPlane, verts1,
                    uint(pxgGetNbVerts(polyDesc1)), referencePlane.n,
                    pxgCollideScratch[warpIdx].contactDistance, warpIdx);

                pxgWaveBarrier();

                if (nbContacts != 0)
                {
                    PxgVec3 pa = pxgVec3(0.0f, 0.0f, 0.0f);
                    float sep = 0.0f;

                    if (tI < uint(nbContacts))
                    {
                        pa = pxgCollideTempContacts[warpIdx].pos[tI];
                        sep = pxgCollideTempContacts[warpIdx].sep[tI];
                    }

                    int mask = (1 << nbContacts) - 1;

                    if (nbContacts > 4)
                        mask = pxgGjkReduce(false, false, 4u, pa, sep, referencePlane.n, nbContacts,
                            mask);

                    const PxgVec3 pb = pa + referencePlane.n * sep;

                    numManifoldContacts = uint8_t(pxgWriteContacts(
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen),
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA),
                        ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB), mask,
                        pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, pa), pb,
                        -referencePlane.n, sep));

                    return true;
                }
            }
        }
    }

    return true;
}

bool pxgCollide(float4* pVertices0, float4* pVertices1, float4 localV0, float4 localV1,
    uint useLocalVerts, inout uint persistentContactManifoldMoreDataW,
    inout uint8_t numManifoldContacts, uint warpIdx, bool flip)
{
    const uint tI = pxgLaneIndex();
    const float convergenceRatio = 1.0f - 0.000225f;

    for (uint i = tI; i < uint(pxgCollideScratch[warpIdx].nbVertices0); i += PXG_WARP_SIZE)
    {
        const float4 f = useLocalVerts != 0u ? (i == 0u ? localV0 : localV1) : pVertices0[i];
        pxgCollideScratch[warpIdx].vA[i] = pxgTransformPoint(pxgCollideScratch[warpIdx].aToB,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), pxgCollideScratch[warpIdx].scale0,
                pxgCollideScratch[warpIdx].rot0));
    }
    for (uint i = tI; i < uint(pxgCollideScratch[warpIdx].nbVertices1); i += PXG_WARP_SIZE)
    {
        const float4 f = pVertices1[i];
        pxgCollideScratch[warpIdx].vB[i] = pxgVertex2Shape(pxgVec3(f.x, f.y, f.z),
            pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
    }

    // This avoids having a volatile vertex array.
    pxgWaveBarrier();

    const uint numManifoldWarmStartPoints = pxgShfl(persistentContactManifoldMoreDataW, 13u);
    const uint warmStartAIndices = pxgShfl(persistentContactManifoldMoreDataW, 14u);
    const uint warmStartBIndices = pxgShfl(persistentContactManifoldMoreDataW, 15u);

    if (tI < numManifoldWarmStartPoints)
    {
        const uint aIndex = (warmStartAIndices >> (tI << 3)) & 0xFFu;
        const uint bIndex = (warmStartBIndices >> (tI << 3)) & 0xFFu;

        PxgSchlockCachedVertex cv;
        cv.v = pxgCollideScratch[warpIdx].vA[aIndex] - pxgCollideScratch[warpIdx].vB[bIndex];
        cv.indices = pxgSchlockEncodeIndices(aIndex, bIndex);
        pxgCollideScratch[warpIdx].cachedData.vertices[tI] = cv;
    }

    if (tI == 0u)
        pxgCollideScratch[warpIdx].cachedData.size = numManifoldWarmStartPoints;

    // This avoids having a volatile vertex array.
    pxgWaveBarrier();

    PxgVec3 initialDir = pxgVec3(1.0f, 0.0f, 0.0f);

    const PxgVec3 aToB_p = pxgCollideScratch[warpIdx].aToB.p;

    // GJK's initial start dir is usually from the warm cache, so it is lazily
    // normalized inside GJK.
    if (pxgMagnitudeSquared(aToB_p) > 0.0f)
        initialDir = aToB_p;

    const uint gjkResult = pxgRunGJK(initialDir, persistentContactManifoldMoreDataW, warpIdx,
        convergenceRatio);

    if (gjkResult == PXG_GJK_RESULT_DISTANT)
        return false;

    const bool anomaly = gjkResult == PXG_GJK_RESULT_CLOSE &&
        pxgDot(pxgCollideScratch[warpIdx].gjkOutput.closestPointDir,
            pxgCollideScratch[warpIdx].gjkOutput.direction) < 0.999f;
    bool separated = gjkResult == PXG_GJK_RESULT_CLOSE;

    if (!separated || anomaly)
    {
        PxgCollideGjkBuffers ctx;
        ctx.warpIdx = warpIdx;
        uint epaResult = pxgEpa(ctx, uint(pxgCollideScratch[warpIdx].nbVertices0),
            uint(pxgCollideScratch[warpIdx].nbVertices1), convergenceRatio,
            0.5f * (pxgCollideScratch[warpIdx].inSphereRadius0 +
                pxgCollideScratch[warpIdx].inSphereRadius1));

        separated = epaResult == PXG_GJK_RESULT_CLOSE;

        pxgWaveBarrier();

        if (pxgCollideScratch[warpIdx].gjkOutput.degenerate != 0u)
        {
            // Re-run GJK/EPA with other configurations.
            pxgCollideScratchClear(warpIdx);

            pxgRunGJK(initialDir, persistentContactManifoldMoreDataW, warpIdx, convergenceRatio);

            epaResult = pxgEpa(ctx, uint(pxgCollideScratch[warpIdx].nbVertices0),
                uint(pxgCollideScratch[warpIdx].nbVertices1), convergenceRatio,
                0.5f * (pxgCollideScratch[warpIdx].inSphereRadius0 +
                    pxgCollideScratch[warpIdx].inSphereRadius1));

            separated = epaResult == PXG_GJK_RESULT_CLOSE;

            pxgWaveBarrier();
        }
    }

    const uint type0Uniform = pxgWgUniform(pxgCollideScratch[warpIdx].type0);
    if (type0Uniform == PXG_GEOMETRY_SPHERE)
    {
        float witnessA = 0.0f;
        float witnessB = 0.0f;
        float normal = 0.0f;
        if (tI < 3u)
        {
            witnessA = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.closestPointA, tI);
            witnessB = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.closestPointB, tI);
            normal = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.direction, tI);
        }
        float sep = (witnessB - witnessA) * normal;
        sep = pxgShfl(sep, 0u) + pxgShfl(sep, 1u) + pxgShfl(sep, 2u);

        const PxgVec3 wb = pxgCollideScratch[warpIdx].gjkOutput.closestPointB;
        const PxgVec3 dir = pxgCollideScratch[warpIdx].gjkOutput.direction;
        if (tI == 0u)
        {
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsA)[0] =
                float4(0.0f, 0.0f, 0.0f, 0.0f); // sphere center
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsB)[0] =
                float4(wb.x, wb.y, wb.z, 0.0f);
            ((float4*)pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen)[0] =
                float4(-dir.x, -dir.y, -dir.z, sep);
        }

        numManifoldContacts = 1u;
    }
    else if (type0Uniform == PXG_GEOMETRY_CAPSULE)
    {
        uint numContacts = pxgGeneratedFaceContacts(warpIdx, tI);

        if (numContacts < 2u)
            numContacts = pxgGeneratedContactsEEContacts(warpIdx, tI, numContacts);

        numManifoldContacts = uint8_t(numContacts);
    }
    else
    {
        pxgGenerateConvexContacts(warpIdx, numManifoldContacts);
    }

    return true;
}

// ---------------------------------------------------------------------------
// prepareLostFoundPairs_Stage1 / _Stage2 (SparseRemove.cuh scan kernels).

static const uint PXG_GJK_SCAN_BLOCK_SIZE = 512u;
static const uint PXG_GJK_SCAN_GRID_SIZE = 32u;
static const uint PXG_GJK_SCAN_WARPS_PER_BLOCK = PXG_GJK_SCAN_BLOCK_SIZE >> PXG_LOG2_WARP_SIZE;

groupshared uint pxgGjkScanCrossWarpAccumulator[PXG_GJK_SCAN_WARPS_PER_BLOCK];
groupshared uint pxgGjkScanAccum;
groupshared uint pxgGjkScanBlockAccum[PXG_GJK_SCAN_GRID_SIZE];

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void prepareLostFoundPairs_Stage1(uint inputFlagsArray, uint tempRunsumArray,
    uint blockAccumulationArray, uint numPairs, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        pxgGjkScanAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint gridBlocks = pxgGridDimX();
    const uint totalCount = 2u * numPairs;
    const uint nbThreads = PXG_GJK_SCAN_BLOCK_SIZE;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;
    const uint threadIndexInWarp = groupThreadId.x;
    const uint warpIndexInBlock = groupThreadId.y;

    for (uint i = 0u; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * PXG_GJK_SCAN_BLOCK_SIZE;

        uint val = 0u;

        if (threadIndex < totalCount)
            val = pxgArenaU(inputFlagsArray + threadIndex * 4u);

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgGjkScanCrossWarpAccumulator[warpIndexInBlock] = res + val;

        const uint prevAccum = pxgGjkScanAccum;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        {
            uint sum = 0u;
            for (uint w = 0u; w < PXG_GJK_SCAN_WARPS_PER_BLOCK; ++w)
            {
                const uint cur = pxgGjkScanCrossWarpAccumulator[w];
                pxgGjkScanCrossWarpAccumulator[w] = sum;
                sum += cur;
            }
            pxgGjkScanAccum = pxgGjkScanAccum + sum;
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndex < totalCount)
            pxgArenaSetU(tempRunsumArray + threadIndex * 4u,
                res + (pxgGjkScanCrossWarpAccumulator[warpIndexInBlock] + prevAccum));

        GroupMemoryBarrierWithGroupSync();
    }

    if ((groupThreadId.y * PXG_WARP_SIZE + groupThreadId.x) ==
        (PXG_GJK_SCAN_WARPS_PER_BLOCK - 1u))
    {
        pxgArenaSetU(blockAccumulationArray + groupId.x * 4u, pxgGjkScanAccum);
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void prepareLostFoundPairs_Stage1(uint* inputFlagsArray, uint* tempRunsumArray,
    uint* blockAccumulationArray, uint numPairs, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim,
    uint gridBlocks)
{
    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
        pxgGjkScanAccum = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint totalCount = 2u * numPairs;
    const uint nbThreads = PXG_GJK_SCAN_BLOCK_SIZE;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;
    const uint threadIndexInWarp = groupThreadId.x;
    const uint warpIndexInBlock = groupThreadId.y;

    for (uint i = 0u; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        uint val = 0u;

        if (threadIndex < totalCount)
            val = inputFlagsArray[threadIndex];

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgGjkScanCrossWarpAccumulator[warpIndexInBlock] = res + val;

        const uint prevAccum = pxgGjkScanAccum;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndexInBlock == 0u)
        {
            uint val2 = 0u;

            if (threadIndexInWarp < PXG_GJK_SCAN_WARPS_PER_BLOCK)
                val2 = pxgGjkScanCrossWarpAccumulator[threadIndexInWarp];

            const uint res2 = pxgNpWarpScanExclusiveU32(val2);

            if (threadIndexInWarp < PXG_GJK_SCAN_WARPS_PER_BLOCK)
                pxgGjkScanCrossWarpAccumulator[threadIndexInWarp] = res2;

            if (threadIndexInWarp == (PXG_GJK_SCAN_WARPS_PER_BLOCK - 1u))
                pxgGjkScanAccum = pxgGjkScanAccum + (res2 + val2);
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndex < totalCount)
            tempRunsumArray[threadIndex] = res +
                (pxgGjkScanCrossWarpAccumulator[warpIndexInBlock] + prevAccum);

        GroupMemoryBarrierWithGroupSync();
    }

    if ((groupThreadId.y * PXG_WARP_SIZE + groupThreadId.x) ==
        (PXG_GJK_SCAN_WARPS_PER_BLOCK - 1u))
    {
        blockAccumulationArray[groupId.x] = pxgGjkScanAccum;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void prepareLostFoundPairs_Stage2(uint inputFlagsArray, uint tempRunsumArray,
    uint allOutputManagers, uint compactedOutputManagers,
    uint outputManagersPtrs, uint lostAndTotalReportedPairsCount, uint blockAccumulationArray,
    uint numPairs, uint contactManagerArray, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint gridBlocks = pxgGridDimX();
    const uint totalCount = 2u * numPairs;
    const uint nbThreads = PXG_GJK_SCAN_BLOCK_SIZE;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;

    if (groupThreadId.x == 0u && groupThreadId.y == 0u)
    {
        uint sum = 0u;
        for (uint w = 0u; w < PXG_GJK_SCAN_GRID_SIZE; ++w)
        {
            const uint cur = pxgArenaU(blockAccumulationArray + w * 4u);
            pxgGjkScanBlockAccum[w] = sum;
            sum += cur;
        }
        if (groupId.x == 0u)
            pxgArenaSetU(lostAndTotalReportedPairsCount + 4u, sum);
    }

    GroupMemoryBarrierWithGroupSync();

    const uint accumulation = pxgGjkScanBlockAccum[groupId.x];

    for (uint i = 0u; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * PXG_GJK_SCAN_BLOCK_SIZE;

        if (threadIndex < totalCount)
        {
            const uint outOffset = pxgArenaU(tempRunsumArray + threadIndex * 4u) + accumulation;

            if (pxgArenaU(inputFlagsArray + threadIndex * 4u) != 0u)
            {
                const uint index = threadIndex % numPairs;
                const PxsContactManagerOutputWgsl src =
                    pxgArenaLdContactManagerOutputWgsl(allOutputManagers + index * 48u);
                PxsContactManagerOutputCountsWgsl dst;
                dst.nbPatches = src.nbPatches;
                dst.prevPatches = src.prevPatches;
                dst.statusFlag = src.statusFlag;
                dst.unused = 0u;
                pxgArenaStContactManagerOutputCountsWgsl(compactedOutputManagers + outOffset * 4u, dst);

                pxgArenaSetU(outputManagersPtrs + outOffset * 8u, pxgArenaU(contactManagerArray + index * 8u));
                pxgArenaSetU(outputManagersPtrs + outOffset * 8u + 4u, pxgArenaU(contactManagerArray + index * 8u + 4u));
            }

            if (threadIndex == numPairs)
                pxgArenaSetU(lostAndTotalReportedPairsCount + 0u, outOffset);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 16, 1)]
void prepareLostFoundPairs_Stage2(uint* inputFlagsArray, uint* tempRunsumArray,
    PxsContactManagerOutput* allOutputManagers, PxsContactManagerOutputCounts* compactedOutputManagers,
    uint64_t* outputManagersPtrs, uint2* lostAndTotalReportedPairsCount, uint* blockAccumulationArray,
    uint numPairs, uint64_t* contactManagerArray, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim,
    uint gridBlocks)
{
    const uint totalCount = 2u * numPairs;
    const uint nbThreads = groupDim.x * groupDim.y;

    const uint nbBlocksRequired = (totalCount + (nbThreads - 1u)) / nbThreads;
    const uint nbBlocksPerBlock = (nbBlocksRequired + gridBlocks - 1u) / gridBlocks;

    const uint blockStartIndex = groupId.x * nbBlocksPerBlock;

    const uint threadIndexInWarp = groupThreadId.x;

    if (groupThreadId.y == 0u)
    {
        uint val = 0u;

        if (groupThreadId.x < PXG_GJK_SCAN_GRID_SIZE)
            val = blockAccumulationArray[threadIndexInWarp];

        const uint res = pxgNpWarpScanExclusiveU32(val);

        if (groupThreadId.x < PXG_GJK_SCAN_GRID_SIZE)
            pxgGjkScanBlockAccum[threadIndexInWarp] = res;

        if (groupThreadId.x == PXG_GJK_SCAN_GRID_SIZE - 1u && groupId.x == 0u)
            lostAndTotalReportedPairsCount[0].y = val + res;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint accumulation = pxgGjkScanBlockAccum[groupId.x];

    for (uint i = 0u; i < nbBlocksPerBlock; ++i)
    {
        const uint threadIndex = groupThreadId.x + PXG_WARP_SIZE * groupThreadId.y +
            (blockStartIndex + i) * groupDim.x * groupDim.y;

        if (threadIndex < totalCount)
        {
            const uint outOffset = tempRunsumArray[threadIndex] + accumulation;

            if (inputFlagsArray[threadIndex] != 0u)
            {
                const uint index = threadIndex % numPairs;
                compactedOutputManagers[outOffset].nbPatches = allOutputManagers[index].nbPatches;
                compactedOutputManagers[outOffset].prevPatches = allOutputManagers[index].prevPatches;
                compactedOutputManagers[outOffset].statusFlag = allOutputManagers[index].statusFlag;
                compactedOutputManagers[outOffset].unused = 0u;
                outputManagersPtrs[outOffset] = contactManagerArray[index];
            }

            if (threadIndex == numPairs)
                lostAndTotalReportedPairsCount[0].x = outOffset;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// finishContactsKernel

struct PxgContactParams
{
    uint16_t startIdx;
    uint8_t nbContacts;
    uint8_t materialFlags;
};

struct PxgMaterialParams
{
    uint16_t internalFlags;
    uint16_t materialIndex0;
};

struct PxgMaterialParams2
{
    uint16_t materialIndex1;
    uint16_t pad;
};

struct PxgFinishContactsWarpScratch
{
    uint normx[PXG_WARP_SIZE];
    uint normy[PXG_WARP_SIZE];
    uint normz[PXG_WARP_SIZE];
    uint restitution[PXG_WARP_SIZE];
    uint dynamicFriction[PXG_WARP_SIZE];
    uint staticFriction[PXG_WARP_SIZE];
    uint damping[PXG_WARP_SIZE];
    uint contactUnion[PXG_WARP_SIZE];
    uint materialUnion[PXG_WARP_SIZE];
    uint materialUnion2[PXG_WARP_SIZE];
};

struct PxgSavedAvgNorms
{
    float4 n0;
    float4 n1;
    float4 n2;
    float4 n3;
};

static const float pxgPatchConstants[16] = {
    1.0f, 1.0f, 1.0f, 1.0f,
    0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f,
    0.0f, 0.0f, 0.0f, 0.0f
};

// The reference indexes a table of pointers-to-members; Slang has no such
// thing, so the same 16 fields are selected with a switch.
uint pxgFinishContactsGet(uint warpIdx, uint field, uint idx)
{
    switch (field)
    {
    case 4u: return pxgFinishContactsScratch[warpIdx].normx[idx];
    case 5u: return pxgFinishContactsScratch[warpIdx].normy[idx];
    case 6u: return pxgFinishContactsScratch[warpIdx].normz[idx];
    case 7u: return pxgFinishContactsScratch[warpIdx].restitution[idx];
    case 8u: return pxgFinishContactsScratch[warpIdx].dynamicFriction[idx];
    case 9u: return pxgFinishContactsScratch[warpIdx].staticFriction[idx];
    case 10u: return pxgFinishContactsScratch[warpIdx].damping[idx];
    case 11u: return pxgFinishContactsScratch[warpIdx].contactUnion[idx];
    case 12u: return pxgFinishContactsScratch[warpIdx].materialUnion[idx];
    case 13u: return pxgFinishContactsScratch[warpIdx].materialUnion2[idx];
    default: return asuint(pxgPatchConstants[field]);
    }
}

void pxgWriteContactsToStream4threads(uint numTests, uint insertAveragePoint,
    uint8_t* contactStream, uint8_t* startContactPoints, uint8_t* startContactForces,
    uint contactBytesLimit, uint forceBytesLimit,
    PxgPatchAndContactCounters* patchAndContactCounters, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgPersistentContactManifold* cmManifolds, PxgShape* shapes,
    PxsCachedTransform* transformCache, float* contactDistance,
    uint warpIdx, uint3 groupThreadId, uint3 groupId, uint3 groupDim,
    out PxgSavedAvgNorms savedNorms)
{
    const uint threadIdxX = groupThreadId.x;
    const uint threadIdxY = groupThreadId.y;
    const uint warpBeg = groupId.x * groupDim.y * groupDim.x + threadIdxY * groupDim.x;
    const uint numElemsPerIteration = PXG_WARP_SIZE / 4u;
    const uint groupId4 = threadIdxX / 4u;
    const uint tidInGroup = threadIdxX % 4u;
    savedNorms.n0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n3 = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint baseOffs = 0u; baseOffs < PXG_WARP_SIZE; baseOffs += numElemsPerIteration)
    {
        // Every four threads in a warp deal with a pair; each thread in a group
        // writes one contact to the output cm.
        const uint elementGlobalIndex = warpBeg + baseOffs + groupId4;
        PxgTransform t1 = pxgTransformIdentity();
        float contactDist = 0.0f;
        uint type0 = 0u;
        uint type1 = 0u;
        float radius = 0.0f;

        bool flip = false;

        if (elementGlobalIndex < numTests)
        {
            const PxgContactManagerInput input = cmInputs[elementGlobalIndex];

            const PxgShape shape0 = shapes[input.shapeRef0];
            const PxgShape shape1 = shapes[input.shapeRef1];

            type0 = shape0.type;
            type1 = shape1.type;

            const uint materialIndex0 = shape0.materialIndex;
            const uint materialIndex1 = shape1.materialIndex;

            uint transformCacheRef0 = input.transformCacheRef0;
            uint transformCacheRef1 = input.transformCacheRef1;

            PxgVec3 scale0 = shape0.scale.scale;
            PxgVec3 scale1 = shape1.scale.scale;

            flip = (type1 < type0);

            if (flip)
            {
                pxgSwapU32(type0, type1);
                pxgSwapVec3(scale0, scale1);
                pxgSwapU32(transformCacheRef0, transformCacheRef1);
            }

            if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
                radius = scale0.y;

            t1 = transformCache[transformCacheRef1].transform;
            contactDist = contactDistance[transformCacheRef0] + contactDistance[transformCacheRef1];

            if (tidInGroup == 0u)
            {
                pxgFinishContactsScratch[warpIdx].materialUnion[baseOffs + groupId4] =
                    (pxgFinishContactsScratch[warpIdx].materialUnion[baseOffs + groupId4] & 0xffff0000u) | materialIndex0;
                pxgFinishContactsScratch[warpIdx].materialUnion2[baseOffs + groupId4] =
                    (pxgFinishContactsScratch[warpIdx].materialUnion2[baseOffs + groupId4] & 0xffff0000u) | materialIndex1;
            }
        }

        PxgPersistentContactManifold* manifoldPtr = cmManifolds + elementGlobalIndex;

        float4* manifoldContactPointsLocalNormalPen = (float4*)manifoldPtr;
        float4* manifoldContactPointsB = ((float4*)manifoldPtr) + 2u * PXG_MAX_PCM_CONTACTS;

        uint numManifoldContacts = 0u;

        if (elementGlobalIndex < numTests)
        {
            numManifoldContacts = manifoldPtr->mNbContacts;
            manifoldPtr->mNbContacts = numManifoldContacts & ~0x80000000u;

            if ((numManifoldContacts & 0x80000000u) != 0u)
                numManifoldContacts = 0u;
        }

        float4 normPen = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (tidInGroup < numManifoldContacts)
            normPen = manifoldContactPointsLocalNormalPen[tidInGroup];

        PxgVec3 avgNorm;
        avgNorm.x = normPen.x + pxgShflXor(normPen.x, 2u);
        avgNorm.x += pxgShflXor(avgNorm.x, 1u);
        avgNorm.y = normPen.y + pxgShflXor(normPen.y, 2u);
        avgNorm.y += pxgShflXor(avgNorm.y, 1u);
        avgNorm.z = normPen.z + pxgShflXor(normPen.z, 2u);
        avgNorm.z += pxgShflXor(avgNorm.z, 1u);

        const float magSq = pxgMagnitudeSquared(avgNorm);

        if (magSq >= 1e-5f)
            avgNorm = avgNorm / sqrt(magSq);
        else
            avgNorm = pxgVec3(normPen.x, normPen.y, normPen.z);

        avgNorm = pxgQuatRotate(t1.q, avgNorm);

        if (flip)
            avgNorm = -avgNorm;

        if (tidInGroup == 0u)
        {
            pxgFinishContactsScratch[warpIdx].normx[baseOffs + groupId4] = asuint(avgNorm.x);
            pxgFinishContactsScratch[warpIdx].normy[baseOffs + groupId4] = asuint(avgNorm.y);
            pxgFinishContactsScratch[warpIdx].normz[baseOffs + groupId4] = asuint(avgNorm.z);
        }
        {
            const float4 packed = float4(avgNorm.x, avgNorm.y, avgNorm.z, 0.0f);
            const uint iter = baseOffs / numElemsPerIteration;
            if (iter == 0u) savedNorms.n0 = packed;
            else if (iter == 1u) savedNorms.n1 = packed;
            else if (iter == 2u) savedNorms.n2 = packed;
            else savedNorms.n3 = packed;
        }

        float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

        if (tidInGroup < numManifoldContacts)
        {
            // If the type is not a sphere, radius is 0.
            const float sep = normPen.w - radius;

            pointB = manifoldContactPointsB[tidInGroup];

            const PxgVec3 p = pxgTransformPoint(t1, pxgVec3(pointB.x, pointB.y, pointB.z));
            pointB = float4(p.x, p.y, p.z, sep);
        }

        const uint keepContactW = pxgBallot(pointB.w <= contactDist);
        numManifoldContacts = countbits(keepContactW & (0xFu << (threadIdxX & ~0x3u)));

        // The average contact has to go first to be solved by the solver;
        // otherwise it does not benefit us, so tidInGroup has to be 0.
        const uint extraContactsW = pxgBallot(tidInGroup == 0u && insertAveragePoint != 0u &&
            numManifoldContacts > 1u);

        uint contactByteOffset = 0xFFFFFFFFu;
        uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

        if (threadIdxX == 0u)
        {
            const uint totalContacts = countbits(keepContactW) + countbits(extraContactsW);

            if (totalContacts != 0u)
            {
                contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes,
                    16u * totalContacts);
                // Force is PxReal and indices is PxU32, but both are 4 bytes.
                forceAndIndiceByteOffset = pxgAtomicAddU32(
                    &patchAndContactCounters->forceAndIndiceBytes, 4u * totalContacts);

                if ((contactByteOffset + 16u * totalContacts) >= contactBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError,
                        PXG_OVERFLOW_CONTACT_BUFFER);
                    contactByteOffset = 0xFFFFFFFFu; // overflow
                }
                else if ((forceAndIndiceByteOffset + 4u * totalContacts) >= forceBytesLimit)
                {
                    InterlockedOr(patchAndContactCounters->overflowError,
                        PXG_OVERFLOW_FORCE_BUFFER);
                    forceAndIndiceByteOffset = 0xFFFFFFFFu; // overflow
                }
            }
        }

        // This is the start contactByte address.
        contactByteOffset = pxgShfl(contactByteOffset, 0u);
        forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

        if (contactByteOffset != 0xFFFFFFFFu)
        {
            // This is the address each thread should write to.
            const uint mask = (1u << threadIdxX) - 1u;
            const uint byteOffset = countbits(keepContactW & mask) + countbits(extraContactsW & mask);
            contactByteOffset += 16u * byteOffset;
            forceAndIndiceByteOffset += 4u * byteOffset;

            uint offset = 0u;
            if (insertAveragePoint != 0u && numManifoldContacts > 1u)
            {
                float4 avgPt = float4(0.0f, 0.0f, 0.0f, 0.0f);

                if (tidInGroup < numManifoldContacts)
                    avgPt = pointB;

                avgPt.x += pxgShflXor(avgPt.x, 2u);
                avgPt.x += pxgShflXor(avgPt.x, 1u);
                avgPt.y += pxgShflXor(avgPt.y, 2u);
                avgPt.y += pxgShflXor(avgPt.y, 1u);
                avgPt.z += pxgShflXor(avgPt.z, 2u);
                avgPt.z += pxgShflXor(avgPt.z, 1u);
                avgPt.w += pxgShflXor(avgPt.w, 2u);
                avgPt.w += pxgShflXor(avgPt.w, 1u);

                if (tidInGroup == 0u)
                {
                    avgPt = avgPt / float(numManifoldContacts);
                    // avgPoint needs to be first in the buffer!
                    *((float4*)(contactStream + contactByteOffset)) = avgPt;
                    offset += 16u;
                }
            }

            if (pointB.w <= contactDist)
                *((float4*)(contactStream + contactByteOffset + offset)) = pointB;
        }
        else
        {
            numManifoldContacts = 0u;
        }

        if (tidInGroup == 0u)
        {
            if (numManifoldContacts == 0u)
            {
                contactByteOffset = 0xFFFFFFFFu;
                forceAndIndiceByteOffset = 0xFFFFFFFFu;
            }
            if (elementGlobalIndex < numTests)
            {
                PxsContactManagerOutput* output = cmOutputs + elementGlobalIndex;

                // 0xFFFFFFFF is the "no storage allocated" sentinel. Adding it to the stream
                // base leaves a wild pointer that the host-side touch-event pass dereferences,
                // so publish null instead.
                output->contactForces = forceAndIndiceByteOffset == 0xFFFFFFFFu
                    ? (float*)0 : (float*)(startContactForces + forceAndIndiceByteOffset);
                output->contactPoints = contactByteOffset == 0xFFFFFFFFu
                    ? (uint8_t*)0 : startContactPoints + contactByteOffset;
            }
            pxgFinishContactsScratch[warpIdx].contactUnion[baseOffs + groupId4] =
                (pxgFinishContactsScratch[warpIdx].contactUnion[baseOffs + groupId4] & 0x0000ffffu) |
                (uint(numManifoldContacts + ((numManifoldContacts > 1u && insertAveragePoint != 0u)
                    ? 1u : 0u)) << 16);
        }
    }
}

void pxgWritePatchesToStream4threads(uint numTests, uint patchMask, uint patchByteOffsWarp,
    uint8_t* patchStream, uint warpIdx, uint3 groupThreadId,
    uint contactUnionWithFlags, PxgSavedAvgNorms savedNorms)
{
    const uint threadIdxX = groupThreadId.x;
    const uint numElemsPerIteration = PXG_WARP_SIZE / 4u;
    const uint groupId4 = threadIdxX / 4u;
    const uint tidInGroup = threadIdxX % 4u;

    for (uint baseOffs = 0u; baseOffs < PXG_WARP_SIZE; baseOffs += numElemsPerIteration)
    {
        uint val0 = pxgFinishContactsGet(warpIdx, tidInGroup * 4u + 0u, baseOffs + groupId4);
        uint val1 = pxgFinishContactsGet(warpIdx, tidInGroup * 4u + 1u, baseOffs + groupId4);
        uint val2 = pxgFinishContactsGet(warpIdx, tidInGroup * 4u + 2u, baseOffs + groupId4);
        const uint contactWord = pxgShfl(contactUnionWithFlags, baseOffs + groupId4);
        const uint val3 = pxgFinishContactsGet(warpIdx, tidInGroup * 4u + 3u, baseOffs + groupId4);
        if (tidInGroup == 1u)
        {
            const uint iter = baseOffs / numElemsPerIteration;
            const float4 packed = iter == 0u ? savedNorms.n0 : (iter == 1u ? savedNorms.n1 :
                (iter == 2u ? savedNorms.n2 : savedNorms.n3));
            val0 = asuint(packed.x);
            val1 = asuint(packed.y);
            val2 = asuint(packed.z);
        }

        PxContactPatch* patch = ((PxContactPatch*)(patchStream + patchByteOffsWarp)) +
            countbits(patchMask & ((1u << (baseOffs + groupId4)) - 1u));
        if ((patchMask & (1u << (baseOffs + groupId4))) != 0u)
        {
            uint4* out = ((uint4*)patch) + tidInGroup;
            *out = uint4(val0, val1, val2, val3);
        }
    }
}

#if PXG_WGSL
uint pxgWriteContactsWgsl(uint manifoldNormalPen, uint manifoldA, uint manifoldB, int mask,
    PxgVec3 pa, PxgVec3 pb, PxgVec3 n, float sep)
{
    const uint tI = pxgLaneIndex();
    if ((mask & (1 << int(tI))) != 0)
    {
        const uint index = pxgWarpScanExclusiveMask(uint(mask), tI);
        pxgArenaStFloat4(manifoldNormalPen + index * 16u, float4(n.x, n.y, n.z, sep));
        pxgArenaStFloat4(manifoldA + index * 16u, float4(pa.x, pa.y, pa.z, 0.0f));
        pxgArenaStFloat4(manifoldB + index * 16u, float4(pb.x, pb.y, pb.z, 0.0f));
    }

    return countbits(uint(mask));
}

PxgVec3 pxgCalculateLocalNormalWgsl(uint manifoldNormalPen, uint numContacts)
{
    const uint tI = pxgLaneIndex();
    PxgVec3 localNormal = pxgVec3(0.0f, 0.0f, 0.0f);
    if (tI < numContacts)
    {
        const float4 localNormal4 = pxgArenaLdFloat4(manifoldNormalPen + tI * 16u);
        localNormal = pxgVec3(localNormal4.x, localNormal4.y, localNormal4.z);
    }

    const uint mask_tI = pxgBallot(tI < PXG_MAX_PCM_CONTACTS);
    const PxgVec3 s1 = pxgShuffleVec3(mask_tI, localNormal, int((tI + 1u) & 3u), PXG_MAX_PCM_CONTACTS);
    if (tI < PXG_MAX_PCM_CONTACTS)
        localNormal += s1;
    const PxgVec3 s2 = pxgShuffleVec3(mask_tI, localNormal, int((tI + 2u) & 3u), PXG_MAX_PCM_CONTACTS);
    if (tI < PXG_MAX_PCM_CONTACTS)
        localNormal += s2;

    pxgWaveBarrier();

    localNormal = pxgShuffleVec3(PXG_FULL_MASK, localNormal, 0, PXG_WARP_SIZE);

    return pxgNormalizedDivide(localNormal);
}

void pxgAddManifoldPointWgsl(PxgVec3 localPointA, PxgVec3 localPointB, PxgVec3 normal, float sep,
    float replaceBreakingThreshold, uint manifoldNormalPen, uint manifoldA, uint manifoldB,
    inout uint numContacts)
{
    const uint tI = pxgLaneIndex();

    bool match = false;
    if (tI < numContacts)
    {
        const float4 b = pxgArenaLdFloat4(manifoldB + tI * 16u);
        const float4 a = pxgArenaLdFloat4(manifoldA + tI * 16u);
        const float sqReplaceBreakingThreshold = replaceBreakingThreshold * replaceBreakingThreshold;
        const bool bMatch = pxgMagnitudeSquared(pxgVec3(b.x, b.y, b.z) - localPointB) <
            sqReplaceBreakingThreshold;
        const bool aMatch = pxgMagnitudeSquared(pxgVec3(a.x, a.y, a.z) - localPointA) <
            sqReplaceBreakingThreshold;
        match = aMatch || bMatch;
    }

    const uint matches = pxgBallot(match);

    if (matches != 0u || numContacts < 4u)
    {
        const uint index = matches != 0u ? pxgLowestSetIndex(matches) : numContacts;

        if (matches == 0u)
            numContacts = numContacts + 1u;

        if (tI == 0u)
        {
            pxgArenaStFloat4(manifoldNormalPen + index * 16u, float4(normal.x, normal.y, normal.z, sep));
            pxgArenaStFloat4(manifoldA + index * 16u, float4(localPointA.x, localPointA.y, localPointA.z, 0.0f));
            pxgArenaStFloat4(manifoldB + index * 16u, float4(localPointB.x, localPointB.y, localPointB.z, 0.0f));
        }

        return;
    }

    if (tI < 4u)
    {
        const float4 a = pxgArenaLdFloat4(manifoldA + tI * 16u);
        const float4 np = pxgArenaLdFloat4(manifoldNormalPen + tI * 16u);
        const float4 b = pxgArenaLdFloat4(manifoldB + tI * 16u);
        localPointA = pxgVec3(a.x, a.y, a.z);
        localPointB = pxgVec3(b.x, b.y, b.z);
        normal = pxgVec3(np.x, np.y, np.z);
        sep = np.w;
    }

    const int result = pxgGjkReduce(false, false, 4u, localPointB, sep, normal, 5, 0x1f);
    numContacts = pxgWriteContactsWgsl(manifoldNormalPen, manifoldA, manifoldB, result,
        localPointA, localPointB, normal, sep);
}

int pxgGetPolygonIndexFromLocalWitnessWgsl(uint polyData_NbPolygons, uint pPolygonPlanes,
    PxgVec3 scale, PxgQuat rot, PxgVec3 witnessPt, PxgVec3 n, float radius, float toleranceLength)
{
    const float margin = radius * 0.01f;
    const float lowerEps = toleranceLength * 1e-2f;
    const float upperEps = toleranceLength * 5e-2f;
    const float tolerance = clamp(margin, lowerEps, upperEps);

    const uint threadIdxInGroup = pxgLaneIndex();

    const PxgVec3 localWitness = pxgShape2Vertex(witnessPt, scale, rot);

    float bestProjection = PXG_MAX_REAL;
    float minDist = PXG_MAX_REAL;
    float maxDist = -PXG_MAX_REAL;
    uint index = 0u;

    for (uint i = threadIdxInGroup; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pxgArenaLdFloat4(pPolygonPlanes + i * 16u);
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };
        const float pd = pxgSchlockPlaneDistance(plane, localWitness);
        const float planeScale = sqrt(pxgMagnitudeSquared(
            pxgShape2Vertex(plane.n, scale, rot)));
        const float toleranceDist = pd >= -tolerance * planeScale ? pd : PXG_MAX_REAL;

        minDist = min(toleranceDist, minDist);
        if (toleranceDist > maxDist)
        {
            maxDist = toleranceDist;
            index = i;
        }
    }

    uint minDistLane;
    minDist = pxgWarpReductionMinLane(minDist, minDistLane);

    if (minDist == PXG_MAX_REAL)
    {
        uint maxDistLane;
        maxDist = pxgWarpReductionMaxLane(maxDist, maxDistLane);
        index = pxgShfl(index, maxDistLane);
        return int(index);
    }

    for (uint i = threadIdxInGroup; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pxgArenaLdFloat4(pPolygonPlanes + i * 16u);
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };
        const float pd = pxgSchlockPlaneDistance(plane, localWitness);
        const float planeScale = sqrt(pxgMagnitudeSquared(
            pxgShape2Vertex(plane.n, scale, rot)));
        const float toleranceDist = pd >= -tolerance * planeScale ? pd : PXG_MAX_REAL;

        if (toleranceDist != PXG_MAX_REAL)
        {
            const PxgVec3 planeN = pxgNormalizedDivide(pxgShape2Vertex(plane.n, scale, rot));
            const float proj = pxgDot(planeN, n);

            if (bestProjection > proj)
            {
                index = i;
                bestProjection = proj;
            }
        }
    }

    uint bestProjLane;
    bestProjection = pxgWarpReductionMinLane(bestProjection, bestProjLane);

    index = pxgShfl(index, bestProjLane);

    return int(index);
}

bool pxgIntersectRayPolyhedronWgsl(PxgVec3 a, PxgVec3 dir, uint threadIndexInWarp,
    uint warpIdx, out float tEnter, out float tExit)
{
    const float eps = 1e-7f;
    float tFirst = 0.0f;
    float tLast = PXG_MAX_REAL;

    const uint pPolygonPlanes1 = pxgCollideScratch[warpIdx].convexPtr1 +
        32u + 16u * pxgCollideScratch[warpIdx].nbVertices1;

    const uint nbPolygons = pxgCollideScratch[warpIdx].nbPolygons1;

    for (uint i = 0u; i < nbPolygons; i += PXG_WARP_SIZE)
    {
        const uint k = i + threadIndexInWarp;

        bool separation = false;

        if (k < nbPolygons)
        {
            const float4 plane = pxgArenaLdFloat4(pPolygonPlanes1 + k * 16u);
            const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
            const float d = plane.w;

            const float denominator = pxgDot(n, dir);
            const float distToPlane = pxgDot(n, a) + d;

            if (abs(denominator) < eps)
            {
                separation = distToPlane > 0.0f;
            }
            else
            {
                const float tTemp = -distToPlane / denominator;

                const bool con = 0.0f > denominator;
                const bool con0 = tTemp > tFirst;
                const bool con1 = tLast > tTemp;

                tFirst = (con && con0) ? tTemp : tFirst;
                tLast = (con1 && (!con)) ? tTemp : tLast;
            }
        }

        if (pxgAny(separation))
            return false;

        tFirst = pxgWarpReductionMax(tFirst);
        tLast = pxgWarpReductionMin(tLast);

        if (tFirst > tLast)
            return false;
    }

    tEnter = tFirst;
    tExit = tLast;

    return true;
}

uint pxgGeneratedFaceContactsWgsl(uint warpIdx, uint threadIndexInWarp)
{
    float tEnter = 0.0f;
    float tExit = 0.0f;
    const float inflatedRadius = pxgCollideScratch[warpIdx].contactDistance;
    const PxgVec3 dir = -pxgCollideScratch[warpIdx].gjkOutput.direction;

    const PxgVec3 vertexSpaceDir = pxgShape2Vertex(-dir, pxgCollideScratch[warpIdx].scale1,
        pxgCollideScratch[warpIdx].rot1);
    const PxgVec3 p0 = pxgShape2Vertex(pxgCollideScratch[warpIdx].vA[0],
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
    const PxgVec3 p1 = pxgShape2Vertex(pxgCollideScratch[warpIdx].vA[1],
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);

    uint numContacts = 0u;

    if (pxgIntersectRayPolyhedronWgsl(p0, vertexSpaceDir, threadIndexInWarp, warpIdx, tEnter, tExit) &&
        inflatedRadius >= tEnter)
    {
        if (threadIndexInWarp == 0u)
        {
            const PxgVec3 localVa = pxgCollideScratch[warpIdx].vA[0];
            const PxgVec3 va = pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, localVa);
            const PxgVec3 vb = pxgCollideScratch[warpIdx].vA[0] - dir * tEnter;
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsA + numContacts * 16u,
                float4(va.x, va.y, va.z, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsB + numContacts * 16u,
                float4(vb.x, vb.y, vb.z, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen + numContacts * 16u,
                float4(dir.x, dir.y, dir.z, tEnter));
        }
        numContacts++;
    }

    if (pxgIntersectRayPolyhedronWgsl(p1, vertexSpaceDir, threadIndexInWarp, warpIdx, tEnter, tExit) &&
        inflatedRadius >= tEnter)
    {
        if (threadIndexInWarp == 0u)
        {
            const PxgVec3 localVa = pxgCollideScratch[warpIdx].vA[1];
            const PxgVec3 va = pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, localVa);
            const PxgVec3 vb = pxgCollideScratch[warpIdx].vA[1] - dir * tEnter;
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsA + numContacts * 16u,
                float4(va.x, va.y, va.z, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsB + numContacts * 16u,
                float4(vb.x, vb.y, vb.z, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen + numContacts * 16u,
                float4(dir.x, dir.y, dir.z, tEnter));
        }
        numContacts++;
    }

    return numContacts;
}

uint pxgGeneratedContactsEEContactsWgsl(uint warpIdx, uint threadIndexInWarp,
    uint numContactsIn)
{
    const PxgVec3 normal = pxgCollideScratch[warpIdx].gjkOutput.direction;

    const uint ptr1 = pxgCollideScratch[warpIdx].convexPtr1;
    const uint nv1 = pxgCollideScratch[warpIdx].nbVertices1;
    const uint nbPolygons = pxgCollideScratch[warpIdx].nbPolygons1;
    const uint ne1 = pxgCollideScratch[warpIdx].nbEdges1;

    const uint pPolygonPlanes1 = ptr1 + 32u + 16u * nv1;
    const uint vRef8NbVertsMinIndex1 = pPolygonPlanes1 + 16u * nbPolygons;
    const uint polyData1_vertexData8 = ptr1 + 32u + 16u * nv1 + 20u * nbPolygons + 6u * ne1 + 3u * nv1;

    const int bestPlaneBIdx = pxgGetPolygonIndexFromLocalWitnessWgsl(nbPolygons, pPolygonPlanes1,
        pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1,
        pxgCollideScratch[warpIdx].gjkOutput.closestPointB, normal,
        pxgCollideScratch[warpIdx].inSphereRadius1, pxgCollideScratch[warpIdx].toleranceLength);

    const uint polyDesc1 = pxgArenaU(vRef8NbVertsMinIndex1 + uint(bestPlaneBIdx) * 4u);
    const uint nbVerts = pxgGetNbVerts(polyDesc1);
    const uint vRef1 = pxgGetVRef8(polyDesc1);

    const float inflatedRadius = pxgCollideScratch[warpIdx].contactDistance;

    uint numContacts = numContactsIn;

    for (uint i = 0u; i < nbVerts; i += PXG_WARP_SIZE)
    {
        const uint start = i + threadIndexInWarp;
        PxgVec3 localPointA = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 localPointB = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec4 localNormalPen = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        bool hasContacts = false;
        if (start < nbVerts)
        {
            const uint end = (start + 1u) % nbVerts;

            const PxgVec3 v0 = pxgCollideScratch[warpIdx].vB[pxgArenaLdU8(polyData1_vertexData8 + vRef1 + start)];
            const PxgVec3 v1 = pxgCollideScratch[warpIdx].vB[pxgArenaLdU8(polyData1_vertexData8 + vRef1 + end)];

            hasContacts = pxgGenerateEE(pxgCollideScratch[warpIdx].vA[0],
                pxgCollideScratch[warpIdx].vA[1], normal, v0, v1,
                pxgCollideScratch[warpIdx].aToB, inflatedRadius, localPointA, localPointB,
                localNormalPen);
        }

        const uint mask = pxgBallot(hasContacts);

        if (hasContacts)
        {
            const uint offset = pxgWarpScanExclusiveMask(mask, pxgLaneIndex());
            if (offset < 4u)
            {
                pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsA + (numContacts + offset) * 16u,
                    float4(localPointA.x, localPointA.y, localPointA.z, 0.0f));
                pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsB + (numContacts + offset) * 16u,
                    float4(localPointB.x, localPointB.y, localPointB.z, 0.0f));
                pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen + (numContacts + offset) * 16u,
                    float4(-localNormalPen.x, -localNormalPen.y, -localNormalPen.z, -localNormalPen.w));
            }
        }
        numContacts = min(numContacts + countbits(mask), 4u);
    }

    return numContacts;
}

bool pxgGenerateConvexContactsWgsl(uint warpIdx, inout uint numManifoldContacts)
{
    const PxgVec3 normal = pxgCollideScratch[warpIdx].gjkOutput.direction;

    const uint ptr0 = pxgCollideScratch[warpIdx].convexPtr0;
    const uint nv0 = pxgCollideScratch[warpIdx].nbVertices0;
    const uint np0 = pxgCollideScratch[warpIdx].nbPolygons0;
    const uint ne0 = pxgCollideScratch[warpIdx].nbEdges0;
    const uint pPolygonPlanes0 = ptr0 + 32u + 16u * nv0;
    const uint vRef8NbVertsMinIndex0 = pPolygonPlanes0 + 16u * np0;
    const uint polyData0_vertexData8 = ptr0 + 32u + 16u * nv0 + 20u * np0 + 6u * ne0 + 3u * nv0;

    const uint ptr1 = pxgCollideScratch[warpIdx].convexPtr1;
    const uint nv1 = pxgCollideScratch[warpIdx].nbVertices1;
    const uint np1 = pxgCollideScratch[warpIdx].nbPolygons1;
    const uint ne1 = pxgCollideScratch[warpIdx].nbEdges1;
    const uint pPolygonPlanes1 = ptr1 + 32u + 16u * nv1;
    const uint vRef8NbVertsMinIndex1 = pPolygonPlanes1 + 16u * np1;
    const uint polyData1_vertexData8 = ptr1 + 32u + 16u * nv1 + 20u * np1 + 6u * ne1 + 3u * nv1;

    const PxgVec3 witnessA = pxgCollideScratch[warpIdx].gjkOutput.closestPointA;
    const PxgVec3 witnessB = pxgCollideScratch[warpIdx].gjkOutput.closestPointB;

    PxgVec3 localNor = pxgVec3(0.0f, 0.0f, 0.0f);
    if (pxgWgUniformB(numManifoldContacts != 0u))
    {
        localNor = pxgCalculateLocalNormalWgsl(
            pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen,
            numManifoldContacts);
    }

    pxgAddManifoldPointWgsl(pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, witnessA), witnessB,
        -normal, pxgDot(witnessB - witnessA, normal),
        pxgCollideScratch[warpIdx].replaceBreakingThreshold,
        pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen,
        pxgCollideScratch[warpIdx].manifoldContactPointsA,
        pxgCollideScratch[warpIdx].manifoldContactPointsB, numManifoldContacts);

    const bool fullContactGen = (pxgCollideScratch[warpIdx].initialNbContacts > 1u) ||
        (0.707106781f > pxgDot(localNor, -normal)) || (numManifoldContacts < 4u);

    if (pxgWgUniformB(fullContactGen))
    {
        const PxgVec3 normalIn0 = pxgQuatRotateInv(pxgCollideScratch[warpIdx].aToB.q, -normal);
        const int bestPlaneAIdx = pxgGetPolygonIndexFromLocalWitnessWgsl(
            np0, pPolygonPlanes0,
            pxgCollideScratch[warpIdx].scale0, pxgCollideScratch[warpIdx].rot0,
            pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB,
                pxgCollideScratch[warpIdx].gjkOutput.closestPointA),
            normalIn0, pxgCollideScratch[warpIdx].inSphereRadius0,
            pxgCollideScratch[warpIdx].toleranceLength);

        const int bestPlaneBIdx = pxgGetPolygonIndexFromLocalWitnessWgsl(
            np1, pPolygonPlanes1,
            pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1,
            pxgCollideScratch[warpIdx].gjkOutput.closestPointB, normal,
            pxgCollideScratch[warpIdx].inSphereRadius1,
            pxgCollideScratch[warpIdx].toleranceLength);

        const float4 referencePolygon = pxgArenaLdFloat4(pPolygonPlanes1 + uint(bestPlaneBIdx) * 16u);
        PxgSchlockPlane referencePolygon_plane;
        {
            const PxgVec3 unnormalized = pxgShape2Vertex(
                pxgVec3(referencePolygon.x, referencePolygon.y, referencePolygon.z),
                pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
            const float len = sqrt(pxgMagnitudeSquared(unnormalized));
            referencePolygon_plane.n = unnormalized / len;
            referencePolygon_plane.d = referencePolygon.w / len;
        }

        const float4 incidentPolygon = pxgArenaLdFloat4(pPolygonPlanes0 + uint(bestPlaneAIdx) * 16u);
        PxgSchlockPlane incidentPolygon_plane;
        {
            const PxgVec3 unnormalized = pxgShape2Vertex(
                pxgVec3(incidentPolygon.x, incidentPolygon.y, incidentPolygon.z),
                pxgCollideScratch[warpIdx].scale0, pxgCollideScratch[warpIdx].rot0);
            const float len = sqrt(pxgMagnitudeSquared(unnormalized));
            incidentPolygon_plane.n = unnormalized / len;
            incidentPolygon_plane.d = incidentPolygon.w / len;
        }

        const float referenceProject = abs(pxgDot(referencePolygon_plane.n, normal));
        const float incidentProject = abs(pxgDot(incidentPolygon_plane.n, normalIn0));

        const uint polyDesc0 = pxgArenaU(vRef8NbVertsMinIndex0 + uint(bestPlaneAIdx) * 4u);
        const uint polyDesc1 = pxgArenaU(vRef8NbVertsMinIndex1 + uint(bestPlaneBIdx) * 4u);

        incidentPolygon_plane.n = pxgQuatRotate(pxgCollideScratch[warpIdx].aToB.q,
            incidentPolygon_plane.n);
        incidentPolygon_plane.d = incidentPolygon_plane.d -
            pxgDot(pxgCollideScratch[warpIdx].aToB.p, incidentPolygon_plane.n);

        const float orthoEps = 1e-6f;

        if (pxgWgUniformB(abs(pxgDot(normal, referencePolygon_plane.n)) >= orthoEps &&
            abs(pxgDot(normal, incidentPolygon_plane.n)) >= orthoEps))
        {
            const uint tI = pxgLaneIndex();
            PxgVec3 verts0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 verts1 = pxgVec3(0.0f, 0.0f, 0.0f);

            if (tI < pxgGetNbVerts(polyDesc0))
            {
                verts0 = pxgCollideScratch[warpIdx].vA[pxgArenaLdU8(polyData0_vertexData8 + pxgGetVRef8(polyDesc0) + tI)];
            }

            if (tI < pxgGetNbVerts(polyDesc1))
            {
                verts1 = pxgCollideScratch[warpIdx].vB[pxgArenaLdU8(polyData1_vertexData8 + pxgGetVRef8(polyDesc1) + tI)];
            }

            if (pxgWgUniformB(referenceProject > incidentProject))
            {
                const int nbContacts = pxgPolyClip(referencePolygon_plane, verts1,
                    pxgGetNbVerts(polyDesc1), incidentPolygon_plane, verts0,
                    pxgGetNbVerts(polyDesc0), referencePolygon_plane.n,
                    pxgCollideScratch[warpIdx].contactDistance, warpIdx);

                pxgWaveBarrier();

                if (nbContacts != 0)
                {
                    PxgVec3 pb = pxgVec3(0.0f, 0.0f, 0.0f);
                    float sep = 0.0f;

                    if (tI < uint(nbContacts))
                    {
                        pb = pxgCollideTempContacts[warpIdx].pos[tI];
                        sep = pxgCollideTempContacts[warpIdx].sep[tI];
                    }

                    int mask = (1 << nbContacts) - 1;

                    if (nbContacts > 4)
                        mask = pxgGjkReduce(false, false, 4u, pb, sep, referencePolygon_plane.n,
                            nbContacts, mask);

                    const PxgVec3 pa = pb + referencePolygon_plane.n * sep;

                    numManifoldContacts = pxgWriteContactsWgsl(
                        pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen,
                        pxgCollideScratch[warpIdx].manifoldContactPointsA,
                        pxgCollideScratch[warpIdx].manifoldContactPointsB, mask,
                        pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, pa), pb,
                        referencePolygon_plane.n, sep);

                    return true;
                }
            }
            else
            {
                const PxgSchlockPlane referencePlane = incidentPolygon_plane;
                const PxgSchlockPlane incidentPlane = referencePolygon_plane;

                const int nbContacts = pxgPolyClip(referencePlane, verts0,
                    pxgGetNbVerts(polyDesc0), incidentPlane, verts1,
                    pxgGetNbVerts(polyDesc1), referencePlane.n,
                    pxgCollideScratch[warpIdx].contactDistance, warpIdx);

                pxgWaveBarrier();

                if (nbContacts != 0)
                {
                    PxgVec3 pa = pxgVec3(0.0f, 0.0f, 0.0f);
                    float sep = 0.0f;

                    if (tI < uint(nbContacts))
                    {
                        pa = pxgCollideTempContacts[warpIdx].pos[tI];
                        sep = pxgCollideTempContacts[warpIdx].sep[tI];
                    }

                    int mask = (1 << nbContacts) - 1;

                    if (nbContacts > 4)
                        mask = pxgGjkReduce(false, false, 4u, pa, sep, referencePlane.n, nbContacts,
                            mask);

                    const PxgVec3 pb = pa + referencePlane.n * sep;

                    numManifoldContacts = pxgWriteContactsWgsl(
                        pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen,
                        pxgCollideScratch[warpIdx].manifoldContactPointsA,
                        pxgCollideScratch[warpIdx].manifoldContactPointsB, mask,
                        pxgTransformInvPoint(pxgCollideScratch[warpIdx].aToB, pa), pb,
                        -referencePlane.n, sep);

                    return true;
                }
            }
        }
    }

    return true;
}

bool pxgCollideWgsl(uint pVertices0, uint pVertices1, float4 localV0, float4 localV1,
    uint useLocalVerts, inout uint persistentContactManifoldMoreDataW,
    inout uint numManifoldContacts, uint warpIdx, bool flip)
{
    const uint tI = pxgLaneIndex();
    const float convergenceRatio = 1.0f - 0.000225f;

    for (uint i = tI; i < pxgCollideScratch[warpIdx].nbVertices0; i += PXG_WARP_SIZE)
    {
        const float4 f = useLocalVerts != 0u ? (i == 0u ? localV0 : localV1) : pxgArenaLdFloat4(pVertices0 + i * 16u);
        pxgCollideScratch[warpIdx].vA[i] = pxgTransformPoint(pxgCollideScratch[warpIdx].aToB,
            pxgVertex2Shape(pxgVec3(f.x, f.y, f.z), pxgCollideScratch[warpIdx].scale0,
                pxgCollideScratch[warpIdx].rot0));
    }
    for (uint i = tI; i < pxgCollideScratch[warpIdx].nbVertices1; i += PXG_WARP_SIZE)
    {
        const float4 f = pxgArenaLdFloat4(pVertices1 + i * 16u);
        pxgCollideScratch[warpIdx].vB[i] = pxgVertex2Shape(pxgVec3(f.x, f.y, f.z),
            pxgCollideScratch[warpIdx].scale1, pxgCollideScratch[warpIdx].rot1);
    }

    pxgWaveBarrier();

    const uint numManifoldWarmStartPoints = pxgShfl(persistentContactManifoldMoreDataW, 13u);
    const uint warmStartAIndices = pxgShfl(persistentContactManifoldMoreDataW, 14u);
    const uint warmStartBIndices = pxgShfl(persistentContactManifoldMoreDataW, 15u);

    if (tI < numManifoldWarmStartPoints)
    {
        const uint aIndex = (warmStartAIndices >> (tI << 3)) & 0xFFu;
        const uint bIndex = (warmStartBIndices >> (tI << 3)) & 0xFFu;

        PxgSchlockCachedVertex cv;
        cv.v = pxgCollideScratch[warpIdx].vA[aIndex] - pxgCollideScratch[warpIdx].vB[bIndex];
        cv.indices = pxgSchlockEncodeIndices(aIndex, bIndex);
        pxgCollideScratch[warpIdx].cachedData.vertices[tI] = cv;
    }

    if (tI == 0u)
        pxgCollideScratch[warpIdx].cachedData.size = numManifoldWarmStartPoints;

    pxgWaveBarrier();

    PxgVec3 initialDir = pxgVec3(1.0f, 0.0f, 0.0f);

    const PxgVec3 aToB_p = pxgCollideScratch[warpIdx].aToB.p;

    if (pxgMagnitudeSquared(aToB_p) > 0.0f)
        initialDir = aToB_p;

    const uint gjkResult = pxgWgUniform(pxgRunGJK(initialDir, persistentContactManifoldMoreDataW, warpIdx,
        convergenceRatio));

    if (gjkResult == PXG_GJK_RESULT_DISTANT)
        return false;

    const bool anomaly = gjkResult == PXG_GJK_RESULT_CLOSE &&
        pxgDot(pxgCollideScratch[warpIdx].gjkOutput.closestPointDir,
            pxgCollideScratch[warpIdx].gjkOutput.direction) < 0.999f;
    bool separated = gjkResult == PXG_GJK_RESULT_CLOSE;

    if (pxgWgUniformB(!separated || anomaly))
    {
        PxgCollideGjkBuffers ctx;
        ctx.warpIdx = warpIdx;
        uint epaResult = pxgEpa(ctx, pxgCollideScratch[warpIdx].nbVertices0,
            pxgCollideScratch[warpIdx].nbVertices1, convergenceRatio,
            0.5f * (pxgCollideScratch[warpIdx].inSphereRadius0 +
                pxgCollideScratch[warpIdx].inSphereRadius1));

        separated = epaResult == PXG_GJK_RESULT_CLOSE;

        pxgWaveBarrier();

        if (pxgWgUniformB(pxgCollideScratch[warpIdx].gjkOutput.degenerate != 0u))
        {
            pxgCollideScratchClear(warpIdx);

            pxgRunGJK(initialDir, persistentContactManifoldMoreDataW, warpIdx, convergenceRatio);

            epaResult = pxgEpa(ctx, pxgCollideScratch[warpIdx].nbVertices0,
                pxgCollideScratch[warpIdx].nbVertices1, convergenceRatio,
                0.5f * (pxgCollideScratch[warpIdx].inSphereRadius0 +
                    pxgCollideScratch[warpIdx].inSphereRadius1));

            separated = epaResult == PXG_GJK_RESULT_CLOSE;

            pxgWaveBarrier();
        }
    }

    const uint type0Uniform = pxgWgUniform(pxgCollideScratch[warpIdx].type0);
    if (type0Uniform == PXG_GEOMETRY_SPHERE)
    {
        float witnessA = 0.0f;
        float witnessB = 0.0f;
        float normal = 0.0f;
        if (tI < 3u)
        {
            witnessA = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.closestPointA, tI);
            witnessB = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.closestPointB, tI);
            normal = pxgGetVec3Comp(pxgCollideScratch[warpIdx].gjkOutput.direction, tI);
        }
        float sep = (witnessB - witnessA) * normal;
        sep = pxgShfl(sep, 0u) + pxgShfl(sep, 1u) + pxgShfl(sep, 2u);

        const PxgVec3 wb = pxgCollideScratch[warpIdx].gjkOutput.closestPointB;
        const PxgVec3 dir = pxgCollideScratch[warpIdx].gjkOutput.direction;
        if (tI == 0u)
        {
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsA,
                float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsB,
                float4(wb.x, wb.y, wb.z, 0.0f));
            pxgArenaStFloat4(pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen,
                float4(-dir.x, -dir.y, -dir.z, sep));
        }

        numManifoldContacts = 1u;
    }
    else if (type0Uniform == PXG_GEOMETRY_CAPSULE)
    {
        uint numContacts = pxgGeneratedFaceContactsWgsl(warpIdx, tI);

        if (numContacts < 2u)
            numContacts = pxgGeneratedContactsEEContactsWgsl(warpIdx, tI, numContacts);

        numManifoldContacts = numContacts;
    }
    else
    {
        pxgGenerateConvexContactsWgsl(warpIdx, numManifoldContacts);
    }

    return true;
}

void pxgWriteContactsToStream4threadsWgsl(uint numTests, uint insertAveragePoint,
    uint contactStream, uint2 startContactPoints, uint2 startContactForces,
    uint contactBytesLimit, uint forceBytesLimit,
    uint patchAndContactCounters, uint cmInputs,
    uint cmOutputs, uint cmManifolds, uint shapes,
    uint transformCache, uint contactDistance,
    uint warpIdx, uint threadIdxX, uint warpBeg,
    out PxgSavedAvgNorms savedNorms)
{
    const uint numElemsPerIteration = PXG_WARP_SIZE / 4u;
    const uint groupId4 = threadIdxX / 4u;
    const uint tidInGroup = threadIdxX % 4u;
    savedNorms.n0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n2 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    savedNorms.n3 = float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (uint baseOffs = 0u; baseOffs < PXG_WARP_SIZE; baseOffs += numElemsPerIteration)
    {
        const uint elementGlobalIndex = warpBeg + baseOffs + groupId4;
        PxgTransform t1 = pxgTransformIdentity();
        float contactDist = 0.0f;
        uint type0 = 0u;
        uint type1 = 0u;
        float radius = 0.0f;

        bool flip = false;

        if (elementGlobalIndex < numTests)
        {
            const PxgContactManagerInput input = pxgArenaLdContactManagerInputGjk(cmInputs + elementGlobalIndex * 16u);
            const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(shapes + input.shapeRef0 * 48u);
            const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(shapes + input.shapeRef1 * 48u);

            type0 = shape0.type;
            type1 = shape1.type;

            const uint materialIndex0 = shape0.materialIndex;
            const uint materialIndex1 = shape1.materialIndex;

            uint transformCacheRef0 = input.transformCacheRef0;
            uint transformCacheRef1 = input.transformCacheRef1;

            PxgVec3 scale0 = shape0.scale.scale;
            PxgVec3 scale1 = shape1.scale.scale;

            flip = (type1 < type0);

            if (flip)
            {
                pxgSwapU32(type0, type1);
                pxgSwapVec3(scale0, scale1);
                pxgSwapU32(transformCacheRef0, transformCacheRef1);
            }

            if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
                radius = scale0.y;

            t1 = pxgArenaLdTransform(transformCache + transformCacheRef1 * 32u);
            contactDist = pxgArenaF(contactDistance + transformCacheRef0 * 4u) +
                pxgArenaF(contactDistance + transformCacheRef1 * 4u);

            if (tidInGroup == 0u)
            {
                pxgFinishContactsScratch[warpIdx].materialUnion[baseOffs + groupId4] = materialIndex0 & 0xffffu;
                pxgFinishContactsScratch[warpIdx].materialUnion2[baseOffs + groupId4] = materialIndex1 & 0xffffu;
            }
        }

        const uint manifoldAddr = cmManifolds + elementGlobalIndex * 256u;
        const uint manifoldNormalPen = manifoldAddr;
        const uint manifoldB = manifoldAddr + 2u * PXG_MAX_PCM_CONTACTS * 16u;

        uint numManifoldContacts = 0u;

        if (elementGlobalIndex < numTests)
        {
            numManifoldContacts = pxgArenaU(manifoldAddr + 240u);
            pxgArenaSetU(manifoldAddr + 240u, numManifoldContacts & ~0x80000000u);

            if ((numManifoldContacts & 0x80000000u) != 0u)
                numManifoldContacts = 0u;
        }

        float4 normPen = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (tidInGroup < numManifoldContacts)
            normPen = pxgArenaLdFloat4(manifoldNormalPen + tidInGroup * 16u);

        PxgVec3 avgNorm;
        avgNorm.x = normPen.x + pxgShflXor(normPen.x, 2u);
        avgNorm.x += pxgShflXor(avgNorm.x, 1u);
        avgNorm.y = normPen.y + pxgShflXor(normPen.y, 2u);
        avgNorm.y += pxgShflXor(avgNorm.y, 1u);
        avgNorm.z = normPen.z + pxgShflXor(normPen.z, 2u);
        avgNorm.z += pxgShflXor(avgNorm.z, 1u);

        const float magSq = pxgMagnitudeSquared(avgNorm);

        if (magSq >= 1e-5f)
            avgNorm = avgNorm / sqrt(magSq);
        else
            avgNorm = pxgVec3(normPen.x, normPen.y, normPen.z);

        avgNorm = pxgQuatRotate(t1.q, avgNorm);

        if (flip)
            avgNorm = -avgNorm;

        if (tidInGroup == 0u)
        {
            pxgFinishContactsScratch[warpIdx].normx[baseOffs + groupId4] = asuint(avgNorm.x);
            pxgFinishContactsScratch[warpIdx].normy[baseOffs + groupId4] = asuint(avgNorm.y);
            pxgFinishContactsScratch[warpIdx].normz[baseOffs + groupId4] = asuint(avgNorm.z);
        }
        {
            const float4 packed = float4(avgNorm.x, avgNorm.y, avgNorm.z, 0.0f);
            const uint iter = baseOffs / numElemsPerIteration;
            if (iter == 0u) savedNorms.n0 = packed;
            else if (iter == 1u) savedNorms.n1 = packed;
            else if (iter == 2u) savedNorms.n2 = packed;
            else savedNorms.n3 = packed;
        }

        float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

        if (tidInGroup < numManifoldContacts)
        {
            const float sep = normPen.w - radius;

            pointB = pxgArenaLdFloat4(manifoldB + tidInGroup * 16u);

            const PxgVec3 p = pxgTransformPoint(t1, pxgVec3(pointB.x, pointB.y, pointB.z));
            pointB = float4(p.x, p.y, p.z, sep);
        }

        const bool keepPt = (elementGlobalIndex < numTests) && (pointB.w <= contactDist);
        const uint keepContactW = pxgBallot(keepPt);
        numManifoldContacts = countbits(keepContactW & (0xFu << (threadIdxX & ~0x3u)));

        const uint extraContactsW = pxgBallot(elementGlobalIndex < numTests && tidInGroup == 0u &&
            insertAveragePoint != 0u && numManifoldContacts > 1u);

        uint contactByteOffset = 0xFFFFFFFFu;
        uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

        if (threadIdxX == 0u)
        {
            const uint totalContacts = countbits(keepContactW) + countbits(extraContactsW);

            if (totalContacts != 0u)
            {
                contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * totalContacts);
                forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * totalContacts);

                if ((contactByteOffset + 16u * totalContacts) >= contactBytesLimit)
                {
                    pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
                    contactByteOffset = 0xFFFFFFFFu;
                }
                else if ((forceAndIndiceByteOffset + 4u * totalContacts) >= forceBytesLimit)
                {
                    pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
                    forceAndIndiceByteOffset = 0xFFFFFFFFu;
                }
            }
        }

        contactByteOffset = pxgShfl(contactByteOffset, 0u);
        forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

        float4 avgPt = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (insertAveragePoint != 0u)
        {
            if (tidInGroup < numManifoldContacts)
                avgPt = pointB;

            avgPt.x += pxgShflXor(avgPt.x, 2u);
            avgPt.x += pxgShflXor(avgPt.x, 1u);
            avgPt.y += pxgShflXor(avgPt.y, 2u);
            avgPt.y += pxgShflXor(avgPt.y, 1u);
            avgPt.z += pxgShflXor(avgPt.z, 2u);
            avgPt.z += pxgShflXor(avgPt.z, 1u);
            avgPt.w += pxgShflXor(avgPt.w, 2u);
            avgPt.w += pxgShflXor(avgPt.w, 1u);
        }

        if (contactByteOffset != 0xFFFFFFFFu)
        {
            const uint mask = (1u << threadIdxX) - 1u;
            const uint byteOffset = countbits(keepContactW & mask) + countbits(extraContactsW & mask);
            contactByteOffset += 16u * byteOffset;
            forceAndIndiceByteOffset += 4u * byteOffset;

            uint offset = 0u;
            if (insertAveragePoint != 0u && numManifoldContacts > 1u && tidInGroup == 0u &&
                elementGlobalIndex < numTests)
            {
                avgPt = avgPt / float(numManifoldContacts);
                pxgArenaStFloat4(contactStream + contactByteOffset, avgPt);
                offset += 16u;
            }

            if (keepPt)
                pxgArenaStFloat4(contactStream + contactByteOffset + offset, pointB);
        }
        else
        {
            numManifoldContacts = 0u;
        }

        if (tidInGroup == 0u)
        {
            if (numManifoldContacts == 0u)
            {
                contactByteOffset = 0xFFFFFFFFu;
                forceAndIndiceByteOffset = 0xFFFFFFFFu;
            }
            if (elementGlobalIndex < numTests)
            {
                const uint outAddr = cmOutputs + elementGlobalIndex * 48u;
                pxgArenaStUint2(outAddr + 8u, contactByteOffset == 0xFFFFFFFFu
                    ? uint2(0u, 0u) : pxgAddU64(startContactPoints, contactByteOffset));
                pxgArenaStUint2(outAddr + 16u, forceAndIndiceByteOffset == 0xFFFFFFFFu
                    ? uint2(0u, 0u) : pxgAddU64(startContactForces, forceAndIndiceByteOffset));
            }
            pxgFinishContactsScratch[warpIdx].contactUnion[baseOffs + groupId4] =
                (numManifoldContacts + ((numManifoldContacts > 1u && insertAveragePoint != 0u) ? 1u : 0u)) << 16u;
        }
    }
}
#endif

groupshared PxgFinishContactsWarpScratch pxgFinishContactsScratch[PXG_NP_FINISH_CONTACTS_BLOCK /
    PXG_WARP_SIZE];

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void finishContactsKernel(uint numTests, uint cmInputs,
    uint cmOutputs, uint cmManifolds, uint shapes,
    uint transformCache, uint contactDistance, uint materials,
    uint contactStream, uint patchStream, uint insertAveragePoint,
    uint patchAndContactCounters, uint touchChangeFlags,
    uint patchChangeFlags, uint2 startContactPatches, uint2 startContactPoints,
    uint2 startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lane = groupThreadId.x;

    for (uint warpIdx = 0u; warpIdx < 4u; ++warpIdx)
    {
        const uint warpBeg = (groupId.x * 4u + warpIdx) * 32u;
        if (warpBeg >= numTests)
            continue;

        const uint elementGlobalIndex = warpBeg + lane;

        PxgSavedAvgNorms savedNorms;
        pxgWriteContactsToStream4threadsWgsl(numTests, insertAveragePoint, contactStream,
            startContactPoints, startContactForces, contactBytesLimit, forceBytesLimit,
            patchAndContactCounters, cmInputs, cmOutputs, cmManifolds, shapes, transformCache,
            contactDistance, warpIdx, lane, warpBeg, savedNorms);

        pxgFinishContactsScratch[warpIdx].contactUnion[lane] &= 0xffff0000u;

        GroupMemoryBarrierWithGroupSync();

        const uint contactUnionLocal = pxgFinishContactsScratch[warpIdx].contactUnion[lane];
        uint nbContacts = elementGlobalIndex < numTests ? ((contactUnionLocal >> 16) & 0xffu) : 0u;

        const uint outAddr = cmOutputs + elementGlobalIndex * 48u;
        uint statusFlags = 0u;
        uint prevPatches = 0u;
        bool previouslyHadTouch = false;

        if (elementGlobalIndex < numTests)
        {
            const uint allflags = pxgArenaU(outAddr + 32u);
            const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
            statusFlags = oldStatusFlags & (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= (nbContacts != 0u) ? PXG_CM_eHAS_TOUCH : PXG_CM_eHAS_NO_TOUCH;

            prevPatches = pxgU16High(pxgU32Low(allflags));
            previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
            const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;

            const uint numPatches = nbContacts != 0u ? 1u : 0u;
            const bool currentlyHasTouch = nbContacts != 0u;
            const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);

            pxgArenaSetU(touchChangeFlags + elementGlobalIndex * 4u, change ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + elementGlobalIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);

            pxgArenaSetU(outAddr + 32u,
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u)));
            pxgArenaStU16(outAddr + 36u, nbContacts);
        }

        uint patchMask = pxgBallot(nbContacts > 0u);
        uint patchIndex = 0xFFFFFFFFu;

        if (patchMask != 0u && lane == PXG_WARP_SIZE - 1u)
        {
            const uint totalSz = 64u * countbits(patchMask);
            patchIndex = pxgArenaAtomicAddU(patchAndContactCounters + 0u, totalSz);

            if ((patchIndex + totalSz) > patchBytesLimit)
            {
                pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_PATCH_BUFFER);
                patchIndex = 0xFFFFFFFFu;
            }
        }

        patchIndex = pxgShfl(patchIndex, PXG_WARP_SIZE - 1u);

        if (patchIndex == 0xFFFFFFFFu && patchMask != 0u)
        {
            patchMask = 0u;
            pxgFinishContactsScratch[warpIdx].contactUnion[lane] &= 0x0000ffffu;

            if (elementGlobalIndex < numTests)
            {
                statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                statusFlags |= PXG_CM_eHAS_NO_TOUCH;

                pxgArenaSetU(outAddr + 32u, pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u));
                pxgArenaStU16(outAddr + 36u, 0u);

                pxgArenaSetU(touchChangeFlags + elementGlobalIndex * 4u, previouslyHadTouch ? 1u : 0u);
                pxgArenaSetU(patchChangeFlags + elementGlobalIndex * 4u, prevPatches != 0u ? 1u : 0u);
            }
        }

        if (elementGlobalIndex < numTests)
        {
            if (patchIndex != 0xFFFFFFFFu && nbContacts > 0u)
            {
                pxgArenaStUint2(outAddr + 0u, pxgAddU64(startContactPatches,
                    patchIndex + 64u * countbits(patchMask & ((1u << lane) - 1u))));
            }
            else
            {
                pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));
            }
        }

        float restitution = 0.0f;
        float dynamicFriction = 0.0f;
        float staticFriction = 0.0f;
        float damping = 0.0f;
        uint materialFlags = 0u;
        uint materialIndex0 = 0u;
        uint materialIndex1 = 0u;

        if (elementGlobalIndex < numTests)
        {
            materialIndex0 = pxgFinishContactsScratch[warpIdx].materialUnion[lane] & 0xffffu;
            materialIndex1 = pxgFinishContactsScratch[warpIdx].materialUnion2[lane] & 0xffffu;
            pxgCombineMaterialsIndexedWgsl(materials, materialIndex0, materialIndex1, staticFriction,
                dynamicFriction, restitution, materialFlags, damping);
        }

        const uint contactUnionWithFlags =
            (contactUnionLocal & 0x00ffffffu) | ((materialFlags & 0xffu) << 24);
        pxgFinishContactsScratch[warpIdx].restitution[lane] = asuint(restitution);
        pxgFinishContactsScratch[warpIdx].dynamicFriction[lane] = asuint(dynamicFriction);
        pxgFinishContactsScratch[warpIdx].staticFriction[lane] = asuint(staticFriction);
        pxgFinishContactsScratch[warpIdx].damping[lane] = asuint(damping);
        pxgFinishContactsScratch[warpIdx].contactUnion[lane] = contactUnionWithFlags;

        GroupMemoryBarrierWithGroupSync();

        if ((patchMask & (1u << lane)) != 0u && patchIndex != 0xFFFFFFFFu)
        {
            const PxgVec3 norm = pxgVec3(
                asfloat(pxgFinishContactsScratch[warpIdx].normx[lane]),
                asfloat(pxgFinishContactsScratch[warpIdx].normy[lane]),
                asfloat(pxgFinishContactsScratch[warpIdx].normz[lane]));
            const uint patchAddr = patchStream + patchIndex +
                64u * countbits(patchMask & ((1u << lane) - 1u));
            pxgStoreContactPatchWgsl(patchAddr, norm, nbContacts, 0u,
                staticFriction, dynamicFriction, damping, restitution,
                materialIndex0, materialIndex1, materialFlags, 0u);
        }

        GroupMemoryBarrierWithGroupSync();
    }
}
#else

[shader("compute")]
[numthreads(32, 4, 1)]
void finishContactsKernel(uint numTests, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgPersistentContactManifold* cmManifolds, PxgShape* shapes,
    PxsCachedTransform* transformCache, float* contactDistance, PxsMaterialData* materials,
    uint8_t* contactStream, uint8_t* patchStream, uint insertAveragePoint,
    PxgPatchAndContactCounters* patchAndContactCounters, uint* touchChangeFlags,
    uint* patchChangeFlags, uint8_t* startContactPatches, uint8_t* startContactPoints,
    uint8_t* startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint warpIdx = groupThreadId.y;

    PxgSavedAvgNorms savedNorms;
    pxgWriteContactsToStream4threads(numTests, insertAveragePoint, contactStream, startContactPoints,
        startContactForces, contactBytesLimit, forceBytesLimit, patchAndContactCounters, cmInputs,
        cmOutputs, cmManifolds, shapes, transformCache, contactDistance, warpIdx, groupThreadId,
        groupId, groupDim, savedNorms);

    pxgFinishContactsScratch[warpIdx].contactUnion[groupThreadId.x] &= 0xffff0000u;
    pxgFinishContactsScratch[warpIdx].materialUnion[groupThreadId.x] &= 0xffff0000u;

    GroupMemoryBarrierWithGroupSync();

    const uint elementGlobalIndex = groupThreadId.x + groupId.x * groupDim.y * groupDim.x +
        groupThreadId.y * groupDim.x;

    const uint contactUnionLocal = pxgFinishContactsScratch[warpIdx].contactUnion[groupThreadId.x];

    uint nbContacts = elementGlobalIndex < numTests
        ? ((contactUnionLocal >> 16) & 0xffu) : 0u;

    uint allflags = 0u;

    if (elementGlobalIndex < numTests)
        allflags = ((uint*)(&((cmOutputs + elementGlobalIndex)->allflagsStart)))[0];

    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (nbContacts != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    // Get out the current number of patches to store as the previous frame's.
    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;

    if (elementGlobalIndex < numTests)
    {
        // Convex-convex has one patch, so touchChange and patchChange are the
        // same.
        const uint numPatches = nbContacts != 0u ? 1u : 0u;

        const bool currentlyHasTouch = nbContacts != 0u;

        const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
        touchChangeFlags[elementGlobalIndex] = change ? 1u : 0u;
        patchChangeFlags[elementGlobalIndex] = (prevPatches != numPatches) ? 1u : 0u;

        ((uint*)(&((cmOutputs + elementGlobalIndex)->allflagsStart)))[0] =
            pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u));
        cmOutputs[elementGlobalIndex].nbContacts = uint16_t(nbContacts);
    }

    uint patchMask = pxgBallot(nbContacts > 0u);
    uint patchIndex = 0xFFFFFFFFu;

    if (patchMask != 0u && groupThreadId.x == PXG_WARP_SIZE - 1u)
    {
        const uint totalSz = 64u * countbits(patchMask);
        patchIndex = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, totalSz);

        if ((patchIndex + totalSz) > patchBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu; // overflow
        }
    }

    patchIndex = pxgShfl(patchIndex, PXG_WARP_SIZE - 1u);

    if (patchIndex == 0xFFFFFFFFu && patchMask != 0u) // overflow
    {
        patchMask = 0u;
        pxgFinishContactsScratch[warpIdx].contactUnion[groupThreadId.x] &= 0x0000ffffu;

        if (elementGlobalIndex < numTests)
        {
            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            ((uint*)(&((cmOutputs + elementGlobalIndex)->allflagsStart)))[0] =
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u);
            cmOutputs[elementGlobalIndex].nbContacts = 0u;

            touchChangeFlags[elementGlobalIndex] = previouslyHadTouch ? 1u : 0u;
            patchChangeFlags[elementGlobalIndex] = prevPatches != 0u ? 1u : 0u;
        }
    }

    if (elementGlobalIndex < numTests && patchIndex != 0xFFFFFFFFu)
    {
        (cmOutputs + elementGlobalIndex)->contactPatches = startContactPatches + patchIndex +
            64u * countbits(patchMask & ((1u << groupThreadId.x) - 1u));
    }

    float restitution = 0.0f;
    float dynamicFriction = 0.0f;
    float staticFriction = 0.0f;
    float damping = 0.0f;
    uint materialFlags = 0u;

    if (elementGlobalIndex < numTests)
    {
        const uint materialIndex0 = pxgFinishContactsScratch[warpIdx].materialUnion[groupThreadId.x] & 0xffffu;
        const uint materialIndex1 = pxgFinishContactsScratch[warpIdx].materialUnion2[groupThreadId.x] & 0xffffu;
        pxgCombineMaterialsIndexed(materials, materialIndex0, materialIndex1, staticFriction,
            dynamicFriction, restitution, materialFlags, damping);
    }

    pxgFinishContactsScratch[warpIdx].restitution[groupThreadId.x] = asuint(restitution);
    pxgFinishContactsScratch[warpIdx].dynamicFriction[groupThreadId.x] = asuint(dynamicFriction);
    pxgFinishContactsScratch[warpIdx].staticFriction[groupThreadId.x] = asuint(staticFriction);
    pxgFinishContactsScratch[warpIdx].damping[groupThreadId.x] = asuint(damping);
    // Recompose from the local captured above rather than re-reading the groupshared word,
    // which the integrated adapter returns stale here.
    const uint contactUnionWithFlags =
        (contactUnionLocal & 0x00ffffffu) | ((materialFlags & 0xffu) << 24);
    pxgFinishContactsScratch[warpIdx].contactUnion[groupThreadId.x] = contactUnionWithFlags;

    GroupMemoryBarrierWithGroupSync();

    pxgWritePatchesToStream4threads(numTests, patchMask, patchIndex, patchStream, warpIdx,
        groupThreadId, contactUnionWithFlags, savedNorms);
}
#endif

// ---------------------------------------------------------------------------
// convexConvexNphase_stage1Kernel

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void convexConvexNphase_stage1Kernel(uint numTests, float toleranceLength,
    uint cmInputs, uint transformCache, uint shapes,
    uint cmManifolds, uint tempKeepPairArray,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint threadIdxX = groupThreadId.x;
    const uint tidInGroup = threadIdxX & 3u;

    for (uint warpIdx = 0u; warpIdx < 4u; ++warpIdx)
    {
        const uint warpPairBase = (groupId.x * 4u + warpIdx) * 8u;
        if (warpPairBase >= numTests)
            continue;

        const uint globalElementIndex = warpPairBase + (threadIdxX >> 2u);
        const bool pairActive = globalElementIndex < numTests;

        float minMargin = 0.0f;
        PxgVec3 extents0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 extents1 = pxgVec3(0.0f, 0.0f, 0.0f);
        uint type0 = 0u;
        PxgTransform t0 = pxgTransformIdentity();
        PxgTransform t1 = pxgTransformIdentity();
        PxgTransform aToB = pxgTransformIdentity();

        if (pairActive)
        {
            const PxgContactManagerInput input = pxgArenaLdContactManagerInputGjk(cmInputs + globalElementIndex * 16u);
            const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(shapes + input.shapeRef0 * 48u);
            const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(shapes + input.shapeRef1 * 48u);

            uint convexPtrA = shape0.hullOrMeshPtrLo;
            uint convexPtrB = shape1.hullOrMeshPtrLo;

            PxgVec3 scale0 = shape0.scale.scale;
            PxgVec3 scale1 = shape1.scale.scale;

            type0 = shape0.type;
            uint type1 = shape1.type;
            uint transformCacheRef0 = input.transformCacheRef0;
            uint transformCacheRef1 = input.transformCacheRef1;

            const bool flip = (type1 < type0);

            if (flip)
            {
                pxgSwapU32(type0, type1);
                pxgSwapVec3(scale0, scale1);
                pxgSwapU32(convexPtrA, convexPtrB);
                pxgSwapU32(transformCacheRef0, transformCacheRef1);
            }

            float convexMargin0;
            if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
            {
                convexMargin0 = scale0.y;
                extents0 = pxgVec3(0.0f, 0.0f, 0.0f);
            }
            else
            {
                const float4 extents0_f4 = pxgArenaLdFloat4(convexPtrA + 32u);
                extents0 = pxgVec3(extents0_f4.x * scale0.x, extents0_f4.y * scale0.y, extents0_f4.z * scale0.z);
                convexMargin0 = pxgCalculatePCMConvexMarginVec(extents0, toleranceLength);
            }

            const float4 extents1_f4 = pxgArenaLdFloat4(convexPtrB + 32u);
            extents1 = pxgVec3(extents1_f4.x * scale1.x, extents1_f4.y * scale1.y, extents1_f4.z * scale1.z);
            const float convexMargin1 = pxgCalculatePCMConvexMarginVec(extents1, toleranceLength);

            minMargin = min(convexMargin0, convexMargin1);

            t0 = pxgArenaLdTransform(transformCache + transformCacheRef0 * 32u);
            t1 = pxgArenaLdTransform(transformCache + transformCacheRef1 * 32u);
            aToB.q = pxgQuatConjugate(t1.q) * t0.q;
            aToB.p = pxgQuatRotateInv(t1.q, t0.p - t1.p);
        }

        const uint manifoldAddr = cmManifolds + globalElementIndex * 256u;
        const uint moreDataAddr = manifoldAddr + 192u;
        uint4 persistentContactManifoldMoreDataW = uint4(0u, 0u, 0u, 0u);

        if (pairActive)
            persistentContactManifoldMoreDataW = pxgArenaLdUint4(moreDataAddr + tidInGroup * 16u);

        const uint initialNbContacts = pxgShfl(persistentContactManifoldMoreDataW.x, (threadIdxX & ~0x3u) + 3u);

        const uint manifoldNormalPen = manifoldAddr;
        const uint manifoldA = manifoldAddr + PXG_MAX_PCM_CONTACTS * 16u;
        const uint manifoldB = manifoldAddr + 2u * PXG_MAX_PCM_CONTACTS * 16u;

        float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
        float4 pointA = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
        float4 pointNormPen = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

        if (pairActive && tidInGroup < initialNbContacts)
        {
            pointB = pxgArenaLdFloat4(manifoldB + tidInGroup * 16u);
            pointA = pxgArenaLdFloat4(manifoldA + tidInGroup * 16u);
            pointNormPen = pxgArenaLdFloat4(manifoldNormalPen + tidInGroup * 16u);
        }

        const PxgVec3 localAInB = pxgTransformPoint(aToB, pxgVec3(pointA.x, pointA.y, pointA.z));
        const PxgVec3 localBInB = pxgVec3(pointB.x, pointB.y, pointB.z);
        const PxgVec3 v = localAInB - localBInB;

        const PxgVec3 localNormal = pxgVec3(pointNormPen.x, pointNormPen.y, pointNormPen.z);
        const float dist = pxgDot(v, localNormal);

        pointNormPen.w = dist;

        const PxgVec3 projectedPoint = localAInB - localNormal * dist;
        const PxgVec3 projectedDifference = localBInB - projectedPoint;

        const float distance2d = pxgMagnitudeSquared(projectedDifference);
        const float projectBreakingThreshold = minMargin * 0.8f;
        const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;

        const bool keep = pairActive && tidInGroup < initialNbContacts && distance2d <= sqProjectBreakingThreshold;
        const uint keepContactW = pxgBallot(keep);
        const uint keepContactGroup = keepContactW & (0xFu << (threadIdxX & ~0x3u));
        const uint newNbContacts = countbits(keepContactGroup);

        bool bRunNarrowphase = (newNbContacts != initialNbContacts);

        const uint contactIndex = countbits(keepContactGroup & ((1u << threadIdxX) - 1u));

        if (keep)
        {
            pxgArenaStFloat4(manifoldB + contactIndex * 16u, pointB);
            pxgArenaStFloat4(manifoldA + contactIndex * 16u, pointA);
            pxgArenaStFloat4(manifoldNormalPen + contactIndex * 16u, pointNormPen);
        }

        const PxgVec3 relativePos = pxgShuffleVec3(PXG_FULL_MASK,
            pxgVec3(asfloat(persistentContactManifoldMoreDataW.x),
                asfloat(persistentContactManifoldMoreDataW.y),
                asfloat(persistentContactManifoldMoreDataW.z)),
            int(threadIdxX & ~0x3u), PXG_WARP_SIZE);

        const uint lane1 = (threadIdxX & ~0x3u) + 1u;
        const PxgQuat quatA = pxgQuat(
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane1),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane1),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane1),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane1));

        const uint lane2 = (threadIdxX & ~0x3u) + 2u;
        const PxgQuat quatB = pxgQuat(
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane2),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane2),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane2),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane2));

        if (pairActive && !bRunNarrowphase)
        {
            const float radiusB = sqrt(extents1.x * extents1.x + extents1.y * extents1.y +
                extents1.z * extents1.z);

            if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
            {
                const float radiusA = extents0.y;
                bRunNarrowphase = pxgGjkInvalidateBoxConvexWgsl(aToB.p, t0.q, t1.q, relativePos,
                    quatA, quatB, minMargin, radiusA, radiusB, newNbContacts, 1u);
            }
            else
            {
                const float radiusA = sqrt(extents0.x * extents0.x + extents0.y * extents0.y +
                    extents0.z * extents0.z);
                bRunNarrowphase = pxgGjkInvalidateBoxConvexWgsl(aToB.p, t0.q, t1.q, relativePos,
                    quatA, quatB, minMargin, radiusA, radiusB, newNbContacts, 0u);
            }
        }

        if (pairActive)
        {
            if (tidInGroup == 3u)
            {
                persistentContactManifoldMoreDataW.x = newNbContacts |
                    (bRunNarrowphase ? (initialNbContacts << 8) : 0u);

                pxgArenaSetU(tempKeepPairArray + globalElementIndex * 4u, bRunNarrowphase ? 1u : 0u);
            }

            if (bRunNarrowphase)
            {
                if (tidInGroup == 0u)
                {
                    persistentContactManifoldMoreDataW.x = asuint(aToB.p.x);
                    persistentContactManifoldMoreDataW.y = asuint(aToB.p.y);
                    persistentContactManifoldMoreDataW.z = asuint(aToB.p.z);
                    persistentContactManifoldMoreDataW.w = 0u;
                }
                else if (tidInGroup == 1u)
                {
                    persistentContactManifoldMoreDataW.x = asuint(t0.q.x);
                    persistentContactManifoldMoreDataW.y = asuint(t0.q.y);
                    persistentContactManifoldMoreDataW.z = asuint(t0.q.z);
                    persistentContactManifoldMoreDataW.w = asuint(t0.q.w);
                }
                else if (tidInGroup == 2u)
                {
                    persistentContactManifoldMoreDataW.x = asuint(t1.q.x);
                    persistentContactManifoldMoreDataW.y = asuint(t1.q.y);
                    persistentContactManifoldMoreDataW.z = asuint(t1.q.z);
                    persistentContactManifoldMoreDataW.w = asuint(t1.q.w);
                }
            }

            pxgArenaStUint4(moreDataAddr + tidInGroup * 16u, persistentContactManifoldMoreDataW);
        }
    }
}
#else

[shader("compute")]
[numthreads(32, 4, 1)]
void convexConvexNphase_stage1Kernel(uint numTests, float toleranceLength,
    PxgContactManagerInput* cmInputs, PxsCachedTransform* transformCache, PxgShape* shapes,
    PxgPersistentContactManifold* cmManifolds, uint* tempKeepPairArray,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim,
    uint gridBlocks)
{
    const uint threadIdxX = groupThreadId.x;
    const uint globalElementIndex = (groupId.x * groupDim.x * groupDim.y + groupThreadId.y *
        groupDim.x + threadIdxX) >> 2;

    if (globalElementIndex >= numTests)
        return;

    const uint tidInGroup = threadIdxX % 4u;

    const PxgContactManagerInput input = cmInputs[globalElementIndex];

    const PxgShape shape0 = shapes[input.shapeRef0];
    const PxgShape shape1 = shapes[input.shapeRef1];

    uint8_t* convexPtrA = (uint8_t*)shape0.hullOrMeshPtr;
    uint8_t* convexPtrB = (uint8_t*)shape1.hullOrMeshPtr;

    PxgVec3 scale0 = shape0.scale.scale;
    PxgVec3 scale1 = shape1.scale.scale;

    uint type0 = shape0.type;
    uint type1 = shape1.type;
    uint transformCacheRef0 = input.transformCacheRef0;
    uint transformCacheRef1 = input.transformCacheRef1;

    const bool flip = (type1 < type0);

    if (flip)
    {
        pxgSwapU32(type0, type1);
        pxgSwapVec3(scale0, scale1);
        uint8_t* tmpPtr = convexPtrA;
        convexPtrA = convexPtrB;
        convexPtrB = tmpPtr;
        pxgSwapU32(transformCacheRef0, transformCacheRef1);
    }

    float convexMargin0;
    PxgVec3 extents0;
    if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
    {
        convexMargin0 = scale0.y; // sphere radius
        extents0 = pxgVec3(0.0f, 0.0f, 0.0f);
    }
    else
    {
        const float4 extents0_f4 = *(float4*)(convexPtrA + sizeof(float4) + sizeof(uint4));
        extents0 = pxgVec3(extents0_f4.x * scale0.x, extents0_f4.y * scale0.y, extents0_f4.z * scale0.z);
        convexMargin0 = pxgCalculatePCMConvexMarginVec(extents0, toleranceLength);
    }

    const float4 extents1_f4 = *(float4*)(convexPtrB + sizeof(float4) + sizeof(uint4));
    const PxgVec3 extents1 = pxgVec3(extents1_f4.x * scale1.x, extents1_f4.y * scale1.y,
        extents1_f4.z * scale1.z);
    const float convexMargin1 = pxgCalculatePCMConvexMarginVec(extents1, toleranceLength);

    const float minMargin = min(convexMargin0, convexMargin1);

    const PxgTransform t0 = transformCache[transformCacheRef0].transform;
    const PxgTransform t1 = transformCache[transformCacheRef1].transform;
    PxgTransform aToB;
    aToB.q = pxgQuatConjugate(t1.q) * t0.q;
    aToB.p = pxgQuatRotateInv(t1.q, t0.p - t1.p);

    PxgPersistentContactManifold* manifoldPtr = cmManifolds + globalElementIndex;

    // Every four threads process a pair. tidInGroup = 0 reads mRelativePos,
    // 1 reads mQuatA, 2 reads mQuatB, 3 reads mNbContacts/mNbWarmStartPoints/
    // mWarmStartA/mWarmStartB.
    uint4* persistentContactManifoldMoreData = (uint4*)(((float4*)manifoldPtr) +
        3u * PXG_MAX_PCM_CONTACTS);
    uint4 persistentContactManifoldMoreDataW = uint4(0u, 0u, 0u, 0u);

    if (tidInGroup < ((sizeof(float4) + 16u * 2u + sizeof(uint) * 4u) / sizeof(uint4)))
        persistentContactManifoldMoreDataW = persistentContactManifoldMoreData[tidInGroup];

    const uint initialNbContacts = pxgShfl(persistentContactManifoldMoreDataW.x,
        (threadIdxX & ~0x3u) + 3u);

    float4* manifoldContactPointsLocalNormalPen = (float4*)manifoldPtr;
    float4* manifoldContactPointsA = ((float4*)manifoldPtr) + PXG_MAX_PCM_CONTACTS;
    float4* manifoldContactPointsB = ((float4*)manifoldPtr) + 2u * PXG_MAX_PCM_CONTACTS;

    float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    float4 pointA = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    float4 pointNormPen = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

    if (tidInGroup < initialNbContacts)
    {
        pointB = manifoldContactPointsB[tidInGroup];
        pointA = manifoldContactPointsA[tidInGroup];
        pointNormPen = manifoldContactPointsLocalNormalPen[tidInGroup];
    }

    // Refresh manifold contacts based on the new transform.
    const PxgVec3 localAInB = pxgTransformPoint(aToB, pxgVec3(pointA.x, pointA.y, pointA.z));
    const PxgVec3 localBInB = pxgVec3(pointB.x, pointB.y, pointB.z);
    const PxgVec3 v = localAInB - localBInB;

    const PxgVec3 localNormal = pxgVec3(pointNormPen.x, pointNormPen.y, pointNormPen.z);
    const float dist = pxgDot(v, localNormal);

    pointNormPen.w = dist;

    const PxgVec3 projectedPoint = localAInB - localNormal * dist;
    const PxgVec3 projectedDifference = localBInB - projectedPoint;

    const float distance2d = pxgMagnitudeSquared(projectedDifference);
    const float projectBreakingThreshold = minMargin * 0.8f;
    const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;

    const bool keep = tidInGroup < initialNbContacts && distance2d <= sqProjectBreakingThreshold;
    const uint keepContactW = pxgBallot(keep);
    const uint keepContactGroup = keepContactW & (0xFu << (threadIdxX & ~0x3u));
    // Calculate the number of manifold contacts after updating.
    const uint newNbContacts = countbits(keepContactGroup);

    // This decides whether contact gen runs at all.
    bool bRunNarrowphase = (newNbContacts != initialNbContacts);

    const uint contactIndex = countbits(keepContactGroup & ((1u << threadIdxX) - 1u));

    if (keep)
    {
        manifoldContactPointsB[contactIndex] = pointB;
        manifoldContactPointsA[contactIndex] = pointA;
        manifoldContactPointsLocalNormalPen[contactIndex] = pointNormPen;
    }

    if (!bRunNarrowphase)
    {
        // thread 0
        uint lane = (threadIdxX & ~0x3u);
        const PxgVec3 relativePos = pxgShuffleVec3(PXG_FULL_MASK,
            pxgVec3(asfloat(persistentContactManifoldMoreDataW.x),
                asfloat(persistentContactManifoldMoreDataW.y),
                asfloat(persistentContactManifoldMoreDataW.z)), int(lane), PXG_WARP_SIZE);

        // thread 1
        lane = (threadIdxX & ~0x3u) + 1u;
        const PxgQuat quatA = pxgQuat(pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane));

        // thread 2
        lane = (threadIdxX & ~0x3u) + 2u;
        const PxgQuat quatB = pxgQuat(pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane));

        const float radiusB = sqrt(extents1.x * extents1.x + extents1.y * extents1.y +
            extents1.z * extents1.z);

        if (type0 == PXG_GEOMETRY_SPHERE || type0 == PXG_GEOMETRY_CAPSULE)
        {
            const float radiusA = extents0.y;
            bRunNarrowphase = pxgGjkInvalidateBoxConvex(aToB.p, t0.q, t1.q, relativePos, quatA, quatB, minMargin, radiusA, radiusB, newNbContacts, 1u);
        }
        else
        {
            const float radiusA = sqrt(extents0.x * extents0.x + extents0.y * extents0.y +
                extents0.z * extents0.z);
            bRunNarrowphase = pxgGjkInvalidateBoxConvex(aToB.p, t0.q, t1.q, relativePos, quatA, quatB, minMargin, radiusA, radiusB, newNbContacts, 0u);
        }
    }

    if (tidInGroup == 3u)
    {
        // The first 8 bits store the new number of contacts and the second 8
        // bits store the old number.
        persistentContactManifoldMoreDataW.x = newNbContacts |
            (bRunNarrowphase ? (initialNbContacts << 8) : 0u);

        tempKeepPairArray[globalElementIndex] = bRunNarrowphase ? 1u : 0u;
    }

    if (bRunNarrowphase)
    {
        if (tidInGroup == 0u)
        {
            // relative pos
            persistentContactManifoldMoreDataW.x = asuint(aToB.p.x);
            persistentContactManifoldMoreDataW.y = asuint(aToB.p.y);
            persistentContactManifoldMoreDataW.z = asuint(aToB.p.z);
            persistentContactManifoldMoreDataW.w = 0u;
        }
        else if (tidInGroup == 1u)
        {
            // quat A
            persistentContactManifoldMoreDataW.x = asuint(t0.q.x);
            persistentContactManifoldMoreDataW.y = asuint(t0.q.y);
            persistentContactManifoldMoreDataW.z = asuint(t0.q.z);
            persistentContactManifoldMoreDataW.w = asuint(t0.q.w);
        }
        else if (tidInGroup == 2u)
        {
            persistentContactManifoldMoreDataW.x = asuint(t1.q.x);
            persistentContactManifoldMoreDataW.y = asuint(t1.q.y);
            persistentContactManifoldMoreDataW.z = asuint(t1.q.z);
            persistentContactManifoldMoreDataW.w = asuint(t1.q.w);
        }
    }

    if (tidInGroup < ((sizeof(float4) + 16u * 2u + sizeof(uint) * 4u) / sizeof(uint4)))
        persistentContactManifoldMoreData[tidInGroup] = persistentContactManifoldMoreDataW;
}
#endif

// ---------------------------------------------------------------------------
// convexConvexNphase_stage2Kernel

void pxgConvexConvexNphaseStage2Core(uint globalThreadGroupIndex, PxgContactManagerInput* cmInputs,
    PxgPersistentContactManifold* cmManifolds, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, float toleranceLength, uint3 groupThreadId)
{
    const uint warpIdx = groupThreadId.y;

    pxgCollideScratchClear(warpIdx);

    const uint globalElementIndex = globalThreadGroupIndex;

    PxgContactManagerInput input;
    pxgContactManagerInputReadWarp(input, cmInputs, globalElementIndex);

    PxgShape shape0;
    pxgShapeReadWarp(shape0, shapes + input.shapeRef0);

    PxgShape shape1;
    pxgShapeReadWarp(shape1, shapes + input.shapeRef1);

    uint type0 = shape0.type;
    uint type1 = shape1.type;
    uint transformCacheRef0 = input.transformCacheRef0;
    uint transformCacheRef1 = input.transformCacheRef1;

    const bool flip = (type1 < type0);

    if (flip)
    {
        pxgSwapShape(shape0, shape1);
        pxgSwapU32(transformCacheRef0, transformCacheRef1);
    }

    type0 = shape0.type;
    type1 = shape1.type;

    PxsCachedTransform transfCache0;
    PxsCachedTransform transfCache1;
    pxgCachedTransformReadWarp(transfCache0, transformCache + transformCacheRef0);
    pxgCachedTransformReadWarp(transfCache1, transformCache + transformCacheRef1);

    const PxgTransform transf0 = transfCache0.transform;
    const PxgTransform transf1 = transfCache1.transform;

    PxgTransform aToB;
    aToB.q = pxgQuatConjugate(transf1.q) * transf0.q;
    aToB.p = pxgQuatRotateInv(transf1.q, transf0.p - transf1.p);

    PxgPersistentContactManifold* manifoldPtr = cmManifolds + globalElementIndex;

    float4* manifoldContactPointsLocalNormalPen = (float4*)manifoldPtr;
    float4* manifoldContactPointsA = ((float4*)manifoldPtr) + PXG_MAX_PCM_CONTACTS;
    float4* manifoldContactPointsB = ((float4*)manifoldPtr) + 2u * PXG_MAX_PCM_CONTACTS;

    // The per-warp scratch allocator in the reference hands out 16 bytes for
    // the sphere/capsule vertex arrays; the port passes them by value so the
    // SPIR-V target never sees two pointer address spaces.
    float4 sphereVerts0[2];
    float4* pVertices0 = (float4*)0;
    uint useLocalVerts0 = 1u;
    float expandedMargin;
    float convexMargin0;
    if (type0 == PXG_GEOMETRY_SPHERE)
    {
        sphereVerts0[0] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        expandedMargin = shape0.scale.scale.x; // sphere radius
        convexMargin0 = expandedMargin;
    }
    else if (type0 == PXG_GEOMETRY_CAPSULE)
    {
        sphereVerts0[0] = float4(1.0f, 0.0f, 0.0f, 0.0f);
        sphereVerts0[1] = float4(-1.0f, 0.0f, 0.0f, 0.0f);
        expandedMargin = shape0.scale.scale.y; // sphere radius
        convexMargin0 = expandedMargin;
    }
    else
    {
        uint8_t* convexPtrA = (uint8_t*)shape0.hullOrMeshPtr + sizeof(float4);
        pVertices0 = (float4*)(convexPtrA + sizeof(uint4) + sizeof(float4));
        useLocalVerts0 = 0u;
        expandedMargin = 0.0f;

        const float4 extents0 = *(float4*)(convexPtrA + sizeof(uint4));
        convexMargin0 = pxgCalculatePCMConvexMargin(extents0, shape0.scale.scale, toleranceLength);
    }

    uint8_t* convexPtrB = (uint8_t*)shape1.hullOrMeshPtr + sizeof(float4);
    const float4 extents1 = *(float4*)(convexPtrB + sizeof(uint4));
    float4* pVertices1 = (float4*)(convexPtrB + sizeof(uint4) + sizeof(float4));

    const uint tI = pxgLaneIndex();

    if (tI == 0u)
    {
        pxgCollideScratch[warpIdx].aToB = aToB;
        pxgCollideScratch[warpIdx].tB = transf1;

        pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen = (uint64_t)manifoldContactPointsLocalNormalPen;
        pxgCollideScratch[warpIdx].manifoldContactPointsA = (uint64_t)manifoldContactPointsA;
        pxgCollideScratch[warpIdx].manifoldContactPointsB = (uint64_t)manifoldContactPointsB;

        pxgCollideScratch[warpIdx].scale0 = shape0.scale.scale;
        pxgCollideScratch[warpIdx].rot0 = shape0.scale.rotation;
        pxgCollideScratch[warpIdx].shape0MaterialIndex = shape0.materialIndex;

        if (type0 == PXG_GEOMETRY_SPHERE)
        {
            pxgCollideScratch[warpIdx].nbVertices0 = 1u;
            pxgCollideScratch[warpIdx].nbPolygons0 = 0u;
            pxgCollideScratch[warpIdx].nbEdges0 = 0u;
            pxgCollideScratch[warpIdx].inSphereRadius0 = 0.0f;
        }
        else if (type0 == PXG_GEOMETRY_CAPSULE)
        {
            pxgCollideScratch[warpIdx].nbVertices0 = 2u;
            pxgCollideScratch[warpIdx].nbPolygons0 = 0u;
            pxgCollideScratch[warpIdx].nbEdges0 = 0u;
            pxgCollideScratch[warpIdx].inSphereRadius0 = 0.0f;
        }
        else
        {
            uint8_t* convexPtrA = (uint8_t*)shape0.hullOrMeshPtr + sizeof(float4);
            const float4 extents0 = *(float4*)(convexPtrA + sizeof(uint4));

            const uint4 tmp = *(uint4*)convexPtrA;
            const uint polyData0_NbEdgesNbHullVerticesNbPolygons = tmp.x;

            pxgCollideScratch[warpIdx].convexPtr0 = (uint64_t)convexPtrA;
            pxgCollideScratch[warpIdx].nbVertices0 = uint8_t(pxgGetNbVerts(polyData0_NbEdgesNbHullVerticesNbPolygons));
            pxgCollideScratch[warpIdx].nbPolygons0 = uint8_t(pxgGetNbPolygons(polyData0_NbEdgesNbHullVerticesNbPolygons));
            pxgCollideScratch[warpIdx].nbEdges0 = uint16_t(pxgGetNbEdges(polyData0_NbEdgesNbHullVerticesNbPolygons));

            float minScale0 = 1.0f;
            if (shape0.type == PXG_GEOMETRY_BOX)
            {
                const PxgVec3 scale0 = shape0.scale.scale;
                minScale0 = min(scale0.x, scale0.y);
                minScale0 = min(scale0.z, minScale0);
            }

            pxgCollideScratch[warpIdx].inSphereRadius0 = extents0.w * minScale0;
        }

        pxgCollideScratch[warpIdx].type0 = type0;

        pxgCollideScratch[warpIdx].scale1 = shape1.scale.scale;
        pxgCollideScratch[warpIdx].rot1 = shape1.scale.rotation;
        pxgCollideScratch[warpIdx].shape1MaterialIndex = shape1.materialIndex;
        pxgCollideScratch[warpIdx].type1 = type1;

        const uint4 tmp2 = *(uint4*)convexPtrB;
        const uint polyData1_NbEdgesNbHullVerticesNbPolygons = tmp2.x;

        pxgCollideScratch[warpIdx].convexPtr1 = (uint64_t)convexPtrB;
        pxgCollideScratch[warpIdx].nbVertices1 = uint8_t(pxgGetNbVerts(polyData1_NbEdgesNbHullVerticesNbPolygons));
        pxgCollideScratch[warpIdx].nbPolygons1 = uint8_t(pxgGetNbPolygons(polyData1_NbEdgesNbHullVerticesNbPolygons));
        pxgCollideScratch[warpIdx].nbEdges1 = uint16_t(pxgGetNbEdges(polyData1_NbEdgesNbHullVerticesNbPolygons));

        float minScale1 = 1.0f;
        if (shape1.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape1.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }
        pxgCollideScratch[warpIdx].inSphereRadius1 = extents1.w * minScale1;

        pxgCollideScratch[warpIdx].contactDistance = contactDistance[transformCacheRef0] +
            contactDistance[transformCacheRef1] + expandedMargin;
        pxgCollideScratch[warpIdx].toleranceLength = toleranceLength;
    }

    uint* persistentContactManifoldMoreData = (uint*)(((float4*)manifoldPtr) +
        3u * PXG_MAX_PCM_CONTACTS);

    uint persistentContactManifoldMoreDataW = 0u;

    // Using 16 threads to read persistentContactManifoldMoreData.
    if (tI < (sizeof(float4) + 16u * 2u + sizeof(uint) * 4u) / sizeof(uint))
        persistentContactManifoldMoreDataW = persistentContactManifoldMoreData[tI];

    const float convexMargin1 = pxgCalculatePCMConvexMargin(extents1, shape1.scale.scale,
        toleranceLength);
    const float minMargin = min(convexMargin0, convexMargin1);
    const float replaceBreakingThreshold = minMargin * 0.05f;

    // The first 8 bits store the number of contacts after refreshing the
    // manifold, the second 8 bits the number before.
    uint numManifoldContacts32 = pxgShfl(persistentContactManifoldMoreDataW, 12u);

    if (tI == 0u)
    {
        pxgCollideScratch[warpIdx].replaceBreakingThreshold = replaceBreakingThreshold;
        pxgCollideScratch[warpIdx].initialNbContacts = numManifoldContacts32 >> 8;
    }

    numManifoldContacts32 = numManifoldContacts32 & 0xFFu;

    uint8_t numManifoldContacts = uint8_t(numManifoldContacts32);

    pxgWaveBarrier();

    bool bIntersection = false;
    if (pxgTransformIsValid(transf0) && pxgTransformIsValid(transf1))
    {
        bIntersection = pxgCollide(pVertices0, (float4*)pVertices1, sphereVerts0[0], sphereVerts0[1],
            useLocalVerts0, persistentContactManifoldMoreDataW, numManifoldContacts, warpIdx, flip);
    }

    // The more-data is sixteen uints: relativePos (0..3), quatA (4..7), quatB (8..11) and the
    // warm-start word (12..15). Only the warm-start word changes here, so lane 12 owns it and
    // the store covers uints 9..12, exactly as the reference does. Writing uints 0..3 instead
    // would clobber relativePos and leave mNbContacts stale, which forces fullContactGen on
    // every step.
    if (tI == 12u)
    {
        persistentContactManifoldMoreDataW = uint(numManifoldContacts) |
            (bIntersection ? 0u : 0x80000000u);
    }

    const uint constantDataSize = (sizeof(float) + 16u * 2u);
    if ((tI >= constantDataSize / sizeof(uint)) &&
        (tI < (constantDataSize + sizeof(uint) * 4u) / sizeof(uint)))
    {
        persistentContactManifoldMoreData[tI] = persistentContactManifoldMoreDataW;
    }
}

#if PXG_WGSL
void pxgConvexConvexNphaseStage2CoreWgsl(uint globalElementIndex, uint cmInputs,
    uint cmManifolds, uint shapes, uint transformCache,
    uint contactDistance, float toleranceLength, uint3 groupThreadId)
{
    const uint warpIdx = groupThreadId.y;

    pxgCollideScratchClear(warpIdx);

    const PxgContactManagerInput input = pxgArenaLdContactManagerInputGjk(cmInputs + globalElementIndex * 16u);

    PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(shapes + input.shapeRef0 * 48u);
    PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(shapes + input.shapeRef1 * 48u);

    uint type0 = shape0.type;
    uint type1 = shape1.type;
    uint transformCacheRef0 = input.transformCacheRef0;
    uint transformCacheRef1 = input.transformCacheRef1;

    const bool flip = (type1 < type0);

    if (flip)
    {
        const PxgShapeWgsl tmpS = shape0;
        shape0 = shape1;
        shape1 = tmpS;
        pxgSwapU32(transformCacheRef0, transformCacheRef1);
    }

    type0 = shape0.type;
    type1 = shape1.type;

    const PxgTransform transf0 = pxgArenaLdTransform(transformCache + transformCacheRef0 * 32u);
    const PxgTransform transf1 = pxgArenaLdTransform(transformCache + transformCacheRef1 * 32u);

    PxgTransform aToB;
    aToB.q = pxgQuatConjugate(transf1.q) * transf0.q;
    aToB.p = pxgQuatRotateInv(transf1.q, transf0.p - transf1.p);

    const uint manifoldAddr = cmManifolds + globalElementIndex * 256u;
    const uint manifoldContactPointsLocalNormalPen = manifoldAddr;
    const uint manifoldContactPointsA = manifoldAddr + PXG_MAX_PCM_CONTACTS * 16u;
    const uint manifoldContactPointsB = manifoldAddr + 2u * PXG_MAX_PCM_CONTACTS * 16u;

    float4 sphereVerts0[2];
    sphereVerts0[0] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    sphereVerts0[1] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint pVertices0 = 0u;
    uint useLocalVerts0 = 1u;
    float expandedMargin;
    float convexMargin0;
    if (type0 == PXG_GEOMETRY_SPHERE)
    {
        sphereVerts0[0] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        expandedMargin = shape0.scale.scale.x;
        convexMargin0 = expandedMargin;
    }
    else if (type0 == PXG_GEOMETRY_CAPSULE)
    {
        sphereVerts0[0] = float4(1.0f, 0.0f, 0.0f, 0.0f);
        sphereVerts0[1] = float4(-1.0f, 0.0f, 0.0f, 0.0f);
        expandedMargin = shape0.scale.scale.y;
        convexMargin0 = expandedMargin;
    }
    else
    {
        const uint convexPtrA = shape0.hullOrMeshPtrLo + 16u;
        pVertices0 = convexPtrA + 32u;
        useLocalVerts0 = 0u;
        expandedMargin = 0.0f;

        const float4 extents0 = pxgArenaLdFloat4(convexPtrA + 16u);
        convexMargin0 = pxgCalculatePCMConvexMargin(extents0, shape0.scale.scale, toleranceLength);
    }

    const uint convexPtrB = shape1.hullOrMeshPtrLo + 16u;
    const float4 extents1 = pxgArenaLdFloat4(convexPtrB + 16u);
    const uint pVertices1 = convexPtrB + 32u;

    const uint tI = pxgLaneIndex();

    if (tI == 0u)
    {
        pxgCollideScratch[warpIdx].aToB = aToB;
        pxgCollideScratch[warpIdx].tB = transf1;

        pxgCollideScratch[warpIdx].manifoldContactPointsLocalNormalPen = manifoldContactPointsLocalNormalPen;
        pxgCollideScratch[warpIdx].manifoldContactPointsA = manifoldContactPointsA;
        pxgCollideScratch[warpIdx].manifoldContactPointsB = manifoldContactPointsB;

        pxgCollideScratch[warpIdx].scale0 = shape0.scale.scale;
        pxgCollideScratch[warpIdx].rot0 = shape0.scale.rotation;
        pxgCollideScratch[warpIdx].shape0MaterialIndex = shape0.materialIndex;

        if (type0 == PXG_GEOMETRY_SPHERE)
        {
            pxgCollideScratch[warpIdx].nbVertices0 = 1u;
            pxgCollideScratch[warpIdx].nbPolygons0 = 0u;
            pxgCollideScratch[warpIdx].nbEdges0 = 0u;
            pxgCollideScratch[warpIdx].inSphereRadius0 = 0.0f;
        }
        else if (type0 == PXG_GEOMETRY_CAPSULE)
        {
            pxgCollideScratch[warpIdx].nbVertices0 = 2u;
            pxgCollideScratch[warpIdx].nbPolygons0 = 0u;
            pxgCollideScratch[warpIdx].nbEdges0 = 0u;
            pxgCollideScratch[warpIdx].inSphereRadius0 = 0.0f;
        }
        else
        {
            const uint convexPtrA = shape0.hullOrMeshPtrLo + 16u;
            const float4 extents0 = pxgArenaLdFloat4(convexPtrA + 16u);

            const uint4 tmp = pxgArenaLdUint4(convexPtrA);
            const uint polyData0_NbEdgesNbHullVerticesNbPolygons = tmp.x;

            pxgCollideScratch[warpIdx].convexPtr0 = convexPtrA;
            pxgCollideScratch[warpIdx].nbVertices0 = pxgGetNbVerts(polyData0_NbEdgesNbHullVerticesNbPolygons);
            pxgCollideScratch[warpIdx].nbPolygons0 = pxgGetNbPolygons(polyData0_NbEdgesNbHullVerticesNbPolygons);
            pxgCollideScratch[warpIdx].nbEdges0 = pxgGetNbEdges(polyData0_NbEdgesNbHullVerticesNbPolygons);

            float minScale0 = 1.0f;
            if (shape0.type == PXG_GEOMETRY_BOX)
            {
                const PxgVec3 scale0 = shape0.scale.scale;
                minScale0 = min(scale0.x, scale0.y);
                minScale0 = min(scale0.z, minScale0);
            }

            pxgCollideScratch[warpIdx].inSphereRadius0 = extents0.w * minScale0;
        }

        pxgCollideScratch[warpIdx].type0 = type0;

        pxgCollideScratch[warpIdx].scale1 = shape1.scale.scale;
        pxgCollideScratch[warpIdx].rot1 = shape1.scale.rotation;
        pxgCollideScratch[warpIdx].shape1MaterialIndex = shape1.materialIndex;
        pxgCollideScratch[warpIdx].type1 = type1;

        const uint4 tmp2 = pxgArenaLdUint4(convexPtrB);
        const uint polyData1_NbEdgesNbHullVerticesNbPolygons = tmp2.x;

        pxgCollideScratch[warpIdx].convexPtr1 = convexPtrB;
        pxgCollideScratch[warpIdx].nbVertices1 = pxgGetNbVerts(polyData1_NbEdgesNbHullVerticesNbPolygons);
        pxgCollideScratch[warpIdx].nbPolygons1 = pxgGetNbPolygons(polyData1_NbEdgesNbHullVerticesNbPolygons);
        pxgCollideScratch[warpIdx].nbEdges1 = pxgGetNbEdges(polyData1_NbEdgesNbHullVerticesNbPolygons);

        float minScale1 = 1.0f;
        if (shape1.type == PXG_GEOMETRY_BOX)
        {
            const PxgVec3 scale1 = shape1.scale.scale;
            minScale1 = min(scale1.x, scale1.y);
            minScale1 = min(scale1.z, minScale1);
        }
        pxgCollideScratch[warpIdx].inSphereRadius1 = extents1.w * minScale1;

        pxgCollideScratch[warpIdx].contactDistance = pxgArenaF(contactDistance + transformCacheRef0 * 4u) +
            pxgArenaF(contactDistance + transformCacheRef1 * 4u) + expandedMargin;
        pxgCollideScratch[warpIdx].toleranceLength = toleranceLength;
    }

    const uint persistentContactManifoldMoreData = manifoldAddr + 192u;
    uint persistentContactManifoldMoreDataW = 0u;

    if (tI < 16u)
        persistentContactManifoldMoreDataW = pxgArenaU(persistentContactManifoldMoreData + tI * 4u);

    const float convexMargin1 = pxgCalculatePCMConvexMargin(extents1, shape1.scale.scale,
        toleranceLength);
    const float minMargin = min(convexMargin0, convexMargin1);
    const float replaceBreakingThreshold = minMargin * 0.05f;

    uint numManifoldContacts32 = pxgShfl(persistentContactManifoldMoreDataW, 12u);

    if (tI == 0u)
    {
        pxgCollideScratch[warpIdx].replaceBreakingThreshold = replaceBreakingThreshold;
        pxgCollideScratch[warpIdx].initialNbContacts = numManifoldContacts32 >> 8;
    }

    numManifoldContacts32 = numManifoldContacts32 & 0xFFu;
    uint numManifoldContacts = pxgWgUniform(numManifoldContacts32);

    pxgWaveBarrier();

    bool bIntersection = false;
    if (pxgWgUniformB(pxgTransformIsValid(transf0) && pxgTransformIsValid(transf1)))
    {
        bIntersection = pxgCollideWgsl(pVertices0, pVertices1, sphereVerts0[0], sphereVerts0[1],
            useLocalVerts0, persistentContactManifoldMoreDataW, numManifoldContacts, warpIdx, flip);
    }

    if (tI == 12u)
    {
        persistentContactManifoldMoreDataW = numManifoldContacts |
            (bIntersection ? 0u : 0x80000000u);
    }

    if (tI >= 9u && tI < 13u)
        pxgArenaSetU(persistentContactManifoldMoreData + tI * 4u, persistentContactManifoldMoreDataW);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexConvexNphase_stage2Kernel(uint numTests, float toleranceLength, uint tempKeepPairsArray,
    uint cmInputs, uint cmManifolds, uint shapes,
    uint transformCache, uint contactDistance,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalWarpIndex = groupId.x;

    if (globalWarpIndex >= numTests)
        return;
    if (pxgWgUniform(pxgArenaU(tempKeepPairsArray + globalWarpIndex * 4u)) == 0u)
        return;

    pxgConvexConvexNphaseStage2CoreWgsl(globalWarpIndex, cmInputs, cmManifolds, shapes, transformCache,
        contactDistance, toleranceLength, groupThreadId);
}
#else
[shader("compute")]
[numthreads(32, 1, 1)]
void convexConvexNphase_stage2Kernel(uint numTests, float toleranceLength, uint* tempKeepPairsArray,
    PxgContactManagerInput* cmInputs, PxgPersistentContactManifold* cmManifolds, PxgShape* shapes,
    PxsCachedTransform* transformCache, float* contactDistance,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim,
    uint gridBlocks)
{
    const uint globalWarpIndex = groupId.x * groupDim.y + groupThreadId.y;

    if (globalWarpIndex >= numTests || tempKeepPairsArray[globalWarpIndex] == 0u)
        return;

    pxgConvexConvexNphaseStage2Core(globalWarpIndex, cmInputs, cmManifolds, shapes, transformCache,
        contactDistance, toleranceLength, groupThreadId);
}
#endif

// ---------------------------------------------------------------------------
// convexPlaneNphase_Kernel

int pxgGetPolygonIndexFromPlaneNormal(uint polyData_NbPolygons, float4* pPolygonPlanes,
    PxgVec3 scale, PxgQuat rot, PxgVec3 n, uint8_t* facesByEdges8, uint nbEdges, inout int plane2)
{
    const uint tI = pxgLaneIndex();

    float bestProjection = -PXG_MAX_REAL;
    int index = 0;

    for (uint i = tI; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pPolygonPlanes[i];
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };

        // Transform the plane normal to shape space.
        const PxgVec3 planeN = pxgNormalizedDivide(pxgVertex2ShapeNormalVector(plane.n, scale, rot));
        const float proj = pxgDot(planeN, n);

        if (bestProjection < proj)
        {
            index = int(i);
            bestProjection = proj;
        }
    }

    uint bestProjLane;
    bestProjection = pxgWarpReductionMaxLane(bestProjection, bestProjLane);

    index = int(pxgShfl(uint(index), bestProjLane));

    {
        uint closestEdge = 0xFFFFFFFFu;

        float bestEdge = -PXG_MAX_REAL;

        for (uint i = tI; i < nbEdges; i += PXG_WARP_SIZE)
        {
            const uint edgeIndex = i * 2u;
            const uint f0 = facesByEdges8[edgeIndex];
            const uint f1 = facesByEdges8[edgeIndex + 1u];

            const PxgVec3 planeN0 = pxgLoadNormal(pPolygonPlanes[f0], scale, rot);
            const PxgVec3 planeN1 = pxgLoadNormal(pPolygonPlanes[f1], scale, rot);

            const PxgVec3 edgeN = pxgNormalizedDivide(planeN0 + planeN1);
            const float dp = pxgDot(edgeN, n);

            if (dp > bestEdge)
            {
                bestEdge = dp;
                closestEdge = i;
            }
        }

        // Add a bias because edge contacts are preferred - they generate
        // contacts with 2 faces.
        bestEdge = pxgWarpReductionMaxLane(bestEdge, bestProjLane) + 5e-4f;
        closestEdge = pxgShfl(closestEdge, bestProjLane);

        if (bestEdge > bestProjection)
        {
            // A better edge than the faces was found, so both faces are picked
            // from the edge.
            const uint edgeIndex = closestEdge * 2u;
            const uint f0 = facesByEdges8[edgeIndex];
            const uint f1 = facesByEdges8[edgeIndex + 1u];

            const PxgVec3 planeN0 = pxgLoadNormal(pPolygonPlanes[f0], scale, rot);
            const PxgVec3 planeN1 = pxgLoadNormal(pPolygonPlanes[f1], scale, rot);

            const float dp0 = pxgDot(planeN0, n);
            const float dp1 = pxgDot(planeN1, n);

            if (dp0 > dp1)
            {
                index = int(f0);
                plane2 = int(f1);
            }
            else
            {
                index = int(f1);
                plane2 = int(f0);
            }
        }
    }

    return index;
}

groupshared PxgTemporaryContacts pxgPlaneContactsS[PXG_CONVEX_PLANE_WARPS_PER_BLOCK];

#if PXG_WGSL
int pxgGetPolygonIndexFromPlaneNormalWgsl(uint polyData_NbPolygons, uint pPolygonPlanes,
    PxgVec3 scale, PxgQuat rot, PxgVec3 n, uint facesByEdges8, uint nbEdges, inout int plane2)
{
    const uint tI = pxgLaneIndex();
    float bestProjection = -PXG_MAX_REAL;
    int index = 0;

    for (uint i = tI; i < polyData_NbPolygons; i += PXG_WARP_SIZE)
    {
        const float4 fplane = pxgArenaLdFloat4(pPolygonPlanes + i * 16u);
        const PxgSchlockPlane plane = { pxgVec3(fplane.x, fplane.y, fplane.z), fplane.w };

        const PxgVec3 planeN = pxgNormalizedDivide(pxgVertex2ShapeNormalVector(plane.n, scale, rot));
        const float proj = pxgDot(planeN, n);

        if (bestProjection < proj)
        {
            index = int(i);
            bestProjection = proj;
        }
    }

    uint bestProjLane;
    bestProjection = pxgWarpReductionMaxLane(bestProjection, bestProjLane);

    index = int(pxgShfl(uint(index), bestProjLane));

    {
        uint closestEdge = 0xFFFFFFFFu;
        float bestEdge = -PXG_MAX_REAL;

        for (uint i = tI; i < nbEdges; i += PXG_WARP_SIZE)
        {
            const uint edgeIndex = i * 2u;
            const uint f0 = pxgArenaLdU8(facesByEdges8 + edgeIndex);
            const uint f1 = pxgArenaLdU8(facesByEdges8 + edgeIndex + 1u);

            const PxgVec3 planeN0 = pxgLoadNormal(pxgArenaLdFloat4(pPolygonPlanes + f0 * 16u), scale, rot);
            const PxgVec3 planeN1 = pxgLoadNormal(pxgArenaLdFloat4(pPolygonPlanes + f1 * 16u), scale, rot);

            const PxgVec3 edgeN = pxgNormalizedDivide(planeN0 + planeN1);
            const float dp = pxgDot(edgeN, n);

            if (dp > bestEdge)
            {
                bestEdge = dp;
                closestEdge = i;
            }
        }

        bestEdge = pxgWarpReductionMaxLane(bestEdge, bestProjLane) + 5e-4f;
        closestEdge = pxgShfl(closestEdge, bestProjLane);

        if (bestEdge > bestProjection)
        {
            const uint edgeIndex = closestEdge * 2u;
            const uint f0 = pxgArenaLdU8(facesByEdges8 + edgeIndex);
            const uint f1 = pxgArenaLdU8(facesByEdges8 + edgeIndex + 1u);

            const PxgVec3 planeN0 = pxgLoadNormal(pxgArenaLdFloat4(pPolygonPlanes + f0 * 16u), scale, rot);
            const PxgVec3 planeN1 = pxgLoadNormal(pxgArenaLdFloat4(pPolygonPlanes + f1 * 16u), scale, rot);

            const float dp0 = pxgDot(planeN0, n);
            const float dp1 = pxgDot(planeN1, n);

            if (dp0 > dp1)
            {
                index = int(f0);
                plane2 = int(f1);
            }
            else
            {
                index = int(f1);
                plane2 = int(f0);
            }
        }
    }

    return index;
}

void pxgConvexPlaneNphaseCoreWgsl(uint globalElementIndex, uint cmInputs,
    uint cmOutputs, uint shapes, uint transformCache,
    uint contactDistance, uint materials, uint contactStream, uint patchStream,
    uint contactManifolds,
    uint patchAndContactCounters, uint touchChangeFlags,
    uint patchChangeFlags, uint2 startContactPatches, uint2 startContactPoints,
    uint2 startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    float toleranceLength, uint threadIdxX, uint warpIndex)
{
    PxgShapeWgsl planeShape;
    PxgShapeWgsl convexShape;
    uint planeCacheRef;
    uint convexCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_PLANE, 0xFFFFFFFFu, cmInputs, globalElementIndex, shapes,
        planeShape, planeCacheRef, convexShape, convexCacheRef);

    const PxgTransform planeTransform = pxgArenaLdTransform(transformCache + planeCacheRef * 32u);
    const PxgTransform convexTransform = pxgArenaLdTransform(transformCache + convexCacheRef * 32u);

    const float contactDist = pxgArenaF(contactDistance + planeCacheRef * 4u) +
        pxgArenaF(contactDistance + convexCacheRef * 4u);

    const PxgVec3 localNormal = pxgVec3(1.0f, 0.0f, 0.0f);

    const uint convexPtrB = convexShape.hullOrMeshPtrLo + 16u;
    const float4 extents1 = pxgArenaLdFloat4(convexPtrB + 16u);
    const uint pVertices = convexPtrB + 32u;

    const uint4 tmp2 = pxgArenaLdUint4(convexPtrB);
    const uint polyData_NbEdgesNbHullVerticesNbPolygons = tmp2.x;
    const uint nbVertices = pxgGetNbVerts(polyData_NbEdgesNbHullVerticesNbPolygons);
    const uint nbPolygons = pxgGetNbPolygons(polyData_NbEdgesNbHullVerticesNbPolygons);
    const uint nbEdges = pxgGetNbEdges(polyData_NbEdgesNbHullVerticesNbPolygons);

    const uint pPolygonPlanes = convexPtrB + 32u + 16u * nbVertices;
    const uint vRef8NbVertsMinIndex = pPolygonPlanes + 16u * nbPolygons;
    const uint facesByEdges8 = convexPtrB + 32u + 16u * nbVertices + 20u * nbPolygons + 4u * nbEdges;
    const uint polyData_vertexData8 = convexPtrB + 32u + 16u * nbVertices + 20u * nbPolygons + 6u * nbEdges + 3u * nbVertices;

    const PxgVec3 scale = convexShape.scale.scale;
    const PxgQuat rot = convexShape.scale.rotation;

    PxgTransform bToA;
    bToA.q = pxgQuatConjugate(planeTransform.q) * convexTransform.q;
    bToA.p = pxgQuatRotateInv(planeTransform.q, convexTransform.p - planeTransform.p);

    const PxgVec3 n = pxgNormalizedDivide(pxgQuatRotateInv(bToA.q, localNormal));

    PxgVec3 p = pxgVec3(0.0f, 0.0f, 0.0f);
    float sep = 0.0f;

    bool bRunNarrowphase = true;

    const float minMargin = pxgCalculatePCMConvexMargin(extents1, convexShape.scale.scale,
        toleranceLength);

    const uint manifoldAddr = contactManifolds + globalElementIndex * 256u;
    const uint moreDataAddr = manifoldAddr + 192u;
    uint4 persistentContactManifoldMoreDataW = uint4(0u, 0u, 0u, 0u);

    if (threadIdxX < 4u)
        persistentContactManifoldMoreDataW = pxgArenaLdUint4(moreDataAddr + threadIdxX * 16u);

    const uint initialNbContacts = pxgWgUniform(pxgShfl(persistentContactManifoldMoreDataW.x, 3u));

    const uint manifoldContactPointsLocalNormalPen = manifoldAddr;
    const uint manifoldContactPointsA = manifoldAddr + PXG_MAX_PCM_CONTACTS * 16u;
    const uint manifoldContactPointsB = manifoldAddr + 2u * PXG_MAX_PCM_CONTACTS * 16u;

    float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    float4 pointA = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

    if (threadIdxX < initialNbContacts)
    {
        pointB = pxgArenaLdFloat4(manifoldContactPointsB + threadIdxX * 16u);
        pointA = pxgArenaLdFloat4(manifoldContactPointsA + threadIdxX * 16u);
    }

    const PxgVec3 localAInB = pxgTransformInvPoint(bToA, pxgVec3(pointA.x, pointA.y, pointA.z));
    const PxgVec3 localBInB = pxgVec3(pointB.x, pointB.y, pointB.z);
    const PxgVec3 v = localBInB - localAInB;

    const float dist = pxgDot(v, n);

    const PxgVec3 projectedDifference = v - n * dist;

    const float distance2d = pxgMagnitudeSquared(projectedDifference);
    const float projectBreakingThreshold = minMargin * 0.8f;
    const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;

    const bool keep = threadIdxX < initialNbContacts && distance2d <= sqProjectBreakingThreshold;
    const uint keepContactW = pxgBallot(keep);
    uint nbContacts = countbits(keepContactW);

    bRunNarrowphase = pxgWgUniformB(nbContacts != initialNbContacts);

    int mask = 0;

    const PxgVec3 relativePos = pxgShuffleVec3(PXG_FULL_MASK,
        pxgVec3(asfloat(persistentContactManifoldMoreDataW.x),
            asfloat(persistentContactManifoldMoreDataW.y),
            asfloat(persistentContactManifoldMoreDataW.z)), 0, PXG_WARP_SIZE);

    const PxgQuat quatA = pxgQuat(
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), 1u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), 1u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), 1u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), 1u));

    const PxgQuat quatB = pxgQuat(
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), 2u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), 2u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), 2u),
        pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), 2u));

    if (!bRunNarrowphase)
    {
        const float radiusB = sqrt(extents1.x * extents1.x + extents1.y * extents1.y +
            extents1.z * extents1.z);

        bRunNarrowphase = pxgWgUniformB(pxgGjkInvalidateBoxConvexWgsl(-bToA.p, planeTransform.q, convexTransform.q,
            relativePos, quatA, quatB, minMargin, radiusB, radiusB, nbContacts, 2u));
    }

    if (bRunNarrowphase)
    {
        int plane2 = -1;
        const uint bestPlaneBIdx = uint(pxgGetPolygonIndexFromPlaneNormalWgsl(nbPolygons,
            pPolygonPlanes, scale, rot, -n, facesByEdges8, nbEdges, plane2));

        uint totalContacts = 0u;

        for (uint planeIndex = bestPlaneBIdx; planeIndex != 0xFFFFFFFFu;)
        {
            PxgVec3 pInPlaneSpace = pxgVec3(0.0f, 0.0f, 0.0f);
            float signDist = PXG_MAX_REAL;
            const uint polyDesc = pxgArenaU(vRef8NbVertsMinIndex + bestPlaneBIdx * 4u);
            if (threadIdxX < pxgGetNbVerts(polyDesc))
            {
                const uint index = pxgArenaLdU8(polyData_vertexData8 + pxgGetVRef8(polyDesc) + threadIdxX);
                const float4 pv = pxgArenaLdFloat4(pVertices + index * 16u);
                const PxgVec3 pInShapeSpace = pxgVertex2Shape(pxgVec3(pv.x, pv.y, pv.z), scale, rot);
                pInPlaneSpace = pxgTransformPoint(bToA, pInShapeSpace);
                signDist = pInPlaneSpace.x;
            }

            uint flags = pxgBallot(signDist < contactDist);
            uint nbContactsLocal = countbits(flags);

            p = pInPlaneSpace;
            sep = signDist;

            if (nbContactsLocal != 0u)
            {
                if (nbContactsLocal > 16u)
                {
                    flags = uint(pxgGjkReduce(false, false, 4u, p, sep, localNormal,
                        int(nbContactsLocal), int(flags)));
                    nbContactsLocal = countbits(flags);
                }

                if ((flags & (1u << threadIdxX)) != 0u)
                {
                    const uint index = countbits(flags & ((1u << threadIdxX) - 1u));
                    pxgPlaneContactsS[warpIndex].pos[totalContacts + index] = p;
                    pxgPlaneContactsS[warpIndex].sep[totalContacts + index] = sep;
                }

                totalContacts += nbContactsLocal;
            }

            planeIndex = uint(plane2);
            plane2 = -1;
        }

        nbContacts = totalContacts;

        pxgWaveBarrier();

        if (nbContacts != 0u)
        {
            mask = (1 << int(totalContacts)) - 1;

            if (threadIdxX < nbContacts)
            {
                p = pxgPlaneContactsS[warpIndex].pos[threadIdxX];
                sep = pxgPlaneContactsS[warpIndex].sep[threadIdxX];
            }
            if (nbContacts > 4u)
            {
                mask = pxgGjkReduce(false, false, 4u, p, sep, localNormal, int(nbContacts), mask);
                nbContacts = countbits(uint(mask));
            }

            if ((mask & (1 << int(threadIdxX))) != 0u)
            {
                const uint offset = pxgWarpScanExclusiveMask(uint(mask), threadIdxX);
                const PxgVec3 pInB = pxgTransformInvPoint(bToA, p);
                PxgVec3 pOnPlane = p;
                pOnPlane.x -= sep;

                pxgArenaStFloat4(manifoldContactPointsB + offset * 16u, float4(pInB.x, pInB.y, pInB.z, 0.0f));
                pxgArenaStFloat4(manifoldContactPointsA + offset * 16u, float4(pOnPlane.x, pOnPlane.y, pOnPlane.z, 0.0f));
                pxgArenaStFloat4(manifoldContactPointsLocalNormalPen + offset * 16u, float4(n.x, n.y, n.z, sep));
            }

            if (threadIdxX < 3u)
            {
                const float4 outVal = threadIdxX == 0u
                    ? float4(-bToA.p.x, -bToA.p.y, -bToA.p.z, 0.0f)
                    : (threadIdxX == 1u
                        ? float4(planeTransform.q.x, planeTransform.q.y, planeTransform.q.z,
                            planeTransform.q.w)
                        : float4(convexTransform.q.x, convexTransform.q.y, convexTransform.q.z,
                            convexTransform.q.w));

                pxgArenaStFloat4(moreDataAddr + threadIdxX * 16u, outVal);
            }
            if (threadIdxX == 0u)
                pxgArenaSetU(manifoldAddr + 240u, nbContacts);
        }
    }
    else
    {
        mask = nbContacts >= 32u ? -1 : ((1 << int(nbContacts)) - 1);
        if (threadIdxX < nbContacts)
        {
            p = pxgTransformPoint(bToA, pxgVec3(pointB.x, pointB.y, pointB.z));
            sep = dist;
        }
    }

    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (nbContacts != 0u && threadIdxX == 0u)
    {
        contactByteOffset = pxgScratchAtomicAddU(1u, 16u * nbContacts);
        forceAndIndiceByteOffset = pxgScratchAtomicAddU(2u, 4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            pxgScratchAtomicOrU(3u, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            pxgScratchAtomicOrU(3u, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
        }
    }

    contactByteOffset = pxgShfl(contactByteOffset, 0u);
    forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

    const uint outAddr = cmOutputs + globalElementIndex * 48u;

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        const uint baseContactStream = contactStream + contactByteOffset;

        if ((mask & (1 << int(threadIdxX))) != 0u)
        {
            const uint index = pxgWarpScanExclusiveMask(uint(mask), threadIdxX);
            const PxgVec3 worldP = pxgTransformPoint(planeTransform, p);
            pxgArenaStFloat4(baseContactStream + index * 16u, float4(worldP.x, worldP.y, worldP.z, sep));
        }

        if (threadIdxX == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
            pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
        }
    }
    else
    {
        if (threadIdxX == 0u)
        {
            pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
            pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
        }
    }

    const uint allflags = pxgArenaU(outAddr + 32u);
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags & (~PXG_CM_eTOUCH_KNOWN);
    statusFlags |= (nbContacts != 0u) ? PXG_CM_eHAS_TOUCH : PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
    const uint numPatches = (nbContacts > 0u) ? 1u : 0u;
    const bool currentlyHasTouch = nbContacts > 0u;
    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);

    if (threadIdxX == 0u)
    {
        pxgArenaSetU(touchChangeFlags + globalElementIndex * 4u, change ? 1u : 0u);
        pxgArenaSetU(patchChangeFlags + globalElementIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);
        pxgArenaSetU(outAddr + 32u,
            pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u)));
        const uint nbAndFlags = pxgArenaU(outAddr + 36u);
        pxgArenaSetU(outAddr + 36u, (nbAndFlags & 0xFFFF0000u) | (nbContacts & 0xFFFFu));

        uint patchIndex = 0xFFFFFFFFu;
        if (nbContacts != 0u)
        {
            patchIndex = pxgScratchAtomicAddU(0u, 64u);

            if ((patchIndex + 64u) > patchBytesLimit)
            {
                pxgScratchAtomicOrU(3u, PXG_OVERFLOW_PATCH_BUFFER);
                patchIndex = 0xFFFFFFFFu;

                statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
                statusFlags |= PXG_CM_eHAS_NO_TOUCH;

                pxgArenaSetU(outAddr + 32u, pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u));
                pxgArenaSetU(outAddr + 36u, nbAndFlags & 0xFFFF0000u);
                pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));

                pxgArenaSetU(touchChangeFlags + globalElementIndex * 4u, previouslyHadTouch ? 1u : 0u);
                pxgArenaSetU(patchChangeFlags + globalElementIndex * 4u, prevPatches != 0u ? 1u : 0u);
            }
            else
            {
                pxgArenaStUint2(outAddr + 0u, pxgAddU64(startContactPatches, patchIndex));
            }
        }
        else
        {
            pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));
        }

        pxgInsertIntoPatchStreamWgsl(materials, patchStream, planeShape, convexShape, patchIndex,
            pxgQuatRotate(planeTransform.q, localNormal), nbContacts);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void convexPlaneNphase_Kernel(uint numTests, uint cmInputs,
    uint cmOutputs, uint shapes, uint transformCache,
    uint contactDistance, uint materials, uint contactStream, uint patchStream,
    uint contactManifolds,
    uint patchAndContactCounters, uint touchChangeFlags,
    uint patchChangeFlags, uint2 startContactPatches, uint2 startContactPoints,
    uint2 startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    float toleranceLength,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    for (uint warpIndex = 0u; warpIndex < PXG_CONVEX_PLANE_WARPS_PER_BLOCK; ++warpIndex)
    {
        const uint globalWarpIndex = groupId.x * PXG_CONVEX_PLANE_WARPS_PER_BLOCK + warpIndex;
        if (globalWarpIndex >= numTests)
            continue;

        pxgConvexPlaneNphaseCoreWgsl(globalWarpIndex, cmInputs, cmOutputs, shapes, transformCache,
            contactDistance, materials, contactStream, patchStream, contactManifolds,
            patchAndContactCounters, touchChangeFlags, patchChangeFlags, startContactPatches,
            startContactPoints, startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit,
            toleranceLength, groupThreadId.x, warpIndex);

        pxgWaveBarrier();
    }
}
#else

void pxgConvexPlaneNphaseCore(uint globalElementIndex, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, PxsMaterialData* materials, uint8_t* contactStream, uint8_t* patchStream,
    PxgPersistentContactManifold* contactManifolds,
    PxgPatchAndContactCounters* patchAndContactCounters, uint* touchChangeFlags,
    uint* patchChangeFlags, uint8_t* startContactPatches, uint8_t* startContactPoints,
    uint8_t* startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    float toleranceLength, uint3 groupThreadId)
{
    const uint threadIdxX = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;

    PxgShape planeShape;
    PxgShape convexShape;
    uint planeCacheRef;
    uint convexCacheRef;
    // The convex shape type can apparently also be PXG_GEOMETRY_BOX.
    pxgLoadShapePairWarp(PXG_GEOMETRY_PLANE, 0xFFFFFFFFu, cmInputs, globalElementIndex, shapes,
        planeShape, planeCacheRef, convexShape, convexCacheRef);

    PxsCachedTransform planeTransformCache;
    PxsCachedTransform convexTransformCache;
    pxgCachedTransformReadWarp(planeTransformCache, transformCache + planeCacheRef);
    pxgCachedTransformReadWarp(convexTransformCache, transformCache + convexCacheRef);

    const PxgTransform planeTransform = planeTransformCache.transform;
    const PxgTransform convexTransform = convexTransformCache.transform;

    const float contactDist = contactDistance[planeCacheRef] + contactDistance[convexCacheRef];

    const PxgVec3 localNormal = pxgVec3(1.0f, 0.0f, 0.0f);

    uint8_t* convexPtrB = (uint8_t*)convexShape.hullOrMeshPtr + sizeof(float4);
    const float4 extents1 = *(float4*)(convexPtrB + sizeof(uint4));
    float4* pVertices = (float4*)(convexPtrB + sizeof(uint4) + sizeof(float4));

    const uint4 tmp2 = *(uint4*)convexPtrB;
    const uint polyData_NbEdgesNbHullVerticesNbPolygons = tmp2.x;
    const uint nbVertices = uint(pxgGetNbVerts(polyData_NbEdgesNbHullVerticesNbPolygons));
    const uint nbPolygons = uint(pxgGetNbPolygons(polyData_NbEdgesNbHullVerticesNbPolygons));
    const uint nbEdges = uint(pxgGetNbEdges(polyData_NbEdgesNbHullVerticesNbPolygons));

    float4* pPolygonPlanes = (float4*)(convexPtrB + sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * nbVertices);

    uint* vRef8NbVertsMinIndex = (uint*)(convexPtrB + sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * nbVertices + sizeof(float4) * nbPolygons);

    uint8_t* facesByEdges8 = (uint8_t*)(convexPtrB + sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * nbVertices + (sizeof(float4) + sizeof(uint)) * nbPolygons +
        sizeof(uint16_t) * 2u * nbEdges);

    uint8_t* polyData_vertexData8 = (uint8_t*)(convexPtrB + sizeof(uint4) + sizeof(float4) +
        sizeof(float4) * nbVertices + (sizeof(float4) + sizeof(uint)) * nbPolygons +
        (sizeof(uint16_t) + sizeof(uint8_t)) * 2u * nbEdges + sizeof(uint8_t) * 3u * nbVertices);

    const PxgVec3 scale = convexShape.scale.scale;
    const PxgQuat rot = convexShape.scale.rotation;

    // Convex to plane: planeTransform.transformInv(convexTransform).
    PxgTransform bToA;
    bToA.q = pxgQuatConjugate(planeTransform.q) * convexTransform.q;
    bToA.p = pxgQuatRotateInv(planeTransform.q, convexTransform.p - planeTransform.p);

    // Rotate the local plane normal to convex hull shape space.
    const PxgVec3 n = pxgNormalizedDivide(pxgQuatRotateInv(bToA.q, localNormal));

    PxgVec3 p = pxgVec3(0.0f, 0.0f, 0.0f);
    float sep = 0.0f;

    bool bRunNarrowphase = true;

    const float minMargin = pxgCalculatePCMConvexMargin(extents1, convexShape.scale.scale,
        toleranceLength);

    PxgPersistentContactManifold* manifoldPtr = &contactManifolds[globalElementIndex];

    uint4* persistentContactManifoldMoreData = (uint4*)(((float4*)manifoldPtr) +
        3u * PXG_MAX_PCM_CONTACTS);
    uint4 persistentContactManifoldMoreDataW = uint4(0u, 0u, 0u, 0u);

    if (threadIdxX < ((sizeof(float4) + 16u * 2u + sizeof(uint) * 4u) / sizeof(uint4)))
        persistentContactManifoldMoreDataW = persistentContactManifoldMoreData[threadIdxX];

    const uint initialNbContacts = pxgWgUniform(pxgShfl(persistentContactManifoldMoreDataW.x, 3u));

    float4* manifoldContactPointsLocalNormalPen = (float4*)manifoldPtr;
    float4* manifoldContactPointsA = ((float4*)manifoldPtr) + PXG_MAX_PCM_CONTACTS;
    float4* manifoldContactPointsB = ((float4*)manifoldPtr) + 2u * PXG_MAX_PCM_CONTACTS;

    float4 pointB = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    float4 pointA = float4(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);

    if (threadIdxX < initialNbContacts)
    {
        pointB = manifoldContactPointsB[threadIdxX];
        pointA = manifoldContactPointsA[threadIdxX];
    }

    // Refresh manifold contacts based on the new transform.
    const PxgVec3 localAInB = pxgTransformInvPoint(bToA, pxgVec3(pointA.x, pointA.y, pointA.z));
    const PxgVec3 localBInB = pxgVec3(pointB.x, pointB.y, pointB.z);
    const PxgVec3 v = localBInB - localAInB;

    const float dist = pxgDot(v, n);

    const PxgVec3 projectedDifference = v - n * dist;

    const float distance2d = pxgMagnitudeSquared(projectedDifference);
    const float projectBreakingThreshold = minMargin * 0.8f;
    const float sqProjectBreakingThreshold = projectBreakingThreshold * projectBreakingThreshold;

    const bool keep = threadIdxX < initialNbContacts && distance2d <= sqProjectBreakingThreshold;
    const uint keepContactW = pxgBallot(keep);
    // Calculate the number of manifold contacts after updating.
    uint nbContacts = countbits(keepContactW);

    // This decides whether contact gen runs at all.
    bRunNarrowphase = pxgWgUniformB(nbContacts != initialNbContacts);

    int mask = 0;

    if (!bRunNarrowphase)
    {
        // thread 0
        uint lane = 0u;
        const PxgVec3 relativePos = pxgShuffleVec3(PXG_FULL_MASK,
            pxgVec3(asfloat(persistentContactManifoldMoreDataW.x),
                asfloat(persistentContactManifoldMoreDataW.y),
                asfloat(persistentContactManifoldMoreDataW.z)), int(lane), PXG_WARP_SIZE);

        // thread 1
        lane = 1u;
        const PxgQuat quatA = pxgQuat(pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane));

        // thread 2
        lane = 2u;
        const PxgQuat quatB = pxgQuat(pxgShfl(asfloat(persistentContactManifoldMoreDataW.x), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.y), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.z), lane),
            pxgShfl(asfloat(persistentContactManifoldMoreDataW.w), lane));

        const float radiusB = sqrt(extents1.x * extents1.x + extents1.y * extents1.y +
            extents1.z * extents1.z);

        bRunNarrowphase = pxgGjkInvalidateBoxConvex(-bToA.p, planeTransform.q, convexTransform.q, relativePos, quatA, quatB, minMargin, radiusB, radiusB, nbContacts, 2u);
    }

    if (bRunNarrowphase)
    {
        // Get the feature index.
        int plane2 = -1;
        const uint bestPlaneBIdx = uint(pxgGetPolygonIndexFromPlaneNormal(nbPolygons,
            (float4*)pPolygonPlanes, scale, rot, -n, (uint8_t*)facesByEdges8, nbEdges, plane2));

        uint totalContacts = 0u;

        for (uint planeIndex = bestPlaneBIdx; planeIndex != 0xFFFFFFFFu;)
        {
            PxgVec3 pInPlaneSpace = pxgVec3(0.0f, 0.0f, 0.0f);
            float signDist = PXG_MAX_REAL;
            const uint polyDesc = vRef8NbVertsMinIndex[bestPlaneBIdx];
            if (threadIdxX < uint(pxgGetNbVerts(polyDesc)))
            {
                const uint index = polyData_vertexData8[uint(pxgGetVRef8(polyDesc)) + threadIdxX];
                const float4 pv = pVertices[index];
                const PxgVec3 pInShapeSpace = pxgVertex2Shape(pxgVec3(pv.x, pv.y, pv.z), scale, rot);
                pInPlaneSpace = pxgTransformPoint(bToA, pInShapeSpace);
                signDist = pInPlaneSpace.x;
            }

            uint flags = pxgBallot(signDist < contactDist);

            uint nbContactsLocal = countbits(flags);

            p = pInPlaneSpace;
            sep = signDist;

            if (nbContactsLocal != 0u)
            {
                if (nbContactsLocal > 16u)
                {
                    flags = uint(pxgGjkReduce(false, false, 4u, p, sep, localNormal,
                        int(nbContactsLocal), int(flags)));
                    // How many contacts we have now.
                    nbContactsLocal = countbits(flags);
                }

                if ((flags & (1u << threadIdxX)) != 0u)
                {
                    const uint index = countbits(flags & ((1u << threadIdxX) - 1u));
                    pxgPlaneContactsS[warpIndex].pos[totalContacts + index] = p;
                    pxgPlaneContactsS[warpIndex].sep[totalContacts + index] = sep;
                }

                totalContacts += nbContactsLocal;
            }

            planeIndex = uint(plane2);
            plane2 = -1;
        }

        nbContacts = totalContacts;

        pxgWaveBarrier();

        if (nbContacts != 0u)
        {
            mask = (1 << int(totalContacts)) - 1;

            if (threadIdxX < nbContacts)
            {
                p = pxgPlaneContactsS[warpIndex].pos[threadIdxX];
                sep = pxgPlaneContactsS[warpIndex].sep[threadIdxX];
            }
            if (nbContacts > 4u)
            {
                mask = pxgGjkReduce(false, false, 4u, p, sep, localNormal, int(nbContacts), mask);
                // How many contacts we have now.
                nbContacts = countbits(uint(mask));
            }

            if ((mask & (1 << int(threadIdxX))) != 0u)
            {
                // Store in the manifold.
                const uint offset = pxgWarpScanExclusiveMask(uint(mask), threadIdxX);

                // p is in plane space, but it is on the surface of the convex.
                // It needs to be on the surface of the plane, and transformed
                // from plane space to convex space.
                const PxgVec3 pInB = pxgTransformInvPoint(bToA, p);
                PxgVec3 pOnPlane = p;
                pOnPlane.x -= sep;

                manifoldContactPointsB[offset] = float4(pInB.x, pInB.y, pInB.z, 0.0f);
                manifoldContactPointsA[offset] = float4(pOnPlane.x, pOnPlane.y, pOnPlane.z, 0.0f);
                manifoldContactPointsLocalNormalPen[offset] = float4(n.x, n.y, n.z, sep);
            }

            if (threadIdxX < 3u)
            {
                const float4 outVal = threadIdxX == 0u
                    ? float4(-bToA.p.x, -bToA.p.y, -bToA.p.z, 0.0f)
                    : (threadIdxX == 1u
                        ? float4(planeTransform.q.x, planeTransform.q.y, planeTransform.q.z,
                            planeTransform.q.w)
                        : float4(convexTransform.q.x, convexTransform.q.y, convexTransform.q.z,
                            convexTransform.q.w));

                (((float4*)manifoldPtr) + 3u * PXG_MAX_PCM_CONTACTS)[threadIdxX] = outVal;
            }
            if (threadIdxX == 0u)
                manifoldPtr->mNbContacts = nbContacts;
        }
    }
    else
    {
        mask = nbContacts >= 32u ? -1 : ((1 << int(nbContacts)) - 1);
        // Load p and sep from the PCM.
        if (threadIdxX < nbContacts)
        {
            p = pxgTransformPoint(bToA, pxgVec3(pointB.x, pointB.y, pointB.z));
            sep = dist;
        }
    }

    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (nbContacts != 0u && threadIdxX == 0u)
    {
        contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes,
            16u * nbContacts);
        forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes,
            4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu; // overflow
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu; // overflow
        }
    }

    contactByteOffset = pxgShfl(contactByteOffset, 0u);
    forceAndIndiceByteOffset = pxgShfl(forceAndIndiceByteOffset, 0u);

    PxsContactManagerOutput* output = cmOutputs + globalElementIndex;

    // Write point and penetration to the contact stream.
    if (contactByteOffset != 0xFFFFFFFFu)
    {
        float4* baseContactStream = (float4*)(contactStream + contactByteOffset);

        if ((mask & (1 << int(threadIdxX))) != 0u)
        {
            const int index = int(pxgWarpScanExclusiveMask(uint(mask), threadIdxX));
            const PxgVec3 worldP = pxgTransformPoint(planeTransform, p);
            baseContactStream[index] = float4(worldP.x, worldP.y, worldP.z, sep);
        }

        output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
        output->contactPoints = startContactPoints + contactByteOffset;
    }
    else
    {
        output->contactForces = (float*)0;
        output->contactPoints = (uint8_t*)0;
    }

    uint allflags = ((uint*)(&((cmOutputs + globalElementIndex)->allflagsStart)))[0];

    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (nbContacts != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;

    const uint numPatches = (nbContacts > 0u) ? 1u : 0u;

    const bool currentlyHasTouch = nbContacts > 0u;

    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
    touchChangeFlags[globalElementIndex] = change ? 1u : 0u;
    patchChangeFlags[globalElementIndex] = (prevPatches != numPatches) ? 1u : 0u;

    if (threadIdxX == 0u)
    {
        ((uint*)(&((cmOutputs + globalElementIndex)->allflagsStart)))[0] =
            pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u));
        cmOutputs[globalElementIndex].nbContacts = uint16_t(nbContacts);
    }

    // Fill in patch information.
    uint patchIndex = 0xFFFFFFFFu;
    if (nbContacts != 0u && threadIdxX == 0u)
    {
        patchIndex = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, 64u);

        if ((patchIndex + 64u) > patchBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu; // overflow

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            ((uint*)(&((cmOutputs + globalElementIndex)->allflagsStart)))[0] =
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u);
            cmOutputs[globalElementIndex].nbContacts = 0u;

            touchChangeFlags[globalElementIndex] = previouslyHadTouch ? 1u : 0u;
            patchChangeFlags[globalElementIndex] = prevPatches != 0u ? 1u : 0u;
        }
        else
        {
            (cmOutputs + globalElementIndex)->contactPatches = startContactPatches + patchIndex;
        }
    }

    if (threadIdxX == 0u)
    {
        pxgInsertIntoPatchStream(materials, patchStream, planeShape, convexShape, patchIndex,
            pxgQuatRotate(planeTransform.q, localNormal), nbContacts);
    }
}

[shader("compute")]
[numthreads(32, 4, 1)]
void convexPlaneNphase_Kernel(uint numTests, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, PxsMaterialData* materials, uint8_t* contactStream, uint8_t* patchStream,
    PxgPersistentContactManifold* contactManifolds,
    PxgPatchAndContactCounters* patchAndContactCounters, uint* touchChangeFlags,
    uint* patchChangeFlags, uint8_t* startContactPatches, uint8_t* startContactPoints,
    uint8_t* startContactForces, uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit,
    float toleranceLength, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint globalWarpIndex = groupId.x * groupDim.y + groupThreadId.y;

    if (globalWarpIndex >= numTests)
        return;

    pxgConvexPlaneNphaseCore(globalWarpIndex, cmInputs, cmOutputs, shapes, transformCache,
        contactDistance, materials, contactStream, patchStream, contactManifolds,
        patchAndContactCounters, touchChangeFlags, patchChangeFlags, startContactPatches,
        startContactPoints, startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit,
        toleranceLength, groupThreadId);
}
#endif

// ---------------------------------------------------------------------------
// convexMeshMidphase.cu: triangleTriangleOverlaps

groupshared PxgSchlockGjkOutput pxgTriTriGjkOutput[PXG_NP_TRIMESH_WARPS_PER_BLOCK];
groupshared PxgSchlockGjkCachedData pxgTriTriGjkCachedData[PXG_NP_TRIMESH_WARPS_PER_BLOCK];
groupshared PxgVec3 pxgTriTriPoints[PXG_NP_TRIMESH_WARPS_PER_BLOCK * 16u];

struct PxgTriTriGjkBuffers : IPxgGjkBuffers
{
    uint warpIndex;

    PxgVec3 getVA(uint i) { return pxgTriTriPoints[warpIndex * 16u + i]; }
    PxgVec3 getVB(uint i) { return pxgTriTriPoints[warpIndex * 16u + 8u + i]; }

    uint getCacheSize() { return pxgTriTriGjkCachedData[warpIndex].size; }
    void setCacheSize(uint s) { pxgTriTriGjkCachedData[warpIndex].size = s; }
    PxgSchlockCachedVertex getCacheVertex(uint i)
    {
        return pxgTriTriGjkCachedData[warpIndex].vertices[i];
    }
    void setCacheVertex(uint i, PxgSchlockCachedVertex v)
    {
        pxgTriTriGjkCachedData[warpIndex].vertices[i] = v;
    }
    void setCacheNormal(uint i, PxgVec3 n)
    {
        pxgTriTriGjkCachedData[warpIndex].normals[i] = n;
    }
    void setCacheNormalD(uint i, float d)
    {
        pxgTriTriGjkCachedData[warpIndex].normalsD[i] = d;
    }
    float loadCacheFloat(uint idx)
    {
        return pxgSchlockCachedDataGetFloat(pxgTriTriGjkCachedData[warpIndex], idx);
    }

    void setOutputDirection(PxgVec3 dir)
    {
        pxgTriTriGjkOutput[warpIndex].direction = dir;
    }
    void setOutputBounds(float lowerBound, float upperBound)
    {
        pxgTriTriGjkOutput[warpIndex].lowerBound = lowerBound;
        pxgTriTriGjkOutput[warpIndex].upperBound = upperBound;
    }
    void setOutputDegenerate(uint8_t degenerate)
    {
        pxgTriTriGjkOutput[warpIndex].degenerate = degenerate;
    }
    void setOutputClosestPointDir(PxgVec3 dir)
    {
        pxgTriTriGjkOutput[warpIndex].closestPointDir = dir;
    }
    void setOutputClosestPoints(PxgVec3 a, PxgVec3 b)
    {
        pxgTriTriGjkOutput[warpIndex].closestPointA = a;
        pxgTriTriGjkOutput[warpIndex].closestPointB = b;
    }
    PxgVec3 getOutputDirection() { return pxgTriTriGjkOutput[warpIndex].direction; }
    PxgVec3 getOutputClosestPointDir()
    {
        return pxgTriTriGjkOutput[warpIndex].closestPointDir;
    }
    bool isOutputDegenerate() { return pxgTriTriGjkOutput[warpIndex].degenerate != 0u; }
};

void pxgReadTriangleMeshInto(uint8_t* trimeshGeomPtr, out PxgTriangleMesh mesh)
{
    PxgBV32DataPacked* bv32PackedNodes;
    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    pxgReadTriangleMesh2(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    mesh.bv32PackedNodes = (uint64_t)bv32PackedNodes;
    mesh.trimeshVerts = trimeshVerts;
    mesh.indices = trimeshTriIndices;
}

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void triangleTriangleOverlaps(uint numWorkItems, uint cmInputs,
    uint transformCache, uint contactDistances, uint gpuShapes,
    uint cmOutputs, uint overlaps,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint threadIndexInWarp = groupThreadId.x;

    for (uint warpIndex = 0u; warpIndex < PXG_NP_TRIMESH_WARPS_PER_BLOCK; ++warpIndex)
    {
        const uint globalWarpIndex = groupId.x * PXG_NP_TRIMESH_WARPS_PER_BLOCK + warpIndex;
        if (globalWarpIndex >= numWorkItems)
            continue;

        const uint ptsBase = warpIndex * 16u;
        const PxgContactManagerInput npWorkItem =
            pxgArenaLdContactManagerInputGjk(cmInputs + globalWarpIndex * 16u);

        const uint transformCacheRef0 = npWorkItem.transformCacheRef0;
        const uint transformCacheRef1 = npWorkItem.transformCacheRef1;

        const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
        const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);
        const PxsCachedTransform transform0 = pxgArenaLdCachedTransform(transformCache + transformCacheRef0 * 32u);
        const PxsCachedTransform transform1 = pxgArenaLdCachedTransform(transformCache + transformCacheRef1 * 32u);

        uint meshPtr0 = shape0.hullOrMeshPtrLo;
        uint meshPtr1 = shape1.hullOrMeshPtrLo;
        uint nodes0, verts0, idx0;
        uint nodes1, verts1, idx1;
        pxgReadTriangleMesh2Wgsl(meshPtr0, nodes0, verts0, idx0);
        pxgReadTriangleMesh2Wgsl(meshPtr1, nodes1, verts1, idx1);

        const float contactDistance = pxgArenaF(contactDistances + transformCacheRef0 * 4u) +
            pxgArenaF(contactDistances + transformCacheRef1 * 4u);

        PxgTransform aToB;
        aToB.q = pxgQuatConjugate(transform1.transform.q) * transform0.transform.q;
        aToB.p = pxgQuatRotateInv(transform1.transform.q,
            transform0.transform.p - transform1.transform.p);

        PxgVec3 min0 = pxgArenaLdVec3(nodes0 + threadIndexInWarp * 16u);
        PxgVec3 max0 = pxgArenaLdVec3(nodes0 + 512u + threadIndexInWarp * 16u);
        const uint nbNodes0 = pxgArenaU(nodes0 + 1152u);
        const uint mask0 = nbNodes0 >= 32u ? 0xFFFFFFFFu : ((1u << nbNodes0) - 1u);

        PxgVec3 min1 = pxgArenaLdVec3(nodes1 + threadIndexInWarp * 16u);
        PxgVec3 max1 = pxgArenaLdVec3(nodes1 + 512u + threadIndexInWarp * 16u);
        const uint nbNodes1 = pxgArenaU(nodes1 + 1152u);
        const uint mask1 = nbNodes1 >= 32u ? 0xFFFFFFFFu : ((1u << nbNodes1) - 1u);

        float tmp;
        pxgMinIndex(min0.x, mask0, tmp); min0.x = tmp;
        pxgMinIndex(min0.y, mask0, tmp); min0.y = tmp;
        pxgMinIndex(min0.z, mask0, tmp); min0.z = tmp;
        pxgMaxIndex(max0.x, mask0, tmp); max0.x = tmp;
        pxgMaxIndex(max0.y, mask0, tmp); max0.y = tmp;
        pxgMaxIndex(max0.z, mask0, tmp); max0.z = tmp;

        pxgMinIndex(min1.x, mask1, tmp); min1.x = tmp;
        pxgMinIndex(min1.y, mask1, tmp); min1.y = tmp;
        pxgMinIndex(min1.z, mask1, tmp); min1.z = tmp;
        pxgMaxIndex(max1.x, mask1, tmp); max1.x = tmp;
        pxgMaxIndex(max1.y, mask1, tmp); max1.y = tmp;
        pxgMaxIndex(max1.z, mask1, tmp); max1.z = tmp;

        if (threadIndexInWarp == 0u)
            pxgTriTriGjkCachedData[warpIndex].size = 0u;

        if (threadIndexInWarp < 8u)
        {
            const PxgVec3 pos0 = pxgVec3((threadIndexInWarp & 1u) != 0u ? min0.x : max0.x,
                (threadIndexInWarp & 2u) != 0u ? min0.y : max0.y,
                (threadIndexInWarp & 4u) != 0u ? min0.z : max0.z);

            pxgTriTriPoints[ptsBase + threadIndexInWarp] = pos0;

            const PxgVec3 pos1 = pxgVec3((threadIndexInWarp & 1u) != 0u ? min1.x : max1.x,
                (threadIndexInWarp & 2u) != 0u ? min1.y : max1.y,
                (threadIndexInWarp & 4u) != 0u ? min1.z : max1.z);

            pxgTriTriPoints[ptsBase + threadIndexInWarp + 8u] = pos1;
        }

        pxgWaveBarrier();

        if (threadIndexInWarp < 16u)
        {
            const PxgMeshScale sc = threadIndexInWarp < 8u ? shape0.scale : shape1.scale;

            PxgVec3 v = pxgVertex2Shape(pxgTriTriPoints[ptsBase + threadIndexInWarp], sc.scale,
                sc.rotation);

            if (threadIndexInWarp < 8u)
                v = pxgTransformPoint(aToB, v);

            pxgTriTriPoints[ptsBase + threadIndexInWarp] = v;
        }

        pxgWaveBarrier();

        const float convergenceRatio = 1.0f - 0.000225f;

        const float sqDist = pxgDot(aToB.p, aToB.p);
        const PxgVec3 initialDir = sqDist > 0.0f ? pxgNormalizedDivide(aToB.p)
            : pxgVec3(0.0f, 1.0f, 0.0f);

        PxgTriTriGjkBuffers triCtx;
        triCtx.warpIndex = warpIndex;
        const uint result = pxgGjk(triCtx, 8u, 8u, initialDir, contactDistance, convergenceRatio);

        if (threadIndexInWarp == 0u)
            pxgArenaAtomicSetU8Gjk(overlaps + globalWarpIndex, (result != PXG_GJK_RESULT_DISTANT) ? 1u : 0u);

        pxgWaveBarrier();
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void triangleTriangleOverlaps(uint numWorkItems, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, float* contactDistances, PxgShape* gpuShapes,
    PxsContactManagerOutput* cmOutputs, uint8_t* overlaps,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint3 groupDim,
    uint gridBlocks)
{
    const uint threadIndexInWarp = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;
    const uint ptsBase = warpIndex * 16u;

    const uint globalWarpIndex = warpIndex + groupId.x * groupDim.y;

    if (globalWarpIndex >= numWorkItems)
        return;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, globalWarpIndex);

    const uint transformCacheRef0 = npWorkItem.transformCacheRef0;
    const uint transformCacheRef1 = npWorkItem.transformCacheRef1;
    const uint shapeRef0 = npWorkItem.shapeRef0;
    const uint shapeRef1 = npWorkItem.shapeRef1;

    PxgShape shape0;
    PxgShape shape1;
    PxsCachedTransform transform0;
    PxsCachedTransform transform1;
    PxgTriangleMesh mesh0;
    PxgTriangleMesh mesh1;

    pxgShapeReadWarp(shape0, gpuShapes + shapeRef0);
    pxgShapeReadWarp(shape1, gpuShapes + shapeRef1);
    pxgCachedTransformReadWarp(transform0, transformCache + transformCacheRef0);
    pxgCachedTransformReadWarp(transform1, transformCache + transformCacheRef1);
    pxgWaveBarrier();
    pxgReadTriangleMeshInto((uint8_t*)shape0.hullOrMeshPtr, mesh0);
    pxgReadTriangleMeshInto((uint8_t*)shape1.hullOrMeshPtr, mesh1);

    const float contactDistance = contactDistances[transformCacheRef0] +
        contactDistances[transformCacheRef1];

    PxgTransform aToB;
    aToB.q = pxgQuatConjugate(transform1.transform.q) * transform0.transform.q;
    aToB.p = pxgQuatRotateInv(transform1.transform.q,
        transform0.transform.p - transform1.transform.p);

    PxgBV32DataPacked* nodes0 = (PxgBV32DataPacked*)mesh0.bv32PackedNodes;
    PxgBV32DataPacked* nodes1 = (PxgBV32DataPacked*)mesh1.bv32PackedNodes;

    PxgVec3 min0 = pxgVec3(nodes0[0].mMin[threadIndexInWarp].x, nodes0[0].mMin[threadIndexInWarp].y,
        nodes0[0].mMin[threadIndexInWarp].z);
    PxgVec3 max0 = pxgVec3(nodes0[0].mMax[threadIndexInWarp].x, nodes0[0].mMax[threadIndexInWarp].y,
        nodes0[0].mMax[threadIndexInWarp].z);
    const uint mask0 = nodes0[0].mNbNodes >= 32u ? 0xFFFFFFFFu : ((1u << nodes0[0].mNbNodes) - 1u);

    PxgVec3 min1 = pxgVec3(nodes1[0].mMin[threadIndexInWarp].x, nodes1[0].mMin[threadIndexInWarp].y,
        nodes1[0].mMin[threadIndexInWarp].z);
    PxgVec3 max1 = pxgVec3(nodes1[0].mMax[threadIndexInWarp].x, nodes1[0].mMax[threadIndexInWarp].y,
        nodes1[0].mMax[threadIndexInWarp].z);
    const uint mask1 = nodes1[0].mNbNodes >= 32u ? 0xFFFFFFFFu : ((1u << nodes1[0].mNbNodes) - 1u);

    float tmp;
    pxgMinIndex(min0.x, mask0, tmp); min0.x = tmp;
    pxgMinIndex(min0.y, mask0, tmp); min0.y = tmp;
    pxgMinIndex(min0.z, mask0, tmp); min0.z = tmp;
    pxgMaxIndex(max0.x, mask0, tmp); max0.x = tmp;
    pxgMaxIndex(max0.y, mask0, tmp); max0.y = tmp;
    pxgMaxIndex(max0.z, mask0, tmp); max0.z = tmp;

    pxgMinIndex(min1.x, mask1, tmp); min1.x = tmp;
    pxgMinIndex(min1.y, mask1, tmp); min1.y = tmp;
    pxgMinIndex(min1.z, mask1, tmp); min1.z = tmp;
    pxgMaxIndex(max1.x, mask1, tmp); max1.x = tmp;
    pxgMaxIndex(max1.y, mask1, tmp); max1.y = tmp;
    pxgMaxIndex(max1.z, mask1, tmp); max1.z = tmp;

    if (threadIndexInWarp == 0u)
        pxgTriTriGjkCachedData[warpIndex].size = 0u;

    if (threadIndexInWarp < 8u)
    {
        const PxgVec3 pos0 = pxgVec3((threadIndexInWarp & 1u) != 0u ? min0.x : max0.x,
            (threadIndexInWarp & 2u) != 0u ? min0.y : max0.y,
            (threadIndexInWarp & 4u) != 0u ? min0.z : max0.z);

        pxgTriTriPoints[ptsBase + threadIndexInWarp] = pos0;

        const PxgVec3 pos1 = pxgVec3((threadIndexInWarp & 1u) != 0u ? min1.x : max1.x,
            (threadIndexInWarp & 2u) != 0u ? min1.y : max1.y,
            (threadIndexInWarp & 4u) != 0u ? min1.z : max1.z);

        pxgTriTriPoints[ptsBase + threadIndexInWarp + 8u] = pos1;
    }

    // Now scale them.
    pxgWaveBarrier();

    if (threadIndexInWarp < 16u)
    {
        const PxgShape shape = threadIndexInWarp < 8u ? shape0 : shape1;

        PxgVec3 v = pxgVertex2Shape(pxgTriTriPoints[ptsBase + threadIndexInWarp], shape.scale.scale,
            shape.scale.rotation);

        if (threadIndexInWarp < 8u)
            v = pxgTransformPoint(aToB, v);

        pxgTriTriPoints[ptsBase + threadIndexInWarp] = v;
    }

    pxgWaveBarrier();

    const float convergenceRatio = 1.0f - 0.000225f;

    const float sqDist = pxgDot(aToB.p, aToB.p);
    const PxgVec3 initialDir = sqDist > 0.0f ? pxgNormalizedDivide(aToB.p)
        : pxgVec3(0.0f, 1.0f, 0.0f);

    PxgTriTriGjkBuffers triCtx;
    triCtx.warpIndex = warpIndex;
    const uint result = pxgGjk(triCtx, 8u, 8u, initialDir, contactDistance, convergenceRatio);

    if (threadIndexInWarp == 0u)
        overlaps[globalWarpIndex] = (result != PXG_GJK_RESULT_DISTANT) ? 1u : 0u;
}
#endif

// ===========================================================================
// geomutils GuRefGjkEpa.h + GuConvexSupport.h + geometry/PxConvexCoreGeometry.h
// ===========================================================================

float pxgSign(float a) { return (a > 0.0f ? 1.0f : 0.0f) - (a < 0.0f ? 1.0f : 0.0f); }

// PxMathUtils.h: PxComputeBasisVectors()
void pxgComputeBasisVectors(PxgVec3 dir, out PxgVec3 right, out PxgVec3 up)
{
    if (abs(dir.y) <= 0.9999f)
    {
        right = pxgNormalizedDivide(pxgVec3(dir.z, 0.0f, -dir.x));
        // dir and right are unit vectors and orthogonal, so `up` needs no
        // normalization.
        up = pxgVec3(dir.y * right.z, dir.z * right.x - dir.x * right.z, -dir.y * right.x);
    }
    else
    {
        right = pxgVec3(1.0f, 0.0f, 0.0f);
        up = pxgNormalizedDivide(pxgVec3(0.0f, dir.z, -dir.y));
    }
}

PxgQuat pxgQuatFromAngleAxis(float angle, PxgVec3 axis)
{
    const float half = angle * 0.5f;
    float s, c;
    sincos(half, s, c);
    PxgQuat q;
    q.x = axis.x * s;
    q.y = axis.y * s;
    q.z = axis.z * s;
    q.w = c;
    return q;
}

PxgMat33 pxgMat33CreateDiagonal(PxgVec3 d)
{
    PxgMat33 m;
    m.column0 = pxgVec3(d.x, 0.0f, 0.0f);
    m.column1 = pxgVec3(0.0f, d.y, 0.0f);
    m.column2 = pxgVec3(0.0f, 0.0f, d.z);
    return m;
}

PxgVec3 pxgMat33TransformTranspose(PxgMat33 m, PxgVec3 v)
{
    return pxgVec3(pxgDot(m.column0, v), pxgDot(m.column1, v), pxgDot(m.column2, v));
}

// PxVec4 helpers (the reference stores contact patches as PxVec4).
PxgVec4 pxgVec4FromVec3(PxgVec3 v, float w)
{
    PxgVec4 r;
    r.x = v.x;
    r.y = v.y;
    r.z = v.z;
    r.w = w;
    return r;
}

PxgVec3 pxgVec4XYZ(PxgVec4 v) { return pxgVec3(v.x, v.y, v.z); }

float pxgVec4DotPlane(PxgVec4 plane, PxgVec3 p) { return plane.x * p.x + plane.y * p.y + plane.z * p.z + plane.w; }

float pxgPlaneDotPoint(PxgVec4 plane, PxgVec3 p) { return pxgVec4DotPlane(plane, p); }

// ---------------------------------------------------------------------------
// PxConvexCoreGeometry.h: PxConvexCore::Type

static const uint PXG_CONVEXCORE_POINT = 0u;
static const uint PXG_CONVEXCORE_SEGMENT = 1u;
static const uint PXG_CONVEXCORE_BOX = 2u;
static const uint PXG_CONVEXCORE_ELLIPSOID = 3u;
static const uint PXG_CONVEXCORE_CYLINDER = 4u;
static const uint PXG_CONVEXCORE_CONE = 5u;
static const uint PXG_CONVEXCORE_POINTS = 6u;
static const uint PXG_CONVEXCORE_COUNT = 7u;

static const uint PXG_CONVEXCORE_MAX_CORE_SIZE = 40u;
static const uint PXG_CONVEXCORE_MAX_FACE_POINTS = 4u;

struct PxgConvexCoreSegmentCore { float length; };
struct PxgConvexCoreBoxCore { PxgVec3 extents; };
struct PxgConvexCoreEllipsoidCore { PxgVec3 radii; };
struct PxgConvexCoreCylinderCore { float height; float radius; };
struct PxgConvexCoreConeCore { float height; float radius; };

// `points` is an opaque handle: SPIR-V rejects groupshared structs with
// device-pointer members.
struct PxgConvexCorePointsCore
{
#if PXG_WGSL
    uint points;
#else
    uint64_t points;
#endif
    PxgVec3 S;
    PxgQuat R;
    uint8_t numPoints;
    uint8_t stride;
    uint8_t pad[2];
};

// GuConvexSupport.h: ConvexShape -- typed core words + inline trimesh/tetmesh
// vertices so SPIR-V never sees byte-pointer casts or stack addresses.
struct PxgConvexShape
{
    uint coreType;
    uint coreWords[10];
    PxgVec3 inlinePoints[4];
    uint useInlinePoints;
    float margin;
    PxgTransform pose;
};

void pxgPackPointsCore(inout PxgConvexShape s, PxgConvexCorePointsCore c)
{
#if PXG_WGSL
    s.coreWords[0] = c.points;
    s.coreWords[1] = 0u;
#else
    s.coreWords[0] = uint(c.points & 0xffffffffull);
    s.coreWords[1] = uint(c.points >> 32);
#endif
    s.coreWords[2] = asuint(c.S.x);
    s.coreWords[3] = asuint(c.S.y);
    s.coreWords[4] = asuint(c.S.z);
    s.coreWords[5] = asuint(c.R.x);
    s.coreWords[6] = asuint(c.R.y);
    s.coreWords[7] = asuint(c.R.z);
    s.coreWords[8] = asuint(c.R.w);
    s.coreWords[9] = uint(c.numPoints) | (uint(c.stride) << 8);
}

PxgConvexCorePointsCore pxgUnpackPointsCore(PxgConvexShape s)
{
    PxgConvexCorePointsCore c;
#if PXG_WGSL
    c.points = s.coreWords[0];
#else
    c.points = uint64_t(s.coreWords[0]) | (uint64_t(s.coreWords[1]) << 32);
#endif
    c.S = pxgVec3(asfloat(s.coreWords[2]), asfloat(s.coreWords[3]), asfloat(s.coreWords[4]));
    c.R = pxgQuat(asfloat(s.coreWords[5]), asfloat(s.coreWords[6]), asfloat(s.coreWords[7]),
        asfloat(s.coreWords[8]));
    c.numPoints = uint8_t(s.coreWords[9] & 0xffu);
    c.stride = uint8_t((s.coreWords[9] >> 8) & 0xffu);
    c.pad[0] = 0u;
    c.pad[1] = 0u;
    return c;
}

PxgVec3 pxgConvexCorePointsGetPoint(PxgConvexShape s, PxgConvexCorePointsCore core, uint idx)
{
    if (s.useInlinePoints != 0u)
        return s.inlinePoints[idx];
#if PXG_WGSL
    return pxgArenaLdVec3(core.points + idx * uint(core.stride));
#else
    return *(PxgVec3*)(((uint8_t*)core.points) + idx * uint(core.stride));
#endif
}

// GuConvexSupport.h: ConvexCore::localSupport<T>()
PxgVec3 pxgConvexCoreLocalSupport(PxgConvexShape s, PxgVec3 dir)
{
    const uint type = s.coreType;
    if (type == PXG_CONVEXCORE_POINT)
    {
        return pxgVec3(0.0f, 0.0f, 0.0f);
    }
    else if (type == PXG_CONVEXCORE_SEGMENT)
    {
        const float length = asfloat(s.coreWords[0]);
        return pxgVec3(pxgSign(dir.x) * length * 0.5f, 0.0f, 0.0f);
    }
    else if (type == PXG_CONVEXCORE_BOX)
    {
        const PxgVec3 extents = pxgVec3(asfloat(s.coreWords[0]), asfloat(s.coreWords[1]),
            asfloat(s.coreWords[2]));
        return pxgVec3(pxgSign(dir.x) * extents.x * 0.5f,
            pxgSign(dir.y) * extents.y * 0.5f, pxgSign(dir.z) * extents.z * 0.5f);
    }
    else if (type == PXG_CONVEXCORE_ELLIPSOID)
    {
        const PxgVec3 radii = pxgVec3(asfloat(s.coreWords[0]), asfloat(s.coreWords[1]),
            asfloat(s.coreWords[2]));
        const PxgMat33 xform = pxgMat33CreateDiagonal(radii);
        const PxgVec3 dir1 = pxgNormalizedDivide(pxgMat33TransformTranspose(xform, dir));
        return pxgMat33Transform(xform, dir1);
    }
    else if (type == PXG_CONVEXCORE_CYLINDER)
    {
        const float h = asfloat(s.coreWords[0]) * 0.5f;
        const float r = asfloat(s.coreWords[1]);
        const PxgVec3 d = pxgNormalizedDivide(dir);
        const float eps = 1e-5f;
        if (abs(d.y) < eps && abs(d.z) < eps)
            return pxgVec3(pxgSign(d.x) * h, r, 0.0f);
        return pxgVec3(pxgSign(d.x) * h, 0.0f, 0.0f) +
            pxgNormalizedDivide(pxgVec3(0.0f, d.y, d.z)) * r;
    }
    else if (type == PXG_CONVEXCORE_CONE)
    {
        const float h = asfloat(s.coreWords[0]);
        const float r = asfloat(s.coreWords[1]);
        const float sinA = r / sqrt(h * h + r * r);
        const float halfH = h * 0.5f;
        const PxgVec3 d = pxgNormalizedDivide(dir);
        const float eps = 1e-5f;
        if (d.x > sinA)
            return pxgVec3(halfH, 0.0f, 0.0f);
        if (abs(d.y) < eps && abs(d.z) < eps)
            return pxgVec3(-halfH, r, 0.0f);
        return pxgVec3(-halfH, 0.0f, 0.0f) + pxgNormalizedDivide(pxgVec3(0.0f, d.y, d.z)) * r;
    }
    else if (type == PXG_CONVEXCORE_POINTS)
    {
        const PxgConvexCorePointsCore core = pxgUnpackPointsCore(s);
        if ((s.useInlinePoints == 0u && s.coreWords[0] == 0u && s.coreWords[1] == 0u) || core.numPoints == 0u)
            return pxgVec3(0.0f, 0.0f, 0.0f);
        const PxgVec3 d = pxgQuatRotateInv(core.R,
            pxgMul(core.S, pxgQuatRotate(core.R, dir)));
        if (pxgMagnitude(d) < PXG_EPS_REAL)
            return pxgVec3(0.0f, 0.0f, 0.0f);
        uint index = 0u;
        float maxDot = -PXG_MAX_REAL;
        for (uint i = 0u; i < uint(core.numPoints); ++i)
        {
            const PxgVec3 p = pxgConvexCorePointsGetPoint(s, core, i);
            const float dot = pxgDot(d, p);
            if (dot > maxDot)
            {
                maxDot = dot;
                index = i;
            }
        }
        const PxgVec3 point = pxgConvexCorePointsGetPoint(s, core, index);
        return pxgQuatRotateInv(core.R, pxgMul(core.S, pxgQuatRotate(core.R, point)));
    }

    return pxgVec3(0.0f, 0.0f, 0.0f);
}

// GuConvexSupport.h: reducePolygon() -- select up to 4 points forming the
// biggest polygon.
uint pxgReducePolygon<let N : int>(PxgVec3 points[N], uint count, uint stride, PxgVec3 normal,
    out uint inds[4], bool keep1st)
{
    inds[0] = 0u;
    inds[1] = 0u;
    inds[2] = 0u;
    inds[3] = 0u;
    const float eps = PXG_EPS_REAL;

    uint pi0 = 0xFFFFFFFFu;
    uint pi1 = 0xFFFFFFFFu;
    if (keep1st)
    {
        pi0 = 0u;
        float maxDist = -PXG_MAX_REAL;
        const PxgVec3 p0 = points[0];
        for (uint j = 0u; j < count; ++j)
        {
            const PxgVec3 p1 = points[j * stride];
            const float dist = pxgMagnitudeSquared(p1 - p0);
            if (dist > maxDist + eps)
            {
                maxDist = dist;
                pi1 = j;
            }
        }
    }
    else
    {
        float maxDist = -PXG_MAX_REAL;
        for (uint i = 0u; i < count; ++i)
        {
            const PxgVec3 p0 = points[i * stride];
            for (uint j = 0u; j < count; ++j)
            {
                const PxgVec3 p1 = points[j * stride];
                const float dist = pxgMagnitudeSquared(p1 - p0);
                if (dist > maxDist + eps)
                {
                    maxDist = dist;
                    pi0 = i;
                    pi1 = j;
                }
            }
        }
    }

    if (pi0 == 0xFFFFFFFFu || pi1 == 0xFFFFFFFFu)
        return 0u;

    if (pi0 == pi1)
    {
        inds[0] = pi0;
        return 1u;
    }

    uint pi2 = 0xFFFFFFFFu;
    uint pi3 = 0xFFFFFFFFu;
    {
        const PxgVec3 p0 = points[pi0 * stride];
        const PxgVec3 p1 = points[pi1 * stride];
        const PxgVec3 n01 = pxgCross(normal, p1 - p0);
        float minDist = 0.0f;
        float maxDist = 0.0f;
        for (uint i = 0u; i < count; ++i)
        {
            const float d = pxgDot(n01, points[i * stride] - p0);
            if (d < minDist - eps)
            {
                pi2 = i;
                minDist = d;
            }
            if (d > maxDist + eps)
            {
                pi3 = i;
                maxDist = d;
            }
        }
    }

    uint numPoints = 0u;
    inds[numPoints++] = pi0;
    inds[numPoints++] = pi1;
    if (pi2 != 0xFFFFFFFFu && pi2 != pi0 && pi2 != pi1)
        inds[numPoints++] = pi2;
    if (pi3 != 0xFFFFFFFFu && pi3 != pi0 && pi3 != pi1 && pi3 != pi2)
        inds[numPoints++] = pi3;

    return numPoints;
}

// GuConvexSupport.h: rotatePoints() -- rotate around the center-normal until
// the 1st point matches the reference point.
void pxgRotatePoints(PxgVec3 center, PxgVec3 ref, PxgVec3 normal, inout PxgVec3 points[4],
    uint count)
{
    const float eps = PXG_EPS_REAL;
    PxgVec3 dir0 = points[0] - center;
    if (pxgNormalizeDivide(dir0) < eps)
        return;
    PxgVec3 dir1 = ref - center + normal * pxgDot(normal, ref - center);
    if (pxgNormalizeDivide(dir1) < eps)
        return;
    PxgVec3 axis = pxgCross(dir0, dir1);
    if (pxgNormalizeDivide(axis) < eps)
        return;
    axis = pxgDot(normal, axis) > 0.0f ? normal : -normal;
    const float angle = acos(clamp(pxgDot(dir0, dir1), -1.0f, 1.0f));
    const PxgQuat rot = pxgQuatFromAngleAxis(angle, axis);
    for (uint i = 0u; i < count; ++i)
        points[i] = pxgQuatRotate(rot, points[i] - center) + center;
}

// GuConvexSupport.h: ConvexCore::contactFace<T>()
uint pxgConvexCoreContactFace(PxgConvexShape s, PxgVec3 dir, PxgVec3 ref,
    inout PxgVec3 faceNormal, out PxgVec3 facePoints[4])
{
    facePoints[0] = pxgVec3(0.0f, 0.0f, 0.0f);
    facePoints[1] = pxgVec3(0.0f, 0.0f, 0.0f);
    facePoints[2] = pxgVec3(0.0f, 0.0f, 0.0f);
    facePoints[3] = pxgVec3(0.0f, 0.0f, 0.0f);

    const uint type = s.coreType;
    const float dEps1 = 0.99f;
    const float dEps2 = 0.14f; // ~cos(8), ~cos(90 - 8)
    const float eps = PXG_EPS_REAL;

    if (type == PXG_CONVEXCORE_POINT)
        return 0u;

    if (type == PXG_CONVEXCORE_SEGMENT)
    {
        uint numPoints = 0u;
        const float length = asfloat(s.coreWords[0]);
        const PxgVec3 d = pxgNormalizedDivide(dir);
        faceNormal = pxgVec3(0.0f, 0.0f, 0.0f);
        if (abs(d.x) < dEps2)
        {
            faceNormal = pxgNormalizedDivide(pxgVec3(0.0f, d.y, d.z));
            facePoints[0] = pxgVec3(length * 0.5f, 0.0f, 0.0f);
            facePoints[1] = pxgVec3(-length * 0.5f, 0.0f, 0.0f);
            numPoints = 2u;
        }
        return numPoints;
    }

    if (type == PXG_CONVEXCORE_BOX)
    {
        uint numPoints = 0u;
        const PxgVec3 extents = pxgVec3(asfloat(s.coreWords[0]), asfloat(s.coreWords[1]),
            asfloat(s.coreWords[2]));
        const PxgVec3 d = pxgNormalizedDivide(dir);
        faceNormal = pxgVec3(0.0f, 0.0f, 0.0f);
        for (uint axis0 = 0u; axis0 < 3u && numPoints == 0u; ++axis0)
        {
            const uint axis1 = (axis0 + 1u) % 3u;
            const uint axis2 = (axis0 + 2u) % 3u;
            if (abs(pxgGet(d, axis0)) > dEps1 &&
                (pxgGet(extents, axis1) > eps || pxgGet(extents, axis2) > eps))
            {
                pxgSet(faceNormal, axis0, pxgSign(pxgGet(d, axis0)));

                pxgSet(facePoints[0], axis0, pxgSign(pxgGet(d, axis0)) * pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[0], axis1, pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[0], axis2, pxgGet(extents, axis2) * 0.5f);

                pxgSet(facePoints[1], axis0, pxgSign(pxgGet(d, axis0)) * pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[1], axis1, -pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[1], axis2, pxgGet(extents, axis2) * 0.5f);

                pxgSet(facePoints[2], axis0, pxgSign(pxgGet(d, axis0)) * pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[2], axis1, -pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[2], axis2, -pxgGet(extents, axis2) * 0.5f);

                pxgSet(facePoints[3], axis0, pxgSign(pxgGet(d, axis0)) * pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[3], axis1, pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[3], axis2, -pxgGet(extents, axis2) * 0.5f);

                numPoints = 4u;
            }
            else if (abs(pxgGet(d, axis0)) < dEps2 && pxgGet(extents, axis0) > eps &&
                (abs(pxgGet(d, axis1)) < dEps1 || pxgGet(extents, axis2) < eps) &&
                (abs(pxgGet(d, axis2)) < dEps1 || pxgGet(extents, axis1) < eps))
            {
                pxgSet(faceNormal, axis1, pxgGet(d, axis1));
                pxgSet(faceNormal, axis2, pxgGet(d, axis2));
                faceNormal = pxgNormalizedDivide(faceNormal);

                pxgSet(facePoints[0], axis0, pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[0], axis1, pxgSign(pxgGet(d, axis1)) * pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[0], axis2, pxgSign(pxgGet(d, axis2)) * pxgGet(extents, axis2) * 0.5f);

                pxgSet(facePoints[1], axis0, -pxgGet(extents, axis0) * 0.5f);
                pxgSet(facePoints[1], axis1, pxgSign(pxgGet(d, axis1)) * pxgGet(extents, axis1) * 0.5f);
                pxgSet(facePoints[1], axis2, pxgSign(pxgGet(d, axis2)) * pxgGet(extents, axis2) * 0.5f);

                numPoints = 2u;
            }
        }
        return numPoints;
    }

    if (type == PXG_CONVEXCORE_ELLIPSOID)
    {
        uint numPoints = 0u;
        const PxgVec3 radii = pxgVec3(asfloat(s.coreWords[0]), asfloat(s.coreWords[1]),
            asfloat(s.coreWords[2]));
        const PxgVec3 d = pxgNormalizedDivide(dir);
        faceNormal = pxgVec3(0.0f, 0.0f, 0.0f);
        for (uint axis0 = 0u; axis0 < 3u && numPoints == 0u; ++axis0)
        {
            const uint axis1 = (axis0 + 1u) % 3u;
            const uint axis2 = (axis0 + 2u) % 3u;
            if (abs(pxgGet(d, axis0)) > dEps1 && pxgGet(radii, axis0) < eps &&
                pxgGet(radii, axis1) > eps && pxgGet(radii, axis2) > eps)
            {
                pxgSet(faceNormal, axis0, pxgSign(pxgGet(d, axis0)));
                pxgSet(facePoints[0], axis1, pxgGet(radii, axis1));
                pxgSet(facePoints[1], axis1, -pxgGet(radii, axis1));
                pxgSet(facePoints[2], axis2, pxgGet(radii, axis2));
                pxgSet(facePoints[3], axis2, -pxgGet(radii, axis2));
                numPoints = 4u;
            }
            else if (abs(pxgGet(d, axis0)) < dEps2 && pxgGet(radii, axis0) > eps &&
                pxgGet(radii, axis1) < eps && pxgGet(radii, axis2) < eps)
            {
                pxgSet(faceNormal, axis1, pxgGet(d, axis1));
                pxgSet(faceNormal, axis2, pxgGet(d, axis2));
                faceNormal = pxgNormalizedDivide(faceNormal);
                pxgSet(facePoints[0], axis0, pxgGet(radii, axis0));
                pxgSet(facePoints[1], axis0, -pxgGet(radii, axis0));
                numPoints = 2u;
            }
        }
        return numPoints;
    }

    if (type == PXG_CONVEXCORE_CYLINDER)
    {
        uint numPoints = 0u;
        const float height = asfloat(s.coreWords[0]);
        const float radius = asfloat(s.coreWords[1]);
        const PxgVec3 d = pxgNormalizedDivide(dir);
        if (abs(d.x) > dEps1 && radius > 0.0f)
        {
            faceNormal = pxgVec3(pxgSign(d.x), 0.0f, 0.0f);
            facePoints[0] = pxgVec3(pxgSign(d.x) * height * 0.5f, radius, 0.0f);
            facePoints[1] = pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, radius);
            facePoints[2] = pxgVec3(pxgSign(d.x) * height * 0.5f, -radius, 0.0f);
            facePoints[3] = pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, -radius);
            numPoints = 4u;
            pxgRotatePoints(pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, 0.0f), ref,
                faceNormal, facePoints, numPoints);
        }
        else if (abs(d.x) < dEps2 && height > 0.0f)
        {
            const PxgVec3 dr = pxgNormalizedDivide(pxgVec3(0.0f, d.y, d.z));
            faceNormal = dr;
            facePoints[0] = pxgVec3(height * 0.5f, 0.0f, 0.0f) + dr * radius;
            facePoints[1] = pxgVec3(-height * 0.5f, 0.0f, 0.0f) + dr * radius;
            numPoints = 2u;
        }
        return numPoints;
    }

    if (type == PXG_CONVEXCORE_CONE)
    {
        uint numPoints = 0u;
        const float height = asfloat(s.coreWords[0]);
        const float radius = asfloat(s.coreWords[1]);
        if (height + radius > 0.0f)
        {
            const PxgVec3 d = pxgNormalizedDivide(dir);
            const float eps2 = 1e-5f;
            if ((d.x < -dEps1 || (d.x > dEps1 && height < eps2)) && radius > 0.0f)
            {
                faceNormal = pxgVec3(pxgSign(d.x), 0.0f, 0.0f);
                facePoints[0] = pxgVec3(pxgSign(d.x) * height * 0.5f, radius, 0.0f);
                facePoints[1] = pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, radius);
                facePoints[2] = pxgVec3(pxgSign(d.x) * height * 0.5f, -radius, 0.0f);
                facePoints[3] = pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, -radius);
                numPoints = 4u;
                pxgRotatePoints(pxgVec3(pxgSign(d.x) * height * 0.5f, 0.0f, 0.0f), ref,
                    faceNormal, facePoints, numPoints);
            }
            else if (height > 0.0f)
            {
                const float sinA = radius / sqrt(height * height + radius * radius);
                const float dX = d.x * sqrt(1.0f - sinA * sinA) - sqrt(1.0f - d.x * d.x) * sinA;
                if (abs(dX) < dEps2)
                {
                    const PxgVec3 dr = pxgNormalizedDivide(pxgVec3(0.0f, d.y, d.z));
                    faceNormal = pxgNormalizedDivide(pxgVec3(radius / height, dr.y, dr.z));
                    facePoints[0] = pxgVec3(height * 0.5f, 0.0f, 0.0f);
                    facePoints[1] = pxgVec3(-height * 0.5f, 0.0f, 0.0f) + dr * radius;
                    numPoints = 2u;
                }
            }
        }
        return numPoints;
    }

    if (type == PXG_CONVEXCORE_POINTS)
    {
        uint numPoints = 0u;

        const PxgConvexCorePointsCore core = pxgUnpackPointsCore(s);
        if ((s.useInlinePoints == 0u && s.coreWords[0] == 0u && s.coreWords[1] == 0u) || core.numPoints == 0u)
            return 0u;

        uint index[3] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };
        float maxDot[3] = { -PXG_MAX_REAL, -PXG_MAX_REAL, -PXG_MAX_REAL };
        for (uint i = 0u; i < uint(core.numPoints); ++i)
        {
            const PxgVec3 p = pxgQuatRotateInv(core.R,
                pxgMul(core.S, pxgQuatRotate(core.R, pxgConvexCorePointsGetPoint(s, core, i))));
            float dot = pxgDot(dir, p);
            uint ind = i;
            for (uint j = 0u; j < 3u; ++j)
            {
                if (dot > maxDot[j])
                {
                    const float t = maxDot[j];
                    maxDot[j] = dot;
                    dot = t;
                    const uint ti = index[j];
                    index[j] = ind;
                    ind = ti;
                }
            }
        }

        if (index[1] == 0xFFFFFFFFu)
            return 0u;

        const PxgVec3 p0 = pxgQuatRotateInv(core.R,
            pxgMul(core.S, pxgQuatRotate(core.R,
                pxgConvexCorePointsGetPoint(s, core, index[0]))));

        if (index[2] == 0xFFFFFFFFu)
        {
            const PxgVec3 p1 = pxgQuatRotateInv(core.R,
                pxgMul(core.S, pxgQuatRotate(core.R,
                    pxgConvexCorePointsGetPoint(s, core, index[1]))));
            const PxgVec3 n = pxgNormalizedDivide(pxgCross(pxgCross(dir, p1 - p0), p1 - p0));
            const float dot = pxgDot(dir, n);
            if (dot > dEps1)
                faceNormal = n;
            else
                return 0u;
        }
        else
        {
            const PxgVec3 p1 = pxgQuatRotateInv(core.R,
                pxgMul(core.S, pxgQuatRotate(core.R,
                    pxgConvexCorePointsGetPoint(s, core, index[1]))));
            const PxgVec3 p2 = pxgQuatRotateInv(core.R,
                pxgMul(core.S, pxgQuatRotate(core.R,
                    pxgConvexCorePointsGetPoint(s, core, index[2]))));
            const PxgVec3 n0 = pxgNormalizedDivide(pxgCross(p1 - p0, p2 - p0));
            const float dot0 = pxgDot(dir, n0);
            if (dot0 > dEps1)
            {
                faceNormal = n0;
            }
            else if (dot0 < -dEps1)
            {
                faceNormal = -n0;
            }
            else
            {
                const PxgVec3 n1 = pxgNormalizedDivide(pxgCross(pxgCross(p1 - p0, dir), p1 - p0));
                const float dot1 = pxgDot(dir, n1);
                if (dot1 > dEps1)
                {
                    faceNormal = n1;
                }
                else
                {
                    const PxgVec3 n2 = pxgNormalizedDivide(pxgCross(pxgCross(p2 - p0, dir), p2 - p0));
                    const float dot2 = pxgDot(dir, n2);
                    if (dot2 > dEps1)
                        faceNormal = n2;
                    else
                        return 0u;
                }
            }
        }

        const float maxP = pxgDot(faceNormal, p0);

        for (uint i = 0u; i < uint(core.numPoints); ++i)
        {
            const PxgVec3 p = pxgQuatRotateInv(core.R,
                pxgMul(core.S, pxgQuatRotate(core.R, pxgConvexCorePointsGetPoint(s, core, i))));
            const float pP = pxgDot(faceNormal, p);
            if (abs(pP - maxP) < 1e-4f)
            {
                PxgVec3 newFacePoints[5];
                newFacePoints[0] = p;
                for (uint k = 0u; k < numPoints; ++k)
                    newFacePoints[k + 1u] = facePoints[k];

                for (uint j = 0u; j < numPoints; ++j)
                {
                    if (pxgDot(newFacePoints[0], dir) < pxgDot(newFacePoints[j + 1u], dir))
                    {
                        const PxgVec3 t = newFacePoints[0];
                        newFacePoints[0] = newFacePoints[j + 1u];
                        newFacePoints[j + 1u] = t;
                    }
                }

                uint inds[4];
                numPoints = pxgReducePolygon(newFacePoints, numPoints + 1u, 1u, dir, inds, true);
                for (uint j = 0u; j < numPoints; ++j)
                    facePoints[j] = newFacePoints[inds[j]];
            }
        }

        return numPoints >= 2u ? numPoints : 0u;
    }

    return 0u;
}

bool pxgConvexShapeIsValid(PxgConvexShape s) { return s.coreType < PXG_CONVEXCORE_COUNT; }

// Used by RefGjkEpa, so it does not include the margin.
PxgVec3 pxgConvexShapeSupportLocal(PxgConvexShape s, PxgVec3 dir)
{
    return pxgConvexCoreLocalSupport(s, dir);
}

PxgVec3 pxgConvexShapeSupport(PxgConvexShape s, PxgVec3 dir)
{
    return pxgTransformPoint(s.pose, pxgConvexShapeSupportLocal(s, pxgQuatRotateInv(s.pose.q, dir))) +
        dir * s.margin;
}

uint pxgConvexShapeContactFace(PxgConvexShape s, PxgVec3 dir, PxgVec3 point,
    inout PxgVec3 faceNormal, out PxgVec3 facePoints[4])
{
    const uint numPoints = pxgConvexCoreContactFace(s, pxgQuatRotateInv(s.pose.q, dir),
        pxgTransformInvPoint(s.pose, point), faceNormal, facePoints);
    faceNormal = pxgQuatRotate(s.pose.q, faceNormal);
    for (uint i = 0u; i < numPoints; ++i)
        facePoints[i] = pxgTransformPoint(s.pose, facePoints[i]) + faceNormal * s.margin;

    return numPoints;
}

PxgBounds3 pxgConvexShapeComputeBounds(PxgConvexShape s)
{
    const PxgVec3 X = pxgVec3(1.0f, 0.0f, 0.0f);
    const PxgVec3 Y = pxgVec3(0.0f, 1.0f, 0.0f);
    const PxgVec3 Z = pxgVec3(0.0f, 0.0f, 1.0f);
    const PxgVec3 sX = pxgConvexShapeSupport(s, -X);
    const PxgVec3 sY = pxgConvexShapeSupport(s, -Y);
    const PxgVec3 sZ = pxgConvexShapeSupport(s, -Z);
    const PxgVec3 SX = pxgConvexShapeSupport(s, X);
    const PxgVec3 SY = pxgConvexShapeSupport(s, Y);
    const PxgVec3 SZ = pxgConvexShapeSupport(s, Z);
    PxgBounds3 b;
    b.minimum = pxgVec3(sX.x, sY.y, sZ.z);
    b.maximum = pxgVec3(SX.x, SY.y, SZ.z);
    return b;
}

// ---------------------------------------------------------------------------
// GuRefGjkEpa.h: RefGjkEpa::Convex / GjkDistance / EpaDepth

static const uint PXG_REFGJK_MAX_VERTS = 32u;
static const uint PXG_REFGJK_MAX_FACES = 2u * PXG_REFGJK_MAX_VERTS - 4u;
static const uint PXG_REFGJK_MAX_EDGES = PXG_REFGJK_MAX_VERTS + PXG_REFGJK_MAX_FACES - 2u;

struct PxgRefConvex
{
    PxgConvexShape mS;
    PxgTransform mPose;
    PxgVec3 mVerts[PXG_REFGJK_MAX_VERTS];
    uint mNumVerts;
    float mAccuracy;
};

void pxgRefConvexInit(out PxgRefConvex c, PxgConvexShape s, PxgTransform p)
{
    c.mS = s;
    c.mPose = p;
    c.mNumVerts = 0u;

    const PxgVec3 X = pxgVec3(1.0f, 0.0f, 0.0f);
    const PxgVec3 Y = pxgVec3(0.0f, 1.0f, 0.0f);
    const PxgVec3 Z = pxgVec3(0.0f, 0.0f, 1.0f);
    const PxgVec3 mn = pxgVec3(pxgConvexShapeSupportLocal(s, -X).x,
        pxgConvexShapeSupportLocal(s, -Y).y, pxgConvexShapeSupportLocal(s, -Z).z);
    const PxgVec3 mx = pxgVec3(pxgConvexShapeSupportLocal(s, X).x,
        pxgConvexShapeSupportLocal(s, Y).y, pxgConvexShapeSupportLocal(s, Z).z);
    const PxgVec3 dims = mx - mn;
    const float maxExtent = max(dims.x, max(dims.y, dims.z));
    c.mAccuracy = max(maxExtent * 0.01f, PXG_EPS_REAL);
}

float pxgRefConvexGetAccuracy(PxgRefConvex c) { return c.mAccuracy; }

PxgBounds3 pxgRefConvexGetBounds(PxgRefConvex c)
{
    const PxgVec3 X = pxgQuatRotateInv(c.mPose.q, pxgVec3(1.0f, 0.0f, 0.0f));
    const PxgVec3 Y = pxgQuatRotateInv(c.mPose.q, pxgVec3(0.0f, 1.0f, 0.0f));
    const PxgVec3 Z = pxgQuatRotateInv(c.mPose.q, pxgVec3(0.0f, 0.0f, 1.0f));

    const PxgVec3 a = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, -X));
    const PxgVec3 b = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, -Y));
    const PxgVec3 cc = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, -Z));
    const PxgVec3 d = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, X));
    const PxgVec3 e = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, Y));
    const PxgVec3 f = pxgTransformPoint(c.mPose, pxgConvexShapeSupportLocal(c.mS, Z));

    PxgBounds3 bounds;
    bounds.minimum = pxgVec3(a.x, b.y, cc.z);
    bounds.maximum = pxgVec3(d.x, e.y, f.z);
    return bounds;
}

uint pxgRefConvexSupportIndex(inout PxgRefConvex c, PxgVec3 dir)
{
    const PxgVec3 v = pxgTransformPoint(c.mPose,
        pxgConvexShapeSupportLocal(c.mS, pxgQuatRotateInv(c.mPose.q, dir)));
    uint closest = PXG_REFGJK_MAX_VERTS;
    const float WELD_DIST_SQ = c.mAccuracy * c.mAccuracy;
    float distSq = PXG_MAX_REAL;
    for (int i = int(c.mNumVerts) - 1; i >= 0; --i)
    {
        const float dSq = pxgMagnitudeSquared(c.mVerts[i] - v);

        if (dSq < WELD_DIST_SQ)
            return uint(i);

        if (distSq > dSq)
        {
            distSq = dSq;
            closest = uint(i);
        }
    }

    if (c.mNumVerts == PXG_REFGJK_MAX_VERTS)
        return closest;

    c.mVerts[c.mNumVerts++] = v;

    return c.mNumVerts - 1u;
}

struct PxgRefGjkVert
{
    PxgVec3 p;
    float s;
    uint8_t aI;
    uint8_t bI;
};

struct PxgRefGjkDistance
{
    PxgRefConvex mConvexA;
    PxgRefConvex mConvexB;
    uint mNumVerts;
    uint mNumBestVerts;
    uint mIteration;
    PxgRefGjkVert mVerts[4];
    PxgVec3 mClosest;
};

static const uint PXG_REFGJK_MAX_ITERATIONS = 100u;

PxgRefGjkVert pxgRefGjkVertMake(PxgVec3 p, float s, uint8_t aI, uint8_t bI)
{
    PxgRefGjkVert v;
    v.p = p;
    v.s = s;
    v.aI = aI;
    v.bI = bI;
    return v;
}

float pxgRefGjkDistanceAddPoint(inout PxgRefGjkDistance gjk, PxgVec3 dir)
{
    if (++gjk.mIteration > PXG_REFGJK_MAX_ITERATIONS)
        return PXG_MAX_REAL;

    const uint aI = pxgRefConvexSupportIndex(gjk.mConvexA, dir);
    const uint bI = pxgRefConvexSupportIndex(gjk.mConvexB, -dir);
    const PxgVec3 p = gjk.mConvexA.mVerts[aI] - gjk.mConvexB.mVerts[bI];

    for (uint i = 0u; i < gjk.mNumVerts; ++i)
    {
        const PxgRefGjkVert v = gjk.mVerts[i];
        if (v.aI == aI && v.bI == bI)
            return PXG_MAX_REAL;
    }

    gjk.mVerts[gjk.mNumVerts++] = pxgRefGjkVertMake(p, 0.0f, uint8_t(aI), uint8_t(bI));

    return pxgDot(p, -dir);
}

void pxgRefGjkDistanceComputeClosest(inout PxgRefGjkDistance gjk)
{
    PxgRefGjkVert verts[4];
    verts[0] = gjk.mVerts[0];
    verts[1] = gjk.mVerts[1];
    verts[2] = gjk.mVerts[2];
    verts[3] = gjk.mVerts[3];
    verts[0].s = 0.0f;
    verts[1].s = 0.0f;
    verts[2].s = 0.0f;
    verts[3].s = 0.0f;
    uint numVerts = gjk.mNumVerts;

    if (numVerts == 1u)
    {
        verts[0].s = 1.0f;
    }
    else if (numVerts == 2u)
    {
        const PxgVec3 a = verts[0].p;
        const PxgVec3 b = verts[1].p;
        const PxgVec3 ba = a - b;
        const float sba = pxgDot(ba, -b);
        if (sba <= 0.0f)
        {
            verts[0] = verts[1];
            verts[0].s = 1.0f;
            numVerts = 1u;
        }
        else
        {
            verts[0].s = sba / pxgMagnitudeSquared(ba);
            verts[1].s = 1.0f - verts[0].s;
        }
    }
    else if (numVerts == 3u)
    {
        const PxgVec3 a = verts[0].p;
        const PxgVec3 b = verts[1].p;
        const PxgVec3 c = verts[2].p;
        const PxgVec3 ca = a - c;
        const PxgVec3 cb = b - c;
        const float sca = pxgDot(ca, -c);
        const float scb = pxgDot(cb, -c);
        bool done = false;
        if (sca <= 0.0f && scb <= 0.0f)
        {
            verts[0] = verts[2];
            verts[0].s = 1.0f;
            numVerts = 1u;
            done = true;
        }
        if (!done)
        {
            const PxgVec3 abc = pxgCross(b - a, c - a);
            const float iabc = 1.0f / pxgMagnitudeSquared(abc);
            const PxgVec3 pabc = abc * pxgDot(abc, a) * iabc;
            const float tca = pxgDot(abc, pxgCross(c - pabc, a - pabc));
            if (sca > 0.0f && tca <= 0.0f)
            {
                verts[1] = verts[2];
                verts[0].s = sca / pxgMagnitudeSquared(ca);
                verts[1].s = 1.0f - verts[0].s;
                numVerts = 2u;
            }
            else
            {
                const float tbc = pxgDot(abc, pxgCross(b - pabc, c - pabc));
                if (scb > 0.0f && tbc <= 0.0f)
                {
                    verts[0] = verts[1];
                    verts[1] = verts[2];
                    verts[0].s = scb / pxgMagnitudeSquared(cb);
                    verts[1].s = 1.0f - verts[0].s;
                    numVerts = 2u;
                }
                else
                {
                    verts[0].s = tbc * iabc;
                    verts[1].s = tca * iabc;
                    verts[2].s = 1.0f - verts[0].s - verts[1].s;
                    if (pxgDot(abc, a) > 0.0f)
                    {
                        const PxgRefGjkVert t = verts[0];
                        verts[0] = verts[1];
                        verts[1] = t;
                    }
                }
            }
        }
    }
    else if (numVerts == 4u)
    {
        const PxgVec3 a = verts[0].p;
        const PxgVec3 b = verts[1].p;
        const PxgVec3 c = verts[2].p;
        const PxgVec3 d = verts[3].p;
        const PxgVec3 da = a - d;
        const PxgVec3 db = b - d;
        const PxgVec3 dc = c - d;
        const float sda = pxgDot(da, -d);
        const float sdb = pxgDot(db, -d);
        const float sdc = pxgDot(dc, -d);

        bool done = false;
        if (sda <= 0.0f && sdb <= 0.0f && sdc <= 0.0f)
        {
            verts[0] = verts[3];
            verts[0].s = 1.0f;
            numVerts = 1u;
            done = true;
        }

        if (!done)
        {
            const PxgVec3 dab = pxgCross(a - d, b - d);
            const float idab = 1.0f / pxgMagnitudeSquared(dab);
            const PxgVec3 pdab = dab * pxgDot(dab, d) * idab;
            const PxgVec3 dbc = pxgCross(b - d, c - d);
            const float idbc = 1.0f / pxgMagnitudeSquared(dbc);
            const PxgVec3 pdbc = dbc * pxgDot(dbc, d) * idbc;
            const PxgVec3 dca = pxgCross(c - d, a - d);
            const float idca = 1.0f / pxgMagnitudeSquared(dca);
            const PxgVec3 pdca = dca * pxgDot(dca, d) * idca;
            const float tda = pxgDot(dab, pxgCross(d - pdab, a - pdab));
            const float tad = pxgDot(dca, pxgCross(a - pdca, d - pdca));
            if (sda > 0.0f && tda <= 0.0f && tad <= 0.0f)
            {
                verts[1] = verts[3];
                verts[0].s = sda / pxgMagnitudeSquared(da);
                verts[1].s = 1.0f - verts[0].s;
                numVerts = 2u;
            }
            else
            {
                const float tdb = pxgDot(dbc, pxgCross(d - pdbc, b - pdbc));
                const float tbd = pxgDot(dab, pxgCross(b - pdab, d - pdab));
                if (sdb > 0.0f && tdb <= 0.0f && tbd <= 0.0f)
                {
                    verts[0] = verts[1];
                    verts[1] = verts[3];
                    verts[0].s = sdb / pxgMagnitudeSquared(db);
                    verts[1].s = 1.0f - verts[0].s;
                    numVerts = 2u;
                }
                else
                {
                    const float tcd = pxgDot(dbc, pxgCross(c - pdbc, d - pdbc));
                    const float tdc = pxgDot(dca, pxgCross(d - pdca, c - pdca));
                    if (sdc > 0.0f && tdc <= 0.0f && tcd <= 0.0f)
                    {
                        verts[0] = verts[2];
                        verts[1] = verts[3];
                        verts[0].s = sdc / pxgMagnitudeSquared(dc);
                        verts[1].s = 1.0f - verts[0].s;
                        numVerts = 2u;
                    }
                    else
                    {
                        const PxgVec3 abc = pxgCross(b - a, c - a);
                        if (tda > 0.0f && tbd > 0.0f && pxgDot(dab, d) < 0.0f &&
                            pxgDot(abc, dab) > 0.0f)
                        {
                            verts[2] = verts[3];
                            verts[0].s = tbd * idab;
                            verts[1].s = tda * idab;
                            verts[2].s = 1.0f - verts[0].s - verts[1].s;
                            numVerts = 3u;
                        }
                        else if (tdb > 0.0f && tcd > 0.0f && pxgDot(dbc, d) < 0.0f &&
                            pxgDot(abc, dbc) > 0.0f)
                        {
                            verts[0] = verts[1];
                            verts[1] = verts[2];
                            verts[2] = verts[3];
                            verts[0].s = tcd * idbc;
                            verts[1].s = tdb * idbc;
                            verts[2].s = 1.0f - verts[0].s - verts[1].s;
                            numVerts = 3u;
                        }
                        else if (tdc > 0.0f && tad > 0.0f && pxgDot(dca, d) < 0.0f &&
                            pxgDot(abc, dca) > 0.0f)
                        {
                            verts[1] = verts[3];
                            verts[0].s = tdc * idca;
                            verts[2].s = tad * idca;
                            verts[1].s = 1.0f - verts[0].s - verts[2].s;
                            numVerts = 3u;
                        }
                    }
                }
            }
        }
    }

    const PxgVec3 closest = verts[0].p * verts[0].s + verts[1].p * verts[1].s +
        verts[2].p * verts[2].s + verts[3].p * verts[3].s;

    if (pxgMagnitude(closest) < pxgMagnitude(gjk.mClosest) - PXG_EPS_REAL)
    {
        gjk.mClosest = closest;
        gjk.mVerts[0] = verts[0];
        gjk.mVerts[1] = verts[1];
        gjk.mVerts[2] = verts[2];
        gjk.mVerts[3] = verts[3];
        gjk.mNumVerts = numVerts;
    }
    else
    {
        --gjk.mNumVerts;
    }
}

float pxgRefGjkDistanceGetDist(PxgRefGjkDistance gjk) { return pxgMagnitude(gjk.mClosest); }

PxgVec3 pxgRefGjkDistanceGetDir(PxgRefGjkDistance gjk)
{
    return -pxgNormalizedDivide(gjk.mClosest);
}

void pxgRefGjkDistanceComputePoints(PxgRefGjkDistance gjk, out PxgVec3 pointA, out PxgVec3 pointB)
{
    PxgVec3 pA = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 pB = pxgVec3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < gjk.mNumVerts; ++i)
    {
        pA += gjk.mConvexA.mVerts[gjk.mVerts[i].aI] * gjk.mVerts[i].s;
        pB += gjk.mConvexB.mVerts[gjk.mVerts[i].bI] * gjk.mVerts[i].s;
    }
    pointA = pA;
    pointB = pB;
}

float pxgComputeGjkDistance(PxgConvexShape a, PxgConvexShape b, PxgTransform poseA,
    PxgTransform poseB, float maxDist, out PxgVec3 pointA, out PxgVec3 pointB, out PxgVec3 axis)
{
    PxgRefGjkDistance gjk;
    pxgRefConvexInit(gjk.mConvexA, a, poseA);
    pxgRefConvexInit(gjk.mConvexB, b, poseB);
    gjk.mNumVerts = 0u;
    gjk.mNumBestVerts = 0u;
    gjk.mIteration = 0u;
    gjk.mClosest = pxgVec3(PXG_MAX_REAL, PXG_MAX_REAL, PXG_MAX_REAL);
    gjk.mVerts[0] = pxgRefGjkVertMake(pxgVec3(0.0f, 0.0f, 0.0f), 0.0f, 0u, 0u);
    gjk.mVerts[1] = gjk.mVerts[0];
    gjk.mVerts[2] = gjk.mVerts[0];
    gjk.mVerts[3] = gjk.mVerts[0];

    PxgVec3 dir = pxgRefConvexGetBounds(gjk.mConvexB).maximum -
        pxgRefConvexGetBounds(gjk.mConvexA).minimum;
    // The reference uses getCenter(); PxgBounds3 has no helper, so derive it.
    const PxgBounds3 bA = pxgRefConvexGetBounds(gjk.mConvexA);
    const PxgBounds3 bB = pxgRefConvexGetBounds(gjk.mConvexB);
    dir = (bB.minimum + bB.maximum) * 0.5f - (bA.minimum + bA.maximum) * 0.5f;
    if (pxgNormalizeDivide(dir) < PXG_EPS_REAL)
        dir = pxgVec3(1.0f, 0.0f, 0.0f);
    pxgRefGjkDistanceAddPoint(gjk, dir);

    const float distEps = 0.01f * min(pxgRefConvexGetAccuracy(gjk.mConvexA),
        pxgRefConvexGetAccuracy(gjk.mConvexB));

    float outDist = PXG_MAX_REAL;
    pointA = pxgVec3(0.0f, 0.0f, 0.0f);
    pointB = pxgVec3(0.0f, 0.0f, 0.0f);
    axis = pxgVec3(0.0f, 0.0f, 0.0f);
    for (uint gjkIter = 0u; gjkIter <= PXG_REFGJK_MAX_ITERATIONS + 2u; ++gjkIter)
    {
        pxgRefGjkDistanceComputeClosest(gjk);

        const float closestDist = pxgRefGjkDistanceGetDist(gjk);
        if (closestDist < distEps)
        {
            outDist = 0.0f;
            break;
        }

        const PxgVec3 dir2 = pxgRefGjkDistanceGetDir(gjk);
        const float proj = pxgRefGjkDistanceAddPoint(gjk, dir2);

        if (proj >= closestDist - distEps)
        {
            PxgVec3 pA, pB;
            pxgRefGjkDistanceComputePoints(gjk, pA, pB);
            pointA = pA;
            pointB = pB;
            axis = -dir2;
            outDist = closestDist;
            break;
        }

        if (proj > maxDist)
        {
            outDist = PXG_MAX_REAL;
            break;
        }
    }
    return outDist;
}

struct PxgRefEpaVert
{
    uint8_t aI;
    uint8_t bI;
};

struct PxgRefEpaFace
{
    PxgVec4 plane;
    uint8_t v[3];
};

struct PxgRefEpaEdge
{
    uint8_t v[2];
};

struct PxgRefEpaDepth
{
    PxgRefConvex mConvexA;
    PxgRefConvex mConvexB;
    PxgRefEpaVert mVerts[PXG_REFGJK_MAX_VERTS];
    PxgRefEpaFace mFaces[PXG_REFGJK_MAX_FACES];
    uint mNumVerts;
    uint mNumFaces;
    PxgRefEpaFace mClosest;
    PxgRefEpaFace mBest;
    float mProj;
};

PxgRefEpaVert pxgRefEpaVertMake(uint8_t aI, uint8_t bI)
{
    PxgRefEpaVert v;
    v.aI = aI;
    v.bI = bI;
    return v;
}

PxgRefEpaFace pxgRefEpaFaceMake(PxgVec4 plane, uint8_t v0, uint8_t v1, uint8_t v2)
{
    PxgRefEpaFace f;
    f.plane = plane;
    f.v[0] = v0;
    f.v[1] = v1;
    f.v[2] = v2;
    return f;
}

PxgRefEpaEdge pxgRefEpaEdgeMake(uint8_t v0, uint8_t v1)
{
    PxgRefEpaEdge e;
    e.v[0] = v0;
    e.v[1] = v1;
    return e;
}

PxgVec3 pxgRefEpaSupportVertex(PxgRefEpaDepth epa, uint8_t aI, uint8_t bI)
{
    return epa.mConvexA.mVerts[aI] - epa.mConvexB.mVerts[bI];
}

bool pxgRefEpaMakePlane(PxgRefEpaDepth epa, uint8_t i0, uint8_t i1, uint8_t i2,
    out PxgVec4 plane)
{
    const PxgRefEpaVert v0 = epa.mVerts[i0];
    const PxgRefEpaVert v1 = epa.mVerts[i1];
    const PxgRefEpaVert v2 = epa.mVerts[i2];
    const PxgVec3 a = pxgRefEpaSupportVertex(epa, v0.aI, v0.bI);
    const PxgVec3 b = pxgRefEpaSupportVertex(epa, v1.aI, v1.bI);
    const PxgVec3 c = pxgRefEpaSupportVertex(epa, v2.aI, v2.bI);
    const PxgVec3 abc = pxgCross(b - a, c - a) + pxgCross(c - b, a - b) + pxgCross(a - c, b - c);
    const float labc = pxgMagnitude(abc);

    const float normalEps = PXG_EPS_REAL;
    if (labc < normalEps)
    {
        plane = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        return false;
    }

    const PxgVec3 n = abc / labc;
    const float d = pxgDot(n, -a);

    plane = pxgVec4(n.x, n.y, n.z, d);

    return true;
}

float pxgRefEpaAddPoint(inout PxgRefEpaDepth epa, PxgVec3 dir)
{
    if (epa.mNumVerts > PXG_REFGJK_MAX_VERTS - 1u)
        return PXG_MAX_REAL;

    const uint aI = pxgRefConvexSupportIndex(epa.mConvexA, dir);
    const uint bI = pxgRefConvexSupportIndex(epa.mConvexB, -dir);
    const PxgVec3 p = epa.mConvexA.mVerts[aI] - epa.mConvexB.mVerts[bI];

    const float proj = pxgDot(p, -dir);
    if (proj > epa.mProj)
    {
        epa.mProj = proj;
        epa.mBest = epa.mClosest;
    }

    for (uint i = 0u; i < epa.mNumVerts; ++i)
    {
        if (aI == uint(epa.mVerts[i].aI) && bI == uint(epa.mVerts[i].bI))
            return PXG_MAX_REAL;
    }

    epa.mVerts[epa.mNumVerts++] = pxgRefEpaVertMake(uint8_t(aI), uint8_t(bI));

    if (epa.mNumVerts < 3u)
        return 0.0f;

    if (epa.mNumVerts == 3u)
    {
        PxgVec4 plane0, plane1;
        if (!pxgRefEpaMakePlane(epa, 0u, 1u, 2u, plane0) ||
            !pxgRefEpaMakePlane(epa, 1u, 0u, 2u, plane1))
        {
            return PXG_MAX_REAL;
        }

        epa.mFaces[epa.mNumFaces++] = pxgRefEpaFaceMake(plane0, 0u, 1u, 2u);
        epa.mFaces[epa.mNumFaces++] = pxgRefEpaFaceMake(plane1, 1u, 0u, 2u);

        return 0.0f;
    }

    const float testEps = 0.01f * min(pxgRefConvexGetAccuracy(epa.mConvexA),
        pxgRefConvexGetAccuracy(epa.mConvexB));
    PxgRefEpaEdge edges[PXG_REFGJK_MAX_EDGES];
    uint numEdges = 0u;
    for (int i = int(epa.mNumFaces) - 1; i >= 0; --i)
    {
        PxgRefEpaFace f = epa.mFaces[i];
        if (pxgVec4DotPlane(f.plane, p) > testEps)
        {
            for (uint j = 0u; j < 3u; ++j)
            {
                bool add = true;
                const uint8_t v0 = f.v[j];
                const uint8_t v1 = f.v[(j + 1u) % 3u];
                for (int k = int(numEdges) - 1; k >= 0; --k)
                {
                    const PxgRefEpaEdge e = edges[k];
                    if (v0 == e.v[1] && v1 == e.v[0])
                    {
                        add = false;
                        edges[k] = edges[--numEdges];
                        break;
                    }
                }
                if (add)
                    edges[numEdges++] = pxgRefEpaEdgeMake(v0, v1);
            }
            epa.mFaces[i] = epa.mFaces[--epa.mNumFaces];
        }
    }

    if (numEdges == 0u)
        return PXG_MAX_REAL;

    if (epa.mNumFaces > PXG_REFGJK_MAX_FACES - numEdges)
        return PXG_MAX_REAL;

    for (uint i = 0u; i < numEdges; ++i)
    {
        const PxgRefEpaEdge e = edges[i];
        const uint8_t i0 = e.v[0];
        const uint8_t i1 = e.v[1];
        const uint8_t i2 = uint8_t(epa.mNumVerts - 1u);

        PxgVec4 plane;
        if (!pxgRefEpaMakePlane(epa, i0, i1, i2, plane))
            return PXG_MAX_REAL;

        epa.mFaces[epa.mNumFaces++] = pxgRefEpaFaceMake(plane, i0, i1, i2);
    }

    return proj;
}

void pxgRefEpaComputeClosest(inout PxgRefEpaDepth epa)
{
    uint closest = 0xFFFFFFFFu;
    float closestW = -PXG_MAX_REAL;
    for (uint i = 0u; i < epa.mNumFaces; ++i)
    {
        const float w = epa.mFaces[i].plane.w;
        if (w > closestW)
        {
            closest = i;
            closestW = w;
        }
    }

    epa.mClosest = epa.mFaces[closest];

    if (epa.mNumFaces == 2u)
        epa.mBest = epa.mClosest;
}

float pxgRefEpaGetDist(PxgRefEpaDepth epa) { return epa.mClosest.plane.w; }

PxgVec3 pxgRefEpaGetDir(PxgRefEpaDepth epa) { return pxgVec4XYZ(epa.mClosest.plane); }

float pxgRefEpaGetBestDist(PxgRefEpaDepth epa) { return epa.mBest.plane.w; }

PxgVec3 pxgRefEpaGetBestDir(PxgRefEpaDepth epa) { return pxgVec4XYZ(epa.mBest.plane); }

void pxgRefEpaComputePoints(PxgRefEpaDepth epa, out PxgVec3 pointA, out PxgVec3 pointB)
{
    const PxgRefEpaVert v0 = epa.mVerts[epa.mBest.v[0]];
    const PxgRefEpaVert v1 = epa.mVerts[epa.mBest.v[1]];
    const PxgRefEpaVert v2 = epa.mVerts[epa.mBest.v[2]];
    const PxgVec3 va0 = epa.mConvexA.mVerts[v0.aI];
    const PxgVec3 va1 = epa.mConvexA.mVerts[v1.aI];
    const PxgVec3 va2 = epa.mConvexA.mVerts[v2.aI];
    const PxgVec3 vb0 = epa.mConvexB.mVerts[v0.bI];
    const PxgVec3 vb1 = epa.mConvexB.mVerts[v1.bI];
    const PxgVec3 vb2 = epa.mConvexB.mVerts[v2.bI];
    const PxgVec3 a = va0 - vb0;
    const PxgVec3 b = va1 - vb1;
    const PxgVec3 c = va2 - vb2;
    const PxgVec3 abc = pxgCross(b - a, c - a);
    const float iabc = 1.0f / pxgMagnitudeSquared(abc);
    const PxgVec3 pabc = abc * pxgDot(abc, a) * iabc;
    const float tbc = pxgDot(abc, pxgCross(b - pabc, c - pabc));
    const float tca = pxgDot(abc, pxgCross(c - pabc, a - pabc));
    const float tab = pxgDot(abc, pxgCross(a - pabc, b - pabc));
    const float sa = tbc * iabc;
    const float sb = tca * iabc;
    const float sc = tab * iabc;
    pointA = va0 * sa + va1 * sb + va2 * sc;
    pointB = vb0 * sa + vb1 * sb + vb2 * sc;
}

float pxgComputeEpaDepth(PxgConvexShape a, PxgConvexShape b, PxgTransform poseA,
    PxgTransform poseB, out PxgVec3 pointA, out PxgVec3 pointB, out PxgVec3 axis)
{
    PxgRefEpaDepth epa;
    pxgRefConvexInit(epa.mConvexA, a, poseA);
    pxgRefConvexInit(epa.mConvexB, b, poseB);
    epa.mNumVerts = 0u;
    epa.mNumFaces = 0u;
    epa.mClosest = pxgRefEpaFaceMake(pxgVec4(0.0f, 0.0f, 0.0f, 0.0f), 0u, 0u, 0u);
    epa.mBest = epa.mClosest;
    epa.mProj = -PXG_MAX_REAL;

    PxgVec3 dir0 = (pxgRefConvexGetBounds(epa.mConvexB).minimum +
        pxgRefConvexGetBounds(epa.mConvexB).maximum) * 0.5f -
        (pxgRefConvexGetBounds(epa.mConvexA).minimum +
            pxgRefConvexGetBounds(epa.mConvexA).maximum) * 0.5f;
    if (pxgNormalizeDivide(dir0) < PXG_EPS_REAL)
        dir0 = pxgVec3(1.0f, 0.0f, 0.0f);
    PxgVec3 dir1, dir2;
    pxgComputeBasisVectors(dir0, dir1, dir2);
    pxgRefEpaAddPoint(epa, dir0);
    pxgRefEpaAddPoint(epa, -dir0);
    pxgRefEpaAddPoint(epa, dir1);
    if (epa.mNumVerts < 3u)
        pxgRefEpaAddPoint(epa, -dir1);
    if (epa.mNumVerts < 3u)
        pxgRefEpaAddPoint(epa, dir2);
    if (epa.mNumVerts < 3u)
        pxgRefEpaAddPoint(epa, -dir2);
    epa.mProj = -PXG_MAX_REAL;

    if (epa.mNumFaces == 0u)
    {
        pointA = pxgVec3(0.0f, 0.0f, 0.0f);
        pointB = pxgVec3(0.0f, 0.0f, 0.0f);
        axis = pxgVec3(0.0f, 0.0f, 0.0f);
        return PXG_MAX_REAL;
    }

    const float distEps = 0.01f * min(pxgRefConvexGetAccuracy(epa.mConvexA),
        pxgRefConvexGetAccuracy(epa.mConvexB));

    float outDepth = PXG_MAX_REAL;
    pointA = pxgVec3(0.0f, 0.0f, 0.0f);
    pointB = pxgVec3(0.0f, 0.0f, 0.0f);
    axis = pxgVec3(0.0f, 0.0f, 0.0f);
    for (uint epaIter = 0u; epaIter <= PXG_REFGJK_MAX_VERTS + 2u; ++epaIter)
    {
        pxgRefEpaComputeClosest(epa);

        const float closestDist = pxgRefEpaGetDist(epa);
        const PxgVec3 dir = pxgRefEpaGetDir(epa);

        const float proj = pxgRefEpaAddPoint(epa, dir);

        if (proj >= closestDist - distEps)
        {
            PxgVec3 pA, pB;
            pxgRefEpaComputePoints(epa, pA, pB);
            pointA = pA;
            pointB = pB;
            axis = -pxgRefEpaGetBestDir(epa);
            outDepth = pxgRefEpaGetBestDist(epa);
            break;
        }
    }
    return outDepth;
}

// ---------------------------------------------------------------------------
// GuConvexSupport.h: FaceClipper / generateContactPatch / generateContacts

static const uint PXG_FACECLIPPER_MAX_CLIP_PLANES = PXG_CONVEXCORE_MAX_FACE_POINTS * 2u;
static const uint PXG_FACECLIPPER_MAX_POLYGON_POINTS = PXG_FACECLIPPER_MAX_CLIP_PLANES + 4u + 1u;

struct PxgFaceClipper
{
    PxgVec3 mPoint0;
    PxgVec3 mPoint1;
    PxgVec3 mAxis;
    PxgVec3 mFaceNormal0;
    PxgVec3 mFaceNormal1;
    PxgVec3 mFacePoints0[PXG_CONVEXCORE_MAX_FACE_POINTS];
    PxgVec3 mFacePoints1[PXG_CONVEXCORE_MAX_FACE_POINTS];
    uint mNumPoints0;
    uint mNumPoints1;
    PxgVec4 mPoints[4];
    uint mNumPoints;
};

void pxgFaceClipperInit(out PxgFaceClipper c, PxgConvexShape convex0, PxgConvexShape convex1,
    PxgVec3 point0, PxgVec3 point1, PxgVec3 axis)
{
    c.mPoint0 = point0;
    c.mPoint1 = point1;
    c.mAxis = axis;
    c.mNumPoints = 0u;

    PxgVec3 fn0 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 fn1 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 fp0[4];
    PxgVec3 fp1[4];
    c.mNumPoints0 = pxgConvexShapeContactFace(convex0, -c.mAxis, c.mPoint0, fn0, fp0);
    c.mNumPoints1 = pxgConvexShapeContactFace(convex1, c.mAxis, c.mPoint1, fn1, fp1);
    c.mFaceNormal0 = fn0;
    c.mFaceNormal1 = fn1;
    for (uint i = 0u; i < 4u; ++i)
    {
        c.mFacePoints0[i] = fp0[i];
        c.mFacePoints1[i] = fp1[i];
    }
}

void pxgFaceClipperClipNone(inout PxgFaceClipper c)
{
    c.mPoints[0] = pxgVec4FromVec3((c.mPoint0 + c.mPoint1) * 0.5f,
        pxgDot(c.mAxis, c.mPoint0 - c.mPoint1));
    c.mNumPoints = 1u;
}

void pxgFaceClipperClip2x2(inout PxgFaceClipper c)
{
    const float eps = 1e-5f;
    const PxgVec3 a = c.mFacePoints0[0];
    const PxgVec3 b = c.mFacePoints0[1];
    const PxgVec3 cc = c.mFacePoints1[0];
    const PxgVec3 d = c.mFacePoints1[1];
    const PxgVec3 axis = c.mAxis;

    // Only care if the segments are parallel.
    if (abs(pxgDot(pxgCross(b - a, d - cc), axis)) > eps)
    {
        pxgFaceClipperClipNone(c);
        return;
    }

    uint numPoints = 0u;
    PxgVec4 points[4];

    if (pxgDot(a - cc, d - cc) > -eps && pxgDot(a - d, cc - d) > -eps) // a projects on cd
    {
        const PxgVec3 a1 = cc + (d - cc) * (pxgDot(d - cc, a - cc) / pxgMagnitudeSquared(d - cc));
        points[numPoints++] = pxgVec4FromVec3((a + a1) * 0.5f, pxgDot(axis, a - a1));
    }
    if (pxgDot(b - cc, d - cc) > -eps && pxgDot(b - d, cc - d) > -eps) // b projects on cd
    {
        const PxgVec3 b1 = cc + (d - cc) * (pxgDot(d - cc, b - cc) / pxgMagnitudeSquared(d - cc));
        points[numPoints++] = pxgVec4FromVec3((b + b1) * 0.5f, pxgDot(axis, b - b1));
    }
    if (pxgDot(cc - a, b - a) > -eps && pxgDot(cc - b, a - b) > -eps) // c projects on ab
    {
        const PxgVec3 c1 = a + (b - a) * (pxgDot(b - a, cc - a) / pxgMagnitudeSquared(b - a));
        points[numPoints++] = pxgVec4FromVec3((c1 + cc) * 0.5f, pxgDot(axis, c1 - cc));
    }
    if (pxgDot(d - a, b - a) > -eps && pxgDot(d - b, a - b) > -eps) // d projects on ab
    {
        const PxgVec3 d1 = a + (b - a) * (pxgDot(b - a, d - a) / pxgMagnitudeSquared(b - a));
        points[numPoints++] = pxgVec4FromVec3((d1 + d) * 0.5f, pxgDot(axis, d1 - d));
    }

    const float mergeEps = 1e-6f;
    for (int i = int(numPoints) - 1; i >= 0; --i)
    {
        for (int j = i - 1; j >= 0; --j)
        {
            if (pxgMagnitudeSquared(pxgVec4XYZ(points[i]) - pxgVec4XYZ(points[j])) < mergeEps)
            {
                if (points[i].w < points[j].w)
                    points[j] = points[i];
                points[i] = points[--numPoints];
                break;
            }
        }
    }

    for (uint i = 0u; i < numPoints; ++i)
        c.mPoints[i] = points[i];
    c.mNumPoints = numPoints;
}

void pxgFaceClipperMakePlanes(PxgVec3 facePoints[PXG_CONVEXCORE_MAX_FACE_POINTS], uint numPoints,
    inout PxgVec4 planes[PXG_FACECLIPPER_MAX_CLIP_PLANES], inout uint numPlanes, PxgVec3 axis)
{
    if (numPoints < 3u)
        return;

    const float eps = 1e-5f;

    for (uint i = 0u; i < numPoints; ++i)
    {
        const PxgVec3 s = facePoints[i];
        for (uint j = i + 1u; j < numPoints; ++j)
        {
            const PxgVec3 e = facePoints[j];

            PxgVec3 n = pxgCross(e - s, axis);
            if (pxgMagnitudeSquared(n) < eps * eps)
                continue;

            n = pxgNormalized(n);

            uint posCount = 0u;
            uint negCount = 0u;
            for (uint k = 0u; k < numPoints; ++k)
            {
                if (k == i || k == j)
                    continue;

                const float d = pxgDot(facePoints[k] - s, n);
                if (d > eps)
                    posCount++;
                else
                    negCount++;
            }

            if (posCount != 0u && negCount != 0u)
                continue;

            if (posCount != 0u)
                n = -n;

            // Degenerate (e.g. collinear) face points can produce more pairs
            // than actual edges; cap to avoid a buffer overrun.
            if (numPlanes >= PXG_FACECLIPPER_MAX_CLIP_PLANES)
                return;

            planes[numPlanes++] = pxgVec4(-n.x, -n.y, -n.z, pxgDot(n, s));
        }
    }
}

void pxgFaceClipperMakePolygon(inout PxgFaceClipper c,
    inout PxgVec3 points[PXG_FACECLIPPER_MAX_POLYGON_POINTS], inout uint numPoints)
{
    if (c.mNumPoints0 == 2u)
    {
        points[numPoints++] = c.mFacePoints0[0];
        points[numPoints++] = c.mFacePoints0[1];
        return;
    }

    if (c.mNumPoints1 == 2u)
    {
        points[numPoints++] = c.mFacePoints1[0];
        points[numPoints++] = c.mFacePoints1[1];
        return;
    }

    PxgVec3 X, Y;
    pxgComputeBasisVectors(c.mAxis, X, Y);
    float minX = PXG_MAX_REAL;
    float maxX = -PXG_MAX_REAL;
    float minY = PXG_MAX_REAL;
    float maxY = -PXG_MAX_REAL;

    for (uint i = 0u; i < c.mNumPoints0; ++i)
    {
        const PxgVec3 p = c.mFacePoints0[i];
        const float pX = pxgDot(p, X);
        const float pY = pxgDot(p, Y);
        minX = min(minX, pX);
        maxX = max(maxX, pX);
        minY = min(minY, pY);
        maxY = max(maxY, pY);
    }

    for (uint i = 0u; i < c.mNumPoints1; ++i)
    {
        const PxgVec3 p = c.mFacePoints1[i];
        const float pX = pxgDot(p, X);
        const float pY = pxgDot(p, Y);
        minX = min(minX, pX);
        maxX = max(maxX, pX);
        minY = min(minY, pY);
        maxY = max(maxY, pY);
    }

    const PxgVec3 ref = (c.mPoint0 + c.mPoint1) * 0.5f;
    const float refX = pxgDot(ref, X);
    const float refY = pxgDot(ref, Y);
    points[numPoints++] = ref + X * (minX - refX) + Y * (minY - refY);
    points[numPoints++] = ref + X * (maxX - refX) + Y * (minY - refY);
    points[numPoints++] = ref + X * (maxX - refX) + Y * (maxY - refY);
    points[numPoints++] = ref + X * (minX - refX) + Y * (maxY - refY);
}

void pxgFaceClipperClipPoly(PxgVec4 plane,
    inout PxgVec3 points[PXG_FACECLIPPER_MAX_POLYGON_POINTS], inout uint numPoints)
{
    float dist[PXG_FACECLIPPER_MAX_POLYGON_POINTS];
    for (uint i = 0u; i < numPoints; ++i)
        dist[i] = pxgVec4DotPlane(plane, points[i]);

    const float eps = 1e-5f;
    uint newNumPoints = 0u;
    PxgVec3 newPoints[PXG_FACECLIPPER_MAX_POLYGON_POINTS];
    for (uint i = 0u; i < PXG_FACECLIPPER_MAX_POLYGON_POINTS; ++i)
        newPoints[i] = pxgVec3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < numPoints; ++i)
    {
        const uint i0 = i;
        const uint i1 = (i + 1u) % numPoints;
        const float d0 = dist[i0];
        const float d1 = dist[i1];
        const PxgVec3 p0 = points[i0];
        const PxgVec3 p1 = points[i1];
        if (d0 > -eps)
        {
            newPoints[newNumPoints++] = p0;
            if (d1 < -eps && d0 - d1 > eps)
                newPoints[newNumPoints++] = p0 + (p1 - p0) * (d0 / (d0 - d1));
        }
        else if (d1 > -eps && d1 - d0 > eps)
        {
            newPoints[newNumPoints++] = p0 + (p1 - p0) * (d0 / (d0 - d1));
        }
    }

    numPoints = newNumPoints;
    for (uint i = 0u; i < numPoints; ++i)
        points[i] = newPoints[i];
}

void pxgFaceClipperClipNxN(inout PxgFaceClipper c)
{
    uint numClipPlanes = 0u;
    PxgVec4 clipPlanes[PXG_FACECLIPPER_MAX_CLIP_PLANES];
    for (uint i = 0u; i < PXG_FACECLIPPER_MAX_CLIP_PLANES; ++i)
        clipPlanes[i] = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    pxgFaceClipperMakePlanes(c.mFacePoints0, c.mNumPoints0, clipPlanes, numClipPlanes,
        c.mAxis);
    pxgFaceClipperMakePlanes(c.mFacePoints1, c.mNumPoints1, clipPlanes, numClipPlanes,
        c.mAxis);

    uint numPolyPoints = 0u;
    PxgVec3 polyPoints[PXG_FACECLIPPER_MAX_POLYGON_POINTS];
    for (uint i = 0u; i < PXG_FACECLIPPER_MAX_POLYGON_POINTS; ++i)
        polyPoints[i] = pxgVec3(0.0f, 0.0f, 0.0f);
    pxgFaceClipperMakePolygon(c, polyPoints, numPolyPoints);

    for (uint i = 0u; i < numClipPlanes; ++i)
        pxgFaceClipperClipPoly(clipPlanes[i], polyPoints, numPolyPoints);

    polyPoints[numPolyPoints++] = (c.mPoint0 + c.mPoint1) * 0.5f;

    const PxgVec4 plane0 = pxgVec4(c.mFaceNormal0.x, c.mFaceNormal0.y, c.mFaceNormal0.z,
        -pxgDot(c.mFaceNormal0, c.mFacePoints0[0]));
    const PxgVec4 plane1 = pxgVec4(c.mFaceNormal1.x, c.mFaceNormal1.y, c.mFaceNormal1.z,
        -pxgDot(c.mFaceNormal1, c.mFacePoints1[0]));

    const PxgVec3 axis = c.mAxis;
    PxgVec4 polyDists[PXG_FACECLIPPER_MAX_POLYGON_POINTS];
    for (uint i = 0u; i < numPolyPoints; ++i)
    {
        const PxgVec3 p = polyPoints[i];
        const PxgVec3 p0 = p - axis * (pxgVec4DotPlane(plane0, p) /
            pxgDot(axis, pxgVec4XYZ(plane0)));
        const PxgVec3 p1 = p - axis * (pxgVec4DotPlane(plane1, p) /
            pxgDot(axis, pxgVec4XYZ(plane1)));
        polyDists[i] = pxgVec4FromVec3((p0 + p1) * 0.5f, pxgDot(axis, p0 - p1));
    }

    uint minDistIndex = 0u;
    float minDist = polyDists[0].w;
    for (uint i = 0u; i < numPolyPoints; ++i)
    {
        if (polyDists[i].w < minDist)
        {
            minDist = polyDists[i].w;
            minDistIndex = i;
        }
    }
    const PxgVec4 tmp = polyDists[0];
    polyDists[0] = polyDists[minDistIndex];
    polyDists[minDistIndex] = tmp;

    PxgVec3 flat[PXG_FACECLIPPER_MAX_POLYGON_POINTS];
    for (uint i = 0u; i < numPolyPoints; ++i)
        flat[i] = pxgVec4XYZ(polyDists[i]);

    uint inds[4];
    for (uint i = 0u; i < 4u; ++i)
        inds[i] = 0u;
    const uint numPoints = pxgReducePolygon(flat, numPolyPoints, 1u, axis, inds, true);

    for (uint i = 0u; i < numPoints; ++i)
        c.mPoints[i] = polyDists[inds[i]];
    c.mNumPoints = numPoints;
}

void pxgFaceClipperClip(inout PxgFaceClipper c)
{
    if (c.mNumPoints0 < 2u || c.mNumPoints1 < 2u)
    {
        pxgFaceClipperClipNone(c);
        return;
    }

    if (c.mNumPoints0 == 2u && c.mNumPoints1 == 2u)
    {
        pxgFaceClipperClip2x2(c);
        return;
    }

    pxgFaceClipperClipNxN(c);
}

uint pxgFaceClipperGetContact(inout PxgFaceClipper c, out PxgVec3 normal, out PxgVec4 points[4])
{
    normal = c.mAxis;
    for (uint i = 0u; i < 4u; ++i)
        points[i] = i < c.mNumPoints ? c.mPoints[i] : pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    return c.mNumPoints;
}

uint pxgGenerateContactPatch(PxgConvexShape convex0, PxgConvexShape convex1, PxgVec3 point0,
    PxgVec3 point1, PxgVec3 axis, out PxgVec3 normal, out PxgVec4 points[4])
{
    PxgFaceClipper clipper;
    pxgFaceClipperInit(clipper, convex0, convex1, point0, point1, axis);
    pxgFaceClipperClip(clipper);

    return pxgFaceClipperGetContact(clipper, normal, points);
}

// GuConvexSupport.cpp: generateContacts(plane, convex)
uint pxgGenerateContactsPlane(PxgSchlockPlane plane0, PxgConvexShape convex1, float contactDist,
    out PxgVec3 normal, out PxgVec3 points[4], out float dists[4])
{
    normal = -plane0.n;
    for (uint i = 0u; i < 4u; ++i)
    {
        points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
        dists[i] = 0.0f;
    }

    const PxgVec3 point1 = pxgConvexShapeSupport(convex1, normal);
    const float dist = pxgSchlockPlaneDistance(plane0, point1);

    uint numContacts = 0u;

    if (dist < contactDist)
    {
        PxgVec3 faceNormal = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 facePoints[4];
        const uint numPoints = pxgConvexShapeContactFace(convex1, normal, point1, faceNormal,
            facePoints);

        if (numPoints == 0u)
        {
            const PxgVec3 point = point1 + normal * dist * 0.5f;
            points[numContacts] = point;
            dists[numContacts] = dist;
            ++numContacts;
        }

        for (uint i = 0u; i < numPoints; ++i)
        {
            const PxgVec3 p1 = facePoints[i];
            const float d = pxgSchlockPlaneDistance(plane0, p1);
            points[numContacts] = p1 + normal * d * 0.5f;
            dists[numContacts] = d;
            ++numContacts;
        }
    }

    return numContacts;
}

// GuConvexSupport.h: generateContacts(convex0, convex1, contactDist, cullDir, ...)
uint pxgGenerateContactsCull(PxgConvexShape convex0, PxgConvexShape convex1, float contactDist,
    PxgVec3 cullDir, out PxgVec3 normal, out PxgVec3 points[4], out float dists[4])
{
    normal = pxgVec3(0.0f, 0.0f, 0.0f);
    for (uint i = 0u; i < 4u; ++i)
    {
        points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
        dists[i] = 0.0f;
    }

    const float maxDist = convex0.margin + convex1.margin + contactDist;

    PxgVec3 point0 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 point1 = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 axis = pxgVec3(0.0f, 0.0f, 0.0f);
    float dist = pxgComputeGjkDistance(convex0, convex1, convex0.pose, convex1.pose, maxDist,
        point0, point1, axis);

    if (dist < PXG_EPS_REAL)
        dist = pxgComputeEpaDepth(convex0, convex1, convex0.pose, convex1.pose, point0, point1,
            axis);

    if (dist > maxDist)
        return 0u;

    const float testEps = 1e-5f;
    if (pxgDot(cullDir, axis) < -testEps)
        return 0u;

    point0 -= axis * convex0.margin;
    point1 += axis * convex1.margin;
    dist -= convex0.margin + convex1.margin;

    PxgVec4 patch[4];
    const uint numPoints = pxgGenerateContactPatch(convex0, convex1, point0, point1, axis, normal,
        patch);

    for (uint i = 0u; i < numPoints; ++i)
    {
        points[i] = pxgVec4XYZ(patch[i]);
        dists[i] = patch[i].w;
    }

    return numPoints;
}

uint pxgGenerateContacts(PxgConvexShape convex0, PxgConvexShape convex1, float contactDist,
    out PxgVec3 normal, out PxgVec3 points[4], out float dists[4])
{
    return pxgGenerateContactsCull(convex0, convex1, contactDist, pxgVec3(0.0f, 0.0f, 0.0f),
        normal, points, dists);
}

// ===========================================================================
// convexCoreCollision.cu
// ===========================================================================

struct PxgTestInput
{
    uint cacheRef0;
    uint cacheRef1;
    PxgShape shape0;
    PxgShape shape1;
    PxgTransform transform0;
    PxgTransform transform1;
    float contactDist;
    float restDist;
    uint swapShapes;
};

void pxgTestInputInit(out PxgTestInput in, uint testIndex, PxgContactManagerInput* cmInputs,
    PxgShape* shapes, PxsCachedTransform* transformCache, float* contactDistance,
    float* restDistance)
{
    const PxgContactManagerInput cmInput = cmInputs[testIndex];
    in.shape0 = shapes[cmInput.shapeRef0];
    in.shape1 = shapes[cmInput.shapeRef1];
    const uint srcCacheRef0 = cmInput.transformCacheRef0;
    in.cacheRef0 = srcCacheRef0;
    const PxsCachedTransform transformCache0 = transformCache[srcCacheRef0];
    const uint srcCacheRef1 = cmInput.transformCacheRef1;
    in.cacheRef1 = srcCacheRef1;
    const PxsCachedTransform transformCache1 = transformCache[srcCacheRef1];
    in.transform0 = transformCache0.transform;
    in.transform1 = transformCache1.transform;
    in.contactDist = contactDistance[srcCacheRef0] + contactDistance[srcCacheRef1];
    in.restDist = restDistance != (float*)0 ? restDistance[testIndex] : 0.0f;
    in.swapShapes = 0u;
}

void pxgTestInputCheckTypes(inout PxgTestInput in, uint type0, uint type1)
{
    if (type0 == in.shape1.type && type1 == in.shape0.type)
    {
        pxgSwapShape(in.shape0, in.shape1);
        pxgSwapU32(in.cacheRef0, in.cacheRef1);
        pxgSwapTransform(in.transform0, in.transform1);
        in.swapShapes = 1u;
    }
}

// Gu::makeConvexShape()
bool pxgMakeConvexShape(PxgShape shape, PxgTransform pose, out PxgConvexShape convex)
{
    convex.coreType = 0xFFFFFFFFu;
    convex.useInlinePoints = 0u;
    convex.margin = 0.0f;
    convex.pose = pose;
    for (uint k = 0u; k < 10u; ++k)
        convex.coreWords[k] = 0u;
    for (uint k = 0u; k < 4u; ++k)
        convex.inlinePoints[k] = pxgVec3(0.0f, 0.0f, 0.0f);

    if (shape.type == PXG_GEOMETRY_CONVEXCORE)
    {
        convex.coreType = uint(shape.hullOrMeshPtr);
        // PxConvexCoreGeometry::MAX_CORE_SIZE bytes live in the mesh scale.
        convex.coreWords[0] = asuint(shape.scale.scale.x);
        convex.coreWords[1] = asuint(shape.scale.scale.y);
        convex.coreWords[2] = asuint(shape.scale.scale.z);
        convex.coreWords[3] = asuint(shape.scale.rotation.x);
        convex.coreWords[4] = asuint(shape.scale.rotation.y);
        convex.coreWords[5] = asuint(shape.scale.rotation.z);
        convex.margin = shape.scale.rotation.w;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_SPHERE)
    {
        convex.coreType = PXG_CONVEXCORE_POINT;
        convex.margin = shape.scale.scale.x;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_CAPSULE)
    {
        convex.coreType = PXG_CONVEXCORE_SEGMENT;
        convex.coreWords[0] = asuint(shape.scale.scale.x * 2.0f);
        convex.margin = shape.scale.scale.y;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_BOX)
    {
        convex.coreType = PXG_CONVEXCORE_BOX;
        const PxgVec3 extents = shape.scale.scale * 2.0f;
        convex.coreWords[0] = asuint(extents.x);
        convex.coreWords[1] = asuint(extents.y);
        convex.coreWords[2] = asuint(extents.z);
        convex.margin = 0.0f;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_CONVEXMESH)
    {
        convex.coreType = PXG_CONVEXCORE_POINTS;
        PxgConvexCorePointsCore core;
        float4* ptr = (float4*)shape.hullOrMeshPtr;
        core.points = (uint64_t)(ptr + 3);
        core.numPoints = uint8_t((((int4*)(ptr + 1))->x >> 8) & 0xff);
        core.stride = uint8_t(sizeof(float4));
        core.S = shape.scale.scale;
        core.R = shape.scale.rotation;
        core.pad[0] = 0u;
        core.pad[1] = 0u;
        convex.margin = 0.0f;
        convex.pose = pose;
        pxgPackPointsCore(convex, core);
        return true;
    }

    return false;
}

// TestOutput::writeOutput(testIndex, contacts, nbContacts, ...)
void pxgTestOutputWrite(uint testIndex, PxgGjkContact contacts[4], uint nbContacts,
    PxgShape shape0, PxgShape shape1, PxgVec3 normal, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxsMaterialData* materials,
    PxgPatchAndContactCounters* patchAndContactCounters, uint8_t* contactStream,
    uint8_t* patchStream, uint* touchChangeFlags, uint* patchChangeFlags,
    uint8_t* startContactPatches, uint8_t* startContactPoints, uint8_t* startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (nbContacts != 0u)
    {
        contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes,
            16u * nbContacts);
        forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes,
            4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu; // overflow
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu; // overflow
        }
    }

    PxsContactManagerOutput* output = cmOutputs + testIndex;

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        float4* baseContactStream = (float4*)(contactStream + contactByteOffset);

        for (uint i = 0u; i < nbContacts; ++i)
        {
            const PxgGjkContact p = contacts[i];
            baseContactStream[i] = float4(p.contact.x, p.contact.y, p.contact.z, p.separation);
        }

        output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
        output->contactPoints = startContactPoints + contactByteOffset;
    }
    else
    {
        output->contactForces = (float*)0;
        output->contactPoints = (uint8_t*)0;
    }

    uint allflags = ((uint*)(&(output->allflagsStart)))[0];

    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (nbContacts != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;

    const uint numPatches = (nbContacts > 0u) ? 1u : 0u;

    const bool currentlyHasTouch = nbContacts > 0u;

    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
    touchChangeFlags[testIndex] = change ? 1u : 0u;
    patchChangeFlags[testIndex] = (prevPatches != numPatches) ? 1u : 0u;

    ((uint*)(&(output->allflagsStart)))[0] = pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags),
        pxgMergeU8U8(numPatches, 0u));
    cmOutputs[testIndex].nbContacts = uint16_t(nbContacts);

    uint patchIndex = 0xFFFFFFFFu;
    if (nbContacts != 0u)
    {
        patchIndex = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, 64u);

        if ((patchIndex + 64u) > patchBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu; // overflow

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            ((uint*)(&(output->allflagsStart)))[0] =
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u);
            cmOutputs[testIndex].nbContacts = 0u;

            touchChangeFlags[testIndex] = previouslyHadTouch ? 1u : 0u;
            patchChangeFlags[testIndex] = prevPatches != 0u ? 1u : 0u;
        }
        else
        {
            output->contactPatches = startContactPatches + patchIndex;
        }
    }

    pxgInsertIntoPatchStream(materials, patchStream, shape0, shape1, patchIndex, normal, nbContacts);
}

// TestOutput::writeOutput(testIndex, contact, ...) -- the Gu::Contact overload,
// which keeps one normal per patch.
void pxgTestOutputWriteContact(uint testIndex, PxgContact contact, PxgShape shape0,
    PxgShape shape1, PxsContactManagerOutput* cmOutputs, PxsMaterialData* materials,
    PxgPatchAndContactCounters* patchAndContactCounters, uint8_t* contactStream,
    uint8_t* patchStream, uint* touchChangeFlags, uint* patchChangeFlags,
    uint8_t* startContactPatches, uint8_t* startContactPoints, uint8_t* startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    const uint8_t numPatches = uint8_t(pxgContactNumPatches(contact));
    const uint16_t numPoints = uint16_t(pxgContactNumPoints(contact));

    if (numPoints != 0u)
    {
        contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes,
            16u * uint(numPoints));
        forceAndIndiceByteOffset = pxgAtomicAddU32(
            &patchAndContactCounters->forceAndIndiceBytes, 4u * uint(numPoints));

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu; // overflow
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu; // overflow
        }
    }

    PxsContactManagerOutput* output = cmOutputs + testIndex;

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        float4* baseContactStream = (float4*)(contactStream + contactByteOffset);

        for (uint i = 0u; i < uint(pxgContactNumPatches(contact)); ++i)
        {
            for (uint j = 0u; j < pxgContactNumPatchPoints(contact, i); ++j)
            {
                const PxgContactPoint p = pxgContactPatchPoint(contact, i, j);
                *(baseContactStream++) = float4(p.p.x, p.p.y, p.p.z, p.d);
            }
        }

        output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
        output->contactPoints = startContactPoints + contactByteOffset;
    }
    else
    {
        output->contactForces = (float*)0;
        output->contactPoints = (uint8_t*)0;
    }

    const uint allflags = ((uint*)(&(output->allflagsStart)))[0];

    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags;

    statusFlags &= (~PXG_CM_eTOUCH_KNOWN);

    if (numPoints != 0u)
        statusFlags |= PXG_CM_eHAS_TOUCH;
    else
        statusFlags |= PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;

    const bool currentlyHasTouch = numPatches > 0u;

    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);
    touchChangeFlags[testIndex] = change ? 1u : 0u;
    patchChangeFlags[testIndex] = (prevPatches != uint(numPatches)) ? 1u : 0u;

    ((uint*)(&(output->allflagsStart)))[0] = pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags),
        pxgMergeU8U8(numPatches, 0u));
    output->nbContacts = numPoints;

    uint patchIndex = 0xFFFFFFFFu;
    if (numPatches != 0u)
    {
        patchIndex = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, 64u * uint(numPatches));

        if ((patchIndex + 64u * uint(numPatches)) > patchBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu; // overflow

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            ((uint*)(&(output->allflagsStart)))[0] =
                pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u);
            output->nbContacts = 0u;

            touchChangeFlags[testIndex] = previouslyHadTouch ? 1u : 0u;
            patchChangeFlags[testIndex] = prevPatches != 0u ? 1u : 0u;
        }
        else
        {
            output->contactPatches = startContactPatches + patchIndex;
        }
    }

    if (patchIndex != 0xFFFFFFFFu)
    {
        PxContactPatch* patches = ((PxContactPatch*)(patchStream + patchIndex));

        float restitution = 0.0f;
        float dynamicFriction = 0.0f;
        float staticFriction = 0.0f;
        float damping = 0.0f;
        uint materialFlags = 0u;

        const uint16_t materialIndex0 = uint16_t(shape0.materialIndex);
        const uint16_t materialIndex1 = uint16_t(shape1.materialIndex);

        pxgCombineMaterialsIndexed(materials, uint(materialIndex0), uint(materialIndex1),
            staticFriction, dynamicFriction, restitution, materialFlags, damping);

        uint startContactIndex = 0u;

        for (uint i = 0u; i < uint(numPatches); ++i)
        {
            PxContactPatch* patch = patches + i;
            patch->normal = pxgContactPatchNormal(contact, i);
            patch->nbContacts = uint8_t(pxgContactNumPatchPoints(contact, i));
            patch->startContactIndex = uint16_t(startContactIndex);
            patch->staticFriction = staticFriction;
            patch->dynamicFriction = dynamicFriction;
            patch->damping = damping;
            patch->restitution = restitution;
            patch->materialIndex0 = materialIndex0;
            patch->materialIndex1 = materialIndex1;
            patch->materialFlags = uint8_t(materialFlags);
            patch->internalFlags = 0u;
            patch->mMassModification[0] = 1.0f;
            patch->mMassModification[1] = 1.0f;
            patch->mMassModification[2] = 1.0f;
            patch->mMassModification[3] = 1.0f;
            startContactIndex += pxgContactNumPatchPoints(contact, i);
        }
    }
}

#if PXG_WGSL
struct PxgTestInputWgsl
{
    uint cacheRef0;
    uint cacheRef1;
    PxgShapeWgsl shape0;
    PxgShapeWgsl shape1;
    PxgTransform transform0;
    PxgTransform transform1;
    float contactDist;
    float restDist;
    uint swapShapes;
};

void pxgTestInputInitWgsl(out PxgTestInputWgsl inp, uint testIndex, uint cmInputs,
    uint shapes, uint transformCache, uint contactDistance, uint restDistance)
{
    const PxgContactManagerInput cmInput = pxgArenaLdContactManagerInputGjk(cmInputs + testIndex * 16u);
    inp.shape0 = pxgArenaLdShapeWgsl(shapes + cmInput.shapeRef0 * 48u);
    inp.shape1 = pxgArenaLdShapeWgsl(shapes + cmInput.shapeRef1 * 48u);
    const uint srcCacheRef0 = cmInput.transformCacheRef0;
    inp.cacheRef0 = srcCacheRef0;
    const PxsCachedTransform transformCache0 = pxgArenaLdCachedTransform(transformCache + srcCacheRef0 * 32u);
    const uint srcCacheRef1 = cmInput.transformCacheRef1;
    inp.cacheRef1 = srcCacheRef1;
    const PxsCachedTransform transformCache1 = pxgArenaLdCachedTransform(transformCache + srcCacheRef1 * 32u);
    inp.transform0 = transformCache0.transform;
    inp.transform1 = transformCache1.transform;
    inp.contactDist = pxgArenaF(contactDistance + srcCacheRef0 * 4u) +
        pxgArenaF(contactDistance + srcCacheRef1 * 4u);
    inp.restDist = restDistance != 0u ? pxgArenaF(restDistance + testIndex * 4u) : 0.0f;
    inp.swapShapes = 0u;
}

void pxgTestInputCheckTypesWgsl(inout PxgTestInputWgsl inp, uint type0, uint type1)
{
    if (type0 == inp.shape1.type && type1 == inp.shape0.type)
    {
        const PxgShapeWgsl tmpS = inp.shape0;
        inp.shape0 = inp.shape1;
        inp.shape1 = tmpS;
        pxgSwapU32(inp.cacheRef0, inp.cacheRef1);
        pxgSwapTransform(inp.transform0, inp.transform1);
        inp.swapShapes = 1u;
    }
}

bool pxgMakeConvexShapeWgsl(PxgShapeWgsl shape, PxgTransform pose, out PxgConvexShape convex)
{
    convex.coreType = 0xFFFFFFFFu;
    convex.useInlinePoints = 0u;
    convex.margin = 0.0f;
    convex.pose = pose;
    for (uint k = 0u; k < 10u; ++k)
        convex.coreWords[k] = 0u;
    for (uint k = 0u; k < 4u; ++k)
        convex.inlinePoints[k] = pxgVec3(0.0f, 0.0f, 0.0f);

    if (shape.type == PXG_GEOMETRY_CONVEXCORE)
    {
        convex.coreType = shape.hullOrMeshPtrLo;
        convex.coreWords[0] = asuint(shape.scale.scale.x);
        convex.coreWords[1] = asuint(shape.scale.scale.y);
        convex.coreWords[2] = asuint(shape.scale.scale.z);
        convex.coreWords[3] = asuint(shape.scale.rotation.x);
        convex.coreWords[4] = asuint(shape.scale.rotation.y);
        convex.coreWords[5] = asuint(shape.scale.rotation.z);
        convex.margin = shape.scale.rotation.w;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_SPHERE)
    {
        convex.coreType = PXG_CONVEXCORE_POINT;
        convex.margin = shape.scale.scale.x;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_CAPSULE)
    {
        convex.coreType = PXG_CONVEXCORE_SEGMENT;
        convex.coreWords[0] = asuint(shape.scale.scale.x * 2.0f);
        convex.margin = shape.scale.scale.y;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_BOX)
    {
        convex.coreType = PXG_CONVEXCORE_BOX;
        const PxgVec3 extents = shape.scale.scale * 2.0f;
        convex.coreWords[0] = asuint(extents.x);
        convex.coreWords[1] = asuint(extents.y);
        convex.coreWords[2] = asuint(extents.z);
        convex.margin = 0.0f;
        convex.pose = pose;
        return true;
    }
    else if (shape.type == PXG_GEOMETRY_CONVEXMESH)
    {
        convex.coreType = PXG_CONVEXCORE_POINTS;
        PxgConvexCorePointsCore core;
        const uint ptr = shape.hullOrMeshPtrLo;
        core.points = ptr + 48u;
        core.numPoints = (pxgArenaU(ptr + 16u) >> 8u) & 0xffu;
        core.stride = 16u;
        core.S = shape.scale.scale;
        core.R = shape.scale.rotation;
        core.pad[0] = 0u;
        core.pad[1] = 0u;
        convex.margin = 0.0f;
        convex.pose = pose;
        pxgPackPointsCore(convex, core);
        return true;
    }

    return false;
}

void pxgTestOutputWriteWgsl(uint testIndex, PxgGjkContact contacts[4], uint nbContacts,
    PxgShapeWgsl shape0, PxgShapeWgsl shape1, PxgVec3 normal, uint cmOutputs, uint materials,
    uint patchAndContactCounters, uint contactStream, uint patchStream, uint touchChangeFlags,
    uint patchChangeFlags, uint2 startContactPatches, uint2 startContactPoints, uint2 startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (nbContacts != 0u)
    {
        contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * nbContacts);
        forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
            contactByteOffset = 0xFFFFFFFFu;
        }
    }

    const uint outAddr = cmOutputs + testIndex * 48u;

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        const uint baseContactStream = contactStream + contactByteOffset;
        for (uint i = 0u; i < nbContacts; ++i)
        {
            const PxgGjkContact p = contacts[i];
            pxgArenaStFloat4(baseContactStream + i * 16u,
                float4(p.contact.x, p.contact.y, p.contact.z, p.separation));
        }

        pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
        pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
    }
    else
    {
        pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
        pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
    }

    const uint allflags = pxgArenaU(outAddr + 32u);
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags & (~PXG_CM_eTOUCH_KNOWN);
    statusFlags |= (nbContacts != 0u) ? PXG_CM_eHAS_TOUCH : PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
    const uint numPatches = (nbContacts > 0u) ? 1u : 0u;
    const bool currentlyHasTouch = nbContacts > 0u;
    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);

    pxgArenaSetU(touchChangeFlags + testIndex * 4u, change ? 1u : 0u);
    pxgArenaSetU(patchChangeFlags + testIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);

    pxgArenaSetU(outAddr + 32u,
        pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u)));
    pxgArenaStU16(outAddr + 36u, nbContacts);

    uint patchIndex = 0xFFFFFFFFu;
    if (nbContacts != 0u)
    {
        patchIndex = pxgArenaAtomicAddU(patchAndContactCounters + 0u, 64u);

        if ((patchIndex + 64u) > patchBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu;

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            pxgArenaSetU(outAddr + 32u, pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u));
            pxgArenaStU16(outAddr + 36u, 0u);
            pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));

            pxgArenaSetU(touchChangeFlags + testIndex * 4u, previouslyHadTouch ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + testIndex * 4u, prevPatches != 0u ? 1u : 0u);
        }
        else
        {
            pxgArenaStUint2(outAddr + 0u, pxgAddU64(startContactPatches, patchIndex));
        }
    }
    else
    {
        pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));
    }

    pxgInsertIntoPatchStreamWgsl(materials, patchStream, shape0, shape1, patchIndex, normal, nbContacts);
}

void pxgTestOutputWriteContactWgsl(uint testIndex, PxgContact contact, PxgShapeWgsl shape0,
    PxgShapeWgsl shape1, uint cmOutputs, uint materials, uint patchAndContactCounters,
    uint contactStream, uint patchStream, uint touchChangeFlags, uint patchChangeFlags,
    uint2 startContactPatches, uint2 startContactPoints, uint2 startContactForces,
    uint patchBytesLimit, uint contactBytesLimit, uint forceBytesLimit)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    const uint numPatches = pxgContactNumPatches(contact);
    const uint numPoints = pxgContactNumPoints(contact);

    if (numPoints != 0u)
    {
        contactByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 4u, 16u * numPoints);
        forceAndIndiceByteOffset = pxgArenaAtomicAddU(patchAndContactCounters + 8u, 4u * numPoints);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
            contactByteOffset = 0xFFFFFFFFu;
        }
    }

    const uint outAddr = cmOutputs + testIndex * 48u;

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        uint baseContactStream = contactStream + contactByteOffset;
        for (uint i = 0u; i < numPatches; ++i)
        {
            for (uint j = 0u; j < pxgContactNumPatchPoints(contact, i); ++j)
            {
                const PxgContactPoint p = pxgContactPatchPoint(contact, i, j);
                pxgArenaStFloat4(baseContactStream, float4(p.p.x, p.p.y, p.p.z, p.d));
                baseContactStream += 16u;
            }
        }

        pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
        pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
    }
    else
    {
        pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
        pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
    }

    const uint allflags = pxgArenaU(outAddr + 32u);
    const uint oldStatusFlags = pxgU16Low(pxgU32High(allflags));
    uint statusFlags = oldStatusFlags & (~PXG_CM_eTOUCH_KNOWN);
    statusFlags |= (numPoints != 0u) ? PXG_CM_eHAS_TOUCH : PXG_CM_eHAS_NO_TOUCH;

    const uint prevPatches = pxgU16High(pxgU32Low(allflags));
    const bool previouslyHadTouch = (oldStatusFlags & PXG_CM_eHAS_TOUCH) != 0u;
    const bool prevTouchKnown = (oldStatusFlags & PXG_CM_eTOUCH_KNOWN) != 0u;
    const bool currentlyHasTouch = numPatches > 0u;
    const bool change = (previouslyHadTouch != currentlyHasTouch) || (!prevTouchKnown);

    pxgArenaSetU(touchChangeFlags + testIndex * 4u, change ? 1u : 0u);
    pxgArenaSetU(patchChangeFlags + testIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);

    pxgArenaSetU(outAddr + 32u,
        pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u)));
    pxgArenaStU16(outAddr + 36u, numPoints);

    uint patchIndex = 0xFFFFFFFFu;
    if (numPatches != 0u)
    {
        patchIndex = pxgArenaAtomicAddU(patchAndContactCounters + 0u, 64u * numPatches);

        if ((patchIndex + 64u * numPatches) > patchBytesLimit)
        {
            pxgArenaAtomicOr(patchAndContactCounters + 12u, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu;

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            pxgArenaSetU(outAddr + 32u, pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u));
            pxgArenaStU16(outAddr + 36u, 0u);
            pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));

            pxgArenaSetU(touchChangeFlags + testIndex * 4u, previouslyHadTouch ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + testIndex * 4u, prevPatches != 0u ? 1u : 0u);
        }
        else
        {
            pxgArenaStUint2(outAddr + 0u, pxgAddU64(startContactPatches, patchIndex));
        }
    }
    else
    {
        pxgArenaStUint2(outAddr + 0u, uint2(0u, 0u));
    }

    if (patchIndex != 0xFFFFFFFFu)
    {
        float restitution = 0.0f;
        float dynamicFriction = 0.0f;
        float staticFriction = 0.0f;
        float damping = 0.0f;
        uint materialFlags = 0u;

        const uint materialIndex0 = shape0.materialIndex & 0xFFFFu;
        const uint materialIndex1 = shape1.materialIndex & 0xFFFFu;

        pxgCombineMaterialsIndexedWgsl(materials, materialIndex0, materialIndex1,
            staticFriction, dynamicFriction, restitution, materialFlags, damping);

        uint startContactIndex = 0u;
        for (uint i = 0u; i < numPatches; ++i)
        {
            const uint patchPts = pxgContactNumPatchPoints(contact, i);
            pxgStoreContactPatchWgsl(patchStream + patchIndex + i * 64u,
                pxgContactPatchNormal(contact, i), patchPts, startContactIndex,
                staticFriction, dynamicFriction, damping, restitution,
                materialIndex0, materialIndex1, materialFlags, 0u);
            startContactIndex += patchPts;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// convexCorePlaneNphase_Kernel

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void convexCorePlaneNphase_Kernel(uint numTests, uint cmInputs,
    uint cmOutputs, uint shapes, uint transformCache,
    uint contactDistance, uint materials, uint contactStream,
    uint patchStream, uint patchAndContactCounters,
    uint touchChangeFlags, uint patchChangeFlags, uint2 startContactPatches,
    uint2 startContactPoints, uint2 startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint testIndex = groupId.x * 1024u + groupThreadId.x;

    if (testIndex >= numTests)
        return;

    PxgTestInputWgsl in;
    pxgTestInputInitWgsl(in, testIndex, cmInputs, shapes, transformCache, contactDistance, 0u);
    pxgTestInputCheckTypesWgsl(in, PXG_GEOMETRY_PLANE, PXG_GEOMETRY_CONVEXCORE);

    PxgSchlockPlane plane0;
    plane0.n = pxgQuatRotate(in.transform0.q, pxgVec3(1.0f, 0.0f, 0.0f));
    plane0.d = -pxgDot(plane0.n, in.transform0.p);

    PxgConvexShape convex1;
    pxgMakeConvexShapeWgsl(in.shape1, in.transform1, convex1);

    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 points[4];
    float dists[4];
    const uint numContacts = pxgGenerateContactsPlane(plane0, convex1, in.contactDist, normal,
        points, dists);

    PxgGjkContact contacts[4];
    for (uint i = 0u; i < 4u; ++i)
    {
        contacts[i].contact = i < numContacts ? points[i] : pxgVec3(0.0f, 0.0f, 0.0f);
        contacts[i].separation = i < numContacts ? dists[i] : 0.0f;
    }

    pxgTestOutputWriteWgsl(testIndex, contacts, numContacts, in.shape0, in.shape1, -normal,
        cmOutputs, materials, patchAndContactCounters, contactStream, patchStream,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit);
}
#else

[shader("compute")]
[numthreads(1024, 1, 1)]
void convexCorePlaneNphase_Kernel(uint numTests, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, PxsMaterialData* materials, uint8_t* contactStream,
    uint8_t* patchStream, PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags, uint8_t* startContactPatches,
    uint8_t* startContactPoints, uint8_t* startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint threadIndex = groupId.x * groupDim.x + groupThreadId.x;
    const uint testIndex = threadIndex / 1u; // 1 thread per test

    if (testIndex >= numTests)
        return;

    PxgTestInput in;
    pxgTestInputInit(in, testIndex, cmInputs, shapes, transformCache, contactDistance, (float*)0);
    pxgTestInputCheckTypes(in, PXG_GEOMETRY_PLANE, PXG_GEOMETRY_CONVEXCORE);

    PxgSchlockPlane plane0;
    plane0.n = pxgQuatRotate(pxgQuat(in.transform0.q.x, in.transform0.q.y, in.transform0.q.z,
        in.transform0.q.w), pxgVec3(1.0f, 0.0f, 0.0f));
    plane0.d = -pxgDot(plane0.n, in.transform0.p);

    PxgConvexShape convex1;
    pxgMakeConvexShape(in.shape1, in.transform1, convex1);

    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 points[4];
    float dists[4];
    const uint numContacts = pxgGenerateContactsPlane(plane0, convex1, in.contactDist, normal,
        points, dists);

    PxgGjkContact contacts[4];
    for (uint i = 0u; i < 4u; ++i)
    {
        contacts[i].contact = i < numContacts ? points[i] : pxgVec3(0.0f, 0.0f, 0.0f);
        contacts[i].separation = i < numContacts ? dists[i] : 0.0f;
    }

    pxgTestOutputWrite(testIndex, contacts, numContacts, in.shape0, in.shape1, -normal,
        cmInputs, cmOutputs, materials, patchAndContactCounters, contactStream, patchStream,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit);
}
#endif

// ---------------------------------------------------------------------------
// convexCoreConvexNphase_Kernel

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void convexCoreConvexNphase_Kernel(uint numTests, uint cmInputs,
    uint cmOutputs, uint shapes, uint transformCache,
    uint contactDistance, uint materials, uint contactStream,
    uint patchStream, uint patchAndContactCounters,
    uint touchChangeFlags, uint patchChangeFlags, uint2 startContactPatches,
    uint2 startContactPoints, uint2 startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint testIndex = groupId.x * 512u + groupThreadId.x;

    if (testIndex >= numTests)
        return;

    PxgTestInputWgsl in;
    pxgTestInputInitWgsl(in, testIndex, cmInputs, shapes, transformCache, contactDistance, 0u);

    const PxgVec3 shift = (in.transform0.p + in.transform1.p) * 0.5f;
    PxgTransform pose0;
    pose0.p = in.transform0.p - shift;
    pose0.q = in.transform0.q;
    PxgTransform pose1;
    pose1.p = in.transform1.p - shift;
    pose1.q = in.transform1.q;

    PxgConvexShape convex0, convex1;
    pxgMakeConvexShapeWgsl(in.shape0, pose0, convex0);
    pxgMakeConvexShapeWgsl(in.shape1, pose1, convex1);

    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 points[4];
    float dists[4];
    const uint numContacts = pxgGenerateContacts(convex0, convex1, in.contactDist, normal,
        points, dists);

    PxgGjkContact contacts[4];
    for (uint i = 0u; i < 4u; ++i)
    {
        contacts[i].contact = i < numContacts ? (points[i] + shift) : pxgVec3(0.0f, 0.0f, 0.0f);
        contacts[i].separation = i < numContacts ? dists[i] : 0.0f;
    }

    pxgTestOutputWriteWgsl(testIndex, contacts, numContacts, in.shape0, in.shape1, normal,
        cmOutputs, materials, patchAndContactCounters, contactStream, patchStream,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit);
}
#else

[shader("compute")]
[numthreads(512, 1, 1)]
void convexCoreConvexNphase_Kernel(uint numTests, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, PxsMaterialData* materials, uint8_t* contactStream,
    uint8_t* patchStream, PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags, uint8_t* startContactPatches,
    uint8_t* startContactPoints, uint8_t* startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint threadIndex = groupId.x * groupDim.x + groupThreadId.x;
    const uint testIndex = threadIndex / 1u; // 1 thread per test

    if (testIndex >= numTests)
        return;

    PxgTestInput in;
    pxgTestInputInit(in, testIndex, cmInputs, shapes, transformCache, contactDistance, (float*)0);

    const PxgVec3 shift = (in.transform0.p + in.transform1.p) * 0.5f;
    PxgTransform pose0;
    pose0.p = in.transform0.p - shift;
    pose0.q = in.transform0.q;
    PxgTransform pose1;
    pose1.p = in.transform1.p - shift;
    pose1.q = in.transform1.q;

    PxgConvexShape convex0, convex1;
    pxgMakeConvexShape(in.shape0, pose0, convex0);
    pxgMakeConvexShape(in.shape1, pose1, convex1);

    PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 points[4];
    float dists[4];
    const uint numContacts = pxgGenerateContacts(convex0, convex1, in.contactDist, normal,
        points, dists);

    PxgGjkContact contacts[4];
    for (uint i = 0u; i < 4u; ++i)
    {
        contacts[i].contact = i < numContacts ? (points[i] + shift) : pxgVec3(0.0f, 0.0f, 0.0f);
        contacts[i].separation = i < numContacts ? dists[i] : 0.0f;
    }

    pxgTestOutputWrite(testIndex, contacts, numContacts, in.shape0, in.shape1, normal,
        cmInputs, cmOutputs, materials, patchAndContactCounters, contactStream, patchStream,
        touchChangeFlags, patchChangeFlags, startContactPatches, startContactPoints,
        startContactForces, patchBytesLimit, contactBytesLimit, forceBytesLimit);
}
#endif

// ---------------------------------------------------------------------------
// bv32Traversal.cuh -- the GJK/EPA translation unit carries its own copy of the
// traversal (pxgGjk prefixes, own groupshared stack) so it can be merged by
// inclusion or linked side by side with pxg_np_bv32.slang without duplicate
// symbols.

static const uint PXG_GJK_BV32_MAX_WARPS = 4u;
static const uint PXG_GJK_BV32_STACK_SIZE = 320u;

#if PXG_WGSL
groupshared int pxgGjkBv32NodeStack[PXG_GJK_BV32_STACK_SIZE];
groupshared uint pxgGjkBv32WarpActive[1];
#else
groupshared int pxgGjkBv32NodeStack[PXG_GJK_BV32_MAX_WARPS * PXG_GJK_BV32_STACK_SIZE];
groupshared uint pxgGjkBv32WarpActive[PXG_GJK_BV32_MAX_WARPS];
#endif

interface PxgGjkBv32Traverser
{
    // Called on leaf nodes. `primitiveIndex` is 0xFFFFFFFF when the lane has no
    // primitive to check. A full warp participates.
    [mutating] void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp);
    // Called to decide whether the traversal descends into a child box.
    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx);
};

void pxgGjkBv32TreeTraversal<T : PxgGjkBv32Traverser>(PxgBV32DataPacked* bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    const uint idxInWarp = pxgLaneIndex();

    // Publish the per-warp state so the loop bound is block-uniform.
    if (idxInWarp == 0u)
        pxgGjkBv32WarpActive[warpId] = active ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = active;

    for (;;)
    {
        uint anyActive = 0u;
        for (uint w = 0u; w < numWarps; ++w)
            anyActive |= pxgGjkBv32WarpActive[w];

        if (anyActive == 0u)
            break;

        if (pxgGjkBv32WarpActive[warpId] != 0u)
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

                uint primitiveIdx = 0xFFFFFFFFu;
                if (idxInWarp < nbPrimitives)
                    primitiveIdx = idxInWarp + primStartIndex;

                callback.intersectPrimitiveFullWarp(primitiveIdx, idxInWarp);
            }
            else
            {
                // Branch: every lane tests one child box.
                const uint nbChildren = node.mNbNodes;

                PxgVec3 mn = pxgVec3(0.0f, 0.0f, 0.0f);
                PxgVec3 mx = pxgVec3(0.0f, 0.0f, 0.0f);
                const bool hasBox = idxInWarp < nbChildren;
                if (hasBox)
                {
                    mn = pxgVec3(node.mMin[idxInWarp].x, node.mMin[idxInWarp].y,
                        node.mMin[idxInWarp].z);
                    mx = pxgVec3(node.mMax[idxInWarp].x, node.mMax[idxInWarp].y,
                        node.mMax[idxInWarp].z);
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
                    pxgGjkBv32NodeStack[stackBase + nbStack + offset] = int(currentIndex);

                nbStack += validCount;

                pushed = validCount > 0u;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
            }

            // Pop. When this iteration pushed, the new top is the last value
            // pushed, so broadcast it from that lane instead of re-reading
            // shared memory (which would race with the write above).
            const uint shuffled = pxgShfl(pushedValue, pushLane);
            const uint stacked = uint(pxgGjkBv32NodeStack[stackBase + (nbStack > 0u ? nbStack - 1u : 0u)]);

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
                pxgGjkBv32WarpActive[warpId] = 0u;
        }

        // Separates this iteration's stack writes from the next read and
        // publishes pxgGjkBv32WarpActive. Every warp in the block reaches it.
        GroupMemoryBarrierWithGroupSync();
    }
}

#if PXG_WGSL
void pxgGjkBv32TreeTraversalWgsl<T : PxgGjkBv32Traverser>(uint bv32PackedNodes,
    inout T callback)
{
    const uint idxInWarp = pxgLaneIndex();

    if (pxgWgUniformB(bv32PackedNodes == 0u))
        return;

    if (idxInWarp == 0u)
        pxgGjkBv32WarpActive[0] = 1u;

    GroupMemoryBarrierWithGroupSync();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = true;

    for (;;)
    {
        if (pxgWgUniformB(pxgGjkBv32WarpActive[0] == 0u))
            break;

        const uint nodeAddr = bv32PackedNodes + (currentNodeIndex >> 6u) * 1168u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1u) & 31u;
            const uint leafData = pxgArenaU(nodeAddr + 1024u + leafOffset * 4u);
            const uint nbPrimitives = (leafData >> 1u) & 63u;
            const uint primStartIndex = leafData >> 7u;

            uint primitiveIdx = 0xFFFFFFFFu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            callback.intersectPrimitiveFullWarp(primitiveIdx, idxInWarp);
        }
        else
        {
            const uint nbChildren = pxgArenaU(nodeAddr + 1152u);

            PxgVec3 mn = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 mx = pxgVec3(0.0f, 0.0f, 0.0f);
            const bool hasBox = idxInWarp < nbChildren;
            if (hasBox)
            {
                mn = pxgArenaLdVec3(nodeAddr + idxInWarp * 16u);
                mx = pxgArenaLdVec3(nodeAddr + 512u + idxInWarp * 16u);
            }

            const bool intersect = callback.intersectBoxFullWarp(hasBox, mn, mx);

            uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1u) | 1u;

            bool isValidNode = false;
            if (hasBox)
            {
                isValidNode = intersect;
                const uint childData = pxgArenaU(nodeAddr + 1024u + idxInWarp * 4u);
                if (isValidNode && (childData & 1u) == 0u)
                    currentIndex = (childData >> PXG_GU_BV4_CHILD_OFFSET_SHIFT_COUNT) << 6u;
            }

            const uint resultWarp = pxgBallot(isValidNode);
            const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
            const uint validCount = countbits(resultWarp);

            if (isValidNode)
                pxgGjkBv32NodeStack[nbStack + offset] = int(currentIndex);

            nbStack += validCount;

            pushed = validCount > 0u;
            pushLane = uint(firstbithigh(resultWarp));
            pushedValue = currentIndex;
        }

        const uint shuffled = pxgShfl(pushedValue, pushLane);
        const uint stacked = uint(pxgGjkBv32NodeStack[nbStack > 0u ? nbStack - 1u : 0u]);

        const bool hasNext = pxgWgUniformB(nbStack > 0u);
        const uint nextNode = pxgWgUniform(pushed ? shuffled : stacked);
        if (hasNext)
        {
            currentNodeIndex = nextNode;
            nbStack -= 1u;
        }
        else
        {
            haveNode = false;
        }

        if (!haveNode && idxInWarp == 0u)
            pxgGjkBv32WarpActive[0] = 0u;

        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

// ---------------------------------------------------------------------------
// GuConvexSupport.h: Contact / Contact32

static const uint PXG_CONTACT_MAX_PATCHES = 16u;
static const uint PXG_CONTACT_MAX_PATCH_POINTS = 4u;
static const float PXG_SAME_NORMAL = 0.999f;

struct PxgContactPoint
{
    PxgVec3 p;
    float d;
};

PxgContactPoint pxgContactPointMake(PxgVec3 p, float d)
{
    PxgContactPoint pt;
    pt.p = p;
    pt.d = d;
    return pt;
}

struct PxgContactPatch
{
    PxgVec3 normal;
    uint numPoints;
};

struct PxgContact
{
    PxgContactPatch mPatches[PXG_CONTACT_MAX_PATCHES];
    PxgContactPoint mPoints[PXG_CONTACT_MAX_PATCHES * PXG_CONTACT_MAX_PATCH_POINTS];
    uint mNumPatches;
    uint mNumPoints;
};

void pxgContactInit(inout PxgContact c)
{
    c.mNumPatches = 0u;
    c.mNumPoints = 0u;
}

uint pxgContactNumPatches(PxgContact c) { return c.mNumPatches; }
uint pxgContactNumPoints(PxgContact c) { return c.mNumPoints; }
uint pxgContactNumPatchPoints(PxgContact c, uint patchIndex)
{
    return c.mPatches[patchIndex].numPoints;
}
PxgVec3 pxgContactPatchNormal(PxgContact c, uint patchIndex) { return c.mPatches[patchIndex].normal; }
PxgContactPoint pxgContactPatchPoint(PxgContact c, uint patchIndex, uint pointIndex)
{
    return c.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + pointIndex];
}

void pxgContactAddPatchPoint(inout PxgContact c, uint patchIndex, PxgContactPoint point)
{
    PxgContactPatch patch = c.mPatches[patchIndex];

    PxgContactPoint points[PXG_CONTACT_MAX_PATCH_POINTS + 1u];
    points[0] = point;
    for (uint i = 0u; i < patch.numPoints; ++i)
        points[i + 1u] = c.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + i];
    for (uint i = 0u; i < patch.numPoints; ++i)
    {
        if (points[i].d > points[i + 1u].d)
        {
            const PxgContactPoint t = points[i];
            points[i] = points[i + 1u];
            points[i + 1u] = t;
        }
        else
            break;
    }

    PxgVec3 flat[PXG_CONTACT_MAX_PATCH_POINTS + 1u];
    for (uint i = 0u; i <= patch.numPoints; ++i)
        flat[i] = points[i].p;

    uint inds[4];
    const uint numPoints = pxgReducePolygon(flat, patch.numPoints + 1u, 1u, patch.normal,
        inds, true);
    for (uint i = 0u; i < numPoints; ++i)
        c.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + i] = points[inds[i]];

    c.mNumPoints -= patch.numPoints;
    c.mPatches[patchIndex].numPoints = numPoints;
    c.mNumPoints += c.mPatches[patchIndex].numPoints;
}

void pxgContactAddPatch(inout PxgContact c, PxgVec3 normal, PxgContactPoint point)
{
    if (c.mNumPatches < PXG_CONTACT_MAX_PATCHES)
    {
        const uint patchIndex = c.mNumPatches++;
        c.mPatches[patchIndex].normal = normal;
        c.mPatches[patchIndex].numPoints = 1u;
        c.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS] = point;
        ++c.mNumPoints;
        return;
    }

    float maxDot0 = -PXG_MAX_REAL;
    for (uint i = 0u; i < c.mNumPatches; ++i)
        maxDot0 = max(maxDot0, pxgDot(normal, c.mPatches[i].normal));

    float maxDot1 = -PXG_MAX_REAL;
    uint pi0 = 0xFFFFFFFFu;
    uint pi1 = 0xFFFFFFFFu;
    for (uint i = 0u; i < c.mNumPatches; ++i)
    {
        const PxgVec3 n0 = c.mPatches[i].normal;
        for (uint j = i + 1u; j < c.mNumPatches; ++j)
        {
            const PxgVec3 n1 = c.mPatches[j].normal;
            const float dot = pxgDot(n0, n1);
            if (dot > maxDot1)
            {
                maxDot1 = dot;
                pi0 = i;
                pi1 = j;
            }
        }
    }

    if (maxDot0 > maxDot1)
        return;

    float depth0 = c.mPoints[pi0 * PXG_CONTACT_MAX_PATCH_POINTS].d;
    for (uint i = 1u; i < c.mPatches[pi0].numPoints; ++i)
        depth0 = min(depth0, c.mPoints[pi0 * PXG_CONTACT_MAX_PATCH_POINTS + i].d);

    float depth1 = c.mPoints[pi1 * PXG_CONTACT_MAX_PATCH_POINTS].d;
    for (uint i = 1u; i < c.mPatches[pi1].numPoints; ++i)
        depth1 = min(depth1, c.mPoints[pi1 * PXG_CONTACT_MAX_PATCH_POINTS + i].d);

    const uint patchIndex = depth0 > depth1 ? pi0 : pi1;
    c.mNumPoints -= c.mPatches[patchIndex].numPoints;
    c.mPatches[patchIndex].normal = normal;
    c.mPatches[patchIndex].numPoints = 1u;
    c.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS] = point;
    ++c.mNumPoints;
}

void pxgContactAddPoint(inout PxgContact c, PxgVec3 position, PxgVec3 normal, float depth)
{
    for (uint i = 0u; i < c.mNumPatches; ++i)
    {
        if (pxgDot(c.mPatches[i].normal, normal) >= PXG_SAME_NORMAL)
        {
            pxgContactAddPatchPoint(c, i, pxgContactPointMake(position, depth));
            return;
        }
    }

    pxgContactAddPatch(c, normal, pxgContactPointMake(position, depth));
}

// GuConvexSupport.h: warpScan<AddOpPxU32, PxU32> (inclusive)
uint pxgWarpScanAddInclusive(uint input)
{
    for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
    {
        const uint v = pxgShflUp(input, reductionRadius);
        if (pxgLaneIndex() >= reductionRadius)
            input = input + v;
    }
    return input;
}

struct PxgContactNewPoint
{
    PxgContactPoint point;
    PxgVec3 normal;
};

PxgContactNewPoint pxgContactNewPointMake(PxgVec3 p, float d, PxgVec3 n)
{
    PxgContactNewPoint np;
    np.point = pxgContactPointMake(p, d);
    np.normal = n;
    return np;
}

struct PxgContact32
{
    PxgContact mContact;
    PxgContactNewPoint newPoints[PXG_WARP_SIZE * PXG_MAX_CONVEX_CONTACTS];
    PxgContactPoint tmpBuffer[8];
};

void pxgContact32Init(uint warpIndex)
{
    pxgTestTrimeshContact[warpIndex].mContact.mNumPatches = 0u;
    pxgTestTrimeshContact[warpIndex].mContact.mNumPoints = 0u;
    pxgContactInit(pxgTestTrimeshContact[warpIndex].mContact);
}

uint pxgContact32CopyPoints(uint warpIndex, PxgVec3 normal, PxgVec3 points[4], float dists[4],
    uint numPoints, PxgTransform transform)
{
    const PxgVec3 worldNormal = pxgQuatRotate(transform.q, normal);

    const uint prefixSum = pxgWarpScanAddInclusive(numPoints);

    const uint newPointOffset = prefixSum - numPoints;
    for (uint i = 0u; i < numPoints; ++i)
    {
        pxgTestTrimeshContact[warpIndex].newPoints[newPointOffset + i] =
            pxgContactNewPointMake(pxgTransformPoint(transform, points[i]), dists[i],
                worldNormal);
    }

    return pxgShfl(prefixSum, 31u);
}

uint pxgContact32ReducePoints(PxgVec3 p, float d, PxgVec3 n, uint mask, out uint deepest)
{
    float minDist = d;
    const uint pi0 = pxgMinIndex(minDist, mask, minDist);
    deepest = pi0;
    const PxgVec3 p0 = pxgShuffleVec3(PXG_FULL_MASK, p, int(pi0), PXG_WARP_SIZE);

    float maxDist = pxgMagnitude(p0 - p);
    const uint pi1 = pxgMaxIndex(maxDist, mask, maxDist);
    const PxgVec3 p1 = pxgShuffleVec3(PXG_FULL_MASK, p, int(pi1), PXG_WARP_SIZE);

    const float sideDist = pxgDot(pxgCross(n, p1 - p0), p - p0);
    float maxSideDist, minSideDist;
    const uint pi2 = pxgMinIndex(sideDist, mask, minSideDist);
    const uint pi3 = pxgMaxIndex(sideDist, mask, maxSideDist);

    return (1u << pi0) | (1u << pi1) | (1u << pi2) | (1u << pi3);
}

uint pxgContact32FindCreatePatch(uint warpIndex, PxgVec3 normal, uint thread)
{
    const uint curNumPatches = pxgTestTrimeshContact[warpIndex].mContact.mNumPatches;
    const PxgVec3 patchNormal = thread < curNumPatches
        ? pxgTestTrimeshContact[warpIndex].mContact.mPatches[thread].normal
        : pxgVec3(0.0f, 0.0f, 0.0f);

    float maxDot = pxgDot(normal, patchNormal);
    const uint maxDotThread = pxgMaxIndex(maxDot, PXG_FULL_MASK, maxDot);

    if (pxgWgUniformB(maxDot > PXG_SAME_NORMAL))
        return maxDotThread;

    if (pxgWgUniformB(curNumPatches < PXG_CONTACT_MAX_PATCHES))
    {
        if (thread == 0u)
        {
            const uint patchIndex =
                pxgTestTrimeshContact[warpIndex].mContact.mNumPatches++;
            pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints = 0u;
            pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].normal = normal;
        }

        pxgWaveBarrier();

        return pxgTestTrimeshContact[warpIndex].mContact.mNumPatches - 1u;
    }

    float patchMaxDot = -PXG_MAX_REAL;
    uint closestPatchThread = 0xFFFFFFFFu;
    for (uint i = thread + 1u; i < PXG_CONTACT_MAX_PATCHES; ++i)
    {
        const PxgVec3 otherNormal =
            pxgTestTrimeshContact[warpIndex].mContact.mPatches[i].normal;
        const float dot = pxgDot(patchNormal, otherNormal);
        if (patchMaxDot < dot)
        {
            patchMaxDot = dot;
            closestPatchThread = i;
        }
    }

    pxgWaveBarrier();

    const uint patchMaxDotThread = pxgMaxIndex(patchMaxDot, PXG_FULL_MASK, patchMaxDot);

    if (pxgWgUniformB(patchMaxDot > maxDot))
    {
        closestPatchThread = pxgShfl(closestPatchThread, patchMaxDotThread);
        const float dist0 =
            pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchMaxDotThread * PXG_CONTACT_MAX_PATCH_POINTS].d;
        const float dist1 =
            pxgTestTrimeshContact[warpIndex].mContact.mPoints[closestPatchThread * PXG_CONTACT_MAX_PATCH_POINTS].d;
        const uint patchIndex = dist0 > dist1 ? patchMaxDotThread : closestPatchThread;

        if (thread == 0u)
        {
            pxgTestTrimeshContact[warpIndex].mContact.mNumPoints -=
                pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints;
            pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints = 0u;
            pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].normal = normal;
        }

        pxgWaveBarrier();

        return patchIndex;
    }

    return 0xFFFFFFFFu;
}

void pxgContact32AddPoints(uint warpIndex, PxgVec3 normal, PxgVec3 points[4], float dists[4],
    uint numPoints, PxgTransform transform)
{
    const uint thread = pxgLaneIndex();

    const uint totalPoints = pxgWgUniform(
        pxgContact32CopyPoints(warpIndex, normal, points, dists, numPoints, transform));

    pxgWaveBarrier();

    const PxgContactNewPoint dummy = pxgContactNewPointMake(pxgVec3(0.0f, 0.0f, 0.0f),
        PXG_MAX_REAL, pxgVec3(0.0f, 0.0f, 0.0f));
    const uint numFullWarps = (totalPoints + PXG_WARP_SIZE - 1u) / PXG_WARP_SIZE;
    for (uint w = 0u; w < numFullWarps; ++w)
    {
        const uint i = w * PXG_WARP_SIZE + thread;
        uint allMask = pxgWgUniform(pxgBallot(i < totalPoints));
        while (allMask != 0u)
        {
            // Read up to 32 points from the newPoints buffer.
            const PxgContactNewPoint p = (allMask & (1u << thread)) != 0u
                ? pxgTestTrimeshContact[warpIndex].newPoints[i] : dummy;

            // Find the deepest point.
            float minDist = p.point.d;
            const uint minDistThread = pxgMinIndex(minDist, allMask, minDist);
            const PxgVec3 minDistNormal = pxgShuffleVec3(PXG_FULL_MASK, p.normal, int(minDistThread),
                PXG_WARP_SIZE);

            // Select points with the same normal as the deepest one.
            const bool sameNormal = pxgDot(p.normal, minDistNormal) > PXG_SAME_NORMAL;
            const uint sameNormalMask = allMask & pxgBallot(sameNormal);

            // Select up to 4 best points forming the largest quad.
            uint deepest;
            uint bestPointsMask = pxgContact32ReducePoints(p.point.p, p.point.d, minDistNormal,
                sameNormalMask, deepest);
            uint count = countbits(bestPointsMask);
            uint offset = countbits(bestPointsMask & ((1u << thread) - 1u));

            // Write the result into the tmp buffer.
            if ((bestPointsMask & (1u << thread)) != 0u)
                pxgTestTrimeshContact[warpIndex].tmpBuffer[offset] = p.point;

            // Remove processed points.
            allMask = pxgWgUniform(allMask & ~sameNormalMask);

            // Find/create a patch with the fitting normal.
            const uint patchIndex = pxgContact32FindCreatePatch(warpIndex, minDistNormal, thread);
            if (pxgWgUniformB(patchIndex == 0xFFFFFFFFu))
                continue; // we're told to drop the current points

            // Add existing patch points into the tmp buffer.
            const uint patchNumPoints =
                pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints;
            if (thread < patchNumPoints)
            {
                pxgTestTrimeshContact[warpIndex].tmpBuffer[count + thread] =
                    pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + thread];
            }

            count += patchNumPoints;

            pxgWaveBarrier();

            const bool patchPoint = thread < count;
            const uint patchPointMask = pxgBallot(patchPoint);

            // Read all collected points from the tmp buffer.
            const PxgContactPoint pp = patchPoint
                ? pxgTestTrimeshContact[warpIndex].tmpBuffer[thread]
                : pxgContactPointMake(pxgVec3(0.0f, 0.0f, 0.0f), 0.0f);
            // Select up to 4 best points forming the largest quad.
            bestPointsMask = pxgContact32ReducePoints(pp.p, pp.d, minDistNormal, patchPointMask,
                deepest);

            // Write the best points back into the patch.
            count = countbits(bestPointsMask);
            offset = countbits(bestPointsMask & ((1u << thread) - 1u));
            if ((bestPointsMask & (1u << thread)) != 0u)
            {
                pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + offset] =
                    pp;
            }

            pxgWaveBarrier();

            if (thread == 0u)
            {
                // Move the deepest point to the beginning.
                offset = countbits(bestPointsMask & ((1u << deepest) - 1u));
                const PxgContactPoint t =
                    pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS];
                pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS] =
                    pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + offset];
                pxgTestTrimeshContact[warpIndex].mContact.mPoints[patchIndex * PXG_CONTACT_MAX_PATCH_POINTS + offset] =
                    t;

                // Adjust point count.
                pxgTestTrimeshContact[warpIndex].mContact.mNumPoints -= patchNumPoints;
                pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints =
                    count;
                pxgTestTrimeshContact[warpIndex].mContact.mNumPoints +=
                    pxgTestTrimeshContact[warpIndex].mContact.mPatches[patchIndex].numPoints;
            }
            pxgWaveBarrier();
        }
    }
}

// ---------------------------------------------------------------------------
// TrimeshBvh + TestBvh

struct PxgGjkTrimeshBvh
{
    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    PxgBV32DataPacked* bv32PackedNodes;
    PxgMeshScale scale;
};

void pxgGjkTrimeshBvhInit(out PxgGjkTrimeshBvh bvh, PxgShape shape)
{
    uint8_t* trimeshGeomPtr = (uint8_t*)shape.hullOrMeshPtr;
    PxgBV32DataPacked* bv32PackedNodes;
    float4* trimeshVerts;
    uint4* trimeshTriIndices;
    pxgReadTriangleMesh2(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    bvh.bv32PackedNodes = bv32PackedNodes;
    bvh.trimeshVerts = trimeshVerts;
    bvh.trimeshTriIndices = trimeshTriIndices;
    bvh.scale = shape.scale;
}

// TrimeshBvh(const PxgFEMCloth&) -- the cloth path skips the header and reads
// the position / index arrays directly.
void pxgGjkTrimeshBvhInitCloth(out PxgGjkTrimeshBvh bvh, PxgFEMCloth femCloth)
{
    uint8_t* trimeshGeomPtr = (uint8_t*)femCloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u; // skip nbVerts_nbTets_maxDepth_nbBv32TreeNodes

    bvh.trimeshVerts = femCloth.mPosition_InvMass;
    bvh.trimeshTriIndices = femCloth.mTriangleVertexIndices;
    bvh.bv32PackedNodes = (PxgBV32DataPacked*)trimeshGeomPtr;
    bvh.scale.scale = pxgVec3(1.0f, 1.0f, 1.0f);
    bvh.scale.rotation = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
}

PxgBounds3 pxgGjkTrimeshBvhScaleBounds(PxgGjkTrimeshBvh bvh, PxgBounds3 bounds)
{
    PxgMeshScale inv;
    inv.scale = pxgVec3(1.0f / bvh.scale.scale.x, 1.0f / bvh.scale.scale.y,
        1.0f / bvh.scale.scale.z);
    inv.rotation = bvh.scale.rotation;
    const PxgMat33 rot = pxgMat33FromQuat(inv.rotation);
    PxgMat33 trans = pxgMat33Transpose(rot);
    trans.column0 = trans.column0 * inv.scale.x;
    trans.column1 = trans.column1 * inv.scale.y;
    trans.column2 = trans.column2 * inv.scale.z;
    const PxgMat33 xform = pxgMat33Multiply(trans, rot);

    const PxgVec3 c = (bounds.minimum + bounds.maximum) * 0.5f;
    const PxgVec3 e = (bounds.maximum - bounds.minimum) * 0.5f;
    const PxgVec3 c0 = xform.column0 * e.x;
    const PxgVec3 c1 = xform.column1 * e.y;
    const PxgVec3 c2 = xform.column2 * e.z;
    const PxgVec3 w = pxgVec3(abs(c0.x) + abs(c1.x) + abs(c2.x),
        abs(c0.y) + abs(c1.y) + abs(c2.y), abs(c0.z) + abs(c1.z) + abs(c2.z));
    const PxgVec3 center = pxgMat33Transform(xform, c);
    PxgBounds3 r;
    r.minimum = center - w;
    r.maximum = center + w;
    return r;
}

PxgMat33 pxgGjkTrimeshScaleToMat33(PxgMeshScale s)
{
    const PxgMat33 rot = pxgMat33FromQuat(s.rotation);
    PxgMat33 trans = pxgMat33Transpose(rot);
    trans.column0 = trans.column0 * s.scale.x;
    trans.column1 = trans.column1 * s.scale.y;
    trans.column2 = trans.column2 * s.scale.z;
    return pxgMat33Multiply(trans, rot);
}

void pxgGjkTrimeshBvhCreateConvex(PxgGjkTrimeshBvh bvh, uint index, float margin,
    out PxgConvexShape prim)
{
    const uint4 inds = bvh.trimeshTriIndices[index];

    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.x]));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.y]));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.z]));

    PxgConvexCorePointsCore core;
#if PXG_WGSL
    core.points = 0u;
#else
    core.points = 0ull;
#endif
    core.numPoints = 3u;
    core.stride = uint8_t(sizeof(float4));
    core.S = pxgVec3(1.0f, 1.0f, 1.0f);
    core.R = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    core.pad[0] = 0u;
    core.pad[1] = 0u;

    prim.coreType = PXG_CONVEXCORE_POINTS;
    prim.pose = pxgTransformIdentity();
    for (uint k = 0u; k < 10u; ++k)
        prim.coreWords[k] = 0u;
    prim.inlinePoints[0] = v0;
    prim.inlinePoints[1] = v1;
    prim.inlinePoints[2] = v2;
    prim.inlinePoints[3] = pxgVec3(0.0f, 0.0f, 0.0f);
    prim.useInlinePoints = 1u;
    pxgPackPointsCore(prim, core);
    prim.margin = margin;
}

float4 pxgGjkTrimeshBvhGetTriBarycentric(PxgGjkTrimeshBvh bvh, uint index, PxgVec3 p)
{
    const uint4 inds = bvh.trimeshTriIndices[index];
    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.x]));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.y]));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.z]));

    const PxgVec3 e0 = v1 - v0;
    const PxgVec3 e1 = v2 - v0;
    const PxgVec3 e2 = p - v0;

    const float d00 = pxgDot(e0, e0);
    const float d01 = pxgDot(e0, e1);
    const float d11 = pxgDot(e1, e1);
    const float d20 = pxgDot(e2, e0);
    const float d21 = pxgDot(e2, e1);

    const float denom = d00 * d11 - d01 * d01;
    const float by = (d11 * d20 - d01 * d21) / denom;
    const float bz = (d00 * d21 - d01 * d20) / denom;
    return float4(1.0f - by - bz, by, bz, 0.0f);
}

PxgVec3 pxgGjkTrimeshBvhGetTriNormal(PxgGjkTrimeshBvh bvh, uint index)
{
    const uint4 inds = bvh.trimeshTriIndices[index];
    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.x]));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.y]));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(bvh.trimeshVerts[inds.z]));
    return pxgNormalizedDivide(pxgCross(v1 - v0, v2 - v0));
}

// Per-warp shared contact accumulator for the trimesh kernel (data-only; no pointers).
#if PXG_WGSL
groupshared PxgContact32 pxgTestTrimeshContact[1];
#else
groupshared PxgContact32 pxgTestTrimeshContact[4];
#endif

struct PxgGjkTrimeshCallback : PxgGjkBv32Traverser
{
    uint warpIndex;
    PxgTestInput in;
    PxgConvexShape convex;
    PxgBounds3 convexBounds;
    float margin;
    PxgGjkTrimeshBvh trimesh;
    PxgVec3 normal;
    PxgVec3 points[4];
    float dists[4];
    uint numPoints;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        PxgVec3 n = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 pts[4];
        float ds[4];
        for (uint i = 0u; i < 4u; ++i)
        {
            pts[i] = pxgVec3(0.0f, 0.0f, 0.0f);
            ds[i] = 0.0f;
        }
        uint num = 0u;

        if (primitiveIndex != 0xFFFFFFFFu)
        {
            PxgConvexShape tri;
            pxgGjkTrimeshBvhCreateConvex(trimesh, primitiveIndex, margin, tri);
            const PxgVec3 triNormal = pxgGjkTrimeshBvhGetTriNormal(trimesh, primitiveIndex);
            num = pxgGenerateContactsCull(convex, tri, in.contactDist, triNormal, n, pts, ds);
        }

        pxgContact32AddPoints(warpIndex, n, pts, ds, num, in.transform1);

        normal = n;
        numPoints = num;
        for (uint i = 0u; i < 4u; ++i)
        {
            points[i] = pts[i];
            dists[i] = ds[i];
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            const PxgBounds3 a = convexBounds;
            return !(b.minimum.x > a.maximum.x || b.maximum.x < a.minimum.x ||
                b.minimum.y > a.maximum.y || b.maximum.y < a.minimum.y ||
                b.minimum.z > a.maximum.z || b.maximum.z < a.minimum.z);
        }
        return false;
    }
};

#if PXG_WGSL
struct PxgGjkTrimeshBvhWgsl
{
    uint trimeshVerts;
    uint trimeshTriIndices;
    uint bv32PackedNodes;
    PxgMeshScale scale;
};

void pxgGjkTrimeshBvhInitWgsl(out PxgGjkTrimeshBvhWgsl bvh, PxgShapeWgsl shape)
{
    uint trimeshGeomPtr = shape.hullOrMeshPtrLo;
    uint bv32PackedNodes;
    uint trimeshVerts;
    uint trimeshTriIndices;
    pxgReadTriangleMesh2Wgsl(trimeshGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);
    bvh.bv32PackedNodes = bv32PackedNodes;
    bvh.trimeshVerts = trimeshVerts;
    bvh.trimeshTriIndices = trimeshTriIndices;
    bvh.scale = shape.scale;
}

void pxgGjkTrimeshBvhInitClothWgsl(out PxgGjkTrimeshBvhWgsl bvh, uint femClothAddr)
{
    bvh.bv32PackedNodes = pxgArenaU(femClothAddr + 0u) + 16u;
    bvh.trimeshVerts = pxgArenaU(femClothAddr + 16u);
    bvh.trimeshTriIndices = pxgArenaU(femClothAddr + 72u);
    bvh.scale.scale = pxgVec3(1.0f, 1.0f, 1.0f);
    bvh.scale.rotation = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
}

PxgBounds3 pxgGjkTrimeshBvhScaleBoundsWgsl(PxgGjkTrimeshBvhWgsl bvh, PxgBounds3 bounds)
{
    PxgMeshScale inv;
    inv.scale = pxgVec3(1.0f / bvh.scale.scale.x, 1.0f / bvh.scale.scale.y,
        1.0f / bvh.scale.scale.z);
    inv.rotation = bvh.scale.rotation;
    const PxgMat33 rot = pxgMat33FromQuat(inv.rotation);
    PxgMat33 trans = pxgMat33Transpose(rot);
    trans.column0 = trans.column0 * inv.scale.x;
    trans.column1 = trans.column1 * inv.scale.y;
    trans.column2 = trans.column2 * inv.scale.z;
    const PxgMat33 xform = pxgMat33Multiply(trans, rot);

    const PxgVec3 c = (bounds.minimum + bounds.maximum) * 0.5f;
    const PxgVec3 e = (bounds.maximum - bounds.minimum) * 0.5f;
    const PxgVec3 c0 = xform.column0 * e.x;
    const PxgVec3 c1 = xform.column1 * e.y;
    const PxgVec3 c2 = xform.column2 * e.z;
    const PxgVec3 w = pxgVec3(abs(c0.x) + abs(c1.x) + abs(c2.x),
        abs(c0.y) + abs(c1.y) + abs(c2.y), abs(c0.z) + abs(c1.z) + abs(c2.z));
    const PxgVec3 center = pxgMat33Transform(xform, c);
    PxgBounds3 r;
    r.minimum = center - w;
    r.maximum = center + w;
    return r;
}

void pxgGjkTrimeshBvhCreateConvexWgsl(PxgGjkTrimeshBvhWgsl bvh, uint index, float margin,
    out PxgConvexShape prim)
{
    const uint4 inds = pxgArenaLdUint4(bvh.trimeshTriIndices + index * 16u);

    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.x * 16u)));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.y * 16u)));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.z * 16u)));

    PxgConvexCorePointsCore core;
    core.points = 0u;
    core.numPoints = 3u;
    core.stride = 16u;
    core.S = pxgVec3(1.0f, 1.0f, 1.0f);
    core.R = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    core.pad[0] = 0u;
    core.pad[1] = 0u;

    prim.coreType = PXG_CONVEXCORE_POINTS;
    prim.pose = pxgTransformIdentity();
    for (uint k = 0u; k < 10u; ++k)
        prim.coreWords[k] = 0u;
    prim.inlinePoints[0] = v0;
    prim.inlinePoints[1] = v1;
    prim.inlinePoints[2] = v2;
    prim.inlinePoints[3] = pxgVec3(0.0f, 0.0f, 0.0f);
    prim.useInlinePoints = 1u;
    pxgPackPointsCore(prim, core);
    prim.margin = margin;
}

float4 pxgGjkTrimeshBvhGetTriBarycentricWgsl(PxgGjkTrimeshBvhWgsl bvh, uint index, PxgVec3 p)
{
    const uint4 inds = pxgArenaLdUint4(bvh.trimeshTriIndices + index * 16u);
    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.x * 16u)));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.y * 16u)));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.z * 16u)));

    const PxgVec3 e0 = v1 - v0;
    const PxgVec3 e1 = v2 - v0;
    const PxgVec3 e2 = p - v0;

    const float d00 = pxgDot(e0, e0);
    const float d01 = pxgDot(e0, e1);
    const float d11 = pxgDot(e1, e1);
    const float d20 = pxgDot(e2, e0);
    const float d21 = pxgDot(e2, e1);

    const float denom = d00 * d11 - d01 * d01;
    const float by = (d11 * d20 - d01 * d21) / denom;
    const float bz = (d00 * d21 - d01 * d20) / denom;
    return float4(1.0f - by - bz, by, bz, 0.0f);
}

PxgVec3 pxgGjkTrimeshBvhGetTriNormalWgsl(PxgGjkTrimeshBvhWgsl bvh, uint index)
{
    const uint4 inds = pxgArenaLdUint4(bvh.trimeshTriIndices + index * 16u);
    const PxgMat33 xform = pxgGjkTrimeshScaleToMat33(bvh.scale);
    const PxgVec3 v0 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.x * 16u)));
    const PxgVec3 v1 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.y * 16u)));
    const PxgVec3 v2 = pxgMat33Transform(xform, pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.trimeshVerts + inds.z * 16u)));
    return pxgNormalizedDivide(pxgCross(v1 - v0, v2 - v0));
}

struct PxgGjkTrimeshCallbackWgsl : PxgGjkBv32Traverser
{
    uint warpIndex;
    PxgTestInputWgsl in;
    PxgConvexShape convex;
    PxgBounds3 convexBounds;
    float margin;
    PxgGjkTrimeshBvhWgsl trimesh;
    PxgVec3 normal;
    PxgVec3 points[4];
    float dists[4];
    uint numPoints;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        PxgVec3 n = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 pts[4];
        float ds[4];
        for (uint i = 0u; i < 4u; ++i)
        {
            pts[i] = pxgVec3(0.0f, 0.0f, 0.0f);
            ds[i] = 0.0f;
        }
        uint num = 0u;

        if (primitiveIndex != 0xFFFFFFFFu)
        {
            PxgConvexShape tri;
            pxgGjkTrimeshBvhCreateConvexWgsl(trimesh, primitiveIndex, margin, tri);
            const PxgVec3 triNormal = pxgGjkTrimeshBvhGetTriNormalWgsl(trimesh, primitiveIndex);
            num = pxgGenerateContactsCull(convex, tri, in.contactDist, triNormal, n, pts, ds);
        }

        pxgContact32AddPoints(warpIndex, n, pts, ds, num, in.transform1);

        normal = n;
        numPoints = num;
        for (uint i = 0u; i < 4u; ++i)
        {
            points[i] = pts[i];
            dists[i] = ds[i];
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            const PxgBounds3 a = convexBounds;
            return !(b.minimum.x > a.maximum.x || b.maximum.x < a.minimum.x ||
                b.minimum.y > a.maximum.y || b.maximum.y < a.minimum.y ||
                b.minimum.z > a.maximum.z || b.maximum.z < a.minimum.z);
        }
        return false;
    }
};

[shader("compute")]
[numthreads(32, 1, 1)]
void convexCoreTrimeshNphase_Kernel32(uint numTests, uint cmInputs,
    uint cmOutputs, uint shapes, uint transformCache,
    uint contactDistance, uint materials, uint contactStream,
    uint patchStream, uint patchAndContactCounters,
    uint touchChangeFlags, uint patchChangeFlags, uint2 startContactPatches,
    uint2 startContactPoints, uint2 startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint warpThreadIndex = groupThreadId.x;

    for (uint blockWarpIndex = 0u; blockWarpIndex < 4u; ++blockWarpIndex)
    {
        const uint testIndex = groupId.x * 4u + blockWarpIndex;
        if (testIndex >= numTests)
            continue;

        PxgGjkTrimeshCallbackWgsl callback;
        callback.warpIndex = 0u;
        callback.normal = pxgVec3(0.0f, 0.0f, 0.0f);
        callback.numPoints = 0u;
        for (uint i = 0u; i < 4u; ++i)
        {
            callback.points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
            callback.dists[i] = 0.0f;
        }

        pxgTestInputInitWgsl(callback.in, testIndex, cmInputs, shapes, transformCache,
            contactDistance, 0u);
        pxgTestInputCheckTypesWgsl(callback.in, PXG_GEOMETRY_CONVEXCORE, PXG_GEOMETRY_TRIANGLEMESH);

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(callback.in.transform1.q) * callback.in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(callback.in.transform1.q,
            callback.in.transform0.p - callback.in.transform1.p);
        pxgMakeConvexShapeWgsl(callback.in.shape0, transform0in1, callback.convex);
        callback.convexBounds = pxgConvexShapeComputeBounds(callback.convex);
        callback.convexBounds.minimum -= pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        callback.convexBounds.maximum += pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        pxgGjkTrimeshBvhInitWgsl(callback.trimesh, callback.in.shape1);
        if (warpThreadIndex == 0u)
            pxgContact32Init(0u);
        callback.convexBounds = pxgGjkTrimeshBvhScaleBoundsWgsl(callback.trimesh, callback.convexBounds);
        const PxgVec3 dims = callback.convexBounds.maximum - callback.convexBounds.minimum;
        callback.margin = min(dims.x, min(dims.y, dims.z)) * 0.0001f;

        pxgWaveBarrier();

        pxgGjkBv32TreeTraversalWgsl<PxgGjkTrimeshCallbackWgsl>(
            callback.trimesh.bv32PackedNodes, callback);

        pxgWaveBarrier();

        if (warpThreadIndex == 0u)
        {
            pxgTestOutputWriteContactWgsl(testIndex, pxgTestTrimeshContact[0].mContact,
                callback.in.shape0, callback.in.shape1, cmOutputs, materials,
                patchAndContactCounters, contactStream, patchStream, touchChangeFlags, patchChangeFlags,
                startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
                contactBytesLimit, forceBytesLimit);
        }

        pxgWaveBarrier();
    }
}
#else
[shader("compute")]
[numthreads(32, 4, 1)]
void convexCoreTrimeshNphase_Kernel32(uint numTests, PxgContactManagerInput* cmInputs,
    PxsContactManagerOutput* cmOutputs, PxgShape* shapes, PxsCachedTransform* transformCache,
    float* contactDistance, PxsMaterialData* materials, uint8_t* contactStream,
    uint8_t* patchStream, PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags, uint8_t* startContactPatches,
    uint8_t* startContactPoints, uint8_t* startContactForces, uint patchBytesLimit,
    uint contactBytesLimit, uint forceBytesLimit, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint warpThreadIndex = groupThreadId.x;
    const uint blockWarpIndex = groupThreadId.y;

    const uint testIndex = groupThreadId.y + groupId.x * groupDim.y; // A warp per test
    const bool testActive = testIndex < numTests;

    PxgGjkTrimeshCallback callback;
    callback.warpIndex = blockWarpIndex;
    callback.normal = pxgVec3(0.0f, 0.0f, 0.0f);
    callback.numPoints = 0u;
    for (uint i = 0u; i < 4u; ++i)
    {
        callback.points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
        callback.dists[i] = 0.0f;
    }

    if (testActive)
    {
        pxgTestInputInit(callback.in, testIndex, cmInputs, shapes, transformCache,
            contactDistance, (float*)0);
        pxgTestInputCheckTypes(callback.in, PXG_GEOMETRY_CONVEXCORE, PXG_GEOMETRY_TRIANGLEMESH);

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(callback.in.transform1.q) * callback.in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(callback.in.transform1.q,
            callback.in.transform0.p - callback.in.transform1.p);
        pxgMakeConvexShape(callback.in.shape0, transform0in1, callback.convex);
        callback.convexBounds = pxgConvexShapeComputeBounds(callback.convex);
        callback.convexBounds.minimum -= pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        callback.convexBounds.maximum += pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        pxgGjkTrimeshBvhInit(callback.trimesh, callback.in.shape1);
        if (warpThreadIndex == 0u)
            pxgContact32Init(blockWarpIndex);
        // The traversal tests the bounds in the mesh's vertex space.
        callback.convexBounds = pxgGjkTrimeshBvhScaleBounds(callback.trimesh, callback.convexBounds);
        const PxgVec3 dims = callback.convexBounds.maximum - callback.convexBounds.minimum;
        callback.margin = min(dims.x, min(dims.y, dims.z)) * 0.0001f;
    }
    else
    {
        callback.trimesh.bv32PackedNodes = (PxgBV32DataPacked*)0;
    }

    pxgGjkBv32TreeTraversal<PxgGjkTrimeshCallback>(
        callback.trimesh.bv32PackedNodes,
        blockWarpIndex * PXG_GJK_BV32_STACK_SIZE, blockWarpIndex, groupDim.y, testActive, callback);

    pxgWaveBarrier();

    if (testActive && warpThreadIndex == 0u)
    {
        pxgTestOutputWriteContact(testIndex, pxgTestTrimeshContact[blockWarpIndex].mContact,
            callback.in.shape0, callback.in.shape1, cmOutputs, materials,
            patchAndContactCounters, contactStream, patchStream, touchChangeFlags, patchChangeFlags,
            startContactPatches, startContactPoints, startContactForces, patchBytesLimit,
            contactBytesLimit, forceBytesLimit);
    }
}
#endif

// ===========================================================================
// PxgDeformableContactInfo.h: PxgFEMContactWriter (the convex-core mesh
// kernels write through it, so Slang needs [mutating] on the methods).
// ===========================================================================

struct PxgGjkFemOtherContactInfo
{
    uint64_t pairInd0;
    uint pairInd1;
    uint rigidMatInd_isInCollision;
};

struct PxgGjkFEMContactWriter
{
    float4* outPoint;
    float4* outNormalPen;
    float4* outBarycentric;
    PxgGjkFemOtherContactInfo* outContactInfo;
    uint* totalContactCount;

    // Sorting buffers. X is either Rigid or Particle.
    uint64_t* contactByX;
    uint* tempContactByX;
    uint* contactIndexSortedByX;
    uint* contactSortedByX;

    uint maxNumContacts;
};

bool pxgGjkFemWriteContactNoBarycentric(PxgGjkFEMContactWriter w, uint index, float4 contact,
    float4 normalPen, uint64_t pairInd0, uint pairInd1, uint64_t rigidId)
{
    if (index >= w.maxNumContacts)
        return false;

    w.contactByX[index] = rigidId;
    w.tempContactByX[index] = uint(rigidId & 0xffffffffull);
    w.contactIndexSortedByX[index] = index;

    w.outPoint[index] = contact;
    w.outNormalPen[index] = normalPen;
    w.outContactInfo[index].pairInd0 = pairInd0;
    w.outContactInfo[index].pairInd1 = pairInd1;

    return true;
}

bool pxgGjkFemWriteContact(PxgGjkFEMContactWriter w, uint index, float4 contact, float4 normalPen,
    float4 barycentric, uint64_t pairInd0, uint pairInd1, uint64_t id)
{
    if (index >= w.maxNumContacts)
        return false;

    w.contactByX[index] = id;
    w.tempContactByX[index] = uint(id & 0xffffffffull);
    w.contactIndexSortedByX[index] = index;

    w.outPoint[index] = contact;
    w.outNormalPen[index] = normalPen;
    w.outBarycentric[index] = barycentric;
    w.outContactInfo[index].pairInd0 = pairInd0;
    w.outContactInfo[index].pairInd1 = pairInd1;

    return true;
}

// PxgSimulationCoreDesc.h: PxEncodeSoftBodyIndex / PxEncodeClothIndex.
static const uint PXG_GJK_BITSHIFT_TET_ID = 20u;
static const uint PXG_GJK_BITSHIFT_ELEMENT_ID = 20u;

uint pxgGjkEncodeSoftBodyIndex(uint softBodyId, uint tetId)
{
    return (softBodyId << PXG_GJK_BITSHIFT_TET_ID) | tetId;
}

uint pxgGjkEncodeClothIndex(uint clothId, uint elementId)
{
    return (clothId << PXG_GJK_BITSHIFT_ELEMENT_ID) | elementId;
}

// deformableElementFilter.cuh: find() for a rigid / compressed-particle pair.
bool pxgGjkFindRigidFilterPair(PxgRigidFilterPair* pairs, uint nbPairs, uint64_t rigidId,
    uint compressedParticleId)
{
    for (uint i = 0u; i < nbPairs; ++i)
    {
        const PxgRigidFilterPair pair = pairs[i];
        if (pair.index0 == rigidId && pair.index1 == compressedParticleId)
            return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// TetmeshBvh + TrimeshBvh (the trimesh one is shared with the convex-core
// trimesh kernel above).

struct PxgGjkTetmeshBvh
{
    float4* tetmeshVerts;
    uint4* tetmeshTetIndices;
    uint8_t* tetmeshSurfaceHint;
    PxgBV32DataPacked* bv32PackedNodes;
};

void pxgGjkTetmeshBvhInit(out PxgGjkTetmeshBvh bvh, PxgShape shape, PxgSoftBody* softbodies)
{
    const uint softbodyId = shape.particleOrSoftbodyId;
    const PxgSoftBody softbody = softbodies[softbodyId];
    uint8_t* tetmeshGeomPtr = (uint8_t*)softbody.mTetMeshData;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u; // skip nbVerts_nbTets_maxDepth_nbBv32TreeNodes

    bvh.tetmeshVerts = softbody.mPosition_InvMass;
    bvh.tetmeshTetIndices = softbody.mTetIndices;
    bvh.tetmeshSurfaceHint = softbody.mTetMeshSurfaceHint;
    bvh.bv32PackedNodes = (PxgBV32DataPacked*)tetmeshGeomPtr;
}

void pxgGjkTetmeshBvhCreateConvex(PxgGjkTetmeshBvh bvh, uint index, float margin,
    out PxgConvexShape prim)
{
    const uint4 inds = bvh.tetmeshTetIndices[index];

    PxgConvexCorePointsCore core;
#if PXG_WGSL
    core.points = 0u;
#else
    core.points = 0ull;
#endif
    core.numPoints = 4u;
    core.stride = uint8_t(sizeof(float4));
    core.S = pxgVec3(1.0f, 1.0f, 1.0f);
    core.R = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    core.pad[0] = 0u;
    core.pad[1] = 0u;

    prim.coreType = PXG_CONVEXCORE_POINTS;
    prim.pose = pxgTransformIdentity();
    for (uint k = 0u; k < 10u; ++k)
        prim.coreWords[k] = 0u;
    prim.inlinePoints[0] = pxgFloat4ToVec3(bvh.tetmeshVerts[inds.x]);
    prim.inlinePoints[1] = pxgFloat4ToVec3(bvh.tetmeshVerts[inds.y]);
    prim.inlinePoints[2] = pxgFloat4ToVec3(bvh.tetmeshVerts[inds.z]);
    prim.inlinePoints[3] = pxgFloat4ToVec3(bvh.tetmeshVerts[inds.w]);
    prim.useInlinePoints = 1u;
    pxgPackPointsCore(prim, core);
    prim.margin = margin;
}

bool pxgGjkBoundsIntersect(PxgBounds3 a, PxgBounds3 b)
{
    return !(b.minimum.x > a.maximum.x || b.maximum.x < a.minimum.x ||
        b.minimum.y > a.maximum.y || b.maximum.y < a.minimum.y ||
        b.minimum.z > a.maximum.z || b.maximum.z < a.minimum.z);
}

// ---------------------------------------------------------------------------
// convexCoreTetmeshNphase_Kernel32

// Per-warp tetmesh state lives in registers (no groupshared PSB pointers).
struct PxgGjkTetmeshCallback : PxgGjkBv32Traverser
{
    PxgTestInput in;
    PxgConvexShape convex;
    PxgBounds3 convexBounds;
    float margin;
    PxgGjkTetmeshBvh tetmesh;
    uint64_t rigidId;
    uint softbodyId;
    PxgGjkFEMContactWriter writer;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 points[4];
        float dists[4];
        for (uint i = 0u; i < 4u; ++i)
        {
            points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
            dists[i] = 0.0f;
        }
        uint numPoints = 0u;

        if (primitiveIndex != 0xFFFFFFFFu)
        {
            PxgConvexShape tet;
            pxgGjkTetmeshBvhCreateConvex(tetmesh, primitiveIndex, margin, tet);
            numPoints = pxgGenerateContacts(convex, tet, in.contactDist, normal, points, dists);
        }

        if (numPoints != 0u)
        {
            const uint64_t pairInd0 = rigidId;
            const uint pairInd1 = pxgGjkEncodeSoftBodyIndex(softbodyId, primitiveIndex);
            uint index = 0u;
            if (idxInWarp == 0u)
                index = pxgAtomicAddU32(writer.totalContactCount, numPoints);
            index = pxgShfl(index, 0u);

            for (uint i = 0u; i < numPoints; ++i)
            {
                const PxgVec3 point = points[i] + normal * dists[i] * 0.5f;
                if (dists[i] < 0.0f)
                    dists[i] = dists[i] * 0.4f; // VR: fake ERP, it overshoots otherwise
                const float4 posRest = float4(point.x, point.y, point.z, in.restDist);
                const float4 normDist = float4(-normal.x, -normal.y, -normal.z, dists[i]);
                pxgGjkFemWriteContactNoBarycentric(writer, index + i, posRest, normDist, pairInd0,
                    pairInd1, pairInd0);
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgGjkBoundsIntersect(convexBounds, b);
        }
        return false;
    }
};

#if PXG_WGSL
struct PxgGjkFEMContactWriterWgsl
{
    uint outPointLo;
    uint outPointHi;
    uint outNormalPenLo;
    uint outNormalPenHi;
    uint outBarycentricLo;
    uint outBarycentricHi;
    uint outContactInfoLo;
    uint outContactInfoHi;
    uint totalContactCountLo;
    uint totalContactCountHi;
    uint contactByXLo;
    uint contactByXHi;
    uint tempContactByXLo;
    uint tempContactByXHi;
    uint contactIndexSortedByXLo;
    uint contactIndexSortedByXHi;
    uint contactSortedByXLo;
    uint contactSortedByXHi;
    uint maxNumContacts;
    uint pad;
};

bool pxgGjkFemWriteContactNoBarycentricWgsl(PxgGjkFEMContactWriterWgsl w, uint index, float4 contact,
    float4 normalPen, uint2 pairInd0, uint pairInd1, uint2 rigidId)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaStUint2(w.contactByXLo + index * 8u, rigidId);
    pxgArenaSetU(w.tempContactByXLo + index * 4u, rigidId.x);
    pxgArenaSetU(w.contactIndexSortedByXLo + index * 4u, index);

    pxgArenaStFloat4(w.outPointLo + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPenLo + index * 16u, normalPen);
    pxgArenaStUint2(w.outContactInfoLo + index * 16u + 0u, pairInd0);
    pxgArenaSetU(w.outContactInfoLo + index * 16u + 8u, pairInd1);

    return true;
}

bool pxgGjkFemWriteContactWgsl(PxgGjkFEMContactWriterWgsl w, uint index, float4 contact, float4 normalPen,
    float4 barycentric, uint2 pairInd0, uint pairInd1, uint2 id)
{
    if (index >= w.maxNumContacts)
        return false;

    pxgArenaStUint2(w.contactByXLo + index * 8u, id);
    pxgArenaSetU(w.tempContactByXLo + index * 4u, id.x);
    pxgArenaSetU(w.contactIndexSortedByXLo + index * 4u, index);

    pxgArenaStFloat4(w.outPointLo + index * 16u, contact);
    pxgArenaStFloat4(w.outNormalPenLo + index * 16u, normalPen);
    pxgArenaStFloat4(w.outBarycentricLo + index * 16u, barycentric);
    pxgArenaStUint2(w.outContactInfoLo + index * 16u + 0u, pairInd0);
    pxgArenaSetU(w.outContactInfoLo + index * 16u + 8u, pairInd1);

    return true;
}

bool pxgGjkFindRigidFilterPairWgsl(uint pairs, uint nbPairs, uint2 rigidId,
    uint compressedParticleId)
{
    for (uint i = 0u; i < nbPairs; ++i)
    {
        const uint2 index0 = pxgArenaLdUint2(pairs + i * 32u + 0u);
        const uint2 index1 = pxgArenaLdUint2(pairs + i * 32u + 8u);
        if (index0.x == rigidId.x && index0.y == rigidId.y &&
            index1.x == compressedParticleId && index1.y == 0u)
            return true;
    }
    return false;
}

struct PxgGjkTetmeshBvhWgsl
{
    uint tetmeshVerts;
    uint tetmeshTetIndices;
    uint bv32PackedNodes;
};

void pxgGjkTetmeshBvhInitWgsl(out PxgGjkTetmeshBvhWgsl bvh, PxgShapeWgsl shape, uint softbodies)
{
    const uint softbodyId = shape.particleOrSoftbodyId;
    const uint sbAddr = softbodies + softbodyId * 432u;
    const uint mTetMeshDataLo = pxgArenaU(sbAddr + 0u);

    bvh.tetmeshVerts = pxgArenaU(sbAddr + 64u);
    bvh.tetmeshTetIndices = pxgArenaU(sbAddr + 16u);
    bvh.bv32PackedNodes = mTetMeshDataLo + 16u;
}

void pxgGjkTetmeshBvhCreateConvexWgsl(PxgGjkTetmeshBvhWgsl bvh, uint index, float margin,
    out PxgConvexShape prim)
{
    const uint4 inds = pxgArenaLdUint4(bvh.tetmeshTetIndices + index * 16u);

    PxgConvexCorePointsCore core;
    core.points = 0u;
    core.numPoints = 4u;
    core.stride = 16u;
    core.S = pxgVec3(1.0f, 1.0f, 1.0f);
    core.R = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    core.pad[0] = 0u;
    core.pad[1] = 0u;

    prim.coreType = PXG_CONVEXCORE_POINTS;
    prim.pose = pxgTransformIdentity();
    for (uint k = 0u; k < 10u; ++k)
        prim.coreWords[k] = 0u;
    prim.inlinePoints[0] = pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.tetmeshVerts + inds.x * 16u));
    prim.inlinePoints[1] = pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.tetmeshVerts + inds.y * 16u));
    prim.inlinePoints[2] = pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.tetmeshVerts + inds.z * 16u));
    prim.inlinePoints[3] = pxgFloat4ToVec3(pxgArenaLdFloat4(bvh.tetmeshVerts + inds.w * 16u));
    prim.useInlinePoints = 1u;
    pxgPackPointsCore(prim, core);
    prim.margin = margin;
}

struct PxgGjkTetmeshCallbackWgsl : PxgGjkBv32Traverser
{
    PxgTestInputWgsl in;
    PxgConvexShape convex;
    PxgBounds3 convexBounds;
    float margin;
    PxgGjkTetmeshBvhWgsl tetmesh;
    uint2 rigidId;
    uint softbodyId;
    PxgGjkFEMContactWriterWgsl writer;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 points[4];
        float dists[4];
        for (uint i = 0u; i < 4u; ++i)
        {
            points[i] = pxgVec3(0.0f, 0.0f, 0.0f);
            dists[i] = 0.0f;
        }
        uint numPoints = 0u;

        if (primitiveIndex != 0xFFFFFFFFu)
        {
            PxgConvexShape tet;
            pxgGjkTetmeshBvhCreateConvexWgsl(tetmesh, primitiveIndex, margin, tet);
            numPoints = pxgGenerateContacts(convex, tet, in.contactDist, normal, points, dists);
        }

        const uint laneOffset = pxgWarpScanExclusiveAdd(numPoints);
        const uint totalWarpPoints = pxgShfl(laneOffset + numPoints, 31u);
        if (totalWarpPoints != 0u)
        {
            uint baseIndex = 0u;
            if (idxInWarp == 0u)
                baseIndex = pxgArenaAtomicAddU(writer.totalContactCountLo, totalWarpPoints);
            baseIndex = pxgShfl(baseIndex, 0u);
            const uint index = baseIndex + laneOffset;
            const uint2 pairInd0 = rigidId;
            const uint pairInd1 = pxgGjkEncodeSoftBodyIndex(softbodyId, primitiveIndex);

            for (uint i = 0u; i < numPoints; ++i)
            {
                const PxgVec3 point = points[i] + normal * dists[i] * 0.5f;
                if (dists[i] < 0.0f)
                    dists[i] = dists[i] * 0.4f;
                const float4 posRest = float4(point.x, point.y, point.z, in.restDist);
                const float4 normDist = float4(-normal.x, -normal.y, -normal.z, dists[i]);
                pxgGjkFemWriteContactNoBarycentricWgsl(writer, index + i, posRest, normDist, pairInd0,
                    pairInd1, pairInd0);
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgGjkBoundsIntersect(convexBounds, b);
        }
        return false;
    }
};

[shader("compute")]
[numthreads(32, 1, 1)]
void convexCoreTetmeshNphase_Kernel32(uint numTests, uint cmInputs,
    uint shapes, uint softbodies, uint shapeToRigidRemapTable,
    uint transformCache, uint contactDistance, uint restDistance,
    PxgGjkFEMContactWriterWgsl writer, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    for (uint blockWarpIndex = 0u; blockWarpIndex < 4u; ++blockWarpIndex)
    {
        const uint testIndex = groupId.x * 4u + blockWarpIndex;
        if (testIndex >= numTests)
            continue;

        PxgGjkTetmeshCallbackWgsl callback;
        callback.writer = writer;

        pxgTestInputInitWgsl(callback.in, testIndex, cmInputs, shapes, transformCache, contactDistance,
            restDistance);
        pxgTestInputCheckTypesWgsl(callback.in, PXG_GEOMETRY_CONVEXCORE,
            PXG_GEOMETRY_TETRAHEDRONMESH);

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(callback.in.transform1.q) * callback.in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(callback.in.transform1.q,
            callback.in.transform0.p - callback.in.transform1.p);
        pxgMakeConvexShapeWgsl(callback.in.shape0, transform0in1, callback.convex);
        callback.convexBounds = pxgConvexShapeComputeBounds(callback.convex);
        callback.convexBounds.minimum -= pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        callback.convexBounds.maximum += pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        pxgGjkTetmeshBvhInitWgsl(callback.tetmesh, callback.in.shape1, softbodies);
        const PxgVec3 tDims = callback.convexBounds.maximum - callback.convexBounds.minimum;
        callback.margin = min(tDims.x, min(tDims.y, tDims.z)) * 0.0001f;
        callback.rigidId = pxgArenaLdUint2(shapeToRigidRemapTable + callback.in.cacheRef0 * 8u);
        callback.softbodyId = callback.in.shape1.particleOrSoftbodyId;

        pxgWaveBarrier();

        pxgGjkBv32TreeTraversalWgsl<PxgGjkTetmeshCallbackWgsl>(
            callback.tetmesh.bv32PackedNodes, callback);

        pxgWaveBarrier();
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void convexCoreClothmeshNphase_Kernel32(uint stackPtr, uint midphasePairsNum,
    uint cmInputs, uint shapes, uint femClothes,
    uint shapeToRigidRemapTable, uint transformCache,
    uint contactDistance, uint restDistance, uint filterPairs,
    uint nbFilterPairs, uint stackSizeBytes, uint stackSizeNeededOnDevice,
    PxgGjkFEMContactWriterWgsl writer, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    const uint threadIndex = groupId.x * 512u + groupThreadId.x;
    const uint numThreads = 512u * pxgGridDimX();
    const uint stackSize = stackSizeBytes / 16u;
    const uint numMidphasePairsFound = pxgArenaU(midphasePairsNum);
    const uint numPairs = min(numMidphasePairsFound, stackSize);

    for (uint pairIndex = threadIndex; pairIndex < numPairs; pairIndex += numThreads)
    {
        const uint4 testPair = pxgArenaLdUint4(stackPtr + pairIndex * 16u);
        const uint cmIndex = testPair.x;
        const uint triIndex = testPair.y;

        PxgTestInputWgsl in;
        pxgTestInputInitWgsl(in, cmIndex, cmInputs, shapes, transformCache, contactDistance,
            restDistance);
        pxgTestInputCheckTypesWgsl(in, PXG_GEOMETRY_CONVEXCORE, PXG_GEOMETRY_TRIANGLEMESH);

        const uint2 rigidInd = pxgArenaLdUint2(shapeToRigidRemapTable + in.cacheRef0 * 8u);
        const uint clothId = in.shape1.particleOrSoftbodyId;

        PxgGjkTrimeshBvhWgsl bvh;
        pxgGjkTrimeshBvhInitClothWgsl(bvh, femClothes + clothId * 400u);

        const uint4 vertInds = pxgArenaLdUint4(bvh.trimeshTriIndices + triIndex * 16u);
        if (pxgGjkFindRigidFilterPairWgsl(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.x)) &&
            pxgGjkFindRigidFilterPairWgsl(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.y)) &&
            pxgGjkFindRigidFilterPairWgsl(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.z)))
        {
            continue;
        }

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(in.transform1.q) * in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(in.transform1.q, in.transform0.p - in.transform1.p);

        PxgConvexShape convex0;
        pxgMakeConvexShapeWgsl(in.shape0, transform0in1, convex0);
        PxgBounds3 bounds0 = pxgConvexShapeComputeBounds(convex0);
        bounds0.minimum -= pxgVec3(in.contactDist, in.contactDist, in.contactDist);
        bounds0.maximum += pxgVec3(in.contactDist, in.contactDist, in.contactDist);

        const float triMarginK = 0.001f;
        const PxgVec3 dims = bounds0.maximum - bounds0.minimum;
        const float margin = max(dims.x, max(dims.y, dims.z)) * triMarginK;

        PxgConvexShape convex1;
        pxgGjkTrimeshBvhCreateConvexWgsl(bvh, triIndex, margin, convex1);

        PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 points[4];
        float dists[4];
        const uint numPoints = pxgGenerateContacts(convex0, convex1, in.contactDist, normal,
            points, dists);

        if (numPoints != 0u)
        {
            const uint2 pairInd0 = rigidInd;
            const uint pairInd1 = pxgGjkEncodeClothIndex(clothId, triIndex);
            const uint index = pxgArenaAtomicAddU(writer.totalContactCountLo, numPoints);
            for (uint i = 0u; i < numPoints; ++i)
            {
                const PxgVec3 point = points[i] + normal * dists[i] * 0.5f;
                const float4 posRest = float4(point.x, point.y, point.z, in.restDist);
                const float4 normDist = float4(-normal.x, -normal.y, -normal.z, dists[i]);
                pxgGjkFemWriteContactWgsl(writer, index + i, posRest, normDist,
                    pxgGjkTrimeshBvhGetTriBarycentricWgsl(bvh, triIndex, point), pairInd0, pairInd1,
                    rigidInd);
            }
        }
    }

    if (threadIndex == 0u)
        pxgArenaAtomicMaxU(stackSizeNeededOnDevice, numMidphasePairsFound * 16u);
}
#else
[shader("compute")]
[numthreads(32, 4, 1)]
void convexCoreTetmeshNphase_Kernel32(uint numTests, PxgContactManagerInput* cmInputs,
    PxgShape* shapes, PxgSoftBody* softbodies, PxgNodeIndex* shapeToRigidRemapTable,
    PxsCachedTransform* transformCache, float* contactDistance, float* restDistance,
    PxgGjkFEMContactWriter writer, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint blockWarpIndex = groupThreadId.y;

    const uint testIndex = groupThreadId.y + groupId.x * groupDim.y; // A warp per test
    const bool testActive = testIndex < numTests;

    PxgGjkTetmeshCallback callback;
    callback.writer = writer;

    if (testActive)
    {
        pxgTestInputInit(callback.in, testIndex, cmInputs, shapes, transformCache, contactDistance,
            restDistance);
        pxgTestInputCheckTypes(callback.in, PXG_GEOMETRY_CONVEXCORE,
            PXG_GEOMETRY_TETRAHEDRONMESH);

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(callback.in.transform1.q) * callback.in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(callback.in.transform1.q,
            callback.in.transform0.p - callback.in.transform1.p);
        pxgMakeConvexShape(callback.in.shape0, transform0in1, callback.convex);
        callback.convexBounds = pxgConvexShapeComputeBounds(callback.convex);
        callback.convexBounds.minimum -= pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        callback.convexBounds.maximum += pxgVec3(
            callback.in.contactDist, callback.in.contactDist, callback.in.contactDist);
        pxgGjkTetmeshBvhInit(callback.tetmesh, callback.in.shape1, softbodies);
        const PxgVec3 tDims = callback.convexBounds.maximum - callback.convexBounds.minimum;
        callback.margin = min(tDims.x, min(tDims.y, tDims.z)) * 0.0001f;
        callback.rigidId = shapeToRigidRemapTable[callback.in.cacheRef0].mInd;
        callback.softbodyId = callback.in.shape1.particleOrSoftbodyId;
    }
    else
    {
        callback.tetmesh.bv32PackedNodes = (PxgBV32DataPacked*)0;
    }

    pxgGjkBv32TreeTraversal<PxgGjkTetmeshCallback>(
        callback.tetmesh.bv32PackedNodes,
        blockWarpIndex * PXG_GJK_BV32_STACK_SIZE, blockWarpIndex, groupDim.y, testActive, callback);
}

// ---------------------------------------------------------------------------
// convexCoreClothmeshNphase_Kernel32 -- one thread per midphase pair.

[shader("compute")]
[numthreads(512, 1, 1)]
void convexCoreClothmeshNphase_Kernel32(uint8_t* stackPtr, uint* midphasePairsNum,
    PxgContactManagerInput* cmInputs, PxgShape* shapes, PxgFEMCloth* femClothes,
    PxgNodeIndex* shapeToRigidRemapTable, PxsCachedTransform* transformCache,
    float* contactDistance, float* restDistance, PxgRigidFilterPair* filterPairs,
    uint nbFilterPairs, uint stackSizeBytes, uint* stackSizeNeededOnDevice,
    PxgGjkFEMContactWriter writer, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint3 groupDim, uint gridBlocks)
{
    const uint threadIndex = groupId.x * groupDim.x + groupThreadId.x;
    const uint numThreads = groupDim.x * gridBlocks;
    const uint stackSize = stackSizeBytes / uint(sizeof(uint4));
    const uint numMidphasePairsFound = midphasePairsNum[0];
    const uint numPairs = min(numMidphasePairsFound, stackSize);
    uint4* pairs = (uint4*)stackPtr;

    for (uint pairIndex = threadIndex; pairIndex < numPairs; pairIndex += numThreads)
    {
        const uint4 testPair = pairs[pairIndex];
        const uint cmIndex = testPair.x;
        const uint triIndex = testPair.y;

        PxgTestInput in;
        pxgTestInputInit(in, cmIndex, cmInputs, shapes, transformCache, contactDistance,
            restDistance);
        pxgTestInputCheckTypes(in, PXG_GEOMETRY_CONVEXCORE, PXG_GEOMETRY_TRIANGLEMESH);

        const uint64_t rigidInd = shapeToRigidRemapTable[in.cacheRef0].mInd;
        const uint clothId = in.shape1.particleOrSoftbodyId;

        PxgGjkTrimeshBvh bvh;
        pxgGjkTrimeshBvhInitCloth(bvh, femClothes[clothId]);

        const uint4 vertInds = bvh.trimeshTriIndices[triIndex];
        if (pxgGjkFindRigidFilterPair(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.x)) &&
            pxgGjkFindRigidFilterPair(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.y)) &&
            pxgGjkFindRigidFilterPair(filterPairs, nbFilterPairs, rigidInd,
                pxgGjkEncodeClothIndex(clothId, vertInds.z)))
        {
            continue;
        }

        PxgTransform transform0in1;
        transform0in1.q = pxgQuatConjugate(in.transform1.q) * in.transform0.q;
        transform0in1.p = pxgQuatRotateInv(in.transform1.q, in.transform0.p - in.transform1.p);

        PxgConvexShape convex0;
        pxgMakeConvexShape(in.shape0, transform0in1, convex0);
        PxgBounds3 bounds0 = pxgConvexShapeComputeBounds(convex0);
        bounds0.minimum -= pxgVec3(in.contactDist, in.contactDist, in.contactDist);
        bounds0.maximum += pxgVec3(in.contactDist, in.contactDist, in.contactDist);

        // Give the triangle a margin proportional to the convex shape's size,
        // for stability.
        const float triMarginK = 0.001f;
        const PxgVec3 dims = bounds0.maximum - bounds0.minimum;
        const float margin = max(dims.x, max(dims.y, dims.z)) * triMarginK;

        PxgConvexShape convex1;
        pxgGjkTrimeshBvhCreateConvex(bvh, triIndex, margin, convex1);

        PxgVec3 normal = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 points[4];
        float dists[4];
        const uint numPoints = pxgGenerateContacts(convex0, convex1, in.contactDist, normal,
            points, dists);

        if (numPoints != 0u)
        {
            const uint64_t pairInd0 = rigidInd;
            const uint pairInd1 = pxgGjkEncodeClothIndex(clothId, triIndex);
            const uint index = pxgAtomicAddU32(writer.totalContactCount, numPoints);
            for (uint i = 0u; i < numPoints; ++i)
            {
                const PxgVec3 point = points[i] + normal * dists[i] * 0.5f;
                const float4 posRest = float4(point.x, point.y, point.z, in.restDist);
                const float4 normDist = float4(-normal.x, -normal.y, -normal.z, dists[i]);
                pxgGjkFemWriteContact(writer, index + i, posRest, normDist,
                    pxgGjkTrimeshBvhGetTriBarycentric(bvh, triIndex, point), pairInd0, pairInd1,
                    rigidInd);
            }
        }
    }

    if (threadIndex == 0u)
        InterlockedMax(stackSizeNeededOnDevice[0], numMidphasePairsFound * uint(sizeof(uint4)));
}
#endif

#endif
