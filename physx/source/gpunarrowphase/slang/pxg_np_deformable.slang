// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of gpunarrowphase/src/CUDA/deformableCollision.cuh plus the
// deformable midphase kernels that drive it.
//
// Kept in its own translation unit (`pxg_np_deformable_common.slang`) so it can
// be developed in parallel with the convex/triangle layer. Everything that is
// also defined by `pxg_np_bv32.slang` is re-declared here with a `pxgDef`
// prefix rather than included, so the two translation units can be merged by
// inclusion *or* linked side by side without duplicate symbols.
//
// `bv32TreeTraversal` needs a per-warp `__shared__` stack separated by
// `__syncwarp()`. Slang has no warp barrier and `AllMemoryBarrierWithWaveSync()` is a
// fence, so the traversal is restructured the same way as `pxg_np_bv32.slang`:
// block-uniform loop bound + `WaveShuffle` pop whenever the iteration pushed.

#ifndef PXG_NP_DEFORMABLE_SLANG_H
#define PXG_NP_DEFORMABLE_SLANG_H

#include "pxg_np_reduction.slang"
#include "pxg_np_device.slang"
#include "pxg_np_convexmesh.slang"

static const uint PXG_DEF_MAX_WARPS = 8u;
static const uint PXG_DEF_STACK_SIZE = 320u;

groupshared int pxgDefBv32NodeStack[PXG_DEF_MAX_WARPS * PXG_DEF_STACK_SIZE];
groupshared uint pxgDefBv32WarpActive[PXG_DEF_MAX_WARPS];

// ---------------------------------------------------------------------------
// triangletriangle.cuh

// PxPlane mirror (foundation/PxPlane.h).
struct PxgDefPlane
{
    PxgVec3 n;
    float d;
};

// PxPlane(p0, p1, p2)
PxgDefPlane pxgDefPlaneFromPoints(PxgVec3 p0, PxgVec3 p1, PxgVec3 p2)
{
    PxgDefPlane p;
    p.n = pxgNormalized(pxgCross(p1 - p0, p2 - p0));
    p.d = -pxgDot(p0, p.n);
    return p;
}

float pxgDefPlaneDistance(PxgDefPlane p, PxgVec3 v) { return pxgDot(p.n, v) + p.d; }

struct PxgDefTriangle
{
    PxgVec3 verts[3];
    PxgDefPlane triPlane;
    PxgVec3 centroid;
};

// PxBounds3::include(const PxVec3&)
PxgBounds3 pxgDefBoundsInclude(PxgBounds3 b, PxgVec3 v)
{
    PxgBounds3 r;
    r.minimum = pxgMinimum(b.minimum, v);
    r.maximum = pxgMaximum(b.maximum, v);
    return r;
}

float pxgDefMinProject(PxgDefPlane plane, PxgDefTriangle triangle)
{
    return min(pxgDot(plane.n, triangle.verts[0]),
        min(pxgDot(plane.n, triangle.verts[1]), pxgDot(plane.n, triangle.verts[2]))) + plane.d;
}

float pxgDefTestSeparatingAxis(PxgVec3 axis, PxgDefTriangle triangle0, PxgDefTriangle triangle1)
{
    float min0;
    float max0;
    float min1;
    float max1;
    min0 = pxgDot(triangle0.verts[0], axis);
    max0 = min0;
    min1 = pxgDot(triangle1.verts[0], axis);
    max1 = min1;
    for (uint i = 1u; i < 3u; ++i)
    {
        const float proj0 = pxgDot(triangle0.verts[i], axis);
        const float proj1 = pxgDot(triangle1.verts[i], axis);

        min0 = min(proj0, min0);
        max0 = max(proj0, max0);
        min1 = min(proj1, min1);
        max1 = max(proj1, max1);
    }

    return max(min1 - max0, min0 - max1);
}

// satIntersect<TDoCross = true>
float pxgDefSatIntersect(PxgDefTriangle triangle0, PxgDefTriangle triangle1, float tolerance)
{
    float sep = pxgDefMinProject(triangle0.triPlane, triangle1);
    if (sep > tolerance)
        return sep;

    sep = max(sep, pxgDefMinProject(triangle1.triPlane, triangle0));
    if (sep > tolerance)
        return sep;

    PxgVec3 axes0[3];
    PxgVec3 axes1[3];

    axes0[0] = triangle0.verts[1] - triangle0.verts[0];
    axes0[1] = triangle0.verts[2] - triangle0.verts[0];
    axes0[2] = triangle0.verts[2] - triangle0.verts[1];

    axes1[0] = triangle1.verts[1] - triangle1.verts[0];
    axes1[1] = triangle1.verts[2] - triangle1.verts[0];
    axes1[2] = triangle1.verts[2] - triangle1.verts[1];

    for (uint i = 0u; i < 3u; ++i)
    {
        const PxgVec3 axis0 = axes0[i];
        for (uint j = 0u; j < 3u; ++j)
        {
            const PxgVec3 axis1 = axes1[j];
            PxgVec3 sepAxis = pxgCross(axis0, axis1);
            const float magSq = pxgMagnitudeSquared(sepAxis);
            if (magSq > 1e-5f)
            {
                sepAxis = sepAxis * (1.f / sqrt(magSq));
                const float tSep = pxgDefTestSeparatingAxis(sepAxis, triangle0, triangle1);
                sep = max(sep, tSep);
                if (sep > tolerance)
                    return sep;
            }
        }
    }

    return sep;
}

// ---------------------------------------------------------------------------
// deformableElementFilter.cuh + PxgSimulationCoreDesc.h cloth index encoding.

// PX_MAX_NB_DEFORMABLE_SURFACE_TRI (PxDeformableSurface.h).
static const uint PXG_DEF_MAX_NB_DEFORMABLE_SURFACE_TRI = 0x000fffffu;
static const uint PXG_DEF_BITSHIFT_ELEMENT_ID = 20u;

uint pxgDefEncodeClothIndex(uint clothId, uint elementId)
{
    return (clothId << PXG_DEF_BITSHIFT_ELEMENT_ID) | elementId;
}

// PxgNonRigidFilterPair::compare
int pxgDefNonRigidFilterPairCompare(PxgNonRigidFilterPair a, PxgNonRigidFilterPair b)
{
    if (a.index0 < b.index0)
        return -1;
    if (a.index0 > b.index0)
        return 1;
    if (a.index1 < b.index1)
        return -1;
    if (a.index1 > b.index1)
        return 1;
    if (a.index2 < b.index2)
        return -1;
    if (a.index2 > b.index2)
        return 1;
    return 0;
}

bool pxgDefFindNonRigidPair(PxgNonRigidFilterPair* pairs, uint nbPairs, PxgNonRigidFilterPair pair,
    bool ignoreIndex2)
{
    uint l = 0u;
    uint r = nbPairs;

    while (l < r)
    {
        const uint mid = (l + r) / 2u;
        const PxgNonRigidFilterPair p = pairs[mid];
        const int cmp = pxgDefNonRigidFilterPairCompare(pair, p);

        if (cmp == 0 || (ignoreIndex2 && pair.index0 == p.index0 && pair.index1 == p.index1))
            return true;
        if (cmp < 0)
            r = mid;
        else
            l = mid + 1u;
    }
    return false;
}

bool pxgDefFindNonRigid(PxgNonRigidFilterPair* pairs, uint nbPairs, uint compressedId0,
    uint compressedId1)
{
    PxgNonRigidFilterPair pair;
    pair.index0 = uint64_t(compressedId0);
    pair.index1 = compressedId1;
    pair.index2 = 0u;
    return pxgDefFindNonRigidPair(pairs, nbPairs, pair, true);
}

// PxgDeformableContactInfo.h: PxgFemFemContactInfo (16 bytes).
struct PxgDefFemFemContactInfo
{
    uint64_t pairInd0;
    uint pairInd1;
    uint auxInd;
};

static const uint PXG_DEF_PAIR_TYPE_FLAG_MASK = 1u << 30;
static const uint PXG_DEF_VALIDITY_FLAG_MASK = 1u << 31;

void pxgDefMarkVertexTrianglePair(inout PxgDefFemFemContactInfo c)
{
    c.auxInd &= ~PXG_DEF_PAIR_TYPE_FLAG_MASK;
}

void pxgDefMarkValidity(inout PxgDefFemFemContactInfo c, bool isValid)
{
    c.auxInd = (c.auxInd & ~PXG_DEF_VALIDITY_FLAG_MASK) | (uint(isValid) << 31);
}

void pxgDefSetAuxInd0(inout PxgDefFemFemContactInfo c, uint id)
{
    c.auxInd = (c.auxInd & ~0x00003fffu) | (id & 0x00003fffu);
}

void pxgDefSetAuxInd1(inout PxgDefFemFemContactInfo c, uint id)
{
    c.auxInd = (c.auxInd & ~0x1fffc000u) | ((id & 0x7fffu) << 14u);
}

// PxDeformableBodyFlag::eDISABLE_SELF_COLLISION
static const uint PXG_DEF_DISABLE_SELF_COLLISION = 1u << 0;

// ---------------------------------------------------------------------------
// PxgParticleSystem mirror (PxgParticleSystem.h + PxParticleGpu.h).
//
// Re-declared here with a `PxgDef` prefix rather than including
// `pxg_np_particle.slang`: that file is its own translation unit and defines
// 13 entry points, so including it would produce duplicate kernel symbols when
// the orchestrator links the TUs.

struct PxgDefPartGpuParticleData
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

struct PxgDefParticleSystem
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
    PxgDefPartGpuParticleData mCommonData;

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

// reduction.cuh: globalScanExclusiveSingleWarp (both overloads).
uint pxgDefGlobalScanExclusiveSingleWarp(bool threadContributesElement, uint* atomicCounter)
{
    const uint idxInWarp = WaveGetLaneIndex();

    const uint resultWarp = pxgBallot(threadContributesElement);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgAtomicAddU32(atomicCounter, validCount);

    return pxgShfl(startIndex, 0u) + offset;
}

uint pxgDefGlobalScanExclusiveSingleWarp(uint numElements, uint* atomicCounter)
{
    const uint idxInWarp = WaveGetLaneIndex();

    const uint offset = pxgWarpScanExclusiveAdd(numElements);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 31u)
    {
        const uint totalSum = offset + numElements;
        if (totalSum > 0u)
            startIndex = pxgAtomicAddU32(atomicCounter, totalSum);
    }

    return pxgShfl(startIndex, 31u) + offset;
}

// PxBounds3::contains(const PxVec3&)
bool pxgDefBoundsContains(PxgBounds3 b, PxgVec3 v)
{
    return (v.x >= b.minimum.x && v.x <= b.maximum.x) && (v.y >= b.minimum.y && v.y <= b.maximum.y) &&
        (v.z >= b.minimum.z && v.z <= b.maximum.z);
}

// femClothClothMidPhase.cu: distSqInRestPose (both overloads).
float pxgDefDistSqInRestPose(float4* restVerts, float4* restVertexBuffer, uint restVertexIndex,
    uint4 triIndex)
{
    if (restVerts == (float4*)0)
        return PXG_MAX_REAL;

    const PxgVec3 x1 = pxgFloat4ToVec3(restVerts[triIndex.x]);
    const PxgVec3 x2 = pxgFloat4ToVec3(restVerts[triIndex.y]);
    const PxgVec3 x3 = pxgFloat4ToVec3(restVerts[triIndex.z]);

    const PxgVec3 x0 = pxgFloat4ToVec3(restVertexBuffer[restVertexIndex]);

    const float d1 = pxgMagnitudeSquared(x1 - x0);
    const float d2 = pxgMagnitudeSquared(x2 - x0);
    const float d3 = pxgMagnitudeSquared(x3 - x0);

    return min(min(d1, d2), d3);
}

float pxgDefDistSqInRestPose(float4* restVerts0, float4* restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1)
{
    if (restVerts0 == (float4*)0)
        return PXG_MAX_REAL;

    const PxgVec3 e0_x0 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex0]);
    const PxgVec3 e0_x1 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex1]);

    const PxgVec3 e1_x0 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex0]);
    const PxgVec3 e1_x1 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex1]);

    const float d0 = pxgMagnitudeSquared(e0_x0 - e1_x0);
    const float d1 = pxgMagnitudeSquared(e0_x0 - e1_x1);
    const float d2 = pxgMagnitudeSquared(e0_x1 - e1_x0);
    const float d3 = pxgMagnitudeSquared(e0_x1 - e1_x1);

    return min(min(d0, d1), min(d2, d3));
}

float pxgDefMatRestDistSqTri(float4* restVerts, float4* restVertexBuffer, uint restVertexIndex,
    uint4 triIndex, float s, float t)
{
    if (restVerts == (float4*)0)
        return PXG_MAX_REAL;

    const PxgVec3 r0 = pxgFloat4ToVec3(restVertexBuffer[restVertexIndex]);
    const PxgVec3 r1 = pxgFloat4ToVec3(restVerts[triIndex.x]);
    const PxgVec3 r2 = pxgFloat4ToVec3(restVerts[triIndex.y]);
    const PxgVec3 r3 = pxgFloat4ToVec3(restVerts[triIndex.z]);
    const PxgVec3 rClosest = r1 + (r2 - r1) * s + (r3 - r1) * t;
    return pxgMagnitudeSquared(r0 - rClosest);
}

float pxgDefMatRestDistSqEdge(float4* restVerts0, float4* restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1, float s, float t)
{
    if (restVerts0 == (float4*)0)
        return PXG_MAX_REAL;

    const PxgVec3 r00 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex0]);
    const PxgVec3 r01 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex1]);
    const PxgVec3 r10 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex0]);
    const PxgVec3 r11 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex1]);
    const PxgVec3 p0 = r00 + (r01 - r00) * s;
    const PxgVec3 p1 = r10 + (r11 - r10) * t;
    return pxgMagnitudeSquared(p0 - p1);
}

bool pxgDefSpecSelfPassTri(float4* restVerts, float4* restVertexBuffer, uint restVertexIndex,
    uint4 triIndex, float s, float t, float distSq, float filterDistSq)
{
    if (restVerts == (float4*)0 || filterDistSq < 0.0f || distSq <= 2.25f * filterDistSq)
        return true;

    const PxgVec3 r0 = pxgFloat4ToVec3(restVertexBuffer[restVertexIndex]);
    const PxgVec3 r1 = pxgFloat4ToVec3(restVerts[triIndex.x]);
    const PxgVec3 r2 = pxgFloat4ToVec3(restVerts[triIndex.y]);
    const PxgVec3 r3 = pxgFloat4ToVec3(restVerts[triIndex.z]);
    const PxgVec3 e12 = r2 - r1;
    const PxgVec3 e13 = r3 - r1;
    const PxgVec3 rClosest = r1 + e12 * s + e13 * t;
    const float matRestSq = pxgMagnitudeSquared(r0 - rClosest);
    const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.84f : 0.65f;
    return distSq < ratioCap * matRestSq;
}

bool pxgDefSpecSelfPassEdge(float4* restVerts0, float4* restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1, float s, float t,
    float distSq, float filterDistSq)
{
    if (restVerts0 == (float4*)0 || filterDistSq < 0.0f || distSq <= 2.25f * filterDistSq)
        return true;

    const PxgVec3 r00 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex0]);
    const PxgVec3 r01 = pxgFloat4ToVec3(restVerts0[edge0_vertexIndex1]);
    const PxgVec3 r10 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex0]);
    const PxgVec3 r11 = pxgFloat4ToVec3(restVerts1[edge1_vertexIndex1]);
    const PxgVec3 d0 = r01 - r00;
    const PxgVec3 d1 = r11 - r10;
    const PxgVec3 p0 = r00 + d0 * s;
    const PxgVec3 p1 = r10 + d1 * t;
    const float matRestSq = pxgMagnitudeSquared(p0 - p1);
    const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.84f : 0.65f;
    return distSq < ratioCap * matRestSq;
}

// ---------------------------------------------------------------------------
// PxgFEMCloth.h: EdgeEncoding bit positions.

static const uint PXG_EDGE_TYPE0_EDGE_BASE_POS = 0u;
static const uint PXG_EDGE_TYPE1_EDGE_BASE_POS = 16u;
static const uint PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS = 11u;
static const uint PXG_EDGE_TYPE1_VERTEX0_ACTIVE_POS = 27u;

// ---------------------------------------------------------------------------
// deformableCollision.cuh

static const float PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD = 1.0e-6f;
static const float PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD =
    1.0f - PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD;

PxgBounds3 pxgDefTriBoundingBox(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2)
{
    PxgBounds3 r;
    r.minimum = pxgVec3(min(min(v0.x, v1.x), v2.x), min(min(v0.y, v1.y), v2.y),
        min(min(v0.z, v1.z), v2.z));
    r.maximum = pxgVec3(max(max(v0.x, v1.x), v2.x), max(max(v0.y, v1.y), v2.y),
        max(max(v0.z, v1.z), v2.z));
    return r;
}

PxgBounds3 pxgDefTetBoundingBox(PxgVec3 v0, PxgVec3 v1, PxgVec3 v2, PxgVec3 v3)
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

// PxBounds3::intersects(const PxBounds3&)
bool pxgDefBoundsIntersect(PxgBounds3 a, PxgBounds3 b)
{
    return !(b.minimum.x > a.maximum.x || b.maximum.x < a.minimum.x ||
        b.minimum.y > a.maximum.y || b.maximum.y < a.minimum.y ||
        b.minimum.z > a.maximum.z || b.maximum.z < a.minimum.z);
}

// PxBounds3::closestPoint(const PxVec3&)
PxgVec3 pxgDefBoundsClosestPoint(PxgBounds3 b, PxgVec3 v)
{
    return pxgMaximum(b.minimum, pxgMinimum(b.maximum, v));
}

PxgBounds3 pxgDefBoundsEmpty()
{
    PxgBounds3 b;
    b.minimum = pxgVec3(3.402823466e+38f, 3.402823466e+38f, 3.402823466e+38f);
    b.maximum = pxgVec3(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
    return b;
}

// PxBounds3::empty() -- PX_MAX_BOUNDS_EXTENTS is PX_MAX_REAL * 0.25f.
static const float PXG_DEF_MAX_BOUNDS_EXTENTS = 3.40282346638528859811704183484516925e+38f * 0.25f;

PxgBounds3 pxgDefBoundsSetEmpty()
{
    PxgBounds3 b;
    b.minimum = pxgVec3(PXG_DEF_MAX_BOUNDS_EXTENTS, PXG_DEF_MAX_BOUNDS_EXTENTS,
        PXG_DEF_MAX_BOUNDS_EXTENTS);
    b.maximum = pxgVec3(-PXG_DEF_MAX_BOUNDS_EXTENTS, -PXG_DEF_MAX_BOUNDS_EXTENTS,
        -PXG_DEF_MAX_BOUNDS_EXTENTS);
    return b;
}

// PxBounds3::basisExtent
PxgBounds3 pxgDefBoundsBasisExtent(PxgVec3 center, PxgMat33 basis, PxgVec3 extent)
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

PxgVec3 pxgDefBoundsCenter(PxgBounds3 b) { return (b.minimum + b.maximum) * 0.5f; }
PxgVec3 pxgDefBoundsExtents(PxgBounds3 b) { return (b.maximum - b.minimum) * 0.5f; }

// PxBounds3::transformFast(const PxTransform&, const PxBounds3&)
PxgBounds3 pxgDefBoundsTransformFast(PxgTransform transform, PxgBounds3 bounds)
{
    return pxgDefBoundsBasisExtent(pxgTransformPoint(transform, pxgDefBoundsCenter(bounds)),
        pxgMat33FromQuat(transform.q), pxgDefBoundsExtents(bounds));
}

// PxTransform::getInverse()
PxgTransform pxgDefTransformGetInverse(PxgTransform t)
{
    PxgTransform r;
    r.q = pxgQuatConjugate(t.q);
    r.p = pxgQuatRotateInv(t.q, -t.p);
    return r;
}

// dataReadWriteHelper.cuh: LoadShapePair (every thread reads the same words).
void pxgDefLoadShapePair(uint expectedType0, uint expectedType1, PxgContactManagerInput* cmInputs,
    uint cmIdx, PxgShape* gpuShapes, out PxgShape shape0, out uint transformCacheRef0,
    out PxgShape shape1, out uint transformCacheRef1)
{
    const PxgContactManagerInput cmInput = cmInputs[cmIdx];
    PxgShape* srcShape0 = gpuShapes + cmInput.shapeRef0;
    PxgShape* srcShape1 = gpuShapes + cmInput.shapeRef1;
    uint srcCacheRef0 = cmInput.transformCacheRef0;
    uint srcCacheRef1 = cmInput.transformCacheRef1;

    if (expectedType0 != expectedType1)
    {
        const uint type0 = srcShape0->type;
        if (type0 != expectedType0)
        {
            PxgShape* tmpShape = srcShape0;
            srcShape0 = srcShape1;
            srcShape1 = tmpShape;
            const uint tmpRef = srcCacheRef0;
            srcCacheRef0 = srcCacheRef1;
            srcCacheRef1 = tmpRef;
        }
    }

    shape0 = *srcShape0;
    shape1 = *srcShape1;
    transformCacheRef0 = srcCacheRef0;
    transformCacheRef1 = srcCacheRef1;
}

// ---------------------------------------------------------------------------
// heightfieldUtil.cuh: heightfieldComputePairs / heightfieldOutputPairs.
//
// Both take the y bounds as `PxU32` in the reference, so the float -> uint
// conversion happens at the call site (cvt.rzi.u32.f32, i.e. truncation).

uint pxgDefHeightfieldComputePairs(uint minColumn, uint maxColumn, uint minRow, uint maxRow,
    uint nbRows, uint nbCols, PxHeightFieldSample* samples, uint miny, uint maxy)
{
    uint nbPairs = 0u;

    const uint columnSpan = maxColumn - minColumn;

    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

    for (uint i = 0u; i < totalNumProcessed; ++i)
    {
        const uint index = i / 2u;
        const uint vertexIndex = (minRow + index / columnSpan) * nbCols + (minColumn + index % columnSpan);

        const float h0 = pxgHfGetHeight(vertexIndex, samples);
        const float h1 = pxgHfGetHeight(vertexIndex + 1u, samples);
        const float h2 = pxgHfGetHeight(vertexIndex + nbCols, samples);
        const float h3 = pxgHfGetHeight(vertexIndex + nbCols + 1u, samples);
        const bool con0 = maxy < h0 && maxy < h1 && maxy < h2 && maxy < h3;
        const bool con1 = miny > h0 && miny > h1 && miny > h2 && miny > h3;

        if (!(con0 || con1))
        {
            const PxHeightFieldSample sample = pxgHfGetSample(vertexIndex, samples);

            const bool isMaterial1 = (i & 1u) != 0u;
            const uint material = isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
            if (material != PXG_HF_MATERIAL_HOLE)
                nbPairs++;
        }
    }

    return nbPairs;
}

void pxgDefHeightfieldOutputPairs(uint minColumn, uint maxColumn, uint minRow, uint maxRow,
    uint nbRows, uint nbCols, PxHeightFieldSample* samples, uint miny, uint maxy, uint cmInd,
    uint elementInd, uint startOffset, uint size, uint4* stackPtr)
{
    uint writeIndex = startOffset;
    const uint columnSpan = maxColumn - minColumn;

    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

    for (uint i = 0u; i < totalNumProcessed && writeIndex < size; ++i)
    {
        uint triangleIdx = 0xffffffffu;

        const uint index = i / 2u;
        const uint vertexIndex = (minRow + index / columnSpan) * nbCols + (minColumn + index % columnSpan);

        const float h0 = pxgHfGetHeight(vertexIndex, samples);
        const float h1 = pxgHfGetHeight(vertexIndex + 1u, samples);
        const float h2 = pxgHfGetHeight(vertexIndex + nbCols, samples);
        const float h3 = pxgHfGetHeight(vertexIndex + nbCols + 1u, samples);
        const bool con0 = maxy < h0 && maxy < h1 && maxy < h2 && maxy < h3;
        const bool con1 = miny > h0 && miny > h1 && miny > h2 && miny > h3;

        if (!(con0 || con1))
        {
            const PxHeightFieldSample sample = pxgHfGetSample(vertexIndex, samples);

            const bool isMaterial1 = (i & 1u) != 0u;
            const uint material = isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
            if (material != PXG_HF_MATERIAL_HOLE)
            {
                triangleIdx = isMaterial1 ? ((vertexIndex << 1) + 1u) : (vertexIndex << 1);

                stackPtr[writeIndex] = uint4(cmInd, elementInd, triangleIdx, 0u);

                writeIndex++;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// bv32Traversal.cuh (deformable-local copy; see the file header).

PxgBounds3 pxgDefBoundsFattenFast(PxgBounds3 b, float distance)
{
    PxgBounds3 r;
    r.minimum = b.minimum - pxgVec3(distance, distance, distance);
    r.maximum = b.maximum + pxgVec3(distance, distance, distance);
    return r;
}

// PxBounds3(center - extents, center + extents)
PxgBounds3 pxgDefBoundsFromCenterExtents(PxgVec3 center, PxgVec3 extents)
{
    PxgBounds3 r;
    r.minimum = center - extents;
    r.maximum = center + extents;
    return r;
}

PxgTransform pxgDefTransformIdentity()
{
    PxgTransform t;
    t.q = pxgQuat(0.f, 0.f, 0.f, 1.f);
    t.p = pxgVec3(0.f, 0.f, 0.f);
    return t;
}

PxgMeshScale pxgDefMeshScaleIdentity()
{
    PxgMeshScale s;
    s.scale = pxgVec3(1.f, 1.f, 1.f);
    s.rotation = pxgQuat(0.f, 0.f, 0.f, 1.f);
    return s;
}

// computeTetBarycentric(a, b, c, d, point, barycentric, eps)
bool pxgDefComputeTetBarycentric(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 d, PxgVec3 point,
    out float4 barycentric, float eps)
{
    const float minEps = -eps;
    const float maxEps = 1.f + eps;
    const PxgVec3 ba = b - a;
    const PxgVec3 ca = c - a;
    const PxgVec3 da = d - a;
    const PxgVec3 pa = point - a;

    const float detBcd = pxgDot(ba, pxgCross(ca, da));
    const float detPcd = pxgDot(pa, pxgCross(ca, da));
    const float v = detPcd / detBcd;

    const float detBpd = pxgDot(ba, pxgCross(pa, da));
    const float w = detBpd / detBcd;

    const float detBcp = pxgDot(ba, pxgCross(ca, pa));
    const float x = detBcp / detBcd;

    const float u = 1.f - v - w - x;
    barycentric = float4(u, v, w, x);

    barycentric.x = clamp(barycentric.x, 0.0f, 1.0f);
    barycentric.y = clamp(barycentric.y, 0.0f, 1.0f);
    barycentric.z = clamp(barycentric.z, 0.0f, 1.0f);
    barycentric.w = clamp(barycentric.w, 0.0f, 1.0f);

    return (u >= minEps && u <= maxEps) && (v >= minEps && v <= maxEps) &&
        (w >= minEps && w <= maxEps) && (x >= minEps && x <= maxEps);
}

bool pxgDefComputeTetBarycentric4(PxgVec3* verts, PxgVec3 point, out float4 barycentric,
    float eps)
{
    return pxgDefComputeTetBarycentric(verts[0], verts[1], verts[2], verts[3], point,
        barycentric, eps);
}

// closestPtPointTriangle(p, a, b, c, s, t)
PxgVec3 pxgDefClosestPtPointTriangle(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    out float s, out float t)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    const PxgVec3 ap = p - a;

    const float d1 = pxgDot(ab, ap);
    const float d2 = pxgDot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
    {
        s = 0.0f;
        t = 0.0f;
        return a;
    }

    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
    {
        s = 1.0f;
        t = 0.0f;
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / (d1 - d3);
        s = v;
        t = 0.0f;
        return a + ab * v;
    }

    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
    {
        s = 0.0f;
        t = 1.0f;
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / (d2 - d6);
        s = 0.0f;
        t = w;
        return a + ac * w;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s = 1.0f - w;
        t = w;
        return b + (c - b) * w;
    }

    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    s = v;
    t = w;
    return a + ab * v + ac * w;
}

// Gu::closestPtPointTriangle2(p, a, b, c, ab, ac)
PxgVec3 pxgDefClosestPtPointTriangle2(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 ab,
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

float pxgDefDistancePointTriangleSquared(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c,
    out PxgVec3 closestP)
{
    const PxgVec3 ab = b - a;
    const PxgVec3 ac = c - a;
    closestP = pxgDefClosestPtPointTriangle2(p, a, b, c, ab, ac);
    return pxgMagnitudeSquared(p - closestP);
}

void pxgDefClosestPtPointEdge(PxgVec3 v0, PxgVec3 ev0, PxgVec3 ev1, out float w)
{
    const PxgVec3 r = ev1 - ev0;
    const float d2 = pxgDot(r, r);

    w = (d2 > 0.0f) ? clamp(pxgDot(r, v0 - ev0) / d2, 0.0f, 1.0f) : 0.5f;
}

bool pxgDefClosestPtLineLine(PxgVec3 e0v0, PxgVec3 e0v1, PxgVec3 e1v0, PxgVec3 e1v1, out float s,
    out float t, out float distSq)
{
    const PxgVec3 r0 = e0v1 - e0v0;
    const PxgVec3 r1 = e1v1 - e1v0;
    const PxgVec3 r = e0v0 - e1v0;

    const float a = pxgMagnitudeSquared(r0);
    const float e = pxgMagnitudeSquared(r1);

    if (a < 1.0e-18f || e < 1.0e-18f)
    {
        s = 0.0f;
        t = 0.0f;
        distSq = pxgMagnitudeSquared(r);
        return false;
    }

    const float b = pxgDot(r0, r1);
    const float c = pxgDot(r0, r);
    const float f = pxgDot(r1, r);
    const float denom = a * e - b * b;

    if (denom > 2.0e-4f * a * e)
    {
        const float invDenom = 1.0f / denom;
        s = (b * f - c * e) * invDenom;
        t = (a * f - b * c) * invDenom;
        const PxgVec3 pt0 = e0v0 + r0 * s;
        const PxgVec3 pt1 = e1v0 + r1 * t;
        distSq = pxgMagnitudeSquared(pt1 - pt0);
        return true;
    }

    bool foundInterior = false;
    float bestS = 0.0f;
    float bestT = 0.0f;
    float bestD2 = PXG_MAX_REAL;

    if (denom > 1.0e-6f * a * e)
    {
        const float invDenom = 1.0f / denom;
        const float sC = (b * f - c * e) * invDenom;
        const float tC = (a * f - b * c) * invDenom;
        if (sC > 1.0e-6f && sC < 1.0f - 1.0e-6f && tC > 1.0e-6f && tC < 1.0f - 1.0e-6f)
        {
            const PxgVec3 pt0 = e0v0 + r0 * sC;
            const PxgVec3 pt1 = e1v0 + r1 * tC;
            bestS = sC;
            bestT = tC;
            bestD2 = pxgMagnitudeSquared(pt1 - pt0);
            foundInterior = true;
        }
    }

    const float t0 = f / e;
    const float t1 = pxgDot(e0v1 - e1v0, r1) / e;
    const float tLo = max(0.0f, min(t0, t1));
    const float tHi = min(1.0f, max(t0, t1));
    if (tHi > tLo + 1.0e-4f)
    {
        const float span = tHi - tLo;
        const float samples[5] = { tLo + 0.02f * span, tLo + 0.25f * span, 0.5f * (tLo + tHi), tLo + 0.75f * span, tHi - 0.02f * span };
        for (uint k = 0u; k < 5u; ++k)
        {
            const float tS = samples[k];
            const PxgVec3 pt1 = e1v0 + r1 * tS;
            const float sS = clamp(pxgDot(pt1 - e0v0, r0) / a, 0.0f, 1.0f);
            if (sS > 1.0e-6f && sS < 1.0f - 1.0e-6f && tS > 1.0e-6f && tS < 1.0f - 1.0e-6f)
            {
                const PxgVec3 pt0 = e0v0 + r0 * sS;
                const float d2S = pxgMagnitudeSquared(pt1 - pt0);
                if (d2S < bestD2)
                {
                    bestD2 = d2S;
                    bestS = sS;
                    bestT = tS;
                    foundInterior = true;
                }
            }
        }
    }

    if (foundInterior)
    {
        s = bestS;
        t = bestT;
        distSq = bestD2;
        return true;
    }

    t = clamp(t0, 0.0f, 1.0f);
    s = 0.0f;
    const PxgVec3 pt0 = e0v0;
    const PxgVec3 pt1 = e1v0 + r1 * t;
    distSq = pxgMagnitudeSquared(pt1 - pt0);
    return false;
}

bool pxgDefClosestPtEdgeEdge(PxgVec3 e0v0, PxgVec3 e0v1, PxgVec3 e1v0, PxgVec3 e1v1, out float s,
    out float t, out float distSq)
{
    if (!pxgDefClosestPtLineLine(e0v0, e0v1, e1v0, e1v1, s, t, distSq))
        return false;

    if (s < 0.0f || s > 1.0f || t < 0.0f || t > 1.0f)
    {
        float w[4];
        pxgDefClosestPtPointEdge(e0v0, e1v0, e1v1, w[0]);
        pxgDefClosestPtPointEdge(e0v1, e1v0, e1v1, w[1]);
        pxgDefClosestPtPointEdge(e1v0, e0v0, e0v1, w[2]);
        pxgDefClosestPtPointEdge(e1v1, e0v0, e0v1, w[3]);

        const float candidates[4][2] = { { 0.0f, w[0] }, { 1.0f, w[1] }, { w[2], 0.0f },
            { w[3], 1.0f } };

        int minIndex = 0;
        distSq = PXG_MAX_REAL;

        for (int i = 0; i < 4; ++i)
        {
            const float sC = candidates[i][0];
            const float tC = candidates[i][1];
            const PxgVec3 p0 = e0v0 * (1.0f - sC) + e0v1 * sC;
            const PxgVec3 p1 = e1v0 * (1.0f - tC) + e1v1 * tC;
            const float d2 = pxgMagnitudeSquared(p0 - p1);
            minIndex = (d2 < distSq) ? i : minIndex;
            distSq = min(d2, distSq);
        }

        s = candidates[minIndex][0];
        t = candidates[minIndex][1];
    }

    return true;
}

bool pxgDefIsType0EdgeActive(uint edgeAuthorship, uint localEdgeIndex)
{
    return (edgeAuthorship & (1u << (PXG_EDGE_TYPE0_EDGE_BASE_POS + localEdgeIndex))) != 0u;
}

bool pxgDefIsType1EdgeActive(uint edgeAuthorship, uint localEdgeIndex)
{
    return (edgeAuthorship & (1u << (PXG_EDGE_TYPE1_EDGE_BASE_POS + localEdgeIndex))) != 0u;
}

bool pxgDefIsType0VertexActive(uint edgeAuthorship, uint localVertexIndex)
{
    return (edgeAuthorship & (1u << (PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS + localVertexIndex))) != 0u;
}

bool pxgDefIsType1VertexActive(uint edgeAuthorship, uint localVertexIndex)
{
    return (edgeAuthorship & (1u << (PXG_EDGE_TYPE1_VERTEX0_ACTIVE_POS + localVertexIndex))) != 0u;
}

// ---------------------------------------------------------------------------
// bv32Traversal.cuh (deformable-local copy; see the file header).

void pxgDefPushOntoStackFullWarp(bool threadPushesElement, uint* atomicCounter,
    uint4* stackPtr, uint stackSize, uint4 stackItemToPush)
{
    const uint idxInWarp = WaveGetLaneIndex();

    const uint resultWarp = pxgBallot(threadPushesElement);
    const uint offset = pxgWarpScanExclusiveMask(resultWarp, idxInWarp);
    const uint validCount = countbits(resultWarp);

    uint startIndex = 0xffffffffu - 32u;
    if (idxInWarp == 0u && validCount > 0u)
        startIndex = pxgAtomicAddU32(atomicCounter, validCount);

    const uint stackIndex = pxgShfl(startIndex, 0u) + offset;

    if (threadPushesElement && (stackIndex < stackSize))
        stackPtr[stackIndex] = stackItemToPush;
}

#if PXG_WGSL
void pxgDefPushOntoStackFullWarpWgsl(bool threadPushesElement, uint atomicCounter,
    uint stackPtr, uint stackSize, uint4 stackItemToPush)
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
#endif

interface PxgDefBv32Traverser
{
    [mutating] void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp);
    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx);
};

void pxgDefBv32TreeTraversal<T : PxgDefBv32Traverser>(PxgBV32DataPacked* bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    const uint idxInWarp = WaveGetLaneIndex();

    if (idxInWarp == 0u)
        pxgDefBv32WarpActive[warpId] = active ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    uint currentNodeIndex = 0u;
    uint nbStack = 0u;
    bool haveNode = active;

    for (;;)
    {
        uint anyActive = 0u;
        for (uint w = 0u; w < numWarps; ++w)
            anyActive |= pxgDefBv32WarpActive[w];

        if (anyActive == 0u)
            break;

        if (pxgDefBv32WarpActive[warpId] != 0u)
        {
            const PxgBV32DataPacked node = bv32PackedNodes[currentNodeIndex >> 6];

            bool pushed = false;
            uint pushLane = 0u;
            uint pushedValue = 0u;

            if ((currentNodeIndex & 1u) != 0u)
            {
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
                    pxgDefBv32NodeStack[stackBase + nbStack + offset] = int(currentIndex);

                nbStack += validCount;

                pushed = validCount > 0u;
                pushLane = uint(firstbithigh(resultWarp));
                pushedValue = currentIndex;
            }

            const uint shuffled = pxgShfl(pushedValue, pushLane);
            const uint stacked = uint(pxgDefBv32NodeStack[stackBase + (nbStack > 0u ? nbStack - 1u : 0u)]);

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
                pxgDefBv32WarpActive[warpId] = 0u;
        }

        GroupMemoryBarrierWithGroupSync();
    }
}

#if PXG_WGSL
// WGSL specialisation of the softbody box traversal. The generic interface
// cannot carry arena offsets, so the traverser's two methods are inlined.
void pxgDefSoftbodyBoxTraversalWgsl(uint bv32PackedNodes, uint stackBase, uint warpId, uint numWarps,
    bool active, PxgBounds3 mBox, uint cmIdx, uint queryIndex, uint stackSize, uint stackPtr,
    uint midphasePairs, uint meshVerts, uint meshVertsIndices)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();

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
                const uint4 tetIdx = pxgArenaLdUint4(meshVertsIndices + primitiveIdx * 16u);

                const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx.x * 16u));
                const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx.y * 16u));
                const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx.z * 16u));
                const PxgVec3 worldV3 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + tetIdx.w * 16u));

                if (pxgIsValidTet(worldV0, worldV1, worldV2, worldV3))
                {
                    intersect = pxgDefBoundsIntersect(
                        pxgDefTetBoundingBox(worldV0, worldV1, worldV2, worldV3), mBox);
                }
            }

            pxgDefPushOntoStackFullWarpWgsl(intersect, midphasePairs, stackPtr, stackSize,
                uint4(cmIdx, queryIndex, primitiveIdx, 0u));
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

            bool intersect = false;
            if (hasBox)
            {
                PxgBounds3 b;
                b.minimum = mn;
                b.maximum = mx;
                intersect = pxgDefBoundsIntersect(mBox, b);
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

// WGSL specialisation of the cloth-particle traversal (triangle primitives).
void pxgDefClothParticleTraversalWgsl(uint bv32PackedNodes, uint stackBase, uint warpId, uint numWarps,
    bool active, PxgBounds3 mBox, uint cmIdx, uint globalParticleIndex, uint stackSize, uint stackPtr,
    uint midphasePairs, uint meshVerts, uint meshVertsIndices)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();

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
                const uint4 triIdx = pxgArenaLdUint4(meshVertsIndices + primitiveIdx * 16u);

                const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.x * 16u));
                const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.y * 16u));
                const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.z * 16u));

                intersect = pxgDefBoundsIntersect(pxgDefTriBoundingBox(worldV0, worldV1, worldV2), mBox);
            }

            pxgDefPushOntoStackFullWarpWgsl(intersect, midphasePairs, stackPtr, stackSize,
                uint4(cmIdx, globalParticleIndex, primitiveIdx, 0u));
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

            bool intersect = false;
            if (hasBox)
            {
                PxgBounds3 b;
                b.minimum = mn;
                b.maximum = mx;
                intersect = pxgDefBoundsIntersect(mBox, b);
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
#endif

// ---------------------------------------------------------------------------
// femClothMidPhase.cu: cloth_midphaseGenerateVertexPairsLaunch
//
// Point-vs-AABB, no tree traversal.

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_midphaseGenerateVertexPairsLaunch(
    uint numWorkItems,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    uint4* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    if (cmIdx < numWorkItems)
    {
        PxgShape clothShape;
        PxgShape rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMCloth femCloth = femClothes[femClothId];

        float4* meshVerts = femCloth.mPosition_InvMass;
        const uint nbVerts = femCloth.mNbVerts;

        PxgBounds3 aabb;
        pxgBoundsReadWarp(aabb, bounds + rigidCacheRef);
        const float contactDist = contactDistance[clothCacheRef] + contactDistance[rigidCacheRef];

        const float tolerance = contactDist * contactDist;

        const uint idx = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE +
            groupId.x * groupDim.x * groupDim.y;

        for (uint i = 0u; i < nbVerts; i += groupDim.x * groupDim.y * gridBlocks)
        {
            const uint id = idx + i;

            bool hasHit = false;
            if (id < nbVerts)
            {
                const float4 vertex = meshVerts[id];
                const PxgVec3 v = pxgVec3(vertex.x, vertex.y, vertex.z);

                const PxgVec3 closest = pxgDefBoundsClosestPoint(aabb, v);

                hasHit = pxgMagnitudeSquared(closest - v) <= tolerance;
            }

            const uint hitMask = pxgBallot(hasHit);

            if (hitMask != 0u)
            {
                uint prevStackShift = 0xffffffffu;
                const uint validCount = countbits(hitMask);
                if (groupThreadId.x == 0u && validCount > 0u)
                    prevStackShift = pxgAtomicAddU32(midphasePairsNum, validCount);

                prevStackShift = pxgShfl(prevStackShift, 0u);

                if (hasHit)
                {
                    const uint offset = pxgWarpScanExclusiveMask(hitMask, groupThreadId.x);
                    stackPtr[prevStackShift + offset] = uint4(cmIdx, id, 0u, 0u);
                }
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// femClothMidPhase.cu: cloth_psMidphaseGeneratePairsLaunch / cloth_midphaseVertexMeshLaunch
//
// `ClothParticleTreeTraverser`: a query sphere against the cloth triangle tree.

struct PxgDefClothParticleTreeTraverser : PxgDefBv32Traverser
{
    PxgVec3 sphereCenter;
    float radius;
    PxgBounds3 mBox;
    uint globalParticleIndex;
    uint numParticles;
    uint cmIdx;
    uint stackSize;
    uint4* stackPtr;
    uint* midphasePairs;
    bool isMesh;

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

            intersect = pxgDefBoundsIntersect(pxgDefTriBoundingBox(worldV0, worldV1, worldV2), mBox);
        }

        pxgDefPushOntoStackFullWarp(intersect, midphasePairs, stackPtr, stackSize,
            uint4(cmIdx, globalParticleIndex, primitiveIndex, 0u));
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgDefBoundsIntersect(mBox, b);
        }
        return false;
    }
};

#if !PXG_WGSL
void pxgDefClothVertexMeshCore(uint numWorkItems, PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgBounds3* bounds, float* contactDistance,
    PxgShape* gpuShapes, PxgFEMCloth* femClothes, uint8_t* stackPtr, uint* midphasePairsNum,
    uint stackSize, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint warpIdx = groupThreadId.y;
    const uint cmIdx = groupId.y;

    const bool active = cmIdx < numWorkItems;

    PxgDefClothParticleTreeTraverser t;
    t.sphereCenter = pxgVec3(0.f, 0.f, 0.f);
    t.radius = 0.f;
    t.mBox = pxgDefBoundsEmpty();
    t.globalParticleIndex = 0u;
    t.numParticles = 0u;
    t.cmIdx = cmIdx;
    t.stackSize = stackSize;
    t.stackPtr = (uint4*)stackPtr;
    t.midphasePairs = midphasePairsNum;
    t.isMesh = true;
    t.meshVerts = (float4*)0;
    t.meshVertsIndices = (uint4*)0;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)0;

    float4* positions = (float4*)0;
    uint numVerts = 0u;
    PxgTransform trimeshToWorld = pxgDefTransformIdentity();
    PxgMeshScale trimeshScale = pxgDefMeshScaleIdentity();
    float cDistance = 0.f;

    if (active)
    {
        PxgContactManagerInput npWorkItem;
        pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

        PxgShape shape0;
        PxgShape shape1;
        pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);
        pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

        PxgShape trimeshShape;
        PxgShape clothShape;
        uint trimeshCacheRef;
        uint clothCacheRef;

        if (shape0.particleOrSoftbodyId != 0xffffffffu)
        {
            trimeshShape = shape1;
            trimeshCacheRef = npWorkItem.transformCacheRef1;
            clothShape = shape0;
            clothCacheRef = npWorkItem.transformCacheRef0;
        }
        else
        {
            trimeshShape = shape0;
            trimeshCacheRef = npWorkItem.transformCacheRef0;
            clothShape = shape1;
            clothCacheRef = npWorkItem.transformCacheRef1;
        }

        const uint clothId = clothShape.particleOrSoftbodyId;
        const PxgFEMCloth cloth = femClothes[clothId];

        PxsCachedTransform trimeshTransformCache;
        pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

        uint8_t* triGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;
        float4* trimeshVerts;
        uint4* trimeshTriIndices;
        pxgReadTriangleMesh2(triGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);

        t.meshVerts = trimeshVerts;
        t.meshVertsIndices = trimeshTriIndices;

        trimeshToWorld = trimeshTransformCache.transform;
        trimeshScale = trimeshShape.scale;

        cDistance = contactDistance[clothCacheRef] + contactDistance[trimeshCacheRef];

        numVerts = cloth.mNbVerts;
        positions = cloth.mPosition_InvMass;
    }

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;
    const uint NbWarps = groupDim.y * gridBlocks;
    // Block-uniform trip count: `pxgDefBv32TreeTraversal` needs every warp in
    // the block to reach the same barriers, so warps with no particle in this
    // round still call it (with `active == false`).
    const uint numIterations = (numVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint particleIndex = globalWarpIdx + it * NbWarps;
        const bool iterActive = active && (particleIndex < numVerts);

        const float4 pos = iterActive ? positions[particleIndex] : float4(0.f, 0.f, 0.f, 0.f);

        const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

        const PxgVec3 localParticlePos = pxgShape2Vertex(
            pxgTransformInvPoint(trimeshToWorld, particlePos), trimeshScale.scale,
            trimeshScale.rotation);

        t.sphereCenter = localParticlePos;
        t.radius = cDistance;
        t.mBox = pxgDefBoundsFromCenterExtents(localParticlePos,
            pxgVec3(cDistance, cDistance, cDistance));
        t.globalParticleIndex = particleIndex;
        t.numParticles = numVerts;

        pxgDefBv32TreeTraversal<PxgDefClothParticleTreeTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, iterActive, t);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_midphaseVertexMeshLaunch(
    uint numWorkItems,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgDefClothVertexMeshCore(numWorkItems, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, femClothes, stackPtr, midphasePairsNum, stackSizeBytes / 16u, groupThreadId,
        groupId, groupDim, gridBlocks);
}
#endif

// ---------------------------------------------------------------------------
// softbodyMidPhase.cu: sb_clothVertMidphaseGeneratePairsLaunch
//
// `SoftbodyBoxTraverser`: a query box against the softbody tetrahedron tree.

struct PxgDefSoftbodyBoxTraverser : PxgDefBv32Traverser
{
    PxgBounds3 mBox;
    uint queryIndex;
    uint cmIdx;
    uint stackSize;
    uint4* stackPtr;
    uint* midphasePairs;

    float4* meshVerts;
    uint4* meshVertsIndices;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        bool intersect = false;
        if (primitiveIndex != 0xffffffffu)
        {
            const uint4 tetIdx = meshVertsIndices[primitiveIndex];

            const PxgVec3 worldV0 = pxgFloat4ToVec3(meshVerts[tetIdx.x]);
            const PxgVec3 worldV1 = pxgFloat4ToVec3(meshVerts[tetIdx.y]);
            const PxgVec3 worldV2 = pxgFloat4ToVec3(meshVerts[tetIdx.z]);
            const PxgVec3 worldV3 = pxgFloat4ToVec3(meshVerts[tetIdx.w]);

            if (pxgIsValidTet(worldV0, worldV1, worldV2, worldV3))
            {
                intersect = pxgDefBoundsIntersect(
                    pxgDefTetBoundingBox(worldV0, worldV1, worldV2, worldV3), mBox);
            }
        }

        pxgDefPushOntoStackFullWarp(intersect, midphasePairs, stackPtr, stackSize,
            uint4(cmIdx, queryIndex, primitiveIndex, 0u));
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            PxgBounds3 b;
            b.minimum = mn;
            b.maximum = mx;
            return pxgDefBoundsIntersect(mBox, b);
        }
        return false;
    }
};

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_clothVertMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgSoftBody* softbodies,
    PxgFEMCloth* clothes,
    uint stackSizeBytes,
    float nbCollisionPairUpdatesPerTimestep,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint warpIdx = groupThreadId.y;

    PxgDefSoftbodyBoxTraverser t;
    t.mBox = pxgDefBoundsEmpty();
    t.queryIndex = 0u;
    t.cmIdx = cmIdx;
    t.stackSize = stackSizeBytes / 16u;
    t.stackPtr = (uint4*)stackPtr;
    t.midphasePairs = midphasePairsNum;
    t.meshVerts = (float4*)0;
    t.meshVertsIndices = (uint4*)0;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)0;

    bool active = true;
    float4* positions = (float4*)0;
    uint nbVerts = 0u;
    float cDistance = 0.f;

    {
        PxgShape softbodyShape;
        PxgShape clothShape;
        uint softbodyCacheRef;
        uint clothCacheRef;
        pxgLoadShapePairWarp(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs,
            cmIdx, gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

        const PxgSoftBody softbody = softbodies[softbodyShape.particleOrSoftbodyId];
        const PxgFEMCloth cloth = clothes[clothShape.particleOrSoftbodyId];

        uint8_t* tetmeshGeomPtr = (uint8_t*)softbody.mTetMeshData;
        tetmeshGeomPtr = tetmeshGeomPtr + 16u;

        t.meshVerts = softbody.mPosition_InvMass;
        t.meshVertsIndices = softbody.mTetIndices;

        bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

        // If the cloth collision pair is updated more than once per time step,
        // early-out the influence of the extended cloth bounding box in broad
        // phase.
        if (nbCollisionPairUpdatesPerTimestep > 1.f)
        {
            PxgBounds3 clothBB;
            PxgBounds3 softbodyBB;
            pxgBoundsReadWarp(clothBB, bounds + clothCacheRef);
            pxgBoundsReadWarp(softbodyBB, bounds + softbodyCacheRef);

            clothBB.minimum = clothBB.minimum + pxgVec3(contactDistance[clothCacheRef],
                contactDistance[clothCacheRef], contactDistance[clothCacheRef]) *
                (nbCollisionPairUpdatesPerTimestep - 1.f);
            clothBB.maximum = clothBB.maximum - pxgVec3(contactDistance[clothCacheRef],
                contactDistance[clothCacheRef], contactDistance[clothCacheRef]) *
                (nbCollisionPairUpdatesPerTimestep - 1.f);

            if (!pxgDefBoundsIntersect(clothBB, softbodyBB))
                active = false;
        }

        cDistance = contactDistance[softbodyCacheRef] + contactDistance[clothCacheRef];

        nbVerts = cloth.mNbVerts;
        positions = cloth.mPosition_InvMass;
    }

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;
    const uint NbWarps = groupDim.y * gridBlocks;
    // Block-uniform trip count; see pxgDefClothVertexMeshCore.
    const uint numIterations = (nbVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint i = globalWarpIdx + it * NbWarps;
        const bool iterActive = active && (i < nbVerts);

        const float4 tPos = iterActive ? positions[i] : float4(0.f, 0.f, 0.f, 0.f);
        const PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);

        t.mBox = pxgDefBoundsFromCenterExtents(pos, pxgVec3(cDistance, cDistance, cDistance));
        t.queryIndex = i;

        pxgDefBv32TreeTraversal<PxgDefSoftbodyBoxTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y,
            iterActive, t);
    }
}
#endif

// ---------------------------------------------------------------------------
// femClothHFMidPhase.cu
//
// Both kernels run 64 warps (2048 threads) per contact manager, so the
// per-CM work index is derived from the block/warp index rather than the
// group id.

static const uint PXG_DEF_HF_NB_WARPS_PER_CM = 64u;
static const uint PXG_DEF_HF_NB_THREADS_PER_CM = 64u * PXG_WARP_SIZE;
// PxgSoftBodyKernelGridDim::SB_SBMIDPHASE
static const uint PXG_DEF_SB_SBMIDPHASE_GRID = 1024u;

void pxgDefHeightfieldMidphaseCore(PxgTransform heightfieldTransform,
    PxgShape heightfieldShape, uint cmIdx, PxgBounds3 primBound, uint primIdx,
    bool primActive, uint4* tStackPtr, uint* midphasePairsNum, uint stackSize,
    uint3 groupThreadId)
{
    uint nbPairs = 0u;
    PxgBounds3 localBound = pxgDefBoundsSetEmpty();
    uint nbRows = 0u;
    uint nbCols = 0u;
    PxHeightFieldSample* samples = (PxHeightFieldSample*)0;
    uint minRow = 0u;
    uint maxRow = 0u;
    uint minColumn = 0u;
    uint maxColumn = 0u;

    if (primActive)
    {
        const float oneOverHeightScale = 1.f / heightfieldShape.scale.scale.y;
        const float oneOverRowScale = 1.f / abs(heightfieldShape.scale.scale.x);
        const float oneOverlColScale = 1.f / abs(heightfieldShape.scale.scale.z);

        localBound = pxgDefBoundsTransformFast(pxgDefTransformGetInverse(heightfieldTransform),
            primBound);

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

        uint* heightfieldData = (uint*)heightfieldShape.hullOrMeshPtr;
        nbRows = heightfieldData[0];
        nbCols = heightfieldData[1];
        samples = (PxHeightFieldSample*)(&heightfieldData[2]);

        if (!(localBound.minimum.x > float(nbRows - 1u)) || (localBound.minimum.z > float(nbCols - 1u))
            || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f))
        {
            minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
            maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
            minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
            maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

            if ((2u * (maxColumn - minColumn) * (maxRow - minRow)) > 0u)
            {
                nbPairs = pxgDefHeightfieldComputePairs(minColumn, maxColumn, minRow, maxRow, nbRows,
                    nbCols, samples, uint(localBound.minimum.y), uint(localBound.maximum.y));
            }
        }
    }

    const uint pairOffset = pxgWarpScanAdd(nbPairs) - nbPairs;

    uint validCount = 0u;
    if (groupThreadId.x == (PXG_WARP_SIZE - 1u))
        validCount = pairOffset + nbPairs;
    validCount = pxgShfl(validCount, PXG_WARP_SIZE - 1u);

    uint startIndex = 0xffffffffu;
    if (groupThreadId.x == 0u && validCount > 0u)
        startIndex = pxgAtomicAddU32(midphasePairsNum, validCount);

    startIndex = pxgShfl(startIndex, 0u);

    if (nbPairs != 0u && startIndex != 0xffffffffu)
    {
        pxgDefHeightfieldOutputPairs(minColumn, maxColumn, minRow, maxRow, nbRows, nbCols, samples,
            uint(localBound.minimum.y), uint(localBound.maximum.y), cmIdx, primIdx,
            startIndex + pairOffset, stackSize, tStackPtr);
    }
}

void pxgDefClothHeightfieldMidphaseCore(PxgTransform heightfieldTransform,
    PxgShape heightfieldShape, uint cmIdx, PxgBounds3 triangleBound, uint triangleIdx,
    uint numTriangles, uint8_t* stackPtr, uint* midphasePairsNum, uint stackSize,
    uint3 groupThreadId)
{
    pxgDefHeightfieldMidphaseCore(heightfieldTransform, heightfieldShape, cmIdx, triangleBound,
        triangleIdx, triangleIdx < numTriangles, (uint4*)stackPtr, midphasePairsNum, stackSize,
        groupThreadId);
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_heightfieldMidphaseGeneratePairsLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;

    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;

    const uint warpIndex = groupThreadId.y;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            PxgShape clothShape;
            PxgShape heightfieldShape;
            uint clothCacheRef;
            uint heightfieldCacheRef;
            pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
                gpuShapes, clothShape, clothCacheRef, heightfieldShape, heightfieldCacheRef);

            PxsCachedTransform heightfieldTransformCache;
            pxgCachedTransformReadWarp(heightfieldTransformCache, transformCache + heightfieldCacheRef);

            const PxgFEMCloth cloth = clothes[clothShape.particleOrSoftbodyId];

            const float contactDist = contactDistance[clothCacheRef] + contactDistance[heightfieldCacheRef];

            const uint nbTriangles = cloth.mNbTriangles;

            const uint nbIter = (nbTriangles + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            uint4* triVertIndices = cloth.mTriangleVertexIndices;

            float4* positions = cloth.mPosition_InvMass;

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex = (workIndex * PXG_WARP_SIZE + groupThreadId.x) %
                    nbThreadsPerCm;

                const uint triangleIdx = wrappedThreadIndex + nbThreadsPerCm * j;

                PxgBounds3 triangleBound = pxgDefBoundsSetEmpty();

                if (triangleIdx < nbTriangles)
                {
                    const uint4 vertIdx = triVertIndices[triangleIdx];
                    const PxgVec3 worldV0 = pxgFloat4ToVec3(positions[vertIdx.x]);
                    const PxgVec3 worldV1 = pxgFloat4ToVec3(positions[vertIdx.y]);
                    const PxgVec3 worldV2 = pxgFloat4ToVec3(positions[vertIdx.z]);

                    triangleBound = pxgDefTriBoundingBox(worldV0, worldV1, worldV2);

                    triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);
                }

                pxgDefClothHeightfieldMidphaseCore(heightfieldTransformCache.transform,
                    heightfieldShape, cmIdx, triangleBound, triangleIdx, nbTriangles, stackPtr,
                    midphasePairsNum, stackSizeBytes / 16u, groupThreadId);
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_heightfieldMidphaseGeneratePairsLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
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
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;
    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;
    const uint warpIndex = groupThreadId.y;
    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    uint4* tStackPtr = (uint4*)stackPtr;
    const uint stackSize = stackSizeBytes / 16u;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            PxgShape softbodyShape;
            PxgShape heightfieldShape;
            uint softbodyCacheRef;
            uint heightfieldCacheRef;
            pxgDefLoadShapePair(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs,
                cmIdx, gpuShapes, softbodyShape, softbodyCacheRef, heightfieldShape,
                heightfieldCacheRef);

            PxsCachedTransform heightfieldTransformCache;
            pxgCachedTransformReadWarp(heightfieldTransformCache, transformCache + heightfieldCacheRef);

            const PxgSoftBody softbody = softbodies[softbodyShape.particleOrSoftbodyId];
            const float contactDist = contactDistance[softbodyCacheRef] +
                contactDistance[heightfieldCacheRef];

            uint4* tetIndices = softbody.mTetIndices;
            float4* tetVerts = softbody.mPosition_InvMass;
            uint8_t* surfaceHint = softbody.mTetMeshSurfaceHint;
            const uint nbTets = softbody.mNumTets;

            const uint nbIter = (nbTets + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex = (workIndex * PXG_WARP_SIZE + groupThreadId.x) %
                    nbThreadsPerCm;
                const uint tetrahedronIdx = wrappedThreadIndex + nbThreadsPerCm * j;

                PxgBounds3 tetBound = pxgDefBoundsSetEmpty();
                bool primActive = false;
                if (tetrahedronIdx < nbTets)
                {
                    if (surfaceHint[tetrahedronIdx] != 0u)
                    {
                        const uint4 tetIdx = tetIndices[tetrahedronIdx];
                        tetBound = pxgDefBoundsInclude(tetBound, pxgFloat4ToVec3(tetVerts[tetIdx.x]));
                        tetBound = pxgDefBoundsInclude(tetBound, pxgFloat4ToVec3(tetVerts[tetIdx.y]));
                        tetBound = pxgDefBoundsInclude(tetBound, pxgFloat4ToVec3(tetVerts[tetIdx.z]));
                        tetBound = pxgDefBoundsInclude(tetBound, pxgFloat4ToVec3(tetVerts[tetIdx.w]));
                        tetBound = pxgDefBoundsFattenFast(tetBound, contactDist);
                        primActive = true;
                    }
                }

                pxgDefHeightfieldMidphaseCore(heightfieldTransformCache.transform,
                    heightfieldShape, cmIdx, tetBound, tetrahedronIdx, primActive, tStackPtr,
                    midphasePairsNum, stackSize, groupThreadId);
            }
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_midphaseVertexHeightfieldLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* clothes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;

    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;

    const uint warpIndex = groupThreadId.y;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            PxgShape clothShape;
            PxgShape heightfieldShape;
            uint clothCacheRef;
            uint heightfieldCacheRef;
            pxgDefLoadShapePair(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs, cmIdx,
                gpuShapes, clothShape, clothCacheRef, heightfieldShape, heightfieldCacheRef);

            PxsCachedTransform heightfieldTransformCache;
            pxgCachedTransformReadWarp(heightfieldTransformCache, transformCache + heightfieldCacheRef);

            const PxgFEMCloth cloth = clothes[clothShape.particleOrSoftbodyId];

            const float contactDist = contactDistance[clothCacheRef] + contactDistance[heightfieldCacheRef];

            float4* positions = cloth.mPosition_InvMass;

            const uint nbVerts = cloth.mNbVerts;

            const uint nbIter = (nbVerts + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            const PxgVec3 radiusV = pxgVec3(contactDist, contactDist, contactDist);

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex = (workIndex * PXG_WARP_SIZE + groupThreadId.x) %
                    nbThreadsPerCm;

                const uint vertIndex = wrappedThreadIndex + nbThreadsPerCm * j;

                const float4 pos = positions[vertIndex];

                const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

                PxgBounds3 triangleBound = pxgDefBoundsSetEmpty();

                triangleBound.minimum = particlePos - radiusV;
                triangleBound.maximum = particlePos + radiusV;

                pxgDefClothHeightfieldMidphaseCore(heightfieldTransformCache.transform,
                    heightfieldShape, cmIdx, triangleBound, vertIndex, nbVerts, stackPtr,
                    midphasePairsNum, stackSizeBytes / 16u, groupThreadId);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// femClothClothMidPhase.cu
//
// `TriangleLeafBoundMinMaxTraverser`: one cloth triangle against the other
// cloth's triangle tree. The traversal result is then reduced to at most
// `MaxNumPairs` best separations per warp.

struct PxgDefTriangleLeafBoundMinMaxTraverser : PxgDefBv32Traverser
{
    PxgVec3 tMin;
    PxgVec3 tMax;
    float mContactDistance;
    float mBestDistance;
    uint triangleIndex;
    bool mIsMesh;
    uint mId0;
    uint mId1;
    PxgNonRigidFilterPair* mFilterPairs;
    uint mNumFilterPairs;
    uint mPrimIndex;

    PxgDefTriangle mTriangle;
    float4* meshVerts;
    uint4* meshVertsIndices;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex != 0xffffffffu)
        {
            const uint4 triIdx = meshVertsIndices[primitiveIndex];

            const PxgVec3 v0InVertexSpace = pxgFloat4ToVec3(meshVerts[triIdx.x]);
            const PxgVec3 v1InVertexSpace = pxgFloat4ToVec3(meshVerts[triIdx.y]);
            const PxgVec3 v2InVertexSpace = pxgFloat4ToVec3(meshVerts[triIdx.z]);

            PxgDefTriangle triangle1;
            triangle1.verts[0] = v0InVertexSpace;
            triangle1.verts[1] = v1InVertexSpace;
            triangle1.verts[2] = v2InVertexSpace;
            triangle1.triPlane = pxgDefPlaneFromPoints(v0InVertexSpace, v1InVertexSpace,
                v2InVertexSpace);

            float separation;

            if (mIsMesh)
            {
                // Get rid of the double-sided triangle.
                if (pxgDefPlaneDistance(triangle1.triPlane, mTriangle.centroid) >= 0.f)
                {
                    separation = pxgDefSatIntersect(mTriangle, triangle1,
                        min(mBestDistance, mContactDistance));

                    if (separation < mBestDistance)
                    {
                        mBestDistance = separation;
                        mPrimIndex = primitiveIndex;
                    }
                }
            }
            else
            {
                const uint clothMask0 = pxgDefEncodeClothIndex(mId0, triangleIndex);
                const uint clothMask1 = pxgDefEncodeClothIndex(mId1, primitiveIndex);
                const uint clothFullMask0 = pxgDefEncodeClothIndex(mId0,
                    PXG_DEF_MAX_NB_DEFORMABLE_SURFACE_TRI);
                if (!pxgDefFindNonRigid(mFilterPairs, mNumFilterPairs,
                        min(clothFullMask0, clothMask1), max(clothFullMask0, clothMask1)) &&
                    !pxgDefFindNonRigid(mFilterPairs, mNumFilterPairs,
                        min(clothMask0, clothMask1), max(clothMask0, clothMask1)))
                {
                    separation = pxgDefSatIntersect(mTriangle, triangle1,
                        min(mBestDistance, mContactDistance));

                    if (separation < mBestDistance)
                    {
                        mBestDistance = separation;
                        mPrimIndex = primitiveIndex;
                    }
                }
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            return !(mn.x > tMax.x || tMin.x > mx.x || mn.y > tMax.y || tMin.y > mx.y ||
                mn.z > tMax.z || tMin.z > mx.z);
        }
        return false;
    }
};

// Shared tail: reduce the traverser's per-lane best separation to at most
// `MaxNumPairs` stack entries.
void pxgDefWriteClothMidphasePairs(inout PxgDefTriangleLeafBoundMinMaxTraverser op,
    uint cmIdx, uint triangleIdx, float contactDist, uint stackSize, uint4* tStackPtr,
    uint* midphasePairsNum, uint3 groupThreadId)
{
    const uint MaxNumPairs = 4u;

    const uint mask = pxgBallot(op.mBestDistance < contactDist);

    const uint count = min(countbits(mask), MaxNumPairs);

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
                        tStackPtr[index + i] = uint4(cmIdx, triangleIdx, op.mPrimIndex, 0u);
                    op.mBestDistance = PXG_MAX_REAL;
                }
            }
        }
    }
}

#if !PXG_WGSL
void pxgDefFemClothTriMeshMidphaseCore(PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgShape* gpuShapes, float* contactDistance,
    PxgFEMCloth* femClothes, uint stackSizeBytes, uint8_t* stackPtr, uint* midphasePairsNum,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

    PxgShape shape0;
    PxgShape shape1;
    pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);
    pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

    PxgShape trimeshShape;
    PxgShape clothShape;
    uint trimeshCacheRef;
    uint clothCacheRef;

    if (shape0.particleOrSoftbodyId != 0xffffffffu)
    {
        trimeshShape = shape1;
        trimeshCacheRef = npWorkItem.transformCacheRef1;
        clothShape = shape0;
        clothCacheRef = npWorkItem.transformCacheRef0;
    }
    else
    {
        trimeshShape = shape0;
        trimeshCacheRef = npWorkItem.transformCacheRef0;
        clothShape = shape1;
        clothCacheRef = npWorkItem.transformCacheRef1;
    }

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = femClothes[clothId];

    PxsCachedTransform trimeshTransformCache;
    pxgCachedTransformReadWarp(trimeshTransformCache, transformCache + trimeshCacheRef);

    uint8_t* triGeomPtr = (uint8_t*)trimeshShape.hullOrMeshPtr;
    PxgBV32DataPacked* bv32PackedNodes;
    float4* meshVerts;
    uint4* meshVertsIndices;
    pxgReadTriangleMesh2(triGeomPtr, bv32PackedNodes, meshVerts, meshVertsIndices);

    const float contactDist = contactDistance[clothCacheRef] + contactDistance[trimeshCacheRef];

    const uint nbTriangles = cloth.mNbTriangles;
    const uint NbWarps = groupDim.y * gridBlocks;

    uint4* vertIndices = cloth.mTriangleVertexIndices;
    float4* triangleVerts = cloth.mPosition_InvMass;

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;
    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbTriangles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint triangleIdx = globalWarpIdx + it * NbWarps;
        const bool active = triangleIdx < nbTriangles;

        PxgDefTriangleLeafBoundMinMaxTraverser op;
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.triangleIndex = triangleIdx;
        op.mIsMesh = true;
        op.mId0 = 0xffffffffu;
        op.mId1 = clothId;
        op.mFilterPairs = (PxgNonRigidFilterPair*)0;
        op.mNumFilterPairs = 0u;
        op.mPrimIndex = 0xffffffffu;
        op.mTriangle.verts[0] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[1] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[2] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.triPlane = pxgDefPlaneFromPoints(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.mTriangle.centroid = pxgVec3(0.f, 0.f, 0.f);
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;

        if (active)
        {
            const uint4 vertInds = vertIndices[triangleIdx];

            const PxgVec3 worldV0 = pxgFloat4ToVec3(triangleVerts[vertInds.x]);
            const PxgVec3 worldV1 = pxgFloat4ToVec3(triangleVerts[vertInds.y]);
            const PxgVec3 worldV2 = pxgFloat4ToVec3(triangleVerts[vertInds.z]);

            // Transform those points to triangle vertex space.
            const PxgVec3 v0 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV0),
                trimeshScale.scale, trimeshScale.rotation);
            const PxgVec3 v1 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV1),
                trimeshScale.scale, trimeshScale.rotation);
            const PxgVec3 v2 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV2),
                trimeshScale.scale, trimeshScale.rotation);

            PxgBounds3 triangleBound = pxgDefTriBoundingBox(v0, v1, v2);
            triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);

            op.tMin = triangleBound.minimum;
            op.tMax = triangleBound.maximum;

            op.mTriangle.verts[0] = v0;
            op.mTriangle.verts[1] = v1;
            op.mTriangle.verts[2] = v2;
            op.mTriangle.triPlane = pxgDefPlaneFromPoints(v0, v1, v2);
            op.mTriangle.centroid = (v0 + v1 + v2) / 3.f;
        }

        pxgDefBv32TreeTraversal<PxgDefTriangleLeafBoundMinMaxTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, op);

        pxgDefWriteClothMidphasePairs(op, cmIdx, triangleIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_meshMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgDefFemClothTriMeshMidphaseCore(cmInputs, transformCache, gpuShapes, contactDistance,
        femClothes, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId, groupId, groupDim,
        gridBlocks);
}
#endif

#if !PXG_WGSL
void pxgDefFemClothClothMidphaseCore(PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache, PxgShape* gpuShapes, float* contactDistance,
    PxgFEMCloth* femClothes, PxgNonRigidFilterPair* filterPairs, uint numFilterPairs,
    uint stackSizeBytes, uint8_t* stackPtr, uint* midphasePairsNum, uint3 groupThreadId,
    uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShape clothShape0;
    PxgShape clothShape1;
    uint clothCacheRef0;
    uint clothCacheRef1;
    pxgLoadShapePairWarp(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, clothShape0, clothCacheRef0, clothShape1, clothCacheRef1);

    const PxgFEMCloth cloth0 = femClothes[clothShape0.particleOrSoftbodyId];
    const PxgFEMCloth cloth1 = femClothes[clothShape1.particleOrSoftbodyId];

    float4* meshVerts = cloth1.mPosition_InvMass;
    uint4* meshVertsIndices = cloth1.mTriangleVertexIndices;

    uint8_t* trimeshGeomPtr = (uint8_t*)cloth1.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    const float contactDist = contactDistance[clothCacheRef0] + contactDistance[clothCacheRef1];

    const uint nbTriangles = cloth0.mNbTriangles;
    const uint NbWarps = groupDim.y * gridBlocks;

    uint4* vertIndices = cloth0.mTriangleVertexIndices;
    float4* triangleVerts = cloth0.mPosition_InvMass;

    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbTriangles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint triangleIdx = globalWarpIdx + it * NbWarps;
        bool active = triangleIdx < nbTriangles;

        const uint clothMask0 = pxgDefEncodeClothIndex(clothShape0.particleOrSoftbodyId, triangleIdx);
        const uint clothFullMask1 = pxgDefEncodeClothIndex(clothShape1.particleOrSoftbodyId,
            PXG_DEF_MAX_NB_DEFORMABLE_SURFACE_TRI);

        if (pxgDefFindNonRigid(filterPairs, numFilterPairs, min(clothMask0, clothFullMask1),
                max(clothMask0, clothFullMask1)))
        {
            active = false;
        }

        PxgDefTriangleLeafBoundMinMaxTraverser op;
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.triangleIndex = triangleIdx;
        op.mIsMesh = false;
        op.mId0 = clothShape0.particleOrSoftbodyId;
        op.mId1 = clothShape1.particleOrSoftbodyId;
        op.mFilterPairs = filterPairs;
        op.mNumFilterPairs = numFilterPairs;
        op.mPrimIndex = 0xffffffffu;
        op.mTriangle.verts[0] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[1] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[2] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.triPlane = pxgDefPlaneFromPoints(pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f));
        op.mTriangle.centroid = pxgVec3(0.f, 0.f, 0.f);
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;

        if (active)
        {
            const uint4 vertInds = vertIndices[triangleIdx];

            const PxgVec3 worldV0 = pxgFloat4ToVec3(triangleVerts[vertInds.x]);
            const PxgVec3 worldV1 = pxgFloat4ToVec3(triangleVerts[vertInds.y]);
            const PxgVec3 worldV2 = pxgFloat4ToVec3(triangleVerts[vertInds.z]);

            PxgBounds3 triangleBound = pxgDefTriBoundingBox(worldV0, worldV1, worldV2);
            triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);

            op.tMin = triangleBound.minimum;
            op.tMax = triangleBound.maximum;

            op.mTriangle.verts[0] = worldV0;
            op.mTriangle.verts[1] = worldV1;
            op.mTriangle.verts[2] = worldV2;
            op.mTriangle.triPlane = pxgDefPlaneFromPoints(worldV0, worldV1, worldV2);
            op.mTriangle.centroid = (worldV0 + worldV1 + worldV2) / 3.f;
        }

        pxgDefBv32TreeTraversal<PxgDefTriangleLeafBoundMinMaxTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, op);

        pxgDefWriteClothMidphasePairs(op, cmIdx, triangleIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_clothMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNonRigidFilterPair* filterPairs,
    uint numFilterPairs,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    pxgDefFemClothClothMidphaseCore(cmInputs, transformCache, gpuShapes, contactDistance, femClothes,
        filterPairs, numFilterPairs, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId,
        groupId, groupDim, gridBlocks);
}
#endif

// ---------------------------------------------------------------------------
// femClothClothMidPhase.cu: self / different-cloth vertex-triangle and
// edge-edge midphase. These write `PxgFemFemContactInfo` directly instead of
// the collision stack.

// Cloth0 vertices traverse the BVH of cloth1 triangles.
struct PxgDefClothTreeVertexTraverser : PxgDefBv32Traverser
{
    uint contactSize;
    uint vertexIdx;
    float contactDist;
    float filterDistSq;
    uint clothId0;
    uint clothId1;
    float4* restVerts0;
    uint4* triIndices;
    PxgVec3 vertex;
    PxgNonRigidFilterPair* clothClothPairs;
    uint numClothClothPairs;
    PxgDefFemFemContactInfo* outContactInfo;
    uint* totalContactCount;
    float4* vertices1;
    float4* restVerts1;
    uint numTriangles;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        float s;
        float t;

        bool intersect = false;
        // Bound primitiveIndex against the cloth's actual triangle count; the
        // reference's `!= 0xFFFFFFFF` guard let [numTriangles, 0xFFFFFFFE]
        // through (Bug 6156209 / OMPE-92966).
        if (primitiveIndex < numTriangles)
        {
            const uint4 triIdx1 = triIndices[primitiveIndex];

            // Check if the vertex is part of the triangle.
            if (clothId0 != clothId1 || !(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y ||
                    vertexIdx == triIdx1.z))
            {
                const PxgVec3 x1 = pxgFloat4ToVec3(vertices1[triIdx1.x]);
                const PxgVec3 x2 = pxgFloat4ToVec3(vertices1[triIdx1.y]);
                const PxgVec3 x3 = pxgFloat4ToVec3(vertices1[triIdx1.z]);

                const float contactDistSq = contactDist * contactDist;

                PxgBounds3 bounds;
                bounds.minimum = x1;
                bounds.maximum = x1;
                bounds = pxgDefBoundsInclude(bounds, x2);
                bounds = pxgDefBoundsInclude(bounds, x3);
                bounds = pxgDefBoundsFattenFast(bounds, contactDist);
                if (pxgDefBoundsContains(bounds, vertex))
                {
                    const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);

                    const PxgVec3 dir = vertex - closestPt;
                    const float distSq = pxgMagnitudeSquared(dir);

                    if (distSq < contactDistSq)
                    {
                        // Compute the approximated rest distance for filtering.
                        const float tempRestDistSq = pxgDefDistSqInRestPose(restVerts0, restVerts1,
                            vertexIdx, triIdx1);
                        const bool speculativeSelf = (clothId0 == clothId1) &&
                            (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

                        if (tempRestDistSq > filterDistSq)
                        {
                            if (!speculativeSelf || pxgDefSpecSelfPassTri(restVerts1, restVerts0, vertexIdx, triIdx1, s, t, distSq, filterDistSq))
                                intersect = true;
                        }
                    }
                }
            }
        }

        const uint index = pxgDefGlobalScanExclusiveSingleWarp(intersect, totalContactCount);

        if (intersect && index < contactSize)
        {
            PxgDefFemFemContactInfo contactInfo;
            contactInfo.pairInd0 = uint64_t(pxgDefEncodeClothIndex(clothId0, vertexIdx));
            contactInfo.pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIndex);
            contactInfo.auxInd = 0u;
            pxgDefMarkVertexTrianglePair(contactInfo);

            // For self-collision (same cloth) the full validity check runs in
            // cloth_clothContactPrepareLaunch; different cloths are valid now.
            pxgDefMarkValidity(contactInfo, clothId0 != clothId1);

            outContactInfo[index] = contactInfo;
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
            return pxgMagnitudeSquared(closest - vertex) <= contactDist * contactDist;
        }
        return false;
    }
};

// Cloth0 edges (pair0) traverse the BVH of cloth1 edges (pair1). The triangle
// BVH is used, as edges are encoded per triangle.
struct PxgDefClothTreeEdgeTraverser : PxgDefBv32Traverser
{
    uint contactSize;
    float contactDist;
    float filterDistSq;
    uint clothId0;
    uint clothId1;
    float4* restVerts0;
    PxgVec3 t0_points[3];
    PxgBounds3 t0_bounds;
    uint t0_index;
    uint4 t0_triVertIndices0;
    PxgDefFemFemContactInfo* outContactInfo;
    uint* totalContactCount;
    float4* vertices1;
    float4* restVerts1;
    uint4* triVertIndices1;
    uint numTriangles;

    [mutating]
    void setEdge0(uint4 triVertIndices, float4* vertices, uint triIdx)
    {
        t0_triVertIndices0 = triVertIndices;
        t0_index = triIdx;

        t0_points[0] = pxgFloat4ToVec3(vertices[triVertIndices.x]);
        t0_points[1] = pxgFloat4ToVec3(vertices[triVertIndices.y]);
        t0_points[2] = pxgFloat4ToVec3(vertices[triVertIndices.z]);

        const uint auth0 = triVertIndices.w;
        t0_bounds = pxgDefBoundsSetEmpty();
        if ((auth0 & 5u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0_points[0]);
        if ((auth0 & 3u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0_points[1]);
        if ((auth0 & 6u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0_points[2]);
        t0_bounds = pxgDefBoundsFattenFast(t0_bounds, contactDist);
    }

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        uint edgeHitMask = 0u;

        // See PxgDefClothTreeVertexTraverser for the bound rationale.
        if (primitiveIndex < numTriangles && (clothId0 != clothId1 || t0_index > primitiveIndex))
        {
            const uint4 triVertexIdx1 = triVertIndices1[primitiveIndex];
            const uint edgeAuthorship1 = triVertexIdx1.w;

            if ((edgeAuthorship1 & 7u) != 0u)
            {
                const uint nextE_lookup[3] = { 1u, 2u, 0u };
                const uint vIndices1[3] = { triVertexIdx1.x, triVertexIdx1.y, triVertexIdx1.z };

                PxgBounds3 t1_bounds;

                const PxgVec3 t1_points[3] = { pxgFloat4ToVec3(vertices1[vIndices1[0]]),
                    pxgFloat4ToVec3(vertices1[vIndices1[1]]),
                    pxgFloat4ToVec3(vertices1[vIndices1[2]]) };

                t1_bounds.minimum = t1_points[0];
                t1_bounds.maximum = t1_points[0];
                t1_bounds = pxgDefBoundsInclude(t1_bounds, t1_points[1]);
                t1_bounds = pxgDefBoundsInclude(t1_bounds, t1_points[2]);

                const float contactDistSq = contactDist * contactDist;

                if (pxgDefBoundsIntersect(t0_bounds, t1_bounds))
                {
                    const uint t0_edgeAuthorship = t0_triVertIndices0.w;
                    const uint vIndices0[3] = { t0_triVertIndices0.x, t0_triVertIndices0.y,
                        t0_triVertIndices0.z };

                    // Iterate through edges of triangle 1.
                    for (uint e1 = 0u; e1 < 3u; ++e1)
                    {
                        const bool edgeActive = pxgDefIsType0EdgeActive(edgeAuthorship1, e1);
                        if (!edgeActive)
                            continue;

                        const uint nextE1 = nextE_lookup[e1];
                        const uint e1_v0 = vIndices1[e1];
                        const uint e1_v1 = vIndices1[nextE1];

                        const PxgVec3 e1_x0 = t1_points[e1];
                        const PxgVec3 e1_x1 = t1_points[nextE1];
                        const PxgVec3 e1Min = pxgVec3(min(e1_x0.x, e1_x1.x), min(e1_x0.y, e1_x1.y), min(e1_x0.z, e1_x1.z));
                        const PxgVec3 e1Max = pxgVec3(max(e1_x0.x, e1_x1.x), max(e1_x0.y, e1_x1.y), max(e1_x0.z, e1_x1.z));

                        // Iterate through edges of triangle 0.
                        for (uint e0 = 0u; e0 < 3u; ++e0)
                        {
                            const bool edge0Active = pxgDefIsType0EdgeActive(t0_edgeAuthorship, e0);
                            if (!edge0Active)
                                continue;

                            const uint nextE0 = nextE_lookup[e0];

                            const uint e0_v0 = vIndices0[e0];
                            const uint e0_v1 = vIndices0[nextE0];

                            // Skip connected edges within the same cloth.
                            if ((clothId0 == clothId1) && ((e0_v0 == e1_v0) || (e0_v0 == e1_v1) ||
                                    (e0_v1 == e1_v0) || (e0_v1 == e1_v1)))
                            {
                                continue;
                            }

                            const PxgVec3 e0_x0 = t0_points[e0];
                            const PxgVec3 e0_x1 = t0_points[nextE0];
                            const PxgVec3 e0Min = pxgVec3(min(e0_x0.x, e0_x1.x), min(e0_x0.y, e0_x1.y), min(e0_x0.z, e0_x1.z));
                            const PxgVec3 e0Max = pxgVec3(max(e0_x0.x, e0_x1.x), max(e0_x0.y, e0_x1.y), max(e0_x0.z, e0_x1.z));

                            if (!(e0Max.x + contactDist >= e1Min.x && e1Max.x + contactDist >= e0Min.x &&
                                  e0Max.y + contactDist >= e1Min.y && e1Max.y + contactDist >= e0Min.y &&
                                  e0Max.z + contactDist >= e1Min.z && e1Max.z + contactDist >= e0Min.z))
                                continue;

                            float s;
                            float t;
                            float distSq;

                            pxgDefClosestPtLineLine(e0_x0, e0_x1, e1_x0, e1_x1, s, t, distSq);
                            const bool isOutside =
                                ((s < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                    (s > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
                                    (t < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                    (t > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

                            // Vertex-edge collisions are handled in the
                            // vertex-triangle query.
                            if (isOutside)
                                continue;

                            if (distSq < contactDistSq)
                            {
                                // Compute the approximated rest distance for filtering.
                                const float tempRestDistSq = pxgDefDistSqInRestPose(restVerts0,
                                    restVerts1, e0_v0, e0_v1, e1_v0, e1_v1);
                                const bool speculativeSelf = (clothId0 == clothId1) &&
                                    (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

                                if (tempRestDistSq > filterDistSq &&
                                    (!speculativeSelf || pxgDefSpecSelfPassEdge(restVerts0, restVerts1, e0_v0, e0_v1, e1_v0, e1_v1, s, t, distSq, filterDistSq)))
                                {
                                    edgeHitMask |= (1u << (e0 * 3u + e1));
                                }
                            }
                        }
                    }
                }
            }
        }

        const uint intersectCount = countbits(edgeHitMask);
        // Exit early if there is no intersection.
        const uint resultWarp = pxgBallot(intersectCount > 0u);
        const uint validCount = countbits(resultWarp);
        if (validCount != 0u)
        {
            const uint index = pxgDefGlobalScanExclusiveSingleWarp(intersectCount,
                totalContactCount);

            if (index < contactSize && intersectCount != 0u)
            {
                PxgDefFemFemContactInfo contactInfo;
                contactInfo.pairInd0 = uint64_t(pxgDefEncodeClothIndex(clothId0, t0_index));
                contactInfo.pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIndex);
                contactInfo.auxInd = 0u;
                contactInfo.auxInd |= PXG_DEF_PAIR_TYPE_FLAG_MASK; // markEdgeEdgePair
                pxgDefMarkValidity(contactInfo, clothId0 != clothId1);

                uint mask = edgeHitMask;
                uint outIndex = index;
                while (mask != 0u)
                {
                    const uint bit = firstbitlow(mask);
                    mask &= (mask - 1u);
                    const uint e0Idx = bit / 3u;
                    const uint e1Idx = bit - e0Idx * 3u;
                    pxgDefSetAuxInd0(contactInfo, e0Idx);
                    pxgDefSetAuxInd1(contactInfo, e1Idx);

                    outContactInfo[outIndex] = contactInfo;
                    ++outIndex;
                }
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (!hasBox)
            return false;

        PxgBounds3 t1_bounds;
        t1_bounds.minimum = mn;
        t1_bounds.maximum = mx;
        return pxgDefBoundsIntersect(t0_bounds, t1_bounds);
    }
};

// Self-collision, vertex-triangle.
#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_selfCollisionMidphaseVTLaunch(
    uint maxContacts,
    uint* activeClothes,
    float* contactDistance,
    PxgFEMCloth* clothes,
    PxgNonRigidFilterPair* clothClothPairs,
    uint numClothClothPairs,
    uint8_t* updateContactPairs,
    PxgDefFemFemContactInfo* outContactInfo,
    uint* totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint clothId = activeClothes[cmIdx];
    const PxgFEMCloth cloth = clothes[clothId];

    if ((uint(cloth.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint numVerts = cloth.mNbVerts;
    const uint warpIdx = groupThreadId.y;

    const uint elementInd = cloth.mElementIndex;
    float4* restPosition = cloth.mRestPosition;
    const float contactDist = contactDistance[elementInd] * 2.f;
    const float filterDistance = cloth.mSelfCollisionFilterDistance;

    float4* meshVerts = cloth.mPosition_InvMass;
    uint4* meshVertsIndices = cloth.mTriangleVertexIndices;

    uint8_t* trimeshGeomPtr = (uint8_t*)cloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    const bool active = globalWarpIdx < numVerts;

    PxgDefClothTreeVertexTraverser traverser;
    traverser.contactSize = maxContacts;
    traverser.vertexIdx = globalWarpIdx;
    traverser.contactDist = contactDist;
    traverser.filterDistSq = filterDistance * filterDistance;
    traverser.clothId0 = clothId;
    traverser.clothId1 = clothId;
    traverser.restVerts0 = restPosition;
    traverser.triIndices = meshVertsIndices;
    traverser.vertex = active ? pxgFloat4ToVec3(meshVerts[globalWarpIdx]) : pxgVec3(0.f, 0.f, 0.f);
    traverser.clothClothPairs = clothClothPairs;
    traverser.numClothClothPairs = numClothClothPairs;
    traverser.outContactInfo = outContactInfo;
    traverser.totalContactCount = totalContactCount;
    traverser.vertices1 = meshVerts;
    traverser.restVerts1 = restPosition;
    traverser.numTriangles = cloth.mNbTriangles;

    pxgDefBv32TreeTraversal<PxgDefClothTreeVertexTraverser>(bv32PackedNodes,
        warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, traverser);
}
#endif

// Self-collision, edge-edge.
#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_selfCollisionMidphaseEELaunch(
    uint maxContacts,
    uint* activeClothes,
    float* contactDistance,
    PxgFEMCloth* clothes,
    PxgNonRigidFilterPair* clothClothPairs,
    uint numClothClothPairs,
    uint8_t* updateContactPairs,
    PxgDefFemFemContactInfo* outContactInfo,
    uint* totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint clothId = activeClothes[cmIdx];
    const PxgFEMCloth cloth = clothes[clothId];

    if ((uint(cloth.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint numTriangles = cloth.mNbTrianglesWithActiveEdges;
    const uint warpIdx = groupThreadId.y;

    const uint elementInd = cloth.mElementIndex;
    float4* restPosition = cloth.mRestPosition;
    const float contactDist = contactDistance[elementInd] * 2.f;
    const float filterDistance = cloth.mSelfCollisionFilterDistance;

    float4* meshVerts = cloth.mPosition_InvMass;
    uint4* meshVertsIndices = cloth.mTriangleVertexIndices;

    uint8_t* trimeshGeomPtr = (uint8_t*)cloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    const bool active = globalWarpIdx < numTriangles;

    PxgDefClothTreeEdgeTraverser traverser;
    traverser.contactSize = maxContacts;
    traverser.contactDist = contactDist;
    traverser.filterDistSq = filterDistance * filterDistance;
    traverser.clothId0 = clothId;
    traverser.clothId1 = clothId;
    traverser.restVerts0 = restPosition;
    traverser.t0_points[0] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_points[1] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_points[2] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_bounds = pxgDefBoundsSetEmpty();
    traverser.t0_index = 0u;
    traverser.t0_triVertIndices0 = uint4(0u, 0u, 0u, 0u);
    traverser.outContactInfo = outContactInfo;
    traverser.totalContactCount = totalContactCount;
    traverser.vertices1 = meshVerts;
    traverser.restVerts1 = restPosition;
    traverser.triVertIndices1 = meshVertsIndices;
    traverser.numTriangles = cloth.mNbTriangles;

    if (active)
    {
        const uint triIdx = cloth.mTrianglesWithActiveEdges[globalWarpIdx];
        const uint4 triVertices = meshVertsIndices[triIdx];
        traverser.setEdge0(triVertices, meshVerts, triIdx);
    }

    pxgDefBv32TreeTraversal<PxgDefClothTreeEdgeTraverser>(bv32PackedNodes,
        warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, traverser);
}
#endif

// Different-cloth, vertex-triangle.
#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_differentClothCollisionVTLaunch(
    uint maxContacts,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNonRigidFilterPair* clothClothPairs,
    uint numClothClothPairs,
    uint8_t* updateContactPairs,
    PxgDefFemFemContactInfo* outContactInfo,
    uint* totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

    PxgShape shape0;
    PxgShape shape1;
    pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);
    pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

    const uint clothId0 = shape0.particleOrSoftbodyId;
    const uint clothId1 = shape1.particleOrSoftbodyId;

    const PxgFEMCloth cloth0 = femClothes[clothId0];
    const PxgFEMCloth cloth1 = femClothes[clothId1];

    const float contactDist = contactDistance[npWorkItem.transformCacheRef0] +
        contactDistance[npWorkItem.transformCacheRef1];

    const uint numVertices0 = cloth0.mNbVerts;
    const uint numVertices1 = cloth1.mNbVerts;

    const bool active = globalWarpIdx < numVertices0 + numVertices1;

    const bool isCloth0 = globalWarpIdx < numVertices0;

    const uint vertexIndex = isCloth0 ? globalWarpIdx : globalWarpIdx - numVertices0;
    const PxgFEMCloth myCloth = isCloth0 ? cloth0 : cloth1;
    const PxgFEMCloth otherCloth = isCloth0 ? cloth1 : cloth0;

    const int mask = int(!isCloth0);
    const uint myClothId = uint(mask * int(clothId1 - clothId0) + int(clothId0));
    const uint otherClothId = uint(mask * int(clothId0 - clothId1) + int(clothId1));

    float4* otherVerts = otherCloth.mPosition_InvMass;
    uint4* otherTriIndices = otherCloth.mTriangleVertexIndices;

    uint8_t* trimeshGeomPtr = (uint8_t*)otherCloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    float4* verts0 = myCloth.mPosition_InvMass;

    PxgDefClothTreeVertexTraverser traverser;
    traverser.contactSize = maxContacts;
    traverser.vertexIdx = vertexIndex;
    traverser.contactDist = contactDist;
    traverser.filterDistSq = 0.0f;
    traverser.clothId0 = myClothId;
    traverser.clothId1 = otherClothId;
    traverser.restVerts0 = (float4*)0;
    traverser.triIndices = otherTriIndices;
    traverser.vertex = active ? pxgFloat4ToVec3(verts0[vertexIndex]) : pxgVec3(0.f, 0.f, 0.f);
    traverser.clothClothPairs = clothClothPairs;
    traverser.numClothClothPairs = numClothClothPairs;
    traverser.outContactInfo = outContactInfo;
    traverser.totalContactCount = totalContactCount;
    traverser.vertices1 = otherVerts;
    traverser.restVerts1 = (float4*)0;
    traverser.numTriangles = otherCloth.mNbTriangles;

    pxgDefBv32TreeTraversal<PxgDefClothTreeVertexTraverser>(bv32PackedNodes,
        warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, traverser);
}
#endif

// Different-cloth, edge-edge.
#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_differentClothCollisionEELaunch(
    uint maxContacts,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxsCachedTransform* transformCache,
    float* contactDistance,
    PxgShape* gpuShapes,
    PxgFEMCloth* femClothes,
    PxgNonRigidFilterPair* clothClothPairs,
    uint numClothClothPairs,
    uint8_t* updateContactPairs,
    PxgDefFemFemContactInfo* outContactInfo,
    uint* totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgContactManagerInput npWorkItem;
    pxgContactManagerInputReadWarp(npWorkItem, cmInputs, cmIdx);

    PxgShape shape0;
    PxgShape shape1;
    pxgShapeReadWarp(shape0, gpuShapes + npWorkItem.shapeRef0);
    pxgShapeReadWarp(shape1, gpuShapes + npWorkItem.shapeRef1);

    const uint clothId0 = shape0.particleOrSoftbodyId;
    const uint clothId1 = shape1.particleOrSoftbodyId;

    const PxgFEMCloth cloth0 = femClothes[clothId0];
    const PxgFEMCloth cloth1 = femClothes[clothId1];

    const float contactDist = contactDistance[npWorkItem.transformCacheRef0] +
        contactDistance[npWorkItem.transformCacheRef1];

    const uint numTriangles0 = cloth0.mNbTrianglesWithActiveEdges;
    const uint numTriangles1 = cloth1.mNbTrianglesWithActiveEdges;

    const bool active = globalWarpIdx < min(numTriangles0, numTriangles1);

    const bool isCloth0 = numTriangles0 <= numTriangles1;

    const PxgFEMCloth myCloth = isCloth0 ? cloth0 : cloth1;
    const PxgFEMCloth otherCloth = isCloth0 ? cloth1 : cloth0;

    const int mask = int(!isCloth0);
    const uint myClothId = uint(mask * int(clothId1 - clothId0) + int(clothId0));
    const uint otherClothId = uint(mask * int(clothId0 - clothId1) + int(clothId1));

    float4* otherVerts = otherCloth.mPosition_InvMass;
    uint4* otherTriIndices = otherCloth.mTriangleVertexIndices;

    uint8_t* trimeshGeomPtr = (uint8_t*)otherCloth.mTriMeshData;
    trimeshGeomPtr = trimeshGeomPtr + 16u;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(trimeshGeomPtr);

    float4* verts0 = myCloth.mPosition_InvMass;

    PxgDefClothTreeEdgeTraverser traverser;
    traverser.contactSize = maxContacts;
    traverser.contactDist = contactDist;
    traverser.filterDistSq = 0.0f;
    traverser.clothId0 = myClothId;
    traverser.clothId1 = otherClothId;
    traverser.restVerts0 = (float4*)0;
    traverser.t0_points[0] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_points[1] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_points[2] = pxgVec3(0.f, 0.f, 0.f);
    traverser.t0_bounds = pxgDefBoundsSetEmpty();
    traverser.t0_index = 0u;
    traverser.t0_triVertIndices0 = uint4(0u, 0u, 0u, 0u);
    traverser.outContactInfo = outContactInfo;
    traverser.totalContactCount = totalContactCount;
    traverser.vertices1 = otherVerts;
    traverser.restVerts1 = (float4*)0;
    traverser.triVertIndices1 = otherTriIndices;
    traverser.numTriangles = otherCloth.mNbTriangles;

    if (active)
    {
        const uint triIdx = myCloth.mTrianglesWithActiveEdges[globalWarpIdx];
        const uint4 triVertices = myCloth.mTriangleVertexIndices[triIdx];
        traverser.setEdge0(triVertices, verts0, triIdx);
    }

    pxgDefBv32TreeTraversal<PxgDefClothTreeEdgeTraverser>(bv32PackedNodes,
        warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, traverser);
}
#endif

// ---------------------------------------------------------------------------
// softbodyMidPhase.cu: sb_psMidphaseGeneratePairsLaunch
// femClothMidPhase.cu: cloth_psMidphaseGeneratePairsLaunch
//
// Particle-system queries against the softbody tetrahedron / cloth triangle
// tree. Both run one warp per particle.

#if PXG_WGSL
// Partial views: only the fields the softbody/particle midphase reads. Offsets
// follow the WGSL arena layout (pointers 4 B, u64 two words).
struct PxgSoftBodyWgsl
{
    uint mTetMeshDataLo;
    uint mTetMeshDataHi;
    uint mTetMeshSurfaceHint;
    uint mTetIndices;
    uint mPosition_InvMass;
    uint mSimTetIndices;
    uint mSimPosition_InvMass;
    uint mTetsRemapColToSim;
    uint mTetsAccumulatedRemapColToSim;
    uint mSurfaceVertsHint;
    uint mSurfaceVertToTetRemap;
    uint mFilteringPairs;
    uint mNumFilterPairs;
    uint mNumVerts;
    uint mNumTets;
    uint mRestPosition;
    uint mTetraStressCoefficient;
    float mSelfCollisionFilterDistance;
    float mSelfCollisionStressTolerance;
    uint mElementIndex;
    uint mBodyFlags;
};

PxgSoftBodyWgsl pxgArenaLdSoftBodyWgsl(uint w)
{
    PxgSoftBodyWgsl d;
    d.mTetMeshDataLo = pxgArenaU(w + 0u);
    d.mTetMeshDataHi = pxgArenaU(w + 4u);
    d.mTetMeshSurfaceHint = pxgArenaU(w + 8u);
    d.mTetIndices = pxgArenaU(w + 16u);
    d.mPosition_InvMass = pxgArenaU(w + 64u);
    d.mSimTetIndices = pxgArenaU(w + 80u);
    d.mSimPosition_InvMass = pxgArenaU(w + 96u);
    d.mTetsRemapColToSim = pxgArenaU(w + 232u);
    d.mTetsAccumulatedRemapColToSim = pxgArenaU(w + 240u);
    d.mSurfaceVertsHint = pxgArenaU(w + 248u);
    d.mSurfaceVertToTetRemap = pxgArenaU(w + 256u);
    d.mFilteringPairs = pxgArenaU(w + 304u);
    d.mNumFilterPairs = pxgArenaU(w + 312u);
    d.mNumVerts = pxgArenaU(w + 364u);
    d.mNumTets = pxgArenaU(w + 368u);
    d.mRestPosition = pxgArenaU(w + 72u);
    d.mTetraStressCoefficient = pxgArenaU(w + 48u);
    d.mSelfCollisionFilterDistance = pxgArenaF(w + 340u);
    d.mSelfCollisionStressTolerance = pxgArenaF(w + 344u);
    d.mElementIndex = pxgArenaU(w + 384u);
    d.mBodyFlags = pxgArenaLdU8(w + 393u);
    return d;
}

struct PxgDefParticleSystemWgsl
{
    uint mSortedPositions_InvMass;
    uint mNumParticles;
};

PxgDefParticleSystemWgsl pxgArenaLdDefParticleSystemWgsl(uint w)
{
    PxgDefParticleSystemWgsl d;
    d.mSortedPositions_InvMass = pxgArenaU(w + 24u);
    d.mNumParticles = pxgArenaU(w + 116u);
    return d;
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sb_psMidphaseGeneratePairsLaunch(
    uint numWorkItems,
    float toleranceLength,
    uint cmInputs,
    uint gpuShapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint softbodies,
    uint particleSystems,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    // Block-uniform early out: every thread of the single-warp block returns together.
    if (groupId.y >= numWorkItems)
        return;

    PxgShapeWgsl particleShape;
    PxgShapeWgsl softbodyShape;
    uint particleCacheRef;
    uint softbodyCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TETRAHEDRONMESH, cmInputs,
        groupId.y, gpuShapes, particleShape, particleCacheRef, softbodyShape, softbodyCacheRef);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystemWgsl sParticleSystem =
        pxgArenaLdDefParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

    const uint tetmeshGeomPtr = softbody.mTetMeshDataLo + 16u;

    const uint meshVerts = softbody.mPosition_InvMass;
    const uint meshVertsIndices = softbody.mTetIndices;
    const uint bv32PackedNodes = tetmeshGeomPtr;

    const float cDistance =
        pxgArenaF(contactDistance + particleCacheRef * 4u) + pxgArenaF(contactDistance + softbodyCacheRef * 4u);

    const uint nbParticles = sParticleSystem.mNumParticles;
    const uint NbWarps = 2u * pxgGridDimX();

    const uint sortedPose = sParticleSystem.mSortedPositions_InvMass;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numIterations = (nbParticles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        for (uint warpIdx = 0u; warpIdx < 2u; ++warpIdx)
        {
            const uint globalWarpIdx = warpIdx + groupId.x * 2u;
            const uint i = globalWarpIdx + it * NbWarps;
            const bool active = i < nbParticles;

            const float4 pos = active ? pxgArenaLdFloat4(sortedPose + i * 16u) : float4(0.f, 0.f, 0.f, 0.f);
            const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

            const PxgBounds3 mBox = pxgDefBoundsFromCenterExtents(particlePos,
                pxgVec3(cDistance, cDistance, cDistance));

            pxgDefSoftbodyBoxTraversalWgsl(bv32PackedNodes, 0u, 0u, 1u,
                active, mBox, groupId.y, i, stackSize, stackPtr, midphasePairsNum, meshVerts, meshVertsIndices);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void sb_psMidphaseGeneratePairsLaunch(
    uint numWorkItems,
    float toleranceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* gpuShapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgSoftBody* softbodies,
    PxgDefParticleSystem* particleSystems,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // Block-uniform early out: every warp of the block returns together.
    if (groupId.y >= numWorkItems)
        return;

    const uint warpIdx = groupThreadId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;

    PxgShape particleShape;
    PxgShape softbodyShape;
    uint particleCacheRef;
    uint softbodyCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TETRAHEDRONMESH, cmInputs,
        groupId.y, gpuShapes, particleShape, particleCacheRef, softbodyShape, softbodyCacheRef);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystem sParticleSystem = particleSystems[particleSystemId];

    const uint softbodyId = softbodyShape.particleOrSoftbodyId;
    const PxgSoftBody softbody = softbodies[softbodyId];

    uint8_t* tetmeshGeomPtr = (uint8_t*)softbody.mTetMeshData;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    float4* meshVerts = softbody.mPosition_InvMass;
    uint4* meshVertsIndices = softbody.mTetIndices;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

    const float cDistance = contactDistance[particleCacheRef] + contactDistance[softbodyCacheRef];

    const uint nbParticles = sParticleSystem.mCommonData.mNumParticles;
    const uint NbWarps = groupDim.y * gridBlocks;

    float4* sortedPose = sParticleSystem.mSortedPositions_InvMass;

    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbParticles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint i = globalWarpIdx + it * NbWarps;
        const bool active = i < nbParticles;

        const float4 pos = active ? sortedPose[i] : float4(0.f, 0.f, 0.f, 0.f);
        const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

        PxgDefSoftbodyBoxTraverser t;
        t.mBox = pxgDefBoundsFromCenterExtents(particlePos,
            pxgVec3(cDistance, cDistance, cDistance));
        t.queryIndex = i;
        t.cmIdx = groupId.y;
        t.stackSize = stackSize;
        t.stackPtr = tStackPtr;
        t.midphasePairs = midphasePairsNum;
        t.meshVerts = meshVerts;
        t.meshVertsIndices = meshVertsIndices;

        pxgDefBv32TreeTraversal<PxgDefSoftbodyBoxTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, t);
    }
}
#endif

#if PXG_WGSL
// Partial view of PxgFEMCloth: only the fields the midphase reads.
struct PxgFEMClothWgsl
{
    uint mTriMeshDataLo;
    uint mTriMeshDataHi;
    uint mPosition_InvMass;
    uint mTriangleVertexIndices;
    uint mNbVerts;
    uint mNbTriangles;
    uint mRestPosition;
    uint mTrianglesWithActiveEdges;
    uint mNbTrianglesWithActiveEdges;
    uint mElementIndex;
    uint mBodyFlags;
    float mSelfCollisionFilterDistance;
};

PxgFEMClothWgsl pxgArenaLdFEMClothWgsl(uint w)
{
    PxgFEMClothWgsl d;
    d.mTriMeshDataLo = pxgArenaU(w + 0u);
    d.mTriMeshDataHi = pxgArenaU(w + 4u);
    d.mPosition_InvMass = pxgArenaU(w + 16u);
    d.mTriangleVertexIndices = pxgArenaU(w + 72u);
    d.mNbVerts = pxgArenaU(w + 316u);
    d.mNbTriangles = pxgArenaU(w + 320u);
    d.mRestPosition = pxgArenaU(w + 24u);
    d.mTrianglesWithActiveEdges = pxgArenaU(w + 64u);
    d.mNbTrianglesWithActiveEdges = pxgArenaU(w + 328u);
    d.mElementIndex = pxgArenaU(w + 368u);
    d.mBodyFlags = pxgArenaLdU8(w + 377u);
    d.mSelfCollisionFilterDistance = pxgArenaF(w + 312u);
    return d;
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_psMidphaseGeneratePairsLaunch(
    uint numWorkItems,
    float tolerenceLength,
    uint cmInputs,
    uint gpuShapes,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint clothes,
    uint particleSystems,
    uint stackSizeBytes,
    uint stackPtr,
    uint midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID)
{
    // Block-uniform early out: every thread of the single-warp block returns together.
    if (groupId.y >= numWorkItems)
        return;

    PxgShapeWgsl particleShape;
    PxgShapeWgsl clothShape;
    uint particleCacheRef;
    uint clothCacheRef;
    pxgLoadShapePairWarpWgsl(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, groupId.y,
        gpuShapes, particleShape, particleCacheRef, clothShape, clothCacheRef);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystemWgsl sParticleSystem =
        pxgArenaLdDefParticleSystemWgsl(particleSystems + particleSystemId * 608u);

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

    const uint tetmeshGeomPtr = cloth.mTriMeshDataLo + 16u;

    const uint meshVerts = cloth.mPosition_InvMass;
    const uint meshVertsIndices = cloth.mTriangleVertexIndices;
    const uint bv32PackedNodes = tetmeshGeomPtr;

    const float cDistance =
        pxgArenaF(contactDistance + particleCacheRef * 4u) + pxgArenaF(contactDistance + clothCacheRef * 4u);

    const uint nbParticles = sParticleSystem.mNumParticles;
    const uint NbWarps = 2u * pxgGridDimX();

    const uint sortedPose = sParticleSystem.mSortedPositions_InvMass;

    const uint stackSize = stackSizeBytes / 16u;

    const uint numIterations = (nbParticles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        for (uint warpIdx = 0u; warpIdx < 2u; ++warpIdx)
        {
            const uint globalWarpIdx = warpIdx + groupId.x * 2u;
            const uint i = globalWarpIdx + it * NbWarps;
            const bool active = i < nbParticles;

            const float4 pos = active ? pxgArenaLdFloat4(sortedPose + i * 16u) : float4(0.f, 0.f, 0.f, 0.f);
            const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

            const PxgBounds3 mBox = pxgDefBoundsFromCenterExtents(particlePos,
                pxgVec3(cDistance, cDistance, cDistance));

            pxgDefClothParticleTraversalWgsl(bv32PackedNodes, 0u, 0u,
                1u, active, mBox, groupId.y, i, stackSize, stackPtr, midphasePairsNum, meshVerts,
                meshVertsIndices);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_psMidphaseGeneratePairsLaunch(
    uint numWorkItems,
    float tolerenceLength,
    PxgContactManagerInput* cmInputs,
    PxgShape* gpuShapes,
    PxsCachedTransform* transformCache,
    PxgBounds3* bounds,
    float* contactDistance,
    PxgFEMCloth* clothes,
    PxgDefParticleSystem* particleSystems,
    uint stackSizeBytes,
    uint8_t* stackPtr,
    uint* midphasePairsNum,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    // Block-uniform early out: every warp of the block returns together.
    if (groupId.y >= numWorkItems)
        return;

    const uint warpIdx = groupThreadId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;

    PxgShape particleShape;
    PxgShape clothShape;
    uint particleCacheRef;
    uint clothCacheRef;
    pxgLoadShapePairWarp(PXG_GEOMETRY_PARTICLE_SYSTEM, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, groupId.y,
        gpuShapes, particleShape, particleCacheRef, clothShape, clothCacheRef);

    const uint particleSystemId = particleShape.particleOrSoftbodyId;
    const PxgDefParticleSystem sParticleSystem = particleSystems[particleSystemId];

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMCloth cloth = clothes[clothId];

    uint8_t* tetmeshGeomPtr = (uint8_t*)cloth.mTriMeshData;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    float4* meshVerts = cloth.mPosition_InvMass;
    uint4* meshVertsIndices = cloth.mTriangleVertexIndices;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(tetmeshGeomPtr);

    const float cDistance = contactDistance[particleCacheRef] + contactDistance[clothCacheRef];

    const uint nbParticles = sParticleSystem.mCommonData.mNumParticles;
    const uint NbWarps = groupDim.y * gridBlocks;

    float4* sortedPose = sParticleSystem.mSortedPositions_InvMass;

    const uint stackSize = stackSizeBytes / 16u;
    uint4* tStackPtr = (uint4*)stackPtr;

    const uint numIterations = (nbParticles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint i = globalWarpIdx + it * NbWarps;
        const bool active = i < nbParticles;

        const float4 pos = active ? sortedPose[i] : float4(0.f, 0.f, 0.f, 0.f);
        const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

        PxgDefClothParticleTreeTraverser t;
        t.sphereCenter = particlePos;
        t.radius = cDistance;
        t.mBox = pxgDefBoundsFromCenterExtents(particlePos,
            pxgVec3(cDistance, cDistance, cDistance));
        t.globalParticleIndex = i;
        t.numParticles = nbParticles;
        t.cmIdx = groupId.y;
        t.stackSize = stackSize;
        t.stackPtr = tStackPtr;
        t.midphasePairs = midphasePairsNum;
        t.isMesh = false;
        t.meshVerts = meshVerts;
        t.meshVertsIndices = meshVertsIndices;

        pxgDefBv32TreeTraversal<PxgDefClothParticleTreeTraverser>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, t);
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// Arena-ABI deformable midphase traversal. The deformable copies of the bv32
// walk take a device pointer; WGSL has none, so the WGSL variant takes the
// tree as a 32-bit arena byte offset.

interface PxgDefBv32TraverserWgsl
{
    [mutating] void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp);
    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx);
};

bool pxgDefFindNonRigidWgsl(uint pairs, uint nbPairs, uint compressedId0, uint compressedId1)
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

void pxgDefBv32TreeTraversalWgsl<T : PxgDefBv32TraverserWgsl>(uint bv32PackedNodes,
    uint stackBase, uint warpId, uint numWarps, bool active, inout T callback)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();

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

struct PxgDefTriangleLeafBoundMinMaxTraverserWgsl : PxgDefBv32TraverserWgsl
{
    PxgVec3 tMin;
    PxgVec3 tMax;
    float mContactDistance;
    float mBestDistance;
    uint triangleIndex;
    bool mIsMesh;
    uint mId0;
    uint mId1;
    uint mFilterPairs;
    uint mNumFilterPairs;
    uint mPrimIndex;

    PxgDefTriangle mTriangle;
    uint meshVerts;
    uint meshVertsIndices;

    [mutating]
    void intersectPrimitiveFullWarp(uint primitiveIndex, uint idxInWarp)
    {
        if (primitiveIndex != 0xffffffffu)
        {
            const uint4 triIdx = pxgArenaLdUint4(meshVertsIndices + primitiveIndex * 16u);

            const PxgVec3 v0InVertexSpace =
                pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.x * 16u));
            const PxgVec3 v1InVertexSpace =
                pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.y * 16u));
            const PxgVec3 v2InVertexSpace =
                pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + triIdx.z * 16u));

            PxgDefTriangle triangle1;
            triangle1.verts[0] = v0InVertexSpace;
            triangle1.verts[1] = v1InVertexSpace;
            triangle1.verts[2] = v2InVertexSpace;
            triangle1.triPlane = pxgDefPlaneFromPoints(v0InVertexSpace, v1InVertexSpace,
                v2InVertexSpace);

            float separation;

            if (mIsMesh)
            {
                if (pxgDefPlaneDistance(triangle1.triPlane, mTriangle.centroid) >= 0.f)
                {
                    separation = pxgDefSatIntersect(mTriangle, triangle1,
                        min(mBestDistance, mContactDistance));

                    if (separation < mBestDistance)
                    {
                        mBestDistance = separation;
                        mPrimIndex = primitiveIndex;
                    }
                }
            }
            else
            {
                const uint clothMask0 = pxgDefEncodeClothIndex(mId0, triangleIndex);
                const uint clothMask1 = pxgDefEncodeClothIndex(mId1, primitiveIndex);
                const uint clothFullMask0 =
                    pxgDefEncodeClothIndex(mId0, PXG_DEF_MAX_NB_DEFORMABLE_SURFACE_TRI);
                if (!pxgDefFindNonRigidWgsl(mFilterPairs, mNumFilterPairs,
                        min(clothFullMask0, clothMask1), max(clothFullMask0, clothMask1)) &&
                    !pxgDefFindNonRigidWgsl(mFilterPairs, mNumFilterPairs,
                        min(clothMask0, clothMask1), max(clothMask0, clothMask1)))
                {
                    separation = pxgDefSatIntersect(mTriangle, triangle1,
                        min(mBestDistance, mContactDistance));

                    if (separation < mBestDistance)
                    {
                        mBestDistance = separation;
                        mPrimIndex = primitiveIndex;
                    }
                }
            }
        }
    }

    bool intersectBoxFullWarp(bool hasBox, PxgVec3 mn, PxgVec3 mx)
    {
        if (hasBox)
        {
            return !(mn.x > tMax.x || tMin.x > mx.x || mn.y > tMax.y || tMin.y > mx.y ||
                mn.z > tMax.z || tMin.z > mx.z);
        }
        return false;
    }
};

void pxgDefWriteClothMidphasePairsWgsl(inout PxgDefTriangleLeafBoundMinMaxTraverserWgsl op,
    uint cmIdx, uint triangleIdx, float contactDist, uint stackSize, uint tStackPtr,
    uint midphasePairsNum, uint3 groupThreadId)
{
    const uint MaxNumPairs = 4u;

    const uint mask = pxgBallot(op.mBestDistance < contactDist);

    const uint count = min(countbits(mask), MaxNumPairs);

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
                            uint4(cmIdx, triangleIdx, op.mPrimIndex, 0u));
                    op.mBestDistance = PXG_MAX_REAL;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// femClothMidPhase.cu: pxgDefFemClothTriMeshMidphaseCore, arena form.

void pxgDefFemClothTriMeshMidphaseCoreWgsl(uint cmInputs, uint transformCache, uint gpuShapes,
    uint contactDistance, uint femClothes, uint stackSizeBytes, uint stackPtr,
    uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    const PxgContactManagerInputWgsl npWorkItem =
        pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

    const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
    const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    uint trimeshShapeOff;
    uint clothShapeOff;
    uint trimeshCacheRef;
    uint clothCacheRef;

    if (shape0.particleOrSoftbodyId != 0xffffffffu)
    {
        trimeshShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
        trimeshCacheRef = npWorkItem.transformCacheRef1;
        clothShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
        clothCacheRef = npWorkItem.transformCacheRef0;
    }
    else
    {
        trimeshShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
        trimeshCacheRef = npWorkItem.transformCacheRef0;
        clothShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
        clothCacheRef = npWorkItem.transformCacheRef1;
    }

    const PxgShapeWgsl trimeshShape = pxgArenaLdShapeWgsl(trimeshShapeOff);
    const PxgShapeWgsl clothShape = pxgArenaLdShapeWgsl(clothShapeOff);

    const uint clothId = clothShape.particleOrSoftbodyId;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(femClothes + clothId * 400u);

    const PxsCachedTransformWgsl trimeshTransformCache =
        pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);

    uint triGeomPtr = trimeshShape.hullOrMeshPtrLo;
    uint bv32PackedNodes;
    uint meshVerts;
    uint meshVertsIndices;
    pxgReadTriangleMesh2Wgsl(triGeomPtr, bv32PackedNodes, meshVerts, meshVertsIndices);

    const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
        pxgArenaF(contactDistance + trimeshCacheRef * 4u);

    const uint nbTriangles = cloth.mNbTriangles;
    const uint NbWarps = groupDim.y * gridBlocks;

    const uint vertIndices = cloth.mTriangleVertexIndices;
    const uint triangleVerts = cloth.mPosition_InvMass;

    const PxgTransform trimeshToWorld = trimeshTransformCache.transform;
    const PxgMeshScale trimeshScale = trimeshShape.scale;
    const uint stackSize = stackSizeBytes / 16u;
    const uint tStackPtr = stackPtr;

    const uint numIterations = (nbTriangles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint triangleIdx = globalWarpIdx + it * NbWarps;
        const bool active = triangleIdx < nbTriangles;

        PxgDefTriangleLeafBoundMinMaxTraverserWgsl op;
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.triangleIndex = triangleIdx;
        op.mIsMesh = true;
        op.mId0 = 0xffffffffu;
        op.mId1 = clothId;
        op.mFilterPairs = 0u;
        op.mNumFilterPairs = 0u;
        op.mPrimIndex = 0xffffffffu;
        op.mTriangle.verts[0] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[1] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[2] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.triPlane = pxgDefPlaneFromPoints(pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f));
        op.mTriangle.centroid = pxgVec3(0.f, 0.f, 0.f);
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;

        if (active)
        {
            const uint4 vertInds = pxgArenaLdUint4(vertIndices + triangleIdx * 16u);

            const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.x * 16u));
            const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.y * 16u));
            const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.z * 16u));

            const PxgVec3 v0 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV0),
                trimeshScale.scale, trimeshScale.rotation);
            const PxgVec3 v1 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV1),
                trimeshScale.scale, trimeshScale.rotation);
            const PxgVec3 v2 = pxgShape2Vertex(pxgTransformInvPoint(trimeshToWorld, worldV2),
                trimeshScale.scale, trimeshScale.rotation);

            PxgBounds3 triangleBound = pxgDefTriBoundingBox(v0, v1, v2);
            triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);

            op.tMin = triangleBound.minimum;
            op.tMax = triangleBound.maximum;

            op.mTriangle.verts[0] = v0;
            op.mTriangle.verts[1] = v1;
            op.mTriangle.verts[2] = v2;
            op.mTriangle.triPlane = pxgDefPlaneFromPoints(v0, v1, v2);
            op.mTriangle.centroid = (v0 + v1 + v2) / 3.f;
        }

        pxgDefBv32TreeTraversalWgsl<PxgDefTriangleLeafBoundMinMaxTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, op);

        pxgDefWriteClothMidphasePairsWgsl(op, cmIdx, triangleIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}

void cloth_meshMidphaseGeneratePairsLaunch_WarpBodyWgsl(uint cmInputs, uint transformCache, uint gpuShapes, uint contactDistance, uint femClothes, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgDefFemClothTriMeshMidphaseCoreWgsl(cmInputs, transformCache, gpuShapes, contactDistance,
        femClothes, stackSizeBytes, stackPtr, midphasePairsNum, groupThreadId, groupId, groupDim,
        gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_meshMidphaseGeneratePairsLaunch(
    uint cmInputs,
    uint transformCache,
    uint gpuShapes,
    uint contactDistance,
    uint femClothes,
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
        cloth_meshMidphaseGeneratePairsLaunch_WarpBodyWgsl(cmInputs, transformCache, gpuShapes, contactDistance, femClothes, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// femClothMidPhase.cu: pxgDefFemClothClothMidphaseCore, arena form.

void pxgDefFemClothClothMidphaseCoreWgsl(uint cmInputs, uint transformCache, uint gpuShapes,
    uint contactDistance, uint femClothes, uint filterPairs, uint numFilterPairs,
    uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId,
    uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    PxgShapeWgsl clothShape0;
    PxgShapeWgsl clothShape1;
    uint clothCacheRef0;
    uint clothCacheRef1;
    pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs, cmIdx,
        gpuShapes, clothShape0, clothCacheRef0, clothShape1, clothCacheRef1);

    const PxgFEMClothWgsl cloth0 =
        pxgArenaLdFEMClothWgsl(femClothes + clothShape0.particleOrSoftbodyId * 400u);
    const PxgFEMClothWgsl cloth1 =
        pxgArenaLdFEMClothWgsl(femClothes + clothShape1.particleOrSoftbodyId * 400u);

    const uint meshVerts = cloth1.mPosition_InvMass;
    const uint meshVertsIndices = cloth1.mTriangleVertexIndices;

    const uint bv32PackedNodes = cloth1.mTriMeshDataLo + 16u;

    const float contactDist = pxgArenaF(contactDistance + clothCacheRef0 * 4u) +
        pxgArenaF(contactDistance + clothCacheRef1 * 4u);

    const uint nbTriangles = cloth0.mNbTriangles;
    const uint NbWarps = groupDim.y * gridBlocks;

    const uint vertIndices = cloth0.mTriangleVertexIndices;
    const uint triangleVerts = cloth0.mPosition_InvMass;

    const uint stackSize = stackSizeBytes / 16u;
    const uint tStackPtr = stackPtr;

    const uint numIterations = (nbTriangles + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint triangleIdx = globalWarpIdx + it * NbWarps;
        bool active = triangleIdx < nbTriangles;

        const uint clothMask0 =
            pxgDefEncodeClothIndex(clothShape0.particleOrSoftbodyId, triangleIdx);
        const uint clothFullMask1 = pxgDefEncodeClothIndex(clothShape1.particleOrSoftbodyId,
            PXG_DEF_MAX_NB_DEFORMABLE_SURFACE_TRI);

        if (pxgDefFindNonRigidWgsl(filterPairs, numFilterPairs, min(clothMask0, clothFullMask1),
                max(clothMask0, clothFullMask1)))
        {
            active = false;
        }

        PxgDefTriangleLeafBoundMinMaxTraverserWgsl op;
        op.tMin = pxgVec3(0.f, 0.f, 0.f);
        op.tMax = pxgVec3(0.f, 0.f, 0.f);
        op.mContactDistance = contactDist;
        op.mBestDistance = PXG_MAX_REAL;
        op.triangleIndex = triangleIdx;
        op.mIsMesh = false;
        op.mId0 = clothShape0.particleOrSoftbodyId;
        op.mId1 = clothShape1.particleOrSoftbodyId;
        op.mFilterPairs = filterPairs;
        op.mNumFilterPairs = numFilterPairs;
        op.mPrimIndex = 0xffffffffu;
        op.mTriangle.verts[0] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[1] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.verts[2] = pxgVec3(0.f, 0.f, 0.f);
        op.mTriangle.triPlane = pxgDefPlaneFromPoints(pxgVec3(0.f, 0.f, 0.f),
            pxgVec3(0.f, 0.f, 0.f), pxgVec3(0.f, 0.f, 0.f));
        op.mTriangle.centroid = pxgVec3(0.f, 0.f, 0.f);
        op.meshVerts = meshVerts;
        op.meshVertsIndices = meshVertsIndices;

        if (active)
        {
            const uint4 vertInds = pxgArenaLdUint4(vertIndices + triangleIdx * 16u);

            const PxgVec3 worldV0 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.x * 16u));
            const PxgVec3 worldV1 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.y * 16u));
            const PxgVec3 worldV2 = pxgFloat4ToVec3(pxgArenaLdFloat4(triangleVerts + vertInds.z * 16u));

            PxgBounds3 triangleBound = pxgDefTriBoundingBox(worldV0, worldV1, worldV2);
            triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);

            op.tMin = triangleBound.minimum;
            op.tMax = triangleBound.maximum;

            op.mTriangle.verts[0] = worldV0;
            op.mTriangle.verts[1] = worldV1;
            op.mTriangle.verts[2] = worldV2;
            op.mTriangle.triPlane = pxgDefPlaneFromPoints(worldV0, worldV1, worldV2);
            op.mTriangle.centroid = (worldV0 + worldV1 + worldV2) / 3.f;
        }

        pxgDefBv32TreeTraversalWgsl<PxgDefTriangleLeafBoundMinMaxTraverserWgsl>(bv32PackedNodes,
            warpIdx * PXG_DEF_STACK_SIZE, warpIdx, groupDim.y, active, op);

        pxgDefWriteClothMidphasePairsWgsl(op, cmIdx, triangleIdx, contactDist, stackSize, tStackPtr,
            midphasePairsNum, groupThreadId);
    }
}

void cloth_clothMidphaseGeneratePairsLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint femClothes, uint filterPairs, uint numFilterPairs, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgDefFemClothClothMidphaseCoreWgsl(cmInputs, transformCache, gpuShapes, contactDistance,
        femClothes, filterPairs, numFilterPairs, stackSizeBytes, stackPtr, midphasePairsNum,
        groupThreadId, groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_clothMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint femClothes,
    uint filterPairs,
    uint numFilterPairs,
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
        cloth_clothMidphaseGeneratePairsLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, femClothes, filterPairs, numFilterPairs, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// heightfieldUtil.cuh: heightfieldComputePairs / heightfieldOutputPairs, arena form.

uint pxgDefHeightfieldComputePairsWgsl(uint minColumn, uint maxColumn, uint minRow, uint maxRow,
    uint nbRows, uint nbCols, uint samples, uint miny, uint maxy)
{
    uint nbPairs = 0u;

    const uint columnSpan = maxColumn - minColumn;

    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

    for (uint i = 0u; i < totalNumProcessed; ++i)
    {
        const uint index = i / 2u;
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

            const bool isMaterial1 = (i & 1u) != 0u;
            const uint material =
                isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
            if (material != PXG_HF_MATERIAL_HOLE)
                nbPairs++;
        }
    }

    return nbPairs;
}

void pxgDefHeightfieldOutputPairsWgsl(uint minColumn, uint maxColumn, uint minRow, uint maxRow,
    uint nbRows, uint nbCols, uint samples, uint miny, uint maxy, uint cmInd, uint elementInd,
    uint startOffset, uint size, uint stackPtr)
{
    uint writeIndex = startOffset;
    const uint columnSpan = maxColumn - minColumn;

    const uint totalNumProcessed = (maxRow - minRow) * columnSpan * 2u;

    for (uint i = 0u; i < totalNumProcessed && writeIndex < size; ++i)
    {
        uint triangleIdx = 0xffffffffu;

        const uint index = i / 2u;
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

            const bool isMaterial1 = (i & 1u) != 0u;
            const uint material =
                isMaterial1 ? uint(sample.materialIndex1) : uint(sample.materialIndex0);
            if (material != PXG_HF_MATERIAL_HOLE)
            {
                triangleIdx = isMaterial1 ? ((vertexIndex << 1) + 1u) : (vertexIndex << 1);

                pxgArenaStUint4(stackPtr + writeIndex * 16u,
                    uint4(cmInd, elementInd, triangleIdx, 0u));

                writeIndex++;
            }
        }
    }
}

void pxgDefHeightfieldMidphaseCoreWgsl(PxgTransform heightfieldTransform,
    uint heightfieldShapeOff, uint cmIdx, PxgBounds3 primBound, uint primIdx, bool primActive,
    uint tStackPtr, uint midphasePairsNum, uint stackSize, uint3 groupThreadId)
{
    uint nbPairs = 0u;
    PxgBounds3 localBound = pxgDefBoundsSetEmpty();
    uint nbRows = 0u;
    uint nbCols = 0u;
    uint samples = 0u;
    uint minRow = 0u;
    uint maxRow = 0u;
    uint minColumn = 0u;
    uint maxColumn = 0u;

    if (primActive)
    {
        const PxgShapeWgsl heightfieldShape = pxgArenaLdShapeWgsl(heightfieldShapeOff);

        const float oneOverHeightScale = 1.f / heightfieldShape.scale.scale.y;
        const float oneOverRowScale = 1.f / abs(heightfieldShape.scale.scale.x);
        const float oneOverlColScale = 1.f / abs(heightfieldShape.scale.scale.z);

        localBound = pxgDefBoundsTransformFast(pxgDefTransformGetInverse(heightfieldTransform),
            primBound);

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
        nbRows = pxgArenaU(heightfieldData + 0u);
        nbCols = pxgArenaU(heightfieldData + 4u);
        samples = heightfieldData + 8u;

        if (!(localBound.minimum.x > float(nbRows - 1u)) || (localBound.minimum.z > float(nbCols - 1u))
            || (localBound.maximum.x < 0.f) || (localBound.maximum.z < 0.f))
        {
            minRow = pxgHfGetMinRow(localBound.minimum.x, nbRows);
            maxRow = pxgHfGetMaxRow(localBound.maximum.x, nbRows);
            minColumn = pxgHfGetMinColumn(localBound.minimum.z, nbCols);
            maxColumn = pxgHfGetMaxColumn(localBound.maximum.z, nbCols);

            if ((2u * (maxColumn - minColumn) * (maxRow - minRow)) > 0u)
            {
                nbPairs = pxgDefHeightfieldComputePairsWgsl(minColumn, maxColumn, minRow, maxRow,
                    nbRows, nbCols, samples, uint(localBound.minimum.y), uint(localBound.maximum.y));
            }
        }
    }

    const uint pairOffset = pxgWarpScanAdd(nbPairs) - nbPairs;

    uint validCount = 0u;
    if (groupThreadId.x == (PXG_WARP_SIZE - 1u))
        validCount = pairOffset + nbPairs;
    validCount = pxgShfl(validCount, PXG_WARP_SIZE - 1u);

    uint startIndex = 0xffffffffu;
    if (groupThreadId.x == 0u && validCount > 0u)
        startIndex = pxgArenaAtomicAddU(midphasePairsNum, validCount);

    startIndex = pxgShfl(startIndex, 0u);

    if (nbPairs != 0u && startIndex != 0xffffffffu)
    {
        pxgDefHeightfieldOutputPairsWgsl(minColumn, maxColumn, minRow, maxRow, nbRows, nbCols,
            samples, uint(localBound.minimum.y), uint(localBound.maximum.y), cmIdx, primIdx,
            startIndex + pairOffset, stackSize, tStackPtr);
    }
}

void pxgDefClothHeightfieldMidphaseCoreWgsl(PxgTransform heightfieldTransform,
    uint heightfieldShapeOff, uint cmIdx, PxgBounds3 triangleBound, uint triangleIdx,
    uint numTriangles, uint stackPtr, uint midphasePairsNum, uint stackSize, uint3 groupThreadId)
{
    pxgDefHeightfieldMidphaseCoreWgsl(heightfieldTransform, heightfieldShapeOff, cmIdx,
        triangleBound, triangleIdx, triangleIdx < numTriangles, stackPtr, midphasePairsNum,
        stackSize, groupThreadId);
}

// ---------------------------------------------------------------------------
// cloth_heightfieldMidphaseGeneratePairsLaunch, arena form.

void cloth_heightfieldMidphaseGeneratePairsLaunch_WarpBodyWgsl(uint numNPWorkItems, float toleranceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint clothes, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;

    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;

    const uint warpIndex = groupThreadId.y;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

            uint clothShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
            uint heightfieldShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
            uint clothCacheRef = npWorkItem.transformCacheRef0;
            uint heightfieldCacheRef = npWorkItem.transformCacheRef1;
            if (pxgArenaU(clothShapeOff + 40u) != PXG_GEOMETRY_TRIANGLEMESH)
            {
                const uint tmpShape = clothShapeOff;
                clothShapeOff = heightfieldShapeOff;
                heightfieldShapeOff = tmpShape;
                const uint tmpRef = clothCacheRef;
                clothCacheRef = heightfieldCacheRef;
                heightfieldCacheRef = tmpRef;
            }

            const PxgShapeWgsl clothShape = pxgArenaLdShapeWgsl(clothShapeOff);

            const PxsCachedTransformWgsl heightfieldTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + heightfieldCacheRef * 32u);

            const PxgFEMClothWgsl cloth =
                pxgArenaLdFEMClothWgsl(clothes + clothShape.particleOrSoftbodyId * 400u);

            const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
                pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

            const uint nbTriangles = cloth.mNbTriangles;

            const uint nbIter = (nbTriangles + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            const uint triVertIndices = cloth.mTriangleVertexIndices;
            const uint positions = cloth.mPosition_InvMass;

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex =
                    (workIndex * PXG_WARP_SIZE + groupThreadId.x) % nbThreadsPerCm;

                const uint triangleIdx = wrappedThreadIndex + nbThreadsPerCm * j;

                PxgBounds3 triangleBound = pxgDefBoundsSetEmpty();

                if (triangleIdx < nbTriangles)
                {
                    const uint4 vertIdx = pxgArenaLdUint4(triVertIndices + triangleIdx * 16u);
                    const PxgVec3 worldV0 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(positions + vertIdx.x * 16u));
                    const PxgVec3 worldV1 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(positions + vertIdx.y * 16u));
                    const PxgVec3 worldV2 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(positions + vertIdx.z * 16u));

                    triangleBound = pxgDefTriBoundingBox(worldV0, worldV1, worldV2);
                    triangleBound = pxgDefBoundsFattenFast(triangleBound, contactDist);
                }

                pxgDefClothHeightfieldMidphaseCoreWgsl(heightfieldTransformCache.transform,
                    heightfieldShapeOff, cmIdx, triangleBound,
                    triangleIdx, nbTriangles, stackPtr, midphasePairsNum, stackSizeBytes / 16u,
                    groupThreadId);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_heightfieldMidphaseGeneratePairsLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint clothes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_heightfieldMidphaseGeneratePairsLaunch_WarpBodyWgsl(numNPWorkItems, toleranceLength, cmInputs, transformCache, contactDistance, gpuShapes, clothes, stackPtr, midphasePairsNum, stackSizeBytes, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}


#endif
#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_heightfieldMidphaseGeneratePairsLaunch, arena form.

void sb_heightfieldMidphaseGeneratePairsLaunch_WarpBodyWgsl(uint numNPWorkItems, float toleranceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint softbodies, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;
    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;
    const uint warpIndex = groupThreadId.y;
    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    const uint tStackPtr = stackPtr;
    const uint stackSize = stackSizeBytes / 16u;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            PxgShapeWgsl softbodyShape;
            PxgShapeWgsl heightfieldShape;
            uint softbodyCacheRef;
            uint heightfieldCacheRef;
            pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_HEIGHTFIELD, cmInputs,
                cmIdx, gpuShapes, softbodyShape, softbodyCacheRef, heightfieldShape,
                heightfieldCacheRef);

            const PxsCachedTransformWgsl heightfieldTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + heightfieldCacheRef * 32u);

            const PxgSoftBodyWgsl softbody =
                pxgArenaLdSoftBodyWgsl(softbodies + softbodyShape.particleOrSoftbodyId * 432u);
            const float contactDist = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
                pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

            const uint tetIndices = softbody.mTetIndices;
            const uint tetVerts = softbody.mPosition_InvMass;
            const uint surfaceHint = softbody.mTetMeshSurfaceHint;
            const uint nbTets = softbody.mNumTets;

            const uint nbIter = (nbTets + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            uint heightfieldShapeOff = gpuShapes;
            {
                const PxgContactManagerInputWgsl npWorkItem =
                    pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);
                heightfieldShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
                if (pxgArenaU(gpuShapes + npWorkItem.shapeRef0 * 48u + 40u) ==
                    PXG_GEOMETRY_HEIGHTFIELD)
                {
                    heightfieldShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
                }
            }

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex =
                    (workIndex * PXG_WARP_SIZE + groupThreadId.x) % nbThreadsPerCm;
                const uint tetrahedronIdx = wrappedThreadIndex + nbThreadsPerCm * j;

                PxgBounds3 tetBound = pxgDefBoundsSetEmpty();
                bool primActive = false;
                if (tetrahedronIdx < nbTets)
                {
                    if (pxgArenaLdU8(surfaceHint + tetrahedronIdx) != 0u)
                    {
                        const uint4 tetIdx = pxgArenaLdUint4(tetIndices + tetrahedronIdx * 16u);
                        tetBound = pxgDefBoundsInclude(tetBound,
                            pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.x * 16u)));
                        tetBound = pxgDefBoundsInclude(tetBound,
                            pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.y * 16u)));
                        tetBound = pxgDefBoundsInclude(tetBound,
                            pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.z * 16u)));
                        tetBound = pxgDefBoundsInclude(tetBound,
                            pxgFloat4ToVec3(pxgArenaLdFloat4(tetVerts + tetIdx.w * 16u)));
                        tetBound = pxgDefBoundsFattenFast(tetBound, contactDist);
                        primActive = true;
                    }
                }

                pxgDefHeightfieldMidphaseCoreWgsl(heightfieldTransformCache.transform,
                    heightfieldShapeOff, cmIdx, tetBound, tetrahedronIdx, primActive, tStackPtr,
                    midphasePairsNum, stackSize, groupThreadId);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_heightfieldMidphaseGeneratePairsLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    uint cmInputs,
    uint transformCache,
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
        sb_heightfieldMidphaseGeneratePairsLaunch_WarpBodyWgsl(numNPWorkItems, toleranceLength, cmInputs, transformCache, contactDistance, gpuShapes, softbodies, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// cloth_midphaseVertexHeightfieldLaunch, arena form.

void cloth_midphaseVertexHeightfieldLaunch_WarpBodyWgsl(uint numNPWorkItems, float toleranceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint clothes, uint stackPtr, uint midphasePairsNum, uint stackSizeBytes, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint nbWarpsPerCm = PXG_DEF_HF_NB_WARPS_PER_CM;
    const uint nbWarpsRequired = nbWarpsPerCm * numNPWorkItems;

    const uint nbThreadsPerCm = PXG_DEF_HF_NB_THREADS_PER_CM;

    const uint numWarpPerBlock = groupDim.y;
    const uint totalNumWarps = PXG_DEF_SB_SBMIDPHASE_GRID * numWarpPerBlock;

    const uint warpIndex = groupThreadId.y;

    const uint nbIterationsPerWarps = (nbWarpsRequired + totalNumWarps - 1u) / totalNumWarps;

    for (uint i = 0u; i < nbIterationsPerWarps; ++i)
    {
        const uint workIndex = i + (warpIndex + numWarpPerBlock * groupId.x) * nbIterationsPerWarps;

        if (workIndex < nbWarpsRequired)
        {
            const uint cmIdx = workIndex / nbWarpsPerCm;

            const PxgContactManagerInputWgsl npWorkItem =
                pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

            uint clothShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
            uint heightfieldShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
            uint clothCacheRef = npWorkItem.transformCacheRef0;
            uint heightfieldCacheRef = npWorkItem.transformCacheRef1;
            if (pxgArenaU(clothShapeOff + 40u) != PXG_GEOMETRY_TRIANGLEMESH)
            {
                const uint tmpShape = clothShapeOff;
                clothShapeOff = heightfieldShapeOff;
                heightfieldShapeOff = tmpShape;
                const uint tmpRef = clothCacheRef;
                clothCacheRef = heightfieldCacheRef;
                heightfieldCacheRef = tmpRef;
            }

            const PxsCachedTransformWgsl heightfieldTransformCache =
                pxgArenaLdCachedTransformWgsl(transformCache + heightfieldCacheRef * 32u);

            const PxgShapeWgsl clothShape = pxgArenaLdShapeWgsl(clothShapeOff);
            const PxgFEMClothWgsl cloth =
                pxgArenaLdFEMClothWgsl(clothes + clothShape.particleOrSoftbodyId * 400u);

            const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
                pxgArenaF(contactDistance + heightfieldCacheRef * 4u);

            const uint positions = cloth.mPosition_InvMass;
            const uint nbVerts = cloth.mNbVerts;

            const uint nbIter = (nbVerts + nbThreadsPerCm - 1u) / nbThreadsPerCm;

            const PxgVec3 radiusV = pxgVec3(contactDist, contactDist, contactDist);

            for (uint j = 0u; j < nbIter; ++j)
            {
                const uint wrappedThreadIndex =
                    (workIndex * PXG_WARP_SIZE + groupThreadId.x) % nbThreadsPerCm;

                const uint vertIndex = wrappedThreadIndex + nbThreadsPerCm * j;

                const float4 pos = pxgArenaLdFloat4(positions + vertIndex * 16u);

                const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

                PxgBounds3 triangleBound = pxgDefBoundsSetEmpty();

                triangleBound.minimum = particlePos - radiusV;
                triangleBound.maximum = particlePos + radiusV;

                pxgDefClothHeightfieldMidphaseCoreWgsl(heightfieldTransformCache.transform,
                    heightfieldShapeOff, cmIdx, triangleBound, vertIndex, nbVerts, stackPtr,
                    midphasePairsNum, stackSizeBytes / 16u, groupThreadId);
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_midphaseVertexHeightfieldLaunch(
    uint numNPWorkItems,
    float toleranceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint clothes,
    uint stackPtr,
    uint midphasePairsNum,
    uint stackSizeBytes,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_midphaseVertexHeightfieldLaunch_WarpBodyWgsl(numNPWorkItems, toleranceLength, cmInputs, transformCache, contactDistance, gpuShapes, clothes, stackPtr, midphasePairsNum, stackSizeBytes, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// femClothMidPhase.cu: cloth_midphaseGenerateVertexPairsLaunch, arena form.

void cloth_midphaseGenerateVertexPairsLaunch_WarpBodyWgsl(uint numWorkItems, float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint femClothes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;

    if (cmIdx < numWorkItems)
    {
        PxgShapeWgsl clothShape;
        PxgShapeWgsl rigidShape;
        uint clothCacheRef;
        uint rigidCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TRIANGLEMESH, 0xffffffffu, cmInputs, cmIdx, gpuShapes,
            clothShape, clothCacheRef, rigidShape, rigidCacheRef);

        const uint femClothId = clothShape.particleOrSoftbodyId;

        const PxgFEMClothWgsl femCloth =
            pxgArenaLdFEMClothWgsl(femClothes + femClothId * 400u);

        const uint meshVerts = femCloth.mPosition_InvMass;
        const uint nbVerts = femCloth.mNbVerts;

        const PxgBounds3 aabb = pxgArenaLdBounds3(bounds + rigidCacheRef * 24u);
        const float contactDist = pxgArenaF(contactDistance + clothCacheRef * 4u) +
            pxgArenaF(contactDistance + rigidCacheRef * 4u);

        const float tolerance = contactDist * contactDist;

        const uint idx = groupThreadId.x + groupThreadId.y * PXG_WARP_SIZE +
            groupId.x * groupDim.x * groupDim.y;

        for (uint i = 0u; i < nbVerts; i += groupDim.x * groupDim.y * gridBlocks)
        {
            const uint id = idx + i;

            bool hasHit = false;
            if (id < nbVerts)
            {
                const float4 vertex = pxgArenaLdFloat4(meshVerts + id * 16u);
                const PxgVec3 v = pxgVec3(vertex.x, vertex.y, vertex.z);

                const PxgVec3 closest = pxgDefBoundsClosestPoint(aabb, v);

                hasHit = pxgMagnitudeSquared(closest - v) <= tolerance;
            }

            const uint hitMask = pxgBallot(hasHit);

            if (hitMask != 0u)
            {
                uint prevStackShift = 0xffffffffu;
                const uint validCount = countbits(hitMask);
                if (groupThreadId.x == 0u && validCount > 0u)
                    prevStackShift = pxgArenaAtomicAddU(midphasePairsNum, validCount);

                prevStackShift = pxgShfl(prevStackShift, 0u);

                if (hasHit)
                {
                    const uint offset = pxgWarpScanExclusiveMask(hitMask, groupThreadId.x);
                    pxgArenaStUint4(stackPtr + (prevStackShift + offset) * 16u,
                        uint4(cmIdx, id, 0u, 0u));
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_midphaseGenerateVertexPairsLaunch(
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
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_midphaseGenerateVertexPairsLaunch_WarpBodyWgsl(numWorkItems, tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, femClothes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// softbodyMidPhase.cu: pxgDefClothVertexMeshCore, arena form.

void pxgDefClothVertexMeshCoreWgsl(uint numWorkItems, uint cmInputs, uint transformCache,
    uint bounds, uint contactDistance, uint gpuShapes, uint femClothes, uint stackPtr,
    uint midphasePairsNum, uint stackSize, uint3 groupThreadId, uint3 groupId, uint3 groupDim,
    uint gridBlocks)
{
    const uint warpIdx = groupThreadId.y;
    const uint cmIdx = groupId.y;

    const bool active = cmIdx < numWorkItems;

    uint bv32PackedNodes = 0u;
    uint trimeshVerts = 0u;
    uint trimeshTriIndices = 0u;

    uint positions = 0u;
    uint numVerts = 0u;
    PxgTransform trimeshToWorld = pxgDefTransformIdentity();
    PxgMeshScale trimeshScale = pxgDefMeshScaleIdentity();
    float cDistance = 0.f;

    if (active)
    {
        const PxgContactManagerInputWgsl npWorkItem =
            pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

        const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
        const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

        uint trimeshShapeOff;
        uint clothShapeOff;
        uint trimeshCacheRef;
        uint clothCacheRef;

        if (shape0.particleOrSoftbodyId != 0xffffffffu)
        {
            trimeshShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
            trimeshCacheRef = npWorkItem.transformCacheRef1;
            clothShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
            clothCacheRef = npWorkItem.transformCacheRef0;
        }
        else
        {
            trimeshShapeOff = gpuShapes + npWorkItem.shapeRef0 * 48u;
            trimeshCacheRef = npWorkItem.transformCacheRef0;
            clothShapeOff = gpuShapes + npWorkItem.shapeRef1 * 48u;
            clothCacheRef = npWorkItem.transformCacheRef1;
        }

        const PxgShapeWgsl trimeshShape = pxgArenaLdShapeWgsl(trimeshShapeOff);
        const PxgShapeWgsl clothShape = pxgArenaLdShapeWgsl(clothShapeOff);

        const uint clothId = clothShape.particleOrSoftbodyId;
        const PxgFEMClothWgsl cloth =
            pxgArenaLdFEMClothWgsl(femClothes + clothId * 400u);

        const PxsCachedTransformWgsl trimeshTransformCache =
            pxgArenaLdCachedTransformWgsl(transformCache + trimeshCacheRef * 32u);

        uint triGeomPtr = trimeshShape.hullOrMeshPtrLo;
        pxgReadTriangleMesh2Wgsl(triGeomPtr, bv32PackedNodes, trimeshVerts, trimeshTriIndices);

        trimeshToWorld = trimeshTransformCache.transform;
        trimeshScale = trimeshShape.scale;

        cDistance = pxgArenaF(contactDistance + clothCacheRef * 4u) +
            pxgArenaF(contactDistance + trimeshCacheRef * 4u);

        numVerts = cloth.mNbVerts;
        positions = cloth.mPosition_InvMass;
    }

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;
    const uint NbWarps = groupDim.y * gridBlocks;
    const uint numIterations = (numVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint particleIndex = globalWarpIdx + it * NbWarps;
        const bool iterActive = active && (particleIndex < numVerts);

        const float4 pos = iterActive ? pxgArenaLdFloat4(positions + particleIndex * 16u)
                                      : float4(0.f, 0.f, 0.f, 0.f);

        const PxgVec3 particlePos = pxgVec3(pos.x, pos.y, pos.z);

        const PxgVec3 localParticlePos = pxgShape2Vertex(
            pxgTransformInvPoint(trimeshToWorld, particlePos), trimeshScale.scale,
            trimeshScale.rotation);

        const PxgBounds3 mBox = pxgDefBoundsFromCenterExtents(localParticlePos,
            pxgVec3(cDistance, cDistance, cDistance));

        pxgDefClothParticleTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
            groupDim.y, iterActive, mBox, cmIdx, particleIndex, stackSize, stackPtr,
            midphasePairsNum, trimeshVerts, trimeshTriIndices);
    }
}

void cloth_midphaseVertexMeshLaunch_WarpBodyWgsl(uint numWorkItems, float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint femClothes, uint stackSizeBytes, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    pxgDefClothVertexMeshCoreWgsl(numWorkItems, cmInputs, transformCache, bounds, contactDistance,
        gpuShapes, femClothes, stackPtr, midphasePairsNum, stackSizeBytes / 16u, groupThreadId,
        groupId, groupDim, gridBlocks);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_midphaseVertexMeshLaunch(
    uint numWorkItems,
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint femClothes,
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
        cloth_midphaseVertexMeshLaunch_WarpBodyWgsl(numWorkItems, tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, femClothes, stackSizeBytes, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// softbodyMidPhase.cu: sb_clothVertMidphaseGeneratePairsLaunch, arena form.

void sb_clothVertMidphaseGeneratePairsLaunch_WarpBodyWgsl(float tolerenceLength, uint cmInputs, uint transformCache, uint bounds, uint contactDistance, uint gpuShapes, uint softbodies, uint clothes, uint stackSizeBytes, float nbCollisionPairUpdatesPerTimestep, uint stackPtr, uint midphasePairsNum, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    const uint cmIdx = groupId.y;
    const uint warpIdx = groupThreadId.y;

    const uint stackSize = stackSizeBytes / 16u;

    uint bv32PackedNodes = 0u;
    uint meshVerts = 0u;
    uint meshVertsIndices = 0u;

    bool active = true;
    uint positions = 0u;
    uint nbVerts = 0u;
    float cDistance = 0.f;

    {
        PxgShapeWgsl softbodyShape;
        PxgShapeWgsl clothShape;
        uint softbodyCacheRef;
        uint clothCacheRef;
        pxgDefLoadShapePairWgsl(PXG_GEOMETRY_TETRAHEDRONMESH, PXG_GEOMETRY_TRIANGLEMESH, cmInputs,
            cmIdx, gpuShapes, softbodyShape, softbodyCacheRef, clothShape, clothCacheRef);

        const PxgSoftBodyWgsl softbody =
            pxgArenaLdSoftBodyWgsl(softbodies + softbodyShape.particleOrSoftbodyId * 432u);
        const PxgFEMClothWgsl cloth =
            pxgArenaLdFEMClothWgsl(clothes + clothShape.particleOrSoftbodyId * 400u);

        meshVerts = softbody.mPosition_InvMass;
        meshVertsIndices = softbody.mTetIndices;

        bv32PackedNodes = softbody.mTetMeshDataLo + 16u;

        if (nbCollisionPairUpdatesPerTimestep > 1.f)
        {
            PxgBounds3 clothBB = pxgArenaLdBounds3(bounds + clothCacheRef * 24u);
            const PxgBounds3 softbodyBB = pxgArenaLdBounds3(bounds + softbodyCacheRef * 24u);

            const float cd = pxgArenaF(contactDistance + clothCacheRef * 4u);
            clothBB.minimum = clothBB.minimum + pxgVec3(cd, cd, cd) *
                (nbCollisionPairUpdatesPerTimestep - 1.f);
            clothBB.maximum = clothBB.maximum - pxgVec3(cd, cd, cd) *
                (nbCollisionPairUpdatesPerTimestep - 1.f);

            if (!pxgDefBoundsIntersect(clothBB, softbodyBB))
                active = false;
        }

        cDistance = pxgArenaF(contactDistance + softbodyCacheRef * 4u) +
            pxgArenaF(contactDistance + clothCacheRef * 4u);

        nbVerts = cloth.mNbVerts;
        positions = cloth.mPosition_InvMass;
    }

    const uint globalWarpIdx = warpIdx + groupId.x * groupDim.y;
    const uint NbWarps = groupDim.y * gridBlocks;
    const uint numIterations = (nbVerts + NbWarps - 1u) / NbWarps;

    for (uint it = 0u; it < numIterations; ++it)
    {
        const uint i = globalWarpIdx + it * NbWarps;
        const bool iterActive = active && (i < nbVerts);

        const float4 tPos = iterActive ? pxgArenaLdFloat4(positions + i * 16u)
                                       : float4(0.f, 0.f, 0.f, 0.f);
        const PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);

        const PxgBounds3 mBox =
            pxgDefBoundsFromCenterExtents(pos, pxgVec3(cDistance, cDistance, cDistance));

        pxgDefSoftbodyBoxTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
            groupDim.y, iterActive, mBox, cmIdx, i, stackSize, stackPtr, midphasePairsNum,
            meshVerts, meshVertsIndices);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_clothVertMidphaseGeneratePairsLaunch(
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint bounds,
    uint contactDistance,
    uint gpuShapes,
    uint softbodies,
    uint clothes,
    uint stackSizeBytes,
    float nbCollisionPairUpdatesPerTimestep,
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
        sb_clothVertMidphaseGeneratePairsLaunch_WarpBodyWgsl(tolerenceLength, cmInputs, transformCache, bounds, contactDistance, gpuShapes, softbodies, clothes, stackSizeBytes, nbCollisionPairUpdatesPerTimestep, stackPtr, midphasePairsNum, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// Self / different-cloth vertex-triangle and edge-edge midphase.
//
// The generic `PxgDefClothTreeVertexTraverser` / `...EdgeTraverser` classes
// trigger a Slang WGSL-backend ICE, so the WGSL path uses dedicated,
// non-generic traversal functions that inline the two traverser methods.

float pxgDefDistSqInRestPoseWgsl(uint restVerts, uint restVertexBuffer, uint restVertexIndex,
    uint4 triIndex)
{
    if (restVerts == 0u)
        return PXG_MAX_REAL;

    const PxgVec3 x1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.x * 16u));
    const PxgVec3 x2 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.y * 16u));
    const PxgVec3 x3 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.z * 16u));

    const PxgVec3 x0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVertexBuffer + restVertexIndex * 16u));

    const float d1 = pxgMagnitudeSquared(x1 - x0);
    const float d2 = pxgMagnitudeSquared(x2 - x0);
    const float d3 = pxgMagnitudeSquared(x3 - x0);

    return min(min(d1, d2), d3);
}

float pxgDefDistSqInRestPoseEdgeWgsl(uint restVerts0, uint restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1)
{
    if (restVerts0 == 0u)
        return PXG_MAX_REAL;

    const PxgVec3 e0_x0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex0 * 16u));
    const PxgVec3 e0_x1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex1 * 16u));

    const PxgVec3 e1_x0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex0 * 16u));
    const PxgVec3 e1_x1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex1 * 16u));

    const float d0 = pxgMagnitudeSquared(e0_x0 - e1_x0);
    const float d1 = pxgMagnitudeSquared(e0_x0 - e1_x1);
    const float d2 = pxgMagnitudeSquared(e0_x1 - e1_x0);
    const float d3 = pxgMagnitudeSquared(e0_x1 - e1_x1);

    return min(min(d0, d1), min(d2, d3));
}

float pxgDefMatRestDistSqTriWgsl(uint restVerts, uint restVertexBuffer, uint restVertexIndex,
    uint4 triIndex, float s, float t)
{
    if (restVerts == 0u)
        return PXG_MAX_REAL;

    const PxgVec3 r0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVertexBuffer + restVertexIndex * 16u));
    const PxgVec3 r1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.x * 16u));
    const PxgVec3 r2 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.y * 16u));
    const PxgVec3 r3 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.z * 16u));
    const PxgVec3 rClosest = r1 + (r2 - r1) * s + (r3 - r1) * t;
    return pxgMagnitudeSquared(r0 - rClosest);
}

float pxgDefMatRestDistSqEdgeWgsl(uint restVerts0, uint restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1, float s, float t)
{
    if (restVerts0 == 0u)
        return PXG_MAX_REAL;

    const PxgVec3 r00 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex0 * 16u));
    const PxgVec3 r01 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex1 * 16u));
    const PxgVec3 r10 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex0 * 16u));
    const PxgVec3 r11 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex1 * 16u));
    const PxgVec3 p0 = r00 + (r01 - r00) * s;
    const PxgVec3 p1 = r10 + (r11 - r10) * t;
    return pxgMagnitudeSquared(p0 - p1);
}

bool pxgDefRestSelfPassTriWgsl(uint restVerts, uint restVertexBuffer, uint restVertexIndex,
    uint4 triIndex, float s, float t, float distSq, float filterDistSq, bool speculativeSelf)
{
    if (restVerts == 0u)
        return true;

    const PxgVec3 r0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVertexBuffer + restVertexIndex * 16u));
    const PxgVec3 r1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.x * 16u));
    const PxgVec3 r2 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.y * 16u));
    const PxgVec3 r3 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts + triIndex.z * 16u));

    const float tempRestDistSq = min(min(pxgMagnitudeSquared(r1 - r0), pxgMagnitudeSquared(r2 - r0)),
        pxgMagnitudeSquared(r3 - r0));
    if (tempRestDistSq <= filterDistSq)
        return false;

    if (!speculativeSelf || filterDistSq < 0.0f || distSq <= 2.25f * filterDistSq)
        return true;

    const PxgVec3 rClosest = r1 + (r2 - r1) * s + (r3 - r1) * t;
    const float matRestSq = pxgMagnitudeSquared(r0 - rClosest);
    const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.84f : 0.65f;
    return distSq < ratioCap * matRestSq;
}

bool pxgDefRestSelfPassEdgeWgsl(uint restVerts0, uint restVerts1, uint edge0_vertexIndex0,
    uint edge0_vertexIndex1, uint edge1_vertexIndex0, uint edge1_vertexIndex1, float s, float t,
    float distSq, float filterDistSq, bool speculativeSelf)
{
    if (restVerts0 == 0u)
        return true;

    const PxgVec3 r00 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex0 * 16u));
    const PxgVec3 r01 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts0 + edge0_vertexIndex1 * 16u));
    const PxgVec3 r10 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex0 * 16u));
    const PxgVec3 r11 = pxgFloat4ToVec3(pxgArenaLdFloat4(restVerts1 + edge1_vertexIndex1 * 16u));

    const float d0 = pxgMagnitudeSquared(r00 - r10);
    const float d1 = pxgMagnitudeSquared(r00 - r11);
    const float d2 = pxgMagnitudeSquared(r01 - r10);
    const float d3 = pxgMagnitudeSquared(r01 - r11);
    const float tempRestDistSq = min(min(d0, d1), min(d2, d3));
    if (tempRestDistSq <= filterDistSq)
        return false;

    if (!speculativeSelf || filterDistSq < 0.0f || distSq <= 2.25f * filterDistSq)
        return true;

    const PxgVec3 p0 = r00 + (r01 - r00) * s;
    const PxgVec3 p1 = r10 + (r11 - r10) * t;
    const float matRestSq = pxgMagnitudeSquared(p0 - p1);
    const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.84f : 0.65f;
    return distSq < ratioCap * matRestSq;
}

void pxgDefStFemFemContactWgsl(uint outContactInfo, uint index, uint pairInd0Lo, uint pairInd1,
    uint auxInd)
{
    pxgArenaSetU(outContactInfo + index * 16u + 0u, pairInd0Lo);
    pxgArenaSetU(outContactInfo + index * 16u + 4u, 0u);
    pxgArenaSetU(outContactInfo + index * 16u + 8u, pairInd1);
    pxgArenaSetU(outContactInfo + index * 16u + 12u, auxInd);
}

// Cloth0 vertices traverse the BVH of cloth1 triangles.
void pxgDefClothTreeVertexTraversalWgsl(uint bv32PackedNodes, uint stackBase, uint warpId,
    uint numWarps, bool active, uint contactSize, uint vertexIdx, float contactDist,
    float filterDistSq, uint clothId0, uint clothId1, uint restVerts0, uint triIndices,
    PxgVec3 vertex, uint outContactInfo, uint totalContactCount, uint vertices1, uint restVerts1,
    uint numTriangles)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();
    const float contactDistSq = contactDist * contactDist;
    const bool speculativeSelf = (clothId0 == clothId1) &&
        (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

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
            if (primitiveIdx < numTriangles)
            {
                const uint4 triIdx1 = pxgArenaLdUint4(triIndices + primitiveIdx * 16u);

                if (clothId0 != clothId1 || !(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y ||
                        vertexIdx == triIdx1.z))
                {
                    const PxgVec3 x1 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.x * 16u));
                    const PxgVec3 x2 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.y * 16u));
                    const PxgVec3 x3 =
                        pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.z * 16u));

                    PxgBounds3 bounds;
                    bounds.minimum = x1;
                    bounds.maximum = x1;
                    bounds = pxgDefBoundsInclude(bounds, x2);
                    bounds = pxgDefBoundsInclude(bounds, x3);
                    bounds = pxgDefBoundsFattenFast(bounds, contactDist);
                    if (pxgDefBoundsContains(bounds, vertex))
                    {
                        float s;
                        float t;
                        const PxgVec3 closestPt =
                            pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);

                        const PxgVec3 dir = vertex - closestPt;
                        const float distSq = pxgMagnitudeSquared(dir);

                        if (distSq < contactDistSq)
                        {
                            if (pxgDefRestSelfPassTriWgsl(restVerts1, restVerts0, vertexIdx, triIdx1,
                                    s, t, distSq, filterDistSq, speculativeSelf))
                                intersect = true;
                        }
                    }
                }
            }

            const uint index =
                pxgDefGlobalScanExclusiveSingleWarpScratchWgsl(intersect ? 1u : 0u, 0u);

            if (intersect && index < contactSize)
            {
                const uint auxInd = (clothId0 != clothId1) ? 0x80000000u : 0u;
                pxgDefStFemFemContactWgsl(outContactInfo, index,
                    pxgDefEncodeClothIndex(clothId0, vertexIdx),
                    pxgDefEncodeClothIndex(clothId1, primitiveIdx), auxInd);
            }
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

            bool intersect = false;
            if (hasBox)
            {
                const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
                intersect = pxgMagnitudeSquared(closest - vertex) <= contactDistSq;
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

// Cloth0 edges traverse the BVH of cloth1 edges.
void pxgDefClothTreeEdgeTraversalWgsl(uint bv32PackedNodes, uint stackBase, uint warpId,
    uint numWarps, bool active, uint contactSize, float contactDist, float filterDistSq,
    uint clothId0, uint clothId1, uint restVerts0, PxgVec3 t0p0, PxgVec3 t0p1, PxgVec3 t0p2,
    PxgBounds3 t0_bounds, uint t0_index, uint4 t0_triVertIndices0, uint outContactInfo,
    uint totalContactCount, uint vertices1, uint restVerts1, uint triVertIndices1,
    uint numTriangles)
{
    if (!active)
        return;

    const uint idxInWarp = pxgLaneIndex();
    const uint t0_edgeAuthorship = t0_triVertIndices0.w;
    const float contactDistSq = contactDist * contactDist;
    const bool speculativeSelf = (clothId0 == clothId1) &&
        (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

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

            uint edgeHitMask = 0u;

            if (primitiveIdx < numTriangles && (clothId0 != clothId1 || t0_index > primitiveIdx))
            {
                const uint4 triVertexIdx1 = pxgArenaLdUint4(triVertIndices1 + primitiveIdx * 16u);
                const uint edgeAuthorship1 = triVertexIdx1.w;

                if ((edgeAuthorship1 & 7u) != 0u)
                {
                    const PxgVec3 t1p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.x * 16u));
                    const PxgVec3 t1p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.y * 16u));
                    const PxgVec3 t1p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.z * 16u));

                    PxgBounds3 t1_bounds;
                    t1_bounds.minimum = pxgMinimum(t1p0, pxgMinimum(t1p1, t1p2));
                    t1_bounds.maximum = pxgMaximum(t1p0, pxgMaximum(t1p1, t1p2));

                    if (pxgDefBoundsIntersect(t0_bounds, t1_bounds))
                    {
                        [unroll]
                        for (uint e0 = 0u; e0 < 3u; ++e0)
                        {
                            if (!pxgDefIsType0EdgeActive(t0_edgeAuthorship, e0))
                                continue;

                            const uint e0_v0 = (e0 == 0u) ? t0_triVertIndices0.x : ((e0 == 1u) ? t0_triVertIndices0.y : t0_triVertIndices0.z);
                            const uint e0_v1 = (e0 == 0u) ? t0_triVertIndices0.y : ((e0 == 1u) ? t0_triVertIndices0.z : t0_triVertIndices0.x);
                            const PxgVec3 e0_x0 = (e0 == 0u) ? t0p0 : ((e0 == 1u) ? t0p1 : t0p2);
                            const PxgVec3 e0_x1 = (e0 == 0u) ? t0p1 : ((e0 == 1u) ? t0p2 : t0p0);
                            const PxgVec3 padVec = pxgVec3(contactDist, contactDist, contactDist);
                            const PxgVec3 e0Min = pxgMinimum(e0_x0, e0_x1) - padVec;
                            const PxgVec3 e0Max = pxgMaximum(e0_x0, e0_x1) + padVec;

                            if (e0Max.x < t1_bounds.minimum.x || t1_bounds.maximum.x < e0Min.x ||
                                e0Max.y < t1_bounds.minimum.y || t1_bounds.maximum.y < e0Min.y ||
                                e0Max.z < t1_bounds.minimum.z || t1_bounds.maximum.z < e0Min.z)
                                continue;

                            [unroll]
                            for (uint e1 = 0u; e1 < 3u; ++e1)
                            {
                                if (!pxgDefIsType0EdgeActive(edgeAuthorship1, e1))
                                    continue;

                                const uint e1_v0 = (e1 == 0u) ? triVertexIdx1.x : ((e1 == 1u) ? triVertexIdx1.y : triVertexIdx1.z);
                                const uint e1_v1 = (e1 == 0u) ? triVertexIdx1.y : ((e1 == 1u) ? triVertexIdx1.z : triVertexIdx1.x);

                                const bool sharesVertex = (clothId0 == clothId1) &&
                                    ((e0_v0 == e1_v0) || (e0_v0 == e1_v1) ||
                                        (e0_v1 == e1_v0) || (e0_v1 == e1_v1));
                                if (sharesVertex)
                                    continue;

                                const PxgVec3 e1_x0 = (e1 == 0u) ? t1p0 : ((e1 == 1u) ? t1p1 : t1p2);
                                const PxgVec3 e1_x1 = (e1 == 0u) ? t1p1 : ((e1 == 1u) ? t1p2 : t1p0);
                                const PxgVec3 e1Min = pxgMinimum(e1_x0, e1_x1);
                                const PxgVec3 e1Max = pxgMaximum(e1_x0, e1_x1);

                                if (!(e0Max.x >= e1Min.x && e1Max.x >= e0Min.x &&
                                      e0Max.y >= e1Min.y && e1Max.y >= e0Min.y &&
                                      e0Max.z >= e1Min.z && e1Max.z >= e0Min.z))
                                    continue;

                                float s;
                                float t;
                                float distSq;
                                pxgDefClosestPtLineLine(e0_x0, e0_x1, e1_x0, e1_x1, s, t, distSq);
                                const bool isOutside =
                                    ((s < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                        (s > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
                                        (t < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                        (t > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

                                if (!isOutside && distSq < contactDistSq)
                                {
                                    if (pxgDefRestSelfPassEdgeWgsl(restVerts0, restVerts1,
                                            e0_v0, e0_v1, e1_v0, e1_v1, s, t, distSq,
                                            filterDistSq, speculativeSelf))
                                    {
                                        edgeHitMask |= (1u << (e0 * 3u + e1));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const uint intersectCount = countbits(edgeHitMask);
            const uint index = pxgDefGlobalScanExclusiveSingleWarpCountScratchWgsl(intersectCount,
                0u);

            if (intersectCount != 0u && index < contactSize)
            {
                const uint auxBase = PXG_DEF_PAIR_TYPE_FLAG_MASK |
                    ((clothId0 != clothId1) ? 0x80000000u : 0u);
                const uint pairInd0 = pxgDefEncodeClothIndex(clothId0, t0_index);
                const uint pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIdx);

                uint mask = edgeHitMask;
                uint outIndex = index;
                while (mask != 0u)
                {
                    if (outIndex >= contactSize)
                        break;
                    const uint bit = firstbitlow(mask);
                    mask &= (mask - 1u);
                    const uint e0Idx = bit / 3u;
                    const uint e1Idx = bit - e0Idx * 3u;
                    uint auxInd = (auxBase & ~0x00003fffu) | (e0Idx & 0x00003fffu);
                    auxInd = (auxInd & ~0x1fffc000u) | ((e1Idx & 0x7fffu) << 14u);

                    pxgDefStFemFemContactWgsl(outContactInfo, outIndex, pairInd0, pairInd1, auxInd);
                    ++outIndex;
                }
            }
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

            bool intersect = false;
            if (hasBox)
            {
                PxgBounds3 t1_bounds;
                t1_bounds.minimum = mn;
                t1_bounds.maximum = mx;
                intersect = pxgDefBoundsIntersect(t0_bounds, t1_bounds);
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
                    else if (clothId0 == clothId1 && pxgBv32DataGetPrimitiveStartIndex(childData) >= t0_index)
                        isValidNode = false;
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

// ---------------------------------------------------------------------------
// Self-collision, vertex-triangle (arena form).

void cloth_selfCollisionMidphaseVTLaunch_WarpBodyWgsl(uint maxContacts, uint activeClothes, uint contactDistance, uint clothes, uint clothClothPairs, uint numClothClothPairs, uint updateContactPairs, uint outContactInfo, uint totalContactCount, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint clothId = pxgArenaU(activeClothes + cmIdx * 4u);
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

    if ((cloth.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint numVerts = cloth.mNbVerts;
    const uint warpIdx = groupThreadId.y;

    const uint elementInd = cloth.mElementIndex;
    const uint restPosition = cloth.mRestPosition;
    const float contactDist = pxgArenaF(contactDistance + elementInd * 4u) * 2.f;
    const float filterDistance = cloth.mSelfCollisionFilterDistance;

    const uint meshVerts = cloth.mPosition_InvMass;
    const uint meshVertsIndices = cloth.mTriangleVertexIndices;

    const uint bv32PackedNodes = cloth.mTriMeshDataLo + 16u;

    const bool active = globalWarpIdx < numVerts;

    const PxgVec3 vertex = active
        ? pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + globalWarpIdx * 16u))
        : pxgVec3(0.f, 0.f, 0.f);

    pxgDefClothTreeVertexTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
        groupDim.y, active, maxContacts, globalWarpIdx, contactDist, filterDistance * filterDistance,
        clothId, clothId, restPosition, meshVertsIndices, vertex, outContactInfo, totalContactCount,
        meshVerts, restPosition, cloth.mNbTriangles);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_selfCollisionMidphaseVTLaunch(
    uint maxContacts,
    uint activeClothes,
    uint contactDistance,
    uint clothes,
    uint clothClothPairs,
    uint numClothClothPairs,
    uint updateContactPairs,
    uint outContactInfo,
    uint totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_selfCollisionMidphaseVTLaunch_WarpBodyWgsl(maxContacts, activeClothes, contactDistance, clothes, clothClothPairs, numClothClothPairs, updateContactPairs, outContactInfo, totalContactCount, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// Self-collision, edge-edge (arena form).

void cloth_selfCollisionMidphaseEELaunch_WarpBodyWgsl(uint maxContacts, uint activeClothes, uint contactDistance, uint clothes, uint clothClothPairs, uint numClothClothPairs, uint updateContactPairs, uint outContactInfo, uint totalContactCount, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint clothId = pxgArenaU(activeClothes + cmIdx * 4u);
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

    if ((cloth.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint numTriangles = cloth.mNbTrianglesWithActiveEdges;
    const uint warpIdx = groupThreadId.y;

    const uint elementInd = cloth.mElementIndex;
    const uint restPosition = cloth.mRestPosition;
    const float contactDist = pxgArenaF(contactDistance + elementInd * 4u) * 2.f;
    const float filterDistance = cloth.mSelfCollisionFilterDistance;

    const uint meshVerts = cloth.mPosition_InvMass;
    const uint meshVertsIndices = cloth.mTriangleVertexIndices;

    const uint bv32PackedNodes = cloth.mTriMeshDataLo + 16u;

    const bool active = globalWarpIdx < numTriangles;

    PxgVec3 t0p0 = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 t0p1 = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 t0p2 = pxgVec3(0.f, 0.f, 0.f);
    PxgBounds3 t0_bounds = pxgDefBoundsSetEmpty();
    uint t0_index = 0u;
    uint4 t0_triVertIndices0 = uint4(0u, 0u, 0u, 0u);

    if (active)
    {
        const uint triIdx = pxgArenaU(cloth.mTrianglesWithActiveEdges + globalWarpIdx * 4u);
        t0_triVertIndices0 = pxgArenaLdUint4(meshVertsIndices + triIdx * 16u);
        t0_index = triIdx;

        t0p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + t0_triVertIndices0.x * 16u));
        t0p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + t0_triVertIndices0.y * 16u));
        t0p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(meshVerts + t0_triVertIndices0.z * 16u));

        const uint auth0 = t0_triVertIndices0.w;
        if ((auth0 & 5u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p0);
        if ((auth0 & 3u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p1);
        if ((auth0 & 6u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p2);
        t0_bounds = pxgDefBoundsFattenFast(t0_bounds, contactDist);
    }

    pxgDefClothTreeEdgeTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
        groupDim.y, active, maxContacts, contactDist, filterDistance * filterDistance, clothId,
        clothId, restPosition, t0p0, t0p1, t0p2, t0_bounds, t0_index, t0_triVertIndices0,
        outContactInfo, totalContactCount, meshVerts, restPosition, meshVertsIndices,
        cloth.mNbTriangles);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_selfCollisionMidphaseEELaunch(
    uint maxContacts,
    uint activeClothes,
    uint contactDistance,
    uint clothes,
    uint clothClothPairs,
    uint numClothClothPairs,
    uint updateContactPairs,
    uint outContactInfo,
    uint totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_selfCollisionMidphaseEELaunch_WarpBodyWgsl(maxContacts, activeClothes, contactDistance, clothes, clothClothPairs, numClothClothPairs, updateContactPairs, outContactInfo, totalContactCount, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// Different-cloth, vertex-triangle (arena form).

void cloth_differentClothCollisionVTLaunch_WarpBodyWgsl(uint maxContacts, float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint femClothes, uint clothClothPairs, uint numClothClothPairs, uint updateContactPairs, uint outContactInfo, uint totalContactCount, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    const PxgContactManagerInputWgsl npWorkItem =
        pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

    const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
    const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    const uint clothId0 = shape0.particleOrSoftbodyId;
    const uint clothId1 = shape1.particleOrSoftbodyId;

    const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(femClothes + clothId0 * 400u);
    const PxgFEMClothWgsl cloth1 = pxgArenaLdFEMClothWgsl(femClothes + clothId1 * 400u);

    const float contactDist = pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);

    const uint numVertices0 = cloth0.mNbVerts;
    const uint numVertices1 = cloth1.mNbVerts;

    const bool active = globalWarpIdx < numVertices0 + numVertices1;

    const bool isCloth0 = globalWarpIdx < numVertices0;

    const uint vertexIndex = isCloth0 ? globalWarpIdx : globalWarpIdx - numVertices0;

    const int mask = int(!isCloth0);
    const uint myClothId = uint(mask * int(clothId1 - clothId0) + int(clothId0));
    const uint otherClothId = uint(mask * int(clothId0 - clothId1) + int(clothId1));

    const PxgFEMClothWgsl myCloth = isCloth0 ? cloth0 : cloth1;
    const PxgFEMClothWgsl otherCloth = isCloth0 ? cloth1 : cloth0;

    const uint otherVerts = otherCloth.mPosition_InvMass;
    const uint otherTriIndices = otherCloth.mTriangleVertexIndices;

    const uint bv32PackedNodes = otherCloth.mTriMeshDataLo + 16u;

    const uint verts0 = myCloth.mPosition_InvMass;

    const PxgVec3 vertex = active
        ? pxgFloat4ToVec3(pxgArenaLdFloat4(verts0 + vertexIndex * 16u))
        : pxgVec3(0.f, 0.f, 0.f);

    pxgDefClothTreeVertexTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
        groupDim.y, active, maxContacts, vertexIndex, contactDist, 0.0f, myClothId, otherClothId, 0u,
        otherTriIndices, vertex, outContactInfo, totalContactCount, otherVerts, 0u,
        otherCloth.mNbTriangles);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_differentClothCollisionVTLaunch(
    uint maxContacts,
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint femClothes,
    uint clothClothPairs,
    uint numClothClothPairs,
    uint updateContactPairs,
    uint outContactInfo,
    uint totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_differentClothCollisionVTLaunch_WarpBodyWgsl(maxContacts, tolerenceLength, cmInputs, transformCache, contactDistance, gpuShapes, femClothes, clothClothPairs, numClothClothPairs, updateContactPairs, outContactInfo, totalContactCount, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// Different-cloth, edge-edge (arena form).

void cloth_differentClothCollisionEELaunch_WarpBodyWgsl(uint maxContacts, float tolerenceLength, uint cmInputs, uint transformCache, uint contactDistance, uint gpuShapes, uint femClothes, uint clothClothPairs, uint numClothClothPairs, uint updateContactPairs, uint outContactInfo, uint totalContactCount, uint3 groupThreadId, uint3 groupId, uint3 groupDim, uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    const uint cmIdx = groupId.y;
    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const uint warpIdx = groupThreadId.y;

    const PxgContactManagerInputWgsl npWorkItem =
        pxgArenaLdContactManagerInputWgsl(cmInputs + cmIdx * 16u);

    const PxgShapeWgsl shape0 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef0 * 48u);
    const PxgShapeWgsl shape1 = pxgArenaLdShapeWgsl(gpuShapes + npWorkItem.shapeRef1 * 48u);

    const uint clothId0 = shape0.particleOrSoftbodyId;
    const uint clothId1 = shape1.particleOrSoftbodyId;

    const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(femClothes + clothId0 * 400u);
    const PxgFEMClothWgsl cloth1 = pxgArenaLdFEMClothWgsl(femClothes + clothId1 * 400u);

    const float contactDist = pxgArenaF(contactDistance + npWorkItem.transformCacheRef0 * 4u) +
        pxgArenaF(contactDistance + npWorkItem.transformCacheRef1 * 4u);

    const uint numTriangles0 = cloth0.mNbTrianglesWithActiveEdges;
    const uint numTriangles1 = cloth1.mNbTrianglesWithActiveEdges;

    const bool active = globalWarpIdx < min(numTriangles0, numTriangles1);

    const bool isCloth0 = numTriangles0 <= numTriangles1;

    const int mask = int(!isCloth0);
    const uint myClothId = uint(mask * int(clothId1 - clothId0) + int(clothId0));
    const uint otherClothId = uint(mask * int(clothId0 - clothId1) + int(clothId1));

    const PxgFEMClothWgsl myCloth = isCloth0 ? cloth0 : cloth1;
    const PxgFEMClothWgsl otherCloth = isCloth0 ? cloth1 : cloth0;

    const uint otherVerts = otherCloth.mPosition_InvMass;
    const uint otherTriIndices = otherCloth.mTriangleVertexIndices;

    const uint bv32PackedNodes = otherCloth.mTriMeshDataLo + 16u;

    const uint verts0 = myCloth.mPosition_InvMass;

    PxgVec3 t0p0 = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 t0p1 = pxgVec3(0.f, 0.f, 0.f);
    PxgVec3 t0p2 = pxgVec3(0.f, 0.f, 0.f);
    PxgBounds3 t0_bounds = pxgDefBoundsSetEmpty();
    uint t0_index = 0u;
    uint4 t0_triVertIndices0 = uint4(0u, 0u, 0u, 0u);

    if (active)
    {
        const uint triIdx = pxgArenaU(myCloth.mTrianglesWithActiveEdges + globalWarpIdx * 4u);
        t0_triVertIndices0 = pxgArenaLdUint4(myCloth.mTriangleVertexIndices + triIdx * 16u);
        t0_index = triIdx;

        t0p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(verts0 + t0_triVertIndices0.x * 16u));
        t0p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(verts0 + t0_triVertIndices0.y * 16u));
        t0p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(verts0 + t0_triVertIndices0.z * 16u));

        const uint auth0 = t0_triVertIndices0.w;
        if ((auth0 & 5u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p0);
        if ((auth0 & 3u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p1);
        if ((auth0 & 6u) != 0u) t0_bounds = pxgDefBoundsInclude(t0_bounds, t0p2);
        t0_bounds = pxgDefBoundsFattenFast(t0_bounds, contactDist);
    }

    pxgDefClothTreeEdgeTraversalWgsl(bv32PackedNodes, warpIdx * PXG_DEF_STACK_SIZE, warpIdx,
        groupDim.y, active, maxContacts, contactDist, 0.0f, myClothId, otherClothId, 0u, t0p0, t0p1,
        t0p2, t0_bounds, t0_index, t0_triVertIndices0, outContactInfo, totalContactCount, otherVerts,
        0u, otherTriIndices, otherCloth.mNbTriangles);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_differentClothCollisionEELaunch(
    uint maxContacts,
    float tolerenceLength,
    uint cmInputs,
    uint transformCache,
    uint contactDistance,
    uint gpuShapes,
    uint femClothes,
    uint clothClothPairs,
    uint numClothClothPairs,
    uint updateContactPairs,
    uint outContactInfo,
    uint totalContactCount,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim,
    uint gridBlocks)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_differentClothCollisionEELaunch_WarpBodyWgsl(maxContacts, tolerenceLength, cmInputs, transformCache, contactDistance, gpuShapes, femClothes, clothClothPairs, numClothClothPairs, updateContactPairs, outContactInfo, totalContactCount, uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim, gridBlocks);
    }
}

// ---------------------------------------------------------------------------
// OGC Persistent Per-Vertex Dirty-Region Incremental BV32 Midphase (WGSL + SPIR-V)

void pxgDefOgcDirtyVertexTraversalWgsl(uint bv32PackedNodes, uint contactSize, uint vertexIdx,
    float contactDist, float bv32Dist, float filterDistSq, uint clothId0, uint clothId1,
    uint restVerts0, uint triIndices, PxgVec3 vertex, uint outContactInfo, uint totalContactCount,
    uint vertices1, uint restVerts1, uint numTriangles)
{
    const uint idxInWarp = pxgLaneIndex();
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
            if (primitiveIdx < numTriangles)
            {
                const uint4 triIdx1 = pxgArenaLdUint4(triIndices + primitiveIdx * 16u);
                if (clothId0 != clothId1 || !(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y || vertexIdx == triIdx1.z))
                {
                    const PxgVec3 x1 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.x * 16u));
                    const PxgVec3 x2 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.y * 16u));
                    const PxgVec3 x3 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triIdx1.z * 16u));

                    PxgBounds3 bounds;
                    bounds.minimum = x1;
                    bounds.maximum = x1;
                    bounds = pxgDefBoundsInclude(bounds, x2);
                    bounds = pxgDefBoundsInclude(bounds, x3);
                    bounds = pxgDefBoundsFattenFast(bounds, contactDist);
                    if (pxgDefBoundsContains(bounds, vertex))
                    {
                        float s;
                        float t;
                        const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);
                        const PxgVec3 dir = vertex - closestPt;
                        const float distSq = pxgMagnitudeSquared(dir);

                        if (distSq < contactDist * contactDist)
                        {
                            if (clothId0 != clothId1)
                            {
                                intersect = true;
                            }
                            else
                            {
                                const bool speculativeSelf = (contactDist * contactDist) > max(1.96f * filterDistSq, 1.0e-8f);
                                if (pxgDefRestSelfPassTriWgsl(restVerts1, restVerts0, vertexIdx, triIdx1, s, t, distSq, filterDistSq, speculativeSelf))
                                    intersect = true;
                            }
                        }
                    }
                }
            }

            const uint index = pxgDefGlobalScanExclusiveSingleWarpScratchWgsl(intersect ? 1u : 0u, 0u);
            if (intersect && index < contactSize)
            {
                const uint auxInd = (clothId0 != clothId1) ? 0x80000000u : 0u;
                pxgDefStFemFemContactWgsl(outContactInfo, index,
                    pxgDefEncodeClothIndex(clothId0, vertexIdx),
                    pxgDefEncodeClothIndex(clothId1, primitiveIdx), auxInd);
            }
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

            bool intersect = false;
            if (hasBox)
            {
                const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
                intersect = pxgMagnitudeSquared(closest - vertex) <= bv32Dist * bv32Dist;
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

void pxgDefOgcDirtyTriTraversalWgsl(uint bv32PackedNodes, uint contactSize, float contactDist,
    float filterDistSq, uint clothId0, uint clothId1, uint vb1, uint restVerts0, PxgVec3 t0p0,
    PxgVec3 t0p1, PxgVec3 t0p2, PxgBounds3 t0_bounds, PxgBounds3 t0_bv32_bounds, uint t0_index,
    uint4 t0_triVertIndices0, uint ogcVertDirtyStamp, uint dirtyStamp, uint outVtContactInfo,
    uint outEeContactInfo, uint vertices1, uint restVerts1, uint triVertIndices1, uint numTriangles)
{
    const uint idxInWarp = pxgLaneIndex();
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

            uint revVerts[3];
            uint revCount = 0u;
            uint2 localEdgeIndices[9];
            uint eeCount = 0u;

            if (primitiveIdx < numTriangles && (clothId0 != clothId1 || t0_index != primitiveIdx))
            {
                const uint4 triVertexIdx1 = pxgArenaLdUint4(triVertIndices1 + primitiveIdx * 16u);
                const uint edgeAuthorship1 = triVertexIdx1.w;
                const uint t0_edgeAuthorship = t0_triVertIndices0.w;

                const bool needRevVert = (edgeAuthorship1 & (0x7u << PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS)) != 0u;
                const bool needEE = ((edgeAuthorship1 & 7u) != 0u) && ((t0_edgeAuthorship & 7u) != 0u);

                if (needRevVert || needEE)
                {
                    const PxgVec3 t1p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.x * 16u));
                    const PxgVec3 t1p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.y * 16u));
                    const PxgVec3 t1p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(vertices1 + triVertexIdx1.z * 16u));

                    PxgBounds3 t1_bounds;
                    t1_bounds.minimum = t1p0;
                    t1_bounds.maximum = t1p0;
                    t1_bounds = pxgDefBoundsInclude(t1_bounds, t1p1);
                    t1_bounds = pxgDefBoundsInclude(t1_bounds, t1p2);

                    if (pxgDefBoundsIntersect(t0_bounds, t1_bounds))
                    {
                        const float contactDistSq = contactDist * contactDist;
                        const bool speculativeSelf = (clothId0 == clothId1) &&
                            (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

                        if (needRevVert)
                        {
                            for (uint k = 0u; k < 3u; ++k)
                            {
                                if ((edgeAuthorship1 & (1u << (PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS + k))) != 0u)
                                {
                                    const uint vCand = (k == 0u) ? triVertexIdx1.x : ((k == 1u) ? triVertexIdx1.y : triVertexIdx1.z);
                                    if (pxgArenaU(ogcVertDirtyStamp + (vb1 + vCand) * 4u) != dirtyStamp &&
                                        (clothId0 != clothId1 || (vCand != t0_triVertIndices0.x && vCand != t0_triVertIndices0.y && vCand != t0_triVertIndices0.z)))
                                    {
                                        const PxgVec3 pCand = (k == 0u) ? t1p0 : ((k == 1u) ? t1p1 : t1p2);
                                        if (pxgDefBoundsContains(t0_bounds, pCand))
                                        {
                                            float s;
                                            float t;
                                            const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(pCand, t0p0, t0p1, t0p2, s, t);
                                            const float distSq = pxgMagnitudeSquared(pCand - closestPt);
                                            if (distSq < contactDistSq)
                                            {
                                                bool pass = true;
                                                if (clothId0 == clothId1)
                                                {
                                                    pass = pxgDefRestSelfPassTriWgsl(restVerts0, restVerts1, vCand, t0_triVertIndices0, s, t, distSq, filterDistSq, speculativeSelf);
                                                }
                                                if (pass && revCount < 3u)
                                                {
                                                    revVerts[revCount] = vCand;
                                                    ++revCount;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (needEE)
                        {
                            const bool t1Dirty =
                                (pxgArenaU(ogcVertDirtyStamp + (vb1 + triVertexIdx1.x) * 4u) == dirtyStamp) ||
                                (pxgArenaU(ogcVertDirtyStamp + (vb1 + triVertexIdx1.y) * 4u) == dirtyStamp) ||
                                (pxgArenaU(ogcVertDirtyStamp + (vb1 + triVertexIdx1.z) * 4u) == dirtyStamp);

                            const bool eeProceed = (clothId0 == clothId1)
                                ? (!t1Dirty || (t0_index > primitiveIdx))
                                : (!t1Dirty || (clothId0 < clothId1));

                            if (eeProceed)
                            {
                                for (uint e1 = 0u; e1 < 3u; ++e1)
                                {
                                    if (pxgDefIsType0EdgeActive(edgeAuthorship1, e1))
                                    {
                                        const uint e1_v0 = (e1 == 0u) ? triVertexIdx1.x : ((e1 == 1u) ? triVertexIdx1.y : triVertexIdx1.z);
                                        const uint e1_v1 = (e1 == 0u) ? triVertexIdx1.y : ((e1 == 1u) ? triVertexIdx1.z : triVertexIdx1.x);
                                        const PxgVec3 e1_x0 = (e1 == 0u) ? t1p0 : ((e1 == 1u) ? t1p1 : t1p2);
                                        const PxgVec3 e1_x1 = (e1 == 0u) ? t1p1 : ((e1 == 1u) ? t1p2 : t1p0);
                                        const PxgVec3 e1Min = pxgVec3(min(e1_x0.x, e1_x1.x), min(e1_x0.y, e1_x1.y), min(e1_x0.z, e1_x1.z));
                                        const PxgVec3 e1Max = pxgVec3(max(e1_x0.x, e1_x1.x), max(e1_x0.y, e1_x1.y), max(e1_x0.z, e1_x1.z));

                                        for (uint e0 = 0u; e0 < 3u; ++e0)
                                        {
                                            if (pxgDefIsType0EdgeActive(t0_edgeAuthorship, e0))
                                            {
                                                const uint e0_v0 = (e0 == 0u) ? t0_triVertIndices0.x : ((e0 == 1u) ? t0_triVertIndices0.y : t0_triVertIndices0.z);
                                                const uint e0_v1 = (e0 == 0u) ? t0_triVertIndices0.y : ((e0 == 1u) ? t0_triVertIndices0.z : t0_triVertIndices0.x);

                                                const bool sharesVertex = (clothId0 == clothId1) &&
                                                    ((e0_v0 == e1_v0) || (e0_v0 == e1_v1) ||
                                                        (e0_v1 == e1_v0) || (e0_v1 == e1_v1));

                                                if (!sharesVertex)
                                                {
                                                    const PxgVec3 ea0 = (e0 == 0u) ? t0p0 : ((e0 == 1u) ? t0p1 : t0p2);
                                                    const PxgVec3 ea1 = (e0 == 0u) ? t0p1 : ((e0 == 1u) ? t0p2 : t0p0);
                                                    const PxgVec3 e0Min = pxgVec3(min(ea0.x, ea1.x), min(ea0.y, ea1.y), min(ea0.z, ea1.z));
                                                    const PxgVec3 e0Max = pxgVec3(max(ea0.x, ea1.x), max(ea0.y, ea1.y), max(ea0.z, ea1.z));

                                                    if (e0Max.x + contactDist >= e1Min.x && e1Max.x + contactDist >= e0Min.x &&
                                                        e0Max.y + contactDist >= e1Min.y && e1Max.y + contactDist >= e0Min.y &&
                                                        e0Max.z + contactDist >= e1Min.z && e1Max.z + contactDist >= e0Min.z)
                                                    {
                                                        float s;
                                                        float t;
                                                        float distSq;
                                                        pxgDefClosestPtLineLine(ea0, ea1, e1_x0, e1_x1, s, t, distSq);
                                                        const bool isOutside =
                                                            ((s < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                                                (s > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
                                                                (t < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                                                (t > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

                                                        if (!isOutside && distSq < contactDistSq)
                                                        {
                                                            bool passEE = true;
                                                            if (clothId0 == clothId1)
                                                            {
                                                                passEE = pxgDefRestSelfPassEdgeWgsl(restVerts0, restVerts1, e0_v0, e0_v1, e1_v0, e1_v1, s, t, distSq, filterDistSq, speculativeSelf);
                                                            }
                                                            if (passEE && eeCount < 9u)
                                                            {
                                                                localEdgeIndices[eeCount] = uint2(e0, e1);
                                                                ++eeCount;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const uint vtIndex = pxgDefGlobalScanExclusiveSingleWarpCountScratchWgsl(revCount, 0u);
            if (revCount != 0u && vtIndex < contactSize)
            {
                const uint auxInd = (clothId0 != clothId1) ? 0x80000000u : 0u;
                const uint pairInd1 = pxgDefEncodeClothIndex(clothId0, t0_index);
                for (uint k = 0u; k < revCount; ++k)
                {
                    const uint outIndex = vtIndex + k;
                    if (outIndex < contactSize)
                    {
                        pxgDefStFemFemContactWgsl(outVtContactInfo, outIndex,
                            pxgDefEncodeClothIndex(clothId1, revVerts[k]), pairInd1, auxInd);
                    }
                }
            }

            const uint eeIndex = pxgDefGlobalScanExclusiveSingleWarpCountScratchWgsl(eeCount, 1u);
            if (eeCount != 0u && eeIndex < contactSize)
            {
                const uint auxBase = PXG_DEF_PAIR_TYPE_FLAG_MASK | ((clothId0 != clothId1) ? 0x80000000u : 0u);
                const uint pairInd0 = pxgDefEncodeClothIndex(clothId0, t0_index);
                const uint pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIdx);
                for (uint localIndex = 0u; localIndex < eeCount; ++localIndex)
                {
                    const uint outIndex = eeIndex + localIndex;
                    if (outIndex < contactSize)
                    {
                        const uint2 auxIndices = localEdgeIndices[localIndex];
                        uint auxInd = (auxBase & ~0x00003fffu) | (auxIndices.x & 0x00003fffu);
                        auxInd = (auxInd & ~0x1fffc000u) | ((auxIndices.y & 0x7fffu) << 14u);
                        pxgDefStFemFemContactWgsl(outEeContactInfo, outIndex, pairInd0, pairInd1, auxInd);
                    }
                }
            }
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

            bool intersect = false;
            if (hasBox)
            {
                PxgBounds3 t1_bounds;
                t1_bounds.minimum = mn;
                t1_bounds.maximum = mx;
                intersect = pxgDefBoundsIntersect(t0_bv32_bounds, t1_bounds);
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

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcDirtyMidphaseVTLaunch(
    uint maxContacts,
    uint nbActiveCloths,
    uint activeClothes,
    uint clothes,
    uint ogcClothInfo,
    uint ogcDirtyMeta,
    uint ogcDirtyVerts,
    uint updateContactPairs,
    uint outVtContactInfo,
    uint vtTotalContactCount,
    uint3 groupId : SV_GroupID,
    uint gridDimX)
{
    if (pxgArenaLdU8(updateContactPairs) != 2u)
        return;

    const uint nDirty = pxgArenaU(ogcDirtyMeta + 0u);
    const float dRefit = asfloat(pxgArenaU(ogcDirtyMeta + 4u));
    const float epochDt = asfloat(pxgArenaU(ogcDirtyMeta + 12u));
    for (uint w = groupId.x; w < nDirty; w += gridDimX)
    {
        const uint packed = pxgArenaU(ogcDirtyVerts + w * 4u);
        const uint clothId0 = packed >> 20u;
        const uint vertexIdx = packed & 0xfffffu;
        const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(clothes + clothId0 * 400u);
        const bool disableSelf0 = (cloth0.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u;
        const float4 info0 = pxgArenaLdFloat4(ogcClothInfo + clothId0 * 16u);
        const float filterDist = cloth0.mSelfCollisionFilterDistance;
        const PxgVec3 vertex = pxgFloat4ToVec3(pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertexIdx * 16u));
        const uint velBuf0 = pxgArenaU(clothes + clothId0 * 400u + 8u);
        const float3 v0 = pxgArenaLdFloat4(velBuf0 + vertexIdx * 16u).xyz;
        const float vPad = min(max(0.0f, 1.25f * length(v0) * epochDt - 0.015f), 0.055f);

        for (uint cIdx = 0u; cIdx < nbActiveCloths; ++cIdx)
        {
            const uint clothId1 = pxgArenaU(activeClothes + cIdx * 4u);
            if (clothId0 == clothId1 && disableSelf0)
                continue;
            const PxgFEMClothWgsl cloth1 = (clothId1 == clothId0) ? cloth0 : pxgArenaLdFEMClothWgsl(clothes + clothId1 * 400u);
            const float4 info1 = (clothId1 == clothId0) ? info0 : pxgArenaLdFloat4(ogcClothInfo + clothId1 * 16u);
            const float contactDist = (clothId0 == clothId1) ? info0.z : (0.5f * (info0.z + info1.z));
            const float localContactDist = contactDist + vPad;
            const uint bv32PackedNodes = cloth1.mTriMeshDataLo + 16u;

            pxgDefOgcDirtyVertexTraversalWgsl(bv32PackedNodes, maxContacts, vertexIdx,
                localContactDist, localContactDist + dRefit, filterDist * filterDist,
                clothId0, clothId1, cloth0.mRestPosition, cloth1.mTriangleVertexIndices,
                vertex, outVtContactInfo, vtTotalContactCount, cloth1.mPosition_InvMass,
                cloth1.mRestPosition, cloth1.mNbTriangles);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcDirtyMidphaseTriLaunch(
    uint maxContacts,
    uint nbActiveCloths,
    uint activeClothes,
    uint clothes,
    uint ogcVertBase,
    uint ogcClothInfo,
    uint ogcVertDirtyStamp,
    uint ogcDirtyMeta,
    uint ogcDirtyTris,
    uint outVtContactInfo,
    uint vtTotalContactCount,
    uint outEeContactInfo,
    uint eeTotalContactCount,
    uint dirtyStamp,
    uint updateContactPairs,
    uint3 groupId : SV_GroupID,
    uint gridDimX)
{
    if (pxgArenaLdU8(updateContactPairs) != 2u)
        return;

    const uint nDirtyTris = pxgArenaU(ogcDirtyMeta + 16u);
    const float dRefit = asfloat(pxgArenaU(ogcDirtyMeta + 4u));
    const float epochDt = asfloat(pxgArenaU(ogcDirtyMeta + 12u));
    for (uint w = groupId.x; w < nDirtyTris; w += gridDimX)
    {
        const uint packed = pxgArenaU(ogcDirtyTris + w * 4u);
        const uint clothId0 = packed >> 20u;
        const uint t0 = packed & 0xfffffu;
        const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(clothes + clothId0 * 400u);
        const bool disableSelf0 = (cloth0.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u;
        const float4 info0 = pxgArenaLdFloat4(ogcClothInfo + clothId0 * 16u);
        const float filterDist = cloth0.mSelfCollisionFilterDistance;
        const uint4 tri0 = pxgArenaLdUint4(cloth0.mTriangleVertexIndices + t0 * 16u);
        const PxgVec3 t0p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(cloth0.mPosition_InvMass + tri0.x * 16u));
        const PxgVec3 t0p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(cloth0.mPosition_InvMass + tri0.y * 16u));
        const PxgVec3 t0p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(cloth0.mPosition_InvMass + tri0.z * 16u));
        const uint velBuf0 = pxgArenaU(clothes + clothId0 * 400u + 8u);
        const float3 v0 = pxgArenaLdFloat4(velBuf0 + tri0.x * 16u).xyz;
        const float3 v1 = pxgArenaLdFloat4(velBuf0 + tri0.y * 16u).xyz;
        const float3 v2 = pxgArenaLdFloat4(velBuf0 + tri0.z * 16u).xyz;
        const float vTriMax = max(length(v0), max(length(v1), length(v2)));
        const float vPad = min(max(0.0f, 1.25f * vTriMax * epochDt - 0.015f), 0.055f);
        PxgBounds3 baseTriBox;
        baseTriBox.minimum = t0p0;
        baseTriBox.maximum = t0p0;
        baseTriBox = pxgDefBoundsInclude(baseTriBox, t0p1);
        baseTriBox = pxgDefBoundsInclude(baseTriBox, t0p2);

        for (uint cIdx = 0u; cIdx < nbActiveCloths; ++cIdx)
        {
            const uint clothId1 = pxgArenaU(activeClothes + cIdx * 4u);
            if (clothId0 == clothId1 && disableSelf0)
                continue;
            const PxgFEMClothWgsl cloth1 = (clothId1 == clothId0) ? cloth0 : pxgArenaLdFEMClothWgsl(clothes + clothId1 * 400u);
            const float4 info1 = (clothId1 == clothId0) ? info0 : pxgArenaLdFloat4(ogcClothInfo + clothId1 * 16u);
            const uint vb1 = pxgArenaU(ogcVertBase + clothId1 * 4u);
            const float contactDist = (clothId0 == clothId1) ? info0.z : (0.5f * (info0.z + info1.z));
            const float localContactDist = contactDist + vPad;
            const PxgBounds3 t0_bounds = pxgDefBoundsFattenFast(baseTriBox, localContactDist);
            const PxgBounds3 t0_bv32_bounds = pxgDefBoundsFattenFast(t0_bounds, dRefit);
            const uint bv32PackedNodes = cloth1.mTriMeshDataLo + 16u;

            pxgDefOgcDirtyTriTraversalWgsl(bv32PackedNodes, maxContacts, localContactDist,
                filterDist * filterDist, clothId0, clothId1, vb1, cloth0.mRestPosition,
                t0p0, t0p1, t0p2, t0_bounds, t0_bv32_bounds, t0, tri0, ogcVertDirtyStamp, dirtyStamp,
                outVtContactInfo, outEeContactInfo, cloth1.mPosition_InvMass,
                cloth1.mRestPosition, cloth1.mTriangleVertexIndices, cloth1.mNbTriangles);
        }
    }
}
#else
uint pxgDefBv32DataIsLeaf(PxgBV32DataPacked node, uint index) { return node.mData[index] & 1u; }
uint pxgDefBv32DataNbPrimitives(PxgBV32DataPacked node, uint index) { return (node.mData[index] >> 1u) & 63u; }
uint pxgDefBv32DataPrimStart(PxgBV32DataPacked node, uint index) { return node.mData[index] >> 7u; }
uint pxgDefBv32DataChildOffset(PxgBV32DataPacked node, uint index) { return node.mData[index] >> 11u; }

void pxgDefOgcDirtyVertexTraversal(PxgBV32DataPacked* bv32PackedNodes, uint contactSize, uint vertexIdx,
    float contactDist, float bv32Dist, float filterDistSq, uint clothId0, uint clothId1,
    float4* restVerts0, uint4* triIndices, PxgVec3 vertex, PxgDefFemFemContactInfo* outContactInfo,
    uint* totalContactCount, float4* vertices1, float4* restVerts1, uint numTriangles)
{
    const uint idxInWarp = WaveGetLaneIndex();
    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        const PxgBV32DataPacked node = bv32PackedNodes[currentNodeIndex >> 6];
        const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;
        uint remMask = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1) & 31u;
            const uint nbPrimitives = pxgDefBv32DataNbPrimitives(node, leafOffset);
            const uint primStartIndex = pxgDefBv32DataPrimStart(node, leafOffset);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            bool intersect = false;
            if (primitiveIdx < numTriangles)
            {
                const uint4 triIdx1 = triIndices[primitiveIdx];
                if (clothId0 != clothId1 || !(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y || vertexIdx == triIdx1.z))
                {
                    const PxgVec3 x1 = pxgFloat4ToVec3(vertices1[triIdx1.x]);
                    const PxgVec3 x2 = pxgFloat4ToVec3(vertices1[triIdx1.y]);
                    const PxgVec3 x3 = pxgFloat4ToVec3(vertices1[triIdx1.z]);

                    PxgBounds3 bounds;
                    bounds.minimum = x1;
                    bounds.maximum = x1;
                    bounds = pxgDefBoundsInclude(bounds, x2);
                    bounds = pxgDefBoundsInclude(bounds, x3);
                    bounds = pxgDefBoundsFattenFast(bounds, contactDist);
                    if (pxgDefBoundsContains(bounds, vertex))
                    {
                        float s;
                        float t;
                        const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);
                        const float distSq = pxgMagnitudeSquared(vertex - closestPt);
                        if (distSq < contactDist * contactDist)
                        {
                            if (clothId0 != clothId1)
                            {
                                intersect = true;
                            }
                            else
                            {
                                const float tempRestDistSq = pxgDefDistSqInRestPose(restVerts0, restVerts1, vertexIdx, triIdx1);
                                const bool speculativeSelf = (contactDist * contactDist) > max(1.96f * filterDistSq, 1.0e-8f);
                                if (tempRestDistSq > filterDistSq &&
                                    (!speculativeSelf || pxgDefSpecSelfPassTri(restVerts1, restVerts0, vertexIdx, triIdx1, s, t, distSq, filterDistSq)))
                                    intersect = true;
                            }
                        }
                    }
                }
            }

            const uint index = pxgDefGlobalScanExclusiveSingleWarp(intersect, totalContactCount);
            if (intersect && index < contactSize)
            {
                PxgDefFemFemContactInfo contactInfo;
                contactInfo.pairInd0 = uint64_t(pxgDefEncodeClothIndex(clothId0, vertexIdx));
                contactInfo.pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIdx);
                contactInfo.auxInd = (clothId0 != clothId1) ? 0x80000000u : 0u;
                outContactInfo[index] = contactInfo;
            }
        }
        else
        {
            const uint nbChildren = node.mNbNodes;
            PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
            const bool hasBox = idxInWarp < nbChildren;
            if (hasBox)
            {
                mn = pxgVec3(node.mMin[idxInWarp].x, node.mMin[idxInWarp].y, node.mMin[idxInWarp].z);
                mx = pxgVec3(node.mMax[idxInWarp].x, node.mMax[idxInWarp].y, node.mMax[idxInWarp].z);
            }

            bool intersect = false;
            if (hasBox)
            {
                const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
                intersect = pxgMagnitudeSquared(closest - vertex) <= bv32Dist * bv32Dist;
            }

            uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1) | 1u;
            bool isValidNode = false;
            if (idxInWarp < nbChildren)
            {
                isValidNode = intersect;
                if (isValidNode && pxgDefBv32DataIsLeaf(node, idxInWarp) == 0u)
                    currentIndex = pxgDefBv32DataChildOffset(node, idxInWarp) << 6;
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
            if (pxgDefBv32DataIsLeaf(popNode, popChild) == 0u)
                currentNodeIndex = pxgDefBv32DataChildOffset(popNode, popChild) << 6;
            else
                currentNodeIndex = popParentBase | (popChild << 1) | 1u;
        }
        else
        {
            haveNode = false;
        }
    }
}

void pxgDefOgcDirtyTriTraversal(PxgBV32DataPacked* bv32PackedNodes, uint contactSize, float contactDist,
    float filterDistSq, uint clothId0, uint clothId1, uint vb1, float4* restVerts0, PxgVec3 t0p0,
    PxgVec3 t0p1, PxgVec3 t0p2, PxgBounds3 t0_bounds, PxgBounds3 t0_bv32_bounds, uint t0_index,
    uint4 t0_triVertIndices0, uint* ogcVertDirtyStamp, uint dirtyStamp,
    PxgDefFemFemContactInfo* outVtContactInfo, uint* vtTotalContactCount,
    PxgDefFemFemContactInfo* outEeContactInfo, uint* eeTotalContactCount,
    float4* vertices1, float4* restVerts1, uint4* triVertIndices1, uint numTriangles)
{
    const uint idxInWarp = WaveGetLaneIndex();
    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        const PxgBV32DataPacked node = bv32PackedNodes[currentNodeIndex >> 6];
        const uint parentBase = currentNodeIndex & 0xFFFFFFC0u;

        bool pushed = false;
        uint pushLane = 0u;
        uint pushedValue = 0u;
        uint remMask = 0u;

        if ((currentNodeIndex & 1u) != 0u)
        {
            const uint leafOffset = (currentNodeIndex >> 1) & 31u;
            const uint nbPrimitives = pxgDefBv32DataNbPrimitives(node, leafOffset);
            const uint primStartIndex = pxgDefBv32DataPrimStart(node, leafOffset);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            uint revVerts[3];
            uint revCount = 0u;
            uint2 localEdgeIndices[9];
            uint eeCount = 0u;

            if (primitiveIdx < numTriangles && (clothId0 != clothId1 || t0_index != primitiveIdx))
            {
                const uint4 triVertexIdx1 = triVertIndices1[primitiveIdx];
                const uint edgeAuthorship1 = triVertexIdx1.w;
                const uint t0_edgeAuthorship = t0_triVertIndices0.w;

                const bool needRevVert = (edgeAuthorship1 & (0x7u << PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS)) != 0u;
                const bool needEE = ((edgeAuthorship1 & 7u) != 0u) && ((t0_edgeAuthorship & 7u) != 0u);

                if (needRevVert || needEE)
                {
                    const PxgVec3 t1p0 = pxgFloat4ToVec3(vertices1[triVertexIdx1.x]);
                    const PxgVec3 t1p1 = pxgFloat4ToVec3(vertices1[triVertexIdx1.y]);
                    const PxgVec3 t1p2 = pxgFloat4ToVec3(vertices1[triVertexIdx1.z]);

                    PxgBounds3 t1_bounds;
                    t1_bounds.minimum = t1p0;
                    t1_bounds.maximum = t1p0;
                    t1_bounds = pxgDefBoundsInclude(t1_bounds, t1p1);
                    t1_bounds = pxgDefBoundsInclude(t1_bounds, t1p2);

                    if (pxgDefBoundsIntersect(t0_bounds, t1_bounds))
                    {
                        const float contactDistSq = contactDist * contactDist;
                        const bool speculativeSelf = (clothId0 == clothId1) &&
                            (contactDistSq > max(1.96f * filterDistSq, 1.0e-8f));

                        if (needRevVert)
                        {
                            for (uint k = 0u; k < 3u; ++k)
                            {
                                if ((edgeAuthorship1 & (1u << (PXG_EDGE_TYPE0_VERTEX0_ACTIVE_POS + k))) != 0u)
                                {
                                    const uint vCand = (k == 0u) ? triVertexIdx1.x : ((k == 1u) ? triVertexIdx1.y : triVertexIdx1.z);
                                    if (ogcVertDirtyStamp[vb1 + vCand] != dirtyStamp &&
                                        (clothId0 != clothId1 || (vCand != t0_triVertIndices0.x && vCand != t0_triVertIndices0.y && vCand != t0_triVertIndices0.z)))
                                    {
                                        const PxgVec3 pCand = (k == 0u) ? t1p0 : ((k == 1u) ? t1p1 : t1p2);
                                        if (pxgDefBoundsContains(t0_bounds, pCand))
                                        {
                                            float s;
                                            float t;
                                            const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(pCand, t0p0, t0p1, t0p2, s, t);
                                            const float distSq = pxgMagnitudeSquared(pCand - closestPt);
                                            if (distSq < contactDistSq)
                                            {
                                                bool pass = true;
                                                if (clothId0 == clothId1)
                                                {
                                                    const float tempRestDistSq = pxgDefDistSqInRestPose(restVerts0, restVerts1, vCand, t0_triVertIndices0);
                                                    pass = (tempRestDistSq > filterDistSq) &&
                                                        (!speculativeSelf || pxgDefSpecSelfPassTri(restVerts0, restVerts1, vCand, t0_triVertIndices0, s, t, distSq, filterDistSq));
                                                }
                                                if (pass && revCount < 3u)
                                                {
                                                    revVerts[revCount] = vCand;
                                                    ++revCount;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        if (needEE)
                        {
                            const bool t1Dirty =
                                (ogcVertDirtyStamp[vb1 + triVertexIdx1.x] == dirtyStamp) ||
                                (ogcVertDirtyStamp[vb1 + triVertexIdx1.y] == dirtyStamp) ||
                                (ogcVertDirtyStamp[vb1 + triVertexIdx1.z] == dirtyStamp);

                            const bool eeProceed = (clothId0 == clothId1)
                                ? (!t1Dirty || (t0_index > primitiveIdx))
                                : (!t1Dirty || (clothId0 < clothId1));

                            if (eeProceed)
                            {
                                for (uint e1 = 0u; e1 < 3u; ++e1)
                                {
                                    if (pxgDefIsType0EdgeActive(edgeAuthorship1, e1))
                                    {
                                        const uint e1_v0 = (e1 == 0u) ? triVertexIdx1.x : ((e1 == 1u) ? triVertexIdx1.y : triVertexIdx1.z);
                                        const uint e1_v1 = (e1 == 0u) ? triVertexIdx1.y : ((e1 == 1u) ? triVertexIdx1.z : triVertexIdx1.x);
                                        const PxgVec3 e1_x0 = (e1 == 0u) ? t1p0 : ((e1 == 1u) ? t1p1 : t1p2);
                                        const PxgVec3 e1_x1 = (e1 == 0u) ? t1p1 : ((e1 == 1u) ? t1p2 : t1p0);
                                        const PxgVec3 e1Min = pxgVec3(min(e1_x0.x, e1_x1.x), min(e1_x0.y, e1_x1.y), min(e1_x0.z, e1_x1.z));
                                        const PxgVec3 e1Max = pxgVec3(max(e1_x0.x, e1_x1.x), max(e1_x0.y, e1_x1.y), max(e1_x0.z, e1_x1.z));

                                        for (uint e0 = 0u; e0 < 3u; ++e0)
                                        {
                                            if (pxgDefIsType0EdgeActive(t0_edgeAuthorship, e0))
                                            {
                                                const uint e0_v0 = (e0 == 0u) ? t0_triVertIndices0.x : ((e0 == 1u) ? t0_triVertIndices0.y : t0_triVertIndices0.z);
                                                const uint e0_v1 = (e0 == 0u) ? t0_triVertIndices0.y : ((e0 == 1u) ? t0_triVertIndices0.z : t0_triVertIndices0.x);

                                                const bool sharesVertex = (clothId0 == clothId1) &&
                                                    ((e0_v0 == e1_v0) || (e0_v0 == e1_v1) ||
                                                        (e0_v1 == e1_v0) || (e0_v1 == e1_v1));

                                                if (!sharesVertex)
                                                {
                                                    const PxgVec3 ea0 = (e0 == 0u) ? t0p0 : ((e0 == 1u) ? t0p1 : t0p2);
                                                    const PxgVec3 ea1 = (e0 == 0u) ? t0p1 : ((e0 == 1u) ? t0p2 : t0p0);
                                                    const PxgVec3 e0Min = pxgVec3(min(ea0.x, ea1.x), min(ea0.y, ea1.y), min(ea0.z, ea1.z));
                                                    const PxgVec3 e0Max = pxgVec3(max(ea0.x, ea1.x), max(ea0.y, ea1.y), max(ea0.z, ea1.z));

                                                    if (e0Max.x + contactDist >= e1Min.x && e1Max.x + contactDist >= e0Min.x &&
                                                        e0Max.y + contactDist >= e1Min.y && e1Max.y + contactDist >= e0Min.y &&
                                                        e0Max.z + contactDist >= e1Min.z && e1Max.z + contactDist >= e0Min.z)
                                                    {
                                                        float s;
                                                        float t;
                                                        float distSq;
                                                        pxgDefClosestPtLineLine(ea0, ea1, e1_x0, e1_x1, s, t, distSq);
                                                        const bool isOutside =
                                                            ((s < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                                                (s > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
                                                                (t < PXG_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
                                                                (t > PXG_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

                                                        if (!isOutside && distSq < contactDistSq)
                                                        {
                                                            bool passEE = true;
                                                            if (clothId0 == clothId1)
                                                            {
                                                                const float tempRestDistSq = pxgDefDistSqInRestPose(
                                                                    restVerts0, restVerts1, e0_v0, e0_v1, e1_v0, e1_v1);
                                                                passEE = (tempRestDistSq > filterDistSq) &&
                                                                    (!speculativeSelf || pxgDefSpecSelfPassEdge(restVerts0, restVerts1, e0_v0, e0_v1, e1_v0, e1_v1, s, t, distSq, filterDistSq));
                                                            }
                                                            if (passEE && eeCount < 9u)
                                                            {
                                                                localEdgeIndices[eeCount] = uint2(e0, e1);
                                                                ++eeCount;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const uint vtIndex = pxgDefGlobalScanExclusiveSingleWarp(revCount, vtTotalContactCount);
            if (revCount != 0u && vtIndex < contactSize)
            {
                const uint auxInd = (clothId0 != clothId1) ? 0x80000000u : 0u;
                const uint pairInd1 = pxgDefEncodeClothIndex(clothId0, t0_index);
                for (uint k = 0u; k < revCount; ++k)
                {
                    const uint outIndex = vtIndex + k;
                    if (outIndex < contactSize)
                    {
                        PxgDefFemFemContactInfo contactInfo;
                        contactInfo.pairInd0 = uint64_t(pxgDefEncodeClothIndex(clothId1, revVerts[k]));
                        contactInfo.pairInd1 = pairInd1;
                        contactInfo.auxInd = auxInd;
                        outVtContactInfo[outIndex] = contactInfo;
                    }
                }
            }

            const uint eeIndex = pxgDefGlobalScanExclusiveSingleWarp(eeCount, eeTotalContactCount);
            if (eeCount != 0u && eeIndex < contactSize)
            {
                const uint pairInd0 = pxgDefEncodeClothIndex(clothId0, t0_index);
                const uint pairInd1 = pxgDefEncodeClothIndex(clothId1, primitiveIdx);
                for (uint localIndex = 0u; localIndex < eeCount; ++localIndex)
                {
                    const uint outIndex = eeIndex + localIndex;
                    if (outIndex < contactSize)
                    {
                        const uint2 auxIndices = localEdgeIndices[localIndex];
                        PxgDefFemFemContactInfo contactInfo;
                        contactInfo.pairInd0 = uint64_t(pairInd0);
                        contactInfo.pairInd1 = pairInd1;
                        contactInfo.auxInd = PXG_DEF_PAIR_TYPE_FLAG_MASK;
                        pxgDefMarkValidity(contactInfo, clothId0 != clothId1);
                        pxgDefSetAuxInd0(contactInfo, auxIndices.x);
                        pxgDefSetAuxInd1(contactInfo, auxIndices.y);
                        outEeContactInfo[outIndex] = contactInfo;
                    }
                }
            }
        }
        else
        {
            const uint nbChildren = node.mNbNodes;
            PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
            PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
            const bool hasBox = idxInWarp < nbChildren;
            if (hasBox)
            {
                mn = pxgVec3(node.mMin[idxInWarp].x, node.mMin[idxInWarp].y, node.mMin[idxInWarp].z);
                mx = pxgVec3(node.mMax[idxInWarp].x, node.mMax[idxInWarp].y, node.mMax[idxInWarp].z);
            }

            bool intersect = false;
            if (hasBox)
            {
                PxgBounds3 t1_bounds;
                t1_bounds.minimum = mn;
                t1_bounds.maximum = mx;
                intersect = pxgDefBoundsIntersect(t0_bv32_bounds, t1_bounds);
            }

            uint currentIndex = (currentNodeIndex & 0xFFFFFFC0u) | (idxInWarp << 1) | 1u;
            bool isValidNode = false;
            if (idxInWarp < nbChildren)
            {
                isValidNode = intersect;
                if (isValidNode && pxgDefBv32DataIsLeaf(node, idxInWarp) == 0u)
                    currentIndex = pxgDefBv32DataChildOffset(node, idxInWarp) << 6;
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
            if (pxgDefBv32DataIsLeaf(popNode, popChild) == 0u)
                currentNodeIndex = pxgDefBv32DataChildOffset(popNode, popChild) << 6;
            else
                currentNodeIndex = popParentBase | (popChild << 1) | 1u;
        }
        else
        {
            haveNode = false;
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcDirtyMidphaseVTLaunch(
    uint maxContacts,
    uint nbActiveCloths,
    uint* activeClothes,
    PxgFEMCloth* clothes,
    float4* ogcClothInfo,
    uint* ogcDirtyMeta,
    uint* ogcDirtyVerts,
    uint8_t* updateContactPairs,
    PxgDefFemFemContactInfo* outVtContactInfo,
    uint* vtTotalContactCount,
    uint3 groupId : SV_GroupID,
    uint gridDimX)
{
    if (updateContactPairs[0] != 2u)
        return;

    const uint nDirty = ogcDirtyMeta[0];
    const float dRefit = asfloat(ogcDirtyMeta[1]);
    const float epochDt = asfloat(ogcDirtyMeta[3]);
    for (uint w = groupId.x; w < nDirty; w += gridDimX)
    {
        const uint packed = ogcDirtyVerts[w];
        const uint clothId0 = packed >> 20u;
        const uint vertexIdx = packed & 0xfffffu;
        const PxgFEMCloth cloth0 = clothes[clothId0];
        const bool disableSelf0 = (uint(cloth0.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u;
        const float4 info0 = ogcClothInfo[clothId0];
        const float filterDist = cloth0.mSelfCollisionFilterDistance;
        const PxgVec3 vertex = pxgFloat4ToVec3(cloth0.mPosition_InvMass[vertexIdx]);
        const float3 v0 = cloth0.mVelocity_InvMass[vertexIdx].xyz;
        const float vPad = min(max(0.0f, 1.25f * length(v0) * epochDt - 0.015f), 0.055f);

        for (uint cIdx = 0u; cIdx < nbActiveCloths; ++cIdx)
        {
            const uint clothId1 = activeClothes[cIdx];
            if (clothId0 == clothId1 && disableSelf0)
                continue;
            const PxgFEMCloth cloth1 = (clothId1 == clothId0) ? cloth0 : clothes[clothId1];
            const float4 info1 = (clothId1 == clothId0) ? info0 : ogcClothInfo[clothId1];
            const float contactDist = (clothId0 == clothId1) ? info0.z : (0.5f * (info0.z + info1.z));
            const float localContactDist = contactDist + vPad;
            uint8_t* triMeshPtr = (uint8_t*)cloth1.mTriMeshData;
            PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(triMeshPtr + 16u);

            pxgDefOgcDirtyVertexTraversal(bv32PackedNodes, maxContacts, vertexIdx,
                localContactDist, localContactDist + dRefit, filterDist * filterDist,
                clothId0, clothId1, cloth0.mRestPosition, cloth1.mTriangleVertexIndices,
                vertex, outVtContactInfo, vtTotalContactCount, cloth1.mPosition_InvMass,
                cloth1.mRestPosition, cloth1.mNbTriangles);
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcDirtyMidphaseTriLaunch(
    uint maxContacts,
    uint nbActiveCloths,
    uint* activeClothes,
    PxgFEMCloth* clothes,
    uint* ogcVertBase,
    float4* ogcClothInfo,
    uint* ogcVertDirtyStamp,
    uint* ogcDirtyMeta,
    uint* ogcDirtyTris,
    PxgDefFemFemContactInfo* outVtContactInfo,
    uint* vtTotalContactCount,
    PxgDefFemFemContactInfo* outEeContactInfo,
    uint* eeTotalContactCount,
    uint dirtyStamp,
    uint8_t* updateContactPairs,
    uint3 groupId : SV_GroupID,
    uint gridDimX)
{
    if (updateContactPairs[0] != 2u)
        return;

    const uint nDirtyTris = ogcDirtyMeta[4];
    const float dRefit = asfloat(ogcDirtyMeta[1]);
    const float epochDt = asfloat(ogcDirtyMeta[3]);
    for (uint w = groupId.x; w < nDirtyTris; w += gridDimX)
    {
        const uint packed = ogcDirtyTris[w];
        const uint clothId0 = packed >> 20u;
        const uint t0 = packed & 0xfffffu;
        const PxgFEMCloth cloth0 = clothes[clothId0];
        const bool disableSelf0 = (uint(cloth0.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u;
        const float4 info0 = ogcClothInfo[clothId0];
        const float filterDist = cloth0.mSelfCollisionFilterDistance;
        const uint4 tri0 = cloth0.mTriangleVertexIndices[t0];
        const PxgVec3 t0p0 = pxgFloat4ToVec3(cloth0.mPosition_InvMass[tri0.x]);
        const PxgVec3 t0p1 = pxgFloat4ToVec3(cloth0.mPosition_InvMass[tri0.y]);
        const PxgVec3 t0p2 = pxgFloat4ToVec3(cloth0.mPosition_InvMass[tri0.z]);
        const float3 v0 = cloth0.mVelocity_InvMass[tri0.x].xyz;
        const float3 v1 = cloth0.mVelocity_InvMass[tri0.y].xyz;
        const float3 v2 = cloth0.mVelocity_InvMass[tri0.z].xyz;
        const float vTriMax = max(length(v0), max(length(v1), length(v2)));
        const float vPad = min(max(0.0f, 1.25f * vTriMax * epochDt - 0.015f), 0.055f);
        PxgBounds3 baseTriBox;
        baseTriBox.minimum = t0p0;
        baseTriBox.maximum = t0p0;
        baseTriBox = pxgDefBoundsInclude(baseTriBox, t0p1);
        baseTriBox = pxgDefBoundsInclude(baseTriBox, t0p2);

        for (uint cIdx = 0u; cIdx < nbActiveCloths; ++cIdx)
        {
            const uint clothId1 = activeClothes[cIdx];
            if (clothId0 == clothId1 && disableSelf0)
                continue;
            const PxgFEMCloth cloth1 = (clothId1 == clothId0) ? cloth0 : clothes[clothId1];
            const float4 info1 = (clothId1 == clothId0) ? info0 : ogcClothInfo[clothId1];
            const uint vb1 = ogcVertBase[clothId1];
            const float contactDist = (clothId0 == clothId1) ? info0.z : (0.5f * (info0.z + info1.z));
            const float localContactDist = contactDist + vPad;
            const PxgBounds3 t0_bounds = pxgDefBoundsFattenFast(baseTriBox, localContactDist);
            const PxgBounds3 t0_bv32_bounds = pxgDefBoundsFattenFast(t0_bounds, dRefit);
            uint8_t* triMeshPtr = (uint8_t*)cloth1.mTriMeshData;
            PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(triMeshPtr + 16u);

            pxgDefOgcDirtyTriTraversal(bv32PackedNodes, maxContacts, localContactDist,
                filterDist * filterDist, clothId0, clothId1, vb1, cloth0.mRestPosition,
                t0p0, t0p1, t0p2, t0_bounds, t0_bv32_bounds, t0, tri0, ogcVertDirtyStamp, dirtyStamp,
                outVtContactInfo, vtTotalContactCount, outEeContactInfo, eeTotalContactCount,
                cloth1.mPosition_InvMass, cloth1.mRestPosition, cloth1.mTriangleVertexIndices,
                cloth1.mNbTriangles);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Warp-per-primitive predicted self-contact candidates. The high word of the
// first (cloth) index carries the per-leaf query distance to the sparse compiler.
// Test the same material witnesses along the predicted sweep. A closest point
// sampled at the midpoint can be separating even when the step started compressed.
bool pxgDefOgcSweptRestPass(PxgVec3 midpointGap, PxgVec3 startGap, float limitSq)
{
    const PxgVec3 delta = midpointGap - startGap;
    const float alpha = clamp(-pxgDot(midpointGap, delta) / max(pxgMagnitudeSquared(delta), 1.0e-20f), -1.0f, 1.0f);
    return pxgMagnitudeSquared(midpointGap + delta * alpha) < limitSq;
}

#if !PXG_WGSL
void pxgDefOgcMidphaseVTTraversal(
    PxgBV32DataPacked* bv32PackedNodes, uint clothId, uint vertexIdx, PxgVec3 vertex,
    float vPad, float minPad, float rContact, float fallbackQuery, bool useSnapNormal, float filterDistSq,
    float4* posPtr, float4* snapPtr, float4* restPtr,
    uint4* triIndices, uint numTriangles, uint* contactCount, uint4* contactInfos, uint contactCapacity)
{
    const uint idxInWarp = WaveGetLaneIndex();
    const bool hasRest = (restPtr != (float4*)0);
    const PxgVec3 rv = hasRest ? pxgFloat4ToVec3(restPtr[vertexIdx]) : pxgVec3(0.0f, 0.0f, 0.0f);
    const PxgVec3 snapV = useSnapNormal ? pxgFloat4ToVec3(snapPtr[vertexIdx]) : pxgVec3(0.0f, 0.0f, 0.0f);

    const float vPadSq = vPad * vPad;
    const float basePairQuerySq = (vPad + minPad) * (vPad + minPad);

    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        PxgBV32DataPacked* node = &bv32PackedNodes[currentNodeIndex];
        const uint nbChildren = node->mNbNodes;
        PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
        const bool hasBox = idxInWarp < nbChildren;
        if (hasBox)
        {
            const PxgVec4 m4 = node->mMin[idxInWarp];
            const PxgVec4 x4 = node->mMax[idxInWarp];
            mn = pxgVec3(m4.x, m4.y, m4.z);
            mx = pxgVec3(x4.x, x4.y, x4.z);
        }

        bool intersect = false;
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
            intersect = pxgMagnitudeSquared(closest - vertex) <= vPadSq;
        }

        uint childData = 0u;
        if (intersect)
            childData = node->mData[idxInWarp];
        const bool leaf = (childData & 1u) != 0u;
        uint leaves = pxgBallot(intersect && leaf);
        uint branches = pxgBallot(intersect && !leaf);

        while (leaves != 0u)
        {
            const uint leafOffset = uint(firstbithigh(leaves));
            leaves &= ~(1u << leafOffset);
            const uint leafData = pxgShfl(childData, leafOffset);
            const uint nbPrimitives = (leafData >> 1u) & 63u;
            const uint primStartIndex = leafData >> 7u;
            const float leafPad1 = useSnapNormal ? node->mMin[leafOffset].w : 0.0f;
            const float pairQuery = useSnapNormal ? (vPad + leafPad1) : fallbackQuery;
            const float pairQuerySq = pairQuery * pairQuery;
            const bool speculativePair = (pairQuerySq > max(1.96f * filterDistSq, 1.0e-8f));

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            bool emitHit = false;
            float emitQuery = pairQuery;

            if (primitiveIdx < numTriangles)
            {
                const uint4 triIdx1 = triIndices[primitiveIdx];
                if (!(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y || vertexIdx == triIdx1.z))
                {
                    const PxgVec3 x1 = pxgFloat4ToVec3(posPtr[triIdx1.x]);
                    const PxgVec3 x2 = pxgFloat4ToVec3(posPtr[triIdx1.y]);
                    const PxgVec3 x3 = pxgFloat4ToVec3(posPtr[triIdx1.z]);

                    PxgBounds3 bounds;
                    bounds.minimum = pxgMinimum(x1, pxgMinimum(x2, x3));
                    bounds.maximum = pxgMaximum(x1, pxgMaximum(x2, x3));
                    bounds = pxgDefBoundsFattenFast(bounds, pairQuery);
                    if (pxgDefBoundsContains(bounds, vertex))
                    {
                        float s = 0.0f;
                        float t = 0.0f;
                        const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);
                        const PxgVec3 gapVec = vertex - closestPt;
                        const float distSq = pxgMagnitudeSquared(gapVec);

                        if (distSq < pairQuerySq)
                        {
                            float effPairQuery = pairQuery;
                            bool padPass = true;
                            if (useSnapNormal && distSq > basePairQuerySq)
                            {
                                const PxgVec3 s1 = pxgFloat4ToVec3(snapPtr[triIdx1.x]);
                                const PxgVec3 s2 = pxgFloat4ToVec3(snapPtr[triIdx1.y]);
                                const PxgVec3 s3 = pxgFloat4ToVec3(snapPtr[triIdx1.z]);
                                const float triDispSq = max(pxgMagnitudeSquared(x1 - s1),
                                    max(pxgMagnitudeSquared(x2 - s2), pxgMagnitudeSquared(x3 - s3)));
                                const float triPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(triDispSq, 0.0f)));
                                effPairQuery = min(pairQuery, vPad + triPad);
                                padPass = (distSq < effPairQuery * effPairQuery);
                            }
                            if (padPass)
                            {
                                bool restPass = true;
                                const float wA = 1.0f - s - t;
                                if (hasRest)
                                {
                                    const PxgVec3 rA = pxgFloat4ToVec3(restPtr[triIdx1.x]);
                                    const PxgVec3 rB = pxgFloat4ToVec3(restPtr[triIdx1.y]);
                                    const PxgVec3 rC = pxgFloat4ToVec3(restPtr[triIdx1.z]);
                                    const float minVertSq = min(pxgMagnitudeSquared(rA - rv),
                                        min(pxgMagnitudeSquared(rB - rv), pxgMagnitudeSquared(rC - rv)));
                                    if (!(minVertSq > filterDistSq))
                                        restPass = false;

                                    if (restPass && speculativePair && distSq > 2.25f * filterDistSq)
                                    {
                                        const PxgVec3 rClosest = rA * wA + rB * s + rC * t;
                                        const float matRestSq = pxgMagnitudeSquared(rv - rClosest);
                                        const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                        if (!(distSq < ratioCap * matRestSq))
                                        {
                                            restPass = useSnapNormal && pxgDefOgcSweptRestPass(gapVec,
                                                snapV - (pxgFloat4ToVec3(snapPtr[triIdx1.x]) * wA +
                                                pxgFloat4ToVec3(snapPtr[triIdx1.y]) * s + pxgFloat4ToVec3(snapPtr[triIdx1.z]) * t), ratioCap * matRestSq);
                                        }
                                    }
                                }

                                emitHit = restPass;
                                emitQuery = effPairQuery;
                            }
                        }
                    }
                }
            }

            if (pxgBallot(emitHit) != 0u)
            {
                const uint ogcIdx = pxgDefGlobalScanExclusiveSingleWarp(emitHit, contactCount);
                if (emitHit && ogcIdx < contactCapacity)
                {
                    const uint4 hit = uint4(pxgDefEncodeClothIndex(clothId, vertexIdx), asuint(emitQuery),
                        pxgDefEncodeClothIndex(clothId, primitiveIdx), 0u);
                    contactInfos[ogcIdx] = hit;
                }
            }
        }

        if (branches != 0u)
        {
            const uint lane = uint(firstbithigh(branches));
            const uint remaining = branches & ~(1u << lane);
            if (remaining != 0u && stackDepth < 16u)
                dfsStack[stackDepth++] = uint2(currentNodeIndex, remaining);
            currentNodeIndex = pxgShfl(childData, lane) >> 11u;
        }
        else if (stackDepth != 0u)
        {
            const uint2 top = dfsStack[--stackDepth];
            const uint lane = uint(firstbithigh(top.y));
            const uint remaining = top.y & ~(1u << lane);
            if (remaining != 0u)
                dfsStack[stackDepth++] = uint2(top.x, remaining);
            currentNodeIndex = bv32PackedNodes[top.x].mData[lane] >> 11u;
        }
        else
        {
            haveNode = false;
        }
    }
}

void pxgDefOgcMidphaseEETraversal(
    PxgBV32DataPacked* bv32PackedNodes, uint clothId, uint t0_index, uint4 t0_triVerts,
    PxgVec3 t0p0, PxgVec3 t0p1, PxgVec3 t0p2,
    PxgBounds3 t0RawBounds, PxgBounds3 t0Bv32Bounds, float t0Pad, float minPad, float rContact, float fallbackQuery,
    bool useSnapNormal, float filterDistSq, float4* posPtr,
    float4* snapPtr, float4* restPtr, uint4* triIndices, uint numTriangles, uint* contactCount,
    uint4* contactInfos, uint contactCapacity)
{
    const uint idxInWarp = WaveGetLaneIndex();
    const bool hasRest = (restPtr != (float4*)0);

    const uint t0_auth = t0_triVerts.w;

    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (haveNode)
    {
        PxgBV32DataPacked* node = &bv32PackedNodes[currentNodeIndex];
        const uint nbChildren = node->mNbNodes;
        PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
        const bool hasBox = idxInWarp < nbChildren;
        if (hasBox)
        {
            const PxgVec4 m4 = node->mMin[idxInWarp];
            const PxgVec4 x4 = node->mMax[idxInWarp];
            mn = pxgVec3(m4.x, m4.y, m4.z);
            mx = pxgVec3(x4.x, x4.y, x4.z);
        }

        bool intersect = false;
        if (hasBox)
        {
            PxgBounds3 t1_bounds;
            t1_bounds.minimum = mn;
            t1_bounds.maximum = mx;
            intersect = pxgDefBoundsIntersect(t0Bv32Bounds, t1_bounds);
        }

        uint childData = 0u;
        if (intersect)
            childData = node->mData[idxInWarp];
        const bool leaf = (childData & 1u) != 0u;
        if (intersect)
        {
            const uint firstTriangle = leaf ? (childData >> 7u) : bv32PackedNodes[childData >> 11u].padding[0];
            intersect = firstTriangle < t0_index;
        }
        uint leaves = pxgBallot(intersect && leaf);
        uint branches = pxgBallot(intersect && !leaf);

        while (leaves != 0u)
        {
            const uint leafOffset = uint(firstbithigh(leaves));
            leaves &= ~(1u << leafOffset);
            const uint leafData = pxgShfl(childData, leafOffset);
            const uint nbPrimitives = (leafData >> 1u) & 63u;
            const uint primStartIndex = leafData >> 7u;
            const float leafPad1 = useSnapNormal ? node->mMin[leafOffset].w : 0.0f;
            const float pairQuery = useSnapNormal ? (t0Pad + leafPad1) : fallbackQuery;
            const float pairQuerySq = pairQuery * pairQuery;
            const bool speculativePair = (pairQuerySq > max(1.96f * filterDistSq, 1.0e-8f));
            const PxgBounds3 t0LeafBounds = pxgDefBoundsFattenFast(t0RawBounds, pairQuery);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            uint edgeHitMask = 0u;
            float emitQuery = pairQuery;
            uint4 tv1 = uint4(0u, 0u, 0u, 0u);
            PxgVec3 t1p0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 t1p1 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 t1p2 = pxgVec3(0.0f, 0.0f, 0.0f);

            if (primitiveIdx < numTriangles && t0_index > primitiveIdx)
            {
                tv1 = triIndices[primitiveIdx];
                const uint auth1 = tv1.w;
                if ((auth1 & 7u) != 0u)
                {
                    t1p0 = pxgFloat4ToVec3(posPtr[tv1.x]);
                    t1p1 = pxgFloat4ToVec3(posPtr[tv1.y]);
                    t1p2 = pxgFloat4ToVec3(posPtr[tv1.z]);
                    PxgBounds3 t1_bounds;
                    t1_bounds.minimum = pxgMinimum(t1p0, pxgMinimum(t1p1, t1p2));
                    t1_bounds.maximum = pxgMaximum(t1p0, pxgMaximum(t1p1, t1p2));

                    if (pxgDefBoundsIntersect(t0LeafBounds, t1_bounds))
                    {
                        float effPairQuery = pairQuery;
                        if (useSnapNormal && leafPad1 > minPad + 1.0e-5f)
                        {
                            const PxgVec3 s1_0 = pxgFloat4ToVec3(snapPtr[tv1.x]);
                            const PxgVec3 s1_1 = pxgFloat4ToVec3(snapPtr[tv1.y]);
                            const PxgVec3 s1_2 = pxgFloat4ToVec3(snapPtr[tv1.z]);
                            const float triDispSq = max(pxgMagnitudeSquared(t1p0 - s1_0),
                                max(pxgMagnitudeSquared(t1p1 - s1_1), pxgMagnitudeSquared(t1p2 - s1_2)));
                            const float triPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(triDispSq, 0.0f)));
                            effPairQuery = min(pairQuery, t0Pad + triPad);
                        }
                        emitQuery = effPairQuery;
                        const float effPairQuerySq = effPairQuery * effPairQuery;
                        const PxgVec3 qPad = pxgVec3(effPairQuery, effPairQuery, effPairQuery);
                        [unroll]
                        for (uint e0 = 0u; e0 < 3u; ++e0)
                        {
                            if (!pxgDefIsType0EdgeActive(t0_auth, e0))
                                continue;
                            const uint e0_v0 = (e0 == 0u) ? t0_triVerts.x : ((e0 == 1u) ? t0_triVerts.y : t0_triVerts.z);
                            const uint e0_v1 = (e0 == 0u) ? t0_triVerts.y : ((e0 == 1u) ? t0_triVerts.z : t0_triVerts.x);
                            const PxgVec3 e0_x0 = (e0 == 0u) ? t0p0 : ((e0 == 1u) ? t0p1 : t0p2);
                            const PxgVec3 e0_x1 = (e0 == 0u) ? t0p1 : ((e0 == 1u) ? t0p2 : t0p0);
                            const PxgVec3 e0Min = pxgMinimum(e0_x0, e0_x1) - qPad;
                            const PxgVec3 e0Max = pxgMaximum(e0_x0, e0_x1) + qPad;

                            if (e0Max.x < t1_bounds.minimum.x || t1_bounds.maximum.x < e0Min.x ||
                                e0Max.y < t1_bounds.minimum.y || t1_bounds.maximum.y < e0Min.y ||
                                e0Max.z < t1_bounds.minimum.z || t1_bounds.maximum.z < e0Min.z)
                                continue;

                            [unroll]
                            for (uint e1 = 0u; e1 < 3u; ++e1)
                            {
                                if (!pxgDefIsType0EdgeActive(auth1, e1))
                                    continue;
                                const uint e1_v0 = (e1 == 0u) ? tv1.x : ((e1 == 1u) ? tv1.y : tv1.z);
                                const uint e1_v1 = (e1 == 0u) ? tv1.y : ((e1 == 1u) ? tv1.z : tv1.x);
                                if (e0_v0 == e1_v0 || e0_v0 == e1_v1 || e0_v1 == e1_v0 || e0_v1 == e1_v1)
                                    continue;

                                const PxgVec3 e1_x0 = (e1 == 0u) ? t1p0 : ((e1 == 1u) ? t1p1 : t1p2);
                                const PxgVec3 e1_x1 = (e1 == 0u) ? t1p1 : ((e1 == 1u) ? t1p2 : t1p0);
                                const PxgVec3 e1Min = pxgMinimum(e1_x0, e1_x1);
                                const PxgVec3 e1Max = pxgMaximum(e1_x0, e1_x1);
                                if (!(e0Max.x >= e1Min.x && e1Max.x >= e0Min.x &&
                                      e0Max.y >= e1Min.y && e1Max.y >= e0Min.y &&
                                      e0Max.z >= e1Min.z && e1Max.z >= e0Min.z))
                                    continue;

                                float s = 0.0f;
                                float t = 0.0f;
                                float distSq = 0.0f;
                                if (!pxgDefClosestPtLineLine(e0_x0, e0_x1, e1_x0, e1_x1, s, t, distSq))
                                    continue;
                                if (s < 1.0e-6f || s > 1.0f - 1.0e-6f || t < 1.0e-6f || t > 1.0f - 1.0e-6f)
                                    continue;
                                if (distSq >= effPairQuerySq)
                                    continue;

                                if (hasRest)
                                {
                                    const PxgVec3 er0_0 = pxgFloat4ToVec3(restPtr[e0_v0]);
                                    const PxgVec3 er0_1 = pxgFloat4ToVec3(restPtr[e0_v1]);
                                    const PxgVec3 er1_0 = pxgFloat4ToVec3(restPtr[e1_v0]);
                                    const PxgVec3 er1_1 = pxgFloat4ToVec3(restPtr[e1_v1]);
                                    const float minVertSq = min(
                                        min(pxgMagnitudeSquared(er0_0 - er1_0), pxgMagnitudeSquared(er0_0 - er1_1)),
                                        min(pxgMagnitudeSquared(er0_1 - er1_0), pxgMagnitudeSquared(er0_1 - er1_1)));
                                    if (!(minVertSq > filterDistSq))
                                        continue;

                                    if (speculativePair && distSq > 2.25f * filterDistSq)
                                    {
                                        const PxgVec3 rp0 = er0_0 + (er0_1 - er0_0) * s;
                                        const PxgVec3 rp1 = er1_0 + (er1_1 - er1_0) * t;
                                        const float matRestSq = pxgMagnitudeSquared(rp0 - rp1);
                                        const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                        if (!(distSq < ratioCap * matRestSq))
                                        {
                                            if (!useSnapNormal) continue;
                                            const PxgVec3 startGap = pxgFloat4ToVec3(snapPtr[e0_v0]) * (1.0f - s) +
                                                pxgFloat4ToVec3(snapPtr[e0_v1]) * s - pxgFloat4ToVec3(snapPtr[e1_v0]) * (1.0f - t) -
                                                pxgFloat4ToVec3(snapPtr[e1_v1]) * t;
                                            const PxgVec3 midGap = e0_x0 + (e0_x1 - e0_x0) * s - (e1_x0 + (e1_x1 - e1_x0) * t);
                                            if (!pxgDefOgcSweptRestPass(midGap, startGap, ratioCap * matRestSq)) continue;
                                        }
                                    }
                                }

                                edgeHitMask |= (1u << (e0 * 3u + e1));
                            }
                        }
                    }
                }
            }

            const uint intersectCount = countbits(edgeHitMask);
            const uint resultWarp = pxgBallot(intersectCount > 0u);
            if (resultWarp != 0u)
            {
                const uint baseIndex = pxgDefGlobalScanExclusiveSingleWarp(intersectCount, contactCount);
                if (intersectCount != 0u)
                {
                    uint mask = edgeHitMask;
                    uint outIndex = baseIndex;
                    while (mask != 0u)
                    {
                        const uint bit = firstbitlow(mask);
                        mask &= (mask - 1u);
                        const uint e0 = bit / 3u;
                        const uint e1 = bit - e0 * 3u;

                        if (outIndex < contactCapacity)
                        {
                            const uint4 hit = uint4(pxgDefEncodeClothIndex(clothId, t0_index), asuint(emitQuery),
                                pxgDefEncodeClothIndex(clothId, primitiveIdx), PXG_DEF_PAIR_TYPE_FLAG_MASK | e0 | (e1 << 14u));
                            contactInfos[outIndex] = hit;
                        }
                        ++outIndex;
                    }
                }
            }
        }

        if (branches != 0u)
        {
            const uint lane = uint(firstbithigh(branches));
            const uint remaining = branches & ~(1u << lane);
            if (remaining != 0u && stackDepth < 16u)
                dfsStack[stackDepth++] = uint2(currentNodeIndex, remaining);
            currentNodeIndex = pxgShfl(childData, lane) >> 11u;
        }
        else if (stackDepth != 0u)
        {
            const uint2 top = dfsStack[--stackDepth];
            const uint lane = uint(firstbithigh(top.y));
            const uint remaining = top.y & ~(1u << lane);
            if (remaining != 0u)
                dfsStack[stackDepth++] = uint2(top.x, remaining);
            currentNodeIndex = bv32PackedNodes[top.x].mData[lane] >> 11u;
        }
        else
        {
            haveNode = false;
        }
    }
}

[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_ogcMidphaseVTLaunch(
    uint* activeClothes,
    PxgFEMCloth* femClothes,
    float4* ogcClothInfo,
    uint* contactCount,
    uint4* contactInfos,
    uint contactCapacity,
    uint8_t* updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint clothId = activeClothes[groupId.y];
    const PxgFEMCloth cloth = femClothes[clothId];
    if ((uint(cloth.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    if (globalWarpIdx >= cloth.mNbVerts)
        return;

    const float4 info = ogcClothInfo[clothId];
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    const float hChar = max(info.y, 1.0e-4f);
    const bool useSnapNormal = (info.w <= 8.0f * rContact);
    const float filterDist = cloth.mSelfCollisionFilterDistance;

    float4* posPtr = cloth.mPosition_InvMass;
    float4* snapPtr = cloth.mPrevPositionInContactOffset;
    const PxgVec3 vertex = pxgFloat4ToVec3(posPtr[globalWarpIdx]);
    const float minPad = 0.5f * clamp(min(0.85f * hChar, 2.35f * rContact), 2.0f * rContact, info.z);
    float vPad = info.z;
    if (useSnapNormal)
    {
        const PxgVec3 snapV = pxgFloat4ToVec3(snapPtr[globalWarpIdx]);
        vPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(pxgMagnitudeSquared(vertex - snapV), 0.0f)));
    }

    uint8_t* triMeshPtr = (uint8_t*)cloth.mTriMeshData;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(triMeshPtr + 16u);

    pxgDefOgcMidphaseVTTraversal(bv32PackedNodes, clothId, globalWarpIdx, vertex,
        vPad, minPad, rContact, info.z, useSnapNormal, filterDist * filterDist,
        posPtr, snapPtr, cloth.mRestPosition,
        cloth.mTriangleVertexIndices, cloth.mNbTriangles,
        contactCount, contactInfos, contactCapacity);
}

[shader("compute")]
[numthreads(32, 2, 1)]
void cloth_ogcMidphaseEELaunch(
    uint* activeClothes,
    PxgFEMCloth* femClothes,
    float4* ogcClothInfo,
    uint* contactCount,
    uint4* contactInfos,
    uint contactCapacity,
    uint8_t* updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (updateContactPairs[0] != 1u)
        return;

    const uint clothId = activeClothes[groupId.y];
    const PxgFEMCloth cloth = femClothes[clothId];
    if ((uint(cloth.mBodyFlags) & PXG_DEF_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    if (globalWarpIdx >= cloth.mNbTrianglesWithActiveEdges)
        return;

    const float4 info = ogcClothInfo[clothId];
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    const float hChar = max(info.y, 1.0e-4f);
    const bool useSnapNormal = (info.w <= 8.0f * rContact);
    const float filterDist = cloth.mSelfCollisionFilterDistance;

    float4* posPtr = cloth.mPosition_InvMass;
    float4* snapPtr = cloth.mPrevPositionInContactOffset;
    uint4* triIndices = cloth.mTriangleVertexIndices;

    const uint t0 = cloth.mTrianglesWithActiveEdges[globalWarpIdx];
    const uint4 t0_triVerts = triIndices[t0];
    const PxgVec3 t0p0 = pxgFloat4ToVec3(posPtr[t0_triVerts.x]);
    const PxgVec3 t0p1 = pxgFloat4ToVec3(posPtr[t0_triVerts.y]);
    const PxgVec3 t0p2 = pxgFloat4ToVec3(posPtr[t0_triVerts.z]);

    const float minPad = 0.5f * clamp(min(0.85f * hChar, 2.35f * rContact), 2.0f * rContact, info.z);
    float t0Pad = info.z;
    if (useSnapNormal)
    {
        const PxgVec3 t0s0 = pxgFloat4ToVec3(snapPtr[t0_triVerts.x]);
        const PxgVec3 t0s1 = pxgFloat4ToVec3(snapPtr[t0_triVerts.y]);
        const PxgVec3 t0s2 = pxgFloat4ToVec3(snapPtr[t0_triVerts.z]);
        const float dSqMax = max(pxgMagnitudeSquared(t0p0 - t0s0),
            max(pxgMagnitudeSquared(t0p1 - t0s1), pxgMagnitudeSquared(t0p2 - t0s2)));
        t0Pad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(dSqMax, 0.0f)));
    }

    const uint auth0 = t0_triVerts.w;
    PxgBounds3 t0RawBounds = pxgDefBoundsSetEmpty();
    if ((auth0 & 5u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p0);
    if ((auth0 & 3u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p1);
    if ((auth0 & 6u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p2);
    const PxgBounds3 t0Bv32Bounds = pxgDefBoundsFattenFast(t0RawBounds, t0Pad);

    uint8_t* triMeshPtr = (uint8_t*)cloth.mTriMeshData;
    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)(triMeshPtr + 16u);

    pxgDefOgcMidphaseEETraversal(bv32PackedNodes, clothId, t0, t0_triVerts,
        t0p0, t0p1, t0p2, t0RawBounds, t0Bv32Bounds, t0Pad, minPad, rContact, info.z,
        useSnapNormal, filterDist * filterDist,
        posPtr, snapPtr, cloth.mRestPosition,
        triIndices, cloth.mNbTriangles, contactCount, contactInfos, contactCapacity);
}
#endif

#if PXG_WGSL
void pxgDefOgcMidphaseVTTraversalWgsl<let singleWarpWorkgroup : bool>(
    uint bv32PackedNodes, uint clothId, uint vertexIdx, PxgVec3 vertex,
    float vPad, float minPad, float rContact, float fallbackQuery, bool useSnapNormal, float filterDistSq,
    uint posPtr, uint snapPtr, uint restPtr,
    uint triIndices, uint numTriangles, uint contactCount, uint contactInfos, uint contactCapacity)
{
    const uint idxInWarp = pxgLaneIndex();
    const bool hasRest = (restPtr != 0u);
    const PxgVec3 rv = hasRest ? pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + vertexIdx * 16u)) : pxgVec3(0.0f, 0.0f, 0.0f);
    const PxgVec3 snapV = useSnapNormal ? pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + vertexIdx * 16u)) : pxgVec3(0.0f, 0.0f, 0.0f);

    const float vPadSq = vPad * vPad;
    const float basePairQuerySq = (vPad + minPad) * (vPad + minPad);

    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (singleWarpWorkgroup ? pxgWgUniformB(haveNode) : haveNode)
    {
        const uint nodeOff = bv32PackedNodes + currentNodeIndex * 1168u;

        const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);
        PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
        const bool hasBox = idxInWarp < nbChildren;
        if (hasBox)
        {
            mn = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
            mx = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
        }

        bool intersect = false;
        if (hasBox)
        {
            const PxgVec3 closest = pxgMaximum(mn, pxgMinimum(vertex, mx));
            intersect = pxgMagnitudeSquared(closest - vertex) <= vPadSq;
        }

        uint childData = 0u;
        if (intersect)
            childData = pxgBv32LdDataWgsl(nodeOff, idxInWarp);
        const bool leaf = pxgBv32DataIsLeaf(childData) != 0u;
        // Consume leaf siblings at their parent. Only internal branches need DFS state.
        uint leaves = pxgBallot(intersect && leaf);
        uint branches = pxgBallot(intersect && !leaf);
        if (singleWarpWorkgroup)
        {
            leaves = pxgWgUniform(leaves);
            branches = pxgWgUniform(branches);
        }
        while (leaves != 0u)
        {
            const uint leafOffset = uint(firstbithigh(leaves));
            leaves &= ~(1u << leafOffset);
            const uint leafData = pxgShfl(childData, leafOffset);
            const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
            const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);
            const float leafPad1 = useSnapNormal ? pxgArenaF(nodeOff + leafOffset * 16u + 12u) : 0.0f;
            const float pairQuery = useSnapNormal ? (vPad + leafPad1) : fallbackQuery;
            const float pairQuerySq = pairQuery * pairQuery;
            const bool speculativePair = (pairQuerySq > max(1.96f * filterDistSq, 1.0e-8f));

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            bool emitHit = false;
            float emitQuery = pairQuery;

            if (primitiveIdx < numTriangles)
            {
                const uint4 triIdx1 = pxgArenaLdUint4(triIndices + primitiveIdx * 16u);
                if (!(vertexIdx == triIdx1.x || vertexIdx == triIdx1.y || vertexIdx == triIdx1.z))
                {
                    const PxgVec3 x1 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + triIdx1.x * 16u));
                    const PxgVec3 x2 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + triIdx1.y * 16u));
                    const PxgVec3 x3 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + triIdx1.z * 16u));

                    PxgBounds3 bounds;
                    bounds.minimum = pxgMinimum(x1, pxgMinimum(x2, x3));
                    bounds.maximum = pxgMaximum(x1, pxgMaximum(x2, x3));
                    bounds = pxgDefBoundsFattenFast(bounds, pairQuery);
                    if (pxgDefBoundsContains(bounds, vertex))
                    {
                        float s = 0.0f;
                        float t = 0.0f;
                        const PxgVec3 closestPt = pxgDefClosestPtPointTriangle(vertex, x1, x2, x3, s, t);
                        const PxgVec3 gapVec = vertex - closestPt;
                        const float distSq = pxgMagnitudeSquared(gapVec);

                        if (distSq < pairQuerySq)
                        {
                            float effPairQuery = pairQuery;
                            bool padPass = true;
                            if (useSnapNormal && distSq > basePairQuerySq)
                            {
                                const PxgVec3 s1 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.x * 16u));
                                const PxgVec3 s2 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.y * 16u));
                                const PxgVec3 s3 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.z * 16u));
                                const float triDispSq = max(pxgMagnitudeSquared(x1 - s1),
                                    max(pxgMagnitudeSquared(x2 - s2), pxgMagnitudeSquared(x3 - s3)));
                                const float triPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(triDispSq, 0.0f)));
                                effPairQuery = min(pairQuery, vPad + triPad);
                                padPass = (distSq < effPairQuery * effPairQuery);
                            }
                            if (padPass)
                            {
                                bool restPass = true;
                                const float wA = 1.0f - s - t;
                                if (hasRest)
                                {
                                    const PxgVec3 rA = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + triIdx1.x * 16u));
                                    const PxgVec3 rB = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + triIdx1.y * 16u));
                                    const PxgVec3 rC = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + triIdx1.z * 16u));
                                    const float minVertSq = min(pxgMagnitudeSquared(rA - rv),
                                        min(pxgMagnitudeSquared(rB - rv), pxgMagnitudeSquared(rC - rv)));
                                    if (!(minVertSq > filterDistSq))
                                        restPass = false;

                                    if (restPass && speculativePair && distSq > 2.25f * filterDistSq)
                                    {
                                        const PxgVec3 rClosest = rA * wA + rB * s + rC * t;
                                        const float matRestSq = pxgMagnitudeSquared(rv - rClosest);
                                        const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                        if (!(distSq < ratioCap * matRestSq))
                                        {
                                            restPass = useSnapNormal && pxgDefOgcSweptRestPass(gapVec,
                                                snapV - (pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.x * 16u)) * wA +
                                                pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.y * 16u)) * s + pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + triIdx1.z * 16u)) * t), ratioCap * matRestSq);
                                        }
                                    }
                                }

                                emitHit = restPass;
                                emitQuery = effPairQuery;
                            }
                        }
                    }
                }
            }

            uint hitMask = pxgBallot(emitHit);
            if (singleWarpWorkgroup) hitMask = pxgWgUniform(hitMask);
            if (hitMask != 0u)
            {
                uint base = 0u;
                if (idxInWarp == 0u)
                    base = pxgArenaAtomicAddU(contactCount, countbits(hitMask));
                base = pxgShfl(base, 0u);
                if (emitHit)
                {
                    const uint ogcIdx = base + countbits(hitMask & ((1u << idxInWarp) - 1u));
                    if (ogcIdx < contactCapacity)
                    {
                        const uint4 hit = uint4(pxgDefEncodeClothIndex(clothId, vertexIdx), asuint(emitQuery),
                            pxgDefEncodeClothIndex(clothId, primitiveIdx), 0u);
                        pxgArenaStUint4(contactInfos + ogcIdx * 16u, hit);
                    }
                }
            }
        }
        if (branches != 0u)
        {
            const uint lane = uint(firstbithigh(branches));
            const uint remaining = branches & ~(1u << lane);
            if (remaining != 0u && stackDepth < 16u)
                dfsStack[stackDepth++] = uint2(currentNodeIndex, remaining);
            currentNodeIndex = pxgBv32DataGetChildOffset(pxgShfl(childData, lane));
        }
        else if (stackDepth != 0u)
        {
            const uint2 top = dfsStack[--stackDepth];
            const uint lane = uint(firstbithigh(top.y));
            const uint remaining = top.y & ~(1u << lane);
            if (remaining != 0u)
                dfsStack[stackDepth++] = uint2(top.x, remaining);
            const uint sibling = pxgBv32LdDataWgsl(bv32PackedNodes + top.x * 1168u, lane);
            currentNodeIndex = pxgBv32DataGetChildOffset(sibling);
        }
        else
            haveNode = false;
    }
}

void pxgDefOgcMidphaseEETraversalWgsl<let singleWarpWorkgroup : bool>(
    uint bv32PackedNodes, uint clothId, uint t0_index, uint4 t0_triVerts,
    PxgVec3 t0p0, PxgVec3 t0p1, PxgVec3 t0p2,
    PxgBounds3 t0RawBounds, PxgBounds3 t0Bv32Bounds, float t0Pad, float minPad, float rContact, float fallbackQuery,
    bool useSnapNormal, float filterDistSq, uint posPtr,
    uint snapPtr, uint restPtr, uint triIndices, uint numTriangles, uint contactCount, uint contactInfos, uint contactCapacity)
{
    const uint idxInWarp = pxgLaneIndex();
    const bool hasRest = (restPtr != 0u);

    const uint t0_auth = t0_triVerts.w;

    uint currentNodeIndex = 0u;
    uint2 dfsStack[16];
    uint stackDepth = 0u;
    bool haveNode = true;

    while (singleWarpWorkgroup ? pxgWgUniformB(haveNode) : haveNode)
    {
        const uint nodeOff = bv32PackedNodes + currentNodeIndex * 1168u;

        const uint nbChildren = pxgBv32LdNbNodesWgsl(nodeOff);
        PxgVec3 mn = pxgVec3(0.f, 0.f, 0.f);
        PxgVec3 mx = pxgVec3(0.f, 0.f, 0.f);
        const bool hasBox = idxInWarp < nbChildren;
        if (hasBox)
        {
            mn = pxgBv32LdMinWgsl(nodeOff, idxInWarp);
            mx = pxgBv32LdMaxWgsl(nodeOff, idxInWarp);
        }

        bool intersect = false;
        if (hasBox)
        {
            PxgBounds3 t1_bounds;
            t1_bounds.minimum = mn;
            t1_bounds.maximum = mx;
            intersect = pxgDefBoundsIntersect(t0Bv32Bounds, t1_bounds);
        }

        uint childData = 0u;
        if (intersect)
            childData = pxgBv32LdDataWgsl(nodeOff, idxInWarp);
        const bool leaf = pxgBv32DataIsLeaf(childData) != 0u;
        if (intersect)
        {
            const uint firstTriangle = leaf ? pxgBv32DataGetPrimitiveStartIndex(childData)
                : pxgArenaU(bv32PackedNodes + pxgBv32DataGetChildOffset(childData) * 1168u + 1160u);
            intersect = firstTriangle < t0_index;
        }
        // Consume leaf siblings at their parent. Only internal branches need DFS state.
        uint leaves = pxgBallot(intersect && leaf);
        uint branches = pxgBallot(intersect && !leaf);
        if (singleWarpWorkgroup)
        {
            leaves = pxgWgUniform(leaves);
            branches = pxgWgUniform(branches);
        }
        while (leaves != 0u)
        {
            const uint leafOffset = uint(firstbithigh(leaves));
            leaves &= ~(1u << leafOffset);
            const uint leafData = pxgShfl(childData, leafOffset);
            const uint nbPrimitives = pxgBv32DataGetNbReferencedPrimitives(leafData);
            const uint primStartIndex = pxgBv32DataGetPrimitiveStartIndex(leafData);
            const float leafPad1 = useSnapNormal ? pxgArenaF(nodeOff + leafOffset * 16u + 12u) : 0.0f;
            const float pairQuery = useSnapNormal ? (t0Pad + leafPad1) : fallbackQuery;
            const float pairQuerySq = pairQuery * pairQuery;
            const bool speculativePair = (pairQuerySq > max(1.96f * filterDistSq, 1.0e-8f));
            const PxgBounds3 t0LeafBounds = pxgDefBoundsFattenFast(t0RawBounds, pairQuery);

            uint primitiveIdx = 0xffffffffu;
            if (idxInWarp < nbPrimitives)
                primitiveIdx = idxInWarp + primStartIndex;

            uint edgeHitMask = 0u;
            float emitQuery = pairQuery;
            uint4 tv1 = uint4(0u, 0u, 0u, 0u);
            PxgVec3 t1p0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 t1p1 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 t1p2 = pxgVec3(0.0f, 0.0f, 0.0f);

            if (primitiveIdx < numTriangles && t0_index > primitiveIdx)
            {
                tv1 = pxgArenaLdUint4(triIndices + primitiveIdx * 16u);
                const uint auth1 = tv1.w;
                if ((auth1 & 7u) != 0u)
                {
                    t1p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + tv1.x * 16u));
                    t1p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + tv1.y * 16u));
                    t1p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + tv1.z * 16u));
                    PxgBounds3 t1_bounds;
                    t1_bounds.minimum = pxgMinimum(t1p0, pxgMinimum(t1p1, t1p2));
                    t1_bounds.maximum = pxgMaximum(t1p0, pxgMaximum(t1p1, t1p2));

                    if (pxgDefBoundsIntersect(t0LeafBounds, t1_bounds))
                    {
                        float effPairQuery = pairQuery;
                        if (useSnapNormal && leafPad1 > minPad + 1.0e-5f)
                        {
                            const PxgVec3 s1_0 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + tv1.x * 16u));
                            const PxgVec3 s1_1 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + tv1.y * 16u));
                            const PxgVec3 s1_2 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + tv1.z * 16u));
                            const float triDispSq = max(pxgMagnitudeSquared(t1p0 - s1_0),
                                max(pxgMagnitudeSquared(t1p1 - s1_1), pxgMagnitudeSquared(t1p2 - s1_2)));
                            const float triPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(triDispSq, 0.0f)));
                            effPairQuery = min(pairQuery, t0Pad + triPad);
                        }
                        emitQuery = effPairQuery;
                        const float effPairQuerySq = effPairQuery * effPairQuery;
                        const PxgVec3 qPad = pxgVec3(effPairQuery, effPairQuery, effPairQuery);
                        [unroll]
                        for (uint e0 = 0u; e0 < 3u; ++e0)
                        {
                            if (!pxgDefIsType0EdgeActive(t0_auth, e0))
                                continue;
                            const uint e0_v0 = (e0 == 0u) ? t0_triVerts.x : ((e0 == 1u) ? t0_triVerts.y : t0_triVerts.z);
                            const uint e0_v1 = (e0 == 0u) ? t0_triVerts.y : ((e0 == 1u) ? t0_triVerts.z : t0_triVerts.x);
                            const PxgVec3 e0_x0 = (e0 == 0u) ? t0p0 : ((e0 == 1u) ? t0p1 : t0p2);
                            const PxgVec3 e0_x1 = (e0 == 0u) ? t0p1 : ((e0 == 1u) ? t0p2 : t0p0);
                            const PxgVec3 e0Min = pxgMinimum(e0_x0, e0_x1) - qPad;
                            const PxgVec3 e0Max = pxgMaximum(e0_x0, e0_x1) + qPad;

                            if (e0Max.x < t1_bounds.minimum.x || t1_bounds.maximum.x < e0Min.x ||
                                e0Max.y < t1_bounds.minimum.y || t1_bounds.maximum.y < e0Min.y ||
                                e0Max.z < t1_bounds.minimum.z || t1_bounds.maximum.z < e0Min.z)
                                continue;

                            [unroll]
                            for (uint e1 = 0u; e1 < 3u; ++e1)
                            {
                                if (!pxgDefIsType0EdgeActive(auth1, e1))
                                    continue;
                                const uint e1_v0 = (e1 == 0u) ? tv1.x : ((e1 == 1u) ? tv1.y : tv1.z);
                                const uint e1_v1 = (e1 == 0u) ? tv1.y : ((e1 == 1u) ? tv1.z : tv1.x);
                                if (e0_v0 == e1_v0 || e0_v0 == e1_v1 || e0_v1 == e1_v0 || e0_v1 == e1_v1)
                                    continue;

                                const PxgVec3 e1_x0 = (e1 == 0u) ? t1p0 : ((e1 == 1u) ? t1p1 : t1p2);
                                const PxgVec3 e1_x1 = (e1 == 0u) ? t1p1 : ((e1 == 1u) ? t1p2 : t1p0);
                                const PxgVec3 e1Min = pxgMinimum(e1_x0, e1_x1);
                                const PxgVec3 e1Max = pxgMaximum(e1_x0, e1_x1);
                                if (!(e0Max.x >= e1Min.x && e1Max.x >= e0Min.x &&
                                      e0Max.y >= e1Min.y && e1Max.y >= e0Min.y &&
                                      e0Max.z >= e1Min.z && e1Max.z >= e0Min.z))
                                    continue;

                                float s = 0.0f;
                                float t = 0.0f;
                                float distSq = 0.0f;
                                if (!pxgDefClosestPtLineLine(e0_x0, e0_x1, e1_x0, e1_x1, s, t, distSq))
                                    continue;
                                if (s < 1.0e-6f || s > 1.0f - 1.0e-6f || t < 1.0e-6f || t > 1.0f - 1.0e-6f)
                                    continue;
                                if (distSq >= effPairQuerySq)
                                    continue;

                                if (hasRest)
                                {
                                    const PxgVec3 er0_0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + e0_v0 * 16u));
                                    const PxgVec3 er0_1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + e0_v1 * 16u));
                                    const PxgVec3 er1_0 = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + e1_v0 * 16u));
                                    const PxgVec3 er1_1 = pxgFloat4ToVec3(pxgArenaLdFloat4(restPtr + e1_v1 * 16u));
                                    const float minVertSq = min(
                                        min(pxgMagnitudeSquared(er0_0 - er1_0), pxgMagnitudeSquared(er0_0 - er1_1)),
                                        min(pxgMagnitudeSquared(er0_1 - er1_0), pxgMagnitudeSquared(er0_1 - er1_1)));
                                    if (!(minVertSq > filterDistSq))
                                        continue;

                                    if (speculativePair && distSq > 2.25f * filterDistSq)
                                    {
                                        const PxgVec3 rp0 = er0_0 + (er0_1 - er0_0) * s;
                                        const PxgVec3 rp1 = er1_0 + (er1_1 - er1_0) * t;
                                        const float matRestSq = pxgMagnitudeSquared(rp0 - rp1);
                                        const float ratioCap = (matRestSq <= 16.0f * filterDistSq) ? 0.90f : 0.65f;
                                        if (!(distSq < ratioCap * matRestSq))
                                        {
                                            if (!useSnapNormal) continue;
                                            const PxgVec3 startGap = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + e0_v0 * 16u)) * (1.0f - s) +
                                                pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + e0_v1 * 16u)) * s - pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + e1_v0 * 16u)) * (1.0f - t) -
                                                pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + e1_v1 * 16u)) * t;
                                            const PxgVec3 midGap = e0_x0 + (e0_x1 - e0_x0) * s - (e1_x0 + (e1_x1 - e1_x0) * t);
                                            if (!pxgDefOgcSweptRestPass(midGap, startGap, ratioCap * matRestSq)) continue;
                                        }
                                    }
                                }

                                edgeHitMask |= (1u << (e0 * 3u + e1));
                            }
                        }
                    }
                }
            }

            const uint intersectCount = countbits(edgeHitMask);
            if (intersectCount != 0u)
            {
                // Each emitting lane owns one contiguous slice for its edges.
                const uint baseIndex = pxgArenaAtomicAddU(contactCount, intersectCount);
                uint mask = edgeHitMask;
                uint outIndex = baseIndex;
                while (mask != 0u)
                {
                    const uint bit = firstbitlow(mask);
                    mask &= (mask - 1u);
                    const uint e0 = bit / 3u;
                    const uint e1 = bit - e0 * 3u;

                    if (outIndex < contactCapacity)
                    {
                        const uint4 hit = uint4(pxgDefEncodeClothIndex(clothId, t0_index), asuint(emitQuery),
                            pxgDefEncodeClothIndex(clothId, primitiveIdx), PXG_DEF_PAIR_TYPE_FLAG_MASK | e0 | (e1 << 14u));
                        pxgArenaStUint4(contactInfos + outIndex * 16u, hit);
                    }
                    ++outIndex;
                }
            }
        }
        if (branches != 0u)
        {
            const uint lane = uint(firstbithigh(branches));
            const uint remaining = branches & ~(1u << lane);
            if (remaining != 0u && stackDepth < 16u)
                dfsStack[stackDepth++] = uint2(currentNodeIndex, remaining);
            currentNodeIndex = pxgBv32DataGetChildOffset(pxgShfl(childData, lane));
        }
        else if (stackDepth != 0u)
        {
            const uint2 top = dfsStack[--stackDepth];
            const uint lane = uint(firstbithigh(top.y));
            const uint remaining = top.y & ~(1u << lane);
            if (remaining != 0u)
                dfsStack[stackDepth++] = uint2(top.x, remaining);
            const uint sibling = pxgBv32LdDataWgsl(bv32PackedNodes + top.x * 1168u, lane);
            currentNodeIndex = pxgBv32DataGetChildOffset(sibling);
        }
        else
            haveNode = false;
    }
}

void cloth_ogcMidphaseVTLaunch_WarpBodyWgsl<let singleWarpWorkgroup : bool>(
    uint activeClothes, uint femClothes, uint ogcClothInfo, uint contactCount, uint contactInfos, uint contactCapacity,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim)
{
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const uint clothBase = femClothes + clothId * 400u;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothBase);

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const bool skip = (cloth.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u || globalWarpIdx >= cloth.mNbVerts;
    if (singleWarpWorkgroup ? pxgWgUniformB(skip) : skip)
        return;

    const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    const float hChar = max(info.y, 1.0e-4f);
    const bool useSnapNormal = (info.w <= 8.0f * rContact);
    const float filterDist = cloth.mSelfCollisionFilterDistance;

    const uint posPtr = cloth.mPosition_InvMass;
    const uint snapPtr = pxgArenaU(clothBase + 32u);
    const PxgVec3 vertex = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + globalWarpIdx * 16u));
    const float minPad = 0.5f * clamp(min(0.85f * hChar, 2.35f * rContact), 2.0f * rContact, info.z);
    float vPad = info.z;
    if (useSnapNormal)
    {
        const PxgVec3 snapV = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + globalWarpIdx * 16u));
        vPad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(pxgMagnitudeSquared(vertex - snapV), 0.0f)));
    }

    const uint bv32PackedNodes = cloth.mTriMeshDataLo + 16u;
    pxgDefOgcMidphaseVTTraversalWgsl<singleWarpWorkgroup>(bv32PackedNodes, clothId, globalWarpIdx, vertex,
        vPad, minPad, rContact, info.z, useSnapNormal, filterDist * filterDist,
        posPtr, snapPtr, cloth.mRestPosition,
        cloth.mTriangleVertexIndices, cloth.mNbTriangles,
        contactCount, contactInfos, contactCapacity);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcMidphaseVTLaunch(
    uint activeClothes,
    uint femClothes,
    uint ogcClothInfo,
    uint contactCount,
    uint contactInfos,
    uint contactCapacity,
    uint updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (pxgWgUniformB(pxgArenaLdU8(updateContactPairs) != 1u))
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_ogcMidphaseVTLaunch_WarpBodyWgsl<true>(activeClothes, femClothes, ogcClothInfo,
            contactCount, contactInfos, contactCapacity,
            uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_ogcMidphaseVTLaunchSubgroups(
    uint activeClothes,
    uint femClothes,
    uint ogcClothInfo,
    uint contactCount,
    uint contactInfos,
    uint contactCapacity,
    uint updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    // Each physical subgroup owns a BV32 traversal. The dispatch dimensions
    // describe two logical warps per workgroup, as on the SPIR-V path.
    const uint warpY = groupThreadId.x >> 5u;
    if (warpY < groupDim.y)
        cloth_ogcMidphaseVTLaunch_WarpBodyWgsl<false>(activeClothes, femClothes, ogcClothInfo, contactCount, contactInfos,
            contactCapacity, uint3(groupThreadId.x & 31u, warpY, 0u), groupId, groupDim);
}

void cloth_ogcMidphaseEELaunch_WarpBodyWgsl<let singleWarpWorkgroup : bool>(
    uint activeClothes, uint femClothes, uint ogcClothInfo, uint contactCount, uint contactInfos, uint contactCapacity,
    uint3 groupThreadId, uint3 groupId, uint3 groupDim)
{
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const uint clothBase = femClothes + clothId * 400u;
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothBase);

    const uint globalWarpIdx = groupThreadId.y + groupId.x * groupDim.y;
    const bool skip = (cloth.mBodyFlags & PXG_DEF_DISABLE_SELF_COLLISION) != 0u || globalWarpIdx >= cloth.mNbTrianglesWithActiveEdges;
    if (singleWarpWorkgroup ? pxgWgUniformB(skip) : skip)
        return;

    const float4 info = pxgArenaLdFloat4(ogcClothInfo + clothId * 16u);
    const float rContact = 2.0f * max(info.x, 1.0e-4f);
    const float hChar = max(info.y, 1.0e-4f);
    const bool useSnapNormal = (info.w <= 8.0f * rContact);
    const float filterDist = cloth.mSelfCollisionFilterDistance;

    const uint posPtr = cloth.mPosition_InvMass;
    const uint snapPtr = pxgArenaU(clothBase + 32u);
    const uint triIndices = cloth.mTriangleVertexIndices;

    const uint t0 = pxgArenaU(cloth.mTrianglesWithActiveEdges + globalWarpIdx * 4u);
    const uint4 t0_triVerts = pxgArenaLdUint4(triIndices + t0 * 16u);
    const PxgVec3 t0p0 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + t0_triVerts.x * 16u));
    const PxgVec3 t0p1 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + t0_triVerts.y * 16u));
    const PxgVec3 t0p2 = pxgFloat4ToVec3(pxgArenaLdFloat4(posPtr + t0_triVerts.z * 16u));

    const float minPad = 0.5f * clamp(min(0.85f * hChar, 2.35f * rContact), 2.0f * rContact, info.z);
    float t0Pad = info.z;
    if (useSnapNormal)
    {
        const PxgVec3 t0s0 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + t0_triVerts.x * 16u));
        const PxgVec3 t0s1 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + t0_triVerts.y * 16u));
        const PxgVec3 t0s2 = pxgFloat4ToVec3(pxgArenaLdFloat4(snapPtr + t0_triVerts.z * 16u));
        const float dSqMax = max(pxgMagnitudeSquared(t0p0 - t0s0),
            max(pxgMagnitudeSquared(t0p1 - t0s1), pxgMagnitudeSquared(t0p2 - t0s2)));
        t0Pad = max(minPad, 0.5f * rContact + 1.15f * sqrt(max(dSqMax, 0.0f)));
    }

    const uint auth0 = t0_triVerts.w;
    PxgBounds3 t0RawBounds = pxgDefBoundsSetEmpty();
    if ((auth0 & 5u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p0);
    if ((auth0 & 3u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p1);
    if ((auth0 & 6u) != 0u) t0RawBounds = pxgDefBoundsInclude(t0RawBounds, t0p2);
    const PxgBounds3 t0Bv32Bounds = pxgDefBoundsFattenFast(t0RawBounds, t0Pad);

    const uint bv32PackedNodes = cloth.mTriMeshDataLo + 16u;
    pxgDefOgcMidphaseEETraversalWgsl<singleWarpWorkgroup>(bv32PackedNodes, clothId, t0, t0_triVerts,
        t0p0, t0p1, t0p2, t0RawBounds, t0Bv32Bounds, t0Pad, minPad, rContact, info.z,
        useSnapNormal, filterDist * filterDist,
        posPtr, snapPtr, cloth.mRestPosition,
        triIndices, cloth.mNbTriangles, contactCount, contactInfos, contactCapacity);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void cloth_ogcMidphaseEELaunch(
    uint activeClothes,
    uint femClothes,
    uint ogcClothInfo,
    uint contactCount,
    uint contactInfos,
    uint contactCapacity,
    uint updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (pxgWgUniformB(pxgArenaLdU8(updateContactPairs) != 1u))
        return;
    const uint effBlockDimY = (groupDim.y != 0u && groupDim.y <= 2u) ? groupDim.y : 2u;
    const uint3 effGroupDim = uint3(32u, effBlockDimY, 1u);
    for (uint warpY = 0u; warpY < effBlockDimY; ++warpY)
    {
        cloth_ogcMidphaseEELaunch_WarpBodyWgsl<true>(activeClothes, femClothes, ogcClothInfo,
            contactCount, contactInfos, contactCapacity,
            uint3(groupThreadId.x, warpY, 0u), groupId, effGroupDim);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_ogcMidphaseEELaunchSubgroups(
    uint activeClothes,
    uint femClothes,
    uint ogcClothInfo,
    uint contactCount,
    uint contactInfos,
    uint contactCapacity,
    uint updateContactPairs,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint3 groupDim)
{
    if (pxgArenaLdU8(updateContactPairs) != 1u)
        return;

    // Each physical subgroup owns a BV32 traversal. The dispatch dimensions
    // describe two logical warps per workgroup, as on the SPIR-V path.
    const uint warpY = groupThreadId.x >> 5u;
    if (warpY < groupDim.y)
        cloth_ogcMidphaseEELaunch_WarpBodyWgsl<false>(activeClothes, femClothes, ogcClothInfo, contactCount, contactInfos,
            contactCapacity, uint3(groupThreadId.x & 31u, warpY, 0u), groupId, groupDim);
}
#endif


#endif
