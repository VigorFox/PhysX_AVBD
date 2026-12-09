// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device mirrors for the FEM-cloth family:
//   PxsMaterialCore.h, GuBV32.h, femMidphaseScratch.cuh,
//   FEMClothUtil.cuh, deformableUtils.cuh (FEMCollision),
//   attachments.cuh, dataReadWriteHelper.cuh (PxgVelocityReader),
//   deformableCollision.cuh (closest-point queries).
//
// PxgFEMCloth.h, PxgDeformableConstraints.h, PxgDeformableContactInfo.h and
// PxsDeformableSurfaceMaterialCore.h are already mirrored in
// pxg_sc_deformable.slang and are included, not duplicated.
//
// Layouts mirror the host C++ headers byte-for-byte.
//
// Portability notes:
//   * `PxVec3` / `PxVec4` are the shared `PxgVec3` / `PxgVec4` mirrors, so
//     `v[i]` becomes `pxgGet(v, i)` / `pxgFcGet4(v, i)`.
//   * `PxVec4T<PxU32>` is `uint4` plus `pxgFcGet4u`.
//   * `reinterpret_cast` is a C-style cast; `const T*` parameters are `T*`.
//   * `assert` is omitted on GPU targets.

#ifndef PXG_SC_DESCS_FEMCLOTH_SLANG_H
#define PXG_SC_DESCS_FEMCLOTH_SLANG_H

#include "pxg_sc_deformable.slang"
#include "pxg_sc_bvh.slang"

// ---------------------------------------------------------------------------
// PxMaterial.h: PxCombineMode::Enum
static const int PXG_SC_COMBINE_AVERAGE = 0;
static const int PXG_SC_COMBINE_MIN = 1;
static const int PXG_SC_COMBINE_MULTIPLY = 2;
static const int PXG_SC_COMBINE_MAX = 3;

// PxActorFlag::eDISABLE_GRAVITY
static const uint PXG_SC_ACTOR_DISABLE_GRAVITY = 1u << 1;

static const float PXG_SC_MAX_REAL = 3.402823466e+38f;

// PxsMaterialCore.h
struct PxsMaterialData
{
    float dynamicFriction;
    float staticFriction;
    float restitution;
    float damping;
    uint16_t flags;
    uint8_t fricCombineMode;
    uint8_t restCombineMode;
    uint8_t dampingCombineMode;
    uint8_t pad[1];
};

// PxsMaterialCombiner.h: combineScalars
float pxgFcCombineScalars(float a, float b, int combineMode)
{
    if (combineMode == PXG_SC_COMBINE_AVERAGE)
        return 0.5f * (a + b);
    if (combineMode == PXG_SC_COMBINE_MIN)
        return min(a, b);
    if (combineMode == PXG_SC_COMBINE_MULTIPLY)
        return a * b;
    if (combineMode == PXG_SC_COMBINE_MAX)
        return max(a, b);
    return 0.0f;
}

// ---------------------------------------------------------------------------
// PxgDeformableContactInfo.h: the two flags the cloth kernels drive.

void pxgFcFemFemMarkInCollision(inout PxgFemFemContactInfo info, bool inContact)
{
    info.auxInd = (info.auxInd & ~PXG_SC_CONTACT_FLAG_MASK) | (uint(inContact) << 29u);
}

bool pxgFcFemFemIsInCollision(PxgFemFemContactInfo info)
{
    return (info.auxInd & PXG_SC_CONTACT_FLAG_MASK) != 0u;
}

void pxgFcFemOtherMarkInCollision(inout PxgFemOtherContactInfo info, bool inContact)
{
    if (inContact)
        info.rigidMatInd_isInCollision |= PXG_SC_OTHER_COLLISION_FLAG_MASK;
    else
        info.rigidMatInd_isInCollision &= ~PXG_SC_OTHER_COLLISION_FLAG_MASK;
}

bool pxgFcFemOtherIsInCollision(PxgFemOtherContactInfo info)
{
    return (info.rigidMatInd_isInCollision & PXG_SC_OTHER_COLLISION_FLAG_MASK) != 0u;
}

// PxDeformableSurface.h / PxDeformableVolume.h id masks. The shared mirror's
// PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI is `1u << 20` where the host header
// uses `0x000fffff`, so this module keeps its own copies.
static const uint PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI = 0x000fffffu;
static const uint PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_VOLUME_TET = 0x000fffffu;

uint pxgFcGetClothElementIndex(uint compressedId)
{
    return PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI & compressedId;
}

uint pxgFcGetSoftBodyElementIndex(uint compressedId)
{
    return PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_VOLUME_TET & compressedId;
}

// atomicMax on a float. The shared `pxgAtomicMaxFloat` passes its compare and
// value arguments to InterlockedCompareExchange in the wrong order, so the
// store never happens; keep a correct copy here.
void pxgFcAtomicMaxFloat(float* address, float value)
{
    uint* uAddress = (uint*)(uint64_t(address));
    uint oldBits = *uAddress;
    while (true)
    {
        if (asfloat(oldBits) >= value)
            return;
        uint prevBits = 0u;
        InterlockedCompareExchange(*uAddress, oldBits, asuint(value), prevBits);
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

// PxVec3::normalize() / getNormalized(): the shared `pxgNormalize` multiplies
// by the reciprocal, the reference divides. Keep the reference's rounding so
// the same-card A/B stays bit-exact.
float pxgFcNormalize(inout PxgVec3 v)
{
    const float m = pxgMagnitude(v);
    if (m > 0.0f)
        v = v / m;
    return m;
}

PxgVec3 pxgFcNormalized(PxgVec3 v)
{
    const float m = pxgMagnitude(v);
    if (m > 0.0f)
        return v / m;
    return pxgVec3Zero();
}

// PxNodeIndex is a union of {PxU32 mID; PxU32 mLinkID;} and PxU64 mInd.
PxgNodeIndex pxgFcBitCastNodeIndex(uint64_t v)
{
    PxgNodeIndex n;
    n.mID = uint(v & 0xffffffffull);
    n.mLinkID = uint(v >> 32ull);
    return n;
}

// PxParticleGpu.h: getGroup. The shared runtime's phase mask predates
// PxParticlePhaseFlag, so this module defines its own.
static const uint PXG_SC_FEMCLOTH_PHASE_GROUP_MASK = 0x000fffffu;

uint pxgFcGetGroup(uint phase) { return phase & PXG_SC_FEMCLOTH_PHASE_GROUP_MASK; }

// ---------------------------------------------------------------------------
// PxgParticleSystem.h: getParticleMaterial<PxsParticleMaterialData>.

PxsParticleMaterialData pxgFcGetParticleMaterial(PxsParticleMaterialData* materials, uint id, uint stride)
{
    return *(PxsParticleMaterialData*)((uint8_t*)materials + id * stride);
}

// ---------------------------------------------------------------------------
// GuBV32.h / GuBV4.h

static const uint PXG_SC_GU_BV4_CHILD_OFFSET_SHIFT_COUNT = 11u;

struct PxgBV32DataPacked
{
    PxgVec4 mMin[32];
    PxgVec4 mMax[32];
    uint mData[32];
    uint mNbNodes;
    uint mDepth;
    uint padding[2];
};

uint pxgFcBv32IsLeaf(PxgBV32DataPacked* node, uint index) { return node->mData[index] & 1u; }
uint pxgFcBv32NbReferencedPrimitives(PxgBV32DataPacked* node, uint index)
{
    return (node->mData[index] >> 1u) & 63u;
}
uint pxgFcBv32PrimitiveStartIndex(PxgBV32DataPacked* node, uint index) { return node->mData[index] >> 7u; }
uint pxgFcBv32ChildOffset(PxgBV32DataPacked* node, uint index)
{
    return node->mData[index] >> PXG_SC_GU_BV4_CHILD_OFFSET_SHIFT_COUNT;
}

struct PxgBV32DataDepthInfo
{
    uint offset;
    uint count;
};

// femMidphaseScratch.cuh
static const uint PXG_SC_FEM_MIDPHASE_SCRATCH_SIZE = 224u;

struct PxgFemMidphaseScratch
{
    float4* meshVerts;
    uint4* meshVertsIndices;
    PxgBV32DataPacked* bv32PackedNodes;
    int sBv32Nodes[192];
};

struct PxgFemClothRefitMidphaseScratch
{
    float4* meshVerts;
    uint4* meshVertsIndices;
    PxgBV32DataPacked* bv32PackedNodes;
    int sBv32Nodes[192];
    PxgBV32DataDepthInfo* bv32DepthInfo;
    uint* bv32RemapPackedNodeIndex;
};

// ---------------------------------------------------------------------------
// dataReadWriteHelper.cuh: PxgVelocityPackPGS / PxgVelocityPackTGS /
// PxgVelocityReader.

struct PxgVelocityPackPGS
{
    PxgVec3 linVel;
    PxgVec3 angVel;
};

struct PxgVelocityPackTGS
{
    PxgVec3 linVel;
    PxgVec3 angVel;
    PxgVec3 linDelta;
    PxgVec3 angDelta;
};

struct PxgVelocityReader
{
    uint* solverBodyIndices;

    float4* artiLinkVelocities;
    uint maxLinks;
    uint nbArticulations;
    uint artiOffset;

    uint numSolverBodies;
    float4* solverBodyDeltaVel;
    float4* initialVel;
};

PxgVelocityReader pxgFcMakeVelocityReader(PxgPrePrepDesc* preDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, uint numSolverBodies)
{
    PxgVelocityReader reader;
    reader.solverBodyIndices = preDesc->solverBodyIndices;
    reader.artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    reader.maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    reader.nbArticulations = artiCoreDesc->nbArticulations;
    reader.artiOffset = reader.maxLinks * reader.nbArticulations;
    reader.solverBodyDeltaVel = sharedDesc->iterativeData.solverBodyVelPool +
        solverCoreDesc->accumulatedBodyDeltaVOffset;
    reader.initialVel = solverCoreDesc->outSolverVelocity;
    reader.numSolverBodies = numSolverBodies;
    return reader;
}

uint pxgFcReadVelocitiesPGS(PxgVelocityReader reader, PxgNodeIndex rigidId, out PxgVelocityPackPGS result)
{
    const uint solverBodyIdx = pxgNodeIndexIsStaticBody(rigidId) ? 0u : reader.solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * reader.maxLinks;
        float4* vels = &reader.artiLinkVelocities[index];
        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

        result.linVel = pxgLoad3(vels[linkID]);
        result.angVel = pxgLoad3(vels[linkID + reader.artiOffset]);
    }
    else
    {
        result.linVel = pxgLoad3(reader.initialVel[solverBodyIdx]) +
            pxgLoad3(reader.solverBodyDeltaVel[solverBodyIdx]);
        result.angVel = pxgLoad3(reader.initialVel[solverBodyIdx + reader.numSolverBodies]) +
            pxgLoad3(reader.solverBodyDeltaVel[solverBodyIdx + reader.numSolverBodies]);
    }
    return solverBodyIdx;
}

uint pxgFcReadVelocitiesTGS(PxgVelocityReader reader, PxgNodeIndex rigidId, out PxgVelocityPackTGS result)
{
    const uint solverBodyIdx = pxgNodeIndexIsStaticBody(rigidId) ? 0u : reader.solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * reader.maxLinks;
        float4* vels = &reader.artiLinkVelocities[index];
        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

        const float4 linearVelocity = vels[linkID];
        const float4 angularVelocity = vels[linkID + reader.artiOffset];
        const float4 linDelta = vels[linkID + reader.artiOffset + reader.artiOffset];
        const float4 angDelta = vels[linkID + reader.artiOffset + reader.artiOffset + reader.artiOffset];

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = reader.solverBodyDeltaVel[solverBodyIdx];
        const float4 vel1 = reader.solverBodyDeltaVel[solverBodyIdx + reader.numSolverBodies];
        const float4 vel2 = reader.solverBodyDeltaVel[solverBodyIdx + reader.numSolverBodies + reader.numSolverBodies];

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
    return solverBodyIdx;
}

// ---------------------------------------------------------------------------
// atomic.cuh / deformableUtils.cuh position-delta accumulators.

void pxgFcAtomicAddVec3Only(float4* target, PxgVec3 v)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
}

void pxgFcAtomicAddVec3W(float4* target, PxgVec3 v, float w)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
    pxgAtomicAdd(&target->w, w);
}

bool pxgFcIsZero(PxgVec3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }

void pxgFcUpdateTriPositionDelta(float4* outputDeltaPositions, uint4 triVertIndices,
    PxgVec3 deltaPosition, float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.x], deltaPosition * invMassBary.x, constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.y], deltaPosition * invMassBary.y, constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.z], deltaPosition * invMassBary.z, constraintWeight);
}

void pxgFcUpdateTriPositionDeltaNoCount(float4* outputDeltaPositions, uint4 triVertIndices,
    PxgVec3 deltaPosition, float4 invMassBary)
{
    if (invMassBary.x > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.x], deltaPosition * invMassBary.x, 0.0f);
    if (invMassBary.y > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.y], deltaPosition * invMassBary.y, 0.0f);
    if (invMassBary.z > 0.0f)
        pxgFcAtomicAddVec3W(&outputDeltaPositions[triVertIndices.z], deltaPosition * invMassBary.z, 0.0f);
}

// ---------------------------------------------------------------------------
// deformableCollision.cuh: closest-point queries.

static const float PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD = 1.0e-6f;
static const float PXG_SC_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD =
    1.0f - PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD;

PxgVec3 pxgFcClosestPtPointTriangle(PxgVec3 p, PxgVec3 a, PxgVec3 b, PxgVec3 c, out float s, out float t)
{
    // Check if P in vertex region outside A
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

    // Check if P in vertex region outside B
    const PxgVec3 bp = p - b;
    const float d3 = pxgDot(ab, bp);
    const float d4 = pxgDot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
    {
        s = 1.0f;
        t = 0.0f;
        return b;
    }

    // Check if P in edge region of AB
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f)
    {
        const float v = d1 / (d1 - d3);
        s = v;
        t = 0.0f;
        return a + ab * v;
    }

    // Check if P in vertex region outside C
    const PxgVec3 cp = p - c;
    const float d5 = pxgDot(ab, cp);
    const float d6 = pxgDot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
    {
        s = 0.0f;
        t = 1.0f;
        return c;
    }

    // Check if P in edge region of AC
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
    {
        const float w = d2 / (d2 - d6);
        s = 0.0f;
        t = w;
        return a + ac * w;
    }

    // Check if P in edge region of BC
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f)
    {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        s = 1.0f - w;
        t = w;
        return b + (c - b) * w;
    }

    // P inside face region
    const float denom = 1.0f / (va + vb + vc);
    const float v = vb * denom;
    const float w = vc * denom;
    s = v;
    t = w;
    return a + ab * v + ac * w;
}

void pxgFcClosestPtPointEdge(PxgVec3 v0, PxgVec3 ev0, PxgVec3 ev1, out float w)
{
    const PxgVec3 r = ev1 - ev0;
    const float d2 = pxgDot(r, r);

    w = (d2 > 0.0f) ? clamp(pxgDot(r, v0 - ev0) / d2, 0.0f, 1.0f) : 0.5f;
}

// Computes the closest points on two infinite lines. Returns false when the
// edges are parallel or degenerate.
bool pxgFcClosestPtLineLine(PxgVec3 e0v0, PxgVec3 e0v1, PxgVec3 e1v0, PxgVec3 e1v1,
    out float s, out float t, out float distSq)
{
    const PxgVec3 r0 = e0v1 - e0v0;
    const PxgVec3 r1 = e1v1 - e1v0;
    const PxgVec3 d = e1v0 - e0v0;

    const float r0Len2 = pxgMagnitudeSquared(r0);
    const float r1Len2 = pxgMagnitudeSquared(r1);

    // Handle degenerate edges: return midpoints.
    if (r0Len2 < 1.0e-18f || r1Len2 < 1.0e-18f)
    {
        s = 0.0f;
        t = 0.0f;
        distSq = pxgMagnitudeSquared(d);
        return false;
    }

    const float r0Len = sqrt(r0Len2);
    const float r1Len = sqrt(r1Len2);

    const PxgVec3 u0 = r0 / r0Len;
    const PxgVec3 u1 = r1 / r1Len;

    const float cosTheta = abs(pxgDot(u0, u1));

    // Edges are nearly parallel (angle < 0.81).
    if (cosTheta > 0.9999f)
    {
        const float tProj = pxgDot(e0v0 - e1v0, r1) / r1Len2;
        t = tProj;
        s = 0.0f;

        const PxgVec3 pt0 = e0v0;
        const PxgVec3 pt1 = e1v0 + r1 * tProj;
        distSq = pxgMagnitudeSquared(pt1 - pt0);
        return false;
    }

    const float a01 = -pxgDot(u0, u1);
    const float b0 = pxgDot(u0, d) / r0Len;
    const float b1 = -pxgDot(u1, d) / r1Len;

    const float det = 1.0f - a01 * a01;

    if (det < 1.0e-9f)
    {
        s = 0.0f;
        t = 0.0f;
        distSq = pxgMagnitudeSquared(d);
        return false;
    }

    const float invDet = 1.0f / det;
    s = (b0 - b1 * a01) * invDet;
    t = (b1 - a01 * b0) * invDet;

    const PxgVec3 pt0 = e0v0 + r0 * s;
    const PxgVec3 pt1 = e1v0 + r1 * t;
    distSq = pxgMagnitudeSquared(pt1 - pt0);

    return true;
}

// Computes the closest points on two finite edges.
bool pxgFcClosestPtEdgeEdge(PxgVec3 e0v0, PxgVec3 e0v1, PxgVec3 e1v0, PxgVec3 e1v1,
    inout float s, inout float t, inout float distSq)
{
    if (!pxgFcClosestPtLineLine(e0v0, e0v1, e1v0, e1v1, s, t, distSq))
        return false; // Degenerate edges

    // Falls back to point-edge distance.
    if (s < 0.0f || s > 1.0f || t < 0.0f || t > 1.0f)
    {
        float w[4];
        pxgFcClosestPtPointEdge(e0v0, e1v0, e1v1, w[0]);
        pxgFcClosestPtPointEdge(e0v1, e1v0, e1v1, w[1]);
        pxgFcClosestPtPointEdge(e1v0, e0v0, e0v1, w[2]);
        pxgFcClosestPtPointEdge(e1v1, e0v0, e0v1, w[3]);

        float candidates[4][2];
        candidates[0][0] = 0.0f; candidates[0][1] = w[0];
        candidates[1][0] = 1.0f; candidates[1][1] = w[1];
        candidates[2][0] = w[2]; candidates[2][1] = 0.0f;
        candidates[3][0] = w[3]; candidates[3][1] = 1.0f;

        int minIndex = 0;
        distSq = PXG_SC_MAX_REAL;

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

// ---------------------------------------------------------------------------
// deformableUtils.cuh: FEMCollision (cloth instantiation).

struct FEMCollision
{
    bool isTGS;

    // Rigid body
    uint rigidBodyReferenceCount;
    float rigidBodyFriction;
    int frictionCombineMode;

    // Deformable body
    float deformableFriction;
    PxgVec3 deformableLinDelta;
    PxgVec3 deformableVertexInvMasses; // After mass-splitting.

    // Constraint
    PxgVec3 normal;
    PxgVec3 tangent;
    PxgVec3 raXn;
    PxgVec3 raXt;
    float deltaLambdaN;
    float deltaLambdaT;
    float accumulatedDeltaLambdaN;
};

FEMCollision pxgFcMakeFEMCollision()
{
    FEMCollision c;
    c.isTGS = true;
    c.rigidBodyReferenceCount = 1u;
    c.rigidBodyFriction = 0.0f;
    c.frictionCombineMode = PXG_SC_COMBINE_AVERAGE;
    c.deformableFriction = 0.0f;
    c.deformableLinDelta = pxgVec3Zero();
    c.deformableVertexInvMasses = pxgVec3Zero();
    c.normal = pxgVec3Zero();
    c.tangent = pxgVec3Zero();
    c.raXn = pxgVec3Zero();
    c.raXt = pxgVec3Zero();
    c.deltaLambdaN = 0.0f;
    c.deltaLambdaT = 0.0f;
    c.accumulatedDeltaLambdaN = 0.0f;
    return c;
}

float pxgFcFemCollisionCombinedFriction(FEMCollision c)
{
    return pxgFcCombineScalars(c.rigidBodyFriction, c.deformableFriction, c.frictionCombineMode);
}

int pxgFcFemCollisionGlobalRigidBodyId(PxgPrePrepDesc* prePrepDesc, PxgNodeIndex rigidId,
    uint numSolverBodies, uint maxLinksPerArticulation)
{
    // Articulation buckets are keyed per-LINK (not per-articulation) so the
    // reference count matches accumulateRigidDeltas' per-link grouping.
    // Layout: [0..numSolverBodies) = rigid-body slots,
    //         [numSolverBodies..end) = numArticulations * maxLinksPerArticulation.
    if (pxgNodeIndexIsStaticBody(rigidId))
        return -1;

    const uint solverBodyIdx = prePrepDesc->solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    return (pxgNodeIndexIsArticulation(rigidId) != 0u)
        ? int(numSolverBodies + solverBodyIdx * maxLinksPerArticulation + pxgNodeIndexArticulationLinkId(rigidId))
        : int(solverBodyIdx);
}

void pxgFcFemCollisionReadRigidBody(inout FEMCollision c, PxgNodeIndex rigidId, int globalRigidBodyId,
    float rigidInvMass, uint* rigidBodyReferenceCounts, PxsMaterialData* rigidMaterial)
{
    c.rigidBodyReferenceCount = 1u;

    // Query the reference count for the rigid body.
    if (rigidBodyReferenceCounts != nullptr && globalRigidBodyId != -1 && rigidInvMass != 0.0f)
        c.rigidBodyReferenceCount = rigidBodyReferenceCounts[globalRigidBodyId];

    if (rigidMaterial != nullptr)
    {
        c.rigidBodyFriction = rigidMaterial->dynamicFriction;
        c.frictionCombineMode = int(rigidMaterial->fricCombineMode);
    }
    else
    {
        c.rigidBodyFriction = 0.0f;
        c.frictionCombineMode = PXG_SC_COMBINE_MAX;
    }
}

void pxgFcFemCollisionWriteRigidBody(PxgVec3 deltaLinVel0, PxgVec3 deltaAngVel0,
    float4* rigidDeltaVel, uint workIndex0, uint workIndex1, float count)
{
    rigidDeltaVel[workIndex0] = float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count);
    rigidDeltaVel[workIndex1] = float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f);
}

PxgVec3 pxgFcFemCollisionReadCloth(inout FEMCollision c, PxgFEMCloth* cloth, uint elementId, float4 bc,
    PxsDeformableSurfaceMaterialData* materials, bool countReferenceOnly)
{
    // Note: PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI == PXG_SC_MAX_NB_DEFORMABLE_SURFACE_VTX
    if (elementId == PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI)
    {
        c.deformableVertexInvMasses = pxgVec3Zero();
        return c.deformableVertexInvMasses;
    }

    float4* clothPosDeltas = cloth->mAccumulatedDeltaPos;
    float4 clothDelta;

    if (bc.w == 0.0f) // Cloth triangle
    {
        const uint4 triVertId = cloth->mTriangleVertexIndices[elementId];
        const float4 pd0 = clothPosDeltas[triVertId.x];
        const float4 pd1 = clothPosDeltas[triVertId.y];
        const float4 pd2 = clothPosDeltas[triVertId.z];

        clothDelta = pd0 * bc.x + pd1 * bc.y + pd2 * bc.z;
        c.deformableVertexInvMasses = pxgVec3(pd0.w, pd1.w, pd2.w);

        if (!countReferenceOnly)
        {
            const uint16_t globalMaterialIndex = cloth->mMaterialIndices[elementId];
            c.deformableFriction = (materials != nullptr) ? materials[globalMaterialIndex].dynamicFriction : 0.0f;

            // Query the reference count for the cloth.
            PxgVec3 deformableVertexReferenceCount;
            deformableVertexReferenceCount.x = cloth->mDeltaPos[triVertId.x].w;
            deformableVertexReferenceCount.y = cloth->mDeltaPos[triVertId.y].w;
            deformableVertexReferenceCount.z = cloth->mDeltaPos[triVertId.z].w;

            // Mass-splitting
            c.deformableVertexInvMasses = pxgMul(c.deformableVertexInvMasses, deformableVertexReferenceCount);
        }
    }
    else // Cloth vertex
    {
        clothDelta = clothPosDeltas[elementId];
        c.deformableVertexInvMasses = pxgVec3(clothDelta.w, 0.0f, 0.0f);

        if (!countReferenceOnly)
        {
            c.deformableFriction = (materials != nullptr) ? cloth->mDynamicFrictions[elementId] : 0.0f;

            // Query the reference count for the cloth.
            const float deformableVertexReferenceCount = cloth->mDeltaPos[elementId].w;

            // Mass-splitting
            c.deformableVertexInvMasses.x *= deformableVertexReferenceCount;
        }
    }

    c.deformableLinDelta = pxgVec3(clothDelta.x, clothDelta.y, clothDelta.z);

    return c.deformableVertexInvMasses;
}

void pxgFcFemCollisionWriteCloth(FEMCollision c, PxgFEMCloth* cloth, uint elementId, float4 bc, PxgVec3 deltaPos)
{
    if (bc.w == 0.0f) // Cloth triangle
    {
        float bcPtr[4];
        bcPtr[0] = bc.x; bcPtr[1] = bc.y; bcPtr[2] = bc.z; bcPtr[3] = bc.w;
        const uint4 triVertInds = cloth->mTriangleVertexIndices[elementId];
        uint triVertices[4];
        triVertices[0] = triVertInds.x; triVertices[1] = triVertInds.y;
        triVertices[2] = triVertInds.z; triVertices[3] = triVertInds.w;

        for (uint it = 0u; it < 3u; ++it)
        {
            if (pxgGet(c.deformableVertexInvMasses, it) > 0.0f)
            {
                const PxgVec3 dP = deltaPos * (pxgGet(c.deformableVertexInvMasses, it) * bcPtr[it]);
                pxgAtomicAdd(&cloth->mDeltaPos[triVertices[it]].x, dP.x);
                pxgAtomicAdd(&cloth->mDeltaPos[triVertices[it]].y, dP.y);
                pxgAtomicAdd(&cloth->mDeltaPos[triVertices[it]].z, dP.z);
            }
        }
    }
    else // Cloth vertex
    {
        if (c.deformableVertexInvMasses.x > 0.0f)
        {
            const PxgVec3 dP = deltaPos * c.deformableVertexInvMasses.x;
            pxgAtomicAdd(&cloth->mDeltaPos[elementId].x, dP.x);
            pxgAtomicAdd(&cloth->mDeltaPos[elementId].y, dP.y);
            pxgAtomicAdd(&cloth->mDeltaPos[elementId].z, dP.z);
        }
    }
}

bool pxgFcFemCollisionInitialize(inout FEMCollision c, float4 fricTan0_invMass0,
    PxgFemRigidConstraintBlock* constraint, float appliedForceRef, PxgNodeIndex rigidId,
    PxgVelocityReader velocityReader, float dt, PxgVec3 bc, bool wasActive, bool checkOnlyActivity,
    uint threadIndexInWarp)
{
    // PBD way of applying constraints
    c.accumulatedDeltaLambdaN = appliedForceRef;

    const float threshold = 1.0e-14f;
    const float invDt = 1.0f / dt;

    const float4 raXn_resp = constraint->raXn_resp[threadIndexInWarp];
    const float4 normal_biasW = constraint->normal_errorW[threadIndexInWarp];
    const float4 raXnF0_resp = constraint->raXnF0_resp[threadIndexInWarp];
    const float4 raXnF1_resp = constraint->raXnF1_resp[threadIndexInWarp];
    const float maxPenBias = constraint->maxPenBias[threadIndexInWarp];

    c.normal = pxgVec3(normal_biasW.x, normal_biasW.y, normal_biasW.z);
    const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
    const PxgVec3 fric1 = pxgCross(c.normal, fric0);

    const float initPen = normal_biasW.w;

    c.raXn = pxgVec3(raXn_resp.x, raXn_resp.y, raXn_resp.z);

    float CN;
    float normalVel;
    PxgVec3 relLinDelta;
    PxgVec3 angDelta = pxgVec3Zero();
    PxgVec3 linVel;
    PxgVec3 angVel;

    if (c.isTGS)
    {
        PxgVelocityPackTGS rigidStateVec;
        pxgFcReadVelocitiesTGS(velocityReader, rigidId, rigidStateVec);

        linVel = rigidStateVec.linVel;
        angVel = rigidStateVec.angVel;

        normalVel = pxgDot(linVel, c.normal) + pxgDot(angVel, c.raXn);
        relLinDelta = rigidStateVec.linDelta - c.deformableLinDelta;
        angDelta = rigidStateVec.angDelta;

        const float error = (initPen + pxgDot(relLinDelta, c.normal) + pxgDot(angDelta, c.raXn)) * invDt;

        // maxPenBias is negative.
        const float errorBiased = max(maxPenBias, error);

        CN = errorBiased + normalVel;
    }
    else
    {
        PxgVelocityPackPGS rigidStateVec;
        pxgFcReadVelocitiesPGS(velocityReader, rigidId, rigidStateVec);

        linVel = rigidStateVec.linVel;
        angVel = rigidStateVec.angVel;

        normalVel = pxgDot(linVel, c.normal) + pxgDot(angVel, c.raXn);
        relLinDelta = -c.deformableLinDelta;

        const float error = (initPen + pxgDot(relLinDelta, c.normal)) * invDt;

        // maxPenBias is negative.
        const float errorBiased = max(maxPenBias, error);

        CN = errorBiased + normalVel;
    }

    const bool isActive = wasActive || CN < 0.0f;
    c.deltaLambdaN = 0.0f;

    if (checkOnlyActivity)
        return isActive;

    if (!isActive)
        return false;

    // Deformable body term in the denominator of the impulse calculation.
    const float deformableInvMass_massSplitting = pxgDot(pxgMul(bc, bc), c.deformableVertexInvMasses);

    const float rigidRefCount = float(c.rigidBodyReferenceCount);
    const float unitResponse = rigidRefCount * raXn_resp.w + deformableInvMass_massSplitting;
    const float invDenom = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

    c.deltaLambdaN = max(-CN * invDenom, -c.accumulatedDeltaLambdaN);
    c.accumulatedDeltaLambdaN += c.deltaLambdaN;

    // Friction constraint in the tangent direction.
    const PxgVec3 raXnF0 = pxgVec3(raXnF0_resp.x, raXnF0_resp.y, raXnF0_resp.z);
    const PxgVec3 raXnF1 = pxgVec3(raXnF1_resp.x, raXnF1_resp.y, raXnF1_resp.z);

    const float tanVel0 = pxgDot(linVel, fric0) + pxgDot(angVel, raXnF0);
    const float tanVel1 = pxgDot(linVel, fric1) + pxgDot(angVel, raXnF1);

    const float CT0 = (pxgDot(fric0, relLinDelta) + pxgDot(angDelta, raXnF0)) * invDt + tanVel0;
    const float CT1 = (pxgDot(fric1, relLinDelta) + pxgDot(angDelta, raXnF1)) * invDt + tanVel1;
    const PxgVec3 relTanDelta = fric0 * CT0 + fric1 * CT1;
    const float tanMagSq = pxgMagnitudeSquared(relTanDelta);

    if (tanMagSq > threshold)
    {
        const float CT = sqrt(tanMagSq);
        const float invTanMag = 1.0f / CT;
        c.tangent = relTanDelta * invTanMag;

        const float frac0 = pxgDot(c.tangent, fric0);
        const float frac1 = pxgDot(c.tangent, fric1);
        c.raXt = raXnF0 * frac0 + raXnF1 * frac1;

        // Using two precomputed orthonormal tangent directions.
        const float unitResponseT0 = rigidRefCount * raXnF0_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom0 = (unitResponseT0 > 0.0f) ? (1.0f / unitResponseT0) : 0.0f;

        const float unitResponseT1 = rigidRefCount * raXnF1_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom1 = (unitResponseT1 > 0.0f) ? (1.0f / unitResponseT1) : 0.0f;

        const float deltaLambdaT0 = CT0 * invTanDenom0;
        const float deltaLambdaT1 = CT1 * invTanDenom1;

        c.deltaLambdaT = sqrt(deltaLambdaT0 * deltaLambdaT0 + deltaLambdaT1 * deltaLambdaT1);
        c.deltaLambdaT = -min(c.deltaLambdaT, pxgFcFemCollisionCombinedFriction(c) * abs(c.deltaLambdaN));
    }

    return true;
}

float pxgFcFemCollisionComputeRigidChange(inout FEMCollision c, out PxgVec3 deltaLinVel0,
    out PxgVec3 deltaAngVel0, PxgNodeIndex rigidId, float rigidInvMass)
{
    const float rigidRefCount = float(c.rigidBodyReferenceCount);

    deltaAngVel0 = (pxgNodeIndexIsArticulation(rigidId) != 0u)
        ? c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT
        : (c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT) * rigidRefCount;

    deltaLinVel0 = (c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * rigidInvMass * rigidRefCount;

    return c.accumulatedDeltaLambdaN;
}

float pxgFcFemCollisionComputeFEMChange(FEMCollision c, out PxgVec3 deltaPos, float dt)
{
    deltaPos = -(c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * dt;
    return c.accumulatedDeltaLambdaN;
}

// ---------------------------------------------------------------------------
// attachments.cuh: calculateAttachmentDeltaImpulse{PGS,TGS}.

PxgVec3 pxgFcCalculateAttachmentDeltaImpulsePGS(float4 raXn0_biasW, float4 raXn1_biasW,
    float4 raXn2_biasW, float4 velMultiplierXYZ_invMassW, PxgVelocityPackPGS vel0, PxgVec3 linVel1,
    float attachPointInvMass, float attachPointInvMassSplit, uint rigidBodyReferenceCount,
    float invDt, float biasFactor, out PxgVec3 deltaLinVel, out PxgVec3 deltaAngVel)
{
    const PxgVec3 raXn0 = pxgVec3(raXn0_biasW.x, raXn0_biasW.y, raXn0_biasW.z);
    const PxgVec3 raXn1 = pxgVec3(raXn1_biasW.x, raXn1_biasW.y, raXn1_biasW.z);
    const PxgVec3 raXn2 = pxgVec3(raXn2_biasW.x, raXn2_biasW.y, raXn2_biasW.z);

    // Compute the normal velocity of the constraint.
    const float velOfRigidAtAttachmentPointX = vel0.linVel.x + pxgDot(vel0.angVel, raXn0);
    const float velOfRigidAtAttachmentPointY = vel0.linVel.y + pxgDot(vel0.angVel, raXn1);
    const float velOfRigidAtAttachmentPointZ = vel0.linVel.z + pxgDot(vel0.angVel, raXn2);

    // raXn*_biasW.w is ((rigidBodyCoM + comToPoint) - attachedPointLocation).*
    const float positionErrorX = raXn0_biasW.w;
    const float positionErrorY = raXn1_biasW.w;
    const float positionErrorZ = raXn2_biasW.w;

    // Mass-splitting adjustment of the constraint denominator: prep baked
    // velMult = 1/(R + D); at solve time the per-vertex-refCount split
    // denominator D' is used so N constraints sharing the rigid see
    // velMult' = 1/(N*R + D').
    const float refN = float(rigidBodyReferenceCount);
    const float denomBias = refN * attachPointInvMass - attachPointInvMassSplit;
    const float adjVelMult0 = 1.0f / (refN / velMultiplierXYZ_invMassW.x - denomBias);
    const float adjVelMult1 = 1.0f / (refN / velMultiplierXYZ_invMassW.y - denomBias);
    const float adjVelMult2 = 1.0f / (refN / velMultiplierXYZ_invMassW.z - denomBias);

    // Bias impulse (Erin Catto, Sequential Impulses, slide 22).
    const PxgVec3 velError = pxgVec3(linVel1.x - positionErrorX * biasFactor * invDt,
        linVel1.y - positionErrorY * biasFactor * invDt,
        linVel1.z - positionErrorZ * biasFactor * invDt);

    const float deltaF0 = (velError.x - velOfRigidAtAttachmentPointX) * adjVelMult0;
    const float deltaF1 = (velError.y - velOfRigidAtAttachmentPointY) * adjVelMult1;
    const float deltaF2 = (velError.z - velOfRigidAtAttachmentPointZ) * adjVelMult2;

    const PxgVec3 deltaImpulse = pxgVec3(deltaF0, deltaF1, deltaF2);

    const float invMass0 = velMultiplierXYZ_invMassW.w;

    deltaLinVel = deltaImpulse * invMass0;
    deltaAngVel = raXn0 * deltaF0 + raXn1 * deltaF1 + raXn2 * deltaF2;

    return deltaImpulse;
}

PxgVec3 pxgFcCalculateAttachmentDeltaImpulsePGS(uint offset, PxgFEMRigidAttachmentConstraint* constraint,
    PxgVelocityPackPGS vel0, PxgVec3 linVel1, float attachPointInvMass, float attachPointInvMassSplit,
    float invDt, float biasFactor, out PxgVec3 deltaLinVel, out PxgVec3 deltaAngVel)
{
    return pxgFcCalculateAttachmentDeltaImpulsePGS(constraint->raXn0_biasW[offset],
        constraint->raXn1_biasW[offset], constraint->raXn2_biasW[offset],
        constraint->velMultiplierXYZ_invMassW[offset], vel0, linVel1, attachPointInvMass,
        attachPointInvMassSplit, constraint->rigidBodyReferenceCount[offset], invDt, biasFactor,
        deltaLinVel, deltaAngVel);
}

PxgVec3 pxgFcCalculateAttachmentDeltaImpulseTGS(float4 raXn0_biasW, float4 raXn1_biasW,
    float4 raXn2_biasW, float4 velMultiplierXYZ_invMassW, PxgVelocityPackTGS vel0, PxgVec3 linDelta1,
    float attachPointInvMass, float attachPointInvMassSplit, uint rigidBodyReferenceCount,
    float dt, float biasCoefficient, bool isVelocityIteration, out PxgVec3 deltaLinVel,
    out PxgVec3 deltaAngVel)
{
    const PxgVec3 raXn0 = pxgVec3(raXn0_biasW.x, raXn0_biasW.y, raXn0_biasW.z);
    const PxgVec3 raXn1 = pxgVec3(raXn1_biasW.x, raXn1_biasW.y, raXn1_biasW.z);
    const PxgVec3 raXn2 = pxgVec3(raXn2_biasW.x, raXn2_biasW.y, raXn2_biasW.z);

    const float velOfRigidAtAttachmentPoint0 = vel0.linVel.x + pxgDot(vel0.angVel, raXn0);
    const float velOfRigidAtAttachmentPoint1 = vel0.linVel.y + pxgDot(vel0.angVel, raXn1);
    const float velOfRigidAtAttachmentPoint2 = vel0.linVel.z + pxgDot(vel0.angVel, raXn2);

    const PxgVec3 linDelta = linDelta1 - vel0.linDelta;

    const float positionErrorX = raXn0_biasW.w;
    const float positionErrorY = raXn1_biasW.w;
    const float positionErrorZ = raXn2_biasW.w;

    // Velocity-space TGS code path matching FEMCollision: lift position-space
    // terms to velocity via *invDt; biasCoefficient scales only the Baumgarte
    // position-error term.
    const float invDt = 1.0f / dt;
    const PxgVec3 tgsErrVel = pxgVec3(
        (linDelta.x - pxgDot(vel0.angDelta, raXn0) - positionErrorX * biasCoefficient) * invDt,
        (linDelta.y - pxgDot(vel0.angDelta, raXn1) - positionErrorY * biasCoefficient) * invDt,
        (linDelta.z - pxgDot(vel0.angDelta, raXn2) - positionErrorZ * biasCoefficient) * invDt);

    // Velocity iteration zeros the rigid-body velocity contribution.
    const float velIterScale = isVelocityIteration ? 0.0f : 1.0f;

    // Mass-splitting adjustment of the constraint denominator (as in PGS path).
    const float refN = float(rigidBodyReferenceCount);
    const float denomBias = refN * attachPointInvMass - attachPointInvMassSplit;
    const float adjVelMult0 = 1.0f / (refN / velMultiplierXYZ_invMassW.x - denomBias);
    const float adjVelMult1 = 1.0f / (refN / velMultiplierXYZ_invMassW.y - denomBias);
    const float adjVelMult2 = 1.0f / (refN / velMultiplierXYZ_invMassW.z - denomBias);

    const float deltaF0 = (tgsErrVel.x - velOfRigidAtAttachmentPoint0 * velIterScale) * adjVelMult0;
    const float deltaF1 = (tgsErrVel.y - velOfRigidAtAttachmentPoint1 * velIterScale) * adjVelMult1;
    const float deltaF2 = (tgsErrVel.z - velOfRigidAtAttachmentPoint2 * velIterScale) * adjVelMult2;

    const PxgVec3 deltaImpulse = pxgVec3(deltaF0, deltaF1, deltaF2);

    deltaLinVel = deltaImpulse * velMultiplierXYZ_invMassW.w;
    deltaAngVel = raXn0 * deltaF0 + raXn1 * deltaF1 + raXn2 * deltaF2;

    return deltaImpulse;
}

PxgVec3 pxgFcCalculateAttachmentDeltaImpulseTGS(uint offset, PxgFEMRigidAttachmentConstraint* constraint,
    PxgVelocityPackTGS vel0, PxgVec3 linDelta1, float attachPointInvMass, float attachPointInvMassSplit,
    float dt, float biasCoefficient, bool isVelocityIteration, out PxgVec3 deltaLinVel,
    out PxgVec3 deltaAngVel)
{
    return pxgFcCalculateAttachmentDeltaImpulseTGS(constraint->raXn0_biasW[offset],
        constraint->raXn1_biasW[offset], constraint->raXn2_biasW[offset],
        constraint->velMultiplierXYZ_invMassW[offset], vel0, linDelta1, attachPointInvMass,
        attachPointInvMassSplit, constraint->rigidBodyReferenceCount[offset], dt, biasCoefficient,
        isVelocityIteration, deltaLinVel, deltaAngVel);
}

// ---------------------------------------------------------------------------
// FEMClothUtil.cuh: constants and math.

static const float PXG_SC_FEMCLOTH_SQRT2 = 1.4142135623730950488016887242097f;
static const float PXG_SC_FEMCLOTH_SQRT3 = 1.7320508075688772935274463415059f;
static const float PXG_SC_FEMCLOTH_THRESHOLD = 1.0e-14f;
static const float PXG_SC_FEMCLOTH_NORMAL_FALLBACK_DISTSQ = 1.0e-10f;
static const float PXG_SC_FEMCLOTH_PI = 3.14159265358979323846f;
static const float PXG_SC_FEMCLOTH_HALF_PI = 1.57079632679489661923f;
static const float PXG_SC_FEMCLOTH_2PI = 6.28318530717958647692f;
static const float PXG_SC_FEMCLOTH_2PI_INV = 0.15915494309189533576888376337251f;

// Extract rotation R [r0, r1] from F [f0, f1] in 2D.
void pxgFcExtractRotation2D(out PxgVec3 r0, out PxgVec3 r1, PxgVec3 f0, PxgVec3 f1)
{
    // R: rotation part of F (by polar decomposition).
    // F^T * F = [S2[0], S2[2]]
    //           [S2[2], S2[1]]
    const PxgVec3 S2 = pxgVec3(pxgDot(f0, f0), pxgDot(f1, f1), pxgDot(f0, f1));
    const float det = S2.x * S2.y - S2.z * S2.z;

    if (det < PXG_SC_FEMCLOTH_THRESHOLD)
    {
        r0 = pxgVec3(1.0f, 0.0f, 0.0f);
        r1 = pxgVec3(0.0f, 1.0f, 0.0f);
        return;
    }

    const float s0 = sqrt(det);
    const float t = sqrt(S2.x + S2.y + 2.0f * s0);

    if (t < PXG_SC_FEMCLOTH_THRESHOLD)
    {
        r0 = pxgVec3(1.0f, 0.0f, 0.0f);
        r1 = pxgVec3(0.0f, 1.0f, 0.0f);
        return;
    }
    const float tInv = 1.0f / t;

    PxgVec3 S = S2;
    S.x += s0;
    S.y += s0;
    S = S * tInv;

    const float sDet = S.x * S.y - S.z * S.z;

    if (sDet < PXG_SC_FEMCLOTH_THRESHOLD)
    {
        r0 = pxgVec3(1.0f, 0.0f, 0.0f);
        r1 = pxgVec3(0.0f, 1.0f, 0.0f);
        return;
    }

    const float sDetInv = 1.0f / sDet;

    const PxgVec3 SInv = pxgVec3(S.y, S.x, -S.z) * sDetInv;

    // R = [r0 r1]
    r0 = f0 * SInv.x + f1 * SInv.z;
    r1 = f0 * SInv.z + f1 * SInv.y;
}

// Approximated atan2: max error of ~1/10000.
float pxgFcAtanApprox(float x)
{
    const float x2 = x * x;
    return x * (0.99997726f + x2 * (-0.33262347f + x2 * (0.19354346f + x2 * (-0.11643287f +
        x2 * (0.05265332f + x2 * (-0.01172120f))))));
}

float pxgFcAtan2Approx(float y, float x)
{
    const bool swap = abs(x) < abs(y);
    const float input = swap ? (x / y) : (y / x);
    float output = pxgFcAtanApprox(input);

    output = swap ? (input >= 0.0f ? PXG_SC_FEMCLOTH_HALF_PI : -PXG_SC_FEMCLOTH_HALF_PI) - output : output;

    if (x < 0.0f)
        output += (y >= 0.0f ? PXG_SC_FEMCLOTH_PI : -PXG_SC_FEMCLOTH_PI);

    return output;
}

bool pxgFcVelocityClamping(inout float4 pos, inout float4 vel, inout float4 accumDelta, float maxVel,
    float dt, float4 prevPos)
{
    const float maxVelSq = maxVel * maxVel;
    const float velMagSq = pxgMagnitudeSquared(pxgLoad3(vel));
    if (velMagSq > maxVelSq)
    {
        vel = vel * (maxVel / sqrt(velMagSq));
        float4 newPos = prevPos + vel * dt;
        newPos.w = pos.w;
        vel.w = pos.w;

        const float4 delta = newPos - pos;
        pos = newPos;
        accumDelta += delta;
        return true; // Velocity is clamped.
    }

    return false; // Velocity is not clamped.
}

// XPBD delta lambda, three vertex degrees of freedom, no damping.
float pxgFcQueryDeltaLambda3(float C, PxgVec3 dCdx0, PxgVec3 dCdx1, PxgVec3 dCdx2,
    float alphaTilde, float lambda, float massInv0, float massInv1, float massInv2)
{
    const float denom = (massInv0 * pxgMagnitudeSquared(dCdx0) + massInv1 * pxgMagnitudeSquared(dCdx1) +
        massInv2 * pxgMagnitudeSquared(dCdx2)) + alphaTilde;

    if (denom < PXG_SC_FEMCLOTH_THRESHOLD)
        return 0.0f;

    return (-C - alphaTilde * lambda) / denom;
}

// XPBD delta lambda, three vertex degrees of freedom, with damping.
float pxgFcQueryDeltaLambda3Damped(float C, PxgVec3 dCdx0, PxgVec3 dCdx1, PxgVec3 dCdx2,
    float alphaTilde, float lambda, float massInv0, float massInv1, float massInv2,
    float damping, float dtInv, float dCdT)
{
    const float denom = (1.0f + damping * dtInv) * (massInv0 * pxgMagnitudeSquared(dCdx0) +
        massInv1 * pxgMagnitudeSquared(dCdx1) + massInv2 * pxgMagnitudeSquared(dCdx2)) + alphaTilde;

    if (denom < PXG_SC_FEMCLOTH_THRESHOLD)
        return 0.0f;

    return -(C + alphaTilde * lambda + damping * dCdT) / denom;
}

// XPBD delta lambda, four vertex degrees of freedom, no damping.
float pxgFcQueryDeltaLambda4(float C, PxgVec3 dCdx0, PxgVec3 dCdx1, PxgVec3 dCdx2, PxgVec3 dCdx3,
    float alphaTilde, float lambda, float massInv0, float massInv1, float massInv2, float massInv3)
{
    const float denom = (massInv0 * pxgMagnitudeSquared(dCdx0) + massInv1 * pxgMagnitudeSquared(dCdx1) +
        massInv2 * pxgMagnitudeSquared(dCdx2) + massInv3 * pxgMagnitudeSquared(dCdx3)) + alphaTilde;

    if (denom < PXG_SC_FEMCLOTH_THRESHOLD)
        return 0.0f;

    return (-C - alphaTilde * lambda) / denom;
}

// XPBD delta lambda, four vertex degrees of freedom, with damping.
float pxgFcQueryDeltaLambda4Damped(float C, PxgVec3 dCdx0, PxgVec3 dCdx1, PxgVec3 dCdx2,
    PxgVec3 dCdx3, float alphaTilde, float lambda, float massInv0, float massInv1, float massInv2,
    float massInv3, float damping, float dtInv, float dCdT)
{
    const float denom = (1.0f + damping * dtInv) * (massInv0 * pxgMagnitudeSquared(dCdx0) +
        massInv1 * pxgMagnitudeSquared(dCdx1) + massInv2 * pxgMagnitudeSquared(dCdx2) +
        massInv3 * pxgMagnitudeSquared(dCdx3)) + alphaTilde;

    if (denom < PXG_SC_FEMCLOTH_THRESHOLD)
        return 0.0f;

    return -(C + alphaTilde * lambda + damping * dCdT) / denom;
}

// Deformation gradient F in R^{2x2}.
void pxgFcQueryDeformationGradientF2x2(out PxgVec3 f0, out PxgVec3 f1, float4 QInv,
    PxgVec3 xp01, PxgVec3 xp02)
{
    f0 = xp01 * QInv.x + xp02 * QInv.y;
    f1 = xp01 * QInv.z + xp02 * QInv.w;
}

// Constraint gradient for F in R^{2x2}.
void pxgFcQueryConstraintGradientF2x2(out PxgVec3 grad1, out PxgVec3 grad2, float4 qInv,
    PxgVec3 pC_pF0, PxgVec3 pC_pF1)
{
    grad1 = pC_pF0 * qInv.x + pC_pF1 * qInv.z;
    grad2 = pC_pF0 * qInv.y + pC_pF1 * qInv.w;
}

// As-Rigid-As-Possible constraint using sqrt(||F - R||_F^2), F in R^{2x2}.
void pxgFcARAPConstraintF2X2(inout float lambda, inout PxgVec3 dx0, inout PxgVec3 dx1,
    inout PxgVec3 dx2, float alphaTilde, float4 QInv, PxgVec3 x01, PxgVec3 x02, float massInv0,
    float massInv1, float massInv2)
{
    PxgVec3 f0;
    PxgVec3 f1;
    PxgVec3 r0;
    PxgVec3 r1;

    pxgFcQueryDeformationGradientF2x2(f0, f1, QInv, x01, x02);
    pxgFcExtractRotation2D(r0, r1, f0, f1);

    const PxgVec3 FMinusR0 = f0 - r0;
    const PxgVec3 FMinusR1 = f1 - r1;

    const float C = sqrt(pxgDot(FMinusR0, FMinusR0) + pxgDot(FMinusR1, FMinusR1));

    if (C > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const float CInv = 1.0f / C;

        // pC/pF = [pCA_pF0 pCA_pF1]
        const PxgVec3 pC_pF0 = FMinusR0 * CInv;
        const PxgVec3 pC_pF1 = FMinusR1 * CInv;

        PxgVec3 grad1;
        PxgVec3 grad2;
        pxgFcQueryConstraintGradientF2x2(grad1, grad2, QInv, pC_pF0, pC_pF1);
        const PxgVec3 grad0 = -grad1 - grad2;

        const float deltaLambda = pxgFcQueryDeltaLambda3(C, grad0, grad1, grad2, alphaTilde, lambda,
            massInv0, massInv1, massInv2);
        lambda += deltaLambda;

        dx0 += grad0 * (massInv0 * deltaLambda);
        dx1 += grad1 * (massInv1 * deltaLambda);
        dx2 += grad2 * (massInv2 * deltaLambda);
    }
}

// Area conservation constraint.
void pxgFcAreaConstraintF2X2(inout float lambda, inout PxgVec3 dx0, inout PxgVec3 dx1,
    inout PxgVec3 dx2, float alphaTilde, float4 QInv, PxgVec3 x01, PxgVec3 x02, float massInv0,
    float massInv1, float massInv2, float area)
{
    // C = |x01 X x02| / |u01 X u02| - 1.0
    const float x01CrossX02 = x01.x * x02.y - x01.y * x02.x;
    const float undeformedAreaInv = 1.0f / area;

    const float C = 0.5f * x01CrossX02 * undeformedAreaInv - 1.0f;

    const PxgVec3 grad1 = pxgVec3(0.5f * undeformedAreaInv * x02.y, -0.5f * undeformedAreaInv * x02.x, 0.0f);
    const PxgVec3 grad2 = pxgVec3(-0.5f * undeformedAreaInv * x01.y, 0.5f * undeformedAreaInv * x01.x, 0.0f);
    const PxgVec3 grad0 = -grad1 - grad2;

    const float deltaLambda = pxgFcQueryDeltaLambda3(C, grad0, grad1, grad2, alphaTilde, lambda,
        massInv0, massInv1, massInv2);
    lambda += deltaLambda;

    dx0 += grad0 * (massInv0 * deltaLambda);
    dx1 += grad1 * (massInv1 * deltaLambda);
    dx2 += grad2 * (massInv2 * deltaLambda);
}

// XPBD formulation of the fixed corotated membrane model.
void pxgFcMembraneEnergySolvePerTriangle(PxgFEMCloth* shFEMCloth, inout float4 xx0,
    inout float4 xx1, inout float4 xx2, float dt, PxsDeformableSurfaceMaterialData material,
    float4 QInv, float vertexScale0, float vertexScale1, float vertexScale2, uint lambdaIndex,
    bool isShared, bool isTGS)
{
    if (material.youngs < PXG_SC_FEMCLOTH_THRESHOLD)
        return;

    PxgVec3 x0 = pxgLoad3(xx0);
    PxgVec3 x1 = pxgLoad3(xx1);
    PxgVec3 x2 = pxgLoad3(xx2);

    const PxgVec3 x01 = x1 - x0;
    const PxgVec3 x02 = x2 - x0;

    const PxgVec3 axis0 = pxgFcNormalized(x01);
    const PxgVec3 normal = pxgCross(x01, x02);
    const PxgVec3 axis1 = pxgFcNormalized(pxgCross(normal, axis0));

    const float dt2 = dt * dt;

    const float det = QInv.x * QInv.w - QInv.y * QInv.z;
    const float area = 1.0f / (2.0f * det);
    const float volume = area * material.thickness;

    PxgVec3 dx0 = pxgVec3Zero();
    PxgVec3 dx1 = pxgVec3Zero();
    PxgVec3 dx2 = pxgVec3Zero();
    float lambda0 = 0.0f;
    float lambda1 = 0.0f;

    if (!isTGS)
    {
        lambda0 = isShared ? shFEMCloth->mOrderedSharedTriangleLambdas[lambdaIndex].x
                           : shFEMCloth->mOrderedNonSharedTriangleLambdas[lambdaIndex].x;
        lambda1 = isShared ? shFEMCloth->mOrderedSharedTriangleLambdas[lambdaIndex].y
                           : shFEMCloth->mOrderedNonSharedTriangleLambdas[lambdaIndex].y;
    }

    // Lame's parameters
    const float lameLambda = material.youngs * material.poissons /
        ((1.0f + material.poissons) * (1.0f - 2.0f * material.poissons));
    const float lameMu = material.youngs / (2.0f * (1.0f + material.poissons));

    // 1) enforcing ARAP constraint
    PxgVec3 xp01 = pxgVec3(pxgDot(axis0, x01), pxgDot(axis1, x01), 0.0f);
    PxgVec3 xp02 = pxgVec3(pxgDot(axis0, x02), pxgDot(axis1, x02), 0.0f);

    // Lame's second parameters
    const float alphaTilde0 = 1.0f / (2.0f * lameMu * volume * dt2);

    pxgFcARAPConstraintF2X2(lambda0, dx0, dx1, dx2, alphaTilde0, QInv, xp01, xp02,
        vertexScale0 * xx0.w, vertexScale1 * xx1.w, vertexScale2 * xx2.w);

    // 2) enforcing area constraint
    if (material.poissons > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        float alphaTilde1 = 0.0f;

        if (material.poissons < 0.5f - PXG_SC_FEMCLOTH_THRESHOLD)
        {
            // Lame's first parameters
            alphaTilde1 = 1.0f / (lameLambda * volume * dt2);
        }

        xp01 += dx1 - dx0;
        xp02 += dx2 - dx0;

        pxgFcAreaConstraintF2X2(lambda1, dx0, dx1, dx2, alphaTilde1, QInv, xp01, xp02,
            vertexScale0 * xx0.w, vertexScale1 * xx1.w, vertexScale2 * xx2.w, area);
    }

    x0 += axis0 * dx0.x + axis1 * dx0.y;
    x1 += axis0 * dx1.x + axis1 * dx1.y;
    x2 += axis0 * dx2.x + axis1 * dx2.y;

    if (!isTGS)
    {
        if (isShared)
        {
            shFEMCloth->mOrderedSharedTriangleLambdas[lambdaIndex].x = lambda0;
            shFEMCloth->mOrderedSharedTriangleLambdas[lambdaIndex].y = lambda1;
        }
        else
        {
            shFEMCloth->mOrderedNonSharedTriangleLambdas[lambdaIndex].x = lambda0;
            shFEMCloth->mOrderedNonSharedTriangleLambdas[lambdaIndex].y = lambda1;
        }
    }

    xx0.x = x0.x;
    xx0.y = x0.y;
    xx0.z = x0.z;

    xx1.x = x1.x;
    xx1.y = x1.y;
    xx1.z = x1.z;

    xx2.x = x2.x;
    xx2.y = x2.y;
    xx2.z = x2.z;
}

// XPBD formulation of "Discrete Shells".
void pxgFcBendingEnergySolvePerTrianglePair(PxgFEMCloth* shFEMCloth, inout float4 x0,
    inout float4 x1, inout float4 x2, inout float4 x3, float4 vertexReferenceCounts, float dt,
    uint trianglePairIndex, bool isSharedTrianglePartition, bool isTGS)
{
    const PxgVec3 x02 = pxgLoad3(x2 - x0);
    const PxgVec3 x03 = pxgLoad3(x3 - x0);
    const PxgVec3 x13 = pxgLoad3(x3 - x1);
    const PxgVec3 x12 = pxgLoad3(x2 - x1);
    const PxgVec3 x23 = pxgLoad3(x3 - x2);
    const float x23Len = pxgMagnitude(x23);

    if (x23Len < PXG_SC_FEMCLOTH_THRESHOLD)
        return;

    const float x23LenInv = 1.0f / x23Len;
    const PxgVec3 x23Normalized = x23 * x23LenInv;

    const float4 restBendingAngle_flexuralStiffness_damping = isSharedTrianglePartition
        ? shFEMCloth->mOrderedSharedRestBendingAngle_flexuralStiffness_damping[trianglePairIndex]
        : shFEMCloth->mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping[trianglePairIndex];

    const float restBendingAngle = restBendingAngle_flexuralStiffness_damping.x;
    const float kInv = restBendingAngle_flexuralStiffness_damping.y;

    if (kInv <= 0.0f)
        return;

    const PxgVec3 scaledN0 = pxgCross(x02, x03);
    const PxgVec3 scaledN1 = pxgCross(x13, x12);

    const float n0LenInv = 1.0f / pxgMagnitude(scaledN0);
    const float n1LenInv = 1.0f / pxgMagnitude(scaledN1);

    const PxgVec3 n0 = scaledN0 * n0LenInv;
    const PxgVec3 n1 = scaledN1 * n1LenInv;

    const float cosAngle = pxgDot(n0, n1);
    const float sinAngle = pxgDot(pxgCross(n0, n1), x23Normalized);
    const float angle = atan2(sinAngle, cosAngle);

    float C = 0.0f;
    float alphaTilde = 0.0f;
    const float dtInv = 1.0f / dt;

    alphaTilde = kInv * dtInv * dtInv;
    C = angle - restBendingAngle;

    if (abs(C + PXG_SC_FEMCLOTH_2PI) < abs(C))
        C += PXG_SC_FEMCLOTH_2PI;
    else if (abs(C - PXG_SC_FEMCLOTH_2PI) < abs(C))
        C -= PXG_SC_FEMCLOTH_2PI;

    // Bending constraint clamped.
    C = clamp(C, -PXG_SC_FEMCLOTH_HALF_PI, PXG_SC_FEMCLOTH_HALF_PI);
    const PxgVec3 temp0 = n0 * n0LenInv;
    const PxgVec3 temp1 = n1 * n1LenInv;
    const PxgVec3 dCdx0 = temp0 * (-x23Len);
    const PxgVec3 dCdx1 = temp1 * (-x23Len);
    const PxgVec3 dCdx2 = temp0 * pxgDot(x03, x23Normalized) + temp1 * pxgDot(x13, x23Normalized);
    const PxgVec3 dCdx3 = -(temp0 * pxgDot(x02, x23Normalized) + temp1 * pxgDot(x12, x23Normalized));

    float lambda = 0.0f;

    if (!isTGS)
    {
        lambda = isSharedTrianglePartition ? shFEMCloth->mSharedBendingLambdas[trianglePairIndex]
                                           : shFEMCloth->mNonSharedBendingLambdas[trianglePairIndex];
    }

    const float deltaLambda = pxgFcQueryDeltaLambda4(C, dCdx0, dCdx1, dCdx2, dCdx3, alphaTilde, lambda,
        vertexReferenceCounts.x * x0.w, vertexReferenceCounts.y * x1.w,
        vertexReferenceCounts.z * x2.w, vertexReferenceCounts.w * x3.w);

    if (!isTGS)
    {
        if (isSharedTrianglePartition)
            shFEMCloth->mSharedBendingLambdas[trianglePairIndex] = lambda + deltaLambda;
        else
            shFEMCloth->mNonSharedBendingLambdas[trianglePairIndex] = lambda + deltaLambda;
    }

    const float scale0 = vertexReferenceCounts.x * x0.w * deltaLambda;
    x0.x += scale0 * dCdx0.x;
    x0.y += scale0 * dCdx0.y;
    x0.z += scale0 * dCdx0.z;

    const float scale1 = vertexReferenceCounts.y * x1.w * deltaLambda;
    x1.x += scale1 * dCdx1.x;
    x1.y += scale1 * dCdx1.y;
    x1.z += scale1 * dCdx1.z;

    const float scale2 = vertexReferenceCounts.z * x2.w * deltaLambda;
    x2.x += scale2 * dCdx2.x;
    x2.y += scale2 * dCdx2.y;
    x2.z += scale2 * dCdx2.z;

    const float scale3 = vertexReferenceCounts.w * x3.w * deltaLambda;
    x3.x += scale3 * dCdx3.x;
    x3.y += scale3 * dCdx3.y;
    x3.z += scale3 * dCdx3.z;
}

// Cloth shell energies in a triangle-pair (two adjacent triangles): in-plane + bending.
void pxgFcClothSharedEnergySolvePerTrianglePair(PxgFEMCloth* shFEMCloth, inout float4 x0,
    inout float4 x1, inout float4 x2, inout float4 x3, float4 vertexReferenceCount,
    PxsDeformableSurfaceMaterialData* clothMaterials, float dt, uint trianglePairIndex, bool isTGS)
{
    // shared edge: the shared edge between two adjacent triangles (triangle0, triangle1).
    // edge0, edge1: non-shared edge in triangle0 and triangle1, respectively.
    // tri0Count, tri1Count: the number of references to triangle0 and triangle1 in the entire triangle pairs.
    const float4 restData0 = shFEMCloth->mOrderedSharedRestEdge0_edge1[trianglePairIndex];
    const float4 restData1 = shFEMCloth->mOrderedSharedRestEdgeLength_material0_material1[trianglePairIndex];

    const uint globalMaterialIndex0 = uint(restData1.y);
    const uint globalMaterialIndex1 = uint(restData1.z);

    const PxgVec3 restEdge0 = pxgVec3(restData0.x, restData0.y, 0.0f);
    const PxgVec3 restEdge1 = pxgVec3(restData0.z, restData0.w, 0.0f);
    const float restSharedEdgeLength = restData1.x;

    const float det0 = restSharedEdgeLength * restEdge0.y;
    const float det1 = restSharedEdgeLength * restEdge1.y;

    // In-plane constraint for triangle0 with vertex x2, x3, and x0.
    if (abs(det0) > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const uint lambdaIndex = 2u * trianglePairIndex;
        const float4 QInv0 = float4(restEdge0.y, 0.0f, -restEdge0.x, restSharedEdgeLength) / det0;
        pxgFcMembraneEnergySolvePerTriangle(shFEMCloth, x2, x3, x0, dt, clothMaterials[globalMaterialIndex0],
            QInv0, vertexReferenceCount.z, vertexReferenceCount.w, vertexReferenceCount.x, lambdaIndex,
            true, isTGS);
    }

    // In-plane constraint for triangle1 with vertex x2, x3, and x1.
    if (abs(det1) > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const uint lambdaIndex = 2u * trianglePairIndex + 1u;
        const float4 QInv1 = float4(restEdge1.y, 0.0f, -restEdge1.x, restSharedEdgeLength) / det1;
        pxgFcMembraneEnergySolvePerTriangle(shFEMCloth, x2, x3, x1, dt, clothMaterials[globalMaterialIndex1],
            QInv1, vertexReferenceCount.z, vertexReferenceCount.w, vertexReferenceCount.y, lambdaIndex,
            true, isTGS);
    }

    // Bending constraint for the triangle pair
    pxgFcBendingEnergySolvePerTrianglePair(shFEMCloth, x0, x1, x2, x3, vertexReferenceCount, dt,
        trianglePairIndex, true, isTGS);
}

#endif
