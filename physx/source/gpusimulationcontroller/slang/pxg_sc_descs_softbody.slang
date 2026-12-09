// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Soft-body device mirrors and the ported `softBody.cuh` / `attachments.cuh`
// helpers:
//   PxgSoftBody.h, PxsDeformableVolumeMaterialCore.h, PxDeformableBodyFlag.h,
//   PxDeformableVolumeFlag.h, PxActor.h (eDISABLE_GRAVITY)
//   softBody.cuh, attachments.cuh, deformableUtils.cuh (NoCount variants)
//   dataReadWriteHelper.cuh (PxgVelocityPackPGS / PxgVelocityPackTGS)
//   PxgSoftBodyCoreKernelIndices.h
//
// `PxgSoftBody`, `PxgFEMCloth`, the deformable constraint blocks and the
// `PxgSolverBody` / `PxgFEMRigidAttachment` mirrors come from
// `pxg_sc_deformable.slang`; this file only adds what soft bodies need on top.
//
// Layouts must match the host headers; the A/B harness compares the mirrored
// `sizeof` against the host `sizeof` for every struct it exercises.

#ifndef PXG_SC_DESCS_SOFTBODY_SLANG_H
#define PXG_SC_DESCS_SOFTBODY_SLANG_H

#include "pxg_sc_deformable.slang"

// ---------------------------------------------------------------------------
// PxDeformableVolumeMaterial.h: PxDeformableVolumeMaterialModel
static const uint PXG_SC_SB_MODEL_CO_ROTATIONAL = 0u;
static const uint PXG_SC_SB_MODEL_NEO_HOOKEAN = 1u;

// PxDeformableBodyFlag
static const uint PXG_SC_SB_BODY_DISABLE_SELF_COLLISION = 1u << 0;
static const uint PXG_SC_SB_BODY_ENABLE_SPECULATIVE_CCD = 1u << 1;
static const uint PXG_SC_SB_BODY_KINEMATIC = 1u << 2;

// PxDeformableVolumeFlag
static const uint PXG_SC_SB_VOLUME_COMPUTE_STRESS_TENSOR = 1u << 0;
static const uint PXG_SC_SB_VOLUME_PARTIALLY_KINEMATIC = 1u << 1;

// PxActorFlag
static const uint PXG_SC_SB_ACTOR_DISABLE_GRAVITY = 1u << 1;

// PxgSoftBody.h
static const uint PXG_SC_SB_PARTITION_LIMIT = 8u;
static const uint PXG_SC_SB_NUM_BLOCK_PER_SOFTBODY_SOLVE_TETRA = 2u;

// PxgSoftBodyCoreKernelIndices.h
static const uint PXG_SC_SB_BLOCKDIM_PREINTEGRATION = 1024u;
static const uint PXG_SC_SB_BLOCKDIM_UPDATEROTATION = 256u;
static const uint PXG_SC_SB_BLOCKDIM_SOLVETETRA_LOW = 32u;
static const uint PXG_SC_SB_BLOCKDIM_ACCUMULATE_DELTA = 512u;
static const uint PXG_SC_SB_NUM_WARPS_PREINTEGRATION = 32u;

// softBodyGM.cu
static const uint PXG_SC_SB_PULL_IND_MASK = 0x7fffffffu;
static const uint PXG_SC_SB_FLIPPED_MASK = 0x80000000u;
static const float PXG_SC_SB_ARAP_EPSILON = 1.0e-18f;
static const float PXG_SC_SB_STIFFNESS_THRESHOLD = 1.0e-18f;
static const float PXG_SC_SB_MAX_F32 = 3.402823466e+38f;

// ---------------------------------------------------------------------------
// PxsDeformableVolumeMaterialCore.h
//
// The `pxg_sc_deformable.slang` mirror of this struct predates the host
// definition (it carries `thickness` / `dampingScale` / `damping`); soft bodies
// read `materialModel` / `deformThreshold` / `deformLowLimitRatio` /
// `deformHighLimitRatio`, so this file carries the real layout under its own
// name rather than editing the shared mirror.

struct PxsDeformableVolumeMaterialDataSB
{
    float youngs;
    float poissons;
    float dynamicFriction;
    float elasticityDamping;
    uint16_t materialModel;
    uint16_t pad;
    float deformThreshold;
    float deformLowLimitRatio;
    float deformHighLimitRatio;
};

// ---------------------------------------------------------------------------
// dataReadWriteHelper.cuh: PxgVelocityPackPGS / PxgVelocityPackTGS.
//
// `pxg_sc_particlesystem.slang` owns the TGS pack; soft bodies also need the
// PGS pack, so both are re-declared here under soft-body-local names.

struct PxgSbVelocityPackPGS
{
    PxgVec3 linVel;
    PxgVec3 angVel;
};

struct PxgSbVelocityPackTGS
{
    PxgVec3 linVel;
    PxgVec3 angVel;
    PxgVec3 linDelta;
    PxgVec3 angDelta;
};

struct PxgSbVelocityReader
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

PxgSbVelocityReader pxgSbMakeVelocityReader(PxgPrePrepDesc* preDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, uint numSolverBodies)
{
    PxgSbVelocityReader r;
    r.solverBodyIndices = preDesc->solverBodyIndices;
    r.artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    r.maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    r.nbArticulations = artiCoreDesc->nbArticulations;
    r.artiOffset = r.maxLinks * r.nbArticulations;
    r.solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    r.initialVel = solverCoreDesc->outSolverVelocity;
    r.numSolverBodies = numSolverBodies;
    return r;
}

PxgSbVelocityReader pxgSbMakeVelocityReaderTGS(PxgPrePrepDesc* preDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescTGS* sharedDesc, uint numSolverBodies)
{
    PxgSbVelocityReader r;
    r.solverBodyIndices = preDesc->solverBodyIndices;
    r.artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    r.maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    r.nbArticulations = artiCoreDesc->nbArticulations;
    r.artiOffset = r.maxLinks * r.nbArticulations;
    r.solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    r.initialVel = solverCoreDesc->outSolverVelocity;
    r.numSolverBodies = numSolverBodies;
    return r;
}

uint pxgSbReadVelocitiesPGS(PxgSbVelocityReader r, PxgNodeIndex rigidId, out PxgSbVelocityPackPGS result)
{
    const uint solverBodyIdx = pxgNodeIndexIsStaticBody(rigidId) ? 0u : r.solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * r.maxLinks;
        float4* vels = &r.artiLinkVelocities[index];
        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

        result.linVel = pxgLoad3(vels[linkID]);
        result.angVel = pxgLoad3(vels[linkID + r.artiOffset]);
    }
    else
    {
        result.linVel = pxgLoad3(r.initialVel[solverBodyIdx]) + pxgLoad3(r.solverBodyDeltaVel[solverBodyIdx]);
        result.angVel = pxgLoad3(r.initialVel[solverBodyIdx + r.numSolverBodies]) +
            pxgLoad3(r.solverBodyDeltaVel[solverBodyIdx + r.numSolverBodies]);
    }
    return solverBodyIdx;
}

uint pxgSbReadVelocitiesTGS(PxgSbVelocityReader r, PxgNodeIndex rigidId, out PxgSbVelocityPackTGS result)
{
    const uint solverBodyIdx = pxgNodeIndexIsStaticBody(rigidId) ? 0u : r.solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * r.maxLinks;
        float4* vels = &r.artiLinkVelocities[index];
        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

        const float4 linearVelocity = vels[linkID];
        const float4 angularVelocity = vels[linkID + r.artiOffset];
        const float4 linDelta = vels[linkID + r.artiOffset + r.artiOffset];
        const float4 angDelta = vels[linkID + r.artiOffset + r.artiOffset + r.artiOffset];

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = r.solverBodyDeltaVel[solverBodyIdx];
        const float4 vel1 = r.solverBodyDeltaVel[solverBodyIdx + r.numSolverBodies];
        const float4 vel2 = r.solverBodyDeltaVel[solverBodyIdx + r.numSolverBodies + r.numSolverBodies];

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
    return solverBodyIdx;
}

// ---------------------------------------------------------------------------
// PxMat33 helpers the reference gets from PxMat33.h.

float pxgSbMat33Determinant(PxgMat33 m)
{
    return pxgDot(m.column0, pxgCross(m.column1, m.column2));
}

PxgMat33 pxgSbMat33Inverse(PxgMat33 m)
{
    const float det = pxgSbMat33Determinant(m);
    const float invDet = 1.0f / det;
    const PxgVec3 c0 = pxgCross(m.column1, m.column2) * invDet;
    const PxgVec3 c1 = pxgCross(m.column2, m.column0) * invDet;
    const PxgVec3 c2 = pxgCross(m.column0, m.column1) * invDet;
    // Row-major inverse: the columns of the result are the rows of the adjugate.
    return pxgMat33(pxgVec3(c0.x, c1.x, c2.x), pxgVec3(c0.y, c1.y, c2.y), pxgVec3(c0.z, c1.z, c2.z));
}

bool pxgSbMat33Equal(PxgMat33 a, PxgMat33 b)
{
    return a.column0.x == b.column0.x && a.column0.y == b.column0.y && a.column0.z == b.column0.z &&
        a.column1.x == b.column1.x && a.column1.y == b.column1.y && a.column1.z == b.column1.z &&
        a.column2.x == b.column2.x && a.column2.y == b.column2.y && a.column2.z == b.column2.z;
}

float pxgSbQuatMagnitudeSquared(PxgQuat q) { return q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w; }

// PxMat33::operator[] returns a column.
PxgVec3 pxgSbMat33Column(PxgMat33 m, uint i)
{
    return i == 0u ? m.column0 : (i == 1u ? m.column1 : m.column2);
}

// PxMat33(column0, column1, column2) with PxVec3 arguments.
PxgMat33 pxgSbMat33(PxgVec3 c0, PxgVec3 c1, PxgVec3 c2) { return pxgMat33(c0, c1, c2); }

// ---------------------------------------------------------------------------
// atomic.cuh: AtomicAdd(float4&, PxVec3, PxReal) / AtomicAdd(float4*, PxU32, PxVec3).

void pxgSbAtomicAddVec3W(float4* target, PxgVec3 v, float w)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
    pxgAtomicAdd(&target->w, w);
}

void pxgSbAtomicAddVec3(float4* target, PxgVec3 v)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
}

// ---------------------------------------------------------------------------
// softBody.cuh

float pxgSbGetSoftBodyInvMass(float baryMass, float4 bary)
{
    const float scale = sqrt(bary.x * bary.x + bary.y * bary.y + bary.z * bary.z + bary.w * bary.w);
    return baryMass * scale;
}

PxgMat33 pxgSbCalculateDeformationGradient(PxgVec3 u1, PxgVec3 u2, PxgVec3 u3, PxgMat33 Qinv,
    PxgMat33 RTranspose)
{
    // calculate deformation gradient
    const PxgMat33 P = pxgSbMat33(u1, u2, u3);
    PxgMat33 F = pxgMat33Multiply(P, Qinv);

    // remove rotation factor from strain, transform into element space
    F = pxgMat33Multiply(RTranspose, F);

    return F;
}

float4 pxgSbComputeTetraContact(float4* vels, uint4 tetrahedronId, float4 barycentric, out float4 invMass)
{
    const float4 v0 = vels[tetrahedronId.x];
    const float4 v1 = vels[tetrahedronId.y];
    const float4 v2 = vels[tetrahedronId.z];
    const float4 v3 = vels[tetrahedronId.w];

    invMass = float4(v0.w, v1.w, v2.w, v3.w);

    return v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z + v3 * barycentric.w;
}

void pxgSbUpdateTetraPosDelta(float4 invMasses, float4 barycentric, uint4 tetrahedronId, PxgVec3 deltaPos,
    float4* outputDeltaPoses, float addition)
{
    if (invMasses.x > 0.0f && abs(barycentric.x) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.x * barycentric.x);
        pxgSbAtomicAddVec3W(&outputDeltaPoses[tetrahedronId.x], dP, addition);
    }

    if (invMasses.y > 0.0f && abs(barycentric.y) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.y * barycentric.y);
        pxgSbAtomicAddVec3W(&outputDeltaPoses[tetrahedronId.y], dP, addition);
    }

    if (invMasses.z > 0.0f && abs(barycentric.z) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.z * barycentric.z);
        pxgSbAtomicAddVec3W(&outputDeltaPoses[tetrahedronId.z], dP, addition);
    }

    if (invMasses.w > 0.0f && abs(barycentric.w) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.w * barycentric.w);
        pxgSbAtomicAddVec3W(&outputDeltaPoses[tetrahedronId.w], dP, addition);
    }
}

// ---------------------------------------------------------------------------
// deformableUtils.cuh: the NoCount variants (the counted ones live in
// pxg_sc_deformable.slang).

void pxgScUpdateTetPositionDeltaNoCount(float4* outputDeltaPositions, uint4 tetVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[tetVertIndices.x], deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[tetVertIndices.y], deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[tetVertIndices.z], deltaPosition * invMassBary.z);
    if (invMassBary.w > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[tetVertIndices.w], deltaPosition * invMassBary.w);
}

void pxgScUpdateTriPositionDeltaNoCount(float4* outputDeltaPositions, uint4 triVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[triVertIndices.x], deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[triVertIndices.y], deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3(&outputDeltaPositions[triVertIndices.z], deltaPosition * invMassBary.z);
}

// ---------------------------------------------------------------------------
// attachments.cuh

PxgVec3 pxgSbCalculateAttachmentDeltaImpulsePGS(float4 raXn0_biasW, float4 raXn1_biasW, float4 raXn2_biasW,
    float4 velMultiplierXYZ_invMassW, PxgSbVelocityPackPGS vel0, PxgVec3 linVel1, float attachPointInvMass,
    float attachPointInvMassSplit, uint rigidBodyReferenceCount, float invDt, float biasFactor,
    out PxgVec3 deltaLinVel, out PxgVec3 deltaAngVel)
{
    const PxgVec3 raXn0 = pxgVec3(raXn0_biasW.x, raXn0_biasW.y, raXn0_biasW.z);
    const PxgVec3 raXn1 = pxgVec3(raXn1_biasW.x, raXn1_biasW.y, raXn1_biasW.z);
    const PxgVec3 raXn2 = pxgVec3(raXn2_biasW.x, raXn2_biasW.y, raXn2_biasW.z);

    // Compute the normal velocity of the constraint.
    const float velOfRigidAtAttachmentPointX = vel0.linVel.x + pxgDot(vel0.angVel, raXn0);
    const float velOfRigidAtAttachmentPointY = vel0.linVel.y + pxgDot(vel0.angVel, raXn1);
    const float velOfRigidAtAttachmentPointZ = vel0.linVel.z + pxgDot(vel0.angVel, raXn2);

    // Definition of errors is as follows
    // raXn0_biasW.w = ((rigidBodyCoM + comToPoint) - attachedPointLocation).x;
    // raXn1_biasW.w = ((rigidBodyCoM + comToPoint) - attachedPointLocation).y;
    // raXn2_biasW.w = ((rigidBodyCoM + comToPoint) - attachedPointLocation).z;
    const float positionErrorX = raXn0_biasW.w;
    const float positionErrorY = raXn1_biasW.w;
    const float positionErrorZ = raXn2_biasW.w;

    // Mass-splitting adjustment of the constraint denominator (see the
    // reference comment for the derivation).
    const float refN = float(rigidBodyReferenceCount);
    const float denomBias = refN * attachPointInvMass - attachPointInvMassSplit;
    const float adjVelMult0 = 1.0f / (refN / velMultiplierXYZ_invMassW.x - denomBias);
    const float adjVelMult1 = 1.0f / (refN / velMultiplierXYZ_invMassW.y - denomBias);
    const float adjVelMult2 = 1.0f / (refN / velMultiplierXYZ_invMassW.z - denomBias);

    // Bias impulse, see Erin Catto, Sequential Impulses, GDC 2006, slide 22.
    const PxgVec3 velError = pxgVec3(linVel1.x - positionErrorX * biasFactor * invDt,
        linVel1.y - positionErrorY * biasFactor * invDt, linVel1.z - positionErrorZ * biasFactor * invDt);

    // deltaF for PGS: impulse
    const float deltaF0 = (velError.x - velOfRigidAtAttachmentPointX) * adjVelMult0;
    const float deltaF1 = (velError.y - velOfRigidAtAttachmentPointY) * adjVelMult1;
    const float deltaF2 = (velError.z - velOfRigidAtAttachmentPointZ) * adjVelMult2;

    const PxgVec3 deltaImpulse = pxgVec3(deltaF0, deltaF1, deltaF2);

    const float invMass0 = velMultiplierXYZ_invMassW.w;

    deltaLinVel = deltaImpulse * invMass0;
    deltaAngVel = raXn0 * deltaF0 + raXn1 * deltaF1 + raXn2 * deltaF2;

    return deltaImpulse;
}

PxgVec3 pxgSbCalculateAttachmentDeltaImpulseTGS(float4 raXn0_biasW, float4 raXn1_biasW, float4 raXn2_biasW,
    float4 velMultiplierXYZ_invMassW, PxgSbVelocityPackTGS vel0, PxgVec3 linDelta1, float attachPointInvMass,
    float attachPointInvMassSplit, uint rigidBodyReferenceCount, float dt, float biasCoefficient,
    bool isVelocityIteration, out PxgVec3 deltaLinVel, out PxgVec3 deltaAngVel)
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
    // terms (linDelta, angDelta.raXn, baumgarte biasedErr*biasCoefficient) to
    // velocity via *invDt; velAtPt is already velocity, no scale.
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

// ---------------------------------------------------------------------------
// deformableUtils.cuh: extractRotation.
//
// The shared mirror (`pxgScExtractRotation`) builds the incremental quaternion
// with the component constructor, but `PxQuat(w, omega)` is the *angle-axis*
// constructor: x = axis.x*sin(w/2), w = cos(w/2). Soft bodies need the host
// semantics, so this file carries its own copy.

// PxVec3::normalize() uses PxRecipSqrt (`__frsqrt_rn`), not 1/sqrtf.
float pxgSbNormalize(inout PxgVec3 v)
{
    const float magSq = pxgMagnitudeSquared(v);
    if (magSq != 0.0f)
    {
        const float invMag = rsqrt(magSq);
        v *= invMag;
        return 1.0f / invMag;
    }
    return 0.0f;
}

// PxQuat::getNormalized() likewise goes through PxRecipSqrt.
PxgQuat pxgSbQuatGetNormalized(PxgQuat q) { return q * rsqrt(pxgSbQuatMagnitudeSquared(q)); }

PxgQuat pxgSbQuatFromAngleAxis(float angleRadians, PxgVec3 unitAxis)
{
    const float a = angleRadians * 0.5f;
    const float s = sin(a);
    const float w = cos(a);
    return pxgQuat(unitAxis.x * s, unitAxis.y * s, unitAxis.z * s, w);
}

void pxgSbExtractRotation(PxgMat33 A, inout PxgQuat q, int maxIter)
{
    const float eps = 1.0e-6f;
    for (int iter = 0; iter < maxIter; iter++)
    {
        const PxgMat33 R = pxgMat33FromQuat(q);
        PxgVec3 omega = pxgCross(R.column0, A.column0) + pxgCross(R.column1, A.column1) +
            pxgCross(R.column2, A.column2);
        omega = omega * (1.0f / (abs(pxgDot(R.column0, A.column0) + pxgDot(R.column1, A.column1) +
            pxgDot(R.column2, A.column2)) + eps));

        const float w = pxgSbNormalize(omega);

        PxgQuat tempQ;
        if (w < eps) // near-zero omega produces non-unit vector after normalize()
            tempQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        else
            tempQ = pxgSbQuatFromAngleAxis(w, omega);

        q = pxgSbQuatGetNormalized(tempQ * q);

        // early-exit after one update (instead of before) since we've already
        // done the expensive computations to find w
        if (w < eps)
            break;
    }
}

// PxMat33 is PX_ALIGN(16) (48 bytes), so `PxMat33*` arrays stride by 48 while
// `PxgMat33` is 36. Soft-body mirrors of `PxMat33*` members go through this
// padded wrapper.
struct PxgSbMat33Aligned
{
    PxgMat33 m;
    float pad[3];
};

// deformableUtils.cuh: updateTetPositionDelta / updateTriPositionDelta.
// The shared mirror drops `constraintWeight`, which the reference accumulates
// into `.w`; soft bodies rely on it, so it is re-declared here.
void pxgSbUpdateTetPositionDelta(float4* outputDeltaPositions, uint4 tetVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[tetVertIndices.x], deltaPosition * invMassBary.x,
            constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[tetVertIndices.y], deltaPosition * invMassBary.y,
            constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[tetVertIndices.z], deltaPosition * invMassBary.z,
            constraintWeight);
    if (invMassBary.w > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[tetVertIndices.w], deltaPosition * invMassBary.w,
            constraintWeight);
}

void pxgSbUpdateTriPositionDelta(float4* outputDeltaPositions, uint4 triVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[triVertIndices.x], deltaPosition * invMassBary.x,
            constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[triVertIndices.y], deltaPosition * invMassBary.y,
            constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3W(&outputDeltaPositions[triVertIndices.z], deltaPosition * invMassBary.z,
            constraintWeight);
}

// ---------------------------------------------------------------------------
// PxsMaterialCore.h: PxsMaterialData (rigid side of rigid-soft contacts) and
// PxsMaterialCombiner.h: combineScalars.

static const int PXG_SB_COMBINE_AVERAGE = 0;
static const int PXG_SB_COMBINE_MIN = 1;
static const int PXG_SB_COMBINE_MULTIPLY = 2;
static const int PXG_SB_COMBINE_MAX = 3;

struct PxgSbMaterialData
{
    float dynamicFriction;
    float staticFriction;
    float restitution;
    float damping;
    uint16_t flags;
    uint8_t fricCombineMode;
    uint8_t restCombineMode;
    uint8_t dampingCombineMode;
    uint8_t pad[3];
};

float pxgSbCombineScalars(float a, float b, int combineMode)
{
    if (combineMode == PXG_SB_COMBINE_AVERAGE)
        return 0.5f * (a + b);
    if (combineMode == PXG_SB_COMBINE_MIN)
        return min(a, b);
    if (combineMode == PXG_SB_COMBINE_MULTIPLY)
        return a * b;
    if (combineMode == PXG_SB_COMBINE_MAX)
        return max(a, b);
    return 0.0f;
}

// PxDeformableVolume.h
static const uint PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET = 0x000fffffu;

// ---------------------------------------------------------------------------
// GuBV32.h / sbMidphaseScratch.cuh

static const uint PXG_SB_BV4_CHILD_OFFSET_SHIFT_COUNT = 11u;

struct PxgSbBV32DataPacked
{
    PxgVec4 mMin[32];
    PxgVec4 mMax[32];
    uint mData[32];
    uint mNbNodes;
    uint mDepth;
    uint padding[2];
};

struct PxgSbBV32DataDepthInfo
{
    uint offset;
    uint count;
};

// The reference reinterprets PxBounds3 as `float[6]` (min xyz, max xyz).
float pxgSbBoundsComponent(PxgBounds3 b, uint i)
{
    if (i == 0u)
        return b.minimum.x;
    if (i == 1u)
        return b.minimum.y;
    if (i == 2u)
        return b.minimum.z;
    if (i == 3u)
        return b.maximum.x;
    if (i == 4u)
        return b.maximum.y;
    return b.maximum.z;
}

void pxgSbSetBoundsComponent(PxgBounds3* b, uint i, float v)
{
    if (i == 0u)
        b->minimum.x = v;
    else if (i == 1u)
        b->minimum.y = v;
    else if (i == 2u)
        b->minimum.z = v;
    else if (i == 3u)
        b->maximum.x = v;
    else if (i == 4u)
        b->maximum.y = v;
    else
        b->maximum.z = v;
}

struct PxgSbMidphaseScratch
{
    float4* tetmeshVerts;
    uint4* tetmeshTetIndices;
    uint8_t* tetmeshSurfaceHint;

    PxgSbBV32DataDepthInfo* bv32DepthInfo;
    uint* bv32RemapPackedNodeIndex;
    PxgSbBV32DataPacked* bv32PackedNodes;

    int sBv32Nodes[192];
};

uint pxgSbBv32IsLeaf(PxgSbBV32DataPacked* node, uint index) { return node->mData[index] & 1u; }

uint pxgSbBv32NbReferencedPrimitives(PxgSbBV32DataPacked* node, uint index)
{
    return (node->mData[index] >> 1u) & 63u;
}

uint pxgSbBv32PrimitiveStartIndex(PxgSbBV32DataPacked* node, uint index) { return node->mData[index] >> 7u; }

uint pxgSbBv32ChildOffset(PxgSbBV32DataPacked* node, uint index)
{
    return node->mData[index] >> PXG_SB_BV4_CHILD_OFFSET_SHIFT_COUNT;
}

// ---------------------------------------------------------------------------
// softBody.cu: barycentric / inverse-mass helpers.

void pxgSbComputeBarycentric(PxgVec3 a, PxgVec3 b, PxgVec3 c, PxgVec3 d, PxgVec3 p, out float v, out float w,
    out float x)
{
    const PxgVec3 ba = b - a;
    const PxgVec3 ca = c - a;
    const PxgVec3 da = d - a;
    const PxgVec3 pa = p - a;

    const float detBcd = pxgDot(ba, pxgCross(ca, da));

    const float detPcd = pxgDot(pa, pxgCross(ca, da));

    v = detPcd / detBcd;

    const float detBpd = pxgDot(ba, pxgCross(pa, da));
    w = detBpd / detBcd;

    const float detBcp = pxgDot(ba, pxgCross(ca, pa));

    x = detBcp / detBcd;
}

float pxgSbComputeInvMassBary(uint4 tetrahedronIdx, float4* position_invmass, PxgVec3 p,
    out float4 barycentric)
{
    const float4 a = position_invmass[tetrahedronIdx.x];
    const float4 b = position_invmass[tetrahedronIdx.y];
    const float4 c = position_invmass[tetrahedronIdx.z];
    const float4 d = position_invmass[tetrahedronIdx.w];

    // compute contact point mass
    float v;
    float w;
    float x;
    pxgSbComputeBarycentric(pxgLoad3(a), pxgLoad3(b), pxgLoad3(c), pxgLoad3(d), p, v, w, x);
    const float u = 1.0f - v - w - x;
    const float invMass = a.w * u + b.w * v + c.w * w + d.w * x;

    barycentric = float4(u, v, w, x);

    // After clamping the barycentrics might not sum up to 1 anymore. Clamping
    // should be done because otherwise slightly negative barycentrics can lead
    // to a negative inverse mass, e.g. when 3 vertices of a tetrahedron have
    // inverse mass zero and the fourth vertex happens to get a negative
    // barycentric coordinate.
    barycentric.x = clamp(barycentric.x, 0.0f, 1.0f);
    barycentric.y = clamp(barycentric.y, 0.0f, 1.0f);
    barycentric.z = clamp(barycentric.z, 0.0f, 1.0f);
    barycentric.w = clamp(barycentric.w, 0.0f, 1.0f);

    return invMass;
}

float pxgSbComputeInvMass(uint4 tetrahedronIdx, float4* position_invmass, float4 barycentric)
{
    const float4 a = position_invmass[tetrahedronIdx.x];
    const float4 b = position_invmass[tetrahedronIdx.y];
    const float4 c = position_invmass[tetrahedronIdx.z];
    const float4 d = position_invmass[tetrahedronIdx.w];

    const float invMass =
        a.w * barycentric.x + b.w * barycentric.y + c.w * barycentric.z + d.w * barycentric.w;

    return pxgSbGetSoftBodyInvMass(invMass, barycentric);
}

float pxgSbComputeTriInvMass(uint4 triVertIdx, float4* position_invmass, float4 barycentric)
{
    const float4 a = position_invmass[triVertIdx.x];
    const float4 b = position_invmass[triVertIdx.y];
    const float4 c = position_invmass[triVertIdx.z];

    return a.w * barycentric.x + b.w * barycentric.y + c.w * barycentric.z;
}

float4 pxgSbBarycentricProjectTri(uint4 triVertIdx, float4* position_invmass, float4 barycentric)
{
    const float4 a = position_invmass[triVertIdx.x];
    const float4 b = position_invmass[triVertIdx.y];
    const float4 c = position_invmass[triVertIdx.z];

    return a * barycentric.x + b * barycentric.y + c * barycentric.z;
}

float4 pxgSbBarycentricProject(uint4 tetrahedronIdx, float4* position_invmass, float4 barycentric)
{
    const float4 a = position_invmass[tetrahedronIdx.x];
    const float4 b = position_invmass[tetrahedronIdx.y];
    const float4 c = position_invmass[tetrahedronIdx.z];
    const float4 d = position_invmass[tetrahedronIdx.w];

    return a * barycentric.x + b * barycentric.y + c * barycentric.z + d * barycentric.w;
}

// ---------------------------------------------------------------------------
// softBody.cu: tet/tri and tet/vertex collision constraints.

void pxgSbTetTriCollisionConstraint(out PxgVec3 cDx0, out PxgVec3 cDx1, out PxgVec3 cDx2, out PxgVec3 sDx0,
    out PxgVec3 sDx1, out PxgVec3 sDx2, out PxgVec3 sDx3, inout float lambdaN, float denomInv, float4 normalPen,
    float frictionCoefficient, float4 cDelta0, float4 cDelta1, float4 cDelta2, float4 sDelta0, float4 sDelta1,
    float4 sDelta2, float4 sDelta3, float4 clothBC, float4 softBodyBC)
{
    const float threshold = 1.0e-14f;

    const float pen = normalPen.w;
    const PxgVec3 normal = pxgLoad3(normalPen);

    const float cw0 = cDelta0.w;
    const float cw1 = cDelta1.w;
    const float cw2 = cDelta2.w;
    const float sw0 = sDelta0.w;
    const float sw1 = sDelta1.w;
    const float sw2 = sDelta2.w;
    const float sw3 = sDelta3.w;
    const PxgVec3 cd0 = pxgLoad3(cDelta0);
    const PxgVec3 cd1 = pxgLoad3(cDelta1);
    const PxgVec3 cd2 = pxgLoad3(cDelta2);

    const PxgVec3 sd0 = pxgLoad3(sDelta0);
    const PxgVec3 sd1 = pxgLoad3(sDelta1);
    const PxgVec3 sd2 = pxgLoad3(sDelta2);
    const PxgVec3 sd3 = pxgLoad3(sDelta3);

    const PxgVec3 relDelta = (cd0 * clothBC.x + cd1 * clothBC.y + cd2 * clothBC.z) -
        (sd0 * softBodyBC.x + sd1 * softBodyBC.y + sd2 * softBodyBC.z + sd3 * softBodyBC.w); // cloth - softbody

    // ! collision constraint in normal direction
    const float CN = pen + pxgDot(relDelta, normal);

    const float deltaLambdaN = max(-CN * denomInv, -lambdaN);
    lambdaN += deltaLambdaN;

    PxgVec3 commonVec = deltaLambdaN * normal;

    // ! friction constraint in tangent direction
    // ! friction constraint is computed after collision constraint
    const PxgVec3 tanDirRaw = (relDelta - pxgDot(relDelta, normal) * normal);
    const float tanMagSq = pxgMagnitudeSquared(tanDirRaw);

    // if tangential displacement is too little, friction is not applied.
    if (frictionCoefficient != 0.0f && tanMagSq > threshold)
    {
        const float tanMag = sqrt(tanMagSq);
        const PxgVec3 tanDir = tanDirRaw / tanMag;
        const float CT = pxgDot(relDelta, tanDir);

        float deltaLambdaT = max(0.0f, CT * denomInv); // (-) sign is added in the next line
        deltaLambdaT = -min(deltaLambdaT, frictionCoefficient * abs(deltaLambdaN));

        const float tanScale = 0.5f; // arbitrary scaling factor.
        commonVec += tanScale * deltaLambdaT * tanDir;
    }

    cDx0 = cw0 * clothBC.x * commonVec;
    cDx1 = cw1 * clothBC.y * commonVec;
    cDx2 = cw2 * clothBC.z * commonVec;

    sDx0 = -sw0 * softBodyBC.x * commonVec;
    sDx1 = -sw1 * softBodyBC.y * commonVec;
    sDx2 = -sw2 * softBodyBC.z * commonVec;
    sDx3 = -sw3 * softBodyBC.w * commonVec;
}

void pxgSbTetVertexCollisionConstraint(out PxgVec3 dx0, out PxgVec3 dx1, out PxgVec3 dx2, out PxgVec3 dx3,
    out PxgVec3 dx4, inout float lambdaN, float denomInv, float4 normalPen, float frictionCoefficient,
    float4 delta0, float4 delta1, float4 delta2, float4 delta3, float4 delta4, float4 bc)
{
    const float threshold = 1.0e-14f;

    const float pen = normalPen.w;
    const PxgVec3 normal = pxgLoad3(normalPen);

    const float w0 = delta0.w;
    const float w1 = delta1.w;
    const float w2 = delta2.w;
    const float w3 = delta3.w;
    const float w4 = delta4.w;
    const PxgVec3 d0 = pxgLoad3(delta0);
    const PxgVec3 d1 = pxgLoad3(delta1);
    const PxgVec3 d2 = pxgLoad3(delta2);
    const PxgVec3 d3 = pxgLoad3(delta3);
    const PxgVec3 d4 = pxgLoad3(delta4);

    const PxgVec3 relDelta = d0 - (bc.x * d1 + bc.y * d2 + bc.z * d3 + bc.w * d4); // cloth - softbody

    // ! collision constraint in normal direction
    const float CN = pen + pxgDot(relDelta, normal);

    const float deltaLambdaN = max(-CN * denomInv, -lambdaN);
    lambdaN += deltaLambdaN;

    PxgVec3 commonVec = deltaLambdaN * normal;

    // ! friction constraint in tangent direction
    // ! friction constraint is computed after collision constraint
    const PxgVec3 tanDirRaw = (relDelta - pxgDot(relDelta, normal) * normal);
    const float tanMagSq = pxgMagnitudeSquared(tanDirRaw);

    // if tangential displacement is too little, friction is not applied.
    if (frictionCoefficient != 0.0f && tanMagSq > threshold)
    {
        const float tanMag = sqrt(tanMagSq);
        const PxgVec3 tanDir = tanDirRaw / tanMag;
        const float CT = pxgDot(relDelta, tanDir);

        float deltaLambdaT = max(0.0f, CT * denomInv); // (-) sign is added in the next line
        deltaLambdaT = -min(deltaLambdaT, frictionCoefficient * abs(deltaLambdaN));

        const float tanScale = 0.5f; // arbitrary scaling factor.
        commonVec += tanScale * deltaLambdaT * tanDir;
    }

    dx0 = w0 * commonVec;
    dx1 = -w1 * bc.x * commonVec;
    dx2 = -w2 * bc.y * commonVec;
    dx3 = -w3 * bc.z * commonVec;
    dx4 = -w4 * bc.w * commonVec;
}

// ---------------------------------------------------------------------------
// deformableUtils.cuh: FEMCollision (instantiated for PxVec4 / tetrahedra).
//
// The reference is a class template; only the tetrahedron instantiation is
// reachable from softBody.cu, so this is a concrete struct. `readCloth` /
// `writeCloth` are not reachable from this translation unit and are omitted.

PxgVec4 pxgSbVec4Mul(PxgVec4 a, PxgVec4 b) { return pxgVec4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w); }float pxgSbVec4Dot(PxgVec4 a, PxgVec4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
float pxgSbVec4Get(PxgVec4 v, uint i) { return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w)); }

struct PxgSbFEMCollision
{
    bool isTGS;

    // Rigid body
    uint rigidBodyReferenceCount;
    float rigidBodyFriction;
    int frictionCombineMode;

    // Deformable body
    float deformableFriction;
    PxgVec3 deformableLinDelta;
    PxgVec4 deformableVertexInvMasses; // After mass-splitting.

    // Constraint
    PxgVec3 normal;
    PxgVec3 tangent;
    PxgVec3 raXn;
    PxgVec3 raXt;
    float deltaLambdaN;
    float deltaLambdaT;
    float accumulatedDeltaLambdaN;
};

PxgSbFEMCollision pxgSbMakeFEMCollision(bool isTGS)
{
    PxgSbFEMCollision c;
    c.isTGS = isTGS;
    c.rigidBodyReferenceCount = 1u;
    c.rigidBodyFriction = 0.0f;
    c.frictionCombineMode = PXG_SB_COMBINE_MAX;
    c.deformableFriction = 0.0f;
    c.deformableLinDelta = pxgVec3(0.0f, 0.0f, 0.0f);
    c.deformableVertexInvMasses = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    c.normal = pxgVec3(0.0f, 0.0f, 0.0f);
    c.tangent = pxgVec3(0.0f, 0.0f, 0.0f);
    c.raXn = pxgVec3(0.0f, 0.0f, 0.0f);
    c.raXt = pxgVec3(0.0f, 0.0f, 0.0f);
    c.deltaLambdaN = 0.0f;
    c.deltaLambdaT = 0.0f;
    c.accumulatedDeltaLambdaN = 0.0f;
    return c;
}

float pxgSbFEMGetCombinedFriction(PxgSbFEMCollision c)
{
    return pxgSbCombineScalars(c.rigidBodyFriction, c.deformableFriction, c.frictionCombineMode);
}

int pxgSbFEMGetGlobalRigidBodyId(PxgPrePrepDesc* prePrepDesc, PxgNodeIndex rigidId, uint numSolverBodies,
    uint maxLinksPerArticulation)
{
    // Following PxgVelocityReader style to read rigid body indices.
    if (pxgNodeIndexIsStaticBody(rigidId))
        return -1;

    const uint solverBodyIdx = prePrepDesc->solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    // Articulation buckets are keyed per-LINK (not per-articulation), so that
    // the reference count matches the per-link grouping used by
    // accumulateRigidDeltas. Layout:
    //   [0..numSolverBodies)   = rigid-body slots
    //   [numSolverBodies..end) = numArticulations * maxLinksPerArticulation
    return pxgNodeIndexIsArticulation(rigidId) != 0u
        ? int(numSolverBodies + solverBodyIdx * maxLinksPerArticulation +
              pxgNodeIndexArticulationLinkId(rigidId))
        : int(solverBodyIdx);
}

void pxgSbFEMReadRigidBody(inout PxgSbFEMCollision c, PxgNodeIndex rigidId, int globalRigidBodyId,
    float rigidInvMass, uint* rigidBodyReferenceCounts, PxgSbMaterialData* rigidMaterial)
{
    c.rigidBodyReferenceCount = 1u;

    // Query the reference count for the rigid body.
    if (rigidBodyReferenceCounts != (uint*)0 && globalRigidBodyId != -1 && rigidInvMass != 0.0f)
        c.rigidBodyReferenceCount = rigidBodyReferenceCounts[globalRigidBodyId];

    if (rigidMaterial != (PxgSbMaterialData*)0)
    {
        c.rigidBodyFriction = rigidMaterial->dynamicFriction;
        c.frictionCombineMode = int(rigidMaterial->fricCombineMode);
    }
    else
    {
        c.rigidBodyFriction = 0.0f;
        c.frictionCombineMode = PXG_SB_COMBINE_MAX;
    }
}

void pxgSbFEMWriteRigidBody(float4* rigidDeltaVel, PxgVec3 deltaLinVel0, PxgVec3 deltaAngVel0, uint workIndex0,
    uint workIndex1, float count)
{
    rigidDeltaVel[workIndex0] = float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count);
    rigidDeltaVel[workIndex1] = float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f);
}

PxgVec4 pxgSbFEMReadSoftBody(inout PxgSbFEMCollision c, PxgSoftBody softbody, uint tetId, float4 bc,
    PxsDeformableVolumeMaterialDataSB* materials, bool checkOnlyActivity)
{
    if (tetId == PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
    {
        c.deformableVertexInvMasses = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        return c.deformableVertexInvMasses;
    }

    float4* posDeltas = softbody.mSimDeltaPos;

    const uint4 tetrahedronId = softbody.mSimTetIndices[tetId];
    const float4 pd0 = posDeltas[tetrahedronId.x];
    const float4 pd1 = posDeltas[tetrahedronId.y];
    const float4 pd2 = posDeltas[tetrahedronId.z];
    const float4 pd3 = posDeltas[tetrahedronId.w];

    const float4 softBodyDelta = pd0 * bc.x + pd1 * bc.y + pd2 * bc.z + pd3 * bc.w;
    c.deformableLinDelta = pxgVec3(softBodyDelta.x, softBodyDelta.y, softBodyDelta.z);
    c.deformableVertexInvMasses = pxgVec4(pd0.w, pd1.w, pd2.w, pd3.w);

    if (!checkOnlyActivity)
    {
        const uint16_t globalMaterialIndex = softbody.mMaterialIndices[tetId];
        c.deformableFriction =
            materials != (PxsDeformableVolumeMaterialDataSB*)0 ? materials[globalMaterialIndex].dynamicFriction : 0.0f;

        // Query the reference count for soft body.
        PxgVec4 deformableVertexReferenceCount;
        deformableVertexReferenceCount.x = softbody.mSimDelta[tetrahedronId.x].w;
        deformableVertexReferenceCount.y = softbody.mSimDelta[tetrahedronId.y].w;
        deformableVertexReferenceCount.z = softbody.mSimDelta[tetrahedronId.z].w;
        deformableVertexReferenceCount.w = softbody.mSimDelta[tetrahedronId.w].w;

        // Mass-splitting
        c.deformableVertexInvMasses = pxgSbVec4Mul(c.deformableVertexInvMasses, deformableVertexReferenceCount);
    }

    return c.deformableVertexInvMasses;
}

void pxgSbFEMWriteSoftBody(PxgSbFEMCollision c, PxgSoftBody softbody, uint tetId, float4 bc, PxgVec3 deltaPos)
{
    float bcPtr[4];
    bcPtr[0] = bc.x;
    bcPtr[1] = bc.y;
    bcPtr[2] = bc.z;
    bcPtr[3] = bc.w;
    const uint4 tetrahedronId = softbody.mSimTetIndices[tetId];
    uint tetVertices[4];
    tetVertices[0] = tetrahedronId.x;
    tetVertices[1] = tetrahedronId.y;
    tetVertices[2] = tetrahedronId.z;
    tetVertices[3] = tetrahedronId.w;

    for (uint it = 0u; it < 4u; ++it)
    {
        const float invMass = pxgSbVec4Get(c.deformableVertexInvMasses, it);
        if (invMass > 0.0f)
        {
            const PxgVec3 dP = deltaPos * (invMass * bcPtr[it]);
            pxgAtomicAdd(&softbody.mSimDelta[tetVertices[it]].x, dP.x);
            pxgAtomicAdd(&softbody.mSimDelta[tetVertices[it]].y, dP.y);
            pxgAtomicAdd(&softbody.mSimDelta[tetVertices[it]].z, dP.z);
        }
    }
}

bool pxgSbFEMInitialize(inout PxgSbFEMCollision c, float4 fricTan0_invMass0,
    PxgFemRigidConstraintBlock* constraint, float appliedForceRef, PxgNodeIndex rigidId,
    PxgSbVelocityReader velocityReader, float dt, PxgVec4 bc, bool wasActive, bool checkOnlyActivity,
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
    PxgVec3 angDelta = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 linVel;
    PxgVec3 angVel;

    if (c.isTGS)
    {
        PxgSbVelocityPackTGS rigidStateVec;
        pxgSbReadVelocitiesTGS(velocityReader, rigidId, rigidStateVec);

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
        PxgSbVelocityPackPGS rigidStateVec;
        pxgSbReadVelocitiesPGS(velocityReader, rigidId, rigidStateVec);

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

    // Deformable body term in the denominator of the impulse calculation. Also,
    // refer to delta lambda in the XPBD paper.
    const float deformableInvMass_massSplitting = pxgSbVec4Dot(pxgSbVec4Mul(bc, bc), c.deformableVertexInvMasses);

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
    const PxgVec3 relTanDelta = CT0 * fric0 + CT1 * fric1;
    const float tanMagSq = pxgMagnitudeSquared(relTanDelta);

    if (tanMagSq > threshold)
    {
        const float CT = sqrt(tanMagSq);
        const float invTanMag = 1.0f / CT;
        c.tangent = relTanDelta * invTanMag;

        const float frac0 = pxgDot(c.tangent, fric0);
        const float frac1 = pxgDot(c.tangent, fric1);
        c.raXt = frac0 * raXnF0 + frac1 * raXnF1;

        // Using two precomputed orthonormal tangent directions.
        const float unitResponseT0 = rigidRefCount * raXnF0_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom0 = (unitResponseT0 > 0.0f) ? (1.0f / unitResponseT0) : 0.0f;

        const float unitResponseT1 = rigidRefCount * raXnF1_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom1 = (unitResponseT1 > 0.0f) ? (1.0f / unitResponseT1) : 0.0f;

        const float deltaLambdaT0 = CT0 * invTanDenom0;
        const float deltaLambdaT1 = CT1 * invTanDenom1;

        c.deltaLambdaT = sqrt(deltaLambdaT0 * deltaLambdaT0 + deltaLambdaT1 * deltaLambdaT1);
        c.deltaLambdaT = -min(c.deltaLambdaT, pxgSbFEMGetCombinedFriction(c) * abs(c.deltaLambdaN));
    }

    return true;
}

float pxgSbFEMComputeRigidChange(inout PxgSbFEMCollision c, out PxgVec3 deltaLinVel0, out PxgVec3 deltaAngVel0,
    PxgNodeIndex rigidId, float rigidInvMass)
{
    const float rigidRefCount = float(c.rigidBodyReferenceCount);

    deltaAngVel0 = pxgNodeIndexIsArticulation(rigidId) != 0u
        ? c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT
        : (c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT) * rigidRefCount;

    deltaLinVel0 = (c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * rigidInvMass * rigidRefCount;

    return c.accumulatedDeltaLambdaN;
}

float pxgSbFEMComputeFEMChange(PxgSbFEMCollision c, out PxgVec3 deltaPos, float dt)
{
    deltaPos = -(c.deltaLambdaN * c.normal + c.deltaLambdaT * c.tangent) * dt;
    return c.accumulatedDeltaLambdaN;
}

// ---------------------------------------------------------------------------
// PxParticleGpu.h phase helpers and PxgParticleSystem.h getParticleMaterial,
// kept local so this translation unit does not need pxg_sc_particlesystem.slang.

static const uint PXG_SB_PARTICLE_PHASE_GROUP_MASK = 0x000fffffu;
uint pxgSbGetGroup(uint phase) { return phase & PXG_SB_PARTICLE_PHASE_GROUP_MASK; }

PxsPBDMaterialData pxgSbGetPBDMaterial(PxsParticleMaterialData* materials, uint id, uint stride)
{
    return *(PxsPBDMaterialData*)((uint8_t*)materials + id * stride);
}

// PxgDeformableContactInfo.h: the "is in collision" bit of
// PxgFemOtherContactInfo::rigidMatInd_isInCollision.
bool pxgSbIsInCollision(PxgFemOtherContactInfo info)
{
    return (info.rigidMatInd_isInCollision & PXG_SC_OTHER_COLLISION_FLAG_MASK) != 0u;
}

void pxgSbMarkInCollision(inout PxgFemOtherContactInfo info)
{
    info.rigidMatInd_isInCollision |= PXG_SC_OTHER_COLLISION_FLAG_MASK;
}

#endif