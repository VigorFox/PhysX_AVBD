// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device mirrors for the deformable (FEM cloth / soft body) descriptors and
// the ported `deformableUtils.cuh` / `deformableCollision.cuh` helpers:
//   PxgFEMCloth.h, PxgSoftBody.h, PxgDeformableConstraints.h,
//   PxgDeformableContactInfo.h, PxsDeformableSurfaceMaterialCore.h,
//   PxsDeformableVolumeMaterialCore.h, PxsPBDMaterialCore.h
//
// Layouts mirror the host C++ headers byte-for-byte.

#ifndef PXG_SC_DEFORMABLE_SLANG_H
#define PXG_SC_DEFORMABLE_SLANG_H

#include "pxg_sc_descs_particle.slang"

// PxDeformableSurface.h / PxDeformableVolume.h bit budgets. The *_TRI / *_VTX /
// *_TET names are element-id masks, not counts: the host spells them
// 0x000fffff, so `mask & compressedId` keeps the low 20 bits.
static const uint PXG_SC_MAX_NB_DEFORMABLE_SURFACE = 1u << 12;
static const uint PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI = 0x000fffffu;
static const uint PXG_SC_MAX_NB_DEFORMABLE_SURFACE_VTX = 0x000fffffu;
static const uint PXG_SC_MAX_NB_DEFORMABLE_VOLUME = 1u << 12;
static const uint PXG_SC_MAX_NB_DEFORMABLE_VOLUME_TET = 0x000fffffu;

static const uint PXG_SC_BITSHIFT_TET_ID = 20u;
static const uint PXG_SC_BITSHIFT_ELEMENT_ID = 20u;

uint pxgScGetClothElementIndex(uint compressedId) { return PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI & compressedId; }
uint pxgScGetClothId(uint compressedId) { return compressedId >> PXG_SC_BITSHIFT_ELEMENT_ID; }
uint pxgScGetSoftBodyElementIndex(uint compressedId) { return PXG_SC_MAX_NB_DEFORMABLE_VOLUME_TET & compressedId; }
uint pxgScGetSoftBodyId(uint compressedId) { return compressedId >> PXG_SC_BITSHIFT_TET_ID; }
uint pxgScGetParticleIndex(uint64_t compressedId) { return uint(0xffffffffull & compressedId); }
uint pxgScGetParticleSystemId(uint64_t compressedId) { return uint(compressedId >> 32ull); }

bool pxgScGetIsVertexType(float4 baryOrType)
{
    return baryOrType.x == 0.0f && baryOrType.y == 0.0f && baryOrType.z == 0.0f && baryOrType.w == 0.0f;
}

// ---------------------------------------------------------------------------
// PxsDeformableSurfaceMaterialCore.h / PxsDeformableVolumeMaterialCore.h

struct PxsDeformableSurfaceMaterialData
{
    float youngs;
    float poissons;
    float dynamicFriction;
    float thickness;
    float bendingStiffness;
    float elasticityDamping;
    float bendingDamping;
    float padding[1];
};

struct PxsDeformableVolumeMaterialData
{
    float youngs;
    float poissons;
    float dynamicFriction;
    float thickness;
    float elasticityDamping;
    float dampingScale;
    float damping;
    float pad[1];
};

// PxsPBDMaterialCore.h (PxsPBDMaterialData derives PxsParticleMaterialData).
struct PxsPBDMaterialData
{
    float friction;
    float damping;
    float adhesion;
    float gravityScale;
    float adhesionRadiusScale;

    uint flags;
    float viscosity;
    float vorticityConfinement;
    float surfaceTension;
    float cohesion;
    float lift;
    float drag;
    float cflCoefficient;
    float particleFrictionScale;
    float particleAdhesionScale;
};

// ---------------------------------------------------------------------------
// PxgDeformableConstraints.h

struct PxgFemRigidConstraintBlock
{
    float4 raXn_resp[32];
    float4 raXnF0_resp[32];
    float4 raXnF1_resp[32];

    float4 normal_errorW[32];

    float4 fricTan0_invMass0[32];
    float4 barycentric[32];
    float maxPenBias[32];
};

struct PxgFEMParticleConstraintBlock
{
    float4 normal_pen[32];
    float4 barycentric[32];
    float velMultiplier[32];
};

struct PxgFEMRigidAttachmentConstraint
{
    float4 baryOrType[32];
    float4 raXn0_biasW[32];
    float4 raXn1_biasW[32];
    float4 raXn2_biasW[32];
    float4 velMultiplierXYZ_invMassW[32];
    uint elemId[32];
    uint64_t rigidId[32];
    uint rigidBodyReferenceCount[32];
};

struct PxgFEMFEMAttachmentConstraint
{
    float4 barycentric0[32];
    float4 barycentric1[32];
    uint64_t elemId0[32];
    uint64_t elemId1[32];
};

struct PxgSoftBodySoftBodyConstraintBlock
{
    float4 barycentric0[32];
    float4 barycentric1[32];
    float4 normal_pen[32];
    float velMultiplier[32];
    float friction[32];
};

// ---------------------------------------------------------------------------
// PxgDeformableContactInfo.h

static const uint PXG_SC_AUX_IND0_BITS = 14u;
static const uint PXG_SC_AUX_IND1_BITS = 15u;
static const uint PXG_SC_AUX_IND0_MASK = (1u << PXG_SC_AUX_IND0_BITS) - 1u;
static const uint PXG_SC_AUX_IND1_MASK = ((1u << PXG_SC_AUX_IND1_BITS) - 1u) << PXG_SC_AUX_IND0_BITS;
static const uint PXG_SC_AUX_IND1_SHIFT = PXG_SC_AUX_IND0_BITS;
static const uint PXG_SC_CONTACT_FLAG_SHIFT = 29u;
static const uint PXG_SC_PAIR_TYPE_FLAG_SHIFT = 30u;
static const uint PXG_SC_VALIDITY_FLAG_SHIFT = 31u;
static const uint PXG_SC_CONTACT_FLAG_MASK = 1u << PXG_SC_CONTACT_FLAG_SHIFT;
static const uint PXG_SC_PAIR_TYPE_FLAG_MASK = 1u << PXG_SC_PAIR_TYPE_FLAG_SHIFT;
static const uint PXG_SC_VALIDITY_FLAG_MASK = 1u << PXG_SC_VALIDITY_FLAG_SHIFT;
// PxgFemOtherContactInfo packs the collision flag into bit 31, not bit 29.
static const uint PXG_SC_OTHER_COLLISION_FLAG_MASK = 1u << 31u;

struct PxgFemFemContactInfo
{
    uint64_t pairInd0;
    uint pairInd1;
    uint auxInd;

    uint pxgGetAuxInd0() { return auxInd & PXG_SC_AUX_IND0_MASK; }
    uint pxgGetAuxInd1() { return (auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u); }
    [mutating] void pxgSetAuxInd0(uint id) { auxInd = (auxInd & ~PXG_SC_AUX_IND0_MASK) | (id & PXG_SC_AUX_IND0_MASK); }
    [mutating] void pxgSetAuxInd1(uint id)
    {
        auxInd = (auxInd & ~PXG_SC_AUX_IND1_MASK) | ((id & ((1u << PXG_SC_AUX_IND1_BITS) - 1u)) << PXG_SC_AUX_IND1_SHIFT);
    }
    [mutating] void pxgMarkValid() { auxInd |= PXG_SC_VALIDITY_FLAG_MASK; }
    [mutating] void pxgMarkInvalid() { auxInd &= ~PXG_SC_VALIDITY_FLAG_MASK; }
    [mutating] void pxgMarkValidity(bool isValid)
    {
        auxInd = (auxInd & ~PXG_SC_VALIDITY_FLAG_MASK) | (uint(isValid) << PXG_SC_VALIDITY_FLAG_SHIFT);
    }
    bool pxgIsValidPair() { return (auxInd & PXG_SC_VALIDITY_FLAG_MASK) != 0u; }
    [mutating] void pxgMarkVertexTrianglePair() { auxInd &= ~PXG_SC_PAIR_TYPE_FLAG_MASK; }
    [mutating] void pxgMarkEdgeEdgePair() { auxInd |= PXG_SC_PAIR_TYPE_FLAG_MASK; }
    bool pxgIsVertexTrianglePair() { return (auxInd & PXG_SC_PAIR_TYPE_FLAG_MASK) == 0u; }
    bool pxgIsEdgeEdgePair() { return (auxInd & PXG_SC_PAIR_TYPE_FLAG_MASK) != 0u; }
    [mutating] void pxgMarkInCollision(bool inContact)
    {
        auxInd = (auxInd & ~PXG_SC_CONTACT_FLAG_MASK) | (uint(inContact) << PXG_SC_CONTACT_FLAG_SHIFT);
    }
    bool pxgIsInCollision() { return (auxInd & PXG_SC_CONTACT_FLAG_MASK) != 0u; }
};

struct PxgFemOtherContactInfo
{
    uint64_t pairInd0;
    uint pairInd1;
    uint rigidMatInd_isInCollision;

    [mutating] void pxgSetRigidMaterialIndex(uint matIndex)
    {
        rigidMatInd_isInCollision = (rigidMatInd_isInCollision & PXG_SC_OTHER_COLLISION_FLAG_MASK) |
                                    (matIndex & ~PXG_SC_OTHER_COLLISION_FLAG_MASK);
    }
    [mutating] void pxgMarkInCollision(bool inContact)
    {
        if (inContact)
            rigidMatInd_isInCollision |= PXG_SC_OTHER_COLLISION_FLAG_MASK;
        else
            rigidMatInd_isInCollision &= ~PXG_SC_OTHER_COLLISION_FLAG_MASK;
    }
    uint pxgGetRigidMaterialIndex() { return rigidMatInd_isInCollision & ~PXG_SC_OTHER_COLLISION_FLAG_MASK; }
    bool pxgIsInCollision() { return (rigidMatInd_isInCollision & PXG_SC_OTHER_COLLISION_FLAG_MASK) != 0u; }
};

// ---------------------------------------------------------------------------
// PxgFEMCloth.h

struct PxgFEMClothData
{
    uint mMaxNbNonSharedTrisPerPartition;
    uint mSharedTriPairRemapOutputSize;
    uint mNonSharedTriPairRemapOutputSize;
    uint mMaxNbSharedTriPairsPerPartition;
    uint mMaxNbNonSharedTriPairsPerPartition;
    uint mNbPackedNodes;
};

struct PxgFEMCloth
{
    void* mTriMeshData;

    float4* mVelocity_InvMass;
    float4* mPosition_InvMass;
    float4* mRestPosition;

    float4* mPrevPositionInContactOffset;
    float4* mPrevPositionInRestOffset;

    float* mDynamicFrictions;
    uint16_t* mMaterialIndices;

    uint* mTrianglesWithActiveEdges;
    uint4* mTriangleVertexIndices;
    uint4* mOrderedNonSharedTriangleVertexIndices_triIndex;
    float2* mOrderedSharedTriangleLambdas;
    float2* mOrderedNonSharedTriangleLambdas;
    float4* mOrderedNonSharedTriangleRestPoseInv;

    uint4* mOrderedSharedTrianglePairVertexIndices;
    uint4* mOrderedNonSharedTrianglePairVertexIndices;

    float4* mOrderedSharedRestBendingAngle_flexuralStiffness_damping;
    float4* mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping;

    float* mSharedBendingLambdas;
    float* mNonSharedBendingLambdas;

    uint8_t mNonSharedTriPair_hasActiveBending;

    float4* mOrderedSharedRestEdge0_edge1;
    float4* mOrderedSharedRestEdgeLength_material0_material1;

    float4* mPosition_InvMassCP;

    uint* mNonSharedTriAccumulatedPartitionsCP;

    uint* mSharedTriPairRemapOutputCP;
    uint* mNonSharedTriPairRemapOutputCP;

    uint* mSharedTriPairAccumulatedCopiesCP;
    uint* mNonSharedTriPairAccumulatedCopiesCP;

    uint* mSharedTriPairAccumulatedPartitionsCP;
    uint* mNonSharedTriPairAccumulatedPartitionsCP;

    float4* mDeltaPos;
    float4* mAccumulatedDeltaPos;
    float4* mAccumulatedDeltaVel;

    PxBounds3Mirror* mPackedNodeBounds;

    PxgFemRigidConstraintBlock* mRigidConstraints;

    float mLinearDamping;
    float mMaxLinearVelocity;
    float mPenBiasClamp;

    float mSettlingThreshold;
    float mSleepThreshold;
    float mSettlingDamping;
    float mSelfCollisionFilterDistance;

    uint mNbVerts;
    uint mNbTriangles;
    uint mNbNonSharedTriangles;
    uint mNbTrianglesWithActiveEdges;

    uint mNbTrianglePairs;
    uint mNbSharedTrianglePairs;
    uint mNbNonSharedTrianglePairs;

    uint mNbNonSharedTriPartitions;
    uint mNbSharedTriPairPartitions;
    uint mNbNonSharedTriPairPartitions;

    uint mNonSharedTriClusterId;
    uint mSharedTriPairClusterId;
    uint mNonSharedTriPairClusterId;

    uint mElementIndex;
    uint mGpuRemapIndex;
    uint8_t mActorFlags;
    uint8_t mBodyFlags;
    uint16_t mSurfaceFlags;

    uint mIsActive;
    float mRestDistance;
    float mOriginalContactOffset;

    uint mNbCollisionPairUpdatesPerTimestep;
    uint mNbCollisionSubsteps;
};

// ---------------------------------------------------------------------------
// PxgSoftBody.h

struct PxgSoftBodyData
{
    uint mRemapOutputSizeGM;
    uint mMaxTetsPerPartitionsGM;
    uint mTetsRemapSize;
    uint mNbPackedNodes;
};

struct PxgSoftBody
{
    void* mTetMeshData;
    uint8_t* mTetMeshSurfaceHint;
    uint4* mTetIndices;
    uint* mTetIndicesRemapTable;
    PxgMat33* mTetraStresses;
    PxgMat33* mTetraRestPoses;
    float* mTetraStressCoefficient;
    float4* mTetraRotations;
    float4* mPosition_InvMass;
    float4* mRestPosition;

    uint4* mSimTetIndices;
    float4* mSimVelocity_InvMass;
    float4* mSimPosition_InvMass;

    float4* mSimKinematicTarget;
    uint8_t* mVertsAreDeformed;
    uint8_t* mVertsCanNotDeform;
    float4* mSimDeltaPos;
    PxgMat33Block* mSimTetraRestPoses;
    PxgMat33Block* mOrigQinv;

    uint* mSimOrderedTetrahedrons;
    uint* mSimJacobiVertIndices;

    float4* mSimTetraRotations;

    float4* mSimVelocity_invMassCP;
    float4* mSimPosition_InvMassCP;
    uint4* mSimRemapOutputCP;
    uint* mSimAccumulatedCopiesCP;
    uint* mSimAccumulatedPartitionsCP;

    float4* mVertsBarycentricInGridModel;
    uint* mVertsRemapInGridModel;

    uint* mTetsRemapColToSim;
    uint* mTetsAccumulatedRemapColToSim;

    uint8_t* mSurfaceVertsHint;
    uint* mSurfaceVertToTetRemap;

    PxgSpatialVectorBlock* mSimTetraMultipliers;

    float4* mSimDelta;

    PxBounds3Mirror* mPackedNodeBounds;

    uint16_t* mOrderedMaterialIndices;
    uint16_t* mMaterialIndices;

    PxgNonRigidFilterPair* mFilteringPairs;
    uint mNumFilterPairs;

    float mLinearDamping;
    float mMaxLinearVelocity;
    float mPenBiasClamp;

    float mSettlingThreshold;
    float mSleepThreshold;
    float mSettlingDamping;
    float mSelfCollisionFilterDistance;
    float mSelfCollisionStressTolerance;

    PxgQuat mInitialRotation;
    uint mNumVerts;
    uint mNumTets;

    uint mNumVertsGM;
    uint mNumTetsGM;
    uint mNumPartitionsGM;

    uint mElementIndex;
    uint mGpuRemapIndex;
    uint8_t mActorFlags;
    uint8_t mBodyFlags;
    uint16_t mVolumeFlags;

    uint4* mSimPullIndices;

    uint mAwake;
    uint mNumTetsPerElement;
    uint mNumJacobiVertices;

    float mRestDistance;
    float mOriginalContactOffset;
    float mJacobiScale;
};

// ---------------------------------------------------------------------------
// PxgSimulationCoreDesc.h: PxgRigidFilterPair / PxgNonRigidFilterPair /
// PxgFEMRigidAttachment.

struct PxgRigidFilterPair
{
    uint64_t index0;
    uint64_t index1;
    uint index2;
    uint pading[3];
};

struct PxgNonRigidFilterPair
{
    uint64_t index0;
    uint index1;
    uint index2;
};

struct PxgFEMRigidAttachment
{
    uint64_t index0;
    uint64_t index1;
    uint index2;
    uint pading[3];

    PxgVec3 localPose0;
    uint rigidBodyReferenceCount;

    float4 baryOrType1;
};

struct PxgFEMFEMAttachment
{
    float4 barycentricCoordinates0;
    float4 barycentricCoordinates1;
    uint64_t index0;
    uint index1;
};

// ---------------------------------------------------------------------------
// PxgSolverBody.h

// PxAlignedTransform is PX_ALIGN(16, PxTransform): 28 bytes rounded up to 32.
struct PxAlignedTransformMirror
{
    PxgQuat q;
    PxgVec3 p;
    float pad[1];
};

struct PxgSolverTxIData
{
    PxgTransform deltaBody2World;
    PxgMat33 sqrtInvInertia;
};

struct PxgSolverBodyData
{
    float4 initialAngVelXYZ_penBiasClamp;
    float4 initialLinVelXYZ_invMassW;

    PxAlignedTransformMirror body2World;

    PxgNodeIndex islandNodeIndex;
    float reportThreshold;
    float maxImpulse;
    uint flags;
    float offsetSlop;
    // PX_ALIGN(16) on PxAlignedTransform rounds the host struct up to 96 bytes.
    float pad[2];
};

// ---------------------------------------------------------------------------
// deformableUtils.cuh / deformableCollision.cuh helpers.

// PxVec4T<T>: a 4-component vector.
struct PxgVec4T
{
    uint x;
    uint y;
    uint z;
    uint w;
};

PxgVec4T pxgScVec4T(uint x, uint y, uint z, uint w)
{
    PxgVec4T v;
    v.x = x;
    v.y = y;
    v.z = z;
    v.w = w;
    return v;
}

uint pxgScVec4TGet(PxgVec4T v, uint i)
{
    return i == 0u ? v.x : (i == 1u ? v.y : (i == 2u ? v.z : v.w));
}

// PxMathUtils.h: PxComputeBasisVectors
void pxgScComputeBasisVectors(PxgVec3 dir, out PxgVec3 right, out PxgVec3 up)
{
    if (abs(dir.y) <= 0.9999f)
    {
        right = pxgVec3(dir.z, 0.0f, -dir.x);
        right = pxgNormalized(right);

        up = pxgVec3(dir.y * right.z, dir.z * right.x - dir.x * right.z, -dir.y * right.x);
    }
    else
    {
        right = pxgVec3(1.0f, 0.0f, 0.0f);

        up = pxgVec3(0.0f, dir.z, -dir.y);
        up = pxgNormalized(up);
    }
}

PxgVec3 pxgScProjectVectorOntoPlane(PxgVec3 v, PxgVec3 planeNormal)
{
    return v - (pxgDot(planeNormal, v) / pxgMagnitudeSquared(planeNormal)) * planeNormal;
}

// PxPair<PxReal, PxReal> lameParameters
void pxgScLameParameters(float Young, float Poisson, out float lambda, out float mu)
{
    lambda = Young * Poisson / ((1.0f + Poisson) * (1.0f - 2.0f * Poisson));
    mu = Young / (2.0f * (1.0f + Poisson));
}

// Matthias Mueller's rotation extraction.
void pxgScExtractRotation(PxgMat33 A, inout PxgQuat q, int maxIter)
{
    const float eps = 1.0e-6f;
    for (int iter = 0; iter < maxIter; iter++)
    {
        const PxgMat33 R = pxgMat33FromQuat(q);
        PxgVec3 omega = pxgCross(R.column0, A.column0) + pxgCross(R.column1, A.column1) +
            pxgCross(R.column2, A.column2);
        omega = omega * (1.0f / (abs(pxgDot(R.column0, A.column0) + pxgDot(R.column1, A.column1) +
            pxgDot(R.column2, A.column2)) + eps));

        const float w = pxgNormalize(omega);

        PxgQuat tempQ;
        if (w < eps)
            tempQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        else
            tempQ = pxgQuat(omega.x * w, omega.y * w, omega.z * w, w);

        q = tempQ * q;
        pxgQuatNormalize(q);

        if (w < eps)
            break;
    }
}

PxgQuat pxgScQuatGetConjugate(PxgQuat q) { return pxgQuat(-q.x, -q.y, -q.z, q.w); }

PxgQuat pxgScQuatGetNormalized(PxgQuat q)
{
    PxgQuat r = q;
    pxgQuatNormalize(r);
    return r;
}

PxgMat33 pxgScMat33FromQuatConjugate(PxgQuat q) { return pxgMat33FromQuat(pxgScQuatGetConjugate(q)); }

void pxgScSbExtractRotationAPD(PxgMat33 F, inout PxgQuat q, int maxIter)
{
    const float eps = 1.0e-6f;
    const float threshold = 1.0f - eps;
    for (int i = 0; i < maxIter; ++i)
    {
        const PxgMat33 B = pxgMat33Multiply(pxgScMat33FromQuatConjugate(q), F);
        PxgVec3 gradient = pxgVec3(B.column2.y - B.column1.z, B.column0.z - B.column2.x,
            B.column1.x - B.column0.y);
        if (i == 0 && pxgMagnitudeSquared(gradient) < 1e-16f)
            gradient = pxgVec3(-2.0f, 0.0f, 0.0f);

        const float h00 = B.column1.y + B.column2.z;
        const float h11 = B.column0.x + B.column2.z;
        const float h22 = B.column0.x + B.column1.y;
        const float h01 = -0.5f * (B.column1.x + B.column0.y);
        const float h02 = -0.5f * (B.column2.x + B.column0.z);
        const float h12 = -0.5f * (B.column2.y + B.column1.z);
        const float detH = -h02 * h02 * h11 + 2.0f * h01 * h02 * h12 - h00 * h12 * h12 - h01 * h01 * h22 +
            h00 * h11 * h22;
        PxgVec3 omega;
        const float factor = -0.25f / detH;
        omega.x = factor * ((h11 * h22 - h12 * h12) * gradient.x + (h02 * h12 - h01 * h22) * gradient.y +
            (h01 * h12 - h02 * h11) * gradient.z);
        omega.y = factor * ((h02 * h12 - h01 * h22) * gradient.x + (h00 * h22 - h02 * h02) * gradient.y +
            (h01 * h02 - h00 * h12) * gradient.z);
        omega.z = factor * ((h01 * h12 - h02 * h11) * gradient.x + (h01 * h02 - h00 * h12) * gradient.y +
            (h00 * h11 - h01 * h01) * gradient.z);
        if (abs(detH) < 1e-9f)
            omega = -gradient;
        if (pxgDot(omega, gradient) > 0.0f)
            omega = gradient * -0.125f;
        const float l_omega2 = pxgMagnitudeSquared(omega);
        const float w = (1.0f - l_omega2) / (1.0f + l_omega2);
        const PxgVec3 vec = omega * (2.0f / (1.0f + l_omega2));
        q = q * pxgQuat(vec.x, vec.y, vec.z, w);
        if (w > threshold)
            break;
    }
}

// AtomicAdd(float4&, PxVec3): accumulate the xyz components.
void pxgScAtomicAddVec3(float4* target, PxgVec3 v)
{
    pxgAtomicAdd(&target->x, v.x);
    pxgAtomicAdd(&target->y, v.y);
    pxgAtomicAdd(&target->z, v.z);
}

void pxgScUpdateTetPositionDelta(float4* outputDeltaPositions, uint4 tetVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[tetVertIndices.x], deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[tetVertIndices.y], deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[tetVertIndices.z], deltaPosition * invMassBary.z);
    if (invMassBary.w > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[tetVertIndices.w], deltaPosition * invMassBary.w);
}

void pxgScUpdateTriPositionDelta(float4* outputDeltaPositions, uint4 triVertIndices, PxgVec3 deltaPosition,
    float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[triVertIndices.x], deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[triVertIndices.y], deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgScAtomicAddVec3(&outputDeltaPositions[triVertIndices.z], deltaPosition * invMassBary.z);
}

// ---------------------------------------------------------------------------
// deformableCollision.cuh: closestPtLineLine / closestPtPointEdge /
// closestPtEdgeEdge.

bool pxgScClosestPtLineLine(PxgVec3 p0, PxgVec3 p1, PxgVec3 q0, PxgVec3 q1, inout float s, inout float t,
    inout float distSq)
{
    const PxgVec3 d0 = p1 - p0;
    const PxgVec3 d1 = q1 - q0;
    const PxgVec3 r = p0 - q0;

    const float a = pxgDot(d0, d0);
    const float e = pxgDot(d1, d1);
    const float f = pxgDot(d1, r);

    if (a <= 1e-30f || e <= 1e-30f)
        return false;

    const float c = pxgDot(d0, r);
    const float b = pxgDot(d0, d1);
    const float denom = a * e - b * b;

    if (denom != 0.0f)
        s = clamp((b * f - c * e) / denom, 0.0f, 1.0f);
    else
        s = 0.0f;

    t = (b * s + f) / e;

    if (t < 0.0f)
    {
        t = 0.0f;
        s = clamp(-c / a, 0.0f, 1.0f);
    }
    else if (t > 1.0f)
    {
        t = 1.0f;
        s = clamp((b - c) / a, 0.0f, 1.0f);
    }

    const PxgVec3 c0 = p0 + d0 * s;
    const PxgVec3 c1 = q0 + d1 * t;
    distSq = pxgMagnitudeSquared(c0 - c1);
    return true;
}

float pxgScClosestPtPointEdge(PxgVec3 p, PxgVec3 e0, PxgVec3 e1)
{
    const PxgVec3 d = e1 - e0;
    const float denom = pxgDot(d, d);
    if (denom <= 1e-30f)
        return 0.0f;
    return clamp(pxgDot(p - e0, d) / denom, 0.0f, 1.0f);
}

bool pxgScClosestPtEdgeEdge(PxgVec3 e0v0, PxgVec3 e0v1, PxgVec3 e1v0, PxgVec3 e1v1, inout float s,
    inout float t, inout float distSq)
{
    if (!pxgScClosestPtLineLine(e0v0, e0v1, e1v0, e1v1, s, t, distSq))
        return false;

    if (s < 0.0f || s > 1.0f || t < 0.0f || t > 1.0f)
    {
        float w[4];
        w[0] = pxgScClosestPtPointEdge(e0v0, e1v0, e1v1);
        w[1] = pxgScClosestPtPointEdge(e0v1, e1v0, e1v1);
        w[2] = pxgScClosestPtPointEdge(e1v0, e0v0, e0v1);
        w[3] = pxgScClosestPtPointEdge(e1v1, e0v0, e0v1);

        float candidates[4][2];
        candidates[0][0] = 0.0f; candidates[0][1] = w[0];
        candidates[1][0] = 1.0f; candidates[1][1] = w[1];
        candidates[2][0] = w[2]; candidates[2][1] = 0.0f;
        candidates[3][0] = w[3]; candidates[3][1] = 1.0f;

        int minIndex = 0;
        distSq = 3.402823466e+38f;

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
// deformableUtils.cuh: prepareFEMContacts

void pxgScPrepareFEMContacts(PxgFemRigidConstraintBlock* constraint, PxgVec3 normal,
    PxgSolverSharedDescPGS* sharedDesc, PxgVec3 p, float pen, PxgVec3 delta, PxgNodeIndex rigidId,
    float4 barycentric, PxgConstraintPrepareDesc* prepareDesc, uint* solverBodyIndices, float penBiasClampFEM,
    float invDt, bool isTGS, uint threadIdx)
{
    const uint threadIndexInWarp = threadIdx & 31u;

    PxAlignedTransformMirror* bodyFrames = (PxAlignedTransformMirror*)prepareDesc->body2WorldPool;

    PxgBodySim* bodySims = sharedDesc->base.mBodySimBufferDeviceData;

    PxgSolverBodyData* solverBodyData = (PxgSolverBodyData*)prepareDesc->solverBodyDataPool;
    PxgSolverTxIData* solverDataTxIPool = (PxgSolverTxIData*)prepareDesc->solverBodyTxIDataPool;

    PxgVec3 t0;
    PxgVec3 t1;
    pxgScComputeBasisVectors(normal, t0, t1);

    float penBiasClampRigid;
    float4 raXn_resp;
    float4 raXnF0_resp;
    float4 raXnF1_resp;
    float invMass0;

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint nodeIndexA = pxgNodeIndexIndex(rigidId);
        const uint artiId = bodySims[nodeIndexA].articulationRemapId;

        PxgArticulation articulation = sharedDesc->base.articulations[artiId];

        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);
        const PxgTransform body2World = articulation.linkBody2Worlds[linkID];
        penBiasClampRigid = articulation.links[linkID].initialAngVelXYZ_penBiasClamp.w;

        const PxgVec3 bodyFrame0p = body2World.p;

        const PxgVec3 ra = p - bodyFrame0p;
        const PxgVec3 raXn = pxgCross(ra, normal);
        const PxgVec3 raXF0 = pxgCross(ra, t0);
        const PxgVec3 raXF1 = pxgCross(ra, t1);

        PxgSpatialMatrix spatialResponse = articulation.spatialResponseMatrixW[linkID];

        const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal, raXn));
        const float resp0 = pxgDot(deltaV0.top, raXn) + pxgDot(deltaV0.bottom, normal);

        const PxgSpatialVector deltaFV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t0, raXF0));
        const PxgSpatialVector deltaFV1 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t1, raXF1));

        const float respF0 = pxgDot(deltaFV0.top, raXF0) + pxgDot(deltaFV0.bottom, t0);
        const float respF1 = pxgDot(deltaFV1.top, raXF1) + pxgDot(deltaFV1.bottom, t1);

        raXn_resp = float4(raXn.x, raXn.y, raXn.z, resp0);
        raXnF0_resp = float4(raXF0.x, raXF0.y, raXF0.z, respF0);
        raXnF1_resp = float4(raXF1.x, raXF1.y, raXF1.z, respF1);

        invMass0 = 1.0f;
    }
    else
    {
        uint idx = 0u;
        if (!pxgNodeIndexIsStaticBody(rigidId))
            idx = solverBodyIndices[pxgNodeIndexIndex(rigidId)];

        const PxgMat33 invSqrtInertia0 = solverDataTxIPool[idx].sqrtInvInertia;
        const float4 linVel_invMass0 = solverBodyData[idx].initialLinVelXYZ_invMassW;
        penBiasClampRigid = solverBodyData[idx].initialAngVelXYZ_penBiasClamp.w;
        invMass0 = linVel_invMass0.w;

        const bool isKinematic = (invMass0 == 0.0f) && (!pxgNodeIndexIsStaticBody(rigidId));

        const PxAlignedTransformMirror bodyFrame0 = bodyFrames[idx];
        const PxgVec3 bodyFrame0p = bodyFrame0.p;

        const PxgVec3 ra = p - bodyFrame0p;
        const PxgVec3 raXn = pxgCross(ra, normal);
        const PxgVec3 raXF0 = pxgCross(ra, t0);
        const PxgVec3 raXF1 = pxgCross(ra, t1);

        const PxgVec3 raXnSqrtInertia = pxgMat33Transform(invSqrtInertia0, raXn);
        const float resp0 = pxgDot(raXnSqrtInertia, raXnSqrtInertia) + invMass0;

        const PxgVec3 raXF0SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF0);
        const PxgVec3 raXF1SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF1);

        const float respF0 = pxgDot(raXF0SqrtInertia, raXF0SqrtInertia) + invMass0;
        const float respF1 = pxgDot(raXF1SqrtInertia, raXF1SqrtInertia) + invMass0;

        if (isKinematic)
        {
            raXn_resp = float4(raXn.x, raXn.y, raXn.z, resp0);
            raXnF0_resp = float4(raXF0.x, raXF0.y, raXF0.z, respF0);
            raXnF1_resp = float4(raXF1.x, raXF1.y, raXF1.z, respF1);
        }
        else
        {
            raXn_resp = float4(raXnSqrtInertia.x, raXnSqrtInertia.y, raXnSqrtInertia.z, resp0);
            raXnF0_resp = float4(raXF0SqrtInertia.x, raXF0SqrtInertia.y, raXF0SqrtInertia.z, respF0);
            raXnF1_resp = float4(raXF1SqrtInertia.x, raXF1SqrtInertia.y, raXF1SqrtInertia.z, respF1);
        }
    }

    const float maxPenBias = max(penBiasClampRigid, penBiasClampFEM);
    const float error = pen + pxgDot(delta, normal);

    constraint->normal_errorW[threadIndexInWarp] = float4(normal.x, normal.y, normal.z, error);
    constraint->raXn_resp[threadIndexInWarp] = raXn_resp;
    constraint->raXnF0_resp[threadIndexInWarp] = raXnF0_resp;
    constraint->raXnF1_resp[threadIndexInWarp] = raXnF1_resp;
    constraint->fricTan0_invMass0[threadIndexInWarp] = float4(t0.x, t0.y, t0.z, invMass0);
    constraint->maxPenBias[threadIndexInWarp] = maxPenBias;
    constraint->barycentric[threadIndexInWarp] = barycentric;
}


#if PXG_WGSL
// ---------------------------------------------------------------------------
// pxgScPrepareFEMContacts, arena form.

PxgSpatialMatrix pxgScLdSpatialMatrixWgsl(uint w)
{
    PxgSpatialMatrix m;
    for (uint j = 0u; j < 6u; ++j)
        for (uint i = 0u; i < 6u; ++i)
            m.column[j][i] = pxgArenaF(w + j * 24u + i * 4u);
    return m;
}

void pxgScPrepareFEMContactsWgsl(uint constraint, PxgVec3 normal, uint sharedDesc, PxgVec3 p, float pen,
    PxgVec3 delta, PxgNodeIndexWgsl rigidId, float4 barycentric, uint prepareDesc, uint solverBodyIndices,
    float penBiasClampFEM, float invDt, bool isTGS, uint threadIdx)
{
    const uint threadIndexInWarp = threadIdx & 31u;

    const uint bodyFrames = pxgArenaU(prepareDesc + 168u);

    const uint bodySims = pxgArenaU(sharedDesc + 32u);

    const uint solverBodyData = pxgArenaU(prepareDesc + 64u);
    const uint solverDataTxIPool = pxgArenaU(prepareDesc + 72u);

    PxgVec3 t0;
    PxgVec3 t1;
    pxgScComputeBasisVectors(normal, t0, t1);

    float penBiasClampRigid;
    float4 raXn_resp;
    float4 raXnF0_resp;
    float4 raXnF1_resp;
    float invMass0;

    if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
    {
        const uint nodeIndexA = pxgNodeIndexIndexWgsl(rigidId);
        const uint artiId = pxgArenaU(bodySims + nodeIndexA * 224u + 176u);

        const uint articulation = pxgArenaU(sharedDesc + 40u) + artiId * 496u;

        const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);
        const uint linkBody2Worlds = pxgArenaU(articulation + 176u);
        const uint links = pxgArenaU(articulation + 32u);
        const uint srm = pxgArenaU(articulation + 168u);

        const PxgVec3 bodyFrame0p = pxgVec3(pxgArenaF(linkBody2Worlds + linkID * 28u + 16u),
            pxgArenaF(linkBody2Worlds + linkID * 28u + 20u), pxgArenaF(linkBody2Worlds + linkID * 28u + 24u));
        penBiasClampRigid = pxgArenaF(links + linkID * 80u + 12u);

        const PxgVec3 ra = p - bodyFrame0p;
        const PxgVec3 raXn = pxgCross(ra, normal);
        const PxgVec3 raXF0 = pxgCross(ra, t0);
        const PxgVec3 raXF1 = pxgCross(ra, t1);

        PxgSpatialMatrix spatialResponse = pxgScLdSpatialMatrixWgsl(srm + linkID * 144u);

        const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal, raXn));
        const float resp0 = pxgDot(deltaV0.top, raXn) + pxgDot(deltaV0.bottom, normal);

        const PxgSpatialVector deltaFV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t0, raXF0));
        const PxgSpatialVector deltaFV1 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t1, raXF1));

        const float respF0 = pxgDot(deltaFV0.top, raXF0) + pxgDot(deltaFV0.bottom, t0);
        const float respF1 = pxgDot(deltaFV1.top, raXF1) + pxgDot(deltaFV1.bottom, t1);

        raXn_resp = float4(raXn.x, raXn.y, raXn.z, resp0);
        raXnF0_resp = float4(raXF0.x, raXF0.y, raXF0.z, respF0);
        raXnF1_resp = float4(raXF1.x, raXF1.y, raXF1.z, respF1);

        invMass0 = 1.0f;
    }
    else
    {
        uint idx = 0u;
        if (!pxgNodeIndexIsStaticBodyWgsl(rigidId))
            idx = pxgArenaU(solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

        const uint txIBase = solverDataTxIPool + idx * 64u + 28u;
        const PxgMat33 invSqrtInertia0 = pxgMat33(pxgArenaLdVec3(txIBase + 0u),
            pxgArenaLdVec3(txIBase + 12u), pxgArenaLdVec3(txIBase + 24u));
        const uint sbBase = solverBodyData + idx * 96u;
        const float4 linVel_invMass0 = pxgArenaLdFloat4(sbBase + 16u);
        penBiasClampRigid = pxgArenaF(sbBase + 12u);
        invMass0 = linVel_invMass0.w;

        const bool isKinematic = (invMass0 == 0.0f) && (!pxgNodeIndexIsStaticBodyWgsl(rigidId));

        const uint bodyFrame0 = bodyFrames + idx * 32u;
        const PxgVec3 bodyFrame0p = pxgArenaLdVec3(bodyFrame0 + 16u);

        const PxgVec3 ra = p - bodyFrame0p;
        const PxgVec3 raXn = pxgCross(ra, normal);
        const PxgVec3 raXF0 = pxgCross(ra, t0);
        const PxgVec3 raXF1 = pxgCross(ra, t1);

        const PxgVec3 raXnSqrtInertia = pxgMat33Transform(invSqrtInertia0, raXn);
        const float resp0 = pxgDot(raXnSqrtInertia, raXnSqrtInertia) + invMass0;

        const PxgVec3 raXF0SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF0);
        const PxgVec3 raXF1SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF1);

        const float respF0 = pxgDot(raXF0SqrtInertia, raXF0SqrtInertia) + invMass0;
        const float respF1 = pxgDot(raXF1SqrtInertia, raXF1SqrtInertia) + invMass0;

        if (isKinematic)
        {
            raXn_resp = float4(raXn.x, raXn.y, raXn.z, resp0);
            raXnF0_resp = float4(raXF0.x, raXF0.y, raXF0.z, respF0);
            raXnF1_resp = float4(raXF1.x, raXF1.y, raXF1.z, respF1);
        }
        else
        {
            raXn_resp = float4(raXnSqrtInertia.x, raXnSqrtInertia.y, raXnSqrtInertia.z, resp0);
            raXnF0_resp = float4(raXF0SqrtInertia.x, raXF0SqrtInertia.y, raXF0SqrtInertia.z, respF0);
            raXnF1_resp = float4(raXF1SqrtInertia.x, raXF1SqrtInertia.y, raXF1SqrtInertia.z, respF1);
        }
    }

    const float maxPenBias = max(penBiasClampRigid, penBiasClampFEM);
    const float error = pen + pxgDot(delta, normal);

    const uint lane = threadIndexInWarp * 16u;
    pxgArenaStFloat4(constraint + lane + 1536u, float4(normal.x, normal.y, normal.z, error));
    pxgArenaStFloat4(constraint + lane + 0u, raXn_resp);
    pxgArenaStFloat4(constraint + lane + 512u, raXnF0_resp);
    pxgArenaStFloat4(constraint + lane + 1024u, raXnF1_resp);
    pxgArenaStFloat4(constraint + lane + 2048u, float4(t0.x, t0.y, t0.z, invMass0));
    pxgArenaSetF(constraint + threadIndexInWarp * 4u + 3072u, maxPenBias);
    pxgArenaStFloat4(constraint + lane + 2560u, barycentric);
}
#endif

#endif
