// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Narrowphase descriptor / mesh mirrors.
//
// Layouts mirror the host C++ structs byte-for-byte.
//
// Opaque handles (CUtexObject, Gu::BV32DataPacked*, PxActor*, ...) are
// mirrored as uint64_t. `bool` members are uint8_t (Slang `bool` is 4 bytes).

#ifndef PXG_NP_TYPES_SLANG_H
#define PXG_NP_TYPES_SLANG_H

#include "pxg_np_runtime.slang"

// ---------------------------------------------------------------------------
// Convex / triangle-mesh pair data (convexNpCommon.h).

static const uint PXG_CVX_TRI_MAX_CONTACTS = 5u;
static const uint PXG_MAX_MESH_MESH_PATCHES = 128u;
static const float PXG_PATCH_ACCEPTANCE_EPS = 0.996194698f;
static const uint PXG_CONVEX_TRIMESH_CACHED = 0xffffffffu;
static const uint PXG_CONVEX_MAX_VERTICES_POLYGONS = 64u;

// ConvexMeshPair -- 56 bytes, 4-byte aligned.
struct PxgConvexMeshPair
{
    PxgTransform aToB;
    int startIndex;
    int count;
    int cmIndex;
    int roundedStartIndex;
    int pad;
    uint2 materialIndices;
};

#if PXG_WGSL
PxgConvexMeshPair pxgArenaLdConvexMeshPair(uint w)
{
    PxgConvexMeshPair d;
    d.aToB.q.x = asfloat(pxgArenaU(w + 0u));
    d.aToB.q.y = asfloat(pxgArenaU(w + 4u));
    d.aToB.q.z = asfloat(pxgArenaU(w + 8u));
    d.aToB.q.w = asfloat(pxgArenaU(w + 12u));
    d.aToB.p.x = asfloat(pxgArenaU(w + 16u));
    d.aToB.p.y = asfloat(pxgArenaU(w + 20u));
    d.aToB.p.z = asfloat(pxgArenaU(w + 24u));
    d.startIndex = asint(pxgArenaU(w + 28u));
    d.count = asint(pxgArenaU(w + 32u));
    d.cmIndex = asint(pxgArenaU(w + 36u));
    d.roundedStartIndex = asint(pxgArenaU(w + 40u));
    d.pad = asint(pxgArenaU(w + 44u));
    d.materialIndices.x = pxgArenaU(w + 48u);
    d.materialIndices.y = pxgArenaU(w + 52u);
    return d;
}
#endif

// ConvexTriNormalAndIndex -- 16 bytes.
struct PxgConvexTriNormalAndIndex
{
    PxgVec3 normal;
    int index;
};

#if PXG_WGSL
PxgConvexTriNormalAndIndex pxgArenaLdConvexTriNormalAndIndex(uint w)
{
    PxgConvexTriNormalAndIndex d;
    d.normal.x = asfloat(pxgArenaU(w + 0u));
    d.normal.y = asfloat(pxgArenaU(w + 4u));
    d.normal.z = asfloat(pxgArenaU(w + 8u));
    d.index = asint(pxgArenaU(w + 12u));
    return d;
}
void pxgArenaStConvexTriNormalAndIndex(uint w, PxgConvexTriNormalAndIndex d)
{
    pxgArenaSetU(w + 0u, asuint(d.normal.x));
    pxgArenaSetU(w + 4u, asuint(d.normal.y));
    pxgArenaSetU(w + 8u, asuint(d.normal.z));
    pxgArenaSetU(w + 12u, asuint(d.index));
}
#endif

static const uint PXG_CTNI_DEFERRED_CONTACT_MASK = 0x80000000u;
static const uint PXG_CTNI_NB_CONTACTS_SHIFT = 27u;

uint pxgCtniGetTriangleIndex(uint index) { return index & ((1u << PXG_CTNI_NB_CONTACTS_SHIFT) - 1u); }
uint pxgCtniGetNbContacts(uint index) { return (index & (~PXG_CTNI_DEFERRED_CONTACT_MASK)) >> PXG_CTNI_NB_CONTACTS_SHIFT; }
uint pxgCtniIsDeferred(uint index) { return index & PXG_CTNI_DEFERRED_CONTACT_MASK; }

// ConvexTriContacts -- 4 bytes.
struct PxgConvexTriContacts
{
    uint index;
};

// ConvexTriContact -- 16 bytes.
struct PxgConvexTriContact
{
    float4 contact_sepW;
};

// ConvexTriIntermediateData -- 4 bytes.
struct PxgConvexTriIntermediateData
{
    uint gpuTriIndex;
};

static const uint PXG_CTID_eV0 = 1u << 29;
static const uint PXG_CTID_eV1 = 2u << 29;
static const uint PXG_CTID_eV2 = 3u << 29;
static const uint PXG_CTID_eE01 = 4u << 29;
static const uint PXG_CTID_eE02 = 5u << 29;
static const uint PXG_CTID_eE12 = 6u << 29;
static const uint PXG_CTID_eMASK = 0xe0000000u;

bool pxgCtidIsEdgeContact(uint mask) { return (mask & 0x80000000u) != 0u; }

// ---------------------------------------------------------------------------
// PxHeightFieldSample -- 4 bytes.
struct PxHeightFieldSample
{
    int16_t height;
    uint8_t materialIndex0;
    uint8_t materialIndex1;
};

uint16_t pxgHfSampleTessFlag(PxHeightFieldSample s) { return uint16_t(s.materialIndex1 & 0x80u); }

static const uint PXG_HF_BOUNDARY = 0xffffffffu;
static const uint PXG_HF_MATERIAL_HOLE = 0xffffffffu;

// ---------------------------------------------------------------------------
// PxgTriangleMesh (triangleMesh.cuh) -- 120 bytes on a 64-bit host.
struct PxgTriangleMesh
{
    uint numVerts;
    uint numTris;
    uint numBv32TreeNodes;
    uint nbPackedNodes;
    uint64_t bv32PackedNodes;
    float4* trimeshVerts;
    uint4* indices;
    uint* trimeshFaceRemap;
    uint4 sdfDims;
    PxgVec3 meshLower;
    float spacing;
    uint subgridSize;
    float subgridsMinSdfValue;
    float subgridsMaxSdfValue;
    uint pad;
    uint64_t mTexObject;
    uint64_t mTexObjectSparse;
    uint* subgridStarts;
    uint pad2[2];
};

// ---------------------------------------------------------------------------
// PxgRigidFilterPair / PxgNonRigidFilterPair / PxgFEMFEMAttachment
// (PxgSimulationCoreDesc.h).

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

struct PxgFEMFEMAttachment
{
    float4 barycentricCoordinates0;
    float4 barycentricCoordinates1;
    uint64_t index0;
    uint index1;
};

// ---------------------------------------------------------------------------
// PxgParticleSystem family (PxgParticleSystem.h).

struct PxgPBDParticleMaterialDerived
{
    float surfaceTensionDerived;
    float cohesion;
    float cohesion1;
    float cohesion2;
};

struct PxgParticleSystemData
{
    PxgVec3 mBoundCenter;
    uint mElementIndex;
    uint mRemapIndex;
    float mRestOffset;
    float mSolidRestOffset;
    float mSpiky1;
    float mSpiky2;
    float mRestDensity;
    float mRestDensityBoundary;
    float mFluidSurfaceConstraintScale;
    float mLambdaScale;
    float mRelaxationFactor;
    float mFluidRestOffset;
    float mInvRestDensity;
    uint mFlags;
    float mMaxVelocity;
    uint16_t mLockFlags;
    uint mNumPhaseToMaterials;
    PxgVec3 mWind;
};

struct PxgParticleCollisionHeader
{
    uint mPrimitiveCollisionStartIndex;
    uint mPrimitiveCounts;
};

struct PxgParticleContactInfo
{
    float4 mNormal_PenW;
};

static const uint PXG_MAX_STATIC_CONTACTS_PER_PARTICLE = 12u;
static const uint PXG_MAX_STATIC_CONTACTS_PER_MESH = 6u;

struct PxgParticleSimBuffer
{
    float4* mPositionInvMasses;
    float4* mVelocities;
    float4* mRestPositions;
    uint* mPhases;
    uint mNumActiveParticles;
    uint mFlags;
    uint mDiffuseParticleBufferIndex;
    uint mUniqueId;
};

struct PxgParticleDiffuseSimBuffer
{
    uint mParams[10]; // PxDiffuseParticleParams, 40 bytes
    float4* mDiffusePositions_LifeTime;
    float4* mDiffuseVelocities;
    uint mMaxNumParticles;
    int* mNumDiffuseParticles;
    int* mNumActiveDiffuseParticles;
    uint mStartIndex;
    uint mFlags;
};

// PxgParticlePrimitiveContact -- 32 bytes.
struct PxgParticlePrimitiveContact
{
    PxgVec4 normal_pen;
    uint64_t rigidId;
    uint64_t particleId;
};

#if PXG_WGSL
struct PxgParticlePrimitiveContactWgsl
{
    PxgVec4 normal_pen;
    uint rigidIdLo;
    uint rigidIdHi;
    uint particleIdLo;
    uint particleIdHi;
};

PxgParticlePrimitiveContactWgsl pxgArenaLdParticlePrimitiveContactWgsl(uint w)
{
    PxgParticlePrimitiveContactWgsl d;
    d.normal_pen.x = asfloat(pxgArenaU(w + 0u));
    d.normal_pen.y = asfloat(pxgArenaU(w + 4u));
    d.normal_pen.z = asfloat(pxgArenaU(w + 8u));
    d.normal_pen.w = asfloat(pxgArenaU(w + 12u));
    d.rigidIdLo = pxgArenaU(w + 16u);
    d.rigidIdHi = pxgArenaU(w + 20u);
    d.particleIdLo = pxgArenaU(w + 24u);
    d.particleIdHi = pxgArenaU(w + 28u);
    return d;
}
void pxgArenaStParticlePrimitiveContactWgsl(uint w, PxgParticlePrimitiveContactWgsl d)
{
    pxgArenaSetU(w + 0u, asuint(d.normal_pen.x));
    pxgArenaSetU(w + 4u, asuint(d.normal_pen.y));
    pxgArenaSetU(w + 8u, asuint(d.normal_pen.z));
    pxgArenaSetU(w + 12u, asuint(d.normal_pen.w));
    pxgArenaSetU(w + 16u, d.rigidIdLo);
    pxgArenaSetU(w + 20u, d.rigidIdHi);
    pxgArenaSetU(w + 24u, d.particleIdLo);
    pxgArenaSetU(w + 28u, d.particleIdHi);
}
#endif

// PxgParticleContactWriter -- 88 bytes.
struct PxgParticleContactWriter
{
    PxgParticlePrimitiveContact* particleContacts;
    uint* numTotalContacts;
    uint64_t* contactSortedByParticle;
    uint* tempContactByParticle;
    uint* contactIndexSortedByParticle;
    uint64_t* contactByRigid;
    uint* tempContactByRigid;
    uint* contactIndexSortedByRigid;
    uint maxContacts;
};

// ---------------------------------------------------------------------------
// PxgSoftBody (PxgSoftBody.h) -- 432 bytes, 16-byte aligned.
struct PxgSoftBody
{
    uint64_t mTetMeshData;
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
    uint64_t mSimTetraRestPoses;
    uint64_t mOrigQinv;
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
    uint64_t mSimTetraMultipliers;
    float4* mSimDelta;
    PxgBounds3* mPackedNodeBounds;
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
// PxgFEMCloth (PxgFEMCloth.h).
struct PxgFEMCloth
{
    uint64_t mTriMeshData;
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
    PxgBounds3* mPackedNodeBounds;
    uint64_t mRigidConstraints;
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
// PxgVelocityPack (dataReadWriteHelper.cuh).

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

// ---------------------------------------------------------------------------
// Layout-gate probe. Referencing every mirrored type from one entry point
// keeps the host-mirrored structs reachable from Slang reflection.

[shader("compute")]
[numthreads(1, 1, 1)]
void pxgNpAbiProbe(
    PxgVec3* a0, PxgVec4* a1, PxgQuat* a2, PxgMat33* a3, PxgTransform* a4,
    PxgBounds3* a5, PxgMeshScale* a6, PxgShape* a7, PxgContactManagerInput* a8,
    PxsContactManagerOutput* a9, PxContactPatch* a10, PxContact* a11,
    PxFrictionPatch* a12, PxgNodeIndex* a13, PxGpuContactPair* a14,
    PxsMaterialData* a15, PxsCachedTransform* a16, PxgPatchAndContactCounters* a17,
    PxgManifoldContact* a18, PxgPersistentContactManifold* a19,
    PxgPersistentContactMultiManifold* a20, PxgPairManagementData* a21,
    PxsTorsionalFrictionData* a22, PxgConvexMeshPair* a23,
    PxgConvexTriNormalAndIndex* a24, PxgConvexTriContacts* a25,
    PxgConvexTriContact* a26, PxgConvexTriIntermediateData* a27,
    PxHeightFieldSample* a28, PxgTriangleMesh* a29, PxgRigidFilterPair* a30,
    PxgNonRigidFilterPair* a31, PxgFEMFEMAttachment* a32,
    PxgPBDParticleMaterialDerived* a33, PxgParticleSystemData* a34,
    PxgParticleCollisionHeader* a35, PxgParticleContactInfo* a36,
    PxgParticleSimBuffer* a37, PxgParticleDiffuseSimBuffer* a38,
    PxgParticlePrimitiveContact* a39, PxgParticleContactWriter* a40,
    PxgSoftBody* a41, PxgFEMCloth* a42, PxgVelocityPackPGS* a43,
    PxgVelocityPackTGS* a44)
{
}

#endif
