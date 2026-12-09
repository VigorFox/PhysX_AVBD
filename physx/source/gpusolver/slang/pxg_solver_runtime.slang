// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Portable device runtime for the gpusolver Slang migration.
//
// The base runtime (PxVec3/PxQuat/PxMat33/PxTransform mirrors, warp
// primitives, reductions, scans, bit helpers, atomics) now lives in the shared
// device foundation; this file only adds the solver-specific mirrors:
//   * PxAlignedQuat / PxAlignedMat33 / PxAlignedTransform (16-byte aligned)
//   * PxNodeIndex
//   * PxgSolverBodyData / PxgSolverTxIData / PxgSolverBodySleepData
//   * PxgBodySim / PxgBodySimVelocities
//   * PxgSolverCoreDesc / PxgSolverSharedDesc<IterData>
//   * PxgRadixSortDesc / PxgRadixSortBlockDesc / Dy::ThresholdStreamElement
//   * RadixSort.cuh (radixSortSingleBlock / radixSortCalculateRanks)
//
// The CUDA reference in gpusolver/src/CUDA is the behavioural contract.

#ifndef PXG_SOLVER_SLANG_RUNTIME_H
#define PXG_SOLVER_SLANG_RUNTIME_H

#include "../../gpudevice/slang/pxg_shared_math.slang"

// ===========================================================================
// gpusolver additions
// ===========================================================================

// PxAlignedQuat / PxAlignedMat33 / PxAlignedTransform (AlignedQuat.h,
// AlignedMat33.h, AlignedTransform.h). The aligned variants pad to float4 so
// the host layout is 16-byte aligned.

struct PxgAlignedQuat { float4 q; };
struct PxgAlignedMat33 { float4 column0; float4 column1; float4 column2; };
struct PxgAlignedTransform { PxgAlignedQuat q; float4 p; };

PxgAlignedQuat pxgAlignedQuat(float x, float y, float z, float w)
{
    PxgAlignedQuat r;
    r.q = float4(x, y, z, w);
    return r;
}

PxgAlignedQuat pxgAlignedQuatIdentity() { return pxgAlignedQuat(0.0f, 0.0f, 0.0f, 1.0f); }

float pxgAlignedQuatMagnitudeSquared(PxgAlignedQuat a) { return dot(a.q, a.q); }

PxgAlignedQuat pxgAlignedQuatGetNormalized(PxgAlignedQuat a)
{
    const float s = 1.0f / sqrt(pxgAlignedQuatMagnitudeSquared(a));
    return pxgAlignedQuat(a.q.x * s, a.q.y * s, a.q.z * s, a.q.w * s);
}

PxgAlignedQuat pxgAlignedQuatGetConjugate(PxgAlignedQuat a)
{
    return pxgAlignedQuat(-a.q.x, -a.q.y, -a.q.z, a.q.w);
}

PxgAlignedQuat pxgAlignedQuatMultiply(PxgAlignedQuat a, PxgAlignedQuat b)
{
    return pxgAlignedQuat(
        a.q.w * b.q.x + b.q.w * a.q.x + a.q.y * b.q.z - b.q.y * a.q.z,
        a.q.w * b.q.y + b.q.w * a.q.y + a.q.z * b.q.x - b.q.z * a.q.x,
        a.q.w * b.q.z + b.q.w * a.q.z + a.q.x * b.q.y - b.q.x * a.q.y,
        a.q.w * b.q.w - a.q.x * b.q.x - a.q.y * b.q.y - a.q.z * b.q.z);
}

PxgAlignedQuat pxgAlignedQuatAdd(PxgAlignedQuat a, PxgAlignedQuat b)
{
    return pxgAlignedQuat(a.q.x + b.q.x, a.q.y + b.q.y, a.q.z + b.q.z, a.q.w + b.q.w);
}

PxgVec3 pxgAlignedQuatRotate(PxgAlignedQuat a, PxgVec3 v)
{
    return pxgQuatRotate(pxgQuat(a.q.x, a.q.y, a.q.z, a.q.w), v);
}

PxgVec3 pxgAlignedQuatRotateInv(PxgAlignedQuat a, PxgVec3 v)
{
    return pxgQuatRotateInv(pxgQuat(a.q.x, a.q.y, a.q.z, a.q.w), v);
}

float4 pxgAlignedQuatRotate4(PxgAlignedQuat a, float4 v)
{
    const PxgVec3 r = pxgAlignedQuatRotate(a, pxgVec3(v.x, v.y, v.z));
    return float4(r.x, r.y, r.z, 0.0f);
}

float4 pxgAlignedQuatRotateInv4(PxgAlignedQuat a, float4 v)
{
    const PxgVec3 r = pxgAlignedQuatRotateInv(a, pxgVec3(v.x, v.y, v.z));
    return float4(r.x, r.y, r.z, 0.0f);
}

PxgMat33 pxgMat33Zero()
{
    return pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());
}

// PxQuat::getNormalized()
PxgQuat pxgQuatGetNormalized(PxgQuat q)
{
    const float s = 1.0f / sqrt(pxgQuatMagnitudeSquared(q));
    return pxgQuat(q.x * s, q.y * s, q.z * s, q.w * s);
}

// PxMat33::operator()(row, col) element access (column-major storage).
float pxgMat33At(PxgMat33 m, uint row, uint col)
{
    const PxgVec3 c = col == 0u ? m.column0 : (col == 1u ? m.column1 : m.column2);
    return pxgGet(c, row);
}

void pxgMat33Set(inout PxgMat33 m, uint row, uint col, float v)
{
    if (col == 0u) pxgSet(m.column0, row, v);
    else if (col == 1u) pxgSet(m.column1, row, v);
    else pxgSet(m.column2, row, v);
}

PxgAlignedMat33 pxgAlignedMat33Identity()
{
    PxgAlignedMat33 m;
    m.column0 = float4(1.0f, 0.0f, 0.0f, 0.0f);
    m.column1 = float4(0.0f, 1.0f, 0.0f, 0.0f);
    m.column2 = float4(0.0f, 0.0f, 1.0f, 0.0f);
    return m;
}

PxgVec3 pxgAlignedMat33Transform(PxgAlignedMat33 m, PxgVec3 v)
{
    return pxgVec3(
        m.column0.x * v.x + m.column1.x * v.y + m.column2.x * v.z,
        m.column0.y * v.x + m.column1.y * v.y + m.column2.y * v.z,
        m.column0.z * v.x + m.column1.z * v.y + m.column2.z * v.z);
}

// PxAlignedTransform.transform(PxVec3) / rotate(PxVec3)
PxgVec3 pxgAlignedTransformTransform(PxgAlignedTransform t, PxgVec3 v)
{
    return pxgAlignedQuatRotate(t.q, v) + pxgVec3(t.p.x, t.p.y, t.p.z);
}

PxgVec3 pxgAlignedTransformRotate(PxgAlignedTransform t, PxgVec3 v)
{
    return pxgAlignedQuatRotate(t.q, v);
}

PxgVec3 pxgAlignedTransformRotateInv(PxgAlignedTransform t, PxgVec3 v)
{
    return pxgAlignedQuatRotateInv(t.q, v);
}

// PxAlignedTransform(float4 position, PxAlignedQuat orientation)
PxgAlignedTransform pxgAlignedTransform(float4 p, PxgAlignedQuat q)
{
    PxgAlignedTransform t;
    t.q = q;
    t.p = p;
    return t;
}

// PxAlignedTransform(PxReal x, PxReal y, PxReal z) -> identity rotation.
PxgAlignedTransform pxgAlignedTransformTranslation(float x, float y, float z)
{
    return pxgAlignedTransform(float4(x, y, z, 0.0f), pxgAlignedQuatIdentity());
}

// PxAlignedTransform(const PxTransform& x)
PxgAlignedTransform pxgAlignedTransformFromTransform(PxgTransform x)
{
    return pxgAlignedTransform(float4(x.p.x, x.p.y, x.p.z, 0.0f), pxgAlignedQuat(x.q.x, x.q.y, x.q.z, x.q.w));
}

PxgTransform pxgAlignedTransformGetTransform(PxgAlignedTransform t)
{
    PxgTransform r;
    r.q = pxgQuat(t.q.q.x, t.q.q.y, t.q.q.z, t.q.q.w);
    r.p = pxgVec3(t.p.x, t.p.y, t.p.z);
    return r;
}

PxgAlignedTransform pxgAlignedTransformGetNormalized(PxgAlignedTransform t)
{
    return pxgAlignedTransform(t.p, pxgAlignedQuatGetNormalized(t.q));
}

// PxAlignedTransform::transform(const PxAlignedTransform& src)
PxgAlignedTransform pxgAlignedTransformCompose(PxgAlignedTransform t, PxgAlignedTransform src)
{
    const PxgVec3 p = pxgAlignedQuatRotate(t.q, pxgVec3(src.p.x, src.p.y, src.p.z)) + pxgVec3(t.p.x, t.p.y, t.p.z);
    return pxgAlignedTransform(float4(p.x, p.y, p.z, 0.0f), pxgAlignedQuatMultiply(t.q, src.q));
}

// PxAlignedMat33(const PxAlignedQuat& q)
PxgAlignedMat33 pxgAlignedMat33FromQuat(PxgAlignedQuat aq)
{
    const float x = aq.q.x, y = aq.q.y, z = aq.q.z, w = aq.q.w;
    const float x2 = x + x, y2 = y + y, z2 = z + z;
    const float xx = x2 * x, yy = y2 * y, zz = z2 * z;
    const float xy = x2 * y, xz = x2 * z, xw = x2 * w;
    const float yz = y2 * z, yw = y2 * w, zw = z2 * w;
    PxgAlignedMat33 m;
    m.column0 = float4(1.0f - yy - zz, xy + zw, xz - yw, 0.0f);
    m.column1 = float4(xy - zw, 1.0f - xx - zz, yz + xw, 0.0f);
    m.column2 = float4(xz + yw, yz - xw, 1.0f - xx - yy, 0.0f);
    return m;
}

// ---------------------------------------------------------------------------
// PxNodeIndex (PxNodeIndex.h): union { struct { PxU32 mID; PxU32 mLinkID; }; PxU64 mInd; }

struct PxgNodeIndex { uint64_t mInd; };

static const uint PXG_INVALID_NODE = 0xFFFFFFFFu;

uint pxgNodeIndexId(PxgNodeIndex n) { return uint(n.mInd & 0xFFFFFFFFull); }
uint pxgNodeIndexLinkData(PxgNodeIndex n) { return uint(n.mInd >> 32); }
uint pxgNodeIndexArticulationLinkId(PxgNodeIndex n) { return uint(n.mInd >> 32) >> 1; }
uint pxgNodeIndexIsArticulation(PxgNodeIndex n) { return uint(n.mInd >> 32) & 1u; }
bool pxgNodeIndexIsStaticBody(PxgNodeIndex n) { return uint(n.mInd & 0xFFFFFFFFull) == PXG_INVALID_NODE; }
bool pxgNodeIndexIsValid(PxgNodeIndex n) { return uint(n.mInd & 0xFFFFFFFFull) != PXG_INVALID_NODE; }

PxgNodeIndex pxgNodeIndexMake(uint index, uint articLinkId)
{
    PxgNodeIndex n;
    n.mInd = uint64_t(index) | (uint64_t((articLinkId << 1) | 1u) << 32);
    return n;
}

PxgNodeIndex pxgNodeIndexMakeId(uint index)
{
    PxgNodeIndex n;
    n.mInd = uint64_t(index);
    return n;
}

bool pxgNodeIndexLess(PxgNodeIndex a, PxgNodeIndex b) { return a.mInd < b.mInd; }
bool pxgNodeIndexLessEqual(PxgNodeIndex a, PxgNodeIndex b) { return a.mInd <= b.mInd; }
bool pxgNodeIndexEqual(PxgNodeIndex a, PxgNodeIndex b) { return a.mInd == b.mInd; }

#if PXG_WGSL
// WGSL has no 64-bit integers, so the 8-byte union is carried as two 32-bit
// words in the same little-endian order the host writes.
struct PxgNodeIndexWgsl { uint lo; uint hi; };

uint pxgNodeIndexIdWgsl(PxgNodeIndexWgsl n) { return n.lo; }
uint pxgNodeIndexLinkDataWgsl(PxgNodeIndexWgsl n) { return n.hi; }
uint pxgNodeIndexArticulationLinkIdWgsl(PxgNodeIndexWgsl n) { return n.hi >> 1; }
uint pxgNodeIndexIsArticulationWgsl(PxgNodeIndexWgsl n) { return n.hi & 1u; }
bool pxgNodeIndexIsStaticBodyWgsl(PxgNodeIndexWgsl n) { return n.lo == PXG_INVALID_NODE; }
bool pxgNodeIndexIsValidWgsl(PxgNodeIndexWgsl n) { return n.lo != PXG_INVALID_NODE; }

PxgNodeIndexWgsl pxgNodeIndexMakeWgsl(uint index, uint articLinkId)
{
    PxgNodeIndexWgsl n;
    n.lo = index;
    n.hi = (articLinkId << 1) | 1u;
    return n;
}

PxgNodeIndexWgsl pxgNodeIndexMakeIdWgsl(uint index)
{
    PxgNodeIndexWgsl n;
    n.lo = index;
    n.hi = 0u;
    return n;
}

bool pxgNodeIndexLessWgsl(PxgNodeIndexWgsl a, PxgNodeIndexWgsl b)
{
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
}
bool pxgNodeIndexLessEqualWgsl(PxgNodeIndexWgsl a, PxgNodeIndexWgsl b)
{
    return a.hi < b.hi || (a.hi == b.hi && a.lo <= b.lo);
}
bool pxgNodeIndexEqualWgsl(PxgNodeIndexWgsl a, PxgNodeIndexWgsl b) { return a.lo == b.lo && a.hi == b.hi; }
#endif

// ---------------------------------------------------------------------------
// PxsRigidBodyFlag / PxRigidBodyFlag / PxRigidDynamicLockFlag values used by
// the solver kernels (PxsRigidBody.h, PxRigidBody.h, PxRigidDynamic.h).

static const uint PXG_RB_eFROZEN = 1u << 0;
static const uint PXG_RB_eFREEZE_THIS_FRAME = 1u << 1;
static const uint PXG_RB_eUNFREEZE_THIS_FRAME = 1u << 2;
static const uint PXG_RB_eACTIVATE_THIS_FRAME = 1u << 3;
static const uint PXG_RB_eDEACTIVATE_THIS_FRAME = 1u << 4;
static const uint PXG_RB_eSPECULATIVE_CCD_GPU = 1u << 6;
static const uint PXG_RB_eENABLE_GYROSCOPIC_GPU = 1u << 7;
static const uint PXG_RB_eRETAIN_ACCELERATION_GPU = 1u << 8;
static const uint PXG_RB_eFIRST_BODY_COPY_GPU = 1u << 9;
static const uint PXG_RB_eVELOCITY_COPY_GPU = 1u << 10;
static const uint PXG_RB_eFREE_FLAG_1 = 1u << 11;
static const uint PXG_RB_eFREE_FLAG_2 = 1u << 12;
static const uint PXG_RB_eFREE_FLAG_3 = 1u << 13;
static const uint PXG_RB_eFREE_FLAG_4 = 1u << 14;
static const uint PXG_RB_eFREE_FLAG_5 = 1u << 15;
static const uint PXG_RB_eGPU_FLAGS = PXG_RB_eSPECULATIVE_CCD_GPU | PXG_RB_eENABLE_GYROSCOPIC_GPU |
    PXG_RB_eRETAIN_ACCELERATION_GPU | PXG_RB_eFIRST_BODY_COPY_GPU | PXG_RB_eVELOCITY_COPY_GPU;
static const uint PXG_RB_eFREE_FLAGS = PXG_RB_eFREE_FLAG_1 | PXG_RB_eFREE_FLAG_2 | PXG_RB_eFREE_FLAG_3 |
    PXG_RB_eFREE_FLAG_4 | PXG_RB_eFREE_FLAG_5;

static const uint PXG_PRB_eENABLE_SPECULATIVE_CCD = 1u << 4;
static const uint PXG_PRB_eENABLE_GYROSCOPIC_FORCES = 1u << 10;

static const uint PXG_LOCK_LINEAR_X = 1u << 0;
static const uint PXG_LOCK_LINEAR_Y = 1u << 1;
static const uint PXG_LOCK_LINEAR_Z = 1u << 2;
static const uint PXG_LOCK_ANGULAR_X = 1u << 3;
static const uint PXG_LOCK_ANGULAR_Y = 1u << 4;
static const uint PXG_LOCK_ANGULAR_Z = 1u << 5;

// DySleepingConfigulation.h
static const float PXD_FREEZE_INTERVAL = 1.5f;
static const float PXD_FREE_EXIT_THRESHOLD = 4.f;
static const float PXD_FREEZE_TOLERANCE = 0.25f;
static const float PXD_SLEEP_DAMPING = 0.5f;
static const float PXD_ACCEL_LOSS = 0.9f;
static const float PXD_FREEZE_SCALE = 0.1f;

// PxMaxReal / PX_MAX_REAL
static const float PXG_MAX_REAL = 3.40282346638528859811704183484516925e+38f;

// PxgKernelBlockDim / PxgKernelGridDim (PxgSolverKernelIndices.h)
static const uint PXG_PRE_INTEGRATION_BLOCK_DIM = 128u;
static const uint PXG_RADIXSORT_BLOCK_DIM = 256u;
static const uint PXG_RADIXSORT_GRID_DIM = 32u;
static const uint PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM = 32u;
static const uint PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_BLOCK_DIM = 256u;
static const uint PXG_OUTPUT_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM = 32u;
static const uint PXG_COMPUTE_EXCEEDEDFORCE_GRID_DIM = 32u;
static const uint PXG_COMPUTE_EXCEEDEDFORCE_BLOCK_DIM = 256u;
static const uint PXG_OUTPUT_EXCEEDEDFORCE_GRID_DIM = 32u;
static const uint PXG_OUTPUT_EXCEEDEDFORCE_BLOCK_DIM = 256u;
static const uint PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM = 32u;
static const uint PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM = 256u;
static const uint PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM = 32u;
static const uint PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM = 256u;

// ---------------------------------------------------------------------------
// Small math helpers that mirror PhysX's intrinsics namespace.

// intrinsics::fsel(a, b, c) == (a >= 0.0f) ? b : c
float pxgFsel(float a, float b, float c) { return (a >= 0.0f) ? b : c; }

float pxgMin(float a, float b) { return min(a, b); }
float pxgMax(float a, float b) { return max(a, b); }
float pxgClamp(float v, float lo, float hi) { return min(max(v, lo), hi); }
uint pxgMinU(uint a, uint b) { return min(a, b); }
uint pxgMaxU(uint a, uint b) { return max(a, b); }

// PxOrder: sorts the two indices.
void pxgOrder(inout uint x, inout uint y)
{
    const uint lo = min(x, y);
    const uint hi = max(x, y);
    x = lo;
    y = hi;
}

// PxIdentity / PxZero markers.
PxgTransform pxgTransformIdentity()
{
    PxgTransform t;
    t.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    t.p = pxgVec3Zero();
    return t;
}

// ---------------------------------------------------------------------------
// Opaque device types. Only ever used through pointers by the migrated
// kernels, so an empty payload is enough to keep the ABI honest (a pointer is
// 8 bytes on every supported target).

struct PxgBlockFrictionPatch { uint dummy; };
struct PxgFrictionPatch { uint dummy; };
struct PxgArticulation { uint dummy; };
// PxgIslandContext.h
struct PxgBiasCoefficientCollection
{
    float rigidContact;
    float joint;
    float articulation;
    float particlesAndDeformables;
    float femClothParticle;
    float deformableRigidAttachment;
};

struct PxgIslandContext
{
    uint mBodyStartIndex;
    uint mBodyCount;

    uint mArticulationCount;

    uint mDescStartIndex;
    uint mDescCount;

    int mNumPositionIterations;
    int mNumVelocityIterations;

    uint mStartPartitionIndex;
    uint mNumPartitions;

    uint mBatchStartIndex;
    uint mBatchCount;

    uint mArtiBatchStartIndex;
    uint mArtiBatchCount;
    uint mStaticArtiBatchCount;
    uint mSelfArtiBatchCount;

    uint mStaticRigidBatchCount;

    PxgBiasCoefficientCollection mBiasCoefficients;
};
struct PxgBlockConstraintBatch { uint dummy; };
struct PxgBlockSolverConstraint1DHeader { uint dummy; };
struct PxgBlockSolverConstraint1DCon { uint dummy; };
struct PxgBlockSolverConstraint1DMod { uint dummy; };
struct PxgBlockSolverContactHeader { uint dummy; };
struct PxgBlockSolverFrictionHeader { uint dummy; };
struct PxgBlockSolverContactPoint { uint dummy; };
struct PxgBlockSolverContactFriction { uint dummy; };
struct PxgSolverContactHeader { uint dummy; };
struct PxgSolverFrictionHeader { uint dummy; };
struct PxgSolverContactPointExt { uint dummy; };
struct PxgSolverContactFrictionExt { uint dummy; };
struct PxgArticulationBlockResponse { uint dummy; };
struct PxgConstraintWriteback { uint dummy; };
struct PxgSolverReferences { uint mRemappedBodyIndex; };
struct PxsContactManagerOutput { uint dummy; };
struct PxgUnAlignedSpatialVector { PxgVec3 top; PxgVec3 bottom; };
struct PxgShapeInteraction { uint dummy; };

// ---------------------------------------------------------------------------
// PxgSolverBody.h

// PxTransform + PxMat33: 28 + 36 bytes, 4-byte aligned.
struct PxgSolverTxIData
{
    PxgTransform deltaBody2World;
    PxgMat33 sqrtInvInertia;
};

struct PxgSolverBodyPrepData
{
    float4 initialAngVelXYZ_penBiasClamp;
    float4 initialLinVelXYZ_invMassW;
    PxgAlignedTransform body2World;
};

struct PxgSolverBodyData
{
    float4 initialAngVelXYZ_penBiasClamp;
    float4 initialLinVelXYZ_invMassW;
    PxgAlignedTransform body2World;
    PxgNodeIndex islandNodeIndex;
    float reportThreshold;
    float maxImpulse;
    uint flags;
    float offsetSlop;
    // PX_ALIGN(16) on PxAlignedTransform rounds the host struct up to 96 bytes.
    float pad[2];
};

struct PxgSolverBodySleepData
{
    float wakeCounter;
    uint internalFlags;
};

// PxgBodySim.h
struct PxgBodySim
{
    float4 linearVelocityXYZ_inverseMassW;
    float4 angularVelocityXYZ_maxPenBiasW;
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
    float4 inverseInertiaXYZ_contactReportThresholdW;
    float4 sleepLinVelAccXYZ_freezeCountW;
    float4 sleepAngVelAccXYZ_accelScaleW;
    float4 freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    PxgAlignedTransform body2World;
    PxgAlignedTransform body2Actor_maxImpulseW;
    uint articulationRemapId;
    uint internalFlags;
    uint16_t lockFlags;
    uint16_t disableGravity;
    float offsetSlop;
    float4 externalLinearAcceleration;
    float4 externalAngularAcceleration;
};

struct PxgBodySimVelocities
{
    float4 linearVelocity;
    float4 angularVelocity;
};

// ---------------------------------------------------------------------------
// PxgRadixSortDesc.h

struct PxgRadixSortDesc
{
    uint* inputKeys;
    uint* inputRanks;
    uint* outputKeys;
    uint* outputRanks;
    uint* radixBlockCounts;
    uint count;
};

struct PxgRadixSortBlockDesc
{
    uint* inputKeys;
    uint* inputRanks;
    uint* outputKeys;
    uint* outputRanks;
    uint* radixBlockCounts;
    uint count;
    uint* numKeys;
};

// ---------------------------------------------------------------------------
// DyThresholdTable.h: Dy::ThresholdStreamElement (40 bytes, 8-byte aligned)

struct PxgThresholdStreamElement
{
    uint64_t shapeInteraction;
    float normalForce;
    float threshold;
    PxgNodeIndex nodeIndexA;
    PxgNodeIndex nodeIndexB;
    float accumulatedForce;
    uint pad;
};

bool pxgThresholdStreamElementLess(PxgThresholdStreamElement a, PxgThresholdStreamElement b)
{
    return (pxgNodeIndexLess(a.nodeIndexA, b.nodeIndexA)) ||
        (pxgNodeIndexEqual(a.nodeIndexA, b.nodeIndexA) && pxgNodeIndexLess(a.nodeIndexB, b.nodeIndexB));
}

bool pxgThresholdStreamElementLessEqual(PxgThresholdStreamElement a, PxgThresholdStreamElement b)
{
    return (pxgNodeIndexLess(a.nodeIndexA, b.nodeIndexA)) ||
        (pxgNodeIndexEqual(a.nodeIndexA, b.nodeIndexA) && pxgNodeIndexLessEqual(a.nodeIndexB, b.nodeIndexB));
}

bool pxgThresholdStreamElementEqual(PxgThresholdStreamElement a, PxgThresholdStreamElement b)
{
    return pxgNodeIndexEqual(a.nodeIndexA, b.nodeIndexA) && pxgNodeIndexEqual(a.nodeIndexB, b.nodeIndexB);
}

PxgThresholdStreamElement pxgMakeThresholdStreamElement(uint64_t shapeInteraction, float normalForce,
    float threshold, PxgNodeIndex nodeIndexA, PxgNodeIndex nodeIndexB, float accumulatedForce, uint pad)
{
    PxgThresholdStreamElement e;
    e.shapeInteraction = shapeInteraction;
    e.normalForce = normalForce;
    e.threshold = threshold;
    e.nodeIndexA = nodeIndexA;
    e.nodeIndexB = nodeIndexB;
    e.accumulatedForce = accumulatedForce;
    e.pad = pad;
    return e;
}

// ---------------------------------------------------------------------------
// PxgSolverCoreDesc.h

struct PxgIterativeSolveData
{
    PxgBlockConstraintBatch* blockConstraintBatch;
    PxgBlockSolverConstraint1DHeader* blockJointConstraintHeaders;
    PxgBlockSolverConstraint1DCon* blockJointConstraintRowsCon;
    PxgBlockSolverConstraint1DMod* blockJointConstraintRowsMod;

    PxgBlockSolverContactHeader* blockContactHeaders;
    PxgBlockSolverFrictionHeader* blockFrictionHeaders;
    PxgBlockSolverContactPoint* blockContactPoints;
    PxgBlockSolverContactFriction* blockFrictions;

    float4* solverBodyVelPool;
    float4* tempStaticBodyOutputPool;

    uint* solverEncodedReferenceCount;
    PxgSolverContactHeader* contactHeaders;
    PxgSolverFrictionHeader* frictionHeaders;
    PxgSolverContactPointExt* contactPoints;
    PxgSolverContactFrictionExt* frictions;

    PxgArticulationBlockResponse* artiResponse;
};

struct PxgIterativeSolveDataTGS
{
    PxgBlockConstraintBatch* blockConstraintBatch;
    PxgBlockSolverConstraint1DHeader* blockJointConstraintHeaders;
    PxgBlockSolverConstraint1DCon* blockJointConstraintRowsCon;
    PxgBlockSolverConstraint1DMod* blockJointConstraintRowsMod;

    PxgBlockSolverContactHeader* blockContactHeaders;
    PxgBlockSolverFrictionHeader* blockFrictionHeaders;
    PxgBlockSolverContactPoint* blockContactPoints;
    PxgBlockSolverContactFriction* blockFrictions;

    float4* solverBodyVelPool;
    float4* tempStaticBodyOutputs;

    uint* solverEncodedReferenceCount;
    PxgSolverContactHeader* contactHeaders;
    PxgSolverFrictionHeader* frictionHeaders;
    PxgSolverContactPointExt* contactPoints;
    PxgSolverContactFrictionExt* frictions;

    PxgArticulationBlockResponse* artiResponse;
};

struct PxgSolverSharedDescBase
{
    PxgBlockFrictionPatch* blockCurrentFrictionPatches;
    PxgBlockFrictionPatch* blockPreviousFrictionPatches;

    PxgFrictionPatch* currentFrictionPatches;
    PxgFrictionPatch* previousFrictionPatches;

    PxgBodySim* mBodySimBufferDeviceData;
    PxgArticulation* articulations;

    PxgUnAlignedSpatialVector* articulationDeferredZ;
    uint* articulationDirty;
    uint4* articulationSlabMask;
    uint deltaOutOffset;

    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;

    float lengthScale;
};

// PxgSolverSharedDesc<IterativeSolveData>
struct PxgSolverSharedDescPGS
{
    PxgBlockFrictionPatch* blockCurrentFrictionPatches;
    PxgBlockFrictionPatch* blockPreviousFrictionPatches;

    PxgFrictionPatch* currentFrictionPatches;
    PxgFrictionPatch* previousFrictionPatches;

    PxgBodySim* mBodySimBufferDeviceData;
    PxgArticulation* articulations;

    PxgUnAlignedSpatialVector* articulationDeferredZ;
    uint* articulationDirty;
    uint4* articulationSlabMask;
    uint deltaOutOffset;

    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;

    float lengthScale;

    PxgIterativeSolveData iterativeData;
};

// PxgSolverSharedDesc<IterativeSolveDataTGS>
struct PxgSolverSharedDescTGS
{
    PxgBlockFrictionPatch* blockCurrentFrictionPatches;
    PxgBlockFrictionPatch* blockPreviousFrictionPatches;

    PxgFrictionPatch* currentFrictionPatches;
    PxgFrictionPatch* previousFrictionPatches;

    PxgBodySim* mBodySimBufferDeviceData;
    PxgArticulation* articulations;

    PxgUnAlignedSpatialVector* articulationDeferredZ;
    uint* articulationDirty;
    uint4* articulationSlabMask;
    uint deltaOutOffset;

    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;

    float lengthScale;

    PxgIterativeSolveDataTGS iterativeData;
};

struct PxgSolverCoreDesc
{
    float4* outSolverVelocity;
    PxgAlignedTransform* outBody2World;
    PxgSolverBodyData* solverBodyDataPool;
    PxgSolverTxIData* solverBodyTxIDataPool;
    PxgSolverBodySleepData* solverBodySleepDataPool;

    float4* outArtiVelocity;

    PxgIslandContext* islandContextPool;
    float4* motionVelocityArray;
    uint* constraintsPerPartition;
    uint* artiConstraintsPerPartition;
    PxgThresholdStreamElement* thresholdStream;
    PxgThresholdStreamElement* tmpThresholdStream;
    PxgThresholdStreamElement* exceededForceElements;
    PxgThresholdStreamElement* prevExceededForceElements;
    PxgThresholdStreamElement* forceChangeThresholdElements;
    float* thresholdStreamAccumulatedForce;
    float* thresholdStreamAccumulatedForceBetweenBlocks;
    uint* thresholdStreamWriteIndex;
    uint* thresholdStreamWriteIndexBetweenBlocks;
    uint8_t* thresholdStreamWriteable;
    float* accumulatedForceObjectPairs;

    PxgConstraintWriteback* constraintWriteBack;
    float* forceBuffer;
    PxgFrictionPatch* frictionPatches;

    uint* mRigidStaticContactCounts;
    uint* mRigidStaticContactStartIndices;

    uint* mRigidStaticJointCounts;
    uint* mRigidStaticJointStartIndices;

    PxgSolverReferences* solverBodyReferences;
    PxsContactManagerOutput* contactManagerOutputBase;
    PxgBodySim* mBodySimBufferDeviceData;
    PxgBodySimVelocities* mBodySimPrevVelocitiesBufferDeviceData;

    uint numIslands;
    uint numBatches;
    uint numArticBatches;
    uint numSolverBodies;
    uint numSlabs;
    uint accumulatedBodyDeltaVOffset;

    int sharedThresholdStreamIndex;

    uint8_t enableStabilization;

    uint nbExceededThresholdElements;
    uint nbPrevExceededThresholdElements;
    uint nbForceChangeElements;

    uint maxLinksPerArticulation;
};

// ---------------------------------------------------------------------------
// WebGPU (WGSL) descriptor mirrors.
//
// WGSL has no pointers and no 64-bit integers, so the host writes these layouts
// instead of the packed ones. Field order matches the packed structs above;
// every pointer becomes a 32-bit arena byte offset. A kernel opts in by taking
// `uint` offsets and calling the matching `pxgArenaLd*Wgsl` loader, so unported
// kernels keep the pointer ABI and fail on their own without cascading.
#if PXG_WGSL
// PxgBodySim (224 bytes, matches x64 host ABI; lockFlags/disableGravity are 2B @184/@186).
struct PxgBodySimWgsl
{
    float4 linearVelocityXYZ_inverseMassW;
    float4 angularVelocityXYZ_maxPenBiasW;
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
    float4 inverseInertiaXYZ_contactReportThresholdW;
    float4 sleepLinVelAccXYZ_freezeCountW;
    float4 sleepAngVelAccXYZ_accelScaleW;
    float4 freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    PxgAlignedTransform body2World;
    PxgAlignedTransform body2Actor_maxImpulseW;
    uint articulationRemapId;
    uint internalFlags;
    uint lockFlags;
    uint disableGravity;
    float offsetSlop;
    float4 externalLinearAcceleration;
    float4 externalAngularAcceleration;
};

PxgBodySimWgsl pxgArenaLdBodySimWgsl(uint w)
{
    PxgBodySimWgsl d;
    d.linearVelocityXYZ_inverseMassW = pxgArenaLdFloat4(w + 0u);
    d.angularVelocityXYZ_maxPenBiasW = pxgArenaLdFloat4(w + 16u);
    d.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW = pxgArenaLdFloat4(w + 32u);
    d.inverseInertiaXYZ_contactReportThresholdW = pxgArenaLdFloat4(w + 48u);
    d.sleepLinVelAccXYZ_freezeCountW = pxgArenaLdFloat4(w + 64u);
    d.sleepAngVelAccXYZ_accelScaleW = pxgArenaLdFloat4(w + 80u);
    d.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex = pxgArenaLdFloat4(w + 96u);
    d.body2World.q.q = pxgArenaLdFloat4(w + 112u);
    d.body2World.p = pxgArenaLdFloat4(w + 128u);
    d.body2Actor_maxImpulseW.q.q = pxgArenaLdFloat4(w + 144u);
    d.body2Actor_maxImpulseW.p = pxgArenaLdFloat4(w + 160u);
    d.articulationRemapId = pxgArenaU(w + 176u);
    d.internalFlags = pxgArenaU(w + 180u);
    d.lockFlags = pxgArenaLdU16(w + 184u);
    d.disableGravity = pxgArenaLdU16(w + 186u);
    d.offsetSlop = asfloat(pxgArenaU(w + 188u));
    d.externalLinearAcceleration = pxgArenaLdFloat4(w + 192u);
    d.externalAngularAcceleration = pxgArenaLdFloat4(w + 208u);
    return d;
}

// PxgBodySim as the value type pxgIntegrateCore takes (224 bytes x64 host ABI).
PxgBodySim pxgArenaLdBodySim(uint w)
{
    PxgBodySim d;
    d.linearVelocityXYZ_inverseMassW = pxgArenaLdFloat4(w + 0u);
    d.angularVelocityXYZ_maxPenBiasW = pxgArenaLdFloat4(w + 16u);
    d.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW = pxgArenaLdFloat4(w + 32u);
    d.inverseInertiaXYZ_contactReportThresholdW = pxgArenaLdFloat4(w + 48u);
    d.sleepLinVelAccXYZ_freezeCountW = pxgArenaLdFloat4(w + 64u);
    d.sleepAngVelAccXYZ_accelScaleW = pxgArenaLdFloat4(w + 80u);
    d.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex = pxgArenaLdFloat4(w + 96u);
    d.body2World.q.q = pxgArenaLdFloat4(w + 112u);
    d.body2World.p = pxgArenaLdFloat4(w + 128u);
    d.body2Actor_maxImpulseW.q.q = pxgArenaLdFloat4(w + 144u);
    d.body2Actor_maxImpulseW.p = pxgArenaLdFloat4(w + 160u);
    d.articulationRemapId = pxgArenaU(w + 176u);
    d.internalFlags = pxgArenaU(w + 180u);
    d.lockFlags = uint16_t(pxgArenaLdU16(w + 184u));
    d.disableGravity = uint16_t(pxgArenaLdU16(w + 186u));
    d.offsetSlop = asfloat(pxgArenaU(w + 188u));
    d.externalLinearAcceleration = pxgArenaLdFloat4(w + 192u);
    d.externalAngularAcceleration = pxgArenaLdFloat4(w + 208u);
    return d;
}

void pxgArenaStBodySim(uint w, PxgBodySim d)
{
    pxgArenaStFloat4(w + 0u, d.linearVelocityXYZ_inverseMassW);
    pxgArenaStFloat4(w + 16u, d.angularVelocityXYZ_maxPenBiasW);
    pxgArenaStFloat4(w + 32u, d.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW);
    pxgArenaStFloat4(w + 48u, d.inverseInertiaXYZ_contactReportThresholdW);
    pxgArenaStFloat4(w + 64u, d.sleepLinVelAccXYZ_freezeCountW);
    pxgArenaStFloat4(w + 80u, d.sleepAngVelAccXYZ_accelScaleW);
    pxgArenaStFloat4(w + 96u, d.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex);
    pxgArenaStFloat4(w + 112u, d.body2World.q.q);
    pxgArenaStFloat4(w + 128u, d.body2World.p);
    pxgArenaStFloat4(w + 144u, d.body2Actor_maxImpulseW.q.q);
    pxgArenaStFloat4(w + 160u, d.body2Actor_maxImpulseW.p);
    pxgArenaSetU(w + 176u, d.articulationRemapId);
    pxgArenaSetU(w + 180u, d.internalFlags);
    pxgArenaSetU(w + 184u, (uint(d.lockFlags) & 0xFFFFu) | ((uint(d.disableGravity) & 0xFFFFu) << 16u));
    pxgArenaSetF(w + 188u, d.offsetSlop);
    pxgArenaStFloat4(w + 192u, d.externalLinearAcceleration);
    pxgArenaStFloat4(w + 208u, d.externalAngularAcceleration);
}

PxgSolverBodySleepData pxgArenaLdSolverBodySleepData(uint w)
{
    PxgSolverBodySleepData d;
    d.wakeCounter = asfloat(pxgArenaU(w + 0u));
    d.internalFlags = pxgArenaU(w + 4u);
    return d;
}

void pxgArenaStSolverBodySleepData(uint w, PxgSolverBodySleepData d)
{
    pxgArenaSetF(w + 0u, d.wakeCounter);
    pxgArenaSetU(w + 4u, d.internalFlags);
}

// PxgThresholdStreamElement: uint64_t splits into two 32-bit words, and the
// 8-byte PxgNodeIndex is already two words, so the 40-byte layout is unchanged.
struct PxgThresholdStreamElementWgsl
{
    uint shapeInteractionLo;
    uint shapeInteractionHi;
    float normalForce;
    float threshold;
    PxgNodeIndexWgsl nodeIndexA;
    PxgNodeIndexWgsl nodeIndexB;
    float accumulatedForce;
    uint pad;
};

PxgThresholdStreamElementWgsl pxgArenaLdThresholdStreamElementWgsl(uint w)
{
    PxgThresholdStreamElementWgsl e;
    e.shapeInteractionLo = pxgArenaU(w + 0u);
    e.shapeInteractionHi = pxgArenaU(w + 4u);
    e.normalForce = asfloat(pxgArenaU(w + 8u));
    e.threshold = asfloat(pxgArenaU(w + 12u));
    e.nodeIndexA.lo = pxgArenaU(w + 16u);
    e.nodeIndexA.hi = pxgArenaU(w + 20u);
    e.nodeIndexB.lo = pxgArenaU(w + 24u);
    e.nodeIndexB.hi = pxgArenaU(w + 28u);
    e.accumulatedForce = asfloat(pxgArenaU(w + 32u));
    e.pad = pxgArenaU(w + 36u);
    return e;
}
bool pxgThresholdStreamElementLessEqualWgsl(PxgThresholdStreamElementWgsl a, PxgThresholdStreamElementWgsl b)
{
    return (pxgNodeIndexLessWgsl(a.nodeIndexA, b.nodeIndexA)) ||
        (pxgNodeIndexEqualWgsl(a.nodeIndexA, b.nodeIndexA) && pxgNodeIndexLessEqualWgsl(a.nodeIndexB, b.nodeIndexB));
}

bool pxgThresholdStreamElementEqualWgsl(PxgThresholdStreamElementWgsl a, PxgThresholdStreamElementWgsl b)
{
    return pxgNodeIndexEqualWgsl(a.nodeIndexA, b.nodeIndexA) && pxgNodeIndexEqualWgsl(a.nodeIndexB, b.nodeIndexB);
}

// binarySearch<Dy::ThresholdStreamElement> over arena offsets.
uint pxgBinarySearchThresholdWgsl(uint data, uint numElements, PxgThresholdStreamElementWgsl value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const PxgThresholdStreamElementWgsl element = pxgArenaLdThresholdStreamElementWgsl(data + pos * 40u);

        if (pxgThresholdStreamElementLessEqualWgsl(element, value))
        {
            left = pos + 1u;
        }
        else
        {
            right = pos;
        }
    }

    return left != 0u ? left - 1u : 0u;
}

void pxgArenaStThresholdStreamElementWgsl(uint w, PxgThresholdStreamElementWgsl e)
{
    pxgArenaSetU(w + 0u, e.shapeInteractionLo);
    pxgArenaSetU(w + 4u, e.shapeInteractionHi);
    pxgArenaSetU(w + 8u, asuint(e.normalForce));
    pxgArenaSetU(w + 12u, asuint(e.threshold));
    pxgArenaSetU(w + 16u, e.nodeIndexA.lo);
    pxgArenaSetU(w + 20u, e.nodeIndexA.hi);
    pxgArenaSetU(w + 24u, e.nodeIndexB.lo);
    pxgArenaSetU(w + 28u, e.nodeIndexB.hi);
    pxgArenaSetU(w + 32u, asuint(e.accumulatedForce));
    pxgArenaSetU(w + 36u, e.pad);
}

// PxgSolverBodyData: 96 bytes on both sides; only PxgNodeIndex needs a mirror.
struct PxgSolverBodyDataWgsl
{
    float4 initialAngVelXYZ_penBiasClamp;
    float4 initialLinVelXYZ_invMassW;
    PxgAlignedTransform body2World;
    PxgNodeIndexWgsl islandNodeIndex;
    float reportThreshold;
    float maxImpulse;
    uint flags;
    float offsetSlop;
    float pad[2];
};

PxgSolverBodyDataWgsl pxgArenaLdSolverBodyDataWgsl(uint w)
{
    PxgSolverBodyDataWgsl d;
    d.initialAngVelXYZ_penBiasClamp = pxgArenaLdFloat4(w + 0u);
    d.initialLinVelXYZ_invMassW = pxgArenaLdFloat4(w + 16u);
    d.body2World.q.q = pxgArenaLdFloat4(w + 32u);
    d.body2World.p = pxgArenaLdFloat4(w + 48u);
    d.islandNodeIndex.lo = pxgArenaU(w + 64u);
    d.islandNodeIndex.hi = pxgArenaU(w + 68u);
    d.reportThreshold = asfloat(pxgArenaU(w + 72u));
    d.maxImpulse = asfloat(pxgArenaU(w + 76u));
    d.flags = pxgArenaU(w + 80u);
    d.offsetSlop = asfloat(pxgArenaU(w + 84u));
    d.pad[0] = asfloat(pxgArenaU(w + 88u));
    d.pad[1] = asfloat(pxgArenaU(w + 92u));
    return d;
}
void pxgArenaStSolverBodyDataWgsl(uint w, PxgSolverBodyDataWgsl d)
{
    pxgArenaStFloat4(w + 0u, d.initialAngVelXYZ_penBiasClamp);
    pxgArenaStFloat4(w + 16u, d.initialLinVelXYZ_invMassW);
    pxgArenaStFloat4(w + 32u, d.body2World.q.q);
    pxgArenaStFloat4(w + 48u, d.body2World.p);
    pxgArenaSetU(w + 64u, d.islandNodeIndex.lo);
    pxgArenaSetU(w + 68u, d.islandNodeIndex.hi);
    pxgArenaSetU(w + 72u, asuint(d.reportThreshold));
    pxgArenaSetU(w + 76u, asuint(d.maxImpulse));
    pxgArenaSetU(w + 80u, d.flags);
    pxgArenaSetU(w + 84u, asuint(d.offsetSlop));
    pxgArenaSetU(w + 88u, asuint(d.pad[0]));
    pxgArenaSetU(w + 92u, asuint(d.pad[1]));
}

struct PxgRadixSortDescWgsl
{
    uint inputKeys;
    uint inputRanks;
    uint outputKeys;
    uint outputRanks;
    uint radixBlockCounts;
    uint count;
};

struct PxgRadixSortBlockDescWgsl
{
    uint inputKeys;
    uint inputRanks;
    uint outputKeys;
    uint outputRanks;
    uint radixBlockCounts;
    uint count;
    uint numKeys;
};

struct PxgIterativeSolveDataWgsl
{
    uint blockConstraintBatch;
    uint blockJointConstraintHeaders;
    uint blockJointConstraintRowsCon;
    uint blockJointConstraintRowsMod;

    uint blockContactHeaders;
    uint blockFrictionHeaders;
    uint blockContactPoints;
    uint blockFrictions;

    uint solverBodyVelPool;
    uint tempStaticBodyOutputPool;

    uint solverEncodedReferenceCount;
    uint contactHeaders;
    uint frictionHeaders;
    uint contactPoints;
    uint frictions;

    uint artiResponse;
};

struct PxgIterativeSolveDataTGSWgsl
{
    uint blockConstraintBatch;
    uint blockJointConstraintHeaders;
    uint blockJointConstraintRowsCon;
    uint blockJointConstraintRowsMod;

    uint blockContactHeaders;
    uint blockFrictionHeaders;
    uint blockContactPoints;
    uint blockFrictions;

    uint solverBodyVelPool;
    uint tempStaticBodyOutputs;

    uint solverEncodedReferenceCount;
    uint contactHeaders;
    uint frictionHeaders;
    uint contactPoints;
    uint frictions;

    uint artiResponse;
};

struct PxgSolverSharedDescBaseWgsl
{
    uint blockCurrentFrictionPatches;
    uint blockPreviousFrictionPatches;

    uint currentFrictionPatches;
    uint previousFrictionPatches;

    uint mBodySimBufferDeviceData;
    uint articulations;

    uint articulationDeferredZ;
    uint articulationDirty;
    uint articulationSlabMask;
    uint deltaOutOffset;

    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;

    float lengthScale;
};

struct PxgSolverSharedDescPGSWgsl
{
    PxgSolverSharedDescBaseWgsl base;
    PxgIterativeSolveDataWgsl iterativeData;
};

struct PxgSolverSharedDescTGSWgsl
{
    PxgSolverSharedDescBaseWgsl base;
    PxgIterativeSolveDataTGSWgsl iterativeData;
};

struct PxgSolverCoreDescWgsl
{
    uint outSolverVelocity;
    uint outBody2World;
    uint solverBodyDataPool;
    uint solverBodyTxIDataPool;
    uint solverBodySleepDataPool;

    uint outArtiVelocity;

    uint islandContextPool;
    uint motionVelocityArray;
    uint constraintsPerPartition;
    uint artiConstraintsPerPartition;
    uint thresholdStream;
    uint tmpThresholdStream;
    uint exceededForceElements;
    uint prevExceededForceElements;
    uint forceChangeThresholdElements;
    uint thresholdStreamAccumulatedForce;
    uint thresholdStreamAccumulatedForceBetweenBlocks;
    uint thresholdStreamWriteIndex;
    uint thresholdStreamWriteIndexBetweenBlocks;
    uint thresholdStreamWriteable;
    uint accumulatedForceObjectPairs;

    uint constraintWriteBack;
    uint forceBuffer;
    uint frictionPatches;

    uint mRigidStaticContactCounts;
    uint mRigidStaticContactStartIndices;

    uint mRigidStaticJointCounts;
    uint mRigidStaticJointStartIndices;

    uint solverBodyReferences;
    uint contactManagerOutputBase;
    uint mBodySimBufferDeviceData;
    uint mBodySimPrevVelocitiesBufferDeviceData;

    uint numIslands;
    uint numBatches;
    uint numArticBatches;
    uint numSolverBodies;
    uint numSlabs;
    uint accumulatedBodyDeltaVOffset;

    int sharedThresholdStreamIndex;

    uint enableStabilization;

    uint nbExceededThresholdElements;
    uint nbPrevExceededThresholdElements;
    uint nbForceChangeElements;

    uint maxLinksPerArticulation;
};

PxgAlignedTransform pxgArenaLdAlignedTransform(uint w)
{
    PxgAlignedTransform t;
    t.q.q = pxgArenaLdFloat4(w + 0u);
    t.p = pxgArenaLdFloat4(w + 16u);
    return t;
}
void pxgArenaStAlignedTransform(uint w, PxgAlignedTransform t)
{
    pxgArenaStFloat4(w + 0u, t.q.q);
    pxgArenaStFloat4(w + 16u, t.p);
}

PxgSolverReferences pxgArenaLdSolverReferences(uint w)
{
    PxgSolverReferences r;
    r.mRemappedBodyIndex = pxgArenaU(w);
    return r;
}

// PxgSolverTxIData is 64 bytes of 32-bit members (PxgTransform 28 + PxgMat33 36).
PxgSolverTxIData pxgArenaLdSolverTxIData(uint w)
{
    PxgSolverTxIData d;
    d.deltaBody2World.q.x = asfloat(pxgArenaU(w + 0u));
    d.deltaBody2World.q.y = asfloat(pxgArenaU(w + 4u));
    d.deltaBody2World.q.z = asfloat(pxgArenaU(w + 8u));
    d.deltaBody2World.q.w = asfloat(pxgArenaU(w + 12u));
    d.deltaBody2World.p.x = asfloat(pxgArenaU(w + 16u));
    d.deltaBody2World.p.y = asfloat(pxgArenaU(w + 20u));
    d.deltaBody2World.p.z = asfloat(pxgArenaU(w + 24u));
    d.sqrtInvInertia.column0.x = asfloat(pxgArenaU(w + 28u));
    d.sqrtInvInertia.column0.y = asfloat(pxgArenaU(w + 32u));
    d.sqrtInvInertia.column0.z = asfloat(pxgArenaU(w + 36u));
    d.sqrtInvInertia.column1.x = asfloat(pxgArenaU(w + 40u));
    d.sqrtInvInertia.column1.y = asfloat(pxgArenaU(w + 44u));
    d.sqrtInvInertia.column1.z = asfloat(pxgArenaU(w + 48u));
    d.sqrtInvInertia.column2.x = asfloat(pxgArenaU(w + 52u));
    d.sqrtInvInertia.column2.y = asfloat(pxgArenaU(w + 56u));
    d.sqrtInvInertia.column2.z = asfloat(pxgArenaU(w + 60u));
    return d;
}
void pxgArenaStSolverTxIData(uint w, PxgSolverTxIData d)
{
    pxgArenaSetU(w + 0u, asuint(d.deltaBody2World.q.x));
    pxgArenaSetU(w + 4u, asuint(d.deltaBody2World.q.y));
    pxgArenaSetU(w + 8u, asuint(d.deltaBody2World.q.z));
    pxgArenaSetU(w + 12u, asuint(d.deltaBody2World.q.w));
    pxgArenaSetU(w + 16u, asuint(d.deltaBody2World.p.x));
    pxgArenaSetU(w + 20u, asuint(d.deltaBody2World.p.y));
    pxgArenaSetU(w + 24u, asuint(d.deltaBody2World.p.z));
    pxgArenaSetU(w + 28u, asuint(d.sqrtInvInertia.column0.x));
    pxgArenaSetU(w + 32u, asuint(d.sqrtInvInertia.column0.y));
    pxgArenaSetU(w + 36u, asuint(d.sqrtInvInertia.column0.z));
    pxgArenaSetU(w + 40u, asuint(d.sqrtInvInertia.column1.x));
    pxgArenaSetU(w + 44u, asuint(d.sqrtInvInertia.column1.y));
    pxgArenaSetU(w + 48u, asuint(d.sqrtInvInertia.column1.z));
    pxgArenaSetU(w + 52u, asuint(d.sqrtInvInertia.column2.x));
    pxgArenaSetU(w + 56u, asuint(d.sqrtInvInertia.column2.y));
    pxgArenaSetU(w + 60u, asuint(d.sqrtInvInertia.column2.z));
}

// PxgIslandContext is all 32-bit (88 bytes), so the packed struct is reused.
PxgIslandContext pxgArenaLdIslandContext(uint w)
{
    PxgIslandContext d;
    d.mBodyStartIndex = pxgArenaU(w + 0u);
    d.mBodyCount = pxgArenaU(w + 4u);
    d.mArticulationCount = pxgArenaU(w + 8u);
    d.mDescStartIndex = pxgArenaU(w + 12u);
    d.mDescCount = pxgArenaU(w + 16u);
    d.mNumPositionIterations = asint(pxgArenaU(w + 20u));
    d.mNumVelocityIterations = asint(pxgArenaU(w + 24u));
    d.mStartPartitionIndex = pxgArenaU(w + 28u);
    d.mNumPartitions = pxgArenaU(w + 32u);
    d.mBatchStartIndex = pxgArenaU(w + 36u);
    d.mBatchCount = pxgArenaU(w + 40u);
    d.mArtiBatchStartIndex = pxgArenaU(w + 44u);
    d.mArtiBatchCount = pxgArenaU(w + 48u);
    d.mStaticArtiBatchCount = pxgArenaU(w + 52u);
    d.mSelfArtiBatchCount = pxgArenaU(w + 56u);
    d.mStaticRigidBatchCount = pxgArenaU(w + 60u);
    d.mBiasCoefficients.rigidContact = asfloat(pxgArenaU(w + 64u));
    d.mBiasCoefficients.joint = asfloat(pxgArenaU(w + 68u));
    d.mBiasCoefficients.articulation = asfloat(pxgArenaU(w + 72u));
    d.mBiasCoefficients.particlesAndDeformables = asfloat(pxgArenaU(w + 76u));
    d.mBiasCoefficients.femClothParticle = asfloat(pxgArenaU(w + 80u));
    d.mBiasCoefficients.deformableRigidAttachment = asfloat(pxgArenaU(w + 84u));
    return d;
}

PxgRadixSortDescWgsl pxgArenaLdRadixSortDescWgsl(uint w)
{
    PxgRadixSortDescWgsl d;
    d.inputKeys = pxgArenaU(w + 0u);
    d.inputRanks = pxgArenaU(w + 8u);
    d.outputKeys = pxgArenaU(w + 16u);
    d.outputRanks = pxgArenaU(w + 24u);
    d.radixBlockCounts = pxgArenaU(w + 32u);
    d.count = pxgArenaU(w + 40u);
    return d;
}

PxgRadixSortBlockDescWgsl pxgArenaLdRadixSortBlockDescWgsl(uint w)
{
    PxgRadixSortBlockDescWgsl d;
    d.inputKeys = pxgArenaU(w + 0u);
    d.inputRanks = pxgArenaU(w + 8u);
    d.outputKeys = pxgArenaU(w + 16u);
    d.outputRanks = pxgArenaU(w + 24u);
    d.radixBlockCounts = pxgArenaU(w + 32u);
    d.count = pxgArenaU(w + 40u);
    d.numKeys = pxgArenaU(w + 48u);
    return d;
}

PxgIterativeSolveDataWgsl pxgArenaLdIterativeSolveDataWgsl(uint w)
{
    PxgIterativeSolveDataWgsl d;
    d.blockConstraintBatch = pxgArenaU(w + 0u);
    d.blockJointConstraintHeaders = pxgArenaU(w + 8u);
    d.blockJointConstraintRowsCon = pxgArenaU(w + 16u);
    d.blockJointConstraintRowsMod = pxgArenaU(w + 24u);
    d.blockContactHeaders = pxgArenaU(w + 32u);
    d.blockFrictionHeaders = pxgArenaU(w + 40u);
    d.blockContactPoints = pxgArenaU(w + 48u);
    d.blockFrictions = pxgArenaU(w + 56u);
    d.solverBodyVelPool = pxgArenaU(w + 64u);
    d.tempStaticBodyOutputPool = pxgArenaU(w + 72u);
    d.solverEncodedReferenceCount = pxgArenaU(w + 80u);
    d.contactHeaders = pxgArenaU(w + 88u);
    d.frictionHeaders = pxgArenaU(w + 96u);
    d.contactPoints = pxgArenaU(w + 104u);
    d.frictions = pxgArenaU(w + 112u);
    d.artiResponse = pxgArenaU(w + 120u);
    return d;
}

PxgIterativeSolveDataTGSWgsl pxgArenaLdIterativeSolveDataTGSWgsl(uint w)
{
    PxgIterativeSolveDataTGSWgsl d;
    d.blockConstraintBatch = pxgArenaU(w + 0u);
    d.blockJointConstraintHeaders = pxgArenaU(w + 8u);
    d.blockJointConstraintRowsCon = pxgArenaU(w + 16u);
    d.blockJointConstraintRowsMod = pxgArenaU(w + 24u);
    d.blockContactHeaders = pxgArenaU(w + 32u);
    d.blockFrictionHeaders = pxgArenaU(w + 40u);
    d.blockContactPoints = pxgArenaU(w + 48u);
    d.blockFrictions = pxgArenaU(w + 56u);
    d.solverBodyVelPool = pxgArenaU(w + 64u);
    d.tempStaticBodyOutputs = pxgArenaU(w + 72u);
    d.solverEncodedReferenceCount = pxgArenaU(w + 80u);
    d.contactHeaders = pxgArenaU(w + 88u);
    d.frictionHeaders = pxgArenaU(w + 96u);
    d.contactPoints = pxgArenaU(w + 104u);
    d.frictions = pxgArenaU(w + 112u);
    d.artiResponse = pxgArenaU(w + 120u);
    return d;
}

PxgSolverSharedDescBaseWgsl pxgArenaLdSolverSharedDescBaseWgsl(uint w)
{
    PxgSolverSharedDescBaseWgsl d;
    d.blockCurrentFrictionPatches = pxgArenaU(w + 0u);
    d.blockPreviousFrictionPatches = pxgArenaU(w + 8u);
    d.currentFrictionPatches = pxgArenaU(w + 16u);
    d.previousFrictionPatches = pxgArenaU(w + 24u);
    d.mBodySimBufferDeviceData = pxgArenaU(w + 32u);
    d.articulations = pxgArenaU(w + 40u);
    d.articulationDeferredZ = pxgArenaU(w + 48u);
    d.articulationDirty = pxgArenaU(w + 56u);
    d.articulationSlabMask = pxgArenaU(w + 64u);
    d.deltaOutOffset = pxgArenaU(w + 72u);
    d.dt = asfloat(pxgArenaU(w + 76u));
    d.stepDt = asfloat(pxgArenaU(w + 80u));
    d.invDtF32 = asfloat(pxgArenaU(w + 84u));
    d.stepInvDtF32 = asfloat(pxgArenaU(w + 88u));
    d.lengthScale = asfloat(pxgArenaU(w + 92u));
    return d;
}

PxgSolverSharedDescPGSWgsl pxgArenaLdSolverSharedDescPGSWgsl(uint w)
{
    PxgSolverSharedDescPGSWgsl d;
    d.base = pxgArenaLdSolverSharedDescBaseWgsl(w);
    d.iterativeData = pxgArenaLdIterativeSolveDataWgsl(w + 96u);
    return d;
}

PxgSolverSharedDescTGSWgsl pxgArenaLdSolverSharedDescTGSWgsl(uint w)
{
    PxgSolverSharedDescTGSWgsl d;
    d.base = pxgArenaLdSolverSharedDescBaseWgsl(w);
    d.iterativeData = pxgArenaLdIterativeSolveDataTGSWgsl(w + 96u);
    return d;
}

PxgSolverCoreDescWgsl pxgArenaLdSolverCoreDescWgsl(uint w)
{
    PxgSolverCoreDescWgsl d;
    d.outSolverVelocity = pxgArenaU(w + 0u);
    d.outBody2World = pxgArenaU(w + 8u);
    d.solverBodyDataPool = pxgArenaU(w + 16u);
    d.solverBodyTxIDataPool = pxgArenaU(w + 24u);
    d.solverBodySleepDataPool = pxgArenaU(w + 32u);
    d.outArtiVelocity = pxgArenaU(w + 40u);
    d.islandContextPool = pxgArenaU(w + 48u);
    d.motionVelocityArray = pxgArenaU(w + 56u);
    d.constraintsPerPartition = pxgArenaU(w + 64u);
    d.artiConstraintsPerPartition = pxgArenaU(w + 72u);
    d.thresholdStream = pxgArenaU(w + 80u);
    d.tmpThresholdStream = pxgArenaU(w + 88u);
    d.exceededForceElements = pxgArenaU(w + 96u);
    d.prevExceededForceElements = pxgArenaU(w + 104u);
    d.forceChangeThresholdElements = pxgArenaU(w + 112u);
    d.thresholdStreamAccumulatedForce = pxgArenaU(w + 120u);
    d.thresholdStreamAccumulatedForceBetweenBlocks = pxgArenaU(w + 128u);
    d.thresholdStreamWriteIndex = pxgArenaU(w + 136u);
    d.thresholdStreamWriteIndexBetweenBlocks = pxgArenaU(w + 144u);
    d.thresholdStreamWriteable = pxgArenaU(w + 152u);
    d.accumulatedForceObjectPairs = pxgArenaU(w + 160u);
    d.constraintWriteBack = pxgArenaU(w + 168u);
    d.forceBuffer = pxgArenaU(w + 176u);
    d.frictionPatches = pxgArenaU(w + 184u);
    d.mRigidStaticContactCounts = pxgArenaU(w + 192u);
    d.mRigidStaticContactStartIndices = pxgArenaU(w + 200u);
    d.mRigidStaticJointCounts = pxgArenaU(w + 208u);
    d.mRigidStaticJointStartIndices = pxgArenaU(w + 216u);
    d.solverBodyReferences = pxgArenaU(w + 224u);
    d.contactManagerOutputBase = pxgArenaU(w + 232u);
    d.mBodySimBufferDeviceData = pxgArenaU(w + 240u);
    d.mBodySimPrevVelocitiesBufferDeviceData = pxgArenaU(w + 248u);
    d.numIslands = pxgArenaU(w + 256u);
    d.numBatches = pxgArenaU(w + 260u);
    d.numArticBatches = pxgArenaU(w + 264u);
    d.numSolverBodies = pxgArenaU(w + 268u);
    d.numSlabs = pxgArenaU(w + 272u);
    d.accumulatedBodyDeltaVOffset = pxgArenaU(w + 276u);
    d.sharedThresholdStreamIndex = asint(pxgArenaU(w + 280u));
    d.enableStabilization = pxgArenaLdU8(w + 284u);
    d.nbExceededThresholdElements = pxgArenaU(w + 288u);
    d.nbPrevExceededThresholdElements = pxgArenaU(w + 292u);
    d.nbForceChangeElements = pxgArenaU(w + 296u);
    d.maxLinksPerArticulation = pxgArenaU(w + 300u);
    return d;
}
#endif

// ===========================================================================
// RadixSort.cuh
// ===========================================================================

static const uint PXG_RADIX_SIZE = 16u;
static const uint PXG_RADIX_ACCUM_SIZE = 8u;
static const uint PXG_RADIX_WARPS_PER_BLOCK = PXG_RADIXSORT_BLOCK_DIM / PXG_WARP_SIZE; // 8

// The reference sizes this as RADIX_SIZE * (WARP_PERBLOCK_SIZE + 2) +
// WARP_PERBLOCK_SIZE * WARP_SIZE == 416, but scanRadixes indexes it as
// i * gridDim.x + lane (max 15 * 32 + 31 == 511) and the block scan reads it
// back as idx * nbBlocks + blockIdx.x (same range). CUDA lets the extra 96
// words alias the following __shared__ array; size it to cover every access
// so the port is defined. The values observed are identical because the
// aliased range is written and read back before sKeys is filled.
static const uint PXG_RADIX_COUNT_BETWEEN_BLOCKS_SIZE = PXG_RADIX_SIZE * PXG_RADIXSORT_GRID_DIM; // 512

// The reference declares these inside the kernels; Slang requires file scope.
groupshared uint pxgRadixSortSingleBlock_SharedRadixSum[PXG_RADIX_SIZE * PXG_RADIX_WARPS_PER_BLOCK];
groupshared uint pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[PXG_RADIX_SIZE];
groupshared uint pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[PXG_RADIX_COUNT_BETWEEN_BLOCKS_SIZE];
groupshared uint pxgRadixSortCalculateRanks_SharedKeys[PXG_WARP_SIZE * PXG_RADIX_WARPS_PER_BLOCK * 4u];
groupshared uint pxgRadixSortCalculateRanks_SharedRanks[PXG_WARP_SIZE * PXG_RADIX_WARPS_PER_BLOCK * 4u];

uint4 pxgGetRadix4(uint4 input, uint startBit)
{
    return uint4((input.x >> startBit) & 0xFu, (input.y >> startBit) & 0xFu,
        (input.z >> startBit) & 0xFu, (input.w >> startBit) & 0xFu);
}

uint pxgGetRadix(uint input, uint startBit) { return (input >> startBit) & 0xFu; }

// warpScanAdd(nbElems, mask, threadIndexInWarp, sData, originalValue, value)
uint pxgWarpScanAddN(uint nbElems, uint syncMask, uint threadIndexInWarp, uint originalValue, uint value)
{
    const uint maskLocal = pxgBallot(threadIndexInWarp < nbElems);
#if PXG_WGSL
    uint val = originalValue;
    for (uint i = 1; i < nbElems; i <<= 1)
    {
        const uint temp = pxgShfl(val, (threadIndexInWarp - i) & (PXG_WARP_SIZE - 1u));
        if (threadIndexInWarp < nbElems && threadIndexInWarp >= i)
            val += temp;
    }
    return threadIndexInWarp < nbElems ? (val - value) : 0u;
#else
    if (threadIndexInWarp < nbElems)
    {
        uint val = originalValue;
        for (uint i = 1; i < nbElems; i <<= 1)
        {
            const uint temp = pxgShfl(val, (threadIndexInWarp - i) & (PXG_WARP_SIZE - 1u));
            if (threadIndexInWarp >= i)
                val += temp;
        }
        return val - value;
    }

    return 0u;
#endif
}

// warpScanAddWriteToSharedMem<nbElems>(mask, index, threadIndexInWarp, sData,
// originalValue, value). nbElems is a template parameter in the reference
// (WARP_SIZE for scanRadixes, RADIX_SIZE for the block scan), so it must be
// explicit here: a 32-lane scan over a 16-entry array writes garbage past the
// end and corrupts the radix prefix sums.
uint pxgWarpScanAddWriteToSharedCountMemN(uint nbElems, uint syncMask, uint index, uint threadIndexInWarp,
    uint sDataBaseOffset, uint originalValue, uint value)
{
    const uint maskLocal = pxgBallot(threadIndexInWarp < nbElems);
#if PXG_WGSL
    uint temp = 0u;
    uint val = originalValue;

    for (uint i = 1; i < nbElems; i <<= 1)
    {
        temp = pxgShfl(val, (threadIndexInWarp - i) & (PXG_WARP_SIZE - 1u));
        if (threadIndexInWarp < nbElems && threadIndexInWarp >= i)
            val += temp;
    }

    if (threadIndexInWarp < nbElems)
    {
        val -= value;
        pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sDataBaseOffset + index] = val;
        return val;
    }

    return 0u;
#else
    if (threadIndexInWarp < nbElems)
    {
        uint temp = 0u;
        uint val = originalValue;

        for (uint i = 1; i < nbElems; i <<= 1)
        {
            temp = pxgShfl(val, (threadIndexInWarp - i) & (PXG_WARP_SIZE - 1u));
            if (threadIndexInWarp >= i)
                val += temp;
        }

        val -= value;
        pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sDataBaseOffset + index] = val;
        return val;
    }

    return 0u;
#endif
}

// radixSortWarp
struct PxgRadixAccum { uint radixAccum[PXG_RADIX_ACCUM_SIZE]; };

PxgRadixAccum pxgRadixAccumZero()
{
    PxgRadixAccum r;
    for (uint i = 0; i < PXG_RADIX_ACCUM_SIZE; ++i)
        r.radixAccum[i] = 0u;
    return r;
}

uint pxgSanitizeKeys(inout uint4 keyValue, uint id, uint count)
{
    const uint goodVals = count - id;
    if (goodVals < 4u)
    {
        const uint badVals = 4u - goodVals;
        switch (badVals)
        {
        case 3:
            keyValue.y = 0xFFFFFFFFu;
            keyValue.z = 0xFFFFFFFFu;
            keyValue.w = 0xFFFFFFFFu;
            break;
        case 2:
            keyValue.z = 0xFFFFFFFFu;
            keyValue.w = 0xFFFFFFFFu;
            break;
        case 1:
            keyValue.w = 0xFFFFFFFFu;
            break;
        }
    }

    return goodVals;
}

// CUDA PTX `shl`/`shr` return 0 when shift >= 32 (not masked by & 31); guard
// explicitly so SPIR-V/DXIL/WGSL match CUDA instead of wrapping or triggering UB.
uint pxgRadixShl(uint radix, uint bit, uint unitShift)
{
    const uint maxDelta = (unitShift == 4u) ? 2u : 4u;
    const uint delta = radix - bit;
    return delta < maxDelta ? (1u << (delta << unitShift)) : 0u;
}

uint pxgRadixShiftBits(uint radix, uint bit, uint unitShift)
{
    return (radix - bit) << unitShift;
}

void pxgRadixSortWarp(uint4* gInputKeys, uint idx, uint count, uint stride, uint startBit, uint startIdx,
    uint totalCount, inout PxgRadixAccum radixAccum)
{
    // HISTOGRAM-KEYS && SCAN-BUCKET
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = gInputKeys[gInputIdx];

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix4(keyValue, startBit);

        // Each thread reads 4 elements. radixAccum stores 2 radix accumulations
        // per entry (16 bits each) to keep the array in registers.
        for (uint bit = 0; bit < 16u; bit += 2u)
        {
            uint accum = pxgRadixShl(radix.x, bit, 4u);
            accum += pxgRadixShl(radix.y, bit, 4u);
            accum += pxgRadixShl(radix.z, bit, 4u);
            accum += pxgRadixShl(radix.w, bit, 4u);

            radixAccum.radixAccum[bit / 2u] += accum;
        }
    }
}

// scanRadixWarps<WARP_PERBLOCK_SIZE>
uint pxgScanRadixWarps(uint WARP_PERBLOCK_SIZE, uint threadIndexInWarp, uint originalVal, uint value, uint idx)
{
    const uint radixIndex = threadIndexInWarp & (WARP_PERBLOCK_SIZE - 1u);

    int val = int(originalVal);

    for (uint a = 1; a < WARP_PERBLOCK_SIZE; a *= 2)
    {
        const int temp = int(pxgShfl(uint(val), (idx - a) & (PXG_WARP_SIZE - 1u)));

        if (radixIndex >= a)
        {
            val += temp;
        }
    }

    return uint(val) - value;
}

// scanRadixes<WARP_PERBLOCK_SIZE>
void pxgScanRadixes(uint WARP_PERBLOCK_SIZE, uint warpIndexInBlock, uint threadIndexInWarp, uint* gData,
    uint gridDimX)
{
    for (uint i = warpIndexInBlock; i < PXG_RADIX_SIZE; i += WARP_PERBLOCK_SIZE)
    {
        const uint radixSumIndex = i * gridDimX + threadIndexInWarp;

        const uint value = gData[radixSumIndex];

        const uint output = pxgWarpScanAddWriteToSharedCountMemN(PXG_WARP_SIZE, PXG_FULL_MASK, radixSumIndex,
            threadIndexInWarp, 0u, value, value);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[i] = output + value;
    }
}

// radixSortSingleBlock<WARP_PERBLOCK_SIZE>
void pxgRadixSortSingleBlock(uint WARP_PERBLOCK_SIZE, uint4* gInputKeys, uint4* gInputRanks, uint gNumKeys,
    uint startBit, uint* gRadixCount, uint3 gid, uint3 gtid, uint gridDimX)
{
    const uint nbBlocks = PXG_RADIXSORT_GRID_DIM;
    const uint blockDimX = PXG_RADIXSORT_BLOCK_DIM;

    // the number of inputKeys is random. However, this algorithm sorts inputKeys at a time, so that we need to
    // initialize the number of keys properly
    const uint numKeys = (gNumKeys + 3u) / 4u;

    const uint totalBlockRequired = (numKeys + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint idx = gtid.x;

    PxgRadixAccum radixAccum = pxgRadixAccumZero();

    const uint inputKeyIndex = min(numIterationPerBlock * gid.x * blockDimX, numKeys);
    const uint endIndex = min(inputKeyIndex + numIterationPerBlock * blockDimX, numKeys);
    const uint count = endIndex - inputKeyIndex;
    pxgRadixSortWarp(gInputKeys, idx, count, PXG_WARP_SIZE * WARP_PERBLOCK_SIZE, startBit, inputKeyIndex,
        gNumKeys, radixAccum);

    uint accumValue = 0u;
    for (uint i = 0; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];

        const uint val = pxgWarpScanAddN(WARP_PERBLOCK_SIZE, PXG_FULL_MASK, threadIndexInWarp, accum, accumValue);

        const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

        if (threadIndexInWarp < 2u)
        {
            pxgRadixSortSingleBlock_SharedRadixSum[(i + threadIndexInWarp) * WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                (val2 >> (threadIndexInWarp * 16u)) & 0xFFFFu;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (warpIndexInBlock < (WARP_PERBLOCK_SIZE / 2u))
    {
        const uint originalValue = pxgRadixSortSingleBlock_SharedRadixSum[idx];
        const uint output = pxgScanRadixWarps(WARP_PERBLOCK_SIZE, threadIndexInWarp,
            originalValue, 0u, idx);

        if ((idx & (WARP_PERBLOCK_SIZE - 1u)) == (WARP_PERBLOCK_SIZE - 1u))
        {
            const uint gRadixIndex = gid.x + idx / WARP_PERBLOCK_SIZE * gridDimX;
            gRadixCount[gRadixIndex] = output;
        }
    }
}

// radixSortCalculateRanks<WARP_PERBLOCK_SIZE>
void pxgRadixSortCalculateRanks(uint WARP_PERBLOCK_SIZE, uint4* gInputKeys, uint4* gInputRanks, uint gNumOfKeys,
    uint startBit, uint* gRadixCount, uint* gOutputKeys, uint* gOutputRanks, uint3 gid, uint3 gtid, uint gridDimX)
{
    const uint nbBlocks = PXG_RADIXSORT_GRID_DIM;
    const uint blockDimX = PXG_RADIXSORT_BLOCK_DIM;

    const uint sRadixSumBase = WARP_PERBLOCK_SIZE * PXG_WARP_SIZE;
    const uint sRadixSumSumBase = sRadixSumBase + PXG_RADIX_SIZE * WARP_PERBLOCK_SIZE;
    const uint sRadixCountBase = sRadixSumSumBase + PXG_RADIX_SIZE;

    // in the CPU we pass an array of PxU32 as the source inputKeys, therefore, we need to get the correct number
    // of keys in GPU
    const uint numKeys = (gNumOfKeys + 3u) / 4u;

    const uint idx = gtid.x;
    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);

    pxgScanRadixes(WARP_PERBLOCK_SIZE, warpIndexInBlock, threadIndexInWarp, gRadixCount, gridDimX);

    GroupMemoryBarrierWithGroupSync();

    // accumulate total numbers of each radix in each warp inside the same block
    const uint maskIdx = pxgBallot(idx < PXG_RADIX_SIZE);
    if (idx < PXG_RADIX_SIZE)
    {
        const uint value = pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx];

        const uint output = pxgWarpScanAddN(PXG_RADIX_SIZE, maskIdx, threadIndexInWarp,
            pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx], value);
        pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] = output +
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[idx * nbBlocks + gid.x];
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numKeys + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint inputKeyIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * blockDimX;

        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;
        uint4 radixOffset;

        radixOffset.x = 0u;
        radixOffset.y = 0u;
        radixOffset.z = 0u;
        radixOffset.w = 0u;

        // read 4 elements at a time
        if (inputKeyIndex < numKeys)
        {
            keyIndex = gInputRanks[inputKeyIndex];

            keyValue = gInputKeys[inputKeyIndex];

            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgGetRadix4(keyValue, startBit);
        }
        else
        {
            // pad the extra radix with sufficent large enough number (we have 8 passes and each pass just sort
            // 4 bits so 0xff is sufficent large enough)
            radix.x = 0xFFu;
            radix.y = 0xFFu;
            radix.z = 0xFFu;
            radix.w = 0xFFu;
        }

        for (uint j = 0; j < PXG_RADIX_SIZE; j += 4u)
        {
            uint accum = pxgRadixShl(radix.x, j, 3u);
            accum += pxgRadixShl(radix.y, j, 3u);
            accum += pxgRadixShl(radix.z, j, 3u);
            accum += pxgRadixShl(radix.w, j, 3u);

            uint val = pxgWarpScanAddN(PXG_WARP_SIZE, PXG_FULL_MASK, threadIndexInWarp, accum, 0u);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            if (threadIndexInWarp < 4u)
            {
                pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (j + threadIndexInWarp) * WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                    (val2 >> (8u * threadIndexInWarp)) & 0xFFu;
            }

            val -= accum;

            // radix offset inside a warp
            if ((radix.x - j) < 4u)
            {
                const uint shiftBits = (radix.x - j) << 3u;
                radixOffset.x |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.y - j) < 4u)
            {
                const uint shiftBits = (radix.y - j) << 3u;
                radixOffset.y |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.z - j) < 4u)
            {
                const uint shiftBits = (radix.z - j) << 3u;
                radixOffset.z |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.w - j) < 4u)
            {
                const uint shiftBits = (radix.w - j) << 3u;
                radixOffset.w |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint lastRadixSum = 0u;
        if (idx < PXG_RADIX_SIZE)
        {
            lastRadixSum = pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx * WARP_PERBLOCK_SIZE + (WARP_PERBLOCK_SIZE - 1u)];
        }
        GroupMemoryBarrierWithGroupSync();
        // scan sRadixSum for a block

        const bool activeRadixWarp = warpIndexInBlock < (WARP_PERBLOCK_SIZE / 2u);
        const uint tempVal = activeRadixWarp ? pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] : 0u;
        const uint scannedRadix = pxgScanRadixWarps(WARP_PERBLOCK_SIZE, threadIndexInWarp, tempVal, tempVal, idx);
        if (activeRadixWarp)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] = scannedRadix;

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx2 = pxgBallot(idx < PXG_RADIX_SIZE);
        const uint countVal = idx < PXG_RADIX_SIZE
            ? (pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx * WARP_PERBLOCK_SIZE + (WARP_PERBLOCK_SIZE - 1u)] + lastRadixSum)
            : 0u;
        if (idx < PXG_RADIX_SIZE)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixCountBase + idx] = countVal;
        pxgWarpScanAddWriteToSharedCountMemN(PXG_RADIX_SIZE, maskIdx2, idx, threadIndexInWarp, sRadixSumSumBase, countVal, countVal);
        GroupMemoryBarrierWithGroupSync();

        if (idx < (WARP_PERBLOCK_SIZE * PXG_RADIX_SIZE))
        {
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx / WARP_PERBLOCK_SIZE];
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx] =
                pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] - pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx];

        if (inputKeyIndex < numKeys)
        {
            // radix offset between warps inside a block
            radixOffset.x += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.x) + warpIndexInBlock];
            radixOffset.y += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.y) + warpIndexInBlock];
            radixOffset.z += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.z) + warpIndexInBlock];
            radixOffset.w += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.w) + warpIndexInBlock];

            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.x] = keyValue.x;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.y] = keyValue.y;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.z] = keyValue.z;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.w] = keyValue.w;

            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.x] = keyIndex.x;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.y] = keyIndex.y;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.z] = keyIndex.z;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.w] = keyIndex.w;
        }

        GroupMemoryBarrierWithGroupSync();
        const uint baseInputKeyIndex = inputKeyIndex - idx;

        if (baseInputKeyIndex < numKeys)
        {
            // If there were keys to process... The if statement defends against the PxU32 becoming huge and us
            // overflowing the arrays
            const uint keysToProcess = min(PXG_WARP_SIZE * WARP_PERBLOCK_SIZE * 4u, (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint a = idx; a < keysToProcess; a += blockDimX)
            {
                const uint key = pxgRadixSortCalculateRanks_SharedKeys[a];
                const uint radixA = pxgGetRadix(key, startBit);
                const uint writeIndex = a + pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + radixA];

                gOutputKeys[writeIndex] = key;
                gOutputRanks[writeIndex] = pxgRadixSortCalculateRanks_SharedRanks[a];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
        {
            pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixCountBase + idx];
        }
    }
}

#if PXG_WGSL
// Arena-offset variants of the radix helpers. `pxgWarpScanAddN`,
// `pxgWarpScanAddWriteToSharedCountMemN` and `pxgScanRadixWarps` already route
// through the shared-memory `pxgBallot`/`pxgShfl`, so only the pointer
// parameters need converting.

void pxgRadixSortWarpWgsl(uint gInputKeys, uint idx, uint count, uint stride, uint startBit, uint startIdx,
    uint totalCount, inout PxgRadixAccum radixAccum)
{
    // HISTOGRAM-KEYS && SCAN-BUCKET
    for (uint i = idx; i < count; i += stride)
    {
        const uint gInputIdx = i + startIdx;
        uint4 keyValue = pxgArenaLdUint4(gInputKeys + gInputIdx * 16u);

        pxgSanitizeKeys(keyValue, gInputIdx * 4u, totalCount);

        const uint4 radix = pxgGetRadix4(keyValue, startBit);

        // Each thread reads 4 elements. radixAccum stores 2 radix accumulations
        // per entry (16 bits each) to keep the array in registers.
        for (uint bit = 0; bit < 16u; bit += 2u)
        {
            uint accum = pxgRadixShl(radix.x, bit, 4u);
            accum += pxgRadixShl(radix.y, bit, 4u);
            accum += pxgRadixShl(radix.z, bit, 4u);
            accum += pxgRadixShl(radix.w, bit, 4u);

            radixAccum.radixAccum[bit / 2u] += accum;
        }
    }
}

void pxgScanRadixesWgsl(uint WARP_PERBLOCK_SIZE, uint warpIndexInBlock, uint threadIndexInWarp, uint gData,
    uint gridDimX)
{
    for (uint base = 0u; base < PXG_RADIX_SIZE; base += WARP_PERBLOCK_SIZE)
    {
        const uint i = base + warpIndexInBlock;
        const bool validRadix = i < PXG_RADIX_SIZE;
        const uint radixSumIndex = i * gridDimX + threadIndexInWarp;
        const uint value = validRadix ? pxgArenaU(gData + radixSumIndex * 4u) : 0u;
        const uint output = pxgWarpScanAddN(PXG_WARP_SIZE, PXG_FULL_MASK, threadIndexInWarp, value, value);
        if (validRadix)
        {
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[radixSumIndex] = output;
            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[i] = output + value;
        }
    }
}

void pxgRadixSortSingleBlockWgsl(uint WARP_PERBLOCK_SIZE, uint gInputKeys, uint gInputRanks, uint gNumKeys,
    uint startBit, uint gRadixCount, uint3 gid, uint3 gtid, uint gridDimX)
{
    const uint nbBlocks = PXG_RADIXSORT_GRID_DIM;
    const uint blockDimX = PXG_RADIXSORT_BLOCK_DIM;

    // the number of inputKeys is random. However, this algorithm sorts inputKeys at a time, so that we need to
    // initialize the number of keys properly
    const uint numKeys = (gNumKeys + 3u) / 4u;

    const uint totalBlockRequired = (numKeys + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint idx = gtid.x;

    PxgRadixAccum radixAccum = pxgRadixAccumZero();

    const uint inputKeyIndex = min(numIterationPerBlock * gid.x * blockDimX, numKeys);
    const uint endIndex = min(inputKeyIndex + numIterationPerBlock * blockDimX, numKeys);
    const uint count = endIndex - inputKeyIndex;
    pxgRadixSortWarpWgsl(gInputKeys, idx, count, PXG_WARP_SIZE * WARP_PERBLOCK_SIZE, startBit, inputKeyIndex,
        gNumKeys, radixAccum);

    uint accumValue = 0u;
    for (uint i = 0; i < PXG_RADIX_SIZE; i += 2u)
    {
        const uint accum = radixAccum.radixAccum[i / 2u];

        const uint val = pxgWarpScanAddN(WARP_PERBLOCK_SIZE, PXG_FULL_MASK, threadIndexInWarp, accum, accumValue);

        const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

        if (threadIndexInWarp < 2u)
        {
            pxgRadixSortSingleBlock_SharedRadixSum[(i + threadIndexInWarp) * WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                (val2 >> (threadIndexInWarp * 16u)) & 0xFFFFu;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    const bool activeScanWarp = warpIndexInBlock < (WARP_PERBLOCK_SIZE / 2u);
    const uint originalValue = activeScanWarp ? pxgRadixSortSingleBlock_SharedRadixSum[idx] : 0u;
    const uint output = pxgScanRadixWarps(WARP_PERBLOCK_SIZE, threadIndexInWarp, originalValue, 0u, idx);
    if (activeScanWarp && (idx & (WARP_PERBLOCK_SIZE - 1u)) == (WARP_PERBLOCK_SIZE - 1u))
    {
        const uint gRadixIndex = gid.x + idx / WARP_PERBLOCK_SIZE * gridDimX;
        pxgArenaSetU(gRadixCount + gRadixIndex * 4u, output);
    }
}

void pxgRadixSortCalculateRanksWgsl(uint WARP_PERBLOCK_SIZE, uint gInputKeys, uint gInputRanks, uint gNumOfKeys,
    uint startBit, uint gRadixCount, uint gOutputKeys, uint gOutputRanks, uint3 gid, uint3 gtid, uint gridDimX)
{
    const uint nbBlocks = PXG_RADIXSORT_GRID_DIM;
    const uint blockDimX = PXG_RADIXSORT_BLOCK_DIM;

    const uint sRadixSumBase = WARP_PERBLOCK_SIZE * PXG_WARP_SIZE;
    const uint sRadixSumSumBase = sRadixSumBase + PXG_RADIX_SIZE * WARP_PERBLOCK_SIZE;
    const uint sRadixCountBase = sRadixSumSumBase + PXG_RADIX_SIZE;

    // in the CPU we pass an array of PxU32 as the source inputKeys, therefore, we need to get the correct number
    // of keys in GPU
    const uint numKeys = (gNumOfKeys + 3u) / 4u;

    const uint idx = gtid.x;
    const uint warpIndexInBlock = gtid.x / PXG_WARP_SIZE;
    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);

    pxgScanRadixesWgsl(WARP_PERBLOCK_SIZE, warpIndexInBlock, threadIndexInWarp, gRadixCount, gridDimX);

    GroupMemoryBarrierWithGroupSync();

    // accumulate total numbers of each radix in each warp inside the same block
    const uint maskIdx = pxgBallot(idx < PXG_RADIX_SIZE);
    const uint sumBetweenVal = idx < PXG_RADIX_SIZE ? pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] : 0u;
    const uint sumBetweenOut = pxgWarpScanAddN(PXG_RADIX_SIZE, maskIdx, threadIndexInWarp, sumBetweenVal, sumBetweenVal);
    if (idx < PXG_RADIX_SIZE)
    {
        pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] = sumBetweenOut +
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[idx * nbBlocks + gid.x];
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (numKeys + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint inputKeyIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * blockDimX;

        uint4 keyValue;
        uint4 radix;
        uint4 keyIndex;
        uint4 radixOffset;

        radixOffset.x = 0u;
        radixOffset.y = 0u;
        radixOffset.z = 0u;
        radixOffset.w = 0u;

        // read 4 elements at a time
        if (inputKeyIndex < numKeys)
        {
            keyIndex = pxgArenaLdUint4(gInputRanks + inputKeyIndex * 16u);

            keyValue = pxgArenaLdUint4(gInputKeys + inputKeyIndex * 16u);

            pxgSanitizeKeys(keyValue, inputKeyIndex * 4u, gNumOfKeys);

            radix = pxgGetRadix4(keyValue, startBit);
        }
        else
        {
            // pad the extra radix with sufficent large enough number (we have 8 passes and each pass just sort
            // 4 bits so 0xff is sufficent large enough)
            radix.x = 0xFFu;
            radix.y = 0xFFu;
            radix.z = 0xFFu;
            radix.w = 0xFFu;
        }

        for (uint j = 0; j < PXG_RADIX_SIZE; j += 4u)
        {
            uint accum = pxgRadixShl(radix.x, j, 3u);
            accum += pxgRadixShl(radix.y, j, 3u);
            accum += pxgRadixShl(radix.z, j, 3u);
            accum += pxgRadixShl(radix.w, j, 3u);

            uint val = pxgWarpScanAddN(PXG_WARP_SIZE, PXG_FULL_MASK, threadIndexInWarp, accum, 0u);

            const uint val2 = pxgShfl(val, PXG_WARP_SIZE - 1u);

            if (threadIndexInWarp < 4u)
            {
                pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (j + threadIndexInWarp) * WARP_PERBLOCK_SIZE + idx / PXG_WARP_SIZE] =
                    (val2 >> (8u * threadIndexInWarp)) & 0xFFu;
            }

            val -= accum;

            // radix offset inside a warp
            if ((radix.x - j) < 4u)
            {
                const uint shiftBits = (radix.x - j) << 3u;
                radixOffset.x |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.y - j) < 4u)
            {
                const uint shiftBits = (radix.y - j) << 3u;
                radixOffset.y |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.z - j) < 4u)
            {
                const uint shiftBits = (radix.z - j) << 3u;
                radixOffset.z |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
            if ((radix.w - j) < 4u)
            {
                const uint shiftBits = (radix.w - j) << 3u;
                radixOffset.w |= (val >> shiftBits) & 0xFFu;
                val += (1u << shiftBits);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint lastRadixSum = 0u;
        if (idx < PXG_RADIX_SIZE)
        {
            lastRadixSum = pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx * WARP_PERBLOCK_SIZE + (WARP_PERBLOCK_SIZE - 1u)];
        }
        GroupMemoryBarrierWithGroupSync();
        // scan sRadixSum for a block

        const bool activeRadixWarp = warpIndexInBlock < (WARP_PERBLOCK_SIZE / 2u);
        const uint tempVal = activeRadixWarp ? pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] : 0u;
        const uint scannedRadix = pxgScanRadixWarps(WARP_PERBLOCK_SIZE, threadIndexInWarp, tempVal, tempVal, idx);
        if (activeRadixWarp)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] = scannedRadix;

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx2 = pxgBallot(idx < PXG_RADIX_SIZE);
        const uint countVal = idx < PXG_RADIX_SIZE
            ? (pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx * WARP_PERBLOCK_SIZE + (WARP_PERBLOCK_SIZE - 1u)] + lastRadixSum)
            : 0u;
        if (idx < PXG_RADIX_SIZE)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixCountBase + idx] = countVal;
        pxgWarpScanAddWriteToSharedCountMemN(PXG_RADIX_SIZE, maskIdx2, idx, threadIndexInWarp, sRadixSumSumBase, countVal, countVal);
        GroupMemoryBarrierWithGroupSync();

        if (idx < (WARP_PERBLOCK_SIZE * PXG_RADIX_SIZE))
        {
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + idx] += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx / WARP_PERBLOCK_SIZE];
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
            pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx] =
                pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] - pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + idx];

        if (inputKeyIndex < numKeys)
        {
            // radix offset between warps inside a block
            radixOffset.x += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.x) + warpIndexInBlock];
            radixOffset.y += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.y) + warpIndexInBlock];
            radixOffset.z += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.z) + warpIndexInBlock];
            radixOffset.w += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumBase + (WARP_PERBLOCK_SIZE * radix.w) + warpIndexInBlock];

            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.x] = keyValue.x;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.y] = keyValue.y;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.z] = keyValue.z;
            pxgRadixSortCalculateRanks_SharedKeys[radixOffset.w] = keyValue.w;

            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.x] = keyIndex.x;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.y] = keyIndex.y;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.z] = keyIndex.z;
            pxgRadixSortCalculateRanks_SharedRanks[radixOffset.w] = keyIndex.w;
        }

        GroupMemoryBarrierWithGroupSync();
        const uint baseInputKeyIndex = inputKeyIndex - idx;

        if (baseInputKeyIndex < numKeys)
        {
            // If there were keys to process... The if statement defends against the PxU32 becoming huge and us
            // overflowing the arrays
            const uint keysToProcess = min(PXG_WARP_SIZE * WARP_PERBLOCK_SIZE * 4u, (gNumOfKeys - baseInputKeyIndex * 4u));

            for (uint a = idx; a < keysToProcess; a += blockDimX)
            {
                const uint key = pxgRadixSortCalculateRanks_SharedKeys[a];
                const uint radixA = pxgGetRadix(key, startBit);
                const uint writeIndex = a + pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixSumSumBase + radixA];

                pxgArenaSetU(gOutputKeys + writeIndex * 4u, key);
                pxgArenaSetU(gOutputRanks + writeIndex * 4u, pxgRadixSortCalculateRanks_SharedRanks[a]);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (idx < PXG_RADIX_SIZE)
        {
            pxgRadixSortCalculateRanks_SharedSumBetweenBlocks[idx] += pxgRadixSortCalculateRanks_SharedCountBetweenBlocks[sRadixCountBase + idx];
        }
    }
}
#endif

#endif
