// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of
// gpusimulationcontroller/src/CUDA/updateBodiesAndShapes.cu
// (21 entry points).
//
// Portability notes (see gpudevice/slang/README.md):
//   * The reference's warp-synchronous `__ballot_sync` loop guard becomes a
//     wave-uniform `WaveActiveAnyTrue` guard: every lane runs every iteration
//     and the per-lane work is guarded instead. `__ballot_sync` over a
//     partially exited warp is undefined in Slang.
//   * `__shfl_sync(mask, v, src, 16)` becomes `pxgShfl(v, (lane & 16) | src)`.
//   * `__syncwarp()` has no Slang equivalent. `updateBodiesLaunchDirectAPI`
//     used it to order a read-modify-write of `body2World` between lanes; the
//     new `body2Actor` is broadcast from the lanes that hold it and lane 0
//     owns the two `body2World` slots, so the exchange never round-trips
//     through global memory and no barrier is needed.
//   * `__shared__` staging of `PxgArticulation` / `PxgArticulationSimUpdate`
//     is dropped: the kernels read the same bytes from global memory.
//   * `warpCopy<T>` from copy.cuh becomes `pxgScWarpCopy*`.
//   * `PxAlignedTransform` (32 bytes: `float4 q; float4 p;`) has no mirror in
//     the shared layer, so it is mirrored here.
//   * `PxgShapeSim` / `PxgNewShapeSim` are mirrored here rather than reused
//     from pxg_sc_descs.slang: the shared mirror is 68 / 76 bytes because
//     Slang aligns `PxgNodeIndex` to 4 while the host `PxNodeIndex` is 8, and
//     the host `PxgShapeSim` is 72 / 80. The copies below carry the padding.
//   * `PXG_ARTI_DIRTY_*` in pxg_sc_descs.slang uses a different bit order than
//     `Dy::ArticulationDirtyFlag`, so this module keeps its own copy.

#include "pxg_sc_descs_sim.slang"
#include "pxg_sc_runtime.slang"

// ---------------------------------------------------------------------------
// PxgBodySim field indices, in uint4 units (the reference derives them with
// offsetof()/sizeof(uint4)).

static const uint PXG_SC_BODY_SIM_UINT4_SIZE = 14u;
static const uint PXG_SC_BODY_SIM_MAX_LIN_VEL_IND = 2u;
static const uint PXG_SC_BODY_SIM_BODYSIM_INDEX_IND = 6u;
static const uint PXG_SC_BODY_SIM_BODY2WORLD_IND = 7u;
static const uint PXG_SC_BODY_SIM_BODY2ACTOR_IND = 9u;
static const uint PXG_SC_BODY_SIM_FLAGS_IND = 11u;
static const uint PXG_SC_BODY_SIM_SIZE_WITHOUT_ACCELERATION = 12u;

// PxsRigidBodyFlag values the reference tests.
static const uint PXG_SC_RB_FIRST_BODY_COPY_GPU = 1u << 9;
static const uint PXG_SC_RB_VELOCITY_COPY_GPU = 1u << 10;

// Dy::ArticulationDirtyFlag (DyFeatherstoneArticulation.h).
static const uint PXG_SC_ARTI_DIRTY_JOINTS = 1u << 0;
static const uint PXG_SC_ARTI_DIRTY_POSITIONS = 1u << 1;
static const uint PXG_SC_ARTI_DIRTY_VELOCITIES = 1u << 2;
static const uint PXG_SC_ARTI_DIRTY_FORCES = 1u << 3;
static const uint PXG_SC_ARTI_DIRTY_ROOT_TRANSFORM = 1u << 4;
static const uint PXG_SC_ARTI_DIRTY_ROOT_VELOCITIES = 1u << 5;
static const uint PXG_SC_ARTI_DIRTY_LINKS = 1u << 6;
static const uint PXG_SC_ARTI_IN_DIRTY_LIST = 1u << 7;
static const uint PXG_SC_ARTI_DIRTY_WAKECOUNTER = 1u << 8;
static const uint PXG_SC_ARTI_DIRTY_EXT_ACCEL = 1u << 9;
static const uint PXG_SC_ARTI_DIRTY_LINK_FORCE = 1u << 10;
static const uint PXG_SC_ARTI_DIRTY_LINK_TORQUE = 1u << 11;
static const uint PXG_SC_ARTI_DIRTY_JOINT_TARGET_VEL = 1u << 12;
static const uint PXG_SC_ARTI_DIRTY_JOINT_TARGET_POS = 1u << 13;
static const uint PXG_SC_ARTI_DIRTY_SPATIAL_TENDON = 1u << 14;
static const uint PXG_SC_ARTI_DIRTY_SPATIAL_TENDON_ATTACHMENT = 1u << 15;
static const uint PXG_SC_ARTI_DIRTY_FIXED_TENDON = 1u << 16;
static const uint PXG_SC_ARTI_DIRTY_FIXED_TENDON_JOINT = 1u << 17;
static const uint PXG_SC_ARTI_DIRTY_MIMIC_JOINT = 1u << 18;
static const uint PXG_SC_ARTI_DIRTY_USER_FLAGS = 1u << 19;
static const uint PXG_SC_ARTI_NEEDS_KINEMATIC_UPDATE = 1u << 20;

// Host `sizeof` values for the types the reference byte-copies. Slang's
// `sizeof` does not round a struct up to its alignment, so `PxgArticulation`,
// `PxgArticulationTendon` and `Dy::ArticulationJointCoreData` fold to
// 488 / 20 / 6 instead of 496 / 24 / 8. The copies and the array indexing
// below use these constants; the A/B harness static_asserts them against the
// host structs.
static const uint PXG_SC_ARTICULATION_BYTES = 496u;
static const uint PXG_SC_ARTICULATION_LINK_BYTES = 80u;
static const uint PXG_SC_ARTICULATION_JOINT_CORE_BYTES = 544u;
static const uint PXG_SC_ARTICULATION_JOINT_CORE_DATA_BYTES = 8u;
static const uint PXG_SC_ARTICULATION_TENDON_BYTES = 24u;
static const uint PXG_SC_UINT4_BYTES = 16u;
static const uint PXG_SC_ARTICULATION_LINK_SLEEP_DATA_BYTES = 32u;
static const uint PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES = 16u;
static const uint PXG_SC_SPATIAL_TENDON_DATA_BYTES = 16u;
static const uint PXG_SC_FIXED_TENDON_DATA_BYTES = 32u;
static const uint PXG_SC_TENDON_ATTACHMENT_DATA_BYTES = 32u;
static const uint PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES = 16u;
static const uint PXG_SC_MIMIC_JOINT_CORE_BYTES = 32u;
static const uint PXG_SC_SPATIAL_VECTOR_BYTES = 24u;
static const uint PXG_SC_SOLVER_BODY_SLEEP_DATA_BYTES = 8u;
static const uint PXG_SC_D6_JOINT_DATA_BYTES = 448u;
static const uint PXG_SC_CONSTRAINT_PREPREP_BYTES = 32u;

#if !PXG_WGSL
PxgArticulation* pxgScArticulationAt(PxgArticulation* base, uint index)
{
    return (PxgArticulation*)((uint8_t*)base + uint64_t(index) * uint64_t(PXG_SC_ARTICULATION_BYTES));
}
#endif

// ---------------------------------------------------------------------------
// Descriptor mirrors (PxgSimulationCoreDesc.h, PxgBodySim.h,
// PxgConstraintWriteBack.h, PxgConstraintIdMap.h, PxgConstraintPrep.h).
//
// PxgBodySim / PxgArticulation / PxgArticulationLink and the tendon types come
// from pxg_sc_descs.slang.

struct PxgBodySimVelocities
{
    float4 linearVelocity;
    float4 angularVelocity;
};

struct PxgBodySimVelocityUpdate
{
    float4 linearVelocityXYZ_bodySimIndexW;
    float4 angularVelocityXYZ_maxPenBiasW;
    float4 externalLinearAccelerationXYZ;
    float4 externalAngularAccelerationXYZ;
};

struct PxgRigidBodyAcceleration
{
    PxgVec3 linear;
    float padLinear;
    PxgVec3 angular;
    float padAngular;
};

struct PxgNewBodiesDesc
{
    PxgBodySim* mNewBodySim;
    PxgBodySim* mBodySimBufferDeviceData;
    PxgBodySimVelocities* mPrevVelocitiesBuffer;
    uint mNbNewBodies;
};

struct PxgUpdatedBodiesDesc
{
    PxgBodySim* mBodySimBufferDeviceData;
    PxgBodySimVelocityUpdate* mUpdatedBodySim;
    uint mNbUpdatedBodies;
};

// PxgD6JointData is only ever byte-copied, so the mirror is opaque. 448 bytes
// on the host; the A/B harness static_asserts it.
struct PxgD6JointData
{
    uint4 data[28];
};

struct PxgConstraintPrePrep
{
    PxgNodeIndex mNodeIndexA;
    PxgNodeIndex mNodeIndexB;
    uint mFlags;
    float mLinBreakForce;
    float mAngBreakForce;
    // PxNodeIndex is 8-byte aligned on the host; Slang aligns it to 4.
    uint pad;
};

struct PxgUpdatedJointsDesc
{
    PxgD6JointData* mD6RigidJointCPUPool;
    PxgD6JointData* mD6RigidJointGPUPool;
    PxgConstraintPrePrep* mD6RigidJointPrePrepCPUPool;
    PxgConstraintPrePrep* mD6RigidJointPrePrepGPUPool;
    PxgD6JointData* mD6ArtiJointCPUPool;
    PxgD6JointData* mD6ArtiJointGPUPool;
    PxgConstraintPrePrep* mD6ArtiJointPrePrepCPUPool;
    PxgConstraintPrePrep* mD6ArtiJointPrePrepGPUPool;
    uint* mUpdatedRigidJointIndices;
    uint mNbUpdatedRigidJoints;
    uint* mUpdatedArtiJointIndices;
    uint mNbUpdatedArtiJoints;
};

struct PxgArticulationSimUpdate
{
    uint dirtyFlags;
    uint articulationIndex;
    uint linkStartIndex;
    uint dofDataStartIndex;
    uint spatialTendonStartIndex;
    uint spatialTendonAttachmentStartIndex;
    uint fixedTendonStartIndex;
    uint fixedTendonJointStartIndex;
    uint mimicJointStartIndex;
    uint pathToRootIndex;
    uint8_t userFlags;
    uint8_t pad[7];
};

struct PxgUpdateArticulationDesc
{
    PxgArticulation* mNewArticulations;
    float* mNewLinkWakeCounters;
    PxgArticulationLink* mNewLinks;
    PxgArticulationLinkProp* mNewLinkProps;
    uint* mNewLinkParents;
    uint64_t* mNewLinkChildren;
    PxgTransform* mNewLinkBody2Worlds;
    PxgTransform* mNewLinkBody2Actors;
    PxgSpatialVector* mNewLinkExtAccels;
    DyArticulationJointCore* mNewJointCores;
    DyArticulationJointCoreData* mNewJointData;
    PxgArticulationSimUpdate* mIndicesOffset;

    PxgArticulation* mArticulationPool;
    PxgSolverBodySleepData* mArticulationSleepDataPool;

    PxGpuSpatialTendonData* mNewSpatialTendonParamsPool;
    PxgArticulationTendon* mNewSpatialTendonPool;
    PxgArticulationTendonElementFixedData* mNewAttachmentFixedPool;
    PxGpuTendonAttachmentData* mNewAttachmentModPool;
    uint* mNewTendonAttachmentRemapPool;

    PxGpuFixedTendonData* mNewFixedTendonParamsPool;
    PxgArticulationTendon* mNewFixedTendonPool;
    PxgArticulationTendonElementFixedData* mNewTendonJointFixedPool;
    PxGpuTendonJointCoefficientData* mNewTendonJointCoefficientPool;
    uint* mNewTendonTendonJointRemapPool;
    DyArticulationMimicJointCore* mNewArticulationMimicJointPool;

    uint* mNewPathToRootPool;

    uint mNbNewArticulations;
};

struct PxgConstraintWriteback
{
    float4 linearImpulse_broken;
    float4 angularImpulse;
};

struct PxgConstraintIdMapEntry
{
    uint mJointDataId;
};

static const uint PXG_SC_CONSTRAINT_ID_INVALID = 0xffffffffu;

bool pxgScIsJointDataIdValid(PxgConstraintIdMapEntry e)
{
    return e.mJointDataId != PXG_SC_CONSTRAINT_ID_INVALID;
}

// PxgShapeSim / PxgNewShapeSim. The host `PxBounds3` is 4-byte aligned while
// `PxNodeIndex` is 8-byte aligned, so the padding sits between the bounds and
// the node index; Slang aligns both to 4.
struct PxgScShapeSim
{
    PxgTransform mTransform;
    PxBounds3Mirror mLocalBounds;
    uint pad0;
    PxgNodeIndex mBodySimIndex;
    uint mHullDataIndex;
    uint16_t mShapeFlags;
    uint16_t mShapeType;
};

struct PxgNewShapeSim
{
    PxgTransform mTransform;
    PxBounds3Mirror mLocalBounds;
    uint pad0;
    PxgNodeIndex mBodySimIndex;
    uint mHullDataIndex;
    uint16_t mShapeFlags;
    uint16_t mShapeType;
    uint mElementIndex;
    uint pad1;
};

PxgShapeSim pxgScShapeSimFromSc(PxgScShapeSim s)
{
    PxgShapeSim r;
    r.mTransform = s.mTransform;
    r.mLocalBounds = s.mLocalBounds;
    r.mBodySimIndex = s.mBodySimIndex;
    r.mHullDataIndex = s.mHullDataIndex;
    r.mShapeFlags = s.mShapeFlags;
    r.mShapeType = s.mShapeType;
    return r;
}

// PxTransform::operator== compares p.xyz and all four quaternion components.
bool pxgScTransformEqual(PxgTransform a, PxgTransform b)
{
    return a.p.x == b.p.x && a.p.y == b.p.y && a.p.z == b.p.z &&
        a.q.x == b.q.x && a.q.y == b.q.y && a.q.z == b.q.z && a.q.w == b.q.w;
}

// Cm::transformInertiaTensor. The shared pxgTransformInertiaTensor factors this
// as R * D * R^T, which is mathematically equal but not bit-equal, so the
// reference's element-wise form is reproduced here.
PxgMat33 pxgScTransformInertiaTensor(PxgVec3 invD, PxgMat33 M)
{
    const float axx = invD.x * pxgMat33Get(M, 0u, 0u);
    const float axy = invD.x * pxgMat33Get(M, 0u, 1u);
    const float axz = invD.x * pxgMat33Get(M, 0u, 2u);
    const float byx = invD.y * pxgMat33Get(M, 1u, 0u);
    const float byy = invD.y * pxgMat33Get(M, 1u, 1u);
    const float byz = invD.y * pxgMat33Get(M, 1u, 2u);
    const float czx = invD.z * pxgMat33Get(M, 2u, 0u);
    const float czy = invD.z * pxgMat33Get(M, 2u, 1u);
    const float czz = invD.z * pxgMat33Get(M, 2u, 2u);

    PxgMat33 mIInv = M;
    pxgMat33Set(mIInv, 0u, 0u, axx * pxgMat33Get(M, 0u, 0u) + byx * pxgMat33Get(M, 1u, 0u) +
        czx * pxgMat33Get(M, 2u, 0u));
    pxgMat33Set(mIInv, 1u, 1u, axy * pxgMat33Get(M, 0u, 1u) + byy * pxgMat33Get(M, 1u, 1u) +
        czy * pxgMat33Get(M, 2u, 1u));
    pxgMat33Set(mIInv, 2u, 2u, axz * pxgMat33Get(M, 0u, 2u) + byz * pxgMat33Get(M, 1u, 2u) +
        czz * pxgMat33Get(M, 2u, 2u));

    const float m01 = axx * pxgMat33Get(M, 0u, 1u) + byx * pxgMat33Get(M, 1u, 1u) +
        czx * pxgMat33Get(M, 2u, 1u);
    pxgMat33Set(mIInv, 1u, 0u, m01);
    pxgMat33Set(mIInv, 0u, 1u, m01);

    const float m02 = axx * pxgMat33Get(M, 0u, 2u) + byx * pxgMat33Get(M, 1u, 2u) +
        czx * pxgMat33Get(M, 2u, 2u);
    pxgMat33Set(mIInv, 2u, 0u, m02);
    pxgMat33Set(mIInv, 0u, 2u, m02);

    const float m12 = axy * pxgMat33Get(M, 0u, 2u) + byy * pxgMat33Get(M, 1u, 2u) +
        czy * pxgMat33Get(M, 2u, 2u);
    pxgMat33Set(mIInv, 2u, 1u, m12);
    pxgMat33Set(mIInv, 1u, 2u, m12);

    return mIInv;
}

// ---------------------------------------------------------------------------
// PxAlignedTransform mirror (AlignedTransform.h / AlignedQuat.h).

struct PxgScAlignedTransform
{
    float4 q;
    float4 p;
};

PxgScAlignedTransform pxgScAlignedTransform(float4 q, float4 p)
{
    PxgScAlignedTransform t;
    t.q = q;
    t.p = p;
    return t;
}

PxgScAlignedTransform pxgScAlignedFromTransform(PxgTransform t)
{
    return pxgScAlignedTransform(float4(t.q.x, t.q.y, t.q.z, t.q.w),
        float4(t.p.x, t.p.y, t.p.z, 0.0f));
}

PxgTransform pxgScAlignedToTransform(PxgScAlignedTransform t)
{
    return pxgTransform(pxgQuat(t.q.x, t.q.y, t.q.z, t.q.w), pxgVec3(t.p.x, t.p.y, t.p.z));
}

// PxAlignedQuat::rotate(const float4&)
float4 pxgScAlignedQuatRotate(float4 q, float4 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    const float dot2 = (q.x * vx + q.y * vy + q.z * vz);
    return float4(
        (vx * w2 + (q.y * vz - q.z * vy) * q.w + q.x * dot2),
        (vy * w2 + (q.z * vx - q.x * vz) * q.w + q.y * dot2),
        (vz * w2 + (q.x * vy - q.y * vx) * q.w + q.z * dot2),
        0.0f);
}

// PxAlignedQuat::rotateInv(const float4&)
float4 pxgScAlignedQuatRotateInv(float4 q, float4 v)
{
    const float vx = 2.0f * v.x;
    const float vy = 2.0f * v.y;
    const float vz = 2.0f * v.z;
    const float w2 = q.w * q.w - 0.5f;
    const float dot2 = (q.x * vx + q.y * vy + q.z * vz);
    return float4(
        (vx * w2 - (q.y * vz - q.z * vy) * q.w + q.x * dot2),
        (vy * w2 - (q.z * vx - q.x * vz) * q.w + q.y * dot2),
        (vz * w2 - (q.x * vy - q.y * vx) * q.w + q.z * dot2),
        0.0f);
}

// PxAlignedQuat::operator*
float4 pxgScAlignedQuatMul(float4 a, float4 b)
{
    return float4(
        a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z,
        a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
        a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z);
}

// PxAlignedTransform::transform(const PxAlignedTransform& src)
PxgScAlignedTransform pxgScAlignedTransformMul(PxgScAlignedTransform a, PxgScAlignedTransform b)
{
    return pxgScAlignedTransform(pxgScAlignedQuatMul(a.q, b.q), pxgScAlignedQuatRotate(a.q, b.p) + a.p);
}

PxgScAlignedTransform pxgScAlignedTransformInverse(PxgScAlignedTransform t)
{
    const float4 conj = float4(-t.q.x, -t.q.y, -t.q.z, t.q.w);
    return pxgScAlignedTransform(conj,
        pxgScAlignedQuatRotateInv(t.q, float4(-t.p.x, -t.p.y, -t.p.z, -t.p.w)));
}

bool pxgScAlignedTransformEqual(PxgScAlignedTransform a, PxgScAlignedTransform b)
{
    return a.p.x == b.p.x && a.p.y == b.p.y && a.p.z == b.p.z &&
        a.q.x == b.q.x && a.q.y == b.q.y && a.q.z == b.q.z && a.q.w == b.q.w;
}

float4 pxgScAsFloat4(uint4 v)
{
    return float4(asfloat(v.x), asfloat(v.y), asfloat(v.z), asfloat(v.w));
}

uint4 pxgScShfl4(uint4 v, uint lane)
{
    return uint4(pxgShfl(v.x, lane), pxgShfl(v.y, lane), pxgShfl(v.z, lane), pxgShfl(v.w, lane));
}

// ---------------------------------------------------------------------------
// copy.cuh warpCopy<T>. `lane` is threadIdx.x & (WARP_SIZE - 1).

#if !PXG_WGSL
void pxgScWarpCopyU32(uint* dest, uint* source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

void pxgScWarpCopyU32Value(uint* dest, uint value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = value;
}

void pxgScWarpCopyU32x2(uint2* dest, uint2* source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 8u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

void pxgScWarpCopyU32x2Value(uint2* dest, uint2 value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 8u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = value;
}

void pxgScWarpCopyU32x4(uint4* dest, uint4* source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 16u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

void pxgScWarpCopyU32x4Value(uint4* dest, uint4 value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 16u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = value;
}

void pxgScWarpCopyF32(float* dest, float* source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

void pxgScWarpCopyF32Value(float* dest, float value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        dest[i] = value;
}
#endif

// ---------------------------------------------------------------------------
// updateBodiesLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodiesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgNewBodiesDesc* scDesc)
{
    uint4* gBodySim = (uint4*)scDesc->mNewBodySim;
    const uint totalNbBodies = scDesc->mNbNewBodies;
    uint4* gBodySimPool = (uint4*)scDesc->mBodySimBufferDeviceData;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;
    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint index = idx & 15u;
    const uint stride = (blockDimX * gridDimX) / 16u;

    // 16 lanes read one PxgBodySim (14 uint4); the loop guard is wave-uniform
    // so the ballot and the shuffle stay convergent.
    for (uint i = idx / 16u; ; i += stride)
    {
        if (!WaveActiveAnyTrue(i < totalNbBodies))
            break;

        const bool inRange = (i < totalNbBodies) && (index < PXG_SC_BODY_SIM_UINT4_SIZE);

        uint4 data = uint4(0u, 0u, 0u, 0u);
        if (inRange)
            data = gBodySim[i * PXG_SC_BODY_SIM_UINT4_SIZE + index];

        const uint bodyIndex = pxgShfl(data.w, (lane & 16u) | PXG_SC_BODY_SIM_BODYSIM_INDEX_IND);

        if (inRange)
            gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE + index] = data;
    }
}
#endif

// ---------------------------------------------------------------------------
// updateBodiesLaunchDirectAPI

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodiesLaunchDirectAPI(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgNewBodiesDesc* scDesc)
{
    uint4* gBodySim = (uint4*)scDesc->mNewBodySim;
    const uint totalNbBodies = scDesc->mNbNewBodies;
    uint4* gBodySimPool = (uint4*)scDesc->mBodySimBufferDeviceData;
    PxgBodySimVelocities* gPrevVelocities = scDesc->mPrevVelocitiesBuffer;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;
    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint index = idx & 15u;
    const uint stride = (blockDimX * gridDimX) / 16u;

    for (uint i = idx / 16u; ; i += stride)
    {
        if (!WaveActiveAnyTrue(i < totalNbBodies))
            break;

        const bool inRange = (i < totalNbBodies) && (index < PXG_SC_BODY_SIM_UINT4_SIZE);

        uint4 data = uint4(0u, 0u, 0u, 0u);
        if (inRange)
            data = gBodySim[i * PXG_SC_BODY_SIM_UINT4_SIZE + index];

        const uint bodyIndex = pxgShfl(data.w, (lane & 16u) | PXG_SC_BODY_SIM_BODYSIM_INDEX_IND);
        const uint internalFlags = pxgShfl(data.y, (lane & 16u) | PXG_SC_BODY_SIM_FLAGS_IND);

        // The first-copy flag is also written to persistent GPU memory, but
        // only the update flag is tested here (the CPU resets it).
        const bool firstTransfer = (internalFlags & PXG_SC_RB_FIRST_BODY_COPY_GPU) != 0u;
        const bool copyVel = (internalFlags & PXG_SC_RB_VELOCITY_COPY_GPU) != 0u;

        // Lane 0 needs the previous body2World / body2Actor before any lane
        // writes the pool, and the new body2Actor afterwards. The new value is
        // the source data of lanes 9 and 10, so broadcast it instead of
        // reading back what those lanes just wrote.
        PxgScAlignedTransform body2World;
        PxgScAlignedTransform oldBody2Actor;
        if (inRange && index == 0u && !firstTransfer)
        {
            body2World = *((PxgScAlignedTransform*)&gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE +
                PXG_SC_BODY_SIM_BODY2WORLD_IND]);
            oldBody2Actor = *((PxgScAlignedTransform*)&gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE +
                PXG_SC_BODY_SIM_BODY2ACTOR_IND]);
        }

        const uint4 newBody2ActorLo = pxgScShfl4(data, (lane & 16u) | 9u);
        const uint4 newBody2ActorHi = pxgScShfl4(data, (lane & 16u) | 10u);

        if (inRange)
        {
            if (firstTransfer)
            {
                gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE + index] = data;

                // For new bodies, initialise the previous velocity to the
                // initial velocity so the first acceleration is correct.
                if (index == 0u && gPrevVelocities != nullptr)
                    gPrevVelocities[bodyIndex].linearVelocity = pxgScAsFloat4(data);
                else if (index == 1u && gPrevVelocities != nullptr)
                    gPrevVelocities[bodyIndex].angularVelocity = pxgScAsFloat4(data);
            }
            else if (index < PXG_SC_BODY_SIM_SIZE_WITHOUT_ACCELERATION)
            {
                // Lane 0 owns the two body2World slots; every other lane owns
                // its own slot, so no two lanes write the same uint4.
                const bool ownsBody2World = (index == PXG_SC_BODY_SIM_BODY2WORLD_IND) ||
                    (index == PXG_SC_BODY_SIM_BODY2WORLD_IND + 1u);

                if (!ownsBody2World)
                {
                    // Keep linear and angular velocity intact, but copy
                    // inverseMass and the penetration bias.
                    if (index < PXG_SC_BODY_SIM_MAX_LIN_VEL_IND && !copyVel)
                        gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE + index].w = data.w;
                    else
                        gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE + index] = data;
                }
            }
        }

        if (inRange && index == 0u && !firstTransfer)
        {
            const PxgScAlignedTransform newBody2Actor = pxgScAlignedTransform(
                float4(asfloat(newBody2ActorLo.x), asfloat(newBody2ActorLo.y), asfloat(newBody2ActorLo.z),
                    asfloat(newBody2ActorLo.w)),
                float4(asfloat(newBody2ActorHi.x), asfloat(newBody2ActorHi.y), asfloat(newBody2ActorHi.z),
                    asfloat(newBody2ActorHi.w)));

            // Recalculate body2world with the new body2actor.
            if (!pxgScAlignedTransformEqual(oldBody2Actor, newBody2Actor))
            {
                const PxgScAlignedTransform actor2World =
                    pxgScAlignedTransformMul(body2World, pxgScAlignedTransformInverse(oldBody2Actor));
                body2World = pxgScAlignedTransformMul(actor2World, newBody2Actor);
            }

            *((PxgScAlignedTransform*)&gBodySimPool[bodyIndex * PXG_SC_BODY_SIM_UINT4_SIZE +
                PXG_SC_BODY_SIM_BODY2WORLD_IND]) = body2World;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// updateShapesLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void updateShapesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgNewShapeSim* newShapeSimsBufferDeviceData, PxgScShapeSim* shapeSimsBufferDeviceData,
    uint nbNewShapes)
{
    const uint startIndex = groupThreadId.x + groupId.x * blockDimX;

    for (uint idx = startIndex; idx < nbNewShapes; idx += blockDimX * gridDimX)
    {
        const PxgNewShapeSim src = newShapeSimsBufferDeviceData[idx];
        const PxgTransform pose = src.mTransform;
        const PxBounds3Mirror bounds = src.mLocalBounds;
        const uint elementIndex = src.mElementIndex;
        const PxgNodeIndex nodeIndex = src.mBodySimIndex;
        const uint hullDataIndex = src.mHullDataIndex;
        const uint16_t shapeFlags = src.mShapeFlags;
        const uint16_t shapeType = src.mShapeType;

        // Write the fields individually: the reference stores seven members and
        // leaves the struct padding alone.
        PxgScShapeSim* dst = &shapeSimsBufferDeviceData[elementIndex];
        dst->mTransform = pose;
        dst->mLocalBounds = bounds;
        dst->mBodySimIndex = nodeIndex;
        dst->mHullDataIndex = hullDataIndex;
        dst->mShapeFlags = shapeFlags;
        dst->mShapeType = shapeType;
    }
}
#endif

// ---------------------------------------------------------------------------
// newArticulationsLaunch: one warp per articulation.

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void newArticulationsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint blockDimY,
    PxgUpdateArticulationDesc* scDesc, float* dofData)
{
    PxgArticulationLink* gNewLinks = scDesc->mNewLinks;
    PxgArticulationLinkProp* gNewLinkProps = scDesc->mNewLinkProps;
    float* gNewLinkWakeCounters = scDesc->mNewLinkWakeCounters;
    PxgSpatialVector* gNewLinkAccels = scDesc->mNewLinkExtAccels;
    uint* gNewLinkParents = scDesc->mNewLinkParents;
    uint64_t* gNewLinkChildren = scDesc->mNewLinkChildren;
    PxgTransform* gNewLinkBody2Worlds = scDesc->mNewLinkBody2Worlds;
    PxgTransform* gNewLinkBody2Actors = scDesc->mNewLinkBody2Actors;

    DyArticulationJointCore* gNewJointCore = scDesc->mNewJointCores;
    DyArticulationJointCoreData* gNewJointData = scDesc->mNewJointData;

    // Flattened new joint/link/tendon/attachment array for all new
    // articulations; each new articulation indexes into it.
    PxgArticulationSimUpdate* gLinkIndex = scDesc->mIndicesOffset;

    PxgArticulation* gArticulations = scDesc->mArticulationPool;
    PxgSolverBodySleepData* gArticulationSleepData = scDesc->mArticulationSleepDataPool;

    const uint nbArticulations = scDesc->mNbNewArticulations;

    const uint globalWarpIndex = groupId.x * blockDimY + groupThreadId.y;

    if (globalWarpIndex >= nbArticulations)
        return;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    // The reference stages the articulation through __shared__; the bytes are
    // identical, so read it straight from global memory.
    PxgArticulation* newArticulation = pxgScArticulationAt(scDesc->mNewArticulations, globalWarpIndex);

    const PxgArticulationData msArtiData = newArticulation->data;
    const uint articulationIndex = msArtiData.index;

    // Copy the articulation header to persistent global memory.
    pxgScWarpCopyU32((uint*)pxgScArticulationAt(gArticulations, articulationIndex), (uint*)newArticulation,
        PXG_SC_ARTICULATION_BYTES, lane);

    pxgScWarpCopyU32Value((uint*)&gArticulationSleepData[articulationIndex], 0u,
        PXG_SC_SOLVER_BODY_SLEEP_DATA_BYTES, lane);

    const uint nbLinks = uint(msArtiData.numLinks);

    // nbLinks is the same as nbJoints; the base link has no joint.
    const PxgArticulationSimUpdate update = gLinkIndex[globalWarpIndex];
    const uint startIndex = update.linkStartIndex;
    const uint dofStartIndex = update.dofDataStartIndex;
    const uint spatialTendonStartIndex = update.spatialTendonStartIndex;
    const uint fixedTendonStartIndex = update.fixedTendonStartIndex;

    const uint dirtyFlags = update.dirtyFlags;

    // Each PxgArticulationLink is 80 bytes, each thread reads 16 bytes.
    pxgScWarpCopyU32x4((uint4*)newArticulation->links, (uint4*)&gNewLinks[startIndex],
        PXG_SC_ARTICULATION_LINK_BYTES * nbLinks, lane);

    // Read the wake counter for each link.
    pxgScWarpCopyF32(newArticulation->linkWakeCounters, &gNewLinkWakeCounters[startIndex],
        4u * nbLinks, lane);

    pxgScWarpCopyU32x4((uint4*)newArticulation->linkProps, (uint4*)&gNewLinkProps[startIndex],
        PXG_SC_UINT4_BYTES * nbLinks, lane);

    pxgScWarpCopyU32(newArticulation->parents, &gNewLinkParents[startIndex], 4u * nbLinks,
        lane);

    pxgScWarpCopyU32((uint*)newArticulation->children, (uint*)&gNewLinkChildren[startIndex],
        8u * nbLinks, lane);

    // Each PxTransform is 28 bytes, each thread reads 4 bytes.
    pxgScWarpCopyU32((uint*)newArticulation->linkBody2Worlds, (uint*)&gNewLinkBody2Worlds[startIndex],
        28u * nbLinks, lane);

    pxgScWarpCopyU32((uint*)newArticulation->linkBody2Actors, (uint*)&gNewLinkBody2Actors[startIndex],
        28u * nbLinks, lane);

    // Each ArticulationJointCore is 544 bytes, each thread reads 16 bytes.
    pxgScWarpCopyU32x4((uint4*)newArticulation->joints, (uint4*)&gNewJointCore[startIndex],
        PXG_SC_ARTICULATION_JOINT_CORE_BYTES * nbLinks, lane);

    // Each ArticulationJointCoreData is 8 bytes, each thread reads 4 bytes.
    pxgScWarpCopyU32((uint*)newArticulation->jointData, (uint*)&gNewJointData[startIndex],
        PXG_SC_ARTICULATION_JOINT_CORE_DATA_BYTES * nbLinks, lane);

    // Copy the spatial tendons.
    {
        const uint nbSpatialTendons = uint(msArtiData.numSpatialTendons);

        PxGpuSpatialTendonData* spatialTendonParams = scDesc->mNewSpatialTendonParamsPool;
        PxgArticulationTendon* spatialTendons = scDesc->mNewSpatialTendonPool;

        PxgArticulationTendonElementFixedData* fixedData = scDesc->mNewAttachmentFixedPool;
        PxGpuTendonAttachmentData* modData = scDesc->mNewAttachmentModPool;
        uint* tendonAttachmentRemap = scDesc->mNewTendonAttachmentRemapPool;

        const uint endIndex = spatialTendonStartIndex + nbSpatialTendons;

        for (uint i = spatialTendonStartIndex; i < endIndex; ++i)
        {
            const PxgArticulationTendon tendon = spatialTendons[i];
            const uint attachmentStartIndex = tendonAttachmentRemap[i];

            // Each PxgArticulationTendonElementFixedData has 16 bytes.
            pxgScWarpCopyU32x4((uint4*)tendon.mFixedElements, (uint4*)&fixedData[attachmentStartIndex],
                PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES * tendon.mNbElements, lane);
            // Each PxGpuTendonAttachmentData has 32 bytes.
            pxgScWarpCopyU32x4((uint4*)tendon.mModElements, (uint4*)&modData[attachmentStartIndex],
                PXG_SC_TENDON_ATTACHMENT_DATA_BYTES * tendon.mNbElements, lane);
        }

        pxgScWarpCopyU32((uint*)newArticulation->spatialTendons,
            (uint*)&spatialTendons[spatialTendonStartIndex],
            PXG_SC_ARTICULATION_TENDON_BYTES * nbSpatialTendons, lane);
        pxgScWarpCopyU32x4((uint4*)newArticulation->spatialTendonParams,
            (uint4*)&spatialTendonParams[spatialTendonStartIndex],
            PXG_SC_SPATIAL_TENDON_DATA_BYTES * nbSpatialTendons, lane);
    }

    // Copy the fixed tendons.
    {
        const uint nbFixedTendons = uint(msArtiData.numFixedTendons);

        PxGpuFixedTendonData* fixedTendonParams = scDesc->mNewFixedTendonParamsPool;
        PxgArticulationTendon* fixedTendons = scDesc->mNewFixedTendonPool;

        PxgArticulationTendonElementFixedData* tendonFixed = scDesc->mNewTendonJointFixedPool;
        uint* tendonToTendonJointRemap = scDesc->mNewTendonTendonJointRemapPool;
        PxGpuTendonJointCoefficientData* tendonCoefficient = scDesc->mNewTendonJointCoefficientPool;

        const uint endIndex = fixedTendonStartIndex + nbFixedTendons;

        for (uint i = fixedTendonStartIndex; i < endIndex; ++i)
        {
            const PxgArticulationTendon tendon = fixedTendons[i];
            const uint tendonJointStartIndex = tendonToTendonJointRemap[i];

            // Each PxgArticulationTendonElementFixedData has 16 bytes.
            pxgScWarpCopyU32x4((uint4*)tendon.mFixedElements, (uint4*)&tendonFixed[tendonJointStartIndex],
                PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES * tendon.mNbElements, lane);
            // Each PxGpuTendonJointCoefficientData is 16 bytes.
            pxgScWarpCopyU32x2((uint2*)tendon.mModElements,
                (uint2*)&tendonCoefficient[tendonJointStartIndex],
                PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES * tendon.mNbElements, lane);
        }

        pxgScWarpCopyU32((uint*)newArticulation->fixedTendons,
            (uint*)&fixedTendons[fixedTendonStartIndex],
            PXG_SC_ARTICULATION_TENDON_BYTES * nbFixedTendons, lane);
        pxgScWarpCopyU32x4((uint4*)newArticulation->fixedTendonParams,
            (uint4*)&fixedTendonParams[fixedTendonStartIndex],
            PXG_SC_FIXED_TENDON_DATA_BYTES * nbFixedTendons, lane);
    }

    pxgScWarpCopyU32x4((uint4*)newArticulation->mimicJointCores,
        (uint4*)&scDesc->mNewArticulationMimicJointPool[update.mimicJointStartIndex],
        PXG_SC_MIMIC_JOINT_CORE_BYTES * uint(msArtiData.numMimicJoints), lane);

    pxgScWarpCopyU32((uint*)newArticulation->pathToRoot,
        (uint*)&scDesc->mNewPathToRootPool[update.pathToRootIndex],
        4u * uint(msArtiData.numPathToRoots), lane);

    // Initialise the articulation link data to zero. Cm::UnAlignedSpatialVector
    // is not guaranteed 8-byte aligned, so it is cleared as uint.
    {
        uint* c0 = (uint*)newArticulation->motionVelocities;
        uint* c1 = (uint*)newArticulation->motionAccelerations;
        uint2* c2 = (uint2*)newArticulation->coriolisVectors;

        const uint vectorBytes = PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks;

        pxgScWarpCopyU32Value(c0, 0u, vectorBytes, lane);
        pxgScWarpCopyU32Value(c1, 0u, vectorBytes, lane);
        pxgScWarpCopyU32x2Value(c2, uint2(0u, 0u), vectorBytes, lane);

        // Zero the sleep data for each link.
        pxgScWarpCopyU32x4Value((uint4*)newArticulation->linkSleepData, uint4(0u, 0u, 0u, 0u),
            PXG_SC_ARTICULATION_LINK_SLEEP_DATA_BYTES * nbLinks, lane);
    }

    // Initialise the joint data to zero.
    const uint totalSize = 4u * uint(msArtiData.numJointDofs);

    float* jv = newArticulation->jointVelocities;
    float* jp = newArticulation->jointPositions;
    float* jf = newArticulation->jointForce;
    float* jtp = newArticulation->jointTargetPositions;
    float* jtv = newArticulation->jointTargetVelocities;

    const float zero = 0.0f;

    // Now see whether any dof data needed updating.
    const uint numDofs = uint(msArtiData.numJointDofs);

    uint offset = dofStartIndex;

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u)
    {
        pxgScWarpCopyF32(newArticulation->jointPositions, dofData + offset, 4u * numDofs,
            lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyF32Value(jp, zero, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_VELOCITIES) != 0u)
    {
        pxgScWarpCopyF32(newArticulation->jointVelocities, dofData + offset, 4u * numDofs,
            lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyF32Value(jv, zero, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_FORCES) != 0u)
    {
        pxgScWarpCopyF32(newArticulation->jointForce, dofData + offset, 4u * numDofs, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyF32Value(jf, zero, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_POS) != 0u)
    {
        pxgScWarpCopyF32(newArticulation->jointTargetPositions, dofData + offset,
            4u * numDofs, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyF32Value(jtp, zero, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_VEL) != 0u)
    {
        pxgScWarpCopyF32(newArticulation->jointTargetVelocities, dofData + offset,
            4u * numDofs, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyF32Value(jtv, zero, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_EXT_ACCEL) != 0u)
    {
        pxgScWarpCopyU32x2((uint2*)newArticulation->externalAccelerations,
            (uint2*)&gNewLinkAccels[startIndex], PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks, lane);
    }
    else
    {
        pxgScWarpCopyU32x2Value((uint2*)newArticulation->externalAccelerations, uint2(0u, 0u),
            PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks, lane);
    }
}
#endif

// ---------------------------------------------------------------------------
// updateArticulationsLaunch: one warp per articulation.

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void updateArticulationsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint blockDimY,
    PxgUpdateArticulationDesc* scDesc, PxgArticulationSimUpdate* simUpdates, uint nbSimUpdates,
    float* dofData, bool directAPI)
{
    DyArticulationJointCore* gNewJointCore = scDesc->mNewJointCores;
    DyArticulationJointCoreData* gNewJointData = scDesc->mNewJointData;
    PxgArticulationLink* gNewLinks = scDesc->mNewLinks;
    float* gNewLinkWakeCounters = scDesc->mNewLinkWakeCounters;
    PxgSpatialVector* gNewLinkAccels = scDesc->mNewLinkExtAccels;
    PxgArticulationLinkProp* gNewLinkProps = scDesc->mNewLinkProps;
    uint* gNewLinkParents = scDesc->mNewLinkParents;
    uint64_t* gNewLinkChildren = scDesc->mNewLinkChildren;
    PxgTransform* gNewLinkBody2Worlds = scDesc->mNewLinkBody2Worlds;
    PxgTransform* gNewLinkBody2Actors = scDesc->mNewLinkBody2Actors;

    const uint globalWarpIndex = groupThreadId.y + blockDimY * groupId.x;

    if (globalWarpIndex >= nbSimUpdates)
        return;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    // The reference copies the update into __shared__ first because it lives in
    // mapped host memory; the values are the same read straight from global.
    const PxgArticulationSimUpdate msUpdate = simUpdates[globalWarpIndex];
    const uint flags = msUpdate.dirtyFlags;
    const uint articIndex = msUpdate.articulationIndex;

    PxgArticulation* msArticulation = pxgScArticulationAt(scDesc->mArticulationPool, articIndex);

    const uint nbLinks = uint(msArticulation->data.numLinks);

    if ((flags & PXG_SC_ARTI_DIRTY_JOINTS) != 0u)
    {
        // Each ArticulationJointCore is 544 bytes, each thread reads 16 bytes.
        pxgScWarpCopyU32x4((uint4*)msArticulation->joints, (uint4*)&gNewJointCore[msUpdate.linkStartIndex],
            PXG_SC_ARTICULATION_JOINT_CORE_BYTES * nbLinks, lane);

        // Each ArticulationJointCoreData is 8 bytes, each thread reads 4 bytes.
        pxgScWarpCopyU32((uint*)msArticulation->jointData, (uint*)&gNewJointData[msUpdate.linkStartIndex],
            PXG_SC_ARTICULATION_JOINT_CORE_DATA_BYTES * nbLinks, lane);
    }

    if ((flags & PXG_SC_ARTI_DIRTY_MIMIC_JOINT) != 0u)
    {
        const uint mimicJointStartIndex = msUpdate.mimicJointStartIndex;
        DyArticulationMimicJointCore* mimicJointCores =
            &scDesc->mNewArticulationMimicJointPool[mimicJointStartIndex];

        const uint nbMimicJoints = uint(msArticulation->data.numMimicJoints);

        // Each ArticulationMimicJointCore is 32 bytes, each thread reads 16.
        pxgScWarpCopyU32x4((uint4*)msArticulation->mimicJointCores, (uint4*)mimicJointCores,
            PXG_SC_MIMIC_JOINT_CORE_BYTES * nbMimicJoints, lane);
    }

    // Only write tendon / tendon joints if the direct-GPU API is off.
    if (!directAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_SPATIAL_TENDON) != 0u)
        {
            const uint spatialTendonStartIndex = msUpdate.spatialTendonStartIndex;
            PxGpuSpatialTendonData* spatialTendonParams =
                &scDesc->mNewSpatialTendonParamsPool[spatialTendonStartIndex];

            const uint nbSpatialTendons = uint(msArticulation->data.numSpatialTendons);

            // Each tendon param is 16 bytes, each thread reads 16 bytes.
            pxgScWarpCopyU32x4((uint4*)msArticulation->spatialTendonParams, (uint4*)spatialTendonParams,
                PXG_SC_SPATIAL_TENDON_DATA_BYTES * nbSpatialTendons, lane);
        }

        if ((flags & PXG_SC_ARTI_DIRTY_SPATIAL_TENDON_ATTACHMENT) != 0u)
        {
            const uint spatialTendonAttachmentStartIndex = msUpdate.spatialTendonAttachmentStartIndex;

            PxGpuTendonAttachmentData* modData =
                &scDesc->mNewAttachmentModPool[spatialTendonAttachmentStartIndex];

            const uint nbSpatialTendons = uint(msArticulation->data.numSpatialTendons);

            uint index = 0u;
            for (uint i = 0u; i < nbSpatialTendons; ++i)
            {
                const PxgArticulationTendon tendon = msArticulation->spatialTendons[i];
                const uint nbElements = tendon.mNbElements;
                // Each PxGpuTendonAttachmentData is 32 bytes, each thread reads 16.
                pxgScWarpCopyU32x4((uint4*)tendon.mModElements, (uint4*)&modData[index],
                    PXG_SC_TENDON_ATTACHMENT_DATA_BYTES * nbElements, lane);

                index += nbElements;
            }
        }

        if ((flags & PXG_SC_ARTI_DIRTY_FIXED_TENDON) != 0u)
        {
            const uint fixedTendonStartIndex = msUpdate.fixedTendonStartIndex;
            PxGpuFixedTendonData* fixedTendonParams =
                &scDesc->mNewFixedTendonParamsPool[fixedTendonStartIndex];

            const uint nbFixedTendons = uint(msArticulation->data.numFixedTendons);

            // Each tendon param is 32 bytes, each thread reads 16 bytes.
            pxgScWarpCopyU32x4((uint4*)msArticulation->fixedTendonParams, (uint4*)fixedTendonParams,
                PXG_SC_FIXED_TENDON_DATA_BYTES * nbFixedTendons, lane);
        }

        if ((flags & PXG_SC_ARTI_DIRTY_FIXED_TENDON_JOINT) != 0u)
        {
            const uint fixedTendonJointStartIndex = msUpdate.fixedTendonJointStartIndex;

            PxGpuTendonJointCoefficientData* coefficientData =
                &scDesc->mNewTendonJointCoefficientPool[fixedTendonJointStartIndex];

            const uint nbFixedTendons = uint(msArticulation->data.numFixedTendons);
            uint index = 0u;
            for (uint i = 0u; i < nbFixedTendons; ++i)
            {
                const PxgArticulationTendon tendon = msArticulation->fixedTendons[i];
                const uint nbElements = tendon.mNbElements;
                // Each PxGpuTendonJointCoefficientData is 16 bytes, each thread reads 8.
                pxgScWarpCopyU32x2((uint2*)tendon.mModElements, (uint2*)&coefficientData[index],
                    PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES * nbElements, lane);

                index += nbElements;
            }
        }
    }

    if (((flags & PXG_SC_ARTI_DIRTY_LINKS) != 0u) || ((flags & PXG_SC_ARTI_DIRTY_ROOT_VELOCITIES) != 0u))
    {
        // Each PxgArticulationLink is 80 bytes, each thread reads 16 bytes.
        pxgScWarpCopyU32x4((uint4*)msArticulation->links, (uint4*)&gNewLinks[msUpdate.linkStartIndex],
            PXG_SC_ARTICULATION_LINK_BYTES * nbLinks, lane);

        if ((flags & PXG_SC_ARTI_DIRTY_LINKS) != 0u)
        {
            // Copy link properties.
            pxgScWarpCopyU32x4((uint4*)msArticulation->linkProps,
                (uint4*)&gNewLinkProps[msUpdate.linkStartIndex], PXG_SC_UINT4_BYTES * nbLinks, lane);

            // Read link parent.
            pxgScWarpCopyU32(msArticulation->parents, &gNewLinkParents[msUpdate.linkStartIndex],
                4u * nbLinks, lane);

            pxgScWarpCopyU32((uint*)msArticulation->children,
                (uint*)&gNewLinkChildren[msUpdate.linkStartIndex], 8u * nbLinks, lane);

            // We update all body2Worlds to a potentially updated CMassLocalPose.
            if (directAPI)
            {
                // This should be flag-guarded because it is a lot of work, but
                // the information is lost in the layers below, which just mark
                // the entire body dirty.
                for (uint linkIndex = lane; linkIndex < nbLinks; linkIndex += PXG_WARP_SIZE)
                {
                    const PxgTransform oldBody2Actor = msArticulation->linkBody2Actors[linkIndex];
                    const PxgTransform newBody2Actor = gNewLinkBody2Actors[msUpdate.linkStartIndex + linkIndex];

                    if (!pxgScTransformEqual(oldBody2Actor, newBody2Actor))
                    {
                        const PxgTransform actor2World = pxgTransformMul(
                            msArticulation->linkBody2Worlds[linkIndex], pxgTransformInverse(oldBody2Actor));
                        msArticulation->linkBody2Worlds[linkIndex] =
                            pxgTransformMul(actor2World, newBody2Actor);
                    }
                }
            }
            else
            {
                // Read link body2World. Each PxTransform is 28 bytes, each
                // thread reads 4 bytes.
                pxgScWarpCopyU32((uint*)msArticulation->linkBody2Worlds,
                    (uint*)&gNewLinkBody2Worlds[msUpdate.linkStartIndex], 28u * nbLinks,
                    lane);
            }

            // Read link body2actor.
            pxgScWarpCopyU32((uint*)msArticulation->linkBody2Actors,
                (uint*)&gNewLinkBody2Actors[msUpdate.linkStartIndex], 28u * nbLinks,
                lane);
        }
    }
    // updateKinematic now writes directly into the persistent data, so this
    // guard is still needed.
    else if (((flags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u) && !directAPI)
    {
        // If we didn't update links but did update positions, we still need to
        // read the link poses in.
        pxgScWarpCopyU32((uint*)msArticulation->linkBody2Worlds,
            (uint*)&gNewLinkBody2Worlds[msUpdate.linkStartIndex], 28u * nbLinks, lane);
    }

    uint offset = msUpdate.dofDataStartIndex;
    const uint numDofs = uint(msArticulation->data.numJointDofs);

    // Only write joint state / forces if the direct-GPU API is off.
    if (!directAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u)
        {
            pxgScWarpCopyF32(msArticulation->jointPositions, dofData + offset, 4u * numDofs,
                lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_VELOCITIES) != 0u)
        {
            pxgScWarpCopyF32(msArticulation->jointVelocities, dofData + offset,
                4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_FORCES) != 0u)
        {
            pxgScWarpCopyF32(msArticulation->jointForce, dofData + offset, 4u * numDofs,
                lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_POS) != 0u)
        {
            pxgScWarpCopyF32(msArticulation->jointTargetPositions, dofData + offset,
                4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_VEL) != 0u)
        {
            pxgScWarpCopyF32(msArticulation->jointTargetVelocities, dofData + offset,
                4u * numDofs, lane);
            offset += numDofs;
        }
    }

    // This is state, but it cannot be set / got from the direct-GPU API yet.
    if ((flags & PXG_SC_ARTI_DIRTY_WAKECOUNTER) != 0u)
    {
        pxgScWarpCopyF32(msArticulation->linkWakeCounters, &gNewLinkWakeCounters[msUpdate.linkStartIndex],
            4u * nbLinks, lane);
    }

    if ((flags & PXG_SC_ARTI_DIRTY_USER_FLAGS) != 0u)
    {
        scDesc->mArticulationPool[articIndex].data.flags = msUpdate.userFlags;
        scDesc->mArticulationPool[articIndex].data.confiDirty = 1u;
    }

    if (!directAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_EXT_ACCEL) != 0u)
        {
            pxgScWarpCopyU32x2((uint2*)msArticulation->externalAccelerations,
                (uint2*)&gNewLinkAccels[msUpdate.linkStartIndex], PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks,
                lane);
        }
    }

    // Only forces dirty means the configuration is *not* dirty; any other state
    // forces a complete recreation of the articulation block data format.
    scDesc->mArticulationPool[articIndex].data.updateDirty =
        flags & (~(PXG_SC_ARTI_DIRTY_FORCES | PXG_SC_ARTI_IN_DIRTY_LIST));
}
#endif

// ---------------------------------------------------------------------------
// updateBodyExternalVelocitiesLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodyExternalVelocitiesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgUpdatedBodiesDesc* scDesc)
{
    PxgBodySim* gBodySim = scDesc->mBodySimBufferDeviceData;
    PxgBodySimVelocityUpdate* gUpdatedBodies = scDesc->mUpdatedBodySim;
    const uint gNbBodies = scDesc->mNbUpdatedBodies;
    const uint idx = groupThreadId.x + groupId.x * blockDimX;
    for (uint i = idx; i < gNbBodies; i += blockDimX * gridDimX)
    {
        const PxgBodySimVelocityUpdate updatedBody = gUpdatedBodies[i];
        float4 linearVel = updatedBody.linearVelocityXYZ_bodySimIndexW;
        const uint bodyIndex = asuint(linearVel.w);
        const float4 originalLinearV = gBodySim[bodyIndex].linearVelocityXYZ_inverseMassW;
        linearVel.w = originalLinearV.w;
        gBodySim[bodyIndex].linearVelocityXYZ_inverseMassW = linearVel;
        gBodySim[bodyIndex].angularVelocityXYZ_maxPenBiasW = updatedBody.angularVelocityXYZ_maxPenBiasW;

        gBodySim[bodyIndex].externalLinearAcceleration = updatedBody.externalLinearAccelerationXYZ;
        gBodySim[bodyIndex].externalAngularAcceleration = updatedBody.externalAngularAccelerationXYZ;
    }
}
#endif

// ---------------------------------------------------------------------------
// updateJointsLaunch: one warp reads one PxgD6JointData.

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void updateJointsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint blockDimY,
    PxgUpdatedJointsDesc* jointDesc)
{
    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint globalWarpIndex = groupId.x * blockDimY + groupThreadId.y;

    if (groupId.y == 0u)
    {
        PxgD6JointData* cpuJointData = jointDesc->mD6RigidJointCPUPool;   // mapped memory
        PxgD6JointData* gpuJointData = jointDesc->mD6RigidJointGPUPool;   // device memory

        PxgConstraintPrePrep* cpuJointPrePrep = jointDesc->mD6RigidJointPrePrepCPUPool;
        PxgConstraintPrePrep* gpuJointPrePrep = jointDesc->mD6RigidJointPrePrepGPUPool;

        uint* updateJointIndices = jointDesc->mUpdatedRigidJointIndices;
        const uint nbUpdatedJoints = jointDesc->mNbUpdatedRigidJoints;

        if (globalWarpIndex < nbUpdatedJoints)
        {
            const uint jointIndex = updateJointIndices[globalWarpIndex];

            // A warp reads one PxgD6JointData (448 bytes) and one
            // PxgConstraintPrePrep (32 bytes).
            pxgScWarpCopyU32x4((uint4*)&gpuJointData[jointIndex], (uint4*)&cpuJointData[jointIndex],
                PXG_SC_D6_JOINT_DATA_BYTES, lane);

            pxgScWarpCopyU32((uint*)&gpuJointPrePrep[jointIndex], (uint*)&cpuJointPrePrep[jointIndex],
                PXG_SC_CONSTRAINT_PREPREP_BYTES, lane);
        }
    }
    else
    {
        PxgD6JointData* cpuJointData = jointDesc->mD6ArtiJointCPUPool;
        PxgD6JointData* gpuJointData = jointDesc->mD6ArtiJointGPUPool;

        PxgConstraintPrePrep* cpuJointPrePrep = jointDesc->mD6ArtiJointPrePrepCPUPool;
        PxgConstraintPrePrep* gpuJointPrePrep = jointDesc->mD6ArtiJointPrePrepGPUPool;

        uint* updateJointIndices = jointDesc->mUpdatedArtiJointIndices;
        const uint nbUpdatedArtiJoints = jointDesc->mNbUpdatedArtiJoints;

        if (globalWarpIndex < nbUpdatedArtiJoints)
        {
            const uint jointIndex = updateJointIndices[globalWarpIndex];

            pxgScWarpCopyU32x4((uint4*)&gpuJointData[jointIndex], (uint4*)&cpuJointData[jointIndex],
                PXG_SC_D6_JOINT_DATA_BYTES, lane);

            pxgScWarpCopyU32((uint*)&gpuJointPrePrep[jointIndex], (uint*)&cpuJointPrePrep[jointIndex],
                PXG_SC_CONSTRAINT_PREPREP_BYTES, lane);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Direct-GPU-API rigid body getters.

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicGlobalPose(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgTransform* data, uint* gpuIndices, PxgBodySim* bodySimBufferDeviceData, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];
        const PxgBodySim bodySim = bodySimBufferDeviceData[index];

        const PxgScAlignedTransform pose = pxgScAlignedTransformMul(
            pxgScAlignedFromTransform(bodySim.body2World),
            pxgScAlignedTransformInverse(pxgScAlignedFromTransform(bodySim.body2Actor_maxImpulseW)));

        data[globalThreadIndex] = pxgScAlignedToTransform(pose);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicLinearVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgBodySim* bodySimBufferDeviceData, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];
        const PxgBodySim bodySim = bodySimBufferDeviceData[index];

        data[globalThreadIndex] = pxgLoad3(bodySim.linearVelocityXYZ_inverseMassW);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicAngularVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgBodySim* bodySimBufferDeviceData, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];
        const PxgBodySim bodySim = bodySimBufferDeviceData[index];

        data[globalThreadIndex] = pxgLoad3(bodySim.angularVelocityXYZ_maxPenBiasW);
    }
}
#endif

// ---------------------------------------------------------------------------
// computeRigidBodyAccelerations: single source of truth for both the
// direct-GPU-API gather kernels and the CPU DMA-back path.

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeRigidBodyAccelerations(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgRigidBodyAcceleration* accelerations, PxgBodySim* bodySimBufferDeviceData,
    PxgBodySimVelocities* prevVelocities, uint nbElements, float oneOverDt)
{
    const uint index = groupThreadId.x + blockDimX * groupId.x;

    if (index < nbElements)
    {
        const PxgBodySim bodySim = bodySimBufferDeviceData[index];
        const PxgBodySimVelocities prev = prevVelocities[index];

        // Linear acceleration.
        const float4 linVel = bodySim.linearVelocityXYZ_inverseMassW;
        const float4 deltaLinVel = linVel - prev.linearVelocity;
        const float4 linAccel = deltaLinVel * oneOverDt;
        accelerations[index].linear = pxgLoad3(linAccel);

        // Angular acceleration.
        const float4 angVel = bodySim.angularVelocityXYZ_maxPenBiasW;
        const float4 deltaAngVel = angVel - prev.angularVelocity;
        const float4 angAccel = deltaAngVel * oneOverDt;
        accelerations[index].angular = pxgLoad3(angAccel);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicLinearAcceleration(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgRigidBodyAcceleration* accelerations, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];
        data[globalThreadIndex] = accelerations[index].linear;
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicAngularAcceleration(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgRigidBodyAcceleration* accelerations, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];
        data[globalThreadIndex] = accelerations[index].angular;
    }
}
#endif

// ---------------------------------------------------------------------------
// Direct-GPU-API rigid body setters.

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicGlobalPose(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgTransform* data, uint* gpuIndices, PxgUpdateActorDataDesc* updateActorDataDesc, uint nbElements,
    uint totalNumShapes)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        PxgBodySim* gBodySimPool = updateActorDataDesc->mBodySimBufferDeviceData;
        PxgNodeIndex* gRigidNodeIndices = updateActorDataDesc->mRigidNodeIndices;
        uint* gShapeIndices = updateActorDataDesc->mShapeIndices;
        PxsCachedTransformMirror* gTransformCache = updateActorDataDesc->mTransformCache;
        PxBounds3Mirror* bounds = updateActorDataDesc->mBounds;
        PxgShape* gConvexShapes = updateActorDataDesc->mShapes;
        // The descriptor declares the shared 68-byte mirror; the host array is
        // the 72-byte PxgShapeSim.
        PxgScShapeSim* gShapeSimPool = (PxgScShapeSim*)updateActorDataDesc->mShapeSimsBufferDeviceData;
        uint* updated = updateActorDataDesc->mUpdated;

        const uint index = gpuIndices[globalThreadIndex];
        const PxgTransform inputTransform = data[globalThreadIndex];

        const PxgScAlignedTransform trans = pxgScAlignedFromTransform(inputTransform);

        const PxgScAlignedTransform composed =
            pxgScAlignedTransformMul(trans, pxgScAlignedFromTransform(gBodySimPool[index].body2Actor_maxImpulseW));

        // PxAlignedTransform(p) stores p.w = 0, so writing the whole 32 bytes
        // reproduces the reference's two 16-byte stores.
        *((PxgScAlignedTransform*)&gBodySimPool[index].body2World) = composed;

        const PxgScAlignedTransform body2ActorAligned =
            pxgScAlignedFromTransform(gBodySimPool[index].body2Actor_maxImpulseW);
        const PxgTransform body2Actor = pxgTransform(
            pxgQuat(body2ActorAligned.q.x, body2ActorAligned.q.y, body2ActorAligned.q.z, body2ActorAligned.q.w),
            pxgVec3(body2ActorAligned.p.x, body2ActorAligned.p.y, body2ActorAligned.p.z));

        if (totalNumShapes == 0u)
        {
            // Guard against no actors having shapes in the scene, in which case
            // gRigidNodeIndices etc. would have zero elements.
            return;
        }

        // We know this is not an articulation link.
        PxgNodeIndex nodeIndex;
        nodeIndex.mID = index;
        nodeIndex.mLinkID = 0u;

        // This searches for the first pos for the matched node index.
        uint pos = pxgBinarySearchNodeIndex(gRigidNodeIndices, totalNumShapes, nodeIndex);

        // Go backward through the sorted rigid node index array which has an
        // entry for each shape of the rigid body, and update the shape if it
        // belongs to the rigid body.
        while (pos != 0xffffffffu && pxgNodeIndexEqual(gRigidNodeIndices[pos], nodeIndex))
        {
            const uint shapeIndex = gShapeIndices[pos];
            if (shapeIndex != 0xffffffffu)
            {
                const PxgScShapeSim shapeSim = gShapeSimPool[shapeIndex];

                const PxgTransform absPos =
                    pxgGetAbsPose(pxgScAlignedToTransform(composed), shapeSim.mTransform, body2Actor);

                // Update broad phase bound, transform cache.
                pxgUpdateCacheAndBound(absPos, pxgScShapeSimFromSc(shapeSim), shapeIndex, gTransformCache,
                    bounds, gConvexShapes, true);

                updated[shapeIndex] = 1u;
            }
            pos--;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicLinearVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgUpdateActorDataDesc* updateActorDataDesc,
    PxgBodySimVelocities* prevVelocities, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        PxgBodySim* gBodySimPool = updateActorDataDesc->mBodySimBufferDeviceData;
        const uint index = gpuIndices[globalThreadIndex];
        const float4 linearVelocityXYZ_inverseMassW = gBodySimPool[index].linearVelocityXYZ_inverseMassW;

        const PxgVec3 linVel = data[globalThreadIndex];
        const float4 lv = float4(linVel.x, linVel.y, linVel.z, linearVelocityXYZ_inverseMassW.w);
        gBodySimPool[index].linearVelocityXYZ_inverseMassW = lv;
        if (prevVelocities != nullptr)
            prevVelocities[index].linearVelocity = lv;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicAngularVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgUpdateActorDataDesc* updateActorDataDesc,
    PxgBodySimVelocities* prevVelocities, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        PxgBodySim* gBodySimPool = updateActorDataDesc->mBodySimBufferDeviceData;
        const uint index = gpuIndices[globalThreadIndex];
        const float4 angularVelocityXYZ_maxPenBiasW = gBodySimPool[index].angularVelocityXYZ_maxPenBiasW;

        const PxgVec3 angVel = data[globalThreadIndex];
        const float4 av = float4(angVel.x, angVel.y, angVel.z, angularVelocityXYZ_maxPenBiasW.w);
        gBodySimPool[index].angularVelocityXYZ_maxPenBiasW = av;
        if (prevVelocities != nullptr)
            prevVelocities[index].angularVelocity = av;
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicForce(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgUpdateActorDataDesc* updateActorDataDesc, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        PxgBodySim* gBodySimPool = updateActorDataDesc->mBodySimBufferDeviceData;
        const uint index = gpuIndices[globalThreadIndex];

        const PxgVec3 force = data[globalThreadIndex];

        const float4 linearVelocityXYZ_inverseMassW = gBodySimPool[index].linearVelocityXYZ_inverseMassW;

        const PxgVec3 deltaLin = force * linearVelocityXYZ_inverseMassW.w;
        gBodySimPool[index].externalLinearAcceleration = float4(deltaLin.x, deltaLin.y, deltaLin.z, 0.0f);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicTorque(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, PxgUpdateActorDataDesc* updateActorDataDesc, uint nbElements)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        PxgBodySim* gBodySimPool = updateActorDataDesc->mBodySimBufferDeviceData;
        const uint index = gpuIndices[globalThreadIndex];

        const PxgVec3 torque = data[globalThreadIndex];
        const float4 invInertia = gBodySimPool[index].inverseInertiaXYZ_contactReportThresholdW;

        // TODO: transform the torque into body space, multiply with inertia,
        // transform the acceleration back into world space.
        const PxgMat33 inverseInertiaWorldSpace = pxgScTransformInertiaTensor(
            pxgVec3(invInertia.x, invInertia.y, invInertia.z),
            pxgMat33FromQuat(gBodySimPool[index].body2World.q));

        const PxgVec3 deltaAng = pxgMat33Transform(inverseInertiaWorldSpace, torque);
        gBodySimPool[index].externalAngularAcceleration = float4(deltaAng.x, deltaAng.y, deltaAng.z, 0.0f);
    }
}
#endif

// ---------------------------------------------------------------------------
// D6 joint force / torque extraction.

#if !PXG_WGSL
void pxgScGetD6JointForceOrTorque(bool extractForce, uint globalThreadIndex, PxgVec3* data,
    uint* gpuIndices, uint nbElements, PxgConstraintWriteback* constraintWriteBackBuffer, float oneOverDt,
    PxgConstraintIdMapEntry* constraintIdMap, uint constraintIdMapSize)
{
    if (globalThreadIndex < nbElements)
    {
        const uint index = gpuIndices[globalThreadIndex];

        // Note: the gpu API index is the constraint ID.
        if ((index < constraintIdMapSize) && pxgScIsJointDataIdValid(constraintIdMap[index]))
        {
            // The constraint ID is the force write back index.
            const PxgConstraintWriteback constraintWriteBack = constraintWriteBackBuffer[index];

            if (extractForce)
                data[globalThreadIndex] = pxgLoad3(constraintWriteBack.linearImpulse_broken) * oneOverDt;
            else
                data[globalThreadIndex] = pxgLoad3(constraintWriteBack.angularImpulse) * oneOverDt;
        }
        else
        {
            // With correct usage the above always holds, but a user might add
            // joints and read a parameter without simulating first.
            data[globalThreadIndex] = pxgVec3(0.0f, 0.0f, 0.0f);
        }
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getD6JointForces(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, uint nbElements, PxgConstraintWriteback* constraintWriteBackBuffer,
    float oneOverDt, PxgConstraintIdMapEntry* constraintIdMap, uint constraintIdMapSize)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    pxgScGetD6JointForceOrTorque(true, globalThreadIndex, data, gpuIndices, nbElements,
        constraintWriteBackBuffer, oneOverDt, constraintIdMap, constraintIdMapSize);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void getD6JointTorques(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgVec3* data, uint* gpuIndices, uint nbElements, PxgConstraintWriteback* constraintWriteBackBuffer,
    float oneOverDt, PxgConstraintIdMapEntry* constraintIdMap, uint constraintIdMapSize)
{
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    pxgScGetD6JointForceOrTorque(false, globalThreadIndex, data, gpuIndices, nbElements,
        constraintWriteBackBuffer, oneOverDt, constraintIdMap, constraintIdMapSize);
}
#endif

// ---------------------------------------------------------------------------
// copyRigidBodyVelocitiesToPrevious

#if PXG_WGSL
// ---------------------------------------------------------------------------
// WGSL arena mirrors for the updateBodiesAndShapes family (x64 host ABI).

// PxgBodySim -- 224 bytes (matches host PxgBodySim x64 ABI: lockFlags/disableGravity are 2B @184/@186).
struct PxgBodySimWgsl
{
    uint linearVelocityXYZ_inverseMassW;
    uint angularVelocityXYZ_maxPenBiasW;
    uint maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
    uint inverseInertiaXYZ_contactReportThresholdW;
    uint sleepLinVelAccXYZ_freezeCountW;
    uint sleepAngVelAccXYZ_accelScaleW;
    uint freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    uint body2WorldQ;
    uint body2WorldP;
    uint body2ActorQ;
    uint body2ActorP;
    uint articulationRemapId;
    uint internalFlags;
    uint lockFlags;
    uint disableGravity;
    uint offsetSlop;
    uint externalLinearAcceleration;
    uint externalAngularAcceleration;
};

PxgBodySimWgsl pxgArenaLdBodySimWgsl(uint w)
{
    PxgBodySimWgsl d;
    d.linearVelocityXYZ_inverseMassW = w + 0u;
    d.angularVelocityXYZ_maxPenBiasW = w + 16u;
    d.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW = w + 32u;
    d.inverseInertiaXYZ_contactReportThresholdW = w + 48u;
    d.sleepLinVelAccXYZ_freezeCountW = w + 64u;
    d.sleepAngVelAccXYZ_accelScaleW = w + 80u;
    d.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex = w + 96u;
    d.body2WorldQ = w + 112u;
    d.body2WorldP = w + 128u;
    d.body2ActorQ = w + 144u;
    d.body2ActorP = w + 160u;
    d.articulationRemapId = w + 176u;
    d.internalFlags = w + 180u;
    d.lockFlags = w + 184u;
    d.disableGravity = w + 186u;
    d.offsetSlop = w + 188u;
    d.externalLinearAcceleration = w + 192u;
    d.externalAngularAcceleration = w + 208u;
    return d;
}

PxgTransform pxgArenaLdAlignedTransformWgsl(uint q, uint p)
{
    return pxgTransform(
        pxgQuat(asfloat(pxgArenaU(q + 0u)), asfloat(pxgArenaU(q + 4u)),
            asfloat(pxgArenaU(q + 8u)), asfloat(pxgArenaU(q + 12u))),
        pxgVec3(asfloat(pxgArenaU(p + 0u)), asfloat(pxgArenaU(p + 4u)),
            asfloat(pxgArenaU(p + 8u))));
}

void pxgArenaStAlignedTransformWgsl(uint q, uint p, PxgTransform t)
{
    pxgArenaSetU(q + 0u, asuint(t.q.x));
    pxgArenaSetU(q + 4u, asuint(t.q.y));
    pxgArenaSetU(q + 8u, asuint(t.q.z));
    pxgArenaSetU(q + 12u, asuint(t.q.w));
    pxgArenaSetU(p + 0u, asuint(t.p.x));
    pxgArenaSetU(p + 4u, asuint(t.p.y));
    pxgArenaSetU(p + 8u, asuint(t.p.z));
}

struct PxgBodySimVelocitiesWgsl
{
    uint linearVelocity;
    uint angularVelocity;
};

PxgBodySimVelocitiesWgsl pxgArenaLdBodySimVelocitiesWgsl(uint w)
{
    PxgBodySimVelocitiesWgsl d;
    d.linearVelocity = w + 0u;
    d.angularVelocity = w + 16u;
    return d;
}

struct PxgRigidBodyAccelerationWgsl
{
    uint linear;
    uint angular;
};

PxgRigidBodyAccelerationWgsl pxgArenaLdRigidBodyAccelerationWgsl(uint w)
{
    PxgRigidBodyAccelerationWgsl d;
    d.linear = w + 0u;
    d.angular = w + 16u;
    return d;
}

static const uint PXG_SC_BODY_SIM_WGSL_UINT4_SIZE = 14u;
static const uint PXG_SC_BODY_SIM_WGSL_SIZE_WITHOUT_ACCELERATION = 12u;
static const uint PXG_SC_ARTICULATION_WGSL_BYTES = 496u;
static const uint PXG_SC_ARTICULATION_LINK_WGSL_BYTES = 80u;
static const uint PXG_SC_ARTICULATION_JOINT_CORE_WGSL_BYTES = 544u;
static const uint PXG_SC_ARTICULATION_JOINT_CORE_DATA_WGSL_BYTES = 8u;
static const uint PXG_SC_ARTICULATION_TENDON_WGSL_BYTES = 24u;

struct PxgNewBodiesDescWgsl
{
    uint mNewBodySim;
    uint mBodySimBufferDeviceData;
    uint mPrevVelocitiesBuffer;
    uint mNbNewBodies;
};

PxgNewBodiesDescWgsl pxgArenaLdNewBodiesDescWgsl(uint w)
{
    PxgNewBodiesDescWgsl d;
    d.mNewBodySim = pxgArenaU(w + 0u);
    d.mBodySimBufferDeviceData = pxgArenaU(w + 8u);
    d.mPrevVelocitiesBuffer = pxgArenaU(w + 16u);
    d.mNbNewBodies = pxgArenaU(w + 24u);
    return d;
}

struct PxgUpdatedBodiesDescWgsl
{
    uint mBodySimBufferDeviceData;
    uint mUpdatedBodySim;
    uint mNbUpdatedBodies;
};

PxgUpdatedBodiesDescWgsl pxgArenaLdUpdatedBodiesDescWgsl(uint w)
{
    PxgUpdatedBodiesDescWgsl d;
    d.mBodySimBufferDeviceData = pxgArenaU(w + 0u);
    d.mUpdatedBodySim = pxgArenaU(w + 8u);
    d.mNbUpdatedBodies = pxgArenaU(w + 16u);
    return d;
}

struct PxgBodySimVelocityUpdateWgsl
{
    uint linearVelocityXYZ_bodySimIndexW;
    uint angularVelocityXYZ_maxPenBiasW;
    uint externalLinearAccelerationXYZ;
    uint externalAngularAccelerationXYZ;
};

PxgBodySimVelocityUpdateWgsl pxgArenaLdBodySimVelocityUpdateWgsl(uint w)
{
    PxgBodySimVelocityUpdateWgsl d;
    d.linearVelocityXYZ_bodySimIndexW = w + 0u;
    d.angularVelocityXYZ_maxPenBiasW = w + 16u;
    d.externalLinearAccelerationXYZ = w + 32u;
    d.externalAngularAccelerationXYZ = w + 48u;
    return d;
}

struct PxgConstraintWritebackWgsl
{
    uint linearImpulse_broken;
    uint angularImpulse;
};

PxgConstraintWritebackWgsl pxgArenaLdConstraintWritebackWgsl(uint w)
{
    PxgConstraintWritebackWgsl d;
    d.linearImpulse_broken = w + 0u;
    d.angularImpulse = w + 16u;
    return d;
}

struct PxgConstraintIdMapEntryWgsl
{
    uint mJointDataId;
};

PxgConstraintIdMapEntryWgsl pxgArenaLdConstraintIdMapEntryWgsl(uint w)
{
    PxgConstraintIdMapEntryWgsl d;
    d.mJointDataId = pxgArenaU(w + 0u);
    return d;
}

bool pxgScIsJointDataIdValidWgsl(PxgConstraintIdMapEntryWgsl e)
{
    return e.mJointDataId != PXG_SC_CONSTRAINT_ID_INVALID;
}

struct PxgUpdatedJointsDescWgsl
{
    uint mD6RigidJointCPUPool;
    uint mD6RigidJointGPUPool;
    uint mD6RigidJointPrePrepCPUPool;
    uint mD6RigidJointPrePrepGPUPool;
    uint mD6ArtiJointCPUPool;
    uint mD6ArtiJointGPUPool;
    uint mD6ArtiJointPrePrepCPUPool;
    uint mD6ArtiJointPrePrepGPUPool;
    uint mUpdatedRigidJointIndices;
    uint mNbUpdatedRigidJoints;
    uint mUpdatedArtiJointIndices;
    uint mNbUpdatedArtiJoints;
};

PxgUpdatedJointsDescWgsl pxgArenaLdUpdatedJointsDescWgsl(uint w)
{
    PxgUpdatedJointsDescWgsl d;
    d.mD6RigidJointCPUPool = pxgArenaU(w + 0u);
    d.mD6RigidJointGPUPool = pxgArenaU(w + 8u);
    d.mD6RigidJointPrePrepCPUPool = pxgArenaU(w + 16u);
    d.mD6RigidJointPrePrepGPUPool = pxgArenaU(w + 24u);
    d.mD6ArtiJointCPUPool = pxgArenaU(w + 32u);
    d.mD6ArtiJointGPUPool = pxgArenaU(w + 40u);
    d.mD6ArtiJointPrePrepCPUPool = pxgArenaU(w + 48u);
    d.mD6ArtiJointPrePrepGPUPool = pxgArenaU(w + 56u);
    d.mUpdatedRigidJointIndices = pxgArenaU(w + 64u);
    d.mNbUpdatedRigidJoints = pxgArenaU(w + 72u);
    d.mUpdatedArtiJointIndices = pxgArenaU(w + 80u);
    d.mNbUpdatedArtiJoints = pxgArenaU(w + 88u);
    return d;
}

// PxgArticulationData -- 32 bytes (matches host PxgArticulationData x64 ABI).
struct PxgArticulationDataWgsl
{
    uint index;
    uint bodySimIndex;
    uint gpuDirtyFlag;
    uint updateDirty;
    uint numLinks;
    uint numJointDofs;
    uint numSpatialTendons;
    uint numFixedTendons;
    uint numMimicJoints;
    uint flags;
    uint confiDirty;
    uint numPathToRoots;
};

PxgArticulationDataWgsl pxgArenaLdArticulationDataWgsl(uint w)
{
    PxgArticulationDataWgsl d;
    d.index = pxgArenaU(w + 0u);
    d.bodySimIndex = pxgArenaU(w + 4u);
    d.gpuDirtyFlag = pxgArenaU(w + 8u);
    d.updateDirty = pxgArenaU(w + 12u);
    d.numLinks = pxgArenaLdU16(w + 16u);
    d.numJointDofs = pxgArenaLdU16(w + 18u);
    d.numSpatialTendons = pxgArenaLdU16(w + 20u);
    d.numFixedTendons = pxgArenaLdU16(w + 22u);
    d.numMimicJoints = pxgArenaLdU16(w + 24u);
    d.flags = pxgArenaLdU8(w + 26u);
    d.confiDirty = pxgArenaLdU8(w + 27u);
    d.numPathToRoots = pxgArenaU(w + 28u);
    return d;
}

// PxgArticulation -- 496 bytes (matches host PxgArticulation x64 ABI).
struct PxgArticulationWgsl
{
    PxgArticulationDataWgsl data;
    uint links;
    uint joints;
    uint jointData;
    uint motionVelocities;
    uint motionAccelerations;
    uint linkIncomingJointForces;
    uint coriolisVectors;
    uint zAForces;
    uint externalAccelerations;
    uint jointPositions;
    uint jointVelocities;
    uint jointAccelerations;
    uint jointForce;
    uint jointTargetPositions;
    uint jointTargetVelocities;
    uint jointOffsets;
    uint worldSpatialArticulatedInertia;
    uint spatialResponseMatrixW;
    uint linkBody2Worlds;
    uint linkJointRootStateDataBuffer;
    uint linkBody2Actors;
    uint parents;
    uint motionMatrix;
    uint worldMotionMatrix;
    uint linkWakeCounters;
    uint linkSleepData;
    uint linkProps;
    uint children;
    uint pathToRoot;
    uint relativeQuat;
    uint tempParentToChilds;
    uint tempRs;
    uint spatialTendonParams;
    uint spatialTendons;
    uint fixedTendonParams;
    uint fixedTendons;
    uint cfms;
    uint cfmScale;
    uint mimicJointCores;
};

PxgArticulationWgsl pxgArenaLdArticulationWgsl(uint w)
{
    PxgArticulationWgsl d;
    d.data = pxgArenaLdArticulationDataWgsl(w);
    d.links = pxgArenaU(w + 32u);
    d.joints = pxgArenaU(w + 40u);
    d.jointData = pxgArenaU(w + 48u);
    d.motionVelocities = pxgArenaU(w + 56u);
    d.motionAccelerations = pxgArenaU(w + 64u);
    d.linkIncomingJointForces = pxgArenaU(w + 72u);
    d.coriolisVectors = pxgArenaU(w + 80u);
    d.zAForces = pxgArenaU(w + 88u);
    d.externalAccelerations = pxgArenaU(w + 96u);
    d.jointPositions = pxgArenaU(w + 104u);
    d.jointVelocities = pxgArenaU(w + 112u);
    d.jointAccelerations = pxgArenaU(w + 120u);
    d.jointForce = pxgArenaU(w + 128u);
    d.jointTargetPositions = pxgArenaU(w + 136u);
    d.jointTargetVelocities = pxgArenaU(w + 144u);
    d.jointOffsets = pxgArenaU(w + 152u);
    d.worldSpatialArticulatedInertia = pxgArenaU(w + 160u);
    d.spatialResponseMatrixW = pxgArenaU(w + 168u);
    d.linkBody2Worlds = pxgArenaU(w + 176u);
    d.linkJointRootStateDataBuffer = pxgArenaU(w + 184u);
    d.linkBody2Actors = pxgArenaU(w + 192u);
    d.parents = pxgArenaU(w + 200u);
    d.motionMatrix = pxgArenaU(w + 208u);
    d.worldMotionMatrix = pxgArenaU(w + 216u);
    d.linkWakeCounters = pxgArenaU(w + 224u);
    d.linkSleepData = pxgArenaU(w + 232u);
    d.linkProps = pxgArenaU(w + 240u);
    d.children = pxgArenaU(w + 248u);
    d.pathToRoot = pxgArenaU(w + 256u);
    d.relativeQuat = pxgArenaU(w + 264u);
    d.tempParentToChilds = pxgArenaU(w + 272u);
    d.tempRs = pxgArenaU(w + 280u);
    d.spatialTendonParams = pxgArenaU(w + 288u);
    d.spatialTendons = pxgArenaU(w + 296u);
    d.fixedTendonParams = pxgArenaU(w + 304u);
    d.fixedTendons = pxgArenaU(w + 312u);
    d.cfms = pxgArenaU(w + 320u);
    d.cfmScale = pxgArenaU(w + 328u);
    d.mimicJointCores = pxgArenaU(w + 336u);
    return d;
}

// PxgArticulationSimUpdate -- 48 bytes (userFlags is u8 @40).
struct PxgArticulationSimUpdateWgsl
{
    uint dirtyFlags;
    uint articulationIndex;
    uint linkStartIndex;
    uint dofDataStartIndex;
    uint spatialTendonStartIndex;
    uint spatialTendonAttachmentStartIndex;
    uint fixedTendonStartIndex;
    uint fixedTendonJointStartIndex;
    uint mimicJointStartIndex;
    uint pathToRootIndex;
    uint userFlags;
};

PxgArticulationSimUpdateWgsl pxgArenaLdArticulationSimUpdateWgsl(uint w)
{
    PxgArticulationSimUpdateWgsl u;
    u.dirtyFlags = pxgArenaU(w + 0u);
    u.articulationIndex = pxgArenaU(w + 4u);
    u.linkStartIndex = pxgArenaU(w + 8u);
    u.dofDataStartIndex = pxgArenaU(w + 12u);
    u.spatialTendonStartIndex = pxgArenaU(w + 16u);
    u.spatialTendonAttachmentStartIndex = pxgArenaU(w + 20u);
    u.fixedTendonStartIndex = pxgArenaU(w + 24u);
    u.fixedTendonJointStartIndex = pxgArenaU(w + 28u);
    u.mimicJointStartIndex = pxgArenaU(w + 32u);
    u.pathToRootIndex = pxgArenaU(w + 36u);
    u.userFlags = pxgArenaLdU8(w + 40u);
    return u;
}

// PxgArticulationTendon -- 24 bytes (matches host x64 ABI).
struct PxgArticulationTendonWgsl
{
    uint mFixedElements;
    uint mModElements;
    uint mNbElements;
};

PxgArticulationTendonWgsl pxgArenaLdArticulationTendonWgsl(uint w)
{
    PxgArticulationTendonWgsl t;
    t.mFixedElements = pxgArenaU(w + 0u);
    t.mModElements = pxgArenaU(w + 8u);
    t.mNbElements = pxgArenaU(w + 16u);
    return t;
}

// PxgUpdateArticulationDesc -- 216 bytes (matches host x64 ABI).
struct PxgUpdateArticulationDescWgsl
{
    uint mNewArticulations;
    uint mNewLinkWakeCounters;
    uint mNewLinks;
    uint mNewLinkProps;
    uint mNewLinkParents;
    uint mNewLinkChildren;
    uint mNewLinkBody2Worlds;
    uint mNewLinkBody2Actors;
    uint mNewLinkExtAccels;
    uint mNewJointCores;
    uint mNewJointData;
    uint mIndicesOffset;
    uint mArticulationPool;
    uint mArticulationSleepDataPool;
    uint mNewSpatialTendonParamsPool;
    uint mNewSpatialTendonPool;
    uint mNewAttachmentFixedPool;
    uint mNewAttachmentModPool;
    uint mNewTendonAttachmentRemapPool;
    uint mNewFixedTendonParamsPool;
    uint mNewFixedTendonPool;
    uint mNewTendonJointFixedPool;
    uint mNewTendonJointCoefficientPool;
    uint mNewTendonTendonJointRemapPool;
    uint mNewArticulationMimicJointPool;
    uint mNewPathToRootPool;
    uint mNbNewArticulations;
};

PxgUpdateArticulationDescWgsl pxgArenaLdUpdateArticulationDescWgsl(uint w)
{
    PxgUpdateArticulationDescWgsl d;
    d.mNewArticulations = pxgArenaU(w + 0u);
    d.mNewLinkWakeCounters = pxgArenaU(w + 8u);
    d.mNewLinks = pxgArenaU(w + 16u);
    d.mNewLinkProps = pxgArenaU(w + 24u);
    d.mNewLinkParents = pxgArenaU(w + 32u);
    d.mNewLinkChildren = pxgArenaU(w + 40u);
    d.mNewLinkBody2Worlds = pxgArenaU(w + 48u);
    d.mNewLinkBody2Actors = pxgArenaU(w + 56u);
    d.mNewLinkExtAccels = pxgArenaU(w + 64u);
    d.mNewJointCores = pxgArenaU(w + 72u);
    d.mNewJointData = pxgArenaU(w + 80u);
    d.mIndicesOffset = pxgArenaU(w + 88u);
    d.mArticulationPool = pxgArenaU(w + 96u);
    d.mArticulationSleepDataPool = pxgArenaU(w + 104u);
    d.mNewSpatialTendonParamsPool = pxgArenaU(w + 112u);
    d.mNewSpatialTendonPool = pxgArenaU(w + 120u);
    d.mNewAttachmentFixedPool = pxgArenaU(w + 128u);
    d.mNewAttachmentModPool = pxgArenaU(w + 136u);
    d.mNewTendonAttachmentRemapPool = pxgArenaU(w + 144u);
    d.mNewFixedTendonParamsPool = pxgArenaU(w + 152u);
    d.mNewFixedTendonPool = pxgArenaU(w + 160u);
    d.mNewTendonJointFixedPool = pxgArenaU(w + 168u);
    d.mNewTendonJointCoefficientPool = pxgArenaU(w + 176u);
    d.mNewTendonTendonJointRemapPool = pxgArenaU(w + 184u);
    d.mNewArticulationMimicJointPool = pxgArenaU(w + 192u);
    d.mNewPathToRootPool = pxgArenaU(w + 200u);
    d.mNbNewArticulations = pxgArenaU(w + 208u);
    return d;
}

void pxgScWarpCopyU32Wgsl(uint dest, uint source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaSetU(dest + i * 4u, pxgArenaU(source + i * 4u));
}

void pxgScWarpCopyU32ValueWgsl(uint dest, uint value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 4u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaSetU(dest + i * 4u, value);
}

void pxgScWarpCopyU32x2Wgsl(uint dest, uint source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 8u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaStUint2(dest + i * 8u, pxgArenaLdUint2(source + i * 8u));
}

void pxgScWarpCopyU32x2ValueWgsl(uint dest, uint2 value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 8u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaStUint2(dest + i * 8u, value);
}

void pxgScWarpCopyU32x4Wgsl(uint dest, uint source, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 16u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaStUint4(dest + i * 16u, pxgArenaLdUint4(source + i * 16u));
}

void pxgScWarpCopyU32x4ValueWgsl(uint dest, uint4 value, uint totalSize, uint lane)
{
    const uint requiredThreads = totalSize / 16u;
    for (uint i = lane; i < requiredThreads; i += PXG_WARP_SIZE)
        pxgArenaStUint4(dest + i * 16u, value);
}

// ---------------------------------------------------------------------------
// Arena variants of the updateBodiesAndShapes entry points.

[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodiesLaunch(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgNewBodiesDescWgsl d = pxgArenaLdNewBodiesDescWgsl(scDesc);
    const uint gBodySim = d.mNewBodySim;
    const uint totalNbBodies = d.mNbNewBodies;
    const uint gBodySimPool = d.mBodySimBufferDeviceData;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint index = groupThreadId.x & 15u;
    const uint halfWarpInBlock = groupThreadId.x >> 4u;
    const uint blockBodyStride = max(1u, pxgGridDimX()) * 16u;

    // 16 lanes read one x64 PxgBodySim (14 uint4 = 224 B); iterate per
    // workgroup so pxgShfl stays in workgroup-uniform control flow.
    for (uint blockBase = groupId.x * 16u; blockBase < totalNbBodies; blockBase += blockBodyStride)
    {
        const uint i = blockBase + halfWarpInBlock;
        const bool inRange = (i < totalNbBodies) && (index < PXG_SC_BODY_SIM_WGSL_UINT4_SIZE);

        uint4 data = uint4(0u, 0u, 0u, 0u);
        if (inRange)
            data = pxgArenaLdUint4(gBodySim + (i * PXG_SC_BODY_SIM_WGSL_UINT4_SIZE + index) * 16u);

        const uint bodyIndex = pxgShfl(data.w, (lane & 16u) | PXG_SC_BODY_SIM_BODYSIM_INDEX_IND);

        if (inRange)
            pxgArenaStUint4(gBodySimPool + (bodyIndex * PXG_SC_BODY_SIM_WGSL_UINT4_SIZE + index) * 16u, data);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodiesLaunchDirectAPI(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgNewBodiesDescWgsl d = pxgArenaLdNewBodiesDescWgsl(scDesc);
    const uint gBodySim = d.mNewBodySim;
    const uint totalNbBodies = d.mNbNewBodies;
    const uint gBodySimPool = d.mBodySimBufferDeviceData;
    const uint gPrevVelocities = d.mPrevVelocitiesBuffer;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint index = groupThreadId.x & 15u;
    const uint halfWarpInBlock = groupThreadId.x >> 4u;
    const uint blockBodyStride = max(1u, pxgGridDimX()) * 16u;

    for (uint blockBase = groupId.x * 16u; blockBase < totalNbBodies; blockBase += blockBodyStride)
    {
        const uint i = blockBase + halfWarpInBlock;
        const bool inRange = (i < totalNbBodies) && (index < PXG_SC_BODY_SIM_WGSL_UINT4_SIZE);

        uint4 data = uint4(0u, 0u, 0u, 0u);
        if (inRange)
            data = pxgArenaLdUint4(gBodySim + (i * PXG_SC_BODY_SIM_WGSL_UINT4_SIZE + index) * 16u);

        const uint bodyIndex = pxgShfl(data.w, (lane & 16u) | PXG_SC_BODY_SIM_BODYSIM_INDEX_IND);
        const uint internalFlags = pxgShfl(data.y, (lane & 16u) | PXG_SC_BODY_SIM_FLAGS_IND);

        const bool firstTransfer = (internalFlags & PXG_SC_RB_FIRST_BODY_COPY_GPU) != 0u;
        const bool copyVel = (internalFlags & PXG_SC_RB_VELOCITY_COPY_GPU) != 0u;

        PxgScAlignedTransform body2World = pxgScAlignedTransform(float4(0.0f, 0.0f, 0.0f, 1.0f),
            float4(0.0f, 0.0f, 0.0f, 0.0f));
        PxgScAlignedTransform oldBody2Actor = body2World;
        if (inRange && index == 0u && !firstTransfer)
        {
            const uint bodyAddr = gBodySimPool + bodyIndex * 224u;
            body2World = pxgScAlignedTransform(pxgArenaLdFloat4(bodyAddr + 112u), pxgArenaLdFloat4(bodyAddr + 128u));
            oldBody2Actor = pxgScAlignedTransform(pxgArenaLdFloat4(bodyAddr + 144u), pxgArenaLdFloat4(bodyAddr + 160u));
        }

        const uint4 newBody2ActorLo = pxgScShfl4(data, (lane & 16u) | 9u);
        const uint4 newBody2ActorHi = pxgScShfl4(data, (lane & 16u) | 10u);

        if (inRange)
        {
            const uint dstSlot = gBodySimPool + (bodyIndex * PXG_SC_BODY_SIM_WGSL_UINT4_SIZE + index) * 16u;
            if (firstTransfer)
            {
                pxgArenaStUint4(dstSlot, data);

                if (index == 0u && gPrevVelocities != 0u)
                    pxgArenaStFloat4(gPrevVelocities + bodyIndex * 32u + 0u, pxgScAsFloat4(data));
                else if (index == 1u && gPrevVelocities != 0u)
                    pxgArenaStFloat4(gPrevVelocities + bodyIndex * 32u + 16u, pxgScAsFloat4(data));
            }
            else if (index < PXG_SC_BODY_SIM_WGSL_SIZE_WITHOUT_ACCELERATION)
            {
                const bool ownsBody2World = (index == PXG_SC_BODY_SIM_BODY2WORLD_IND) ||
                    (index == PXG_SC_BODY_SIM_BODY2WORLD_IND + 1u);

                if (!ownsBody2World)
                {
                    if (index < PXG_SC_BODY_SIM_MAX_LIN_VEL_IND && !copyVel)
                        pxgArenaSetU(dstSlot + 12u, data.w);
                    else
                        pxgArenaStUint4(dstSlot, data);
                }
            }
        }

        if (inRange && index == 0u && !firstTransfer)
        {
            const PxgScAlignedTransform newBody2Actor = pxgScAlignedTransform(
                float4(asfloat(newBody2ActorLo.x), asfloat(newBody2ActorLo.y), asfloat(newBody2ActorLo.z),
                    asfloat(newBody2ActorLo.w)),
                float4(asfloat(newBody2ActorHi.x), asfloat(newBody2ActorHi.y), asfloat(newBody2ActorHi.z),
                    asfloat(newBody2ActorHi.w)));

            if (!pxgScAlignedTransformEqual(oldBody2Actor, newBody2Actor))
            {
                const PxgScAlignedTransform actor2World =
                    pxgScAlignedTransformMul(body2World, pxgScAlignedTransformInverse(oldBody2Actor));
                body2World = pxgScAlignedTransformMul(actor2World, newBody2Actor);
            }

            const uint bodyAddr = gBodySimPool + bodyIndex * 224u;
            pxgArenaStFloat4(bodyAddr + 112u, body2World.q);
            pxgArenaStFloat4(bodyAddr + 128u, body2World.p);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateShapesLaunch(uint newShapeSimsBufferDeviceData, uint shapeSimsBufferDeviceData,
    uint nbNewShapes, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint startIndex = groupThreadId.x + groupId.x * blockDimX;

    for (uint idx = startIndex; idx < nbNewShapes; idx += blockDimX * gridDimX)
    {
        const PxgNewShapeSimWgsl src = pxgArenaLdNewShapeSimWgsl(newShapeSimsBufferDeviceData + idx * 80u);
        const uint dst = shapeSimsBufferDeviceData + src.mElementIndex * 72u;
        pxgArenaStTransform(dst + 0u, src.mTransform);
        pxgArenaStBounds3MirrorWgsl(dst + 28u, src.mLocalBounds);
        pxgArenaSetU(dst + 56u, src.mBodySimIndex.lo);
        pxgArenaSetU(dst + 60u, src.mBodySimIndex.hi);
        pxgArenaSetU(dst + 64u, src.mHullDataIndex);
        pxgArenaStU16(dst + 68u, src.mShapeFlags);
        pxgArenaStU16(dst + 70u, src.mShapeType);
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void newArticulationsLaunch(uint scDesc, uint dofData,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgUpdateArticulationDescWgsl d = pxgArenaLdUpdateArticulationDescWgsl(scDesc);
    const uint nbArticulations = d.mNbNewArticulations;
    const uint globalWarpIndex = groupId.x * 8u + groupThreadId.y;

    if (globalWarpIndex >= nbArticulations)
        return;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    const uint newArticulationAddr = d.mNewArticulations + globalWarpIndex * PXG_SC_ARTICULATION_WGSL_BYTES;
    const PxgArticulationWgsl msArti = pxgArenaLdArticulationWgsl(newArticulationAddr);
    const uint articulationIndex = msArti.data.index;

    pxgScWarpCopyU32Wgsl(d.mArticulationPool + articulationIndex * PXG_SC_ARTICULATION_WGSL_BYTES,
        newArticulationAddr, PXG_SC_ARTICULATION_WGSL_BYTES, lane);

    pxgScWarpCopyU32ValueWgsl(d.mArticulationSleepDataPool + articulationIndex * PXG_SC_SOLVER_BODY_SLEEP_DATA_BYTES,
        0u, PXG_SC_SOLVER_BODY_SLEEP_DATA_BYTES, lane);

    const uint nbLinks = msArti.data.numLinks;
    const PxgArticulationSimUpdateWgsl update =
        pxgArenaLdArticulationSimUpdateWgsl(d.mIndicesOffset + globalWarpIndex * 48u);
    const uint startIndex = update.linkStartIndex;
    const uint dofStartIndex = update.dofDataStartIndex;
    const uint spatialTendonStartIndex = update.spatialTendonStartIndex;
    const uint fixedTendonStartIndex = update.fixedTendonStartIndex;
    const uint dirtyFlags = update.dirtyFlags;

    pxgScWarpCopyU32x4Wgsl(msArti.links, d.mNewLinks + startIndex * PXG_SC_ARTICULATION_LINK_WGSL_BYTES,
        PXG_SC_ARTICULATION_LINK_WGSL_BYTES * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.linkWakeCounters, d.mNewLinkWakeCounters + startIndex * 4u, 4u * nbLinks, lane);

    pxgScWarpCopyU32x4Wgsl(msArti.linkProps, d.mNewLinkProps + startIndex * PXG_SC_UINT4_BYTES,
        PXG_SC_UINT4_BYTES * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.parents, d.mNewLinkParents + startIndex * 4u, 4u * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.children, d.mNewLinkChildren + startIndex * 8u, 8u * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.linkBody2Worlds, d.mNewLinkBody2Worlds + startIndex * 28u, 28u * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.linkBody2Actors, d.mNewLinkBody2Actors + startIndex * 28u, 28u * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.joints, d.mNewJointCores + startIndex * PXG_SC_ARTICULATION_JOINT_CORE_WGSL_BYTES,
        PXG_SC_ARTICULATION_JOINT_CORE_WGSL_BYTES * nbLinks, lane);

    pxgScWarpCopyU32Wgsl(msArti.jointData, d.mNewJointData + startIndex * PXG_SC_ARTICULATION_JOINT_CORE_DATA_WGSL_BYTES,
        PXG_SC_ARTICULATION_JOINT_CORE_DATA_WGSL_BYTES * nbLinks, lane);

    {
        const uint nbSpatialTendons = msArti.data.numSpatialTendons;
        const uint endIndex = spatialTendonStartIndex + nbSpatialTendons;
        for (uint i = spatialTendonStartIndex; i < endIndex; ++i)
        {
            const PxgArticulationTendonWgsl tendon =
                pxgArenaLdArticulationTendonWgsl(d.mNewSpatialTendonPool + i * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES);
            const uint attachmentStartIndex = pxgArenaU(d.mNewTendonAttachmentRemapPool + i * 4u);

            pxgScWarpCopyU32x4Wgsl(tendon.mFixedElements,
                d.mNewAttachmentFixedPool + attachmentStartIndex * PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES,
                PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES * tendon.mNbElements, lane);
            pxgScWarpCopyU32x4Wgsl(tendon.mModElements,
                d.mNewAttachmentModPool + attachmentStartIndex * PXG_SC_TENDON_ATTACHMENT_DATA_BYTES,
                PXG_SC_TENDON_ATTACHMENT_DATA_BYTES * tendon.mNbElements, lane);
        }

        pxgScWarpCopyU32Wgsl(msArti.spatialTendons,
            d.mNewSpatialTendonPool + spatialTendonStartIndex * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES,
            PXG_SC_ARTICULATION_TENDON_WGSL_BYTES * nbSpatialTendons, lane);
        pxgScWarpCopyU32x4Wgsl(msArti.spatialTendonParams,
            d.mNewSpatialTendonParamsPool + spatialTendonStartIndex * PXG_SC_SPATIAL_TENDON_DATA_BYTES,
            PXG_SC_SPATIAL_TENDON_DATA_BYTES * nbSpatialTendons, lane);
    }

    {
        const uint nbFixedTendons = msArti.data.numFixedTendons;
        const uint endIndex = fixedTendonStartIndex + nbFixedTendons;
        for (uint i = fixedTendonStartIndex; i < endIndex; ++i)
        {
            const PxgArticulationTendonWgsl tendon =
                pxgArenaLdArticulationTendonWgsl(d.mNewFixedTendonPool + i * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES);
            const uint tendonJointStartIndex = pxgArenaU(d.mNewTendonTendonJointRemapPool + i * 4u);

            pxgScWarpCopyU32x4Wgsl(tendon.mFixedElements,
                d.mNewTendonJointFixedPool + tendonJointStartIndex * PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES,
                PXG_SC_ARTICULATION_TENDON_ELEMENT_FIXED_BYTES * tendon.mNbElements, lane);
            pxgScWarpCopyU32x2Wgsl(tendon.mModElements,
                d.mNewTendonJointCoefficientPool + tendonJointStartIndex * PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES,
                PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES * tendon.mNbElements, lane);
        }

        pxgScWarpCopyU32Wgsl(msArti.fixedTendons,
            d.mNewFixedTendonPool + fixedTendonStartIndex * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES,
            PXG_SC_ARTICULATION_TENDON_WGSL_BYTES * nbFixedTendons, lane);
        pxgScWarpCopyU32x4Wgsl(msArti.fixedTendonParams,
            d.mNewFixedTendonParamsPool + fixedTendonStartIndex * PXG_SC_FIXED_TENDON_DATA_BYTES,
            PXG_SC_FIXED_TENDON_DATA_BYTES * nbFixedTendons, lane);
    }

    pxgScWarpCopyU32x4Wgsl(msArti.mimicJointCores,
        d.mNewArticulationMimicJointPool + update.mimicJointStartIndex * PXG_SC_MIMIC_JOINT_CORE_BYTES,
        PXG_SC_MIMIC_JOINT_CORE_BYTES * msArti.data.numMimicJoints, lane);

    pxgScWarpCopyU32Wgsl(msArti.pathToRoot, d.mNewPathToRootPool + update.pathToRootIndex * 4u,
        4u * msArti.data.numPathToRoots, lane);

    {
        const uint vectorBytes = PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks;
        pxgScWarpCopyU32ValueWgsl(msArti.motionVelocities, 0u, vectorBytes, lane);
        pxgScWarpCopyU32ValueWgsl(msArti.motionAccelerations, 0u, vectorBytes, lane);
        pxgScWarpCopyU32x2ValueWgsl(msArti.coriolisVectors, uint2(0u, 0u), vectorBytes, lane);
        pxgScWarpCopyU32x4ValueWgsl(msArti.linkSleepData, uint4(0u, 0u, 0u, 0u),
            PXG_SC_ARTICULATION_LINK_SLEEP_DATA_BYTES * nbLinks, lane);
    }

    const uint numDofs = msArti.data.numJointDofs;
    const uint totalSize = 4u * numDofs;
    uint offset = dofStartIndex;

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.jointPositions, dofData + offset * 4u, totalSize, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyU32ValueWgsl(msArti.jointPositions, 0u, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_VELOCITIES) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.jointVelocities, dofData + offset * 4u, totalSize, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyU32ValueWgsl(msArti.jointVelocities, 0u, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_FORCES) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.jointForce, dofData + offset * 4u, totalSize, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyU32ValueWgsl(msArti.jointForce, 0u, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_POS) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.jointTargetPositions, dofData + offset * 4u, totalSize, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyU32ValueWgsl(msArti.jointTargetPositions, 0u, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_VEL) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.jointTargetVelocities, dofData + offset * 4u, totalSize, lane);
        offset += numDofs;
    }
    else
        pxgScWarpCopyU32ValueWgsl(msArti.jointTargetVelocities, 0u, totalSize, lane);

    if ((dirtyFlags & PXG_SC_ARTI_DIRTY_EXT_ACCEL) != 0u)
    {
        pxgScWarpCopyU32x2Wgsl(msArti.externalAccelerations,
            d.mNewLinkExtAccels + startIndex * PXG_SC_SPATIAL_VECTOR_BYTES,
            PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks, lane);
    }
    else
    {
        pxgScWarpCopyU32x2ValueWgsl(msArti.externalAccelerations, uint2(0u, 0u),
            PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks, lane);
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void updateArticulationsLaunch(uint scDesc, uint simUpdates, uint nbSimUpdates,
    uint dofData, uint directAPI, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalWarpIndex = groupThreadId.y + 8u * groupId.x;

    if (globalWarpIndex >= nbSimUpdates)
        return;

    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const PxgUpdateArticulationDescWgsl d = pxgArenaLdUpdateArticulationDescWgsl(scDesc);
    const PxgArticulationSimUpdateWgsl msUpdate =
        pxgArenaLdArticulationSimUpdateWgsl(simUpdates + globalWarpIndex * 48u);
    const uint flags = msUpdate.dirtyFlags;
    const uint articIndex = msUpdate.articulationIndex;
    const bool isDirectAPI = (directAPI != 0u);

    const uint msArticulationAddr = d.mArticulationPool + articIndex * PXG_SC_ARTICULATION_WGSL_BYTES;
    const PxgArticulationWgsl msArti = pxgArenaLdArticulationWgsl(msArticulationAddr);
    const uint nbLinks = msArti.data.numLinks;

    if ((flags & PXG_SC_ARTI_DIRTY_JOINTS) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.joints,
            d.mNewJointCores + msUpdate.linkStartIndex * PXG_SC_ARTICULATION_JOINT_CORE_WGSL_BYTES,
            PXG_SC_ARTICULATION_JOINT_CORE_WGSL_BYTES * nbLinks, lane);
        pxgScWarpCopyU32Wgsl(msArti.jointData,
            d.mNewJointData + msUpdate.linkStartIndex * PXG_SC_ARTICULATION_JOINT_CORE_DATA_WGSL_BYTES,
            PXG_SC_ARTICULATION_JOINT_CORE_DATA_WGSL_BYTES * nbLinks, lane);
    }

    if ((flags & PXG_SC_ARTI_DIRTY_MIMIC_JOINT) != 0u)
    {
        const uint nbMimicJoints = msArti.data.numMimicJoints;
        pxgScWarpCopyU32x4Wgsl(msArti.mimicJointCores,
            d.mNewArticulationMimicJointPool + msUpdate.mimicJointStartIndex * PXG_SC_MIMIC_JOINT_CORE_BYTES,
            PXG_SC_MIMIC_JOINT_CORE_BYTES * nbMimicJoints, lane);
    }

    if (!isDirectAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_SPATIAL_TENDON) != 0u)
        {
            const uint nbSpatialTendons = msArti.data.numSpatialTendons;
            pxgScWarpCopyU32x4Wgsl(msArti.spatialTendonParams,
                d.mNewSpatialTendonParamsPool + msUpdate.spatialTendonStartIndex * PXG_SC_SPATIAL_TENDON_DATA_BYTES,
                PXG_SC_SPATIAL_TENDON_DATA_BYTES * nbSpatialTendons, lane);
        }

        if ((flags & PXG_SC_ARTI_DIRTY_SPATIAL_TENDON_ATTACHMENT) != 0u)
        {
            const uint modBase = d.mNewAttachmentModPool +
                msUpdate.spatialTendonAttachmentStartIndex * PXG_SC_TENDON_ATTACHMENT_DATA_BYTES;
            const uint nbSpatialTendons = msArti.data.numSpatialTendons;
            uint index = 0u;
            for (uint i = 0u; i < nbSpatialTendons; ++i)
            {
                const PxgArticulationTendonWgsl tendon =
                    pxgArenaLdArticulationTendonWgsl(msArti.spatialTendons + i * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES);
                pxgScWarpCopyU32x4Wgsl(tendon.mModElements,
                    modBase + index * PXG_SC_TENDON_ATTACHMENT_DATA_BYTES,
                    PXG_SC_TENDON_ATTACHMENT_DATA_BYTES * tendon.mNbElements, lane);
                index += tendon.mNbElements;
            }
        }

        if ((flags & PXG_SC_ARTI_DIRTY_FIXED_TENDON) != 0u)
        {
            const uint nbFixedTendons = msArti.data.numFixedTendons;
            pxgScWarpCopyU32x4Wgsl(msArti.fixedTendonParams,
                d.mNewFixedTendonParamsPool + msUpdate.fixedTendonStartIndex * PXG_SC_FIXED_TENDON_DATA_BYTES,
                PXG_SC_FIXED_TENDON_DATA_BYTES * nbFixedTendons, lane);
        }

        if ((flags & PXG_SC_ARTI_DIRTY_FIXED_TENDON_JOINT) != 0u)
        {
            const uint coeffBase = d.mNewTendonJointCoefficientPool +
                msUpdate.fixedTendonJointStartIndex * PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES;
            const uint nbFixedTendons = msArti.data.numFixedTendons;
            uint index = 0u;
            for (uint i = 0u; i < nbFixedTendons; ++i)
            {
                const PxgArticulationTendonWgsl tendon =
                    pxgArenaLdArticulationTendonWgsl(msArti.fixedTendons + i * PXG_SC_ARTICULATION_TENDON_WGSL_BYTES);
                pxgScWarpCopyU32x2Wgsl(tendon.mModElements,
                    coeffBase + index * PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES,
                    PXG_SC_TENDON_JOINT_COEFFICIENT_BYTES * tendon.mNbElements, lane);
                index += tendon.mNbElements;
            }
        }
    }

    if (((flags & PXG_SC_ARTI_DIRTY_LINKS) != 0u) || ((flags & PXG_SC_ARTI_DIRTY_ROOT_VELOCITIES) != 0u))
    {
        pxgScWarpCopyU32x4Wgsl(msArti.links,
            d.mNewLinks + msUpdate.linkStartIndex * PXG_SC_ARTICULATION_LINK_WGSL_BYTES,
            PXG_SC_ARTICULATION_LINK_WGSL_BYTES * nbLinks, lane);

        if ((flags & PXG_SC_ARTI_DIRTY_LINKS) != 0u)
        {
            pxgScWarpCopyU32x4Wgsl(msArti.linkProps,
                d.mNewLinkProps + msUpdate.linkStartIndex * PXG_SC_UINT4_BYTES,
                PXG_SC_UINT4_BYTES * nbLinks, lane);

            pxgScWarpCopyU32Wgsl(msArti.parents,
                d.mNewLinkParents + msUpdate.linkStartIndex * 4u, 4u * nbLinks, lane);

            pxgScWarpCopyU32Wgsl(msArti.children,
                d.mNewLinkChildren + msUpdate.linkStartIndex * 8u, 8u * nbLinks, lane);

            if (isDirectAPI)
            {
                for (uint linkIndex = lane; linkIndex < nbLinks; linkIndex += PXG_WARP_SIZE)
                {
                    const PxgTransform oldBody2Actor = pxgArenaLdTransform(msArti.linkBody2Actors + linkIndex * 28u);
                    const PxgTransform newBody2Actor =
                        pxgArenaLdTransform(d.mNewLinkBody2Actors + (msUpdate.linkStartIndex + linkIndex) * 28u);

                    if (!pxgScTransformEqual(oldBody2Actor, newBody2Actor))
                    {
                        const PxgTransform actor2World = pxgTransformMul(
                            pxgArenaLdTransform(msArti.linkBody2Worlds + linkIndex * 28u),
                            pxgTransformInverse(oldBody2Actor));
                        pxgArenaStTransform(msArti.linkBody2Worlds + linkIndex * 28u,
                            pxgTransformMul(actor2World, newBody2Actor));
                    }
                }
            }
            else
            {
                pxgScWarpCopyU32Wgsl(msArti.linkBody2Worlds,
                    d.mNewLinkBody2Worlds + msUpdate.linkStartIndex * 28u, 28u * nbLinks, lane);
            }

            pxgScWarpCopyU32Wgsl(msArti.linkBody2Actors,
                d.mNewLinkBody2Actors + msUpdate.linkStartIndex * 28u, 28u * nbLinks, lane);
        }
    }
    else if (((flags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u) && !isDirectAPI)
    {
        pxgScWarpCopyU32Wgsl(msArti.linkBody2Worlds,
            d.mNewLinkBody2Worlds + msUpdate.linkStartIndex * 28u, 28u * nbLinks, lane);
    }

    uint offset = msUpdate.dofDataStartIndex;
    const uint numDofs = msArti.data.numJointDofs;

    if (!isDirectAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_POSITIONS) != 0u)
        {
            pxgScWarpCopyU32Wgsl(msArti.jointPositions, dofData + offset * 4u, 4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_VELOCITIES) != 0u)
        {
            pxgScWarpCopyU32Wgsl(msArti.jointVelocities, dofData + offset * 4u, 4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_FORCES) != 0u)
        {
            pxgScWarpCopyU32Wgsl(msArti.jointForce, dofData + offset * 4u, 4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_POS) != 0u)
        {
            pxgScWarpCopyU32Wgsl(msArti.jointTargetPositions, dofData + offset * 4u, 4u * numDofs, lane);
            offset += numDofs;
        }
        if ((flags & PXG_SC_ARTI_DIRTY_JOINT_TARGET_VEL) != 0u)
        {
            pxgScWarpCopyU32Wgsl(msArti.jointTargetVelocities, dofData + offset * 4u, 4u * numDofs, lane);
            offset += numDofs;
        }
    }

    if ((flags & PXG_SC_ARTI_DIRTY_WAKECOUNTER) != 0u)
    {
        pxgScWarpCopyU32Wgsl(msArti.linkWakeCounters,
            d.mNewLinkWakeCounters + msUpdate.linkStartIndex * 4u, 4u * nbLinks, lane);
    }

    if ((flags & PXG_SC_ARTI_DIRTY_USER_FLAGS) != 0u)
    {
        pxgArenaStU8(msArticulationAddr + 26u, msUpdate.userFlags);
        pxgArenaStU8(msArticulationAddr + 27u, 1u);
    }

    if (!isDirectAPI)
    {
        if ((flags & PXG_SC_ARTI_DIRTY_EXT_ACCEL) != 0u)
        {
            pxgScWarpCopyU32x2Wgsl(msArti.externalAccelerations,
                d.mNewLinkExtAccels + msUpdate.linkStartIndex * PXG_SC_SPATIAL_VECTOR_BYTES,
                PXG_SC_SPATIAL_VECTOR_BYTES * nbLinks, lane);
        }
    }

    pxgArenaSetU(msArticulationAddr + 12u,
        flags & (~(PXG_SC_ARTI_DIRTY_FORCES | PXG_SC_ARTI_IN_DIRTY_LIST)));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateBodyExternalVelocitiesLaunch(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgUpdatedBodiesDescWgsl d = pxgArenaLdUpdatedBodiesDescWgsl(scDesc);
    const uint gBodySim = d.mBodySimBufferDeviceData;
    const uint gUpdatedBodies = d.mUpdatedBodySim;
    const uint gNbBodies = d.mNbUpdatedBodies;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint idx = groupThreadId.x + groupId.x * blockDimX;
    for (uint i = idx; i < gNbBodies; i += blockDimX * gridDimX)
    {
        const PxgBodySimVelocityUpdateWgsl updatedBody = pxgArenaLdBodySimVelocityUpdateWgsl(gUpdatedBodies + i * 64u);
        float4 linearVel = pxgArenaLdFloat4(updatedBody.linearVelocityXYZ_bodySimIndexW);
        const uint bodyIndex = asuint(linearVel.w);
        const uint bodySim = gBodySim + bodyIndex * 224u;
        const float4 originalLinearV = pxgArenaLdFloat4(bodySim + 0u);
        linearVel.w = originalLinearV.w;
        pxgArenaStFloat4(bodySim + 0u, linearVel);
        pxgArenaStFloat4(bodySim + 16u, pxgArenaLdFloat4(updatedBody.angularVelocityXYZ_maxPenBiasW));

        pxgArenaStFloat4(bodySim + 192u, pxgArenaLdFloat4(updatedBody.externalLinearAccelerationXYZ));
        pxgArenaStFloat4(bodySim + 208u, pxgArenaLdFloat4(updatedBody.externalAngularAccelerationXYZ));
    }
}

[shader("compute")]
[numthreads(32, 8, 1)]
void updateJointsLaunch(uint jointDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint lane = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint globalWarpIndex = groupId.x * 8u + groupThreadId.y;
    const PxgUpdatedJointsDescWgsl d = pxgArenaLdUpdatedJointsDescWgsl(jointDesc);

    if (groupId.y == 0u)
    {
        if (globalWarpIndex < d.mNbUpdatedRigidJoints)
        {
            const uint jointIndex = pxgArenaU(d.mUpdatedRigidJointIndices + globalWarpIndex * 4u);

            pxgScWarpCopyU32x4Wgsl(d.mD6RigidJointGPUPool + jointIndex * PXG_SC_D6_JOINT_DATA_BYTES,
                d.mD6RigidJointCPUPool + jointIndex * PXG_SC_D6_JOINT_DATA_BYTES,
                PXG_SC_D6_JOINT_DATA_BYTES, lane);

            pxgScWarpCopyU32Wgsl(d.mD6RigidJointPrePrepGPUPool + jointIndex * PXG_SC_CONSTRAINT_PREPREP_BYTES,
                d.mD6RigidJointPrePrepCPUPool + jointIndex * PXG_SC_CONSTRAINT_PREPREP_BYTES,
                PXG_SC_CONSTRAINT_PREPREP_BYTES, lane);
        }
    }
    else
    {
        if (globalWarpIndex < d.mNbUpdatedArtiJoints)
        {
            const uint jointIndex = pxgArenaU(d.mUpdatedArtiJointIndices + globalWarpIndex * 4u);

            pxgScWarpCopyU32x4Wgsl(d.mD6ArtiJointGPUPool + jointIndex * PXG_SC_D6_JOINT_DATA_BYTES,
                d.mD6ArtiJointCPUPool + jointIndex * PXG_SC_D6_JOINT_DATA_BYTES,
                PXG_SC_D6_JOINT_DATA_BYTES, lane);

            pxgScWarpCopyU32Wgsl(d.mD6ArtiJointPrePrepGPUPool + jointIndex * PXG_SC_CONSTRAINT_PREPREP_BYTES,
                d.mD6ArtiJointPrePrepCPUPool + jointIndex * PXG_SC_CONSTRAINT_PREPREP_BYTES,
                PXG_SC_CONSTRAINT_PREPREP_BYTES, lane);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicGlobalPose(uint data, uint gpuIndices, uint bodySimBufferDeviceData, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(bodySimBufferDeviceData + index * 224u);

        const PxgScAlignedTransform pose = pxgScAlignedTransformMul(
            pxgScAlignedFromTransform(pxgArenaLdAlignedTransformWgsl(bodySim.body2WorldQ, bodySim.body2WorldP)),
            pxgScAlignedTransformInverse(pxgScAlignedFromTransform(
                pxgArenaLdAlignedTransformWgsl(bodySim.body2ActorQ, bodySim.body2ActorP))));

        pxgArenaStTransform(data + globalThreadIndex * 28u, pxgScAlignedToTransform(pose));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicLinearVelocity(uint data, uint gpuIndices, uint bodySimBufferDeviceData, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(bodySimBufferDeviceData + index * 224u);

        const PxgVec3 v = pxgLoad3(pxgArenaLdFloat4(bodySim.linearVelocityXYZ_inverseMassW));
        pxgArenaStVec3(data + globalThreadIndex * 12u, v);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicAngularVelocity(uint data, uint gpuIndices, uint bodySimBufferDeviceData, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(bodySimBufferDeviceData + index * 224u);

        const PxgVec3 v = pxgLoad3(pxgArenaLdFloat4(bodySim.angularVelocityXYZ_maxPenBiasW));
        pxgArenaStVec3(data + globalThreadIndex * 12u, v);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void computeRigidBodyAccelerations(uint accelerations, uint bodySimBufferDeviceData,
    uint prevVelocities, uint nbElements, float oneOverDt,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint index = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (index < nbElements)
    {
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(bodySimBufferDeviceData + index * 224u);
        const PxgBodySimVelocitiesWgsl prev = pxgArenaLdBodySimVelocitiesWgsl(prevVelocities + index * 32u);

        const float4 linVel = pxgArenaLdFloat4(bodySim.linearVelocityXYZ_inverseMassW);
        const float4 deltaLinVel = linVel - pxgArenaLdFloat4(prev.linearVelocity);
        const float4 linAccel = deltaLinVel * oneOverDt;
        pxgArenaStVec3(accelerations + index * 32u + 0u, pxgLoad3(linAccel));

        const float4 angVel = pxgArenaLdFloat4(bodySim.angularVelocityXYZ_maxPenBiasW);
        const float4 deltaAngVel = angVel - pxgArenaLdFloat4(prev.angularVelocity);
        const float4 angAccel = deltaAngVel * oneOverDt;
        pxgArenaStVec3(accelerations + index * 32u + 16u, pxgLoad3(angAccel));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicLinearAcceleration(uint data, uint gpuIndices, uint accelerations, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgRigidBodyAccelerationWgsl a = pxgArenaLdRigidBodyAccelerationWgsl(accelerations + index * 32u);
        pxgArenaStVec3(data + globalThreadIndex * 12u, pxgLoad3(pxgArenaLdFloat4(a.linear)));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getRigidDynamicAngularAcceleration(uint data, uint gpuIndices, uint accelerations, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgRigidBodyAccelerationWgsl a = pxgArenaLdRigidBodyAccelerationWgsl(accelerations + index * 32u);
        pxgArenaStVec3(data + globalThreadIndex * 12u, pxgLoad3(pxgArenaLdFloat4(a.angular)));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicGlobalPose(uint data, uint gpuIndices, uint updateActorDataDesc, uint nbElements,
    uint totalNumShapes, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const PxgUpdateActorDataDescWgsl ad = pxgArenaLdUpdateActorDataDescWgsl(updateActorDataDesc);
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const PxgTransform inputTransform = pxgArenaLdTransform(data + globalThreadIndex * 28u);
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(ad.mBodySimBufferDeviceData + index * 224u);

        const PxgScAlignedTransform trans = pxgScAlignedFromTransform(inputTransform);
        const PxgTransform body2Actor = pxgArenaLdAlignedTransformWgsl(bodySim.body2ActorQ, bodySim.body2ActorP);
        const PxgScAlignedTransform composed =
            pxgScAlignedTransformMul(trans, pxgScAlignedFromTransform(body2Actor));

        pxgArenaStFloat4(bodySim.body2WorldQ, composed.q);
        pxgArenaStFloat4(bodySim.body2WorldP, composed.p);

        if (totalNumShapes == 0u)
            return;

        PxgNodeIndexWgsl nodeIndex;
        nodeIndex.lo = index;
        nodeIndex.hi = 0u;

        uint pos = pxgBinarySearchNodeIndexWgsl(ad.mRigidNodeIndices, totalNumShapes, nodeIndex);
        while (pos != 0xffffffffu && pxgNodeIndexEqualWgsl(pxgArenaLdNodeIndexWgsl(ad.mRigidNodeIndices + pos * 8u), nodeIndex))
        {
            const uint shapeIndex = pxgArenaU(ad.mShapeIndices + pos * 4u);
            if (shapeIndex != 0xffffffffu)
            {
                const PxgShapeSimWgsl shapeSim = pxgArenaLdShapeSimWgsl(ad.mShapeSimsBufferDeviceData + shapeIndex * 72u);

                const PxgTransform absPos =
                    pxgGetAbsPose(pxgScAlignedToTransform(composed), shapeSim.mTransform, body2Actor);

                pxgUpdateCacheAndBoundWgsl(absPos, shapeSim, shapeIndex, ad.mTransformCache,
                    ad.mBounds, ad.mShapes, true);

                pxgArenaSetU(ad.mUpdated + shapeIndex * 4u, 1u);
            }
            pos--;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicLinearVelocity(uint data, uint gpuIndices, uint updateActorDataDesc,
    uint prevVelocities, uint nbElements, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint gBodySimPool = pxgArenaU(updateActorDataDesc + 0u);
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const uint bodySim = gBodySimPool + index * 224u;
        const float4 linearVelocityXYZ_inverseMassW = pxgArenaLdFloat4(bodySim + 0u);

        const PxgVec3 linVel = pxgArenaLdVec3(data + globalThreadIndex * 12u);
        const float4 lv = float4(linVel.x, linVel.y, linVel.z, linearVelocityXYZ_inverseMassW.w);
        pxgArenaStFloat4(bodySim + 0u, lv);
        if (prevVelocities != 0u)
            pxgArenaStFloat4(prevVelocities + index * 32u + 0u, lv);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicAngularVelocity(uint data, uint gpuIndices, uint updateActorDataDesc,
    uint prevVelocities, uint nbElements, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint gBodySimPool = pxgArenaU(updateActorDataDesc + 0u);
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const uint bodySim = gBodySimPool + index * 224u;
        const float4 angularVelocityXYZ_maxPenBiasW = pxgArenaLdFloat4(bodySim + 16u);

        const PxgVec3 angVel = pxgArenaLdVec3(data + globalThreadIndex * 12u);
        const float4 av = float4(angVel.x, angVel.y, angVel.z, angularVelocityXYZ_maxPenBiasW.w);
        pxgArenaStFloat4(bodySim + 16u, av);
        if (prevVelocities != 0u)
            pxgArenaStFloat4(prevVelocities + index * 32u + 16u, av);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicForce(uint data, uint gpuIndices, uint updateActorDataDesc, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint gBodySimPool = pxgArenaU(updateActorDataDesc + 0u);
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const uint bodySim = gBodySimPool + index * 224u;

        const PxgVec3 force = pxgArenaLdVec3(data + globalThreadIndex * 12u);
        const float4 linearVelocityXYZ_inverseMassW = pxgArenaLdFloat4(bodySim + 0u);

        const PxgVec3 deltaLin = force * linearVelocityXYZ_inverseMassW.w;
        pxgArenaStFloat4(bodySim + 192u, float4(deltaLin.x, deltaLin.y, deltaLin.z, 0.0f));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void setRigidDynamicTorque(uint data, uint gpuIndices, uint updateActorDataDesc, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (globalThreadIndex < nbElements)
    {
        const uint gBodySimPool = pxgArenaU(updateActorDataDesc + 0u);
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);
        const uint bodySim = gBodySimPool + index * 224u;

        const PxgVec3 torque = pxgArenaLdVec3(data + globalThreadIndex * 12u);
        const float4 invInertia = pxgArenaLdFloat4(bodySim + 48u);

        const PxgMat33 inverseInertiaWorldSpace = pxgScTransformInertiaTensor(
            pxgVec3(invInertia.x, invInertia.y, invInertia.z),
            pxgMat33FromQuat(pxgArenaLdQuat(bodySim + 112u)));

        const PxgVec3 deltaAng = pxgMat33Transform(inverseInertiaWorldSpace, torque);
        pxgArenaStFloat4(bodySim + 208u, float4(deltaAng.x, deltaAng.y, deltaAng.z, 0.0f));
    }
}

void pxgScGetD6JointForceOrTorqueWgsl(bool extractForce, uint globalThreadIndex, uint data,
    uint gpuIndices, uint nbElements, uint constraintWriteBackBuffer, float oneOverDt,
    uint constraintIdMap, uint constraintIdMapSize)
{
    if (globalThreadIndex < nbElements)
    {
        const uint index = pxgArenaU(gpuIndices + globalThreadIndex * 4u);

        if ((index < constraintIdMapSize) &&
            pxgScIsJointDataIdValidWgsl(pxgArenaLdConstraintIdMapEntryWgsl(constraintIdMap + index * 4u)))
        {
            const PxgConstraintWritebackWgsl cwb = pxgArenaLdConstraintWritebackWgsl(constraintWriteBackBuffer + index * 32u);

            PxgVec3 v;
            if (extractForce)
                v = pxgLoad3(pxgArenaLdFloat4(cwb.linearImpulse_broken)) * oneOverDt;
            else
                v = pxgLoad3(pxgArenaLdFloat4(cwb.angularImpulse)) * oneOverDt;
            pxgArenaStVec3(data + globalThreadIndex * 12u, v);
        }
        else
        {
            pxgArenaStVec3(data + globalThreadIndex * 12u, pxgVec3Zero());
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getD6JointForces(uint data, uint gpuIndices, uint nbElements, uint constraintWriteBackBuffer,
    float oneOverDt, uint constraintIdMap, uint constraintIdMapSize,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    pxgScGetD6JointForceOrTorqueWgsl(true, globalThreadIndex, data, gpuIndices, nbElements,
        constraintWriteBackBuffer, oneOverDt, constraintIdMap, constraintIdMapSize);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void getD6JointTorques(uint data, uint gpuIndices, uint nbElements, uint constraintWriteBackBuffer,
    float oneOverDt, uint constraintIdMap, uint constraintIdMapSize,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint globalThreadIndex = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    pxgScGetD6JointForceOrTorqueWgsl(false, globalThreadIndex, data, gpuIndices, nbElements,
        constraintWriteBackBuffer, oneOverDt, constraintIdMap, constraintIdMapSize);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void copyRigidBodyVelocitiesToPrevious(uint prevVelocities, uint bodySimBufferDeviceData, uint nbElements,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint index = groupThreadId.x + pxgBlockDimX(256u) * groupId.x;

    if (index < nbElements)
    {
        const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(bodySimBufferDeviceData + index * 224u);
        const uint prev = prevVelocities + index * 32u;
        pxgArenaStFloat4(prev + 0u, pxgArenaLdFloat4(bodySim.linearVelocityXYZ_inverseMassW));
        pxgArenaStFloat4(prev + 16u, pxgArenaLdFloat4(bodySim.angularVelocityXYZ_maxPenBiasW));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void copyRigidBodyVelocitiesToPrevious(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgBodySimVelocities* prevVelocities, PxgBodySim* bodySimBufferDeviceData, uint nbElements)
{
    const uint index = groupThreadId.x + blockDimX * groupId.x;

    if (index < nbElements)
    {
        const PxgBodySim bodySim = bodySimBufferDeviceData[index];
        prevVelocities[index].linearVelocity = bodySim.linearVelocityXYZ_inverseMassW;
        prevVelocities[index].angularVelocity = bodySim.angularVelocityXYZ_maxPenBiasW;
    }
}
#endif
