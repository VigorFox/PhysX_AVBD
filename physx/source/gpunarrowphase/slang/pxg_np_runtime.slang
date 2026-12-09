// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Portable device runtime for the PhysX GPU narrowphase.
//
// Builds on the shared device foundation (gpudevice/slang) instead of
// duplicating the warp primitives, grid helpers and PxVec3/PxQuat mirrors.
// This file adds only the narrowphase type mirrors and the shared
// contact-patch / material-combiner device helpers.
//
// Mapping notes:
//   __shfl_sync(m, v, l)        -> WaveShuffle(v, l)
//   __shfl_xor_sync(m, v, k)    -> WaveShuffle(v, lane ^ k)
//   __shfl_up_sync(m, v, d)     -> WaveShuffle(v, lane - d)   (guarded)
//   __ballot_sync(m, p)         -> WaveActiveBallot(p).x
//   __any_sync / __all_sync     -> WaveActiveAnyTrue / WaveActiveAllTrue
//   __popc / __ffs / __clz      -> countbits / firstbitlow+1 / 31-firstbithigh
//   __syncthreads               -> GroupMemoryBarrierWithGroupSync
//   atomicAdd / atomicOr / ...  -> InterlockedAdd / InterlockedOr / ...
//   __constant__                -> static const

#ifndef PXG_NP_SLANG_RUNTIME_H
#define PXG_NP_SLANG_RUNTIME_H

#include "../../gpudevice/slang/pxg_shared_types.slang"

static const float PXG_MAX_REAL = 3.40282346638528859811704183484516925e+38f;
static const float PXG_EPS_REAL = 1.1920928955078125e-07f;

// ---------------------------------------------------------------------------
// Atomics that return the previous value (atomicAdd), plus the pointer
// difference helpers Slang has no operator for.

uint pxgAtomicAddU32(uint* target, uint v)
{
    uint original;
    InterlockedAdd(*target, v, original);
    return original;
}

int pxgAtomicAddI32(int* target, int v)
{
    int original;
    InterlockedAdd(*target, v, original);
    return original;
}

uint pxgPtrDiffU8(uint8_t* p, uint8_t* base) { return uint((uint64_t)p - (uint64_t)base); }
// float* difference, so the byte delta is scaled by sizeof(float).
uint pxgPtrDiffF32(float* p, float* base) { return uint(((uint64_t)p - (uint64_t)base) / 4ull); }

float pxgQuatDot(PxgQuat a, PxgQuat b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// PxTransform::transformInv
PxgVec3 pxgTransformInvPoint(PxgTransform t, PxgVec3 v) { return pxgQuatRotateInv(t.q, v - t.p); }

// ===========================================================================
// Narrowphase type mirrors.
//
// Layouts mirror the host C++ structs byte-for-byte.
// ===========================================================================

// PxgMeshScale, PxgShape, PxgContactManagerInput, PxsContactManagerOutput,
// PxContactPatch, PxContact, PxsCachedTransform, PxgAlignedQuat, and
// PxgAlignedTransform are provided by ../../gpudevice/slang/pxg_shared_types.slang.

// PxsContactManagerStatusFlag.
static const uint PXG_CM_eHAS_NO_TOUCH = 1u << 0;
static const uint PXG_CM_eHAS_TOUCH = 1u << 1;
static const uint PXG_CM_eREQUEST_CONSTRAINTS = 1u << 3;
static const uint PXG_CM_eHAS_CCD_RETOUCH = 1u << 4;
static const uint PXG_CM_eDIRTY_MANAGER = 1u << 5;
static const uint PXG_CM_eTOUCH_KNOWN = PXG_CM_eHAS_NO_TOUCH | PXG_CM_eHAS_TOUCH;
static const uint PXG_CM_eSTATIC_OR_KINEMATIC = 1u << 6;

// PxContactPatch and PxContact come from pxg_shared_types.slang.

// PxFrictionPatch -- 52 bytes.
struct PxFrictionPatch
{
    PxgVec3 anchorPositions[2];
    PxgVec3 anchorImpulses[2];
    uint anchorCount;
};

// PxNodeIndex -- 8 bytes.
struct PxgNodeIndex
{
    uint64_t mInd;
};

// PxGpuContactPair -- 80 bytes.
struct PxGpuContactPair
{
    uint8_t* contactPatches;
    uint8_t* contactPoints;
    float* contactForces;
    uint8_t* frictionPatches;
    uint transformCacheRef0;
    uint transformCacheRef1;
    PxgNodeIndex nodeIndex0;
    PxgNodeIndex nodeIndex1;
    uint64_t actor0;
    uint64_t actor1;
    uint16_t nbContacts;
    uint16_t nbPatches;
};

// PxsMaterialData -- 24 bytes.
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
};

// PxsCachedTransform comes from pxg_shared_types.slang.

// PxgPatchAndContactCounters -- 16 bytes.
struct PxgPatchAndContactCounters
{
    uint patchesBytes;
    uint contactsBytes;
    uint forceAndIndiceBytes;
    uint overflowError;
};

static const uint PXG_OVERFLOW_NO_OVERFLOW = 0u;
static const uint PXG_OVERFLOW_CONTACT_BUFFER = 1u << 0;
static const uint PXG_OVERFLOW_FORCE_BUFFER = 1u << 1;
static const uint PXG_OVERFLOW_PATCH_BUFFER = 1u << 2;

// PxsTorsionalFrictionData -- 8 bytes.
struct PxsTorsionalFrictionData
{
    float mTorsionalPatchRadius;
    float mMinTorsionalRadius;
};

// PxgPairManagementData -- 88 bytes on a 64-bit host.
struct PxgPairManagementData
{
    PxgContactManagerInput* mContactManagerInputData;
    PxsContactManagerOutput* mContactManagerOutputData;
    uint64_t* mCpuContactManagerMapping;
    uint64_t* mShapeInteractions;
    float* mRestDistances;
    PxsTorsionalFrictionData* mTorsionalData;
    uint* mTempAccumulator;
    uint* mBlockSharedAccumulator;
    uint* mRemoveIndices;
    uint mNbPairs;
    uint mNbToRemove;
    uint64_t mPersistentContactManagers;
};

#if PXG_WGSL
struct PxgPairManagementDataWgsl
{
    uint mContactManagerInputData;
    uint mContactManagerOutputData;
    uint mCpuContactManagerMapping;
    uint mShapeInteractions;
    uint mRestDistances;
    uint mTorsionalData;
    uint mTempAccumulator;
    uint mBlockSharedAccumulator;
    uint mRemoveIndices;
    uint mNbPairs;
    uint mNbToRemove;
    uint mPersistentContactManagersLo;
    uint mPersistentContactManagersHi;
};

PxgPairManagementDataWgsl pxgArenaLdPairManagementDataWgsl(uint w)
{
    PxgPairManagementDataWgsl d;
    d.mContactManagerInputData = pxgArenaU(w + 0u);
    d.mContactManagerOutputData = pxgArenaU(w + 8u);
    d.mCpuContactManagerMapping = pxgArenaU(w + 16u);
    d.mShapeInteractions = pxgArenaU(w + 24u);
    d.mRestDistances = pxgArenaU(w + 32u);
    d.mTorsionalData = pxgArenaU(w + 40u);
    d.mTempAccumulator = pxgArenaU(w + 48u);
    d.mBlockSharedAccumulator = pxgArenaU(w + 56u);
    d.mRemoveIndices = pxgArenaU(w + 64u);
    d.mNbPairs = pxgArenaU(w + 72u);
    d.mNbToRemove = pxgArenaU(w + 76u);
    d.mPersistentContactManagersLo = pxgArenaU(w + 80u);
    d.mPersistentContactManagersHi = pxgArenaU(w + 84u);
    return d;
}
#endif

// PxCombineMode::Enum
static const uint PXG_COMBINE_AVERAGE = 0u;static const uint PXG_COMBINE_MIN = 1u;
static const uint PXG_COMBINE_MULTIPLY = 2u;
static const uint PXG_COMBINE_MAX = 3u;

// PxMaterialFlag::Enum
static const uint PXG_MF_DISABLE_FRICTION = 1u << 0;
static const uint PXG_MF_DISABLE_STRONG_FRICTION = 1u << 1;
static const uint PXG_MF_IMPROVED_PATCH_FRICTION = 1u << 2;

// PxGeometryType::Enum. This tree inserts eCONVEXCORE and eTETRAHEDRONMESH,
// so every value past eBOX is shifted by two relative to stock PhysX 5.9.
static const uint PXG_GEOMETRY_SPHERE = 0u;
static const uint PXG_GEOMETRY_PLANE = 1u;
static const uint PXG_GEOMETRY_CAPSULE = 2u;
static const uint PXG_GEOMETRY_BOX = 3u;
static const uint PXG_GEOMETRY_CONVEXCORE = 4u;
static const uint PXG_GEOMETRY_CONVEXMESH = 5u;
static const uint PXG_GEOMETRY_PARTICLE_SYSTEM = 6u;
static const uint PXG_GEOMETRY_TETRAHEDRONMESH = 7u;
static const uint PXG_GEOMETRY_TRIANGLEMESH = 8u;
static const uint PXG_GEOMETRY_HEIGHTFIELD = 9u;
static const uint PXG_GEOMETRY_CUSTOM = 10u;
static const uint PXG_GEOMETRY_COUNT = 11u;

// PxgNarrowPhaseBlockDims / PxgNarrowPhaseGridDims (PxgNpKernelIndices.h).
static const uint PXG_NP_REMOVE_CONTACT_MANAGERS_BLOCK = 512u;
static const uint PXG_NP_COMPACT_LOST_FOUND_PAIRS_BLOCK = 512u;
static const uint PXG_NP_FINISH_CONTACTS_BLOCK = 128u;
static const uint PXG_NP_EARLY_OUT_KERNEL_BLOCK = 128u;
static const uint PXG_NP_COLLIDE_KERNEL_BLOCK = 128u;
static const uint PXG_NP_INITIALIZE_MANIFOLDS_BLOCK = 512u;
static const uint PXG_NP_COMPRESS_CONTACT_BLOCK = 256u;

static const uint PXG_NP_REMOVE_CONTACT_MANAGERS_GRID = 32u;
static const uint PXG_NP_COMPACT_LOST_FOUND_PAIRS_GRID = 32u;
static const uint PXG_NP_EARLY_OUT_KERNEL_GRID = 32u;
static const uint PXG_NP_COLLIDE_KERNEL_GRID = 32u;
static const uint PXG_NP_INITIALIZE_MANIFOLDS_GRID = 128u;
static const uint PXG_NP_COMPRESS_CONTACT_GRID = 32u;

static const uint PXG_MAX_PCM_CONTACTS = 4u;
static const uint PXG_MAX_NUM_POINTS_PER_CONTACT_PATCH = 6u;
static const uint PXG_NUM_TMP_CONTACTS_PER_PAIR = 32u;

// PxgAlignedQuat / PxgAlignedTransform come from pxg_shared_types.slang.

PxgAlignedQuat pxgAlignedQuat(float x, float y, float z, float w)
{
    PxgAlignedQuat q;
    q.q = float4(x, y, z, w);
    return q;
}

// PxgPersistentContactManifold -- 16-byte aligned.
struct PxgPersistentContactManifold
{
    float4 mLocalNormal_PenW[4];
    float4 mLocalContactA[4];
    float4 mLocalContactB[4];
    float4 mRelativePos;
    PxgAlignedQuat mQuatA;
    PxgAlignedQuat mQuatB;
    uint mNbContacts;
    uint mNbWarmStartPoints;
    uint mWarmStartA;
    uint mWarmStartB;
};

// PxgContact (PxgPersistentContactManifold.h) -- 48 bytes.
struct PxgManifoldContact
{
    PxgVec3 pointA;
    PxgVec3 pointB;
    PxgVec3 normal;
    float penetration;
    uint triIndex;
    uint pad;
};

static const uint PXG_MULTIMANIFOLD_MAX_SUBMANIFOLDS = 4u;
static const uint PXG_SUBMANIFOLD_MAX_CONTACTS = 6u;

// PxgPersistentContactMultiManifold -- 16-byte aligned.
struct PxgPersistentContactMultiManifold
{
    PxgManifoldContact mContacts[4][6];
    uint mNbContacts[4];
    PxgAlignedTransform mRelativeTransform;
    uint mNbManifolds;
    uint pad[3]; // PX_ALIGN(16) tail padding -> 1216 bytes
};

// ---------------------------------------------------------------------------
// PxContactPatch / PxContact stream helpers (PxContact.h).

static const uint PXG_CONTACT_PATCH_eHAS_FACE_INDICES = 1u;
static const uint PXG_CONTACT_PATCH_eMODIFIABLE = 2u;
static const uint PXG_CONTACT_PATCH_eFORCE_NO_RESPONSE = 4u;
static const uint PXG_CONTACT_PATCH_eHAS_MODIFIED_MASS_RATIOS = 8u;
static const uint PXG_CONTACT_PATCH_eHAS_TARGET_VELOCITY = 16u;
static const uint PXG_CONTACT_PATCH_eHAS_MAX_IMPULSE = 32u;
static const uint PXG_CONTACT_PATCH_eREGENERATE_PATCHES = 64u;
static const uint PXG_CONTACT_PATCH_eCOMPRESSED_MODIFIED_CONTACT = 128u;

// PxConstraintInvMassScale: { PxReal linear0; PxReal linear1; PxReal angular0; PxReal angular1; }
// PxContactPatch::mMassModification is stored as four floats; the helpers below
// mirror the member names the reference kernels use.
float pxgPatchInvMassScale0(PxContactPatch p) { return p.mMassModification[0]; }
float pxgPatchInvMassScale1(PxContactPatch p) { return p.mMassModification[1]; }
float pxgPatchInvInertiaScale0(PxContactPatch p) { return p.mMassModification[2]; }
float pxgPatchInvInertiaScale1(PxContactPatch p) { return p.mMassModification[3]; }

// ---------------------------------------------------------------------------
// PxBounds3 mirror is provided by pxg_shared_math.slang.

// ---------------------------------------------------------------------------
// Material combiner (materialCombiner.cuh + PxsMaterialCombiner.h).

float pxgCombineMaterialValue(float a, float b, uint mode)
{
    switch (mode)
    {
    case PXG_COMBINE_MIN: return min(a, b);
    case PXG_COMBINE_MULTIPLY: return a * b;
    case PXG_COMBINE_MAX: return max(a, b);
    default: return (a + b) * 0.5f;
    }
}

void pxgCombineMaterials(PxsMaterialData mat0, PxsMaterialData mat1,
    out float combinedStaticFriction, out float combinedDynamicFriction,
    out float combinedRestitution, out uint combinedFlags, out float combinedDamping)
{
    combinedFlags = uint(mat0.flags) & uint(mat1.flags);

    const uint fricMode = (combinedFlags & PXG_MF_DISABLE_FRICTION) != 0u
        ? PXG_COMBINE_MIN : uint(mat0.fricCombineMode);
    combinedStaticFriction = pxgCombineMaterialValue(mat0.staticFriction, mat1.staticFriction, fricMode);
    combinedDynamicFriction = pxgCombineMaterialValue(mat0.dynamicFriction, mat1.dynamicFriction, fricMode);
    combinedRestitution = pxgCombineMaterialValue(mat0.restitution, mat1.restitution, uint(mat0.restCombineMode));
    combinedDamping = pxgCombineMaterialValue(mat0.damping, mat1.damping, uint(mat0.dampingCombineMode));
}

void pxgCombineMaterialsIndexed(PxsMaterialData* materials, uint index0, uint index1,
    out float combinedStaticFriction, out float combinedDynamicFriction,
    out float combinedRestitution, out uint combinedFlags, out float combinedDamping)
{
    pxgCombineMaterials(materials[index0], materials[index1], combinedStaticFriction,
        combinedDynamicFriction, combinedRestitution, combinedFlags, combinedDamping);
}

// ---------------------------------------------------------------------------
// u32 bit-field helpers (PxUtilities / cutil_math).

uint pxgU32Low(uint v) { return v & 0xffffu; }
uint pxgU32High(uint v) { return v >> 16; }
uint pxgU16Low(uint v) { return v & 0xffu; }
uint pxgU16High(uint v) { return (v >> 8) & 0xffu; }

uint pxgMergeU16(uint hi, uint lo)
{
    return (hi << 16) | lo;
}

uint pxgMergeU8U8(uint hi, uint lo)
{
    return (hi << 8) | lo;
}

// ---------------------------------------------------------------------------
// Contact patch stream helpers (contactPatchUtils.cuh).

uint pxgSetContactPointAndForcePointers(PxsContactManagerOutput* cmOutputs,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint8_t* startContactPoints, uint8_t* startContactForces,
    uint contactBytesLimit, uint forceBytesLimit, uint workIndex, uint nbContacts)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;

    if (nbContacts != 0u)
    {
        PxsContactManagerOutput* output = &cmOutputs[workIndex];

        contactByteOffset = pxgAtomicAddU32(&patchAndContactCounters->contactsBytes, 16u * nbContacts);
        forceAndIndiceByteOffset = pxgAtomicAddU32(&patchAndContactCounters->forceAndIndiceBytes, 4u * nbContacts);

        if ((contactByteOffset + 16u) > contactBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_CONTACT_BUFFER);
            contactByteOffset = 0xFFFFFFFFu;
        }

        if ((forceAndIndiceByteOffset + 4u) > forceBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_FORCE_BUFFER);
            forceAndIndiceByteOffset = 0xFFFFFFFFu;
        }

        if (contactByteOffset != 0xFFFFFFFFu)
        {
            output->contactForces = (float*)(startContactForces + forceAndIndiceByteOffset);
            output->contactPoints = startContactPoints + contactByteOffset;
        }
        else
        {
            output->contactForces = (float*)0;
            output->contactPoints = (uint8_t*)0;
        }
    }

    return contactByteOffset;
}

uint pxgRegisterContactPatch(PxsContactManagerOutput* cmOutputs,
    PxgPatchAndContactCounters* patchAndContactCounters,
    uint* touchChangeFlags, uint* patchChangeFlags,
    uint8_t* startContactPatches, uint patchBytesLimit, uint workIndex, uint nbContacts)
{
    uint* allflagsPtr = (uint*)(&((cmOutputs + workIndex)->allflagsStart));
    const uint allflags = allflagsPtr[0];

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
    touchChangeFlags[workIndex] = change ? 1u : 0u;
    patchChangeFlags[workIndex] = (prevPatches != numPatches) ? 1u : 0u;

    allflagsPtr[0] = pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), pxgMergeU8U8(numPatches, 0u));

    cmOutputs[workIndex].nbContacts = uint16_t(nbContacts);

    uint patchIndex = 0xFFFFFFFFu;
    if (nbContacts != 0u)
    {
        patchIndex = pxgAtomicAddU32(&patchAndContactCounters->patchesBytes, 64u);

        if ((patchIndex + 64u) > patchBytesLimit)
        {
            InterlockedOr(patchAndContactCounters->overflowError, PXG_OVERFLOW_PATCH_BUFFER);
            patchIndex = 0xFFFFFFFFu;

            statusFlags &= (~PXG_CM_eTOUCH_KNOWN);
            statusFlags |= PXG_CM_eHAS_NO_TOUCH;

            allflagsPtr[0] = pxgMergeU16(pxgMergeU8U8(prevPatches, statusFlags), 0u);
            cmOutputs[workIndex].nbContacts = 0u;

            touchChangeFlags[workIndex] = previouslyHadTouch ? 1u : 0u;
            patchChangeFlags[workIndex] = (prevPatches != 0u) ? 1u : 0u;
        }
        else
        {
            (cmOutputs + workIndex)->contactPatches = startContactPatches + patchIndex;
        }
    }
    return patchIndex;
}

void pxgInsertIntoPatchStream(PxsMaterialData* materials, uint8_t* patchStream,
    PxgShape shape0, PxgShape shape1, uint patchIndex, PxgVec3 normal, uint nbContacts)
{
    if (patchIndex != 0xFFFFFFFFu)
    {
        float combinedStaticFriction;
        float combinedDynamicFriction;
        float combinedRestitution;
        uint combinedFlags;
        float combinedDamping;

        const uint materialIndex0 = shape0.materialIndex;
        const uint materialIndex1 = shape1.materialIndex;

        pxgCombineMaterialsIndexed(materials, materialIndex0, materialIndex1,
            combinedStaticFriction, combinedDynamicFriction, combinedRestitution,
            combinedFlags, combinedDamping);

        PxContactPatch* patch = (PxContactPatch*)(patchStream + patchIndex);
        patch->normal = normal;
        patch->nbContacts = uint8_t(nbContacts);
        patch->startContactIndex = 0;
        patch->staticFriction = combinedStaticFriction;
        patch->dynamicFriction = combinedDynamicFriction;
        patch->damping = combinedDamping;
        patch->restitution = combinedRestitution;
        patch->materialIndex0 = uint16_t(materialIndex0);
        patch->materialIndex1 = uint16_t(materialIndex1);
        patch->materialFlags = uint8_t(combinedFlags);
        patch->internalFlags = 0;
        patch->mMassModification[0] = 1.0f;
        patch->mMassModification[1] = 1.0f;
        patch->mMassModification[2] = 1.0f;
        patch->mMassModification[3] = 1.0f;
    }
}

#if PXG_WGSL
PxsMaterialData pxgArenaLdMaterialDataWgsl(uint materials, uint index)
{
    const uint w = materials + index * 24u;
    PxsMaterialData m;
    m.dynamicFriction = pxgArenaF(w + 0u);
    m.staticFriction = pxgArenaF(w + 4u);
    m.restitution = pxgArenaF(w + 8u);
    m.damping = pxgArenaF(w + 12u);
    const uint word16 = pxgArenaU(w + 16u);
    m.flags = word16 & 0xFFFFu;
    m.fricCombineMode = (word16 >> 16u) & 0xFFu;
    m.restCombineMode = (word16 >> 24u) & 0xFFu;
    m.dampingCombineMode = pxgArenaU(w + 20u) & 0xFFu;
    return m;
}

void pxgCombineMaterialsIndexedWgsl(uint materials, uint index0, uint index1,
    out float combinedStaticFriction, out float combinedDynamicFriction,
    out float combinedRestitution, out uint combinedFlags, out float combinedDamping)
{
    pxgCombineMaterials(pxgArenaLdMaterialDataWgsl(materials, index0),
        pxgArenaLdMaterialDataWgsl(materials, index1), combinedStaticFriction,
        combinedDynamicFriction, combinedRestitution, combinedFlags, combinedDamping);
}

uint pxgSetContactPointAndForcePointersWgsl(uint cmOutputs, uint patchAndContactCounters,
    uint2 startContactPoints, uint2 startContactForces,
    uint contactBytesLimit, uint forceBytesLimit, uint workIndex, uint nbContacts)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;
    const uint outAddr = cmOutputs + workIndex * 48u;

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

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
        pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
    }
    else
    {
        pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
        pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
    }

    return contactByteOffset;
}

uint pxgRegisterContactPatchWgsl(uint cmOutputs, uint patchAndContactCounters,
    uint touchChangeFlags, uint patchChangeFlags,
    uint2 startContactPatches, uint patchBytesLimit, uint workIndex, uint nbContacts)
{
    const uint outAddr = cmOutputs + workIndex * 48u;
    const uint allflags = pxgArenaU(outAddr + 32u);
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
    pxgArenaSetU(touchChangeFlags + workIndex * 4u, change ? 1u : 0u);
    pxgArenaSetU(patchChangeFlags + workIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);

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

            pxgArenaSetU(touchChangeFlags + workIndex * 4u, previouslyHadTouch ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + workIndex * 4u, (prevPatches != 0u) ? 1u : 0u);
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
    return patchIndex;
}

uint pxgSetContactPointAndForcePointersScratchWgsl(uint cmOutputs, uint contactBytesLimit,
    uint forceBytesLimit, uint2 startContactPoints, uint2 startContactForces,
    uint workIndex, uint nbContacts)
{
    uint contactByteOffset = 0xFFFFFFFFu;
    uint forceAndIndiceByteOffset = 0xFFFFFFFFu;
    const uint outAddr = cmOutputs + workIndex * 48u;

    if (nbContacts != 0u)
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
            contactByteOffset = 0xFFFFFFFFu;
        }
    }

    if (contactByteOffset != 0xFFFFFFFFu)
    {
        pxgArenaStUint2(outAddr + 8u, pxgAddU64(startContactPoints, contactByteOffset));
        pxgArenaStUint2(outAddr + 16u, pxgAddU64(startContactForces, forceAndIndiceByteOffset));
    }
    else
    {
        pxgArenaStUint2(outAddr + 8u, uint2(0u, 0u));
        pxgArenaStUint2(outAddr + 16u, uint2(0u, 0u));
    }

    return contactByteOffset;
}

uint pxgRegisterContactPatchScratchWgsl(uint cmOutputs, uint touchChangeFlags,
    uint patchChangeFlags, uint2 startContactPatches, uint patchBytesLimit,
    uint workIndex, uint nbContacts)
{
    const uint outAddr = cmOutputs + workIndex * 48u;
    const uint allflags = pxgArenaU(outAddr + 32u);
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
    pxgArenaSetU(touchChangeFlags + workIndex * 4u, change ? 1u : 0u);
    pxgArenaSetU(patchChangeFlags + workIndex * 4u, (prevPatches != numPatches) ? 1u : 0u);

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

            pxgArenaSetU(touchChangeFlags + workIndex * 4u, previouslyHadTouch ? 1u : 0u);
            pxgArenaSetU(patchChangeFlags + workIndex * 4u, (prevPatches != 0u) ? 1u : 0u);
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
    return patchIndex;
}

void pxgStoreContactPatchWgsl(uint patchAddr, PxgVec3 normal, uint nbContacts,
    uint startContactIndex, float staticFriction, float dynamicFriction, float damping,
    float restitution, uint materialIndex0, uint materialIndex1, uint materialFlags,
    uint internalFlags)
{
    pxgArenaStFloat4(patchAddr + 0u, float4(1.0f, 1.0f, 1.0f, 1.0f));
    pxgArenaStVec3(patchAddr + 16u, normal);
    pxgArenaSetF(patchAddr + 28u, restitution);
    pxgArenaSetF(patchAddr + 32u, dynamicFriction);
    pxgArenaSetF(patchAddr + 36u, staticFriction);
    pxgArenaSetF(patchAddr + 40u, damping);
    pxgArenaSetU(patchAddr + 44u,
        (startContactIndex & 0xFFFFu) | ((nbContacts & 0xFFu) << 16u) | ((materialFlags & 0xFFu) << 24u));
    pxgArenaSetU(patchAddr + 48u,
        (internalFlags & 0xFFFFu) | ((materialIndex0 & 0xFFFFu) << 16u));
    pxgArenaSetU(patchAddr + 52u, materialIndex1 & 0xFFFFu);
    pxgArenaSetU(patchAddr + 56u, 0u);
    pxgArenaSetU(patchAddr + 60u, 0u);
}

void pxgInsertIntoPatchStreamWgsl(uint materials, uint patchStream,
    PxgShapeWgsl shape0, PxgShapeWgsl shape1, uint patchIndex, PxgVec3 normal, uint nbContacts)
{
    if (patchIndex != 0xFFFFFFFFu)
    {
        float combinedStaticFriction;
        float combinedDynamicFriction;
        float combinedRestitution;
        uint combinedFlags;
        float combinedDamping;

        const uint materialIndex0 = shape0.materialIndex;
        const uint materialIndex1 = shape1.materialIndex;

        pxgCombineMaterialsIndexedWgsl(materials, materialIndex0, materialIndex1,
            combinedStaticFriction, combinedDynamicFriction, combinedRestitution,
            combinedFlags, combinedDamping);

        pxgStoreContactPatchWgsl(patchStream + patchIndex, normal, nbContacts, 0u,
            combinedStaticFriction, combinedDynamicFriction, combinedDamping,
            combinedRestitution, materialIndex0, materialIndex1, combinedFlags, 0u);
    }
}
#endif

// ---------------------------------------------------------------------------
// MeshScaling (cudaNpCommon.h).

struct PxgMeshScaling
{
    PxgVec3 scale;
    PxgQuat rotation;
    bool idtMeshScale;
    bool flipNormal;
};

PxgMeshScaling pxgMeshScalingCreate(PxgVec3 scale, PxgQuat rotation)
{
    PxgMeshScaling m;
    m.scale = scale;
    m.rotation = rotation;
    m.idtMeshScale = (scale.x == 1.0f && scale.y == 1.0f && scale.z == 1.0f);
    m.flipNormal = ((scale.x * scale.y * scale.z) < 0.0f);
    return m;
}

PxgVec3 pxgScalingVertex2Shape(PxgMeshScaling m, PxgVec3 v)
{
    PxgVec3 temp = pxgQuatRotate(m.rotation, v);
    temp.x *= m.scale.x;
    temp.y *= m.scale.y;
    temp.z *= m.scale.z;
    return pxgQuatRotateInv(m.rotation, temp);
}

PxgVec3 pxgScalingShape2Vertex(PxgMeshScaling m, PxgVec3 v)
{
    PxgVec3 temp = pxgQuatRotate(m.rotation, v);
    temp.x /= m.scale.x;
    temp.y /= m.scale.y;
    temp.z /= m.scale.z;
    return pxgQuatRotateInv(m.rotation, temp);
}

PxgVec3 pxgScalingVertex2ShapeNormalVector(PxgMeshScaling m, PxgVec3 n)
{
    return pxgScalingShape2Vertex(m, n);
}

PxgVec3 pxgScalingShape2VertexNormalVector(PxgMeshScaling m, PxgVec3 n)
{
    return pxgScalingVertex2Shape(m, n);
}

void pxgScalingGetShapeSpaceVert(PxgMeshScaling m, inout PxgVec3 triV0, inout PxgVec3 triV1, inout PxgVec3 triV2,
    out PxgVec3 v0, out PxgVec3 v1, out PxgVec3 v2)
{
    if (m.idtMeshScale)
    {
        v0 = triV0;
        v1 = triV1;
        v2 = triV2;
    }
    else
    {
        triV0 = pxgScalingVertex2Shape(m, triV0);
        triV1 = pxgScalingVertex2Shape(m, triV1);
        triV2 = pxgScalingVertex2Shape(m, triV2);
        v0 = triV0;
        v1 = m.flipNormal ? triV2 : triV1;
        v2 = m.flipNormal ? triV1 : triV2;
    }
}

PxgVec3 pxgVertex2Shape(PxgVec3 v, PxgVec3 scale, PxgQuat rotation)
{
    PxgVec3 temp = pxgQuatRotate(rotation, v);
    temp.x *= scale.x;
    temp.y *= scale.y;
    temp.z *= scale.z;
    return pxgQuatRotateInv(rotation, temp);
}

PxgVec3 pxgShape2Vertex(PxgVec3 v, PxgVec3 scale, PxgQuat rotation)
{
    PxgVec3 temp = pxgQuatRotate(rotation, v);
    temp.x /= scale.x;
    temp.y /= scale.y;
    temp.z /= scale.z;
    return pxgQuatRotateInv(rotation, temp);
}

PxgVec3 pxgVertex2ShapeNormalVector(PxgVec3 n, PxgVec3 scale, PxgQuat rotation)
{
    return pxgShape2Vertex(n, scale, rotation);
}

PxgVec3 pxgShape2VertexNormalVector(PxgVec3 n, PxgVec3 scale, PxgQuat rotation)
{
    return pxgVertex2Shape(n, scale, rotation);
}

static const float PXG_MESH_MANIFOLD_EPSILON = 0.05f;
static const float PXG_BOX_MARGIN_RATIO = 0.25f;

float pxgCalculatePCMConvexMargin(float4 extents_, PxgVec3 scale, float toleranceLength)
{
    const PxgVec3 extents = pxgVec3(extents_.x * scale.x, extents_.y * scale.y, extents_.z * scale.z);
    const float mn = min(min(extents.x, extents.y), extents.z);
    const float toleranceMargin = toleranceLength * PXG_MESH_MANIFOLD_EPSILON;
    return min((mn * PXG_BOX_MARGIN_RATIO), toleranceMargin);
}

float pxgCalculatePCMConvexMarginVec(PxgVec3 extents, float toleranceLength)
{
    const float mn = min(min(extents.x, extents.y), extents.z);
    const float toleranceMargin = toleranceLength * PXG_MESH_MANIFOLD_EPSILON;
    return min((mn * PXG_BOX_MARGIN_RATIO), toleranceMargin);
}

float pxgMaxTransformPositionDelta(PxgVec3 curP, PxgVec3 preP)
{
    const PxgVec3 deltaP = curP - preP;
    return max(abs(deltaP.x), max(abs(deltaP.y), abs(deltaP.z)));
}

// __constant__ arrays become `static const` (Slang has no constant bank).
static const float pxgLocalInvalidateThresholdsConvex[5] = { 0.5f, 0.125f, 0.25f, 0.375f, 0.375f };
static const float pxgLocalInvalidateQuatThresholdsConvex[5] = { 0.9998f, 0.9999f, 0.9999f, 0.9999f, 0.9999f };
static const float pxgLocalInvalidateThresholdsSphere[3] = { 0.5f, 0.1f, 0.75f };
static const float pxgLocalInvalidateQuatThresholdsSphere[3] = { 0.9995f, 0.9999f, 0.9997f };
static const float pxgLocalInvalidateQuatThresholdsConvexPlane[5] = { 0.99996f, 0.99996f, 0.99996f, 0.99996f, 0.99996f };

bool pxgInvalidateBoxConvex(PxgVec3 curRelPos, PxgQuat curQuatA, PxgQuat curQuatB,
    PxgVec3 preRelPos, PxgQuat preRelQuatA, PxgQuat preRelQuatB,
    float minMargin, float radiusA, float radiusB,
    uint manifold_NumContacts, float* local_invalidateThresholds, float* local_invalidateQuatThresholds)
{
    const float ratio = local_invalidateThresholds[manifold_NumContacts];
    const float thresholdP = minMargin * ratio;
    const float deltaP = pxgMaxTransformPositionDelta(curRelPos, preRelPos);

    const float thresholdQ = local_invalidateQuatThresholds[manifold_NumContacts];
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

// ---------------------------------------------------------------------------
// Triangle32Data / Triangle32DataPad (tri32Data.h).

struct PxgTriangle32Data
{
    uint v[3];
};

struct PxgTriangle32DataPad
{
    uint v[3];
    uint pad;
};

PxgTriangle32DataPad pxgTriangle32DataPadFromTri(PxgTriangle32Data t)
{
    PxgTriangle32DataPad r;
    r.v[0] = t.v[0];
    r.v[1] = t.v[1];
    r.v[2] = t.v[2];
    r.pad = 0u;
    return r;
}

// ---------------------------------------------------------------------------
// float4 <-> PxVec3 / PxQuat helpers (typeHelpers.h).

PxgVec3 pxgFloat4ToVec3(float4 d) { return pxgVec3(d.x, d.y, d.z); }
float4 pxgVec3ToFloat4(PxgVec3 d) { return float4(d.x, d.y, d.z, 0.0f); }
PxgQuat pxgFloat4ToQuat(float4 d) { return pxgQuat(d.x, d.y, d.z, d.w); }
float4 pxgQuatToFloat4(PxgQuat d) { return float4(d.x, d.y, d.z, d.w); }

void pxgTransformToFloat4s(PxgTransform transform, out float4 pos, out float4 rot)
{
    pos = float4(transform.p.x, transform.p.y, transform.p.z, 0.0f);
    rot = float4(transform.q.x, transform.q.y, transform.q.z, transform.q.w);
}

PxgTransform pxgFloat4sToTransform(float4 pos, float4 rot)
{
    PxgTransform t;
    t.p = pxgVec3(pos.x, pos.y, pos.z);
    t.q = pxgQuat(rot.x, rot.y, rot.z, rot.w);
    return t;
}

// ---------------------------------------------------------------------------
// PxSwap

void pxgSwapU32(inout uint a, inout uint b) { const uint t = a; a = b; b = t; }
void pxgSwapVec3(inout PxgVec3 a, inout PxgVec3 b) { const PxgVec3 t = a; a = b; b = t; }
void pxgSwapTransform(inout PxgTransform a, inout PxgTransform b) { const PxgTransform t = a; a = b; b = t; }
void pxgSwapCachedTransform(inout PxsCachedTransform a, inout PxsCachedTransform b)
{
    const PxsCachedTransform t = a;
    a = b;
    b = t;
}

// ---------------------------------------------------------------------------
// isValidTet (cudaNpCommon.h)

bool pxgIsValidTet(PxgVec3 worldV0, PxgVec3 worldV1, PxgVec3 worldV2, PxgVec3 worldV3)
{
    return pxgDot(worldV1 - worldV0, pxgCross(worldV2 - worldV0, worldV3 - worldV0)) > 1e-9f;
}

#endif
