// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Device mirrors for the particle-system descriptors:
//   PxgParticleSystem.h, PxParticleBuffer.h (PxDiffuseParticleParams),
//   PxPBDParticleSystem.h (PxParticleFlag), PxParticleSystemFlag.h
// plus the gpucommon `particleSystem.cuh` / `gridCal.cuh` device helpers.
//
// Layouts mirror the host C++ headers byte-for-byte.

#ifndef PXG_SC_DESCS_PARTICLE_SLANG_H
#define PXG_SC_DESCS_PARTICLE_SLANG_H

#include "pxg_sc_descs_sim.slang"
#include "pxg_sc_runtime.slang"

static const uint PXG_SC_EMPTY_CELL = 0xffffffffu;

// PxParticleFlag
static const uint PXG_SC_PARTICLE_DISABLE_SELF_COLLISION = 1u << 0;
static const uint PXG_SC_PARTICLE_DISABLE_RIGID_COLLISION = 1u << 1;
static const uint PXG_SC_PARTICLE_FULL_DIFFUSE_ADVECTION = 1u << 2;
static const uint PXG_SC_PARTICLE_ENABLE_SPECULATIVE_CCD = 1u << 3;

// PxParticlePhaseFlag
static const uint PXG_SC_PARTICLE_PHASE_SELF_COLLIDE = 1u << 20;
static const uint PXG_SC_PARTICLE_PHASE_SELF_COLLIDE_FILTER = 1u << 21;
static const uint PXG_SC_PARTICLE_PHASE_FLUID = 1u << 22;

// ---------------------------------------------------------------------------
// PxParticleBuffer.h

struct PxDiffuseParticleParams
{
    float threshold;
    float lifetime;
    float airDrag;
    float bubbleDrag;
    float buoyancy;
    float kineticEnergyWeight;
    float pressureWeight;
    float divergenceWeight;
    float collisionDecay;
    uint8_t useAccurateVelocity;
    uint8_t pad[3];
};

// ---------------------------------------------------------------------------
// PxgParticleSystem.h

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

static const uint PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE = 12u;
static const uint PXG_SC_MAX_STATIC_CONTACTS_PER_MESH = 6u;

struct PxgParticleContactInfo
{
    float4 mNormal_PenW;
};

struct PxgParticlePrimitiveConstraintBlock
{
    float4 raXn_velMultiplierW[32];
    float4 normal_errorW[32];
    float4 fricTan0_invMass0[32];
    float4 raXnF0_velMultiplierW[32];
    float4 raXnF1_velMultiplierW[32];
    uint64_t rigidId[32];
    uint64_t particleId[32];
};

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
    PxDiffuseParticleParams mParams;

    float4* mDiffusePositions_LifeTime;
    float4* mDiffuseVelocities;

    uint mMaxNumParticles;
    int* mNumDiffuseParticles;
    int* mNumActiveDiffuseParticles;

    uint mStartIndex;

    uint mFlags;
};

struct PxgParticleSystem
{
    // PxGpuParticleSystem base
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

    PxsParticleMaterialData* mParticleMaterials;
    PxGpuParticleData mCommonData;

    // PxgParticleSystem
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

struct PxgParticlePrimitiveContact
{
    PxgVec4 normal_pen;

    uint64_t rigidId;
    uint64_t particleId;
};

// ---------------------------------------------------------------------------
// particleSystem.cuh / utils.cuh helpers.

// blockCopy<uint2>: copy `size` bytes in 16-byte chunks.
void pxgScBlockCopyU32x4(uint4* dest, uint4* source, uint size)
{
    const uint num = size / 16u;
    for (uint i = pxgLaneIndex(); i < num; i += PXG_WARP_SIZE)
        dest[i] = source[i];
}

float pxgScDot3(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// warpScanExclusive over the lanes selected by `mask`.
uint pxgScWarpScanExclusive(uint mask, uint threadIndexInWarp)
{
    return countbits(mask & ((1u << threadIndexInWarp) - 1u));
}

#endif
