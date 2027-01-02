// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/particlesystem.cu
// (34 entry points).
//
// Portability notes:
//   * `__shared__ PxU8 particleSystemMemory[sizeof(PxgParticleSystem)]` plus
//     `blockCopy<uint2>` becomes a file-scope `groupshared PxgParticleSystem`
//     and a plain struct assignment (same bytes); Slang cannot take a general
//     pointer into `groupshared` memory.
//   * `fetch()` is a plain load; `__ldg` has no portable equivalent.
//   * `__ballot_sync` / `__popc` / `__shfl_sync` / `warpScan` / `warpReduction`
//     become `pxgBallot` / `countbits` / `pxgShfl` / `pxgWarpScanExclusiveAdd`
//     / `pxgWarpReduction{Min,Max}`.
//   * `__syncwarp()` becomes `GroupMemoryBarrier()` (fence only). Every use
//     below guards thread-private data, so no execution barrier is required.
//   * `reinterpret_cast<PxNodeIndex&>` becomes `pxgScBitCastNodeIndex`.
//   * `PxgParticleSystemKernelBlockDim` / `...GridDim` are folded to constants.

#ifndef PXG_SC_PARTICLESYSTEM_SLANG_H
#define PXG_SC_PARTICLESYSTEM_SLANG_H

#include "pxg_sc_deformable.slang"

// PxParticleSystemFlag.h: PxParticleBufferFlag
static const uint PXG_SC_PARTICLE_BUFFER_UPDATE_POSITION = 1u << 0;
static const uint PXG_SC_PARTICLE_BUFFER_UPDATE_VELOCITY = 1u << 1;
static const uint PXG_SC_PARTICLE_BUFFER_UPDATE_PHASE = 1u << 2;
static const uint PXG_SC_PARTICLE_BUFFER_UPDATE_RESTPOSITION = 1u << 3;

// PxPBDParticleSystem.h: PxParticleLockFlag
static const uint PXG_SC_PARTICLE_LOCK_X = 1u << 0;
static const uint PXG_SC_PARTICLE_LOCK_Y = 1u << 1;
static const uint PXG_SC_PARTICLE_LOCK_Z = 1u << 2;

// PxgParticleSystemCoreKernelIndices.h
static const uint PXG_SC_PS_BLOCKDIM_UPDATEBOUND = 1024u;
static const uint PXG_SC_PS_BLOCKDIM_UPDATEGRID = 1024u;
static const uint PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA = 512u;
static const uint PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA = 32u;
static const uint PXG_SC_PS_NUM_WARPS_UPDATEBOUND = 32u;

static const float PXG_SC_MAX_F32 = 3.402823466e+38f;

// Removed groupshared PxgParticleSystem pxgScParticleSystemMemoryPS to avoid Workgroup PSB pointers.

// ps_updateBoundFirstPassLaunch / ps_updateBoundSecondPassLaunch
groupshared float pxgScUpdateBoundMin[3][32];
groupshared float pxgScUpdateBoundMax[3][32];
groupshared float pxgScUpdateBoundBound[6];

// ps_reorderDataAndFindCellStartLaunch
groupshared uint pxgScSharedHash[PXG_SC_PS_BLOCKDIM_UPDATEGRID + 1u];

// ps_findStartEndParticleFirstLaunch / ps_findStartEndParticleSecondLaunch
#if PXG_WGSL
// WGSL has no 64-bit integers; the sorted particle id is kept as two words.
groupshared uint pxgScSortedParticleIdLo[PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + 1u];
groupshared uint pxgScSortedParticleIdHi[PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + 1u];
#else
groupshared uint64_t pxgScSortedParticleId[PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + 1u];
#endif
groupshared uint pxgScWarpAccumulator[32];
groupshared uint pxgScBlockAccumulator;
groupshared uint pxgScBlockAccum[PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA];
groupshared uint pxgScTotalPairs;

// PxParticleGpu.h phase helpers. The shared runtime's PXG_PARTICLE_PHASE_FLUID
// predates PxParticlePhaseFlag and does not match the host enum, so this module
// uses the PXG_SC_* constants from pxg_sc_descs_particle.slang.
static const uint PXG_SC_PARTICLE_PHASE_GROUP_MASK = 0x000fffffu;

static const uint PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS = 32u;
groupshared uint pxgScSelfCollideCache[PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS * 64u + 256u];

#if !PXG_WGSL
uint pxgScGetGroup(uint phase) { return phase & PXG_SC_PARTICLE_PHASE_GROUP_MASK; }
bool pxgScGetFluid(uint phase) { return (phase & PXG_SC_PARTICLE_PHASE_FLUID) != 0u; }
bool pxgScGetSelfCollide(uint phase) { return (phase & PXG_SC_PARTICLE_PHASE_SELF_COLLIDE) != 0u; }
bool pxgScGetSelfCollideFilter(uint phase)
{
    return (phase & PXG_SC_PARTICLE_PHASE_SELF_COLLIDE_FILTER) != 0u;
}

// PxgParticleSystem.h: getParticleMaterial.
PxsPBDMaterialData pxgScGetPBDMaterial(PxsParticleMaterialData* materials, uint id, uint stride)
{
    return *(PxsPBDMaterialData*)((uint8_t*)materials + id * stride);
}

PxgNodeIndex pxgScBitCastNodeIndex(uint64_t v)
{
    PxgNodeIndex n;
    n.mID = uint(v & 0xffffffffull);
    n.mLinkID = uint(v >> 32ull);
    return n;
}

// gridCal.cuh: getParticleSpeculativeContactVolume.
float pxgScGetParticleSpeculativeContactVolume(out PxgVec3 cVolumePos, PxgVec3 currentPos,
    PxgVec3 predictedPos, float contactDist, bool isDiffuse, bool isTGS)
{
    const float scaleInvPGS = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_PGS;
    const float scaleInvTGS = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_TGS;
    const float scaleInvDiffuse = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_DIFFUSE;

    float scaleInv;
    if (isDiffuse)
        scaleInv = scaleInvDiffuse;
    else
        scaleInv = isTGS ? scaleInvTGS : scaleInvPGS;

    const PxgVec3 cVolumeOffset = (predictedPos - currentPos) * scaleInv * 0.5f;
    cVolumePos = currentPos + cVolumeOffset;
    return pxgMagnitude(cVolumeOffset) + contactDist;
}

// particleSystem.cuh
float pxgScSqr(float x) { return x * x; }
PxgVec3 pxgMin3(PxgVec3 a, PxgVec3 b) { return pxgVec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
PxgVec3 pxgMax3(PxgVec3 a, PxgVec3 b) { return pxgVec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }
float pxgScW(float x, float kSpiky1, float kInvRadius) { return kSpiky1 * pxgScSqr(1.0f - x * kInvRadius); }
float pxgScDWdx(float x, float kSpiky2, float kInvRadius) { return -kSpiky2 * (1.0f - x * kInvRadius); }

// particleSystem.cuh: findBufferIndexFromUniqueId (currently unused by the
// migrated entries but part of the reference translation unit).
uint pxgScFindBufferIndexFromUniqueId(PxgParticleSystem particleSystem, uint uniqueBufferId)
{
    const uint length = particleSystem.mCommonData.mNumParticleBuffers;
    if (length == 0u)
        return 0u;

    uint* values = particleSystem.mParticleBufferSortedUniqueIds;

    uint l = 0u;
    uint r = length;
    while (l < r)
    {
        const uint m = (l + r) / 2u;
        if (values[m] > uniqueBufferId)
            r = m;
        else
            l = m + 1u;
    }
    return particleSystem.mParticleBufferSortedUniqueIdsOriginalIndex[r - 1u];
}

// particlesystem.cu: InvSqrt / SafeNormalize / cube / quart / oct.
float pxgScInvSqrt(float x) { return 1.0f / sqrt(x); }
float pxgScPsCube(float x) { return x * x * x; }
float pxgScQuart(float x) { return x * x * x * x; }
float pxgScOct(float x)
{
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return x4 * x4;
}

PxgVec3 pxgScSafeNormalize(PxgVec3 v, PxgVec3 fallback)
{
    const float l = pxgMagnitudeSquared(v);
    if (l > 0.0f)
        return v * pxgScInvSqrt(l);
    return fallback;
}

float pxgScWCohesion(float x, float kCohesion1, float kCohesion2, float kInvRadius)
{
    const float w = x * kInvRadius;
    return kCohesion1 * pxgScPsCube(w) + kCohesion2 * pxgScSqr(w) - 1.0f;
}

// ---------------------------------------------------------------------------
// PxgVelocityPackTGS / PxgVelocityReader (dataReadWriteHelper.cuh).

struct PxgVelocityPackTGS
{
    PxgVec3 linVel;
    PxgVec3 angVel;
    PxgVec3 linDelta;
    PxgVec3 angDelta;
};

void pxgScReadVelocitiesTGS(PxgPrePrepDesc* preDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, uint numSolverBodies,
    PxgNodeIndex rigidId, out PxgVelocityPackTGS result)
{
    uint* solverBodyIndices = preDesc->solverBodyIndices;
    float4* artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    const uint nbArticulations = artiCoreDesc->nbArticulations;
    const uint artiOffset = maxLinks * nbArticulations;
    float4* solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;

    const uint solverBodyIdx = pxgNodeIndexIsStaticBody(rigidId) ? 0u : solverBodyIndices[pxgNodeIndexIndex(rigidId)];

    if (pxgNodeIndexIsArticulation(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * maxLinks;
        float4* vels = &artiLinkVelocities[index];
        const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

        const float4 linearVelocity = vels[linkID];
        const float4 angularVelocity = vels[linkID + artiOffset];
        const float4 linDelta = vels[linkID + artiOffset + artiOffset];
        const float4 angDelta = vels[linkID + artiOffset + artiOffset + artiOffset];

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = solverBodyDeltaVel[solverBodyIdx];
        const float4 vel1 = solverBodyDeltaVel[solverBodyIdx + numSolverBodies];
        const float4 vel2 = solverBodyDeltaVel[solverBodyIdx + numSolverBodies + numSolverBodies];

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
}

// ---------------------------------------------------------------------------
// ps_stepParticlesLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_stepParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float dt, float invTotalDt,
    bool isFirstIteration, bool isTGS, bool externalForcesEveryTgsIterationEnabled, PxgVec3 gravity)
{
    PxgParticleSystem particleSystem = particleSystems[groupId.y];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    float4* srcPositions =
        isFirstIteration ? particleSystem.mSortedOriginPos_InvMass : particleSystem.mSortedPositions_InvMass;
    float4* positions = particleSystem.mSortedPositions_InvMass;
    float4* vels = particleSystem.mSortedVelocities;
    float4* deltaP = particleSystem.mSortedDeltaP;

    uint* phases = particleSystem.mSortedPhaseArray;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    if (globalThreadIndex < numParticles)
    {
        const uint phase = phases[globalThreadIndex];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const float cflVel = particleSystem.mData.mMaxVelocity;

        const float4 tPos = srcPositions[globalThreadIndex];
        if (tPos.w != 0.0f)
        {
            PxgVec3 vel = pxgLoad3(vels[globalThreadIndex]);

            bool velChanged = false;
            if (externalForcesEveryTgsIterationEnabled)
            {
                const float damping = 1.0f - min(1.0f, mat.damping * dt);
                vel = (vel + gravity * mat.gravityScale * dt) * damping;
                velChanged = true;
            }

            const float velLimit = cflVel;

            if (pxgMagnitudeSquared(vel) > velLimit * velLimit)
            {
                vel = pxgNormalized(vel) * velLimit;
                velChanged = true;
            }

            const PxgVec3 dlta = isFirstIteration ? pxgVec3(0.0f, 0.0f, 0.0f) : pxgLoad3(deltaP[globalThreadIndex]);

            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

            const PxgVec3 delta = vel * dt;

            const PxgVec3 pos = oldPos + delta;

            const PxgVec3 totalDelta = delta + dlta;

            if (velChanged)
                vels[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tPos.w);

            positions[globalThreadIndex] = float4(pos.x, pos.y, pos.z, tPos.w);
            deltaP[globalThreadIndex] = float4(totalDelta.x, totalDelta.y, totalDelta.z, tPos.w);
        }
    }
}

// ---------------------------------------------------------------------------
// ps_updateUnsortedArrayLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUnsortedArrayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.z];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        float4* unsortedPositions = (float4*)particleSystem.mUnsortedPositions_InvMass;
        float4* unsortedVels = (float4*)particleSystem.mUnsortedVelocities;
        float4* unsortedRestArray = (float4*)particleSystem.mRestArray;
        uint* unsortedPhases = particleSystem.mUnsortedPhaseArray;

        PxgParticleSimBuffer buffer = particleSystem.mParticleSimBuffers[bufferIndex];
        const uint offset = particleSystem.mParticleBufferRunsum[bufferIndex];

        float4* particles = buffer.mPositionInvMasses;
        float4* velocities = buffer.mVelocities;
        float4* restPose = buffer.mRestPositions;
        uint* phases = buffer.mPhases;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

        const uint flags = buffer.mFlags;

        if (globalThreadIndex < buffer.mNumActiveParticles)
        {
            const uint ind = offset + globalThreadIndex;
            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_POSITION) != 0u)
                unsortedPositions[ind] = particles[globalThreadIndex];

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_VELOCITY) != 0u)
                unsortedVels[ind] = velocities[globalThreadIndex];

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_PHASE) != 0u)
                unsortedPhases[ind] = phases[globalThreadIndex];

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_RESTPOSITION) != 0u && restPose != (float4*)0)
                unsortedRestArray[ind] = restPose[globalThreadIndex];
        }
    }
}

// ---------------------------------------------------------------------------
// ps_updateUserBufferLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUserBufferLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.z];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        float4* unsortedPositions = (float4*)particleSystem.mUnsortedPositions_InvMass;
        float4* unsortedVels = (float4*)particleSystem.mUnsortedVelocities;

        PxgParticleSimBuffer buffer = particleSystem.mParticleSimBuffers[bufferIndex];
        const uint offset = particleSystem.mParticleBufferRunsum[bufferIndex];

        float4* particles = buffer.mPositionInvMasses;
        float4* velocities = buffer.mVelocities;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

        if (globalThreadIndex < buffer.mNumActiveParticles)
        {
            const uint ind = offset + globalThreadIndex;
            particles[globalThreadIndex] = unsortedPositions[ind];
            velocities[globalThreadIndex] = unsortedVels[ind];
        }

        if (globalThreadIndex == 0u)
            particleSystem.mParticleSimBuffers[bufferIndex].mFlags = 0u;
    }
}

// ---------------------------------------------------------------------------
// ps_preIntegrateLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_preIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgVec3 gravity, float dt, bool isTGS,
    bool externalForcesEveryTgsIterationEnabled)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    uint* contactCounts = particleSystem.mOneWayContactCount;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    float4* positions = (float4*)particleSystem.mUnsortedPositions_InvMass;
    float4* vels = (float4*)particleSystem.mUnsortedVelocities;
    float4* oriPositions = (float4*)particleSystem.mOriginPos_InvMass;

    float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;

    uint* phases = particleSystem.mUnsortedPhaseArray;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    if (globalThreadIndex < numParticles)
    {
        const uint activeIndex = globalThreadIndex;
        const uint phase = phases[activeIndex];

        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const float damping = 1.0f - min(1.0f, mat.damping * dt);

        const PxgVec3 tGravity = gravity * mat.gravityScale;

        const float4 tPos = positions[activeIndex];
        PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);

        oriPositions[activeIndex] = tPos;

        PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);
        if (tPos.w != 0.0f)
        {
            const PxgVec3 tVel = pxgLoad3(vels[activeIndex]);

            PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);

            vel = (tVel + tGravity * dt) * damping;

            const float forwardProjectionStepScale = isTGS ? PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_TGS
                                                         : PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_PGS;
            delta = vel * dt * forwardProjectionStepScale;

            pos += delta;

            positions[activeIndex] = float4(pos.x, pos.y, pos.z, tPos.w);
        }

        if (!externalForcesEveryTgsIterationEnabled)
            vels[activeIndex] = float4(vel.x, vel.y, vel.z, tPos.w);

        // initialize to zero
        accumDeltaP[globalThreadIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        contactCounts[globalThreadIndex] = 0u;

        float2* oneWayForces = particleSystem.mOneWayForces;
        for (uint i = globalThreadIndex; i < (PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE * numParticles);
             i += numParticles)
        {
            oneWayForces[i] = float2(0.0f, 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// ps_preDiffuseIntegrateLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_preDiffuseIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgVec3 gravity, float dt)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint numParticles = uint(particleSystem.mNumDiffuseParticles[0]);

    float4* positions = (float4*)particleSystem.mDiffusePosition_LifeTime;
    float4* vels = (float4*)particleSystem.mDiffuseVelocity;
    float4* oriPositions = (float4*)particleSystem.mDiffuseOriginPos_LifeTime;
    uint* contactCounts = particleSystem.mDiffuseOneWayContactCount;

    if (globalThreadIndex < numParticles)
    {
        const float4 tPos = positions[globalThreadIndex];

        oriPositions[globalThreadIndex] = tPos;

        const PxgVec3 tVel = pxgLoad3(vels[globalThreadIndex]);

        const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

        const PxgVec3 vel = tVel + gravity * dt;

        const PxgVec3 pos = oldPos + vel * dt;

        positions[globalThreadIndex] = float4(pos.x, pos.y, pos.z, tPos.w);

        vels[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tPos.w);

        // reset count. If contactCounts is null, this means solver is pbd
        if (contactCounts != (uint*)0)
            contactCounts[globalThreadIndex] = 0u;
    }
}

// ---------------------------------------------------------------------------
// ps_updateBoundFirstPassLaunch

[shader("compute")]
[numthreads(32, 32, 1)]
void ps_updateBoundFirstPassLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint id, bool isTGS, PxgBounds3* bounds)
{
    const uint numWarpsPerBlock = PXG_SC_PS_NUM_WARPS_UPDATEBOUND;

    const uint warpIndex = groupThreadId.y;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    PxgParticleSystem particleSystem = particleSystems[id];
    const uint numDiffuseParticles =
        (particleSystem.mCommonData.mMaxDiffuseParticles > 0u) ? uint(particleSystem.mNumDiffuseParticles[0]) : 0u;
    const uint numParticles = max(particleSystem.mCommonData.mNumParticles, numDiffuseParticles);
    const uint globalWarpIndex = groupId.x * numWarpsPerBlock + warpIndex;
    const uint globalThreadIndex = threadIndexInWarp + PXG_WARP_SIZE * globalWarpIndex;

    float4* currentPositions = (float4*)particleSystem.mOriginPos_InvMass;
    float4* predictedPositions = (float4*)particleSystem.mUnsortedPositions_InvMass;
    float4* currentDiffusePositions = (float4*)particleSystem.mDiffuseOriginPos_LifeTime;
    float4* predictedDiffusePositions = (float4*)particleSystem.mDiffusePosition_LifeTime;

    PxgVec3 minPos = pxgVec3(PXG_SC_MAX_F32, PXG_SC_MAX_F32, PXG_SC_MAX_F32);
    PxgVec3 maxPos = pxgVec3(-PXG_SC_MAX_F32, -PXG_SC_MAX_F32, -PXG_SC_MAX_F32);

    if (globalThreadIndex < numParticles)
    {
        const bool enableCCD = (particleSystem.mData.mFlags & PXG_SC_PARTICLE_ENABLE_SPECULATIVE_CCD) > 0u;
        if (globalThreadIndex < particleSystem.mCommonData.mNumParticles)
        {
            const PxgVec3 predictedPos = pxgLoad3(predictedPositions[globalThreadIndex]);
            if (enableCCD)
            {
                const PxgVec3 currentPos = pxgLoad3(currentPositions[globalThreadIndex]);
                PxgVec3 cVolumePos;
                const float cVolumeRadius =
                    pxgScGetParticleSpeculativeContactVolume(cVolumePos, currentPos, predictedPos, 0.0f, false, isTGS);
                minPos = cVolumePos - pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
                maxPos = cVolumePos + pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
            }
            else
            {
                minPos = predictedPos;
                maxPos = predictedPos;
            }
        }

        if (globalThreadIndex < numDiffuseParticles)
        {
            const PxgVec3 predictedPos = pxgLoad3(predictedDiffusePositions[globalThreadIndex]);
            if (enableCCD)
            {
                const PxgVec3 currentPos = pxgLoad3(currentDiffusePositions[globalThreadIndex]);
                PxgVec3 cVolumePos;
                const float cVolumeRadius =
                    pxgScGetParticleSpeculativeContactVolume(cVolumePos, currentPos, predictedPos, 0.0f, true, isTGS);
                minPos = pxgMin3(minPos, cVolumePos - pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius));
                maxPos = pxgMax3(maxPos, cVolumePos + pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius));
            }
            else
            {
                minPos = pxgMin3(minPos, predictedPos);
                maxPos = pxgMax3(maxPos, predictedPos);
            }
        }
    }

    float maxv[3];
    float minv[3];
    minv[0] = pxgWarpReductionMin(minPos.x);
    minv[1] = pxgWarpReductionMin(minPos.y);
    minv[2] = pxgWarpReductionMin(minPos.z);

    maxv[0] = pxgWarpReductionMax(maxPos.x);
    maxv[1] = pxgWarpReductionMax(maxPos.y);
    maxv[2] = pxgWarpReductionMax(maxPos.z);

    // result stored in the last thread in the warp (31)
    if (threadIndexInWarp == 31u)
    {
        pxgScUpdateBoundMin[0][warpIndex] = minv[0];
        pxgScUpdateBoundMax[0][warpIndex] = maxv[0];

        pxgScUpdateBoundMin[1][warpIndex] = minv[1];
        pxgScUpdateBoundMax[1][warpIndex] = maxv[1];

        pxgScUpdateBoundMin[2][warpIndex] = minv[2];
        pxgScUpdateBoundMax[2][warpIndex] = maxv[2];
    }

    GroupMemoryBarrierWithGroupSync();

    if (warpIndex < 3u)
    {
        const float newMin = pxgWarpReductionMin(pxgScUpdateBoundMin[warpIndex][threadIndexInWarp]);
        const float newMax = pxgWarpReductionMax(pxgScUpdateBoundMax[warpIndex][threadIndexInWarp]);

        // the final result will be in thread 31
        if (threadIndexInWarp == 31u)
        {
            if (warpIndex == 0u)
            {
                bounds[groupId.x].minimum.x = newMin;
                bounds[groupId.x].maximum.x = newMax;
            }
            else if (warpIndex == 1u)
            {
                bounds[groupId.x].minimum.y = newMin;
                bounds[groupId.x].maximum.y = newMax;
            }
            else
            {
                bounds[groupId.x].minimum.z = newMin;
                bounds[groupId.x].maximum.z = newMax;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ps_updateBoundSecondPassLaunch

[shader("compute")]
[numthreads(32, 32, 1)]
void ps_updateBoundSecondPassLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint id, PxgBounds3* bounds, uint numBounds, PxgBounds3* boundArray,
    float* contactDists, uint elemIndex)
{
    const uint warpIndex = groupThreadId.y;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    if (warpIndex == 0u && threadIndexInWarp < 3u)
    {
        pxgScUpdateBoundBound[threadIndexInWarp] = PXG_SC_MAX_F32;
        pxgScUpdateBoundBound[threadIndexInWarp + 3u] = -PXG_SC_MAX_F32;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint numIterations = (numBounds + PXG_SC_PS_BLOCKDIM_UPDATEBOUND - 1u) / PXG_SC_PS_BLOCKDIM_UPDATEBOUND;

    float minv[3];
    float maxv[3];
    for (uint i = 0; i < numIterations; ++i)
    {
        const uint boundIndex = groupThreadId.x + warpIndex * PXG_WARP_SIZE + i * PXG_SC_PS_BLOCKDIM_UPDATEBOUND;

        PxgBounds3 bound;
        bound.minimum = pxgVec3(PXG_SC_MAX_F32, PXG_SC_MAX_F32, PXG_SC_MAX_F32);
        bound.maximum = pxgVec3(-PXG_SC_MAX_F32, -PXG_SC_MAX_F32, -PXG_SC_MAX_F32);
        if (boundIndex < numBounds)
            bound = bounds[boundIndex];

        minv[0] = pxgWarpReductionMin(bound.minimum.x);
        minv[1] = pxgWarpReductionMin(bound.minimum.y);
        minv[2] = pxgWarpReductionMin(bound.minimum.z);

        maxv[0] = pxgWarpReductionMax(bound.maximum.x);
        maxv[1] = pxgWarpReductionMax(bound.maximum.y);
        maxv[2] = pxgWarpReductionMax(bound.maximum.z);

        minv[0] = pxgShfl(minv[0], 31u);
        minv[1] = pxgShfl(minv[1], 31u);
        minv[2] = pxgShfl(minv[2], 31u);

        maxv[0] = pxgShfl(maxv[0], 31u);
        maxv[1] = pxgShfl(maxv[1], 31u);
        maxv[2] = pxgShfl(maxv[2], 31u);

        if (threadIndexInWarp == 31u)
        {
            pxgScUpdateBoundMin[0][warpIndex] = minv[0];
            pxgScUpdateBoundMax[0][warpIndex] = maxv[0];

            pxgScUpdateBoundMin[1][warpIndex] = minv[1];
            pxgScUpdateBoundMax[1][warpIndex] = maxv[1];

            pxgScUpdateBoundMin[2][warpIndex] = minv[2];
            pxgScUpdateBoundMax[2][warpIndex] = maxv[2];
        }

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex < 3u && threadIndexInWarp == 0u)
        {
            float newMin = PXG_SC_MAX_F32;
            float newMax = -PXG_SC_MAX_F32;
            for (uint w = 0u; w < 32u; ++w)
            {
                newMin = min(newMin, pxgScUpdateBoundMin[warpIndex][w]);
                newMax = max(newMax, pxgScUpdateBoundMax[warpIndex][w]);
            }

            pxgScUpdateBoundBound[warpIndex] = min(pxgScUpdateBoundBound[warpIndex], newMin);
            pxgScUpdateBoundBound[warpIndex + 3u] = max(pxgScUpdateBoundBound[warpIndex + 3u], newMax);
        }

        // required because the next loop iteration writes into sMin / sMax again
        GroupMemoryBarrierWithGroupSync();
    }

    // sMinMax is written above and read below
    GroupMemoryBarrierWithGroupSync();

    if (warpIndex == 0u && threadIndexInWarp < 6u)
    {
        const float contactDist = contactDists[elemIndex];

        // compute min(0-2) max(3-5)
        const float value = threadIndexInWarp < 3u ? (pxgScUpdateBoundBound[threadIndexInWarp] - contactDist)
                                                   : (pxgScUpdateBoundBound[threadIndexInWarp] + contactDist);

        if (threadIndexInWarp == 0u)
            boundArray[elemIndex].minimum.x = value;
        else if (threadIndexInWarp == 1u)
            boundArray[elemIndex].minimum.y = value;
        else if (threadIndexInWarp == 2u)
            boundArray[elemIndex].minimum.z = value;
        else if (threadIndexInWarp == 3u)
            boundArray[elemIndex].maximum.x = value;
        else if (threadIndexInWarp == 4u)
            boundArray[elemIndex].maximum.y = value;
        else
            boundArray[elemIndex].maximum.z = value;

        const uint mask = 0x3Fu;
        // compute bound center
        const float boundCenter = (pxgShfl(value, threadIndexInWarp + 3u) + value) * 0.5f;

        if (threadIndexInWarp == 0u)
            particleSystems[id].mData.mBoundCenter.x = boundCenter;
        else if (threadIndexInWarp == 1u)
            particleSystems[id].mData.mBoundCenter.y = boundCenter;
        else if (threadIndexInWarp == 2u)
            particleSystems[id].mData.mBoundCenter.z = boundCenter;
    }
}

// ---------------------------------------------------------------------------
// ps_calculateHashLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_calculateHashLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const float cellWidth = particleSystem.mCommonData.mGridCellWidth;

    uint* hashArray = particleSystem.mGridParticleHash;
    uint* particleIndex = particleSystem.mSortedToUnsortedMapping;

    const uint index = groupThreadId.x + groupId.x * blockDimX;

    if (index >= numParticles)
        return;

    float4* pos_invmass = (float4*)particleSystem.mUnsortedPositions_InvMass;

    const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX,
        particleSystem.mCommonData.mGridSizeY, particleSystem.mCommonData.mGridSizeZ);

    const float4 pos = pos_invmass[index];

    const int3 gridPos = pxgCalcGridPos(pos, cellWidth);

    const uint hashValue = pxgCalcGridHash(gridPos, gridSize);

    hashArray[index] = hashValue;
    particleIndex[index] = index;
}

// ---------------------------------------------------------------------------
// ps_calculateHashForDiffuseParticlesLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_calculateHashForDiffuseParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.y];
    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint maxParticles = particleSystem.mCommonData.mMaxDiffuseParticles;
    const uint numParticles = uint(particleSystem.mNumDiffuseParticles[0]);
    const float cellWidth = particleSystem.mCommonData.mGridCellWidth;

    const uint index = groupThreadId.x + groupId.x * blockDimX;

    if (index >= maxParticles)
        return;

    uint* hashArray = particleSystem.mDiffuseGridParticleHash;
    uint* particleIndex = particleSystem.mDiffuseSortedToUnsortedMapping;

    particleIndex[index] = index;

    if (index >= numParticles)
    {
        hashArray[index] = PXG_SC_EMPTY_CELL;
        return;
    }

    float4* posLife = (float4*)particleSystem.mDiffusePosition_LifeTime;

    const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX, particleSystem.mCommonData.mGridSizeY,
        particleSystem.mCommonData.mGridSizeZ);

    const float4 pos = posLife[index];

    const int3 gridPos = pxgCalcGridPos(pos, cellWidth);
    const uint hashValue = pxgCalcGridHash(gridPos, gridSize);

    hashArray[index] = hashValue;
}

// ---------------------------------------------------------------------------
// ps_reorderDataAndFindCellStartLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_reorderDataAndFindCellStartLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint id)
{
    PxgParticleSystem particleSystem = particleSystems[id];

    const uint index = groupThreadId.x + groupId.x * blockDimX;
    const bool isDiffuseParticlesThread = groupId.z == 1u;

    uint numParticles = particleSystem.mCommonData.mNumParticles;
    uint* gridParticleHash = particleSystem.mGridParticleHash;
    uint* gridParticleIndex = particleSystem.mSortedToUnsortedMapping;
    uint* cellStart = particleSystem.mCellStart;
    uint* cellEnd = particleSystem.mCellEnd;
    uint* reverseLookup = particleSystem.mUnsortedToSortedMapping;

    if (isDiffuseParticlesThread)
    {
        // Early termination if there are no diffuse particles or is not using PBD
        if (particleSystem.mCommonData.mMaxDiffuseParticles == 0u)
            return;

        numParticles = uint(particleSystem.mNumDiffuseParticles[0]);
        gridParticleHash = particleSystem.mDiffuseGridParticleHash;
        gridParticleIndex = particleSystem.mDiffuseSortedToUnsortedMapping;
        cellStart = particleSystem.mDiffuseCellStart;
        cellEnd = particleSystem.mDiffuseCellEnd;
        reverseLookup = particleSystem.mDiffuseUnsortedToSortedMapping;
    }

    uint hash = 0u;

    if (index < numParticles)
    {
        hash = gridParticleHash[index];

        // Load hash data into shared memory so that we can look at the
        // neighbouring particle's hash value without loading two hash values
        // per thread.
        pxgScSharedHash[groupThreadId.x + 1u] = hash;

        if (index > 0u && groupThreadId.x == 0u)
        {
            // first thread in block must load neighbour particle hash
            pxgScSharedHash[0] = gridParticleHash[index - 1u];
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // common buffers
    float4* pos = (float4*)particleSystem.mUnsortedPositions_InvMass;
    float4* vel = (float4*)particleSystem.mUnsortedVelocities;

    float4* sortedPos = (float4*)particleSystem.mSortedPositions_InvMass;
    float4* sortedVel0 = (float4*)particleSystem.mSortedVelocities;

    float4* origin_pos = (float4*)particleSystem.mOriginPos_InvMass;
    float4* sortedOriginPos = (float4*)particleSystem.mSortedOriginPos_InvMass;

    if (isDiffuseParticlesThread)
    {
        pos = (float4*)particleSystem.mDiffusePosition_LifeTime;
        vel = (float4*)particleSystem.mDiffuseVelocity;

        sortedPos = (float4*)particleSystem.mDiffuseSortedPos_LifeTime;
        sortedVel0 = (float4*)particleSystem.mDiffuseSortedVel;

        origin_pos = (float4*)particleSystem.mDiffuseOriginPos_LifeTime;
        sortedOriginPos = (float4*)particleSystem.mDiffuseSortedOriginPos_LifeTime;
    }

    // regular particles only
    uint* phases = particleSystem.mUnsortedPhaseArray;

    float4* sortedDeltaP = (float4*)particleSystem.mSortedDeltaP;
    uint* sortedPhases = particleSystem.mSortedPhaseArray;

    if (index < numParticles)
    {
        const uint sortedIndex = gridParticleIndex[index];

        const float4 p = pos[sortedIndex];
        const float4 v = vel[sortedIndex];

        const uint otherHash = pxgScSharedHash[groupThreadId.x];

        if (index == 0u || hash != otherHash)
        {
            cellStart[hash] = index;

            if (index > 0u)
                cellEnd[otherHash] = index;
        }

        if (index == numParticles - 1u)
            cellEnd[hash] = index + 1u;

        sortedPos[index] = p;
        sortedVel0[index] = v;
        reverseLookup[sortedIndex] = index;

        const float4 orig = origin_pos[sortedIndex];
        sortedOriginPos[index] = orig;

        if (!isDiffuseParticlesThread)
        {
            sortedDeltaP[index] = float4(p.x - orig.x, p.y - orig.y, p.z - orig.z, p.w);
            sortedPhases[index] = phases[sortedIndex];
        }
    }
}

// ---------------------------------------------------------------------------
// SelfCollideCache / collideCell / ps_selfCollisionLaunch

// SelfCollideCache::selfCollisions[32][64] is indexed by threadIdx.x, which the
// reference launch (blockDim 256) runs past the 64 columns. The flat array is
// padded so the reference's (row, lane) addressing stays in bounds here.

uint pxgScCollideCell(uint particleIndex0, uint startIndex, uint endIndex, uint maxNeighborhood,
    float contactDistanceSq, float filterDistanceSq, PxgVec3 p0, float4* sortedPose, float4* restPositions,
    PxgParticleSystem sParticleSystem, uint stride, uint currentCount, uint* collisionIndex, uint phase,
    uint* sortedPhases, PxgVec3 restP, bool selfCollideFilter, uint* particleIndices,
    float2* collisionForces, uint threadIdx, inout bool hasSolidNeighbor)
{
    uint numCollidedParticles = currentCount;

    if (startIndex != PXG_SC_EMPTY_CELL) // cell is not empty
    {
        uint index = currentCount * stride;

        const bool selfCollide = pxgScGetSelfCollide(phase);

        uint nextPhase = sortedPhases[startIndex];
        float4 nextPos = sortedPose[startIndex];
        uint nextRestIndex = 0u;
        if (selfCollideFilter)
            nextRestIndex = particleIndices[startIndex];

        for (uint particleIndex1 = startIndex;
             particleIndex1 < endIndex && numCollidedParticles < maxNeighborhood; particleIndex1++)
        {
            const uint phase2 = nextPhase;
            const float4 pos2 = nextPos;
            const uint particleId = nextRestIndex;

            if ((particleIndex1 + 1u) < endIndex)
            {
                nextPhase = sortedPhases[particleIndex1 + 1u];
                nextPos = sortedPose[particleIndex1 + 1u];
                if (selfCollideFilter)
                    nextRestIndex = particleIndices[particleIndex1 + 1u];
            }

            if (particleIndex1 != particleIndex0) // check not colliding with self
            {
                const bool sameGroup = pxgScGetGroup(phase) == pxgScGetGroup(phase2);

                if (selfCollide || !sameGroup)
                {
                    const PxgVec3 p1 = pxgVec3(pos2.x, pos2.y, pos2.z);

                    // collide two spheres
                    const PxgVec3 delta = p0 - p1;

                    const float distanceSq = pxgDot(delta, delta);

                    if (distanceSq <= contactDistanceSq)
                    {
                        if (selfCollideFilter && sameGroup)
                        {
                            const PxgVec3 restq = pxgLoad3(restPositions[particleId]);
                            const PxgVec3 diff = restq - restP;
                            if (pxgMagnitudeSquared(diff) <= filterDistanceSq)
                                continue;
                        }

                        if (!pxgScGetFluid(phase2))
                            hasSolidNeighbor = true;

                        if (numCollidedParticles < PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS)
                            pxgScSelfCollideCache[numCollidedParticles * 64u + threadIdx] = particleIndex1;
                        else
                            collisionIndex[index] = particleIndex1;
                        index += stride;
                        numCollidedParticles++;
                    }
                }
            }
        }
    }

    return numCollidedParticles;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ps_selfCollisionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint id)
{
    PxgParticleSystem sParticleSystem = particleSystems[id];

    const uint globalThreadIndex = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = sParticleSystem.mCommonData.mNumParticles;
    uint totalCollidedParticles = 0u;
    bool hasSolidContact = false;

    float2* collisionForces = sParticleSystem.mDensityCollisionImpulses + globalThreadIndex;
    uint* collisionIndices = sParticleSystem.mCollisionIndex + globalThreadIndex;

    if (globalThreadIndex < numParticles)
    {
        const float cellWidth = sParticleSystem.mCommonData.mGridCellWidth;
        const float cellWidthSq = cellWidth * cellWidth;

        float4* sortedPose = (float4*)sParticleSystem.mSortedPositions_InvMass;
        uint* sortedPhase = sParticleSystem.mSortedPhaseArray;
        float4* restPose = (float4*)sParticleSystem.mRestArray;
        uint* gridParticleIndex = sParticleSystem.mSortedToUnsortedMapping;
        uint* particleSelfCollisionCounts = sParticleSystem.mParticleSelfCollisionCount;

        const uint phase = sortedPhase[globalThreadIndex];
        hasSolidContact = !pxgScGetFluid(phase);

        const float4 pos = sortedPose[globalThreadIndex];
        const PxgVec3 p0 = pxgVec3(pos.x, pos.y, pos.z);

        const int3 gridPos = pxgCalcGridPos(pos, cellWidth);

        const bool selfCollideFilter = pxgScGetSelfCollideFilter(phase);

        PxgVec3 restp = pxgVec3(0.0f, 0.0f, 0.0f);
        if (selfCollideFilter)
            restp = pxgLoad3(restPose[gridParticleIndex[globalThreadIndex]]);

        uint* cellStart = sParticleSystem.mCellStart;
        uint* cellEnd = sParticleSystem.mCellEnd;

        const float filterDistanceSq =
            (2.01f * 2.01f) * sParticleSystem.mData.mSolidRestOffset * sParticleSystem.mData.mSolidRestOffset;
        const uint maxNeighborhood = sParticleSystem.mCommonData.mMaxNeighborhood;

        const uint3 gridSize = uint3(sParticleSystem.mCommonData.mGridSizeX,
            sParticleSystem.mCommonData.mGridSizeY, sParticleSystem.mCommonData.mGridSizeZ);

        for (int z = -1; z <= 1; z++)
        {
            for (int y = -1; y <= 1; y++)
            {
                for (int x = -1; x <= 1; x++)
                {
                    const int3 neighbourPos = int3(gridPos.x + x, gridPos.y + y, gridPos.z + z);

                    const uint gridHash = pxgCalcGridHash(neighbourPos, gridSize);

                    // get start of bucket for this cell
                    const uint startIndex = cellStart[gridHash];

                    if (startIndex != PXG_SC_EMPTY_CELL) // cell is not empty
                    {
                        const uint endIndex = cellEnd[gridHash];

                        totalCollidedParticles = pxgScCollideCell(globalThreadIndex, startIndex, endIndex,
                            maxNeighborhood, cellWidthSq, filterDistanceSq, p0, sortedPose, restPose,
                            sParticleSystem, numParticles, totalCollidedParticles, collisionIndices, phase,
                            sortedPhase, restp, selfCollideFilter, gridParticleIndex, collisionForces, groupThreadId.x,
                            hasSolidContact);
                    }
                }
            }
        }

        particleSelfCollisionCounts[globalThreadIndex] = totalCollidedParticles;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u, offset = 0u; i < totalCollidedParticles; ++i, offset += numParticles)
    {
        if (i < PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS)
            collisionIndices[offset] = pxgScSelfCollideCache[i * 64u + groupThreadId.x];
        if (hasSolidContact)
            collisionForces[offset] = float2(0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// ps_contactPrepareLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_contactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts, uint* numContacts,
    PxgParticlePrimitiveConstraintBlock* primitiveConstraints, PxgPrePrepDesc* preDesc,
    PxgConstraintPrepareDesc* prepareDesc, float2* appliedForces, float dt, bool isTGS, float4* deltaVel,
    PxgSolverSharedDescBase* sharedDesc)
{
    const uint tNumContacts = numContacts[0];

    PxAlignedTransformMirror* bodyFrames = (PxAlignedTransformMirror*)prepareDesc->body2WorldPool;

    uint* solverBodyIndices = preDesc->solverBodyIndices;
    PxgSolverBodyData* solverBodyData = (PxgSolverBodyData*)prepareDesc->solverBodyDataPool;
    PxgSolverTxIData* solverDataTxIPool = (PxgSolverTxIData*)prepareDesc->solverBodyTxIDataPool;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    PxgBodySim* bodySims = sharedDesc->mBodySimBufferDeviceData;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        appliedForces[workIndex] = float2(0.0f, 0.0f);

        const PxgParticlePrimitiveContact contact = sortedContacts[workIndex];
        PxgParticlePrimitiveConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];

        const uint tIdx = workIndex & 31u;

        const uint64_t compressedId = contact.particleId;

        const uint particleSystemId = pxgScGetParticleSystemId(compressedId);

        PxgParticleSystem particleSystem = particleSystems[particleSystemId];
        float4* position_invmass = (float4*)particleSystem.mSortedPositions_InvMass;

        const uint particleId = pxgScGetParticleIndex(compressedId);

        const float4 pointInvM = position_invmass[particleId];
        const float invMass1 = pointInvM.w;

        const PxgVec3 point = pxgVec3(pointInvM.x, pointInvM.y, pointInvM.z);

        const PxgVec3 normal = pxgVec3(-contact.normal_pen.x, -contact.normal_pen.y, -contact.normal_pen.z);
        const float pen = contact.normal_pen.w;

        // nodeIndex
        const PxgNodeIndex rigidId = pxgScBitCastNodeIndex(contact.rigidId);
        uint solverBodyIdx = 0u;
        if (!pxgNodeIndexIsStaticBody(rigidId))
            solverBodyIdx = solverBodyIndices[pxgNodeIndexIndex(rigidId)];

        if (pxgNodeIndexIsArticulation(rigidId) != 0u)
        {
            const uint nodeIndexA = pxgNodeIndexIndex(rigidId);

            const uint artiId = bodySims[nodeIndexA].articulationRemapId;

            PxgArticulation articulation = sharedDesc->articulations[artiId];

            const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);
            const PxgTransform body2World = articulation.linkBody2Worlds[linkID];

            const PxgVec3 bodyFrame0p = pxgVec3(body2World.p.x, body2World.p.y, body2World.p.z);

            const PxgSpatialMatrix spatialResponse = articulation.spatialResponseMatrixW[linkID];

            // Pick two tangent vectors to the normal
            PxgVec3 t0;
            PxgVec3 t1;
            pxgScComputeBasisVectors(normal, t0, t1);

            const PxgVec3 ra = point - bodyFrame0p;
            const PxgVec3 raXn = pxgCross(ra, normal);
            const PxgVec3 raXF0 = pxgCross(ra, t0);
            const PxgVec3 raXF1 = pxgCross(ra, t1);

            const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal, raXn));
            const PxgSpatialVector deltaV1 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t0, raXF0));
            const PxgSpatialVector deltaV2 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(t1, raXF1));

            const float resp0 = pxgDot(deltaV0.top, raXn) + pxgDot(deltaV0.bottom, normal);
            const float respF0 = pxgDot(deltaV0.top, raXF0) + pxgDot(deltaV0.bottom, t0);
            const float respF1 = pxgDot(deltaV0.top, raXF1) + pxgDot(deltaV0.bottom, t1);

            const float unitResponse = resp0 + invMass1;
            const float unitResponseF0 = respF0 + invMass1;
            const float unitResponseF1 = respF1 + invMass1;

            const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;
            const float velMultiplierF0 = (unitResponseF0 > 0.0f) ? (1.0f / unitResponseF0) : 0.0f;
            const float velMultiplierF1 = (unitResponseF1 > 0.0f) ? (1.0f / unitResponseF1) : 0.0f;

            constraint->raXn_velMultiplierW[tIdx] = float4(raXn.x, raXn.y, raXn.z, velMultiplier);
            constraint->normal_errorW[tIdx] = float4(normal.x, normal.y, normal.z, pen);
            // invMass0 is classed as 1 so that we record the impulse rather than deltaV
            constraint->fricTan0_invMass0[tIdx] = float4(t0.x, t0.y, t0.z, 1.0f);
            constraint->raXnF0_velMultiplierW[tIdx] = float4(raXF0.x, raXF0.y, raXF0.z, velMultiplierF0);
            constraint->raXnF1_velMultiplierW[tIdx] = float4(raXF1.x, raXF1.y, raXF1.z, velMultiplierF1);
            constraint->particleId[tIdx] = contact.particleId;
            constraint->rigidId[tIdx] = contact.rigidId;
        }
        else
        {
            const float4 linVel_invMass0 = solverBodyData[solverBodyIdx].initialLinVelXYZ_invMassW;
            const float invMass0 = linVel_invMass0.w;

            PxgMat33 invSqrtInertia0;
            float inertiaScale = 1.0f;

            if (solverBodyIdx != 0u && invMass0 == 0.0f)
            {
                invSqrtInertia0 = pxgMat33Identity();
                inertiaScale = 0.0f;
            }
            else
            {
                invSqrtInertia0 = solverDataTxIPool[solverBodyIdx].sqrtInvInertia;
            }

            const PxAlignedTransformMirror bodyFrame0 = bodyFrames[solverBodyIdx];
            const PxgVec3 bodyFrame0p = pxgVec3(bodyFrame0.p.x, bodyFrame0.p.y, bodyFrame0.p.z);

            // Pick two tangent vectors to the normal
            PxgVec3 t0;
            PxgVec3 t1;
            pxgScComputeBasisVectors(normal, t0, t1);

            const PxgVec3 ra = point - bodyFrame0p;
            const PxgVec3 raXn = pxgCross(ra, normal);
            const PxgVec3 raXF0 = pxgCross(ra, t0);
            const PxgVec3 raXF1 = pxgCross(ra, t1);

            const PxgVec3 raXnSqrtInertia = pxgMat33Transform(invSqrtInertia0, raXn);
            const float resp0 = pxgDot(raXnSqrtInertia, raXnSqrtInertia) * inertiaScale + invMass0;

            const PxgVec3 raXF0SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF0);
            const PxgVec3 raXF1SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF1);

            const float respF0 = pxgDot(raXF0SqrtInertia, raXF0SqrtInertia) * inertiaScale + invMass0;
            const float respF1 = pxgDot(raXF1SqrtInertia, raXF1SqrtInertia) * inertiaScale + invMass0;

            const float unitResponse = resp0 + invMass1;
            const float unitResponseF0 = respF0 + invMass1;
            const float unitResponseF1 = respF1 + invMass1;

            const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;
            const float velMultiplierF0 = (unitResponseF0 > 0.0f) ? (1.0f / unitResponseF0) : 0.0f;
            const float velMultiplierF1 = (unitResponseF1 > 0.0f) ? (1.0f / unitResponseF1) : 0.0f;

            constraint.raXn_velMultiplierW[tIdx] =
                float4(raXnSqrtInertia.x, raXnSqrtInertia.y, raXnSqrtInertia.z, velMultiplier);
            constraint->normal_errorW[tIdx] = float4(normal.x, normal.y, normal.z, pen);
            constraint->fricTan0_invMass0[tIdx] = float4(t0.x, t0.y, t0.z, invMass0);
            constraint.raXnF0_velMultiplierW[tIdx] =
                float4(raXF0SqrtInertia.x, raXF0SqrtInertia.y, raXF0SqrtInertia.z, velMultiplierF0);
            constraint.raXnF1_velMultiplierW[tIdx] =
                float4(raXF1SqrtInertia.x, raXF1SqrtInertia.y, raXF1SqrtInertia.z, velMultiplierF1);
            constraint->particleId[tIdx] = contact.particleId;
            constraint->rigidId[tIdx] = contact.rigidId;
        }

        if (deltaVel != (float4*)0)
        {
            deltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            deltaVel[workIndex + tNumContacts] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// solvePCOutputDeltaV / solvePCOutputDeltaVTGS

void pxgScSolvePCOutputDeltaV(PxgVec3 normal, float error, PxgVec3 delta, PxgVec3 fric0, PxgVec3 fric1,
    float tanVel0, float tanVel1, float normalVel, float velMultiplier, float vmF0, float vmF1,
    float frictionCoefficient, float restOffset, float adhesion, float adhesionRadiusScale, float dt,
    inout float2 appliedForce, out float deltaF, out float deltaFr0, out float deltaFr1)
{
    const float separation = (error - pxgDot(normal, delta));
    float clampv = -appliedForce.x;

    if (adhesionRadiusScale > 0.0f && adhesion > 0.0f)
    {
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;
        if (separation < adhesionRadiusScale)
        {
            clampv = min(clampv,
                -max(0.0f, adhesion * pxgScQuart(1.0f - separation / adhesionRadius) * max(0.0f, separation) *
                    velMultiplier));
        }
    }

    deltaF = max(clampv, (-separation - normalVel * dt) * velMultiplier);
    appliedForce.x = max(0.0f, deltaF + appliedForce.x);

    const float friction = appliedForce.x * frictionCoefficient;

    const float biasedF0 = -(pxgDot(fric0, delta));
    const float biasedF1 = -(pxgDot(fric1, delta));
    const float requiredF0Force = (biasedF0 + tanVel0 * dt) * vmF0;
    const float requiredF1Force = (biasedF1 + tanVel1 * dt) * vmF1;

    const float requiredForce = sqrt(requiredF0Force * requiredF0Force + requiredF1Force * requiredF1Force);
    const float recipRequiredForce = requiredForce >= 1e-16f ? 1.0f / requiredForce : 0.0f;

    const float ratio0 = requiredF0Force * recipRequiredForce;
    const float ratio1 = requiredF1Force * recipRequiredForce;

    // requiredForce is always positive!
    const float deltaFrv = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
    appliedForce.y += deltaFrv;

    deltaFr0 = deltaFrv * ratio0;
    deltaFr1 = deltaFrv * ratio1;
}

void pxgScSolvePCOutputDeltaVTGS(PxgVec3 normal, float error, PxgVec3 delta, PxgVec3 fric0, PxgVec3 fric1,
    float tanDelta0, float tanDelta1, float tanVel0, float tanVel1, float normalDelta, float normalVel,
    float velMultiplier, float vmF0, float vmF1, float frictionCoefficient, float restOffset, float adhesion,
    float adhesionRadiusScale, bool isVelocityIteration, float dt, inout float2 appliedForce, out float deltaF,
    out float deltaFr0, out float deltaFr1)
{
    const float projectionDt = isVelocityIteration ? 0.0f : dt;
    const float separation = (error - pxgDot(normal, delta) + normalDelta) + normalVel * projectionDt;
    float clampv = -appliedForce.x;

    if (adhesionRadiusScale > 0.0f && adhesion > 0.0f)
    {
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;
        if (separation < adhesionRadiusScale)
        {
            clampv = min(clampv,
                -max(0.0f, adhesion * pxgScQuart(1.0f - separation / adhesionRadius) * max(0.0f, separation) *
                    velMultiplier));
        }
    }

    deltaF = max(clampv, -separation * velMultiplier);
    appliedForce.x = max(0.0f, appliedForce.x + deltaF);

    const float maxFriction = abs(appliedForce.x) * frictionCoefficient;

    const float biasedF0 = -(pxgDot(fric0, delta) - tanDelta0);
    const float biasedF1 = -(pxgDot(fric1, delta) - tanDelta1);
    const float requiredF0Force = (biasedF0 + tanVel0 * projectionDt) * vmF0;
    const float requiredF1Force = (biasedF1 + tanVel1 * projectionDt) * vmF1;

    const float requiredForce = sqrt(requiredF0Force * requiredF0Force + requiredF1Force * requiredF1Force);
    const float recipRequiredForce = requiredForce >= 1e-16f ? 1.0f / requiredForce : 0.0f;

    const float ratio0 = requiredF0Force * recipRequiredForce;
    const float ratio1 = requiredF1Force * recipRequiredForce;

    // requiredForce is always positive!
    const float deltaFrv = min(requiredForce + appliedForce.y, maxFriction) - appliedForce.y;
    appliedForce.y += deltaFrv;

    deltaFr0 = deltaFrv * ratio0;
    deltaFr1 = deltaFrv * ratio1;
}

// ---------------------------------------------------------------------------
// ps_solvePCOutputParticleDeltaVLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts,
    PxgParticlePrimitiveConstraintBlock* primitiveConstraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float4* deltaPos,
    float2* appliedForces, float dt, float relaxationCoefficient, bool isVelocityIteration,
    PxgArticulationCoreDesc* artiCoreDesc)
{
    float4* solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    float4* initialVel = solverCoreDesc->outSolverVelocity;

    float4* artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    const uint nbArticulations = artiCoreDesc->nbArticulations;
    const uint artiOffset = maxLinks * nbArticulations;

    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const uint tIdx = workIndex & 31u;

        float2 appliedForce = appliedForces[workIndex];

        PxgParticlePrimitiveConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];
        const uint64_t tParticleId = constraint.particleId[tIdx];
        const uint particleSystemId = pxgScGetParticleSystemId(tParticleId);
        const uint particleId = pxgScGetParticleIndex(tParticleId);

        PxgParticleSystem particleSystem = particleSystems[particleSystemId];
        float4* sortedDeltaP_invMassW = (float4*)particleSystem.mSortedDeltaP;
        uint* phases = particleSystem.mSortedPhaseArray;
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = phases[particleId];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const float frictionCoefficient = mat.friction;

        const float4 deltaP_invMassW = sortedDeltaP_invMassW[particleId];
        const float invMass1 = deltaP_invMassW.w;

        // If the particle has infinite mass, the particle need not respond to the collision
        if (invMass1 == 0.0f)
            continue;

        const PxgVec3 delta = pxgVec3(deltaP_invMassW.x, deltaP_invMassW.y, deltaP_invMassW.z);

        const uint64_t tRigid = constraint.rigidId[tIdx];
        // nodeIndex
        const PxgNodeIndex rigidId = pxgScBitCastNodeIndex(tRigid);

        uint solverBodyIndex = 0u;

        if (!pxgNodeIndexIsStaticBody(rigidId))
            solverBodyIndex = prePrepDesc->solverBodyIndices[pxgNodeIndexIndex(rigidId)];

        float4 linearVelocity;
        float4 angularVelocity;

        if (pxgNodeIndexIsArticulation(rigidId) != 0u)
        {
            const uint index = solverBodyIndex * maxLinks;
            float4* vels = &artiLinkVelocities[index];
            const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

            linearVelocity = vels[linkID];
            angularVelocity = vels[linkID + artiOffset];
        }
        else
        {
            linearVelocity = initialVel[solverBodyIndex] + solverBodyDeltaVel[solverBodyIndex];
            angularVelocity = initialVel[solverBodyIndex + numSolverBodies] +
                solverBodyDeltaVel[solverBodyIndex + numSolverBodies];
        }

        const float4 raXn_velMultiplierW = constraint.raXn_velMultiplierW[tIdx];
        const float4 normal_errorW = constraint.normal_errorW[tIdx];
        const float4 fricTan0_invMass0 = constraint.fricTan0_invMass0[tIdx];
        const float4 raXnF0_velMultiplierW = constraint.raXnF0_velMultiplierW[tIdx];
        const float4 raXnF1_velMultiplierW = constraint.raXnF1_velMultiplierW[tIdx];

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        const PxgVec3 linVel0 = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        const PxgVec3 angVel0 = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(linVel0, normal) + pxgDot(angVel0, raXn);
        const float tanVel0 = pxgDot(linVel0, fric0) + pxgDot(angVel0, raXnF0);
        const float tanVel1 = pxgDot(linVel0, fric1) + pxgDot(angVel0, raXnF1);

        const float relaxation = relaxationCoefficient;

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaV(normal, error, delta, fric0, fric1, tanVel0, tanVel1, normalVel, velMultiplier,
            vmF0, vmF1, frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, dt, appliedForce, deltaF,
            deltaFr0, deltaFr1);

        const PxgVec3 deltaLinVel =
            (-(normal * deltaF) + fric0 * deltaFr0 + fric1 * deltaFr1) * invMass1 * relaxation;
        const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

        deltaPos[workIndex] = float4(deltaLinVel.x, deltaLinVel.y, deltaLinVel.z, scale);
        appliedForces[workIndex] = appliedForce;
    }
}

// ---------------------------------------------------------------------------
// ps_solvePCOutputParticleDeltaVTGSLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputParticleDeltaVTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts,
    PxgParticlePrimitiveConstraintBlock* primitiveConstraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float4* deltaPos,
    float2* appliedForces, float dt, float relaxationCoefficient, bool isVelocityIteration,
    PxgArticulationCoreDesc* artiCoreDesc)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const uint tIdx = workIndex & 31u;

        float2 appliedForce = appliedForces[workIndex];

        PxgParticlePrimitiveConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];
        const uint64_t tParticleId = constraint.particleId[tIdx];

        const uint particleSystemId = pxgScGetParticleSystemId(tParticleId);
        const uint particleId = pxgScGetParticleIndex(tParticleId);

        PxgParticleSystem particleSystem = particleSystems[particleSystemId];
        float4* sortedDeltaP_invMassW = (float4*)particleSystem.mSortedDeltaP;
        uint* phases = particleSystem.mSortedPhaseArray;
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = phases[particleId];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 deltaP_invMassW = sortedDeltaP_invMassW[particleId];
        const float invMass1 = deltaP_invMassW.w;

        // If the particle has infinite mass, the particle need not respond to the collision
        if (invMass1 == 0.0f)
            continue;

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        const PxgVec3 delta = pxgVec3(deltaP_invMassW.x, deltaP_invMassW.y, deltaP_invMassW.z);

        const uint64_t tRigidId = constraint.rigidId[tIdx];
        // nodeIndex
        const PxgNodeIndex rigidId = pxgScBitCastNodeIndex(tRigidId);

        PxgVelocityPackTGS vel0;
        pxgScReadVelocitiesTGS(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies, rigidId,
            vel0);

        const float4 raXn_velMultiplierW = constraint.raXn_velMultiplierW[tIdx];
        const float4 normal_errorW = constraint.normal_errorW[tIdx];
        const float4 fricTan0_invMass0 = constraint.fricTan0_invMass0[tIdx];
        const float4 raXnF0_velMultiplierW = constraint.raXnF0_velMultiplierW[tIdx];
        const float4 raXnF1_velMultiplierW = constraint.raXnF1_velMultiplierW[tIdx];

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(vel0.linVel, normal) + pxgDot(vel0.angVel, raXn);
        const float normalDelta = pxgDot(vel0.linDelta, normal) + pxgDot(vel0.angDelta, raXn);

        const float tanVel0 = pxgDot(vel0.linVel, fric0) + pxgDot(vel0.angVel, raXnF0);
        const float tanDelta0 = pxgDot(vel0.linDelta, fric0) + pxgDot(vel0.angDelta, raXnF0);

        const float tanVel1 = pxgDot(vel0.linVel, fric1) + pxgDot(vel0.angVel, raXnF1);
        const float tanDelta1 = pxgDot(vel0.linDelta, fric1) + pxgDot(vel0.angDelta, raXnF1);

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVTGS(normal, error, delta, fric0, fric1, tanDelta0, tanDelta1, tanVel0, tanVel1,
            normalDelta, normalVel, velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion,
            adhesionRadiusScale, isVelocityIteration, dt, appliedForce, deltaF, deltaFr0, deltaFr1);

        const PxgVec3 deltaLinVel =
            (-(normal * deltaF) + fric0 * deltaFr0 + fric1 * deltaFr1) * invMass1 * relaxationCoefficient;
        const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

        deltaPos[workIndex] = float4(deltaLinVel.x, deltaLinVel.y, deltaLinVel.z, scale);
        appliedForces[workIndex] = appliedForce;
    }
}

// ---------------------------------------------------------------------------
// ps_solveOneWayContactDeltaVLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveOneWayContactDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float invDt, float dt, float biasCoefficient,
    bool isVelocityIteration)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    if (groupThreadIdx < numParticles)
    {
        PxgParticleContactInfo* contacts = particleSystem.mOneWayContactInfos;
        uint* contactCounts = particleSystem.mOneWayContactCount;

        uint* phases = particleSystem.mSortedPhaseArray;
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = phases[groupThreadIdx];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;
        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float2* appliedForces = particleSystem.mOneWayForces;
        float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;
        float4* deltaP = (float4*)particleSystem.mSortedDeltaP;

        const uint contactCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE, contactCounts[groupThreadIdx]);

        if (contactCount != 0u)
        {
            const float4 dp_ = deltaP[groupThreadIdx];
            const PxgVec3 dp = pxgVec3(dp_.x, dp_.y, dp_.z);

            float denom = 0.0f;

            const float invMass = dp_.w;
            PxgVec3 thisDeltaP = pxgVec3(0.0f, 0.0f, 0.0f);
            for (uint c = 0u, offset = groupThreadIdx; c < contactCount; ++c, offset += numParticles)
            {
                const PxgParticleContactInfo contact = contacts[offset];
                float2 appliedForce = appliedForces[offset];

                const float4 normalPenW = contact.mNormal_PenW;
                // normal is flipped to be the same as for constraints.
                const PxgVec3 normal = pxgVec3(-normalPenW.x, -normalPenW.y, -normalPenW.z);

                // Pick two tangent vectors to the normal
                PxgVec3 t0;
                PxgVec3 t1;
                pxgScComputeBasisVectors(normal, t0, t1);

                const float velMultiplier = 1.0f / invMass;

                float deltaF;
                float deltaFr0;
                float deltaFr1;
                pxgScSolvePCOutputDeltaVTGS(normal, normalPenW.w, dp, t0, t1,
                    0.0f, 0.0f, // all of these are 0.0 because the PxRigidStatic does not move
                    0.0f, 0.0f, 0.0f, 0.0f, velMultiplier, velMultiplier,
                    velMultiplier, // same for all of these because for static only particle mass is taken into account
                    frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, isVelocityIteration, dt,
                    appliedForce, deltaF, deltaFr0, deltaFr1);

                const PxgVec3 deltaLinVel =
                    (-(normal * deltaF) + t0 * deltaFr0 + t1 * deltaFr1) * invMass * biasCoefficient;

                const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

                thisDeltaP += deltaLinVel;

                denom += scale;
                appliedForces[offset] = appliedForce;
            }

            if (denom != 0.0f)
                thisDeltaP *= 1.0f / denom;

            float4 delta = accumDeltaP[groupThreadIdx];
            delta.x += thisDeltaP.x;
            delta.y += thisDeltaP.y;
            delta.z += thisDeltaP.z;
            accumDeltaP[groupThreadIdx] = delta;
        }
    }
}

// ---------------------------------------------------------------------------
// ps_solvePCOutputRigidDeltaVLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputRigidDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts,
    PxgParticlePrimitiveConstraintBlock* primitiveConstraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float4* deltaVel,
    float2* appliedForces, float dt, float relaxationCoefficient, bool isVelocityIteration,
    PxgArticulationCoreDesc* artiCoreDesc)
{
    float4* solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    float4* initialVel = solverCoreDesc->outSolverVelocity;

    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    float4* artiLinkVelocities = solverCoreDesc->outArtiVelocity;
    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;
    const uint nbArticulations = artiCoreDesc->nbArticulations;
    const uint artiOffset = maxLinks * nbArticulations;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgParticlePrimitiveConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];
        const uint tIdx = workIndex & 31u;

        const uint64_t tRigidId = constraint.rigidId[tIdx];

        const PxgNodeIndex rigidId = pxgScBitCastNodeIndex(tRigidId);

        if (pxgNodeIndexIsStaticBody(rigidId))
            continue;

        const float4 fricTan0_invMass0 = constraint.fricTan0_invMass0[tIdx];
        if (fricTan0_invMass0.w == 0.0f)
        {
            deltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            deltaVel[workIndex + tNumContacts] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            appliedForces[workIndex] = float2(0.0f, 0.0f);
            continue;
        }

        const uint64_t tParticleId = constraint.particleId[tIdx];

        const uint particleSystemId = pxgScGetParticleSystemId(tParticleId);
        const uint particleId = pxgScGetParticleIndex(tParticleId);

        PxgParticleSystem particleSystem = particleSystems[particleSystemId];
        float4* sortedDeltaP_invMassW = (float4*)particleSystem.mSortedDeltaP;
        uint* phases = particleSystem.mSortedPhaseArray;
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = phases[particleId];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 delta4 = sortedDeltaP_invMassW[particleId];
        const PxgVec3 delta = pxgLoad3(delta4);

        float2 appliedForce = appliedForces[workIndex];

        const uint solverBodyIndex = prePrepDesc->solverBodyIndices[pxgNodeIndexIndex(rigidId)];

        float4 linearVelocity;
        float4 angularVelocity;

        if (pxgNodeIndexIsArticulation(rigidId) != 0u)
        {
            const uint index = solverBodyIndex * maxLinks;
            float4* vels = &artiLinkVelocities[index];

            const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);

            linearVelocity = vels[linkID];
            angularVelocity = vels[linkID + artiOffset];
        }
        else
        {
            linearVelocity = initialVel[solverBodyIndex] + solverBodyDeltaVel[solverBodyIndex];
            angularVelocity = initialVel[solverBodyIndex + numSolverBodies] +
                solverBodyDeltaVel[solverBodyIndex + numSolverBodies];
        }

        const float4 raXn_velMultiplierW = constraint.raXn_velMultiplierW[tIdx];
        const float4 normal_errorW = constraint.normal_errorW[tIdx];

        const float4 raXnF0_velMultiplierW = constraint.raXnF0_velMultiplierW[tIdx];
        const float4 raXnF1_velMultiplierW = constraint.raXnF1_velMultiplierW[tIdx];

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;
        const float invMass0 = fricTan0_invMass0.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        const PxgVec3 linVel0 = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        const PxgVec3 angVel0 = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(linVel0, normal) + pxgDot(angVel0, raXn);
        const float tanVel0 = pxgDot(linVel0, fric0) + pxgDot(angVel0, raXnF0);
        const float tanVel1 = pxgDot(linVel0, fric1) + pxgDot(angVel0, raXnF1);

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaV(normal, error, delta, fric0, fric1, tanVel0, tanVel1, normalVel, velMultiplier,
            vmF0, vmF1, frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, dt, appliedForce, deltaF,
            deltaFr0, deltaFr1);

        const float relaxation = relaxationCoefficient / dt;

        float count = 0.0f;
        PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);

        // if rigid is kinematic or static, deltaVel must remain zero
        if ((deltaF != 0.0f || deltaFr0 != 0.0f || deltaFr1 != 0.0f) && invMass0 > 0.0f)
        {
            deltaAngVel0 = (raXn * deltaF - raXnF0 * deltaFr0 - raXnF1 * deltaFr1) * relaxation;
            deltaLinVel0 = ((normal * deltaF) - fric0 * deltaFr0 - fric1 * deltaFr1) * invMass0 * relaxation;

            count = max(invMass0 / max(invMass0, delta4.w), 0.01f);
        }

        deltaVel[workIndex] = float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count);
        deltaVel[workIndex + tNumContacts] = float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f);
        appliedForces[workIndex] = appliedForce;
    }
}

// ---------------------------------------------------------------------------
// ps_solvePCOutputRigidDeltaVTGSLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputRigidDeltaVTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts,
    PxgParticlePrimitiveConstraintBlock* primitiveConstraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float4* deltaVel,
    float2* appliedForces, float dt, float relaxationCoefficient, bool isVelocityIteration,
    PxgArticulationCoreDesc* artiCoreDesc)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgParticlePrimitiveConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];
        const uint tIdx = workIndex & 31u;

        const uint64_t tRigidId = constraint.rigidId[tIdx];

        const PxgNodeIndex rigidId = pxgScBitCastNodeIndex(tRigidId);

        if (pxgNodeIndexIsStaticBody(rigidId))
            continue;

        const float4 fricTan0_invMass0 = constraint.fricTan0_invMass0[tIdx];
        if (fricTan0_invMass0.w == 0.0f)
        {
            deltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            deltaVel[workIndex + tNumContacts] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            appliedForces[workIndex] = float2(0.0f, 0.0f);
            continue;
        }

        const uint64_t tParticleId = constraint.particleId[tIdx];
        const uint particleSystemId = pxgScGetParticleSystemId(tParticleId);
        const uint particleId = pxgScGetParticleIndex(tParticleId);

        PxgParticleSystem particleSystem = particleSystems[particleSystemId];
        float4* sortedDeltaP_invMassW = (float4*)particleSystem.mSortedDeltaP;
        uint* phases = particleSystem.mSortedPhaseArray;
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = phases[particleId];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 delta4 = sortedDeltaP_invMassW[particleId];
        const PxgVec3 delta = pxgLoad3(delta4);

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float2 appliedForce = appliedForces[workIndex];

        PxgVelocityPackTGS vel0;
        pxgScReadVelocitiesTGS(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies, rigidId,
            vel0);

        const float4 raXn_velMultiplierW = constraint.raXn_velMultiplierW[tIdx];
        const float4 normal_errorW = constraint.normal_errorW[tIdx];

        const float4 raXnF0_velMultiplierW = constraint.raXnF0_velMultiplierW[tIdx];
        const float4 raXnF1_velMultiplierW = constraint.raXnF1_velMultiplierW[tIdx];

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;
        const float invMass0 = fricTan0_invMass0.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(vel0.linVel, normal) + pxgDot(vel0.angVel, raXn);
        const float normalDelta = pxgDot(vel0.linDelta, normal) + pxgDot(vel0.angDelta, raXn);

        const float tanVel0 = pxgDot(vel0.linVel, fric0) + pxgDot(vel0.angVel, raXnF0);
        const float tanDelta0 = pxgDot(vel0.linDelta, fric0) + pxgDot(vel0.angDelta, raXnF0);

        const float tanVel1 = pxgDot(vel0.linVel, fric1) + pxgDot(vel0.angVel, raXnF1);
        const float tanDelta1 = pxgDot(vel0.linDelta, fric1) + pxgDot(vel0.angDelta, raXnF1);

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVTGS(normal, error, delta, fric0, fric1, tanDelta0, tanDelta1, tanVel0, tanVel1,
            normalDelta, normalVel, velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion,
            adhesionRadiusScale, isVelocityIteration, dt, appliedForce, deltaF, deltaFr0, deltaFr1);

        float count = 0.0f;
        PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);

        const float relaxation = relaxationCoefficient / dt;

        // if rigid is kinematic or static, deltaVel must remain zero
        if ((deltaF != 0.0f || deltaFr0 != 0.0f || deltaFr1 != 0.0f) && invMass0 > 0.0f)
        {
            deltaAngVel0 = (raXn * deltaF - raXnF0 * deltaFr0 - raXnF1 * deltaFr1) * relaxation;
            deltaLinVel0 = ((normal * deltaF) - fric0 * deltaFr0 - fric1 * deltaFr1) * invMass0 * relaxation;
            count = max(invMass0 / max(invMass0, delta4.w), 0.01f);
        }

        deltaVel[workIndex] = float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count);
        deltaVel[workIndex + tNumContacts] = float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f);
        appliedForces[workIndex] = appliedForce;
    }
}

// ---------------------------------------------------------------------------
// ps_findStartEndParticleFirstLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndParticleFirstLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts, uint* numContacts,
    uint* blockOffsets, uint* offsets)
{
    // numWarpsPerBlock can't be larger than 32
    const uint numWarpsPerBlock = PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA / PXG_WARP_SIZE;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    // gridDim should be 64
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgScBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint64_t particleId = 0xffffffffffffffffull;
        if (workIndex < tNumContacts)
        {
            const PxgParticlePrimitiveContact contact = sortedContacts[workIndex];
            particleId = contact.particleId; // include particle system id

            // Load particle id into shared memory so that we can look at the
            // neighbouring particle id without loading two per thread.
            pxgScSortedParticleId[groupThreadId.x + 1u] = particleId;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                // first thread in block must load neighbour particle
                const PxgParticlePrimitiveContact prevContact = sortedContacts[workIndex - 1u];
                pxgScSortedParticleId[0] = prevContact.particleId;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint isRangeStart = 0u;
        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleId != pxgScSortedParticleId[groupThreadId.x])
                isRangeStart = 1u;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(isRangeStart != 0u);
        // Offset is the sum of all the preceding offsets. However, if I am not a
        // range start, then I remove 1 entry to ensure that I get the same
        // results as the preceding element.
        const int offset = int(countbits(mask & threadMask)) - (1 - int(isRangeStart));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgScWarpAccumulator[warpIndex] = countbits(mask);

        const uint prevBlockAccumulator = pxgScBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex == 0u)
        {
            const uint tOffset = threadIndexInWarp < numWarpsPerBlock ? pxgScWarpAccumulator[threadIndexInWarp] : 0u;

            const uint output = pxgWarpScanExclusiveAdd(tOffset);

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgScBlockAccumulator += (output + tOffset);

            pxgScWarpAccumulator[threadIndexInWarp] = output;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            // Now output both offsets...
            offsets[workIndex] = uint(offset) + prevBlockAccumulator + pxgScWarpAccumulator[warpIndex];
        }
    }

    if (groupThreadId.x == 0u)
        blockOffsets[groupId.x] = pxgScBlockAccumulator;
}

// ---------------------------------------------------------------------------
// ps_findStartEndParticleSecondLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndParticleSecondLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticlePrimitiveContact* sortedContacts, uint* numContacts, uint* blockOffsets, uint* offsets,
    uint* totalNumPairs, uint* rangeStart, uint* rangeEnd)
{
    const uint tNumContacts = numContacts[0];
    const uint idx = groupThreadId.x;

    uint val = 0u;
    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        val = blockOffsets[idx];

    const uint res = pxgWarpScanExclusiveAdd(val);

    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        pxgScBlockAccum[idx] = res;

    if (idx == (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u))
        pxgScTotalPairs = res + val;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA;

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgScBlockAccum[groupId.x];
    const uint startBoundaryElement = numIterationPerBlock * blockDimX;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint64_t particleId = 0xffffffffffffffffull;
        if (workIndex < tNumContacts)
        {
            const PxgParticlePrimitiveContact contact = sortedContacts[workIndex];
            particleId = contact.particleId; // include particle system id

            pxgScSortedParticleId[groupThreadId.x + 1u] = particleId;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const PxgParticlePrimitiveContact prevContact = sortedContacts[workIndex - 1u];
                pxgScSortedParticleId[0] = prevContact.particleId;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleId != pxgScSortedParticleId[groupThreadId.x])
            {
                const uint startOffset = offsets[workIndex] + blockAccum;
                rangeStart[startOffset] = workIndex;

                if (workIndex > 0u)
                {
                    uint tBlockAccum = blockAccum;

                    // boundary element between blocks
                    if (workIndex % startBoundaryElement == 0u)
                        tBlockAccum = pxgScBlockAccum[groupId.x - 1u];

                    // using this thread to write to workIndex - 1's end range
                    const uint endOffset = offsets[workIndex - 1u] + tBlockAccum;
                    rangeEnd[endOffset] = workIndex;
                }
            }

            if (workIndex == tNumContacts - 1u)
            {
                const uint endOffset = offsets[workIndex] + blockAccum;
                rangeEnd[endOffset] = workIndex + 1u;
            }
        }

        // sParticleId (shared memory) is read and written in the same loop
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupId.x == 0u && idx == 0u)
        totalNumPairs[0] = pxgScTotalPairs;
}

// ---------------------------------------------------------------------------
// ps_findStartEndFEMFirstLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndFEMFirstLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgFemOtherContactInfo* sortedContactsInfo, uint* numContacts,
    uint* blockOffsets, uint* offsets)
{
    // numWarpsPerBlock can't be larger than 32
    const uint numWarpsPerBlock = PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA / PXG_WARP_SIZE;

    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    // gridDim should be 64
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgScBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint64_t particleId = 0xffffffffffffffffull;
        if (workIndex < tNumContacts)
        {
            const PxgFemOtherContactInfo contactInfo = sortedContactsInfo[workIndex];

            // first pairInd is particle system
            particleId = contactInfo.pairInd0; // include particle system id

            pxgScSortedParticleId[groupThreadId.x + 1u] = particleId;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const PxgFemOtherContactInfo prevInfo = sortedContactsInfo[workIndex - 1u];
                pxgScSortedParticleId[0] = prevInfo.pairInd0;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint isRangeStart = 0u;
        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleId != pxgScSortedParticleId[groupThreadId.x])
                isRangeStart = 1u;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(isRangeStart != 0u);
        const int offset = int(countbits(mask & threadMask)) - (1 - int(isRangeStart));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgScWarpAccumulator[warpIndex] = countbits(mask);

        const uint prevBlockAccumulator = pxgScBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex == 0u)
        {
            const uint tOffset = threadIndexInWarp < numWarpsPerBlock ? pxgScWarpAccumulator[threadIndexInWarp] : 0u;

            const uint output = pxgWarpScanExclusiveAdd(tOffset);

            if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
                pxgScBlockAccumulator += (output + tOffset);

            pxgScWarpAccumulator[threadIndexInWarp] = output;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
            offsets[workIndex] = uint(offset) + prevBlockAccumulator + pxgScWarpAccumulator[warpIndex];
    }

    if (groupThreadId.x == 0u)
        blockOffsets[groupId.x] = pxgScBlockAccumulator;
}

// ---------------------------------------------------------------------------
// ps_findStartEndFEMSecondLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndFEMSecondLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFemOtherContactInfo* sortedContactInfo, uint* numContacts, uint* blockOffsets, uint* offsets,
    uint* totalNumPairs, uint* rangeStart, uint* rangeEnd)
{
    const uint tNumContacts = numContacts[0];
    const uint idx = groupThreadId.x;

    uint val = 0u;
    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        val = blockOffsets[idx];

    const uint res = pxgWarpScanExclusiveAdd(val);

    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        pxgScBlockAccum[idx] = res;

    if (idx == (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u))
        pxgScTotalPairs = res + val;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA;

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgScBlockAccum[groupId.x];
    const uint startBoundaryElement = numIterationPerBlock * blockDimX;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint64_t particleId = 0xffffffffffffffffull;
        if (workIndex < tNumContacts)
        {
            const PxgFemOtherContactInfo contact = sortedContactInfo[workIndex];
            // first pairInd is particle system
            particleId = contact.pairInd0;

            pxgScSortedParticleId[groupThreadId.x + 1u] = particleId;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const PxgFemOtherContactInfo prevContact = sortedContactInfo[workIndex - 1u];
                pxgScSortedParticleId[0] = prevContact.pairInd0;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleId != pxgScSortedParticleId[groupThreadId.x])
            {
                const uint startOffset = offsets[workIndex] + blockAccum;
                rangeStart[startOffset] = workIndex;

                if (workIndex > 0u)
                {
                    uint tBlockAccum = blockAccum;

                    // boundary element between blocks
                    if (workIndex % startBoundaryElement == 0u)
                        tBlockAccum = pxgScBlockAccum[groupId.x - 1u];

                    // using this thread to write to workIndex - 1's end range
                    const uint endOffset = offsets[workIndex - 1u] + tBlockAccum;
                    rangeEnd[endOffset] = workIndex;
                }
            }

            if (workIndex == tNumContacts - 1u)
            {
                const uint endOffset = offsets[workIndex] + blockAccum;
                rangeEnd[endOffset] = workIndex + 1u;
            }
        }
    }

    if (groupId.x == 0u && idx == 0u)
        totalNumPairs[0] = pxgScTotalPairs;
}

// ---------------------------------------------------------------------------
// ps_accumulateFEMParticleDeltaVLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_accumulateFEMParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgFemOtherContactInfo* sortedContactInfo, uint* totalNumPairs,
    uint* rangeStart, uint* rangeEnd, float4* deltaP)
{
    const uint numTests = totalNumPairs[0];

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = rangeStart[workIndex];
        const uint endIndex = rangeEnd[workIndex];

        float4 accumulatedDeltaP = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float fcount = 0.0f;

        for (uint j = startIndex; j < endIndex; ++j)
        {
            const float4 tDelta = deltaP[j];
            accumulatedDeltaP.x += tDelta.x;
            accumulatedDeltaP.y += tDelta.y;
            accumulatedDeltaP.z += tDelta.z;
            fcount += tDelta.w;
        }

        const float recipCount = fcount > 0.0f ? 1.0f / fcount : 0.0f;

        accumulatedDeltaP.x *= recipCount;
        accumulatedDeltaP.y *= recipCount;
        accumulatedDeltaP.z *= recipCount;

        const PxgFemOtherContactInfo contactInfo = sortedContactInfo[startIndex];
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint tParticleSystemId = pxgScGetParticleSystemId(pairInd0);
        const uint tParticleId = pxgScGetParticleIndex(pairInd0);

        PxgParticleSystem particleSystem = particleSystems[tParticleSystemId];

        // store deltaV changed in mAccumDeltaV. mAccumDeltaV will be
        // initialized to zero in ps_preIntegrateLaunch
        float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;

        accumDeltaP[tParticleId] += accumulatedDeltaP;
    }
}

// ---------------------------------------------------------------------------
// ps_accumulateDeltaVParticleLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_accumulateDeltaVParticleLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts, uint* totalNumPairs,
    uint* rangeStart, uint* rangeEnd, float4* deltaPos)
{
    const uint numTests = totalNumPairs[0];

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = rangeStart[workIndex];
        const uint endIndex = rangeEnd[workIndex];

        float4 accumulatedDeltaP = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float fcount = 0.0f;
        for (uint j = startIndex; j < endIndex; ++j)
        {
            const float4 tDelta = deltaPos[j];
            accumulatedDeltaP.x += tDelta.x;
            accumulatedDeltaP.y += tDelta.y;
            accumulatedDeltaP.z += tDelta.z;
            fcount += tDelta.w;
        }

        const float recipCount = 1.0f / max(1.0f, fcount);

        accumulatedDeltaP.x *= recipCount;
        accumulatedDeltaP.y *= recipCount;
        accumulatedDeltaP.z *= recipCount;

        const PxgParticlePrimitiveContact contact = sortedContacts[startIndex];
        const uint64_t combinedParticleId = contact.particleId;

        const uint tParticleSystemId = pxgScGetParticleSystemId(combinedParticleId);
        const uint tParticleId = pxgScGetParticleIndex(combinedParticleId);

        PxgParticleSystem particleSystem = particleSystems[tParticleSystemId];

        // sortedVelocity1 should have selfCollision deltaV and the final result
        // will be stored in sortedVelocity1
        float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;

        accumDeltaP[tParticleId] += accumulatedDeltaP;
    }
}

// ---------------------------------------------------------------------------
// ps_accumulateStaticDensity

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_accumulateStaticDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    const float restDensityBoundary = data.mRestDensityBoundary;
    if (restDensityBoundary > 0.0f)
    {
        const uint numParticles = particleSystem.mCommonData.mNumParticles;
        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

        if (groupThreadIdx < numParticles)
        {
            PxgParticleContactInfo* contacts = particleSystem.mOneWayContactInfos;
            uint* contactCounts = particleSystem.mOneWayContactCount;
            const uint contactCount = min(contactCounts[groupThreadIdx], PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE);

            const float spiky1 = data.mSpiky1;
            const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;
            const float restDistance = data.mFluidRestOffset;

            float rho = 0.0f;
            for (uint i = 0u, index = groupThreadIdx; i < contactCount; ++i, index += numParticles)
            {
                const PxgParticleContactInfo contact = contacts[index];

                rho += pxgScW(max(0.0f, contact.mNormal_PenW.w + restDistance), spiky1, particleContactDistanceInv);
            }
            particleSystem.mStaticDensity[groupThreadIdx] = min(rho, restDensityBoundary);
        }
    }
}

// ---------------------------------------------------------------------------
// ps_accumulateRigidDensity

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_accumulateRigidDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, PxgParticlePrimitiveContact* sortedContacts, uint* totalNumPairs,
    uint* rangeStart, uint* rangeEnd)
{
    const uint numTests = totalNumPairs[0];

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = rangeStart[workIndex];
        const uint endIndex = rangeEnd[workIndex];

        const PxgParticlePrimitiveContact contact0 = sortedContacts[startIndex];
        const uint64_t combinedParticleId = contact0.particleId;

        const uint tParticleSystemId = pxgScGetParticleSystemId(combinedParticleId);
        const uint tParticleId = pxgScGetParticleIndex(combinedParticleId);

        PxgParticleSystem particleSystem = particleSystems[tParticleSystemId];
        const float restDensityBoundary = particleSystem.mData.mRestDensityBoundary;

        if (restDensityBoundary > 0.0f)
        {
            const float spiky1 = particleSystem.mData.mSpiky1;
            const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;
            const float restDistance = particleSystem.mData.mFluidRestOffset;

            float rho = particleSystem.mStaticDensity[tParticleId];

            for (uint j = startIndex; j < endIndex; ++j)
            {
                const PxgParticlePrimitiveContact contact = sortedContacts[j];

                rho += pxgScW(max(0.0f, contact.normal_pen.w + restDistance), spiky1, particleContactDistanceInv);
            }

            // sortedVelocity1 should have selfCollision deltaV and the final
            // result will be stored in sortedVelocity1
            float* staticDensity = particleSystem.mStaticDensity;
            staticDensity[tParticleId] = min(rho, restDensityBoundary);
        }
    }
}

// ---------------------------------------------------------------------------
// ps_updateParticleLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_updateParticleLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float invDt, bool skipNewPositionAdjustment)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    if (groupThreadIdx < numParticles)
    {
        float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;

        float4* sortedVelocity = (float4*)particleSystem.mSortedVelocities;
        float4* sortedDeltaP = (float4*)particleSystem.mSortedDeltaP;

        const float4 aDeltaP = accumDeltaP[groupThreadIdx];
        const float4 oldVel = sortedVelocity[groupThreadIdx];
        const float4 newVel = oldVel + aDeltaP * invDt;

        const float4 dp = sortedDeltaP[groupThreadIdx];

        float4* sortedNewPos = (float4*)particleSystem.mSortedPositions_InvMass;
        const float4 sortedPos = sortedNewPos[groupThreadIdx];
        float4 sortedNewP = sortedPos;
        if (!skipNewPositionAdjustment)
            sortedNewP += aDeltaP;

        accumDeltaP[groupThreadIdx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        sortedVelocity[groupThreadIdx] = newVel;
        sortedNewPos[groupThreadIdx] = float4(sortedNewP.x, sortedNewP.y, sortedNewP.z, sortedPos.w);
        sortedDeltaP[groupThreadIdx] = dp + aDeltaP;
    }
}

// ---------------------------------------------------------------------------
// ps_integrateLaunch

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_integrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float dt, float epsTolerance)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    const uint globalThreadIndex = groupThreadId.x + groupId.x * blockDimX;

    if (globalThreadIndex >= particleSystem.mCommonData.mNumParticles)
        return;

    float4* position = (float4*)particleSystem.mUnsortedPositions_InvMass;
    float4* newPos = (float4*)particleSystem.mSortedPositions_InvMass;
    float4* origPos = (float4*)particleSystem.mSortedOriginPos_InvMass;
    float4* deltaP = (float4*)particleSystem.mSortedDeltaP;
    float4* originalVels = (float4*)particleSystem.mUnsortedVelocities;
    float4* newVels = (float4*)particleSystem.mSortedVelocities;

    float4* deltas = (float4*)particleSystem.mDelta;

    uint* gridParticleIndex = particleSystem.mSortedToUnsortedMapping;

    uint* phases = particleSystem.mSortedPhaseArray;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    const uint lockFlags = uint(data.mLockFlags);

    const uint sortedIndex = gridParticleIndex[globalThreadIndex];

    const PxgVec3 dta = pxgLoad3(deltaP[globalThreadIndex]);

    const bool locked = pxgMagnitudeSquared(dta) <= epsTolerance;
    const float4 origPos4 = origPos[globalThreadIndex];

    float4 pos4 = locked ? origPos4 : newPos[globalThreadIndex];

    if (pos4.w > 0.0f)
    {
        const uint phase = phases[globalThreadIndex];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const float maxVelocity = locked ? 0.0f : data.mMaxVelocity;

        const float4 newVel4 = newVels[globalThreadIndex];

        PxgVec3 newVel = pxgVec3(newVel4.x, newVel4.y, newVel4.z);

        const float4 j = deltas[globalThreadIndex];
        const float scale = 1.0f / (max(j.w, 1.0f));
        newVel.x += j.x * scale;
        newVel.y += j.y * scale;
        newVel.z += j.z * scale;

        const float magSq = pxgMagnitudeSquared(newVel);

        if (magSq > (maxVelocity * maxVelocity))
        {
            const float ratio = maxVelocity * rsqrt(magSq);
            newVel *= ratio;
        }

        if (lockFlags != 0u)
        {
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_X) != 0u)
            {
                pos4.x = origPos4.x;
                newVel.x = 0.0f;
            }
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_Y) != 0u)
            {
                pos4.y = origPos4.y;
                newVel.y = 0.0f;
            }
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_Z) != 0u)
            {
                pos4.z = origPos4.z;
                newVel.z = 0.0f;
            }
        }

        position[sortedIndex] = pos4;
        originalVels[sortedIndex] = float4(newVel.x, newVel.y, newVel.z, 0.0f);

        deltas[globalThreadIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// calculateDensityAndPotential / ps_calculateDensityAndPotentialLaunch

void pxgScCalculateDensityAndPotential(PxgParticleSystem* particleSystems, uint* activeParticleSystems,
    bool shouldComputePotentials, uint groupIdxY, uint3 groupThreadId, uint3 groupId, uint blockDimX)
{
    const uint particleId = activeParticleSystems[groupIdxY];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const bool hasDiffuseParticles =
        (particleSystem.mCommonData.mMaxDiffuseParticles > 0u) && shouldComputePotentials;

    float4* sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    float4* sortedNewVelocities = particleSystem.mSortedVelocities;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    uint* phases = particleSystem.mSortedPhaseArray;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    float* densities = particleSystem.mDensity;
    float* staticDensities = particleSystem.mStaticDensity;
    float4* normals = (float4*)particleSystem.mSurfaceNormal;
    float2* potentials = particleSystem.mDiffusePotentials;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = phases[p];

        if (!pxgScGetFluid(phase))
            return;

        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const PxgPBDParticleMaterialDerived derivedMaterial =
            particleSystem.mDerivedPBDMaterialData[group];

        const float4 xi4 = sortedNewPositions[p];
        const PxgVec3 xi = pxgLoad3(xi4);
        const PxgVec3 vi = pxgLoad3(sortedNewVelocities[p]);

        float rho = 0.0f;
        if (data.mRestDensityBoundary > 0.0)
            rho = staticDensities[p];

        PxgVec3 n = pxgVec3(0.0f, 0.0f, 0.0f);

        float weight = 0.0f;
        float div = 0.0f;

        const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

        const float cellSizeSq = particleSystem.mCommonData.mParticleContactDistanceSq;

        // apply position updates
        uint nextQ = 0u;
        PxgVec3 xjNext = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 vjNext = pxgVec3(0.0f, 0.0f, 0.0f);

        uint offset = p;

        if (contactCount > 0u)
        {
            xjNext = pxgLoad3(sortedNewPositions[collisionIndex[offset]]);
            offset += numParticles;
            if (hasDiffuseParticles)
                vjNext = pxgLoad3(sortedNewVelocities[collisionIndex[offset]]);
        }
        if (contactCount > 1u)
        {
            nextQ = collisionIndex[offset];
            offset += numParticles;
        }

        // apply position updates
        for (uint i = 0; i < contactCount; ++i, offset += numParticles)
        {
            const PxgVec3 xj = xjNext;
            const PxgVec3 vj = vjNext;
            if ((i + 1u) < contactCount)
            {
                xjNext = pxgLoad3(sortedNewPositions[nextQ]);

                if (hasDiffuseParticles)
                    vjNext = pxgLoad3(sortedNewVelocities[nextQ]);

                if ((i + 2u) < contactCount)
                    nextQ = collisionIndex[offset];
            }
            const PxgVec3 xij = xi - xj;

            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq < cellSizeSq)
            {
                const float rd = rsqrt(dSq);
                const float d = 1.0f / rd;

                const float mass = 1.0f;

                rho += mass * pxgScW(d, data.mSpiky1,
                    particleSystem.mCommonData.mParticleContactDistanceInv);
                weight += mass;

                if ((derivedMaterial.surfaceTensionDerived > 0.0f || hasDiffuseParticles) && d > 0.0f)
                {
                    const PxgVec3 dw = pxgScDWdx(d, data.mSpiky2,
                                            particleSystem.mCommonData.mParticleContactDistanceInv) *
                        xij * rd;
                    n += dw;

                    if (hasDiffuseParticles)
                    {
                        const PxgVec3 vij = vj - vi;

                        // divergence of velocity field
                        div += pxgDot(vij, dw);
                    }
                }
            }
        }

        // density constraint C = rho - rho_zero
        // tiny amount of negative rest density allowed. This helps to
        // stabilize the fluid
        float c = max(rho - data.mRestDensity, -data.mRestDensity * 0.005f);

        // scale constraint by pre-computed factor
        c *= data.mLambdaScale;

        densities[p] = c;

        // surface normals
        if (derivedMaterial.surfaceTensionDerived > 0.0f)
        {
            n *= derivedMaterial.surfaceTensionDerived;

            normals[p] = float4(n.x, n.y, n.z, weight);
        }

        if (hasDiffuseParticles)
        {
            if (xi4.w > 0.0f && rho > 0.0f)
                div /= (xi4.w * rho);

            potentials[p] = float2(div, max(1.0f - 2.0f * rho, 0.0f));
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_calculateDensityAndPotentialLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, bool shouldComputePotentials)
{
    pxgScCalculateDensityAndPotential(particleSystems, activeParticleSystems, shouldComputePotentials, groupId.y,
        groupThreadId, groupId, blockDimX);
}

// ---------------------------------------------------------------------------
// ps_solveDensityLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveDensityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float coefficient, float dt)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p >= numParticles)
        return;

    float4* sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    float4* sortedDeltaP = particleSystem.mSortedDeltaP;
    float* densities = particleSystem.mDensity;
    float4* normals = particleSystem.mSurfaceNormal;
    uint* phases = particleSystem.mSortedPhaseArray;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;
    float2* collisionForces = particleSystem.mDensityCollisionImpulses;

    float4* sortedVel = (float4*)particleSystem.mSortedVelocities;

    float4* deltas = (float4*)particleSystem.mDelta;

    {
        const uint phase = phases[p];

        const bool isFluid = pxgScGetFluid(phase);

        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        const PxgPBDParticleMaterialDerived derivedMaterial =
            particleSystem.mDerivedPBDMaterialData[group];
        const float4 xi4 = sortedNewPositions[p];

        // skip fixed particles
        if (xi4.w == 0.0f)
        {
            // need to clear delta array
            deltas[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }

        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

        const PxgVec3 xiDelta = pxgLoad3(sortedDeltaP[p]);

        const PxgVec3 xiVel = pxgLoad3(sortedVel[p]);

        // relying on the compiler removing this load if surface tension disabled
        const float4 ni4 = normals[p];
        const PxgVec3 ni = pxgVec3(ni4.x, ni4.y, ni4.z);

        const float scale = dt;

        const float density = densities[p];

        const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

        PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);

        const float cellSizeSq = particleSystem.mCommonData.mParticleContactDistanceSq;
        const float cflRadius = particleSystem.mCommonData.mParticleContactDistance * mat.cflCoefficient;
        const float solidRestDistance = 2.0f * data.mSolidRestOffset;

        const float spiky2 = data.mSpiky2;
        const float spiky1 = data.mSpiky1;
        const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;

        const float friction = mat.friction * mat.particleFrictionScale;

        const float cohesion = derivedMaterial.cohesion * scale;
        const float cohesion1 = derivedMaterial.cohesion1;
        const float cohesion2 = derivedMaterial.cohesion2;
        const float invRadius = particleSystem.mCommonData.mParticleContactDistanceInv;
        const float viscosity = mat.viscosity * scale * data.mInvRestDensity;
        const float adhesion = mat.adhesion * mat.particleAdhesionScale;

        const float cohesionRadius = solidRestDistance * mat.adhesionRadiusScale;

        const float invAura = 1.0f / (cohesionRadius - solidRestDistance);

        float weight = 0.0f;

        uint nextQ = 0u;
        uint nextNextQ = 0u;
        PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        uint nextPhase = 0u;
        float nextDensity = 0.0f;
        PxgVec3 nextDeltaQ = pxgVec3(0.0f, 0.0f, 0.0f);

        uint offset = p;

        if (contactCount > 0u)
        {
            nextQ = collisionIndex[offset];
            xj4Next = pxgLoad4(sortedNewPositions[nextQ]);
            nextPhase = phases[nextQ];
            nextDeltaQ = pxgLoad3(sortedDeltaP[nextQ]);

            if (isFluid)
                nextDensity = densities[nextQ];

            offset += numParticles;
        }
        if (contactCount > 1u)
        {
            nextNextQ = collisionIndex[offset];
            offset += numParticles;
        }

        // apply position updates
        for (uint i = 0u, writeOffset = p; i < contactCount; ++i, offset += numParticles, writeOffset += numParticles)
        {
            const PxgVec4 xj4 = xj4Next;
            const uint phase2 = nextPhase;
            const uint q = nextQ;
            const float density2 = nextDensity;
            const PxgVec3 xjDelta = nextDeltaQ;

            if ((i + 1u) < contactCount)
            {
                xj4Next = pxgLoad4(sortedNewPositions[nextNextQ]);
                nextPhase = phases[nextNextQ];
                if (isFluid)
                    nextDensity = densities[nextNextQ];

                nextQ = nextNextQ;
                nextDeltaQ = pxgLoad3(sortedDeltaP[nextNextQ]);

                if ((i + 2u) < contactCount)
                    nextNextQ = collisionIndex[offset];
            }

            const PxgVec3 xij = xi - pxgLoad3(xj4);
            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq >= 1e-10f)
            {
                const float d = sqrt(dSq);
                const PxgVec3 nij = (1.0f / d) * xij;

                if (pxgScGetFluid(phase2) && pxgScGetFluid(phase))
                {
                    if (dSq < cellSizeSq && dSq > 0.0f)
                    {
                        // apply delta from both constraints simultaneously
                        const float lambda = (density + density2) * 0.5f;

                        // bilateral density constraint
                        const float s = lambda * pxgScDWdx(d, spiky2, particleContactDistanceInv);

                        if (phase2 != phase)
                        {
                            // no cohesion between fluid particles of different
                            // phases (necessary for multiphase effects like
                            // Rayleigh Taylor)
                            delta -= s * nij;
                        }
                        else
                        {
                            const float c = cohesion * pxgScWCohesion(d, cohesion1, cohesion2, invRadius);

                            const PxgVec3 relDelta_ij = xiDelta - xjDelta;

                            // TOFIX: assume xi4.w to be 1.0f. If scaling is
                            // necessary, a new scaling param should be added
                            // rather than using the inverse mass to scale.
                            delta -= nij * (s + c);

                            // Viscosity
                            const float viscosityScale =
                                1.0f - (1.0f / (1.0f + viscosity * pxgScW(d, spiky1, particleContactDistanceInv)));
                            delta -= viscosityScale * relDelta_ij;

                            // CFL project delta difference to normal direction
                            const float relDeltaProj = pxgDot(nij, relDelta_ij);
                            if (relDeltaProj < -cflRadius)
                                delta -= nij * (relDeltaProj + cflRadius) * 0.5f;

                            if (mat.surfaceTension > 0.0f)
                                delta = delta - (ni - pxgLoad3(normals[q])) * scale;
                        }

                        weight += 1.0f;
                    }
                }
                else // if (d < solidRestDistance)
                {
                    float2 force = collisionForces[writeOffset];
                    float2 newForce;

                    const float w = xi4.w / (xi4.w + xj4.w);

                    const float e = (d - solidRestDistance);

                    const PxgVec3 xijD = xjDelta - xiDelta;

                    float adhesionClamp = 0.0f;

                    if (d < cohesionRadius)
                        adhesionClamp = max(0.0f, adhesion * pxgScOct(1.0f - e * invAura) * e);

                    const float mtd = clamp(min(e, max(-force.x, adhesionClamp)), -solidRestDistance, solidRestDistance);

                    newForce.x = force.x + mtd;
                    newForce.y = force.y;

                    if (newForce.x != 0.0f)
                    {
                        // position delta
                        const float deltaF = w * mtd;
                        delta -= nij * deltaF;

                        if (friction > 0.0f)
                        {
                            // measure relative displacement between particles this time-step
                            const PxgVec3 j = xiDelta - xjDelta;
                            const float jn = pxgDot(j, nij);

                            // tangential displacement this time-step
                            const PxgVec3 jt = j - jn * nij;
                            const float jtSq = pxgDot(jt, jt);

                            if (jtSq > 0.0f)
                            {
                                const float length = sqrt(jtSq);

                                const float maxForce = max(-newForce.x, 0.0f) * friction;
                                const float clampedForce = min(maxForce, length + newForce.y);
                                const float deltaForce = clampedForce - newForce.y;
                                {
                                    newForce.y += deltaForce;

                                    delta -= jt * deltaForce * w / length;
                                }
                            }
                        }

                        weight += 1.0f;
                    }
                    newForce.x = min(newForce.x, 0.0f);
                    collisionForces[writeOffset] = newForce;
                }
            }
        }

        delta *= coefficient;

        deltas[p] = float4(delta.x, delta.y, delta.z, weight);
    }
}

// ---------------------------------------------------------------------------
// ps_applyDeltaLaunch

[shader("compute")]
[numthreads(64, 1, 1)]
void ps_applyDeltaLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float dt)
{
    const float damp = 1.0f;

    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    const float relaxation = data.mRelaxationFactor;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    float4* deltas = (float4*)particleSystem.mDelta;

    float4* accumDeltaP = (float4*)particleSystem.mAccumDeltaP;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        // as a Jacobi solver we need to average deltas in order to guarantee
        // convergence (mass splitting); in order to improve convergence rate we
        // use an SOR style over-relaxation. Values >= 0.5 guarantee
        // convergence, but can occasionally use faster.
        const float4 j = deltas[p];
        const float4 accumDltaP = accumDeltaP[p];

        // Equal to (1/(relaxation))/dt
        const float scale = 1.0f / (max(j.w * relaxation, damp));

        const PxgVec3 deltaPos = pxgVec3(j.x, j.y, j.z);
        const PxgVec3 averagedPos = (deltaPos) * scale;

        accumDeltaP[p] = float4(accumDltaP.x + averagedPos.x, accumDltaP.y + averagedPos.y,
            accumDltaP.z + averagedPos.z, 0.0f);
        deltas[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

// ---------------------------------------------------------------------------
// ps_vorticityConfinementLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_vorticityConfinementLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    float4* sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    float4* sortedNewVelocities = particleSystem.mSortedVelocities;
    uint* sortedPhases = particleSystem.mSortedPhaseArray;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    float4* curl = (float4*)particleSystem.mCurl;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = sortedPhases[p];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);
        if (!pxgScGetFluid(phase) || mat.vorticityConfinement == 0.0f)
        {
            curl[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }

        const float4 xi4 = sortedNewPositions[p];
        const float4 vi4 = sortedNewVelocities[p];
        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
        const PxgVec3 vi = pxgVec3(vi4.x, vi4.y, vi4.z);

        const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

        PxgVec3 vorticity = pxgVec3(0.0f, 0.0f, 0.0f);

        const float dist2 = particleSystem.mCommonData.mParticleContactDistanceSq;

        const float spiky2 = data.mSpiky2;
        const float distanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;

        uint nextQ = 0u;
        uint nextNextQ = 0u;
        PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vj4Next = float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint nextPhase = 0u;

        uint offset = p;

        if (contactCount > 0u)
        {
            nextQ = collisionIndex[offset];
            xj4Next = pxgLoad4(sortedNewPositions[nextQ]);
            vj4Next = sortedNewVelocities[nextQ];
            nextPhase = sortedPhases[nextQ];

            offset += numParticles;
        }
        if (contactCount > 1u)
        {
            nextNextQ = collisionIndex[offset];
            offset += numParticles;
        }

        // apply velocity updates
        for (uint c = 0u; c < contactCount; ++c, offset += numParticles)
        {
            const PxgVec4 cj4 = xj4Next;
            const uint phasej = nextPhase;
            const float4 vj4 = vj4Next;

            if ((c + 1u) < contactCount)
            {
                xj4Next = pxgLoad4(sortedNewPositions[nextNextQ]);
                nextPhase = sortedPhases[nextNextQ];
                vj4Next = sortedNewVelocities[nextQ];

                nextQ = nextNextQ;

                if ((c + 2u) < contactCount)
                    nextNextQ = collisionIndex[offset];
            }
            if (!pxgScGetFluid(phasej))
                continue;

            const PxgVec3 xj = pxgVec3(cj4.x, cj4.y, cj4.z);
            const PxgVec3 xij = xi - xj;

            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq <= dist2 && dSq > 0.0f)
            {
                const PxgVec3 vj = pxgVec3(vj4.x, vj4.y, vj4.z);
                const PxgVec3 vij = vj - vi;

                const float d = sqrt(dSq);
                const PxgVec3 dw = pxgScDWdx(d, spiky2, distanceInv) * (xij / d);

                // curl of velocity field
                vorticity += pxgCross(vij, dw);
            }
        }

        curl[p] = float4(vorticity.x, vorticity.y, vorticity.z, pxgMagnitude(vorticity));
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_solveVelocityLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveVelocityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float dt)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const PxgParticleSystemData data = particleSystem.mData;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    float4* sortedNewPositions = (float4*)particleSystem.mSortedPositions_InvMass;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    float4* curls = (float4*)particleSystem.mCurl;
    uint* phases = particleSystem.mSortedPhaseArray;
    uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    float4* deltas = (float4*)particleSystem.mDelta;

    const float spiky2 = data.mSpiky2;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = phases[p];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(phaseToMat[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(particleSystem.mParticleMaterials, mi,
            particleSystem.mParticleMaterialStride);

        // No vorticity, so the whole kernel can be skipped for this particle.
        if (mat.vorticityConfinement <= 0.0f)
        {
            deltas[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }

        const float4 xi4 = sortedNewPositions[p];
        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

        const float4 curl4 = curls[p];

        PxgVec3 impulse = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 vorticityGrad = pxgVec3(0.0f, 0.0f, 0.0f);
        float weight = 0.0f;

        const float mParticleContactDistanceSq = particleSystem.mCommonData.mParticleContactDistanceSq;

        const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

        if (pxgScGetFluid(phase))
        {
            uint nextQ = 0u;
            uint nextNextQ = 0u;
            PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            uint nextPhase = 0u;
            float4 nextCurls = float4(0.0f, 0.0f, 0.0f, 0.0f);

            uint offset = p;

            if (contactCount > 0u)
            {
                nextQ = collisionIndex[offset];
                xj4Next = pxgLoad4(sortedNewPositions[nextQ]);
                nextPhase = phases[nextQ];
                nextCurls = curls[nextQ];

                offset += numParticles;
            }
            if (contactCount > 1u)
            {
                nextNextQ = collisionIndex[offset];
                offset += numParticles;
            }

            const float particleContactDistanceInv =
                particleSystem.mCommonData.mParticleContactDistanceInv;

            // apply velocity updates
            for (uint c = 0u; c < contactCount; ++c, offset += numParticles)
            {
                const PxgVec4 xj4 = xj4Next;
                const uint phasej = nextPhase;
                const float4 curl = nextCurls;

                if ((c + 1u) < contactCount)
                {
                    xj4Next = pxgLoad4(sortedNewPositions[nextNextQ]);
                    nextPhase = phases[nextNextQ];
                    nextCurls = curls[nextNextQ];

                    nextQ = nextNextQ;

                    if ((c + 2u) < contactCount)
                        nextNextQ = collisionIndex[offset];
                }

                const PxgVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
                const PxgVec3 xij = xi - xj;

                const float dSq = pxgMagnitudeSquared(xij);

                if (dSq <= mParticleContactDistanceSq && dSq > 0.0f)
                {
                    // apply fluid forces between particles
                    // ML: we explicitly compare to see if the phases are the
                    // same because we do not simulate cohesion or any other
                    // fluid-like behavior between particles in different phases
                    if (phase == phasej)
                    {
                        const float d = sqrt(dSq);
                        const PxgVec3 n = xij / d;

                        const PxgVec3 dw = pxgScDWdx(d, spiky2, particleContactDistanceInv) * n;
                        vorticityGrad += curl.w * dw;
                        weight += 1.0f;
                    }
                }
            }

            const PxgVec3 curl = pxgVec3(curl4.x, curl4.y, curl4.z);

            // dtSq here is incorrect (should be dt), but leaving it like this
            // for compatibility
            impulse += dt * data.mInvRestDensity * mat.vorticityConfinement *
                pxgCross(pxgScSafeNormalize(vorticityGrad, pxgVec3(0.0f, 0.0f, 0.0f)), curl);
        }

        deltas[p] = float4(impulse.x, impulse.y, impulse.z, weight);
    }
}

// ---------------------------------------------------------------------------
// ps_finalizeParticlesLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_finalizeParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint id, float invTotalDt, float velocityScale)
{
    PxgParticleSystem particleSystem = particleSystems[id];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    float4* vels = particleSystem.mSortedVelocities;
    float4* deltaP = particleSystem.mSortedDeltaP;

    if (globalThreadIndex < numParticles)
    {
        const float4 tVel = vels[globalThreadIndex];
        if (tVel.w != 0.0f)
        {
            const float4 dlta = deltaP[globalThreadIndex];
            const PxgVec3 deltaVel = pxgVec3(dlta.x * invTotalDt, dlta.y * invTotalDt, dlta.z * invTotalDt);
            const PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);

            // The reference keeps the velocity from the position change when it
            // is higher than the inferred velocity; assigning deltaVel in all
            // cases accelerates the system and makes picking jittery.
            if (pxgMagnitudeSquared(vel) > pxgMagnitudeSquared(deltaVel))
            {
                const PxgVec3 newVel = vel * velocityScale + (deltaVel * (1.0f - velocityScale));

                vels[globalThreadIndex] = float4(newVel.x, newVel.y, newVel.z, tVel.w);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ps_updateMaterials

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_updateMaterials(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxsPBDMaterialData* pbdMaterials,
    float invTotalDt)
{
    const uint particleId = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[particleId];
    const PxgParticleSystemData data = particleSystem.mData;
    const uint numPhaseToMaterials = data.mNumPhaseToMaterials;

    const uint i = groupThreadId.x + blockDimX * groupId.x;

    if (i < numPhaseToMaterials)
    {
        uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint mi = uint(phaseToMat[i]);
        const PxsPBDMaterialData mat = pbdMaterials[mi];

        const float fluidRestDistance = 2.0f * data.mFluidRestOffset;
        const float particleContactDistance = particleSystem.mCommonData.mParticleContactDistance;

        const float surfaceTension = data.mInvRestDensity * mat.surfaceTension / data.mFluidSurfaceConstraintScale;

        const float cohesion = mat.cohesion * particleContactDistance;

        // coefficients for a cubic that has C(0) = -1, C(restDistance) = 0,
        // C(1) = 0, dCdX(0) = 0
        const float rest = fluidRestDistance / particleContactDistance;
        const float cohesion1 = -(1.0f + rest) / pxgScSqr(rest);
        const float cohesion2 = (pxgScSqr(rest) + rest + 1.0f) / pxgScSqr(rest);

        PxgPBDParticleMaterialDerived derived;
        derived.surfaceTensionDerived = surfaceTension;
        derived.cohesion = cohesion;
        derived.cohesion1 = cohesion1;
        derived.cohesion2 = cohesion2;

        particleSystem.mDerivedPBDMaterialData[i] = derived;
    }
}

// ============================================================================
// Unified GPU AVBD PBF Kernels (SPIR-V)
// ============================================================================

bool pxgScIsFiniteF(float x) { return (asuint(x) & 0x7F800000u) != 0x7F800000u; }
bool pxgScIsFiniteV3(PxgVec3 v) { return pxgScIsFiniteF(v.x) && pxgScIsFiniteF(v.y) && pxgScIsFiniteF(v.z); }

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdSubstepPredictLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgSolverSharedDescBase* sharedDesc,
    PxgVec3 gravity, float invOuterIters, uint isFirstSubstep)
{
    const uint particleId = activeParticleSystems[groupId.y];
    const PxgParticleSystem ps = particleSystems[particleId];
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const float4 basePos4 = (isFirstSubstep != 0u)
        ? ps.mSortedOriginPos_InvMass[p]
        : ps.mSortedPositions_InvMass[p];

    if (basePos4.w == 0.0f)
    {
        if (isFirstSubstep != 0u)
        {
            ps.mSortedPositions_InvMass[p] = basePos4;
            ps.mSortedDeltaP[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const uint phase = ps.mSortedPhaseArray[p];
    const uint group = pxgScGetGroup(phase);
    const uint mi = uint(ps.mPhaseGroupToMaterialHandle[group]);
    const PxsPBDMaterialData mat = pxgScGetPBDMaterial(ps.mParticleMaterials, mi, ps.mParticleMaterialStride);

    const float subDt = sharedDesc->dt * invOuterIters;
    const float damping = 1.0f - min(1.0f, mat.damping * subDt);
    PxgVec3 vel = (pxgLoad3(ps.mSortedVelocities[p]) + gravity * (mat.gravityScale * subDt)) * damping;

    const float maxVel = ps.mData.mMaxVelocity;
    if (maxVel < 1.0e15f)
    {
        const float velSq = pxgMagnitudeSquared(vel);
        if (velSq > maxVel * maxVel)
            vel = vel * (maxVel * rsqrt(velSq));
    }

    const PxgVec3 baseDp = (isFirstSubstep != 0u) ? pxgVec3Zero() : pxgLoad3(ps.mSortedDeltaP[p]);
    const PxgVec3 stepDisp = vel * subDt;

    ps.mSortedPositions_InvMass[p] = float4(
        basePos4.x + stepDisp.x, basePos4.y + stepDisp.y, basePos4.z + stepDisp.z, basePos4.w);
    ps.mSortedDeltaP[p] = float4(
        baseDp.x + stepDisp.x, baseDp.y + stepDisp.y, baseDp.z + stepDisp.z, basePos4.w);
    ps.mSortedVelocities[p] = float4(vel.x, vel.y, vel.z, basePos4.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdCalculateDensityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgSolverSharedDescBase* sharedDesc,
    uint shouldComputePotentials)
{
    const uint particleId = activeParticleSystems[groupId.y];
    const PxgParticleSystem ps = particleSystems[particleId];
    const PxgParticleSystemData data = ps.mData;
    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const uint phase = ps.mSortedPhaseArray[p];
    if (!pxgScGetFluid(phase))
        return;

    float4* sortedNewPositions = ps.mSortedPositions_InvMass;
    const float4 xi4 = sortedNewPositions[p];
    if (xi4.w == 0.0f)
    {
        ps.mDensity[p] = 0.0f;
        return;
    }

    const bool hasDiffuseParticles = (ps.mCommonData.mMaxDiffuseParticles > 0u) && (shouldComputePotentials != 0u);
    const uint group = pxgScGetGroup(phase);
    const PxgPBDParticleMaterialDerived derivedMaterial = ps.mDerivedPBDMaterialData[group];
    const bool needNormals = (derivedMaterial.surfaceTensionDerived > 0.0f);
    const bool needGradVec = needNormals || hasDiffuseParticles;

    const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
    float4* sortedVel = ps.mSortedVelocities;
    const PxgVec3 vi = hasDiffuseParticles ? pxgLoad3(sortedVel[p]) : pxgVec3Zero();

    float rho = (data.mRestDensityBoundary > 0.0f) ? ps.mStaticDensity[p] : 0.0f;
    PxgVec3 gradSelf = pxgVec3Zero();
    float weight = 0.0f;
    float div = 0.0f;

    const uint contactCount = ps.mParticleSelfCollisionCount[p];
    uint* collisionIndex = ps.mCollisionIndex;
    const float cellSizeSq = ps.mCommonData.mParticleContactDistanceSq;
    const float invH = ps.mCommonData.mParticleContactDistanceInv;
    const float spiky1 = data.mSpiky1;
    const float spiky2 = data.mSpiky2;

    uint nextQ = 0u;
    PxgVec3 xjNext = pxgVec3Zero();
    PxgVec3 vjNext = pxgVec3Zero();
    uint offset = p;

    if (contactCount > 0u)
    {
        const uint q0 = collisionIndex[offset];
        xjNext = pxgLoad3(sortedNewPositions[q0]);
        if (hasDiffuseParticles)
            vjNext = pxgLoad3(sortedVel[q0]);
        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextQ = collisionIndex[offset];
        offset += numParticles;
    }

    for (uint i = 0u; i < contactCount; ++i, offset += numParticles)
    {
        const PxgVec3 xj = xjNext;
        const PxgVec3 vj = vjNext;
        if ((i + 1u) < contactCount)
        {
            const uint qCur = nextQ;
            xjNext = pxgLoad3(sortedNewPositions[qCur]);
            if (hasDiffuseParticles)
                vjNext = pxgLoad3(sortedVel[qCur]);
            if ((i + 2u) < contactCount)
                nextQ = collisionIndex[offset];
        }

        const PxgVec3 xij = xi - xj;
        const float dSq = pxgMagnitudeSquared(xij);
        if (dSq < cellSizeSq)
        {
            if (dSq > 1.0e-12f)
            {
                const float rd = rsqrt(dSq);
                const float d = dSq * rd;
                rho += pxgScW(d, spiky1, invH);
                weight += 1.0f;

                if (needGradVec)
                {
                    const PxgVec3 grad = xij * (pxgScDWdx(d, spiky2, invH) * rd);
                    gradSelf = gradSelf + grad;

                    if (hasDiffuseParticles)
                    {
                        const PxgVec3 vij = vj - vi;
                        div += pxgDot(vij, grad);
                    }
                }
            }
            else
            {
                rho += spiky1;
                weight += 1.0f;
            }
        }
    }

    const float c = max(rho - data.mRestDensity, 0.0f) * (1.5f * data.mLambdaScale);
    ps.mDensity[p] = c;

    if (needNormals)
    {
        const PxgVec3 n = gradSelf * derivedMaterial.surfaceTensionDerived;
        ps.mSurfaceNormal[p] = float4(n.x, n.y, n.z, weight);
    }

    if (hasDiffuseParticles)
    {
        if (xi4.w > 0.0f && rho > 0.0f)
            div /= (xi4.w * rho);
        ps.mDiffusePotentials[p] = float2(div, max(1.0f - 2.0f * rho, 0.0f));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdSolveDensityAndOneWayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgSolverSharedDescBase* sharedDesc,
    float coeff, float invOuterIters)
{
    const uint particleId = activeParticleSystems[groupId.y];
    const PxgParticleSystem ps = particleSystems[particleId];
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    float4* sortedNewPositions = ps.mSortedPositions_InvMass;
    float4* sortedDeltaP = ps.mSortedDeltaP;
    float4* accumDeltaP = ps.mAccumDeltaP;

    const float4 xi4 = sortedNewPositions[p];
    const PxgParticleSystemData data = ps.mData;
    if (xi4.w == 0.0f || ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u))
    {
        accumDeltaP[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const uint contactCount = ps.mParticleSelfCollisionCount[p];
    if (contactCount == 0u)
    {
        accumDeltaP[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float dt = sharedDesc->dt;
    const float subDt = dt * invOuterIters;
    uint* phases = ps.mSortedPhaseArray;
    uint16_t* phaseToMat = ps.mPhaseGroupToMaterialHandle;

    const uint phase = phases[p];
    const bool isFluid = pxgScGetFluid(phase);
    const uint group = pxgScGetGroup(phase);
    const uint mi = uint(phaseToMat[group]);
    const PxsPBDMaterialData mat = pxgScGetPBDMaterial(ps.mParticleMaterials, mi, ps.mParticleMaterialStride);

    const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
    const PxgVec3 xiDelta = pxgLoad3(sortedDeltaP[p]);

    float* densities = ps.mDensity;
    uint* collisionIndex = ps.mCollisionIndex;
    float4* normals = ps.mSurfaceNormal;
    float2* collisionForces = ps.mDensityCollisionImpulses;

    const PxgPBDParticleMaterialDerived derivedMaterial = ps.mDerivedPBDMaterialData[group];
    const float cellSize = ps.mCommonData.mParticleContactDistance;
    const float cellSizeSq = ps.mCommonData.mParticleContactDistanceSq;
    const float invH = ps.mCommonData.mParticleContactDistanceInv;
    const float spiky1 = data.mSpiky1;
    const float spiky2 = data.mSpiky2;
    const float solidRestDistance = 2.0f * data.mSolidRestOffset;

    const float cohesion = derivedMaterial.cohesion * subDt;
    const float cohesion1 = derivedMaterial.cohesion1;
    const float cohesion2 = derivedMaterial.cohesion2;
    const float viscosity = mat.viscosity * subDt * data.mInvRestDensity;
    const float cflRadius = cellSize * mat.cflCoefficient;
    const bool hasSurfaceTension = (mat.surfaceTension > 0.0f);
    const bool hasCohesion = (cohesion != 0.0f);
    const bool hasViscosity = (viscosity > 0.0f);
    const bool hasCfl = (mat.cflCoefficient < 1.0e4f);
    const bool needFluidDelta = isFluid && (hasViscosity || hasCfl);

    const float friction = mat.friction * mat.particleFrictionScale;
    const float adhesion = mat.adhesion * mat.particleAdhesionScale;
    const float cohesionRadius = solidRestDistance * mat.adhesionRadiusScale;
    const float invAura = (cohesionRadius > solidRestDistance) ? (1.0f / (cohesionRadius - solidRestDistance)) : 0.0f;

    const float lambdaI = isFluid ? densities[p] : 0.0f;
    const PxgVec3 ni = (isFluid && hasSurfaceTension) ? pxgLoad3(normals[p]) : pxgVec3Zero();

    PxgVec3 fluidDelta = pxgVec3Zero();
    float fluidWeight = 0.0f;
    PxgVec3 solidDelta = pxgVec3Zero();
    float solidWeight = 0.0f;

    uint nextQ = collisionIndex[p];
    uint nextNextQ = 0u;
    float4 xj4Next = sortedNewPositions[nextQ];
    uint nextPhase = phases[nextQ];
    float nextLambda = isFluid ? densities[nextQ] : 0.0f;
    PxgVec3 nextDeltaQ = (isFluid && pxgScGetFluid(nextPhase))
        ? (needFluidDelta ? pxgLoad3(sortedDeltaP[nextQ]) : pxgVec3Zero())
        : pxgLoad3(sortedDeltaP[nextQ]);

    uint offset = p + numParticles;
    if (contactCount > 1u)
    {
        nextNextQ = collisionIndex[offset];
        offset += numParticles;
    }

    for (uint i = 0u, writeOffset = p; i < contactCount; ++i, offset += numParticles, writeOffset += numParticles)
    {
        const float4 xj4 = xj4Next;
        const uint phase2 = nextPhase;
        const uint q = nextQ;
        const float lambdaJ = nextLambda;
        const PxgVec3 xjDelta = nextDeltaQ;

        if ((i + 1u) < contactCount)
        {
            xj4Next = sortedNewPositions[nextNextQ];
            nextPhase = phases[nextNextQ];
            if (isFluid)
                nextLambda = densities[nextNextQ];
            nextQ = nextNextQ;
            if (isFluid && pxgScGetFluid(nextPhase))
            {
                if (needFluidDelta)
                    nextDeltaQ = pxgLoad3(sortedDeltaP[nextNextQ]);
            }
            else
            {
                nextDeltaQ = pxgLoad3(sortedDeltaP[nextNextQ]);
            }
            if ((i + 2u) < contactCount)
                nextNextQ = collisionIndex[offset];
        }

        const PxgVec3 xij = pxgVec3(xi.x - xj4.x, xi.y - xj4.y, xi.z - xj4.z);
        const float dSq = pxgMagnitudeSquared(xij);

        if (dSq >= 1.0e-10f)
        {
            if (isFluid && pxgScGetFluid(phase2))
            {
                if (dSq < cellSizeSq)
                {
                    const float lam = (lambdaI + lambdaJ) * 0.5f;
                    const bool samePhase = (phase2 == phase);
                    const bool needAux = samePhase && (hasCohesion || hasViscosity || hasCfl || hasSurfaceTension);
                    if (lam > 0.0f || needAux)
                    {
                        const float rd = rsqrt(dSq);
                        const float d = dSq * rd;

                        float radial = (lam > 0.0f) ? (lam * pxgScDWdx(d, spiky2, invH) * rd) : 0.0f;
                        if (samePhase && hasCohesion)
                            radial += cohesion * pxgScWCohesion(d, cohesion1, cohesion2, invH) * rd;
                        if (radial != 0.0f)
                            fluidDelta = fluidDelta - xij * radial;

                        if (samePhase)
                        {
                            if (hasViscosity || hasCfl)
                            {
                                const PxgVec3 relDelta_ij = xiDelta - xjDelta;
                                if (hasViscosity)
                                {
                                    const float viscosityScale = 1.0f - (1.0f / (1.0f + viscosity * pxgScW(d, spiky1, invH)));
                                    fluidDelta = fluidDelta - relDelta_ij * viscosityScale;
                                }
                                if (hasCfl)
                                {
                                    const PxgVec3 nij = xij * rd;
                                    const float relDeltaProj = pxgDot(nij, relDelta_ij);
                                    if (relDeltaProj < -cflRadius)
                                        fluidDelta = fluidDelta - nij * ((relDeltaProj + cflRadius) * 0.5f);
                                }
                            }
                            if (hasSurfaceTension)
                                fluidDelta = fluidDelta - (ni - pxgLoad3(normals[q])) * subDt;
                        }
                    }
                    fluidWeight += 1.0f;
                }
            }
            else
            {
                const float rd = rsqrt(dSq);
                const float d = dSq * rd;
                const PxgVec3 nij = xij * rd;
                const float2 force = collisionForces[writeOffset];
                float2 newForce;
                const float denomW = xi4.w + xj4.w;
                const float w = (denomW > 0.0f) ? (xi4.w / denomW) : 0.0f;
                const float e = d - solidRestDistance;
                float adhesionClamp = 0.0f;
                if (d < cohesionRadius && invAura > 0.0f)
                    adhesionClamp = max(0.0f, adhesion * pxgScOct(1.0f - e * invAura) * e);

                const float mtd = clamp(min(e, max(-force.x, adhesionClamp)), -solidRestDistance, solidRestDistance);
                newForce.x = force.x + mtd;
                newForce.y = force.y;

                if (newForce.x != 0.0f)
                {
                    const float deltaF = w * mtd;
                    solidDelta = solidDelta - nij * deltaF;

                    if (friction > 0.0f)
                    {
                        const PxgVec3 j = xiDelta - xjDelta;
                        const float jn = pxgDot(j, nij);
                        const PxgVec3 jt = j - nij * jn;
                        const float jtSq = pxgDot(jt, jt);
                        if (jtSq > 0.0f)
                        {
                            const float len = sqrt(jtSq);
                            const float maxForce = max(-newForce.x, 0.0f) * friction;
                            const float clampedForce = min(maxForce, len + newForce.y);
                            const float deltaForce = clampedForce - newForce.y;
                            newForce.y += deltaForce;
                            solidDelta = solidDelta - jt * (deltaForce * w / len);
                        }
                    }
                    solidWeight += 1.0f;
                }
                newForce.x = min(newForce.x, 0.0f);
                collisionForces[writeOffset] = newForce;
            }
        }
    }

    PxgVec3 totalDelta = pxgVec3Zero();
    if (fluidWeight > 0.0f)
    {
        const float fluidScale = coeff / max(fluidWeight * data.mRelaxationFactor, 1.0f);
        totalDelta = totalDelta + fluidDelta * fluidScale;
    }
    if (solidWeight > 0.0f)
    {
        const float solidScale = coeff / max(solidWeight * data.mRelaxationFactor, 1.0f);
        totalDelta = totalDelta + solidDelta * solidScale;
    }

    accumDeltaP[p] = float4(totalDelta.x, totalDelta.y, totalDelta.z, 0.0f);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdApplyDensityAndOneWayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgSolverSharedDescBase* sharedDesc,
    float invOuterIters, float timeAlpha)
{
    const uint particleId = activeParticleSystems[groupId.y];
    const PxgParticleSystem ps = particleSystems[particleId];
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    float4* sortedNewPositions = ps.mSortedPositions_InvMass;
    float4* sortedDeltaP = ps.mSortedDeltaP;
    float4* sortedVel = ps.mSortedVelocities;
    float4* accumDeltaP = ps.mAccumDeltaP;

    const float4 ad4 = accumDeltaP[p];
    accumDeltaP[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);

    const float4 xi4 = sortedNewPositions[p];
    if (xi4.w == 0.0f)
        return;

    const PxgParticleSystemData data = ps.mData;
    const float dt = sharedDesc->dt;
    const float subDt = dt * invOuterIters;
    const float invSubDt = (subDt > 0.0f) ? (1.0f / subDt) : 0.0f;

    const PxgVec3 xiBefore = pxgVec3(xi4.x, xi4.y, xi4.z);
    PxgVec3 xi = pxgVec3(xi4.x + ad4.x, xi4.y + ad4.y, xi4.z + ad4.z);
    PxgVec3 xiDelta = pxgLoad3(sortedDeltaP[p]) + pxgVec3(ad4.x, ad4.y, ad4.z);
    const PxgVec3 vi = pxgLoad3(sortedVel[p]);

    const uint oneWayCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE, ps.mOneWayContactCount[p]);
    if (oneWayCount > 0u)
    {
        const uint phase = ps.mSortedPhaseArray[p];
        const uint group = pxgScGetGroup(phase);
        const uint mi = uint(ps.mPhaseGroupToMaterialHandle[group]);
        const PxsPBDMaterialData mat = pxgScGetPBDMaterial(ps.mParticleMaterials, mi, ps.mParticleMaterialStride);

        PxgParticleContactInfo* contacts = ps.mOneWayContactInfos;
        float2* appliedForces = ps.mOneWayForces;
        const float frictionCoefficient = mat.friction;
        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = data.mRestOffset;
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;

        for (uint c = 0u, cOff = p; c < oneWayCount; ++c, cOff += numParticles)
        {
            const float4 normalPenW = contacts[cOff].mNormal_PenW;
            const PxgVec3 nOut = pxgVec3(normalPenW.x, normalPenW.y, normalPenW.z);
            float2 appliedForce = appliedForces[cOff];

            const float sep = normalPenW.w + pxgDot(nOut, xiDelta);
            float clampVal = -appliedForce.x;
            if (adhesionRadiusScale > 0.0f && adhesion > 0.0f && adhesionRadius > 1.0e-6f && sep < adhesionRadius)
            {
                clampVal = min(clampVal, -max(0.0f, adhesion * pxgScQuart(1.0f - sep / adhesionRadius) * max(0.0f, sep)));
            }

            const float dN = max(clampVal, -sep);
            const float fnNew = max(0.0f, appliedForce.x + dN);

            if (dN != 0.0f)
            {
                xi = xi + nOut * dN;
                xiDelta = xiDelta + nOut * dN;
            }

            if (frictionCoefficient > 0.0f && dN > 0.0f)
            {
                const PxgVec3 subMove = (vi * subDt) + (xi - xiBefore);
                const PxgVec3 tang = subMove - nOut * pxgDot(nOut, subMove);
                const float tangSq = pxgMagnitudeSquared(tang);
                if (tangSq > 1.0e-14f)
                {
                    const float tangLen = sqrt(tangSq);
                    const float maxFric = dN * frictionCoefficient;
                    const float deltaFr = min(tangLen, maxFric);
                    if (deltaFr > 0.0f)
                    {
                        const PxgVec3 corr = tang * (deltaFr / tangLen);
                        xi = xi - corr;
                        xiDelta = xiDelta - corr;
                        appliedForce.y += deltaFr;
                    }
                }
            }

            appliedForce.x = fnNew;
            appliedForces[cOff] = appliedForce;
        }
    }

    const PxgVec3 posCorr = xi - xiBefore;
    sortedNewPositions[p] = float4(xi.x, xi.y, xi.z, xi4.w);
    sortedDeltaP[p] = float4(xiDelta.x, xiDelta.y, xiDelta.z, xi4.w);
    PxgVec3 vNew = vi + posCorr * invSubDt;
    const float maxVel = data.mMaxVelocity;
    if (maxVel < 1.0e15f)
    {
        const float vNewSq = pxgMagnitudeSquared(vNew);
        if (vNewSq > maxVel * maxVel)
            vNew = vNew * (maxVel * rsqrt(vNewSq));
    }
    sortedVel[p] = float4(vNew.x, vNew.y, vNew.z, xi4.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdFinalizeVelocityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgSolverSharedDescBase* sharedDesc,
    float velFilterRatio, float velFilterScale)
{
    const uint particleId = activeParticleSystems[groupId.y];
    const PxgParticleSystem ps = particleSystems[particleId];
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const float4 v4 = ps.mSortedVelocities[p];
    if (v4.w > 0.0f)
    {
        PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!pxgScIsFiniteV3(v))
        {
            v = pxgVec3Zero();
        }
        else
        {
            const float4 dp4 = ps.mSortedDeltaP[p];
            const float invDt = sharedDesc->invDtF32;
            const PxgVec3 chordVel = pxgVec3(dp4.x * invDt, dp4.y * invDt, dp4.z * invDt);
            const float vSq = pxgMagnitudeSquared(v);
            const float chordSq = pxgMagnitudeSquared(chordVel);
            const float ratio = (velFilterRatio > 0.0f) ? velFilterRatio : 2.0f;
            if (vSq > ratio * chordSq)
            {
                const float kVelScale = clamp(velFilterScale, 0.0f, 1.0f);
                v = v * kVelScale + chordVel * (1.0f - kVelScale);
            }
            const float maxVel = ps.mData.mMaxVelocity;
            if (maxVel < 1.0e15f)
            {
                const float clampedSq = pxgMagnitudeSquared(v);
                if (clampedSq > maxVel * maxVel)
                    v = v * (maxVel * rsqrt(clampedSq));
            }
        }
        ps.mSortedVelocities[p] = float4(v.x, v.y, v.z, v4.w);
    }
    ps.mAccumDeltaP[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}
#endif

#if PXG_WGSL
float pxgScGetParticleSpeculativeContactVolumeWgsl(out PxgVec3 cVolumePos, PxgVec3 currentPos,
    PxgVec3 predictedPos, float contactDist, bool isDiffuse, bool isTGS)
{
    const float scaleInvPGS = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_PGS;
    const float scaleInvTGS = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_TGS;
    const float scaleInvDiffuse = 1.0f / PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_DIFFUSE;

    float scaleInv;
    if (isDiffuse)
        scaleInv = scaleInvDiffuse;
    else
        scaleInv = isTGS ? scaleInvTGS : scaleInvPGS;

    const PxgVec3 cVolumeOffset = (predictedPos - currentPos) * scaleInv * 0.5f;
    cVolumePos = currentPos + cVolumeOffset;
    return pxgMagnitude(cVolumeOffset) + contactDist;
}

PxgVec3 pxgMin3Wgsl(PxgVec3 a, PxgVec3 b) { return pxgVec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z)); }
PxgVec3 pxgMax3Wgsl(PxgVec3 a, PxgVec3 b) { return pxgVec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z)); }

// WGSL layout of PxGpuParticleData (12 x 4 B).
struct PxGpuParticleDataWgsl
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

PxGpuParticleDataWgsl pxgArenaLdGpuParticleDataWgsl(uint w)
{
    PxGpuParticleDataWgsl d;
    d.mGridCellWidth = asfloat(pxgArenaU(w + 0u));
    d.mGridSizeX = pxgArenaU(w + 4u);
    d.mGridSizeY = pxgArenaU(w + 8u);
    d.mGridSizeZ = pxgArenaU(w + 12u);
    d.mParticleContactDistance = asfloat(pxgArenaU(w + 16u));
    d.mParticleContactDistanceInv = asfloat(pxgArenaU(w + 20u));
    d.mParticleContactDistanceSq = asfloat(pxgArenaU(w + 24u));
    d.mNumParticles = pxgArenaU(w + 28u);
    d.mMaxParticles = pxgArenaU(w + 32u);
    d.mMaxNeighborhood = pxgArenaU(w + 36u);
    d.mMaxDiffuseParticles = pxgArenaU(w + 40u);
    d.mNumParticleBuffers = pxgArenaU(w + 44u);
    return d;
}

// WGSL layout of PxgParticleSystemData (92 B; uint16 widens to uint).
struct PxgParticleSystemDataWgsl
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
    uint mLockFlags;
    uint mNumPhaseToMaterials;
    PxgVec3 mWind;
};

PxgParticleSystemDataWgsl pxgArenaLdParticleSystemDataWgsl(uint w)
{
    PxgParticleSystemDataWgsl d;
    d.mBoundCenter = pxgVec3(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)),
        asfloat(pxgArenaU(w + 8u)));
    d.mElementIndex = pxgArenaU(w + 12u);
    d.mRemapIndex = pxgArenaU(w + 16u);
    d.mRestOffset = asfloat(pxgArenaU(w + 20u));
    d.mSolidRestOffset = asfloat(pxgArenaU(w + 24u));
    d.mSpiky1 = asfloat(pxgArenaU(w + 28u));
    d.mSpiky2 = asfloat(pxgArenaU(w + 32u));
    d.mRestDensity = asfloat(pxgArenaU(w + 36u));
    d.mRestDensityBoundary = asfloat(pxgArenaU(w + 40u));
    d.mFluidSurfaceConstraintScale = asfloat(pxgArenaU(w + 44u));
    d.mLambdaScale = asfloat(pxgArenaU(w + 48u));
    d.mRelaxationFactor = asfloat(pxgArenaU(w + 52u));
    d.mFluidRestOffset = asfloat(pxgArenaU(w + 56u));
    d.mInvRestDensity = asfloat(pxgArenaU(w + 60u));
    d.mFlags = pxgArenaU(w + 64u);
    d.mMaxVelocity = asfloat(pxgArenaU(w + 68u));
    d.mLockFlags = pxgArenaLdU16(w + 72u);
    d.mNumPhaseToMaterials = pxgArenaU(w + 76u);
    d.mWind = pxgVec3(asfloat(pxgArenaU(w + 80u)), asfloat(pxgArenaU(w + 84u)),
        asfloat(pxgArenaU(w + 88u)));
    return d;
}

// Host x64 layout of PxgParticleSystem (608 B: every pointer is an 8 B x64
// device virtual address, so we read the low 32 bits at the true x64 offset).
struct PxgParticleSystemWgsl
{
    uint mUnsortedPositions_InvMass;
    uint mUnsortedVelocities;
    uint mUnsortedPhaseArray;
    uint mSortedPositions_InvMass;
    uint mSortedVelocities;
    uint mSortedPhaseArray;
    uint mUnsortedToSortedMapping;
    uint mSortedToUnsortedMapping;
    uint mParticleSelfCollisionCount;
    uint mCollisionIndex;
    uint mParticleMaterials;
    PxGpuParticleDataWgsl mCommonData;
    uint mOriginPos_InvMass;
    uint mGridParticleHash;
    uint mAccumDeltaP;
    uint mSortedDeltaP;
    uint mCellStart;
    uint mCellEnd;
    uint mCollisionHeaders;
    uint mDensityCollisionImpulses;
    uint mOneWayContactInfos;
    uint mOneWayForces;
    uint mOneWayNodeIndex;
    uint mOneWaySurfaceVelocity;
    uint mOneWayContactCount;
    uint mRestArray;
    PxgParticleSystemDataWgsl mData;
    uint mDensity;
    uint mStaticDensity;
    uint mSurfaceNormal;
    uint mDelta;
    uint mCurl;
    uint mNormalArray;
    uint mSortedOriginPos_InvMass;
    uint mParticleSimBuffers;
    uint mParticleBufferRunsum;
    uint mParticleBufferSortedUniqueIds;
    uint mParticleBufferSortedUniqueIdsOriginalIndex;
    uint mDiffuseSimBuffers;
    uint mNumDiffuseBuffers;
    uint mNumDiffuseParticles;
    uint mDiffusePosition_LifeTime;
    uint mDiffuseVelocity;
    uint mDiffusePotentials;
    uint mDiffuseCellStart;
    uint mDiffuseCellEnd;
    uint mDiffuseGridParticleHash;
    uint mDiffuseOriginPos_LifeTime;
    uint mDiffuseSortedPos_LifeTime;
    uint mDiffuseSortedOriginPos_LifeTime;
    uint mDiffuseSortedVel;
    uint mDiffuseSortedToUnsortedMapping;
    uint mDiffuseUnsortedToSortedMapping;
    uint mDiffuseOneWayContactInfos;
    uint mDiffuseOneWayForces;
    uint mDiffuseOneWayNodeIndex;
    uint mDiffuseOneWayContactCount;
    uint mDerivedPBDMaterialData;
    uint mParticleMaterialStride;
    uint mPhaseGroupToMaterialHandle;
};

PxgParticleSystemWgsl pxgArenaLdParticleSystemWgsl(uint w)
{
    PxgParticleSystemWgsl d;
    d.mUnsortedPositions_InvMass = pxgArenaU(w + 0u);
    d.mUnsortedVelocities = pxgArenaU(w + 8u);
    d.mUnsortedPhaseArray = pxgArenaU(w + 16u);
    d.mSortedPositions_InvMass = pxgArenaU(w + 24u);
    d.mSortedVelocities = pxgArenaU(w + 32u);
    d.mSortedPhaseArray = pxgArenaU(w + 40u);
    d.mUnsortedToSortedMapping = pxgArenaU(w + 48u);
    d.mSortedToUnsortedMapping = pxgArenaU(w + 56u);
    d.mParticleSelfCollisionCount = pxgArenaU(w + 64u);
    d.mCollisionIndex = pxgArenaU(w + 72u);
    d.mParticleMaterials = pxgArenaU(w + 80u);
    d.mCommonData = pxgArenaLdGpuParticleDataWgsl(w + 88u);
    d.mOriginPos_InvMass = pxgArenaU(w + 136u);
    d.mGridParticleHash = pxgArenaU(w + 144u);
    d.mAccumDeltaP = pxgArenaU(w + 152u);
    d.mSortedDeltaP = pxgArenaU(w + 160u);
    d.mCellStart = pxgArenaU(w + 168u);
    d.mCellEnd = pxgArenaU(w + 176u);
    d.mCollisionHeaders = pxgArenaU(w + 184u);
    d.mDensityCollisionImpulses = pxgArenaU(w + 192u);
    d.mOneWayContactInfos = pxgArenaU(w + 200u);
    d.mOneWayForces = pxgArenaU(w + 208u);
    d.mOneWayNodeIndex = pxgArenaU(w + 216u);
    d.mOneWaySurfaceVelocity = pxgArenaU(w + 224u);
    d.mOneWayContactCount = pxgArenaU(w + 232u);
    d.mRestArray = pxgArenaU(w + 240u);
    d.mData = pxgArenaLdParticleSystemDataWgsl(w + 248u);
    d.mDensity = pxgArenaU(w + 344u);
    d.mStaticDensity = pxgArenaU(w + 352u);
    d.mSurfaceNormal = pxgArenaU(w + 360u);
    d.mDelta = pxgArenaU(w + 368u);
    d.mCurl = pxgArenaU(w + 376u);
    d.mNormalArray = pxgArenaU(w + 384u);
    d.mSortedOriginPos_InvMass = pxgArenaU(w + 392u);
    d.mParticleSimBuffers = pxgArenaU(w + 400u);
    d.mParticleBufferRunsum = pxgArenaU(w + 408u);
    d.mParticleBufferSortedUniqueIds = pxgArenaU(w + 416u);
    d.mParticleBufferSortedUniqueIdsOriginalIndex = pxgArenaU(w + 424u);
    d.mDiffuseSimBuffers = pxgArenaU(w + 432u);
    d.mNumDiffuseBuffers = pxgArenaU(w + 440u);
    d.mNumDiffuseParticles = pxgArenaU(w + 448u);
    d.mDiffusePosition_LifeTime = pxgArenaU(w + 456u);
    d.mDiffuseVelocity = pxgArenaU(w + 464u);
    d.mDiffusePotentials = pxgArenaU(w + 472u);
    d.mDiffuseCellStart = pxgArenaU(w + 480u);
    d.mDiffuseCellEnd = pxgArenaU(w + 488u);
    d.mDiffuseGridParticleHash = pxgArenaU(w + 496u);
    d.mDiffuseOriginPos_LifeTime = pxgArenaU(w + 504u);
    d.mDiffuseSortedPos_LifeTime = pxgArenaU(w + 512u);
    d.mDiffuseSortedOriginPos_LifeTime = pxgArenaU(w + 520u);
    d.mDiffuseSortedVel = pxgArenaU(w + 528u);
    d.mDiffuseSortedToUnsortedMapping = pxgArenaU(w + 536u);
    d.mDiffuseUnsortedToSortedMapping = pxgArenaU(w + 544u);
    d.mDiffuseOneWayContactInfos = pxgArenaU(w + 552u);
    d.mDiffuseOneWayForces = pxgArenaU(w + 560u);
    d.mDiffuseOneWayNodeIndex = pxgArenaU(w + 568u);
    d.mDiffuseOneWayContactCount = pxgArenaU(w + 576u);
    d.mDerivedPBDMaterialData = pxgArenaU(w + 584u);
    d.mParticleMaterialStride = pxgArenaU(w + 592u);
    d.mPhaseGroupToMaterialHandle = pxgArenaU(w + 600u);
    return d;
}

static const uint PXG_SC_PARTICLE_SYSTEM_STRIDE = 608u;

// ===========================================================================
// Arena-address variants. `PxgParticleSystem` is read from the arena with the
// WGSL layout (every pointer is a 32-bit byte offset); the embedded
// PxGpuParticleData / PxgParticleSystemData keep their WGSL layout.
// ===========================================================================

uint pxgScGetGroupWgsl(uint phase) { return phase & PXG_SC_PARTICLE_PHASE_GROUP_MASK; }

// PxgSpatialMatrix (144 B: float[6][6]).
PxgSpatialMatrix pxgArenaLdSpatialMatrixWgsl(uint w)
{
    PxgSpatialMatrix m;
    for (uint i = 0u; i < 6u; ++i)
        for (uint j = 0u; j < 6u; ++j)
            m.column[i][j] = asfloat(pxgArenaU(w + (i * 6u + j) * 4u));
    return m;
}

// PxgSolverTxIData (64 B): PxgTransform (28 B) + PxgMat33 (36 B).
PxgSolverTxIData pxgArenaLdSolverTxIDataWgsl(uint w)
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

bool pxgScGetSelfCollideWgsl(uint phase) { return (phase & PXG_SC_PARTICLE_PHASE_SELF_COLLIDE) != 0u; }
bool pxgScGetSelfCollideFilterWgsl(uint phase)
{
    return (phase & PXG_SC_PARTICLE_PHASE_SELF_COLLIDE_FILTER) != 0u;
}
float pxgScSqrWgsl(float x) { return x * x; }

// PxsPBDMaterialData: 15 x 4 B, no pointers.
struct PxsPBDMaterialDataWgsl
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

PxsPBDMaterialDataWgsl pxgArenaLdPBDMaterialWgsl(uint w)
{
    PxsPBDMaterialDataWgsl d;
    d.friction = asfloat(pxgArenaU(w + 0u));
    d.damping = asfloat(pxgArenaU(w + 4u));
    d.adhesion = asfloat(pxgArenaU(w + 8u));
    d.gravityScale = asfloat(pxgArenaU(w + 12u));
    d.adhesionRadiusScale = asfloat(pxgArenaU(w + 16u));
    d.flags = pxgArenaU(w + 20u);
    d.viscosity = asfloat(pxgArenaU(w + 24u));
    d.vorticityConfinement = asfloat(pxgArenaU(w + 28u));
    d.surfaceTension = asfloat(pxgArenaU(w + 32u));
    d.cohesion = asfloat(pxgArenaU(w + 36u));
    d.lift = asfloat(pxgArenaU(w + 40u));
    d.drag = asfloat(pxgArenaU(w + 44u));
    d.cflCoefficient = asfloat(pxgArenaU(w + 48u));
    d.particleFrictionScale = asfloat(pxgArenaU(w + 52u));
    d.particleAdhesionScale = asfloat(pxgArenaU(w + 56u));
    return d;
}

// PxgPBDParticleMaterialDerived: 4 x 4 B.
struct PxgPBDParticleMaterialDerivedWgsl
{
    float surfaceTensionDerived;
    float cohesion;
    float cohesion1;
    float cohesion2;
};

void pxgArenaStPBDParticleMaterialDerivedWgsl(uint w, PxgPBDParticleMaterialDerivedWgsl d)
{
    pxgArenaSetF(w + 0u, d.surfaceTensionDerived);
    pxgArenaSetF(w + 4u, d.cohesion);
    pxgArenaSetF(w + 8u, d.cohesion1);
    pxgArenaSetF(w + 12u, d.cohesion2);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_updateParticleLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float invDt, uint skipNewPositionAdjustment)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    if (groupThreadIdx < numParticles)
    {
        const uint accumDeltaP = particleSystem.mAccumDeltaP;

        const uint sortedVelocity = particleSystem.mSortedVelocities;
        const uint sortedDeltaP = particleSystem.mSortedDeltaP;

        const float4 aDeltaP = pxgArenaLdFloat4(accumDeltaP + groupThreadIdx * 16u);
        const float4 oldVel = pxgArenaLdFloat4(sortedVelocity + groupThreadIdx * 16u);
        const float4 newVel = oldVel + aDeltaP * invDt;

        const float4 dp = pxgArenaLdFloat4(sortedDeltaP + groupThreadIdx * 16u);

        const uint sortedNewPos = particleSystem.mSortedPositions_InvMass;
        const float4 sortedPos = pxgArenaLdFloat4(sortedNewPos + groupThreadIdx * 16u);
        float4 sortedNewP = sortedPos;
        if (skipNewPositionAdjustment == 0u)
            sortedNewP += aDeltaP;

        pxgArenaStFloat4(accumDeltaP + groupThreadIdx * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        pxgArenaStFloat4(sortedVelocity + groupThreadIdx * 16u, newVel);
        pxgArenaStFloat4(sortedNewPos + groupThreadIdx * 16u,
            float4(sortedNewP.x, sortedNewP.y, sortedNewP.z, sortedPos.w));
        pxgArenaStFloat4(sortedDeltaP + groupThreadIdx * 16u, dp + aDeltaP);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_updateMaterials(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint pbdMaterials, float invTotalDt)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const PxgParticleSystemDataWgsl data = particleSystem.mData;
    const uint numPhaseToMaterials = data.mNumPhaseToMaterials;

    const uint i = groupThreadId.x + blockDimX * groupId.x;

    if (i < numPhaseToMaterials)
    {
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint mi = pxgArenaLdU16(phaseToMat + i * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(pbdMaterials + mi * 60u);

        const float fluidRestDistance = 2.0f * data.mFluidRestOffset;
        const float particleContactDistance = particleSystem.mCommonData.mParticleContactDistance;

        const float surfaceTension = data.mInvRestDensity * mat.surfaceTension / data.mFluidSurfaceConstraintScale;

        const float cohesion = mat.cohesion * particleContactDistance;

        // coefficients for a cubic that has C(0) = -1, C(restDistance) = 0,
        // C(1) = 0, dCdX(0) = 0
        const float rest = fluidRestDistance / particleContactDistance;
        const float cohesion1 = -(1.0f + rest) / pxgScSqrWgsl(rest);
        const float cohesion2 = (pxgScSqrWgsl(rest) + rest + 1.0f) / pxgScSqrWgsl(rest);

        PxgPBDParticleMaterialDerivedWgsl derived;
        derived.surfaceTensionDerived = surfaceTension;
        derived.cohesion = cohesion;
        derived.cohesion1 = cohesion1;
        derived.cohesion2 = cohesion2;

        pxgArenaStPBDParticleMaterialDerivedWgsl(particleSystem.mDerivedPBDMaterialData + i * 16u, derived);
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_integrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float dt, float epsTolerance)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    const uint globalThreadIndex = groupThreadId.x + groupId.x * blockDimX;

    if (globalThreadIndex >= particleSystem.mCommonData.mNumParticles)
        return;

    const uint position = particleSystem.mUnsortedPositions_InvMass;
    const uint newPos = particleSystem.mSortedPositions_InvMass;
    const uint origPos = particleSystem.mSortedOriginPos_InvMass;
    const uint deltaP = particleSystem.mSortedDeltaP;
    const uint originalVels = particleSystem.mUnsortedVelocities;
    const uint newVels = particleSystem.mSortedVelocities;

    const uint deltas = particleSystem.mDelta;

    const uint gridParticleIndex = particleSystem.mSortedToUnsortedMapping;

    const uint phases = particleSystem.mSortedPhaseArray;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    const uint lockFlags = data.mLockFlags;

    const uint sortedIndex = pxgArenaU(gridParticleIndex + globalThreadIndex * 4u);

    const PxgVec3 dta = pxgLoad3(pxgArenaLdFloat4(deltaP + globalThreadIndex * 16u));

    const bool locked = pxgMagnitudeSquared(dta) <= epsTolerance;
    const float4 origPos4 = pxgArenaLdFloat4(origPos + globalThreadIndex * 16u);

    float4 pos4 = locked ? origPos4 : pxgArenaLdFloat4(newPos + globalThreadIndex * 16u);

    if (pos4.w > 0.0f)
    {
        const uint phase = pxgArenaU(phases + globalThreadIndex * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const float maxVelocity = locked ? 0.0f : data.mMaxVelocity;

        const float4 newVel4 = pxgArenaLdFloat4(newVels + globalThreadIndex * 16u);

        PxgVec3 newVel = pxgVec3(newVel4.x, newVel4.y, newVel4.z);

        const float4 j = pxgArenaLdFloat4(deltas + globalThreadIndex * 16u);
        const float scale = 1.0f / (max(j.w, 1.0f));
        newVel.x += j.x * scale;
        newVel.y += j.y * scale;
        newVel.z += j.z * scale;

        const float magSq = pxgMagnitudeSquared(newVel);

        if (magSq > (maxVelocity * maxVelocity))
        {
            const float ratio = maxVelocity * rsqrt(magSq);
            newVel *= ratio;
        }

        if (lockFlags != 0u)
        {
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_X) != 0u)
            {
                pos4.x = origPos4.x;
                newVel.x = 0.0f;
            }
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_Y) != 0u)
            {
                pos4.y = origPos4.y;
                newVel.y = 0.0f;
            }
            if ((lockFlags & PXG_SC_PARTICLE_LOCK_Z) != 0u)
            {
                pos4.z = origPos4.z;
                newVel.z = 0.0f;
            }
        }

        pxgArenaStFloat4(position + sortedIndex * 16u, pos4);
        pxgArenaStFloat4(originalVels + sortedIndex * 16u, float4(newVel.x, newVel.y, newVel.z, 0.0f));

        pxgArenaStFloat4(deltas + globalThreadIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

// PxgParticleSimBuffer (32 B: four pointers + four uints).
struct PxgParticleSimBufferWgsl
{
    uint mPositionInvMasses;
    uint mVelocities;
    uint mRestPositions;
    uint mPhases;
    uint mNumActiveParticles;
    uint mFlags;
    uint mDiffuseParticleBufferIndex;
    uint mUniqueId;
};

PxgParticleSimBufferWgsl pxgArenaLdParticleSimBufferWgsl(uint w)
{
    PxgParticleSimBufferWgsl d;
    d.mPositionInvMasses = pxgArenaU(w + 0u);
    d.mVelocities = pxgArenaU(w + 8u);
    d.mRestPositions = pxgArenaU(w + 16u);
    d.mPhases = pxgArenaU(w + 24u);
    d.mNumActiveParticles = pxgArenaU(w + 32u);
    d.mFlags = pxgArenaU(w + 36u);
    d.mDiffuseParticleBufferIndex = pxgArenaU(w + 40u);
    d.mUniqueId = pxgArenaU(w + 44u);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_stepParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float dt, float invTotalDt,
    uint isFirstIteration, uint isTGS, uint externalForcesEveryTgsIterationEnabled, PxgVec3 gravity)
{
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + groupId.y * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint srcPositions = isFirstIteration != 0u ? particleSystem.mSortedOriginPos_InvMass
                                                     : particleSystem.mSortedPositions_InvMass;
    const uint positions = particleSystem.mSortedPositions_InvMass;
    const uint vels = particleSystem.mSortedVelocities;
    const uint deltaP = particleSystem.mSortedDeltaP;

    const uint phases = particleSystem.mSortedPhaseArray;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    if (globalThreadIndex < numParticles)
    {
        const uint phase = pxgArenaU(phases + globalThreadIndex * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const float cflVel = particleSystem.mData.mMaxVelocity;

        const float4 tPos = pxgArenaLdFloat4(srcPositions + globalThreadIndex * 16u);
        if (tPos.w != 0.0f)
        {
            PxgVec3 vel = pxgLoad3(pxgArenaLdFloat4(vels + globalThreadIndex * 16u));

            bool velChanged = false;
            if (externalForcesEveryTgsIterationEnabled != 0u)
            {
                const float damping = 1.0f - min(1.0f, mat.damping * dt);
                vel = (vel + gravity * mat.gravityScale * dt) * damping;
                velChanged = true;
            }

            const float velLimit = cflVel;

            if (pxgMagnitudeSquared(vel) > velLimit * velLimit)
            {
                vel = pxgNormalized(vel) * velLimit;
                velChanged = true;
            }

            const PxgVec3 dlta = isFirstIteration != 0u
                ? pxgVec3(0.0f, 0.0f, 0.0f)
                : pxgLoad3(pxgArenaLdFloat4(deltaP + globalThreadIndex * 16u));

            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

            const PxgVec3 delta = vel * dt;

            const PxgVec3 pos = oldPos + delta;

            const PxgVec3 totalDelta = delta + dlta;

            if (velChanged)
                pxgArenaStFloat4(vels + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));

            pxgArenaStFloat4(positions + globalThreadIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));
            pxgArenaStFloat4(deltaP + globalThreadIndex * 16u,
                float4(totalDelta.x, totalDelta.y, totalDelta.z, tPos.w));
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUnsortedArrayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.z * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        const uint unsortedPositions = particleSystem.mUnsortedPositions_InvMass;
        const uint unsortedVels = particleSystem.mUnsortedVelocities;
        const uint unsortedRestArray = particleSystem.mRestArray;
        const uint unsortedPhases = particleSystem.mUnsortedPhaseArray;

        const PxgParticleSimBufferWgsl buffer =
            pxgArenaLdParticleSimBufferWgsl(particleSystem.mParticleSimBuffers + bufferIndex * 48u);
        const uint offset = pxgArenaU(particleSystem.mParticleBufferRunsum + bufferIndex * 4u);

        const uint particles = buffer.mPositionInvMasses;
        const uint velocities = buffer.mVelocities;
        const uint restPose = buffer.mRestPositions;
        const uint phases = buffer.mPhases;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

        const uint flags = buffer.mFlags;

        if (globalThreadIndex < buffer.mNumActiveParticles)
        {
            const uint ind = offset + globalThreadIndex;
            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_POSITION) != 0u)
                pxgArenaStFloat4(unsortedPositions + ind * 16u,
                    pxgArenaLdFloat4(particles + globalThreadIndex * 16u));

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_VELOCITY) != 0u)
                pxgArenaStFloat4(unsortedVels + ind * 16u,
                    pxgArenaLdFloat4(velocities + globalThreadIndex * 16u));

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_PHASE) != 0u)
                pxgArenaSetU(unsortedPhases + ind * 4u, pxgArenaU(phases + globalThreadIndex * 4u));

            if ((flags & PXG_SC_PARTICLE_BUFFER_UPDATE_RESTPOSITION) != 0u && restPose != 0u)
                pxgArenaStFloat4(unsortedRestArray + ind * 16u,
                    pxgArenaLdFloat4(restPose + globalThreadIndex * 16u));
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ps_applyDeltaLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float dt)
{
    const float damp = 1.0f;

    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    const float relaxation = data.mRelaxationFactor;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const uint deltas = particleSystem.mDelta;

    const uint accumDeltaP = particleSystem.mAccumDeltaP;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        // as a Jacobi solver we need to average deltas in order to guarantee
        // convergence (mass splitting); in order to improve convergence rate we
        // use an SOR style over-relaxation. Values >= 0.5 guarantee
        // convergence, but can occasionally use faster.
        const float4 j = pxgArenaLdFloat4(deltas + p * 16u);
        const float4 accumDltaP = pxgArenaLdFloat4(accumDeltaP + p * 16u);

        // Equal to (1/(relaxation))/dt
        const float scale = 1.0f / (max(j.w * relaxation, damp));

        const PxgVec3 deltaPos = pxgVec3(j.x, j.y, j.z);
        const PxgVec3 averagedPos = (deltaPos) * scale;

        pxgArenaStFloat4(accumDeltaP + p * 16u,
            float4(accumDltaP.x + averagedPos.x, accumDltaP.y + averagedPos.y, accumDltaP.z + averagedPos.z, 0.0f));
        pxgArenaStFloat4(deltas + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUserBufferLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.z * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        const uint unsortedPositions = particleSystem.mUnsortedPositions_InvMass;
        const uint unsortedVels = particleSystem.mUnsortedVelocities;

        const PxgParticleSimBufferWgsl buffer =
            pxgArenaLdParticleSimBufferWgsl(particleSystem.mParticleSimBuffers + bufferIndex * 48u);
        const uint offset = pxgArenaU(particleSystem.mParticleBufferRunsum + bufferIndex * 4u);

        const uint particles = buffer.mPositionInvMasses;
        const uint velocities = buffer.mVelocities;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

        if (globalThreadIndex < buffer.mNumActiveParticles)
        {
            const uint ind = offset + globalThreadIndex;
            pxgArenaStFloat4(particles + globalThreadIndex * 16u,
                pxgArenaLdFloat4(unsortedPositions + ind * 16u));
            pxgArenaStFloat4(velocities + globalThreadIndex * 16u,
                pxgArenaLdFloat4(unsortedVels + ind * 16u));
        }

        if (globalThreadIndex == 0u)
            pxgArenaSetU(particleSystem.mParticleSimBuffers + bufferIndex * 48u + 36u, 0u);
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_preIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, PxgVec3 gravity, float dt, uint isTGS,
    uint externalForcesEveryTgsIterationEnabled)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint contactCounts = particleSystem.mOneWayContactCount;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint positions = particleSystem.mUnsortedPositions_InvMass;
    const uint vels = particleSystem.mUnsortedVelocities;
    const uint oriPositions = particleSystem.mOriginPos_InvMass;

    const uint accumDeltaP = particleSystem.mAccumDeltaP;

    const uint phases = particleSystem.mUnsortedPhaseArray;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    if (globalThreadIndex < numParticles)
    {
        const uint activeIndex = globalThreadIndex;
        const uint phase = pxgArenaU(phases + activeIndex * 4u);

        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const float damping = 1.0f - min(1.0f, mat.damping * dt);

        const PxgVec3 tGravity = gravity * mat.gravityScale;

        const float4 tPos = pxgArenaLdFloat4(positions + activeIndex * 16u);
        PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);

        pxgArenaStFloat4(oriPositions + activeIndex * 16u, tPos);

        PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);
        if (tPos.w != 0.0f)
        {
            const PxgVec3 tVel = pxgLoad3(pxgArenaLdFloat4(vels + activeIndex * 16u));

            PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);

            vel = (tVel + tGravity * dt) * damping;

            const float forwardProjectionStepScale = isTGS != 0u ? PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_TGS
                                                                 : PXG_PARTICLE_FORWARD_PROJECTION_STEP_SCALE_PGS;
            delta = vel * dt * forwardProjectionStepScale;

            pos += delta;

            pxgArenaStFloat4(positions + activeIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));
        }

        if (externalForcesEveryTgsIterationEnabled == 0u)
            pxgArenaStFloat4(vels + activeIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));

        // initialize to zero
        pxgArenaStFloat4(accumDeltaP + globalThreadIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        pxgArenaSetU(contactCounts + globalThreadIndex * 4u, 0u);

        const uint oneWayForces = particleSystem.mOneWayForces;
        for (uint i = globalThreadIndex; i < (PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE * numParticles);
             i += numParticles)
        {
            pxgArenaStFloat2(oneWayForces + i * 8u, float2(0.0f, 0.0f));
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_calculateHashLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const float cellWidth = particleSystem.mCommonData.mGridCellWidth;

    const uint hashArray = particleSystem.mGridParticleHash;
    const uint particleIndex = particleSystem.mSortedToUnsortedMapping;

    const uint index = groupThreadId.x + groupId.x * blockDimX;

    if (index >= numParticles)
        return;

    const uint pos_invmass = particleSystem.mUnsortedPositions_InvMass;

    const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX,
        particleSystem.mCommonData.mGridSizeY, particleSystem.mCommonData.mGridSizeZ);

    const float4 pos = pxgArenaLdFloat4(pos_invmass + index * 16u);

    const int3 gridPos = pxgCalcGridPos(pos, cellWidth);

    const uint hashValue = pxgCalcGridHash(gridPos, gridSize);

    pxgArenaSetU(hashArray + index * 4u, hashValue);
    pxgArenaSetU(particleIndex + index * 4u, index);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_calculateHashForDiffuseParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint maxParticles = particleSystem.mCommonData.mMaxDiffuseParticles;
    const uint numParticles = pxgArenaU(particleSystem.mNumDiffuseParticles);
    const float cellWidth = particleSystem.mCommonData.mGridCellWidth;

    const uint index = groupThreadId.x + groupId.x * blockDimX;

    if (index >= maxParticles)
        return;

    const uint hashArray = particleSystem.mDiffuseGridParticleHash;
    const uint particleIndex = particleSystem.mDiffuseSortedToUnsortedMapping;

    pxgArenaSetU(particleIndex + index * 4u, index);

    if (index >= numParticles)
    {
        pxgArenaSetU(hashArray + index * 4u, PXG_SC_EMPTY_CELL);
        return;
    }

    const uint posLife = particleSystem.mDiffusePosition_LifeTime;

    const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX, particleSystem.mCommonData.mGridSizeY,
        particleSystem.mCommonData.mGridSizeZ);

    const float4 pos = pxgArenaLdFloat4(posLife + index * 16u);

    const int3 gridPos = pxgCalcGridPos(pos, cellWidth);
    const uint hashValue = pxgCalcGridHash(gridPos, gridSize);

    pxgArenaSetU(hashArray + index * 4u, hashValue);
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_preDiffuseIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, PxgVec3 gravity, float dt)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint numParticles = pxgArenaU(particleSystem.mNumDiffuseParticles);

    const uint positions = particleSystem.mDiffusePosition_LifeTime;
    const uint vels = particleSystem.mDiffuseVelocity;
    const uint oriPositions = particleSystem.mDiffuseOriginPos_LifeTime;
    const uint contactCounts = particleSystem.mDiffuseOneWayContactCount;

    if (globalThreadIndex < numParticles)
    {
        const float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);

        pxgArenaStFloat4(oriPositions + globalThreadIndex * 16u, tPos);

        const PxgVec3 tVel = pxgLoad3(pxgArenaLdFloat4(vels + globalThreadIndex * 16u));

        const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

        const PxgVec3 vel = tVel + gravity * dt;

        const PxgVec3 pos = oldPos + vel * dt;

        pxgArenaStFloat4(positions + globalThreadIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));

        pxgArenaStFloat4(vels + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));

        // reset count. If contactCounts is null, this means solver is pbd
        if (contactCounts != 0u)
        {
            const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, particleId, globalThreadIndex);
            pxgScratchSetU(scratchSlot, 0u);
            pxgArenaSetU(contactCounts + globalThreadIndex * 4u, 0u);
        }
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_reorderDataAndFindCellStartLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id)
{
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint index = groupThreadId.x + groupId.x * blockDimX;
    const bool isDiffuseParticlesThread = groupId.z == 1u;

    uint numParticles = particleSystem.mCommonData.mNumParticles;
    uint gridParticleHash = particleSystem.mGridParticleHash;
    uint gridParticleIndex = particleSystem.mSortedToUnsortedMapping;
    uint cellStart = particleSystem.mCellStart;
    uint cellEnd = particleSystem.mCellEnd;
    uint reverseLookup = particleSystem.mUnsortedToSortedMapping;

    if (isDiffuseParticlesThread)
    {
        // Early termination if there are no diffuse particles or is not using PBD
        if (pxgWgUniformB(particleSystem.mCommonData.mMaxDiffuseParticles == 0u))
            return;

        numParticles = pxgWgUniform(pxgArenaU(particleSystem.mNumDiffuseParticles));
        gridParticleHash = particleSystem.mDiffuseGridParticleHash;
        gridParticleIndex = particleSystem.mDiffuseSortedToUnsortedMapping;
        cellStart = particleSystem.mDiffuseCellStart;
        cellEnd = particleSystem.mDiffuseCellEnd;
        reverseLookup = particleSystem.mDiffuseUnsortedToSortedMapping;
    }

    uint hash = 0u;

    if (index < numParticles)
    {
        hash = pxgArenaU(gridParticleHash + index * 4u);

        // Load hash data into shared memory so that we can look at the
        // neighbouring particle's hash value without loading two hash values
        // per thread.
        pxgScSharedHash[groupThreadId.x + 1u] = hash;

        if (index > 0u && groupThreadId.x == 0u)
        {
            // first thread in block must load neighbour particle hash
            pxgScSharedHash[0] = pxgArenaU(gridParticleHash + (index - 1u) * 4u);
        }
    }

    GroupMemoryBarrierWithGroupSync();

    // common buffers
    uint pos = particleSystem.mUnsortedPositions_InvMass;
    uint vel = particleSystem.mUnsortedVelocities;

    uint sortedPos = particleSystem.mSortedPositions_InvMass;
    uint sortedVel0 = particleSystem.mSortedVelocities;

    uint origin_pos = particleSystem.mOriginPos_InvMass;
    uint sortedOriginPos = particleSystem.mSortedOriginPos_InvMass;

    if (isDiffuseParticlesThread)
    {
        pos = particleSystem.mDiffusePosition_LifeTime;
        vel = particleSystem.mDiffuseVelocity;

        sortedPos = particleSystem.mDiffuseSortedPos_LifeTime;
        sortedVel0 = particleSystem.mDiffuseSortedVel;

        origin_pos = particleSystem.mDiffuseOriginPos_LifeTime;
        sortedOriginPos = particleSystem.mDiffuseSortedOriginPos_LifeTime;
    }

    // regular particles only
    const uint phases = particleSystem.mUnsortedPhaseArray;

    const uint sortedDeltaP = particleSystem.mSortedDeltaP;
    const uint sortedPhases = particleSystem.mSortedPhaseArray;

    if (index < numParticles)
    {
        const uint sortedIndex = pxgArenaU(gridParticleIndex + index * 4u);

        const float4 p = pxgArenaLdFloat4(pos + sortedIndex * 16u);
        const float4 v = pxgArenaLdFloat4(vel + sortedIndex * 16u);

        const uint otherHash = pxgScSharedHash[groupThreadId.x];

        if (index == 0u || hash != otherHash)
        {
            pxgArenaSetU(cellStart + hash * 4u, index);

            if (index > 0u)
                pxgArenaSetU(cellEnd + otherHash * 4u, index);
        }

        if (index == numParticles - 1u)
            pxgArenaSetU(cellEnd + hash * 4u, index + 1u);

        pxgArenaStFloat4(sortedPos + index * 16u, p);
        pxgArenaStFloat4(sortedVel0 + index * 16u, v);
        pxgArenaSetU(reverseLookup + sortedIndex * 4u, index);

        const float4 orig = pxgArenaLdFloat4(origin_pos + sortedIndex * 16u);
        pxgArenaStFloat4(sortedOriginPos + index * 16u, orig);

        if (!isDiffuseParticlesThread)
        {
            pxgArenaStFloat4(sortedDeltaP + index * 16u, float4(p.x - orig.x, p.y - orig.y, p.z - orig.z, p.w));
            pxgArenaSetU(sortedPhases + index * 4u, pxgArenaU(phases + sortedIndex * 4u));
        }
    }
}

// PxgBounds3 (24 B: two PxgVec3, align 4).
PxgBounds3 pxgArenaLdBounds3Wgsl(uint w)
{
    PxgBounds3 b;
    b.minimum = pxgVec3(asfloat(pxgArenaU(w + 0u)), asfloat(pxgArenaU(w + 4u)), asfloat(pxgArenaU(w + 8u)));
    b.maximum = pxgVec3(asfloat(pxgArenaU(w + 12u)), asfloat(pxgArenaU(w + 16u)), asfloat(pxgArenaU(w + 20u)));
    return b;
}

[shader("compute")]
[numthreads(32, 32, 1)]
void ps_updateBoundFirstPassLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id, uint isTGS, uint bounds)
{
    const uint numWarpsPerBlock = PXG_SC_PS_NUM_WARPS_UPDATEBOUND;

    const uint warpIndex = groupThreadId.y;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const uint numDiffuseParticles =
        (particleSystem.mCommonData.mMaxDiffuseParticles > 0u) ? pxgArenaU(particleSystem.mNumDiffuseParticles) : 0u;
    const uint numParticles = max(particleSystem.mCommonData.mNumParticles, numDiffuseParticles);
    const uint globalWarpIndex = groupId.x * numWarpsPerBlock + warpIndex;
    const uint globalThreadIndex = threadIndexInWarp + PXG_WARP_SIZE * globalWarpIndex;

    const uint currentPositions = particleSystem.mOriginPos_InvMass;
    const uint predictedPositions = particleSystem.mUnsortedPositions_InvMass;
    const uint currentDiffusePositions = particleSystem.mDiffuseOriginPos_LifeTime;
    const uint predictedDiffusePositions = particleSystem.mDiffusePosition_LifeTime;

    PxgVec3 minPos = pxgVec3(PXG_SC_MAX_F32, PXG_SC_MAX_F32, PXG_SC_MAX_F32);
    PxgVec3 maxPos = pxgVec3(-PXG_SC_MAX_F32, -PXG_SC_MAX_F32, -PXG_SC_MAX_F32);

    if (globalThreadIndex < numParticles)
    {
        const bool enableCCD = (particleSystem.mData.mFlags & PXG_SC_PARTICLE_ENABLE_SPECULATIVE_CCD) > 0u;
        if (globalThreadIndex < particleSystem.mCommonData.mNumParticles)
        {
            const PxgVec3 predictedPos = pxgLoad3(pxgArenaLdFloat4(predictedPositions + globalThreadIndex * 16u));
            if (enableCCD)
            {
                const PxgVec3 currentPos = pxgLoad3(pxgArenaLdFloat4(currentPositions + globalThreadIndex * 16u));
                PxgVec3 cVolumePos;
                const float cVolumeRadius =
                    pxgScGetParticleSpeculativeContactVolumeWgsl(cVolumePos, currentPos, predictedPos, 0.0f, false, isTGS != 0u);
                minPos = cVolumePos - pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
                maxPos = cVolumePos + pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius);
            }
            else
            {
                minPos = predictedPos;
                maxPos = predictedPos;
            }
        }

        if (globalThreadIndex < numDiffuseParticles)
        {
            const PxgVec3 predictedPos =
                pxgLoad3(pxgArenaLdFloat4(predictedDiffusePositions + globalThreadIndex * 16u));
            if (enableCCD)
            {
                const PxgVec3 currentPos =
                    pxgLoad3(pxgArenaLdFloat4(currentDiffusePositions + globalThreadIndex * 16u));
                PxgVec3 cVolumePos;
                const float cVolumeRadius = pxgScGetParticleSpeculativeContactVolumeWgsl(cVolumePos, currentPos,
                    predictedPos, 0.0f, true, isTGS != 0u);
                minPos = pxgMin3Wgsl(minPos, cVolumePos - pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius));
                maxPos = pxgMax3Wgsl(maxPos, cVolumePos + pxgVec3(cVolumeRadius, cVolumeRadius, cVolumeRadius));
            }
            else
            {
                minPos = pxgMin3Wgsl(minPos, predictedPos);
                maxPos = pxgMax3Wgsl(maxPos, predictedPos);
            }
        }
    }

    float maxv[3];
    float minv[3];
    minv[0] = pxgWarpReductionMin(minPos.x);
    minv[1] = pxgWarpReductionMin(minPos.y);
    minv[2] = pxgWarpReductionMin(minPos.z);

    maxv[0] = pxgWarpReductionMax(maxPos.x);
    maxv[1] = pxgWarpReductionMax(maxPos.y);
    maxv[2] = pxgWarpReductionMax(maxPos.z);

    // result stored in the last thread in the warp (31)
    if (threadIndexInWarp == 31u)
    {
        pxgScUpdateBoundMin[0][warpIndex] = minv[0];
        pxgScUpdateBoundMax[0][warpIndex] = maxv[0];

        pxgScUpdateBoundMin[1][warpIndex] = minv[1];
        pxgScUpdateBoundMax[1][warpIndex] = maxv[1];

        pxgScUpdateBoundMin[2][warpIndex] = minv[2];
        pxgScUpdateBoundMax[2][warpIndex] = maxv[2];
    }

    GroupMemoryBarrierWithGroupSync();

    if (warpIndex < 3u && threadIndexInWarp == 0u)
    {
        float newMin = PXG_SC_MAX_F32;
        float newMax = -PXG_SC_MAX_F32;
        for (uint w = 0u; w < 32u; ++w)
        {
            newMin = min(newMin, pxgScUpdateBoundMin[warpIndex][w]);
            newMax = max(newMax, pxgScUpdateBoundMax[warpIndex][w]);
        }

        const uint base = bounds + groupId.x * 24u;
        pxgArenaSetF(base + warpIndex * 4u, newMin);
        pxgArenaSetF(base + 12u + warpIndex * 4u, newMax);
    }
}

[shader("compute")]
[numthreads(32, 32, 1)]
void ps_updateBoundSecondPassLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id, uint bounds, uint numBounds, uint boundArray,
    uint contactDists, uint elemIndex)
{
    const uint warpIndex = groupThreadId.y;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    if (warpIndex == 0u && threadIndexInWarp < 3u)
    {
        pxgScUpdateBoundBound[threadIndexInWarp] = PXG_SC_MAX_F32;
        pxgScUpdateBoundBound[threadIndexInWarp + 3u] = -PXG_SC_MAX_F32;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint numIterations = (numBounds + PXG_SC_PS_BLOCKDIM_UPDATEBOUND - 1u) / PXG_SC_PS_BLOCKDIM_UPDATEBOUND;

    float minv[3];
    float maxv[3];
    for (uint i = 0; i < numIterations; ++i)
    {
        const uint boundIndex = groupThreadId.x + warpIndex * PXG_WARP_SIZE + i * PXG_SC_PS_BLOCKDIM_UPDATEBOUND;

        PxgBounds3 bound;
        bound.minimum = pxgVec3(PXG_SC_MAX_F32, PXG_SC_MAX_F32, PXG_SC_MAX_F32);
        bound.maximum = pxgVec3(-PXG_SC_MAX_F32, -PXG_SC_MAX_F32, -PXG_SC_MAX_F32);
        if (boundIndex < numBounds)
            bound = pxgArenaLdBounds3Wgsl(bounds + boundIndex * 24u);

        minv[0] = pxgWarpReductionMin(bound.minimum.x);
        minv[1] = pxgWarpReductionMin(bound.minimum.y);
        minv[2] = pxgWarpReductionMin(bound.minimum.z);

        maxv[0] = pxgWarpReductionMax(bound.maximum.x);
        maxv[1] = pxgWarpReductionMax(bound.maximum.y);
        maxv[2] = pxgWarpReductionMax(bound.maximum.z);

        minv[0] = pxgShfl(minv[0], 31u);
        minv[1] = pxgShfl(minv[1], 31u);
        minv[2] = pxgShfl(minv[2], 31u);

        maxv[0] = pxgShfl(maxv[0], 31u);
        maxv[1] = pxgShfl(maxv[1], 31u);
        maxv[2] = pxgShfl(maxv[2], 31u);

        if (threadIndexInWarp == 31u)
        {
            pxgScUpdateBoundMin[0][warpIndex] = minv[0];
            pxgScUpdateBoundMax[0][warpIndex] = maxv[0];

            pxgScUpdateBoundMin[1][warpIndex] = minv[1];
            pxgScUpdateBoundMax[1][warpIndex] = maxv[1];

            pxgScUpdateBoundMin[2][warpIndex] = minv[2];
            pxgScUpdateBoundMax[2][warpIndex] = maxv[2];
        }

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex < 3u && threadIndexInWarp == 0u)
        {
            float newMin = PXG_SC_MAX_F32;
            float newMax = -PXG_SC_MAX_F32;
            for (uint w = 0u; w < 32u; ++w)
            {
                newMin = min(newMin, pxgScUpdateBoundMin[warpIndex][w]);
                newMax = max(newMax, pxgScUpdateBoundMax[warpIndex][w]);
            }

            pxgScUpdateBoundBound[warpIndex] = min(pxgScUpdateBoundBound[warpIndex], newMin);
            pxgScUpdateBoundBound[warpIndex + 3u] = max(pxgScUpdateBoundBound[warpIndex + 3u], newMax);
        }

        // required because the next loop iteration writes into sMin / sMax again
        GroupMemoryBarrierWithGroupSync();
    }

    // sMinMax is written above and read below
    GroupMemoryBarrierWithGroupSync();

    if (warpIndex == 0u && threadIndexInWarp < 6u)
    {
        const float contactDist = asfloat(pxgArenaU(contactDists + elemIndex * 4u));

        // compute min(0-2) max(3-5)
        const float value = threadIndexInWarp < 3u ? (pxgScUpdateBoundBound[threadIndexInWarp] - contactDist)
                                                   : (pxgScUpdateBoundBound[threadIndexInWarp] + contactDist);

        const uint base = boundArray + elemIndex * 24u;

        if (threadIndexInWarp == 0u)
            pxgArenaSetF(base + 0u, value);
        else if (threadIndexInWarp == 1u)
            pxgArenaSetF(base + 4u, value);
        else if (threadIndexInWarp == 2u)
            pxgArenaSetF(base + 8u, value);
        else if (threadIndexInWarp == 3u)
            pxgArenaSetF(base + 12u, value);
        else if (threadIndexInWarp == 4u)
            pxgArenaSetF(base + 16u, value);
        else
            pxgArenaSetF(base + 20u, value);

        // compute bound center directly from shared bounds (avoids conditional pxgShfl barrier)
        if (threadIndexInWarp < 3u)
        {
            const float boundCenter =
                (pxgScUpdateBoundBound[threadIndexInWarp] + pxgScUpdateBoundBound[threadIndexInWarp + 3u]) * 0.5f;
            const uint centerBase = particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE + 248u;
            pxgArenaSetF(centerBase + threadIndexInWarp * 4u, boundCenter);
        }
    }
}

bool pxgScGetFluidWgsl(uint phase) { return (phase & PXG_SC_PARTICLE_PHASE_FLUID) != 0u; }

float pxgScDWdxWgsl(float x, float kSpiky2, float kInvRadius) { return -kSpiky2 * (1.0f - x * kInvRadius); }

PxgVec3 pxgScSafeNormalizeWgsl(PxgVec3 v, PxgVec3 fallback)
{
    const float m = pxgMagnitudeSquared(v);
    return m > 0.0f ? v * rsqrt(m) : fallback;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveVelocityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float dt)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint curls = particleSystem.mCurl;
    const uint phases = particleSystem.mSortedPhaseArray;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    const uint deltas = particleSystem.mDelta;

    const float spiky2 = data.mSpiky2;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = pxgArenaU(phases + p * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        // No vorticity, so the whole kernel can be skipped for this particle.
        if (mat.vorticityConfinement <= 0.0f)
        {
            pxgArenaStFloat4(deltas + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            return;
        }

        const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

        const float4 curl4 = pxgArenaLdFloat4(curls + p * 16u);

        PxgVec3 impulse = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 vorticityGrad = pxgVec3(0.0f, 0.0f, 0.0f);
        float weight = 0.0f;

        const float mParticleContactDistanceSq = particleSystem.mCommonData.mParticleContactDistanceSq;

        const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

        if (pxgScGetFluidWgsl(phase))
        {
            uint nextQ = 0u;
            uint nextNextQ = 0u;
            PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
            uint nextPhase = 0u;
            float4 nextCurls = float4(0.0f, 0.0f, 0.0f, 0.0f);

            uint offset = p;

            if (contactCount > 0u)
            {
                nextQ = pxgArenaU(collisionIndex + offset * 4u);
                xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));
                nextPhase = pxgArenaU(phases + nextQ * 4u);
                nextCurls = pxgArenaLdFloat4(curls + nextQ * 16u);

                offset += numParticles;
            }
            if (contactCount > 1u)
            {
                nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
                offset += numParticles;
            }

            const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;

            // apply velocity updates
            for (uint c = 0u; c < contactCount; ++c, offset += numParticles)
            {
                const PxgVec4 xj4 = xj4Next;
                const uint phasej = nextPhase;
                const float4 curl = nextCurls;

                if ((c + 1u) < contactCount)
                {
                    xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u));
                    nextPhase = pxgArenaU(phases + nextNextQ * 4u);
                    nextCurls = pxgArenaLdFloat4(curls + nextNextQ * 16u);

                    nextQ = nextNextQ;

                    if ((c + 2u) < contactCount)
                        nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
                }

                const PxgVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
                const PxgVec3 xij = xi - xj;

                const float dSq = pxgMagnitudeSquared(xij);

                if (dSq <= mParticleContactDistanceSq && dSq > 0.0f)
                {
                    // apply fluid forces between particles
                    // ML: we explicitly compare to see if the phases are the
                    // same because we do not simulate cohesion or any other
                    // fluid-like behavior between particles in different phases
                    if (phase == phasej)
                    {
                        const float d = sqrt(dSq);
                        const PxgVec3 n = xij / d;

                        const PxgVec3 dw = pxgScDWdxWgsl(d, spiky2, particleContactDistanceInv) * n;
                        vorticityGrad += curl.w * dw;
                        weight += 1.0f;
                    }
                }
            }

            const PxgVec3 curl = pxgVec3(curl4.x, curl4.y, curl4.z);

            // dtSq here is incorrect (should be dt), but leaving it like this
            // for compatibility
            impulse += dt * data.mInvRestDensity * mat.vorticityConfinement *
                pxgCross(pxgScSafeNormalizeWgsl(vorticityGrad, pxgVec3(0.0f, 0.0f, 0.0f)), curl);
        }

        pxgArenaStFloat4(deltas + p * 16u, float4(impulse.x, impulse.y, impulse.z, weight));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_finalizeParticlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id, float invTotalDt, float velocityScale)
{
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint vels = particleSystem.mSortedVelocities;
    const uint deltaP = particleSystem.mSortedDeltaP;

    if (globalThreadIndex < numParticles)
    {
        const float4 tVel = pxgArenaLdFloat4(vels + globalThreadIndex * 16u);
        if (tVel.w != 0.0f)
        {
            const float4 dlta = pxgArenaLdFloat4(deltaP + globalThreadIndex * 16u);
            const PxgVec3 deltaVel = pxgVec3(dlta.x * invTotalDt, dlta.y * invTotalDt, dlta.z * invTotalDt);
            const PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);

            // The reference keeps the velocity from the position change when it
            // is higher than the inferred velocity; assigning deltaVel in all
            // cases accelerates the system and makes picking jittery.
            if (pxgMagnitudeSquared(vel) > pxgMagnitudeSquared(deltaVel))
            {
                const PxgVec3 newVel = vel * velocityScale + (deltaVel * (1.0f - velocityScale));

                pxgArenaStFloat4(vels + globalThreadIndex * 16u, float4(newVel.x, newVel.y, newVel.z, tVel.w));
            }
        }
    }
}

float pxgScWWgsl(float x, float kSpiky1, float kInvRadius)
{
    const float t = 1.0f - x * kInvRadius;
    return kSpiky1 * (t * t);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_accumulateFEMParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContactInfo, uint totalNumPairs, uint rangeStart, uint rangeEnd,
    uint deltaP)
{
    const uint numTests = pxgArenaU(totalNumPairs);

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = pxgArenaU(rangeStart + workIndex * 4u);
        const uint endIndex = pxgArenaU(rangeEnd + workIndex * 4u);

        float4 accumulatedDeltaP = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float fcount = 0.0f;

        for (uint j = startIndex; j < endIndex; ++j)
        {
            const float4 tDelta = pxgArenaLdFloat4(deltaP + j * 16u);
            accumulatedDeltaP.x += tDelta.x;
            accumulatedDeltaP.y += tDelta.y;
            accumulatedDeltaP.z += tDelta.z;
            fcount += tDelta.w;
        }

        const float recipCount = fcount > 0.0f ? 1.0f / fcount : 0.0f;

        accumulatedDeltaP.x *= recipCount;
        accumulatedDeltaP.y *= recipCount;
        accumulatedDeltaP.z *= recipCount;

        // PxgFemOtherContactInfo (16 B): pairInd0 @0 (u64), pairInd1 @8,
        // rigidMatInd_isInCollision @12.
        const uint info = sortedContactInfo + startIndex * 16u;
        const uint tParticleSystemId = pxgArenaU(info + 4u);
        const uint tParticleId = pxgArenaU(info + 0u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + tParticleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

        // store deltaV changed in mAccumDeltaV. mAccumDeltaV will be
        // initialized to zero in ps_preIntegrateLaunch
        const uint accumDeltaP = particleSystem.mAccumDeltaP;

        pxgArenaStFloat4(accumDeltaP + tParticleId * 16u,
            pxgArenaLdFloat4(accumDeltaP + tParticleId * 16u) + accumulatedDeltaP);
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_accumulateDeltaVParticleLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint totalNumPairs, uint rangeStart, uint rangeEnd,
    uint deltaPos)
{
    const uint numTests = pxgArenaU(totalNumPairs);

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = pxgArenaU(rangeStart + workIndex * 4u);
        const uint endIndex = pxgArenaU(rangeEnd + workIndex * 4u);

        float4 accumulatedDeltaP = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float fcount = 0.0f;
        for (uint j = startIndex; j < endIndex; ++j)
        {
            const float4 tDelta = pxgArenaLdFloat4(deltaPos + j * 16u);
            accumulatedDeltaP.x += tDelta.x;
            accumulatedDeltaP.y += tDelta.y;
            accumulatedDeltaP.z += tDelta.z;
            fcount += tDelta.w;
        }

        const float recipCount = 1.0f / max(1.0f, fcount);

        accumulatedDeltaP.x *= recipCount;
        accumulatedDeltaP.y *= recipCount;
        accumulatedDeltaP.z *= recipCount;

        // PxgParticlePrimitiveContact (32 B): normal_pen @0, rigidId @16,
        // particleId @24.
        const uint contact = sortedContacts + startIndex * 32u;
        const uint tParticleSystemId = pxgArenaU(contact + 28u);
        const uint tParticleId = pxgArenaU(contact + 24u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + tParticleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

        // sortedVelocity1 should have selfCollision deltaV and the final result
        // will be stored in sortedVelocity1
        const uint accumDeltaP = particleSystem.mAccumDeltaP;

        pxgArenaStFloat4(accumDeltaP + tParticleId * 16u,
            pxgArenaLdFloat4(accumDeltaP + tParticleId * 16u) + accumulatedDeltaP);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_accumulateStaticDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    const float restDensityBoundary = data.mRestDensityBoundary;
    if (restDensityBoundary > 0.0f)
    {
        const uint numParticles = particleSystem.mCommonData.mNumParticles;
        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

        if (groupThreadIdx < numParticles)
        {
            const uint contacts = particleSystem.mOneWayContactInfos;
            const uint contactCounts = particleSystem.mOneWayContactCount;
            const uint contactCount = min(pxgArenaU(contactCounts + groupThreadIdx * 4u),
                PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE);

            const float spiky1 = data.mSpiky1;
            const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;
            const float restDistance = data.mFluidRestOffset;

            float rho = 0.0f;
            for (uint i = 0u, index = groupThreadIdx; i < contactCount; ++i, index += numParticles)
            {
                const float4 normal_pen = pxgArenaLdFloat4(contacts + index * 16u);

                rho += pxgScWWgsl(max(0.0f, normal_pen.w + restDistance), spiky1, particleContactDistanceInv);
            }
            pxgArenaSetF(particleSystem.mStaticDensity + groupThreadIdx * 4u, min(rho, restDensityBoundary));
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_accumulateRigidDensity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint totalNumPairs, uint rangeStart, uint rangeEnd)
{
    const uint numTests = pxgArenaU(totalNumPairs);

    const uint nbBlocksRequired = (numTests + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numTests)
            return;

        const uint startIndex = pxgArenaU(rangeStart + workIndex * 4u);
        const uint endIndex = pxgArenaU(rangeEnd + workIndex * 4u);

        const uint contact0 = sortedContacts + startIndex * 32u;
        const uint tParticleSystemId = pxgArenaU(contact0 + 28u);
        const uint tParticleId = pxgArenaU(contact0 + 24u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + tParticleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const float restDensityBoundary = particleSystem.mData.mRestDensityBoundary;

        if (restDensityBoundary > 0.0f)
        {
            const float spiky1 = particleSystem.mData.mSpiky1;
            const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;
            const float restDistance = particleSystem.mData.mFluidRestOffset;

            float rho = asfloat(pxgArenaU(particleSystem.mStaticDensity + tParticleId * 4u));

            for (uint j = startIndex; j < endIndex; ++j)
            {
                const float4 normal_pen = pxgArenaLdFloat4(sortedContacts + j * 32u);

                rho += pxgScWWgsl(max(0.0f, normal_pen.w + restDistance), spiky1, particleContactDistanceInv);
            }

            // sortedVelocity1 should have selfCollision deltaV and the final
            // result will be stored in sortedVelocity1
            pxgArenaSetF(particleSystem.mStaticDensity + tParticleId * 4u, min(rho, restDensityBoundary));
        }
    }
}

float pxgScPsCubeWgsl(float x) { return x * x * x; }

float pxgScOctWgsl(float x)
{
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return x4 * x4;
}

float pxgScWCohesionWgsl(float x, float kCohesion1, float kCohesion2, float kInvRadius)
{
    const float w = x * kInvRadius;
    return kCohesion1 * pxgScPsCubeWgsl(w) + kCohesion2 * (w * w) - 1.0f;
}

PxgPBDParticleMaterialDerivedWgsl pxgArenaLdPBDMaterialDerivedWgsl(uint w)
{
    PxgPBDParticleMaterialDerivedWgsl d;
    d.surfaceTensionDerived = asfloat(pxgArenaU(w + 0u));
    d.cohesion = asfloat(pxgArenaU(w + 4u));
    d.cohesion1 = asfloat(pxgArenaU(w + 8u));
    d.cohesion2 = asfloat(pxgArenaU(w + 12u));
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveDensityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float coefficient, float dt)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p >= numParticles)
        return;

    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint sortedDeltaP = particleSystem.mSortedDeltaP;
    const uint densities = particleSystem.mDensity;
    const uint normals = particleSystem.mSurfaceNormal;
    const uint phases = particleSystem.mSortedPhaseArray;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;
    const uint collisionForces = particleSystem.mDensityCollisionImpulses;

    const uint sortedVel = particleSystem.mSortedVelocities;

    const uint deltas = particleSystem.mDelta;

    {
        const uint phase = pxgArenaU(phases + p * 4u);

        const bool isFluid = pxgScGetFluidWgsl(phase);

        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const PxgPBDParticleMaterialDerivedWgsl derivedMaterial =
            pxgArenaLdPBDMaterialDerivedWgsl(particleSystem.mDerivedPBDMaterialData + group * 16u);
        const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);

        // skip fixed particles
        if (xi4.w == 0.0f)
        {
            // need to clear delta array
            pxgArenaStFloat4(deltas + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            return;
        }

        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

        const PxgVec3 xiDelta = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + p * 16u));

        const PxgVec3 xiVel = pxgLoad3(pxgArenaLdFloat4(sortedVel + p * 16u));

        // relying on the compiler removing this load if surface tension disabled
        const float4 ni4 = pxgArenaLdFloat4(normals + p * 16u);
        const PxgVec3 ni = pxgVec3(ni4.x, ni4.y, ni4.z);

        const float scale = dt;

        const float density = asfloat(pxgArenaU(densities + p * 4u));

        const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

        PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);

        const float cellSizeSq = particleSystem.mCommonData.mParticleContactDistanceSq;
        const float cflRadius = particleSystem.mCommonData.mParticleContactDistance * mat.cflCoefficient;
        const float solidRestDistance = 2.0f * data.mSolidRestOffset;

        const float spiky2 = data.mSpiky2;
        const float spiky1 = data.mSpiky1;
        const float particleContactDistanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;

        const float friction = mat.friction * mat.particleFrictionScale;

        const float cohesion = derivedMaterial.cohesion * scale;
        const float cohesion1 = derivedMaterial.cohesion1;
        const float cohesion2 = derivedMaterial.cohesion2;
        const float invRadius = particleSystem.mCommonData.mParticleContactDistanceInv;
        const float viscosity = mat.viscosity * scale * data.mInvRestDensity;
        const float adhesion = mat.adhesion * mat.particleAdhesionScale;

        const float cohesionRadius = solidRestDistance * mat.adhesionRadiusScale;

        const float invAura = 1.0f / (cohesionRadius - solidRestDistance);

        float weight = 0.0f;

        uint nextQ = 0u;
        uint nextNextQ = 0u;
        PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        uint nextPhase = 0u;
        float nextDensity = 0.0f;
        PxgVec3 nextDeltaQ = pxgVec3(0.0f, 0.0f, 0.0f);

        uint offset = p;

        if (contactCount > 0u)
        {
            nextQ = pxgArenaU(collisionIndex + offset * 4u);
            xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));
            nextPhase = pxgArenaU(phases + nextQ * 4u);
            nextDeltaQ = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextQ * 16u));

            if (isFluid)
                nextDensity = asfloat(pxgArenaU(densities + nextQ * 4u));

            offset += numParticles;
        }
        if (contactCount > 1u)
        {
            nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
            offset += numParticles;
        }

        // apply position updates
        for (uint i = 0u, writeOffset = p; i < contactCount; ++i, offset += numParticles, writeOffset += numParticles)
        {
            const PxgVec4 xj4 = xj4Next;
            const uint phase2 = nextPhase;
            const uint q = nextQ;
            const float density2 = nextDensity;
            const PxgVec3 xjDelta = nextDeltaQ;

            if ((i + 1u) < contactCount)
            {
                xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u));
                nextPhase = pxgArenaU(phases + nextNextQ * 4u);
                if (isFluid)
                    nextDensity = asfloat(pxgArenaU(densities + nextNextQ * 4u));

                nextQ = nextNextQ;
                nextDeltaQ = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextNextQ * 16u));

                if ((i + 2u) < contactCount)
                    nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
            }

            const PxgVec3 xij = xi - pxgVec3(xj4.x, xj4.y, xj4.z);
            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq >= 1e-10f)
            {
                const float d = sqrt(dSq);
                const PxgVec3 nij = (1.0f / d) * xij;

                if (pxgScGetFluidWgsl(phase2) && pxgScGetFluidWgsl(phase))
                {
                    if (dSq < cellSizeSq && dSq > 0.0f)
                    {
                        // apply delta from both constraints simultaneously
                        const float lambda = (density + density2) * 0.5f;

                        // bilateral density constraint
                        const float s = lambda * pxgScDWdxWgsl(d, spiky2, particleContactDistanceInv);

                        if (phase2 != phase)
                        {
                            // no cohesion between fluid particles of different
                            // phases (necessary for multiphase effects like
                            // Rayleigh Taylor)
                            delta -= s * nij;
                        }
                        else
                        {
                            const float c = cohesion * pxgScWCohesionWgsl(d, cohesion1, cohesion2, invRadius);

                            const PxgVec3 relDelta_ij = xiDelta - xjDelta;

                            // TOFIX: assume xi4.w to be 1.0f. If scaling is
                            // necessary, a new scaling param should be added
                            // rather than using the inverse mass to scale.
                            delta -= nij * (s + c);

                            // Viscosity
                            const float viscosityScale =
                                1.0f - (1.0f / (1.0f + viscosity * pxgScWWgsl(d, spiky1, particleContactDistanceInv)));
                            delta -= viscosityScale * relDelta_ij;

                            // CFL project delta difference to normal direction
                            const float relDeltaProj = pxgDot(nij, relDelta_ij);
                            if (relDeltaProj < -cflRadius)
                                delta -= nij * (relDeltaProj + cflRadius) * 0.5f;

                            if (mat.surfaceTension > 0.0f)
                                delta = delta - (ni - pxgLoad3(pxgArenaLdFloat4(normals + q * 16u))) * scale;
                        }

                        weight += 1.0f;
                    }
                }
                else // if (d < solidRestDistance)
                {
                    const float2 force = pxgArenaLdFloat2(collisionForces + writeOffset * 8u);
                    float2 newForce;

                    const float w = xi4.w / (xi4.w + xj4.w);

                    const float e = (d - solidRestDistance);

                    const PxgVec3 xijD = xjDelta - xiDelta;

                    float adhesionClamp = 0.0f;

                    if (d < cohesionRadius)
                        adhesionClamp = max(0.0f, adhesion * pxgScOctWgsl(1.0f - e * invAura) * e);

                    const float mtd = clamp(min(e, max(-force.x, adhesionClamp)), -solidRestDistance, solidRestDistance);

                    newForce.x = force.x + mtd;
                    newForce.y = force.y;

                    if (newForce.x != 0.0f)
                    {
                        // position delta
                        const float deltaF = w * mtd;
                        delta -= nij * deltaF;

                        if (friction > 0.0f)
                        {
                            // measure relative displacement between particles this time-step
                            const PxgVec3 j = xiDelta - xjDelta;
                            const float jn = pxgDot(j, nij);

                            // tangential displacement this time-step
                            const PxgVec3 jt = j - jn * nij;
                            const float jtSq = pxgDot(jt, jt);

                            if (jtSq > 0.0f)
                            {
                                const float length = sqrt(jtSq);

                                const float maxForce = max(-newForce.x, 0.0f) * friction;
                                const float clampedForce = min(maxForce, length + newForce.y);
                                const float deltaForce = clampedForce - newForce.y;
                                {
                                    newForce.y += deltaForce;

                                    delta -= jt * deltaForce * w / length;
                                }
                            }
                        }

                        weight += 1.0f;
                    }
                    newForce.x = min(newForce.x, 0.0f);
                    pxgArenaStFloat2(collisionForces + writeOffset * 8u, newForce);
                }
            }
        }

        delta *= coefficient;

        pxgArenaStFloat4(deltas + p * 16u, float4(delta.x, delta.y, delta.z, weight));
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndParticleFirstLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint numContacts, uint blockOffsets, uint offsets)
{
    // numWarpsPerBlock can't be larger than 32
    const uint numWarpsPerBlock = PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA / PXG_WARP_SIZE;

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    // gridDim should be 64
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgScBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint particleIdLo = 0xFFFFFFFFu;
        uint particleIdHi = 0xFFFFFFFFu;
        if (workIndex < tNumContacts)
        {
            // PxgParticlePrimitiveContact: particleId @24 (lo) / @28 (hi)
            const uint contact = sortedContacts + workIndex * 32u;
            particleIdLo = pxgArenaU(contact + 24u);
            particleIdHi = pxgArenaU(contact + 28u);

            // Load particle id into shared memory so that we can look at the
            // neighbouring particle id without loading two per thread.
            pxgScSortedParticleIdLo[groupThreadId.x + 1u] = particleIdLo;
            pxgScSortedParticleIdHi[groupThreadId.x + 1u] = particleIdHi;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                // first thread in block must load neighbour particle
                const uint prevContact = sortedContacts + (workIndex - 1u) * 32u;
                pxgScSortedParticleIdLo[0] = pxgArenaU(prevContact + 24u);
                pxgScSortedParticleIdHi[0] = pxgArenaU(prevContact + 28u);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint isRangeStart = 0u;
        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleIdLo != pxgScSortedParticleIdLo[groupThreadId.x] ||
                particleIdHi != pxgScSortedParticleIdHi[groupThreadId.x])
                isRangeStart = 1u;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(isRangeStart != 0u);
        // Offset is the sum of all the preceding offsets. However, if I am not a
        // range start, then I remove 1 entry to ensure that I get the same
        // results as the preceding element.
        const int offset = int(countbits(mask & threadMask)) - (1 - int(isRangeStart));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgScWarpAccumulator[warpIndex] = countbits(mask);

        const uint prevBlockAccumulator = pxgScBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u)
        {
            uint running = 0u;
            for (uint w = 0u; w < numWarpsPerBlock; ++w)
            {
                const uint c = pxgScWarpAccumulator[w];
                pxgScWarpAccumulator[w] = running;
                running += c;
            }
            pxgScBlockAccumulator += running;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            // Now output both offsets...
            pxgArenaSetU(offsets + workIndex * 4u,
                uint(offset) + prevBlockAccumulator + pxgScWarpAccumulator[warpIndex]);
        }
    }

    if (groupThreadId.x == 0u)
        pxgArenaSetU(blockOffsets + groupId.x * 4u, pxgScBlockAccumulator);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndParticleSecondLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sortedContacts, uint numContacts, uint blockOffsets, uint offsets, uint totalNumPairs,
    uint rangeStart, uint rangeEnd)
{
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint idx = groupThreadId.x;

    uint val = 0u;
    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        val = pxgArenaU(blockOffsets + idx * 4u);

    const uint res = pxgWarpScanExclusiveAdd(val);

    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        pxgScBlockAccum[idx] = res;

    if (idx == (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u))
        pxgScTotalPairs = res + val;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA;

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgScBlockAccum[groupId.x];
    const uint startBoundaryElement = numIterationPerBlock * blockDimX;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint particleIdLo = 0xFFFFFFFFu;
        uint particleIdHi = 0xFFFFFFFFu;
        if (workIndex < tNumContacts)
        {
            const uint contact = sortedContacts + workIndex * 32u;
            particleIdLo = pxgArenaU(contact + 24u);
            particleIdHi = pxgArenaU(contact + 28u);

            pxgScSortedParticleIdLo[groupThreadId.x + 1u] = particleIdLo;
            pxgScSortedParticleIdHi[groupThreadId.x + 1u] = particleIdHi;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const uint prevContact = sortedContacts + (workIndex - 1u) * 32u;
                pxgScSortedParticleIdLo[0] = pxgArenaU(prevContact + 24u);
                pxgScSortedParticleIdHi[0] = pxgArenaU(prevContact + 28u);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleIdLo != pxgScSortedParticleIdLo[groupThreadId.x] ||
                particleIdHi != pxgScSortedParticleIdHi[groupThreadId.x])
            {
                const uint startOffset = pxgArenaU(offsets + workIndex * 4u) + blockAccum;
                pxgArenaSetU(rangeStart + startOffset * 4u, workIndex);

                if (workIndex > 0u)
                {
                    uint tBlockAccum = blockAccum;

                    // boundary element between blocks
                    if (workIndex % startBoundaryElement == 0u)
                        tBlockAccum = pxgScBlockAccum[groupId.x - 1u];

                    // using this thread to write to workIndex - 1's end range
                    const uint endOffset = pxgArenaU(offsets + (workIndex - 1u) * 4u) + tBlockAccum;
                    pxgArenaSetU(rangeEnd + endOffset * 4u, workIndex);
                }
            }

            if (workIndex == tNumContacts - 1u)
            {
                const uint endOffset = pxgArenaU(offsets + workIndex * 4u) + blockAccum;
                pxgArenaSetU(rangeEnd + endOffset * 4u, workIndex + 1u);
            }
        }

        // sParticleId (shared memory) is read and written in the same loop
        GroupMemoryBarrierWithGroupSync();
    }

    if (groupId.x == 0u && idx == 0u)
        pxgArenaSetU(totalNumPairs, pxgScTotalPairs);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndFEMFirstLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContactsInfo, uint numContacts, uint blockOffsets, uint offsets)
{
    // numWarpsPerBlock can't be larger than 32
    const uint numWarpsPerBlock = PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA / PXG_WARP_SIZE;

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    // gridDim should be 64
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
        pxgScBlockAccumulator = 0u;

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint particleIdLo = 0xFFFFFFFFu;
        uint particleIdHi = 0xFFFFFFFFu;
        if (workIndex < tNumContacts)
        {
            // PxgFemOtherContactInfo (16 B): pairInd0 @0 (lo) / @4 (hi)
            const uint info = sortedContactsInfo + workIndex * 16u;
            particleIdLo = pxgArenaU(info + 0u);
            particleIdHi = pxgArenaU(info + 4u);

            pxgScSortedParticleIdLo[groupThreadId.x + 1u] = particleIdLo;
            pxgScSortedParticleIdHi[groupThreadId.x + 1u] = particleIdHi;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const uint prevInfo = sortedContactsInfo + (workIndex - 1u) * 16u;
                pxgScSortedParticleIdLo[0] = pxgArenaU(prevInfo + 0u);
                pxgScSortedParticleIdHi[0] = pxgArenaU(prevInfo + 4u);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        uint isRangeStart = 0u;
        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleIdLo != pxgScSortedParticleIdLo[groupThreadId.x] ||
                particleIdHi != pxgScSortedParticleIdHi[groupThreadId.x])
                isRangeStart = 1u;
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;
        const uint mask = pxgBallot(isRangeStart != 0u);
        const int offset = int(countbits(mask & threadMask)) - (1 - int(isRangeStart));

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
            pxgScWarpAccumulator[warpIndex] = countbits(mask);

        const uint prevBlockAccumulator = pxgScBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u)
        {
            uint running = 0u;
            for (uint w = 0u; w < numWarpsPerBlock; ++w)
            {
                const uint c = pxgScWarpAccumulator[w];
                pxgScWarpAccumulator[w] = running;
                running += c;
            }
            pxgScBlockAccumulator += running;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
            pxgArenaSetU(offsets + workIndex * 4u,
                uint(offset) + prevBlockAccumulator + pxgScWarpAccumulator[warpIndex]);
    }

    if (groupThreadId.x == 0u)
        pxgArenaSetU(blockOffsets + groupId.x * 4u, pxgScBlockAccumulator);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void ps_findStartEndFEMSecondLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint sortedContactInfo, uint numContacts, uint blockOffsets, uint offsets, uint totalNumPairs,
    uint rangeStart, uint rangeEnd)
{
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint idx = groupThreadId.x;

    uint val = 0u;
    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        val = pxgArenaU(blockOffsets + idx * 4u);

    const uint res = pxgWarpScanExclusiveAdd(val);

    if (idx < PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA)
        pxgScBlockAccum[idx] = res;

    if (idx == (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u))
        pxgScTotalPairs = res + val;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA;

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA - 1u)) / PXG_SC_PS_GRIDDIM_ACCUMULATE_DELTA;

    GroupMemoryBarrierWithGroupSync();

    const uint blockAccum = pxgScBlockAccum[groupId.x];
    const uint startBoundaryElement = numIterationPerBlock * blockDimX;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_PS_BLOCKDIM_ACCUMULATE_DELTA + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint particleIdLo = 0xFFFFFFFFu;
        uint particleIdHi = 0xFFFFFFFFu;
        if (workIndex < tNumContacts)
        {
            const uint info = sortedContactInfo + workIndex * 16u;
            particleIdLo = pxgArenaU(info + 0u);
            particleIdHi = pxgArenaU(info + 4u);

            pxgScSortedParticleIdLo[groupThreadId.x + 1u] = particleIdLo;
            pxgScSortedParticleIdHi[groupThreadId.x + 1u] = particleIdHi;

            if (workIndex > 0u && groupThreadId.x == 0u)
            {
                const uint prevInfo = sortedContactInfo + (workIndex - 1u) * 16u;
                pxgScSortedParticleIdLo[0] = pxgArenaU(prevInfo + 0u);
                pxgScSortedParticleIdHi[0] = pxgArenaU(prevInfo + 4u);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (workIndex == 0u || particleIdLo != pxgScSortedParticleIdLo[groupThreadId.x] ||
                particleIdHi != pxgScSortedParticleIdHi[groupThreadId.x])
            {
                const uint startOffset = pxgArenaU(offsets + workIndex * 4u) + blockAccum;
                pxgArenaSetU(rangeStart + startOffset * 4u, workIndex);

                if (workIndex > 0u)
                {
                    uint tBlockAccum = blockAccum;

                    // boundary element between blocks
                    if (workIndex % startBoundaryElement == 0u)
                        tBlockAccum = pxgScBlockAccum[groupId.x - 1u];

                    // using this thread to write to workIndex - 1's end range
                    const uint endOffset = pxgArenaU(offsets + (workIndex - 1u) * 4u) + tBlockAccum;
                    pxgArenaSetU(rangeEnd + endOffset * 4u, workIndex);
                }
            }

            if (workIndex == tNumContacts - 1u)
            {
                const uint endOffset = pxgArenaU(offsets + workIndex * 4u) + blockAccum;
                pxgArenaSetU(rangeEnd + endOffset * 4u, workIndex + 1u);
            }
        }
    }

    if (groupId.x == 0u && idx == 0u)
        pxgArenaSetU(totalNumPairs, pxgScTotalPairs);
}

float pxgScQuartWgsl(float x) { return x * x * x * x; }

void pxgScSolvePCOutputDeltaVTGSWgsl(PxgVec3 normal, float error, PxgVec3 delta, PxgVec3 fric0, PxgVec3 fric1,
    float tanDelta0, float tanDelta1, float tanVel0, float tanVel1, float normalDelta, float normalVel,
    float velMultiplier, float vmF0, float vmF1, float frictionCoefficient, float restOffset, float adhesion,
    float adhesionRadiusScale, bool isVelocityIteration, float dt, inout float2 appliedForce, out float deltaF,
    out float deltaFr0, out float deltaFr1)
{
    const float projectionDt = isVelocityIteration ? 0.0f : dt;
    const float separation = (error - pxgDot(normal, delta) + normalDelta) + normalVel * projectionDt;
    float clampv = -appliedForce.x;

    if (adhesionRadiusScale > 0.0f && adhesion > 0.0f)
    {
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;
        if (separation < adhesionRadiusScale)
        {
            clampv = min(clampv,
                -max(0.0f, adhesion * pxgScQuartWgsl(1.0f - separation / adhesionRadius) *
                    max(0.0f, separation) * velMultiplier));
        }
    }

    deltaF = max(clampv, -separation * velMultiplier);
    appliedForce.x = max(0.0f, appliedForce.x + deltaF);

    const float maxFriction = abs(appliedForce.x) * frictionCoefficient;

    const float biasedF0 = -(pxgDot(fric0, delta) - tanDelta0);
    const float biasedF1 = -(pxgDot(fric1, delta) - tanDelta1);
    const float requiredF0Force = (biasedF0 + tanVel0 * projectionDt) * vmF0;
    const float requiredF1Force = (biasedF1 + tanVel1 * projectionDt) * vmF1;

    const float requiredForce = sqrt(requiredF0Force * requiredF0Force + requiredF1Force * requiredF1Force);
    const float recipRequiredForce = requiredForce >= 1e-16f ? 1.0f / requiredForce : 0.0f;

    const float ratio0 = requiredF0Force * recipRequiredForce;
    const float ratio1 = requiredF1Force * recipRequiredForce;

    // requiredForce is always positive!
    const float deltaFrv = min(requiredForce + appliedForce.y, maxFriction) - appliedForce.y;
    appliedForce.y += deltaFrv;

    deltaFr0 = deltaFrv * ratio0;
    deltaFr1 = deltaFrv * ratio1;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solveOneWayContactDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, float invDt, float dt, float biasCoefficient,
    uint isVelocityIteration)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    if (groupThreadIdx < numParticles)
    {
        const uint contacts = particleSystem.mOneWayContactInfos;
        const uint contactCounts = particleSystem.mOneWayContactCount;

        const uint phases = particleSystem.mSortedPhaseArray;
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = pxgArenaU(phases + groupThreadIdx * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;
        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        const uint appliedForces = particleSystem.mOneWayForces;
        const uint accumDeltaP = particleSystem.mAccumDeltaP;
        const uint deltaP = particleSystem.mSortedDeltaP;

        const uint contactCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE,
            pxgArenaU(contactCounts + groupThreadIdx * 4u));

        if (contactCount != 0u)
        {
            const float4 dp_ = pxgArenaLdFloat4(deltaP + groupThreadIdx * 16u);
            const PxgVec3 dp = pxgVec3(dp_.x, dp_.y, dp_.z);

            float denom = 0.0f;

            const float invMass = dp_.w;
            PxgVec3 thisDeltaP = pxgVec3(0.0f, 0.0f, 0.0f);
            for (uint c = 0u, offset = groupThreadIdx; c < contactCount; ++c, offset += numParticles)
            {
                const float4 normalPenW = pxgArenaLdFloat4(contacts + offset * 16u);
                float2 appliedForce = pxgArenaLdFloat2(appliedForces + offset * 8u);

                // normal is flipped to be the same as for constraints.
                const PxgVec3 normal = pxgVec3(-normalPenW.x, -normalPenW.y, -normalPenW.z);

                // Pick two tangent vectors to the normal
                PxgVec3 t0;
                PxgVec3 t1;
                pxgScComputeBasisVectors(normal, t0, t1);

                const float velMultiplier = 1.0f / invMass;

                float deltaF;
                float deltaFr0;
                float deltaFr1;
                pxgScSolvePCOutputDeltaVTGSWgsl(normal, normalPenW.w, dp, t0, t1,
                    0.0f, 0.0f, // all of these are 0.0 because the PxRigidStatic does not move
                    0.0f, 0.0f, 0.0f, 0.0f, velMultiplier, velMultiplier,
                    velMultiplier, // same for all of these because for static only particle mass is taken into account
                    frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, isVelocityIteration != 0u, dt,
                    appliedForce, deltaF, deltaFr0, deltaFr1);

                const PxgVec3 deltaLinVel =
                    (-(normal * deltaF) + t0 * deltaFr0 + t1 * deltaFr1) * invMass * biasCoefficient;

                const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

                thisDeltaP += deltaLinVel;

                denom += scale;
                pxgArenaStFloat2(appliedForces + offset * 8u, appliedForce);
            }

            if (denom != 0.0f)
                thisDeltaP *= 1.0f / denom;

            float4 delta = pxgArenaLdFloat4(accumDeltaP + groupThreadIdx * 16u);
            delta.x += thisDeltaP.x;
            delta.y += thisDeltaP.y;
            delta.z += thisDeltaP.z;
            pxgArenaStFloat4(accumDeltaP + groupThreadIdx * 16u, delta);
        }
    }
}

void pxgScCalculateDensityAndPotentialWgsl(uint particleSystems, uint activeParticleSystems,
    bool shouldComputePotentials, uint groupIdxY, uint3 groupThreadId, uint3 groupId, uint blockDimX)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupIdxY * 4u);

    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const bool hasDiffuseParticles =
        (particleSystem.mCommonData.mMaxDiffuseParticles > 0u) && shouldComputePotentials;

    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint sortedNewVelocities = particleSystem.mSortedVelocities;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint phases = particleSystem.mSortedPhaseArray;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    const uint densities = particleSystem.mDensity;
    const uint staticDensities = particleSystem.mStaticDensity;
    const uint normals = particleSystem.mSurfaceNormal;
    const uint potentials = particleSystem.mDiffusePotentials;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = pxgArenaU(phases + p * 4u);

        if (!pxgScGetFluidWgsl(phase))
            return;

        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const PxgPBDParticleMaterialDerivedWgsl derivedMaterial =
            pxgArenaLdPBDMaterialDerivedWgsl(particleSystem.mDerivedPBDMaterialData + group * 16u);

        const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
        const PxgVec3 xi = pxgLoad3(xi4);
        const PxgVec3 vi = pxgLoad3(pxgArenaLdFloat4(sortedNewVelocities + p * 16u));

        float rho = 0.0f;
        if (data.mRestDensityBoundary > 0.0)
            rho = asfloat(pxgArenaU(staticDensities + p * 4u));

        PxgVec3 n = pxgVec3(0.0f, 0.0f, 0.0f);

        float weight = 0.0f;
        float div = 0.0f;

        const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

        const float cellSizeSq = particleSystem.mCommonData.mParticleContactDistanceSq;

        // apply position updates
        uint nextQ = 0u;
        PxgVec3 xjNext = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 vjNext = pxgVec3(0.0f, 0.0f, 0.0f);

        uint offset = p;

        if (contactCount > 0u)
        {
            xjNext = pxgLoad3(pxgArenaLdFloat4(
                sortedNewPositions + pxgArenaU(collisionIndex + offset * 4u) * 16u));
            offset += numParticles;
            if (hasDiffuseParticles)
                vjNext = pxgLoad3(pxgArenaLdFloat4(
                    sortedNewVelocities + pxgArenaU(collisionIndex + offset * 4u) * 16u));
        }
        if (contactCount > 1u)
        {
            nextQ = pxgArenaU(collisionIndex + offset * 4u);
            offset += numParticles;
        }

        // apply position updates
        for (uint i = 0; i < contactCount; ++i, offset += numParticles)
        {
            const PxgVec3 xj = xjNext;
            const PxgVec3 vj = vjNext;
            if ((i + 1u) < contactCount)
            {
                xjNext = pxgLoad3(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));

                if (hasDiffuseParticles)
                    vjNext = pxgLoad3(pxgArenaLdFloat4(sortedNewVelocities + nextQ * 16u));

                if ((i + 2u) < contactCount)
                    nextQ = pxgArenaU(collisionIndex + offset * 4u);
            }
            const PxgVec3 xij = xi - xj;

            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq < cellSizeSq)
            {
                const float rd = rsqrt(dSq);
                const float d = 1.0f / rd;

                const float mass = 1.0f;

                rho += mass * pxgScWWgsl(d, data.mSpiky1, particleSystem.mCommonData.mParticleContactDistanceInv);
                weight += mass;

                if ((derivedMaterial.surfaceTensionDerived > 0.0f || hasDiffuseParticles) && d > 0.0f)
                {
                    const PxgVec3 dw = pxgScDWdxWgsl(d, data.mSpiky2,
                                            particleSystem.mCommonData.mParticleContactDistanceInv) *
                        xij * rd;
                    n += dw;

                    if (hasDiffuseParticles)
                    {
                        const PxgVec3 vij = vj - vi;

                        // divergence of velocity field
                        div += pxgDot(vij, dw);
                    }
                }
            }
        }

        // density constraint C = rho - rho_zero
        // tiny amount of negative rest density allowed. This helps to
        // stabilize the fluid
        float c = max(rho - data.mRestDensity, -data.mRestDensity * 0.005f);

        // scale constraint by pre-computed factor
        c *= data.mLambdaScale;

        pxgArenaSetF(densities + p * 4u, c);

        // surface normals
        if (derivedMaterial.surfaceTensionDerived > 0.0f)
        {
            n *= derivedMaterial.surfaceTensionDerived;

            pxgArenaStFloat4(normals + p * 16u, float4(n.x, n.y, n.z, weight));
        }

        if (hasDiffuseParticles)
        {
            if (xi4.w > 0.0f && rho > 0.0f)
                div /= (xi4.w * rho);

            pxgArenaStFloat2(potentials + p * 8u, float2(div, max(1.0f - 2.0f * rho, 0.0f)));
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_calculateDensityAndPotentialLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint shouldComputePotentials)
{
    pxgScCalculateDensityAndPotentialWgsl(particleSystems, activeParticleSystems,
        shouldComputePotentials != 0u, groupId.y, groupThreadId, groupId, blockDimX);
}

void pxgScSolvePCOutputDeltaVWgsl(PxgVec3 normal, float error, PxgVec3 delta, PxgVec3 fric0, PxgVec3 fric1,
    float tanVel0, float tanVel1, float normalVel, float velMultiplier, float vmF0, float vmF1,
    float frictionCoefficient, float restOffset, float adhesion, float adhesionRadiusScale, float dt,
    inout float2 appliedForce, out float deltaF, out float deltaFr0, out float deltaFr1)
{
    const float separation = (error - pxgDot(normal, delta));
    float clampv = -appliedForce.x;

    if (adhesionRadiusScale > 0.0f && adhesion > 0.0f)
    {
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;
        if (separation < adhesionRadiusScale)
        {
            clampv = min(clampv,
                -max(0.0f, adhesion * pxgScQuartWgsl(1.0f - separation / adhesionRadius) *
                    max(0.0f, separation) * velMultiplier));
        }
    }

    deltaF = max(clampv, (-separation - normalVel * dt) * velMultiplier);
    appliedForce.x = max(0.0f, deltaF + appliedForce.x);

    const float friction = appliedForce.x * frictionCoefficient;

    const float biasedF0 = -(pxgDot(fric0, delta));
    const float biasedF1 = -(pxgDot(fric1, delta));
    const float requiredF0Force = (biasedF0 + tanVel0 * dt) * vmF0;
    const float requiredF1Force = (biasedF1 + tanVel1 * dt) * vmF1;

    const float requiredForce = sqrt(requiredF0Force * requiredF0Force + requiredF1Force * requiredF1Force);
    const float recipRequiredForce = requiredForce >= 1e-16f ? 1.0f / requiredForce : 0.0f;

    const float ratio0 = requiredF0Force * recipRequiredForce;
    const float ratio1 = requiredF1Force * recipRequiredForce;

    // requiredForce is always positive!
    const float deltaFrv = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
    appliedForce.y += deltaFrv;

    deltaFr0 = deltaFrv * ratio0;
    deltaFr1 = deltaFrv * ratio1;
}

// PxgParticlePrimitiveConstraintBlock: 5 x float4[32] then two u64[32]
// (rigidId @2560, particleId @2816; 8 B per lane).
static const uint PXG_SC_PPC_BLOCK_STRIDE = 3072u;

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint primitiveConstraints, uint numContacts, uint prePrepDesc,
    uint solverCoreDesc, uint sharedDesc, uint deltaPos, uint appliedForces, float dt, float relaxationCoefficient,
    uint isVelocityIteration, uint artiCoreDesc)
{
    // solverCoreDesc: outSolverVelocity @0, outArtiVelocity @40,
    // numSolverBodies @268, accumulatedBodyDeltaVOffset @276.
    const uint solverBodyDeltaVel = pxgArenaU(sharedDesc + 160u) + pxgArenaU(solverCoreDesc + 276u) * 16u;
    const uint initialVel = pxgArenaU(solverCoreDesc + 0u);

    const uint artiLinkVelocities = pxgArenaU(solverCoreDesc + 40u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);
    const uint nbArticulations = pxgArenaU(artiCoreDesc + 44u);
    const uint artiOffset = maxLinks * nbArticulations;

    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const uint tIdx = workIndex & 31u;

        float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

        const uint cblock = primitiveConstraints + (workIndex / 32u) * PXG_SC_PPC_BLOCK_STRIDE;
        const uint tParticleIdLo = pxgArenaU(cblock + 2816u + tIdx * 8u);
        const uint particleSystemId = pxgArenaU(cblock + 2816u + tIdx * 8u + 4u);
        const uint particleId = tParticleIdLo;

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + particleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const uint sortedDeltaP_invMassW = particleSystem.mSortedDeltaP;
        const uint phases = particleSystem.mSortedPhaseArray;
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = pxgArenaU(phases + particleId * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);

        const float frictionCoefficient = mat.friction;

        const float4 deltaP_invMassW = pxgArenaLdFloat4(sortedDeltaP_invMassW + particleId * 16u);
        const float invMass1 = deltaP_invMassW.w;

        // If the particle has infinite mass, the particle need not respond to the collision
        if (invMass1 == 0.0f)
            continue;

        const PxgVec3 delta = pxgVec3(deltaP_invMassW.x, deltaP_invMassW.y, deltaP_invMassW.z);

        const uint tRigidLo = pxgArenaU(cblock + 2560u + tIdx * 8u);
        const uint tRigidHi = pxgArenaU(cblock + 2560u + tIdx * 8u + 4u);
        // PxNodeIndex: mID = low word, mLinkID = high word.
        const bool isStaticBody = tRigidLo == 0xFFFFFFFFu;
        const bool isArticulation = (tRigidHi & 1u) != 0u;

        uint solverBodyIndex = 0u;
        if (!isStaticBody)
            solverBodyIndex = pxgArenaU(pxgArenaU(prePrepDesc + 272u) + tRigidLo * 4u);

        float4 linearVelocity;
        float4 angularVelocity;

        if (isArticulation)
        {
            const uint index = solverBodyIndex * maxLinks;
            const uint vels = artiLinkVelocities + index * 16u;
            const uint linkID = tRigidHi >> 1u;

            linearVelocity = pxgArenaLdFloat4(vels + linkID * 16u);
            angularVelocity = pxgArenaLdFloat4(vels + (linkID + artiOffset) * 16u);
        }
        else
        {
            linearVelocity = pxgArenaLdFloat4(initialVel + solverBodyIndex * 16u) +
                pxgArenaLdFloat4(solverBodyDeltaVel + solverBodyIndex * 16u);
            angularVelocity = pxgArenaLdFloat4(initialVel + (solverBodyIndex + numSolverBodies) * 16u) +
                pxgArenaLdFloat4(solverBodyDeltaVel + (solverBodyIndex + numSolverBodies) * 16u);
        }

        const float4 raXn_velMultiplierW = pxgArenaLdFloat4(cblock + 0u + tIdx * 16u);
        const float4 normal_errorW = pxgArenaLdFloat4(cblock + 512u + tIdx * 16u);
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(cblock + 1024u + tIdx * 16u);
        const float4 raXnF0_velMultiplierW = pxgArenaLdFloat4(cblock + 1536u + tIdx * 16u);
        const float4 raXnF1_velMultiplierW = pxgArenaLdFloat4(cblock + 2048u + tIdx * 16u);

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        const PxgVec3 linVel0 = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        const PxgVec3 angVel0 = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(linVel0, normal) + pxgDot(angVel0, raXn);
        const float tanVel0 = pxgDot(linVel0, fric0) + pxgDot(angVel0, raXnF0);
        const float tanVel1 = pxgDot(linVel0, fric1) + pxgDot(angVel0, raXnF1);

        const float relaxation = relaxationCoefficient;

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVWgsl(normal, error, delta, fric0, fric1, tanVel0, tanVel1, normalVel,
            velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, dt,
            appliedForce, deltaF, deltaFr0, deltaFr1);

        const PxgVec3 deltaLinVel =
            (-(normal * deltaF) + fric0 * deltaFr0 + fric1 * deltaFr1) * invMass1 * relaxation;
        const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

        pxgArenaStFloat4(deltaPos + workIndex * 16u, float4(deltaLinVel.x, deltaLinVel.y, deltaLinVel.z, scale));
        pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputRigidDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint primitiveConstraints, uint numContacts, uint prePrepDesc,
    uint solverCoreDesc, uint sharedDesc, uint deltaVel, uint appliedForces, float dt, float relaxationCoefficient,
    uint isVelocityIteration, uint artiCoreDesc)
{
    const uint solverBodyDeltaVel = pxgArenaU(sharedDesc + 160u) + pxgArenaU(solverCoreDesc + 276u) * 16u;
    const uint initialVel = pxgArenaU(solverCoreDesc + 0u);

    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const uint artiLinkVelocities = pxgArenaU(solverCoreDesc + 40u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);
    const uint nbArticulations = pxgArenaU(artiCoreDesc + 44u);
    const uint artiOffset = maxLinks * nbArticulations;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const uint cblock = primitiveConstraints + (workIndex / 32u) * PXG_SC_PPC_BLOCK_STRIDE;
        const uint tIdx = workIndex & 31u;

        const uint tRigidLo = pxgArenaU(cblock + 2560u + tIdx * 8u);
        const uint tRigidHi = pxgArenaU(cblock + 2560u + tIdx * 8u + 4u);

        if (tRigidLo == 0xFFFFFFFFu)
            continue;

        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(cblock + 1024u + tIdx * 16u);
        if (fricTan0_invMass0.w == 0.0f)
        {
            pxgArenaStFloat4(deltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat4(deltaVel + (workIndex + tNumContacts) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat2(appliedForces + workIndex * 8u, float2(0.0f, 0.0f));
            continue;
        }

        const uint tParticleLo = pxgArenaU(cblock + 2816u + tIdx * 8u);
        const uint particleSystemId = pxgArenaU(cblock + 2816u + tIdx * 8u + 4u);
        const uint particleId = tParticleLo;

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + particleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const uint sortedDeltaP_invMassW = particleSystem.mSortedDeltaP;
        const uint phases = particleSystem.mSortedPhaseArray;
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = pxgArenaU(phases + particleId * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 delta4 = pxgArenaLdFloat4(sortedDeltaP_invMassW + particleId * 16u);
        const PxgVec3 delta = pxgLoad3(delta4);

        float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

        const uint solverBodyIndex = pxgArenaU(pxgArenaU(prePrepDesc + 272u) + tRigidLo * 4u);

        float4 linearVelocity;
        float4 angularVelocity;

        if ((tRigidHi & 1u) != 0u)
        {
            const uint index = solverBodyIndex * maxLinks;
            const uint vels = artiLinkVelocities + index * 16u;

            const uint linkID = tRigidHi >> 1u;

            linearVelocity = pxgArenaLdFloat4(vels + linkID * 16u);
            angularVelocity = pxgArenaLdFloat4(vels + (linkID + artiOffset) * 16u);
        }
        else
        {
            linearVelocity = pxgArenaLdFloat4(initialVel + solverBodyIndex * 16u) +
                pxgArenaLdFloat4(solverBodyDeltaVel + solverBodyIndex * 16u);
            angularVelocity = pxgArenaLdFloat4(initialVel + (solverBodyIndex + numSolverBodies) * 16u) +
                pxgArenaLdFloat4(solverBodyDeltaVel + (solverBodyIndex + numSolverBodies) * 16u);
        }

        const float4 raXn_velMultiplierW = pxgArenaLdFloat4(cblock + 0u + tIdx * 16u);
        const float4 normal_errorW = pxgArenaLdFloat4(cblock + 512u + tIdx * 16u);

        const float4 raXnF0_velMultiplierW = pxgArenaLdFloat4(cblock + 1536u + tIdx * 16u);
        const float4 raXnF1_velMultiplierW = pxgArenaLdFloat4(cblock + 2048u + tIdx * 16u);

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;
        const float invMass0 = fricTan0_invMass0.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        const PxgVec3 linVel0 = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        const PxgVec3 angVel0 = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(linVel0, normal) + pxgDot(angVel0, raXn);
        const float tanVel0 = pxgDot(linVel0, fric0) + pxgDot(angVel0, raXnF0);
        const float tanVel1 = pxgDot(linVel0, fric1) + pxgDot(angVel0, raXnF1);

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVWgsl(normal, error, delta, fric0, fric1, tanVel0, tanVel1, normalVel,
            velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion, adhesionRadiusScale, dt,
            appliedForce, deltaF, deltaFr0, deltaFr1);

        const float relaxation = relaxationCoefficient / dt;

        float count = 0.0f;
        PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);

        // if rigid is kinematic or static, deltaVel must remain zero
        if ((deltaF != 0.0f || deltaFr0 != 0.0f || deltaFr1 != 0.0f) && invMass0 > 0.0f)
        {
            deltaAngVel0 = (raXn * deltaF - raXnF0 * deltaFr0 - raXnF1 * deltaFr1) * relaxation;
            deltaLinVel0 = ((normal * deltaF) - fric0 * deltaFr0 - fric1 * deltaFr1) * invMass0 * relaxation;

            count = max(invMass0 / max(invMass0, delta4.w), 0.01f);
        }

        pxgArenaStFloat4(deltaVel + workIndex * 16u, float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count));
        pxgArenaStFloat4(deltaVel + (workIndex + tNumContacts) * 16u,
            float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f));
        pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
    }
}

struct PxgVelocityPackTGSWgsl
{
    PxgVec3 linVel;
    PxgVec3 angVel;
    PxgVec3 linDelta;
    PxgVec3 angDelta;
};

void pxgScReadVelocitiesTGSWgsl(uint preDesc, uint solverCoreDesc, uint artiCoreDesc, uint sharedDesc,
    uint numSolverBodies, uint rigidLo, uint rigidHi, out PxgVelocityPackTGSWgsl result)
{
    const uint solverBodyIndices = pxgArenaU(preDesc + 272u);
    const uint artiLinkVelocities = pxgArenaU(solverCoreDesc + 40u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);
    const uint nbArticulations = pxgArenaU(artiCoreDesc + 44u);
    const uint artiOffset = maxLinks * nbArticulations;
    const uint solverBodyDeltaVel = pxgArenaU(sharedDesc + 160u) + pxgArenaU(solverCoreDesc + 276u) * 16u;

    const bool isStatic = rigidLo == 0xFFFFFFFFu;
    const uint solverBodyIdx = isStatic ? 0u : pxgArenaU(solverBodyIndices + rigidLo * 4u);

    if ((rigidHi & 1u) != 0u)
    {
        const uint index = solverBodyIdx * maxLinks;
        const uint vels = artiLinkVelocities + index * 16u;
        const uint linkID = rigidHi >> 1u;

        const float4 linearVelocity = pxgArenaLdFloat4(vels + linkID * 16u);
        const float4 angularVelocity = pxgArenaLdFloat4(vels + (linkID + artiOffset) * 16u);
        const float4 linDelta = pxgArenaLdFloat4(vels + (linkID + artiOffset + artiOffset) * 16u);
        const float4 angDelta = pxgArenaLdFloat4(vels + (linkID + artiOffset + artiOffset + artiOffset) * 16u);

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = pxgArenaLdFloat4(solverBodyDeltaVel + solverBodyIdx * 16u);
        const float4 vel1 = pxgArenaLdFloat4(solverBodyDeltaVel + (solverBodyIdx + numSolverBodies) * 16u);
        const float4 vel2 = pxgArenaLdFloat4(
            solverBodyDeltaVel + (solverBodyIdx + numSolverBodies + numSolverBodies) * 16u);

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputParticleDeltaVTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint primitiveConstraints, uint numContacts, uint prePrepDesc,
    uint solverCoreDesc, uint sharedDesc, uint deltaPos, uint appliedForces, float dt, float relaxationCoefficient,
    uint isVelocityIteration, uint artiCoreDesc)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const uint tIdx = workIndex & 31u;

        float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

        const uint cblock = primitiveConstraints + (workIndex / 32u) * PXG_SC_PPC_BLOCK_STRIDE;
        const uint particleSystemId = pxgArenaU(cblock + 2816u + tIdx * 8u + 4u);
        const uint particleId = pxgArenaU(cblock + 2816u + tIdx * 8u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + particleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const uint sortedDeltaP_invMassW = particleSystem.mSortedDeltaP;
        const uint phases = particleSystem.mSortedPhaseArray;
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = pxgArenaU(phases + particleId * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 deltaP_invMassW = pxgArenaLdFloat4(sortedDeltaP_invMassW + particleId * 16u);
        const float invMass1 = deltaP_invMassW.w;

        // If the particle has infinite mass, the particle need not respond to the collision
        if (invMass1 == 0.0f)
            continue;

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        const PxgVec3 delta = pxgVec3(deltaP_invMassW.x, deltaP_invMassW.y, deltaP_invMassW.z);

        const uint tRigidLo = pxgArenaU(cblock + 2560u + tIdx * 8u);
        const uint tRigidHi = pxgArenaU(cblock + 2560u + tIdx * 8u + 4u);

        PxgVelocityPackTGSWgsl vel0;
        pxgScReadVelocitiesTGSWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies,
            tRigidLo, tRigidHi, vel0);

        const float4 raXn_velMultiplierW = pxgArenaLdFloat4(cblock + 0u + tIdx * 16u);
        const float4 normal_errorW = pxgArenaLdFloat4(cblock + 512u + tIdx * 16u);
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(cblock + 1024u + tIdx * 16u);
        const float4 raXnF0_velMultiplierW = pxgArenaLdFloat4(cblock + 1536u + tIdx * 16u);
        const float4 raXnF1_velMultiplierW = pxgArenaLdFloat4(cblock + 2048u + tIdx * 16u);

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(vel0.linVel, normal) + pxgDot(vel0.angVel, raXn);
        const float normalDelta = pxgDot(vel0.linDelta, normal) + pxgDot(vel0.angDelta, raXn);

        const float tanVel0 = pxgDot(vel0.linVel, fric0) + pxgDot(vel0.angVel, raXnF0);
        const float tanDelta0 = pxgDot(vel0.linDelta, fric0) + pxgDot(vel0.angDelta, raXnF0);

        const float tanVel1 = pxgDot(vel0.linVel, fric1) + pxgDot(vel0.angVel, raXnF1);
        const float tanDelta1 = pxgDot(vel0.linDelta, fric1) + pxgDot(vel0.angDelta, raXnF1);

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVTGSWgsl(normal, error, delta, fric0, fric1, tanDelta0, tanDelta1, tanVel0,
            tanVel1, normalDelta, normalVel, velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion,
            adhesionRadiusScale, isVelocityIteration != 0u, dt, appliedForce, deltaF, deltaFr0, deltaFr1);

        const PxgVec3 deltaLinVel =
            (-(normal * deltaF) + fric0 * deltaFr0 + fric1 * deltaFr1) * invMass1 * relaxationCoefficient;
        const float scale = deltaF != 0.0f ? 1.0f : 0.0f;

        pxgArenaStFloat4(deltaPos + workIndex * 16u, float4(deltaLinVel.x, deltaLinVel.y, deltaLinVel.z, scale));
        pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_solvePCOutputRigidDeltaVTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint primitiveConstraints, uint numContacts, uint prePrepDesc,
    uint solverCoreDesc, uint sharedDesc, uint deltaVel, uint appliedForces, float dt, float relaxationCoefficient,
    uint isVelocityIteration, uint artiCoreDesc)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const uint cblock = primitiveConstraints + (workIndex / 32u) * PXG_SC_PPC_BLOCK_STRIDE;
        const uint tIdx = workIndex & 31u;

        const uint tRigidLo = pxgArenaU(cblock + 2560u + tIdx * 8u);
        const uint tRigidHi = pxgArenaU(cblock + 2560u + tIdx * 8u + 4u);

        if (tRigidLo == 0xFFFFFFFFu)
            continue;

        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(cblock + 1024u + tIdx * 16u);
        if (fricTan0_invMass0.w == 0.0f)
        {
            pxgArenaStFloat4(deltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat4(deltaVel + (workIndex + tNumContacts) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat2(appliedForces + workIndex * 8u, float2(0.0f, 0.0f));
            continue;
        }

        const uint particleSystemId = pxgArenaU(cblock + 2816u + tIdx * 8u + 4u);
        const uint particleId = pxgArenaU(cblock + 2816u + tIdx * 8u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + particleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const uint sortedDeltaP_invMassW = particleSystem.mSortedDeltaP;
        const uint phases = particleSystem.mSortedPhaseArray;
        const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

        const uint phase = pxgArenaU(phases + particleId * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(
            particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);
        const float frictionCoefficient = mat.friction;

        const float4 delta4 = pxgArenaLdFloat4(sortedDeltaP_invMassW + particleId * 16u);
        const PxgVec3 delta = pxgLoad3(delta4);

        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = particleSystem.mData.mRestOffset;

        float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

        PxgVelocityPackTGSWgsl vel0;
        pxgScReadVelocitiesTGSWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies,
            tRigidLo, tRigidHi, vel0);

        const float4 raXn_velMultiplierW = pxgArenaLdFloat4(cblock + 0u + tIdx * 16u);
        const float4 normal_errorW = pxgArenaLdFloat4(cblock + 512u + tIdx * 16u);

        const float4 raXnF0_velMultiplierW = pxgArenaLdFloat4(cblock + 1536u + tIdx * 16u);
        const float4 raXnF1_velMultiplierW = pxgArenaLdFloat4(cblock + 2048u + tIdx * 16u);

        const PxgVec3 normal = pxgVec3(normal_errorW.x, normal_errorW.y, normal_errorW.z);
        const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
        const PxgVec3 fric1 = pxgCross(normal, fric0);
        const float error = normal_errorW.w;
        const PxgVec3 raXn = pxgVec3(raXn_velMultiplierW.x, raXn_velMultiplierW.y, raXn_velMultiplierW.z);
        const float velMultiplier = raXn_velMultiplierW.w;
        const float invMass0 = fricTan0_invMass0.w;

        const PxgVec3 raXnF0 = pxgVec3(raXnF0_velMultiplierW.x, raXnF0_velMultiplierW.y, raXnF0_velMultiplierW.z);
        const float vmF0 = raXnF0_velMultiplierW.w;

        const PxgVec3 raXnF1 = pxgVec3(raXnF1_velMultiplierW.x, raXnF1_velMultiplierW.y, raXnF1_velMultiplierW.z);
        const float vmF1 = raXnF1_velMultiplierW.w;

        // Compute the normal velocity of the constraint.
        const float normalVel = pxgDot(vel0.linVel, normal) + pxgDot(vel0.angVel, raXn);
        const float normalDelta = pxgDot(vel0.linDelta, normal) + pxgDot(vel0.angDelta, raXn);

        const float tanVel0 = pxgDot(vel0.linVel, fric0) + pxgDot(vel0.angVel, raXnF0);
        const float tanDelta0 = pxgDot(vel0.linDelta, fric0) + pxgDot(vel0.angDelta, raXnF0);

        const float tanVel1 = pxgDot(vel0.linVel, fric1) + pxgDot(vel0.angVel, raXnF1);
        const float tanDelta1 = pxgDot(vel0.linDelta, fric1) + pxgDot(vel0.angDelta, raXnF1);

        float deltaF;
        float deltaFr0;
        float deltaFr1;
        pxgScSolvePCOutputDeltaVTGSWgsl(normal, error, delta, fric0, fric1, tanDelta0, tanDelta1, tanVel0,
            tanVel1, normalDelta, normalVel, velMultiplier, vmF0, vmF1, frictionCoefficient, restOffset, adhesion,
            adhesionRadiusScale, isVelocityIteration != 0u, dt, appliedForce, deltaF, deltaFr0, deltaFr1);

        float count = 0.0f;
        PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);

        const float relaxation = relaxationCoefficient / dt;

        // if rigid is kinematic or static, deltaVel must remain zero
        if ((deltaF != 0.0f || deltaFr0 != 0.0f || deltaFr1 != 0.0f) && invMass0 > 0.0f)
        {
            deltaAngVel0 = (raXn * deltaF - raXnF0 * deltaFr0 - raXnF1 * deltaFr1) * relaxation;
            deltaLinVel0 = ((normal * deltaF) - fric0 * deltaFr0 - fric1 * deltaFr1) * invMass0 * relaxation;
            count = max(invMass0 / max(invMass0, delta4.w), 0.01f);
        }

        pxgArenaStFloat4(deltaVel + workIndex * 16u, float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count));
        pxgArenaStFloat4(deltaVel + (workIndex + tNumContacts) * 16u,
            float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f));
        pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
    }
}

uint pxgScCollideCellWgsl(uint particleIndex0, uint startIndex, uint endIndex, uint maxNeighborhood,
    float contactDistanceSq, float filterDistanceSq, PxgVec3 p0, uint sortedPose, uint restPositions,
    PxgParticleSystemWgsl sParticleSystem, uint stride, uint currentCount, uint collisionIndex, uint phase,
    uint sortedPhases, PxgVec3 restP, bool selfCollideFilter, uint particleIndices, uint collisionForces,
    uint threadIdx, inout bool hasSolidNeighbor)
{
    uint numCollidedParticles = currentCount;

    if (startIndex != PXG_SC_EMPTY_CELL) // cell is not empty
    {
        uint index = currentCount * stride;

        const bool selfCollide = pxgScGetSelfCollideWgsl(phase);

        uint nextPhase = pxgArenaU(sortedPhases + startIndex * 4u);
        float4 nextPos = pxgArenaLdFloat4(sortedPose + startIndex * 16u);
        uint nextRestIndex = 0u;
        if (selfCollideFilter)
            nextRestIndex = pxgArenaU(particleIndices + startIndex * 4u);

        for (uint particleIndex1 = startIndex;
             particleIndex1 < endIndex && numCollidedParticles < maxNeighborhood; particleIndex1++)
        {
            const uint phase2 = nextPhase;
            const float4 pos2 = nextPos;
            const uint particleId = nextRestIndex;

            if ((particleIndex1 + 1u) < endIndex)
            {
                nextPhase = pxgArenaU(sortedPhases + (particleIndex1 + 1u) * 4u);
                nextPos = pxgArenaLdFloat4(sortedPose + (particleIndex1 + 1u) * 16u);
                if (selfCollideFilter)
                    nextRestIndex = pxgArenaU(particleIndices + (particleIndex1 + 1u) * 4u);
            }

            if (particleIndex1 != particleIndex0) // check not colliding with self
            {
                const bool sameGroup = pxgScGetGroupWgsl(phase) == pxgScGetGroupWgsl(phase2);

                if (selfCollide || !sameGroup)
                {
                    const PxgVec3 p1 = pxgVec3(pos2.x, pos2.y, pos2.z);

                    // collide two spheres
                    const PxgVec3 delta = p0 - p1;

                    const float distanceSq = pxgDot(delta, delta);

                    if (distanceSq <= contactDistanceSq)
                    {
                        if (selfCollideFilter && sameGroup)
                        {
                            const PxgVec3 restq = pxgLoad3(pxgArenaLdFloat4(restPositions + particleId * 16u));
                            const PxgVec3 diff = restq - restP;
                            if (pxgMagnitudeSquared(diff) <= filterDistanceSq)
                                continue;
                        }

                        if (!pxgScGetFluidWgsl(phase2))
                            hasSolidNeighbor = true;

                        if (numCollidedParticles < PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS)
                            pxgScSelfCollideCache[numCollidedParticles * 64u + threadIdx] = particleIndex1;
                        else
                            pxgArenaSetU(collisionIndex + index * 4u, particleIndex1);
                        index += stride;
                        numCollidedParticles++;
                    }
                }
            }
        }
    }

    return numCollidedParticles;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void ps_selfCollisionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id)
{
    const PxgParticleSystemWgsl sParticleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint globalThreadIndex = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = sParticleSystem.mCommonData.mNumParticles;
    uint totalCollidedParticles = 0u;
    bool hasSolidContact = false;

    const uint collisionForces = sParticleSystem.mDensityCollisionImpulses + globalThreadIndex * 8u;
    const uint collisionIndices = sParticleSystem.mCollisionIndex + globalThreadIndex * 4u;

    if (globalThreadIndex < numParticles)
    {
        const float cellWidth = sParticleSystem.mCommonData.mGridCellWidth;
        const float cellWidthSq = cellWidth * cellWidth;

        const uint sortedPose = sParticleSystem.mSortedPositions_InvMass;
        const uint sortedPhase = sParticleSystem.mSortedPhaseArray;
        const uint restPose = sParticleSystem.mRestArray;
        const uint gridParticleIndex = sParticleSystem.mSortedToUnsortedMapping;
        const uint particleSelfCollisionCounts = sParticleSystem.mParticleSelfCollisionCount;

        const uint phase = pxgArenaU(sortedPhase + globalThreadIndex * 4u);
        hasSolidContact = !pxgScGetFluidWgsl(phase);

        const float4 pos = pxgArenaLdFloat4(sortedPose + globalThreadIndex * 16u);
        const PxgVec3 p0 = pxgVec3(pos.x, pos.y, pos.z);

        const int3 gridPos = pxgCalcGridPos(pos, cellWidth);

        const bool selfCollideFilter = pxgScGetSelfCollideFilterWgsl(phase);

        PxgVec3 restp = pxgVec3(0.0f, 0.0f, 0.0f);
        if (selfCollideFilter)
            restp = pxgLoad3(pxgArenaLdFloat4(
                restPose + pxgArenaU(gridParticleIndex + globalThreadIndex * 4u) * 16u));

        const uint cellStart = sParticleSystem.mCellStart;
        const uint cellEnd = sParticleSystem.mCellEnd;

        const float filterDistanceSq =
            (2.01f * 2.01f) * sParticleSystem.mData.mSolidRestOffset * sParticleSystem.mData.mSolidRestOffset;
        const uint maxNeighborhood = sParticleSystem.mCommonData.mMaxNeighborhood;

        const uint3 gridSize = uint3(sParticleSystem.mCommonData.mGridSizeX,
            sParticleSystem.mCommonData.mGridSizeY, sParticleSystem.mCommonData.mGridSizeZ);

        for (int z = -1; z <= 1; z++)
        {
            for (int y = -1; y <= 1; y++)
            {
                for (int x = -1; x <= 1; x++)
                {
                    const int3 neighbourPos = int3(gridPos.x + x, gridPos.y + y, gridPos.z + z);

                    const uint gridHash = pxgCalcGridHash(neighbourPos, gridSize);

                    // get start of bucket for this cell
                    const uint startIndex = pxgArenaU(cellStart + gridHash * 4u);

                    if (startIndex != PXG_SC_EMPTY_CELL) // cell is not empty
                    {
                        const uint endIndex = pxgArenaU(cellEnd + gridHash * 4u);

                        totalCollidedParticles = pxgScCollideCellWgsl(globalThreadIndex, startIndex, endIndex,
                            maxNeighborhood, cellWidthSq, filterDistanceSq, p0, sortedPose, restPose,
                            sParticleSystem, numParticles, totalCollidedParticles, collisionIndices, phase,
                            sortedPhase, restp, selfCollideFilter, gridParticleIndex, collisionForces,
                            groupThreadId.x, hasSolidContact);
                    }
                }
            }
        }

        pxgArenaSetU(particleSelfCollisionCounts + globalThreadIndex * 4u, totalCollidedParticles);
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u, offset = 0u; i < totalCollidedParticles; ++i, offset += numParticles)
    {
        if (i < PXG_SC_SELF_COLLIDE_MAX_CACHED_CONTACTS)
            pxgArenaSetU(collisionIndices + offset * 4u, pxgScSelfCollideCache[i * 64u + groupThreadId.x]);
        if (hasSolidContact)
            pxgArenaStFloat2(collisionForces + offset * 8u, float2(0.0f, 0.0f));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_contactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint sortedContacts, uint numContacts, uint primitiveConstraints, uint preDesc,
    uint prepareDesc, uint appliedForces, float dt, uint isTGS, uint deltaVel, uint sharedDesc)
{
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));

    // PxgConstraintPrepareDesc: solverBodyDataPool @32, solverBodyTxIDataPool
    // @36, body2WorldPool @84.
    const uint bodyFrames = pxgArenaU(prepareDesc + 168u);

    const uint solverBodyIndices = pxgArenaU(preDesc + 272u);
    const uint solverBodyData = pxgArenaU(prepareDesc + 64u);
    const uint solverDataTxIPool = pxgArenaU(prepareDesc + 72u);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    // PxgSolverSharedDescBase: mBodySimBufferDeviceData @32, articulations @40.
    const uint bodySims = pxgArenaU(sharedDesc + 32u);
    const uint articulations = pxgArenaU(sharedDesc + 40u);

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaStFloat2(appliedForces + workIndex * 8u, float2(0.0f, 0.0f));

        // PxgParticlePrimitiveContact (32 B): normal_pen @0, rigidId @16,
        // particleId @24.
        const uint contact = sortedContacts + workIndex * 32u;
        const uint cblock = primitiveConstraints + (workIndex / 32u) * PXG_SC_PPC_BLOCK_STRIDE;

        const uint tIdx = workIndex & 31u;

        const uint particleSystemId = pxgArenaU(contact + 28u);
        const uint particleId = pxgArenaU(contact + 24u);

        const PxgParticleSystemWgsl particleSystem =
            pxgArenaLdParticleSystemWgsl(particleSystems + particleSystemId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
        const uint position_invmass = particleSystem.mSortedPositions_InvMass;

        const float4 pointInvM = pxgArenaLdFloat4(position_invmass + particleId * 16u);
        const float invMass1 = pointInvM.w;

        const PxgVec3 point = pxgVec3(pointInvM.x, pointInvM.y, pointInvM.z);

        const float4 normal_pen = pxgArenaLdFloat4(contact + 0u);
        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);
        const float pen = normal_pen.w;

        // nodeIndex
        const uint rigidLo = pxgArenaU(contact + 16u);
        const uint rigidHi = pxgArenaU(contact + 20u);

        uint solverBodyIdx = 0u;
        if (rigidLo != 0xFFFFFFFFu)
            solverBodyIdx = pxgArenaU(solverBodyIndices + rigidLo * 4u);

        if ((rigidHi & 1u) != 0u)
        {
            const uint nodeIndexA = rigidLo;

            // PxgBodySim (224 B): articulationRemapId @176.
            const uint artiId = pxgArenaU(bodySims + nodeIndexA * 224u + 176u);

            // PxgArticulation (496 B): spatialResponseMatrixW @168,
            // linkBody2Worlds @176.
            const uint articulation = articulations + artiId * 496u;

            const uint linkID = rigidHi >> 1u;
            // PxgTransform (28 B).
            const uint body2World = pxgArenaU(articulation + 176u) + linkID * 28u;

            const PxgVec3 bodyFrame0p = pxgVec3(asfloat(pxgArenaU(body2World + 16u)),
                asfloat(pxgArenaU(body2World + 20u)), asfloat(pxgArenaU(body2World + 24u)));

            // PxgSpatialMatrix (144 B).
            const uint spatialResponse = pxgArenaU(articulation + 168u) + linkID * 144u;

            // Pick two tangent vectors to the normal
            PxgVec3 t0;
            PxgVec3 t1;
            pxgScComputeBasisVectors(normal, t0, t1);

            const PxgVec3 ra = point - bodyFrame0p;
            const PxgVec3 raXn = pxgCross(ra, normal);
            const PxgVec3 raXF0 = pxgCross(ra, t0);
            const PxgVec3 raXF1 = pxgCross(ra, t1);

            const PxgSpatialMatrix response = pxgArenaLdSpatialMatrixWgsl(spatialResponse);

            const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(response, pxgSpatialVector(normal, raXn));
            const PxgSpatialVector deltaV1 = pxgSpatialMatrixMul(response, pxgSpatialVector(t0, raXF0));
            const PxgSpatialVector deltaV2 = pxgSpatialMatrixMul(response, pxgSpatialVector(t1, raXF1));

            const float resp0 = pxgDot(deltaV0.top, raXn) + pxgDot(deltaV0.bottom, normal);
            const float respF0 = pxgDot(deltaV0.top, raXF0) + pxgDot(deltaV0.bottom, t0);
            const float respF1 = pxgDot(deltaV0.top, raXF1) + pxgDot(deltaV0.bottom, t1);

            const float unitResponse = resp0 + invMass1;
            const float unitResponseF0 = respF0 + invMass1;
            const float unitResponseF1 = respF1 + invMass1;

            const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;
            const float velMultiplierF0 = (unitResponseF0 > 0.0f) ? (1.0f / unitResponseF0) : 0.0f;
            const float velMultiplierF1 = (unitResponseF1 > 0.0f) ? (1.0f / unitResponseF1) : 0.0f;

            pxgArenaStFloat4(cblock + 0u + tIdx * 16u, float4(raXn.x, raXn.y, raXn.z, velMultiplier));
            pxgArenaStFloat4(cblock + 512u + tIdx * 16u, float4(normal.x, normal.y, normal.z, pen));
            // invMass0 is classed as 1 so that we record the impulse rather than deltaV
            pxgArenaStFloat4(cblock + 1024u + tIdx * 16u, float4(t0.x, t0.y, t0.z, 1.0f));
            pxgArenaStFloat4(cblock + 1536u + tIdx * 16u, float4(raXF0.x, raXF0.y, raXF0.z, velMultiplierF0));
            pxgArenaStFloat4(cblock + 2048u + tIdx * 16u, float4(raXF1.x, raXF1.y, raXF1.z, velMultiplierF1));
            pxgArenaSetU(cblock + 2816u + tIdx * 8u, particleId);
            pxgArenaSetU(cblock + 2816u + tIdx * 8u + 4u, particleSystemId);
            pxgArenaSetU(cblock + 2560u + tIdx * 8u, rigidLo);
            pxgArenaSetU(cblock + 2560u + tIdx * 8u + 4u, rigidHi);
        }
        else
        {
            // PxgSolverBodyData (96 B): initialLinVelXYZ_invMassW @16.
            const float4 linVel_invMass0 = pxgArenaLdFloat4(solverBodyData + solverBodyIdx * 96u + 16u);
            const float invMass0 = linVel_invMass0.w;

            PxgMat33 invSqrtInertia0;
            float inertiaScale = 1.0f;

            if (solverBodyIdx != 0u && invMass0 == 0.0f)
            {
                invSqrtInertia0 = pxgMat33Identity();
                inertiaScale = 0.0f;
            }
            else
            {
                // PxgSolverTxIData (64 B): sqrtInvInertia @28.
                invSqrtInertia0 = pxgArenaLdSolverTxIDataWgsl(solverDataTxIPool + solverBodyIdx * 64u).sqrtInvInertia;
            }

            // PxAlignedTransformMirror (32 B).
            const uint bodyFrame = bodyFrames + solverBodyIdx * 32u;
            const PxgVec3 bodyFrame0p = pxgVec3(asfloat(pxgArenaU(bodyFrame + 16u)),
                asfloat(pxgArenaU(bodyFrame + 20u)), asfloat(pxgArenaU(bodyFrame + 24u)));

            // Pick two tangent vectors to the normal
            PxgVec3 t0;
            PxgVec3 t1;
            pxgScComputeBasisVectors(normal, t0, t1);

            const PxgVec3 ra = point - bodyFrame0p;
            const PxgVec3 raXn = pxgCross(ra, normal);
            const PxgVec3 raXF0 = pxgCross(ra, t0);
            const PxgVec3 raXF1 = pxgCross(ra, t1);

            const PxgVec3 raXnSqrtInertia = pxgMat33Transform(invSqrtInertia0, raXn);
            const float resp0 = pxgDot(raXnSqrtInertia, raXnSqrtInertia) * inertiaScale + invMass0;

            const PxgVec3 raXF0SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF0);
            const PxgVec3 raXF1SqrtInertia = pxgMat33Transform(invSqrtInertia0, raXF1);

            const float respF0 = pxgDot(raXF0SqrtInertia, raXF0SqrtInertia) * inertiaScale + invMass0;
            const float respF1 = pxgDot(raXF1SqrtInertia, raXF1SqrtInertia) * inertiaScale + invMass0;

            const float unitResponse = resp0 + invMass1;
            const float unitResponseF0 = respF0 + invMass1;
            const float unitResponseF1 = respF1 + invMass1;

            const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;
            const float velMultiplierF0 = (unitResponseF0 > 0.0f) ? (1.0f / unitResponseF0) : 0.0f;
            const float velMultiplierF1 = (unitResponseF1 > 0.0f) ? (1.0f / unitResponseF1) : 0.0f;

            pxgArenaStFloat4(cblock + 0u + tIdx * 16u,
                float4(raXnSqrtInertia.x, raXnSqrtInertia.y, raXnSqrtInertia.z, velMultiplier));
            pxgArenaStFloat4(cblock + 512u + tIdx * 16u, float4(normal.x, normal.y, normal.z, pen));
            pxgArenaStFloat4(cblock + 1024u + tIdx * 16u, float4(t0.x, t0.y, t0.z, invMass0));
            pxgArenaStFloat4(cblock + 1536u + tIdx * 16u,
                float4(raXF0SqrtInertia.x, raXF0SqrtInertia.y, raXF0SqrtInertia.z, velMultiplierF0));
            pxgArenaStFloat4(cblock + 2048u + tIdx * 16u,
                float4(raXF1SqrtInertia.x, raXF1SqrtInertia.y, raXF1SqrtInertia.z, velMultiplierF1));
            pxgArenaSetU(cblock + 2816u + tIdx * 8u, particleId);
            pxgArenaSetU(cblock + 2816u + tIdx * 8u + 4u, particleSystemId);
            pxgArenaSetU(cblock + 2560u + tIdx * 8u, rigidLo);
            pxgArenaSetU(cblock + 2560u + tIdx * 8u + 4u, rigidHi);
        }

        if (deltaVel != 0u)
        {
            pxgArenaStFloat4(deltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            pxgArenaStFloat4(deltaVel + (workIndex + tNumContacts) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
}

#endif

#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_vorticityConfinementLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const PxgParticleSystemDataWgsl data = particleSystem.mData;

    const uint numParticles = particleSystem.mCommonData.mNumParticles;
    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint sortedNewVelocities = particleSystem.mSortedVelocities;
    const uint sortedPhases = particleSystem.mSortedPhaseArray;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

    const uint curl = particleSystem.mCurl;

    const uint p = groupId.x * blockDimX + groupThreadId.x;

    if (p < numParticles)
    {
        const uint phase = pxgArenaU(sortedPhases + p * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const PxsPBDMaterialDataWgsl mat =
            pxgArenaLdPBDMaterialWgsl(particleSystem.mParticleMaterials + mi * particleSystem.mParticleMaterialStride);
        if (!pxgScGetFluidWgsl(phase) || mat.vorticityConfinement == 0.0f)
        {
            pxgArenaStFloat4(curl + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            return;
        }

        const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
        const float4 vi4 = pxgArenaLdFloat4(sortedNewVelocities + p * 16u);
        const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
        const PxgVec3 vi = pxgVec3(vi4.x, vi4.y, vi4.z);

        const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

        PxgVec3 vorticity = pxgVec3(0.0f, 0.0f, 0.0f);

        const float dist2 = particleSystem.mCommonData.mParticleContactDistanceSq;

        const float spiky2 = data.mSpiky2;
        const float distanceInv = particleSystem.mCommonData.mParticleContactDistanceInv;

        uint nextQ = 0u;
        uint nextNextQ = 0u;
        PxgVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 vj4Next = float4(0.0f, 0.0f, 0.0f, 0.0f);
        uint nextPhase = 0u;

        uint offset = p;

        if (contactCount > 0u)
        {
            nextQ = pxgArenaU(collisionIndex + offset * 4u);
            xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));
            vj4Next = pxgArenaLdFloat4(sortedNewVelocities + nextQ * 16u);
            nextPhase = pxgArenaU(sortedPhases + nextQ * 4u);

            offset += numParticles;
        }
        if (contactCount > 1u)
        {
            nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
            offset += numParticles;
        }

        for (uint c = 0u; c < contactCount; ++c, offset += numParticles)
        {
            const PxgVec4 cj4 = xj4Next;
            const uint phasej = nextPhase;
            const float4 vj4 = vj4Next;

            if ((c + 1u) < contactCount)
            {
                xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u));
                nextPhase = pxgArenaU(sortedPhases + nextNextQ * 4u);
                vj4Next = pxgArenaLdFloat4(sortedNewVelocities + nextQ * 16u);

                nextQ = nextNextQ;

                if ((c + 2u) < contactCount)
                    nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
            }
            if (!pxgScGetFluidWgsl(phasej))
                continue;

            const PxgVec3 xj = pxgVec3(cj4.x, cj4.y, cj4.z);
            const PxgVec3 xij = xi - xj;

            const float dSq = pxgMagnitudeSquared(xij);

            if (dSq <= dist2 && dSq > 0.0f)
            {
                const PxgVec3 vj = pxgVec3(vj4.x, vj4.y, vj4.z);
                const PxgVec3 vij = vj - vi;

                const float d = sqrt(dSq);
                const PxgVec3 dw = pxgScDWdxWgsl(d, spiky2, distanceInv) * (xij / d);

                vorticity += pxgCross(vij, dw);
            }
        }

        pxgArenaStFloat4(curl + p * 16u,
            float4(vorticity.x, vorticity.y, vorticity.z, pxgMagnitude(vorticity)));
    }
}

// ============================================================================
// Unified GPU AVBD PBF Kernels (WGSL)
// ============================================================================

bool pxgScIsFiniteFWgsl(float x) { return (asuint(x) & 0x7F800000u) != 0x7F800000u; }
bool pxgScIsFiniteV3Wgsl(PxgVec3 v) { return pxgScIsFiniteFWgsl(v.x) && pxgScIsFiniteFWgsl(v.y) && pxgScIsFiniteFWgsl(v.z); }

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdSubstepPredictLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint sharedDesc,
    PxgVec3 gravity, float invOuterIters, uint isFirstSubstep)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl ps = pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const float4 basePos4 = (isFirstSubstep != 0u)
        ? pxgArenaLdFloat4(ps.mSortedOriginPos_InvMass + p * 16u)
        : pxgArenaLdFloat4(ps.mSortedPositions_InvMass + p * 16u);

    if (basePos4.w == 0.0f)
    {
        if (isFirstSubstep != 0u)
        {
            pxgArenaStFloat4(ps.mSortedPositions_InvMass + p * 16u, basePos4);
            pxgArenaStFloat4(ps.mSortedDeltaP + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
        return;
    }

    const uint phase = pxgArenaU(ps.mSortedPhaseArray + p * 4u);
    const uint group = pxgScGetGroupWgsl(phase);
    const uint mi = pxgArenaLdU16(ps.mPhaseGroupToMaterialHandle + group * 2u);
    const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(ps.mParticleMaterials + mi * ps.mParticleMaterialStride);

    const float dt = pxgArenaF(sharedDesc + 76u);
    const float subDt = dt * invOuterIters;
    const float damping = 1.0f - min(1.0f, mat.damping * subDt);
    PxgVec3 vel = (pxgLoad3(pxgArenaLdFloat4(ps.mSortedVelocities + p * 16u)) + gravity * (mat.gravityScale * subDt)) * damping;

    const float maxVel = ps.mData.mMaxVelocity;
    if (maxVel < 1.0e15f)
    {
        const float velSq = pxgMagnitudeSquared(vel);
        if (velSq > maxVel * maxVel)
            vel = vel * (maxVel * rsqrt(velSq));
    }

    const PxgVec3 baseDp = (isFirstSubstep != 0u) ? pxgVec3Zero() : pxgLoad3(pxgArenaLdFloat4(ps.mSortedDeltaP + p * 16u));
    const PxgVec3 stepDisp = vel * subDt;

    pxgArenaStFloat4(ps.mSortedPositions_InvMass + p * 16u, float4(
        basePos4.x + stepDisp.x, basePos4.y + stepDisp.y, basePos4.z + stepDisp.z, basePos4.w));
    pxgArenaStFloat4(ps.mSortedDeltaP + p * 16u, float4(
        baseDp.x + stepDisp.x, baseDp.y + stepDisp.y, baseDp.z + stepDisp.z, basePos4.w));
    pxgArenaStFloat4(ps.mSortedVelocities + p * 16u, float4(vel.x, vel.y, vel.z, basePos4.w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdCalculateDensityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint sharedDesc,
    uint shouldComputePotentials)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl ps = pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const PxgParticleSystemDataWgsl data = ps.mData;
    if ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u)
        return;

    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const uint phase = pxgArenaU(ps.mSortedPhaseArray + p * 4u);
    if (!pxgScGetFluidWgsl(phase))
        return;

    const uint sortedNewPositions = ps.mSortedPositions_InvMass;
    const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
    if (xi4.w == 0.0f)
    {
        pxgArenaSetF(ps.mDensity + p * 4u, 0.0f);
        return;
    }

    const bool hasDiffuseParticles = (ps.mCommonData.mMaxDiffuseParticles > 0u) && (shouldComputePotentials != 0u);
    const uint group = pxgScGetGroupWgsl(phase);
    const PxgPBDParticleMaterialDerivedWgsl derivedMaterial =
        pxgArenaLdPBDMaterialDerivedWgsl(ps.mDerivedPBDMaterialData + group * 16u);
    const bool needNormals = (derivedMaterial.surfaceTensionDerived > 0.0f);
    const bool needGradVec = needNormals || hasDiffuseParticles;

    const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
    const uint sortedVel = ps.mSortedVelocities;
    const PxgVec3 vi = hasDiffuseParticles ? pxgLoad3(pxgArenaLdFloat4(sortedVel + p * 16u)) : pxgVec3Zero();

    float rho = (data.mRestDensityBoundary > 0.0f) ? pxgArenaF(ps.mStaticDensity + p * 4u) : 0.0f;
    PxgVec3 gradSelf = pxgVec3Zero();
    float weight = 0.0f;
    float div = 0.0f;

    const uint contactCount = pxgArenaU(ps.mParticleSelfCollisionCount + p * 4u);
    const uint collisionIndex = ps.mCollisionIndex;
    const float cellSizeSq = ps.mCommonData.mParticleContactDistanceSq;
    const float invH = ps.mCommonData.mParticleContactDistanceInv;
    const float spiky1 = data.mSpiky1;
    const float spiky2 = data.mSpiky2;

    uint nextQ = 0u;
    PxgVec3 xjNext = pxgVec3Zero();
    PxgVec3 vjNext = pxgVec3Zero();
    uint offset = p;

    if (contactCount > 0u)
    {
        const uint q0 = pxgArenaU(collisionIndex + offset * 4u);
        xjNext = pxgLoad3(pxgArenaLdFloat4(sortedNewPositions + q0 * 16u));
        if (hasDiffuseParticles)
            vjNext = pxgLoad3(pxgArenaLdFloat4(sortedVel + q0 * 16u));
        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextQ = pxgArenaU(collisionIndex + offset * 4u);
        offset += numParticles;
    }

    for (uint i = 0u; i < contactCount; ++i, offset += numParticles)
    {
        const PxgVec3 xj = xjNext;
        const PxgVec3 vj = vjNext;
        if ((i + 1u) < contactCount)
        {
            const uint qCur = nextQ;
            xjNext = pxgLoad3(pxgArenaLdFloat4(sortedNewPositions + qCur * 16u));
            if (hasDiffuseParticles)
                vjNext = pxgLoad3(pxgArenaLdFloat4(sortedVel + qCur * 16u));
            if ((i + 2u) < contactCount)
                nextQ = pxgArenaU(collisionIndex + offset * 4u);
        }

        const PxgVec3 xij = xi - xj;
        const float dSq = pxgMagnitudeSquared(xij);
        if (dSq < cellSizeSq)
        {
            if (dSq > 1.0e-12f)
            {
                const float rd = rsqrt(dSq);
                const float d = dSq * rd;
                rho += pxgScWWgsl(d, spiky1, invH);
                weight += 1.0f;

                if (needGradVec)
                {
                    const PxgVec3 grad = xij * (pxgScDWdxWgsl(d, spiky2, invH) * rd);
                    gradSelf = gradSelf + grad;

                    if (hasDiffuseParticles)
                    {
                        const PxgVec3 vij = vj - vi;
                        div += pxgDot(vij, grad);
                    }
                }
            }
            else
            {
                rho += spiky1;
                weight += 1.0f;
            }
        }
    }

    const float c = max(rho - data.mRestDensity, 0.0f) * (1.5f * data.mLambdaScale);
    pxgArenaSetF(ps.mDensity + p * 4u, c);

    if (needNormals)
    {
        const PxgVec3 n = gradSelf * derivedMaterial.surfaceTensionDerived;
        pxgArenaStFloat4(ps.mSurfaceNormal + p * 16u, float4(n.x, n.y, n.z, weight));
    }

    if (hasDiffuseParticles)
    {
        if (xi4.w > 0.0f && rho > 0.0f)
            div /= (xi4.w * rho);
        pxgArenaStFloat2(ps.mDiffusePotentials + p * 8u, float2(div, max(1.0f - 2.0f * rho, 0.0f)));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdSolveDensityAndOneWayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint sharedDesc,
    float coeff, float invOuterIters)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl ps = pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const uint sortedNewPositions = ps.mSortedPositions_InvMass;
    const uint sortedDeltaP = ps.mSortedDeltaP;
    const uint accumDeltaP = ps.mAccumDeltaP;

    const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
    const PxgParticleSystemDataWgsl data = ps.mData;
    if (xi4.w == 0.0f || ((data.mFlags & PXG_SC_PARTICLE_DISABLE_SELF_COLLISION) != 0u))
    {
        pxgArenaStFloat4(accumDeltaP + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }

    const uint contactCount = pxgArenaU(ps.mParticleSelfCollisionCount + p * 4u);
    if (contactCount == 0u)
    {
        pxgArenaStFloat4(accumDeltaP + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        return;
    }

    const float dt = pxgArenaF(sharedDesc + 76u);
    const float subDt = dt * invOuterIters;
    const uint phases = ps.mSortedPhaseArray;
    const uint phaseToMat = ps.mPhaseGroupToMaterialHandle;

    const uint phase = pxgArenaU(phases + p * 4u);
    const bool isFluid = pxgScGetFluidWgsl(phase);
    const uint group = pxgScGetGroupWgsl(phase);
    const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
    const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(ps.mParticleMaterials + mi * ps.mParticleMaterialStride);

    const PxgVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);
    const PxgVec3 xiDelta = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + p * 16u));

    const uint densities = ps.mDensity;
    const uint collisionIndex = ps.mCollisionIndex;
    const uint normals = ps.mSurfaceNormal;
    const uint collisionForces = ps.mDensityCollisionImpulses;

    const PxgPBDParticleMaterialDerivedWgsl derivedMaterial =
        pxgArenaLdPBDMaterialDerivedWgsl(ps.mDerivedPBDMaterialData + group * 16u);
    const float cellSize = ps.mCommonData.mParticleContactDistance;
    const float cellSizeSq = ps.mCommonData.mParticleContactDistanceSq;
    const float invH = ps.mCommonData.mParticleContactDistanceInv;
    const float spiky1 = data.mSpiky1;
    const float spiky2 = data.mSpiky2;
    const float solidRestDistance = 2.0f * data.mSolidRestOffset;

    const float cohesion = derivedMaterial.cohesion * subDt;
    const float cohesion1 = derivedMaterial.cohesion1;
    const float cohesion2 = derivedMaterial.cohesion2;
    const float viscosity = mat.viscosity * subDt * data.mInvRestDensity;
    const float cflRadius = cellSize * mat.cflCoefficient;
    const bool hasSurfaceTension = (mat.surfaceTension > 0.0f);
    const bool hasCohesion = (cohesion != 0.0f);
    const bool hasViscosity = (viscosity > 0.0f);
    const bool hasCfl = (mat.cflCoefficient < 1.0e4f);
    const bool needFluidDelta = isFluid && (hasViscosity || hasCfl);

    const float friction = mat.friction * mat.particleFrictionScale;
    const float adhesion = mat.adhesion * mat.particleAdhesionScale;
    const float cohesionRadius = solidRestDistance * mat.adhesionRadiusScale;
    const float invAura = (cohesionRadius > solidRestDistance) ? (1.0f / (cohesionRadius - solidRestDistance)) : 0.0f;

    const float lambdaI = isFluid ? pxgArenaF(densities + p * 4u) : 0.0f;
    const PxgVec3 ni = (isFluid && hasSurfaceTension) ? pxgLoad3(pxgArenaLdFloat4(normals + p * 16u)) : pxgVec3Zero();

    PxgVec3 fluidDelta = pxgVec3Zero();
    float fluidWeight = 0.0f;
    PxgVec3 solidDelta = pxgVec3Zero();
    float solidWeight = 0.0f;

    uint nextQ = pxgArenaU(collisionIndex + p * 4u);
    uint nextNextQ = 0u;
    float4 xj4Next = pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u);
    uint nextPhase = pxgArenaU(phases + nextQ * 4u);
    float nextLambda = isFluid ? pxgArenaF(densities + nextQ * 4u) : 0.0f;
    PxgVec3 nextDeltaQ = (isFluid && pxgScGetFluidWgsl(nextPhase))
        ? (needFluidDelta ? pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextQ * 16u)) : pxgVec3Zero())
        : pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextQ * 16u));

    uint offset = p + numParticles;
    if (contactCount > 1u)
    {
        nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        offset += numParticles;
    }

    for (uint i = 0u, writeOffset = p; i < contactCount; ++i, offset += numParticles, writeOffset += numParticles)
    {
        const float4 xj4 = xj4Next;
        const uint phase2 = nextPhase;
        const uint q = nextQ;
        const float lambdaJ = nextLambda;
        const PxgVec3 xjDelta = nextDeltaQ;

        if ((i + 1u) < contactCount)
        {
            xj4Next = pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u);
            nextPhase = pxgArenaU(phases + nextNextQ * 4u);
            if (isFluid)
                nextLambda = pxgArenaF(densities + nextNextQ * 4u);
            nextQ = nextNextQ;
            if (isFluid && pxgScGetFluidWgsl(nextPhase))
            {
                if (needFluidDelta)
                    nextDeltaQ = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextNextQ * 16u));
            }
            else
            {
                nextDeltaQ = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + nextNextQ * 16u));
            }
            if ((i + 2u) < contactCount)
                nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        }

        const PxgVec3 xij = pxgVec3(xi.x - xj4.x, xi.y - xj4.y, xi.z - xj4.z);
        const float dSq = pxgMagnitudeSquared(xij);

        if (dSq >= 1.0e-10f)
        {
            if (isFluid && pxgScGetFluidWgsl(phase2))
            {
                if (dSq < cellSizeSq)
                {
                    const float lam = (lambdaI + lambdaJ) * 0.5f;
                    const bool samePhase = (phase2 == phase);
                    const bool needAux = samePhase && (hasCohesion || hasViscosity || hasCfl || hasSurfaceTension);
                    if (lam > 0.0f || needAux)
                    {
                        const float rd = rsqrt(dSq);
                        const float d = dSq * rd;

                        float radial = (lam > 0.0f) ? (lam * pxgScDWdxWgsl(d, spiky2, invH) * rd) : 0.0f;
                        if (samePhase && hasCohesion)
                            radial += cohesion * pxgScWCohesionWgsl(d, cohesion1, cohesion2, invH) * rd;
                        if (radial != 0.0f)
                            fluidDelta = fluidDelta - xij * radial;

                        if (samePhase)
                        {
                            if (hasViscosity || hasCfl)
                            {
                                const PxgVec3 relDelta_ij = xiDelta - xjDelta;
                                if (hasViscosity)
                                {
                                    const float viscosityScale = 1.0f - (1.0f / (1.0f + viscosity * pxgScWWgsl(d, spiky1, invH)));
                                    fluidDelta = fluidDelta - relDelta_ij * viscosityScale;
                                }
                                if (hasCfl)
                                {
                                    const PxgVec3 nij = xij * rd;
                                    const float relDeltaProj = pxgDot(nij, relDelta_ij);
                                    if (relDeltaProj < -cflRadius)
                                        fluidDelta = fluidDelta - nij * ((relDeltaProj + cflRadius) * 0.5f);
                                }
                            }
                            if (hasSurfaceTension)
                                fluidDelta = fluidDelta - (ni - pxgLoad3(pxgArenaLdFloat4(normals + q * 16u))) * subDt;
                        }
                    }
                    fluidWeight += 1.0f;
                }
            }
            else
            {
                const float rd = rsqrt(dSq);
                const float d = dSq * rd;
                const PxgVec3 nij = xij * rd;
                const float2 force = pxgArenaLdFloat2(collisionForces + writeOffset * 8u);
                float2 newForce;
                const float denomW = xi4.w + xj4.w;
                const float w = (denomW > 0.0f) ? (xi4.w / denomW) : 0.0f;
                const float e = d - solidRestDistance;
                float adhesionClamp = 0.0f;
                if (d < cohesionRadius && invAura > 0.0f)
                    adhesionClamp = max(0.0f, adhesion * pxgScOctWgsl(1.0f - e * invAura) * e);

                const float mtd = clamp(min(e, max(-force.x, adhesionClamp)), -solidRestDistance, solidRestDistance);
                newForce.x = force.x + mtd;
                newForce.y = force.y;

                if (newForce.x != 0.0f)
                {
                    const float deltaF = w * mtd;
                    solidDelta = solidDelta - nij * deltaF;

                    if (friction > 0.0f)
                    {
                        const PxgVec3 j = xiDelta - xjDelta;
                        const float jn = pxgDot(j, nij);
                        const PxgVec3 jt = j - nij * jn;
                        const float jtSq = pxgDot(jt, jt);
                        if (jtSq > 0.0f)
                        {
                            const float len = sqrt(jtSq);
                            const float maxForce = max(-newForce.x, 0.0f) * friction;
                            const float clampedForce = min(maxForce, len + newForce.y);
                            const float deltaForce = clampedForce - newForce.y;
                            newForce.y += deltaForce;
                            solidDelta = solidDelta - jt * (deltaForce * w / len);
                        }
                    }
                    solidWeight += 1.0f;
                }
                newForce.x = min(newForce.x, 0.0f);
                pxgArenaStFloat2(collisionForces + writeOffset * 8u, newForce);
            }
        }
    }

    PxgVec3 totalDelta = pxgVec3Zero();
    if (fluidWeight > 0.0f)
    {
        const float fluidScale = coeff / max(fluidWeight * data.mRelaxationFactor, 1.0f);
        totalDelta = totalDelta + fluidDelta * fluidScale;
    }
    if (solidWeight > 0.0f)
    {
        const float solidScale = coeff / max(solidWeight * data.mRelaxationFactor, 1.0f);
        totalDelta = totalDelta + solidDelta * solidScale;
    }

    pxgArenaStFloat4(accumDeltaP + p * 16u, float4(totalDelta.x, totalDelta.y, totalDelta.z, 0.0f));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdApplyDensityAndOneWayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint sharedDesc,
    float invOuterIters, float timeAlpha)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl ps = pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const uint sortedNewPositions = ps.mSortedPositions_InvMass;
    const uint sortedDeltaP = ps.mSortedDeltaP;
    const uint sortedVel = ps.mSortedVelocities;
    const uint accumDeltaP = ps.mAccumDeltaP;

    const float4 ad4 = pxgArenaLdFloat4(accumDeltaP + p * 16u);
    pxgArenaStFloat4(accumDeltaP + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));

    const float4 xi4 = pxgArenaLdFloat4(sortedNewPositions + p * 16u);
    if (xi4.w == 0.0f)
        return;

    const PxgParticleSystemDataWgsl data = ps.mData;
    const float dt = pxgArenaF(sharedDesc + 76u);
    const float subDt = dt * invOuterIters;
    const float invSubDt = (subDt > 0.0f) ? (1.0f / subDt) : 0.0f;

    const PxgVec3 xiBefore = pxgVec3(xi4.x, xi4.y, xi4.z);
    PxgVec3 xi = pxgVec3(xi4.x + ad4.x, xi4.y + ad4.y, xi4.z + ad4.z);
    PxgVec3 xiDelta = pxgLoad3(pxgArenaLdFloat4(sortedDeltaP + p * 16u)) + pxgVec3(ad4.x, ad4.y, ad4.z);
    const PxgVec3 vi = pxgLoad3(pxgArenaLdFloat4(sortedVel + p * 16u));

    const uint oneWayCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE, pxgArenaU(ps.mOneWayContactCount + p * 4u));
    if (oneWayCount > 0u)
    {
        const uint phase = pxgArenaU(ps.mSortedPhaseArray + p * 4u);
        const uint group = pxgScGetGroupWgsl(phase);
        const uint mi = pxgArenaLdU16(ps.mPhaseGroupToMaterialHandle + group * 2u);
        const PxsPBDMaterialDataWgsl mat = pxgArenaLdPBDMaterialWgsl(ps.mParticleMaterials + mi * ps.mParticleMaterialStride);

        const uint contacts = ps.mOneWayContactInfos;
        const uint appliedForces = ps.mOneWayForces;
        const float frictionCoefficient = mat.friction;
        const float adhesionRadiusScale = mat.adhesionRadiusScale;
        const float adhesion = mat.adhesion;
        const float restOffset = data.mRestOffset;
        const float adhesionRadius = restOffset * adhesionRadiusScale - restOffset;

        for (uint c = 0u, cOff = p; c < oneWayCount; ++c, cOff += numParticles)
        {
            const float4 normalPenW = pxgArenaLdFloat4(contacts + cOff * 16u);
            const PxgVec3 nOut = pxgVec3(normalPenW.x, normalPenW.y, normalPenW.z);
            float2 appliedForce = pxgArenaLdFloat2(appliedForces + cOff * 8u);

            const float sep = normalPenW.w + pxgDot(nOut, xiDelta);
            float clampVal = -appliedForce.x;
            if (adhesionRadiusScale > 0.0f && adhesion > 0.0f && adhesionRadius > 1.0e-6f && sep < adhesionRadius)
            {
                clampVal = min(clampVal, -max(0.0f, adhesion * pxgScQuartWgsl(1.0f - sep / adhesionRadius) * max(0.0f, sep)));
            }

            const float dN = max(clampVal, -sep);
            const float fnNew = max(0.0f, appliedForce.x + dN);

            if (dN != 0.0f)
            {
                xi = xi + nOut * dN;
                xiDelta = xiDelta + nOut * dN;
            }

            if (frictionCoefficient > 0.0f && dN > 0.0f)
            {
                const PxgVec3 subMove = (vi * subDt) + (xi - xiBefore);
                const PxgVec3 tang = subMove - nOut * pxgDot(nOut, subMove);
                const float tangSq = pxgMagnitudeSquared(tang);
                if (tangSq > 1.0e-14f)
                {
                    const float tangLen = sqrt(tangSq);
                    const float maxFric = dN * frictionCoefficient;
                    const float deltaFr = min(tangLen, maxFric);
                    if (deltaFr > 0.0f)
                    {
                        const PxgVec3 corr = tang * (deltaFr / tangLen);
                        xi = xi - corr;
                        xiDelta = xiDelta - corr;
                        appliedForce.y += deltaFr;
                    }
                }
            }

            appliedForce.x = fnNew;
            pxgArenaStFloat2(appliedForces + cOff * 8u, appliedForce);
        }
    }

    const PxgVec3 posCorr = xi - xiBefore;
    pxgArenaStFloat4(sortedNewPositions + p * 16u, float4(xi.x, xi.y, xi.z, xi4.w));
    pxgArenaStFloat4(sortedDeltaP + p * 16u, float4(xiDelta.x, xiDelta.y, xiDelta.z, xi4.w));
    PxgVec3 vNew = vi + posCorr * invSubDt;
    const float maxVel = data.mMaxVelocity;
    if (maxVel < 1.0e15f)
    {
        const float vNewSq = pxgMagnitudeSquared(vNew);
        if (vNewSq > maxVel * maxVel)
            vNew = vNew * (maxVel * rsqrt(vNewSq));
    }
    pxgArenaStFloat4(sortedVel + p * 16u, float4(vNew.x, vNew.y, vNew.z, xi4.w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_avbdFinalizeVelocityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint sharedDesc,
    float velFilterRatio, float velFilterScale)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl ps = pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);
    const uint numParticles = ps.mCommonData.mNumParticles;
    const uint p = groupId.x * blockDimX + groupThreadId.x;
    if (p >= numParticles)
        return;

    const float4 v4 = pxgArenaLdFloat4(ps.mSortedVelocities + p * 16u);
    if (v4.w > 0.0f)
    {
        PxgVec3 v = pxgVec3(v4.x, v4.y, v4.z);
        if (!pxgScIsFiniteV3Wgsl(v))
        {
            v = pxgVec3Zero();
        }
        else
        {
            const float4 dp4 = pxgArenaLdFloat4(ps.mSortedDeltaP + p * 16u);
            const float invDt = pxgArenaF(sharedDesc + 84u);
            const PxgVec3 chordVel = pxgVec3(dp4.x * invDt, dp4.y * invDt, dp4.z * invDt);
            const float vSq = pxgMagnitudeSquared(v);
            const float chordSq = pxgMagnitudeSquared(chordVel);
            const float ratio = (velFilterRatio > 0.0f) ? velFilterRatio : 2.0f;
            if (vSq > ratio * chordSq)
            {
                const float kVelScale = clamp(velFilterScale, 0.0f, 1.0f);
                v = v * kVelScale + chordVel * (1.0f - kVelScale);
            }
            const float maxVel = ps.mData.mMaxVelocity;
            if (maxVel < 1.0e15f)
            {
                const float clampedSq = pxgMagnitudeSquared(v);
                if (clampedSq > maxVel * maxVel)
                    v = v * (maxVel * rsqrt(clampedSq));
            }
        }
        pxgArenaStFloat4(ps.mSortedVelocities + p * 16u, float4(v.x, v.y, v.z, v4.w));
    }
    pxgArenaStFloat4(ps.mAccumDeltaP + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
}
#endif
