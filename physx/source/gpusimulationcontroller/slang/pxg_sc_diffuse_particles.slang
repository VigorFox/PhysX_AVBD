// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/diffuseParticles.cu
// (7 entry points).
//
// Portability notes:
//   * `__shared__ PxU8 particleSystemMemory[sizeof(PxgParticleSystem)]` becomes
//     a file-scope `groupshared PxgParticleSystem`; Slang cannot take a
//     general pointer into `groupshared` memory, so the reference's
//     `blockCopy<uint2>` staging is a plain struct assignment (same bytes).
//   * `warpReduction<AddOpPxU32, PxU32>` becomes `pxgWarpReductionAdd`.
//   * `__ballot_sync` / `__popc` / `__shfl_sync` become `pxgBallot` /
//     `countbits` / `pxgShfl`.
//   * `__syncwarp()` becomes `GroupMemoryBarrier()`; the caller supplies the
//     execution barrier.

#include "pxg_sc_descs_particle.slang"

groupshared int pxgScDiffuseOffset[3];

// simpler kernel for diffuse weighting
float pxgScWDiffuse(float h, float invR) { return 1.0f - h * invR; }

// ---------------------------------------------------------------------------
// ps_updateUnsortedDiffuseArrayLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUnsortedDiffuseArrayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems)
{
    const uint particleId = activeParticleSystems[groupId.z];

    PxgParticleSystem particleSystem = particleSystems[particleId];

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mNumDiffuseBuffers)
    {
        const uint threadIndexInWarp = groupThreadId.x & 31u;

        float4* unsortedPositions = (float4*)particleSystem.mDiffusePosition_LifeTime;
        float4* unsortedVels = (float4*)particleSystem.mDiffuseVelocity;

        uint localSum = 0u;

        for (uint i = threadIndexInWarp; i < bufferIndex; i += PXG_WARP_SIZE)
            localSum += uint(particleSystem.mDiffuseSimBuffers[i].mNumDiffuseParticles[0]);

        const uint bufferOffset = pxgWarpReductionAdd(localSum);

        PxgParticleDiffuseSimBuffer buffer = particleSystem.mDiffuseSimBuffers[bufferIndex];

        const int numDiffuseParticles = buffer.mNumDiffuseParticles[0];

        float4* particles = buffer.mDiffusePositions_LifeTime;
        float4* vels = buffer.mDiffuseVelocities;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;
        if (globalThreadIndex >= uint(numDiffuseParticles))
            return;

        if (globalThreadIndex == 0u)
            particleSystem.mDiffuseSimBuffers[bufferIndex].mStartIndex = bufferOffset;

        const uint ind = bufferOffset + globalThreadIndex;
        unsortedPositions[ind] = particles[globalThreadIndex];
        unsortedVels[ind] = vels[globalThreadIndex];
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleOneWayCollision

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleOneWayCollision(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, uint count)
{
    const uint id = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[id];

    const uint pi = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = uint(particleSystem.mNumDiffuseParticles[0]);

    if (pi >= numParticles)
        return;

    float4* newPos = (float4*)particleSystem.mDiffuseSortedPos_LifeTime;

    PxgParticleContactInfo* contacts = particleSystem.mDiffuseOneWayContactInfos;
    uint* contactCounts = particleSystem.mDiffuseOneWayContactCount;

    const uint contactCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE, contactCounts[pi]);

    if (contactCount != 0u)
    {
        PxgVec3 posCorr = pxgLoad3(newPos[pi]);
        for (uint c = 0u, offset = pi; c < contactCount; ++c, offset += numParticles)
        {
            PxgParticleContactInfo contact = contacts[offset];

            const PxgVec3 surfaceNormal = pxgLoad3(contact.mNormal_PenW);

            const PxgVec3 deltaP = -surfaceNormal * contact.mNormal_PenW.w;
            posCorr += deltaP;
        }

        newPos[pi] = float4(posCorr.x, posCorr.y, posCorr.z, newPos[pi].w);
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleUpdatePBF

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleUpdatePBF(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgVec3 gravity, float dt)
{
    if (groupThreadId.x == 0u)
    {
        pxgScDiffuseOffset[0] = 0;
        pxgScDiffuseOffset[1] = -1;
        pxgScDiffuseOffset[2] = 1;
    }

    const uint id = activeParticleSystems[groupId.y];

    PxgParticleSystem particleSystem = particleSystems[id];

    GroupMemoryBarrierWithGroupSync();

    {
        const int numDiffuse = particleSystem.mNumDiffuseParticles[0];

        const uint pi = groupThreadId.x + groupId.x * blockDimX;

        if (pi >= uint(numDiffuse))
            return;

        uint* cellStarts = particleSystem.mCellStart;
        uint* cellEnds = particleSystem.mCellEnd;

        float4* sortedPose = (float4*)particleSystem.mSortedPositions_InvMass;
        float4* sortedVel = (float4*)particleSystem.mSortedVelocities;

        float4* diffusePositions = (float4*)particleSystem.mDiffuseSortedPos_LifeTime;

        // Overloaded: stores the new velocity.
        float4* newVel = (float4*)particleSystem.mDiffuseSortedOriginPos_LifeTime;

        const float4 xi4 = diffusePositions[pi];
        const PxgVec3 pos = pxgLoad3(xi4);

        PxgVec3 velAvg = pxgVec3Zero();
        uint numNeighbors = 0u;

        const float cellWidth = particleSystem.mCommonData.mGridCellWidth;
        const float contactDistanceSq = particleSystem.mCommonData.mParticleContactDistanceSq;
        const float invContactDistance = particleSystem.mCommonData.mParticleContactDistanceInv;
        const int3 gridPos = pxgCalcGridPos(xi4, cellWidth);
        const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX,
            particleSystem.mCommonData.mGridSizeY,
            particleSystem.mCommonData.mGridSizeZ);

        float weightSum = 0.0f;
        PxgVec3 velocitySum = pxgVec3Zero();

        const uint maxNeighbors = 16u;

        const uint end =
            (particleSystem.mData.mFlags & PXG_SC_PARTICLE_FULL_DIFFUSE_ADVECTION) != 0u ? 3u : 1u;

        bool done = false;
        for (int z = 0; z < int(end) && !done; ++z)
            for (int y = 0; y < int(end) && !done; ++y)
                for (int x = 0; x < int(end) && !done; ++x)
                {
                    const int3 neighbourPos = int3(gridPos.x + pxgScDiffuseOffset[x],
                        gridPos.y + pxgScDiffuseOffset[y], gridPos.z + pxgScDiffuseOffset[z]);
                    const uint gridHash = pxgCalcGridHash(neighbourPos, gridSize);
                    const uint startIndex = cellStarts[gridHash];

                    if (startIndex != PXG_SC_EMPTY_CELL)
                    {
                        const uint endIndex = cellEnds[gridHash];
                        for (uint q = startIndex; q < endIndex; ++q)
                        {
                            const PxgVec3 xj = pxgLoad3(sortedPose[q]);
                            const PxgVec3 xij = pos - xj;

                            const float dSq = pxgDot(xij, xij);

                            if (dSq < contactDistanceSq)
                            {
                                const PxgVec3 vj = pxgLoad3(sortedVel[q]);
                                const float w = pxgScWDiffuse(sqrt(dSq), invContactDistance);

                                weightSum += w;
                                velocitySum += vj * w;

                                ++numNeighbors;
                                if (numNeighbors == maxNeighbors)
                                {
                                    done = true;
                                    break;
                                }
                            }
                        }
                    }
                }

        if (weightSum > 0.0f)
            velAvg = velocitySum / weightSum;

        newVel[pi] = float4(velAvg.x, velAvg.y, velAvg.z, float(numNeighbors));
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleCompact

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleCompact(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, PxgVec3 gravity, float dt)
{
    const uint id = activeParticleSystems[groupId.z];

    PxgParticleSystem particleSystem = particleSystems[id];

    const uint bufferIndex = groupId.y;
    if (bufferIndex < particleSystem.mNumDiffuseBuffers)
    {
        PxgParticleDiffuseSimBuffer buffer = particleSystem.mDiffuseSimBuffers[bufferIndex];

        int* numDiffuseParticles = buffer.mNumDiffuseParticles;
        const int numDiffuse = numDiffuseParticles[0];

        const uint pi = groupThreadId.x + groupId.x * blockDimX;
        const uint threadIndexInWarp = groupThreadId.x & 31u;

        if (pi >= uint(numDiffuse))
            return;

        float4* diffusePositionsNew = buffer.mDiffusePositions_LifeTime;
        float4* diffuseVelocitiesNew = buffer.mDiffuseVelocities;

        float4* velAvgs = (float4*)particleSystem.mDiffuseSortedOriginPos_LifeTime;

        float4* diffusePositions = (float4*)particleSystem.mDiffuseSortedPos_LifeTime;
        float4* diffusePositionsOld = (float4*)particleSystem.mDiffuseOriginPos_LifeTime;

        uint* reverseLookup = particleSystem.mDiffuseUnsortedToSortedMapping;

        const uint index = pi + buffer.mStartIndex;
        const uint sortedInd = reverseLookup[index];

        const float4 xi4 = diffusePositions[sortedInd];
        const float4 vi4Old = diffusePositionsOld[index];
        const float4 xiva4 = velAvgs[sortedInd];
        const PxgVec3 pos = pxgLoad3(xi4);
        const PxgVec3 oldPos = pxgLoad3(vi4Old);
        const PxgVec3 velAvg = pxgLoad3(xiva4);

        const float lifeDelta = dt;

        const PxgVec3 vel = (pos - oldPos) * (1.0f / dt);

        // integrate diffuse particle
        PxgVec3 newVel;
        if (xiva4.w < 4.0f)
        {
            // spray (ballistic)
            newVel = vel * (1.0f - buffer.mParams.airDrag * dt);
        }
        else if (xiva4.w < 8.0f)
        {
            // foam
            newVel = velAvg;
        }
        else
        {
            // bubble
            newVel = vel - (1.0f + buffer.mParams.buoyancy) * gravity * dt +
                buffer.mParams.bubbleDrag * (velAvg - vel);
        }

        const float maxVel = particleSystem.mData.mMaxVelocity;
        if (pxgMagnitudeSquared(newVel) > 0.0f)
            newVel = min(pxgMagnitude(newVel), maxVel) * pxgNormalized(newVel);

        const PxgVec3 newPosCorr = pos + (newVel - vel) * dt;
        const PxgVec3 newVelCorr = newVel;

        const float lifeTime = max(xi4.w - lifeDelta, 0.0f);

        const uint res = pxgBallot(lifeTime > 0.0f);

        int offset = 0;

        if (threadIndexInWarp == 0u)
        {
            int* dst = numDiffuseParticles + 1;
            InterlockedAdd(*dst, int(countbits(res)), offset);
        }

        offset = int(pxgShfl(uint(offset), 0u));

        if (lifeTime > 0.0f)
        {
            const uint newIndex = uint(offset) + pxgScWarpScanExclusive(res, threadIndexInWarp);

            diffusePositionsNew[newIndex] = float4(newPosCorr.x, newPosCorr.y, newPosCorr.z, lifeTime);
            diffuseVelocitiesNew[newIndex] = float4(newVelCorr.x, newVelCorr.y, newVelCorr.z, 0.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleCreate

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleCreate(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, float* randomTable, uint randomTableSize,
    float dt)
{
    const uint id = activeParticleSystems[groupId.z];
    PxgParticleSystem particleSystem = particleSystems[id];

    const uint bufferIndex = groupId.y;
    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        PxgParticleSimBuffer buffer = particleSystem.mParticleSimBuffers[bufferIndex];

        const uint diffuseParticleBufferIndex = buffer.mDiffuseParticleBufferIndex;

        if (diffuseParticleBufferIndex == 0xffffffffu)
            return;

        PxgParticleSystemData data = particleSystem.mData;

        const uint pi = groupThreadId.x + groupId.x * blockDimX;

        const uint numParticles = buffer.mNumActiveParticles;

        if (pi >= numParticles)
            return;

        PxgParticleDiffuseSimBuffer diffuseBuffer =
            particleSystem.mDiffuseSimBuffers[diffuseParticleBufferIndex];

        if (diffuseBuffer.mMaxNumParticles == 0u)
            return;

        float4* sortedPose = (float4*)particleSystem.mSortedPositions_InvMass;
        float4* sortedVel = (float4*)particleSystem.mSortedVelocities;
        uint* phases = particleSystem.mSortedPhaseArray;
        float2* potentials = (float2*)particleSystem.mDiffusePotentials;

        float4* diffusePositionsNew = diffuseBuffer.mDiffusePositions_LifeTime;
        float4* diffuseVelocitiesNew = diffuseBuffer.mDiffuseVelocities;

        int* numDiffuseParticles = diffuseBuffer.mNumDiffuseParticles;

        uint* reverseLookup = particleSystem.mUnsortedToSortedMapping;
        const uint offset = particleSystem.mParticleBufferRunsum[bufferIndex];

        const uint sortedInd = reverseLookup[pi + offset];
        const float2 ptnts = potentials[sortedInd];
        const float threshold = diffuseBuffer.mParams.threshold;
        const uint phase = phases[sortedInd];

        if ((phase & PXG_SC_PARTICLE_PHASE_FLUID) == 0u)
            return;

        const float4 vi4 = sortedVel[sortedInd];

        // Kinetic energy + pressure
        const float kineticEnergy = pxgScDot3(vi4, vi4) * diffuseBuffer.mParams.kineticEnergyWeight;
        const float divergence = diffuseBuffer.mParams.divergenceWeight * ptnts.x;
        const float pressure = diffuseBuffer.mParams.pressureWeight * ptnts.y;
        const float intensity = pressure - divergence + kineticEnergy;

        const float r0 = randomTable[(sortedInd + 0u) % randomTableSize];

        if (r0 * intensity > threshold)
        {
            const float4 xi4 = sortedPose[sortedInd];

            int newIndex = 0;
            int* dst = numDiffuseParticles + 1;
            InterlockedAdd(*dst, 1, newIndex);

            if (uint(newIndex) < diffuseBuffer.mMaxNumParticles)
            {
                const PxgVec3 xi = pxgLoad3(xi4);
                const PxgVec3 vi = pxgLoad3(vi4);

                const float r1 = randomTable[(sortedInd + 1u) % randomTableSize];
                const float r2 = randomTable[(sortedInd + 2u) % randomTableSize];
                const float r3 = randomTable[(sortedInd + 3u) % randomTableSize];

                const float lifeMin = 1.0f;
                const float lifeMax = diffuseBuffer.mParams.lifetime;
                const float lifeScale = min(intensity / threshold, 1.0f) * r1;
                const float lifetime = lifeMin + lifeScale * (lifeMax - lifeMin);

                const PxgVec3 q = xi - r2 * vi * dt + pxgVec3(r1, r2, r3) * data.mRestOffset * 0.25f;

                diffusePositionsNew[newIndex] = float4(q.x, q.y, q.z, lifetime);
                diffuseVelocitiesNew[newIndex] = float4(vi.x, vi.y, vi.z, 0.0f);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleCopy

#if !PXG_WGSL
[shader("compute")]
[numthreads(1, 1, 1)]
void ps_diffuseParticleCopy(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, uint count)
{
    const uint id = activeParticleSystems[groupId.z];
    PxgParticleSystem particleSystem = particleSystems[id];

    const uint numDiffuseBuffers = particleSystem.mNumDiffuseBuffers;

    const uint bufferIndex = groupId.y;
    if (bufferIndex < numDiffuseBuffers)
    {
        PxgParticleDiffuseSimBuffer diffuseBuffer = particleSystem.mDiffuseSimBuffers[bufferIndex];

        int* numDiffuseParticles = diffuseBuffer.mNumDiffuseParticles;
        const uint numDiffuse = min(int(diffuseBuffer.mMaxNumParticles), numDiffuseParticles[1]);
        *diffuseBuffer.mNumActiveDiffuseParticles = int(numDiffuse); // pinned memory
        numDiffuseParticles[0] = int(numDiffuse);
        numDiffuseParticles[1] = 0;
    }
}
#endif

// ---------------------------------------------------------------------------
// ps_diffuseParticleSum

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void ps_diffuseParticleSum(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgParticleSystem* particleSystems, uint* activeParticleSystems, uint count)
{
    const uint id = activeParticleSystems[groupId.x];
    PxgParticleSystem particleSystem = particleSystems[id];

    const uint numDiffuseBuffers = particleSystem.mNumDiffuseBuffers;

    uint totalDiffuse = 0u;
    for (uint i = groupThreadId.x; i < numDiffuseBuffers; i += PXG_WARP_SIZE)
    {
        PxgParticleDiffuseSimBuffer diffuseBuffer = particleSystem.mDiffuseSimBuffers[i];
        totalDiffuse += uint(diffuseBuffer.mNumDiffuseParticles[0]);
    }

    totalDiffuse = pxgWarpReductionAdd(totalDiffuse);

    if (groupThreadId.x == 0u)
        *particleSystem.mNumDiffuseParticles = int(totalDiffuse);
}
#endif

#if PXG_WGSL
// PxDiffuseParticleParams (40 B) in host layout.
struct PxDiffuseParticleParamsWgsl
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
    uint useAccurateVelocity;
};

PxDiffuseParticleParamsWgsl pxgArenaLdDiffuseParticleParamsWgsl(uint w)
{
    PxDiffuseParticleParamsWgsl d;
    d.threshold = pxgArenaF(w + 0u);
    d.lifetime = pxgArenaF(w + 4u);
    d.airDrag = pxgArenaF(w + 8u);
    d.bubbleDrag = pxgArenaF(w + 12u);
    d.buoyancy = pxgArenaF(w + 16u);
    d.kineticEnergyWeight = pxgArenaF(w + 20u);
    d.pressureWeight = pxgArenaF(w + 24u);
    d.divergenceWeight = pxgArenaF(w + 28u);
    d.collisionDecay = pxgArenaF(w + 32u);
    d.useAccurateVelocity = pxgArenaU(w + 36u);
    return d;
}

// PxgParticleDiffuseSimBuffer (88 B: params + five pointers + two uints).
struct PxgParticleDiffuseSimBufferWgsl
{
    PxDiffuseParticleParamsWgsl mParams;
    uint mDiffusePositions_LifeTime;
    uint mDiffuseVelocities;
    uint mMaxNumParticles;
    uint mNumDiffuseParticles;
    uint mNumActiveDiffuseParticles;
    uint mStartIndex;
    uint mFlags;
};

PxgParticleDiffuseSimBufferWgsl pxgArenaLdParticleDiffuseSimBufferWgsl(uint w)
{
    PxgParticleDiffuseSimBufferWgsl d;
    d.mParams = pxgArenaLdDiffuseParticleParamsWgsl(w + 0u);
    d.mDiffusePositions_LifeTime = pxgArenaU(w + 40u);
    d.mDiffuseVelocities = pxgArenaU(w + 48u);
    d.mMaxNumParticles = pxgArenaU(w + 56u);
    d.mNumDiffuseParticles = pxgArenaU(w + 64u);
    d.mNumActiveDiffuseParticles = pxgArenaU(w + 72u);
    d.mStartIndex = pxgArenaU(w + 80u);
    d.mFlags = pxgArenaU(w + 84u);
    return d;
}

static const uint PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE = 88u;

[shader("compute")]
[numthreads(1024, 1, 1)]
void ps_updateUnsortedDiffuseArrayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems)
{
    const uint particleId = pxgArenaU(activeParticleSystems + groupId.z * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + particleId * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint bufferIndex = groupId.y;

    if (bufferIndex < particleSystem.mNumDiffuseBuffers)
    {
        const uint threadIndexInWarp = groupThreadId.x & 31u;

        const uint unsortedPositions = particleSystem.mDiffusePosition_LifeTime;
        const uint unsortedVels = particleSystem.mDiffuseVelocity;

        uint localSum = 0u;

        for (uint i = threadIndexInWarp; i < bufferIndex; i += PXG_WARP_SIZE)
        {
            const PxgParticleDiffuseSimBufferWgsl sb =
                pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
                    i * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);
            localSum += pxgArenaU(sb.mNumDiffuseParticles);
        }

        const uint bufferOffset = pxgWarpReductionAdd(localSum);

        const PxgParticleDiffuseSimBufferWgsl buffer =
            pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
                bufferIndex * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);

        const int numDiffuseParticles = int(pxgArenaU(buffer.mNumDiffuseParticles));

        const uint particles = buffer.mDiffusePositions_LifeTime;
        const uint vels = buffer.mDiffuseVelocities;

        const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;
        if (globalThreadIndex >= uint(numDiffuseParticles))
            return;

        if (globalThreadIndex == 0u)
            pxgArenaSetU(particleSystem.mDiffuseSimBuffers + bufferIndex * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE + 80u,
                bufferOffset);

        const uint ind = bufferOffset + globalThreadIndex;
        pxgArenaStFloat4(unsortedPositions + ind * 16u, pxgArenaLdFloat4(particles + globalThreadIndex * 16u));
        pxgArenaStFloat4(unsortedVels + ind * 16u, pxgArenaLdFloat4(vels + globalThreadIndex * 16u));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleOneWayCollision(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint count)
{
    const uint id = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint pi = groupThreadId.x + groupId.x * blockDimX;

    const uint numParticles = pxgArenaU(particleSystem.mNumDiffuseParticles);

    if (pi >= numParticles)
        return;

    const uint newPos = particleSystem.mDiffuseSortedPos_LifeTime;

    const uint contacts = particleSystem.mDiffuseOneWayContactInfos;
    const uint contactCounts = particleSystem.mDiffuseOneWayContactCount;

    const uint scratchSlot = pxgDiffuseContactCountSlot(particleSystems, id, pi);
    const uint contactCount = min(PXG_SC_MAX_STATIC_CONTACTS_PER_PARTICLE, pxgScratchLoadU(scratchSlot));

    if (contactCount != 0u)
    {
        const float4 orig4 = pxgArenaLdFloat4(newPos + pi * 16u);
        const PxgVec3 initPos = pxgLoad3(orig4);
        PxgVec3 posCorr = initPos;
        for (uint c = 0u, offset = pi; c < contactCount; ++c, offset += numParticles)
        {
            const float4 contact = pxgArenaLdFloat4(contacts + offset * 16u);

            const PxgVec3 surfaceNormal = pxgLoad3(contact);
            const float sep = contact.w + pxgDot(surfaceNormal, posCorr - initPos);
            if (sep < 0.0f)
            {
                posCorr -= surfaceNormal * sep;
            }
        }

        pxgArenaStFloat4(newPos + pi * 16u, float4(posCorr.x, posCorr.y, posCorr.z, orig4.w));
        pxgScratchSetU(scratchSlot, 0u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleUpdatePBF(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, PxgVec3 gravity, float dt)
{
    if (groupThreadId.x == 0u)
    {
        pxgScDiffuseOffset[0] = 0;
        pxgScDiffuseOffset[1] = -1;
        pxgScDiffuseOffset[2] = 1;
    }

    const uint id = pxgArenaU(activeParticleSystems + groupId.y * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    GroupMemoryBarrierWithGroupSync();

    {
        const int numDiffuse = pxgArenaI(particleSystem.mNumDiffuseParticles);

        const uint pi = groupThreadId.x + groupId.x * blockDimX;

        if (pi >= uint(numDiffuse))
            return;

        const uint cellStarts = particleSystem.mCellStart;
        const uint cellEnds = particleSystem.mCellEnd;

        const uint sortedPose = particleSystem.mSortedPositions_InvMass;
        const uint sortedVel = particleSystem.mSortedVelocities;

        const uint diffusePositions = particleSystem.mDiffuseSortedPos_LifeTime;

        const uint newVel = particleSystem.mDiffuseSortedOriginPos_LifeTime;

        const float4 xi4 = pxgArenaLdFloat4(diffusePositions + pi * 16u);
        const PxgVec3 pos = pxgLoad3(xi4);

        PxgVec3 velAvg = pxgVec3Zero();
        uint numNeighbors = 0u;

        const float cellWidth = particleSystem.mCommonData.mGridCellWidth;
        const float contactDistanceSq = particleSystem.mCommonData.mParticleContactDistanceSq;
        const float invContactDistance = particleSystem.mCommonData.mParticleContactDistanceInv;
        const int3 gridPos = pxgCalcGridPos(xi4, cellWidth);
        const uint3 gridSize = uint3(particleSystem.mCommonData.mGridSizeX,
            particleSystem.mCommonData.mGridSizeY,
            particleSystem.mCommonData.mGridSizeZ);

        float weightSum = 0.0f;
        PxgVec3 velocitySum = pxgVec3Zero();

        const uint maxNeighbors = 16u;

        const uint end =
            (particleSystem.mData.mFlags & PXG_SC_PARTICLE_FULL_DIFFUSE_ADVECTION) != 0u ? 3u : 1u;

        bool done = false;
        for (int z = 0; z < int(end) && !done; ++z)
            for (int y = 0; y < int(end) && !done; ++y)
                for (int x = 0; x < int(end) && !done; ++x)
                {
                    const int3 neighbourPos = int3(gridPos.x + pxgScDiffuseOffset[x],
                        gridPos.y + pxgScDiffuseOffset[y], gridPos.z + pxgScDiffuseOffset[z]);
                    const uint gridHash = pxgCalcGridHash(neighbourPos, gridSize);
                    const uint startIndex = pxgArenaU(cellStarts + gridHash * 4u);

                    if (startIndex != PXG_SC_EMPTY_CELL)
                    {
                        const uint endIndex = pxgArenaU(cellEnds + gridHash * 4u);
                        for (uint q = startIndex; q < endIndex; ++q)
                        {
                            const PxgVec3 xj = pxgLoad3(pxgArenaLdFloat4(sortedPose + q * 16u));
                            const PxgVec3 xij = pos - xj;

                            const float dSq = pxgDot(xij, xij);

                            if (dSq < contactDistanceSq)
                            {
                                const PxgVec3 vj = pxgLoad3(pxgArenaLdFloat4(sortedVel + q * 16u));
                                const float w = pxgScWDiffuse(sqrt(dSq), invContactDistance);

                                weightSum += w;
                                velocitySum += vj * w;

                                ++numNeighbors;
                                if (numNeighbors == maxNeighbors)
                                {
                                    done = true;
                                    break;
                                }
                            }
                        }
                    }
                }

        if (weightSum > 0.0f)
            velAvg = velocitySum / weightSum;

        pxgArenaStFloat4(newVel + pi * 16u, float4(velAvg.x, velAvg.y, velAvg.z, float(numNeighbors)));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleCompact(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, PxgVec3 gravity, float dt)
{
    const uint id = pxgArenaU(activeParticleSystems + groupId.z * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint bufferIndex = groupId.y;
    const uint pi = groupThreadId.x + groupId.x * blockDimX;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    bool active = bufferIndex < particleSystem.mNumDiffuseBuffers;
    PxgParticleDiffuseSimBufferWgsl buffer;
    uint numDiffuseParticles = 0u;
    if (active)
    {
        buffer = pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
            bufferIndex * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);
        numDiffuseParticles = buffer.mNumDiffuseParticles;
        const int numDiffuse = int(pxgArenaU(numDiffuseParticles));
        active = (pi < uint(numDiffuse));
    }

    uint diffusePositionsNew = 0u;
    uint diffuseVelocitiesNew = 0u;
    PxgVec3 newPosCorr = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 newVelCorr = pxgVec3(0.0f, 0.0f, 0.0f);
    float lifeTime = 0.0f;

    if (active)
    {
        diffusePositionsNew = buffer.mDiffusePositions_LifeTime;
        diffuseVelocitiesNew = buffer.mDiffuseVelocities;

        const uint velAvgs = particleSystem.mDiffuseSortedOriginPos_LifeTime;
        const uint diffusePositions = particleSystem.mDiffuseSortedPos_LifeTime;
        const uint diffusePositionsOld = particleSystem.mDiffuseOriginPos_LifeTime;
        const uint reverseLookup = particleSystem.mDiffuseUnsortedToSortedMapping;

        const uint index = pi + buffer.mStartIndex;
        const uint sortedInd = pxgArenaU(reverseLookup + index * 4u);

        const float4 xi4 = pxgArenaLdFloat4(diffusePositions + sortedInd * 16u);
        const float4 vi4Old = pxgArenaLdFloat4(diffusePositionsOld + index * 16u);
        const float4 xiva4 = pxgArenaLdFloat4(velAvgs + sortedInd * 16u);
        const PxgVec3 pos = pxgLoad3(xi4);
        const PxgVec3 oldPos = pxgLoad3(vi4Old);
        const PxgVec3 velAvg = pxgLoad3(xiva4);

        const float lifeDelta = dt;
        const PxgVec3 vel = (pos - oldPos) * (1.0f / dt);

        PxgVec3 newVel;
        if (xiva4.w < 4.0f)
        {
            newVel = vel * (1.0f - buffer.mParams.airDrag * dt);
        }
        else if (xiva4.w < 8.0f)
        {
            newVel = velAvg;
        }
        else
        {
            newVel = vel - (1.0f + buffer.mParams.buoyancy) * gravity * dt +
                buffer.mParams.bubbleDrag * (velAvg - vel);
        }

        const float maxVel = particleSystem.mData.mMaxVelocity;
        if (pxgMagnitudeSquared(newVel) > 0.0f)
            newVel = min(pxgMagnitude(newVel), maxVel) * pxgNormalized(newVel);

        newPosCorr = pos + (newVel - vel) * dt;
        newVelCorr = newVel;
        lifeTime = max(xi4.w - lifeDelta, 0.0f);
    }

    const bool keep = active && (lifeTime > 0.0f);
    const uint res = pxgBallot(keep);

    int offset = 0;

    if (threadIndexInWarp == 0u && res != 0u)
    {
        const uint add = countbits(res);
        offset = int(pxgScratchAtomicAddU(16u + id * 64u + bufferIndex, add));
    }

    offset = int(pxgShfl(uint(offset), 0u));

    if (keep)
    {
        const uint newIndex = uint(offset) + pxgScWarpScanExclusive(res, threadIndexInWarp);

        pxgArenaStFloat4(diffusePositionsNew + newIndex * 16u,
            float4(newPosCorr.x, newPosCorr.y, newPosCorr.z, lifeTime));
        pxgArenaStFloat4(diffuseVelocitiesNew + newIndex * 16u,
            float4(newVelCorr.x, newVelCorr.y, newVelCorr.z, 0.0f));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ps_diffuseParticleCreate(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint randomTable, uint randomTableSize, float dt)
{
    const uint id = pxgArenaU(activeParticleSystems + groupId.z * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint bufferIndex = groupId.y;
    if (bufferIndex < particleSystem.mCommonData.mNumParticleBuffers)
    {
        const PxgParticleSimBufferWgsl buffer =
            pxgArenaLdParticleSimBufferWgsl(particleSystem.mParticleSimBuffers + bufferIndex * 48u);

        const uint diffuseParticleBufferIndex = buffer.mDiffuseParticleBufferIndex;

        if (diffuseParticleBufferIndex == 0xffffffffu)
            return;

        const PxgParticleSystemDataWgsl data = particleSystem.mData;

        const uint pi = groupThreadId.x + groupId.x * blockDimX;

        const uint numParticles = buffer.mNumActiveParticles;

        if (pi >= numParticles)
            return;

        const PxgParticleDiffuseSimBufferWgsl diffuseBuffer =
            pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
                diffuseParticleBufferIndex * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);

        if (diffuseBuffer.mMaxNumParticles == 0u)
            return;

        const uint sortedPose = particleSystem.mSortedPositions_InvMass;
        const uint sortedVel = particleSystem.mSortedVelocities;
        const uint phases = particleSystem.mSortedPhaseArray;
        const uint potentials = particleSystem.mDiffusePotentials;

        const uint diffusePositionsNew = diffuseBuffer.mDiffusePositions_LifeTime;
        const uint diffuseVelocitiesNew = diffuseBuffer.mDiffuseVelocities;

        const uint numDiffuseParticles = diffuseBuffer.mNumDiffuseParticles;

        const uint reverseLookup = particleSystem.mUnsortedToSortedMapping;
        const uint offset = pxgArenaU(particleSystem.mParticleBufferRunsum + bufferIndex * 4u);

        const uint sortedInd = pxgArenaU(reverseLookup + (pi + offset) * 4u);
        const float2 ptnts = pxgArenaLdFloat2(potentials + sortedInd * 8u);
        const float threshold = diffuseBuffer.mParams.threshold;
        const uint phase = pxgArenaU(phases + sortedInd * 4u);

        if ((phase & PXG_SC_PARTICLE_PHASE_FLUID) == 0u)
            return;

        const float4 vi4 = pxgArenaLdFloat4(sortedVel + sortedInd * 16u);

        const float kineticEnergy = pxgScDot3(vi4, vi4) * diffuseBuffer.mParams.kineticEnergyWeight;
        const float divergence = diffuseBuffer.mParams.divergenceWeight * ptnts.x;
        const float pressure = diffuseBuffer.mParams.pressureWeight * ptnts.y;
        const float intensity = pressure - divergence + kineticEnergy;

        const float r0 = pxgArenaF(randomTable + ((sortedInd + 0u) % randomTableSize) * 4u);

        if (r0 * intensity > threshold)
        {
            const float4 xi4 = pxgArenaLdFloat4(sortedPose + sortedInd * 16u);

            const int newIndex = int(pxgScratchAtomicAddU(16u + id * 64u + diffuseParticleBufferIndex, 1u));

            if (uint(newIndex) < diffuseBuffer.mMaxNumParticles)
            {
                const PxgVec3 xi = pxgLoad3(xi4);
                const PxgVec3 vi = pxgLoad3(vi4);

                const float r1 = pxgArenaF(randomTable + ((sortedInd + 1u) % randomTableSize) * 4u);
                const float r2 = pxgArenaF(randomTable + ((sortedInd + 2u) % randomTableSize) * 4u);
                const float r3 = pxgArenaF(randomTable + ((sortedInd + 3u) % randomTableSize) * 4u);

                const float lifeMin = 1.0f;
                const float lifeMax = diffuseBuffer.mParams.lifetime;
                const float lifeScale = min(intensity / threshold, 1.0f) * r1;
                const float lifetime = lifeMin + lifeScale * (lifeMax - lifeMin);

                const PxgVec3 q = xi - r2 * vi * dt + pxgVec3(r1, r2, r3) * data.mRestOffset * 0.25f;

                pxgArenaStFloat4(diffusePositionsNew + uint(newIndex) * 16u,
                    float4(q.x, q.y, q.z, lifetime));
                pxgArenaStFloat4(diffuseVelocitiesNew + uint(newIndex) * 16u,
                    float4(vi.x, vi.y, vi.z, 0.0f));
            }
        }
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ps_diffuseParticleCopy(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint count)
{
    const uint id = pxgArenaU(activeParticleSystems + groupId.z * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numDiffuseBuffers = particleSystem.mNumDiffuseBuffers;

    const uint bufferIndex = groupId.y;
    if (bufferIndex < numDiffuseBuffers)
    {
        const PxgParticleDiffuseSimBufferWgsl diffuseBuffer =
            pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
                bufferIndex * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);

        const uint numDiffuseParticles = diffuseBuffer.mNumDiffuseParticles;
        const uint rawDiffuse = pxgScratchAtomicExchangeU(16u + id * 64u + bufferIndex, 0u);
        const uint numDiffuse = min(diffuseBuffer.mMaxNumParticles, rawDiffuse);
        pxgArenaSetI(diffuseBuffer.mNumActiveDiffuseParticles, int(numDiffuse));
        pxgArenaSetI(numDiffuseParticles, int(numDiffuse));
        pxgArenaSetI(numDiffuseParticles + 4u, 0);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void ps_diffuseParticleSum(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint activeParticleSystems, uint count)
{
    const uint id = pxgArenaU(activeParticleSystems + groupId.x * 4u);
    const PxgParticleSystemWgsl particleSystem =
        pxgArenaLdParticleSystemWgsl(particleSystems + id * PXG_SC_PARTICLE_SYSTEM_STRIDE);

    const uint numDiffuseBuffers = particleSystem.mNumDiffuseBuffers;

    uint totalDiffuse = 0u;
    for (uint i = groupThreadId.x; i < numDiffuseBuffers; i += PXG_WARP_SIZE)
    {
        const PxgParticleDiffuseSimBufferWgsl diffuseBuffer =
            pxgArenaLdParticleDiffuseSimBufferWgsl(particleSystem.mDiffuseSimBuffers +
                i * PXG_SC_DIFFUSE_SIM_BUFFER_STRIDE);
        totalDiffuse += pxgArenaU(diffuseBuffer.mNumDiffuseParticles);
    }

    totalDiffuse = pxgWarpReductionAdd(totalDiffuse);

    if (groupThreadId.x == 0u)
        pxgArenaSetI(particleSystem.mNumDiffuseParticles, int(totalDiffuse));
}
#endif
