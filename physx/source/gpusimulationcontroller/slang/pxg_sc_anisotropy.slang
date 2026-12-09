// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/anisotropy.cu
// (5 entry points).
//
// The file-scope `__device__` helpers (PxLoad3/PxLoad4, cube, Wa, Lerp,
// Clamp) are local to this translation unit and keep their reference names
// with a `pxgSc` prefix.

#include "pxg_sc_runtime.slang"

float pxgScCube(float x) { return x * x * x; }

float pxgScWa(float x, float invr) { return 1.0f - pxgScCube(x * invr); }

PxVec3 pxgScLerp(PxVec3 start, PxVec3 end, float t) { return start + (end - start) * t; }

PxVec3 pxgScClamp(PxVec3 a, float s, float t)
{
    return pxgVec3(min(t, max(s, a.x)), min(t, max(s, a.y)), min(t, max(s, a.z)));
}

// Smooths particle positions in a fluid by moving them closer to the weighted
// average position of their local neighborhood.
#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void smoothPositionsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxGpuParticleSystem* particleSystems, uint id, PxSmoothedPositionData* smoothingDataPerParticleSystem)
{
    PxGpuParticleSystem particleSystem = particleSystems[id];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    PxSmoothedPositionData data = smoothingDataPerParticleSystem[id];
    const float smoothing = data.mSmoothing;

    float4* sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    uint* phases = particleSystem.mSortedPhaseArray;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    uint* gridParticleIndices = particleSystem.mSortedToUnsortedMapping;

    float4* smoothPosOrig = (float4*)data.mPositions;

    const uint globalThreadIdx = groupId.x * blockDimX + groupThreadId.x;

    if (globalThreadIdx >= numParticles)
        return;

    const uint p = globalThreadIdx;
    const uint origIdx = gridParticleIndices[globalThreadIdx];

    const PxVec4 xi4 = pxgLoad4(sortedNewPositions[p]);

    if (!pxgGetFluid(phases[p]))
    {
        const PxVec4 x = pxgLoad4(sortedNewPositions[p]);
        smoothPosOrig[origIdx] = float4(x.x, x.y, x.z, x.w);
        return;
    }

    PxVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

    const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (uint i = 0, offset = p; i < contactCount; ++i, offset += numParticles)
    {
        const uint q = collisionIndex[offset];
        if (pxgGetFluid(phases[q]))
        {
            const PxVec3 xj = pxgLoad3(sortedNewPositions[q]);
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                ws += w;
                xs += xj * w;
            }
        }
    }

    if (ws > 0.0f)
    {
        const float f = 4.0f * pxgScWa(particleSystem.mCommonData.mParticleContactDistance * 0.5f,
            particleSystem.mCommonData.mParticleContactDistanceInv);
        const float smooth = min(1.0f, ws / f) * smoothing;
        xs = xs / ws;
        xi = pxgScLerp(xi, xs, smooth);
    }

    smoothPosOrig[origIdx] = float4(xi.x, xi.y, xi.z, xi4.w);
}

// Calculates Eigen-decomposition of the particle covariance matrix according
// to "Reconstructing Surfaces of Particle-Based Fluids Using Anisotropic
// Kernels".
[shader("compute")]
[numthreads(256, 1, 1)]
void calculateAnisotropyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxGpuParticleSystem* particleSystems, uint id, PxAnisotropyData* anisotropyDataPerParticleSystem)
{
    PxGpuParticleSystem particleSystem = particleSystems[id];

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    float4* sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    uint* phases = particleSystem.mSortedPhaseArray;
    uint* collisionIndex = particleSystem.mCollisionIndex;
    uint* gridParticleIndices = particleSystem.mSortedToUnsortedMapping;

    const PxAnisotropyData anisotropyData = anisotropyDataPerParticleSystem[id];
    float4* q1 = (float4*)anisotropyData.mAnisotropy_q1;
    float4* q2 = (float4*)anisotropyData.mAnisotropy_q2;
    float4* q3 = (float4*)anisotropyData.mAnisotropy_q3;

    const uint globalThreadIdx = groupId.x * blockDimX + groupThreadId.x;

    if (globalThreadIdx >= numParticles)
        return;

    const uint p = globalThreadIdx;
    const uint origIdx = gridParticleIndices[globalThreadIdx];

    if (!pxgGetFluid(phases[p]))
    {
        const float r = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
        q1[origIdx] = float4(1.0f, 0.0f, 0.0f, r);
        q2[origIdx] = float4(0.0f, 1.0f, 0.0f, r);
        q3[origIdx] = float4(0.0f, 0.0f, 1.0f, r);
        return;
    }

    const PxVec3 xi = pxgLoad3(sortedNewPositions[p]);

    const uint contactCount = particleSystem.mParticleSelfCollisionCount[p];

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;

    uint nextQ = 0u;
    uint nextNextQ = 0u;
    PxVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    uint nextPhase = 0u;

    uint offset = p;

    if (contactCount > 0u)
    {
        nextQ = collisionIndex[offset];
        xj4Next = pxgLoad4(sortedNewPositions[nextQ]);
        nextPhase = phases[nextQ];

        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextNextQ = collisionIndex[offset];
        offset += numParticles;
    }

    for (uint i = 0; i < contactCount; ++i, offset += numParticles)
    {
        const PxVec4 xj4 = xj4Next;
        const uint phase2 = nextPhase;

        if ((i + 1u) < contactCount)
        {
            xj4Next = pxgLoad4(sortedNewPositions[nextNextQ]);
            nextPhase = phases[nextNextQ];

            nextQ = nextNextQ;

            if ((i + 2u) < contactCount)
                nextNextQ = collisionIndex[offset];
        }
        if (pxgGetFluid(phase2))
        {
            const PxVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                ws += w;
                xs += xj * w;
            }
        }
    }

    if (ws == 0.0f)
    {
        const float r = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
        q1[origIdx] = float4(1.0f, 0.0f, 0.0f, r);
        q2[origIdx] = float4(0.0f, 1.0f, 0.0f, r);
        q3[origIdx] = float4(0.0f, 0.0f, 1.0f, r);
        return;
    }

    const float invWs = 1.0f / ws;
    xs = xs * invWs;

    PxMat33 covariance = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());

    offset = p;

    if (contactCount > 0u)
    {
        nextQ = collisionIndex[offset];
        xj4Next = pxgLoad4(sortedNewPositions[nextQ]);
        nextPhase = phases[nextQ];

        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextNextQ = collisionIndex[offset];
        offset += numParticles;
    }

    for (uint i = 0; i < contactCount; ++i, offset += numParticles)
    {
        const PxVec4 xj4 = xj4Next;
        const uint phase2 = nextPhase;

        if ((i + 1u) < contactCount)
        {
            xj4Next = pxgLoad4(sortedNewPositions[nextNextQ]);
            nextPhase = phases[nextNextQ];

            nextQ = nextNextQ;

            if ((i + 2u) < contactCount)
                nextNextQ = collisionIndex[offset];
        }
        if (pxgGetFluid(phase2))
        {
            const PxVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                const PxVec3 xjs = xj - xs;
                covariance += pxgMat33Outer(w * xjs, xjs);
            }
        }
    }

    covariance *= invWs;

    PxMat33 r;
    pxgEigenDecomposition(covariance, r);

    pxgMat33SetElem(covariance, 0, 0, max(pxgMat33Elem(covariance, 0, 0), 0.0f));
    pxgMat33SetElem(covariance, 1, 1, max(pxgMat33Elem(covariance, 1, 1), 0.0f));
    pxgMat33SetElem(covariance, 2, 2, max(pxgMat33Elem(covariance, 2, 2), 0.0f));

    PxVec3 lambda = pxgVec3(sqrt(pxgMat33Elem(covariance, 0, 0)), sqrt(pxgMat33Elem(covariance, 1, 1)),
        sqrt(pxgMat33Elem(covariance, 2, 2)));

    const float ks = anisotropyData.mAnisotropy;
    const float kmin = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
    const float kmax = anisotropyData.mAnisotropyMax * particleSystem.mCommonData.mParticleContactDistance;

    lambda = lambda * ks;
    lambda = pxgScClamp(lambda, kmin, kmax);

    q1[origIdx] = float4(r.column0.x, r.column0.y, r.column0.z, lambda.x);
    q2[origIdx] = float4(r.column1.x, r.column1.y, r.column1.z, lambda.y);
    q3[origIdx] = float4(r.column2.x, r.column2.y, r.column2.z, lambda.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void anisotropyKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* deviceParticlePos, uint* sortedToOriginalParticleIndex, uint* sortedParticleToSubgrid,
    uint maxNumSubgrids, uint* subgridNeighbors, uint* subgridEndIndices, int numParticles, uint* phases,
    uint validPhaseMask, float4* q1, float4* q2, float4* q3, float anisotropy, float anisotropyMin,
    float anisotropyMax, float particleContactDistance)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= numParticles)
        return;

    const int pNr = int(sortedToOriginalParticleIndex[threadIndex]);

    const uint subgridIndex = sortedParticleToSubgrid[threadIndex];
    if (subgridIndex >= maxNumSubgrids || (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u)))
    {
        const float r = anisotropyMin * particleContactDistance;
        q1[pNr] = float4(1.0f, 0.0f, 0.0f, r);
        q2[pNr] = float4(0.0f, 1.0f, 0.0f, r);
        q3[pNr] = float4(0.0f, 0.0f, 1.0f, r);
        return;
    }

    const PxVec3 xi = pxgLoad3(deviceParticlePos[pNr]);

    const float particleContactDistanceSq = particleContactDistance * particleContactDistance;
    const float particleContactDistanceInv = 1.0f / particleContactDistance;

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffset(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(subgridEndIndices[n - 1u]);
                const int end = int(subgridEndIndices[n]);
                for (int i = start; i < end; ++i)
                {
                    const int j = int(sortedToOriginalParticleIndex[i]);
                    if (phases != 0 && !((phases[j] & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(deviceParticlePos[j]);

                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        ws += w;
                        xs += xj * w;
                    }
                }
            }
        }
    }

    if (ws == 0.0f)
    {
        const float r = anisotropyMin * particleContactDistance;
        q1[pNr] = float4(1.0f, 0.0f, 0.0f, r);
        q2[pNr] = float4(0.0f, 1.0f, 0.0f, r);
        q3[pNr] = float4(0.0f, 0.0f, 1.0f, r);
        return;
    }

    const float invWs = 1.0f / ws;
    xs = xs * invWs;

    PxMat33 covariance = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());

    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffset(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(subgridEndIndices[n - 1u]);
                const int end = int(subgridEndIndices[n]);
                for (int i = start; i < end; ++i)
                {
                    const int j = int(sortedToOriginalParticleIndex[i]);
                    if (phases != 0 && !((phases[j] & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(deviceParticlePos[j]);
                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        const PxVec3 xjs = xj - xs;
                        covariance += pxgMat33Outer(w * xjs, xjs);
                    }
                }
            }
        }
    }

    covariance *= invWs;

    PxMat33 r;
    pxgEigenDecomposition(covariance, r);

    pxgMat33SetElem(covariance, 0, 0, max(pxgMat33Elem(covariance, 0, 0), 0.0f));
    pxgMat33SetElem(covariance, 1, 1, max(pxgMat33Elem(covariance, 1, 1), 0.0f));
    pxgMat33SetElem(covariance, 2, 2, max(pxgMat33Elem(covariance, 2, 2), 0.0f));

    PxVec3 lambda = pxgVec3(sqrt(pxgMat33Elem(covariance, 0, 0)), sqrt(pxgMat33Elem(covariance, 1, 1)),
        sqrt(pxgMat33Elem(covariance, 2, 2)));

    const float ks = anisotropy;
    const float kmin = anisotropyMin * particleContactDistance;
    const float kmax = anisotropyMax * particleContactDistance;

    lambda = lambda * ks;
    lambda = pxgScClamp(lambda, kmin, kmax);

    q1[pNr] = float4(r.column0.x, r.column0.y, r.column0.z, lambda.x);
    q2[pNr] = float4(r.column1.x, r.column1.y, r.column1.z, lambda.y);
    q3[pNr] = float4(r.column2.x, r.column2.y, r.column2.z, lambda.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void smoothPositionsKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    float4* deviceParticlePos, uint* sortedToOriginalParticleIndex, uint* sortedParticleToSubgrid,
    uint maxNumSubgrids, uint* subgridNeighbors, uint* subgridEndIndices, int numParticles, uint* phases,
    uint validPhaseMask, float4* smoothPos, float smoothing, float particleContactDistance)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= numParticles)
        return;

    const int pNr = int(sortedToOriginalParticleIndex[threadIndex]);
    const float4 xi4 = deviceParticlePos[pNr];

    const uint subgridIndex = sortedParticleToSubgrid[threadIndex];
    if (subgridIndex >= maxNumSubgrids || (phases != 0 && !((phases[pNr] & validPhaseMask) != 0u)))
    {
        smoothPos[pNr] = xi4;
        return;
    }

    PxVec3 xi = pxgLoad3(deviceParticlePos[pNr]);

    const float particleContactDistanceSq = particleContactDistance * particleContactDistance;
    const float particleContactDistanceInv = 1.0f / particleContactDistance;

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffset(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(subgridEndIndices[n - 1u]);
                const int end = int(subgridEndIndices[n]);
                for (int i = start; i < end; ++i)
                {
                    const int j = int(sortedToOriginalParticleIndex[i]);
                    if (phases != 0 && !((phases[j] & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(deviceParticlePos[j]);

                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        ws += w;
                        xs += xj * w;
                    }
                }
            }
        }
    }

    if (ws > 0.0f)
    {
        const float f = 4.0f * pxgScWa(particleContactDistance * 0.5f, particleContactDistanceInv);
        const float smooth = min(1.0f, ws / f) * smoothing;
        xs = xs / ws;
        xi = pxgScLerp(xi, xs, smooth);
    }

    smoothPos[pNr] = float4(xi.x, xi.y, xi.z, xi4.w);
}
#endif

#if PXG_WGSL

// PxGpuParticleSystem (92 B: 11 pointers + PxGpuParticleData @44).
struct PxGpuParticleSystemWgsl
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
};

PxGpuParticleSystemWgsl pxgArenaLdGpuParticleSystemWgsl(uint w)
{
    PxGpuParticleSystemWgsl d;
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
    return d;
}

// PxSmoothedPositionData (16 B on x64: pointer + float + 4 B pad).
struct PxSmoothedPositionDataWgsl
{
    uint mPositions;
    float mSmoothing;
};

PxSmoothedPositionDataWgsl pxgArenaLdSmoothedPositionDataWgsl(uint w)
{
    PxSmoothedPositionDataWgsl d;
    d.mPositions = pxgArenaU(w + 0u);
    d.mSmoothing = asfloat(pxgArenaU(w + 8u));
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void smoothPositionsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id, uint smoothingDataPerParticleSystem)
{
    const PxGpuParticleSystemWgsl particleSystem =
        pxgArenaLdGpuParticleSystemWgsl(particleSystems + id * 136u);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const PxSmoothedPositionDataWgsl data =
        pxgArenaLdSmoothedPositionDataWgsl(smoothingDataPerParticleSystem + id * 16u);
    const float smoothing = data.mSmoothing;

    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint phases = particleSystem.mSortedPhaseArray;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint gridParticleIndices = particleSystem.mSortedToUnsortedMapping;

    const uint smoothPosOrig = data.mPositions;

    const uint globalThreadIdx = groupId.x * blockDimX + groupThreadId.x;

    if (globalThreadIdx >= numParticles)
        return;

    const uint p = globalThreadIdx;
    const uint origIdx = pxgArenaU(gridParticleIndices + globalThreadIdx * 4u);

    const PxVec4 xi4 = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + p * 16u));

    if (!pxgGetFluid(pxgArenaU(phases + p * 4u)))
    {
        const PxVec4 x = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + p * 16u));
        pxgArenaStFloat4(smoothPosOrig + origIdx * 16u, float4(x.x, x.y, x.z, x.w));
        return;
    }

    PxVec3 xi = pxgVec3(xi4.x, xi4.y, xi4.z);

    const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (uint i = 0, offset = p; i < contactCount; ++i, offset += numParticles)
    {
        const uint q = pxgArenaU(collisionIndex + offset * 4u);
        if (pxgGetFluid(pxgArenaU(phases + q * 4u)))
        {
            const PxVec3 xj = pxgLoad3(pxgArenaLdFloat4(sortedNewPositions + q * 16u));
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                ws += w;
                xs += xj * w;
            }
        }
    }

    if (ws > 0.0f)
    {
        const float f = 4.0f * pxgScWa(particleSystem.mCommonData.mParticleContactDistance * 0.5f,
            particleSystem.mCommonData.mParticleContactDistanceInv);
        const float smooth = min(1.0f, ws / f) * smoothing;
        xs = xs / ws;
        xi = pxgScLerp(xi, xs, smooth);
    }

    pxgArenaStFloat4(smoothPosOrig + origIdx * 16u, float4(xi.x, xi.y, xi.z, xi4.w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void smoothPositionsKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, uint sortedToOriginalParticleIndex, uint sortedParticleToSubgrid,
    uint maxNumSubgrids, uint subgridNeighbors, uint subgridEndIndices, int numParticles, uint phases,
    uint validPhaseMask, uint smoothPos, float smoothing, float particleContactDistance)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= numParticles)
        return;

    const int pNr = int(pxgArenaU(sortedToOriginalParticleIndex + uint(threadIndex) * 4u));
    const float4 xi4 = pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u);

    const uint subgridIndex = pxgArenaU(sortedParticleToSubgrid + uint(threadIndex) * 4u);
    if (subgridIndex >= maxNumSubgrids ||
        (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u)))
    {
        pxgArenaStFloat4(smoothPos + uint(pNr) * 16u, xi4);
        return;
    }

    PxVec3 xi = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));

    const float particleContactDistanceSq = particleContactDistance * particleContactDistance;
    const float particleContactDistanceInv = 1.0f / particleContactDistance;

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffsetWgsl(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(pxgArenaU(subgridEndIndices + (n - 1u) * 4u));
                const int end = int(pxgArenaU(subgridEndIndices + n * 4u));
                for (int i = start; i < end; ++i)
                {
                    const int j = int(pxgArenaU(sortedToOriginalParticleIndex + uint(i) * 4u));
                    if (phases != 0u && !((pxgArenaU(phases + uint(j) * 4u) & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(j) * 16u));

                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        ws += w;
                        xs += xj * w;
                    }
                }
            }
        }
    }

    if (ws > 0.0f)
    {
        const float f = 4.0f * pxgScWa(particleContactDistance * 0.5f, particleContactDistanceInv);
        const float smooth = min(1.0f, ws / f) * smoothing;
        xs = xs / ws;
        xi = pxgScLerp(xi, xs, smooth);
    }

    pxgArenaStFloat4(smoothPos + uint(pNr) * 16u, float4(xi.x, xi.y, xi.z, xi4.w));
}
// PxAnisotropyData (28 B: three pointers + three floats + padding).
struct PxAnisotropyDataWgsl
{
    uint mAnisotropy_q1;
    uint mAnisotropy_q2;
    uint mAnisotropy_q3;
    float mAnisotropy;
    float mAnisotropyMin;
    float mAnisotropyMax;
    uint mPadding;
};

PxAnisotropyDataWgsl pxgArenaLdAnisotropyDataWgsl(uint w)
{
    PxAnisotropyDataWgsl d;
    d.mAnisotropy_q1 = pxgArenaU(w + 0u);
    d.mAnisotropy_q2 = pxgArenaU(w + 8u);
    d.mAnisotropy_q3 = pxgArenaU(w + 16u);
    d.mAnisotropy = asfloat(pxgArenaU(w + 24u));
    d.mAnisotropyMin = asfloat(pxgArenaU(w + 28u));
    d.mAnisotropyMax = asfloat(pxgArenaU(w + 32u));
    d.mPadding = pxgArenaU(w + 36u);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void calculateAnisotropyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint particleSystems, uint id, uint anisotropyDataPerParticleSystem)
{
    const PxGpuParticleSystemWgsl particleSystem =
        pxgArenaLdGpuParticleSystemWgsl(particleSystems + id * 136u);

    const uint numParticles = particleSystem.mCommonData.mNumParticles;

    const uint sortedNewPositions = particleSystem.mSortedPositions_InvMass;
    const uint phases = particleSystem.mSortedPhaseArray;
    const uint collisionIndex = particleSystem.mCollisionIndex;
    const uint gridParticleIndices = particleSystem.mSortedToUnsortedMapping;

    const PxAnisotropyDataWgsl anisotropyData =
        pxgArenaLdAnisotropyDataWgsl(anisotropyDataPerParticleSystem + id * 40u);
    const uint q1 = anisotropyData.mAnisotropy_q1;
    const uint q2 = anisotropyData.mAnisotropy_q2;
    const uint q3 = anisotropyData.mAnisotropy_q3;

    const uint globalThreadIdx = groupId.x * blockDimX + groupThreadId.x;

    if (globalThreadIdx >= numParticles)
        return;

    const uint p = globalThreadIdx;
    const uint origIdx = pxgArenaU(gridParticleIndices + globalThreadIdx * 4u);

    if (!pxgGetFluid(pxgArenaU(phases + p * 4u)))
    {
        const float r = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
        pxgArenaStFloat4(q1 + origIdx * 16u, float4(1.0f, 0.0f, 0.0f, r));
        pxgArenaStFloat4(q2 + origIdx * 16u, float4(0.0f, 1.0f, 0.0f, r));
        pxgArenaStFloat4(q3 + origIdx * 16u, float4(0.0f, 0.0f, 1.0f, r));
        return;
    }

    const PxVec3 xi = pxgLoad3(pxgArenaLdFloat4(sortedNewPositions + p * 16u));

    const uint contactCount = pxgArenaU(particleSystem.mParticleSelfCollisionCount + p * 4u);

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;

    uint nextQ = 0u;
    uint nextNextQ = 0u;
    PxVec4 xj4Next = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    uint nextPhase = 0u;

    uint offset = p;

    if (contactCount > 0u)
    {
        nextQ = pxgArenaU(collisionIndex + offset * 4u);
        xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));
        nextPhase = pxgArenaU(phases + nextQ * 4u);

        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        offset += numParticles;
    }

    for (uint i = 0; i < contactCount; ++i, offset += numParticles)
    {
        const PxVec4 xj4 = xj4Next;
        const uint phase2 = nextPhase;

        if ((i + 1u) < contactCount)
        {
            xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u));
            nextPhase = pxgArenaU(phases + nextNextQ * 4u);

            nextQ = nextNextQ;

            if ((i + 2u) < contactCount)
                nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        }
        if (pxgGetFluid(phase2))
        {
            const PxVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                ws += w;
                xs += xj * w;
            }
        }
    }

    if (ws == 0.0f)
    {
        const float r = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
        pxgArenaStFloat4(q1 + origIdx * 16u, float4(1.0f, 0.0f, 0.0f, r));
        pxgArenaStFloat4(q2 + origIdx * 16u, float4(0.0f, 1.0f, 0.0f, r));
        pxgArenaStFloat4(q3 + origIdx * 16u, float4(0.0f, 0.0f, 1.0f, r));
        return;
    }

    const float invWs = 1.0f / ws;
    xs = xs * invWs;

    PxMat33 covariance = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());

    offset = p;

    if (contactCount > 0u)
    {
        nextQ = pxgArenaU(collisionIndex + offset * 4u);
        xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextQ * 16u));
        nextPhase = pxgArenaU(phases + nextQ * 4u);

        offset += numParticles;
    }
    if (contactCount > 1u)
    {
        nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        offset += numParticles;
    }

    for (uint i = 0; i < contactCount; ++i, offset += numParticles)
    {
        const PxVec4 xj4 = xj4Next;
        const uint phase2 = nextPhase;

        if ((i + 1u) < contactCount)
        {
            xj4Next = pxgLoad4(pxgArenaLdFloat4(sortedNewPositions + nextNextQ * 16u));
            nextPhase = pxgArenaU(phases + nextNextQ * 4u);

            nextQ = nextNextQ;

            if ((i + 2u) < contactCount)
                nextNextQ = pxgArenaU(collisionIndex + offset * 4u);
        }
        if (pxgGetFluid(phase2))
        {
            const PxVec3 xj = pxgVec3(xj4.x, xj4.y, xj4.z);
            const PxVec3 xij = xi - xj;

            const float dsq = pxgMagnitudeSquared(xij);

            if (0.0f < dsq && dsq < particleSystem.mCommonData.mParticleContactDistanceSq)
            {
                const float w = pxgScWa(sqrt(dsq), particleSystem.mCommonData.mParticleContactDistanceInv);
                const PxVec3 xjs = xj - xs;
                covariance += pxgMat33Outer(w * xjs, xjs);
            }
        }
    }

    covariance *= invWs;

    PxMat33 r;
    pxgEigenDecomposition(covariance, r);

    pxgMat33SetElem(covariance, 0, 0, max(pxgMat33Elem(covariance, 0, 0), 0.0f));
    pxgMat33SetElem(covariance, 1, 1, max(pxgMat33Elem(covariance, 1, 1), 0.0f));
    pxgMat33SetElem(covariance, 2, 2, max(pxgMat33Elem(covariance, 2, 2), 0.0f));

    PxVec3 lambda = pxgVec3(sqrt(pxgMat33Elem(covariance, 0, 0)), sqrt(pxgMat33Elem(covariance, 1, 1)),
        sqrt(pxgMat33Elem(covariance, 2, 2)));

    const float ks = anisotropyData.mAnisotropy;
    const float kmin = anisotropyData.mAnisotropyMin * particleSystem.mCommonData.mParticleContactDistance;
    const float kmax = anisotropyData.mAnisotropyMax * particleSystem.mCommonData.mParticleContactDistance;

    lambda = lambda * ks;
    lambda = pxgScClamp(lambda, kmin, kmax);

    pxgArenaStFloat4(q1 + origIdx * 16u, float4(r.column0.x, r.column0.y, r.column0.z, lambda.x));
    pxgArenaStFloat4(q2 + origIdx * 16u, float4(r.column1.x, r.column1.y, r.column1.z, lambda.y));
    pxgArenaStFloat4(q3 + origIdx * 16u, float4(r.column2.x, r.column2.y, r.column2.z, lambda.z));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void anisotropyKernel(uint3 dispatchThreadId : SV_DispatchThreadID, uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint deviceParticlePos, uint sortedToOriginalParticleIndex, uint sortedParticleToSubgrid,
    uint maxNumSubgrids, uint subgridNeighbors, uint subgridEndIndices, int numParticles, uint phases,
    uint validPhaseMask, uint q1, uint q2, uint q3, float anisotropy, float anisotropyMin,
    float anisotropyMax, float particleContactDistance)
{
    const int threadIndex = int(groupId.x * blockDimX + groupThreadId.x);
    if (threadIndex >= numParticles)
        return;

    const int pNr = int(pxgArenaU(sortedToOriginalParticleIndex + uint(threadIndex) * 4u));

    const uint subgridIndex = pxgArenaU(sortedParticleToSubgrid + uint(threadIndex) * 4u);
    if (subgridIndex >= maxNumSubgrids ||
        (phases != 0u && !((pxgArenaU(phases + uint(pNr) * 4u) & validPhaseMask) != 0u)))
    {
        const float r = anisotropyMin * particleContactDistance;
        pxgArenaStFloat4(q1 + uint(pNr) * 16u, float4(1.0f, 0.0f, 0.0f, r));
        pxgArenaStFloat4(q2 + uint(pNr) * 16u, float4(0.0f, 1.0f, 0.0f, r));
        pxgArenaStFloat4(q3 + uint(pNr) * 16u, float4(0.0f, 0.0f, 1.0f, r));
        return;
    }

    const PxVec3 xi = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(pNr) * 16u));

    const float particleContactDistanceSq = particleContactDistance * particleContactDistance;
    const float particleContactDistanceInv = 1.0f / particleContactDistance;

    PxVec3 xs = pxgVec3Zero();
    float ws = 0.0f;
    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffsetWgsl(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(pxgArenaU(subgridEndIndices + (n - 1u) * 4u));
                const int end = int(pxgArenaU(subgridEndIndices + n * 4u));
                for (int i = start; i < end; ++i)
                {
                    const int j = int(pxgArenaU(sortedToOriginalParticleIndex + uint(i) * 4u));
                    if (phases != 0u && !((pxgArenaU(phases + uint(j) * 4u) & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(j) * 16u));

                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        ws += w;
                        xs += xj * w;
                    }
                }
            }
        }
    }

    if (ws == 0.0f)
    {
        const float r = anisotropyMin * particleContactDistance;
        pxgArenaStFloat4(q1 + uint(pNr) * 16u, float4(1.0f, 0.0f, 0.0f, r));
        pxgArenaStFloat4(q2 + uint(pNr) * 16u, float4(0.0f, 1.0f, 0.0f, r));
        pxgArenaStFloat4(q3 + uint(pNr) * 16u, float4(0.0f, 0.0f, 1.0f, r));
        return;
    }

    const float invWs = 1.0f / ws;
    xs = xs * invWs;

    PxMat33 covariance = pxgMat33(pxgVec3Zero(), pxgVec3Zero(), pxgVec3Zero());

    for (int z = -1; z <= 1; z++)
    {
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                const uint n = uint(pxgSubgridNeighborOffsetWgsl(subgridNeighbors, int(subgridIndex), x, y, z));
                if (n == PXG_EMPTY_SUBGRID)
                    continue;

                const int start = n == 0u ? 0 : int(pxgArenaU(subgridEndIndices + (n - 1u) * 4u));
                const int end = int(pxgArenaU(subgridEndIndices + n * 4u));
                for (int i = start; i < end; ++i)
                {
                    const int j = int(pxgArenaU(sortedToOriginalParticleIndex + uint(i) * 4u));
                    if (phases != 0u && !((pxgArenaU(phases + uint(j) * 4u) & validPhaseMask) != 0u))
                        continue;

                    const PxVec3 xj = pxgLoad3(pxgArenaLdFloat4(deviceParticlePos + uint(j) * 16u));
                    const PxVec3 xij = xi - xj;

                    const float dsq = pxgMagnitudeSquared(xij);

                    if (0.0f < dsq && dsq < particleContactDistanceSq)
                    {
                        const float w = pxgScWa(sqrt(dsq), particleContactDistanceInv);
                        const PxVec3 xjs = xj - xs;
                        covariance += pxgMat33Outer(w * xjs, xjs);
                    }
                }
            }
        }
    }

    covariance *= invWs;

    PxMat33 r;
    pxgEigenDecomposition(covariance, r);

    pxgMat33SetElem(covariance, 0, 0, max(pxgMat33Elem(covariance, 0, 0), 0.0f));
    pxgMat33SetElem(covariance, 1, 1, max(pxgMat33Elem(covariance, 1, 1), 0.0f));
    pxgMat33SetElem(covariance, 2, 2, max(pxgMat33Elem(covariance, 2, 2), 0.0f));

    PxVec3 lambda = pxgVec3(sqrt(pxgMat33Elem(covariance, 0, 0)), sqrt(pxgMat33Elem(covariance, 1, 1)),
        sqrt(pxgMat33Elem(covariance, 2, 2)));

    const float ks = anisotropy;
    const float kmin = anisotropyMin * particleContactDistance;
    const float kmax = anisotropyMax * particleContactDistance;

    lambda = lambda * ks;
    lambda = pxgScClamp(lambda, kmin, kmax);

    pxgArenaStFloat4(q1 + uint(pNr) * 16u, float4(r.column0.x, r.column0.y, r.column0.z, lambda.x));
    pxgArenaStFloat4(q2 + uint(pNr) * 16u, float4(r.column1.x, r.column1.y, r.column1.z, lambda.y));
    pxgArenaStFloat4(q3 + uint(pNr) * 16u, float4(r.column2.x, r.column2.y, r.column2.z, lambda.z));
}

#endif
