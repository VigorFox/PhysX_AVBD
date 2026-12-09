// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/rigidDeltaAccum.cu
// (5 entry points).
//
// Portability notes:
//   * `__shared__` arrays become file-scope `groupshared`.
//   * `shuffle(FULL_MASK, v, lane)` becomes a masked `WaveShuffle`; the
//     reference relies on CUDA's lane-modulo-warp-width behaviour for the
//     negative lanes the reduction produces.
//   * `atomicAddSpatialVector` takes the block by `inout` reference; the
//     reference does the same, and the block is a `groupshared`-free device
//     array element so SPIR-V can prove the address space.

#include "pxg_sc_runtime.slang"
#include "pxg_sc_descs.slang"

static const uint PXG_SC_ACCUMULATE_DELTA_BLOCK = 512u;
static const uint PXG_SC_ACCUMULATE_DELTA_GRID = 32u;
#if !PXG_WGSL
static const uint64_t PXG_SC_INVALID_RIGID_ID = 0x8fffffffffffffffull;

// CUDA `__shfl_sync` takes the lane modulo the warp width.
float4 pxgScShuffle4(float4 v, int lane)
{
    const uint l = uint(lane) & (PXG_WARP_SIZE - 1u);
    return float4(pxgShfl(v.x, l), pxgShfl(v.y, l), pxgShfl(v.z, l), pxgShfl(v.w, l));
}

float pxgScShuffle1(float v, int lane) { return pxgShfl(v, uint(lane) & (PXG_WARP_SIZE - 1u)); }

PxgNodeIndex pxgScNodeIndexFromU64(uint64_t v)
{
    PxgNodeIndex n;
    n.mID = uint(v & 0xffffffffull);
    n.mLinkID = uint(v >> 32ull);
    return n;
}

void pxgScAtomicAddSpatialVector(PxgSpatialVectorBlock* block, PxgSpatialVector v, uint t)
{
    pxgAtomicAdd(&block->mTopxyz_bx[t].x, v.top.x);
    pxgAtomicAdd(&block->mTopxyz_bx[t].y, v.top.y);
    pxgAtomicAdd(&block->mTopxyz_bx[t].z, v.top.z);
    pxgAtomicAdd(&block->mTopxyz_bx[t].w, v.bottom.x);
    pxgAtomicAdd(&block->mbyz[t].x, v.bottom.y);
    pxgAtomicAdd(&block->mbyz[t].y, v.bottom.z);
}
#endif

// ---------------------------------------------------------------------------
// Shared state.

groupshared float4 pxgScSLinWarpAccumulator[PXG_WARP_SIZE];
groupshared float4 pxgScSAngWarpAccumulator[PXG_WARP_SIZE];
groupshared float4 pxgScSLinBlockAccumulator;
groupshared float4 pxgScSAngBlockAccumulator;

groupshared float4 pxgScSBlockLinDeltaV[PXG_SC_ACCUMULATE_DELTA_GRID];
groupshared float4 pxgScSBlockAngDeltaV[PXG_SC_ACCUMULATE_DELTA_GRID];
groupshared float pxgScSBlockLinDeltaVW[PXG_SC_ACCUMULATE_DELTA_GRID];

#if PXG_WGSL
static const uint2 PXG_SC_INVALID_RIGID_ID_WGSL = uint2(0xffffffffu, 0x8fffffffu);

groupshared uint2 pxgScSRigidIdWgsl[PXG_SC_ACCUMULATE_DELTA_BLOCK + 1u];
groupshared uint2 pxgScSWarpRigidIdWgsl[PXG_WARP_SIZE];
groupshared uint2 pxgScSBlockRigidIdWgsl;
groupshared uint2 pxgScSBlockRigidId2Wgsl[PXG_SC_ACCUMULATE_DELTA_GRID];
groupshared uint2 pxgScSRigidId2Wgsl[PXG_SC_ACCUMULATE_DELTA_BLOCK + 1u];

bool pxgScU64EqWgsl(uint2 a, uint2 b) { return a.x == b.x && a.y == b.y; }

float4 pxgScShuffle4Wgsl(float4 v, uint lane)
{
    const uint l = lane & (PXG_WARP_SIZE - 1u);
    return float4(pxgShfl(v.x, l), pxgShfl(v.y, l), pxgShfl(v.z, l), pxgShfl(v.w, l));
}

void pxgScAddSpatialVectorWgsl(uint block, PxgSpatialVector v, uint t)
{
    pxgArenaStFloat4(block + t * 16u,
        pxgArenaLdFloat4(block + t * 16u) + float4(v.top.x, v.top.y, v.top.z, v.bottom.x));
    pxgArenaStFloat2(block + 512u + t * 8u,
        pxgArenaLdFloat2(block + 512u + t * 8u) + float2(v.bottom.y, v.bottom.z));
}

void pxgScAtomicAddSpatialVectorWgsl(uint block, PxgSpatialVector v, uint t)
{
    const uint topAddr = block + t * 16u;
    const uint botAddr = block + 512u + t * 8u;
    pxgArenaAtomicAddF(topAddr + 0u, v.top.x);
    pxgArenaAtomicAddF(topAddr + 4u, v.top.y);
    pxgArenaAtomicAddF(topAddr + 8u, v.top.z);
    pxgArenaAtomicAddF(topAddr + 12u, v.bottom.x);
    pxgArenaAtomicAddF(botAddr + 0u, v.bottom.y);
    pxgArenaAtomicAddF(botAddr + 4u, v.bottom.z);
}

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidFirstLaunch(uint sortedRigidIds, uint numContacts, uint deltaV,
    uint blockDeltaV, uint blockRigidId, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(PXG_SC_ACCUMULATE_DELTA_BLOCK);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint numWarpsPerBlock = PXG_SC_ACCUMULATE_DELTA_BLOCK / PXG_WARP_SIZE;

    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (groupThreadId.x < 4u)
    {
        pxgScSLinBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
        pxgScSAngBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (groupThreadId.x == 0u)
            pxgScSBlockRigidIdWgsl = PXG_SC_INVALID_RIGID_ID_WGSL;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = blockDimX * (groupId.x * nbIterationsPerBlock + i) + groupThreadId.x;

        uint2 rigidId = PXG_SC_INVALID_RIGID_ID_WGSL;
        float4 linDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 angDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (workIndex < tNumContacts)
        {
            rigidId = pxgArenaLdUint2(sortedRigidIds + workIndex * 8u);
            pxgScSRigidIdWgsl[groupThreadId.x] = rigidId;
            linDeltaV = pxgArenaLdFloat4(deltaV + workIndex * 16u);
            angDeltaV = pxgArenaLdFloat4(deltaV + (workIndex + tNumContacts) * 16u);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1u)
        {
            const uint lane = (threadIndexInWarp - reductionRadius) & (PXG_WARP_SIZE - 1u);

            const float4 linVal = pxgScShuffle4Wgsl(linDeltaV, lane);
            const float4 angVal = pxgScShuffle4Wgsl(angDeltaV, lane);

            if (threadIndexInWarp >= reductionRadius && workIndex < tNumContacts &&
                pxgScU64EqWgsl(rigidId, pxgScSRigidIdWgsl[PXG_WARP_SIZE * warpIndex + lane]))
            {
                linDeltaV += linVal;
                angDeltaV += angVal;
            }
        }

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgScSLinWarpAccumulator[warpIndex] = linDeltaV;
            pxgScSAngWarpAccumulator[warpIndex] = angDeltaV;
            pxgScSWarpRigidIdWgsl[warpIndex] = rigidId;
        }

        const float4 prevLinBlockAccumulator = pxgScSLinBlockAccumulator;
        const float4 prevAngBlockAccumulator = pxgScSAngBlockAccumulator;
        const uint2 prevBlockRigidId = pxgScSBlockRigidIdWgsl;

        GroupMemoryBarrierWithGroupSync();

        if (groupThreadId.x == 0u)
        {
            float4 accLin = pxgScSLinWarpAccumulator[0];
            float4 accAng = pxgScSAngWarpAccumulator[0];
            uint2 prevW = pxgScSWarpRigidIdWgsl[0];
            for (uint w = 1u; w < numWarpsPerBlock; ++w)
            {
                const uint2 curW = pxgScSWarpRigidIdWgsl[w];
                float4 l = pxgScSLinWarpAccumulator[w];
                float4 a = pxgScSAngWarpAccumulator[w];
                if (pxgScU64EqWgsl(curW, prevW))
                {
                    l += accLin;
                    a += accAng;
                }
                accLin = l;
                accAng = a;
                prevW = curW;
                pxgScSLinWarpAccumulator[w] = l;
                pxgScSAngWarpAccumulator[w] = a;
            }

            if (!pxgScU64EqWgsl(pxgScSBlockRigidIdWgsl, prevW))
            {
                pxgScSLinBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
                pxgScSAngBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            pxgScSLinBlockAccumulator += accLin;
            pxgScSAngBlockAccumulator += accAng;
            pxgScSBlockRigidIdWgsl = prevW;
        }
        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            float4 accumLin = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 accumAng = float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (warpIndex > 0u && pxgScU64EqWgsl(rigidId, pxgScSWarpRigidIdWgsl[warpIndex - 1u]))
            {
                accumLin = pxgScSLinWarpAccumulator[warpIndex - 1u];
                accumAng = pxgScSAngWarpAccumulator[warpIndex - 1u];
            }

            if (i != 0u && pxgScU64EqWgsl(rigidId, prevBlockRigidId))
            {
                accumLin += prevLinBlockAccumulator;
                accumAng += prevAngBlockAccumulator;
            }

            pxgArenaStFloat4(deltaV + workIndex * 16u, linDeltaV + accumLin);
            pxgArenaStFloat4(deltaV + (workIndex + tNumContacts) * 16u, angDeltaV + accumAng);
        }
    }

    if (groupThreadId.x == 0u)
    {
        pxgArenaStFloat4(blockDeltaV + groupId.x * 16u, pxgScSLinBlockAccumulator);
        pxgArenaStFloat4(blockDeltaV + (groupId.x + PXG_SC_ACCUMULATE_DELTA_GRID) * 16u, pxgScSAngBlockAccumulator);
        pxgArenaStUint2(blockRigidId + groupId.x * 8u, pxgScSBlockRigidIdWgsl);
    }
}

groupshared uint pxgScSAccumDesc[6];

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunch(uint sortedRigidIds, uint numContacts, uint deltaV,
    uint blockDeltaV, uint blockRigidId, uint prePrepDesc, uint solverCoreDesc, uint artiCoreDesc,
    uint sharedDesc, uint isTGS, uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(PXG_SC_ACCUMULATE_DELTA_BLOCK);
    const uint gridDimX = max(1u, pxgGridDimX());
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || blockDimX * (groupId.x * nbIterationsPerBlock) >= tNumContacts)
        return;
    const bool tgsMode = (isTGS != 0u);

    if (groupThreadId.x < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaV[groupThreadId.x] = pxgArenaLdFloat4(blockDeltaV + groupThreadId.x * 16u);
        pxgScSBlockAngDeltaV[groupThreadId.x] =
            pxgArenaLdFloat4(blockDeltaV + (groupThreadId.x + PXG_SC_ACCUMULATE_DELTA_GRID) * 16u);
        pxgScSBlockRigidId2Wgsl[groupThreadId.x] = pxgArenaLdUint2(blockRigidId + groupThreadId.x * 8u);
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u)
    {
        float4 accLin = pxgScSBlockLinDeltaV[0];
        float4 accAng = pxgScSBlockAngDeltaV[0];
        uint2 prevR = pxgScSBlockRigidId2Wgsl[0];
        for (uint k = 1u; k < PXG_SC_ACCUMULATE_DELTA_GRID; ++k)
        {
            const uint2 curR = pxgScSBlockRigidId2Wgsl[k];
            float4 l = pxgScSBlockLinDeltaV[k];
            float4 a = pxgScSBlockAngDeltaV[k];
            if (pxgScU64EqWgsl(curR, prevR))
            {
                l += accLin;
                a += accAng;
            }
            accLin = l;
            accAng = a;
            prevR = curR;
            pxgScSBlockLinDeltaV[k] = l;
            pxgScSBlockAngDeltaV[k] = a;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    uint rawHasDynamic = 0u;
    if (groupThreadId.x == 0u)
    {
        const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);
        const uint nbArticulations = pxgArenaU(artiCoreDesc + 44u);
        if (numSolverBodies != 0u || nbArticulations != 0u)
        {
            const uint solverBodyVelPool = pxgArenaU(sharedDesc + 160u);
            const uint accumulatedBodyDeltaVOffset = pxgArenaU(solverCoreDesc + 276u);
            pxgScSAccumDesc[0] = pxgArenaU(prePrepDesc + 272u);
            pxgScSAccumDesc[1] = solverBodyVelPool + accumulatedBodyDeltaVOffset * 16u;
            pxgScSAccumDesc[2] = numSolverBodies;
            pxgScSAccumDesc[3] = pxgArenaU(artiCoreDesc + 128u);
            pxgScSAccumDesc[4] = pxgArenaU(artiCoreDesc + 136u);
            pxgScSAccumDesc[5] = pxgArenaU(artiCoreDesc + 248u);
            rawHasDynamic = 1u;
        }
    }
    if (pxgWgUniform(rawHasDynamic) == 0u)
        return;

    const uint solverBodyIndices = pxgScSAccumDesc[0];
    const uint solverBodyDeltaVel = pxgScSAccumDesc[1];
    const uint numSolverBodies = pxgScSAccumDesc[2];

    const uint artiData = pxgScSAccumDesc[3];
    const uint artiLinkData = pxgScSAccumDesc[4];
    const uint maxLinks = pxgScSAccumDesc[5];

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        GroupMemoryBarrierWithGroupSync();

        const uint workIndex = blockDimX * (groupId.x * nbIterationsPerBlock + i) + groupThreadId.x;

        uint2 rigidId = PXG_SC_INVALID_RIGID_ID_WGSL;
        if (workIndex < tNumContacts)
        {
            rigidId = pxgArenaLdUint2(sortedRigidIds + workIndex * 8u);
            if (groupThreadId.x > 0u)
                pxgScSRigidId2Wgsl[groupThreadId.x - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
                pxgScSRigidId2Wgsl[groupThreadId.x] = PXG_SC_INVALID_RIGID_ID_WGSL;
            else if (groupThreadId.x == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
                pxgScSRigidId2Wgsl[groupThreadId.x] = pxgArenaLdUint2(sortedRigidIds + (workIndex + 1u) * 8u);
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (!pxgScU64EqWgsl(rigidId, pxgScSRigidId2Wgsl[groupThreadId.x]))
            {
                float4 linVel = pxgArenaLdFloat4(deltaV + workIndex * 16u);
                float4 angVel = pxgArenaLdFloat4(deltaV + (workIndex + tNumContacts) * 16u);

                const uint2 preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2Wgsl[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID_WGSL;

                if (pxgScU64EqWgsl(rigidId, preBlockRigidId))
                {
                    linVel += pxgScSBlockLinDeltaV[groupId.x - 1u];
                    angVel += pxgScSBlockAngDeltaV[groupId.x - 1u];
                }

                if (rigidId.x != PXG_ARTI_INVALID_NODE)
                {
                    const uint solverBodyIndex = pxgArenaU(solverBodyIndices + rigidId.x * 4u);

                    if ((rigidId.y & 1u) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;
                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;
                        const uint linkID = rigidId.y >> 1u;
                        const uint artiLinkBlock = artiLinkData + (blockIndex * maxLinks + linkID) * 29184u;

                        pxgArenaStU8(artiData + blockIndex * 7168u + 7040u + artiIndexInBlock,
                            PXG_ARTI_HAS_IMPULSES);

                        const float denom = max(1.0f, linVel.w);
                        const float ratio = 1.0f / denom;

                        PxgSpatialVector impulse;
                        impulse.top = pxgVec3(linVel.x, linVel.y, linVel.z) * ratio;
                        impulse.bottom = pxgVec3(angVel.x, angVel.y, angVel.z) * ratio;

                        pxgScAddSpatialVectorWgsl(artiLinkBlock + 11776u, -impulse, artiIndexInBlock);
                        pxgScAddSpatialVectorWgsl(artiLinkBlock + 14080u, -impulse, artiIndexInBlock);
                    }
                    else
                    {
                        float4 linearVelocity = pxgArenaLdFloat4(solverBodyDeltaVel + solverBodyIndex * 16u);
                        float4 angularVelocity =
                            pxgArenaLdFloat4(solverBodyDeltaVel + (solverBodyIndex + numSolverBodies) * 16u);

                        const float denom = max(1.0f, linVel.w);
                        const float ratio = 1.0f / denom;
                        linVel.w = 0.0f;

                        if (tgsMode)
                        {
                            linearVelocity.x += linVel.x * ratio;
                            linearVelocity.y += linVel.y * ratio;
                            linearVelocity.z += linVel.z * ratio;
                            linearVelocity.w += angVel.x * ratio;
                            angularVelocity.x += angVel.y * ratio;
                            angularVelocity.y += angVel.z * ratio;
                        }
                        else
                        {
                            linearVelocity += linVel * ratio;
                            angularVelocity += angVel * ratio;
                        }

                        pxgArenaStFloat4(solverBodyDeltaVel + solverBodyIndex * 16u, linearVelocity);
                        pxgArenaStFloat4(solverBodyDeltaVel + (solverBodyIndex + numSolverBodies) * 16u,
                            angularVelocity);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void clearDeltaVRigidSecondLaunchMulti(uint sortedRigidIds, uint numContacts, uint prePrepDesc,
    uint solverCoreDesc, uint artiCoreDesc, uint tempDenom,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(PXG_SC_ACCUMULATE_DELTA_BLOCK);
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint idx = groupThreadId.x;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;
    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    const uint solverBodyIndices = pxgArenaU(prePrepDesc + 272u);
    const uint artiLinkData = pxgArenaU(artiCoreDesc + 136u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        GroupMemoryBarrierWithGroupSync();

        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint2 rigidId = PXG_SC_INVALID_RIGID_ID_WGSL;
        if (workIndex < tNumContacts)
        {
            rigidId = pxgArenaLdUint2(sortedRigidIds + workIndex * 8u);
            if (idx > 0u)
                pxgScSRigidId2Wgsl[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
                pxgScSRigidId2Wgsl[idx] = PXG_SC_INVALID_RIGID_ID_WGSL;
            else if (idx == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
                pxgScSRigidId2Wgsl[idx] = pxgArenaLdUint2(sortedRigidIds + (workIndex + 1u) * 8u);
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (!pxgScU64EqWgsl(rigidId, pxgScSRigidId2Wgsl[idx]))
            {
                if (rigidId.x != PXG_ARTI_INVALID_NODE)
                {
                    const uint solverBodyIndex = pxgArenaU(solverBodyIndices + rigidId.x * 4u);

                    if ((rigidId.y & 1u) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;
                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;
                        const uint linkID = rigidId.y >> 1u;
                        const uint artiLinkBlock = artiLinkData + (blockIndex * maxLinks + linkID) * 29184u;
                        pxgArenaSetF(artiLinkBlock + 20992u + artiIndexInBlock * 4u, 0.0f);
                    }
                    else
                    {
                        pxgArenaSetF(tempDenom + solverBodyIndex * 4u, 0.0f);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunchMultiStage1(uint sortedRigidIds, uint numContacts, uint deltaV,
    uint blockDeltaV, uint blockRigidId, uint prePrepDesc, uint solverCoreDesc, uint artiCoreDesc,
    uint sharedDesc, uint tempDenom, uint useLocalRelax, float globalRelaxationCoefficient, uint isTGS,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(PXG_SC_ACCUMULATE_DELTA_BLOCK);
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint idx = groupThreadId.x;
    const bool localRelax = (useLocalRelax != 0u);

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;

    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaVW[idx] = pxgArenaLdFloat4(blockDeltaV + idx * 16u).w;
        pxgScSBlockRigidId2Wgsl[idx] = pxgArenaLdUint2(blockRigidId + idx * 8u);
    }

    GroupMemoryBarrierWithGroupSync();

    if (idx == 0u)
    {
        float accW = pxgScSBlockLinDeltaVW[0];
        uint2 prevR = pxgScSBlockRigidId2Wgsl[0];
        for (uint k = 1u; k < PXG_SC_ACCUMULATE_DELTA_GRID; ++k)
        {
            const uint2 curR = pxgScSBlockRigidId2Wgsl[k];
            float w = pxgScSBlockLinDeltaVW[k];
            if (pxgScU64EqWgsl(curR, prevR))
                w += accW;
            accW = w;
            prevR = curR;
            pxgScSBlockLinDeltaVW[k] = w;
        }
    }

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    GroupMemoryBarrierWithGroupSync();

    const uint solverBodyIndices = pxgArenaU(prePrepDesc + 272u);
    const uint artiLinkData = pxgArenaU(artiCoreDesc + 136u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        GroupMemoryBarrierWithGroupSync();

        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint2 rigidId = PXG_SC_INVALID_RIGID_ID_WGSL;
        if (workIndex < tNumContacts)
        {
            rigidId = pxgArenaLdUint2(sortedRigidIds + workIndex * 8u);
            if (idx > 0u)
                pxgScSRigidId2Wgsl[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
                pxgScSRigidId2Wgsl[idx] = PXG_SC_INVALID_RIGID_ID_WGSL;
            else if (idx == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
                pxgScSRigidId2Wgsl[idx] = pxgArenaLdUint2(sortedRigidIds + (workIndex + 1u) * 8u);
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (!pxgScU64EqWgsl(rigidId, pxgScSRigidId2Wgsl[idx]))
            {
                float linVelW = pxgArenaLdFloat4(deltaV + workIndex * 16u).w;

                const uint2 preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2Wgsl[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID_WGSL;

                if (pxgScU64EqWgsl(rigidId, preBlockRigidId))
                    linVelW += pxgScSBlockLinDeltaVW[groupId.x - 1u];

                if (rigidId.x != PXG_ARTI_INVALID_NODE)
                {
                    const uint solverBodyIndex = pxgArenaU(solverBodyIndices + rigidId.x * 4u);

                    float denom = globalRelaxationCoefficient;
                    if (localRelax)
                        denom = max(denom, linVelW);

                    if ((rigidId.y & 1u) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;
                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;
                        const uint linkID = rigidId.y >> 1u;
                        const uint artiLinkBlock = artiLinkData + (blockIndex * maxLinks + linkID) * 29184u;
                        pxgArenaAtomicAddF(artiLinkBlock + 20992u + artiIndexInBlock * 4u, denom);
                    }
                    else
                    {
                        pxgArenaAtomicAddF(tempDenom + solverBodyIndex * 4u, denom);
                    }
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunchMultiStage2(uint sortedRigidIds, uint numContacts, uint deltaV,
    uint blockDeltaV, uint blockRigidId, uint prePrepDesc, uint solverCoreDesc, uint artiCoreDesc,
    uint sharedDesc, uint tempDenom, uint useLocalRelax, float globalRelaxationCoefficient, uint isTGS,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint blockDimX = pxgBlockDimX(PXG_SC_ACCUMULATE_DELTA_BLOCK);
    const uint tNumContacts = pxgWgUniform(pxgArenaU(numContacts));
    const uint idx = groupThreadId.x;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;

    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaV[idx] = pxgArenaLdFloat4(blockDeltaV + idx * 16u);
        pxgScSBlockAngDeltaV[idx] =
            pxgArenaLdFloat4(blockDeltaV + (idx + PXG_SC_ACCUMULATE_DELTA_GRID) * 16u);
        pxgScSBlockRigidId2Wgsl[idx] = pxgArenaLdUint2(blockRigidId + idx * 8u);
    }

    GroupMemoryBarrierWithGroupSync();

    if (idx == 0u)
    {
        float4 accLin = pxgScSBlockLinDeltaV[0];
        float4 accAng = pxgScSBlockAngDeltaV[0];
        uint2 prevR = pxgScSBlockRigidId2Wgsl[0];
        for (uint k = 1u; k < PXG_SC_ACCUMULATE_DELTA_GRID; ++k)
        {
            const uint2 curR = pxgScSBlockRigidId2Wgsl[k];
            float4 l = pxgScSBlockLinDeltaV[k];
            float4 a = pxgScSBlockAngDeltaV[k];
            if (pxgScU64EqWgsl(curR, prevR))
            {
                l += accLin;
                a += accAng;
            }
            accLin = l;
            accAng = a;
            prevR = curR;
            pxgScSBlockLinDeltaV[k] = l;
            pxgScSBlockAngDeltaV[k] = a;
        }
    }

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    GroupMemoryBarrierWithGroupSync();

    const uint solverBodyIndices = pxgArenaU(prePrepDesc + 272u);
    const uint solverBodyVelPool = pxgArenaU(sharedDesc + 160u);
    const uint accumulatedBodyDeltaVOffset = pxgArenaU(solverCoreDesc + 276u);
    const uint solverBodyDeltaVel = solverBodyVelPool + accumulatedBodyDeltaVOffset * 16u;
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);

    const uint artiData = pxgArenaU(artiCoreDesc + 128u);
    const uint artiLinkData = pxgArenaU(artiCoreDesc + 136u);
    const uint maxLinks = pxgArenaU(artiCoreDesc + 248u);

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        GroupMemoryBarrierWithGroupSync();

        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint2 rigidId = PXG_SC_INVALID_RIGID_ID_WGSL;
        if (workIndex < tNumContacts)
        {
            rigidId = pxgArenaLdUint2(sortedRigidIds + workIndex * 8u);
            if (idx > 0u)
                pxgScSRigidId2Wgsl[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
                pxgScSRigidId2Wgsl[idx] = PXG_SC_INVALID_RIGID_ID_WGSL;
            else if (idx == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
                pxgScSRigidId2Wgsl[idx] = pxgArenaLdUint2(sortedRigidIds + (workIndex + 1u) * 8u);
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (!pxgScU64EqWgsl(rigidId, pxgScSRigidId2Wgsl[idx]))
            {
                float4 linVel = pxgArenaLdFloat4(deltaV + workIndex * 16u);
                float4 angVel = pxgArenaLdFloat4(deltaV + (workIndex + tNumContacts) * 16u);

                const uint2 preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2Wgsl[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID_WGSL;

                if (pxgScU64EqWgsl(rigidId, preBlockRigidId))
                {
                    linVel += pxgScSBlockLinDeltaV[groupId.x - 1u];
                    angVel += pxgScSBlockAngDeltaV[groupId.x - 1u];
                }

                if (rigidId.x != PXG_ARTI_INVALID_NODE)
                {
                    const uint solverBodyIndex = pxgArenaU(solverBodyIndices + rigidId.x * 4u);

                    if ((rigidId.y & 1u) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;
                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;
                        const uint linkID = rigidId.y >> 1u;
                        const uint artiLinkBlock = artiLinkData + (blockIndex * maxLinks + linkID) * 29184u;

                        pxgArenaStU8(artiData + blockIndex * 7168u + 7040u + artiIndexInBlock,
                            PXG_ARTI_HAS_IMPULSES);

                        const float denom = pxgArenaF(artiLinkBlock + 20992u + artiIndexInBlock * 4u);
                        const float ratio = 1.0f / denom;

                        PxgSpatialVector impulse;
                        impulse.top = pxgVec3(linVel.x, linVel.y, linVel.z) * ratio;
                        impulse.bottom = pxgVec3(angVel.x, angVel.y, angVel.z) * ratio;

                        pxgScAtomicAddSpatialVectorWgsl(artiLinkBlock + 11776u, -impulse, artiIndexInBlock);
                        pxgScAtomicAddSpatialVectorWgsl(artiLinkBlock + 14080u, -impulse, artiIndexInBlock);
                    }
                    else
                    {
                        const float denom = pxgArenaF(tempDenom + solverBodyIndex * 4u);
                        const float ratio = 1.0f / denom;

                        const uint linAddr = solverBodyDeltaVel + solverBodyIndex * 16u;
                        const uint angAddr = solverBodyDeltaVel + (solverBodyIndex + numSolverBodies) * 16u;
                        pxgArenaAtomicAddF(linAddr + 0u, linVel.x * ratio);
                        pxgArenaAtomicAddF(linAddr + 4u, linVel.y * ratio);
                        pxgArenaAtomicAddF(linAddr + 8u, linVel.z * ratio);
                        pxgArenaAtomicAddF(angAddr + 0u, angVel.x * ratio);
                        pxgArenaAtomicAddF(angAddr + 4u, angVel.y * ratio);
                        pxgArenaAtomicAddF(angAddr + 8u, angVel.z * ratio);
                    }
                }
            }
        }
    }
}
#else
groupshared uint64_t pxgScSRigidId[PXG_SC_ACCUMULATE_DELTA_BLOCK + 1u];
groupshared uint64_t pxgScSWarpRigidId[PXG_WARP_SIZE];
groupshared uint64_t pxgScSBlockRigidId;

groupshared uint64_t pxgScSBlockRigidId2[PXG_SC_ACCUMULATE_DELTA_GRID];
groupshared uint64_t pxgScSRigidId2[PXG_SC_ACCUMULATE_DELTA_BLOCK + 1u];

// ---------------------------------------------------------------------------
// accumulateDeltaVRigidFirstLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidFirstLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint64_t* sortedRigidIds, uint* numContacts, float4* deltaV, float4* blockDeltaV, uint64_t* blockRigidId)
{
    const uint numWarpsPerBlock = PXG_SC_ACCUMULATE_DELTA_BLOCK / PXG_WARP_SIZE;

    const uint tNumContacts = *numContacts;
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;

    if (groupThreadId.x < 4u)
    {
        pxgScSLinBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
        pxgScSAngBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (groupThreadId.x == 0u)
            pxgScSBlockRigidId = PXG_SC_INVALID_RIGID_ID;
    }
    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = blockDimX * (groupId.x * nbIterationsPerBlock + i) + groupThreadId.x;

        uint64_t rigidId = PXG_SC_INVALID_RIGID_ID;
        float4 linDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 angDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (workIndex < tNumContacts)
        {
            rigidId = sortedRigidIds[workIndex];
            pxgScSRigidId[groupThreadId.x] = rigidId;
            linDeltaV = deltaV[workIndex];
            angDeltaV = deltaV[workIndex + tNumContacts];
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint reductionRadius = 1u; reductionRadius < PXG_WARP_SIZE; reductionRadius <<= 1)
        {
            const uint lane = threadIndexInWarp - reductionRadius;

            const float4 linVal = pxgScShuffle4(linDeltaV, int(lane));
            const float4 angVal = pxgScShuffle4(angDeltaV, int(lane));

            if (threadIndexInWarp >= reductionRadius && workIndex < tNumContacts &&
                rigidId == pxgScSRigidId[PXG_WARP_SIZE * warpIndex + lane])
            {
                linDeltaV += linVal;
                angDeltaV += angVal;
            }
        }

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgScSLinWarpAccumulator[warpIndex] = linDeltaV;
            pxgScSAngWarpAccumulator[warpIndex] = angDeltaV;
            pxgScSWarpRigidId[warpIndex] = rigidId;
        }

        const float4 prevLinBlockAccumulator = pxgScSLinBlockAccumulator;
        const float4 prevAngBlockAccumulator = pxgScSAngBlockAccumulator;
        const uint64_t prevBlockRigidId = pxgScSBlockRigidId;

        GroupMemoryBarrierWithGroupSync();

        if (warpIndex == 0u)
        {
            float4 linDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 angDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);

            uint64_t warpRigidId = PXG_SC_INVALID_RIGID_ID;
            if (threadIndexInWarp < numWarpsPerBlock)
            {
                linDeltaV = pxgScSLinWarpAccumulator[threadIndexInWarp];
                angDeltaV = pxgScSAngWarpAccumulator[threadIndexInWarp];
                warpRigidId = pxgScSWarpRigidId[threadIndexInWarp];
            }

            float4 tLinDeltaV = linDeltaV;
            float4 tAngDeltaV = angDeltaV;

            for (uint reductionRadius = 1u; reductionRadius < numWarpsPerBlock; reductionRadius <<= 1)
            {
                const uint lane = threadIndexInWarp - reductionRadius;
                const float4 linVal = pxgScShuffle4(tLinDeltaV, int(lane));
                const float4 angVal = pxgScShuffle4(tAngDeltaV, int(lane));

                if (threadIndexInWarp >= reductionRadius && warpRigidId == pxgScSWarpRigidId[lane])
                {
                    tLinDeltaV += linVal;
                    tAngDeltaV += angVal;
                }
            }

            if (threadIndexInWarp == (numWarpsPerBlock - 1u))
            {
                if (pxgScSBlockRigidId != warpRigidId)
                {
                    pxgScSLinBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
                    pxgScSAngBlockAccumulator = float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
                pxgScSLinBlockAccumulator += tLinDeltaV;
                pxgScSAngBlockAccumulator += tAngDeltaV;
                pxgScSBlockRigidId = warpRigidId;
            }

            pxgScSLinWarpAccumulator[threadIndexInWarp] = tLinDeltaV;
            pxgScSAngWarpAccumulator[threadIndexInWarp] = tAngDeltaV;
        }
        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            float4 accumLin = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 accumAng = float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (warpIndex > 0u && rigidId == pxgScSWarpRigidId[warpIndex - 1u])
            {
                accumLin = pxgScSLinWarpAccumulator[warpIndex - 1u];
                accumAng = pxgScSAngWarpAccumulator[warpIndex - 1u];
            }

            if (i != 0u && rigidId == prevBlockRigidId)
            {
                accumLin += prevLinBlockAccumulator;
                accumAng += prevAngBlockAccumulator;
            }

            deltaV[workIndex] = linDeltaV + accumLin;
            deltaV[workIndex + tNumContacts] = angDeltaV + accumAng;
        }
    }

    if (groupThreadId.x == 0u)
    {
        blockDeltaV[groupId.x] = pxgScSLinBlockAccumulator;
        blockDeltaV[groupId.x + PXG_SC_ACCUMULATE_DELTA_GRID] = pxgScSAngBlockAccumulator;
        blockRigidId[groupId.x] = pxgScSBlockRigidId;
    }
}

// ---------------------------------------------------------------------------
// accumulateDeltaVRigidSecondLaunch

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint64_t* sortedRigidIds, uint* numContacts, float4* deltaV, float4* blockDeltaV, uint64_t* blockRigidId,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, bool isTGS)
{
    const uint tNumContacts = *numContacts;
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    float4 linBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint64_t tBlockRigidId = PXG_SC_INVALID_RIGID_ID;
    if (groupThreadId.x < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        linBlockDeltaV = blockDeltaV[groupThreadId.x];
        angBlockDeltaV = blockDeltaV[groupThreadId.x + PXG_SC_ACCUMULATE_DELTA_GRID];
        tBlockRigidId = blockRigidId[groupThreadId.x];

        pxgScSBlockLinDeltaV[groupThreadId.x] = linBlockDeltaV;
        pxgScSBlockAngDeltaV[groupThreadId.x] = angBlockDeltaV;
        pxgScSBlockRigidId2[groupThreadId.x] = tBlockRigidId;
    }

    GroupMemoryBarrierWithGroupSync();

    float4 tLinDeltaV = linBlockDeltaV;
    float4 tAngDeltaV = angBlockDeltaV;
    for (uint reductionRadius = 1u; reductionRadius < PXG_SC_ACCUMULATE_DELTA_GRID; reductionRadius <<= 1)
    {
        const uint lane = threadIndexInWarp - reductionRadius;
        const float4 linVal = pxgScShuffle4(tLinDeltaV, int(lane));
        const float4 angVal = pxgScShuffle4(tAngDeltaV, int(lane));

        if (threadIndexInWarp >= reductionRadius && tBlockRigidId == pxgScSBlockRigidId2[lane])
        {
            tLinDeltaV += linVal;
            tAngDeltaV += angVal;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaV[groupThreadId.x] = tLinDeltaV;
        pxgScSBlockAngDeltaV[groupThreadId.x] = tAngDeltaV;
        pxgScSBlockRigidId2[groupThreadId.x] = blockRigidId[groupThreadId.x];
    }

    GroupMemoryBarrierWithGroupSync();

    float4* solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    PxgArticulationBlockData* artiData = artiCoreDesc->mArticulationBlocks;
    PxgArticulationBlockLinkData* artiLinkData = artiCoreDesc->mArticulationLinkBlocks;

    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        GroupMemoryBarrierWithGroupSync();

        const uint workIndex = blockDimX * (groupId.x * nbIterationsPerBlock + i) + groupThreadId.x;

        uint64_t rigidId = PXG_SC_INVALID_RIGID_ID;
        if (workIndex < tNumContacts)
        {
            rigidId = sortedRigidIds[workIndex];
            if (groupThreadId.x > 0u)
                pxgScSRigidId2[groupThreadId.x - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
            {
                pxgScSRigidId2[groupThreadId.x] = PXG_SC_INVALID_RIGID_ID;
            }
            else if (groupThreadId.x == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
            {
                pxgScSRigidId2[groupThreadId.x] = sortedRigidIds[workIndex + 1u];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (rigidId != pxgScSRigidId2[groupThreadId.x])
            {
                float4 linVel = deltaV[workIndex];
                float4 angVel = deltaV[workIndex + tNumContacts];

                const uint64_t preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID;

                if (rigidId == preBlockRigidId)
                {
                    linVel += pxgScSBlockLinDeltaV[groupId.x - 1u];
                    angVel += pxgScSBlockAngDeltaV[groupId.x - 1u];
                }

                const PxgNodeIndex nodeId = pxgScNodeIndexFromU64(rigidId);

                uint solverBodyIndex = 0u;

                if (!pxgNodeIndexIsStaticBody(nodeId))
                {
                    const uint nodeIndex = pxgNodeIndexIndex(nodeId);
                    solverBodyIndex = prePrepDesc->solverBodyIndices[nodeIndex];

                    if (pxgNodeIndexIsArticulation(nodeId) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;

                        PxgArticulationBlockData articulation = artiData[blockIndex];
                        PxgArticulationBlockLinkData* artiLinks = &artiLinkData[blockIndex * maxLinks];

                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;

                        articulation.mStateDirty[artiIndexInBlock] = uint8_t(PXG_ARTI_HAS_IMPULSES);

                        const uint linkID = pxgNodeIndexArticulationLinkId(nodeId);

                        const float denom = max(1.0f, linVel.w);
                        const float ratio = 1.0f / denom;
                        linVel.w = 0.0f;

                        PxgSpatialVector impulse;
                        impulse.top = pxgVec3(linVel.x, linVel.y, linVel.z);
                        impulse.bottom = pxgVec3(angVel.x, angVel.y, angVel.z);

                        impulse.top = impulse.top * ratio;
                        impulse.bottom = impulse.bottom * ratio;

                        // OMPE-42519: accumulateRigidDeltas runs twice per
                        // iteration (attach pass + contact pass). Accumulate
                        // into both buffers so neither pass overwrites the other.
                        pxgAddSpatialVector(artiLinks[linkID].mScratchImpulse, -impulse, artiIndexInBlock);
                        pxgAddSpatialVector(artiLinks[linkID].mSolverSpatialImpulse, -impulse, artiIndexInBlock);
                    }
                    else
                    {
                        float4 linearVelocity = solverBodyDeltaVel[solverBodyIndex];
                        float4 angularVelocity = solverBodyDeltaVel[solverBodyIndex + numSolverBodies];

                        const float denom = max(1.0f, linVel.w);
                        const float ratio = 1.0f / denom;
                        linVel.w = 0.0f;

                        if (isTGS)
                        {
                            linearVelocity.x += linVel.x * ratio;
                            linearVelocity.y += linVel.y * ratio;
                            linearVelocity.z += linVel.z * ratio;
                            linearVelocity.w += angVel.x * ratio;
                            angularVelocity.x += angVel.y * ratio;
                            angularVelocity.y += angVel.z * ratio;
                        }
                        else
                        {
                            linearVelocity += linVel * ratio;
                            angularVelocity += angVel * ratio;
                        }

                        solverBodyDeltaVel[solverBodyIndex] = linearVelocity;
                        solverBodyDeltaVel[solverBodyIndex + numSolverBodies] = angularVelocity;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// clearDeltaVRigidSecondLaunchMulti

[shader("compute")]
[numthreads(512, 1, 1)]
void clearDeltaVRigidSecondLaunchMulti(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint64_t* sortedRigidIds, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc, float* tempDenom)
{
    const uint tNumContacts = *numContacts;
    const uint idx = groupThreadId.x;

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;
    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    PxgArticulationBlockLinkData* artiLinkData = artiCoreDesc->mArticulationLinkBlocks;

    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint64_t rigidId = PXG_SC_INVALID_RIGID_ID;
        if (workIndex < tNumContacts)
        {
            rigidId = sortedRigidIds[workIndex];
            if (idx > 0u)
                pxgScSRigidId2[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
            {
                pxgScSRigidId2[idx] = PXG_SC_INVALID_RIGID_ID;
            }
            else if (groupThreadId.x == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
            {
                pxgScSRigidId2[idx] = sortedRigidIds[workIndex + 1u];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (rigidId != pxgScSRigidId2[idx])
            {
                const PxgNodeIndex nodeId = pxgScNodeIndexFromU64(rigidId);

                uint solverBodyIndex = 0u;

                if (!pxgNodeIndexIsStaticBody(nodeId))
                {
                    const uint nodeIndex = pxgNodeIndexIndex(nodeId);
                    solverBodyIndex = prePrepDesc->solverBodyIndices[nodeIndex];

                    if (pxgNodeIndexIsArticulation(nodeId) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;

                        PxgArticulationBlockLinkData* artiLinks = &artiLinkData[blockIndex * maxLinks];

                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;

                        const uint linkID = pxgNodeIndexArticulationLinkId(nodeId);

                        artiLinks[linkID].mDeltaScale[artiIndexInBlock] = 0.0f;
                    }
                    else
                    {
                        tempDenom[solverBodyIndex] = 0.0f;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// accumulateDeltaVRigidSecondLaunchMultiStage1

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunchMultiStage1(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint64_t* sortedRigidIds, uint* numContacts, float4* deltaV, float4* blockDeltaV, uint64_t* blockRigidId,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float* tempDenom, bool useLocalRelax,
    float globalRelaxationCoefficient, bool isTGS)
{
    const uint tNumContacts = *numContacts;
    const uint idx = groupThreadId.x;

    const uint threadIndexInWarp = idx & (PXG_WARP_SIZE - 1u);

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;

    float4 linBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint64_t tBlockRigidId = PXG_SC_INVALID_RIGID_ID;
    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        linBlockDeltaV = blockDeltaV[idx];
        tBlockRigidId = blockRigidId[idx];

        pxgScSBlockLinDeltaVW[idx] = linBlockDeltaV.w;
        pxgScSBlockRigidId2[idx] = tBlockRigidId;
    }

    GroupMemoryBarrierWithGroupSync();

    float tLinDeltaVW = linBlockDeltaV.w;
    for (uint reductionRadius = 1u; reductionRadius < PXG_SC_ACCUMULATE_DELTA_GRID; reductionRadius <<= 1)
    {
        const uint lane = threadIndexInWarp - reductionRadius;
        const float w = pxgScShuffle1(tLinDeltaVW, int(lane));

        if (threadIndexInWarp >= reductionRadius && tBlockRigidId == pxgScSBlockRigidId2[lane])
        {
            tLinDeltaVW += w;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaVW[idx] = tLinDeltaVW;
        pxgScSBlockRigidId2[idx] = blockRigidId[idx];
    }

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    GroupMemoryBarrierWithGroupSync();

    PxgArticulationBlockLinkData* artiLinkData = artiCoreDesc->mArticulationLinkBlocks;

    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint64_t rigidId = PXG_SC_INVALID_RIGID_ID;
        if (workIndex < tNumContacts)
        {
            rigidId = sortedRigidIds[workIndex];
            if (idx > 0u)
                pxgScSRigidId2[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
            {
                pxgScSRigidId2[idx] = PXG_SC_INVALID_RIGID_ID;
            }
            else if (groupThreadId.x == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
            {
                pxgScSRigidId2[idx] = sortedRigidIds[workIndex + 1u];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            if (rigidId != pxgScSRigidId2[idx])
            {
                float linVelW = deltaV[workIndex].w;

                const uint64_t preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID;

                if (rigidId == preBlockRigidId)
                {
                    linVelW += pxgScSBlockLinDeltaVW[groupId.x - 1u];
                }

                const PxgNodeIndex nodeId = pxgScNodeIndexFromU64(rigidId);

                uint solverBodyIndex = 0u;

                if (!pxgNodeIndexIsStaticBody(nodeId))
                {
                    const uint nodeIndex = pxgNodeIndexIndex(nodeId);
                    solverBodyIndex = prePrepDesc->solverBodyIndices[nodeIndex];

                    float denom = globalRelaxationCoefficient;

                    if (useLocalRelax)
                        denom = max(denom, linVelW);

                    if (pxgNodeIndexIsArticulation(nodeId) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;

                        PxgArticulationBlockLinkData* artiLinks = &artiLinkData[blockIndex * maxLinks];

                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;

                        const uint linkID = pxgNodeIndexArticulationLinkId(nodeId);

                        pxgAtomicAdd(&artiLinks[linkID].mDeltaScale[artiIndexInBlock], denom);
                    }
                    else
                    {
                        pxgAtomicAdd(&tempDenom[solverBodyIndex], denom);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// accumulateDeltaVRigidSecondLaunchMultiStage2

[shader("compute")]
[numthreads(512, 1, 1)]
void accumulateDeltaVRigidSecondLaunchMultiStage2(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    uint64_t* sortedRigidIds, uint* numContacts, float4* deltaV, float4* blockDeltaV, uint64_t* blockRigidId,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float* tempDenom, bool useLocalRelax,
    float globalRelaxationCoefficient, bool isTGS)
{
    const uint tNumContacts = *numContacts;
    const uint idx = groupThreadId.x;

    const uint threadIndexInWarp = idx & (PXG_WARP_SIZE - 1u);

    const uint totalBlockRequired =
        (tNumContacts + (PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)) / PXG_SC_ACCUMULATE_DELTA_BLOCK;

    float4 linBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angBlockDeltaV = float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint64_t tBlockRigidId = PXG_SC_INVALID_RIGID_ID;
    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        linBlockDeltaV = blockDeltaV[idx];
        angBlockDeltaV = blockDeltaV[idx + PXG_SC_ACCUMULATE_DELTA_GRID];
        tBlockRigidId = blockRigidId[idx];

        pxgScSBlockLinDeltaV[idx] = linBlockDeltaV;
        pxgScSBlockAngDeltaV[idx] = angBlockDeltaV;
        pxgScSBlockRigidId2[idx] = tBlockRigidId;
    }

    GroupMemoryBarrierWithGroupSync();

    float4 tLinDeltaV = linBlockDeltaV;
    float4 tAngDeltaV = angBlockDeltaV;
    for (uint reductionRadius = 1u; reductionRadius < PXG_SC_ACCUMULATE_DELTA_GRID; reductionRadius <<= 1)
    {
        const uint lane = threadIndexInWarp - reductionRadius;
        const float4 linVal = pxgScShuffle4(tLinDeltaV, int(lane));
        const float4 angVal = pxgScShuffle4(tAngDeltaV, int(lane));

        if (threadIndexInWarp >= reductionRadius && tBlockRigidId == pxgScSBlockRigidId2[lane])
        {
            tLinDeltaV += linVal;
            tAngDeltaV += angVal;
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (idx < PXG_SC_ACCUMULATE_DELTA_GRID)
    {
        pxgScSBlockLinDeltaV[idx] = tLinDeltaV;
        pxgScSBlockAngDeltaV[idx] = tAngDeltaV;
        pxgScSBlockRigidId2[idx] = blockRigidId[idx];
    }

    const uint numIterationPerBlock =
        (totalBlockRequired + (PXG_SC_ACCUMULATE_DELTA_GRID - 1u)) / PXG_SC_ACCUMULATE_DELTA_GRID;

    GroupMemoryBarrierWithGroupSync();

    float4* solverBodyDeltaVel =
        sharedDesc->iterativeData.solverBodyVelPool + solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;

    PxgArticulationBlockData* artiData = artiCoreDesc->mArticulationBlocks;
    PxgArticulationBlockLinkData* artiLinkData = artiCoreDesc->mArticulationLinkBlocks;

    const uint maxLinks = artiCoreDesc->mMaxLinksPerArticulation;

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_SC_ACCUMULATE_DELTA_BLOCK + idx + numIterationPerBlock * groupId.x * blockDimX;

        uint64_t rigidId = PXG_SC_INVALID_RIGID_ID;
        if (workIndex < tNumContacts)
        {
            rigidId = sortedRigidIds[workIndex];
            if (idx > 0u)
                pxgScSRigidId2[idx - 1u] = rigidId;

            if (workIndex == tNumContacts - 1u)
            {
                pxgScSRigidId2[idx] = PXG_SC_INVALID_RIGID_ID;
            }
            else if (groupThreadId.x == PXG_SC_ACCUMULATE_DELTA_BLOCK - 1u)
            {
                pxgScSRigidId2[idx] = sortedRigidIds[workIndex + 1u];
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < tNumContacts)
        {
            float4 accumLin = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 accumAng = float4(0.0f, 0.0f, 0.0f, 0.0f);

            if (rigidId != pxgScSRigidId2[idx])
            {
                float4 linVel = deltaV[workIndex];
                float4 angVel = deltaV[workIndex + tNumContacts];

                const uint64_t preBlockRigidId =
                    groupId.x > 0u ? pxgScSBlockRigidId2[groupId.x - 1u] : PXG_SC_INVALID_RIGID_ID;

                if (rigidId == preBlockRigidId)
                {
                    linVel += pxgScSBlockLinDeltaV[groupId.x - 1u];
                    angVel += pxgScSBlockAngDeltaV[groupId.x - 1u];
                }

                const PxgNodeIndex nodeId = pxgScNodeIndexFromU64(rigidId);

                uint solverBodyIndex = 0u;

                if (!pxgNodeIndexIsStaticBody(nodeId))
                {
                    const uint nodeIndex = pxgNodeIndexIndex(nodeId);
                    solverBodyIndex = prePrepDesc->solverBodyIndices[nodeIndex];

                    if (pxgNodeIndexIsArticulation(nodeId) != 0u)
                    {
                        const uint blockIndex = solverBodyIndex / PXG_WARP_SIZE;

                        PxgArticulationBlockData articulation = artiData[blockIndex];
                        PxgArticulationBlockLinkData* artiLinks = &artiLinkData[blockIndex * maxLinks];

                        const uint artiIndexInBlock = solverBodyIndex % PXG_WARP_SIZE;

                        articulation.mStateDirty[artiIndexInBlock] = uint8_t(PXG_ARTI_HAS_IMPULSES);

                        const uint linkID = pxgNodeIndexArticulationLinkId(nodeId);

                        const float denom = artiLinks[linkID].mDeltaScale[artiIndexInBlock];
                        const float ratio = 1.0f / denom;

                        PxgSpatialVector impulse;
                        impulse.top = pxgVec3(linVel.x, linVel.y, linVel.z);
                        impulse.bottom = pxgVec3(angVel.x, angVel.y, angVel.z);

                        impulse.top = impulse.top * ratio;
                        impulse.bottom = impulse.bottom * ratio;

                        pxgScAtomicAddSpatialVector(&artiLinks[linkID].mScratchImpulse, -impulse,
                            artiIndexInBlock);
                        // OMPE-42519: see accumulateDeltaVRigidSecondLaunch above.
                        pxgScAtomicAddSpatialVector(&artiLinks[linkID].mSolverSpatialImpulse, -impulse,
                            artiIndexInBlock);
                    }
                    else
                    {
                        const float denom = tempDenom[solverBodyIndex];
                        const float ratio = 1.0f / denom;

                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex].x, linVel.x * ratio);
                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex].y, linVel.y * ratio);
                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex].z, linVel.z * ratio);
                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex + numSolverBodies].x, angVel.x * ratio);
                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex + numSolverBodies].y, angVel.y * ratio);
                        pxgAtomicAdd(&solverBodyDeltaVel[solverBodyIndex + numSolverBodies].z, angVel.z * ratio);
                    }
                }
            }
        }
    }
}
#endif
