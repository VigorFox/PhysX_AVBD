// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of
// gpusimulationcontroller/src/CUDA/updateTransformAndBoundArray.cu
// (7 entry points).
//
// Portability notes:
//   * `__shared__` scan scratch becomes file-scope `groupshared`.
//   * `__ballot_sync` / `__popc` become `pxgBallot` / `countbits`.
//   * `warpScan<Op, T, LOG2_N>` from reduction.cuh becomes
//     `pxgScWarpScanAdd(nbElems, lane, value)`.
//   * `binarySearch<T>` becomes `pxgSearchSorted`.

#include "pxg_sc_descs_sim.slang"
#include "pxg_sc_runtime.slang"

#if !PXG_WGSL
// reduction.cuh warpScan<AddOpPxU32, PxU32, LOG2_NB_ELEMS>: inclusive scan over
// the first nbElems lanes.
uint pxgScWarpScanAdd(uint nbElems, uint threadIndexInWarp, uint value)
{
    uint val = value;
    for (uint i = 1u; i < nbElems; i <<= 1)
    {
        const uint temp = pxgShflUp(val, i);
        if (threadIndexInWarp >= i)
            val += temp;
    }
    return val;
}
#endif

groupshared uint pxgScFrozenWarpAccumulator[PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_BLOCK / PXG_WARP_SIZE];
groupshared uint pxgScUnfrozenWarpAccumulator[PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_BLOCK / PXG_WARP_SIZE];
groupshared uint pxgScFrozenBlockAccumulator;
groupshared uint pxgScUnfrozenBlockAccumulator;
groupshared uint pxgScFrozenBlockAccum[PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_GRID];
groupshared uint pxgScUnfrozenBlockAccum[PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_GRID];

#if PXG_WGSL
struct PxgSimulationCoreDescWgsl
{
    uint mChangedAABBMgrHandles;
    uint mFrozen;
    uint mUnfrozen;
    uint mFrozenBlockAndRes;
    uint mUnfrozenBlockAndRes;
    uint mUpdated;
    uint mActivate;
    uint mDeactivate;
    uint mBodySimBufferDeviceData;
    uint mShapeSimsBufferDeviceData;
    uint mArticulationPool;
    uint mArticulationSleepDataPool;
    uint mTransformCache;
    uint mBounds;
    uint mBodyDataIndices;
    uint mSleepData;
    uint mShapes;
    uint mNbTotalShapes;
    uint mBitMapWordCounts;
    uint mTotalFrozenShapes;
    uint mTotalUnfrozenShapes;
    float mSpeculativeBoundsLeadTime;
};

PxgSimulationCoreDescWgsl pxgArenaLdSimulationCoreDescWgsl(uint w)
{
    PxgSimulationCoreDescWgsl d;
    d.mChangedAABBMgrHandles = pxgArenaU(w + 0u);
    d.mFrozen = pxgArenaU(w + 8u);
    d.mUnfrozen = pxgArenaU(w + 16u);
    d.mFrozenBlockAndRes = pxgArenaU(w + 24u);
    d.mUnfrozenBlockAndRes = pxgArenaU(w + 32u);
    d.mUpdated = pxgArenaU(w + 40u);
    d.mActivate = pxgArenaU(w + 48u);
    d.mDeactivate = pxgArenaU(w + 56u);
    d.mBodySimBufferDeviceData = pxgArenaU(w + 64u);
    d.mShapeSimsBufferDeviceData = pxgArenaU(w + 72u);
    d.mArticulationPool = pxgArenaU(w + 80u);
    d.mArticulationSleepDataPool = pxgArenaU(w + 88u);
    d.mTransformCache = pxgArenaU(w + 96u);
    d.mBounds = pxgArenaU(w + 104u);
    d.mBodyDataIndices = pxgArenaU(w + 112u);
    d.mSleepData = pxgArenaU(w + 120u);
    d.mShapes = pxgArenaU(w + 128u);
    d.mNbTotalShapes = pxgArenaU(w + 136u);
    d.mBitMapWordCounts = pxgArenaU(w + 140u);
    d.mTotalFrozenShapes = pxgArenaU(w + 144u);
    d.mTotalUnfrozenShapes = pxgArenaU(w + 148u);
    d.mSpeculativeBoundsLeadTime = asfloat(pxgArenaU(w + 152u));
    return d;
}

PxBounds3Mirror pxgSweepBoundsByVelocity(PxBounds3Mirror b, PxgVec3 comPos,
    PxgVec3 linVel, PxgVec3 angVel, float leadDt)
{
    const PxgVec3 center = (b.minimum + b.maximum) * 0.5f;
    const PxgVec3 halfExt = (b.maximum - b.minimum) * 0.5f;
    const PxgVec3 vCenter = linVel + pxgCross(angVel, center - comPos);
    PxgVec3 disp = vCenter * leadDt;
    disp.x = clamp(disp.x, -1.5f, 1.5f);
    disp.y = clamp(disp.y, -1.5f, 1.5f);
    disp.z = clamp(disp.z, -1.5f, 1.5f);

    const PxgVec3 aw = pxgVec3(abs(angVel.x), abs(angVel.y), abs(angVel.z)) * leadDt;
    const float maxExt = max(halfExt.x, max(halfExt.y, halfExt.z));
    const float rotCap = min(maxExt, 1.0f);
    const float speedSq = pxgDot(vCenter, vCenter);
    const float angSq = pxgDot(angVel, angVel);
    // Small isotropic lead margin only for actively moving/rotating bodies so accelerating
    // bodies from rest register BP pairs before contact while resting stacks have 0 bloat.
    const float movePad = (speedSq > 0.0025f || angSq > 0.01f) ? 0.04f : 0.0f;
    const PxgVec3 rotPad = pxgVec3(
        min(aw.y * halfExt.z + aw.z * halfExt.y, rotCap) + movePad,
        min(aw.z * halfExt.x + aw.x * halfExt.z, rotCap) + movePad,
        min(aw.x * halfExt.y + aw.y * halfExt.x, rotCap) + movePad);

    PxBounds3Mirror out;
    out.minimum = b.minimum + pxgMinimum(disp, pxgVec3Zero()) - rotPad;
    out.maximum = b.maximum + pxgMaximum(disp, pxgVec3Zero()) + rotPad;
    return out;
}

uint pxgSearchSortedWgsl(uint data, uint numElements, uint value)
{
    uint left = 0u;
    uint right = numElements;
    while ((right - left) > 1u)
    {
        const uint pos = (left + right) >> 1u;
        const uint element = pxgArenaU(data + pos * 4u);
        if (element <= value)
            left = pos;
        else
            right = pos;
    }
    return left;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void mergeTransformCacheAndBoundArrayChanges(uint deviceBounds, uint deviceTransforms, uint updateActorDesc,
    uint boundsArray, uint transformsArray, uint changes, uint numChanges,
    uint bodies, uint instances, uint shapes,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint idx = groupId.x * pxgBlockDimX(256u) + groupThreadId.x;
    if (idx < numChanges)
    {
        const uint indexTo = pxgArenaU(changes + idx * 8u + 0u);
        const uint rawFrom = pxgArenaU(changes + idx * 8u + 4u);
        const uint indexFrom = rawFrom & 0x7FFFFFFFu;
        const bool isNew = (rawFrom & (1u << 31u)) != 0u;
        if (isNew)
        {
            pxgArenaStBounds3MirrorWgsl(deviceBounds + indexTo * 24u,
                pxgArenaLdBounds3MirrorWgsl(boundsArray + indexFrom * 24u));
            pxgArenaStUint4(deviceTransforms + indexTo * 32u + 0u,
                pxgArenaLdUint4(transformsArray + indexFrom * 32u + 0u));
            pxgArenaStUint4(deviceTransforms + indexTo * 32u + 16u,
                pxgArenaLdUint4(transformsArray + indexFrom * 32u + 16u));
        }
        else if (indexTo == indexFrom)
        {
            // Resident rigid body gained a new shape; compose from device body2World.
            const PxgShapeSimWgsl shape = pxgArenaLdShapeSimWgsl(instances + indexTo * 72u);
            const PxgNodeIndexWgsl node = shape.mBodySimIndex;
            if (pxgNodeIndexIsStaticBodyWgsl(node) || pxgNodeIndexIsArticulationWgsl(node) != 0u)
                return;
            const uint bodyAddr = bodies + pxgNodeIndexIndexWgsl(node) * 224u;
            const PxgTransform body2World = pxgArenaLdTransform(bodyAddr + 112u);
            const PxgTransform body2Actor = pxgArenaLdTransform(bodyAddr + 144u);
            const PxgTransform pose = pxgGetAbsPose(body2World, shape.mTransform, body2Actor);
            pxgUpdateCacheAndBoundWgsl(pose, shape, indexTo, deviceTransforms, deviceBounds, shapes, true);
        }
        else
        {
            pxgArenaStBounds3MirrorWgsl(deviceBounds + indexTo * 24u,
                pxgArenaLdBounds3MirrorWgsl(deviceBounds + indexFrom * 24u));
            pxgArenaStUint4(deviceTransforms + indexTo * 32u + 0u,
                pxgArenaLdUint4(deviceTransforms + indexFrom * 32u + 0u));
            pxgArenaStUint4(deviceTransforms + indexTo * 32u + 16u,
                pxgArenaLdUint4(deviceTransforms + indexFrom * 32u + 16u));

            const uint mUpdated = pxgArenaU(updateActorDesc + 48u);
            pxgArenaSetU(mUpdated + indexTo * 4u, pxgArenaU(mUpdated + indexFrom * 4u));
            pxgArenaSetU(mUpdated + indexFrom * 4u, 0u);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateTransformCacheAndBoundArrayLaunch(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgSimulationCoreDescWgsl d = pxgArenaLdSimulationCoreDescWgsl(scDesc);
    const uint gNumShapes = d.mNbTotalShapes;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    for (uint i = idx; i < gNumShapes; i += blockDimX * gridDimX)
    {
        const PxgShapeSimWgsl shapeSim = pxgArenaLdShapeSimWgsl(d.mShapeSimsBufferDeviceData + i * 72u);
        const PxgNodeIndexWgsl bodySimNodeIndex = shapeSim.mBodySimIndex;

        if (!pxgNodeIndexIsStaticBodyWgsl(bodySimNodeIndex))
        {
            const uint elementIndex = i;
            const uint bodySimIndex = pxgNodeIndexIndexWgsl(bodySimNodeIndex);
            const uint bodyAddr = d.mBodySimBufferDeviceData + bodySimIndex * 224u;

            const uint shapeFlags = shapeSim.mShapeFlags;
            const bool isBP = (shapeFlags & (PXG_SC_SHAPE_SIMULATION_SHAPE | PXG_SC_SHAPE_TRIGGER_SHAPE)) != 0u;
            const bool isBPOrSq = (shapeFlags & (PXG_SC_SHAPE_SIMULATION_SHAPE | PXG_SC_SHAPE_TRIGGER_SHAPE |
                PXG_SC_SHAPE_SCENE_QUERY_SHAPE)) != 0u;

            if (pxgNodeIndexIsArticulationWgsl(bodySimNodeIndex) == 0u)
            {
                const uint activeNodeIndex = pxgArenaU(d.mBodyDataIndices + bodySimIndex * 4u);

                if (activeNodeIndex != 0xFFFFFFFFu)
                {
                    const uint internalFlags = pxgArenaU(d.mSleepData + activeNodeIndex * 8u + 4u);
                    const PxgTransform body2World = pxgArenaLdTransform(bodyAddr + 112u);

                    if ((internalFlags & PXG_SC_RB_FREEZE_THIS_FRAME) != 0u &&
                        (internalFlags & PXG_SC_RB_FROZEN) != 0u)
                    {
                        pxgArenaSetU(d.mFrozen + i * 4u, 1u);
                        pxgArenaSetU(d.mTransformCache + elementIndex * 32u + 28u, PXG_SC_TRANSFORM_FROZEN);
                    }
                    else if ((internalFlags & PXG_SC_RB_UNFREEZE_THIS_FRAME) != 0u)
                    {
                        pxgArenaSetU(d.mUnfrozen + i * 4u, 1u);
                    }

                    if ((internalFlags & PXG_SC_RB_FROZEN) == 0u ||
                        (internalFlags & PXG_SC_RB_FREEZE_THIS_FRAME) != 0u)
                    {
                        if (isBP)
                            pxgArenaSetU(d.mUpdated + elementIndex * 4u, 1u);

                        const PxgTransform body2Actor = pxgArenaLdTransform(bodyAddr + 144u);
                        const PxgTransform absPos = pxgGetAbsPose(body2World, shapeSim.mTransform, body2Actor);

                        pxgUpdateCacheAndBoundWgsl(absPos, shapeSim, elementIndex, d.mTransformCache,
                            d.mBounds, d.mShapes, isBPOrSq);

                        if (isBP && d.mSpeculativeBoundsLeadTime > 0.0f)
                        {
                            const float4 linInvM = pxgArenaLdFloat4(bodyAddr + 0u);
                            const float4 angPen = pxgArenaLdFloat4(bodyAddr + 16u);
                            const uint bAddr = d.mBounds + elementIndex * 24u;
                            const PxBounds3Mirror swept = pxgSweepBoundsByVelocity(
                                pxgArenaLdBounds3MirrorWgsl(bAddr), body2World.p,
                                pxgVec3(linInvM.x, linInvM.y, linInvM.z),
                                pxgVec3(angPen.x, angPen.y, angPen.z),
                                d.mSpeculativeBoundsLeadTime);
                            pxgArenaStBounds3MirrorWgsl(bAddr, swept);
                        }
                    }

                    if ((internalFlags & PXG_SC_RB_ACTIVATE_THIS_FRAME) != 0u)
                        pxgArenaSetU(d.mActivate + bodySimIndex * 4u, 1u);
                    else if ((internalFlags & PXG_SC_RB_DEACTIVATE_THIS_FRAME) != 0u)
                        pxgArenaSetU(d.mDeactivate + bodySimIndex * 4u, 1u);
                }
            }
            else
            {
                const uint articulationId = pxgArenaU(bodyAddr + 176u);
                const uint artiAddr = d.mArticulationPool + articulationId * 496u;
                const uint internalFlags = pxgArenaU(d.mArticulationSleepDataPool + articulationId * 8u + 4u);
                const uint linkId = pxgNodeIndexArticulationLinkIdWgsl(bodySimNodeIndex);

                const PxgTransform body2World =
                    pxgArenaLdTransform(pxgArenaU(artiAddr + 176u) + linkId * 28u);

                if (isBP)
                    pxgArenaSetU(d.mUpdated + elementIndex * 4u, 1u);

                const PxgTransform body2Actor =
                    pxgArenaLdTransform(pxgArenaU(artiAddr + 192u) + linkId * 28u);

                const PxgTransform absPos = pxgGetAbsPose(body2World, shapeSim.mTransform, body2Actor);

                pxgUpdateCacheAndBoundWgsl(absPos, shapeSim, elementIndex, d.mTransformCache,
                    d.mBounds, d.mShapes, isBPOrSq);

                if (isBP && d.mSpeculativeBoundsLeadTime > 0.0f)
                {
                    const uint motionVelsPtr = pxgArenaU(artiAddr + 56u);
                    if (motionVelsPtr != 0u)
                    {
                        const uint mvAddr = motionVelsPtr + linkId * 24u;
                        const PxgVec3 angVel = pxgArenaLdVec3(mvAddr + 0u);
                        const PxgVec3 linVel = pxgArenaLdVec3(mvAddr + 12u);
                        const uint bAddr = d.mBounds + elementIndex * 24u;
                        const PxBounds3Mirror swept = pxgSweepBoundsByVelocity(
                            pxgArenaLdBounds3MirrorWgsl(bAddr), body2World.p,
                            linVel, angVel, d.mSpeculativeBoundsLeadTime);
                        pxgArenaStBounds3MirrorWgsl(bAddr, swept);
                    }
                }

                if ((internalFlags & PXG_SC_RB_ACTIVATE_THIS_FRAME) != 0u)
                    pxgArenaSetU(d.mActivate + bodySimIndex * 4u, 1u);
                else if ((internalFlags & PXG_SC_RB_DEACTIVATE_THIS_FRAME) != 0u)
                    pxgArenaSetU(d.mDeactivate + bodySimIndex * 4u, 1u);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateChangedAABBMgrHandlesLaunch(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgSimulationCoreDescWgsl d = pxgArenaLdSimulationCoreDescWgsl(scDesc);
    const uint gNumElements = d.mBitMapWordCounts * 32u;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint stride = blockDimX * max(1u, pxgGridDimX());
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    for (uint blockBase = groupId.x * blockDimX; blockBase < gNumElements; blockBase += stride)
    {
        const uint i = blockBase + groupThreadId.x;
        const uint updateBit = i < gNumElements ? pxgArenaU(d.mUpdated + i * 4u) : 0u;
        const uint word = pxgBallot(updateBit != 0u);

        if (i < gNumElements && threadIndexInWarp == 0u)
            pxgArenaSetU(d.mChangedAABBMgrHandles + (i / PXG_WARP_SIZE) * 4u, word);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void mergeChangedAABBMgrHandlesLaunch(uint updateActorDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgUpdateActorDataDescWgsl ad = pxgArenaLdUpdateActorDataDescWgsl(updateActorDesc);
    const uint gNumElements = ad.mBitMapWordCounts * 32u;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint stride = blockDimX * max(1u, pxgGridDimX());
    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    for (uint blockBase = groupId.x * blockDimX; blockBase < gNumElements; blockBase += stride)
    {
        const uint i = blockBase + groupThreadId.x;
        const uint updateBit = i < gNumElements ? pxgArenaU(ad.mUpdated + i * 4u) : 0u;
        const uint word = pxgBallot(updateBit != 0u);

        if (i < gNumElements && threadIndexInWarp == 0u)
        {
            const uint dstAddr = ad.mChangedAABBMgrHandles + (i / PXG_WARP_SIZE) * 4u;
            pxgArenaSetU(dstAddr, pxgArenaU(dstAddr) | word);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void computeFrozenAndUnfrozenHistogramLaunch(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint WARP_PERBLOCK_SIZE =
        PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_BLOCK / PXG_WARP_SIZE;

    const PxgSimulationCoreDescWgsl d = pxgArenaLdSimulationCoreDescWgsl(scDesc);
    const uint gNbTotalShapes = pxgWgUniform(d.mNbTotalShapes);
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint nbBlocksRequired = (gNbTotalShapes + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (idx == 0u)
    {
        pxgScFrozenBlockAccumulator = 0u;
        pxgScUnfrozenBlockAccumulator = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint frozen = 0u;
        uint unfrozen = 0u;
        if (workIndex < gNbTotalShapes)
        {
            frozen = pxgArenaU(d.mFrozen + workIndex * 4u);
            unfrozen = pxgArenaU(d.mUnfrozen + workIndex * 4u);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint frozenAccumVal = countbits(pxgBallot(frozen != 0u) & threadMask);
        const uint unfrozenAccumVal = countbits(pxgBallot(unfrozen != 0u) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgScFrozenWarpAccumulator[warpIndex] = frozenAccumVal + frozen;
            pxgScUnfrozenWarpAccumulator[warpIndex] = unfrozenAccumVal + unfrozen;
        }

        const uint prevFrozenBlockAccumulator = pxgScFrozenBlockAccumulator;
        const uint prevUnfrozenBlockAccumulator = pxgScUnfrozenBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        if (idx == 0u)
        {
            uint fAcc = 0u;
            uint uAcc = 0u;
            for (uint w = 0u; w < WARP_PERBLOCK_SIZE; ++w)
            {
                const uint fVal = pxgScFrozenWarpAccumulator[w];
                const uint uVal = pxgScUnfrozenWarpAccumulator[w];
                pxgScFrozenWarpAccumulator[w] = fAcc;
                pxgScUnfrozenWarpAccumulator[w] = uAcc;
                fAcc += fVal;
                uAcc += uVal;
            }
            pxgScFrozenBlockAccumulator += fAcc;
            pxgScUnfrozenBlockAccumulator += uAcc;
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < gNbTotalShapes)
        {
            pxgArenaSetU(d.mFrozen + workIndex * 4u,
                frozenAccumVal + prevFrozenBlockAccumulator + pxgScFrozenWarpAccumulator[warpIndex]);
            pxgArenaSetU(d.mUnfrozen + workIndex * 4u,
                unfrozenAccumVal + prevUnfrozenBlockAccumulator + pxgScUnfrozenWarpAccumulator[warpIndex]);
        }
    }

    if (idx == 0u)
    {
        pxgArenaSetU(d.mFrozenBlockAndRes + groupId.x * 4u, pxgScFrozenBlockAccumulator);
        pxgArenaSetU(d.mUnfrozenBlockAndRes + groupId.x * 4u, pxgScUnfrozenBlockAccumulator);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void outputFrozenAndUnfrozenHistogram(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint nbBlocks = PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_GRID;
    const PxgSimulationCoreDescWgsl d = pxgArenaLdSimulationCoreDescWgsl(scDesc);
    const uint idx = groupThreadId.x;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gNbTotalShapes = d.mNbTotalShapes;

    if (idx == 0u)
    {
        uint fAcc = 0u;
        uint uAcc = 0u;
        for (uint k = 0u; k < nbBlocks; ++k)
        {
            const uint fVal = pxgArenaU(d.mFrozenBlockAndRes + k * 4u);
            const uint uVal = pxgArenaU(d.mUnfrozenBlockAndRes + k * 4u);
            pxgScFrozenBlockAccum[k] = fAcc;
            pxgScUnfrozenBlockAccum[k] = uAcc;
            fAcc += fVal;
            uAcc += uVal;
        }
        if (groupId.x == 0u)
        {
            pxgArenaSetU(scDesc + 144u, fAcc);
            pxgArenaSetU(scDesc + 148u, uAcc);
        }
    }

    const uint totalBlockRequired = (gNbTotalShapes + (blockDimX - 1u)) / blockDimX;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    GroupMemoryBarrierWithGroupSync();

    const uint frozenBlockAccum = pxgScFrozenBlockAccum[groupId.x];
    const uint unfrozenBlockAccum = pxgScUnfrozenBlockAccum[groupId.x];

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + numIterationPerBlock * groupId.x * blockDimX;

        if (workIndex < gNbTotalShapes)
        {
            const uint fAddr = d.mFrozen + workIndex * 4u;
            const uint uAddr = d.mUnfrozen + workIndex * 4u;
            pxgArenaSetU(fAddr, pxgArenaU(fAddr) + frozenBlockAccum);
            pxgArenaSetU(uAddr, pxgArenaU(uAddr) + unfrozenBlockAccum);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void createFrozenAndUnfrozenArray(uint scDesc,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const PxgSimulationCoreDescWgsl d = pxgArenaLdSimulationCoreDescWgsl(scDesc);
    const uint gNbTotalShapes = pxgWgUniform(d.mNbTotalShapes);
    const uint gNbFrozenTotalShapes = d.mTotalFrozenShapes;
    const uint gNbUnfrozenTotalShapes = d.mTotalUnfrozenShapes;
    const uint blockDimX = pxgBlockDimX(256u);
    const uint gridDimX = max(1u, pxgGridDimX());
    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    for (uint i = idx; i < gNbFrozenTotalShapes; i += blockDimX * gridDimX)
        pxgArenaSetU(d.mFrozenBlockAndRes + i * 4u, pxgSearchSortedWgsl(d.mFrozen, gNbTotalShapes, i));

    for (uint i = idx; i < gNbUnfrozenTotalShapes; i += blockDimX * gridDimX)
        pxgArenaSetU(d.mUnfrozenBlockAndRes + i * 4u, pxgSearchSortedWgsl(d.mUnfrozen, gNbTotalShapes, i));
}
#else
// ---------------------------------------------------------------------------
// mergeTransformCacheAndBoundArrayChanges

[shader("compute")]
[numthreads(256, 1, 1)]
void mergeTransformCacheAndBoundArrayChanges(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxBounds3Mirror* deviceBounds, PxsCachedTransform* deviceTransforms, PxgUpdateActorDataDesc* updateActorDesc,
    PxBounds3Mirror* boundsArray, PxsCachedTransform* transformsArray, PxgBoundTransformUpdate* changes,
    uint numChanges, PxgBodySim* bodies, PxgShapeSim* instances, PxgShape* shapes)
{
    const int idx = int(groupId.x * blockDimX + groupThreadId.x);
    if (idx < int(numChanges))
    {
        const uint indexTo = changes[idx].indexTo;
        const uint indexFrom = changes[idx].indexFrom & 0x7FFFFFFFu;
        const bool isNew = (changes[idx].indexFrom & (1u << 31)) != 0u;
        if (isNew)
        {
            deviceBounds[indexTo] = boundsArray[indexFrom];
            deviceTransforms[indexTo] = transformsArray[indexFrom];
        }
        else if (indexTo == indexFrom)
        {
            // Resident rigid body gained a new shape; compose from device body2World.
            const PxgShapeSim shape = instances[indexTo];
            const PxgNodeIndex node = shape.mBodySimIndex;
            if (pxgNodeIndexIsStaticBody(node) || pxgNodeIndexIsArticulation(node) != 0u)
                return;
            const PxgBodySim body = bodies[pxgNodeIndexIndex(node)];
            const PxgTransform pose = pxgGetAbsPose(body.body2World, shape.mTransform,
                body.body2Actor_maxImpulseW);
            pxgUpdateCacheAndBound(pose, shape, indexTo, deviceTransforms, deviceBounds, shapes, true);
        }
        else
        {
            deviceBounds[indexTo] = deviceBounds[indexFrom];
            deviceTransforms[indexTo] = deviceTransforms[indexFrom];
            // Handle cases where bounds are reinserted (e.g. kinematic/dynamic
            // switch). DirectGPUAPI indexing in updateActorDesc is then invalid,
            // so move the mUpdated flag from indexFrom to indexTo.
            updateActorDesc->mUpdated[indexTo] = updateActorDesc->mUpdated[indexFrom];
            updateActorDesc->mUpdated[indexFrom] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// updateTransformCacheAndBoundArrayLaunch

PxBounds3Mirror pxgSweepBoundsByVelocitySpv(PxBounds3Mirror b, PxgVec3 comPos,
    PxgVec3 linVel, PxgVec3 angVel, float leadDt)
{
    const PxgVec3 center = (b.minimum + b.maximum) * 0.5f;
    const PxgVec3 halfExt = (b.maximum - b.minimum) * 0.5f;
    const PxgVec3 vCenter = linVel + pxgCross(angVel, center - comPos);
    PxgVec3 disp = vCenter * leadDt;
    disp.x = clamp(disp.x, -1.5f, 1.5f);
    disp.y = clamp(disp.y, -1.5f, 1.5f);
    disp.z = clamp(disp.z, -1.5f, 1.5f);

    const PxgVec3 aw = pxgVec3(abs(angVel.x), abs(angVel.y), abs(angVel.z)) * leadDt;
    const float maxExt = max(halfExt.x, max(halfExt.y, halfExt.z));
    const float rotCap = min(maxExt, 1.0f);
    const float speedSq = pxgDot(vCenter, vCenter);
    const float angSq = pxgDot(angVel, angVel);
    // Small isotropic lead margin only for actively moving/rotating bodies so accelerating
    // bodies from rest register BP pairs before contact while resting stacks have 0 bloat.
    const float movePad = (speedSq > 0.0025f || angSq > 0.01f) ? 0.04f : 0.0f;
    const PxgVec3 rotPad = pxgVec3(
        min(aw.y * halfExt.z + aw.z * halfExt.y, rotCap) + movePad,
        min(aw.z * halfExt.x + aw.x * halfExt.z, rotCap) + movePad,
        min(aw.x * halfExt.y + aw.y * halfExt.x, rotCap) + movePad);

    PxBounds3Mirror out;
    out.minimum = b.minimum + pxgMinimum(disp, pxgVec3Zero()) - rotPad;
    out.maximum = b.maximum + pxgMaximum(disp, pxgVec3Zero()) + rotPad;
    return out;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void updateTransformCacheAndBoundArrayLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSimulationCoreDesc* scDesc)
{
    const float speculativeLeadDt = scDesc->mSpeculativeBoundsLeadTime;
    PxgSolverBodySleepData* gSleepData = scDesc->mSleepData;

    uint* gBodyDataIndices = scDesc->mBodyDataIndices;
    PxgShape* gShapes = scDesc->mShapes;

    PxgBodySim* gBodySimPool = scDesc->mBodySimBufferDeviceData;

    const uint gNumShapes = scDesc->mNbTotalShapes;
    PxgShapeSim* gShapeSimPool = scDesc->mShapeSimsBufferDeviceData;

    PxgArticulation* gArticulations = scDesc->mArticulationPool;
    PxgSolverBodySleepData* gArticulationSleepData = scDesc->mArticulationSleepDataPool;

    PxsCachedTransform* gTransformCache = scDesc->mTransformCache;
    PxBounds3Mirror* gBounds = scDesc->mBounds;

    uint* frozen = scDesc->mFrozen;
    uint* unfrozen = scDesc->mUnfrozen;
    uint* updated = scDesc->mUpdated;

    uint* active = scDesc->mActivate;
    uint* deactivate = scDesc->mDeactivate;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    for (uint i = idx; i < gNumShapes; i += blockDimX * gridDimX)
    {
        const PxgShapeSim shapeSim = gShapeSimPool[i];

        const PxgNodeIndex bodySimNodeIndex = shapeSim.mBodySimIndex;

        if (!pxgNodeIndexIsStaticBody(bodySimNodeIndex))
        {
            const uint elementIndex = i;
            const uint bodySimIndex = pxgNodeIndexIndex(bodySimNodeIndex);

            const PxgBodySim bodySim = gBodySimPool[bodySimIndex];

            const uint shapeFlags = uint(shapeSim.mShapeFlags);
            const bool isBP = (shapeFlags & (PXG_SC_SHAPE_SIMULATION_SHAPE | PXG_SC_SHAPE_TRIGGER_SHAPE)) != 0u;

            const bool isBPOrSq = (shapeFlags & (PXG_SC_SHAPE_SIMULATION_SHAPE | PXG_SC_SHAPE_TRIGGER_SHAPE |
                PXG_SC_SHAPE_SCENE_QUERY_SHAPE)) != 0u;

            if (pxgNodeIndexIsArticulation(bodySimNodeIndex) == 0u)
            {
                const uint activeNodeIndex = gBodyDataIndices[bodySimIndex];

                if (activeNodeIndex != 0xFFFFFFFFu)
                {
                    const uint internalFlags = gSleepData[activeNodeIndex].internalFlags;
                    const PxgTransform body2World = bodySim.body2World;

                    if ((internalFlags & PXG_SC_RB_FREEZE_THIS_FRAME) != 0u &&
                        (internalFlags & PXG_SC_RB_FROZEN) != 0u)
                    {
                        frozen[i] = 1u;
                        gTransformCache[elementIndex].flags = PXG_SC_TRANSFORM_FROZEN;
                    }
                    else if ((internalFlags & PXG_SC_RB_UNFREEZE_THIS_FRAME) != 0u)
                    {
                        unfrozen[i] = 1u;
                    }

                    if ((internalFlags & PXG_SC_RB_FROZEN) == 0u ||
                        (internalFlags & PXG_SC_RB_FREEZE_THIS_FRAME) != 0u)
                    {
                        if (isBP)
                            updated[elementIndex] = 1u;

                        const PxgTransform absPos = pxgGetAbsPose(body2World, shapeSim.mTransform,
                            bodySim.body2Actor_maxImpulseW);

                        pxgUpdateCacheAndBound(absPos, shapeSim, elementIndex, gTransformCache, gBounds, gShapes,
                            isBPOrSq);

                        if (isBP && speculativeLeadDt > 0.0f)
                        {
                            const float4 linInvM = bodySim.linearVelocityXYZ_inverseMassW;
                            const float4 angPen = bodySim.angularVelocityXYZ_maxPenBiasW;
                            gBounds[elementIndex] = pxgSweepBoundsByVelocitySpv(
                                gBounds[elementIndex], body2World.p,
                                pxgVec3(linInvM.x, linInvM.y, linInvM.z),
                                pxgVec3(angPen.x, angPen.y, angPen.z),
                                speculativeLeadDt);
                        }
                    }

                    if ((internalFlags & PXG_SC_RB_ACTIVATE_THIS_FRAME) != 0u)
                        active[bodySimIndex] = 1u;
                    else if ((internalFlags & PXG_SC_RB_DEACTIVATE_THIS_FRAME) != 0u)
                        deactivate[bodySimIndex] = 1u;
                }
            }
            else
            {
                // Articulation
                const uint articulationId = bodySim.articulationRemapId;
                const PxgArticulation articulation = gArticulations[articulationId];
                const PxgSolverBodySleepData artiSleepData = gArticulationSleepData[articulationId];
                const uint internalFlags = artiSleepData.internalFlags;

                const uint linkId = pxgNodeIndexArticulationLinkId(bodySimNodeIndex);

                const PxgTransform body2World = articulation.linkBody2Worlds[linkId];

                if (isBP)
                    updated[elementIndex] = 1u;

                const PxgTransform body2Actor = articulation.linkBody2Actors[linkId];

                const PxgTransform absPos = pxgGetAbsPose(body2World, shapeSim.mTransform, body2Actor);

                pxgUpdateCacheAndBound(absPos, shapeSim, elementIndex, gTransformCache, gBounds, gShapes,
                    isBPOrSq);

                if (isBP && speculativeLeadDt > 0.0f && uint64_t(articulation.motionVelocities) != 0ull)
                {
                    const PxgSpatialVector mv = articulation.motionVelocities[linkId];
                    gBounds[elementIndex] = pxgSweepBoundsByVelocitySpv(
                        gBounds[elementIndex], body2World.p,
                        mv.bottom, mv.top, speculativeLeadDt);
                }

                if ((internalFlags & PXG_SC_RB_ACTIVATE_THIS_FRAME) != 0u)
                    active[bodySimIndex] = 1u;
                else if ((internalFlags & PXG_SC_RB_DEACTIVATE_THIS_FRAME) != 0u)
                    deactivate[bodySimIndex] = 1u;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// updateChangedAABBMgrHandlesLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void updateChangedAABBMgrHandlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSimulationCoreDesc* scDesc)
{
    const uint gNumElements = scDesc->mBitMapWordCounts * 32u;

    uint* updated = scDesc->mUpdated;

    uint* gChangedAABBMgrHandles = scDesc->mChangedAABBMgrHandles;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    for (uint i = idx; i < gNumElements; i += blockDimX * gridDimX)
    {
        const uint updateBit = updated[i];
        const uint word = pxgBallot(updateBit != 0u);

        if (threadIndexInWarp == 0u)
            gChangedAABBMgrHandles[i / PXG_WARP_SIZE] = word;
    }
}

// ---------------------------------------------------------------------------
// mergeChangedAABBMgrHandlesLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void mergeChangedAABBMgrHandlesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgUpdateActorDataDesc* updateActorDesc)
{
    const uint gNumElements = updateActorDesc->mBitMapWordCounts * 32u;

    uint* updated = updateActorDesc->mUpdated;

    uint* gChangedAABBMgrHandles = updateActorDesc->mChangedAABBMgrHandles;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);

    for (uint i = idx; i < gNumElements; i += blockDimX * gridDimX)
    {
        const uint updateBit = updated[i];

        const uint word = pxgBallot(updateBit != 0u);

        if (threadIndexInWarp == 0u)
            gChangedAABBMgrHandles[i / PXG_WARP_SIZE] |= word;
    }
}

// ---------------------------------------------------------------------------
// computeFrozenAndUnfrozenHistogramLaunch

[shader("compute")]
[numthreads(256, 1, 1)]
void computeFrozenAndUnfrozenHistogramLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSimulationCoreDesc* scDesc)
{
    const uint WARP_PERBLOCK_SIZE =
        PXG_SC_COMPUTE_FROZEN_UNFROZEN_HISTOGRAM_BLOCK / PXG_WARP_SIZE;
    const uint LOG2_WARP_PERBLOCK_SIZE = 3u;

    uint* gFrozen = scDesc->mFrozen;
    uint* gUnfrozen = scDesc->mUnfrozen;
    uint* gFrozenBlock = scDesc->mFrozenBlockAndRes;
    uint* gUnfrozenBlock = scDesc->mUnfrozenBlockAndRes;

    const uint gNbTotalShapes = scDesc->mNbTotalShapes;

    const uint nbBlocksRequired = (gNbTotalShapes + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = groupThreadId.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = groupThreadId.x / PXG_WARP_SIZE;
    const uint idx = groupThreadId.x;

    if (groupThreadId.x == 0u)
    {
        pxgScFrozenBlockAccumulator = 0u;
        pxgScUnfrozenBlockAccumulator = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        uint frozen = 0u;
        uint unfrozen = 0u;
        if (workIndex < gNbTotalShapes)
        {
            frozen = gFrozen[workIndex];
            unfrozen = gUnfrozen[workIndex];
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint frozenAccumVal = countbits(pxgBallot(frozen != 0u) & threadMask);
        const uint unfrozenAccumVal = countbits(pxgBallot(unfrozen != 0u) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgScFrozenWarpAccumulator[warpIndex] = frozenAccumVal + frozen;
            pxgScUnfrozenWarpAccumulator[warpIndex] = unfrozenAccumVal + unfrozen;
        }

        const uint prevFrozenBlockAccumulator = pxgScFrozenBlockAccumulator;
        const uint prevUnfrozenBlockAccumulator = pxgScUnfrozenBlockAccumulator;

        GroupMemoryBarrierWithGroupSync();

        const uint mask_idx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const uint frozenValue = pxgScFrozenWarpAccumulator[threadIndexInWarp];
            const uint unfrozenValue = pxgScUnfrozenWarpAccumulator[threadIndexInWarp];
            const uint frozenOutput =
                pxgScWarpScanAdd(1u << LOG2_WARP_PERBLOCK_SIZE, threadIndexInWarp, frozenValue) - frozenValue;
            const uint unfrozenOutput =
                pxgScWarpScanAdd(1u << LOG2_WARP_PERBLOCK_SIZE, threadIndexInWarp, unfrozenValue) - unfrozenValue;
            pxgScFrozenWarpAccumulator[threadIndexInWarp] = frozenOutput;
            pxgScUnfrozenWarpAccumulator[threadIndexInWarp] = unfrozenOutput;
            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgScFrozenBlockAccumulator += (frozenOutput + frozenValue);
                pxgScUnfrozenBlockAccumulator += (unfrozenOutput + unfrozenValue);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < gNbTotalShapes)
        {
            gFrozen[workIndex] =
                frozenAccumVal + prevFrozenBlockAccumulator + pxgScFrozenWarpAccumulator[warpIndex];
            gUnfrozen[workIndex] =
                unfrozenAccumVal + prevUnfrozenBlockAccumulator + pxgScUnfrozenWarpAccumulator[warpIndex];
        }
    }

    if (groupThreadId.x == 0u)
    {
        gFrozenBlock[groupId.x] = pxgScFrozenBlockAccumulator;
        gUnfrozenBlock[groupId.x] = pxgScUnfrozenBlockAccumulator;
    }
}

// ---------------------------------------------------------------------------
// outputFrozenAndUnfrozenHistogram

[shader("compute")]
[numthreads(256, 1, 1)]
void outputFrozenAndUnfrozenHistogram(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSimulationCoreDesc* scDesc)
{
    const uint nbBlocks = PXG_SC_OUTPUT_FROZEN_UNFROZEN_HISTOGRAM_GRID;

    const uint idx = groupThreadId.x;

    uint* gFrozen = scDesc->mFrozen;
    uint* gUnfrozen = scDesc->mUnfrozen;
    uint* gFrozenBlock = scDesc->mFrozenBlockAndRes;
    uint* gUnfrozenBlock = scDesc->mUnfrozenBlockAndRes;

    const uint gNbTotalShapes = scDesc->mNbTotalShapes;
    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    uint frozen = 0u;
    uint frozenOutput = 0u;
    uint unfrozen = 0u;
    uint unfrozenOutput = 0u;

    const uint mask_idx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        frozen = gFrozenBlock[idx];
        frozenOutput = pxgScWarpScanAdd(PXG_WARP_SIZE, idx, frozen) - frozen;
        pxgScFrozenBlockAccum[idx] = frozenOutput;

        unfrozen = gUnfrozenBlock[idx];
        unfrozenOutput = pxgScWarpScanAdd(PXG_WARP_SIZE, idx, unfrozen) - unfrozen;
        pxgScUnfrozenBlockAccum[idx] = unfrozenOutput;
    }

    if (globalThreadIndex == (nbBlocks - 1u))
    {
        scDesc->mTotalFrozenShapes = frozenOutput + frozen;
        scDesc->mTotalUnfrozenShapes = unfrozenOutput + unfrozen;
    }

    const uint totalBlockRequired = (gNbTotalShapes + (blockDimX - 1u)) / blockDimX;
    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    GroupMemoryBarrierWithGroupSync();

    const uint frozenBlockAccum = pxgScFrozenBlockAccum[groupId.x];
    const uint unfrozenBlockAccum = pxgScUnfrozenBlockAccum[groupId.x];

    for (uint i = 0u; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + numIterationPerBlock * groupId.x * blockDimX;

        if (workIndex < gNbTotalShapes)
        {
            gFrozen[workIndex] = gFrozen[workIndex] + frozenBlockAccum;
            gUnfrozen[workIndex] = gUnfrozen[workIndex] + unfrozenBlockAccum;
        }
    }
}

// ---------------------------------------------------------------------------
// createFrozenAndUnfrozenArray

[shader("compute")]
[numthreads(256, 1, 1)]
void createFrozenAndUnfrozenArray(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSimulationCoreDesc* scDesc)
{
    uint* gFrozen = scDesc->mFrozen;
    uint* gUnfrozen = scDesc->mUnfrozen;

    uint* gFrozenRes = scDesc->mFrozenBlockAndRes;
    uint* gUnfrozenRes = scDesc->mUnfrozenBlockAndRes;

    const uint gNbTotalShapes = scDesc->mNbTotalShapes;
    const uint gNbFrozenTotalShapes = scDesc->mTotalFrozenShapes;
    const uint gNbUnfrozenTotalShapes = scDesc->mTotalUnfrozenShapes;

    const uint idx = groupThreadId.x + groupId.x * blockDimX;

    for (uint i = idx; i < gNbFrozenTotalShapes; i += blockDimX * gridDimX)
        gFrozenRes[i] = pxgSearchSorted(gFrozen, gNbTotalShapes, i);

    for (uint i = idx; i < gNbUnfrozenTotalShapes; i += blockDimX * gridDimX)
        gUnfrozenRes[i] = pxgSearchSorted(gUnfrozen, gNbTotalShapes, i);
}
#endif
