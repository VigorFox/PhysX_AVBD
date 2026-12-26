// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of the gpusimulationcontroller FEM-cloth kernels:
//   FEMCloth.cu               (13 entry points)
//   FEMClothConstraintPrep.cu  (4 entry points)
//   FEMClothExternalSolve.cu  (16 entry points)
//
// Portability notes:
//   * `__shared__ char tFEMCloth[sizeof(PxgFEMCloth)]` + `blockCopy<uint2>`
//     becomes a file-scope `groupshared PxgFEMCloth` and a plain struct
//     assignment (same bytes); Slang cannot take a general pointer into
//     `groupshared` memory. One variable per kernel that stages the struct.
//   * `__syncthreads()` is `GroupMemoryBarrierWithGroupSync()`; every use
//     below is convergent (outside a divergent guard).
//   * `__any_sync` / `__ballot_sync` / `__popc` / `lowestSetIndex` /
//     `clearLowestSetBit` / `warpReduction<MaxOpFloat>` / `warpScanExclusive`
//     / `warpShuffleMin` / `warpShuffleMax` become `WaveActiveAnyTrue` /
//     `WaveActiveBallot().x` / `countbits` / `firstbitlow` /
//     `pxgClearLowestSetBit` / `pxgWarpReductionMax` /
//     `pxgScWarpScanExclusive` / `pxgWarpShuffleMin` / `pxgWarpShuffleMax`.
//   * `atomicAdd` / `atomicOr` / `atomicMax` become `InterlockedAdd` /
//     `InterlockedOr` / `pxgAtomicMaxFloat`.
//   * `reinterpret_cast` becomes a C-style cast; `const T*` parameters are
//     `T*`; `PxVec4T<PxU32>` is `uint4`.
//   * `PxgFEMClothKernelBlockDim::{CLOTH_PREINTEGRATION,CLOTH_STEP,
//     CLOTH_SOLVESHELL}` are folded to the `numthreads` attributes; the
//     grid-stride kernels take `blockDimX` / `gridDimX` explicitly.
//   * `assert` / `printf` dropped (debug-only, NDEBUG in the harness).

#ifndef PXG_SC_FEMCLOTH_SLANG_H
#define PXG_SC_FEMCLOTH_SLANG_H

#include "pxg_sc_descs_femcloth.slang"

float pxgFoldLimit(uint key)
{
    return asfloat((key & 0x80000000u) != 0u ? key ^ 0x80000000u : ~key);
}

// Prediction, membrane initialization and both shell partitions use the
// same limits on total substep displacement. A vertex shared by folds with
// disjoint intervals minimizes its largest violation at their midpoint.
float3 pxgFoldMotion(
#if PXG_WGSL
    uint bounds,
#else
    uint* bounds,
#endif
    uint vertex, float3 trial)
{
    const uint at = vertex * 6u;
#if PXG_WGSL
    if (pxgArenaU(bounds + 4u * at) == 0xffffffffu) return trial;
#else
    if (bounds[at] == 0xffffffffu) return trial;
#endif
    float3 result;
    for (uint axis = 0u; axis < 3u; ++axis)
    {
#if PXG_WGSL
        const float lo = -pxgFoldLimit(pxgArenaU(bounds + 4u * (at + axis + 3u)));
        const float hi = pxgFoldLimit(pxgArenaU(bounds + 4u * (at + axis)));
#else
        const float lo = -pxgFoldLimit(bounds[at + axis + 3u]);
        const float hi = pxgFoldLimit(bounds[at + axis]);
#endif
        result[axis] = lo <= hi ? clamp(trial[axis], lo, hi) : (lo + hi) * 0.5f;
    }
    return result;
}

// PxgFEMClothCoreKernelIndices.h
static const uint PXG_SC_FEMCLOTH_PREINTEGRATION = 512u;
static const uint PXG_SC_FEMCLOTH_STEP = 1024u;
static const uint PXG_SC_FEMCLOTH_SOLVESHELL = 128u;

// PxgNpKernelIndices.h
static const uint PXG_SC_SB_REFIT_WARPERS_PER_BLOCK = 32u;

// ---------------------------------------------------------------------------
// File-scope shared scratch. Slang requires `groupshared` arrays at file scope
// and cannot decay them to a plain pointer, so each kernel that stages the
// cloth descriptor owns a separate variable.

groupshared float pxgScFemClothMaxMagnitudeVelSq[32];
groupshared uint8_t pxgScFemClothHasInvalidContacts;
groupshared uint pxgScFemClothRefitScratch[PXG_SC_FEM_MIDPHASE_SCRATCH_SIZE];
groupshared uint pxgScFemClothIsAwake[PXG_SC_FEMCLOTH_STEP / 32u];
groupshared uint pxgScFemClothSleepMasks[PXG_SC_FEMCLOTH_STEP / 32u];

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: file-local helpers.

void pxgFcUpdateTrianglePosDelta(float4 invMasses, float4 barycentric, uint4 vertInds,
    PxgVec3 deltaPos, float4* outputDeltaPoses)
{
    if (invMasses.x > 0.0f && abs(barycentric.x) > 1e-6f)
        pxgFcAtomicAddVec3W(&outputDeltaPoses[vertInds.x], deltaPos * (invMasses.x * barycentric.x), 1.0f);

    if (invMasses.y > 0.0f && abs(barycentric.y) > 1e-6f)
        pxgFcAtomicAddVec3W(&outputDeltaPoses[vertInds.y], deltaPos * (invMasses.y * barycentric.y), 1.0f);

    if (invMasses.z > 0.0f && abs(barycentric.z) > 1e-6f)
        pxgFcAtomicAddVec3W(&outputDeltaPoses[vertInds.z], deltaPos * (invMasses.z * barycentric.z), 1.0f);
}

float4 pxgFcComputeTriangleContact(float4* vels, uint4 triVertId, float4 barycentric,
    out float4 invMass)
{
    const float4 v0 = vels[triVertId.x];
    const float4 v1 = vels[triVertId.y];
    const float4 v2 = vels[triVertId.z];

    invMass = float4(v0.w, v1.w, v2.w, 0.0f);

    return v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z;
}

// General constraint applicable to both vertex-triangle and edge-edge collisions.
bool pxgFcTriangleCollisionConstraint(out PxgVec3 dx0, out PxgVec3 dx1, out PxgVec3 dx2,
    out PxgVec3 dx3, PxgVec3 disp, PxgVec3 normal, PxgVec3 relDelta, float4 invMass,
    float restDistance, float frictionCoefficient, float4 weights)
{
    const float CN = pxgDot(disp, normal) - restDistance;

    const float denom = invMass.x * weights.x * weights.x + invMass.y * weights.y * weights.y +
        invMass.z * weights.z * weights.z + invMass.w * weights.w * weights.w;
    if (denom < PXG_SC_FEMCLOTH_THRESHOLD)
        return false;

    const float invDenom = 1.0f / denom;
    const float deltaLambdaN = -CN * invDenom;

    PxgVec3 commonVec = normal * deltaLambdaN;

    // Friction constraint in the tangent direction.
    PxgVec3 tanDir = relDelta - normal * pxgDot(relDelta, normal);
    const float tanMagSq = pxgMagnitudeSquared(tanDir);

    if (frictionCoefficient != 0.0f && tanMagSq > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const float invTanMag = 1.0f / sqrt(tanMagSq);
        tanDir = tanDir * invTanMag;
        const float CT = pxgDot(relDelta, tanDir);

        float deltaLambdaT = max(0.0f, CT * invDenom); // (-) sign is added in the next line
        deltaLambdaT = -min(deltaLambdaT, frictionCoefficient * abs(deltaLambdaN));

        commonVec += tanDir * deltaLambdaT;
    }

    dx0 = commonVec * (invMass.x * weights.x);
    dx1 = commonVec * (invMass.y * weights.y);
    dx2 = commonVec * (invMass.z * weights.z);
    dx3 = commonVec * (invMass.w * weights.w);

    return true;
}

void pxgFcApplyContactDelta(PxgVec3 disp, PxgVec3 normal, float4 invMasses, float4 weights,
    uint4 vertIndices, PxgFEMCloth* cloth0, PxgFEMCloth* cloth1, PxgFEMCloth* cloth0or1,
    PxgVec3 relDelta)
{
    PxgVec3 dx0 = pxgVec3Zero();
    PxgVec3 dx1 = pxgVec3Zero();
    PxgVec3 dx2 = pxgVec3Zero();
    PxgVec3 dx3 = pxgVec3Zero();

    const float count0 = cloth0->mDeltaPos[vertIndices.x].w;
    const float count1 = cloth0or1->mDeltaPos[vertIndices.y].w;
    const float count2 = cloth1->mDeltaPos[vertIndices.z].w;
    const float count3 = cloth1->mDeltaPos[vertIndices.w].w;

    const float4 splittedInvMasses = float4(count0 * invMasses.x, count1 * invMasses.y,
        count2 * invMasses.z, count3 * invMasses.w);

    const float restDist = cloth0->mRestDistance + cloth1->mRestDistance;
    const float frictionCoefficient = 0.25f * (cloth0->mDynamicFrictions[vertIndices.x] +
        cloth0or1->mDynamicFrictions[vertIndices.y] + cloth1->mDynamicFrictions[vertIndices.z] +
        cloth1->mDynamicFrictions[vertIndices.w]);

    pxgFcTriangleCollisionConstraint(dx0, dx1, dx2, dx3, disp, normal, relDelta, splittedInvMasses,
        restDist, frictionCoefficient, weights);

    if (count0 > 0.0f)
    {
        pxgAtomicAdd(&cloth0->mDeltaPos[vertIndices.x].x, dx0.x);
        pxgAtomicAdd(&cloth0->mDeltaPos[vertIndices.x].y, dx0.y);
        pxgAtomicAdd(&cloth0->mDeltaPos[vertIndices.x].z, dx0.z);
    }
    if (count1 > 0.0f)
    {
        pxgAtomicAdd(&cloth0or1->mDeltaPos[vertIndices.y].x, dx1.x);
        pxgAtomicAdd(&cloth0or1->mDeltaPos[vertIndices.y].y, dx1.y);
        pxgAtomicAdd(&cloth0or1->mDeltaPos[vertIndices.y].z, dx1.z);
    }
    if (count2 > 0.0f)
    {
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.z].x, dx2.x);
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.z].y, dx2.y);
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.z].z, dx2.z);
    }
    if (count3 > 0.0f)
    {
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.w].x, dx3.x);
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.w].y, dx3.y);
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.w].z, dx3.z);
    }
}

void pxgFcCountContact(float4 coeffs, PxgVec3 xx0, PxgVec3 xx1, PxgVec3 xx2, PxgVec3 xx3,
    inout PxgFemFemContactInfo info, PxgFEMCloth* cloth0, PxgFEMCloth* cloth1, PxgFEMCloth* cloth0or1,
    uint4 vertIndices)
{
    const PxgVec3 disp = xx0 * coeffs.x + xx1 * coeffs.y + xx2 * coeffs.z + xx3 * coeffs.w;
    const float distSq = pxgMagnitudeSquared(disp);
    const float restDist = cloth0->mRestDistance + cloth1->mRestDistance;

    // Mark collision state to skip impulse computation for non-colliding contacts.
    if (distSq > restDist * restDist)
    {
        pxgFcFemFemMarkInCollision(info, false);
        return;
    }

    // Count how many times each vertex is referenced.
    const float coeff0 = abs(coeffs.x);
    const float coeff1 = abs(coeffs.y);
    const float coeff2 = abs(coeffs.z);
    const float coeff3 = abs(coeffs.w);

    if (coeff0 > 1e-3f)
        pxgAtomicAdd(&cloth0->mDeltaPos[vertIndices.x].w, coeff0);
    if (coeff1 > 1e-3f)
        pxgAtomicAdd(&cloth0or1->mDeltaPos[vertIndices.y].w, coeff1);
    if (coeff2 > 1e-3f)
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.z].w, coeff2);
    if (coeff3 > 1e-3f)
        pxgAtomicAdd(&cloth1->mDeltaPos[vertIndices.w].w, coeff3);

    pxgFcFemFemMarkInCollision(info, true);
}

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_preIntegrateLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 16, 1)]
void cloth_preIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeIds, PxgVec3 gravity, float dt, bool isTGS,
    float* speculativeCCDContactOffset, bool externalForcesEveryTgsIterationEnabled,
    bool adaptiveCollisionPairUpdate, uint8_t* updateContactPairs, uint* VTContactCounts,
    uint* EEContactCounts)
{
    const uint id = activeIds[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    const uint nbVerts = femCloth->mNbVerts;

    float4* velocities = femCloth->mVelocity_InvMass;
    float4* positions = femCloth->mPosition_InvMass;
    float4* posDelta = femCloth->mAccumulatedDeltaPos;
    const float velocityDamping = femCloth->mLinearDamping;

    const uint threadIdxInWarp = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;
    const uint globalThreadIndex = threadIdxInWarp + PXG_WARP_SIZE * warpIndex +
        blockDimX * 16u * groupId.x;

    if (globalThreadIndex == 0u)
    {
        femCloth->mIsActive = 0u;

        if (groupId.y == 0u)
        {
            // Reset cloth contact counts if adaptive updates are not used.
            if (!adaptiveCollisionPairUpdate)
            {
                *VTContactCounts = 0u;
                *EEContactCounts = 0u;
            }

            // Always refit bounds after preIntegrate; OGC / TGS step manages pair refresh counts.
            *updateContactPairs = 1u;
        }
    }

    float maxMagVelSq = 0.0f;
    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = positions[globalThreadIndex];
        const float4 oldVel = velocities[globalThreadIndex];

        // External forces
        PxgVec3 vel = pxgVec3(oldVel.x, oldVel.y, oldVel.z);
        if (!externalForcesEveryTgsIterationEnabled && tPos.w != 0.0f)
        {
            if ((femCloth->mActorFlags & PXG_SC_ACTOR_DISABLE_GRAVITY) == 0u)
                vel += gravity * dt;

            const float damping = 1.0f - min(1.0f, velocityDamping * dt);
            vel = vel * damping;
        }

        // If externalForcesEveryTgsIterationEnabled is true, also include the
        // effect of gravity to make the bound more conservative.
        maxMagVelSq = externalForcesEveryTgsIterationEnabled ? pxgMagnitudeSquared(vel + gravity * dt)
                                                            : pxgMagnitudeSquared(vel);

        if (isTGS)
        {
            velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tPos.w);
            posDelta[globalThreadIndex] = float4(0.0f, 0.0f, 0.0f, tPos.w);
        }
        else
        {
            // Determine maximum allowed displacement for a vertex - PGS:
            // - If maxVel == MAX_REAL: no limit on displacement.
            // - If maxVel < 0.0f: the maximum displacement is clamped to 0.8 * restDistance.
            // - Otherwise: maximum displacement is based on the input maxVelocity and time step.
            const float maxVel = (femCloth->mMaxLinearVelocity == PXG_SC_MAX_REAL)
                ? PXG_SC_MAX_REAL
                : (femCloth->mMaxLinearVelocity < 0.0f) ? (0.8f * femCloth->mRestDistance / dt)
                                                        : femCloth->mMaxLinearVelocity;

            const float velMagSq = pxgMagnitudeSquared(vel);
            vel = (maxVel != PXG_SC_MAX_REAL && maxVel * maxVel < velMagSq)
                ? vel * (maxVel / sqrt(velMagSq))
                : vel;

            const PxgVec3 delta = vel * dt;

            velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tPos.w);
            posDelta[globalThreadIndex] = float4(delta.x, delta.y, delta.z, tPos.w);

            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);
            const PxgVec3 pos = oldPos + delta;
            positions[globalThreadIndex] = float4(pos.x, pos.y, pos.z, tPos.w);

            femCloth->mPrevPositionInContactOffset[globalThreadIndex] = float4(pos.x, pos.y, pos.z, 1.0f);
        }
    }

    // Query maximum velocity and speculativeCCDContactOffset per cloth for adaptive rigid/cloth CCD bounds.
    if (warpIndex == 0u) // Initialize shared memory to prevent reading garbage values.
        pxgScFemClothMaxMagnitudeVelSq[threadIdxInWarp] = 0.0f;

    GroupMemoryBarrierWithGroupSync(); // Ensure all threads initialize shared memory

    pxgScFemClothMaxMagnitudeVelSq[warpIndex] = pxgWarpReductionMax(maxMagVelSq);

    GroupMemoryBarrierWithGroupSync();

    // Max vertex velocity in a block
    if (warpIndex == 0u)
    {
        float maxMagInBlock = pxgWarpReductionMax(pxgScFemClothMaxMagnitudeVelSq[threadIdxInWarp]);

        if (threadIdxInWarp == 0u)
        {
            maxMagInBlock = sqrt(maxMagInBlock) * dt;
            pxgFcAtomicMaxFloat(&speculativeCCDContactOffset[id], maxMagInBlock);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_stepLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_stepLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeId, float dt, PxgVec3 gravity,
    bool externalForcesEveryTgsIterationEnabled, bool adaptiveCollisionPairUpdate,
    bool forceUpdateClothContactPairs, uint8_t* updateContactPairs, uint* VTContactCount,
    uint* EEContactCount, uint* bases, uint* bounds, uint motionStride)
{
    if (groupThreadId.x == 0u)
        pxgScFemClothHasInvalidContacts = 0u;

    GroupMemoryBarrierWithGroupSync();

    const uint id = activeId[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    const uint nbVerts = femCloth->mNbVerts;

    float4* velocities = femCloth->mVelocity_InvMass;
    float4* positions = femCloth->mPosition_InvMass;
    float4* posDelta = femCloth->mAccumulatedDeltaPos;

    float4* prevPositionsInContactOffset = femCloth->mPrevPositionInContactOffset;
    float4* prevPositionsInRestOffset = femCloth->mPrevPositionInRestOffset;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (!adaptiveCollisionPairUpdate && globalThreadIndex == 0u && groupId.y == 0u)
    {
        *updateContactPairs = uint8_t(forceUpdateClothContactPairs);

        if (forceUpdateClothContactPairs)
        {
            // Reset the contact count.
            *VTContactCount = 0u;
            *EEContactCount = 0u;
        }
    }

    uint8_t invalidContact = 0u; // Local flag for each thread
    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = positions[globalThreadIndex];
        const float4 tVel = velocities[globalThreadIndex];
        const float4 tAccumDelta = posDelta[globalThreadIndex];

        const float4 prevPosInContactOffset4 = prevPositionsInContactOffset[globalThreadIndex];

        const float isPrevPosSet = prevPosInContactOffset4.w;
        const PxgVec3 prevPosInContactOffset = pxgLoad3(prevPosInContactOffset4);

        PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);
        PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);
        PxgVec3 accumDelta = pxgVec3(tAccumDelta.x, tAccumDelta.y, tAccumDelta.z);

        if (externalForcesEveryTgsIterationEnabled)
        {
            if (tPos.w != 0.0f)
            {
                if ((femCloth->mActorFlags & PXG_SC_ACTOR_DISABLE_GRAVITY) == 0u)
                    vel += gravity * dt;

                const float velocityDamping = femCloth->mLinearDamping;
                const float damping = 1.0f - min(1.0f, velocityDamping * dt);

                vel = vel * damping;
            }
        }

        if (motionStride == 1u && bounds != (uint*)0 && tPos.w > 0.0f)
        {
            const float limitSq = asfloat(bounds[bases[id] + globalThreadIndex]);
            const float motionSq = pxgMagnitudeSquared(vel) * dt * dt;
            if (motionSq > limitSq) vel = vel * sqrt(limitSq / motionSq);
        }
        else if (bounds != (uint*)0 && tPos.w > 0.0f)
        {
            const float3 motion = float3(vel.x, vel.y, vel.z) * dt;
            const float3 admitted = pxgFoldMotion(bounds, bases[id] + globalThreadIndex, motion);
            vel += pxgVec3(admitted.x - motion.x, admitted.y - motion.y, admitted.z - motion.z) * (1.0f / dt);
        }
        const PxgVec3 delta = vel * dt;
        pos += delta;
        accumDelta += delta;

        // Determine maximum allowed displacement for a vertex - TGS:
        // - If maxVel == PXG_MAX_REAL: no limit on displacement.
        // - If maxVel < 0.0f: clamp to 80% of rest distance.
        // - Otherwise: maximum displacement is based on the input maxVelocity and time step.
        if (femCloth->mMaxLinearVelocity < PXG_SC_MAX_REAL)
        {
            const float invDt = 1.0f / dt;
            const PxgVec3 prevPosInRestOffset = pxgLoad3(prevPositionsInRestOffset[globalThreadIndex]);

            const float maxDistance = (femCloth->mMaxLinearVelocity < 0.0f)
                ? 0.8f * femCloth->mRestDistance
                : femCloth->mMaxLinearVelocity * dt;
            const float maxDistanceSq = maxDistance * maxDistance;

            const PxgVec3 trajectory = pos - prevPosInRestOffset;
            const float displacementSq = pxgMagnitudeSquared(trajectory);

            // Clamp trajectories.
            if (isPrevPosSet == 1.0f && displacementSq > maxDistanceSq)
            {
                const float correctionScale = sqrt(maxDistanceSq / displacementSq);
                PxgVec3 correction = trajectory * (correctionScale - 1.0f);

                pos += correction;
                accumDelta += correction;

                correction = correction * invDt;
                vel += correction;
            }
        }

        float4 pos4 = float4(pos.x, pos.y, pos.z, tPos.w);

        positions[globalThreadIndex] = pos4;
        velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tVel.w);
        posDelta[globalThreadIndex] = float4(accumDelta.x, accumDelta.y, accumDelta.z, tAccumDelta.w);

        prevPositionsInRestOffset[globalThreadIndex] = pos4;
        if (forceUpdateClothContactPairs)
        {
            pos4.w = 1.0f; // Mark prevPos as set.
            prevPositionsInContactOffset[globalThreadIndex] = pos4;
        }

        // Check the validity of cloth contacts. If invalid, new contact pairs will be generated.
        if (adaptiveCollisionPairUpdate)
        {
            if (isPrevPosSet == 1.0f) // prevPosInContactOffset is already set; process accordingly.
            {
                const float deltaSq = pxgMagnitudeSquared(pos - prevPosInContactOffset);
                // A vertex has moved beyond the contact offset. New contact
                // pairs must be generated.
                if (deltaSq > femCloth->mOriginalContactOffset * femCloth->mOriginalContactOffset)
                    invalidContact = 1u;
            }
            else // prevPosInContactOffset is uninitialized. This is the first contact query.
            {
                invalidContact = 1u;
            }
        }
    }

    GroupMemoryBarrierWithGroupSync();

    if (invalidContact == 1u)
        pxgScFemClothHasInvalidContacts = 1u;

    GroupMemoryBarrierWithGroupSync();

    if (adaptiveCollisionPairUpdate && pxgScFemClothHasInvalidContacts == 1u && groupThreadId.x == 0u)
    {
        *updateContactPairs = 1u; // Contact pairs may be invalid and need updating.
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_refitBoundLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 32, 1)]
void cloth_refitBoundLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFemClothes, uint* activeFemCloths, uint nbActiveFemCloths, float* contactDists,
    float* speculativeCCDContactOffset, PxBounds3Mirror* boundArray, uint* elemIndex,
    float nbCollisionPairUpdatesPerTimestep, uint8_t* updateContactPairs)
{
    // Early exit if contact pairs are not updated.
    if (updateContactPairs[0] != 1u)
        return;

    const uint idx = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;

    const uint femClothId = activeFemCloths[groupId.x];

    PxgFEMCloth* gFemCloth = &gFemClothes[femClothId];

    // The reference stages these pointers through `__shared__`; every lane
    // recomputes them from the same global blob instead (no warp barrier).
    uint8_t* triMeshGeomPtr = (uint8_t*)gFemCloth->mTriMeshData;

    const uint4 nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes = *(uint4*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + 16;

    const uint maxDepth = nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes.z;

    PxBounds3Mirror* sPackedNodeBounds = gFemCloth->mPackedNodeBounds;

    const uint nbBv32PackedNodes = nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes.w;

    PxgBV32DataPacked* bv32PackedNodes = (PxgBV32DataPacked*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + sizeof(PxgBV32DataPacked) * nbBv32PackedNodes;

    PxgBV32DataDepthInfo* bv32DepthInfo = (PxgBV32DataDepthInfo*)triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + sizeof(PxgBV32DataDepthInfo) * maxDepth;

    uint* remapPackedNodeIndex = (uint*)triMeshGeomPtr;

    // depth buffer will be all the node index
    PxgBV32DataDepthInfo* depthInfo = bv32DepthInfo;

    // each warp to deal with one node
    for (uint i = maxDepth; i > 0u; --i)
    {
        const PxgBV32DataDepthInfo info = depthInfo[i - 1u];

        const uint depthOffset = info.offset;
        const uint count = pxgWgUniform(info.count);

        for (uint j = warpIndex; j < count; j += 32u)
        {
            const uint nodeIndex = remapPackedNodeIndex[j + depthOffset];
            PxgBV32DataPacked* currentNode = &bv32PackedNodes[nodeIndex];
            const uint nbChildren = currentNode->mNbNodes;

            // compute the bitMask for all the leaf node
            const uint resultWarp = WaveActiveBallot(idx < nbChildren && pxgFcBv32IsLeaf(currentNode, idx) != 0u).x;
            const uint offset = pxgScWarpScanExclusive(resultWarp, idx);
            const uint validCount = countbits(resultWarp);

            PxgVec3 minV = pxgVec3(PXG_SC_MAX_REAL, PXG_SC_MAX_REAL, PXG_SC_MAX_REAL);
            PxgVec3 maxV = pxgVec3(-PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL);

            // using one warp to compute all leaf node's under the same current node's min and max
            for (uint k = resultWarp; k != 0u; k = pxgClearLowestSetBit(k))
            {
                const uint indexInWarp = (k == 0u) ? 0u : firstbitlow(k);

                // primitive: triangle
                const uint nbPrimitives = pxgFcBv32NbReferencedPrimitives(currentNode, indexInWarp);
                const uint startIndex = pxgFcBv32PrimitiveStartIndex(currentNode, indexInWarp);

                PxgVec3 tMin = pxgVec3(PXG_SC_MAX_REAL, PXG_SC_MAX_REAL, PXG_SC_MAX_REAL);
                PxgVec3 tMax = pxgVec3(-PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL);

                // each thread in a warp deal with one primitive (maximum 32 primitives)
                const uint primitiveIndex = idx + startIndex;

                if (idx < nbPrimitives)
                {
                    const uint4 primitiveIdx = gFemCloth->mTriangleVertexIndices[primitiveIndex];

                    const PxgVec3 worldV0 = pxgLoad3(gFemCloth->mPosition_InvMass[primitiveIdx.x]);
                    const PxgVec3 worldV1 = pxgLoad3(gFemCloth->mPosition_InvMass[primitiveIdx.y]);
                    const PxgVec3 worldV2 = pxgLoad3(gFemCloth->mPosition_InvMass[primitiveIdx.z]);

                    float tx = min(worldV0.x, worldV1.x);
                    float ty = min(worldV0.y, worldV1.y);
                    float tz = min(worldV0.z, worldV1.z);

                    tx = min(tx, worldV2.x);
                    ty = min(ty, worldV2.y);
                    tz = min(tz, worldV2.z);

                    tMin.x = min(tMin.x, tx);
                    tMin.y = min(tMin.y, ty);
                    tMin.z = min(tMin.z, tz);

                    tx = max(worldV0.x, worldV1.x);
                    ty = max(worldV0.y, worldV1.y);
                    tz = max(worldV0.z, worldV1.z);

                    tx = max(tx, worldV2.x);
                    ty = max(ty, worldV2.y);
                    tz = max(tz, worldV2.z);

                    tMax.x = max(tMax.x, tx);
                    tMax.y = max(tMax.y, ty);
                    tMax.z = max(tMax.z, tz);
                }

                const PxgVec3 lMin = pxgWarpShuffleMin(tMin);
                const PxgVec3 lMax = pxgWarpShuffleMax(tMax);
                if (idx == indexInWarp)
                {
                    minV = lMin;
                    maxV = lMax;
                }
            }

            if (idx < nbChildren && pxgFcBv32IsLeaf(currentNode, idx) == 0u)
            {
                const uint childOffset = pxgFcBv32ChildOffset(currentNode, idx);

                minV = sPackedNodeBounds[childOffset].minimum;
                maxV = sPackedNodeBounds[childOffset].maximum;
            }

            if (idx < nbChildren)
            {
                // We already updated the bounds in the previous iterations
                currentNode->mMin[idx] = pxgVec4(minV.x, minV.y, minV.z, 0.0f);
                currentNode->mMax[idx] = pxgVec4(maxV.x, maxV.y, maxV.z, 0.0f);
            }

            sPackedNodeBounds[nodeIndex].minimum = pxgWarpShuffleMin(minV);
            sPackedNodeBounds[nodeIndex].maximum = pxgWarpShuffleMax(maxV);
        }

        AllMemoryBarrierWithGroupSync();
    }

    // update the bound phase bound
    if (warpIndex == 0u)
    {
        const uint index = elemIndex[femClothId];

        // Expand the bound for broad phase. Unlike soft bodies, the contact
        // distance remains unchanged; otherwise contact buffers easily overflow
        // for cloth.
        const float contactDist = gFemCloth->mOriginalContactOffset + speculativeCCDContactOffset[femClothId];
        const float broadPhaseExpansion = max(nbCollisionPairUpdatesPerTimestep, 1.0f) * contactDist;
        if (idx == 0u)
        {
            const PxBounds3Mirror srcB = sPackedNodeBounds[0];
            boundArray[index].minimum = pxgVec3(
                srcB.minimum.x - broadPhaseExpansion,
                srcB.minimum.y - broadPhaseExpansion,
                srcB.minimum.z - broadPhaseExpansion);
            boundArray[index].maximum = pxgVec3(
                srcB.maximum.x + broadPhaseExpansion,
                srcB.maximum.y + broadPhaseExpansion,
                srcB.maximum.z + broadPhaseExpansion);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_averageTrianglePairVertsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_averageTrianglePairVertsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFEMCloths, uint* activeFEMCloths, float invDt, bool isSharedPartition, uint* bases, uint* bounds, uint motionStride)
{
    const uint femClothId = activeFEMCloths[groupId.y];
    const PxgFEMCloth femCloth = gFEMCloths[femClothId];

    if (!isSharedPartition && femCloth.mNonSharedTriPair_hasActiveBending == 0u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const uint nbVerts = femCloth.mNbVerts;

    const uint resetMode = motionStride >> 30u;
    const uint stride = motionStride & 0x3fffffffu;
    if (groupThreadIdx < nbVerts)
    {
        float4* positions = femCloth.mPosition_InvMass;
        float4* velocities = femCloth.mVelocity_InvMass;
        float4* accumulatedDeltaPos = femCloth.mAccumulatedDeltaPos;

        float4* triPairPositions = femCloth.mPosition_InvMassCP;
        uint* triPairAccumulatedCopies = isSharedPartition
            ? femCloth.mSharedTriPairAccumulatedCopiesCP
            : femCloth.mNonSharedTriPairAccumulatedCopiesCP;

        const uint nbTrianglePairs = isSharedPartition ? femCloth.mNbSharedTrianglePairs
                                                       : femCloth.mNbNonSharedTrianglePairs;

        const uint triPairOffset = nbTrianglePairs * 4u;
        float4* triPairAccumulatedPoses = &triPairPositions[triPairOffset];

        const float4 pos_invMass = positions[groupThreadIdx];

        if (pos_invMass.w != 0.0f && nbTrianglePairs > 0u)
        {
            const uint triPairStartInd = groupThreadIdx == 0u ? 0u : triPairAccumulatedCopies[groupThreadIdx - 1u];
            const uint triPairEndInd = triPairAccumulatedCopies[groupThreadIdx];
            const uint triPairNbCopies = triPairEndInd - triPairStartInd;

            if (triPairNbCopies > 0u)
            {
                float4 triPairDiff = triPairAccumulatedPoses[triPairStartInd] - pos_invMass;

                // Resetting the used triPairAccumulatedPoses by setting its w component to zero.
                triPairAccumulatedPoses[triPairStartInd].w = 0.0f;
                for (uint j = triPairStartInd + 1u; j < triPairEndInd; ++j)
                {
                    triPairDiff += triPairAccumulatedPoses[j] - pos_invMass;
                    triPairAccumulatedPoses[j].w = 0.0f;
                }

                const float triPairScale = 1.0f / float(triPairNbCopies);
                float4 delta = triPairDiff * triPairScale;
                delta.w = 0.0f;
                if (stride == 1u && bounds != (uint*)0)
                {
                    const float limitSq = asfloat(bounds[bases[femClothId] + groupThreadIdx]);
                    const float3 motion = velocities[groupThreadIdx].xyz / invDt;
                    const float3 trial = motion + delta.xyz;
                    const float trialSq = dot(trial, trial);
                    if (trialSq > limitSq) delta.xyz = trial * sqrt(limitSq / trialSq) - motion;
                }
                else if (bounds != (uint*)0)
                {
                    const float3 motion = velocities[groupThreadIdx].xyz / invDt;
                    const float3 trial = motion + delta.xyz;
                    delta.xyz += pxgFoldMotion(bounds, bases[femClothId] + groupThreadIdx, trial) - trial;
                }

                const float4 pos = pos_invMass + delta;
                const float4 vel = velocities[groupThreadIdx] + delta * invDt;
                const float4 accumDelta = accumulatedDeltaPos[groupThreadIdx] + delta;

                positions[groupThreadIdx] = pos;
                velocities[groupThreadIdx] = vel;
                accumulatedDeltaPos[groupThreadIdx] = accumDelta;
            }
        }

        if (bounds != (uint*)0 && (resetMode == 2u || (resetMode == 1u && femCloth.mNonSharedTriPair_hasActiveBending == 0u)))
        {
            const uint gv = bases[femClothId] + groupThreadIdx;
            if (stride == 1u)
            {
                bounds[gv] = 0x7f7fffffu;
            }
            else
            {
                const uint baseWord = 6u * gv;
                [unroll]
                for (uint k = 0u; k < 6u; ++k)
                    bounds[baseWord + k] = 0xffffffffu;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: solve triangle constraints in non-shared triangle partitions.

void pxgFcUpdateNonSharedTriangle(PxgFEMCloth* shFEMCloth,
    PxsDeformableSurfaceMaterialData* clothMaterials, uint index, float dt, bool isTGS)
{
    float4* positions = shFEMCloth->mPosition_InvMass;
    float4* velocities = shFEMCloth->mVelocity_InvMass;
    float4* accumulatedDeltaPos = shFEMCloth->mAccumulatedDeltaPos;

    const uint4 vertexIndex = shFEMCloth->mOrderedNonSharedTriangleVertexIndices_triIndex[index];
    const uint16_t globalMaterialIndex = shFEMCloth->mMaterialIndices[vertexIndex.w];
    const PxsDeformableSurfaceMaterialData material = clothMaterials[globalMaterialIndex];

    float4 x0 = positions[vertexIndex.x];
    float4 x1 = positions[vertexIndex.y];
    float4 x2 = positions[vertexIndex.z];

    const float4 xcp0 = x0;
    const float4 xcp1 = x1;
    const float4 xcp2 = x2;

    const float4 QInv = shFEMCloth->mOrderedNonSharedTriangleRestPoseInv[index];

    pxgFcMembraneEnergySolvePerTriangle(shFEMCloth, x0, x1, x2, dt, material, QInv, 1.0f, 1.0f, 1.0f,
        index, false, isTGS);

    const float4 delta0 = x0 - xcp0;
    const float4 delta1 = x1 - xcp1;
    const float4 delta2 = x2 - xcp2;

    float4 accumDelta0 = accumulatedDeltaPos[vertexIndex.x];
    float4 accumDelta1 = accumulatedDeltaPos[vertexIndex.y];
    float4 accumDelta2 = accumulatedDeltaPos[vertexIndex.z];

    float4 vel0 = velocities[vertexIndex.x];
    float4 vel1 = velocities[vertexIndex.y];
    float4 vel2 = velocities[vertexIndex.z];

    const float invDt = 1.0f / dt;
    vel0 += delta0 * invDt;
    vel1 += delta1 * invDt;
    vel2 += delta2 * invDt;

    accumDelta0 += delta0;
    accumDelta1 += delta1;
    accumDelta2 += delta2;

    positions[vertexIndex.x] = x0;
    positions[vertexIndex.y] = x1;
    positions[vertexIndex.z] = x2;

    accumulatedDeltaPos[vertexIndex.x] = accumDelta0;
    accumulatedDeltaPos[vertexIndex.y] = accumDelta1;
    accumulatedDeltaPos[vertexIndex.z] = accumDelta2;

    velocities[vertexIndex.x] = vel0;
    velocities[vertexIndex.y] = vel1;
    velocities[vertexIndex.z] = vel2;
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveNonSharedTriangleEnergyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFEMCloths, uint* activeFEMCloths, PxsDeformableSurfaceMaterialData* clothMaterials,
    float dt, uint partitionId, bool isTGS)
{
    const uint femClothId = activeFEMCloths[groupId.y];
    PxgFEMCloth* shFEMCloth = &gFEMCloths[femClothId];

    if (partitionId < shFEMCloth->mNbNonSharedTriPartitions)
    {
        const uint startInd = partitionId > 0u
            ? shFEMCloth->mNonSharedTriAccumulatedPartitionsCP[partitionId - 1u]
            : 0u;
        const uint endInd = shFEMCloth->mNonSharedTriAccumulatedPartitionsCP[partitionId];

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateNonSharedTriangle(shFEMCloth, clothMaterials, workIndex, dt, isTGS);
    }
}
#endif

// Solving partitions with small elements (< PxgFEMClothKernelBlockDim::CLOTH_SOLVESHELL)
// in a single kernel launch. Note: gridDim.x is always 1.
#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveNonSharedTriangleEnergyClusterLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFEMCloths, uint* activeFEMCloths, PxsDeformableSurfaceMaterialData* clothMaterials,
    float dt, uint clusterStartId, bool isTGS)
{
    const uint femClothId = activeFEMCloths[groupId.y];
    PxgFEMCloth* shFEMCloth = &gFEMCloths[femClothId];

    for (uint partitionId = clusterStartId; partitionId < shFEMCloth->mNbNonSharedTriPartitions; ++partitionId)
    {
        const uint startInd = partitionId > 0u
            ? shFEMCloth->mNonSharedTriAccumulatedPartitionsCP[partitionId - 1u]
            : 0u;
        const uint endInd = shFEMCloth->mNonSharedTriAccumulatedPartitionsCP[partitionId];

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateNonSharedTriangle(shFEMCloth, clothMaterials, workIndex, dt, isTGS);

        pxgStorageGroupBarrier();
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: solve triangle-pair constraints.

void pxgFcUpdateTrianglePairs(PxgFEMCloth* shFEMCloth,
    PxsDeformableSurfaceMaterialData* clothMaterials, uint workIndex, float dt, bool isShared, bool isTGS, float4* predicted)
{
    uint* writeIndices;
    uint* triPairAccumulatedCopies;
    uint4 vertexIndex;
    uint nbTrianglePairs;

    if (isShared)
    {
        writeIndices = shFEMCloth->mSharedTriPairRemapOutputCP;
        triPairAccumulatedCopies = shFEMCloth->mSharedTriPairAccumulatedCopiesCP;
        vertexIndex = shFEMCloth->mOrderedSharedTrianglePairVertexIndices[workIndex];
        nbTrianglePairs = shFEMCloth->mNbSharedTrianglePairs;
    }
    else
    {
        writeIndices = shFEMCloth->mNonSharedTriPairRemapOutputCP;
        triPairAccumulatedCopies = shFEMCloth->mNonSharedTriPairAccumulatedCopiesCP;
        vertexIndex = shFEMCloth->mOrderedNonSharedTrianglePairVertexIndices[workIndex];
        nbTrianglePairs = shFEMCloth->mNbNonSharedTrianglePairs;
    }

    float4* curTriPairPositions = shFEMCloth->mPosition_InvMassCP;
    float4* positions = predicted != (float4*)0 ? predicted : shFEMCloth->mPosition_InvMass;

    uint vertexIndexPtr[4];
    vertexIndexPtr[0] = vertexIndex.x;
    vertexIndexPtr[1] = vertexIndex.y;
    vertexIndexPtr[2] = vertexIndex.z;
    vertexIndexPtr[3] = vertexIndex.w;

    const uint remapIndex1 = workIndex + nbTrianglePairs;
    const uint remapIndex2 = remapIndex1 + nbTrianglePairs;
    const uint remapIndex3 = remapIndex2 + nbTrianglePairs;

    float4 x0 = curTriPairPositions[workIndex];
    float4 x1 = curTriPairPositions[remapIndex1];
    float4 x2 = curTriPairPositions[remapIndex2];
    float4 x3 = curTriPairPositions[remapIndex3];

    // If the w component of 'curTriPairPositions' is zero, the position values
    // are not yet assigned; use 'positions' for the first assignment. If w is
    // non-zero, reset the used 'curTriPairPositions' by setting its w to zero.
    if (x0.w == 0.0f)
        x0 = positions[vertexIndex.x];
    else
        curTriPairPositions[workIndex].w = 0.0f;

    if (x1.w == 0.0f)
        x1 = positions[vertexIndex.y];
    else
        curTriPairPositions[remapIndex1].w = 0.0f;

    if (x2.w == 0.0f)
        x2 = positions[vertexIndex.z];
    else
        curTriPairPositions[remapIndex2].w = 0.0f;

    if (x3.w == 0.0f)
        x3 = positions[vertexIndex.w];
    else
        curTriPairPositions[remapIndex3].w = 0.0f;

    float vertexReferenceCountPtr[4];

    for (uint i = 0u; i < 4u; ++i)
    {
        const uint vi = vertexIndexPtr[i];
        const uint triPairStartInd = vi == 0u ? 0u : triPairAccumulatedCopies[vi - 1u];
        const uint triPairEndInd = triPairAccumulatedCopies[vi];
        vertexReferenceCountPtr[i] = float(triPairEndInd - triPairStartInd);
    }
    const float4 vertexReferenceCounts = float4(vertexReferenceCountPtr[0], vertexReferenceCountPtr[1],
        vertexReferenceCountPtr[2], vertexReferenceCountPtr[3]);

    if (isShared)
        pxgFcClothSharedEnergySolvePerTrianglePair(shFEMCloth, x0, x1, x2, x3, vertexReferenceCounts,
            clothMaterials, dt, workIndex, isTGS);
    else
        pxgFcBendingEnergySolvePerTrianglePair(shFEMCloth, x0, x1, x2, x3, vertexReferenceCounts, dt,
            workIndex, false, isTGS);

    const uint writeIndex0 = writeIndices[workIndex];
    const uint writeIndex1 = writeIndices[remapIndex1];
    const uint writeIndex2 = writeIndices[remapIndex2];
    const uint writeIndex3 = writeIndices[remapIndex3];

    curTriPairPositions[writeIndex0] = x0;
    curTriPairPositions[writeIndex1] = x1;
    curTriPairPositions[writeIndex2] = x2;
    curTriPairPositions[writeIndex3] = x3;
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveTrianglePairEnergyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFEMCloths, uint* activeFEMCloths, PxsDeformableSurfaceMaterialData* clothMaterials,
    float dt, uint partitionId, bool isSharedPartition, bool isTGS, float4* predicted)
{
    const uint femClothId = activeFEMCloths[groupId.y];
    PxgFEMCloth* shFEMCloth = &gFEMCloths[femClothId];

    if (!isSharedPartition && shFEMCloth->mNonSharedTriPair_hasActiveBending == 0u)
        return;

    const uint maxPartitions = isSharedPartition ? shFEMCloth->mNbSharedTriPairPartitions
                                                 : shFEMCloth->mNbNonSharedTriPairPartitions;

    if (partitionId < maxPartitions)
    {
        uint* accumulatedPartitions = isSharedPartition
            ? shFEMCloth->mSharedTriPairAccumulatedPartitionsCP
            : shFEMCloth->mNonSharedTriPairAccumulatedPartitionsCP;

        const uint startInd = partitionId > 0u ? accumulatedPartitions[partitionId - 1u] : 0u;
        const uint endInd = accumulatedPartitions[partitionId];

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateTrianglePairs(shFEMCloth, clothMaterials, workIndex, dt, isSharedPartition, isTGS, predicted);
    }
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveTrianglePairEnergyClusterLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* gFEMCloths, uint* activeFEMCloths, PxsDeformableSurfaceMaterialData* clothMaterials,
    float dt, uint firstClusterId, bool isSharedPartition, bool isTGS, float4* predicted)
{
    const uint femClothId = activeFEMCloths[groupId.y];
    PxgFEMCloth* shFEMCloth = &gFEMCloths[femClothId];

    if (!isSharedPartition && shFEMCloth->mNonSharedTriPair_hasActiveBending == 0u)
        return;

    const uint maxPartitions = isSharedPartition ? shFEMCloth->mNbSharedTriPairPartitions
                                                 : shFEMCloth->mNbNonSharedTriPairPartitions;
    uint* accumulatedPartitions = isSharedPartition
        ? shFEMCloth->mSharedTriPairAccumulatedPartitionsCP
        : shFEMCloth->mNonSharedTriPairAccumulatedPartitionsCP;

    for (uint partitionId = firstClusterId; partitionId < maxPartitions; ++partitionId)
    {
        const uint startInd = partitionId > 0u ? accumulatedPartitions[partitionId - 1u] : 0u;
        const uint endInd = accumulatedPartitions[partitionId];

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateTrianglePairs(shFEMCloth, clothMaterials, workIndex, dt, isSharedPartition, isTGS, predicted);

        pxgStorageGroupBarrier();
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_applyAccumulatedDeltaVelocity

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_applyAccumulatedDeltaVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeId)
{
    const uint id = activeId[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    float4* velDelta = femCloth->mAccumulatedDeltaVel;
    float4* velocity = femCloth->mVelocity_InvMass;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint nbVertices = femCloth->mNbVerts;

    if (globalThreadIndex < nbVertices)
    {
        const PxgVec3 deltaVel = pxgLoad3(velDelta[globalThreadIndex]);
        const PxgVec3 vel = pxgLoad3(velocity[globalThreadIndex]);

        const PxgVec3 sum = vel + deltaVel;

        velocity[globalThreadIndex].x = sum.x;
        velocity[globalThreadIndex].y = sum.y;
        velocity[globalThreadIndex].z = sum.z;
        velDelta[globalThreadIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_accumulateInPlaneDampingDeltaVelocity

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_accumulateInPlaneDampingDeltaVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeId, PxsDeformableSurfaceMaterialData* clothMaterials, float dt)
{
    const uint id = activeId[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    float4* velDelta = femCloth->mAccumulatedDeltaVel;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint nbTriangles = femCloth->mNbTriangles;

    if (globalThreadIndex < nbTriangles)
    {
        const uint16_t materialIndex = femCloth->mMaterialIndices[globalThreadIndex];
        const PxsDeformableSurfaceMaterialData material = clothMaterials[materialIndex];

        const float dampingFactor = clamp(material.elasticityDamping * dt, 0.0f, 1.0f);
        if (dampingFactor == 0.0f)
            return;

        const uint4 triangle = femCloth->mTriangleVertexIndices[globalThreadIndex];

        const float4 pA4 = femCloth->mPosition_InvMass[triangle.x];
        const float4 pB4 = femCloth->mPosition_InvMass[triangle.y];
        const float4 pC4 = femCloth->mPosition_InvMass[triangle.z];
        const float invMassA = pA4.w;
        const float invMassB = pB4.w;
        const float invMassC = pC4.w;
        const PxgVec3 pA = pxgLoad3(pA4);
        const PxgVec3 pB = pxgLoad3(pB4);
        const PxgVec3 pC = pxgLoad3(pC4);

        const PxgVec3 vA = pxgLoad3(femCloth->mVelocity_InvMass[triangle.x]);
        const PxgVec3 vB = pxgLoad3(femCloth->mVelocity_InvMass[triangle.y]);
        const PxgVec3 vC = pxgLoad3(femCloth->mVelocity_InvMass[triangle.z]);

        const PxgVec3 linearVelocity = (vA + vB + vC) * (1.0f / 3.0f);
        const PxgVec3 centroid = (pA + pB + pC) * (1.0f / 3.0f);

        PxgVec3 normal = pxgCross(pB - pA, pC - pA);
        if (pxgFcNormalize(normal) < 1e-6f)
            return;

        // Only consider velocities in the triangle plane
        const PxgVec3 vAProj = pxgScProjectVectorOntoPlane(vA - linearVelocity, normal);
        const PxgVec3 vBProj = pxgScProjectVectorOntoPlane(vB - linearVelocity, normal);
        const PxgVec3 vCProj = pxgScProjectVectorOntoPlane(vC - linearVelocity, normal);

        PxgVec3 rigidVelDirA = pxgCross(normal, pA - centroid);
        PxgVec3 rigidVelDirB = pxgCross(normal, pB - centroid);
        PxgVec3 rigidVelDirC = pxgCross(normal, pC - centroid);

        const float distCenterA = pxgFcNormalize(rigidVelDirA);
        const float distCenterB = pxgFcNormalize(rigidVelDirB);
        const float distCenterC = pxgFcNormalize(rigidVelDirC);

        const float rotVelA = pxgDot(rigidVelDirA, vAProj) / distCenterA;
        const float rotVelB = pxgDot(rigidVelDirB, vBProj) / distCenterB;
        const float rotVelC = pxgDot(rigidVelDirC, vCProj) / distCenterC;

        const float rotVel = (1.0f / 3.0f) * (rotVelA + rotVelB + rotVelC);

        PxgVec3 deltaVelA = rigidVelDirA * (rotVel * distCenterA) - vAProj;
        PxgVec3 deltaVelB = rigidVelDirB * (rotVel * distCenterB) - vBProj;
        PxgVec3 deltaVelC = rigidVelDirC * (rotVel * distCenterC) - vCProj;

        // Mass weights according to formula 33 from "Detailed Rigid Body
        // Simulation with Extended Position Based Dynamics".
        const float weightFactor = 1.0f / (invMassA + invMassB + invMassC);

        // Make sure that the sum of the deltas does not produce sideway forces
        const PxgVec3 deltaAvg = (deltaVelA + deltaVelB + deltaVelC) * (1.0f / 3.0f);
        deltaVelA -= deltaAvg;
        deltaVelB -= deltaAvg;
        deltaVelC -= deltaAvg;

        deltaVelA = deltaVelA * (invMassA * weightFactor * dampingFactor);
        deltaVelB = deltaVelB * (invMassB * weightFactor * dampingFactor);
        deltaVelC = deltaVelC * (invMassC * weightFactor * dampingFactor);

        if (invMassA != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.x], deltaVelA);
        if (invMassB != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.y], deltaVelB);
        if (invMassC != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.z], deltaVelC);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_accumulateBendingDampingDeltaVelocity

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_accumulateBendingDampingDeltaVelocity(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeId, float dt)
{
    const uint id = activeId[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    float4* velDelta = femCloth->mAccumulatedDeltaVel;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    uint4 triangle;
    float bendingDamping;
    float bendingStiffness;
    if (globalThreadIndex < femCloth->mNbTrianglePairs)
    {
        if (globalThreadIndex < femCloth->mNbSharedTrianglePairs)
        {
            const uint sharedTriPairIndex = globalThreadIndex;
            triangle = femCloth->mOrderedSharedTrianglePairVertexIndices[sharedTriPairIndex];
            const float4 bendingCoeffs =
                femCloth->mOrderedSharedRestBendingAngle_flexuralStiffness_damping[sharedTriPairIndex];
            bendingDamping = bendingCoeffs.z;
            bendingStiffness = bendingCoeffs.y;
        }
        else
        {
            const uint nonSharedTriPairIndex = globalThreadIndex - femCloth->mNbSharedTrianglePairs;
            triangle = femCloth->mOrderedNonSharedTrianglePairVertexIndices[nonSharedTriPairIndex];
            const float4 bendingCoeffs =
                femCloth->mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping[nonSharedTriPairIndex];
            bendingDamping = bendingCoeffs.z;
            bendingStiffness = bendingCoeffs.y;
        }

        const float dampingFactor = clamp(bendingDamping * dt, 0.0f, 1.0f);
        if (dampingFactor == 0.0f || bendingStiffness == 0.0f)
            return;

        const PxgVec3 velA = pxgLoad3(femCloth->mVelocity_InvMass[triangle.z]);
        const PxgVec3 velB = pxgLoad3(femCloth->mVelocity_InvMass[triangle.w]);
        const PxgVec3 velC = pxgLoad3(femCloth->mVelocity_InvMass[triangle.x]);
        const PxgVec3 velC2 = pxgLoad3(femCloth->mVelocity_InvMass[triangle.y]);

        const float4 posA4 = femCloth->mPosition_InvMass[triangle.z];
        const float4 posB4 = femCloth->mPosition_InvMass[triangle.w];
        const float4 posC4 = femCloth->mPosition_InvMass[triangle.x];
        const float4 posC24 = femCloth->mPosition_InvMass[triangle.y];
        const float invMassA = posA4.w;
        const float invMassB = posB4.w;
        const float invMassC = posC4.w;
        const float invMassC2 = posC24.w;
        const PxgVec3 posA = pxgLoad3(posA4);
        const PxgVec3 posB = pxgLoad3(posB4);
        const PxgVec3 posC = pxgLoad3(posC4);
        const PxgVec3 posC2 = pxgLoad3(posC24);

        // Approximate the linear motion - could also take the average over all 4 velocities
        const PxgVec3 linearVelocity = (velA + velB) * 0.5f;

        const PxgVec3 start = posA;

        PxgVec3 edgeDir = posB - posA;
        if (pxgFcNormalize(edgeDir) < 1e-6f)
            return;

        const PxgVec3 relVelTip1 = velC - linearVelocity;
        const PxgVec3 relVelTip2 = velC2 - linearVelocity;

        const PxgVec3 startToTip1 = posC - start;
        const PxgVec3 startToTip2 = posC2 - start;

        PxgVec3 tip1Dir = pxgCross(edgeDir, startToTip1);
        const float distanceToTip1 = pxgFcNormalize(tip1Dir); // Works because edgeDir has unit length

        PxgVec3 tip2Dir = pxgCross(edgeDir, startToTip2);
        const float distanceToTip2 = pxgFcNormalize(tip2Dir); // Works because edgeDir has unit length

        const float rotVelTip1 = pxgDot(tip1Dir, relVelTip1) / distanceToTip1;
        const float rotVelTip2 = pxgDot(tip2Dir, relVelTip2) / distanceToTip2;

        const float deltaRotVel = rotVelTip2 - rotVelTip1;

        const float deltaRotVelDamp = deltaRotVel * dampingFactor;

        PxgVec3 deltaVelTip1 = tip1Dir * (deltaRotVelDamp * distanceToTip1);
        PxgVec3 deltaVelTip2 = tip2Dir * (-deltaRotVelDamp * distanceToTip2);
        PxgVec3 deltaVelA = pxgVec3Zero();
        PxgVec3 deltaVelB = pxgVec3Zero();

        // Mass weights according to formula 33 from "Detailed Rigid Body
        // Simulation with Extended Position Based Dynamics".
        const float weightFactor = 1.0f / (invMassA + invMassB + invMassC + invMassC2);

        // Make sure that the sum of the deltas does not produce sideway forces
        const PxgVec3 deltaAvg = (deltaVelA + deltaVelB + deltaVelTip1 + deltaVelTip2) * 0.25f;
        deltaVelA -= deltaAvg;
        deltaVelB -= deltaAvg;
        deltaVelTip1 -= deltaAvg;
        deltaVelTip2 -= deltaAvg;

        deltaVelTip1 = deltaVelTip1 * (invMassC * weightFactor);
        deltaVelTip2 = deltaVelTip2 * (invMassC2 * weightFactor);
        deltaVelA = deltaVelA * (invMassA * weightFactor);
        deltaVelB = deltaVelB * (invMassB * weightFactor);

        if (invMassA != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.z], deltaVelA);
        if (invMassB != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.w], deltaVelB);
        if (invMassC != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.x], deltaVelTip1);
        if (invMassC2 != 0.0f)
            pxgFcAtomicAddVec3Only(&velDelta[triangle.y], deltaVelTip2);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_finalizeVelocitiesLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_finalizeVelocitiesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeId, float invTotalDt, float dt,
    bool alwaysRunVelocityAveraging)
{
    const uint id = activeId[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];

    const uint nbVerts = femCloth->mNbVerts;

    float4* vels = femCloth->mVelocity_InvMass;
    float4* posDelta = femCloth->mAccumulatedDeltaPos;
    float4* positions = femCloth->mPosition_InvMass;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    bool awake = false;

    if (globalThreadIndex < nbVerts)
    {
        const float settleTolerance = femCloth->mSettlingThreshold * dt;
        const float tolerance = femCloth->mSleepThreshold * dt;
        const float sleepDamping = 1.0f - min(1.0f, femCloth->mSettlingDamping * dt);

        const float4 delta = posDelta[globalThreadIndex];
        const PxgVec3 tDelta = pxgLoad3(delta);
        const PxgVec3 deltaVel = tDelta * (1.0f / dt);
        const float4 pos = positions[globalThreadIndex];

        if (pos.w != 0.0f) // skip kinematic and infinite mass particles
        {
            float velocityScaling = 1.0f;

            const float magSq = pxgMagnitudeSquared(tDelta);
            if (magSq < settleTolerance * settleTolerance)
            {
                awake = magSq >= tolerance * tolerance;

                velocityScaling = sleepDamping;
            }
            else
            {
                awake = true;
            }

            if (alwaysRunVelocityAveraging || velocityScaling != 1.0f)
            {
                const float4 vel = vels[globalThreadIndex];
                PxgVec3 tVel = pxgLoad3(vel);

                const float deltaVelMagSqr = pxgMagnitudeSquared(deltaVel);
                const float velMagSqr = pxgMagnitudeSquared(tVel);
                if (alwaysRunVelocityAveraging && deltaVelMagSqr < pxgMagnitudeSquared(tVel))
                    tVel = tVel * sqrt(deltaVelMagSqr / velMagSqr);

                vels[globalThreadIndex] = float4(velocityScaling * tVel.x, velocityScaling * tVel.y,
                    velocityScaling * tVel.z, vel.w);
            }
        }
    }

    awake = WaveActiveAnyTrue(awake);

    if ((groupThreadId.x & 31u) == 0u)
        pxgScFemClothIsAwake[groupThreadId.x / 32u] = uint(awake);

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x < 32u)
    {
        awake = pxgScFemClothIsAwake[groupThreadId.x] != 0u;
        awake = WaveActiveAnyTrue(awake);

        if (awake)
            InterlockedOr(femCloth->mIsActive, 1u);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMCloth.cu: cloth_sleeping

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_sleeping(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint numActiveCloths, uint* activeId, float dt, float resetCounter,
    float* wakeCounters, uint* stateChangedMask)
{
    const uint NumWarps = PXG_SC_FEMCLOTH_STEP / 32u;
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const bool active = globalThreadIdx < numActiveCloths;

    bool stateChanged = false;
    if (active)
    {
        const uint id = activeId[globalThreadIdx];
        PxgFEMCloth* femCloth = &femCloths[id];

        const bool reset = femCloth->mIsActive != 0u;

        float counter = wakeCounters[id];
        const bool wasActive = counter > 0.0f;

        if (reset)
            counter = resetCounter;
        else
            counter = max(0.0f, counter - dt);

        const bool isActive = counter > 0.0f;
        stateChanged = (isActive != wasActive);

        wakeCounters[id] = counter;
    }

    const uint mask = WaveActiveBallot(stateChanged).x;

    if ((groupThreadId.x & 31u) == 0u)
        pxgScFemClothSleepMasks[groupThreadId.x / 32u] = mask;

    GroupMemoryBarrierWithGroupSync();

    const uint startIdx = (groupId.x * blockDimX) / 32u;
    if (groupThreadId.x < NumWarps)
        stateChangedMask[startIdx + groupThreadId.x] = pxgScFemClothSleepMasks[groupThreadId.x];
}
#endif

// ---------------------------------------------------------------------------
// FEMClothConstraintPrep.cu: computeBarycentricPos

float4 pxgFcComputeBarycentricPos(uint4 triangleIdx, float4* position_invmass, float4 barycentric)
{
    const float4 a = position_invmass[triangleIdx.x];
    const float4 b = position_invmass[triangleIdx.y];
    const float4 c = position_invmass[triangleIdx.z];

    return a * barycentric.x + b * barycentric.y + c * barycentric.z;
}

// ---------------------------------------------------------------------------
// FEMClothConstraintPrep.cu: cloth_rigidContactPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_rigidContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, float4* contacts_restW, float4* normalPens, float4* barycentrics,
    PxgFemOtherContactInfo* contactInfos, uint* numContacts,
    PxgFemRigidConstraintBlock* primitiveConstraints, PxgPrePrepDesc* preDesc,
    PxgConstraintPrepareDesc* prepareDesc, float* rigidLambdaNs, float invDt,
    PxgSolverSharedDescBase* sharedDesc, bool isTGS)
{
    const uint tNumContacts = numContacts[0];

    uint* solverBodyIndices = preDesc->solverBodyIndices;
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        rigidLambdaNs[workIndex] = 0.0f;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        PxgFemRigidConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];

        const uint64_t pairInd0 = contactInfo.pairInd0;

        // First one is rigid body
        const uint64_t tRigidId = pairInd0;
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(tRigidId);

        // Second one is cloth
        const uint pairInd1 = contactInfo.pairInd1;

        PxgFEMCloth* cloth = &femClothes[pxgScGetClothId(pairInd1)];
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        if (elementId == 0xfffffu)
            continue;

        float4* accumDelta_invMass = cloth->mAccumulatedDeltaPos;

        const float4 contact_restW = contacts_restW[workIndex];
        const float4 normal_pen = normalPens[workIndex];

        const PxgVec3 p = pxgVec3(contact_restW.x, contact_restW.y, contact_restW.z);

        const float4 barycentric = barycentrics[workIndex];

        float4 deltaP;
        if (barycentric.w == 0.0f)
        {
            const uint4 vertexIndices = cloth->mTriangleVertexIndices[elementId];
            deltaP = pxgFcComputeBarycentricPos(vertexIndices, accumDelta_invMass, barycentric);
        }
        else
        {
            deltaP = accumDelta_invMass[elementId];
        }

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);
        const float pen = normal_pen.w - contact_restW.w;

        const PxgVec3 delta = pxgVec3(deltaP.x, deltaP.y, deltaP.z);

        pxgScPrepareFEMContacts(constraint, normal, (PxgSolverSharedDescPGS*)sharedDesc, p, pen, delta,
            rigidId, barycentric, prepareDesc, solverBodyIndices, cloth->mPenBiasClamp, invDt, isTGS,
            groupThreadId.x);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothConstraintPrep.cu: cloth_clothContactPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_clothContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFemFemContactInfo* contactInfos, uint* numContacts, uint maxContacts,
    PxsDeformableSurfaceMaterialData* clothMaterials, uint8_t* updateContactPairs)
{
    // Early exit if contact pairs are not updated.
    if (updateContactPairs[0] == 0u)
        return;

    const uint tNumContacts = min(numContacts[0], maxContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex == 0u) // Clamp the cloth contact count.
            numContacts[0] = tNumContacts;

        if (workIndex >= tNumContacts)
            return;

        PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        if (contactInfo.pxgIsValidPair()) // For different cloths, contactInfo is already set to valid.
            continue;

        const uint pairInd0 = uint(contactInfo.pairInd0);
        PxgFEMCloth* cloth0 = &clothes[pxgScGetClothId(pairInd0)];
        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);

        const uint pairInd1 = contactInfo.pairInd1;
        PxgFEMCloth* cloth1 = &clothes[pxgScGetClothId(pairInd1)];
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        if (contactInfo.pxgIsEdgeEdgePair()) // Edge-edge collision
        {
            // Edge0
            const uint e0_localIndex0 = contactInfo.pxgGetAuxInd0();
            const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;

            const uint4 triVertInd0 = cloth0->mTriangleVertexIndices[elementId0];
            uint vertexIndices0[4];
            vertexIndices0[0] = triVertInd0.x;
            vertexIndices0[1] = triVertInd0.y;
            vertexIndices0[2] = triVertInd0.z;
            vertexIndices0[3] = triVertInd0.w;
            const uint e0_v0 = vertexIndices0[e0_localIndex0];
            const uint e0_v1 = vertexIndices0[e0_localIndex1];

            // Edge1
            const uint e1_localIndex0 = contactInfo.pxgGetAuxInd1();
            const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;

            const uint4 triVertInd1 = cloth1->mTriangleVertexIndices[elementId1];
            uint vertexIndices1[4];
            vertexIndices1[0] = triVertInd1.x;
            vertexIndices1[1] = triVertInd1.y;
            vertexIndices1[2] = triVertInd1.z;
            vertexIndices1[3] = triVertInd1.w;
            const uint e1_v0 = vertexIndices1[e1_localIndex0];
            const uint e1_v1 = vertexIndices1[e1_localIndex1];

            // Compute the exact rest distance for filtering. Mark pairs as
            // valid if their rest distance exceeds the filter threshold.
            const PxgVec3 r0 = pxgLoad3(cloth0->mRestPosition[e0_v0]);
            const PxgVec3 r1 = pxgLoad3(cloth0->mRestPosition[e0_v1]);
            const PxgVec3 r2 = pxgLoad3(cloth1->mRestPosition[e1_v0]);
            const PxgVec3 r3 = pxgLoad3(cloth1->mRestPosition[e1_v1]);

            // Linear blending coefficients for edge0 and edge1, respectively.
            float s = 0.0f;
            float t = 0.0f;
            float restDistSq = 0.0f;

            // Computationally more expensive than closestPtLineLine.
            pxgFcClosestPtEdgeEdge(r0, r1, r2, r3, s, t, restDistSq);

            // Apply exact (non-approximated) rest distance filtering.
            if (restDistSq > cloth0->mSelfCollisionFilterDistance * cloth0->mSelfCollisionFilterDistance)
            {
                contactInfo.pxgMarkValid();
                contactInfos[workIndex] = contactInfo;
            }
        }
        else // Vertex-triangle collision
        {
            const uint4 triVertId1 = cloth1->mTriangleVertexIndices[elementId1];
            const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

            // Compute the exact rest distance for filtering. Mark pairs as
            // valid if their rest distance exceeds the filter threshold.
            const PxgVec3 r0 = pxgLoad3(cloth0->mRestPosition[vertIndices.x]);
            const PxgVec3 r1 = pxgLoad3(cloth1->mRestPosition[vertIndices.y]);
            const PxgVec3 r2 = pxgLoad3(cloth1->mRestPosition[vertIndices.z]);
            const PxgVec3 r3 = pxgLoad3(cloth1->mRestPosition[vertIndices.w]);

            const PxgVec3 r12 = r2 - r1;
            const PxgVec3 r13 = r3 - r1;

            // Apply exact (non-approximated) rest distance filtering.
            const PxgVec3 closest = pxgClosestPtPointTriangle2(r0, r1, r2, r3, r12, r13);

            const float restDistSq = pxgMagnitudeSquared(r0 - closest);
            if (restDistSq > cloth0->mSelfCollisionFilterDistance * cloth0->mSelfCollisionFilterDistance)
            {
                contactInfo.pxgMarkValid();
                contactInfos[workIndex] = contactInfo;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothConstraintPrep.cu: cloth_particleContactPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_particleContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgParticleSystem* particlesystems, float4* contacts, float4* normalPens,
    float4* barycentrics, PxgFemOtherContactInfo* contactInfos, uint* numContacts,
    PxgFEMParticleConstraintBlock* spConstraints, float2* softBodyAppliedForces,
    float2* particleAppliedForces)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        // initialize appliedForces to be zero
        softBodyAppliedForces[workIndex] = float2(0.0f, 0.0f);
        particleAppliedForces[workIndex] = float2(0.0f, 0.0f);

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        PxgFEMParticleConstraintBlock* constraint = &spConstraints[workIndex / 32u];

        const uint64_t pairInd0 = contactInfo.pairInd0;

        // pairInd0 is a particle system
        const uint tParticleSystemId = pxgScGetParticleSystemId(pairInd0);
        const uint tParticleIndex = pxgScGetParticleIndex(pairInd0);

        // second one will be cloth
        const uint pairInd1 = contactInfo.pairInd1;
        PxgFEMCloth* cloth = &clothes[pxgScGetClothId(pairInd1)];
        const uint triangleInd = pxgFcGetClothElementIndex(pairInd1);

        const uint4 triVertInd = cloth->mTriangleVertexIndices[triangleInd];

        // get out the contact point
        const float4 contact = contacts[workIndex];
        const float4 normal_pen = normalPens[workIndex];

        const PxgVec3 p = pxgVec3(contact.x, contact.y, contact.z);

        const float4 barycentric = barycentrics[workIndex];

        float4 delta1_invMass;
        const float4 delta1 = pxgFcComputeTriangleContact(cloth->mAccumulatedDeltaPos, triVertInd,
            barycentric, delta1_invMass);
        const float invMass1 = delta1.w;

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        PxgParticleSystem* particleSystem = &particlesystems[tParticleSystemId];

        const float4 deltaP_invMass = particleSystem->mSortedDeltaP[tParticleIndex];

        const float invMass0 = deltaP_invMass.w;

        const PxgVec3 delta = pxgVec3(delta1.x - deltaP_invMass.x, delta1.y - deltaP_invMass.y,
            delta1.z - deltaP_invMass.z);

        const float pen = normal_pen.w + pxgDot(normal, delta) - cloth->mRestDistance;

        const float unitResponse = invMass0 + invMass1;
        const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

        constraint->normal_pen[threadIndexInWarp] = float4(normal.x, normal.y, normal.z, pen);
        constraint->barycentric[threadIndexInWarp] = barycentric;
        constraint->velMultiplier[threadIndexInWarp] = velMultiplier;
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothConstraintPrep.cu: cloth_rigidAttachmentPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_rigidAttachmentPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFEMRigidAttachment* rigidAttachments, uint* activeRigidAttachments,
    PxgNodeIndex* rigidAttachmentIds, uint numRigidAttachments,
    PxgFEMRigidAttachmentConstraint* attachmentConstraints, PxgPrePrepDesc* preDesc,
    PxgConstraintPrepareDesc* prepareDesc, PxgSolverSharedDescBase* sharedDesc, float4* rigidDeltaVel)
{
    PxAlignedTransformMirror* bodyFrames = (PxAlignedTransformMirror*)prepareDesc->body2WorldPool;

    uint* solverBodyIndices = preDesc->solverBodyIndices;
    PxgSolverBodyData* solverBodyData = (PxgSolverBodyData*)prepareDesc->solverBodyDataPool;
    PxgSolverTxIData* solverDataTxIPool = (PxgSolverTxIData*)prepareDesc->solverBodyTxIDataPool;

    PxgBodySim* bodySims = sharedDesc->mBodySimBufferDeviceData;

    const uint nbBlocksRequired = (numRigidAttachments + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numRigidAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentId = activeRigidAttachments[workIndex];

        const PxgFEMRigidAttachment attachment = rigidAttachments[attachmentId];
        PxgFEMRigidAttachmentConstraint* constraint = &attachmentConstraints[index];

        const uint elemId = attachment.index1;
        const uint clothId = pxgScGetClothId(elemId);
        const uint elemIdx = pxgFcGetClothElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(attachment.baryOrType1);

        PxgFEMCloth* cloth = &clothes[clothId];

        float4* pos_invMass = cloth->mPosition_InvMass;

        float4 attachmentPose;
        float invMass1;
        if (elemIsVertex)
        {
            attachmentPose = pos_invMass[elemIdx];
            invMass1 = attachmentPose.w;
        }
        else
        {
            const float4 barycentric = attachment.baryOrType1;
            const uint4 triVertInd = cloth->mTriangleVertexIndices[elemIdx];
            const float4 pos_iMass0 = pos_invMass[triVertInd.x];
            const float4 pos_iMass1 = pos_invMass[triVertInd.y];
            const float4 pos_iMass2 = pos_invMass[triVertInd.z];
            attachmentPose = pos_iMass0 * barycentric.x + pos_iMass1 * barycentric.y +
                pos_iMass2 * barycentric.z;
            // Squared-bary invMass for the constraint Jacobian-Mass-Jacobian
            // denominator. Matches the solve kernel + FEMCollision.
            invMass1 = barycentric.x * barycentric.x * pos_iMass0.w +
                barycentric.y * barycentric.y * pos_iMass1.w +
                barycentric.z * barycentric.z * pos_iMass2.w;
        }
        const PxgVec3 point = pxgVec3(attachmentPose.x, attachmentPose.y, attachmentPose.z);

        const float4 ra4 = float4(attachment.localPose0.x, attachment.localPose0.y,
            attachment.localPose0.z, 0.0f);

        // nodeIndex
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(attachment.index0);
        uint bodyIdx = 0u;
        if (!pxgNodeIndexIsStaticBody(rigidId))
            bodyIdx = solverBodyIndices[pxgNodeIndexIndex(rigidId)];

        rigidAttachmentIds[workIndex] = rigidId;

        const PxgVec3 normal0 = pxgVec3(1.0f, 0.0f, 0.0f);
        const PxgVec3 normal1 = pxgVec3(0.0f, 1.0f, 0.0f);
        const PxgVec3 normal2 = pxgVec3(0.0f, 0.0f, 1.0f);

        if (pxgNodeIndexIsArticulation(rigidId) != 0u)
        {
            const uint nodeIndexA = pxgNodeIndexIndex(rigidId);
            const uint artiId = bodySims[nodeIndexA].articulationRemapId;

            PxgArticulation articulation = sharedDesc->articulations[artiId];

            const uint linkID = pxgNodeIndexArticulationLinkId(rigidId);
            const PxgTransform body2World = articulation.linkBody2Worlds[linkID];

            const PxgVec3 bodyFrame0p = pxgVec3(body2World.p.x, body2World.p.y, body2World.p.z);

            PxgVec3 ra = pxgVec3(ra4.x, ra4.y, ra4.z);
            ra = pxgQuatRotate(body2World.q, ra);
            const PxgVec3 error = ra + bodyFrame0p - point;

            const PxgVec3 raXn0 = pxgCross(ra, normal0);
            const PxgVec3 raXn1 = pxgCross(ra, normal1);
            const PxgVec3 raXn2 = pxgCross(ra, normal2);

            const PxgSpatialMatrix spatialResponse = articulation.spatialResponseMatrixW[linkID];
            const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse,
                pxgSpatialVector(normal0, raXn0));
            const PxgSpatialVector deltaV1 = pxgSpatialMatrixMul(spatialResponse,
                pxgSpatialVector(normal1, raXn1));
            const PxgSpatialVector deltaV2 = pxgSpatialMatrixMul(spatialResponse,
                pxgSpatialVector(normal2, raXn2));

            const float resp0 = pxgDot(deltaV0.top, raXn0) + pxgDot(deltaV0.bottom, normal0) + invMass1;
            const float resp1 = pxgDot(deltaV1.top, raXn1) + pxgDot(deltaV1.bottom, normal1) + invMass1;
            const float resp2 = pxgDot(deltaV2.top, raXn2) + pxgDot(deltaV2.bottom, normal2) + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = pxgDot(error, normal0);
            const float biasedErr1 = pxgDot(error, normal1);
            const float biasedErr2 = pxgDot(error, normal2);

            constraint->raXn0_biasW[offset] = float4(raXn0.x, raXn0.y, raXn0.z, biasedErr0);
            constraint->raXn1_biasW[offset] = float4(raXn1.x, raXn1.y, raXn1.z, biasedErr1);
            constraint->raXn2_biasW[offset] = float4(raXn2.x, raXn2.y, raXn2.z, biasedErr2);
            // Articulations don't use invMass0. Set it to 1.0 so the impulse
            // scaling for the linear impulse stays an impulse.
            constraint->velMultiplierXYZ_invMassW[offset] = float4(velMultiplier0, velMultiplier1,
                velMultiplier2, 1.0f);
            constraint->elemId[offset] = elemId;
            constraint->rigidId[offset] = pxgNodeIndexGetInd(rigidId);
            constraint->baryOrType[offset] = attachment.baryOrType1;
            constraint->rigidBodyReferenceCount[offset] = attachment.rigidBodyReferenceCount;
        }
        else
        {
            const float4 linVel_invMass0 = solverBodyData[bodyIdx].initialLinVelXYZ_invMassW;
            const float invMass0 = linVel_invMass0.w;

            PxgMat33 invSqrtInertia0;
            float inertiaScale = 1.0f;
            if (invMass0 == 0.0f && !pxgNodeIndexIsStaticBody(rigidId))
            {
                invSqrtInertia0 = pxgMat33Identity();
                inertiaScale = 0.0f;
            }
            else
            {
                invSqrtInertia0 = solverDataTxIPool[bodyIdx].sqrtInvInertia;
            }

            const PxAlignedTransformMirror bodyFrame0 = bodyFrames[bodyIdx];
            const PxgVec3 bodyFrame0p = pxgVec3(bodyFrame0.p.x, bodyFrame0.p.y, bodyFrame0.p.z);

            PxgVec3 ra = pxgVec3(ra4.x, ra4.y, ra4.z);
            ra = pxgQuatRotate(bodyFrame0.q, ra);
            const PxgVec3 error = ra + bodyFrame0p - point;

            const PxgVec3 raXn0 = pxgCross(ra, normal0);
            const PxgVec3 raXn1 = pxgCross(ra, normal1);
            const PxgVec3 raXn2 = pxgCross(ra, normal2);

            const PxgVec3 raXnSqrtInertia0 = pxgMat33Transform(invSqrtInertia0, raXn0);
            const PxgVec3 raXnSqrtInertia1 = pxgMat33Transform(invSqrtInertia0, raXn1);
            const PxgVec3 raXnSqrtInertia2 = pxgMat33Transform(invSqrtInertia0, raXn2);
            const float resp0 = pxgDot(raXnSqrtInertia0, raXnSqrtInertia0) * inertiaScale + invMass0 + invMass1;
            const float resp1 = pxgDot(raXnSqrtInertia1, raXnSqrtInertia1) * inertiaScale + invMass0 + invMass1;
            const float resp2 = pxgDot(raXnSqrtInertia2, raXnSqrtInertia2) * inertiaScale + invMass0 + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = pxgDot(error, normal0);
            const float biasedErr1 = pxgDot(error, normal1);
            const float biasedErr2 = pxgDot(error, normal2);

            constraint->raXn0_biasW[offset] = float4(raXnSqrtInertia0.x, raXnSqrtInertia0.y,
                raXnSqrtInertia0.z, biasedErr0);
            constraint->raXn1_biasW[offset] = float4(raXnSqrtInertia1.x, raXnSqrtInertia1.y,
                raXnSqrtInertia1.z, biasedErr1);
            constraint->raXn2_biasW[offset] = float4(raXnSqrtInertia2.x, raXnSqrtInertia2.y,
                raXnSqrtInertia2.z, biasedErr2);
            constraint->velMultiplierXYZ_invMassW[offset] = float4(velMultiplier0, velMultiplier1,
                velMultiplier2, invMass0);
            constraint->elemId[offset] = elemId;
            constraint->rigidId[offset] = pxgNodeIndexGetInd(rigidId);
            constraint->baryOrType[offset] = attachment.baryOrType1;
            constraint->rigidBodyReferenceCount[offset] = attachment.rigidBodyReferenceCount;

            if (rigidDeltaVel != nullptr)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numRigidAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: queryRigidClothContactReferenceCount

void pxgFcQueryRigidClothContactReferenceCount(PxgFEMCloth* femClothes,
    PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints, uint* numContacts,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float dt,
    float* appliedForces, uint* rigidBodyReferenceCounts, bool isTGS, uint blockDimX, uint gridDimX,
    uint idx, uint groupIdX)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = idx & 31u;

    const PxgVelocityReader velocityReader = pxgFcMakeVelocityReader(prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupIdX * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        const bool wasActive = pxgFcFemOtherIsInCollision(contactInfo);
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint pairInd1 = contactInfo.pairInd1;

        PxgFemRigidConstraintBlock* constraint = &constraints[workIndex / 32u];
        const float4 fricTan0_invMass0 = constraint->fricTan0_invMass0[threadIndexInWarp];
        const float4 bc = constraint->barycentric[threadIndexInWarp];

        // First actor: rigid body
        const uint64_t tRigidId = pairInd0;
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(tRigidId);

        // Second actor: cloth (both triangle and vertex)
        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        // Note: PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI == PXG_SC_MAX_NB_DEFORMABLE_SURFACE_VTX
        if (elementId < PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            const bool checkOnlyActivity = true; // Check only if the constraint is active.
            bool isActive = false;

            PxgFEMCloth* cloth = &femClothes[clothId];

            FEMCollision femCollision = pxgFcMakeFEMCollision();
            femCollision.isTGS = isTGS;

            const int globalRigidBodyId = pxgFcFemCollisionGlobalRigidBodyId(prePrepDesc, rigidId,
                numSolverBodies, artiCoreDesc->mMaxLinksPerArticulation);

            // For vertex collision, only x component of the barycentric coordinates is used (1.0).
            const PxgVec3 bcVec = (bc.w == 0.0f) ? pxgVec3(bc.x, bc.y, bc.z) : pxgVec3(1.0f, 0.0f, 0.0f);
            const PxgVec3 deformableInvMasses = pxgFcFemCollisionReadCloth(femCollision, cloth, elementId,
                bc, nullptr, checkOnlyActivity);

            const bool ogc = (uint(cloth->mSurfaceFlags) & 4u) != 0u;
            const float appliedForce = appliedForces[workIndex];
            isActive = ogc ? (appliedForce > 0.0f) : wasActive;
            if (!isActive)
                isActive = pxgFcFemCollisionInitialize(femCollision, fricTan0_invMass0, constraint,
                    appliedForce, rigidId, velocityReader, dt, bcVec, false, checkOnlyActivity, threadIndexInWarp);
            if (isActive != wasActive)
            {
                pxgFcFemOtherMarkInCollision(contactInfo, isActive);
            }

            if (isActive)
            {
                // Update cloth
                {
                    if (bc.w == 0.0f) // Cloth triangle
                    {
                        // Increment the reference count of the three vertices.
                        const uint4 triVertId = cloth->mTriangleVertexIndices[elementId];
                        if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                            pxgAtomicAdd(&cloth->mDeltaPos[triVertId.x].w, 1.0f);
                        if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                            pxgAtomicAdd(&cloth->mDeltaPos[triVertId.y].w, 1.0f);
                        if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                            pxgAtomicAdd(&cloth->mDeltaPos[triVertId.z].w, 1.0f);
                    }
                    else // Cloth vertex
                    {
                        // Increment the reference count of the single vertex.
                        if (deformableInvMasses.x != 0.0f)
                            pxgAtomicAdd(&cloth->mDeltaPos[elementId].w, 1.0f);
                    }
                }

                // Update rigidbody
                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                {
                    // Increment the reference count of the rigid body.
                    InterlockedAdd(rigidBodyReferenceCounts[globalRigidBodyId], 1u);
                }
            }
        }

        contactInfos[workIndex] = contactInfo;
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothContactReferenceCountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float dt, float* appliedForces,
    uint* rigidBodyReferenceCounts)
{
    const bool isTGS = false;
    pxgFcQueryRigidClothContactReferenceCount(femClothes, contactInfos, constraints, numContacts,
        prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, dt, appliedForces,
        rigidBodyReferenceCounts, isTGS, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothContactReferenceCountTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float dt, float* appliedForces,
    uint* rigidBodyReferenceCounts)
{
    const bool isTGS = true;
    pxgFcQueryRigidClothContactReferenceCount(femClothes, contactInfos, constraints, numContacts,
        prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, dt, appliedForces,
        rigidBodyReferenceCounts, isTGS, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: solveRigidClothContact

void pxgFcSolveRigidClothContact(PxgFEMCloth* femClothes, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float dt, float4* rigidDeltaVel, float* appliedForces,
    uint* rigidBodyReferenceCounts, PxsDeformableSurfaceMaterialData* materials,
    PxsMaterialData* rigidBodyMaterials, bool isTGS, uint blockDimX, uint gridDimX, uint idx,
    uint groupIdX)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = idx & 31u;

    const PxgVelocityReader velocityReader = pxgFcMakeVelocityReader(prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupIdX * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        const bool isActive = pxgFcFemOtherIsInCollision(contactInfo);
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint pairInd1 = contactInfo.pairInd1;

        PxgFemRigidConstraintBlock* constraint = &constraints[workIndex / 32u];
        const float4 fricTan0_invMass0 = constraint->fricTan0_invMass0[threadIndexInWarp];
        const float4 bc = constraint->barycentric[threadIndexInWarp];

        // First actor: rigid body
        const uint64_t tRigidId = pairInd0;
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(tRigidId);

        // Second actor: cloth (both triangle and vertex)
        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        // Note: PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI == PXG_SC_MAX_NB_DEFORMABLE_SURFACE_VTX
        if (elementId < PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            const bool checkOnlyActivity = false;

            FEMCollision femCollision = pxgFcMakeFEMCollision();
            femCollision.isTGS = isTGS;

            const int globalRigidBodyId = pxgFcFemCollisionGlobalRigidBodyId(prePrepDesc, rigidId,
                numSolverBodies, artiCoreDesc->mMaxLinksPerArticulation);
            PxgVec3 deltaLinVel0 = pxgVec3Zero();
            PxgVec3 deltaAngVel0 = pxgVec3Zero();
            float count = 0.0f;

            if (isActive)
            {
                PxgFEMCloth* cloth = &femClothes[clothId];

                // For vertex collision, only x component of the barycentric coordinates is used (1.0).
                const PxgVec3 bcVec = (bc.w == 0.0f) ? pxgVec3(bc.x, bc.y, bc.z) : pxgVec3(1.0f, 0.0f, 0.0f);

                pxgFcFemCollisionReadRigidBody(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w,
                    rigidBodyReferenceCounts,
                    &rigidBodyMaterials[contactInfo.pxgGetRigidMaterialIndex()]);
                pxgFcFemCollisionReadCloth(femCollision, cloth, elementId, bc, materials, checkOnlyActivity);

                pxgFcFemCollisionInitialize(femCollision, fricTan0_invMass0, constraint,
                    appliedForces[workIndex], rigidId, velocityReader, dt, bcVec, isActive,
                    checkOnlyActivity, threadIndexInWarp);

                // Compute cloth delta
                PxgVec3 deltaPos;
                appliedForces[workIndex] = pxgFcFemCollisionComputeFEMChange(femCollision, deltaPos, dt);

                // Update cloth
                pxgFcFemCollisionWriteCloth(femCollision, cloth, elementId, bc, deltaPos);

                // Compute rigid body delta
                if (fricTan0_invMass0.w != 0.0f && !pxgNodeIndexIsStaticBody(rigidId))
                {
                    count = 1.0f;
                    pxgFcFemCollisionComputeRigidChange(femCollision, deltaLinVel0, deltaAngVel0, rigidId,
                        fricTan0_invMass0.w);
                }
            }

            // Update rigid body
            pxgFcFemCollisionWriteRigidBody(deltaLinVel0, deltaAngVel0, rigidDeltaVel, workIndex,
                workIndex + tNumContacts, count);
        }

        contactInfos[workIndex] = contactInfo;
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothCollisionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float4* rigidDeltaVel, float* appliedForces,
    uint* rigidBodyReferenceCounts, float dt, PxsDeformableSurfaceMaterialData* materials,
    PxsMaterialData* rigidBodyMaterials)
{
    const bool isTGS = false;
    pxgFcSolveRigidClothContact(femClothes, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, sharedDesc, dt, rigidDeltaVel, appliedForces,
        rigidBodyReferenceCounts, materials, rigidBodyMaterials, isTGS, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}
#endif

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothCollisionTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float4* rigidDeltaVel, float* appliedForces,
    uint* rigidBodyReferenceCounts, float dt, PxsDeformableSurfaceMaterialData* materials,
    PxsMaterialData* rigidBodyMaterials)
{
    const bool isTGS = true;
    pxgFcSolveRigidClothContact(femClothes, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, sharedDesc, dt, rigidDeltaVel, appliedForces,
        rigidBodyReferenceCounts, materials, rigidBodyMaterials, isTGS, blockDimX, gridDimX,
        groupThreadId.x, groupId.x);
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveClothClothDeltaVTLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveClothClothDeltaVTLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* cloths, PxgFemFemContactInfo* contactInfos, uint* numContacts, float dt)
{
    const uint tNumContacts = numContacts[0];
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        if (!pxgFcFemFemIsInCollision(contactInfo))
            continue;

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        PxgFEMCloth* cloth0 = &cloths[clothId0];
        PxgFEMCloth* cloth1 = &cloths[clothId1];

        const uint4 triVertId1 = cloth1->mTriangleVertexIndices[elementId1];
        const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

        const float4 x0 = cloth0->mPosition_InvMass[vertIndices.x];
        const float4 x1 = cloth1->mPosition_InvMass[vertIndices.y];
        const float4 x2 = cloth1->mPosition_InvMass[vertIndices.z];
        const float4 x3 = cloth1->mPosition_InvMass[vertIndices.w];

        const float4 prevX0 = cloth0->mPrevPositionInContactOffset[vertIndices.x];
        const float4 prevX1 = cloth1->mPrevPositionInContactOffset[vertIndices.y];
        const float4 prevX2 = cloth1->mPrevPositionInContactOffset[vertIndices.z];
        const float4 prevX3 = cloth1->mPrevPositionInContactOffset[vertIndices.w];

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);
        const float4 invMasses = float4(x0.w, x1.w, x2.w, x3.w);

        float s = 0.0f;
        float t = 0.0f;
        pxgFcClosestPtPointTriangle(xx0, xx1, xx2, xx3, s, t);
        const float r = 1.0f - s - t;
        const float4 weights = float4(1.0f, -r, -s, -t); // cloth0 - cloth1

        const PxgVec3 disp = xx0 * weights.x + xx1 * weights.y + xx2 * weights.z + xx3 * weights.w;
        const float dispSq = pxgMagnitudeSquared(disp);

        PxgVec3 normal;
        if (dispSq < PXG_SC_FEMCLOTH_NORMAL_FALLBACK_DISTSQ)
        {
            // Vertex is nearly on the triangle, use triangle normal
            const PxgVec3 ab = xx2 - xx1;
            const PxgVec3 ac = xx3 - xx1;
            normal = pxgCross(ab, ac);

            const float nLenSq = pxgMagnitudeSquared(normal);
            if (nLenSq < PXG_SC_FEMCLOTH_THRESHOLD)
            {
                // Degenerate triangle. Skip this contact
                continue;
            }

            normal = normal * (1.0f / sqrt(nLenSq));

            // Flip if pointing inward
            const PxgVec3 toVertex = xx0 - xx1;
            if (pxgDot(normal, toVertex) < 0.0f)
                normal = -normal;
        }
        else
        {
            // Use normalized direction
            const float dist = sqrt(dispSq);
            normal = disp * (1.0f / dist);
        }

        const float4 relDelta4 = (x0 - prevX0) * weights.x + (x1 - prevX1) * weights.y +
            (x2 - prevX2) * weights.z + (x3 - prevX3) * weights.w;
        const PxgVec3 relDelta = pxgVec3(relDelta4.x, relDelta4.y, relDelta4.z);

        pxgFcApplyContactDelta(disp, normal, invMasses, weights, vertIndices, cloth0, cloth1, cloth1,
            relDelta);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveClothClothDeltaEELaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveClothClothDeltaEELaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* cloths, PxgFemFemContactInfo* contactInfos, uint* numContacts, float dt)
{
    const uint tNumContacts = numContacts[0];
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        if (!pxgFcFemFemIsInCollision(contactInfo))
            continue;

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint e0_localIndex0 = contactInfo.pxgGetAuxInd0();
        const uint e1_localIndex0 = contactInfo.pxgGetAuxInd1();

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        PxgFEMCloth* cloth0 = &cloths[clothId0];
        PxgFEMCloth* cloth1 = &cloths[clothId1];

        uint4 vertIndices;

        // Edge0
        const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;

        const uint4 triVertInd0 = cloth0->mTriangleVertexIndices[elementId0];
        uint vertexIndices0[4];
        vertexIndices0[0] = triVertInd0.x;
        vertexIndices0[1] = triVertInd0.y;
        vertexIndices0[2] = triVertInd0.z;
        vertexIndices0[3] = triVertInd0.w;

        vertIndices.x = vertexIndices0[e0_localIndex0];
        vertIndices.y = vertexIndices0[e0_localIndex1];

        // Edge1
        const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;
        const uint4 triVertInd1 = cloth1->mTriangleVertexIndices[elementId1];
        uint vertexIndices1[4];
        vertexIndices1[0] = triVertInd1.x;
        vertexIndices1[1] = triVertInd1.y;
        vertexIndices1[2] = triVertInd1.z;
        vertexIndices1[3] = triVertInd1.w;

        vertIndices.z = vertexIndices1[e1_localIndex0];
        vertIndices.w = vertexIndices1[e1_localIndex1];

        const float4 x0 = cloth0->mPosition_InvMass[vertIndices.x];
        const float4 x1 = cloth0->mPosition_InvMass[vertIndices.y];
        const float4 x2 = cloth1->mPosition_InvMass[vertIndices.z];
        const float4 x3 = cloth1->mPosition_InvMass[vertIndices.w];

        const float4 prevX0 = cloth0->mPrevPositionInContactOffset[vertIndices.x];
        const float4 prevX1 = cloth0->mPrevPositionInContactOffset[vertIndices.y];
        const float4 prevX2 = cloth1->mPrevPositionInContactOffset[vertIndices.z];
        const float4 prevX3 = cloth1->mPrevPositionInContactOffset[vertIndices.w];

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);
        const float4 invMasses = float4(x0.w, x1.w, x2.w, x3.w);

        // Vertex-edge collisions are handled in vertex-triangle collisions.
        float s = 0.0f;
        float t = 0.0f;
        float distSq = 0.0f;
        const bool isValid = pxgFcClosestPtLineLine(xx0, xx1, xx2, xx3, s, t, distSq);

        float4 weights = float4(1.0f - s, s, -(1.0f - t), -t); // cloth0 - cloth1
        const PxgVec3 disp = xx0 * weights.x + xx1 * weights.y + xx2 * weights.z + xx3 * weights.w;

        PxgVec3 normal;
        if (distSq < PXG_SC_FEMCLOTH_NORMAL_FALLBACK_DISTSQ)
        {
            if (!isValid)
                continue; // edges parallel/zero-length AND close -> normal undefined
            normal = pxgCross(xx1 - xx0, xx3 - xx2);
            normal = normal * (1.0f / sqrt(pxgMagnitudeSquared(normal)));
        }
        else
        {
            const float dist = sqrt(distSq);
            normal = disp * (1.0f / dist);
        }

        if (!isValid) // Degenerate cases, re-adjust the weights so the contact constraint is applied at the mid points.
            weights = float4(0.5f, 0.5f, -0.5f, -0.5f);

        const float4 relDelta4 = (x0 - prevX0) * weights.x + (x1 - prevX1) * weights.y +
            (x2 - prevX2) * weights.z + (x3 - prevX3) * weights.w;
        const PxgVec3 relDelta = pxgVec3(relDelta4.x, relDelta4.y, relDelta4.z);

        pxgFcApplyContactDelta(disp, normal, invMasses, weights, vertIndices, cloth0, cloth1, cloth0,
            relDelta);
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_queryClothClothContactVTCountLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryClothClothContactVTCountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* cloths, PxgFemFemContactInfo* contactInfos, uint* numContacts)
{
    const uint tNumContacts = numContacts[0];
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        if (!contactInfo.pxgIsValidPair())
        {
            pxgFcFemFemMarkInCollision(contactInfo, false);
            contactInfos[workIndex] = contactInfo;
            continue;
        }

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        PxgFEMCloth* cloth0 = &cloths[clothId0];
        PxgFEMCloth* cloth1 = &cloths[clothId1];

        const uint4 triVertId1 = cloth1->mTriangleVertexIndices[elementId1];
        const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

        const float4 x0 = cloth0->mPosition_InvMass[vertIndices.x];
        const float4 x1 = cloth1->mPosition_InvMass[vertIndices.y];
        const float4 x2 = cloth1->mPosition_InvMass[vertIndices.z];
        const float4 x3 = cloth1->mPosition_InvMass[vertIndices.w];

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);

        float s = 0.0f;
        float t = 0.0f;
        pxgFcClosestPtPointTriangle(xx0, xx1, xx2, xx3, s, t);
        const float r = 1.0f - s - t;
        const float4 weights = float4(1.0f, -r, -s, -t); // cloth0 - cloth1

        pxgFcCountContact(weights, xx0, xx1, xx2, xx3, contactInfo, cloth0, cloth1, cloth1, vertIndices);
        contactInfos[workIndex] = contactInfo;
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_queryClothClothContactEECountLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryClothClothContactEECountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* cloths, PxgFemFemContactInfo* contactInfos, uint* numContacts)
{
    const uint tNumContacts = numContacts[0];
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        if (!contactInfo.pxgIsValidPair())
        {
            pxgFcFemFemMarkInCollision(contactInfo, false);
            contactInfos[workIndex] = contactInfo;
            continue;
        }

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint e0_localIndex0 = contactInfo.pxgGetAuxInd0();
        const uint e1_localIndex0 = contactInfo.pxgGetAuxInd1();

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        PxgFEMCloth* cloth0 = &cloths[clothId0];
        PxgFEMCloth* cloth1 = &cloths[clothId1];

        uint4 vertIndices;

        // Edge0
        const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;
        const uint4 triVertInd0 = cloth0->mTriangleVertexIndices[elementId0];
        uint vertexIndices0[4];
        vertexIndices0[0] = triVertInd0.x;
        vertexIndices0[1] = triVertInd0.y;
        vertexIndices0[2] = triVertInd0.z;
        vertexIndices0[3] = triVertInd0.w;

        vertIndices.x = vertexIndices0[e0_localIndex0];
        vertIndices.y = vertexIndices0[e0_localIndex1];

        // Edge1
        const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;
        const uint4 triVertInd1 = cloth1->mTriangleVertexIndices[elementId1];
        uint vertexIndices1[4];
        vertexIndices1[0] = triVertInd1.x;
        vertexIndices1[1] = triVertInd1.y;
        vertexIndices1[2] = triVertInd1.z;
        vertexIndices1[3] = triVertInd1.w;

        vertIndices.z = vertexIndices1[e1_localIndex0];
        vertIndices.w = vertexIndices1[e1_localIndex1];

        const float4 x0 = cloth0->mPosition_InvMass[vertIndices.x];
        const float4 x1 = cloth0->mPosition_InvMass[vertIndices.y];
        const float4 x2 = cloth1->mPosition_InvMass[vertIndices.z];
        const float4 x3 = cloth1->mPosition_InvMass[vertIndices.w];

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);

        // Vertex-edge collisions are handled in vertex-triangle collisions.
        float s = 0.0f;
        float t = 0.0f;
        float distSq = 0.0f;
        pxgFcClosestPtLineLine(xx0, xx1, xx2, xx3, s, t, distSq);
        const bool isOutside = ((s < PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
            (s > PXG_SC_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
            (t < PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
            (t > PXG_SC_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

        if (isOutside)
        {
            pxgFcFemFemMarkInCollision(contactInfo, false);
            contactInfos[workIndex] = contactInfo;
            continue;
        }

        const float4 weights = float4(1.0f - s, s, -(1.0f - t), -t); // cloth0 - cloth1

        pxgFcCountContact(weights, xx0, xx1, xx2, xx3, contactInfo, cloth0, cloth1, cloth0, vertIndices);
        contactInfos[workIndex] = contactInfo;
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_applyExternalDeltasLaunch (multiple blocks
// deal with one cloth)

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_applyExternalDeltasLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femClothes, uint* activeClothes, float dt)
{
    const uint clothId = activeClothes[groupId.y];
    const PxgFEMCloth cloth = femClothes[clothId];

    float4* curPositions = cloth.mPosition_InvMass;
    float4* velocities = cloth.mVelocity_InvMass;

    float4* accumulatedDeltaPos = cloth.mAccumulatedDeltaPos;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = cloth.mNbVerts;

    if (vertIdx < nbVerts)
    {
        float4 delta = cloth.mDeltaPos[vertIdx];

        if (delta.w != 0.0f)
        {
            float4 accumDelta = accumulatedDeltaPos[vertIdx];

            const float invDt = 1.0f / dt;
            float4 pos = curPositions[vertIdx];
            float4 vel = velocities[vertIdx];
            const float scale = 1.0f / delta.w;

            delta.x *= scale;
            delta.y *= scale;
            delta.z *= scale;
            delta.w = 0.0f;

            vel += delta * invDt;
            pos += delta;
            accumDelta += delta;

            curPositions[vertIdx] = pos;
            velocities[vertIdx] = vel;
            accumulatedDeltaPos[vertIdx] = accumDelta;

            // Clear delta
            cloth.mDeltaPos[vertIdx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_updateClothContactValidityLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_updateClothContactValidityLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* femCloths, uint* activeIds, bool adaptiveCollisionPairUpdate,
    bool forceUpdateClothContactPairs, uint8_t* updateContactPairs, uint* VTContactCount,
    uint* EEContactCount, float dt)
{
    const uint id = activeIds[groupId.y];
    PxgFEMCloth* femCloth = &femCloths[id];
    const uint nbVerts = femCloth->mNbVerts;

    float4* curPositions = femCloth->mPosition_InvMass;
    float4* prevPositionsInContactOffset = femCloth->mPrevPositionInContactOffset;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const bool updateAdaptiveCollisionPair = adaptiveCollisionPairUpdate && (updateContactPairs[0] == 1u);

    if (updateAdaptiveCollisionPair && globalThreadIndex == 0u && groupId.y == 0u)
    {
        // Reset the contact count.
        VTContactCount[0] = 0u;
        EEContactCount[0] = 0u;
    }

    if (globalThreadIndex < nbVerts)
    {
        float4 curPos = curPositions[globalThreadIndex];
        if (updateAdaptiveCollisionPair)
        {
            curPos.w = 1.0f; // Mark prevPosInContactOffset as set.

            // Update prevPositionInContactOffset to the current position. The
            // difference indicates how much a vertex has moved after the
            // contact pairs were updated.
            prevPositionsInContactOffset[globalThreadIndex] = curPos;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveCPOutputClothDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveCPOutputClothDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgParticleSystem* particlesystems, PxgFemOtherContactInfo* contactInfos,
    PxgFEMParticleConstraintBlock* constraints, uint* numContacts, float2* appliedForces,
    PxsDeformableSurfaceMaterialData* materials, float biasCoefficient)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];

        PxgFEMParticleConstraintBlock* constraint = &constraints[workIndex / 32u];

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        // first pairInd0 is particle
        const uint particleSystemId = pxgScGetParticleSystemId(contactInfo.pairInd0);
        PxgParticleSystem* particleSystem = &particlesystems[particleSystemId];
        const uint particleIndex = pxgScGetParticleIndex(contactInfo.pairInd0);

        const float4 deltaP_invMass = particleSystem->mSortedDeltaP[particleIndex];
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            uint* phases = particleSystem->mSortedPhaseArray;
            uint16_t* phaseToMat = particleSystem->mPhaseGroupToMaterialHandle;

            const uint phase = phases[particleIndex];
            const uint group = pxgFcGetGroup(phase);
            const uint mi = uint(phaseToMat[group]);
            const PxsParticleMaterialData psMat = pxgFcGetParticleMaterial(
                particleSystem->mParticleMaterials, mi, particleSystem->mParticleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = constraint->barycentric[threadIndexInWarp];

            const uint clothId = pxgScGetClothId(pairInd1);
            PxgFEMCloth* cloth = &clothes[clothId];
            const uint elementId = pxgFcGetClothElementIndex(pairInd1);
            const uint4 triVertId = cloth->mTriangleVertexIndices[elementId];

            float4 invMasses1;
            const float4 delta1 = pxgFcComputeTriangleContact(cloth->mAccumulatedDeltaPos, triVertId,
                barycentric, invMasses1);

            const float dynamicFriction0 = psMat.friction;

            const uint16_t globalMaterialIndex = cloth->mMaterialIndices[elementId];
            const float dynamicFriction1 = materials[globalMaterialIndex].dynamicFriction;
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = appliedForces[workIndex];

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgFcNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            // KS - clamp the maximum force. Normal force can only be +ve!
            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;
            const float requiredForce = fricDelta * velMultiplier;

            // requiredForce is always positive!
            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaPos = (normal * deltaF - tanDir * deltaFr) * biasCoefficient;

            pxgFcUpdateTrianglePosDelta(invMasses1, barycentric, triVertId, deltaPos, cloth->mDeltaPos);

            appliedForces[workIndex] = appliedForce;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveCPOutputParticleDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveCPOutputParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgParticleSystem* particlesystems, PxgFemOtherContactInfo* contactInfos,
    PxgFEMParticleConstraintBlock* constraints, uint* numContacts, float4* deltaP,
    float2* appliedForces, PxsDeformableSurfaceMaterialData* materials, float biasCoefficient)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];

        PxgFEMParticleConstraintBlock* constraint = &constraints[workIndex / 32u];

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        const uint particleSystemId = pxgScGetParticleSystemId(contactInfo.pairInd0);
        PxgParticleSystem* particleSystem = &particlesystems[particleSystemId];
        const uint particleIndex = pxgScGetParticleIndex(contactInfo.pairInd0);

        const float4 deltaP_invMass = particleSystem->mSortedDeltaP[particleIndex];
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            uint* phases = particleSystem->mSortedPhaseArray;
            uint16_t* phaseToMat = particleSystem->mPhaseGroupToMaterialHandle;

            const uint phase = phases[particleIndex];
            const uint group = pxgFcGetGroup(phase);
            const uint mi = uint(phaseToMat[group]);
            const PxsParticleMaterialData psMat = pxgFcGetParticleMaterial(
                particleSystem->mParticleMaterials, mi, particleSystem->mParticleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = constraint->barycentric[threadIndexInWarp];
            const uint clothId = pxgScGetClothId(pairInd1);
            PxgFEMCloth* cloth = &clothes[clothId];
            const uint elementId = pxgFcGetSoftBodyElementIndex(pairInd1);
            const uint4 triVertId = cloth->mTriangleVertexIndices[elementId];

            float4 invMasses1;
            const float4 delta1 = pxgFcComputeTriangleContact(cloth->mAccumulatedDeltaPos, triVertId,
                barycentric, invMasses1);

            const float dynamicFriction0 = psMat.friction;
            const uint16_t globalMaterialIndex = cloth->mMaterialIndices[elementId];
            const float dynamicFriction1 = materials[globalMaterialIndex].dynamicFriction;
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = appliedForces[workIndex];

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgFcNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            // KS - clamp the maximum force. Normal force can only be +ve!
            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;
            const float requiredForce = fricDelta * velMultiplier;

            // requiredForce is always positive!
            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaV = (normal * (-deltaF) + tanDir * deltaFr) * (invMass0 * biasCoefficient);
            float w = 0.0f;
            if (deltaF != 0.0f || deltaFr != 0.0f)
                w = 1.0f;
            deltaP[workIndex] = float4(deltaV.x, deltaV.y, deltaV.z, w);
            appliedForces[workIndex] = appliedForce;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_queryRigidClothAttachmentReferenceCountLaunch
// Pre-count pass for rigid-cloth attachments. The solve kernel reads
// cloth.mDeltaPos[v].w as the per-vertex refCount, inflates per-vertex invMass
// by it, then writes without touching .w. Finalize divides .xyz by .w,
// cancelling the inflation.

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothAttachmentReferenceCountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        PxgFEMRigidAttachmentConstraint* constraint = &attachments[index];

        const uint clothId = pxgScGetClothId(constraint->elemId[offset]);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint->elemId[offset]);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint->baryOrType[offset]);

        PxgFEMCloth* cloth = &clothes[clothId];
        float4* velGM = cloth->mVelocity_InvMass;

        if (elemIsVertex)
        {
            if (velGM[elemIdx].w != 0.0f)
                pxgAtomicAdd(&cloth->mDeltaPos[elemIdx].w, 1.0f);
        }
        else
        {
            const float4 barycentric = constraint->baryOrType[offset];
            const uint4 triVertIdx = cloth->mTriangleVertexIndices[elemIdx];
            const float v0InvM = velGM[triVertIdx.x].w;
            const float v1InvM = velGM[triVertIdx.y].w;
            const float v2InvM = velGM[triVertIdx.z].w;

            if (barycentric.x > 1e-3f && v0InvM != 0.0f)
                pxgAtomicAdd(&cloth->mDeltaPos[triVertIdx.x].w, 1.0f);
            if (barycentric.y > 1e-3f && v1InvM != 0.0f)
                pxgAtomicAdd(&cloth->mDeltaPos[triVertIdx.y].w, 1.0f);
            if (barycentric.z > 1e-3f && v2InvM != 0.0f)
                pxgAtomicAdd(&cloth->mDeltaPos[triVertIdx.z].w, 1.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveRigidClothAttachmentLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothAttachmentLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float dt,
    float biasCoefficient, float4* rigidDeltaVel)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgVelocityReader velocityReader = pxgFcMakeVelocityReader(prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        PxgFEMRigidAttachmentConstraint* constraint = &attachments[index];

        // Cloth info
        const uint clothId = pxgScGetClothId(constraint->elemId[offset]);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint->elemId[offset]);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint->baryOrType[offset]);

        PxgFEMCloth* cloth = &clothes[clothId];
        float4* clothVelocities = cloth->mVelocity_InvMass;

        float4 clothVel;
        uint4 triVertIdx;
        float3 triInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        // Deformable-side mass-splitting -- refCount per vertex pre-counted by
        // cloth_queryRigidClothAttachmentReferenceCountLaunch (shared .w with
        // the contact pre-count). Compute the deformable denominator both ways:
        // attachPointInvMass (what the prep used) and attachPointInvMassSplit
        // (refCount-weighted, what we want at solve).
        float4* deltaPosBuf = cloth->mDeltaPos;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 v = clothVelocities[elemIdx];
            const float refCount_v = deltaPosBuf[elemIdx].w;
            const float invM_split = v.w * refCount_v;
            clothVel = float4(v.x, v.y, v.z, invM_split);
            attachPointInvMass = v.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint->baryOrType[offset];
            triVertIdx = cloth->mTriangleVertexIndices[elemIdx];
            const float4 v0 = clothVelocities[triVertIdx.x];
            const float4 v1 = clothVelocities[triVertIdx.y];
            const float4 v2 = clothVelocities[triVertIdx.z];
            clothVel = v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z;
            triInvMass.x = v0.w * deltaPosBuf[triVertIdx.x].w;
            triInvMass.y = v1.w * deltaPosBuf[triVertIdx.y].w;
            triInvMass.z = v2.w * deltaPosBuf[triVertIdx.z].w;
            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            attachPointInvMass = bx2 * v0.w + by2 * v1.w + bz2 * v2.w;
            attachPointInvMassSplit = bx2 * triInvMass.x + by2 * triInvMass.y + bz2 * triInvMass.z;
        }

        const PxgVec3 linVel1 = pxgVec3(clothVel.x, clothVel.y, clothVel.z);

        // Rigid body info
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(constraint->rigidId[offset]);
        if (pxgNodeIndexIsStaticBody(rigidId) && clothVel.w == 0.0f)
            continue;

        PxgVelocityPackPGS vel0;
        pxgFcReadVelocitiesPGS(velocityReader, rigidId, vel0);

        // Compute impulses
        const float4 velMultiplierXYZ_invMassW = constraint->velMultiplierXYZ_invMassW[offset];
        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const uint rigidBodyReferenceCount = constraint->rigidBodyReferenceCount[offset];
        const PxgVec3 deltaImpulse = pxgFcCalculateAttachmentDeltaImpulsePGS(
            constraint->raXn0_biasW[offset], constraint->raXn1_biasW[offset],
            constraint->raXn2_biasW[offset], velMultiplierXYZ_invMassW, vel0, linVel1,
            attachPointInvMass, attachPointInvMassSplit, rigidBodyReferenceCount, 1.0f / dt,
            biasCoefficient, deltaLinVel, deltaAngVel);

        // Update rigid body. Mass-splitting: pre-multiply by rigidRefCount so
        // accumulateRigidDeltas' sum-then-average recovers the correct total
        // impulse. Pairs with the denominator scaling in the helper.
        if (!pxgNodeIndexIsStaticBody(rigidId))
        {
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            else
            {
                const float refN = float(rigidBodyReferenceCount);
                rigidDeltaVel[workIndex] = float4(deltaLinVel.x * refN, deltaLinVel.y * refN,
                    deltaLinVel.z * refN, 1.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(deltaAngVel.x * refN,
                    deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f);
            }
        }

        // Update cloth. refCount-inflated write; finalize undoes the inflation
        // via /.w. Does NOT bump .w (the pre-count owns that channel).
        if (!pxgFcIsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (clothVel.w > 0.0f)
                    pxgFcAtomicAddVec3Only(&cloth->mDeltaPos[elemIdx], deltaPos * clothVel.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * triInvMass.x, barycentric.y * triInvMass.y,
                    barycentric.z * triInvMass.z, 0.0f);
                pxgFcUpdateTriPositionDeltaNoCount(cloth->mDeltaPos, triVertIdx, deltaPos, bw);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveRigidClothAttachmentTGSLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothAttachmentTGSLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float dt,
    float biasCoefficient, float4* rigidDeltaVel)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgVelocityReader velocityReader = pxgFcMakeVelocityReader(prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        PxgFEMRigidAttachmentConstraint* constraint = &attachments[index];

        // Cloth info
        const uint clothId = pxgScGetClothId(constraint->elemId[offset]);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint->elemId[offset]);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint->baryOrType[offset]);

        PxgFEMCloth* cloth = &clothes[clothId];
        float4* clothAccumDeltas = cloth->mAccumulatedDeltaPos;

        float4 clothAccumDelta;
        uint4 triVertIdx;
        float3 triInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        // Deformable-side mass-splitting -- see the PGS variant above.
        float4* deltaPosBuf = cloth->mDeltaPos;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 d = clothAccumDeltas[elemIdx];
            const float refCount_v = deltaPosBuf[elemIdx].w;
            const float invM_split = d.w * refCount_v;
            clothAccumDelta = float4(d.x, d.y, d.z, invM_split);
            attachPointInvMass = d.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint->baryOrType[offset];
            triVertIdx = cloth->mTriangleVertexIndices[elemIdx];
            const float4 d0 = clothAccumDeltas[triVertIdx.x];
            const float4 d1 = clothAccumDeltas[triVertIdx.y];
            const float4 d2 = clothAccumDeltas[triVertIdx.z];
            clothAccumDelta = d0 * barycentric.x + d1 * barycentric.y + d2 * barycentric.z;

            triInvMass.x = d0.w * deltaPosBuf[triVertIdx.x].w;
            triInvMass.y = d1.w * deltaPosBuf[triVertIdx.y].w;
            triInvMass.z = d2.w * deltaPosBuf[triVertIdx.z].w;

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            attachPointInvMass = bx2 * d0.w + by2 * d1.w + bz2 * d2.w;
            attachPointInvMassSplit = bx2 * triInvMass.x + by2 * triInvMass.y + bz2 * triInvMass.z;
        }
        const PxgVec3 linDelta1 = pxgVec3(clothAccumDelta.x, clothAccumDelta.y, clothAccumDelta.z);

        // Rigid body info
        const PxgNodeIndex rigidId = pxgFcBitCastNodeIndex(constraint->rigidId[offset]);
        if (pxgNodeIndexIsStaticBody(rigidId) && clothAccumDelta.w == 0.0f)
            continue;

        PxgVelocityPackTGS vel0;
        pxgFcReadVelocitiesTGS(velocityReader, rigidId, vel0);

        // Compute impulses
        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgFcCalculateAttachmentDeltaImpulseTGS(offset, constraint, vel0,
            linDelta1, attachPointInvMass, attachPointInvMassSplit, dt, biasCoefficient, false,
            deltaLinVel, deltaAngVel);

        // Update rigid body. Mass-splitting: pre-multiply by rigidRefCount.
        if (!pxgNodeIndexIsStaticBody(rigidId))
        {
            const float4 velMultiplierXYZ_invMassW = constraint->velMultiplierXYZ_invMassW[offset];
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            else
            {
                const float refN = float(constraint->rigidBodyReferenceCount[offset]);
                rigidDeltaVel[workIndex] = float4(deltaLinVel.x * refN, deltaLinVel.y * refN,
                    deltaLinVel.z * refN, 1.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(deltaAngVel.x * refN,
                    deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f);
            }
        }

        // Update cloth. refCount-inflated write; finalize undoes the inflation
        // via /.w. Does NOT bump .w (the pre-count owns that channel).
        if (!pxgFcIsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (clothAccumDelta.w > 0.0f)
                    pxgFcAtomicAddVec3Only(&cloth->mDeltaPos[elemIdx], deltaPos * clothAccumDelta.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * triInvMass.x, barycentric.y * triInvMass.y,
                    barycentric.z * triInvMass.z, 0.0f);
                pxgFcUpdateTriPositionDeltaNoCount(cloth->mDeltaPos, triVertIdx, deltaPos, bw);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// FEMClothExternalSolve.cu: cloth_solveOutputAttachmentClothClothDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveOutputAttachmentClothClothDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMCloth* clothes, PxgFEMFEMAttachmentConstraint* attachments, uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;
        PxgFEMFEMAttachmentConstraint* constraint = &attachments[index];

        // cloth0
        const uint64_t elemId0 = constraint->elemId0[offset];
        const uint clothId0 = pxgScGetClothId(uint(elemId0));
        const uint elementId0 = pxgFcGetClothElementIndex(uint(elemId0));

        PxgFEMCloth* cloth0 = &clothes[clothId0];
        const float4 barycentric0 = constraint->barycentric0[offset];
        float4* clothPos0 = cloth0->mPosition_InvMass;

        const uint4 triInd0 = cloth0->mTriangleVertexIndices[elementId0];
        const float4 p00 = clothPos0[triInd0.x];
        const float4 p01 = clothPos0[triInd0.y];
        const float4 p02 = clothPos0[triInd0.z];

        const float4 pos0 = p00 * barycentric0.x + p01 * barycentric0.y + p02 * barycentric0.z;

        // cloth1
        const uint64_t elemId1 = constraint->elemId1[offset];
        const uint clothId1 = uint(elemId1 >> 20ull);
        const uint elementId1 = uint(0x000fffffull) & uint(elemId1);

        PxgFEMCloth* cloth1 = &clothes[clothId1];
        const float4 barycentric1 = constraint->barycentric1[offset];
        float4* clothPos1 = cloth1->mPosition_InvMass;

        const uint4 triInd1 = cloth1->mTriangleVertexIndices[elementId1];
        const float4 p10 = clothPos1[triInd1.x];
        const float4 p11 = clothPos1[triInd1.y];
        const float4 p12 = clothPos1[triInd1.z];

        const float4 pos1 = p10 * barycentric1.x + p11 * barycentric1.y + p12 * barycentric1.z;

        float4* accumClothDeltaV0 = cloth0->mDeltaPos;
        float4* accumClothDeltaV1 = cloth1->mDeltaPos;

        // OMPE-42519: Lagrange-multiplier formulation matching the SB-rigid and
        // cloth-rigid attach kernels. Effective inverse mass is the sum of
        // bary^T * M_inv * bary on each side; full position correction (no PBD
        // under-relaxation).
        const float4 b0w = float4(barycentric0.x * p00.w, barycentric0.y * p01.w,
            barycentric0.z * p02.w, 0.0f);
        const float4 b1w = float4(barycentric1.x * p10.w, barycentric1.y * p11.w,
            barycentric1.z * p12.w, 0.0f);

        const float wTot0 = b0w.x * barycentric0.x + b0w.y * barycentric0.y + b0w.z * barycentric0.z;
        const float wTot1 = b1w.x * barycentric1.x + b1w.y * barycentric1.y + b1w.z * barycentric1.z;
        const float wTot = wTot0 + wTot1;

        if (wTot <= 0.0f)
            continue;

        const float4 relPos1 = pos1 - pos0;
        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);
        const PxgVec3 delta = error * (1.0f / wTot);

        // updateTriPositionDelta gates writes on bary*invMass > 0.
        pxgFcUpdateTriPositionDelta(accumClothDeltaV0, triInd0, delta, b0w, 1.0f);
        pxgFcUpdateTriPositionDelta(accumClothDeltaV1, triInd1, -delta, b1w, 1.0f);
    }
}
#endif

#endif

#if PXG_WGSL
// PxgFEMCloth (400 B) in host layout: every device pointer is an 8-byte
// tagged value whose low word is the arena byte offset.
struct PxgFEMClothWgsl
{
    uint mTriMeshData;
    uint mVelocity_InvMass;
    uint mPosition_InvMass;
    uint mRestPosition;
    uint mPrevPositionInContactOffset;
    uint mPrevPositionInRestOffset;
    uint mDynamicFrictions;
    uint mMaterialIndices;
    uint mTrianglesWithActiveEdges;
    uint mTriangleVertexIndices;
    uint mOrderedNonSharedTriangleVertexIndices_triIndex;
    uint mOrderedSharedTriangleLambdas;
    uint mOrderedNonSharedTriangleLambdas;
    uint mOrderedNonSharedTriangleRestPoseInv;
    uint mOrderedSharedTrianglePairVertexIndices;
    uint mOrderedNonSharedTrianglePairVertexIndices;
    uint mOrderedSharedRestBendingAngle_flexuralStiffness_damping;
    uint mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping;
    uint mSharedBendingLambdas;
    uint mNonSharedBendingLambdas;
    uint mNonSharedTriPair_hasActiveBending;
    uint mOrderedSharedRestEdge0_edge1;
    uint mOrderedSharedRestEdgeLength_material0_material1;
    uint mPosition_InvMassCP;
    uint mNonSharedTriAccumulatedPartitionsCP;
    uint mSharedTriPairRemapOutputCP;
    uint mNonSharedTriPairRemapOutputCP;
    uint mSharedTriPairAccumulatedCopiesCP;
    uint mNonSharedTriPairAccumulatedCopiesCP;
    uint mSharedTriPairAccumulatedPartitionsCP;
    uint mNonSharedTriPairAccumulatedPartitionsCP;
    uint mDeltaPos;
    uint mAccumulatedDeltaPos;
    uint mAccumulatedDeltaVel;
    uint mPackedNodeBounds;
    uint mRigidConstraints;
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
    uint mActorFlags;
    uint mBodyFlags;
    uint mSurfaceFlags;
    uint mIsActive;
    float mRestDistance;
    float mOriginalContactOffset;
    uint mNbCollisionPairUpdatesPerTimestep;
    uint mNbCollisionSubsteps;
};

PxgFEMClothWgsl pxgArenaLdFEMClothWgsl(uint w)
{
    PxgFEMClothWgsl d;
    d.mTriMeshData = pxgArenaU(w + 0u);
    d.mVelocity_InvMass = pxgArenaU(w + 8u);
    d.mPosition_InvMass = pxgArenaU(w + 16u);
    d.mRestPosition = pxgArenaU(w + 24u);
    d.mPrevPositionInContactOffset = pxgArenaU(w + 32u);
    d.mPrevPositionInRestOffset = pxgArenaU(w + 40u);
    d.mDynamicFrictions = pxgArenaU(w + 48u);
    d.mMaterialIndices = pxgArenaU(w + 56u);
    d.mTrianglesWithActiveEdges = pxgArenaU(w + 64u);
    d.mTriangleVertexIndices = pxgArenaU(w + 72u);
    d.mOrderedNonSharedTriangleVertexIndices_triIndex = pxgArenaU(w + 80u);
    d.mOrderedSharedTriangleLambdas = pxgArenaU(w + 88u);
    d.mOrderedNonSharedTriangleLambdas = pxgArenaU(w + 96u);
    d.mOrderedNonSharedTriangleRestPoseInv = pxgArenaU(w + 104u);
    d.mOrderedSharedTrianglePairVertexIndices = pxgArenaU(w + 112u);
    d.mOrderedNonSharedTrianglePairVertexIndices = pxgArenaU(w + 120u);
    d.mOrderedSharedRestBendingAngle_flexuralStiffness_damping = pxgArenaU(w + 128u);
    d.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping = pxgArenaU(w + 136u);
    d.mSharedBendingLambdas = pxgArenaU(w + 144u);
    d.mNonSharedBendingLambdas = pxgArenaU(w + 152u);
    d.mNonSharedTriPair_hasActiveBending = pxgArenaLdU8(w + 160u);
    d.mOrderedSharedRestEdge0_edge1 = pxgArenaU(w + 168u);
    d.mOrderedSharedRestEdgeLength_material0_material1 = pxgArenaU(w + 176u);
    d.mPosition_InvMassCP = pxgArenaU(w + 184u);
    d.mNonSharedTriAccumulatedPartitionsCP = pxgArenaU(w + 192u);
    d.mSharedTriPairRemapOutputCP = pxgArenaU(w + 200u);
    d.mNonSharedTriPairRemapOutputCP = pxgArenaU(w + 208u);
    d.mSharedTriPairAccumulatedCopiesCP = pxgArenaU(w + 216u);
    d.mNonSharedTriPairAccumulatedCopiesCP = pxgArenaU(w + 224u);
    d.mSharedTriPairAccumulatedPartitionsCP = pxgArenaU(w + 232u);
    d.mNonSharedTriPairAccumulatedPartitionsCP = pxgArenaU(w + 240u);
    d.mDeltaPos = pxgArenaU(w + 248u);
    d.mAccumulatedDeltaPos = pxgArenaU(w + 256u);
    d.mAccumulatedDeltaVel = pxgArenaU(w + 264u);
    d.mPackedNodeBounds = pxgArenaU(w + 272u);
    d.mRigidConstraints = pxgArenaU(w + 280u);
    d.mLinearDamping = pxgArenaF(w + 288u);
    d.mMaxLinearVelocity = pxgArenaF(w + 292u);
    d.mPenBiasClamp = pxgArenaF(w + 296u);
    d.mSettlingThreshold = pxgArenaF(w + 300u);
    d.mSleepThreshold = pxgArenaF(w + 304u);
    d.mSettlingDamping = pxgArenaF(w + 308u);
    d.mSelfCollisionFilterDistance = pxgArenaF(w + 312u);
    d.mNbVerts = pxgArenaU(w + 316u);
    d.mNbTriangles = pxgArenaU(w + 320u);
    d.mNbNonSharedTriangles = pxgArenaU(w + 324u);
    d.mNbTrianglesWithActiveEdges = pxgArenaU(w + 328u);
    d.mNbTrianglePairs = pxgArenaU(w + 332u);
    d.mNbSharedTrianglePairs = pxgArenaU(w + 336u);
    d.mNbNonSharedTrianglePairs = pxgArenaU(w + 340u);
    d.mNbNonSharedTriPartitions = pxgArenaU(w + 344u);
    d.mNbSharedTriPairPartitions = pxgArenaU(w + 348u);
    d.mNbNonSharedTriPairPartitions = pxgArenaU(w + 352u);
    d.mNonSharedTriClusterId = pxgArenaU(w + 356u);
    d.mSharedTriPairClusterId = pxgArenaU(w + 360u);
    d.mNonSharedTriPairClusterId = pxgArenaU(w + 364u);
    d.mElementIndex = pxgArenaU(w + 368u);
    d.mGpuRemapIndex = pxgArenaU(w + 372u);
    d.mActorFlags = pxgArenaLdU8(w + 376u);
    d.mBodyFlags = pxgArenaLdU8(w + 377u);
    d.mSurfaceFlags = pxgArenaLdU16(w + 378u);
    d.mIsActive = pxgArenaU(w + 380u);
    d.mRestDistance = pxgArenaF(w + 384u);
    d.mOriginalContactOffset = pxgArenaF(w + 388u);
    d.mNbCollisionPairUpdatesPerTimestep = pxgArenaU(w + 392u);
    d.mNbCollisionSubsteps = pxgArenaU(w + 396u);
    return d;
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_sleeping(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint femCloths, uint numActiveCloths, uint activeId, float dt, float resetCounter,
    uint wakeCounters, uint stateChangedMask, uint blockDimX, uint gridDimX)
{
    const uint NumWarps = PXG_SC_FEMCLOTH_STEP / 32u;
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const bool active = globalThreadIdx < numActiveCloths;

    bool stateChanged = false;
    if (active)
    {
        const uint id = pxgArenaU(activeId + globalThreadIdx * 4u);
        const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);

        const bool reset = femCloth.mIsActive != 0u;

        float counter = pxgArenaF(wakeCounters + id * 4u);
        const bool wasActive = counter > 0.0f;

        if (reset)
            counter = resetCounter;
        else
            counter = max(0.0f, counter - dt);

        const bool isActive = counter > 0.0f;
        stateChanged = (isActive != wasActive);

        pxgArenaSetF(wakeCounters + id * 4u, counter);
    }

    const uint mask = pxgBallot(stateChanged);

    if ((groupThreadId.x & 31u) == 0u)
        pxgScFemClothSleepMasks[groupThreadId.x / 32u] = mask;

    GroupMemoryBarrierWithGroupSync();

    const uint startIdx = (groupId.x * blockDimX) / 32u;
    if (groupThreadId.x < NumWarps)
        pxgArenaSetU(stateChangedMask + (startIdx + groupThreadId.x) * 4u,
            pxgScFemClothSleepMasks[groupThreadId.x]);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_applyAccumulatedDeltaVelocity(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint femCloths, uint activeId, uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeId + groupId.y * 4u);
    const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);

    const uint velDelta = femCloth.mAccumulatedDeltaVel;
    const uint velocity = femCloth.mVelocity_InvMass;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint nbVertices = femCloth.mNbVerts;

    if (globalThreadIndex < nbVertices)
    {
        const PxgVec3 deltaVel = pxgLoad3(pxgArenaLdFloat4(velDelta + globalThreadIndex * 16u));
        const PxgVec3 vel = pxgLoad3(pxgArenaLdFloat4(velocity + globalThreadIndex * 16u));

        const PxgVec3 sum = vel + deltaVel;

        pxgArenaSetF(velocity + globalThreadIndex * 16u + 0u, sum.x);
        pxgArenaSetF(velocity + globalThreadIndex * 16u + 4u, sum.y);
        pxgArenaSetF(velocity + globalThreadIndex * 16u + 8u, sum.z);
        pxgArenaStFloat4(velDelta + globalThreadIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_finalizeVelocitiesLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint femCloths, uint activeId, float invTotalDt, float dt, uint alwaysRunVelocityAveraging,
    uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeId + groupId.y * 4u);
    const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);

    const uint nbVerts = femCloth.mNbVerts;

    const uint vels = femCloth.mVelocity_InvMass;
    const uint posDelta = femCloth.mAccumulatedDeltaPos;
    const uint positions = femCloth.mPosition_InvMass;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    bool awake = false;

    if (globalThreadIndex < nbVerts)
    {
        const float settleTolerance = femCloth.mSettlingThreshold * dt;
        const float tolerance = femCloth.mSleepThreshold * dt;
        const float sleepDamping = 1.0f - min(1.0f, femCloth.mSettlingDamping * dt);

        const float4 delta = pxgArenaLdFloat4(posDelta + globalThreadIndex * 16u);
        const PxgVec3 tDelta = pxgLoad3(delta);
        const PxgVec3 deltaVel = tDelta * (1.0f / dt);
        const float4 pos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);

        if (pos.w != 0.0f)
        {
            float velocityScaling = 1.0f;

            const float magSq = pxgMagnitudeSquared(tDelta);
            if (magSq < settleTolerance * settleTolerance)
            {
                awake = magSq >= tolerance * tolerance;

                velocityScaling = sleepDamping;
            }
            else
            {
                awake = true;
            }

            if (alwaysRunVelocityAveraging != 0u || velocityScaling != 1.0f)
            {
                const float4 vel = pxgArenaLdFloat4(vels + globalThreadIndex * 16u);
                PxgVec3 tVel = pxgLoad3(vel);

                const float deltaVelMagSqr = pxgMagnitudeSquared(deltaVel);
                const float velMagSqr = pxgMagnitudeSquared(tVel);
                if (alwaysRunVelocityAveraging != 0u && deltaVelMagSqr < pxgMagnitudeSquared(tVel))
                    tVel = tVel * sqrt(deltaVelMagSqr / velMagSqr);

                pxgArenaStFloat4(vels + globalThreadIndex * 16u,
                    float4(velocityScaling * tVel.x, velocityScaling * tVel.y, velocityScaling * tVel.z, vel.w));
            }
        }
    }

    awake = pxgAny(awake);

    if ((groupThreadId.x & 31u) == 0u)
        pxgScFemClothIsAwake[groupThreadId.x / 32u] = uint(awake);

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u)
    {
        bool anyAwake = false;
        for (uint w = 0u; w < 32u; ++w)
        {
            if (pxgScFemClothIsAwake[w] != 0u)
                anyAwake = true;
        }
        if (anyAwake)
            pxgArenaAtomicOr(femCloths + id * 400u + 380u, 1u);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_updateClothContactValidityLaunch(uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint femCloths, uint activeIds, uint adaptiveCollisionPairUpdate,
    uint forceUpdateClothContactPairs, uint updateContactPairs, uint VTContactCount, uint EEContactCount,
    float dt, uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeIds + groupId.y * 4u);
    const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);
    const uint nbVerts = femCloth.mNbVerts;

    const uint curPositions = femCloth.mPosition_InvMass;
    const uint prevPositionsInContactOffset = femCloth.mPrevPositionInContactOffset;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const bool updateAdaptiveCollisionPair =
        adaptiveCollisionPairUpdate != 0u && (pxgArenaLdU8(updateContactPairs) == 1u);

    if (updateAdaptiveCollisionPair && globalThreadIndex == 0u && groupId.y == 0u)
    {
        pxgArenaSetU(VTContactCount, 0u);
        pxgArenaSetU(EEContactCount, 0u);
    }

    if (globalThreadIndex < nbVerts)
    {
        float4 curPos = pxgArenaLdFloat4(curPositions + globalThreadIndex * 16u);
        if (updateAdaptiveCollisionPair)
        {
            curPos.w = 1.0f;
            pxgArenaStFloat4(prevPositionsInContactOffset + globalThreadIndex * 16u, curPos);
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_applyExternalDeltasLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint femClothes, uint activeClothes, float dt, uint blockDimX, uint gridDimX)
{
    const uint clothId = pxgArenaU(activeClothes + groupId.y * 4u);
    const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(femClothes + clothId * 400u);

    const uint curPositions = cloth.mPosition_InvMass;
    const uint velocities = cloth.mVelocity_InvMass;

    const uint accumulatedDeltaPos = cloth.mAccumulatedDeltaPos;
    const uint deltaPos = cloth.mDeltaPos;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = cloth.mNbVerts;

    if (vertIdx < nbVerts)
    {
        float4 delta = pxgArenaLdFloat4(deltaPos + vertIdx * 16u);

        if (delta.w != 0.0f)
        {
            float4 accumDelta = pxgArenaLdFloat4(accumulatedDeltaPos + vertIdx * 16u);

            const float invDt = 1.0f / dt;
            float4 pos = pxgArenaLdFloat4(curPositions + vertIdx * 16u);
            float4 vel = pxgArenaLdFloat4(velocities + vertIdx * 16u);
            const float scale = 1.0f / delta.w;

            delta.x *= scale;
            delta.y *= scale;
            delta.z *= scale;
            delta.w = 0.0f;

            vel += delta * invDt;
            pos += delta;
            accumDelta += delta;

            pxgArenaStFloat4(curPositions + vertIdx * 16u, pos);
            pxgArenaStFloat4(velocities + vertIdx * 16u, vel);
            pxgArenaStFloat4(accumulatedDeltaPos + vertIdx * 16u, accumDelta);

            pxgArenaStFloat4(deltaPos + vertIdx * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
        }
    }
}
#endif

#if PXG_WGSL
void pxgFcAtomicMaxFloatWgsl(uint address, float value)
{
    float old = pxgArenaF(address);
    while (value > old)
    {
        const float prev = asfloat(pxgArenaAtomicCompareExchangeU(address, asuint(old), asuint(value)));
        if (prev == old)
            break;
        old = prev;
    }
}

[shader("compute")]
[numthreads(32, 16, 1)]
void cloth_preIntegrateLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint femCloths, uint activeIds, PxgVec3 gravity, float dt, uint isTGS,
    uint speculativeCCDContactOffset, uint externalForcesEveryTgsIterationEnabled,
    uint adaptiveCollisionPairUpdate, uint updateContactPairs, uint VTContactCounts,
    uint EEContactCounts, uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeIds + groupId.y * 4u);
    const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);

    const uint nbVerts = femCloth.mNbVerts;

    const uint velocities = femCloth.mVelocity_InvMass;
    const uint positions = femCloth.mPosition_InvMass;
    const uint posDelta = femCloth.mAccumulatedDeltaPos;
    const float velocityDamping = femCloth.mLinearDamping;

    const uint threadIdxInWarp = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;
    const uint globalThreadIndex = threadIdxInWarp + PXG_WARP_SIZE * warpIndex +
        blockDimX * 16u * groupId.x;

    if (globalThreadIndex == 0u)
    {
        pxgArenaSetU(femCloths + id * 400u + 380u, 0u);

        if (groupId.y == 0u)
        {
            if (adaptiveCollisionPairUpdate == 0u)
            {
                pxgArenaSetU(VTContactCounts, 0u);
                pxgArenaSetU(EEContactCounts, 0u);
            }

            pxgArenaStU8(updateContactPairs, 1u);
        }
    }

    float maxMagVelSq = 0.0f;
    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);
        const float4 oldVel = pxgArenaLdFloat4(velocities + globalThreadIndex * 16u);

        PxgVec3 vel = pxgVec3(oldVel.x, oldVel.y, oldVel.z);
        if (externalForcesEveryTgsIterationEnabled == 0u && tPos.w != 0.0f)
        {
            if ((femCloth.mActorFlags & PXG_SC_ACTOR_DISABLE_GRAVITY) == 0u)
                vel += gravity * dt;

            const float damping = 1.0f - min(1.0f, velocityDamping * dt);
            vel = vel * damping;
        }

        maxMagVelSq = externalForcesEveryTgsIterationEnabled != 0u ? pxgMagnitudeSquared(vel + gravity * dt)
                                                                   : pxgMagnitudeSquared(vel);

        if (isTGS != 0u)
        {
            pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));
            pxgArenaStFloat4(posDelta + globalThreadIndex * 16u, float4(0.0f, 0.0f, 0.0f, tPos.w));
        }
        else
        {
            const float maxVel = (femCloth.mMaxLinearVelocity == PXG_SC_MAX_REAL)
                ? PXG_SC_MAX_REAL
                : (femCloth.mMaxLinearVelocity < 0.0f) ? (0.8f * femCloth.mRestDistance / dt)
                                                       : femCloth.mMaxLinearVelocity;

            const float velMagSq = pxgMagnitudeSquared(vel);
            vel = (maxVel != PXG_SC_MAX_REAL && maxVel * maxVel < velMagSq)
                ? vel * (maxVel / sqrt(velMagSq))
                : vel;

            const PxgVec3 delta = vel * dt;

            pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));
            pxgArenaStFloat4(posDelta + globalThreadIndex * 16u, float4(delta.x, delta.y, delta.z, tPos.w));

            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);
            const PxgVec3 pos = oldPos + delta;
            pxgArenaStFloat4(positions + globalThreadIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));

            pxgArenaStFloat4(femCloth.mPrevPositionInContactOffset + globalThreadIndex * 16u,
                float4(pos.x, pos.y, pos.z, 1.0f));
        }
    }

    if (warpIndex == 0u && threadIdxInWarp < 16u)
        pxgScFemClothMaxMagnitudeVelSq[threadIdxInWarp] = 0.0f;

    GroupMemoryBarrierWithGroupSync();

    pxgScFemClothMaxMagnitudeVelSq[warpIndex] = pxgWarpReductionMaxWgsl(maxMagVelSq);

    GroupMemoryBarrierWithGroupSync();

    if (warpIndex == 0u && threadIdxInWarp == 0u)
    {
        float maxMagInBlock = 0.0f;
        for (uint w = 0u; w < 16u; ++w)
            maxMagInBlock = max(maxMagInBlock, pxgScFemClothMaxMagnitudeVelSq[w]);

        maxMagInBlock = sqrt(maxMagInBlock) * dt;
        pxgFcAtomicMaxFloatWgsl(speculativeCCDContactOffset + id * 4u, maxMagInBlock);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_averageTrianglePairVertsLaunch(uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint gFEMCloths, uint activeFEMCloths, float invDt, uint isSharedPartition, uint bases, uint bounds, uint motionStride,
    uint blockDimX, uint gridDimX)
{
    const uint femClothId = pxgArenaU(activeFEMCloths + groupId.y * 4u);
    const PxgFEMClothWgsl femCloth = pxgArenaLdFEMClothWgsl(gFEMCloths + femClothId * 400u);

    if (isSharedPartition == 0u && femCloth.mNonSharedTriPair_hasActiveBending == 0u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const uint nbVerts = femCloth.mNbVerts;

    const uint resetMode = motionStride >> 30u;
    const uint stride = motionStride & 0x3fffffffu;
    if (groupThreadIdx < nbVerts)
    {
        const uint positions = femCloth.mPosition_InvMass;
        const uint velocities = femCloth.mVelocity_InvMass;
        const uint accumulatedDeltaPos = femCloth.mAccumulatedDeltaPos;

        const uint triPairPositions = femCloth.mPosition_InvMassCP;
        const uint triPairAccumulatedCopies = isSharedPartition != 0u
            ? femCloth.mSharedTriPairAccumulatedCopiesCP
            : femCloth.mNonSharedTriPairAccumulatedCopiesCP;

        const uint nbTrianglePairs = isSharedPartition != 0u ? femCloth.mNbSharedTrianglePairs
                                                              : femCloth.mNbNonSharedTrianglePairs;

        const uint triPairOffset = nbTrianglePairs * 4u;
        const uint triPairAccumulatedPoses = triPairPositions + triPairOffset * 16u;

        const float4 pos_invMass = pxgArenaLdFloat4(positions + groupThreadIdx * 16u);
        const uint gv = (bounds != 0u) ? (pxgArenaU(bases + femClothId * 4u) + groupThreadIdx) : 0u;

        if (pos_invMass.w != 0.0f && nbTrianglePairs > 0u)
        {
            const uint triPairStartInd = groupThreadIdx == 0u
                ? 0u : pxgArenaU(triPairAccumulatedCopies + (groupThreadIdx - 1u) * 4u);
            const uint triPairEndInd = pxgArenaU(triPairAccumulatedCopies + groupThreadIdx * 4u);
            const uint triPairNbCopies = triPairEndInd - triPairStartInd;

            if (triPairNbCopies > 0u)
            {
                float4 triPairDiff =
                    pxgArenaLdFloat4(triPairAccumulatedPoses + triPairStartInd * 16u) - pos_invMass;

                pxgArenaSetF(triPairAccumulatedPoses + triPairStartInd * 16u + 12u, 0.0f);
                for (uint j = triPairStartInd + 1u; j < triPairEndInd; ++j)
                {
                    triPairDiff += pxgArenaLdFloat4(triPairAccumulatedPoses + j * 16u) - pos_invMass;
                    pxgArenaSetF(triPairAccumulatedPoses + j * 16u + 12u, 0.0f);
                }

                const float triPairScale = 1.0f / float(triPairNbCopies);
                float4 delta = triPairDiff * triPairScale;
                delta.w = 0.0f;
                if (stride == 1u && bounds != 0u)
                {
                    const float limitSq = pxgArenaF(bounds + gv * 4u);
                    const float3 motion = pxgArenaLdFloat4(velocities + groupThreadIdx * 16u).xyz / invDt;
                    const float3 trial = motion + delta.xyz;
                    const float trialSq = dot(trial, trial);
                    if (trialSq > limitSq) delta.xyz = trial * sqrt(limitSq / trialSq) - motion;
                }
                else if (bounds != 0u)
                {
                    const float3 motion = pxgArenaLdFloat4(velocities + groupThreadIdx * 16u).xyz / invDt;
                    const float3 trial = motion + delta.xyz;
                    delta.xyz += pxgFoldMotion(bounds, gv, trial) - trial;
                }

                const float4 pos = pos_invMass + delta;
                const float4 vel = pxgArenaLdFloat4(velocities + groupThreadIdx * 16u) + delta * invDt;
                const float4 accumDelta = pxgArenaLdFloat4(accumulatedDeltaPos + groupThreadIdx * 16u) + delta;

                pxgArenaStFloat4(positions + groupThreadIdx * 16u, pos);
                pxgArenaStFloat4(velocities + groupThreadIdx * 16u, vel);
                pxgArenaStFloat4(accumulatedDeltaPos + groupThreadIdx * 16u, accumDelta);
            }
        }

        if (bounds != 0u && (resetMode == 2u || (resetMode == 1u && femCloth.mNonSharedTriPair_hasActiveBending == 0u)))
        {
            if (stride == 1u)
            {
                pxgArenaSetU(bounds + gv * 4u, 0x7f7fffffu);
            }
            else
            {
                const uint baseAddr = bounds + 24u * gv;
                [unroll]
                for (uint k = 0u; k < 6u; ++k)
                    pxgArenaSetU(baseAddr + 4u * k, 0xffffffffu);
            }
        }
    }
}
#endif

#if PXG_WGSL
// PxsDeformableSurfaceMaterialData (32 B).
struct PxsDeformableSurfaceMaterialDataWgsl
{
    float youngs;
    float poissons;
    float dynamicFriction;
    float thickness;
    float bendingStiffness;
    float elasticityDamping;
    float bendingDamping;
    float padding;
};

PxsDeformableSurfaceMaterialDataWgsl pxgArenaLdDeformableSurfaceMaterialWgsl(uint w)
{
    PxsDeformableSurfaceMaterialDataWgsl d;
    d.youngs = pxgArenaF(w + 0u);
    d.poissons = pxgArenaF(w + 4u);
    d.dynamicFriction = pxgArenaF(w + 8u);
    d.thickness = pxgArenaF(w + 12u);
    d.bendingStiffness = pxgArenaF(w + 16u);
    d.elasticityDamping = pxgArenaF(w + 20u);
    d.bendingDamping = pxgArenaF(w + 24u);
    d.padding = pxgArenaF(w + 28u);
    return d;
}

void pxgFcAtomicAddVec3OnlyWgsl(uint address, PxgVec3 v)
{
    pxgArenaAtomicAddF(address + 0u, v.x);
    pxgArenaAtomicAddF(address + 4u, v.y);
    pxgArenaAtomicAddF(address + 8u, v.z);
}

float pxgFcNormalizeWgsl(inout PxgVec3 v)
{
    const float mag = pxgMagnitude(v);
    if (mag > 0.0f)
        v = v * (1.0f / mag);
    return mag;
}

PxgVec3 pxgScProjectVectorOntoPlaneWgsl(PxgVec3 v, PxgVec3 planeNormal)
{
    return v - (pxgDot(planeNormal, v) / pxgMagnitudeSquared(planeNormal)) * planeNormal;
}

groupshared PxgFEMClothWgsl pxgScInPlaneClothSh;
groupshared uint pxgScInPlaneMat0Idx;
groupshared float pxgScInPlaneMat0Factor;

[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_accumulateInPlaneDampingDeltaVelocity(uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint femCloths, uint activeId, uint clothMaterials, float dt,
    uint blockDimX, uint gridDimX)
{
    if (groupThreadId.x == 0u)
    {
        const uint id = pxgArenaU(activeId + groupId.y * 4u);
        pxgScInPlaneClothSh = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);
        if (pxgScInPlaneClothSh.mNbTriangles > 0u)
        {
            const uint m0 = pxgArenaLdU16(pxgScInPlaneClothSh.mMaterialIndices);
            pxgScInPlaneMat0Idx = m0;
            pxgScInPlaneMat0Factor = clamp(pxgArenaF(clothMaterials + m0 * 32u + 20u) * dt, 0.0f, 1.0f);
        }
        else
        {
            pxgScInPlaneMat0Idx = 0u;
            pxgScInPlaneMat0Factor = 0.0f;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    const PxgFEMClothWgsl femCloth = pxgScInPlaneClothSh;
    const uint velDelta = femCloth.mAccumulatedDeltaVel;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    const uint nbTriangles = femCloth.mNbTriangles;

    if (globalThreadIndex < nbTriangles)
    {
        const uint materialIndex = pxgArenaLdU16(femCloth.mMaterialIndices + globalThreadIndex * 2u);
        float dampingFactor;
        if (materialIndex == pxgScInPlaneMat0Idx)
        {
            dampingFactor = pxgScInPlaneMat0Factor;
        }
        else
        {
            const PxsDeformableSurfaceMaterialDataWgsl material =
                pxgArenaLdDeformableSurfaceMaterialWgsl(clothMaterials + materialIndex * 32u);
            dampingFactor = clamp(material.elasticityDamping * dt, 0.0f, 1.0f);
        }
        if (dampingFactor == 0.0f)
            return;

        const uint4 triangle = pxgArenaLdUint4(femCloth.mTriangleVertexIndices + globalThreadIndex * 16u);

        const float4 pA4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.x * 16u);
        const float4 pB4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.y * 16u);
        const float4 pC4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.z * 16u);
        const float invMassA = pA4.w;
        const float invMassB = pB4.w;
        const float invMassC = pC4.w;
        const PxgVec3 pA = pxgLoad3(pA4);
        const PxgVec3 pB = pxgLoad3(pB4);
        const PxgVec3 pC = pxgLoad3(pC4);

        const PxgVec3 vA = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.x * 16u));
        const PxgVec3 vB = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.y * 16u));
        const PxgVec3 vC = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.z * 16u));

        const PxgVec3 linearVelocity = (vA + vB + vC) * (1.0f / 3.0f);
        const PxgVec3 centroid = (pA + pB + pC) * (1.0f / 3.0f);

        PxgVec3 normal = pxgCross(pB - pA, pC - pA);
        if (pxgFcNormalizeWgsl(normal) < 1e-6f)
            return;

        const PxgVec3 vAProj = pxgScProjectVectorOntoPlaneWgsl(vA - linearVelocity, normal);
        const PxgVec3 vBProj = pxgScProjectVectorOntoPlaneWgsl(vB - linearVelocity, normal);
        const PxgVec3 vCProj = pxgScProjectVectorOntoPlaneWgsl(vC - linearVelocity, normal);

        PxgVec3 rigidVelDirA = pxgCross(normal, pA - centroid);
        PxgVec3 rigidVelDirB = pxgCross(normal, pB - centroid);
        PxgVec3 rigidVelDirC = pxgCross(normal, pC - centroid);

        const float distCenterA = pxgFcNormalizeWgsl(rigidVelDirA);
        const float distCenterB = pxgFcNormalizeWgsl(rigidVelDirB);
        const float distCenterC = pxgFcNormalizeWgsl(rigidVelDirC);

        const float rotVelA = pxgDot(rigidVelDirA, vAProj) / distCenterA;
        const float rotVelB = pxgDot(rigidVelDirB, vBProj) / distCenterB;
        const float rotVelC = pxgDot(rigidVelDirC, vCProj) / distCenterC;

        const float rotVel = (1.0f / 3.0f) * (rotVelA + rotVelB + rotVelC);

        PxgVec3 deltaVelA = rigidVelDirA * (rotVel * distCenterA) - vAProj;
        PxgVec3 deltaVelB = rigidVelDirB * (rotVel * distCenterB) - vBProj;
        PxgVec3 deltaVelC = rigidVelDirC * (rotVel * distCenterC) - vCProj;

        const float weightFactor = 1.0f / (invMassA + invMassB + invMassC);

        const PxgVec3 deltaAvg = (deltaVelA + deltaVelB + deltaVelC) * (1.0f / 3.0f);
        deltaVelA -= deltaAvg;
        deltaVelB -= deltaAvg;
        deltaVelC -= deltaAvg;

        deltaVelA = deltaVelA * (invMassA * weightFactor * dampingFactor);
        deltaVelB = deltaVelB * (invMassB * weightFactor * dampingFactor);
        deltaVelC = deltaVelC * (invMassC * weightFactor * dampingFactor);

        if (invMassA != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.x * 16u, deltaVelA);
        if (invMassB != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.y * 16u, deltaVelB);
        if (invMassC != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.z * 16u, deltaVelC);
    }
}
#endif

#if PXG_WGSL
groupshared PxgFEMClothWgsl pxgScBendingClothSh;

[shader("compute")]
[numthreads(64, 1, 1)]
void cloth_accumulateBendingDampingDeltaVelocity(uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID, uint femCloths, uint activeId, float dt, uint blockDimX, uint gridDimX)
{
    if (groupThreadId.x == 0u)
    {
        const uint id = pxgArenaU(activeId + groupId.y * 4u);
        pxgScBendingClothSh = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);
    }
    GroupMemoryBarrierWithGroupSync();

    const PxgFEMClothWgsl femCloth = pxgScBendingClothSh;

    const uint velDelta = femCloth.mAccumulatedDeltaVel;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    uint4 triangle;
    float bendingDamping;
    float bendingStiffness;
    if (globalThreadIndex < femCloth.mNbTrianglePairs)
    {
        if (globalThreadIndex < femCloth.mNbSharedTrianglePairs)
        {
            const uint sharedTriPairIndex = globalThreadIndex;
            triangle = pxgArenaLdUint4(
                femCloth.mOrderedSharedTrianglePairVertexIndices + sharedTriPairIndex * 16u);
            const float4 bendingCoeffs = pxgArenaLdFloat4(
                femCloth.mOrderedSharedRestBendingAngle_flexuralStiffness_damping + sharedTriPairIndex * 16u);
            bendingDamping = bendingCoeffs.z;
            bendingStiffness = bendingCoeffs.y;
        }
        else
        {
            const uint nonSharedTriPairIndex = globalThreadIndex - femCloth.mNbSharedTrianglePairs;
            triangle = pxgArenaLdUint4(
                femCloth.mOrderedNonSharedTrianglePairVertexIndices + nonSharedTriPairIndex * 16u);
            const float4 bendingCoeffs = pxgArenaLdFloat4(
                femCloth.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping + nonSharedTriPairIndex * 16u);
            bendingDamping = bendingCoeffs.z;
            bendingStiffness = bendingCoeffs.y;
        }

        const float dampingFactor = clamp(bendingDamping * dt, 0.0f, 1.0f);
        if (dampingFactor == 0.0f || bendingStiffness == 0.0f)
            return;

        const PxgVec3 velA = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.z * 16u));
        const PxgVec3 velB = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.w * 16u));
        const PxgVec3 velC = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.x * 16u));
        const PxgVec3 velC2 = pxgLoad3(pxgArenaLdFloat4(femCloth.mVelocity_InvMass + triangle.y * 16u));

        const float4 posA4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.z * 16u);
        const float4 posB4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.w * 16u);
        const float4 posC4 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.x * 16u);
        const float4 posC24 = pxgArenaLdFloat4(femCloth.mPosition_InvMass + triangle.y * 16u);
        const float invMassA = posA4.w;
        const float invMassB = posB4.w;
        const float invMassC = posC4.w;
        const float invMassC2 = posC24.w;
        const PxgVec3 posA = pxgLoad3(posA4);
        const PxgVec3 posB = pxgLoad3(posB4);
        const PxgVec3 posC = pxgLoad3(posC4);
        const PxgVec3 posC2 = pxgLoad3(posC24);

        const PxgVec3 linearVelocity = (velA + velB) * 0.5f;

        const PxgVec3 start = posA;

        PxgVec3 edgeDir = posB - posA;
        if (pxgFcNormalizeWgsl(edgeDir) < 1e-6f)
            return;

        const PxgVec3 relVelTip1 = velC - linearVelocity;
        const PxgVec3 relVelTip2 = velC2 - linearVelocity;

        const PxgVec3 startToTip1 = posC - start;
        const PxgVec3 startToTip2 = posC2 - start;

        PxgVec3 tip1Dir = pxgCross(edgeDir, startToTip1);
        const float distanceToTip1 = pxgFcNormalizeWgsl(tip1Dir);

        PxgVec3 tip2Dir = pxgCross(edgeDir, startToTip2);
        const float distanceToTip2 = pxgFcNormalizeWgsl(tip2Dir);

        const float rotVelTip1 = pxgDot(tip1Dir, relVelTip1) / distanceToTip1;
        const float rotVelTip2 = pxgDot(tip2Dir, relVelTip2) / distanceToTip2;

        const float deltaRotVel = rotVelTip2 - rotVelTip1;

        const float deltaRotVelDamp = deltaRotVel * dampingFactor;

        PxgVec3 deltaVelTip1 = tip1Dir * (deltaRotVelDamp * distanceToTip1);
        PxgVec3 deltaVelTip2 = tip2Dir * (-deltaRotVelDamp * distanceToTip2);
        PxgVec3 deltaVelA = pxgVec3Zero();
        PxgVec3 deltaVelB = pxgVec3Zero();

        const float weightFactor = 1.0f / (invMassA + invMassB + invMassC + invMassC2);

        const PxgVec3 deltaAvg = (deltaVelA + deltaVelB + deltaVelTip1 + deltaVelTip2) * 0.25f;
        deltaVelA -= deltaAvg;
        deltaVelB -= deltaAvg;
        deltaVelTip1 -= deltaAvg;
        deltaVelTip2 -= deltaAvg;

        deltaVelTip1 = deltaVelTip1 * (invMassC * weightFactor);
        deltaVelTip2 = deltaVelTip2 * (invMassC2 * weightFactor);
        deltaVelA = deltaVelA * (invMassA * weightFactor);
        deltaVelB = deltaVelB * (invMassB * weightFactor);

        if (invMassA != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.z * 16u, deltaVelA);
        if (invMassB != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.w * 16u, deltaVelB);
        if (invMassC != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.x * 16u, deltaVelTip1);
        if (invMassC2 != 0.0f)
            pxgFcAtomicAddVec3OnlyWgsl(velDelta + triangle.y * 16u, deltaVelTip2);
    }
}
#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_clothContactPrepareLaunch, arena form.

struct PxgFcFemFemContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint auxInd;
};

PxgFcFemFemContactInfoWgsl pxgFcLdFemFemContactInfoWgsl(uint w)
{
    PxgFcFemFemContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.auxInd = pxgArenaU(w + 12u);
    return d;
}

void pxgFcStFemFemContactInfoWgsl(uint w, PxgFcFemFemContactInfoWgsl d)
{
    pxgArenaSetU(w + 0u, d.pairInd0Lo);
    pxgArenaSetU(w + 4u, d.pairInd0Hi);
    pxgArenaSetU(w + 8u, d.pairInd1);
    pxgArenaSetU(w + 12u, d.auxInd);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_clothContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint contactInfos,
    uint numContacts,
    uint maxContacts,
    uint clothMaterials,
    uint updateContactPairs)
{
    if (pxgArenaLdU8(updateContactPairs) == 0u)
        return;

    const uint tNumContacts = min(pxgArenaU(numContacts), maxContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex == 0u)
            pxgArenaSetU(numContacts, tNumContacts);

        if (workIndex >= tNumContacts)
            return;

        PxgFcFemFemContactInfoWgsl contactInfo =
            pxgFcLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        if ((contactInfo.auxInd & PXG_SC_VALIDITY_FLAG_MASK) != 0u)
            continue;

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(clothes + pxgScGetClothId(pairInd0) * 400u);
        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);

        const uint pairInd1 = contactInfo.pairInd1;
        const PxgFEMClothWgsl cloth1 = pxgArenaLdFEMClothWgsl(clothes + pxgScGetClothId(pairInd1) * 400u);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        const float filterDist = cloth0.mSelfCollisionFilterDistance;
        const float filterDistSq = filterDist * filterDist;

        if ((contactInfo.auxInd & PXG_SC_PAIR_TYPE_FLAG_MASK) != 0u) // Edge-edge collision
        {
            const uint e0_localIndex0 = contactInfo.auxInd & PXG_SC_AUX_IND0_MASK;
            const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;

            const uint4 triVertInd0 = pxgArenaLdUint4(cloth0.mTriangleVertexIndices + elementId0 * 16u);
            uint vertexIndices0[4];
            vertexIndices0[0] = triVertInd0.x;
            vertexIndices0[1] = triVertInd0.y;
            vertexIndices0[2] = triVertInd0.z;
            vertexIndices0[3] = triVertInd0.w;
            const uint e0_v0 = vertexIndices0[e0_localIndex0];
            const uint e0_v1 = vertexIndices0[e0_localIndex1];

            const uint e1_localIndex0 =
                (contactInfo.auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u);
            const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;

            const uint4 triVertInd1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
            uint vertexIndices1[4];
            vertexIndices1[0] = triVertInd1.x;
            vertexIndices1[1] = triVertInd1.y;
            vertexIndices1[2] = triVertInd1.z;
            vertexIndices1[3] = triVertInd1.w;
            const uint e1_v0 = vertexIndices1[e1_localIndex0];
            const uint e1_v1 = vertexIndices1[e1_localIndex1];

            const PxgVec3 r0 = pxgLoad3(pxgArenaLdFloat4(cloth0.mRestPosition + e0_v0 * 16u));
            const PxgVec3 r1 = pxgLoad3(pxgArenaLdFloat4(cloth0.mRestPosition + e0_v1 * 16u));
            const PxgVec3 r2 = pxgLoad3(pxgArenaLdFloat4(cloth1.mRestPosition + e1_v0 * 16u));
            const PxgVec3 r3 = pxgLoad3(pxgArenaLdFloat4(cloth1.mRestPosition + e1_v1 * 16u));

            float s = 0.0f;
            float t = 0.0f;
            float restDistSq = 0.0f;

            pxgFcClosestPtEdgeEdge(r0, r1, r2, r3, s, t, restDistSq);

            if (restDistSq > filterDistSq)
            {
                contactInfo.auxInd |= PXG_SC_VALIDITY_FLAG_MASK;
                pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
            }
        }
        else // Vertex-triangle collision
        {
            const uint4 triVertId1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
            const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

            const PxgVec3 r0 = pxgLoad3(pxgArenaLdFloat4(cloth0.mRestPosition + vertIndices.x * 16u));
            const PxgVec3 r1 = pxgLoad3(pxgArenaLdFloat4(cloth1.mRestPosition + vertIndices.y * 16u));
            const PxgVec3 r2 = pxgLoad3(pxgArenaLdFloat4(cloth1.mRestPosition + vertIndices.z * 16u));
            const PxgVec3 r3 = pxgLoad3(pxgArenaLdFloat4(cloth1.mRestPosition + vertIndices.w * 16u));

            const PxgVec3 r12 = r2 - r1;
            const PxgVec3 r13 = r3 - r1;

            const PxgVec3 closest = pxgClosestPtPointTriangle2(r0, r1, r2, r3, r12, r13);

            const float restDistSq = pxgMagnitudeSquared(r0 - closest);
            if (restDistSq > filterDistSq)
            {
                contactInfo.auxInd |= PXG_SC_VALIDITY_FLAG_MASK;
                pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
            }
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_particleContactPrepareLaunch, arena form.

struct PxgFcFemOtherContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint rigidMatInd;
};

PxgFcFemOtherContactInfoWgsl pxgFcLdFemOtherContactInfoWgsl(uint w)
{
    PxgFcFemOtherContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.rigidMatInd = pxgArenaU(w + 12u);
    return d;
}

// PxgFEMParticleConstraintBlock (1152 B: three 32-entry arrays).
struct PxgFcFEMParticleConstraintBlockWgsl
{
    uint normal_pen; // +0
    uint barycentric; // +512
    uint velMultiplier; // +1024
};

PxgFcFEMParticleConstraintBlockWgsl pxgFcLdFEMParticleConstraintBlockWgsl(uint w)
{
    PxgFcFEMParticleConstraintBlockWgsl d;
    d.normal_pen = w + 0u;
    d.barycentric = w + 512u;
    d.velMultiplier = w + 1024u;
    return d;
}

float4 pxgFcComputeTriangleContactWgsl(uint vels, uint4 triVertId, float4 barycentric,
    out float4 invMass)
{
    const float4 v0 = pxgArenaLdFloat4(vels + triVertId.x * 16u);
    const float4 v1 = pxgArenaLdFloat4(vels + triVertId.y * 16u);
    const float4 v2 = pxgArenaLdFloat4(vels + triVertId.z * 16u);

    invMass = float4(v0.w, v1.w, v2.w, 0.0f);

    return v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_particleContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint particlesystems,
    uint contacts,
    uint normalPens,
    uint barycentrics,
    uint contactInfos,
    uint numContacts,
    uint spConstraints,
    uint softBodyAppliedForces,
    uint particleAppliedForces)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u, 0.0f);
        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u + 4u, 0.0f);
        pxgArenaSetF(particleAppliedForces + workIndex * 8u, 0.0f);
        pxgArenaSetF(particleAppliedForces + workIndex * 8u + 4u, 0.0f);

        const PxgFcFemOtherContactInfoWgsl contactInfo =
            pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgFcFEMParticleConstraintBlockWgsl constraint =
            pxgFcLdFEMParticleConstraintBlockWgsl(spConstraints + (workIndex / 32u) * 1152u);

        const uint tParticleSystemId = contactInfo.pairInd0Hi;
        const uint tParticleIndex = contactInfo.pairInd0Lo;

        const uint pairInd1 = contactInfo.pairInd1;
        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + pxgScGetClothId(pairInd1) * 400u);
        const uint triangleInd = pxgFcGetClothElementIndex(pairInd1);

        const uint4 triVertInd = pxgArenaLdUint4(cloth.mTriangleVertexIndices + triangleInd * 16u);

        const float4 contact = pxgArenaLdFloat4(contacts + workIndex * 16u);
        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);

        const float4 barycentric = pxgArenaLdFloat4(barycentrics + workIndex * 16u);

        float4 delta1_invMass;
        const float4 delta1 = pxgFcComputeTriangleContactWgsl(cloth.mAccumulatedDeltaPos, triVertInd,
            barycentric, delta1_invMass);
        const float invMass1 = delta1.w;

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        const float4 deltaP_invMass = pxgArenaLdFloat4(
            pxgArenaU(particlesystems + tParticleSystemId * 608u + 160u) + tParticleIndex * 16u);

        const float invMass0 = deltaP_invMass.w;

        const PxgVec3 delta = pxgVec3(delta1.x - deltaP_invMass.x, delta1.y - deltaP_invMass.y,
            delta1.z - deltaP_invMass.z);

        const float pen = normal_pen.w + pxgDot(normal, delta) - cloth.mRestDistance;

        const float unitResponse = invMass0 + invMass1;
        const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

        pxgArenaStFloat4(constraint.normal_pen + threadIndexInWarp * 16u,
            float4(normal.x, normal.y, normal.z, pen));
        pxgArenaStFloat4(constraint.barycentric + threadIndexInWarp * 16u, barycentric);
        pxgArenaSetF(constraint.velMultiplier + threadIndexInWarp * 4u, velMultiplier);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// pxgFcCountContact / cloth_queryClothClothContactEECountLaunch, arena form.

void pxgFcCountContactWgsl(float4 coeffs, PxgVec3 xx0, PxgVec3 xx1, PxgVec3 xx2, PxgVec3 xx3,
    inout PxgFcFemFemContactInfoWgsl info, uint cloth0DeltaPos, uint cloth0or1DeltaPos,
    uint cloth1DeltaPos, float restDist0, float restDist1, uint4 vertIndices)
{
    const PxgVec3 disp = xx0 * coeffs.x + xx1 * coeffs.y + xx2 * coeffs.z + xx3 * coeffs.w;
    const float distSq = pxgMagnitudeSquared(disp);
    const float restDist = restDist0 + restDist1;

    if (distSq > restDist * restDist)
    {
        info.auxInd = info.auxInd & ~PXG_SC_CONTACT_FLAG_MASK;
        return;
    }

    const float coeff0 = abs(coeffs.x);
    const float coeff1 = abs(coeffs.y);
    const float coeff2 = abs(coeffs.z);
    const float coeff3 = abs(coeffs.w);

    if (coeff0 > 1e-3f)
        pxgArenaAtomicAddF(cloth0DeltaPos + vertIndices.x * 16u + 12u, coeff0);
    if (coeff1 > 1e-3f)
        pxgArenaAtomicAddF(cloth0or1DeltaPos + vertIndices.y * 16u + 12u, coeff1);
    if (coeff2 > 1e-3f)
        pxgArenaAtomicAddF(cloth1DeltaPos + vertIndices.z * 16u + 12u, coeff2);
    if (coeff3 > 1e-3f)
        pxgArenaAtomicAddF(cloth1DeltaPos + vertIndices.w * 16u + 12u, coeff3);

    info.auxInd = info.auxInd | PXG_SC_CONTACT_FLAG_MASK;
}

struct PxgFcClothContactDataWgsl
{
    uint mPosition_InvMass;
    uint mPrevPositionInContactOffset;
    uint mTriangleVertexIndices;
    uint mDeltaPos;
    float mRestDistance;
};

PxgFcClothContactDataWgsl pxgFcLdClothContactDataWgsl(uint w)
{
    PxgFcClothContactDataWgsl d;
    d.mPosition_InvMass = pxgArenaU(w + 16u);
    d.mPrevPositionInContactOffset = pxgArenaU(w + 32u);
    d.mTriangleVertexIndices = pxgArenaU(w + 72u);
    d.mDeltaPos = pxgArenaU(w + 248u);
    d.mRestDistance = pxgArenaF(w + 384u);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryClothClothContactEECountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint cloths,
    uint contactInfos,
    uint numContacts)
{
    const uint tNumContacts = pxgArenaU(numContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFcFemFemContactInfoWgsl contactInfo =
            pxgFcLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        if ((contactInfo.auxInd & PXG_SC_VALIDITY_FLAG_MASK) == 0u)
        {
            contactInfo.auxInd = contactInfo.auxInd & ~PXG_SC_CONTACT_FLAG_MASK;
            pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
            continue;
        }

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint pairInd1 = contactInfo.pairInd1;

        const uint e0_localIndex0 = contactInfo.auxInd & PXG_SC_AUX_IND0_MASK;
        const uint e1_localIndex0 =
            (contactInfo.auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u);

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        const PxgFcClothContactDataWgsl cloth0 = pxgFcLdClothContactDataWgsl(cloths + clothId0 * 400u);
        const PxgFcClothContactDataWgsl cloth1 =
            (clothId1 == clothId0) ? cloth0 : pxgFcLdClothContactDataWgsl(cloths + clothId1 * 400u);

        uint4 vertIndices;

        const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;
        const uint4 triVertInd0 = pxgArenaLdUint4(cloth0.mTriangleVertexIndices + elementId0 * 16u);
        uint vertexIndices0[4];
        vertexIndices0[0] = triVertInd0.x;
        vertexIndices0[1] = triVertInd0.y;
        vertexIndices0[2] = triVertInd0.z;
        vertexIndices0[3] = triVertInd0.w;

        vertIndices.x = vertexIndices0[e0_localIndex0];
        vertIndices.y = vertexIndices0[e0_localIndex1];

        const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;
        const uint4 triVertInd1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
        uint vertexIndices1[4];
        vertexIndices1[0] = triVertInd1.x;
        vertexIndices1[1] = triVertInd1.y;
        vertexIndices1[2] = triVertInd1.z;
        vertexIndices1[3] = triVertInd1.w;

        vertIndices.z = vertexIndices1[e1_localIndex0];
        vertIndices.w = vertexIndices1[e1_localIndex1];

        const float4 x0 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.x * 16u);
        const float4 x1 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.y * 16u);
        const float4 x2 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.z * 16u);
        const float4 x3 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.w * 16u);

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);

        float s = 0.0f;
        float t = 0.0f;
        float distSq = 0.0f;
        pxgFcClosestPtLineLine(xx0, xx1, xx2, xx3, s, t, distSq);
        const bool isOutside = ((s < PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
            (s > PXG_SC_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD) ||
            (t < PXG_SC_DEFORMABLE_BARYCENTRIC_THRESHOLD) ||
            (t > PXG_SC_DEFORMABLE_ONE_MINUS_BARYCENTRIC_THRESHOLD));

        if (isOutside)
        {
            contactInfo.auxInd = contactInfo.auxInd & ~PXG_SC_CONTACT_FLAG_MASK;
            pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
            continue;
        }

        const float4 weights = float4(1.0f - s, s, -(1.0f - t), -t); // cloth0 - cloth1

        pxgFcCountContactWgsl(weights, xx0, xx1, xx2, xx3, contactInfo, cloth0.mDeltaPos,
            cloth0.mDeltaPos, cloth1.mDeltaPos, cloth0.mRestDistance,
            cloth1.mRestDistance, vertIndices);
        pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_queryClothClothContactVTCountLaunch, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryClothClothContactVTCountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint cloths,
    uint contactInfos,
    uint numContacts)
{
    const uint tNumContacts = pxgArenaU(numContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex =
            i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        PxgFcFemFemContactInfoWgsl contactInfo =
            pxgFcLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        if ((contactInfo.auxInd & PXG_SC_VALIDITY_FLAG_MASK) == 0u)
        {
            contactInfo.auxInd = contactInfo.auxInd & ~PXG_SC_CONTACT_FLAG_MASK;
            pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
            continue;
        }

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        const PxgFcClothContactDataWgsl cloth0 = pxgFcLdClothContactDataWgsl(cloths + clothId0 * 400u);
        const PxgFcClothContactDataWgsl cloth1 =
            (clothId1 == clothId0) ? cloth0 : pxgFcLdClothContactDataWgsl(cloths + clothId1 * 400u);

        const uint4 triVertId1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
        const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

        const float4 x0 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.x * 16u);
        const float4 x1 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.y * 16u);
        const float4 x2 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.z * 16u);
        const float4 x3 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.w * 16u);

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);

        float s = 0.0f;
        float t = 0.0f;
        pxgFcClosestPtPointTriangle(xx0, xx1, xx2, xx3, s, t);
        const float r = 1.0f - s - t;
        const float4 weights = float4(1.0f, -r, -s, -t); // cloth0 - cloth1

        pxgFcCountContactWgsl(weights, xx0, xx1, xx2, xx3, contactInfo, cloth0.mDeltaPos,
            cloth1.mDeltaPos, cloth1.mDeltaPos, cloth0.mRestDistance,
            cloth1.mRestDistance, vertIndices);
        pxgFcStFemFemContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_refitBoundLaunch, arena form.

PxgBV32DataPacked pxgFcLdBV32DataPackedWgsl(uint w)
{
    PxgBV32DataPacked d;
    for (uint i = 0u; i < 32u; ++i)
    {
        const float4 mn = pxgArenaLdFloat4(w + i * 16u + 0u);
        const float4 mx = pxgArenaLdFloat4(w + 512u + i * 16u);
        d.mMin[i] = pxgVec4(mn.x, mn.y, mn.z, mn.w);
        d.mMax[i] = pxgVec4(mx.x, mx.y, mx.z, mx.w);
        d.mData[i] = pxgArenaU(w + 1024u + i * 4u);
    }
    d.mNbNodes = pxgArenaU(w + 1152u);
    d.mDepth = pxgArenaU(w + 1156u);
    d.padding[0] = pxgArenaU(w + 1160u);
    d.padding[1] = pxgArenaU(w + 1164u);
    return d;
}

uint pxgFcBv32IsLeafWgsl(PxgBV32DataPacked n, uint index) { return n.mData[index] & 1u; }
uint pxgFcBv32GetChildOffsetWgsl(PxgBV32DataPacked n, uint index) { return n.mData[index] >> 11u; }
uint pxgFcBv32GetNbReferencedPrimitivesWgsl(PxgBV32DataPacked n, uint index) { return (n.mData[index] >> 1) & 63u; }
uint pxgFcBv32GetPrimitiveStartIndexWgsl(PxgBV32DataPacked n, uint index) { return n.mData[index] >> 7; }

struct PxgFcDepthInfoWgsl
{
    uint offset;
    uint count;
};

PxgFcDepthInfoWgsl pxgFcLdDepthInfoWgsl(uint w)
{
    PxgFcDepthInfoWgsl d;
    d.offset = pxgArenaU(w + 0u);
    d.count = pxgArenaU(w + 4u);
    return d;
}

void pxgFcStBounds3Wgsl(uint w, PxgVec3 mn, PxgVec3 mx)
{
    pxgArenaSetF(w + 0u, mn.x);
    pxgArenaSetF(w + 4u, mn.y);
    pxgArenaSetF(w + 8u, mn.z);
    pxgArenaSetF(w + 12u, mx.x);
    pxgArenaSetF(w + 16u, mx.y);
    pxgArenaSetF(w + 20u, mx.z);
}

static const uint PXG_FC_REFIT_WARPS = 16u;
groupshared uint pxgFcRefitLeafCount[PXG_FC_REFIT_WARPS];
groupshared uint pxgFcRefitMaxLeaves;

[shader("compute")]
[numthreads(512, 1, 1)]
void cloth_refitBoundLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gFemClothes,
    uint activeFemCloths,
    uint nbActiveFemCloths,
    uint contactDists,
    uint speculativeCCDContactOffset,
    uint boundArray,
    uint elemIndex,
    float nbCollisionPairUpdatesPerTimestep,
    uint updateContactPairs)
{
    if (pxgWgUniformB(pxgArenaLdU8(updateContactPairs) != 1u))
        return;

    const uint idx = groupThreadId.x & 31u;
    const uint warpIdx = groupThreadId.x >> 5u;

    const uint femClothId = pxgArenaU(activeFemCloths + groupId.x * 4u);

    const PxgFEMClothWgsl gFemCloth = pxgArenaLdFEMClothWgsl(gFemClothes + femClothId * 400u);

    uint triMeshGeomPtr = gFemCloth.mTriMeshData;

    const uint4 nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes = pxgArenaLdUint4(triMeshGeomPtr);
    triMeshGeomPtr = triMeshGeomPtr + 16u;

    const uint maxDepth = pxgWgUniform(nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes.z);

    const uint sPackedNodeBounds = gFemCloth.mPackedNodeBounds;

    const uint nbBv32PackedNodes = nbVerts_nbTriangle_maxDepth_nbBv32TreeNodes.w;

    const uint bv32PackedNodes = triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + 1168u * nbBv32PackedNodes;

    const uint bv32DepthInfo = triMeshGeomPtr;
    triMeshGeomPtr = triMeshGeomPtr + 8u * maxDepth;

    const uint remapPackedNodeIndex = triMeshGeomPtr;

    for (uint i = maxDepth; i > 0u; --i)
    {
        const PxgFcDepthInfoWgsl info = pxgFcLdDepthInfoWgsl(bv32DepthInfo + (i - 1u) * 8u);

        const uint depthOffset = info.offset;
        const uint count = pxgWgUniform(info.count);
        const uint numIter = pxgWgUniform((count + PXG_FC_REFIT_WARPS - 1u) / PXG_FC_REFIT_WARPS);

        for (uint it = 0u; it < numIter; ++it)
        {
            const uint j = it * PXG_FC_REFIT_WARPS + warpIdx;
            const bool warpHasNode = (j < count);
            uint nodeIndex = 0u;
            uint nodeOff = 0u;
            uint nbChildren = 0u;
            uint laneData = 0u;
            if (warpHasNode)
            {
                nodeIndex = pxgArenaU(remapPackedNodeIndex + (j + depthOffset) * 4u);
                nodeOff = bv32PackedNodes + nodeIndex * 1168u;
                nbChildren = pxgArenaU(nodeOff + 1152u);
                laneData = (idx < nbChildren) ? pxgArenaU(nodeOff + 1024u + idx * 4u) : 0u;
            }

            const bool isLeaf = warpHasNode && (idx < nbChildren) && ((laneData & 1u) != 0u);
            const uint kInit = pxgBallot(isLeaf);
            if (idx == 0u)
                pxgFcRefitLeafCount[warpIdx] = countbits(kInit);
            GroupMemoryBarrierWithGroupSync();

            if (warpIdx == 0u && idx == 0u)
            {
                uint ml = 0u;
                for (uint w = 0u; w < PXG_FC_REFIT_WARPS; ++w)
                    ml = max(ml, pxgFcRefitLeafCount[w]);
                pxgFcRefitMaxLeaves = ml;
            }
            GroupMemoryBarrierWithGroupSync();

            uint k = kInit;
            const uint maxLeaves = pxgWgUniform(pxgFcRefitMaxLeaves);

            PxgVec3 minV = pxgVec3(PXG_SC_MAX_REAL, PXG_SC_MAX_REAL, PXG_SC_MAX_REAL);
            PxgVec3 maxV = pxgVec3(-PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL);

            for (uint step = 0u; step < maxLeaves; ++step)
            {
                const bool hasLeaf = (k != 0u);
                uint indexInWarp = 0u;
                PxgVec3 tMin = pxgVec3(PXG_SC_MAX_REAL, PXG_SC_MAX_REAL, PXG_SC_MAX_REAL);
                PxgVec3 tMax = pxgVec3(-PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL, -PXG_SC_MAX_REAL);

                if (hasLeaf)
                {
                    indexInWarp = firstbitlow(k);
                    k = pxgClearLowestSetBit(k);

                    const uint childData = pxgArenaU(nodeOff + 1024u + indexInWarp * 4u);
                    const uint nbPrimitives = (childData >> 1u) & 63u;
                    const uint startIndex = childData >> 7u;
                    const uint primitiveIndex = idx + startIndex;

                    if (idx < nbPrimitives)
                    {
                        const uint4 primitiveIdx =
                            pxgArenaLdUint4(gFemCloth.mTriangleVertexIndices + primitiveIndex * 16u);

                        const PxgVec3 worldV0 =
                            pxgLoad3(pxgArenaLdFloat4(gFemCloth.mPosition_InvMass + primitiveIdx.x * 16u));
                        const PxgVec3 worldV1 =
                            pxgLoad3(pxgArenaLdFloat4(gFemCloth.mPosition_InvMass + primitiveIdx.y * 16u));
                        const PxgVec3 worldV2 =
                            pxgLoad3(pxgArenaLdFloat4(gFemCloth.mPosition_InvMass + primitiveIdx.z * 16u));

                        tMin.x = min(worldV0.x, min(worldV1.x, worldV2.x));
                        tMin.y = min(worldV0.y, min(worldV1.y, worldV2.y));
                        tMin.z = min(worldV0.z, min(worldV1.z, worldV2.z));

                        tMax.x = max(worldV0.x, max(worldV1.x, worldV2.x));
                        tMax.y = max(worldV0.y, max(worldV1.y, worldV2.y));
                        tMax.z = max(worldV0.z, max(worldV1.z, worldV2.z));
                    }
                }

                const float lMinX = pxgWarpReductionMinWgsl(tMin.x);
                const float lMinY = pxgWarpReductionMinWgsl(tMin.y);
                const float lMinZ = pxgWarpReductionMinWgsl(tMin.z);
                const float lMaxX = pxgWarpReductionMaxWgsl(tMax.x);
                const float lMaxY = pxgWarpReductionMaxWgsl(tMax.y);
                const float lMaxZ = pxgWarpReductionMaxWgsl(tMax.z);
                if (hasLeaf && idx == indexInWarp)
                {
                    minV = pxgVec3(lMinX, lMinY, lMinZ);
                    maxV = pxgVec3(lMaxX, lMaxY, lMaxZ);
                }
            }

            if (warpHasNode && idx < nbChildren && (laneData & 1u) == 0u)
            {
                const uint childOffset = laneData >> 11u;

                minV = pxgArenaLdVec3(sPackedNodeBounds + childOffset * 24u + 0u);
                maxV = pxgArenaLdVec3(sPackedNodeBounds + childOffset * 24u + 12u);
            }

            if (warpHasNode && idx < nbChildren)
            {
                pxgArenaSetF(nodeOff + idx * 16u + 0u, minV.x);
                pxgArenaSetF(nodeOff + idx * 16u + 4u, minV.y);
                pxgArenaSetF(nodeOff + idx * 16u + 8u, minV.z);
                pxgArenaSetF(nodeOff + idx * 16u + 12u, 0.0f);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 0u, maxV.x);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 4u, maxV.y);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 8u, maxV.z);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 12u, 0.0f);
            }

            const bool validChild = warpHasNode && (idx < nbChildren);
            const float nMinX = pxgWarpReductionMinWgsl(validChild ? minV.x : PXG_SC_MAX_REAL);
            const float nMinY = pxgWarpReductionMinWgsl(validChild ? minV.y : PXG_SC_MAX_REAL);
            const float nMinZ = pxgWarpReductionMinWgsl(validChild ? minV.z : PXG_SC_MAX_REAL);
            const float nMaxX = pxgWarpReductionMaxWgsl(validChild ? maxV.x : -PXG_SC_MAX_REAL);
            const float nMaxY = pxgWarpReductionMaxWgsl(validChild ? maxV.y : -PXG_SC_MAX_REAL);
            const float nMaxZ = pxgWarpReductionMaxWgsl(validChild ? maxV.z : -PXG_SC_MAX_REAL);
            if (warpHasNode && idx == 0u)
                pxgFcStBounds3Wgsl(sPackedNodeBounds + nodeIndex * 24u,
                    pxgVec3(nMinX, nMinY, nMinZ), pxgVec3(nMaxX, nMaxY, nMaxZ));
        }

        pxgStorageGroupBarrier();
    }

    {
        const uint index = pxgArenaU(elemIndex + femClothId * 4u);

        const float contactDist = gFemCloth.mOriginalContactOffset +
            pxgArenaF(speculativeCCDContactOffset + femClothId * 4u);
        const float broadPhaseExpansion = max(nbCollisionPairUpdatesPerTimestep, 1.0f) * contactDist;
        if (warpIdx == 0u && idx == 0u)
        {
            const PxgVec3 srcBMin = pxgArenaLdVec3(sPackedNodeBounds + 0u);
            const PxgVec3 srcBMax = pxgArenaLdVec3(sPackedNodeBounds + 12u);
            pxgFcStBounds3Wgsl(boundArray + index * 24u,
                srcBMin - pxgVec3(broadPhaseExpansion, broadPhaseExpansion, broadPhaseExpansion),
                srcBMax + pxgVec3(broadPhaseExpansion, broadPhaseExpansion, broadPhaseExpansion));
        }
    }
}
#endif



#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_solveCPOutputClothDeltaVLaunch / cloth_solveCPOutputParticleDeltaVLaunch,
// arena form.

void pxgFcAtomicAddVec3WWgsl(uint address, PxgVec3 v, float w)
{
    pxgArenaAtomicAddF(address + 0u, v.x);
    pxgArenaAtomicAddF(address + 4u, v.y);
    pxgArenaAtomicAddF(address + 8u, v.z);
    pxgArenaAtomicAddF(address + 12u, w);
}

void pxgFcUpdateTrianglePosDeltaWgsl(
    float4 invMasses, float4 barycentric, uint4 vertInds, PxgVec3 deltaPos, uint outputDeltaPoses)
{
    if (invMasses.x > 0.0f && abs(barycentric.x) > 1e-6f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPoses + vertInds.x * 16u, deltaPos * (invMasses.x * barycentric.x), 1.0f);

    if (invMasses.y > 0.0f && abs(barycentric.y) > 1e-6f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPoses + vertInds.y * 16u, deltaPos * (invMasses.y * barycentric.y), 1.0f);

    if (invMasses.z > 0.0f && abs(barycentric.z) > 1e-6f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPoses + vertInds.z * 16u, deltaPos * (invMasses.z * barycentric.z), 1.0f);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveCPOutputClothDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint particlesystems,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint appliedForces,
    uint materials,
    float biasCoefficient)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFcFemOtherContactInfoWgsl contactInfo =
            pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgFcFEMParticleConstraintBlockWgsl constraint =
            pxgFcLdFEMParticleConstraintBlockWgsl(constraints + (workIndex / 32u) * 1152u);

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const uint particleSystemId = contactInfo.pairInd0Hi;
        const uint psBase = particlesystems + particleSystemId * 608u;
        const uint particleIndex = contactInfo.pairInd0Lo;

        const float4 deltaP_invMass = pxgArenaLdFloat4(pxgArenaU(psBase + 160u) + particleIndex * 16u);
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            const uint phases = pxgArenaU(psBase + 40u);
            const uint phaseToMat = pxgArenaU(psBase + 600u);

            const uint phase = pxgArenaU(phases + particleIndex * 4u);
            const uint group = pxgFcGetGroup(phase);
            const uint mi = uint(pxgArenaLdU16(phaseToMat + group * 2u));
            const uint particleMaterials = pxgArenaU(psBase + 80u);
            const uint particleMaterialStride = pxgArenaU(psBase + 592u);
            const float dynamicFriction0 = pxgArenaF(particleMaterials + mi * particleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = pxgArenaLdFloat4(constraint.barycentric + threadIndexInWarp * 16u);

            const uint clothId = pxgScGetClothId(pairInd1);
            const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);
            const uint elementId = pxgFcGetClothElementIndex(pairInd1);
            const uint4 triVertId = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elementId * 16u);

            float4 invMasses1;
            const float4 delta1 = pxgFcComputeTriangleContactWgsl(
                cloth.mAccumulatedDeltaPos, triVertId, barycentric, invMasses1);

            const uint16_t globalMaterialIndex = pxgArenaLdU16(cloth.mMaterialIndices + elementId * 2u);
            const float dynamicFriction1 = pxgArenaF(materials + uint(globalMaterialIndex) * 32u + 8u);
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgFcNormalizeWgsl(tanDir);

            const float error = normal_pen.w + normalDelta;

            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;
            const float requiredForce = fricDelta * velMultiplier;

            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaPos = (normal * deltaF - tanDir * deltaFr) * biasCoefficient;

            pxgFcUpdateTrianglePosDeltaWgsl(invMasses1, barycentric, triVertId, deltaPos, cloth.mDeltaPos);

            pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveCPOutputParticleDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint particlesystems,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint deltaP,
    uint appliedForces,
    uint materials,
    float biasCoefficient)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFcFemOtherContactInfoWgsl contactInfo =
            pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgFcFEMParticleConstraintBlockWgsl constraint =
            pxgFcLdFEMParticleConstraintBlockWgsl(constraints + (workIndex / 32u) * 1152u);

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const uint particleSystemId = contactInfo.pairInd0Hi;
        const uint psBase = particlesystems + particleSystemId * 608u;
        const uint particleIndex = contactInfo.pairInd0Lo;

        const float4 deltaP_invMass = pxgArenaLdFloat4(pxgArenaU(psBase + 160u) + particleIndex * 16u);
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            const uint phases = pxgArenaU(psBase + 40u);
            const uint phaseToMat = pxgArenaU(psBase + 600u);

            const uint phase = pxgArenaU(phases + particleIndex * 4u);
            const uint group = pxgFcGetGroup(phase);
            const uint mi = uint(pxgArenaLdU16(phaseToMat + group * 2u));
            const uint particleMaterials = pxgArenaU(psBase + 80u);
            const uint particleMaterialStride = pxgArenaU(psBase + 592u);
            const float dynamicFriction0 = pxgArenaF(particleMaterials + mi * particleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = pxgArenaLdFloat4(constraint.barycentric + threadIndexInWarp * 16u);
            const uint clothId = pxgScGetClothId(pairInd1);
            const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);
            const uint elementId = pxgFcGetSoftBodyElementIndex(pairInd1);
            const uint4 triVertId = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elementId * 16u);

            float4 invMasses1;
            const float4 delta1 = pxgFcComputeTriangleContactWgsl(
                cloth.mAccumulatedDeltaPos, triVertId, barycentric, invMasses1);

            const uint16_t globalMaterialIndex = pxgArenaLdU16(cloth.mMaterialIndices + elementId * 2u);
            const float dynamicFriction1 = pxgArenaF(materials + uint(globalMaterialIndex) * 32u + 8u);
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgFcNormalizeWgsl(tanDir);

            const float error = normal_pen.w + normalDelta;

            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;
            const float requiredForce = fricDelta * velMultiplier;

            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaV = (normal * (-deltaF) + tanDir * deltaFr) * (invMass0 * biasCoefficient);
            float w = 0.0f;
            if (deltaF != 0.0f || deltaFr != 0.0f)
                w = 1.0f;
            pxgArenaStFloat4(deltaP + workIndex * 16u, float4(deltaV.x, deltaV.y, deltaV.z, w));
            pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// Cloth rigid-cloth contact family, arena form.
//
// PxgVelocityReader / FEMCollision / PxgFemRigidConstraintBlock carry device
// pointers; the WGSL path keeps 32-bit arena byte offsets.

struct PxgFcVelocityReaderWgsl
{
    uint solverBodyIndices;
    uint artiLinkVelocities;
    uint maxLinks;
    uint nbArticulations;
    uint artiOffset;
    uint numSolverBodies;
    uint solverBodyDeltaVel;
    uint initialVel;
};

bool pxgFcNodeIndexIsStaticBodyWgsl(PxgNodeIndexWgsl n) { return pxgNodeIndexIndexWgsl(n) == 0xffffffffu; }

PxgNodeIndexWgsl pxgFcBitCastNodeIndexWgsl(uint lo, uint hi)
{
    PxgNodeIndexWgsl n;
    n.lo = lo;
    n.hi = hi;
    return n;
}

PxgFcVelocityReaderWgsl pxgFcMakeVelocityReaderWgsl(
    uint preDesc, uint solverCoreDesc, uint artiCoreDesc, uint sharedDesc, uint numSolverBodies)
{
    PxgFcVelocityReaderWgsl reader;
    reader.solverBodyIndices = pxgArenaU(preDesc + 272u);
    reader.artiLinkVelocities = pxgArenaU(solverCoreDesc + 40u);
    reader.maxLinks = pxgArenaU(artiCoreDesc + 248u);
    reader.nbArticulations = pxgArenaU(artiCoreDesc + 44u);
    reader.artiOffset = reader.maxLinks * reader.nbArticulations;
    reader.solverBodyDeltaVel = pxgArenaU(sharedDesc + 160u) + pxgArenaU(solverCoreDesc + 276u) * 16u;
    reader.initialVel = pxgArenaU(solverCoreDesc + 0u);
    reader.numSolverBodies = numSolverBodies;
    return reader;
}

uint pxgFcReadVelocitiesPGSWgsl(PxgFcVelocityReaderWgsl reader, PxgNodeIndexWgsl rigidId,
    out PxgVelocityPackPGS result)
{
    const uint solverBodyIdx = pxgFcNodeIndexIsStaticBodyWgsl(rigidId)
        ? 0u
        : pxgArenaU(reader.solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

    if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * reader.maxLinks;
        const uint vels = reader.artiLinkVelocities + index * 16u;
        const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);

        result.linVel = pxgLoad3(pxgArenaLdFloat4(vels + linkID * 16u));
        result.angVel = pxgLoad3(pxgArenaLdFloat4(vels + (linkID + reader.artiOffset) * 16u));
    }
    else
    {
        result.linVel = pxgLoad3(pxgArenaLdFloat4(reader.initialVel + solverBodyIdx * 16u)) +
            pxgLoad3(pxgArenaLdFloat4(reader.solverBodyDeltaVel + solverBodyIdx * 16u));
        result.angVel = pxgLoad3(pxgArenaLdFloat4(reader.initialVel + (solverBodyIdx + reader.numSolverBodies) * 16u)) +
            pxgLoad3(pxgArenaLdFloat4(reader.solverBodyDeltaVel + (solverBodyIdx + reader.numSolverBodies) * 16u));
    }
    return solverBodyIdx;
}

uint pxgFcReadVelocitiesTGSWgsl(PxgFcVelocityReaderWgsl reader, PxgNodeIndexWgsl rigidId,
    out PxgVelocityPackTGS result)
{
    const uint solverBodyIdx = pxgFcNodeIndexIsStaticBodyWgsl(rigidId)
        ? 0u
        : pxgArenaU(reader.solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

    if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * reader.maxLinks;
        const uint vels = reader.artiLinkVelocities + index * 16u;
        const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);

        const float4 linearVelocity = pxgArenaLdFloat4(vels + linkID * 16u);
        const float4 angularVelocity = pxgArenaLdFloat4(vels + (linkID + reader.artiOffset) * 16u);
        const float4 linDelta = pxgArenaLdFloat4(vels + (linkID + reader.artiOffset + reader.artiOffset) * 16u);
        const float4 angDelta =
            pxgArenaLdFloat4(vels + (linkID + reader.artiOffset + reader.artiOffset + reader.artiOffset) * 16u);

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = pxgArenaLdFloat4(reader.solverBodyDeltaVel + solverBodyIdx * 16u);
        const float4 vel1 = pxgArenaLdFloat4(reader.solverBodyDeltaVel + (solverBodyIdx + reader.numSolverBodies) * 16u);
        const float4 vel2 =
            pxgArenaLdFloat4(reader.solverBodyDeltaVel + (solverBodyIdx + reader.numSolverBodies + reader.numSolverBodies) * 16u);

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
    return solverBodyIdx;
}

// All contacts in a workgroup use the same scene descriptors. Only populated
// groups need the velocity arrays, including those used by articulation links.
groupshared PxgFcVelocityReaderWgsl sRigidClothReader;
groupshared uint sRigidClothContacts;
void pxgFcLoadRigidClothBatch(uint lane, uint group, uint blockSize, uint gridSize,
    uint numContacts, uint preDesc, uint solverDesc, uint artiDesc, uint sharedDesc)
{
    if (lane == 0u)
    {
        const uint count = pxgArenaU(numContacts);
        sRigidClothContacts = count;
        const uint blocks = (count + blockSize - 1u) / blockSize;
        const uint iterations = (blocks + gridSize - 1u) / gridSize;
        if (group * iterations < blocks)
            sRigidClothReader = pxgFcMakeVelocityReaderWgsl(preDesc, solverDesc, artiDesc, sharedDesc,
                pxgArenaU(solverDesc + 268u));
    }
    GroupMemoryBarrierWithGroupSync();
}

int pxgFcFemCollisionGlobalRigidBodyIdWgsl(PxgFcVelocityReaderWgsl reader, PxgNodeIndexWgsl rigidId)
{
    if (pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
        return -1;
    const uint solverBodyIdx = pxgArenaU(reader.solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);
    return (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
        ? int(reader.numSolverBodies + solverBodyIdx * reader.maxLinks + pxgNodeIndexArticulationLinkIdWgsl(rigidId))
        : int(solverBodyIdx);
}

void pxgFcFemCollisionReadRigidBodyWgsl(inout FEMCollision c, PxgNodeIndexWgsl rigidId, int globalRigidBodyId,
    float rigidInvMass, uint rigidBodyReferenceCounts, uint rigidMaterial)
{
    c.rigidBodyReferenceCount = 1u;

    if (rigidBodyReferenceCounts != 0u && globalRigidBodyId != -1 && rigidInvMass != 0.0f)
        c.rigidBodyReferenceCount = pxgArenaU(rigidBodyReferenceCounts + uint(globalRigidBodyId) * 4u);

    if (rigidMaterial != 0u)
    {
        c.rigidBodyFriction = pxgArenaF(rigidMaterial + 0u);
        c.frictionCombineMode = int(pxgArenaLdU8(rigidMaterial + 18u));
    }
    else
    {
        c.rigidBodyFriction = 0.0f;
        c.frictionCombineMode = PXG_SC_COMBINE_MAX;
    }
}

PxgVec3 pxgFcFemCollisionReadClothWgsl(inout FEMCollision c, uint cloth, uint elementId, float4 bc,
    uint materials, bool countReferenceOnly)
{
    if (elementId == PXG_SC_MAX_NB_DEFORMABLE_SURFACE_TRI)
    {
        c.deformableVertexInvMasses = pxgVec3Zero();
        return c.deformableVertexInvMasses;
    }

    const uint clothPosDeltas = pxgArenaU(cloth + 256u);
    float4 clothDelta;

    if (bc.w == 0.0f)
    {
        const uint4 triVertId = pxgArenaLdUint4(pxgArenaU(cloth + 72u) + elementId * 16u);
        const float4 pd0 = pxgArenaLdFloat4(clothPosDeltas + triVertId.x * 16u);
        const float4 pd1 = pxgArenaLdFloat4(clothPosDeltas + triVertId.y * 16u);
        const float4 pd2 = pxgArenaLdFloat4(clothPosDeltas + triVertId.z * 16u);

        clothDelta = pd0 * bc.x + pd1 * bc.y + pd2 * bc.z;
        c.deformableVertexInvMasses = pxgVec3(pd0.w, pd1.w, pd2.w);

        if (!countReferenceOnly)
        {
            const uint16_t globalMaterialIndex = pxgArenaLdU16(pxgArenaU(cloth + 56u) + elementId * 2u);
            c.deformableFriction = materials != 0u ? pxgArenaF(materials + uint(globalMaterialIndex) * 32u + 8u) : 0.0f;

            PxgVec3 deformableVertexReferenceCount;
            deformableVertexReferenceCount.x = pxgArenaF(pxgArenaU(cloth + 248u) + triVertId.x * 16u + 12u);
            deformableVertexReferenceCount.y = pxgArenaF(pxgArenaU(cloth + 248u) + triVertId.y * 16u + 12u);
            deformableVertexReferenceCount.z = pxgArenaF(pxgArenaU(cloth + 248u) + triVertId.z * 16u + 12u);

            c.deformableVertexInvMasses = pxgMul(c.deformableVertexInvMasses, deformableVertexReferenceCount);
        }
    }
    else
    {
        clothDelta = pxgArenaLdFloat4(clothPosDeltas + elementId * 16u);
        c.deformableVertexInvMasses = pxgVec3(clothDelta.w, 0.0f, 0.0f);

        if (!countReferenceOnly)
        {
            c.deformableFriction = materials != 0u ? pxgArenaF(pxgArenaU(cloth + 48u) + elementId * 4u) : 0.0f;

            const float deformableVertexReferenceCount = pxgArenaF(pxgArenaU(cloth + 248u) + elementId * 16u + 12u);

            c.deformableVertexInvMasses.x *= deformableVertexReferenceCount;
        }
    }

    c.deformableLinDelta = pxgVec3(clothDelta.x, clothDelta.y, clothDelta.z);

    return c.deformableVertexInvMasses;
}

void pxgFcFemCollisionWriteClothWgsl(
    FEMCollision c, uint cloth, uint elementId, float4 bc, PxgVec3 deltaPos)
{
    if (pxgFcIsZero(deltaPos))
        return;
    const uint deltaBuffer = pxgArenaU(cloth + 248u);
    if (bc.w == 0.0f)
    {
        float bcPtr[4];
        bcPtr[0] = bc.x;
        bcPtr[1] = bc.y;
        bcPtr[2] = bc.z;
        bcPtr[3] = bc.w;
        const uint4 triVertInds = pxgArenaLdUint4(pxgArenaU(cloth + 72u) + elementId * 16u);
        uint triVertices[4];
        triVertices[0] = triVertInds.x;
        triVertices[1] = triVertInds.y;
        triVertices[2] = triVertInds.z;
        triVertices[3] = triVertInds.w;

        for (uint it = 0u; it < 3u; ++it)
        {
            if (pxgGet(c.deformableVertexInvMasses, it) > 0.0f)
            {
                const PxgVec3 dP = deltaPos * (pxgGet(c.deformableVertexInvMasses, it) * bcPtr[it]);
                pxgArenaAtomicAddF(deltaBuffer + triVertices[it] * 16u + 0u, dP.x);
                pxgArenaAtomicAddF(deltaBuffer + triVertices[it] * 16u + 4u, dP.y);
                pxgArenaAtomicAddF(deltaBuffer + triVertices[it] * 16u + 8u, dP.z);
            }
        }
    }
    else
    {
        if (c.deformableVertexInvMasses.x > 0.0f)
        {
            const PxgVec3 dP = deltaPos * c.deformableVertexInvMasses.x;
            pxgArenaAtomicAddF(deltaBuffer + elementId * 16u + 0u, dP.x);
            pxgArenaAtomicAddF(deltaBuffer + elementId * 16u + 4u, dP.y);
            pxgArenaAtomicAddF(deltaBuffer + elementId * 16u + 8u, dP.z);
        }
    }
}

bool pxgFcFemCollisionInitializeWgsl(inout FEMCollision c, float4 fricTan0_invMass0, uint constraint,
    float appliedForceRef, PxgNodeIndexWgsl rigidId, PxgFcVelocityReaderWgsl velocityReader, float dt, PxgVec3 bc,
    bool wasActive, bool checkOnlyActivity, uint threadIndexInWarp)
{
    c.accumulatedDeltaLambdaN = appliedForceRef;

    const float threshold = 1.0e-14f;
    const float invDt = 1.0f / dt;

    const uint lane = threadIndexInWarp * 16u;
    const float4 raXn_resp = pxgArenaLdFloat4(constraint + lane + 0u);
    const float4 normal_biasW = pxgArenaLdFloat4(constraint + lane + 1536u);
    const float maxPenBias = pxgArenaF(constraint + threadIndexInWarp * 4u + 3072u);

    c.normal = pxgVec3(normal_biasW.x, normal_biasW.y, normal_biasW.z);
    const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
    const PxgVec3 fric1 = pxgCross(c.normal, fric0);

    const float initPen = normal_biasW.w;

    c.raXn = pxgVec3(raXn_resp.x, raXn_resp.y, raXn_resp.z);

    float CN;
    float normalVel;
    PxgVec3 relLinDelta;
    PxgVec3 angDelta = pxgVec3Zero();
    PxgVec3 linVel;
    PxgVec3 angVel;

    if (c.isTGS)
    {
        PxgVelocityPackTGS rigidStateVec;
        pxgFcReadVelocitiesTGSWgsl(velocityReader, rigidId, rigidStateVec);

        linVel = rigidStateVec.linVel;
        angVel = rigidStateVec.angVel;

        normalVel = pxgDot(linVel, c.normal) + pxgDot(angVel, c.raXn);
        relLinDelta = rigidStateVec.linDelta - c.deformableLinDelta;
        angDelta = rigidStateVec.angDelta;

        const float error = (initPen + pxgDot(relLinDelta, c.normal) + pxgDot(angDelta, c.raXn)) * invDt;

        const float errorBiased = max(maxPenBias, error);

        CN = errorBiased + normalVel;
    }
    else
    {
        PxgVelocityPackPGS rigidStateVec;
        pxgFcReadVelocitiesPGSWgsl(velocityReader, rigidId, rigidStateVec);

        linVel = rigidStateVec.linVel;
        angVel = rigidStateVec.angVel;

        normalVel = pxgDot(linVel, c.normal) + pxgDot(angVel, c.raXn);
        relLinDelta = -c.deformableLinDelta;

        const float error = (initPen + pxgDot(relLinDelta, c.normal)) * invDt;

        const float errorBiased = max(maxPenBias, error);

        CN = errorBiased + normalVel;
    }

    const bool isActive = wasActive || CN < 0.0f;
    c.deltaLambdaN = 0.0f;

    if (checkOnlyActivity)
        return isActive;

    if (!isActive)
        return false;

    const float deformableInvMass_massSplitting = pxgDot(pxgMul(bc, bc), c.deformableVertexInvMasses);

    const float rigidRefCount = float(c.rigidBodyReferenceCount);
    const float unitResponse = rigidRefCount * raXn_resp.w + deformableInvMass_massSplitting;
    const float invDenom = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

    c.deltaLambdaN = max(-CN * invDenom, -c.accumulatedDeltaLambdaN);
    c.accumulatedDeltaLambdaN += c.deltaLambdaN;

    const float4 raXnF0_resp = pxgArenaLdFloat4(constraint + lane + 512u);
    const float4 raXnF1_resp = pxgArenaLdFloat4(constraint + lane + 1024u);
    const PxgVec3 raXnF0 = pxgVec3(raXnF0_resp.x, raXnF0_resp.y, raXnF0_resp.z);
    const PxgVec3 raXnF1 = pxgVec3(raXnF1_resp.x, raXnF1_resp.y, raXnF1_resp.z);

    const float tanVel0 = pxgDot(linVel, fric0) + pxgDot(angVel, raXnF0);
    const float tanVel1 = pxgDot(linVel, fric1) + pxgDot(angVel, raXnF1);

    const float CT0 = (pxgDot(fric0, relLinDelta) + pxgDot(angDelta, raXnF0)) * invDt + tanVel0;
    const float CT1 = (pxgDot(fric1, relLinDelta) + pxgDot(angDelta, raXnF1)) * invDt + tanVel1;
    const PxgVec3 relTanDelta = fric0 * CT0 + fric1 * CT1;
    const float tanMagSq = pxgMagnitudeSquared(relTanDelta);

    if (tanMagSq > threshold)
    {
        const float CT = sqrt(tanMagSq);
        const float invTanMag = 1.0f / CT;
        c.tangent = relTanDelta * invTanMag;

        const float frac0 = pxgDot(c.tangent, fric0);
        const float frac1 = pxgDot(c.tangent, fric1);
        c.raXt = raXnF0 * frac0 + raXnF1 * frac1;

        const float unitResponseT0 = rigidRefCount * raXnF0_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom0 = (unitResponseT0 > 0.0f) ? (1.0f / unitResponseT0) : 0.0f;

        const float unitResponseT1 = rigidRefCount * raXnF1_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom1 = (unitResponseT1 > 0.0f) ? (1.0f / unitResponseT1) : 0.0f;

        const float deltaLambdaT0 = CT0 * invTanDenom0;
        const float deltaLambdaT1 = CT1 * invTanDenom1;

        c.deltaLambdaT = sqrt(deltaLambdaT0 * deltaLambdaT0 + deltaLambdaT1 * deltaLambdaT1);
        c.deltaLambdaT = -min(c.deltaLambdaT, pxgFcFemCollisionCombinedFriction(c) * abs(c.deltaLambdaN));
    }

    return true;
}

float pxgFcFemCollisionComputeRigidChangeWgsl(inout FEMCollision c, out PxgVec3 deltaLinVel0,
    out PxgVec3 deltaAngVel0, PxgNodeIndexWgsl rigidId, float rigidInvMass)
{
    const float rigidRefCount = float(c.rigidBodyReferenceCount);

    deltaAngVel0 = (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
        ? c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT
        : (c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT) * rigidRefCount;

    deltaLinVel0 = (c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * rigidInvMass * rigidRefCount;

    return c.accumulatedDeltaLambdaN;
}

float pxgFcFemCollisionComputeFEMChangeWgsl(FEMCollision c, out PxgVec3 deltaPos, float dt)
{
    deltaPos = -(c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * dt;
    return c.accumulatedDeltaLambdaN;
}

void pxgFcFemCollisionWriteRigidBodyWgsl(
    PxgVec3 deltaLinVel0, PxgVec3 deltaAngVel0, uint rigidDeltaVel, uint workIndex0, uint workIndex1, float count)
{
    pxgArenaStFloat4(rigidDeltaVel + workIndex0 * 16u, float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count));
    pxgArenaStFloat4(rigidDeltaVel + workIndex1 * 16u, float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f));
}

bool pxgFcFemOtherIsInCollisionWgsl(PxgFcFemOtherContactInfoWgsl info)
{
    return (info.rigidMatInd & PXG_SC_OTHER_COLLISION_FLAG_MASK) != 0u;
}

void pxgFcFemOtherMarkInCollisionWgsl(inout PxgFcFemOtherContactInfoWgsl info, bool inContact)
{
    if (inContact)
        info.rigidMatInd |= PXG_SC_OTHER_COLLISION_FLAG_MASK;
    else
        info.rigidMatInd &= ~PXG_SC_OTHER_COLLISION_FLAG_MASK;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothContactReferenceCountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femClothes,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    uint appliedForces,
    uint rigidBodyReferenceCounts)
{
    const bool isTGS = false;

    pxgFcLoadRigidClothBatch(groupThreadId.x, groupId.x, blockDimX, gridDimX,
        numContacts, prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc);
    const uint tNumContacts = sRigidClothContacts;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = idx & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFcFemOtherContactInfoWgsl contactInfo = pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint constraint = constraints + (workIndex / 32u) * 3200u;
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
        const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);

        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        if (elementId < PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            const bool checkOnlyActivity = true;
            bool isActive = false;

            const uint cloth = femClothes + clothId * 400u;

            FEMCollision femCollision = pxgFcMakeFEMCollision();
            femCollision.isTGS = isTGS;

            const int globalRigidBodyId = pxgFcFemCollisionGlobalRigidBodyIdWgsl(sRigidClothReader, rigidId);

            const PxgVec3 bcVec = (bc.w == 0.0f) ? pxgVec3(bc.x, bc.y, bc.z) : pxgVec3(1.0f, 0.0f, 0.0f);
            const PxgVec3 deformableInvMasses =
                pxgFcFemCollisionReadClothWgsl(femCollision, cloth, elementId, bc, 0u, checkOnlyActivity);

            const bool wasActive = pxgFcFemOtherIsInCollisionWgsl(contactInfo);
            const bool ogc = (pxgArenaLdU16(cloth + 378u) & 4u) != 0u;
            const float appliedForce = pxgArenaF(appliedForces + workIndex * 4u);
            isActive = ogc ? (appliedForce > 0.0f) : wasActive;
            if (!isActive)
                isActive = pxgFcFemCollisionInitializeWgsl(femCollision, fricTan0_invMass0, constraint,
                    appliedForce, rigidId, sRigidClothReader, dt, bcVec, false, checkOnlyActivity, threadIndexInWarp);
            if (isActive != wasActive)
            {
                pxgFcFemOtherMarkInCollisionWgsl(contactInfo, isActive);
                pxgArenaSetU(contactInfos + workIndex * 16u + 12u, contactInfo.rigidMatInd);
            }

            if (isActive)
            {
                if (bc.w == 0.0f)
                {
                    const uint4 triVertId = pxgArenaLdUint4(pxgArenaU(cloth + 72u) + elementId * 16u);
                    if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.x * 16u + 12u, 1.0f);
                    if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.y * 16u + 12u, 1.0f);
                    if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.z * 16u + 12u, 1.0f);
                }
                else
                {
                    if (deformableInvMasses.x != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + elementId * 16u + 12u, 1.0f);
                }

                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                    pxgArenaAtomicAddU(rigidBodyReferenceCounts + uint(globalRigidBodyId) * 4u, 1u);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothContactReferenceCountTGSLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femClothes,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    uint appliedForces,
    uint rigidBodyReferenceCounts)
{
    const bool isTGS = true;

    pxgFcLoadRigidClothBatch(groupThreadId.x, groupId.x, blockDimX, gridDimX,
        numContacts, prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc);
    const uint tNumContacts = sRigidClothContacts;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = idx & 31u;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFcFemOtherContactInfoWgsl contactInfo = pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint constraint = constraints + (workIndex / 32u) * 3200u;
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
        const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);

        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        if (elementId < PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            const bool checkOnlyActivity = true;
            bool isActive = false;

            const uint cloth = femClothes + clothId * 400u;

            FEMCollision femCollision = pxgFcMakeFEMCollision();
            femCollision.isTGS = isTGS;

            const int globalRigidBodyId = pxgFcFemCollisionGlobalRigidBodyIdWgsl(sRigidClothReader, rigidId);

            const PxgVec3 bcVec = (bc.w == 0.0f) ? pxgVec3(bc.x, bc.y, bc.z) : pxgVec3(1.0f, 0.0f, 0.0f);
            const PxgVec3 deformableInvMasses =
                pxgFcFemCollisionReadClothWgsl(femCollision, cloth, elementId, bc, 0u, checkOnlyActivity);

            const bool wasActive = pxgFcFemOtherIsInCollisionWgsl(contactInfo);
            const bool ogc = (pxgArenaLdU16(cloth + 378u) & 4u) != 0u;
            const float appliedForce = pxgArenaF(appliedForces + workIndex * 4u);
            isActive = ogc ? (appliedForce > 0.0f) : wasActive;
            if (!isActive)
                isActive = pxgFcFemCollisionInitializeWgsl(femCollision, fricTan0_invMass0, constraint,
                    appliedForce, rigidId, sRigidClothReader, dt, bcVec, false, checkOnlyActivity, threadIndexInWarp);
            if (isActive != wasActive)
            {
                pxgFcFemOtherMarkInCollisionWgsl(contactInfo, isActive);
                pxgArenaSetU(contactInfos + workIndex * 16u + 12u, contactInfo.rigidMatInd);
            }

            if (isActive)
            {
                if (bc.w == 0.0f)
                {
                    const uint4 triVertId = pxgArenaLdUint4(pxgArenaU(cloth + 72u) + elementId * 16u);
                    if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.x * 16u + 12u, 1.0f);
                    if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.y * 16u + 12u, 1.0f);
                    if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + triVertId.z * 16u + 12u, 1.0f);
                }
                else
                {
                    if (deformableInvMasses.x != 0.0f)
                        pxgArenaAtomicAddF(pxgArenaU(cloth + 248u) + elementId * 16u + 12u, 1.0f);
                }

                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                    pxgArenaAtomicAddU(rigidBodyReferenceCounts + uint(globalRigidBodyId) * 4u, 1u);
            }
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_rigidContactPrepareLaunch / cloth_rigidAttachmentPrepareLaunch /
// cloth_queryRigidClothAttachmentReferenceCountLaunch, arena form.

float4 pxgFcComputeBarycentricPosWgsl(uint4 triangleIdx, uint position_invmass, float4 barycentric)
{
    const float4 a = pxgArenaLdFloat4(position_invmass + triangleIdx.x * 16u);
    const float4 b = pxgArenaLdFloat4(position_invmass + triangleIdx.y * 16u);
    const float4 c = pxgArenaLdFloat4(position_invmass + triangleIdx.z * 16u);

    return a * barycentric.x + b * barycentric.y + c * barycentric.z;
}

struct PxgFcFEMRigidAttachmentWgsl
{
    uint index0Lo;
    uint index0Hi;
    uint index1Lo;
    uint index1Hi;
    uint index2;
    PxgVec3 localPose0;
    uint rigidBodyReferenceCount;
    float4 baryOrType1;
};

PxgFcFEMRigidAttachmentWgsl pxgFcLdFEMRigidAttachmentWgsl(uint w)
{
    PxgFcFEMRigidAttachmentWgsl d;
    d.index0Lo = pxgArenaU(w + 0u);
    d.index0Hi = pxgArenaU(w + 4u);
    d.index1Lo = pxgArenaU(w + 8u);
    d.index1Hi = pxgArenaU(w + 12u);
    d.index2 = pxgArenaU(w + 16u);
    d.localPose0 = pxgArenaLdVec3(w + 32u);
    d.rigidBodyReferenceCount = pxgArenaU(w + 44u);
    d.baryOrType1 = pxgArenaLdFloat4(w + 48u);
    return d;
}

struct PxgFcFEMRigidAttachmentConstraintLaneWgsl
{
    float4 baryOrType;
    float4 raXn0_biasW;
    float4 raXn1_biasW;
    float4 raXn2_biasW;
    float4 velMultiplierXYZ_invMassW;
    uint elemId;
    uint rigidIdLo;
    uint rigidIdHi;
    uint rigidBodyReferenceCount;
};

PxgFcFEMRigidAttachmentConstraintLaneWgsl pxgFcLdFEMRigidAttachmentConstraintLaneWgsl(uint w, uint offset)
{
    PxgFcFEMRigidAttachmentConstraintLaneWgsl d;
    const uint off16 = offset * 16u;
    const uint off4 = offset * 4u;
    const uint off8 = offset * 8u;
    d.baryOrType = pxgArenaLdFloat4(w + off16 + 0u);
    d.raXn0_biasW = pxgArenaLdFloat4(w + 512u + off16);
    d.raXn1_biasW = pxgArenaLdFloat4(w + 1024u + off16);
    d.raXn2_biasW = pxgArenaLdFloat4(w + 1536u + off16);
    d.velMultiplierXYZ_invMassW = pxgArenaLdFloat4(w + 2048u + off16);
    d.elemId = pxgArenaU(w + 2560u + off4);
    d.rigidIdLo = pxgArenaU(w + 2688u + off8);
    d.rigidIdHi = pxgArenaU(w + 2692u + off8);
    d.rigidBodyReferenceCount = pxgArenaU(w + 2944u + off4);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_rigidContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femClothes,
    uint contacts_restW,
    uint normalPens,
    uint barycentrics,
    uint contactInfos,
    uint numContacts,
    uint primitiveConstraints,
    uint preDesc,
    uint prepareDesc,
    uint rigidLambdaNs,
    float invDt,
    uint sharedDesc,
    uint isTGS)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint solverBodyIndices = pxgArenaU(preDesc + 272u);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(rigidLambdaNs + workIndex * 4u, 0.0f);

        const PxgFcFemOtherContactInfoWgsl contactInfo = pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const uint constraint = primitiveConstraints + (workIndex / 32u) * 3200u;

        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);

        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId = pxgScGetClothId(pairInd1);
        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(femClothes + clothId * 400u);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        if (elementId == 0xfffffu)
            continue;

        const uint accumDelta_invMass = cloth.mAccumulatedDeltaPos;

        const float4 contact_restW = pxgArenaLdFloat4(contacts_restW + workIndex * 16u);
        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);

        const PxgVec3 p = pxgVec3(contact_restW.x, contact_restW.y, contact_restW.z);

        const float4 barycentric = pxgArenaLdFloat4(barycentrics + workIndex * 16u);

        float4 deltaP;
        if (barycentric.w == 0.0f)
        {
            const uint4 vertexIndices = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elementId * 16u);
            deltaP = pxgFcComputeBarycentricPosWgsl(vertexIndices, accumDelta_invMass, barycentric);
        }
        else
        {
            deltaP = pxgArenaLdFloat4(accumDelta_invMass + elementId * 16u);
        }

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);
        const float pen = normal_pen.w - contact_restW.w;

        const PxgVec3 delta = pxgVec3(deltaP.x, deltaP.y, deltaP.z);

        pxgScPrepareFEMContactsWgsl(constraint, normal, sharedDesc, p, pen, delta, rigidId, barycentric, prepareDesc,
            solverBodyIndices, cloth.mPenBiasClamp, invDt, isTGS != 0u, groupThreadId.x);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_rigidAttachmentPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint rigidAttachments,
    uint activeRigidAttachments,
    uint rigidAttachmentIds,
    uint numRigidAttachments,
    uint attachmentConstraints,
    uint preDesc,
    uint prepareDesc,
    uint sharedDesc,
    uint rigidDeltaVel)
{
    const uint bodyFrames = pxgArenaU(prepareDesc + 168u);

    const uint solverBodyIndices = pxgArenaU(preDesc + 272u);
    const uint solverBodyData = pxgArenaU(prepareDesc + 64u);
    const uint solverDataTxIPool = pxgArenaU(prepareDesc + 72u);

    const uint bodySims = pxgArenaU(sharedDesc + 32u);

    const uint nbBlocksRequired = (numRigidAttachments + blockDimX - 1u) / blockDimX;

    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numRigidAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentId = pxgArenaU(activeRigidAttachments + workIndex * 4u);

        const PxgFcFEMRigidAttachmentWgsl attachment = pxgFcLdFEMRigidAttachmentWgsl(rigidAttachments + attachmentId * 64u);
        const uint constraint = attachmentConstraints + index * 3072u;

        const uint elemId = attachment.index1Lo;
        const uint clothId = pxgScGetClothId(elemId);
        const uint elemIdx = pxgFcGetClothElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(attachment.baryOrType1);

        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);

        const uint pos_invMass = cloth.mPosition_InvMass;

        float4 attachmentPose;
        float invMass1;
        if (elemIsVertex)
        {
            attachmentPose = pxgArenaLdFloat4(pos_invMass + elemIdx * 16u);
            invMass1 = attachmentPose.w;
        }
        else
        {
            const float4 barycentric = attachment.baryOrType1;
            const uint4 triVertInd = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elemIdx * 16u);
            const float4 pos_iMass0 = pxgArenaLdFloat4(pos_invMass + triVertInd.x * 16u);
            const float4 pos_iMass1 = pxgArenaLdFloat4(pos_invMass + triVertInd.y * 16u);
            const float4 pos_iMass2 = pxgArenaLdFloat4(pos_invMass + triVertInd.z * 16u);
            attachmentPose = pos_iMass0 * barycentric.x + pos_iMass1 * barycentric.y + pos_iMass2 * barycentric.z;
            invMass1 = barycentric.x * barycentric.x * pos_iMass0.w + barycentric.y * barycentric.y * pos_iMass1.w +
                barycentric.z * barycentric.z * pos_iMass2.w;
        }
        const PxgVec3 point = pxgVec3(attachmentPose.x, attachmentPose.y, attachmentPose.z);

        const float4 ra4 = float4(attachment.localPose0.x, attachment.localPose0.y, attachment.localPose0.z, 0.0f);

        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(attachment.index0Lo, attachment.index0Hi);
        uint bodyIdx = 0u;
        if (!pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
            bodyIdx = pxgArenaU(solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

        pxgArenaSetU(rigidAttachmentIds + workIndex * 8u, rigidId.lo);
        pxgArenaSetU(rigidAttachmentIds + workIndex * 8u + 4u, rigidId.hi);

        const PxgVec3 normal0 = pxgVec3(1.0f, 0.0f, 0.0f);
        const PxgVec3 normal1 = pxgVec3(0.0f, 1.0f, 0.0f);
        const PxgVec3 normal2 = pxgVec3(0.0f, 0.0f, 1.0f);

        if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
        {
            const uint nodeIndexA = pxgNodeIndexIndexWgsl(rigidId);
            const uint artiId = pxgArenaU(bodySims + nodeIndexA * 224u + 176u);

            const uint articulation = pxgArenaU(sharedDesc + 40u) + artiId * 496u;

            const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);
            const uint linkBody2Worlds = pxgArenaU(articulation + 176u);
            const uint srm = pxgArenaU(articulation + 168u);

            const PxgVec3 bodyFrame0p = pxgVec3(pxgArenaF(linkBody2Worlds + linkID * 28u + 16u),
                pxgArenaF(linkBody2Worlds + linkID * 28u + 20u), pxgArenaF(linkBody2Worlds + linkID * 28u + 24u));
            const PxgQuat body2WorldQ = pxgQuat(pxgArenaF(linkBody2Worlds + linkID * 28u + 0u),
                pxgArenaF(linkBody2Worlds + linkID * 28u + 4u), pxgArenaF(linkBody2Worlds + linkID * 28u + 8u),
                pxgArenaF(linkBody2Worlds + linkID * 28u + 12u));

            PxgVec3 ra = pxgVec3(ra4.x, ra4.y, ra4.z);
            ra = pxgQuatRotate(body2WorldQ, ra);
            const PxgVec3 error = ra + bodyFrame0p - point;

            const PxgVec3 raXn0 = pxgCross(ra, normal0);
            const PxgVec3 raXn1 = pxgCross(ra, normal1);
            const PxgVec3 raXn2 = pxgCross(ra, normal2);

            const PxgSpatialMatrix spatialResponse = pxgScLdSpatialMatrixWgsl(srm + linkID * 144u);
            const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal0, raXn0));
            const PxgSpatialVector deltaV1 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal1, raXn1));
            const PxgSpatialVector deltaV2 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal2, raXn2));

            const float resp0 = pxgDot(deltaV0.top, raXn0) + pxgDot(deltaV0.bottom, normal0) + invMass1;
            const float resp1 = pxgDot(deltaV1.top, raXn1) + pxgDot(deltaV1.bottom, normal1) + invMass1;
            const float resp2 = pxgDot(deltaV2.top, raXn2) + pxgDot(deltaV2.bottom, normal2) + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = pxgDot(error, normal0);
            const float biasedErr1 = pxgDot(error, normal1);
            const float biasedErr2 = pxgDot(error, normal2);

            pxgArenaStFloat4(constraint + offset * 16u + 512u, float4(raXn0.x, raXn0.y, raXn0.z, biasedErr0));
            pxgArenaStFloat4(constraint + offset * 16u + 1024u, float4(raXn1.x, raXn1.y, raXn1.z, biasedErr1));
            pxgArenaStFloat4(constraint + offset * 16u + 1536u, float4(raXn2.x, raXn2.y, raXn2.z, biasedErr2));
            pxgArenaStFloat4(
                constraint + offset * 16u + 2048u, float4(velMultiplier0, velMultiplier1, velMultiplier2, 1.0f));
            pxgArenaSetU(constraint + offset * 4u + 2560u, elemId);
            pxgArenaSetU(constraint + offset * 8u + 2688u, rigidId.lo);
            pxgArenaSetU(constraint + offset * 8u + 2692u, rigidId.hi);
            pxgArenaStFloat4(constraint + offset * 16u + 0u, attachment.baryOrType1);
            pxgArenaSetU(constraint + offset * 4u + 2944u, attachment.rigidBodyReferenceCount);
        }
        else
        {
            const uint sbBase = solverBodyData + bodyIdx * 96u;
            const float4 linVel_invMass0 = pxgArenaLdFloat4(sbBase + 16u);
            const float invMass0 = linVel_invMass0.w;

            PxgMat33 invSqrtInertia0;
            float inertiaScale = 1.0f;
            if (invMass0 == 0.0f && !pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
            {
                invSqrtInertia0 = pxgMat33Identity();
                inertiaScale = 0.0f;
            }
            else
            {
                const uint txIBase = solverDataTxIPool + bodyIdx * 64u + 28u;
                invSqrtInertia0 = pxgMat33(
                    pxgArenaLdVec3(txIBase + 0u), pxgArenaLdVec3(txIBase + 12u), pxgArenaLdVec3(txIBase + 24u));
            }

            const uint bodyFrame0 = bodyFrames + bodyIdx * 32u;
            const PxgVec3 bodyFrame0p = pxgArenaLdVec3(bodyFrame0 + 16u);
            const PxgQuat bodyFrame0q = pxgArenaLdQuat(bodyFrame0 + 0u);

            PxgVec3 ra = pxgVec3(ra4.x, ra4.y, ra4.z);
            ra = pxgQuatRotate(bodyFrame0q, ra);
            const PxgVec3 error = ra + bodyFrame0p - point;

            const PxgVec3 raXn0 = pxgCross(ra, normal0);
            const PxgVec3 raXn1 = pxgCross(ra, normal1);
            const PxgVec3 raXn2 = pxgCross(ra, normal2);

            const PxgVec3 raXnSqrtInertia0 = pxgMat33Transform(invSqrtInertia0, raXn0);
            const PxgVec3 raXnSqrtInertia1 = pxgMat33Transform(invSqrtInertia0, raXn1);
            const PxgVec3 raXnSqrtInertia2 = pxgMat33Transform(invSqrtInertia0, raXn2);
            const float resp0 = pxgDot(raXnSqrtInertia0, raXnSqrtInertia0) * inertiaScale + invMass0 + invMass1;
            const float resp1 = pxgDot(raXnSqrtInertia1, raXnSqrtInertia1) * inertiaScale + invMass0 + invMass1;
            const float resp2 = pxgDot(raXnSqrtInertia2, raXnSqrtInertia2) * inertiaScale + invMass0 + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = pxgDot(error, normal0);
            const float biasedErr1 = pxgDot(error, normal1);
            const float biasedErr2 = pxgDot(error, normal2);

            pxgArenaStFloat4(constraint + offset * 16u + 512u,
                float4(raXnSqrtInertia0.x, raXnSqrtInertia0.y, raXnSqrtInertia0.z, biasedErr0));
            pxgArenaStFloat4(constraint + offset * 16u + 1024u,
                float4(raXnSqrtInertia1.x, raXnSqrtInertia1.y, raXnSqrtInertia1.z, biasedErr1));
            pxgArenaStFloat4(constraint + offset * 16u + 1536u,
                float4(raXnSqrtInertia2.x, raXnSqrtInertia2.y, raXnSqrtInertia2.z, biasedErr2));
            pxgArenaStFloat4(
                constraint + offset * 16u + 2048u, float4(velMultiplier0, velMultiplier1, velMultiplier2, invMass0));
            pxgArenaSetU(constraint + offset * 4u + 2560u, elemId);
            pxgArenaSetU(constraint + offset * 8u + 2688u, rigidId.lo);
            pxgArenaSetU(constraint + offset * 8u + 2692u, rigidId.hi);
            pxgArenaStFloat4(constraint + offset * 16u + 0u, attachment.baryOrType1);
            pxgArenaSetU(constraint + offset * 4u + 2944u, attachment.rigidBodyReferenceCount);

            if (rigidDeltaVel != 0u)
            {
                pxgArenaStFloat4(rigidDeltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
                pxgArenaStFloat4(rigidDeltaVel + (workIndex + numRigidAttachments) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_queryRigidClothAttachmentReferenceCountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint attachments,
    uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFcFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgFcLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint clothId = pxgScGetClothId(constraint.elemId);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint.elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);
        const uint velGM = cloth.mVelocity_InvMass;

        if (elemIsVertex)
        {
            if (pxgArenaF(velGM + elemIdx * 16u + 12u) != 0.0f)
                pxgArenaAtomicAddF(cloth.mDeltaPos + elemIdx * 16u + 12u, 1.0f);
        }
        else
        {
            const float4 barycentric = constraint.baryOrType;
            const uint4 triVertIdx = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elemIdx * 16u);
            const float v0InvM = pxgArenaF(velGM + triVertIdx.x * 16u + 12u);
            const float v1InvM = pxgArenaF(velGM + triVertIdx.y * 16u + 12u);
            const float v2InvM = pxgArenaF(velGM + triVertIdx.z * 16u + 12u);

            if (barycentric.x > 1e-3f && v0InvM != 0.0f)
                pxgArenaAtomicAddF(cloth.mDeltaPos + triVertIdx.x * 16u + 12u, 1.0f);
            if (barycentric.y > 1e-3f && v1InvM != 0.0f)
                pxgArenaAtomicAddF(cloth.mDeltaPos + triVertIdx.y * 16u + 12u, 1.0f);
            if (barycentric.z > 1e-3f && v2InvM != 0.0f)
                pxgArenaAtomicAddF(cloth.mDeltaPos + triVertIdx.z * 16u + 12u, 1.0f);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_solveRigidClothAttachmentLaunch / TGS, cloth_solveRigidClothCollisionLaunch / TGS.

void pxgFcUpdateTriPositionDeltaNoCountWgsl(
    uint outputDeltaPositions, uint4 triVertIndices, PxgVec3 deltaPosition, float4 invMassBary)
{
    if (invMassBary.x > 0.0f)
        pxgFcAtomicAddVec3OnlyWgsl(outputDeltaPositions + triVertIndices.x * 16u, deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgFcAtomicAddVec3OnlyWgsl(outputDeltaPositions + triVertIndices.y * 16u, deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgFcAtomicAddVec3OnlyWgsl(outputDeltaPositions + triVertIndices.z * 16u, deltaPosition * invMassBary.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothAttachmentLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint attachments,
    uint numAttachments,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    float biasCoefficient,
    uint rigidDeltaVel)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgFcVelocityReaderWgsl velocityReader =
        pxgFcMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFcFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgFcLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint clothId = pxgScGetClothId(constraint.elemId);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint.elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);
        const uint clothVelocities = cloth.mVelocity_InvMass;

        float4 clothVel;
        uint4 triVertIdx;
        float3 triInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        const uint deltaPosBuf = cloth.mDeltaPos;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 v = pxgArenaLdFloat4(clothVelocities + elemIdx * 16u);
            const float refCount_v = pxgArenaF(deltaPosBuf + elemIdx * 16u + 12u);
            const float invM_split = v.w * refCount_v;
            clothVel = float4(v.x, v.y, v.z, invM_split);
            attachPointInvMass = v.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType;
            triVertIdx = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elemIdx * 16u);
            const float4 v0 = pxgArenaLdFloat4(clothVelocities + triVertIdx.x * 16u);
            const float4 v1 = pxgArenaLdFloat4(clothVelocities + triVertIdx.y * 16u);
            const float4 v2 = pxgArenaLdFloat4(clothVelocities + triVertIdx.z * 16u);
            clothVel = v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z;
            triInvMass.x = v0.w * pxgArenaF(deltaPosBuf + triVertIdx.x * 16u + 12u);
            triInvMass.y = v1.w * pxgArenaF(deltaPosBuf + triVertIdx.y * 16u + 12u);
            triInvMass.z = v2.w * pxgArenaF(deltaPosBuf + triVertIdx.z * 16u + 12u);
            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            attachPointInvMass = bx2 * v0.w + by2 * v1.w + bz2 * v2.w;
            attachPointInvMassSplit = bx2 * triInvMass.x + by2 * triInvMass.y + bz2 * triInvMass.z;
        }

        const PxgVec3 linVel1 = pxgVec3(clothVel.x, clothVel.y, clothVel.z);

        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(constraint.rigidIdLo, constraint.rigidIdHi);
        if (pxgFcNodeIndexIsStaticBodyWgsl(rigidId) && clothVel.w == 0.0f)
            continue;

        PxgVelocityPackPGS vel0;
        pxgFcReadVelocitiesPGSWgsl(velocityReader, rigidId, vel0);

        const float4 velMultiplierXYZ_invMassW = constraint.velMultiplierXYZ_invMassW;
        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const uint rigidBodyReferenceCount = constraint.rigidBodyReferenceCount;
        const PxgVec3 deltaImpulse = pxgFcCalculateAttachmentDeltaImpulsePGS(constraint.raXn0_biasW,
            constraint.raXn1_biasW, constraint.raXn2_biasW, velMultiplierXYZ_invMassW, vel0,
            linVel1, attachPointInvMass, attachPointInvMassSplit, rigidBodyReferenceCount, 1.0f / dt,
            biasCoefficient, deltaLinVel, deltaAngVel);

        if (!pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
        {
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                pxgArenaStFloat4(rigidDeltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
                pxgArenaStFloat4(rigidDeltaVel + (workIndex + numAttachments) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
            else
            {
                const float refN = float(rigidBodyReferenceCount);
                pxgArenaStFloat4(rigidDeltaVel + workIndex * 16u,
                    float4(deltaLinVel.x * refN, deltaLinVel.y * refN, deltaLinVel.z * refN, 1.0f));
                pxgArenaStFloat4(rigidDeltaVel + (workIndex + numAttachments) * 16u,
                    float4(deltaAngVel.x * refN, deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f));
            }
        }

        if (!pxgFcIsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (clothVel.w > 0.0f)
                    pxgFcAtomicAddVec3OnlyWgsl(deltaPosBuf + elemIdx * 16u, deltaPos * clothVel.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * triInvMass.x, barycentric.y * triInvMass.y,
                    barycentric.z * triInvMass.z, 0.0f);
                pxgFcUpdateTriPositionDeltaNoCountWgsl(deltaPosBuf, triVertIdx, deltaPos, bw);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothAttachmentTGSLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint attachments,
    uint numAttachments,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    float biasCoefficient,
    uint rigidDeltaVel)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgFcVelocityReaderWgsl velocityReader =
        pxgFcMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFcFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgFcLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint clothId = pxgScGetClothId(constraint.elemId);
        const uint elemIdx = pxgFcGetClothElementIndex(constraint.elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgFEMClothWgsl cloth = pxgArenaLdFEMClothWgsl(clothes + clothId * 400u);
        const uint clothAccumDeltas = cloth.mAccumulatedDeltaPos;

        float4 clothAccumDelta;
        uint4 triVertIdx;
        float3 triInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        const uint deltaPosBuf = cloth.mDeltaPos;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 d = pxgArenaLdFloat4(clothAccumDeltas + elemIdx * 16u);
            const float refCount_v = pxgArenaF(deltaPosBuf + elemIdx * 16u + 12u);
            const float invM_split = d.w * refCount_v;
            clothAccumDelta = float4(d.x, d.y, d.z, invM_split);
            attachPointInvMass = d.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType;
            triVertIdx = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elemIdx * 16u);
            const float4 d0 = pxgArenaLdFloat4(clothAccumDeltas + triVertIdx.x * 16u);
            const float4 d1 = pxgArenaLdFloat4(clothAccumDeltas + triVertIdx.y * 16u);
            const float4 d2 = pxgArenaLdFloat4(clothAccumDeltas + triVertIdx.z * 16u);
            clothAccumDelta = d0 * barycentric.x + d1 * barycentric.y + d2 * barycentric.z;

            triInvMass.x = d0.w * pxgArenaF(deltaPosBuf + triVertIdx.x * 16u + 12u);
            triInvMass.y = d1.w * pxgArenaF(deltaPosBuf + triVertIdx.y * 16u + 12u);
            triInvMass.z = d2.w * pxgArenaF(deltaPosBuf + triVertIdx.z * 16u + 12u);

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            attachPointInvMass = bx2 * d0.w + by2 * d1.w + bz2 * d2.w;
            attachPointInvMassSplit = bx2 * triInvMass.x + by2 * triInvMass.y + bz2 * triInvMass.z;
        }
        const PxgVec3 linDelta1 = pxgVec3(clothAccumDelta.x, clothAccumDelta.y, clothAccumDelta.z);

        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(constraint.rigidIdLo, constraint.rigidIdHi);
        if (pxgFcNodeIndexIsStaticBodyWgsl(rigidId) && clothAccumDelta.w == 0.0f)
            continue;

        PxgVelocityPackTGS vel0;
        pxgFcReadVelocitiesTGSWgsl(velocityReader, rigidId, vel0);

        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgFcCalculateAttachmentDeltaImpulseTGS(constraint.raXn0_biasW,
            constraint.raXn1_biasW, constraint.raXn2_biasW, constraint.velMultiplierXYZ_invMassW,
            vel0, linDelta1, attachPointInvMass, attachPointInvMassSplit, constraint.rigidBodyReferenceCount,
            dt, biasCoefficient, false, deltaLinVel, deltaAngVel);

        if (!pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
        {
            const float4 velMultiplierXYZ_invMassW = constraint.velMultiplierXYZ_invMassW;
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                pxgArenaStFloat4(rigidDeltaVel + workIndex * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
                pxgArenaStFloat4(rigidDeltaVel + (workIndex + numAttachments) * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
            }
            else
            {
                const float refN = float(constraint.rigidBodyReferenceCount);
                pxgArenaStFloat4(rigidDeltaVel + workIndex * 16u,
                    float4(deltaLinVel.x * refN, deltaLinVel.y * refN, deltaLinVel.z * refN, 1.0f));
                pxgArenaStFloat4(rigidDeltaVel + (workIndex + numAttachments) * 16u,
                    float4(deltaAngVel.x * refN, deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f));
            }
        }

        if (!pxgFcIsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (clothAccumDelta.w > 0.0f)
                    pxgFcAtomicAddVec3OnlyWgsl(deltaPosBuf + elemIdx * 16u, deltaPos * clothAccumDelta.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * triInvMass.x, barycentric.y * triInvMass.y,
                    barycentric.z * triInvMass.z, 0.0f);
                pxgFcUpdateTriPositionDeltaNoCountWgsl(deltaPosBuf, triVertIdx, deltaPos, bw);
            }
        }
    }
}

void pxgFcSolveRigidClothContactWgsl(uint femClothes, uint contactInfos, uint constraints, uint numContacts,
    uint prePrepDesc, uint solverCoreDesc, uint artiCoreDesc, uint sharedDesc, float dt, uint rigidDeltaVel,
    uint appliedForces, uint rigidBodyReferenceCounts, uint materials, uint rigidBodyMaterials, bool isTGS,
    uint blockDimX, uint gridDimX, uint idx, uint groupIdX)
{
    pxgFcLoadRigidClothBatch(idx, groupIdX, blockDimX, gridDimX,
        numContacts, prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc);
    const uint tNumContacts = sRigidClothContacts;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint threadIndexInWarp = idx & 31u;


    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupIdX * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFcFemOtherContactInfoWgsl contactInfo = pxgFcLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const bool isActive = pxgFcFemOtherIsInCollisionWgsl(contactInfo);
        const PxgNodeIndexWgsl rigidId = pxgFcBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId = pxgScGetClothId(pairInd1);
        const uint elementId = pxgFcGetClothElementIndex(pairInd1);

        if (elementId < PXG_SC_FEMCLOTH_MAX_NB_DEFORMABLE_SURFACE_TRI)
        {
            const bool checkOnlyActivity = false;

            FEMCollision femCollision = pxgFcMakeFEMCollision();
            femCollision.isTGS = isTGS;

            PxgVec3 deltaLinVel0 = pxgVec3Zero();
            PxgVec3 deltaAngVel0 = pxgVec3Zero();
            float count = 0.0f;

            if (isActive)
            {
                const uint constraint = constraints + (workIndex / 32u) * 3200u;
                const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
                const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);
                const int globalRigidBodyId = pxgFcFemCollisionGlobalRigidBodyIdWgsl(sRigidClothReader, rigidId);
                const uint cloth = femClothes + clothId * 400u;

                const PxgVec3 bcVec = (bc.w == 0.0f) ? pxgVec3(bc.x, bc.y, bc.z) : pxgVec3(1.0f, 0.0f, 0.0f);

                pxgFcFemCollisionReadRigidBodyWgsl(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w,
                    rigidBodyReferenceCounts,
                    rigidBodyMaterials + (contactInfo.rigidMatInd & ~PXG_SC_OTHER_COLLISION_FLAG_MASK) * 24u);
                pxgFcFemCollisionReadClothWgsl(femCollision, cloth, elementId, bc, materials, checkOnlyActivity);

                pxgFcFemCollisionInitializeWgsl(femCollision, fricTan0_invMass0, constraint,
                    pxgArenaF(appliedForces + workIndex * 4u), rigidId, sRigidClothReader, dt, bcVec, isActive,
                    checkOnlyActivity, threadIndexInWarp);

                PxgVec3 deltaPos;
                pxgArenaSetF(appliedForces + workIndex * 4u, pxgFcFemCollisionComputeFEMChangeWgsl(femCollision, deltaPos, dt));

                pxgFcFemCollisionWriteClothWgsl(femCollision, cloth, elementId, bc, deltaPos);

                if (fricTan0_invMass0.w != 0.0f && !pxgFcNodeIndexIsStaticBodyWgsl(rigidId))
                {
                    count = 1.0f;
                    pxgFcFemCollisionComputeRigidChangeWgsl(
                        femCollision, deltaLinVel0, deltaAngVel0, rigidId, fricTan0_invMass0.w);
                }
            }

            pxgFcFemCollisionWriteRigidBodyWgsl(
                deltaLinVel0, deltaAngVel0, rigidDeltaVel, workIndex, workIndex + tNumContacts, count);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothCollisionLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femClothes,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    uint rigidDeltaVel,
    uint appliedForces,
    uint rigidBodyReferenceCounts,
    float dt,
    uint materials,
    uint rigidBodyMaterials)
{
    const bool isTGS = false;
    pxgFcSolveRigidClothContactWgsl(femClothes, contactInfos, constraints, numContacts, prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, dt, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, materials,
        rigidBodyMaterials, isTGS, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveRigidClothCollisionTGSLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femClothes,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    uint rigidDeltaVel,
    uint appliedForces,
    uint rigidBodyReferenceCounts,
    float dt,
    uint materials,
    uint rigidBodyMaterials)
{
    const bool isTGS = true;
    pxgFcSolveRigidClothContactWgsl(femClothes, contactInfos, constraints, numContacts, prePrepDesc, solverCoreDesc,
        artiCoreDesc, sharedDesc, dt, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, materials,
        rigidBodyMaterials, isTGS, blockDimX, gridDimX, groupThreadId.x, groupId.x);
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_solveClothClothDeltaVTLaunch / EE and
// cloth_solveOutputAttachmentClothClothDeltaVLaunch, arena form.

struct PxgFcFEMFEMAttachmentConstraintWgsl
{
    uint barycentric0; // +0
    uint barycentric1; // +512
    uint elemId0; // +1024 (lo/hi interleaved)
    uint elemId1; // +1280 (lo/hi interleaved)
};

PxgFcFEMFEMAttachmentConstraintWgsl pxgFcLdFEMFEMAttachmentConstraintWgsl(uint w)
{
    PxgFcFEMFEMAttachmentConstraintWgsl d;
    d.barycentric0 = w + 0u;
    d.barycentric1 = w + 512u;
    d.elemId0 = w + 1024u;
    d.elemId1 = w + 1280u;
    return d;
}

void pxgFcApplyContactDeltaWgsl(PxgVec3 disp, PxgVec3 normal, float4 invMasses, float4 weights,
    uint4 vertIndices, uint cloth0, uint cloth1, uint cloth0or1, PxgVec3 relDelta)
{
    PxgVec3 dx0 = pxgVec3Zero();
    PxgVec3 dx1 = pxgVec3Zero();
    PxgVec3 dx2 = pxgVec3Zero();
    PxgVec3 dx3 = pxgVec3Zero();

    const uint deltaPos0 = pxgArenaU(cloth0 + 248u);
    const uint deltaPos0or1 = pxgArenaU(cloth0or1 + 248u);
    const uint deltaPos1 = pxgArenaU(cloth1 + 248u);
    const uint dynFric0 = pxgArenaU(cloth0 + 48u);
    const uint dynFric0or1 = pxgArenaU(cloth0or1 + 48u);
    const uint dynFric1 = pxgArenaU(cloth1 + 48u);

    const float count0 = pxgArenaF(deltaPos0 + vertIndices.x * 16u + 12u);
    const float count1 = pxgArenaF(deltaPos0or1 + vertIndices.y * 16u + 12u);
    const float count2 = pxgArenaF(deltaPos1 + vertIndices.z * 16u + 12u);
    const float count3 = pxgArenaF(deltaPos1 + vertIndices.w * 16u + 12u);

    const float4 splittedInvMasses =
        float4(count0 * invMasses.x, count1 * invMasses.y, count2 * invMasses.z, count3 * invMasses.w);

    const float restDist = pxgArenaF(cloth0 + 384u) + pxgArenaF(cloth1 + 384u);
    const float frictionCoefficient = 0.25f *
        (pxgArenaF(dynFric0 + vertIndices.x * 4u) + pxgArenaF(dynFric0or1 + vertIndices.y * 4u) +
            pxgArenaF(dynFric1 + vertIndices.z * 4u) + pxgArenaF(dynFric1 + vertIndices.w * 4u));

    pxgFcTriangleCollisionConstraint(dx0, dx1, dx2, dx3, disp, normal, relDelta, splittedInvMasses,
        restDist, frictionCoefficient, weights);

    if (count0 > 0.0f)
    {
        pxgArenaAtomicAddF(deltaPos0 + vertIndices.x * 16u + 0u, dx0.x);
        pxgArenaAtomicAddF(deltaPos0 + vertIndices.x * 16u + 4u, dx0.y);
        pxgArenaAtomicAddF(deltaPos0 + vertIndices.x * 16u + 8u, dx0.z);
    }
    if (count1 > 0.0f)
    {
        pxgArenaAtomicAddF(deltaPos0or1 + vertIndices.y * 16u + 0u, dx1.x);
        pxgArenaAtomicAddF(deltaPos0or1 + vertIndices.y * 16u + 4u, dx1.y);
        pxgArenaAtomicAddF(deltaPos0or1 + vertIndices.y * 16u + 8u, dx1.z);
    }
    if (count2 > 0.0f)
    {
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.z * 16u + 0u, dx2.x);
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.z * 16u + 4u, dx2.y);
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.z * 16u + 8u, dx2.z);
    }
    if (count3 > 0.0f)
    {
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.w * 16u + 0u, dx3.x);
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.w * 16u + 4u, dx3.y);
        pxgArenaAtomicAddF(deltaPos1 + vertIndices.w * 16u + 8u, dx3.z);
    }
}

void pxgFcUpdateTriPositionDeltaWgsl(
    uint outputDeltaPositions, uint4 triVertIndices, PxgVec3 deltaPosition, float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPositions + triVertIndices.x * 16u, deltaPosition * invMassBary.x, constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPositions + triVertIndices.y * 16u, deltaPosition * invMassBary.y, constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgFcAtomicAddVec3WWgsl(
            outputDeltaPositions + triVertIndices.z * 16u, deltaPosition * invMassBary.z, constraintWeight);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveClothClothDeltaVTLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint cloths,
    uint contactInfos,
    uint numContacts,
    float dt)
{
    const uint tNumContacts = pxgArenaU(numContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const PxgFcFemFemContactInfoWgsl contactInfo = pxgFcLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        if ((contactInfo.auxInd & PXG_SC_CONTACT_FLAG_MASK) == 0u)
            continue;

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint pairInd1 = contactInfo.pairInd1;

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        const PxgFcClothContactDataWgsl cloth0 = pxgFcLdClothContactDataWgsl(cloths + clothId0 * 400u);
        const PxgFcClothContactDataWgsl cloth1 =
            (clothId1 == clothId0) ? cloth0 : pxgFcLdClothContactDataWgsl(cloths + clothId1 * 400u);

        const uint4 triVertId1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
        const uint4 vertIndices = uint4(elementId0, triVertId1.x, triVertId1.y, triVertId1.z);

        const float4 x0 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.x * 16u);
        const float4 x1 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.y * 16u);
        const float4 x2 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.z * 16u);
        const float4 x3 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.w * 16u);

        const float4 prevX0 = pxgArenaLdFloat4(cloth0.mPrevPositionInContactOffset + vertIndices.x * 16u);
        const float4 prevX1 = pxgArenaLdFloat4(cloth1.mPrevPositionInContactOffset + vertIndices.y * 16u);
        const float4 prevX2 = pxgArenaLdFloat4(cloth1.mPrevPositionInContactOffset + vertIndices.z * 16u);
        const float4 prevX3 = pxgArenaLdFloat4(cloth1.mPrevPositionInContactOffset + vertIndices.w * 16u);

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);
        const float4 invMasses = float4(x0.w, x1.w, x2.w, x3.w);

        float s = 0.0f;
        float t = 0.0f;
        pxgFcClosestPtPointTriangle(xx0, xx1, xx2, xx3, s, t);
        const float r = 1.0f - s - t;
        const float4 weights = float4(1.0f, -r, -s, -t);

        const PxgVec3 disp = xx0 * weights.x + xx1 * weights.y + xx2 * weights.z + xx3 * weights.w;
        const float dispSq = pxgMagnitudeSquared(disp);

        PxgVec3 normal;
        if (dispSq < PXG_SC_FEMCLOTH_NORMAL_FALLBACK_DISTSQ)
        {
            const PxgVec3 ab = xx2 - xx1;
            const PxgVec3 ac = xx3 - xx1;
            normal = pxgCross(ab, ac);

            const float nLenSq = pxgMagnitudeSquared(normal);
            if (nLenSq < PXG_SC_FEMCLOTH_THRESHOLD)
                continue;

            normal = normal * (1.0f / sqrt(nLenSq));

            const PxgVec3 toVertex = xx0 - xx1;
            if (pxgDot(normal, toVertex) < 0.0f)
                normal = -normal;
        }
        else
        {
            const float dist = sqrt(dispSq);
            normal = disp * (1.0f / dist);
        }

        const float4 relDelta4 = (x0 - prevX0) * weights.x + (x1 - prevX1) * weights.y +
            (x2 - prevX2) * weights.z + (x3 - prevX3) * weights.w;
        const PxgVec3 relDelta = pxgVec3(relDelta4.x, relDelta4.y, relDelta4.z);

        pxgFcApplyContactDeltaWgsl(disp, normal, invMasses, weights, vertIndices, cloths + clothId0 * 400u,
            cloths + clothId1 * 400u, cloths + clothId1 * 400u, relDelta);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveClothClothDeltaEELaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint cloths,
    uint contactInfos,
    uint numContacts,
    float dt)
{
    const uint tNumContacts = pxgArenaU(numContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + groupThreadId.x + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= tNumContacts)
            return;

        const PxgFcFemFemContactInfoWgsl contactInfo = pxgFcLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        if ((contactInfo.auxInd & PXG_SC_CONTACT_FLAG_MASK) == 0u)
            continue;

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint pairInd1 = contactInfo.pairInd1;

        const uint e0_localIndex0 = contactInfo.auxInd & PXG_SC_AUX_IND0_MASK;
        const uint e1_localIndex0 = (contactInfo.auxInd >> PXG_SC_AUX_IND1_SHIFT) & ((1u << PXG_SC_AUX_IND1_BITS) - 1u);

        const uint clothId0 = pxgScGetClothId(pairInd0);
        const uint clothId1 = pxgScGetClothId(pairInd1);

        const uint elementId0 = pxgFcGetClothElementIndex(pairInd0);
        const uint elementId1 = pxgFcGetClothElementIndex(pairInd1);

        const PxgFcClothContactDataWgsl cloth0 = pxgFcLdClothContactDataWgsl(cloths + clothId0 * 400u);
        const PxgFcClothContactDataWgsl cloth1 =
            (clothId1 == clothId0) ? cloth0 : pxgFcLdClothContactDataWgsl(cloths + clothId1 * 400u);

        uint4 vertIndices;

        const uint e0_localIndex1 = (e0_localIndex0 + 1u) % 3u;

        const uint4 triVertInd0 = pxgArenaLdUint4(cloth0.mTriangleVertexIndices + elementId0 * 16u);
        uint vertexIndices0[4];
        vertexIndices0[0] = triVertInd0.x;
        vertexIndices0[1] = triVertInd0.y;
        vertexIndices0[2] = triVertInd0.z;
        vertexIndices0[3] = triVertInd0.w;

        vertIndices.x = vertexIndices0[e0_localIndex0];
        vertIndices.y = vertexIndices0[e0_localIndex1];

        const uint e1_localIndex1 = (e1_localIndex0 + 1u) % 3u;
        const uint4 triVertInd1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
        uint vertexIndices1[4];
        vertexIndices1[0] = triVertInd1.x;
        vertexIndices1[1] = triVertInd1.y;
        vertexIndices1[2] = triVertInd1.z;
        vertexIndices1[3] = triVertInd1.w;

        vertIndices.z = vertexIndices1[e1_localIndex0];
        vertIndices.w = vertexIndices1[e1_localIndex1];

        const float4 x0 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.x * 16u);
        const float4 x1 = pxgArenaLdFloat4(cloth0.mPosition_InvMass + vertIndices.y * 16u);
        const float4 x2 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.z * 16u);
        const float4 x3 = pxgArenaLdFloat4(cloth1.mPosition_InvMass + vertIndices.w * 16u);

        const float4 prevX0 = pxgArenaLdFloat4(cloth0.mPrevPositionInContactOffset + vertIndices.x * 16u);
        const float4 prevX1 = pxgArenaLdFloat4(cloth0.mPrevPositionInContactOffset + vertIndices.y * 16u);
        const float4 prevX2 = pxgArenaLdFloat4(cloth1.mPrevPositionInContactOffset + vertIndices.z * 16u);
        const float4 prevX3 = pxgArenaLdFloat4(cloth1.mPrevPositionInContactOffset + vertIndices.w * 16u);

        const PxgVec3 xx0 = pxgLoad3(x0);
        const PxgVec3 xx1 = pxgLoad3(x1);
        const PxgVec3 xx2 = pxgLoad3(x2);
        const PxgVec3 xx3 = pxgLoad3(x3);
        const float4 invMasses = float4(x0.w, x1.w, x2.w, x3.w);

        float s = 0.0f;
        float t = 0.0f;
        float distSq = 0.0f;
        const bool isValid = pxgFcClosestPtLineLine(xx0, xx1, xx2, xx3, s, t, distSq);

        float4 weights = float4(1.0f - s, s, -(1.0f - t), -t);
        const PxgVec3 disp = xx0 * weights.x + xx1 * weights.y + xx2 * weights.z + xx3 * weights.w;

        PxgVec3 normal;
        if (distSq < PXG_SC_FEMCLOTH_NORMAL_FALLBACK_DISTSQ)
        {
            if (!isValid)
                continue;
            normal = pxgCross(xx1 - xx0, xx3 - xx2);
            normal = normal * (1.0f / sqrt(pxgMagnitudeSquared(normal)));
        }
        else
        {
            const float dist = sqrt(distSq);
            normal = disp * (1.0f / dist);
        }

        if (!isValid)
            weights = float4(0.5f, 0.5f, -0.5f, -0.5f);

        const float4 relDelta4 = (x0 - prevX0) * weights.x + (x1 - prevX1) * weights.y +
            (x2 - prevX2) * weights.z + (x3 - prevX3) * weights.w;
        const PxgVec3 relDelta = pxgVec3(relDelta4.x, relDelta4.y, relDelta4.z);

        pxgFcApplyContactDeltaWgsl(disp, normal, invMasses, weights, vertIndices, cloths + clothId0 * 400u,
            cloths + clothId1 * 400u, cloths + clothId0 * 400u, relDelta);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_solveOutputAttachmentClothClothDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint clothes,
    uint attachments,
    uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0u; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;
        const PxgFcFEMFEMAttachmentConstraintWgsl constraint =
            pxgFcLdFEMFEMAttachmentConstraintWgsl(attachments + index * 1536u);

        const uint elemId0 = pxgArenaU(constraint.elemId0 + offset * 8u);
        const uint clothId0 = pxgScGetClothId(elemId0);
        const uint elementId0 = pxgFcGetClothElementIndex(elemId0);

        const PxgFEMClothWgsl cloth0 = pxgArenaLdFEMClothWgsl(clothes + clothId0 * 400u);
        const float4 barycentric0 = pxgArenaLdFloat4(constraint.barycentric0 + offset * 16u);
        const uint clothPos0 = cloth0.mPosition_InvMass;

        const uint4 triInd0 = pxgArenaLdUint4(cloth0.mTriangleVertexIndices + elementId0 * 16u);
        const float4 p00 = pxgArenaLdFloat4(clothPos0 + triInd0.x * 16u);
        const float4 p01 = pxgArenaLdFloat4(clothPos0 + triInd0.y * 16u);
        const float4 p02 = pxgArenaLdFloat4(clothPos0 + triInd0.z * 16u);

        const float4 pos0 = p00 * barycentric0.x + p01 * barycentric0.y + p02 * barycentric0.z;

        const uint elemId1Lo = pxgArenaU(constraint.elemId1 + offset * 8u);
        const uint elemId1Hi = pxgArenaU(constraint.elemId1 + offset * 8u + 4u);
        const uint clothId1 = (elemId1Lo >> 20u) | (elemId1Hi << 12u);
        const uint elementId1 = elemId1Lo & 0x000fffffu;

        const PxgFEMClothWgsl cloth1 = pxgArenaLdFEMClothWgsl(clothes + clothId1 * 400u);
        const float4 barycentric1 = pxgArenaLdFloat4(constraint.barycentric1 + offset * 16u);
        const uint clothPos1 = cloth1.mPosition_InvMass;

        const uint4 triInd1 = pxgArenaLdUint4(cloth1.mTriangleVertexIndices + elementId1 * 16u);
        const float4 p10 = pxgArenaLdFloat4(clothPos1 + triInd1.x * 16u);
        const float4 p11 = pxgArenaLdFloat4(clothPos1 + triInd1.y * 16u);
        const float4 p12 = pxgArenaLdFloat4(clothPos1 + triInd1.z * 16u);

        const float4 pos1 = p10 * barycentric1.x + p11 * barycentric1.y + p12 * barycentric1.z;

        const uint accumClothDeltaV0 = cloth0.mDeltaPos;
        const uint accumClothDeltaV1 = cloth1.mDeltaPos;

        const float4 b0w = float4(barycentric0.x * p00.w, barycentric0.y * p01.w, barycentric0.z * p02.w, 0.0f);
        const float4 b1w = float4(barycentric1.x * p10.w, barycentric1.y * p11.w, barycentric1.z * p12.w, 0.0f);

        const float wTot0 = b0w.x * barycentric0.x + b0w.y * barycentric0.y + b0w.z * barycentric0.z;
        const float wTot1 = b1w.x * barycentric1.x + b1w.y * barycentric1.y + b1w.z * barycentric1.z;
        const float wTot = wTot0 + wTot1;

        if (wTot <= 0.0f)
            continue;

        const float4 relPos1 = pos1 - pos0;
        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);
        const PxgVec3 delta = error * (1.0f / wTot);

        pxgFcUpdateTriPositionDeltaWgsl(accumClothDeltaV0, triInd0, delta, b0w, 1.0f);
        pxgFcUpdateTriPositionDeltaWgsl(accumClothDeltaV1, triInd1, -delta, b1w, 1.0f);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_solveNonSharedTriangleEnergyLaunch / ClusterLaunch, arena form.

PxsDeformableSurfaceMaterialData pxgFcLdDeformableSurfaceMaterialWgsl(uint w)
{
    PxsDeformableSurfaceMaterialData m;
    m.youngs = pxgArenaF(w + 0u);
    m.poissons = pxgArenaF(w + 4u);
    m.dynamicFriction = pxgArenaF(w + 8u);
    m.thickness = pxgArenaF(w + 12u);
    m.bendingStiffness = pxgArenaF(w + 16u);
    m.elasticityDamping = pxgArenaF(w + 20u);
    m.bendingDamping = pxgArenaF(w + 24u);
    m.padding[0] = pxgArenaF(w + 28u);
    return m;
}

void pxgFcMembraneEnergySolvePerTriangleWgsl(uint sharedTriLambdas, uint nonSharedTriLambdas,
    inout float4 xx0, inout float4 xx1, inout float4 xx2, float dt, PxsDeformableSurfaceMaterialData material,
    float4 QInv, float vertexScale0, float vertexScale1, float vertexScale2, uint lambdaIndex,
    bool isShared, bool isTGS)
{
    if (material.youngs < PXG_SC_FEMCLOTH_THRESHOLD)
        return;

    PxgVec3 x0 = pxgLoad3(xx0);
    PxgVec3 x1 = pxgLoad3(xx1);
    PxgVec3 x2 = pxgLoad3(xx2);

    const PxgVec3 x01 = x1 - x0;
    const PxgVec3 x02 = x2 - x0;

    const PxgVec3 axis0 = pxgFcNormalized(x01);
    const PxgVec3 normal = pxgCross(x01, x02);
    const PxgVec3 axis1 = pxgFcNormalized(pxgCross(normal, axis0));

    const float dt2 = dt * dt;

    const float det = QInv.x * QInv.w - QInv.y * QInv.z;
    const float area = 1.0f / (2.0f * det);
    const float volume = area * material.thickness;

    PxgVec3 dx0 = pxgVec3Zero();
    PxgVec3 dx1 = pxgVec3Zero();
    PxgVec3 dx2 = pxgVec3Zero();
    float lambda0 = 0.0f;
    float lambda1 = 0.0f;

    if (!isTGS)
    {
        const uint base = isShared ? sharedTriLambdas : nonSharedTriLambdas;
        lambda0 = pxgArenaF(base + lambdaIndex * 8u + 0u);
        lambda1 = pxgArenaF(base + lambdaIndex * 8u + 4u);
    }

    const float lameLambda = material.youngs * material.poissons /
        ((1.0f + material.poissons) * (1.0f - 2.0f * material.poissons));
    const float lameMu = material.youngs / (2.0f * (1.0f + material.poissons));

    PxgVec3 xp01 = pxgVec3(pxgDot(axis0, x01), pxgDot(axis1, x01), 0.0f);
    PxgVec3 xp02 = pxgVec3(pxgDot(axis0, x02), pxgDot(axis1, x02), 0.0f);

    const float alphaTilde0 = 1.0f / (2.0f * lameMu * volume * dt2);

    pxgFcARAPConstraintF2X2(lambda0, dx0, dx1, dx2, alphaTilde0, QInv, xp01, xp02,
        vertexScale0 * xx0.w, vertexScale1 * xx1.w, vertexScale2 * xx2.w);

    if (material.poissons > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        float alphaTilde1 = 0.0f;

        if (material.poissons < 0.5f - PXG_SC_FEMCLOTH_THRESHOLD)
        {
            alphaTilde1 = 1.0f / (lameLambda * volume * dt2);
        }

        xp01 += dx1 - dx0;
        xp02 += dx2 - dx0;

        pxgFcAreaConstraintF2X2(lambda1, dx0, dx1, dx2, alphaTilde1, QInv, xp01, xp02,
            vertexScale0 * xx0.w, vertexScale1 * xx1.w, vertexScale2 * xx2.w, area);
    }

    x0 += axis0 * dx0.x + axis1 * dx0.y;
    x1 += axis0 * dx1.x + axis1 * dx1.y;
    x2 += axis0 * dx2.x + axis1 * dx2.y;

    if (!isTGS)
    {
        const uint base = isShared ? sharedTriLambdas : nonSharedTriLambdas;
        pxgArenaSetF(base + lambdaIndex * 8u + 0u, lambda0);
        pxgArenaSetF(base + lambdaIndex * 8u + 4u, lambda1);
    }

    xx0.x = x0.x;
    xx0.y = x0.y;
    xx0.z = x0.z;

    xx1.x = x1.x;
    xx1.y = x1.y;
    xx1.z = x1.z;

    xx2.x = x2.x;
    xx2.y = x2.y;
    xx2.z = x2.z;
}

void pxgFcUpdateNonSharedTriangleWgsl(PxgFEMClothWgsl cloth, uint sharedTriLambdas, uint nonSharedTriLambdas,
    uint clothMaterials, uint index, float dt, bool isTGS)
{
    const uint positions = cloth.mPosition_InvMass;
    const uint velocities = cloth.mVelocity_InvMass;
    const uint accumulatedDeltaPos = cloth.mAccumulatedDeltaPos;

    const uint4 vertexIndex = pxgArenaLdUint4(cloth.mOrderedNonSharedTriangleVertexIndices_triIndex + index * 16u);
    const uint16_t globalMaterialIndex = pxgArenaLdU16(cloth.mMaterialIndices + vertexIndex.w * 2u);
    const PxsDeformableSurfaceMaterialData material =
        pxgFcLdDeformableSurfaceMaterialWgsl(clothMaterials + uint(globalMaterialIndex) * 32u);

    float4 x0 = pxgArenaLdFloat4(positions + vertexIndex.x * 16u);
    float4 x1 = pxgArenaLdFloat4(positions + vertexIndex.y * 16u);
    float4 x2 = pxgArenaLdFloat4(positions + vertexIndex.z * 16u);

    const float4 xcp0 = x0;
    const float4 xcp1 = x1;
    const float4 xcp2 = x2;

    const float4 QInv = pxgArenaLdFloat4(cloth.mOrderedNonSharedTriangleRestPoseInv + index * 16u);

    pxgFcMembraneEnergySolvePerTriangleWgsl(sharedTriLambdas, nonSharedTriLambdas, x0, x1, x2, dt, material, QInv,
        1.0f, 1.0f, 1.0f, index, false, isTGS);

    const float4 delta0 = x0 - xcp0;
    const float4 delta1 = x1 - xcp1;
    const float4 delta2 = x2 - xcp2;

    float4 accumDelta0 = pxgArenaLdFloat4(accumulatedDeltaPos + vertexIndex.x * 16u);
    float4 accumDelta1 = pxgArenaLdFloat4(accumulatedDeltaPos + vertexIndex.y * 16u);
    float4 accumDelta2 = pxgArenaLdFloat4(accumulatedDeltaPos + vertexIndex.z * 16u);

    float4 vel0 = pxgArenaLdFloat4(velocities + vertexIndex.x * 16u);
    float4 vel1 = pxgArenaLdFloat4(velocities + vertexIndex.y * 16u);
    float4 vel2 = pxgArenaLdFloat4(velocities + vertexIndex.z * 16u);

    const float invDt = 1.0f / dt;
    vel0 += delta0 * invDt;
    vel1 += delta1 * invDt;
    vel2 += delta2 * invDt;

    accumDelta0 += delta0;
    accumDelta1 += delta1;
    accumDelta2 += delta2;

    pxgArenaStFloat4(positions + vertexIndex.x * 16u, x0);
    pxgArenaStFloat4(positions + vertexIndex.y * 16u, x1);
    pxgArenaStFloat4(positions + vertexIndex.z * 16u, x2);

    pxgArenaStFloat4(accumulatedDeltaPos + vertexIndex.x * 16u, accumDelta0);
    pxgArenaStFloat4(accumulatedDeltaPos + vertexIndex.y * 16u, accumDelta1);
    pxgArenaStFloat4(accumulatedDeltaPos + vertexIndex.z * 16u, accumDelta2);

    pxgArenaStFloat4(velocities + vertexIndex.x * 16u, vel0);
    pxgArenaStFloat4(velocities + vertexIndex.y * 16u, vel1);
    pxgArenaStFloat4(velocities + vertexIndex.z * 16u, vel2);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveNonSharedTriangleEnergyLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gFEMCloths,
    uint activeFEMCloths,
    uint clothMaterials,
    float dt,
    uint partitionId,
    uint isTGS)
{
    const uint femClothId = pxgArenaU(activeFEMCloths + groupId.y * 4u);
    const PxgFEMClothWgsl shFEMCloth = pxgArenaLdFEMClothWgsl(gFEMCloths + femClothId * 400u);

    if (partitionId < shFEMCloth.mNbNonSharedTriPartitions)
    {
        const uint startInd = partitionId > 0u
            ? pxgArenaU(shFEMCloth.mNonSharedTriAccumulatedPartitionsCP + (partitionId - 1u) * 4u)
            : 0u;
        const uint endInd = pxgArenaU(shFEMCloth.mNonSharedTriAccumulatedPartitionsCP + partitionId * 4u);

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateNonSharedTriangleWgsl(shFEMCloth, shFEMCloth.mOrderedSharedTriangleLambdas,
                shFEMCloth.mOrderedNonSharedTriangleLambdas, clothMaterials, workIndex, dt, isTGS != 0u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveNonSharedTriangleEnergyClusterLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gFEMCloths,
    uint activeFEMCloths,
    uint clothMaterials,
    float dt,
    uint clusterStartId,
    uint isTGS)
{
    const uint femClothId = pxgArenaU(activeFEMCloths + groupId.y * 4u);
    const PxgFEMClothWgsl shFEMCloth = pxgArenaLdFEMClothWgsl(gFEMCloths + femClothId * 400u);

    const uint maxPartitions = pxgWgUniform(shFEMCloth.mNbNonSharedTriPartitions);
    for (uint partitionId = clusterStartId; partitionId < maxPartitions; ++partitionId)
    {
        const uint startInd = partitionId > 0u
            ? pxgArenaU(shFEMCloth.mNonSharedTriAccumulatedPartitionsCP + (partitionId - 1u) * 4u)
            : 0u;
        const uint endInd = pxgArenaU(shFEMCloth.mNonSharedTriAccumulatedPartitionsCP + partitionId * 4u);

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateNonSharedTriangleWgsl(shFEMCloth, shFEMCloth.mOrderedSharedTriangleLambdas,
                shFEMCloth.mOrderedNonSharedTriangleLambdas, clothMaterials, workIndex, dt, isTGS != 0u);

        pxgStorageGroupBarrier();
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_solveTrianglePairEnergyLaunch / ClusterLaunch, arena form.

void pxgFcBendingEnergySolvePerTrianglePairWgsl(uint orderedSharedRestBending,
    uint orderedNonSharedRestBending, uint sharedBendingLambdas, uint nonSharedBendingLambdas, inout float4 x0,
    inout float4 x1, inout float4 x2, inout float4 x3, float4 vertexReferenceCounts, float dt,
    uint trianglePairIndex, bool isSharedTrianglePartition, bool isTGS)
{
    const PxgVec3 x02 = pxgLoad3(x2 - x0);
    const PxgVec3 x03 = pxgLoad3(x3 - x0);
    const PxgVec3 x13 = pxgLoad3(x3 - x1);
    const PxgVec3 x12 = pxgLoad3(x2 - x1);
    const PxgVec3 x23 = pxgLoad3(x3 - x2);
    const float x23Len = pxgMagnitude(x23);

    if (x23Len < PXG_SC_FEMCLOTH_THRESHOLD)
        return;

    const float x23LenInv = 1.0f / x23Len;
    const PxgVec3 x23Normalized = x23 * x23LenInv;

    const uint restBase = isSharedTrianglePartition ? orderedSharedRestBending : orderedNonSharedRestBending;
    const float4 restBendingAngle_flexuralStiffness_damping =
        pxgArenaLdFloat4(restBase + trianglePairIndex * 16u);

    const float restBendingAngle = restBendingAngle_flexuralStiffness_damping.x;
    const float kInv = restBendingAngle_flexuralStiffness_damping.y;

    if (kInv <= 0.0f)
        return;

    const PxgVec3 scaledN0 = pxgCross(x02, x03);
    const PxgVec3 scaledN1 = pxgCross(x13, x12);

    const float n0LenInv = 1.0f / pxgMagnitude(scaledN0);
    const float n1LenInv = 1.0f / pxgMagnitude(scaledN1);

    const PxgVec3 n0 = scaledN0 * n0LenInv;
    const PxgVec3 n1 = scaledN1 * n1LenInv;

    const float cosAngle = pxgDot(n0, n1);
    const float sinAngle = pxgDot(pxgCross(n0, n1), x23Normalized);
    const float angle = atan2(sinAngle, cosAngle);

    float C = 0.0f;
    float alphaTilde = 0.0f;
    const float dtInv = 1.0f / dt;

    alphaTilde = kInv * dtInv * dtInv;
    C = angle - restBendingAngle;

    if (abs(C + PXG_SC_FEMCLOTH_2PI) < abs(C))
        C += PXG_SC_FEMCLOTH_2PI;
    else if (abs(C - PXG_SC_FEMCLOTH_2PI) < abs(C))
        C -= PXG_SC_FEMCLOTH_2PI;

    C = clamp(C, -PXG_SC_FEMCLOTH_HALF_PI, PXG_SC_FEMCLOTH_HALF_PI);
    const PxgVec3 temp0 = n0 * n0LenInv;
    const PxgVec3 temp1 = n1 * n1LenInv;
    const PxgVec3 dCdx0 = temp0 * (-x23Len);
    const PxgVec3 dCdx1 = temp1 * (-x23Len);
    const PxgVec3 dCdx2 = temp0 * pxgDot(x03, x23Normalized) + temp1 * pxgDot(x13, x23Normalized);
    const PxgVec3 dCdx3 = -(temp0 * pxgDot(x02, x23Normalized) + temp1 * pxgDot(x12, x23Normalized));

    float lambda = 0.0f;

    if (!isTGS)
    {
        const uint lambdaBase = isSharedTrianglePartition ? sharedBendingLambdas : nonSharedBendingLambdas;
        lambda = pxgArenaF(lambdaBase + trianglePairIndex * 4u);
    }

    const float deltaLambda = pxgFcQueryDeltaLambda4(C, dCdx0, dCdx1, dCdx2, dCdx3, alphaTilde, lambda,
        vertexReferenceCounts.x * x0.w, vertexReferenceCounts.y * x1.w, vertexReferenceCounts.z * x2.w,
        vertexReferenceCounts.w * x3.w);

    if (!isTGS)
    {
        const uint lambdaBase = isSharedTrianglePartition ? sharedBendingLambdas : nonSharedBendingLambdas;
        pxgArenaSetF(lambdaBase + trianglePairIndex * 4u, lambda + deltaLambda);
    }

    const float scale0 = vertexReferenceCounts.x * x0.w * deltaLambda;
    x0.x += scale0 * dCdx0.x;
    x0.y += scale0 * dCdx0.y;
    x0.z += scale0 * dCdx0.z;

    const float scale1 = vertexReferenceCounts.y * x1.w * deltaLambda;
    x1.x += scale1 * dCdx1.x;
    x1.y += scale1 * dCdx1.y;
    x1.z += scale1 * dCdx1.z;

    const float scale2 = vertexReferenceCounts.z * x2.w * deltaLambda;
    x2.x += scale2 * dCdx2.x;
    x2.y += scale2 * dCdx2.y;
    x2.z += scale2 * dCdx2.z;

    const float scale3 = vertexReferenceCounts.w * x3.w * deltaLambda;
    x3.x += scale3 * dCdx3.x;
    x3.y += scale3 * dCdx3.y;
    x3.z += scale3 * dCdx3.z;
}

void pxgFcClothSharedEnergySolvePerTrianglePairWgsl(uint orderedSharedRestEdge0_edge1,
    uint orderedSharedRestEdgeLength, uint sharedTriLambdas, uint nonSharedTriLambdas,
    uint orderedSharedRestBending, uint orderedNonSharedRestBending, uint sharedBendingLambdas,
    uint nonSharedBendingLambdas, inout float4 x0, inout float4 x1, inout float4 x2, inout float4 x3,
    float4 vertexReferenceCount, uint clothMaterials, float dt, uint trianglePairIndex, bool isTGS)
{
    const float4 restData0 = pxgArenaLdFloat4(orderedSharedRestEdge0_edge1 + trianglePairIndex * 16u);
    const float4 restData1 = pxgArenaLdFloat4(orderedSharedRestEdgeLength + trianglePairIndex * 16u);

    const uint globalMaterialIndex0 = uint(restData1.y);
    const uint globalMaterialIndex1 = uint(restData1.z);

    const PxgVec3 restEdge0 = pxgVec3(restData0.x, restData0.y, 0.0f);
    const PxgVec3 restEdge1 = pxgVec3(restData0.z, restData0.w, 0.0f);
    const float restSharedEdgeLength = restData1.x;

    const float det0 = restSharedEdgeLength * restEdge0.y;
    const float det1 = restSharedEdgeLength * restEdge1.y;

    if (abs(det0) > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const uint lambdaIndex = 2u * trianglePairIndex;
        const float4 QInv0 = float4(restEdge0.y, 0.0f, -restEdge0.x, restSharedEdgeLength) / det0;
        const PxsDeformableSurfaceMaterialData material0 =
            pxgFcLdDeformableSurfaceMaterialWgsl(clothMaterials + globalMaterialIndex0 * 32u);
        pxgFcMembraneEnergySolvePerTriangleWgsl(sharedTriLambdas, nonSharedTriLambdas, x2, x3, x0, dt, material0,
            QInv0, vertexReferenceCount.z, vertexReferenceCount.w, vertexReferenceCount.x, lambdaIndex, true, isTGS);
    }

    if (abs(det1) > PXG_SC_FEMCLOTH_THRESHOLD)
    {
        const uint lambdaIndex = 2u * trianglePairIndex + 1u;
        const float4 QInv1 = float4(restEdge1.y, 0.0f, -restEdge1.x, restSharedEdgeLength) / det1;
        const PxsDeformableSurfaceMaterialData material1 =
            pxgFcLdDeformableSurfaceMaterialWgsl(clothMaterials + globalMaterialIndex1 * 32u);
        pxgFcMembraneEnergySolvePerTriangleWgsl(sharedTriLambdas, nonSharedTriLambdas, x2, x3, x1, dt, material1,
            QInv1, vertexReferenceCount.z, vertexReferenceCount.w, vertexReferenceCount.y, lambdaIndex, true, isTGS);
    }

    pxgFcBendingEnergySolvePerTrianglePairWgsl(orderedSharedRestBending, orderedNonSharedRestBending,
        sharedBendingLambdas, nonSharedBendingLambdas, x0, x1, x2, x3, vertexReferenceCount, dt, trianglePairIndex,
        true, isTGS);
}

void pxgFcUpdateTrianglePairsWgsl(
    PxgFEMClothWgsl shFEMCloth, uint clothMaterials, uint workIndex, float dt, bool isShared, bool isTGS, uint predicted)
{
    uint writeIndices;
    uint triPairAccumulatedCopies;
    uint4 vertexIndex;
    uint nbTrianglePairs;

    if (isShared)
    {
        writeIndices = shFEMCloth.mSharedTriPairRemapOutputCP;
        triPairAccumulatedCopies = shFEMCloth.mSharedTriPairAccumulatedCopiesCP;
        vertexIndex = pxgArenaLdUint4(shFEMCloth.mOrderedSharedTrianglePairVertexIndices + workIndex * 16u);
        nbTrianglePairs = shFEMCloth.mNbSharedTrianglePairs;
    }
    else
    {
        writeIndices = shFEMCloth.mNonSharedTriPairRemapOutputCP;
        triPairAccumulatedCopies = shFEMCloth.mNonSharedTriPairAccumulatedCopiesCP;
        vertexIndex = pxgArenaLdUint4(shFEMCloth.mOrderedNonSharedTrianglePairVertexIndices + workIndex * 16u);
        nbTrianglePairs = shFEMCloth.mNbNonSharedTrianglePairs;
    }

    const uint curTriPairPositions = shFEMCloth.mPosition_InvMassCP;
    const uint positions = predicted != 0u ? predicted : shFEMCloth.mPosition_InvMass;

    uint vertexIndexPtr[4];
    vertexIndexPtr[0] = vertexIndex.x;
    vertexIndexPtr[1] = vertexIndex.y;
    vertexIndexPtr[2] = vertexIndex.z;
    vertexIndexPtr[3] = vertexIndex.w;

    const uint remapIndex1 = workIndex + nbTrianglePairs;
    const uint remapIndex2 = remapIndex1 + nbTrianglePairs;
    const uint remapIndex3 = remapIndex2 + nbTrianglePairs;

    float4 x0 = pxgArenaLdFloat4(curTriPairPositions + workIndex * 16u);
    float4 x1 = pxgArenaLdFloat4(curTriPairPositions + remapIndex1 * 16u);
    float4 x2 = pxgArenaLdFloat4(curTriPairPositions + remapIndex2 * 16u);
    float4 x3 = pxgArenaLdFloat4(curTriPairPositions + remapIndex3 * 16u);

    if (x0.w == 0.0f)
        x0 = pxgArenaLdFloat4(positions + vertexIndex.x * 16u);
    else
        pxgArenaSetF(curTriPairPositions + workIndex * 16u + 12u, 0.0f);

    if (x1.w == 0.0f)
        x1 = pxgArenaLdFloat4(positions + vertexIndex.y * 16u);
    else
        pxgArenaSetF(curTriPairPositions + remapIndex1 * 16u + 12u, 0.0f);

    if (x2.w == 0.0f)
        x2 = pxgArenaLdFloat4(positions + vertexIndex.z * 16u);
    else
        pxgArenaSetF(curTriPairPositions + remapIndex2 * 16u + 12u, 0.0f);

    if (x3.w == 0.0f)
        x3 = pxgArenaLdFloat4(positions + vertexIndex.w * 16u);
    else
        pxgArenaSetF(curTriPairPositions + remapIndex3 * 16u + 12u, 0.0f);

    float vertexReferenceCountPtr[4];

    for (uint i = 0u; i < 4u; ++i)
    {
        const uint vi = vertexIndexPtr[i];
        const uint triPairStartInd = vi == 0u ? 0u : pxgArenaU(triPairAccumulatedCopies + (vi - 1u) * 4u);
        const uint triPairEndInd = pxgArenaU(triPairAccumulatedCopies + vi * 4u);
        vertexReferenceCountPtr[i] = float(triPairEndInd - triPairStartInd);
    }
    const float4 vertexReferenceCounts = float4(vertexReferenceCountPtr[0], vertexReferenceCountPtr[1],
        vertexReferenceCountPtr[2], vertexReferenceCountPtr[3]);

    if (isShared)
        pxgFcClothSharedEnergySolvePerTrianglePairWgsl(shFEMCloth.mOrderedSharedRestEdge0_edge1,
            shFEMCloth.mOrderedSharedRestEdgeLength_material0_material1, shFEMCloth.mOrderedSharedTriangleLambdas,
            shFEMCloth.mOrderedNonSharedTriangleLambdas, shFEMCloth.mOrderedSharedRestBendingAngle_flexuralStiffness_damping,
            shFEMCloth.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping, shFEMCloth.mSharedBendingLambdas,
            shFEMCloth.mNonSharedBendingLambdas, x0, x1, x2, x3, vertexReferenceCounts, clothMaterials, dt, workIndex,
            isTGS);
    else
        pxgFcBendingEnergySolvePerTrianglePairWgsl(shFEMCloth.mOrderedSharedRestBendingAngle_flexuralStiffness_damping,
            shFEMCloth.mOrderedNonSharedRestBendingAngle_flexuralStiffness_damping, shFEMCloth.mSharedBendingLambdas,
            shFEMCloth.mNonSharedBendingLambdas, x0, x1, x2, x3, vertexReferenceCounts, dt, workIndex, false, isTGS);

    const uint writeIndex0 = pxgArenaU(writeIndices + workIndex * 4u);
    const uint writeIndex1 = pxgArenaU(writeIndices + remapIndex1 * 4u);
    const uint writeIndex2 = pxgArenaU(writeIndices + remapIndex2 * 4u);
    const uint writeIndex3 = pxgArenaU(writeIndices + remapIndex3 * 4u);

    pxgArenaStFloat4(curTriPairPositions + writeIndex0 * 16u, x0);
    pxgArenaStFloat4(curTriPairPositions + writeIndex1 * 16u, x1);
    pxgArenaStFloat4(curTriPairPositions + writeIndex2 * 16u, x2);
    pxgArenaStFloat4(curTriPairPositions + writeIndex3 * 16u, x3);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveTrianglePairEnergyLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gFEMCloths,
    uint activeFEMCloths,
    uint clothMaterials,
    float dt,
    uint partitionId,
    uint isSharedPartition,
    uint isTGS, uint predicted)
{
    const uint femClothId = pxgArenaU(activeFEMCloths + groupId.y * 4u);
    const PxgFEMClothWgsl shFEMCloth = pxgArenaLdFEMClothWgsl(gFEMCloths + femClothId * 400u);

    if (pxgWgUniformB(isSharedPartition == 0u && shFEMCloth.mNonSharedTriPair_hasActiveBending == 0u))
        return;

    const uint maxPartitions = pxgWgUniform(
        isSharedPartition != 0u ? shFEMCloth.mNbSharedTriPairPartitions : shFEMCloth.mNbNonSharedTriPairPartitions);

    if (partitionId < maxPartitions)
    {
        const uint accumulatedPartitions = isSharedPartition != 0u
            ? shFEMCloth.mSharedTriPairAccumulatedPartitionsCP
            : shFEMCloth.mNonSharedTriPairAccumulatedPartitionsCP;

        const uint startInd = partitionId > 0u ? pxgArenaU(accumulatedPartitions + (partitionId - 1u) * 4u) : 0u;
        const uint endInd = pxgArenaU(accumulatedPartitions + partitionId * 4u);

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateTrianglePairsWgsl(
                shFEMCloth, clothMaterials, workIndex, dt, isSharedPartition != 0u, isTGS != 0u, predicted);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void cloth_solveTrianglePairEnergyClusterLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gFEMCloths,
    uint activeFEMCloths,
    uint clothMaterials,
    float dt,
    uint firstClusterId,
    uint isSharedPartition,
    uint isTGS, uint predicted)
{
    const uint femClothId = pxgArenaU(activeFEMCloths + groupId.y * 4u);
    const PxgFEMClothWgsl shFEMCloth = pxgArenaLdFEMClothWgsl(gFEMCloths + femClothId * 400u);

    if (pxgWgUniformB(isSharedPartition == 0u && shFEMCloth.mNonSharedTriPair_hasActiveBending == 0u))
        return;

    const uint maxPartitions = pxgWgUniform(
        isSharedPartition != 0u ? shFEMCloth.mNbSharedTriPairPartitions : shFEMCloth.mNbNonSharedTriPairPartitions);
    const uint accumulatedPartitions = isSharedPartition != 0u
        ? shFEMCloth.mSharedTriPairAccumulatedPartitionsCP
        : shFEMCloth.mNonSharedTriPairAccumulatedPartitionsCP;

    for (uint partitionId = firstClusterId; partitionId < maxPartitions; ++partitionId)
    {
        const uint startInd = partitionId > 0u ? pxgArenaU(accumulatedPartitions + (partitionId - 1u) * 4u) : 0u;
        const uint endInd = pxgArenaU(accumulatedPartitions + partitionId * 4u);

        const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
            pxgFcUpdateTrianglePairsWgsl(
                shFEMCloth, clothMaterials, workIndex, dt, isSharedPartition != 0u, isTGS != 0u, predicted);

        pxgStorageGroupBarrier();
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// cloth_stepLaunch, arena form.

groupshared PxgFEMClothWgsl sClothStepDesc;
groupshared uint sClothStepBoundBase;
groupshared Atomic<uint> sClothStepInvalid;

[shader("compute")]
[numthreads(1024, 1, 1)]
void cloth_stepLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femCloths,
    uint activeId,
    float dt,
    PxgVec3 gravity,
    uint externalForcesEveryTgsIterationEnabled,
    uint adaptiveCollisionPairUpdate,
    uint forceUpdateClothContactPairs,
    uint updateContactPairs,
    uint VTContactCount,
    uint EEContactCount, uint bases, uint bounds, uint motionStride)
{
    if (groupThreadId.x == 0u)
    {
        const uint id = pxgArenaU(activeId + groupId.y * 4u);
        sClothStepDesc = pxgArenaLdFEMClothWgsl(femCloths + id * 400u);
        sClothStepBoundBase = bounds != 0u ? pxgArenaU(bases + id * 4u) : 0u;
        sClothStepInvalid.store(0u);
    }
    GroupMemoryBarrierWithGroupSync();
    const PxgFEMClothWgsl femCloth = sClothStepDesc;
    const uint nbVerts = femCloth.mNbVerts;

    const uint velocities = femCloth.mVelocity_InvMass;
    const uint positions = femCloth.mPosition_InvMass;
    const uint posDelta = femCloth.mAccumulatedDeltaPos;

    const uint prevPositionsInContactOffset = femCloth.mPrevPositionInContactOffset;
    const uint prevPositionsInRestOffset = femCloth.mPrevPositionInRestOffset;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (adaptiveCollisionPairUpdate == 0u && globalThreadIndex == 0u && groupId.y == 0u)
    {
        pxgArenaStU8(updateContactPairs, forceUpdateClothContactPairs);

        if (forceUpdateClothContactPairs != 0u)
        {
            pxgArenaSetU(VTContactCount, 0u);
            pxgArenaSetU(EEContactCount, 0u);
        }
    }

    uint invalidContact = 0u;
    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);
        const float4 tVel = pxgArenaLdFloat4(velocities + globalThreadIndex * 16u);
        const float4 tAccumDelta = pxgArenaLdFloat4(posDelta + globalThreadIndex * 16u);

        const float4 prevPosInContactOffset4 = pxgArenaLdFloat4(prevPositionsInContactOffset + globalThreadIndex * 16u);

        const float isPrevPosSet = prevPosInContactOffset4.w;
        const PxgVec3 prevPosInContactOffset = pxgLoad3(prevPosInContactOffset4);

        PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);
        PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);
        PxgVec3 accumDelta = pxgVec3(tAccumDelta.x, tAccumDelta.y, tAccumDelta.z);

        if (externalForcesEveryTgsIterationEnabled != 0u)
        {
            if (tPos.w != 0.0f)
            {
                if ((femCloth.mActorFlags & PXG_SC_ACTOR_DISABLE_GRAVITY) == 0u)
                    vel += gravity * dt;

                const float velocityDamping = femCloth.mLinearDamping;
                const float damping = 1.0f - min(1.0f, velocityDamping * dt);

                vel = vel * damping;
            }
        }

        if (motionStride == 1u && bounds != 0u && tPos.w > 0.0f)
        {
            const float limitSq = pxgArenaF(bounds + (sClothStepBoundBase + globalThreadIndex) * 4u);
            const float motionSq = pxgMagnitudeSquared(vel) * dt * dt;
            if (motionSq > limitSq) vel = vel * sqrt(limitSq / motionSq);
        }
        else if (bounds != 0u && tPos.w > 0.0f)
        {
            const float3 motion = float3(vel.x, vel.y, vel.z) * dt;
            const float3 admitted = pxgFoldMotion(bounds, sClothStepBoundBase + globalThreadIndex, motion);
            vel += pxgVec3(admitted.x - motion.x, admitted.y - motion.y, admitted.z - motion.z) * (1.0f / dt);
        }
        const PxgVec3 delta = vel * dt;
        pos += delta;
        accumDelta += delta;

        if (femCloth.mMaxLinearVelocity < PXG_SC_MAX_REAL)
        {
            const float invDt = 1.0f / dt;
            const PxgVec3 prevPosInRestOffset = pxgLoad3(pxgArenaLdFloat4(prevPositionsInRestOffset + globalThreadIndex * 16u));

            const float maxDistance = (femCloth.mMaxLinearVelocity < 0.0f)
                ? 0.8f * femCloth.mRestDistance
                : femCloth.mMaxLinearVelocity * dt;
            const float maxDistanceSq = maxDistance * maxDistance;

            const PxgVec3 trajectory = pos - prevPosInRestOffset;
            const float displacementSq = pxgMagnitudeSquared(trajectory);

            if (isPrevPosSet == 1.0f && displacementSq > maxDistanceSq)
            {
                const float correctionScale = sqrt(maxDistanceSq / displacementSq);
                PxgVec3 correction = trajectory * (correctionScale - 1.0f);

                pos += correction;
                accumDelta += correction;

                correction = correction * invDt;
                vel += correction;
            }
        }

        float4 pos4 = float4(pos.x, pos.y, pos.z, tPos.w);

        pxgArenaStFloat4(positions + globalThreadIndex * 16u, pos4);
        pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tVel.w));
        pxgArenaStFloat4(posDelta + globalThreadIndex * 16u, float4(accumDelta.x, accumDelta.y, accumDelta.z, tAccumDelta.w));

        pxgArenaStFloat4(prevPositionsInRestOffset + globalThreadIndex * 16u, pos4);
        if (forceUpdateClothContactPairs != 0u)
        {
            pos4.w = 1.0f;
            pxgArenaStFloat4(prevPositionsInContactOffset + globalThreadIndex * 16u, pos4);
        }

        if (adaptiveCollisionPairUpdate != 0u)
        {
            if (isPrevPosSet == 1.0f)
            {
                const float deltaSq = pxgMagnitudeSquared(pos - prevPosInContactOffset);
                if (deltaSq > femCloth.mOriginalContactOffset * femCloth.mOriginalContactOffset)
                    invalidContact = 1u;
            }
            else
            {
                invalidContact = 1u;
            }
        }
    }

    if (adaptiveCollisionPairUpdate != 0u)
    {
        if (invalidContact != 0u)
            sClothStepInvalid.or(1u);
        GroupMemoryBarrierWithGroupSync();
        if (groupThreadId.x == 0u && sClothStepInvalid.load() != 0u)
            pxgArenaStU8(updateContactPairs, 1u);
    }
}
#endif

#endif

// Hierarchical XPBD initial iterate, in the same TGS substep as the fine
// membrane. A row is the tensile part of a straight, equal-width strip:
// compliance adds in series, and the chord is a lower bound on arc length.
// Symmetric degree weights conserve pair momentum. Positions/velocities
// are published only by the usual, OGC-bounded triangle-pair reduction.
[shader("compute")]
[numthreads(256, 1, 1)]
void cloth_ogcMembranePredictLaunch(uint3 tid : SV_DispatchThreadID,
#if PXG_WGSL
    uint cloths, uint active, uint materials, float dt, uint stencil, uint level, uint predicted, uint shellBounds)
#else
    PxgFEMCloth* cloths, uint* active, PxsDeformableSurfaceMaterialData* materials,
    float dt, uint2* stencil, uint level, float4* predicted, uint* shellBounds)
#endif
{
    const uint v = tid.x;
#if PXG_WGSL
    const PxgFEMClothWgsl fc = pxgArenaLdFEMClothWgsl(cloths + pxgArenaU(active)*400u);
    if (v >= fc.mNbVerts) return;
    const uint handle = uint(pxgArenaLdU16(fc.mMaterialIndices));
    const PxsDeformableSurfaceMaterialData mat = pxgFcLdDeformableSurfaceMaterialWgsl(materials + 32u*handle);
    const float4 x = pxgArenaLdFloat4(fc.mPosition_InvMass + 16u*v);
    const float3 r = pxgArenaLdFloat4(fc.mRestPosition + 16u*v).xyz;
    const uint base = stencil + (level*fc.mNbVerts+v)*8u;
    const uint2 row = uint2(pxgArenaU(base), pxgArenaU(base+4u));
#else
    PxgFEMCloth* fc = &cloths[active[0]];
    if (v >= fc->mNbVerts) return;
    const PxsDeformableSurfaceMaterialData mat = materials[fc->mMaterialIndices[0]];
    const float4 x = fc->mPosition_InvMass[v];
    const float3 r = fc->mRestPosition[v].xyz;
    const uint2 row = stencil[level*fc->mNbVerts+v];
#endif
    const float stiffness = mat.youngs * mat.thickness;
    float3 dx = float3(0.0f);
    if (x.w > 0.0f && stiffness > 0.0f)
    {
        const float span = float(2u << level);
        const float alpha = span / (stiffness*dt*dt);
        for (uint j = row.x; j < row.x+row.y; ++j)
        {
#if PXG_WGSL
            const uint u = pxgArenaU(stencil+8u*j);
            const float weight = pxgArenaF(stencil+8u*j+4u);
            const float4 y = pxgArenaLdFloat4(fc.mPosition_InvMass+16u*u);
            const float3 q = pxgArenaLdFloat4(fc.mRestPosition+16u*u).xyz;
#else
            const uint u = stencil[j].x;
            const float weight = asfloat(stencil[j].y);
            const float4 y = fc->mPosition_InvMass[u];
            const float3 q = fc->mRestPosition[u].xyz;
#endif
            const float3 chord = y.xyz-x.xyz;
            const float dist = length(chord);
            const float rest = length(q-r);
            if (dist > rest)
                dx += chord * (weight*x.w*(dist-rest)/(dist*(x.w+y.w+alpha)));
        }
        // Prolong the chord extension as strain per fine edge. Overlap
        // weights partition the rows, but the extension itself sums over
        // span edges. Applying that sum at either end overdrives recoil.
        dx /= span;
    }
    // The fine pair solve reads all four predicted corners. Admit the
    // coarse iterate to the same substep limits as the predictor and final
    // reduction, so a blocked corner cannot pull its neighbors through it.
#if PXG_WGSL
    const float3 motion = pxgArenaLdFloat4(fc.mVelocity_InvMass + 16u*v).xyz * dt;
#else
    const float3 motion = fc->mVelocity_InvMass[v].xyz * dt;
#endif
    const float3 trial = motion + dx;
    if (x.w > 0.0f) dx += pxgFoldMotion(shellBounds, v, trial) - trial;
#if PXG_WGSL
    pxgArenaStFloat4(predicted+16u*v, float4(x.xyz+dx, x.w));
#else
    predicted[v] = float4(x.xyz+dx, x.w);
#endif
}
