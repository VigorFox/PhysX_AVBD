// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang translation of gpusimulationcontroller/src/CUDA/softBodyGM.cu
// (26 entry points).
//
// Portability notes:
//   * `__shared__ __align__(16) char tSoftbody[sizeof(PxgSoftBody)]` plus
//     `blockCopy` becomes a file-scope `groupshared PxgSoftBody` and a plain
//     struct assignment (same bytes); Slang cannot take a general pointer into
//     `groupshared` memory.
//   * `__syncwarp()` becomes `GroupMemoryBarrier()`. Every use below orders
//     thread-private pointer arrays, so a fence is sufficient and no
//     execution barrier is required.
//   * `warpReduction<MaxOpFloat>` / `__any_sync` / `__ballot_sync` /
//     `atomicOr` / `AtomicMax` become `pxgWarpReductionMax` / `pxgAny` /
//     `pxgBallot` / `InterlockedOr` / `pxgAtomicMaxFloat`.
//   * `bool*` vertex flags are `uint8_t*` (Slang `bool` is 4 bytes).
//   * `PxMat33` / `PxVec3` / `PxQuat` / `PxSpatialMatrix` are the shared
//     `Pxg*` mirrors; `PxMat33::operator()` is `pxgGet(column(j), i)`.

#ifndef PXG_SC_SOFTBODY_SLANG_H
#define PXG_SC_SOFTBODY_SLANG_H

#include "pxg_sc_descs_softbody.slang"

// Removed groupshared PxgSoftBody pxgScSbSoftbody to avoid Workgroup PSB pointers.
groupshared float pxgScSbMaxMagnitudeVelSq[32];
groupshared uint pxgScSbIsAwake[PXG_SC_SB_NUM_WARPS_PREINTEGRATION];
groupshared uint pxgScSbSleepMasks[PXG_SC_SB_NUM_WARPS_PREINTEGRATION];

// softBodyGM.cu: tets5PerVoxel / tets6PerVoxel
static const uint pxgScSbTets6PerVoxel[24] = {0u, 1u, 6u, 2u, 0u, 1u, 4u, 6u, 1u, 4u, 6u, 5u,
    1u, 2u, 3u, 6u, 1u, 3u, 7u, 6u, 1u, 5u, 6u, 7u};

static const uint pxgScSbTets5PerVoxel[40] = {0u, 6u, 3u, 5u, 0u, 1u, 5u, 3u, 6u, 7u, 3u, 5u, 4u, 5u,
    6u, 0u, 2u, 3u, 0u, 6u, 1u, 7u, 4u, 2u, 1u, 0u, 2u, 4u, 7u, 6u, 4u, 2u, 5u, 4u, 1u, 7u, 3u, 2u, 7u,
    1u};

// ---------------------------------------------------------------------------
// Small PxgMat33 / PxgVec3 helpers the reference gets from PxMat33.h.

PxgMat33 pxgSbMat33Zero()
{
    return pxgMat33(pxgVec3(0.0f, 0.0f, 0.0f), pxgVec3(0.0f, 0.0f, 0.0f), pxgVec3(0.0f, 0.0f, 0.0f));
}

float pxgSbMat33Elem(PxgMat33 m, uint i, uint j) { return pxgGet(pxgSbMat33Column(m, j), i); }

bool pxgSbVec3IsZero(PxgVec3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }

PxgVec3 pxgSbVec3Sum(PxgMat33 m) { return m.column0 + m.column1 + m.column2; }

// ---------------------------------------------------------------------------
// sb_gm_preIntegrateLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 32, 1)]
void sb_gm_preIntegrateLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, uint* activeId, PxgVec3 gravity, float dt, bool isTGS,
    float* speculativeCCDContactOffset, bool externalForcesEveryTgsIterationEnabled)
{
    const uint id = activeId[groupId.y];
    PxgSoftBody softbody = softbodies[id];

    const uint nbVerts = softbody.mNumVertsGM;
    float4* positions = softbody.mSimPosition_InvMass;
    float4* velocities = softbody.mSimVelocity_InvMass;
    uint8_t* vertsDeformed = softbody.mVertsAreDeformed;
    uint8_t* vertsCanNotDeform = softbody.mVertsCanNotDeform;

    float4* posDelta = softbody.mSimDeltaPos;

    const uint threadIdxInWarp = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;

    const uint globalThreadIndex =
        threadIdxInWarp + PXG_WARP_SIZE * warpIndex + blockDimX * 32u * groupId.x;

    if (globalThreadIndex == 0u)
        softbodies[id].mAwake = 0u;

    float maxMagVelSq = 0.0f;

    if ((uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_KINEMATIC) != 0u)
    {
        float4* kinematicTargets = softbody.mSimKinematicTarget;

        if (globalThreadIndex < nbVerts && kinematicTargets != (float4*)0)
        {
            const float4 tPos = positions[globalThreadIndex];
            const PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);
            const float4 tKinematicPos = kinematicTargets[globalThreadIndex];
            const PxgVec3 kinematicPos = pxgVec3(tKinematicPos.x, tKinematicPos.y, tKinematicPos.z);

            const PxgVec3 delta = kinematicPos - pos;
            posDelta[globalThreadIndex] = float4(delta.x, delta.y, delta.z, tPos.w);

            positions[globalThreadIndex] = tKinematicPos;

            const float4 tVel = velocities[globalThreadIndex];
            PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);
            vel += delta / dt;

            velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, 0.0f);

            vertsDeformed[globalThreadIndex] = 0u;
            vertsCanNotDeform[globalThreadIndex] = 0u;

            maxMagVelSq = pxgMagnitudeSquared(vel);
        }
    }
    else
    {
        if (globalThreadIndex < nbVerts)
        {
            float4 tPos = positions[globalThreadIndex];
            PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);
            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

            bool kinematic = false;
            if ((uint(softbody.mVolumeFlags) & PXG_SC_SB_VOLUME_PARTIALLY_KINEMATIC) != 0u)
            {
                float4* kinematicTargets = softbody.mSimKinematicTarget;
                if (kinematicTargets != (float4*)0)
                {
                    const float4 tKinematicPos = kinematicTargets[globalThreadIndex];
                    if (tKinematicPos.w == 0.0f)
                    {
                        const PxgVec3 kinematicPos = pxgVec3(tKinematicPos.x, tKinematicPos.y, tKinematicPos.z);
                        vel = (kinematicPos - oldPos) / dt;
                        kinematic = true;
                        tPos.w = 0.0f;
                    }
                }
            }

            if (tPos.w != 0.0f && !kinematic)
            {
                const float4 oldVel = velocities[globalThreadIndex];
                vel = pxgVec3(oldVel.x, oldVel.y, oldVel.z);
                if (!externalForcesEveryTgsIterationEnabled)
                {
                    if ((uint(softbody.mActorFlags) & PXG_SC_SB_ACTOR_DISABLE_GRAVITY) == 0u)
                        vel += gravity * dt;

                    const float damping = 1.0f - min(dt * softbody.mLinearDamping, 1.0f);
                    vel *= damping;
                }
            }

            // Max velocity clamping
            const float maxVel = softbody.mMaxLinearVelocity;
            const float velMagSq = pxgMagnitudeSquared(vel);

            vel = (maxVel != PXG_SC_SB_MAX_F32 && maxVel * maxVel < velMagSq) ? maxVel / sqrt(velMagSq) * vel : vel;

            PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);
            if (!isTGS)
                delta += vel * dt;

            const PxgVec3 pos = oldPos + delta;
            // The positions are still when gravity is applied every substep such
            // that refit bounds of the bvh and the following collision detection
            // don't miss potential contacts towards the end of the time step.
            positions[globalThreadIndex] = float4(pos.x, pos.y, pos.z, tPos.w);

            velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, tPos.w);

            posDelta[globalThreadIndex] = float4(delta.x, delta.y, delta.z, tPos.w);

            vertsDeformed[globalThreadIndex] = 0u;
            vertsCanNotDeform[globalThreadIndex] = 0u;

            maxMagVelSq = pxgMagnitudeSquared(vel);
        }
    }

    pxgScSbMaxMagnitudeVelSq[warpIndex] = pxgWarpReductionMax(maxMagVelSq);

    GroupMemoryBarrierWithGroupSync();

    // max vert vel in a block (always computed so deferred/pipelined broadphase
    // refit can pad outer AABBs even when speculative CCD is disabled)
    if (warpIndex == 0u)
    {
        float maxMagInBlock = pxgWarpReductionMax(pxgScSbMaxMagnitudeVelSq[threadIdxInWarp]);

        if (threadIdxInWarp == 0u)
        {
            maxMagInBlock = sqrt(maxMagInBlock) * dt;
            pxgAtomicMaxFloat(&speculativeCCDContactOffset[id], maxMagInBlock);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_stepSoftbodyLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_stepSoftbodyLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, uint* activeId, float dt, PxgVec3 gravity,
    bool externalForcesEveryTgsIterationEnabled)
{
    const uint id = activeId[groupId.y];
    PxgSoftBody softbody = softbodies[id];

    const uint nbVerts = softbody.mNumVertsGM;
    float4* velocities = softbody.mSimVelocity_InvMass;
    float4* positions = softbody.mSimPosition_InvMass;

    float4* posDelta = softbody.mSimDeltaPos;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = positions[globalThreadIndex];
        const float4 pDelta = posDelta[globalThreadIndex];
        const float4 v = velocities[globalThreadIndex];
        PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);
        const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);
        vel = pxgVec3(v.x, v.y, v.z);

        if (externalForcesEveryTgsIterationEnabled)
        {
            if (tPos.w != 0.0f)
            {
                if ((uint(softbody.mActorFlags) & PXG_SC_SB_ACTOR_DISABLE_GRAVITY) == 0u)
                    vel += gravity * dt;

                const float damping = 1.0f - min(dt * softbody.mLinearDamping, 1.0f);
                vel *= damping;
            }

            // Max velocity clamping
            const float maxVel = softbody.mMaxLinearVelocity;
            const float velMagSq = pxgMagnitudeSquared(vel);
            vel = (maxVel != PXG_SC_SB_MAX_F32 && maxVel * maxVel < velMagSq) ? maxVel / sqrt(velMagSq) * vel : vel;

            velocities[globalThreadIndex] = float4(vel.x, vel.y, vel.z, v.w);
        }

        const PxgVec3 delta = vel * dt;

        const PxgVec3 pos = oldPos + delta;
        positions[globalThreadIndex] = float4(pos.x, pos.y, pos.z, tPos.w);
        posDelta[globalThreadIndex] = float4(pDelta.x + delta.x, pDelta.y + delta.y, pDelta.z + delta.z, tPos.w);
    }
}
#endif

// ---------------------------------------------------------------------------
// computeGMTetrahedronRotations / computeSimTetrahedronRotations /
// computeTetrahedronRotations

void pxgSbComputeGMTetrahedronRotations(PxgVec3 u1, PxgVec3 u2, PxgVec3 u3, PxgMat33 Qinv, inout PxgQuat q,
    bool isFirstIteration)
{
    // compute displacement field
    const PxgMat33 P = pxgSbMat33(u1, u2, u3);

    const PxgMat33 F = pxgMat33Multiply(P, Qinv);
    const uint iters = isFirstIteration ? 100u : 4u;
    pxgSbExtractRotation(F, q, int(iters));
}

void pxgSbComputeSimTetrahedronRotations(uint4* tetmeshTetIndices, uint tetrahedronIdx, float4* tetmeshVerts,
    PxgMat33Block* restPoses, float4* tetRotations, PxgQuat initialRotation)
{
    const uint4 tetInd = tetmeshTetIndices[tetrahedronIdx];
    const float4 v0 = tetmeshVerts[tetInd.x];
    const float4 v1 = tetmeshVerts[tetInd.y];
    const float4 v2 = tetmeshVerts[tetInd.z];
    const float4 v3 = tetmeshVerts[tetInd.w];

    // compute displacement field
    const PxgVec3 u1 = pxgLoad3(v1 - v0);
    const PxgVec3 u2 = pxgLoad3(v2 - v0);
    const PxgVec3 u3 = pxgLoad3(v3 - v0);

    // load rest pose
    PxgMat33 Qinv;
    pxgLoadPxMat33(restPoses[tetrahedronIdx / 32u], tetrahedronIdx & 31u, Qinv);

    const PxgMat33 P = pxgSbMat33(u1, u2, u3);

    // calculate deformation gradient
    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    // Co-rotational strain
    const float4 tetR = tetRotations[tetrahedronIdx];

    PxgQuat q = pxgQuat(tetR.x, tetR.y, tetR.z, tetR.w);

    // initialize to identity quat if this is the first iteration (zero initialized memory)
    if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
        q = initialRotation;

    pxgSbExtractRotation(F, q, 100);

    tetRotations[tetrahedronIdx] = float4(q.x, q.y, q.z, q.w);
}

void pxgSbComputeTetrahedronRotations(uint4* tetmeshTetIndices, uint tetrahedronIdx, float4* tetmeshVerts,
    PxgMat33* restPoses, float4* tetRotations, PxgQuat initialRotation)
{
    const uint4 tetInd = tetmeshTetIndices[tetrahedronIdx];
    const float4 v0 = tetmeshVerts[tetInd.x];
    const float4 v1 = tetmeshVerts[tetInd.y];
    const float4 v2 = tetmeshVerts[tetInd.z];
    const float4 v3 = tetmeshVerts[tetInd.w];

    // compute displacement field
    const PxgVec3 u1 = pxgLoad3(v1 - v0);
    const PxgVec3 u2 = pxgLoad3(v2 - v0);
    const PxgVec3 u3 = pxgLoad3(v3 - v0);

    // load rest pose
    const PxgMat33 Qinv = restPoses[tetrahedronIdx];

    const PxgMat33 P = pxgSbMat33(u1, u2, u3);

    // calculate deformation gradient
    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    // Co-rotational strain
    const float4 tetR = tetRotations[tetrahedronIdx];

    PxgQuat q = pxgQuat(tetR.x, tetR.y, tetR.z, tetR.w);

    // initialize to identity quat if this is the first iteration (zero initialized memory)
    if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
        q = initialRotation;

    pxgSbExtractRotation(F, q, 100);

    tetRotations[tetrahedronIdx] = float4(q.x, q.y, q.z, q.w);
}

// ---------------------------------------------------------------------------
// sb_gm_updateTetrahedraRotationsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_gm_updateTetrahedraRotationsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTetsGM;

    if (tetrahedronIdx < nbTets)
    {
        const PxgQuat initialRotation = softbody.mInitialRotation;
        uint4* tetIndicesGM = softbody.mSimTetIndices;
        float4* vertsGM = softbody.mSimPosition_InvMass;

        PxgMat33Block* restPosesGM = softbody.mSimTetraRestPoses;
        // this is a quaternion
        float4* tetRotationsGM = softbody.mSimTetraRotations;

        pxgSbComputeSimTetrahedronRotations(tetIndicesGM, tetrahedronIdx, vertsGM, restPosesGM, tetRotationsGM,
            initialRotation);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_updateTetrahedraRotationsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_updateTetrahedraRotationsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTets;

    // If we don't need stress tensors, we don't need to compute the tet rotations.
    if ((uint(softbody.mVolumeFlags) & PXG_SC_SB_VOLUME_COMPUTE_STRESS_TENSOR) != 0u ||
        (uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_DISABLE_SELF_COLLISION) == 0u)
    {
        if (tetrahedronIdx < nbTets)
        {
            const PxgQuat initialRotation = softbody.mInitialRotation;

            uint4* tetIndices = softbody.mTetIndices;
            float4* verts = softbody.mPosition_InvMass;

            PxgMat33* restPoses = softbody.mTetraRestPoses;
            // this is a quaternion
            float4* tetRotations = softbody.mTetraRotations;

            pxgSbComputeTetrahedronRotations(tetIndices, tetrahedronIdx, verts, restPoses, tetRotations,
                initialRotation);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// Compliance / strain helpers.

float pxgSbEvalStiffnessMatrix6x6(uint row, uint col, float invE, float nu)
{
    float result = 0.0f;
    if (row == col)
    {
        result = invE;
        if (row >= 3u)
            result *= 1.0f + nu;
    }
    else if (row < 3u && col < 3u)
        result = -invE * nu;
    return result;
}

float pxgSbMultiplyStrainByCompliance(float invE, float nu, int strainIndex, PxgSpatialVector lambda)
{
    return lambda.top.x * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 0u, invE, nu) +
        lambda.top.y * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 1u, invE, nu) +
        lambda.top.z * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 2u, invE, nu) +
        lambda.bottom.x * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 3u, invE, nu) +
        lambda.bottom.y * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 4u, invE, nu) +
        lambda.bottom.z * pxgSbEvalStiffnessMatrix6x6(uint(strainIndex), 5u, invE, nu);
}

// compute dC/dx = dF/dx:dC/dF, where x: x0, x1, x2, x3, C: constraint,
// F: deformation gradient, DmInv: inverse of rest pos matrix Dm, where
// F*Ds = Dm.
void pxgSbComputeDCdx(out PxgVec3 dCdx1, out PxgVec3 dCdx2, out PxgVec3 dCdx3, PxgMat33 dCdF, PxgMat33 DmInv)
{
    // row vectors of DmInv
    const PxgVec3 r0 = pxgVec3(DmInv.column0.x, DmInv.column1.x, DmInv.column2.x);
    const PxgVec3 r1 = pxgVec3(DmInv.column0.y, DmInv.column1.y, DmInv.column2.y);
    const PxgVec3 r2 = pxgVec3(DmInv.column0.z, DmInv.column1.z, DmInv.column2.z);

    // row vectors of dCdF
    const PxgVec3 p0 = pxgVec3(dCdF.column0.x, dCdF.column1.x, dCdF.column2.x);
    const PxgVec3 p1 = pxgVec3(dCdF.column0.y, dCdF.column1.y, dCdF.column2.y);
    const PxgVec3 p2 = pxgVec3(dCdF.column0.z, dCdF.column1.z, dCdF.column2.z);

    dCdx1 = pxgVec3(pxgDot(r0, p0), pxgDot(r0, p1), pxgDot(r0, p2));
    dCdx2 = pxgVec3(pxgDot(r1, p0), pxgDot(r1, p1), pxgDot(r1, p2));
    dCdx3 = pxgVec3(pxgDot(r2, p0), pxgDot(r2, p1), pxgDot(r2, p2));

    // dCdx0 = -dCdx1 - dCdx2 - dCdx3
}

// compute deltaLambda * gradC
void pxgSbComputeDeltaLambdaXgradC(inout PxgMat33 deltaLambdaXgradC, inout float lambda, float C, PxgMat33 dCdF,
    PxgMat33 DmInv, float4 v0, float4 v1, float4 v2, float4 v3, float alphaTilde, float dtInv, float damping)
{
    PxgVec3 dCdx1;
    PxgVec3 dCdx2;
    PxgVec3 dCdx3;
    pxgSbComputeDCdx(dCdx1, dCdx2, dCdx3, dCdF, DmInv);

    const PxgVec3 dCdx0 = -dCdx1 - dCdx2 - dCdx3;
    float deltaLambda;

    if (damping == 0.0f) // no damping
    {
        const float denom = pxgMagnitudeSquared(dCdx0) * v0.w + pxgMagnitudeSquared(dCdx1) * v1.w +
            pxgMagnitudeSquared(dCdx2) * v2.w + pxgMagnitudeSquared(dCdx3) * v3.w + alphaTilde;
        if (abs(denom) < 1.0e-15f)
            return;

        deltaLambda = (-C - alphaTilde * lambda) / denom;
    }
    else
    {
        const float denom = (1.0f + damping * dtInv) *
                (pxgMagnitudeSquared(dCdx0) * v0.w + pxgMagnitudeSquared(dCdx1) * v1.w +
                    pxgMagnitudeSquared(dCdx2) * v2.w + pxgMagnitudeSquared(dCdx3) * v3.w) +
            alphaTilde;

        if (abs(denom) < 1.0e-15f)
        {
            deltaLambdaXgradC = pxgSbMat33Zero();
            return;
        }

        deltaLambda = (-C - alphaTilde * lambda -
                          damping * (pxgDot(dCdx0, pxgLoad3(v0)) + pxgDot(dCdx1, pxgLoad3(v1)) +
                                        pxgDot(dCdx2, pxgLoad3(v2)) + pxgDot(dCdx3, pxgLoad3(v3)))) /
            denom;
    }

    lambda += deltaLambda;

    // return: deltaLambda * dCdx
    deltaLambdaXgradC.column0 += deltaLambda * dCdx1;
    deltaLambdaXgradC.column1 += deltaLambda * dCdx2;
    deltaLambdaXgradC.column2 += deltaLambda * dCdx3;
}

float pxgSbComputeLambdaWithCompliance(PxgMat33 G, PxgMat33 E, PxgSpatialVector totalLambda, float gamma,
    float scale, float invE, float nu, float invDtSq, uint indexA, uint indexB, int strainIndex)
{
    return -(pxgSbMat33Elem(G, indexA, indexB) +
               invDtSq * pxgSbMultiplyStrainByCompliance(invE, nu, strainIndex, totalLambda) +
               gamma * pxgSbMat33Elem(E, indexA, indexB)) *
        scale;
}

float pxgSbComputeLambda(PxgMat33 G, PxgMat33 E, float gamma, float scale, float invDtSq, uint indexA,
    uint indexB)
{
    return -(pxgSbMat33Elem(G, indexA, indexB) + gamma * pxgSbMat33Elem(E, indexA, indexB)) * scale;
}

PxgMat33 pxgSbVolumeSolve(PxgMat33 P, float4 v0, float4 v1, float4 v2, float4 v3, float invDtSq, PxgMat33 Qinv,
    bool isTGS, float volumeLambda)
{
    const float det = pxgSbMat33Determinant(Qinv);
    const float volume = 1.0f / (6.0f * det);

    const float alphaTilde = (volumeLambda == 0.0f) ? 0.0f : 1.0f / (volumeLambda * volume * invDtSq);

    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    const PxgVec3 g0 = pxgCross(F.column1, F.column2);
    const PxgVec3 g1 = pxgCross(F.column2, F.column0);
    const PxgVec3 g2 = pxgCross(F.column0, F.column1);

    const PxgVec3 grad1 = g0 * Qinv.column0.x + g1 * Qinv.column1.x + g2 * Qinv.column2.x;
    const PxgVec3 grad2 = g0 * Qinv.column0.y + g1 * Qinv.column1.y + g2 * Qinv.column2.y;
    const PxgVec3 grad3 = g0 * Qinv.column0.z + g1 * Qinv.column1.z + g2 * Qinv.column2.z;
    const PxgVec3 grad0 = -grad1 - grad2 - grad3;

    const float detF = pxgDot(g2, F.column2);

    const float C = (detF - 1.0f);

    const float w = pxgMagnitudeSquared(grad0) * v0.w + pxgMagnitudeSquared(grad1) * v1.w +
        pxgMagnitudeSquared(grad2) * v2.w + pxgMagnitudeSquared(grad3) * v3.w;

    const float dlambda = -C / (w + alphaTilde);

    return pxgSbMat33(grad1 * dlambda, grad2 * dlambda, grad3 * dlambda);
}

PxgMat33 pxgSbTetrahedronsSolveInnerNeoHookean(PxgMat33 P, float4 v0, float4 v1, float4 v2, float4 v3,
    inout PxgSoftBody shSoftbody, float invDtSq, float invDt, uint workIndex, PxgMat33 Qinv, bool isTGS,
    float invE)
{
    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    const PxgVec3 g1 =
        F.column0 * 2.0f * Qinv.column0.x + F.column1 * 2.0f * Qinv.column1.x + F.column2 * 2.0f * Qinv.column2.x;

    const PxgVec3 g2 =
        F.column0 * 2.0f * Qinv.column0.y + F.column1 * 2.0f * Qinv.column1.y + F.column2 * 2.0f * Qinv.column2.y;

    const PxgVec3 g3 =
        F.column0 * 2.0f * Qinv.column0.z + F.column1 * 2.0f * Qinv.column1.z + F.column2 * 2.0f * Qinv.column2.z;

    const float C =
        pxgMagnitudeSquared(F.column0) + pxgMagnitudeSquared(F.column1) + pxgMagnitudeSquared(F.column2) - 3.0f;

    const PxgVec3 g0 = -g1 - g2 - g3;

    const float w = pxgMagnitudeSquared(g0) * v0.w + pxgMagnitudeSquared(g1) * v1.w +
        pxgMagnitudeSquared(g2) * v2.w + pxgMagnitudeSquared(g3) * v3.w;

    // use the first element which for linear isotropic materials is a rough
    // average of compliance (see XPD); invE is 1.0/youngs.
    const float alpha = invDtSq * invE;
    float dlambda;

    if (!isTGS)
    {
        float2 totalLambda = shSoftbody.mSimTetraMultipliers[workIndex / 32u].mbyz[workIndex & 31u];

        dlambda = -(C + alpha * totalLambda.x) / (w + alpha);

        totalLambda.x += dlambda;
        shSoftbody.mSimTetraMultipliers[workIndex / 32u].mbyz[workIndex & 31u] = totalLambda;
    }
    else
    {
        dlambda = -C / (w + alpha);
    }

    return pxgSbMat33(g1 * dlambda, g2 * dlambda, g3 * dlambda);
}

// ARAP: C = Sqrt(||F - R||_F^2)
void pxgSbARAPConstraint(inout PxgMat33 deltaLambdaXgradC, inout float lambda, float4 v0, float4 v1, float4 v2,
    float4 v3, PxgQuat tetR, PxgMat33 F, float dtInv, PxgMat33 DmInv, float alphaTilde, float damping)
{
    const PxgMat33 R = pxgMat33FromQuat(tetR);
    PxgMat33 tensor = F - R;

    const float ARAP_C = sqrt(pxgDot(tensor.column0, tensor.column0) + pxgDot(tensor.column1, tensor.column1) +
        pxgDot(tensor.column2, tensor.column2) + PXG_SC_SB_ARAP_EPSILON);

    tensor *= (1.0f / ARAP_C); // dCdF
    pxgSbComputeDeltaLambdaXgradC(deltaLambdaXgradC, lambda, ARAP_C, tensor, DmInv, v0, v1, v2, v3, alphaTilde,
        dtInv, damping);
}

// trace(S - I): C = tr(S - I), F = RS
void pxgSbTraceSMinusIConstraint(inout PxgMat33 deltaLambdaXgradC, inout float lambda, float4 v0, float4 v1,
    float4 v2, float4 v3, PxgQuat tetR, PxgMat33 F, float invDt, PxgMat33 DmInv, float alphaTilde, float damping)
{
    const PxgMat33 R = pxgMat33FromQuat(tetR);
    const PxgMat33 S = pxgMat33Multiply(pxgMat33Transpose(R), F);

    const float C = S.column0.x + S.column1.y + S.column2.z - 3.0f;

    // dCdF = R;
    pxgSbComputeDeltaLambdaXgradC(deltaLambdaXgradC, lambda, C, R, DmInv, v0, v1, v2, v3, alphaTilde, invDt,
        damping);
}

// volume preservation: C = (J - 1), where J is det(F).
void pxgSbVolumeConstraint(inout PxgMat33 deltaLambdaXgradC, inout float lambda, float4 v0, float4 v1, float4 v2,
    float4 v3, PxgMat33 F, float invDt, PxgMat33 DmInv, float alphaTilde, float damping)
{
    const float detF = pxgSbMat33Determinant(F);
    const float C = detF - 1.0f;
    const PxgMat33 dCdF = pxgSbMat33(pxgCross(F.column1, F.column2), pxgCross(F.column2, F.column0),
        pxgCross(F.column0, F.column1));

    pxgSbComputeDeltaLambdaXgradC(deltaLambdaXgradC, lambda, C, dCdF, DmInv, v0, v1, v2, v3, alphaTilde, invDt,
        damping);
}

PxgMat33 pxgSbTetrahedronsSolveInner(PxgMat33 P, float4 v0, float4 v1, float4 v2, float4 v3,
    inout PxgSoftBody shSoftbody, float invDtSq, float invDt, uint workIndex, PxgMat33 Qinv,
    PxgMat33 RTranspose, bool isTGS, PxsDeformableVolumeMaterialDataSB material)
{
    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    // recover the original tet volume from inverse rest pose
    const float det = pxgSbMat33Determinant(Qinv);
    const float volume = 1.0f / (6.0f * det);
    const float volumeSqrt = sqrt(volume);

    // Cauchy strain tensor
    PxgMat33 G = (F + pxgMat33Transpose(F)) * 0.5f;
    G.column0.x -= 1.0f;
    G.column1.y -= 1.0f;
    G.column2.z -= 1.0f;

    // convert from strain energy density to integral over volume (sqrt due to
    // quadratic form of energy)
    G *= volumeSqrt;

    // use the first element which for linear isotropic materials is a rough
    // average of compliance (see XPD)
    const float alpha = invDtSq * (1.0f / material.youngs);

    const float damping = material.elasticityDamping;

    const PxgVec3 uv1 = pxgLoad3(v1 - v0);
    const PxgVec3 uv2 = pxgLoad3(v2 - v0);
    const PxgVec3 uv3 = pxgLoad3(v3 - v0);

    // Velocity gradient
    const PxgMat33 Vg = pxgSbCalculateDeformationGradient(uv1, uv2, uv3, Qinv, RTranspose);

    // Strain rate
    PxgMat33 E = (Vg + pxgMat33Transpose(Vg)) * 0.5f;
    E *= volumeSqrt;

    // use a conservative maximum scale
    const float sqLength1 = pxgMagnitudeSquared(Qinv.column0);
    const float sqLength2 = pxgMagnitudeSquared(Qinv.column1);
    const float sqLength3 = pxgMagnitudeSquared(Qinv.column2);
    const float sqLengthSum = pxgMagnitudeSquared(Qinv.column0 + Qinv.column1 + Qinv.column2);

    const float common = (1.0f + damping * invDt) *
        (volumeSqrt * volumeSqrt *
            (sqLength1 * v1.w + sqLength2 * v2.w + sqLength3 * v3.w + sqLengthSum * v0.w));
    const float scale = 1.0f / (common + alpha);

    PxgSpatialVector lambda;

    if (!isTGS)
    {
        const float invE = 1.0f / material.youngs;
        const float nu = material.poissons;

        PxgSpatialVector totalLambda =
            pxgLoadSpatialVector(shSoftbody.mSimTetraMultipliers[workIndex / 32u], workIndex & 31u);
        lambda.top.x = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 0u,
            0u, 0);
        lambda.top.y = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 1u,
            1u, 1);
        lambda.top.z = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 2u,
            2u, 2);
        lambda.bottom.x = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            1u, 2u, 3);
        lambda.bottom.y = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            0u, 2u, 4);
        lambda.bottom.z = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            0u, 1u, 5);
        totalLambda.top += lambda.top;
        totalLambda.bottom += lambda.bottom;
        pxgStoreSpatialVector(shSoftbody.mSimTetraMultipliers[workIndex / 32u], totalLambda, workIndex & 31u);
    }
    else
    {
        lambda.top.x = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 0u);
        lambda.top.y = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 1u, 1u);
        lambda.top.z = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 2u, 2u);
        lambda.bottom.x = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 1u, 2u);
        lambda.bottom.y = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 2u);
        lambda.bottom.z = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 1u);
    }

    const float halfSqrtVolume = (0.5f * volumeSqrt);

    // e00 (Voigt 0)
    PxgMat33 grad = pxgMat33Outer(pxgVec3(volumeSqrt, 0.0f, 0.0f), Qinv.column0);
    PxgMat33 delta = grad * lambda.top.x;

    // e11 (Voigt 1)
    grad = pxgMat33Outer(pxgVec3(0.0f, volumeSqrt, 0.0f), Qinv.column1);
    delta += grad * lambda.top.y;

    // e22 (Voigt 2)
    grad = pxgMat33Outer(pxgVec3(0.0f, 0.0f, volumeSqrt), Qinv.column2);
    delta += grad * lambda.top.z;

    // e12 (Voigt 3)
    grad = pxgMat33Outer(pxgVec3(0.0f, halfSqrtVolume, 0.0f), Qinv.column2) +
        pxgMat33Outer(pxgVec3(0.0f, 0.0f, halfSqrtVolume), Qinv.column1);
    delta += grad * lambda.bottom.x;

    // e02 (Voigt 4)
    grad = pxgMat33Outer(pxgVec3(halfSqrtVolume, 0.0f, 0.0f), Qinv.column2) +
        pxgMat33Outer(pxgVec3(0.0f, 0.0f, halfSqrtVolume), Qinv.column0);
    delta += grad * lambda.bottom.y;

    // e01 (Voigt 5)
    grad = pxgMat33Outer(pxgVec3(halfSqrtVolume, 0.0f, 0.0f), Qinv.column1) +
        pxgMat33Outer(pxgVec3(0.0f, halfSqrtVolume, 0.0f), Qinv.column0);
    delta += grad * lambda.bottom.z;

    return delta;
}

void pxgSbTetrahedronsSolveGM(inout PxgMat33 deltaLambdaXgradC, PxgVec3 u1, PxgVec3 u2, PxgVec3 u3, float4 v0,
    float4 v1, float4 v2, float4 v3, inout PxgSoftBody shSoftbody, float invDtSq, float invDt, uint workIndex,
    PxgMat33 Qinv, PxgQuat tetR, bool isTGS, PxsDeformableVolumeMaterialDataSB material)
{
    if (material.youngs < PXG_SC_SB_STIFFNESS_THRESHOLD)
        return;

    if (material.materialModel == uint16_t(PXG_SC_SB_MODEL_NEO_HOOKEAN))
    {
        const float invE = 1.0f / material.youngs;
        const PxgMat33 R = pxgMat33FromQuat(tetR);
        const PxgMat33 RTranspose = pxgMat33Transpose(R);

        PxgMat33 P = pxgMat33Multiply(RTranspose, pxgSbMat33(u1, u2, u3));

        PxgMat33 delta = pxgSbTetrahedronsSolveInnerNeoHookean(P, v0, v1, v2, v3, shSoftbody, invDtSq, invDt,
            workIndex, Qinv, isTGS, invE);

        const PxgVec3 delta0 = -pxgSbVec3Sum(delta) * v0.w;
        P.column0 += (delta.column0 * v1.w - delta0);
        P.column1 += (delta.column1 * v2.w - delta0);
        P.column2 += (delta.column2 * v3.w - delta0);

        if (material.poissons > PXG_SC_SB_STIFFNESS_THRESHOLD)
        {
            const float nu = material.poissons;
            const float volumeLambda =
                (nu < 0.5f - PXG_SC_SB_STIFFNESS_THRESHOLD) ? nu / ((1.0f - 2.0f * nu) * material.youngs) : 0.0f;
            delta += pxgSbVolumeSolve(P, v0, v1, v2, v3, invDtSq, Qinv, isTGS, volumeLambda);
        }
        deltaLambdaXgradC = pxgMat33Multiply(R, delta);
    }
    else // PxDeformableVolumeMaterialModel::eCO_ROTATIONAL
    {
        // Lame's parameters
        float lamesFirst;
        float mu;
        pxgScLameParameters(material.youngs, material.poissons, lamesFirst, mu);

        const float det = pxgSbMat33Determinant(Qinv);
        const float volume = 1.0f / (6.0f * det);
        PxgMat33 F = pxgMat33Multiply(pxgSbMat33(u1, u2, u3), Qinv);

        // linear corot without voigt notation
        const float alphaTilde0 = invDtSq / (2.0f * mu * volume);

        float damping = material.elasticityDamping;

        float2 lambdas = isTGS
            ? float2(0.0f, 0.0f)
            : shSoftbody.mSimTetraMultipliers[workIndex / 32u].mbyz[workIndex & 31u];

        pxgSbARAPConstraint(deltaLambdaXgradC, lambdas.x, v0, v1, v2, v3, tetR, F, invDt, Qinv, alphaTilde0,
            damping);

        const PxgVec3 dx0 = -pxgSbVec3Sum(deltaLambdaXgradC) * v0.w;
        const PxgVec3 dx1 = deltaLambdaXgradC.column0 * v1.w;
        const PxgVec3 dx2 = deltaLambdaXgradC.column1 * v2.w;
        const PxgVec3 dx3 = deltaLambdaXgradC.column2 * v3.w;

        const PxgVec3 x01 = u1 + (dx1 - dx0);
        const PxgVec3 x02 = u2 + (dx2 - dx0);
        const PxgVec3 x03 = u3 + (dx3 - dx0);

        F = pxgMat33Multiply(pxgSbMat33(x01, x02, x03), Qinv);

        if (material.poissons > PXG_SC_SB_STIFFNESS_THRESHOLD)
        {
            float alphaTilde1 = 0.0f;
            float ratio = 0.0f;

            if (material.poissons < 0.5f - PXG_SC_SB_STIFFNESS_THRESHOLD)
            {
                // lame's first parameters
                const float lambda = lamesFirst;
                alphaTilde1 = invDtSq / (lambda * volume);

                ratio = 2.0f * mu / lambda; // alphaTilde1/alphaTilde0 for volume damping.
            }

            damping *= ratio; // damping for volume term.

            // linearized volume vs. nonlinear volume.
            pxgSbVolumeConstraint(deltaLambdaXgradC, lambdas.y, v0, v1, v2, v3, F, invDt, Qinv, alphaTilde1,
                damping);
        }

        if (!isTGS)
            shSoftbody.mSimTetraMultipliers[workIndex / 32u].mbyz[workIndex & 31u] = lambdas;
    }
}

PxgVec3 pxgSbLimitLength(PxgVec3 v, float limit) { return v; }

// ---------------------------------------------------------------------------
// sb_gm_cp_solveTetrahedronsPartition

void pxgSbCpSolveTetrahedronsPartition(inout PxgSoftBody shSoftbody, uint workIndex, uint nbTets, float invDt,
    bool isTGS, bool isFirstIteration, PxsDeformableVolumeMaterialDataSB* materials, uint threadIdx)
{
    const float invDtSq = invDt * invDt;

    float4* curPositions = shSoftbody.mSimPosition_InvMassCP;
    float4* velocities = shSoftbody.mSimVelocity_invMassCP;
    uint4* writeIndices = shSoftbody.mSimRemapOutputCP;

    float4* unorderedPositions = shSoftbody.mSimPosition_InvMass;
    float4* unorderedVelocities = shSoftbody.mSimVelocity_InvMass;
    uint4* pullInds = shSoftbody.mSimPullIndices;

    const uint16_t globalMaterialIndex = shSoftbody.mOrderedMaterialIndices[workIndex];
    PxsDeformableVolumeMaterialDataSB material = materials[globalMaterialIndex];

    float4 p[4];
    float4 v[4];

    {
        uint4 pullInd = pullInds[workIndex];
        pullInd.x &= PXG_SC_SB_PULL_IND_MASK;

        uint pullIndPtr[4];
        pullIndPtr[0] = pullInd.x;
        pullIndPtr[1] = pullInd.y;
        pullIndPtr[2] = pullInd.z;
        pullIndPtr[3] = pullInd.w;

        for (uint i = 0u; i < 4u; ++i)
        {
            if (pullIndPtr[i] < PXG_SC_SB_PULL_IND_MASK)
            {
                p[i] = unorderedPositions[pullIndPtr[i]];
                v[i] = unorderedVelocities[pullIndPtr[i]];
            }
            else
            {
                p[i] = curPositions[workIndex + i * nbTets];
                v[i] = velocities[workIndex + i * nbTets];
            }
        }
    }

    PxgMat33 Qinv;
    pxgLoadPxMat33(shSoftbody.mSimTetraRestPoses[workIndex / 32u], workIndex & 31u, Qinv);

    const float4 q4 = shSoftbody.mSimTetraRotations[workIndex];
    PxgQuat q = pxgQuat(q4.x, q4.y, q4.z, q4.w);

    const PxgVec3 u1 = pxgLoad3(p[1] - p[0]);
    const PxgVec3 u2 = pxgLoad3(p[2] - p[0]);
    const PxgVec3 u3 = pxgLoad3(p[3] - p[0]);

    {
        if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
            q = shSoftbody.mInitialRotation;

        pxgSbComputeGMTetrahedronRotations(u1, u2, u3, Qinv, q, isFirstIteration);

        shSoftbody.mSimTetraRotations[workIndex] = float4(q.x, q.y, q.z, q.w);
    }

    PxgMat33 deltaLambdaXgradC = pxgSbMat33Zero();
    if (!pxgSbMat33Equal(Qinv, pxgSbMat33Zero()))
    {
        pxgSbTetrahedronsSolveGM(deltaLambdaXgradC, u1, u2, u3, v[0], v[1], v[2], v[3], shSoftbody, invDtSq,
            invDt, workIndex, Qinv, q, isTGS, material);
    }

    const uint4 writeIndex4 = writeIndices[workIndex];
    uint writeIndexPtr[4];
    writeIndexPtr[0] = writeIndex4.x;
    writeIndexPtr[1] = writeIndex4.y;
    writeIndexPtr[2] = writeIndex4.z;
    writeIndexPtr[3] = writeIndex4.w;

    for (uint i = 0u; i < 4u; ++i)
    {
        PxgVec3 deltaPos;
        if (i == 0u)
            deltaPos = -pxgSbVec3Sum(deltaLambdaXgradC) * p[i].w;
        else
            deltaPos = pxgSbMat33Column(deltaLambdaXgradC, i - 1u) * p[i].w;
        const uint writeIndex = writeIndexPtr[i];
        curPositions[writeIndex] = float4(p[i].x + deltaPos.x, p[i].y + deltaPos.y, p[i].z + deltaPos.z, p[i].w);
        const PxgVec3 deltaV = deltaPos * invDt;
        velocities[writeIndex] = float4(v[i].x + deltaV.x, v[i].y + deltaV.y, v[i].z + deltaV.z, v[i].w);
    }
}

void pxgSbCpSolveSubTetrahedron(inout PxgSoftBody shSoftbody, uint workIndex, inout float4 p0, inout float4 p1,
    inout float4 p2, inout float4 p3, inout float4 v0, inout float4 v1, inout float4 v2, inout float4 v3,
    float invDtSq, float invDt, bool isTGS, bool isFirstIteration, PxsDeformableVolumeMaterialDataSB material)
{
    // Solve the hexahedron!
    PxgMat33 Qinv;
    pxgLoadPxMat33(shSoftbody.mSimTetraRestPoses[workIndex / 32u], workIndex & 31u, Qinv);

    const float4 q4 = shSoftbody.mSimTetraRotations[workIndex];

    PxgQuat q = pxgQuat(q4.x, q4.y, q4.z, q4.w);

    const PxgVec3 u1 = pxgLoad3(p1 - p0);
    const PxgVec3 u2 = pxgLoad3(p2 - p0);
    const PxgVec3 u3 = pxgLoad3(p3 - p0);

    {
        if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
            q = shSoftbody.mInitialRotation;

        pxgSbComputeGMTetrahedronRotations(u1, u2, u3, Qinv, q, isFirstIteration);

        shSoftbody.mSimTetraRotations[workIndex] = float4(q.x, q.y, q.z, q.w);
    }

    if (pxgSbMat33Equal(Qinv, pxgSbMat33Zero()))
        return;

    PxgMat33 deltaLambdaXgradC = pxgSbMat33Zero();

    pxgSbTetrahedronsSolveGM(deltaLambdaXgradC, u1, u2, u3, v0, v1, v2, v3, shSoftbody, invDtSq, invDt,
        workIndex, Qinv, q, isTGS, material);

    const PxgVec3 sum = pxgSbVec3Sum(deltaLambdaXgradC);
    const PxgVec3 deltaPos0 = -sum * p0.w;

    p0 += float4(deltaPos0.x, deltaPos0.y, deltaPos0.z, 0.0f);
    v0 += float4(deltaPos0.x * invDt, deltaPos0.y * invDt, deltaPos0.z * invDt, 0.0f);

    const PxgVec3 deltaPos1 = deltaLambdaXgradC.column0 * p1.w;
    p1 += float4(deltaPos1.x, deltaPos1.y, deltaPos1.z, 0.0f);
    v1 += float4(deltaPos1.x * invDt, deltaPos1.y * invDt, deltaPos1.z * invDt, 0.0f);

    const PxgVec3 deltaPos2 = deltaLambdaXgradC.column1 * p2.w;
    p2 += float4(deltaPos2.x, deltaPos2.y, deltaPos2.z, 0.0f);
    v2 += float4(deltaPos2.x * invDt, deltaPos2.y * invDt, deltaPos2.z * invDt, 0.0f);

    const PxgVec3 deltaPos3 = deltaLambdaXgradC.column2 * p3.w;
    p3 += float4(deltaPos3.x, deltaPos3.y, deltaPos3.z, 0.0f);
    v3 += float4(deltaPos3.x * invDt, deltaPos3.y * invDt, deltaPos3.z * invDt, 0.0f);
}

// following the structure of "sb_gm_cp_solveHexahedronsPartition"
void pxgSbCpSolveHexahedronsPartitionParallelGS(inout PxgSoftBody shSoftbody, uint workIndex, uint nbTets,
    float invDt, bool isTGS, bool isFirstIteration, PxsDeformableVolumeMaterialDataSB* materials,
    uint numTetsPerElement, bool updatePosVel)
{
    const float invDtSq = invDt * invDt;
    const uint nbElements = nbTets / numTetsPerElement;

    float4* unorderedPositions = shSoftbody.mSimPosition_InvMass;
    float4* unorderedVelocities = shSoftbody.mSimVelocity_InvMass;
    uint4* pullInds = shSoftbody.mSimPullIndices;

    const uint16_t globalMaterialIndex = shSoftbody.mOrderedMaterialIndices[workIndex];

    PxsDeformableVolumeMaterialDataSB material = materials[globalMaterialIndex];

    float4 p[8];
    float4 v[8];

    uint4 pullInd[2];
    pullInd[0] = pullInds[workIndex];
    pullInd[1] = pullInds[workIndex + nbElements];

    uint pullIndPtr[8];
    pullIndPtr[0] = pullInd[0].x;
    pullIndPtr[1] = pullInd[0].y;
    pullIndPtr[2] = pullInd[0].z;
    pullIndPtr[3] = pullInd[0].w;
    pullIndPtr[4] = pullInd[1].x;
    pullIndPtr[5] = pullInd[1].y;
    pullIndPtr[6] = pullInd[1].z;
    pullIndPtr[7] = pullInd[1].w;

    const bool flipped = (pullInd[0].x & PXG_SC_SB_FLIPPED_MASK) != 0u;
    pullInd[0].x &= PXG_SC_SB_PULL_IND_MASK;
    pullIndPtr[0] = pullInd[0].x;

    for (uint i = 0u; i < 8u; ++i)
    {
        p[i] = unorderedPositions[pullIndPtr[i]];
        v[i] = unorderedVelocities[pullIndPtr[i]];
    }

    uint offset = 0u;
    if (numTetsPerElement == 5u && flipped)
        offset = 20u;

    for (uint i = 0u; i < numTetsPerElement; ++i)
    {
        const uint a = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 0u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 0u + offset]);
        const uint b = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 1u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 1u + offset]);
        const uint c = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 2u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 2u + offset]);
        const uint d = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 3u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 3u + offset]);
        pxgSbCpSolveSubTetrahedron(shSoftbody, workIndex + nbElements * i, p[a], p[b], p[c], p[d], v[a], v[b], v[c],
            v[d], invDtSq, invDt, isTGS, isFirstIteration, material);
    }

    if (updatePosVel) // GS-style update - update position and velocity in place
    {
        for (uint i = 0u; i < 8u; ++i)
        {
            const uint index = pullIndPtr[i];
            shSoftbody.mSimDeltaPos[index] += p[i] - unorderedPositions[index];
            unorderedPositions[index] = p[i];
            unorderedVelocities[index] = v[i];
        }
    }
    else // Jacobi-style update - position and velocity are updated separately via mSimDelta
    {
        for (uint i = 0u; i < 8u; ++i)
        {
            const uint index = pullIndPtr[i];
            const float4 delta4 = p[i] - unorderedPositions[index];

            const PxgVec3 delta = pxgLoad3(delta4);
            pxgSbAtomicAddVec3W(&shSoftbody.mSimDelta[index], delta, 1.0f); // 4th value (1.f) is unused.
        }
    }
}

// ---------------------------------------------------------------------------
// sb_gm_cp_solveTetrahedronsPartitionLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sb_gm_cp_solveTetrahedronsPartitionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, uint numActiveSoftbodies, float invDt, uint partitionId,
    bool isTGS, bool isFirstIteration, PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if ((uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_KINEMATIC) != 0u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTetsGM;
    const uint numPartitions = softbody.mNumPartitionsGM;

    if (nbTets > 0u && partitionId < numPartitions)
    {
        const uint startInd =
            partitionId > 0u ? softbody.mSimAccumulatedPartitionsCP[partitionId - 1u] : 0u;
        const uint endInd = softbody.mSimAccumulatedPartitionsCP[partitionId];

        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
        {
            if (softbody.mNumTetsPerElement == 1u)
            {
                pxgSbCpSolveTetrahedronsPartition(softbody, workIndex, nbTets, invDt, isTGS,
                    isFirstIteration, materials, groupThreadId.x);
            }
            else
            {
                pxgSbCpSolveHexahedronsPartitionParallelGS(softbody, workIndex, nbTets, invDt, isTGS,
                    isFirstIteration, materials, softbody.mNumTetsPerElement, true);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 1, 1)]
void sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, uint numActiveSoftbodies, float invDt, bool isTGS,
    PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if (softbody.mNumPartitionsGM <= PXG_SC_SB_PARTITION_LIMIT || softbody.mNumTetsPerElement == 1u)
        return;

    if ((uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_KINEMATIC) != 0u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTetsGM;

    const uint startInd = softbody.mSimAccumulatedPartitionsCP[PXG_SC_SB_PARTITION_LIMIT - 1u];
    const uint endInd = softbody.mSimAccumulatedPartitionsCP[PXG_SC_SB_PARTITION_LIMIT];

    const uint workIndex = startInd + groupThreadIdx;

    if (workIndex < endInd)
    {
        // Jacobi-style update. "isFirstIteration" is false, since this kernel
        // always comes after GS steps.
        pxgSbCpSolveHexahedronsPartitionParallelGS(softbody, workIndex, nbTets, invDt, isTGS, false,
            materials, softbody.mNumTetsPerElement, false);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_cp_averageVertsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_cp_averageVertsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, float invDt)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if ((uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_KINEMATIC) != 0u ||
        softbody.mNumTetsPerElement != 1u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numVerts = softbody.mNumVertsGM;
    const uint numTets = softbody.mNumTetsGM;

    if (groupThreadIdx < numVerts && numTets > 0u)
    {
        const uint numTetsPerElement = softbody.mNumTetsPerElement;
        const uint numElements = numTets / numTetsPerElement;
        const uint numVertsPerElement = numTetsPerElement == 1u ? 4u : 8u;

        float4* gridModelPoses = softbody.mSimPosition_InvMass;
        float4* gridModelVels = softbody.mSimVelocity_InvMass;
        float4* deltaPos = softbody.mSimDeltaPos;

        float4* curPositions = softbody.mSimPosition_InvMassCP;

        uint* accumulatedCopies = softbody.mSimAccumulatedCopiesCP;

        const uint offset = numElements * numVertsPerElement;

        float4* accumulatedPoses = &curPositions[offset];

        const float4 pos_invMass = gridModelPoses[groupThreadIdx];

        if (pos_invMass.w > 0.0f)
        {
            const uint startInd = groupThreadIdx == 0u ? 0u : accumulatedCopies[groupThreadIdx - 1u];
            const uint endInd = accumulatedCopies[groupThreadIdx];

            float4 diff = accumulatedPoses[startInd] - pos_invMass;

            for (uint j = startInd + 1u; j < endInd; ++j)
            {
                const float4 newDiff = accumulatedPoses[j] - pos_invMass;
                diff += newDiff;
            }

            const uint numCopies = endInd - startInd;
            const float scale = 1.0f / float(numCopies);

            diff.w = 0.0f;

            const float4 averageDelta = diff * scale;
            const float4 averagePos = pos_invMass + averageDelta;
            const float4 averageVel = gridModelVels[groupThreadIdx] + averageDelta * invDt;

            gridModelPoses[groupThreadIdx] = averagePos;
            gridModelVels[groupThreadIdx] = float4(averageVel.x, averageVel.y, averageVel.z, pos_invMass.w);
            deltaPos[groupThreadIdx] += averageDelta;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_updateTetModelVertsLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_updateTetModelVertsLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numVerts = softbody.mNumVerts;

    if (groupThreadIdx < numVerts)
    {
        float4* barycentricCoordinates = softbody.mVertsBarycentricInGridModel;
        uint* remapTable = softbody.mVertsRemapInGridModel;
        uint4* tetsGM = softbody.mSimTetIndices;
        float4* positionGM = softbody.mSimPosition_InvMass;

        float4* curPositions = softbody.mPosition_InvMass;

        const uint tetrahedronIdx = remapTable[groupThreadIdx];
        const uint4 tetInd = tetsGM[tetrahedronIdx];
        const float4 p0 = positionGM[tetInd.x];
        const float4 p1 = positionGM[tetInd.y];
        const float4 p2 = positionGM[tetInd.z];
        const float4 p3 = positionGM[tetInd.w];

        const float4 barycentric = barycentricCoordinates[groupThreadIdx];

        const float4 newPos = p0 * barycentric.x + p1 * barycentric.y + p2 * barycentric.z + p3 * barycentric.w;
        // curPosition will get updated if there are collision/interaction with
        // other shape type
        curPositions[groupThreadIdx] = newPos;
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_zeroTetMultipliers

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_zeroTetMultipliers(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numTets = softbody.mNumTetsGM;

    if (groupThreadIdx < numTets)
    {
        pxgStoreSpatialVector(softbody.mSimTetraMultipliers[groupThreadIdx / 32u],
            pxgSpatialVector(pxgVec3(0.0f, 0.0f, 0.0f), pxgVec3(0.0f, 0.0f, 0.0f)), groupThreadIdx & 31u);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_rigidAttachmentPrepareLaunch

PxgNodeIndex pxgSbBitCastNodeIndex(uint64_t v)
{
    PxgNodeIndex n;
    n.mID = uint(v & 0xffffffffull);
    n.mLinkID = uint(v >> 32ull);
    return n;
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_rigidAttachmentPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMRigidAttachment* rigidAttachments, uint* activeRigidAttachments,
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

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numRigidAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentIndex = activeRigidAttachments[workIndex];

        PxgFEMRigidAttachment attachment = rigidAttachments[attachmentIndex];
        PxgFEMRigidAttachmentConstraint* constraint = &attachmentConstraints[index];

        const uint elemId = attachment.index1;
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(attachment.baryOrType1);

        PxgSoftBody softbody = softbodies[softBodyId];

        float4* pos_invMassGM = softbody.mSimPosition_InvMass;

        float4 gridPos;
        float invMass1;
        if (elemIsVertex)
        {
            gridPos = pos_invMassGM[elemIdx];
            invMass1 = gridPos.w;
        }
        else
        {
            const float4 barycentric = attachment.baryOrType1;
            uint4* tetsGM = softbody.mSimTetIndices;
            const uint4 tetInd = tetsGM[elemIdx];
            const float4 pos_iMass0 = pos_invMassGM[tetInd.x];
            const float4 pos_iMass1 = pos_invMassGM[tetInd.y];
            const float4 pos_iMass2 = pos_invMassGM[tetInd.z];
            const float4 pos_iMass3 = pos_invMassGM[tetInd.w];
            gridPos = pos_iMass0 * barycentric.x + pos_iMass1 * barycentric.y + pos_iMass2 * barycentric.z +
                pos_iMass3 * barycentric.w;
            // Squared-bary invMass for the constraint Jacobian-Mass-Jacobian
            // denominator. Matches the solve kernel + FEMCollision.
            invMass1 = barycentric.x * barycentric.x * pos_iMass0.w +
                barycentric.y * barycentric.y * pos_iMass1.w + barycentric.z * barycentric.z * pos_iMass2.w +
                barycentric.w * barycentric.w * pos_iMass3.w;
        }

        const PxgVec3 point = pxgVec3(gridPos.x, gridPos.y, gridPos.z);

        const float4 ra4 = float4(attachment.localPose0.x, attachment.localPose0.y, attachment.localPose0.z, 0.0f);

        // nodeIndex
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(attachment.index0);
        uint solverBodyIdx = 0u;
        if (!pxgNodeIndexIsStaticBody(rigidId))
            solverBodyIdx = solverBodyIndices[pxgNodeIndexIndex(rigidId)];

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
            const PxgSpatialVector deltaV0 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal0, raXn0));
            const PxgSpatialVector deltaV1 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal1, raXn1));
            const PxgSpatialVector deltaV2 = pxgSpatialMatrixMul(spatialResponse, pxgSpatialVector(normal2, raXn2));

            const float resp0 = pxgDot(deltaV0.top, raXn0) + pxgDot(deltaV0.bottom, normal0) + invMass1;
            const float resp1 = pxgDot(deltaV1.top, raXn1) + pxgDot(deltaV1.bottom, normal1) + invMass1;
            const float resp2 = pxgDot(deltaV2.top, raXn2) + pxgDot(deltaV2.bottom, normal2) + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = (pxgDot(error, normal0));
            const float biasedErr1 = (pxgDot(error, normal1));
            const float biasedErr2 = (pxgDot(error, normal2));

            constraint->raXn0_biasW[offset] = float4(raXn0.x, raXn0.y, raXn0.z, biasedErr0);
            constraint->raXn1_biasW[offset] = float4(raXn1.x, raXn1.y, raXn1.z, biasedErr1);
            constraint->raXn2_biasW[offset] = float4(raXn2.x, raXn2.y, raXn2.z, biasedErr2);
            // articulation doesn't use invMass0. Set it to 1.0 here so that the
            // impulse scaling for the linear impulse to convert it to a velocity
            // change remains an impulse if it is dealing with an articulation.
            constraint->velMultiplierXYZ_invMassW[offset] =
                float4(velMultiplier0, velMultiplier1, velMultiplier2, 1.0f);
            constraint->elemId[offset] = elemId;
            constraint->rigidId[offset] = pxgNodeIndexGetInd(rigidId);
            constraint->baryOrType[offset] = attachment.baryOrType1;
            constraint->rigidBodyReferenceCount[offset] = attachment.rigidBodyReferenceCount;
        }
        else
        {
            const float4 linVel_invMass0 = solverBodyData[solverBodyIdx].initialLinVelXYZ_invMassW;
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
                invSqrtInertia0 = solverDataTxIPool[solverBodyIdx].sqrtInvInertia;
            }

            const PxAlignedTransformMirror bodyFrame0 = bodyFrames[solverBodyIdx];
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
            const float resp0 =
                (pxgDot(raXnSqrtInertia0, raXnSqrtInertia0)) * inertiaScale + invMass0 + invMass1;
            const float resp1 =
                (pxgDot(raXnSqrtInertia1, raXnSqrtInertia1)) * inertiaScale + invMass0 + invMass1;
            const float resp2 =
                (pxgDot(raXnSqrtInertia2, raXnSqrtInertia2)) * inertiaScale + invMass0 + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = (pxgDot(error, normal0));
            const float biasedErr1 = (pxgDot(error, normal1));
            const float biasedErr2 = (pxgDot(error, normal2));

            constraint->raXn0_biasW[offset] =
                float4(raXnSqrtInertia0.x, raXnSqrtInertia0.y, raXnSqrtInertia0.z, biasedErr0);
            constraint->raXn1_biasW[offset] =
                float4(raXnSqrtInertia1.x, raXnSqrtInertia1.y, raXnSqrtInertia1.z, biasedErr1);
            constraint->raXn2_biasW[offset] =
                float4(raXnSqrtInertia2.x, raXnSqrtInertia2.y, raXnSqrtInertia2.z, biasedErr2);
            constraint->velMultiplierXYZ_invMassW[offset] =
                float4(velMultiplier0, velMultiplier1, velMultiplier2, invMass0);
            constraint->elemId[offset] = elemId;
            constraint->rigidId[offset] = pxgNodeIndexGetInd(rigidId);
            constraint->baryOrType[offset] = attachment.baryOrType1;
            constraint->rigidBodyReferenceCount[offset] = attachment.rigidBodyReferenceCount;

            if (rigidDeltaVel != (float4*)0)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numRigidAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// femAttachmentPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void femAttachmentPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgFEMFEMAttachment* femAttachments, uint* activeFemAttachments, uint numFemAttachments,
    PxgFEMFEMAttachmentConstraint* attachmentConstraints)
{
    const uint nbBlocksRequired = (numFemAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numFemAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentIndex = activeFemAttachments[workIndex];

        PxgFEMFEMAttachment attachment = femAttachments[attachmentIndex];
        PxgFEMFEMAttachmentConstraint* constraint = &attachmentConstraints[index];

        const uint64_t compressedElemId = attachment.index0;

        constraint->barycentric0[offset] = attachment.barycentricCoordinates0;
        constraint->barycentric1[offset] = attachment.barycentricCoordinates1;
        constraint->elemId0[offset] = compressedElemId;
        constraint->elemId1[offset] = attachment.index1;
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_queryRigidSoftAttachmentReferenceCountLaunch
//
// Pre-count pass for rigid-soft attachments. For each active attachment, bumps
// softbody.mSimDelta[v].w by 1.0 for each deformable vertex that will receive a
// write from the matching solve kernel. The solve kernel then reads .w as the
// per-vertex reference count, multiplies it into per-vertex invMass for the
// constraint denominator and per-vertex write, and does NOT bump .w itself.
// Finalize (sb_gm_applyExternalDeltasLaunch) divides by .w, cancelling the
// inflation -- net per-vertex contribution matches the single-writer-no-
// averaging response, including for vertices shared with contacts in the same
// iter (their pre-count and ours co-accumulate into the same .w channel).

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_queryRigidSoftAttachmentReferenceCountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMRigidAttachmentConstraint constraint = attachments[index];

        const uint elemId = constraint.elemId[offset];
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType[offset]);

        PxgSoftBody softbody = softbodies[softBodyId];
        float4* velGM = softbody.mSimVelocity_InvMass;

        if (elemIsVertex)
        {
            if (velGM[elemIdx].w != 0.0f)
                pxgAtomicAddFloat4Comp(&softbody.mSimDelta[elemIdx], 3u, 1.0f);
        }
        else
        {
            const float4 barycentric = constraint.baryOrType[offset];
            const uint4 tetInd = softbody.mSimTetIndices[elemIdx];
            const float v0InvM = velGM[tetInd.x].w;
            const float v1InvM = velGM[tetInd.y].w;
            const float v2InvM = velGM[tetInd.z].w;
            const float v3InvM = velGM[tetInd.w].w;

            if (barycentric.x > 1e-3f && v0InvM != 0.0f)
                pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetInd.x], 3u, 1.0f);
            if (barycentric.y > 1e-3f && v1InvM != 0.0f)
                pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetInd.y], 3u, 1.0f);
            if (barycentric.z > 1e-3f && v2InvM != 0.0f)
                pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetInd.z], 3u, 1.0f);
            if (barycentric.w > 1e-3f && v3InvM != 0.0f)
                pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetInd.w], 3u, 1.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveRigidSoftAttachmentLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftAttachmentLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float dt, float4* rigidDeltaVel)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgSbVelocityReader velocityReader =
        pxgSbMakeVelocityReader(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMRigidAttachmentConstraint constraint = attachments[index];

        // Soft body info
        const uint elemId = constraint.elemId[offset];
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType[offset]);

        PxgSoftBody softbody = softbodies[softBodyId];
        float4* velGM = softbody.mSimVelocity_InvMass;

        float4 softbodyVel;
        uint4 tetInd;
        float4 tetInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        // Deformable-side mass-splitting -- the per-vertex .w on mSimDelta was
        // pre-counted by sb_queryRigidSoftAttachmentReferenceCountLaunch (and
        // may also include same-iter contact pre-counts; both phases share .w).
        float4* simDelta = softbody.mSimDelta;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 vel = velGM[elemIdx];
            const float refCount_v = simDelta[elemIdx].w;
            const float invM_split = vel.w * refCount_v;
            softbodyVel = float4(vel.x, vel.y, vel.z, invM_split);
            attachPointInvMass = vel.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType[offset];
            uint4* tetsGM = softbody.mSimTetIndices;
            tetInd = tetsGM[elemIdx];
            const float4 v0 = velGM[tetInd.x];
            const float4 v1 = velGM[tetInd.y];
            const float4 v2 = velGM[tetInd.z];
            const float4 v3 = velGM[tetInd.w];
            softbodyVel = v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z + v3 * barycentric.w;

            const float refCount_v0 = simDelta[tetInd.x].w;
            const float refCount_v1 = simDelta[tetInd.y].w;
            const float refCount_v2 = simDelta[tetInd.z].w;
            const float refCount_v3 = simDelta[tetInd.w].w;

            tetInvMass.x = v0.w * refCount_v0;
            tetInvMass.y = v1.w * refCount_v1;
            tetInvMass.z = v2.w * refCount_v2;
            tetInvMass.w = v3.w * refCount_v3;

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            const float bw2 = barycentric.w * barycentric.w;
            attachPointInvMass = bx2 * v0.w + by2 * v1.w + bz2 * v2.w + bw2 * v3.w;
            attachPointInvMassSplit =
                bx2 * tetInvMass.x + by2 * tetInvMass.y + bz2 * tetInvMass.z + bw2 * tetInvMass.w;
        }

        const PxgVec3 linVel1 = pxgVec3(softbodyVel.x, softbodyVel.y, softbodyVel.z);

        // Rigid body info
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(constraint.rigidId[offset]);
        if (pxgNodeIndexIsStaticBody(rigidId) && softbodyVel.w == 0.0f)
            continue;

        PxgSbVelocityPackPGS vel0;
        pxgSbReadVelocitiesPGS(velocityReader, rigidId, vel0);

        // Compute impulses. Pass both attachPointInvMass (the value prep used to
        // compute velMultiplier) and attachPointInvMassSplit (the refCount-
        // weighted value we want for the constraint denominator).
        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgSbCalculateAttachmentDeltaImpulsePGS(
            constraint.raXn0_biasW[offset], constraint.raXn1_biasW[offset], constraint.raXn2_biasW[offset],
            constraint.velMultiplierXYZ_invMassW[offset], vel0, linVel1, attachPointInvMass,
            attachPointInvMassSplit, constraint.rigidBodyReferenceCount[offset], 1.0f / dt, 0.5f, deltaLinVel,
            deltaAngVel);

        // Update rigid body. Mass-splitting: pre-multiply by rigidRefCount so
        // that accumulateRigidDeltas' sum-then-average recovers the correct
        // total impulse.
        if (!pxgNodeIndexIsStaticBody(rigidId))
        {
            const float4 velMultiplierXYZ_invMassW = constraint.velMultiplierXYZ_invMassW[offset];
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            else
            {
                const float refN = float(constraint.rigidBodyReferenceCount[offset]);
                rigidDeltaVel[workIndex] =
                    float4(deltaLinVel.x * refN, deltaLinVel.y * refN, deltaLinVel.z * refN, 1.0f);
                rigidDeltaVel[workIndex + numAttachments] =
                    float4(deltaAngVel.x * refN, deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f);
            }
        }

        // Update soft body. The write uses refCount-inflated invMass (cancels
        // the finalize /.w on shared vertices); does NOT bump .w -- that was
        // done by the pre-count kernel.
        if (!pxgSbVec3IsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (softbodyVel.w > 0.0f)
                    pxgSbAtomicAddVec3(&softbody.mSimDelta[elemIdx], deltaPos * softbodyVel.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * tetInvMass.x, barycentric.y * tetInvMass.y,
                    barycentric.z * tetInvMass.z, barycentric.w * tetInvMass.w);
                pxgScUpdateTetPositionDeltaNoCount(softbody.mSimDelta, tetInd, deltaPos, bw);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveRigidSoftAttachmentLaunchTGS

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftAttachmentLaunchTGS(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMRigidAttachmentConstraint* attachments, uint numAttachments,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, float dt, float biasCoefficient, float4* rigidDeltaVel,
    bool isVelocityIteration)
{
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgSbVelocityReader velocityReader =
        pxgSbMakeVelocityReader(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMRigidAttachmentConstraint constraint = attachments[index];

        // Soft body info
        const uint softBodyId = pxgScGetSoftBodyId(constraint.elemId[offset]);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(constraint.elemId[offset]);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType[offset]);

        PxgSoftBody softbody = softbodies[softBodyId];
        float4* deltaGM = softbody.mSimDeltaPos;

        float4 softbodyDelta;
        uint4 tetInd;
        float4 tetInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        // Deformable-side mass-splitting -- refCount per vertex pre-counted by
        // sb_queryRigidSoftAttachmentReferenceCountLaunch (shared .w with the
        // contact pre-count).
        float4* simDelta = softbody.mSimDelta;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 d = deltaGM[elemIdx];
            const float refCount_v = simDelta[elemIdx].w;
            const float invM_split = d.w * refCount_v;
            softbodyDelta = float4(d.x, d.y, d.z, invM_split);
            attachPointInvMass = d.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType[offset];
            uint4* tetsGM = softbody.mSimTetIndices;
            tetInd = tetsGM[elemIdx];
            const float4 d0 = deltaGM[tetInd.x];
            const float4 d1 = deltaGM[tetInd.y];
            const float4 d2 = deltaGM[tetInd.z];
            const float4 d3 = deltaGM[tetInd.w];
            softbodyDelta = d0 * barycentric.x + d1 * barycentric.y + d2 * barycentric.z + d3 * barycentric.w;

            tetInvMass.x = d0.w * simDelta[tetInd.x].w;
            tetInvMass.y = d1.w * simDelta[tetInd.y].w;
            tetInvMass.z = d2.w * simDelta[tetInd.z].w;
            tetInvMass.w = d3.w * simDelta[tetInd.w].w;

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            const float bw2 = barycentric.w * barycentric.w;
            attachPointInvMass = bx2 * d0.w + by2 * d1.w + bz2 * d2.w + bw2 * d3.w;
            attachPointInvMassSplit =
                bx2 * tetInvMass.x + by2 * tetInvMass.y + bz2 * tetInvMass.z + bw2 * tetInvMass.w;
        }
        const PxgVec3 linDelta1 = pxgVec3(softbodyDelta.x, softbodyDelta.y, softbodyDelta.z);

        // Rigid body info
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(constraint.rigidId[offset]);
        if (pxgNodeIndexIsStaticBody(rigidId) && softbodyDelta.w == 0.0f)
            continue;

        PxgSbVelocityPackTGS vel0;
        pxgSbReadVelocitiesTGS(velocityReader, rigidId, vel0);

        // Compute impulses
        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgSbCalculateAttachmentDeltaImpulseTGS(
            constraint.raXn0_biasW[offset], constraint.raXn1_biasW[offset], constraint.raXn2_biasW[offset],
            constraint.velMultiplierXYZ_invMassW[offset], vel0, linDelta1, attachPointInvMass,
            attachPointInvMassSplit, constraint.rigidBodyReferenceCount[offset], dt, biasCoefficient,
            isVelocityIteration, deltaLinVel, deltaAngVel);

        // Update rigid body (mass-splitting, as in the PGS variant).
        if (!pxgNodeIndexIsStaticBody(rigidId))
        {
            const float4 velMultiplierXYZ_invMassW = constraint.velMultiplierXYZ_invMassW[offset];
            if (velMultiplierXYZ_invMassW.w == 0.0f)
            {
                rigidDeltaVel[workIndex] = float4(0.0f, 0.0f, 0.0f, 0.0f);
                rigidDeltaVel[workIndex + numAttachments] = float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            else
            {
                const float refN = float(constraint.rigidBodyReferenceCount[offset]);
                rigidDeltaVel[workIndex] =
                    float4(deltaLinVel.x * refN, deltaLinVel.y * refN, deltaLinVel.z * refN, 1.0f);
                rigidDeltaVel[workIndex + numAttachments] =
                    float4(deltaAngVel.x * refN, deltaAngVel.y * refN, deltaAngVel.z * refN, 0.0f);
            }
        }

        // Update soft body. refCount-inflated write; finalize undoes the
        // inflation via /.w. Does NOT bump .w (the pre-count owns that channel).
        if (!pxgSbVec3IsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (softbodyDelta.w > 0.0f)
                    pxgSbAtomicAddVec3(&softbody.mSimDelta[elemIdx], deltaPos * softbodyDelta.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * tetInvMass.x, barycentric.y * tetInvMass.y,
                    barycentric.z * tetInvMass.z, barycentric.w * tetInvMass.w);
                pxgScUpdateTetPositionDeltaNoCount(softbody.mSimDelta, tetInd, deltaPos, bw);
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputSoftBodyAttachmentDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSoftBodyAttachmentDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMFEMAttachmentConstraint* attachments, uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMFEMAttachmentConstraint constraint = attachments[index];

        const uint elemId1 = constraint.elemId1[offset];
        const uint softBodyId1 = pxgScGetSoftBodyId(elemId1);
        const uint tetrahedronIdx1 = pxgScGetSoftBodyElementIndex(elemId1);
        PxgSoftBody softbody1 = softbodies[softBodyId1];
        float4* simPos1 = softbody1.mSimPosition_InvMass;
        uint4* simTets1 = softbody1.mSimTetIndices;
        const uint4 tetInd1 = simTets1[tetrahedronIdx1];
        const float4 bary1 = constraint.barycentric1[offset];

        const float4 p10 = simPos1[tetInd1.x];
        const float4 p11 = simPos1[tetInd1.y];
        const float4 p12 = simPos1[tetInd1.z];
        const float4 p13 = simPos1[tetInd1.w];
        const float4 pos1 = p10 * bary1.x + p11 * bary1.y + p12 * bary1.z + p13 * bary1.w;

        const uint elemInd0 = constraint.elemId0[offset];
        const uint softBodyId0 = pxgScGetSoftBodyId(elemInd0);
        const uint tetrahedronIdx0 = pxgScGetSoftBodyElementIndex(elemInd0);
        const float4 bary0 = constraint.barycentric0[offset];
        PxgSoftBody softbody0 = softbodies[softBodyId0];
        float4* simPos0 = softbody0.mSimPosition_InvMass;
        uint4* simTets0 = softbody0.mSimTetIndices;
        const uint4 tetInd0 = simTets0[tetrahedronIdx0];

        const float4 p00 = simPos0[tetInd0.x];
        const float4 p01 = simPos0[tetInd0.y];
        const float4 p02 = simPos0[tetInd0.z];
        const float4 p03 = simPos0[tetInd0.w];
        const float4 pos0 = p00 * bary0.x + p01 * bary0.y + p02 * bary0.z + p03 * bary0.w;

        // output for the soft body 0 and 1 - just do atomics on this for now...
        float4* accumDeltaV1 = softbody1.mSimDelta;
        float4* accumDeltaV0 = softbody0.mSimDelta;

        const float4 relPos1 = (pos1 - pos0);

        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);

        const float4 b0w = float4(bary0.x * p00.w, bary0.y * p01.w, bary0.z * p02.w, bary0.w * p03.w);
        const float4 b1w = float4(bary1.x * p10.w, bary1.y * p11.w, bary1.z * p12.w, bary1.w * p13.w);

        const float wTot0 = b0w.x * bary0.x + b0w.y * bary0.y + b0w.z * bary0.z + b0w.w * bary0.w;
        const float wTot1 = b1w.x * bary1.x + b1w.y * bary1.y + b1w.z * bary1.z + b1w.w * bary1.w;
        const float wTot = wTot0 + wTot1;

        if (wTot > 0.0f)
        {
            const PxgVec3 delta = error * (1.0f / wTot);
            pxgSbUpdateTetPositionDelta(accumDeltaV1, tetInd1, -delta, b1w, 1.0f);
            pxgSbUpdateTetPositionDelta(accumDeltaV0, tetInd0, delta, b0w, 1.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputClothAttachmentDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputClothAttachmentDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMCloth* clothes, PxgFEMFEMAttachmentConstraint* attachments,
    uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMFEMAttachmentConstraint constraint = attachments[index];
        const uint elemId1 = constraint.elemId1[offset];
        const uint softBodyId = pxgScGetSoftBodyId(elemId1);
        const uint tetrahedronIdx = pxgScGetSoftBodyElementIndex(elemId1);

        PxgSoftBody softbody = softbodies[softBodyId];
        float4* simPos = softbody.mSimPosition_InvMass;
        uint4* simTets = softbody.mSimTetIndices;
        const uint4 tetInd = simTets[tetrahedronIdx];
        const float4 bary1 = constraint.barycentric1[offset];

        const float4 sp0 = simPos[tetInd.x];
        const float4 sp1 = simPos[tetInd.y];
        const float4 sp2 = simPos[tetInd.z];
        const float4 sp3 = simPos[tetInd.w];
        const float4 pos1 = sp0 * bary1.x + sp1 * bary1.y + sp2 * bary1.z + sp3 * bary1.w;

        const uint elemInd0 = constraint.elemId0[offset];
        const uint clothId = pxgScGetClothId(elemInd0);
        const uint elementId = pxgScGetClothElementIndex(elemInd0);
        const float4 bary0 = constraint.barycentric0[offset];
        PxgFEMCloth cloth = clothes[clothId];
        float4* clothPos = cloth.mPosition_InvMass;
        const uint4 triInd = cloth.mTriangleVertexIndices[elementId];

        const float4 cp0 = clothPos[triInd.x];
        const float4 cp1 = clothPos[triInd.y];
        const float4 cp2 = clothPos[triInd.z];
        const float4 pos0 = cp0 * bary0.x + cp1 * bary0.y + cp2 * bary0.z;

        // output for the soft body and cloth - just do atomics on this for now...
        float4* accumDeltaV1 = softbody.mSimDelta;
        float4* accumDeltaV0 = cloth.mDeltaPos;

        const float4 relPos1 = (pos1 - pos0);
        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);

        const float4 b0w = float4(bary0.x * cp0.w, bary0.y * cp1.w, bary0.z * cp2.w, 0.0f);
        const float4 b1w = float4(bary1.x * sp0.w, bary1.y * sp1.w, bary1.z * sp2.w, bary1.w * sp3.w);

        const float wTot0 = b0w.x * bary0.x + b0w.y * bary0.y + b0w.z * bary0.z;
        const float wTot1 = b1w.x * bary1.x + b1w.y * bary1.y + b1w.z * bary1.z + b1w.w * bary1.w;
        const float wTot = wTot0 + wTot1;
        if (wTot > 0.0f)
        {
            const PxgVec3 delta = error * (1.0f / wTot);
            pxgSbUpdateTetPositionDelta(accumDeltaV1, tetInd, -delta, b1w, 1.0f);
            pxgSbUpdateTriPositionDelta(accumDeltaV0, triInd, delta, b0w, 1.0f);
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_applyExternalDeltasLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_applyExternalDeltasLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, float invDt)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    float4* curPositions = softbody.mSimPosition_InvMass;
    float4* vels = softbody.mSimVelocity_InvMass;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = softbody.mNumVertsGM;

    if (vertIdx < nbVerts)
    {
        const float4 pos = curPositions[vertIdx];
        const float4 vel = vels[vertIdx];

        float4 delta = softbody.mSimDelta[vertIdx];

        const float scale = 1.0f / max(delta.w, 1.0f);

        delta.x *= scale;
        delta.y *= scale;
        delta.z *= scale;
        delta.w = 0.0f;

        const float4 newVel = vel + delta * invDt;

        curPositions[vertIdx] = pos + delta;

        vels[vertIdx] = newVel;

        softbody.mSimDeltaPos[vertIdx] += delta;

        // clear delta
        softbody.mSimDelta[vertIdx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_applyDeformationDeltasLaunch
// Same as applyExternalDeltas, but with precomputed scale per softbody.

#if !PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_applyDeformationDeltasLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, float invDt)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    float4* curPositions = softbody.mSimPosition_InvMass;
    float4* vels = softbody.mSimVelocity_InvMass;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const uint nbJacobiVerts = softbody.mNumJacobiVertices;

    if (groupThreadIdx < nbJacobiVerts)
    {
        const uint vertIdx = softbody.mSimJacobiVertIndices[groupThreadIdx];

        const float4 pos = curPositions[vertIdx];
        const float4 vel = vels[vertIdx];

        float4 delta = softbody.mSimDelta[vertIdx];
        const float scale = softbody.mJacobiScale;

        delta.x *= scale;
        delta.y *= scale;
        delta.z *= scale;
        delta.w = 0.0f;

        const float4 newVel = vel + delta * invDt;

        curPositions[vertIdx] = pos + delta;
        vels[vertIdx] = newVel;

        softbody.mSimDeltaPos[vertIdx] += delta;
        softbody.mSimDelta[vertIdx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_calculateStressLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_calculateStressLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, PxsDeformableVolumeMaterialDataSB* matData)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if ((uint(softbody.mVolumeFlags) & PXG_SC_SB_VOLUME_COMPUTE_STRESS_TENSOR) != 0u ||
        (uint(softbody.mBodyFlags) & PXG_SC_SB_BODY_DISABLE_SELF_COLLISION) == 0u)
    {
        const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

        const uint nbTets = softbody.mNumTets;

        if (tetrahedronIdx < nbTets)
        {
            float4* positions = softbody.mPosition_InvMass;

            uint4* tetInds = softbody.mTetIndices;

            PxgMat33* restPoses = softbody.mTetraRestPoses;
            float4* tetraRotations = softbody.mTetraRotations;

            const PxgQuat initialRotation = softbody.mInitialRotation;

            const uint4 tetIdx = tetInds[tetrahedronIdx];

            const float4 p0 = positions[tetIdx.x];
            const float4 p1 = positions[tetIdx.y];
            const float4 p2 = positions[tetIdx.z];
            const float4 p3 = positions[tetIdx.w];

            // compute displacement field
            const PxgVec3 u1 = pxgLoad3(p1 - p0);
            const PxgVec3 u2 = pxgLoad3(p2 - p0);
            const PxgVec3 u3 = pxgLoad3(p3 - p0);

            // load rest pose
            const PxgMat33 Qinv = restPoses[tetrahedronIdx];

            const PxgMat33 P = pxgSbMat33(u1, u2, u3);

            PxgMat33 F = pxgMat33Multiply(P, Qinv);

            // load rotation factor (updated once per step)
            const float4 tetraRot = tetraRotations[tetrahedronIdx];

            const PxgQuat q = pxgQuat(tetraRot.x, tetraRot.y, tetraRot.z, tetraRot.w);

            const PxgMat33 R = pxgMat33FromQuat(q);

            // remove rotation factor from strain (corotation)
            const PxgMat33 RTranspose = pxgMat33Transpose(R);

            // calculate deformation gradient
            F = pxgMat33Multiply(RTranspose, F);

            const uint16_t globalMaterialIndex = softbody.mMaterialIndices[tetrahedronIdx];
            PxsDeformableVolumeMaterialDataSB mat = matData[globalMaterialIndex];

            const float E = mat.youngs;
            const float nu = mat.poissons;
            // conversion from Young's modulus to Lame parameters
            float lambda = E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
            float mu = 0.5f * E / (1.0f + nu);
            // reparameterization of Lame parameters to obtain rest stability
            // (from Pixar's Stable Neo-Hookean Flesh Simulation)
            lambda += mu * (5.0f / 6.0f);
            mu = mu * (4.0f / 3.0f);

            const PxgMat33 I = pxgMat33Identity();
            // compute Cauchy stress
            const PxgMat33 eps = (pxgMat33Transpose(F) + F) * 0.5f - I;
            const float trace = eps.column0.x + eps.column1.y + eps.column2.z;
            const PxgMat33 sigma = eps * 2.0f * mu + I * (lambda * trace);

            const float q1 = pxgSbMat33Elem(eps, 0u, 0u);
            const float q2 = pxgSbMat33Elem(eps, 1u, 1u);
            const float q3 = pxgSbMat33Elem(eps, 2u, 2u);
            const float q12 = q1 - q2;
            const float q23 = q2 - q3;
            const float q31 = q3 - q1;
            const float constant = 0.70710678118654752440084436210485f; // 1 / PxSqrt(2.0)
            const float stress = sqrt(q12 * q12 + q23 * q23 + q31 * q31) * constant;

            softbody.mTetraStresses[tetrahedronIdx] = sigma;
            softbody.mTetraStressCoefficient[tetrahedronIdx] = stress;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_plasticDeformLaunch
//
// The reference guards the whole body with `if (false)`; the translation keeps
// the guard so the entry point stays bindable and bit-identical (no writes).

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_plasticDeformLaunch(uint gSoftbodies, uint activeSoftbodies, uint materials,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    if (((gSoftbodies ^ activeSoftbodies ^ materials ^ groupId.y) == 0xdeadbeefu) && (groupId.x == 0xffffffffu))
        pxgWarpScratch[groupThreadId.x] = 0u;
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_plasticDeformLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if (false)
    {
        const uint idx = groupThreadId.x + groupId.x * blockDimX;
        const uint threadIndexInWarp = groupThreadId.x & 31u;

        const uint nbTets = softbody.mNumTetsGM;
        if (idx < nbTets)
        {
            float4* positions = softbody.mSimPosition_InvMass;

            uint* orderedTets = softbody.mSimOrderedTetrahedrons;

            const uint tetrahedronIdx = orderedTets[idx];

            uint4* tetInds = softbody.mSimTetIndices;

            PxgMat33Block* restPoses = softbody.mSimTetraRestPoses;
            PxgMat33Block* origQinv = softbody.mOrigQinv;
            float4* tetraRotations = softbody.mSimTetraRotations;
            uint8_t* vertsAreDeformed = softbody.mVertsAreDeformed;
            uint8_t* vertsCanNotDeform = softbody.mVertsCanNotDeform;

            const uint4 tetIdx = tetInds[tetrahedronIdx];

            const float4 p0 = positions[tetIdx.x];
            const float4 p1 = positions[tetIdx.y];
            const float4 p2 = positions[tetIdx.z];
            const float4 p3 = positions[tetIdx.w];

            // compute displacement field
            const PxgVec3 u1 = pxgLoad3(p1 - p0);
            const PxgVec3 u2 = pxgLoad3(p2 - p0);
            const PxgVec3 u3 = pxgLoad3(p3 - p0);

            // load rest pose
            PxgMat33 Qinv;
            pxgLoadPxMat33(restPoses[idx / 32u], threadIndexInWarp, Qinv);

            const PxgMat33 Q = pxgSbMat33Inverse(Qinv);

            PxgMat33 QinvOrig;
            pxgLoadPxMat33(origQinv[idx / 32u], threadIndexInWarp, QinvOrig);
            const PxgMat33 QOrig = pxgSbMat33Inverse(QinvOrig);

            const float4 tetraRot = tetraRotations[idx];
            PxgQuat q = pxgQuat(tetraRot.x, tetraRot.y, tetraRot.z, tetraRot.w);

            PxgMat33 P = pxgSbMat33(u1, u2, u3);

            pxgSbComputeGMTetrahedronRotations(u1, u2, u3, Qinv, q, false);

            tetraRotations[idx] = float4(q.x, q.y, q.z, q.w);

            const PxgMat33 R = pxgMat33FromQuat(q);

            // remove rotation factor from strain (corotation)
            const PxgMat33 RTranspose = pxgMat33Transpose(R);

            P = pxgMat33Multiply(RTranspose, P);

            const uint globalMaterialIndex = softbody.mOrderedMaterialIndices[idx];
            PxsDeformableVolumeMaterialDataSB material = materials[globalMaterialIndex];

            const float defThresh2 = material.deformThreshold * material.deformThreshold;
            const float defLimitLow2 = material.deformLowLimitRatio * material.deformLowLimitRatio;
            const float defLimitHigh2 = material.deformHighLimitRatio * material.deformHighLimitRatio;

            bool changed = false;

            bool change1 = false;
            bool change2 = false;
            bool change3 = false;
            bool noDeform = false;

            {
                const float ratio2 =
                    pxgMagnitudeSquared(P.column0) / pxgMagnitudeSquared(QOrig.column0);
                if (ratio2 >= defLimitLow2 && ratio2 <= defLimitHigh2)
                {
                    if (pxgMagnitudeSquared(Q.column0 - P.column0) > defThresh2)
                    {
                        changed = true;
                        change1 = true;
                    }
                }
                else
                    noDeform = true;
            }

            {
                const float ratio2 =
                    pxgMagnitudeSquared(P.column1) / pxgMagnitudeSquared(QOrig.column1);
                if (ratio2 >= defLimitLow2 && ratio2 <= defLimitHigh2)
                {
                    if (pxgMagnitudeSquared(Q.column1 - P.column1) > defThresh2)
                    {
                        changed = true;
                        change1 = true;
                    }
                }
                else
                    noDeform = true;
            }

            {
                const float ratio2 =
                    pxgMagnitudeSquared(P.column2) / pxgMagnitudeSquared(QOrig.column2);
                if (ratio2 >= defLimitLow2 && ratio2 <= defLimitHigh2)
                {
                    if (pxgMagnitudeSquared(Q.column2 - P.column2) > defThresh2)
                    {
                        changed = true;
                        change1 = true;
                    }
                }
                else
                    noDeform = true;
            }

            const float ratio = pxgSbMat33Determinant(P) / pxgSbMat33Determinant(QOrig);

            if (ratio < material.deformLowLimitRatio || ratio > material.deformHighLimitRatio)
                noDeform = true;

            if (changed && !noDeform)
            {
                {
                    vertsAreDeformed[tetIdx.x] = 1u;
                    if (change1)
                        vertsAreDeformed[tetIdx.y] = 1u;
                    if (change2)
                        vertsAreDeformed[tetIdx.z] = 1u;
                    if (change3)
                        vertsAreDeformed[tetIdx.w] = 1u;
                }
            }

            if (noDeform)
            {
                vertsCanNotDeform[tetIdx.x] = 1u;
                vertsCanNotDeform[tetIdx.y] = 1u;
                vertsCanNotDeform[tetIdx.z] = 1u;
                vertsCanNotDeform[tetIdx.w] = 1u;
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_plasticDeformLaunch2 (also `if (false)` in the reference)

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_plasticDeformLaunch2(uint gSoftbodies, uint activeSoftbodies,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    if (((gSoftbodies ^ activeSoftbodies ^ groupId.y) == 0xdeadbeefu) && (groupId.x == 0xffffffffu))
        pxgWarpScratch[groupThreadId.x] = 0u;
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_plasticDeformLaunch2(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    if (false)
    {
        const uint idx = groupThreadId.x + groupId.x * blockDimX;
        const uint threadIndexInWarp = groupThreadId.x & 31u;

        const uint nbTets = softbody.mNumTetsGM;
        if (idx < nbTets)
        {
            float4* positions = softbody.mSimPosition_InvMass;

            uint* orderedTets = softbody.mSimOrderedTetrahedrons;

            const uint tetrahedronIdx = orderedTets[idx];

            uint4* tetInds = softbody.mSimTetIndices;

            PxgMat33Block* restPoses = softbody.mSimTetraRestPoses;
            float4* tetraRotations = softbody.mSimTetraRotations;

            uint8_t* vertsAreDeformed = softbody.mVertsAreDeformed;
            uint8_t* vertsCanNotDeform = softbody.mVertsCanNotDeform;

            const uint4 tetIdx = tetInds[tetrahedronIdx];

            const bool deformed0 = vertsAreDeformed[tetIdx.x] != 0u;
            const bool deformed1 = vertsAreDeformed[tetIdx.y] != 0u;
            const bool deformed2 = vertsAreDeformed[tetIdx.z] != 0u;
            const bool deformed3 = vertsAreDeformed[tetIdx.w] != 0u;

            const bool noDeform = vertsCanNotDeform[tetIdx.x] != 0u || vertsCanNotDeform[tetIdx.y] != 0u ||
                vertsCanNotDeform[tetIdx.z] != 0u || vertsCanNotDeform[tetIdx.w] != 0u;

            if (!noDeform && (deformed0 || deformed1 || deformed2 || deformed3))
            {
                const float4 p0 = positions[tetIdx.x];
                const float4 p1 = positions[tetIdx.y];
                const float4 p2 = positions[tetIdx.z];
                const float4 p3 = positions[tetIdx.w];

                // compute displacement field
                const PxgVec3 u1 = pxgLoad3(p1 - p0);
                const PxgVec3 u2 = pxgLoad3(p2 - p0);
                const PxgVec3 u3 = pxgLoad3(p3 - p0);

                const float4 tetraRot = tetraRotations[idx];
                const PxgQuat q = pxgQuat(tetraRot.x, tetraRot.y, tetraRot.z, tetraRot.w);

                PxgMat33 P = pxgSbMat33(u1, u2, u3);

                const PxgMat33 R = pxgMat33FromQuat(q);

                // remove rotation factor from strain (corotation)
                const PxgMat33 RTranspose = pxgMat33Transpose(R);

                P = pxgMat33Multiply(RTranspose, P);

                if (pxgSbMat33Determinant(P) >= 1e-5f)
                    pxgStorePxMat33(restPoses[idx / 32u], threadIndexInWarp, pxgSbMat33Inverse(P));
            }
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_initPlasticDeformLaunch

#if PXG_WGSL
// PxgMat33Block is 1152 bytes: mCol0[32] float4, mCol1[32] float4, mCol2[32] float.
void pxgStorePxMat33Wgsl(uint block, uint t, PxgMat33 mat)
{
    pxgArenaStFloat4(block + 0u + t * 16u,
        float4(mat.column0.x, mat.column0.y, mat.column0.z, mat.column1.x));
    pxgArenaStFloat4(block + 512u + t * 16u,
        float4(mat.column1.y, mat.column1.z, mat.column2.x, mat.column2.y));
    pxgArenaSetF(block + 1024u + t * 4u, mat.column2.z);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_initPlasticDeformLaunch(uint matrices, uint numTets,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID)
{
    const uint idx = groupThreadId.x + groupId.x * pxgBlockDimX(256u);
    if (idx < numTets)
        pxgStorePxMat33Wgsl(matrices + (idx / 32u) * 1152u, idx & 31u, pxgSbMat33Zero());
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_initPlasticDeformLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgMat33Block* matrices, uint numTets)
{
    const uint idx = groupThreadId.x + groupId.x * blockDimX;
    if (idx < numTets)
        pxgStorePxMat33(matrices[idx / 32u], idx & 31u, pxgSbMat33Zero());
}
#endif

// ---------------------------------------------------------------------------
// sb_gm_finalizeVelocitiesLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_finalizeVelocitiesLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, float invDt, float velocityScale, float dt,
    bool alwaysRunVelocityAveraging)
{
    const uint softbodyId = activeSoftbodies[groupId.y];
    PxgSoftBody softbody = gSoftbodies[softbodyId];

    float4* deltaPos = softbody.mSimDeltaPos;
    float4* vels = softbody.mSimVelocity_InvMass;
    float4* positions = softbody.mSimPosition_InvMass;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = softbody.mNumVertsGM;

    bool awake = false;

    if (vertIdx < nbVerts)
    {
        const float settleTolerance = softbody.mSettlingThreshold * dt;
        const float tolerance = softbody.mSleepThreshold * dt;
        const float sleepDamping = 1.0f - min(1.0f, softbody.mSettlingDamping * dt);

        const float4 delta = deltaPos[vertIdx];
        const PxgVec3 tDelta = pxgLoad3(delta);
        const PxgVec3 deltaVel = tDelta * invDt;
        const float4 pos = positions[vertIdx];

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
                const float4 vel = vels[vertIdx];
                PxgVec3 tVel = pxgLoad3(vel);

                if (alwaysRunVelocityAveraging && pxgMagnitudeSquared(deltaVel) < pxgMagnitudeSquared(tVel))
                    tVel = tVel * (velocityScale) + deltaVel * (1.0f - velocityScale);

                vels[vertIdx] = float4(velocityScaling * tVel.x, velocityScaling * tVel.y, velocityScaling * tVel.z,
                    vel.w);
            }
        }
    }

    awake = pxgAny(awake);

    if ((groupThreadId.x & 31u) == 0u)
        pxgScSbIsAwake[groupThreadId.x / 32u] = awake ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x < 32u)
    {
        awake = pxgScSbIsAwake[groupThreadId.x] != 0u;
        awake = pxgAny(awake);

        if (awake)
            InterlockedOr(gSoftbodies[softbodyId].mAwake, 1u);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_sleeping

#if !PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_sleeping(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softBodies, uint numActiveSoftBodies, uint* activeId, float dt, float resetCounter,
    float* wakeCounters, uint* stateChangedMask)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const bool active = globalThreadIdx < numActiveSoftBodies;

    bool stateChanged = false;
    if (active)
    {
        const uint id = activeId[globalThreadIdx];
        PxgSoftBody softBody = softBodies[id];

        const bool reset = softBody.mAwake != 0u;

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

    const uint mask = pxgBallot(stateChanged);
    if ((groupThreadId.x & 31u) == 0u)
        pxgScSbSleepMasks[groupThreadId.x / 32u] = mask;

    GroupMemoryBarrierWithGroupSync();

    const uint startIdx = (groupId.x * blockDimX) / 32u;
    if (groupThreadId.x < PXG_SC_SB_NUM_WARPS_PREINTEGRATION &&
        (startIdx + groupThreadId.x) < ((numActiveSoftBodies + 31u) / 32u))
        stateChangedMask[startIdx + groupThreadId.x] = pxgScSbSleepMasks[groupThreadId.x];
}
#endif

// ===========================================================================
// softBody.cu
// ===========================================================================

// Removed groupshared PxgSbMidphaseScratch pxgScSbWarpScratch to avoid Workgroup PSB pointers.

// ---------------------------------------------------------------------------
// sb_refitBoundLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(32, 32, 1)]
void sb_refitBoundLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* gSoftbodies, uint* activeSoftbodies, uint nbActiveSoftBodies, float* bpContactDistance,
    float* npContactDistance, float* speculativeCCDContactOffset, PxgBounds3* boundArray, uint* elemIndex,
    float deferredBpLead)
{
    const uint idx = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;

    const uint softbodyId = activeSoftbodies[groupId.x];

    PxgSoftBody gSoftbody = gSoftbodies[softbodyId];

    uint8_t* tetmeshGeomPtr = (uint8_t*)gSoftbody.mTetMeshData;

    const uint4 nbVerts_nbTets_maxDepth_nbBv32TreeNodes = *(uint4*)tetmeshGeomPtr;
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    const uint maxDepth = pxgWgUniform(nbVerts_nbTets_maxDepth_nbBv32TreeNodes.z);

    PxBounds3Mirror* sPackedNodeBounds = gSoftbody.mPackedNodeBounds;

    float4* tetmeshVerts = gSoftbody.mPosition_InvMass;
    uint4* tetmeshTetIndices = gSoftbody.mTetIndices;

    const uint nbBv32PackedNodes = nbVerts_nbTets_maxDepth_nbBv32TreeNodes.w;

    PxgSbBV32DataPacked* bv32PackedNodes = (PxgSbBV32DataPacked*)tetmeshGeomPtr;
    tetmeshGeomPtr = tetmeshGeomPtr + uint(sizeof(PxgSbBV32DataPacked)) * nbBv32PackedNodes;

    PxgSbBV32DataDepthInfo* bv32DepthInfo = (PxgSbBV32DataDepthInfo*)tetmeshGeomPtr;
    tetmeshGeomPtr = tetmeshGeomPtr + uint(sizeof(PxgSbBV32DataDepthInfo)) * maxDepth;

    uint* remapPackedNodeIndex = (uint*)tetmeshGeomPtr;

    // Depth buffer will be all the node index
    PxgSbBV32DataDepthInfo* depthInfo = bv32DepthInfo;

    // each warp deals with one node
    for (uint i = maxDepth; i > 0u; i--)
    {
        const PxgSbBV32DataDepthInfo info = depthInfo[i - 1u];

        const uint depthOffset = info.offset;
        const uint count = info.count;

        for (uint j = warpIndex; j < count; j += 32u)
        {
            const uint nodeIndex = remapPackedNodeIndex[j + depthOffset];

            PxgSbBV32DataPacked* currentNode = &bv32PackedNodes[nodeIndex];

            const uint nbChildren = currentNode->mNbNodes;

            // compute the bitMask for all the leaf node
            const uint resultWarp = pxgBallot(idx < nbChildren && pxgSbBv32IsLeaf(currentNode, idx) != 0u);
            const uint warpOffset = pxgWarpScanExclusiveMask(resultWarp, idx);
            const uint validCount = countbits(resultWarp);

            PxgVec3 minv = pxgVec3(PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32);
            PxgVec3 maxv = pxgVec3(-PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32);

            // using one warp to compute all leaf node's under the same current node's min and max
            for (uint k = resultWarp; k != 0u; k = pxgClearLowestSetBit(k))
            {
                const uint indexInWarp = (k == 0u) ? 0u : pxgLowestSetIndex(k);

                const uint nbTets = pxgSbBv32NbReferencedPrimitives(currentNode, indexInWarp);
                const uint startIndex = pxgSbBv32PrimitiveStartIndex(currentNode, indexInWarp);

                PxgVec3 tMin = minv;
                PxgVec3 tMax = maxv;

                // each thread in a warp deals with one tetrahedron (maximum 32 tetrahedra)
                const uint tetIndex = idx + startIndex;

                if (idx < nbTets)
                {
                    const uint4 tetIdx = tetmeshTetIndices[tetIndex];

                    const PxgVec3 worldV0 = pxgLoad3(tetmeshVerts[tetIdx.x]);
                    const PxgVec3 worldV1 = pxgLoad3(tetmeshVerts[tetIdx.y]);
                    const PxgVec3 worldV2 = pxgLoad3(tetmeshVerts[tetIdx.z]);
                    const PxgVec3 worldV3 = pxgLoad3(tetmeshVerts[tetIdx.w]);

                    float tx = min(worldV0.x, worldV1.x);
                    float ty = min(worldV0.y, worldV1.y);
                    float tz = min(worldV0.z, worldV1.z);

                    float tx2 = min(worldV2.x, worldV3.x);
                    float ty2 = min(worldV2.y, worldV3.y);
                    float tz2 = min(worldV2.z, worldV3.z);

                    tx = min(tx, tx2);
                    ty = min(ty, ty2);
                    tz = min(tz, tz2);

                    tMin.x = min(tMin.x, tx);
                    tMin.y = min(tMin.y, ty);
                    tMin.z = min(tMin.z, tz);

                    tx = max(worldV0.x, worldV1.x);
                    ty = max(worldV0.y, worldV1.y);
                    tz = max(worldV0.z, worldV1.z);

                    tx2 = max(worldV2.x, worldV3.x);
                    ty2 = max(worldV2.y, worldV3.y);
                    tz2 = max(worldV2.z, worldV3.z);

                    tx = max(tx, tx2);
                    ty = max(ty, ty2);
                    tz = max(tz, tz2);

                    tMax.x = max(tMax.x, tx);
                    tMax.y = max(tMax.y, ty);
                    tMax.z = max(tMax.z, tz);
                }

                minv = pxgWarpShuffleMin(tMin);
                maxv = pxgWarpShuffleMax(tMax);
            }

            if (idx < nbChildren && pxgSbBv32IsLeaf(currentNode, idx) == 0u)
            {
                const uint childOffset = pxgSbBv32ChildOffset(currentNode, idx);

                minv = sPackedNodeBounds[childOffset].minimum;
                maxv = sPackedNodeBounds[childOffset].maximum;
            }

            if (idx < nbChildren)
            {
                // We already updated the bounds in the previous iterations
                currentNode->mMin[idx] = pxgVec4(minv.x, minv.y, minv.z, 0.0f);
                currentNode->mMax[idx] = pxgVec4(maxv.x, maxv.y, maxv.z, 0.0f);
            }

            sPackedNodeBounds[nodeIndex].minimum = pxgWarpShuffleMin(minv);
            sPackedNodeBounds[nodeIndex].maximum = pxgWarpShuffleMax(maxv);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    // update the broad phase bound
    if (warpIndex == 0u)
    {
        const uint index = elemIndex[softbodyId];

        // we don't need to add on contactDist because the broad phase will add
        // contact dist automatically; we need to update the contact distance to
        // reflect CCD changes
        if ((uint(gSoftbody.mBodyFlags) & PXG_SC_SB_BODY_ENABLE_SPECULATIVE_CCD) != 0u && idx == 0u)
        {
            const float contactDist = speculativeCCDContactOffset[softbodyId] + gSoftbody.mOriginalContactOffset;
            bpContactDistance[index] = contactDist;
            npContactDistance[index] = contactDist;
        }

        PxgBounds3 root;
        const float bpPad = (deferredBpLead > 0.0f)
            ? deferredBpLead * (speculativeCCDContactOffset[softbodyId] + gSoftbody.mOriginalContactOffset)
            : 0.0f;
        root.minimum = sPackedNodeBounds[0].minimum - pxgVec3(bpPad, bpPad, bpPad);
        root.maximum = sPackedNodeBounds[0].maximum + pxgVec3(bpPad, bpPad, bpPad);
        // compute min(0-2) max(3-5)
        if (idx < 6u)
            pxgSbSetBoundsComponent(&boundArray[index], idx, pxgSbBoundsComponent(root, idx));
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_rigidContactPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_rigidContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, float4* contacts_restW, float4* normalPens, float4* barycentrics,
    PxgFemOtherContactInfo* contactInfos, uint* numContacts, PxgFemRigidConstraintBlock* primitiveConstraints,
    PxgPrePrepDesc* preDesc, PxgConstraintPrepareDesc* prepareDesc, float* rigidAppliedForces, float invDt,
    PxgSolverSharedDescBase* sharedDesc, bool isTGS)
{
    const uint tNumContacts = numContacts[0];

    uint* solverBodyIndices = preDesc->solverBodyIndices;
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        rigidAppliedForces[workIndex] = 0.0f;

        const PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        PxgFemRigidConstraintBlock* constraint = &primitiveConstraints[workIndex / 32u];

        // First actor: rigid body
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(pairInd0);

        // Second actor: soft body
        const uint pairInd1 = uint(contactInfo.pairInd1);

        PxgSoftBody softbody = softbodies[pxgScGetSoftBodyId(pairInd1)];
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetInd == 0xfffffu)
            continue;

        const uint4 tetrahedronIdx = softbody.mSimTetIndices[tetInd];

        float4* delta_invMass = softbody.mSimDeltaPos;
        const float4 barycentric = barycentrics[workIndex];

        const float4 contact_restW = contacts_restW[workIndex];
        const float4 normal_pen = normalPens[workIndex];

        const PxgVec3 p = pxgVec3(contact_restW.x, contact_restW.y, contact_restW.z);
        const float rest = contact_restW.w;

        const float4 delta_invMass1 = pxgSbBarycentricProject(tetrahedronIdx, delta_invMass, barycentric);
        const PxgVec3 delta = pxgVec3(delta_invMass1.x, delta_invMass1.y, delta_invMass1.z);

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);
        const float pen = normal_pen.w - rest;

        pxgScPrepareFEMContacts(constraint, normal, (PxgSolverSharedDescPGS*)sharedDesc, p, pen, delta, rigidId,
            barycentric, prepareDesc, solverBodyIndices, softbody.mPenBiasClamp, invDt, isTGS, idx);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_particleContactPrepareLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_particleContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgParticleSystem* particlesystems, float4* contacts, float4* normalPens,
    float4* barycentrics, PxgFemOtherContactInfo* contactInfos, uint* numContacts,
    PxgFEMParticleConstraintBlock* spConstraints, float2* softBodyAppliedForces, float2* particleAppliedForces)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        // initialize appliedForces to be zero
        softBodyAppliedForces[workIndex] = float2(0.0f, 0.0f);
        particleAppliedForces[workIndex] = float2(0.0f, 0.0f);

        const PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        PxgFEMParticleConstraintBlock* constraint = &spConstraints[workIndex / 32u];

        const uint64_t pairInd0 = contactInfo.pairInd0;

        // pairInd0 is a particle system
        const uint tParticleSystemId = pxgScGetParticleSystemId(pairInd0);
        const uint tParticleIndex = pxgScGetParticleIndex(pairInd0);

        // second one will be soft body
        const uint pairInd1 = uint(contactInfo.pairInd1);
        PxgSoftBody softbody = softbodies[pxgScGetSoftBodyId(pairInd1)];
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);

        const uint4 tetrahedronIdx = softbody.mSimTetIndices[tetInd];
        float4* delta_invMassTet = softbody.mSimDeltaPos;

        // get out the contact point
        const float4 contact = contacts[workIndex];
        const float4 normal_pen = normalPens[workIndex];

        const float4 barycentric = barycentrics[workIndex];
        const float4 tetDelta_invMass = pxgSbBarycentricProject(tetrahedronIdx, delta_invMassTet, barycentric);
        const PxgVec3 tetDelta = pxgVec3(tetDelta_invMass.x, tetDelta_invMass.y, tetDelta_invMass.z);

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        PxgParticleSystem particleSystem = particlesystems[tParticleSystemId];
        const float4 delta_invMass = particleSystem.mSortedDeltaP[tParticleIndex];
        const PxgVec3 particleDelta = pxgVec3(delta_invMass.x, delta_invMass.y, delta_invMass.z);
        const float invMass0 = delta_invMass.w;
        const float pen = normal_pen.w - pxgDot(particleDelta - tetDelta, normal) - softbody.mRestDistance;

        const float sbMass = pxgSbGetSoftBodyInvMass(tetDelta_invMass.w, barycentric);

        const float unitResponse = invMass0 + sbMass;
        const float velMultiplier = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

        constraint->normal_pen[threadIndexInWarp] = float4(normal.x, normal.y, normal.z, pen);
        constraint->barycentric[threadIndexInWarp] = barycentric;
        constraint->velMultiplier[threadIndexInWarp] = velMultiplier;
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_softbodyContactPrepareLaunch
// contact prep for self collision / soft body vs soft body contacts

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_softbodyContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, float4* contacts, float4* normalPens, float4* barycentrics0, float4* barycentrics1,
    PxgFemFemContactInfo* contactInfos, uint* numContacts, PxgSoftBodySoftBodyConstraintBlock* constraints,
    float2* softBodyAppliedForces, uint maxContacts)
{
    const uint tNumContacts = min(maxContacts, numContacts[0]);

    if (groupThreadId.x == 0u && groupId.x == 0u)
        numContacts[0] = tNumContacts;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        // initialize appliedForces to be zero
        softBodyAppliedForces[workIndex] = float2(0.0f, 0.0f);

        const PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        PxgSoftBodySoftBodyConstraintBlock* constraint = &constraints[workIndex / 32u];

        const uint pairInd0 = uint(contactInfo.pairInd0);

        // first pairInd is soft body
        PxgSoftBody softbody0 = softbodies[pxgScGetSoftBodyId(pairInd0)];
        const uint tetInd0 = pxgScGetSoftBodyElementIndex(pairInd0);

        const uint pairInd1 = uint(contactInfo.pairInd1);

        // second pairInd is soft body
        PxgSoftBody softbody1 = softbodies[pxgScGetSoftBodyId(pairInd1)];
        const uint tetInd1 = pxgScGetSoftBodyElementIndex(pairInd1);

        const float rest = softbody0.mRestDistance + softbody1.mRestDistance;

        const uint4 tetrahedronIdx0 = softbody0.mSimTetIndices[tetInd0];
        float4* position_invmass0 = softbody0.mSimPosition_InvMass;
        const uint4 tetrahedronIdx1 = softbody1.mSimTetIndices[tetInd1];
        float4* position_invmass1 = softbody1.mSimPosition_InvMass;

        const float4 normal_pen = normalPens[workIndex];

        const float4 barycentric0 = barycentrics0[workIndex];
        const float4 barycentric1 = barycentrics1[workIndex];
        const float invMass0 = pxgSbComputeInvMass(tetrahedronIdx0, position_invmass0, barycentric0);
        const float invMass1 = pxgSbComputeInvMass(tetrahedronIdx1, position_invmass1, barycentric1);

        constraint->barycentric0[threadIndexInWarp] = barycentric0;
        constraint->barycentric1[threadIndexInWarp] = barycentric1;
        constraint->normal_pen[threadIndexInWarp] =
            float4(-normal_pen.x, -normal_pen.y, -normal_pen.z, -rest + normal_pen.w);
        // Avoid division by zero since cases where invMass0 and invMass1 are zero
        // do exist. The contact generation kernel still generates a contact even
        // if all nodes have invMass 0.
        constraint->velMultiplier[threadIndexInWarp] = 1.0f / max(1e-16f, invMass0 + invMass1);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_clothContactPrepareLaunch
// prep cloth vs. soft body collision

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_clothContactPrepareLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMCloth* clothes, float4* normalPens, float4* barycentrics0,
    float4* barycentrics1, PxgFemFemContactInfo* contactInfos, uint* numContacts,
    PxgSoftBodySoftBodyConstraintBlock* constraints, float* lambdaNs, uint maxContacts,
    PxsDeformableVolumeMaterialDataSB* softbodyMaterials, PxsDeformableSurfaceMaterialData* clothMaterials)
{
    const uint tNumContacts = min(maxContacts, numContacts[0]);

    if (groupThreadId.x == 0u && groupId.x == 0u)
        numContacts[0] = tNumContacts;

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        // initialize lambdaN (accumulated delta lambdaN)
        lambdaNs[workIndex] = 0.0f;

        const PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        PxgSoftBodySoftBodyConstraintBlock* constraint = &constraints[workIndex / 32u];

        // first actor: cloth vertex or triangle
        const uint pairInd0 = uint(contactInfo.pairInd0);
        const uint clothId = pxgScGetClothId(pairInd0);
        PxgFEMCloth cloth = clothes[clothId];
        const uint triInd = pxgScGetClothElementIndex(pairInd0);

        float4* clothAccumulatedDelta = cloth.mAccumulatedDeltaPos;
        const float4 clothDelta = clothAccumulatedDelta[triInd];

        const float4 clothBC = barycentrics0[workIndex];
        float clothFriction = 0.0f;
        float clothDenom = 0.0f;

        if (clothBC.w == 0.0f) // colliding with cloth triangle
        {
            const uint16_t globalMaterialIndex = cloth.mMaterialIndices[triInd];
            clothFriction = clothMaterials[globalMaterialIndex].dynamicFriction;

            const uint4 triVertId = cloth.mTriangleVertexIndices[triInd];
            const float clothW0 = clothAccumulatedDelta[triVertId.x].w;
            const float clothW1 = clothAccumulatedDelta[triVertId.y].w;
            const float clothW2 = clothAccumulatedDelta[triVertId.z].w;

            clothDenom = clothBC.x * clothBC.x * clothW0 + clothBC.y * clothBC.y * clothW1 +
                clothBC.z * clothBC.z * clothW2;
        }
        else // colliding with cloth vertex
        {
            clothFriction = cloth.mDynamicFrictions[triInd];
            const float clothW0 = clothAccumulatedDelta[triInd].w;

            clothDenom = clothW0;
        }

        // second actor: softbody tet
        const uint pairInd1 = uint(contactInfo.pairInd1);
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        PxgSoftBody softbody = softbodies[softbodyId];
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetVertInd = softbody.mSimTetIndices[tetInd];
        const float4 softBodyBC = barycentrics1[workIndex];

        float4* softbodyAccumulatedDelta = softbody.mSimDeltaPos;
        const float4 softbodyDelta = pxgSbBarycentricProject(tetVertInd, softbodyAccumulatedDelta, softBodyBC);

        const float softBodyW0 = softbodyAccumulatedDelta[tetVertInd.x].w;
        const float softBodyW1 = softbodyAccumulatedDelta[tetVertInd.y].w;
        const float softBodyW2 = softbodyAccumulatedDelta[tetVertInd.z].w;
        const float softBodyW3 = softbodyAccumulatedDelta[tetVertInd.w].w;

        const float softBodyDenom = softBodyBC.x * softBodyBC.x * softBodyW0 +
            softBodyBC.y * softBodyBC.y * softBodyW1 + softBodyBC.z * softBodyBC.z * softBodyW2 +
            softBodyBC.w * softBodyBC.w * softBodyW3;

        const float softbodyFriction =
            softbodyMaterials[softbody.mMaterialIndices[tetInd]].dynamicFriction;

        // common
        const float thickness = cloth.mRestDistance + softbody.mRestDistance;
        const float4 normal_pen = normalPens[workIndex];
        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        const float pen = normal_pen.w - thickness - pxgDot(pxgLoad3(clothDelta - softbodyDelta), normal);
        const float denom = clothDenom + softBodyDenom;

        constraint->barycentric0[threadIndexInWarp] = clothBC;
        constraint->barycentric1[threadIndexInWarp] = softBodyBC;
        constraint->normal_pen[threadIndexInWarp] = float4(normal.x, normal.y, normal.z, pen);
        constraint->velMultiplier[threadIndexInWarp] = (denom == 0.0f) ? 0.0f : 1.0f / denom;
        constraint->friction[threadIndexInWarp] = 0.5f * (clothFriction + softbodyFriction);
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputSPDeltaVLaunch
// solve soft body vs particle contacts, store positional change to soft body buffer

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSPDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgParticleSystem* particlesystems, PxgFemOtherContactInfo* contactInfos,
    PxgFEMParticleConstraintBlock* constraints, uint* numContacts, float2* appliedForces, float biasCoefficient,
    PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];

        PxgFEMParticleConstraintBlock* constraint = &constraints[workIndex / 32u];

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        // first pairInd0 is particle
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint particleSystemId = pxgScGetParticleSystemId(pairInd0);
        PxgParticleSystem particleSystem = particlesystems[particleSystemId];
        const uint particleIndex = pxgScGetParticleIndex(pairInd0);

        const float4 delta0 = particleSystem.mSortedDeltaP[particleIndex];
        const float invMass0 = delta0.w;

        if (invMass0 != 0.0f)
        {
            uint* phases = particleSystem.mSortedPhaseArray;
            uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

            const uint phase = phases[particleIndex];
            const uint group = pxgSbGetGroup(phase);
            const uint mi = uint(phaseToMat[group]);
            const PxsPBDMaterialData psMat =
                pxgSbGetPBDMaterial(particleSystem.mParticleMaterials, mi, particleSystem.mParticleMaterialStride);

            const uint pairInd1 = uint(contactInfo.pairInd1);
            const float4 barycentric = constraint->barycentric[threadIndexInWarp];
            const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
            PxgSoftBody softbody = softbodies[softbodyId];
            const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
            const uint4 tetrahedronId1 = softbody.mSimTetIndices[tetId];

            const uint16_t globalMaterialIndex = softbody.mMaterialIndices[tetId];
            const PxsDeformableVolumeMaterialDataSB material = materials[globalMaterialIndex];
            float4 invMasses1;
            const float4 delta1 = pxgSbComputeTetraContact(softbody.mSimDeltaPos, tetrahedronId1, barycentric,
                invMasses1);

            const float dynamicFriction0 = psMat.friction;
            const float dynamicFriction1 = material.dynamicFriction;
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(delta0.x, delta0.y, delta0.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = appliedForces[workIndex];

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            // KS - clamp the maximum force. Normal force can only be +ve!
            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;

            const float requiredForce = fricDelta * velMultiplier;

            // requiredForce is always positive!
            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaPos = ((normal * deltaF) - tanDir * deltaFr) * biasCoefficient;

            if (deltaF != 0.0f || deltaFr != 0.0f)
                pxgSbUpdateTetraPosDelta(invMasses1, barycentric, tetrahedronId1, deltaPos, softbody.mSimDelta,
                    1.0f);

            appliedForces[workIndex] = appliedForce;
        }
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputParticleDeltaVLaunch

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputParticleDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgParticleSystem* particlesystems, PxgFemOtherContactInfo* contactInfos,
    PxgFEMParticleConstraintBlock* constraints, uint* numContacts, float4* deltaP, float2* appliedForces,
    float relaxation, PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];

        PxgFEMParticleConstraintBlock* constraint = &constraints[workIndex / 32u];

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint particleSystemId = pxgScGetParticleSystemId(pairInd0);
        PxgParticleSystem particleSystem = particlesystems[particleSystemId];
        const uint particleIndex = pxgScGetParticleIndex(pairInd0);

        const float4 deltaP_invMass = particleSystem.mSortedDeltaP[particleIndex];
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            uint* phases = particleSystem.mSortedPhaseArray;
            uint16_t* phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

            const uint phase = phases[particleIndex];
            const uint group = pxgSbGetGroup(phase);
            const uint mi = uint(phaseToMat[group]);
            const PxsPBDMaterialData psMat =
                pxgSbGetPBDMaterial(particleSystem.mParticleMaterials, mi, particleSystem.mParticleMaterialStride);

            const uint pairInd1 = uint(contactInfo.pairInd1);
            const float4 barycentric = constraint->barycentric[threadIndexInWarp];
            const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
            PxgSoftBody softbody = softbodies[softbodyId];
            const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
            const uint4 tetrahedronId1 = softbody.mSimTetIndices[tetId];

            const uint16_t globalMaterialIndex = softbody.mMaterialIndices[tetId];
            const PxsDeformableVolumeMaterialDataSB material = materials[globalMaterialIndex];
            float4 invMasses1;
            const float4 delta1 = pxgSbComputeTetraContact(softbody.mSimDeltaPos, tetrahedronId1, barycentric,
                invMasses1);

            const float dynamicFriction0 = psMat.friction;
            const float dynamicFriction1 = material.dynamicFriction;
            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce = appliedForces[workIndex];

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            // KS - clamp the maximum force. Normal force can only be +ve!
            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;

            const float requiredForce = fricDelta * velMultiplier;

            // requiredForce is always positive!
            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaV = ((-normal * deltaF) + tanDir * deltaFr) * invMass0 * relaxation;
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
// sb_solveOutputSSDeltaVLaunch
// solve soft bodies contacts, store positional change to soft body buffer

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSSDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemFemContactInfo* contactInfos, PxgSoftBodySoftBodyConstraintBlock* constraints,
    uint* numContacts, float dt, float biasCoefficient, float2* appliedForces,
    PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfo contactInfo = contactInfos[workIndex];

        PxgSoftBodySoftBodyConstraintBlock* constraint = &constraints[workIndex / 32u];

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const float4 barycentric0 = constraint->barycentric0[threadIndexInWarp];
        const uint softbodyId0 = pxgScGetSoftBodyId(pairInd0);
        PxgSoftBody softbody0 = softbodies[softbodyId0];
        const uint tetId0 = pxgScGetSoftBodyElementIndex(pairInd0);
        const uint4 tetrahedronId0 = softbody0.mSimTetIndices[tetId0];

        float4 invMasses0;
        const float4 pos0 = pxgSbComputeTetraContact(softbody0.mSimPosition_InvMass, tetrahedronId0, barycentric0,
            invMasses0);
        const float4 vel0 = pxgSbComputeTetraContact(softbody0.mSimVelocity_InvMass, tetrahedronId0, barycentric0,
            invMasses0);

        const uint pairInd1 = uint(contactInfo.pairInd1);
        const float4 barycentric1 = constraint->barycentric1[threadIndexInWarp];
        const uint softbodyId1 = pxgScGetSoftBodyId(pairInd1);
        PxgSoftBody softbody1 = softbodies[softbodyId1];
        const uint tetId1 = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetrahedronId1 = softbody1.mSimTetIndices[tetId1];

        float4 invMasses1;
        const float4 pos1 = pxgSbComputeTetraContact(softbody1.mSimPosition_InvMass, tetrahedronId1, barycentric1,
            invMasses1);

        const float4 vel1 = pxgSbComputeTetraContact(softbody1.mSimVelocity_InvMass, tetrahedronId1, barycentric1,
            invMasses1);

        const uint16_t globalMaterialIndex0 = softbody0.mMaterialIndices[tetId0];
        const uint16_t globalMaterialIndex1 = softbody1.mMaterialIndices[tetId1];
        const PxsDeformableVolumeMaterialDataSB material0 = materials[globalMaterialIndex0];
        const PxsDeformableVolumeMaterialDataSB material1 = materials[globalMaterialIndex1];

        const float dynamicFriction0 = material0.dynamicFriction;
        const float dynamicFriction1 = material1.dynamicFriction;
        const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
        const PxgVec3 linVel0 = pxgVec3(vel0.x, vel0.y, vel0.z);
        const PxgVec3 linVel1 = pxgVec3(vel1.x, vel1.y, vel1.z);

        const PxgVec3 relVel = linVel1 - linVel0;

        const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
        const PxgVec3 normal = pxgVec3(normal_pen.x, normal_pen.y, normal_pen.z);
        const float rest = normal_pen.w;

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        const float4 relPos = pos1 - pos0;

        const float projectedErr = pxgDot(pxgVec3(relPos.x, relPos.y, relPos.z), normal) + rest;

        float2 appliedForce = appliedForces[workIndex];

        const float normalVel = pxgDot(relVel, normal);

        PxgVec3 tanDir = relVel - normal * normalVel;
        const float fricVel = pxgNormalize(tanDir);

        const float biasedErr = -projectedErr * biasCoefficient;

        // KS - clamp the maximum force. Normal force can only be +ve!
        const float deltaF = max(-appliedForce.x, (biasedErr - normalVel) * velMultiplier);
        appliedForce.x += deltaF;

        const float friction = appliedForce.x * frictionCoefficient;

        const float requiredForce = fricVel * velMultiplier;

        // requiredForce is always positive!
        const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
        appliedForce.y += deltaFr;

        if (deltaF != 0.0f || deltaFr != 0.0f)
        {
            const PxgVec3 deltaPos = (-(normal * deltaF) + tanDir * deltaFr) * dt;

            pxgSbUpdateTetraPosDelta(invMasses0, barycentric0, tetrahedronId0, deltaPos, softbody0.mSimDelta,
                1.0f);
            pxgSbUpdateTetraPosDelta(invMasses1, barycentric1, tetrahedronId1, -deltaPos, softbody1.mSimDelta,
                1.0f);
        }

        appliedForces[workIndex] = appliedForce;
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputSCDeltaVLaunch
// solve cloth vs. soft body collision

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSCDeltaVLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFEMCloth* clothes, PxgFemFemContactInfo* contactInfos,
    PxgSoftBodySoftBodyConstraintBlock* constraints, uint* numContacts, float* lambdaNs)
{
    const uint tNumContacts = numContacts[0];
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfo contactInfo = contactInfos[workIndex];
        PxgSoftBodySoftBodyConstraintBlock* constraint = &constraints[workIndex / 32u];

        // maybe we can remove velMultiplier from constraint block, and compute it on the fly.
        const float denomInv = constraint->velMultiplier[threadIndexInWarp];
        if (denomInv == 0.0f)
            continue;

        // first actor: cloth vertex (currently)
        const uint pairInd0 = uint(contactInfo.pairInd0);
        const float4 clothBC = constraint->barycentric0[threadIndexInWarp];
        const uint clothId = pxgScGetClothId(pairInd0);
        PxgFEMCloth cloth = clothes[clothId];
        const uint triId = pxgScGetClothElementIndex(pairInd0);

        // second actor: softbody tet
        const uint pairInd1 = uint(contactInfo.pairInd1);
        const float4 softBodyBC = constraint->barycentric1[threadIndexInWarp];
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        PxgSoftBody softbody = softbodies[softbodyId];
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetVertId = softbody.mSimTetIndices[tetId];

        const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];

        float4* clothAccumDelta = cloth.mAccumulatedDeltaPos;

        float4* softBodyAccumDelta = softbody.mSimDeltaPos;
        const float4 softBodyDelta0 = softBodyAccumDelta[tetVertId.x];
        const float4 softBodyDelta1 = softBodyAccumDelta[tetVertId.y];
        const float4 softBodyDelta2 = softBodyAccumDelta[tetVertId.z];
        const float4 softBodyDelta3 = softBodyAccumDelta[tetVertId.w];

        PxgVec3 softBodyDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx1 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx2 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx3 = pxgVec3(0.0f, 0.0f, 0.0f);

        const float frictionCoefficient = constraint->friction[threadIndexInWarp];
        float lambaN = lambdaNs[workIndex];

        if (clothBC.w == 0.0f) // colliding with cloth triangle
        {
            PxgVec3 clothDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 clothDx1 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 clothDx2 = pxgVec3(0.0f, 0.0f, 0.0f);
            const uint4 triVertId = cloth.mTriangleVertexIndices[triId];

            const float4 clothDelta0 = clothAccumDelta[triVertId.x];
            const float4 clothDelta1 = clothAccumDelta[triVertId.y];
            const float4 clothDelta2 = clothAccumDelta[triVertId.z];

            pxgSbTetTriCollisionConstraint(clothDx0, clothDx1, clothDx2, softBodyDx0, softBodyDx1, softBodyDx2,
                softBodyDx3, lambaN, denomInv, normal_pen, frictionCoefficient, clothDelta0, clothDelta1,
                clothDelta2, softBodyDelta0, softBodyDelta1, softBodyDelta2, softBodyDelta3, clothBC, softBodyBC);

            if (clothDelta0.w != 0.0f && clothBC.x > 1e-6f)
                pxgSbAtomicAddVec3W(&cloth.mDeltaPos[triVertId.x], clothDx0, 1.0f);

            if (clothDelta1.w != 0.0f && clothBC.y > 1e-6f)
                pxgSbAtomicAddVec3W(&cloth.mDeltaPos[triVertId.y], clothDx1, 1.0f);

            if (clothDelta2.w != 0.0f && clothBC.z > 1e-6f)
                pxgSbAtomicAddVec3W(&cloth.mDeltaPos[triVertId.z], clothDx2, 1.0f);

            if (softBodyDelta0.w != 0.0f && softBodyBC.x > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.x], softBodyDx0, 1.0f);

            if (softBodyDelta1.w != 0.0f && softBodyBC.y > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.y], softBodyDx1, 1.0f);

            if (softBodyDelta2.w != 0.0f && softBodyBC.z > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.z], softBodyDx2, 1.0f);

            if (softBodyDelta3.w != 0.0f && softBodyBC.w > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.w], softBodyDx3, 1.0f);
        }
        else // colliding with cloth vertex
        {
            PxgVec3 clothDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
            const float4 clothDelta0 = clothAccumDelta[triId];

            pxgSbTetVertexCollisionConstraint(clothDx0, softBodyDx0, softBodyDx1, softBodyDx2, softBodyDx3,
                lambaN, denomInv, normal_pen, frictionCoefficient, clothDelta0, softBodyDelta0, softBodyDelta1,
                softBodyDelta2, softBodyDelta3, softBodyBC);

            if (clothDelta0.w != 0.0f)
                pxgSbAtomicAddVec3W(&cloth.mDeltaPos[triId], clothDx0, 1.0f);

            if (softBodyDelta0.w != 0.0f && softBodyBC.x > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.x], softBodyDx0, 1.0f);

            if (softBodyDelta1.w != 0.0f && softBodyBC.y > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.y], softBodyDx1, 1.0f);

            if (softBodyDelta2.w != 0.0f && softBodyBC.z > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.z], softBodyDx2, 1.0f);

            if (softBodyDelta3.w != 0.0f && softBodyBC.w > 1e-6f)
                pxgSbAtomicAddVec3W(&softbody.mSimDelta[tetVertId.w], softBodyDx3, 1.0f);
        }

        lambdaNs[workIndex] = lambaN;
    }
}
#endif

// ---------------------------------------------------------------------------
// sb_solveOutputSSDeltaVLaunchTGS

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSSDeltaVLaunchTGS(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemFemContactInfo* contactInfos, PxgSoftBodySoftBodyConstraintBlock* constraints,
    uint* numContacts, float dt, float biasCoefficient, float2* appliedForces,
    PxsDeformableVolumeMaterialDataSB* materials)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfo contactInfo = contactInfos[workIndex];

        PxgSoftBodySoftBodyConstraintBlock* constraint = &constraints[workIndex / 32u];

        const uint pairInd0 = uint(contactInfo.pairInd0);
        const float4 barycentric0 = constraint->barycentric0[threadIndexInWarp];
        const uint softbodyId0 = pxgScGetSoftBodyId(pairInd0);
        PxgSoftBody softbody0 = softbodies[softbodyId0];
        const uint tetId0 = pxgScGetSoftBodyElementIndex(pairInd0);
        const uint4 tetrahedronId0 = softbody0.mSimTetIndices[tetId0];

        float4 invMasses0;
        const float4 pos0 = pxgSbComputeTetraContact(softbody0.mSimDeltaPos, tetrahedronId0, barycentric0,
            invMasses0);

        const uint pairInd1 = uint(contactInfo.pairInd1);
        const float4 barycentric1 = constraint->barycentric1[threadIndexInWarp];
        const uint softbodyId1 = pxgScGetSoftBodyId(pairInd1);
        PxgSoftBody softbody1 = softbodies[softbodyId1];
        const uint tetId1 = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetrahedronId1 = softbody1.mSimTetIndices[tetId1];

        float4 invMasses1;
        const float4 pos1 = pxgSbComputeTetraContact(softbody1.mSimDeltaPos, tetrahedronId1, barycentric1,
            invMasses1);

        const uint16_t globalMaterialIndex0 = softbody0.mMaterialIndices[tetId0];
        const uint16_t globalMaterialIndex1 = softbody1.mMaterialIndices[tetId1];

        const PxsDeformableVolumeMaterialDataSB material0 = materials[globalMaterialIndex0];
        const PxsDeformableVolumeMaterialDataSB material1 = materials[globalMaterialIndex1];
        const float dynamicFriction0 = material0.dynamicFriction;
        const float dynamicFriction1 = material1.dynamicFriction;
        const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;

        const float4 normal_pen = constraint->normal_pen[threadIndexInWarp];
        const PxgVec3 normal = pxgVec3(normal_pen.x, normal_pen.y, normal_pen.z);
        const float rest = normal_pen.w;

        const float velMultiplier = constraint->velMultiplier[threadIndexInWarp];

        const float4 relPos = pos1 - pos0;

        const float projectedErr = pxgDot(pxgVec3(relPos.x, relPos.y, relPos.z), normal) + rest;

        float2 appliedForce = appliedForces[workIndex];

        const PxgVec3 rPos = pxgVec3(relPos.x, relPos.y, relPos.z);

        const float normalPos = pxgDot(rPos, normal);

        PxgVec3 tanDir = rPos - normal * normalPos;
        const float tanDelta = pxgNormalize(tanDir);

        const float biasedErr = -projectedErr;

        // KS - clamp the maximum force. Normal force can only be +ve!
        const float deltaF = max(-appliedForce.x, (biasedErr)*velMultiplier);
        appliedForce.x += deltaF;

        const float friction = appliedForce.x * frictionCoefficient;

        const float requiredForce = tanDelta * velMultiplier;

        // requiredForce is always positive!
        const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
        appliedForce.y += deltaFr;

        if (deltaF != 0.0f || deltaFr != 0.0f)
        {
            const PxgVec3 deltaPos = (-(normal * deltaF) + tanDir * deltaFr) * biasCoefficient * dt;

            pxgSbUpdateTetraPosDelta(invMasses0, barycentric0, tetrahedronId0, deltaPos, softbody0.mSimDelta,
                1.0f);
            pxgSbUpdateTetraPosDelta(invMasses1, barycentric1, tetrahedronId1, -deltaPos, softbody1.mSimDelta,
                1.0f);
        }

        appliedForces[workIndex] = appliedForce;
    }
}
#endif

// ---------------------------------------------------------------------------
// queryRigidSoftBodyContactReferenceCount / solveRigidSoftBodyContact

void pxgSbQueryRigidSoftBodyContactReferenceCount(PxgSoftBody* softbodies,
    PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints, uint* numContacts,
    PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc,
    PxgSbVelocityReader velocityReader, float dt, float* appliedForces, uint* rigidBodyReferenceCounts,
    bool isTGS, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint gridDimX)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        const bool wasActive = pxgSbIsInCollision(contactInfo);
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint pairInd1 = contactInfo.pairInd1;

        PxgFemRigidConstraintBlock* constraint = &constraints[workIndex / 32u];
        const float4 fricTan0_invMass0 = constraint->fricTan0_invMass0[threadIndexInWarp];
        const float4 bc = constraint->barycentric[threadIndexInWarp];

        // First actor: rigid body
        const uint64_t tRigidId = pairInd0;
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(tRigidId);

        // Second actor: soft body
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetId < PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
        {
            // Check only if the constraint is active, without evaluating forces/impulses.
            const bool checkOnlyActivity = true;
            bool isActive = false;

            PxgSoftBody softbody = softbodies[softbodyId];

            PxgSbFEMCollision femCollision = pxgSbMakeFEMCollision(isTGS);

            const int globalRigidBodyId = pxgSbFEMGetGlobalRigidBodyId(prePrepDesc, rigidId, solverCoreDesc->numSolverBodies,
                artiCoreDesc->mMaxLinksPerArticulation);

            const PxgVec4 bcVec = pxgVec4(bc.x, bc.y, bc.z, bc.w);
            const PxgVec4 deformableInvMasses =
                pxgSbFEMReadSoftBody(femCollision, softbody, tetId, bc, (PxsDeformableVolumeMaterialDataSB*)0,
                    checkOnlyActivity);

            if (wasActive)
            {
                // Once activated, keep the contact pair active to maintain a
                // conservative reference count.
                isActive = true;
            }
            else
            {
                pxgSbFEMReadRigidBody(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w,
                    (uint*)0, (PxgSbMaterialData*)0);
                isActive = pxgSbFEMInitialize(femCollision, fricTan0_invMass0, constraint, appliedForces[workIndex],
                    rigidId, velocityReader, dt, bcVec, wasActive, checkOnlyActivity, threadIndexInWarp);

                if (isActive)
                {
                    pxgSbMarkInCollision(contactInfo);
                    contactInfos[workIndex] = contactInfo;
                }
            }

            if (isActive)
            {
                // Update soft body: increment the reference count of the four vertices.
                const uint4 tetrahedronId = softbody.mSimTetIndices[tetId];
                if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                    pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetrahedronId.x], 3u, 1.0f);

                if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                    pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetrahedronId.y], 3u, 1.0f);

                if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                    pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetrahedronId.z], 3u, 1.0f);

                if (bc.w > 1e-3f && deformableInvMasses.w != 0.0f)
                    pxgAtomicAddFloat4Comp(&softbody.mSimDelta[tetrahedronId.w], 3u, 1.0f);

                // Update rigidbody: increment the reference count of the rigid body.
                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                    InterlockedAdd(rigidBodyReferenceCounts[globalRigidBodyId], 1u);
            }
        }
    }
}

#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_queryRigidSoftContactReferenceCountLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints,
    uint* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float dt, float* appliedForces,
    uint* rigidBodyReferenceCounts)
{
    const bool isTGS = false;
    const PxgSbVelocityReader velocityReader = pxgSbMakeVelocityReader(prePrepDesc, solverCoreDesc, artiCoreDesc,
        sharedDesc, solverCoreDesc->numSolverBodies);
    pxgSbQueryRigidSoftBodyContactReferenceCount(softbodies, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, velocityReader, dt, appliedForces, rigidBodyReferenceCounts, isTGS,
        groupThreadId, groupId, blockDimX, gridDimX);
}
#endif

void pxgSbSolveRigidSoftBodyContact(PxgSoftBody* softbodies, PxgFemOtherContactInfo* contactInfos,
    PxgFemRigidConstraintBlock* constraints, uint* numContacts, PxgPrePrepDesc* prePrepDesc,
    PxgSolverCoreDesc* solverCoreDesc, PxgArticulationCoreDesc* artiCoreDesc, PxgSbVelocityReader velocityReader,
    float4* rigidDeltaVel, float* appliedForces, uint* rigidBodyReferenceCounts, float dt,
    PxsDeformableVolumeMaterialDataSB* materials, PxgSbMaterialData* rigidBodyMaterials, bool isTGS,
    uint3 groupThreadId, uint3 groupId, uint blockDimX, uint gridDimX)
{
    const uint tNumContacts = numContacts[0];

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgFemOtherContactInfo contactInfo = contactInfos[workIndex];
        const bool isActive = pxgSbIsInCollision(contactInfo);
        const uint64_t pairInd0 = contactInfo.pairInd0;
        const uint pairInd1 = contactInfo.pairInd1;

        PxgFemRigidConstraintBlock* constraint = &constraints[workIndex / 32u];
        const float4 fricTan0_invMass0 = constraint->fricTan0_invMass0[threadIndexInWarp];
        const float4 bc = constraint->barycentric[threadIndexInWarp];

        // First actor: rigid body
        const uint64_t tRigidId = pairInd0;
        const PxgNodeIndex rigidId = pxgSbBitCastNodeIndex(tRigidId);

        // Second actor: soft body
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetId < PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
        {
            const bool checkOnlyActivity = false;

            PxgSbFEMCollision femCollision = pxgSbMakeFEMCollision(isTGS);

            const int globalRigidBodyId = pxgSbFEMGetGlobalRigidBodyId(prePrepDesc, rigidId, solverCoreDesc->numSolverBodies,
                artiCoreDesc->mMaxLinksPerArticulation);
            PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
            float count = 0.0f;

            if (isActive)
            {
                PxgSoftBody softbody = softbodies[softbodyId];

                const PxgVec4 bcVec = pxgVec4(bc.x, bc.y, bc.z, bc.w);

                pxgSbFEMReadRigidBody(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w,
                    rigidBodyReferenceCounts, &rigidBodyMaterials[contactInfo.pxgGetRigidMaterialIndex()]);
                pxgSbFEMReadSoftBody(femCollision, softbody, tetId, bc, materials, checkOnlyActivity);

                pxgSbFEMInitialize(femCollision, fricTan0_invMass0, constraint, appliedForces[workIndex], rigidId,
                    velocityReader, dt, bcVec, isActive, checkOnlyActivity, threadIndexInWarp);

                // Compute soft body delta
                PxgVec3 deltaPos;
                appliedForces[workIndex] = pxgSbFEMComputeFEMChange(femCollision, deltaPos, dt);

                // Update soft body
                pxgSbFEMWriteSoftBody(femCollision, softbody, tetId, bc, deltaPos);

                // Compute rigid body delta
                if (fricTan0_invMass0.w != 0.0f && !pxgNodeIndexIsStaticBody(rigidId))
                {
                    count = 1.0f;
                    pxgSbFEMComputeRigidChange(femCollision, deltaLinVel0, deltaAngVel0, rigidId,
                        fricTan0_invMass0.w);
                }
            }

            // Update rigid body
            pxgSbFEMWriteRigidBody(rigidDeltaVel, deltaLinVel0, deltaAngVel0, workIndex, workIndex + tNumContacts,
                count);
        }
    }
}

// solve collision between soft body and primitives based on the sorted contact by rigid id
// store new velocity to rigid body buffer
#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftCollisionLaunch(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints,
    uint* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescPGS* sharedDesc, float4* rigidDeltaVel,
    float* appliedForces, uint* rigidBodyReferenceCounts, float dt, PxsDeformableVolumeMaterialDataSB* materials,
    PxgSbMaterialData* rigidBodyMaterials)
{
    const bool isTGS = false;
    const PxgSbVelocityReader velocityReader = pxgSbMakeVelocityReader(prePrepDesc, solverCoreDesc, artiCoreDesc,
        sharedDesc, solverCoreDesc->numSolverBodies);
    pxgSbSolveRigidSoftBodyContact(softbodies, contactInfos, constraints, numContacts, prePrepDesc, solverCoreDesc,
        artiCoreDesc, velocityReader, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, dt, materials,
        rigidBodyMaterials, isTGS, groupThreadId, groupId, blockDimX, gridDimX);
}
#endif

// TGS
#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_queryRigidSoftContactReferenceCountLaunchTGS(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints,
    uint* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescTGS* sharedDesc, float dt, float* appliedForces,
    uint* rigidBodyReferenceCounts)
{
    const bool isTGS = true;
    const PxgSbVelocityReader velocityReader = pxgSbMakeVelocityReaderTGS(prePrepDesc, solverCoreDesc, artiCoreDesc,
        sharedDesc, solverCoreDesc->numSolverBodies);
    pxgSbQueryRigidSoftBodyContactReferenceCount(softbodies, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, velocityReader, dt, appliedForces, rigidBodyReferenceCounts, isTGS,
        groupThreadId, groupId, blockDimX, gridDimX);
}
#endif

// solve collision between soft body and primitives based on the sorted contact by rigid id
// store new velocity to rigid body buffer
#if !PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftCollisionLaunchTGS(uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID, uint blockDimX, uint gridDimX,
    PxgSoftBody* softbodies, PxgFemOtherContactInfo* contactInfos, PxgFemRigidConstraintBlock* constraints,
    uint* numContacts, PxgPrePrepDesc* prePrepDesc, PxgSolverCoreDesc* solverCoreDesc,
    PxgArticulationCoreDesc* artiCoreDesc, PxgSolverSharedDescTGS* sharedDesc, float4* rigidDeltaVel,
    float* appliedForces, uint* rigidBodyReferenceCounts, float dt, PxsDeformableVolumeMaterialDataSB* materials,
    PxgSbMaterialData* rigidBodyMaterials)
{
    const bool isTGS = true;
    const PxgSbVelocityReader velocityReader = pxgSbMakeVelocityReaderTGS(prePrepDesc, solverCoreDesc, artiCoreDesc,
        sharedDesc, solverCoreDesc->numSolverBodies);
    pxgSbSolveRigidSoftBodyContact(softbodies, contactInfos, constraints, numContacts, prePrepDesc, solverCoreDesc,
        artiCoreDesc, velocityReader, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, dt, materials,
        rigidBodyMaterials, isTGS, groupThreadId, groupId, blockDimX, gridDimX);
}
#endif

#endif

#if PXG_WGSL
// PxgSoftBody (432 B) in host layout: every device pointer is an 8-byte tagged
// value whose low word is the arena byte offset.
struct PxgSoftBodyWgsl
{
    uint mTetMeshData;
    uint mTetMeshSurfaceHint;
    uint mTetIndices;
    uint mTetIndicesRemapTable;
    uint mTetraStresses;
    uint mTetraRestPoses;
    uint mTetraStressCoefficient;
    uint mTetraRotations;
    uint mPosition_InvMass;
    uint mRestPosition;
    uint mSimTetIndices;
    uint mSimVelocity_InvMass;
    uint mSimPosition_InvMass;
    uint mSimKinematicTarget;
    uint mVertsAreDeformed;
    uint mVertsCanNotDeform;
    uint mSimDeltaPos;
    uint mSimTetraRestPoses;
    uint mOrigQinv;
    uint mSimOrderedTetrahedrons;
    uint mSimJacobiVertIndices;
    uint mSimTetraRotations;
    uint mSimVelocity_invMassCP;
    uint mSimPosition_InvMassCP;
    uint mSimRemapOutputCP;
    uint mSimAccumulatedCopiesCP;
    uint mSimAccumulatedPartitionsCP;
    uint mVertsBarycentricInGridModel;
    uint mVertsRemapInGridModel;
    uint mTetsRemapColToSim;
    uint mTetsAccumulatedRemapColToSim;
    uint mSurfaceVertsHint;
    uint mSurfaceVertToTetRemap;
    uint mSimTetraMultipliers;
    uint mSimDelta;
    uint mPackedNodeBounds;
    uint mOrderedMaterialIndices;
    uint mMaterialIndices;
    uint mFilteringPairs;
    uint mNumFilterPairs;
    float mLinearDamping;
    float mMaxLinearVelocity;
    float mPenBiasClamp;
    float mSettlingThreshold;
    float mSleepThreshold;
    float mSettlingDamping;
    float mSelfCollisionFilterDistance;
    float mSelfCollisionStressTolerance;
    PxgQuat mInitialRotation;
    uint mNumVerts;
    uint mNumTets;
    uint mNumVertsGM;
    uint mNumTetsGM;
    uint mNumPartitionsGM;
    uint mElementIndex;
    uint mGpuRemapIndex;
    uint mActorFlags;
    uint mBodyFlags;
    uint mVolumeFlags;
    uint mSimPullIndices;
    uint mAwake;
    uint mNumTetsPerElement;
    uint mNumJacobiVertices;
    float mRestDistance;
    float mOriginalContactOffset;
    float mJacobiScale;
};

PxgSoftBodyWgsl pxgArenaLdSoftBodyWgsl(uint w)
{
    PxgSoftBodyWgsl d;
    d.mTetMeshData = pxgArenaU(w + 0u);
    d.mTetMeshSurfaceHint = pxgArenaU(w + 8u);
    d.mTetIndices = pxgArenaU(w + 16u);
    d.mTetIndicesRemapTable = pxgArenaU(w + 24u);
    d.mTetraStresses = pxgArenaU(w + 32u);
    d.mTetraRestPoses = pxgArenaU(w + 40u);
    d.mTetraStressCoefficient = pxgArenaU(w + 48u);
    d.mTetraRotations = pxgArenaU(w + 56u);
    d.mPosition_InvMass = pxgArenaU(w + 64u);
    d.mRestPosition = pxgArenaU(w + 72u);
    d.mSimTetIndices = pxgArenaU(w + 80u);
    d.mSimVelocity_InvMass = pxgArenaU(w + 88u);
    d.mSimPosition_InvMass = pxgArenaU(w + 96u);
    d.mSimKinematicTarget = pxgArenaU(w + 104u);
    d.mVertsAreDeformed = pxgArenaU(w + 112u);
    d.mVertsCanNotDeform = pxgArenaU(w + 120u);
    d.mSimDeltaPos = pxgArenaU(w + 128u);
    d.mSimTetraRestPoses = pxgArenaU(w + 136u);
    d.mOrigQinv = pxgArenaU(w + 144u);
    d.mSimOrderedTetrahedrons = pxgArenaU(w + 152u);
    d.mSimJacobiVertIndices = pxgArenaU(w + 160u);
    d.mSimTetraRotations = pxgArenaU(w + 168u);
    d.mSimVelocity_invMassCP = pxgArenaU(w + 176u);
    d.mSimPosition_InvMassCP = pxgArenaU(w + 184u);
    d.mSimRemapOutputCP = pxgArenaU(w + 192u);
    d.mSimAccumulatedCopiesCP = pxgArenaU(w + 200u);
    d.mSimAccumulatedPartitionsCP = pxgArenaU(w + 208u);
    d.mVertsBarycentricInGridModel = pxgArenaU(w + 216u);
    d.mVertsRemapInGridModel = pxgArenaU(w + 224u);
    d.mTetsRemapColToSim = pxgArenaU(w + 232u);
    d.mTetsAccumulatedRemapColToSim = pxgArenaU(w + 240u);
    d.mSurfaceVertsHint = pxgArenaU(w + 248u);
    d.mSurfaceVertToTetRemap = pxgArenaU(w + 256u);
    d.mSimTetraMultipliers = pxgArenaU(w + 264u);
    d.mSimDelta = pxgArenaU(w + 272u);
    d.mPackedNodeBounds = pxgArenaU(w + 280u);
    d.mOrderedMaterialIndices = pxgArenaU(w + 288u);
    d.mMaterialIndices = pxgArenaU(w + 296u);
    d.mFilteringPairs = pxgArenaU(w + 304u);
    d.mNumFilterPairs = pxgArenaU(w + 312u);
    d.mLinearDamping = pxgArenaF(w + 316u);
    d.mMaxLinearVelocity = pxgArenaF(w + 320u);
    d.mPenBiasClamp = pxgArenaF(w + 324u);
    d.mSettlingThreshold = pxgArenaF(w + 328u);
    d.mSleepThreshold = pxgArenaF(w + 332u);
    d.mSettlingDamping = pxgArenaF(w + 336u);
    d.mSelfCollisionFilterDistance = pxgArenaF(w + 340u);
    d.mSelfCollisionStressTolerance = pxgArenaF(w + 344u);
    d.mInitialRotation = pxgQuat(pxgArenaF(w + 348u), pxgArenaF(w + 352u), pxgArenaF(w + 356u), pxgArenaF(w + 360u));
    d.mNumVerts = pxgArenaU(w + 364u);
    d.mNumTets = pxgArenaU(w + 368u);
    d.mNumVertsGM = pxgArenaU(w + 372u);
    d.mNumTetsGM = pxgArenaU(w + 376u);
    d.mNumPartitionsGM = pxgArenaU(w + 380u);
    d.mElementIndex = pxgArenaU(w + 384u);
    d.mGpuRemapIndex = pxgArenaU(w + 388u);
    d.mActorFlags = pxgArenaLdU8(w + 392u);
    d.mBodyFlags = pxgArenaLdU8(w + 393u);
    d.mVolumeFlags = pxgArenaLdU16(w + 394u);
    d.mSimPullIndices = pxgArenaU(w + 400u);
    d.mAwake = pxgArenaU(w + 408u);
    d.mNumTetsPerElement = pxgArenaU(w + 412u);
    d.mNumJacobiVertices = pxgArenaU(w + 416u);
    d.mRestDistance = pxgArenaF(w + 420u);
    d.mOriginalContactOffset = pxgArenaF(w + 424u);
    d.mJacobiScale = pxgArenaF(w + 428u);
    return d;
}

[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_sleeping(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint softBodies, uint numActiveSoftBodies, uint activeId, float dt, float resetCounter,
    uint wakeCounters, uint stateChangedMask, uint blockDimX, uint gridDimX)
{
    const uint globalThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const bool active = globalThreadIdx < numActiveSoftBodies;

    bool stateChanged = false;
    if (active)
    {
        const uint id = pxgArenaU(activeId + globalThreadIdx * 4u);
        const PxgSoftBodyWgsl softBody = pxgArenaLdSoftBodyWgsl(softBodies + id * 432u);

        const bool reset = softBody.mAwake != 0u;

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
        pxgScSbSleepMasks[groupThreadId.x / 32u] = mask;

    GroupMemoryBarrierWithGroupSync();

    const uint startIdx = (groupId.x * blockDimX) / 32u;
    if (groupThreadId.x < PXG_SC_SB_NUM_WARPS_PREINTEGRATION &&
        (startIdx + groupThreadId.x) < ((numActiveSoftBodies + 31u) / 32u))
        pxgArenaSetU(stateChangedMask + (startIdx + groupThreadId.x) * 4u, pxgScSbSleepMasks[groupThreadId.x]);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_applyExternalDeltasLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, float invDt, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint curPositions = softbody.mSimPosition_InvMass;
    const uint vels = softbody.mSimVelocity_InvMass;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = softbody.mNumVertsGM;

    if (vertIdx < nbVerts)
    {
        const float4 pos = pxgArenaLdFloat4(curPositions + vertIdx * 16u);
        const float4 vel = pxgArenaLdFloat4(vels + vertIdx * 16u);

        float4 delta = pxgArenaLdFloat4(softbody.mSimDelta + vertIdx * 16u);

        const float scale = 1.0f / max(delta.w, 1.0f);

        delta.x *= scale;
        delta.y *= scale;
        delta.z *= scale;
        delta.w = 0.0f;

        const float4 newVel = vel + delta * invDt;

        pxgArenaStFloat4(curPositions + vertIdx * 16u, pos + delta);
        pxgArenaStFloat4(vels + vertIdx * 16u, newVel);

        pxgArenaStFloat4(softbody.mSimDeltaPos + vertIdx * 16u,
            pxgArenaLdFloat4(softbody.mSimDeltaPos + vertIdx * 16u) + delta);

        pxgArenaStFloat4(softbody.mSimDelta + vertIdx * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_applyDeformationDeltasLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, float invDt, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint curPositions = softbody.mSimPosition_InvMass;
    const uint vels = softbody.mSimVelocity_InvMass;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;
    const uint nbJacobiVerts = softbody.mNumJacobiVertices;

    if (groupThreadIdx < nbJacobiVerts)
    {
        const uint vertIdx = pxgArenaU(softbody.mSimJacobiVertIndices + groupThreadIdx * 4u);

        const float4 pos = pxgArenaLdFloat4(curPositions + vertIdx * 16u);
        const float4 vel = pxgArenaLdFloat4(vels + vertIdx * 16u);

        float4 delta = pxgArenaLdFloat4(softbody.mSimDelta + vertIdx * 16u);
        const float scale = softbody.mJacobiScale;

        delta.x *= scale;
        delta.y *= scale;
        delta.z *= scale;
        delta.w = 0.0f;

        const float4 newVel = vel + delta * invDt;

        pxgArenaStFloat4(curPositions + vertIdx * 16u, pos + delta);
        pxgArenaStFloat4(vels + vertIdx * 16u, newVel);

        pxgArenaStFloat4(softbody.mSimDeltaPos + vertIdx * 16u,
            pxgArenaLdFloat4(softbody.mSimDeltaPos + vertIdx * 16u) + delta);
        pxgArenaStFloat4(softbody.mSimDelta + vertIdx * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_finalizeVelocitiesLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, float invDt, float velocityScale, float dt,
    uint alwaysRunVelocityAveraging, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint deltaPos = softbody.mSimDeltaPos;
    const uint vels = softbody.mSimVelocity_InvMass;
    const uint positions = softbody.mSimPosition_InvMass;

    const uint vertIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbVerts = softbody.mNumVertsGM;

    bool awake = false;

    if (vertIdx < nbVerts)
    {
        const float settleTolerance = softbody.mSettlingThreshold * dt;
        const float tolerance = softbody.mSleepThreshold * dt;
        const float sleepDamping = 1.0f - min(1.0f, softbody.mSettlingDamping * dt);

        const float4 delta = pxgArenaLdFloat4(deltaPos + vertIdx * 16u);
        const PxgVec3 tDelta = pxgLoad3(delta);
        const PxgVec3 deltaVel = tDelta * invDt;
        const float4 pos = pxgArenaLdFloat4(positions + vertIdx * 16u);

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
                const float4 vel = pxgArenaLdFloat4(vels + vertIdx * 16u);
                PxgVec3 tVel = pxgLoad3(vel);

                if (alwaysRunVelocityAveraging != 0u &&
                    pxgMagnitudeSquared(deltaVel) < pxgMagnitudeSquared(tVel))
                    tVel = tVel * (velocityScale) + deltaVel * (1.0f - velocityScale);

                pxgArenaStFloat4(vels + vertIdx * 16u,
                    float4(velocityScaling * tVel.x, velocityScaling * tVel.y, velocityScaling * tVel.z, vel.w));
            }
        }
    }

    awake = pxgAny(awake);

    if ((groupThreadId.x & 31u) == 0u)
        pxgScSbIsAwake[groupThreadId.x / 32u] = awake ? 1u : 0u;

    GroupMemoryBarrierWithGroupSync();

    if (groupThreadId.x == 0u)
    {
        bool anyAwake = false;
        for (uint w = 0u; w < 32u; ++w)
        {
            if (pxgScSbIsAwake[w] != 0u)
                anyAwake = true;
        }
        if (anyAwake)
            pxgArenaSetU(gSoftbodies + softbodyId * 432u + 408u, 1u);
    }
}
#endif

#if PXG_WGSL
void pxgSbAtomicMaxFloatWgsl(uint address, float value)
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
[numthreads(32, 32, 1)]
void sb_gm_preIntegrateLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint softbodies, uint activeId, PxgVec3 gravity, float dt, uint isTGS,
    uint speculativeCCDContactOffset, uint externalForcesEveryTgsIterationEnabled, uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeId + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + id * 432u);

    const uint nbVerts = softbody.mNumVertsGM;
    const uint positions = softbody.mSimPosition_InvMass;
    const uint velocities = softbody.mSimVelocity_InvMass;
    const uint vertsDeformed = softbody.mVertsAreDeformed;
    const uint vertsCanNotDeform = softbody.mVertsCanNotDeform;

    const uint posDelta = softbody.mSimDeltaPos;

    const uint threadIdxInWarp = groupThreadId.x;
    const uint warpIndex = groupThreadId.y;

    const uint globalThreadIndex =
        threadIdxInWarp + PXG_WARP_SIZE * warpIndex + blockDimX * 32u * groupId.x;

    if (globalThreadIndex == 0u)
        pxgArenaSetU(softbodies + id * 432u + 408u, 0u);

    float maxMagVelSq = 0.0f;

    if ((softbody.mBodyFlags & PXG_SC_SB_BODY_KINEMATIC) != 0u)
    {
        const uint kinematicTargets = softbody.mSimKinematicTarget;

        if (globalThreadIndex < nbVerts && kinematicTargets != 0u)
        {
            const float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);
            const PxgVec3 pos = pxgVec3(tPos.x, tPos.y, tPos.z);
            const float4 tKinematicPos = pxgArenaLdFloat4(kinematicTargets + globalThreadIndex * 16u);
            const PxgVec3 kinematicPos = pxgVec3(tKinematicPos.x, tKinematicPos.y, tKinematicPos.z);

            const PxgVec3 delta = kinematicPos - pos;
            pxgArenaStFloat4(posDelta + globalThreadIndex * 16u, float4(delta.x, delta.y, delta.z, tPos.w));

            pxgArenaStFloat4(positions + globalThreadIndex * 16u, tKinematicPos);

            const float4 tVel = pxgArenaLdFloat4(velocities + globalThreadIndex * 16u);
            PxgVec3 vel = pxgVec3(tVel.x, tVel.y, tVel.z);
            vel += delta / dt;

            pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, 0.0f));

            pxgArenaStU8(vertsDeformed + globalThreadIndex, 0u);
            pxgArenaStU8(vertsCanNotDeform + globalThreadIndex, 0u);

            maxMagVelSq = pxgMagnitudeSquared(vel);
        }
    }
    else
    {
        if (globalThreadIndex < nbVerts)
        {
            float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);
            PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);
            const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);

            bool kinematic = false;
            if ((softbody.mVolumeFlags & PXG_SC_SB_VOLUME_PARTIALLY_KINEMATIC) != 0u)
            {
                const uint kinematicTargets = softbody.mSimKinematicTarget;
                if (kinematicTargets != 0u)
                {
                    const float4 tKinematicPos = pxgArenaLdFloat4(kinematicTargets + globalThreadIndex * 16u);
                    if (tKinematicPos.w == 0.0f)
                    {
                        const PxgVec3 kinematicPos = pxgVec3(tKinematicPos.x, tKinematicPos.y, tKinematicPos.z);
                        vel = (kinematicPos - oldPos) / dt;
                        kinematic = true;
                        tPos.w = 0.0f;
                    }
                }
            }

            if (tPos.w != 0.0f && !kinematic)
            {
                const float4 oldVel = pxgArenaLdFloat4(velocities + globalThreadIndex * 16u);
                vel = pxgVec3(oldVel.x, oldVel.y, oldVel.z);
                if (externalForcesEveryTgsIterationEnabled == 0u)
                {
                    if ((softbody.mActorFlags & PXG_SC_SB_ACTOR_DISABLE_GRAVITY) == 0u)
                        vel += gravity * dt;

                    const float damping = 1.0f - min(dt * softbody.mLinearDamping, 1.0f);
                    vel *= damping;
                }
            }

            const float maxVel = softbody.mMaxLinearVelocity;
            const float velMagSq = pxgMagnitudeSquared(vel);

            vel = (maxVel != PXG_SC_SB_MAX_F32 && maxVel * maxVel < velMagSq)
                ? maxVel / sqrt(velMagSq) * vel : vel;

            PxgVec3 delta = pxgVec3(0.0f, 0.0f, 0.0f);
            if (isTGS == 0u)
                delta += vel * dt;

            const PxgVec3 pos = oldPos + delta;
            pxgArenaStFloat4(positions + globalThreadIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));

            pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, tPos.w));

            pxgArenaStFloat4(posDelta + globalThreadIndex * 16u, float4(delta.x, delta.y, delta.z, tPos.w));

            pxgArenaStU8(vertsDeformed + globalThreadIndex, 0u);
            pxgArenaStU8(vertsCanNotDeform + globalThreadIndex, 0u);

            maxMagVelSq = pxgMagnitudeSquared(vel);
        }
    }

    pxgScSbMaxMagnitudeVelSq[warpIndex] = pxgWarpReductionMaxWgsl(maxMagVelSq);

    GroupMemoryBarrierWithGroupSync();

    if (warpIndex == 0u && threadIdxInWarp == 0u)
    {
        float maxMagInBlock = 0.0f;
        for (uint w = 0u; w < 32u; ++w)
            maxMagInBlock = max(maxMagInBlock, pxgScSbMaxMagnitudeVelSq[w]);

        maxMagInBlock = sqrt(maxMagInBlock) * dt;
        pxgSbAtomicMaxFloatWgsl(speculativeCCDContactOffset + id * 4u, maxMagInBlock);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_stepSoftbodyLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint softbodies, uint activeId, float dt, PxgVec3 gravity,
    uint externalForcesEveryTgsIterationEnabled, uint blockDimX, uint gridDimX)
{
    const uint id = pxgArenaU(activeId + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + id * 432u);

    const uint nbVerts = softbody.mNumVertsGM;
    const uint velocities = softbody.mSimVelocity_InvMass;
    const uint positions = softbody.mSimPosition_InvMass;

    const uint posDelta = softbody.mSimDeltaPos;

    const uint globalThreadIndex = groupThreadId.x + blockDimX * groupId.x;

    if (globalThreadIndex < nbVerts)
    {
        const float4 tPos = pxgArenaLdFloat4(positions + globalThreadIndex * 16u);
        const float4 pDelta = pxgArenaLdFloat4(posDelta + globalThreadIndex * 16u);
        const float4 v = pxgArenaLdFloat4(velocities + globalThreadIndex * 16u);
        PxgVec3 vel = pxgVec3(0.0f, 0.0f, 0.0f);
        const PxgVec3 oldPos = pxgVec3(tPos.x, tPos.y, tPos.z);
        vel = pxgVec3(v.x, v.y, v.z);

        if (externalForcesEveryTgsIterationEnabled != 0u)
        {
            if (tPos.w != 0.0f)
            {
                if ((softbody.mActorFlags & PXG_SC_SB_ACTOR_DISABLE_GRAVITY) == 0u)
                    vel += gravity * dt;

                const float damping = 1.0f - min(dt * softbody.mLinearDamping, 1.0f);
                vel *= damping;
            }

            const float maxVel = softbody.mMaxLinearVelocity;
            const float velMagSq = pxgMagnitudeSquared(vel);
            vel = (maxVel != PXG_SC_SB_MAX_F32 && maxVel * maxVel < velMagSq)
                ? maxVel / sqrt(velMagSq) * vel : vel;

            pxgArenaStFloat4(velocities + globalThreadIndex * 16u, float4(vel.x, vel.y, vel.z, v.w));
        }

        const PxgVec3 delta = vel * dt;

        const PxgVec3 pos = oldPos + delta;
        pxgArenaStFloat4(positions + globalThreadIndex * 16u, float4(pos.x, pos.y, pos.z, tPos.w));
        pxgArenaStFloat4(posDelta + globalThreadIndex * 16u,
            float4(pDelta.x + delta.x, pDelta.y + delta.y, pDelta.z + delta.z, tPos.w));
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_updateTetModelVertsLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numVerts = softbody.mNumVerts;

    if (groupThreadIdx < numVerts)
    {
        const uint barycentricCoordinates = softbody.mVertsBarycentricInGridModel;
        const uint remapTable = softbody.mVertsRemapInGridModel;
        const uint tetsGM = softbody.mSimTetIndices;
        const uint positionGM = softbody.mSimPosition_InvMass;

        const uint curPositions = softbody.mPosition_InvMass;

        const uint tetrahedronIdx = pxgArenaU(remapTable + groupThreadIdx * 4u);
        const uint4 tetInd = pxgArenaLdUint4(tetsGM + tetrahedronIdx * 16u);
        const float4 p0 = pxgArenaLdFloat4(positionGM + tetInd.x * 16u);
        const float4 p1 = pxgArenaLdFloat4(positionGM + tetInd.y * 16u);
        const float4 p2 = pxgArenaLdFloat4(positionGM + tetInd.z * 16u);
        const float4 p3 = pxgArenaLdFloat4(positionGM + tetInd.w * 16u);

        const float4 barycentric = pxgArenaLdFloat4(barycentricCoordinates + groupThreadIdx * 16u);

        const float4 newPos = p0 * barycentric.x + p1 * barycentric.y + p2 * barycentric.z + p3 * barycentric.w;
        pxgArenaStFloat4(curPositions + groupThreadIdx * 16u, newPos);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void sb_gm_zeroTetMultipliers(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numTets = softbody.mNumTetsGM;

    if (groupThreadIdx < numTets)
    {
        // PxgSpatialVector (24 B): linear.xyz @0, angular.xyz @12.
        const uint base = softbody.mSimTetraMultipliers + (groupThreadIdx / 32u) * 768u + (groupThreadIdx & 31u) * 24u;
        pxgArenaSetF(base + 0u, 0.0f);
        pxgArenaSetF(base + 4u, 0.0f);
        pxgArenaSetF(base + 8u, 0.0f);
        pxgArenaSetF(base + 12u, 0.0f);
        pxgArenaSetF(base + 16u, 0.0f);
        pxgArenaSetF(base + 20u, 0.0f);
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(1024, 1, 1)]
void sb_gm_cp_averageVertsLaunch(uint3 groupThreadId : SV_GroupThreadID, uint3 groupId : SV_GroupID,
    uint gSoftbodies, uint activeSoftbodies, float invDt, uint blockDimX, uint gridDimX)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    if ((softbody.mBodyFlags & PXG_SC_SB_BODY_KINEMATIC) != 0u ||
        softbody.mNumTetsPerElement != 1u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint numVerts = softbody.mNumVertsGM;
    const uint numTets = softbody.mNumTetsGM;

    if (groupThreadIdx < numVerts && numTets > 0u)
    {
        const uint numTetsPerElement = softbody.mNumTetsPerElement;
        const uint numElements = numTets / numTetsPerElement;
        const uint numVertsPerElement = numTetsPerElement == 1u ? 4u : 8u;

        const uint gridModelPoses = softbody.mSimPosition_InvMass;
        const uint gridModelVels = softbody.mSimVelocity_InvMass;
        const uint deltaPos = softbody.mSimDeltaPos;

        const uint curPositions = softbody.mSimPosition_InvMassCP;

        const uint accumulatedCopies = softbody.mSimAccumulatedCopiesCP;

        const uint offset = numElements * numVertsPerElement;

        const uint accumulatedPoses = curPositions + offset * 16u;

        const float4 pos_invMass = pxgArenaLdFloat4(gridModelPoses + groupThreadIdx * 16u);

        if (pos_invMass.w > 0.0f)
        {
            const uint startInd = groupThreadIdx == 0u
                ? 0u : pxgArenaU(accumulatedCopies + (groupThreadIdx - 1u) * 4u);
            const uint endInd = pxgArenaU(accumulatedCopies + groupThreadIdx * 4u);

            float4 diff = pxgArenaLdFloat4(accumulatedPoses + startInd * 16u) - pos_invMass;

            for (uint j = startInd + 1u; j < endInd; ++j)
            {
                const float4 newDiff = pxgArenaLdFloat4(accumulatedPoses + j * 16u) - pos_invMass;
                diff += newDiff;
            }

            const uint numCopies = endInd - startInd;
            const float scale = 1.0f / float(numCopies);

            diff.w = 0.0f;

            const float4 averageDelta = diff * scale;
            const float4 averagePos = pos_invMass + averageDelta;
            const float4 averageVel = pxgArenaLdFloat4(gridModelVels + groupThreadIdx * 16u) + averageDelta * invDt;

            pxgArenaStFloat4(gridModelPoses + groupThreadIdx * 16u, averagePos);
            pxgArenaStFloat4(gridModelVels + groupThreadIdx * 16u,
                float4(averageVel.x, averageVel.y, averageVel.z, pos_invMass.w));
            pxgArenaStFloat4(deltaPos + groupThreadIdx * 16u,
                pxgArenaLdFloat4(deltaPos + groupThreadIdx * 16u) + averageDelta);
        }
    }
}
#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_softbodyContactPrepareLaunch, arena form.
//
// PxgSoftBodySoftBodyConstraintBlock (1792 B: five 32-entry arrays) and
// PxgFemFemContactInfo carry device pointers / 64-bit ids; the WGSL path reads
// and writes them through 32-bit arena byte offsets.

struct PxgFemFemContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint auxInd;
};

PxgFemFemContactInfoWgsl pxgArenaLdFemFemContactInfoWgsl(uint w)
{
    PxgFemFemContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.auxInd = pxgArenaU(w + 12u);
    return d;
}

struct PxgSoftBodySoftBodyConstraintBlockWgsl
{
    uint barycentric0; // +0
    uint barycentric1; // +512
    uint normal_pen; // +1024
    uint velMultiplier; // +1536
    uint friction; // +1664
};

PxgSoftBodySoftBodyConstraintBlockWgsl pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(uint w)
{
    PxgSoftBodySoftBodyConstraintBlockWgsl d;
    d.barycentric0 = w + 0u;
    d.barycentric1 = w + 512u;
    d.normal_pen = w + 1024u;
    d.velMultiplier = w + 1536u;
    d.friction = w + 1664u;
    return d;
}

float pxgSbComputeInvMassWgsl(uint4 tetrahedronIdx, uint position_invmass, float4 barycentric)
{
    const float4 a = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.x * 16u);
    const float4 b = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.y * 16u);
    const float4 c = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.z * 16u);
    const float4 d = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.w * 16u);

    const float invMass =
        a.w * barycentric.x + b.w * barycentric.y + c.w * barycentric.z + d.w * barycentric.w;

    return pxgSbGetSoftBodyInvMass(invMass, barycentric);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_softbodyContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint contacts,
    uint normalPens,
    uint barycentrics0,
    uint barycentrics1,
    uint contactInfos,
    uint numContacts,
    uint constraints,
    uint softBodyAppliedForces,
    uint maxContacts)
{
    const uint tNumContacts = min(maxContacts, pxgArenaU(numContacts));

    if (groupThreadId.x == 0u && groupId.x == 0u)
        pxgArenaSetU(numContacts, tNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u, 0.0f);
        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u + 4u, 0.0f);

        const PxgFemFemContactInfoWgsl contactInfo =
            pxgArenaLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgSoftBodySoftBodyConstraintBlockWgsl constraint =
            pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(constraints + (workIndex / 32u) * 1792u);

        const uint pairInd0 = contactInfo.pairInd0Lo;

        const PxgSoftBodyWgsl softbody0 =
            pxgArenaLdSoftBodyWgsl(softbodies + pxgScGetSoftBodyId(pairInd0) * 432u);
        const uint tetInd0 = pxgScGetSoftBodyElementIndex(pairInd0);

        const uint pairInd1 = contactInfo.pairInd1;

        const PxgSoftBodyWgsl softbody1 =
            pxgArenaLdSoftBodyWgsl(softbodies + pxgScGetSoftBodyId(pairInd1) * 432u);
        const uint tetInd1 = pxgScGetSoftBodyElementIndex(pairInd1);

        const float rest = softbody0.mRestDistance + softbody1.mRestDistance;

        const uint4 tetrahedronIdx0 = pxgArenaLdUint4(softbody0.mSimTetIndices + tetInd0 * 16u);
        const uint position_invmass0 = softbody0.mSimPosition_InvMass;
        const uint4 tetrahedronIdx1 = pxgArenaLdUint4(softbody1.mSimTetIndices + tetInd1 * 16u);
        const uint position_invmass1 = softbody1.mSimPosition_InvMass;

        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);

        const float4 barycentric0 = pxgArenaLdFloat4(barycentrics0 + workIndex * 16u);
        const float4 barycentric1 = pxgArenaLdFloat4(barycentrics1 + workIndex * 16u);
        const float invMass0 =
            pxgSbComputeInvMassWgsl(tetrahedronIdx0, position_invmass0, barycentric0);
        const float invMass1 =
            pxgSbComputeInvMassWgsl(tetrahedronIdx1, position_invmass1, barycentric1);

        pxgArenaStFloat4(constraint.barycentric0 + threadIndexInWarp * 16u, barycentric0);
        pxgArenaStFloat4(constraint.barycentric1 + threadIndexInWarp * 16u, barycentric1);
        pxgArenaStFloat4(constraint.normal_pen + threadIndexInWarp * 16u,
            float4(-normal_pen.x, -normal_pen.y, -normal_pen.z, -rest + normal_pen.w));
        pxgArenaSetF(constraint.velMultiplier + threadIndexInWarp * 4u,
            1.0f / max(1e-16f, invMass0 + invMass1));
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_clothContactPrepareLaunch, arena form.
//
// PxgFEMCloth and the deformable material structs are not visible here (they
// live in pxg_sc_femcloth.slang); the partial mirrors below carry only the
// fields this kernel reads.

struct PxgSbFEMClothWgsl
{
    uint mPosition_InvMass; // +16
    uint mDynamicFrictions; // +48
    uint mMaterialIndices; // +56
    uint mTriangleVertexIndices; // +72
    uint mAccumulatedDeltaPos; // +256
    uint mDeltaPos; // +248
    uint mRestDistance; // +384
};

PxgSbFEMClothWgsl pxgSbLdFEMClothWgsl(uint w)
{
    PxgSbFEMClothWgsl d;
    d.mPosition_InvMass = pxgArenaU(w + 16u);
    d.mDynamicFrictions = pxgArenaU(w + 48u);
    d.mMaterialIndices = pxgArenaU(w + 56u);
    d.mTriangleVertexIndices = pxgArenaU(w + 72u);
    d.mAccumulatedDeltaPos = pxgArenaU(w + 256u);
    d.mDeltaPos = pxgArenaU(w + 248u);
    d.mRestDistance = pxgArenaU(w + 384u);
    return d;
}

// PxsDeformableSurfaceMaterialData / PxsDeformableVolumeMaterialDataSB carry
// dynamicFriction at offset 8.
float pxgSbLdDynamicFrictionWgsl(uint w) { return pxgArenaF(w + 8u); }

float4 pxgSbBarycentricProjectWgsl(uint4 tetrahedronIdx, uint position_invmass, float4 barycentric)
{
    const float4 a = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.x * 16u);
    const float4 b = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.y * 16u);
    const float4 c = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.z * 16u);
    const float4 d = pxgArenaLdFloat4(position_invmass + tetrahedronIdx.w * 16u);

    return a * barycentric.x + b * barycentric.y + c * barycentric.z + d * barycentric.w;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_clothContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint clothes,
    uint normalPens,
    uint barycentrics0,
    uint barycentrics1,
    uint contactInfos,
    uint numContacts,
    uint constraints,
    uint lambdaNs,
    uint maxContacts,
    uint softbodyMaterials,
    uint clothMaterials)
{
    const uint tNumContacts = min(maxContacts, pxgArenaU(numContacts));

    if (groupThreadId.x == 0u && groupId.x == 0u)
        pxgArenaSetU(numContacts, tNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(lambdaNs + workIndex * 4u, 0.0f);

        const PxgFemFemContactInfoWgsl contactInfo =
            pxgArenaLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgSoftBodySoftBodyConstraintBlockWgsl constraint =
            pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(constraints + (workIndex / 32u) * 1792u);

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint clothId = pxgScGetClothId(pairInd0);
        const PxgSbFEMClothWgsl cloth = pxgSbLdFEMClothWgsl(clothes + clothId * 400u);
        const uint triInd = pxgScGetClothElementIndex(pairInd0);

        const uint clothAccumulatedDelta = cloth.mAccumulatedDeltaPos;
        const float4 clothDelta = pxgArenaLdFloat4(clothAccumulatedDelta + triInd * 16u);

        const float4 clothBC = pxgArenaLdFloat4(barycentrics0 + workIndex * 16u);
        float clothFriction = 0.0f;
        float clothDenom = 0.0f;

        if (clothBC.w == 0.0f) // colliding with cloth triangle
        {
            const uint globalMaterialIndex =
                pxgArenaLdU16(cloth.mMaterialIndices + triInd * 2u);
            clothFriction = pxgSbLdDynamicFrictionWgsl(clothMaterials + globalMaterialIndex * 32u);

            const uint4 triVertId = pxgArenaLdUint4(cloth.mTriangleVertexIndices + triInd * 16u);
            const float clothW0 =
                pxgArenaF(clothAccumulatedDelta + triVertId.x * 16u + 12u);
            const float clothW1 =
                pxgArenaF(clothAccumulatedDelta + triVertId.y * 16u + 12u);
            const float clothW2 =
                pxgArenaF(clothAccumulatedDelta + triVertId.z * 16u + 12u);

            clothDenom = clothBC.x * clothBC.x * clothW0 + clothBC.y * clothBC.y * clothW1 +
                clothBC.z * clothBC.z * clothW2;
        }
        else // colliding with cloth vertex
        {
            clothFriction = pxgArenaF(cloth.mDynamicFrictions + triInd * 4u);
            const float clothW0 = pxgArenaF(clothAccumulatedDelta + triInd * 16u + 12u);

            clothDenom = clothW0;
        }

        // second actor: softbody tet
        const uint pairInd1 = contactInfo.pairInd1;
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetVertInd = pxgArenaLdUint4(softbody.mSimTetIndices + tetInd * 16u);
        const float4 softBodyBC = pxgArenaLdFloat4(barycentrics1 + workIndex * 16u);

        const uint softbodyAccumulatedDelta = softbody.mSimDeltaPos;
        const float4 softbodyDelta =
            pxgSbBarycentricProjectWgsl(tetVertInd, softbodyAccumulatedDelta, softBodyBC);

        const float softBodyW0 = pxgArenaF(softbodyAccumulatedDelta + tetVertInd.x * 16u + 12u);
        const float softBodyW1 = pxgArenaF(softbodyAccumulatedDelta + tetVertInd.y * 16u + 12u);
        const float softBodyW2 = pxgArenaF(softbodyAccumulatedDelta + tetVertInd.z * 16u + 12u);
        const float softBodyW3 = pxgArenaF(softbodyAccumulatedDelta + tetVertInd.w * 16u + 12u);

        const float softBodyDenom = softBodyBC.x * softBodyBC.x * softBodyW0 +
            softBodyBC.y * softBodyBC.y * softBodyW1 + softBodyBC.z * softBodyBC.z * softBodyW2 +
            softBodyBC.w * softBodyBC.w * softBodyW3;

        const uint materialIdx = pxgArenaLdU16(softbody.mMaterialIndices + tetInd * 2u);
        const float softbodyFriction =
            pxgSbLdDynamicFrictionWgsl(softbodyMaterials + materialIdx * 32u);

        const float thickness = cloth.mRestDistance + softbody.mRestDistance;
        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);
        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        const float pen = normal_pen.w - thickness -
            pxgDot(pxgLoad3(clothDelta - softbodyDelta), normal);
        const float denom = clothDenom + softBodyDenom;

        pxgArenaStFloat4(constraint.barycentric0 + threadIndexInWarp * 16u, clothBC);
        pxgArenaStFloat4(constraint.barycentric1 + threadIndexInWarp * 16u, softBodyBC);
        pxgArenaStFloat4(constraint.normal_pen + threadIndexInWarp * 16u,
            float4(normal.x, normal.y, normal.z, pen));
        pxgArenaSetF(constraint.velMultiplier + threadIndexInWarp * 4u,
            (denom == 0.0f) ? 0.0f : 1.0f / denom);
        pxgArenaSetF(constraint.friction + threadIndexInWarp * 4u,
            0.5f * (clothFriction + softbodyFriction));
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_particleContactPrepareLaunch, arena form.

// PxgFEMParticleConstraintBlock (1152 B: 32 normal_pen + 32 barycentric +
// 32 velMultiplier).
struct PxgSbFEMParticleConstraintBlockWgsl
{
    uint normal_pen; // +0
    uint barycentric; // +512
    uint velMultiplier; // +1024
};

PxgSbFEMParticleConstraintBlockWgsl pxgSbLdFEMParticleConstraintBlockWgsl(uint w)
{
    PxgSbFEMParticleConstraintBlockWgsl d;
    d.normal_pen = w + 0u;
    d.barycentric = w + 512u;
    d.velMultiplier = w + 1024u;
    return d;
}

struct PxgSbFemOtherContactInfoWgsl
{
    uint pairInd0Lo;
    uint pairInd0Hi;
    uint pairInd1;
    uint rigidMatInd;
};

PxgSbFemOtherContactInfoWgsl pxgSbLdFemOtherContactInfoWgsl(uint w)
{
    PxgSbFemOtherContactInfoWgsl d;
    d.pairInd0Lo = pxgArenaU(w + 0u);
    d.pairInd0Hi = pxgArenaU(w + 4u);
    d.pairInd1 = pxgArenaU(w + 8u);
    d.rigidMatInd = pxgArenaU(w + 12u);
    return d;
}

// PxgParticleSystem: mSortedDeltaP @160.
uint pxgSbLdSortedDeltaPWgsl(uint w) { return pxgArenaU(w + 160u); }

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_particleContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u, 0.0f);
        pxgArenaSetF(softBodyAppliedForces + workIndex * 8u + 4u, 0.0f);
        pxgArenaSetF(particleAppliedForces + workIndex * 8u, 0.0f);
        pxgArenaSetF(particleAppliedForces + workIndex * 8u + 4u, 0.0f);

        const PxgSbFemOtherContactInfoWgsl contactInfo =
            pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgSbFEMParticleConstraintBlockWgsl constraint =
            pxgSbLdFEMParticleConstraintBlockWgsl(spConstraints + (workIndex / 32u) * 1152u);

        const uint pairInd0Lo = contactInfo.pairInd0Lo;

        // pairInd0 = (particleSystemId << 32) | particleIndex, so the low word
        // is the particle index and the high word the particle-system id.
        const uint tParticleSystemId = contactInfo.pairInd0Hi;
        const uint tParticleIndex = contactInfo.pairInd0Lo;

        const uint pairInd1 = contactInfo.pairInd1;
        const PxgSoftBodyWgsl softbody =
            pxgArenaLdSoftBodyWgsl(softbodies + pxgScGetSoftBodyId(pairInd1) * 432u);
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);

        const uint4 tetrahedronIdx = pxgArenaLdUint4(softbody.mSimTetIndices + tetInd * 16u);
        const uint delta_invMassTet = softbody.mSimDeltaPos;

        const float4 contact = pxgArenaLdFloat4(contacts + workIndex * 16u);
        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);

        const float4 barycentric = pxgArenaLdFloat4(barycentrics + workIndex * 16u);
        const float4 tetDelta_invMass =
            pxgSbBarycentricProjectWgsl(tetrahedronIdx, delta_invMassTet, barycentric);
        const PxgVec3 tetDelta =
            pxgVec3(tetDelta_invMass.x, tetDelta_invMass.y, tetDelta_invMass.z);

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

        const uint sortedDeltaP = pxgSbLdSortedDeltaPWgsl(particlesystems + tParticleSystemId * 608u);
        const float4 delta_invMass = pxgArenaLdFloat4(sortedDeltaP + tParticleIndex * 16u);
        const PxgVec3 particleDelta = pxgVec3(delta_invMass.x, delta_invMass.y, delta_invMass.z);
        const float invMass0 = delta_invMass.w;
        const float pen =
            normal_pen.w - pxgDot(particleDelta - tetDelta, normal) - softbody.mRestDistance;

        const float sbMass = pxgSbGetSoftBodyInvMass(tetDelta_invMass.w, barycentric);

        const float unitResponse = invMass0 + sbMass;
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
// sb_solveOutputSCDeltaVLaunch, arena form.

void pxgSbAtomicAddVec3WWgsl(uint addr, PxgVec3 v, float w)
{
    pxgArenaAtomicAddF(addr + 0u, v.x);
    pxgArenaAtomicAddF(addr + 4u, v.y);
    pxgArenaAtomicAddF(addr + 8u, v.z);
    pxgArenaAtomicAddF(addr + 12u, w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSCDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint clothes,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint lambdaNs)
{
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfoWgsl contactInfo =
            pxgArenaLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);
        const PxgSoftBodySoftBodyConstraintBlockWgsl constraint =
            pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(constraints + (workIndex / 32u) * 1792u);

        const float denomInv = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);
        if (denomInv == 0.0f)
            continue;

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const float4 clothBC = pxgArenaLdFloat4(constraint.barycentric0 + threadIndexInWarp * 16u);
        const uint clothId = pxgScGetClothId(pairInd0);
        const PxgSbFEMClothWgsl cloth = pxgSbLdFEMClothWgsl(clothes + clothId * 400u);
        const uint triId = pxgScGetClothElementIndex(pairInd0);

        const uint pairInd1 = contactInfo.pairInd1;
        const float4 softBodyBC =
            pxgArenaLdFloat4(constraint.barycentric1 + threadIndexInWarp * 16u);
        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetVertId = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);

        const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);

        const uint clothAccumDelta = cloth.mAccumulatedDeltaPos;
        const uint softBodyAccumDelta = softbody.mSimDeltaPos;
        const float4 softBodyDelta0 = pxgArenaLdFloat4(softBodyAccumDelta + tetVertId.x * 16u);
        const float4 softBodyDelta1 = pxgArenaLdFloat4(softBodyAccumDelta + tetVertId.y * 16u);
        const float4 softBodyDelta2 = pxgArenaLdFloat4(softBodyAccumDelta + tetVertId.z * 16u);
        const float4 softBodyDelta3 = pxgArenaLdFloat4(softBodyAccumDelta + tetVertId.w * 16u);

        PxgVec3 softBodyDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx1 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx2 = pxgVec3(0.0f, 0.0f, 0.0f);
        PxgVec3 softBodyDx3 = pxgVec3(0.0f, 0.0f, 0.0f);

        const float frictionCoefficient = pxgArenaF(constraint.friction + threadIndexInWarp * 4u);
        float lambaN = pxgArenaF(lambdaNs + workIndex * 4u);

        const uint clothDeltaPos = cloth.mDeltaPos;
        const uint softBodyDelta = softbody.mSimDelta;

        if (clothBC.w == 0.0f) // colliding with cloth triangle
        {
            PxgVec3 clothDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 clothDx1 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 clothDx2 = pxgVec3(0.0f, 0.0f, 0.0f);
            const uint4 triVertId = pxgArenaLdUint4(cloth.mTriangleVertexIndices + triId * 16u);

            const float4 clothDelta0 = pxgArenaLdFloat4(clothAccumDelta + triVertId.x * 16u);
            const float4 clothDelta1 = pxgArenaLdFloat4(clothAccumDelta + triVertId.y * 16u);
            const float4 clothDelta2 = pxgArenaLdFloat4(clothAccumDelta + triVertId.z * 16u);

            pxgSbTetTriCollisionConstraint(clothDx0, clothDx1, clothDx2, softBodyDx0, softBodyDx1,
                softBodyDx2, softBodyDx3, lambaN, denomInv, normal_pen, frictionCoefficient,
                clothDelta0, clothDelta1, clothDelta2, softBodyDelta0, softBodyDelta1, softBodyDelta2,
                softBodyDelta3, clothBC, softBodyBC);

            if (clothDelta0.w != 0.0f && clothBC.x > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(clothDeltaPos + triVertId.x * 16u, clothDx0, 1.0f);

            if (clothDelta1.w != 0.0f && clothBC.y > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(clothDeltaPos + triVertId.y * 16u, clothDx1, 1.0f);

            if (clothDelta2.w != 0.0f && clothBC.z > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(clothDeltaPos + triVertId.z * 16u, clothDx2, 1.0f);

            if (softBodyDelta0.w != 0.0f && softBodyBC.x > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.x * 16u, softBodyDx0, 1.0f);

            if (softBodyDelta1.w != 0.0f && softBodyBC.y > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.y * 16u, softBodyDx1, 1.0f);

            if (softBodyDelta2.w != 0.0f && softBodyBC.z > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.z * 16u, softBodyDx2, 1.0f);

            if (softBodyDelta3.w != 0.0f && softBodyBC.w > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.w * 16u, softBodyDx3, 1.0f);
        }
        else // colliding with cloth vertex
        {
            PxgVec3 clothDx0 = pxgVec3(0.0f, 0.0f, 0.0f);
            const float4 clothDelta0 = pxgArenaLdFloat4(clothAccumDelta + triId * 16u);

            pxgSbTetVertexCollisionConstraint(clothDx0, softBodyDx0, softBodyDx1, softBodyDx2,
                softBodyDx3, lambaN, denomInv, normal_pen, frictionCoefficient, clothDelta0,
                softBodyDelta0, softBodyDelta1, softBodyDelta2, softBodyDelta3, softBodyBC);

            if (clothDelta0.w != 0.0f)
                pxgSbAtomicAddVec3WWgsl(clothDeltaPos + triId * 16u, clothDx0, 1.0f);

            if (softBodyDelta0.w != 0.0f && softBodyBC.x > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.x * 16u, softBodyDx0, 1.0f);

            if (softBodyDelta1.w != 0.0f && softBodyBC.y > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.y * 16u, softBodyDx1, 1.0f);

            if (softBodyDelta2.w != 0.0f && softBodyBC.z > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.z * 16u, softBodyDx2, 1.0f);

            if (softBodyDelta3.w != 0.0f && softBodyBC.w > 1e-6f)
                pxgSbAtomicAddVec3WWgsl(softBodyDelta + tetVertId.w * 16u, softBodyDx3, 1.0f);
        }

        pxgArenaSetF(lambdaNs + workIndex * 4u, lambaN);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveOutputSSDeltaVLaunch, arena form.

float4 pxgSbComputeTetraContactWgsl(uint vels, uint4 tetrahedronId, float4 barycentric,
    out float4 invMass)
{
    const float4 v0 = pxgArenaLdFloat4(vels + tetrahedronId.x * 16u);
    const float4 v1 = pxgArenaLdFloat4(vels + tetrahedronId.y * 16u);
    const float4 v2 = pxgArenaLdFloat4(vels + tetrahedronId.z * 16u);
    const float4 v3 = pxgArenaLdFloat4(vels + tetrahedronId.w * 16u);

    invMass = float4(v0.w, v1.w, v2.w, v3.w);

    return v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z + v3 * barycentric.w;
}

void pxgSbUpdateTetraPosDeltaWgsl(float4 invMasses, float4 barycentric, uint4 tetrahedronId,
    PxgVec3 deltaPos, uint outputDeltaPoses, float addition)
{
    if (invMasses.x > 0.0f && abs(barycentric.x) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.x * barycentric.x);
        pxgSbAtomicAddVec3WWgsl(outputDeltaPoses + tetrahedronId.x * 16u, dP, addition);
    }

    if (invMasses.y > 0.0f && abs(barycentric.y) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.y * barycentric.y);
        pxgSbAtomicAddVec3WWgsl(outputDeltaPoses + tetrahedronId.y * 16u, dP, addition);
    }

    if (invMasses.z > 0.0f && abs(barycentric.z) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.z * barycentric.z);
        pxgSbAtomicAddVec3WWgsl(outputDeltaPoses + tetrahedronId.z * 16u, dP, addition);
    }

    if (invMasses.w > 0.0f && abs(barycentric.w) > 1e-6f)
    {
        const PxgVec3 dP = deltaPos * (invMasses.w * barycentric.w);
        pxgSbAtomicAddVec3WWgsl(outputDeltaPoses + tetrahedronId.w * 16u, dP, addition);
    }
}

uint pxgSbLdMaterialIndexWgsl(uint w) { return pxgArenaLdU16(w); }

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSSDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    float dt,
    float biasCoefficient,
    uint appliedForces,
    uint materials)
{
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfoWgsl contactInfo =
            pxgArenaLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgSoftBodySoftBodyConstraintBlockWgsl constraint =
            pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(constraints + (workIndex / 32u) * 1792u);

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const float4 barycentric0 = pxgArenaLdFloat4(constraint.barycentric0 + threadIndexInWarp * 16u);
        const uint softbodyId0 = pxgScGetSoftBodyId(pairInd0);
        const PxgSoftBodyWgsl softbody0 = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId0 * 432u);
        const uint tetId0 = pxgScGetSoftBodyElementIndex(pairInd0);
        const uint4 tetrahedronId0 = pxgArenaLdUint4(softbody0.mSimTetIndices + tetId0 * 16u);

        float4 invMasses0;
        const float4 pos0 = pxgSbComputeTetraContactWgsl(softbody0.mSimPosition_InvMass, tetrahedronId0,
            barycentric0, invMasses0);
        const float4 vel0 = pxgSbComputeTetraContactWgsl(softbody0.mSimVelocity_InvMass, tetrahedronId0,
            barycentric0, invMasses0);

        const uint pairInd1 = contactInfo.pairInd1;
        const float4 barycentric1 = pxgArenaLdFloat4(constraint.barycentric1 + threadIndexInWarp * 16u);
        const uint softbodyId1 = pxgScGetSoftBodyId(pairInd1);
        const PxgSoftBodyWgsl softbody1 = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId1 * 432u);
        const uint tetId1 = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetrahedronId1 = pxgArenaLdUint4(softbody1.mSimTetIndices + tetId1 * 16u);

        float4 invMasses1;
        const float4 pos1 = pxgSbComputeTetraContactWgsl(softbody1.mSimPosition_InvMass, tetrahedronId1,
            barycentric1, invMasses1);
        const float4 vel1 = pxgSbComputeTetraContactWgsl(softbody1.mSimVelocity_InvMass, tetrahedronId1,
            barycentric1, invMasses1);

        const uint globalMaterialIndex0 = pxgSbLdMaterialIndexWgsl(softbody0.mMaterialIndices + tetId0 * 2u);
        const uint globalMaterialIndex1 = pxgSbLdMaterialIndexWgsl(softbody1.mMaterialIndices + tetId1 * 2u);
        const float dynamicFriction0 = pxgSbLdDynamicFrictionWgsl(materials + globalMaterialIndex0 * 32u);
        const float dynamicFriction1 = pxgSbLdDynamicFrictionWgsl(materials + globalMaterialIndex1 * 32u);

        const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
        const PxgVec3 linVel0 = pxgVec3(vel0.x, vel0.y, vel0.z);
        const PxgVec3 linVel1 = pxgVec3(vel1.x, vel1.y, vel1.z);

        const PxgVec3 relVel = linVel1 - linVel0;

        const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
        const PxgVec3 normal = pxgVec3(normal_pen.x, normal_pen.y, normal_pen.z);
        const float rest = normal_pen.w;

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const float4 relPos = pos1 - pos0;

        const float projectedErr = pxgDot(pxgVec3(relPos.x, relPos.y, relPos.z), normal) + rest;

        float2 appliedForce;
        appliedForce.x = pxgArenaF(appliedForces + workIndex * 8u);
        appliedForce.y = pxgArenaF(appliedForces + workIndex * 8u + 4u);

        const float normalVel = pxgDot(relVel, normal);

        PxgVec3 tanDir = relVel - normal * normalVel;
        const float fricVel = pxgNormalize(tanDir);

        const float biasedErr = -projectedErr * biasCoefficient;

        const float deltaF = max(-appliedForce.x, (biasedErr - normalVel) * velMultiplier);
        appliedForce.x += deltaF;

        const float friction = appliedForce.x * frictionCoefficient;

        const float requiredForce = fricVel * velMultiplier;

        const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
        appliedForce.y += deltaFr;

        if (deltaF != 0.0f || deltaFr != 0.0f)
        {
            const PxgVec3 deltaPos = (-(normal * deltaF) + tanDir * deltaFr) * dt;

            pxgSbUpdateTetraPosDeltaWgsl(invMasses0, barycentric0, tetrahedronId0, deltaPos,
                softbody0.mSimDelta, 1.0f);
            pxgSbUpdateTetraPosDeltaWgsl(invMasses1, barycentric1, tetrahedronId1, -deltaPos,
                softbody1.mSimDelta, 1.0f);
        }

        pxgArenaSetF(appliedForces + workIndex * 8u, appliedForce.x);
        pxgArenaSetF(appliedForces + workIndex * 8u + 4u, appliedForce.y);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveOutputParticleDeltaVLaunch, arena form.

// PxgParticleSystem fields this kernel reads (608 B layout).
struct PxgSbParticleSystemFullWgsl
{
    uint mSortedPhaseArray; // +40
    uint mParticleMaterials; // +80
    uint mSortedDeltaP; // +160
    uint mParticleMaterialStride; // +592
    uint mPhaseGroupToMaterialHandle; // +600
};

PxgSbParticleSystemFullWgsl pxgSbLdParticleSystemFullWgsl(uint w)
{
    PxgSbParticleSystemFullWgsl d;
    d.mSortedPhaseArray = pxgArenaU(w + 40u);
    d.mParticleMaterials = pxgArenaU(w + 80u);
    d.mSortedDeltaP = pxgArenaU(w + 160u);
    d.mParticleMaterialStride = pxgArenaU(w + 592u);
    d.mPhaseGroupToMaterialHandle = pxgArenaU(w + 600u);
    return d;
}

// PxsPBDMaterialData: friction at offset 0.
float pxgSbGetPBDMaterialFrictionWgsl(uint materials, uint id, uint stride)
{
    return pxgArenaF(materials + id * stride);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputParticleDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint particlesystems,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint deltaP,
    uint appliedForces,
    float relaxation,
    uint materials)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgSbFemOtherContactInfoWgsl contactInfo =
            pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgSbFEMParticleConstraintBlockWgsl constraint =
            pxgSbLdFEMParticleConstraintBlockWgsl(constraints + (workIndex / 32u) * 1152u);

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const uint particleSystemId = contactInfo.pairInd0Hi;
        const PxgSbParticleSystemFullWgsl particleSystem =
            pxgSbLdParticleSystemFullWgsl(particlesystems + particleSystemId * 608u);
        const uint particleIndex = pairInd0;

        const float4 deltaP_invMass = pxgArenaLdFloat4(particleSystem.mSortedDeltaP + particleIndex * 16u);
        const float invMass0 = deltaP_invMass.w;

        if (invMass0 != 0.0f)
        {
            const uint phases = particleSystem.mSortedPhaseArray;
            const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

            const uint phase = pxgArenaU(phases + particleIndex * 4u);
            const uint group = pxgSbGetGroup(phase);
            const uint mi = uint(pxgArenaLdU16(phaseToMat + group * 2u));
            const float dynamicFriction0 = pxgSbGetPBDMaterialFrictionWgsl(
                particleSystem.mParticleMaterials, mi, particleSystem.mParticleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = pxgArenaLdFloat4(constraint.barycentric + threadIndexInWarp * 16u);
            const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
            const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
            const uint4 tetrahedronId1 = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);

            const uint globalMaterialIndex = pxgArenaLdU16(softbody.mMaterialIndices + tetId * 2u);
            const float dynamicFriction1 =
                pxgSbLdDynamicFrictionWgsl(materials + globalMaterialIndex * 32u);
            float4 invMasses1;
            const float4 delta1 = pxgSbComputeTetraContactWgsl(softbody.mSimDeltaPos, tetrahedronId1,
                barycentric, invMasses1);

            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(deltaP_invMass.x, deltaP_invMass.y, deltaP_invMass.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce;
            appliedForce.x = pxgArenaF(appliedForces + workIndex * 8u);
            appliedForce.y = pxgArenaF(appliedForces + workIndex * 8u + 4u);

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;

            const float requiredForce = fricDelta * velMultiplier;

            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaV = ((-normal * deltaF) + tanDir * deltaFr) * invMass0 * relaxation;
            float w = 0.0f;
            if (deltaF != 0.0f || deltaFr != 0.0f)
                w = 1.0f;

            pxgArenaStFloat4(deltaP + workIndex * 16u, float4(deltaV.x, deltaV.y, deltaV.z, w));

            pxgArenaSetF(appliedForces + workIndex * 8u, appliedForce.x);
            pxgArenaSetF(appliedForces + workIndex * 8u + 4u, appliedForce.y);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// PxgFEMFEMAttachmentConstraint (1536 B: two float4 arrays + two uint64
// arrays) in arena form.
struct PxgSbFEMFEMAttachmentConstraintWgsl
{
    uint barycentric0; // +0
    uint barycentric1; // +512
    uint elemId0; // +1024 (lo/hi interleaved)
    uint elemId1; // +1280
};

PxgSbFEMFEMAttachmentConstraintWgsl pxgSbLdFEMFEMAttachmentConstraintWgsl(uint w)
{
    PxgSbFEMFEMAttachmentConstraintWgsl d;
    d.barycentric0 = w + 0u;
    d.barycentric1 = w + 512u;
    d.elemId0 = w + 1024u;
    d.elemId1 = w + 1280u;
    return d;
}

void pxgSbUpdateTetPositionDeltaWgsl(uint outputDeltaPositions, uint4 tetVertIndices,
    PxgVec3 deltaPosition, float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + tetVertIndices.x * 16u,
            deltaPosition * invMassBary.x, constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + tetVertIndices.y * 16u,
            deltaPosition * invMassBary.y, constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + tetVertIndices.z * 16u,
            deltaPosition * invMassBary.z, constraintWeight);
    if (invMassBary.w > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + tetVertIndices.w * 16u,
            deltaPosition * invMassBary.w, constraintWeight);
}

// ---------------------------------------------------------------------------
// sb_solveOutputSoftBodyAttachmentDeltaVLaunch, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSoftBodyAttachmentDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint attachments,
    uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgSbFEMFEMAttachmentConstraintWgsl constraint =
            pxgSbLdFEMFEMAttachmentConstraintWgsl(attachments + index * 1536u);

        const uint elemId1 = pxgArenaU(constraint.elemId1 + offset * 8u);
        const uint softBodyId1 = elemId1 >> PXG_SC_BITSHIFT_TET_ID;
        const uint tetrahedronIdx1 = pxgScGetSoftBodyElementIndex(elemId1);
        const PxgSoftBodyWgsl softbody1 = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId1 * 432u);
        const uint simPos1 = softbody1.mSimPosition_InvMass;
        const uint simTets1 = softbody1.mSimTetIndices;
        const uint4 tetInd1 = pxgArenaLdUint4(simTets1 + tetrahedronIdx1 * 16u);
        const float4 bary1 = pxgArenaLdFloat4(constraint.barycentric1 + offset * 16u);

        const float4 p10 = pxgArenaLdFloat4(simPos1 + tetInd1.x * 16u);
        const float4 p11 = pxgArenaLdFloat4(simPos1 + tetInd1.y * 16u);
        const float4 p12 = pxgArenaLdFloat4(simPos1 + tetInd1.z * 16u);
        const float4 p13 = pxgArenaLdFloat4(simPos1 + tetInd1.w * 16u);
        const float4 pos1 = p10 * bary1.x + p11 * bary1.y + p12 * bary1.z + p13 * bary1.w;

        const uint elemInd0 = pxgArenaU(constraint.elemId0 + offset * 8u);
        const uint softBodyId0 = elemInd0 >> PXG_SC_BITSHIFT_TET_ID;
        const uint tetrahedronIdx0 = pxgScGetSoftBodyElementIndex(elemInd0);
        const float4 bary0 = pxgArenaLdFloat4(constraint.barycentric0 + offset * 16u);
        const PxgSoftBodyWgsl softbody0 = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId0 * 432u);
        const uint simPos0 = softbody0.mSimPosition_InvMass;
        const uint simTets0 = softbody0.mSimTetIndices;
        const uint4 tetInd0 = pxgArenaLdUint4(simTets0 + tetrahedronIdx0 * 16u);

        const float4 p00 = pxgArenaLdFloat4(simPos0 + tetInd0.x * 16u);
        const float4 p01 = pxgArenaLdFloat4(simPos0 + tetInd0.y * 16u);
        const float4 p02 = pxgArenaLdFloat4(simPos0 + tetInd0.z * 16u);
        const float4 p03 = pxgArenaLdFloat4(simPos0 + tetInd0.w * 16u);
        const float4 pos0 = p00 * bary0.x + p01 * bary0.y + p02 * bary0.z + p03 * bary0.w;

        const uint accumDeltaV1 = softbody1.mSimDelta;
        const uint accumDeltaV0 = softbody0.mSimDelta;

        const float4 relPos1 = (pos1 - pos0);

        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);

        const float4 b0w = float4(bary0.x * p00.w, bary0.y * p01.w, bary0.z * p02.w, bary0.w * p03.w);
        const float4 b1w = float4(bary1.x * p10.w, bary1.y * p11.w, bary1.z * p12.w, bary1.w * p13.w);

        const float wTot0 = b0w.x * bary0.x + b0w.y * bary0.y + b0w.z * bary0.z + b0w.w * bary0.w;
        const float wTot1 = b1w.x * bary1.x + b1w.y * bary1.y + b1w.z * bary1.z + b1w.w * bary1.w;
        const float wTot = wTot0 + wTot1;

        if (wTot > 0.0f)
        {
            const PxgVec3 delta = error * (1.0f / wTot);
            pxgSbUpdateTetPositionDeltaWgsl(accumDeltaV1, tetInd1, -delta, b1w, 1.0f);
            pxgSbUpdateTetPositionDeltaWgsl(accumDeltaV0, tetInd0, delta, b0w, 1.0f);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveOutputClothAttachmentDeltaVLaunch, arena form.

void pxgSbUpdateTriPositionDeltaWgsl(uint outputDeltaPositions, uint4 triVertIndices,
    PxgVec3 deltaPosition, float4 invMassBary, float constraintWeight)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + triVertIndices.x * 16u,
            deltaPosition * invMassBary.x, constraintWeight);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + triVertIndices.y * 16u,
            deltaPosition * invMassBary.y, constraintWeight);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3WWgsl(outputDeltaPositions + triVertIndices.z * 16u,
            deltaPosition * invMassBary.z, constraintWeight);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputClothAttachmentDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint clothes,
    uint attachments,
    uint numAttachments)
{
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgSbFEMFEMAttachmentConstraintWgsl constraint =
            pxgSbLdFEMFEMAttachmentConstraintWgsl(attachments + index * 1536u);
        const uint elemId1 = pxgArenaU(constraint.elemId1 + offset * 8u);
        const uint softBodyId = elemId1 >> PXG_SC_BITSHIFT_TET_ID;
        const uint tetrahedronIdx = pxgScGetSoftBodyElementIndex(elemId1);

        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId * 432u);
        const uint simPos = softbody.mSimPosition_InvMass;
        const uint simTets = softbody.mSimTetIndices;
        const uint4 tetInd = pxgArenaLdUint4(simTets + tetrahedronIdx * 16u);
        const float4 bary1 = pxgArenaLdFloat4(constraint.barycentric1 + offset * 16u);

        const float4 sp0 = pxgArenaLdFloat4(simPos + tetInd.x * 16u);
        const float4 sp1 = pxgArenaLdFloat4(simPos + tetInd.y * 16u);
        const float4 sp2 = pxgArenaLdFloat4(simPos + tetInd.z * 16u);
        const float4 sp3 = pxgArenaLdFloat4(simPos + tetInd.w * 16u);
        const float4 pos1 = sp0 * bary1.x + sp1 * bary1.y + sp2 * bary1.z + sp3 * bary1.w;

        const uint elemInd0 = pxgArenaU(constraint.elemId0 + offset * 8u);
        const uint clothId = pxgScGetClothId(elemInd0);
        const uint elementId = pxgScGetClothElementIndex(elemInd0);
        const float4 bary0 = pxgArenaLdFloat4(constraint.barycentric0 + offset * 16u);
        const PxgSbFEMClothWgsl cloth = pxgSbLdFEMClothWgsl(clothes + clothId * 400u);
        const uint clothPos = cloth.mPosition_InvMass;
        const uint4 triInd = pxgArenaLdUint4(cloth.mTriangleVertexIndices + elementId * 16u);

        const float4 cp0 = pxgArenaLdFloat4(clothPos + triInd.x * 16u);
        const float4 cp1 = pxgArenaLdFloat4(clothPos + triInd.y * 16u);
        const float4 cp2 = pxgArenaLdFloat4(clothPos + triInd.z * 16u);
        const float4 pos0 = cp0 * bary0.x + cp1 * bary0.y + cp2 * bary0.z;

        const uint accumDeltaV1 = softbody.mSimDelta;
        const uint accumDeltaV0 = cloth.mDeltaPos;

        const float4 relPos1 = (pos1 - pos0);
        const PxgVec3 error = pxgVec3(relPos1.x, relPos1.y, relPos1.z);

        const float4 b0w = float4(bary0.x * cp0.w, bary0.y * cp1.w, bary0.z * cp2.w, 0.0f);
        const float4 b1w = float4(bary1.x * sp0.w, bary1.y * sp1.w, bary1.z * sp2.w, bary1.w * sp3.w);

        const float wTot0 = b0w.x * bary0.x + b0w.y * bary0.y + b0w.z * bary0.z;
        const float wTot1 = b1w.x * bary1.x + b1w.y * bary1.y + b1w.z * bary1.z + b1w.w * bary1.w;
        const float wTot = wTot0 + wTot1;
        if (wTot > 0.0f)
        {
            const PxgVec3 delta = error * (1.0f / wTot);
            pxgSbUpdateTetPositionDeltaWgsl(accumDeltaV1, tetInd, -delta, b1w, 1.0f);
            pxgSbUpdateTriPositionDeltaWgsl(accumDeltaV0, triInd, delta, b0w, 1.0f);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// pxgSbComputeTetrahedronRotations / sb_updateTetrahedraRotationsLaunch,
// arena form.

PxgMat33 pxgSbLdMat33Wgsl(uint w)
{
    PxgMat33 m;
    m.column0 = pxgArenaLdVec3(w + 0u);
    m.column1 = pxgArenaLdVec3(w + 12u);
    m.column2 = pxgArenaLdVec3(w + 24u);
    return m;
}

void pxgSbComputeTetrahedronRotationsWgsl(uint tetmeshTetIndices, uint tetrahedronIdx,
    uint tetmeshVerts, uint restPoses, uint tetRotations, PxgQuat initialRotation)
{
    const uint4 tetInd = pxgArenaLdUint4(tetmeshTetIndices + tetrahedronIdx * 16u);
    const float4 v0 = pxgArenaLdFloat4(tetmeshVerts + tetInd.x * 16u);
    const float4 v1 = pxgArenaLdFloat4(tetmeshVerts + tetInd.y * 16u);
    const float4 v2 = pxgArenaLdFloat4(tetmeshVerts + tetInd.z * 16u);
    const float4 v3 = pxgArenaLdFloat4(tetmeshVerts + tetInd.w * 16u);

    const PxgVec3 u1 = pxgLoad3(v1 - v0);
    const PxgVec3 u2 = pxgLoad3(v2 - v0);
    const PxgVec3 u3 = pxgLoad3(v3 - v0);

    const PxgMat33 Qinv = pxgSbLdMat33Wgsl(restPoses + tetrahedronIdx * 36u);

    const PxgMat33 P = pxgSbMat33(u1, u2, u3);

    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    const float4 tetR = pxgArenaLdFloat4(tetRotations + tetrahedronIdx * 16u);

    PxgQuat q = pxgQuat(tetR.x, tetR.y, tetR.z, tetR.w);

    if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
        q = initialRotation;

    pxgSbExtractRotation(F, q, 100);

    pxgArenaStFloat4(tetRotations + tetrahedronIdx * 16u, float4(q.x, q.y, q.z, q.w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_updateTetrahedraRotationsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTets;

    if ((softbody.mVolumeFlags & PXG_SC_SB_VOLUME_COMPUTE_STRESS_TENSOR) != 0u ||
        (softbody.mBodyFlags & PXG_SC_SB_BODY_DISABLE_SELF_COLLISION) == 0u)
    {
        if (tetrahedronIdx < nbTets)
        {
            const PxgQuat initialRotation = softbody.mInitialRotation;

            pxgSbComputeTetrahedronRotationsWgsl(softbody.mTetIndices, tetrahedronIdx,
                softbody.mPosition_InvMass, softbody.mTetraRestPoses, softbody.mTetraRotations,
                initialRotation);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// pxgSbComputeSimTetrahedronRotations / sb_gm_updateTetrahedraRotationsLaunch,
// arena form.

PxgMat33 pxgSbLdMat33BlockWgsl(uint w, uint t)
{
    const float4 v0 = pxgArenaLdFloat4(w + 0u + t * 16u);
    const float4 v1 = pxgArenaLdFloat4(w + 512u + t * 16u);
    const float v2 = pxgArenaF(w + 1024u + t * 4u);

    PxgMat33 mat;
    mat.column0 = pxgVec3(v0.x, v0.y, v0.z);
    mat.column1 = pxgVec3(v0.w, v1.x, v1.y);
    mat.column2 = pxgVec3(v1.z, v1.w, v2);
    return mat;
}

void pxgSbComputeSimTetrahedronRotationsWgsl(uint tetmeshTetIndices, uint tetrahedronIdx,
    uint tetmeshVerts, uint restPoses, uint tetRotations, PxgQuat initialRotation)
{
    const uint4 tetInd = pxgArenaLdUint4(tetmeshTetIndices + tetrahedronIdx * 16u);
    const float4 v0 = pxgArenaLdFloat4(tetmeshVerts + tetInd.x * 16u);
    const float4 v1 = pxgArenaLdFloat4(tetmeshVerts + tetInd.y * 16u);
    const float4 v2 = pxgArenaLdFloat4(tetmeshVerts + tetInd.z * 16u);
    const float4 v3 = pxgArenaLdFloat4(tetmeshVerts + tetInd.w * 16u);

    const PxgVec3 u1 = pxgLoad3(v1 - v0);
    const PxgVec3 u2 = pxgLoad3(v2 - v0);
    const PxgVec3 u3 = pxgLoad3(v3 - v0);

    const PxgMat33 Qinv = pxgSbLdMat33BlockWgsl(restPoses + (tetrahedronIdx / 32u) * 1152u, tetrahedronIdx & 31u);

    const PxgMat33 P = pxgSbMat33(u1, u2, u3);

    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    const float4 tetR = pxgArenaLdFloat4(tetRotations + tetrahedronIdx * 16u);

    PxgQuat q = pxgQuat(tetR.x, tetR.y, tetR.z, tetR.w);

    if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
        q = initialRotation;

    pxgSbExtractRotation(F, q, 100);

    pxgArenaStFloat4(tetRotations + tetrahedronIdx * 16u, float4(q.x, q.y, q.z, q.w));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_gm_updateTetrahedraRotationsLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTetsGM;

    if (tetrahedronIdx < nbTets)
    {
        const PxgQuat initialRotation = softbody.mInitialRotation;

        pxgSbComputeSimTetrahedronRotationsWgsl(softbody.mSimTetIndices, tetrahedronIdx,
            softbody.mSimPosition_InvMass, softbody.mSimTetraRestPoses, softbody.mSimTetraRotations,
            initialRotation);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveOutputSPDeltaVLaunch, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSPDeltaVLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint particlesystems,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    uint appliedForces,
    float biasCoefficient,
    uint materials)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgSbFemOtherContactInfoWgsl contactInfo =
            pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgSbFEMParticleConstraintBlockWgsl constraint =
            pxgSbLdFEMParticleConstraintBlockWgsl(constraints + (workIndex / 32u) * 1152u);

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const uint particleSystemId = contactInfo.pairInd0Hi;
        const PxgSbParticleSystemFullWgsl particleSystem =
            pxgSbLdParticleSystemFullWgsl(particlesystems + particleSystemId * 608u);
        const uint particleIndex = contactInfo.pairInd0Lo;

        const float4 delta0 = pxgArenaLdFloat4(particleSystem.mSortedDeltaP + particleIndex * 16u);
        const float invMass0 = delta0.w;

        if (invMass0 != 0.0f)
        {
            const uint phases = particleSystem.mSortedPhaseArray;
            const uint phaseToMat = particleSystem.mPhaseGroupToMaterialHandle;

            const uint phase = pxgArenaU(phases + particleIndex * 4u);
            const uint group = pxgSbGetGroup(phase);
            const uint mi = uint(pxgArenaLdU16(phaseToMat + group * 2u));
            const float dynamicFriction0 = pxgSbGetPBDMaterialFrictionWgsl(
                particleSystem.mParticleMaterials, mi, particleSystem.mParticleMaterialStride);

            const uint pairInd1 = contactInfo.pairInd1;
            const float4 barycentric = pxgArenaLdFloat4(constraint.barycentric + threadIndexInWarp * 16u);
            const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
            const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);
            const uint4 tetrahedronId1 = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);

            const uint globalMaterialIndex = pxgArenaLdU16(softbody.mMaterialIndices + tetId * 2u);
            const float dynamicFriction1 =
                pxgSbLdDynamicFrictionWgsl(materials + globalMaterialIndex * 32u);
            float4 invMasses1;
            const float4 delta1 = pxgSbComputeTetraContactWgsl(softbody.mSimDeltaPos, tetrahedronId1,
                barycentric, invMasses1);

            const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;
            const PxgVec3 linDelta0 = pxgVec3(delta0.x, delta0.y, delta0.z);
            const PxgVec3 linDelta1 = pxgVec3(delta1.x, delta1.y, delta1.z);

            const PxgVec3 delta = linDelta1 - linDelta0;

            const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
            const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);

            float2 appliedForce;
            appliedForce.x = pxgArenaF(appliedForces + workIndex * 8u);
            appliedForce.y = pxgArenaF(appliedForces + workIndex * 8u + 4u);

            const float normalDelta = pxgDot(delta, normal);

            PxgVec3 tanDir = delta - normal * normalDelta;
            const float fricDelta = pxgNormalize(tanDir);

            const float error = normal_pen.w + normalDelta;

            const float deltaF = max(-appliedForce.x, -error * velMultiplier);
            appliedForce.x += deltaF;

            const float friction = appliedForce.x * frictionCoefficient;

            const float requiredForce = fricDelta * velMultiplier;

            const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
            appliedForce.y += deltaFr;

            const PxgVec3 deltaPos = ((normal * deltaF) - tanDir * deltaFr) * biasCoefficient;

            if (deltaF != 0.0f || deltaFr != 0.0f)
                pxgSbUpdateTetraPosDeltaWgsl(invMasses1, barycentric, tetrahedronId1, deltaPos,
                    softbody.mSimDelta, 1.0f);

            pxgArenaSetF(appliedForces + workIndex * 8u, appliedForce.x);
            pxgArenaSetF(appliedForces + workIndex * 8u + 4u, appliedForce.y);
        }
    }
}
#endif



#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_refitBoundLaunch, arena form.

static const uint PXG_SC_SB_REFIT_WARPERS_PER_BLOCK_WGSL = 32u;

struct PxgSbBV32DataPackedWgsl
{
    PxgVec4 mMin[32];
    PxgVec4 mMax[32];
    uint mData[32];
    uint mNbNodes;
    uint mDepth;
    uint padding[2];
};

PxgSbBV32DataPackedWgsl pxgSbLdBV32DataPackedWgsl(uint w)
{
    PxgSbBV32DataPackedWgsl d;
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

uint pxgSbBv32IsLeafWgsl(PxgSbBV32DataPackedWgsl n, uint index) { return n.mData[index] & 1u; }
uint pxgSbBv32NbReferencedPrimitivesWgsl(PxgSbBV32DataPackedWgsl n, uint index)
{
    return (n.mData[index] >> 1u) & 63u;
}
uint pxgSbBv32PrimitiveStartIndexWgsl(PxgSbBV32DataPackedWgsl n, uint index) { return n.mData[index] >> 7u; }
uint pxgSbBv32ChildOffsetWgsl(PxgSbBV32DataPackedWgsl n, uint index) { return n.mData[index] >> 11u; }

struct PxgSbDepthInfoWgsl
{
    uint offset;
    uint count;
};

PxgSbDepthInfoWgsl pxgSbLdDepthInfoWgsl(uint w)
{
    PxgSbDepthInfoWgsl d;
    d.offset = pxgArenaU(w + 0u);
    d.count = pxgArenaU(w + 4u);
    return d;
}

void pxgSbStBounds3Wgsl(uint w, PxgVec3 mn, PxgVec3 mx)
{
    pxgArenaSetF(w + 0u, mn.x);
    pxgArenaSetF(w + 4u, mn.y);
    pxgArenaSetF(w + 8u, mn.z);
    pxgArenaSetF(w + 12u, mx.x);
    pxgArenaSetF(w + 16u, mx.y);
    pxgArenaSetF(w + 20u, mx.z);
}

static const uint PXG_SB_REFIT_WARPS = 8u;
groupshared uint pxgSbRefitLeafBits[PXG_SB_REFIT_WARPS][32];
groupshared uint pxgSbRefitMask[PXG_SB_REFIT_WARPS];
groupshared uint pxgSbRefitMaxLeaves;
groupshared float pxgSbRefitMinX[PXG_SB_REFIT_WARPS][32];
groupshared float pxgSbRefitMinY[PXG_SB_REFIT_WARPS][32];
groupshared float pxgSbRefitMinZ[PXG_SB_REFIT_WARPS][32];
groupshared float pxgSbRefitMaxX[PXG_SB_REFIT_WARPS][32];
groupshared float pxgSbRefitMaxY[PXG_SB_REFIT_WARPS][32];
groupshared float pxgSbRefitMaxZ[PXG_SB_REFIT_WARPS][32];

[shader("compute")]
[numthreads(32, 8, 1)]
void sb_refitBoundLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies,
    uint nbActiveSoftBodies,
    uint bpContactDistance,
    uint npContactDistance,
    uint speculativeCCDContactOffset,
    uint boundArray,
    uint elemIndex,
    float deferredBpLead)
{
    const uint idx = groupThreadId.x;
    const uint warpIdx = groupThreadId.y;

    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.x * 4u);

    const PxgSoftBodyWgsl gSoftbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    uint tetmeshGeomPtr = gSoftbody.mTetMeshData;

    const uint4 nbVerts_nbTets_maxDepth_nbBv32TreeNodes = pxgArenaLdUint4(tetmeshGeomPtr);
    tetmeshGeomPtr = tetmeshGeomPtr + 16u;

    const uint maxDepth = pxgWgUniform(nbVerts_nbTets_maxDepth_nbBv32TreeNodes.z);

    const uint sPackedNodeBounds = gSoftbody.mPackedNodeBounds;

    const uint nbBv32PackedNodes = nbVerts_nbTets_maxDepth_nbBv32TreeNodes.w;

    const uint bv32PackedNodes = tetmeshGeomPtr;
    tetmeshGeomPtr = tetmeshGeomPtr + 1168u * nbBv32PackedNodes;

    const uint bv32DepthInfo = tetmeshGeomPtr;
    tetmeshGeomPtr = tetmeshGeomPtr + 8u * maxDepth;

    const uint remapPackedNodeIndex = tetmeshGeomPtr;

    for (uint i = maxDepth; i > 0u; --i)
    {
        const PxgSbDepthInfoWgsl info = pxgSbLdDepthInfoWgsl(bv32DepthInfo + (i - 1u) * 8u);

        const uint depthOffset = info.offset;
        const uint count = pxgWgUniform(info.count);
        const uint numIter = pxgWgUniform((count + PXG_SB_REFIT_WARPS - 1u) / PXG_SB_REFIT_WARPS);

        for (uint it = 0u; it < numIter; ++it)
        {
            const uint j = it * PXG_SB_REFIT_WARPS + warpIdx;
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
            pxgSbRefitLeafBits[warpIdx][idx] = isLeaf ? (1u << idx) : 0u;
            GroupMemoryBarrierWithGroupSync();

            if (idx == 0u)
            {
                uint m = 0u;
                for (uint l = 0u; l < 32u; ++l)
                    m |= pxgSbRefitLeafBits[warpIdx][l];
                pxgSbRefitMask[warpIdx] = m;
            }
            GroupMemoryBarrierWithGroupSync();

            if (warpIdx == 0u && idx == 0u)
            {
                uint ml = 0u;
                for (uint w = 0u; w < PXG_SB_REFIT_WARPS; ++w)
                    ml = max(ml, countbits(pxgSbRefitMask[w]));
                pxgSbRefitMaxLeaves = ml;
            }
            GroupMemoryBarrierWithGroupSync();

            uint k = pxgSbRefitMask[warpIdx];
            const uint maxLeaves = pxgWgUniform(pxgSbRefitMaxLeaves);

            PxgVec3 minv = pxgVec3(PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32);
            PxgVec3 maxv = pxgVec3(-PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32);

            for (uint step = 0u; step < maxLeaves; ++step)
            {
                const bool hasLeaf = (k != 0u);
                uint indexInWarp = 0u;
                PxgVec3 tMin = pxgVec3(PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32, PXG_SC_SB_MAX_F32);
                PxgVec3 tMax = pxgVec3(-PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32, -PXG_SC_SB_MAX_F32);

                if (hasLeaf)
                {
                    indexInWarp = firstbitlow(k);
                    k = pxgClearLowestSetBit(k);

                    const uint childData = pxgArenaU(nodeOff + 1024u + indexInWarp * 4u);
                    const uint nbTets = (childData >> 1u) & 63u;
                    const uint startIndex = childData >> 7u;
                    const uint tetIndex = idx + startIndex;

                    if (idx < nbTets)
                    {
                        const uint4 tetIdx = pxgArenaLdUint4(gSoftbody.mTetIndices + tetIndex * 16u);

                        const PxgVec3 worldV0 =
                            pxgLoad3(pxgArenaLdFloat4(gSoftbody.mPosition_InvMass + tetIdx.x * 16u));
                        const PxgVec3 worldV1 =
                            pxgLoad3(pxgArenaLdFloat4(gSoftbody.mPosition_InvMass + tetIdx.y * 16u));
                        const PxgVec3 worldV2 =
                            pxgLoad3(pxgArenaLdFloat4(gSoftbody.mPosition_InvMass + tetIdx.z * 16u));
                        const PxgVec3 worldV3 =
                            pxgLoad3(pxgArenaLdFloat4(gSoftbody.mPosition_InvMass + tetIdx.w * 16u));

                        tMin.x = min(min(worldV0.x, worldV1.x), min(worldV2.x, worldV3.x));
                        tMin.y = min(min(worldV0.y, worldV1.y), min(worldV2.y, worldV3.y));
                        tMin.z = min(min(worldV0.z, worldV1.z), min(worldV2.z, worldV3.z));

                        tMax.x = max(max(worldV0.x, worldV1.x), max(worldV2.x, worldV3.x));
                        tMax.y = max(max(worldV0.y, worldV1.y), max(worldV2.y, worldV3.y));
                        tMax.z = max(max(worldV0.z, worldV1.z), max(worldV2.z, worldV3.z));
                    }
                }

                pxgSbRefitMinX[warpIdx][idx] = tMin.x;
                pxgSbRefitMinY[warpIdx][idx] = tMin.y;
                pxgSbRefitMinZ[warpIdx][idx] = tMin.z;
                pxgSbRefitMaxX[warpIdx][idx] = tMax.x;
                pxgSbRefitMaxY[warpIdx][idx] = tMax.y;
                pxgSbRefitMaxZ[warpIdx][idx] = tMax.z;
                GroupMemoryBarrierWithGroupSync();

                if (hasLeaf && idx == indexInWarp)
                {
                    PxgVec3 lMin = pxgVec3(pxgSbRefitMinX[warpIdx][0], pxgSbRefitMinY[warpIdx][0], pxgSbRefitMinZ[warpIdx][0]);
                    PxgVec3 lMax = pxgVec3(pxgSbRefitMaxX[warpIdx][0], pxgSbRefitMaxY[warpIdx][0], pxgSbRefitMaxZ[warpIdx][0]);
                    for (uint l = 1u; l < 32u; ++l)
                    {
                        lMin.x = min(lMin.x, pxgSbRefitMinX[warpIdx][l]);
                        lMin.y = min(lMin.y, pxgSbRefitMinY[warpIdx][l]);
                        lMin.z = min(lMin.z, pxgSbRefitMinZ[warpIdx][l]);
                        lMax.x = max(lMax.x, pxgSbRefitMaxX[warpIdx][l]);
                        lMax.y = max(lMax.y, pxgSbRefitMaxY[warpIdx][l]);
                        lMax.z = max(lMax.z, pxgSbRefitMaxZ[warpIdx][l]);
                    }
                    minv = lMin;
                    maxv = lMax;
                }
                GroupMemoryBarrierWithGroupSync();
            }

            if (warpHasNode && idx < nbChildren && (laneData & 1u) == 0u)
            {
                const uint childOffset = laneData >> 11u;

                minv = pxgArenaLdVec3(sPackedNodeBounds + childOffset * 24u + 0u);
                maxv = pxgArenaLdVec3(sPackedNodeBounds + childOffset * 24u + 12u);
            }

            if (warpHasNode && idx < nbChildren)
            {
                pxgArenaSetF(nodeOff + idx * 16u + 0u, minv.x);
                pxgArenaSetF(nodeOff + idx * 16u + 4u, minv.y);
                pxgArenaSetF(nodeOff + idx * 16u + 8u, minv.z);
                pxgArenaSetF(nodeOff + idx * 16u + 12u, 0.0f);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 0u, maxv.x);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 4u, maxv.y);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 8u, maxv.z);
                pxgArenaSetF(nodeOff + 512u + idx * 16u + 12u, 0.0f);
            }

            const bool validChild = warpHasNode && (idx < nbChildren);
            pxgSbRefitMinX[warpIdx][idx] = validChild ? minv.x : PXG_SC_SB_MAX_F32;
            pxgSbRefitMinY[warpIdx][idx] = validChild ? minv.y : PXG_SC_SB_MAX_F32;
            pxgSbRefitMinZ[warpIdx][idx] = validChild ? minv.z : PXG_SC_SB_MAX_F32;
            pxgSbRefitMaxX[warpIdx][idx] = validChild ? maxv.x : -PXG_SC_SB_MAX_F32;
            pxgSbRefitMaxY[warpIdx][idx] = validChild ? maxv.y : -PXG_SC_SB_MAX_F32;
            pxgSbRefitMaxZ[warpIdx][idx] = validChild ? maxv.z : -PXG_SC_SB_MAX_F32;
            GroupMemoryBarrierWithGroupSync();

            if (warpHasNode && idx == 0u)
            {
                PxgVec3 nMin = pxgVec3(pxgSbRefitMinX[warpIdx][0], pxgSbRefitMinY[warpIdx][0], pxgSbRefitMinZ[warpIdx][0]);
                PxgVec3 nMax = pxgVec3(pxgSbRefitMaxX[warpIdx][0], pxgSbRefitMaxY[warpIdx][0], pxgSbRefitMaxZ[warpIdx][0]);
                for (uint l = 1u; l < 32u; ++l)
                {
                    nMin.x = min(nMin.x, pxgSbRefitMinX[warpIdx][l]);
                    nMin.y = min(nMin.y, pxgSbRefitMinY[warpIdx][l]);
                    nMin.z = min(nMin.z, pxgSbRefitMinZ[warpIdx][l]);
                    nMax.x = max(nMax.x, pxgSbRefitMaxX[warpIdx][l]);
                    nMax.y = max(nMax.y, pxgSbRefitMaxY[warpIdx][l]);
                    nMax.z = max(nMax.z, pxgSbRefitMaxZ[warpIdx][l]);
                }
                pxgSbStBounds3Wgsl(sPackedNodeBounds + nodeIndex * 24u, nMin, nMax);
            }
            pxgStorageGroupBarrier();
        }

        pxgStorageGroupBarrier();
    }

    {
        const uint index = pxgArenaU(elemIndex + softbodyId * 4u);

        if ((gSoftbody.mBodyFlags & PXG_SC_SB_BODY_ENABLE_SPECULATIVE_CCD) != 0u && warpIdx == 0u && idx == 0u)
        {
            const float contactDist =
                pxgArenaF(speculativeCCDContactOffset + softbodyId * 4u) + gSoftbody.mOriginalContactOffset;
            pxgArenaSetF(bpContactDistance + index * 4u, contactDist);
            pxgArenaSetF(npContactDistance + index * 4u, contactDist);
        }

        if (warpIdx == 0u && idx < 6u)
        {
            const float bpPad = (deferredBpLead > 0.0f)
                ? deferredBpLead * (pxgArenaF(speculativeCCDContactOffset + softbodyId * 4u) + gSoftbody.mOriginalContactOffset)
                : 0.0f;
            const PxgVec3 rootMin = pxgArenaLdVec3(sPackedNodeBounds + 0u) - pxgVec3(bpPad, bpPad, bpPad);
            const PxgVec3 rootMax = pxgArenaLdVec3(sPackedNodeBounds + 12u) + pxgVec3(bpPad, bpPad, bpPad);
            // compute min(0-2) max(3-5)
            if (idx == 0u)
                pxgArenaSetF(boundArray + index * 24u + 0u, rootMin.x);
            else if (idx == 1u)
                pxgArenaSetF(boundArray + index * 24u + 4u, rootMin.y);
            else if (idx == 2u)
                pxgArenaSetF(boundArray + index * 24u + 8u, rootMin.z);
            else if (idx == 3u)
                pxgArenaSetF(boundArray + index * 24u + 12u, rootMax.x);
            else if (idx == 4u)
                pxgArenaSetF(boundArray + index * 24u + 16u, rootMax.y);
            else
                pxgArenaSetF(boundArray + index * 24u + 20u, rootMax.z);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_queryRigidSoftAttachmentReferenceCountLaunch, arena form.

// PxgFEMRigidAttachmentConstraint (3072 B): rigidId (uint64_t) is split into
// lo/hi words so the arena offset can be reconstructed.
struct PxgFEMRigidAttachmentConstraintLaneWgsl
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

PxgFEMRigidAttachmentConstraintLaneWgsl pxgSbLdFEMRigidAttachmentConstraintLaneWgsl(uint w, uint offset)
{
    PxgFEMRigidAttachmentConstraintLaneWgsl d;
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
void sb_queryRigidSoftAttachmentReferenceCountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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

        const PxgFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgSbLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint elemId = constraint.elemId;
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId * 432u);
        const uint velGM = softbody.mSimVelocity_InvMass;

        if (elemIsVertex)
        {
            if (pxgArenaF(velGM + elemIdx * 16u + 12u) != 0.0f)
                pxgArenaAtomicAddF(softbody.mSimDelta + elemIdx * 16u + 12u, 1.0f);
        }
        else
        {
            const float4 barycentric = constraint.baryOrType;
            const uint4 tetInd = pxgArenaLdUint4(softbody.mSimTetIndices + elemIdx * 16u);
            const float v0InvM = pxgArenaF(velGM + tetInd.x * 16u + 12u);
            const float v1InvM = pxgArenaF(velGM + tetInd.y * 16u + 12u);
            const float v2InvM = pxgArenaF(velGM + tetInd.z * 16u + 12u);
            const float v3InvM = pxgArenaF(velGM + tetInd.w * 16u + 12u);

            if (barycentric.x > 1e-3f && v0InvM != 0.0f)
                pxgArenaAtomicAddF(softbody.mSimDelta + tetInd.x * 16u + 12u, 1.0f);
            if (barycentric.y > 1e-3f && v1InvM != 0.0f)
                pxgArenaAtomicAddF(softbody.mSimDelta + tetInd.y * 16u + 12u, 1.0f);
            if (barycentric.z > 1e-3f && v2InvM != 0.0f)
                pxgArenaAtomicAddF(softbody.mSimDelta + tetInd.z * 16u + 12u, 1.0f);
            if (barycentric.w > 1e-3f && v3InvM != 0.0f)
                pxgArenaAtomicAddF(softbody.mSimDelta + tetInd.w * 16u + 12u, 1.0f);
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// Rigid-soft contact family, arena form.
//
// PxgSbVelocityReader / PxgSbFEMCollision / PxgFemRigidConstraintBlock carry
// device pointers; the WGSL path keeps 32-bit arena byte offsets.

struct PxgSbVelocityReaderWgsl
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

bool pxgSbNodeIndexIsStaticBodyWgsl(PxgNodeIndexWgsl n) { return pxgNodeIndexIndexWgsl(n) == 0xffffffffu; }

PxgNodeIndexWgsl pxgSbBitCastNodeIndexWgsl(uint lo, uint hi)
{
    PxgNodeIndexWgsl n;
    n.lo = lo;
    n.hi = hi;
    return n;
}

PxgSbVelocityReaderWgsl pxgSbMakeVelocityReaderWgsl(
    uint preDesc, uint solverCoreDesc, uint artiCoreDesc, uint sharedDesc, uint numSolverBodies)
{
    PxgSbVelocityReaderWgsl r;
    r.solverBodyIndices = pxgArenaU(preDesc + 272u);
    r.artiLinkVelocities = pxgArenaU(solverCoreDesc + 40u);
    r.maxLinks = pxgArenaU(artiCoreDesc + 248u);
    r.nbArticulations = pxgArenaU(artiCoreDesc + 44u);
    r.artiOffset = r.maxLinks * r.nbArticulations;
    r.solverBodyDeltaVel = pxgArenaU(sharedDesc + 160u) + pxgArenaU(solverCoreDesc + 276u) * 16u;
    r.initialVel = pxgArenaU(solverCoreDesc + 0u);
    r.numSolverBodies = numSolverBodies;
    return r;
}

uint pxgSbReadVelocitiesPGSWgsl(PxgSbVelocityReaderWgsl r, PxgNodeIndexWgsl rigidId, out PxgSbVelocityPackPGS result)
{
    const uint solverBodyIdx = pxgSbNodeIndexIsStaticBodyWgsl(rigidId)
        ? 0u
        : pxgArenaU(r.solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

    if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * r.maxLinks;
        const uint vels = r.artiLinkVelocities + index * 16u;
        const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);

        result.linVel = pxgLoad3(pxgArenaLdFloat4(vels + linkID * 16u));
        result.angVel = pxgLoad3(pxgArenaLdFloat4(vels + (linkID + r.artiOffset) * 16u));
    }
    else
    {
        result.linVel = pxgLoad3(pxgArenaLdFloat4(r.initialVel + solverBodyIdx * 16u)) +
            pxgLoad3(pxgArenaLdFloat4(r.solverBodyDeltaVel + solverBodyIdx * 16u));
        result.angVel = pxgLoad3(pxgArenaLdFloat4(r.initialVel + (solverBodyIdx + r.numSolverBodies) * 16u)) +
            pxgLoad3(pxgArenaLdFloat4(r.solverBodyDeltaVel + (solverBodyIdx + r.numSolverBodies) * 16u));
    }
    return solverBodyIdx;
}

uint pxgSbReadVelocitiesTGSWgsl(PxgSbVelocityReaderWgsl r, PxgNodeIndexWgsl rigidId, out PxgSbVelocityPackTGS result)
{
    const uint solverBodyIdx = pxgSbNodeIndexIsStaticBodyWgsl(rigidId)
        ? 0u
        : pxgArenaU(r.solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

    if (pxgNodeIndexIsArticulationWgsl(rigidId) != 0u)
    {
        const uint index = solverBodyIdx * r.maxLinks;
        const uint vels = r.artiLinkVelocities + index * 16u;
        const uint linkID = pxgNodeIndexArticulationLinkIdWgsl(rigidId);

        const float4 linearVelocity = pxgArenaLdFloat4(vels + linkID * 16u);
        const float4 angularVelocity = pxgArenaLdFloat4(vels + (linkID + r.artiOffset) * 16u);
        const float4 linDelta = pxgArenaLdFloat4(vels + (linkID + r.artiOffset + r.artiOffset) * 16u);
        const float4 angDelta = pxgArenaLdFloat4(vels + (linkID + r.artiOffset + r.artiOffset + r.artiOffset) * 16u);

        result.linVel = pxgVec3(linearVelocity.x, linearVelocity.y, linearVelocity.z);
        result.angVel = pxgVec3(angularVelocity.x, angularVelocity.y, angularVelocity.z);
        result.linDelta = pxgVec3(linDelta.x, linDelta.y, linDelta.z);
        result.angDelta = pxgVec3(angDelta.x, angDelta.y, angDelta.z);
    }
    else
    {
        const float4 vel0 = pxgArenaLdFloat4(r.solverBodyDeltaVel + solverBodyIdx * 16u);
        const float4 vel1 = pxgArenaLdFloat4(r.solverBodyDeltaVel + (solverBodyIdx + r.numSolverBodies) * 16u);
        const float4 vel2 = pxgArenaLdFloat4(r.solverBodyDeltaVel + (solverBodyIdx + r.numSolverBodies + r.numSolverBodies) * 16u);

        result.linVel = pxgVec3(vel0.x, vel0.y, vel0.z);
        result.angVel = pxgVec3(vel0.w, vel1.x, vel1.y);
        result.linDelta = pxgVec3(vel1.z, vel1.w, vel2.x);
        result.angDelta = pxgVec3(vel2.y, vel2.z, vel2.w);
    }
    return solverBodyIdx;
}

PxgSbFEMCollision pxgSbMakeFEMCollisionWgsl(bool isTGS)
{
    PxgSbFEMCollision c;
    c.isTGS = isTGS;
    c.rigidBodyReferenceCount = 1u;
    c.rigidBodyFriction = 0.0f;
    c.frictionCombineMode = PXG_SB_COMBINE_MAX;
    c.deformableFriction = 0.0f;
    c.deformableLinDelta = pxgVec3(0.0f, 0.0f, 0.0f);
    c.deformableVertexInvMasses = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
    c.normal = pxgVec3(0.0f, 0.0f, 0.0f);
    c.tangent = pxgVec3(0.0f, 0.0f, 0.0f);
    c.raXn = pxgVec3(0.0f, 0.0f, 0.0f);
    c.raXt = pxgVec3(0.0f, 0.0f, 0.0f);
    c.deltaLambdaN = 0.0f;
    c.deltaLambdaT = 0.0f;
    c.accumulatedDeltaLambdaN = 0.0f;
    return c;
}

int pxgSbFEMGetGlobalRigidBodyIdWgsl(
    uint prePrepDesc, PxgNodeIndexWgsl rigidId, uint numSolverBodies, uint maxLinksPerArticulation)
{
    if (pxgSbNodeIndexIsStaticBodyWgsl(rigidId))
        return -1;

    const uint solverBodyIdx = pxgArenaU(pxgArenaU(prePrepDesc + 272u) + pxgNodeIndexIndexWgsl(rigidId) * 4u);

    return pxgNodeIndexIsArticulationWgsl(rigidId) != 0u
        ? int(numSolverBodies + solverBodyIdx * maxLinksPerArticulation + pxgNodeIndexArticulationLinkIdWgsl(rigidId))
        : int(solverBodyIdx);
}

void pxgSbFEMReadRigidBodyWgsl(inout PxgSbFEMCollision c, PxgNodeIndexWgsl rigidId, int globalRigidBodyId,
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
        c.frictionCombineMode = PXG_SB_COMBINE_MAX;
    }
}

PxgVec4 pxgSbFEMReadSoftBodyWgsl(inout PxgSbFEMCollision c, PxgSoftBodyWgsl softbody, uint tetId, float4 bc,
    uint materials, bool checkOnlyActivity)
{
    if (tetId == PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
    {
        c.deformableVertexInvMasses = pxgVec4(0.0f, 0.0f, 0.0f, 0.0f);
        return c.deformableVertexInvMasses;
    }

    const uint posDeltas = softbody.mSimDeltaPos;

    const uint4 tetrahedronId = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);
    const float4 pd0 = pxgArenaLdFloat4(posDeltas + tetrahedronId.x * 16u);
    const float4 pd1 = pxgArenaLdFloat4(posDeltas + tetrahedronId.y * 16u);
    const float4 pd2 = pxgArenaLdFloat4(posDeltas + tetrahedronId.z * 16u);
    const float4 pd3 = pxgArenaLdFloat4(posDeltas + tetrahedronId.w * 16u);

    const float4 softBodyDelta = pd0 * bc.x + pd1 * bc.y + pd2 * bc.z + pd3 * bc.w;
    c.deformableLinDelta = pxgVec3(softBodyDelta.x, softBodyDelta.y, softBodyDelta.z);
    c.deformableVertexInvMasses = pxgVec4(pd0.w, pd1.w, pd2.w, pd3.w);

    if (!checkOnlyActivity)
    {
        const uint globalMaterialIndex = pxgArenaLdU16(softbody.mMaterialIndices + tetId * 2u);
        c.deformableFriction = materials != 0u ? pxgArenaF(materials + globalMaterialIndex * 32u + 8u) : 0.0f;

        PxgVec4 deformableVertexReferenceCount;
        deformableVertexReferenceCount.x = pxgArenaF(softbody.mSimDelta + tetrahedronId.x * 16u + 12u);
        deformableVertexReferenceCount.y = pxgArenaF(softbody.mSimDelta + tetrahedronId.y * 16u + 12u);
        deformableVertexReferenceCount.z = pxgArenaF(softbody.mSimDelta + tetrahedronId.z * 16u + 12u);
        deformableVertexReferenceCount.w = pxgArenaF(softbody.mSimDelta + tetrahedronId.w * 16u + 12u);

        c.deformableVertexInvMasses = pxgSbVec4Mul(c.deformableVertexInvMasses, deformableVertexReferenceCount);
    }

    return c.deformableVertexInvMasses;
}

void pxgSbFEMWriteSoftBodyWgsl(PxgSbFEMCollision c, PxgSoftBodyWgsl softbody, uint tetId, float4 bc, PxgVec3 deltaPos)
{
    float bcPtr[4];
    bcPtr[0] = bc.x;
    bcPtr[1] = bc.y;
    bcPtr[2] = bc.z;
    bcPtr[3] = bc.w;
    const uint4 tetrahedronId = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);
    uint tetVertices[4];
    tetVertices[0] = tetrahedronId.x;
    tetVertices[1] = tetrahedronId.y;
    tetVertices[2] = tetrahedronId.z;
    tetVertices[3] = tetrahedronId.w;

    for (uint it = 0u; it < 4u; ++it)
    {
        const float invMass = pxgSbVec4Get(c.deformableVertexInvMasses, it);
        if (invMass > 0.0f)
        {
            const PxgVec3 dP = deltaPos * (invMass * bcPtr[it]);
            pxgArenaAtomicAddF(softbody.mSimDelta + tetVertices[it] * 16u + 0u, dP.x);
            pxgArenaAtomicAddF(softbody.mSimDelta + tetVertices[it] * 16u + 4u, dP.y);
            pxgArenaAtomicAddF(softbody.mSimDelta + tetVertices[it] * 16u + 8u, dP.z);
        }
    }
}

bool pxgSbFEMInitializeWgsl(inout PxgSbFEMCollision c, float4 fricTan0_invMass0, uint constraint,
    float appliedForceRef, PxgNodeIndexWgsl rigidId, PxgSbVelocityReaderWgsl velocityReader, float dt, PxgVec4 bc,
    bool wasActive, bool checkOnlyActivity, uint threadIndexInWarp)
{
    c.accumulatedDeltaLambdaN = appliedForceRef;

    const float threshold = 1.0e-14f;
    const float invDt = 1.0f / dt;

    const uint lane = threadIndexInWarp * 16u;
    const float4 raXn_resp = pxgArenaLdFloat4(constraint + lane + 0u);
    const float4 normal_biasW = pxgArenaLdFloat4(constraint + lane + 1536u);
    const float4 raXnF0_resp = pxgArenaLdFloat4(constraint + lane + 512u);
    const float4 raXnF1_resp = pxgArenaLdFloat4(constraint + lane + 1024u);
    const float maxPenBias = pxgArenaF(constraint + threadIndexInWarp * 4u + 3072u);

    c.normal = pxgVec3(normal_biasW.x, normal_biasW.y, normal_biasW.z);
    const PxgVec3 fric0 = pxgVec3(fricTan0_invMass0.x, fricTan0_invMass0.y, fricTan0_invMass0.z);
    const PxgVec3 fric1 = pxgCross(c.normal, fric0);

    const float initPen = normal_biasW.w;

    c.raXn = pxgVec3(raXn_resp.x, raXn_resp.y, raXn_resp.z);

    float CN;
    float normalVel;
    PxgVec3 relLinDelta;
    PxgVec3 angDelta = pxgVec3(0.0f, 0.0f, 0.0f);
    PxgVec3 linVel;
    PxgVec3 angVel;

    if (c.isTGS)
    {
        PxgSbVelocityPackTGS rigidStateVec;
        pxgSbReadVelocitiesTGSWgsl(velocityReader, rigidId, rigidStateVec);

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
        PxgSbVelocityPackPGS rigidStateVec;
        pxgSbReadVelocitiesPGSWgsl(velocityReader, rigidId, rigidStateVec);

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

    const float deformableInvMass_massSplitting = pxgSbVec4Dot(pxgSbVec4Mul(bc, bc), c.deformableVertexInvMasses);

    const float rigidRefCount = float(c.rigidBodyReferenceCount);
    const float unitResponse = rigidRefCount * raXn_resp.w + deformableInvMass_massSplitting;
    const float invDenom = (unitResponse > 0.0f) ? (1.0f / unitResponse) : 0.0f;

    c.deltaLambdaN = max(-CN * invDenom, -c.accumulatedDeltaLambdaN);
    c.accumulatedDeltaLambdaN += c.deltaLambdaN;

    const PxgVec3 raXnF0 = pxgVec3(raXnF0_resp.x, raXnF0_resp.y, raXnF0_resp.z);
    const PxgVec3 raXnF1 = pxgVec3(raXnF1_resp.x, raXnF1_resp.y, raXnF1_resp.z);

    const float tanVel0 = pxgDot(linVel, fric0) + pxgDot(angVel, raXnF0);
    const float tanVel1 = pxgDot(linVel, fric1) + pxgDot(angVel, raXnF1);

    const float CT0 = (pxgDot(fric0, relLinDelta) + pxgDot(angDelta, raXnF0)) * invDt + tanVel0;
    const float CT1 = (pxgDot(fric1, relLinDelta) + pxgDot(angDelta, raXnF1)) * invDt + tanVel1;
    const PxgVec3 relTanDelta = CT0 * fric0 + CT1 * fric1;
    const float tanMagSq = pxgMagnitudeSquared(relTanDelta);

    if (tanMagSq > threshold)
    {
        const float CT = sqrt(tanMagSq);
        const float invTanMag = 1.0f / CT;
        c.tangent = relTanDelta * invTanMag;

        const float frac0 = pxgDot(c.tangent, fric0);
        const float frac1 = pxgDot(c.tangent, fric1);
        c.raXt = frac0 * raXnF0 + frac1 * raXnF1;

        const float unitResponseT0 = rigidRefCount * raXnF0_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom0 = (unitResponseT0 > 0.0f) ? (1.0f / unitResponseT0) : 0.0f;

        const float unitResponseT1 = rigidRefCount * raXnF1_resp.w + deformableInvMass_massSplitting;
        const float invTanDenom1 = (unitResponseT1 > 0.0f) ? (1.0f / unitResponseT1) : 0.0f;

        const float deltaLambdaT0 = CT0 * invTanDenom0;
        const float deltaLambdaT1 = CT1 * invTanDenom1;

        c.deltaLambdaT = sqrt(deltaLambdaT0 * deltaLambdaT0 + deltaLambdaT1 * deltaLambdaT1);
        c.deltaLambdaT = -min(c.deltaLambdaT, pxgSbFEMGetCombinedFriction(c) * abs(c.deltaLambdaN));
    }

    return true;
}

float pxgSbFEMComputeRigidChangeWgsl(inout PxgSbFEMCollision c, out PxgVec3 deltaLinVel0, out PxgVec3 deltaAngVel0,
    PxgNodeIndexWgsl rigidId, float rigidInvMass)
{
    const float rigidRefCount = float(c.rigidBodyReferenceCount);

    deltaAngVel0 = pxgNodeIndexIsArticulationWgsl(rigidId) != 0u
        ? c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT
        : (c.raXn * c.deltaLambdaN + c.raXt * c.deltaLambdaT) * rigidRefCount;

    deltaLinVel0 = (c.normal * c.deltaLambdaN + c.tangent * c.deltaLambdaT) * rigidInvMass * rigidRefCount;

    return c.accumulatedDeltaLambdaN;
}

float pxgSbFEMComputeFEMChangeWgsl(PxgSbFEMCollision c, out PxgVec3 deltaPos, float dt)
{
    deltaPos = -(c.deltaLambdaN * c.normal + c.deltaLambdaT * c.tangent) * dt;
    return c.accumulatedDeltaLambdaN;
}

bool pxgSbIsInCollisionWgsl(PxgSbFemOtherContactInfoWgsl info)
{
    return (info.rigidMatInd & PXG_SC_OTHER_COLLISION_FLAG_MASK) != 0u;
}

void pxgSbMarkInCollisionWgsl(inout PxgSbFemOtherContactInfoWgsl info)
{
    info.rigidMatInd |= PXG_SC_OTHER_COLLISION_FLAG_MASK;
}

void pxgSbStFemOtherContactInfoWgsl(uint w, PxgSbFemOtherContactInfoWgsl d)
{
    pxgArenaSetU(w + 0u, d.pairInd0Lo);
    pxgArenaSetU(w + 4u, d.pairInd0Hi);
    pxgArenaSetU(w + 8u, d.pairInd1);
    pxgArenaSetU(w + 12u, d.rigidMatInd);
}

groupshared PxgSbVelocityReaderWgsl pxgSbShVelReader;

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_queryRigidSoftContactReferenceCountLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    if (groupThreadId.x == 0u)
    {
        const uint nBodies = pxgArenaU(solverCoreDesc + 268u);
        pxgSbShVelReader =
            pxgSbMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, nBodies);
    }
    GroupMemoryBarrierWithGroupSync();

    const PxgSbVelocityReaderWgsl velocityReader = pxgSbShVelReader;
    const uint numSolverBodies = velocityReader.numSolverBodies;
    const uint maxLinksPerArti = velocityReader.maxLinks;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgSbFemOtherContactInfoWgsl contactInfo = pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const bool wasActive = pxgSbIsInCollisionWgsl(contactInfo);
        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint constraint = constraints + (workIndex / 32u) * 3200u;
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
        const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);

        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetId < PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
        {
            const bool checkOnlyActivity = true;
            bool isActive = false;

            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

            PxgSbFEMCollision femCollision = pxgSbMakeFEMCollisionWgsl(isTGS);

            const int globalRigidBodyId = pxgSbFEMGetGlobalRigidBodyIdWgsl(
                prePrepDesc, rigidId, numSolverBodies, maxLinksPerArti);

            const PxgVec4 bcVec = pxgVec4(bc.x, bc.y, bc.z, bc.w);
            const PxgVec4 deformableInvMasses =
                pxgSbFEMReadSoftBodyWgsl(femCollision, softbody, tetId, bc, 0u, checkOnlyActivity);

            if (wasActive)
            {
                isActive = true;
            }
            else
            {
                pxgSbFEMReadRigidBodyWgsl(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w, 0u, 0u);
                isActive = pxgSbFEMInitializeWgsl(femCollision, fricTan0_invMass0, constraint,
                    pxgArenaF(appliedForces + workIndex * 4u), rigidId, velocityReader, dt, bcVec, wasActive,
                    checkOnlyActivity, threadIndexInWarp);

                if (isActive)
                {
                    pxgSbMarkInCollisionWgsl(contactInfo);
                    pxgSbStFemOtherContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
                }
            }

            if (isActive)
            {
                const uint4 tetrahedronId = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);
                if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.x * 16u + 12u, 1.0f);

                if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.y * 16u + 12u, 1.0f);

                if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.z * 16u + 12u, 1.0f);

                if (bc.w > 1e-3f && deformableInvMasses.w != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.w * 16u + 12u, 1.0f);

                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                    pxgArenaAtomicAddU(rigidBodyReferenceCounts + uint(globalRigidBodyId) * 4u, 1u);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_queryRigidSoftContactReferenceCountLaunchTGS(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    if (groupThreadId.x == 0u)
    {
        const uint nBodies = pxgArenaU(solverCoreDesc + 268u);
        pxgSbShVelReader =
            pxgSbMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, nBodies);
    }
    GroupMemoryBarrierWithGroupSync();

    const PxgSbVelocityReaderWgsl velocityReader = pxgSbShVelReader;
    const uint numSolverBodies = velocityReader.numSolverBodies;
    const uint maxLinksPerArti = velocityReader.maxLinks;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgSbFemOtherContactInfoWgsl contactInfo = pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const bool wasActive = pxgSbIsInCollisionWgsl(contactInfo);
        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint constraint = constraints + (workIndex / 32u) * 3200u;
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
        const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);

        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetId < PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
        {
            const bool checkOnlyActivity = true;
            bool isActive = false;

            const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

            PxgSbFEMCollision femCollision = pxgSbMakeFEMCollisionWgsl(isTGS);

            const int globalRigidBodyId = pxgSbFEMGetGlobalRigidBodyIdWgsl(
                prePrepDesc, rigidId, numSolverBodies, maxLinksPerArti);

            const PxgVec4 bcVec = pxgVec4(bc.x, bc.y, bc.z, bc.w);
            const PxgVec4 deformableInvMasses =
                pxgSbFEMReadSoftBodyWgsl(femCollision, softbody, tetId, bc, 0u, checkOnlyActivity);

            if (wasActive)
            {
                isActive = true;
            }
            else
            {
                pxgSbFEMReadRigidBodyWgsl(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w, 0u, 0u);
                isActive = pxgSbFEMInitializeWgsl(femCollision, fricTan0_invMass0, constraint,
                    pxgArenaF(appliedForces + workIndex * 4u), rigidId, velocityReader, dt, bcVec, wasActive,
                    checkOnlyActivity, threadIndexInWarp);

                if (isActive)
                {
                    pxgSbMarkInCollisionWgsl(contactInfo);
                    pxgSbStFemOtherContactInfoWgsl(contactInfos + workIndex * 16u, contactInfo);
                }
            }

            if (isActive)
            {
                const uint4 tetrahedronId = pxgArenaLdUint4(softbody.mSimTetIndices + tetId * 16u);
                if (bc.x > 1e-3f && deformableInvMasses.x != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.x * 16u + 12u, 1.0f);

                if (bc.y > 1e-3f && deformableInvMasses.y != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.y * 16u + 12u, 1.0f);

                if (bc.z > 1e-3f && deformableInvMasses.z != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.z * 16u + 12u, 1.0f);

                if (bc.w > 1e-3f && deformableInvMasses.w != 0.0f)
                    pxgArenaAtomicAddF(softbody.mSimDelta + tetrahedronId.w * 16u + 12u, 1.0f);

                if (globalRigidBodyId != -1 && fricTan0_invMass0.w != 0.0f)
                    pxgArenaAtomicAddU(rigidBodyReferenceCounts + uint(globalRigidBodyId) * 4u, 1u);
            }
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveRigidSoftCollisionLaunch / TGS, arena form.

void pxgSbFEMWriteRigidBodyWgsl(uint rigidDeltaVel, PxgVec3 deltaLinVel0, PxgVec3 deltaAngVel0, uint workIndex0,
    uint workIndex1, float count)
{
    pxgArenaStFloat4(rigidDeltaVel + workIndex0 * 16u, float4(deltaLinVel0.x, deltaLinVel0.y, deltaLinVel0.z, count));
    pxgArenaStFloat4(rigidDeltaVel + workIndex1 * 16u, float4(deltaAngVel0.x, deltaAngVel0.y, deltaAngVel0.z, 0.0f));
}

void pxgSbSolveRigidSoftBodyContactWgsl(uint softbodies, uint contactInfos, uint constraints, uint numContacts,
    uint prePrepDesc, uint solverCoreDesc, uint artiCoreDesc, uint sharedDesc,
    uint rigidDeltaVel, uint appliedForces, uint rigidBodyReferenceCounts, float dt, uint materials,
    uint rigidBodyMaterials, bool isTGS, uint3 groupThreadId, uint3 groupId, uint blockDimX, uint gridDimX)
{
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    if (groupThreadId.x == 0u)
    {
        const uint nBodies = pxgArenaU(solverCoreDesc + 268u);
        pxgSbShVelReader =
            pxgSbMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, nBodies);
    }
    GroupMemoryBarrierWithGroupSync();

    const PxgSbVelocityReaderWgsl velocityReader = pxgSbShVelReader;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        PxgSbFemOtherContactInfoWgsl contactInfo = pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const bool isActive = pxgSbIsInCollisionWgsl(contactInfo);
        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);
        const uint pairInd1 = contactInfo.pairInd1;

        const uint constraint = constraints + (workIndex / 32u) * 3200u;
        const float4 fricTan0_invMass0 = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2048u);
        const float4 bc = pxgArenaLdFloat4(constraint + threadIndexInWarp * 16u + 2560u);

        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const uint tetId = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetId < PXG_SB_MAX_NB_DEFORMABLE_VOLUME_TET)
        {
            const bool checkOnlyActivity = false;

            PxgSbFEMCollision femCollision = pxgSbMakeFEMCollisionWgsl(isTGS);

            const int globalRigidBodyId = pxgSbFEMGetGlobalRigidBodyIdWgsl(
                prePrepDesc, rigidId, velocityReader.numSolverBodies, velocityReader.maxLinks);
            PxgVec3 deltaLinVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
            PxgVec3 deltaAngVel0 = pxgVec3(0.0f, 0.0f, 0.0f);
            float count = 0.0f;

            if (isActive)
            {
                const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);

                const PxgVec4 bcVec = pxgVec4(bc.x, bc.y, bc.z, bc.w);

                pxgSbFEMReadRigidBodyWgsl(femCollision, rigidId, globalRigidBodyId, fricTan0_invMass0.w,
                    rigidBodyReferenceCounts,
                    rigidBodyMaterials + (contactInfo.rigidMatInd & ~PXG_SC_OTHER_COLLISION_FLAG_MASK) * 24u);
                pxgSbFEMReadSoftBodyWgsl(femCollision, softbody, tetId, bc, materials, checkOnlyActivity);

                pxgSbFEMInitializeWgsl(femCollision, fricTan0_invMass0, constraint, pxgArenaF(appliedForces + workIndex * 4u),
                    rigidId, velocityReader, dt, bcVec, isActive, checkOnlyActivity, threadIndexInWarp);

                PxgVec3 deltaPos;
                pxgArenaSetF(appliedForces + workIndex * 4u, pxgSbFEMComputeFEMChangeWgsl(femCollision, deltaPos, dt));

                pxgSbFEMWriteSoftBodyWgsl(femCollision, softbody, tetId, bc, deltaPos);

                if (fricTan0_invMass0.w != 0.0f && !pxgSbNodeIndexIsStaticBodyWgsl(rigidId))
                {
                    count = 1.0f;
                    pxgSbFEMComputeRigidChangeWgsl(femCollision, deltaLinVel0, deltaAngVel0, rigidId,
                        fricTan0_invMass0.w);
                }
            }

            pxgSbFEMWriteRigidBodyWgsl(rigidDeltaVel, deltaLinVel0, deltaAngVel0, workIndex, workIndex + tNumContacts,
                count);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftCollisionLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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
    pxgSbSolveRigidSoftBodyContactWgsl(softbodies, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, sharedDesc, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, dt,
        materials, rigidBodyMaterials, isTGS, groupThreadId, groupId, blockDimX, gridDimX);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftCollisionLaunchTGS(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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
    pxgSbSolveRigidSoftBodyContactWgsl(softbodies, contactInfos, constraints, numContacts, prePrepDesc,
        solverCoreDesc, artiCoreDesc, sharedDesc, rigidDeltaVel, appliedForces, rigidBodyReferenceCounts, dt,
        materials, rigidBodyMaterials, isTGS, groupThreadId, groupId, blockDimX, gridDimX);
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveRigidSoftAttachmentLaunch / TGS, arena form.

void pxgSbAtomicAddVec3Wgsl(uint addr, PxgVec3 v)
{
    pxgArenaAtomicAddF(addr + 0u, v.x);
    pxgArenaAtomicAddF(addr + 4u, v.y);
    pxgArenaAtomicAddF(addr + 8u, v.z);
}

void pxgScUpdateTetPositionDeltaNoCountWgsl(
    uint outputDeltaPositions, uint4 tetVertIndices, PxgVec3 deltaPosition, float4 invMassBary)
{
    if (invMassBary.x > 0.0f)
        pxgSbAtomicAddVec3Wgsl(outputDeltaPositions + tetVertIndices.x * 16u, deltaPosition * invMassBary.x);
    if (invMassBary.y > 0.0f)
        pxgSbAtomicAddVec3Wgsl(outputDeltaPositions + tetVertIndices.y * 16u, deltaPosition * invMassBary.y);
    if (invMassBary.z > 0.0f)
        pxgSbAtomicAddVec3Wgsl(outputDeltaPositions + tetVertIndices.z * 16u, deltaPosition * invMassBary.z);
    if (invMassBary.w > 0.0f)
        pxgSbAtomicAddVec3Wgsl(outputDeltaPositions + tetVertIndices.w * 16u, deltaPosition * invMassBary.w);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftAttachmentLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint attachments,
    uint numAttachments,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    uint rigidDeltaVel)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgSbVelocityReaderWgsl velocityReader =
        pxgSbMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgSbLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint elemId = constraint.elemId;
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId * 432u);
        const uint velGM = softbody.mSimVelocity_InvMass;

        float4 softbodyVel;
        uint4 tetInd;
        float4 tetInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        const uint simDelta = softbody.mSimDelta;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 vel = pxgArenaLdFloat4(velGM + elemIdx * 16u);
            const float refCount_v = pxgArenaF(simDelta + elemIdx * 16u + 12u);
            const float invM_split = vel.w * refCount_v;
            softbodyVel = float4(vel.x, vel.y, vel.z, invM_split);
            attachPointInvMass = vel.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType;
            const uint tetsGM = softbody.mSimTetIndices;
            tetInd = pxgArenaLdUint4(tetsGM + elemIdx * 16u);
            const float4 v0 = pxgArenaLdFloat4(velGM + tetInd.x * 16u);
            const float4 v1 = pxgArenaLdFloat4(velGM + tetInd.y * 16u);
            const float4 v2 = pxgArenaLdFloat4(velGM + tetInd.z * 16u);
            const float4 v3 = pxgArenaLdFloat4(velGM + tetInd.w * 16u);
            softbodyVel = v0 * barycentric.x + v1 * barycentric.y + v2 * barycentric.z + v3 * barycentric.w;

            const float refCount_v0 = pxgArenaF(simDelta + tetInd.x * 16u + 12u);
            const float refCount_v1 = pxgArenaF(simDelta + tetInd.y * 16u + 12u);
            const float refCount_v2 = pxgArenaF(simDelta + tetInd.z * 16u + 12u);
            const float refCount_v3 = pxgArenaF(simDelta + tetInd.w * 16u + 12u);

            tetInvMass.x = v0.w * refCount_v0;
            tetInvMass.y = v1.w * refCount_v1;
            tetInvMass.z = v2.w * refCount_v2;
            tetInvMass.w = v3.w * refCount_v3;

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            const float bw2 = barycentric.w * barycentric.w;
            attachPointInvMass = bx2 * v0.w + by2 * v1.w + bz2 * v2.w + bw2 * v3.w;
            attachPointInvMassSplit =
                bx2 * tetInvMass.x + by2 * tetInvMass.y + bz2 * tetInvMass.z + bw2 * tetInvMass.w;
        }

        const PxgVec3 linVel1 = pxgVec3(softbodyVel.x, softbodyVel.y, softbodyVel.z);

        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(constraint.rigidIdLo, constraint.rigidIdHi);
        if (pxgSbNodeIndexIsStaticBodyWgsl(rigidId) && softbodyVel.w == 0.0f)
            continue;

        PxgSbVelocityPackPGS vel0;
        pxgSbReadVelocitiesPGSWgsl(velocityReader, rigidId, vel0);

        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgSbCalculateAttachmentDeltaImpulsePGS(
            constraint.raXn0_biasW, constraint.raXn1_biasW, constraint.raXn2_biasW,
            constraint.velMultiplierXYZ_invMassW, vel0, linVel1, attachPointInvMass,
            attachPointInvMassSplit, constraint.rigidBodyReferenceCount, 1.0f / dt, 0.5f, deltaLinVel,
            deltaAngVel);

        if (!pxgSbNodeIndexIsStaticBodyWgsl(rigidId))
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

        if (!pxgSbVec3IsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (softbodyVel.w > 0.0f)
                    pxgSbAtomicAddVec3Wgsl(simDelta + elemIdx * 16u, deltaPos * softbodyVel.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * tetInvMass.x, barycentric.y * tetInvMass.y,
                    barycentric.z * tetInvMass.z, barycentric.w * tetInvMass.w);
                pxgScUpdateTetPositionDeltaNoCountWgsl(simDelta, tetInd, deltaPos, bw);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveRigidSoftAttachmentLaunchTGS(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint attachments,
    uint numAttachments,
    uint prePrepDesc,
    uint solverCoreDesc,
    uint artiCoreDesc,
    uint sharedDesc,
    float dt,
    float biasCoefficient,
    uint rigidDeltaVel,
    uint isVelocityIteration)
{
    const uint numSolverBodies = pxgArenaU(solverCoreDesc + 268u);
    const uint nbBlocksRequired = (numAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    const PxgSbVelocityReaderWgsl velocityReader =
        pxgSbMakeVelocityReaderWgsl(prePrepDesc, solverCoreDesc, artiCoreDesc, sharedDesc, numSolverBodies);

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;
        if (workIndex >= numAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const PxgFEMRigidAttachmentConstraintLaneWgsl constraint =
            pxgSbLdFEMRigidAttachmentConstraintLaneWgsl(attachments + index * 3072u, offset);

        const uint softBodyId = pxgScGetSoftBodyId(constraint.elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(constraint.elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(constraint.baryOrType);

        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId * 432u);
        const uint deltaGM = softbody.mSimDeltaPos;

        float4 softbodyDelta;
        uint4 tetInd;
        float4 tetInvMass;
        float4 barycentric;
        float attachPointInvMassSplit;

        const uint simDelta = softbody.mSimDelta;
        float attachPointInvMass;
        if (elemIsVertex)
        {
            const float4 d = pxgArenaLdFloat4(deltaGM + elemIdx * 16u);
            const float refCount_v = pxgArenaF(simDelta + elemIdx * 16u + 12u);
            const float invM_split = d.w * refCount_v;
            softbodyDelta = float4(d.x, d.y, d.z, invM_split);
            attachPointInvMass = d.w;
            attachPointInvMassSplit = invM_split;
        }
        else
        {
            barycentric = constraint.baryOrType;
            const uint tetsGM = softbody.mSimTetIndices;
            tetInd = pxgArenaLdUint4(tetsGM + elemIdx * 16u);
            const float4 d0 = pxgArenaLdFloat4(deltaGM + tetInd.x * 16u);
            const float4 d1 = pxgArenaLdFloat4(deltaGM + tetInd.y * 16u);
            const float4 d2 = pxgArenaLdFloat4(deltaGM + tetInd.z * 16u);
            const float4 d3 = pxgArenaLdFloat4(deltaGM + tetInd.w * 16u);
            softbodyDelta = d0 * barycentric.x + d1 * barycentric.y + d2 * barycentric.z + d3 * barycentric.w;

            tetInvMass.x = d0.w * pxgArenaF(simDelta + tetInd.x * 16u + 12u);
            tetInvMass.y = d1.w * pxgArenaF(simDelta + tetInd.y * 16u + 12u);
            tetInvMass.z = d2.w * pxgArenaF(simDelta + tetInd.z * 16u + 12u);
            tetInvMass.w = d3.w * pxgArenaF(simDelta + tetInd.w * 16u + 12u);

            const float bx2 = barycentric.x * barycentric.x;
            const float by2 = barycentric.y * barycentric.y;
            const float bz2 = barycentric.z * barycentric.z;
            const float bw2 = barycentric.w * barycentric.w;
            attachPointInvMass = bx2 * d0.w + by2 * d1.w + bz2 * d2.w + bw2 * d3.w;
            attachPointInvMassSplit =
                bx2 * tetInvMass.x + by2 * tetInvMass.y + bz2 * tetInvMass.z + bw2 * tetInvMass.w;
        }
        const PxgVec3 linDelta1 = pxgVec3(softbodyDelta.x, softbodyDelta.y, softbodyDelta.z);

        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(constraint.rigidIdLo, constraint.rigidIdHi);
        if (pxgSbNodeIndexIsStaticBodyWgsl(rigidId) && softbodyDelta.w == 0.0f)
            continue;

        PxgSbVelocityPackTGS vel0;
        pxgSbReadVelocitiesTGSWgsl(velocityReader, rigidId, vel0);

        PxgVec3 deltaLinVel;
        PxgVec3 deltaAngVel;
        const PxgVec3 deltaImpulse = pxgSbCalculateAttachmentDeltaImpulseTGS(
            constraint.raXn0_biasW, constraint.raXn1_biasW, constraint.raXn2_biasW,
            constraint.velMultiplierXYZ_invMassW, vel0, linDelta1, attachPointInvMass,
            attachPointInvMassSplit, constraint.rigidBodyReferenceCount, dt, biasCoefficient,
            isVelocityIteration != 0u, deltaLinVel, deltaAngVel);

        if (!pxgSbNodeIndexIsStaticBodyWgsl(rigidId))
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

        if (!pxgSbVec3IsZero(deltaImpulse))
        {
            const PxgVec3 deltaPos = -deltaImpulse * dt;

            if (elemIsVertex)
            {
                if (softbodyDelta.w > 0.0f)
                    pxgSbAtomicAddVec3Wgsl(simDelta + elemIdx * 16u, deltaPos * softbodyDelta.w);
            }
            else
            {
                const float4 bw = float4(barycentric.x * tetInvMass.x, barycentric.y * tetInvMass.y,
                    barycentric.z * tetInvMass.z, barycentric.w * tetInvMass.w);
                pxgScUpdateTetPositionDeltaNoCountWgsl(simDelta, tetInd, deltaPos, bw);
            }
        }
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_solveOutputSSDeltaVLaunchTGS, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_solveOutputSSDeltaVLaunchTGS(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint contactInfos,
    uint constraints,
    uint numContacts,
    float dt,
    float biasCoefficient,
    uint appliedForces,
    uint materials)
{
    uint rawNumContacts = 0u;
    if (groupThreadId.x == 0u)
        rawNumContacts = pxgArenaU(numContacts);
    const uint tNumContacts = pxgWgUniform(rawNumContacts);

    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    if (nbIterationsPerBlock == 0u || groupId.x * nbIterationsPerBlock * blockDimX >= tNumContacts)
        return;

    const uint idx = groupThreadId.x;
    const uint threadIndexInWarp = groupThreadId.x & 31u;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        const PxgFemFemContactInfoWgsl contactInfo = pxgArenaLdFemFemContactInfoWgsl(contactInfos + workIndex * 16u);

        const PxgSoftBodySoftBodyConstraintBlockWgsl constraint =
            pxgArenaLdSoftBodySoftBodyConstraintBlockWgsl(constraints + (workIndex / 32u) * 1792u);

        const uint pairInd0 = contactInfo.pairInd0Lo;
        const float4 barycentric0 = pxgArenaLdFloat4(constraint.barycentric0 + threadIndexInWarp * 16u);
        const uint softbodyId0 = pxgScGetSoftBodyId(pairInd0);
        const PxgSoftBodyWgsl softbody0 = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId0 * 432u);
        const uint tetId0 = pxgScGetSoftBodyElementIndex(pairInd0);
        const uint4 tetrahedronId0 = pxgArenaLdUint4(softbody0.mSimTetIndices + tetId0 * 16u);

        float4 invMasses0;
        const float4 pos0 = pxgSbComputeTetraContactWgsl(
            softbody0.mSimDeltaPos, tetrahedronId0, barycentric0, invMasses0);

        const uint pairInd1 = contactInfo.pairInd1;
        const float4 barycentric1 = pxgArenaLdFloat4(constraint.barycentric1 + threadIndexInWarp * 16u);
        const uint softbodyId1 = pxgScGetSoftBodyId(pairInd1);
        const PxgSoftBodyWgsl softbody1 = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId1 * 432u);
        const uint tetId1 = pxgScGetSoftBodyElementIndex(pairInd1);
        const uint4 tetrahedronId1 = pxgArenaLdUint4(softbody1.mSimTetIndices + tetId1 * 16u);

        float4 invMasses1;
        const float4 pos1 = pxgSbComputeTetraContactWgsl(
            softbody1.mSimDeltaPos, tetrahedronId1, barycentric1, invMasses1);

        const uint16_t globalMaterialIndex0 = pxgArenaLdU16(softbody0.mMaterialIndices + tetId0 * 2u);
        const uint16_t globalMaterialIndex1 = pxgArenaLdU16(softbody1.mMaterialIndices + tetId1 * 2u);

        const float dynamicFriction0 = pxgArenaF(materials + uint(globalMaterialIndex0) * 32u + 8u);
        const float dynamicFriction1 = pxgArenaF(materials + uint(globalMaterialIndex1) * 32u + 8u);
        const float frictionCoefficient = (dynamicFriction0 + dynamicFriction1) * 0.5f;

        const float4 normal_pen = pxgArenaLdFloat4(constraint.normal_pen + threadIndexInWarp * 16u);
        const PxgVec3 normal = pxgVec3(normal_pen.x, normal_pen.y, normal_pen.z);
        const float rest = normal_pen.w;

        const float velMultiplier = pxgArenaF(constraint.velMultiplier + threadIndexInWarp * 4u);

        const float4 relPos = pos1 - pos0;

        const float projectedErr = pxgDot(pxgVec3(relPos.x, relPos.y, relPos.z), normal) + rest;

        float2 appliedForce = pxgArenaLdFloat2(appliedForces + workIndex * 8u);

        const PxgVec3 rPos = pxgVec3(relPos.x, relPos.y, relPos.z);

        const float normalPos = pxgDot(rPos, normal);

        PxgVec3 tanDir = rPos - normal * normalPos;
        const float tanDelta = pxgNormalize(tanDir);

        const float biasedErr = -projectedErr;

        const float deltaF = max(-appliedForce.x, (biasedErr) * velMultiplier);
        appliedForce.x += deltaF;

        const float friction = appliedForce.x * frictionCoefficient;

        const float requiredForce = tanDelta * velMultiplier;

        const float deltaFr = min(requiredForce + appliedForce.y, friction) - appliedForce.y;
        appliedForce.y += deltaFr;

        if (deltaF != 0.0f || deltaFr != 0.0f)
        {
            const PxgVec3 deltaPos = (-(normal * deltaF) + tanDir * deltaFr) * biasCoefficient * dt;

            pxgSbUpdateTetraPosDeltaWgsl(
                invMasses0, barycentric0, tetrahedronId0, deltaPos, softbody0.mSimDelta, 1.0f);
            pxgSbUpdateTetraPosDeltaWgsl(
                invMasses1, barycentric1, tetrahedronId1, -deltaPos, softbody1.mSimDelta, 1.0f);
        }

        pxgArenaStFloat2(appliedForces + workIndex * 8u, appliedForce);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// femAttachmentPrepareLaunch, arena form.

struct PxgFEMFEMAttachmentWgsl
{
    float4 barycentricCoordinates0;
    float4 barycentricCoordinates1;
    uint index0Lo;
    uint index0Hi;
    uint index1;
};

PxgFEMFEMAttachmentWgsl pxgSbLdFEMFEMAttachmentWgsl(uint w)
{
    PxgFEMFEMAttachmentWgsl d;
    d.barycentricCoordinates0 = pxgArenaLdFloat4(w + 0u);
    d.barycentricCoordinates1 = pxgArenaLdFloat4(w + 16u);
    d.index0Lo = pxgArenaU(w + 32u);
    d.index0Hi = pxgArenaU(w + 36u);
    d.index1 = pxgArenaU(w + 40u);
    return d;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void femAttachmentPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint femAttachments,
    uint activeFemAttachments,
    uint numFemAttachments,
    uint attachmentConstraints)
{
    const uint nbBlocksRequired = (numFemAttachments + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numFemAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentIndex = pxgArenaU(activeFemAttachments + workIndex * 4u);

        const PxgFEMFEMAttachmentWgsl attachment = pxgSbLdFEMFEMAttachmentWgsl(femAttachments + attachmentIndex * 48u);
        const uint constraint = attachmentConstraints + index * 1536u;

        pxgArenaStFloat4(constraint + 0u + offset * 16u, attachment.barycentricCoordinates0);
        pxgArenaStFloat4(constraint + 512u + offset * 16u, attachment.barycentricCoordinates1);
        pxgArenaSetU(constraint + 1024u + offset * 8u, attachment.index0Lo);
        pxgArenaSetU(constraint + 1028u + offset * 8u, attachment.index0Hi);
        pxgArenaSetU(constraint + 1280u + offset * 8u, attachment.index1);
        pxgArenaSetU(constraint + 1284u + offset * 8u, 0u);
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_rigidContactPrepareLaunch, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_rigidContactPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
    uint contacts_restW,
    uint normalPens,
    uint barycentrics,
    uint contactInfos,
    uint numContacts,
    uint primitiveConstraints,
    uint preDesc,
    uint prepareDesc,
    uint rigidAppliedForces,
    float invDt,
    uint sharedDesc,
    uint isTGS)
{
    const uint tNumContacts = pxgArenaU(numContacts);

    const uint solverBodyIndices = pxgArenaU(preDesc + 272u);
    const uint nbBlocksRequired = (tNumContacts + blockDimX - 1u) / blockDimX;
    const uint nbIterationsPerBlock = (nbBlocksRequired + gridDimX - 1u) / gridDimX;
    const uint idx = groupThreadId.x;

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= tNumContacts)
            return;

        pxgArenaSetF(rigidAppliedForces + workIndex * 4u, 0.0f);

        const PxgSbFemOtherContactInfoWgsl contactInfo = pxgSbLdFemOtherContactInfoWgsl(contactInfos + workIndex * 16u);
        const uint constraint = primitiveConstraints + (workIndex / 32u) * 3200u;

        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(contactInfo.pairInd0Lo, contactInfo.pairInd0Hi);

        const uint pairInd1 = contactInfo.pairInd1;

        const uint softbodyId = pxgScGetSoftBodyId(pairInd1);
        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softbodyId * 432u);
        const uint tetInd = pxgScGetSoftBodyElementIndex(pairInd1);

        if (tetInd == 0xfffffu)
            continue;

        const uint4 tetrahedronIdx = pxgArenaLdUint4(softbody.mSimTetIndices + tetInd * 16u);

        const uint delta_invMass = softbody.mSimDeltaPos;
        const float4 barycentric = pxgArenaLdFloat4(barycentrics + workIndex * 16u);

        const float4 contact_restW = pxgArenaLdFloat4(contacts_restW + workIndex * 16u);
        const float4 normal_pen = pxgArenaLdFloat4(normalPens + workIndex * 16u);

        const PxgVec3 p = pxgVec3(contact_restW.x, contact_restW.y, contact_restW.z);
        const float rest = contact_restW.w;

        const float4 delta_invMass1 = pxgSbBarycentricProjectWgsl(tetrahedronIdx, delta_invMass, barycentric);
        const PxgVec3 delta = pxgVec3(delta_invMass1.x, delta_invMass1.y, delta_invMass1.z);

        const PxgVec3 normal = pxgVec3(-normal_pen.x, -normal_pen.y, -normal_pen.z);
        const float pen = normal_pen.w - rest;

        pxgScPrepareFEMContactsWgsl(constraint, normal, sharedDesc, p, pen, delta, rigidId, barycentric, prepareDesc,
            solverBodyIndices, softbody.mPenBiasClamp, invDt, isTGS != 0u, idx);
    }
}
#endif

#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_rigidAttachmentPrepareLaunch, arena form.

struct PxgFEMRigidAttachmentWgsl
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

PxgFEMRigidAttachmentWgsl pxgSbLdFEMRigidAttachmentWgsl(uint w)
{
    PxgFEMRigidAttachmentWgsl d;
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

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_rigidAttachmentPrepareLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint softbodies,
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

    for (uint i = 0; i < nbIterationsPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + nbIterationsPerBlock * groupId.x * blockDimX;

        if (workIndex >= numRigidAttachments)
            return;

        const uint index = workIndex / 32u;
        const uint offset = workIndex & 31u;

        const uint attachmentIndex = pxgArenaU(activeRigidAttachments + workIndex * 4u);

        const PxgFEMRigidAttachmentWgsl attachment =
            pxgSbLdFEMRigidAttachmentWgsl(rigidAttachments + attachmentIndex * 64u);
        const uint constraint = attachmentConstraints + index * 3072u;

        const uint elemId = uint(attachment.index1Lo);
        const uint softBodyId = pxgScGetSoftBodyId(elemId);
        const uint elemIdx = pxgScGetSoftBodyElementIndex(elemId);
        const bool elemIsVertex = pxgScGetIsVertexType(attachment.baryOrType1);

        const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(softbodies + softBodyId * 432u);

        const uint pos_invMassGM = softbody.mSimPosition_InvMass;

        float4 gridPos;
        float invMass1;
        if (elemIsVertex)
        {
            gridPos = pxgArenaLdFloat4(pos_invMassGM + elemIdx * 16u);
            invMass1 = gridPos.w;
        }
        else
        {
            const float4 barycentric = attachment.baryOrType1;
            const uint tetsGM = softbody.mSimTetIndices;
            const uint4 tetInd = pxgArenaLdUint4(tetsGM + elemIdx * 16u);
            const float4 pos_iMass0 = pxgArenaLdFloat4(pos_invMassGM + tetInd.x * 16u);
            const float4 pos_iMass1 = pxgArenaLdFloat4(pos_invMassGM + tetInd.y * 16u);
            const float4 pos_iMass2 = pxgArenaLdFloat4(pos_invMassGM + tetInd.z * 16u);
            const float4 pos_iMass3 = pxgArenaLdFloat4(pos_invMassGM + tetInd.w * 16u);
            gridPos = pos_iMass0 * barycentric.x + pos_iMass1 * barycentric.y + pos_iMass2 * barycentric.z +
                pos_iMass3 * barycentric.w;
            invMass1 = barycentric.x * barycentric.x * pos_iMass0.w +
                barycentric.y * barycentric.y * pos_iMass1.w + barycentric.z * barycentric.z * pos_iMass2.w +
                barycentric.w * barycentric.w * pos_iMass3.w;
        }

        const PxgVec3 point = pxgVec3(gridPos.x, gridPos.y, gridPos.z);

        const float4 ra4 = float4(attachment.localPose0.x, attachment.localPose0.y, attachment.localPose0.z, 0.0f);

        const PxgNodeIndexWgsl rigidId = pxgSbBitCastNodeIndexWgsl(attachment.index0Lo, attachment.index0Hi);
        uint solverBodyIdx = 0u;
        if (!pxgNodeIndexIsStaticBodyWgsl(rigidId))
            solverBodyIdx = pxgArenaU(solverBodyIndices + pxgNodeIndexIndexWgsl(rigidId) * 4u);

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

            const float biasedErr0 = (pxgDot(error, normal0));
            const float biasedErr1 = (pxgDot(error, normal1));
            const float biasedErr2 = (pxgDot(error, normal2));

            pxgArenaStFloat4(constraint + offset * 16u + 512u, float4(raXn0.x, raXn0.y, raXn0.z, biasedErr0));
            pxgArenaStFloat4(constraint + offset * 16u + 1024u, float4(raXn1.x, raXn1.y, raXn1.z, biasedErr1));
            pxgArenaStFloat4(constraint + offset * 16u + 1536u, float4(raXn2.x, raXn2.y, raXn2.z, biasedErr2));
            pxgArenaStFloat4(constraint + offset * 16u + 2048u, float4(velMultiplier0, velMultiplier1, velMultiplier2, 1.0f));
            pxgArenaSetU(constraint + offset * 4u + 2560u, elemId);
            pxgArenaSetU(constraint + offset * 8u + 2688u, rigidId.lo);
            pxgArenaSetU(constraint + offset * 8u + 2692u, rigidId.hi);
            pxgArenaStFloat4(constraint + offset * 16u + 0u, attachment.baryOrType1);
            pxgArenaSetU(constraint + offset * 4u + 2944u, attachment.rigidBodyReferenceCount);
        }
        else
        {
            const uint sbBase = solverBodyData + solverBodyIdx * 96u;
            const float4 linVel_invMass0 = pxgArenaLdFloat4(sbBase + 16u);
            const float invMass0 = linVel_invMass0.w;

            PxgMat33 invSqrtInertia0;
            float inertiaScale = 1.0f;
            if (invMass0 == 0.0f && !pxgNodeIndexIsStaticBodyWgsl(rigidId))
            {
                invSqrtInertia0 = pxgMat33Identity();
                inertiaScale = 0.0f;
            }
            else
            {
                const uint txIBase = solverDataTxIPool + solverBodyIdx * 64u + 28u;
                invSqrtInertia0 = pxgMat33(pxgArenaLdVec3(txIBase + 0u), pxgArenaLdVec3(txIBase + 12u),
                    pxgArenaLdVec3(txIBase + 24u));
            }

            const uint bodyFrame0 = bodyFrames + solverBodyIdx * 32u;
            const PxgVec3 bodyFrame0p = pxgArenaLdVec3(bodyFrame0 + 16u);
            const PxgQuat bodyFrame0q = pxgQuat(pxgArenaF(bodyFrame0 + 0u), pxgArenaF(bodyFrame0 + 4u),
                pxgArenaF(bodyFrame0 + 8u), pxgArenaF(bodyFrame0 + 12u));

            PxgVec3 ra = pxgVec3(ra4.x, ra4.y, ra4.z);
            ra = pxgQuatRotate(bodyFrame0q, ra);
            const PxgVec3 error = ra + bodyFrame0p - point;

            const PxgVec3 raXn0 = pxgCross(ra, normal0);
            const PxgVec3 raXn1 = pxgCross(ra, normal1);
            const PxgVec3 raXn2 = pxgCross(ra, normal2);

            const PxgVec3 raXnSqrtInertia0 = pxgMat33Transform(invSqrtInertia0, raXn0);
            const PxgVec3 raXnSqrtInertia1 = pxgMat33Transform(invSqrtInertia0, raXn1);
            const PxgVec3 raXnSqrtInertia2 = pxgMat33Transform(invSqrtInertia0, raXn2);
            const float resp0 = (pxgDot(raXnSqrtInertia0, raXnSqrtInertia0)) * inertiaScale + invMass0 + invMass1;
            const float resp1 = (pxgDot(raXnSqrtInertia1, raXnSqrtInertia1)) * inertiaScale + invMass0 + invMass1;
            const float resp2 = (pxgDot(raXnSqrtInertia2, raXnSqrtInertia2)) * inertiaScale + invMass0 + invMass1;

            const float velMultiplier0 = (resp0 > 0.0f) ? (1.0f / resp0) : 0.0f;
            const float velMultiplier1 = (resp1 > 0.0f) ? (1.0f / resp1) : 0.0f;
            const float velMultiplier2 = (resp2 > 0.0f) ? (1.0f / resp2) : 0.0f;

            const float biasedErr0 = (pxgDot(error, normal0));
            const float biasedErr1 = (pxgDot(error, normal1));
            const float biasedErr2 = (pxgDot(error, normal2));

            pxgArenaStFloat4(constraint + offset * 16u + 512u,
                float4(raXnSqrtInertia0.x, raXnSqrtInertia0.y, raXnSqrtInertia0.z, biasedErr0));
            pxgArenaStFloat4(constraint + offset * 16u + 1024u,
                float4(raXnSqrtInertia1.x, raXnSqrtInertia1.y, raXnSqrtInertia1.z, biasedErr1));
            pxgArenaStFloat4(constraint + offset * 16u + 1536u,
                float4(raXnSqrtInertia2.x, raXnSqrtInertia2.y, raXnSqrtInertia2.z, biasedErr2));
            pxgArenaStFloat4(constraint + offset * 16u + 2048u,
                float4(velMultiplier0, velMultiplier1, velMultiplier2, invMass0));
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
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_gm_cp_solveTetrahedronsPartitionLaunch / JacobiPartitionLaunch, arena form.

static const uint PXG_SB_TETRA_MULTIPLIER_BLOCK_BYTES_WGSL = 768u;

PxsDeformableVolumeMaterialDataSB pxgSbLdDeformableVolumeMaterialWgsl(uint w)
{
    PxsDeformableVolumeMaterialDataSB m;
    m.youngs = pxgArenaF(w + 0u);
    m.poissons = pxgArenaF(w + 4u);
    m.dynamicFriction = pxgArenaF(w + 8u);
    m.elasticityDamping = pxgArenaF(w + 12u);
    m.materialModel = pxgArenaLdU16(w + 16u);
    m.pad = pxgArenaLdU16(w + 18u);
    m.deformThreshold = pxgArenaF(w + 20u);
    m.deformLowLimitRatio = pxgArenaF(w + 24u);
    m.deformHighLimitRatio = pxgArenaF(w + 28u);
    return m;
}

PxgSpatialVector pxgSbLdTetraMultiplierWgsl(uint base, uint workIndex)
{
    const uint block = base + (workIndex / 32u) * PXG_SB_TETRA_MULTIPLIER_BLOCK_BYTES_WGSL;
    const uint t = workIndex & 31u;
    const float4 top = pxgArenaLdFloat4(block + t * 16u);
    const float2 bottom = pxgArenaLdFloat2(block + 512u + t * 8u);
    return pxgSpatialVector(pxgVec3(top.x, top.y, top.z), pxgVec3(top.w, bottom.x, bottom.y));
}

void pxgSbStTetraMultiplierWgsl(uint base, uint workIndex, PxgSpatialVector v)
{
    const uint block = base + (workIndex / 32u) * PXG_SB_TETRA_MULTIPLIER_BLOCK_BYTES_WGSL;
    const uint t = workIndex & 31u;
    pxgArenaStFloat4(block + t * 16u, float4(v.top.x, v.top.y, v.top.z, v.bottom.x));
    pxgArenaStFloat2(block + 512u + t * 8u, float2(v.bottom.y, v.bottom.z));
}

PxgMat33 pxgSbTetrahedronsSolveInnerWgsl(PxgMat33 P, float4 v0, float4 v1, float4 v2, float4 v3,
    uint simTetraMultipliers, float invDtSq, float invDt, uint workIndex, PxgMat33 Qinv, PxgMat33 RTranspose,
    bool isTGS, PxsDeformableVolumeMaterialDataSB material)
{
    const PxgMat33 F = pxgMat33Multiply(P, Qinv);

    const float det = pxgSbMat33Determinant(Qinv);
    const float volume = 1.0f / (6.0f * det);
    const float volumeSqrt = sqrt(volume);

    PxgMat33 G = (F + pxgMat33Transpose(F)) * 0.5f;
    G.column0.x -= 1.0f;
    G.column1.y -= 1.0f;
    G.column2.z -= 1.0f;

    G *= volumeSqrt;

    const float alpha = invDtSq * (1.0f / material.youngs);

    const float damping = material.elasticityDamping;

    const PxgVec3 uv1 = pxgLoad3(v1 - v0);
    const PxgVec3 uv2 = pxgLoad3(v2 - v0);
    const PxgVec3 uv3 = pxgLoad3(v3 - v0);

    const PxgMat33 Vg = pxgSbCalculateDeformationGradient(uv1, uv2, uv3, Qinv, RTranspose);

    PxgMat33 E = (Vg + pxgMat33Transpose(Vg)) * 0.5f;
    E *= volumeSqrt;

    const float sqLength1 = pxgMagnitudeSquared(Qinv.column0);
    const float sqLength2 = pxgMagnitudeSquared(Qinv.column1);
    const float sqLength3 = pxgMagnitudeSquared(Qinv.column2);
    const float sqLengthSum = pxgMagnitudeSquared(Qinv.column0 + Qinv.column1 + Qinv.column2);

    const float common = (1.0f + damping * invDt) *
        (volumeSqrt * volumeSqrt *
            (sqLength1 * v1.w + sqLength2 * v2.w + sqLength3 * v3.w + sqLengthSum * v0.w));
    const float scale = 1.0f / (common + alpha);

    PxgSpatialVector lambda;

    if (!isTGS)
    {
        const float invE = 1.0f / material.youngs;
        const float nu = material.poissons;

        PxgSpatialVector totalLambda = pxgSbLdTetraMultiplierWgsl(simTetraMultipliers, workIndex);
        lambda.top.x = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 0u,
            0u, 0);
        lambda.top.y = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 1u,
            1u, 1);
        lambda.top.z = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq, 2u,
            2u, 2);
        lambda.bottom.x = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            1u, 2u, 3);
        lambda.bottom.y = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            0u, 2u, 4);
        lambda.bottom.z = pxgSbComputeLambdaWithCompliance(G, E, totalLambda, damping, scale, invE, nu, invDtSq,
            0u, 1u, 5);
        totalLambda.top += lambda.top;
        totalLambda.bottom += lambda.bottom;
        pxgSbStTetraMultiplierWgsl(simTetraMultipliers, workIndex, totalLambda);
    }
    else
    {
        lambda.top.x = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 0u);
        lambda.top.y = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 1u, 1u);
        lambda.top.z = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 2u, 2u);
        lambda.bottom.x = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 1u, 2u);
        lambda.bottom.y = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 2u);
        lambda.bottom.z = pxgSbComputeLambda(G, E, damping, scale, invDtSq, 0u, 1u);
    }

    const float halfSqrtVolume = (0.5f * volumeSqrt);

    PxgMat33 grad = pxgMat33Outer(pxgVec3(volumeSqrt, 0.0f, 0.0f), Qinv.column0);
    PxgMat33 delta = grad * lambda.top.x;

    grad = pxgMat33Outer(pxgVec3(0.0f, volumeSqrt, 0.0f), Qinv.column1);
    delta += grad * lambda.top.y;

    grad = pxgMat33Outer(pxgVec3(0.0f, 0.0f, volumeSqrt), Qinv.column2);
    delta += grad * lambda.top.z;

    grad = pxgMat33Outer(pxgVec3(0.0f, halfSqrtVolume, 0.0f), Qinv.column2) +
        pxgMat33Outer(pxgVec3(0.0f, 0.0f, halfSqrtVolume), Qinv.column1);
    delta += grad * lambda.bottom.x;

    grad = pxgMat33Outer(pxgVec3(halfSqrtVolume, 0.0f, 0.0f), Qinv.column2) +
        pxgMat33Outer(pxgVec3(0.0f, 0.0f, halfSqrtVolume), Qinv.column0);
    delta += grad * lambda.bottom.y;

    grad = pxgMat33Outer(pxgVec3(halfSqrtVolume, 0.0f, 0.0f), Qinv.column1) +
        pxgMat33Outer(pxgVec3(0.0f, halfSqrtVolume, 0.0f), Qinv.column0);
    delta += grad * lambda.bottom.z;

    return delta;
}

void pxgSbTetrahedronsSolveGMWgsl(inout PxgMat33 deltaLambdaXgradC, PxgVec3 u1, PxgVec3 u2, PxgVec3 u3,
    float4 v0, float4 v1, float4 v2, float4 v3, uint simTetraMultipliers, float invDtSq, float invDt,
    uint workIndex, PxgMat33 Qinv, PxgQuat tetR, bool isTGS, PxsDeformableVolumeMaterialDataSB material)
{
    if (material.youngs < PXG_SC_SB_STIFFNESS_THRESHOLD)
        return;

    if (material.materialModel == uint16_t(PXG_SC_SB_MODEL_NEO_HOOKEAN))
    {
        const float invE = 1.0f / material.youngs;
        const PxgMat33 R = pxgMat33FromQuat(tetR);
        const PxgMat33 RTranspose = pxgMat33Transpose(R);

        PxgMat33 P = pxgMat33Multiply(RTranspose, pxgSbMat33(u1, u2, u3));

        PxgMat33 delta = pxgSbTetrahedronsSolveInnerWgsl(
            P, v0, v1, v2, v3, simTetraMultipliers, invDtSq, invDt, workIndex, Qinv, RTranspose, isTGS, material);

        const PxgVec3 delta0 = -pxgSbVec3Sum(delta) * v0.w;
        P.column0 += (delta.column0 * v1.w - delta0);
        P.column1 += (delta.column1 * v2.w - delta0);
        P.column2 += (delta.column2 * v3.w - delta0);

        if (material.poissons > PXG_SC_SB_STIFFNESS_THRESHOLD)
        {
            const float nu = material.poissons;
            const float volumeLambda =
                (nu < 0.5f - PXG_SC_SB_STIFFNESS_THRESHOLD) ? nu / ((1.0f - 2.0f * nu) * material.youngs) : 0.0f;
            delta += pxgSbVolumeSolve(P, v0, v1, v2, v3, invDtSq, Qinv, isTGS, volumeLambda);
        }
        deltaLambdaXgradC = pxgMat33Multiply(R, delta);
    }
    else
    {
        float lamesFirst;
        float mu;
        pxgScLameParameters(material.youngs, material.poissons, lamesFirst, mu);

        const float det = pxgSbMat33Determinant(Qinv);
        const float volume = 1.0f / (6.0f * det);
        PxgMat33 F = pxgMat33Multiply(pxgSbMat33(u1, u2, u3), Qinv);

        const float alphaTilde0 = invDtSq / (2.0f * mu * volume);

        float damping = material.elasticityDamping;

        const uint mbyzBase = simTetraMultipliers + (workIndex / 32u) * PXG_SB_TETRA_MULTIPLIER_BLOCK_BYTES_WGSL +
            512u + (workIndex & 31u) * 8u;
        float2 lambdas;
        if (isTGS)
            lambdas = float2(0.0f, 0.0f);
        else
            lambdas = pxgArenaLdFloat2(mbyzBase);

        pxgSbARAPConstraint(deltaLambdaXgradC, lambdas.x, v0, v1, v2, v3, tetR, F, invDt, Qinv, alphaTilde0,
            damping);

        const PxgVec3 dx0 = -pxgSbVec3Sum(deltaLambdaXgradC) * v0.w;
        const PxgVec3 dx1 = deltaLambdaXgradC.column0 * v1.w;
        const PxgVec3 dx2 = deltaLambdaXgradC.column1 * v2.w;
        const PxgVec3 dx3 = deltaLambdaXgradC.column2 * v3.w;

        const PxgVec3 x01 = u1 + (dx1 - dx0);
        const PxgVec3 x02 = u2 + (dx2 - dx0);
        const PxgVec3 x03 = u3 + (dx3 - dx0);

        F = pxgMat33Multiply(pxgSbMat33(x01, x02, x03), Qinv);

        if (material.poissons > PXG_SC_SB_STIFFNESS_THRESHOLD)
        {
            float alphaTilde1 = 0.0f;
            float ratio = 0.0f;

            if (material.poissons < 0.5f - PXG_SC_SB_STIFFNESS_THRESHOLD)
            {
                const float lambda = lamesFirst;
                alphaTilde1 = invDtSq / (lambda * volume);
                ratio = 2.0f * mu / lambda;
            }

            damping *= ratio;

            pxgSbVolumeConstraint(deltaLambdaXgradC, lambdas.y, v0, v1, v2, v3, F, invDt, Qinv, alphaTilde1,
                damping);
        }

        if (!isTGS)
            pxgArenaStFloat2(mbyzBase, lambdas);
    }
}

void pxgSbCpSolveSubTetrahedronWgsl(uint simTetraRestPoses, uint simTetraRotations, PxgQuat initialRotation,
    uint simTetraMultipliers, uint workIndex, inout float4 p0, inout float4 p1, inout float4 p2, inout float4 p3,
    inout float4 v0, inout float4 v1, inout float4 v2, inout float4 v3, float invDtSq, float invDt, bool isTGS,
    bool isFirstIteration, PxsDeformableVolumeMaterialDataSB material)
{
    const PxgMat33 Qinv = pxgSbLdMat33BlockWgsl(simTetraRestPoses + (workIndex / 32u) * 1152u, workIndex & 31u);

    const float4 q4 = pxgArenaLdFloat4(simTetraRotations + workIndex * 16u);

    PxgQuat q = pxgQuat(q4.x, q4.y, q4.z, q4.w);

    const PxgVec3 u1 = pxgLoad3(p1 - p0);
    const PxgVec3 u2 = pxgLoad3(p2 - p0);
    const PxgVec3 u3 = pxgLoad3(p3 - p0);

    {
        if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
            q = initialRotation;

        pxgSbComputeGMTetrahedronRotations(u1, u2, u3, Qinv, q, isFirstIteration);

        pxgArenaStFloat4(simTetraRotations + workIndex * 16u, float4(q.x, q.y, q.z, q.w));
    }

    if (pxgSbMat33Equal(Qinv, pxgSbMat33Zero()))
        return;

    PxgMat33 deltaLambdaXgradC = pxgSbMat33Zero();

    pxgSbTetrahedronsSolveGMWgsl(deltaLambdaXgradC, u1, u2, u3, v0, v1, v2, v3, simTetraMultipliers, invDtSq,
        invDt, workIndex, Qinv, q, isTGS, material);

    const PxgVec3 sum = pxgSbVec3Sum(deltaLambdaXgradC);
    const PxgVec3 deltaPos0 = -sum * p0.w;

    p0 += float4(deltaPos0.x, deltaPos0.y, deltaPos0.z, 0.0f);
    v0 += float4(deltaPos0.x * invDt, deltaPos0.y * invDt, deltaPos0.z * invDt, 0.0f);

    const PxgVec3 deltaPos1 = deltaLambdaXgradC.column0 * p1.w;
    p1 += float4(deltaPos1.x, deltaPos1.y, deltaPos1.z, 0.0f);
    v1 += float4(deltaPos1.x * invDt, deltaPos1.y * invDt, deltaPos1.z * invDt, 0.0f);

    const PxgVec3 deltaPos2 = deltaLambdaXgradC.column1 * p2.w;
    p2 += float4(deltaPos2.x, deltaPos2.y, deltaPos2.z, 0.0f);
    v2 += float4(deltaPos2.x * invDt, deltaPos2.y * invDt, deltaPos2.z * invDt, 0.0f);

    const PxgVec3 deltaPos3 = deltaLambdaXgradC.column2 * p3.w;
    p3 += float4(deltaPos3.x, deltaPos3.y, deltaPos3.z, 0.0f);
    v3 += float4(deltaPos3.x * invDt, deltaPos3.y * invDt, deltaPos3.z * invDt, 0.0f);
}

void pxgSbCpSolveTetrahedronsPartitionWgsl(PxgSoftBodyWgsl shSoftbody, uint workIndex, uint nbTets, float invDt,
    bool isTGS, bool isFirstIteration, uint materials, uint threadIdx)
{
    const float invDtSq = invDt * invDt;

    const uint curPositions = shSoftbody.mSimPosition_InvMassCP;
    const uint velocities = shSoftbody.mSimVelocity_invMassCP;
    const uint writeIndices = shSoftbody.mSimRemapOutputCP;

    const uint unorderedPositions = shSoftbody.mSimPosition_InvMass;
    const uint unorderedVelocities = shSoftbody.mSimVelocity_InvMass;
    const uint pullInds = shSoftbody.mSimPullIndices;

    const uint16_t globalMaterialIndex = pxgArenaLdU16(shSoftbody.mOrderedMaterialIndices + workIndex * 2u);
    const PxsDeformableVolumeMaterialDataSB material =
        pxgSbLdDeformableVolumeMaterialWgsl(materials + uint(globalMaterialIndex) * 32u);

    float4 p[4];
    float4 v[4];

    {
        uint4 pullInd = pxgArenaLdUint4(pullInds + workIndex * 16u);
        pullInd.x &= PXG_SC_SB_PULL_IND_MASK;

        uint pullIndPtr[4];
        pullIndPtr[0] = pullInd.x;
        pullIndPtr[1] = pullInd.y;
        pullIndPtr[2] = pullInd.z;
        pullIndPtr[3] = pullInd.w;

        for (uint i = 0u; i < 4u; ++i)
        {
            if (pullIndPtr[i] < PXG_SC_SB_PULL_IND_MASK)
            {
                p[i] = pxgArenaLdFloat4(unorderedPositions + pullIndPtr[i] * 16u);
                v[i] = pxgArenaLdFloat4(unorderedVelocities + pullIndPtr[i] * 16u);
            }
            else
            {
                p[i] = pxgArenaLdFloat4(curPositions + (workIndex + i * nbTets) * 16u);
                v[i] = pxgArenaLdFloat4(velocities + (workIndex + i * nbTets) * 16u);
            }
        }
    }

    const PxgMat33 Qinv = pxgSbLdMat33BlockWgsl(shSoftbody.mSimTetraRestPoses + (workIndex / 32u) * 1152u, workIndex & 31u);

    const float4 q4 = pxgArenaLdFloat4(shSoftbody.mSimTetraRotations + workIndex * 16u);
    PxgQuat q = pxgQuat(q4.x, q4.y, q4.z, q4.w);

    const PxgVec3 u1 = pxgLoad3(p[1] - p[0]);
    const PxgVec3 u2 = pxgLoad3(p[2] - p[0]);
    const PxgVec3 u3 = pxgLoad3(p[3] - p[0]);

    {
        if (pxgSbQuatMagnitudeSquared(q) == 0.0f)
            q = shSoftbody.mInitialRotation;

        pxgSbComputeGMTetrahedronRotations(u1, u2, u3, Qinv, q, isFirstIteration);

        pxgArenaStFloat4(shSoftbody.mSimTetraRotations + workIndex * 16u, float4(q.x, q.y, q.z, q.w));
    }

    PxgMat33 deltaLambdaXgradC = pxgSbMat33Zero();
    if (!pxgSbMat33Equal(Qinv, pxgSbMat33Zero()))
    {
        pxgSbTetrahedronsSolveGMWgsl(deltaLambdaXgradC, u1, u2, u3, v[0], v[1], v[2], v[3],
            shSoftbody.mSimTetraMultipliers, invDtSq, invDt, workIndex, Qinv, q, isTGS, material);
    }

    const uint4 writeIndex4 = pxgArenaLdUint4(writeIndices + workIndex * 16u);
    uint writeIndexPtr[4];
    writeIndexPtr[0] = writeIndex4.x;
    writeIndexPtr[1] = writeIndex4.y;
    writeIndexPtr[2] = writeIndex4.z;
    writeIndexPtr[3] = writeIndex4.w;

    for (uint i = 0u; i < 4u; ++i)
    {
        PxgVec3 deltaPos;
        if (i == 0u)
            deltaPos = -pxgSbVec3Sum(deltaLambdaXgradC) * p[i].w;
        else
            deltaPos = pxgSbMat33Column(deltaLambdaXgradC, i - 1u) * p[i].w;
        const uint writeIndex = writeIndexPtr[i];
        pxgArenaStFloat4(
            curPositions + writeIndex * 16u, float4(p[i].x + deltaPos.x, p[i].y + deltaPos.y, p[i].z + deltaPos.z, p[i].w));
        const PxgVec3 deltaV = deltaPos * invDt;
        pxgArenaStFloat4(
            velocities + writeIndex * 16u, float4(v[i].x + deltaV.x, v[i].y + deltaV.y, v[i].z + deltaV.z, v[i].w));
    }
}

void pxgSbCpSolveHexahedronsElementCoreWgsl(PxgSoftBodyWgsl shSoftbody, uint workIndex, uint nbTets,
    float invDt, bool isTGS, bool isFirstIteration, uint materials, uint numTetsPerElement,
    out float4 p[8], out float4 v[8], out uint pullIndPtr[8])
{
    const float invDtSq = invDt * invDt;
    const uint nbElements = nbTets / numTetsPerElement;

    const uint unorderedPositions = shSoftbody.mSimPosition_InvMass;
    const uint unorderedVelocities = shSoftbody.mSimVelocity_InvMass;
    const uint pullInds = shSoftbody.mSimPullIndices;

    const uint16_t globalMaterialIndex = pxgArenaLdU16(shSoftbody.mOrderedMaterialIndices + workIndex * 2u);

    const PxsDeformableVolumeMaterialDataSB material =
        pxgSbLdDeformableVolumeMaterialWgsl(materials + uint(globalMaterialIndex) * 32u);

    uint4 pullInd[2];
    pullInd[0] = pxgArenaLdUint4(pullInds + workIndex * 16u);
    pullInd[1] = pxgArenaLdUint4(pullInds + (workIndex + nbElements) * 16u);

    pullIndPtr[0] = pullInd[0].x;
    pullIndPtr[1] = pullInd[0].y;
    pullIndPtr[2] = pullInd[0].z;
    pullIndPtr[3] = pullInd[0].w;
    pullIndPtr[4] = pullInd[1].x;
    pullIndPtr[5] = pullInd[1].y;
    pullIndPtr[6] = pullInd[1].z;
    pullIndPtr[7] = pullInd[1].w;

    const bool flipped = (pullInd[0].x & PXG_SC_SB_FLIPPED_MASK) != 0u;
    pullInd[0].x &= PXG_SC_SB_PULL_IND_MASK;
    pullIndPtr[0] = pullInd[0].x;

    for (uint i = 0u; i < 8u; ++i)
    {
        p[i] = pxgArenaLdFloat4(unorderedPositions + pullIndPtr[i] * 16u);
        v[i] = pxgArenaLdFloat4(unorderedVelocities + pullIndPtr[i] * 16u);
    }

    uint offset = 0u;
    if (numTetsPerElement == 5u && flipped)
        offset = 20u;

    for (uint i = 0u; i < numTetsPerElement; ++i)
    {
        const uint a = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 0u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 0u + offset]);
        const uint b = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 1u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 1u + offset]);
        const uint c = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 2u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 2u + offset]);
        const uint d = (numTetsPerElement == 5u ? pxgScSbTets5PerVoxel[4u * i + 3u + offset]
                                                : pxgScSbTets6PerVoxel[4u * i + 3u + offset]);
        pxgSbCpSolveSubTetrahedronWgsl(shSoftbody.mSimTetraRestPoses, shSoftbody.mSimTetraRotations,
            shSoftbody.mInitialRotation, shSoftbody.mSimTetraMultipliers, workIndex + nbElements * i, p[a], p[b], p[c],
            p[d], v[a], v[b], v[c], v[d], invDtSq, invDt, isTGS, isFirstIteration, material);
    }
}

void pxgSbCpSolveHexahedronsPartitionGSWgsl(PxgSoftBodyWgsl shSoftbody, uint workIndex, uint nbTets,
    float invDt, bool isTGS, bool isFirstIteration, uint materials, uint numTetsPerElement)
{
    float4 p[8];
    float4 v[8];
    uint pullIndPtr[8];
    pxgSbCpSolveHexahedronsElementCoreWgsl(shSoftbody, workIndex, nbTets, invDt, isTGS, isFirstIteration, materials,
        numTetsPerElement, p, v, pullIndPtr);

    const uint unorderedPositions = shSoftbody.mSimPosition_InvMass;
    const uint unorderedVelocities = shSoftbody.mSimVelocity_InvMass;
    for (uint i = 0u; i < 8u; ++i)
    {
        const uint index = pullIndPtr[i];
        pxgArenaStFloat4(shSoftbody.mSimDeltaPos + index * 16u,
            pxgArenaLdFloat4(shSoftbody.mSimDeltaPos + index * 16u) + (p[i] - pxgArenaLdFloat4(unorderedPositions + index * 16u)));
        pxgArenaStFloat4(unorderedPositions + index * 16u, p[i]);
        pxgArenaStFloat4(unorderedVelocities + index * 16u, v[i]);
    }
}

void pxgSbCpSolveHexahedronsPartitionJacobiWgsl(PxgSoftBodyWgsl shSoftbody, uint workIndex, uint nbTets,
    float invDt, bool isTGS, uint materials, uint numTetsPerElement)
{
    float4 p[8];
    float4 v[8];
    uint pullIndPtr[8];
    pxgSbCpSolveHexahedronsElementCoreWgsl(shSoftbody, workIndex, nbTets, invDt, isTGS, false, materials,
        numTetsPerElement, p, v, pullIndPtr);

    const uint unorderedPositions = shSoftbody.mSimPosition_InvMass;
    for (uint i = 0u; i < 8u; ++i)
    {
        const uint index = pullIndPtr[i];
        const float4 delta4 = p[i] - pxgArenaLdFloat4(unorderedPositions + index * 16u);

        const PxgVec3 delta = pxgLoad3(delta4);
        pxgSbAtomicAddVec3WWgsl(shSoftbody.mSimDelta + index * 16u, delta, 1.0f);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_gm_cp_solveTetrahedronsPartitionLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies,
    uint numActiveSoftbodies,
    float invDt,
    uint partitionId,
    uint isTGS,
    uint isFirstIteration,
    uint materials)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    if ((softbody.mBodyFlags & PXG_SC_SB_BODY_KINEMATIC) != 0u)
        return;

    const uint groupThreadIdx = groupThreadId.x + groupId.x * blockDimX;

    const uint nbTets = softbody.mNumTetsGM;
    const uint numPartitions = softbody.mNumPartitionsGM;

    if (nbTets > 0u && partitionId < numPartitions)
    {
        const uint startInd = partitionId > 0u
            ? pxgArenaU(softbody.mSimAccumulatedPartitionsCP + (partitionId - 1u) * 4u)
            : 0u;
        const uint endInd = pxgArenaU(softbody.mSimAccumulatedPartitionsCP + partitionId * 4u);

        const uint workIndex = startInd + groupThreadIdx;

        if (workIndex < endInd)
        {
            if (softbody.mNumTetsPerElement == 1u)
            {
                pxgSbCpSolveTetrahedronsPartitionWgsl(
                    softbody, workIndex, nbTets, invDt, isTGS != 0u, isFirstIteration != 0u, materials, groupThreadId.x);
            }
            else
            {
                pxgSbCpSolveHexahedronsPartitionGSWgsl(softbody, workIndex, nbTets, invDt, isTGS != 0u,
                    isFirstIteration != 0u, materials, softbody.mNumTetsPerElement);
            }
        }
    }
}

groupshared PxgSoftBodyWgsl pxgSbShJacobiBody;
groupshared uint pxgSbShJacobiRange[2];

[shader("compute")]
[numthreads(32, 1, 1)]
void sb_gm_cp_solveTetrahedronsJacobiPartitionLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies,
    uint numActiveSoftbodies,
    float invDt,
    uint isTGS,
    uint materials)
{
    uint rawRun = 0u;
    if (groupThreadId.x == 0u)
    {
        const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
        pxgSbShJacobiBody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);
        if (pxgSbShJacobiBody.mNumPartitionsGM > PXG_SC_SB_PARTITION_LIMIT &&
            pxgSbShJacobiBody.mNumTetsPerElement != 1u &&
            (pxgSbShJacobiBody.mBodyFlags & PXG_SC_SB_BODY_KINEMATIC) == 0u)
        {
            const uint startInd = pxgArenaU(
                pxgSbShJacobiBody.mSimAccumulatedPartitionsCP + (PXG_SC_SB_PARTITION_LIMIT - 1u) * 4u);
            const uint endInd = pxgArenaU(
                pxgSbShJacobiBody.mSimAccumulatedPartitionsCP + PXG_SC_SB_PARTITION_LIMIT * 4u);
            pxgSbShJacobiRange[0] = startInd;
            pxgSbShJacobiRange[1] = endInd;
            rawRun = (startInd < endInd) ? 1u : 0u;
        }
    }
    if (pxgWgUniform(rawRun) == 0u)
        return;

    const PxgSoftBodyWgsl softbody = pxgSbShJacobiBody;
    const uint workIndex = pxgSbShJacobiRange[0] + groupThreadId.x + groupId.x * blockDimX;
    if (workIndex < pxgSbShJacobiRange[1])
    {
        pxgSbCpSolveHexahedronsPartitionJacobiWgsl(softbody, workIndex, softbody.mNumTetsGM, invDt, isTGS != 0u,
            materials, softbody.mNumTetsPerElement);
    }
}
#endif


#if PXG_WGSL
// ---------------------------------------------------------------------------
// sb_calculateStressLaunch, arena form.

[shader("compute")]
[numthreads(256, 1, 1)]
void sb_calculateStressLaunch(
    uint3 dispatchThreadId : SV_DispatchThreadID,
    uint3 groupThreadId : SV_GroupThreadID,
    uint3 groupId : SV_GroupID,
    uint blockDimX,
    uint gridDimX,
    uint gSoftbodies,
    uint activeSoftbodies,
    uint matData)
{
    const uint softbodyId = pxgArenaU(activeSoftbodies + groupId.y * 4u);
    const PxgSoftBodyWgsl softbody = pxgArenaLdSoftBodyWgsl(gSoftbodies + softbodyId * 432u);

    if ((softbody.mVolumeFlags & PXG_SC_SB_VOLUME_COMPUTE_STRESS_TENSOR) != 0u ||
        (softbody.mBodyFlags & PXG_SC_SB_BODY_DISABLE_SELF_COLLISION) == 0u)
    {
        const uint tetrahedronIdx = groupThreadId.x + groupId.x * blockDimX;

        const uint nbTets = softbody.mNumTets;

        if (tetrahedronIdx < nbTets)
        {
            const uint positions = softbody.mPosition_InvMass;
            const uint tetInds = softbody.mTetIndices;
            const uint restPoses = softbody.mTetraRestPoses;
            const uint tetraRotations = softbody.mTetraRotations;

            const PxgQuat initialRotation = softbody.mInitialRotation;

            const uint4 tetIdx = pxgArenaLdUint4(tetInds + tetrahedronIdx * 16u);

            const float4 p0 = pxgArenaLdFloat4(positions + tetIdx.x * 16u);
            const float4 p1 = pxgArenaLdFloat4(positions + tetIdx.y * 16u);
            const float4 p2 = pxgArenaLdFloat4(positions + tetIdx.z * 16u);
            const float4 p3 = pxgArenaLdFloat4(positions + tetIdx.w * 16u);

            const PxgVec3 u1 = pxgLoad3(p1 - p0);
            const PxgVec3 u2 = pxgLoad3(p2 - p0);
            const PxgVec3 u3 = pxgLoad3(p3 - p0);

            const PxgMat33 Qinv = pxgSbLdMat33Wgsl(restPoses + tetrahedronIdx * 36u);

            const PxgMat33 P = pxgSbMat33(u1, u2, u3);

            PxgMat33 F = pxgMat33Multiply(P, Qinv);

            const float4 tetraRot = pxgArenaLdFloat4(tetraRotations + tetrahedronIdx * 16u);

            const PxgQuat q = pxgQuat(tetraRot.x, tetraRot.y, tetraRot.z, tetraRot.w);

            const PxgMat33 R = pxgMat33FromQuat(q);

            const PxgMat33 RTranspose = pxgMat33Transpose(R);

            F = pxgMat33Multiply(RTranspose, F);

            const uint16_t globalMaterialIndex = pxgArenaLdU16(softbody.mMaterialIndices + tetrahedronIdx * 2u);
            const PxsDeformableVolumeMaterialDataSB mat =
                pxgSbLdDeformableVolumeMaterialWgsl(matData + uint(globalMaterialIndex) * 32u);

            const float E = mat.youngs;
            const float nu = mat.poissons;
            float lambda = E * nu / ((1.0f + nu) * (1.0f - 2.0f * nu));
            float mu = 0.5f * E / (1.0f + nu);

            lambda += mu * (5.0f / 6.0f);
            mu = mu * (4.0f / 3.0f);

            const PxgMat33 I = pxgMat33Identity();
            const PxgMat33 eps = (pxgMat33Transpose(F) + F) * 0.5f - I;
            const float trace = eps.column0.x + eps.column1.y + eps.column2.z;
            const PxgMat33 sigma = eps * 2.0f * mu + I * (lambda * trace);

            const float q1 = pxgSbMat33Elem(eps, 0u, 0u);
            const float q2 = pxgSbMat33Elem(eps, 1u, 1u);
            const float q3 = pxgSbMat33Elem(eps, 2u, 2u);
            const float q12 = q1 - q2;
            const float q23 = q2 - q3;
            const float q31 = q3 - q1;
            const float constant = 0.70710678118654752440084436210485f;
            const float stress = sqrt(q12 * q12 + q23 * q23 + q31 * q31) * constant;

            const uint stressBase = softbody.mTetraStresses + tetrahedronIdx * 36u;
            pxgArenaSetF(stressBase + 0u, sigma.column0.x);
            pxgArenaSetF(stressBase + 4u, sigma.column0.y);
            pxgArenaSetF(stressBase + 8u, sigma.column0.z);
            pxgArenaSetF(stressBase + 12u, sigma.column1.x);
            pxgArenaSetF(stressBase + 16u, sigma.column1.y);
            pxgArenaSetF(stressBase + 20u, sigma.column1.z);
            pxgArenaSetF(stressBase + 24u, sigma.column2.x);
            pxgArenaSetF(stressBase + 28u, sigma.column2.y);
            pxgArenaSetF(stressBase + 32u, sigma.column2.z);
            pxgArenaSetF(softbody.mTetraStressCoefficient + tetrahedronIdx * 4u, stress);
        }
    }
}
#endif

#endif
