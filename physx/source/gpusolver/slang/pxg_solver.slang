// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of the gpusolver integration / pre-integration device code:
//
//   gpusolver/src/CUDA/integration.cuh          -> pxgIntegrateCore / pxgSleepCheck
//   gpusolver/src/CUDA/integration.cu           -> integrateCoreParallelLaunch
//   gpusolver/src/CUDA/integrationTGS.cu        -> integrateCoreParallelLaunchTGS
//   gpusolver/src/CUDA/preIntegration.cuh       -> pxgPreIntegration
//   gpusolver/src/CUDA/preIntegration.cu        -> preIntegrationLaunch, initStaticKinematics
//   gpusolver/src/CUDA/preIntegrationTGS.cu     -> preIntegrationLaunchTGS
//
// Entry names and parameter order match the reference kernels. ABI deltas and
// deviations are documented in README.md.

#ifndef PXG_SOLVER_SLANG_H
#define PXG_SOLVER_SLANG_H

#include "pxg_solver_runtime.slang"

// ---------------------------------------------------------------------------
// Shared memory for pxgPreIntegration. The reference declares these inside the
// kernel; Slang requires groupshared arrays at file scope.
//
//   __shared__ uint   sharedBufferSpace[PRE_INTEGRATION / 32][16 * 33];
//   __shared__ PxU32 sharedIslandNodeIndices[PRE_INTEGRATION / 32][32];

static const uint PXG_PRE_INTEGRATION_WARPS = PXG_PRE_INTEGRATION_BLOCK_DIM / 32u; // 4

groupshared uint pxgPreIntegrationSharedBufferSpace[PXG_PRE_INTEGRATION_WARPS][16 * 33];
groupshared uint pxgPreIntegrationSharedIslandNodeIndices[PXG_PRE_INTEGRATION_WARPS][32];

// ---------------------------------------------------------------------------
// Swizzled shared-memory reads (preIntegration.cuh). The reference templates on
// (RetType, ContainedClass); here the element size in uint4 is passed
// explicitly so one helper covers every container.

struct PxgUShort2 { uint16_t x; uint16_t y; };

static const uint PXG_BODY_SIM_SIZE_IN_UINT4 = 14u;        // sizeof(PxgBodySim) / sizeof(uint4)
static const uint PXG_SOLVER_BODY_DATA_SIZE_IN_UINT4 = 6u; // sizeof(PxgSolverBodyData) / sizeof(uint4)

// Reads a 4-byte element from the swizzled shared buffer.
uint pxgReadSwizzledWord(uint warpIndex, uint element, uint quadwordWithinElem,
    uint elemInQuadword, uint quadwordsPerElement)
{
    const uint quadword = element * quadwordsPerElement + quadwordWithinElem;
    const uint page = quadword / 32u;
    const uint subpage = quadword & 31u;
    const uint address = page * 128u + elemInQuadword * 32u + subpage;
    return pxgPreIntegrationSharedBufferSpace[warpIndex][address];
}

float pxgReadSwizzledWordFloat(uint warpIndex, uint element, uint quadwordWithinElem,
    uint elemInQuadword, uint quadwordsPerElement)
{
    return asfloat(pxgReadSwizzledWord(warpIndex, element, quadwordWithinElem, elemInQuadword, quadwordsPerElement));
}

PxgUShort2 pxgReadSwizzledWordUShort2(uint warpIndex, uint element, uint quadwordWithinElem,
    uint elemInQuadword, uint quadwordsPerElement)
{
    const uint packed = pxgReadSwizzledWord(warpIndex, element, quadwordWithinElem, elemInQuadword, quadwordsPerElement);
    PxgUShort2 res;
    res.x = uint16_t(packed & 0xFFFFu);
    res.y = uint16_t(packed >> 16);
    return res;
}

float4 pxgReadSwizzledFloat4(uint warpIndex, uint element, uint quadwordWithinElem,
    uint quadwordsPerElement)
{
    const uint quadword = element * quadwordsPerElement + quadwordWithinElem;
    const uint page = quadword / 32u;
    const uint subpage = quadword & 31u;
    const uint address = page * 128u + subpage;
    return float4(
        asfloat(pxgPreIntegrationSharedBufferSpace[warpIndex][address]),
        asfloat(pxgPreIntegrationSharedBufferSpace[warpIndex][address + 32u]),
        asfloat(pxgPreIntegrationSharedBufferSpace[warpIndex][address + 64u]),
        asfloat(pxgPreIntegrationSharedBufferSpace[warpIndex][address + 96u]));
}

// ---------------------------------------------------------------------------
// integration.cuh

PxgVec3 pxgComputeSafeSqrtInertia(PxgVec3 v)
{
    return pxgVec3(sqrt(v.x), sqrt(v.y), sqrt(v.z));
}

// transformInertiaTensor(invD, M, PxMat33& mIInv)
void pxgTransformInertiaTensorMat33(PxgVec3 invD, PxgMat33 M, inout PxgMat33 mIInv)
{
    const float axx = invD.x * pxgMat33At(M, 0u, 0u), axy = invD.x * pxgMat33At(M, 1u, 0u), axz = invD.x * pxgMat33At(M, 2u, 0u);
    const float byx = invD.y * pxgMat33At(M, 0u, 1u), byy = invD.y * pxgMat33At(M, 1u, 1u), byz = invD.y * pxgMat33At(M, 2u, 1u);
    const float czx = invD.z * pxgMat33At(M, 0u, 2u), czy = invD.z * pxgMat33At(M, 1u, 2u), czz = invD.z * pxgMat33At(M, 2u, 2u);

    pxgMat33Set(mIInv, 0u, 0u, fma(axx, pxgMat33At(M, 0u, 0u), fma(byx, pxgMat33At(M, 0u, 1u), czx * pxgMat33At(M, 0u, 2u))));
    pxgMat33Set(mIInv, 1u, 1u, fma(axy, pxgMat33At(M, 1u, 0u), fma(byy, pxgMat33At(M, 1u, 1u), czy * pxgMat33At(M, 1u, 2u))));
    pxgMat33Set(mIInv, 2u, 2u, fma(axz, pxgMat33At(M, 2u, 0u), fma(byz, pxgMat33At(M, 2u, 1u), czz * pxgMat33At(M, 2u, 2u))));

    const float m01 = fma(axx, pxgMat33At(M, 1u, 0u), fma(byx, pxgMat33At(M, 1u, 1u), czx * pxgMat33At(M, 1u, 2u)));
    pxgMat33Set(mIInv, 0u, 1u, m01);
    pxgMat33Set(mIInv, 1u, 0u, m01);

    const float m02 = fma(axx, pxgMat33At(M, 2u, 0u), fma(byx, pxgMat33At(M, 2u, 1u), czx * pxgMat33At(M, 2u, 2u)));
    pxgMat33Set(mIInv, 0u, 2u, m02);
    pxgMat33Set(mIInv, 2u, 0u, m02);

    const float m12 = fma(axy, pxgMat33At(M, 2u, 0u), fma(byy, pxgMat33At(M, 2u, 1u), czy * pxgMat33At(M, 2u, 2u)));
    pxgMat33Set(mIInv, 1u, 2u, m12);
    pxgMat33Set(mIInv, 2u, 1u, m12);
}

// transformInertiaTensor(invD, M, PxAlignedMat33& mIInv)
void pxgTransformInertiaTensorAlignedMat33(PxgVec3 invD, PxgMat33 M, inout PxgAlignedMat33 mIInv)
{
    const float axx = invD.x * pxgMat33At(M, 0u, 0u), axy = invD.x * pxgMat33At(M, 1u, 0u), axz = invD.x * pxgMat33At(M, 2u, 0u);
    const float byx = invD.y * pxgMat33At(M, 0u, 1u), byy = invD.y * pxgMat33At(M, 1u, 1u), byz = invD.y * pxgMat33At(M, 2u, 1u);
    const float czx = invD.z * pxgMat33At(M, 0u, 2u), czy = invD.z * pxgMat33At(M, 1u, 2u), czz = invD.z * pxgMat33At(M, 2u, 2u);

    PxgMat33 outM = pxgMat33Zero();
    pxgMat33Set(outM, 0u, 0u, axx * pxgMat33At(M, 0u, 0u) + byx * pxgMat33At(M, 0u, 1u) + czx * pxgMat33At(M, 0u, 2u));
    pxgMat33Set(outM, 1u, 1u, axy * pxgMat33At(M, 1u, 0u) + byy * pxgMat33At(M, 1u, 1u) + czy * pxgMat33At(M, 1u, 2u));
    pxgMat33Set(outM, 2u, 2u, axz * pxgMat33At(M, 2u, 0u) + byz * pxgMat33At(M, 2u, 1u) + czz * pxgMat33At(M, 2u, 2u));

    const float m01 = axx * pxgMat33At(M, 1u, 0u) + byx * pxgMat33At(M, 1u, 1u) + czx * pxgMat33At(M, 1u, 2u);
    pxgMat33Set(outM, 0u, 1u, m01);
    pxgMat33Set(outM, 1u, 0u, m01);

    const float m02 = axx * pxgMat33At(M, 2u, 0u) + byx * pxgMat33At(M, 2u, 1u) + czx * pxgMat33At(M, 2u, 2u);
    pxgMat33Set(outM, 0u, 2u, m02);
    pxgMat33Set(outM, 2u, 0u, m02);

    const float m12 = axy * pxgMat33At(M, 2u, 0u) + byy * pxgMat33At(M, 2u, 1u) + czy * pxgMat33At(M, 2u, 2u);
    pxgMat33Set(outM, 1u, 2u, m12);
    pxgMat33Set(outM, 2u, 1u, m12);

    mIInv.column0 = float4(outM.column0.x, outM.column0.y, outM.column0.z, 0.0f);
    mIInv.column1 = float4(outM.column1.x, outM.column1.y, outM.column1.z, 0.0f);
    mIInv.column2 = float4(outM.column2.x, outM.column2.y, outM.column2.z, 0.0f);
}

PxgVec3 pxgGetGravityAcceleration(uint disableGravity, float accelScale, PxgVec3 gravity, float dt)
{
    if (disableGravity == 0u)
    {
        return gravity * accelScale * dt;
    }

    return pxgVec3Zero();
}

void pxgBodyCoreComputeUnconstrainedVelocity(
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW,
    inout float4 linearVelocityXYZ_inverseMassW, inout float4 angularVelocityXYZ_maxPenBiasW,
    uint lockFlags, uint disableGravity, float accelScale, PxgVec3 gravity,
    float4 linearAccel, float4 angularAccel, float dt)
{
    PxgVec3 linearVelocity = pxgVec3(linearVelocityXYZ_inverseMassW.x, linearVelocityXYZ_inverseMassW.y, linearVelocityXYZ_inverseMassW.z);
    PxgVec3 angularVelocity = pxgVec3(angularVelocityXYZ_maxPenBiasW.x, angularVelocityXYZ_maxPenBiasW.y, angularVelocityXYZ_maxPenBiasW.z);
    const float4 temp = maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;

    // Multiply everything that needs multiplied by dt to improve code generation.
    const PxgVec3 linearAccelTimesDT = pxgGetGravityAcceleration(disableGravity, accelScale, gravity, dt) +
        pxgVec3(linearAccel.x, linearAccel.y, linearAccel.z) * dt;
    const PxgVec3 angularAccelTimesDT = pxgVec3(angularAccel.x, angularAccel.y, angularAccel.z) * dt;
    const float linearDampingTimesDT = temp.z * dt;
    const float angularDampingTimesDT = temp.w * dt;
    const float oneMinusLinearDampingTimesDT = 1.0f - linearDampingTimesDT;
    const float oneMinusAngularDampingTimesDT = 1.0f - angularDampingTimesDT;

    // TODO context-global gravity
    linearVelocity += linearAccelTimesDT;
    angularVelocity += angularAccelTimesDT;

    // Apply damping.
    const float linVelMultiplier = pxgFsel(oneMinusLinearDampingTimesDT, oneMinusLinearDampingTimesDT, 0.0f);
    const float angVelMultiplier = pxgFsel(oneMinusAngularDampingTimesDT, oneMinusAngularDampingTimesDT, 0.0f);
    linearVelocity *= linVelMultiplier;
    angularVelocity *= angVelMultiplier;

    // Clamp velocity
    const float angVelSq = pxgMagnitudeSquared(angularVelocity);
    if (angVelSq > temp.y)
    {
        angularVelocity *= sqrt(temp.y / angVelSq);
    }

    const float linVelSq = pxgMagnitudeSquared(linearVelocity);
    if (linVelSq > temp.x)
    {
        linearVelocity *= sqrt(temp.x / linVelSq);
    }

    linearVelocityXYZ_inverseMassW.x = (lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : linearVelocity.x;
    linearVelocityXYZ_inverseMassW.y = (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : linearVelocity.y;
    linearVelocityXYZ_inverseMassW.z = (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : linearVelocity.z;
    angularVelocityXYZ_maxPenBiasW.x = (lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : angularVelocity.x;
    angularVelocityXYZ_maxPenBiasW.y = (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : angularVelocity.y;
    angularVelocityXYZ_maxPenBiasW.z = (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : angularVelocity.z;
}

void pxgUpdateWakeCounter(inout bool freeze, inout float4 solverBodyLinVel, inout float4 solverBodyAngVel,
    PxgAlignedTransform body2World, inout PxgBodySim bodySim, inout PxgSolverBodySleepData sleepData,
    float4 inverseInertia, PxgVec3 linearMotionVel, PxgVec3 angularMotionVel, float invertedMass, float dt,
    float invDt, bool enableStabilization, bool hasStaticTouch, uint numCountedInteractions, uint nodeIndex)
{
    // update the body's sleep state and
    const float wakeCounterResetTime = 20.0f * 0.02f;

    const float4 freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex = bodySim.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    const float4 sleepLinVelAccXYZ_freezeCountW = bodySim.sleepLinVelAccXYZ_freezeCountW;
    const float4 sleepAngVelAccXYZ_accelScaleW = bodySim.sleepAngVelAccXYZ_accelScaleW;

    float wc = freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.y; // wakeCounter;

    uint flags = bodySim.internalFlags & (PXG_RB_eFROZEN | PXG_RB_eGPU_FLAGS | PXG_RB_eFREE_FLAGS);
    float freezeCount = sleepLinVelAccXYZ_freezeCountW.w;
    float accelScale = sleepAngVelAccXYZ_accelScaleW.w;

    bool alreadyUpdateWC = false;
    PxgVec3 sleepLinVelAcc = pxgVec3Zero();
    PxgVec3 sleepAngVelAcc = pxgVec3Zero();

    {
        if (enableStabilization)
        {
            const uint maxCountedInteractions = 10u;

            // calculate normalized energy: kinetic energy divided by mass
            const PxgVec3 inertia = pxgVec3(
                inverseInertia.x > 0.0f ? 1.0f / inverseInertia.x : 1.0f,
                inverseInertia.y > 0.0f ? 1.0f / inverseInertia.y : 1.0f,
                inverseInertia.z > 0.0f ? 1.0f / inverseInertia.z : 1.0f);
            sleepLinVelAcc = linearMotionVel;
            sleepAngVelAcc = angularMotionVel;

            // scale threshold by cluster factor (more contacts => higher sleep threshold)
            const uint clusterFactor = min(numCountedInteractions, maxCountedInteractions);

            float invMass = invertedMass;
            if (invMass == 0.0f)
                invMass = 1.0f;

            const float angular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
            const float linear = pxgMagnitudeSquared(sleepLinVelAcc);
            const float frameNormalizedEnergy = 0.5f * (angular + linear);

            const float cf = hasStaticTouch ? float(clusterFactor) : 0.0f;
            const float freezeThresh = cf * freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.x;
            freezeCount = max(freezeCount - dt, 0.0f);

            bool settled = true;

            accelScale = min(1.0f, accelScale + dt);

            if (frameNormalizedEnergy >= freezeThresh)
            {
                settled = false;

                freezeCount = PXD_FREEZE_INTERVAL;
            }

            if (!hasStaticTouch)
            {
                accelScale = 1.0f;
                settled = false;
            }

            if (settled)
            {
                // Dampen bodies that are just about to go to sleep
                if (cf > 1.0f)
                {
                    const float d = 1.0f - (PXD_SLEEP_DAMPING * dt);

                    solverBodyLinVel = solverBodyLinVel * d;
                    solverBodyAngVel = solverBodyAngVel * d;
                    accelScale = accelScale * 0.75f + 0.25f * PXD_FREEZE_SCALE;
                }

                freeze = freezeCount == 0.0f && frameNormalizedEnergy <
                    (freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.x * PXD_FREEZE_TOLERANCE);
            }

            if (freeze)
            {
                // current flag isn't frozen but freeze flag raise so we need to raise the frozen flag in this frame
                const bool wasNotFrozen = (flags & PXG_RB_eFROZEN) == 0;
                flags |= PXG_RB_eFROZEN;
                if (wasNotFrozen)
                    flags |= PXG_RB_eFREEZE_THIS_FRAME;
            }
            else
            {
                const bool wasFrozen = (flags & PXG_RB_eFROZEN) != 0;
                flags &= PXG_RB_eGPU_FLAGS | PXG_RB_eFREE_FLAGS;
                if (wasFrozen)
                    flags |= PXG_RB_eUNFREEZE_THIS_FRAME;
            }

            /*KS: New algorithm for sleeping when using stabilization:
             * Energy *this frame* must be higher than sleep threshold and accumulated energy over previous frames
             * must be higher than clusterFactor*energyThreshold.
             */
            if (wc < wakeCounterResetTime * 0.5f || wc < dt)
            {
                // Accumulate energy
                sleepLinVelAcc.x += sleepLinVelAccXYZ_freezeCountW.x;
                sleepLinVelAcc.y += sleepLinVelAccXYZ_freezeCountW.y;
                sleepLinVelAcc.z += sleepLinVelAccXYZ_freezeCountW.z;

                sleepAngVelAcc.x += sleepAngVelAccXYZ_accelScaleW.x;
                sleepAngVelAcc.y += sleepAngVelAccXYZ_accelScaleW.y;
                sleepAngVelAcc.z += sleepAngVelAccXYZ_accelScaleW.z;

                // If energy this frame is high
                const float sleepThreshold = freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.z;

                if (frameNormalizedEnergy >= sleepThreshold)
                {
                    // Compute energy over sleep preparation time
                    const float sleepAngular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
                    const float sleepLinear = pxgMagnitudeSquared(sleepLinVelAcc);

                    const float normalizedEnergy = 0.5f * (sleepAngular + sleepLinear);
                    const float sleepClusterFactor = float(clusterFactor) + 1.0f;

                    // scale threshold by cluster factor (more contacts => higher sleep threshold)
                    const float threshold = sleepClusterFactor * sleepThreshold;

                    // If energy over sleep preparation time is high
                    if (normalizedEnergy >= threshold)
                    {
                        // Wake up
                        sleepAngVelAcc = pxgVec3Zero();
                        sleepLinVelAcc = pxgVec3Zero();

                        const float factor = sleepThreshold == 0.0f ? 2.0f : min(normalizedEnergy / threshold, 2.0f);
                        const float oldWc = wc;
                        wc = factor * 0.5f * wakeCounterResetTime + dt * (sleepClusterFactor - 1.0f);

                        if (oldWc == 0.0f)
                            flags |= PXG_RB_eACTIVATE_THIS_FRAME;

                        alreadyUpdateWC = true;
                    }
                }
            }
        }
        else
        {
            if (wc < wakeCounterResetTime * 0.5f || wc < dt)
            {
                // calculate normalized energy: kinetic energy divided by mass
                const PxgVec3 inertia = pxgVec3(
                    inverseInertia.x > 0.0f ? 1.0f / inverseInertia.x : 1.0f,
                    inverseInertia.y > 0.0f ? 1.0f / inverseInertia.y : 1.0f,
                    inverseInertia.z > 0.0f ? 1.0f / inverseInertia.z : 1.0f);

                sleepLinVelAcc = linearMotionVel;
                sleepAngVelAcc = pxgAlignedQuatRotateInv(body2World.q, angularMotionVel);

                sleepLinVelAcc.x += sleepLinVelAccXYZ_freezeCountW.x;
                sleepLinVelAcc.y += sleepLinVelAccXYZ_freezeCountW.y;
                sleepLinVelAcc.z += sleepLinVelAccXYZ_freezeCountW.z;

                sleepAngVelAcc.x += sleepAngVelAccXYZ_accelScaleW.x;
                sleepAngVelAcc.y += sleepAngVelAccXYZ_accelScaleW.y;
                sleepAngVelAcc.z += sleepAngVelAccXYZ_accelScaleW.z;

                float invMass = invertedMass;
                if (invMass == 0.0f)
                    invMass = 1.0f;

                const float angular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
                const float linear = pxgMagnitudeSquared(sleepLinVelAcc);
                const float normalizedEnergy = 0.5f * (angular + linear);

                // scale threshold by cluster factor (more contacts => higher sleep threshold)
                const float clusterFactor = float(1u + numCountedInteractions);

                const float sleepThreshold = freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.z;

                const float threshold = clusterFactor * sleepThreshold;

                if (normalizedEnergy >= threshold)
                {
                    sleepLinVelAcc = pxgVec3Zero();
                    sleepAngVelAcc = pxgVec3Zero();
                    const float factor = threshold == 0.0f ? 2.0f : min(normalizedEnergy / threshold, 2.0f);
                    const float oldWc = wc;
                    wc = factor * 0.5f * wakeCounterResetTime + dt * (clusterFactor - 1.0f);

                    if (oldWc == 0.0f)
                    {
                        flags |= PXG_RB_eACTIVATE_THIS_FRAME;
                    }

                    alreadyUpdateWC = true;
                }
            }
        }
    }

    if (!alreadyUpdateWC)
        wc = max(wc - dt, 0.0f);

    const bool wakeCounterZero = (wc == 0.0f);

    if (wakeCounterZero)
    {
        flags |= PXG_RB_eDEACTIVATE_THIS_FRAME;
        sleepLinVelAcc = pxgVec3Zero();
        sleepAngVelAcc = pxgVec3Zero();
    }

    bodySim.internalFlags = flags;
    bodySim.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.y = wc;
    bodySim.sleepLinVelAccXYZ_freezeCountW = float4(sleepLinVelAcc.x, sleepLinVelAcc.y, sleepLinVelAcc.z, freezeCount);
    bodySim.sleepAngVelAccXYZ_accelScaleW = float4(sleepAngVelAcc.x, sleepAngVelAcc.y, sleepAngVelAcc.z, accelScale);

    if ((flags & PXG_RB_eRETAIN_ACCELERATION_GPU) == 0u)
    {
        bodySim.externalLinearAcceleration = float4(0.0f, 0.0f, 0.0f, 0.0f);
        bodySim.externalAngularAcceleration = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    sleepData.internalFlags = flags;
    sleepData.wakeCounter = wc;
}

bool pxgSleepCheck(inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, PxgAlignedTransform body2World,
    inout PxgBodySim bodySim, inout PxgSolverBodySleepData sleepData, float4 inverseInertia,
    PxgVec3 linearMotionVel, PxgVec3 angularMotionVel, float invertedMass, float dt, float invDt,
    bool enableStabilization, bool hasStaticTouch, uint numCountedInteractions, uint nodeIndex)
{
    bool freeze = false;
    pxgUpdateWakeCounter(freeze, solverBodyLinVel, solverBodyAngVel, body2World, bodySim, sleepData,
        inverseInertia, linearMotionVel, angularMotionVel, invertedMass, dt, invDt, enableStabilization,
        hasStaticTouch, numCountedInteractions, nodeIndex);

    return freeze;
}

// PGS (non-TGS) integrator.
void pxgIntegrateCore(float4 motionLinVelXYZW, float4 motionAngVelXYZW, float4 inverseInertia,
    inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, inout PxgAlignedTransform body2World,
    PxgSolverBodyData solverBodyData, inout PxgBodySim bodySim, inout PxgSolverBodySleepData sleepData,
    PxgMat33 sqrtInvInertia, float dt, float invDt, bool enableStabilization, bool hasStaticTouch,
    uint numCountedInteractions, uint nodeIndex)
{
    // Integrate linear part
    const float4 initialLinVelXYZ_invMassW = solverBodyData.initialLinVelXYZ_invMassW;
    const float4 initialAngVelXYZ_penBiasClamp = solverBodyData.initialAngVelXYZ_penBiasClamp;
    // ML: solverBodyData.initialLinVelocity store the PxsBodyCore (original) linearVelocity and angularVelocity
    const PxgVec3 initialLinVel = pxgVec3(initialLinVelXYZ_invMassW.x, initialLinVelXYZ_invMassW.y, initialLinVelXYZ_invMassW.z);
    const PxgVec3 initialAngVel = pxgVec3(initialAngVelXYZ_penBiasClamp.x, initialAngVelXYZ_penBiasClamp.y, initialAngVelXYZ_penBiasClamp.z);

    const uint lockFlags = bodySim.lockFlags;

    // update body lin and ang velocity
    PxgVec3 bodyLinearVelocity = pxgVec3(solverBodyLinVel.x, solverBodyLinVel.y, solverBodyLinVel.z);
    PxgVec3 bodyAngVelocity = pxgVec3(solverBodyAngVel.x, solverBodyAngVel.y, solverBodyAngVel.z);

    bodyLinearVelocity = initialLinVel + bodyLinearVelocity;
    bodyAngVelocity = initialAngVel + pxgMat33Transform(sqrtInvInertia, bodyAngVelocity);

    solverBodyLinVel = float4((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : bodyLinearVelocity.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : bodyLinearVelocity.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : bodyLinearVelocity.z, 0.0f);
    solverBodyAngVel = float4((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : bodyAngVelocity.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : bodyAngVelocity.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : bodyAngVelocity.z, 0.0f);

    // we need to perform sleep check here to decide whether we want to update body2World transform for the body
    const PxgVec3 motionLinVel = pxgVec3((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : motionLinVelXYZW.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : motionLinVelXYZW.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : motionLinVelXYZW.z);
    const PxgVec3 motionAngVel = pxgVec3((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : motionAngVelXYZW.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : motionAngVelXYZW.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : motionAngVelXYZW.z);

    const PxgVec3 linearMotionVel = initialLinVel + motionLinVel;
    PxgVec3 angularMotionVel = initialAngVel + pxgMat33Transform(sqrtInvInertia, motionAngVel);

    // Integrate the rotation using closed form quaternion integrator
    float w = pxgMagnitudeSquared(angularMotionVel);
    w = sqrt(w);
    const float maxW = 1e+7f; // Should be about sqrt(PX_MAX_REAL/2) or smaller
    if (w > maxW)
    {
        angularMotionVel = pxgNormalized(angularMotionVel) * maxW;
        w = maxW;
    }

    const bool freeze = pxgSleepCheck(solverBodyLinVel, solverBodyAngVel, body2World, bodySim, sleepData,
        inverseInertia, linearMotionVel, angularMotionVel, initialLinVelXYZ_invMassW.w, dt, invDt,
        enableStabilization, hasStaticTouch, numCountedInteractions, nodeIndex);

    if (!freeze)
    {
        const PxgVec3 delta = linearMotionVel * dt;
        body2World.p.x += delta.x;
        body2World.p.y += delta.y;
        body2World.p.z += delta.z;

        if (w != 0.0f)
        {
            const float v = dt * w * 0.5f;
            float s;
            float q;
            sincos(v, s, q);
            s /= w;

            const PxgVec3 pqr = angularMotionVel * s;
            const PxgAlignedQuat quatVel = pxgAlignedQuat(pqr.x, pqr.y, pqr.z, 0.0f);
            PxgAlignedQuat result = pxgAlignedQuatMultiply(quatVel, body2World.q);

            result = pxgAlignedQuatAdd(result, pxgAlignedQuat(
                body2World.q.q.x * q, body2World.q.q.y * q, body2World.q.q.z * q, body2World.q.q.w * q));

            // ML: solverBodyData store the current transform for PxsBodyCore
            body2World.q = pxgAlignedQuatGetNormalized(result);
        }
    }
}

// TGS integrator.
void pxgIntegrateCoreTGS(float4 motionLinVelXYZW, float4 motionAngVelXYZW, float4 inverseInertia,
    inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, inout PxgAlignedTransform body2World,
    PxgTransform deltaBody2World, PxgSolverBodyData solverBodyData, inout PxgBodySim bodySim,
    inout PxgSolverBodySleepData sleepData, PxgMat33 sqrtInvInertia, float dt, float invDt,
    bool enableStabilization, bool hasStaticTouch, uint numCountedInteractions, uint nodeIndex)
{
    const uint lockFlags = bodySim.lockFlags;

    // KS - TODO - optimize this away
    const float4 initialLinVelXYZ_invMassW = solverBodyData.initialLinVelXYZ_invMassW;

    // update body lin and ang velocity
    PxgVec3 bodyLinearVelocity = pxgVec3(solverBodyLinVel.x, solverBodyLinVel.y, solverBodyLinVel.z);
    PxgVec3 bodyAngVelocity = pxgVec3(solverBodyAngVel.x, solverBodyAngVel.y, solverBodyAngVel.z);
    bodyAngVelocity = pxgMat33Transform(sqrtInvInertia, bodyAngVelocity);

    solverBodyLinVel = float4((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : bodyLinearVelocity.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : bodyLinearVelocity.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : bodyLinearVelocity.z, 0.0f);
    solverBodyAngVel = float4((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : bodyAngVelocity.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : bodyAngVelocity.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : bodyAngVelocity.z, 0.0f);

    // we need to perform sleep check here to decide whether we want to update body2World transform for the body
    const PxgVec3 motionLinVel = pxgVec3((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : motionLinVelXYZW.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : motionLinVelXYZW.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : motionLinVelXYZW.z);
    const PxgVec3 motionAngVel = pxgVec3((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : motionAngVelXYZW.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : motionAngVelXYZW.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : motionAngVelXYZW.z);

    const PxgVec3 linearMotionVel = motionLinVel;
    PxgVec3 angularMotionVel = pxgMat33Transform(sqrtInvInertia, motionAngVel);

    // Integrate the rotation using closed form quaternion integrator
    float w = pxgMagnitudeSquared(angularMotionVel);
    w = sqrt(w);
    const float maxW = 1e+7f; // Should be about sqrt(PX_MAX_REAL/2) or smaller
    if (w > maxW)
    {
        angularMotionVel = pxgNormalized(angularMotionVel) * maxW;
        w = maxW;
    }

    const bool freeze = pxgSleepCheck(solverBodyLinVel, solverBodyAngVel, body2World, bodySim, sleepData,
        inverseInertia, linearMotionVel, angularMotionVel, initialLinVelXYZ_invMassW.w, dt, invDt,
        enableStabilization, hasStaticTouch, numCountedInteractions, nodeIndex);

    if (!freeze)
    {
        body2World.p.x += deltaBody2World.p.x;
        body2World.p.y += deltaBody2World.p.y;
        body2World.p.z += deltaBody2World.p.z;
        PxgQuat q = pxgQuat(body2World.q.q.x, body2World.q.q.y, body2World.q.q.z, body2World.q.q.w);
        q = pxgQuatGetNormalized(deltaBody2World.q * q);

        body2World.q.q.x = q.x;
        body2World.q.q.y = q.y;
        body2World.q.q.z = q.z;
        body2World.q.q.w = q.w;
    }
}

// WGSL variants: PxgSolverBodyData carries a uint64_t PxgNodeIndex, which WGSL
// cannot represent, so the two float4 members it actually reads are passed
// directly.
void pxgIntegrateCoreWgsl(float4 motionLinVelXYZW, float4 motionAngVelXYZW, float4 inverseInertia,
    inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, inout PxgAlignedTransform body2World,
    float4 initialAngVelXYZ_penBiasClamp, float4 initialLinVelXYZ_invMassW,
    inout PxgBodySim bodySim, inout PxgSolverBodySleepData sleepData,
    PxgMat33 sqrtInvInertia, float dt, float invDt, bool enableStabilization, bool hasStaticTouch,
    uint numCountedInteractions, uint nodeIndex)
{
    // Integrate linear part
    // ML: initialLinVelXYZ_invMassW stores the PxsBodyCore (original) linearVelocity and angularVelocity
    const PxgVec3 initialLinVel = pxgVec3(initialLinVelXYZ_invMassW.x, initialLinVelXYZ_invMassW.y, initialLinVelXYZ_invMassW.z);
    const PxgVec3 initialAngVel = pxgVec3(initialAngVelXYZ_penBiasClamp.x, initialAngVelXYZ_penBiasClamp.y, initialAngVelXYZ_penBiasClamp.z);

    const uint lockFlags = bodySim.lockFlags;

    // update body lin and ang velocity
    PxgVec3 bodyLinearVelocity = pxgVec3(solverBodyLinVel.x, solverBodyLinVel.y, solverBodyLinVel.z);
    PxgVec3 bodyAngVelocity = pxgVec3(solverBodyAngVel.x, solverBodyAngVel.y, solverBodyAngVel.z);

    bodyLinearVelocity = initialLinVel + bodyLinearVelocity;
    bodyAngVelocity = initialAngVel + pxgMat33Transform(sqrtInvInertia, bodyAngVelocity);

    solverBodyLinVel = float4((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : bodyLinearVelocity.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : bodyLinearVelocity.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : bodyLinearVelocity.z, 0.0f);
    solverBodyAngVel = float4((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : bodyAngVelocity.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : bodyAngVelocity.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : bodyAngVelocity.z, 0.0f);

    // we need to perform sleep check here to decide whether we want to update body2World transform for the body
    const PxgVec3 motionLinVel = pxgVec3((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : motionLinVelXYZW.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : motionLinVelXYZW.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : motionLinVelXYZW.z);
    const PxgVec3 motionAngVel = pxgVec3((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : motionAngVelXYZW.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : motionAngVelXYZW.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : motionAngVelXYZW.z);

    const PxgVec3 linearMotionVel = initialLinVel + motionLinVel;
    PxgVec3 angularMotionVel = initialAngVel + pxgMat33Transform(sqrtInvInertia, motionAngVel);

    // Integrate the rotation using closed form quaternion integrator
    float w = pxgMagnitudeSquared(angularMotionVel);
    w = sqrt(w);
    const float maxW = 1e+7f; // Should be about sqrt(PX_MAX_REAL/2) or smaller
    if (w > maxW)
    {
        angularMotionVel = pxgNormalized(angularMotionVel) * maxW;
        w = maxW;
    }

    const bool freeze = pxgSleepCheck(solverBodyLinVel, solverBodyAngVel, body2World, bodySim, sleepData,
        inverseInertia, linearMotionVel, angularMotionVel, initialLinVelXYZ_invMassW.w, dt, invDt,
        enableStabilization, hasStaticTouch, numCountedInteractions, nodeIndex);

    if (!freeze)
    {
        const PxgVec3 delta = linearMotionVel * dt;
        body2World.p.x += delta.x;
        body2World.p.y += delta.y;
        body2World.p.z += delta.z;

        if (w != 0.0f)
        {
            const float v = dt * w * 0.5f;
            float s;
            float q;
            sincos(v, s, q);
            s /= w;

            const PxgVec3 pqr = angularMotionVel * s;
            const PxgAlignedQuat quatVel = pxgAlignedQuat(pqr.x, pqr.y, pqr.z, 0.0f);
            PxgAlignedQuat result = pxgAlignedQuatMultiply(quatVel, body2World.q);

            result = pxgAlignedQuatAdd(result, pxgAlignedQuat(
                body2World.q.q.x * q, body2World.q.q.y * q, body2World.q.q.z * q, body2World.q.q.w * q));

            // ML: solverBodyData store the current transform for PxsBodyCore
            body2World.q = pxgAlignedQuatGetNormalized(result);
        }
    }
}

void pxgIntegrateCoreTGSWgsl(float4 motionLinVelXYZW, float4 motionAngVelXYZW, float4 inverseInertia,
    inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, inout PxgAlignedTransform body2World,
    PxgTransform deltaBody2World, float4 initialLinVelXYZ_invMassW,
    inout PxgBodySim bodySim, inout PxgSolverBodySleepData sleepData,
    PxgMat33 sqrtInvInertia, float dt, float invDt, bool enableStabilization, bool hasStaticTouch,
    uint numCountedInteractions, uint nodeIndex)
{
    const uint lockFlags = bodySim.lockFlags;

    // update body lin and ang velocity
    PxgVec3 bodyLinearVelocity = pxgVec3(solverBodyLinVel.x, solverBodyLinVel.y, solverBodyLinVel.z);
    PxgVec3 bodyAngVelocity = pxgVec3(solverBodyAngVel.x, solverBodyAngVel.y, solverBodyAngVel.z);
    bodyAngVelocity = pxgMat33Transform(sqrtInvInertia, bodyAngVelocity);

    solverBodyLinVel = float4((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : bodyLinearVelocity.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : bodyLinearVelocity.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : bodyLinearVelocity.z, 0.0f);
    solverBodyAngVel = float4((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : bodyAngVelocity.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : bodyAngVelocity.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : bodyAngVelocity.z, 0.0f);

    // we need to perform sleep check here to decide whether we want to update body2World transform for the body
    const PxgVec3 motionLinVel = pxgVec3((lockFlags & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : motionLinVelXYZW.x,
        (lockFlags & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : motionLinVelXYZW.y,
        (lockFlags & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : motionLinVelXYZW.z);
    const PxgVec3 motionAngVel = pxgVec3((lockFlags & PXG_LOCK_ANGULAR_X) != 0u ? 0.0f : motionAngVelXYZW.x,
        (lockFlags & PXG_LOCK_ANGULAR_Y) != 0u ? 0.0f : motionAngVelXYZW.y,
        (lockFlags & PXG_LOCK_ANGULAR_Z) != 0u ? 0.0f : motionAngVelXYZW.z);

    const PxgVec3 linearMotionVel = motionLinVel;
    PxgVec3 angularMotionVel = pxgMat33Transform(sqrtInvInertia, motionAngVel);

    // Integrate the rotation using closed form quaternion integrator
    float w = pxgMagnitudeSquared(angularMotionVel);
    w = sqrt(w);
    const float maxW = 1e+7f; // Should be about sqrt(PX_MAX_REAL/2) or smaller
    if (w > maxW)
    {
        angularMotionVel = pxgNormalized(angularMotionVel) * maxW;
        w = maxW;
    }

    const bool freeze = pxgSleepCheck(solverBodyLinVel, solverBodyAngVel, body2World, bodySim, sleepData,
        inverseInertia, linearMotionVel, angularMotionVel, initialLinVelXYZ_invMassW.w, dt, invDt,
        enableStabilization, hasStaticTouch, numCountedInteractions, nodeIndex);

    if (!freeze)
    {
        body2World.p.x += deltaBody2World.p.x;
        body2World.p.y += deltaBody2World.p.y;
        body2World.p.z += deltaBody2World.p.z;
        PxgQuat q = pxgQuat(body2World.q.q.x, body2World.q.q.y, body2World.q.q.z, body2World.q.q.w);
        q = pxgQuatGetNormalized(deltaBody2World.q * q);

        body2World.q.q.x = q.x;
        body2World.q.q.y = q.y;
        body2World.q.q.z = q.z;
        body2World.q.q.w = q.w;
    }
}

// ---------------------------------------------------------------------------
// preIntegration.cuh

void pxgPreIntegration(uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    PxgSolverBodyData* solverBodyDataPool, PxgSolverBodySleepData* solverBodySleepDataPool,
    PxgSolverTxIData* solverTxIDataPool, PxgBodySim* bodySimPool, PxgNodeIndex* islandNodeIndices,
    PxgAlignedTransform* gTransforms, float4* gOutVelocityPool, uint* solverBodyIndices,
    bool skipGravityApplication, uint3 gid, uint3 gtid)
{
    const uint idx = gtid.x + gid.x * PXG_PRE_INTEGRATION_BLOCK_DIM;
    const uint a = idx + offset;

    const uint BodySimSize = PXG_BODY_SIM_SIZE_IN_UINT4;

    const uint warpIndex = gtid.x / 32u;
    const uint threadIndexInWarp = gtid.x & 31u;

    if (a < nbSolverBodies)
    {
        const uint index = pxgNodeIndexId(islandNodeIndices[a]);
        pxgPreIntegrationSharedIslandNodeIndices[warpIndex][threadIndexInWarp] = index;
        solverBodyIndices[index] = a;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint startReadIndex = a - threadIndexInWarp;
    const uint blockStartReadIndex = gid.x * PXG_PRE_INTEGRATION_BLOCK_DIM + offset;
    const uint blockNbToRead = blockStartReadIndex < nbSolverBodies ? min(32u, nbSolverBodies - blockStartReadIndex) : 0u;

    const uint NbToRead = startReadIndex < nbSolverBodies ? min(32u, nbSolverBodies - startReadIndex) : 0u;

    float4 linearVelocityXYZ_inverseMassW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angularVelocityXYZ_maxPenBiasW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sleepAngVelAccXYZ_accelScaleW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 inverseInertiaXYZ_contactReportThresholdW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 linearAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angularAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float maxImpulse = 0.0f;
    PxgAlignedTransform body2World = pxgAlignedTransformTranslation(0.0f, 0.0f, 0.0f);
    PxgMat33 sqrtInvInertia = pxgMat33Zero();
    uint internalFlags = 0u;
    uint16_t lockFlags = 0u;
    uint16_t disableGravity = 0u;
    float offsetSlop = 0.0f;

    for (uint i = 0; i < blockNbToRead; i += 8u)
    {
        if (i < NbToRead)
        {
            const uint TotalUint4ToRead = BodySimSize * min(NbToRead - i, 8u);

            for (uint j = threadIndexInWarp, iter = 0u; j < TotalUint4ToRead; j += 32u, iter++)
            {
                const uint ind = j / BodySimSize;
                const uint nodeIndex = pxgPreIntegrationSharedIslandNodeIndices[warpIndex][ind + i];
                const uint offsetInBodySim = j - (ind * BodySimSize);

                uint4* src = (uint4*)(&bodySimPool[nodeIndex]);
                const uint4 val = src[offsetInBodySim];
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + threadIndexInWarp] = val.x;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 32u + threadIndexInWarp] = val.y;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 64u + threadIndexInWarp] = val.z;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 96u + threadIndexInWarp] = val.w;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 8u) && a < nbSolverBodies)
        {
            const uint readIndex = threadIndexInWarp & 7u;

            linearVelocityXYZ_inverseMassW = pxgReadSwizzledFloat4(warpIndex, readIndex, 0u, BodySimSize);
            angularVelocityXYZ_maxPenBiasW = pxgReadSwizzledFloat4(warpIndex, readIndex, 1u, BodySimSize);
            maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW =
                pxgReadSwizzledFloat4(warpIndex, readIndex, 2u, BodySimSize);
            inverseInertiaXYZ_contactReportThresholdW = pxgReadSwizzledFloat4(warpIndex, readIndex, 3u, BodySimSize);
            sleepAngVelAccXYZ_accelScaleW = pxgReadSwizzledFloat4(warpIndex, readIndex, 5u, BodySimSize);

            const float4 q = pxgReadSwizzledFloat4(warpIndex, readIndex, 7u, BodySimSize);
            const float4 p = pxgReadSwizzledFloat4(warpIndex, readIndex, 8u, BodySimSize);
            body2World.p = float4(p.x, p.y, p.z, 0.0f);
            body2World.q = pxgAlignedQuat(q.x, q.y, q.z, q.w);
            maxImpulse = pxgReadSwizzledWordFloat(warpIndex, readIndex, 10u, 3u, BodySimSize);
            internalFlags = pxgReadSwizzledWord(warpIndex, readIndex, 11u, 1u, BodySimSize);

            const PxgUShort2 tmp = pxgReadSwizzledWordUShort2(warpIndex, readIndex, 11u, 2u, BodySimSize);

            lockFlags = tmp.x;
            disableGravity = tmp.y;
            offsetSlop = pxgReadSwizzledWordFloat(warpIndex, readIndex, 11u, 3u, BodySimSize);

            linearAccel = skipGravityApplication ? float4(0.0f, 0.0f, 0.0f, 0.0f) :
                pxgReadSwizzledFloat4(warpIndex, readIndex, 12u, BodySimSize);
            angularAccel = skipGravityApplication ? float4(0.0f, 0.0f, 0.0f, 0.0f) :
                pxgReadSwizzledFloat4(warpIndex, readIndex, 13u, BodySimSize);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (a < nbSolverBodies)
    {
        pxgBodyCoreComputeUnconstrainedVelocity(
            maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW,
            linearVelocityXYZ_inverseMassW, angularVelocityXYZ_maxPenBiasW, lockFlags,
            uint(disableGravity) | (skipGravityApplication ? 1u : 0u), sleepAngVelAccXYZ_accelScaleW.w,
            gravity, linearAccel, angularAccel, dt);

        // initialize solver bodyData
        const PxgVec3 inverseInertia = pxgVec3(inverseInertiaXYZ_contactReportThresholdW.x,
            inverseInertiaXYZ_contactReportThresholdW.y, inverseInertiaXYZ_contactReportThresholdW.z);
        const PxgVec3 safeSqrtInvInertia = pxgComputeSafeSqrtInertia(inverseInertia);
        const PxgMat33 rotation = pxgMat33FromQuat(pxgQuat(body2World.q.q.x, body2World.q.q.y,
            body2World.q.q.z, body2World.q.q.w));
        pxgTransformInertiaTensorMat33(safeSqrtInvInertia, rotation, sqrtInvInertia);

        gOutVelocityPool[a] = linearVelocityXYZ_inverseMassW;

        // KS - to make this compatible with the rigid body particle system, we store the angular velocity in the
        // gOutVelocityPool in momocity format!
        const PxgVec3 sqrtInertiaV = pxgVec3(
            safeSqrtInvInertia.x == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.x,
            safeSqrtInvInertia.y == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.y,
            safeSqrtInvInertia.z == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.z);

        PxgMat33 sqrtInertia = pxgMat33Zero();
        pxgTransformInertiaTensorMat33(sqrtInertiaV, rotation, sqrtInertia);

        PxgVec3 angVel = pxgVec3(angularVelocityXYZ_maxPenBiasW.x, angularVelocityXYZ_maxPenBiasW.y,
            angularVelocityXYZ_maxPenBiasW.z);

        if ((internalFlags & PXG_RB_eENABLE_GYROSCOPIC_GPU) != 0u)
        {
            const PxgVec3 localInertia = pxgVec3(
                inverseInertia.x == 0.0f ? 0.0f : 1.0f / inverseInertia.x,
                inverseInertia.y == 0.0f ? 0.0f : 1.0f / inverseInertia.y,
                inverseInertia.z == 0.0f ? 0.0f : 1.0f / inverseInertia.z);

            const PxgVec3 localAngVel = pxgAlignedQuatRotateInv(body2World.q, angVel);
            const PxgVec3 origMom = pxgMul(localInertia, localAngVel);
            const PxgVec3 torque = -pxgCross(localAngVel, origMom);
            PxgVec3 newMom = origMom + torque * dt;
            const float denom = pxgMagnitude(newMom);
            const float ratio = denom > 0.0f ? pxgMagnitude(origMom) / denom : 0.0f;
            newMom *= ratio;
            const PxgVec3 newDeltaAngVel = pxgAlignedQuatRotate(body2World.q,
                pxgMul(inverseInertia, newMom) - localAngVel);

            angVel += newDeltaAngVel;
        }

        angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        angularVelocityXYZ_maxPenBiasW.z = angVel.z;

        angVel = pxgMat33Transform(sqrtInertia, angVel);

        gOutVelocityPool[a + nbSolverBodies] = float4(angVel.x, angVel.y, angVel.z,
            angularVelocityXYZ_maxPenBiasW.w);

        // KS - TODO - coalesce theses, probably by writing out 2x float4.
        gTransforms[a] = body2World;
    }

    uint bFlags = 0u;
    uint nodeIndexVal = 0u;
    if (a < nbSolverBodies)
    {
        nodeIndexVal = pxgPreIntegrationSharedIslandNodeIndices[warpIndex][threadIndexInWarp];

        // PT: looks like we initially created the PxsRigidBody enums from PxRigidBodyFlags, and here we do the
        // opposite for some reason. And the gyro flag doesn't seem to be used anywhere.
        if ((internalFlags & PXG_RB_eSPECULATIVE_CCD_GPU) != 0u)
            bFlags |= PXG_PRB_eENABLE_SPECULATIVE_CCD;
        if ((internalFlags & PXG_RB_eENABLE_GYROSCOPIC_GPU) != 0u)
            bFlags |= PXG_PRB_eENABLE_GYROSCOPIC_FORCES;
    }

    for (uint i = 0u; i < blockNbToRead; i += 16u)
    {
        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 16u) && a < nbSolverBodies)
        {
            const uint base = (threadIndexInWarp & 15u) * 24u;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 0u] = asuint(angularVelocityXYZ_maxPenBiasW.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 1u] = asuint(angularVelocityXYZ_maxPenBiasW.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 2u] = asuint(angularVelocityXYZ_maxPenBiasW.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 3u] = asuint(angularVelocityXYZ_maxPenBiasW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 4u] = asuint(linearVelocityXYZ_inverseMassW.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 5u] = asuint(linearVelocityXYZ_inverseMassW.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 6u] = asuint(linearVelocityXYZ_inverseMassW.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 7u] = asuint(linearVelocityXYZ_inverseMassW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 8u] = asuint(body2World.q.q.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 9u] = asuint(body2World.q.q.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 10u] = asuint(body2World.q.q.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 11u] = asuint(body2World.q.q.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 12u] = asuint(body2World.p.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 13u] = asuint(body2World.p.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 14u] = asuint(body2World.p.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 15u] = asuint(body2World.p.w);
            const PxgNodeIndex nIdx = pxgNodeIndexMakeId(nodeIndexVal);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 16u] = uint(nIdx.mInd & 0xFFFFFFFFull);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 17u] = uint(nIdx.mInd >> 32);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 18u] = asuint(inverseInertiaXYZ_contactReportThresholdW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 19u] = asuint(maxImpulse);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 20u] = bFlags;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 21u] = asuint(offsetSlop);
        }

        GroupMemoryBarrierWithGroupSync();

        const uint solverBodyDataSize = 24u; // sizeof(PxgSolverBodyData) / sizeof(uint)
        const uint remain = NbToRead > i ? min(NbToRead - i, 16u) : 0u;
        uint TotalUintToWrite = solverBodyDataSize * remain;
        uint* dst = (uint*)(&solverBodyDataPool[startReadIndex + i]);
        for (uint j = threadIndexInWarp; j < TotalUintToWrite; j += 32u)
            dst[j] = pxgPreIntegrationSharedBufferSpace[warpIndex][j];

        GroupMemoryBarrierWithGroupSync();

        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 16u) && a < nbSolverBodies)
        {
            const uint base = (threadIndexInWarp & 15u) * 16u;
            const PxgTransform idTx = pxgTransformIdentity();
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 0u] = asuint(idTx.q.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 1u] = asuint(idTx.q.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 2u] = asuint(idTx.q.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 3u] = asuint(idTx.q.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 4u] = asuint(idTx.p.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 5u] = asuint(idTx.p.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 6u] = asuint(idTx.p.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 7u] = asuint(sqrtInvInertia.column0.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 8u] = asuint(sqrtInvInertia.column0.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 9u] = asuint(sqrtInvInertia.column0.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 10u] = asuint(sqrtInvInertia.column1.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 11u] = asuint(sqrtInvInertia.column1.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 12u] = asuint(sqrtInvInertia.column1.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 13u] = asuint(sqrtInvInertia.column2.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 14u] = asuint(sqrtInvInertia.column2.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 15u] = asuint(sqrtInvInertia.column2.z);
        }

        GroupMemoryBarrierWithGroupSync();

        const uint txISize = 16u; // sizeof(PxgSolverTxIData) / sizeof(uint)
        TotalUintToWrite = txISize * remain;
        dst = (uint*)(&solverTxIDataPool[startReadIndex + i]);
        for (uint j = threadIndexInWarp; j < TotalUintToWrite; j += 32u)
            dst[j] = pxgPreIntegrationSharedBufferSpace[warpIndex][j];

        GroupMemoryBarrierWithGroupSync();
    }
}

#if PXG_WGSL
void pxgPreIntegrationWgsl(uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    uint solverBodyDataPool, uint solverBodySleepDataPool,
    uint solverTxIDataPool, uint bodySimPool, uint islandNodeIndices,
    uint gTransforms, uint gOutVelocityPool, uint solverBodyIndices,
    bool skipGravityApplication, uint3 gid, uint3 gtid)
{
    const uint idx = gtid.x + gid.x * PXG_PRE_INTEGRATION_BLOCK_DIM;
    const uint a = idx + offset;

    const uint BodySimSize = PXG_BODY_SIM_SIZE_IN_UINT4;

    const uint warpIndex = gtid.x / 32u;
    const uint threadIndexInWarp = gtid.x & 31u;

    if (a < nbSolverBodies)
    {
        const uint index = pxgArenaU(islandNodeIndices + a * 8u);
        pxgPreIntegrationSharedIslandNodeIndices[warpIndex][threadIndexInWarp] = index;
        pxgArenaSetU(solverBodyIndices + index * 4u, a);
    }

    GroupMemoryBarrierWithGroupSync();

    const uint startReadIndex = a - threadIndexInWarp;
    const uint blockStartReadIndex = gid.x * PXG_PRE_INTEGRATION_BLOCK_DIM + offset;
    const uint blockNbToRead = blockStartReadIndex < nbSolverBodies ? min(32u, nbSolverBodies - blockStartReadIndex) : 0u;

    const uint NbToRead = startReadIndex < nbSolverBodies ? min(32u, nbSolverBodies - startReadIndex) : 0u;

    float4 linearVelocityXYZ_inverseMassW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angularVelocityXYZ_maxPenBiasW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sleepAngVelAccXYZ_accelScaleW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 inverseInertiaXYZ_contactReportThresholdW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 linearAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angularAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float maxImpulse = 0.0f;
    PxgAlignedTransform body2World = pxgAlignedTransformTranslation(0.0f, 0.0f, 0.0f);
    PxgMat33 sqrtInvInertia = pxgMat33Zero();
    uint internalFlags = 0u;
    uint lockFlags = 0u;
    uint disableGravity = 0u;
    float offsetSlop = 0.0f;

    for (uint i = 0; i < blockNbToRead; i += 8u)
    {
        if (i < NbToRead)
        {
            const uint TotalUint4ToRead = BodySimSize * min(NbToRead - i, 8u);

            for (uint j = threadIndexInWarp, iter = 0u; j < TotalUint4ToRead; j += 32u, iter++)
            {
                const uint ind = j / BodySimSize;
                const uint nodeIndex = pxgPreIntegrationSharedIslandNodeIndices[warpIndex][ind + i];
                const uint offsetInBodySim = j - (ind * BodySimSize);

                const uint4 val = pxgArenaLdUint4(bodySimPool + nodeIndex * 224u + offsetInBodySim * 16u);
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + threadIndexInWarp] = val.x;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 32u + threadIndexInWarp] = val.y;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 64u + threadIndexInWarp] = val.z;
                pxgPreIntegrationSharedBufferSpace[warpIndex][iter * 128u + 96u + threadIndexInWarp] = val.w;
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 8u) && a < nbSolverBodies)
        {
            const uint readIndex = threadIndexInWarp & 7u;

            linearVelocityXYZ_inverseMassW = pxgReadSwizzledFloat4(warpIndex, readIndex, 0u, BodySimSize);
            angularVelocityXYZ_maxPenBiasW = pxgReadSwizzledFloat4(warpIndex, readIndex, 1u, BodySimSize);
            maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW =
                pxgReadSwizzledFloat4(warpIndex, readIndex, 2u, BodySimSize);
            inverseInertiaXYZ_contactReportThresholdW = pxgReadSwizzledFloat4(warpIndex, readIndex, 3u, BodySimSize);
            sleepAngVelAccXYZ_accelScaleW = pxgReadSwizzledFloat4(warpIndex, readIndex, 5u, BodySimSize);

            const float4 q = pxgReadSwizzledFloat4(warpIndex, readIndex, 7u, BodySimSize);
            const float4 p = pxgReadSwizzledFloat4(warpIndex, readIndex, 8u, BodySimSize);
            body2World.p = float4(p.x, p.y, p.z, 0.0f);
            body2World.q = pxgAlignedQuat(q.x, q.y, q.z, q.w);
            maxImpulse = pxgReadSwizzledWordFloat(warpIndex, readIndex, 10u, 3u, BodySimSize);
            internalFlags = pxgReadSwizzledWord(warpIndex, readIndex, 11u, 1u, BodySimSize);

            const PxgUShort2 tmp = pxgReadSwizzledWordUShort2(warpIndex, readIndex, 11u, 2u, BodySimSize);

            lockFlags = uint(tmp.x);
            disableGravity = uint(tmp.y);
            offsetSlop = pxgReadSwizzledWordFloat(warpIndex, readIndex, 11u, 3u, BodySimSize);

            linearAccel = skipGravityApplication ? float4(0.0f, 0.0f, 0.0f, 0.0f) :
                pxgReadSwizzledFloat4(warpIndex, readIndex, 12u, BodySimSize);
            angularAccel = skipGravityApplication ? float4(0.0f, 0.0f, 0.0f, 0.0f) :
                pxgReadSwizzledFloat4(warpIndex, readIndex, 13u, BodySimSize);
        }

        GroupMemoryBarrierWithGroupSync();
    }

    if (a < nbSolverBodies)
    {
        pxgBodyCoreComputeUnconstrainedVelocity(
            maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW,
            linearVelocityXYZ_inverseMassW, angularVelocityXYZ_maxPenBiasW, lockFlags,
            disableGravity | (skipGravityApplication ? 1u : 0u), sleepAngVelAccXYZ_accelScaleW.w,
            gravity, linearAccel, angularAccel, dt);

        // initialize solver bodyData
        const PxgVec3 inverseInertia = pxgVec3(inverseInertiaXYZ_contactReportThresholdW.x,
            inverseInertiaXYZ_contactReportThresholdW.y, inverseInertiaXYZ_contactReportThresholdW.z);
        const PxgVec3 safeSqrtInvInertia = pxgComputeSafeSqrtInertia(inverseInertia);
        const PxgMat33 rotation = pxgMat33FromQuat(pxgQuat(body2World.q.q.x, body2World.q.q.y,
            body2World.q.q.z, body2World.q.q.w));
        pxgTransformInertiaTensorMat33(safeSqrtInvInertia, rotation, sqrtInvInertia);

        pxgArenaStFloat4(gOutVelocityPool + a * 16u, linearVelocityXYZ_inverseMassW);

        // KS - to make this compatible with the rigid body particle system, we store the angular velocity in the
        // gOutVelocityPool in momocity format!
        const PxgVec3 sqrtInertiaV = pxgVec3(
            safeSqrtInvInertia.x == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.x,
            safeSqrtInvInertia.y == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.y,
            safeSqrtInvInertia.z == 0.0f ? 0.0f : 1.0f / safeSqrtInvInertia.z);

        PxgMat33 sqrtInertia = pxgMat33Zero();
        pxgTransformInertiaTensorMat33(sqrtInertiaV, rotation, sqrtInertia);

        PxgVec3 angVel = pxgVec3(angularVelocityXYZ_maxPenBiasW.x, angularVelocityXYZ_maxPenBiasW.y,
            angularVelocityXYZ_maxPenBiasW.z);

        if ((internalFlags & PXG_RB_eENABLE_GYROSCOPIC_GPU) != 0u)
        {
            const PxgVec3 localInertia = pxgVec3(
                inverseInertia.x == 0.0f ? 0.0f : 1.0f / inverseInertia.x,
                inverseInertia.y == 0.0f ? 0.0f : 1.0f / inverseInertia.y,
                inverseInertia.z == 0.0f ? 0.0f : 1.0f / inverseInertia.z);

            const PxgVec3 localAngVel = pxgAlignedQuatRotateInv(body2World.q, angVel);
            const PxgVec3 origMom = pxgMul(localInertia, localAngVel);
            const PxgVec3 torque = -pxgCross(localAngVel, origMom);
            PxgVec3 newMom = origMom + torque * dt;
            const float denom = pxgMagnitude(newMom);
            const float ratio = denom > 0.0f ? pxgMagnitude(origMom) / denom : 0.0f;
            newMom *= ratio;
            const PxgVec3 newDeltaAngVel = pxgAlignedQuatRotate(body2World.q,
                pxgMul(inverseInertia, newMom) - localAngVel);

            angVel += newDeltaAngVel;
        }

        angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        angularVelocityXYZ_maxPenBiasW.z = angVel.z;

        angVel = pxgMat33Transform(sqrtInertia, angVel);

        pxgArenaStFloat4(gOutVelocityPool + (a + nbSolverBodies) * 16u,
            float4(angVel.x, angVel.y, angVel.z, angularVelocityXYZ_maxPenBiasW.w));

        // KS - TODO - coalesce theses, probably by writing out 2x float4.
        pxgArenaStAlignedTransform(gTransforms + a * 32u, body2World);
    }

    uint bFlags = 0u;
    uint nodeIndexVal = 0u;
    if (a < nbSolverBodies)
    {
        nodeIndexVal = pxgPreIntegrationSharedIslandNodeIndices[warpIndex][threadIndexInWarp];

        // PT: looks like we initially created the PxsRigidBody enums from PxRigidBodyFlags, and here we do the
        // opposite for some reason. And the gyro flag doesn't seem to be used anywhere.
        if ((internalFlags & PXG_RB_eSPECULATIVE_CCD_GPU) != 0u)
            bFlags |= PXG_PRB_eENABLE_SPECULATIVE_CCD;
        if ((internalFlags & PXG_RB_eENABLE_GYROSCOPIC_GPU) != 0u)
            bFlags |= PXG_PRB_eENABLE_GYROSCOPIC_FORCES;
    }

    for (uint i = 0u; i < blockNbToRead; i += 16u)
    {
        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 16u) && a < nbSolverBodies)
        {
            const uint base = (threadIndexInWarp & 15u) * 24u;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 0u] = asuint(angularVelocityXYZ_maxPenBiasW.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 1u] = asuint(angularVelocityXYZ_maxPenBiasW.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 2u] = asuint(angularVelocityXYZ_maxPenBiasW.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 3u] = asuint(angularVelocityXYZ_maxPenBiasW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 4u] = asuint(linearVelocityXYZ_inverseMassW.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 5u] = asuint(linearVelocityXYZ_inverseMassW.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 6u] = asuint(linearVelocityXYZ_inverseMassW.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 7u] = asuint(linearVelocityXYZ_inverseMassW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 8u] = asuint(body2World.q.q.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 9u] = asuint(body2World.q.q.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 10u] = asuint(body2World.q.q.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 11u] = asuint(body2World.q.q.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 12u] = asuint(body2World.p.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 13u] = asuint(body2World.p.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 14u] = asuint(body2World.p.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 15u] = asuint(body2World.p.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 16u] = nodeIndexVal;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 17u] = 0u;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 18u] = asuint(inverseInertiaXYZ_contactReportThresholdW.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 19u] = asuint(maxImpulse);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 20u] = bFlags;
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 21u] = asuint(offsetSlop);
        }

        GroupMemoryBarrierWithGroupSync();

        const uint solverBodyDataSize = 24u; // sizeof(PxgSolverBodyData) / sizeof(uint)
        const uint remain = NbToRead > i ? min(NbToRead - i, 16u) : 0u;
        uint TotalUintToWrite = solverBodyDataSize * remain;
        const uint dstBase = solverBodyDataPool + (startReadIndex + i) * 96u;
        for (uint j = threadIndexInWarp; j < TotalUintToWrite; j += 32u)
            pxgArenaSetU(dstBase + j * 4u, pxgPreIntegrationSharedBufferSpace[warpIndex][j]);

        GroupMemoryBarrierWithGroupSync();

        if (threadIndexInWarp >= i && threadIndexInWarp < (i + 16u) && a < nbSolverBodies)
        {
            const uint base = (threadIndexInWarp & 15u) * 16u;
            const PxgTransform idTx = pxgTransformIdentity();
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 0u] = asuint(idTx.q.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 1u] = asuint(idTx.q.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 2u] = asuint(idTx.q.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 3u] = asuint(idTx.q.w);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 4u] = asuint(idTx.p.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 5u] = asuint(idTx.p.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 6u] = asuint(idTx.p.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 7u] = asuint(sqrtInvInertia.column0.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 8u] = asuint(sqrtInvInertia.column0.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 9u] = asuint(sqrtInvInertia.column0.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 10u] = asuint(sqrtInvInertia.column1.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 11u] = asuint(sqrtInvInertia.column1.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 12u] = asuint(sqrtInvInertia.column1.z);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 13u] = asuint(sqrtInvInertia.column2.x);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 14u] = asuint(sqrtInvInertia.column2.y);
            pxgPreIntegrationSharedBufferSpace[warpIndex][base + 15u] = asuint(sqrtInvInertia.column2.z);
        }

        GroupMemoryBarrierWithGroupSync();

        const uint txISize = 16u; // sizeof(PxgSolverTxIData) / sizeof(uint)
        TotalUintToWrite = txISize * remain;
        const uint txDstBase = solverTxIDataPool + (startReadIndex + i) * 64u;
        for (uint j = threadIndexInWarp; j < TotalUintToWrite; j += 32u)
            pxgArenaSetU(txDstBase + j * 4u, pxgPreIntegrationSharedBufferSpace[warpIndex][j]);

        GroupMemoryBarrierWithGroupSync();
    }
}
#endif

// ---------------------------------------------------------------------------
// Entry points

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void integrateCoreParallelLaunch(
    uint offset, uint solverCoreDesc,
    uint sharedDesc, uint islandIds, uint islandStaticTouchCounts,
    uint numCountedInteractions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);

    const uint idx = gtid.x + gid.x * 128u;
    const uint motionVelocityArray = c.motionVelocityArray;
    const uint numSolverBodies = c.numSolverBodies;
    const uint solverBodyVelocity = s.iterativeData.solverBodyVelPool;

    const uint txIData = c.solverBodyTxIDataPool;

    const uint outSolverVelocity = c.outSolverVelocity;
    const uint outBody2World = c.outBody2World;

    const uint a = idx + offset;
    if (a < numSolverBodies)
    {
        const uint solverBodyData = c.solverBodyDataPool + a * 96u;

        const uint nodeIndex = pxgArenaU(solverBodyData + 64u);

        const uint bodySimAddr = c.mBodySimBufferDeviceData + nodeIndex * 224u;
        PxgBodySim bodySim = pxgArenaLdBodySim(bodySimAddr);

        // KS - TODO - access all data via shared memory
        // PT: TODO: TGS version uses a copy here, what's better?
        const PxgMat33 sqrtInvInertia = pxgArenaLdSolverTxIData(txIData + a * 64u).sqrtInvInertia;

        PxgAlignedTransform body2World = pxgArenaLdAlignedTransform(bodySimAddr + 112u); // PT: TODO: TGS version uses outBody2World[a] here, why?
        const float4 inverseInertia = bodySim.inverseInertiaXYZ_contactReportThresholdW;

        const uint index = c.accumulatedBodyDeltaVOffset + a;

        // PT: TODO: TGS version uses tmp v0/v1 values here, why?
        float4 linVel = pxgArenaLdFloat4(solverBodyVelocity + index * 16u);
        float4 angVel = pxgArenaLdFloat4(solverBodyVelocity + (index + numSolverBodies) * 16u);

        const uint staticTouchCount = pxgArenaU(islandStaticTouchCounts + pxgArenaU(islandIds + nodeIndex * 4u) * 4u);

        PxgSolverBodySleepData sleepData = pxgArenaLdSolverBodySleepData(c.solverBodySleepDataPool + a * 8u);

        pxgIntegrateCoreWgsl(pxgArenaLdFloat4(motionVelocityArray + a * 16u),
            pxgArenaLdFloat4(motionVelocityArray + (a + numSolverBodies) * 16u),
            inverseInertia, linVel, angVel, body2World,
            pxgArenaLdFloat4(solverBodyData + 0u), pxgArenaLdFloat4(solverBodyData + 16u),
            bodySim, sleepData, sqrtInvInertia,
            s.base.dt, s.base.invDtF32, c.enableStabilization != 0u,
            staticTouchCount != 0u, pxgArenaU(numCountedInteractions + nodeIndex * 4u), nodeIndex);

        // PT: TODO: why do we write out the vels & pose to 2 different buffers?
        pxgArenaStFloat4(outSolverVelocity + a * 16u, linVel);
        pxgArenaStFloat4(outSolverVelocity + (a + numSolverBodies) * 16u, angVel);
        pxgArenaStAlignedTransform(outBody2World + a * 32u, body2World);

        // PT: for acceleration getters (eENABLE_BODY_ACCELERATIONS)
        const uint prevVelocities = c.mBodySimPrevVelocitiesBufferDeviceData;
        if (prevVelocities != 0u)
        {
            pxgArenaStFloat4(prevVelocities + nodeIndex * 32u, bodySim.linearVelocityXYZ_inverseMassW);
            pxgArenaStFloat4(prevVelocities + nodeIndex * 32u + 16u, bodySim.angularVelocityXYZ_maxPenBiasW);
        }

        // write back linear velocity, angular velocity to pxgbodysim
        bodySim.linearVelocityXYZ_inverseMassW.x = linVel.x;
        bodySim.linearVelocityXYZ_inverseMassW.y = linVel.y;
        bodySim.linearVelocityXYZ_inverseMassW.z = linVel.z;
        bodySim.angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        bodySim.angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        bodySim.angularVelocityXYZ_maxPenBiasW.z = angVel.z;
        bodySim.body2World = body2World;

        pxgArenaStBodySim(bodySimAddr, bodySim);

        pxgArenaStSolverBodySleepData(c.solverBodySleepDataPool + a * 8u, sleepData);
    }
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void integrateCoreParallelLaunch(uint offset, PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescPGS* sharedDesc, uint* islandIds, uint* islandStaticTouchCounts,
    uint* numCountedInteractions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gtid.x + gid.x * 128u;
    float4* motionVelocityArray = solverCoreDesc->motionVelocityArray;
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    float4* solverBodyVelocity = sharedDesc->iterativeData.solverBodyVelPool;

    PxgSolverTxIData* txIData = solverCoreDesc->solverBodyTxIDataPool;

    float4* outSolverVelocity = solverCoreDesc->outSolverVelocity;
    PxgAlignedTransform* outBody2World = solverCoreDesc->outBody2World;

    const uint a = idx + offset;
    if (a < numSolverBodies)
    {
        const PxgSolverBodyData data = solverCoreDesc->solverBodyDataPool[a];

        const uint nodeIndex = pxgNodeIndexId(data.islandNodeIndex);

        PxgBodySim bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];

        // KS - TODO - access all data via shared memory
        // PT: TODO: TGS version uses a copy here, what's better?
        const PxgMat33 sqrtInvInertia = txIData[a].sqrtInvInertia;

        PxgAlignedTransform body2World = bodySim.body2World; // PT: TODO: TGS version uses outBody2World[a] here, why?
        const float4 inverseInertia = bodySim.inverseInertiaXYZ_contactReportThresholdW;

        const uint index = solverCoreDesc->accumulatedBodyDeltaVOffset + a;

        // PT: TODO: TGS version uses tmp v0/v1 values here, why?
        float4 linVel = solverBodyVelocity[index];
        float4 angVel = solverBodyVelocity[index + numSolverBodies];

        const uint staticTouchCount = islandStaticTouchCounts[islandIds[nodeIndex]];

        PxgSolverBodySleepData sleepData = solverCoreDesc->solverBodySleepDataPool[a];

        pxgIntegrateCore(motionVelocityArray[a], motionVelocityArray[a + numSolverBodies],
            inverseInertia, linVel, angVel, body2World, data, bodySim, sleepData, sqrtInvInertia,
            sharedDesc->dt, sharedDesc->invDtF32, solverCoreDesc->enableStabilization != 0u,
            staticTouchCount != 0u, numCountedInteractions[nodeIndex], nodeIndex);

        // PT: TODO: why do we write out the vels & pose to 2 different buffers?
        outSolverVelocity[a] = linVel;
        outSolverVelocity[a + numSolverBodies] = angVel;
        outBody2World[a] = body2World;

        // PT: for acceleration getters (eENABLE_BODY_ACCELERATIONS)
        PxgBodySimVelocities* prevVelocities = solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData;
        if (prevVelocities != (PxgBodySimVelocities*)0)
        {
            prevVelocities[nodeIndex].linearVelocity = bodySim.linearVelocityXYZ_inverseMassW;
            prevVelocities[nodeIndex].angularVelocity = bodySim.angularVelocityXYZ_maxPenBiasW;
        }

        // write back linear velocity, angular velocity to pxgbodysim
        bodySim.linearVelocityXYZ_inverseMassW.x = linVel.x;
        bodySim.linearVelocityXYZ_inverseMassW.y = linVel.y;
        bodySim.linearVelocityXYZ_inverseMassW.z = linVel.z;
        bodySim.angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        bodySim.angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        bodySim.angularVelocityXYZ_maxPenBiasW.z = angVel.z;
        bodySim.body2World = body2World;

        solverCoreDesc->mBodySimBufferDeviceData[nodeIndex] = bodySim;

        solverCoreDesc->solverBodySleepDataPool[a] = sleepData;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void integrateCoreParallelLaunchTGS(
    uint offset, uint solverCoreDesc,
    uint sharedDesc, uint islandIds, uint islandStaticTouchCounts,
    uint numCountedInteractions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);

    const uint idx = gtid.x + gid.x * 128u;
    const uint motionVelocityArray = c.motionVelocityArray;
    const uint numSolverBodies = c.numSolverBodies;
    const uint solverBodyVelocity = s.iterativeData.solverBodyVelPool;

    const uint txIDatas = c.solverBodyTxIDataPool;

    const uint outSolverVelocity = c.outSolverVelocity;
    const uint outBody2World = c.outBody2World;

    const uint a = idx + offset;
    if (a < numSolverBodies)
    {
        const uint solverBodyData = c.solverBodyDataPool + a * 96u;

        const uint nodeIndex = pxgArenaU(solverBodyData + 64u);

        const uint bodySimAddr = c.mBodySimBufferDeviceData + nodeIndex * 224u;
        PxgBodySim bodySim = pxgArenaLdBodySim(bodySimAddr);

        // PT: TODO: PGS version uses a reference here, what's better?
        const PxgSolverTxIData txIData = pxgArenaLdSolverTxIData(txIDatas + a * 64u);
        const PxgMat33 sqrtInvInertia = txIData.sqrtInvInertia;
        const PxgTransform deltaTransform = txIData.deltaBody2World;

        PxgAlignedTransform body2World = pxgArenaLdAlignedTransform(outBody2World + a * 32u); // PT: TODO: PGS version uses bodySim.body2World here, why?

        const float4 inverseInertia = bodySim.inverseInertiaXYZ_contactReportThresholdW;

        const float4 motionLinVel = pxgArenaLdFloat4(motionVelocityArray + a * 16u);
        const float4 motionAngVel = pxgArenaLdFloat4(motionVelocityArray + (a + numSolverBodies) * 16u);

        const uint readIndex = c.accumulatedBodyDeltaVOffset + a;

        const float4 v0 = pxgArenaLdFloat4(solverBodyVelocity + readIndex * 16u);
        const float4 v1 = pxgArenaLdFloat4(solverBodyVelocity + (readIndex + numSolverBodies) * 16u);

        // PT: TODO: PGS version doesn't use tmp v0/v1 values here, why?
        float4 linVel = float4(v0.x, v0.y, v0.z, 0.0f);
        float4 angVel = float4(v0.w, v1.x, v1.y, 0.0f);

        const uint staticTouchCount = pxgArenaU(islandStaticTouchCounts + pxgArenaU(islandIds + nodeIndex * 4u) * 4u);

        // this array need to be copied back to CPU
        PxgSolverBodySleepData sleepData = pxgArenaLdSolverBodySleepData(c.solverBodySleepDataPool + a * 8u);

        pxgIntegrateCoreTGSWgsl(motionLinVel, motionAngVel, inverseInertia, linVel, angVel, body2World,
            deltaTransform, pxgArenaLdFloat4(solverBodyData + 16u), bodySim, sleepData, sqrtInvInertia,
            s.base.dt, s.base.invDtF32, c.enableStabilization != 0u, staticTouchCount != 0u,
            pxgArenaU(numCountedInteractions + nodeIndex * 4u), nodeIndex);

        // PT: TODO: why do we write out the vels & pose to 2 different buffers?
        pxgArenaStFloat4(outSolverVelocity + a * 16u, linVel);
        pxgArenaStFloat4(outSolverVelocity + (a + numSolverBodies) * 16u, angVel);
        pxgArenaStAlignedTransform(outBody2World + a * 32u, body2World);

        // PT: for acceleration getters (eENABLE_BODY_ACCELERATIONS)
        const uint prevVelocities = c.mBodySimPrevVelocitiesBufferDeviceData;
        if (prevVelocities != 0u)
        {
            pxgArenaStFloat4(prevVelocities + nodeIndex * 32u, bodySim.linearVelocityXYZ_inverseMassW);
            pxgArenaStFloat4(prevVelocities + nodeIndex * 32u + 16u, bodySim.angularVelocityXYZ_maxPenBiasW);
        }

        // write back linear velocity, angular velocity to pxgbodysim
        bodySim.linearVelocityXYZ_inverseMassW.x = linVel.x;
        bodySim.linearVelocityXYZ_inverseMassW.y = linVel.y;
        bodySim.linearVelocityXYZ_inverseMassW.z = linVel.z;
        bodySim.angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        bodySim.angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        bodySim.angularVelocityXYZ_maxPenBiasW.z = angVel.z;
        bodySim.body2World = body2World;

        pxgArenaStBodySim(bodySimAddr, bodySim);

        pxgArenaStSolverBodySleepData(c.solverBodySleepDataPool + a * 8u, sleepData);
    }
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void integrateCoreParallelLaunchTGS(uint offset, PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescTGS* sharedDesc, uint* islandIds, uint* islandStaticTouchCounts,
    uint* numCountedInteractions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gtid.x + gid.x * 128u;
    float4* motionVelocityArray = solverCoreDesc->motionVelocityArray;
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    float4* solverBodyVelocity = sharedDesc->iterativeData.solverBodyVelPool;

    PxgSolverTxIData* txIDatas = solverCoreDesc->solverBodyTxIDataPool;

    float4* outSolverVelocity = solverCoreDesc->outSolverVelocity;
    PxgAlignedTransform* outBody2World = solverCoreDesc->outBody2World;

    const uint a = idx + offset;
    if (a < numSolverBodies)
    {
        const PxgSolverBodyData data = solverCoreDesc->solverBodyDataPool[a];

        const uint nodeIndex = pxgNodeIndexId(data.islandNodeIndex);

        PxgBodySim bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];

        // PT: TODO: PGS version uses a reference here, what's better?
        const PxgMat33 sqrtInvInertia = txIDatas[a].sqrtInvInertia;
        const PxgTransform deltaTransform = txIDatas[a].deltaBody2World;

        PxgAlignedTransform body2World = outBody2World[a]; // PT: TODO: PGS version uses bodySim.body2World here, why?

        const float4 inverseInertia = bodySim.inverseInertiaXYZ_contactReportThresholdW;

        const float4 motionLinVel = motionVelocityArray[a];
        const float4 motionAngVel = motionVelocityArray[a + numSolverBodies];

        const uint readIndex = solverCoreDesc->accumulatedBodyDeltaVOffset + a;

        const float4 v0 = solverBodyVelocity[readIndex];
        const float4 v1 = solverBodyVelocity[readIndex + numSolverBodies];

        // PT: TODO: PGS version doesn't use tmp v0/v1 values here, why?
        float4 linVel = float4(v0.x, v0.y, v0.z, 0.0f);
        float4 angVel = float4(v0.w, v1.x, v1.y, 0.0f);

        const uint staticTouchCount = islandStaticTouchCounts[islandIds[nodeIndex]];

        // this array need to be copied back to CPU
        PxgSolverBodySleepData sleepData = solverCoreDesc->solverBodySleepDataPool[a];

        pxgIntegrateCoreTGS(motionLinVel, motionAngVel, inverseInertia, linVel, angVel, body2World,
            deltaTransform, data, bodySim, sleepData, sqrtInvInertia, sharedDesc->dt, sharedDesc->invDtF32,
            solverCoreDesc->enableStabilization != 0u, staticTouchCount != 0u, numCountedInteractions[nodeIndex],
            nodeIndex);

        // PT: TODO: why do we write out the vels & pose to 2 different buffers?
        outSolverVelocity[a] = linVel;
        outSolverVelocity[a + numSolverBodies] = angVel;
        outBody2World[a] = body2World;

        // PT: for acceleration getters (eENABLE_BODY_ACCELERATIONS)
        PxgBodySimVelocities* prevVelocities = solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData;
        if (prevVelocities != (PxgBodySimVelocities*)0)
        {
            prevVelocities[nodeIndex].linearVelocity = bodySim.linearVelocityXYZ_inverseMassW;
            prevVelocities[nodeIndex].angularVelocity = bodySim.angularVelocityXYZ_maxPenBiasW;
        }

        // write back linear velocity, angular velocity to pxgbodysim
        bodySim.linearVelocityXYZ_inverseMassW.x = linVel.x;
        bodySim.linearVelocityXYZ_inverseMassW.y = linVel.y;
        bodySim.linearVelocityXYZ_inverseMassW.z = linVel.z;
        bodySim.angularVelocityXYZ_maxPenBiasW.x = angVel.x;
        bodySim.angularVelocityXYZ_maxPenBiasW.y = angVel.y;
        bodySim.angularVelocityXYZ_maxPenBiasW.z = angVel.z;
        bodySim.body2World = body2World;

        solverCoreDesc->mBodySimBufferDeviceData[nodeIndex] = bodySim;
        solverCoreDesc->solverBodySleepDataPool[a] = sleepData;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void preIntegrationLaunch(
    uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    uint solverBodyDataPool, uint solverBodySleepDataPool,
    uint solverTxIDataPool, uint bodySimPool, uint islandNodeIndices,
    uint gTransforms, uint gOutVelocityPool, uint solverBodyIndices,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgPreIntegrationWgsl(offset, nbSolverBodies, dt, gravity, solverBodyDataPool, solverBodySleepDataPool,
        solverTxIDataPool, bodySimPool, islandNodeIndices, gTransforms, gOutVelocityPool, solverBodyIndices,
        false, gid, gtid);
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void preIntegrationLaunch(uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    PxgSolverBodyData* solverBodyDataPool, PxgSolverBodySleepData* solverBodySleepDataPool,
    PxgSolverTxIData* solverTxIDataPool, PxgBodySim* bodySimPool, PxgNodeIndex* islandNodeIndices,
    PxgAlignedTransform* gTransforms, float4* gOutVelocityPool, uint* solverBodyIndices,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgPreIntegration(offset, nbSolverBodies, dt, gravity, solverBodyDataPool, solverBodySleepDataPool,
        solverTxIDataPool, bodySimPool, islandNodeIndices, gTransforms, gOutVelocityPool, solverBodyIndices,
        false, gid, gtid);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void preIntegrationLaunchTGS(
    uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    uint solverBodyDataPool, uint solverBodySleepDataPool,
    uint solverTxIDataPool, uint bodySimPool, uint islandNodeIndices,
    uint gTransforms, uint gOutVelocityPool, uint solverBodyIndices,
    uint skipGravityApplication, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgPreIntegrationWgsl(offset, nbSolverBodies, dt, gravity, solverBodyDataPool, solverBodySleepDataPool,
        solverTxIDataPool, bodySimPool, islandNodeIndices, gTransforms, gOutVelocityPool, solverBodyIndices,
        skipGravityApplication != 0u, gid, gtid);
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void preIntegrationLaunchTGS(uint offset, uint nbSolverBodies, float dt, PxgVec3 gravity,
    PxgSolverBodyData* solverBodyDataPool, PxgSolverBodySleepData* solverBodySleepDataPool,
    PxgSolverTxIData* solverTxIDataPool, PxgBodySim* bodySimPool, PxgNodeIndex* islandNodeIndices,
    PxgAlignedTransform* gTransforms, float4* gOutVelocityPool, uint* solverBodyIndices,
    bool skipGravityApplication, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    pxgPreIntegration(offset, nbSolverBodies, dt, gravity, solverBodyDataPool, solverBodySleepDataPool,
        solverTxIDataPool, bodySimPool, islandNodeIndices, gTransforms, gOutVelocityPool, solverBodyIndices,
        skipGravityApplication, gid, gtid);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(128, 1, 1)]
void initStaticKinematics(uint nbStaticKinematics, uint nbSolverBodies, uint solverBodyDataPool,
    uint solverTxIDataPool, uint gTransforms, uint gOutVelocityPool, uint activeNodeIndices,
    uint solverBodyIndices, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gtid.x + gid.x * 128u;

    if (idx < nbStaticKinematics)
    {
        // KS - TODO - Optimize these reads/writes
        PxgNodeIndexWgsl index;
        index.lo = pxgArenaU(activeNodeIndices + idx * 8u);
        index.hi = pxgArenaU(activeNodeIndices + idx * 8u + 4u);
        if (!pxgNodeIndexIsStaticBodyWgsl(index))
        {
            pxgArenaSetU(solverBodyIndices + pxgNodeIndexIdWgsl(index) * 4u, idx);
        }
        const PxgSolverBodyDataWgsl data = pxgArenaLdSolverBodyDataWgsl(solverBodyDataPool + idx * 96u);
        pxgArenaStAlignedTransform(gTransforms + idx * 32u, data.body2World);
        pxgArenaStFloat4(gOutVelocityPool + idx * 16u, data.initialLinVelXYZ_invMassW);
        pxgArenaStFloat4(gOutVelocityPool + (idx + nbSolverBodies) * 16u, data.initialAngVelXYZ_penBiasClamp);

        PxgSolverTxIData tx;
        tx.deltaBody2World = pxgTransformIdentity();
        tx.sqrtInvInertia = pxgMat33Zero();
        pxgArenaStSolverTxIData(solverTxIDataPool + idx * 64u, tx);
    }
}
#else
[shader("compute")]
[numthreads(128, 1, 1)]
void initStaticKinematics(uint nbStaticKinematics, uint nbSolverBodies,
    PxgSolverBodyData* solverBodyDataPool, PxgSolverTxIData* solverTxIDataPool,
    PxgAlignedTransform* gTransforms, float4* gOutVelocityPool, PxgNodeIndex* activeNodeIndices,
    uint* solverBodyIndices, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gtid.x + gid.x * 128u;

    if (idx < nbStaticKinematics)
    {
        // KS - TODO - Optimize these reads/writes
        const PxgNodeIndex index = activeNodeIndices[idx];
        if (!pxgNodeIndexIsStaticBody(index))
        {
            solverBodyIndices[pxgNodeIndexId(index)] = idx;
        }
        gTransforms[idx] = solverBodyDataPool[idx].body2World;
        gOutVelocityPool[idx] = solverBodyDataPool[idx].initialLinVelXYZ_invMassW;
        gOutVelocityPool[idx + nbSolverBodies] = solverBodyDataPool[idx].initialAngVelXYZ_penBiasClamp;
        solverTxIDataPool[idx].deltaBody2World = pxgTransformIdentity();
        solverTxIDataPool[idx].sqrtInvInertia = pxgMat33Zero();
    }
}
#endif

// ===========================================================================
// accumulateThresholdStream.cu
// ===========================================================================

static const uint PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM = 256u;
static const uint PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM = 64u;
static const uint PXG_REORGANIZE_THRESHOLDSTREAM_BLOCK_DIM = 256u;
static const uint PXG_REORGANIZE_THRESHOLDSTREAM_GRID_DIM = 64u;
static const uint PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_BLOCK_DIM = 256u;
static const uint PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_GRID_DIM = 64u;
static const uint PXG_SET_THRESHOLDELEMENT_MASK_BLOCK_DIM = 256u;
static const uint PXG_SET_THRESHOLDELEMENT_MASK_GRID_DIM = 64u;
static const uint PXG_CREATE_FORCECHANGE_BLOCK_DIM = 256u;
static const uint PXG_CREATE_FORCECHANGE_GRID_DIM = 64u;

// `__shfl_up_sync(mask, v, delta, width)` for a sub-warp group.
uint pxgShflUpWidth(uint v, uint delta, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return WaveShuffle(v, base + ((lane - delta) & (width - 1u)));
}

float pxgShflUpWidth(float v, uint delta, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return WaveShuffle(v, base + ((lane - delta) & (width - 1u)));
}

// warpScan<AddOpPxReal, PxReal, LOG2_WARP_PERBLOCK_SIZE>(mask, v): inclusive
// scan over a `threadGroupSize`-wide lane group.
float pxgWarpScanAddWidth(float value, uint threadGroupSize)
{
    const uint idxInGroup = pxgLaneIndex() & (threadGroupSize - 1u);
    for (uint reductionRadius = 1; reductionRadius < threadGroupSize; reductionRadius <<= 1)
    {
        const float val = pxgShflUpWidth(value, reductionRadius, threadGroupSize);
        if (idxInGroup >= reductionRadius)
            value += val;
    }
    return value;
}

uint pxgWarpScanAddWidthU(uint value, uint threadGroupSize)
{
    const uint idxInGroup = pxgLaneIndex() & (threadGroupSize - 1u);
    for (uint reductionRadius = 1; reductionRadius < threadGroupSize; reductionRadius <<= 1)
    {
        const uint val = pxgShflUpWidth(value, reductionRadius, threadGroupSize);
        if (idxInGroup >= reductionRadius)
            value += val;
    }
    return value;
}

#if PXG_WGSL
// Naga rejects every subgroup builtin, so the width-limited shuffles go through
// the shared-memory `pxgShfl` emulation.
uint pxgShflUpWidthWgsl(uint v, uint delta, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return pxgShfl(v, base + ((lane - delta) & (width - 1u)));
}

float pxgShflUpWidthWgsl(float v, uint delta, uint width)
{
    return asfloat(pxgShflUpWidthWgsl(asuint(v), delta, width));
}

uint pxgShflXorWidthWgsl(uint v, uint laneMask, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return pxgShfl(v, base + ((lane ^ laneMask) & (width - 1u)));
}

float pxgShflXorWidthWgsl(float v, uint laneMask, uint width)
{
    return asfloat(pxgShflXorWidthWgsl(asuint(v), laneMask, width));
}

float pxgWarpScanAddWidthWgsl(float value, uint threadGroupSize)
{
    const uint idxInGroup = pxgLaneIndex() & (threadGroupSize - 1u);
    for (uint reductionRadius = 1; reductionRadius < threadGroupSize; reductionRadius <<= 1)
    {
        const float val = pxgShflUpWidthWgsl(value, reductionRadius, threadGroupSize);
        if (idxInGroup >= reductionRadius)
            value += val;
    }
    return value;
}

uint pxgWarpScanAddWidthUWgsl(uint value, uint threadGroupSize)
{
    const uint idxInGroup = pxgLaneIndex() & (threadGroupSize - 1u);
    for (uint reductionRadius = 1; reductionRadius < threadGroupSize; reductionRadius <<= 1)
    {
        const uint val = pxgShflUpWidthWgsl(value, reductionRadius, threadGroupSize);
        if (idxInGroup >= reductionRadius)
            value += val;
    }
    return value;
}
#endif

// binarySearch<Dy::ThresholdStreamElement>: last index whose element <= value.
uint pxgBinarySearchThreshold(PxgThresholdStreamElement* data, uint numElements, PxgThresholdStreamElement value)
{
    uint left = 0u;
    uint right = numElements;

    while (left < right)
    {
        const uint pos = (left + right) / 2u;
        const PxgThresholdStreamElement element = data[pos];

        if (pxgThresholdStreamElementLessEqual(element, value))
        {
            left = pos + 1u;
        }
        else
        {
            right = pos;
        }
    }

    return left != 0u ? left - 1u : 0u;
}

groupshared float pxgComputeAccumulate_SharedWarpAccumulator[PXG_RADIX_WARPS_PER_BLOCK];
groupshared float pxgComputeAccumulate_SharedBlockAccumulator[1];
groupshared uint pxgComputeAccumulate_SharedWarpPairsAccumulator[PXG_RADIX_WARPS_PER_BLOCK];
groupshared uint pxgComputeAccumulate_SharedBlockPairsAccumulator[1];

groupshared float pxgOutputAccumulate_SharedBlockForceAccum[PXG_RADIXSORT_GRID_DIM];
groupshared uint pxgOutputAccumulate_SharedBlockWriteIndexAccum[PXG_RADIXSORT_GRID_DIM];

groupshared uint pxgComputeExceeded_SharedWarpPairsAccumulator[PXG_RADIX_WARPS_PER_BLOCK];
groupshared uint pxgComputeExceeded_SharedBlockPairsAccumulator[1];

groupshared uint pxgOutputExceeded_SharedBlockWriteIndexAccum[PXG_RADIXSORT_GRID_DIM];

groupshared uint pxgComputeMaskIndices_SharedWarpPairsAccumulator[PXG_RADIX_WARPS_PER_BLOCK];
groupshared uint pxgComputeMaskIndices_SharedBlockPairsAccumulator[1];

groupshared uint pxgOutputMaskIndices_SharedBlockWriteIndexAccum[PXG_RADIXSORT_GRID_DIM];

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bodyInputAndRanksSingleBlockLaunch(uint solverDesc, uint desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgRadixSortDescWgsl d = pxgArenaLdRadixSortDescWgsl(desc);

    const uint gInputKeys = d.inputKeys;
    const uint gInputRanks = d.inputRanks;
    const uint gRadixCount = d.radixBlockCounts;
    const uint gNumOfKeys = uint(c.sharedThresholdStreamIndex);

    pxgRadixSortSingleBlockWgsl(PXG_RADIX_WARPS_PER_BLOCK, gInputKeys, gInputRanks, gNumOfKeys, gStartBit,
        gRadixCount, gid, gtid, PXG_RADIXSORT_GRID_DIM);
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void bodyInputAndRanksSingleBlockLaunch(PxgSolverCoreDesc* solverDesc, PxgRadixSortDesc* desc, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc->inputKeys;
    uint4* gInputRanks = (uint4*)desc->inputRanks;
    uint* gRadixCount = desc->radixBlockCounts;
    const uint gNumOfKeys = uint(solverDesc->sharedThresholdStreamIndex);

    pxgRadixSortSingleBlock(PXG_RADIX_WARPS_PER_BLOCK, gInputKeys, gInputRanks, gNumOfKeys, gStartBit,
        gRadixCount, gid, gtid, PXG_RADIXSORT_GRID_DIM);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void bodyInputAndRanksBlocksLaunch(uint solverDesc, uint desc, uint gStartBit, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgRadixSortDescWgsl d = pxgArenaLdRadixSortDescWgsl(desc);

    const uint gInputKeys = d.inputKeys;
    const uint gInputRanks = d.inputRanks;
    const uint gOutputKeys = d.outputKeys;
    const uint gOutputRanks = d.outputRanks;

    const uint gRadixCount = d.radixBlockCounts;
    const uint gNumOfKeys = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    pxgRadixSortCalculateRanksWgsl(PXG_RADIX_WARPS_PER_BLOCK, gInputKeys, gInputRanks, gNumOfKeys, gStartBit,
        gRadixCount, gOutputKeys, gOutputRanks, gid, gtid, PXG_RADIXSORT_GRID_DIM);
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void bodyInputAndRanksBlocksLaunch(PxgSolverCoreDesc* solverDesc, PxgRadixSortDesc* desc, uint gStartBit,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    uint4* gInputKeys = (uint4*)desc->inputKeys;
    uint4* gInputRanks = (uint4*)desc->inputRanks;
    uint* gOutputKeys = desc->outputKeys;
    uint* gOutputRanks = desc->outputRanks;

    uint* gRadixCount = desc->radixBlockCounts;
    const uint gNumOfKeys = uint(solverDesc->sharedThresholdStreamIndex);

    pxgRadixSortCalculateRanks(PXG_RADIX_WARPS_PER_BLOCK, gInputKeys, gInputRanks, gNumOfKeys, gStartBit,
        gRadixCount, gOutputKeys, gOutputRanks, gid, gtid, PXG_RADIXSORT_GRID_DIM);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void initialRanksAndBodyIndexB(uint solverDesc, uint rsDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgRadixSortDescWgsl r = pxgArenaLdRadixSortDescWgsl(rsDesc);

    const uint thresholdStream = c.thresholdStream;
    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint gInputKeys = r.inputKeys;
    const uint gInputRanks = r.inputRanks;

    const uint globalThreadIndex = gtid.x + PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * gid.x;

    for (uint i = globalThreadIndex; i < nbThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const PxgThresholdStreamElementWgsl elements = pxgArenaLdThresholdStreamElementWgsl(thresholdStream + i * 40u);
        pxgArenaSetU(gInputKeys + i * 4u, elements.nodeIndexB.lo);
        pxgArenaSetU(gInputRanks + i * 4u, i);
    }

    // we need to pad the handles to the multiply of 4 for the radix sort
    const uint remainingThresholdElements = (4u - (nbThresholdElements & 3u)) & 3u;

    for (uint i = globalThreadIndex; i < remainingThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const uint index = i + nbThresholdElements;
        pxgArenaSetU(gInputKeys + index * 4u, 0xFFFFFFFFu);
        pxgArenaSetU(gInputRanks + index * 4u, index);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void initialRanksAndBodyIndexB(PxgSolverCoreDesc* solverDesc, PxgRadixSortDesc* rsDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgThresholdStreamElement* thresholdStream = solverDesc->thresholdStream;
    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    uint* gInputKeys = rsDesc->inputKeys;
    uint* gInputRanks = rsDesc->inputRanks;

    const uint globalThreadIndex = gtid.x + PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * gid.x;

    for (uint i = globalThreadIndex; i < nbThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const PxgThresholdStreamElement elements = thresholdStream[i];
        gInputKeys[i] = pxgNodeIndexId(elements.nodeIndexB);
        gInputRanks[i] = i;
    }

    // we need to pad the handles to the multiply of 4 for the radix sort
    const uint remainingThresholdElements = (4u - (nbThresholdElements & 3u)) & 3u;

    for (uint i = globalThreadIndex; i < remainingThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const uint index = i + nbThresholdElements;
        gInputKeys[index] = 0xFFFFFFFFu;
        gInputRanks[index] = index;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void initialRanksAndBodyIndexA(uint solverDesc, uint rsDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgRadixSortDescWgsl r = pxgArenaLdRadixSortDescWgsl(rsDesc);

    const uint thresholdStream = c.thresholdStream;
    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    // we need to use the inputRanks from the bodyAIndex to reorganize the threshold stream
    const uint gInputKeys = r.inputKeys;
    const uint gInputRanks = r.inputRanks;

    const uint globalThreadIndex = gtid.x + PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * gid.x;

    for (uint i = globalThreadIndex; i < nbThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const uint rank = pxgArenaU(gInputRanks + i * 4u);
        const PxgThresholdStreamElementWgsl elements = pxgArenaLdThresholdStreamElementWgsl(thresholdStream + rank * 40u);
        pxgArenaSetU(gInputKeys + i * 4u, elements.nodeIndexA.lo);
    }

    // we need to pad the handles to the multiply of 4 for the radix sort
    const uint remainingThresholdElements = (4u - (nbThresholdElements & 3u)) & 3u;

    for (uint i = globalThreadIndex; i < remainingThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const uint index = i + nbThresholdElements;
        pxgArenaSetU(gInputKeys + index * 4u, 0xFFFFFFFFu);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void initialRanksAndBodyIndexA(PxgSolverCoreDesc* solverDesc, PxgRadixSortDesc* rsDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgThresholdStreamElement* thresholdStream = solverDesc->thresholdStream;
    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    // we need to use the inputRanks from the bodyAIndex to reorganize the threshold stream
    uint* gInputKeys = rsDesc->inputKeys;
    uint* gInputRanks = rsDesc->inputRanks;

    const uint globalThreadIndex = gtid.x + PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * gid.x;

    for (uint i = globalThreadIndex; i < nbThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const PxgThresholdStreamElement elements = thresholdStream[gInputRanks[i]];
        gInputKeys[i] = pxgNodeIndexId(elements.nodeIndexA);
    }

    // we need to pad the handles to the multiply of 4 for the radix sort
    const uint remainingThresholdElements = (4u - (nbThresholdElements & 3u)) & 3u;

    for (uint i = globalThreadIndex; i < remainingThresholdElements;
        i += PXG_INITIALIZE_INPUT_AND_RANKS_BLOCK_DIM * PXG_INITIALIZE_INPUT_AND_RANKS_GRID_DIM)
    {
        const uint index = i + nbThresholdElements;
        gInputKeys[index] = 0xFFFFFFFFu;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void reorganizeThresholdElements(uint solverDesc, uint rsDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgRadixSortDescWgsl r = pxgArenaLdRadixSortDescWgsl(rsDesc);

    const uint thresholdStream = c.thresholdStream;
    const uint tmpThresholdStream = c.tmpThresholdStream;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint gInputRanks = r.inputRanks;
    const uint globalThreadIdx = gtid.x + gid.x * PXG_REORGANIZE_THRESHOLDSTREAM_BLOCK_DIM;

    for (uint i = globalThreadIdx / 8u; i < nbThresholdElements;
        i += (PXG_REORGANIZE_THRESHOLDSTREAM_BLOCK_DIM * PXG_REORGANIZE_THRESHOLDSTREAM_GRID_DIM) / 8u)
    {
        const uint dest = thresholdStream + i * 40u;
        const uint src = tmpThresholdStream + pxgArenaU(gInputRanks + i * 4u) * 40u;

        pxgArenaSetU(dest + (gtid.x & 7u) * 4u, pxgArenaU(src + (gtid.x & 7u) * 4u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void reorganizeThresholdElements(PxgSolverCoreDesc* solverDesc, PxgRadixSortDesc* rsDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgThresholdStreamElement* thresholdStream = solverDesc->thresholdStream;
    PxgThresholdStreamElement* tmpThresholdStream = solverDesc->tmpThresholdStream;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    uint* gInputRanks = rsDesc->inputRanks;
    const uint globalThreadIdx = gtid.x + gid.x * PXG_REORGANIZE_THRESHOLDSTREAM_BLOCK_DIM;

    for (uint i = globalThreadIdx / 8u; i < nbThresholdElements;
        i += (PXG_REORGANIZE_THRESHOLDSTREAM_BLOCK_DIM * PXG_REORGANIZE_THRESHOLDSTREAM_GRID_DIM) / 8u)
    {
        uint* dest = (uint*)(thresholdStream + i);
        uint* src = (uint*)(tmpThresholdStream + gInputRanks[i]);

        dest[gtid.x & 7u] = src[gtid.x & 7u];
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeAccumulateThresholdStream(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint nbBlocks = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    // Each body can be made of multiple shapes, therefore, we need to accumulated difference forces from the
    // shapes to the body pairs. In this case, we will have thresholdStreams have same bodyAIndex and bodyBIndex.
    // The threshold stream has been sorted based on the bodyAIndex and bodyBIndex, therefore, if pairs have the
    // same bodyAIndex and bodyBIndex, they will laied in continuously memory.
    const uint gThresholdStream = c.thresholdStream;

    const uint gThresholdStreamAccumulatedForce = c.thresholdStreamAccumulatedForce;
    const uint gThresholdStreamAccumulatedForceBetweenBlocks = c.thresholdStreamAccumulatedForceBetweenBlocks;

    const uint gThresholdStreamWriteIndex = c.thresholdStreamWriteIndex;
    const uint gThresholdStreamWriteIndexBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;

    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeAccumulate_SharedBlockAccumulator[0] = 0.0f;
        pxgComputeAccumulate_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        float val = 0.0f;
        bool isNewPair = false;
        PxgNodeIndexWgsl nodeIndexA = pxgNodeIndexMakeIdWgsl(PXG_INVALID_NODE);
        PxgNodeIndexWgsl nodeIndexB = pxgNodeIndexMakeIdWgsl(PXG_INVALID_NODE);

        if (workIndex < nbThresholdElements)
        {
            const PxgThresholdStreamElementWgsl element =
                pxgArenaLdThresholdStreamElementWgsl(gThresholdStream + workIndex * 40u);
            val = element.normalForce;
            nodeIndexA = element.nodeIndexA;
            nodeIndexB = element.nodeIndexB;

            if (workIndex + 1u < nbThresholdElements)
            {
                const PxgThresholdStreamElementWgsl nElement =
                    pxgArenaLdThresholdStreamElementWgsl(gThresholdStream + (workIndex + 1u) * 40u);
                if (!(pxgNodeIndexEqualWgsl(nodeIndexA, nElement.nodeIndexA) &&
                        pxgNodeIndexEqualWgsl(nodeIndexB, nElement.nodeIndexB)))
                {
                    isNewPair = true;
                }
            }
            else
            {
                isNewPair = true;
            }
        }

        // warpScan is inclusive add but the accumVal is exclusive add result
        const float accumVal = pxgWarpScanAddWgsl(val) - val;

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(isNewPair) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeAccumulate_SharedWarpAccumulator[warpIndex] = accumVal + val;
            pxgComputeAccumulate_SharedWarpPairsAccumulator[warpIndex] = accumPairs + (isNewPair ? 1u : 0u);
        }

        const float prevBlockAccumulator = pxgComputeAccumulate_SharedBlockAccumulator[0];
        const uint prevsBlockPairsAccumulator = pxgComputeAccumulate_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        const float forceVal = idx < WARP_PERBLOCK_SIZE ? pxgComputeAccumulate_SharedWarpAccumulator[idx] : 0.0f;
        const float accumulatedForce = pxgWarpScanAddWidthWgsl(forceVal, WARP_PERBLOCK_SIZE) - forceVal;
        const uint pairVal = idx < WARP_PERBLOCK_SIZE ? pxgComputeAccumulate_SharedWarpPairsAccumulator[idx] : 0u;
        const uint accumulatedPairs = pxgWarpScanAddWidthUWgsl(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
        if (idx < WARP_PERBLOCK_SIZE)
        {
            pxgComputeAccumulate_SharedWarpAccumulator[idx] = accumulatedForce;
            pxgComputeAccumulate_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeAccumulate_SharedBlockAccumulator[0] += (accumulatedForce + forceVal);
                pxgComputeAccumulate_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbThresholdElements)
        {
            // accumVal is exclusive result within a warp and sWarpAccumulator is the exclusive result within a
            // block
            pxgArenaSetF(gThresholdStreamAccumulatedForce + workIndex * 4u,
                val + accumVal + prevBlockAccumulator + pxgComputeAccumulate_SharedWarpAccumulator[warpIndex]);
            pxgArenaSetU(gThresholdStreamWriteIndex + workIndex * 4u,
                accumPairs + prevsBlockPairsAccumulator + pxgComputeAccumulate_SharedWarpPairsAccumulator[warpIndex]);
            pxgArenaStU8(gThresholdStreamWriteable + workIndex, isNewPair ? 1u : 0u);
        }
    }

    if (gtid.x == 0u)
    {
        pxgArenaSetF(gThresholdStreamAccumulatedForceBetweenBlocks + gid.x * 4u,
            pxgComputeAccumulate_SharedBlockAccumulator[0]);
        pxgArenaSetU(gThresholdStreamWriteIndexBetweenBlocks + gid.x * 4u,
            pxgComputeAccumulate_SharedBlockPairsAccumulator[0]);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeAccumulateThresholdStream(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint nbBlocks = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    // Each body can be made of multiple shapes, therefore, we need to accumulated difference forces from the
    // shapes to the body pairs. In this case, we will have thresholdStreams have same bodyAIndex and bodyBIndex.
    // The threshold stream has been sorted based on the bodyAIndex and bodyBIndex, therefore, if pairs have the
    // same bodyAIndex and bodyBIndex, they will laied in continuously memory.
    PxgThresholdStreamElement* gThresholdStream = solverDesc->thresholdStream;

    float* gThresholdStreamAccumulatedForce = solverDesc->thresholdStreamAccumulatedForce;
    float* gThresholdStreamAccumulatedForceBetweenBlocks = solverDesc->thresholdStreamAccumulatedForceBetweenBlocks;

    uint* gThresholdStreamWriteIndex = solverDesc->thresholdStreamWriteIndex;
    uint* gThresholdStreamWriteIndexBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;

    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeAccumulate_SharedBlockAccumulator[0] = 0.0f;
        pxgComputeAccumulate_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        float val = 0.0f;
        bool isNewPair = false;
        PxgNodeIndex nodeIndexA = pxgNodeIndexMakeId(PXG_INVALID_NODE);
        PxgNodeIndex nodeIndexB = pxgNodeIndexMakeId(PXG_INVALID_NODE);

        if (workIndex < nbThresholdElements)
        {
            val = gThresholdStream[workIndex].normalForce;
            nodeIndexA = gThresholdStream[workIndex].nodeIndexA;
            nodeIndexB = gThresholdStream[workIndex].nodeIndexB;

            if (workIndex + 1u < nbThresholdElements)
            {
                const PxgThresholdStreamElement nElement = gThresholdStream[workIndex + 1u];
                if (!(pxgNodeIndexEqual(nodeIndexA, nElement.nodeIndexA) &&
                    pxgNodeIndexEqual(nodeIndexB, nElement.nodeIndexB)))
                {
                    isNewPair = true;
                }
            }
            else
            {
                isNewPair = true;
            }
        }

        // warpScan is inclusive add but the accumVal is exclusive add result
        const float accumVal = pxgWarpScanAdd(val) - val;

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(isNewPair) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeAccumulate_SharedWarpAccumulator[warpIndex] = accumVal + val;
            pxgComputeAccumulate_SharedWarpPairsAccumulator[warpIndex] = accumPairs + (isNewPair ? 1u : 0u);
        }

        const float prevBlockAccumulator = pxgComputeAccumulate_SharedBlockAccumulator[0];
        const uint prevsBlockPairsAccumulator = pxgComputeAccumulate_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const float forceVal = pxgComputeAccumulate_SharedWarpAccumulator[idx];

            const float accumulatedForce = pxgWarpScanAddWidth(forceVal, WARP_PERBLOCK_SIZE) - forceVal;
            pxgComputeAccumulate_SharedWarpAccumulator[idx] = accumulatedForce;

            const uint pairVal = pxgComputeAccumulate_SharedWarpPairsAccumulator[idx];
            const uint accumulatedPairs = pxgWarpScanAddWidthU(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
            pxgComputeAccumulate_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeAccumulate_SharedBlockAccumulator[0] += (accumulatedForce + forceVal);
                pxgComputeAccumulate_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbThresholdElements)
        {
            // accumVal is exclusive result within a warp and sWarpAccumulator is the exclusive result within a
            // block
            gThresholdStreamAccumulatedForce[workIndex] = val + accumVal + prevBlockAccumulator +
                pxgComputeAccumulate_SharedWarpAccumulator[warpIndex]; // this is inclusive
            gThresholdStreamWriteIndex[workIndex] = accumPairs + prevsBlockPairsAccumulator +
                pxgComputeAccumulate_SharedWarpPairsAccumulator[warpIndex];
            gThresholdStreamWriteable[workIndex] = isNewPair ? 1u : 0u;
        }
    }

    if (gtid.x == 0u)
    {
        gThresholdStreamAccumulatedForceBetweenBlocks[gid.x] = pxgComputeAccumulate_SharedBlockAccumulator[0];
        gThresholdStreamWriteIndexBetweenBlocks[gid.x] = pxgComputeAccumulate_SharedBlockPairsAccumulator[0];
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputAccumulateThresholdStream(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint nbBlocks = PXG_OUTPUT_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_BLOCK_DIM;

    const uint gThresholdStreamAccumulatedForce = c.thresholdStreamAccumulatedForce;
    const uint gThresholdStreamAccumulatedForceBetweenBlocks = c.thresholdStreamAccumulatedForceBetweenBlocks;

    const uint gThresholdStreamWriteIndex = c.thresholdStreamWriteIndex;
    const uint gThresholdStreamWriteIndexBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint idx = gtid.x;

    float val = 0.0f;
    float res = 0.0f;
    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        val = pxgArenaF(gThresholdStreamAccumulatedForceBetweenBlocks + idx * 4u);
        pairIndex = pxgArenaU(gThresholdStreamWriteIndexBetweenBlocks + idx * 4u);
    }

    res = pxgWarpScanAddWgsl(val) - val;
    pairRes = pxgWarpScanAddWgsl(pairIndex) - pairIndex;

    if (idx < nbBlocks)
    {
        pxgOutputAccumulate_SharedBlockForceAccum[idx] = res;
        pxgOutputAccumulate_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const float blockForceAccum = pxgOutputAccumulate_SharedBlockForceAccum[gid.x];
    const uint blockWriteIndexAccum = pxgOutputAccumulate_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < nbThresholdElements)
        {
            pxgArenaSetU(gThresholdStreamWriteIndex + workIndex * 4u,
                pxgArenaU(gThresholdStreamWriteIndex + workIndex * 4u) + blockWriteIndexAccum);

            pxgArenaSetF(gThresholdStreamAccumulatedForce + workIndex * 4u,
                pxgArenaF(gThresholdStreamAccumulatedForce + workIndex * 4u) + blockForceAccum);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputAccumulateThresholdStream(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint nbBlocks = PXG_OUTPUT_ACCUMULATED_THRESHOLDSTREAM_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_ACCUMULATED_THRESHOLDSTREAM_BLOCK_DIM;

    float* gThresholdStreamAccumulatedForce = solverDesc->thresholdStreamAccumulatedForce;
    float* gThresholdStreamAccumulatedForceBetweenBlocks = solverDesc->thresholdStreamAccumulatedForceBetweenBlocks;

    uint* gThresholdStreamWriteIndex = solverDesc->thresholdStreamWriteIndex;
    uint* gThresholdStreamWriteIndexBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    const uint idx = gtid.x;

    float val = 0.0f;
    float res = 0.0f;
    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        val = gThresholdStreamAccumulatedForceBetweenBlocks[idx];
        pairIndex = gThresholdStreamWriteIndexBetweenBlocks[idx];

        res = pxgWarpScanAdd(val) - val;
        pairRes = pxgWarpScanAdd(pairIndex) - pairIndex;

        pxgOutputAccumulate_SharedBlockForceAccum[idx] = res;
        pxgOutputAccumulate_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const float blockForceAccum = pxgOutputAccumulate_SharedBlockForceAccum[gid.x];
    const uint blockWriteIndexAccum = pxgOutputAccumulate_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * blockDimX + idx + numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < nbThresholdElements)
        {
            gThresholdStreamWriteIndex[workIndex] = gThresholdStreamWriteIndex[workIndex] + blockWriteIndexAccum;

            gThresholdStreamAccumulatedForce[workIndex] = gThresholdStreamAccumulatedForce[workIndex] + blockForceAccum;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void writeoutAccumulatedForcePerObject(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint gAccumulatedForces = c.thresholdStreamAccumulatedForce;
    const uint gThresholdStreamWriteIndex = c.thresholdStreamWriteIndex;
    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;

    const uint gAccumulatedForceObjectPairs = c.accumulatedForceObjectPairs;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint globalThreadIdx = gtid.x + gid.x * PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_BLOCK_DIM;

    // accumulate normal force between blocks
    for (uint workIndex = globalThreadIdx; workIndex < nbThresholdElements;
        workIndex += (PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_BLOCK_DIM * PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_GRID_DIM))
    {
        const uint writeIndex = pxgArenaU(gThresholdStreamWriteIndex + workIndex * 4u);

        const bool isNewPairs = pxgArenaLdU8(gThresholdStreamWriteable + workIndex) != 0u;

        if (isNewPairs)
        {
            pxgArenaSetF(gAccumulatedForceObjectPairs + writeIndex * 4u, pxgArenaF(gAccumulatedForces + workIndex * 4u));
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void writeoutAccumulatedForcePerObject(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    float* gAccumulatedForces = solverDesc->thresholdStreamAccumulatedForce;
    uint* gThresholdStreamWriteIndex = solverDesc->thresholdStreamWriteIndex;
    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;

    float* gAccumulatedForceObjectPairs = solverDesc->accumulatedForceObjectPairs;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    const uint globalThreadIdx = gtid.x + gid.x * PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_BLOCK_DIM;

    // accumulate normal force between blocks
    for (uint workIndex = globalThreadIdx; workIndex < nbThresholdElements;
        workIndex += (PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_BLOCK_DIM * PXG_WRITEOUT_ACCUMULATEDFORCEPEROBJECT_GRID_DIM))
    {
        const uint writeIndex = gThresholdStreamWriteIndex[workIndex];

        const bool isNewPairs = gThresholdStreamWriteable[workIndex] != 0u;

        if (isNewPairs)
        {
            gAccumulatedForceObjectPairs[writeIndex] = gAccumulatedForces[workIndex];
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeExceededForceThresholdElementIndice(uint solverDesc, uint sharedDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);

    const uint nbBlocks = PXG_COMPUTE_EXCEEDEDFORCE_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_EXCEEDEDFORCE_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    const float dt = s.base.dt;

    const uint gThresholdStream = c.thresholdStream;
    const uint gAccumulatedForceObjectPairs = c.accumulatedForceObjectPairs;

    const uint gThresholdStreamWriteIndex = c.thresholdStreamWriteIndex;
    const uint gThresholdStreamWriteIndexBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;
    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeExceeded_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        bool isExceededForce = false;

        if (workIndex < nbThresholdElements)
        {
            const PxgThresholdStreamElementWgsl element =
                pxgArenaLdThresholdStreamElementWgsl(gThresholdStream + workIndex * 40u);

            // we are reusing the write index buffer. However, because the work index is the same, so as long as
            // we read before we write, it should be safe
            const uint writeIndex = pxgArenaU(gThresholdStreamWriteIndex + workIndex * 4u);
            float accumulatedForce = pxgArenaF(gAccumulatedForceObjectPairs + writeIndex * 4u);

            if (writeIndex > 0u)
            {
                accumulatedForce -= pxgArenaF(gAccumulatedForceObjectPairs + (writeIndex - 1u) * 4u);
            }

            // write back the accumulated force
            pxgArenaSetF(gThresholdStream + workIndex * 40u + 32u, accumulatedForce);

            isExceededForce = accumulatedForce > (element.threshold * dt);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(isExceededForce) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeExceeded_SharedWarpPairsAccumulator[warpIndex] = accumPairs + (isExceededForce ? 1u : 0u);
        }

        const uint prevsBlockPairsAccumulator = pxgComputeExceeded_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        const uint pairVal = idx < WARP_PERBLOCK_SIZE ? pxgComputeExceeded_SharedWarpPairsAccumulator[idx] : 0u;
        const uint accumulatedPairs = pxgWarpScanAddWidthUWgsl(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
        if (idx < WARP_PERBLOCK_SIZE)
        {
            pxgComputeExceeded_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeExceeded_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbThresholdElements)
        {
            pxgArenaSetU(gThresholdStreamWriteIndex + workIndex * 4u,
                accumPairs + prevsBlockPairsAccumulator + pxgComputeExceeded_SharedWarpPairsAccumulator[warpIndex]);
            pxgArenaStU8(gThresholdStreamWriteable + workIndex, isExceededForce ? 1u : 0u);
        }
    }

    if (gtid.x == 0u)
    {
        pxgArenaSetU(gThresholdStreamWriteIndexBetweenBlocks + gid.x * 4u,
            pxgComputeExceeded_SharedBlockPairsAccumulator[0]);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeExceededForceThresholdElementIndice(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const uint nbBlocks = PXG_COMPUTE_EXCEEDEDFORCE_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_EXCEEDEDFORCE_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    const float dt = sharedDesc->dt;

    PxgThresholdStreamElement* gThresholdStream = solverDesc->thresholdStream;
    float* gAccumulatedForceObjectPairs = solverDesc->accumulatedForceObjectPairs;

    uint* gThresholdStreamWriteIndex = solverDesc->thresholdStreamWriteIndex;
    uint* gThresholdStreamWriteIndexBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;
    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeExceeded_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        bool isExceededForce = false;

        if (workIndex < nbThresholdElements)
        {
            const PxgThresholdStreamElement element = gThresholdStream[workIndex];

            // we are reusing the write index buffer. However, because the work index is the same, so as long as
            // we read before we write, it should be safe
            const uint writeIndex = gThresholdStreamWriteIndex[workIndex];
            float accumulatedForce = gAccumulatedForceObjectPairs[writeIndex];

            if (writeIndex > 0u)
            {
                accumulatedForce -= gAccumulatedForceObjectPairs[writeIndex - 1u];
            }

            // write back the accumulated force
            gThresholdStream[workIndex].accumulatedForce = accumulatedForce;

            isExceededForce = accumulatedForce > (element.threshold * dt);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(isExceededForce) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeExceeded_SharedWarpPairsAccumulator[warpIndex] = accumPairs + (isExceededForce ? 1u : 0u);
        }

        const uint prevsBlockPairsAccumulator = pxgComputeExceeded_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const uint pairVal = pxgComputeExceeded_SharedWarpPairsAccumulator[idx];
            const uint accumulatedPairs = pxgWarpScanAddWidthU(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
            pxgComputeExceeded_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeExceeded_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < nbThresholdElements)
        {
            gThresholdStreamWriteIndex[workIndex] = accumPairs + prevsBlockPairsAccumulator +
                pxgComputeExceeded_SharedWarpPairsAccumulator[warpIndex];
            gThresholdStreamWriteable[workIndex] = isExceededForce ? 1u : 0u;
        }
    }

    if (gtid.x == 0u)
    {
        gThresholdStreamWriteIndexBetweenBlocks[gid.x] = pxgComputeExceeded_SharedBlockPairsAccumulator[0];
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputExceededForceThresholdElementIndice(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint nbBlocks = PXG_OUTPUT_EXCEEDEDFORCE_GRID_DIM;
    const uint blockDimX = PXG_OUTPUT_EXCEEDEDFORCE_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    const uint gThresholdStreamWriteIndex = c.thresholdStreamWriteIndex;
    const uint gThresholdStreamWriteIndexBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;

    const uint nbThresholdElements = pxgWgUniform(uint(c.sharedThresholdStreamIndex));
    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;
    const uint gThresholdElements = c.thresholdStream;
    const uint gExceededForceElements = c.exceededForceElements;

    const uint idx = gtid.x;

    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        pairIndex = pxgArenaU(gThresholdStreamWriteIndexBetweenBlocks + idx * 4u);
    }
    pairRes = pxgWarpScanAddWgsl(pairIndex) - pairIndex;
    if (idx < nbBlocks)
    {
        pxgOutputExceeded_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint blockWriteIndexAccum = pxgOutputExceeded_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < nbThresholdElements)
        {
            const uint writeIndex = pxgArenaU(gThresholdStreamWriteIndex + workIndex * 4u) + blockWriteIndexAccum;

            const bool isExceededForce = pxgArenaLdU8(gThresholdStreamWriteable + workIndex) != 0u;

            if (isExceededForce)
            {
                const PxgThresholdStreamElementWgsl element =
                    pxgArenaLdThresholdStreamElementWgsl(gThresholdElements + workIndex * 40u);
                PxgThresholdStreamElementWgsl tempElement;
                tempElement.shapeInteractionLo = element.shapeInteractionLo;
                tempElement.shapeInteractionHi = element.shapeInteractionHi;
                tempElement.nodeIndexA = element.nodeIndexA;
                tempElement.nodeIndexB = element.nodeIndexB;
                tempElement.normalForce = element.normalForce;
                tempElement.accumulatedForce = element.accumulatedForce;
                tempElement.threshold = element.threshold;
                tempElement.pad = 0u;
                pxgArenaStThresholdStreamElementWgsl(gExceededForceElements + writeIndex * 40u, tempElement);
            }

            // last element
            if (workIndex == nbThresholdElements - 1u)
            {
                pxgArenaSetU(solverDesc + 288u, isExceededForce ? (writeIndex + 1u) : writeIndex);
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputExceededForceThresholdElementIndice(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint nbBlocks = PXG_OUTPUT_EXCEEDEDFORCE_GRID_DIM;
    const uint blockDimX = PXG_OUTPUT_EXCEEDEDFORCE_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    uint* gThresholdStreamWriteIndex = solverDesc->thresholdStreamWriteIndex;
    uint* gThresholdStreamWriteIndexBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;

    const uint nbThresholdElements = uint(solverDesc->sharedThresholdStreamIndex);
    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;
    PxgThresholdStreamElement* gThresholdElements = solverDesc->thresholdStream;
    PxgThresholdStreamElement* gExceededForceElements = solverDesc->exceededForceElements;

    const uint idx = gtid.x;

    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        pairIndex = gThresholdStreamWriteIndexBetweenBlocks[idx];
        pairRes = pxgWarpScanAdd(pairIndex) - pairIndex;

        pxgOutputExceeded_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (nbThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint blockWriteIndexAccum = pxgOutputExceeded_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_WARP_SIZE * WARP_PERBLOCK_SIZE + idx +
            numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < nbThresholdElements)
        {
            const uint writeIndex = gThresholdStreamWriteIndex[workIndex] + blockWriteIndexAccum;

            const bool isExceededForce = gThresholdStreamWriteable[workIndex] != 0u;

            if (isExceededForce)
            {
                const PxgThresholdStreamElement element = gThresholdElements[workIndex];
                PxgThresholdStreamElement tempElement;
                tempElement.shapeInteraction = element.shapeInteraction;
                tempElement.nodeIndexA = element.nodeIndexA;
                tempElement.nodeIndexB = element.nodeIndexB;
                tempElement.normalForce = element.normalForce;
                tempElement.accumulatedForce = element.accumulatedForce;
                tempElement.threshold = element.threshold;
                tempElement.pad = 0u;
                gExceededForceElements[writeIndex] = tempElement;
            }

            // last element
            if (workIndex == nbThresholdElements - 1u)
            {
                solverDesc->nbExceededThresholdElements = isExceededForce ? (writeIndex + 1u) : writeIndex;
            }
        }
    }
}
#endif

// we will insure nbPrevExceededThresholdPairs > 0 in the CPU and all pair masks have been set to 1
// The data laied out in gExceededForceElementMask is previous exceeded threshold element mask first, then current
// exceeded threshold element mask second. persistent exceeded threshold element mask last. Persistent exceeded
// elements have to be in the previous exceeded threshold elements array and current exceeded threshold elements
// array so the number of persistent exceeded elements will be less than or equal to the previous exceeded threshold
// elements. Therefore, Persistent exceeded thresold element maks has the same size as the previous exceeded
// threshold and corresponding to the same element as in previous exceeded force element.
#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void setThresholdElementsMask(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint gExceededForceElements = c.exceededForceElements;
    const uint gPrevExceededForceElements = c.prevExceededForceElements;
    const uint gExceededForceElementMask = c.thresholdStreamWriteIndex;

    const uint nbExceededThresholdElements = c.nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = c.nbPrevExceededThresholdElements;

    const uint globalThreadIdx = gtid.x + gid.x * PXG_SET_THRESHOLDELEMENT_MASK_BLOCK_DIM;

    for (uint workIndex = globalThreadIdx; workIndex < nbExceededThresholdElements;
        workIndex += (PXG_SET_THRESHOLDELEMENT_MASK_BLOCK_DIM * PXG_SET_THRESHOLDELEMENT_MASK_GRID_DIM))
    {
        const PxgThresholdStreamElementWgsl element =
            pxgArenaLdThresholdStreamElementWgsl(gExceededForceElements + workIndex * 40u);

        // this will find the last element match the element if value exist in the array
        uint pos = pxgBinarySearchThresholdWgsl(gPrevExceededForceElements, nbPrevExceededThresholdElements, element);
        PxgThresholdStreamElementWgsl prePair =
            pxgArenaLdThresholdStreamElementWgsl(gPrevExceededForceElements + pos * 40u);

        bool done = false;

        while (!done)
        {
            done = true;
            if (pxgNodeIndexEqualWgsl(prePair.nodeIndexA, element.nodeIndexA) &&
                pxgNodeIndexEqualWgsl(prePair.nodeIndexB, element.nodeIndexB))
            {
                if (prePair.shapeInteractionLo == element.shapeInteractionLo &&
                    prePair.shapeInteractionHi == element.shapeInteractionHi)
                {
                    // found a pair, raise 0 in the masks so that we won't generate any force change event.
                    // Because the mask array store previous and current exceeded force pairs, we need to
                    // raise 0 in two position: one for the previous mask and one for the current mask
                    pxgArenaSetU(gExceededForceElementMask + pos * 4u, 0u);
                    pxgArenaSetU(gExceededForceElementMask + (nbPrevExceededThresholdElements + workIndex) * 4u, 0u);
                }
                else if (pos > 1u)
                {
                    pos = pos - 1u;
                    prePair = pxgArenaLdThresholdStreamElementWgsl(gPrevExceededForceElements + pos * 40u);
                    done = false;
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void setThresholdElementsMask(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgThresholdStreamElement* gExceededForceElements = solverDesc->exceededForceElements;
    PxgThresholdStreamElement* gPrevExceededForceElements = solverDesc->prevExceededForceElements;
    uint* gExceededForceElementMask = solverDesc->thresholdStreamWriteIndex;

    const uint nbExceededThresholdElements = solverDesc->nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = solverDesc->nbPrevExceededThresholdElements;

    const uint globalThreadIdx = gtid.x + gid.x * PXG_SET_THRESHOLDELEMENT_MASK_BLOCK_DIM;

    for (uint workIndex = globalThreadIdx; workIndex < nbExceededThresholdElements;
        workIndex += (PXG_SET_THRESHOLDELEMENT_MASK_BLOCK_DIM * PXG_SET_THRESHOLDELEMENT_MASK_GRID_DIM))
    {
        const PxgThresholdStreamElement element = gExceededForceElements[workIndex];

        // this will find the last element match the element if value exist in the array
        uint pos = pxgBinarySearchThreshold(gPrevExceededForceElements, nbPrevExceededThresholdElements, element);
        PxgThresholdStreamElement prePair = gPrevExceededForceElements[pos];

        bool done = false;

        while (!done)
        {
            done = true;
            if (pxgNodeIndexEqual(prePair.nodeIndexA, element.nodeIndexA) &&
                pxgNodeIndexEqual(prePair.nodeIndexB, element.nodeIndexB))
            {
                if (prePair.shapeInteraction == element.shapeInteraction)
                {
                    // found a pair, raise 0 in the masks so that we won't generate any force change event.
                    // Because the mask array store previous and current exceeded force pairs, we need to
                    // raise 0 in two position: one for the previous mask and one for the current mask
                    gExceededForceElementMask[pos] = 0u;
                    gExceededForceElementMask[nbPrevExceededThresholdElements + workIndex] = 0u;
                }
                else if (pos > 1u)
                {
                    pos = pos - 1u;
                    prePair = gPrevExceededForceElements[pos];
                    done = false;
                }
            }
        }
    }
}
#endif

#if PXG_WGSL
void pxgSetPersistentForceElementMaskWgsl(uint solverDesc, uint3 gid, uint3 gtid)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint gExceededForceElementMask = c.thresholdStreamWriteIndex;

    const uint nbExceededThresholdElements = c.nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = c.nbPrevExceededThresholdElements;

    const uint globalThreadIdx = gtid.x + gid.x * PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;

    const uint persistentExceededStart = nbPrevExceededThresholdElements + nbExceededThresholdElements;

    for (uint workIndex = globalThreadIdx; workIndex < nbPrevExceededThresholdElements;
        workIndex += (PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM * PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM))
    {
        // based on the previous exceeded force elements
        pxgArenaSetU(gExceededForceElementMask + (persistentExceededStart + workIndex) * 4u,
            pxgArenaU(gExceededForceElementMask + workIndex * 4u) != 0u ? 0u : 1u);
    }
}
#endif

void pxgSetPersistentForceElementMask(PxgSolverCoreDesc* solverDesc, uint3 gid, uint3 gtid)
{
    uint* gExceededForceElementMask = solverDesc->thresholdStreamWriteIndex;

    const uint nbExceededThresholdElements = solverDesc->nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = solverDesc->nbPrevExceededThresholdElements;

    const uint globalThreadIdx = gtid.x + gid.x * PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;

    const uint persistentExceededStart = nbPrevExceededThresholdElements + nbExceededThresholdElements;

    for (uint workIndex = globalThreadIdx; workIndex < nbPrevExceededThresholdElements;
        workIndex += (PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM * PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM))
    {
        // based on the previous exceeded force elements
        gExceededForceElementMask[persistentExceededStart + workIndex] = gExceededForceElementMask[workIndex] != 0u ? 0u : 1u;
    }
}

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeThresholdElementMaskIndices(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    // this function should be called in setThresholdElementsMask. However, if there are no
    // preExceededThresholdElements (which we will know in the CPU code), we don't kick of setThresholdElementMask
    // kernel at all so the persistentExceededThresholdElementMask is still set to be one. Therefore, we need to
    // call the setPersistentForceElement method in here
    const uint nbBlocks = PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    pxgSetPersistentForceElementMaskWgsl(solverDesc, gid, gtid);

    GroupMemoryBarrierWithGroupSync();

    const uint gExceededForceElementMask = c.thresholdStreamWriteIndex;
    const uint gExceededForceElementMaskBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;
    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;

    const uint nbExceededThresholdElements = c.nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = c.nbPrevExceededThresholdElements;

    // prev, current and persistent
    const uint totalNbExceededThresholdElements =
        pxgWgUniform(nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u);

    const uint totalBlockRequired = (totalNbExceededThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeMaskIndices_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        uint forceChangeMask = 0u;

        if (workIndex < totalNbExceededThresholdElements)
        {
            forceChangeMask = pxgArenaU(gExceededForceElementMask + workIndex * 4u);
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(forceChangeMask != 0u) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeMaskIndices_SharedWarpPairsAccumulator[warpIndex] = accumPairs + forceChangeMask;
        }

        const uint prevsBlockPairsAccumulator = pxgComputeMaskIndices_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        const uint pairVal = idx < WARP_PERBLOCK_SIZE ? pxgComputeMaskIndices_SharedWarpPairsAccumulator[idx] : 0u;
        const uint accumulatedPairs = pxgWarpScanAddWidthUWgsl(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
        if (idx < WARP_PERBLOCK_SIZE)
        {
            pxgComputeMaskIndices_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeMaskIndices_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < totalNbExceededThresholdElements)
        {
            pxgArenaSetU(gExceededForceElementMask + workIndex * 4u,
                accumPairs + prevsBlockPairsAccumulator + pxgComputeMaskIndices_SharedWarpPairsAccumulator[warpIndex]);
            pxgArenaStU8(gThresholdStreamWriteable + workIndex, forceChangeMask != 0u ? 1u : 0u);
        }
    }

    if (gtid.x == 0u)
    {
        pxgArenaSetU(gExceededForceElementMaskBetweenBlocks + gid.x * 4u,
            pxgComputeMaskIndices_SharedBlockPairsAccumulator[0]);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void computeThresholdElementMaskIndices(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    // this function should be called in setThresholdElementsMask. However, if there are no
    // preExceededThresholdElements (which we will know in the CPU code), we don't kick of setThresholdElementMask
    // kernel at all so the persistentExceededThresholdElementMask is still set to be one. Therefore, we need to
    // call the setPersistentForceElement method in here
    const uint nbBlocks = PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM;
    const uint blockDimX = PXG_COMPUTE_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;
    const uint WARP_PERBLOCK_SIZE = blockDimX / PXG_WARP_SIZE;

    pxgSetPersistentForceElementMask(solverDesc, gid, gtid);

    GroupMemoryBarrierWithGroupSync();

    uint* gExceededForceElementMask = solverDesc->thresholdStreamWriteIndex;
    uint* gExceededForceElementMaskBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;
    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;

    const uint nbExceededThresholdElements = solverDesc->nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = solverDesc->nbPrevExceededThresholdElements;

    // prev, current and persistent
    const uint totalNbExceededThresholdElements =
        pxgWgUniform(nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u);

    const uint totalBlockRequired = (totalNbExceededThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint threadIndexInWarp = gtid.x & (PXG_WARP_SIZE - 1u);
    const uint warpIndex = gtid.x / PXG_WARP_SIZE;

    const uint idx = gtid.x;

    if (gtid.x == 0u)
    {
        pxgComputeMaskIndices_SharedBlockPairsAccumulator[0] = 0u;
    }

    GroupMemoryBarrierWithGroupSync();

    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = idx + i * blockDimX + blockDimX * gid.x * numIterationPerBlock;

        uint forceChangeMask = 0u;

        if (workIndex < totalNbExceededThresholdElements)
        {
            forceChangeMask = gExceededForceElementMask[workIndex];
        }

        const uint threadMask = (1u << threadIndexInWarp) - 1u;

        const uint accumPairs = pxgPopc(pxgBallot(forceChangeMask != 0u) & threadMask);

        if (threadIndexInWarp == (PXG_WARP_SIZE - 1u))
        {
            pxgComputeMaskIndices_SharedWarpPairsAccumulator[warpIndex] = accumPairs + forceChangeMask;
        }

        const uint prevsBlockPairsAccumulator = pxgComputeMaskIndices_SharedBlockPairsAccumulator[0];

        GroupMemoryBarrierWithGroupSync();

        const uint maskIdx = pxgBallot(idx < WARP_PERBLOCK_SIZE);
        if (idx < WARP_PERBLOCK_SIZE)
        {
            const uint pairVal = pxgComputeMaskIndices_SharedWarpPairsAccumulator[idx];
            const uint accumulatedPairs = pxgWarpScanAddWidthU(pairVal, WARP_PERBLOCK_SIZE) - pairVal;
            pxgComputeMaskIndices_SharedWarpPairsAccumulator[idx] = accumulatedPairs;

            if (threadIndexInWarp == (WARP_PERBLOCK_SIZE - 1u))
            {
                pxgComputeMaskIndices_SharedBlockPairsAccumulator[0] += (accumulatedPairs + pairVal);
            }
        }

        GroupMemoryBarrierWithGroupSync();

        if (workIndex < totalNbExceededThresholdElements)
        {
            gExceededForceElementMask[workIndex] = accumPairs + prevsBlockPairsAccumulator +
                pxgComputeMaskIndices_SharedWarpPairsAccumulator[warpIndex];
            gThresholdStreamWriteable[workIndex] = forceChangeMask != 0u ? 1u : 0u;
        }
    }

    if (gtid.x == 0u)
    {
        gExceededForceElementMaskBetweenBlocks[gid.x] = pxgComputeMaskIndices_SharedBlockPairsAccumulator[0];
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void outputThresholdPairsMaskIndices(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint nbBlocks = PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM;
    const uint blockDimX = PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;

    const uint gExceededForceElementMask = c.thresholdStreamWriteIndex;
    const uint gExceededForceElementMaskBetweenBlocks = c.thresholdStreamWriteIndexBetweenBlocks;

    const uint nbExceededThresholdElements = c.nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = c.nbPrevExceededThresholdElements;

    // previous, current and persistent
    const uint totalNbExceededThresholdElements = nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u;

    const uint idx = gtid.x;

    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        pairIndex = pxgArenaU(gExceededForceElementMaskBetweenBlocks + idx * 4u);
    }
    pairRes = pxgWarpScanAddWgsl(pairIndex) - pairIndex;
    if (idx < nbBlocks)
    {
        pxgOutputMaskIndices_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (totalNbExceededThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint blockWriteIndexAccum = pxgOutputMaskIndices_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM + idx +
            numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < totalNbExceededThresholdElements)
        {
            pxgArenaSetU(gExceededForceElementMask + workIndex * 4u,
                pxgArenaU(gExceededForceElementMask + workIndex * 4u) + blockWriteIndexAccum);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void outputThresholdPairsMaskIndices(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint nbBlocks = PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_GRID_DIM;
    const uint blockDimX = PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM;

    uint* gExceededForceElementMask = solverDesc->thresholdStreamWriteIndex;
    uint* gExceededForceElementMaskBetweenBlocks = solverDesc->thresholdStreamWriteIndexBetweenBlocks;

    const uint nbExceededThresholdElements = solverDesc->nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = solverDesc->nbPrevExceededThresholdElements;

    // previous, current and persistent
    const uint totalNbExceededThresholdElements = nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u;

    const uint idx = gtid.x;

    uint pairIndex = 0u;
    uint pairRes = 0u;

    const uint maskIdx = pxgBallot(idx < nbBlocks);
    if (idx < nbBlocks)
    {
        pairIndex = gExceededForceElementMaskBetweenBlocks[idx];
        pairRes = pxgWarpScanAdd(pairIndex) - pairIndex;

        pxgOutputMaskIndices_SharedBlockWriteIndexAccum[idx] = pairRes;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint totalBlockRequired = (totalNbExceededThresholdElements + (blockDimX - 1u)) / blockDimX;

    const uint numIterationPerBlock = (totalBlockRequired + (nbBlocks - 1u)) / nbBlocks;

    const uint blockWriteIndexAccum = pxgOutputMaskIndices_SharedBlockWriteIndexAccum[gid.x];

    // accumulate normal force between blocks
    for (uint i = 0; i < numIterationPerBlock; ++i)
    {
        const uint workIndex = i * PXG_OUTPUT_THRESHOLDELEMENT_MASK_INDICES_BLOCK_DIM + idx +
            numIterationPerBlock * gid.x * blockDimX;

        if (workIndex < totalNbExceededThresholdElements)
        {
            gExceededForceElementMask[workIndex] = gExceededForceElementMask[workIndex] + blockWriteIndexAccum;
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void createForceChangeThresholdElements(uint solverDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);

    const uint gExceededForceElementMask = c.thresholdStreamWriteIndex;
    const uint gExceededForceElements = c.exceededForceElements;
    const uint gPrevExceededForceElements = c.prevExceededForceElements;
    const uint gForceChangeElements = c.forceChangeThresholdElements;

    // we copy the original mask value to thresholdStreamWriteable in computeThresholdElementMaskIndices so it
    // corresponding with mask
    const uint gThresholdStreamWriteable = c.thresholdStreamWriteable;
    const uint globalThreadIdx = gtid.x + gid.x * PXG_CREATE_FORCECHANGE_BLOCK_DIM;
    const uint nbExceededThresholdElements = c.nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = c.nbPrevExceededThresholdElements;

    // previous, current and persistent
    const uint totalNbExceededThresholdElements = nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u;
    const uint persistentExceededStart = nbPrevExceededThresholdElements + nbExceededThresholdElements;

    for (uint workIndex = globalThreadIdx; workIndex < totalNbExceededThresholdElements;
        workIndex += (PXG_CREATE_FORCECHANGE_BLOCK_DIM * PXG_CREATE_FORCECHANGE_GRID_DIM))
    {
        const bool hasForceChangeOrPersistent = pxgArenaLdU8(gThresholdStreamWriteable + workIndex) != 0u;

        const uint writeIndex = pxgArenaU(gExceededForceElementMask + workIndex * 4u);

        if (hasForceChangeOrPersistent)
        {
            const bool lostPair = workIndex < nbPrevExceededThresholdElements;
            const bool foundPair = (workIndex < persistentExceededStart) && !lostPair;

            PxgThresholdStreamElementWgsl pair;
            if (lostPair)
            {
                pair = pxgArenaLdThresholdStreamElementWgsl(gPrevExceededForceElements + workIndex * 40u);
            }
            else if (foundPair)
            {
                pair = pxgArenaLdThresholdStreamElementWgsl(
                    gExceededForceElements + (workIndex - nbPrevExceededThresholdElements) * 40u);
            }
            else
            {
                // persistent pair
                pair = pxgArenaLdThresholdStreamElementWgsl(
                    gPrevExceededForceElements + (workIndex - persistentExceededStart) * 40u);
            }

            PxgThresholdStreamElementWgsl tempPair;
            tempPair.shapeInteractionLo = pair.shapeInteractionLo;
            tempPair.shapeInteractionHi = pair.shapeInteractionHi;
            tempPair.nodeIndexA = pair.nodeIndexA;
            tempPair.nodeIndexB = pair.nodeIndexB;
            tempPair.normalForce = pair.normalForce;
            tempPair.accumulatedForce = lostPair ? 0.0f : pair.accumulatedForce;
            tempPair.threshold = pair.threshold;
            tempPair.pad = 0u;

            pxgArenaStThresholdStreamElementWgsl(gForceChangeElements + writeIndex * 40u, tempPair);
        }

        if (workIndex == totalNbExceededThresholdElements - 1u)
        {
            pxgArenaSetU(solverDesc + 296u, hasForceChangeOrPersistent ? (writeIndex + 1u) : writeIndex);
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void createForceChangeThresholdElements(PxgSolverCoreDesc* solverDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    uint* gExceededForceElementMask = solverDesc->thresholdStreamWriteIndex;
    PxgThresholdStreamElement* gExceededForceElements = solverDesc->exceededForceElements;
    PxgThresholdStreamElement* gPrevExceededForceElements = solverDesc->prevExceededForceElements;
    PxgThresholdStreamElement* gForceChangeElements = solverDesc->forceChangeThresholdElements;

    // we copy the original mask value to thresholdStreamWriteable in computeThresholdElementMaskIndices so it
    // corresponding with mask
    uint8_t* gThresholdStreamWriteable = solverDesc->thresholdStreamWriteable;
    const uint globalThreadIdx = gtid.x + gid.x * PXG_CREATE_FORCECHANGE_BLOCK_DIM;
    const uint nbExceededThresholdElements = solverDesc->nbExceededThresholdElements;
    const uint nbPrevExceededThresholdElements = solverDesc->nbPrevExceededThresholdElements;

    // previous, current and persistent
    const uint totalNbExceededThresholdElements = nbExceededThresholdElements + nbPrevExceededThresholdElements * 2u;
    const uint persistentExceededStart = nbPrevExceededThresholdElements + nbExceededThresholdElements;

    for (uint workIndex = globalThreadIdx; workIndex < totalNbExceededThresholdElements;
        workIndex += (PXG_CREATE_FORCECHANGE_BLOCK_DIM * PXG_CREATE_FORCECHANGE_GRID_DIM))
    {
        const bool hasForceChangeOrPersistent = gThresholdStreamWriteable[workIndex] != 0u;

        const uint writeIndex = gExceededForceElementMask[workIndex];

        if (hasForceChangeOrPersistent)
        {
            const bool lostPair = workIndex < nbPrevExceededThresholdElements;
            const bool foundPair = (workIndex < persistentExceededStart) && !lostPair;

            PxgThresholdStreamElement pair;
            if (lostPair)
            {
                pair = gPrevExceededForceElements[workIndex];
            }
            else if (foundPair)
            {
                pair = gExceededForceElements[workIndex - nbPrevExceededThresholdElements];
            }
            else
            {
                // persistent pair
                pair = gPrevExceededForceElements[workIndex - persistentExceededStart];
            }

            PxgThresholdStreamElement tempPair;
            tempPair.shapeInteraction = pair.shapeInteraction;
            tempPair.nodeIndexA = pair.nodeIndexA;
            tempPair.nodeIndexB = pair.nodeIndexB;
            tempPair.normalForce = pair.normalForce;
            tempPair.accumulatedForce = lostPair ? 0.0f : pair.accumulatedForce;
            tempPair.threshold = pair.threshold;
            tempPair.pad = 0u;

            gForceChangeElements[writeIndex] = tempPair;
        }

        if (workIndex == totalNbExceededThresholdElements - 1u)
        {
            solverDesc->nbForceChangeElements = hasForceChangeOrPersistent ? (writeIndex + 1u) : writeIndex;
        }
    }
}
#endif

// ===========================================================================
// solverMultiBlock.cu 閳?self-contained kernels (the block-solve kernels need
// the full contact/1D device mirrors and are not migrated yet)
// ===========================================================================

static const uint PXG_BATCH_SIZE = 32u;
static const uint PXG_ZERO_BODIES_BLOCK_DIM = 256u;
static const uint PXG_WRITEBACK_BLOCKS_BLOCK_DIM = 256u;
static const uint PXG_WRITE_BACK_BODIES_BLOCK_DIM = 256u;
static const uint PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_BLOCK_DIM = 256u;
static const uint PXG_DMA_CHANGED_ELEMS_BLOCK_DIM = 512u;

groupshared uint pxgZeroBodies_SharedTotalNumBodies[1];
groupshared uint pxgZeroBodies_SharedTotalNumBodiesConstraints[1];
groupshared uint pxgZeroBodies_SharedOffset[1];

groupshared uint pxgWriteBackBodies_SharedBodyStartIndex[1];
groupshared uint pxgWriteBackBodies_SharedBodyEndIndex[1];
groupshared uint pxgWriteBackBodies_SharedTotalBodyCount[1];
groupshared uint pxgWriteBackBodies_SharedOutputOffsetIndex[1];

uint pxgNextPowerOfTwo(uint x)
{
    x |= (x >> 1);
    x |= (x >> 2);
    x |= (x >> 4);
    x |= (x >> 8);
    x |= (x >> 16);
    return x + 1u;
}

bool pxgIsPowerOfTwo(uint x) { return (x & (x - 1u)) == 0u; }

// PGS: two float4s per body (linVel, angVel).
uint pxgComputeAverageBodyBatchStartIndex(uint bodyIndex, uint float4sPerBody)
{
    return float4sPerBody * (bodyIndex & (~31u)) + (bodyIndex & 31u);
}

uint pxgCountActiveSlabs(uint index, uint numSlabs, uint numSolverBodies, uint* encodedReferenceCounts)
{
    uint referenceCount = 0u;

    const uint num32Slabs = (numSlabs + 31u) / 32u; // In case more than 32 slabs are used.
    for (uint i = 0; i < num32Slabs; ++i)
    {
        const uint id = encodedReferenceCounts[index + i * numSolverBodies];
        referenceCount += pxgPopc(id);
    }

    return max(1u, referenceCount);
}

void pxgResetSlabCount(uint index, uint numSlabs, uint numSolverBodies, uint* encodedReferenceCounts)
{
    const uint num32Slabs = (numSlabs + 31u) / 32u;
    for (uint i = 0; i < num32Slabs; ++i)
    {
        encodedReferenceCounts[index + i * numSolverBodies] = 0u;
    }
}

#if PXG_WGSL
uint pxgCountActiveSlabsWgsl(uint index, uint numSlabs, uint numSolverBodies, uint encodedReferenceCounts)
{
    uint referenceCount = 0u;

    const uint num32Slabs = (numSlabs + 31u) / 32u;
    for (uint i = 0; i < num32Slabs; ++i)
    {
        const uint id = pxgArenaU(encodedReferenceCounts + (index + i * numSolverBodies) * 4u);
        referenceCount += pxgPopc(id);
    }

    return max(1u, referenceCount);
}

void pxgResetSlabCountWgsl(uint index, uint numSlabs, uint numSolverBodies, uint encodedReferenceCounts)
{
    const uint num32Slabs = (numSlabs + 31u) / 32u;
    for (uint i = 0; i < num32Slabs; ++i)
    {
        pxgArenaSetU(encodedReferenceCounts + (index + i * numSolverBodies) * 4u, 0u);
    }
}
#endif

// __shfl_xor_sync(mask, v, laneMask, width)
uint pxgShflXorWidth(uint v, uint laneMask, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return WaveShuffle(v, base + ((lane ^ laneMask) & (width - 1u)));
}

float pxgShflXorWidth(float v, uint laneMask, uint width)
{
    const uint lane = pxgLaneIndex();
    const uint base = lane & ~(width - 1u);
    return WaveShuffle(v, base + ((lane ^ laneMask) & (width - 1u)));
}

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ZeroBodies(uint constraintPrepDesc, uint sharedDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(constraintPrepDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);

    if (gtid.x == 0u)
    {
        pxgZeroBodies_SharedTotalNumBodies[0] = c.numSolverBodies * 2u;
        pxgZeroBodies_SharedTotalNumBodiesConstraints[0] =
            (c.numBatches + c.numArticBatches) * 32u * 2u * 2u;
        pxgZeroBodies_SharedOffset[0] = c.accumulatedBodyDeltaVOffset;
    }

    const uint blockStride = (PXG_ZERO_BODIES_BLOCK_DIM * PXG_RADIXSORT_GRID_DIM);

    const uint threadIndex = (gtid.x + gid.x * PXG_ZERO_BODIES_BLOCK_DIM);

    GroupMemoryBarrierWithGroupSync();

    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint motionVelocities = c.motionVelocityArray;
    const uint totalNumBodies = pxgZeroBodies_SharedTotalNumBodies[0];
    const uint totalNumBodiesConstraints = pxgZeroBodies_SharedTotalNumBodiesConstraints[0];
    const uint offset = pxgZeroBodies_SharedOffset[0];

    const float4 zero = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint a = threadIndex; a < totalNumBodies; a += blockStride)
    {
        pxgArenaStFloat4(motionVelocities + a * 16u, zero);
        pxgArenaStFloat4(bodyVelocities + (offset + a) * 16u, zero);
    }

    for (uint a = threadIndex; a < totalNumBodiesConstraints; a += blockStride)
    {
        pxgArenaStFloat4(bodyVelocities + a * 16u, zero);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void ZeroBodies(PxgSolverCoreDesc* constraintPrepDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        pxgZeroBodies_SharedTotalNumBodies[0] = constraintPrepDesc->numSolverBodies * 2u;
        pxgZeroBodies_SharedTotalNumBodiesConstraints[0] =
            (constraintPrepDesc->numBatches + constraintPrepDesc->numArticBatches) * 32u * 2u * 2u;
        pxgZeroBodies_SharedOffset[0] = constraintPrepDesc->accumulatedBodyDeltaVOffset;
    }

    const uint blockStride = (PXG_ZERO_BODIES_BLOCK_DIM * PXG_RADIXSORT_GRID_DIM);

    const uint threadIndex = (gtid.x + gid.x * PXG_ZERO_BODIES_BLOCK_DIM);

    GroupMemoryBarrierWithGroupSync();

    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    float4* motionVelocities = constraintPrepDesc->motionVelocityArray;
    const uint totalNumBodies = pxgZeroBodies_SharedTotalNumBodies[0];
    const uint totalNumBodiesConstraints = pxgZeroBodies_SharedTotalNumBodiesConstraints[0];
    const uint offset = pxgZeroBodies_SharedOffset[0];

    const float4 zero = float4(0.0f, 0.0f, 0.0f, 0.0f);
    // (1) Set all motion velocities to zero.
    // (2) Set the delta velocities in the accumulation offset to zero
    for (uint a = threadIndex; a < totalNumBodies; a += blockStride)
    {
        motionVelocities[a] = zero;
        bodyVelocities[offset + a] = zero;
    }

    // (2) Set all velocities to zero. Strictly, we only need to set the first instance of each body
    // in the solver to 0 but, for now, we'll just initialize them all to zero...
    for (uint a = threadIndex; a < totalNumBodiesConstraints; a += blockStride)
    {
        bodyVelocities[a] = zero;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void writeBackBodies(uint constraintPrepDesc, uint sharedDesc, uint islandIndex, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(constraintPrepDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);

    if (gtid.x == 0u)
    {
        const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool + islandIndex * 88u);
        pxgWriteBackBodies_SharedBodyStartIndex[0] = island.mBodyStartIndex;
        pxgWriteBackBodies_SharedTotalBodyCount[0] = c.numSolverBodies;
        pxgWriteBackBodies_SharedBodyEndIndex[0] = c.numSolverBodies;
        pxgWriteBackBodies_SharedOutputOffsetIndex[0] = s.base.deltaOutOffset;
    }
    GroupMemoryBarrierWithGroupSync();

    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint motionVelocities = c.motionVelocityArray;
    const uint bodyStartIndex = pxgWriteBackBodies_SharedBodyStartIndex[0];
    const uint bodyEndIndex = pxgWriteBackBodies_SharedBodyEndIndex[0];
    const uint totalBodyCount = pxgWriteBackBodies_SharedTotalBodyCount[0];
    const uint outputOffsetIndex = pxgWriteBackBodies_SharedOutputOffsetIndex[0];

    const uint threadIndex = (gtid.x + gid.x * PXG_WRITE_BACK_BODIES_BLOCK_DIM);

    const uint a = threadIndex + bodyStartIndex;
    if (a < bodyEndIndex)
    {
        pxgArenaStFloat4(motionVelocities + a * 16u, pxgArenaLdFloat4(bodyVelocities + (a + outputOffsetIndex) * 16u));
        pxgArenaStFloat4(motionVelocities + (a + totalBodyCount) * 16u,
            pxgArenaLdFloat4(bodyVelocities + (a + outputOffsetIndex + totalBodyCount) * 16u));
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void writeBackBodies(PxgSolverCoreDesc* constraintPrepDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint islandIndex, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const PxgIslandContext island = constraintPrepDesc->islandContextPool[islandIndex];
        pxgWriteBackBodies_SharedBodyStartIndex[0] = island.mBodyStartIndex;
        pxgWriteBackBodies_SharedTotalBodyCount[0] = constraintPrepDesc->numSolverBodies;
        pxgWriteBackBodies_SharedBodyEndIndex[0] = constraintPrepDesc->numSolverBodies;
        pxgWriteBackBodies_SharedOutputOffsetIndex[0] = sharedDesc->deltaOutOffset;
    }
    GroupMemoryBarrierWithGroupSync();

    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    float4* motionVelocities = constraintPrepDesc->motionVelocityArray;
    const uint bodyStartIndex = pxgWriteBackBodies_SharedBodyStartIndex[0];
    const uint bodyEndIndex = pxgWriteBackBodies_SharedBodyEndIndex[0];
    const uint totalBodyCount = pxgWriteBackBodies_SharedTotalBodyCount[0];
    const uint outputOffsetIndex = pxgWriteBackBodies_SharedOutputOffsetIndex[0];

    const uint threadIndex = (gtid.x + gid.x * PXG_WRITE_BACK_BODIES_BLOCK_DIM);

    const uint a = threadIndex + bodyStartIndex;
    if (a < bodyEndIndex)
    {
        motionVelocities[a] = bodyVelocities[a + outputOffsetIndex]; // Linear velocity
        motionVelocities[a + totalBodyCount] = bodyVelocities[a + outputOffsetIndex + totalBodyCount]; // Angular velocity
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeAverageSolverBodyVelocity(uint solverDesc, uint sharedDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool);

    // we need to fill in the writeIndex for the solver body data
    const uint solverReferences = c.solverBodyReferences;
    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;

    const uint encodedReferenceCount = s.iterativeData.solverEncodedReferenceCount;
    const uint totalBodyCount = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint numSlabs = pxgWgUniform(c.numSlabs);
    const uint numBatches = c.numBatches;
    const uint numArticBatches = c.numArticBatches;
    const uint deltaVOffset = c.accumulatedBodyDeltaVOffset;

    const uint averageOutputOffsets = (numBatches + numArticBatches) * PXG_BATCH_SIZE * 2u * 2u;

    const uint numThreadsPerBody = min(pxgIsPowerOfTwo(numSlabs) ? numSlabs : pxgNextPowerOfTwo(numSlabs), 32u);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint laneIdx = gtid.x & 31u;
    const uint warpInGroup = gtid.x >> 5u;
    const uint warpIndex = (gid.x * (PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_BLOCK_DIM / 32u) + warpInGroup);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = laneIdx & (numThreadsPerBody - 1u);
    const uint subWarpIndex = laneIdx / numThreadsPerBody;

    const uint bodyInWarp = laneIdx / numThreadsPerBody;

    const uint hiBit = (subWarpIndex + 1u) * numThreadsPerBody;
    const uint maskHigh = hiBit >= 32u ? 0xFFFFFFFFu : ((1u << hiBit) - 1u);
    const uint maskLow = ((1u << ((subWarpIndex)*numThreadsPerBody)) - 1u);
    const uint mask = maskHigh - maskLow;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    float4 linDelta = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angDelta = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lastLinearVel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lastAngularVel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint outputBody = 0u;
    bool hasRef = false;

    if (bodyId < totalBodyCount)
    {
        outputBody = deltaVOffset + bodyId + bodyOffset;

        // Store linear and angular velocity!!!
        lastLinearVel = pxgArenaLdFloat4(bodyVelocities + outputBody * 16u);
        lastAngularVel = pxgArenaLdFloat4(bodyVelocities + (outputBody + totalBodyCount + bodyOffset) * 16u);

        // get out velocity for the correponding body in a slab and put on weight to calculate the final velocity
        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = bodyId * numSlabs + b;
            const PxgSolverReferences reference = pxgArenaLdSolverReferences(solverReferences + bodyIndex * 4u);

            const uint remappedBodyIndex = reference.mRemappedBodyIndex;

            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                // Outputs are grouped into little clusters of 32...
                const uint velIndex = averageOutputOffsets + pxgComputeAverageBodyBatchStartIndex(bodyIndex, 2u);

                const float4 curLinearDeltaV = pxgArenaLdFloat4(bodyVelocities + velIndex * 16u);
                const float4 curAngularDeltaV = pxgArenaLdFloat4(bodyVelocities + (velIndex + 32u) * 16u);

                const float4 lDelta = curLinearDeltaV - lastLinearVel;
                const float4 aDelta = curAngularDeltaV - lastAngularVel;

                linDelta += lDelta;
                angDelta += aDelta;
                hasRef = true;
            }
        }
    }

    // Run reduction and ballot in uniform warp control flow across all sub-warp slab counts.
    for (uint reductionRadius = numThreadsPerBody >> 1; reductionRadius > 0u; reductionRadius >>= 1)
    {
        linDelta.x += pxgShflXorWidthWgsl(linDelta.x, reductionRadius, numThreadsPerBody);
        linDelta.y += pxgShflXorWidthWgsl(linDelta.y, reductionRadius, numThreadsPerBody);
        linDelta.z += pxgShflXorWidthWgsl(linDelta.z, reductionRadius, numThreadsPerBody);

        angDelta.x += pxgShflXorWidthWgsl(angDelta.x, reductionRadius, numThreadsPerBody);
        angDelta.y += pxgShflXorWidthWgsl(angDelta.y, reductionRadius, numThreadsPerBody);
        angDelta.z += pxgShflXorWidthWgsl(angDelta.z, reductionRadius, numThreadsPerBody);
    }

    const uint refBallot = pxgBallot(hasRef);
    const bool hasRefAny =
        numThreadsPerBody == 1u ? hasRef : ((refBallot & mask) != 0u);

    if (bodyId < totalBodyCount && hasRefAny && threadIdInWorkUnit == 0u)
    {
        // Counting the number of active slabs
        const uint numDynamicBodies = island.mBodyCount;
        const uint numArticulations = island.mArticulationCount;
        const uint numTotalBodies = bodyOffset + numDynamicBodies + numArticulations;

        const uint referenceCount = pxgCountActiveSlabsWgsl(bodyOffset + bodyId, c.numSlabs,
            numTotalBodies, encodedReferenceCount);
        const float recipRefs = 1.0f / float(referenceCount);

        linDelta = linDelta * recipRefs;
        angDelta = angDelta * recipRefs;

        // Resetting rigid body reference count
        pxgResetSlabCountWgsl(bodyOffset + bodyId, c.numSlabs, numTotalBodies, encodedReferenceCount);

        // Store linear and angular velocity!!!
        pxgArenaStFloat4(bodyVelocities + outputBody * 16u, lastLinearVel + linDelta);
        pxgArenaStFloat4(bodyVelocities + (outputBody + totalBodyCount + bodyOffset) * 16u,
            lastAngularVel + angDelta);
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void computeAverageSolverBodyVelocity(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    // we need to fill in the writeIndex for the solver body data
    PxgSolverReferences* solverReferences = solverDesc->solverBodyReferences;
    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;

    uint* encodedReferenceCount = sharedDesc->iterativeData.solverEncodedReferenceCount;
    const uint totalBodyCount = solverDesc->islandContextPool->mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = solverDesc->islandContextPool->mBodyStartIndex;
    const uint numSlabs = solverDesc->numSlabs;
    const uint numBatches = solverDesc->numBatches;
    const uint numArticBatches = solverDesc->numArticBatches;
    const uint deltaVOffset = solverDesc->accumulatedBodyDeltaVOffset;

    const uint averageOutputOffsets = (numBatches + numArticBatches) * PXG_BATCH_SIZE * 2u * 2u;

    const uint numThreadsPerBody = min(pxgIsPowerOfTwo(numSlabs) ? numSlabs : pxgNextPowerOfTwo(numSlabs), 32u);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint warpIndex = (gid.x * (PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_BLOCK_DIM / 32u) + gtid.y);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = gtid.x & (numThreadsPerBody - 1u);
    const uint subWarpIndex = gtid.x / numThreadsPerBody;

    const uint bodyInWarp = gtid.x / numThreadsPerBody;

    const uint hiBit = (subWarpIndex + 1u) * numThreadsPerBody;
    const uint maskHigh = hiBit >= 32u ? 0xFFFFFFFFu : ((1u << hiBit) - 1u);
    const uint maskLow = ((1u << ((subWarpIndex)*numThreadsPerBody)) - 1u);
    const uint mask = maskHigh - maskLow;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    float4 linDelta = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 angDelta = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lastLinearVel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 lastAngularVel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint outputBody = 0u;
    bool hasRef = false;

    if (bodyId < totalBodyCount)
    {
        outputBody = deltaVOffset + bodyId + bodyOffset;

        // Store linear and angular velocity!!!
        lastLinearVel = bodyVelocities[outputBody];
        lastAngularVel = bodyVelocities[outputBody + totalBodyCount + bodyOffset];

        // get out velocity for the correponding body in a slab and put on weight to calculate the final velocity
        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = bodyId * numSlabs + b;
            const PxgSolverReferences reference = solverReferences[bodyIndex];

            const uint remappedBodyIndex = reference.mRemappedBodyIndex;

            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                // Outputs are grouped into little clusters of 32...
                const uint velIndex = averageOutputOffsets + pxgComputeAverageBodyBatchStartIndex(bodyIndex, 2u);

                const float4 curLinearDeltaV = bodyVelocities[velIndex];
                const float4 curAngularDeltaV = bodyVelocities[velIndex + 32u];

                const float4 lDelta = curLinearDeltaV - lastLinearVel;
                const float4 aDelta = curAngularDeltaV - lastAngularVel;

                linDelta += lDelta;
                angDelta += aDelta;
                hasRef = true;
            }
        }
    }

    // Run reduction and ballot in uniform warp control flow across all sub-warp slab counts.
    for (uint reductionRadius = numThreadsPerBody >> 1; reductionRadius > 0u; reductionRadius >>= 1)
    {
        linDelta.x += pxgShflXorWidth(linDelta.x, reductionRadius, numThreadsPerBody);
        linDelta.y += pxgShflXorWidth(linDelta.y, reductionRadius, numThreadsPerBody);
        linDelta.z += pxgShflXorWidth(linDelta.z, reductionRadius, numThreadsPerBody);

        angDelta.x += pxgShflXorWidth(angDelta.x, reductionRadius, numThreadsPerBody);
        angDelta.y += pxgShflXorWidth(angDelta.y, reductionRadius, numThreadsPerBody);
        angDelta.z += pxgShflXorWidth(angDelta.z, reductionRadius, numThreadsPerBody);
    }

    const uint refBallot = pxgBallot(hasRef);
    const bool hasRefAny =
        numThreadsPerBody == 1u ? hasRef : ((refBallot & mask) != 0u);

    if (bodyId < totalBodyCount && hasRefAny && threadIdInWorkUnit == 0u)
    {
        // Counting the number of active slabs
        const uint numDynamicBodies = solverDesc->islandContextPool->mBodyCount;
        const uint numArticulations = solverDesc->islandContextPool->mArticulationCount;
        const uint numTotalBodies = bodyOffset + numDynamicBodies + numArticulations;

        const uint referenceCount = pxgCountActiveSlabs(bodyOffset + bodyId, solverDesc->numSlabs,
            numTotalBodies, encodedReferenceCount);
        const float recipRefs = 1.0f / float(referenceCount);

        linDelta = linDelta * recipRefs;
        angDelta = angDelta * recipRefs;

        // Resetting rigid body reference count
        pxgResetSlabCount(bodyOffset + bodyId, solverDesc->numSlabs, numTotalBodies, encodedReferenceCount);

        // Store linear and angular velocity!!!
        bodyVelocities[outputBody] = lastLinearVel + linDelta;
        bodyVelocities[outputBody + totalBodyCount + bodyOffset] = lastAngularVel + angDelta;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void propagateSolverBodyVelocity(uint solverDesc, uint sharedDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool);

    // we need to fill in the writeIndex for the solver body data
    const uint solverReferences = c.solverBodyReferences;
    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint totalBodyCount = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint numSlabs = c.numSlabs;
    const uint deltaVOffset = c.accumulatedBodyDeltaVOffset;

    // This identifies which warp a specific thread is in
    const uint threadIndex = (gtid.x + gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_BLOCK_DIM);

    const uint numThreadsPerBody = min(pxgIsPowerOfTwo(numSlabs) ? numSlabs : pxgNextPowerOfTwo(numSlabs), 32u);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint warpIndex = threadIndex / PXG_WARP_SIZE;
    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = gtid.x & (numThreadsPerBody - 1u);
    const uint bodyInWarp = (gtid.x & 31u) / numThreadsPerBody;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    if (bodyId < totalBodyCount)
    {
        const uint outputBody = deltaVOffset + bodyId + bodyOffset;

        // Store linear and angular velocity!!!
        float4 linVel = pxgArenaLdFloat4(bodyVelocities + outputBody * 16u);
        const float4 angVel = pxgArenaLdFloat4(bodyVelocities + (outputBody + totalBodyCount + bodyOffset) * 16u);
        linVel.w = 0.0f;

        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = (bodyId)*numSlabs + b;

            const PxgSolverReferences reference = pxgArenaLdSolverReferences(solverReferences + bodyIndex * 4u);
            const uint remappedBodyIndex = reference.mRemappedBodyIndex;
            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                const uint velIndex = remappedBodyIndex;
                pxgArenaStFloat4(bodyVelocities + velIndex * 16u, linVel);
                pxgArenaStFloat4(bodyVelocities + (velIndex + 32u) * 16u, angVel);
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void propagateSolverBodyVelocity(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    // we need to fill in the writeIndex for the solver body data
    PxgSolverReferences* solverReferences = solverDesc->solverBodyReferences;
    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    const uint totalBodyCount = solverDesc->islandContextPool->mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = solverDesc->islandContextPool->mBodyStartIndex;
    const uint numSlabs = solverDesc->numSlabs;
    const uint deltaVOffset = solverDesc->accumulatedBodyDeltaVOffset;

    // This identifies which warp a specific thread is in
    const uint threadIndex = (gtid.x + gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_BLOCK_DIM);

    const uint numThreadsPerBody = min(pxgIsPowerOfTwo(numSlabs) ? numSlabs : pxgNextPowerOfTwo(numSlabs), 32u);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint warpIndex = threadIndex / PXG_WARP_SIZE;
    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = gtid.x & (numThreadsPerBody - 1u);
    const uint bodyInWarp = (gtid.x & 31u) / numThreadsPerBody;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    if (bodyId < totalBodyCount)
    {
        const uint outputBody = deltaVOffset + bodyId + bodyOffset;

        // Store linear and angular velocity!!!
        float4 linVel = bodyVelocities[outputBody];
        const float4 angVel = bodyVelocities[outputBody + totalBodyCount + bodyOffset];
        linVel.w = 0.0f;

        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = (bodyId)*numSlabs + b;

            const PxgSolverReferences reference = solverReferences[bodyIndex];
            const uint remappedBodyIndex = reference.mRemappedBodyIndex;
            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                const uint velIndex = remappedBodyIndex;
                bodyVelocities[velIndex] = linVel;
                bodyVelocities[velIndex + 32u] = angVel;
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(512, 1, 1)]
void dmaBackChangedElems(uint solverDesc, uint hostChangedElems, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const uint changeElems = c.forceChangeThresholdElements;
    const uint nbElemsChanges = c.nbForceChangeElements;

    const uint nbThreadsRequired = (40u * nbElemsChanges) / 4u; // sizeof(ThresholdStreamElement) / sizeof(PxU32)

    const uint globalThreadIdx = gtid.x + gid.x * PXG_DMA_CHANGED_ELEMS_BLOCK_DIM;

    for (uint i = globalThreadIdx; i < nbThreadsRequired; i += PXG_DMA_CHANGED_ELEMS_BLOCK_DIM * PXG_RADIXSORT_GRID_DIM)
    {
        pxgArenaSetU(hostChangedElems + i * 4u, pxgArenaU(changeElems + i * 4u));
    }
}
#else
[shader("compute")]
[numthreads(512, 1, 1)]
void dmaBackChangedElems(PxgSolverCoreDesc* solverDesc, PxgThresholdStreamElement* hostChangedElems,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgThresholdStreamElement* changeElems = solverDesc->forceChangeThresholdElements;
    const uint nbElemsChanges = solverDesc->nbForceChangeElements;

    const uint nbThreadsRequired = (40u * nbElemsChanges) / 4u; // sizeof(ThresholdStreamElement) / sizeof(PxU32)

    uint* src = (uint*)(changeElems);
    uint* dst = (uint*)(hostChangedElems);

    const uint globalThreadIdx = gtid.x + gid.x * PXG_DMA_CHANGED_ELEMS_BLOCK_DIM;

    for (uint i = globalThreadIdx; i < nbThreadsRequired; i += PXG_DMA_CHANGED_ELEMS_BLOCK_DIM * PXG_RADIXSORT_GRID_DIM)
    {
        dst[i] = src[i];
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void propagateStaticSolverBodyVelocities(uint solverDesc, uint sharedDesc, uint islandIndex,
    uint nbStaticSlabs, uint maxStaticPartitions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescPGSWgsl s = pxgArenaLdSolverSharedDescPGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool + islandIndex * 88u);
    const PxgIterativeSolveDataWgsl iterativeData = s.iterativeData;

    const uint bodyVelocities = iterativeData.solverBodyVelPool;
    const uint bodyOutVelocities = iterativeData.tempStaticBodyOutputPool;
    const uint numDynamicBodies = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint deltaVOffset = c.accumulatedBodyDeltaVOffset;
    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;

    // PXG_SOLVE_BLOCK_PARTITION_BLOCK_DIM = 64u
    const uint globalThreadIdx = (gtid.x + gid.x * 64u);

    uint contactCount = 0u;
    uint jointCount = 0u;

    if (globalThreadIdx < numDynamicBodies)
    {
        contactCount = pxgArenaU(c.mRigidStaticContactCounts + globalThreadIdx * 4u);
        jointCount = pxgArenaU(c.mRigidStaticJointCounts + globalThreadIdx * 4u);

        if (contactCount != 0u || jointCount != 0u)
        {
            const uint maxOutputs = max(contactCount, jointCount);

            // We have velocity changes we need to propagate!
            const uint outputBody = deltaVOffset + globalThreadIdx + bodyOffset;

            float scale = 0.0f;
            float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = 0, index = globalThreadIdx; i < maxOutputs;
                i += maxStaticPartitions, index += totalBodiesIncKinematics * 2u, scale += 1.0f)
            {
                // We have velocity changes we need to propagate!
                vel0 += pxgArenaLdFloat4(bodyOutVelocities + index * 16u);
                vel1 += pxgArenaLdFloat4(bodyOutVelocities + (index + totalBodiesIncKinematics) * 16u);
            }

            scale = 1.0f / scale;

            pxgArenaStFloat4(bodyVelocities + outputBody * 16u, vel0 * scale);
            pxgArenaStFloat4(bodyVelocities + (outputBody + totalBodiesIncKinematics) * 16u, vel1 * scale);
        }
    }
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void propagateStaticSolverBodyVelocities(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescPGS* sharedDesc,
    uint islandIndex, uint nbStaticSlabs, uint maxStaticPartitions,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgIslandContext island = solverDesc->islandContextPool[islandIndex];
    PxgIterativeSolveData iterativeData = sharedDesc->iterativeData;

    float4* bodyVelocities = iterativeData.solverBodyVelPool;
    float4* bodyOutVelocities = iterativeData.tempStaticBodyOutputPool;
    const uint numDynamicBodies = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint deltaVOffset = solverDesc->accumulatedBodyDeltaVOffset;
    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;

    // PXG_SOLVE_BLOCK_PARTITION_BLOCK_DIM = 64u
    const uint globalThreadIdx = (gtid.x + gid.x * 64u);

    uint contactCount = 0u;
    uint jointCount = 0u;

    if (globalThreadIdx < numDynamicBodies)
    {
        contactCount = solverDesc->mRigidStaticContactCounts[globalThreadIdx];
        jointCount = solverDesc->mRigidStaticJointCounts[globalThreadIdx];

        if (contactCount != 0u || jointCount != 0u)
        {
            const uint maxOutputs = max(contactCount, jointCount);

            // We have velocity changes we need to propagate!
            const uint outputBody = deltaVOffset + globalThreadIdx + bodyOffset;

            float scale = 0.0f;
            float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = 0, index = globalThreadIdx; i < maxOutputs;
                i += maxStaticPartitions, index += totalBodiesIncKinematics * 2u, scale += 1.0f)
            {
                // We have velocity changes we need to propagate!
                vel0 += bodyOutVelocities[index];
                vel1 += bodyOutVelocities[index + totalBodiesIncKinematics];
            }

            scale = 1.0f / scale;

            bodyVelocities[outputBody] = vel0 * scale;
            bodyVelocities[outputBody + totalBodiesIncKinematics] = vel1 * scale;
        }
    }
}
#endif

// ===========================================================================
// solverMultiBlockTGS.cu 閳?self-contained kernels (the block-solve kernels
// need the full contact/1D device mirrors and are not migrated yet)
// ===========================================================================

static const uint PXG_ZERO_BODIES_TGS_BLOCK_DIM = 256u;
static const uint PXG_ZERO_BODIES_TGS_GRID_DIM = 64u;
static const uint PXG_WRITE_BACK_BODIES_TGS_GRID_DIM = 64u;
static const uint PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_X = 32u;
static const uint PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y = 8u;
static const uint PXG_SOLVE_BLOCK_PARTITION_BLOCK_DIM = 64u;
static const uint PXG_WRITE_BACK_BODIES_TGS_BLOCK_DIM = 256u;
static const uint PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM = 256u;
static const uint PXG_INITIALIZE_SOLVER_VELOCITIES_TGS_BLOCK_DIM = 256u;
static const uint PXG_APPLY_TGS_SUBSTEP_GRAVITY_BLOCK_DIM = 256u;
static const uint PXG_PROPAGATE_STATIC_SOLVER_BODY_VELOCITIES_TGS_BLOCK_DIM = 64u;

// ComputeAverageBodyOutputIndex: three float4 per body (linVel, angVel, delta).
uint pxgComputeAverageBodyOutputIndex(uint bodyIndex)
{
    return 3u * (bodyIndex & (~31u)) + (bodyIndex & 31u);
}

float pxgDot4(float4 x, float4 y) { return x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w; }

// PxMat33::getInverse() / getDeterminant()
float pxgMat33Determinant(PxgMat33 m)
{
    return pxgDot(m.column0, pxgCross(m.column1, m.column2));
}

PxgMat33 pxgMat33GetInverse(PxgMat33 m)
{
    const float det = pxgMat33Determinant(m);
    if (det == 0.0f)
        return pxgMat33Identity();

    const float invDet = 1.0f / det;
    PxgMat33 inverse;
    inverse.column0.x = invDet * (m.column1.y * m.column2.z - m.column2.y * m.column1.z);
    inverse.column0.y = invDet * -(m.column0.y * m.column2.z - m.column2.y * m.column0.z);
    inverse.column0.z = invDet * (m.column0.y * m.column1.z - m.column0.z * m.column1.y);

    inverse.column1.x = invDet * -(m.column1.x * m.column2.z - m.column1.z * m.column2.x);
    inverse.column1.y = invDet * (m.column0.x * m.column2.z - m.column0.z * m.column2.x);
    inverse.column1.z = invDet * -(m.column0.x * m.column1.z - m.column0.z * m.column1.x);

    inverse.column2.x = invDet * (m.column1.x * m.column2.y - m.column1.y * m.column2.x);
    inverse.column2.y = invDet * -(m.column0.x * m.column2.y - m.column0.y * m.column2.x);
    inverse.column2.z = invDet * (m.column0.x * m.column1.y - m.column1.x * m.column0.y);

    return inverse;
}

// numThreadsPerBody = min(isPowerOfTwo(numSlabs) ? numSlabs : nextPowerOfTwo(numSlabs), 32)
uint pxgNumThreadsPerBody(uint numSlabs)
{
    return min(pxgIsPowerOfTwo(numSlabs) ? numSlabs : pxgNextPowerOfTwo(numSlabs), 32u);
}

groupshared uint pxgZeroBodiesTGS_SharedTotalNumBodies[1];
groupshared uint pxgZeroBodiesTGS_SharedTotalNumBodiesConstraints[1];

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void ZeroBodiesTGS(uint constraintPrepDesc, uint sharedDesc, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(constraintPrepDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);

    // The reference count used to be reset in this kernel; it is now
    // initialized immediately after allocation.
    if (gtid.x == 0u)
    {
        pxgZeroBodiesTGS_SharedTotalNumBodies[0] = c.numSolverBodies * 2u;
        pxgZeroBodiesTGS_SharedTotalNumBodiesConstraints[0] =
            (c.numArticBatches + c.numBatches) * 32u * 3u * 2u + c.numSolverBodies * 3u;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint motionVelocities = c.motionVelocityArray;
    const uint totalNumBodies = pxgZeroBodiesTGS_SharedTotalNumBodies[0];
    const uint totalNumBodiesConstraints = pxgZeroBodiesTGS_SharedTotalNumBodiesConstraints[0];

    const uint blockStride = (PXG_ZERO_BODIES_TGS_BLOCK_DIM * PXG_ZERO_BODIES_TGS_GRID_DIM);
    const uint threadIndex = (gtid.x + gid.x * PXG_ZERO_BODIES_TGS_BLOCK_DIM);

    const float4 zero = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint a = threadIndex; a < totalNumBodies; a += blockStride)
    {
        pxgArenaStFloat4(motionVelocities + a * 16u, zero);
    }

    for (uint a = threadIndex; a < totalNumBodiesConstraints; a += blockStride)
    {
        pxgArenaStFloat4(bodyVelocities + a * 16u, zero);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void ZeroBodiesTGS(PxgSolverCoreDesc* constraintPrepDesc, PxgSolverSharedDescTGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    // The reference count used to be reset in this kernel; it is now
    // initialized immediately after allocation.
    if (gtid.x == 0u)
    {
        pxgZeroBodiesTGS_SharedTotalNumBodies[0] = constraintPrepDesc->numSolverBodies * 2u;
        pxgZeroBodiesTGS_SharedTotalNumBodiesConstraints[0] =
            (constraintPrepDesc->numArticBatches + constraintPrepDesc->numBatches) * 32u * 3u * 2u +
            constraintPrepDesc->numSolverBodies * 3u;
    }

    GroupMemoryBarrierWithGroupSync();

    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    float4* motionVelocities = constraintPrepDesc->motionVelocityArray;
    const uint totalNumBodies = pxgZeroBodiesTGS_SharedTotalNumBodies[0];
    const uint totalNumBodiesConstraints = pxgZeroBodiesTGS_SharedTotalNumBodiesConstraints[0];

    const uint blockStride = (PXG_ZERO_BODIES_TGS_BLOCK_DIM * PXG_ZERO_BODIES_TGS_GRID_DIM);
    const uint threadIndex = (gtid.x + gid.x * PXG_ZERO_BODIES_TGS_BLOCK_DIM);

    const float4 zero = float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint a = threadIndex; a < totalNumBodies; a += blockStride)
    {
        motionVelocities[a] = zero;
    }

    for (uint a = threadIndex; a < totalNumBodiesConstraints; a += blockStride)
    {
        bodyVelocities[a] = zero;
    }
}
#endif

groupshared uint pxgWriteBackBodiesTGS_SharedBodyOffset[1];
groupshared uint pxgWriteBackBodiesTGS_SharedNumDynamicBodies[1];

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void writeBackBodiesTGS(uint solverCoreDesc, uint sharedDesc, uint islandIndex, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);

    if (gtid.x == 0u)
    {
        const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool + islandIndex * 88u);
        pxgWriteBackBodiesTGS_SharedBodyOffset[0] = island.mBodyStartIndex;
        pxgWriteBackBodiesTGS_SharedNumDynamicBodies[0] = island.mBodyCount;
    }

    GroupMemoryBarrierWithGroupSync();

    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint motionVelocities = c.motionVelocityArray;
    const uint bodyOffset = pxgWriteBackBodiesTGS_SharedBodyOffset[0];
    const uint numDynamicBodies = pxgWriteBackBodiesTGS_SharedNumDynamicBodies[0];

    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;
    const uint outputOffset = c.accumulatedBodyDeltaVOffset;
    const float invDt = s.base.invDtF32;

    const uint threadIndex = (gtid.x + gid.x * PXG_WRITE_BACK_BODIES_TGS_BLOCK_DIM);

    const uint a = threadIndex;
    if (a < numDynamicBodies)
    {
        const float4 vel1 =
            pxgArenaLdFloat4(bodyVelocities + (bodyOffset + outputOffset + a + totalBodiesIncKinematics) * 16u);
        const float4 vel2 = pxgArenaLdFloat4(
            bodyVelocities + (bodyOffset + outputOffset + a + totalBodiesIncKinematics + totalBodiesIncKinematics) * 16u);

        pxgArenaStFloat4(motionVelocities + (a + bodyOffset) * 16u, float4(vel1.z, vel1.w, vel2.x, 0.0f) * invDt);
        pxgArenaStFloat4(motionVelocities + (a + bodyOffset + totalBodiesIncKinematics) * 16u,
            float4(vel2.y, vel2.z, vel2.w, 0.0f) * invDt);
    }
}
#else
[shader("compute")]
[numthreads(256, 1, 1)]
void writeBackBodiesTGS(PxgSolverCoreDesc* solverCoreDesc, PxgSolverSharedDescTGS* sharedDesc,
    uint islandIndex, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const PxgIslandContext island = solverCoreDesc->islandContextPool[islandIndex];
        pxgWriteBackBodiesTGS_SharedBodyOffset[0] = island.mBodyStartIndex;
        pxgWriteBackBodiesTGS_SharedNumDynamicBodies[0] = island.mBodyCount;
    }

    GroupMemoryBarrierWithGroupSync();

    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    float4* motionVelocities = solverCoreDesc->motionVelocityArray;
    const uint bodyOffset = pxgWriteBackBodiesTGS_SharedBodyOffset[0];
    const uint numDynamicBodies = pxgWriteBackBodiesTGS_SharedNumDynamicBodies[0];

    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;
    const float invDt = sharedDesc->invDtF32;

    const uint threadIndex = (gtid.x + gid.x * PXG_WRITE_BACK_BODIES_TGS_BLOCK_DIM);

    const uint a = threadIndex;
    if (a < numDynamicBodies)
    {
        const float4 vel1 = bodyVelocities[bodyOffset + outputOffset + a + totalBodiesIncKinematics];
        const float4 vel2 = bodyVelocities[bodyOffset + outputOffset + a + totalBodiesIncKinematics +
            totalBodiesIncKinematics];

        motionVelocities[a + bodyOffset] = float4(vel1.z, vel1.w, vel2.x, 0.0f) * invDt;
        motionVelocities[a + bodyOffset + totalBodiesIncKinematics] = float4(vel2.y, vel2.z, vel2.w, 0.0f) * invDt;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(256, 1, 1)]
void computeAverageSolverBodyVelocityTGS(uint solverDesc, uint sharedDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool);

    const uint solverReferences = c.solverBodyReferences;
    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;

    const uint encodedReferenceCount = s.iterativeData.solverEncodedReferenceCount;

    const uint numDynamicBodies = island.mBodyCount; // nbBodies minus offset!
    const uint numSlabs = pxgWgUniform(c.numSlabs);
    const uint numBatches = c.numBatches;
    const uint numArticBatches = c.numArticBatches;
    const uint bodyOffset = island.mBodyStartIndex;

    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;
    const uint averageOutputOffsets = (numArticBatches + numBatches) * PXG_BATCH_SIZE * 3u * 2u;

    const uint laneIdx = gtid.x & 31u;
    const uint warpInGroup = gtid.x >> 5u;
    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + warpInGroup;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = laneIdx & (numThreadsPerBody - 1u);
    const uint subWarpIndex = laneIdx / numThreadsPerBody;
    const uint bodyInWarp = laneIdx / numThreadsPerBody;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = c.accumulatedBodyDeltaVOffset;

    const uint hiBit = (subWarpIndex + 1u) * numThreadsPerBody;
    const uint maskHigh = hiBit >= 32u ? 0xFFFFFFFFu : ((1u << hiBit) - 1u);
    const uint maskLow = ((1u << (subWarpIndex * numThreadsPerBody)) - 1u);
    const uint mask = maskHigh - maskLow;

    float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 curVel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 curVel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool hasRef = false;

    if (bodyId < numDynamicBodies)
    {
        vel0 = pxgArenaLdFloat4(bodyVelocities + (bodyOffset + outputOffset + bodyId) * 16u);
        vel1 = pxgArenaLdFloat4(bodyVelocities + (bodyOffset + outputOffset + bodyId + totalBodiesIncKinematics) * 16u);

        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = bodyId * numSlabs + b;
            const PxgSolverReferences reference = pxgArenaLdSolverReferences(solverReferences + bodyIndex * 4u);
            const uint remappedBodyIndex = reference.mRemappedBodyIndex;

            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                const uint velIndex = averageOutputOffsets + pxgComputeAverageBodyOutputIndex(bodyIndex);

                const float4 delta0 = pxgArenaLdFloat4(bodyVelocities + velIndex * 16u) - vel0;
                float4 delta1 = pxgArenaLdFloat4(bodyVelocities + (velIndex + 32u) * 16u);
                delta1.x -= vel1.x;
                delta1.y -= vel1.y;

                curVel0 += delta0;
                curVel1.x += delta1.x;
                curVel1.y += delta1.y;

                hasRef = true;
            }
        }
    }

    // Reduction across the sub-warp in uniform warp control flow.
    for (uint reductionRadius = numThreadsPerBody >> 1; reductionRadius > 0u; reductionRadius >>= 1)
    {
        curVel0.x += pxgShflXorWidthWgsl(curVel0.x, reductionRadius, numThreadsPerBody);
        curVel0.y += pxgShflXorWidthWgsl(curVel0.y, reductionRadius, numThreadsPerBody);
        curVel0.z += pxgShflXorWidthWgsl(curVel0.z, reductionRadius, numThreadsPerBody);
        curVel0.w += pxgShflXorWidthWgsl(curVel0.w, reductionRadius, numThreadsPerBody);

        curVel1.x += pxgShflXorWidthWgsl(curVel1.x, reductionRadius, numThreadsPerBody);
        curVel1.y += pxgShflXorWidthWgsl(curVel1.y, reductionRadius, numThreadsPerBody);
    }

    const uint refBallot = pxgBallot(hasRef);
    const bool hasRefAny =
        numThreadsPerBody == 1u ? hasRef : ((refBallot & mask) != 0u);

    if (bodyId < numDynamicBodies && hasRefAny && threadIdInWorkUnit == 0u)
    {
        const uint numTotalBodies = bodyOffset + numDynamicBodies + island.mArticulationCount;
        const uint referenceCount =
            pxgCountActiveSlabsWgsl(bodyOffset + bodyId, c.numSlabs, numTotalBodies, encodedReferenceCount);
        const float recipRefs = 1.0f / float(referenceCount);

        curVel0 = curVel0 * recipRefs;
        curVel1.x = curVel1.x * recipRefs;
        curVel1.y = curVel1.y * recipRefs;

        // Resetting rigid body reference count
        pxgResetSlabCountWgsl(bodyOffset + bodyId, c.numSlabs, numTotalBodies, encodedReferenceCount);

        curVel0 += vel0;
        curVel1 += vel1;

        // Only write out when there were references; otherwise
        // initializeSolverVelocitiesTGS already set these.
        pxgArenaStFloat4(bodyVelocities + (bodyOffset + outputOffset + bodyId) * 16u, curVel0);
        pxgArenaStFloat4(bodyVelocities + (bodyOffset + outputOffset + bodyId + totalBodiesIncKinematics) * 16u,
            curVel1);
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void computeAverageSolverBodyVelocityTGS(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescTGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgSolverReferences* solverReferences = solverDesc->solverBodyReferences;
    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;

    uint* encodedReferenceCount = sharedDesc->iterativeData.solverEncodedReferenceCount;

    const uint numDynamicBodies = solverDesc->islandContextPool->mBodyCount; // nbBodies minus offset!
    const uint numSlabs = solverDesc->numSlabs;
    const uint numBatches = solverDesc->numBatches;
    const uint numArticBatches = solverDesc->numArticBatches;
    const uint bodyOffset = solverDesc->islandContextPool->mBodyStartIndex;

    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;
    const uint averageOutputOffsets = (numArticBatches + numBatches) * PXG_BATCH_SIZE * 3u * 2u;

    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + gtid.y;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;

    const uint threadIdInWorkUnit = gtid.x & (numThreadsPerBody - 1u);
    const uint subWarpIndex = gtid.x / numThreadsPerBody;
    const uint bodyInWarp = gtid.x / numThreadsPerBody;

    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = solverDesc->accumulatedBodyDeltaVOffset;

    const uint hiBit = (subWarpIndex + 1u) * numThreadsPerBody;
    const uint maskHigh = hiBit >= 32u ? 0xFFFFFFFFu : ((1u << hiBit) - 1u);
    const uint maskLow = ((1u << (subWarpIndex * numThreadsPerBody)) - 1u);
    const uint mask = maskHigh - maskLow;

    float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 curVel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 curVel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
    bool hasRef = false;

    if (bodyId < numDynamicBodies)
    {
        vel0 = bodyVelocities[bodyOffset + outputOffset + bodyId];
        vel1 = bodyVelocities[bodyOffset + outputOffset + bodyId + totalBodiesIncKinematics];

        for (uint b = threadIdInWorkUnit; b < numSlabs; b += numThreadsPerBody)
        {
            const uint bodyIndex = bodyId * numSlabs + b;
            const PxgSolverReferences reference = solverReferences[bodyIndex];
            const uint remappedBodyIndex = reference.mRemappedBodyIndex;

            if (remappedBodyIndex != 0xFFFFFFFFu)
            {
                const uint velIndex = averageOutputOffsets + pxgComputeAverageBodyOutputIndex(bodyIndex);

                const float4 delta0 = bodyVelocities[velIndex] - vel0;
                float4 delta1 = bodyVelocities[velIndex + 32u];
                delta1.x -= vel1.x;
                delta1.y -= vel1.y;

                curVel0 += delta0;
                curVel1.x += delta1.x;
                curVel1.y += delta1.y;

                hasRef = true;
            }
        }
    }

    // Reduction across the sub-warp in uniform warp control flow.
    for (uint reductionRadius = numThreadsPerBody >> 1; reductionRadius > 0u; reductionRadius >>= 1)
    {
        curVel0.x += pxgShflXorWidth(curVel0.x, reductionRadius, numThreadsPerBody);
        curVel0.y += pxgShflXorWidth(curVel0.y, reductionRadius, numThreadsPerBody);
        curVel0.z += pxgShflXorWidth(curVel0.z, reductionRadius, numThreadsPerBody);
        curVel0.w += pxgShflXorWidth(curVel0.w, reductionRadius, numThreadsPerBody);

        curVel1.x += pxgShflXorWidth(curVel1.x, reductionRadius, numThreadsPerBody);
        curVel1.y += pxgShflXorWidth(curVel1.y, reductionRadius, numThreadsPerBody);
    }

    const uint refBallot = pxgBallot(hasRef);
    const bool hasRefAny =
        numThreadsPerBody == 1u ? hasRef : ((refBallot & mask) != 0u);

    if (bodyId < numDynamicBodies && hasRefAny && threadIdInWorkUnit == 0u)
    {
        const uint numTotalBodies =
            bodyOffset + numDynamicBodies + solverDesc->islandContextPool->mArticulationCount;
        const uint referenceCount =
            pxgCountActiveSlabs(bodyOffset + bodyId, solverDesc->numSlabs, numTotalBodies,
                encodedReferenceCount);
        const float recipRefs = 1.0f / float(referenceCount);

        curVel0 = curVel0 * recipRefs;
        curVel1.x = curVel1.x * recipRefs;
        curVel1.y = curVel1.y * recipRefs;

        // Resetting rigid body reference count
        pxgResetSlabCount(bodyOffset + bodyId, solverDesc->numSlabs, numTotalBodies,
            encodedReferenceCount);

        curVel0 += vel0;
        curVel1 += vel1;

        // Only write out when there were references; otherwise
        // initializeSolverVelocitiesTGS already set these.
        bodyVelocities[bodyOffset + outputOffset + bodyId] = curVel0;
        bodyVelocities[bodyOffset + outputOffset + bodyId + totalBodiesIncKinematics] = curVel1;
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void initializeSolverVelocitiesTGS(uint solverDesc, uint sharedDesc, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool);

    const uint solverReferences = c.solverBodyReferences;
    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint bodyOffset = island.mBodyStartIndex;
    const uint numSlabs = c.numSlabs;
    const uint allBodiesCount = c.numSolverBodies;

    const uint velocities = c.outSolverVelocity;

    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + gtid.y;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;
    const uint threadIdxInWorkUnit = gtid.x & (numThreadsPerBody - 1u);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;
    const uint bodyInWarp = gtid.x / numThreadsPerBody;
    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = c.accumulatedBodyDeltaVOffset;

    if (bodyId < allBodiesCount)
    {
        const float4 linVel = pxgArenaLdFloat4(velocities + bodyId * 16u);
        const float4 angVel = pxgArenaLdFloat4(velocities + (bodyId + allBodiesCount) * 16u);

        const float4 vel0 = float4(linVel.x, linVel.y, linVel.z, angVel.x);
        const float4 vel1 = float4(angVel.y, angVel.z, 0.0f, 0.0f);
        const float4 vel2 = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (bodyId >= bodyOffset)
        {
            for (uint b = threadIdxInWorkUnit; b < numSlabs; b += numThreadsPerBody)
            {
                const uint bodyIndex = numSlabs * (bodyId - bodyOffset) + b;
                const PxgSolverReferences reference = pxgArenaLdSolverReferences(solverReferences + bodyIndex * 4u);
                const uint remappedBodyIndex = reference.mRemappedBodyIndex;

                if (remappedBodyIndex != 0xFFFFFFFFu)
                {
                    pxgArenaStFloat4(bodyVelocities + remappedBodyIndex * 16u, vel0);
                    pxgArenaStFloat4(bodyVelocities + (remappedBodyIndex + 32u) * 16u, vel1);
                    pxgArenaStFloat4(bodyVelocities + (remappedBodyIndex + 64u) * 16u, vel2);
                }
            }
        }

        if (threadIdxInWorkUnit == 0u)
        {
            pxgArenaStFloat4(bodyVelocities + (outputOffset + bodyId) * 16u, vel0);
            pxgArenaStFloat4(bodyVelocities + (outputOffset + bodyId + allBodiesCount) * 16u, vel1);
            pxgArenaStFloat4(bodyVelocities + (outputOffset + bodyId + 2u * allBodiesCount) * 16u, vel2);
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void initializeSolverVelocitiesTGS(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescTGS* sharedDesc,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    PxgSolverReferences* solverReferences = solverDesc->solverBodyReferences;
    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    const uint bodyOffset = solverDesc->islandContextPool->mBodyStartIndex;
    const uint numSlabs = solverDesc->numSlabs;
    const uint allBodiesCount = solverDesc->numSolverBodies;

    float4* velocities = solverDesc->outSolverVelocity;

    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + gtid.y;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;
    const uint threadIdxInWorkUnit = gtid.x & (numThreadsPerBody - 1u);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;
    const uint bodyInWarp = gtid.x / numThreadsPerBody;
    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = solverDesc->accumulatedBodyDeltaVOffset;

    if (bodyId < allBodiesCount)
    {
        const float4 linVel = velocities[bodyId];
        const float4 angVel = velocities[bodyId + allBodiesCount];

        const float4 vel0 = float4(linVel.x, linVel.y, linVel.z, angVel.x);
        const float4 vel1 = float4(angVel.y, angVel.z, 0.0f, 0.0f);
        const float4 vel2 = float4(0.0f, 0.0f, 0.0f, 0.0f);

        if (bodyId >= bodyOffset)
        {
            for (uint b = threadIdxInWorkUnit; b < numSlabs; b += numThreadsPerBody)
            {
                const uint bodyIndex = numSlabs * (bodyId - bodyOffset) + b;
                const PxgSolverReferences reference = solverReferences[bodyIndex];
                const uint remappedBodyIndex = reference.mRemappedBodyIndex;

                if (remappedBodyIndex != 0xFFFFFFFFu)
                {
                    bodyVelocities[remappedBodyIndex] = vel0;
                    bodyVelocities[remappedBodyIndex + 32u] = vel1;
                    bodyVelocities[remappedBodyIndex + 64u] = vel2;
                }
            }
        }

        if (threadIdxInWorkUnit == 0u)
        {
            bodyVelocities[outputOffset + bodyId] = vel0;
            bodyVelocities[outputOffset + bodyId + allBodiesCount] = vel1;
            bodyVelocities[outputOffset + bodyId + 2u * allBodiesCount] = vel2;
        }
    }
}

void pxgApplyAcceleration(uint bodyIndex, float4* bodyVelocities, PxgVec3 gravityTimesDt, float stepDt,
    uint16_t disableGravity, float4 linearAcceleration, float4 angularAcceleration,
    bool hasLinearAcceleration, bool hasAngularAcceleration, float accelScale, uint16_t lockFlags,
    PxgSolverTxIData inertia, uint angVelIndexOffset)
{
    float4 v = bodyVelocities[bodyIndex];
    v.x += accelScale * gravityTimesDt.x + linearAcceleration.x * stepDt;
    v.y += accelScale * gravityTimesDt.y + linearAcceleration.y * stepDt;
    v.z += accelScale * gravityTimesDt.z + linearAcceleration.z * stepDt;

    v.x = (lockFlags & PXG_LOCK_LINEAR_X) ? 0.0f : v.x;
    v.y = (lockFlags & PXG_LOCK_LINEAR_Y) ? 0.0f : v.y;
    v.z = (lockFlags & PXG_LOCK_LINEAR_Z) ? 0.0f : v.z;

    if (hasAngularAcceleration)
    {
        float4 a = bodyVelocities[bodyIndex + angVelIndexOffset];

        const PxgVec3 angAcc = pxgMat33Transform(pxgMat33GetInverse(inertia.sqrtInvInertia),
            pxgVec3(angularAcceleration.x, angularAcceleration.y, angularAcceleration.z));

        v.w += angAcc.x * stepDt;
        a.x += angAcc.y * stepDt;
        a.y += angAcc.z * stepDt;

        v.w = (lockFlags & PXG_LOCK_ANGULAR_X) ? 0.0f : v.w;
        a.x = (lockFlags & PXG_LOCK_ANGULAR_Y) ? 0.0f : a.x;
        a.y = (lockFlags & PXG_LOCK_ANGULAR_Z) ? 0.0f : a.y;

        bodyVelocities[bodyIndex + angVelIndexOffset] = a;
    }

    bodyVelocities[bodyIndex] = v;
}
#endif

#if PXG_WGSL
void pxgApplyAccelerationWgsl(uint bodyIndex, uint bodyVelocities, PxgVec3 gravityTimesDt, float stepDt,
    uint disableGravity, float4 linearAcceleration, float4 angularAcceleration,
    bool hasLinearAcceleration, bool hasAngularAcceleration, float accelScale, uint lockFlags,
    PxgSolverTxIData inertia, uint angVelIndexOffset)
{
    float4 v = pxgArenaLdFloat4(bodyVelocities + bodyIndex * 16u);
    v.x += accelScale * gravityTimesDt.x + linearAcceleration.x * stepDt;
    v.y += accelScale * gravityTimesDt.y + linearAcceleration.y * stepDt;
    v.z += accelScale * gravityTimesDt.z + linearAcceleration.z * stepDt;

    v.x = (lockFlags & PXG_LOCK_LINEAR_X) ? 0.0f : v.x;
    v.y = (lockFlags & PXG_LOCK_LINEAR_Y) ? 0.0f : v.y;
    v.z = (lockFlags & PXG_LOCK_LINEAR_Z) ? 0.0f : v.z;

    if (hasAngularAcceleration)
    {
        float4 a = pxgArenaLdFloat4(bodyVelocities + (bodyIndex + angVelIndexOffset) * 16u);

        const PxgVec3 angAcc = pxgMat33Transform(pxgMat33GetInverse(inertia.sqrtInvInertia),
            pxgVec3(angularAcceleration.x, angularAcceleration.y, angularAcceleration.z));

        v.w += angAcc.x * stepDt;
        a.x += angAcc.y * stepDt;
        a.y += angAcc.z * stepDt;

        v.w = (lockFlags & PXG_LOCK_ANGULAR_X) ? 0.0f : v.w;
        a.x = (lockFlags & PXG_LOCK_ANGULAR_Y) ? 0.0f : a.x;
        a.y = (lockFlags & PXG_LOCK_ANGULAR_Z) ? 0.0f : a.y;

        pxgArenaStFloat4(bodyVelocities + (bodyIndex + angVelIndexOffset) * 16u, a);
    }

    pxgArenaStFloat4(bodyVelocities + bodyIndex * 16u, v);
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(32, 8, 1)]
void applyTGSSubstepGravity(uint solverDesc, uint sharedDesc, PxgVec3 gravity, uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool);

    const float stepDt = s.base.stepDt;

    const uint solverReferences = c.solverBodyReferences;
    const uint bodyVelocities = s.iterativeData.solverBodyVelPool;
    const uint bodyOffset = island.mBodyStartIndex;
    const uint numSlabs = c.numSlabs;
    const uint allBodiesCount = c.numSolverBodies;

    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + gtid.y;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;
    const uint threadIdxInWorkUnit = gtid.x & (numThreadsPerBody - 1u);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;
    const uint bodyInWarp = gtid.x / numThreadsPerBody;
    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = c.accumulatedBodyDeltaVOffset;

    const PxgVec3 gravityTimesDt = stepDt * gravity;

    const uint iData = c.solverBodyTxIDataPool;

    if (bodyId < allBodiesCount)
    {
        if (bodyId >= bodyOffset)
        {
            const PxgSolverBodyDataWgsl data = pxgArenaLdSolverBodyDataWgsl(c.solverBodyDataPool + bodyId * 96u);
            const uint nodeIndex = data.islandNodeIndex.lo;
            const PxgBodySimWgsl bodySim = pxgArenaLdBodySimWgsl(c.mBodySimBufferDeviceData + nodeIndex * 224u);
            const uint disableGravity = bodySim.disableGravity;
            const float4 linearAcceleration = bodySim.externalLinearAcceleration;
            const float4 angularAcceleration = bodySim.externalAngularAcceleration;
            const bool hasLinearAcceleration = linearAcceleration.x != 0.0f || linearAcceleration.y != 0.0f ||
                linearAcceleration.z != 0.0f;
            const bool hasAngularAcceleration = angularAcceleration.x != 0.0f || angularAcceleration.y != 0.0f ||
                angularAcceleration.z != 0.0f;

            PxgSolverTxIData iData0;
            iData0.deltaBody2World = pxgAlignedTransformGetTransform(pxgAlignedTransformTranslation(0.0f, 0.0f, 0.0f));
            iData0.sqrtInvInertia = pxgMat33Zero();
            if (hasAngularAcceleration)
            {
                iData0 = pxgArenaLdSolverTxIData(iData + bodyId * 64u);
            }

            if (disableGravity == 0u || hasLinearAcceleration || hasAngularAcceleration)
            {
                const float accelScale = bodySim.sleepAngVelAccXYZ_accelScaleW.w;
                const uint lockFlags = bodySim.lockFlags;

                for (uint b = threadIdxInWorkUnit; b < numSlabs; b += numThreadsPerBody)
                {
                    const uint bodyIndex = numSlabs * (bodyId - bodyOffset) + b;

                    const PxgSolverReferences reference = pxgArenaLdSolverReferences(solverReferences + bodyIndex * 4u);
                    const uint remappedBodyIndex = reference.mRemappedBodyIndex;

                    if (remappedBodyIndex != 0xFFFFFFFFu)
                    {
                        pxgApplyAccelerationWgsl(remappedBodyIndex, bodyVelocities, gravityTimesDt, stepDt,
                            disableGravity, linearAcceleration, angularAcceleration, hasLinearAcceleration,
                            hasAngularAcceleration, accelScale, lockFlags, iData0, 32u);
                    }
                }

                if (threadIdxInWorkUnit == 0u)
                {
                    pxgApplyAccelerationWgsl(outputOffset + bodyId, bodyVelocities, gravityTimesDt, stepDt,
                        disableGravity, linearAcceleration, angularAcceleration, hasLinearAcceleration,
                        hasAngularAcceleration, accelScale, lockFlags, iData0, allBodiesCount);
                }
            }
        }
    }
}
#else
[shader("compute")]
[numthreads(32, 8, 1)]
void applyTGSSubstepGravity(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescTGS* sharedDesc,
    PxgVec3 gravity, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const float stepDt = sharedDesc->stepDt;

    PxgSolverReferences* solverReferences = solverDesc->solverBodyReferences;
    float4* bodyVelocities = sharedDesc->iterativeData.solverBodyVelPool;
    const uint bodyOffset = solverDesc->islandContextPool->mBodyStartIndex;
    const uint numSlabs = solverDesc->numSlabs;
    const uint allBodiesCount = solverDesc->numSolverBodies;

    const uint warpIndex = gid.x * PXG_COMPUTE_BODIES_AVERAGE_VELOCITY_TGS_BLOCK_DIM_Y + gtid.y;

    const uint numThreadsPerBody = pxgNumThreadsPerBody(numSlabs);
    const uint numBodiesPerWarp = PXG_WARP_SIZE / numThreadsPerBody;
    const uint threadIdxInWorkUnit = gtid.x & (numThreadsPerBody - 1u);

    const uint warpBodyStartIndex = warpIndex * numBodiesPerWarp;
    const uint bodyInWarp = gtid.x / numThreadsPerBody;
    const uint bodyId = warpBodyStartIndex + bodyInWarp;

    const uint outputOffset = solverDesc->accumulatedBodyDeltaVOffset;

    const PxgVec3 gravityTimesDt = stepDt * gravity;

    PxgSolverTxIData* iData = solverDesc->solverBodyTxIDataPool;

    if (bodyId < allBodiesCount)
    {
        if (bodyId >= bodyOffset)
        {
            const PxgSolverBodyData data = solverDesc->solverBodyDataPool[bodyId];
            const uint nodeIndex = pxgNodeIndexId(data.islandNodeIndex);
            const PxgBodySim bodySim = solverDesc->mBodySimBufferDeviceData[nodeIndex];
            const uint16_t disableGravity = bodySim.disableGravity;
            const float4 linearAcceleration = bodySim.externalLinearAcceleration;
            const float4 angularAcceleration = bodySim.externalAngularAcceleration;
            const bool hasLinearAcceleration = linearAcceleration.x != 0.0f || linearAcceleration.y != 0.0f ||
                linearAcceleration.z != 0.0f;
            const bool hasAngularAcceleration = angularAcceleration.x != 0.0f || angularAcceleration.y != 0.0f ||
                angularAcceleration.z != 0.0f;

            PxgSolverTxIData iData0;
            iData0.deltaBody2World = pxgAlignedTransformGetTransform(pxgAlignedTransformTranslation(0.0f, 0.0f, 0.0f));
            iData0.sqrtInvInertia = pxgMat33Zero();
            if (hasAngularAcceleration)
            {
                iData0 = iData[bodyId];
            }

            if (disableGravity == 0u || hasLinearAcceleration || hasAngularAcceleration)
            {
                const float accelScale = bodySim.sleepAngVelAccXYZ_accelScaleW.w;
                const uint16_t lockFlags = bodySim.lockFlags;

                for (uint b = threadIdxInWorkUnit; b < numSlabs; b += numThreadsPerBody)
                {
                    const uint bodyIndex = numSlabs * (bodyId - bodyOffset) + b;

                    const PxgSolverReferences reference = solverReferences[bodyIndex];
                    const uint remappedBodyIndex = reference.mRemappedBodyIndex;

                    if (remappedBodyIndex != 0xFFFFFFFFu)
                    {
                        pxgApplyAcceleration(remappedBodyIndex, bodyVelocities, gravityTimesDt, stepDt,
                            disableGravity, linearAcceleration, angularAcceleration, hasLinearAcceleration,
                            hasAngularAcceleration, accelScale, lockFlags, iData0, 32u);
                    }
                }

                if (threadIdxInWorkUnit == 0u)
                {
                    pxgApplyAcceleration(outputOffset + bodyId, bodyVelocities, gravityTimesDt, stepDt,
                        disableGravity, linearAcceleration, angularAcceleration, hasLinearAcceleration,
                        hasAngularAcceleration, accelScale, lockFlags, iData0, allBodiesCount);
                }
            }
        }
    }
}
#endif

#if PXG_WGSL
[shader("compute")]
[numthreads(64, 1, 1)]
void propagateStaticSolverBodyVelocitiesTGS(uint solverDesc, uint sharedDesc, uint islandIndex,
    uint nbStaticSlabs, uint maxStaticPartitions, uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl c = pxgArenaLdSolverCoreDescWgsl(solverDesc);
    const PxgSolverSharedDescTGSWgsl s = pxgArenaLdSolverSharedDescTGSWgsl(sharedDesc);
    const PxgIslandContext island = pxgArenaLdIslandContext(c.islandContextPool + islandIndex * 88u);
    const PxgIterativeSolveDataTGSWgsl iterativeData = s.iterativeData;

    const uint bodyVelocities = iterativeData.solverBodyVelPool;
    const uint bodyOutVelocities = iterativeData.tempStaticBodyOutputs;
    const uint numDynamicBodies = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint deltaVOffset = c.accumulatedBodyDeltaVOffset;
    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;

    const uint globalThreadIdx = (gtid.x + gid.x * PXG_SOLVE_BLOCK_PARTITION_BLOCK_DIM);

    uint contactCount = 0u;
    uint jointCount = 0u;

    if (globalThreadIdx < numDynamicBodies)
    {
        contactCount = pxgArenaU(c.mRigidStaticContactCounts + globalThreadIdx * 4u);
        jointCount = pxgArenaU(c.mRigidStaticJointCounts + globalThreadIdx * 4u);

        if (contactCount != 0u || jointCount != 0u)
        {
            const uint maxOutputs = max(contactCount, jointCount);

            float scale = 0.0f;
            float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = 0u, index = globalThreadIdx; i < maxOutputs;
                i += maxStaticPartitions, index += totalBodiesIncKinematics * 2u, scale += 1.0f)
            {
                // We have velocity changes we need to propagate!
                vel0 += pxgArenaLdFloat4(bodyOutVelocities + index * 16u);
                vel1 += pxgArenaLdFloat4(bodyOutVelocities + (index + totalBodiesIncKinematics) * 16u);
            }

            scale = 1.0f / scale;

            const uint outputBody = deltaVOffset + globalThreadIdx + bodyOffset;
            pxgArenaStFloat4(bodyVelocities + outputBody * 16u, vel0 * scale);
            pxgArenaStFloat4(bodyVelocities + (outputBody + totalBodiesIncKinematics) * 16u, vel1 * scale);
        }
    }
}
#else
[shader("compute")]
[numthreads(64, 1, 1)]
void propagateStaticSolverBodyVelocitiesTGS(PxgSolverCoreDesc* solverDesc, PxgSolverSharedDescTGS* sharedDesc,
    uint islandIndex, uint nbStaticSlabs, uint maxStaticPartitions,
    uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    const PxgIslandContext island = solverDesc->islandContextPool[islandIndex];
    const PxgIterativeSolveDataTGS iterativeData = sharedDesc->iterativeData;

    float4* bodyVelocities = iterativeData.solverBodyVelPool;
    float4* bodyOutVelocities = iterativeData.tempStaticBodyOutputs;
    const uint numDynamicBodies = island.mBodyCount; // nbBodies minus offset!
    const uint bodyOffset = island.mBodyStartIndex;
    const uint deltaVOffset = solverDesc->accumulatedBodyDeltaVOffset;
    const uint totalBodiesIncKinematics = numDynamicBodies + bodyOffset;

    const uint globalThreadIdx = (gtid.x + gid.x * PXG_SOLVE_BLOCK_PARTITION_BLOCK_DIM);

    uint contactCount = 0u;
    uint jointCount = 0u;

    if (globalThreadIdx < numDynamicBodies)
    {
        contactCount = solverDesc->mRigidStaticContactCounts[globalThreadIdx];
        jointCount = solverDesc->mRigidStaticJointCounts[globalThreadIdx];

        if (contactCount != 0u || jointCount != 0u)
        {
            const uint maxOutputs = max(contactCount, jointCount);

            float scale = 0.0f;
            float4 vel0 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 vel1 = float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint i = 0u, index = globalThreadIdx; i < maxOutputs;
                i += maxStaticPartitions, index += totalBodiesIncKinematics * 2u, scale += 1.0f)
            {
                // We have velocity changes we need to propagate!
                vel0 += bodyOutVelocities[index];
                vel1 += bodyOutVelocities[index + totalBodiesIncKinematics];
            }

            scale = 1.0f / scale;

            const uint outputBody = deltaVOffset + globalThreadIdx + bodyOffset;
            bodyVelocities[outputBody] = vel0 * scale;
            bodyVelocities[outputBody + totalBodiesIncKinematics] = vel1 * scale;
        }
    }
}
#endif
#endif
