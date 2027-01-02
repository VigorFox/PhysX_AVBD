// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions
// are met:
//  * Redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//  * Redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//  * Neither the name of NVIDIA CORPORATION nor the names of its
//    contributors may be used to endorse or promote products derived
//    from this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY
// EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
// PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
// OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
// OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
//
// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of CUDA/avbdParticle.cuh:
//   * avbdGpuParticlePrepareContactsLaunch
//   * avbdGpuParticleResetWrenchesLaunch
//   * avbdGpuParticleAccumRigidWrenchLaunch
//   * avbdGpuParticleProjectContactsLaunch
//   * avbdGpuParticleApplyContactsLaunch
//   * avbdGpuParticleFemPrepareLaunch
//   * avbdGpuParticleFemResetLoadsLaunch
//   * avbdGpuParticleFemAccumLoadsLaunch
//   * avbdGpuParticleFemProjectLaunch
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL) with
// zero FP64, zero 64-bit atomics, and strictly uniform WGSL barriers.

#ifndef PXG_SOLVER_AVBD_PARTICLE_SLANG_H
#define PXG_SOLVER_AVBD_PARTICLE_SLANG_H

static const uint AVBD_PARTICLE_SYSTEM_STRIDE = 608u;
static const uint AVBD_PARTICLE_PHASE_GROUP_MASK = 0x000FFFFFu;

// SPD diagonal Majorize-Minimize upper bound for k * (u u^T):
// d_a = k * |u_a| * (|u_x| + |u_y| + |u_z|) >= k * (u u^T) for all orientations,
// while staying strictly axis-decoupled on orthogonal corners (e.g. floor + wall).
PxgVec3 avbdParticleMmDiagMajorizer(PxgVec3 u, float k)
{
    const float ax = abs(u.x);
    const float ay = abs(u.y);
    const float az = abs(u.z);
    const float l1 = ax + ay + az;
    return pxgVec3(k * ax * l1, k * ay * l1, k * az * l1);
}

// Shared-memory workspace for 32-lane warp reduction in avbdGpuParticleAccumRigidWrenchLaunch
// (total = 7204 bytes, well within WebGPU 16 KB workgroup storage limit).
groupshared uint gAvbdPartShBody[8];
groupshared uint gAvbdPartShAnySame;
groupshared float gAvbdPartShRed[256 * 7];

#if !PXG_WGSL

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================

struct AvbdGpuParticleFemDescSpv
{
    uint8_t* particleSystems;                // 0
    uint nbTotalParticleSystems;             // 8
    uint pad0;                               // 12
    uint8_t* cloths;                         // 16
    AvbdSurfTableSpv* clothTables;           // 24
    uint* clothSlotToActive;                 // 32
    uint* activeClothVertOffsets;            // 40
    uint* activeClothSlots;                  // 48
    uint nbActiveCloths;                     // 56
    uint numClothSlots;                      // 60
    uint totalClothVerts;                    // 64
    uint pad1;                               // 68
    uint8_t* softBodies;                     // 72
    AvbdGlobalVolumePoolSpv* volPool;        // 80
    uint totalFemVerts;                      // 88
    uint pad2;                               // 92
    uint8_t* clothContactInfos;              // 96  (PxgFemOtherContactInfo, 16B)
    float4* clothNormalPens;                 // 104
    float4* clothBarycentrics;               // 112
    uint* clothContactCount;                 // 120
    uint clothContactCapacity;               // 128
    uint pad3;                               // 132
    uint8_t* volContactInfos;                // 136 (PxgFemOtherContactInfo, 16B)
    float4* volNormalPens;                   // 144
    float4* volBarycentrics;                 // 152
    uint* volContactCount;                   // 160
    uint volContactCapacity;                 // 168
    uint pad4;                               // 172
    uint8_t* clothMaterials;                 // 176 (32B stride, dynamicFriction@8)
    uint clothMaterialCount;                 // 184
    uint pad5;                               // 188
    uint8_t* volMaterials;                   // 192 (32B stride, dynamicFriction@8)
    uint volMaterialCount;                   // 200
    uint pad6;                               // 204
    AvbdGpuParticleFemContactRow* rows;      // 208
    uint* rowCount;                          // 216
    uint rowCapacity;                        // 224
    uint pad7;                               // 228
    AvbdGpuParticleFemVertLoad* vertLoads;   // 232
}; // 240

PxgVec3 avbdParticleEvalRigidDispSpv(
    AvbdIterativeSolveData iter,
    AvbdGpuParticleContactRow row,
    out PxgVec3 outRArm)
{
    if (row.bodyId == 0u || row.bodyId >= iter.totalBodies)
    {
        outRArm = pxgVec3Zero();
        return pxgVec3Zero();
    }
    const AvbdGpuLivePose lp = iter.livePoses[row.bodyId];
    const PxgTransform t0 = iter.bodiesCold[row.bodyId].startPose;
    outRArm = pxgQuatRotate(lp.q, row.localAnchor);
    return (lp.p + outRArm) - (t0.p + pxgQuatRotate(t0.q, row.localAnchor));
}

void avbdParticleZeroContactRow(out AvbdGpuParticleContactRow row)
{
    row.normal = pxgVec3Zero();
    row.gap = 0.0f;
    row.localAnchor = pxgVec3Zero();
    row.rho = 0.0f;
    row.dual = pxgVec3Zero();
    row.friction = 0.0f;
    row.bodyId = 0u;
    row.particleIdx = 0u;
    row.sysAndFlags = 0u;
    row.invMassP = 0.0f;
}

float avbdPfemWeightSpv(AvbdGpuParticleFemContactRow row, uint k)
{
    return (k < 3u) ? row.weights[k] : (1.0f - row.weights[0] - row.weights[1] - row.weights[2]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticlePrepareContactsLaunch(
    uint8_t* particleSystems,
    uint8_t* rawContacts,
    uint* rawContactCount,
    PxgPrePrepDesc* prePrepDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    float outerItersF,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (uint64_t(iter.particleContactRows) == 0ull || uint64_t(rawContacts) == 0ull || uint64_t(rawContactCount) == 0ull)
        return;

    const uint numContacts = min(*rawContactCount, iter.particleContactCapacity);
    if (numContacts == 0u)
        return;

    const float dt = sharedDesc->dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    uint* solverBodyIndices = (uint64_t(prePrepDesc) != 0ull) ? prePrepDesc->solverBodyIndices : (uint*)0ull;

    for (uint i = tid; i < numContacts; i += stride)
    {
        AvbdGpuParticleContactRow row;
        avbdParticleZeroContactRow(row);

        uint8_t* cPtr = rawContacts + uint64_t(i) * 32ull;
        const float4 nPen = avbdSpvLdF4(cPtr, 0u);
        const PxgNodeIndex rigidId = *((PxgNodeIndex*)(cPtr + 16u));
        const uint particleIdx = avbdSpvLdU32(cPtr, 24u);
        const uint particleSysId = avbdSpvLdU32(cPtr, 28u);

        uint8_t* psPtr = particleSystems + uint64_t(particleSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
        const uint numParticles = avbdSpvLdU32(psPtr, 116u);
        if (particleIdx >= numParticles)
        {
            iter.particleContactRows[i] = row;
            continue;
        }

        float4* sortedOrigPos = *((float4**)(psPtr + 392u));
        const float4 origPos4 = sortedOrigPos[particleIdx];
        const float invMassP = origPos4.w;
        if (!(invMassP > 0.0f))
        {
            iter.particleContactRows[i] = row;
            continue;
        }

        const PxgVec3 nOut = pxgVec3(nPen.x, nPen.y, nPen.z);
        const float nLenSq = pxgDot(nOut, nOut);
        const float g0 = nPen.w;
        if (!(nLenSq > 0.25f) || !avbdIsFiniteV3(nOut) || !avbdIsFiniteF(g0))
        {
            iter.particleContactRows[i] = row;
            continue;
        }
        const PxgVec3 nUnit = nOut * rsqrt(nLenSq);

        uint bodyId = 0u;
        bool validBody = true;
        if (pxgNodeIndexIsArticulation(rigidId))
        {
            if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
            {
                validBody = false;
            }
            else
            {
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[pxgNodeIndexId(rigidId)].articulationRemapId;
                if (artiRemapId >= iter.totalArticulationCapacity)
                {
                    validBody = false;
                }
                else
                {
                    const uint base = iter.artiLinkBase[artiRemapId];
                    if (base == 0xFFFFFFFFu)
                        validBody = false;
                    else
                        bodyId = base + pxgNodeIndexArticulationLinkId(rigidId);
                }
            }
        }
        else if (!pxgNodeIndexIsStaticBody(rigidId))
        {
            if (uint64_t(solverBodyIndices) != 0ull)
                bodyId = solverBodyIndices[pxgNodeIndexId(rigidId)];
            else
                validBody = false;
        }

        if (!validBody || (bodyId != 0u && bodyId >= iter.totalBodies))
        {
            iter.particleContactRows[i] = row;
            continue;
        }

        uint* phases = *((uint**)(psPtr + 40u));
        uint16_t* phaseToMat = *((uint16_t**)(psPtr + 600u));
        uint8_t* psMaterials = *((uint8_t**)(psPtr + 80u));
        const uint matStride = avbdSpvLdU32(psPtr, 592u);
        const float restOffset = avbdSpvLdF32(psPtr, 268u);

        const uint phase = phases[particleIdx];
        const uint group = phase & AVBD_PARTICLE_PHASE_GROUP_MASK;
        const uint mi = uint(phaseToMat[group]);
        uint8_t* matPtr = psMaterials + uint64_t(mi) * uint64_t(matStride);
        const float matFriction = avbdSpvLdF32(matPtr, 0u);

        const PxgVec3 pOrig = pxgVec3(origPos4.x, origPos4.y, origPos4.z);
        const PxgVec3 pSurf = pOrig - nUnit * g0;

        PxgVec3 localAnchor = pxgVec3Zero();
        bool isDyn = false;
        if (bodyId != 0u && uint64_t(iter.bodiesCold) != 0ull && uint64_t(iter.livePoses) != 0ull)
        {
            const PxgTransform t0 = iter.bodiesCold[bodyId].startPose;
            localAnchor = pxgQuatRotateInv(t0.q, pSurf - t0.p);
            isDyn = (iter.livePoses[bodyId].isDynamic != 0u);
        }

        const float massP = 1.0f / invMassP;
        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float rho = isDyn ? (outerItersF * massP * invH2) : (boundaryScale * massP * invH2);

        row.normal = nUnit;
        row.gap = g0;
        row.localAnchor = localAnchor;
        row.rho = rho;
        row.dual = pxgVec3Zero();
        row.friction = max(0.0f, matFriction);
        row.bodyId = bodyId;
        row.particleIdx = particleIdx;
        const uint rowFlags = AVBD_PARTICLE_CONTACT_ACTIVE | (isDyn ? AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID : 0u);
        row.sysAndFlags = (particleSysId << 4u) | (rowFlags & 0xFu);
        row.invMassP = invMassP;

        if (isDyn)
        {
            if (uint64_t(iter.particleDynContactCounter) != 0ull)
                pxgAtomicAdd(iter.particleDynContactCounter, 1u);
            if (uint64_t(iter.particleRigidWrenches) != 0ull && bodyId < iter.totalBodies)
            {
                pxgAtomicAdd(&iter.particleRigidWrenches[bodyId].count, 1u);
                pxgAtomicAdd(&iter.particleRigidWrenches[bodyId].h[0], rho);
            }
        }

        iter.particleContactRows[i] = row;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleResetWrenchesLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.particleRigidWrenches) == 0ull)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && uint64_t(iter.particleDynContactCounter) != 0ull)
        *iter.particleDynContactCounter = 0u;
    for (uint b = tid; b < iter.totalBodies; b += stride)
    {
        AvbdGpuParticleRigidWrench w;
        for (uint k = 0u; k < 21u; ++k) w.h[k] = 0.0f;
        for (uint k = 0u; k < 6u; ++k) w.rhs[k] = 0.0f;
        w.count = 0u;
        w.refP = pxgVec3Zero();
        w.pad0 = 0.0f;
        w.refQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        if (uint64_t(iter.livePoses) != 0ull)
        {
            const AvbdGpuLivePose lp = iter.livePoses[b];
            w.refP = lp.p;
            w.refQ = lp.q;
        }
        iter.particleRigidWrenches[b] = w;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleAccumRigidWrenchLaunch(
    uint8_t* particleSystems,
    PxgSolverSharedDescAvbd* sharedDesc,
    float timeAlpha,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.particleContactRows) == 0ull || uint64_t(iter.particleContactCount) == 0ull ||
        uint64_t(iter.particleRigidWrenches) == 0ull)
        return;

    const uint numContacts = min(*iter.particleContactCount, iter.particleContactCapacity);
    if (numContacts == 0u)
        return;

    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint alignedEnd = (numContacts + 31u) & ~31u;
    const uint warpIdx = gtid.x >> 5u;
    const uint lane = gtid.x & 31u;

    for (uint base = gid.x * 256u; base < alignedEnd; base += stride)
    {
        const uint i = base + gtid.x;
        uint bodyId = PXG_MAX_U32;
        float hLoc[21];
        for (uint k = 0u; k < 21u; ++k) hLoc[k] = 0.0f;
        float rhsLoc[6];
        for (uint k = 0u; k < 6u; ++k) rhsLoc[k] = 0.0f;
        uint cntLoc = 0u;

        if (i < numContacts)
        {
            const AvbdGpuParticleContactRow row = iter.particleContactRows[i];
            const uint rFlags = row.sysAndFlags & 0xFu;
            const uint want = AVBD_PARTICLE_CONTACT_ACTIVE | AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID;
            if ((rFlags & want) == want && row.bodyId > 0u && row.bodyId < iter.totalBodies)
            {
                const uint pSysId = row.sysAndFlags >> 4u;
                uint8_t* psPtr = particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
                float4* sortedDp = *((float4**)(psPtr + 160u));
                const float4 dp4 = sortedDp[row.particleIdx];
                const PxgVec3 dp = pxgVec3(dp4.x, dp4.y, dp4.z);

                PxgVec3 rArm;
                const PxgVec3 rigidDisp = avbdParticleEvalRigidDispSpv(iter, row, rArm);
                const PxgVec3 delta = dp - rigidDisp * timeAlpha;

                const float rhoT = row.rho * (1.0f / AVBD_CONTACT_CONDITIONING);
                const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                    row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);

                if (ev.sn > 0.0f || pxgDot(ev.force, ev.force) > 0.0f)
                {
                    bodyId = row.bodyId;
                    cntLoc = 1u;
                    const PxgVec3 tau = pxgCross(rArm, ev.force);
                    rhsLoc[0] = ev.force.x;
                    rhsLoc[1] = ev.force.y;
                    rhsLoc[2] = ev.force.z;
                    rhsLoc[3] = tau.x;
                    rhsLoc[4] = tau.y;
                    rhsLoc[5] = tau.z;

                    if (ev.sn > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, row.normal, rArm, ev.sn * timeAlpha);
                    const float k0 = ev.stick ? ev.st0 : ev.st1;
                    if (k0 > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, ev.tAxis0, rArm, k0 * timeAlpha);
                    if (ev.st1 > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, ev.tAxis1, rArm, ev.st1 * timeAlpha);
                }
            }
        }

        if (lane == 0u) gAvbdPartShBody[warpIdx] = bodyId;
        if (gtid.x == 0u) gAvbdPartShAnySame = 0u;
        pxgStorageGroupBarrier();
        if (bodyId != gAvbdPartShBody[warpIdx]) gAvbdPartShBody[warpIdx] = PXG_MAX_U32;
        pxgStorageGroupBarrier();
        const bool warpAllSame = (gAvbdPartShBody[warpIdx] != PXG_MAX_U32);
        if (lane == 0u && warpAllSame) gAvbdPartShAnySame = 1u;
        pxgStorageGroupBarrier();

        if (gAvbdPartShAnySame != 0u)
        {
            const uint shBase = gtid.x * 7u;
            for (uint batch = 0u; batch < 4u; ++batch)
            {
                if (batch < 3u)
                {
                    const uint hOff = batch * 7u;
                    for (uint m = 0u; m < 7u; ++m)
                        gAvbdPartShRed[shBase + m] = hLoc[hOff + m];
                }
                else
                {
                    for (uint m = 0u; m < 6u; ++m)
                        gAvbdPartShRed[shBase + m] = rhsLoc[m];
                    gAvbdPartShRed[shBase + 6u] = float(cntLoc);
                }
                pxgStorageGroupBarrier();
                for (uint off = 16u; off > 0u; off >>= 1u)
                {
                    if (lane < off)
                    {
                        const uint peerBase = (gtid.x + off) * 7u;
                        for (uint m = 0u; m < 7u; ++m)
                            gAvbdPartShRed[shBase + m] += gAvbdPartShRed[peerBase + m];
                    }
                    pxgStorageGroupBarrier();
                }
                if (warpAllSame && lane == 0u)
                {
                    AvbdGpuParticleRigidWrench* dst = &iter.particleRigidWrenches[bodyId];
                    if (batch < 3u)
                    {
                        const uint hOff = batch * 7u;
                        for (uint m = 0u; m < 7u; ++m)
                        {
                            const float v = gAvbdPartShRed[shBase + m];
                            if (v != 0.0f) pxgAtomicAdd(&dst->h[hOff + m], v);
                        }
                    }
                    else
                    {
                        for (uint m = 0u; m < 6u; ++m)
                        {
                            const float v = gAvbdPartShRed[shBase + m];
                            if (v != 0.0f) pxgAtomicAdd(&dst->rhs[m], v);
                        }
                        const uint cSum = uint(gAvbdPartShRed[shBase + 6u] + 0.5f);
                        if (cSum != 0u) pxgAtomicAdd(&dst->count, cSum);
                    }
                }
            }
        }
        if (!warpAllSame && cntLoc != 0u)
        {
            AvbdGpuParticleRigidWrench* dst = &iter.particleRigidWrenches[bodyId];
            for (uint k = 0u; k < 21u; ++k)
                if (hLoc[k] != 0.0f) pxgAtomicAdd(&dst->h[k], hLoc[k]);
            for (uint k = 0u; k < 6u; ++k)
                if (rhsLoc[k] != 0.0f) pxgAtomicAdd(&dst->rhs[k], rhsLoc[k]);
            pxgAtomicAdd(&dst->count, cntLoc);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleProjectContactsLaunch(
    uint8_t* particleSystems,
    PxgSolverSharedDescAvbd* sharedDesc,
    float timeAlpha,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.particleContactRows) == 0ull || uint64_t(iter.particleContactCount) == 0ull)
        return;

    const uint numContacts = min(*iter.particleContactCount, iter.particleContactCapacity);
    if (numContacts == 0u)
        return;

    const float dt = sharedDesc->dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const float subDt = dt * invOuterIters;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numContacts; i += stride)
    {
        AvbdGpuParticleContactRow row = iter.particleContactRows[i];
        const uint rFlags = row.sysAndFlags & 0xFu;
        if ((rFlags & AVBD_PARTICLE_CONTACT_ACTIVE) == 0u)
            continue;

        const uint pSysId = row.sysAndFlags >> 4u;
        uint8_t* psPtr = particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
        const uint pIdx = row.particleIdx;
        float4* sortedDp = *((float4**)(psPtr + 160u));
        float4* sortedVel = *((float4**)(psPtr + 32u));
        const float restOffset = avbdSpvLdF32(psPtr, 268u);

        const float4 dp4 = sortedDp[pIdx];
        const PxgVec3 dp = pxgVec3(dp4.x, dp4.y, dp4.z);

        PxgVec3 rArm;
        const PxgVec3 rigidDisp = avbdParticleEvalRigidDispSpv(iter, row, rArm);
        const PxgVec3 delta = dp - rigidDisp * timeAlpha;

        const float massP = (row.invMassP > 0.0f) ? (1.0f / row.invMassP) : 0.0f;
        const float physRho = massP * invH2;
        if ((rFlags & AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID) != 0u)
        {
            const float rhoT = row.rho * (1.0f / AVBD_CONTACT_CONDITIONING);
            const AvbdSoftContactEval evDual = avbdSoftEvalContactLaw(
                row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
            iter.particleContactRows[i].dual = evDual.force;
        }

        const float4 v4 = sortedVel[pIdx];
        const PxgVec3 subRel = pxgVec3(v4.x, v4.y, v4.z) * subDt - rigidDisp * invOuterIters;
        const PxgVec3 subSlip = subRel - row.normal * pxgDot(subRel, row.normal);
        const PxgVec3 deltaProj = row.normal * pxgDot(delta, row.normal) + subSlip;

        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float projRho = boundaryScale * physRho;
        const float projFric = (projRho > 0.0f) ? (row.friction * (physRho / projRho)) : 0.0f;

        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            row.normal, row.gap, projRho, projRho, projFric, pxgVec3Zero(), deltaProj);

        const PxgVec3 fParticle = -ev.force;
        PxgVec3 diagH = pxgVec3Zero();
        if (ev.sn > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(row.normal, ev.sn);
        const float k0 = ev.stick ? ev.st0 : ev.st1;
        if (k0 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis0, k0);
        if (ev.st1 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis1, ev.st1);

        if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
        {
            float* forceAccum = *((float**)(psPtr + 152u));
            float* hessAccum = *((float**)(psPtr + 368u));
            const uint fOff = pIdx * 4u;
            pxgAtomicAdd(forceAccum + fOff + 0u, fParticle.x);
            pxgAtomicAdd(forceAccum + fOff + 1u, fParticle.y);
            pxgAtomicAdd(forceAccum + fOff + 2u, fParticle.z);
            pxgAtomicAdd(forceAccum + fOff + 3u, 1.0f);
            pxgAtomicAdd(hessAccum + fOff + 0u, diagH.x);
            pxgAtomicAdd(hessAccum + fOff + 1u, diagH.y);
            pxgAtomicAdd(hessAccum + fOff + 2u, diagH.z);
            if (timeAlpha <= invOuterIters * 1.5f)
            {
                const float splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
                    ? iter.particleSplitImpulseThreshold : 0.20f;
                const float excessPen = -row.gap - splitFrac * restOffset;
                if (excessPen > 0.0f)
                    pxgAtomicAdd(hessAccum + fOff + 3u, excessPen);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleApplyContactsLaunch(
    uint8_t* particleSystems,
    uint* activeParticleSystems,
    PxgSolverSharedDescAvbd* sharedDesc,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint particleId = activeParticleSystems[gid.y];
    uint8_t* psPtr = particleSystems + uint64_t(particleId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
    const uint numParticles = avbdSpvLdU32(psPtr, 116u);
    const uint p = gid.x * 256u + gtid.x;
    if (p >= numParticles)
        return;

    float4* forceAccum = *((float4**)(psPtr + 152u));
    const float4 f4 = forceAccum[p];
    if (f4.w == 0.0f)
        return;

    float4* hessAccum = *((float4**)(psPtr + 368u));
    const float4 h4 = hessAccum[p];

    float4* sortedPos = *((float4**)(psPtr + 24u));
    float4* sortedDp = *((float4**)(psPtr + 160u));
    float4* sortedVel = *((float4**)(psPtr + 32u));
    const float4 pos4 = sortedPos[p];
    if (pos4.w > 0.0f)
    {
        const float dt = sharedDesc->dt;
        const float massInvH2 = (dt > 0.0f) ? (1.0f / (pos4.w * dt * dt)) : 0.0f;
        const float dx = f4.x / (massInvH2 + h4.x);
        const float dy = f4.y / (massInvH2 + h4.y);
        const float dz = f4.z / (massInvH2 + h4.z);

        const float4 dp4 = sortedDp[p];
        sortedPos[p] = float4(pos4.x + dx, pos4.y + dy, pos4.z + dz, pos4.w);
        sortedDp[p] = float4(dp4.x + dx, dp4.y + dy, dp4.z + dz, dp4.w);

        const float subDt = dt * invOuterIters;
        const float invSubDt = (subDt > 0.0f) ? (1.0f / subDt) : 0.0f;
        const PxgVec3 dPos = pxgVec3(dx, dy, dz);
        PxgVec3 dVel = dPos * invSubDt;
        if (h4.w > 0.0f)
        {
            const float dLenSq = pxgDot(dPos, dPos);
            if (dLenSq > 1.0e-12f)
            {
                const float dLen = sqrt(dLenSq);
                const float depLen = min(dLen, h4.w);
                const float dynLen = dLen - depLen;
                dVel = dPos * ((dynLen * invSubDt) / dLen);
            }
            else
            {
                dVel = pxgVec3Zero();
            }
        }

        const float4 v4 = sortedVel[p];
        PxgVec3 vNew = pxgVec3(v4.x + dVel.x, v4.y + dVel.y, v4.z + dVel.z);
        const float maxVel = avbdSpvLdF32(psPtr, 316u);
        if (maxVel < 1.0e15f)
        {
            const float vNewSq = pxgDot(vNew, vNew);
            if (vNewSq > maxVel * maxVel)
                vNew = vNew * (maxVel * rsqrt(vNewSq));
        }
        sortedVel[p] = float4(vNew.x, vNew.y, vNew.z, pos4.w);
    }

    forceAccum[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
    hessAccum[p] = float4(0.0f, 0.0f, 0.0f, 0.0f);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemPrepareLaunch(
    AvbdGpuParticleFemDescSpv* descPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    float outerItersF,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescSpv desc = *descPtr;
    if (uint64_t(desc.rows) == 0ull || uint64_t(desc.rowCount) == 0ull || uint64_t(desc.particleSystems) == 0ull)
        return;

    const float dt = sharedDesc->dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    // 1) Compile raw particle-cloth narrowphase contacts.
    if (uint64_t(desc.cloths) != 0ull && uint64_t(desc.clothTables) != 0ull &&
        uint64_t(desc.clothSlotToActive) != 0ull && uint64_t(desc.activeClothVertOffsets) != 0ull &&
        uint64_t(desc.clothContactCount) != 0ull && uint64_t(desc.clothContactInfos) != 0ull &&
        uint64_t(desc.clothNormalPens) != 0ull && uint64_t(desc.clothBarycentrics) != 0ull)
    {
        const uint nbContacts = min(*desc.clothContactCount, desc.clothContactCapacity);
        for (uint i = tid; i < nbContacts; i += stride)
        {
            uint8_t* infoPtr = desc.clothContactInfos + uint64_t(i) * 16ull;
            const uint pIdx = avbdSpvLdU32(infoPtr, 0u);
            const uint pSysId = avbdSpvLdU32(infoPtr, 4u);
            const uint pair1 = avbdSpvLdU32(infoPtr, 8u);
            if (pSysId >= desc.nbTotalParticleSystems)
                continue;

            uint8_t* psPtr = desc.particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
            if (pIdx >= avbdSpvLdU32(psPtr, 116u))
                continue;

            float4* sortedPos = *((float4**)(psPtr + 24u));
            const float4 pNp4 = sortedPos[pIdx];
            if (!(pNp4.w > 0.0f))
                continue;
            float4* sortedOrigPos = *((float4**)(psPtr + 392u));
            const float4 p04 = sortedOrigPos[pIdx];

            const uint cSlot = pair1 >> 20u;
            const uint triIdx = pair1 & AVBD_SURF_MAX_TRI_ID;
            if (cSlot >= desc.numClothSlots)
                continue;
            const uint actCloth = desc.clothSlotToActive[cSlot];
            if (actCloth >= desc.nbActiveCloths)
                continue;

            const AvbdSurfClothViewSpv cl = avbdSurfLdClothSpv(desc.cloths, cSlot);
            if (triIdx >= cl.nbTriangles)
                continue;
            const uint4 tri = cl.triVertIndices[triIdx];
            if (max(tri.x, max(tri.y, tri.z)) >= cl.nbVerts)
                continue;

            const float4 np4 = desc.clothNormalPens[i];
            PxgVec3 nOut = pxgVec3(-np4.x, -np4.y, -np4.z);
            const float nSq = pxgDot(nOut, nOut);
            if (!avbdIsFiniteV3(nOut) || !(nSq > 1.0e-12f) || !avbdIsFiniteF(np4.w))
                continue;
            nOut = nOut * rsqrt(nSq);

            const float4 bary = desc.clothBarycentrics[i];
            const float rawW[3] = { bary.x, bary.y, bary.z };
            const uint triIds[3] = { tri.x, tri.y, tri.z };
            uint nodes[4] = { 0u, 0u, 0u, 0u };
            float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            uint arity = 0u;
            float wSum = 0.0f;
            for (uint k = 0u; k < 3u; ++k)
            {
                if (avbdIsFiniteF(rawW[k]) && rawW[k] > 1.0e-5f)
                {
                    nodes[arity] = triIds[k];
                    wts[arity] = rawW[k];
                    wSum += rawW[k];
                    ++arity;
                }
            }
            if (arity == 0u || !(wSum > 1.0e-4f))
                continue;

            const float invSum = 1.0f / wSum;
            PxgVec3 qNp = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                wts[k] *= invSum;
                const float4 v4 = cl.positionInvMass[nodes[k]];
                qNp = qNp + pxgVec3(v4.x, v4.y, v4.z) * wts[k];
            }

            const PxgVec3 pNp = pxgVec3(pNp4.x, pNp4.y, pNp4.z);
            const PxgVec3 p0 = pxgVec3(p04.x, p04.y, p04.z);
            const float gapBase = np4.w - pxgDot(pNp - qNp, nOut);
            const float g0 = gapBase + pxgDot(p0 - qNp, nOut);
            if (!avbdIsFiniteF(g0))
                continue;

            uint* phases = *((uint**)(psPtr + 40u));
            uint16_t* phaseToMat = *((uint16_t**)(psPtr + 600u));
            uint8_t* psMaterials = *((uint8_t**)(psPtr + 80u));
            const uint matStride = avbdSpvLdU32(psPtr, 592u);
            const uint mi = uint(phaseToMat[phases[pIdx] & AVBD_PARTICLE_PHASE_GROUP_MASK]);
            const float psFric = avbdSpvLdF32(psMaterials + uint64_t(mi) * uint64_t(matStride), 0u);

            float clothFric = 0.0f;
            if (uint64_t(desc.clothMaterials) != 0ull && desc.clothMaterialCount > 0u && uint64_t(cl.materialIndices) != 0ull)
            {
                const uint cm = uint(cl.materialIndices[triIdx]);
                if (cm < desc.clothMaterialCount)
                    clothFric = avbdSpvLdF32(desc.clothMaterials + uint64_t(cm) * 32ull, 8u);
            }

            const uint rIdx = pxgAtomicAdd(desc.rowCount, 1u);
            if (rIdx >= desc.rowCapacity)
                continue;

            const float massP = 1.0f / pNp4.w;
            const float rho = outerItersF * massP * invH2;
            AvbdGpuParticleFemContactRow row;
            row.normal = nOut;
            row.gap = g0;
            row.dual = pxgVec3Zero();
            row.rho = rho;
            for (uint k = 0u; k < 3u; ++k)
                row.weights[k] = wts[k];
            for (uint k = 0u; k < 4u; ++k)
                row.nodes[k] = nodes[k];
            row.particleIdx = pIdx;
            row.femVertBase = desc.activeClothVertOffsets[actCloth];
            row.sysAndSlot = (pSysId << 16u) | (cSlot & 0xFFFFu);
            row.friction = 0.5f * (max(0.0f, psFric) + max(0.0f, clothFric));
            row.arityAndFlags = (arity & 7u) | (AVBD_PFEM_ACTIVE << 4u);
            desc.rows[rIdx] = row;

            if (uint64_t(desc.clothTables[actCloth].femAttachCount) != 0ull)
                pxgAtomicAdd(desc.clothTables[actCloth].femAttachCount, 1u);
        }
    }

    // 2) Compile raw particle-softbody narrowphase contacts.
    if (uint64_t(desc.softBodies) != 0ull && uint64_t(desc.volPool) != 0ull &&
        desc.volPool->nbActiveActors > 0u && uint64_t(desc.volPool->slotToActive) != 0ull &&
        uint64_t(desc.volContactCount) != 0ull && uint64_t(desc.volContactInfos) != 0ull &&
        uint64_t(desc.volNormalPens) != 0ull && uint64_t(desc.volBarycentrics) != 0ull)
    {
        const AvbdGlobalVolumePoolSpv vp = *desc.volPool;
        const uint nbContacts = min(*desc.volContactCount, desc.volContactCapacity);
        for (uint i = tid; i < nbContacts; i += stride)
        {
            uint8_t* infoPtr = desc.volContactInfos + uint64_t(i) * 16ull;
            const uint pIdx = avbdSpvLdU32(infoPtr, 0u);
            const uint pSysId = avbdSpvLdU32(infoPtr, 4u);
            const uint pair1 = avbdSpvLdU32(infoPtr, 8u);
            if (pSysId >= desc.nbTotalParticleSystems)
                continue;

            uint8_t* psPtr = desc.particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
            if (pIdx >= avbdSpvLdU32(psPtr, 116u))
                continue;

            float4* sortedPos = *((float4**)(psPtr + 24u));
            const float4 pNp4 = sortedPos[pIdx];
            if (!(pNp4.w > 0.0f))
                continue;
            float4* sortedOrigPos = *((float4**)(psPtr + 392u));
            const float4 p04 = sortedOrigPos[pIdx];

            const uint sbSlot = pair1 >> 20u;
            const uint simTetIdx = pair1 & AVBD_VOL_MAX_TET_ID;
            if (sbSlot >= vp.numSoftBodySlots || simTetIdx == AVBD_VOL_MAX_TET_ID)
                continue;
            const uint actVol = vp.slotToActive[sbSlot];
            if (actVol >= vp.nbActiveActors)
                continue;
            const AvbdVolumeActorDescSpv act = vp.actors[actVol];
            if (simTetIdx >= act.tetCount)
                continue;

            const AvbdNodalVolumeElementSpv elem = vp.elements[act.tetBase + simTetIdx];
            uint8_t* sbPtr = desc.softBodies + uint64_t(sbSlot) * 432ull;
            float4* sbSimPos = *((float4**)(sbPtr + 96u));
            uint16_t* sbMatIdx = *((uint16_t**)(sbPtr + 296u));

            const float4 np4 = desc.volNormalPens[i];
            PxgVec3 nOut = pxgVec3(-np4.x, -np4.y, -np4.z);
            const float nSq = pxgDot(nOut, nOut);
            if (!avbdIsFiniteV3(nOut) || !(nSq > 1.0e-12f) || !avbdIsFiniteF(np4.w))
                continue;
            nOut = nOut * rsqrt(nSq);

            const float4 bary = desc.volBarycentrics[i];
            const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
            uint nodes[4] = { 0u, 0u, 0u, 0u };
            float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            uint arity = 0u;
            float wSum = 0.0f;
            for (uint k = 0u; k < 4u; ++k)
            {
                if (avbdIsFiniteF(rawW[k]) && rawW[k] > 1.0e-5f)
                {
                    nodes[arity] = elem.nodes[k];
                    wts[arity] = rawW[k];
                    wSum += rawW[k];
                    ++arity;
                }
            }
            if (arity == 0u || !(wSum > 1.0e-4f))
                continue;

            const float invSum = 1.0f / wSum;
            PxgVec3 qNp = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                wts[k] *= invSum;
                const uint localV = nodes[k] - act.vertexBase;
                const float4 v4 = sbSimPos[localV];
                qNp = qNp + pxgVec3(v4.x, v4.y, v4.z) * wts[k];
            }

            const PxgVec3 pNp = pxgVec3(pNp4.x, pNp4.y, pNp4.z);
            const PxgVec3 p0 = pxgVec3(p04.x, p04.y, p04.z);
            const float gapBase = np4.w - pxgDot(pNp - qNp, nOut);
            const float g0 = gapBase + pxgDot(p0 - qNp, nOut);
            if (!avbdIsFiniteF(g0))
                continue;

            uint* phases = *((uint**)(psPtr + 40u));
            uint16_t* phaseToMat = *((uint16_t**)(psPtr + 600u));
            uint8_t* psMaterials = *((uint8_t**)(psPtr + 80u));
            const uint matStride = avbdSpvLdU32(psPtr, 592u);
            const uint mi = uint(phaseToMat[phases[pIdx] & AVBD_PARTICLE_PHASE_GROUP_MASK]);
            const float psFric = avbdSpvLdF32(psMaterials + uint64_t(mi) * uint64_t(matStride), 0u);

            float volFric = 0.0f;
            if (uint64_t(desc.volMaterials) != 0ull && desc.volMaterialCount > 0u && uint64_t(sbMatIdx) != 0ull)
            {
                const uint vm = uint(sbMatIdx[simTetIdx]);
                if (vm < desc.volMaterialCount)
                    volFric = avbdSpvLdF32(desc.volMaterials + uint64_t(vm) * 32ull, 8u);
            }

            const uint rIdx = pxgAtomicAdd(desc.rowCount, 1u);
            if (rIdx >= desc.rowCapacity)
                continue;

            const float massP = 1.0f / pNp4.w;
            const float rho = outerItersF * massP * invH2;
            AvbdGpuParticleFemContactRow row;
            row.normal = nOut;
            row.gap = g0;
            row.dual = pxgVec3Zero();
            row.rho = rho;
            for (uint k = 0u; k < 3u; ++k)
                row.weights[k] = wts[k];
            for (uint k = 0u; k < 4u; ++k)
                row.nodes[k] = nodes[k];
            row.particleIdx = pIdx;
            row.femVertBase = desc.totalClothVerts;
            row.sysAndSlot = (pSysId << 16u) | (actVol & 0xFFFFu);
            row.friction = 0.5f * (max(0.0f, psFric) + max(0.0f, volFric));
            row.arityAndFlags = (arity & 7u) | ((AVBD_PFEM_ACTIVE | AVBD_PFEM_IS_VOLUME) << 4u);
            desc.rows[rIdx] = row;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemResetLoadsLaunch(
    AvbdGpuParticleFemDescSpv* descPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescSpv desc = *descPtr;
    if (uint64_t(desc.vertLoads) == 0ull)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint gv = tid; gv < desc.totalFemVerts; gv += stride)
    {
        PxgVec3 refP = pxgVec3Zero();
        if (gv < desc.totalClothVerts && uint64_t(desc.cloths) != 0ull &&
            uint64_t(desc.activeClothVertOffsets) != 0ull && uint64_t(desc.activeClothSlots) != 0ull)
        {
            uint lo = 0u;
            uint hi = desc.nbActiveCloths;
            while (lo + 1u < hi)
            {
                const uint mid = (lo + hi) >> 1u;
                if (desc.activeClothVertOffsets[mid] <= gv)
                    lo = mid;
                else
                    hi = mid;
            }
            const uint cSlot = desc.activeClothSlots[lo];
            const uint localV = gv - desc.activeClothVertOffsets[lo];
            const AvbdSurfClothViewSpv cl = avbdSurfLdClothSpv(desc.cloths, cSlot);
            const float4 p4 = cl.positionInvMass[localV];
            refP = pxgVec3(p4.x, p4.y, p4.z);
        }
        else if (gv >= desc.totalClothVerts && uint64_t(desc.volPool) != 0ull)
        {
            const uint volV = gv - desc.totalClothVerts;
            if (volV < desc.volPool->totalVerts)
                refP = desc.volPool->posCurr[volV];
        }

        AvbdGpuParticleFemVertLoad ld;
        ld.gx = 0.0f; ld.gy = 0.0f; ld.gz = 0.0f;
        ld.h00 = 0.0f; ld.h01 = 0.0f; ld.h02 = 0.0f;
        ld.h11 = 0.0f; ld.h12 = 0.0f; ld.h22 = 0.0f;
        ld.refX = refP.x; ld.refY = refP.y; ld.refZ = refP.z;
        desc.vertLoads[gv] = ld;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemAccumLoadsLaunch(
    AvbdGpuParticleFemDescSpv* descPtr,
    float timeAlpha,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescSpv desc = *descPtr;
    if (uint64_t(desc.rows) == 0ull || uint64_t(desc.rowCount) == 0ull ||
        uint64_t(desc.particleSystems) == 0ull || uint64_t(desc.vertLoads) == 0ull)
        return;

    const uint numRows = min(*desc.rowCount, desc.rowCapacity);
    if (numRows == 0u)
        return;

    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numRows; i += stride)
    {
        const AvbdGpuParticleFemContactRow row = desc.rows[i];
        const uint flags = row.arityAndFlags >> 4u;
        if ((flags & AVBD_PFEM_ACTIVE) == 0u)
            continue;
        const uint arity = row.arityAndFlags & 7u;

        const uint pSysId = row.sysAndSlot >> 16u;
        const uint aSlot = row.sysAndSlot & 0xFFFFu;
        uint8_t* psPtr = desc.particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
        const uint pIdx = row.particleIdx;
        float4* sortedPos = *((float4**)(psPtr + 24u));
        float4* sortedOrigPos = *((float4**)(psPtr + 392u));
        const float4 p4 = sortedPos[pIdx];
        const float4 p04 = sortedOrigPos[pIdx];
        const PxgVec3 dpP = pxgVec3(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

        const bool isVol = (flags & AVBD_PFEM_IS_VOLUME) != 0u;
        PxgVec3 qDisp = pxgVec3Zero();
        float invMassV[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (isVol)
        {
            if (uint64_t(desc.volPool) == 0ull)
                continue;
            const AvbdGlobalVolumePoolSpv vp = *desc.volPool;
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = row.nodes[k];
                invMassV[k] = vp.invMass[v];
                qDisp = qDisp + (vp.posCurr[v] - vp.posStart[v]) * avbdPfemWeightSpv(row, k);
            }
        }
        else
        {
            const AvbdSurfClothViewSpv cl = avbdSurfLdClothSpv(desc.cloths, aSlot);
            const uint actCloth = desc.clothSlotToActive[aSlot];
            const AvbdSurfTableSpv tab = desc.clothTables[actCloth];
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = row.nodes[k];
                const float4 v4 = cl.positionInvMass[v];
                invMassV[k] = v4.w;
                qDisp = qDisp + (pxgVec3(v4.x, v4.y, v4.z) - tab.state[v].start) * avbdPfemWeightSpv(row, k);
            }
        }

        const PxgVec3 delta = dpP - qDisp * timeAlpha;
        const float rhoT = row.rho * (1.0f / AVBD_CONTACT_CONDITIONING);
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
        if (ev.sn == 0.0f && pxgDot(ev.force, ev.force) == 0.0f)
            continue;

        const PxgMat33 hMat = avbdSoftContactHessian3(row.normal, ev);
        const float h00 = hMat.column0.x, h01 = hMat.column0.y, h02 = hMat.column0.z;
        const float h11 = hMat.column1.y, h12 = hMat.column1.z, h22 = hMat.column2.z;

        for (uint k = 0u; k < arity; ++k)
        {
            if (!(invMassV[k] > 0.0f))
                continue;
            const uint gv = row.femVertBase + row.nodes[k];
            if (gv >= desc.totalFemVerts)
                continue;
            const float b = avbdPfemWeightSpv(row, k);
            const float ab2 = timeAlpha * b * b;
            AvbdGpuParticleFemVertLoad* dst = &desc.vertLoads[gv];
            pxgAtomicAdd(&dst->gx, -b * ev.force.x);
            pxgAtomicAdd(&dst->gy, -b * ev.force.y);
            pxgAtomicAdd(&dst->gz, -b * ev.force.z);
            pxgAtomicAdd(&dst->h00, ab2 * h00);
            pxgAtomicAdd(&dst->h01, ab2 * h01);
            pxgAtomicAdd(&dst->h02, ab2 * h02);
            pxgAtomicAdd(&dst->h11, ab2 * h11);
            pxgAtomicAdd(&dst->h12, ab2 * h12);
            pxgAtomicAdd(&dst->h22, ab2 * h22);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemProjectLaunch(
    AvbdGpuParticleFemDescSpv* descPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    float timeAlpha,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const AvbdGpuParticleFemDescSpv desc = *descPtr;
    if (uint64_t(desc.rows) == 0ull || uint64_t(desc.rowCount) == 0ull || uint64_t(desc.particleSystems) == 0ull)
        return;

    const uint numRows = min(*desc.rowCount, desc.rowCapacity);
    if (numRows == 0u)
        return;

    const float dt = sharedDesc->dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const float subDt = dt * invOuterIters;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numRows; i += stride)
    {
        const AvbdGpuParticleFemContactRow row = desc.rows[i];
        const uint flags = row.arityAndFlags >> 4u;
        if ((flags & AVBD_PFEM_ACTIVE) == 0u)
            continue;
        const uint arity = row.arityAndFlags & 7u;

        const uint pSysId = row.sysAndSlot >> 16u;
        const uint aSlot = row.sysAndSlot & 0xFFFFu;
        uint8_t* psPtr = desc.particleSystems + uint64_t(pSysId) * uint64_t(AVBD_PARTICLE_SYSTEM_STRIDE);
        const uint pIdx = row.particleIdx;
        float4* sortedPos = *((float4**)(psPtr + 24u));
        float4* sortedOrigPos = *((float4**)(psPtr + 392u));
        float4* sortedVel = *((float4**)(psPtr + 32u));
        const float restOffset = avbdSpvLdF32(psPtr, 268u);

        const float4 p4 = sortedPos[pIdx];
        const float4 p04 = sortedOrigPos[pIdx];
        const PxgVec3 dpP = pxgVec3(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

        const bool isVol = (flags & AVBD_PFEM_IS_VOLUME) != 0u;
        PxgVec3 qDisp = pxgVec3Zero();
        if (isVol)
        {
            if (uint64_t(desc.volPool) == 0ull)
                continue;
            const AvbdGlobalVolumePoolSpv vp = *desc.volPool;
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = row.nodes[k];
                qDisp = qDisp + (vp.posCurr[v] - vp.posStart[v]) * avbdPfemWeightSpv(row, k);
            }
        }
        else
        {
            const AvbdSurfClothViewSpv cl = avbdSurfLdClothSpv(desc.cloths, aSlot);
            const uint actCloth = desc.clothSlotToActive[aSlot];
            const AvbdSurfTableSpv tab = desc.clothTables[actCloth];
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = row.nodes[k];
                const float4 v4 = cl.positionInvMass[v];
                qDisp = qDisp + (pxgVec3(v4.x, v4.y, v4.z) - tab.state[v].start) * avbdPfemWeightSpv(row, k);
            }
        }

        const PxgVec3 delta = dpP - qDisp * timeAlpha;

        const float rhoT = row.rho * (1.0f / AVBD_CONTACT_CONDITIONING);
        const AvbdSoftContactEval evDual = avbdSoftEvalContactLaw(
            row.normal, row.gap, row.rho, rhoT, row.friction, row.dual, delta);
        desc.rows[i].dual = evDual.force;

        const float4 v4 = sortedVel[pIdx];
        const PxgVec3 subRel = pxgVec3(v4.x, v4.y, v4.z) * subDt - qDisp * invOuterIters;
        const PxgVec3 subSlip = subRel - row.normal * pxgDot(subRel, row.normal);
        const PxgVec3 deltaProj = row.normal * pxgDot(delta, row.normal) + subSlip;

        const float massP = (p04.w > 0.0f) ? (1.0f / p04.w) : 0.0f;
        const float physRho = massP * invH2;
        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float projRho = boundaryScale * physRho;
        const float projFric = (projRho > 0.0f) ? (row.friction * (physRho / projRho)) : 0.0f;
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            row.normal, row.gap, projRho, projRho, projFric, pxgVec3Zero(), deltaProj);

        const PxgVec3 fParticle = -ev.force;
        PxgVec3 diagH = pxgVec3Zero();
        if (ev.sn > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(row.normal, ev.sn);
        const float k0 = ev.stick ? ev.st0 : ev.st1;
        if (k0 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis0, k0);
        if (ev.st1 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis1, ev.st1);

        if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
        {
            float* forceAccum = *((float**)(psPtr + 152u));
            float* hessAccum = *((float**)(psPtr + 368u));
            const uint fOff = pIdx * 4u;
            pxgAtomicAdd(forceAccum + fOff + 0u, fParticle.x);
            pxgAtomicAdd(forceAccum + fOff + 1u, fParticle.y);
            pxgAtomicAdd(forceAccum + fOff + 2u, fParticle.z);
            pxgAtomicAdd(forceAccum + fOff + 3u, 1.0f);
            pxgAtomicAdd(hessAccum + fOff + 0u, diagH.x);
            pxgAtomicAdd(hessAccum + fOff + 1u, diagH.y);
            pxgAtomicAdd(hessAccum + fOff + 2u, diagH.z);
            if (timeAlpha <= invOuterIters * 1.5f)
            {
                const float splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
                    ? iter.particleSplitImpulseThreshold : 0.20f;
                const float excessPen = -row.gap - splitFrac * restOffset;
                if (excessPen > 0.0f)
                    pxgAtomicAdd(hessAccum + fOff + 3u, excessPen);
            }
        }
    }
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL Mega-Arena implementation
// ===========================================================================

struct AvbdGpuParticleFemDescWgsl
{
    uint particleSystems;
    uint nbTotalParticleSystems;
    uint cloths;
    uint clothTables;
    uint clothSlotToActive;
    uint activeClothVertOffsets;
    uint activeClothSlots;
    uint nbActiveCloths;
    uint numClothSlots;
    uint totalClothVerts;
    uint softBodies;
    uint volPool;
    uint totalFemVerts;
    uint clothContactInfos;
    uint clothNormalPens;
    uint clothBarycentrics;
    uint clothContactCount;
    uint clothContactCapacity;
    uint volContactInfos;
    uint volNormalPens;
    uint volBarycentrics;
    uint volContactCount;
    uint volContactCapacity;
    uint clothMaterials;
    uint clothMaterialCount;
    uint volMaterials;
    uint volMaterialCount;
    uint rows;
    uint rowCount;
    uint rowCapacity;
    uint vertLoads;
};

AvbdGpuParticleFemDescWgsl avbdPartLdFemDescWgsl(uint b)
{
    AvbdGpuParticleFemDescWgsl d;
    d.particleSystems = pxgArenaU(b + 0u);
    d.nbTotalParticleSystems = pxgArenaU(b + 8u);
    d.cloths = pxgArenaU(b + 16u);
    d.clothTables = pxgArenaU(b + 24u);
    d.clothSlotToActive = pxgArenaU(b + 32u);
    d.activeClothVertOffsets = pxgArenaU(b + 40u);
    d.activeClothSlots = pxgArenaU(b + 48u);
    d.nbActiveCloths = pxgArenaU(b + 56u);
    d.numClothSlots = pxgArenaU(b + 60u);
    d.totalClothVerts = pxgArenaU(b + 64u);
    d.softBodies = pxgArenaU(b + 72u);
    d.volPool = pxgArenaU(b + 80u);
    d.totalFemVerts = pxgArenaU(b + 88u);
    d.clothContactInfos = pxgArenaU(b + 96u);
    d.clothNormalPens = pxgArenaU(b + 104u);
    d.clothBarycentrics = pxgArenaU(b + 112u);
    d.clothContactCount = pxgArenaU(b + 120u);
    d.clothContactCapacity = pxgArenaU(b + 128u);
    d.volContactInfos = pxgArenaU(b + 136u);
    d.volNormalPens = pxgArenaU(b + 144u);
    d.volBarycentrics = pxgArenaU(b + 152u);
    d.volContactCount = pxgArenaU(b + 160u);
    d.volContactCapacity = pxgArenaU(b + 168u);
    d.clothMaterials = pxgArenaU(b + 176u);
    d.clothMaterialCount = pxgArenaU(b + 184u);
    d.volMaterials = pxgArenaU(b + 192u);
    d.volMaterialCount = pxgArenaU(b + 200u);
    d.rows = pxgArenaU(b + 208u);
    d.rowCount = pxgArenaU(b + 216u);
    d.rowCapacity = pxgArenaU(b + 224u);
    d.vertLoads = pxgArenaU(b + 232u);
    return d;
}

PxgVec3 avbdParticleEvalRigidDispWgsl(
    uint livePoses, uint bodiesCold, uint totalBodies, uint bodyId,
    PxgVec3 localAnchor,
    out PxgVec3 outRArm)
{
    if (bodyId == 0u || bodyId >= totalBodies)
    {
        outRArm = pxgVec3Zero();
        return pxgVec3Zero();
    }
    const uint lpBase = livePoses + bodyId * 32u;
    const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
    const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
    const PxgTransform t0 = pxgArenaLdTransform(bodiesCold + bodyId * 112u + 0u);
    outRArm = pxgQuatRotate(lpQ, localAnchor);
    return (lpP + outRArm) - (t0.p + pxgQuatRotate(t0.q, localAnchor));
}

void avbdParticleZeroContactRowWgsl(uint rowAddr)
{
    for (uint k = 0u; k < 16u; ++k)
        pxgArenaSetU(rowAddr + k * 4u, 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticlePrepareContactsLaunch(
    uint particleSystems,
    uint rawContacts,
    uint rawContactCount,
    uint prePrepDesc,
    uint sharedDesc,
    float outerItersF,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (iter.particleContactRows == 0u || rawContacts == 0u || rawContactCount == 0u)
        return;

    const uint numContacts = min(pxgArenaU(rawContactCount), iter.particleContactCapacity);
    if (numContacts == 0u)
        return;

    const float dt = iter.dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint solverBodyIndices = (prePrepDesc != 0u) ? pxgArenaU(prePrepDesc + 272u) : 0u;

    for (uint i = tid; i < numContacts; i += stride)
    {
        const uint rowAddr = iter.particleContactRows + i * 64u;
        const uint cAddr = rawContacts + i * 32u;
        const float4 nPen = pxgArenaLdFloat4(cAddr + 0u);
        const PxgNodeIndexWgsl rigidId = pxgArenaLdNodeIndexWgsl(cAddr + 16u);
        const uint particleIdx = pxgArenaU(cAddr + 24u);
        const uint particleSysId = pxgArenaU(cAddr + 28u);

        const uint psBase = particleSystems + particleSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
        const uint numParticles = pxgArenaU(psBase + 116u);
        if (particleIdx >= numParticles)
        {
            avbdParticleZeroContactRowWgsl(rowAddr);
            continue;
        }

        const uint sortedOrigPos = pxgArenaU(psBase + 392u);
        const float4 origPos4 = pxgArenaLdFloat4(sortedOrigPos + particleIdx * 16u);
        const float invMassP = origPos4.w;
        if (!(invMassP > 0.0f))
        {
            avbdParticleZeroContactRowWgsl(rowAddr);
            continue;
        }

        const PxgVec3 nOut = pxgVec3(nPen.x, nPen.y, nPen.z);
        const float nLenSq = pxgDot(nOut, nOut);
        const float g0 = nPen.w;
        if (!(nLenSq > 0.25f) || !avbdIsFiniteV3(nOut) || !avbdIsFiniteF(g0))
        {
            avbdParticleZeroContactRowWgsl(rowAddr);
            continue;
        }
        const PxgVec3 nUnit = nOut * rsqrt(nLenSq);

        uint bodyId = 0u;
        bool validBody = true;
        if (avbdNodeIsArtiWgsl(rigidId))
        {
            if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
            {
                validBody = false;
            }
            else
            {
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(rigidId) * 224u + 176u);
                if (artiRemapId >= iter.totalArticulationCapacity)
                {
                    validBody = false;
                }
                else
                {
                    const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
                    if (base == 0xFFFFFFFFu)
                        validBody = false;
                    else
                        bodyId = base + avbdNodeArtiLinkIdWgsl(rigidId);
                }
            }
        }
        else if (!avbdNodeIsStaticWgsl(rigidId))
        {
            if (solverBodyIndices != 0u)
                bodyId = pxgArenaU(solverBodyIndices + avbdNodeIdWgsl(rigidId) * 4u);
            else
                validBody = false;
        }

        if (!validBody || (bodyId != 0u && bodyId >= iter.totalBodies))
        {
            avbdParticleZeroContactRowWgsl(rowAddr);
            continue;
        }

        const uint phases = pxgArenaU(psBase + 40u);
        const uint phaseToMat = pxgArenaU(psBase + 600u);
        const uint psMaterials = pxgArenaU(psBase + 80u);
        const uint matStride = pxgArenaU(psBase + 592u);
        const float restOffset = pxgArenaF(psBase + 268u);

        const uint phase = pxgArenaU(phases + particleIdx * 4u);
        const uint group = phase & AVBD_PARTICLE_PHASE_GROUP_MASK;
        const uint mi = pxgArenaLdU16(phaseToMat + group * 2u);
        const uint matAddr = psMaterials + mi * matStride;
        const float matFriction = pxgArenaF(matAddr + 0u);

        const PxgVec3 pOrig = pxgVec3(origPos4.x, origPos4.y, origPos4.z);
        const PxgVec3 pSurf = pOrig - nUnit * g0;

        PxgVec3 localAnchor = pxgVec3Zero();
        bool isDyn = false;
        if (bodyId != 0u && iter.bodiesCold != 0u && iter.livePoses != 0u)
        {
            const PxgTransform t0 = pxgArenaLdTransform(iter.bodiesCold + bodyId * 112u + 0u);
            localAnchor = pxgQuatRotateInv(t0.q, pSurf - t0.p);
            isDyn = (pxgArenaU(iter.livePoses + bodyId * 32u + 12u) != 0u);
        }

        const float massP = 1.0f / invMassP;
        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float rho = isDyn ? (outerItersF * massP * invH2) : (boundaryScale * massP * invH2);

        pxgArenaStVec3(rowAddr + 0u, nUnit);
        pxgArenaSetF(rowAddr + 12u, g0);
        pxgArenaStVec3(rowAddr + 16u, localAnchor);
        pxgArenaSetF(rowAddr + 28u, rho);
        pxgArenaStVec3(rowAddr + 32u, pxgVec3Zero());
        pxgArenaSetF(rowAddr + 44u, max(0.0f, matFriction));
        pxgArenaSetU(rowAddr + 48u, bodyId);
        pxgArenaSetU(rowAddr + 52u, particleIdx);
        const uint rowFlags = AVBD_PARTICLE_CONTACT_ACTIVE | (isDyn ? AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID : 0u);
        pxgArenaSetU(rowAddr + 56u, (particleSysId << 4u) | (rowFlags & 0xFu));
        pxgArenaSetF(rowAddr + 60u, invMassP);

        if (isDyn)
        {
            if (iter.particleDynContactCounter != 0u)
                pxgArenaAtomicAddU(iter.particleDynContactCounter, 1u);
            if (iter.particleRigidWrenches != 0u && bodyId < iter.totalBodies)
            {
                const uint wAddr = iter.particleRigidWrenches + bodyId * 144u;
                pxgArenaAtomicAddU(wAddr + 108u, 1u);
                pxgArenaAtomicAddF(wAddr + 0u, rho);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleResetWrenchesLaunch(
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.particleRigidWrenches == 0u)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && iter.particleDynContactCounter != 0u)
        pxgArenaSetU(iter.particleDynContactCounter, 0u);
    for (uint b = tid; b < iter.totalBodies; b += stride)
    {
        const uint wAddr = iter.particleRigidWrenches + b * 144u;
        for (uint k = 0u; k < 28u; ++k)
            pxgArenaSetU(wAddr + k * 4u, 0u);
        PxgVec3 refP = pxgVec3Zero();
        PxgQuat refQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        if (iter.livePoses != 0u)
        {
            const uint lpBase = iter.livePoses + b * 32u;
            refP = pxgArenaLdVec3(lpBase + 0u);
            refQ = pxgArenaLdQuat(lpBase + 16u);
        }
        pxgArenaStVec3(wAddr + 112u, refP);
        pxgArenaSetF(wAddr + 124u, 0.0f);
        pxgArenaStQuat(wAddr + 128u, refQ);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleAccumRigidWrenchLaunch(
    uint particleSystems,
    uint sharedDesc,
    float timeAlpha,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(iter.particleContactRows == 0u || iter.particleContactCount == 0u || iter.particleRigidWrenches == 0u))
        return;

    const uint numContacts = pxgWgUniform(min(pxgArenaU(iter.particleContactCount), iter.particleContactCapacity));
    if (numContacts == 0u)
        return;

    const uint stride = max(256u, pxgGridDimX() * 256u);
    const uint alignedEnd = (numContacts + 31u) & ~31u;
    const uint warpIdx = gtid.x >> 5u;
    const uint lane = gtid.x & 31u;

    for (uint base = gid.x * 256u; base < alignedEnd; base += stride)
    {
        const uint i = base + gtid.x;
        uint bodyId = PXG_MAX_U32;
        float hLoc[21];
        for (uint k = 0u; k < 21u; ++k) hLoc[k] = 0.0f;
        float rhsLoc[6];
        for (uint k = 0u; k < 6u; ++k) rhsLoc[k] = 0.0f;
        uint cntLoc = 0u;

        if (i < numContacts)
        {
            const uint rowAddr = iter.particleContactRows + i * 64u;
            const uint sysAndFlags = pxgArenaU(rowAddr + 56u);
            const uint flags = sysAndFlags & 0xFu;
            const uint rBody = pxgArenaU(rowAddr + 48u);
            const uint want = AVBD_PARTICLE_CONTACT_ACTIVE | AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID;
            if ((flags & want) == want && rBody > 0u && rBody < iter.totalBodies)
            {
                const uint pSysId = sysAndFlags >> 4u;
                const uint pIdx = pxgArenaU(rowAddr + 52u);
                const uint psBase = particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
                const uint sortedDp = pxgArenaU(psBase + 160u);
                const float4 dp4 = pxgArenaLdFloat4(sortedDp + pIdx * 16u);
                const PxgVec3 dp = pxgVec3(dp4.x, dp4.y, dp4.z);

                const PxgVec3 normal = pxgArenaLdVec3(rowAddr + 0u);
                const float gap = pxgArenaF(rowAddr + 12u);
                const PxgVec3 localAnchor = pxgArenaLdVec3(rowAddr + 16u);
                const float rho = pxgArenaF(rowAddr + 28u);
                const PxgVec3 dual = pxgArenaLdVec3(rowAddr + 32u);
                const float friction = pxgArenaF(rowAddr + 44u);
                const float rhoT = rho * (1.0f / AVBD_CONTACT_CONDITIONING);

                PxgVec3 rArm;
                const PxgVec3 rigidDisp = avbdParticleEvalRigidDispWgsl(
                    iter.livePoses, iter.bodiesCold, iter.totalBodies, rBody, localAnchor, rArm);
                const PxgVec3 delta = dp - rigidDisp * timeAlpha;

                const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                    normal, gap, rho, rhoT, friction, dual, delta);

                if (ev.sn > 0.0f || pxgDot(ev.force, ev.force) > 0.0f)
                {
                    bodyId = rBody;
                    cntLoc = 1u;
                    const PxgVec3 tau = pxgCross(rArm, ev.force);
                    rhsLoc[0] = ev.force.x;
                    rhsLoc[1] = ev.force.y;
                    rhsLoc[2] = ev.force.z;
                    rhsLoc[3] = tau.x;
                    rhsLoc[4] = tau.y;
                    rhsLoc[5] = tau.z;

                    if (ev.sn > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, normal, rArm, ev.sn * timeAlpha);
                    const float k0 = ev.stick ? ev.st0 : ev.st1;
                    if (k0 > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, ev.tAxis0, rArm, k0 * timeAlpha);
                    if (ev.st1 > 0.0f)
                        avbdSoftAccumAxisHessian6Arr(hLoc, ev.tAxis1, rArm, ev.st1 * timeAlpha);
                }
            }
        }

        if (lane == 0u) gAvbdPartShBody[warpIdx] = bodyId;
        if (gtid.x == 0u) gAvbdPartShAnySame = 0u;
        pxgStorageGroupBarrier();
        if (bodyId != gAvbdPartShBody[warpIdx]) gAvbdPartShBody[warpIdx] = PXG_MAX_U32;
        pxgStorageGroupBarrier();
        const bool warpAllSame = (gAvbdPartShBody[warpIdx] != PXG_MAX_U32);
        if (lane == 0u && warpAllSame) gAvbdPartShAnySame = 1u;
        if (pxgWgUniformB(gAvbdPartShAnySame != 0u))
        {
            const uint shBase = gtid.x * 7u;
            for (uint batch = 0u; batch < 4u; ++batch)
            {
                if (batch < 3u)
                {
                    const uint hOff = batch * 7u;
                    for (uint m = 0u; m < 7u; ++m)
                        gAvbdPartShRed[shBase + m] = hLoc[hOff + m];
                }
                else
                {
                    for (uint m = 0u; m < 6u; ++m)
                        gAvbdPartShRed[shBase + m] = rhsLoc[m];
                    gAvbdPartShRed[shBase + 6u] = float(cntLoc);
                }
                pxgStorageGroupBarrier();
                for (uint off = 16u; off > 0u; off >>= 1u)
                {
                    if (lane < off)
                    {
                        const uint peerBase = (gtid.x + off) * 7u;
                        for (uint m = 0u; m < 7u; ++m)
                            gAvbdPartShRed[shBase + m] += gAvbdPartShRed[peerBase + m];
                    }
                    pxgStorageGroupBarrier();
                }
                if (warpAllSame && lane == 0u)
                {
                    const uint wAddr = iter.particleRigidWrenches + bodyId * 144u;
                    if (batch < 3u)
                    {
                        const uint hOff = batch * 7u;
                        for (uint m = 0u; m < 7u; ++m)
                        {
                            const float v = gAvbdPartShRed[shBase + m];
                            if (v != 0.0f) pxgArenaAtomicAddF(wAddr + (hOff + m) * 4u, v);
                        }
                    }
                    else
                    {
                        for (uint m = 0u; m < 6u; ++m)
                        {
                            const float v = gAvbdPartShRed[shBase + m];
                            if (v != 0.0f) pxgArenaAtomicAddF(wAddr + 84u + m * 4u, v);
                        }
                        const uint cSum = uint(gAvbdPartShRed[shBase + 6u] + 0.5f);
                        if (cSum != 0u) pxgArenaAtomicAddU(wAddr + 108u, cSum);
                    }
                }
            }
        }
        if (!warpAllSame && cntLoc != 0u)
        {
            const uint wAddr = iter.particleRigidWrenches + bodyId * 144u;
            for (uint k = 0u; k < 21u; ++k)
                if (hLoc[k] != 0.0f) pxgArenaAtomicAddF(wAddr + k * 4u, hLoc[k]);
            for (uint k = 0u; k < 6u; ++k)
                if (rhsLoc[k] != 0.0f) pxgArenaAtomicAddF(wAddr + 84u + k * 4u, rhsLoc[k]);
            pxgArenaAtomicAddU(wAddr + 108u, cntLoc);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleProjectContactsLaunch(
    uint particleSystems,
    uint sharedDesc,
    float timeAlpha,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.particleContactRows == 0u || iter.particleContactCount == 0u)
        return;

    const uint numContacts = min(pxgArenaU(iter.particleContactCount), iter.particleContactCapacity);
    if (numContacts == 0u)
        return;

    const float dt = iter.dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const float subDt = dt * invOuterIters;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numContacts; i += stride)
    {
        const uint rowAddr = iter.particleContactRows + i * 64u;
        const uint sysAndFlags = pxgArenaU(rowAddr + 56u);
        const uint flags = sysAndFlags & 0xFu;
        if ((flags & AVBD_PARTICLE_CONTACT_ACTIVE) == 0u)
            continue;

        const uint pSysId = sysAndFlags >> 4u;
        const uint pIdx = pxgArenaU(rowAddr + 52u);
        const uint psBase = particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
        const uint sortedDp = pxgArenaU(psBase + 160u);
        const uint sortedVel = pxgArenaU(psBase + 32u);
        const float restOffset = pxgArenaF(psBase + 268u);

        const float4 dp4 = pxgArenaLdFloat4(sortedDp + pIdx * 16u);
        const PxgVec3 dp = pxgVec3(dp4.x, dp4.y, dp4.z);

        const PxgVec3 normal = pxgArenaLdVec3(rowAddr + 0u);
        const float gap = pxgArenaF(rowAddr + 12u);
        const PxgVec3 localAnchor = pxgArenaLdVec3(rowAddr + 16u);
        const float rho = pxgArenaF(rowAddr + 28u);
        const PxgVec3 dual = pxgArenaLdVec3(rowAddr + 32u);
        const float friction = pxgArenaF(rowAddr + 44u);
        const uint bodyId = pxgArenaU(rowAddr + 48u);
        const float invMassP = pxgArenaF(rowAddr + 60u);

        PxgVec3 rArm;
        const PxgVec3 rigidDisp = avbdParticleEvalRigidDispWgsl(
            iter.livePoses, iter.bodiesCold, iter.totalBodies, bodyId, localAnchor, rArm);
        const PxgVec3 delta = dp - rigidDisp * timeAlpha;

        const float massP = (invMassP > 0.0f) ? (1.0f / invMassP) : 0.0f;
        const float physRho = massP * invH2;
        if ((flags & AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID) != 0u)
        {
            const float rhoT = rho * (1.0f / AVBD_CONTACT_CONDITIONING);
            const AvbdSoftContactEval evDual = avbdSoftEvalContactLaw(
                normal, gap, rho, rhoT, friction, dual, delta);
            pxgArenaStVec3(rowAddr + 32u, evDual.force);
        }

        const float4 v4 = pxgArenaLdFloat4(sortedVel + pIdx * 16u);
        const PxgVec3 subRel = pxgVec3(v4.x, v4.y, v4.z) * subDt - rigidDisp * invOuterIters;
        const PxgVec3 subSlip = subRel - normal * pxgDot(subRel, normal);
        const PxgVec3 deltaProj = normal * pxgDot(delta, normal) + subSlip;

        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float projRho = boundaryScale * physRho;
        const float projFric = (projRho > 0.0f) ? (friction * (physRho / projRho)) : 0.0f;

        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            normal, gap, projRho, projRho, projFric, pxgVec3Zero(), deltaProj);

        const PxgVec3 fParticle = -ev.force;
        PxgVec3 diagH = pxgVec3Zero();
        if (ev.sn > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(normal, ev.sn);
        const float k0 = ev.stick ? ev.st0 : ev.st1;
        if (k0 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis0, k0);
        if (ev.st1 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis1, ev.st1);

        if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
        {
            const uint fAddr = pxgArenaU(psBase + 152u) + pIdx * 16u;
            const uint hAddr = pxgArenaU(psBase + 368u) + pIdx * 16u;
            pxgArenaAtomicAddF(fAddr + 0u, fParticle.x);
            pxgArenaAtomicAddF(fAddr + 4u, fParticle.y);
            pxgArenaAtomicAddF(fAddr + 8u, fParticle.z);
            pxgArenaAtomicAddF(fAddr + 12u, 1.0f);
            pxgArenaAtomicAddF(hAddr + 0u, diagH.x);
            pxgArenaAtomicAddF(hAddr + 4u, diagH.y);
            pxgArenaAtomicAddF(hAddr + 8u, diagH.z);
            if (timeAlpha <= invOuterIters * 1.5f)
            {
                const float splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
                    ? iter.particleSplitImpulseThreshold : 0.20f;
                const float excessPen = -gap - splitFrac * restOffset;
                if (excessPen > 0.0f)
                    pxgArenaAtomicAddF(hAddr + 12u, excessPen);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleApplyContactsLaunch(
    uint particleSystems,
    uint activeParticleSystems,
    uint sharedDesc,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint particleId = pxgArenaU(activeParticleSystems + gid.y * 4u);
    const uint psBase = particleSystems + particleId * AVBD_PARTICLE_SYSTEM_STRIDE;
    const uint numParticles = pxgArenaU(psBase + 116u);
    const uint p = gid.x * 256u + gtid.x;
    if (p >= numParticles)
        return;

    const uint forceAccum = pxgArenaU(psBase + 152u);
    const float4 f4 = pxgArenaLdFloat4(forceAccum + p * 16u);
    if (f4.w == 0.0f)
        return;

    const uint hessAccum = pxgArenaU(psBase + 368u);
    const float4 h4 = pxgArenaLdFloat4(hessAccum + p * 16u);

    const uint sortedPos = pxgArenaU(psBase + 24u);
    const uint sortedDp = pxgArenaU(psBase + 160u);
    const uint sortedVel = pxgArenaU(psBase + 32u);
    const float4 pos4 = pxgArenaLdFloat4(sortedPos + p * 16u);
    if (pos4.w > 0.0f)
    {
        const float dt = pxgArenaF(sharedDesc + 76u);
        const float massInvH2 = (dt > 0.0f) ? (1.0f / (pos4.w * dt * dt)) : 0.0f;
        const float dx = f4.x / (massInvH2 + h4.x);
        const float dy = f4.y / (massInvH2 + h4.y);
        const float dz = f4.z / (massInvH2 + h4.z);

        const float4 dp4 = pxgArenaLdFloat4(sortedDp + p * 16u);
        pxgArenaStFloat4(sortedPos + p * 16u, float4(pos4.x + dx, pos4.y + dy, pos4.z + dz, pos4.w));
        pxgArenaStFloat4(sortedDp + p * 16u, float4(dp4.x + dx, dp4.y + dy, dp4.z + dz, dp4.w));

        const float subDt = dt * invOuterIters;
        const float invSubDt = (subDt > 0.0f) ? (1.0f / subDt) : 0.0f;
        const PxgVec3 dPos = pxgVec3(dx, dy, dz);
        PxgVec3 dVel = dPos * invSubDt;
        if (h4.w > 0.0f)
        {
            const float dLenSq = pxgDot(dPos, dPos);
            if (dLenSq > 1.0e-12f)
            {
                const float dLen = sqrt(dLenSq);
                const float depLen = min(dLen, h4.w);
                const float dynLen = dLen - depLen;
                dVel = dPos * ((dynLen * invSubDt) / dLen);
            }
            else
            {
                dVel = pxgVec3Zero();
            }
        }

        const float4 v4 = pxgArenaLdFloat4(sortedVel + p * 16u);
        PxgVec3 vNew = pxgVec3(v4.x + dVel.x, v4.y + dVel.y, v4.z + dVel.z);
        const float maxVel = pxgArenaF(psBase + 316u);
        if (maxVel < 1.0e15f)
        {
            const float vNewSq = pxgDot(vNew, vNew);
            if (vNewSq > maxVel * maxVel)
                vNew = vNew * (maxVel * rsqrt(vNewSq));
        }
        pxgArenaStFloat4(sortedVel + p * 16u, float4(vNew.x, vNew.y, vNew.z, pos4.w));
    }

    pxgArenaStFloat4(forceAccum + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
    pxgArenaStFloat4(hessAccum + p * 16u, float4(0.0f, 0.0f, 0.0f, 0.0f));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemPrepareLaunch(
    uint descPtr,
    uint sharedDesc,
    float outerItersF,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescWgsl desc = avbdPartLdFemDescWgsl(descPtr);
    if (desc.rows == 0u || desc.rowCount == 0u || desc.particleSystems == 0u)
        return;

    const float dt = pxgArenaF(sharedDesc + 76u);
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    // 1) Compile raw particle-cloth narrowphase contacts.
    if (desc.cloths != 0u && desc.clothTables != 0u &&
        desc.clothSlotToActive != 0u && desc.activeClothVertOffsets != 0u &&
        desc.clothContactCount != 0u && desc.clothContactInfos != 0u &&
        desc.clothNormalPens != 0u && desc.clothBarycentrics != 0u)
    {
        const uint nbContacts = min(pxgArenaU(desc.clothContactCount), desc.clothContactCapacity);
        for (uint i = tid; i < nbContacts; i += stride)
        {
            const uint infoAddr = desc.clothContactInfos + i * 16u;
            const uint pIdx = pxgArenaU(infoAddr + 0u);
            const uint pSysId = pxgArenaU(infoAddr + 4u);
            const uint pair1 = pxgArenaU(infoAddr + 8u);
            if (pSysId >= desc.nbTotalParticleSystems)
                continue;

            const uint psBase = desc.particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
            if (pIdx >= pxgArenaU(psBase + 116u))
                continue;

            const float4 pNp4 = pxgArenaLdFloat4(pxgArenaU(psBase + 24u) + pIdx * 16u);
            if (!(pNp4.w > 0.0f))
                continue;
            const float4 p04 = pxgArenaLdFloat4(pxgArenaU(psBase + 392u) + pIdx * 16u);

            const uint cSlot = pair1 >> 20u;
            const uint triIdx = pair1 & AVBD_SURF_MAX_TRI_ID;
            if (cSlot >= desc.numClothSlots)
                continue;
            const uint actCloth = pxgArenaU(desc.clothSlotToActive + cSlot * 4u);
            if (actCloth >= desc.nbActiveCloths)
                continue;

            const AvbdSurfClothWgsl cl = avbdSurfLdClothWgsl(desc.cloths, cSlot);
            if (triIdx >= cl.nbTriangles)
                continue;
            const uint4 tri = pxgArenaLdUint4(cl.triVertIndices + triIdx * 16u);
            if (max(tri.x, max(tri.y, tri.z)) >= cl.nbVerts)
                continue;

            const float4 np4 = pxgArenaLdFloat4(desc.clothNormalPens + i * 16u);
            PxgVec3 nOut = pxgVec3(-np4.x, -np4.y, -np4.z);
            const float nSq = pxgDot(nOut, nOut);
            if (!avbdIsFiniteV3(nOut) || !(nSq > 1.0e-12f) || !avbdIsFiniteF(np4.w))
                continue;
            nOut = nOut * rsqrt(nSq);

            const float4 bary = pxgArenaLdFloat4(desc.clothBarycentrics + i * 16u);
            const float rawW[3] = { bary.x, bary.y, bary.z };
            const uint triIds[3] = { tri.x, tri.y, tri.z };
            uint nodes[4] = { 0u, 0u, 0u, 0u };
            float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            uint arity = 0u;
            float wSum = 0.0f;
            for (uint k = 0u; k < 3u; ++k)
            {
                if (avbdIsFiniteF(rawW[k]) && rawW[k] > 1.0e-5f)
                {
                    nodes[arity] = triIds[k];
                    wts[arity] = rawW[k];
                    wSum += rawW[k];
                    ++arity;
                }
            }
            if (arity == 0u || !(wSum > 1.0e-4f))
                continue;

            const float invSum = 1.0f / wSum;
            PxgVec3 qNp = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                wts[k] *= invSum;
                const float4 v4 = pxgArenaLdFloat4(cl.positionInvMass + nodes[k] * 16u);
                qNp = qNp + pxgVec3(v4.x, v4.y, v4.z) * wts[k];
            }

            const PxgVec3 pNp = pxgVec3(pNp4.x, pNp4.y, pNp4.z);
            const PxgVec3 p0 = pxgVec3(p04.x, p04.y, p04.z);
            const float gapBase = np4.w - pxgDot(pNp - qNp, nOut);
            const float g0 = gapBase + pxgDot(p0 - qNp, nOut);
            if (!avbdIsFiniteF(g0))
                continue;

            const uint phase = pxgArenaU(pxgArenaU(psBase + 40u) + pIdx * 4u);
            const uint mi = pxgArenaLdU16(pxgArenaU(psBase + 600u) + (phase & AVBD_PARTICLE_PHASE_GROUP_MASK) * 2u);
            const float psFric = pxgArenaF(pxgArenaU(psBase + 80u) + mi * pxgArenaU(psBase + 592u) + 0u);

            float clothFric = 0.0f;
            if (desc.clothMaterials != 0u && desc.clothMaterialCount > 0u && cl.materialIndices != 0u)
            {
                const uint cm = pxgArenaLdU16(cl.materialIndices + triIdx * 2u);
                if (cm < desc.clothMaterialCount)
                    clothFric = pxgArenaF(desc.clothMaterials + cm * 32u + 8u);
            }

            const uint rIdx = pxgArenaAtomicAddU(desc.rowCount, 1u);
            if (rIdx >= desc.rowCapacity)
                continue;

            const float massP = 1.0f / pNp4.w;
            const float rho = outerItersF * massP * invH2;
            const uint rAddr = desc.rows + rIdx * 80u;
            pxgArenaStVec3(rAddr + 0u, nOut);
            pxgArenaSetF(rAddr + 12u, g0);
            pxgArenaStVec3(rAddr + 16u, pxgVec3Zero());
            pxgArenaSetF(rAddr + 28u, rho);
            for (uint k = 0u; k < 3u; ++k)
                pxgArenaSetF(rAddr + 32u + k * 4u, wts[k]);
            pxgArenaSetF(rAddr + 44u, 0.5f * (max(0.0f, psFric) + max(0.0f, clothFric)));
            for (uint k = 0u; k < 4u; ++k)
                pxgArenaSetU(rAddr + 48u + k * 4u, nodes[k]);
            pxgArenaSetU(rAddr + 64u, pIdx);
            pxgArenaSetU(rAddr + 68u, pxgArenaU(desc.activeClothVertOffsets + actCloth * 4u));
            pxgArenaSetU(rAddr + 72u, (pSysId << 16u) | (cSlot & 0xFFFFu));
            pxgArenaSetU(rAddr + 76u, (arity & 7u) | (AVBD_PFEM_ACTIVE << 4u));

            const uint femAttCntPtr = pxgArenaU(desc.clothTables + actCloth * AVBD_SURF_TABLE_STRIDE + 704u);
            if (femAttCntPtr != 0u)
                pxgArenaAtomicAddU(femAttCntPtr, 1u);
        }
    }

    // 2) Compile raw particle-softbody narrowphase contacts.
    if (desc.softBodies != 0u && desc.volPool != 0u &&
        desc.volContactCount != 0u && desc.volContactInfos != 0u &&
        desc.volNormalPens != 0u && desc.volBarycentrics != 0u)
    {
        const AvbdVolPoolWgsl vp = avbdVolLdPoolWgsl(desc.volPool);
        if (vp.nbActiveActors > 0u && vp.slotToActive != 0u)
        {
            const uint nbContacts = min(pxgArenaU(desc.volContactCount), desc.volContactCapacity);
            for (uint i = tid; i < nbContacts; i += stride)
            {
                const uint infoAddr = desc.volContactInfos + i * 16u;
                const uint pIdx = pxgArenaU(infoAddr + 0u);
                const uint pSysId = pxgArenaU(infoAddr + 4u);
                const uint pair1 = pxgArenaU(infoAddr + 8u);
                if (pSysId >= desc.nbTotalParticleSystems)
                    continue;

                const uint psBase = desc.particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
                if (pIdx >= pxgArenaU(psBase + 116u))
                    continue;

                const float4 pNp4 = pxgArenaLdFloat4(pxgArenaU(psBase + 24u) + pIdx * 16u);
                if (!(pNp4.w > 0.0f))
                    continue;
                const float4 p04 = pxgArenaLdFloat4(pxgArenaU(psBase + 392u) + pIdx * 16u);

                const uint sbSlot = pair1 >> 20u;
                const uint simTetIdx = pair1 & AVBD_VOL_MAX_TET_ID;
                if (sbSlot >= vp.numSoftBodySlots || simTetIdx == AVBD_VOL_MAX_TET_ID)
                    continue;
                const uint actVol = pxgArenaU(vp.slotToActive + sbSlot * 4u);
                if (actVol >= vp.nbActiveActors)
                    continue;
                const AvbdVolActorWgsl act = avbdVolLdActorWgsl(vp.actors + actVol * 64u);
                if (simTetIdx >= act.tetCount)
                    continue;

                const uint elemAddr = vp.elements + (act.tetBase + simTetIdx) * 60u;
                const uint elemNodes[4] = {
                    pxgArenaU(elemAddr + 40u), pxgArenaU(elemAddr + 44u),
                    pxgArenaU(elemAddr + 48u), pxgArenaU(elemAddr + 52u)
                };
                const uint sbBase = desc.softBodies + sbSlot * 432u;
                const uint sbSimPos = pxgArenaU(sbBase + 96u);
                const uint sbMatIdx = pxgArenaU(sbBase + 296u);

                const float4 np4 = pxgArenaLdFloat4(desc.volNormalPens + i * 16u);
                PxgVec3 nOut = pxgVec3(-np4.x, -np4.y, -np4.z);
                const float nSq = pxgDot(nOut, nOut);
                if (!avbdIsFiniteV3(nOut) || !(nSq > 1.0e-12f) || !avbdIsFiniteF(np4.w))
                    continue;
                nOut = nOut * rsqrt(nSq);

                const float4 bary = pxgArenaLdFloat4(desc.volBarycentrics + i * 16u);
                const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
                uint nodes[4] = { 0u, 0u, 0u, 0u };
                float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                uint arity = 0u;
                float wSum = 0.0f;
                for (uint k = 0u; k < 4u; ++k)
                {
                    if (avbdIsFiniteF(rawW[k]) && rawW[k] > 1.0e-5f)
                    {
                        nodes[arity] = elemNodes[k];
                        wts[arity] = rawW[k];
                        wSum += rawW[k];
                        ++arity;
                    }
                }
                if (arity == 0u || !(wSum > 1.0e-4f))
                    continue;

                const float invSum = 1.0f / wSum;
                PxgVec3 qNp = pxgVec3Zero();
                for (uint k = 0u; k < arity; ++k)
                {
                    wts[k] *= invSum;
                    const uint localV = nodes[k] - act.vertexBase;
                    const float4 v4 = pxgArenaLdFloat4(sbSimPos + localV * 16u);
                    qNp = qNp + pxgVec3(v4.x, v4.y, v4.z) * wts[k];
                }

                const PxgVec3 pNp = pxgVec3(pNp4.x, pNp4.y, pNp4.z);
                const PxgVec3 p0 = pxgVec3(p04.x, p04.y, p04.z);
                const float gapBase = np4.w - pxgDot(pNp - qNp, nOut);
                const float g0 = gapBase + pxgDot(p0 - qNp, nOut);
                if (!avbdIsFiniteF(g0))
                    continue;

                const uint phase = pxgArenaU(pxgArenaU(psBase + 40u) + pIdx * 4u);
                const uint mi = pxgArenaLdU16(pxgArenaU(psBase + 600u) + (phase & AVBD_PARTICLE_PHASE_GROUP_MASK) * 2u);
                const float psFric = pxgArenaF(pxgArenaU(psBase + 80u) + mi * pxgArenaU(psBase + 592u) + 0u);

                float volFric = 0.0f;
                if (desc.volMaterials != 0u && desc.volMaterialCount > 0u && sbMatIdx != 0u)
                {
                    const uint vm = pxgArenaLdU16(sbMatIdx + simTetIdx * 2u);
                    if (vm < desc.volMaterialCount)
                        volFric = pxgArenaF(desc.volMaterials + vm * 32u + 8u);
                }

                const uint rIdx = pxgArenaAtomicAddU(desc.rowCount, 1u);
                if (rIdx >= desc.rowCapacity)
                    continue;

                const float massP = 1.0f / pNp4.w;
                const float rho = outerItersF * massP * invH2;
                const uint rAddr = desc.rows + rIdx * 80u;
                pxgArenaStVec3(rAddr + 0u, nOut);
                pxgArenaSetF(rAddr + 12u, g0);
                pxgArenaStVec3(rAddr + 16u, pxgVec3Zero());
                pxgArenaSetF(rAddr + 28u, rho);
                for (uint k = 0u; k < 3u; ++k)
                    pxgArenaSetF(rAddr + 32u + k * 4u, wts[k]);
                pxgArenaSetF(rAddr + 44u, 0.5f * (max(0.0f, psFric) + max(0.0f, volFric)));
                for (uint k = 0u; k < 4u; ++k)
                    pxgArenaSetU(rAddr + 48u + k * 4u, nodes[k]);
                pxgArenaSetU(rAddr + 64u, pIdx);
                pxgArenaSetU(rAddr + 68u, desc.totalClothVerts);
                pxgArenaSetU(rAddr + 72u, (pSysId << 16u) | (actVol & 0xFFFFu));
                pxgArenaSetU(rAddr + 76u, (arity & 7u) | ((AVBD_PFEM_ACTIVE | AVBD_PFEM_IS_VOLUME) << 4u));
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemResetLoadsLaunch(
    uint descPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescWgsl desc = avbdPartLdFemDescWgsl(descPtr);
    if (desc.vertLoads == 0u)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint gv = tid; gv < desc.totalFemVerts; gv += stride)
    {
        PxgVec3 refP = pxgVec3Zero();
        if (gv < desc.totalClothVerts && desc.cloths != 0u &&
            desc.activeClothVertOffsets != 0u && desc.activeClothSlots != 0u)
        {
            uint lo = 0u;
            uint hi = desc.nbActiveCloths;
            while (lo + 1u < hi)
            {
                const uint mid = (lo + hi) >> 1u;
                if (pxgArenaU(desc.activeClothVertOffsets + mid * 4u) <= gv)
                    lo = mid;
                else
                    hi = mid;
            }
            const uint cSlot = pxgArenaU(desc.activeClothSlots + lo * 4u);
            const uint localV = gv - pxgArenaU(desc.activeClothVertOffsets + lo * 4u);
            const uint posArr = pxgArenaU(desc.cloths + cSlot * 400u + 16u);
            const float4 p4 = pxgArenaLdFloat4(posArr + localV * 16u);
            refP = pxgVec3(p4.x, p4.y, p4.z);
        }
        else if (gv >= desc.totalClothVerts && desc.volPool != 0u)
        {
            const uint volV = gv - desc.totalClothVerts;
            const uint volTotalVerts = pxgArenaU(desc.volPool + 176u);
            if (volV < volTotalVerts)
            {
                const uint posCurr = pxgArenaU(desc.volPool + 88u);
                refP = pxgArenaLdVec3(posCurr + volV * 12u);
            }
        }

        const uint ldAddr = desc.vertLoads + gv * 48u;
        for (uint k = 0u; k < 9u; ++k)
            pxgArenaSetF(ldAddr + k * 4u, 0.0f);
        pxgArenaStVec3(ldAddr + 36u, refP);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemAccumLoadsLaunch(
    uint descPtr,
    float timeAlpha,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuParticleFemDescWgsl desc = avbdPartLdFemDescWgsl(descPtr);
    if (desc.rows == 0u || desc.rowCount == 0u || desc.particleSystems == 0u || desc.vertLoads == 0u)
        return;

    const uint numRows = min(pxgArenaU(desc.rowCount), desc.rowCapacity);
    if (numRows == 0u)
        return;

    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numRows; i += stride)
    {
        const uint rAddr = desc.rows + i * 80u;
        const uint arityAndFlags = pxgArenaU(rAddr + 76u);
        const uint flags = arityAndFlags >> 4u;
        if ((flags & AVBD_PFEM_ACTIVE) == 0u)
            continue;
        const uint arity = arityAndFlags & 7u;

        const uint sysAndSlot = pxgArenaU(rAddr + 72u);
        const uint pSysId = sysAndSlot >> 16u;
        const uint actorSlot = sysAndSlot & 0xFFFFu;
        const uint pIdx = pxgArenaU(rAddr + 64u);
        const uint psBase = desc.particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
        const float4 p4 = pxgArenaLdFloat4(pxgArenaU(psBase + 24u) + pIdx * 16u);
        const float4 p04 = pxgArenaLdFloat4(pxgArenaU(psBase + 392u) + pIdx * 16u);
        const PxgVec3 dpP = pxgVec3(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

        const uint femVertBase = pxgArenaU(rAddr + 68u);
        uint nodes[4];
        float weights[4];
        weights[0] = pxgArenaF(rAddr + 32u);
        weights[1] = pxgArenaF(rAddr + 36u);
        weights[2] = pxgArenaF(rAddr + 40u);
        weights[3] = 1.0f - weights[0] - weights[1] - weights[2];
        for (uint k = 0u; k < 4u; ++k)
            nodes[k] = pxgArenaU(rAddr + 48u + k * 4u);

        const bool isVol = (flags & AVBD_PFEM_IS_VOLUME) != 0u;
        PxgVec3 qDisp = pxgVec3Zero();
        float invMassV[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (isVol)
        {
            if (desc.volPool == 0u)
                continue;
            const uint vpPosStart = pxgArenaU(desc.volPool + 80u);
            const uint vpPosCurr = pxgArenaU(desc.volPool + 88u);
            const uint vpInvMass = pxgArenaU(desc.volPool + 104u);
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = nodes[k];
                invMassV[k] = pxgArenaF(vpInvMass + v * 4u);
                qDisp = qDisp + (pxgArenaLdVec3(vpPosCurr + v * 12u) - pxgArenaLdVec3(vpPosStart + v * 12u)) * weights[k];
            }
        }
        else
        {
            const uint posArr = pxgArenaU(desc.cloths + actorSlot * 400u + 16u);
            const uint actCloth = pxgArenaU(desc.clothSlotToActive + actorSlot * 4u);
            const uint tabState = pxgArenaU(desc.clothTables + actCloth * AVBD_SURF_TABLE_STRIDE + 40u);
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = nodes[k];
                const float4 v4 = pxgArenaLdFloat4(posArr + v * 16u);
                invMassV[k] = v4.w;
                qDisp = qDisp + (pxgVec3(v4.x, v4.y, v4.z) - pxgArenaLdVec3(tabState + v * 40u)) * weights[k];
            }
        }

        const PxgVec3 normal = pxgArenaLdVec3(rAddr + 0u);
        const float gap = pxgArenaF(rAddr + 12u);
        const PxgVec3 dual = pxgArenaLdVec3(rAddr + 16u);
        const float rho = pxgArenaF(rAddr + 28u);
        const float friction = pxgArenaF(rAddr + 44u);
        const float rhoT = rho * (1.0f / AVBD_CONTACT_CONDITIONING);

        const PxgVec3 delta = dpP - qDisp * timeAlpha;
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            normal, gap, rho, rhoT, friction, dual, delta);
        if (ev.sn == 0.0f && pxgDot(ev.force, ev.force) == 0.0f)
            continue;

        const PxgMat33 hMat = avbdSoftContactHessian3(normal, ev);
        const float h00 = hMat.column0.x, h01 = hMat.column0.y, h02 = hMat.column0.z;
        const float h11 = hMat.column1.y, h12 = hMat.column1.z, h22 = hMat.column2.z;

        for (uint k = 0u; k < arity; ++k)
        {
            if (!(invMassV[k] > 0.0f))
                continue;
            const uint gv = femVertBase + nodes[k];
            if (gv >= desc.totalFemVerts)
                continue;
            const float b = weights[k];
            const float ab2 = timeAlpha * b * b;
            const uint ldAddr = desc.vertLoads + gv * 48u;
            pxgArenaAtomicAddF(ldAddr + 0u, -b * ev.force.x);
            pxgArenaAtomicAddF(ldAddr + 4u, -b * ev.force.y);
            pxgArenaAtomicAddF(ldAddr + 8u, -b * ev.force.z);
            pxgArenaAtomicAddF(ldAddr + 12u, ab2 * h00);
            pxgArenaAtomicAddF(ldAddr + 16u, ab2 * h01);
            pxgArenaAtomicAddF(ldAddr + 20u, ab2 * h02);
            pxgArenaAtomicAddF(ldAddr + 24u, ab2 * h11);
            pxgArenaAtomicAddF(ldAddr + 28u, ab2 * h12);
            pxgArenaAtomicAddF(ldAddr + 32u, ab2 * h22);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuParticleFemProjectLaunch(
    uint descPtr,
    uint sharedDesc,
    float timeAlpha,
    float invOuterIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdGpuParticleFemDescWgsl desc = avbdPartLdFemDescWgsl(descPtr);
    if (desc.rows == 0u || desc.rowCount == 0u || desc.particleSystems == 0u)
        return;

    const uint numRows = min(pxgArenaU(desc.rowCount), desc.rowCapacity);
    if (numRows == 0u)
        return;

    const float dt = iter.dt;
    const float invH2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const float subDt = dt * invOuterIters;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint i = tid; i < numRows; i += stride)
    {
        const uint rAddr = desc.rows + i * 80u;
        const uint arityAndFlags = pxgArenaU(rAddr + 76u);
        const uint flags = arityAndFlags >> 4u;
        if ((flags & AVBD_PFEM_ACTIVE) == 0u)
            continue;
        const uint arity = arityAndFlags & 7u;

        const uint sysAndSlot = pxgArenaU(rAddr + 72u);
        const uint pSysId = sysAndSlot >> 16u;
        const uint actorSlot = sysAndSlot & 0xFFFFu;
        const uint pIdx = pxgArenaU(rAddr + 64u);
        const uint psBase = desc.particleSystems + pSysId * AVBD_PARTICLE_SYSTEM_STRIDE;
        const float4 p4 = pxgArenaLdFloat4(pxgArenaU(psBase + 24u) + pIdx * 16u);
        const float4 p04 = pxgArenaLdFloat4(pxgArenaU(psBase + 392u) + pIdx * 16u);
        const float4 v4 = pxgArenaLdFloat4(pxgArenaU(psBase + 32u) + pIdx * 16u);
        const float restOffset = pxgArenaF(psBase + 268u);
        const PxgVec3 dpP = pxgVec3(p4.x - p04.x, p4.y - p04.y, p4.z - p04.z);

        float weights[4];
        weights[0] = pxgArenaF(rAddr + 32u);
        weights[1] = pxgArenaF(rAddr + 36u);
        weights[2] = pxgArenaF(rAddr + 40u);
        weights[3] = 1.0f - weights[0] - weights[1] - weights[2];

        const bool isVol = (flags & AVBD_PFEM_IS_VOLUME) != 0u;
        PxgVec3 qDisp = pxgVec3Zero();
        if (isVol)
        {
            if (desc.volPool == 0u)
                continue;
            const uint vpPosStart = pxgArenaU(desc.volPool + 80u);
            const uint vpPosCurr = pxgArenaU(desc.volPool + 88u);
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = pxgArenaU(rAddr + 48u + k * 4u);
                qDisp = qDisp + (pxgArenaLdVec3(vpPosCurr + v * 12u) - pxgArenaLdVec3(vpPosStart + v * 12u)) * weights[k];
            }
        }
        else
        {
            const uint posArr = pxgArenaU(desc.cloths + actorSlot * 400u + 16u);
            const uint actCloth = pxgArenaU(desc.clothSlotToActive + actorSlot * 4u);
            const uint tabState = pxgArenaU(desc.clothTables + actCloth * AVBD_SURF_TABLE_STRIDE + 40u);
            for (uint k = 0u; k < arity; ++k)
            {
                const uint v = pxgArenaU(rAddr + 48u + k * 4u);
                const float4 v4c = pxgArenaLdFloat4(posArr + v * 16u);
                qDisp = qDisp + (pxgVec3(v4c.x, v4c.y, v4c.z) - pxgArenaLdVec3(tabState + v * 40u)) * weights[k];
            }
        }

        const PxgVec3 normal = pxgArenaLdVec3(rAddr + 0u);
        const float gap = pxgArenaF(rAddr + 12u);
        const PxgVec3 dual = pxgArenaLdVec3(rAddr + 16u);
        const float rho = pxgArenaF(rAddr + 28u);
        const float friction = pxgArenaF(rAddr + 44u);
        const float rhoT = rho * (1.0f / AVBD_CONTACT_CONDITIONING);

        const PxgVec3 delta = dpP - qDisp * timeAlpha;

        const AvbdSoftContactEval evDual = avbdSoftEvalContactLaw(
            normal, gap, rho, rhoT, friction, dual, delta);
        pxgArenaStVec3(rAddr + 16u, evDual.force);

        const PxgVec3 subRel = pxgVec3(v4.x, v4.y, v4.z) * subDt - qDisp * invOuterIters;
        const PxgVec3 subSlip = subRel - normal * pxgDot(subRel, normal);
        const PxgVec3 deltaProj = normal * pxgDot(delta, normal) + subSlip;

        const float massP = (p04.w > 0.0f) ? (1.0f / p04.w) : 0.0f;
        const float physRho = massP * invH2;
        const float boundaryScale = (iter.particleBoundaryStiffnessScale > 0.0f)
            ? iter.particleBoundaryStiffnessScale : 200.0f;
        const float projRho = boundaryScale * physRho;
        const float projFric = (projRho > 0.0f) ? (friction * (physRho / projRho)) : 0.0f;
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            normal, gap, projRho, projRho, projFric, pxgVec3Zero(), deltaProj);

        const PxgVec3 fParticle = -ev.force;
        PxgVec3 diagH = pxgVec3Zero();
        if (ev.sn > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(normal, ev.sn);
        const float k0 = ev.stick ? ev.st0 : ev.st1;
        if (k0 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis0, k0);
        if (ev.st1 > 0.0f)
            diagH = diagH + avbdParticleMmDiagMajorizer(ev.tAxis1, ev.st1);

        if (diagH.x > 0.0f || diagH.y > 0.0f || diagH.z > 0.0f)
        {
            const uint fAddr = pxgArenaU(psBase + 152u) + pIdx * 16u;
            const uint hAddr = pxgArenaU(psBase + 368u) + pIdx * 16u;
            pxgArenaAtomicAddF(fAddr + 0u, fParticle.x);
            pxgArenaAtomicAddF(fAddr + 4u, fParticle.y);
            pxgArenaAtomicAddF(fAddr + 8u, fParticle.z);
            pxgArenaAtomicAddF(fAddr + 12u, 1.0f);
            pxgArenaAtomicAddF(hAddr + 0u, diagH.x);
            pxgArenaAtomicAddF(hAddr + 4u, diagH.y);
            pxgArenaAtomicAddF(hAddr + 8u, diagH.z);
            if (timeAlpha <= invOuterIters * 1.5f)
            {
                const float splitFrac = (iter.particleSplitImpulseThreshold >= 0.0f)
                    ? iter.particleSplitImpulseThreshold : 0.20f;
                const float excessPen = -gap - splitFrac * restOffset;
                if (excessPen > 0.0f)
                    pxgArenaAtomicAddF(hAddr + 12u, excessPen);
            }
        }
    }
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_PARTICLE_SLANG_H
