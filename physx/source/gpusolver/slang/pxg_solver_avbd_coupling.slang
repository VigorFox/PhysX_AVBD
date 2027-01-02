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
// Slang port of CUDA/avbdSoftCouplingGather.cuh: variational Huber-Coulomb
// contact law, exact SPSD Hessians, and per-rigid-body CSR gather/energy
// evaluation shared across rigid, joint, Featherstone, volume, and surface
// solvers (Vulkan 1.2 SPIR-V + WebGPU WGSL Mega-Arena).

#ifndef PXG_SOLVER_AVBD_COUPLING_SLANG_H
#define PXG_SOLVER_AVBD_COUPLING_SLANG_H

struct AvbdSoftContactEval
{
    PxgVec3 force;
    PxgVec3 tAxis0;
    PxgVec3 tAxis1;
    float sn;
    float st0;
    float st1;
    float cap;
    bool stick;
};

float avbdSoftContactTangentMetric(float rho, float rhoT)
{
    return (rhoT > 0.0f) ? rhoT : (rho / AVBD_CONTACT_CONDITIONING);
}

float avbdSoftContactHuberEnergyRaw(
    float gap, float rho, float rhoTIn, PxgVec3 dual,
    PxgVec3 n, PxgVec3 delta, float capFrozen)
{
    const float motion = pxgDot(delta, n);
    const float cn = gap + motion;
    float e = avbdEmbedBoundedRowEnergy(cn, rho, pxgDot(dual, n), -PXG_MAX_F32, 0.0f);
    const float rhoT = avbdSoftContactTangentMetric(rho, rhoTIn);
    if (capFrozen > 0.0f && rhoT > 0.0f)
    {
        const PxgVec3 slip = delta - n * motion;
        const PxgVec3 tang = (dual - n * pxgDot(dual, n)) + slip * rhoT;
        const float len = sqrt(pxgDot(tang, tang));
        e += (len <= capFrozen)
            ? (0.5f * len * len / rhoT)
            : (capFrozen * (len - 0.5f * capFrozen) / rhoT);
    }
    return e;
}

AvbdSoftContactEval avbdSoftEvalContactLaw(
    PxgVec3 n, float gap, float rho, float rhoTIn,
    float friction, PxgVec3 dual, PxgVec3 delta)
{
    AvbdSoftContactEval ev;
    const float motion = pxgDot(delta, n);
    const AvbdContactPotential normal = avbdUnilateralContactPotential(
        gap + motion, rho, pxgDot(dual, n), -PXG_MAX_F32);
    const float fn = normal.gradient;
    ev.sn = (fn < 0.0f) ? rho : 0.0f;
    const float cap = friction * max(-fn, 0.0f);
    ev.cap = cap;
    const float rhoT = avbdSoftContactTangentMetric(rho, rhoTIn);
    if (!(cap > 0.0f) || !(rhoT > 0.0f))
    {
        ev.force = n * fn;
        ev.tAxis0 = pxgVec3Zero();
        ev.tAxis1 = pxgVec3Zero();
        ev.st0 = 0.0f;
        ev.st1 = 0.0f;
        ev.cap = 0.0f;
        ev.stick = false;
        return ev;
    }
    const PxgVec3 slip = delta - n * motion;
    const PxgVec3 tang = (dual - n * pxgDot(dual, n)) + slip * rhoT;
    const float len = sqrt(pxgDot(tang, tang));
    if (len > cap && len > 1.0e-12f)
    {
        const PxgVec3 u = tang * (1.0f / len);
        ev.force = n * fn + u * cap;
        ev.tAxis0 = u;
        ev.tAxis1 = pxgCross(n, u);
        ev.st0 = 0.0f;
        ev.st1 = rhoT * (cap / len);
        ev.stick = false;
    }
    else
    {
        ev.force = n * fn + tang;
        avbdOrthonormalBasis(n, ev.tAxis0, ev.tAxis1);
        ev.st0 = rhoT;
        ev.st1 = rhoT;
        ev.stick = true;
    }
    return ev;
}

PxgMat33 avbdSoftOuter3Scaled(PxgVec3 u, float k)
{
    return pxgMat33(u * (u.x * k), u * (u.y * k), u * (u.z * k));
}

PxgMat33 avbdSoftContactHessian3(PxgVec3 n, AvbdSoftContactEval ev)
{
    if (ev.stick)
    {
        PxgMat33 H = avbdSoftOuter3Scaled(n, ev.sn - ev.st1);
        H.column0.x += ev.st1;
        H.column1.y += ev.st1;
        H.column2.z += ev.st1;
        return H;
    }
    PxgMat33 H = avbdSoftOuter3Scaled(n, ev.sn);
    if (ev.st1 > 0.0f)
    {
        const PxgMat33 Ht = avbdSoftOuter3Scaled(ev.tAxis1, ev.st1);
        H.column0 = H.column0 + Ht.column0;
        H.column1 = H.column1 + Ht.column1;
        H.column2 = H.column2 + Ht.column2;
    }
    return H;
}

void avbdSoftAccumAxisHessian6Arr(inout float h[21], PxgVec3 u, PxgVec3 rArm, float k)
{
    const PxgVec3 w = pxgCross(rArm, u);
    const float j[6] = { u.x, u.y, u.z, w.x, w.y, w.z };
    for (uint a = 0u; a < 6u; ++a)
    {
        const float kJa = k * j[a];
        for (uint c = a; c < 6u; ++c)
            h[avbdSymIdx(a, c)] += kJa * j[c];
    }
}

void avbdSoftAccumAxisHessian6Sym(inout AvbdSym6 h, PxgVec3 u, PxgVec3 rArm, float k)
{
    const PxgVec3 w = pxgCross(rArm, u);
    const float p0 = k * u.x;
    const float p1 = k * u.y;
    const float p2 = k * u.z;
    const float p3 = k * w.x;
    const float p4 = k * w.y;
    const float p5 = k * w.z;
    h.m00 += p0 * u.x; h.m01 += p0 * u.y; h.m02 += p0 * u.z; h.m03 += p0 * w.x; h.m04 += p0 * w.y; h.m05 += p0 * w.z;
    h.m11 += p1 * u.y; h.m12 += p1 * u.z; h.m13 += p1 * w.x; h.m14 += p1 * w.y; h.m15 += p1 * w.z;
    h.m22 += p2 * u.z; h.m23 += p2 * w.x; h.m24 += p2 * w.y; h.m25 += p2 * w.z;
    h.m33 += p3 * w.x; h.m34 += p3 * w.y; h.m35 += p3 * w.z;
    h.m44 += p4 * w.y; h.m45 += p4 * w.z;
    h.m55 += p5 * w.z;
}

void avbdSoftAccumAttachHessian6Arr(inout float h[21], PxgVec3 rArm, float k)
{
    const float rx = rArm.x, ry = rArm.y, rz = rArm.z;
    h[avbdSymIdx(0u, 0u)] += k;
    h[avbdSymIdx(1u, 1u)] += k;
    h[avbdSymIdx(2u, 2u)] += k;
    h[avbdSymIdx(0u, 4u)] += k * rz;
    h[avbdSymIdx(0u, 5u)] -= k * ry;
    h[avbdSymIdx(1u, 3u)] -= k * rz;
    h[avbdSymIdx(1u, 5u)] += k * rx;
    h[avbdSymIdx(2u, 3u)] += k * ry;
    h[avbdSymIdx(2u, 4u)] -= k * rx;
    h[avbdSymIdx(3u, 3u)] += k * (ry * ry + rz * rz);
    h[avbdSymIdx(3u, 4u)] -= k * rx * ry;
    h[avbdSymIdx(3u, 5u)] -= k * rx * rz;
    h[avbdSymIdx(4u, 4u)] += k * (rx * rx + rz * rz);
    h[avbdSymIdx(4u, 5u)] -= k * ry * rz;
    h[avbdSymIdx(5u, 5u)] += k * (rx * rx + ry * ry);
}

void avbdSoftAccumAttachHessian6Sym(inout AvbdSym6 h, PxgVec3 rArm, float k)
{
    const float rx = rArm.x, ry = rArm.y, rz = rArm.z;
    h.m00 += k;
    h.m11 += k;
    h.m22 += k;
    h.m04 += k * rz;
    h.m05 -= k * ry;
    h.m13 -= k * rz;
    h.m15 += k * rx;
    h.m23 += k * ry;
    h.m24 -= k * rx;
    h.m33 += k * (ry * ry + rz * rz);
    h.m34 -= k * rx * ry;
    h.m35 -= k * rx * rz;
    h.m44 += k * (rx * rx + rz * rz);
    h.m45 -= k * ry * rz;
    h.m55 += k * (rx * rx + ry * ry);
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) coupling helpers
// ===========================================================================
#if !PXG_WGSL

AvbdSoftContactEval avbdSoftEvalContactForceSpv(AvbdGpuCouplingRow row, PxgVec3 n, PxgVec3 delta)
{
    return avbdSoftEvalContactLaw(n, row.gap, row.rho, row.rhoT, row.friction, row.dual, delta);
}

AvbdSoftContactEval avbdSoftEvalFemContactForceSpv(AvbdGpuFemAttachRow row, PxgVec3 delta)
{
    return avbdSoftEvalContactLaw(row.normal, row.gap, row.rho, row.rhoT, row.friction, row.dual, delta);
}

float avbdSoftContactHuberEnergySpv(AvbdGpuCouplingRow row, PxgVec3 n, PxgVec3 delta, float capFrozen)
{
    return avbdSoftContactHuberEnergyRaw(row.gap, row.rho, row.rhoT, row.dual, n, delta, capFrozen);
}

bool avbdSoftGatherOnRigidSpv(
    AvbdIterativeSolveData* iter,
    uint b,
    PxgTransform pose,
    inout float h[21],
    inout float rhs[6],
    bool updateEnergy,
    bool scalarObjective,
    inout float initialEnergy)
{
    if (uint64_t(iter->softCouplingRows) == 0ull || uint64_t(iter->softCouplingCounts) == 0ull)
        return false;
    const uint sCnt = iter->softCouplingCounts[b];
    if (sCnt == 0u)
        return false;
    const uint sBegin = iter->softCouplingOffsets[b];
    const uint sEnd = sBegin + sCnt;
    bool hasSoftFriction = false;
    for (uint slot = sBegin; slot < sEnd; ++slot)
    {
        const uint rIdx = iter->softCouplingRowIds[slot];
        const AvbdGpuCouplingRow row = iter->softCouplingRows[rIdx];
        if ((row.flags & AVBD_COUPLE_ACTIVE) == 0u || !(row.rho > 0.0f))
            continue;
        const PxgVec3 rArm = pxgQuatRotate(pose.q, row.localAnchor);
        if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
        {
            const PxgVec3 n = row.normal;
            const PxgVec3 rigidDisp = (pose.p + rArm) - row.startAnchor;
            const PxgVec3 delta = (row.femPoint - row.femStartPoint) - rigidDisp;
            const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
            if (row.friction > 0.0f)
                hasSoftFriction = true;
            if (updateEnergy && scalarObjective)
                initialEnergy += avbdSoftContactHuberEnergySpv(row, n, delta, ev.cap);
            const PxgVec3 tau = pxgCross(rArm, ev.force);
            rhs[0] += ev.force.x;
            rhs[1] += ev.force.y;
            rhs[2] += ev.force.z;
            rhs[3] += tau.x;
            rhs[4] += tau.y;
            rhs[5] += tau.z;
            if (ev.sn > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, n, rArm, ev.sn);
            const float k0 = (updateEnergy && scalarObjective) ? ev.st0 : (ev.stick ? ev.st0 : ev.st1);
            if (k0 > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, ev.tAxis0, rArm, k0);
            if (ev.st1 > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, ev.tAxis1, rArm, ev.st1);
        }
        else
        {
            const PxgVec3 err = row.femPoint - (pose.p + rArm);
            const PxgVec3 f = row.dual + err * row.rho;
            if (updateEnergy && scalarObjective)
                initialEnergy += 0.5f * pxgDot(f, f) / row.rho;
            const PxgVec3 tau = pxgCross(rArm, f);
            rhs[0] += f.x;
            rhs[1] += f.y;
            rhs[2] += f.z;
            rhs[3] += tau.x;
            rhs[4] += tau.y;
            rhs[5] += tau.z;
            avbdSoftAccumAttachHessian6Arr(h, rArm, row.rho);
        }
    }
    return hasSoftFriction;
}

float avbdSoftEvalScalarEnergyOnRigidSpv(
    AvbdIterativeSolveData* iter,
    uint b,
    PxgTransform refPose,
    PxgTransform cand)
{
    if (uint64_t(iter->softCouplingRows) == 0ull || uint64_t(iter->softCouplingCounts) == 0ull)
        return 0.0f;
    const uint sCnt = iter->softCouplingCounts[b];
    if (sCnt == 0u)
        return 0.0f;
    const uint sBegin = iter->softCouplingOffsets[b];
    const uint sEnd = sBegin + sCnt;
    float energy = 0.0f;
    for (uint slot = sBegin; slot < sEnd; ++slot)
    {
        const uint rIdx = iter->softCouplingRowIds[slot];
        const AvbdGpuCouplingRow row = iter->softCouplingRows[rIdx];
        if ((row.flags & AVBD_COUPLE_ACTIVE) == 0u || !(row.rho > 0.0f))
            continue;
        const PxgVec3 rArm = pxgQuatRotate(cand.q, row.localAnchor);
        if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
        {
            const PxgVec3 n = row.normal;
            float cap0 = 0.0f;
            if (row.friction > 0.0f)
            {
                const PxgVec3 rArm0 = pxgQuatRotate(refPose.q, row.localAnchor);
                const PxgVec3 rigidDisp0 = (refPose.p + rArm0) - row.startAnchor;
                const PxgVec3 delta0 = (row.femPoint - row.femStartPoint) - rigidDisp0;
                const float fn0 = avbdUnilateralContactPotential(
                    row.gap + pxgDot(delta0, n), row.rho, pxgDot(row.dual, n), -PXG_MAX_F32).gradient;
                cap0 = row.friction * max(-fn0, 0.0f);
            }
            const PxgVec3 rigidDisp = (cand.p + rArm) - row.startAnchor;
            const PxgVec3 delta = (row.femPoint - row.femStartPoint) - rigidDisp;
            energy += avbdSoftContactHuberEnergySpv(row, n, delta, cap0);
        }
        else
        {
            const PxgVec3 err = row.femPoint - (cand.p + rArm);
            const PxgVec3 f = row.dual + err * row.rho;
            energy += 0.5f * pxgDot(f, f) / row.rho;
        }
    }
    return energy;
}

uint avbdParticleWrenchCountSpv(AvbdIterativeSolveData* iter, uint b)
{
    return (uint64_t(iter->particleRigidWrenches) != 0ull) ? iter->particleRigidWrenches[b].count : 0u;
}

bool avbdParticleGatherOnRigidSpv(
    AvbdIterativeSolveData* iter,
    uint b,
    PxgTransform pose,
    inout float h[21],
    inout float rhs[6],
    bool updateEnergy,
    bool scalarObjective,
    inout float initialEnergy)
{
    if (uint64_t(iter->particleRigidWrenches) == 0ull)
        return false;
    const AvbdGpuParticleRigidWrench pw = iter->particleRigidWrenches[b];
    if (pw.count == 0u)
        return false;

    const PxgVec3 dp = pose.p - pw.refP;
    const PxgVec3 dth = avbdEmbedQuatDeltaApply(pw.refQ, pose.q);
    const float dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

    for (uint i = 0u; i < 21u; ++i)
        h[i] += pw.h[i];

    float quadE = 0.0f;
    float linE = 0.0f;
    for (uint a = 0u; a < 6u; ++a)
    {
        float hDq = pw.h[avbdSymIdx(a, a)] * dq[a];
        for (uint c = 0u; c < a; ++c)
            hDq += pw.h[avbdSymIdx(c, a)] * dq[c];
        for (uint c = a + 1u; c < 6u; ++c)
            hDq += pw.h[avbdSymIdx(a, c)] * dq[c];
        rhs[a] += pw.rhs[a] - hDq;
        if (updateEnergy && scalarObjective)
        {
            quadE += 0.5f * dq[a] * hDq;
            linE -= dq[a] * pw.rhs[a];
        }
    }
    if (updateEnergy && scalarObjective)
        initialEnergy += quadE + linE;
    return true;
}

float avbdParticleEvalScalarEnergyOnRigidSpv(
    AvbdIterativeSolveData* iter,
    uint b,
    PxgTransform cand)
{
    if (uint64_t(iter->particleRigidWrenches) == 0ull)
        return 0.0f;
    const AvbdGpuParticleRigidWrench pw = iter->particleRigidWrenches[b];
    if (pw.count == 0u)
        return 0.0f;

    const PxgVec3 dp = cand.p - pw.refP;
    const PxgVec3 dth = avbdEmbedQuatDeltaApply(pw.refQ, cand.q);
    const float dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

    float energy = 0.0f;
    for (uint a = 0u; a < 6u; ++a)
    {
        float hDq = pw.h[avbdSymIdx(a, a)] * dq[a];
        for (uint c = 0u; c < a; ++c)
            hDq += pw.h[avbdSymIdx(c, a)] * dq[c];
        for (uint c = a + 1u; c < 6u; ++c)
            hDq += pw.h[avbdSymIdx(a, c)] * dq[c];
        energy += 0.5f * dq[a] * hDq - dq[a] * pw.rhs[a];
    }
    return energy;
}

#else // PXG_WGSL

// Exact x64 MSVC Host-ABI byte offsets:
//   AvbdGpuCouplingRow  = 176B (normal@0, gap@12, localNormal@16, friction@28,
//                               localAnchor@32, rho@44, startAnchor@48, body@60,
//                               dual@64, flags@76, femPoint@80, actorSlot@92,
//                               femStartPoint@96, arity@108, nodes@112, weights@128,
//                               next@144, rigidMobility@160, femMobility@164,
//                               srcRowIdx@168, rhoT@172)
//   AvbdGpuFemAttachRow = 208B (dual@0, rho@12, p0@16, actor0@28, p1@32, actor1@44,
//                               normal@48, gap@60, p0Start@64, friction@76, p1Start@80,
//                               rhoT@92, nodes0@96, weights0@112, nodes1@128,
//                               weights1@144, next0@160, next1@176, arity0@192,
//                               arity1@196, flags@200, invW@204)

bool avbdSoftGatherOnRigidArrWgsl(
    uint rowsPtr, uint countsPtr, uint offsetsPtr, uint rowIdsPtr,
    uint b,
    PxgTransform pose,
    inout float h[21],
    inout float rhs[6],
    bool updateEnergy,
    bool scalarObjective,
    inout float initialEnergy)
{
    if (rowsPtr == 0u || countsPtr == 0u)
        return false;
    const uint sCnt = pxgArenaU(countsPtr + b * 4u);
    if (sCnt == 0u)
        return false;
    const uint sBegin = pxgArenaU(offsetsPtr + b * 4u);
    const uint sEnd = sBegin + sCnt;
    bool hasSoftFriction = false;
    for (uint slot = sBegin; slot < sEnd; ++slot)
    {
        const uint rIdx = pxgArenaU(rowIdsPtr + slot * 4u);
        const uint rBase = rowsPtr + rIdx * 176u;
        const uint rFlags = pxgArenaU(rBase + 76u);
        const float rRho = pxgArenaF(rBase + 44u);
        if ((rFlags & AVBD_COUPLE_ACTIVE) == 0u || !(rRho > 0.0f))
            continue;
        const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
        const PxgVec3 rArm = pxgQuatRotate(pose.q, localAnchor);
        const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
        const PxgVec3 femPoint = pxgArenaLdVec3(rBase + 80u);
        if ((rFlags & AVBD_COUPLE_CONTACT) != 0u)
        {
            const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
            const float gap = pxgArenaF(rBase + 12u);
            const float friction = pxgArenaF(rBase + 28u);
            const float rhoT = pxgArenaF(rBase + 172u);
            const PxgVec3 startAnchor = pxgArenaLdVec3(rBase + 48u);
            const PxgVec3 femStartPoint = pxgArenaLdVec3(rBase + 96u);
            const PxgVec3 rigidDisp = (pose.p + rArm) - startAnchor;
            const PxgVec3 delta = (femPoint - femStartPoint) - rigidDisp;
            const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(n, gap, rRho, rhoT, friction, dual, delta);
            if (friction > 0.0f)
                hasSoftFriction = true;
            if (updateEnergy && scalarObjective)
                initialEnergy += avbdSoftContactHuberEnergyRaw(gap, rRho, rhoT, dual, n, delta, ev.cap);
            const PxgVec3 tau = pxgCross(rArm, ev.force);
            rhs[0] += ev.force.x;
            rhs[1] += ev.force.y;
            rhs[2] += ev.force.z;
            rhs[3] += tau.x;
            rhs[4] += tau.y;
            rhs[5] += tau.z;
            if (ev.sn > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, n, rArm, ev.sn);
            const float k0 = (updateEnergy && scalarObjective) ? ev.st0 : (ev.stick ? ev.st0 : ev.st1);
            if (k0 > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, ev.tAxis0, rArm, k0);
            if (ev.st1 > 0.0f)
                avbdSoftAccumAxisHessian6Arr(h, ev.tAxis1, rArm, ev.st1);
        }
        else
        {
            const PxgVec3 err = femPoint - (pose.p + rArm);
            const PxgVec3 f = dual + err * rRho;
            if (updateEnergy && scalarObjective)
                initialEnergy += 0.5f * pxgDot(f, f) / rRho;
            const PxgVec3 tau = pxgCross(rArm, f);
            rhs[0] += f.x;
            rhs[1] += f.y;
            rhs[2] += f.z;
            rhs[3] += tau.x;
            rhs[4] += tau.y;
            rhs[5] += tau.z;
            avbdSoftAccumAttachHessian6Arr(h, rArm, rRho);
        }
    }
    return hasSoftFriction;
}

bool avbdSoftGatherOnRigidSymWgsl(
    uint rowsPtr, uint countsPtr, uint offsetsPtr, uint rowIdsPtr,
    uint b,
    PxgTransform pose,
    inout AvbdSym6 h,
    inout AvbdVec6 rhs,
    bool updateEnergy,
    bool scalarObjective,
    inout float initialEnergy)
{
    if (rowsPtr == 0u || countsPtr == 0u)
        return false;
    const uint sCnt = pxgArenaU(countsPtr + b * 4u);
    if (sCnt == 0u)
        return false;
    const uint sBegin = pxgArenaU(offsetsPtr + b * 4u);
    const uint sEnd = sBegin + sCnt;
    bool hasSoftFriction = false;
    for (uint slot = sBegin; slot < sEnd; ++slot)
    {
        const uint rIdx = pxgArenaU(rowIdsPtr + slot * 4u);
        const uint rBase = rowsPtr + rIdx * 176u;
        const uint rFlags = pxgArenaU(rBase + 76u);
        const float rRho = pxgArenaF(rBase + 44u);
        if ((rFlags & AVBD_COUPLE_ACTIVE) == 0u || !(rRho > 0.0f))
            continue;
        const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
        const PxgVec3 rArm = pxgQuatRotate(pose.q, localAnchor);
        const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
        const PxgVec3 femPoint = pxgArenaLdVec3(rBase + 80u);
        if ((rFlags & AVBD_COUPLE_CONTACT) != 0u)
        {
            const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
            const float gap = pxgArenaF(rBase + 12u);
            const float friction = pxgArenaF(rBase + 28u);
            const float rhoT = pxgArenaF(rBase + 172u);
            const PxgVec3 startAnchor = pxgArenaLdVec3(rBase + 48u);
            const PxgVec3 femStartPoint = pxgArenaLdVec3(rBase + 96u);
            const PxgVec3 rigidDisp = (pose.p + rArm) - startAnchor;
            const PxgVec3 delta = (femPoint - femStartPoint) - rigidDisp;
            const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(n, gap, rRho, rhoT, friction, dual, delta);
            if (friction > 0.0f)
                hasSoftFriction = true;
            if (updateEnergy && scalarObjective)
                initialEnergy += avbdSoftContactHuberEnergyRaw(gap, rRho, rhoT, dual, n, delta, ev.cap);
            const PxgVec3 tau = pxgCross(rArm, ev.force);
            rhs.v0 += ev.force.x;
            rhs.v1 += ev.force.y;
            rhs.v2 += ev.force.z;
            rhs.v3 += tau.x;
            rhs.v4 += tau.y;
            rhs.v5 += tau.z;
            if (ev.sn > 0.0f)
                avbdSoftAccumAxisHessian6Sym(h, n, rArm, ev.sn);
            const float k0 = (updateEnergy && scalarObjective) ? ev.st0 : (ev.stick ? ev.st0 : ev.st1);
            if (k0 > 0.0f)
                avbdSoftAccumAxisHessian6Sym(h, ev.tAxis0, rArm, k0);
            if (ev.st1 > 0.0f)
                avbdSoftAccumAxisHessian6Sym(h, ev.tAxis1, rArm, ev.st1);
        }
        else
        {
            const PxgVec3 err = femPoint - (pose.p + rArm);
            const PxgVec3 f = dual + err * rRho;
            if (updateEnergy && scalarObjective)
                initialEnergy += 0.5f * pxgDot(f, f) / rRho;
            const PxgVec3 tau = pxgCross(rArm, f);
            rhs.v0 += f.x;
            rhs.v1 += f.y;
            rhs.v2 += f.z;
            rhs.v3 += tau.x;
            rhs.v4 += tau.y;
            rhs.v5 += tau.z;
            avbdSoftAccumAttachHessian6Sym(h, rArm, rRho);
        }
    }
    return hasSoftFriction;
}

float avbdSoftEvalScalarEnergyOnRigidWgsl(
    uint rowsPtr, uint countsPtr, uint offsetsPtr, uint rowIdsPtr,
    uint b,
    PxgTransform refPose,
    PxgTransform cand)
{
    if (rowsPtr == 0u || countsPtr == 0u)
        return 0.0f;
    const uint sCnt = pxgArenaU(countsPtr + b * 4u);
    if (sCnt == 0u)
        return 0.0f;
    const uint sBegin = pxgArenaU(offsetsPtr + b * 4u);
    const uint sEnd = sBegin + sCnt;
    float energy = 0.0f;
    for (uint slot = sBegin; slot < sEnd; ++slot)
    {
        const uint rIdx = pxgArenaU(rowIdsPtr + slot * 4u);
        const uint rBase = rowsPtr + rIdx * 176u;
        const uint rFlags = pxgArenaU(rBase + 76u);
        const float rRho = pxgArenaF(rBase + 44u);
        if ((rFlags & AVBD_COUPLE_ACTIVE) == 0u || !(rRho > 0.0f))
            continue;
        const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
        const PxgVec3 rArm = pxgQuatRotate(cand.q, localAnchor);
        const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
        const PxgVec3 femPoint = pxgArenaLdVec3(rBase + 80u);
        if ((rFlags & AVBD_COUPLE_CONTACT) != 0u)
        {
            const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
            const float gap = pxgArenaF(rBase + 12u);
            const float friction = pxgArenaF(rBase + 28u);
            const float rhoT = pxgArenaF(rBase + 172u);
            const PxgVec3 startAnchor = pxgArenaLdVec3(rBase + 48u);
            const PxgVec3 femStartPoint = pxgArenaLdVec3(rBase + 96u);
            float cap0 = 0.0f;
            if (friction > 0.0f)
            {
                const PxgVec3 rArm0 = pxgQuatRotate(refPose.q, localAnchor);
                const PxgVec3 rigidDisp0 = (refPose.p + rArm0) - startAnchor;
                const PxgVec3 delta0 = (femPoint - femStartPoint) - rigidDisp0;
                const float fn0 = avbdUnilateralContactPotential(
                    gap + pxgDot(delta0, n), rRho, pxgDot(dual, n), -PXG_MAX_F32).gradient;
                cap0 = friction * max(-fn0, 0.0f);
            }
            const PxgVec3 rigidDisp = (cand.p + rArm) - startAnchor;
            const PxgVec3 delta = (femPoint - femStartPoint) - rigidDisp;
            energy += avbdSoftContactHuberEnergyRaw(gap, rRho, rhoT, dual, n, delta, cap0);
        }
        else
        {
            const PxgVec3 err = femPoint - (cand.p + rArm);
            const PxgVec3 f = dual + err * rRho;
            energy += 0.5f * pxgDot(f, f) / rRho;
        }
    }
    return energy;
}

// AvbdGpuParticleRigidWrench = 144B (h[21]@0..83, rhs[6]@84..107, count@108, refP@112..123, pad0@124, refQ@128..143)
uint avbdParticleWrenchCountWgsl(uint wrenchesPtr, uint b)
{
    return (wrenchesPtr != 0u) ? pxgArenaU(wrenchesPtr + b * 144u + 108u) : 0u;
}

bool avbdParticleGatherOnRigidArrWgsl(
    uint wrenchesPtr, uint b, PxgTransform pose,
    inout float h[21], inout float rhs[6],
    bool updateEnergy, bool scalarObjective, inout float initialEnergy)
{
    if (wrenchesPtr == 0u)
        return false;
    const uint wBase = wrenchesPtr + b * 144u;
    if (pxgArenaU(wBase + 108u) == 0u)
        return false;

    const PxgVec3 refP = pxgArenaLdVec3(wBase + 112u);
    const PxgQuat refQ = pxgArenaLdQuat(wBase + 128u);
    const PxgVec3 dp = pose.p - refP;
    const PxgVec3 dth = avbdEmbedQuatDeltaApply(refQ, pose.q);
    const float dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

    float ph[21];
    for (uint i = 0u; i < 21u; ++i)
    {
        const float v = pxgArenaF(wBase + i * 4u);
        ph[i] = v;
        h[i] += v;
    }

    float quadE = 0.0f;
    float linE = 0.0f;
    for (uint a = 0u; a < 6u; ++a)
    {
        float hDq = ph[avbdSymIdx(a, a)] * dq[a];
        for (uint c = 0u; c < a; ++c)
            hDq += ph[avbdSymIdx(c, a)] * dq[c];
        for (uint c = a + 1u; c < 6u; ++c)
            hDq += ph[avbdSymIdx(a, c)] * dq[c];
        const float rVal = pxgArenaF(wBase + 84u + a * 4u);
        rhs[a] += rVal - hDq;
        if (updateEnergy && scalarObjective)
        {
            quadE += 0.5f * dq[a] * hDq;
            linE -= dq[a] * rVal;
        }
    }
    if (updateEnergy && scalarObjective)
        initialEnergy += quadE + linE;
    return true;
}

bool avbdParticleGatherOnRigidSymWgsl(
    uint wrenchesPtr, uint b, PxgTransform pose,
    inout AvbdSym6 h, inout AvbdVec6 rhs,
    bool updateEnergy, bool scalarObjective, inout float initialEnergy)
{
    if (wrenchesPtr == 0u)
        return false;
    const uint wBase = wrenchesPtr + b * 144u;
    if (pxgArenaU(wBase + 108u) == 0u)
        return false;

    const PxgVec3 refP = pxgArenaLdVec3(wBase + 112u);
    const PxgQuat refQ = pxgArenaLdQuat(wBase + 128u);
    const PxgVec3 dp = pose.p - refP;
    const PxgVec3 dth = avbdEmbedQuatDeltaApply(refQ, pose.q);
    const float dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

    float ph[21];
    for (uint i = 0u; i < 21u; ++i)
        ph[i] = pxgArenaF(wBase + i * 4u);

    h.m00 += ph[0];  h.m01 += ph[1];  h.m02 += ph[2];  h.m03 += ph[3];  h.m04 += ph[4];  h.m05 += ph[5];
    h.m11 += ph[6];  h.m12 += ph[7];  h.m13 += ph[8];  h.m14 += ph[9];  h.m15 += ph[10];
    h.m22 += ph[11]; h.m23 += ph[12]; h.m24 += ph[13]; h.m25 += ph[14];
    h.m33 += ph[15]; h.m34 += ph[16]; h.m35 += ph[17];
    h.m44 += ph[18]; h.m45 += ph[19];
    h.m55 += ph[20];

    float deltaRhs[6];
    float quadE = 0.0f;
    float linE = 0.0f;
    for (uint a = 0u; a < 6u; ++a)
    {
        float hDq = ph[avbdSymIdx(a, a)] * dq[a];
        for (uint c = 0u; c < a; ++c)
            hDq += ph[avbdSymIdx(c, a)] * dq[c];
        for (uint c = a + 1u; c < 6u; ++c)
            hDq += ph[avbdSymIdx(a, c)] * dq[c];
        const float rVal = pxgArenaF(wBase + 84u + a * 4u);
        deltaRhs[a] = rVal - hDq;
        if (updateEnergy && scalarObjective)
        {
            quadE += 0.5f * dq[a] * hDq;
            linE -= dq[a] * rVal;
        }
    }
    rhs.v0 += deltaRhs[0]; rhs.v1 += deltaRhs[1]; rhs.v2 += deltaRhs[2];
    rhs.v3 += deltaRhs[3]; rhs.v4 += deltaRhs[4]; rhs.v5 += deltaRhs[5];
    if (updateEnergy && scalarObjective)
        initialEnergy += quadE + linE;
    return true;
}

float avbdParticleEvalScalarEnergyOnRigidWgsl(uint wrenchesPtr, uint b, PxgTransform cand)
{
    if (wrenchesPtr == 0u)
        return 0.0f;
    const uint wBase = wrenchesPtr + b * 144u;
    if (pxgArenaU(wBase + 108u) == 0u)
        return 0.0f;

    const PxgVec3 refP = pxgArenaLdVec3(wBase + 112u);
    const PxgQuat refQ = pxgArenaLdQuat(wBase + 128u);
    const PxgVec3 dp = cand.p - refP;
    const PxgVec3 dth = avbdEmbedQuatDeltaApply(refQ, cand.q);
    const float dq[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };

    float ph[21];
    for (uint i = 0u; i < 21u; ++i)
        ph[i] = pxgArenaF(wBase + i * 4u);

    float energy = 0.0f;
    for (uint a = 0u; a < 6u; ++a)
    {
        float hDq = ph[avbdSymIdx(a, a)] * dq[a];
        for (uint c = 0u; c < a; ++c)
            hDq += ph[avbdSymIdx(c, a)] * dq[c];
        for (uint c = a + 1u; c < 6u; ++c)
            hDq += ph[avbdSymIdx(a, c)] * dq[c];
        const float rVal = pxgArenaF(wBase + 84u + a * 4u);
        energy += 0.5f * dq[a] * hDq - dq[a] * rVal;
    }
    return energy;
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_COUPLING_SLANG_H
