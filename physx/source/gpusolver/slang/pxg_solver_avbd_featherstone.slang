// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of CUDA/avbdFeatherstone.cuh: embedded ADMM / Block-GS coupling
// between GPU AVBD and PhysX native PxgArticulationCore (Featherstone).
// Zero FP64 hardware dependency (uses AvbdDf64 double-float for 6x6 spectral
// decomposition in PrepareLaunch).
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL).

#ifndef PXG_SOLVER_AVBD_FEATHERSTONE_SLANG_H
#define PXG_SOLVER_AVBD_FEATHERSTONE_SLANG_H

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

// In-place 6x6 symmetric Jacobi eigendecomposition using AvbdDf64 double-float.
// Kept compact (D[36] + Q[36] only, no by-value matrix copies) so Apple Metal
// thread-local stack allocation stays well within hardware limits while
// preserving full double-float accuracy.
void avbdFsJacobiEigen6x6InPlace(inout AvbdDf64 D[36], out AvbdDf64 Q[36])
{
    for (uint r = 0u; r < 6u; ++r)
    {
        for (uint c = 0u; c < 6u; ++c)
            Q[r * 6u + c] = avbdDf64((r == c) ? 1.0f : 0.0f);
    }
    const AvbdDf64 one = avbdDf64(1.0f);
    const AvbdDf64 two = avbdDf64(2.0f);
    const AvbdDf64 zero = avbdDf64(0.0f);

    for (uint sweep = 0u; sweep < 32u; ++sweep)
    {
        float maxOff = 0.0f;
        uint p = 0u;
        uint q = 1u;
        for (uint r = 0u; r < 6u; ++r)
        {
            for (uint c = r + 1u; c < 6u; ++c)
            {
                const float v = abs(avbdDf64ToFloat(D[r * 6u + c]));
                if (v > maxOff)
                {
                    maxOff = v;
                    p = r;
                    q = c;
                }
            }
        }
        if (maxOff <= 1.0e-13f)
            break;

        const AvbdDf64 app = D[p * 6u + p];
        const AvbdDf64 aqq = D[q * 6u + q];
        const AvbdDf64 apq = D[p * 6u + q];
        const AvbdDf64 diff = avbdDf64Sub(aqq, app);
        const AvbdDf64 tau = avbdDf64Div(diff, avbdDf64Mul(two, apq));
        const float tauF = avbdDf64ToFloat(tau);
        AvbdDf64 t;
        if (abs(tauF) > 1.0e8f)
        {
            // Avoid f32 overflow in tau*tau (fma(inf, -inf) = NaN);
            // for |tau| > 1e8, 1/(tau + sqrt(1+tau^2)) == 1/(2*tau) to < 5e-17.
            t = avbdDf64Div(apq, diff);
        }
        else
        {
            const AvbdDf64 root = avbdDf64Sqrt(avbdDf64Add(one, avbdDf64Mul(tau, tau)));
            t = (tauF >= 0.0f)
                ? avbdDf64Div(one, avbdDf64Add(tau, root))
                : avbdDf64Neg(avbdDf64Div(one, avbdDf64Add(avbdDf64Neg(tau), root)));
        }
        const AvbdDf64 cs = avbdDf64Div(one, avbdDf64Sqrt(avbdDf64Add(one, avbdDf64Mul(t, t))));
        const AvbdDf64 sn = avbdDf64Mul(t, cs);

        D[p * 6u + p] = avbdDf64Sub(app, avbdDf64Mul(t, apq));
        D[q * 6u + q] = avbdDf64Add(aqq, avbdDf64Mul(t, apq));
        D[p * 6u + q] = zero;
        D[q * 6u + p] = zero;

        for (uint k = 0u; k < 6u; ++k)
        {
            if (k == p || k == q)
                continue;
            const AvbdDf64 dkp = D[k * 6u + p];
            const AvbdDf64 dkq = D[k * 6u + q];
            const AvbdDf64 np = avbdDf64Sub(avbdDf64Mul(cs, dkp), avbdDf64Mul(sn, dkq));
            const AvbdDf64 nq = avbdDf64Add(avbdDf64Mul(sn, dkp), avbdDf64Mul(cs, dkq));
            D[k * 6u + p] = np; D[p * 6u + k] = np;
            D[k * 6u + q] = nq; D[q * 6u + k] = nq;
        }
        for (uint k = 0u; k < 6u; ++k)
        {
            const AvbdDf64 qkp = Q[k * 6u + p];
            const AvbdDf64 qkq = Q[k * 6u + q];
            Q[k * 6u + p] = avbdDf64Sub(avbdDf64Mul(cs, qkp), avbdDf64Mul(sn, qkq));
            Q[k * 6u + q] = avbdDf64Add(avbdDf64Mul(sn, qkp), avbdDf64Mul(cs, qkq));
        }
    }
}

void avbdFsComputeBaseInvInertia(inout AvbdDf64 Wreg[36], PxgQuat startQ, float lockedEps, out float baseInvMass, out PxgVec3 baseInvInertia)
{
    baseInvMass = max(max(avbdDf64ToFloat(Wreg[0]), max(avbdDf64ToFloat(Wreg[7]), avbdDf64ToFloat(Wreg[14]))), lockedEps);
    const PxgMat33 rotM = pxgMat33FromQuat(startQ);
    const PxgVec3 basis[3] = { rotM.column0, rotM.column1, rotM.column2 };
    float locI[3];
    for (uint ax = 0u; ax < 3u; ++ax)
    {
        const float bv[3] = { basis[ax].x, basis[ax].y, basis[ax].z };
        AvbdDf64 respAx = avbdDf64(0.0f);
        for (uint r = 0u; r < 3u; ++r)
            for (uint c = 0u; c < 3u; ++c)
                respAx = avbdDf64Add(respAx, avbdDf64Mul(avbdDf64TwoProd(bv[r], bv[c]), Wreg[(r + 3u) * 6u + (c + 3u)]));
        locI[ax] = max(avbdDf64ToFloat(respAx), lockedEps);
    }
    baseInvInertia = pxgVec3(locI[0], locI[1], locI[2]);
}

static const uint AVBD_FS_LOOP_WIDTH = 30u;
groupshared float gAvbdFsLoopShF[128];
groupshared uint gAvbdFsLoopShU[128];
groupshared float gAvbdFsLoopPivotRow[120];

void avbdFsUnpackInvInertiaMatrix(
    float4 col[7], out PxgMat33 topLeft, out PxgMat33 topRight, out PxgMat33 bottomLeft)
{
    topLeft = pxgMat33(
        pxgVec3(col[0].x, col[0].y, col[0].z),
        pxgVec3(col[0].w, col[1].x, col[1].y),
        pxgVec3(col[1].z, col[1].w, col[2].x));
    topRight = pxgMat33(
        pxgVec3(col[2].y, col[2].z, col[2].w),
        pxgVec3(col[3].x, col[3].y, col[3].z),
        pxgVec3(col[3].w, col[4].x, col[4].y));
    bottomLeft = pxgMat33(
        pxgVec3(col[4].z, col[4].w, col[5].x),
        pxgVec3(col[5].y, col[5].z, col[5].w),
        pxgVec3(col[6].x, col[6].y, col[6].z));
}

void avbdFsMulInvInertia(
    PxgMat33 topLeft, PxgMat33 topRight, PxgMat33 bottomLeft,
    PxgVec3 zTop, PxgVec3 zBot, out PxgVec3 dvTop, out PxgVec3 dvBot)
{
    dvTop = pxgMat33Transform(topLeft, zTop) + pxgMat33Transform(topRight, zBot);
    const PxgVec3 tlTzBot = pxgVec3(
        pxgDot(topLeft.column0, zBot),
        pxgDot(topLeft.column1, zBot),
        pxgDot(topLeft.column2, zBot));
    dvBot = pxgMat33Transform(bottomLeft, zTop) + tlTzBot;
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

void avbdFsReadSpatialVecSpv(uint8_t* basePtr, uint byteOff, uint lane, out PxgVec3 topV, out PxgVec3 botV)
{
    const float4 top = avbdSpvLdF4(basePtr, byteOff + lane * 16u);
    const float2 bot = *((float2*)(basePtr + byteOff + 512u + lane * 8u));
    topV = pxgVec3(top.x, top.y, top.z);
    botV = pxgVec3(top.w, bot.x, bot.y);
}

bool avbdFsReadLinkVelSpv(uint8_t* linkBlockPtr, uint lane, out PxgVec3 linVel, out PxgVec3 angVel)
{
    avbdFsReadSpatialVecSpv(linkBlockPtr, 9472u, lane, angVel, linVel);
    if (!avbdIsFiniteV3(linVel) || !avbdIsFiniteV3(angVel))
    {
        linVel = pxgVec3Zero();
        angVel = pxgVec3Zero();
        return false;
    }
    return true;
}

float avbdFsPointMobilitySpv(AvbdGpuArtiProxy* p, PxgVec3 dir, PxgVec3 arm)
{
    if (p->hasEffMass == 0u)
        return 0.0f;
    const PxgVec3 t = pxgCross(arm, dir);
    const float j[6] = { dir.x, dir.y, dir.z, t.x, t.y, t.z };
    float w = 0.0f;
    for (uint i = 0u; i < 6u; ++i)
    {
        float v = 0.0f;
        for (uint k = 0u; k < 6u; ++k)
            v += p->respExact[avbdSym6Idx(i, k)] * j[k];
        w += j[i] * v;
    }
    return max(0.0f, w);
}

void avbdFsPrepareSelfContactSpv(AvbdIterativeSolveData iter, uint r)
{
    AvbdGpuRowPrimal* row = &iter.rowsPrimal[r];
    row->flags |= AVBD_GPU_ROW_FS_SELF;
    pxgAtomicAdd(&iter.artiProxies[row->bodyA - iter.numRigidBodies].selfContactCount, 1u);
    pxgAtomicAdd(&iter.artiProxies[row->bodyB - iter.numRigidBodies].selfContactCount, 1u);
    iter.duals[r].pad = (iter.rowsCold[r].normalC0 <= 0.0f) ? -iter.duals[r].force.x : 0.0f;
    iter.duals[r].force = pxgVec3Zero();
    iter.duals[r].stick = 0u;
    AvbdGpuArtiProxy* pA = &iter.artiProxies[row->bodyA - iter.numRigidBodies];
    AvbdGpuArtiProxy* pB = &iter.artiProxies[row->bodyB - iter.numRigidBodies];
    const PxgQuat qA = iter.bodiesCold[row->bodyA].startPose.q;
    const PxgQuat qB = iter.bodiesCold[row->bodyB].startPose.q;
    const PxgVec3 axes[3] = { row->n, row->t0, pxgCross(row->n, row->t0) };
    float sm[3];
    for (uint i = 0u; i < 3u; ++i)
    {
        const bool tangent = (i != 0u) && ((row->flags & AVBD_GPU_ROW_SAME_ARMS) == 0u);
        const PxgVec3 a = pxgQuatRotate(qA, tangent ? row->tangentArmA : row->normalArmA);
        const PxgVec3 b = pxgQuatRotate(qB, tangent ? row->tangentArmB : row->normalArmB);
        const float w = avbdFsPointMobilitySpv(pA, axes[i], a) + avbdFsPointMobilitySpv(pB, axes[i], b);
        sm[i] = (w > 1.0e-7f) ? (1.0f / w) : 0.0f;
    }
    row->fsSelfMass = pxgVec3(sm[0], sm[1], sm[2]);
}

void avbdFsSolveSelfContactSpv(AvbdIterativeSolveData iter, uint r, float dt, float invDt)
{
    const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
    const uint a = iter.artiLinkOwner[row.bodyA - iter.numRigidBodies] >> 16u;
    const uint root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
    PxgArticulationCoreDesc* desc = iter.artiCoreDesc;
    const uint slot = a & 31u;
    uint8_t* linksBase = ((uint8_t*)desc->mArticulationLinkBlocks) + (a >> 5u) * desc->mMaxLinksPerArticulation * 29184u;
    PxgVec3 vATop, vABot, vBTop, vBBot;
    avbdFsReadSpatialVecSpv(linksBase + (row.bodyA - root) * 29184u, 9472u, slot, vATop, vABot);
    avbdFsReadSpatialVecSpv(linksBase + (row.bodyB - root) * 29184u, 9472u, slot, vBTop, vBBot);
    const PxgQuat qA = iter.bodiesCold[row.bodyA].startPose.q;
    const PxgQuat qB = iter.bodiesCold[row.bodyB].startPose.q;
    const PxgVec3 dv = vABot - vBBot;
    const PxgVec3 vn = dv + pxgCross(vATop, pxgQuatRotate(qA, row.normalArmA)) - pxgCross(vBTop, pxgQuatRotate(qB, row.normalArmB));
    const PxgVec3 vt = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? vn :
        (dv + pxgCross(vATop, pxgQuatRotate(qA, row.tangentArmA)) - pxgCross(vBTop, pxgQuatRotate(qB, row.tangentArmB)));
    const float gap = iter.rowsCold[r].normalC0;
    const float target = -(gap < 0.0f ? 0.5f : 1.0f) * gap * invDt;
    AvbdGpuDual dual = iter.duals[r];
    const PxgVec3 old = -dual.force * dt;
    const PxgVec3 residual = pxgVec3(target - pxgDot(row.n, vn), -pxgDot(row.t0, vt), -pxgDot(pxgCross(row.n, row.t0), vt));
    const uint degree = max(iter.artiProxies[row.bodyA - iter.numRigidBodies].selfContactCount,
        iter.artiProxies[row.bodyB - iter.numRigidBodies].selfContactCount);
    const float relaxation = min(0.12f, 1.7f / float(max(1u, degree)));
    PxgVec3 next = old + pxgVec3(row.fsSelfMass.x * residual.x, row.fsSelfMass.y * residual.y, row.fsSelfMass.z * residual.z) * relaxation;
    if (!avbdIsFiniteV3(next))
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        return;
    }
    next.x += 0.65f * dual.pad * dt;
    dual.pad = 0.0f;
    next.x = clamp(next.x, 0.0f, -row.minForce * dt);
    const float limit = row.friction * next.x;
    const float mag = sqrt(next.y * next.y + next.z * next.z);
    if (mag > limit)
    {
        next.y *= limit / mag;
        next.z *= limit / mag;
    }
    const PxgVec3 d = next - old;
    dual.force = -next * invDt;
    iter.duals[r] = dual;
    AvbdGpuVelStateRW st;
    st.normalImpulse = d.x; st.tangentImpulse0 = d.y; st.tangentImpulse1 = d.z; st.flags = 0u;
    iter.velStateRW[r] = st;
}

void avbdFsPrepareLoopResponseSpv(
    AvbdIterativeSolveData iter, AvbdJointProgram jobs,
    uint a, uint jid, uint n, bool active, uint tid)
{
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint wBase = warp * 32u;
    const uint axis = lane % 3u;
    PxgArticulationCoreDesc* desc = iter.artiCoreDesc;

    uint slot = 0u;
    uint root = 0u;
    uint numLinks = 0u;
    bool fixBase = true;
    uint8_t* blockPtr = (uint8_t*)desc->mArticulationBlocks;
    uint8_t* linksBase = (uint8_t*)desc->mArticulationLinkBlocks;
    uint8_t* dofsBase = desc->mArticulationDofBlocks;
    PxgVec3 zATop = pxgVec3Zero(), zABot = pxgVec3Zero();
    PxgVec3 zBTop = pxgVec3Zero(), zBBot = pxgVec3Zero();
    uint lA = 0u, lB = 0u;

    if (active)
    {
        slot = a & 31u;
        root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
        blockPtr = ((uint8_t*)desc->mArticulationBlocks) + (a >> 5u) * 7168u;
        linksBase = ((uint8_t*)desc->mArticulationLinkBlocks) + (a >> 5u) * desc->mMaxLinksPerArticulation * 29184u;
        dofsBase = desc->mArticulationDofBlocks + (a >> 5u) * desc->mMaxDofsPerArticulation * 12160u;
        numLinks = avbdSpvLdU32(blockPtr, 3712u + slot * 4u);
        fixBase = (avbdSpvLdU32(blockPtr, 3584u + slot * 4u) & AVBD_ARTI_FLAG_FIX_BASE) != 0u;

        if (lane < n)
        {
            const AvbdJointWork w = jobs.work[jid];
            PxgD6JointData* jArr = (PxgD6JointData*)jobs.pre->artiJointData;
            const PxgD6JointData j = jArr[w.slot];
            const PxgTransform pA = iter.bodiesCold[w.solver[0]].startPose;
            const PxgTransform pB = iter.bodiesCold[w.solver[1]].startPose;
            const PxgVec3 rA = pxgQuatRotate(pA.q, j.c2b[0].p);
            const PxgVec3 rB = pxgQuatRotate(pB.q, j.c2b[1].p);
            const PxgVec3 dir = pxgVec3(axis == 0u ? 1.0f : 0.0f, axis == 1u ? 1.0f : 0.0f, axis == 2u ? 1.0f : 0.0f);
            const PxgVec3 angA = pxgCross(rA, dir);
            const PxgVec3 angB = pxgCross(dir, rB);

            AvbdGeneralJointRows* jr = &jobs.genRows[jid];
            jr->jLinA[axis] = dir;
            jr->jLinB[axis] = -dir;
            jr->jAngA[axis] = angA;
            jr->jAngB[axis] = angB;
            jr->C[axis] = avbdVec3Comp((pA.p - pB.p) + (rA - rB), axis);
            jr->lambda[axis] = 0.0f;
            jr->rho[axis] = 0.0f;
            if (axis == 0u)
            {
                const uint rf = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE;
                jr->rowFlagsPack[0] = rf | (rf << 8u) | (rf << 16u);
                jr->numRows = 3u;
                jr->jointFlags = 0u;
                jr->body0WorldOffset = rA;
                jr->pointLocalA = j.c2b[0].p;
                jr->pointLocalB = j.c2b[1].p;
            }
            zATop = dir; zABot = angA;
            zBTop = -dir; zBBot = angB;
            lA = w.solver[0] - root;
            lB = w.solver[1] - root;
        }
    }

    float row[AVBD_FS_LOOP_WIDTH];
    for (uint i = 0u; i < AVBD_FS_LOOP_WIDTH; ++i)
        row[i] = 0.0f;

    gAvbdFsLoopShU[tid] = numLinks;
    pxgStorageGroupBarrier();
    const uint maxLinks = max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96]));
    pxgStorageGroupBarrier();

    if (maxLinks > 1u)
    {
        for (uint l = maxLinks - 1u; l > 0u; --l)
        {
            const bool onA = active && (lane < n) && (l == lA);
            const bool onB = active && (lane < n) && (l == lB);
            gAvbdFsLoopShU[tid] = (onA || onB) ? 1u : 0u;
            pxgStorageGroupBarrier();

            bool warpActive = false;
            for (uint i = 0u; i < 32u; ++i)
                if (gAvbdFsLoopShU[wBase + i] != 0u) warpActive = true;

            uint count = 0u;
            float qv[3] = { 0.0f, 0.0f, 0.0f };
            float dqArr[3] = { 0.0f, 0.0f, 0.0f };
            if (active && warpActive && l < numLinks)
            {
                uint8_t* linkPtr = linksBase + l * 29184u;
                PxgVec3 zTop = onA ? zATop : pxgVec3Zero();
                PxgVec3 zBot = onA ? zABot : pxgVec3Zero();
                if (onB) { zTop = zTop + zBTop; zBot = zBot + zBBot; }
                const uint jointOff = avbdSpvLdU32(linkPtr, 28544u + slot * 4u);
                count = avbdSpvLdU8(linkPtr, 28800u + slot);
                for (uint k = 0u; k < count; ++k)
                {
                    uint8_t* dofPtr = dofsBase + (jointOff + k) * 12160u;
                    PxgVec3 mmTop, mmBot;
                    avbdFsReadSpatialVecSpv(dofPtr, 1152u, slot, mmTop, mmBot);
                    qv[k] = pxgDot(mmBot, zTop) + pxgDot(mmTop, zBot);
                }
                for (uint k = 0u; k < count; ++k)
                {
                    uint8_t* dofPtr = dofsBase + (jointOff + k) * 12160u;
                    float dq = avbdSpvLdF32(dofPtr, 4224u + slot * 4u) * qv[0];
                    if (count > 1u) dq += avbdSpvLdF32(dofPtr, 4352u + slot * 4u) * qv[1];
                    if (count > 2u) dq += avbdSpvLdF32(dofPtr, 4480u + slot * 4u) * qv[2];
                    dqArr[k] = dq;
                    PxgVec3 idwTop, idwBot;
                    avbdFsReadSpatialVecSpv(dofPtr, 2688u, slot, idwTop, idwBot);
                    zTop = zTop + idwTop * (-qv[k]);
                    zBot = zBot + idwBot * (-qv[k]);
                }
                const PxgVec3 rw = pxgVec3(
                    avbdSpvLdF32(linkPtr, 21120u + slot * 4u),
                    avbdSpvLdF32(linkPtr, 21248u + slot * 4u),
                    avbdSpvLdF32(linkPtr, 21376u + slot * 4u));
                zBot = zBot + pxgCross(rw, zTop);
                const uint parent = avbdSpvLdU32(linkPtr, 28672u + slot * 4u);
                if (onA) { zATop = zTop; zABot = zBot; lA = parent; }
                if (onB)
                {
                    zBTop = onA ? pxgVec3Zero() : zTop;
                    zBBot = onA ? pxgVec3Zero() : zBot;
                    lB = parent;
                }
            }

            for (uint k = 0u; k < 3u; ++k)
            {
                const bool hasK = active && warpActive && (l < numLinks) && (k < count) && (lane < n);
                gAvbdFsLoopShF[tid] = hasK ? qv[k] : 0.0f;
                pxgStorageGroupBarrier();
                if (hasK)
                {
                    const float dq = dqArr[k];
                    for (uint i = 0u; i < n; ++i)
                        row[i] += dq * gAvbdFsLoopShF[wBase + i];
                }
                pxgStorageGroupBarrier();
            }
        }
    }

    const bool hasRoot = active && !fixBase && (lane < n);
    PxgVec3 zRootTop = pxgVec3Zero(), zRootBot = pxgVec3Zero();
    PxgVec3 dvRootTop = pxgVec3Zero(), dvRootBot = pxgVec3Zero();
    if (hasRoot)
    {
        float4 cols[7];
        for (uint c = 0u; c < 7u; ++c)
            cols[c] = avbdSpvLdF4(blockPtr, (c * 32u + slot) * 16u);
        PxgMat33 tl, tr, bl;
        avbdFsUnpackInvInertiaMatrix(cols, tl, tr, bl);
        zRootTop = zATop + zBTop;
        zRootBot = zABot + zBBot;
        avbdFsMulInvInertia(tl, tr, bl, zRootTop, zRootBot, dvRootTop, dvRootBot);
    }
    for (uint i = 0u; i < 3u; ++i)
    {
        gAvbdFsLoopShF[tid] = hasRoot ? avbdVec3Comp(zRootTop, i) : 0.0f;
        pxgStorageGroupBarrier();
        if (hasRoot)
        {
            const float dvb = avbdVec3Comp(dvRootBot, i);
            for (uint c = 0u; c < n; ++c)
                row[c] += dvb * gAvbdFsLoopShF[wBase + c];
        }
        pxgStorageGroupBarrier();

        gAvbdFsLoopShF[tid] = hasRoot ? avbdVec3Comp(zRootBot, i) : 0.0f;
        pxgStorageGroupBarrier();
        if (hasRoot)
        {
            const float dvt = avbdVec3Comp(dvRootTop, i);
            for (uint c = 0u; c < n; ++c)
                row[c] += dvt * gAvbdFsLoopShF[wBase + c];
        }
        pxgStorageGroupBarrier();
    }

    gAvbdFsLoopShF[tid] = (active && lane < n) ? row[lane] : 0.0f;
    pxgStorageGroupBarrier();
    float scale = 0.0f;
    for (uint i = 0u; i < 32u; ++i)
        scale = max(scale, gAvbdFsLoopShF[wBase + i]);
    if (active && lane < n)
        row[lane] += max(1.0e-6f, scale * 1.0e-5f);

    gAvbdFsLoopShU[tid] = active ? n : 0u;
    pxgStorageGroupBarrier();
    const uint maxN = max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96]));
    pxgStorageGroupBarrier();

    bool badPivot = false;
    for (uint k = 0u; k < maxN; ++k)
    {
        if (active && !badPivot && lane == k && k < n)
        {
            gAvbdFsLoopShF[wBase] = row[k];
            for (uint i = 0u; i < n; ++i)
                gAvbdFsLoopPivotRow[warp * AVBD_FS_LOOP_WIDTH + i] = (i == k) ? 1.0f : row[i];
        }
        pxgStorageGroupBarrier();

        if (active && !badPivot && k < n)
        {
            const float pivot = gAvbdFsLoopShF[wBase];
            if (!(pivot > 0.0f) || !avbdIsFiniteF(pivot))
            {
                badPivot = true;
                if (lane == 0u)
                    pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
            }
            else
            {
                const float f = row[k] / pivot;
                row[k] = (lane == k) ? 1.0f : 0.0f;
                for (uint i = 0u; i < n; ++i)
                {
                    const float v = gAvbdFsLoopPivotRow[warp * AVBD_FS_LOOP_WIDTH + i];
                    row[i] = (lane == k) ? (v / pivot) : (row[i] - f * v);
                }
            }
        }
        pxgStorageGroupBarrier();
    }

    if (active && !badPivot && lane < n)
    {
        float* response = (float*)(uint64_t(jobs.genScratch1d) + uint64_t(jid * AVBD_EMBED_MAX_GEN_ROWS * 80u + axis * AVBD_FS_LOOP_WIDTH * 4u));
        for (uint i = 0u; i < n; ++i)
            response[i] = row[i];
    }
}

void avbdFsSelfLoopsRangeSpv(
    AvbdIterativeSolveData iter, AvbdJointProgram jobs, float invDt, uint tid, bool prepare,
    uint startArti, uint endArti)
{
    if (jobs.count == 0u || endArti <= startArti)
        return;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint wBase = warp * 32u;
    const uint axis = lane % 3u;
    const uint numRounds = (endArti - startArti + 3u) >> 2u;
    const uint locksPerBatch = AVBD_FS_LOOP_WIDTH / 3u;
    PxgArticulationCoreDesc* desc = iter.artiCoreDesc;

    for (uint round = 0u; round < numRounds; ++round)
    {
        const uint a = startArti + round * 4u + warp;
        uint root = 0u;
        uint id = PXG_MAX_U32;
        uint batches = 0u;
        bool hasLoop = false;
        if (a < endArti)
        {
            root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
            id = jobs.bodyGroupId[root];
            if (id != PXG_MAX_U32)
            {
                hasLoop = true;
                const uint lc = iter.artiProxies[root - iter.numRigidBodies].loopCount;
                batches = (lc + locksPerBatch - 1u) / locksPerBatch;
            }
        }

        gAvbdFsLoopShU[tid] = hasLoop ? batches : 0u;
        pxgStorageGroupBarrier();
        const uint maxBatches = max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96]));
        pxgStorageGroupBarrier();

        for (uint batch = 0u; batch < maxBatches; ++batch)
        {
            const bool active = hasLoop && (batch < batches) && (id != PXG_MAX_U32);
            uint jid = id;
            uint n = 0u;
            if (active)
            {
                while (id != PXG_MAX_U32 && n < AVBD_FS_LOOP_WIDTH)
                {
                    if ((lane / 3u) == (n / 3u))
                        jid = id;
                    id = jobs.genRows[id].nextFsLoop;
                    n += 3u;
                }
            }

            if (prepare)
            {
                avbdFsPrepareLoopResponseSpv(iter, jobs, a, jid, n, active, tid);
                continue;
            }

            const uint slot = a & 31u;
            uint8_t* linksBase = ((uint8_t*)desc->mArticulationLinkBlocks) + (active ? ((a >> 5u) * desc->mMaxLinksPerArticulation * 29184u) : 0u);
            float rhs = 0.0f;
            if (active && lane < n)
            {
                const AvbdJointWork w = jobs.work[jid];
                AvbdGeneralJointRows* jr = &jobs.genRows[jid];
                PxgVec3 vATop, vABot, vBTop, vBBot;
                avbdFsReadSpatialVecSpv(linksBase + (w.solver[0] - root) * 29184u, 9472u, slot, vATop, vABot);
                avbdFsReadSpatialVecSpv(linksBase + (w.solver[1] - root) * 29184u, 9472u, slot, vBTop, vBBot);
                const float speed = avbdVec3Comp(vABot - vBBot, axis) +
                    pxgDot(jr->jAngA[axis], vATop) + pxgDot(jr->jAngB[axis], vBTop);
                rhs = -0.8f * invDt * jr->C[axis] - speed;
            }
            gAvbdFsLoopShF[tid] = rhs;
            pxgStorageGroupBarrier();

            float impulse = 0.0f;
            if (active && lane < n)
            {
                float* response = (float*)(uint64_t(jobs.genScratch1d) + uint64_t(jid * AVBD_EMBED_MAX_GEN_ROWS * 80u + axis * AVBD_FS_LOOP_WIDTH * 4u));
                for (uint i = 0u; i < n; ++i)
                    impulse += response[i] * gAvbdFsLoopShF[wBase + i];
                impulse /= float(batches);
            }
            gAvbdFsLoopShU[tid] = (active && lane < n && !avbdIsFiniteF(impulse * invDt)) ? 1u : 0u;
            pxgStorageGroupBarrier();

            bool anyBad = false;
            for (uint i = 0u; i < 32u; ++i)
                if (gAvbdFsLoopShU[wBase + i] != 0u) anyBad = true;
            if (active && anyBad && lane == 0u)
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
            pxgStorageGroupBarrier();

            gAvbdFsLoopShU[tid] = (active && lane < n) ? jid : 0u;
            gAvbdFsLoopShF[tid] = (active && lane < n) ? impulse : 0.0f;
            pxgStorageGroupBarrier();

            if (active && !anyBad)
            {
                if (lane < n)
                    jobs.genRows[jid].lambda[axis] -= impulse * invDt;

                uint8_t* blockPtr = ((uint8_t*)desc->mArticulationBlocks) + (a >> 5u) * 7168u;
                const uint numLinks = avbdSpvLdU32(blockPtr, 3712u + slot * 4u);
                for (uint first = 0u; first < numLinks; first += 32u)
                {
                    const bool inRange = (first + lane) < numLinks;
                    const uint b = root + first + lane;
                    PxgVec3 zTop = pxgVec3Zero();
                    PxgVec3 zBot = pxgVec3Zero();
                    bool touched = false;
                    for (uint i = 0u; i < n; i += 3u)
                    {
                        const uint j = gAvbdFsLoopShU[wBase + i];
                        const PxgVec3 f = pxgVec3(gAvbdFsLoopShF[wBase + i], gAvbdFsLoopShF[wBase + i + 1u], gAvbdFsLoopShF[wBase + i + 2u]);
                        if (!inRange)
                            continue;
                        const AvbdJointWork e = jobs.work[j];
                        if (b == e.solver[0] || b == e.solver[1])
                        {
                            const bool sideA = (b == e.solver[0]);
                            const PxgVec3 arm = pxgQuatRotate(iter.bodiesCold[b].startPose.q, sideA ? jobs.genRows[j].pointLocalA : jobs.genRows[j].pointLocalB);
                            const PxgVec3 neg = sideA ? -f : f;
                            zTop = zTop + neg;
                            zBot = zBot + pxgCross(arm, neg);
                            touched = true;
                        }
                    }
                    if (inRange && touched)
                    {
                        uint8_t* lp = linksBase + (first + lane) * 29184u;
                        avbdFsAddSpatialImpulseSpv(lp, 11776u, slot, zTop, zBot);
                        avbdFsAddSpatialImpulseSpv(lp, 14080u, slot, zTop, zBot);
                    }
                }
            }
            pxgStorageGroupBarrier();
        }

        if (hasLoop && id != PXG_MAX_U32 && lane == 0u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        if (!prepare && hasLoop && lane == 0u)
        {
            uint8_t* blockPtr = ((uint8_t*)desc->mArticulationBlocks) + (a >> 5u) * 7168u;
            avbdSpvStU8(blockPtr, 7040u + (a & 31u), AVBD_ARTI_STATE_HAS_IMPULSES);
        }
    }
}

PxgTransform avbdFsReadAccumPoseSpv(uint8_t* linkBlockPtr, uint lane)
{
    const float4 qf = avbdSpvLdF4(linkBlockPtr, 23552u + lane * 16u);
    const float4 pf = avbdSpvLdF4(linkBlockPtr, 23552u + 512u + lane * 16u);
    PxgTransform t;
    t.q = pxgQuat(qf.x, qf.y, qf.z, qf.w);
    t.p = pxgVec3(pf.x, pf.y, pf.z);
    return t;
}

void avbdFsAddSpatialImpulseSpv(uint8_t* linkBlockPtr, uint baseOff, uint lane, PxgVec3 topV, PxgVec3 botV)
{
    float4* pTop = (float4*)(linkBlockPtr + baseOff + lane * 16u);
    float2* pBot = (float2*)(linkBlockPtr + baseOff + 512u + lane * 8u);
    *pTop = *pTop + float4(topV.x, topV.y, topV.z, botV.x);
    *pBot = *pBot + float2(botV.y, botV.z);
}

void avbdFsRefreshProxyMetricSpv(
    AvbdGpuArtiProxy* proxy, inout AvbdGpuBodyPrimal bp, inout AvbdGpuBodyCold bc, float invDt2)
{
    const float scaleInvH2 = proxy->effScale * invDt2;
    for (uint i = 0u; i < 21u; ++i)
        proxy->effMassInvH2[i] = proxy->baseEffMass[i] * scaleInvH2;

    bp.massInvH2 = (proxy->effMassInvH2[0] + proxy->effMassInvH2[6] + proxy->effMassInvH2[11]) * (1.0f / 3.0f);
    bp.i00 = proxy->effMassInvH2[15];
    bp.i11 = proxy->effMassInvH2[18];
    bp.i22 = proxy->effMassInvH2[20];
    bp.i01 = proxy->effMassInvH2[16];
    bp.i02 = proxy->effMassInvH2[17];
    bp.i12 = proxy->effMassInvH2[19];

    const float invScale = 1.0f / max(proxy->effScale, 1.0e-3f);
    bc.invMass = proxy->baseInvMass * invScale;
    bc.invInertia = proxy->baseInvInertia * invScale;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstonePrepareLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint linkSlot = dtid.x;
    if (linkSlot >= iter.totalArtiLinks)
        return;

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    if (uint64_t(artiDesc) == 0ull)
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        return;
    }

    const uint packed = iter.artiLinkOwner[linkSlot];
    const uint a = packed >> 16u;
    const uint l = packed & 0xFFFFu;
    if (a >= iter.nbActiveArticulations)
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        return;
    }

    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = artiDesc->mMaxLinksPerArticulation;
    uint8_t* artiBlockPtr = ((uint8_t*)artiDesc->mArticulationBlocks) + blockIdxArti * 7168u;
    uint8_t* linkBlockPtr = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + (blockIdxArti * maxLinks + l) * 29184u;

    const uint numLinks = avbdSpvLdU32(artiBlockPtr, 3712u + lane * 4u);
    const uint nodeIndex = pxgNodeIndexId(artiDesc->islandNodeIndices[a + artiDesc->articulationOffset]);
    const uint artiRemapId = avbdSpvLdU32(artiBlockPtr, 4352u + lane * 4u);
    const uint base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
    const uint b = base + l;

    if (l >= numLinks || artiRemapId >= iter.totalArticulationCapacity || b >= iter.totalBodies)
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        return;
    }

    if (l == 0u)
    {
        iter.artiLinkBase[artiRemapId] = base;
        artiDesc->solverBodyIndices[nodeIndex] = a;
        if (a == 0u && uint64_t(iter.artiAnyScaleBoosted) != 0ull)
            *iter.artiAnyScaleBoosted = 0u;
    }

    iter.bodyRowCounts[b] = 0u;
    iter.velBodyHasStatic[b] = 0u;

    const PxgTransform startPose = avbdFsReadAccumPoseSpv(linkBlockPtr, lane);
    const bool fixBase = (avbdSpvLdU32(artiBlockPtr, 3584u + lane * 4u) & AVBD_ARTI_FLAG_FIX_BASE) != 0u;
    const float4 invI_invM = avbdSpvLdF4(linkBlockPtr, 27648u + lane * 16u);
    const bool isFixedRoot = (l == 0u) && fixBase;

    AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkSlot];
    for (uint i = 0u; i < 21u; ++i)
    {
        proxy->respExact[i] = 0.0f;
        proxy->baseEffMass[i] = 0.0f;
        proxy->movEffMass[i] = 0.0f;
        proxy->effMassInvH2[i] = 0.0f;
    }
    for (uint i = 0u; i < 6u; ++i) proxy->forceBias[i] = 0.0f;
    proxy->effScale = 1.0f;
    proxy->baseInvMass = 0.0f;
    proxy->baseInvInertia = pxgVec3Zero();
    proxy->hasEffMass = 0u;
    proxy->fsPos = startPose.p;
    proxy->applied = 0u;
    proxy->fsRot = startPose.q;
    proxy->impLin = pxgVec3Zero();
    proxy->artiIndex = a;
    proxy->impAng = pxgVec3Zero();
    proxy->linkIndex = l;
    proxy->prevFsPos = pxgVec3Zero();
    proxy->treeOmega = 0.75f;
    proxy->prevFsRot = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    proxy->reqDp = pxgVec3Zero(); proxy->pad1 = 0u;
    proxy->reqDth = pxgVec3Zero(); proxy->pad2 = 0u;
    proxy->dJLin = pxgVec3Zero(); proxy->loopCount = 0u;
    proxy->dJAng = pxgVec3Zero(); proxy->selfContactCount = 0u;

    if (isFixedRoot)
    {
        AvbdGpuLivePose lp; lp.p = startPose.p; lp.isDynamic = 0u; lp.q = startPose.q;
        iter.livePoses[b] = lp;
        AvbdGpuBodyPrimal bp;
        bp.target = startPose.p; bp.massInvH2 = 0.0f; bp.rotationTarget = startPose.q;
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;
        iter.bodiesPrimal[b] = bp;
        AvbdGpuBodyCold bc;
        bc.startPose = startPose; bc.velocity = pxgVec3Zero(); bc.invMass = 0.0f;
        bc.angularVelocity = pxgVec3Zero(); bc.maxContactImpulse = PXG_MAX_F32;
        bc.invInertia = pxgVec3Zero(); bc.lockFlags = 0u;
        bc.limitLinDecay = 1.0f; bc.limitAngDecay = 1.0f; bc.limitLinSq = PXG_MAX_F32; bc.limitAngSq = PXG_MAX_F32;
        bc.nodeIndex = nodeIndex; bc.isDynamic = 0u; bc.hasContact = 0u; bc.pairLane = 0u; bc.reserved = artiRemapId;
        iter.bodiesCold[b] = bc;
        AvbdVelocityPair vp; vp.linear = pxgVec3Zero(); vp.angular = pxgVec3Zero();
        iter.velocities[b] = vp;
        return;
    }

    AvbdDf64 D[36];
    for (uint k = 0u; k < 9u; ++k)
    {
        const float4 v = avbdSpvLdF4(linkBlockPtr, 3584u + (k * 32u + lane) * 16u);
        const float vals[4] = { v.x, v.y, v.z, v.w };
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint idx = k * 4u + j;
            const uint col = idx / 6u;
            const uint rowRaw = idx % 6u;
            const uint row = (rowRaw >= 3u) ? (rowRaw - 3u) : (rowRaw + 3u);
            D[row * 6u + col] = avbdDf64(vals[j]);
        }
    }
    for (uint r = 0u; r < 6u; ++r)
    {
        for (uint c = r + 1u; c < 6u; ++c)
        {
            const AvbdDf64 sym = avbdDf64Mul(avbdDf64(0.5f), avbdDf64Add(D[r * 6u + c], D[c * 6u + r]));
            D[r * 6u + c] = sym;
            D[c * 6u + r] = sym;
        }
    }
    for (uint r = 0u; r < 6u; ++r)
        for (uint c = r; c < 6u; ++c)
            proxy->respExact[avbdSym6Idx(r, c)] = avbdDf64ToFloat(D[r * 6u + c]);

    AvbdDf64 Q[36];
    avbdFsJacobiEigen6x6InPlace(D, Q);

    AvbdDf64 evals[6];
    float maxEval = 0.0f;
    for (uint d = 0u; d < 6u; ++d)
    {
        evals[d] = D[d * 6u + d];
        maxEval = max(maxEval, avbdDf64ToFloat(evals[d]));
    }

    float baseInvM = 0.0f;
    PxgVec3 baseInvI = pxgVec3Zero();
    const bool isMovable = (maxEval > 1.0e-10f);
    if (isMovable)
    {
        const float movableTol = max(maxEval * 1.0e-4f, 1.0e-10f);
        const float lockedEps = max(maxEval * 1.0e-3f, 1.0e-8f);
        const AvbdDf64 one = avbdDf64(1.0f);
        const AvbdDf64 lockDf = avbdDf64(lockedEps);
        AvbdDf64 lamReg[6];
        AvbdDf64 invLam0[6];
        AvbdDf64 invLamMov[6];
        for (uint k = 0u; k < 6u; ++k)
        {
            const float ek = avbdDf64ToFloat(evals[k]);
            const bool mov = (ek > movableTol);
            lamReg[k] = mov ? evals[k] : lockDf;
            invLam0[k] = avbdDf64Div(one, lamReg[k]);
            invLamMov[k] = mov ? avbdDf64Div(one, evals[k]) : avbdDf64(0.0f);
        }
        for (uint r = 0u; r < 6u; ++r)
        {
            for (uint c = 0u; c < 6u; ++c)
            {
                AvbdDf64 wreg = avbdDf64(0.0f);
                AvbdDf64 m0 = avbdDf64(0.0f);
                AvbdDf64 mmov = avbdDf64(0.0f);
                for (uint k = 0u; k < 6u; ++k)
                {
                    const AvbdDf64 qrk = avbdDf64Mul(Q[r * 6u + k], Q[c * 6u + k]);
                    wreg = avbdDf64Add(wreg, avbdDf64Mul(lamReg[k], qrk));
                    m0 = avbdDf64Add(m0, avbdDf64Mul(invLam0[k], qrk));
                    mmov = avbdDf64Add(mmov, avbdDf64Mul(invLamMov[k], qrk));
                }
                const uint idx = r * 6u + c;
                D[idx] = wreg;
                if (c >= r)
                {
                    const uint symIdx = avbdSym6Idx(r, c);
                    proxy->baseEffMass[symIdx] = avbdDf64ToFloat(m0);
                    proxy->movEffMass[symIdx] = avbdDf64ToFloat(mmov);
                }
            }
        }
        avbdFsComputeBaseInvInertia(D, startPose.q, lockedEps, baseInvM, baseInvI);
    }

    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invDt2 = invDt * invDt;

    PxgVec3 linVel, angVel;
    if (!avbdFsReadLinkVelSpv(linkBlockPtr, lane, linVel, angVel))
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    proxy->fsPos = startPose.p + linVel * dt;
    proxy->fsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(angVel * dt) * startPose.q);

    if (!isMovable)
    {
        for (uint i = 0u; i < 21u; ++i)
        {
            proxy->respExact[i] = 0.0f;
            proxy->baseEffMass[i] = 0.0f;
            proxy->movEffMass[i] = 0.0f;
        }
        proxy->hasEffMass = 0u;
        AvbdGpuLivePose lp; lp.p = proxy->fsPos; lp.isDynamic = 0u; lp.q = proxy->fsRot;
        iter.livePoses[b] = lp;
        AvbdGpuBodyPrimal bp;
        bp.target = proxy->fsPos; bp.massInvH2 = 0.0f; bp.rotationTarget = proxy->fsRot;
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;
        iter.bodiesPrimal[b] = bp;
        AvbdGpuBodyCold bc;
        bc.startPose = startPose; bc.velocity = linVel; bc.invMass = 0.0f;
        bc.angularVelocity = angVel; bc.maxContactImpulse = PXG_MAX_F32;
        bc.invInertia = pxgVec3Zero(); bc.lockFlags = 0u;
        bc.limitLinDecay = 1.0f; bc.limitAngDecay = 1.0f; bc.limitLinSq = PXG_MAX_F32; bc.limitAngSq = PXG_MAX_F32;
        bc.nodeIndex = nodeIndex; bc.isDynamic = 0u; bc.hasContact = 0u; bc.pairLane = 0u; bc.reserved = artiRemapId;
        iter.bodiesCold[b] = bc;
        AvbdVelocityPair vp; vp.linear = linVel; vp.angular = angVel;
        iter.velocities[b] = vp;
        return;
    }

    proxy->baseInvMass = baseInvM;
    proxy->baseInvInertia = baseInvI;
    proxy->hasEffMass = 1u;

    AvbdGpuLivePose lp; lp.p = proxy->fsPos; lp.isDynamic = 1u; lp.q = proxy->fsRot;
    iter.livePoses[b] = lp;

    AvbdGpuBodyPrimal bp;
    bp.target = proxy->fsPos; bp.massInvH2 = 0.0f; bp.rotationTarget = proxy->fsRot;
    bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
    bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;

    const float4 dampLim = avbdSpvLdF4(linkBlockPtr, 27136u + lane * 16u);
    AvbdGpuBodyCold bc;
    bc.startPose = startPose;
    bc.velocity = linVel; bc.invMass = 0.0f;
    bc.angularVelocity = angVel; bc.maxContactImpulse = PXG_MAX_F32;
    bc.invInertia = pxgVec3Zero(); bc.lockFlags = 0u;
    bc.limitLinDecay = 1.0f / (1.0f + max(0.0f, dampLim.x) * dt);
    bc.limitAngDecay = 1.0f / (1.0f + max(0.0f, dampLim.y) * dt);
    bc.limitLinSq = dampLim.z;
    bc.limitAngSq = dampLim.w;
    bc.nodeIndex = nodeIndex; bc.isDynamic = 1u; bc.hasContact = 0u; bc.pairLane = 1u; bc.reserved = artiRemapId;

    avbdFsRefreshProxyMetricSpv(proxy, bp, bc, invDt2);
    iter.bodiesPrimal[b] = bp;
    iter.bodiesCold[b] = bc;
    AvbdVelocityPair vp; vp.linear = linVel; vp.angular = angVel;
    iter.velocities[b] = vp;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneInitCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gtid.x;

    if (!avbdGenColorGraphAndScatterSpv(jobs, iter, tid, true))
        return;

    const uint numRows = iter.counters->words[0];
    if (jobs.artiExtJointCount != 0u && numRows > 0u)
    {
        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
            const uint bA = row.bodyA;
            const uint bB = row.bodyB;
            if ((row.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u &&
                bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
                bA < iter.totalBodies && bB < iter.totalBodies)
            {
                const uint a = iter.artiLinkOwner[bA - iter.numRigidBodies] >> 16u;
                if (a == (iter.artiLinkOwner[bB - iter.numRigidBodies] >> 16u) &&
                    jobs.bodyGroupId[iter.numRigidBodies + iter.artiActiveLinkOffsets[a]] != PXG_MAX_U32)
                    avbdFsPrepareSelfContactSpv(iter, r);
            }
        }
        pxgStorageGroupBarrier();
    }

    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        if ((jobs.work[jid].flags & AVBD_WORK_FS_LOOP) == 0u && !avbdGenRefreshJointSpv(jobsPtr, &sharedDesc->iterativeData, jid, true, dt, invDt))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
    pxgStorageGroupBarrier();

    if (jobs.artiExtJointCount != 0u)
    {
        avbdFsSelfLoopsSpv(iter, jobs, invDt, tid, true);
        pxgStorageGroupBarrier();
    }

    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        avbdGenReportRejectSpv(jobs, iter, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint innerSweeps,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint numRows = iter.counters->words[0];
    const uint numColors = jobs.state->numGenColors;
    const uint overflowCount = jobs.state->genOverflowCount;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;
    AvbdGpuLivePose* poses = iter.livePoses;

    if (numRows > 0u && uint64_t(iter.artiAnyScaleBoosted) != 0ull && (*iter.artiAnyScaleBoosted) != 0u)
    {
        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdGpuRowPrimal rowP = iter.rowsPrimal[r];
            if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
                continue;
            const uint bA = rowP.bodyA;
            const uint bB = rowP.bodyB;
            const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
                (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
                iter.artiProxies[bA - iter.numRigidBodies].hasEffMass != 0u);
            const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
                (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
                iter.artiProxies[bB - iter.numRigidBodies].hasEffMass != 0u);
            if (!aArtic && !bArtic)
                continue;
            AvbdGpuDual dual = iter.duals[r];
            const float wN = avbdRowMobilityColdSpv(iter.bodiesCold, poses, rowP, rowP.n, false);
            if (wN > 0.0f && dt > 0.0f)
                avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
            if (dual.force.x < 0.0f)
                avbdConditionRowTangentsSpv(iter.bodiesCold, poses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
            iter.duals[r] = dual;
        }
        pxgStorageGroupBarrier();
        if (tid == 0u)
            *iter.artiAnyScaleBoosted = 0u;
        pxgStorageGroupBarrier();
    }

    const uint sweeps = max(1u, innerSweeps);
    const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
    for (uint sw = 0u; sw < sweeps; ++sw)
    {
        for (uint c = 0u; c < totalPasses; ++c)
        {
            const bool isOverflow = (c == numColors);
            const uint cBegin = isOverflow ? 0u : jobs.genColorOffsets[c];
            const uint cEnd = isOverflow ? overflowCount : jobs.genColorOffsets[c + 1u];
            const uint kStep = isOverflow ? 1u : 128u;
            if (!isOverflow || tid == 0u)
            {
                for (uint k = cBegin + (isOverflow ? 0u : tid); k < cEnd; k += kStep)
                {
                    const uint bodyId = isOverflow ? jobs.genOverflowBodies[k] : jobs.genColorBodies[k];
                    if (iter.bodiesCold[bodyId].pairLane == 0u)
                        continue;
                    if (!avbdGenSolvePrimalBodySpv(jobsPtr, &sharedDesc->iterativeData, bodyId, poses, invH2))
                        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
                }
            }
            pxgStorageGroupBarrier();
        }
        if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        {
            avbdGenReportRejectSpv(jobs, iter, tid);
            return;
        }

        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if ((jobs.work[jid].flags & AVBD_WORK_FS_LOOP) == 0u && !avbdGenRefreshJointSpv(jobsPtr, &sharedDesc->iterativeData, jid, false, dt, invDt))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rFlags = iter.rowsPrimal[r].flags;
            if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
                continue;
            if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
                avbdUpdateDualRowSpv(r, poses, &sharedDesc->iterativeData, dt);
            else if (sw + 1u == sweeps)
                avbdFsSolveSelfContactSpv(iter, r, dt, invDt);
        }
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if ((jobs.work[jid].flags & AVBD_WORK_FS_LOOP) == 0u && !avbdGenUpdateJointDualSpv(jobsPtr, &sharedDesc->iterativeData, jid, invH2))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        {
            avbdGenReportRejectSpv(jobs, iter, tid);
            return;
        }
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuFeatherstoneHarvestLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint a = dtid.x;
    if (a == 0u && uint64_t(iter.artiAnyScaleBoosted) != 0ull)
        *iter.artiAnyScaleBoosted = 0u;
    if (a >= iter.nbActiveArticulations)
        return;

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = artiDesc->mMaxLinksPerArticulation;
    uint8_t* artiBlockPtr = ((uint8_t*)artiDesc->mArticulationBlocks) + blockIdxArti * 7168u;
    uint8_t* artiLinksBase = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + blockIdxArti * maxLinks * 29184u;
    const uint numLinks = avbdSpvLdU32(artiBlockPtr, 3712u + lane * 4u);
    const uint linkBase = iter.artiActiveLinkOffsets[a];
    const uint bodyBase = iter.numRigidBodies + linkBase;
    const float invDt = sharedDesc->invDtF32;
    const float omega = (numLinks > 0u) ? iter.artiProxies[linkBase].treeOmega : 0.75f;

    bool anyApplied = false;
    for (uint l = 0u; l < numLinks; ++l)
    {
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkBase + l];
        if (proxy->hasEffMass == 0u)
        {
            proxy->applied = 0u;
            continue;
        }
        if (proxy->selfContactCount != 0u)
        {
            const uint b = bodyBase + l;
            PxgVec3 zTop = pxgVec3Zero();
            PxgVec3 zBot = pxgVec3Zero();
            for (uint s = iter.bodyOffsets[b]; s < iter.bodyOffsets[b + 1u]; ++s)
            {
                const uint r = iter.bodyRowIndices[s];
                const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
                if ((row.flags & AVBD_GPU_ROW_FS_SELF) == 0u)
                    continue;
                const bool sideA = (b == row.bodyA);
                const float sign = sideA ? -1.0f : 1.0f;
                const AvbdGpuVelStateRW d = iter.velStateRW[r];
                const PxgVec3 fn = row.n * (sign * d.normalImpulse);
                const PxgVec3 ft = (row.t0 * d.tangentImpulse0 + pxgCross(row.n, row.t0) * d.tangentImpulse1) * sign;
                const PxgQuat q = iter.bodiesCold[b].startPose.q;
                const PxgVec3 rn = pxgQuatRotate(q, sideA ? row.normalArmA : row.normalArmB);
                const PxgVec3 rt = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rn : pxgQuatRotate(q, sideA ? row.tangentArmA : row.tangentArmB);
                zTop = zTop + fn + ft;
                zBot = zBot + pxgCross(rn, fn) + pxgCross(rt, ft);
            }
            uint8_t* linkPtr = artiLinksBase + l * 29184u;
            avbdFsAddSpatialImpulseSpv(linkPtr, 11776u, lane, zTop, zBot);
            avbdFsAddSpatialImpulseSpv(linkPtr, 14080u, lane, zTop, zBot);
            anyApplied = true;
        }
        const AvbdGpuLivePose lp = iter.livePoses[bodyBase + l];
        const PxgVec3 dp = lp.p - proxy->fsPos;
        const PxgVec3 dth = avbdGpuQuatLogWorld(proxy->fsRot, lp.q);
        const float dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
        const float coeff = omega * proxy->effScale * invDt;
        float dJ[6];
        for (uint r = 0u; r < 6u; ++r)
        {
            float sum = 0.0f;
            for (uint c = 0u; c < 6u; ++c)
                sum += proxy->movEffMass[avbdSym6Idx(r, c)] * dx[c];
            dJ[r] = sum * coeff;
        }
        const PxgVec3 dJLin = pxgVec3(dJ[0], dJ[1], dJ[2]);
        const PxgVec3 dJAng = pxgVec3(dJ[3], dJ[4], dJ[5]);
        const bool nonZero = avbdIsFiniteV3(dJLin) && avbdIsFiniteV3(dJAng) &&
            (pxgDot(dJLin, dJLin) + pxgDot(dJAng, dJAng) > 1.0e-18f);

        proxy->prevFsPos = proxy->fsPos;
        proxy->prevFsRot = proxy->fsRot;
        proxy->reqDp = dp;
        proxy->reqDth = dth;
        proxy->dJLin = nonZero ? dJLin : pxgVec3Zero();
        proxy->dJAng = nonZero ? dJAng : pxgVec3Zero();
        proxy->applied = nonZero ? 1u : 0u;

        if (nonZero)
        {
            proxy->impLin = proxy->impLin + dJLin;
            proxy->impAng = proxy->impAng + dJAng;
            uint8_t* linkPtr = artiLinksBase + l * 29184u;
            avbdFsAddSpatialImpulseSpv(linkPtr, 11776u, lane, -dJLin, -dJAng);
            avbdFsAddSpatialImpulseSpv(linkPtr, 14080u, lane, -dJLin, -dJAng);
            anyApplied = true;
        }
    }
    if (anyApplied)
        avbdSpvStU8(artiBlockPtr, 7040u + lane, AVBD_ARTI_STATE_HAS_IMPULSES);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuFeatherstoneAdaptLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint a = dtid.x;
    if (a >= iter.nbActiveArticulations)
        return;

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = artiDesc->mMaxLinksPerArticulation;
    uint8_t* artiBlockPtr = ((uint8_t*)artiDesc->mArticulationBlocks) + blockIdxArti * 7168u;
    uint8_t* artiLinksBase = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + blockIdxArti * maxLinks * 29184u;
    const uint numLinks = avbdSpvLdU32(artiBlockPtr, 3712u + lane * 4u);
    const uint linkBase = iter.artiActiveLinkOffsets[a];
    const uint bodyBase = iter.numRigidBodies + linkBase;
    const float dt = sharedDesc->dt;
    const float lenScaleSq = max(iter.lengthScale * iter.lengthScale, 1.0e-4f);

    bool needPullback = false;
    bool anyBoosted = false;
    const float treeOmega = iter.artiProxies[linkBase].treeOmega;
    uint activeCount = 0u;
    uint singleLinkIdx = 0u;
    float singleLinkRatio = -1.0f;
    float singleLinkGeom = 0.0f;
    float treeReqWork = 0.0f;
    float treeActWork = 0.0f;
    float treeReqGeomSq = 0.0f;
    float treeActGeomSq = 0.0f;

    for (uint l = 0u; l < numLinks; ++l)
    {
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkBase + l];
        if (proxy->hasEffMass == 0u || (proxy->applied & 1u) == 0u)
            continue;
        const PxgTransform startPose = iter.bodiesCold[bodyBase + l].startPose;
        PxgVec3 vLin, vAng;
        if (!avbdFsReadLinkVelSpv(artiLinksBase + l * 29184u, lane, vLin, vAng))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        const PxgVec3 newFsPos = startPose.p + vLin * dt;
        const PxgQuat newFsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * startPose.q);
        const PxgVec3 actDp = newFsPos - proxy->prevFsPos;
        const PxgVec3 actDth = avbdGpuQuatLogWorld(proxy->prevFsRot, newFsRot);

        const PxgVec3 dJLin = proxy->dJLin;
        const PxgVec3 dJAng = proxy->dJAng;
        const PxgVec3 reqDp = proxy->reqDp;
        const PxgVec3 reqDth = proxy->reqDth;

        const float reqWork = treeOmega * (pxgDot(dJLin, reqDp) + pxgDot(dJAng, reqDth));
        const float actWork = pxgDot(dJLin, actDp) + pxgDot(dJAng, actDth);
        const float reqGeomSq = pxgDot(reqDp, reqDp) + pxgDot(reqDth, reqDth) * lenScaleSq;
        const float actGeomSq = pxgDot(actDp, actDp) + pxgDot(actDth, actDth) * lenScaleSq;

        const float linkRatio = (reqWork > 1.0e-12f) ? (actWork / reqWork) : -1.0f;
        if (activeCount == 0u)
        {
            singleLinkIdx = l;
            singleLinkRatio = linkRatio;
            singleLinkGeom = (reqGeomSq > 1.0e-12f && actGeomSq > 2.25f * reqGeomSq)
                ? sqrt(actGeomSq / reqGeomSq) : 0.0f;
        }
        proxy->pad1 = asuint(linkRatio);

        ++activeCount;
        treeReqWork += reqWork;
        treeActWork += actWork;
        treeReqGeomSq += reqGeomSq;
        treeActGeomSq += actGeomSq;
    }

    if (activeCount > 1u)
    {
        const float treeRatio = (treeReqWork > 1.0e-12f) ? (treeActWork / treeReqWork) : 0.0f;
        const bool treeGeomOvershoot = (treeReqGeomSq > 1.0e-12f) && (treeActGeomSq > 2.25f * treeReqGeomSq);
        const bool treeOvershoot = (treeReqWork > 1.0e-12f && treeRatio > 1.25f) || treeGeomOvershoot;
        if (treeOvershoot)
        {
            const float geomRatio = treeGeomOvershoot ? sqrt(treeActGeomSq / max(treeReqGeomSq, 1.0e-12f)) : 1.0f;
            const float effectiveRatio = max(treeRatio, geomRatio);
            const float keep = clamp(0.80f / max(effectiveRatio, 1.25f), 0.005f, 0.80f);
            const float beta = 1.0f - keep;
            for (uint l = 0u; l < numLinks; ++l)
            {
                AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkBase + l];
                if (proxy->hasEffMass == 0u || (proxy->applied & 1u) == 0u)
                    continue;
                const PxgVec3 undoLin = -proxy->dJLin * beta;
                const PxgVec3 undoAng = -proxy->dJAng * beta;
                proxy->impLin = proxy->impLin + undoLin;
                proxy->impAng = proxy->impAng + undoAng;
                uint8_t* linkPtr = artiLinksBase + l * 29184u;
                avbdFsAddSpatialImpulseSpv(linkPtr, 11776u, lane, -undoLin, -undoAng);
                avbdFsAddSpatialImpulseSpv(linkPtr, 14080u, lane, -undoLin, -undoAng);
                if (proxy->effScale > 1.0f)
                {
                    proxy->effScale = max(1.0f, proxy->effScale * keep);
                    proxy->applied |= 2u;
                }
            }
            iter.artiProxies[linkBase].treeOmega = clamp(iter.artiProxies[linkBase].treeOmega * keep, 0.02f, 0.75f);
            needPullback = true;
        }
        else
        {
            if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.75f)
                iter.artiProxies[linkBase].treeOmega = min(0.75f, iter.artiProxies[linkBase].treeOmega * 1.10f);
            if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.45f)
            {
                for (uint l = 0u; l < numLinks; ++l)
                {
                    AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkBase + l];
                    if (proxy->hasEffMass == 0u || (proxy->applied & 1u) == 0u)
                        continue;
                    const float linkRatio = asfloat(proxy->pad1);
                    if (linkRatio > 0.0f && linkRatio < 0.45f)
                    {
                        const float denom = max(max(linkRatio, treeRatio), 0.25f);
                        const float boost = clamp(1.0f / denom, 1.0f, 4.0f);
                        const float newScale = min(128.0f, proxy->effScale * boost);
                        if (newScale > proxy->effScale * 1.05f)
                            anyBoosted = true;
                        if (newScale != proxy->effScale)
                        {
                            proxy->effScale = newScale;
                            proxy->applied |= 2u;
                        }
                    }
                }
            }
        }
    }
    else if (activeCount == 1u)
    {
        const uint l = singleLinkIdx;
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkBase + l];
        const bool hasWork = (singleLinkRatio >= -0.5f);
        const bool geomOvershoot = (singleLinkGeom > 0.0f);
        if (hasWork || geomOvershoot)
        {
            const float ratio = hasWork ? singleLinkRatio : 0.0f;
            if (ratio > 1.25f || geomOvershoot)
            {
                const float effectiveRatio = max(ratio, geomOvershoot ? singleLinkGeom : 1.0f);
                const float keep = clamp(0.85f / max(effectiveRatio, 1.25f), 0.02f, 0.80f);
                const float beta = 1.0f - keep;
                const PxgVec3 undoLin = -proxy->dJLin * beta;
                const PxgVec3 undoAng = -proxy->dJAng * beta;
                proxy->impLin = proxy->impLin + undoLin;
                proxy->impAng = proxy->impAng + undoAng;
                uint8_t* linkPtr = artiLinksBase + l * 29184u;
                avbdFsAddSpatialImpulseSpv(linkPtr, 11776u, lane, -undoLin, -undoAng);
                avbdFsAddSpatialImpulseSpv(linkPtr, 14080u, lane, -undoLin, -undoAng);
                needPullback = true;
                const float newScale = max(0.25f, proxy->effScale * keep);
                if (newScale != proxy->effScale)
                {
                    proxy->effScale = newScale;
                    proxy->applied |= 2u;
                }
            }
            else if (ratio > 0.0f && ratio < 0.45f)
            {
                const float denom = max(ratio, 0.25f);
                const float boost = clamp(1.0f / denom, 1.0f, 4.0f);
                const float newScale = min(128.0f, proxy->effScale * boost);
                if (newScale > proxy->effScale * 1.05f)
                    anyBoosted = true;
                if (newScale != proxy->effScale)
                {
                    proxy->effScale = newScale;
                    proxy->applied |= 2u;
                }
            }
        }
    }

    if (needPullback)
        avbdSpvStU8(artiBlockPtr, 7040u + lane, AVBD_ARTI_STATE_HAS_IMPULSES);
    if (anyBoosted && uint64_t(iter.artiAnyScaleBoosted) != 0ull)
        pxgAtomicExch(iter.artiAnyScaleBoosted, 1u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneSyncLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint allowPoseSnap,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint linkSlot = dtid.x;
    if (linkSlot >= iter.totalArtiLinks)
        return;

    AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkSlot];
    if (proxy->hasEffMass == 0u)
        return;

    const uint a = proxy->artiIndex;
    const uint l = proxy->linkIndex;
    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = artiDesc->mMaxLinksPerArticulation;
    uint8_t* linkPtr = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + (blockIdxArti * maxLinks + l) * 29184u;
    const uint b = iter.numRigidBodies + linkSlot;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invDt2 = invDt * invDt;

    AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
    AvbdGpuBodyCold bc = iter.bodiesCold[b];
    if (allowPoseSnap == 2u)
    {
        proxy->effScale = 1.0f;
        proxy->impLin = pxgVec3Zero();
        proxy->impAng = pxgVec3Zero();
    }
    avbdFsRefreshProxyMetricSpv(proxy, bp, bc, invDt2);

    PxgVec3 vLin, vAng;
    if (!avbdFsReadLinkVelSpv(linkPtr, lane, vLin, vAng))
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    bc.velocity = vLin;
    bc.angularVelocity = vAng;

    proxy->fsPos = bc.startPose.p + vLin * dt;
    proxy->fsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * bc.startPose.q);
    bp.target = proxy->fsPos;
    bp.rotationTarget = proxy->fsRot;
    iter.bodiesPrimal[b] = bp;
    iter.bodiesCold[b] = bc;

    proxy->forceBias[0] = proxy->impLin.x * invDt;
    proxy->forceBias[1] = proxy->impLin.y * invDt;
    proxy->forceBias[2] = proxy->impLin.z * invDt;
    proxy->forceBias[3] = proxy->impAng.x * invDt;
    proxy->forceBias[4] = proxy->impAng.y * invDt;
    proxy->forceBias[5] = proxy->impAng.z * invDt;

    if (allowPoseSnap != 0u)
    {
        iter.livePoses[b].p = proxy->fsPos;
        iter.livePoses[b].q = proxy->fsRot;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneCommitLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (jobs.count == 0u && iter.nbActiveArticulations == 0u && jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;

    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = dtid.x;
    const uint effStride = max(128u, pxgGridDimX() * 128u);

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint maxLinks = (uint64_t(artiDesc) != 0ull) ? artiDesc->mMaxLinksPerArticulation : 0u;

    for (uint b = tid; b < iter.totalBodies; b += effStride)
    {
        if (b < iter.numRigidBodies)
        {
            if (iter.livePoses[b].isDynamic != 0u && iter.bodiesCold[b].pairLane != 0u)
                avbdGenCommitCoupledBodyVelocitySpv(iter, b, invDt);
        }
        else
        {
            const uint linkSlot = b - iter.numRigidBodies;
            const AvbdGpuArtiProxy proxy = iter.artiProxies[linkSlot];
            if (proxy.hasEffMass != 0u && uint64_t(artiDesc) != 0ull)
            {
                const uint a = proxy.artiIndex;
                const uint l = proxy.linkIndex;
                uint8_t* linkPtr = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + ((a >> 5u) * maxLinks + l) * 29184u;
                PxgVec3 vLin, vAng;
                if (!avbdFsReadLinkVelSpv(linkPtr, a & 31u, vLin, vAng))
                    pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
                iter.bodiesCold[b].velocity = vLin;
                iter.bodiesCold[b].angularVelocity = vAng;
                AvbdVelocityPair vp;
                vp.linear = vLin;
                vp.angular = vAng;
                iter.velocities[b] = vp;
            }
            else
            {
                const AvbdGpuBodyCold bc = iter.bodiesCold[b];
                AvbdVelocityPair vp;
                vp.linear = bc.velocity;
                vp.angular = bc.angularVelocity;
                iter.velocities[b] = vp;
            }
        }
    }
    for (uint jid = tid; jid < jobs.count; jid += effStride)
        avbdGenCommitJointWritebackSpv(jobs, solverCoreDesc, iter, jid, dt);
}

// Non-cooperative Featherstone step kernels (SPIR-V 1.2)
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepRefloorLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.artiAnyScaleBoosted) == 0ull || (*iter.artiAnyScaleBoosted) == 0u ||
        jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED ||
        iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint numRows = iter.counters->words[0];
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    AvbdGpuLivePose* poses = iter.livePoses;

    for (uint r = tid; r < numRows; r += stride)
    {
        const AvbdGpuRowPrimal rowP = iter.rowsPrimal[r];
        if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const uint bA = rowP.bodyA;
        const uint bB = rowP.bodyB;
        const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
            (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
            iter.artiProxies[bA - iter.numRigidBodies].hasEffMass != 0u);
        const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
            (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
            iter.artiProxies[bB - iter.numRigidBodies].hasEffMass != 0u);
        if (!aArtic && !bArtic)
            continue;

        AvbdGpuDual dual = iter.duals[r];
        const float wN = avbdRowMobilityColdSpv(iter.bodiesCold, poses, rowP, rowP.n, false);
        if (wN > 0.0f && dt > 0.0f)
            avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
        if (dual.force.x < 0.0f)
            avbdConditionRowTangentsSpv(iter.bodiesCold, poses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
        iter.duals[r] = dual;
    }
    if (tid == 0u)
        *iter.artiAnyScaleBoosted = 0u;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepPrimalColorLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdJointProgram* jobs = jobsPtr;
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (jobs->state->mode != AVBD_JOINT_MODE_GENERAL_COLORED ||
        iter->counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (colorIdx >= jobs->state->numGenColors)
        return;

    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint cBegin = jobs->genColorOffsets[colorIdx];
    const uint cEnd = jobs->genColorOffsets[colorIdx + 1u];
    AvbdGpuLivePose* poses = iter->livePoses;

    for (uint k = cBegin + tid; k < cEnd; k += stride)
    {
        const uint bodyId = jobs->genColorBodies[k];
        if (iter->bodiesCold[bodyId].pairLane == 0u)
            continue;
        if (!avbdGenSolvePrimalBodySpv(jobs, iter, bodyId, poses, invH2))
            pxgAtomicOr(&iter->counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepPrimalTailLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint startColor,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdJointProgram* jobs = jobsPtr;
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (jobs->state->mode != AVBD_JOINT_MODE_GENERAL_COLORED ||
        iter->counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint numColors = jobs->state->numGenColors;
    const uint overflowCount = jobs->state->genOverflowCount;
    if (startColor >= numColors && overflowCount == 0u)
        return;

    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;
    AvbdGpuLivePose* poses = iter->livePoses;

    for (uint c = startColor; c < numColors; ++c)
    {
        const uint cBegin = jobs->genColorOffsets[c];
        const uint cEnd = jobs->genColorOffsets[c + 1u];
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
        {
            const uint bodyId = jobs->genColorBodies[k];
            if (iter->bodiesCold[bodyId].pairLane == 0u)
                continue;
            if (!avbdGenSolvePrimalBodySpv(jobs, iter, bodyId, poses, invH2))
                pxgAtomicOr(&iter->counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();
    }
    if (overflowCount > 0u && tid == 0u)
    {
        for (uint k = 0u; k < overflowCount; ++k)
        {
            const uint bodyId = jobs->genOverflowBodies[k];
            if (iter->bodiesCold[bodyId].pairLane == 0u)
                continue;
            if (!avbdGenSolvePrimalBodySpv(jobs, iter, bodyId, poses, invH2))
                pxgAtomicOr(&iter->counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepRefreshLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdJointProgram* jobs = jobsPtr;
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (jobs->state->mode != AVBD_JOINT_MODE_GENERAL_COLORED ||
        iter->counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint jCount = jobs->count;
    for (uint jid = tid; jid < jCount; jid += stride)
    {
        if ((jobs->work[jid].flags & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenRefreshJointSpv(jobs, iter, jid, false, dt, invDt))
            pxgAtomicOr(&iter->counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepDualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint isLastSweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdJointProgram* jobs = jobsPtr;
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (jobs->state->mode != AVBD_JOINT_MODE_GENERAL_COLORED ||
        iter->counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint numRows = iter->counters->words[0];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    AvbdGpuLivePose* poses = iter->livePoses;

    for (uint r = tid; r < numRows; r += stride)
    {
        const uint rFlags = iter->rowsPrimal[r].flags;
        if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            continue;
        if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
            avbdUpdateDualRowSpv(r, poses, iter, dt);
        else if (isLastSweep != 0u)
            avbdFsSolveSelfContactSpv(*iter, r, dt, invDt);
    }
    const uint jCount = jobs->count;
    for (uint jid = tid; jid < jCount; jid += stride)
    {
        if ((jobs->work[jid].flags & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenUpdateJointDualSpv(jobs, iter, jid, invH2))
            pxgAtomicOr(&iter->counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

void avbdFsRunStaticArtiLineSearchSpv(
    uint b, AvbdGpuArtiProxy* proxy, PxgVec3 targetP, PxgQuat targetQ,
    uint cBegin, uint cEnd, PxgTransform pose, PxgVec3 dp, PxgVec3 dth,
    PxgVec3 gradLin, PxgVec3 gradAng, float initialEnergy,
    AvbdGpuLivePose* poses, AvbdIterativeSolveData iter)
{
    float fraction = 1.0f;
    for (uint search = 0u; search < 4u; ++search)
    {
        PxgTransform cand = pose;
        avbdEmbedApplyDelta(cand, dp * fraction, dth * fraction);
        if (avbdTransformIsFinite(cand))
        {
            const PxgVec3 accDp = cand.p - pose.p;
            const PxgVec3 accDth = avbdEmbedAcceptedRotDisp(pose.q, cand.q);
            const float slope = pxgDot(gradLin, accDp) + pxgDot(gradAng, accDth);
            const PxgVec3 dpC = cand.p - targetP;
            const PxgVec3 dthC = avbdGpuQuatLogWorld(targetQ, cand.q);
            const float xc[6] = { dpC.x, dpC.y, dpC.z, dthC.x, dthC.y, dthC.z };
            float trialEnergy = 0.0f;
            for (uint rr = 0u; rr < 6u; ++rr)
            {
                float rs = 0.0f;
                for (uint cc = 0u; cc < 6u; ++cc)
                    rs += proxy->effMassInvH2[avbdSym6Idx(rr, cc)] * xc[cc];
                trialEnergy += 0.5f * xc[rr] * rs + xc[rr] * proxy->forceBias[rr];
            }
            for (uint slot = cBegin; slot < cEnd; ++slot)
            {
                const uint rowIdx = iter.bodyRowIndices[slot];
                const AvbdGpuRowPrimal row = iter.rowsPrimal[rowIdx];
                const AvbdGpuDual dual = iter.duals[rowIdx];
                const bool side = (row.bodyB == b);
                const PxgVec3 p0 = (!side)
                    ? (((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? cand.p : (cand.p + pxgQuatRotate(cand.q, row.normalArmA)))
                    : row.normalArmA;
                const PxgVec3 p1 = side
                    ? (((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? cand.p : (cand.p + pxgQuatRotate(cand.q, row.normalArmB)))
                    : row.normalArmB;
                const float cx = pxgDot(row.n, p0 - p1) + row.normalBias;
                trialEnergy += avbdEmbedBoundedRowEnergy(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
            }
            if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
            {
                poses[b].p = cand.p;
                poses[b].q = cand.q;
                return;
            }
        }
        fraction *= 0.5f;
    }
}

bool avbdFsSolveStaticArtiContactPrimalSpv(
    uint b, AvbdGpuArtiProxy* proxy, PxgVec3 targetP, PxgQuat targetQ, bool poseAtTarget,
    uint cBegin, uint cEnd, AvbdGpuLivePose* poses, AvbdIterativeSolveData iter)
{
    PxgTransform pose;
    if (poseAtTarget)
    {
        pose.p = targetP;
        pose.q = targetQ;
    }
    else
    {
        const AvbdGpuLivePose lp = poses[b];
        pose.p = lp.p;
        pose.q = lp.q;
    }

    float h[21];
    float rhs[6];
    float initialEnergy = 0.0f;
    if (poseAtTarget)
    {
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            for (uint cc = rr; cc < 6u; ++cc)
                h[avbdSymIdx(rr, cc)] = proxy->effMassInvH2[avbdSym6Idx(rr, cc)];
            rhs[rr] = -proxy->forceBias[rr];
        }
    }
    else
    {
        const PxgVec3 dp0 = pose.p - targetP;
        const PxgVec3 dth0 = avbdGpuQuatLogWorld(targetQ, pose.q);
        const float x0[6] = { dp0.x, dp0.y, dp0.z, dth0.x, dth0.y, dth0.z };
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            float rowSum = 0.0f;
            for (uint cc = 0u; cc < 6u; ++cc)
            {
                const float mrc = proxy->effMassInvH2[avbdSym6Idx(rr, cc)];
                rowSum += mrc * x0[cc];
                if (cc >= rr)
                    h[avbdSymIdx(rr, cc)] = mrc;
            }
            rhs[rr] = -(proxy->forceBias[rr] + rowSum);
            initialEnergy += 0.5f * x0[rr] * rowSum + x0[rr] * proxy->forceBias[rr];
        }
    }

    bool scalarObjective = true;
    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = iter.bodyRowIndices[slot];
        const AvbdGpuRowPrimal row = iter.rowsPrimal[rowIdx];
        const AvbdGpuDual dual = iter.duals[rowIdx];
        const bool side = (row.bodyB == b);
        const uint other = side ? row.bodyA : row.bodyB;
        const bool zeroNArms = (row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
        const bool sameArms = (row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u;
        const bool hasFriction = (row.friction > 0.0f);
        const PxgVec3 t1 = hasFriction ? pxgCross(row.n, row.t0) : pxgVec3Zero();

        AvbdGpuLivePose otherPose;
        otherPose.p = pxgVec3Zero(); otherPose.isDynamic = 0u; otherPose.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        const bool hasOther = (other != PXG_MAX_U32);
        if (hasOther)
            otherPose = poses[other];

        PxgVec3 normalArm = pxgVec3Zero();
        PxgVec3 myNormalPt = pose.p;
        PxgVec3 otherNormalPt;
        if (zeroNArms)
        {
            otherNormalPt = (hasOther && other != 0u) ? otherPose.p : (side ? row.normalArmA : row.normalArmB);
        }
        else
        {
            normalArm = pxgQuatRotate(pose.q, side ? row.normalArmB : row.normalArmA);
            myNormalPt = pose.p + normalArm;
            const PxgVec3 otherLocalNArm = side ? row.normalArmA : row.normalArmB;
            otherNormalPt = hasOther ? (otherPose.p + pxgQuatRotate(otherPose.q, otherLocalNArm)) : otherLocalNArm;
        }

        const PxgVec3 nDiff = side ? (otherNormalPt - myNormalPt) : (myNormalPt - otherNormalPt);
        PxgVec3 tangentArm = normalArm;
        PxgVec3 coord = pxgVec3(pxgDot(row.n, nDiff) + row.normalBias, 0.0f, 0.0f);
        if (hasFriction)
        {
            scalarObjective = false;
            if (sameArms)
            {
                coord.y = pxgDot(row.t0, nDiff) + row.tangentBias0;
                coord.z = pxgDot(t1, nDiff) + row.tangentBias1;
            }
            else
            {
                tangentArm = pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
                const PxgVec3 myTPt = pose.p + tangentArm;
                const PxgVec3 otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
                const PxgVec3 otherTPt = hasOther ? (otherPose.p + pxgQuatRotate(otherPose.q, otherLocalTArm)) : otherLocalTArm;
                const PxgVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
                coord.y = pxgDot(row.t0, tDiff) + row.tangentBias0;
                coord.z = pxgDot(t1, tDiff) + row.tangentBias1;
            }
        }
        else if (scalarObjective)
        {
            initialEnergy += avbdEmbedBoundedRowEnergy(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
        }

        bool stick = false;
        const PxgVec3 f = avbdRowForceSpv(row, dual, coord, stick);
        const PxgVec3 vn = side ? -row.n : row.n;
        if (!(f.x < 0.0f))
        {
            if (zeroNArms)
                avbdAccumPrimalRow3Spv(h, rhs, vn, dual.penalty.x, 0.0f);
            else
                avbdAccumPrimalRow6Spv(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
            continue;
        }
        if (zeroNArms)
            avbdAccumPrimalRow3Spv(h, rhs, vn, dual.penalty.x, f.x);
        else
            avbdAccumPrimalRow6Spv(h, rhs, vn, normalArm, dual.penalty.x, f.x);

        if (hasFriction)
        {
            const PxgVec3 vt0 = side ? -row.t0 : row.t0;
            const PxgVec3 vt1 = side ? -t1 : t1;
            avbdAccumPrimalRow6Spv(h, rhs, vt0, tangentArm, dual.penalty.y, f.y);
            avbdAccumPrimalRow6Spv(h, rhs, vt1, tangentArm, dual.penalty.z, f.z);
        }
    }

    const PxgVec3 gradLin = pxgVec3(-rhs[0], -rhs[1], -rhs[2]);
    const PxgVec3 gradAng = pxgVec3(-rhs[3], -rhs[4], -rhs[5]);
    float x[6];
    if (!avbdEmbedLdlt6(h, rhs, 0u, x))
        return false;

    PxgVec3 dp = pxgVec3(x[0], x[1], x[2]);
    PxgVec3 dth = pxgVec3(x[3], x[4], x[5]);
    const float angMag = sqrt(pxgDot(dth, dth));
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
    {
        const float sc = AVBD_EMBED_MAX_ROT_STEP / angMag;
        dp = dp * sc;
        dth = dth * sc;
    }

    if (scalarObjective)
    {
        avbdFsRunStaticArtiLineSearchSpv(b, proxy, targetP, targetQ, cBegin, cEnd, pose, dp, dth, gradLin, gradAng, initialEnergy, poses, iter);
        return true;
    }

    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    poses[b].p = pose.p;
    poses[b].q = pose.q;
    return true;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStaticStepHarvestLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint doSyncFirst,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;

    const uint linkSlot = dtid.x;
    if (linkSlot == 0u && uint64_t(iter.artiAnyScaleBoosted) != 0ull)
        *iter.artiAnyScaleBoosted = 0u;
    if (linkSlot >= iter.totalArtiLinks)
        return;

    const uint b = iter.numRigidBodies + linkSlot;
    const uint cBegin = iter.bodyOffsets[b];
    const uint cEnd = iter.bodyOffsets[b + 1u];
    AvbdGpuArtiProxy* proxy = &iter.artiProxies[linkSlot];

    if (doSyncFirst == 0u && cBegin < cEnd)
    {
        for (uint s = cBegin; s < cEnd; ++s)
            iter.rowsPrimal[iter.bodyRowIndices[s]].flags |= AVBD_GPU_ROW_COUPLED_JOINT;
    }

    if (cBegin == cEnd || proxy->hasEffMass == 0u)
    {
        proxy->applied = 0u;
        return;
    }

    const uint a = proxy->artiIndex;
    const uint l = proxy->linkIndex;
    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = artiDesc->mMaxLinksPerArticulation;
    uint8_t* artiBlockPtr = ((uint8_t*)artiDesc->mArticulationBlocks) + blockIdxArti * 7168u;
    uint8_t* linkPtr = ((uint8_t*)artiDesc->mArticulationLinkBlocks) + (blockIdxArti * maxLinks + l) * 29184u;
    const uint linkBase = iter.artiActiveLinkOffsets[a];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const float omega = iter.artiProxies[linkBase].treeOmega;
    AvbdGpuLivePose* poses = iter.livePoses;

    PxgVec3 targetP;
    PxgQuat targetQ;
    if (doSyncFirst != 0u)
    {
        const bool scaleChanged = (proxy->applied & 2u) != 0u;
        AvbdGpuBodyCold bc = iter.bodiesCold[b];
        PxgVec3 vLin, vAng;
        if (!avbdFsReadLinkVelSpv(linkPtr, lane, vLin, vAng))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        bc.velocity = vLin;
        bc.angularVelocity = vAng;

        targetP = bc.startPose.p + vLin * dt;
        targetQ = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * bc.startPose.q);
        proxy->fsPos = targetP;
        proxy->fsRot = targetQ;

        if (scaleChanged)
        {
            AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
            avbdFsRefreshProxyMetricSpv(proxy, bp, bc, invH2);
            bp.target = targetP;
            bp.rotationTarget = targetQ;
            iter.bodiesPrimal[b] = bp;
        }
        else
        {
            iter.bodiesPrimal[b].target = targetP;
            iter.bodiesPrimal[b].rotationTarget = targetQ;
        }
        iter.bodiesCold[b] = bc;

        proxy->forceBias[0] = proxy->impLin.x * invDt;
        proxy->forceBias[1] = proxy->impLin.y * invDt;
        proxy->forceBias[2] = proxy->impLin.z * invDt;
        proxy->forceBias[3] = proxy->impAng.x * invDt;
        proxy->forceBias[4] = proxy->impAng.y * invDt;
        proxy->forceBias[5] = proxy->impAng.z * invDt;

        poses[b].p = targetP;
        poses[b].q = targetQ;

        if (scaleChanged)
        {
            for (uint s = cBegin; s < cEnd; ++s)
            {
                const uint r = iter.bodyRowIndices[s];
                const AvbdGpuRowPrimal rowP = iter.rowsPrimal[r];
                AvbdGpuDual dual = iter.duals[r];
                const float wN = avbdRowMobilityColdSpv(iter.bodiesCold, poses, rowP, rowP.n, false);
                if (wN > 0.0f && dt > 0.0f)
                    avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
                if (dual.force.x < 0.0f)
                    avbdConditionRowTangentsSpv(iter.bodiesCold, poses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
                iter.duals[r] = dual;
            }
        }
    }
    else
    {
        targetP = proxy->fsPos;
        targetQ = proxy->fsRot;
    }

    if (!avbdFsSolveStaticArtiContactPrimalSpv(b, proxy, targetP, targetQ, doSyncFirst != 0u, cBegin, cEnd, poses, iter))
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        return;
    }
    for (uint s = cBegin; s < cEnd; ++s)
        avbdUpdateDualRowSpv(iter.bodyRowIndices[s], poses, &sharedDesc->iterativeData, dt);

    const AvbdGpuLivePose lp = poses[b];
    const PxgVec3 dp = lp.p - proxy->fsPos;
    const PxgVec3 dth = avbdGpuQuatLogWorld(proxy->fsRot, lp.q);
    const float dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
    const float coeff = omega * proxy->effScale * invDt;
    float dJ[6];
    for (uint r = 0u; r < 6u; ++r)
    {
        float sum = 0.0f;
        for (uint c = 0u; c < 6u; ++c)
            sum += proxy->movEffMass[avbdSym6Idx(r, c)] * dx[c];
        dJ[r] = sum * coeff;
    }

    const PxgVec3 dJLin = pxgVec3(dJ[0], dJ[1], dJ[2]);
    const PxgVec3 dJAng = pxgVec3(dJ[3], dJ[4], dJ[5]);
    const bool nonZero = avbdIsFiniteV3(dJLin) && avbdIsFiniteV3(dJAng) &&
        (pxgDot(dJLin, dJLin) + pxgDot(dJAng, dJAng) > 1.0e-18f);

    proxy->prevFsPos = proxy->fsPos;
    proxy->prevFsRot = proxy->fsRot;
    proxy->reqDp = dp;
    proxy->reqDth = dth;
    proxy->dJLin = nonZero ? dJLin : pxgVec3Zero();
    proxy->dJAng = nonZero ? dJAng : pxgVec3Zero();
    proxy->applied = nonZero ? 1u : 0u;

    if (nonZero)
    {
        proxy->impLin = proxy->impLin + dJLin;
        proxy->impAng = proxy->impAng + dJAng;
        avbdFsAddSpatialImpulseSpv(linkPtr, 11776u, lane, -dJLin, -dJAng);
        avbdFsAddSpatialImpulseSpv(linkPtr, 14080u, lane, -dJLin, -dJAng);
        uint* dirtyWords = (uint*)(artiBlockPtr + 7040u);
        pxgAtomicOr(&dirtyWords[lane >> 2u], AVBD_ARTI_STATE_HAS_IMPULSES << ((lane & 3u) * 8u));
    }
}

void avbdFsSelfLoopsSpv(
    AvbdIterativeSolveData iter, AvbdJointProgram jobs, float invDt, uint tid, bool prepare)
{
    avbdFsSelfLoopsRangeSpv(iter, jobs, invDt, tid, prepare, 0u, iter.nbActiveArticulations);
}

// ===========================================================================
// Multi-Workgroup Featherstone Init & Step Helpers (SPIR-V 1.2)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsInitPrepLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint gIdx = gid.x * 128u + gtid.x;
    const uint numRows = iter.counters->words[0];
    if (jobs.artiExtJointCount != 0u && numRows > 0u)
    {
        for (uint r = gIdx; r < numRows; r += totalThreads)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
            const uint bA = row.bodyA;
            const uint bB = row.bodyB;
            if ((row.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u &&
                bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
                bA < iter.totalBodies && bB < iter.totalBodies)
            {
                const uint a = iter.artiLinkOwner[bA - iter.numRigidBodies] >> 16u;
                if (a == (iter.artiLinkOwner[bB - iter.numRigidBodies] >> 16u) &&
                    jobs.bodyGroupId[iter.numRigidBodies + iter.artiActiveLinkOffsets[a]] != PXG_MAX_U32)
                    avbdFsPrepareSelfContactSpv(iter, r);
            }
        }
    }
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if ((jobs.work[jid].flags & AVBD_WORK_FS_LOOP) == 0u && !avbdGenRefreshJointSpv(jobsPtr, &sharedDesc->iterativeData, jid, true, dt, invDt))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsSelfLoopsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint isPrepare,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint startArti = gid.x * 4u;
    const uint endArti = min(iter.nbActiveArticulations, startArti + 4u);
    avbdFsSelfLoopsRangeSpv(iter, jobs, sharedDesc->invDtF32, gtid.x, isPrepare != 0u, startArti, endArti);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsScaleBoostLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (uint64_t(iter.artiAnyScaleBoosted) == 0ull || (*iter.artiAnyScaleBoosted) == 0u)
        return;
    const uint numRows = iter.counters->words[0];
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const AvbdGpuRowPrimal rowP = iter.rowsPrimal[r];
    if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
        return;
    const uint bA = rowP.bodyA;
    const uint bB = rowP.bodyB;
    const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
        (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
        iter.artiProxies[bA - iter.numRigidBodies].hasEffMass != 0u);
    const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
        (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
        iter.artiProxies[bB - iter.numRigidBodies].hasEffMass != 0u);
    if (!aArtic && !bArtic)
        return;
    AvbdGpuDual dual = iter.duals[r];
    const float dt = sharedDesc->dt;
    const float wN = avbdRowMobilityColdSpv(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
    if (wN > 0.0f && dt > 0.0f)
        avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
    if (dual.force.x < 0.0f)
        avbdConditionRowTangentsSpv(iter.bodiesCold, iter.livePoses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
    iter.duals[r] = dual;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsUpdateDualsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint isLastSweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
    {
        if (gIdx == 0u)
            avbdGenReportRejectThread0Spv(jobs, iter);
        return;
    }
    if (gIdx == 0u && uint64_t(iter.artiAnyScaleBoosted) != 0ull)
        *iter.artiAnyScaleBoosted = 0u;
    const uint numRows = iter.counters->words[0];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    for (uint r = gIdx; r < numRows; r += totalThreads)
    {
        const uint rFlags = iter.rowsPrimal[r].flags;
        if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            continue;
        if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
            avbdUpdateDualRowSpv(r, iter.livePoses, &sharedDesc->iterativeData, dt);
        else if (isLastSweep != 0u)
            avbdFsSolveSelfContactSpv(iter, r, dt, invDt);
    }
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if ((jobs.work[jid].flags & AVBD_WORK_FS_LOOP) == 0u && !avbdGenUpdateJointDualSpv(jobsPtr, &sharedDesc->iterativeData, jid, invH2))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// ===========================================================================

void avbdFsReadSpatialVecWgsl(uint baseAddr, uint byteOff, uint lane, out PxgVec3 topV, out PxgVec3 botV)
{
    const float4 top = pxgArenaLdFloat4(baseAddr + byteOff + lane * 16u);
    const float by = pxgArenaF(baseAddr + byteOff + 512u + lane * 8u);
    const float bz = pxgArenaF(baseAddr + byteOff + 512u + lane * 8u + 4u);
    topV = pxgVec3(top.x, top.y, top.z);
    botV = pxgVec3(top.w, by, bz);
}

void avbdFsReadLinkVelWgsl(uint linkBlockBase, uint lane, out PxgVec3 linVel, out PxgVec3 angVel, uint counters)
{
    avbdFsReadSpatialVecWgsl(linkBlockBase, 9472u, lane, angVel, linVel);
    if (!avbdIsFiniteV3(linVel) || !avbdIsFiniteV3(angVel))
    {
        pxgArenaSetU(counters + 60u, pxgArenaU(counters + 60u) | AVBD_FAULT_NUMERICAL);
        linVel = pxgVec3Zero();
        angVel = pxgVec3Zero();
    }
}

float avbdFsPointMobilityWgsl(uint pBase, PxgVec3 dir, PxgVec3 arm)
{
    if (pxgArenaU(pBase + 380u) == 0u)
        return 0.0f;
    const PxgVec3 t = pxgCross(arm, dir);
    const float j[6] = { dir.x, dir.y, dir.z, t.x, t.y, t.z };
    float w = 0.0f;
    for (uint i = 0u; i < 6u; ++i)
    {
        float v = 0.0f;
        for (uint k = 0u; k < 6u; ++k)
            v += pxgArenaF(pBase + avbdSym6Idx(i, k) * 4u) * j[k];
        w += j[i] * v;
    }
    return max(0.0f, w);
}

void avbdFsPrepareSelfContactWgsl(AvbdFullIterWgsl iter, uint r)
{
    const uint rBase = iter.rowsPrimal + r * 128u;
    const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(rBase);
    pxgArenaSetU(rBase + 72u, row.flags | AVBD_GPU_ROW_FS_SELF);
    const uint pABase = iter.artiProxies + (row.bodyA - iter.numRigidBodies) * 544u;
    const uint pBBase = iter.artiProxies + (row.bodyB - iter.numRigidBodies) * 544u;
    pxgArenaAtomicAddU(pABase + 540u, 1u);
    pxgArenaAtomicAddU(pBBase + 540u, 1u);
    const uint dBase = iter.duals + r * 32u;
    const float c0 = pxgArenaF(iter.rowsCold + r * 80u + 28u);
    const float fx = pxgArenaF(dBase + 0u);
    pxgArenaSetF(dBase + 28u, (c0 <= 0.0f) ? -fx : 0.0f);
    pxgArenaStVec3(dBase + 0u, pxgVec3Zero());
    pxgArenaSetU(dBase + 12u, 0u);
    const PxgQuat qA = pxgArenaLdQuat(iter.bodiesCold + row.bodyA * 112u);
    const PxgQuat qB = pxgArenaLdQuat(iter.bodiesCold + row.bodyB * 112u);
    const PxgVec3 axes[3] = { row.n, row.t0, pxgCross(row.n, row.t0) };
    float sm[3];
    for (uint i = 0u; i < 3u; ++i)
    {
        const bool tangent = (i != 0u) && ((row.flags & AVBD_GPU_ROW_SAME_ARMS) == 0u);
        const PxgVec3 a = pxgQuatRotate(qA, tangent ? row.tangentArmA : row.normalArmA);
        const PxgVec3 b = pxgQuatRotate(qB, tangent ? row.tangentArmB : row.normalArmB);
        const float w = avbdFsPointMobilityWgsl(pABase, axes[i], a) + avbdFsPointMobilityWgsl(pBBase, axes[i], b);
        sm[i] = (w > 1.0e-7f) ? (1.0f / w) : 0.0f;
    }
    pxgArenaStVec3(rBase + 112u, pxgVec3(sm[0], sm[1], sm[2]));
}

void avbdFsSolveSelfContactWgsl(AvbdFullIterWgsl iter, uint r, float dt, float invDt)
{
    const uint rBase = iter.rowsPrimal + r * 128u;
    const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(rBase);
    const PxgVec3 fsSelfMass = pxgArenaLdVec3(rBase + 112u);
    const uint a = pxgArenaU(iter.artiLinkOwner + (row.bodyA - iter.numRigidBodies) * 4u) >> 16u;
    const uint root = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
    const uint artiDesc = iter.artiCoreDesc;
    const uint maxLinks = pxgArenaU(artiDesc + 248u);
    const uint slot = a & 31u;
    const uint linksBase = pxgArenaU(artiDesc + 136u) + (a >> 5u) * maxLinks * 29184u;
    PxgVec3 vATop, vABot, vBTop, vBBot;
    avbdFsReadSpatialVecWgsl(linksBase + (row.bodyA - root) * 29184u, 9472u, slot, vATop, vABot);
    avbdFsReadSpatialVecWgsl(linksBase + (row.bodyB - root) * 29184u, 9472u, slot, vBTop, vBBot);
    const PxgQuat qA = pxgArenaLdQuat(iter.bodiesCold + row.bodyA * 112u);
    const PxgQuat qB = pxgArenaLdQuat(iter.bodiesCold + row.bodyB * 112u);
    const PxgVec3 dv = vABot - vBBot;
    const PxgVec3 vn = dv + pxgCross(vATop, pxgQuatRotate(qA, row.normalArmA)) - pxgCross(vBTop, pxgQuatRotate(qB, row.normalArmB));
    const PxgVec3 vt = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? vn :
        (dv + pxgCross(vATop, pxgQuatRotate(qA, row.tangentArmA)) - pxgCross(vBTop, pxgQuatRotate(qB, row.tangentArmB)));
    const float gap = pxgArenaF(iter.rowsCold + r * 80u + 28u);
    const float target = -(gap < 0.0f ? 0.5f : 1.0f) * gap * invDt;
    const uint dBase = iter.duals + r * 32u;
    const PxgVec3 old = -pxgArenaLdVec3(dBase + 0u) * dt;
    const float dualPad = pxgArenaF(dBase + 28u);
    const PxgVec3 residual = pxgVec3(target - pxgDot(row.n, vn), -pxgDot(row.t0, vt), -pxgDot(pxgCross(row.n, row.t0), vt));
    const uint degA = pxgArenaU(iter.artiProxies + (row.bodyA - iter.numRigidBodies) * 544u + 540u);
    const uint degB = pxgArenaU(iter.artiProxies + (row.bodyB - iter.numRigidBodies) * 544u + 540u);
    const float relaxation = min(0.12f, 1.7f / float(max(1u, max(degA, degB))));
    PxgVec3 next = old + pxgVec3(fsSelfMass.x * residual.x, fsSelfMass.y * residual.y, fsSelfMass.z * residual.z) * relaxation;
    if (!avbdIsFiniteV3(next))
    {
        avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        return;
    }
    next.x += 0.65f * dualPad * dt;
    pxgArenaSetF(dBase + 28u, 0.0f);
    next.x = clamp(next.x, 0.0f, -row.minForce * dt);
    const float limit = row.friction * next.x;
    const float mag = sqrt(next.y * next.y + next.z * next.z);
    if (mag > limit)
    {
        next.y *= limit / mag;
        next.z *= limit / mag;
    }
    const PxgVec3 d = next - old;
    pxgArenaStVec3(dBase + 0u, -next * invDt);
    const uint stBase = iter.velStateRW + r * 16u;
    pxgArenaSetF(stBase + 0u, d.x);
    pxgArenaSetF(stBase + 4u, d.y);
    pxgArenaSetF(stBase + 8u, d.z);
    pxgArenaSetU(stBase + 12u, 0u);
}

void avbdFsPrepareLoopResponseWgsl(
    AvbdFullIterWgsl iter, AvbdProgramWgsl jobs,
    uint a, uint jid, uint n, bool active, uint tid)
{
    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint wBase = warp * 32u;
    const uint axis = lane % 3u;
    const uint artiDesc = iter.artiCoreDesc;

    uint slot = 0u;
    uint root = 0u;
    uint numLinks = 0u;
    bool fixBase = true;
    uint blockBase = 0u;
    uint linksBase = 0u;
    uint dofsBase = 0u;
    PxgVec3 zATop = pxgVec3Zero(), zABot = pxgVec3Zero();
    PxgVec3 zBTop = pxgVec3Zero(), zBBot = pxgVec3Zero();
    uint lA = 0u, lB = 0u;

    if (active)
    {
        slot = a & 31u;
        root = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
        const uint maxLinks = pxgArenaU(artiDesc + 248u);
        const uint maxDofs = pxgArenaU(artiDesc + 252u);
        blockBase = pxgArenaU(artiDesc + 128u) + (a >> 5u) * 7168u;
        linksBase = pxgArenaU(artiDesc + 136u) + (a >> 5u) * maxLinks * 29184u;
        dofsBase = pxgArenaU(artiDesc + 184u) + (a >> 5u) * maxDofs * 12160u;
        numLinks = pxgArenaU(blockBase + 3712u + slot * 4u);
        fixBase = (pxgArenaU(blockBase + 3584u + slot * 4u) & AVBD_ARTI_FLAG_FIX_BASE) != 0u;

        if (lane < n)
        {
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(jobs.work + jid * 328u);
            const uint jBase = pxgArenaU(jobs.pre + 232u) + w.slot * 448u;
            const PxgVec3 c2b0p = pxgArenaLdVec3(jBase + 32u);
            const PxgVec3 c2b1p = pxgArenaLdVec3(jBase + 64u);
            const PxgTransform pA = pxgArenaLdTransform(iter.bodiesCold + w.solver0 * 112u);
            const PxgTransform pB = pxgArenaLdTransform(iter.bodiesCold + w.solver1 * 112u);
            const PxgVec3 rA = pxgQuatRotate(pA.q, c2b0p);
            const PxgVec3 rB = pxgQuatRotate(pB.q, c2b1p);
            const PxgVec3 dir = pxgVec3(axis == 0u ? 1.0f : 0.0f, axis == 1u ? 1.0f : 0.0f, axis == 2u ? 1.0f : 0.0f);
            const PxgVec3 angA = pxgCross(rA, dir);
            const PxgVec3 angB = pxgCross(dir, rB);

            const uint jrBase = jobs.genRows + jid * 1240u;
            pxgArenaStVec3(jrBase + 0u + axis * 12u, dir);
            pxgArenaStVec3(jrBase + 288u + axis * 12u, -dir);
            pxgArenaStVec3(jrBase + 144u + axis * 12u, angA);
            pxgArenaStVec3(jrBase + 432u + axis * 12u, angB);
            pxgArenaSetF(jrBase + 576u + axis * 4u, avbdVec3Comp((pA.p - pB.p) + (rA - rB), axis));
            pxgArenaSetF(jrBase + 672u + axis * 4u, 0.0f);
            pxgArenaSetF(jrBase + 720u + axis * 4u, 0.0f);
            if (axis == 0u)
            {
                const uint rf = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE;
                pxgArenaSetU(jrBase + 1216u, rf | (rf << 8u) | (rf << 16u));
                pxgArenaSetU(jrBase + 1180u, 3u);
                pxgArenaSetU(jrBase + 1196u, 0u);
                pxgArenaStVec3(jrBase + 1168u, rA);
                pxgArenaStVec3(jrBase + 1184u, c2b0p);
                pxgArenaStVec3(jrBase + 1200u, c2b1p);
            }
            zATop = dir; zABot = angA;
            zBTop = -dir; zBBot = angB;
            lA = w.solver0 - root;
            lB = w.solver1 - root;
        }
    }

    float row[AVBD_FS_LOOP_WIDTH];
    for (uint i = 0u; i < AVBD_FS_LOOP_WIDTH; ++i)
        row[i] = 0.0f;

    gAvbdFsLoopShU[tid] = numLinks;
    pxgStorageGroupBarrier();
    const uint maxLinksU = pxgWgUniform(max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96])));
    pxgStorageGroupBarrier();

    if (maxLinksU > 1u)
    {
        for (uint l = maxLinksU - 1u; l > 0u; --l)
        {
            const bool onA = active && (lane < n) && (l == lA);
            const bool onB = active && (lane < n) && (l == lB);
            gAvbdFsLoopShU[tid] = (onA || onB) ? 1u : 0u;
            pxgStorageGroupBarrier();

            bool warpActive = false;
            for (uint i = 0u; i < 32u; ++i)
                if (gAvbdFsLoopShU[wBase + i] != 0u) warpActive = true;

            uint count = 0u;
            float qv[3] = { 0.0f, 0.0f, 0.0f };
            float dqArr[3] = { 0.0f, 0.0f, 0.0f };
            if (active && warpActive && l < numLinks)
            {
                const uint linkAddr = linksBase + l * 29184u;
                PxgVec3 zTop = onA ? zATop : pxgVec3Zero();
                PxgVec3 zBot = onA ? zABot : pxgVec3Zero();
                if (onB) { zTop = zTop + zBTop; zBot = zBot + zBBot; }
                const uint jointOff = pxgArenaU(linkAddr + 28544u + slot * 4u);
                count = pxgArenaLdU8(linkAddr + 28800u + slot);
                for (uint k = 0u; k < count; ++k)
                {
                    const uint dofAddr = dofsBase + (jointOff + k) * 12160u;
                    PxgVec3 mmTop, mmBot;
                    avbdFsReadSpatialVecWgsl(dofAddr, 1152u, slot, mmTop, mmBot);
                    qv[k] = pxgDot(mmBot, zTop) + pxgDot(mmTop, zBot);
                }
                for (uint k = 0u; k < count; ++k)
                {
                    const uint dofAddr = dofsBase + (jointOff + k) * 12160u;
                    float dq = pxgArenaF(dofAddr + 4224u + slot * 4u) * qv[0];
                    if (count > 1u) dq += pxgArenaF(dofAddr + 4352u + slot * 4u) * qv[1];
                    if (count > 2u) dq += pxgArenaF(dofAddr + 4480u + slot * 4u) * qv[2];
                    dqArr[k] = dq;
                    PxgVec3 idwTop, idwBot;
                    avbdFsReadSpatialVecWgsl(dofAddr, 2688u, slot, idwTop, idwBot);
                    zTop = zTop + idwTop * (-qv[k]);
                    zBot = zBot + idwBot * (-qv[k]);
                }
                const PxgVec3 rw = pxgVec3(
                    pxgArenaF(linkAddr + 21120u + slot * 4u),
                    pxgArenaF(linkAddr + 21248u + slot * 4u),
                    pxgArenaF(linkAddr + 21376u + slot * 4u));
                zBot = zBot + pxgCross(rw, zTop);
                const uint parent = pxgArenaU(linkAddr + 28672u + slot * 4u);
                if (onA) { zATop = zTop; zABot = zBot; lA = parent; }
                if (onB)
                {
                    zBTop = onA ? pxgVec3Zero() : zTop;
                    zBBot = onA ? pxgVec3Zero() : zBot;
                    lB = parent;
                }
            }

            for (uint k = 0u; k < 3u; ++k)
            {
                const bool hasK = active && warpActive && (l < numLinks) && (k < count) && (lane < n);
                gAvbdFsLoopShF[tid] = hasK ? qv[k] : 0.0f;
                pxgStorageGroupBarrier();
                if (hasK)
                {
                    const float dq = dqArr[k];
                    for (uint i = 0u; i < n; ++i)
                        row[i] += dq * gAvbdFsLoopShF[wBase + i];
                }
                pxgStorageGroupBarrier();
            }
        }
    }

    const bool hasRoot = active && !fixBase && (lane < n);
    PxgVec3 zRootTop = pxgVec3Zero(), zRootBot = pxgVec3Zero();
    PxgVec3 dvRootTop = pxgVec3Zero(), dvRootBot = pxgVec3Zero();
    if (hasRoot)
    {
        float4 cols[7];
        for (uint c = 0u; c < 7u; ++c)
            cols[c] = pxgArenaLdFloat4(blockBase + (c * 32u + slot) * 16u);
        PxgMat33 tl, tr, bl;
        avbdFsUnpackInvInertiaMatrix(cols, tl, tr, bl);
        zRootTop = zATop + zBTop;
        zRootBot = zABot + zBBot;
        avbdFsMulInvInertia(tl, tr, bl, zRootTop, zRootBot, dvRootTop, dvRootBot);
    }
    for (uint i = 0u; i < 3u; ++i)
    {
        gAvbdFsLoopShF[tid] = hasRoot ? avbdVec3Comp(zRootTop, i) : 0.0f;
        pxgStorageGroupBarrier();
        if (hasRoot)
        {
            const float dvb = avbdVec3Comp(dvRootBot, i);
            for (uint c = 0u; c < n; ++c)
                row[c] += dvb * gAvbdFsLoopShF[wBase + c];
        }
        pxgStorageGroupBarrier();

        gAvbdFsLoopShF[tid] = hasRoot ? avbdVec3Comp(zRootBot, i) : 0.0f;
        pxgStorageGroupBarrier();
        if (hasRoot)
        {
            const float dvt = avbdVec3Comp(dvRootTop, i);
            for (uint c = 0u; c < n; ++c)
                row[c] += dvt * gAvbdFsLoopShF[wBase + c];
        }
        pxgStorageGroupBarrier();
    }

    gAvbdFsLoopShF[tid] = (active && lane < n) ? row[lane] : 0.0f;
    pxgStorageGroupBarrier();
    float scale = 0.0f;
    for (uint i = 0u; i < 32u; ++i)
        scale = max(scale, gAvbdFsLoopShF[wBase + i]);
    if (active && lane < n)
        row[lane] += max(1.0e-6f, scale * 1.0e-5f);

    gAvbdFsLoopShU[tid] = active ? n : 0u;
    pxgStorageGroupBarrier();
    const uint maxN = pxgWgUniform(max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96])));
    pxgStorageGroupBarrier();

    bool badPivot = false;
    for (uint k = 0u; k < maxN; ++k)
    {
        if (active && !badPivot && lane == k && k < n)
        {
            gAvbdFsLoopShF[wBase] = row[k];
            for (uint i = 0u; i < n; ++i)
                gAvbdFsLoopPivotRow[warp * AVBD_FS_LOOP_WIDTH + i] = (i == k) ? 1.0f : row[i];
        }
        pxgStorageGroupBarrier();

        if (active && !badPivot && k < n)
        {
            const float pivot = gAvbdFsLoopShF[wBase];
            if (!(pivot > 0.0f) || !avbdIsFiniteF(pivot))
            {
                badPivot = true;
                if (lane == 0u)
                    avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
            }
            else
            {
                const float f = row[k] / pivot;
                row[k] = (lane == k) ? 1.0f : 0.0f;
                for (uint i = 0u; i < n; ++i)
                {
                    const float v = gAvbdFsLoopPivotRow[warp * AVBD_FS_LOOP_WIDTH + i];
                    row[i] = (lane == k) ? (v / pivot) : (row[i] - f * v);
                }
            }
        }
        pxgStorageGroupBarrier();
    }

    if (active && !badPivot && lane < n)
    {
        const uint respAddr = jobs.genScratch1d + jid * AVBD_EMBED_MAX_GEN_ROWS * 80u + axis * AVBD_FS_LOOP_WIDTH * 4u;
        for (uint i = 0u; i < n; ++i)
            pxgArenaSetF(respAddr + i * 4u, row[i]);
    }
}

void avbdFsSelfLoopsRangeWgsl<let kPrepare : bool>(
    AvbdFullIterWgsl iter, AvbdProgramWgsl jobs, float invDt, uint tid,
    uint startArti, uint endArti)
{
    if (pxgWgUniformB(jobs.count == 0u || endArti <= startArti))
        return;

    const uint warp = tid >> 5u;
    const uint lane = tid & 31u;
    const uint wBase = warp * 32u;
    const uint axis = lane % 3u;
    const uint numRounds = pxgWgUniform((endArti - startArti + 3u) >> 2u);
    const uint locksPerBatch = AVBD_FS_LOOP_WIDTH / 3u;
    const uint artiDesc = iter.artiCoreDesc;
    const uint maxLinksAll = pxgArenaU(artiDesc + 248u);
    const uint artiBlocksAll = pxgArenaU(artiDesc + 128u);
    const uint artiLinksAll = pxgArenaU(artiDesc + 136u);

    for (uint round = 0u; round < numRounds; ++round)
    {
        const uint a = startArti + round * 4u + warp;
        uint root = 0u;
        uint id = PXG_MAX_U32;
        uint batches = 0u;
        bool hasLoop = false;
        if (a < endArti)
        {
            root = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
            id = pxgArenaU(jobs.bodyGroupId + root * 4u);
            if (id != PXG_MAX_U32)
            {
                hasLoop = true;
                const uint lc = pxgArenaU(iter.artiProxies + (root - iter.numRigidBodies) * 544u + 524u);
                batches = (lc + locksPerBatch - 1u) / locksPerBatch;
            }
        }

        gAvbdFsLoopShU[tid] = hasLoop ? batches : 0u;
        pxgStorageGroupBarrier();
        const uint maxBatches = pxgWgUniform(max(max(gAvbdFsLoopShU[0], gAvbdFsLoopShU[32]), max(gAvbdFsLoopShU[64], gAvbdFsLoopShU[96])));
        pxgStorageGroupBarrier();

        for (uint batch = 0u; batch < maxBatches; ++batch)
        {
            const bool active = hasLoop && (batch < batches) && (id != PXG_MAX_U32);
            uint jid = id;
            uint n = 0u;
            if (active)
            {
                while (id != PXG_MAX_U32 && n < AVBD_FS_LOOP_WIDTH)
                {
                    if ((lane / 3u) == (n / 3u))
                        jid = id;
                    id = pxgArenaU(jobs.genRows + id * 1240u + 1212u);
                    n += 3u;
                }
            }

            if (kPrepare)
            {
                avbdFsPrepareLoopResponseWgsl(iter, jobs, a, jid, n, active, tid);
            }
            else
            {
            const uint slot = a & 31u;
            const uint linksBase = active ? (artiLinksAll + (a >> 5u) * maxLinksAll * 29184u) : 0u;
            float rhs = 0.0f;
            if (active && lane < n)
            {
                const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(jobs.work + jid * 328u);
                const uint jrBase = jobs.genRows + jid * 1240u;
                PxgVec3 vATop, vABot, vBTop, vBBot;
                avbdFsReadSpatialVecWgsl(linksBase + (w.solver0 - root) * 29184u, 9472u, slot, vATop, vABot);
                avbdFsReadSpatialVecWgsl(linksBase + (w.solver1 - root) * 29184u, 9472u, slot, vBTop, vBBot);
                const PxgVec3 jAngA = pxgArenaLdVec3(jrBase + 144u + axis * 12u);
                const PxgVec3 jAngB = pxgArenaLdVec3(jrBase + 432u + axis * 12u);
                const float speed = avbdVec3Comp(vABot - vBBot, axis) + pxgDot(jAngA, vATop) + pxgDot(jAngB, vBTop);
                rhs = -0.8f * invDt * pxgArenaF(jrBase + 576u + axis * 4u) - speed;
            }
            gAvbdFsLoopShF[tid] = rhs;
            pxgStorageGroupBarrier();

            float impulse = 0.0f;
            if (active && lane < n)
            {
                const uint respAddr = jobs.genScratch1d + jid * AVBD_EMBED_MAX_GEN_ROWS * 80u + axis * AVBD_FS_LOOP_WIDTH * 4u;
                for (uint i = 0u; i < n; ++i)
                    impulse += pxgArenaF(respAddr + i * 4u) * gAvbdFsLoopShF[wBase + i];
                impulse /= float(batches);
            }
            gAvbdFsLoopShU[tid] = (active && lane < n && !avbdIsFiniteF(impulse * invDt)) ? 1u : 0u;
            pxgStorageGroupBarrier();

            bool anyBad = false;
            for (uint i = 0u; i < 32u; ++i)
                if (gAvbdFsLoopShU[wBase + i] != 0u) anyBad = true;
            if (active && anyBad && lane == 0u)
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
            pxgStorageGroupBarrier();

            gAvbdFsLoopShU[tid] = (active && lane < n) ? jid : 0u;
            gAvbdFsLoopShF[tid] = (active && lane < n) ? impulse : 0.0f;
            pxgStorageGroupBarrier();

            if (active && !anyBad)
            {
                if (lane < n)
                {
                    const uint lamAddr = jobs.genRows + jid * 1240u + 672u + axis * 4u;
                    pxgArenaSetF(lamAddr, pxgArenaF(lamAddr) - impulse * invDt);
                }

                const uint blockBase = artiBlocksAll + (a >> 5u) * 7168u;
                const uint numLinks = pxgArenaU(blockBase + 3712u + slot * 4u);
                for (uint first = 0u; first < numLinks; first += 32u)
                {
                    const bool inRange = (first + lane) < numLinks;
                    const uint b = root + first + lane;
                    PxgVec3 zTop = pxgVec3Zero();
                    PxgVec3 zBot = pxgVec3Zero();
                    bool touched = false;
                    for (uint i = 0u; i < n; i += 3u)
                    {
                        const uint j = gAvbdFsLoopShU[wBase + i];
                        const PxgVec3 f = pxgVec3(gAvbdFsLoopShF[wBase + i], gAvbdFsLoopShF[wBase + i + 1u], gAvbdFsLoopShF[wBase + i + 2u]);
                        if (!inRange)
                            continue;
                        const uint s0 = pxgArenaU(jobs.work + j * 328u + 0u);
                        const uint s1 = pxgArenaU(jobs.work + j * 328u + 4u);
                        if (b == s0 || b == s1)
                        {
                            const bool sideA = (b == s0);
                            const uint jrJ = jobs.genRows + j * 1240u;
                            const PxgVec3 localPt = pxgArenaLdVec3(jrJ + (sideA ? 1184u : 1200u));
                            const PxgVec3 arm = pxgQuatRotate(pxgArenaLdQuat(iter.bodiesCold + b * 112u), localPt);
                            const PxgVec3 neg = sideA ? -f : f;
                            zTop = zTop + neg;
                            zBot = zBot + pxgCross(arm, neg);
                            touched = true;
                        }
                    }
                    if (inRange && touched)
                    {
                        const uint lp = linksBase + (first + lane) * 29184u;
                        avbdFsAddSpatialImpulseWgsl(lp, 11776u, slot, zTop, zBot);
                        avbdFsAddSpatialImpulseWgsl(lp, 14080u, slot, zTop, zBot);
                    }
                }
            }
            pxgStorageGroupBarrier();
            }
        }

        if (hasLoop && id != PXG_MAX_U32 && lane == 0u)
            avbdWgFaultOr(AVBD_FAULT_SCOPE);
        if (lane == 0u)
            gAvbdFsLoopShU[warp] = (!kPrepare && hasLoop) ? 1u : 0u;
        pxgStorageGroupBarrier();
        if (!kPrepare && tid == 0u)
        {
            const uint a0 = startArti + round * 4u;
            uint mask = 0u;
            uint setVal = 0u;
            for (uint wIdx = 0u; wIdx < 4u; ++wIdx)
            {
                if (gAvbdFsLoopShU[wIdx] != 0u)
                {
                    const uint sh = wIdx * 8u;
                    mask |= (0xFFu << sh);
                    setVal |= (AVBD_ARTI_STATE_HAS_IMPULSES << sh);
                }
            }
            if (mask != 0u)
            {
                const uint wordAddr = artiBlocksAll + (a0 >> 5u) * 7168u + 7040u + (a0 & 31u);
                pxgArenaSetU(wordAddr, (pxgArenaU(wordAddr) & ~mask) | setVal);
            }
        }
        pxgStorageGroupBarrier();
    }
}

PxgTransform avbdFsReadAccumPoseWgsl(uint linkBlockBase, uint lane)
{
    const float4 qf = pxgArenaLdFloat4(linkBlockBase + 23552u + lane * 16u);
    const float4 pf = pxgArenaLdFloat4(linkBlockBase + 23552u + 512u + lane * 16u);
    PxgTransform t;
    t.q = pxgQuat(qf.x, qf.y, qf.z, qf.w);
    t.p = pxgVec3(pf.x, pf.y, pf.z);
    return t;
}

void avbdFsAddSpatialImpulseWgsl(uint linkBlockBase, uint baseOff, uint lane, PxgVec3 topV, PxgVec3 botV)
{
    const uint topAddr = linkBlockBase + baseOff + lane * 16u;
    const uint botAddr = linkBlockBase + baseOff + 512u + lane * 8u;
    const float4 curTop = pxgArenaLdFloat4(topAddr);
    pxgArenaStFloat4(topAddr, curTop + float4(topV.x, topV.y, topV.z, botV.x));
    pxgArenaSetF(botAddr + 0u, pxgArenaF(botAddr + 0u) + botV.y);
    pxgArenaSetF(botAddr + 4u, pxgArenaF(botAddr + 4u) + botV.z);
}

void avbdFsRefreshProxyMetricWgsl(uint pBase, inout AvbdBodyPrimalWgsl bp, uint bcBase, float invDt2)
{
    const float effScale = pxgArenaF(pBase + 360u);
    const float scaleInvH2 = effScale * invDt2;
    for (uint i = 0u; i < 21u; ++i)
        pxgArenaSetF(pBase + 252u + i * 4u, pxgArenaF(pBase + 84u + i * 4u) * scaleInvH2);

    bp.massInvH2 = (pxgArenaF(pBase + 252u + 0u) + pxgArenaF(pBase + 252u + 24u) + pxgArenaF(pBase + 252u + 44u)) * (1.0f / 3.0f);
    bp.i00 = pxgArenaF(pBase + 252u + 60u);
    bp.i11 = pxgArenaF(pBase + 252u + 72u);
    bp.i22 = pxgArenaF(pBase + 252u + 80u);
    bp.i01 = pxgArenaF(pBase + 252u + 64u);
    bp.i02 = pxgArenaF(pBase + 252u + 68u);
    bp.i12 = pxgArenaF(pBase + 252u + 76u);

    const float invScale = 1.0f / max(effScale, 1.0e-3f);
    pxgArenaSetF(bcBase + 40u, pxgArenaF(pBase + 364u) * invScale);
    pxgArenaStVec3(bcBase + 60u, pxgArenaLdVec3(pBase + 368u) * invScale);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstonePrepareLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint linkSlot = dtid.x;
    if (linkSlot >= iter.totalArtiLinks)
        return;

    const uint artiDesc = iter.artiCoreDesc;
    if (artiDesc == 0u)
    {
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        return;
    }

    const uint packed = pxgArenaU(iter.artiLinkOwner + linkSlot * 4u);
    const uint a = packed >> 16u;
    const uint l = packed & 0xFFFFu;
    if (a >= iter.nbActiveArticulations)
    {
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        return;
    }

    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = pxgArenaU(artiDesc + 248u);
    const uint artiBlockBase = pxgArenaU(artiDesc + 128u) + blockIdxArti * 7168u;
    const uint linkBlockBase = pxgArenaU(artiDesc + 136u) + (blockIdxArti * maxLinks + l) * 29184u;

    const uint numLinks = pxgArenaU(artiBlockBase + 3712u + lane * 4u);
    const uint islandNodes = pxgArenaU(artiDesc + 16u);
    const uint artiOff = pxgArenaU(artiDesc + 40u);
    const uint nodeIndex = avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(islandNodes + (a + artiOff) * 8u));
    const uint artiRemapId = pxgArenaU(artiBlockBase + 4352u + lane * 4u);
    const uint base = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
    const uint b = base + l;

    if (l >= numLinks || artiRemapId >= iter.totalArticulationCapacity || b >= iter.totalBodies)
    {
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        return;
    }

    if (l == 0u)
    {
        pxgArenaSetU(iter.artiLinkBase + artiRemapId * 4u, base);
        pxgArenaSetU(pxgArenaU(artiDesc + 24u) + nodeIndex * 4u, a);
        if (a == 0u && iter.artiAnyScaleBoosted != 0u)
            pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);
    }

    pxgArenaSetU(iter.bodyRowCounts + b * 4u, 0u);
    pxgArenaSetU(iter.velBodyHasStatic + b * 4u, 0u);

    const PxgTransform startPose = avbdFsReadAccumPoseWgsl(linkBlockBase, lane);
    const bool fixBase = (pxgArenaU(artiBlockBase + 3584u + lane * 4u) & AVBD_ARTI_FLAG_FIX_BASE) != 0u;
    const float4 invI_invM = pxgArenaLdFloat4(linkBlockBase + 27648u + lane * 16u);
    const bool isFixedRoot = (l == 0u) && fixBase;

    const uint pBase = iter.artiProxies + linkSlot * 544u;
    for (uint w = 0u; w < 136u; ++w)
        pxgArenaSetU(pBase + w * 4u, 0u);
    pxgArenaSetF(pBase + 360u, 1.0f);
    pxgArenaStVec3(pBase + 384u, startPose.p);
    pxgArenaStQuat(pBase + 400u, startPose.q);
    pxgArenaSetU(pBase + 428u, a);
    pxgArenaSetU(pBase + 444u, l);
    pxgArenaSetF(pBase + 460u, 0.75f);
    pxgArenaStQuat(pBase + 464u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));

    const uint lpBase = iter.livePoses + b * 32u;
    const uint bpBase = iter.bodiesPrimal + b * 64u;
    const uint bcBase = iter.bodiesCold + b * 112u;
    const uint vBase = iter.velocities + b * 24u;

    if (isFixedRoot)
    {
        pxgArenaStVec3(lpBase + 0u, startPose.p); pxgArenaSetU(lpBase + 12u, 0u); pxgArenaStQuat(lpBase + 16u, startPose.q);
        AvbdBodyPrimalWgsl bp;
        bp.target = startPose.p; bp.massInvH2 = 0.0f; bp.rotationTarget = startPose.q;
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;
        avbdStBodyPrimalWgsl(bpBase, bp);
        pxgArenaStTransform(bcBase + 0u, startPose);
        pxgArenaStVec3(bcBase + 28u, pxgVec3Zero()); pxgArenaSetF(bcBase + 40u, 0.0f);
        pxgArenaStVec3(bcBase + 44u, pxgVec3Zero()); pxgArenaSetF(bcBase + 56u, PXG_MAX_F32);
        pxgArenaStVec3(bcBase + 60u, pxgVec3Zero()); pxgArenaSetU(bcBase + 72u, 0u);
        pxgArenaSetF(bcBase + 76u, 1.0f); pxgArenaSetF(bcBase + 80u, 1.0f);
        pxgArenaSetF(bcBase + 84u, PXG_MAX_F32); pxgArenaSetF(bcBase + 88u, PXG_MAX_F32);
        pxgArenaSetU(bcBase + 92u, nodeIndex); pxgArenaSetU(bcBase + 96u, 0u);
        pxgArenaSetU(bcBase + 100u, 0u); pxgArenaSetU(bcBase + 104u, 0u); pxgArenaSetU(bcBase + 108u, artiRemapId);
        pxgArenaStVec3(vBase + 0u, pxgVec3Zero()); pxgArenaStVec3(vBase + 12u, pxgVec3Zero());
        return;
    }

    AvbdDf64 D[36];
    for (uint k = 0u; k < 9u; ++k)
    {
        const float4 v = pxgArenaLdFloat4(linkBlockBase + 3584u + (k * 32u + lane) * 16u);
        const float vals[4] = { v.x, v.y, v.z, v.w };
        for (uint j = 0u; j < 4u; ++j)
        {
            const uint idx = k * 4u + j;
            const uint col = idx / 6u;
            const uint rowRaw = idx % 6u;
            const uint row = (rowRaw >= 3u) ? (rowRaw - 3u) : (rowRaw + 3u);
            D[row * 6u + col] = avbdDf64(vals[j]);
        }
    }
    for (uint r = 0u; r < 6u; ++r)
    {
        for (uint c = r + 1u; c < 6u; ++c)
        {
            const AvbdDf64 sym = avbdDf64Mul(avbdDf64(0.5f), avbdDf64Add(D[r * 6u + c], D[c * 6u + r]));
            D[r * 6u + c] = sym;
            D[c * 6u + r] = sym;
        }
    }
    for (uint r = 0u; r < 6u; ++r)
        for (uint c = r; c < 6u; ++c)
            pxgArenaSetF(pBase + 0u + avbdSym6Idx(r, c) * 4u, avbdDf64ToFloat(D[r * 6u + c]));

    AvbdDf64 Q[36];
    avbdFsJacobiEigen6x6InPlace(D, Q);

    AvbdDf64 evals[6];
    float maxEval = 0.0f;
    for (uint d = 0u; d < 6u; ++d)
    {
        evals[d] = D[d * 6u + d];
        maxEval = max(maxEval, avbdDf64ToFloat(evals[d]));
    }

    float baseInvM = 0.0f;
    PxgVec3 baseInvI = pxgVec3Zero();
    const bool isMovable = (maxEval > 1.0e-10f);
    if (isMovable)
    {
        const float movableTol = max(maxEval * 1.0e-4f, 1.0e-10f);
        const float lockedEps = max(maxEval * 1.0e-3f, 1.0e-8f);
        const AvbdDf64 one = avbdDf64(1.0f);
        const AvbdDf64 lockDf = avbdDf64(lockedEps);
        AvbdDf64 lamReg[6];
        AvbdDf64 invLam0[6];
        AvbdDf64 invLamMov[6];
        for (uint k = 0u; k < 6u; ++k)
        {
            const float ek = avbdDf64ToFloat(evals[k]);
            const bool mov = (ek > movableTol);
            lamReg[k] = mov ? evals[k] : lockDf;
            invLam0[k] = avbdDf64Div(one, lamReg[k]);
            invLamMov[k] = mov ? avbdDf64Div(one, evals[k]) : avbdDf64(0.0f);
        }
        for (uint r = 0u; r < 6u; ++r)
        {
            for (uint c = 0u; c < 6u; ++c)
            {
                AvbdDf64 wreg = avbdDf64(0.0f);
                AvbdDf64 m0 = avbdDf64(0.0f);
                AvbdDf64 mmov = avbdDf64(0.0f);
                for (uint k = 0u; k < 6u; ++k)
                {
                    const AvbdDf64 qrk = avbdDf64Mul(Q[r * 6u + k], Q[c * 6u + k]);
                    wreg = avbdDf64Add(wreg, avbdDf64Mul(lamReg[k], qrk));
                    m0 = avbdDf64Add(m0, avbdDf64Mul(invLam0[k], qrk));
                    mmov = avbdDf64Add(mmov, avbdDf64Mul(invLamMov[k], qrk));
                }
                const uint idx = r * 6u + c;
                D[idx] = wreg;
                if (c >= r)
                {
                    const uint symIdx = avbdSym6Idx(r, c);
                    pxgArenaSetF(pBase + 84u + symIdx * 4u, avbdDf64ToFloat(m0));
                    pxgArenaSetF(pBase + 168u + symIdx * 4u, avbdDf64ToFloat(mmov));
                }
            }
        }
        avbdFsComputeBaseInvInertia(D, startPose.q, lockedEps, baseInvM, baseInvI);
    }

    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invDt2 = invDt * invDt;

    PxgVec3 linVel, angVel;
    avbdFsReadLinkVelWgsl(linkBlockBase, lane, linVel, angVel, iter.counters);
    const PxgVec3 fsPos = startPose.p + linVel * dt;
    const PxgQuat fsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(angVel * dt) * startPose.q);
    pxgArenaStVec3(pBase + 384u, fsPos);
    pxgArenaStQuat(pBase + 400u, fsRot);

    if (!isMovable)
    {
        for (uint i = 0u; i < 21u; ++i)
            pxgArenaSetF(pBase + 0u + i * 4u, 0.0f);
        pxgArenaSetU(pBase + 380u, 0u);
        pxgArenaStVec3(lpBase + 0u, fsPos); pxgArenaSetU(lpBase + 12u, 0u); pxgArenaStQuat(lpBase + 16u, fsRot);
        AvbdBodyPrimalWgsl bp;
        bp.target = fsPos; bp.massInvH2 = 0.0f; bp.rotationTarget = fsRot;
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;
        avbdStBodyPrimalWgsl(bpBase, bp);
        pxgArenaStTransform(bcBase + 0u, startPose);
        pxgArenaStVec3(bcBase + 28u, linVel); pxgArenaSetF(bcBase + 40u, 0.0f);
        pxgArenaStVec3(bcBase + 44u, angVel); pxgArenaSetF(bcBase + 56u, PXG_MAX_F32);
        pxgArenaStVec3(bcBase + 60u, pxgVec3Zero()); pxgArenaSetU(bcBase + 72u, 0u);
        pxgArenaSetF(bcBase + 76u, 1.0f); pxgArenaSetF(bcBase + 80u, 1.0f);
        pxgArenaSetF(bcBase + 84u, PXG_MAX_F32); pxgArenaSetF(bcBase + 88u, PXG_MAX_F32);
        pxgArenaSetU(bcBase + 92u, nodeIndex); pxgArenaSetU(bcBase + 96u, 0u);
        pxgArenaSetU(bcBase + 100u, 0u); pxgArenaSetU(bcBase + 104u, 0u); pxgArenaSetU(bcBase + 108u, artiRemapId);
        pxgArenaStVec3(vBase + 0u, linVel); pxgArenaStVec3(vBase + 12u, angVel);
        return;
    }

    pxgArenaSetF(pBase + 364u, baseInvM);
    pxgArenaStVec3(pBase + 368u, baseInvI);
    pxgArenaSetU(pBase + 380u, 1u);

    pxgArenaStVec3(lpBase + 0u, fsPos); pxgArenaSetU(lpBase + 12u, 1u); pxgArenaStQuat(lpBase + 16u, fsRot);

    AvbdBodyPrimalWgsl bp;
    bp.target = fsPos; bp.massInvH2 = 0.0f; bp.rotationTarget = fsRot;
    bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
    bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;

    const float4 dampLim = pxgArenaLdFloat4(linkBlockBase + 27136u + lane * 16u);
    pxgArenaStTransform(bcBase + 0u, startPose);
    pxgArenaStVec3(bcBase + 28u, linVel);
    pxgArenaStVec3(bcBase + 44u, angVel);
    pxgArenaSetF(bcBase + 56u, PXG_MAX_F32);
    pxgArenaSetU(bcBase + 72u, 0u);
    pxgArenaSetF(bcBase + 76u, 1.0f / (1.0f + max(0.0f, dampLim.x) * dt));
    pxgArenaSetF(bcBase + 80u, 1.0f / (1.0f + max(0.0f, dampLim.y) * dt));
    pxgArenaSetF(bcBase + 84u, dampLim.z);
    pxgArenaSetF(bcBase + 88u, dampLim.w);
    pxgArenaSetU(bcBase + 92u, nodeIndex);
    pxgArenaSetU(bcBase + 96u, 1u);
    pxgArenaSetU(bcBase + 100u, 0u);
    pxgArenaSetU(bcBase + 104u, 1u);
    pxgArenaSetU(bcBase + 108u, artiRemapId);

    avbdFsRefreshProxyMetricWgsl(pBase, bp, bcBase, invDt2);
    avbdStBodyPrimalWgsl(bpBase, bp);
    pxgArenaStVec3(vBase + 0u, linVel);
    pxgArenaStVec3(vBase + 12u, angVel);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneInitCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED))
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(!avbdGenColorGraphAndScatterWgsl(jobs, iter, tid, true)))
        return;

    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
    if (pxgWgUniformB(jobs.artiExtJointCount != 0u && numRows > 0u))
    {
        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rBase = iter.rowsPrimal + r * 128u;
            const uint rFlags = pxgArenaU(rBase + 72u);
            const uint bA = pxgArenaU(rBase + 64u);
            const uint bB = pxgArenaU(rBase + 68u);
            if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u &&
                bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
                bA < iter.totalBodies && bB < iter.totalBodies)
            {
                const uint a = pxgArenaU(iter.artiLinkOwner + (bA - iter.numRigidBodies) * 4u) >> 16u;
                if (a == (pxgArenaU(iter.artiLinkOwner + (bB - iter.numRigidBodies) * 4u) >> 16u) &&
                    pxgArenaU(jobs.bodyGroupId + (iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u)) * 4u) != PXG_MAX_U32)
                    avbdFsPrepareSelfContactWgsl(iter, r);
            }
        }
        pxgStorageGroupBarrier();
    }

    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenRefreshJointWgsl<false, true>(jobs, iter, jid, dt, invDt))
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(jobs.artiExtJointCount != 0u))
    {
        avbdFsSelfLoopsWgsl<true>(iter, jobs, invDt, tid);
    }
    avbdWgFaultFlush(iter.counters, tid);

    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        avbdGenReportRejectWgsl(jobs, iter, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint innerSweeps,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;

    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
    const uint numColors = pxgWgUniform(pxgArenaU(jobs.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(jobs.state + 48u));
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(numRows > 0u && iter.artiAnyScaleBoosted != 0u && pxgArenaU(iter.artiAnyScaleBoosted) != 0u))
    {
        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdRowPrimalVal rowP = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
            if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
                continue;
            const uint bA = rowP.bodyA;
            const uint bB = rowP.bodyB;
            const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
                (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
                pxgArenaU(iter.artiProxies + (bA - iter.numRigidBodies) * 544u + 380u) != 0u);
            const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
                (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
                pxgArenaU(iter.artiProxies + (bB - iter.numRigidBodies) * 544u + 380u) != 0u);
            if (!aArtic && !bArtic)
                continue;
            AvbdDualVal dual = avbdLdDualWgsl(iter.duals + r * 32u);
            const float wN = avbdRowMobilityColdWgsl(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
            if (wN > 0.0f && dt > 0.0f)
                avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
            if (dual.force.x < 0.0f)
                avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
            avbdStDualWgsl(iter.duals + r * 32u, dual);
        }
        pxgStorageGroupBarrier();
        if (tid == 0u)
            pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);
        pxgStorageGroupBarrier();
    }

    const uint sweeps = max(1u, innerSweeps);
    const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
    for (uint sw = 0u; sw < sweeps; ++sw)
    {
        for (uint c = 0u; c < totalPasses; ++c)
        {
            const bool isOverflow = (c == numColors);
            const uint cBegin = isOverflow ? 0u : pxgArenaU(jobs.genColorOffsets + c * 4u);
            const uint cEnd = isOverflow ? overflowCount : pxgArenaU(jobs.genColorOffsets + (c + 1u) * 4u);
            const uint kStep = isOverflow ? 1u : 128u;
            if (!isOverflow || tid == 0u)
            {
                for (uint k = cBegin + (isOverflow ? 0u : tid); k < cEnd; k += kStep)
                {
                    const uint bodyId = isOverflow ? pxgArenaU(jobs.genOverflowBodies + k * 4u) : pxgArenaU(jobs.genColorBodies + k * 4u);
                    if (pxgArenaU(iter.bodiesCold + bodyId * 112u + 104u) == 0u)
                        continue;
                    if (!avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2))
                        avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
                }
            }
            pxgStorageGroupBarrier();
        }
        avbdWgFaultFlush(iter.counters, tid);
        if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        {
            avbdGenReportRejectWgsl(jobs, iter, tid);
            return;
        }

        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
                !avbdGenRefreshJointWgsl<false, false>(jobs, iter, jid, dt, invDt))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rFlags = pxgArenaU(iter.rowsPrimal + r * 128u + 72u);
            if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
                continue;
            if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
                avbdUpdateDualRowWgsl(r, iter, dt);
            else if (sw + 1u == sweeps)
                avbdFsSolveSelfContactWgsl(iter, r, dt, invDt);
        }
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
                !avbdGenUpdateJointDualWgsl<false>(jobs, iter, jid, invH2))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        avbdWgFaultFlush(iter.counters, tid);

        if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        {
            avbdGenReportRejectWgsl(jobs, iter, tid);
            return;
        }
    }
}

groupshared uint gFsStateDirtySh[32];

void avbdFsCommitStateDirtyWgsl(uint mStateDirtyBase, uint lane, bool validBlock, bool doWrite, uint newVal)
{
    const uint cur = validBlock ? pxgArenaLdU8(mStateDirtyBase + lane) : 0u;
    gFsStateDirtySh[lane] = doWrite ? (newVal & 0xFFu) : cur;
    GroupMemoryBarrierWithGroupSync();
    if (validBlock && (lane & 3u) == 0u)
    {
        const uint packed = gFsStateDirtySh[lane]
            | (gFsStateDirtySh[lane + 1u] << 8u)
            | (gFsStateDirtySh[lane + 2u] << 16u)
            | (gFsStateDirtySh[lane + 3u] << 24u);
        pxgArenaSetU(mStateDirtyBase + lane, packed);
    }
    GroupMemoryBarrierWithGroupSync();
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuFeatherstoneHarvestLaunch(
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        return;

    const uint blockIdxArti = gid.x;
    const uint lane = gtid.x;
    const uint a = blockIdxArti * 32u + lane;
    if (a == 0u && iter.artiAnyScaleBoosted != 0u)
        pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);

    const uint artiDesc = iter.artiCoreDesc;
    const uint artiBlockBase = pxgArenaU(artiDesc + 128u) + blockIdxArti * 7168u;
    const bool validBlock = (blockIdxArti * 32u < iter.nbActiveArticulations);
    bool anyApplied = false;
    if (a < iter.nbActiveArticulations)
    {
        const uint maxLinks = pxgArenaU(artiDesc + 248u);
        const uint artiLinksBase = pxgArenaU(artiDesc + 136u) + blockIdxArti * maxLinks * 29184u;
        const uint numLinks = pxgArenaU(artiBlockBase + 3712u + lane * 4u);
        const uint linkBase = pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
        const uint bodyBase = iter.numRigidBodies + linkBase;
        const float invDt = iter.invDtF32;
        const float omega = (numLinks > 0u) ? pxgArenaF(iter.artiProxies + linkBase * 544u + 460u) : 0.75f;

        for (uint l = 0u; l < numLinks; ++l)
    {
        const uint pBase = iter.artiProxies + (linkBase + l) * 544u;
        if (pxgArenaU(pBase + 380u) == 0u)
        {
            pxgArenaSetU(pBase + 396u, 0u);
            continue;
        }
        if (pxgArenaU(pBase + 540u) != 0u)
        {
            const uint b = bodyBase + l;
            PxgVec3 zTop = pxgVec3Zero();
            PxgVec3 zBot = pxgVec3Zero();
            const uint sBeg = pxgArenaU(iter.bodyOffsets + b * 4u);
            const uint sEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
            const PxgQuat q = pxgArenaLdQuat(iter.bodiesCold + b * 112u);
            for (uint s = sBeg; s < sEnd; ++s)
            {
                const uint r = pxgArenaU(iter.bodyRowIndices + s * 4u);
                const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
                if ((row.flags & AVBD_GPU_ROW_FS_SELF) == 0u)
                    continue;
                const bool sideA = (b == row.bodyA);
                const float sign = sideA ? -1.0f : 1.0f;
                const uint stBase = iter.velStateRW + r * 16u;
                const float dN = pxgArenaF(stBase + 0u);
                const float dT0 = pxgArenaF(stBase + 4u);
                const float dT1 = pxgArenaF(stBase + 8u);
                const PxgVec3 fn = row.n * (sign * dN);
                const PxgVec3 ft = (row.t0 * dT0 + pxgCross(row.n, row.t0) * dT1) * sign;
                const PxgVec3 rn = pxgQuatRotate(q, sideA ? row.normalArmA : row.normalArmB);
                const PxgVec3 rt = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rn : pxgQuatRotate(q, sideA ? row.tangentArmA : row.tangentArmB);
                zTop = zTop + fn + ft;
                zBot = zBot + pxgCross(rn, fn) + pxgCross(rt, ft);
            }
            const uint linkPtr = artiLinksBase + l * 29184u;
            avbdFsAddSpatialImpulseWgsl(linkPtr, 11776u, lane, zTop, zBot);
            avbdFsAddSpatialImpulseWgsl(linkPtr, 14080u, lane, zTop, zBot);
            anyApplied = true;
        }
        const uint lpBase = iter.livePoses + (bodyBase + l) * 32u;
        const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
        const PxgVec3 fsPos = pxgArenaLdVec3(pBase + 384u);
        const PxgQuat fsRot = pxgArenaLdQuat(pBase + 400u);
        const PxgVec3 dp = lpP - fsPos;
        const PxgVec3 dth = avbdGpuQuatLogWorld(fsRot, lpQ);
        const float dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
        const float coeff = omega * pxgArenaF(pBase + 360u) * invDt;
        float dJ[6];
        for (uint r = 0u; r < 6u; ++r)
        {
            float sum = 0.0f;
            for (uint c = 0u; c < 6u; ++c)
                sum += pxgArenaF(pBase + 168u + avbdSym6Idx(r, c) * 4u) * dx[c];
            dJ[r] = sum * coeff;
        }
        const PxgVec3 dJLin = pxgVec3(dJ[0], dJ[1], dJ[2]);
        const PxgVec3 dJAng = pxgVec3(dJ[3], dJ[4], dJ[5]);
        const bool nonZero = avbdIsFiniteV3(dJLin) && avbdIsFiniteV3(dJAng) &&
            (pxgDot(dJLin, dJLin) + pxgDot(dJAng, dJAng) > 1.0e-18f);

        pxgArenaStVec3(pBase + 448u, fsPos);
        pxgArenaStQuat(pBase + 464u, fsRot);
        pxgArenaStVec3(pBase + 480u, dp);
        pxgArenaStVec3(pBase + 496u, dth);
        pxgArenaStVec3(pBase + 512u, nonZero ? dJLin : pxgVec3Zero());
        pxgArenaStVec3(pBase + 528u, nonZero ? dJAng : pxgVec3Zero());
        pxgArenaSetU(pBase + 396u, nonZero ? 1u : 0u);

        if (nonZero)
        {
            pxgArenaStVec3(pBase + 416u, pxgArenaLdVec3(pBase + 416u) + dJLin);
            pxgArenaStVec3(pBase + 432u, pxgArenaLdVec3(pBase + 432u) + dJAng);
            const uint linkPtr = artiLinksBase + l * 29184u;
            avbdFsAddSpatialImpulseWgsl(linkPtr, 11776u, lane, -dJLin, -dJAng);
            avbdFsAddSpatialImpulseWgsl(linkPtr, 14080u, lane, -dJLin, -dJAng);
            anyApplied = true;
        }
    }
    }
    avbdFsCommitStateDirtyWgsl(artiBlockBase + 7040u, lane, validBlock, anyApplied, AVBD_ARTI_STATE_HAS_IMPULSES);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuFeatherstoneAdaptLaunch(
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        return;

    const uint blockIdxArti = gid.x;
    const uint lane = gtid.x;
    const uint a = blockIdxArti * 32u + lane;
    const uint artiDesc = iter.artiCoreDesc;
    const uint artiBlockBase = pxgArenaU(artiDesc + 128u) + blockIdxArti * 7168u;
    const bool validBlock = (blockIdxArti * 32u < iter.nbActiveArticulations);
    bool needPullback = false;
    bool anyBoosted = false;
    if (a < iter.nbActiveArticulations)
    {
        const uint maxLinks = pxgArenaU(artiDesc + 248u);
    const uint artiLinksBase = pxgArenaU(artiDesc + 136u) + blockIdxArti * maxLinks * 29184u;
    const uint numLinks = pxgArenaU(artiBlockBase + 3712u + lane * 4u);
    const uint linkBase = pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
    const uint bodyBase = iter.numRigidBodies + linkBase;
    const float dt = iter.dt;
    const float lenScaleSq = max(iter.lengthScale * iter.lengthScale, 1.0e-4f);

    const uint rootProxyBase = iter.artiProxies + linkBase * 544u;
    const float treeOmega = pxgArenaF(rootProxyBase + 460u);
    uint activeCount = 0u;
    uint singleLinkIdx = 0u;
    float singleLinkRatio = -1.0f;
    float singleLinkGeom = 0.0f;
    float treeReqWork = 0.0f;
    float treeActWork = 0.0f;
    float treeReqGeomSq = 0.0f;
    float treeActGeomSq = 0.0f;

    for (uint l = 0u; l < numLinks; ++l)
    {
        const uint pBase = iter.artiProxies + (linkBase + l) * 544u;
        if (pxgArenaU(pBase + 380u) == 0u || (pxgArenaU(pBase + 396u) & 1u) == 0u)
            continue;
        const PxgTransform startPose = pxgArenaLdTransform(iter.bodiesCold + (bodyBase + l) * 112u);
        PxgVec3 vLin, vAng;
        avbdFsReadLinkVelWgsl(artiLinksBase + l * 29184u, lane, vLin, vAng, iter.counters);
        const PxgVec3 newFsPos = startPose.p + vLin * dt;
        const PxgQuat newFsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * startPose.q);
        const PxgVec3 actDp = newFsPos - pxgArenaLdVec3(pBase + 448u);
        const PxgVec3 actDth = avbdGpuQuatLogWorld(pxgArenaLdQuat(pBase + 464u), newFsRot);

        const PxgVec3 dJL = pxgArenaLdVec3(pBase + 512u);
        const PxgVec3 dJA = pxgArenaLdVec3(pBase + 528u);
        const PxgVec3 rDp = pxgArenaLdVec3(pBase + 480u);
        const PxgVec3 rDth = pxgArenaLdVec3(pBase + 496u);

        const float reqWork = treeOmega * (pxgDot(dJL, rDp) + pxgDot(dJA, rDth));
        const float actWork = pxgDot(dJL, actDp) + pxgDot(dJA, actDth);
        const float reqGeomSq = pxgDot(rDp, rDp) + pxgDot(rDth, rDth) * lenScaleSq;
        const float actGeomSq = pxgDot(actDp, actDp) + pxgDot(actDth, actDth) * lenScaleSq;

        const float linkRatio = (reqWork > 1.0e-12f) ? (actWork / reqWork) : -1.0f;
        if (activeCount == 0u)
        {
            singleLinkIdx = l;
            singleLinkRatio = linkRatio;
            singleLinkGeom = (reqGeomSq > 1.0e-12f && actGeomSq > 2.25f * reqGeomSq)
                ? sqrt(actGeomSq / reqGeomSq) : 0.0f;
        }
        pxgArenaSetU(pBase + 492u, asuint(linkRatio));

        ++activeCount;
        treeReqWork += reqWork;
        treeActWork += actWork;
        treeReqGeomSq += reqGeomSq;
        treeActGeomSq += actGeomSq;
    }

    if (activeCount > 1u)
    {
        const float treeRatio = (treeReqWork > 1.0e-12f) ? (treeActWork / treeReqWork) : 0.0f;
        const bool treeGeomOvershoot = (treeReqGeomSq > 1.0e-12f) && (treeActGeomSq > 2.25f * treeReqGeomSq);
        const bool treeOvershoot = (treeReqWork > 1.0e-12f && treeRatio > 1.25f) || treeGeomOvershoot;
        if (treeOvershoot)
        {
            const float geomRatio = treeGeomOvershoot ? sqrt(treeActGeomSq / max(treeReqGeomSq, 1.0e-12f)) : 1.0f;
            const float effectiveRatio = max(treeRatio, geomRatio);
            const float keep = clamp(0.80f / max(effectiveRatio, 1.25f), 0.005f, 0.80f);
            const float beta = 1.0f - keep;
            for (uint l = 0u; l < numLinks; ++l)
            {
                const uint pBase = iter.artiProxies + (linkBase + l) * 544u;
                const uint curApp = pxgArenaU(pBase + 396u);
                if (pxgArenaU(pBase + 380u) == 0u || (curApp & 1u) == 0u)
                    continue;
                const PxgVec3 undoLin = -pxgArenaLdVec3(pBase + 512u) * beta;
                const PxgVec3 undoAng = -pxgArenaLdVec3(pBase + 528u) * beta;
                pxgArenaStVec3(pBase + 416u, pxgArenaLdVec3(pBase + 416u) + undoLin);
                pxgArenaStVec3(pBase + 432u, pxgArenaLdVec3(pBase + 432u) + undoAng);
                const uint linkPtr = artiLinksBase + l * 29184u;
                avbdFsAddSpatialImpulseWgsl(linkPtr, 11776u, lane, -undoLin, -undoAng);
                avbdFsAddSpatialImpulseWgsl(linkPtr, 14080u, lane, -undoLin, -undoAng);
                const float curSc = pxgArenaF(pBase + 360u);
                if (curSc > 1.0f)
                {
                    pxgArenaSetF(pBase + 360u, max(1.0f, curSc * keep));
                    pxgArenaSetU(pBase + 396u, curApp | 2u);
                }
            }
            pxgArenaSetF(rootProxyBase + 460u, clamp(pxgArenaF(rootProxyBase + 460u) * keep, 0.02f, 0.75f));
            needPullback = true;
        }
        else
        {
            if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.75f)
                pxgArenaSetF(rootProxyBase + 460u, min(0.75f, pxgArenaF(rootProxyBase + 460u) * 1.10f));
            if (treeReqWork > 1.0e-12f && treeRatio > 0.0f && treeRatio < 0.45f)
            {
                for (uint l = 0u; l < numLinks; ++l)
                {
                    const uint pBase = iter.artiProxies + (linkBase + l) * 544u;
                    const uint curApp = pxgArenaU(pBase + 396u);
                    if (pxgArenaU(pBase + 380u) == 0u || (curApp & 1u) == 0u)
                        continue;
                    const float linkRatio = asfloat(pxgArenaU(pBase + 492u));
                    if (linkRatio > 0.0f && linkRatio < 0.45f)
                    {
                        const float denom = max(max(linkRatio, treeRatio), 0.25f);
                        const float boost = clamp(1.0f / denom, 1.0f, 4.0f);
                        const float curSc = pxgArenaF(pBase + 360u);
                        const float newScale = min(128.0f, curSc * boost);
                        if (newScale > curSc * 1.05f)
                            anyBoosted = true;
                        if (newScale != curSc)
                        {
                            pxgArenaSetF(pBase + 360u, newScale);
                            pxgArenaSetU(pBase + 396u, curApp | 2u);
                        }
                    }
                }
            }
        }
    }
    else if (activeCount == 1u)
    {
        const uint l = singleLinkIdx;
        const uint pBase = iter.artiProxies + (linkBase + l) * 544u;
        const uint curApp = pxgArenaU(pBase + 396u);
        const bool hasWork = (singleLinkRatio >= -0.5f);
        const bool geomOvershoot = (singleLinkGeom > 0.0f);
        if (hasWork || geomOvershoot)
        {
            const float ratio = hasWork ? singleLinkRatio : 0.0f;
            const float curSc = pxgArenaF(pBase + 360u);
            if (ratio > 1.25f || geomOvershoot)
            {
                const float effectiveRatio = max(ratio, geomOvershoot ? singleLinkGeom : 1.0f);
                const float keep = clamp(0.85f / max(effectiveRatio, 1.25f), 0.02f, 0.80f);
                const float beta = 1.0f - keep;
                const PxgVec3 undoLin = -pxgArenaLdVec3(pBase + 512u) * beta;
                const PxgVec3 undoAng = -pxgArenaLdVec3(pBase + 528u) * beta;
                pxgArenaStVec3(pBase + 416u, pxgArenaLdVec3(pBase + 416u) + undoLin);
                pxgArenaStVec3(pBase + 432u, pxgArenaLdVec3(pBase + 432u) + undoAng);
                const uint linkPtr = artiLinksBase + l * 29184u;
                avbdFsAddSpatialImpulseWgsl(linkPtr, 11776u, lane, -undoLin, -undoAng);
                avbdFsAddSpatialImpulseWgsl(linkPtr, 14080u, lane, -undoLin, -undoAng);
                needPullback = true;
                const float newScale = max(0.25f, curSc * keep);
                if (newScale != curSc)
                {
                    pxgArenaSetF(pBase + 360u, newScale);
                    pxgArenaSetU(pBase + 396u, curApp | 2u);
                }
            }
            else if (ratio > 0.0f && ratio < 0.45f)
            {
                const float denom = max(ratio, 0.25f);
                const float boost = clamp(1.0f / denom, 1.0f, 4.0f);
                const float newScale = min(128.0f, curSc * boost);
                if (newScale > curSc * 1.05f)
                    anyBoosted = true;
                if (newScale != curSc)
                {
                    pxgArenaSetF(pBase + 360u, newScale);
                    pxgArenaSetU(pBase + 396u, curApp | 2u);
                }
            }
        }
    }

    if (anyBoosted && iter.artiAnyScaleBoosted != 0u)
        pxgArenaSetU(iter.artiAnyScaleBoosted, 1u);
    }
    avbdFsCommitStateDirtyWgsl(artiBlockBase + 7040u, lane, validBlock, needPullback, AVBD_ARTI_STATE_HAS_IMPULSES);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneSyncLaunch(
    uint sharedDesc,
    uint allowPoseSnap,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(iter.counters + 60u) != 0u)
        return;

    const uint linkSlot = dtid.x;
    if (linkSlot >= iter.totalArtiLinks)
        return;

    const uint pBase = iter.artiProxies + linkSlot * 544u;
    if (pxgArenaU(pBase + 380u) == 0u)
        return;

    const uint a = pxgArenaU(pBase + 428u);
    const uint l = pxgArenaU(pBase + 444u);
    const uint artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = pxgArenaU(artiDesc + 248u);
    const uint linkPtr = pxgArenaU(artiDesc + 136u) + (blockIdxArti * maxLinks + l) * 29184u;
    const uint b = iter.numRigidBodies + linkSlot;
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invDt2 = invDt * invDt;

    const uint bpBase = iter.bodiesPrimal + b * 64u;
    const uint bcBase = iter.bodiesCold + b * 112u;
    AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(bpBase);
    if (allowPoseSnap == 2u)
    {
        pxgArenaSetF(pBase + 360u, 1.0f);
        pxgArenaStVec3(pBase + 416u, pxgVec3Zero());
        pxgArenaStVec3(pBase + 432u, pxgVec3Zero());
    }
    avbdFsRefreshProxyMetricWgsl(pBase, bp, bcBase, invDt2);

    PxgVec3 vLin, vAng;
    avbdFsReadLinkVelWgsl(linkPtr, lane, vLin, vAng, iter.counters);
    pxgArenaStVec3(bcBase + 28u, vLin);
    pxgArenaStVec3(bcBase + 44u, vAng);

    const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
    const PxgVec3 fsPos = startPose.p + vLin * dt;
    const PxgQuat fsRot = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * startPose.q);
    pxgArenaStVec3(pBase + 384u, fsPos);
    pxgArenaStQuat(pBase + 400u, fsRot);
    bp.target = fsPos;
    bp.rotationTarget = fsRot;
    avbdStBodyPrimalWgsl(bpBase, bp);

    const PxgVec3 impL = pxgArenaLdVec3(pBase + 416u);
    const PxgVec3 impA = pxgArenaLdVec3(pBase + 432u);
    pxgArenaSetF(pBase + 336u, impL.x * invDt);
    pxgArenaSetF(pBase + 340u, impL.y * invDt);
    pxgArenaSetF(pBase + 344u, impL.z * invDt);
    pxgArenaSetF(pBase + 348u, impA.x * invDt);
    pxgArenaSetF(pBase + 352u, impA.y * invDt);
    pxgArenaSetF(pBase + 356u, impA.z * invDt);

    if (allowPoseSnap != 0u)
    {
        const uint lpBase = iter.livePoses + b * 32u;
        pxgArenaStVec3(lpBase + 0u, fsPos);
        pxgArenaStQuat(lpBase + 16u, fsRot);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneCommitLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(iter.counters + 60u) != 0u)
        return;
    if (jobs.count == 0u && iter.nbActiveArticulations == 0u &&
        pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;

    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = dtid.x;
    const uint effStride = max(128u, pxgGridDimX() * 128u);

    const uint artiDesc = iter.artiCoreDesc;
    const uint maxLinks = (artiDesc != 0u) ? pxgArenaU(artiDesc + 248u) : 0u;
    const uint linkBlocksBase = (artiDesc != 0u) ? pxgArenaU(artiDesc + 136u) : 0u;

    for (uint b = tid; b < iter.totalBodies; b += effStride)
    {
        if (b < iter.numRigidBodies)
        {
            if (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u && pxgArenaU(iter.bodiesCold + b * 112u + 104u) != 0u)
                avbdGenCommitCoupledBodyVelocityWgsl(iter, b, invDt);
        }
        else
        {
            const uint linkSlot = b - iter.numRigidBodies;
            const uint pBase = iter.artiProxies + linkSlot * 544u;
            const uint bcBase = iter.bodiesCold + b * 112u;
            const uint vBase = iter.velocities + b * 24u;
            if (pxgArenaU(pBase + 380u) != 0u && artiDesc != 0u)
            {
                const uint a = pxgArenaU(pBase + 428u);
                const uint l = pxgArenaU(pBase + 444u);
                const uint linkPtr = linkBlocksBase + ((a >> 5u) * maxLinks + l) * 29184u;
                PxgVec3 vLin, vAng;
                avbdFsReadLinkVelWgsl(linkPtr, a & 31u, vLin, vAng, iter.counters);
                pxgArenaStVec3(bcBase + 28u, vLin);
                pxgArenaStVec3(bcBase + 44u, vAng);
                pxgArenaStVec3(vBase + 0u, vLin);
                pxgArenaStVec3(vBase + 12u, vAng);
            }
            else
            {
                pxgArenaStVec3(vBase + 0u, pxgArenaLdVec3(bcBase + 28u));
                pxgArenaStVec3(vBase + 12u, pxgArenaLdVec3(bcBase + 44u));
            }
        }
    }
    for (uint jid = tid; jid < jobs.count; jid += effStride)
        avbdGenCommitJointWritebackWgsl(jobs, solverCoreDesc, iter, jid, dt);
}

// Non-cooperative Featherstone step kernels (WGSL)
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepRefloorLaunch(
    uint sharedDesc,
    uint jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.artiAnyScaleBoosted == 0u || pxgArenaU(iter.artiAnyScaleBoosted) == 0u ||
        pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED ||
        pxgArenaU(iter.counters + 60u) != 0u)
        return;

    const uint numRows = pxgArenaU(iter.counters + 0u);
    const float dt = iter.dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint r = tid; r < numRows; r += stride)
    {
        const AvbdRowPrimalVal rowP = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
        if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const uint bA = rowP.bodyA;
        const uint bB = rowP.bodyB;
        const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
            (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
            pxgArenaU(iter.artiProxies + (bA - iter.numRigidBodies) * 544u + 380u) != 0u);
        const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
            (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
            pxgArenaU(iter.artiProxies + (bB - iter.numRigidBodies) * 544u + 380u) != 0u);
        if (!aArtic && !bArtic)
            continue;

        AvbdDualVal dual = avbdLdDualWgsl(iter.duals + r * 32u);
        const float wN = avbdRowMobilityColdWgsl(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
        if (wN > 0.0f && dt > 0.0f)
            avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
        if (dual.force.x < 0.0f)
            avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
        avbdStDualWgsl(iter.duals + r * 32u, dual);
    }
    if (tid == 0u)
        pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepPrimalColorLaunch(
    uint sharedDesc,
    uint jobsPtr,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED ||
        pxgArenaU(iter.counters + 60u) != 0u)
        return;
    if (colorIdx >= pxgArenaU(jobs.state + 44u))
        return;

    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint cBegin = pxgArenaU(jobs.genColorOffsets + colorIdx * 4u);
    const uint cEnd = pxgArenaU(jobs.genColorOffsets + (colorIdx + 1u) * 4u);

    for (uint k = cBegin + tid; k < cEnd; k += stride)
    {
        const uint bodyId = pxgArenaU(jobs.genColorBodies + k * 4u);
        if (pxgArenaU(iter.bodiesCold + bodyId * 112u + 104u) == 0u)
            continue;
        if (!avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2))
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepPrimalTailLaunch(
    uint sharedDesc,
    uint jobsPtr,
    uint startColor,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED ||
        pxgArenaU(iter.counters + 60u) != 0u))
        return;

    const uint numColors = pxgWgUniform(pxgArenaU(jobs.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(jobs.state + 48u));
    if (pxgWgUniformB(startColor >= numColors && overflowCount == 0u))
        return;

    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    for (uint c = startColor; c < numColors; ++c)
    {
        const uint cBegin = pxgArenaU(jobs.genColorOffsets + c * 4u);
        const uint cEnd = pxgArenaU(jobs.genColorOffsets + (c + 1u) * 4u);
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
        {
            const uint bodyId = pxgArenaU(jobs.genColorBodies + k * 4u);
            if (pxgArenaU(iter.bodiesCold + bodyId * 112u + 104u) == 0u)
                continue;
            if (!avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();
    }
    if (overflowCount > 0u && tid == 0u)
    {
        for (uint k = 0u; k < overflowCount; ++k)
        {
            const uint bodyId = pxgArenaU(jobs.genOverflowBodies + k * 4u);
            if (pxgArenaU(iter.bodiesCold + bodyId * 112u + 104u) == 0u)
                continue;
            if (!avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepRefreshLaunch(
    uint sharedDesc,
    uint jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED ||
        pxgArenaU(iter.counters + 60u) != 0u)
        return;

    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    for (uint jid = tid; jid < jobs.count; jid += stride)
    {
        if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenRefreshJointWgsl<false, false>(jobs, iter, jid, dt, invDt))
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStepDualLaunch(
    uint sharedDesc,
    uint jobsPtr,
    uint isLastSweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED ||
        pxgArenaU(iter.counters + 60u) != 0u)
        return;

    const uint numRows = pxgArenaU(iter.counters + 0u);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint r = tid; r < numRows; r += stride)
    {
        const uint rFlags = pxgArenaU(iter.rowsPrimal + r * 128u + 72u);
        if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            continue;
        if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
            avbdUpdateDualRowWgsl(r, iter, dt);
        else if (isLastSweep != 0u)
            avbdFsSolveSelfContactWgsl(iter, r, dt, invDt);
    }
    for (uint jid = tid; jid < jobs.count; jid += stride)
    {
        if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenUpdateJointDualWgsl<false>(jobs, iter, jid, invH2))
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_NUMERICAL);
    }
}

void avbdFsRunStaticArtiLineSearchWgsl(
    uint b, uint pBase, PxgVec3 targetP, PxgQuat targetQ,
    uint cBegin, uint cEnd, PxgTransform pose, PxgVec3 dp, PxgVec3 dth,
    PxgVec3 gradLin, PxgVec3 gradAng, float initialEnergy,
    AvbdFullIterWgsl iter)
{
    float fraction = 1.0f;
    for (uint search = 0u; search < 4u; ++search)
    {
        PxgTransform cand = pose;
        avbdEmbedApplyDelta(cand, dp * fraction, dth * fraction);
        if (avbdTransformIsFinite(cand))
        {
            const PxgVec3 accDp = cand.p - pose.p;
            const PxgVec3 accDth = avbdEmbedAcceptedRotDisp(pose.q, cand.q);
            const float slope = pxgDot(gradLin, accDp) + pxgDot(gradAng, accDth);
            const PxgVec3 dpC = cand.p - targetP;
            const PxgVec3 dthC = avbdGpuQuatLogWorld(targetQ, cand.q);
            const float xc[6] = { dpC.x, dpC.y, dpC.z, dthC.x, dthC.y, dthC.z };
            float trialEnergy = 0.0f;
            for (uint rr = 0u; rr < 6u; ++rr)
            {
                float rs = 0.0f;
                for (uint cc = 0u; cc < 6u; ++cc)
                    rs += pxgArenaF(pBase + 252u + avbdSym6Idx(rr, cc) * 4u) * xc[cc];
                trialEnergy += 0.5f * xc[rr] * rs + xc[rr] * pxgArenaF(pBase + 336u + rr * 4u);
            }
            for (uint slot = cBegin; slot < cEnd; ++slot)
            {
                const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u);
                const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + rowIdx * 32u);
                const bool side = (row.bodyB == b);
                const PxgVec3 p0 = (!side)
                    ? (((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? cand.p : (cand.p + pxgQuatRotate(cand.q, row.normalArmA)))
                    : row.normalArmA;
                const PxgVec3 p1 = side
                    ? (((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? cand.p : (cand.p + pxgQuatRotate(cand.q, row.normalArmB)))
                    : row.normalArmB;
                const float cx = pxgDot(row.n, p0 - p1) + row.normalBias;
                trialEnergy += avbdEmbedBoundedRowEnergy(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
            }
            if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
            {
                const uint lpBase = iter.livePoses + b * 32u;
                pxgArenaStVec3(lpBase + 0u, cand.p);
                pxgArenaStQuat(lpBase + 16u, cand.q);
                return;
            }
        }
        fraction *= 0.5f;
    }
}

bool avbdFsSolveStaticArtiContactPrimalWgsl(
    uint b, uint pBase, PxgVec3 targetP, PxgQuat targetQ, bool poseAtTarget,
    uint cBegin, uint cEnd, AvbdFullIterWgsl iter)
{
    PxgTransform pose;
    if (poseAtTarget)
    {
        pose.p = targetP;
        pose.q = targetQ;
    }
    else
    {
        const uint lpBase = iter.livePoses + b * 32u;
        pose.p = pxgArenaLdVec3(lpBase + 0u);
        pose.q = pxgArenaLdQuat(lpBase + 16u);
    }

    float h[21];
    float rhs[6];
    float initialEnergy = 0.0f;
    if (poseAtTarget)
    {
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            for (uint cc = rr; cc < 6u; ++cc)
                h[avbdSymIdx(rr, cc)] = pxgArenaF(pBase + 252u + avbdSym6Idx(rr, cc) * 4u);
            rhs[rr] = -pxgArenaF(pBase + 336u + rr * 4u);
        }
    }
    else
    {
        const PxgVec3 dp0 = pose.p - targetP;
        const PxgVec3 dth0 = avbdGpuQuatLogWorld(targetQ, pose.q);
        const float x0[6] = { dp0.x, dp0.y, dp0.z, dth0.x, dth0.y, dth0.z };
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            float rowSum = 0.0f;
            for (uint cc = 0u; cc < 6u; ++cc)
            {
                const float mrc = pxgArenaF(pBase + 252u + avbdSym6Idx(rr, cc) * 4u);
                rowSum += mrc * x0[cc];
                if (cc >= rr)
                    h[avbdSymIdx(rr, cc)] = mrc;
            }
            const float fb = pxgArenaF(pBase + 336u + rr * 4u);
            rhs[rr] = -(fb + rowSum);
            initialEnergy += 0.5f * x0[rr] * rowSum + x0[rr] * fb;
        }
    }

    bool scalarObjective = true;
    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
        const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u);
        const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + rowIdx * 32u);
        const bool side = (row.bodyB == b);
        const uint other = side ? row.bodyA : row.bodyB;
        const bool zeroNArms = (row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
        const bool sameArms = (row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u;
        const bool hasFriction = (row.friction > 0.0f);
        const PxgVec3 t1 = hasFriction ? pxgCross(row.n, row.t0) : pxgVec3Zero();

        PxgVec3 otherP = pxgVec3Zero();
        PxgQuat otherQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        const bool hasOther = (other != PXG_MAX_U32);
        if (hasOther)
        {
            const uint opBase = iter.livePoses + other * 32u;
            otherP = pxgArenaLdVec3(opBase + 0u);
            otherQ = pxgArenaLdQuat(opBase + 16u);
        }

        PxgVec3 normalArm = pxgVec3Zero();
        PxgVec3 myNormalPt = pose.p;
        PxgVec3 otherNormalPt;
        if (zeroNArms)
        {
            otherNormalPt = (hasOther && other != 0u) ? otherP : (side ? row.normalArmA : row.normalArmB);
        }
        else
        {
            normalArm = pxgQuatRotate(pose.q, side ? row.normalArmB : row.normalArmA);
            myNormalPt = pose.p + normalArm;
            const PxgVec3 otherLocalNArm = side ? row.normalArmA : row.normalArmB;
            otherNormalPt = hasOther ? (otherP + pxgQuatRotate(otherQ, otherLocalNArm)) : otherLocalNArm;
        }

        const PxgVec3 nDiff = side ? (otherNormalPt - myNormalPt) : (myNormalPt - otherNormalPt);
        PxgVec3 tangentArm = normalArm;
        PxgVec3 coord = pxgVec3(pxgDot(row.n, nDiff) + row.normalBias, 0.0f, 0.0f);
        if (hasFriction)
        {
            scalarObjective = false;
            if (sameArms)
            {
                coord.y = pxgDot(row.t0, nDiff) + row.tangentBias0;
                coord.z = pxgDot(t1, nDiff) + row.tangentBias1;
            }
            else
            {
                tangentArm = pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
                const PxgVec3 myTPt = pose.p + tangentArm;
                const PxgVec3 otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
                const PxgVec3 otherTPt = hasOther ? (otherP + pxgQuatRotate(otherQ, otherLocalTArm)) : otherLocalTArm;
                const PxgVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
                coord.y = pxgDot(row.t0, tDiff) + row.tangentBias0;
                coord.z = pxgDot(t1, tDiff) + row.tangentBias1;
            }
        }
        else if (scalarObjective)
        {
            initialEnergy += avbdEmbedBoundedRowEnergy(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
        }

        bool stick = false;
        const PxgVec3 f = avbdRowForceWgsl(row, dual, coord, stick);
        const PxgVec3 vn = side ? -row.n : row.n;
        if (!(f.x < 0.0f))
        {
            if (zeroNArms)
                avbdAccumPrimalRow3Wgsl(h, rhs, vn, dual.penalty.x, 0.0f);
            else
                avbdAccumPrimalRow6Wgsl(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
            continue;
        }
        if (zeroNArms)
            avbdAccumPrimalRow3Wgsl(h, rhs, vn, dual.penalty.x, f.x);
        else
            avbdAccumPrimalRow6Wgsl(h, rhs, vn, normalArm, dual.penalty.x, f.x);

        if (hasFriction)
        {
            const PxgVec3 vt0 = side ? -row.t0 : row.t0;
            const PxgVec3 vt1 = side ? -t1 : t1;
            avbdAccumPrimalRow6Wgsl(h, rhs, vt0, tangentArm, dual.penalty.y, f.y);
            avbdAccumPrimalRow6Wgsl(h, rhs, vt1, tangentArm, dual.penalty.z, f.z);
        }
    }

    const PxgVec3 gradLin = pxgVec3(-rhs[0], -rhs[1], -rhs[2]);
    const PxgVec3 gradAng = pxgVec3(-rhs[3], -rhs[4], -rhs[5]);
    float x[6];
    if (!avbdEmbedLdlt6(h, rhs, 0u, x))
        return false;

    PxgVec3 dp = pxgVec3(x[0], x[1], x[2]);
    PxgVec3 dth = pxgVec3(x[3], x[4], x[5]);
    const float angMag = sqrt(pxgDot(dth, dth));
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
    {
        const float sc = AVBD_EMBED_MAX_ROT_STEP / angMag;
        dp = dp * sc;
        dth = dth * sc;
    }

    if (scalarObjective)
    {
        avbdFsRunStaticArtiLineSearchWgsl(b, pBase, targetP, targetQ, cBegin, cEnd, pose, dp, dth, gradLin, gradAng, initialEnergy, iter);
        return true;
    }

    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    const uint lpBase = iter.livePoses + b * 32u;
    pxgArenaStVec3(lpBase + 0u, pose.p);
    pxgArenaStQuat(lpBase + 16u, pose.q);
    return true;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFeatherstoneStaticStepHarvestLaunch(
    uint sharedDesc,
    uint doSyncFirst,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(iter.counters + 60u) != 0u)
        return;

    const uint linkSlot = dtid.x;
    if (linkSlot == 0u && iter.artiAnyScaleBoosted != 0u)
        pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);
    if (linkSlot >= iter.totalArtiLinks)
        return;

    const uint b = iter.numRigidBodies + linkSlot;
    const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
    const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
    const uint pBase = iter.artiProxies + linkSlot * 544u;

    if (doSyncFirst == 0u && cBegin < cEnd)
    {
        for (uint s = cBegin; s < cEnd; ++s)
        {
            const uint r = pxgArenaU(iter.bodyRowIndices + s * 4u);
            pxgArenaAtomicOr(iter.rowsPrimal + r * 128u + 72u, AVBD_GPU_ROW_COUPLED_JOINT);
        }
    }

    if (cBegin == cEnd || pxgArenaU(pBase + 380u) == 0u)
    {
        pxgArenaSetU(pBase + 396u, 0u);
        return;
    }

    const uint a = pxgArenaU(pBase + 428u);
    const uint l = pxgArenaU(pBase + 444u);
    const uint artiDesc = iter.artiCoreDesc;
    const uint blockIdxArti = a >> 5u;
    const uint lane = a & 31u;
    const uint maxLinks = pxgArenaU(artiDesc + 248u);
    const uint artiBlockBase = pxgArenaU(artiDesc + 128u) + blockIdxArti * 7168u;
    const uint linkPtr = pxgArenaU(artiDesc + 136u) + (blockIdxArti * maxLinks + l) * 29184u;
    const uint linkBase = pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const float omega = pxgArenaF(iter.artiProxies + linkBase * 544u + 460u);

    PxgVec3 targetP;
    PxgQuat targetQ;
    if (doSyncFirst != 0u)
    {
        const bool scaleChanged = (pxgArenaU(pBase + 396u) & 2u) != 0u;
        const uint bcBase = iter.bodiesCold + b * 112u;
        const uint bpBase = iter.bodiesPrimal + b * 64u;
        PxgVec3 vLin, vAng;
        avbdFsReadLinkVelWgsl(linkPtr, lane, vLin, vAng, iter.counters);
        pxgArenaStVec3(bcBase + 28u, vLin);
        pxgArenaStVec3(bcBase + 44u, vAng);

        const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
        targetP = startPose.p + vLin * dt;
        targetQ = avbdQuatNormalized(avbdGpuExpWorldQuat(vAng * dt) * startPose.q);
        pxgArenaStVec3(pBase + 384u, targetP);
        pxgArenaStQuat(pBase + 400u, targetQ);

        if (scaleChanged)
        {
            AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(bpBase);
            avbdFsRefreshProxyMetricWgsl(pBase, bp, bcBase, invH2);
            bp.target = targetP;
            bp.rotationTarget = targetQ;
            avbdStBodyPrimalWgsl(bpBase, bp);
        }
        else
        {
            pxgArenaStVec3(bpBase + 0u, targetP);
            pxgArenaStQuat(bpBase + 16u, targetQ);
        }

        const PxgVec3 impL = pxgArenaLdVec3(pBase + 416u);
        const PxgVec3 impA = pxgArenaLdVec3(pBase + 432u);
        pxgArenaSetF(pBase + 336u, impL.x * invDt);
        pxgArenaSetF(pBase + 340u, impL.y * invDt);
        pxgArenaSetF(pBase + 344u, impL.z * invDt);
        pxgArenaSetF(pBase + 348u, impA.x * invDt);
        pxgArenaSetF(pBase + 352u, impA.y * invDt);
        pxgArenaSetF(pBase + 356u, impA.z * invDt);

        const uint lpBase = iter.livePoses + b * 32u;
        pxgArenaStVec3(lpBase + 0u, targetP);
        pxgArenaStQuat(lpBase + 16u, targetQ);

        if (scaleChanged)
        {
            for (uint s = cBegin; s < cEnd; ++s)
            {
                const uint r = pxgArenaU(iter.bodyRowIndices + s * 4u);
                const AvbdRowPrimalVal rowP = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
                AvbdDualVal dual = avbdLdDualWgsl(iter.duals + r * 32u);
                const float wN = avbdRowMobilityColdWgsl(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
                if (wN > 0.0f && dt > 0.0f)
                    avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
                if (dual.force.x < 0.0f)
                    avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, rowP, pxgCross(rowP.n, rowP.t0), dt, dual);
                avbdStDualWgsl(iter.duals + r * 32u, dual);
            }
        }
    }
    else
    {
        targetP = pxgArenaLdVec3(pBase + 384u);
        targetQ = pxgArenaLdQuat(pBase + 400u);
    }

    if (!avbdFsSolveStaticArtiContactPrimalWgsl(b, pBase, targetP, targetQ, doSyncFirst != 0u, cBegin, cEnd, iter))
    {
        pxgArenaAtomicOr(iter.counters + 60u, AVBD_FAULT_NUMERICAL);
        return;
    }
    for (uint s = cBegin; s < cEnd; ++s)
        avbdUpdateDualRowWgsl(pxgArenaU(iter.bodyRowIndices + s * 4u), iter, dt);

    const uint lpBase = iter.livePoses + b * 32u;
    const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
    const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
    const PxgVec3 fsPos = pxgArenaLdVec3(pBase + 384u);
    const PxgQuat fsRot = pxgArenaLdQuat(pBase + 400u);
    const PxgVec3 dp = lpP - fsPos;
    const PxgVec3 dth = avbdGpuQuatLogWorld(fsRot, lpQ);
    const float dx[6] = { dp.x, dp.y, dp.z, dth.x, dth.y, dth.z };
    const float coeff = omega * pxgArenaF(pBase + 360u) * invDt;
    float dJ[6];
    for (uint r = 0u; r < 6u; ++r)
    {
        float sum = 0.0f;
        for (uint c = 0u; c < 6u; ++c)
            sum += pxgArenaF(pBase + 168u + avbdSym6Idx(r, c) * 4u) * dx[c];
        dJ[r] = sum * coeff;
    }

    const PxgVec3 dJLin = pxgVec3(dJ[0], dJ[1], dJ[2]);
    const PxgVec3 dJAng = pxgVec3(dJ[3], dJ[4], dJ[5]);
    const bool nonZero = avbdIsFiniteV3(dJLin) && avbdIsFiniteV3(dJAng) &&
        (pxgDot(dJLin, dJLin) + pxgDot(dJAng, dJAng) > 1.0e-18f);

    pxgArenaStVec3(pBase + 448u, fsPos);
    pxgArenaStQuat(pBase + 464u, fsRot);
    pxgArenaStVec3(pBase + 480u, dp);
    pxgArenaStVec3(pBase + 496u, dth);
    pxgArenaStVec3(pBase + 512u, nonZero ? dJLin : pxgVec3Zero());
    pxgArenaStVec3(pBase + 528u, nonZero ? dJAng : pxgVec3Zero());
    pxgArenaSetU(pBase + 396u, nonZero ? 1u : 0u);

    if (nonZero)
    {
        pxgArenaStVec3(pBase + 416u, pxgArenaLdVec3(pBase + 416u) + dJLin);
        pxgArenaStVec3(pBase + 432u, pxgArenaLdVec3(pBase + 432u) + dJAng);
        avbdFsAddSpatialImpulseWgsl(linkPtr, 11776u, lane, -dJLin, -dJAng);
        avbdFsAddSpatialImpulseWgsl(linkPtr, 14080u, lane, -dJLin, -dJAng);
        pxgArenaAtomicOr(artiBlockBase + 7040u + (lane & ~3u), AVBD_ARTI_STATE_HAS_IMPULSES << ((lane & 3u) * 8u));
    }
}

void avbdFsSelfLoopsWgsl<let kPrepare : bool>(
    AvbdFullIterWgsl iter, AvbdProgramWgsl jobs, float invDt, uint tid)
{
    avbdFsSelfLoopsRangeWgsl<kPrepare>(iter, jobs, invDt, tid, 0u, pxgWgUniform(iter.nbActiveArticulations));
}

// ===========================================================================
// Multi-Workgroup Featherstone Init & Step Helpers (WGSL)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsInitPrepLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint gIdx = gid.x * 128u + tid;
    const uint numRows = pxgArenaU(iter.counters + 0u);
    if (jobs.artiExtJointCount != 0u && numRows > 0u)
    {
        for (uint r = gIdx; r < numRows; r += totalThreads)
        {
            const uint rBase = iter.rowsPrimal + r * 128u;
            const uint rFlags = pxgArenaU(rBase + 72u);
            const uint bA = pxgArenaU(rBase + 64u);
            const uint bB = pxgArenaU(rBase + 68u);
            if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u &&
                bA >= iter.numRigidBodies && bB >= iter.numRigidBodies &&
                bA < iter.totalBodies && bB < iter.totalBodies)
            {
                const uint a = pxgArenaU(iter.artiLinkOwner + (bA - iter.numRigidBodies) * 4u) >> 16u;
                if (a == (pxgArenaU(iter.artiLinkOwner + (bB - iter.numRigidBodies) * 4u) >> 16u) &&
                    pxgArenaU(jobs.bodyGroupId + (iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u)) * 4u) != PXG_MAX_U32)
                    avbdFsPrepareSelfContactWgsl(iter, r);
            }
        }
    }
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenRefreshJointWgsl<false, true>(jobs, iter, jid, iter.dt, iter.invDtF32))
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsSelfLoopsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint isPrepare,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint startArti = pxgWgUniform(gid.x * 4u);
    const uint endArti = pxgWgUniform(min(iter.nbActiveArticulations, startArti + 4u));
    if (pxgWgUniformB(isPrepare != 0u))
        avbdFsSelfLoopsRangeWgsl<true>(iter, jobs, iter.invDtF32, tid, startArti, endArti);
    else
        avbdFsSelfLoopsRangeWgsl<false>(iter, jobs, iter.invDtF32, tid, startArti, endArti);
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsScaleBoostLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u)
        return;
    if (iter.artiAnyScaleBoosted == 0u || pxgArenaU(iter.artiAnyScaleBoosted) == 0u)
        return;
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const AvbdRowPrimalVal rowP = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
    if ((rowP.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
        return;
    const uint bA = rowP.bodyA;
    const uint bB = rowP.bodyB;
    const bool aArtic = (bA != PXG_MAX_U32 && bA >= iter.numRigidBodies &&
        (bA - iter.numRigidBodies) < iter.totalArtiLinks &&
        pxgArenaU(iter.artiProxies + (bA - iter.numRigidBodies) * 544u + 380u) != 0u);
    const bool bArtic = (bB != PXG_MAX_U32 && bB >= iter.numRigidBodies &&
        (bB - iter.numRigidBodies) < iter.totalArtiLinks &&
        pxgArenaU(iter.artiProxies + (bB - iter.numRigidBodies) * 544u + 380u) != 0u);
    if (!aArtic && !bArtic)
        return;
    AvbdDualVal dual = avbdLdDualWgsl(iter.duals + r * 32u);
    const float wN = avbdRowMobilityColdWgsl(iter.bodiesCold, iter.livePoses, rowP, rowP.n, false);
    if (wN > 0.0f && iter.dt > 0.0f)
        avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * iter.dt * iter.dt));
    if (dual.force.x < 0.0f)
        avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, rowP, pxgCross(rowP.n, rowP.t0), iter.dt, dual);
    avbdStDualWgsl(iter.duals + r * 32u, dual);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuFsUpdateDualsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint isLastSweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED))
        return;
    const uint tid = gtid.x;
    const uint gIdx = gid.x * 128u + tid;
    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
    {
        if (gIdx == 0u)
            avbdGenReportRejectThread0Wgsl(jobs, iter);
        return;
    }
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    if (gIdx == 0u && iter.artiAnyScaleBoosted != 0u)
        pxgArenaSetU(iter.artiAnyScaleBoosted, 0u);
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const float invH2 = iter.invDtF32 * iter.invDtF32;
    for (uint r = gIdx; r < numRows; r += totalThreads)
    {
        const uint rFlags = pxgArenaU(iter.rowsPrimal + r * 128u + 72u);
        if ((rFlags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            continue;
        if ((rFlags & AVBD_GPU_ROW_FS_SELF) == 0u)
            avbdUpdateDualRowWgsl(r, iter, iter.dt);
        else if (isLastSweep != 0u)
            avbdFsSolveSelfContactWgsl(iter, r, iter.dt, iter.invDtF32);
    }
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u &&
            !avbdGenUpdateJointDualWgsl<false>(jobs, iter, jid, invH2))
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
    }
    avbdWgFaultFlush(iter.counters, tid);
}

#endif // PXG_WGSL
#endif // PXG_SOLVER_AVBD_FEATHERSTONE_SLANG_H
