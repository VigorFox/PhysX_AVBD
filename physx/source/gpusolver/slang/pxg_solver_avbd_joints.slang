// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of GPU AVBD joint & maximal-articulation kernels:
//   * avbdGpuJointSetupCoopLaunch
//   * avbdGpuActivePairs            (Mode A: disjoint 2-body fixed/spherical pairs)
//   * avbdGpuCoupledJointCoopLaunch (Mode B: guarded stub; Slang Setup routes coupled -> Mode C)
//   * avbdGpuGeneralJointCoopLaunch (Mode C: universal colored D6 / CPU-prepped / articulation / contact AVBD)
//   * avbdGpuPreIntegrateArticulationsLaunch
//   * avbdGpuIntegrateArticulationsLaunch
// Also exports shared avbdGen* helpers reused by pxg_solver_avbd_featherstone.slang.
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL).

#ifndef PXG_SOLVER_AVBD_JOINTS_SLANG_H
#define PXG_SOLVER_AVBD_JOINTS_SLANG_H

static const uint AVBD_ARTI_JOINT_FIX = 0u;
static const uint AVBD_ARTI_JOINT_PRISMATIC = 1u;
static const uint AVBD_ARTI_JOINT_REVOLUTE = 2u;
static const uint AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED = 3u;
static const uint AVBD_ARTI_JOINT_SPHERICAL = 4u;

static const uint AVBD_ARTI_MOTION_LOCKED = 0u;
static const uint AVBD_ARTI_MOTION_LIMITED = 1u;
static const uint AVBD_ARTI_MOTION_FREE = 2u;

static const uint AVBD_ARTI_DRIVE_FORCE = 0u;
static const uint AVBD_ARTI_DRIVE_ACCELERATION = 1u;
static const uint AVBD_ARTI_DRIVE_NONE = 2u;

static const uint AVBD_ARTI_AXIS_X = 3u;
static const uint AVBD_ARTI_AXIS_COUNT = 6u;

static const uint AVBD_ARTI_FLAG_FIX_BASE = 1u;

static const uint AVBD_ARTI_DIRTY_POSITIONS = 1u << 1;
static const uint AVBD_ARTI_DIRTY_VELOCITIES = 1u << 2;
static const uint AVBD_ARTI_DIRTY_ROOT_TRANSFORM = 1u << 4;
static const uint AVBD_ARTI_DIRTY_ROOT_VELOCITIES = 1u << 5;

static const uint AVBD_ARTI_STATE_HAS_IMPULSES = 1u << 1;

static const uint AVBD_BODY_ACTIVATE_THIS_FRAME = 1u << 3;
static const uint AVBD_BODY_DEACTIVATE_THIS_FRAME = 1u << 4;

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

AvbdDf64 avbdDf64Neg(AvbdDf64 a)
{
    AvbdDf64 r;
    r.hi = -a.hi;
    r.lo = -a.lo;
    return r;
}

AvbdDf64 avbdDf64Abs(AvbdDf64 a)
{
    return (a.hi < 0.0f || (a.hi == 0.0f && a.lo < 0.0f)) ? avbdDf64Neg(a) : a;
}

AvbdDf64 avbdDf64Sqrt(AvbdDf64 a)
{
    const float v = a.hi + a.lo;
    if (!(v > 0.0f))
        return avbdDf64(0.0f);
    const float x = sqrt(v);
    const AvbdDf64 xdf = avbdDf64(x);
    const AvbdDf64 err = avbdDf64Sub(a, avbdDf64TwoProd(x, x));
    return avbdDf64Add(xdf, avbdDf64((err.hi + err.lo) / (2.0f * x)));
}

AvbdDf64 avbdDf64Dot3(PxgVec3 a, PxgVec3 b)
{
    AvbdDf64 s = avbdDf64TwoProd(a.x, b.x);
    s = avbdDf64Add(s, avbdDf64TwoProd(a.y, b.y));
    s = avbdDf64Add(s, avbdDf64TwoProd(a.z, b.z));
    return s;
}

PxgVec3 avbdGpuQuatLogWorld(PxgQuat q0, PxgQuat q1)
{
    PxgQuat qerr = q1 * pxgQuatConjugate(q0);
    if (qerr.w < 0.0f)
        qerr = -qerr;
    const float w = clamp(qerr.w, -1.0f, 1.0f);
    const float s = sqrt(max(0.0f, 1.0f - w * w));
    if (s <= 1.0e-6f)
        return pxgVec3Zero();
    return pxgVec3(qerr.x, qerr.y, qerr.z) * (2.0f * atan2(s, w) / s);
}

PxgQuat avbdGpuExpWorldQuat(PxgVec3 dth)
{
    const float angle = sqrt(pxgDot(dth, dth));
    if (angle <= 1.0e-8f)
        return avbdQuatNormalized(pxgQuat(0.5f * dth.x, 0.5f * dth.y, 0.5f * dth.z, 1.0f));
    const float halfA = 0.5f * angle;
    const float s = sin(halfA) / angle;
    return avbdQuatNormalized(pxgQuat(dth.x * s, dth.y * s, dth.z * s, cos(halfA)));
}

float avbdGenWarmLambda(float previous)
{
    return previous * AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL;
}

float avbdGenWarmRho(float previous)
{
    return clamp(previous * AVBD_JOINT_GAMMA_VAL, AVBD_JOINT_RHO_INIT, AVBD_JOINT_RHO_MAX_VAL);
}

float avbdGenArticUnwrap(float angle, float refVal)
{
    const float twoPi = 6.28318530717958647692f;
    return angle + twoPi * floor((refVal - angle) * (1.0f / twoPi) + 0.5f);
}

float avbdGenWrapPi(float angle)
{
    const float twoPi = 6.28318530717958647692f;
    return angle - twoPi * floor(angle * (1.0f / twoPi) + 0.5f);
}

bool avbdJointAngularCoordinate(PxgQuat frameA, PxgQuat frameB, uint component, out float C, out PxgVec3 gradient)
{
    C = 0.0f;
    gradient = pxgVec3Zero();
    PxgQuat rel = pxgQuatConjugate(frameA) * frameB;
    if (rel.w < 0.0f)
        rel = -rel;
    float u = 0.0f;
    float v = 0.0f;
    PxgVec3 du = pxgVec3Zero();
    PxgVec3 dv = pxgVec3Zero();
    float duw = 0.0f;
    float dvw = 0.0f;
    if (component == 0u)
    {
        u = rel.x;
        v = rel.w;
        du = pxgVec3(1.0f, 0.0f, 0.0f);
        duw = 0.0f;
        dv = pxgVec3Zero();
        dvw = 1.0f;
    }
    else
    {
        v = rel.w * rel.w + rel.x * rel.x;
        dv = pxgVec3(2.0f * rel.x, 0.0f, 0.0f);
        dvw = 2.0f * rel.w;
        if (component == 1u)
        {
            u = rel.w * rel.y - rel.x * rel.z;
            du = pxgVec3(-rel.z, rel.w, -rel.x);
            duw = rel.y;
        }
        else
        {
            u = rel.w * rel.z + rel.x * rel.y;
            du = pxgVec3(rel.y, rel.x, rel.w);
            duw = rel.z;
        }
    }
    const float denom = u * u + v * v;
    if (denom <= 1.0e-16f)
        return false;
    C = 2.0f * atan2(u, v);
    const PxgVec3 g = (du * v - dv * u) * (2.0f / denom);
    const float gw = (duw * v - dvw * u) * (2.0f / denom);
    const PxgVec3 imag = pxgVec3(rel.x, rel.y, rel.z);
    gradient = pxgQuatRotate(frameA, (g * rel.w + pxgCross(imag, g) - imag * gw) * 0.5f);
    return avbdIsFiniteF(C) && avbdIsFiniteV3(gradient);
}

bool avbdGenArticFrameAxis(
    PxgTransform FA, PxgTransform FB, PxgVec3 parentPos, PxgVec3 childPos,
    bool allLinearLocked, uint axis,
    out PxgVec3 jLinA, out PxgVec3 jAngA, out PxgVec3 jLinB, out PxgVec3 jAngB, out float C)
{
    jLinA = pxgVec3Zero();
    jAngA = pxgVec3Zero();
    jLinB = pxgVec3Zero();
    jAngB = pxgVec3Zero();
    C = 0.0f;
    if (axis >= AVBD_ARTI_AXIS_X)
    {
        const uint comp = axis - AVBD_ARTI_AXIS_X;
        const PxgVec3 local = pxgVec3(comp == 0u ? 1.0f : 0.0f, comp == 1u ? 1.0f : 0.0f, comp == 2u ? 1.0f : 0.0f);
        const PxgVec3 worldAxis = allLinearLocked ? local : pxgQuatRotate(FA.q, local);
        if (pxgDot(worldAxis, worldAxis) < 1.0e-16f)
            return false;
        const PxgVec3 d = FB.p - FA.p;
        C = pxgDot(d, worldAxis);
        const PxgVec3 rA = FA.p - parentPos;
        const PxgVec3 rB = FB.p - childPos;
        jLinA = -worldAxis;
        jAngA = pxgCross(rA, -worldAxis);
        if (!allLinearLocked)
            jAngA = jAngA + pxgCross(worldAxis, d);
        jLinB = worldAxis;
        jAngB = pxgCross(rB, worldAxis);
        return avbdIsFiniteF(C) && avbdIsFiniteV3(worldAxis);
    }
    PxgVec3 grad = pxgVec3Zero();
    if (!avbdJointAngularCoordinate(FA.q, FB.q, axis, C, grad))
        return false;
    jAngA = -grad;
    jAngB = grad;
    return avbdIsFiniteF(C) && avbdIsFiniteV3(grad);
}

void avbdArtiComputeMotionCol(
    uint jointType, PxgTransform childPose, uint axisIdx,
    out PxgVec3 colTop, out PxgVec3 colBottom)
{
    colTop = pxgVec3Zero();
    colBottom = pxgVec3Zero();
    const PxgVec3 childOffset = -childPose.p;
    const PxgVec3 axTop = pxgVec3(axisIdx == 0u ? 1.0f : 0.0f, axisIdx == 1u ? 1.0f : 0.0f, axisIdx == 2u ? 1.0f : 0.0f);
    const PxgVec3 axBot = pxgVec3(axisIdx == 3u ? 1.0f : 0.0f, axisIdx == 4u ? 1.0f : 0.0f, axisIdx == 5u ? 1.0f : 0.0f);
    if (jointType == AVBD_ARTI_JOINT_PRISMATIC)
    {
        PxgVec3 u = pxgQuatRotate(childPose.q, axBot);
        const float m = sqrt(pxgDot(u, u));
        if (m > 0.0f) u = u * (1.0f / m);
        colTop = pxgVec3Zero();
        colBottom = u;
    }
    else if (jointType == AVBD_ARTI_JOINT_REVOLUTE || jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED || jointType == AVBD_ARTI_JOINT_SPHERICAL)
    {
        PxgVec3 u = pxgQuatRotate(childPose.q, axTop);
        const float m = sqrt(pxgDot(u, u));
        if (m > 0.0f) u = u * (1.0f / m);
        colTop = u;
        colBottom = pxgCross(u, childOffset);
    }
}

void avbdPairPoseVelocity(PxgVec3 p, PxgVec3 pStart, PxgQuat q, PxgQuat qStart, float invH, out PxgVec3 lin, out PxgVec3 ang)
{
    lin = (p - pStart) * invH;
    const PxgQuat diff = (q - qStart) * pxgQuatConjugate(qStart);
    const float qd = q.x * qStart.x + q.y * qStart.y + q.z * qStart.z + q.w * qStart.w;
    const float scale = (abs(qd) > 1.0e-12f) ? ((2.0f * invH) / qd) : 0.0f;
    ang = pxgVec3(diff.x, diff.y, diff.z) * scale;
}

bool avbdRetractStored(inout PxgVec3 p, inout PxgQuat q, PxgVec3 dp, PxgVec3 theta)
{
    const PxgVec3 oldP = p;
    p = p + dp;
    const PxgQuat dq = pxgQuat(theta.x * 0.5f, theta.y * 0.5f, theta.z * 0.5f, 0.0f);
    const PxgQuat raw = q + dq * q;
    if (avbdQuatEq(raw, q))
        return !avbdVec3Eq(p, oldP);
    q = avbdQuatNormalized(raw);
    return true;
}

PxgVec3 avbdAngularWork(PxgQuat a, PxgQuat b)
{
    const float w = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    const PxgQuat d = (b - a) * pxgQuatConjugate(a);
    const PxgVec3 v = pxgVec3(d.x, d.y, d.z);
    const float s = sqrt(pxgDot(v, v));
    if (s == 0.0f)
        return pxgVec3Zero();
    return v * (((w < 0.0f) ? -2.0f : 2.0f) * atan2(s, abs(w)) / s);
}

bool avbdPairFactor3(inout float a[9])
{
    for (uint i = 0u; i < 3u; ++i)
    {
        for (uint j = 0u; j <= i; ++j)
        {
            float v = a[i * 3u + j];
            for (uint k = 0u; k < j; ++k)
                v -= a[i * 3u + k] * a[j * 3u + k];
            if (i == j)
            {
                if (!(v > 0.0f) || !avbdIsFiniteF(v))
                    return false;
                a[i * 3u + j] = 1.0f / sqrt(v);
            }
            else
            {
                a[i * 3u + j] = v * a[j * 3u + j];
            }
        }
    }
    return true;
}

void avbdPairLower3(float L[9], inout float x0, inout float x1, inout float x2)
{
    x0 = x0 * L[0];
    x1 = (x1 - L[3] * x0) * L[4];
    x2 = (x2 - L[6] * x0 - L[7] * x1) * L[8];
}

void avbdPairUpper3(float L[9], inout float x0, inout float x1, inout float x2)
{
    x2 = x2 * L[8];
    x1 = (x1 - L[7] * x2) * L[4];
    x0 = (x0 - L[3] * x1 - L[6] * x2) * L[0];
}

void avbdPairBacksolve3(float a[9], inout float b0, inout float b1, inout float b2)
{
    avbdPairLower3(a, b0, b1, b2);
    avbdPairUpper3(a, b0, b1, b2);
}

bool avbdPairFactorN(inout float a[36], uint n)
{
    for (uint i = 0u; i < n; ++i)
    {
        for (uint j = 0u; j <= i; ++j)
        {
            float v = a[i * 6u + j];
            for (uint k = 0u; k < j; ++k)
                v -= a[i * 6u + k] * a[j * 6u + k];
            if (i == j)
            {
                if (!(v > 0.0f) || !avbdIsFiniteF(v))
                    return false;
                a[i * 6u + j] = 1.0f / sqrt(v);
            }
            else
            {
                a[i * 6u + j] = v * a[j * 6u + j];
            }
        }
    }
    return true;
}

void avbdPairBacksolveN(float a[36], inout float b[6], uint n)
{
    for (uint i = 0u; i < n; ++i)
    {
        float v = b[i];
        for (uint j = 0u; j < i; ++j)
            v -= a[i * 6u + j] * b[j];
        b[i] = v * a[i * 6u + i];
    }
    for (int i = int(n) - 1; i >= 0; --i)
    {
        const uint ui = uint(i);
        float v = b[ui];
        for (uint j = ui + 1u; j < n; ++j)
            v -= a[j * 6u + ui] * b[j];
        b[ui] = v * a[ui * 6u + ui];
    }
}

struct AvbdModeAEndpoint
{
    PxgVec3 p;
    PxgVec3 pHat;
    PxgVec3 pStart;
    PxgVec3 invInertia;
    PxgQuat q;
    PxgQuat qStart;
    PxgQuat qHat;
    float invMass;
    float massInvH2;
    float i00, i11, i22, i01, i02, i12;
};

struct AvbdModeARows
{
    PxgVec3 jLinA[6];
    PxgVec3 jAngA[6];
    PxgVec3 jAngB[6];
    float error[6];
    float lambda[6];
    float rho[6];
};

PxgMat33 avbdModeAInertiaMat(AvbdModeAEndpoint e)
{
    return pxgMat33(
        pxgVec3(e.i00, e.i01, e.i02),
        pxgVec3(e.i01, e.i11, e.i12),
        pxgVec3(e.i02, e.i12, e.i22));
}

float avbdModeAHardPenalty(bool pointLock, float rowRho,
    PxgVec3 jLinA, PxgVec3 jAngA, PxgVec3 jLinB, PxgVec3 jAngB,
    AvbdModeAEndpoint a, AvbdModeAEndpoint b, float invH2, out float dualStep)
{
    dualStep = rowRho;
    if (pointLock)
    {
        float minM = PXG_MAX_F32;
        float maxM = 0.0f;
        if (a.invMass > 0.0f) { const float m = 1.0f / a.invMass; minM = min(minM, m); maxM = max(maxM, m); }
        if (b.invMass > 0.0f) { const float m = 1.0f / b.invMass; minM = min(minM, m); maxM = max(maxM, m); }
        if (maxM > 0.0f)
        {
            const float massH2 = minM * invH2;
            dualStep = min(massH2, rowRho * (rowRho / (rowRho + massH2)));
            return max(rowRho, maxM * invH2);
        }
    }
    const float mob =
        avbdEmbedScaledEndpointMobility(a.invMass, a.invInertia, a.qStart, jLinA, jAngA, 1.0f, 1.0f) +
        avbdEmbedScaledEndpointMobility(b.invMass, b.invInertia, b.qStart, jLinB, jAngB, 1.0f, 1.0f);
    float pen = rowRho;
    if (avbdIsFiniteF(mob) && mob > 1.0e-12f)
    {
        const float massH2 = invH2 / mob;
        if (avbdIsFiniteF(massH2) && massH2 > 0.0f)
            pen = max(rowRho, massH2);
    }
    dualStep = pen;
    return pen;
}

bool avbdModeABuildGeometry(
    uint N, bool doDual, PxgTransform anchor0, PxgTransform anchor1, PxgVec3 distance,
    AvbdModeAEndpoint a, AvbdModeAEndpoint b,
    inout float hLam[6], inout float hRho[6],
    out AvbdModeARows rows, out PxgVec3 outForce, out PxgVec3 outTorque,
    float dt, float invH2)
{
    for (uint i = 0u; i < 6u; ++i)
    {
        rows.jLinA[i] = pxgVec3Zero();
        rows.jAngA[i] = pxgVec3Zero();
        rows.jAngB[i] = pxgVec3Zero();
        rows.error[i] = 0.0f;
        rows.lambda[i] = 0.0f;
        rows.rho[i] = 0.0f;
    }
    outForce = pxgVec3Zero();
    outTorque = pxgVec3Zero();

    const PxgVec3 halfD = distance * 0.5f;
    const PxgVec3 armA = pxgQuatRotate(a.q, anchor0.p);
    const PxgVec3 armB = pxgQuatRotate(b.q, anchor1.p);
    const PxgVec3 diff = ((halfD + armA) + a.p) - ((armB - halfD) + b.p);

    PxgMat33 linBasis = pxgMat33Identity();
    PxgVec3 angRows[3];
    angRows[0] = pxgVec3Zero();
    angRows[1] = pxgVec3Zero();
    angRows[2] = pxgVec3Zero();
    PxgVec3 angErr = pxgVec3Zero();
    if (N == 6u)
    {
        const PxgQuat qA = a.q * anchor0.q;
        PxgQuat qB = b.q * anchor1.q;
        if (qA.x * qB.x + qA.y * qB.y + qA.z * qB.z + qA.w * qB.w < 0.0f)
            qB = -qB;
        linBasis = pxgMat33FromQuat(qA);
        pxgComputeJacobianAxes(angRows, qA, qB);
        const PxgQuat qRel = pxgQuatConjugate(qA) * qB;
        angErr = pxgVec3(-qRel.x, -qRel.y, -qRel.z);
    }

    PxgVec3 angTorque = pxgVec3Zero();
    const bool ptLock = (N == 3u);
    for (uint i = 0u; i < N; ++i)
    {
        PxgVec3 jLinA = pxgVec3Zero();
        PxgVec3 jAngA = pxgVec3Zero();
        PxgVec3 jAngB = pxgVec3Zero();
        float C = 0.0f;
        if (ptLock)
        {
            jLinA = pxgVec3(i == 0u ? 1.0f : 0.0f, i == 1u ? 1.0f : 0.0f, i == 2u ? 1.0f : 0.0f);
            jAngA = pxgCross(armA, jLinA);
            jAngB = pxgCross(armB, -jLinA);
            C = avbdVec3Comp(diff, i);
        }
        else if (i < 3u)
        {
            jLinA = (i == 0u) ? linBasis.column0 : ((i == 1u) ? linBasis.column1 : linBasis.column2);
            jAngA = pxgCross(armA, jLinA);
            jAngB = -pxgCross(armB, jLinA);
            C = pxgDot(jLinA, diff);
        }
        else
        {
            jAngA = angRows[i - 3u];
            jAngB = -jAngA;
            C = avbdVec3Comp(angErr, i - 3u);
        }

        float lam = hLam[i];
        float rho = hRho[i];
        float tau = rho;
        const float pen = avbdModeAHardPenalty(ptLock, rho, jLinA, jAngA, -jLinA, jAngB, a, b, invH2, tau);
        if (!(pen > 0.0f) || !avbdIsFiniteF(pen) || !avbdIsFiniteF(C))
            return false;
        if (doDual)
        {
            const float retention = ptLock ? AVBD_POINT_LOCK_DUAL_DECAY_VAL : 1.0f;
            float nextL = clamp(lam * retention + tau * C, -PXG_MAX_F32, PXG_MAX_F32);
            lam = nextL;
            if (!ptLock && nextL > -PXG_MAX_F32 && nextL < PXG_MAX_F32)
            {
                const bool angR = (pxgDot(jLinA, jLinA) < 1.0e-12f);
                const float rBeta = angR ? (AVBD_JOINT_BETA_VAL * AVBD_JOINT_BETA_ANG_SCALE) : AVBD_JOINT_BETA_VAL;
                rho = min(AVBD_JOINT_RHO_MAX_VAL, rho + rBeta * abs(C));
            }
            hLam[i] = lam;
            hRho[i] = rho;
            if (!avbdIsFiniteF(lam) || !avbdIsFiniteF(rho))
                return false;
            if (i >= 3u)
                angTorque = angTorque + jAngA * (-lam);
        }
        rows.jLinA[i] = jLinA;
        rows.jAngA[i] = jAngA;
        rows.jAngB[i] = jAngB;
        rows.error[i] = C;
        rows.lambda[i] = lam;
        rows.rho[i] = max(rho, pen);
    }
    if (doDual)
    {
        const PxgVec3 rel = (a.p - a.pHat) - (b.p - b.pHat);
        outForce = rel * (1.0f / ((a.invMass + b.invMass) * dt * dt));
        outTorque = angTorque;
    }
    return true;
}

bool avbdModeASolveProposal(
    uint N, AvbdModeAEndpoint a, AvbdModeAEndpoint b, PxgVec3 distance, AvbdModeARows rows,
    out float deltaOut[12], out float gradOut[12])
{
    for (uint i = 0u; i < 12u; ++i) { deltaOut[i] = 0.0f; gradOut[i] = 0.0f; }

    if (!(a.massInvH2 > 0.0f) || !avbdIsFiniteF(a.massInvH2) || !(b.massInvH2 > 0.0f) || !avbdIsFiniteF(b.massInvH2))
        return false;

    const float kReg = 1.0e-6f;
    const float mass0 = a.massInvH2 + kReg;
    const float mass1 = b.massInvH2 + kReg;

    const AvbdEmbedRotPotential rot0 = avbdEmbedRotationInertialPotential(a.qHat, a.q, avbdModeAInertiaMat(a));
    const AvbdEmbedRotPotential rot1 = avbdEmbedRotationInertialPotential(b.qHat, b.q, avbdModeAInertiaMat(b));

    float g[12];
    const PxgVec3 lg0 = (a.p - a.pHat) * a.massInvH2;
    const PxgVec3 lg1 = (b.p - b.pHat) * b.massInvH2;
    g[0] = lg0.x; g[1] = lg0.y; g[2] = lg0.z;
    g[3] = rot0.gradient.x; g[4] = rot0.gradient.y; g[5] = rot0.gradient.z;
    g[6] = lg1.x; g[7] = lg1.y; g[8] = lg1.z;
    g[9] = rot1.gradient.x; g[10] = rot1.gradient.y; g[11] = rot1.gradient.z;

    for (uint k = 0u; k < 12u; ++k)
        gradOut[k] = g[k];

    for (uint r = 0u; r < N; ++r)
    {
        const float mult = rows.lambda[r] + rows.rho[r] * rows.error[r];
        gradOut[0] += mult * rows.jLinA[r].x;
        gradOut[1] += mult * rows.jLinA[r].y;
        gradOut[2] += mult * rows.jLinA[r].z;
        gradOut[6] -= mult * rows.jLinA[r].x;
        gradOut[7] -= mult * rows.jLinA[r].y;
        gradOut[8] -= mult * rows.jLinA[r].z;
        gradOut[3] += mult * rows.jAngA[r].x;
        gradOut[4] += mult * rows.jAngA[r].y;
        gradOut[5] += mult * rows.jAngA[r].z;
        gradOut[9] += mult * rows.jAngB[r].x;
        gradOut[10] += mult * rows.jAngB[r].y;
        gradOut[11] += mult * rows.jAngB[r].z;
    }

    float rM0[9];
    rM0[0] = rot0.gn00 + kReg; rM0[1] = rot0.gn01; rM0[2] = rot0.gn02;
    rM0[3] = rot0.gn01; rM0[4] = rot0.gn11 + kReg; rM0[5] = rot0.gn12;
    rM0[6] = rot0.gn02; rM0[7] = rot0.gn12; rM0[8] = rot0.gn22 + kReg;

    float rM1[9];
    rM1[0] = rot1.gn00 + kReg; rM1[1] = rot1.gn01; rM1[2] = rot1.gn02;
    rM1[3] = rot1.gn01; rM1[4] = rot1.gn11 + kReg; rM1[5] = rot1.gn12;
    rM1[6] = rot1.gn02; rM1[7] = rot1.gn12; rM1[8] = rot1.gn22 + kReg;

    const float mu = mass0 * mass1 / (mass0 + mass1);
    const float r2 = pxgDot(distance, distance);
    const float dv[3] = { distance.x, distance.y, distance.z };
    float w[9];
    for (uint i = 0u; i < 3u; ++i)
        for (uint j = 0u; j < 3u; ++j)
            w[i * 3u + j] = rM0[i * 3u + j] + rM1[i * 3u + j] + mu * ((i == j ? r2 : 0.0f) - dv[i] * dv[j]);
    if (!avbdPairFactor3(w))
        return false;

    float L0[9];
    float L1[9];
    for (uint i = 0u; i < 9u; ++i) { L0[i] = rM0[i]; L1[i] = rM1[i]; }
    if (!avbdPairFactor3(L0) || !avbdPairFactor3(L1))
        return false;

    float ig0x = g[3], ig0y = g[4], ig0z = g[5];
    float ig1x = g[9], ig1y = g[10], ig1z = g[11];
    avbdPairLower3(L0, ig0x, ig0y, ig0z);
    avbdPairLower3(L1, ig1x, ig1y, ig1z);

    const float inv0 = 1.0f / mass0;
    const float inv1 = 1.0f / mass1;
    const float scale = sqrt(inv0 + inv1);
    float u[9];
    u[0] = (inv0 * g[0] - inv1 * g[6]) / scale;
    u[1] = (inv0 * g[1] - inv1 * g[7]) / scale;
    u[2] = (inv0 * g[2] - inv1 * g[8]) / scale;
    u[3] = ig0x; u[4] = ig0y; u[5] = ig0z;
    u[6] = ig1x; u[7] = ig1y; u[8] = ig1z;

    float Y[54]; // 6 x 9
    float rhs[6];
    float S[36];
    for (uint i = 0u; i < 54u; ++i) Y[i] = 0.0f;
    for (uint i = 0u; i < 6u; ++i) rhs[i] = 0.0f;
    for (uint i = 0u; i < 36u; ++i) S[i] = 0.0f;

    for (uint r = 0u; r < N; ++r)
    {
        if (!(rows.rho[r] > 0.0f) || !avbdIsFiniteF(rows.rho[r]))
            return false;
        PxgVec3 pVec = rows.jLinA[r];
        PxgVec3 aVec = rows.jAngA[r];
        PxgVec3 bVec = rows.jAngB[r];

        const PxgVec3 dCrossP = pxgCross(distance, pVec);
        float cm0 = aVec.x + bVec.x + dCrossP.x;
        float cm1 = aVec.y + bVec.y + dCrossP.y;
        float cm2 = aVec.z + bVec.z + dCrossP.z;
        avbdPairBacksolve3(w, cm0, cm1, cm2);
        const PxgVec3 cmV = pxgVec3(cm0, cm1, cm2);
        pVec = pVec - pxgCross(cmV, distance) * mu;
        aVec = aVec - pxgVec3(
            rM0[0] * cm0 + rM0[1] * cm1 + rM0[2] * cm2,
            rM0[3] * cm0 + rM0[4] * cm1 + rM0[5] * cm2,
            rM0[6] * cm0 + rM0[7] * cm1 + rM0[8] * cm2);
        bVec = bVec - pxgVec3(
            rM1[0] * cm0 + rM1[1] * cm1 + rM1[2] * cm2,
            rM1[3] * cm0 + rM1[4] * cm1 + rM1[5] * cm2,
            rM1[6] * cm0 + rM1[7] * cm1 + rM1[8] * cm2);

        const float compliance = 1.0f / rows.rho[r];
        float v = rows.error[r] + compliance * rows.lambda[r];
        float ya0 = aVec.x, ya1 = aVec.y, ya2 = aVec.z;
        float yb0 = bVec.x, yb1 = bVec.y, yb2 = bVec.z;
        avbdPairLower3(L0, ya0, ya1, ya2);
        avbdPairLower3(L1, yb0, yb1, yb2);

        const uint yr = r * 9u;
        Y[yr + 0u] = pVec.x * scale;
        Y[yr + 1u] = pVec.y * scale;
        Y[yr + 2u] = pVec.z * scale;
        Y[yr + 3u] = ya0; Y[yr + 4u] = ya1; Y[yr + 5u] = ya2;
        Y[yr + 6u] = yb0; Y[yr + 7u] = yb1; Y[yr + 8u] = yb2;

        for (uint i = 0u; i < 3u; ++i)
            v -= Y[yr + i] * u[i];
        for (uint i = 3u; i < 6u; ++i)
            v -= (Y[yr + i] * u[i] + Y[yr + i + 3u] * u[i + 3u]);
        rhs[r] = v;

        for (uint k = 0u; k <= r; ++k)
        {
            const uint yk = k * 9u;
            float hVal = (k == r) ? compliance : 0.0f;
            for (uint i = 0u; i < 3u; ++i)
                hVal += Y[yr + i] * Y[yk + i];
            for (uint i = 3u; i < 6u; ++i)
                hVal += (Y[yr + i] * Y[yk + i] + Y[yr + i + 3u] * Y[yk + i + 3u]);
            S[r * 6u + k] = hVal;
        }
    }

    if (!avbdPairFactorN(S, N))
        return false;
    avbdPairBacksolveN(S, rhs, N);

    for (uint i = 0u; i < 3u; ++i)
    {
        float t = 0.0f;
        float p0 = (i == 0u) ? -ig0x : ((i == 1u) ? -ig0y : -ig0z);
        float p1 = (i == 0u) ? -ig1x : ((i == 1u) ? -ig1y : -ig1z);
        for (uint r = 0u; r < N; ++r)
        {
            t += Y[r * 9u + i] * rhs[r];
            p0 -= Y[r * 9u + i + 3u] * rhs[r];
            p1 -= Y[r * 9u + i + 6u] * rhs[r];
        }
        t /= scale;
        deltaOut[i] = (-g[i] - t) * inv0;
        deltaOut[6u + i] = (-g[6u + i] + t) * inv1;
        deltaOut[3u + i] = p0;
        deltaOut[9u + i] = p1;
    }
    avbdPairUpper3(L0, deltaOut[3], deltaOut[4], deltaOut[5]);
    avbdPairUpper3(L1, deltaOut[9], deltaOut[10], deltaOut[11]);

    for (uint i = 0u; i < 12u; ++i)
        if (!avbdIsFiniteF(deltaOut[i]))
            return false;
    return true;
}

AvbdDf64 avbdModeAChangeEnergy(
    uint N, AvbdModeAEndpoint a, AvbdModeAEndpoint b, PxgTransform anchor0, PxgTransform anchor1,
    AvbdModeARows rows, PxgVec3 tp0, PxgQuat tq0, PxgVec3 tp1, PxgQuat tq1,
    PxgVec3 op0, PxgQuat oq0, PxgVec3 op1, PxgQuat oq1)
{
    const float diffScale = (N == 3u) ? 1.0f : 18446744073709551616.0f;
    AvbdDf64 delta = avbdDf64(0.0f);
    PxgVec3 disp0 = pxgVec3Zero();
    PxgVec3 disp1 = pxgVec3Zero();
    PxgVec3 rot0 = pxgVec3Zero();
    PxgVec3 rot1 = pxgVec3Zero();

    for (uint side = 0u; side < 2u; ++side)
    {
        const AvbdModeAEndpoint e = (side == 0u) ? a : b;
        const PxgVec3 tp = (side == 0u) ? tp0 : tp1;
        const PxgQuat tq = (side == 0u) ? tq0 : tq1;
        const PxgVec3 op = (side == 0u) ? op0 : op1;
        const PxgQuat oq = (side == 0u) ? oq0 : oq1;
        const PxgVec3 dp = tp - op;
        const PxgVec3 err = op - e.pHat;
        delta = avbdDf64Add(delta, avbdDf64Mul(avbdDf64(e.massInvH2), avbdDf64Dot3(dp, err + dp * 0.5f)));

        const PxgMat33 inertia = avbdModeAInertiaMat(e);
        const PxgQuat dq = tq - oq;
        const PxgQuat qMid = oq * pxgQuatConjugate(e.qHat);
        const PxgQuat qDr = dq * pxgQuatConjugate(e.qHat);
        const PxgVec3 mid = pxgVec3(qMid.x, qMid.y, qMid.z) * 2.0f;
        const PxgVec3 dr = pxgVec3(qDr.x, qDr.y, qDr.z) * 2.0f;
        delta = avbdDf64Add(delta, avbdDf64Dot3(dr, pxgMat33Transform(inertia, mid + dr * 0.5f)));

        if (N == 3u)
        {
            const PxgVec3 arm = (side == 0u) ? anchor0.p : anchor1.p;
            const PxgQuat sumQ = tq + oq;
            const PxgVec3 u = pxgVec3(dq.x, dq.y, dq.z);
            const PxgVec3 v = pxgVec3(sumQ.x, sumQ.y, sumQ.z);
            const PxgVec3 shift = arm * (2.0f * dq.w * sumQ.w) + pxgCross(u * sumQ.w + v * dq.w, arm) +
                u * pxgDot(v, arm) + v * pxgDot(u, arm);
            if (side == 0u) disp0 = dp + shift; else disp1 = dp + shift;
        }
        else
        {
            const PxgVec3 dScaled = dp * diffScale;
            const PxgQuat dqScaled = pxgQuat(dq.x * diffScale, dq.y * diffScale, dq.z * diffScale, dq.w * diffScale);
            const PxgQuat qR = dqScaled * pxgQuatConjugate(oq);
            const float qdot = tq.x * oq.x + tq.y * oq.y + tq.z * oq.z + tq.w * oq.w;
            const PxgVec3 rScaled = pxgVec3(qR.x, qR.y, qR.z) * ((qdot < 0.0f) ? -2.0f : 2.0f);
            if (side == 0u) { disp0 = dScaled; rot0 = rScaled; } else { disp1 = dScaled; rot1 = rScaled; }
        }
    }

    for (uint i = 0u; i < N; ++i)
    {
        float dc = 0.0f;
        if (N == 3u)
            dc = avbdVec3Comp(disp0 - disp1, i);
        else
            dc = pxgDot(rows.jLinA[i], disp0) + pxgDot(rows.jAngA[i], rot0) +
                pxgDot(-rows.jLinA[i], disp1) + pxgDot(rows.jAngB[i], rot1);
        const float conj = rows.lambda[i] + rows.rho[i] * rows.error[i];
        const AvbdDf64 ch = avbdDf64Div(avbdDf64(dc), avbdDf64(diffScale));
        const AvbdDf64 term = avbdDf64Add(avbdDf64(conj), avbdDf64Mul(avbdDf64(0.5f * rows.rho[i]), ch));
        delta = avbdDf64Add(delta, avbdDf64Mul(ch, term));
    }
    return delta;
}

bool avbdModeAAdmitStep(
    uint N, AvbdModeAEndpoint a, AvbdModeAEndpoint b, PxgTransform anchor0, PxgTransform anchor1,
    AvbdModeARows rows, float delta[12], float grad[12],
    out PxgVec3 accP0, out PxgQuat accQ0, out PxgVec3 accP1, out PxgQuat accQ1)
{
    const PxgVec3 op0 = a.p, op1 = b.p;
    const PxgQuat oq0 = a.q, oq1 = b.q;
    PxgVec3 tp0 = op0, tp1 = op1;
    PxgQuat tq0 = oq0, tq1 = oq1;
    accP0 = op0; accQ0 = oq0; accP1 = op1; accQ1 = oq1;

    uint kind = 2u;
    float fraction = 1.0f;
    for (uint iterIdx = 0u; iterIdx < 16u; ++iterIdx)
    {
        tp0 = op0; tq0 = oq0;
        tp1 = op1; tq1 = oq1;
        bool changed = avbdRetractStored(tp0, tq0, pxgVec3(delta[0], delta[1], delta[2]) * fraction, pxgVec3(delta[3], delta[4], delta[5]) * fraction);
        changed = avbdRetractStored(tp1, tq1, pxgVec3(delta[6], delta[7], delta[8]) * fraction, pxgVec3(delta[9], delta[10], delta[11]) * fraction) || changed;
        bool finite = avbdIsFiniteV3(tp0) && avbdIsFiniteQuat(tq0) && avbdIsFiniteV3(tp1) && avbdIsFiniteQuat(tq1);

        const PxgVec3 dp0 = tp0 - op0;
        const PxgVec3 dp1 = tp1 - op1;
        const PxgVec3 ang0 = avbdAngularWork(oq0, tq0);
        const PxgVec3 ang1 = avbdAngularWork(oq1, tq1);
        AvbdDf64 slope = avbdDf64Dot3(pxgVec3(grad[0], grad[1], grad[2]), dp0);
        slope = avbdDf64Add(slope, avbdDf64Dot3(pxgVec3(grad[3], grad[4], grad[5]), ang0));
        slope = avbdDf64Add(slope, avbdDf64Dot3(pxgVec3(grad[6], grad[7], grad[8]), dp1));
        slope = avbdDf64Add(slope, avbdDf64Dot3(pxgVec3(grad[9], grad[10], grad[11]), ang1));
        float slopeF = avbdDf64ToFloat(slope);

        if (finite && changed && avbdQuatEq(tq0, oq0) && avbdQuatEq(tq1, oq1) &&
            (slopeF >= 0.0f || delta[3] != 0.0f || delta[4] != 0.0f || delta[5] != 0.0f ||
             delta[9] != 0.0f || delta[10] != 0.0f || delta[11] != 0.0f))
        {
            const float ia = 1.0f / a.massInvH2;
            const float ib = 1.0f / b.massInvH2;
            const float mobility = ia + ib;
            const PxgVec3 gradient = pxgVec3(grad[0], grad[1], grad[2]) * ia - pxgVec3(grad[6], grad[7], grad[8]) * ib;
            PxgVec3 rel = pxgVec3Zero();
            for (uint r = 0u; r < 3u; ++r)
            {
                const PxgVec3 n = rows.jLinA[r];
                rel = rel - n * (pxgDot(n, gradient) / (1.0f + mobility * rows.rho[r]));
            }
            const PxgVec3 unit = rel * (fraction / mobility);
            tp0 = op0 + unit * ia;
            tp1 = op1 + unit * (-ib);
            changed = !avbdVec3Eq(tp0, op0) || !avbdVec3Eq(tp1, op1);
            finite = avbdIsFiniteV3(tp0) && avbdIsFiniteV3(tp1);
            slope = avbdDf64Add(
                avbdDf64Dot3(pxgVec3(grad[0], grad[1], grad[2]), tp0 - op0),
                avbdDf64Dot3(pxgVec3(grad[6], grad[7], grad[8]), tp1 - op1));
            slopeF = avbdDf64ToFloat(slope);
        }

        if (!changed)
        {
            kind = 0u;
            break;
        }
        if (finite)
        {
            const AvbdDf64 val = avbdModeAChangeEnergy(N, a, b, anchor0, anchor1, rows, tp0, tq0, tp1, tq1, op0, oq0, op1, oq1);
            const float valF = avbdDf64ToFloat(val);
            if (!avbdIsFiniteF(valF) || !avbdIsFiniteF(slopeF))
                return false;
            if (slopeF <= 0.0f && valF <= 1.0e-4f * slopeF)
            {
                kind = 1u;
                break;
            }
        }
        fraction *= 0.5f;
    }
    if (kind == 2u)
        return false;
    if (kind == 1u)
    {
        accP0 = tp0; accQ0 = tq0;
        accP1 = tp1; accQ1 = tq1;
    }
    const float d0 = accQ0.x * a.qStart.x + accQ0.y * a.qStart.y + accQ0.z * a.qStart.z + accQ0.w * a.qStart.w;
    const float d1 = accQ1.x * b.qStart.x + accQ1.y * b.qStart.y + accQ1.z * b.qStart.z + accQ1.w * b.qStart.w;
    return (d0 > 0.0f) && (d1 > 0.0f);
}

void avbdArtiSleepCheck1T(
    inout float4 sleepLinVelAccXYZ, inout float4 sleepAngVelAccXYZ, inout float wakeCounter,
    PxgTransform body2World, PxgVec3 linVel, PxgVec3 angVel,
    float dt, float sleepThreshold, float4 invInertiaXYZ_invMassW)
{
    const float wakeResetTime = 0.4f;
    float wc = wakeCounter;
    bool alreadyUpdated = false;
    PxgVec3 sLin = pxgVec3(sleepLinVelAccXYZ.x, sleepLinVelAccXYZ.y, sleepLinVelAccXYZ.z);
    PxgVec3 sAng = pxgVec3(sleepAngVelAccXYZ.x, sleepAngVelAccXYZ.y, sleepAngVelAccXYZ.z);
    if (wc < wakeResetTime * 0.5f || dt == 0.0f)
    {
        const PxgVec3 inertia = pxgVec3(
            invInertiaXYZ_invMassW.x > 0.0f ? (1.0f / invInertiaXYZ_invMassW.x) : 1.0f,
            invInertiaXYZ_invMassW.y > 0.0f ? (1.0f / invInertiaXYZ_invMassW.y) : 1.0f,
            invInertiaXYZ_invMassW.z > 0.0f ? (1.0f / invInertiaXYZ_invMassW.z) : 1.0f);
        sLin = linVel + sLin;
        sAng = pxgQuatRotateInv(body2World.q, angVel) + sAng;
        const float invMass = (invInertiaXYZ_invMassW.w == 0.0f) ? 1.0f : invInertiaXYZ_invMassW.w;
        const float angE = (sAng.x * sAng.x * inertia.x + sAng.y * sAng.y * inertia.y + sAng.z * sAng.z * inertia.z) * invMass;
        const float linE = pxgDot(sLin, sLin);
        const float normE = 0.5f * (angE + linE);
        if (normE >= sleepThreshold)
        {
            sLin = pxgVec3Zero();
            sAng = pxgVec3Zero();
            const float factor = (sleepThreshold == 0.0f) ? 2.0f : min(normE / sleepThreshold, 2.0f);
            wc = factor * 0.5f * wakeResetTime;
            alreadyUpdated = true;
        }
    }
    if (!alreadyUpdated)
        wc = max(wc - dt, 0.0f);
    if (wc == 0.0f)
    {
        sLin = pxgVec3Zero();
        sAng = pxgVec3Zero();
    }
    wakeCounter = wc;
    sleepLinVelAccXYZ = float4(sLin.x, sLin.y, sLin.z, 0.0f);
    sleepAngVelAccXYZ = float4(sAng.x, sAng.y, sAng.z, 0.0f);
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

// Exact MSVC x64 byte-offset helpers for PxgArticulation / Dy::ArticulationJointCore
uint avbdSpvLdU32(uint8_t* base, uint off) { return *((uint*)(base + off)); }
void avbdSpvStU32(uint8_t* base, uint off, uint v) { *((uint*)(base + off)) = v; }
uint avbdSpvLdU16(uint8_t* base, uint off) { return uint(*((uint16_t*)(base + off))); }
uint avbdSpvLdU8(uint8_t* base, uint off) { return uint(*(base + off)); }
void avbdSpvStU8(uint8_t* base, uint off, uint v) { *(base + off) = uint8_t(v); }
float avbdSpvLdF32(uint8_t* base, uint off) { return *((float*)(base + off)); }
void avbdSpvStF32(uint8_t* base, uint off, float v) { *((float*)(base + off)) = v; }
float4 avbdSpvLdF4(uint8_t* base, uint off) { return *((float4*)(base + off)); }
void avbdSpvStF4(uint8_t* base, uint off, float4 v) { *((float4*)(base + off)) = v; }
PxgTransform avbdSpvLdTransform(uint8_t* base, uint off) { return *((PxgTransform*)(base + off)); }
PxgUnAlignedSpatialVector avbdSpvLdSpatialVec(uint8_t* base, uint off) { return *((PxgUnAlignedSpatialVector*)(base + off)); }
void avbdSpvStSpatialVec(uint8_t* base, uint off, PxgUnAlignedSpatialVector v) { *((PxgUnAlignedSpatialVector*)(base + off)) = v; }

uint avbdJrGetArticAxisSpv(AvbdGeneralJointRows* jr, uint r)
{
    return (jr->articAxisPack[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

void avbdJrSetArticAxisSpv(AvbdGeneralJointRows* jr, uint r, uint v)
{
    const uint shift = (r & 3u) * 8u;
    const uint cur = jr->articAxisPack[r >> 2u];
    jr->articAxisPack[r >> 2u] = (cur & ~(0xFFu << shift)) | ((v & 0xFFu) << shift);
}

void avbdGenReportRejectSpv(AvbdJointProgram p, AvbdIterativeSolveData iter, uint tid)
{
    pxgStorageGroupBarrier();
    const uint reason = iter.counters->words[AVBD_CTR_INVALID];
    pxgStorageGroupBarrier();
    if (reason != 0u && tid == 0u)
    {
        if (reason == 1u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_MISMATCH);
        if (uint64_t(p.status) != 0ull)
            *p.status = reason;
    }
}

bool avbdGenEvalArticRowLiveSpv(
    AvbdGeneralJointRows* jr, AvbdJointWork w, uint r,
    PxgArticulationCoreDesc* artiCoreDesc, PxgTransform tA, PxgTransform tB,
    out PxgVec3 jLinA, out PxgVec3 jAngA, out PxgVec3 jLinB, out PxgVec3 jAngB, out float C)
{
    jLinA = pxgVec3Zero(); jAngA = pxgVec3Zero(); jLinB = pxgVec3Zero(); jAngB = pxgVec3Zero(); C = 0.0f;
    PxgArticulation* arti = &artiCoreDesc->articulations[w.slot];
    uint8_t* jPtr = ((uint8_t*)arti->joints) + w.wb * 544u;
    const PxgTransform parentPose = avbdSpvLdTransform(jPtr, 0u);
    const PxgTransform childPose = avbdSpvLdTransform(jPtr, 28u);
    const bool allLinLocked =
        (avbdSpvLdU8(jPtr, 525u) == AVBD_ARTI_MOTION_LOCKED) &&
        (avbdSpvLdU8(jPtr, 526u) == AVBD_ARTI_MOTION_LOCKED) &&
        (avbdSpvLdU8(jPtr, 527u) == AVBD_ARTI_MOTION_LOCKED);
    const uint jointType = avbdSpvLdU8(jPtr, 535u);
    const PxgTransform FA = pxgTransformTransform(tA, parentPose);
    const PxgTransform FB = pxgTransformTransform(tB, childPose);
    const uint axis = avbdJrGetArticAxisSpv(jr, r);
    float rawC = 0.0f;
    if (!avbdGenArticFrameAxis(FA, FB, tA.p, tB.p, allLinLocked, axis, jLinA, jAngA, jLinB, jAngB, rawC))
        return false;

    const uint flags = avbdJrGetRowFlags(jr, r);
    const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
    if ((flags & AVBD_GEN_ROW_DRIVE) != 0u)
    {
        const float startC = jr->C0[r];
        if (unwrapped)
            rawC = avbdGenArticUnwrap(rawC, startC);
        const float total = jr->driveK[r] + jr->driveDOverDt[r];
        if (!(total > 0.0f))
        {
            C = rawC;
            return true;
        }
        const float posC = rawC - jr->articTarget[r];
        const float deltaC = unwrapped ? (rawC - startC) : ((axis < AVBD_ARTI_AXIS_X) ? avbdGenWrapPi(rawC - startC) : (rawC - startC));
        const float velC = deltaC - jr->driveVelTarget[r];
        C = (jr->driveK[r] * posC + jr->driveDOverDt[r] * velC) / total;
        return avbdIsFiniteF(C);
    }

    if (unwrapped)
    {
        const float startC = ((flags & AVBD_GEN_ROW_ARTIC_FLIP) != 0u) ? (jr->articTarget[r] - jr->C0[r]) : (jr->articTarget[r] + jr->C0[r]);
        rawC = avbdGenArticUnwrap(rawC, startC);
    }
    if ((flags & AVBD_GEN_ROW_ARTIC_FLIP) != 0u)
    {
        jLinA = -jLinA; jAngA = -jAngA; jLinB = -jLinB; jAngB = -jAngB;
        C = jr->articTarget[r] - rawC;
    }
    else
    {
        C = rawC - jr->articTarget[r];
    }
    return avbdIsFiniteF(C);
}

void avbdGenFinalizeJointCacheSpv(AvbdGeneralJointRows* jr, AvbdJointWork w, AvbdGpuBodyCold* bodiesCold)
{
    const AvbdGpuBodyCold bcA = bodiesCold[w.solver[0]];
    const AvbdGpuBodyCold bcB = bodiesCold[w.solver[1]];
    const float invMassA = (bcA.isDynamic != 0u) ? (bcA.invMass * w.invMassScale[0]) : 0.0f;
    const float invMassB = (bcB.isDynamic != 0u) ? (bcB.invMass * w.invMassScale[2]) : 0.0f;
    float minM = PXG_MAX_F32;
    float maxM = 0.0f;
    if (invMassA > 0.0f) { const float m = 1.0f / invMassA; minM = min(minM, m); maxM = max(maxM, m); }
    if (invMassB > 0.0f) { const float m = 1.0f / invMassB; minM = min(minM, m); maxM = max(maxM, m); }
    jr->pointMinMass = (maxM > 0.0f) ? minM : 0.0f;
    jr->pointMaxMass = maxM;

    uint jFlags = 0u;
    const uint nRows = jr->numRows;
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = avbdJrGetRowFlags(jr, r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u)
        {
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u) jFlags |= AVBD_GEN_JOINT_HAS_DRIVE;
            if ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) jFlags |= AVBD_GEN_JOINT_POINT_LOCK;
            if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u) jFlags |= AVBD_GEN_JOINT_ARTIC_INTERNAL;
            jr->invMob[r] = avbdEmbedComputeJointRowInvMobSpv(
                jr->jLinA[r], jr->jAngA[r], jr->jLinB[r], jr->jAngB[r], bcA, bcB, w);
        }
        else
        {
            jr->invMob[r] = 0.0f;
        }
    }
    jr->jointFlags = jFlags;
}

float avbdGenEvalRowCCachedSpv(AvbdGeneralJointRows* jr, AvbdJointWork w, uint r, AvbdEmbedJointEvalCache jc)
{
    const uint rf = avbdJrGetRowFlags(jr, r);
    if ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u)
        return pxgDot(jr->jLinA[r], jc.anchorDiff);
    float posC = jr->C[r];
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
        posC += pxgDot(jr->jLinA[r], jc.dPosA) + pxgDot(jr->jAngA[r], jc.dRotA);
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
        posC += pxgDot(jr->jLinB[r], jc.dPosB) + pxgDot(jr->jAngB[r], jc.dRotB);
    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
    {
        const float total = jr->driveK[r] + jr->driveDOverDt[r];
        if (!(total > 0.0f))
            return 0.0f;
        float velC = -jr->driveVelTarget[r];
        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
            velC += pxgDot(jr->jLinA[r], jc.vPosA) + pxgDot(jr->jAngA[r], jc.vRotA);
        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
            velC += pxgDot(jr->jLinB[r], jc.vPosB) + pxgDot(jr->jAngB[r], jc.vRotB);
        return (jr->driveK[r] * posC + jr->driveDOverDt[r] * velC) / total;
    }
    return posC;
}

float avbdGenEvalRowCSpv(
    AvbdGeneralJointRows* jr, AvbdJointWork w, uint r,
    AvbdGpuLivePose* poses, AvbdGpuBodyCold* bodiesCold, PxgArticulationCoreDesc* artiCoreDesc,
    uint overrideBody, bool hasOverride, PxgTransform overridePose)
{
    const uint rf = avbdJrGetRowFlags(jr, r);
    if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u)
    {
        const uint bA = w.solver[0];
        const uint bB = w.solver[1];
        PxgTransform tA;
        if (hasOverride && bA == overrideBody) tA = overridePose;
        else { tA.p = poses[bA].p; tA.q = poses[bA].q; }
        PxgTransform tB;
        if (hasOverride && bB == overrideBody) tB = overridePose;
        else { tB.p = poses[bB].p; tB.q = poses[bB].q; }
        PxgVec3 jLA, jAA, jLB, jAB;
        float C = jr->C[r];
        if (uint64_t(artiCoreDesc) != 0ull && avbdGenEvalArticRowLiveSpv(jr, w, r, artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
            return C;
        return jr->C[r];
    }
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, bodiesCold, overrideBody, hasOverride, overridePose, true, false, jc);
    return avbdGenEvalRowCCachedSpv(jr, w, r, jc);
}

bool avbdDetectCpuPreppedPointLockSpv(
    PxgConstraintData cd, Px1DConstraint* srcRows,
    PxgTransform startA, PxgTransform startB, uint wFlags,
    out PxgVec3 trueRAWorld)
{
    const PxgVec3 rAWorld = pxgVec3(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
    const PxgVec3 rBWorld = pxgVec3(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
    trueRAWorld = rAWorld;
    const uint4 meta = cd.mNumRows_Flags_StartIndex;
    if (meta.x != 3u || !avbdIsFiniteV3(rAWorld) || !avbdIsFiniteV3(rBWorld))
        return false;
    const uint rowStart = meta.z;
    const bool staticA = (wFlags & AVBD_WORK_STATIC_A) != 0u;
    const bool staticB = (wFlags & AVBD_WORK_STATIC_B) != 0u;
    const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
    const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
    const uint excluded = PXG_1D_eSPRING | PXG_1D_eANGULAR_CONSTRAINT;

    PxgVec3 linAxes[3];
    PxgVec3 errorVec = pxgVec3Zero();
    for (uint r = 0u; r < 3u; ++r)
    {
        const Px1DConstraint c1d = srcRows[rowStart + r];
        if ((uint(c1d.flags) & excluded) != 0u ||
            !(c1d.minImpulse < 0.0f && c1d.maxImpulse > 0.0f) ||
            c1d.velocityTarget != 0.0f ||
            !avbdIsFiniteF(c1d.geometricError) ||
            abs(pxgDot(c1d.linear0, c1d.linear0) - 1.0f) >= 1.0e-3f ||
            pxgDot(c1d.linear0 - c1d.linear1, c1d.linear0 - c1d.linear1) >= 1.0e-6f)
            return false;
        const PxgVec3 expAngA = staticA ? pxgVec3Zero() : pxgCross(rAWorld, c1d.linear0);
        const PxgVec3 expAngB = staticB ? pxgVec3Zero() : pxgCross(rBWorld, c1d.linear1);
        const PxgVec3 dA = c1d.angular0 - expAngA;
        const PxgVec3 dB = c1d.angular1 - expAngB;
        if (sqrt(pxgDot(dA, dA)) > angTolA || sqrt(pxgDot(dB, dB)) > angTolB)
            return false;
        linAxes[r] = c1d.linear0;
        errorVec = errorVec + c1d.linear0 * c1d.geometricError;
    }
    if (abs(pxgDot(linAxes[0], linAxes[1])) >= 1.0e-3f ||
        abs(pxgDot(linAxes[0], linAxes[2])) >= 1.0e-3f ||
        abs(pxgDot(linAxes[1], linAxes[2])) >= 1.0e-3f)
        return false;

    const PxgVec3 startPA = staticA ? rAWorld : (startA.p + rAWorld);
    const PxgVec3 startPB = staticB ? rBWorld : (startB.p + rBWorld);
    const PxgVec3 rawDiff = startPA - startPB;
    const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(rawDiff, rawDiff)) + sqrt(pxgDot(errorVec, errorVec)));
    const PxgVec3 diffShifted = rawDiff - errorVec * 2.0f;
    const PxgVec3 diffDirect = rawDiff - errorVec;
    const float dShifted = sqrt(pxgDot(diffShifted, diffShifted));
    const float dDirect = sqrt(pxgDot(diffDirect, diffDirect));
    if (min(dShifted, dDirect) > errTol)
        return false;
    trueRAWorld = (dShifted <= dDirect) ? (rAWorld - errorVec) : rAWorld;
    return true;
}

bool avbdGenRefreshJointSpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter, uint jid,
    bool initFromHistory, float dt, float invDt)
{
    const AvbdJointWork w = p.work[jid];
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    if ((w.flags & AVBD_WORK_DISABLED) != 0u)
    {
        jr->numRows = 0u;
        jr->pointLocalA = pxgVec3Zero();
        jr->pointLocalB = pxgVec3Zero();
        jr->body0WorldOffset = pxgVec3Zero();
        return true;
    }

    const uint bA = w.solver[0];
    const uint bB = w.solver[1];

    // 1) Internal reduced-coordinate articulation joint.
    if ((w.flags & AVBD_WORK_ARTIC_INTERNAL) != 0u)
    {
        const uint artiRemapId = w.slot;
        const uint linkId = w.wb;
        PxgArticulation* arti = &iter.artiCoreDesc->articulations[artiRemapId];
        uint8_t* jPtr = ((uint8_t*)arti->joints) + linkId * 544u;
        uint8_t* jdPtr = ((uint8_t*)arti->jointData) + linkId * 8u;
        const PxgTransform parentPose = avbdSpvLdTransform(jPtr, 0u);
        const PxgTransform childPose = avbdSpvLdTransform(jPtr, 28u);
        const uint jointType = avbdSpvLdU8(jPtr, 535u);
        const uint jointOffset = avbdSpvLdU32(jdPtr, 0u);
        const uint nbDof = avbdSpvLdU8(jdPtr, 4u);
        const bool allLinLocked =
            (avbdSpvLdU8(jPtr, 525u) == AVBD_ARTI_MOTION_LOCKED) &&
            (avbdSpvLdU8(jPtr, 526u) == AVBD_ARTI_MOTION_LOCKED) &&
            (avbdSpvLdU8(jPtr, 527u) == AVBD_ARTI_MOTION_LOCKED);

        const AvbdGpuLivePose lpA = iter.livePoses[bA];
        const AvbdGpuLivePose lpB = iter.livePoses[bB];
        PxgTransform poseA; poseA.p = lpA.p; poseA.q = lpA.q;
        PxgTransform poseB; poseB.p = lpB.p; poseB.q = lpB.q;
        if (!avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB) ||
            !avbdTransformIsValid(parentPose) || !avbdTransformIsValid(childPose))
            return false;

        const PxgTransform frameA = pxgTransformTransform(poseA, parentPose);
        const PxgTransform frameB = pxgTransformTransform(poseB, childPose);
        jr->pLinA = poseA.p; jr->qLinA = poseA.q;
        jr->pLinB = poseB.p; jr->qLinB = poseB.q;
        jr->pointLocalA = pxgVec3Zero();
        jr->pointLocalB = pxgVec3Zero();
        jr->body0WorldOffset = frameA.p - poseA.p;

        const uint histIdx = artiRemapId * p.maxArtiLinks + linkId;
        const bool hasHist = (uint64_t(p.artiHistory) != 0ull) && (histIdx < p.totalArtiHistorySlots);
        uint motionMask = 0u;
        for (uint ax = 0u; ax < AVBD_ARTI_AXIS_COUNT; ++ax)
            motionMask |= (avbdSpvLdU8(jPtr, 522u + ax) & 0x7u) << (ax * 3u);
        const bool canWarm = initFromHistory && hasHist && (p.artiHistory[histIdx].valid != 0u) &&
            (p.artiHistory[histIdx].jointType == jointType) &&
            (p.artiHistory[histIdx].motionMask == motionMask);

        PxgTransform startPoseA = avbdTransformIdentity();
        PxgTransform startPoseB = avbdTransformIdentity();
        PxgTransform startFA = avbdTransformIdentity();
        PxgTransform startFB = avbdTransformIdentity();
        if (initFromHistory)
        {
            startPoseA = iter.bodiesCold[bA].startPose;
            startPoseB = iter.bodiesCold[bB].startPose;
            startFA = pxgTransformTransform(startPoseA, parentPose);
            startFB = pxgTransformTransform(startPoseB, childPose);
        }

        uint r = 0u;
        for (uint axis = 0u; axis < AVBD_ARTI_AXIS_COUNT; ++axis)
        {
            const uint motion = avbdSpvLdU8(jPtr, 522u + axis);
            if (motion != AVBD_ARTI_MOTION_LOCKED && motion != AVBD_ARTI_MOTION_LIMITED)
                continue;
            PxgVec3 jLA, jAA, jLB, jAB;
            float C = 0.0f;
            if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, allLinLocked, axis, jLA, jAA, jLB, jAB, C))
                return false;

            if (motion == AVBD_ARTI_MOTION_LOCKED)
            {
                if (r >= AVBD_EMBED_MAX_GEN_ROWS)
                    break;
                jr->jLinA[r] = jLA; jr->jAngA[r] = jAA; jr->jLinB[r] = jLB; jr->jAngB[r] = jAB;
                jr->C[r] = C;
                avbdJrSetArticAxisSpv(jr, r, axis);
                jr->articTarget[r] = 0.0f;
                jr->minLambda[r] = -PXG_MAX_F32;
                jr->maxLambda[r] = PXG_MAX_F32;
                jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
                avbdJrSetRowFlags(jr, r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (initFromHistory)
                {
                    PxgVec3 sLA, sAA, sLB, sAB;
                    float startC = C;
                    if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                        startC = C;
                    jr->C0[r] = startC;
                    jr->lambda[r] = canWarm ? avbdGenWarmLambda(p.artiHistory[histIdx].lambda[r]) : 0.0f;
                    jr->rho[r] = canWarm ? avbdGenWarmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO_INIT;
                }
                ++r;
            }
            else
            {
                if (r + 1u >= AVBD_EMBED_MAX_GEN_ROWS)
                    break;
                const float low = avbdSpvLdF32(jPtr, 56u + axis * 8u);
                const float high = avbdSpvLdF32(jPtr, 60u + axis * 8u);
                const uint dofIdx = avbdSpvLdU8(jPtr, 528u + axis);
                const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
                float startC = C;
                if (initFromHistory)
                {
                    PxgVec3 sLA, sAA, sLB, sAB;
                    if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                        startC = C;
                    if (unwrapped && dofIdx < nbDof)
                    {
                        const float refVal = (canWarm && dofIdx < 3u)
                            ? p.artiHistory[histIdx].prevUnwrappedPos[dofIdx]
                            : arti->jointPositions[jointOffset + dofIdx];
                        startC = avbdGenArticUnwrap(startC, refVal);
                        C = avbdGenArticUnwrap(C, startC);
                    }
                }
                else if (unwrapped)
                {
                    startC = low + jr->C0[r];
                    C = avbdGenArticUnwrap(C, startC);
                }

                // Lower limit row
                jr->jLinA[r] = jLA; jr->jAngA[r] = jAA; jr->jLinB[r] = jLB; jr->jAngB[r] = jAB;
                jr->C[r] = C - low;
                avbdJrSetArticAxisSpv(jr, r, axis);
                jr->articTarget[r] = low;
                jr->minLambda[r] = -PXG_MAX_F32; jr->maxLambda[r] = 0.0f;
                jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
                avbdJrSetRowFlags(jr, r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_UNILATERAL | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (initFromHistory)
                {
                    jr->C0[r] = startC - low;
                    jr->lambda[r] = canWarm ? min(0.0f, avbdGenWarmLambda(p.artiHistory[histIdx].lambda[r])) : 0.0f;
                    jr->rho[r] = canWarm ? avbdGenWarmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO_INIT;
                }
                ++r;

                // Upper limit row
                jr->jLinA[r] = -jLA; jr->jAngA[r] = -jAA; jr->jLinB[r] = -jLB; jr->jAngB[r] = -jAB;
                jr->C[r] = high - C;
                avbdJrSetArticAxisSpv(jr, r, axis);
                jr->articTarget[r] = high;
                jr->minLambda[r] = -PXG_MAX_F32; jr->maxLambda[r] = 0.0f;
                jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
                avbdJrSetRowFlags(jr, r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_UNILATERAL | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_ARTIC_FLIP | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (initFromHistory)
                {
                    jr->C0[r] = high - startC;
                    jr->lambda[r] = canWarm ? min(0.0f, avbdGenWarmLambda(p.artiHistory[histIdx].lambda[r])) : 0.0f;
                    jr->rho[r] = canWarm ? avbdGenWarmRho(p.artiHistory[histIdx].rho[axis]) : AVBD_JOINT_RHO_INIT;
                }
                ++r;
            }
        }

        for (uint dofIdx = 0u; dofIdx < nbDof && r < AVBD_EMBED_MAX_GEN_ROWS; ++dofIdx)
        {
            const uint axis = avbdSpvLdU8(jPtr, 516u + dofIdx);
            if (axis >= AVBD_ARTI_AXIS_COUNT)
                continue;
            const uint drvOff = 104u + axis * 32u;
            const float drvStiff = avbdSpvLdF32(jPtr, drvOff + 0u);
            const float drvDamp = avbdSpvLdF32(jPtr, drvOff + 4u);
            const float drvMaxF = avbdSpvLdF32(jPtr, drvOff + 8u);
            const uint drvType = avbdSpvLdU32(jPtr, drvOff + 12u);
            const uint dofGlobal = jointOffset + dofIdx;
            const float jForce = (uint64_t(arti->jointForce) != 0ull) ? arti->jointForce[dofGlobal] : 0.0f;
            const bool hasDrive = (drvType != AVBD_ARTI_DRIVE_NONE) && ((drvStiff > 0.0f) || (drvDamp > 0.0f)) && (drvMaxF > 0.0f);
            const bool hasForce = (jForce != 0.0f) && avbdIsFiniteF(jForce);
            if (!hasDrive && !hasForce)
                continue;

            PxgVec3 jLA, jAA, jLB, jAB;
            float C = 0.0f;
            if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, allLinLocked, axis, jLA, jAA, jLB, jAB, C))
                return false;

            const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
            if (initFromHistory)
            {
                PxgVec3 sLA, sAA, sLB, sAB;
                float startC = C;
                if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                    startC = C;
                if (unwrapped)
                {
                    const float refVal = (canWarm && dofIdx < 3u)
                        ? p.artiHistory[histIdx].prevUnwrappedPos[dofIdx]
                        : arti->jointPositions[dofGlobal];
                    startC = avbdGenArticUnwrap(startC, refVal);
                    C = avbdGenArticUnwrap(C, startC);
                }
                jr->C0[r] = startC;
            }
            else if (unwrapped)
            {
                C = avbdGenArticUnwrap(C, jr->C0[r]);
            }

            const float targetP = (uint64_t(arti->jointTargetPositions) != 0ull) ? arti->jointTargetPositions[dofGlobal] : avbdSpvLdF32(jPtr, 296u + axis * 4u);
            const float targetV = (uint64_t(arti->jointTargetVelocities) != 0ull) ? arti->jointTargetVelocities[dofGlobal] : avbdSpvLdF32(jPtr, 320u + axis * 4u);
            const float k = hasDrive ? max(drvStiff, 0.0f) : 0.0f;
            const float dOverDt = hasDrive ? (max(drvDamp, 0.0f) * invDt) : 0.0f;
            const float maxF = hasDrive ? max(drvMaxF, 0.0f) : 0.0f;

            jr->jLinA[r] = jLA; jr->jAngA[r] = jAA; jr->jLinB[r] = jLB; jr->jAngB[r] = jAB;
            jr->C[r] = C;
            avbdJrSetArticAxisSpv(jr, r, axis);
            jr->articTarget[r] = targetP;
            jr->driveK[r] = k;
            jr->driveDOverDt[r] = dOverDt;
            jr->driveVelTarget[r] = targetV * dt;
            jr->minLambda[r] = -maxF;
            jr->maxLambda[r] = maxF;
            jr->lambda[r] = hasForce ? (-jForce) : 0.0f;
            jr->rho[r] = k + dOverDt;
            uint rFlags = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_DRIVE | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE;
            if (hasDrive && drvType == AVBD_ARTI_DRIVE_ACCELERATION)
                rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            avbdJrSetRowFlags(jr, r, rFlags);
            ++r;
        }

        jr->numRows = r;
        avbdGenFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
        return true;
    }

    const bool isArtiExt = (w.flags & AVBD_WORK_ARTIC_EXTERNAL) != 0u;

    // 2) CPU-prepped non-D6 rigid or external articulation joint.
    if ((w.flags & AVBD_WORK_CPU_PREPPED) != 0u)
    {
        if (!initFromHistory)
        {
            if ((jr->jointFlags & AVBD_GEN_JOINT_POINT_LOCK) == 0u)
                return true;
            const AvbdGpuLivePose lpA = iter.livePoses[bA];
            const AvbdGpuLivePose lpB = iter.livePoses[bB];
            PxgTransform poseA = avbdTransformIdentity();
            PxgTransform poseB = avbdTransformIdentity();
            if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { poseA.p = lpA.p; poseA.q = lpA.q; }
            if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { poseB.p = lpB.p; poseB.q = lpB.q; }
            const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, jr->pointLocalA);
            const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, jr->pointLocalB);
            const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? jr->pointLocalA : (poseA.p + armA);
            const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? jr->pointLocalB : (poseB.p + armB);
            const PxgVec3 diff = pA - pB;
            const AvbdGpuBodyCold bcA = iter.bodiesCold[bA];
            const AvbdGpuBodyCold bcB = iter.bodiesCold[bB];
            for (uint r = 0u; r < jr->numRows; ++r)
            {
                if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                {
                    const PxgVec3 axis = jr->jLinA[r];
                    jr->jAngA[r] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
                    jr->jAngB[r] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
                    jr->C[r] = pxgDot(axis, diff);
                    jr->invMob[r] = avbdEmbedComputeJointRowInvMobSpv(jr->jLinA[r], jr->jAngA[r], jr->jLinB[r], jr->jAngB[r], bcA, bcB, w);
                    if (!avbdIsFiniteF(jr->C[r]))
                        return false;
                }
            }
            return true;
        }

        PxgConstraintData* cdArr = (PxgConstraintData*)(isArtiExt ? p.pre->artiConstraintData : p.pre->constraintData);
        Px1DConstraint* srcRows = (Px1DConstraint*)(isArtiExt ? p.pre->artiConstraintRows : p.pre->constraintRows);
        const PxgConstraintData cd = cdArr[w.slot];
        const uint4 meta = cd.mNumRows_Flags_StartIndex;
        const uint nbRows = min(meta.x, AVBD_EMBED_MAX_GEN_ROWS);
        const uint rowStart = meta.z;
        const PxgTransform startA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bA].startPose;
        const PxgTransform startB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bB].startPose;
        const PxgVec3 rAWorld = pxgVec3(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
        const PxgVec3 rBWorld = pxgVec3(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
        const uint histSlot = p.pre->nbD6RigidJoints + p.pre->nbD6ArtiJoints + w.wb;
        const bool hasHist = (uint64_t(p.history) != 0ull) && (histSlot < p.historySlots);
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);

        if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && nbRows == 3u)
        {
            const bool useFixedPointPen = (p.state->genAllPointLock != 0u);
            AvbdJointHistory hist;
            bool warm = false;
            if (hasHist)
            {
                hist = p.history[histSlot];
                warm = (hist.mask == 7u) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
                    (hist.numRows == 3u) && (hist.pointInitialized != 0u) &&
                    (hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
                    avbdIsFiniteV3(hist.pointLocalA) && avbdIsFiniteV3(hist.pointLocalB);
            }

            PxgVec3 localA = pxgVec3Zero();
            PxgVec3 localB = pxgVec3Zero();
            if (warm)
            {
                localA = hist.pointLocalA;
                localB = hist.pointLocalB;
            }
            else
            {
                PxgVec3 trueRA = rAWorld;
                avbdDetectCpuPreppedPointLockSpv(cd, srcRows, startA, startB, w.flags, trueRA);
                localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? trueRA : pxgQuatRotateInv(startA.q, trueRA);
                localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
            }

            const AvbdGpuLivePose lpA = iter.livePoses[bA];
            const AvbdGpuLivePose lpB = iter.livePoses[bB];
            PxgTransform poseA = avbdTransformIdentity();
            PxgTransform poseB = avbdTransformIdentity();
            if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { poseA.p = lpA.p; poseA.q = lpA.q; }
            if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { poseB.p = lpB.p; poseB.q = lpB.q; }
            if (!avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
                return false;

            const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, localA);
            const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, localB);
            const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (poseA.p + armA);
            const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (poseB.p + armB);
            const PxgVec3 diff = pA - pB;

            jr->pLinA = poseA.p; jr->qLinA = poseA.q;
            jr->pLinB = poseB.p; jr->qLinB = poseB.q;
            jr->pointLocalA = localA; jr->pointLocalB = localB;
            jr->body0WorldOffset = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : armA;
            jr->numRows = 3u;

            bool outForce = false;
            float sharedMinL = -PXG_MAX_F32;
            float sharedMaxL = PXG_MAX_F32;
            for (uint r = 0u; r < 3u; ++r)
            {
                const Px1DConstraint c1d = srcRows[rowStart + r];
                if ((uint(c1d.flags) & PXG_1D_eOUTPUT_FORCE) != 0u)
                    outForce = true;
                sharedMinL = max(sharedMinL, -c1d.maxImpulse);
                sharedMaxL = min(sharedMaxL, -c1d.minImpulse);
            }
            const uint rowFlagBits = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | (outForce ? AVBD_GEN_ROW_OUTPUT_FORCE : 0u);
            for (uint r = 0u; r < 3u; ++r)
            {
                const PxgVec3 axis = pxgVec3(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
                jr->jLinA[r] = axis; jr->jLinB[r] = -axis;
                jr->jAngA[r] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
                jr->jAngB[r] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
                const float dr = avbdVec3Comp(diff, r);
                jr->C[r] = dr;
                jr->C0[r] = dr;
                jr->minLambda[r] = sharedMinL; jr->maxLambda[r] = sharedMaxL;
                jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
                avbdJrSetRowFlags(jr, r, rowFlagBits);
                jr->lambda[r] = warm ? clamp(hist.lambda[r] * lamWarm, sharedMinL, sharedMaxL) : 0.0f;
                jr->rho[r] = useFixedPointPen ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(hist.rho[r]) : AVBD_JOINT_RHO_INIT);
                if (!avbdIsFiniteF(dr))
                    return false;
            }
            avbdGenFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
            return true;
        }

        PxgVec3 linErrVec = pxgVec3Zero();
        for (uint r = 0u; r < nbRows; ++r)
        {
            const Px1DConstraint c1d = srcRows[rowStart + r];
            if ((uint(c1d.flags) & (PXG_1D_eSPRING | PXG_1D_eANGULAR_CONSTRAINT)) == 0u &&
                c1d.minImpulse < 0.0f && c1d.maxImpulse > 0.0f &&
                c1d.velocityTarget == 0.0f &&
                abs(pxgDot(c1d.linear0, c1d.linear0) - 1.0f) < 1.0e-3f &&
                pxgDot(c1d.linear0 - c1d.linear1, c1d.linear0 - c1d.linear1) < 1.0e-6f)
            {
                linErrVec = linErrVec + c1d.linear0 * c1d.geometricError;
            }
        }
        const PxgVec3 rawPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? rAWorld : (startA.p + rAWorld);
        const PxgVec3 rawPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : (startB.p + rBWorld);
        const PxgVec3 rawDiff = rawPA - rawPB;
        const PxgVec3 dShiftV = rawDiff - linErrVec * 2.0f;
        const PxgVec3 dDirV = rawDiff - linErrVec;
        const PxgVec3 effRA = (pxgDot(dShiftV, dShiftV) < pxgDot(dDirV, dDirV)) ? (rAWorld - linErrVec) : rAWorld;
        const PxgVec3 localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? effRA : pxgQuatRotateInv(startA.q, effRA);
        const PxgVec3 localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
        const PxgVec3 startPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (startA.p + effRA);
        const PxgVec3 startPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (startB.p + rBWorld);
        const PxgVec3 startDiff = startPA - startPB;
        const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
        const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
        const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(startDiff, startDiff)));

        AvbdJointHistory histGen;
        bool canWarmGen = false;
        if (hasHist)
        {
            histGen = p.history[histSlot];
            canWarmGen = (histGen.mask == 0u) && (histGen.revision == p.revision) &&
                (histGen.wb == w.wb) && (histGen.numRows == nbRows) &&
                (histGen.node[0] == nodeA) && (histGen.node[1] == nodeB);
        }

        jr->pLinA = startA.p; jr->qLinA = startA.q;
        jr->pLinB = startB.p; jr->qLinB = startB.q;
        jr->pointLocalA = localA; jr->pointLocalB = localB;
        jr->body0WorldOffset = effRA;
        jr->numRows = nbRows;

        for (uint r = 0u; r < nbRows; ++r)
        {
            const Px1DConstraint c1d = srcRows[rowStart + r];
            jr->jLinA[r] = c1d.linear0;
            jr->jAngA[r] = c1d.angular0;
            jr->jLinB[r] = -c1d.linear1;
            jr->jAngB[r] = -c1d.angular1;
            jr->C[r] = c1d.geometricError;
            jr->C0[r] = c1d.geometricError;

            float minL = -c1d.maxImpulse;
            float maxL = -c1d.minImpulse;
            uint rFlags = AVBD_GEN_ROW_ACTIVE;
            if (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f)
                rFlags |= AVBD_GEN_ROW_UNILATERAL;
            if ((uint(c1d.flags) & PXG_1D_eOUTPUT_FORCE) != 0u)
                rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

            float lam = canWarmGen ? (histGen.lambda[r] * lamWarm) : 0.0f;
            float rho = canWarmGen ? avbdGenWarmRho(histGen.rho[r]) : AVBD_JOINT_RHO_INIT;
            if ((uint(c1d.flags) & PXG_1D_eSPRING) != 0u)
            {
                rFlags |= AVBD_GEN_ROW_DRIVE;
                const float k = max(c1d.mods0, 0.0f);
                const float dOverDt = max(c1d.mods1, 0.0f) * invDt;
                jr->driveK[r] = k;
                jr->driveDOverDt[r] = dOverDt;
                jr->driveVelTarget[r] = c1d.velocityTarget * dt;
                if ((uint(c1d.flags) & PXG_1D_eACCELERATION_SPRING) != 0u)
                    rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
                if ((uint(c1d.flags) & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
                {
                    maxL = min(maxL, 0.0f);
                    rFlags |= AVBD_GEN_ROW_UNILATERAL;
                }
                else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && dt > 0.0f)
                {
                    minL *= invDt;
                    maxL *= invDt;
                }
                lam = 0.0f;
                rho = k + dOverDt;
                if (!(rho > 0.0f))
                    rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            }
            else
            {
                jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
                lam = clamp(lam, minL, maxL);
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) == 0u &&
                    (uint(c1d.flags) & PXG_1D_eANGULAR_CONSTRAINT) == 0u &&
                    c1d.velocityTarget == 0.0f &&
                    abs(pxgDot(c1d.linear0, c1d.linear0) - 1.0f) < 1.0e-3f &&
                    pxgDot(c1d.linear0 - c1d.linear1, c1d.linear0 - c1d.linear1) < 1.0e-6f)
                {
                    const PxgVec3 expAngA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(rAWorld, c1d.linear0);
                    const PxgVec3 expAngB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(rBWorld, c1d.linear1);
                    const PxgVec3 dA = c1d.angular0 - expAngA;
                    const PxgVec3 dB = c1d.angular1 - expAngB;
                    if (sqrt(pxgDot(dA, dA)) <= angTolA &&
                        sqrt(pxgDot(dB, dB)) <= angTolB &&
                        abs(c1d.geometricError - pxgDot(c1d.linear0, startDiff)) <= errTol)
                    {
                        rFlags |= AVBD_GEN_ROW_POINT_LOCK;
                    }
                }
            }

            jr->minLambda[r] = minL; jr->maxLambda[r] = maxL;
            jr->lambda[r] = lam; jr->rho[r] = rho;
            avbdJrSetRowFlags(jr, r, rFlags);

            if (!avbdIsFiniteV3(jr->jLinA[r]) || !avbdIsFiniteV3(jr->jAngA[r]) ||
                !avbdIsFiniteV3(jr->jLinB[r]) || !avbdIsFiniteV3(jr->jAngB[r]) || !avbdIsFiniteF(jr->C[r]))
                return false;
        }
        avbdGenFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
        return true;
    }

    // 3) GPU D6 joint (rigid or external articulation).
    PxgD6JointData* jArr = (PxgD6JointData*)(isArtiExt ? p.pre->artiJointData : p.pre->rigidJointData);
    const PxgD6JointData j = jArr[w.slot];
    const uint histSlot = isArtiExt ? (p.pre->nbD6RigidJoints + w.slot) : w.slot;
    const AvbdGpuLivePose lpA = iter.livePoses[bA];
    const AvbdGpuLivePose lpB = iter.livePoses[bB];
    PxgTransform poseA = avbdTransformIdentity();
    PxgTransform poseB = avbdTransformIdentity();
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { poseA.p = lpA.p; poseA.q = lpA.q; }
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { poseB.p = lpB.p; poseB.q = lpB.q; }
    const PxgTransform c2b0 = pxgTransformFrom32(j.c2b[0]);
    const PxgTransform c2b1 = pxgTransformFrom32(j.c2b[1]);
    if (!avbdTransformIsValid(c2b0) || !avbdTransformIsValid(c2b1) ||
        !avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
        return false;

    jr->pLinA = poseA.p; jr->qLinA = poseA.q;
    jr->pLinB = poseB.p; jr->qLinB = poseB.q;

    if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u)
    {
        const bool useFixedPointPen = (p.state->genAllPointLock != 0u);
        const AvbdJointHistory hist = p.history[histSlot];
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        const bool warm = initFromHistory && (hist.mask == j.locked) && (hist.revision == p.revision) &&
            (hist.wb == w.wb) && (hist.numRows == 3u) &&
            (hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
            avbdVec3Eq(hist.anchor[0].p, c2b0.p) && avbdQuatEq(hist.anchor[0].q, c2b0.q) &&
            avbdVec3Eq(hist.anchor[1].p, c2b1.p) && avbdQuatEq(hist.anchor[1].q, c2b1.q);

        jr->pointLocalA = c2b0.p; jr->pointLocalB = c2b1.p;
        const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, c2b0.p);
        const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, c2b1.p);
        const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : (poseA.p + armA);
        const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? c2b1.p : (poseB.p + armB);
        const PxgVec3 diff = pA - pB;
        jr->body0WorldOffset = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : armA;
        jr->numRows = 3u;

        const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);
        for (uint r = 0u; r < 3u; ++r)
        {
            const PxgVec3 axis = pxgVec3(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
            jr->jLinA[r] = axis; jr->jLinB[r] = -axis;
            jr->jAngA[r] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
            jr->jAngB[r] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
            const float dr = avbdVec3Comp(diff, r);
            jr->C[r] = dr;
            if (initFromHistory) jr->C0[r] = dr;
            jr->minLambda[r] = -PXG_MAX_F32; jr->maxLambda[r] = PXG_MAX_F32;
            jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
            avbdJrSetRowFlags(jr, r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | AVBD_GEN_ROW_OUTPUT_FORCE);
            if (initFromHistory)
            {
                jr->lambda[r] = warm ? (hist.lambda[r] * lamWarm) : 0.0f;
                jr->rho[r] = useFixedPointPen ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(hist.rho[r]) : AVBD_JOINT_RHO_INIT);
            }
            if (!avbdIsFiniteF(dr))
                return false;
        }
        avbdGenFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
        return true;
    }

    if (uint64_t(p.genScratch1d) == 0ull)
        return false;
    Px1DConstraint* rows1d = p.genScratch1d + jid * AVBD_EMBED_MAX_GEN_ROWS;
    for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
    {
        rows1d[r].linear0 = pxgVec3Zero();
        rows1d[r].geometricError = 0.0f;
        rows1d[r].angular0 = pxgVec3Zero();
        rows1d[r].velocityTarget = 0.0f;
        rows1d[r].linear1 = pxgVec3Zero();
        rows1d[r].minImpulse = -PXG_MAX_F32;
        rows1d[r].angular1 = pxgVec3Zero();
        rows1d[r].maxImpulse = PXG_MAX_F32;
        rows1d[r].mods0 = 0.0f;
        rows1d[r].mods1 = 0.0f;
        rows1d[r].flags = uint16_t(0u);
        rows1d[r].solveHint = uint16_t(0u);
    }

    PxgVec3 cA2w = pxgVec3Zero();
    PxgVec3 cB2w = pxgVec3Zero();
    const bool useExt = (w.flags & AVBD_WORK_EXTENDED_LIMITS) != 0u;
    uint nbRows = pxgD6JointSolverPrep(rows1d, j, poseA, poseB, useExt, cA2w, cB2w);
    if (nbRows > AVBD_EMBED_MAX_GEN_ROWS)
        nbRows = AVBD_EMBED_MAX_GEN_ROWS;

    jr->pointLocalA = pxgVec3Zero();
    jr->pointLocalB = pxgVec3Zero();
    jr->body0WorldOffset = cA2w - poseA.p;

    float prevLam[12];
    float prevRho[12];
    uint prevCount = 0u;
    bool canWarm = false;
    if (initFromHistory)
    {
        const AvbdJointHistory hist = p.history[histSlot];
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        canWarm = (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
            (hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
            avbdVec3Eq(hist.anchor[0].p, c2b0.p) && avbdQuatEq(hist.anchor[0].q, c2b0.q) &&
            avbdVec3Eq(hist.anchor[1].p, c2b1.p) && avbdQuatEq(hist.anchor[1].q, c2b1.q);
        prevCount = hist.numRows;
        const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);
        for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
        {
            prevLam[r] = canWarm ? (hist.lambda[r] * lamWarm) : 0.0f;
            prevRho[r] = canWarm ? avbdGenWarmRho(hist.rho[r]) : AVBD_JOINT_RHO_INIT;
        }
    }
    else
    {
        canWarm = true;
        prevCount = jr->numRows;
        for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
        {
            prevLam[r] = (r < prevCount) ? jr->lambda[r] : 0.0f;
            prevRho[r] = (r < prevCount) ? jr->rho[r] : AVBD_JOINT_RHO_INIT;
        }
    }

    const uint lockedCount = countbits(j.locked & 0x3fu);
    const bool exactMatch = canWarm && (prevCount == nbRows);
    const bool tailAlign = canWarm && !exactMatch && (lockedCount > 0u) && (prevCount >= lockedCount) && (nbRows >= lockedCount);

    jr->numRows = nbRows;
    for (uint r = 0u; r < nbRows; ++r)
    {
        const Px1DConstraint c1d = rows1d[r];
        jr->jLinA[r] = c1d.linear0;
        jr->jAngA[r] = c1d.angular0;
        jr->jLinB[r] = -c1d.linear1;
        jr->jAngB[r] = -c1d.angular1;
        jr->C[r] = c1d.geometricError;
        if (initFromHistory)
            jr->C0[r] = c1d.geometricError;

        float minL = -c1d.maxImpulse;
        float maxL = -c1d.minImpulse;
        uint rFlags = AVBD_GEN_ROW_ACTIVE;
        if (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f)
            rFlags |= AVBD_GEN_ROW_UNILATERAL;
        if ((uint(c1d.flags) & PXG_1D_eOUTPUT_FORCE) != 0u)
            rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

        float lam = 0.0f;
        float rho = AVBD_JOINT_RHO_INIT;
        if (exactMatch)
        {
            lam = prevLam[r];
            rho = prevRho[r];
        }
        else if (tailAlign && r >= (nbRows - lockedCount))
        {
            const uint oldIdx = (prevCount - lockedCount) + (r - (nbRows - lockedCount));
            lam = prevLam[oldIdx];
            rho = prevRho[oldIdx];
        }

        if ((uint(c1d.flags) & PXG_1D_eSPRING) != 0u)
        {
            rFlags |= AVBD_GEN_ROW_DRIVE;
            const float k = max(c1d.mods0, 0.0f);
            const float dOverDt = max(c1d.mods1, 0.0f) * invDt;
            jr->driveK[r] = k;
            jr->driveDOverDt[r] = dOverDt;
            jr->driveVelTarget[r] = c1d.velocityTarget * dt;
            if ((uint(c1d.flags) & PXG_1D_eACCELERATION_SPRING) != 0u)
                rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            if ((uint(c1d.flags) & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
            {
                maxL = min(maxL, 0.0f);
                rFlags |= AVBD_GEN_ROW_UNILATERAL;
            }
            else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && dt > 0.0f)
            {
                minL *= invDt;
                maxL *= invDt;
            }
            lam = 0.0f;
            rho = k + dOverDt;
            if (!(rho > 0.0f))
                rFlags &= ~AVBD_GEN_ROW_ACTIVE;
        }
        else
        {
            jr->driveK[r] = 0.0f; jr->driveDOverDt[r] = 0.0f; jr->driveVelTarget[r] = 0.0f;
            if ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u)
                lam = clamp(lam, minL, maxL);
        }

        jr->minLambda[r] = minL; jr->maxLambda[r] = maxL;
        jr->lambda[r] = lam; jr->rho[r] = rho;
        avbdJrSetRowFlags(jr, r, rFlags);

        if (!avbdIsFiniteV3(jr->jLinA[r]) || !avbdIsFiniteV3(jr->jAngA[r]) ||
            !avbdIsFiniteV3(jr->jLinB[r]) || !avbdIsFiniteV3(jr->jAngB[r]) || !avbdIsFiniteF(jr->C[r]))
            return false;
    }
    avbdGenFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
    return true;
}

float avbdGenEvalBodyScalarEnergySpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter,
    uint b, uint cBegin, uint cEnd, uint jBegin, uint jEnd,
    AvbdGpuBodyPrimal bp, PxgMat33 inertiaF, PxgQuat qTargetF,
    PxgTransform cand, AvbdGpuLivePose* poses, float invH2)
{
    float energy = 0.0f;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
        (b - iter.numRigidBodies) < iter.totalArtiLinks &&
        iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
    {
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[b - iter.numRigidBodies];
        const PxgVec3 dpF = cand.p - bp.target;
        const PxgVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, cand.q);
        const float xv[6] = { dpF.x, dpF.y, dpF.z, dthF.x, dthF.y, dthF.z };
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            float rowSum = 0.0f;
            for (uint cc = 0u; cc < 6u; ++cc)
                rowSum += proxy->effMassInvH2[rr * 6u + cc] * xv[cc];
            energy += 0.5f * xv[rr] * rowSum + xv[rr] * proxy->forceBias[rr];
        }
    }
    else
    {
        const PxgVec3 dp = cand.p - bp.target;
        energy = 0.5f * bp.massInvH2 * pxgDot(dp, dp) +
            avbdEmbedRotationInertialPotential(qTargetF, cand.q, inertiaF).energy;
    }

    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = iter.bodyRowIndices[slot];
        const AvbdGpuRowPrimal row = iter.rowsPrimal[rowIdx];
        if ((row.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const AvbdGpuDual dual = iter.duals[rowIdx];
        PxgVec3 p0, p1;
        const uint b0 = row.bodyA;
        const uint b1 = row.bodyB;
        if ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
        {
            p0 = (b0 == b) ? cand.p : ((b0 != PXG_MAX_U32 && b0 != 0u) ? poses[b0].p : row.normalArmA);
            p1 = (b1 == b) ? cand.p : ((b1 != PXG_MAX_U32 && b1 != 0u) ? poses[b1].p : row.normalArmB);
        }
        else
        {
            p0 = (b0 == b) ? (cand.p + pxgQuatRotate(cand.q, row.normalArmA))
                : ((b0 != PXG_MAX_U32) ? (poses[b0].p + pxgQuatRotate(poses[b0].q, row.normalArmA)) : row.normalArmA);
            p1 = (b1 == b) ? (cand.p + pxgQuatRotate(cand.q, row.normalArmB))
                : ((b1 != PXG_MAX_U32) ? (poses[b1].p + pxgQuatRotate(poses[b1].q, row.normalArmB)) : row.normalArmB);
        }
        const float cx = pxgDot(row.n, p0 - p1) + row.normalBias;
        energy += avbdEmbedBoundedRowEnergy(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
    }

    const bool allPointLock = (p.state->genAllPointLock != 0u);
    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = p.genBodyJointIds[slot];
        const AvbdJointWork w = p.work[jid];
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        const bool isA = (w.solver[0] == b);
        const float scale = isA ? w.invMassScale[0] : w.invMassScale[2];
        if (!(scale > 0.0f) || jr->numRows == 0u)
            continue;
        const bool hasArticInt = (jr->jointFlags & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u;
        AvbdEmbedJointEvalCache jc;
        if (!hasArticInt)
            avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold, b, true, cand, true, false, jc);
        for (uint r = 0u; r < jr->numRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            const float C = hasArticInt
                ? avbdGenEvalRowCSpv(jr, w, r, poses, iter.bodiesCold, iter.artiCoreDesc, b, true, cand)
                : avbdGenEvalRowCCachedSpv(jr, w, r, jc);
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedSpv(jr, r);
                if (drivePen > 0.0f)
                    energy += scale * avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, jr->minLambda[r], jr->maxLambda[r]);
                if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u && jr->lambda[r] != 0.0f)
                    energy += scale * jr->lambda[r] * C;
            }
            else
            {
                const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
                float dummyStep = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(useFixedPointPen, jr->rho[r],
                    jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dummyStep);
                energy += scale * avbdEmbedBoundedRowEnergy(C, hardPen, jr->lambda[r], jr->minLambda[r], jr->maxLambda[r]);
            }
        }
    }
    return energy;
}

bool avbdGenSolvePrimalBodySpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter, uint b, AvbdGpuLivePose* poses, float invH2)
{
    const AvbdGpuLivePose lp = poses[b];
    if (lp.isDynamic == 0u)
        return true;

    const bool hasRows = (iter.counters->words[0] != 0u);
    const uint cBegin = hasRows ? iter.bodyOffsets[b] : 0u;
    const uint cEnd = hasRows ? iter.bodyOffsets[b + 1u] : 0u;
    const uint jBegin = p.genBodyJointOffsets[b];
    const uint jEnd = p.genBodyJointOffsets[b + 1u];
    if (cBegin == cEnd && jBegin == jEnd)
        return true;

    const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
    PxgTransform pose; pose.p = lp.p; pose.q = lp.q;
    const PxgMat33 inertiaF = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));
    const PxgQuat qTargetF = bp.rotationTarget;
    const AvbdEmbedRotPotential rotation = avbdEmbedRotationInertialPotential(qTargetF, pose.q, inertiaF);

    float h[21];
    for (uint i = 0u; i < 21u; ++i) h[i] = 0.0f;
    float rhs[6];
    float initialEnergy = 0.0f;

    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies &&
        (b - iter.numRigidBodies) < iter.totalArtiLinks &&
        iter.artiProxies[b - iter.numRigidBodies].hasEffMass != 0u)
    {
        AvbdGpuArtiProxy* proxy = &iter.artiProxies[b - iter.numRigidBodies];
        const PxgVec3 dpF = pose.p - bp.target;
        const PxgVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, pose.q);
        const float xv[6] = { dpF.x, dpF.y, dpF.z, dthF.x, dthF.y, dthF.z };
        for (uint rr = 0u; rr < 6u; ++rr)
        {
            float rowSum = 0.0f;
            for (uint cc = 0u; cc < 6u; ++cc)
            {
                const float mrc = proxy->effMassInvH2[rr * 6u + cc];
                rowSum += mrc * xv[cc];
                if (cc >= rr)
                    h[avbdSymIdx(rr, cc)] = mrc;
            }
            rhs[rr] = -(proxy->forceBias[rr] + rowSum);
            initialEnergy += 0.5f * xv[rr] * rowSum + xv[rr] * proxy->forceBias[rr];
        }
    }
    else
    {
        const float massInvH2F = bp.massInvH2;
        const PxgVec3 dp0 = pose.p - bp.target;
        rhs[0] = -dp0.x * massInvH2F;
        rhs[1] = -dp0.y * massInvH2F;
        rhs[2] = -dp0.z * massInvH2F;
        rhs[3] = -rotation.gradient.x;
        rhs[4] = -rotation.gradient.y;
        rhs[5] = -rotation.gradient.z;
        h[avbdSymIdx(0u, 0u)] = massInvH2F;
        h[avbdSymIdx(1u, 1u)] = massInvH2F;
        h[avbdSymIdx(2u, 2u)] = massInvH2F;
        h[avbdSymIdx(3u, 3u)] = rotation.gn00;
        h[avbdSymIdx(3u, 4u)] = rotation.gn01;
        h[avbdSymIdx(3u, 5u)] = rotation.gn02;
        h[avbdSymIdx(4u, 4u)] = rotation.gn11;
        h[avbdSymIdx(4u, 5u)] = rotation.gn12;
        h[avbdSymIdx(5u, 5u)] = rotation.gn22;
        initialEnergy = 0.5f * massInvH2F * pxgDot(dp0, dp0) + rotation.energy;
    }

    bool scalarObjective = true;
    bool anyNonlinearOrBound = (cBegin != cEnd);

    // 1) Incident contacts.
    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = iter.bodyRowIndices[slot];
        const AvbdGpuRowPrimal row = iter.rowsPrimal[rowIdx];
        if ((row.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const AvbdGpuDual dual = iter.duals[rowIdx];
        const PxgVec3 t1 = pxgCross(row.n, row.t0);
        bool stick = false;
        const PxgVec3 coord = avbdRowCoordinatesSpv(poses, row, t1);
        const PxgVec3 f = avbdRowForceSpv(row, dual, coord, stick);

        const bool side = (row.bodyB == b);
        const uint numAxes = (row.friction > 0.0f) ? 3u : 1u;
        if (row.friction > 0.0f)
            scalarObjective = false;
        else
            initialEnergy += avbdEmbedBoundedRowEnergy(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);

        const PxgVec3 localNArm = side ? row.normalArmB : row.normalArmA;
        const PxgVec3 rotNArm = pxgQuatRotate(pose.q, localNArm);
        const PxgVec3 normalArm = ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? pxgVec3Zero() : rotNArm;
        const PxgVec3 tangentArm = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
            ? rotNArm
            : pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);

        for (uint axis = 0u; axis < numAxes; ++axis)
        {
            const PxgVec3 axV = (axis == 0u) ? row.n : ((axis == 1u) ? row.t0 : t1);
            const PxgVec3 v = side ? -axV : axV;
            const PxgVec3 wv = pxgCross((axis != 0u) ? tangentArm : normalArm, v);
            const float jv[6] = { v.x, v.y, v.z, wv.x, wv.y, wv.z };
            const float pen = avbdVec3Comp(dual.penalty, axis);
            const float fAxis = avbdVec3Comp(f, axis);
            for (uint a = 0u; a < 6u; ++a)
            {
                rhs[a] -= jv[a] * fAxis;
                const float penJa = pen * jv[a];
                for (uint k = a; k < 6u; ++k)
                    h[avbdSymIdx(a, k)] += penJa * jv[k];
            }
        }
    }

    // 2) Incident general joints.
    const bool allPointLock = (p.state->genAllPointLock != 0u);
    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = p.genBodyJointIds[slot];
        const AvbdJointWork w = p.work[jid];
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        const bool isA = (w.solver[0] == b);
        const float linScale = isA ? w.invMassScale[0] : w.invMassScale[2];
        const float angScale = isA ? w.invMassScale[1] : w.invMassScale[3];
        if ((linScale <= 0.0f && angScale <= 0.0f) || jr->numRows == 0u)
            continue;
        if (linScale != angScale)
            scalarObjective = false;
        const float crossScale = (linScale == angScale) ? linScale : sqrt(linScale * angScale);
        const bool hasArticInt = (jr->jointFlags & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u;
        if (hasArticInt)
            anyNonlinearOrBound = true;

        AvbdEmbedJointEvalCache jc;
        if (!hasArticInt)
            avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold, b, true, pose, true, false, jc);

        for (uint r = 0u; r < jr->numRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            PxgVec3 jLin = isA ? jr->jLinA[r] : jr->jLinB[r];
            PxgVec3 jAng = isA ? jr->jAngA[r] : jr->jAngB[r];
            float C = 0.0f;
            if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u)
            {
                const AvbdGpuLivePose lp0 = poses[w.solver[0]];
                const AvbdGpuLivePose lp1 = poses[w.solver[1]];
                PxgTransform tA; tA.p = lp0.p; tA.q = lp0.q;
                PxgTransform tB; tB.p = lp1.p; tB.q = lp1.q;
                PxgVec3 jLA, jAA, jLB, jAB;
                if (uint64_t(iter.artiCoreDesc) != 0ull && avbdGenEvalArticRowLiveSpv(jr, w, r, iter.artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
                {
                    jLin = isA ? jLA : jLB;
                    jAng = isA ? jAA : jAB;
                }
                else
                {
                    C = jr->C[r];
                }
            }
            else
            {
                C = avbdGenEvalRowCCachedSpv(jr, w, r, jc);
            }

            float f = 0.0f;
            float pen = 0.0f;
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedSpv(jr, r);
                const float extF = ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u) ? jr->lambda[r] : 0.0f;
                if (!(drivePen > 0.0f) && extF == 0.0f)
                    continue;
                if (drivePen > 0.0f)
                {
                    const float raw = drivePen * C;
                    const float minL = jr->minLambda[r];
                    const float maxL = jr->maxLambda[r];
                    if (raw < minL || raw > maxL)
                        anyNonlinearOrBound = true;
                    f = clamp(raw, minL, maxL);
                    pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
                    if (scalarObjective)
                        initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL);
                }
                if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u && extF != 0.0f)
                {
                    f += extF;
                    if (scalarObjective)
                        initialEnergy += linScale * extF * C;
                }
            }
            else
            {
                const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
                float dummyStep = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(useFixedPointPen, jr->rho[r],
                    jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dummyStep);
                const float raw = jr->lambda[r] + hardPen * C;
                const float minL = jr->minLambda[r];
                const float maxL = jr->maxLambda[r];
                if (scalarObjective)
                    initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, hardPen, jr->lambda[r], minL, maxL);
                if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL)
                    anyNonlinearOrBound = true;
                f = clamp(raw, minL, maxL);
                if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u && !(raw < maxL))
                    continue;
                pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
            }

            const float jl[3] = { jLin.x, jLin.y, jLin.z };
            const float ja[3] = { jAng.x, jAng.y, jAng.z };
            if (linScale > 0.0f)
            {
                const float fLin = f * linScale;
                const float pLin = pen * linScale;
                for (uint a = 0u; a < 3u; ++a)
                {
                    rhs[a] -= jl[a] * fLin;
                    const float pJa = pLin * jl[a];
                    for (uint k = a; k < 3u; ++k)
                        h[avbdSymIdx(a, k)] += pJa * jl[k];
                }
            }
            if (angScale > 0.0f)
            {
                const float fAng = f * angScale;
                const float pAng = pen * angScale;
                for (uint a = 0u; a < 3u; ++a)
                {
                    rhs[3u + a] -= ja[a] * fAng;
                    const float pJa = pAng * ja[a];
                    for (uint k = a; k < 3u; ++k)
                        h[avbdSymIdx(3u + a, 3u + k)] += pJa * ja[k];
                }
                if (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u && (rf & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                {
                    const PxgVec3 rWorld = jc.selfArm;
                    const float rSq = pxgDot(rWorld, rWorld);
                    const float gStiff = -(isA ? 1.0f : -1.0f) * f * pxgDot(jr->jLinA[r], rWorld);
                    if (gStiff > 0.0f && rSq > 1.0e-12f)
                    {
                        const float gs = gStiff * angScale;
                        const float invRSq = 1.0f / rSq;
                        const float uv[3] = { rWorld.x, rWorld.y, rWorld.z };
                        for (uint a = 0u; a < 3u; ++a)
                            for (uint k = a; k < 3u; ++k)
                                h[avbdSymIdx(3u + a, 3u + k)] += gs * ((a == k ? 1.0f : 0.0f) - uv[a] * uv[k] * invRSq);
                    }
                }
            }
            if (crossScale > 0.0f && pen > 0.0f)
            {
                const float pCross = pen * crossScale;
                for (uint a = 0u; a < 3u; ++a)
                {
                    const float pJa = pCross * jl[a];
                    for (uint k = 0u; k < 3u; ++k)
                        h[avbdSymIdx(a, 3u + k)] += pJa * ja[k];
                }
            }
        }
    }

    const float grad[6] = { -rhs[0], -rhs[1], -rhs[2], -rhs[3], -rhs[4], -rhs[5] };
    float xv[6];
    if (!avbdEmbedLdlt6(h, rhs, bp.lockFlags, xv))
        return false;

    PxgVec3 dp = pxgVec3(xv[0], xv[1], xv[2]);
    PxgVec3 dth = pxgVec3(xv[3], xv[4], xv[5]);
    const float angMag = sqrt(pxgDot(dth, dth));
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
    {
        const float sc = AVBD_EMBED_MAX_ROT_STEP / angMag;
        dp = dp * sc;
        dth = dth * sc;
    }

    const bool fastQuad = !anyNonlinearOrBound && angMag <= 0.005f &&
        pxgDot(dp, dp) <= (1.0e-6f * iter.lengthScale * iter.lengthScale);
    if (scalarObjective && !fastQuad)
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
                const float slope =
                    grad[0] * accDp.x + grad[1] * accDp.y + grad[2] * accDp.z +
                    grad[3] * accDth.x + grad[4] * accDth.y + grad[5] * accDth.z;
                const float trialEnergy = avbdGenEvalBodyScalarEnergySpv(p, iter, b, cBegin, cEnd, jBegin, jEnd,
                    bp, inertiaF, qTargetF, cand, poses, invH2);
                if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
                {
                    poses[b].p = cand.p;
                    poses[b].q = cand.q;
                    return true;
                }
            }
            fraction *= 0.5f;
        }
        return true;
    }

    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    poses[b].p = pose.p;
    poses[b].q = pose.q;
    return true;
}

bool avbdGenUpdateJointDualSpv(AvbdJointProgram p, AvbdIterativeSolveData iter, uint jid, float invH2)
{
    const AvbdJointWork w = p.work[jid];
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    if ((w.flags & AVBD_WORK_DISABLED) != 0u || jr->numRows == 0u)
        return true;

    const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
    const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];
    const bool allPointLock = (p.state->genAllPointLock != 0u);
    const bool hasArticInt = (jr->jointFlags & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u;
    AvbdEmbedJointEvalCache jc;
    if (!hasArticInt)
        avbdEmbedBuildJointEvalCacheSpv(jr, w, iter.livePoses, iter.bodiesCold, PXG_MAX_U32, false, avbdTransformIdentity(), false, false, jc);

    const float linMob = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
        ? (((bcA.isDynamic != 0u) ? (bcA.invMass * w.invMassScale[0]) : 0.0f) +
           ((bcB.isDynamic != 0u) ? (bcB.invMass * w.invMassScale[2]) : 0.0f))
        : 0.0f;

    for (uint r = 0u; r < jr->numRows; ++r)
    {
        const uint rf = avbdJrGetRowFlags(jr, r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
            continue;
        if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) == 0u)
                jr->lambda[r] = 0.0f;
            continue;
        }
        const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
        float dualStep = jr->rho[r];
        avbdEmbedHardJointPenaltyCached(useFixedPointPen, jr->rho[r],
            jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dualStep);
        if (linMob > 1.0e-12f && (rf & AVBD_GEN_ROW_POINT_LOCK) != 0u && invH2 > 0.0f)
            dualStep = dualStep / (1.0f + (dualStep / invH2) * linMob);
        const float C = hasArticInt
            ? avbdGenEvalRowCSpv(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity())
            : avbdGenEvalRowCCachedSpv(jr, w, r, jc);
        const float retention = useFixedPointPen ? AVBD_POINT_LOCK_DUAL_DECAY_VAL : 1.0f;
        const float nextL = clamp(jr->lambda[r] * retention + dualStep * C, jr->minLambda[r], jr->maxLambda[r]);
        jr->lambda[r] = nextL;
        if (!useFixedPointPen && nextL > jr->minLambda[r] && nextL < jr->maxLambda[r])
        {
            const bool angRow = (pxgDot(jr->jLinA[r], jr->jLinA[r]) < 1.0e-12f && pxgDot(jr->jLinB[r], jr->jLinB[r]) < 1.0e-12f);
            const float rowBeta = angRow ? (AVBD_JOINT_BETA_VAL * AVBD_JOINT_BETA_ANG_SCALE) : AVBD_JOINT_BETA_VAL;
            jr->rho[r] = min(AVBD_JOINT_RHO_MAX_VAL, jr->rho[r] + rowBeta * abs(C));
        }
        if (!avbdIsFiniteF(jr->lambda[r]) || !avbdIsFiniteF(jr->rho[r]))
            return false;
    }
    return true;
}

void avbdGenCommitCoupledBodyVelocitySpv(AvbdIterativeSolveData iter, uint b, float invDt)
{
    const AvbdGpuLivePose lp = iter.livePoses[b];
    const AvbdGpuBodyCold bc = iter.bodiesCold[b];
    PxgVec3 lin, ang;
    avbdPairPoseVelocity(lp.p, bc.startPose.p, lp.q, bc.startPose.q, invDt, lin, ang);
    AvbdVelocityPair vp;
    vp.linear = lin;
    vp.angular = ang;
    iter.velocities[b] = vp;
}

void avbdGenCommitJointWritebackSpv(
    AvbdJointProgram p, PxgSolverCoreDesc* sc, AvbdIterativeSolveData iter, uint jid, float dt)
{
    const AvbdJointWork w = p.work[jid];
    if ((w.flags & AVBD_WORK_HYBRID_SKIP) != 0u)
        return;
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
    const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];

    if ((w.flags & AVBD_WORK_ARTIC_INTERNAL) != 0u)
    {
        const uint artiRemapId = w.slot;
        const uint linkId = w.wb;
        PxgArticulation* arti = &iter.artiCoreDesc->articulations[artiRemapId];
        uint8_t* jPtr = ((uint8_t*)arti->joints) + linkId * 544u;
        const uint jointType = avbdSpvLdU8(jPtr, 535u);
        const PxgTransform childPose = avbdSpvLdTransform(jPtr, 28u);
        const uint histIdx = artiRemapId * p.maxArtiLinks + linkId;
        if (uint64_t(p.artiHistory) != 0ull && histIdx < p.totalArtiHistorySlots)
        {
            AvbdJointArtiHistory* ah = &p.artiHistory[histIdx];
            ah->valid = 1u;
            ah->revision = p.revision;
            ah->jointType = jointType;
            uint motionMask = 0u;
            for (uint ax = 0u; ax < AVBD_ARTI_AXIS_COUNT; ++ax)
            {
                motionMask |= (avbdSpvLdU8(jPtr, 522u + ax) & 0x7u) << (ax * 3u);
                ah->rho[ax] = AVBD_JOINT_RHO_INIT;
            }
            ah->motionMask = motionMask;
            for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
            {
                if (r < jr->numRows && (avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) == 0u)
                {
                    ah->lambda[r] = jr->lambda[r];
                    const uint ax = avbdJrGetArticAxisSpv(jr, r);
                    if (ax < AVBD_ARTI_AXIS_COUNT)
                        ah->rho[ax] = max(ah->rho[ax], jr->rho[r]);
                }
                else
                {
                    ah->lambda[r] = 0.0f;
                }
            }
        }

        PxgVec3 fWorld = pxgVec3Zero();
        PxgVec3 tauComWorld = pxgVec3Zero();
        for (uint r = 0u; r < jr->numRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            float force = jr->lambda[r];
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                float df = 0.0f;
                if (drivePen > 0.0f)
                {
                    const float C = avbdGenEvalRowCSpv(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity());
                    df = clamp(drivePen * C, jr->minLambda[r], jr->maxLambda[r]);
                }
                force = df + jr->lambda[r];
            }
            fWorld = fWorld + jr->jLinB[r] * (-force);
            tauComWorld = tauComWorld + jr->jAngB[r] * (-force);
        }
        const AvbdGpuLivePose lpB = iter.livePoses[w.solver[1]];
        const PxgVec3 dW = pxgQuatRotate(lpB.q, childPose.p);
        const PxgVec3 tauJointWorld = tauComWorld - pxgCross(dW, fWorld);
        const PxgQuat qChildJoint = lpB.q * childPose.q;
        PxgUnAlignedSpatialVector outInc;
        outInc.top = pxgQuatRotateInv(qChildJoint, fWorld);
        outInc.bottom = pxgQuatRotateInv(qChildJoint, tauJointWorld);
        arti->linkIncomingJointForces[linkId] = outInc;
        return;
    }

    const bool isCpuPrepped = (w.flags & AVBD_WORK_CPU_PREPPED) != 0u;
    const bool isArtiExt = (w.flags & AVBD_WORK_ARTIC_EXTERNAL) != 0u;
    const uint histSlot = isCpuPrepped
        ? (p.pre->nbD6RigidJoints + p.pre->nbD6ArtiJoints + w.wb)
        : (isArtiExt ? (p.pre->nbD6RigidJoints + w.slot) : w.slot);
    const bool hasHist = (uint64_t(p.history) != 0ull) && (histSlot < p.historySlots);
    if (hasHist)
    {
        AvbdJointHistory* h = &p.history[histSlot];
        h->revision = p.revision;
        h->wb = w.wb;
        h->numRows = jr->numRows;
        h->pointLocalA = jr->pointLocalA;
        h->pointLocalB = jr->pointLocalB;
        h->node[0] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[w.solver[0]].nodeIndex;
        h->node[1] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[w.solver[1]].nodeIndex;
        if (!isCpuPrepped)
        {
            PxgD6JointData* jArr = (PxgD6JointData*)(isArtiExt ? p.pre->artiJointData : p.pre->rigidJointData);
            const PxgD6JointData j = jArr[w.slot];
            h->mask = j.locked;
            h->pointInitialized = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && p.state->genAllPointLock != 0u) ? 1u : 0u;
            h->anchor[0] = pxgTransformFrom32(j.c2b[0]);
            h->anchor[1] = pxgTransformFrom32(j.c2b[1]);
        }
        else
        {
            const bool isPtLock = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u) && (jr->numRows == 3u);
            h->mask = isPtLock ? 7u : 0u;
            h->pointInitialized = isPtLock ? 1u : 0u;
        }
    }

    PxgVec3 lin = pxgVec3Zero();
    PxgVec3 ang = pxgVec3Zero();
    for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
    {
        if (r < jr->numRows)
        {
            if (hasHist)
            {
                p.history[histSlot].lambda[r] = jr->lambda[r];
                p.history[histSlot].rho[r] = jr->rho[r];
            }
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) == (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
            {
                float force = jr->lambda[r];
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float drivePen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                    const float C = avbdGenEvalRowCSpv(jr, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity());
                    force = clamp(drivePen * C, jr->minLambda[r], jr->maxLambda[r]);
                }
                const float impulse = -force * dt;
                lin = lin + jr->jLinA[r] * impulse;
                ang = ang + jr->jAngA[r] * impulse;
            }
        }
        else if (hasHist)
        {
            p.history[histSlot].lambda[r] = 0.0f;
            p.history[histSlot].rho[r] = 0.0f;
        }
    }

    if ((w.flags & AVBD_WORK_DISABLED) == 0u)
        ang = ang - pxgCross(jr->body0WorldOffset, lin);

    const bool broken = (w.flags & AVBD_WORK_DISABLED) == 0u &&
        (((w.linBreakForce < PXG_MAX_F32) && sqrt(pxgDot(lin, lin)) > w.linBreakForce * dt) ||
         ((w.angBreakForce < PXG_MAX_F32) && sqrt(pxgDot(ang, ang)) > w.angBreakForce * dt));

    PxgConstraintWriteback* wbArr = (PxgConstraintWriteback*)sc->constraintWriteBack;
    wbArr[w.wb].linearImpulse_broken = float4(lin.x, lin.y, lin.z, asfloat(broken ? 1u : 0u));
    wbArr[w.wb].angularImpulse = float4(ang.x, ang.y, ang.z, 0.0f);
}

uint avbdGenColorKeySpv(uint b, uint* cOff, uint* jOff)
{
    const uint deg = (cOff[b + 1u] - cOff[b]) + (jOff[b + 1u] - jOff[b]);
    return avbdRigidColorKeyFromDeg(b, deg);
}

// Shared Stage 1-3 (CSR scan, joint scatter, pairLane ping-pong, LDF graph coloring)
// used by both avbdGpuGeneralJointCoopLaunch and avbdGpuFeatherstoneInitCoopLaunch (128 threads, 1 group).
bool avbdGenColorGraphAndScatterSpv(
    AvbdJointProgram jobs, AvbdIterativeSolveData iter,
    uint tid, bool resetExtraFlags)
{
    const uint numSolverBodies = iter.totalBodies;
    const uint numRows = iter.counters->words[0];
    AvbdGpuLivePose* poses = iter.livePoses;

    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        jobs.genColorCounts[tid] = 0u;
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        jobs.genColorRoundCounts[tid] = 0u;
    if (numRows == 0u)
    {
        for (uint b = tid; b <= numSolverBodies; b += 128u)
            iter.bodyOffsets[b] = 0u;
    }
    pxgStorageGroupBarrier();

    uint carryJ = 0u;
    uint carryA = 0u;
    const uint numTiles = (numSolverBodies + 127u) / 128u;
    for (uint tileIdx = 0u; tileIdx < numTiles; ++tileIdx)
    {
        const uint b = tileIdx * 128u + tid;
        const bool dyn = (b < numSolverBodies) && (poses[b].isDynamic != 0u);
        const uint jCnt = dyn ? jobs.bodyJointCount[b] : 0u;
        const uint cCnt = dyn ? iter.bodyRowCounts[b] : 0u;
        const uint act = (jCnt > 0u || cCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            pxgStorageGroupBarrier();
        }
        if (b < numSolverBodies)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            jobs.genBodyJointOffsets[b] = exclJ;
            jobs.genBodyJointCursors[b] = exclJ;
            iter.bodiesCold[b].pairLane = (jCnt > 0u || (b >= iter.numRigidBodies && dyn)) ? 1u : 0u;
            if (act != 0u)
            {
                jobs.genActiveBodies[exclA] = b;
                jobs.genBodyColors[b] = 0xFFFFFFFFu;
            }
            else
            {
                jobs.genBodyColors[b] = 0xFFFFFFFEu;
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        jobs.genBodyJointOffsets[numSolverBodies] = carryJ;
        jobs.state->numGenActiveBodies = carryA;
        if (resetExtraFlags)
        {
            jobs.state->numGenColors = 0u;
            jobs.state->genOverflowCount = 0u;
            jobs.state->genAllPointLock = 0u;
            jobs.state->genHasHardJoint = 0u;
            jobs.state->genHasContact = (numRows > 0u) ? 1u : 0u;
        }
        if (carryJ > jobs.maxGenJointRefs)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
    }
    pxgStorageGroupBarrier();

    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
    {
        avbdGenReportRejectSpv(jobs, iter, tid);
        return false;
    }

    // Scatter joint IDs onto dynamic endpoints.
    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        const AvbdJointWork w = jobs.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_FS_LOOP)) != 0u)
            continue;
        if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
        {
            const uint dst = pxgAtomicAdd(&jobs.genBodyJointCursors[w.solver[0]], 1u);
            jobs.genBodyJointIds[dst] = jid;
        }
        if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
        {
            const uint dst = pxgAtomicAdd(&jobs.genBodyJointCursors[w.solver[1]], 1u);
            jobs.genBodyJointIds[dst] = jid;
        }
    }
    pxgStorageGroupBarrier();

    // Ping-pong propagate pairLane across contact-connected components.
    if (numRows > 0u)
    {
        for (uint b = tid; b < numSolverBodies; b += 128u)
            jobs.genBodyJointCursors[b] = iter.bodiesCold[b].pairLane;
        pxgStorageGroupBarrier();

        for (uint pass = 0u; pass < 64u; ++pass)
        {
            if (tid == 0u)
                jobs.state->nextGroupCursor = 0u;
            pxgStorageGroupBarrier();

            for (uint r = tid; r < numRows; r += 128u)
            {
                const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
                const uint bA = row.bodyA;
                const uint bB = row.bodyB;
                if (bA < numSolverBodies && bB < numSolverBodies &&
                    poses[bA].isDynamic != 0u && poses[bB].isDynamic != 0u)
                {
                    const uint pA = iter.bodiesCold[bA].pairLane;
                    const uint pB = iter.bodiesCold[bB].pairLane;
                    if (pA != 0u && pB == 0u)
                    {
                        pxgAtomicExch(&jobs.genBodyJointCursors[bB], 1u);
                        pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
                    }
                    else if (pB != 0u && pA == 0u)
                    {
                        pxgAtomicExch(&jobs.genBodyJointCursors[bA], 1u);
                        pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (jobs.state->nextGroupCursor == 0u)
                break;
            for (uint b = tid; b < numSolverBodies; b += 128u)
                iter.bodiesCold[b].pairLane = jobs.genBodyJointCursors[b];
            pxgStorageGroupBarrier();
        }

        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
            const uint bA = row.bodyA;
            const uint bB = row.bodyB;
            const bool coupledA = (bA < numSolverBodies) && (poses[bA].isDynamic != 0u) && (iter.bodiesCold[bA].pairLane != 0u);
            const bool coupledB = (bB < numSolverBodies) && (poses[bB].isDynamic != 0u) && (iter.bodiesCold[bB].pairLane != 0u);
            if (coupledA || coupledB)
                iter.rowsPrimal[r].flags |= AVBD_GPU_ROW_COUPLED_JOINT;
        }
        pxgStorageGroupBarrier();
    }

    // Speculative LDF vertex coloring over combined joint + contact graph.
    const uint numActive = jobs.state->numGenActiveBodies;
    if (numActive > 0u)
    {
        uint localCommitted0 = 0u;
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = jobs.genActiveBodies[k];
            jobs.genBodyJointCursors[b] = 0u;
            const uint pB = avbdGenColorKeySpv(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
            bool conflict = false;

            const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
            for (uint s = cBegin; s < cEnd && !conflict; ++s)
            {
                const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                if (other >= numSolverBodies || poses[other].isDynamic == 0u)
                    continue;
                const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                if (pO > pB || (pO == pB && other > b))
                    conflict = true;
            }
            const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
            for (uint s = jBegin; s < jEnd && !conflict; ++s)
            {
                const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                if (other == 0u || other >= numSolverBodies || poses[other].isDynamic == 0u)
                    continue;
                const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                if (pO > pB || (pO == pB && other > b))
                    conflict = true;
            }
            if (!conflict)
            {
                jobs.genBodyColors[b] = 0u;
                ++localCommitted0;
            }
        }
        gAvbdEmbedShJ[tid] = localCommitted0;
        pxgStorageGroupBarrier();
        for (uint s = 64u; s > 0u; s >>= 1u)
        {
            if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
            pxgStorageGroupBarrier();
        }
        uint coloredSoFar = gAvbdEmbedShJ[0];
        if (tid == 0u)
        {
            jobs.genColorRoundCounts[0] = coloredSoFar;
            jobs.genColorCounts[0] = coloredSoFar;
        }
        pxgStorageGroupBarrier();

        if (coloredSoFar < numActive)
        {
            for (uint r = 1u; r < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++r)
            {
                const uint roundTag = (r + 1u) << 8u;
                for (uint k = tid; k < numActive; k += 128u)
                {
                    const uint b = jobs.genActiveBodies[k];
                    if (jobs.genBodyColors[b] != 0xFFFFFFFFu)
                        continue;
                    uint usedMask = 0u;
                    const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
                    for (uint s = cBegin; s < cEnd; ++s)
                    {
                        const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                        const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                        if (other >= numSolverBodies || poses[other].isDynamic == 0u)
                            continue;
                        const uint oc = jobs.genBodyColors[other];
                        if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                            usedMask |= (1u << oc);
                    }
                    const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
                    for (uint s = jBegin; s < jEnd; ++s)
                    {
                        const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                        const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                        if (other == 0u || other >= numSolverBodies || poses[other].isDynamic == 0u)
                            continue;
                        const uint oc = jobs.genBodyColors[other];
                        if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                            usedMask |= (1u << oc);
                    }
                    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                    jobs.genBodyJointCursors[b] = roundTag | freeCol;
                }
                pxgStorageGroupBarrier();

                uint localCommitted = 0u;
                for (uint k = tid; k < numActive; k += 128u)
                {
                    const uint b = jobs.genActiveBodies[k];
                    if (jobs.genBodyColors[b] != 0xFFFFFFFFu)
                        continue;
                    const uint myTag = jobs.genBodyJointCursors[b];
                    const uint pB = avbdGenColorKeySpv(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    bool conflict = false;

                    const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
                    for (uint s = cBegin; s < cEnd && !conflict; ++s)
                    {
                        const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                        const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                        if (other >= numSolverBodies || poses[other].isDynamic == 0u)
                            continue;
                        if (jobs.genBodyJointCursors[other] == myTag)
                        {
                            const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                            if (pO > pB || (pO == pB && other > b))
                                conflict = true;
                        }
                    }
                    const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
                    for (uint s = jBegin; s < jEnd && !conflict; ++s)
                    {
                        const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                        const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                        if (other == 0u || other >= numSolverBodies || poses[other].isDynamic == 0u)
                            continue;
                        if (jobs.genBodyJointCursors[other] == myTag)
                        {
                            const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                            if (pO > pB || (pO == pB && other > b))
                                conflict = true;
                        }
                    }
                    if (!conflict)
                    {
                        const uint freeCol = myTag & 0xFFu;
                        jobs.genBodyColors[b] = freeCol;
                        if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                            pxgAtomicAdd(&jobs.genColorCounts[freeCol], 1u);
                        ++localCommitted;
                    }
                }
                gAvbdEmbedShJ[tid] = localCommitted;
                pxgStorageGroupBarrier();
                for (uint s = 64u; s > 0u; s >>= 1u)
                {
                    if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                    pxgStorageGroupBarrier();
                }
                const uint rAdded = gAvbdEmbedShJ[0];
                if (tid == 0u)
                    jobs.genColorRoundCounts[r] = rAdded;
                coloredSoFar += rAdded;
                pxgStorageGroupBarrier();
                if (coloredSoFar >= numActive)
                    break;
            }
        }

        if (tid == 0u)
        {
            uint nAct = 0u;
            for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
            {
                jobs.genColorCursors[c] = 0u;
                if (jobs.genColorCounts[c] > 0u)
                    gAvbdEmbedShJ[nAct++] = c;
            }
            for (uint i = 1u; i < nAct; ++i)
            {
                const uint key = gAvbdEmbedShJ[i];
                const uint keyCnt = jobs.genColorCounts[key];
                uint j = i;
                while (j > 0u && jobs.genColorCounts[gAvbdEmbedShJ[j - 1u]] < keyCnt)
                {
                    gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
                    --j;
                }
                gAvbdEmbedShJ[j] = key;
            }
            uint off = 0u;
            for (uint idx = 0u; idx < nAct; ++idx)
            {
                const uint origC = gAvbdEmbedShJ[idx];
                const uint cnt = jobs.genColorCounts[origC];
                jobs.genColorOffsets[idx] = off;
                jobs.genColorCursors[origC] = off;
                off += cnt;
            }
            jobs.genColorOffsets[nAct] = off;
            jobs.state->numGenColors = nAct;
            jobs.state->genOverflowCount = 0u;
        }
        pxgStorageGroupBarrier();

        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = jobs.genActiveBodies[k];
            const uint col = jobs.genBodyColors[b];
            if (col < AVBD_EMBED_MAX_GEN_COLORS)
            {
                const uint dst = pxgAtomicAdd(&jobs.genColorCursors[col], 1u);
                jobs.genColorBodies[dst] = b;
            }
            else
            {
                const uint dst = pxgAtomicAdd(&jobs.state->genOverflowCount, 1u);
                jobs.genOverflowBodies[dst] = b;
            }
        }
        pxgStorageGroupBarrier();
    }
    return true;
}

// ===========================================================================
// Mode A helpers (SPIR-V)
// ===========================================================================

bool avbdSweepDisjointPairSpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter, uint id, uint it, uint N, float dt, float invDt)
{
    AvbdJointWork* w = &p.work[id];
    PxgD6JointData* jArr = (PxgD6JointData*)p.pre->rigidJointData;
    const PxgD6JointData j = jArr[w->slot];
    const AvbdJointHistory hist = p.history[w->slot];
    const float invH2 = invDt * invDt;

    bool warm = (it == 0u) && (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w->wb);
    AvbdModeAEndpoint body[2];
    PxgTransform anchor[2];
    PxgVec3 startPos[2];
    PxgVec3 startVel[2];
    for (uint b = 0u; b < 2u; ++b)
    {
        const AvbdGpuBodyCold bc = iter.bodiesCold[w->solver[b]];
        const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[w->solver[b]];
        anchor[b] = pxgTransformFrom32(j.c2b[b]);
        const float minInvI = min(bc.invInertia.x, min(bc.invInertia.y, bc.invInertia.z));
        if (!(bc.invMass > 0.0f) || !avbdIsFiniteF(bc.invMass) || !avbdIsFiniteV3(bc.invInertia) || minInvI <= 0.0f ||
            !avbdTransformIsValid(bc.startPose) || !avbdIsFiniteV3(bc.velocity) || !avbdIsFiniteV3(bc.angularVelocity) ||
            !avbdTransformIsValid(anchor[b]))
            return false;
        warm = warm && (hist.node[b] == bc.nodeIndex) &&
            avbdVec3Eq(anchor[b].p, hist.anchor[b].p) && avbdQuatEq(anchor[b].q, hist.anchor[b].q);
        startPos[b] = bc.startPose.p;
        startVel[b] = bc.velocity;
        body[b].invMass = bc.invMass;
        body[b].invInertia = bc.invInertia;
        body[b].qStart = bc.startPose.q;
        body[b].qHat = bp.rotationTarget;
        body[b].massInvH2 = bp.massInvH2;
        body[b].i00 = bp.i00; body[b].i11 = bp.i11; body[b].i22 = bp.i22;
        body[b].i01 = bp.i01; body[b].i02 = bp.i02; body[b].i12 = bp.i12;
    }

    const PxgVec3 distance = startPos[0] - startPos[1];
    const PxgVec3 originStart = (startVel[0] + startVel[1]) * (-0.5f * dt);
    const PxgVec3 halfTravel = (startVel[0] - startVel[1]) * (0.5f * dt);

    AvbdJointPartial h;
    if (it == 0u)
    {
        for (uint i = 0u; i < 6u; ++i)
        {
            if (i < N)
            {
                h.lambda[i] = warm ? avbdGenWarmLambda(hist.lambda[i]) : 0.0f;
                h.rho[i] = (N == 3u) ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(hist.rho[i]) : AVBD_JOINT_RHO_INIT);
            }
            else
            {
                h.lambda[i] = 0.0f;
                h.rho[i] = 0.0f;
            }
        }
        h.p[0] = halfTravel;
        h.p[1] = -halfTravel;
        h.q[0] = body[0].qHat;
        h.q[1] = body[1].qHat;
    }
    else
    {
        h = w->partial;
    }

    body[0].pStart = originStart; body[0].pHat = halfTravel;
    body[1].pStart = originStart; body[1].pHat = -halfTravel;
    body[0].p = (it == 0u) ? body[0].pHat : h.p[0];
    body[1].p = (it == 0u) ? body[1].pHat : h.p[1];
    body[0].q = (it == 0u) ? body[0].qHat : h.q[0];
    body[1].q = (it == 0u) ? body[1].qHat : h.q[1];

    AvbdModeARows rows;
    PxgVec3 wForce, wTorque;
    if (!avbdModeABuildGeometry(N, false, anchor[0], anchor[1], distance, body[0], body[1], h.lambda, h.rho, rows, wForce, wTorque, dt, invH2))
        return false;

    float delta[12];
    float grad[12];
    if (!avbdModeASolveProposal(N, body[0], body[1], distance, rows, delta, grad))
        return false;

    PxgVec3 accP0, accP1;
    PxgQuat accQ0, accQ1;
    if (!avbdModeAAdmitStep(N, body[0], body[1], anchor[0], anchor[1], rows, delta, grad, accP0, accQ0, accP1, accQ1))
        return false;

    body[0].p = accP0; body[0].q = accQ0;
    body[1].p = accP1; body[1].q = accQ1;

    if (!avbdModeABuildGeometry(N, true, anchor[0], anchor[1], distance, body[0], body[1], h.lambda, h.rho, rows, wForce, wTorque, dt, invH2))
        return false;

    if (it + 1u < AVBD_GPU_ITERATIONS)
    {
        h.p[0] = body[0].p; h.p[1] = body[1].p;
        h.q[0] = body[0].q; h.q[1] = body[1].q;
        for (uint i = N; i < 6u; ++i) { h.lambda[i] = 0.0f; h.rho[i] = 0.0f; }
        w->partial = h;
        return true;
    }

    if (!avbdIsFiniteV3(wForce) || !avbdIsFiniteV3(wTorque))
        return false;
    for (uint b = 0u; b < 2u; ++b)
    {
        PxgVec3 v, omg;
        avbdPairPoseVelocity(body[b].p, body[b].pStart, body[b].q, body[b].qStart, invDt, v, omg);
        const PxgVec3 outP = startPos[b] + (body[b].p - body[b].pStart);
        if (!avbdIsFiniteV3(outP) || !avbdQuatIsValid(body[b].q) || !avbdIsFiniteV3(v) || !avbdIsFiniteV3(omg))
            return false;
        w->next.end[b].p = outP;
        w->next.end[b].q = body[b].q;
        w->next.end[b].v = v;
        w->next.end[b].w = omg;
    }
    for (uint i = 0u; i < 6u; ++i)
    {
        w->next.lambda[i] = (i < N) ? h.lambda[i] : 0.0f;
        w->next.rho[i] = (i < N) ? h.rho[i] : 0.0f;
    }
    w->reaction.force = wForce;
    w->reaction.torque = wTorque;
    return true;
}

void avbdCommitDisjointPairSpv(
    AvbdJointProgram p, PxgSolverCoreDesc* sc, AvbdIterativeSolveData iter, uint id, float dt)
{
    const AvbdJointWork w = p.work[id];
    if ((w.flags & AVBD_WORK_HYBRID_SKIP) != 0u)
        return;
    PxgD6JointData* jArr = (PxgD6JointData*)p.pre->rigidJointData;
    const PxgD6JointData j = jArr[w.slot];
    AvbdJointHistory* h = &p.history[w.slot];
    h->mask = j.locked;
    h->revision = p.revision;
    h->wb = w.wb;
    for (uint e = 0u; e < 2u; ++e)
    {
        const uint b = w.solver[e];
        iter.livePoses[b].p = w.next.end[e].p;
        iter.livePoses[b].q = w.next.end[e].q;
        AvbdVelocityPair vp;
        vp.linear = w.next.end[e].v;
        vp.angular = w.next.end[e].w;
        iter.velocities[b] = vp;
        h->node[e] = iter.bodiesCold[b].nodeIndex;
        h->anchor[e] = pxgTransformFrom32(j.c2b[e]);
    }
    for (uint k = 0u; k < 6u; ++k)
    {
        h->lambda[k] = w.next.lambda[k];
        h->rho[k] = w.next.rho[k];
    }
    PxgConstraintWriteback* wbArr = (PxgConstraintWriteback*)sc->constraintWriteBack;
    const PxgVec3 v = w.reaction.force * dt;
    const PxgVec3 a = w.reaction.torque * dt;
    wbArr[w.wb].linearImpulse_broken = float4(v.x, v.y, v.z, 0.0f);
    wbArr[w.wb].angularImpulse = float4(a.x, a.y, a.z, 0.0f);
}

// ===========================================================================
// SPIR-V Entry Points (6 kernels)
// ===========================================================================

void avbdResolveAnyEndpointSpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter, PxgPrePrepDesc* pre,
    PxgNodeIndex node, uint e, uint numSolverBodies,
    out uint bOut, out bool dynOut, inout uint wFlags, inout uint faultOut)
{
    bOut = 0u;
    dynOut = false;
    if (pxgNodeIndexIsStaticBody(node))
    {
        wFlags |= (e != 0u) ? AVBD_WORK_STATIC_B : AVBD_WORK_STATIC_A;
        return;
    }
    const uint nid = pxgNodeIndexId(node);
    if (pxgNodeIndexIsArticulation(node))
    {
        if (nid >= p.nodes || uint64_t(iter.artiCoreDesc) == 0ull)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[nid].articulationRemapId;
        if (artiRemapId >= iter.totalArticulationCapacity)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint base = iter.artiLinkBase[artiRemapId];
        if (base == 0xFFFFFFFFu)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint b = base + pxgNodeIndexArticulationLinkId(node);
        if (b >= numSolverBodies)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        bOut = b;
        dynOut = (iter.bodiesCold[b].isDynamic != 0u);
        if (!dynOut)
            wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
        return;
    }
    if (nid >= p.nodes)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    const uint b = pre->solverBodyIndices[nid];
    if (b == 0u || b >= iter.numRigidBodies)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    const AvbdGpuBodyCold bc = iter.bodiesCold[b];
    if (bc.nodeIndex != nid)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    bOut = b;
    dynOut = (bc.isDynamic != 0u);
    if (!dynOut)
        wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numSolverBodies = iter.totalBodies;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gtid.x;

    if (tid == 0u)
    {
        p.state->mode = 0u;
        p.state->anyContact = 0u;
        p.state->anyShared = 0u;
        p.state->anyGeneral = 0u;
        p.state->numJointGroups = 0u;
        p.state->numGroups = 0u;
        p.state->numNets32 = 0u;
        p.state->numNets128 = 0u;
        p.state->numPorts = 0u;
        p.state->nextGroupCursor = 0u;
        p.state->numGenActiveBodies = 0u;
        p.state->numGenColors = 0u;
        p.state->genOverflowCount = 0u;
        p.state->genAllPointLock = 1u;
        p.state->genHasHardJoint = 0u;
        p.state->genHasContact = 0u;
        p.state->genConvergedSweeps = 0u;
        p.state->genStepConverged = 0u;

        const uint expectedRigid = p.pre->numTotalConstraints + p.pre->numTotalStaticConstraints;
        const uint expectedArtiExt = p.pre->numTotalArtiConstraints +
            p.pre->numTotalStaticArtiConstraints + p.pre->numTotalSelfArtiConstraints;
        const bool badDt = !(dt > 0.0f) || !avbdIsFiniteF(dt) || !avbdIsFiniteF(invDt) || !avbdIsFiniteF(invDt * invDt);
        const bool badCount = (p.rigidJointCount != expectedRigid) ||
            (p.artiExtJointCount != expectedArtiExt) ||
            (p.count != p.rigidJointCount + p.artiExtJointCount + p.artiIntJointCount) ||
            ((p.dense != 0u) && (p.staticCount != 0u || p.artiExtJointCount != 0u || p.artiIntJointCount != 0u || p.count != p.pre->nbD6RigidJoints));
        if (p.unsupported != 0u || badDt || badCount)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        if (iter.nbActiveArticulations > 0u)
            p.state->anyGeneral = 1u;
    }
    if (p.count > 0u || iter.nbActiveArticulations > 0u)
    {
        for (uint b = tid; b < numSolverBodies; b += 128u)
        {
            p.bodyJointCount[b] = 0u;
            p.bodyGroupId[b] = PXG_MAX_U32;
        }
    }
    pxgStorageGroupBarrier();

    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
    {
        avbdGenReportRejectSpv(p, iter, tid);
        return;
    }
    if (p.count == 0u)
    {
        if (iter.nbActiveArticulations > 0u && tid == 0u)
            p.state->mode = AVBD_JOINT_MODE_GENERAL_COLORED;
        return;
    }

    PxgPrePrepDesc* pre = p.pre;
    const uint artiExtEnd = p.rigidJointCount + p.artiExtJointCount;

    for (uint id = tid; id < p.count; id += 128u)
    {
        uint fault = 0u;
        if (id >= artiExtEnd)
        {
            const uint localIntId = id - artiExtEnd;
            const uint packed = p.artiJointOwner[localIntId];
            const uint activeArtiIdx = packed >> 16u;
            const uint linkId = packed & 0xFFFFu;
            PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
            if (uint64_t(artiDesc) == 0ull || activeArtiIdx >= iter.nbActiveArticulations)
            {
                fault = AVBD_FAULT_ENDPOINT;
            }
            else
            {
                const uint nodeIndex = pxgNodeIndexId(artiDesc->islandNodeIndices[activeArtiIdx + artiDesc->articulationOffset]);
                const uint artiRemapId = artiDesc->mBodySimBufferDeviceData[nodeIndex].articulationRemapId;
                PxgArticulation* arti = &artiDesc->articulations[artiRemapId];
                const uint numLinks = avbdSpvLdU16((uint8_t*)arti, 16u);
                const uint base = iter.artiLinkBase[artiRemapId];
                if (linkId == 0u || linkId >= numLinks || base == 0xFFFFFFFFu)
                {
                    fault = AVBD_FAULT_ENDPOINT;
                }
                else
                {
                    const uint parentLinkId = arti->parents[linkId];
                    const uint bA = base + parentLinkId;
                    const uint bB = base + linkId;
                    if (parentLinkId >= numLinks || bA >= numSolverBodies || bB >= numSolverBodies || bA == bB)
                    {
                        fault = AVBD_FAULT_ENDPOINT;
                    }
                    else
                    {
                        AvbdJointWork* w = &p.work[id];
                        w->solver[0] = bA;
                        w->solver[1] = bB;
                        w->slot = artiRemapId;
                        w->wb = linkId;
                        w->locked = 0u;
                        w->linBreakForce = PXG_MAX_F32;
                        w->angBreakForce = PXG_MAX_F32;
                        w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f; w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;
                        const bool dynA = (iter.bodiesCold[bA].isDynamic != 0u);
                        const bool dynB = (iter.bodiesCold[bB].isDynamic != 0u);
                        uint wFlags = AVBD_WORK_ARTIC_INTERNAL;
                        if (!dynA) wFlags |= AVBD_WORK_KIN_A;
                        if (!dynB) wFlags |= AVBD_WORK_KIN_B;
                        if (!dynA && !dynB) wFlags |= AVBD_WORK_DISABLED;
                        w->flags = wFlags;
                        pxgAtomicExch(&p.state->anyGeneral, 1u);
                        if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                        {
                            if (dynA) { pxgAtomicAdd(&p.bodyJointCount[bA], 1u); pxgAtomicCAS(&iter.bodiesCold[bA].pairLane, 0u, id + 1u); }
                            if (dynB) { pxgAtomicAdd(&p.bodyJointCount[bB], 1u); pxgAtomicCAS(&iter.bodiesCold[bB].pairLane, 0u, id + 1u); }
                        }
                    }
                }
            }
            if (fault != 0u) pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], fault);
            continue;
        }

        const bool isArtiExt = (id >= p.rigidJointCount);
        const uint uid = isArtiExt
            ? pre->mArtiConstraintUniqueIndices[id - p.rigidJointCount]
            : ((p.dense != 0u) ? id : pre->mConstraintUniqueIndices[id]);
        if ((isArtiExt || p.dense == 0u) && uid >= p.edges)
            fault = AVBD_FAULT_EDGE;
        const uint slot = (fault != 0u) ? 0u : ((isArtiExt || p.dense == 0u) ? pre->mNpOutputIndices[uid] : id);
        const uint nbD6 = isArtiExt ? pre->nbD6ArtiJoints : pre->nbD6RigidJoints;
        const uint totalSlots = isArtiExt ? p.totalArtiJoints : p.totalRigidJoints;
        const bool isCpuPrepped = (fault == 0u) && (slot >= nbD6);
        if (fault == 0u && (slot >= totalSlots || (isCpuPrepped && !isArtiExt && p.dense != 0u)))
            fault = AVBD_FAULT_DATA;

        if (fault == 0u)
        {
            AvbdJointWork* w = &p.work[id];
            w->slot = slot;
            if (isCpuPrepped)
            {
                w->wb = pre->mContactConstantData[uid].mConstraintWriteBackIndex;
                if (w->wb >= p.writebacks)
                {
                    fault = AVBD_FAULT_WRITEBACK;
                }
                else
                {
                    PxgConstraintData* cdArr = (PxgConstraintData*)(isArtiExt ? pre->artiConstraintData : pre->constraintData);
                    const PxgConstraintData cd = cdArr[slot];
                    const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
                    w->locked = 0u;
                    if (rowMeta.x == 0u)
                    {
                        w->flags = AVBD_WORK_CPU_PREPPED | AVBD_WORK_DISABLED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                        w->linBreakForce = PXG_MAX_F32; w->angBreakForce = PXG_MAX_F32;
                        w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f; w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;
                        w->solver[0] = 0u; w->solver[1] = 0u;
                        pxgAtomicExch(&p.state->anyGeneral, 1u);
                    }
                    else
                    {
                        const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
                        if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                            s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                        {
                            fault = AVBD_FAULT_SCOPE;
                        }
                        else
                        {
                            const uint cFlags = rowMeta.y;
                            w->linBreakForce = cd.mRaWorld_linBreakForceW.w;
                            w->angBreakForce = cd.mRbWorld_angBreakForceW.w;
                            w->invMassScale[0] = s.x; w->invMassScale[1] = s.y; w->invMassScale[2] = s.z; w->invMassScale[3] = s.w;
                            uint wFlags = AVBD_WORK_CPU_PREPPED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                            if ((cFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                            if (w->linBreakForce != PXG_MAX_F32 || w->angBreakForce != PXG_MAX_F32) wFlags |= AVBD_WORK_HAS_BREAK;
                            if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                            const PartitionNodeData nd = ((PartitionNodeData*)pre->mPartitionNodeData)[uid];
                            uint bEnd0 = 0u, bEnd1 = 0u;
                            bool d0 = false, d1 = false;
                            avbdResolveAnyEndpointSpv(p, iter, pre, nd.mNodeIndex0, 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                            if (fault == 0u)
                                avbdResolveAnyEndpointSpv(p, iter, pre, nd.mNodeIndex1, 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                            if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                                fault = AVBD_FAULT_ENDPOINT;
                            if (fault == 0u && !d0 && !d1)
                                wFlags |= AVBD_WORK_DISABLED;
                            if (fault == 0u)
                            {
                                if (!isArtiExt && (wFlags & AVBD_WORK_DISABLED) == 0u && rowMeta.x == 3u)
                                {
                                    Px1DConstraint* srcRows = (Px1DConstraint*)pre->constraintRows;
                                    const PxgTransform stA = (wFlags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bEnd0].startPose;
                                    const PxgTransform stB = (wFlags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bEnd1].startPose;
                                    PxgVec3 dummyRA = pxgVec3Zero();
                                    if (avbdDetectCpuPreppedPointLockSpv(cd, srcRows, stA, stB, wFlags, dummyRA))
                                        wFlags |= AVBD_WORK_POINT_LOCK;
                                }
                                w->flags = wFlags; w->solver[0] = bEnd0; w->solver[1] = bEnd1;
                                pxgAtomicExch(&p.state->anyGeneral, 1u);
                                if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                                {
                                    if ((wFlags & AVBD_WORK_POINT_LOCK) == 0u)
                                        pxgAtomicExch(&p.state->genAllPointLock, 0u);
                                    if (d0)
                                    {
                                        pxgAtomicAdd(&p.bodyJointCount[bEnd0], 1u);
                                        if (iter.bodyRowCounts[bEnd0] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                        pxgAtomicCAS(&iter.bodiesCold[bEnd0].pairLane, 0u, id + 1u);
                                    }
                                    if (d1)
                                    {
                                        pxgAtomicAdd(&p.bodyJointCount[bEnd1], 1u);
                                        if (iter.bodyRowCounts[bEnd1] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                        pxgAtomicCAS(&iter.bodiesCold[bEnd1].pairLane, 0u, id + 1u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                PxgConstraintPrePrep* cpArr = (PxgConstraintPrePrep*)(isArtiExt ? pre->artiConstraintPrePrep : pre->rigidConstraintPrePrep);
                const PxgConstraintPrePrep cp = cpArr[slot];
                w->wb = cp.writebackIndex;
                if ((isArtiExt || p.dense == 0u) && w->wb != pre->mContactConstantData[uid].mConstraintWriteBackIndex)
                    fault = AVBD_FAULT_MISMATCH;
                else if (w->wb >= p.writebacks)
                    fault = AVBD_FAULT_WRITEBACK;
                else
                {
                    PxgD6JointData* jArr = (PxgD6JointData*)(isArtiExt ? pre->artiJointData : pre->rigidJointData);
                    const PxgD6JointData j = jArr[slot];
                    const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
                    if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                        s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                    {
                        fault = AVBD_FAULT_SCOPE;
                    }
                    else
                    {
                        w->locked = j.locked;
                        w->linBreakForce = cp.mLinBreakForce;
                        w->angBreakForce = cp.mAngBreakForce;
                        w->invMassScale[0] = s.x; w->invMassScale[1] = s.y; w->invMassScale[2] = s.z; w->invMassScale[3] = s.w;

                        uint wFlags = isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u;
                        if ((cp.mFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                        if ((cp.mFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                        if ((cp.mFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                        const bool hasBreak = (cp.mLinBreakForce != PXG_MAX_F32 || cp.mAngBreakForce != PXG_MAX_F32);
                        const bool hasMassScale = (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f);
                        if (hasBreak) wFlags |= AVBD_WORK_HAS_BREAK;
                        if (hasMassScale) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                        uint bEnd0 = 0u, bEnd1 = 0u;
                        bool d0 = false, d1 = false;
                        avbdResolveAnyEndpointSpv(p, iter, pre, cp.mNodeIndexA, 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                        if (fault == 0u)
                            avbdResolveAnyEndpointSpv(p, iter, pre, cp.mNodeIndexB, 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                        if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                            fault = AVBD_FAULT_ENDPOINT;
                        if (fault == 0u && !d0 && !d1)
                            wFlags |= AVBD_WORK_DISABLED;

                        if (fault == 0u)
                        {
                            const bool disabled = (wFlags & AVBD_WORK_DISABLED) != 0u;
                            const bool hasStaticOrKin = (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B | AVBD_WORK_KIN_A | AVBD_WORK_KIN_B)) != 0u;
                            const bool modeABLock = (j.locked == 7u || j.locked == 63u);
                            const bool needsGeneral = isArtiExt || disabled || hasStaticOrKin || !modeABLock ||
                                j.limited != 0u || j.driving != 0u || hasMassScale || hasBreak;
                            PxgConstraintData* cdRigid = (PxgConstraintData*)pre->constraintData;
                            if (!needsGeneral && p.dense == 0u &&
                                cdRigid[slot].mNumRows_Flags_StartIndex.x != ((j.locked == 7u) ? 3u : 6u))
                            {
                                fault = AVBD_FAULT_PREPARATION;
                            }
                            else
                            {
                                if (!isArtiExt && j.locked == 7u && j.limited == 0u && j.driving == 0u && !disabled)
                                    wFlags |= AVBD_WORK_POINT_LOCK;
                                else if (!disabled)
                                    pxgAtomicExch(&p.state->genAllPointLock, 0u);
                                w->flags = wFlags; w->solver[0] = bEnd0; w->solver[1] = bEnd1;
                                if (needsGeneral) pxgAtomicExch(&p.state->anyGeneral, 1u);
                                if (!disabled && isArtiExt && iter.useFeatherstoneCoupling != 0u && j.locked == 7u &&
                                    j.limited == 0u && j.driving == 0u && !hasMassScale &&
                                    bEnd0 >= iter.numRigidBodies && bEnd1 >= iter.numRigidBodies &&
                                    pxgNodeIndexId(cp.mNodeIndexA) == pxgNodeIndexId(cp.mNodeIndexB))
                                {
                                    // Mode C owns bodyGroupId exclusively here. Link the rows once per tree
                                    // and leave them out of the independent proxy incidence counts.
                                    const uint a = iter.artiLinkOwner[bEnd0 - iter.numRigidBodies] >> 16u;
                                    const uint root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
                                    w->flags = wFlags | AVBD_WORK_FS_LOOP;
                                    p.genRows[id].nextFsLoop = pxgAtomicExch(&p.bodyGroupId[root], id);
                                    pxgAtomicAdd(&iter.artiProxies[root - iter.numRigidBodies].loopCount, 1u);
                                    continue;
                                }
                                if (!disabled)
                                {
                                    if (d0)
                                    {
                                        const uint deg = pxgAtomicAdd(&p.bodyJointCount[bEnd0], 1u);
                                        if (!isArtiExt && (deg > 0u || iter.bodiesCold[bEnd0].lockFlags != 0u))
                                            pxgAtomicExch(&p.state->anyShared, 1u);
                                        if (iter.bodyRowCounts[bEnd0] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                        pxgAtomicCAS(&iter.bodiesCold[bEnd0].pairLane, 0u, id + 1u);
                                    }
                                    if (d1)
                                    {
                                        const uint deg = pxgAtomicAdd(&p.bodyJointCount[bEnd1], 1u);
                                        if (!isArtiExt && (deg > 0u || iter.bodiesCold[bEnd1].lockFlags != 0u))
                                            pxgAtomicExch(&p.state->anyShared, 1u);
                                        if (iter.bodyRowCounts[bEnd1] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                        pxgAtomicCAS(&iter.bodiesCold[bEnd1].pairLane, 0u, id + 1u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (fault != 0u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], fault);
    }
    pxgStorageGroupBarrier();

    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
    {
        avbdGenReportRejectSpv(p, iter, tid);
        return;
    }

    // Contactless disjoint 2-body pairs -> Mode A; all coupled/general/articulation -> Mode C.
    const bool useGeneral = (p.state->anyGeneral != 0u) || (p.state->anyContact != 0u) || (p.state->anyShared != 0u);
    if (tid == 0u)
        p.state->mode = useGeneral ? AVBD_JOINT_MODE_GENERAL_COLORED : AVBD_JOINT_MODE_DISJOINT_PAIRS;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairs(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numRows = iter.counters->words[0];
    const uint numColors = iter.counters->words[3];
    const uint overflowCount = iter.counters->words[4];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gtid.x;
    AvbdGpuLivePose* poses = iter.livePoses;

    for (uint it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
    {
        for (uint k = tid; k < jobs.count; k += 128u)
        {
            const uint N = (jobs.work[k].locked == 7u) ? 3u : 6u;
            if (!avbdSweepDisjointPairSpv(jobs, iter, k, it, N, dt, invDt))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }

        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = iter.colorOffsets[c];
            const uint cEnd = iter.colorOffsets[c + 1u];
            for (uint k = cBegin + tid; k < cEnd; k += 128u)
            {
                const uint b = iter.colorBodies[k];
                if (iter.bodiesCold[b].pairLane == 0u)
                    avbdSolvePrimalBodySpv(b, poses, iter);
            }
            pxgStorageGroupBarrier();
        }
        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                {
                    const uint b = iter.overflowBodies[k];
                    if (iter.bodiesCold[b].pairLane == 0u)
                        avbdSolvePrimalBodySpv(b, poses, iter);
                }
            }
            pxgStorageGroupBarrier();
        }
        for (uint r = tid; r < numRows; r += 128u)
            avbdUpdateDualRowSpv(r, poses, iter, dt);

        pxgStorageGroupBarrier();
        if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        {
            avbdGenReportRejectSpv(jobs, iter, tid);
            return;
        }
        pxgStorageGroupBarrier();
    }

    for (uint k = tid; k < jobs.count; k += 128u)
        avbdCommitDisjointPairSpv(jobs, solverCoreDesc, iter, k, dt);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuCoupledJointCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_COUPLED_NETWORK)
        return;
    // Slang avbdGpuJointSetupCoopLaunch routes all coupled topologies to Mode C.
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGeneralJointCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numSolverBodies = iter.totalBodies;
    const uint numRows = iter.counters->words[0];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;
    AvbdGpuLivePose* poses = iter.livePoses;

    if (!avbdGenColorGraphAndScatterSpv(jobs, iter, tid, false))
        return;

    const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    if (tid == 0u)
    {
        // Only engage fixed-penalty point-lock approximation above Mode B's 128-edge threshold
        // (chainmail-scale nets); smaller point-lock systems use exact canonical AVBD hard AL.
        jobs.state->genAllPointLock = (hasArti || jobs.count <= 128u) ? 0u : 1u;
        jobs.state->genHasHardJoint = 0u;
        jobs.state->genHasContact = (numRows > 0u) ? 1u : 0u;
    }
    pxgStorageGroupBarrier();

    if (!hasArti && jobs.count > 128u)
    {
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            const AvbdJointWork w = jobs.work[jid];
            if ((w.flags & AVBD_WORK_DISABLED) == 0u && (w.flags & AVBD_WORK_POINT_LOCK) == 0u)
                pxgAtomicExch(&jobs.state->genAllPointLock, 0u);
        }
        pxgStorageGroupBarrier();
    }

    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        if (!avbdGenRefreshJointSpv(jobs, iter, jid, true, dt, invDt))
        {
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
            continue;
        }
        const AvbdJointWork w = jobs.work[jid];
        if ((w.flags & AVBD_WORK_DISABLED) == 0u)
        {
            AvbdGeneralJointRows* jr = &jobs.genRows[jid];
            for (uint r = 0u; r < jr->numRows; ++r)
            {
                const uint rf = avbdJrGetRowFlags(jr, r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u && (rf & AVBD_GEN_ROW_DRIVE) == 0u)
                {
                    pxgAtomicExch(&jobs.state->genHasHardJoint, 1u);
                    break;
                }
            }
        }
    }
    pxgStorageGroupBarrier();

    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
    {
        avbdGenReportRejectSpv(jobs, iter, tid);
        return;
    }

    const bool allPointLock = !hasArti && (jobs.state->genAllPointLock != 0u);
    const bool hasHardJoint = (jobs.state->genHasHardJoint != 0u);
    const bool hasContact = (jobs.state->genHasContact != 0u);
    const bool useCheby = allPointLock && !hasContact;
    const uint reqIters = clamp(iter.maxPositionIterations * 4u, 32u, 128u);
    const uint maxIters = allPointLock ? (hasContact ? 24u : 16u)
        : ((hasArti || (hasHardJoint && hasContact && numRows >= 32u)) ? 128u : ((!hasHardJoint && !hasContact) ? 8u : reqIters));
    const uint numActive = jobs.state->numGenActiveBodies;
    const uint numColors = jobs.state->numGenColors;
    const uint overflowCount = jobs.state->genOverflowCount;

    if (useCheby)
    {
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = jobs.genActiveBodies[k];
            const AvbdGpuLivePose lp = poses[b];
            jobs.genChebyPrevP[b] = lp.p;
            jobs.genChebyPrevPrevP[b] = lp.p;
            jobs.genChebyPrevQ[b] = lp.q;
            jobs.genChebyPrevPrevQ[b] = lp.q;
        }
        pxgStorageGroupBarrier();
    }

    float chebyOmega = 1.0f;
    for (uint it = 0u; it < maxIters; ++it)
    {
        if (useCheby)
        {
            for (uint k = tid; k < numActive; k += 128u)
            {
                const uint b = jobs.genActiveBodies[k];
                jobs.genChebyPrevPrevP[b] = jobs.genChebyPrevP[b];
                jobs.genChebyPrevPrevQ[b] = jobs.genChebyPrevQ[b];
                const AvbdGpuLivePose lp = poses[b];
                jobs.genChebyPrevP[b] = lp.p;
                jobs.genChebyPrevQ[b] = lp.q;
            }
            pxgStorageGroupBarrier();
        }

        const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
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
                    if (!avbdGenSolvePrimalBodySpv(jobs, iter, bodyId, poses, invH2))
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
            if (!avbdGenRefreshJointSpv(jobs, iter, jid, false, dt, invDt))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        for (uint r = tid; r < numRows; r += 128u)
            avbdUpdateDualRowSpv(r, poses, iter, dt);
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if (!avbdGenUpdateJointDualSpv(jobs, iter, jid, invH2))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
        {
            avbdGenReportRejectSpv(jobs, iter, tid);
            return;
        }

        if (useCheby && it >= 2u && (it + 1u) < maxIters)
        {
            const float rhoSq = AVBD_GEN_CHEBYSHEV_RHO_VAL * AVBD_GEN_CHEBYSHEV_RHO_VAL;
            chebyOmega = (it == 2u) ? (2.0f / (2.0f - rhoSq)) : (1.0f / (1.0f - rhoSq * chebyOmega * 0.25f));
            chebyOmega = clamp(chebyOmega, 1.0f, 2.0f);
            for (uint k = tid; k < numActive; k += 128u)
            {
                const uint b = jobs.genActiveBodies[k];
                if (iter.bodiesCold[b].lockFlags != 0u)
                    continue;
                const PxgVec3 pPP = jobs.genChebyPrevPrevP[b];
                const PxgVec3 pNext = pPP + (poses[b].p - pPP) * chebyOmega;
                const PxgQuat qPP = jobs.genChebyPrevPrevQ[b];
                PxgQuat qCur = poses[b].q;
                if (qPP.x * qCur.x + qPP.y * qCur.y + qPP.z * qCur.z + qPP.w * qCur.w < 0.0f)
                    qCur = -qCur;
                const PxgQuat qNext = qPP + (qCur - qPP) * chebyOmega;
                const float qMag = sqrt(pxgQuatMagnitudeSquared(qNext));
                if (avbdIsFiniteV3(pNext) && qMag > 1.0e-8f && avbdIsFiniteF(qMag))
                {
                    poses[b].p = pNext;
                    poses[b].q = qNext * (1.0f / qMag);
                }
            }
            pxgStorageGroupBarrier();
        }
    }

    for (uint b = tid; b < numSolverBodies; b += 128u)
    {
        if (poses[b].isDynamic != 0u && iter.bodiesCold[b].pairLane != 0u)
            avbdGenCommitCoupledBodyVelocitySpv(iter, b, invDt);
    }
    for (uint jid = tid; jid < jobs.count; jid += 128u)
        avbdGenCommitJointWritebackSpv(jobs, solverCoreDesc, iter, jid, dt);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPreIntegrateArticulationsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint a = dtid.x;
    if (a >= iter.nbActiveArticulations)
        return;

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    if (uint64_t(artiDesc) == 0ull)
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        return;
    }

    const uint nodeIndex = pxgNodeIndexId(artiDesc->islandNodeIndices[a + artiDesc->articulationOffset]);
    artiDesc->solverBodyIndices[nodeIndex] = a;
    const PxgBodySim bodySim = artiDesc->mBodySimBufferDeviceData[nodeIndex];
    const uint artiRemapId = bodySim.articulationRemapId;
    PxgArticulation* arti = &artiDesc->articulations[artiRemapId];
    uint8_t* artiBytes = (uint8_t*)arti;
    const uint gpuDirtyFlag = avbdSpvLdU32(artiBytes, 8u);
    const uint updateDirty = avbdSpvLdU32(artiBytes, 12u);
    const uint numLinks = avbdSpvLdU16(artiBytes, 16u);
    const uint numJointDofs = avbdSpvLdU16(artiBytes, 18u);
    const uint numSpatialTendons = avbdSpvLdU16(artiBytes, 20u);
    const uint numFixedTendons = avbdSpvLdU16(artiBytes, 22u);
    const uint numMimicJoints = avbdSpvLdU16(artiBytes, 24u);
    const uint artiFlags = avbdSpvLdU8(artiBytes, 26u);
    const uint confiDirty = avbdSpvLdU8(artiBytes, 27u);
    const uint base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];

    if (uint64_t(arti->linkJointRootStateDataBuffer) != 0ull)
    {
        const uint rawBytes = (28u + 3u * 24u) * numLinks + 12u * numJointDofs;
        const uint alignedBytes = (rawBytes + 15u) & ~15u;
        uint* padWords = (uint*)arti->linkJointRootStateDataBuffer;
        for (uint byteOff = rawBytes; byteOff < alignedBytes; byteOff += 4u)
            padWords[byteOff >> 2u] = 0u;
    }

    if (numSpatialTendons > 0u || numFixedTendons > 0u || numMimicJoints > 0u ||
        artiRemapId >= iter.totalArticulationCapacity || base + numLinks > iter.totalBodies)
    {
        PxgUnAlignedSpatialVector z; z.top = pxgVec3Zero(); z.bottom = pxgVec3Zero();
        if (uint64_t(arti->motionAccelerations) != 0ull)
            for (uint l = 0u; l < numLinks; ++l) arti->motionAccelerations[l] = z;
        if (uint64_t(arti->linkIncomingJointForces) != 0ull)
            for (uint l = 0u; l < numLinks; ++l) arti->linkIncomingJointForces[l] = z;
        if (uint64_t(arti->jointAccelerations) != 0ull)
            for (uint d = 0u; d < numJointDofs; ++d) arti->jointAccelerations[d] = 0.0f;
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        return;
    }

    iter.artiLinkBase[artiRemapId] = base;

    for (uint l = 1u; l < numLinks; ++l)
    {
        uint8_t* jPtr = ((uint8_t*)arti->joints) + l * 544u;
        uint8_t* jdPtr = ((uint8_t*)arti->jointData) + l * 8u;
        const uint jointOffset = avbdSpvLdU32(jdPtr, 0u);
        const uint nbDof = avbdSpvLdU8(jdPtr, 4u);
        if (avbdSpvLdU8(jPtr, 534u) != 0u)
        {
            const PxgTransform parentPose = avbdSpvLdTransform(jPtr, 0u);
            const PxgTransform childPose = avbdSpvLdTransform(jPtr, 28u);
            const uint jointType = avbdSpvLdU8(jPtr, 535u);
            arti->relativeQuat[l] = avbdQuatNormalized(childPose.q * pxgQuatConjugate(parentPose.q));
            uint8_t* mmPtr = ((uint8_t*)arti->motionMatrix) + l * 80u;
            for (uint d = 0u; d < nbDof && d < 3u; ++d)
            {
                const uint ind = avbdSpvLdU8(jPtr, 516u + d);
                PxgVec3 cTop, cBot;
                avbdArtiComputeMotionCol(jointType, childPose, ind, cTop, cBot);
                PxgUnAlignedSpatialVector col; col.top = cTop; col.bottom = cBot;
                avbdSpvStSpatialVec(mmPtr, d * 24u, col);
            }
            avbdSpvStU8(jPtr, 534u, 0u);
        }
        if (uint64_t(arti->jointOffsets) != 0ull)
            arti->jointOffsets[l] = jointOffset;
    }

    const float dt = sharedDesc->dt;
    const PxgVec3 gravity = artiDesc->gravity;
    const bool fixBase = (artiFlags & AVBD_ARTI_FLAG_FIX_BASE) != 0u;
    const uint dirtyUnion = gpuDirtyFlag | updateDirty;
    const bool needVelProp = (confiDirty != 0u) ||
        ((dirtyUnion & (AVBD_ARTI_DIRTY_VELOCITIES | AVBD_ARTI_DIRTY_ROOT_VELOCITIES |
                        AVBD_ARTI_DIRTY_POSITIONS | AVBD_ARTI_DIRTY_ROOT_TRANSFORM)) != 0u);

    for (uint l = 0u; l < numLinks; ++l)
    {
        const uint b = base + l;
        iter.bodyRowCounts[b] = 0u;
        iter.velBodyHasStatic[b] = 0u;

        const PxgTransform startPose = arti->linkBody2Worlds[l];
        const PxgArticulationLink link = arti->links[l];
        const float4 invI_invM = avbdSpvLdF4((uint8_t*)arti->linkProps, l * 16u);
        const bool isFixedRoot = (l == 0u) && fixBase;
        const float invMass = isFixedRoot ? 0.0f : invI_invM.w;
        const PxgVec3 invInertia = isFixedRoot ? pxgVec3Zero() : pxgVec3(invI_invM.x, invI_invM.y, invI_invM.z);

        PxgVec3 linVel = pxgVec3Zero();
        PxgVec3 angVel = pxgVec3Zero();
        if (!isFixedRoot)
        {
            if (needVelProp)
            {
                if (l == 0u)
                {
                    if ((gpuDirtyFlag & AVBD_ARTI_DIRTY_ROOT_VELOCITIES) != 0u)
                    {
                        angVel = arti->motionVelocities[0].top;
                        linVel = arti->motionVelocities[0].bottom;
                    }
                    else
                    {
                        linVel = pxgVec3(link.initialLinVelXYZ_invMassW.x, link.initialLinVelXYZ_invMassW.y, link.initialLinVelXYZ_invMassW.z);
                        angVel = pxgVec3(link.initialAngVelXYZ_penBiasClamp.x, link.initialAngVelXYZ_penBiasClamp.y, link.initialAngVelXYZ_penBiasClamp.z);
                    }
                }
                else
                {
                    const uint pIdx = arti->parents[l];
                    const AvbdVelocityPair pVel = iter.velocities[base + pIdx];
                    const PxgVec3 rw = startPose.p - arti->linkBody2Worlds[pIdx].p;
                    PxgVec3 vTop = pVel.angular;
                    PxgVec3 vBot = pVel.linear + pxgCross(-rw, pVel.angular);
                    uint8_t* jdPtr = ((uint8_t*)arti->jointData) + l * 8u;
                    const uint jOff = avbdSpvLdU32(jdPtr, 0u);
                    const uint nbDof = avbdSpvLdU8(jdPtr, 4u);
                    uint8_t* mmPtr = ((uint8_t*)arti->motionMatrix) + l * 80u;
                    for (uint d = 0u; d < nbDof && d < 3u; ++d)
                    {
                        const PxgUnAlignedSpatialVector locCol = avbdSpvLdSpatialVec(mmPtr, d * 24u);
                        const float jv = arti->jointVelocities[jOff + d];
                        vTop = vTop + pxgQuatRotate(startPose.q, locCol.top) * jv;
                        vBot = vBot + pxgQuatRotate(startPose.q, locCol.bottom) * jv;
                    }
                    angVel = vTop;
                    linVel = vBot;
                }
            }
            else
            {
                angVel = arti->motionVelocities[l].top;
                linVel = arti->motionVelocities[l].bottom;
            }
        }

        AvbdVelocityPair vpInit;
        vpInit.linear = linVel;
        vpInit.angular = angVel;
        iter.velocities[b] = vpInit;

        if (!isFixedRoot && uint64_t(arti->externalAccelerations) != 0ull)
        {
            const PxgUnAlignedSpatialVector extA = arti->externalAccelerations[l];
            linVel = linVel + extA.top * dt;
            angVel = angVel + extA.bottom * dt;
        }

        const uint isDyn = (!isFixedRoot && invMass > 0.0f) ? 1u : 0u;
        if (isDyn == 0u)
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
            continue;
        }

        const PxgVec3 grav = (link.disableGravity != 0u) ? pxgVec3Zero() : gravity;
        const AvbdRigidPredOut pred = avbdRigidPredict(startPose.p, startPose.q, linVel, angVel, invInertia, invMass, 1.0f, grav, dt);

        AvbdGpuLivePose lp; lp.p = pred.target; lp.isDynamic = 1u; lp.q = pred.rotationTarget;
        iter.livePoses[b] = lp;

        AvbdGpuBodyPrimal bp;
        bp.target = pred.target; bp.massInvH2 = pred.massInvH2; bp.rotationTarget = pred.rotationTarget;
        bp.i00 = pred.inertiaWorldInvH2.column0.x; bp.i11 = pred.inertiaWorldInvH2.column1.y; bp.i22 = pred.inertiaWorldInvH2.column2.z; bp.lockFlags = 0u;
        bp.i01 = pred.inertiaWorldInvH2.column0.y; bp.i02 = pred.inertiaWorldInvH2.column0.z; bp.i12 = pred.inertiaWorldInvH2.column1.z; bp.pad = 0.0f;
        iter.bodiesPrimal[b] = bp;

        AvbdGpuBodyCold bc;
        bc.startPose = startPose; bc.velocity = pred.velocity; bc.invMass = invMass;
        bc.angularVelocity = pred.angularVelocity; bc.maxContactImpulse = PXG_MAX_F32;
        bc.invInertia = invInertia; bc.lockFlags = 0u;
        bc.limitLinDecay = 1.0f / (1.0f + max(0.0f, link.linearDamping) * dt);
        bc.limitAngDecay = 1.0f / (1.0f + max(0.0f, link.angularDamping) * dt);
        bc.limitLinSq = link.maxLinearVelocitySq;
        bc.limitAngSq = link.maxAngularVelocitySq;
        bc.nodeIndex = nodeIndex; bc.isDynamic = 1u; bc.hasContact = 0u; bc.pairLane = 1u; bc.reserved = artiRemapId;
        iter.bodiesCold[b] = bc;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuIntegrateArticulationsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint a = dtid.x;
    if (a >= iter.nbActiveArticulations)
        return;

    PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
    const uint nodeIndex = pxgNodeIndexId(artiDesc->islandNodeIndices[a + artiDesc->articulationOffset]);
    const PxgBodySim bodySim = artiDesc->mBodySimBufferDeviceData[nodeIndex];
    const uint artiRemapId = bodySim.articulationRemapId;
    PxgArticulation* arti = &artiDesc->articulations[artiRemapId];
    uint8_t* artiBytes = (uint8_t*)arti;
    const uint numLinks = avbdSpvLdU16(artiBytes, 16u);
    const uint base = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const float sleepThreshold = bodySim.freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.z;

    avbdSpvStU8(artiBytes, 27u, 0u);  // confiDirty = false
    avbdSpvStU32(artiBytes, 8u, 0u);  // gpuDirtyFlag = 0
    avbdSpvStU32(artiBytes, 12u, 0u); // updateDirty = 0

    float maxWc = 0.0f;
    for (uint l = 0u; l < numLinks; ++l)
    {
        const uint b = base + l;
        const AvbdGpuLivePose lp = iter.livePoses[b];
        const AvbdGpuBodyCold bc = iter.bodiesCold[b];
        const AvbdVelocityPair vel = iter.velocities[b];
        PxgTransform finalPose; finalPose.p = lp.p; finalPose.q = lp.q;
        const PxgUnAlignedSpatialVector prevV = arti->motionVelocities[l];
        PxgUnAlignedSpatialVector outV; outV.top = vel.angular; outV.bottom = vel.linear;
        PxgUnAlignedSpatialVector outA; outA.top = (vel.angular - prevV.top) * invDt; outA.bottom = (vel.linear - prevV.bottom) * invDt;

        arti->linkBody2Worlds[l] = finalPose;
        arti->motionVelocities[l] = outV;
        arti->motionAccelerations[l] = outA;

        arti->links[l].initialLinVelXYZ_invMassW.x = outV.bottom.x;
        arti->links[l].initialLinVelXYZ_invMassW.y = outV.bottom.y;
        arti->links[l].initialLinVelXYZ_invMassW.z = outV.bottom.z;
        arti->links[l].initialAngVelXYZ_penBiasClamp.x = outV.top.x;
        arti->links[l].initialAngVelXYZ_penBiasClamp.y = outV.top.y;
        arti->links[l].initialAngVelXYZ_penBiasClamp.z = outV.top.z;

        if (uint64_t(arti->externalAccelerations) != 0ull && arti->links[l].retainsAccelerations == 0u)
        {
            PxgUnAlignedSpatialVector z; z.top = pxgVec3Zero(); z.bottom = pxgVec3Zero();
            arti->externalAccelerations[l] = z;
        }

        if (artiDesc->isSleepingDisabled == 0u)
        {
            const PxgVec3 posLinVel = (lp.p - bc.startPose.p) * invDt;
            const PxgVec3 posAngVel = avbdEmbedQuatDeltaApply(bc.startPose.q, lp.q) * invDt;
            float lwc = arti->linkWakeCounters[l];
            uint8_t* sdPtr = ((uint8_t*)arti->linkSleepData) + l * 32u;
            float4 sLin = avbdSpvLdF4(sdPtr, 0u);
            float4 sAng = avbdSpvLdF4(sdPtr, 16u);
            const float4 invI_invM = avbdSpvLdF4((uint8_t*)arti->linkProps, l * 16u);
            avbdArtiSleepCheck1T(sLin, sAng, lwc, finalPose, posLinVel, posAngVel, dt, sleepThreshold, invI_invM);
            avbdSpvStF4(sdPtr, 0u, sLin);
            avbdSpvStF4(sdPtr, 16u, sAng);
            arti->linkWakeCounters[l] = lwc;
            maxWc = max(maxWc, lwc);
        }
    }

    if (uint64_t(arti->linkIncomingJointForces) != 0ull && numLinks > 0u)
    {
        PxgUnAlignedSpatialVector z; z.top = pxgVec3Zero(); z.bottom = pxgVec3Zero();
        arti->linkIncomingJointForces[0] = z;
    }

    for (uint l = 1u; l < numLinks; ++l)
    {
        const uint pIdx = arti->parents[l];
        const PxgTransform pPose = arti->linkBody2Worlds[pIdx];
        const PxgTransform cPose = arti->linkBody2Worlds[l];
        uint8_t* jPtr = ((uint8_t*)arti->joints) + l * 544u;
        uint8_t* jdPtr = ((uint8_t*)arti->jointData) + l * 8u;
        const PxgTransform parentPose = avbdSpvLdTransform(jPtr, 0u);
        const PxgTransform childPose = avbdSpvLdTransform(jPtr, 28u);
        const uint jointType = avbdSpvLdU8(jPtr, 535u);
        const bool allLinLocked =
            (avbdSpvLdU8(jPtr, 525u) == AVBD_ARTI_MOTION_LOCKED) &&
            (avbdSpvLdU8(jPtr, 526u) == AVBD_ARTI_MOTION_LOCKED) &&
            (avbdSpvLdU8(jPtr, 527u) == AVBD_ARTI_MOTION_LOCKED);
        const uint jOff = avbdSpvLdU32(jdPtr, 0u);
        const uint nbDof = avbdSpvLdU8(jdPtr, 4u);
        const PxgTransform FA = pxgTransformTransform(pPose, parentPose);
        const PxgTransform FB = pxgTransformTransform(cPose, childPose);
        const PxgUnAlignedSpatialVector pVel = arti->motionVelocities[pIdx];
        const PxgUnAlignedSpatialVector cVel = arti->motionVelocities[l];
        const uint histIdx = artiRemapId * jobs.maxArtiLinks + l;
        const bool hasHist = (uint64_t(jobs.artiHistory) != 0ull) && (histIdx < jobs.totalArtiHistorySlots);

        for (uint d = 0u; d < nbDof; ++d)
        {
            const uint axis = avbdSpvLdU8(jPtr, 516u + d);
            if (axis >= AVBD_ARTI_AXIS_COUNT)
                continue;
            const uint dofIdx = jOff + d;
            PxgVec3 jLA, jAA, jLB, jAB;
            float qVal = 0.0f;
            if (avbdGenArticFrameAxis(FA, FB, pPose.p, cPose.p, allLinLocked, axis, jLA, jAA, jLB, jAB, qVal))
            {
                if (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED && axis < AVBD_ARTI_AXIS_X)
                {
                    qVal = avbdGenArticUnwrap(qVal, arti->jointPositions[dofIdx]);
                    if (hasHist && d < 3u)
                        jobs.artiHistory[histIdx].prevUnwrappedPos[d] = qVal;
                }
                const float prevJv = arti->jointVelocities[dofIdx];
                const float jv = pxgDot(jLA, pVel.bottom) + pxgDot(jAA, pVel.top) + pxgDot(jLB, cVel.bottom) + pxgDot(jAB, cVel.top);
                arti->jointPositions[dofIdx] = qVal;
                arti->jointVelocities[dofIdx] = jv;
                arti->jointAccelerations[dofIdx] = (jv - prevJv) * invDt;
                avbdSpvStF32(jPtr, 368u + axis * 4u, qVal);
                avbdSpvStF32(jPtr, 392u + axis * 4u, jv);
            }
        }
    }

    if (artiDesc->isSleepingDisabled == 0u)
    {
        PxgSolverBodySleepData artiSleep = artiDesc->articulationSleepData[artiRemapId];
        const float oldWc = artiSleep.wakeCounter;
        uint newFlags = artiSleep.internalFlags & ~(AVBD_BODY_ACTIVATE_THIS_FRAME | AVBD_BODY_DEACTIVATE_THIS_FRAME);
        if (oldWc == 0.0f && maxWc != 0.0f)
            newFlags |= AVBD_BODY_ACTIVATE_THIS_FRAME;
        else if (maxWc == 0.0f && oldWc != 0.0f)
            newFlags |= AVBD_BODY_DEACTIVATE_THIS_FRAME;
        artiSleep.internalFlags = newFlags;
        artiSleep.wakeCounter = maxWc;
        artiDesc->articulationSleepData[artiRemapId] = artiSleep;
    }
}

// ===========================================================================
// Multi-Workgroup Joint Setup, Mode A, Shared GenGraph & Mode C (SPIR-V 1.2)
// ===========================================================================
static const uint AVBD_MULTIWG_GEN_HEAD_CAP = 8u;
static const uint AVBD_MULTIWG_GEN_TAIL_THRESH = 64u;

uint avbdGenComputeMaxItersSpv(AvbdJointProgram jobs, AvbdIterativeSolveData iter)
{
    const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    const bool allPointLock = !hasArti && (jobs.state->genAllPointLock != 0u);
    const bool hasHardJoint = (jobs.state->genHasHardJoint != 0u);
    const bool hasContact = (jobs.state->genHasContact != 0u);
    const uint numRows = iter.counters->words[0];
    const uint reqIters = clamp(iter.maxPositionIterations * 4u, 32u, 128u);
    return allPointLock ? (hasContact ? 24u : 16u)
        : ((hasArti || (hasHardJoint && hasContact && numRows >= 32u)) ? 128u : ((!hasHardJoint && !hasContact) ? 8u : reqIters));
}

float avbdGenChebyOmega(uint it)
{
    const float rhoSq = AVBD_GEN_CHEBYSHEV_RHO_VAL * AVBD_GEN_CHEBYSHEV_RHO_VAL;
    float w = 2.0f / (2.0f - rhoSq);
    for (uint k = 3u; k <= it; ++k)
        w = clamp(1.0f / (1.0f - rhoSq * w * 0.25f), 1.0f, 2.0f);
    return clamp(w, 1.0f, 2.0f);
}

void avbdGenReportRejectThread0Spv(AvbdJointProgram p, AvbdIterativeSolveData iter)
{
    const uint reason = iter.counters->words[AVBD_CTR_INVALID];
    if (reason != 0u)
    {
        if (reason == 1u)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_MISMATCH);
        if (uint64_t(p.status) != 0ull)
            *p.status = reason;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupZeroLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numSolverBodies = iter.totalBodies;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    const uint b = gid.x * 128u + gtid.x;

    if (b == 0u)
    {
        p.state->mode = 0u;
        p.state->anyContact = 0u;
        p.state->anyShared = 0u;
        p.state->anyGeneral = 0u;
        p.state->numJointGroups = 0u;
        p.state->numGroups = 0u;
        p.state->numNets32 = 0u;
        p.state->numNets128 = 0u;
        p.state->numPorts = 0u;
        p.state->nextGroupCursor = 0u;
        p.state->numGenActiveBodies = 0u;
        p.state->numGenColors = 0u;
        p.state->genOverflowCount = 0u;
        p.state->genAllPointLock = 1u;
        p.state->genHasHardJoint = 0u;
        p.state->genHasContact = 0u;
        p.state->genConvergedSweeps = 0u;
        p.state->genStepConverged = 0u;

        const uint expectedRigid = p.pre->numTotalConstraints + p.pre->numTotalStaticConstraints;
        const uint expectedArtiExt = p.pre->numTotalArtiConstraints +
            p.pre->numTotalStaticArtiConstraints + p.pre->numTotalSelfArtiConstraints;
        const bool badDt = !(dt > 0.0f) || !avbdIsFiniteF(dt) || !avbdIsFiniteF(invDt) || !avbdIsFiniteF(invDt * invDt);
        const bool badCount = (p.rigidJointCount != expectedRigid) ||
            (p.artiExtJointCount != expectedArtiExt) ||
            (p.count != p.rigidJointCount + p.artiExtJointCount + p.artiIntJointCount) ||
            ((p.dense != 0u) && (p.staticCount != 0u || p.artiExtJointCount != 0u || p.artiIntJointCount != 0u || p.count != p.pre->nbD6RigidJoints));
        if (p.unsupported != 0u || badDt || badCount)
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
        if (iter.nbActiveArticulations > 0u)
            p.state->anyGeneral = 1u;
    }
    if ((p.count > 0u || iter.nbActiveArticulations > 0u) && b < numSolverBodies)
    {
        p.bodyJointCount[b] = 0u;
        p.bodyGroupId[b] = PXG_MAX_U32;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupWorkLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u || p.count == 0u)
        return;

    const uint id = gid.x * 128u + gtid.x;
    if (id >= p.count)
        return;

    const uint numSolverBodies = iter.totalBodies;
    PxgPrePrepDesc* pre = p.pre;
    const uint artiExtEnd = p.rigidJointCount + p.artiExtJointCount;
    uint fault = 0u;
    if (id >= artiExtEnd)
    {
        const uint localIntId = id - artiExtEnd;
        const uint packed = p.artiJointOwner[localIntId];
        const uint activeArtiIdx = packed >> 16u;
        const uint linkId = packed & 0xFFFFu;
        PxgArticulationCoreDesc* artiDesc = iter.artiCoreDesc;
        if (uint64_t(artiDesc) == 0ull || activeArtiIdx >= iter.nbActiveArticulations)
        {
            fault = AVBD_FAULT_ENDPOINT;
        }
        else
        {
            const uint nodeIndex = pxgNodeIndexId(artiDesc->islandNodeIndices[activeArtiIdx + artiDesc->articulationOffset]);
            const uint artiRemapId = artiDesc->mBodySimBufferDeviceData[nodeIndex].articulationRemapId;
            PxgArticulation* arti = &artiDesc->articulations[artiRemapId];
            const uint numLinks = avbdSpvLdU16((uint8_t*)arti, 16u);
            const uint base = iter.artiLinkBase[artiRemapId];
            if (linkId == 0u || linkId >= numLinks || base == 0xFFFFFFFFu)
            {
                fault = AVBD_FAULT_ENDPOINT;
            }
            else
            {
                const uint parentLinkId = arti->parents[linkId];
                const uint bA = base + parentLinkId;
                const uint bB = base + linkId;
                if (parentLinkId >= numLinks || bA >= numSolverBodies || bB >= numSolverBodies || bA == bB)
                {
                    fault = AVBD_FAULT_ENDPOINT;
                }
                else
                {
                    AvbdJointWork* w = &p.work[id];
                    w->solver[0] = bA;
                    w->solver[1] = bB;
                    w->slot = artiRemapId;
                    w->wb = linkId;
                    w->locked = 0u;
                    w->linBreakForce = PXG_MAX_F32;
                    w->angBreakForce = PXG_MAX_F32;
                    w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f; w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;
                    const bool dynA = (iter.bodiesCold[bA].isDynamic != 0u);
                    const bool dynB = (iter.bodiesCold[bB].isDynamic != 0u);
                    uint wFlags = AVBD_WORK_ARTIC_INTERNAL;
                    if (!dynA) wFlags |= AVBD_WORK_KIN_A;
                    if (!dynB) wFlags |= AVBD_WORK_KIN_B;
                    if (!dynA && !dynB) wFlags |= AVBD_WORK_DISABLED;
                    w->flags = wFlags;
                    pxgAtomicExch(&p.state->anyGeneral, 1u);
                    if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                    {
                        if (dynA) { pxgAtomicAdd(&p.bodyJointCount[bA], 1u); pxgAtomicCAS(&iter.bodiesCold[bA].pairLane, 0u, id + 1u); }
                        if (dynB) { pxgAtomicAdd(&p.bodyJointCount[bB], 1u); pxgAtomicCAS(&iter.bodiesCold[bB].pairLane, 0u, id + 1u); }
                    }
                }
            }
        }
        if (fault != 0u) pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], fault);
        return;
    }

    const bool isArtiExt = (id >= p.rigidJointCount);
    const uint uid = isArtiExt
        ? pre->mArtiConstraintUniqueIndices[id - p.rigidJointCount]
        : ((p.dense != 0u) ? id : pre->mConstraintUniqueIndices[id]);
    if ((isArtiExt || p.dense == 0u) && uid >= p.edges)
        fault = AVBD_FAULT_EDGE;
    const uint slot = (fault != 0u) ? 0u : ((isArtiExt || p.dense == 0u) ? pre->mNpOutputIndices[uid] : id);
    const uint nbD6 = isArtiExt ? pre->nbD6ArtiJoints : pre->nbD6RigidJoints;
    const uint totalSlots = isArtiExt ? p.totalArtiJoints : p.totalRigidJoints;
    const bool isCpuPrepped = (fault == 0u) && (slot >= nbD6);
    if (fault == 0u && (slot >= totalSlots || (isCpuPrepped && !isArtiExt && p.dense != 0u)))
        fault = AVBD_FAULT_DATA;

    if (fault == 0u)
    {
        AvbdJointWork* w = &p.work[id];
        w->slot = slot;
        if (isCpuPrepped)
        {
            w->wb = pre->mContactConstantData[uid].mConstraintWriteBackIndex;
            if (w->wb >= p.writebacks)
            {
                fault = AVBD_FAULT_WRITEBACK;
            }
            else
            {
                PxgConstraintData* cdArr = (PxgConstraintData*)(isArtiExt ? pre->artiConstraintData : pre->constraintData);
                const PxgConstraintData cd = cdArr[slot];
                const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
                w->locked = 0u;
                if (rowMeta.x == 0u)
                {
                    w->flags = AVBD_WORK_CPU_PREPPED | AVBD_WORK_DISABLED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                    w->linBreakForce = PXG_MAX_F32; w->angBreakForce = PXG_MAX_F32;
                    w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f; w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;
                    w->solver[0] = 0u; w->solver[1] = 0u;
                    pxgAtomicExch(&p.state->anyGeneral, 1u);
                }
                else
                {
                    const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
                    if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                        s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                    {
                        fault = AVBD_FAULT_SCOPE;
                    }
                    else
                    {
                        const uint cFlags = rowMeta.y;
                        w->linBreakForce = cd.mRaWorld_linBreakForceW.w;
                        w->angBreakForce = cd.mRbWorld_angBreakForceW.w;
                        w->invMassScale[0] = s.x; w->invMassScale[1] = s.y; w->invMassScale[2] = s.z; w->invMassScale[3] = s.w;
                        uint wFlags = AVBD_WORK_CPU_PREPPED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                        if ((cFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                        if (w->linBreakForce != PXG_MAX_F32 || w->angBreakForce != PXG_MAX_F32) wFlags |= AVBD_WORK_HAS_BREAK;
                        if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                        const PartitionNodeData nd = ((PartitionNodeData*)pre->mPartitionNodeData)[uid];
                        uint bEnd0 = 0u, bEnd1 = 0u;
                        bool d0 = false, d1 = false;
                        avbdResolveAnyEndpointSpv(p, iter, pre, nd.mNodeIndex0, 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                        if (fault == 0u)
                            avbdResolveAnyEndpointSpv(p, iter, pre, nd.mNodeIndex1, 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                        if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                            fault = AVBD_FAULT_ENDPOINT;
                        if (fault == 0u && !d0 && !d1)
                            wFlags |= AVBD_WORK_DISABLED;
                        if (fault == 0u)
                        {
                            if (!isArtiExt && (wFlags & AVBD_WORK_DISABLED) == 0u && rowMeta.x == 3u)
                            {
                                Px1DConstraint* srcRows = (Px1DConstraint*)pre->constraintRows;
                                const PxgTransform stA = (wFlags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bEnd0].startPose;
                                const PxgTransform stB = (wFlags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : iter.bodiesCold[bEnd1].startPose;
                                PxgVec3 dummyRA = pxgVec3Zero();
                                if (avbdDetectCpuPreppedPointLockSpv(cd, srcRows, stA, stB, wFlags, dummyRA))
                                    wFlags |= AVBD_WORK_POINT_LOCK;
                            }
                            w->flags = wFlags; w->solver[0] = bEnd0; w->solver[1] = bEnd1;
                            pxgAtomicExch(&p.state->anyGeneral, 1u);
                            if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                            {
                                if ((wFlags & AVBD_WORK_POINT_LOCK) == 0u)
                                    pxgAtomicExch(&p.state->genAllPointLock, 0u);
                                if (d0)
                                {
                                    pxgAtomicAdd(&p.bodyJointCount[bEnd0], 1u);
                                    if (iter.bodyRowCounts[bEnd0] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                    pxgAtomicCAS(&iter.bodiesCold[bEnd0].pairLane, 0u, id + 1u);
                                }
                                if (d1)
                                {
                                    pxgAtomicAdd(&p.bodyJointCount[bEnd1], 1u);
                                    if (iter.bodyRowCounts[bEnd1] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                    pxgAtomicCAS(&iter.bodiesCold[bEnd1].pairLane, 0u, id + 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
        else
        {
            PxgConstraintPrePrep* cpArr = (PxgConstraintPrePrep*)(isArtiExt ? pre->artiConstraintPrePrep : pre->rigidConstraintPrePrep);
            const PxgConstraintPrePrep cp = cpArr[slot];
            w->wb = cp.writebackIndex;
            if ((isArtiExt || p.dense == 0u) && w->wb != pre->mContactConstantData[uid].mConstraintWriteBackIndex)
                fault = AVBD_FAULT_MISMATCH;
            else if (w->wb >= p.writebacks)
                fault = AVBD_FAULT_WRITEBACK;
            else
            {
                PxgD6JointData* jArr = (PxgD6JointData*)(isArtiExt ? pre->artiJointData : pre->rigidJointData);
                const PxgD6JointData j = jArr[slot];
                const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
                if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                    s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                {
                    fault = AVBD_FAULT_SCOPE;
                }
                else
                {
                    w->locked = j.locked;
                    w->linBreakForce = cp.mLinBreakForce;
                    w->angBreakForce = cp.mAngBreakForce;
                    w->invMassScale[0] = s.x; w->invMassScale[1] = s.y; w->invMassScale[2] = s.z; w->invMassScale[3] = s.w;

                    uint wFlags = isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u;
                    if ((cp.mFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                    if ((cp.mFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                    if ((cp.mFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                    const bool hasBreak = (cp.mLinBreakForce != PXG_MAX_F32 || cp.mAngBreakForce != PXG_MAX_F32);
                    const bool hasMassScale = (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f);
                    if (hasBreak) wFlags |= AVBD_WORK_HAS_BREAK;
                    if (hasMassScale) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                    uint bEnd0 = 0u, bEnd1 = 0u;
                    bool d0 = false, d1 = false;
                    avbdResolveAnyEndpointSpv(p, iter, pre, cp.mNodeIndexA, 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                    if (fault == 0u)
                        avbdResolveAnyEndpointSpv(p, iter, pre, cp.mNodeIndexB, 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                    if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                        fault = AVBD_FAULT_ENDPOINT;
                    if (fault == 0u && !d0 && !d1)
                        wFlags |= AVBD_WORK_DISABLED;

                    if (fault == 0u)
                    {
                        const bool disabled = (wFlags & AVBD_WORK_DISABLED) != 0u;
                        const bool hasStaticOrKin = (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B | AVBD_WORK_KIN_A | AVBD_WORK_KIN_B)) != 0u;
                        const bool modeABLock = (j.locked == 7u || j.locked == 63u);
                        const bool needsGeneral = isArtiExt || disabled || hasStaticOrKin || !modeABLock ||
                            j.limited != 0u || j.driving != 0u || hasMassScale || hasBreak;
                        PxgConstraintData* cdRigid = (PxgConstraintData*)pre->constraintData;
                        if (!needsGeneral && p.dense == 0u &&
                            cdRigid[slot].mNumRows_Flags_StartIndex.x != ((j.locked == 7u) ? 3u : 6u))
                        {
                            fault = AVBD_FAULT_PREPARATION;
                        }
                        else
                        {
                            if (!isArtiExt && j.locked == 7u && j.limited == 0u && j.driving == 0u && !disabled)
                                wFlags |= AVBD_WORK_POINT_LOCK;
                            else if (!disabled)
                                pxgAtomicExch(&p.state->genAllPointLock, 0u);
                            w->flags = wFlags; w->solver[0] = bEnd0; w->solver[1] = bEnd1;
                            if (needsGeneral) pxgAtomicExch(&p.state->anyGeneral, 1u);
                            if (!disabled && isArtiExt && iter.useFeatherstoneCoupling != 0u && j.locked == 7u &&
                                j.limited == 0u && j.driving == 0u && !hasMassScale &&
                                bEnd0 >= iter.numRigidBodies && bEnd1 >= iter.numRigidBodies &&
                                pxgNodeIndexId(cp.mNodeIndexA) == pxgNodeIndexId(cp.mNodeIndexB))
                            {
                                const uint a = iter.artiLinkOwner[bEnd0 - iter.numRigidBodies] >> 16u;
                                const uint root = iter.numRigidBodies + iter.artiActiveLinkOffsets[a];
                                w->flags = wFlags | AVBD_WORK_FS_LOOP;
                                p.genRows[id].nextFsLoop = pxgAtomicExch(&p.bodyGroupId[root], id);
                                pxgAtomicAdd(&iter.artiProxies[root - iter.numRigidBodies].loopCount, 1u);
                                return;
                            }
                            if (!disabled)
                            {
                                if (d0)
                                {
                                    const uint deg = pxgAtomicAdd(&p.bodyJointCount[bEnd0], 1u);
                                    if (!isArtiExt && (deg > 0u || iter.bodiesCold[bEnd0].lockFlags != 0u))
                                        pxgAtomicExch(&p.state->anyShared, 1u);
                                    if (iter.bodyRowCounts[bEnd0] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                    pxgAtomicCAS(&iter.bodiesCold[bEnd0].pairLane, 0u, id + 1u);
                                }
                                if (d1)
                                {
                                    const uint deg = pxgAtomicAdd(&p.bodyJointCount[bEnd1], 1u);
                                    if (!isArtiExt && (deg > 0u || iter.bodiesCold[bEnd1].lockFlags != 0u))
                                        pxgAtomicExch(&p.state->anyShared, 1u);
                                    if (iter.bodyRowCounts[bEnd1] > 0u) pxgAtomicExch(&p.state->anyContact, 1u);
                                    pxgAtomicCAS(&iter.bodiesCold[bEnd1].pairLane, 0u, id + 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (fault != 0u)
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], fault);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuJointSetupFinalizeLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x != 0u)
        return;
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
    {
        avbdGenReportRejectThread0Spv(p, iter);
        return;
    }
    if (p.count == 0u)
    {
        if (iter.nbActiveArticulations > 0u)
            p.state->mode = AVBD_JOINT_MODE_GENERAL_COLORED;
        return;
    }
    const bool useGeneral = (p.state->anyGeneral != 0u) || (p.state->anyContact != 0u) || (p.state->anyShared != 0u);
    p.state->mode = useGeneral ? AVBD_JOINT_MODE_GENERAL_COLORED : AVBD_JOINT_MODE_DISJOINT_PAIRS;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsSweepLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= jobs.count)
        return;
    const uint N = (jobs.work[k].locked == 7u) ? 3u : 6u;
    if (!avbdSweepDisjointPairSpv(jobs, iter, k, it, N, sharedDesc->dt, sharedDesc->invDtF32))
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuActivePairsContactPrimalLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (iter.counters->words[AVBD_CTR_NUM_ROWS] == 0u || colorIdx >= iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS])
        return;
    const uint cBegin = iter.colorOffsets[colorIdx];
    const uint cEnd = iter.colorOffsets[colorIdx + 1u];
    const uint k = cBegin + gid.x * 64u + gtid.x;
    if (k < cEnd)
    {
        const uint b = iter.colorBodies[k];
        if (iter.bodiesCold[b].pairLane == 0u)
            avbdSolvePrimalBodySpv(b, iter.livePoses, iter);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuActivePairsContactTailLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint startFromHead,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (iter.counters->words[AVBD_CTR_NUM_ROWS] == 0u)
        return;
    const uint tid = gtid.x;
    const uint startCol = (startFromHead != 0u) ? iter.counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS] : 0u;
    const uint numColors = iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS];
    for (uint c = startCol; c < numColors; ++c)
    {
        const uint cBegin = iter.colorOffsets[c];
        const uint cEnd = iter.colorOffsets[c + 1u];
        for (uint k = cBegin + tid; k < cEnd; k += 256u)
        {
            const uint b = iter.colorBodies[k];
            if (iter.bodiesCold[b].pairLane == 0u)
                avbdSolvePrimalBodySpv(b, iter.livePoses, iter);
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const uint overflowCount = iter.counters->words[AVBD_CTR_OVERFLOW_COUNT];
        for (uint k = 0u; k < overflowCount; ++k)
        {
            const uint b = iter.overflowBodies[k];
            if (iter.bodiesCold[b].pairLane == 0u)
                avbdSolvePrimalBodySpv(b, iter.livePoses, iter);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsDualLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    for (uint r = gid.x * 128u + gtid.x; r < numRows; r += totalThreads)
        avbdUpdateDualRowSpv(r, iter.livePoses, iter, sharedDesc->dt);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsCommitLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_DISJOINT_PAIRS)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint k = gid.x * 128u + gtid.x;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
    {
        if (k == 0u)
            avbdGenReportRejectThread0Spv(jobs, iter);
        return;
    }
    if (k < jobs.count)
        avbdCommitDisjointPairSpv(jobs, solverCoreDesc, iter, k, sharedDesc->dt);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanBlocksLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || (iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);
    uint localJ = 0u;
    uint localA = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 128u)
    {
        if (iter.livePoses[b].isDynamic != 0u)
        {
            const uint jCnt = jobs.bodyJointCount[b];
            const uint cCnt = iter.bodyRowCounts[b];
            localJ += jCnt;
            localA += (jCnt > 0u || cCnt > 0u) ? 1u : 0u;
        }
    }
    gAvbdEmbedShJ[tid] = localJ;
    gAvbdEmbedShA[tid] = localA;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
            gAvbdEmbedShA[tid] += gAvbdEmbedShA[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        iter.blockSums[bid] = gAvbdEmbedShJ[0];
        iter.blockContactCounts[bid] = gAvbdEmbedShA[0];
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanPrefixLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint* indirectArgs,
    uint nbScanBlocks,
    uint resetExtraFlags,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 36u)
        avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_COLOR_BASE + tid, 0u);
    pxgStorageGroupBarrier();

    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || (iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        jobs.genColorCounts[tid] = 0u;
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        jobs.genColorRoundCounts[tid] = 0u;

    const uint valJ = (tid < nbScanBlocks) ? iter.blockSums[tid] : 0u;
    const uint valA = (tid < nbScanBlocks) ? iter.blockContactCounts[tid] : 0u;
    gAvbdEmbedShJ[tid] = valJ;
    gAvbdEmbedShA[tid] = valA;
    pxgStorageGroupBarrier();
    for (uint s = 1u; s < 128u; s <<= 1u)
    {
        const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
        const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
        pxgStorageGroupBarrier();
        if (tid >= s)
        {
            gAvbdEmbedShJ[tid] += addJ;
            gAvbdEmbedShA[tid] += addA;
        }
        pxgStorageGroupBarrier();
    }
    if (tid < nbScanBlocks)
    {
        iter.blockSums[tid] = (tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u;
        iter.blockContactCounts[tid] = (tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u;
    }
    if (tid == 0u)
    {
        const uint totalJ = gAvbdEmbedShJ[127];
        const uint totalA = gAvbdEmbedShA[127];
        const uint numRows = iter.counters->words[0];
        jobs.genBodyJointOffsets[iter.totalBodies] = totalJ;
        jobs.state->numGenActiveBodies = totalA;
        jobs.state->numGenColors = 0u;
        jobs.state->genOverflowCount = 0u;
        const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
        if (resetExtraFlags != 0u || hasArti || jobs.count <= 128u)
            jobs.state->genAllPointLock = 0u;
        jobs.state->genHasHardJoint = 0u;
        jobs.state->genHasContact = (numRows > 0u) ? 1u : 0u;
        if (totalJ > jobs.maxGenJointRefs)
        {
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_SCOPE);
            avbdGenReportRejectThread0Spv(jobs, iter);
            return;
        }
        if (totalA > 0u)
        {
            const uint actWgs = (totalA + 127u) / 128u;
            avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_ACTIVE, actWgs);
            avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_COLOR_ACTIVE, actWgs);
        }
        if (numRows > 0u)
            avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_ROWS, (numRows + 127u) / 128u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanScatterLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);
    uint carryJ = iter.blockSums[bid];
    uint carryA = iter.blockContactCounts[bid];
    for (uint tile = bStart; tile < bEnd; tile += 128u)
    {
        const uint b = tile + tid;
        const bool dyn = (b < bEnd) && (iter.livePoses[b].isDynamic != 0u);
        const uint jCnt = dyn ? jobs.bodyJointCount[b] : 0u;
        const uint cCnt = dyn ? iter.bodyRowCounts[b] : 0u;
        const uint act = (jCnt > 0u || cCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            pxgStorageGroupBarrier();
        }
        if (b < bEnd)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            jobs.genBodyJointOffsets[b] = exclJ;
            jobs.genBodyJointCursors[b] = exclJ;
            iter.bodiesCold[b].pairLane = (jCnt > 0u || (b >= iter.numRigidBodies && dyn)) ? 1u : 0u;
            if (act != 0u)
            {
                jobs.genActiveBodies[exclA] = b;
                jobs.genBodyColors[b] = 0xFFFFFFFFu;
            }
            else
            {
                jobs.genBodyColors[b] = 0xFFFFFFFEu;
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphCsrScatterLaunch(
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
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= jobs.count)
        return;
    const AvbdJointWork w = jobs.work[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_FS_LOOP)) != 0u)
        return;
    if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
    {
        const uint dst = pxgAtomicAdd(&jobs.genBodyJointCursors[w.solver[0]], 1u);
        jobs.genBodyJointIds[dst] = jid;
    }
    if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
    {
        const uint dst = pxgAtomicAdd(&jobs.genBodyJointCursors[w.solver[1]], 1u);
        jobs.genBodyJointIds[dst] = jid;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropSyncLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint passIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u ||
        iter.counters->words[0] == 0u)
        return;
    if (passIdx > 0u && jobs.state->nextGroupCursor == 0u)
        return;
    const uint b = gid.x * 128u + gtid.x;
    if (b < iter.totalBodies)
    {
        if (passIdx == 0u)
            jobs.genBodyJointCursors[b] = iter.bodiesCold[b].pairLane;
        else
            iter.bodiesCold[b].pairLane = jobs.genBodyJointCursors[b];
    }
    if (b == 0u)
        jobs.state->nextGroupCursor = 0u;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropStepLaunch(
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
    const uint numRows = iter.counters->words[0];
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const uint n = iter.totalBodies;
    const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
    const uint bA = row.bodyA;
    const uint bB = row.bodyB;
    if (bA < n && bB < n && iter.livePoses[bA].isDynamic != 0u && iter.livePoses[bB].isDynamic != 0u)
    {
        const uint pA = iter.bodiesCold[bA].pairLane;
        const uint pB = iter.bodiesCold[bB].pairLane;
        if (pA != 0u && pB == 0u)
        {
            pxgAtomicExch(&jobs.genBodyJointCursors[bB], 1u);
            pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
        }
        else if (pB != 0u && pA == 0u)
        {
            pxgAtomicExch(&jobs.genBodyJointCursors[bA], 1u);
            pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropTailLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint startPass,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint numRows = iter.counters->words[0];
    if (numRows == 0u || jobs.state->nextGroupCursor == 0u)
        return;
    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    for (uint b = tid; b < n; b += 128u)
        iter.bodiesCold[b].pairLane = jobs.genBodyJointCursors[b];
    pxgStorageGroupBarrier();
    for (uint pass = startPass; pass < 64u; ++pass)
    {
        if (tid == 0u)
            jobs.state->nextGroupCursor = 0u;
        pxgStorageGroupBarrier();
        for (uint r = tid; r < numRows; r += 128u)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
            const uint bA = row.bodyA;
            const uint bB = row.bodyB;
            if (bA < n && bB < n && iter.livePoses[bA].isDynamic != 0u && iter.livePoses[bB].isDynamic != 0u)
            {
                const uint pA = iter.bodiesCold[bA].pairLane;
                const uint pB = iter.bodiesCold[bB].pairLane;
                if (pA != 0u && pB == 0u)
                {
                    pxgAtomicExch(&jobs.genBodyJointCursors[bB], 1u);
                    pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
                }
                else if (pB != 0u && pA == 0u)
                {
                    pxgAtomicExch(&jobs.genBodyJointCursors[bA], 1u);
                    pxgAtomicExch(&jobs.state->nextGroupCursor, 1u);
                }
            }
        }
        pxgStorageGroupBarrier();
        if (jobs.state->nextGroupCursor == 0u)
            break;
        for (uint b = tid; b < n; b += 128u)
            iter.bodiesCold[b].pairLane = jobs.genBodyJointCursors[b];
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphMarkCoupledLaunch(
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
    const uint numRows = iter.counters->words[0];
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const uint n = iter.totalBodies;
    const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
    const uint bA = row.bodyA;
    const uint bB = row.bodyB;
    const bool coupledA = (bA < n) && (iter.livePoses[bA].isDynamic != 0u) && (iter.bodiesCold[bA].pairLane != 0u);
    const bool coupledB = (bB < n) && (iter.livePoses[bB].isDynamic != 0u) && (iter.bodiesCold[bB].pairLane != 0u);
    if (coupledA || coupledB)
        iter.rowsPrimal[r].flags |= AVBD_GPU_ROW_COUPLED_JOINT;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorRound0Launch(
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
    const uint numActive = jobs.state->numGenActiveBodies;
    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = jobs.genActiveBodies[k];
        jobs.genBodyJointCursors[b] = 0u;
        const uint pB = avbdGenColorKeySpv(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
        bool conflict = false;
        const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
        for (uint s = cBegin; s < cEnd && !conflict; ++s)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
            const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
            if (other >= n || iter.livePoses[other].isDynamic == 0u) continue;
            const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
            if (pO > pB || (pO == pB && other > b)) conflict = true;
        }
        const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
        for (uint s = jBegin; s < jEnd && !conflict; ++s)
        {
            const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
            const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
            if (other == 0u || other >= n || iter.livePoses[other].isDynamic == 0u) continue;
            const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
            if (pO > pB || (pO == pB && other > b)) conflict = true;
        }
        if (!conflict)
        {
            jobs.genBodyColors[b] = 0u;
            localComm = 1u;
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
    {
        pxgAtomicAdd(&jobs.genColorCounts[0], gAvbdEmbedShJ[0]);
        pxgAtomicAdd(&jobs.genColorRoundCounts[0], gAvbdEmbedShJ[0]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorProposeLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numActive = jobs.state->numGenActiveBodies;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u ||
        jobs.genColorRoundCounts[0] >= numActive)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = jobs.genActiveBodies[k];
    if (jobs.genBodyColors[b] != 0xFFFFFFFFu)
        return;
    const uint n = iter.totalBodies;
    uint usedMask = 0u;
    const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
    for (uint s = cBegin; s < cEnd; ++s)
    {
        const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
        const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
        if (other >= n || iter.livePoses[other].isDynamic == 0u) continue;
        const uint oc = jobs.genBodyColors[other];
        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
    }
    const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
    for (uint s = jBegin; s < jEnd; ++s)
    {
        const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
        const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
        if (other == 0u || other >= n || iter.livePoses[other].isDynamic == 0u) continue;
        const uint oc = jobs.genBodyColors[other];
        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
    }
    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
    jobs.genBodyJointCursors[b] = ((roundIdx + 1u) << 8u) | freeCol;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorCommitLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numActive = jobs.state->numGenActiveBodies;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u ||
        jobs.genColorRoundCounts[0] >= numActive)
        return;
    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = jobs.genActiveBodies[k];
        if (jobs.genBodyColors[b] == 0xFFFFFFFFu)
        {
            const uint myTag = jobs.genBodyJointCursors[b];
            const uint pB = avbdGenColorKeySpv(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
            bool conflict = false;
            const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
            for (uint s = cBegin; s < cEnd && !conflict; ++s)
            {
                const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                if (other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                if (jobs.genBodyJointCursors[other] == myTag)
                {
                    const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    if (pO > pB || (pO == pB && other > b)) conflict = true;
                }
            }
            const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
            for (uint s = jBegin; s < jEnd && !conflict; ++s)
            {
                const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                if (other == 0u || other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                if (jobs.genBodyJointCursors[other] == myTag)
                {
                    const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    if (pO > pB || (pO == pB && other > b)) conflict = true;
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                jobs.genBodyColors[b] = freeCol;
                if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                    pxgAtomicAdd(&jobs.genColorCounts[freeCol], 1u);
                localComm = 1u;
            }
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
        pxgAtomicAdd(&jobs.genColorRoundCounts[0], gAvbdEmbedShJ[0]);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorFinalizeLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint* indirectArgs,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const uint numActive = jobs.state->numGenActiveBodies;
    if (numActive == 0u)
        return;

    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    if (jobs.genColorRoundCounts[0] < numActive)
    {
        if (tid == 0u)
            jobs.state->genOverflowCount = 0u;
        pxgStorageGroupBarrier();
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = jobs.genActiveBodies[k];
            if (jobs.genBodyColors[b] == 0xFFFFFFFFu)
            {
                const uint dst = pxgAtomicAdd(&jobs.state->genOverflowCount, 1u);
                jobs.genOverflowBodies[dst] = b;
            }
        }
        pxgStorageGroupBarrier();
        const uint remCount = jobs.state->genOverflowCount;
        for (uint round = startRound; round < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++round)
        {
            if (jobs.genColorRoundCounts[0] >= numActive)
                break;
            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = jobs.genOverflowBodies[i];
                if (jobs.genBodyColors[b] != 0xFFFFFFFFu) continue;
                uint usedMask = 0u;
                const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
                for (uint s = cBegin; s < cEnd; ++s)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                    const uint oc = jobs.genBodyColors[other];
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                }
                const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
                for (uint s = jBegin; s < jEnd; ++s)
                {
                    const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                    const uint oc = jobs.genBodyColors[other];
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                jobs.genBodyJointCursors[b] = roundTag | freeCol;
            }
            pxgStorageGroupBarrier();
            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = jobs.genOverflowBodies[i];
                if (jobs.genBodyColors[b] != 0xFFFFFFFFu) continue;
                const uint myTag = jobs.genBodyJointCursors[b];
                const uint pB = avbdGenColorKeySpv(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
                bool conflict = false;
                const uint cBegin = iter.bodyOffsets[b], cEnd = iter.bodyOffsets[b + 1u];
                for (uint s = cBegin; s < cEnd && !conflict; ++s)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[s]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                    if (jobs.genBodyJointCursors[other] == myTag)
                    {
                        const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                        if (pO > pB || (pO == pB && other > b)) conflict = true;
                    }
                }
                const uint jBegin = jobs.genBodyJointOffsets[b], jEnd = jobs.genBodyJointOffsets[b + 1u];
                for (uint s = jBegin; s < jEnd && !conflict; ++s)
                {
                    const AvbdJointWork w = jobs.work[jobs.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= n || iter.livePoses[other].isDynamic == 0u) continue;
                    if (jobs.genBodyJointCursors[other] == myTag)
                    {
                        const uint pO = avbdGenColorKeySpv(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                        if (pO > pB || (pO == pB && other > b)) conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    jobs.genBodyColors[b] = freeCol;
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                        pxgAtomicAdd(&jobs.genColorCounts[freeCol], 1u);
                    ++localComm;
                }
            }
            gAvbdEmbedShJ[tid] = localComm;
            pxgStorageGroupBarrier();
            for (uint s = 64u; s > 0u; s >>= 1u)
            {
                if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
                jobs.genColorRoundCounts[0] += gAvbdEmbedShJ[0];
            pxgStorageGroupBarrier();
        }
    }

    if (tid != 0u)
        return;

    uint nAct = 0u;
    for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
    {
        jobs.genColorCursors[c] = 0u;
        if (jobs.genColorCounts[c] > 0u)
            gAvbdEmbedShJ[nAct++] = c;
    }
    for (uint i = 1u; i < nAct; ++i)
    {
        const uint key = gAvbdEmbedShJ[i];
        const uint keyCnt = jobs.genColorCounts[key];
        uint j = i;
        while (j > 0u && jobs.genColorCounts[gAvbdEmbedShJ[j - 1u]] < keyCnt)
        {
            gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
            --j;
        }
        gAvbdEmbedShJ[j] = key;
    }
    uint off = 0u;
    uint headCols = 0u;
    for (uint idx = 0u; idx < AVBD_EMBED_MAX_GEN_COLORS; ++idx)
    {
        if (idx < nAct)
        {
            const uint origC = gAvbdEmbedShJ[idx];
            const uint cnt = jobs.genColorCounts[origC];
            jobs.genColorOffsets[idx] = off;
            jobs.genColorCursors[origC] = off;
            off += cnt;
            if (idx < AVBD_MULTIWG_GEN_HEAD_CAP && cnt > AVBD_MULTIWG_GEN_TAIL_THRESH)
            {
                headCols = idx + 1u;
                avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, (cnt + 63u) / 64u);
            }
            else
            {
                avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, 0u);
            }
        }
        else
        {
            avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, 0u);
        }
    }
    jobs.genColorOffsets[nAct] = off;
    jobs.state->numGenColors = nAct;
    jobs.state->genOverflowCount = 0u;
    jobs.genColorRoundCounts[63] = headCols;
    avbdWriteIndSpv(indirectArgs, AVBD_IND_GEN_OVERFLOW, ((headCols < nAct) || (off < numActive)) ? 1u : 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorScatterLaunch(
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
    const uint numActive = jobs.state->numGenActiveBodies;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = jobs.genActiveBodies[k];
    const uint col = jobs.genBodyColors[b];
    if (col < AVBD_EMBED_MAX_GEN_COLORS)
    {
        const uint dst = pxgAtomicAdd(&jobs.genColorCursors[col], 1u);
        jobs.genColorBodies[dst] = b;
    }
    else
    {
        const uint dst = pxgAtomicAdd(&jobs.state->genOverflowCount, 1u);
        jobs.genOverflowBodies[dst] = b;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenInitRefreshLaunch(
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
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= jobs.count)
        return;
    const AvbdJointWork w = jobs.work[jid];
    if (!avbdGenRefreshJointSpv(jobs, iter, jid, true, sharedDesc->dt, sharedDesc->invDtF32))
    {
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        return;
    }
    if ((w.flags & AVBD_WORK_DISABLED) == 0u)
    {
        AvbdGeneralJointRows* jr = &jobs.genRows[jid];
        for (uint r = 0u; r < jr->numRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u && (rf & AVBD_GEN_ROW_DRIVE) == 0u)
            {
                pxgAtomicExch(&jobs.state->genHasHardJoint, 1u);
                break;
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenChebyStepLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint mode,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    if (hasArti || jobs.state->genAllPointLock == 0u || jobs.state->genHasContact != 0u)
        return;
    const uint maxIters = avbdGenComputeMaxItersSpv(jobs, iter);
    if ((mode == 1u && it >= maxIters) || (mode == 2u && (it < 2u || (it + 1u) >= maxIters)))
        return;
    const uint numActive = jobs.state->numGenActiveBodies;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = jobs.genActiveBodies[k];
    if (mode == 0u)
    {
        const AvbdGpuLivePose lp = iter.livePoses[b];
        jobs.genChebyPrevP[b] = lp.p;
        jobs.genChebyPrevPrevP[b] = lp.p;
        jobs.genChebyPrevQ[b] = lp.q;
        jobs.genChebyPrevPrevQ[b] = lp.q;
    }
    else if (mode == 1u)
    {
        jobs.genChebyPrevPrevP[b] = jobs.genChebyPrevP[b];
        jobs.genChebyPrevPrevQ[b] = jobs.genChebyPrevQ[b];
        const AvbdGpuLivePose lp = iter.livePoses[b];
        jobs.genChebyPrevP[b] = lp.p;
        jobs.genChebyPrevQ[b] = lp.q;
    }
    else
    {
        if (iter.bodiesCold[b].lockFlags != 0u)
            return;
        const float chebyOmega = avbdGenChebyOmega(it);
        const PxgVec3 pPP = jobs.genChebyPrevPrevP[b];
        const PxgVec3 pNext = pPP + (iter.livePoses[b].p - pPP) * chebyOmega;
        const PxgQuat qPP = jobs.genChebyPrevPrevQ[b];
        PxgQuat qCur = iter.livePoses[b].q;
        if (qPP.x * qCur.x + qPP.y * qCur.y + qPP.z * qCur.z + qPP.w * qCur.w < 0.0f)
            qCur = -qCur;
        const PxgQuat qNext = qPP + (qCur - qPP) * chebyOmega;
        const float qMag = sqrt(pxgQuatMagnitudeSquared(qNext));
        if (avbdIsFiniteV3(pNext) && qMag > 1.0e-8f && avbdIsFiniteF(qMag))
        {
            iter.livePoses[b].p = pNext;
            iter.livePoses[b].q = qNext * (1.0f / qMag);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuGenPrimalColorLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint colorIdx,
    uint isFs,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (isFs == 0u && it >= avbdGenComputeMaxItersSpv(jobs, iter))
        return;
    if (colorIdx >= jobs.state->numGenColors)
        return;
    const uint cBegin = jobs.genColorOffsets[colorIdx];
    const uint cEnd = jobs.genColorOffsets[colorIdx + 1u];
    const uint k = cBegin + gid.x * 64u + gtid.x;
    if (k < cEnd)
    {
        const float invH2 = sharedDesc->invDtF32 * sharedDesc->invDtF32;
        if (!avbdGenSolvePrimalBodySpv(jobs, iter, jobs.genColorBodies[k], iter.livePoses, invH2))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenPrimalTailLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint isFs,
    uint it,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (isFs == 0u && it >= avbdGenComputeMaxItersSpv(jobs, iter))
        return;
    const uint tid = gtid.x;
    const uint headCols = jobs.genColorRoundCounts[63];
    const uint numColors = jobs.state->numGenColors;
    const float invH2 = sharedDesc->invDtF32 * sharedDesc->invDtF32;
    for (uint c = headCols; c < numColors; ++c)
    {
        const uint cBegin = jobs.genColorOffsets[c];
        const uint cEnd = jobs.genColorOffsets[c + 1u];
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
        {
            if (!avbdGenSolvePrimalBodySpv(jobs, iter, jobs.genColorBodies[k], iter.livePoses, invH2))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const uint overflowCount = jobs.state->genOverflowCount;
        for (uint k = 0u; k < overflowCount; ++k)
        {
            if (!avbdGenSolvePrimalBodySpv(jobs, iter, jobs.genOverflowBodies[k], iter.livePoses, invH2))
                pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenRefreshJointsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint isFs,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (isFs == 0u && it >= avbdGenComputeMaxItersSpv(jobs, iter))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= jobs.count)
        return;
    if (isFs != 0u && (jobs.work[jid].flags & AVBD_WORK_FS_LOOP) != 0u)
        return;
    if (!avbdGenRefreshJointSpv(jobs, iter, jid, false, sharedDesc->dt, sharedDesc->invDtF32))
        pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenUpdateDualsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint it,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED || iter.counters->words[AVBD_CTR_INVALID] != 0u)
        return;
    if (it >= avbdGenComputeMaxItersSpv(jobs, iter))
        return;
    const uint gIdx = gid.x * 128u + gtid.x;
    const uint numRows = iter.counters->words[0];
    const float dt = sharedDesc->dt;
    const float invH2 = sharedDesc->invDtF32 * sharedDesc->invDtF32;
    for (uint r = gIdx; r < numRows; r += totalThreads)
        avbdUpdateDualRowSpv(r, iter.livePoses, iter, dt);
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if (!avbdGenUpdateJointDualSpv(jobs, iter, jid, invH2))
            pxgAtomicOr(&iter.counters->words[AVBD_CTR_INVALID], AVBD_FAULT_NUMERICAL);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenCommitLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram jobs = *jobsPtr;
    if (jobs.state->mode != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint gIdx = gid.x * 128u + gtid.x;
    if (iter.counters->words[AVBD_CTR_INVALID] != 0u)
    {
        if (gIdx == 0u)
            avbdGenReportRejectThread0Spv(jobs, iter);
        return;
    }
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;
    for (uint b = gIdx; b < iter.totalBodies; b += totalThreads)
    {
        if (iter.livePoses[b].isDynamic != 0u && iter.bodiesCold[b].pairLane != 0u)
            avbdGenCommitCoupledBodyVelocitySpv(iter, b, invDt);
    }
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
        avbdGenCommitJointWritebackSpv(jobs, solverCoreDesc, iter, jid, dt);
}

#else // PXG_WGSL
// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// ===========================================================================

void avbdJointStU8Owned(uint byteAddr, uint val)
{
    const uint shift = (byteAddr & 3u) * 8u;
    const uint wordAddr = byteAddr & ~3u;
    const uint cur = pxgArenaU(wordAddr);
    pxgArenaSetU(wordAddr, (cur & ~(0xFFu << shift)) | ((val & 0xFFu) << shift));
}

void avbdGenReportRejectWgsl(AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint tid)
{
    pxgStorageGroupBarrier();
    const uint reason = pxgArenaU(iter.counters + 60u);
    pxgStorageGroupBarrier();
    if (reason != 0u && tid == 0u)
    {
        if (reason == 1u)
            pxgArenaSetU(iter.counters + 60u, reason | AVBD_FAULT_MISMATCH);
        if (p.status != 0u)
            pxgArenaSetU(p.status, reason);
    }
}

bool avbdGenEvalArticRowLiveWgsl(
    uint jrBase, AvbdWorkMetaWgsl w, uint r,
    uint artiCoreDesc, PxgTransform tA, PxgTransform tB,
    out PxgVec3 jLinA, out PxgVec3 jAngA, out PxgVec3 jLinB, out PxgVec3 jAngB, out float C)
{
    jLinA = pxgVec3Zero(); jAngA = pxgVec3Zero(); jLinB = pxgVec3Zero(); jAngB = pxgVec3Zero(); C = 0.0f;
    const uint artiArr = pxgArenaU(artiCoreDesc + 32u);
    const uint artiBase = artiArr + w.slot * 496u;
    const uint jointsPtr = pxgArenaU(artiBase + 40u);
    const uint jPtr = jointsPtr + w.wb * 544u;
    const PxgTransform parentPose = pxgArenaLdTransform(jPtr + 0u);
    const PxgTransform childPose = pxgArenaLdTransform(jPtr + 28u);
    const bool allLinLocked =
        (pxgArenaLdU8(jPtr + 525u) == AVBD_ARTI_MOTION_LOCKED) &&
        (pxgArenaLdU8(jPtr + 526u) == AVBD_ARTI_MOTION_LOCKED) &&
        (pxgArenaLdU8(jPtr + 527u) == AVBD_ARTI_MOTION_LOCKED);
    const uint jointType = pxgArenaLdU8(jPtr + 535u);
    const PxgTransform FA = pxgTransformTransform(tA, parentPose);
    const PxgTransform FB = pxgTransformTransform(tB, childPose);
    const uint axis = pxgArenaLdU8(jrBase + 1228u + r);
    float rawC = 0.0f;
    if (!avbdGenArticFrameAxis(FA, FB, tA.p, tB.p, allLinLocked, axis, jLinA, jAngA, jLinB, jAngB, rawC))
        return false;

    const uint flags = pxgArenaLdU8(jrBase + 1216u + r);
    const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
    if ((flags & AVBD_GEN_ROW_DRIVE) != 0u)
    {
        const float startC = pxgArenaF(jrBase + 624u + r * 4u);
        if (unwrapped)
            rawC = avbdGenArticUnwrap(rawC, startC);
        const float dk = pxgArenaF(jrBase + 864u + r * 4u);
        const float dd = pxgArenaF(jrBase + 912u + r * 4u);
        const float total = dk + dd;
        if (!(total > 0.0f))
        {
            C = rawC;
            return true;
        }
        const float posC = rawC - pxgArenaF(jrBase + 1008u + r * 4u);
        const float deltaC = unwrapped ? (rawC - startC) : ((axis < AVBD_ARTI_AXIS_X) ? avbdGenWrapPi(rawC - startC) : (rawC - startC));
        const float velC = deltaC - pxgArenaF(jrBase + 960u + r * 4u);
        C = (dk * posC + dd * velC) / total;
        return avbdIsFiniteF(C);
    }

    const float target = pxgArenaF(jrBase + 1008u + r * 4u);
    if (unwrapped)
    {
        const float c0 = pxgArenaF(jrBase + 624u + r * 4u);
        const float startC = ((flags & AVBD_GEN_ROW_ARTIC_FLIP) != 0u) ? (target - c0) : (target + c0);
        rawC = avbdGenArticUnwrap(rawC, startC);
    }
    if ((flags & AVBD_GEN_ROW_ARTIC_FLIP) != 0u)
    {
        jLinA = -jLinA; jAngA = -jAngA; jLinB = -jLinB; jAngB = -jAngB;
        C = target - rawC;
    }
    else
    {
        C = rawC - target;
    }
    return avbdIsFiniteF(C);
}

void avbdGenFinalizeJointCacheWgsl(uint jrBase, AvbdWorkMetaWgsl w, uint bodiesColdBase)
{
    const uint bcA = bodiesColdBase + w.solver0 * 112u;
    const uint bcB = bodiesColdBase + w.solver1 * 112u;
    const float invMassA = (pxgArenaU(bcA + 96u) != 0u) ? (pxgArenaF(bcA + 40u) * w.invMassScale.x) : 0.0f;
    const float invMassB = (pxgArenaU(bcB + 96u) != 0u) ? (pxgArenaF(bcB + 40u) * w.invMassScale.z) : 0.0f;
    float minM = PXG_MAX_F32;
    float maxM = 0.0f;
    if (invMassA > 0.0f) { const float m = 1.0f / invMassA; minM = min(minM, m); maxM = max(maxM, m); }
    if (invMassB > 0.0f) { const float m = 1.0f / invMassB; minM = min(minM, m); maxM = max(maxM, m); }
    pxgArenaSetF(jrBase + 1116u, (maxM > 0.0f) ? minM : 0.0f);
    pxgArenaSetF(jrBase + 1132u, maxM);

    uint jFlags = 0u;
    const uint nRows = pxgArenaU(jrBase + 1180u);
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u)
        {
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u) jFlags |= AVBD_GEN_JOINT_HAS_DRIVE;
            if ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) jFlags |= AVBD_GEN_JOINT_POINT_LOCK;
            if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u) jFlags |= AVBD_GEN_JOINT_ARTIC_INTERNAL;
            const float im = avbdEmbedComputeJointRowInvMobWgsl(
                pxgArenaLdVec3(jrBase + 0u + r * 12u),
                pxgArenaLdVec3(jrBase + 144u + r * 12u),
                pxgArenaLdVec3(jrBase + 288u + r * 12u),
                pxgArenaLdVec3(jrBase + 432u + r * 12u),
                bcA, bcB, w);
            pxgArenaSetF(jrBase + 1056u + r * 4u, im);
        }
        else
        {
            pxgArenaSetF(jrBase + 1056u + r * 4u, 0.0f);
        }
    }
    pxgArenaSetU(jrBase + 1196u, jFlags);
}

float avbdGenEvalRowCCachedWgsl(uint jrBase, AvbdWorkMetaWgsl w, uint r, AvbdEmbedJointEvalCache jc)
{
    const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
    const PxgVec3 jLinA = pxgArenaLdVec3(jrBase + 0u + r * 12u);
    if ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u)
        return pxgDot(jLinA, jc.anchorDiff);
    const PxgVec3 jAngA = pxgArenaLdVec3(jrBase + 144u + r * 12u);
    const PxgVec3 jLinB = pxgArenaLdVec3(jrBase + 288u + r * 12u);
    const PxgVec3 jAngB = pxgArenaLdVec3(jrBase + 432u + r * 12u);
    float posC = pxgArenaF(jrBase + 576u + r * 4u);
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
        posC += pxgDot(jLinA, jc.dPosA) + pxgDot(jAngA, jc.dRotA);
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
        posC += pxgDot(jLinB, jc.dPosB) + pxgDot(jAngB, jc.dRotB);
    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
    {
        const float k = pxgArenaF(jrBase + 864u + r * 4u);
        const float dOverDt = pxgArenaF(jrBase + 912u + r * 4u);
        const float total = k + dOverDt;
        if (!(total > 0.0f))
            return 0.0f;
        float velC = -pxgArenaF(jrBase + 960u + r * 4u);
        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
            velC += pxgDot(jLinA, jc.vPosA) + pxgDot(jAngA, jc.vRotA);
        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
            velC += pxgDot(jLinB, jc.vPosB) + pxgDot(jAngB, jc.vRotB);
        return (k * posC + dOverDt * velC) / total;
    }
    return posC;
}

float avbdGenEvalRowCWgsl(
    uint jrBase, AvbdWorkMetaWgsl w, uint r,
    uint posesBase, uint bodiesColdBase, uint artiCoreDesc,
    uint overrideBody, bool hasOverride, PxgTransform overridePose)
{
    const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
    if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u)
    {
        const uint bA = w.solver0;
        const uint bB = w.solver1;
        PxgTransform tA;
        if (hasOverride && bA == overrideBody) tA = overridePose;
        else { const uint lpA = posesBase + bA * 32u; tA.p = pxgArenaLdVec3(lpA); tA.q = pxgArenaLdQuat(lpA + 16u); }
        PxgTransform tB;
        if (hasOverride && bB == overrideBody) tB = overridePose;
        else { const uint lpB = posesBase + bB * 32u; tB.p = pxgArenaLdVec3(lpB); tB.q = pxgArenaLdQuat(lpB + 16u); }
        PxgVec3 jLA, jAA, jLB, jAB;
        float C = pxgArenaF(jrBase + 576u + r * 4u);
        if (artiCoreDesc != 0u && avbdGenEvalArticRowLiveWgsl(jrBase, w, r, artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
            return C;
        return pxgArenaF(jrBase + 576u + r * 4u);
    }
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, posesBase, bodiesColdBase, overrideBody, hasOverride, overridePose, true, false, jc);
    return avbdGenEvalRowCCachedWgsl(jrBase, w, r, jc);
}

bool avbdDetectCpuPreppedPointLockWgsl(
    uint cdBase, uint srcRows,
    PxgTransform startA, PxgTransform startB, uint wFlags,
    out PxgVec3 trueRAWorld)
{
    const float4 raF = pxgArenaLdFloat4(cdBase + 16u);
    const float4 rbF = pxgArenaLdFloat4(cdBase + 32u);
    const PxgVec3 rAWorld = pxgVec3(raF.x, raF.y, raF.z);
    const PxgVec3 rBWorld = pxgVec3(rbF.x, rbF.y, rbF.z);
    trueRAWorld = rAWorld;
    const uint4 meta = pxgArenaLdUint4(cdBase + 48u);
    if (meta.x != 3u || !avbdIsFiniteV3(rAWorld) || !avbdIsFiniteV3(rBWorld))
        return false;
    const uint rowStart = meta.z;
    const bool staticA = (wFlags & AVBD_WORK_STATIC_A) != 0u;
    const bool staticB = (wFlags & AVBD_WORK_STATIC_B) != 0u;
    const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
    const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
    const uint excluded = PXG_1D_eSPRING | PXG_1D_eANGULAR_CONSTRAINT;

    PxgVec3 linAxes[3];
    PxgVec3 errorVec = pxgVec3Zero();
    for (uint r = 0u; r < 3u; ++r)
    {
        const uint c1d = srcRows + (rowStart + r) * 80u;
        const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
        const float geomErr = pxgArenaF(c1d + 12u);
        const PxgVec3 ang0 = pxgArenaLdVec3(c1d + 16u);
        const float velTarget = pxgArenaF(c1d + 28u);
        const PxgVec3 lin1 = pxgArenaLdVec3(c1d + 32u);
        const float minImp = pxgArenaF(c1d + 44u);
        const PxgVec3 ang1 = pxgArenaLdVec3(c1d + 48u);
        const float maxImp = pxgArenaF(c1d + 60u);
        const uint c1dFlags = pxgArenaLdU16(c1d + 72u);
        if ((c1dFlags & excluded) != 0u ||
            !(minImp < 0.0f && maxImp > 0.0f) ||
            velTarget != 0.0f ||
            !avbdIsFiniteF(geomErr) ||
            abs(pxgDot(lin0, lin0) - 1.0f) >= 1.0e-3f ||
            pxgDot(lin0 - lin1, lin0 - lin1) >= 1.0e-6f)
            return false;
        const PxgVec3 expAngA = staticA ? pxgVec3Zero() : pxgCross(rAWorld, lin0);
        const PxgVec3 expAngB = staticB ? pxgVec3Zero() : pxgCross(rBWorld, lin1);
        const PxgVec3 dA = ang0 - expAngA;
        const PxgVec3 dB = ang1 - expAngB;
        if (sqrt(pxgDot(dA, dA)) > angTolA || sqrt(pxgDot(dB, dB)) > angTolB)
            return false;
        linAxes[r] = lin0;
        errorVec = errorVec + lin0 * geomErr;
    }
    if (abs(pxgDot(linAxes[0], linAxes[1])) >= 1.0e-3f ||
        abs(pxgDot(linAxes[0], linAxes[2])) >= 1.0e-3f ||
        abs(pxgDot(linAxes[1], linAxes[2])) >= 1.0e-3f)
        return false;

    const PxgVec3 startPA = staticA ? rAWorld : (startA.p + rAWorld);
    const PxgVec3 startPB = staticB ? rBWorld : (startB.p + rBWorld);
    const PxgVec3 rawDiff = startPA - startPB;
    const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(rawDiff, rawDiff)) + sqrt(pxgDot(errorVec, errorVec)));
    const PxgVec3 diffShifted = rawDiff - errorVec * 2.0f;
    const PxgVec3 diffDirect = rawDiff - errorVec;
    const float dShifted = sqrt(pxgDot(diffShifted, diffShifted));
    const float dDirect = sqrt(pxgDot(diffDirect, diffDirect));
    if (min(dShifted, dDirect) > errTol)
        return false;
    trueRAWorld = (dShifted <= dDirect) ? (rAWorld - errorVec) : rAWorld;
    return true;
}

bool avbdGenRefreshJointWgsl<let kAllowArticInternal : bool, let kInitFromHistory : bool>(
    AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint jid,
    float dt, float invDt)
{
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    const uint jrBase = p.genRows + jid * 1240u;
    if ((w.flags & AVBD_WORK_DISABLED) != 0u)
    {
        pxgArenaSetU(jrBase + 1180u, 0u);
        pxgArenaStVec3(jrBase + 1184u, pxgVec3Zero());
        pxgArenaStVec3(jrBase + 1200u, pxgVec3Zero());
        pxgArenaStVec3(jrBase + 1168u, pxgVec3Zero());
        return true;
    }

    const uint bA = w.solver0;
    const uint bB = w.solver1;

    // 1) Internal reduced-coordinate articulation joint.
    if (kAllowArticInternal && (w.flags & AVBD_WORK_ARTIC_INTERNAL) != 0u)
    {
        const uint artiRemapId = w.slot;
        const uint linkId = w.wb;
        const uint artiArr = pxgArenaU(iter.artiCoreDesc + 32u);
        const uint artiBase = artiArr + artiRemapId * 496u;
        const uint jPtr = pxgArenaU(artiBase + 40u) + linkId * 544u;
        const uint jdPtr = pxgArenaU(artiBase + 48u) + linkId * 8u;
        const PxgTransform parentPose = pxgArenaLdTransform(jPtr + 0u);
        const PxgTransform childPose = pxgArenaLdTransform(jPtr + 28u);
        const uint jointType = pxgArenaLdU8(jPtr + 535u);
        const uint jointOffset = pxgArenaU(jdPtr + 0u);
        const uint nbDof = pxgArenaLdU8(jdPtr + 4u);
        const bool allLinLocked =
            (pxgArenaLdU8(jPtr + 525u) == AVBD_ARTI_MOTION_LOCKED) &&
            (pxgArenaLdU8(jPtr + 526u) == AVBD_ARTI_MOTION_LOCKED) &&
            (pxgArenaLdU8(jPtr + 527u) == AVBD_ARTI_MOTION_LOCKED);

        const uint lpA = iter.livePoses + bA * 32u;
        const uint lpB = iter.livePoses + bB * 32u;
        PxgTransform poseA; poseA.p = pxgArenaLdVec3(lpA); poseA.q = pxgArenaLdQuat(lpA + 16u);
        PxgTransform poseB; poseB.p = pxgArenaLdVec3(lpB); poseB.q = pxgArenaLdQuat(lpB + 16u);
        if (!avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB) ||
            !avbdTransformIsValid(parentPose) || !avbdTransformIsValid(childPose))
            return false;

        const PxgTransform frameA = pxgTransformTransform(poseA, parentPose);
        const PxgTransform frameB = pxgTransformTransform(poseB, childPose);
        pxgArenaStVec3(jrBase + 1104u, poseA.p); pxgArenaStQuat(jrBase + 1136u, poseA.q);
        pxgArenaStVec3(jrBase + 1120u, poseB.p); pxgArenaStQuat(jrBase + 1152u, poseB.q);
        pxgArenaStVec3(jrBase + 1184u, pxgVec3Zero()); pxgArenaStVec3(jrBase + 1200u, pxgVec3Zero());
        pxgArenaStVec3(jrBase + 1168u, frameA.p - poseA.p);

        const uint histIdx = artiRemapId * p.maxArtiLinks + linkId;
        const bool hasHist = (p.artiHistory != 0u) && (histIdx < p.totalArtiHistorySlots);
        const uint ahBase = hasHist ? (p.artiHistory + histIdx * 104u) : 0u;
        uint motionMask = 0u;
        for (uint ax = 0u; ax < AVBD_ARTI_AXIS_COUNT; ++ax)
            motionMask |= (pxgArenaLdU8(jPtr + 522u + ax) & 0x7u) << (ax * 3u);
        const bool canWarm = kInitFromHistory && hasHist && (pxgArenaU(ahBase + 0u) != 0u) &&
            (pxgArenaU(ahBase + 8u) == jointType) && (pxgArenaU(ahBase + 12u) == motionMask);

        PxgTransform startPoseA = avbdTransformIdentity();
        PxgTransform startPoseB = avbdTransformIdentity();
        PxgTransform startFA = avbdTransformIdentity();
        PxgTransform startFB = avbdTransformIdentity();
        if (kInitFromHistory)
        {
            startPoseA = pxgArenaLdTransform(iter.bodiesCold + bA * 112u);
            startPoseB = pxgArenaLdTransform(iter.bodiesCold + bB * 112u);
            startFA = pxgTransformTransform(startPoseA, parentPose);
            startFB = pxgTransformTransform(startPoseB, childPose);
        }

        const uint jPosArr = pxgArenaU(artiBase + 104u);
        const uint jForceArr = pxgArenaU(artiBase + 128u);
        const uint jTargetPArr = pxgArenaU(artiBase + 136u);
        const uint jTargetVArr = pxgArenaU(artiBase + 144u);

        uint r = 0u;
        for (uint axis = 0u; axis < AVBD_ARTI_AXIS_COUNT; ++axis)
        {
            const uint motion = pxgArenaLdU8(jPtr + 522u + axis);
            if (motion != AVBD_ARTI_MOTION_LOCKED && motion != AVBD_ARTI_MOTION_LIMITED)
                continue;
            PxgVec3 jLA, jAA, jLB, jAB;
            float C = 0.0f;
            if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, allLinLocked, axis, jLA, jAA, jLB, jAB, C))
                return false;

            if (motion == AVBD_ARTI_MOTION_LOCKED)
            {
                if (r >= AVBD_EMBED_MAX_GEN_ROWS)
                    break;
                pxgArenaStVec3(jrBase + 0u + r * 12u, jLA);
                pxgArenaStVec3(jrBase + 144u + r * 12u, jAA);
                pxgArenaStVec3(jrBase + 288u + r * 12u, jLB);
                pxgArenaStVec3(jrBase + 432u + r * 12u, jAB);
                pxgArenaSetF(jrBase + 576u + r * 4u, C);
                avbdJointStU8Owned(jrBase + 1228u + r, axis);
                pxgArenaSetF(jrBase + 1008u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 768u + r * 4u, -PXG_MAX_F32);
                pxgArenaSetF(jrBase + 816u + r * 4u, PXG_MAX_F32);
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                avbdJointStU8Owned(jrBase + 1216u + r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (kInitFromHistory)
                {
                    PxgVec3 sLA, sAA, sLB, sAB;
                    float startC = C;
                    if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                        startC = C;
                    pxgArenaSetF(jrBase + 624u + r * 4u, startC);
                    pxgArenaSetF(jrBase + 672u + r * 4u, canWarm ? avbdGenWarmLambda(pxgArenaF(ahBase + 16u + r * 4u)) : 0.0f);
                    pxgArenaSetF(jrBase + 720u + r * 4u, canWarm ? avbdGenWarmRho(pxgArenaF(ahBase + 64u + axis * 4u)) : AVBD_JOINT_RHO_INIT);
                }
                ++r;
            }
            else
            {
                if (r + 1u >= AVBD_EMBED_MAX_GEN_ROWS)
                    break;
                const float low = pxgArenaF(jPtr + 56u + axis * 8u);
                const float high = pxgArenaF(jPtr + 60u + axis * 8u);
                const uint dofIdx = pxgArenaLdU8(jPtr + 528u + axis);
                const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
                float startC = C;
                if (kInitFromHistory)
                {
                    PxgVec3 sLA, sAA, sLB, sAB;
                    if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                        startC = C;
                    if (unwrapped && dofIdx < nbDof)
                    {
                        const float refVal = (canWarm && dofIdx < 3u)
                            ? pxgArenaF(ahBase + 88u + dofIdx * 4u)
                            : pxgArenaF(jPosArr + (jointOffset + dofIdx) * 4u);
                        startC = avbdGenArticUnwrap(startC, refVal);
                        C = avbdGenArticUnwrap(C, startC);
                    }
                }
                else if (unwrapped)
                {
                    startC = low + pxgArenaF(jrBase + 624u + r * 4u);
                    C = avbdGenArticUnwrap(C, startC);
                }

                // Lower limit row
                pxgArenaStVec3(jrBase + 0u + r * 12u, jLA);
                pxgArenaStVec3(jrBase + 144u + r * 12u, jAA);
                pxgArenaStVec3(jrBase + 288u + r * 12u, jLB);
                pxgArenaStVec3(jrBase + 432u + r * 12u, jAB);
                pxgArenaSetF(jrBase + 576u + r * 4u, C - low);
                avbdJointStU8Owned(jrBase + 1228u + r, axis);
                pxgArenaSetF(jrBase + 1008u + r * 4u, low);
                pxgArenaSetF(jrBase + 768u + r * 4u, -PXG_MAX_F32);
                pxgArenaSetF(jrBase + 816u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                avbdJointStU8Owned(jrBase + 1216u + r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_UNILATERAL | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (kInitFromHistory)
                {
                    pxgArenaSetF(jrBase + 624u + r * 4u, startC - low);
                    pxgArenaSetF(jrBase + 672u + r * 4u, canWarm ? min(0.0f, avbdGenWarmLambda(pxgArenaF(ahBase + 16u + r * 4u))) : 0.0f);
                    pxgArenaSetF(jrBase + 720u + r * 4u, canWarm ? avbdGenWarmRho(pxgArenaF(ahBase + 64u + axis * 4u)) : AVBD_JOINT_RHO_INIT);
                }
                ++r;

                // Upper limit row
                pxgArenaStVec3(jrBase + 0u + r * 12u, -jLA);
                pxgArenaStVec3(jrBase + 144u + r * 12u, -jAA);
                pxgArenaStVec3(jrBase + 288u + r * 12u, -jLB);
                pxgArenaStVec3(jrBase + 432u + r * 12u, -jAB);
                pxgArenaSetF(jrBase + 576u + r * 4u, high - C);
                avbdJointStU8Owned(jrBase + 1228u + r, axis);
                pxgArenaSetF(jrBase + 1008u + r * 4u, high);
                pxgArenaSetF(jrBase + 768u + r * 4u, -PXG_MAX_F32);
                pxgArenaSetF(jrBase + 816u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                avbdJointStU8Owned(jrBase + 1216u + r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_UNILATERAL | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_ARTIC_FLIP | AVBD_GEN_ROW_OUTPUT_FORCE);
                if (kInitFromHistory)
                {
                    pxgArenaSetF(jrBase + 624u + r * 4u, high - startC);
                    pxgArenaSetF(jrBase + 672u + r * 4u, canWarm ? min(0.0f, avbdGenWarmLambda(pxgArenaF(ahBase + 16u + r * 4u))) : 0.0f);
                    pxgArenaSetF(jrBase + 720u + r * 4u, canWarm ? avbdGenWarmRho(pxgArenaF(ahBase + 64u + axis * 4u)) : AVBD_JOINT_RHO_INIT);
                }
                ++r;
            }
        }

        for (uint dofIdx = 0u; dofIdx < nbDof && r < AVBD_EMBED_MAX_GEN_ROWS; ++dofIdx)
        {
            const uint axis = pxgArenaLdU8(jPtr + 516u + dofIdx);
            if (axis >= AVBD_ARTI_AXIS_COUNT)
                continue;
            const uint drvOff = 104u + axis * 32u;
            const float drvStiff = pxgArenaF(jPtr + drvOff + 0u);
            const float drvDamp = pxgArenaF(jPtr + drvOff + 4u);
            const float drvMaxF = pxgArenaF(jPtr + drvOff + 8u);
            const uint drvType = pxgArenaU(jPtr + drvOff + 12u);
            const uint dofGlobal = jointOffset + dofIdx;
            const float jForce = (jForceArr != 0u) ? pxgArenaF(jForceArr + dofGlobal * 4u) : 0.0f;
            const bool hasDrive = (drvType != AVBD_ARTI_DRIVE_NONE) && ((drvStiff > 0.0f) || (drvDamp > 0.0f)) && (drvMaxF > 0.0f);
            const bool hasForce = (jForce != 0.0f) && avbdIsFiniteF(jForce);
            if (!hasDrive && !hasForce)
                continue;

            PxgVec3 jLA, jAA, jLB, jAB;
            float C = 0.0f;
            if (!avbdGenArticFrameAxis(frameA, frameB, poseA.p, poseB.p, allLinLocked, axis, jLA, jAA, jLB, jAB, C))
                return false;

            const bool unwrapped = (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED) && (axis < AVBD_ARTI_AXIS_X);
            if (kInitFromHistory)
            {
                PxgVec3 sLA, sAA, sLB, sAB;
                float startC = C;
                if (!avbdGenArticFrameAxis(startFA, startFB, startPoseA.p, startPoseB.p, allLinLocked, axis, sLA, sAA, sLB, sAB, startC))
                    startC = C;
                if (unwrapped)
                {
                    const float refVal = (canWarm && dofIdx < 3u)
                        ? pxgArenaF(ahBase + 88u + dofIdx * 4u)
                        : pxgArenaF(jPosArr + dofGlobal * 4u);
                    startC = avbdGenArticUnwrap(startC, refVal);
                    C = avbdGenArticUnwrap(C, startC);
                }
                pxgArenaSetF(jrBase + 624u + r * 4u, startC);
            }
            else if (unwrapped)
            {
                C = avbdGenArticUnwrap(C, pxgArenaF(jrBase + 624u + r * 4u));
            }

            const float targetP = (jTargetPArr != 0u) ? pxgArenaF(jTargetPArr + dofGlobal * 4u) : pxgArenaF(jPtr + 296u + axis * 4u);
            const float targetV = (jTargetVArr != 0u) ? pxgArenaF(jTargetVArr + dofGlobal * 4u) : pxgArenaF(jPtr + 320u + axis * 4u);
            const float k = hasDrive ? max(drvStiff, 0.0f) : 0.0f;
            const float dOverDt = hasDrive ? (max(drvDamp, 0.0f) * invDt) : 0.0f;
            const float maxF = hasDrive ? max(drvMaxF, 0.0f) : 0.0f;

            pxgArenaStVec3(jrBase + 0u + r * 12u, jLA);
            pxgArenaStVec3(jrBase + 144u + r * 12u, jAA);
            pxgArenaStVec3(jrBase + 288u + r * 12u, jLB);
            pxgArenaStVec3(jrBase + 432u + r * 12u, jAB);
            pxgArenaSetF(jrBase + 576u + r * 4u, C);
            avbdJointStU8Owned(jrBase + 1228u + r, axis);
            pxgArenaSetF(jrBase + 1008u + r * 4u, targetP);
            pxgArenaSetF(jrBase + 864u + r * 4u, k);
            pxgArenaSetF(jrBase + 912u + r * 4u, dOverDt);
            pxgArenaSetF(jrBase + 960u + r * 4u, targetV * dt);
            pxgArenaSetF(jrBase + 768u + r * 4u, -maxF);
            pxgArenaSetF(jrBase + 816u + r * 4u, maxF);
            pxgArenaSetF(jrBase + 672u + r * 4u, hasForce ? (-jForce) : 0.0f);
            pxgArenaSetF(jrBase + 720u + r * 4u, k + dOverDt);
            uint rFlags = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_DRIVE | AVBD_GEN_ROW_ARTIC_INTERNAL | AVBD_GEN_ROW_OUTPUT_FORCE;
            if (hasDrive && drvType == AVBD_ARTI_DRIVE_ACCELERATION)
                rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            avbdJointStU8Owned(jrBase + 1216u + r, rFlags);
            ++r;
        }

        pxgArenaSetU(jrBase + 1180u, r);
        avbdGenFinalizeJointCacheWgsl(jrBase, w, iter.bodiesCold);
        return true;
    }

    const bool isArtiExt = (w.flags & AVBD_WORK_ARTIC_EXTERNAL) != 0u;

    // 2) CPU-prepped non-D6 rigid or external articulation joint.
    if ((w.flags & AVBD_WORK_CPU_PREPPED) != 0u)
    {
        if (!kInitFromHistory)
        {
            if ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_POINT_LOCK) == 0u)
                return true;
            PxgTransform poseA = avbdTransformIdentity();
            PxgTransform poseB = avbdTransformIdentity();
            if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { const uint lpA = iter.livePoses + bA * 32u; poseA.p = pxgArenaLdVec3(lpA); poseA.q = pxgArenaLdQuat(lpA + 16u); }
            if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { const uint lpB = iter.livePoses + bB * 32u; poseB.p = pxgArenaLdVec3(lpB); poseB.q = pxgArenaLdQuat(lpB + 16u); }
            const PxgVec3 ptLocA = pxgArenaLdVec3(jrBase + 1184u);
            const PxgVec3 ptLocB = pxgArenaLdVec3(jrBase + 1200u);
            const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, ptLocA);
            const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, ptLocB);
            const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? ptLocA : (poseA.p + armA);
            const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? ptLocB : (poseB.p + armB);
            const PxgVec3 diff = pA - pB;
            const uint bcA = iter.bodiesCold + bA * 112u;
            const uint bcB = iter.bodiesCold + bB * 112u;
            const uint nbR = pxgArenaU(jrBase + 1180u);
            for (uint r = 0u; r < nbR; ++r)
            {
                if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                {
                    const PxgVec3 axis = pxgArenaLdVec3(jrBase + 0u + r * 12u);
                    const PxgVec3 jAA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
                    const PxgVec3 jAB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
                    const float cVal = pxgDot(axis, diff);
                    pxgArenaStVec3(jrBase + 144u + r * 12u, jAA);
                    pxgArenaStVec3(jrBase + 432u + r * 12u, jAB);
                    pxgArenaSetF(jrBase + 576u + r * 4u, cVal);
                    const float im = avbdEmbedComputeJointRowInvMobWgsl(axis, jAA, pxgArenaLdVec3(jrBase + 288u + r * 12u), jAB, bcA, bcB, w);
                    pxgArenaSetF(jrBase + 1056u + r * 4u, im);
                    if (!avbdIsFiniteF(cVal))
                        return false;
                }
            }
            return true;
        }

        const uint cdArr = pxgArenaU(p.pre + (isArtiExt ? 200u : 184u));
        const uint srcRows = pxgArenaU(p.pre + (isArtiExt ? 208u : 192u));
        const uint cdBase = cdArr + w.slot * 64u;
        const uint4 meta = pxgArenaLdUint4(cdBase + 48u);
        const uint nbRows = min(meta.x, AVBD_EMBED_MAX_GEN_ROWS);
        const uint rowStart = meta.z;
        const PxgTransform startA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bA * 112u);
        const PxgTransform startB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bB * 112u);
        const float4 raF = pxgArenaLdFloat4(cdBase + 16u);
        const float4 rbF = pxgArenaLdFloat4(cdBase + 32u);
        const PxgVec3 rAWorld = pxgVec3(raF.x, raF.y, raF.z);
        const PxgVec3 rBWorld = pxgVec3(rbF.x, rbF.y, rbF.z);
        const uint histSlot = pxgArenaU(p.pre + 28u) + pxgArenaU(p.pre + 32u) + w.wb;
        const bool hasHist = (p.history != 0u) && (histSlot < p.historySlots);
        const uint hBase = hasHist ? (p.history + histSlot * 216u) : 0u;
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bA * 112u + 92u);
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bB * 112u + 92u);
        const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);

        if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && nbRows == 3u)
        {
            const bool useFixedPointPen = (pxgArenaU(p.state + 52u) != 0u);
            PxgVec3 histLocA = pxgVec3Zero();
            PxgVec3 histLocB = pxgVec3Zero();
            bool warm = false;
            if (hasHist)
            {
                histLocA = pxgArenaLdVec3(hBase + 88u);
                histLocB = pxgArenaLdVec3(hBase + 104u);
                warm = (pxgArenaU(hBase + 12u) == 7u) && (pxgArenaU(hBase + 8u) == p.revision) &&
                    (pxgArenaU(hBase + 16u) == w.wb) && (pxgArenaU(hBase + 20u) == 3u) &&
                    (pxgArenaU(hBase + 24u) != 0u) &&
                    (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB) &&
                    avbdIsFiniteV3(histLocA) && avbdIsFiniteV3(histLocB);
            }

            PxgVec3 localA = pxgVec3Zero();
            PxgVec3 localB = pxgVec3Zero();
            if (warm)
            {
                localA = histLocA;
                localB = histLocB;
            }
            else
            {
                PxgVec3 trueRA = rAWorld;
                avbdDetectCpuPreppedPointLockWgsl(cdBase, srcRows, startA, startB, w.flags, trueRA);
                localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? trueRA : pxgQuatRotateInv(startA.q, trueRA);
                localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
            }

            PxgTransform poseA = avbdTransformIdentity();
            PxgTransform poseB = avbdTransformIdentity();
            if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { const uint lpA = iter.livePoses + bA * 32u; poseA.p = pxgArenaLdVec3(lpA); poseA.q = pxgArenaLdQuat(lpA + 16u); }
            if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { const uint lpB = iter.livePoses + bB * 32u; poseB.p = pxgArenaLdVec3(lpB); poseB.q = pxgArenaLdQuat(lpB + 16u); }
            if (!avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
                return false;

            const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, localA);
            const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, localB);
            const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (poseA.p + armA);
            const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (poseB.p + armB);
            const PxgVec3 diff = pA - pB;

            pxgArenaStVec3(jrBase + 1104u, poseA.p); pxgArenaStQuat(jrBase + 1136u, poseA.q);
            pxgArenaStVec3(jrBase + 1120u, poseB.p); pxgArenaStQuat(jrBase + 1152u, poseB.q);
            pxgArenaStVec3(jrBase + 1184u, localA); pxgArenaStVec3(jrBase + 1200u, localB);
            pxgArenaStVec3(jrBase + 1168u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : armA);
            pxgArenaSetU(jrBase + 1180u, 3u);

            bool outForce = false;
            float sharedMinL = -PXG_MAX_F32;
            float sharedMaxL = PXG_MAX_F32;
            for (uint r = 0u; r < 3u; ++r)
            {
                const uint c1d = srcRows + (rowStart + r) * 80u;
                if ((pxgArenaLdU16(c1d + 72u) & PXG_1D_eOUTPUT_FORCE) != 0u)
                    outForce = true;
                sharedMinL = max(sharedMinL, -pxgArenaF(c1d + 60u));
                sharedMaxL = min(sharedMaxL, -pxgArenaF(c1d + 44u));
            }
            const uint rowFlagBits = AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | (outForce ? AVBD_GEN_ROW_OUTPUT_FORCE : 0u);
            for (uint r = 0u; r < 3u; ++r)
            {
                const PxgVec3 axis = pxgVec3(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
                pxgArenaStVec3(jrBase + 0u + r * 12u, axis);
                pxgArenaStVec3(jrBase + 288u + r * 12u, -axis);
                pxgArenaStVec3(jrBase + 144u + r * 12u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis));
                pxgArenaStVec3(jrBase + 432u + r * 12u, (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis));
                const float dr = avbdVec3Comp(diff, r);
                pxgArenaSetF(jrBase + 576u + r * 4u, dr);
                pxgArenaSetF(jrBase + 624u + r * 4u, dr);
                pxgArenaSetF(jrBase + 768u + r * 4u, sharedMinL);
                pxgArenaSetF(jrBase + 816u + r * 4u, sharedMaxL);
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                avbdJointStU8Owned(jrBase + 1216u + r, rowFlagBits);
                pxgArenaSetF(jrBase + 672u + r * 4u, warm ? clamp(pxgArenaF(hBase + 120u + r * 4u) * lamWarm, sharedMinL, sharedMaxL) : 0.0f);
                pxgArenaSetF(jrBase + 720u + r * 4u, useFixedPointPen ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(pxgArenaF(hBase + 168u + r * 4u)) : AVBD_JOINT_RHO_INIT));
                if (!avbdIsFiniteF(dr))
                    return false;
            }
            avbdGenFinalizeJointCacheWgsl(jrBase, w, iter.bodiesCold);
            return true;
        }

        PxgVec3 linErrVec = pxgVec3Zero();
        for (uint r = 0u; r < nbRows; ++r)
        {
            const uint c1d = srcRows + (rowStart + r) * 80u;
            const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
            const float geomErr = pxgArenaF(c1d + 12u);
            const float velTarget = pxgArenaF(c1d + 28u);
            const PxgVec3 lin1 = pxgArenaLdVec3(c1d + 32u);
            const float minImp = pxgArenaF(c1d + 44u);
            const float maxImp = pxgArenaF(c1d + 60u);
            const uint c1dFlags = pxgArenaLdU16(c1d + 72u);
            if ((c1dFlags & (PXG_1D_eSPRING | PXG_1D_eANGULAR_CONSTRAINT)) == 0u &&
                minImp < 0.0f && maxImp > 0.0f &&
                velTarget == 0.0f &&
                abs(pxgDot(lin0, lin0) - 1.0f) < 1.0e-3f &&
                pxgDot(lin0 - lin1, lin0 - lin1) < 1.0e-6f)
            {
                linErrVec = linErrVec + lin0 * geomErr;
            }
        }
        const PxgVec3 rawPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? rAWorld : (startA.p + rAWorld);
        const PxgVec3 rawPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : (startB.p + rBWorld);
        const PxgVec3 rawDiff = rawPA - rawPB;
        const PxgVec3 dShiftV = rawDiff - linErrVec * 2.0f;
        const PxgVec3 dDirV = rawDiff - linErrVec;
        const PxgVec3 effRA = (pxgDot(dShiftV, dShiftV) < pxgDot(dDirV, dDirV)) ? (rAWorld - linErrVec) : rAWorld;
        const PxgVec3 localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? effRA : pxgQuatRotateInv(startA.q, effRA);
        const PxgVec3 localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
        const PxgVec3 startPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (startA.p + effRA);
        const PxgVec3 startPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (startB.p + rBWorld);
        const PxgVec3 startDiff = startPA - startPB;
        const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
        const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
        const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(startDiff, startDiff)));

        bool canWarmGen = false;
        if (hasHist)
        {
            canWarmGen = (pxgArenaU(hBase + 12u) == 0u) && (pxgArenaU(hBase + 8u) == p.revision) &&
                (pxgArenaU(hBase + 16u) == w.wb) && (pxgArenaU(hBase + 20u) == nbRows) &&
                (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB);
        }

        pxgArenaStVec3(jrBase + 1104u, startA.p); pxgArenaStQuat(jrBase + 1136u, startA.q);
        pxgArenaStVec3(jrBase + 1120u, startB.p); pxgArenaStQuat(jrBase + 1152u, startB.q);
        pxgArenaStVec3(jrBase + 1184u, localA); pxgArenaStVec3(jrBase + 1200u, localB);
        pxgArenaStVec3(jrBase + 1168u, effRA);
        pxgArenaSetU(jrBase + 1180u, nbRows);

        for (uint r = 0u; r < nbRows; ++r)
        {
            const uint c1d = srcRows + (rowStart + r) * 80u;
            const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
            const float geomErr = pxgArenaF(c1d + 12u);
            const PxgVec3 ang0 = pxgArenaLdVec3(c1d + 16u);
            const float velTarget = pxgArenaF(c1d + 28u);
            const PxgVec3 lin1 = pxgArenaLdVec3(c1d + 32u);
            const float minImp = pxgArenaF(c1d + 44u);
            const PxgVec3 ang1 = pxgArenaLdVec3(c1d + 48u);
            const float maxImp = pxgArenaF(c1d + 60u);
            const float mods0 = pxgArenaF(c1d + 64u);
            const float mods1 = pxgArenaF(c1d + 68u);
            const uint c1dFlags = pxgArenaLdU16(c1d + 72u);

            pxgArenaStVec3(jrBase + 0u + r * 12u, lin0);
            pxgArenaStVec3(jrBase + 144u + r * 12u, ang0);
            pxgArenaStVec3(jrBase + 288u + r * 12u, -lin1);
            pxgArenaStVec3(jrBase + 432u + r * 12u, -ang1);
            pxgArenaSetF(jrBase + 576u + r * 4u, geomErr);
            pxgArenaSetF(jrBase + 624u + r * 4u, geomErr);

            float minL = -maxImp;
            float maxL = -minImp;
            uint rFlags = AVBD_GEN_ROW_ACTIVE;
            if (minImp >= 0.0f && maxImp > 0.0f) rFlags |= AVBD_GEN_ROW_UNILATERAL;
            if ((c1dFlags & PXG_1D_eOUTPUT_FORCE) != 0u) rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

            float lam = canWarmGen ? (pxgArenaF(hBase + 120u + r * 4u) * lamWarm) : 0.0f;
            float rho = canWarmGen ? avbdGenWarmRho(pxgArenaF(hBase + 168u + r * 4u)) : AVBD_JOINT_RHO_INIT;
            if ((c1dFlags & PXG_1D_eSPRING) != 0u)
            {
                rFlags |= AVBD_GEN_ROW_DRIVE;
                const float k = max(mods0, 0.0f);
                const float dOverDt = max(mods1, 0.0f) * invDt;
                pxgArenaSetF(jrBase + 864u + r * 4u, k);
                pxgArenaSetF(jrBase + 912u + r * 4u, dOverDt);
                pxgArenaSetF(jrBase + 960u + r * 4u, velTarget * dt);
                if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u) rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
                if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
                {
                    maxL = min(maxL, 0.0f);
                    rFlags |= AVBD_GEN_ROW_UNILATERAL;
                }
                else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && dt > 0.0f)
                {
                    minL *= invDt; maxL *= invDt;
                }
                lam = 0.0f;
                rho = k + dOverDt;
                if (!(rho > 0.0f)) rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            }
            else
            {
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                lam = clamp(lam, minL, maxL);
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) == 0u &&
                    (c1dFlags & PXG_1D_eANGULAR_CONSTRAINT) == 0u &&
                    velTarget == 0.0f &&
                    abs(pxgDot(lin0, lin0) - 1.0f) < 1.0e-3f &&
                    pxgDot(lin0 - lin1, lin0 - lin1) < 1.0e-6f)
                {
                    const PxgVec3 expAngA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(rAWorld, lin0);
                    const PxgVec3 expAngB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(rBWorld, lin1);
                    const PxgVec3 dA = ang0 - expAngA;
                    const PxgVec3 dB = ang1 - expAngB;
                    if (sqrt(pxgDot(dA, dA)) <= angTolA &&
                        sqrt(pxgDot(dB, dB)) <= angTolB &&
                        abs(geomErr - pxgDot(lin0, startDiff)) <= errTol)
                    {
                        rFlags |= AVBD_GEN_ROW_POINT_LOCK;
                    }
                }
            }
            pxgArenaSetF(jrBase + 768u + r * 4u, minL);
            pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
            pxgArenaSetF(jrBase + 672u + r * 4u, lam);
            pxgArenaSetF(jrBase + 720u + r * 4u, rho);
            avbdJointStU8Owned(jrBase + 1216u + r, rFlags);

            if (!avbdIsFiniteV3(lin0) || !avbdIsFiniteV3(ang0) || !avbdIsFiniteV3(lin1) || !avbdIsFiniteV3(ang1) || !avbdIsFiniteF(geomErr))
                return false;
        }
        avbdGenFinalizeJointCacheWgsl(jrBase, w, iter.bodiesCold);
        return true;
    }

    // 3) GPU D6 joint (rigid or external articulation).
    const uint jBase = pxgArenaU(p.pre + (isArtiExt ? 232u : 216u)) + w.slot * 448u;
    PxgTransform c2b0;
    c2b0.q = pxgArenaLdQuat(jBase + 16u);
    c2b0.p = pxgArenaLdVec3(jBase + 32u);
    PxgTransform c2b1;
    c2b1.q = pxgArenaLdQuat(jBase + 48u);
    c2b1.p = pxgArenaLdVec3(jBase + 64u);

    PxgTransform poseA = avbdTransformIdentity();
    PxgTransform poseB = avbdTransformIdentity();
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { const uint lpA = iter.livePoses + bA * 32u; poseA.p = pxgArenaLdVec3(lpA); poseA.q = pxgArenaLdQuat(lpA + 16u); }
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { const uint lpB = iter.livePoses + bB * 32u; poseB.p = pxgArenaLdVec3(lpB); poseB.q = pxgArenaLdQuat(lpB + 16u); }
    if (!avbdTransformIsValid(c2b0) || !avbdTransformIsValid(c2b1) ||
        !avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
        return false;

    pxgArenaStVec3(jrBase + 1104u, poseA.p); pxgArenaStQuat(jrBase + 1136u, poseA.q);
    pxgArenaStVec3(jrBase + 1120u, poseB.p); pxgArenaStQuat(jrBase + 1152u, poseB.q);

    const uint histSlot = kInitFromHistory ? (isArtiExt ? (pxgArenaU(p.pre + 28u) + w.slot) : w.slot) : 0u;
    const uint hBase = kInitFromHistory ? (p.history + histSlot * 216u) : 0u;

    if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u)
    {
        const bool useFixedPointPen = kInitFromHistory && (pxgArenaU(p.state + 52u) != 0u);
        bool warm = false;
        if (kInitFromHistory)
        {
            const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bA * 112u + 92u);
            const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bB * 112u + 92u);
            warm = (pxgArenaU(hBase + 12u) == pxgArenaU(jBase + 424u)) && (pxgArenaU(hBase + 8u) == p.revision) &&
                (pxgArenaU(hBase + 16u) == w.wb) && (pxgArenaU(hBase + 20u) == 3u) &&
                (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB) &&
                avbdVec3Eq(pxgArenaLdVec3(hBase + 48u), c2b0.p) && avbdQuatEq(pxgArenaLdQuat(hBase + 32u), c2b0.q) &&
                avbdVec3Eq(pxgArenaLdVec3(hBase + 76u), c2b1.p) && avbdQuatEq(pxgArenaLdQuat(hBase + 60u), c2b1.q);
        }

        pxgArenaStVec3(jrBase + 1184u, c2b0.p);
        pxgArenaStVec3(jrBase + 1200u, c2b1.p);
        const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, c2b0.p);
        const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, c2b1.p);
        const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : (poseA.p + armA);
        const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? c2b1.p : (poseB.p + armB);
        const PxgVec3 diff = pA - pB;
        pxgArenaStVec3(jrBase + 1168u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : armA);
        pxgArenaSetU(jrBase + 1180u, 3u);

        const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);
        for (uint r = 0u; r < 3u; ++r)
        {
            const PxgVec3 axis = pxgVec3(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
            pxgArenaStVec3(jrBase + 0u + r * 12u, axis);
            pxgArenaStVec3(jrBase + 288u + r * 12u, -axis);
            pxgArenaStVec3(jrBase + 144u + r * 12u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis));
            pxgArenaStVec3(jrBase + 432u + r * 12u, (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis));
            const float dr = avbdVec3Comp(diff, r);
            pxgArenaSetF(jrBase + 576u + r * 4u, dr);
            if (kInitFromHistory) pxgArenaSetF(jrBase + 624u + r * 4u, dr);
            pxgArenaSetF(jrBase + 768u + r * 4u, -PXG_MAX_F32);
            pxgArenaSetF(jrBase + 816u + r * 4u, PXG_MAX_F32);
            pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
            avbdJointStU8Owned(jrBase + 1216u + r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | AVBD_GEN_ROW_OUTPUT_FORCE);
            if (kInitFromHistory)
            {
                pxgArenaSetF(jrBase + 672u + r * 4u, warm ? (pxgArenaF(hBase + 120u + r * 4u) * lamWarm) : 0.0f);
                pxgArenaSetF(jrBase + 720u + r * 4u, useFixedPointPen ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(pxgArenaF(hBase + 168u + r * 4u)) : AVBD_JOINT_RHO_INIT));
            }
            if (!avbdIsFiniteF(dr))
                return false;
        }
        avbdGenFinalizeJointCacheWgsl(jrBase, w, iter.bodiesCold);
        return true;
    }

    if (p.genScratch1d == 0u)
        return false;
    const PxgD6JointDataWgsl j = pxgArenaLdD6JointDataWgsl(jBase);
    const uint rowBase = p.genScratch1d + jid * AVBD_EMBED_MAX_GEN_ROWS * 80u;

    PxgVec3 cA2w = pxgVec3Zero();
    PxgVec3 cB2w = pxgVec3Zero();
    const bool useExt = (w.flags & AVBD_WORK_EXTENDED_LIMITS) != 0u;
    uint nbRows = pxgD6JointSolverPrepWgsl(rowBase, j, poseA, poseB, useExt, cA2w, cB2w);
    if (nbRows > AVBD_EMBED_MAX_GEN_ROWS)
        nbRows = AVBD_EMBED_MAX_GEN_ROWS;

    pxgArenaStVec3(jrBase + 1184u, pxgVec3Zero());
    pxgArenaStVec3(jrBase + 1200u, pxgVec3Zero());
    pxgArenaStVec3(jrBase + 1168u, cA2w - poseA.p);

    uint prevCount = 0u;
    bool canWarm = false;
    const float lamWarm = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u) ? 0.5f : (AVBD_JOINT_ALPHA_VAL * AVBD_JOINT_GAMMA_VAL);
    if (kInitFromHistory)
    {
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bA * 112u + 92u);
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(iter.bodiesCold + bB * 112u + 92u);
        canWarm = (pxgArenaU(hBase + 12u) == j.locked) && (pxgArenaU(hBase + 8u) == p.revision) &&
            (pxgArenaU(hBase + 16u) == w.wb) &&
            (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB) &&
            avbdVec3Eq(pxgArenaLdVec3(hBase + 48u), j.c2b0.p) && avbdQuatEq(pxgArenaLdQuat(hBase + 32u), j.c2b0.q) &&
            avbdVec3Eq(pxgArenaLdVec3(hBase + 76u), j.c2b1.p) && avbdQuatEq(pxgArenaLdQuat(hBase + 60u), j.c2b1.q);
        prevCount = pxgArenaU(hBase + 20u);
    }
    else
    {
        canWarm = true;
        prevCount = pxgArenaU(jrBase + 1180u);
    }

    const uint lockedCount = countbits(j.locked & 0x3fu);
    const bool exactMatch = canWarm && (prevCount == nbRows);
    const bool tailAlign = canWarm && !exactMatch && (lockedCount > 0u) && (prevCount >= lockedCount) && (nbRows >= lockedCount);
    const bool reverseOrder = (!kInitFromHistory) && tailAlign && (nbRows > prevCount);

    pxgArenaSetU(jrBase + 1180u, nbRows);
    for (uint ri = 0u; ri < nbRows; ++ri)
    {
        const uint r = reverseOrder ? (nbRows - 1u - ri) : ri;
        const uint c1d = rowBase + r * 80u;
        const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
        const float geomErr = pxgArenaF(c1d + 12u);
        const PxgVec3 ang0 = pxgArenaLdVec3(c1d + 16u);
        const float velTarget = pxgArenaF(c1d + 28u);
        const PxgVec3 lin1 = pxgArenaLdVec3(c1d + 32u);
        const float minImp = pxgArenaF(c1d + 44u);
        const PxgVec3 ang1 = pxgArenaLdVec3(c1d + 48u);
        const float maxImp = pxgArenaF(c1d + 60u);
        const float mods0 = pxgArenaF(c1d + 64u);
        const float mods1 = pxgArenaF(c1d + 68u);
        const uint c1dFlags = pxgArenaLdU16(c1d + 72u);

        pxgArenaStVec3(jrBase + 0u + r * 12u, lin0);
        pxgArenaStVec3(jrBase + 144u + r * 12u, ang0);
        pxgArenaStVec3(jrBase + 288u + r * 12u, -lin1);
        pxgArenaStVec3(jrBase + 432u + r * 12u, -ang1);
        pxgArenaSetF(jrBase + 576u + r * 4u, geomErr);
        if (kInitFromHistory)
            pxgArenaSetF(jrBase + 624u + r * 4u, geomErr);

        float minL = -maxImp;
        float maxL = -minImp;
        uint rFlags = AVBD_GEN_ROW_ACTIVE;
        if (minImp >= 0.0f && maxImp > 0.0f) rFlags |= AVBD_GEN_ROW_UNILATERAL;
        if ((c1dFlags & PXG_1D_eOUTPUT_FORCE) != 0u) rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

        float lam = 0.0f;
        float rho = AVBD_JOINT_RHO_INIT;
        uint srcIdx = AVBD_EMBED_MAX_U32;
        if (exactMatch)
            srcIdx = r;
        else if (tailAlign && r >= (nbRows - lockedCount))
            srcIdx = (prevCount - lockedCount) + (r - (nbRows - lockedCount));
        if (srcIdx != AVBD_EMBED_MAX_U32)
        {
            if (kInitFromHistory)
            {
                lam = pxgArenaF(hBase + 120u + srcIdx * 4u) * lamWarm;
                rho = avbdGenWarmRho(pxgArenaF(hBase + 168u + srcIdx * 4u));
            }
            else
            {
                lam = pxgArenaF(jrBase + 672u + srcIdx * 4u);
                rho = pxgArenaF(jrBase + 720u + srcIdx * 4u);
            }
        }

        if ((c1dFlags & PXG_1D_eSPRING) != 0u)
        {
            rFlags |= AVBD_GEN_ROW_DRIVE;
            const float k = max(mods0, 0.0f);
            const float dOverDt = max(mods1, 0.0f) * invDt;
            pxgArenaSetF(jrBase + 864u + r * 4u, k);
            pxgArenaSetF(jrBase + 912u + r * 4u, dOverDt);
            pxgArenaSetF(jrBase + 960u + r * 4u, velTarget * dt);
            if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u) rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
            {
                maxL = min(maxL, 0.0f);
                rFlags |= AVBD_GEN_ROW_UNILATERAL;
            }
            else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && dt > 0.0f)
            {
                minL *= invDt; maxL *= invDt;
            }
            lam = 0.0f;
            rho = k + dOverDt;
            if (!(rho > 0.0f)) rFlags &= ~AVBD_GEN_ROW_ACTIVE;
        }
        else
        {
            pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
            if ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u)
                lam = clamp(lam, minL, maxL);
        }

        pxgArenaSetF(jrBase + 768u + r * 4u, minL);
        pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
        pxgArenaSetF(jrBase + 672u + r * 4u, lam);
        pxgArenaSetF(jrBase + 720u + r * 4u, rho);
        avbdJointStU8Owned(jrBase + 1216u + r, rFlags);

        if (!avbdIsFiniteV3(lin0) || !avbdIsFiniteV3(ang0) || !avbdIsFiniteV3(lin1) || !avbdIsFiniteV3(ang1) || !avbdIsFiniteF(geomErr))
            return false;
    }
    avbdGenFinalizeJointCacheWgsl(jrBase, w, iter.bodiesCold);
    return true;
}

AvbdSym6 avbdLoadProxySym6Wgsl(uint pBase)
{
    const uint m = pBase + 432u;
    AvbdSym6 h;
    h.m00 = pxgArenaF(m + 0u);  h.m01 = pxgArenaF(m + 4u);  h.m02 = pxgArenaF(m + 8u);
    h.m03 = pxgArenaF(m + 12u); h.m04 = pxgArenaF(m + 16u); h.m05 = pxgArenaF(m + 20u);
    h.m11 = pxgArenaF(m + 28u); h.m12 = pxgArenaF(m + 32u); h.m13 = pxgArenaF(m + 36u);
    h.m14 = pxgArenaF(m + 40u); h.m15 = pxgArenaF(m + 44u);
    h.m22 = pxgArenaF(m + 56u); h.m23 = pxgArenaF(m + 60u); h.m24 = pxgArenaF(m + 64u); h.m25 = pxgArenaF(m + 68u);
    h.m33 = pxgArenaF(m + 84u); h.m34 = pxgArenaF(m + 88u); h.m35 = pxgArenaF(m + 92u);
    h.m44 = pxgArenaF(m + 112u); h.m45 = pxgArenaF(m + 116u);
    h.m55 = pxgArenaF(m + 140u);
    return h;
}

float avbdGenEvalBodyScalarEnergyWgsl<let kAllowArticInternal : bool>(
    AvbdProgramWgsl p, AvbdFullIterWgsl iter,
    uint b, uint cBegin, uint cEnd, uint jBegin, uint jEnd,
    AvbdBodyPrimalWgsl bp, PxgMat33 inertiaF, PxgQuat qTargetF,
    PxgTransform cand, float invH2)
{
    float energy = 0.0f;
    bool usedProxy = false;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies && (b - iter.numRigidBodies) < iter.totalArtiLinks)
    {
        const uint pBase = iter.artiProxies + (b - iter.numRigidBodies) * 784u;
        if (pxgArenaU(pBase + 620u) != 0u)
        {
            usedProxy = true;
            const PxgVec3 dpF = cand.p - bp.target;
            const PxgVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, cand.q);
            AvbdVec6 x;
            x.v0 = dpF.x; x.v1 = dpF.y; x.v2 = dpF.z;
            x.v3 = dthF.x; x.v4 = dthF.y; x.v5 = dthF.z;
            const AvbdSym6 pm = avbdLoadProxySym6Wgsl(pBase);
            const AvbdVec6 mx = avbdSym6MulVec(pm, x);
            energy =
                0.5f * (x.v0 * mx.v0 + x.v1 * mx.v1 + x.v2 * mx.v2 + x.v3 * mx.v3 + x.v4 * mx.v4 + x.v5 * mx.v5) +
                x.v0 * pxgArenaF(pBase + 576u) + x.v1 * pxgArenaF(pBase + 580u) + x.v2 * pxgArenaF(pBase + 584u) +
                x.v3 * pxgArenaF(pBase + 588u) + x.v4 * pxgArenaF(pBase + 592u) + x.v5 * pxgArenaF(pBase + 596u);
        }
    }
    if (!usedProxy)
    {
        const PxgVec3 dp = cand.p - bp.target;
        energy = 0.5f * bp.massInvH2 * pxgDot(dp, dp) +
            avbdEmbedRotationInertialPotential(qTargetF, cand.q, inertiaF).energy;
    }

    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
        const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u);
        if ((row.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + rowIdx * 32u);
        PxgVec3 p0, p1;
        const uint b0 = row.bodyA;
        const uint b1 = row.bodyB;
        if ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
        {
            p0 = (b0 == b) ? cand.p : ((b0 != PXG_MAX_U32 && b0 != 0u) ? pxgArenaLdVec3(iter.livePoses + b0 * 32u) : row.normalArmA);
            p1 = (b1 == b) ? cand.p : ((b1 != PXG_MAX_U32 && b1 != 0u) ? pxgArenaLdVec3(iter.livePoses + b1 * 32u) : row.normalArmB);
        }
        else
        {
            if (b0 == b) p0 = cand.p + pxgQuatRotate(cand.q, row.normalArmA);
            else if (b0 != PXG_MAX_U32) { const uint lp = iter.livePoses + b0 * 32u; p0 = pxgArenaLdVec3(lp) + pxgQuatRotate(pxgArenaLdQuat(lp + 16u), row.normalArmA); }
            else p0 = row.normalArmA;

            if (b1 == b) p1 = cand.p + pxgQuatRotate(cand.q, row.normalArmB);
            else if (b1 != PXG_MAX_U32) { const uint lp = iter.livePoses + b1 * 32u; p1 = pxgArenaLdVec3(lp) + pxgQuatRotate(pxgArenaLdQuat(lp + 16u), row.normalArmB); }
            else p1 = row.normalArmB;
        }
        const float cx = pxgDot(row.n, p0 - p1) + row.normalBias;
        energy += avbdEmbedBoundedRowEnergy(cx, dual.penalty.x, dual.force.x, row.minForce, 0.0f);
    }

    const bool allPointLock = (pxgArenaU(p.state + 52u) != 0u);
    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        const uint jrBase = p.genRows + jid * 1240u;
        const uint nbR = pxgArenaU(jrBase + 1180u);
        const bool isA = (w.solver0 == b);
        const float scale = isA ? w.invMassScale.x : w.invMassScale.z;
        if (!(scale > 0.0f) || nbR == 0u)
            continue;
        const bool hasArticInt = kAllowArticInternal && ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u);
        AvbdEmbedJointEvalCache jc;
        if (!hasArticInt)
            avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, iter.livePoses, iter.bodiesCold, b, true, cand, true, false, jc);
        for (uint r = 0u; r < nbR; ++r)
        {
            const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            const float C = hasArticInt
                ? avbdGenEvalRowCWgsl(jrBase, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, b, true, cand)
                : avbdGenEvalRowCCachedWgsl(jrBase, w, r, jc);
            const float minL = pxgArenaF(jrBase + 768u + r * 4u);
            const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedWgsl(jrBase, r);
                if (drivePen > 0.0f)
                    energy += scale * avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL);
                if (kAllowArticInternal)
                {
                    const float extF = pxgArenaF(jrBase + 672u + r * 4u);
                    if ((rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u && extF != 0.0f)
                        energy += scale * extF * C;
                }
            }
            else
            {
                const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
                float dummyStep = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(useFixedPointPen, pxgArenaF(jrBase + 720u + r * 4u),
                    pxgArenaF(jrBase + 1056u + r * 4u), pxgArenaF(jrBase + 1116u), pxgArenaF(jrBase + 1132u), invH2, dummyStep);
                energy += scale * avbdEmbedBoundedRowEnergy(C, hardPen, pxgArenaF(jrBase + 672u + r * 4u), minL, maxL);
            }
        }
    }
    return energy;
}

bool avbdGenSolvePrimalBodyWgsl<let kAllowArticInternal : bool>(AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint b, float invH2)
{
    const uint lpBase = iter.livePoses + b * 32u;
    if (pxgArenaU(lpBase + 12u) == 0u)
        return true;

    const bool hasRows = (pxgArenaU(iter.counters + 0u) != 0u);
    const uint cBegin = hasRows ? pxgArenaU(iter.bodyOffsets + b * 4u) : 0u;
    const uint cEnd = hasRows ? pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u) : 0u;
    const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
    const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
    if (cBegin == cEnd && jBegin == jEnd)
        return true;

    const AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(iter.bodiesPrimal + b * 64u);
    PxgTransform pose; pose.p = pxgArenaLdVec3(lpBase + 0u); pose.q = pxgArenaLdQuat(lpBase + 16u);
    const PxgMat33 inertiaF = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));
    const PxgQuat qTargetF = bp.rotationTarget;
    const AvbdEmbedRotPotential rotation = avbdEmbedRotationInertialPotential(qTargetF, pose.q, inertiaF);

    AvbdSym6 h = avbdSym6Zero();
    AvbdVec6 rhs;
    float initialEnergy = 0.0f;

    bool usedProxy = false;
    if (iter.useFeatherstoneCoupling != 0u && b >= iter.numRigidBodies && (b - iter.numRigidBodies) < iter.totalArtiLinks)
    {
        const uint pBase = iter.artiProxies + (b - iter.numRigidBodies) * 784u;
        if (pxgArenaU(pBase + 620u) != 0u)
        {
            usedProxy = true;
            const PxgVec3 dpF = pose.p - bp.target;
            const PxgVec3 dthF = avbdGpuQuatLogWorld(bp.rotationTarget, pose.q);
            AvbdVec6 x0;
            x0.v0 = dpF.x; x0.v1 = dpF.y; x0.v2 = dpF.z;
            x0.v3 = dthF.x; x0.v4 = dthF.y; x0.v5 = dthF.z;
            h = avbdLoadProxySym6Wgsl(pBase);
            const AvbdVec6 mx = avbdSym6MulVec(h, x0);
            const float fb0 = pxgArenaF(pBase + 576u), fb1 = pxgArenaF(pBase + 580u), fb2 = pxgArenaF(pBase + 584u);
            const float fb3 = pxgArenaF(pBase + 588u), fb4 = pxgArenaF(pBase + 592u), fb5 = pxgArenaF(pBase + 596u);
            rhs.v0 = -(fb0 + mx.v0); rhs.v1 = -(fb1 + mx.v1); rhs.v2 = -(fb2 + mx.v2);
            rhs.v3 = -(fb3 + mx.v3); rhs.v4 = -(fb4 + mx.v4); rhs.v5 = -(fb5 + mx.v5);
            initialEnergy =
                0.5f * (x0.v0 * mx.v0 + x0.v1 * mx.v1 + x0.v2 * mx.v2 + x0.v3 * mx.v3 + x0.v4 * mx.v4 + x0.v5 * mx.v5) +
                x0.v0 * fb0 + x0.v1 * fb1 + x0.v2 * fb2 + x0.v3 * fb3 + x0.v4 * fb4 + x0.v5 * fb5;
        }
    }
    if (!usedProxy)
    {
        const float massInvH2F = bp.massInvH2;
        const PxgVec3 dp0 = pose.p - bp.target;
        rhs.v0 = -dp0.x * massInvH2F; rhs.v1 = -dp0.y * massInvH2F; rhs.v2 = -dp0.z * massInvH2F;
        rhs.v3 = -rotation.gradient.x; rhs.v4 = -rotation.gradient.y; rhs.v5 = -rotation.gradient.z;
        h.m00 = massInvH2F; h.m11 = massInvH2F; h.m22 = massInvH2F;
        h.m33 = rotation.gn00; h.m34 = rotation.gn01; h.m35 = rotation.gn02;
        h.m44 = rotation.gn11; h.m45 = rotation.gn12; h.m55 = rotation.gn22;
        initialEnergy = 0.5f * massInvH2F * pxgDot(dp0, dp0) + rotation.energy;
    }

    bool scalarObjective = true;
    bool anyNonlinearOrBound = (cBegin != cEnd);

    for (uint slot = cBegin; slot < cEnd; ++slot)
    {
        const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
        const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u);
        if ((row.flags & AVBD_GPU_ROW_FS_SELF) != 0u)
            continue;
        const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + rowIdx * 32u);
        const PxgVec3 t1 = pxgCross(row.n, row.t0);
        bool stick = false;
        const PxgVec3 coord = avbdRowCoordinatesWgsl(iter.livePoses, row, t1);
        const PxgVec3 f = avbdRowForceWgsl(row, dual, coord, stick);

        const bool side = (row.bodyB == b);
        const bool hasFriction = (row.friction > 0.0f);
        if (hasFriction) scalarObjective = false;
        else initialEnergy += avbdEmbedBoundedRowEnergy(coord.x, dual.penalty.x, dual.force.x, row.minForce, 0.0f);

        const PxgVec3 localNArm = side ? row.normalArmB : row.normalArmA;
        const PxgVec3 rotNArm = pxgQuatRotate(pose.q, localNArm);
        const PxgVec3 normalArm = ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u) ? pxgVec3Zero() : rotNArm;
        const PxgVec3 v0 = side ? -row.n : row.n;
        avbdSym6AddRank16(h, rhs, v0, pxgCross(normalArm, v0), dual.penalty.x, f.x);
        if (hasFriction)
        {
            const PxgVec3 tangentArm = ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
                ? rotNArm
                : pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
            const PxgVec3 v1 = side ? -row.t0 : row.t0;
            avbdSym6AddRank16(h, rhs, v1, pxgCross(tangentArm, v1), dual.penalty.y, f.y);
            const PxgVec3 v2 = side ? -t1 : t1;
            avbdSym6AddRank16(h, rhs, v2, pxgCross(tangentArm, v2), dual.penalty.z, f.z);
        }
    }

    const bool allPointLock = (pxgArenaU(p.state + 52u) != 0u);
    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        const uint jrBase = p.genRows + jid * 1240u;
        const uint nbR = pxgArenaU(jrBase + 1180u);
        const bool isA = (w.solver0 == b);
        const float linScale = isA ? w.invMassScale.x : w.invMassScale.z;
        const float angScale = isA ? w.invMassScale.y : w.invMassScale.w;
        if ((linScale <= 0.0f && angScale <= 0.0f) || nbR == 0u)
            continue;
        if (linScale != angScale) scalarObjective = false;
        const float crossScale = (linScale == angScale) ? linScale : sqrt(linScale * angScale);
        const bool hasArticInt = kAllowArticInternal && ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u);
        if (hasArticInt) anyNonlinearOrBound = true;

        AvbdEmbedJointEvalCache jc;
        if (!hasArticInt)
            avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, iter.livePoses, iter.bodiesCold, b, true, pose, true, false, jc);

        for (uint r = 0u; r < nbR; ++r)
        {
            const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            PxgVec3 jLin = isA ? pxgArenaLdVec3(jrBase + 0u + r * 12u) : pxgArenaLdVec3(jrBase + 288u + r * 12u);
            PxgVec3 jAng = isA ? pxgArenaLdVec3(jrBase + 144u + r * 12u) : pxgArenaLdVec3(jrBase + 432u + r * 12u);
            float C = 0.0f;
            if (kAllowArticInternal && (rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u)
            {
                const uint lp0 = iter.livePoses + w.solver0 * 32u;
                const uint lp1 = iter.livePoses + w.solver1 * 32u;
                PxgTransform tA; tA.p = pxgArenaLdVec3(lp0); tA.q = pxgArenaLdQuat(lp0 + 16u);
                PxgTransform tB; tB.p = pxgArenaLdVec3(lp1); tB.q = pxgArenaLdQuat(lp1 + 16u);
                PxgVec3 jLA, jAA, jLB, jAB;
                if (iter.artiCoreDesc != 0u && avbdGenEvalArticRowLiveWgsl(jrBase, w, r, iter.artiCoreDesc, tA, tB, jLA, jAA, jLB, jAB, C))
                {
                    jLin = isA ? jLA : jLB;
                    jAng = isA ? jAA : jAB;
                }
                else
                {
                    C = pxgArenaF(jrBase + 576u + r * 4u);
                }
            }
            else
            {
                C = avbdGenEvalRowCCachedWgsl(jrBase, w, r, jc);
            }

            float f = 0.0f;
            float pen = 0.0f;
            const float minL = pxgArenaF(jrBase + 768u + r * 4u);
            const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedWgsl(jrBase, r);
                const float extF = (kAllowArticInternal && (rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u) ? pxgArenaF(jrBase + 672u + r * 4u) : 0.0f;
                if (!(drivePen > 0.0f) && extF == 0.0f)
                    continue;
                if (drivePen > 0.0f)
                {
                    const float raw = drivePen * C;
                    if (raw < minL || raw > maxL) anyNonlinearOrBound = true;
                    f = clamp(raw, minL, maxL);
                    pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
                    if (scalarObjective) initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL);
                }
                if (kAllowArticInternal && (rf & AVBD_GEN_ROW_ARTIC_INTERNAL) != 0u && extF != 0.0f)
                {
                    f += extF;
                    if (scalarObjective) initialEnergy += linScale * extF * C;
                }
            }
            else
            {
                const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
                float dummyStep = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(useFixedPointPen, pxgArenaF(jrBase + 720u + r * 4u),
                    pxgArenaF(jrBase + 1056u + r * 4u), pxgArenaF(jrBase + 1116u), pxgArenaF(jrBase + 1132u), invH2, dummyStep);
                const float lamR = pxgArenaF(jrBase + 672u + r * 4u);
                const float raw = lamR + hardPen * C;
                if (scalarObjective) initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, hardPen, lamR, minL, maxL);
                if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL) anyNonlinearOrBound = true;
                f = clamp(raw, minL, maxL);
                if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u && !(raw < maxL))
                    continue;
                pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
            }

            avbdSym6AddJointRow(h, rhs, jLin, jAng, linScale, angScale, crossScale, pen, f);
            if (angScale > 0.0f && iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u && (rf & AVBD_GEN_ROW_POINT_LOCK) != 0u)
            {
                const PxgVec3 rWorld = jc.selfArm;
                const float rSq = pxgDot(rWorld, rWorld);
                const PxgVec3 jLA = pxgArenaLdVec3(jrBase + 0u + r * 12u);
                const float gStiff = -(isA ? 1.0f : -1.0f) * f * pxgDot(jLA, rWorld);
                if (gStiff > 0.0f && rSq > 1.0e-12f)
                {
                    const float gs = gStiff * angScale;
                    const float invRSq = 1.0f / rSq;
                    const float gInv = gs * invRSq;
                    h.m33 += gs - gInv * rWorld.x * rWorld.x;
                    h.m34 -= gInv * rWorld.x * rWorld.y;
                    h.m35 -= gInv * rWorld.x * rWorld.z;
                    h.m44 += gs - gInv * rWorld.y * rWorld.y;
                    h.m45 -= gInv * rWorld.y * rWorld.z;
                    h.m55 += gs - gInv * rWorld.z * rWorld.z;
                }
            }
        }
    }

    const float g0 = -rhs.v0, g1 = -rhs.v1, g2 = -rhs.v2;
    const float g3 = -rhs.v3, g4 = -rhs.v4, g5 = -rhs.v5;
    AvbdVec6 xv;
    if (!avbdSym6SolveLdlt(h, rhs, bp.lockFlags, xv))
        return false;

    PxgVec3 dp = pxgVec3(xv.v0, xv.v1, xv.v2);
    PxgVec3 dth = pxgVec3(xv.v3, xv.v4, xv.v5);
    const float angMag = sqrt(pxgDot(dth, dth));
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
    {
        const float sc = AVBD_EMBED_MAX_ROT_STEP / angMag;
        dp = dp * sc; dth = dth * sc;
    }

    const bool fastQuad = !anyNonlinearOrBound && angMag <= 0.005f &&
        pxgDot(dp, dp) <= (1.0e-6f * iter.lengthScale * iter.lengthScale);
    if (scalarObjective && !fastQuad)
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
                const float slope =
                    g0 * accDp.x + g1 * accDp.y + g2 * accDp.z +
                    g3 * accDth.x + g4 * accDth.y + g5 * accDth.z;
                const float trialEnergy = avbdGenEvalBodyScalarEnergyWgsl<kAllowArticInternal>(p, iter, b, cBegin, cEnd, jBegin, jEnd,
                    bp, inertiaF, qTargetF, cand, invH2);
                if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
                {
                    pxgArenaStVec3(lpBase + 0u, cand.p);
                    pxgArenaStQuat(lpBase + 16u, cand.q);
                    return true;
                }
            }
            fraction *= 0.5f;
        }
        return true;
    }

    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    pxgArenaStVec3(lpBase + 0u, pose.p);
    pxgArenaStQuat(lpBase + 16u, pose.q);
    return true;
}

bool avbdGenUpdateJointDualWgsl<let kAllowArticInternal : bool>(AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint jid, float invH2)
{
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    const uint jrBase = p.genRows + jid * 1240u;
    const uint nbR = pxgArenaU(jrBase + 1180u);
    if ((w.flags & AVBD_WORK_DISABLED) != 0u || nbR == 0u)
        return true;

    const uint bcA = iter.bodiesCold + w.solver0 * 112u;
    const uint bcB = iter.bodiesCold + w.solver1 * 112u;
    const bool allPointLock = (pxgArenaU(p.state + 52u) != 0u);
    const bool hasArticInt = kAllowArticInternal && ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_ARTIC_INTERNAL) != 0u);
    AvbdEmbedJointEvalCache jc;
    if (!hasArticInt)
        avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, iter.livePoses, iter.bodiesCold, PXG_MAX_U32, false, avbdTransformIdentity(), false, false, jc);

    const float linMob = (iter.useFeatherstoneCoupling != 0u && iter.nbActiveArticulations > 0u)
        ? (((pxgArenaU(bcA + 96u) != 0u) ? (pxgArenaF(bcA + 40u) * w.invMassScale.x) : 0.0f) +
           ((pxgArenaU(bcB + 96u) != 0u) ? (pxgArenaF(bcB + 40u) * w.invMassScale.z) : 0.0f))
        : 0.0f;

    for (uint r = 0u; r < nbR; ++r)
    {
        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
            continue;
        if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            if (!kAllowArticInternal || (rf & AVBD_GEN_ROW_ARTIC_INTERNAL) == 0u)
                pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
            continue;
        }
        const bool useFixedPointPen = ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u) && allPointLock;
        float rho = pxgArenaF(jrBase + 720u + r * 4u);
        float dualStep = rho;
        avbdEmbedHardJointPenaltyCached(useFixedPointPen, rho,
            pxgArenaF(jrBase + 1056u + r * 4u), pxgArenaF(jrBase + 1116u), pxgArenaF(jrBase + 1132u), invH2, dualStep);
        if (linMob > 1.0e-12f && (rf & AVBD_GEN_ROW_POINT_LOCK) != 0u && invH2 > 0.0f)
            dualStep = dualStep / (1.0f + (dualStep / invH2) * linMob);
        const float C = hasArticInt
            ? avbdGenEvalRowCWgsl(jrBase, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity())
            : avbdGenEvalRowCCachedWgsl(jrBase, w, r, jc);
        const float retention = useFixedPointPen ? AVBD_POINT_LOCK_DUAL_DECAY_VAL : 1.0f;
        const float minL = pxgArenaF(jrBase + 768u + r * 4u);
        const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
        const float nextL = clamp(pxgArenaF(jrBase + 672u + r * 4u) * retention + dualStep * C, minL, maxL);
        pxgArenaSetF(jrBase + 672u + r * 4u, nextL);
        if (!useFixedPointPen && nextL > minL && nextL < maxL)
        {
            const PxgVec3 jLA = pxgArenaLdVec3(jrBase + 0u + r * 12u);
            const PxgVec3 jLB = pxgArenaLdVec3(jrBase + 288u + r * 12u);
            const bool angRow = (pxgDot(jLA, jLA) < 1.0e-12f && pxgDot(jLB, jLB) < 1.0e-12f);
            const float rowBeta = angRow ? (AVBD_JOINT_BETA_VAL * AVBD_JOINT_BETA_ANG_SCALE) : AVBD_JOINT_BETA_VAL;
            rho = min(AVBD_JOINT_RHO_MAX_VAL, rho + rowBeta * abs(C));
            pxgArenaSetF(jrBase + 720u + r * 4u, rho);
        }
        if (!avbdIsFiniteF(nextL) || !avbdIsFiniteF(rho))
            return false;
    }
    return true;
}

void avbdGenCommitCoupledBodyVelocityWgsl(AvbdFullIterWgsl iter, uint b, float invDt)
{
    const uint lpBase = iter.livePoses + b * 32u;
    const uint bcBase = iter.bodiesCold + b * 112u;
    const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
    PxgVec3 lin, ang;
    avbdPairPoseVelocity(pxgArenaLdVec3(lpBase + 0u), startPose.p, pxgArenaLdQuat(lpBase + 16u), startPose.q, invDt, lin, ang);
    const uint vBase = iter.velocities + b * 24u;
    pxgArenaStVec3(vBase + 0u, lin);
    pxgArenaStVec3(vBase + 12u, ang);
}

void avbdGenCommitJointWritebackWgsl(
    AvbdProgramWgsl p, uint solverCoreDesc, AvbdFullIterWgsl iter, uint jid, float dt)
{
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    if ((w.flags & AVBD_WORK_HYBRID_SKIP) != 0u)
        return;
    const uint jrBase = p.genRows + jid * 1240u;
    const uint nbR = pxgArenaU(jrBase + 1180u);
    const uint bcA = iter.bodiesCold + w.solver0 * 112u;
    const uint bcB = iter.bodiesCold + w.solver1 * 112u;

    if ((w.flags & AVBD_WORK_ARTIC_INTERNAL) != 0u)
    {
        const uint artiRemapId = w.slot;
        const uint linkId = w.wb;
        const uint artiArr = pxgArenaU(iter.artiCoreDesc + 32u);
        const uint artiBase = artiArr + artiRemapId * 496u;
        const uint jPtr = pxgArenaU(artiBase + 40u) + linkId * 544u;
        const uint jointType = pxgArenaLdU8(jPtr + 535u);
        const PxgTransform childPose = pxgArenaLdTransform(jPtr + 28u);
        const uint histIdx = artiRemapId * p.maxArtiLinks + linkId;
        if (p.artiHistory != 0u && histIdx < p.totalArtiHistorySlots)
        {
            const uint ahBase = p.artiHistory + histIdx * 104u;
            pxgArenaSetU(ahBase + 0u, 1u);
            pxgArenaSetU(ahBase + 4u, p.revision);
            pxgArenaSetU(ahBase + 8u, jointType);
            uint motionMask = 0u;
            for (uint ax = 0u; ax < AVBD_ARTI_AXIS_COUNT; ++ax)
            {
                motionMask |= (pxgArenaLdU8(jPtr + 522u + ax) & 0x7u) << (ax * 3u);
                pxgArenaSetF(ahBase + 64u + ax * 4u, AVBD_JOINT_RHO_INIT);
            }
            pxgArenaSetU(ahBase + 12u, motionMask);
            for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
            {
                if (r < nbR && (pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) == 0u)
                {
                    pxgArenaSetF(ahBase + 16u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
                    const uint ax = pxgArenaLdU8(jrBase + 1228u + r);
                    if (ax < AVBD_ARTI_AXIS_COUNT)
                        pxgArenaSetF(ahBase + 64u + ax * 4u, max(pxgArenaF(ahBase + 64u + ax * 4u), pxgArenaF(jrBase + 720u + r * 4u)));
                }
                else
                {
                    pxgArenaSetF(ahBase + 16u + r * 4u, 0.0f);
                }
            }
        }

        PxgVec3 fWorld = pxgVec3Zero();
        PxgVec3 tauComWorld = pxgVec3Zero();
        for (uint r = 0u; r < nbR; ++r)
        {
            const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            float force = pxgArenaF(jrBase + 672u + r * 4u);
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                float df = 0.0f;
                if (drivePen > 0.0f)
                {
                    const float C = avbdGenEvalRowCWgsl(jrBase, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity());
                    df = clamp(drivePen * C, pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
                }
                force = df + force;
            }
            fWorld = fWorld + pxgArenaLdVec3(jrBase + 288u + r * 12u) * (-force);
            tauComWorld = tauComWorld + pxgArenaLdVec3(jrBase + 432u + r * 12u) * (-force);
        }
        const PxgQuat lpBQ = pxgArenaLdQuat(iter.livePoses + w.solver1 * 32u + 16u);
        const PxgVec3 dW = pxgQuatRotate(lpBQ, childPose.p);
        const PxgVec3 tauJointWorld = tauComWorld - pxgCross(dW, fWorld);
        const PxgQuat qChildJoint = lpBQ * childPose.q;
        const uint incArr = pxgArenaU(artiBase + 72u);
        pxgArenaStVec3(incArr + linkId * 24u + 0u, pxgQuatRotateInv(qChildJoint, fWorld));
        pxgArenaStVec3(incArr + linkId * 24u + 12u, pxgQuatRotateInv(qChildJoint, tauJointWorld));
        return;
    }

    const bool isCpuPrepped = (w.flags & AVBD_WORK_CPU_PREPPED) != 0u;
    const bool isArtiExt = (w.flags & AVBD_WORK_ARTIC_EXTERNAL) != 0u;
    const uint histSlot = isCpuPrepped
        ? (pxgArenaU(p.pre + 28u) + pxgArenaU(p.pre + 32u) + w.wb)
        : (isArtiExt ? (pxgArenaU(p.pre + 28u) + w.slot) : w.slot);
    const bool hasHist = (p.history != 0u) && (histSlot < p.historySlots);
    const uint hBase = hasHist ? (p.history + histSlot * 216u) : 0u;
    if (hasHist)
    {
        pxgArenaSetU(hBase + 8u, p.revision);
        pxgArenaSetU(hBase + 16u, w.wb);
        pxgArenaSetU(hBase + 20u, nbR);
        pxgArenaStVec3(hBase + 88u, pxgArenaLdVec3(jrBase + 1184u));
        pxgArenaStVec3(hBase + 104u, pxgArenaLdVec3(jrBase + 1200u));
        pxgArenaSetU(hBase + 0u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(bcA + 92u));
        pxgArenaSetU(hBase + 4u, (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(bcB + 92u));
        if (!isCpuPrepped)
        {
            const uint jBase = pxgArenaU(p.pre + (isArtiExt ? 232u : 216u)) + w.slot * 448u;
            pxgArenaSetU(hBase + 12u, pxgArenaU(jBase + 424u));
            pxgArenaSetU(hBase + 24u, ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && pxgArenaU(p.state + 52u) != 0u) ? 1u : 0u);
            pxgArenaStTransform(hBase + 32u, pxgArenaLdTransform(jBase + 16u));
            pxgArenaStTransform(hBase + 60u, pxgArenaLdTransform(jBase + 48u));
        }
        else
        {
            const bool isPtLock = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u) && (nbR == 3u);
            pxgArenaSetU(hBase + 12u, isPtLock ? 7u : 0u);
            pxgArenaSetU(hBase + 24u, isPtLock ? 1u : 0u);
        }
    }

    PxgVec3 lin = pxgVec3Zero();
    PxgVec3 ang = pxgVec3Zero();
    for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
    {
        if (r < nbR)
        {
            if (hasHist)
            {
                pxgArenaSetF(hBase + 120u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
                pxgArenaSetF(hBase + 168u + r * 4u, pxgArenaF(jrBase + 720u + r * 4u));
            }
            const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) == (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
            {
                float force = pxgArenaF(jrBase + 672u + r * 4u);
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float drivePen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                    const float C = avbdGenEvalRowCWgsl(jrBase, w, r, iter.livePoses, iter.bodiesCold, iter.artiCoreDesc, PXG_MAX_U32, false, avbdTransformIdentity());
                    force = clamp(drivePen * C, pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
                }
                const float impulse = -force * dt;
                lin = lin + pxgArenaLdVec3(jrBase + 0u + r * 12u) * impulse;
                ang = ang + pxgArenaLdVec3(jrBase + 144u + r * 12u) * impulse;
            }
        }
        else if (hasHist)
        {
            pxgArenaSetF(hBase + 120u + r * 4u, 0.0f);
            pxgArenaSetF(hBase + 168u + r * 4u, 0.0f);
        }
    }

    if ((w.flags & AVBD_WORK_DISABLED) == 0u)
        ang = ang - pxgCross(pxgArenaLdVec3(jrBase + 1168u), lin);

    const bool broken = (w.flags & AVBD_WORK_DISABLED) == 0u &&
        (((w.linBreakForce < PXG_MAX_F32) && sqrt(pxgDot(lin, lin)) > w.linBreakForce * dt) ||
         ((w.angBreakForce < PXG_MAX_F32) && sqrt(pxgDot(ang, ang)) > w.angBreakForce * dt));

    const uint wbArr = pxgArenaU(solverCoreDesc + 168u);
    const uint wbBase = wbArr + w.wb * 32u;
    pxgArenaStFloat4(wbBase + 0u, float4(lin.x, lin.y, lin.z, asfloat(broken ? 1u : 0u)));
    pxgArenaStFloat4(wbBase + 16u, float4(ang.x, ang.y, ang.z, 0.0f));
}

uint avbdGenColorKeyWgsl(uint b, uint cOffBase, uint jOffBase)
{
    const uint deg = (pxgArenaU(cOffBase + (b + 1u) * 4u) - pxgArenaU(cOffBase + b * 4u)) +
        (pxgArenaU(jOffBase + (b + 1u) * 4u) - pxgArenaU(jOffBase + b * 4u));
    return avbdRigidColorKeyFromDeg(b, deg);
}

bool avbdGenColorGraphAndScatterWgsl(
    AvbdProgramWgsl jobs, AvbdFullIterWgsl iter, uint tid, bool resetExtraFlags)
{
    const uint numSolverBodies = pxgWgUniform(iter.totalBodies);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));

    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        pxgArenaSetU(jobs.genColorCounts + tid * 4u, 0u);
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        pxgArenaSetU(jobs.genColorRoundCounts + tid * 4u, 0u);
    if (numRows == 0u)
    {
        for (uint b = tid; b <= numSolverBodies; b += 128u)
            pxgArenaSetU(iter.bodyOffsets + b * 4u, 0u);
    }
    pxgStorageGroupBarrier();

    uint carryJ = 0u;
    uint carryA = 0u;
    const uint numTiles = (numSolverBodies + 127u) / 128u;
    for (uint tileIdx = 0u; tileIdx < numTiles; ++tileIdx)
    {
        const uint b = tileIdx * 128u + tid;
        const bool dyn = (b < numSolverBodies) && (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint jCnt = dyn ? pxgArenaU(jobs.bodyJointCount + b * 4u) : 0u;
        const uint cCnt = dyn ? pxgArenaU(iter.bodyRowCounts + b * 4u) : 0u;
        const uint act = (jCnt > 0u || cCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            pxgStorageGroupBarrier();
        }
        if (b < numSolverBodies)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            pxgArenaSetU(jobs.genBodyJointOffsets + b * 4u, exclJ);
            pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, exclJ);
            pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, (jCnt > 0u || (b >= iter.numRigidBodies && dyn)) ? 1u : 0u);
            if (act != 0u)
            {
                pxgArenaSetU(jobs.genActiveBodies + exclA * 4u, b);
                pxgArenaSetU(jobs.genBodyColors + b * 4u, 0xFFFFFFFFu);
            }
            else
            {
                pxgArenaSetU(jobs.genBodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        pxgArenaSetU(jobs.genBodyJointOffsets + numSolverBodies * 4u, carryJ);
        pxgArenaSetU(jobs.state + 40u, carryA);
        if (resetExtraFlags)
        {
            pxgArenaSetU(jobs.state + 44u, 0u);
            pxgArenaSetU(jobs.state + 48u, 0u);
            pxgArenaSetU(jobs.state + 52u, 0u);
            pxgArenaSetU(jobs.state + 56u, 0u);
            pxgArenaSetU(jobs.state + 60u, (numRows > 0u) ? 1u : 0u);
        }
        if (carryJ > jobs.maxGenJointRefs)
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
    {
        avbdGenReportRejectWgsl(jobs, iter, tid);
        return false;
    }

    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(jobs.work + jid * 328u);
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_FS_LOOP)) != 0u)
            continue;
        if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
        {
            const uint dst = pxgArenaAtomicAddU(jobs.genBodyJointCursors + w.solver0 * 4u, 1u);
            pxgArenaSetU(jobs.genBodyJointIds + dst * 4u, jid);
        }
        if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
        {
            const uint dst = pxgArenaAtomicAddU(jobs.genBodyJointCursors + w.solver1 * 4u, 1u);
            pxgArenaSetU(jobs.genBodyJointIds + dst * 4u, jid);
        }
    }
    pxgStorageGroupBarrier();

    if (numRows > 0u)
    {
        for (uint b = tid; b < numSolverBodies; b += 128u)
            pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, pxgArenaU(iter.bodiesCold + b * 112u + 104u));
        pxgStorageGroupBarrier();

        for (uint pass = 0u; pass < 64u; ++pass)
        {
            if (tid == 0u)
                pxgArenaSetU(jobs.state + 36u, 0u);
            pxgStorageGroupBarrier();

            for (uint r = tid; r < numRows; r += 128u)
            {
                const uint rBase = iter.rowsPrimal + r * 128u;
                const uint bA = pxgArenaU(rBase + 64u);
                const uint bB = pxgArenaU(rBase + 68u);
                if (bA < numSolverBodies && bB < numSolverBodies &&
                    pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u &&
                    pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u)
                {
                    const uint pA = pxgArenaU(iter.bodiesCold + bA * 112u + 104u);
                    const uint pB = pxgArenaU(iter.bodiesCold + bB * 112u + 104u);
                    if (pA != 0u && pB == 0u)
                    {
                        pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bB * 4u, 1u);
                        pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
                    }
                    else if (pB != 0u && pA == 0u)
                    {
                        pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bA * 4u, 1u);
                        pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (pxgWgUniformB(pxgArenaU(jobs.state + 36u) == 0u))
                break;
            for (uint b = tid; b < numSolverBodies; b += 128u)
                pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, pxgArenaU(jobs.genBodyJointCursors + b * 4u));
            pxgStorageGroupBarrier();
        }

        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rBase = iter.rowsPrimal + r * 128u;
            const uint bA = pxgArenaU(rBase + 64u);
            const uint bB = pxgArenaU(rBase + 68u);
            const bool coupledA = (bA < numSolverBodies) && (pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u) && (pxgArenaU(iter.bodiesCold + bA * 112u + 104u) != 0u);
            const bool coupledB = (bB < numSolverBodies) && (pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u) && (pxgArenaU(iter.bodiesCold + bB * 112u + 104u) != 0u);
            if (coupledA || coupledB)
                pxgArenaSetU(rBase + 72u, pxgArenaU(rBase + 72u) | AVBD_GPU_ROW_COUPLED_JOINT);
        }
        pxgStorageGroupBarrier();
    }

    const uint numActive = pxgWgUniform(pxgArenaU(jobs.state + 40u));
    if (numActive > 0u)
    {
        uint localCommitted0 = 0u;
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
            pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, 0u);
            const uint pB = avbdGenColorKeyWgsl(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
            bool conflict = false;

            const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
            const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
            for (uint s = cBegin; s < cEnd && !conflict; ++s)
            {
                const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                const uint bA = pxgArenaU(rBase + 64u);
                const uint bB = pxgArenaU(rBase + 68u);
                const uint other = (bA == b) ? bB : bA;
                if (other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                    continue;
                const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                if (pO > pB || (pO == pB && other > b))
                    conflict = true;
            }
            const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
            const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
            for (uint s = jBegin; s < jEnd && !conflict; ++s)
            {
                const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                const uint s0 = pxgArenaU(wBase + 0u);
                const uint s1 = pxgArenaU(wBase + 4u);
                const uint other = (s0 == b) ? s1 : s0;
                if (other == 0u || other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                    continue;
                const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                if (pO > pB || (pO == pB && other > b))
                    conflict = true;
            }
            if (!conflict)
            {
                pxgArenaSetU(jobs.genBodyColors + b * 4u, 0u);
                ++localCommitted0;
            }
        }
        gAvbdEmbedShJ[tid] = localCommitted0;
        pxgStorageGroupBarrier();
        for (uint s = 64u; s > 0u; s >>= 1u)
        {
            if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
            pxgStorageGroupBarrier();
        }
        uint coloredSoFar = pxgWgUniform(gAvbdEmbedShJ[0]);
        if (tid == 0u)
        {
            pxgArenaSetU(jobs.genColorRoundCounts + 0u, coloredSoFar);
            pxgArenaSetU(jobs.genColorCounts + 0u, coloredSoFar);
        }
        pxgStorageGroupBarrier();

        if (coloredSoFar < numActive)
        {
            for (uint r = 1u; r < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++r)
            {
                const uint roundTag = (r + 1u) << 8u;
                for (uint k = tid; k < numActive; k += 128u)
                {
                    const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
                    if (pxgArenaU(jobs.genBodyColors + b * 4u) != 0xFFFFFFFFu)
                        continue;
                    uint usedMask = 0u;
                    const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
                    const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                    for (uint s = cBegin; s < cEnd; ++s)
                    {
                        const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                        const uint bA = pxgArenaU(rBase + 64u);
                        const uint bB = pxgArenaU(rBase + 68u);
                        const uint other = (bA == b) ? bB : bA;
                        if (other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                            continue;
                        const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
                        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                    }
                    const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
                    const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
                    for (uint s = jBegin; s < jEnd; ++s)
                    {
                        const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                        const uint s0 = pxgArenaU(wBase + 0u);
                        const uint s1 = pxgArenaU(wBase + 4u);
                        const uint other = (s0 == b) ? s1 : s0;
                        if (other == 0u || other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                            continue;
                        const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
                        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                    }
                    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                    pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, roundTag | freeCol);
                }
                pxgStorageGroupBarrier();

                uint localCommitted = 0u;
                for (uint k = tid; k < numActive; k += 128u)
                {
                    const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
                    if (pxgArenaU(jobs.genBodyColors + b * 4u) != 0xFFFFFFFFu)
                        continue;
                    const uint myTag = pxgArenaU(jobs.genBodyJointCursors + b * 4u);
                    const uint pB = avbdGenColorKeyWgsl(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    bool conflict = false;

                    const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
                    const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                    for (uint s = cBegin; s < cEnd && !conflict; ++s)
                    {
                        const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                        const uint bA = pxgArenaU(rBase + 64u);
                        const uint bB = pxgArenaU(rBase + 68u);
                        const uint other = (bA == b) ? bB : bA;
                        if (other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                            continue;
                        if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                        {
                            const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                            if (pO > pB || (pO == pB && other > b)) conflict = true;
                        }
                    }
                    const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
                    const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
                    for (uint s = jBegin; s < jEnd && !conflict; ++s)
                    {
                        const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                        const uint s0 = pxgArenaU(wBase + 0u);
                        const uint s1 = pxgArenaU(wBase + 4u);
                        const uint other = (s0 == b) ? s1 : s0;
                        if (other == 0u || other >= numSolverBodies || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                            continue;
                        if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                        {
                            const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                            if (pO > pB || (pO == pB && other > b)) conflict = true;
                        }
                    }
                    if (!conflict)
                    {
                        const uint freeCol = myTag & 0xFFu;
                        pxgArenaSetU(jobs.genBodyColors + b * 4u, freeCol);
                        if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                            pxgArenaAtomicAddU(jobs.genColorCounts + freeCol * 4u, 1u);
                        ++localCommitted;
                    }
                }
                gAvbdEmbedShJ[tid] = localCommitted;
                pxgStorageGroupBarrier();
                for (uint s = 64u; s > 0u; s >>= 1u)
                {
                    if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                    pxgStorageGroupBarrier();
                }
                const uint rAdded = pxgWgUniform(gAvbdEmbedShJ[0]);
                if (tid == 0u)
                    pxgArenaSetU(jobs.genColorRoundCounts + r * 4u, rAdded);
                coloredSoFar += rAdded;
                pxgStorageGroupBarrier();
                if (coloredSoFar >= numActive)
                    break;
            }
        }

        if (tid == 0u)
        {
            uint nAct = 0u;
            for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
            {
                pxgArenaSetU(jobs.genColorCursors + c * 4u, 0u);
                if (pxgArenaU(jobs.genColorCounts + c * 4u) > 0u)
                    gAvbdEmbedShJ[nAct++] = c;
            }
            for (uint i = 1u; i < nAct; ++i)
            {
                const uint key = gAvbdEmbedShJ[i];
                const uint keyCnt = pxgArenaU(jobs.genColorCounts + key * 4u);
                uint j = i;
                while (j > 0u && pxgArenaU(jobs.genColorCounts + gAvbdEmbedShJ[j - 1u] * 4u) < keyCnt)
                {
                    gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
                    --j;
                }
                gAvbdEmbedShJ[j] = key;
            }
            uint off = 0u;
            for (uint idx = 0u; idx < nAct; ++idx)
            {
                const uint origC = gAvbdEmbedShJ[idx];
                const uint cnt = pxgArenaU(jobs.genColorCounts + origC * 4u);
                pxgArenaSetU(jobs.genColorOffsets + idx * 4u, off);
                pxgArenaSetU(jobs.genColorCursors + origC * 4u, off);
                off += cnt;
            }
            pxgArenaSetU(jobs.genColorOffsets + nAct * 4u, off);
            pxgArenaSetU(jobs.state + 44u, nAct);
            pxgArenaSetU(jobs.state + 48u, 0u);
        }
        pxgStorageGroupBarrier();

        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
            const uint col = pxgArenaU(jobs.genBodyColors + b * 4u);
            if (col < AVBD_EMBED_MAX_GEN_COLORS)
            {
                const uint dst = pxgArenaAtomicAddU(jobs.genColorCursors + col * 4u, 1u);
                pxgArenaSetU(jobs.genColorBodies + dst * 4u, b);
            }
            else
            {
                const uint dst = pxgArenaAtomicAddU(jobs.state + 48u, 1u);
                pxgArenaSetU(jobs.genOverflowBodies + dst * 4u, b);
            }
        }
        pxgStorageGroupBarrier();
    }
    return true;
}

// ===========================================================================
// Mode A helpers (WGSL)
// ===========================================================================

bool avbdSweepDisjointPairWgsl(
    AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint id, uint it, uint N, float dt, float invDt)
{
    const uint wBase = p.work + id * 328u;
    const AvbdWorkMetaWgsl wm = avbdLdWorkMetaWgsl(wBase);
    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const PxgD6JointDataWgsl j = pxgArenaLdD6JointDataWgsl(pre.rigidJointData + wm.slot * 448u);
    const uint hBase = p.history + wm.slot * 216u;
    const float invH2 = invDt * invDt;

    bool warm = (it == 0u) && (pxgArenaU(hBase + 12u) == j.locked) && (pxgArenaU(hBase + 8u) == p.revision) && (pxgArenaU(hBase + 16u) == wm.wb);
    AvbdModeAEndpoint body[2];
    PxgTransform anchor[2];
    anchor[0] = j.c2b0; anchor[1] = j.c2b1;
    PxgVec3 startPos[2];
    PxgVec3 startVel[2];
    for (uint b = 0u; b < 2u; ++b)
    {
        const uint sb = (b == 0u) ? wm.solver0 : wm.solver1;
        const uint bcBase = iter.bodiesCold + sb * 112u;
        const AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(iter.bodiesPrimal + sb * 64u);
        const PxgTransform sp = pxgArenaLdTransform(bcBase + 0u);
        const PxgVec3 sv = pxgArenaLdVec3(bcBase + 28u);
        const float im = pxgArenaF(bcBase + 40u);
        const PxgVec3 aw = pxgArenaLdVec3(bcBase + 44u);
        const PxgVec3 ii = pxgArenaLdVec3(bcBase + 60u);
        const uint ni = pxgArenaU(bcBase + 92u);
        const float minI = min(ii.x, min(ii.y, ii.z));
        if (!(im > 0.0f) || !avbdIsFiniteF(im) || !avbdIsFiniteV3(ii) || minI <= 0.0f ||
            !avbdTransformIsValid(sp) || !avbdIsFiniteV3(sv) || !avbdIsFiniteV3(aw) || !avbdTransformIsValid(anchor[b]))
            return false;
        const uint haOff = (b == 0u) ? 32u : 60u;
        warm = warm && (pxgArenaU(hBase + b * 4u) == ni) &&
            avbdVec3Eq(anchor[b].p, pxgArenaLdVec3(hBase + haOff + 16u)) &&
            avbdQuatEq(anchor[b].q, pxgArenaLdQuat(hBase + haOff + 0u));
        startPos[b] = sp.p; startVel[b] = sv;
        body[b].invMass = im; body[b].invInertia = ii;
        body[b].qStart = sp.q; body[b].qHat = bp.rotationTarget;
        body[b].massInvH2 = bp.massInvH2;
        body[b].i00 = bp.i00; body[b].i11 = bp.i11; body[b].i22 = bp.i22;
        body[b].i01 = bp.i01; body[b].i02 = bp.i02; body[b].i12 = bp.i12;
    }

    const PxgVec3 distance = startPos[0] - startPos[1];
    const PxgVec3 originStart = (startVel[0] + startVel[1]) * (-0.5f * dt);
    const PxgVec3 halfTravel = (startVel[0] - startVel[1]) * (0.5f * dt);

    const uint partBase = wBase + 48u;
    float hLam[6];
    float hRho[6];
    if (it == 0u)
    {
        for (uint i = 0u; i < 6u; ++i)
        {
            if (i < N)
            {
                hLam[i] = warm ? avbdGenWarmLambda(pxgArenaF(hBase + 120u + i * 4u)) : 0.0f;
                hRho[i] = (N == 3u) ? AVBD_POINT_LOCK_PENALTY_VAL : (warm ? avbdGenWarmRho(pxgArenaF(hBase + 168u + i * 4u)) : AVBD_JOINT_RHO_INIT);
            }
            else { hLam[i] = 0.0f; hRho[i] = 0.0f; }
        }
        body[0].p = halfTravel; body[1].p = -halfTravel;
        body[0].q = body[0].qHat; body[1].q = body[1].qHat;
    }
    else
    {
        for (uint i = 0u; i < 6u; ++i)
        {
            hLam[i] = pxgArenaF(partBase + 56u + i * 4u);
            hRho[i] = pxgArenaF(partBase + 80u + i * 4u);
        }
        body[0].p = pxgArenaLdVec3(partBase + 0u);
        body[1].p = pxgArenaLdVec3(partBase + 12u);
        body[0].q = pxgArenaLdQuat(partBase + 24u);
        body[1].q = pxgArenaLdQuat(partBase + 40u);
    }
    body[0].pStart = originStart; body[0].pHat = halfTravel;
    body[1].pStart = originStart; body[1].pHat = -halfTravel;

    AvbdModeARows rows;
    PxgVec3 wForce, wTorque;
    if (!avbdModeABuildGeometry(N, false, anchor[0], anchor[1], distance, body[0], body[1], hLam, hRho, rows, wForce, wTorque, dt, invH2))
        return false;

    float delta[12];
    float grad[12];
    if (!avbdModeASolveProposal(N, body[0], body[1], distance, rows, delta, grad))
        return false;

    PxgVec3 accP0, accP1;
    PxgQuat accQ0, accQ1;
    if (!avbdModeAAdmitStep(N, body[0], body[1], anchor[0], anchor[1], rows, delta, grad, accP0, accQ0, accP1, accQ1))
        return false;

    body[0].p = accP0; body[0].q = accQ0;
    body[1].p = accP1; body[1].q = accQ1;

    if (!avbdModeABuildGeometry(N, true, anchor[0], anchor[1], distance, body[0], body[1], hLam, hRho, rows, wForce, wTorque, dt, invH2))
        return false;

    if (it + 1u < AVBD_GPU_ITERATIONS)
    {
        pxgArenaStVec3(partBase + 0u, body[0].p);
        pxgArenaStVec3(partBase + 12u, body[1].p);
        pxgArenaStQuat(partBase + 24u, body[0].q);
        pxgArenaStQuat(partBase + 40u, body[1].q);
        for (uint i = 0u; i < 6u; ++i)
        {
            pxgArenaSetF(partBase + 56u + i * 4u, (i < N) ? hLam[i] : 0.0f);
            pxgArenaSetF(partBase + 80u + i * 4u, (i < N) ? hRho[i] : 0.0f);
        }
        return true;
    }

    if (!avbdIsFiniteV3(wForce) || !avbdIsFiniteV3(wTorque))
        return false;
    const uint nextBase = wBase + 152u;
    for (uint b = 0u; b < 2u; ++b)
    {
        PxgVec3 v, omg;
        avbdPairPoseVelocity(body[b].p, body[b].pStart, body[b].q, body[b].qStart, invDt, v, omg);
        const PxgVec3 outP = startPos[b] + (body[b].p - body[b].pStart);
        if (!avbdIsFiniteV3(outP) || !avbdQuatIsValid(body[b].q) || !avbdIsFiniteV3(v) || !avbdIsFiniteV3(omg))
            return false;
        const uint eb = nextBase + b * 52u;
        pxgArenaStVec3(eb + 0u, outP);
        pxgArenaStQuat(eb + 12u, body[b].q);
        pxgArenaStVec3(eb + 28u, v);
        pxgArenaStVec3(eb + 40u, omg);
    }
    for (uint i = 0u; i < 6u; ++i)
    {
        pxgArenaSetF(nextBase + 104u + i * 4u, (i < N) ? hLam[i] : 0.0f);
        pxgArenaSetF(nextBase + 128u + i * 4u, (i < N) ? hRho[i] : 0.0f);
    }
    pxgArenaStVec3(wBase + 304u, wForce);
    pxgArenaStVec3(wBase + 316u, wTorque);
    return true;
}

void avbdCommitDisjointPairWgsl(
    AvbdProgramWgsl p, uint solverCoreDesc, AvbdFullIterWgsl iter, uint id, float dt)
{
    const uint wBase = p.work + id * 328u;
    const AvbdWorkMetaWgsl wm = avbdLdWorkMetaWgsl(wBase);
    if ((wm.flags & AVBD_WORK_HYBRID_SKIP) != 0u)
        return;
    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const PxgD6JointDataWgsl j = pxgArenaLdD6JointDataWgsl(pre.rigidJointData + wm.slot * 448u);
    const uint hBase = p.history + wm.slot * 216u;
    pxgArenaSetU(hBase + 12u, j.locked);
    pxgArenaSetU(hBase + 8u, p.revision);
    pxgArenaSetU(hBase + 16u, wm.wb);

    const uint nextBase = wBase + 152u;
    for (uint e = 0u; e < 2u; ++e)
    {
        const uint b = (e == 0u) ? wm.solver0 : wm.solver1;
        const uint eb = nextBase + e * 52u;
        const uint lpBase = iter.livePoses + b * 32u;
        pxgArenaStVec3(lpBase + 0u, pxgArenaLdVec3(eb + 0u));
        pxgArenaStQuat(lpBase + 16u, pxgArenaLdQuat(eb + 12u));
        const uint vBase = iter.velocities + b * 24u;
        pxgArenaStVec3(vBase + 0u, pxgArenaLdVec3(eb + 28u));
        pxgArenaStVec3(vBase + 12u, pxgArenaLdVec3(eb + 40u));
        pxgArenaSetU(hBase + e * 4u, pxgArenaU(iter.bodiesCold + b * 112u + 92u));
        pxgArenaStTransform(hBase + ((e == 0u) ? 32u : 60u), (e == 0u) ? j.c2b0 : j.c2b1);
    }
    for (uint k = 0u; k < 6u; ++k)
    {
        pxgArenaSetF(hBase + 120u + k * 4u, pxgArenaF(nextBase + 104u + k * 4u));
        pxgArenaSetF(hBase + 168u + k * 4u, pxgArenaF(nextBase + 128u + k * 4u));
    }
    const uint wbArr = pxgArenaU(solverCoreDesc + 168u);
    const uint wbBase = wbArr + wm.wb * 32u;
    const PxgVec3 v = pxgArenaLdVec3(wBase + 304u) * dt;
    const PxgVec3 a = pxgArenaLdVec3(wBase + 316u) * dt;
    pxgArenaStFloat4(wbBase + 0u, float4(v.x, v.y, v.z, 0.0f));
    pxgArenaStFloat4(wbBase + 16u, float4(a.x, a.y, a.z, 0.0f));
}

void avbdResolveAnyEndpointWgsl(
    AvbdProgramWgsl p, AvbdFullIterWgsl iter, uint solverBodyIndices,
    PxgNodeIndexWgsl node, uint e, uint numSolverBodies,
    out uint bOut, out bool dynOut, inout uint wFlags, inout uint faultOut)
{
    bOut = 0u; dynOut = false;
    if (avbdNodeIsStaticWgsl(node))
    {
        wFlags |= (e != 0u) ? AVBD_WORK_STATIC_B : AVBD_WORK_STATIC_A;
        return;
    }
    const uint nid = avbdNodeIdWgsl(node);
    if (avbdNodeIsArtiWgsl(node))
    {
        if (nid >= p.nodes || iter.artiCoreDesc == 0u)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
        const uint artiRemapId = pxgArenaU(bodySimArr + nid * 224u + 176u);
        if (artiRemapId >= iter.totalArticulationCapacity)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
        if (base == 0xFFFFFFFFu)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        const uint b = base + avbdNodeArtiLinkIdWgsl(node);
        if (b >= numSolverBodies)
        {
            faultOut = AVBD_FAULT_ENDPOINT;
            return;
        }
        bOut = b;
        dynOut = (pxgArenaU(iter.bodiesCold + b * 112u + 96u) != 0u);
        if (!dynOut) wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
        return;
    }
    if (nid >= p.nodes)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    const uint b = pxgArenaU(solverBodyIndices + nid * 4u);
    if (b == 0u || b >= iter.numRigidBodies)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    const uint bcBase = iter.bodiesCold + b * 112u;
    if (pxgArenaU(bcBase + 92u) != nid)
    {
        faultOut = AVBD_FAULT_ENDPOINT;
        return;
    }
    bOut = b;
    dynOut = (pxgArenaU(bcBase + 96u) != 0u);
    if (!dynOut) wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
}

// ===========================================================================
// WGSL Entry Points (6 kernels)
// ===========================================================================

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numSolverBodies = pxgWgUniform(iter.totalBodies);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = gtid.x;

    if (tid == 0u)
    {
        for (uint k = 0u; k < 18u; ++k)
            pxgArenaSetU(p.state + k * 4u, (k == 13u) ? 1u : 0u);
        const uint expectedRigid = pxgArenaU(p.pre + 44u) + pxgArenaU(p.pre + 52u);
        const uint expectedArtiExt = pxgArenaU(p.pre + 60u) + pxgArenaU(p.pre + 68u) + pxgArenaU(p.pre + 76u);
        const bool badDt = !(dt > 0.0f) || !avbdIsFiniteF(dt) || !avbdIsFiniteF(invDt) || !avbdIsFiniteF(invDt * invDt);
        const bool badCount = (p.rigidJointCount != expectedRigid) ||
            (p.artiExtJointCount != expectedArtiExt) ||
            (p.count != p.rigidJointCount + p.artiExtJointCount + p.artiIntJointCount) ||
            ((p.dense != 0u) && (p.staticCount != 0u || p.artiExtJointCount != 0u || p.artiIntJointCount != 0u || p.count != pxgArenaU(p.pre + 28u)));
        if (p.unsupported != 0u || badDt || badCount)
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        if (iter.nbActiveArticulations > 0u)
            pxgArenaSetU(p.state + 12u, 1u);
    }
    if (pxgWgUniformB(p.count > 0u || iter.nbActiveArticulations > 0u))
    {
        for (uint b = tid; b < numSolverBodies; b += 128u)
        {
            pxgArenaSetU(p.bodyJointCount + b * 4u, 0u);
            pxgArenaSetU(p.bodyGroupId + b * 4u, PXG_MAX_U32);
        }
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB((pxgArenaU(iter.counters + 60u) & ~1u) != 0u))
    {
        avbdGenReportRejectWgsl(p, iter, tid);
        return;
    }
    if (pxgWgUniformB(p.count == 0u))
    {
        if (iter.nbActiveArticulations > 0u && tid == 0u)
            pxgArenaSetU(p.state + 0u, AVBD_JOINT_MODE_GENERAL_COLORED);
        return;
    }

    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const uint artiExtEnd = p.rigidJointCount + p.artiExtJointCount;

    for (uint id = tid; id < p.count; id += 128u)
    {
        uint fault = 0u;
        const uint wBase = p.work + id * 328u;
        if (id >= artiExtEnd)
        {
            const uint localIntId = id - artiExtEnd;
            const uint packed = pxgArenaU(p.artiJointOwner + localIntId * 4u);
            const uint activeArtiIdx = packed >> 16u;
            const uint linkId = packed & 0xFFFFu;
            if (iter.artiCoreDesc == 0u || activeArtiIdx >= iter.nbActiveArticulations)
            {
                fault = AVBD_FAULT_ENDPOINT;
            }
            else
            {
                const uint islandNodes = pxgArenaU(iter.artiCoreDesc + 16u);
                const uint artiOff = pxgArenaU(iter.artiCoreDesc + 40u);
                const uint nodeIndex = avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(islandNodes + (activeArtiIdx + artiOff) * 8u));
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + nodeIndex * 224u + 176u);
                const uint artiBase = pxgArenaU(iter.artiCoreDesc + 32u) + artiRemapId * 496u;
                const uint numLinks = pxgArenaLdU16(artiBase + 16u);
                const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
                if (linkId == 0u || linkId >= numLinks || base == 0xFFFFFFFFu)
                {
                    fault = AVBD_FAULT_ENDPOINT;
                }
                else
                {
                    const uint parentLinkId = pxgArenaU(pxgArenaU(artiBase + 200u) + linkId * 4u);
                    const uint bA = base + parentLinkId;
                    const uint bB = base + linkId;
                    if (parentLinkId >= numLinks || bA >= numSolverBodies || bB >= numSolverBodies || bA == bB)
                    {
                        fault = AVBD_FAULT_ENDPOINT;
                    }
                    else
                    {
                        const bool dynA = (pxgArenaU(iter.bodiesCold + bA * 112u + 96u) != 0u);
                        const bool dynB = (pxgArenaU(iter.bodiesCold + bB * 112u + 96u) != 0u);
                        uint wFlags = AVBD_WORK_ARTIC_INTERNAL;
                        if (!dynA) wFlags |= AVBD_WORK_KIN_A;
                        if (!dynB) wFlags |= AVBD_WORK_KIN_B;
                        if (!dynA && !dynB) wFlags |= AVBD_WORK_DISABLED;
                        AvbdWorkMetaWgsl wm;
                        wm.solver0 = bA; wm.solver1 = bB; wm.slot = artiRemapId; wm.wb = linkId; wm.locked = 0u; wm.flags = wFlags;
                        wm.linBreakForce = PXG_MAX_F32; wm.angBreakForce = PXG_MAX_F32;
                        wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                        avbdStWorkMetaWgsl(wBase, wm);
                        pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                        if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                        {
                            if (dynA) { pxgArenaAtomicAddU(p.bodyJointCount + bA * 4u, 1u); pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bA * 112u + 104u, 0u, id + 1u); }
                            if (dynB) { pxgArenaAtomicAddU(p.bodyJointCount + bB * 4u, 1u); pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bB * 112u + 104u, 0u, id + 1u); }
                        }
                    }
                }
            }
            if (fault != 0u) pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | fault);
            continue;
        }

        const bool isArtiExt = (id >= p.rigidJointCount);
        const uint uid = isArtiExt
            ? pxgArenaU(pre.mArtiConstraintUniqueIndices + (id - p.rigidJointCount) * 4u)
            : ((p.dense != 0u) ? id : pxgArenaU(pre.mConstraintUniqueIndices + id * 4u));
        if ((isArtiExt || p.dense == 0u) && uid >= p.edges)
            fault = AVBD_FAULT_EDGE;
        const uint slot = (fault != 0u) ? 0u : ((isArtiExt || p.dense == 0u) ? pxgArenaU(pre.mNpOutputIndices + uid * 4u) : id);
        const uint nbD6 = isArtiExt ? pre.nbD6ArtiJoints : pre.nbD6RigidJoints;
        const uint totalSlots = isArtiExt ? p.totalArtiJoints : p.totalRigidJoints;
        const bool isCpuPrepped = (fault == 0u) && (slot >= nbD6);
        if (fault == 0u && (slot >= totalSlots || (isCpuPrepped && !isArtiExt && p.dense != 0u)))
            fault = AVBD_FAULT_DATA;

        if (fault == 0u)
        {
            if (isCpuPrepped)
            {
                const uint wb = pxgArenaU(pre.mContactConstantData + uid * 8u + 4u);
                if (wb >= p.writebacks)
                {
                    fault = AVBD_FAULT_WRITEBACK;
                }
                else
                {
                    const uint cdBase = (isArtiExt ? pre.artiConstraintData : pre.constraintData) + slot * 64u;
                    const uint4 rowMeta = pxgArenaLdUint4(cdBase + 48u);
                    if (rowMeta.x == 0u)
                    {
                        AvbdWorkMetaWgsl wm;
                        wm.solver0 = 0u; wm.solver1 = 0u; wm.slot = slot; wm.wb = wb; wm.locked = 0u;
                        wm.flags = AVBD_WORK_CPU_PREPPED | AVBD_WORK_DISABLED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                        wm.linBreakForce = PXG_MAX_F32; wm.angBreakForce = PXG_MAX_F32;
                        wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                        avbdStWorkMetaWgsl(wBase, wm);
                        pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                    }
                    else
                    {
                        const float4 s = pxgArenaLdFloat4(cdBase + 0u);
                        if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                            s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                        {
                            fault = AVBD_FAULT_SCOPE;
                        }
                        else
                        {
                            const uint cFlags = rowMeta.y;
                            const float linBF = pxgArenaF(cdBase + 28u);
                            const float angBF = pxgArenaF(cdBase + 44u);
                            uint wFlags = AVBD_WORK_CPU_PREPPED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                            if ((cFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                            if (linBF != PXG_MAX_F32 || angBF != PXG_MAX_F32) wFlags |= AVBD_WORK_HAS_BREAK;
                            if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                            const uint ndBase = pre.mPartitionNodeData + uid * 24u;
                            uint bEnd0 = 0u, bEnd1 = 0u;
                            bool d0 = false, d1 = false;
                            avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(ndBase + 0u), 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                            if (fault == 0u)
                                avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(ndBase + 8u), 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                            if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                                fault = AVBD_FAULT_ENDPOINT;
                            if (fault == 0u && !d0 && !d1)
                                wFlags |= AVBD_WORK_DISABLED;
                            if (fault == 0u)
                            {
                                if (!isArtiExt && (wFlags & AVBD_WORK_DISABLED) == 0u && rowMeta.x == 3u)
                                {
                                    const PxgTransform stA = (wFlags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bEnd0 * 112u);
                                    const PxgTransform stB = (wFlags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bEnd1 * 112u);
                                    PxgVec3 dummyRA = pxgVec3Zero();
                                    if (avbdDetectCpuPreppedPointLockWgsl(cdBase, pre.constraintRows, stA, stB, wFlags, dummyRA))
                                        wFlags |= AVBD_WORK_POINT_LOCK;
                                }
                                AvbdWorkMetaWgsl wm;
                                wm.solver0 = bEnd0; wm.solver1 = bEnd1; wm.slot = slot; wm.wb = wb; wm.locked = 0u; wm.flags = wFlags;
                                wm.linBreakForce = linBF; wm.angBreakForce = angBF; wm.invMassScale = s;
                                avbdStWorkMetaWgsl(wBase, wm);
                                pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                                if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                                {
                                    if ((wFlags & AVBD_WORK_POINT_LOCK) == 0u)
                                        pxgArenaAtomicExchangeU(p.state + 52u, 0u);
                                    if (d0)
                                    {
                                        pxgArenaAtomicAddU(p.bodyJointCount + bEnd0 * 4u, 1u);
                                        if (pxgArenaU(iter.bodyRowCounts + bEnd0 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                        pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd0 * 112u + 104u, 0u, id + 1u);
                                    }
                                    if (d1)
                                    {
                                        pxgArenaAtomicAddU(p.bodyJointCount + bEnd1 * 4u, 1u);
                                        if (pxgArenaU(iter.bodyRowCounts + bEnd1 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                        pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd1 * 112u + 104u, 0u, id + 1u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            else
            {
                const uint cpBase = (isArtiExt ? pre.artiConstraintPrePrep : pre.rigidConstraintPrePrep) + slot * 32u;
                const uint wb = pxgArenaU(cpBase + 28u);
                if ((isArtiExt || p.dense == 0u) && wb != pxgArenaU(pre.mContactConstantData + uid * 8u + 4u))
                    fault = AVBD_FAULT_MISMATCH;
                else if (wb >= p.writebacks)
                    fault = AVBD_FAULT_WRITEBACK;
                else
                {
                    const uint jBase = (isArtiExt ? pre.artiJointData : pre.rigidJointData) + slot * 448u;
                    const float4 s = pxgArenaLdFloat4(jBase + 0u);
                    if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                        s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                    {
                        fault = AVBD_FAULT_SCOPE;
                    }
                    else
                    {
                        const uint locked = pxgArenaU(jBase + 424u);
                        const uint limited = pxgArenaU(jBase + 428u);
                        const uint driving = pxgArenaU(jBase + 432u);
                        const uint cpFlags = pxgArenaU(cpBase + 16u);
                        const float linBF = pxgArenaF(cpBase + 20u);
                        const float angBF = pxgArenaF(cpBase + 24u);
                        uint wFlags = isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u;
                        if ((cpFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                        if ((cpFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                        if ((cpFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                        const bool hasBreak = (linBF != PXG_MAX_F32 || angBF != PXG_MAX_F32);
                        const bool hasMassScale = (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f);
                        if (hasBreak) wFlags |= AVBD_WORK_HAS_BREAK;
                        if (hasMassScale) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                        uint bEnd0 = 0u, bEnd1 = 0u;
                        bool d0 = false, d1 = false;
                        avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(cpBase + 0u), 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                        if (fault == 0u)
                            avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(cpBase + 8u), 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                        if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                            fault = AVBD_FAULT_ENDPOINT;
                        if (fault == 0u && !d0 && !d1)
                            wFlags |= AVBD_WORK_DISABLED;

                        if (fault == 0u)
                        {
                            const bool disabled = (wFlags & AVBD_WORK_DISABLED) != 0u;
                            const bool hasStaticOrKin = (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B | AVBD_WORK_KIN_A | AVBD_WORK_KIN_B)) != 0u;
                            const bool modeABLock = (locked == 7u || locked == 63u);
                            const bool needsGeneral = isArtiExt || disabled || hasStaticOrKin || !modeABLock ||
                                limited != 0u || driving != 0u || hasMassScale || hasBreak;
                            if (!needsGeneral && p.dense == 0u &&
                                pxgArenaU(pre.constraintData + slot * 64u + 48u) != ((locked == 7u) ? 3u : 6u))
                            {
                                fault = AVBD_FAULT_PREPARATION;
                            }
                            else
                            {
                                if (!isArtiExt && locked == 7u && limited == 0u && driving == 0u && !disabled)
                                    wFlags |= AVBD_WORK_POINT_LOCK;
                                else if (!disabled)
                                    pxgArenaAtomicExchangeU(p.state + 52u, 0u);
                                const bool isFsLoop = !disabled && isArtiExt && iter.useFeatherstoneCoupling != 0u && locked == 7u &&
                                    limited == 0u && driving == 0u && !hasMassScale &&
                                    bEnd0 >= iter.numRigidBodies && bEnd1 >= iter.numRigidBodies &&
                                    avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(cpBase + 0u)) == avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(cpBase + 8u));
                                if (isFsLoop)
                                    wFlags |= AVBD_WORK_FS_LOOP;
                                AvbdWorkMetaWgsl wm;
                                wm.solver0 = bEnd0; wm.solver1 = bEnd1; wm.slot = slot; wm.wb = wb; wm.locked = locked; wm.flags = wFlags;
                                wm.linBreakForce = linBF; wm.angBreakForce = angBF; wm.invMassScale = s;
                                avbdStWorkMetaWgsl(wBase, wm);
                                if (needsGeneral) pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                                if (isFsLoop)
                                {
                                    const uint a = pxgArenaU(iter.artiLinkOwner + (bEnd0 - iter.numRigidBodies) * 4u) >> 16u;
                                    const uint root = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
                                    const uint prevHead = pxgArenaAtomicExchangeU(p.bodyGroupId + root * 4u, id);
                                    pxgArenaSetU(p.genRows + id * 1240u + 1212u, prevHead);
                                    pxgArenaAtomicAddU(iter.artiProxies + (root - iter.numRigidBodies) * 784u + 764u, 1u);
                                    continue;
                                }
                                if (!disabled)
                                {
                                    if (d0)
                                    {
                                        const uint deg = pxgArenaAtomicAddU(p.bodyJointCount + bEnd0 * 4u, 1u);
                                        if (!isArtiExt && (deg > 0u || pxgArenaU(iter.bodiesCold + bEnd0 * 112u + 72u) != 0u))
                                            pxgArenaAtomicExchangeU(p.state + 8u, 1u);
                                        if (pxgArenaU(iter.bodyRowCounts + bEnd0 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                        pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd0 * 112u + 104u, 0u, id + 1u);
                                    }
                                    if (d1)
                                    {
                                        const uint deg = pxgArenaAtomicAddU(p.bodyJointCount + bEnd1 * 4u, 1u);
                                        if (!isArtiExt && (deg > 0u || pxgArenaU(iter.bodiesCold + bEnd1 * 112u + 72u) != 0u))
                                            pxgArenaAtomicExchangeU(p.state + 8u, 1u);
                                        if (pxgArenaU(iter.bodyRowCounts + bEnd1 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                        pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd1 * 112u + 104u, 0u, id + 1u);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (fault != 0u)
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | fault);
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB((pxgArenaU(iter.counters + 60u) & ~1u) != 0u))
    {
        avbdGenReportRejectWgsl(p, iter, tid);
        return;
    }

    const bool useGeneral = (pxgArenaU(p.state + 12u) != 0u) || (pxgArenaU(p.state + 4u) != 0u) || (pxgArenaU(p.state + 8u) != 0u);
    if (tid == 0u)
        pxgArenaSetU(p.state + 0u, useGeneral ? AVBD_JOINT_MODE_GENERAL_COLORED : AVBD_JOINT_MODE_DISJOINT_PAIRS);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairs(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS))
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
    const uint numColors = pxgWgUniform(pxgArenaU(iter.counters + 12u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(iter.counters + 16u));
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const uint tid = gtid.x;

    for (uint it = 0u; it < AVBD_GPU_ITERATIONS; ++it)
    {
        for (uint k = tid; k < jobs.count; k += 128u)
        {
            const uint N = (pxgArenaU(jobs.work + k * 328u + 16u) == 7u) ? 3u : 6u;
            if (!avbdSweepDisjointPairWgsl(jobs, iter, k, it, N, dt, invDt))
                pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_NUMERICAL);
        }

        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = pxgArenaU(iter.colorOffsets + c * 4u);
            const uint cEnd = pxgArenaU(iter.colorOffsets + (c + 1u) * 4u);
            for (uint k = cBegin + tid; k < cEnd; k += 128u)
            {
                const uint b = pxgArenaU(iter.colorBodies + k * 4u);
                if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) == 0u)
                    avbdSolvePrimalBodyWgsl(b, iter);
            }
            pxgStorageGroupBarrier();
        }
        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                {
                    const uint b = pxgArenaU(iter.overflowBodies + k * 4u);
                    if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) == 0u)
                        avbdSolvePrimalBodyWgsl(b, iter);
                }
            }
            pxgStorageGroupBarrier();
        }
        for (uint r = tid; r < numRows; r += 128u)
            avbdUpdateDualRowWgsl(r, iter, dt);

        pxgStorageGroupBarrier();
        if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        {
            avbdGenReportRejectWgsl(jobs, iter, tid);
            return;
        }
        pxgStorageGroupBarrier();
    }

    for (uint k = tid; k < jobs.count; k += 128u)
        avbdCommitDisjointPairWgsl(jobs, solverCoreDesc, iter, k, dt);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuCoupledJointCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_COUPLED_NETWORK))
        return;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGeneralJointCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED))
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numSolverBodies = pxgWgUniform(iter.totalBodies);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const float invH2 = invDt * invDt;
    const uint tid = gtid.x;

    if (pxgWgUniformB(!avbdGenColorGraphAndScatterWgsl(jobs, iter, tid, false)))
        return;

    const bool hasArti = pxgWgUniformB(jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    if (tid == 0u)
    {
        pxgArenaSetU(jobs.state + 52u, (hasArti || jobs.count <= 128u) ? 0u : 1u);
        pxgArenaSetU(jobs.state + 56u, 0u);
        pxgArenaSetU(jobs.state + 60u, (numRows > 0u) ? 1u : 0u);
    }
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(!hasArti && jobs.count > 128u))
    {
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            const uint wf = pxgArenaU(jobs.work + jid * 328u + 20u);
            if ((wf & AVBD_WORK_DISABLED) == 0u && (wf & AVBD_WORK_POINT_LOCK) == 0u)
                pxgArenaAtomicExchangeU(jobs.state + 52u, 0u);
        }
        pxgStorageGroupBarrier();
    }

    for (uint jid = tid; jid < jobs.count; jid += 128u)
    {
        if (!avbdGenRefreshJointWgsl<true, true>(jobs, iter, jid, dt, invDt))
        {
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
            continue;
        }
        const uint wf = pxgArenaU(jobs.work + jid * 328u + 20u);
        if ((wf & AVBD_WORK_DISABLED) == 0u)
        {
            const uint jrBase = jobs.genRows + jid * 1240u;
            const uint nbR = pxgArenaU(jrBase + 1180u);
            for (uint r = 0u; r < nbR; ++r)
            {
                const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u && (rf & AVBD_GEN_ROW_DRIVE) == 0u)
                {
                    pxgArenaAtomicExchangeU(jobs.state + 56u, 1u);
                    break;
                }
            }
        }
    }
    avbdWgFaultFlush(iter.counters, tid);

    if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
    {
        avbdGenReportRejectWgsl(jobs, iter, tid);
        return;
    }

    const bool allPointLock = pxgWgUniformB(!hasArti && (pxgArenaU(jobs.state + 52u) != 0u));
    const bool hasHardJoint = pxgWgUniformB(pxgArenaU(jobs.state + 56u) != 0u);
    const bool hasContact = pxgWgUniformB(pxgArenaU(jobs.state + 60u) != 0u);
    const bool useCheby = allPointLock && !hasContact;
    const uint reqIters = clamp(iter.maxPositionIterations * 4u, 32u, 128u);
    const uint maxIters = pxgWgUniform(allPointLock ? (hasContact ? 24u : 16u)
        : ((hasArti || (hasHardJoint && hasContact && numRows >= 32u)) ? 128u : ((!hasHardJoint && !hasContact) ? 8u : reqIters)));
    const uint numActive = pxgWgUniform(pxgArenaU(jobs.state + 40u));
    const uint numColors = pxgWgUniform(pxgArenaU(jobs.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(jobs.state + 48u));

    if (useCheby)
    {
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
            const uint lp = iter.livePoses + b * 32u;
            const PxgVec3 pp = pxgArenaLdVec3(lp + 0u);
            const PxgQuat qq = pxgArenaLdQuat(lp + 16u);
            pxgArenaStVec3(jobs.genChebyPrevP + b * 12u, pp);
            pxgArenaStVec3(jobs.genChebyPrevPrevP + b * 12u, pp);
            pxgArenaStQuat(jobs.genChebyPrevQ + b * 16u, qq);
            pxgArenaStQuat(jobs.genChebyPrevPrevQ + b * 16u, qq);
        }
        pxgStorageGroupBarrier();
    }

    float chebyOmega = 1.0f;
    for (uint it = 0u; it < maxIters; ++it)
    {
        if (useCheby)
        {
            for (uint k = tid; k < numActive; k += 128u)
            {
                const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
                pxgArenaStVec3(jobs.genChebyPrevPrevP + b * 12u, pxgArenaLdVec3(jobs.genChebyPrevP + b * 12u));
                pxgArenaStQuat(jobs.genChebyPrevPrevQ + b * 16u, pxgArenaLdQuat(jobs.genChebyPrevQ + b * 16u));
                const uint lp = iter.livePoses + b * 32u;
                pxgArenaStVec3(jobs.genChebyPrevP + b * 12u, pxgArenaLdVec3(lp + 0u));
                pxgArenaStQuat(jobs.genChebyPrevQ + b * 16u, pxgArenaLdQuat(lp + 16u));
            }
            pxgStorageGroupBarrier();
        }

        const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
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
                    if (!avbdGenSolvePrimalBodyWgsl<true>(jobs, iter, bodyId, invH2))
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
            if (!avbdGenRefreshJointWgsl<true, false>(jobs, iter, jid, dt, invDt))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();

        for (uint r = tid; r < numRows; r += 128u)
            avbdUpdateDualRowWgsl(r, iter, dt);
        for (uint jid = tid; jid < jobs.count; jid += 128u)
        {
            if (!avbdGenUpdateJointDualWgsl<true>(jobs, iter, jid, invH2))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        avbdWgFaultFlush(iter.counters, tid);

        if (pxgWgUniformB(pxgArenaU(iter.counters + 60u) != 0u))
        {
            avbdGenReportRejectWgsl(jobs, iter, tid);
            return;
        }

        if (useCheby && it >= 2u && (it + 1u) < maxIters)
        {
            const float rhoSq = AVBD_GEN_CHEBYSHEV_RHO_VAL * AVBD_GEN_CHEBYSHEV_RHO_VAL;
            chebyOmega = (it == 2u) ? (2.0f / (2.0f - rhoSq)) : (1.0f / (1.0f - rhoSq * chebyOmega * 0.25f));
            chebyOmega = clamp(chebyOmega, 1.0f, 2.0f);
            for (uint k = tid; k < numActive; k += 128u)
            {
                const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
                if (pxgArenaU(iter.bodiesCold + b * 112u + 72u) != 0u)
                    continue;
                const uint lp = iter.livePoses + b * 32u;
                const PxgVec3 pPP = pxgArenaLdVec3(jobs.genChebyPrevPrevP + b * 12u);
                const PxgVec3 pNext = pPP + (pxgArenaLdVec3(lp + 0u) - pPP) * chebyOmega;
                const PxgQuat qPP = pxgArenaLdQuat(jobs.genChebyPrevPrevQ + b * 16u);
                PxgQuat qCur = pxgArenaLdQuat(lp + 16u);
                if (qPP.x * qCur.x + qPP.y * qCur.y + qPP.z * qCur.z + qPP.w * qCur.w < 0.0f)
                    qCur = -qCur;
                const PxgQuat qNext = qPP + (qCur - qPP) * chebyOmega;
                const float qMag = sqrt(pxgQuatMagnitudeSquared(qNext));
                if (avbdIsFiniteV3(pNext) && qMag > 1.0e-8f && avbdIsFiniteF(qMag))
                {
                    pxgArenaStVec3(lp + 0u, pNext);
                    pxgArenaStQuat(lp + 16u, qNext * (1.0f / qMag));
                }
            }
            pxgStorageGroupBarrier();
        }
    }

    for (uint b = tid; b < numSolverBodies; b += 128u)
    {
        if (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u && pxgArenaU(iter.bodiesCold + b * 112u + 104u) != 0u)
            avbdGenCommitCoupledBodyVelocityWgsl(iter, b, invDt);
    }
    for (uint jid = tid; jid < jobs.count; jid += 128u)
        avbdGenCommitJointWritebackWgsl(jobs, solverCoreDesc, iter, jid, dt);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPreIntegrateArticulationsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint a = dtid.x;
    if (a >= iter.nbActiveArticulations)
        return;

    const uint artiDesc = iter.artiCoreDesc;
    if (artiDesc == 0u)
    {
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        return;
    }

    const uint islandNodes = pxgArenaU(artiDesc + 16u);
    const uint artiOff = pxgArenaU(artiDesc + 40u);
    const uint nodeIndex = avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(islandNodes + (a + artiOff) * 8u));
    pxgArenaSetU(pxgArenaU(artiDesc + 24u) + nodeIndex * 4u, a);
    const uint bodySimArr = pxgArenaU(artiDesc + 0u);
    const uint artiRemapId = pxgArenaU(bodySimArr + nodeIndex * 224u + 176u);
    const uint artiBase = pxgArenaU(artiDesc + 32u) + artiRemapId * 496u;
    const uint gpuDirtyFlag = pxgArenaU(artiBase + 8u);
    const uint updateDirty = pxgArenaU(artiBase + 12u);
    const uint numLinks = pxgArenaLdU16(artiBase + 16u);
    const uint numJointDofs = pxgArenaLdU16(artiBase + 18u);
    const uint numSpatialTendons = pxgArenaLdU16(artiBase + 20u);
    const uint numFixedTendons = pxgArenaLdU16(artiBase + 22u);
    const uint numMimicJoints = pxgArenaLdU16(artiBase + 24u);
    const uint artiFlags = pxgArenaLdU8(artiBase + 26u);
    const uint confiDirty = pxgArenaLdU8(artiBase + 27u);
    const uint base = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);

    const uint stateBuf = pxgArenaU(artiBase + 184u);
    if (stateBuf != 0u)
    {
        const uint rawBytes = (28u + 3u * 24u) * numLinks + 12u * numJointDofs;
        const uint alignedBytes = (rawBytes + 15u) & ~15u;
        for (uint byteOff = rawBytes; byteOff < alignedBytes; byteOff += 4u)
            pxgArenaSetU(stateBuf + byteOff, 0u);
    }

    if (numSpatialTendons > 0u || numFixedTendons > 0u || numMimicJoints > 0u ||
        artiRemapId >= iter.totalArticulationCapacity || base + numLinks > iter.totalBodies)
    {
        const uint mAcc = pxgArenaU(artiBase + 64u);
        if (mAcc != 0u)
            for (uint l = 0u; l < numLinks; ++l) { pxgArenaStVec3(mAcc + l * 24u, pxgVec3Zero()); pxgArenaStVec3(mAcc + l * 24u + 12u, pxgVec3Zero()); }
        const uint incF = pxgArenaU(artiBase + 72u);
        if (incF != 0u)
            for (uint l = 0u; l < numLinks; ++l) { pxgArenaStVec3(incF + l * 24u, pxgVec3Zero()); pxgArenaStVec3(incF + l * 24u + 12u, pxgVec3Zero()); }
        const uint jAcc = pxgArenaU(artiBase + 120u);
        if (jAcc != 0u)
            for (uint d = 0u; d < numJointDofs; ++d) pxgArenaSetF(jAcc + d * 4u, 0.0f);
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        return;
    }

    pxgArenaSetU(iter.artiLinkBase + artiRemapId * 4u, base);

    const uint jointsArr = pxgArenaU(artiBase + 40u);
    const uint jdArr = pxgArenaU(artiBase + 48u);
    const uint relQArr = pxgArenaU(artiBase + 264u);
    const uint mmArr = pxgArenaU(artiBase + 208u);
    const uint jOffArr = pxgArenaU(artiBase + 152u);
    for (uint l = 1u; l < numLinks; ++l)
    {
        const uint jPtr = jointsArr + l * 544u;
        const uint jdPtr = jdArr + l * 8u;
        const uint jointOffset = pxgArenaU(jdPtr + 0u);
        const uint nbDof = pxgArenaLdU8(jdPtr + 4u);
        if (pxgArenaLdU8(jPtr + 534u) != 0u)
        {
            const PxgTransform parentPose = pxgArenaLdTransform(jPtr + 0u);
            const PxgTransform childPose = pxgArenaLdTransform(jPtr + 28u);
            const uint jointType = pxgArenaLdU8(jPtr + 535u);
            pxgArenaStQuat(relQArr + l * 16u, avbdQuatNormalized(childPose.q * pxgQuatConjugate(parentPose.q)));
            const uint mmPtr = mmArr + l * 80u;
            for (uint d = 0u; d < nbDof && d < 3u; ++d)
            {
                const uint ind = pxgArenaLdU8(jPtr + 516u + d);
                PxgVec3 cTop, cBot;
                avbdArtiComputeMotionCol(jointType, childPose, ind, cTop, cBot);
                pxgArenaStVec3(mmPtr + d * 24u + 0u, cTop);
                pxgArenaStVec3(mmPtr + d * 24u + 12u, cBot);
            }
            pxgArenaStU8(jPtr + 534u, 0u);
        }
        if (jOffArr != 0u)
            pxgArenaSetU(jOffArr + l * 4u, jointOffset);
    }

    const float dt = iter.dt;
    const PxgVec3 gravity = pxgArenaLdVec3(artiDesc + 52u);
    const bool fixBase = (artiFlags & AVBD_ARTI_FLAG_FIX_BASE) != 0u;
    const uint dirtyUnion = gpuDirtyFlag | updateDirty;
    const bool needVelProp = (confiDirty != 0u) ||
        ((dirtyUnion & (AVBD_ARTI_DIRTY_VELOCITIES | AVBD_ARTI_DIRTY_ROOT_VELOCITIES |
                        AVBD_ARTI_DIRTY_POSITIONS | AVBD_ARTI_DIRTY_ROOT_TRANSFORM)) != 0u);

    const uint linksArr = pxgArenaU(artiBase + 32u);
    const uint mVelArr = pxgArenaU(artiBase + 56u);
    const uint extAArr = pxgArenaU(artiBase + 96u);
    const uint jVelArr = pxgArenaU(artiBase + 112u);
    const uint b2wArr = pxgArenaU(artiBase + 176u);
    const uint parentsArr = pxgArenaU(artiBase + 200u);
    const uint linkPropsArr = pxgArenaU(artiBase + 240u);

    for (uint l = 0u; l < numLinks; ++l)
    {
        const uint b = base + l;
        pxgArenaSetU(iter.bodyRowCounts + b * 4u, 0u);
        pxgArenaSetU(iter.velBodyHasStatic + b * 4u, 0u);

        const PxgTransform startPose = pxgArenaLdTransform(b2wArr + l * 28u);
        const uint linkBase = linksArr + l * 80u;
        const float4 invI_invM = pxgArenaLdFloat4(linkPropsArr + l * 16u);
        const bool isFixedRoot = (l == 0u) && fixBase;
        const float invMass = isFixedRoot ? 0.0f : invI_invM.w;
        const PxgVec3 invInertia = isFixedRoot ? pxgVec3Zero() : pxgVec3(invI_invM.x, invI_invM.y, invI_invM.z);

        PxgVec3 linVel = pxgVec3Zero();
        PxgVec3 angVel = pxgVec3Zero();
        if (!isFixedRoot)
        {
            if (needVelProp)
            {
                if (l == 0u)
                {
                    if ((gpuDirtyFlag & AVBD_ARTI_DIRTY_ROOT_VELOCITIES) != 0u)
                    {
                        angVel = pxgArenaLdVec3(mVelArr + 0u);
                        linVel = pxgArenaLdVec3(mVelArr + 12u);
                    }
                    else
                    {
                        const float4 ivA = pxgArenaLdFloat4(linkBase + 0u);
                        const float4 ivL = pxgArenaLdFloat4(linkBase + 16u);
                        linVel = pxgVec3(ivL.x, ivL.y, ivL.z);
                        angVel = pxgVec3(ivA.x, ivA.y, ivA.z);
                    }
                }
                else
                {
                    const uint pIdx = pxgArenaU(parentsArr + l * 4u);
                    const uint pvBase = iter.velocities + (base + pIdx) * 24u;
                    const PxgVec3 pLin = pxgArenaLdVec3(pvBase + 0u);
                    const PxgVec3 pAng = pxgArenaLdVec3(pvBase + 12u);
                    const PxgVec3 rw = startPose.p - pxgArenaLdTransform(b2wArr + pIdx * 28u).p;
                    PxgVec3 vTop = pAng;
                    PxgVec3 vBot = pLin + pxgCross(-rw, pAng);
                    const uint jdPtr = jdArr + l * 8u;
                    const uint jOff = pxgArenaU(jdPtr + 0u);
                    const uint nbDof = pxgArenaLdU8(jdPtr + 4u);
                    const uint mmPtr = mmArr + l * 80u;
                    for (uint d = 0u; d < nbDof && d < 3u; ++d)
                    {
                        const PxgVec3 colTop = pxgArenaLdVec3(mmPtr + d * 24u + 0u);
                        const PxgVec3 colBot = pxgArenaLdVec3(mmPtr + d * 24u + 12u);
                        const float jv = pxgArenaF(jVelArr + (jOff + d) * 4u);
                        vTop = vTop + pxgQuatRotate(startPose.q, colTop) * jv;
                        vBot = vBot + pxgQuatRotate(startPose.q, colBot) * jv;
                    }
                    angVel = vTop;
                    linVel = vBot;
                }
            }
            else
            {
                angVel = pxgArenaLdVec3(mVelArr + l * 24u + 0u);
                linVel = pxgArenaLdVec3(mVelArr + l * 24u + 12u);
            }
        }

        const uint vBase = iter.velocities + b * 24u;
        pxgArenaStVec3(vBase + 0u, linVel);
        pxgArenaStVec3(vBase + 12u, angVel);

        if (!isFixedRoot && extAArr != 0u)
        {
            linVel = linVel + pxgArenaLdVec3(extAArr + l * 24u + 0u) * dt;
            angVel = angVel + pxgArenaLdVec3(extAArr + l * 24u + 12u) * dt;
        }

        const uint lpBase = iter.livePoses + b * 32u;
        const uint bpBase = iter.bodiesPrimal + b * 64u;
        const uint bcBase = iter.bodiesCold + b * 112u;
        const uint isDyn = (!isFixedRoot && invMass > 0.0f) ? 1u : 0u;
        if (isDyn == 0u)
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
            continue;
        }

        const bool disGrav = (pxgArenaLdU8(linkBase + 76u) != 0u);
        const PxgVec3 grav = disGrav ? pxgVec3Zero() : gravity;
        const AvbdRigidPredOut pred = avbdRigidPredict(startPose.p, startPose.q, linVel, angVel, invInertia, invMass, 1.0f, grav, dt);

        pxgArenaStVec3(lpBase + 0u, pred.target); pxgArenaSetU(lpBase + 12u, 1u); pxgArenaStQuat(lpBase + 16u, pred.rotationTarget);
        AvbdBodyPrimalWgsl bp;
        bp.target = pred.target; bp.massInvH2 = pred.massInvH2; bp.rotationTarget = pred.rotationTarget;
        bp.i00 = pred.inertiaWorldInvH2.column0.x; bp.i11 = pred.inertiaWorldInvH2.column1.y; bp.i22 = pred.inertiaWorldInvH2.column2.z; bp.lockFlags = 0u;
        bp.i01 = pred.inertiaWorldInvH2.column0.y; bp.i02 = pred.inertiaWorldInvH2.column0.z; bp.i12 = pred.inertiaWorldInvH2.column1.z;
        avbdStBodyPrimalWgsl(bpBase, bp);

        pxgArenaStTransform(bcBase + 0u, startPose);
        pxgArenaStVec3(bcBase + 28u, pred.velocity); pxgArenaSetF(bcBase + 40u, invMass);
        pxgArenaStVec3(bcBase + 44u, pred.angularVelocity); pxgArenaSetF(bcBase + 56u, PXG_MAX_F32);
        pxgArenaStVec3(bcBase + 60u, invInertia); pxgArenaSetU(bcBase + 72u, 0u);
        pxgArenaSetF(bcBase + 76u, 1.0f / (1.0f + max(0.0f, pxgArenaF(linkBase + 40u)) * dt));
        pxgArenaSetF(bcBase + 80u, 1.0f / (1.0f + max(0.0f, pxgArenaF(linkBase + 44u)) * dt));
        pxgArenaSetF(bcBase + 84u, pxgArenaF(linkBase + 36u));
        pxgArenaSetF(bcBase + 88u, pxgArenaF(linkBase + 32u));
        pxgArenaSetU(bcBase + 92u, nodeIndex); pxgArenaSetU(bcBase + 96u, 1u);
        pxgArenaSetU(bcBase + 100u, 0u); pxgArenaSetU(bcBase + 104u, 1u); pxgArenaSetU(bcBase + 108u, artiRemapId);
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuIntegrateArticulationsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 dtid : SV_DispatchThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + 60u) & ~1u) != 0u)
        return;

    const uint a = dtid.x;
    if (a >= iter.nbActiveArticulations)
        return;

    const uint artiDesc = iter.artiCoreDesc;
    const uint islandNodes = pxgArenaU(artiDesc + 16u);
    const uint artiOff = pxgArenaU(artiDesc + 40u);
    const uint nodeIndex = avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(islandNodes + (a + artiOff) * 8u));
    const uint bodySimBase = pxgArenaU(artiDesc + 0u) + nodeIndex * 224u;
    const uint artiRemapId = pxgArenaU(bodySimBase + 176u);
    const float sleepThreshold = pxgArenaF(bodySimBase + 104u);
    const uint artiBase = pxgArenaU(artiDesc + 32u) + artiRemapId * 496u;
    const uint numLinks = pxgArenaLdU16(artiBase + 16u);
    const uint base = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;
    const bool sleepDisabled = (pxgArenaLdU8(artiDesc + 69u) != 0u);

    pxgArenaStU8(artiBase + 27u, 0u);
    pxgArenaSetU(artiBase + 8u, 0u);
    pxgArenaSetU(artiBase + 12u, 0u);

    const uint linksArr = pxgArenaU(artiBase + 32u);
    const uint mVelArr = pxgArenaU(artiBase + 56u);
    const uint mAccArr = pxgArenaU(artiBase + 64u);
    const uint incFArr = pxgArenaU(artiBase + 72u);
    const uint extAArr = pxgArenaU(artiBase + 96u);
    const uint b2wArr = pxgArenaU(artiBase + 176u);
    const uint linkWcArr = pxgArenaU(artiBase + 224u);
    const uint linkSleepArr = pxgArenaU(artiBase + 232u);
    const uint linkPropsArr = pxgArenaU(artiBase + 240u);

    float maxWc = 0.0f;
    for (uint l = 0u; l < numLinks; ++l)
    {
        const uint b = base + l;
        const uint lpBase = iter.livePoses + b * 32u;
        const uint bcBase = iter.bodiesCold + b * 112u;
        const uint vBase = iter.velocities + b * 24u;
        PxgTransform finalPose;
        finalPose.p = pxgArenaLdVec3(lpBase + 0u);
        finalPose.q = pxgArenaLdQuat(lpBase + 16u);
        const PxgVec3 velLin = pxgArenaLdVec3(vBase + 0u);
        const PxgVec3 velAng = pxgArenaLdVec3(vBase + 12u);
        const PxgVec3 prevTop = pxgArenaLdVec3(mVelArr + l * 24u + 0u);
        const PxgVec3 prevBot = pxgArenaLdVec3(mVelArr + l * 24u + 12u);

        pxgArenaStTransform(b2wArr + l * 28u, finalPose);
        pxgArenaStVec3(mVelArr + l * 24u + 0u, velAng);
        pxgArenaStVec3(mVelArr + l * 24u + 12u, velLin);
        pxgArenaStVec3(mAccArr + l * 24u + 0u, (velAng - prevTop) * invDt);
        pxgArenaStVec3(mAccArr + l * 24u + 12u, (velLin - prevBot) * invDt);

        const uint linkBase = linksArr + l * 80u;
        pxgArenaStVec3(linkBase + 16u, velLin);
        pxgArenaStVec3(linkBase + 0u, velAng);

        if (extAArr != 0u && pxgArenaLdU8(linkBase + 77u) == 0u)
        {
            pxgArenaStVec3(extAArr + l * 24u + 0u, pxgVec3Zero());
            pxgArenaStVec3(extAArr + l * 24u + 12u, pxgVec3Zero());
        }

        if (!sleepDisabled)
        {
            const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
            const PxgVec3 posLinVel = (finalPose.p - startPose.p) * invDt;
            const PxgVec3 posAngVel = avbdEmbedQuatDeltaApply(startPose.q, finalPose.q) * invDt;
            float lwc = pxgArenaF(linkWcArr + l * 4u);
            float4 sLin = pxgArenaLdFloat4(linkSleepArr + l * 32u + 0u);
            float4 sAng = pxgArenaLdFloat4(linkSleepArr + l * 32u + 16u);
            const float4 invI_invM = pxgArenaLdFloat4(linkPropsArr + l * 16u);
            avbdArtiSleepCheck1T(sLin, sAng, lwc, finalPose, posLinVel, posAngVel, dt, sleepThreshold, invI_invM);
            pxgArenaStFloat4(linkSleepArr + l * 32u + 0u, sLin);
            pxgArenaStFloat4(linkSleepArr + l * 32u + 16u, sAng);
            pxgArenaSetF(linkWcArr + l * 4u, lwc);
            maxWc = max(maxWc, lwc);
        }
    }

    if (incFArr != 0u && numLinks > 0u)
    {
        pxgArenaStVec3(incFArr + 0u, pxgVec3Zero());
        pxgArenaStVec3(incFArr + 12u, pxgVec3Zero());
    }

    const uint jointsArr = pxgArenaU(artiBase + 40u);
    const uint jdArr = pxgArenaU(artiBase + 48u);
    const uint parentsArr = pxgArenaU(artiBase + 200u);
    const uint jPosArr = pxgArenaU(artiBase + 104u);
    const uint jVelArr = pxgArenaU(artiBase + 112u);
    const uint jAccArr = pxgArenaU(artiBase + 120u);

    for (uint l = 1u; l < numLinks; ++l)
    {
        const uint pIdx = pxgArenaU(parentsArr + l * 4u);
        const PxgTransform pPose = pxgArenaLdTransform(b2wArr + pIdx * 28u);
        const PxgTransform cPose = pxgArenaLdTransform(b2wArr + l * 28u);
        const uint jPtr = jointsArr + l * 544u;
        const uint jdPtr = jdArr + l * 8u;
        const PxgTransform parentPose = pxgArenaLdTransform(jPtr + 0u);
        const PxgTransform childPose = pxgArenaLdTransform(jPtr + 28u);
        const uint jointType = pxgArenaLdU8(jPtr + 535u);
        const bool allLinLocked =
            (pxgArenaLdU8(jPtr + 525u) == AVBD_ARTI_MOTION_LOCKED) &&
            (pxgArenaLdU8(jPtr + 526u) == AVBD_ARTI_MOTION_LOCKED) &&
            (pxgArenaLdU8(jPtr + 527u) == AVBD_ARTI_MOTION_LOCKED);
        const uint jOff = pxgArenaU(jdPtr + 0u);
        const uint nbDof = pxgArenaLdU8(jdPtr + 4u);
        const PxgTransform FA = pxgTransformTransform(pPose, parentPose);
        const PxgTransform FB = pxgTransformTransform(cPose, childPose);
        const PxgVec3 pVelTop = pxgArenaLdVec3(mVelArr + pIdx * 24u + 0u);
        const PxgVec3 pVelBot = pxgArenaLdVec3(mVelArr + pIdx * 24u + 12u);
        const PxgVec3 cVelTop = pxgArenaLdVec3(mVelArr + l * 24u + 0u);
        const PxgVec3 cVelBot = pxgArenaLdVec3(mVelArr + l * 24u + 12u);
        const uint histIdx = artiRemapId * jobs.maxArtiLinks + l;
        const bool hasHist = (jobs.artiHistory != 0u) && (histIdx < jobs.totalArtiHistorySlots);

        for (uint d = 0u; d < nbDof; ++d)
        {
            const uint axis = pxgArenaLdU8(jPtr + 516u + d);
            if (axis >= AVBD_ARTI_AXIS_COUNT)
                continue;
            const uint dofIdx = jOff + d;
            PxgVec3 jLA, jAA, jLB, jAB;
            float qVal = 0.0f;
            if (avbdGenArticFrameAxis(FA, FB, pPose.p, cPose.p, allLinLocked, axis, jLA, jAA, jLB, jAB, qVal))
            {
                if (jointType == AVBD_ARTI_JOINT_REVOLUTE_UNWRAPPED && axis < AVBD_ARTI_AXIS_X)
                {
                    qVal = avbdGenArticUnwrap(qVal, pxgArenaF(jPosArr + dofIdx * 4u));
                    if (hasHist && d < 3u)
                        pxgArenaSetF(jobs.artiHistory + histIdx * 104u + 88u + d * 4u, qVal);
                }
                const float prevJv = pxgArenaF(jVelArr + dofIdx * 4u);
                const float jv = pxgDot(jLA, pVelBot) + pxgDot(jAA, pVelTop) + pxgDot(jLB, cVelBot) + pxgDot(jAB, cVelTop);
                pxgArenaSetF(jPosArr + dofIdx * 4u, qVal);
                pxgArenaSetF(jVelArr + dofIdx * 4u, jv);
                pxgArenaSetF(jAccArr + dofIdx * 4u, (jv - prevJv) * invDt);
                pxgArenaSetF(jPtr + 368u + axis * 4u, qVal);
                pxgArenaSetF(jPtr + 392u + axis * 4u, jv);
            }
        }
    }

    if (!sleepDisabled)
    {
        const uint sleepBase = pxgArenaU(artiDesc + 8u) + artiRemapId * 8u;
        const float oldWc = pxgArenaF(sleepBase + 0u);
        uint newFlags = pxgArenaU(sleepBase + 4u) & ~(AVBD_BODY_ACTIVATE_THIS_FRAME | AVBD_BODY_DEACTIVATE_THIS_FRAME);
        if (oldWc == 0.0f && maxWc != 0.0f)
            newFlags |= AVBD_BODY_ACTIVATE_THIS_FRAME;
        else if (maxWc == 0.0f && oldWc != 0.0f)
            newFlags |= AVBD_BODY_DEACTIVATE_THIS_FRAME;
        pxgArenaSetF(sleepBase + 0u, maxWc);
        pxgArenaSetU(sleepBase + 4u, newFlags);
    }
}

// ===========================================================================
// Multi-Workgroup Joint Setup, Mode A, Shared GenGraph & Mode C (WGSL)
// ===========================================================================
static const uint AVBD_MULTIWG_GEN_HEAD_CAP = 8u;
static const uint AVBD_MULTIWG_GEN_TAIL_THRESH = 64u;

uint avbdGenComputeMaxItersWgsl(AvbdProgramWgsl jobs, AvbdFullIterWgsl iter)
{
    const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    const bool allPointLock = !hasArti && (pxgArenaU(jobs.state + 52u) != 0u);
    const bool hasHardJoint = (pxgArenaU(jobs.state + 56u) != 0u);
    const bool hasContact = (pxgArenaU(jobs.state + 60u) != 0u);
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const uint reqIters = clamp(iter.maxPositionIterations * 4u, 32u, 128u);
    return allPointLock ? (hasContact ? 24u : 16u)
        : ((hasArti || (hasHardJoint && hasContact && numRows >= 32u)) ? 128u : ((!hasHardJoint && !hasContact) ? 8u : reqIters));
}

float avbdGenChebyOmega(uint it)
{
    const float rhoSq = AVBD_GEN_CHEBYSHEV_RHO_VAL * AVBD_GEN_CHEBYSHEV_RHO_VAL;
    float w = 2.0f / (2.0f - rhoSq);
    for (uint k = 3u; k <= it; ++k)
        w = clamp(1.0f / (1.0f - rhoSq * w * 0.25f), 1.0f, 2.0f);
    return clamp(w, 1.0f, 2.0f);
}

void avbdGenReportRejectThread0Wgsl(AvbdProgramWgsl p, AvbdFullIterWgsl iter)
{
    const uint reason = pxgArenaU(iter.counters + 60u);
    if (reason != 0u)
    {
        if (reason == 1u)
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_MISMATCH);
        if (p.status != 0u)
            pxgArenaSetU(p.status, reason);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupZeroLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint b = gid.x * 128u + gtid.x;
    if (b == 0u)
    {
        for (uint k = 0u; k < 18u; ++k)
            pxgArenaSetU(p.state + k * 4u, (k == 13u) ? 1u : 0u);
        const uint expectedRigid = pxgArenaU(p.pre + 44u) + pxgArenaU(p.pre + 52u);
        const uint expectedArtiExt = pxgArenaU(p.pre + 60u) + pxgArenaU(p.pre + 68u) + pxgArenaU(p.pre + 76u);
        const bool badDt = !(iter.dt > 0.0f) || !avbdIsFiniteF(iter.dt) || !avbdIsFiniteF(iter.invDtF32) || !avbdIsFiniteF(iter.invDtF32 * iter.invDtF32);
        const bool badCount = (p.rigidJointCount != expectedRigid) ||
            (p.artiExtJointCount != expectedArtiExt) ||
            (p.count != p.rigidJointCount + p.artiExtJointCount + p.artiIntJointCount) ||
            ((p.dense != 0u) && (p.staticCount != 0u || p.artiExtJointCount != 0u || p.artiIntJointCount != 0u || p.count != pxgArenaU(p.pre + 28u)));
        if (p.unsupported != 0u || badDt || badCount)
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
        if (iter.nbActiveArticulations > 0u)
            pxgArenaSetU(p.state + 12u, 1u);
    }
    if ((p.count > 0u || iter.nbActiveArticulations > 0u) && b < iter.totalBodies)
    {
        pxgArenaSetU(p.bodyJointCount + b * 4u, 0u);
        pxgArenaSetU(p.bodyGroupId + b * 4u, PXG_MAX_U32);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuJointSetupWorkLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + 60u) & ~1u) != 0u || p.count == 0u)
        return;
    const uint id = gid.x * 128u + gtid.x;
    if (id >= p.count)
        return;

    const uint numSolverBodies = iter.totalBodies;
    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const uint artiExtEnd = p.rigidJointCount + p.artiExtJointCount;
    uint fault = 0u;
    const uint wBase = p.work + id * 328u;

    if (id >= artiExtEnd)
    {
        const uint localIntId = id - artiExtEnd;
        const uint packed = pxgArenaU(p.artiJointOwner + localIntId * 4u);
        const uint activeArtiIdx = packed >> 16u;
        const uint linkId = packed & 0xFFFFu;
        if (iter.artiCoreDesc == 0u || activeArtiIdx >= iter.nbActiveArticulations)
        {
            fault = AVBD_FAULT_ENDPOINT;
        }
        else
        {
            const uint islandNodes = pxgArenaU(iter.artiCoreDesc + 16u);
            const uint artiOff = pxgArenaU(iter.artiCoreDesc + 40u);
            const uint nodeIndex = avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(islandNodes + (activeArtiIdx + artiOff) * 8u));
            const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
            const uint artiRemapId = pxgArenaU(bodySimArr + nodeIndex * 224u + 176u);
            const uint artiBase = pxgArenaU(iter.artiCoreDesc + 32u) + artiRemapId * 496u;
            const uint numLinks = pxgArenaLdU16(artiBase + 16u);
            const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
            if (linkId == 0u || linkId >= numLinks || base == 0xFFFFFFFFu)
            {
                fault = AVBD_FAULT_ENDPOINT;
            }
            else
            {
                const uint parentLinkId = pxgArenaU(pxgArenaU(artiBase + 200u) + linkId * 4u);
                const uint bA = base + parentLinkId;
                const uint bB = base + linkId;
                if (parentLinkId >= numLinks || bA >= numSolverBodies || bB >= numSolverBodies || bA == bB)
                {
                    fault = AVBD_FAULT_ENDPOINT;
                }
                else
                {
                    const bool dynA = (pxgArenaU(iter.bodiesCold + bA * 112u + 96u) != 0u);
                    const bool dynB = (pxgArenaU(iter.bodiesCold + bB * 112u + 96u) != 0u);
                    uint wFlags = AVBD_WORK_ARTIC_INTERNAL;
                    if (!dynA) wFlags |= AVBD_WORK_KIN_A;
                    if (!dynB) wFlags |= AVBD_WORK_KIN_B;
                    if (!dynA && !dynB) wFlags |= AVBD_WORK_DISABLED;
                    AvbdWorkMetaWgsl wm;
                    wm.solver0 = bA; wm.solver1 = bB; wm.slot = artiRemapId; wm.wb = linkId; wm.locked = 0u; wm.flags = wFlags;
                    wm.linBreakForce = PXG_MAX_F32; wm.angBreakForce = PXG_MAX_F32;
                    wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                    avbdStWorkMetaWgsl(wBase, wm);
                    pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                    if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                    {
                        if (dynA) { pxgArenaAtomicAddU(p.bodyJointCount + bA * 4u, 1u); pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bA * 112u + 104u, 0u, id + 1u); }
                        if (dynB) { pxgArenaAtomicAddU(p.bodyJointCount + bB * 4u, 1u); pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bB * 112u + 104u, 0u, id + 1u); }
                    }
                }
            }
        }
        if (fault != 0u) pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | fault);
        return;
    }

    const bool isArtiExt = (id >= p.rigidJointCount);
    const uint uid = isArtiExt
        ? pxgArenaU(pre.mArtiConstraintUniqueIndices + (id - p.rigidJointCount) * 4u)
        : ((p.dense != 0u) ? id : pxgArenaU(pre.mConstraintUniqueIndices + id * 4u));
    if ((isArtiExt || p.dense == 0u) && uid >= p.edges)
        fault = AVBD_FAULT_EDGE;
    const uint slot = (fault != 0u) ? 0u : ((isArtiExt || p.dense == 0u) ? pxgArenaU(pre.mNpOutputIndices + uid * 4u) : id);
    const uint nbD6 = isArtiExt ? pre.nbD6ArtiJoints : pre.nbD6RigidJoints;
    const uint totalSlots = isArtiExt ? p.totalArtiJoints : p.totalRigidJoints;
    const bool isCpuPrepped = (fault == 0u) && (slot >= nbD6);
    if (fault == 0u && (slot >= totalSlots || (isCpuPrepped && !isArtiExt && p.dense != 0u)))
        fault = AVBD_FAULT_DATA;

    if (fault == 0u)
    {
        if (isCpuPrepped)
        {
            const uint wb = pxgArenaU(pre.mContactConstantData + uid * 8u + 4u);
            if (wb >= p.writebacks)
            {
                fault = AVBD_FAULT_WRITEBACK;
            }
            else
            {
                const uint cdBase = (isArtiExt ? pre.artiConstraintData : pre.constraintData) + slot * 64u;
                const uint4 rowMeta = pxgArenaLdUint4(cdBase + 48u);
                if (rowMeta.x == 0u)
                {
                    AvbdWorkMetaWgsl wm;
                    wm.solver0 = 0u; wm.solver1 = 0u; wm.slot = slot; wm.wb = wb; wm.locked = 0u;
                    wm.flags = AVBD_WORK_CPU_PREPPED | AVBD_WORK_DISABLED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                    wm.linBreakForce = PXG_MAX_F32; wm.angBreakForce = PXG_MAX_F32;
                    wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
                    avbdStWorkMetaWgsl(wBase, wm);
                    pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                }
                else
                {
                    const float4 s = pxgArenaLdFloat4(cdBase + 0u);
                    if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                        s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                    {
                        fault = AVBD_FAULT_SCOPE;
                    }
                    else
                    {
                        const uint cFlags = rowMeta.y;
                        const float linBF = pxgArenaF(cdBase + 28u);
                        const float angBF = pxgArenaF(cdBase + 44u);
                        uint wFlags = AVBD_WORK_CPU_PREPPED | (isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u);
                        if ((cFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                        if (linBF != PXG_MAX_F32 || angBF != PXG_MAX_F32) wFlags |= AVBD_WORK_HAS_BREAK;
                        if (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                        const uint ndBase = pre.mPartitionNodeData + uid * 24u;
                        uint bEnd0 = 0u, bEnd1 = 0u;
                        bool d0 = false, d1 = false;
                        avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(ndBase + 0u), 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                        if (fault == 0u)
                            avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(ndBase + 8u), 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                        if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                            fault = AVBD_FAULT_ENDPOINT;
                        if (fault == 0u && !d0 && !d1)
                            wFlags |= AVBD_WORK_DISABLED;
                        if (fault == 0u)
                        {
                            if (!isArtiExt && (wFlags & AVBD_WORK_DISABLED) == 0u && rowMeta.x == 3u)
                            {
                                const PxgTransform stA = (wFlags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bEnd0 * 112u);
                                const PxgTransform stB = (wFlags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(iter.bodiesCold + bEnd1 * 112u);
                                PxgVec3 dummyRA = pxgVec3Zero();
                                if (avbdDetectCpuPreppedPointLockWgsl(cdBase, pre.constraintRows, stA, stB, wFlags, dummyRA))
                                    wFlags |= AVBD_WORK_POINT_LOCK;
                            }
                            AvbdWorkMetaWgsl wm;
                            wm.solver0 = bEnd0; wm.solver1 = bEnd1; wm.slot = slot; wm.wb = wb; wm.locked = 0u; wm.flags = wFlags;
                            wm.linBreakForce = linBF; wm.angBreakForce = angBF; wm.invMassScale = s;
                            avbdStWorkMetaWgsl(wBase, wm);
                            pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                            if ((wFlags & AVBD_WORK_DISABLED) == 0u)
                            {
                                if ((wFlags & AVBD_WORK_POINT_LOCK) == 0u)
                                    pxgArenaAtomicExchangeU(p.state + 52u, 0u);
                                if (d0)
                                {
                                    pxgArenaAtomicAddU(p.bodyJointCount + bEnd0 * 4u, 1u);
                                    if (pxgArenaU(iter.bodyRowCounts + bEnd0 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                    pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd0 * 112u + 104u, 0u, id + 1u);
                                }
                                if (d1)
                                {
                                    pxgArenaAtomicAddU(p.bodyJointCount + bEnd1 * 4u, 1u);
                                    if (pxgArenaU(iter.bodyRowCounts + bEnd1 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                    pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd1 * 112u + 104u, 0u, id + 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
        else
        {
            const uint cpBase = (isArtiExt ? pre.artiConstraintPrePrep : pre.rigidConstraintPrePrep) + slot * 32u;
            const uint wb = pxgArenaU(cpBase + 28u);
            if ((isArtiExt || p.dense == 0u) && wb != pxgArenaU(pre.mContactConstantData + uid * 8u + 4u))
                fault = AVBD_FAULT_MISMATCH;
            else if (wb >= p.writebacks)
                fault = AVBD_FAULT_WRITEBACK;
            else
            {
                const uint jBase = (isArtiExt ? pre.artiJointData : pre.rigidJointData) + slot * 448u;
                const float4 s = pxgArenaLdFloat4(jBase + 0u);
                if (!avbdIsFiniteF(s.x) || !avbdIsFiniteF(s.y) || !avbdIsFiniteF(s.z) || !avbdIsFiniteF(s.w) ||
                    s.x < 0.0f || s.y < 0.0f || s.z < 0.0f || s.w < 0.0f)
                {
                    fault = AVBD_FAULT_SCOPE;
                }
                else
                {
                    const uint locked = pxgArenaU(jBase + 424u);
                    const uint limited = pxgArenaU(jBase + 428u);
                    const uint driving = pxgArenaU(jBase + 432u);
                    const uint cpFlags = pxgArenaU(cpBase + 16u);
                    const float linBF = pxgArenaF(cpBase + 20u);
                    const float angBF = pxgArenaF(cpBase + 24u);
                    uint wFlags = isArtiExt ? AVBD_WORK_ARTIC_EXTERNAL : 0u;
                    if ((cpFlags & (PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN)) != 0u) wFlags |= AVBD_WORK_DISABLED;
                    if ((cpFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
                    if ((cpFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
                    const bool hasBreak = (linBF != PXG_MAX_F32 || angBF != PXG_MAX_F32);
                    const bool hasMassScale = (s.x != 1.0f || s.y != 1.0f || s.z != 1.0f || s.w != 1.0f);
                    if (hasBreak) wFlags |= AVBD_WORK_HAS_BREAK;
                    if (hasMassScale) wFlags |= AVBD_WORK_HAS_MASS_SCALE;

                    uint bEnd0 = 0u, bEnd1 = 0u;
                    bool d0 = false, d1 = false;
                    avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(cpBase + 0u), 0u, numSolverBodies, bEnd0, d0, wFlags, fault);
                    if (fault == 0u)
                        avbdResolveAnyEndpointWgsl(p, iter, pre.solverBodyIndices, pxgArenaLdNodeIndexWgsl(cpBase + 8u), 1u, numSolverBodies, bEnd1, d1, wFlags, fault);
                    if (fault == 0u && (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && bEnd0 == bEnd1)
                        fault = AVBD_FAULT_ENDPOINT;
                    if (fault == 0u && !d0 && !d1)
                        wFlags |= AVBD_WORK_DISABLED;

                    if (fault == 0u)
                    {
                        const bool disabled = (wFlags & AVBD_WORK_DISABLED) != 0u;
                        const bool hasStaticOrKin = (wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B | AVBD_WORK_KIN_A | AVBD_WORK_KIN_B)) != 0u;
                        const bool modeABLock = (locked == 7u || locked == 63u);
                        const bool needsGeneral = isArtiExt || disabled || hasStaticOrKin || !modeABLock ||
                            limited != 0u || driving != 0u || hasMassScale || hasBreak;
                        if (!needsGeneral && p.dense == 0u &&
                            pxgArenaU(pre.constraintData + slot * 64u + 48u) != ((locked == 7u) ? 3u : 6u))
                        {
                            fault = AVBD_FAULT_PREPARATION;
                        }
                        else
                        {
                            if (!isArtiExt && locked == 7u && limited == 0u && driving == 0u && !disabled)
                                wFlags |= AVBD_WORK_POINT_LOCK;
                            else if (!disabled)
                                pxgArenaAtomicExchangeU(p.state + 52u, 0u);
                            const bool isFsLoop = !disabled && isArtiExt && iter.useFeatherstoneCoupling != 0u && locked == 7u &&
                                limited == 0u && driving == 0u && !hasMassScale &&
                                bEnd0 >= iter.numRigidBodies && bEnd1 >= iter.numRigidBodies &&
                                avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(cpBase + 0u)) == avbdNodeIdWgsl(pxgArenaLdNodeIndexWgsl(cpBase + 8u));
                            if (isFsLoop)
                                wFlags |= AVBD_WORK_FS_LOOP;
                            AvbdWorkMetaWgsl wm;
                            wm.solver0 = bEnd0; wm.solver1 = bEnd1; wm.slot = slot; wm.wb = wb; wm.locked = locked; wm.flags = wFlags;
                            wm.linBreakForce = linBF; wm.angBreakForce = angBF; wm.invMassScale = s;
                            avbdStWorkMetaWgsl(wBase, wm);
                            if (needsGeneral) pxgArenaAtomicExchangeU(p.state + 12u, 1u);
                            if (isFsLoop)
                            {
                                const uint a = pxgArenaU(iter.artiLinkOwner + (bEnd0 - iter.numRigidBodies) * 4u) >> 16u;
                                const uint root = iter.numRigidBodies + pxgArenaU(iter.artiActiveLinkOffsets + a * 4u);
                                const uint prevHead = pxgArenaAtomicExchangeU(p.bodyGroupId + root * 4u, id);
                                pxgArenaSetU(p.genRows + id * 1240u + 1212u, prevHead);
                                pxgArenaAtomicAddU(iter.artiProxies + (root - iter.numRigidBodies) * 784u + 764u, 1u);
                                return;
                            }
                            if (!disabled)
                            {
                                if (d0)
                                {
                                    const uint deg = pxgArenaAtomicAddU(p.bodyJointCount + bEnd0 * 4u, 1u);
                                    if (!isArtiExt && (deg > 0u || pxgArenaU(iter.bodiesCold + bEnd0 * 112u + 72u) != 0u))
                                        pxgArenaAtomicExchangeU(p.state + 8u, 1u);
                                    if (pxgArenaU(iter.bodyRowCounts + bEnd0 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                    pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd0 * 112u + 104u, 0u, id + 1u);
                                }
                                if (d1)
                                {
                                    const uint deg = pxgArenaAtomicAddU(p.bodyJointCount + bEnd1 * 4u, 1u);
                                    if (!isArtiExt && (deg > 0u || pxgArenaU(iter.bodiesCold + bEnd1 * 112u + 72u) != 0u))
                                        pxgArenaAtomicExchangeU(p.state + 8u, 1u);
                                    if (pxgArenaU(iter.bodyRowCounts + bEnd1 * 4u) > 0u) pxgArenaAtomicExchangeU(p.state + 4u, 1u);
                                    pxgArenaAtomicCompareExchangeU(iter.bodiesCold + bEnd1 * 112u + 104u, 0u, id + 1u);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    if (fault != 0u)
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | fault);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuJointSetupFinalizeLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x != 0u)
        return;
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + 60u) & ~1u) != 0u)
    {
        avbdGenReportRejectThread0Wgsl(p, iter);
        return;
    }
    if (p.count == 0u)
    {
        if (iter.nbActiveArticulations > 0u)
            pxgArenaSetU(p.state + 0u, AVBD_JOINT_MODE_GENERAL_COLORED);
        return;
    }
    const bool useGeneral = (pxgArenaU(p.state + 12u) != 0u) || (pxgArenaU(p.state + 4u) != 0u) || (pxgArenaU(p.state + 8u) != 0u);
    pxgArenaSetU(p.state + 0u, useGeneral ? AVBD_JOINT_MODE_GENERAL_COLORED : AVBD_JOINT_MODE_DISJOINT_PAIRS);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsSweepLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS || pxgArenaU(iter.counters + 60u) != 0u)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= jobs.count)
        return;
    const uint N = (pxgArenaU(jobs.work + k * 328u + 16u) == 7u) ? 3u : 6u;
    if (!avbdSweepDisjointPairWgsl(jobs, iter, k, it, N, iter.dt, iter.invDtF32))
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_NUMERICAL);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuActivePairsContactPrimalLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    const uint numColors = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u));
    if (numRows == 0u || colorIdx >= numColors)
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint cBegin = pxgArenaU(iter.colorOffsets + colorIdx * 4u);
    const uint cEnd = pxgArenaU(iter.colorOffsets + (colorIdx + 1u) * 4u);
    const uint k = cBegin + gid.x * 64u + tid;
    if (k < cEnd)
    {
        const uint b = pxgArenaU(iter.colorBodies + k * 4u);
        if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) == 0u)
            avbdSolvePrimalBodyWgsl(b, iter);
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuActivePairsContactTailLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint startFromHead,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    if (pxgWgUniformB(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u) == 0u))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint startCol = pxgWgUniform((startFromHead != 0u) ? pxgArenaU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u) : 0u);
    const uint numColors = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u));
    for (uint c = startCol; c < numColors; ++c)
    {
        const uint cBegin = pxgArenaU(iter.colorOffsets + c * 4u);
        const uint cEnd = pxgArenaU(iter.colorOffsets + (c + 1u) * 4u);
        for (uint k = cBegin + tid; k < cEnd; k += 256u)
        {
            const uint b = pxgArenaU(iter.colorBodies + k * 4u);
            if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) == 0u)
                avbdSolvePrimalBodyWgsl(b, iter);
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const uint overflowCount = pxgArenaU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u);
        for (uint k = 0u; k < overflowCount; ++k)
        {
            const uint b = pxgArenaU(iter.overflowBodies + k * 4u);
            if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) == 0u)
                avbdSolvePrimalBodyWgsl(b, iter);
        }
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsDualLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    if (numRows == 0u)
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    for (uint r = gid.x * 128u + tid; r < numRows; r += totalThreads)
        avbdUpdateDualRowWgsl(r, iter, iter.dt);
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuActivePairsCommitLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_DISJOINT_PAIRS)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint k = gid.x * 128u + gtid.x;
    if (pxgArenaU(iter.counters + 60u) != 0u)
    {
        if (k == 0u)
            avbdGenReportRejectThread0Wgsl(jobs, iter);
        return;
    }
    if (k < jobs.count)
        avbdCommitDisjointPairWgsl(jobs, solverCoreDesc, iter, k, iter.dt);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanBlocksLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || (pxgArenaU(iter.counters + 60u) & ~1u) != 0u))
        return;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);
    uint localJ = 0u;
    uint localA = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 128u)
    {
        if (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u)
        {
            const uint jCnt = pxgArenaU(jobs.bodyJointCount + b * 4u);
            const uint cCnt = pxgArenaU(iter.bodyRowCounts + b * 4u);
            localJ += jCnt;
            localA += (jCnt > 0u || cCnt > 0u) ? 1u : 0u;
        }
    }
    gAvbdEmbedShJ[tid] = localJ;
    gAvbdEmbedShA[tid] = localA;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
            gAvbdEmbedShA[tid] += gAvbdEmbedShA[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        pxgArenaSetU(iter.blockSums + bid * 4u, gAvbdEmbedShJ[0]);
        pxgArenaSetU(iter.blockContactCounts + bid * 4u, gAvbdEmbedShA[0]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanPrefixLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint indirectArgs,
    uint nbScanBlocks,
    uint resetExtraFlags,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 36u)
        avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_COLOR_BASE + tid, 0u);
    pxgStorageGroupBarrier();

    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || (pxgArenaU(iter.counters + 60u) & ~1u) != 0u))
        return;
    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        pxgArenaSetU(jobs.genColorCounts + tid * 4u, 0u);
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        pxgArenaSetU(jobs.genColorRoundCounts + tid * 4u, 0u);

    const uint valJ = (tid < nbScanBlocks) ? pxgArenaU(iter.blockSums + tid * 4u) : 0u;
    const uint valA = (tid < nbScanBlocks) ? pxgArenaU(iter.blockContactCounts + tid * 4u) : 0u;
    gAvbdEmbedShJ[tid] = valJ;
    gAvbdEmbedShA[tid] = valA;
    pxgStorageGroupBarrier();
    for (uint s = 1u; s < 128u; s <<= 1u)
    {
        const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
        const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
        pxgStorageGroupBarrier();
        if (tid >= s)
        {
            gAvbdEmbedShJ[tid] += addJ;
            gAvbdEmbedShA[tid] += addA;
        }
        pxgStorageGroupBarrier();
    }
    if (tid < nbScanBlocks)
    {
        pxgArenaSetU(iter.blockSums + tid * 4u, (tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
        pxgArenaSetU(iter.blockContactCounts + tid * 4u, (tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
    }
    if (tid == 0u)
    {
        const uint totalJ = gAvbdEmbedShJ[127];
        const uint totalA = gAvbdEmbedShA[127];
        const uint numRows = pxgArenaU(iter.counters + 0u);
        pxgArenaSetU(jobs.genBodyJointOffsets + iter.totalBodies * 4u, totalJ);
        pxgArenaSetU(jobs.state + 40u, totalA);
        pxgArenaSetU(jobs.state + 44u, 0u);
        pxgArenaSetU(jobs.state + 48u, 0u);
        const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
        if (resetExtraFlags != 0u || hasArti || jobs.count <= 128u)
            pxgArenaSetU(jobs.state + 52u, 0u);
        pxgArenaSetU(jobs.state + 56u, 0u);
        pxgArenaSetU(jobs.state + 60u, (numRows > 0u) ? 1u : 0u);
        if (totalJ > jobs.maxGenJointRefs)
        {
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | AVBD_FAULT_SCOPE);
            avbdGenReportRejectThread0Wgsl(jobs, iter);
            return;
        }
        if (totalA > 0u)
        {
            const uint actWgs = (totalA + 127u) / 128u;
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_ACTIVE, actWgs);
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_COLOR_ACTIVE, actWgs);
        }
        if (numRows > 0u)
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_ROWS, (numRows + 127u) / 128u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphScanScatterLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = pxgWgUniform(iter.totalBodies);
    const uint chunk = pxgWgUniform((nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u);
    const uint bStart = pxgWgUniform(bid * chunk);
    const uint bEnd = pxgWgUniform(min(n, bStart + chunk));
    uint carryJ = pxgArenaU(iter.blockSums + bid * 4u);
    uint carryA = pxgArenaU(iter.blockContactCounts + bid * 4u);
    for (uint tile = bStart; tile < bEnd; tile += 128u)
    {
        const uint b = tile + tid;
        const bool dyn = (b < bEnd) && (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint jCnt = dyn ? pxgArenaU(jobs.bodyJointCount + b * 4u) : 0u;
        const uint cCnt = dyn ? pxgArenaU(iter.bodyRowCounts + b * 4u) : 0u;
        const uint act = (jCnt > 0u || cCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            pxgStorageGroupBarrier();
        }
        if (b < bEnd)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            pxgArenaSetU(jobs.genBodyJointOffsets + b * 4u, exclJ);
            pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, exclJ);
            pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, (jCnt > 0u || (b >= iter.numRigidBodies && dyn)) ? 1u : 0u);
            if (act != 0u)
            {
                pxgArenaSetU(jobs.genActiveBodies + exclA * 4u, b);
                pxgArenaSetU(jobs.genBodyColors + b * 4u, 0xFFFFFFFFu);
            }
            else
            {
                pxgArenaSetU(jobs.genBodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphCsrScatterLaunch(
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
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= jobs.count)
        return;
    const uint wBase = jobs.work + jid * 328u;
    const uint wf = pxgArenaU(wBase + 20u);
    if ((wf & (AVBD_WORK_DISABLED | AVBD_WORK_FS_LOOP)) != 0u)
        return;
    if ((wf & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
    {
        const uint s0 = pxgArenaU(wBase + 0u);
        const uint dst = pxgArenaAtomicAddU(jobs.genBodyJointCursors + s0 * 4u, 1u);
        pxgArenaSetU(jobs.genBodyJointIds + dst * 4u, jid);
    }
    if ((wf & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
    {
        const uint s1 = pxgArenaU(wBase + 4u);
        const uint dst = pxgArenaAtomicAddU(jobs.genBodyJointCursors + s1 * 4u, 1u);
        pxgArenaSetU(jobs.genBodyJointIds + dst * 4u, jid);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropSyncLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint passIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u ||
        pxgArenaU(iter.counters + 0u) == 0u)
        return;
    if (passIdx > 0u && pxgArenaU(jobs.state + 36u) == 0u)
        return;
    const uint b = gid.x * 128u + gtid.x;
    if (b < iter.totalBodies)
    {
        if (passIdx == 0u)
            pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, pxgArenaU(iter.bodiesCold + b * 112u + 104u));
        else
            pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, pxgArenaU(jobs.genBodyJointCursors + b * 4u));
    }
    if (b == 0u)
        pxgArenaSetU(jobs.state + 36u, 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropStepLaunch(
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
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const uint n = iter.totalBodies;
    const uint rBase = iter.rowsPrimal + r * 128u;
    const uint bA = pxgArenaU(rBase + 64u);
    const uint bB = pxgArenaU(rBase + 68u);
    if (bA < n && bB < n && pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u && pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u)
    {
        const uint pA = pxgArenaU(iter.bodiesCold + bA * 112u + 104u);
        const uint pB = pxgArenaU(iter.bodiesCold + bB * 112u + 104u);
        if (pA != 0u && pB == 0u)
        {
            pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bB * 4u, 1u);
            pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
        }
        else if (pB != 0u && pA == 0u)
        {
            pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bA * 4u, 1u);
            pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphPropTailLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint startPass,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + 0u));
    if (numRows == 0u || pxgWgUniformB(pxgArenaU(jobs.state + 36u) == 0u))
        return;
    const uint tid = gtid.x;
    const uint n = pxgWgUniform(iter.totalBodies);
    for (uint b = tid; b < n; b += 128u)
        pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, pxgArenaU(jobs.genBodyJointCursors + b * 4u));
    pxgStorageGroupBarrier();
    for (uint pass = startPass; pass < 64u; ++pass)
    {
        if (tid == 0u)
            pxgArenaSetU(jobs.state + 36u, 0u);
        pxgStorageGroupBarrier();
        for (uint r = tid; r < numRows; r += 128u)
        {
            const uint rBase = iter.rowsPrimal + r * 128u;
            const uint bA = pxgArenaU(rBase + 64u);
            const uint bB = pxgArenaU(rBase + 68u);
            if (bA < n && bB < n && pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u && pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u)
            {
                const uint pA = pxgArenaU(iter.bodiesCold + bA * 112u + 104u);
                const uint pB = pxgArenaU(iter.bodiesCold + bB * 112u + 104u);
                if (pA != 0u && pB == 0u)
                {
                    pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bB * 4u, 1u);
                    pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
                }
                else if (pB != 0u && pA == 0u)
                {
                    pxgArenaAtomicExchangeU(jobs.genBodyJointCursors + bA * 4u, 1u);
                    pxgArenaAtomicExchangeU(jobs.state + 36u, 1u);
                }
            }
        }
        pxgStorageGroupBarrier();
        if (pxgWgUniformB(pxgArenaU(jobs.state + 36u) == 0u))
            break;
        for (uint b = tid; b < n; b += 128u)
            pxgArenaSetU(iter.bodiesCold + b * 112u + 104u, pxgArenaU(jobs.genBodyJointCursors + b * 4u));
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphMarkCoupledLaunch(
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
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const uint r = gid.x * 128u + gtid.x;
    if (r >= numRows)
        return;
    const uint n = iter.totalBodies;
    const uint rBase = iter.rowsPrimal + r * 128u;
    const uint bA = pxgArenaU(rBase + 64u);
    const uint bB = pxgArenaU(rBase + 68u);
    const bool coupledA = (bA < n) && (pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u) && (pxgArenaU(iter.bodiesCold + bA * 112u + 104u) != 0u);
    const bool coupledB = (bB < n) && (pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u) && (pxgArenaU(iter.bodiesCold + bB * 112u + 104u) != 0u);
    if (coupledA || coupledB)
        pxgArenaSetU(rBase + 72u, pxgArenaU(rBase + 72u) | AVBD_GPU_ROW_COUPLED_JOINT);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorRound0Launch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint numActive = pxgWgUniform(pxgArenaU(jobs.state + 40u));
    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
        pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, 0u);
        const uint pB = avbdGenColorKeyWgsl(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
        bool conflict = false;
        const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
        const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
        for (uint s = cBegin; s < cEnd && !conflict; ++s)
        {
            const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
            const uint bA = pxgArenaU(rBase + 64u);
            const uint bB = pxgArenaU(rBase + 68u);
            const uint other = (bA == b) ? bB : bA;
            if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
            const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
            if (pO > pB || (pO == pB && other > b)) conflict = true;
        }
        const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
        const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
        for (uint s = jBegin; s < jEnd && !conflict; ++s)
        {
            const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
            const uint s0 = pxgArenaU(wBase + 0u);
            const uint s1 = pxgArenaU(wBase + 4u);
            const uint other = (s0 == b) ? s1 : s0;
            if (other == 0u || other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
            const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
            if (pO > pB || (pO == pB && other > b)) conflict = true;
        }
        if (!conflict)
        {
            pxgArenaSetU(jobs.genBodyColors + b * 4u, 0u);
            localComm = 1u;
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
    {
        pxgArenaAtomicAddU(jobs.genColorCounts + 0u, gAvbdEmbedShJ[0]);
        pxgArenaAtomicAddU(jobs.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorProposeLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numActive = pxgArenaU(jobs.state + 40u);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u ||
        pxgArenaU(jobs.genColorRoundCounts + 0u) >= numActive)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
    if (pxgArenaU(jobs.genBodyColors + b * 4u) != 0xFFFFFFFFu)
        return;
    const uint n = iter.totalBodies;
    uint usedMask = 0u;
    const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
    const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
    for (uint s = cBegin; s < cEnd; ++s)
    {
        const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
        const uint bA = pxgArenaU(rBase + 64u);
        const uint bB = pxgArenaU(rBase + 68u);
        const uint other = (bA == b) ? bB : bA;
        if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
        const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
    }
    const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
    const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
    for (uint s = jBegin; s < jEnd; ++s)
    {
        const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
        const uint s0 = pxgArenaU(wBase + 0u);
        const uint s1 = pxgArenaU(wBase + 4u);
        const uint other = (s0 == b) ? s1 : s0;
        if (other == 0u || other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
        const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
        if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
    }
    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
    pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, ((roundIdx + 1u) << 8u) | freeCol);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorCommitLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numActive = pxgWgUniform(pxgArenaU(jobs.state + 40u));
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u ||
        pxgArenaU(jobs.genColorRoundCounts + 0u) >= numActive))
        return;
    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
        if (pxgArenaU(jobs.genBodyColors + b * 4u) == 0xFFFFFFFFu)
        {
            const uint myTag = pxgArenaU(jobs.genBodyJointCursors + b * 4u);
            const uint pB = avbdGenColorKeyWgsl(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
            bool conflict = false;
            const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
            const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
            for (uint s = cBegin; s < cEnd && !conflict; ++s)
            {
                const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                const uint bA = pxgArenaU(rBase + 64u);
                const uint bB = pxgArenaU(rBase + 68u);
                const uint other = (bA == b) ? bB : bA;
                if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                {
                    const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    if (pO > pB || (pO == pB && other > b)) conflict = true;
                }
            }
            const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
            const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
            for (uint s = jBegin; s < jEnd && !conflict; ++s)
            {
                const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                const uint s0 = pxgArenaU(wBase + 0u);
                const uint s1 = pxgArenaU(wBase + 4u);
                const uint other = (s0 == b) ? s1 : s0;
                if (other == 0u || other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                {
                    const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                    if (pO > pB || (pO == pB && other > b)) conflict = true;
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                pxgArenaSetU(jobs.genBodyColors + b * 4u, freeCol);
                if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                    pxgArenaAtomicAddU(jobs.genColorCounts + freeCol * 4u, 1u);
                localComm = 1u;
            }
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
        pxgArenaAtomicAddU(jobs.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorFinalizeLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint indirectArgs,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    const uint numActive = pxgWgUniform(pxgArenaU(jobs.state + 40u));
    if (numActive == 0u)
        return;

    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint coloredBefore = pxgWgUniform(pxgArenaU(jobs.genColorRoundCounts + 0u));
    if (coloredBefore < numActive)
    {
        if (tid == 0u)
            pxgArenaSetU(jobs.state + 48u, 0u);
        pxgStorageGroupBarrier();
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
            if (pxgArenaU(jobs.genBodyColors + b * 4u) == 0xFFFFFFFFu)
            {
                const uint dst = pxgArenaAtomicAddU(jobs.state + 48u, 1u);
                pxgArenaSetU(jobs.genOverflowBodies + dst * 4u, b);
            }
        }
        pxgStorageGroupBarrier();
        const uint remCount = pxgWgUniform(pxgArenaU(jobs.state + 48u));
        for (uint round = startRound; round < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++round)
        {
            if (pxgWgUniform(pxgArenaU(jobs.genColorRoundCounts + 0u)) >= numActive)
                break;
            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = pxgArenaU(jobs.genOverflowBodies + i * 4u);
                if (pxgArenaU(jobs.genBodyColors + b * 4u) != 0xFFFFFFFFu) continue;
                uint usedMask = 0u;
                const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                for (uint s = cBegin; s < cEnd; ++s)
                {
                    const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                    const uint bA = pxgArenaU(rBase + 64u);
                    const uint bB = pxgArenaU(rBase + 68u);
                    const uint other = (bA == b) ? bB : bA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                    const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                }
                const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
                for (uint s = jBegin; s < jEnd; ++s)
                {
                    const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                    const uint s0 = pxgArenaU(wBase + 0u);
                    const uint s1 = pxgArenaU(wBase + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                    const uint oc = pxgArenaU(jobs.genBodyColors + other * 4u);
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS) usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                pxgArenaSetU(jobs.genBodyJointCursors + b * 4u, roundTag | freeCol);
            }
            pxgStorageGroupBarrier();
            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = pxgArenaU(jobs.genOverflowBodies + i * 4u);
                if (pxgArenaU(jobs.genBodyColors + b * 4u) != 0xFFFFFFFFu) continue;
                const uint myTag = pxgArenaU(jobs.genBodyJointCursors + b * 4u);
                const uint pB = avbdGenColorKeyWgsl(b, iter.bodyOffsets, jobs.genBodyJointOffsets);
                bool conflict = false;
                const uint cBegin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint cEnd = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                for (uint s = cBegin; s < cEnd && !conflict; ++s)
                {
                    const uint rBase = iter.rowsPrimal + pxgArenaU(iter.bodyRowIndices + s * 4u) * 128u;
                    const uint bA = pxgArenaU(rBase + 64u);
                    const uint bB = pxgArenaU(rBase + 68u);
                    const uint other = (bA == b) ? bB : bA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                    if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                    {
                        const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                        if (pO > pB || (pO == pB && other > b)) conflict = true;
                    }
                }
                const uint jBegin = pxgArenaU(jobs.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(jobs.genBodyJointOffsets + (b + 1u) * 4u);
                for (uint s = jBegin; s < jEnd && !conflict; ++s)
                {
                    const uint wBase = jobs.work + pxgArenaU(jobs.genBodyJointIds + s * 4u) * 328u;
                    const uint s0 = pxgArenaU(wBase + 0u);
                    const uint s1 = pxgArenaU(wBase + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u) continue;
                    if (pxgArenaU(jobs.genBodyJointCursors + other * 4u) == myTag)
                    {
                        const uint pO = avbdGenColorKeyWgsl(other, iter.bodyOffsets, jobs.genBodyJointOffsets);
                        if (pO > pB || (pO == pB && other > b)) conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    pxgArenaSetU(jobs.genBodyColors + b * 4u, freeCol);
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                        pxgArenaAtomicAddU(jobs.genColorCounts + freeCol * 4u, 1u);
                    ++localComm;
                }
            }
            gAvbdEmbedShJ[tid] = localComm;
            pxgStorageGroupBarrier();
            for (uint s = 64u; s > 0u; s >>= 1u)
            {
                if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
                pxgArenaSetU(jobs.genColorRoundCounts + 0u, pxgArenaU(jobs.genColorRoundCounts + 0u) + gAvbdEmbedShJ[0]);
            pxgStorageGroupBarrier();
        }
    }

    if (tid != 0u)
        return;

    uint nAct = 0u;
    for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
    {
        pxgArenaSetU(jobs.genColorCursors + c * 4u, 0u);
        if (pxgArenaU(jobs.genColorCounts + c * 4u) > 0u)
            gAvbdEmbedShJ[nAct++] = c;
    }
    for (uint i = 1u; i < nAct; ++i)
    {
        const uint key = gAvbdEmbedShJ[i];
        const uint keyCnt = pxgArenaU(jobs.genColorCounts + key * 4u);
        uint j = i;
        while (j > 0u && pxgArenaU(jobs.genColorCounts + gAvbdEmbedShJ[j - 1u] * 4u) < keyCnt)
        {
            gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
            --j;
        }
        gAvbdEmbedShJ[j] = key;
    }
    uint off = 0u;
    uint headCols = 0u;
    for (uint idx = 0u; idx < AVBD_EMBED_MAX_GEN_COLORS; ++idx)
    {
        if (idx < nAct)
        {
            const uint origC = gAvbdEmbedShJ[idx];
            const uint cnt = pxgArenaU(jobs.genColorCounts + origC * 4u);
            pxgArenaSetU(jobs.genColorOffsets + idx * 4u, off);
            pxgArenaSetU(jobs.genColorCursors + origC * 4u, off);
            off += cnt;
            if (idx < AVBD_MULTIWG_GEN_HEAD_CAP && cnt > AVBD_MULTIWG_GEN_TAIL_THRESH)
            {
                headCols = idx + 1u;
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, (cnt + 63u) / 64u);
            }
            else
            {
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, 0u);
            }
        }
        else
        {
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_COLOR_BASE + idx, 0u);
        }
    }
    pxgArenaSetU(jobs.genColorOffsets + nAct * 4u, off);
    pxgArenaSetU(jobs.state + 44u, nAct);
    pxgArenaSetU(jobs.state + 48u, 0u);
    pxgArenaSetU(jobs.genColorRoundCounts + 63u * 4u, headCols);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_GEN_OVERFLOW, ((headCols < nAct) || (off < numActive)) ? 1u : 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenGraphColorScatterLaunch(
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
    const uint numActive = pxgArenaU(jobs.state + 40u);
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
    const uint col = pxgArenaU(jobs.genBodyColors + b * 4u);
    if (col < AVBD_EMBED_MAX_GEN_COLORS)
    {
        const uint dst = pxgArenaAtomicAddU(jobs.genColorCursors + col * 4u, 1u);
        pxgArenaSetU(jobs.genColorBodies + dst * 4u, b);
    }
    else
    {
        const uint dst = pxgArenaAtomicAddU(jobs.state + 48u, 1u);
        pxgArenaSetU(jobs.genOverflowBodies + dst * 4u, b);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenInitRefreshLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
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
    const uint jid = gid.x * 128u + tid;
    if (jid < jobs.count)
    {
        const uint wf = pxgArenaU(jobs.work + jid * 328u + 20u);
        if (!avbdGenRefreshJointWgsl<true, true>(jobs, iter, jid, iter.dt, iter.invDtF32))
        {
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        else if ((wf & AVBD_WORK_DISABLED) == 0u)
        {
            const uint jrBase = jobs.genRows + jid * 1240u;
            const uint nbR = pxgArenaU(jrBase + 1180u);
            for (uint r = 0u; r < nbR; ++r)
            {
                const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u && (rf & AVBD_GEN_ROW_DRIVE) == 0u)
                {
                    pxgArenaAtomicExchangeU(jobs.state + 56u, 1u);
                    break;
                }
            }
        }
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenChebyStepLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint mode,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u)
        return;
    const bool hasArti = (jobs.artiIntJointCount > 0u || jobs.artiExtJointCount > 0u || iter.nbActiveArticulations > 0u);
    if (hasArti || pxgArenaU(jobs.state + 52u) == 0u || pxgArenaU(jobs.state + 60u) != 0u)
        return;
    const uint maxIters = avbdGenComputeMaxItersWgsl(jobs, iter);
    if ((mode == 1u && it >= maxIters) || (mode == 2u && (it < 2u || (it + 1u) >= maxIters)))
        return;
    const uint numActive = pxgArenaU(jobs.state + 40u);
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = pxgArenaU(jobs.genActiveBodies + k * 4u);
    const uint lp = iter.livePoses + b * 32u;
    if (mode == 0u)
    {
        const PxgVec3 pp = pxgArenaLdVec3(lp + 0u);
        const PxgQuat qq = pxgArenaLdQuat(lp + 16u);
        pxgArenaStVec3(jobs.genChebyPrevP + b * 12u, pp);
        pxgArenaStVec3(jobs.genChebyPrevPrevP + b * 12u, pp);
        pxgArenaStQuat(jobs.genChebyPrevQ + b * 16u, qq);
        pxgArenaStQuat(jobs.genChebyPrevPrevQ + b * 16u, qq);
    }
    else if (mode == 1u)
    {
        pxgArenaStVec3(jobs.genChebyPrevPrevP + b * 12u, pxgArenaLdVec3(jobs.genChebyPrevP + b * 12u));
        pxgArenaStQuat(jobs.genChebyPrevPrevQ + b * 16u, pxgArenaLdQuat(jobs.genChebyPrevQ + b * 16u));
        pxgArenaStVec3(jobs.genChebyPrevP + b * 12u, pxgArenaLdVec3(lp + 0u));
        pxgArenaStQuat(jobs.genChebyPrevQ + b * 16u, pxgArenaLdQuat(lp + 16u));
    }
    else
    {
        if (pxgArenaU(iter.bodiesCold + b * 112u + 72u) != 0u)
            return;
        const float chebyOmega = avbdGenChebyOmega(it);
        const PxgVec3 pPP = pxgArenaLdVec3(jobs.genChebyPrevPrevP + b * 12u);
        const PxgVec3 pNext = pPP + (pxgArenaLdVec3(lp + 0u) - pPP) * chebyOmega;
        const PxgQuat qPP = pxgArenaLdQuat(jobs.genChebyPrevPrevQ + b * 16u);
        PxgQuat qCur = pxgArenaLdQuat(lp + 16u);
        if (qPP.x * qCur.x + qPP.y * qCur.y + qPP.z * qCur.z + qPP.w * qCur.w < 0.0f)
            qCur = -qCur;
        const PxgQuat qNext = qPP + (qCur - qPP) * chebyOmega;
        const float qMag = sqrt(pxgQuatMagnitudeSquared(qNext));
        if (avbdIsFiniteV3(pNext) && qMag > 1.0e-8f && avbdIsFiniteF(qMag))
        {
            pxgArenaStVec3(lp + 0u, pNext);
            pxgArenaStQuat(lp + 16u, qNext * (1.0f / qMag));
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuGenPrimalColorLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint colorIdx,
    uint isFs,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    if (pxgWgUniformB(isFs == 0u && it >= avbdGenComputeMaxItersWgsl(jobs, iter)))
        return;
    const uint numColors = pxgWgUniform(pxgArenaU(jobs.state + 44u));
    if (colorIdx >= numColors)
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint cBegin = pxgArenaU(jobs.genColorOffsets + colorIdx * 4u);
    const uint cEnd = pxgArenaU(jobs.genColorOffsets + (colorIdx + 1u) * 4u);
    const uint k = cBegin + gid.x * 64u + tid;
    if (k < cEnd)
    {
        const uint bodyId = pxgArenaU(jobs.genColorBodies + k * 4u);
        const float invH2 = iter.invDtF32 * iter.invDtF32;
        const bool ok = (isFs != 0u)
            ? avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2)
            : avbdGenSolvePrimalBodyWgsl<true>(jobs, iter, bodyId, invH2);
        if (!ok)
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenPrimalTailLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint isFs,
    uint it,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    if (pxgWgUniformB(isFs == 0u && it >= avbdGenComputeMaxItersWgsl(jobs, iter)))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint headCols = pxgWgUniform(pxgArenaU(jobs.genColorRoundCounts + 63u * 4u));
    const uint numColors = pxgWgUniform(pxgArenaU(jobs.state + 44u));
    const float invH2 = iter.invDtF32 * iter.invDtF32;
    for (uint c = headCols; c < numColors; ++c)
    {
        const uint cBegin = pxgArenaU(jobs.genColorOffsets + c * 4u);
        const uint cEnd = pxgArenaU(jobs.genColorOffsets + (c + 1u) * 4u);
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
        {
            const uint bodyId = pxgArenaU(jobs.genColorBodies + k * 4u);
            const bool ok = (isFs != 0u)
                ? avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2)
                : avbdGenSolvePrimalBodyWgsl<true>(jobs, iter, bodyId, invH2);
            if (!ok)
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const uint overflowCount = pxgArenaU(jobs.state + 48u);
        for (uint k = 0u; k < overflowCount; ++k)
        {
            const uint bodyId = pxgArenaU(jobs.genOverflowBodies + k * 4u);
            const bool ok = (isFs != 0u)
                ? avbdGenSolvePrimalBodyWgsl<false>(jobs, iter, bodyId, invH2)
                : avbdGenSolvePrimalBodyWgsl<true>(jobs, iter, bodyId, invH2);
            if (!ok)
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenRefreshJointsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint isFs,
    uint it,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    if (pxgWgUniformB(isFs == 0u && it >= avbdGenComputeMaxItersWgsl(jobs, iter)))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint jid = gid.x * 128u + tid;
    if (jid < jobs.count)
    {
        if (isFs == 0u)
        {
            if (!avbdGenRefreshJointWgsl<true, false>(jobs, iter, jid, iter.dt, iter.invDtF32))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
        else if ((pxgArenaU(jobs.work + jid * 328u + 20u) & AVBD_WORK_FS_LOOP) == 0u)
        {
            if (!avbdGenRefreshJointWgsl<false, false>(jobs, iter, jid, iter.dt, iter.invDtF32))
                avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
        }
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenUpdateDualsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint it,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED || pxgArenaU(iter.counters + 60u) != 0u))
        return;
    if (pxgWgUniformB(it >= avbdGenComputeMaxItersWgsl(jobs, iter)))
        return;
    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint gIdx = gid.x * 128u + tid;
    const uint numRows = pxgArenaU(iter.counters + 0u);
    const float invH2 = iter.invDtF32 * iter.invDtF32;
    for (uint r = gIdx; r < numRows; r += totalThreads)
        avbdUpdateDualRowWgsl(r, iter, iter.dt);
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
    {
        if (!avbdGenUpdateJointDualWgsl<true>(jobs, iter, jid, invH2))
            avbdWgFaultOr(AVBD_FAULT_NUMERICAL);
    }
    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuGenCommitLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint jobsPtr,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl jobs = avbdLdProgramWgsl(jobsPtr);
    if (pxgArenaU(jobs.state + 0u) != AVBD_JOINT_MODE_GENERAL_COLORED)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint gIdx = gid.x * 128u + gtid.x;
    if (pxgArenaU(iter.counters + 60u) != 0u)
    {
        if (gIdx == 0u)
            avbdGenReportRejectThread0Wgsl(jobs, iter);
        return;
    }
    for (uint b = gIdx; b < iter.totalBodies; b += totalThreads)
    {
        if (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u && pxgArenaU(iter.bodiesCold + b * 112u + 104u) != 0u)
            avbdGenCommitCoupledBodyVelocityWgsl(iter, b, iter.invDtF32);
    }
    for (uint jid = gIdx; jid < jobs.count; jid += totalThreads)
        avbdGenCommitJointWritebackWgsl(jobs, solverCoreDesc, iter, jid, iter.dt);
}

#endif // PXG_WGSL
#endif // PXG_SOLVER_AVBD_JOINTS_SLANG_H
