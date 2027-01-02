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
// Slang port of CUDA/avbdSolver.cu rigid/contact pipeline (8 kernels):
//   1. avbdGpuClearDestroyedWarmLaunch
//   2. avbdGpuPreIntegrationAllLaunch
//   3. avbdGpuBuildContactsLaunch
//   4. avbdGpuGraphAndColorCoopLaunch
//   5. avbdGpuPrimalDualCoopLaunch
//   6. avbdGpuVelocityPrepareLaunch
//   7. avbdGpuVelocitySolveCoopLaunch
//   8. avbdGpuIntegrateCoreParallelLaunch
//
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL),
// running the 3 cooperative kernels in single-workgroup 256-thread mode.

#ifndef PXG_SOLVER_AVBD_RIGID_SLANG_H
#define PXG_SOLVER_AVBD_RIGID_SLANG_H

static const uint AVBD_GPU_ITERATIONS = 4u;
static const uint AVBD_GPU_MAX_WARM_PER_EDGE = 8u;
static const uint AVBD_GPU_MAX_COLORS = 32u;
static const uint AVBD_GPU_MAX_COLOR_ROUNDS = 64u;
static const float AVBD_GPU_PEN_SCALE_STATIC = 2.0f;
static const uint AVBD_GPU_BLOCK_DIM = 256u;
static const uint AVBD_GPU_PRIMAL_TAIL_MAX = 24u;

static const float AVBD_CONTACT_PENALTY_MIN = 1.0e2f;
static const float AVBD_CONTACT_PENALTY_MAX = 1.0e9f;
static const float AVBD_GAMMA = 0.999f;
static const float AVBD_ALPHA = 0.99f;
static const float AVBD_REG = 1.0e-6f;
static const float AVBD_KERNEL_LDLT_REG = 1.0e-6f;
static const uint AVBD_MATERIAL_MAX_ITERS = 32u;
static const float AVBD_BOUNCE_SOR = 0.5f;

static const uint AVBD_GPU_ROW_SAME_ARMS = 1u << 0;
static const uint AVBD_GPU_ROW_DYNAMIC_PAIR = 1u << 1;
static const uint AVBD_GPU_ROW_ZERO_NORMAL_ARMS = 1u << 2;
static const uint AVBD_GPU_ROW_COUPLED_JOINT = 1u << 3;
static const uint AVBD_GPU_ROW_FS_SELF = 1u << 4;

static const uint AVBD_VEL_SOLVE_NORMAL = 1u << 0;
static const uint AVBD_VEL_SOLVE_TANGENT = 1u << 1;
static const uint AVBD_VEL_DYN_A = 1u << 2;
static const uint AVBD_VEL_DYN_B = 1u << 3;
static const uint AVBD_VEL_LOCK_LIN_A_SHIFT = 4u;
static const uint AVBD_VEL_LOCK_LIN_B_SHIFT = 7u;
static const uint AVBD_VEL_ZERO_SPIN = 1u << 10;
static const uint AVBD_VEL_ISO_SPHERE = 1u << 11;

static const uint AVBD_CTR_NUM_ROWS = 0u;
static const uint AVBD_CTR_TOTAL_CONTACT_BODIES = 1u;
static const uint AVBD_CTR_COLORED_BODIES = 2u;
static const uint AVBD_CTR_NUM_VERTEX_COLORS = 3u;
static const uint AVBD_CTR_OVERFLOW_COUNT = 4u;
static const uint AVBD_CTR_HAS_DYNAMIC_PAIRS = 5u;
static const uint AVBD_CTR_VEL_PENDING = 6u;
static const uint AVBD_CTR_VEL_STATIC_BODY_COUNT = 7u;
static const uint AVBD_CTR_VEL_ACTIVE_DYN_PATCHES = 8u;
static const uint AVBD_CTR_VEL_ACTIVE_DYN_ROWS = 9u;
static const uint AVBD_CTR_VEL_ACTIVE_STATIC_ROWS = 10u;
static const uint AVBD_CTR_VEL_ACTIVE_PARTS = 11u;
static const uint AVBD_CTR_VEL_HEAD_PARTS = 12u;
static const uint AVBD_CTR_PRIMAL_HEAD_COLORS = 13u;
static const uint AVBD_CTR_OVERFLOW = 14u;
static const uint AVBD_CTR_INVALID = 15u;

// Indirect dispatch argument buffer slot indices (each slot = 4 uints = 16 bytes: {gridX, 1, 1, 0}).
static const uint AVBD_IND_COLOR_BASE = 0u;           // 0..31 (AVBD_GPU_MAX_COLORS)
static const uint AVBD_IND_OVERFLOW = 32u;
static const uint AVBD_IND_DUAL = 33u;
static const uint AVBD_IND_CONTACT_BODIES = 34u;
static const uint AVBD_IND_CSR_ROWS = 35u;
static const uint AVBD_IND_COLOR_ACTIVE = 36u;
static const uint AVBD_IND_VEL_STATIC_ONLY = 40u;
static const uint AVBD_IND_VEL_STATIC_MIX = 41u;
static const uint AVBD_IND_VEL_ALL_ROWS = 42u;
static const uint AVBD_IND_VEL_DYN_COMPACT = 43u;
static const uint AVBD_IND_VEL_STATIC_COMPACT = 44u;
static const uint AVBD_IND_VEL_TAIL = 45u;
static const uint AVBD_IND_VEL_PART_BASE = 48u;       // 48..111 (up to 64 active velocity partitions)
static const uint AVBD_IND_VEL_MAX_PARTS = 64u;
static const uint AVBD_MULTIWG_PRIMAL_HEAD_CAP = 8u;
static const uint AVBD_MULTIWG_PRIMAL_TAIL_THRESH = 64u;
static const uint AVBD_MULTIWG_VEL_TAIL_THRESH = 128u;
static const uint AVBD_IND_GEN_COLOR_BASE = 128u;     // 128..159 (32 general/embedded/FS color slots)
static const uint AVBD_IND_GEN_OVERFLOW = 160u;
static const uint AVBD_IND_GEN_ACTIVE = 161u;
static const uint AVBD_IND_GEN_ROWS = 162u;
static const uint AVBD_IND_GEN_COLOR_ACTIVE = 163u;
static const uint AVBD_IND_TOTAL_SLOTS = 192u;

static const uint AVBD_BUCKET_eFALLBACK = 0u;
static const uint AVBD_BUCKET_eCOUNT = 38u;
static const uint AVBD_GEOM_eSPHERE = 0u;

// PxsRigidBodyFlag / DySleepingConfigulation mirrors (prefixed to avoid collisions).
static const uint AVBD_RB_eFROZEN = 1u << 0;
static const uint AVBD_RB_eFREEZE_THIS_FRAME = 1u << 1;
static const uint AVBD_RB_eUNFREEZE_THIS_FRAME = 1u << 2;
static const uint AVBD_RB_eACTIVATE_THIS_FRAME = 1u << 3;
static const uint AVBD_RB_eDEACTIVATE_THIS_FRAME = 1u << 4;
static const uint AVBD_RB_eSPECULATIVE_CCD_GPU = 1u << 6;
static const uint AVBD_RB_eENABLE_GYROSCOPIC_GPU = 1u << 7;
static const uint AVBD_RB_eRETAIN_ACCELERATION_GPU = 1u << 8;
static const uint AVBD_RB_eFIRST_BODY_COPY_GPU = 1u << 9;
static const uint AVBD_RB_eVELOCITY_COPY_GPU = 1u << 10;
static const uint AVBD_RB_eFREE_FLAG_1 = 1u << 11;
static const uint AVBD_RB_eFREE_FLAG_2 = 1u << 12;
static const uint AVBD_RB_eFREE_FLAG_3 = 1u << 13;
static const uint AVBD_RB_eFREE_FLAG_4 = 1u << 14;
static const uint AVBD_RB_eFREE_FLAG_5 = 1u << 15;
static const uint AVBD_RB_eGPU_FLAGS = AVBD_RB_eSPECULATIVE_CCD_GPU | AVBD_RB_eENABLE_GYROSCOPIC_GPU |
    AVBD_RB_eRETAIN_ACCELERATION_GPU | AVBD_RB_eFIRST_BODY_COPY_GPU | AVBD_RB_eVELOCITY_COPY_GPU;
static const uint AVBD_RB_eFREE_FLAGS = AVBD_RB_eFREE_FLAG_1 | AVBD_RB_eFREE_FLAG_2 | AVBD_RB_eFREE_FLAG_3 |
    AVBD_RB_eFREE_FLAG_4 | AVBD_RB_eFREE_FLAG_5;

static const float AVBD_FREEZE_INTERVAL = 1.5f;
static const float AVBD_FREEZE_TOLERANCE = 0.25f;
static const float AVBD_SLEEP_DAMPING = 0.5f;
static const float AVBD_FREEZE_SCALE = 0.1f;

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

// Portable double-float (48-bit significand) for ill-conditioned 2x2 / 6x6 math
// without requiring hardware FP64 (unsupported in WebGPU WGSL).
struct AvbdDf64
{
    float hi;
    float lo;
};

AvbdDf64 avbdDf64(float x)
{
    AvbdDf64 r;
    r.hi = x;
    r.lo = 0.0f;
    return r;
}

AvbdDf64 avbdDf64QuickTwoSum(float a, float b)
{
    AvbdDf64 r;
    const float s = a + b;
    r.hi = s;
    r.lo = b - (s - a);
    return r;
}

AvbdDf64 avbdDf64TwoSum(float a, float b)
{
    AvbdDf64 r;
    const float s = a + b;
    const float v = s - a;
    r.hi = s;
    r.lo = (a - (s - v)) + (b - v);
    return r;
}

AvbdDf64 avbdDf64TwoProd(float a, float b)
{
    AvbdDf64 r;
    const float p = a * b;
    r.hi = p;
    r.lo = fma(a, b, -p);
    return r;
}

AvbdDf64 avbdDf64Add(AvbdDf64 a, AvbdDf64 b)
{
    AvbdDf64 s = avbdDf64TwoSum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return avbdDf64QuickTwoSum(s.hi, s.lo);
}

AvbdDf64 avbdDf64Sub(AvbdDf64 a, AvbdDf64 b)
{
    AvbdDf64 nb;
    nb.hi = -b.hi;
    nb.lo = -b.lo;
    return avbdDf64Add(a, nb);
}

AvbdDf64 avbdDf64Mul(AvbdDf64 a, AvbdDf64 b)
{
    AvbdDf64 p = avbdDf64TwoProd(a.hi, b.hi);
    p.lo += a.hi * b.lo + a.lo * b.hi;
    return avbdDf64QuickTwoSum(p.hi, p.lo);
}

AvbdDf64 avbdDf64Div(AvbdDf64 a, AvbdDf64 b)
{
    const float q1 = a.hi / b.hi;
    const AvbdDf64 r = avbdDf64Sub(a, avbdDf64Mul(b, avbdDf64(q1)));
    const float q2 = r.hi / b.hi;
    return avbdDf64QuickTwoSum(q1, q2);
}

float avbdDf64ToFloat(AvbdDf64 a) { return a.hi + a.lo; }

PxgVec3 avbdTransformPoint(PxgTransform t, PxgVec3 v) { return t.p + pxgQuatRotate(t.q, v); }

bool avbdVec3IsZero(PxgVec3 v) { return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f; }

PxgVec3 avbdMaskLinear3Bit(PxgVec3 v, uint linMask)
{
    return pxgVec3(
        (linMask & 1u) != 0u ? 0.0f : v.x,
        (linMask & 2u) != 0u ? 0.0f : v.y,
        (linMask & 4u) != 0u ? 0.0f : v.z);
}

uint avbdRigidColorPrio(uint x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}

uint avbdRigidColorKeyFromDeg(uint b, uint deg)
{
    return (min(deg, 255u) << 24u) | (avbdRigidColorPrio(b) & 0x00FFFFFFu);
}

PxgQuat avbdQuatFromAxisAngle(float angle, PxgVec3 unitAxis)
{
    const float half = 0.5f * angle;
    const float s = sin(half);
    return pxgQuat(unitAxis.x * s, unitAxis.y * s, unitAxis.z * s, cos(half));
}

void avbdApplyContactPenaltyFloor(inout float rho, float floorVal)
{
    if (avbdIsFiniteF(floorVal) && floorVal > 0.0f && (rho <= AVBD_CONTACT_PENALTY_MIN || rho < floorVal))
        rho = min(AVBD_CONTACT_PENALTY_MAX, floorVal);
}

float avbdProjectCoulomb(float Fn, float mu, inout float Ft0, inout float Ft1)
{
    if (mu <= 0.0f || Fn == 0.0f)
    {
        Ft0 = 0.0f;
        Ft1 = 0.0f;
        return 0.0f;
    }
    const float bound = abs(Fn) * mu;
    const float len = sqrt(Ft0 * Ft0 + Ft1 * Ft1);
    if (len > bound && len > 1.0e-20f)
    {
        const float s = bound / len;
        Ft0 *= s;
        Ft1 *= s;
        return s;
    }
    return 1.0f;
}

void avbdRestoreContactDual(
    inout PxgVec3 force, inout PxgVec3 penalty,
    PxgVec3 oldForce, PxgVec3 oldPenalty, PxgVec3 oldT0, PxgVec3 oldT1,
    PxgVec3 t0, PxgVec3 t1, float mu)
{
    const float warm = AVBD_ALPHA * AVBD_GAMMA;
    penalty.x = max(penalty.x, clamp(oldPenalty.x * AVBD_GAMMA, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MAX));
    penalty.y = max(penalty.y, clamp(oldPenalty.y * AVBD_GAMMA, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MAX));
    penalty.z = max(penalty.z, clamp(oldPenalty.z * AVBD_GAMMA, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MAX));
    const PxgVec3 ft = oldT0 * oldForce.y + oldT1 * oldForce.z;
    force = pxgVec3(min(0.0f, oldForce.x * warm), pxgDot(t0, ft) * warm, pxgDot(t1, ft) * warm);
    avbdProjectCoulomb(force.x, mu, force.y, force.z);
}

float avbdUnilateralContactGradient(float C, float penalty, float lam, float minForce)
{
    if (!(penalty > 0.0f))
        return 0.0f;
    const float shifted = C + lam / penalty;
    if (shifted >= 0.0f)
        return 0.0f;
    const float lower = min(0.0f, minForce);
    const float saturation = lower / penalty;
    if (shifted < saturation)
        return lower;
    return penalty * shifted;
}

float avbdPositionTangents(
    float fn, float mu, float c0, float c1,
    float rho0, float rho1, float lambda0, float lambda1,
    out float f0, out float f1, out bool stick,
    float slidingFriction = PXG_MAX_F32)
{
    f0 = rho0 * c0 + lambda0;
    f1 = rho1 * c1 + lambda1;
    const float bound = abs(fn) * mu;
    stick = (f0 * f0 + f1 * f1) <= bound * bound;
    if (!stick)
        mu = min(mu, slidingFriction);
    return avbdProjectCoulomb(fn, mu, f0, f1);
}

float avbdGrowContactPenalty(float rho, float beta, float residual)
{
    return min(AVBD_CONTACT_PENALTY_MAX, rho + beta * abs(residual));
}

float avbdLiveAxisResponse(
    float invMass, PxgVec3 invInertia, PxgQuat qStart, PxgQuat qLive, PxgVec3 axis, PxgVec3 rLocal)
{
    float w = invMass;
    const PxgVec3 jAng = pxgCross(pxgQuatRotate(qLive, rLocal), axis);
    const PxgVec3 jAngLocal = pxgQuatRotateInv(qStart, jAng);
    w += jAngLocal.x * jAngLocal.x * invInertia.x;
    w += jAngLocal.y * jAngLocal.y * invInertia.y;
    w += jAngLocal.z * jAngLocal.z * invInertia.z;
    return w;
}

// Match Dy::avbdSetTangentMetric with scaled df64 determinant to avoid float32 cancellation/underflow.
bool avbdComputeTangentMetric(float w0, float w1, float w01, out float tangentStep, out PxgVec3 tangentInverse)
{
    tangentStep = 0.0f;
    tangentInverse = pxgVec3Zero();
    if (!(w0 > 0.0f && w1 > 0.0f))
        return false;
    const float diff = w0 - w1;
    const float lipschitz = 0.5f * (w0 + w1 + sqrt(max(0.0f, diff * diff + 4.0f * w01 * w01)));
    if (!(lipschitz > 1.0e-12f))
        return false;
    const float sc = max(max(w0, w1), abs(w01));
    if (sc > 0.0f)
    {
        const float invS = 1.0f / sc;
        const float a = w0 * invS;
        const float b = w1 * invS;
        const float c = w01 * invS;
        const AvbdDf64 det = avbdDf64Sub(avbdDf64TwoProd(a, b), avbdDf64TwoProd(c, c));
        const float detF = avbdDf64ToFloat(det);
        if (detF > 0.0f)
        {
            const AvbdDf64 invDet = avbdDf64Div(avbdDf64(invS), det);
            tangentInverse = pxgVec3(
                avbdDf64ToFloat(avbdDf64Mul(avbdDf64(b), invDet)),
                avbdDf64ToFloat(avbdDf64Mul(avbdDf64(-c), invDet)),
                avbdDf64ToFloat(avbdDf64Mul(avbdDf64(a), invDet)));
        }
    }
    tangentStep = AVBD_BOUNCE_SOR / lipschitz;
    return true;
}

// Match avbdKernelLdlt6InPlace from avbdSolver.cu (fixed AVBD_KERNEL_LDLT_REG = 1e-6f).
bool avbdRigidLdlt6InPlace(inout float h[21], inout float rhs[6], uint lockFlags, out float xOut[6])
{
    for (uint k = 0u; k < 6u; ++k)
        xOut[k] = 0.0f;

    if (lockFlags != 0u)
    {
        const uint locked = lockFlags & 0x3fu;
        for (uint d = 0u; d < 6u; ++d)
        {
            if ((locked & (1u << d)) != 0u)
            {
                for (uint j = 0u; j < 6u; ++j)
                {
                    if (j < d)
                        h[avbdSymIdx(j, d)] = 0.0f;
                    else if (j > d)
                        h[avbdSymIdx(d, j)] = 0.0f;
                }
                h[avbdSymIdx(d, d)] = 1.0f;
                rhs[d] = 0.0f;
            }
        }
    }

    for (uint d = 0u; d < 6u; ++d)
        h[avbdSymIdx(d, d)] += AVBD_REG;

    for (uint i = 0u; i < 6u; ++i)
    {
        for (uint j = i; j < 6u; ++j)
        {
            float sum = h[avbdSymIdx(i, j)];
            for (uint k = 0u; k < i; ++k)
                sum -= h[avbdSymIdx(k, i)] * h[avbdSymIdx(k, j)];
            if (i == j)
            {
                if (sum <= AVBD_KERNEL_LDLT_REG)
                    sum = AVBD_KERNEL_LDLT_REG;
                h[avbdSymIdx(i, i)] = sqrt(sum);
            }
            else
            {
                h[avbdSymIdx(i, j)] = sum / h[avbdSymIdx(i, i)];
            }
        }
    }

    for (uint i = 0u; i < 6u; ++i)
    {
        float sum = rhs[i];
        for (uint k = 0u; k < i; ++k)
            sum -= h[avbdSymIdx(k, i)] * rhs[k];
        rhs[i] = sum / h[avbdSymIdx(i, i)];
    }

    for (int i = 5; i >= 0; --i)
    {
        const uint ui = uint(i);
        float sum = rhs[ui];
        for (uint k = ui + 1u; k < 6u; ++k)
            sum -= h[avbdSymIdx(ui, k)] * xOut[k];
        xOut[ui] = sum / h[avbdSymIdx(ui, ui)];
    }

    for (uint i = 0u; i < 6u; ++i)
    {
        if (!avbdIsFiniteF(xOut[i]))
            return false;
    }
    return true;
}

float avbdComputeNormalKktError(float normalImpulse, float maxNormalImpulse, float gap)
{
    float e = (normalImpulse > 1.0e-8f) ? abs(gap) : max(0.0f, -gap);
    if (normalImpulse >= maxNormalImpulse)
        e = (maxNormalImpulse == 0.0f) ? 0.0f : max(0.0f, gap);
    return e;
}

struct AvbdMaterialResidual
{
    float error;
    float scale;
};

AvbdMaterialResidual avbdMaterialResidualInit()
{
    AvbdMaterialResidual r;
    r.error = 0.0f;
    r.scale = 1.0f;
    return r;
}

void avbdMaterialResidualInclude(inout AvbdMaterialResidual r, float e, float s)
{
    r.error = max(r.error, e);
    r.scale = max(r.scale, s);
}

bool avbdMaterialResidualConverged(AvbdMaterialResidual r)
{
    return r.error <= 1.0e-5f * r.scale;
}

struct AvbdRigidPredOut
{
    PxgVec3 target;
    PxgQuat rotationTarget;
    PxgVec3 velocity;
    PxgVec3 angularVelocity;
    float massInvH2;
    PxgMat33 inertiaWorldInvH2;
};

bool avbdFreeTop(PxgQuat rotation, PxgVec3 inverseInertia, float dt,
    inout PxgQuat outRotationTarget, inout PxgVec3 outAngularVelocity)
{
    if (min(min(inverseInertia.x, inverseInertia.y), inverseInertia.z) <= 0.0f ||
        avbdVec3IsZero(outAngularVelocity))
        return false;
    const PxgVec3 d = inverseInertia;
    const PxgQuat q = avbdQuatNormalized(rotation);
    const PxgVec3 local = pxgQuatRotateInv(q, outAngularVelocity);
    const PxgVec3 start = pxgVec3(local.x / d.x, local.y / d.y, local.z / d.z);
    const float startSq = pxgDot(start, start);
    const float halfDt = 0.5f * dt;
    const PxgVec3 k = pxgVec3(d.z - d.y, d.x - d.z, d.y - d.x) * halfDt;
    PxgVec3 m = start;
    for (uint step = 0u; step < 8u; ++step)
    {
        const PxgVec3 residual = m - start - pxgCross(m, pxgMul(d, m)) * halfDt;
        if (pxgDot(residual, residual) <= 1.0e-12f * startSq)
        {
            const PxgVec3 spin = pxgMul(d, m) * halfDt;
            const PxgQuat endQ = avbdQuatNormalized(q * pxgQuat(spin.x, spin.y, spin.z, 1.0f));
            const PxgVec3 next = pxgQuatRotate(endQ, pxgMul(d, m * 2.0f - start));
            if (!avbdIsFiniteV3(next) || !avbdIsFiniteQuat(endQ))
                return false;
            outRotationTarget = endQ;
            outAngularVelocity = next;
            return true;
        }
        const PxgVec3 x = pxgVec3(1.0f, -k.y * m.z, -k.z * m.y);
        const PxgVec3 y = pxgVec3(-k.x * m.z, 1.0f, -k.z * m.x);
        const PxgVec3 z = pxgVec3(-k.x * m.y, -k.y * m.x, 1.0f);
        const PxgVec3 yz = pxgCross(y, z);
        const float det = pxgDot(x, yz);
        if (abs(det) < 1.0e-7f)
            return false;
        const float invDet = 1.0f / det;
        m = m - pxgVec3(
            pxgDot(yz, residual) * invDet,
            pxgDot(pxgCross(z, x), residual) * invDet,
            pxgDot(pxgCross(x, y), residual) * invDet);
    }
    return false;
}

AvbdRigidPredOut avbdRigidPredict(
    PxgVec3 position, PxgQuat rotation, PxgVec3 velocity, PxgVec3 angularVelocity,
    PxgVec3 inverseInertia, float inverseMass, float accelScale, PxgVec3 gravity, float dt,
    float linearLimitSq = PXG_MAX_F32, float angularLimitSq = PXG_MAX_F32, bool gyroscopic = false)
{
    AvbdRigidPredOut res;
    res.massInvH2 = 0.0f;
    res.inertiaWorldInvH2 = pxgMat33Zero();
    if (inverseMass > 0.0f && dt > 0.0f)
    {
        const float invH2 = 1.0f / (dt * dt);
        res.massInvH2 = invH2 / inverseMass;
        const PxgMat33 worldI = avbdEmbedComputeWorldInertia(inverseInertia, rotation);
        res.inertiaWorldInvH2 = pxgMat33(
            worldI.column0 * invH2,
            worldI.column1 * invH2,
            worldI.column2 * invH2);
    }
    res.velocity = velocity + gravity * (dt * accelScale);
    res.angularVelocity = angularVelocity;
    const float linSq = pxgDot(res.velocity, res.velocity);
    const float angSq = pxgDot(res.angularVelocity, res.angularVelocity);
    if (linSq > linearLimitSq)
        res.velocity = res.velocity * sqrt(linearLimitSq / linSq);
    if (angSq > angularLimitSq)
        res.angularVelocity = res.angularVelocity * sqrt(angularLimitSq / angSq);
    res.target = position + res.velocity * dt;
    if (gyroscopic && inverseMass > 0.0f && dt > 0.0f &&
        avbdFreeTop(rotation, inverseInertia, dt, res.rotationTarget, res.angularVelocity))
    {
        const float nextSq = pxgDot(res.angularVelocity, res.angularVelocity);
        if (nextSq > angularLimitSq)
            res.angularVelocity = res.angularVelocity * sqrt(angularLimitSq / nextSq);
        return res;
    }
    const PxgVec3 halfW = res.angularVelocity * (0.5f * dt);
    const PxgQuat qStep = pxgQuat(halfW.x, halfW.y, halfW.z, 0.0f) * rotation;
    res.rotationTarget = avbdQuatNormalized(rotation + qStep);
    return res;
}

// Match integration.cuh sleepCheck / updateWakeCounter (identical to pxg_solver.slang).
bool avbdSleepCheckCommon(
    inout float4 solverBodyLinVel, inout float4 solverBodyAngVel, PxgAlignedTransform body2World,
    inout float4 freezeThreshWakeSleep, inout float4 sleepLinFreeze, inout float4 sleepAngScale,
    inout uint bodyInternalFlags, inout float4 extLinAccel, inout float4 extAngAccel,
    out float outWakeCounter, out uint outInternalFlags,
    float4 inverseInertia, PxgVec3 linearMotionVel, PxgVec3 angularMotionVel,
    float invertedMass, float dt, bool enableStabilization, bool hasStaticTouch, uint numCountedInteractions)
{
    bool freeze = false;
    const float wakeCounterResetTime = 20.0f * 0.02f;

    float wc = freezeThreshWakeSleep.y;
    uint flags = bodyInternalFlags & (AVBD_RB_eFROZEN | AVBD_RB_eGPU_FLAGS | AVBD_RB_eFREE_FLAGS);
    float freezeCount = sleepLinFreeze.w;
    float accelScale = sleepAngScale.w;

    bool alreadyUpdateWC = false;
    PxgVec3 sleepLinVelAcc = pxgVec3Zero();
    PxgVec3 sleepAngVelAcc = pxgVec3Zero();

    if (enableStabilization)
    {
        const uint maxCountedInteractions = 10u;
        const PxgVec3 inertia = pxgVec3(
            inverseInertia.x > 0.0f ? 1.0f / inverseInertia.x : 1.0f,
            inverseInertia.y > 0.0f ? 1.0f / inverseInertia.y : 1.0f,
            inverseInertia.z > 0.0f ? 1.0f / inverseInertia.z : 1.0f);
        sleepLinVelAcc = linearMotionVel;
        sleepAngVelAcc = angularMotionVel;

        const uint clusterFactor = min(numCountedInteractions, maxCountedInteractions);
        const float invMass = (invertedMass == 0.0f) ? 1.0f : invertedMass;

        const float angular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
        const float linear = pxgDot(sleepLinVelAcc, sleepLinVelAcc);
        const float frameNormalizedEnergy = 0.5f * (angular + linear);

        const float cf = hasStaticTouch ? float(clusterFactor) : 0.0f;
        const float freezeThresh = cf * freezeThreshWakeSleep.x;
        freezeCount = max(freezeCount - dt, 0.0f);

        bool settled = true;
        accelScale = min(1.0f, accelScale + dt);

        if (frameNormalizedEnergy >= freezeThresh)
        {
            settled = false;
            freezeCount = AVBD_FREEZE_INTERVAL;
        }
        if (!hasStaticTouch)
        {
            accelScale = 1.0f;
            settled = false;
        }
        if (settled)
        {
            if (cf > 1.0f)
            {
                const float d = 1.0f - (AVBD_SLEEP_DAMPING * dt);
                solverBodyLinVel = solverBodyLinVel * d;
                solverBodyAngVel = solverBodyAngVel * d;
                accelScale = accelScale * 0.75f + 0.25f * AVBD_FREEZE_SCALE;
            }
            freeze = (freezeCount == 0.0f) &&
                (frameNormalizedEnergy < (freezeThreshWakeSleep.x * AVBD_FREEZE_TOLERANCE));
        }

        if (freeze)
        {
            const bool wasNotFrozen = (flags & AVBD_RB_eFROZEN) == 0u;
            flags |= AVBD_RB_eFROZEN;
            if (wasNotFrozen)
                flags |= AVBD_RB_eFREEZE_THIS_FRAME;
        }
        else
        {
            const bool wasFrozen = (flags & AVBD_RB_eFROZEN) != 0u;
            flags &= AVBD_RB_eGPU_FLAGS | AVBD_RB_eFREE_FLAGS;
            if (wasFrozen)
                flags |= AVBD_RB_eUNFREEZE_THIS_FRAME;
        }

        if (wc < wakeCounterResetTime * 0.5f || wc < dt)
        {
            sleepLinVelAcc.x += sleepLinFreeze.x;
            sleepLinVelAcc.y += sleepLinFreeze.y;
            sleepLinVelAcc.z += sleepLinFreeze.z;
            sleepAngVelAcc.x += sleepAngScale.x;
            sleepAngVelAcc.y += sleepAngScale.y;
            sleepAngVelAcc.z += sleepAngScale.z;

            const float sleepThreshold = freezeThreshWakeSleep.z;
            if (frameNormalizedEnergy >= sleepThreshold)
            {
                const float sleepAngular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
                const float sleepLinear = pxgDot(sleepLinVelAcc, sleepLinVelAcc);
                const float normalizedEnergy = 0.5f * (sleepAngular + sleepLinear);
                const float sleepClusterFactor = float(clusterFactor) + 1.0f;
                const float threshold = sleepClusterFactor * sleepThreshold;

                if (normalizedEnergy >= threshold)
                {
                    sleepAngVelAcc = pxgVec3Zero();
                    sleepLinVelAcc = pxgVec3Zero();
                    const float factor = (sleepThreshold == 0.0f) ? 2.0f : min(normalizedEnergy / threshold, 2.0f);
                    const float oldWc = wc;
                    wc = factor * 0.5f * wakeCounterResetTime + dt * (sleepClusterFactor - 1.0f);
                    if (oldWc == 0.0f)
                        flags |= AVBD_RB_eACTIVATE_THIS_FRAME;
                    alreadyUpdateWC = true;
                }
            }
        }
    }
    else
    {
        if (wc < wakeCounterResetTime * 0.5f || wc < dt)
        {
            const PxgVec3 inertia = pxgVec3(
                inverseInertia.x > 0.0f ? 1.0f / inverseInertia.x : 1.0f,
                inverseInertia.y > 0.0f ? 1.0f / inverseInertia.y : 1.0f,
                inverseInertia.z > 0.0f ? 1.0f / inverseInertia.z : 1.0f);
            sleepLinVelAcc = linearMotionVel;
            sleepAngVelAcc = pxgAlignedQuatRotateInv(body2World.q, angularMotionVel);
            sleepLinVelAcc.x += sleepLinFreeze.x;
            sleepLinVelAcc.y += sleepLinFreeze.y;
            sleepLinVelAcc.z += sleepLinFreeze.z;
            sleepAngVelAcc.x += sleepAngScale.x;
            sleepAngVelAcc.y += sleepAngScale.y;
            sleepAngVelAcc.z += sleepAngScale.z;

            const float invMass = (invertedMass == 0.0f) ? 1.0f : invertedMass;
            const float angular = pxgDot(pxgMul(sleepAngVelAcc, sleepAngVelAcc), inertia) * invMass;
            const float linear = pxgDot(sleepLinVelAcc, sleepLinVelAcc);
            const float normalizedEnergy = 0.5f * (angular + linear);
            const float clusterFactor = float(1u + numCountedInteractions);
            const float sleepThreshold = freezeThreshWakeSleep.z;
            const float threshold = clusterFactor * sleepThreshold;

            if (normalizedEnergy >= threshold)
            {
                sleepLinVelAcc = pxgVec3Zero();
                sleepAngVelAcc = pxgVec3Zero();
                const float factor = (threshold == 0.0f) ? 2.0f : min(normalizedEnergy / threshold, 2.0f);
                const float oldWc = wc;
                wc = factor * 0.5f * wakeCounterResetTime + dt * (clusterFactor - 1.0f);
                if (oldWc == 0.0f)
                    flags |= AVBD_RB_eACTIVATE_THIS_FRAME;
                alreadyUpdateWC = true;
            }
        }
    }

    if (!alreadyUpdateWC)
        wc = max(wc - dt, 0.0f);

    if (wc == 0.0f)
    {
        flags |= AVBD_RB_eDEACTIVATE_THIS_FRAME;
        sleepLinVelAcc = pxgVec3Zero();
        sleepAngVelAcc = pxgVec3Zero();
    }

    bodyInternalFlags = flags;
    freezeThreshWakeSleep.y = wc;
    sleepLinFreeze = float4(sleepLinVelAcc.x, sleepLinVelAcc.y, sleepLinVelAcc.z, freezeCount);
    sleepAngScale = float4(sleepAngVelAcc.x, sleepAngVelAcc.y, sleepAngVelAcc.z, accelScale);

    if ((flags & AVBD_RB_eRETAIN_ACCELERATION_GPU) == 0u)
    {
        extLinAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
        extAngAccel = float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

    outWakeCounter = wc;
    outInternalFlags = flags;
    return freeze;
}

struct AvbdVelIsoTangentVal
{
    PxgVec3 t0;
    float friction;
    float tangentStep;
    float invTangentStep;
    float armA;
    float armB;
    float armInvIA;
    float armInvIB;
    float normalRespT0;
    float normalRespT1;
};

// Shared 2 KB workgroup scratch for 256-thread rigid cooperative kernels.
groupshared uint gAvbdRigidShRow[256];
groupshared uint gAvbdRigidShContact[256];

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

AvbdVelIsoTangentVal avbdUnpackIsoSpv(AvbdGpuVelNormalAngRO a)
{
    AvbdVelIsoTangentVal r;
    r.t0 = a.armA;
    r.friction = a.armB.x;
    r.tangentStep = a.armB.y;
    r.invTangentStep = a.armB.z;
    r.armA = a.spin0A.x;
    r.armB = a.spin0A.y;
    r.armInvIA = a.spin0A.z;
    r.armInvIB = a.spin0B.x;
    r.normalRespT0 = a.spin0B.y;
    r.normalRespT1 = a.spin0B.z;
    return r;
}

AvbdGpuVelNormalAngRO avbdPackIsoSpv(AvbdVelIsoTangentVal r)
{
    AvbdGpuVelNormalAngRO a;
    a.armA = r.t0;
    a.armB = pxgVec3(r.friction, r.tangentStep, r.invTangentStep);
    a.spin0A = pxgVec3(r.armA, r.armB, r.armInvIA);
    a.spin0B = pxgVec3(r.armInvIB, r.normalRespT0, r.normalRespT1);
    return a;
}

PxgVec3 avbdRowCoordinatesSpv(AvbdGpuLivePose* livePoses, AvbdGpuRowPrimal row, PxgVec3 t1)
{
    PxgVec3 np0, np1;
    const uint b0 = row.bodyA;
    const uint b1 = row.bodyB;
    if ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
    {
        np0 = (b0 != AVBD_EMBED_MAX_U32 && b0 != 0u) ? livePoses[b0].p : row.normalArmA;
        np1 = (b1 != AVBD_EMBED_MAX_U32 && b1 != 0u) ? livePoses[b1].p : row.normalArmB;
    }
    else
    {
        if (b0 != AVBD_EMBED_MAX_U32)
        {
            const AvbdGpuLivePose lp0 = livePoses[b0];
            np0 = lp0.p + pxgQuatRotate(lp0.q, row.normalArmA);
        }
        else
            np0 = row.normalArmA;

        if (b1 != AVBD_EMBED_MAX_U32)
        {
            const AvbdGpuLivePose lp1 = livePoses[b1];
            np1 = lp1.p + pxgQuatRotate(lp1.q, row.normalArmB);
        }
        else
            np1 = row.normalArmB;
    }

    if ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
    {
        const PxgVec3 diff = np0 - np1;
        return pxgVec3(
            pxgDot(row.n, diff) + row.normalBias,
            pxgDot(row.t0, diff) + row.tangentBias0,
            pxgDot(t1, diff) + row.tangentBias1);
    }

    PxgVec3 tp0 = row.tangentArmA;
    PxgVec3 tp1 = row.tangentArmB;
    if (b0 != AVBD_EMBED_MAX_U32)
    {
        const AvbdGpuLivePose lp0 = livePoses[b0];
        tp0 = lp0.p + pxgQuatRotate(lp0.q, tp0);
    }
    if (b1 != AVBD_EMBED_MAX_U32)
    {
        const AvbdGpuLivePose lp1 = livePoses[b1];
        tp1 = lp1.p + pxgQuatRotate(lp1.q, tp1);
    }
    const PxgVec3 tDiff = tp0 - tp1;
    return pxgVec3(
        pxgDot(row.n, np0 - np1) + row.normalBias,
        pxgDot(row.t0, tDiff) + row.tangentBias0,
        pxgDot(t1, tDiff) + row.tangentBias1);
}

PxgVec3 avbdRowForceSpv(AvbdGpuRowPrimal row, AvbdGpuDual dual, PxgVec3 c, out bool stick)
{
    PxgVec3 f;
    f.x = avbdUnilateralContactGradient(c.x, dual.penalty.x, dual.force.x, row.minForce);
    if (row.friction > 0.0f)
    {
        avbdPositionTangents(f.x, row.friction, c.y, c.z, dual.penalty.y, dual.penalty.z,
            dual.force.y, dual.force.z, f.y, f.z, stick, row.slidingFriction);
    }
    else
    {
        f.y = 0.0f;
        f.z = 0.0f;
        stick = false;
    }
    return f;
}

float avbdRowMobilityColdSpv(
    AvbdGpuBodyCold* bodiesCold, AvbdGpuLivePose* livePoses,
    AvbdGpuRowPrimal row, PxgVec3 axisVec, bool useTangentArm)
{
    float w = 0.0f;
    for (uint side = 0u; side < 2u; ++side)
    {
        const uint b = (side != 0u) ? row.bodyB : row.bodyA;
        if (b == AVBD_EMBED_MAX_U32)
            continue;
        const AvbdGpuLivePose lp = livePoses[b];
        if (lp.isDynamic == 0u)
            continue;
        const AvbdGpuBodyCold body = bodiesCold[b];
        const PxgVec3 arm = useTangentArm
            ? ((side != 0u) ? row.tangentArmB : row.tangentArmA)
            : ((side != 0u) ? row.normalArmB : row.normalArmA);
        w += avbdLiveAxisResponse(body.invMass, body.invInertia, body.startPose.q, lp.q, axisVec, arm);
    }
    return (avbdIsFiniteF(w) && w > 1.0e-12f) ? w : 0.0f;
}

void avbdConditionRowTangentsSpv(
    AvbdGpuBodyCold* bodiesCold, AvbdGpuLivePose* livePoses,
    AvbdGpuRowPrimal row, PxgVec3 t1, float dt, inout AvbdGpuDual dual)
{
    const float w0 = avbdRowMobilityColdSpv(bodiesCold, livePoses, row, row.t0, true);
    const float w1 = avbdRowMobilityColdSpv(bodiesCold, livePoses, row, t1, true);
    if (w0 > 0.0f && w1 > 0.0f && dt > 0.0f)
    {
        const float scale = AVBD_CONTACT_CONDITIONING * (1.0f / (dt * dt));
        avbdApplyContactPenaltyFloor(dual.penalty.y, scale / w0);
        avbdApplyContactPenaltyFloor(dual.penalty.z, scale / w1);
    }
}

void avbdAccumPrimalRow3Spv(inout float h[21], inout float rhs[6], PxgVec3 v, float pen, float fAxis)
{
    rhs[0] -= v.x * fAxis;
    rhs[1] -= v.y * fAxis;
    rhs[2] -= v.z * fAxis;
    const float p0 = pen * v.x;
    const float p1 = pen * v.y;
    const float p2 = pen * v.z;
    h[avbdSymIdx(0u, 0u)] += p0 * v.x;
    h[avbdSymIdx(0u, 1u)] += p0 * v.y;
    h[avbdSymIdx(0u, 2u)] += p0 * v.z;
    h[avbdSymIdx(1u, 1u)] += p1 * v.y;
    h[avbdSymIdx(1u, 2u)] += p1 * v.z;
    h[avbdSymIdx(2u, 2u)] += p2 * v.z;
}

void avbdAccumPrimalRow6Spv(inout float h[21], inout float rhs[6], PxgVec3 v, PxgVec3 arm, float pen, float fAxis)
{
    const PxgVec3 w = pxgCross(arm, v);
    const float j[6] = { v.x, v.y, v.z, w.x, w.y, w.z };
    for (uint a = 0u; a < 6u; ++a)
    {
        rhs[a] -= j[a] * fAxis;
        const float penJa = pen * j[a];
        for (uint k = a; k < 6u; ++k)
            h[avbdSymIdx(a, k)] += penJa * j[k];
    }
}

void avbdAccumPrimalContactRowSpv(
    uint b, PxgTransform pose, AvbdGpuLivePose* poses, AvbdIterativeSolveData* iter,
    uint rowIdx, inout float h[21], inout float rhs[6])
{
    const AvbdGpuRowPrimal row = iter->rowsPrimal[rowIdx];
    const AvbdGpuDual dual = iter->duals[rowIdx];
    const bool side = (row.bodyB == b);
    const uint other = side ? row.bodyA : row.bodyB;
    const bool zeroNArms = (row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u;
    const bool sameArms = (row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u;
    const bool hasFriction = (row.friction > 0.0f);
    const PxgVec3 t1 = hasFriction ? pxgCross(row.n, row.t0) : pxgVec3Zero();

    AvbdGpuLivePose otherPose;
    otherPose.p = pxgVec3Zero(); otherPose.isDynamic = 0u; otherPose.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    const bool hasOther = (other != AVBD_EMBED_MAX_U32);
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
    PxgVec3 c = pxgVec3(pxgDot(row.n, nDiff) + row.normalBias, 0.0f, 0.0f);
    if (hasFriction)
    {
        if (sameArms)
        {
            c.y = pxgDot(row.t0, nDiff) + row.tangentBias0;
            c.z = pxgDot(t1, nDiff) + row.tangentBias1;
        }
        else
        {
            tangentArm = pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
            const PxgVec3 myTPt = pose.p + tangentArm;
            const PxgVec3 otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
            const PxgVec3 otherTPt = hasOther ? (otherPose.p + pxgQuatRotate(otherPose.q, otherLocalTArm)) : otherLocalTArm;
            const PxgVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
            c.y = pxgDot(row.t0, tDiff) + row.tangentBias0;
            c.z = pxgDot(t1, tDiff) + row.tangentBias1;
        }
    }

    bool stick = false;
    const PxgVec3 f = avbdRowForceSpv(row, dual, c, stick);
    const PxgVec3 vn = side ? -row.n : row.n;
    if (!(f.x < 0.0f))
    {
        if (c.x + pxgDot(vn, iter->bodiesPrimal[b].target - pose.p) > 0.0f)
            return;
        if (zeroNArms)
            avbdAccumPrimalRow3Spv(h, rhs, vn, dual.penalty.x, 0.0f);
        else
            avbdAccumPrimalRow6Spv(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
        return;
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

void avbdSolvePrimalBodySpv(uint b, AvbdGpuLivePose* poses, AvbdIterativeSolveData* iter)
{
    if (iter->bodiesCold[b].pairLane != 0u)
        return;
    const uint begin = iter->bodyOffsets[b];
    const uint end = iter->bodyOffsets[b + 1u];
    const uint sCnt = (uint64_t(iter->softCouplingRows) != 0ull && uint64_t(iter->softCouplingCounts) != 0ull)
        ? iter->softCouplingCounts[b] : 0u;
    const uint pCnt = avbdParticleWrenchCountSpv(iter, b);
    if (begin == end && sCnt == 0u && pCnt == 0u)
        return;

    const AvbdGpuLivePose lp = poses[b];
    const AvbdGpuBodyPrimal bp = iter->bodiesPrimal[b];
    PxgTransform pose;
    pose.p = lp.p;
    pose.q = lp.q;

    const PxgMat33 inertiaWorldInvH2 = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));

    const AvbdEmbedRotPotential rot = avbdEmbedRotationInertialPotential(bp.rotationTarget, pose.q, inertiaWorldInvH2);

    float h[21];
    for (uint i = 0u; i < 21u; ++i)
        h[i] = 0.0f;
    float rhs[6];
    const PxgVec3 linear = (pose.p - bp.target) * bp.massInvH2;
    rhs[0] = -linear.x;
    rhs[1] = -linear.y;
    rhs[2] = -linear.z;
    rhs[3] = -rot.gradient.x;
    rhs[4] = -rot.gradient.y;
    rhs[5] = -rot.gradient.z;
    h[avbdSymIdx(0u, 0u)] = bp.massInvH2;
    h[avbdSymIdx(1u, 1u)] = bp.massInvH2;
    h[avbdSymIdx(2u, 2u)] = bp.massInvH2;
    h[avbdSymIdx(3u, 3u)] = rot.gn00;
    h[avbdSymIdx(3u, 4u)] = rot.gn01;
    h[avbdSymIdx(3u, 5u)] = rot.gn02;
    h[avbdSymIdx(4u, 4u)] = rot.gn11;
    h[avbdSymIdx(4u, 5u)] = rot.gn12;
    h[avbdSymIdx(5u, 5u)] = rot.gn22;

    for (uint slot = begin; slot < end; ++slot)
        avbdAccumPrimalContactRowSpv(b, pose, poses, iter, iter->bodyRowIndices[slot], h, rhs);

    if (sCnt != 0u)
    {
        float dummyEnergy = 0.0f;
        avbdSoftGatherOnRigidSpv(iter, b, pose, h, rhs, false, false, dummyEnergy);
    }
    if (pCnt != 0u)
    {
        float dummyEnergy = 0.0f;
        avbdParticleGatherOnRigidSpv(iter, b, pose, h, rhs, false, false, dummyEnergy);
    }

    float x[6];
    if (!avbdRigidLdlt6InPlace(h, rhs, bp.lockFlags, x))
    {
        uint prev = 0u;
        InterlockedOr(iter->counters->words[AVBD_CTR_INVALID], 1u, prev);
        return;
    }
    avbdEmbedApplyDelta(pose, pxgVec3(x[0], x[1], x[2]), pxgVec3(x[3], x[4], x[5]));
    if (!avbdTransformIsFinite(pose))
    {
        uint prev = 0u;
        InterlockedOr(iter->counters->words[AVBD_CTR_INVALID], 1u, prev);
        return;
    }
    poses[b].p = pose.p;
    poses[b].q = pose.q;
}

float avbdUpdateDualRowSpv(uint r, AvbdGpuLivePose* poses, AvbdIterativeSolveData* iter, float dt)
{
    const AvbdGpuRowPrimal row = iter->rowsPrimal[r];
    AvbdGpuDual dual = iter->duals[r];
    const PxgVec3 t1 = pxgCross(row.n, row.t0);
    const PxgVec3 c = avbdRowCoordinatesSpv(poses, row, t1);
    bool stick = false;
    const PxgVec3 f = avbdRowForceSpv(row, dual, c, stick);
    const bool newlyLoaded = (f.x < 0.0f && dual.force.x >= 0.0f);

    if (f.x < 0.0f)
        dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, iter->beta, c.x);
    if (stick)
    {
        dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, iter->beta, c.y);
        dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, iter->beta, c.z);
    }
    if (newlyLoaded)
        avbdConditionRowTangentsSpv(iter->bodiesCold, poses, row, t1, dt, dual);

    dual.force = f;
    dual.stick = stick ? 1u : 0u;
    if (!avbdIsFiniteV3(c) || !avbdIsFiniteV3(f) || !avbdIsFiniteV3(dual.penalty))
    {
        uint prev = 0u;
        InterlockedOr(iter->counters->words[AVBD_CTR_INVALID], 1u, prev);
    }
    iter->duals[r] = dual;
    return c.x;
}

void avbdVisitVelNormalSpv(
    AvbdVelocityPair* velocities,
    AvbdGpuVelNormalCoreRO roCore,
    AvbdGpuVelNormalAngRO* angArr,
    uint rowIdx,
    inout AvbdGpuVelStateRW st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint* velEpoch,
    uint sweepTag,
    bool checkOnly,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    if ((flags & AVBD_VEL_SOLVE_NORMAL) == 0u)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;

    if ((flags & AVBD_VEL_ZERO_SPIN) != 0u)
    {
        const PxgVec3 vLinA = (b0 != AVBD_EMBED_MAX_U32) ? velocities[b0].linear : pxgVec3Zero();
        const PxgVec3 vLinB = (b1 != AVBD_EMBED_MAX_U32) ? velocities[b1].linear : pxgVec3Zero();
        const float gap = pxgDot(roCore.n, vLinA - vLinB) - roCore.normalTarget;
        if (checkOnly || trackDirty)
        {
            const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
            const float s = max(abs(gap), abs(roCore.normalTarget));
            if (checkOnly)
            {
                avbdMaterialResidualInclude(res, e, s);
                return;
            }
            if (e > 1.0e-5f * max(1.0f, s))
                dirtyFlag = true;
        }

        const float oldN = st.normalImpulse;
        const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
        st.normalImpulse = newN;
        const float dN = newN - oldN;
        if (abs(dN) < 1.0e-12f)
            return;

        const PxgVec3 impulse = roCore.n * dN;
        if (dynA)
        {
            velocities[b0].linear = vLinA + avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
            if (uint64_t(velEpoch) != 0ull)
                velEpoch[b0] = sweepTag;
        }
        if (dynB)
        {
            velocities[b1].linear = vLinB - avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
            if (uint64_t(velEpoch) != 0ull)
                velEpoch[b1] = sweepTag;
        }
        return;
    }

    const AvbdGpuVelNormalAngRO roAng = angArr[rowIdx];
    AvbdVelocityPair vA;
    vA.linear = pxgVec3Zero();
    vA.angular = pxgVec3Zero();
    if (b0 != AVBD_EMBED_MAX_U32)
        vA = velocities[b0];
    AvbdVelocityPair vB;
    vB.linear = pxgVec3Zero();
    vB.angular = pxgVec3Zero();
    if (b1 != AVBD_EMBED_MAX_U32)
        vB = velocities[b1];

    PxgVec3 relative = pxgVec3Zero();
    if (b0 != AVBD_EMBED_MAX_U32)
        relative = relative + (vA.linear + pxgCross(vA.angular, roAng.armA));
    if (b1 != AVBD_EMBED_MAX_U32)
        relative = relative - (vB.linear + pxgCross(vB.angular, roAng.armB));

    const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
    if (checkOnly || trackDirty)
    {
        const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
        const float s = max(abs(gap), abs(roCore.normalTarget));
        if (checkOnly)
        {
            avbdMaterialResidualInclude(res, e, s);
            return;
        }
        if (e > 1.0e-5f * max(1.0f, s))
            dirtyFlag = true;
    }

    const float oldN = st.normalImpulse;
    const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
    st.normalImpulse = newN;
    const float dN = newN - oldN;
    if (abs(dN) < 1.0e-12f)
        return;

    const PxgVec3 impulse = roCore.n * dN;
    if (dynA)
    {
        vA.linear = vA.linear + avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
        vA.angular = vA.angular + roAng.spin0A * dN;
        velocities[b0] = vA;
        if (uint64_t(velEpoch) != 0ull)
            velEpoch[b0] = sweepTag;
    }
    if (dynB)
    {
        vB.linear = vB.linear - avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
        vB.angular = vB.angular - roAng.spin0B * dN;
        velocities[b1] = vB;
        if (uint64_t(velEpoch) != 0ull)
            velEpoch[b1] = sweepTag;
    }
}

// mode: 0 = FullReplay, 1 = FullUpdateFriction, 2 = FullCheckFriction
void avbdVisitVelFullSpv(
    AvbdVelocityPair* velocities,
    AvbdGpuVelNormalCoreRO roCore,
    AvbdGpuVelNormalAngRO roAng,
    AvbdGpuVelTangentRO roT,
    inout AvbdGpuVelStateRW st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint* velEpoch,
    uint sweepTag,
    uint mode,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    const bool solveN = (flags & AVBD_VEL_SOLVE_NORMAL) != 0u;
    const bool solveT = (flags & AVBD_VEL_SOLVE_TANGENT) != 0u;
    if (!solveN && !solveT)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;
    AvbdVelocityPair vA;
    vA.linear = pxgVec3Zero();
    vA.angular = pxgVec3Zero();
    if (b0 != AVBD_EMBED_MAX_U32)
        vA = velocities[b0];
    AvbdVelocityPair vB;
    vB.linear = pxgVec3Zero();
    vB.angular = pxgVec3Zero();
    if (b1 != AVBD_EMBED_MAX_U32)
        vB = velocities[b1];

    const PxgVec3 t1 = pxgCross(roCore.n, roT.t0);
    PxgVec3 change = pxgVec3Zero();

    if (mode == 0u)
    {
        change.x = st.normalImpulse;
        change.y = st.tangentImpulse0;
        change.z = st.tangentImpulse1;
    }
    else
    {
        PxgVec3 relative = pxgVec3Zero();
        if (b0 != AVBD_EMBED_MAX_U32)
            relative = relative + (vA.linear + pxgCross(vA.angular, roAng.armA));
        if (b1 != AVBD_EMBED_MAX_U32)
            relative = relative - (vB.linear + pxgCross(vB.angular, roAng.armB));

        if (mode == 2u)
        {
            if (solveN)
            {
                const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                avbdMaterialResidualInclude(res, e, max(abs(gap), abs(roCore.normalTarget)));
            }
            if (solveT)
            {
                const float vt0 = pxgDot(relative, roT.t0);
                const float vt1 = pxgDot(relative, t1);
                float j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
                float j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
                bool stick = false;
                if (roT.slidingFriction < roT.friction && roT.tangentInverse.x > 0.0f)
                {
                    const PxgVec3 inv = roT.tangentInverse;
                    const float a = st.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
                    const float b = st.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
                    const float radius = st.normalImpulse * roT.friction;
                    const float maxAB = max(abs(a), abs(b));
                    if (avbdIsFiniteF(a) && avbdIsFiniteF(b) && radius > 0.0f && maxAB <= radius)
                    {
                        const float na = a / radius;
                        const float nb = b / radius;
                        stick = (na * na + nb * nb) <= 1.0f;
                        if (stick)
                        {
                            j0 = a;
                            j1 = b;
                        }
                    }
                }
                if (!stick)
                    avbdProjectCoulomb(st.normalImpulse, roT.slidingFriction, j0, j1);
                const float d0 = j0 - st.tangentImpulse0;
                const float d1 = j1 - st.tangentImpulse1;
                avbdMaterialResidualInclude(res, sqrt(d0 * d0 + d1 * d1) / roT.tangentStep, sqrt(vt0 * vt0 + vt1 * vt1));
            }
            return;
        }

        if (solveN)
        {
            const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
            if (trackDirty)
            {
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                const float s = max(abs(gap), abs(roCore.normalTarget));
                if (e > 1.0e-5f * max(1.0f, s))
                    dirtyFlag = true;
            }
            const float oldN = st.normalImpulse;
            const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
            st.normalImpulse = newN;
            const float dN = newN - oldN;
            if (abs(dN) >= 1.0e-12f)
            {
                change.x = dN;
                relative = relative + roT.normalResponse * dN;
            }
        }
        if (solveT)
        {
            const float vt0 = pxgDot(relative, roT.t0);
            const float vt1 = pxgDot(relative, t1);
            float j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
            float j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
            bool stick = false;
            if (roT.tangentInverse.x > 0.0f)
            {
                const PxgVec3 inv = roT.tangentInverse;
                const float a = st.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
                const float b = st.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
                const float radius = st.normalImpulse * roT.friction;
                const float maxAB = max(abs(a), abs(b));
                if (avbdIsFiniteF(a) && avbdIsFiniteF(b) && radius > 0.0f && maxAB <= radius)
                {
                    const float na = a / radius;
                    const float nb = b / radius;
                    stick = (na * na + nb * nb) <= 1.0f;
                    if (stick)
                    {
                        j0 = a;
                        j1 = b;
                    }
                }
            }
            if (!stick)
                avbdProjectCoulomb(st.normalImpulse, roT.slidingFriction, j0, j1);
            const float d0 = j0 - st.tangentImpulse0;
            const float d1 = j1 - st.tangentImpulse1;
            if (trackDirty)
            {
                const float stepSq = roT.tangentStep * roT.tangentStep;
                if ((d0 * d0 + d1 * d1) > 1.0e-10f * stepSq * max(1.0f, vt0 * vt0 + vt1 * vt1))
                    dirtyFlag = true;
            }
            if (abs(d0) >= 1.0e-12f)
                change.y = d0;
            if (abs(d1) >= 1.0e-12f)
                change.z = d1;
            st.tangentImpulse0 = j0;
            st.tangentImpulse1 = j1;
        }
    }

    if (avbdVec3IsZero(change))
        return;

    const PxgVec3 impulse = roCore.n * change.x + roT.t0 * change.y + t1 * change.z;
    if (dynA)
    {
        const PxgVec3 dv = avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
        const PxgVec3 dw = roAng.spin0A * change.x + roT.spin1A * change.y + roT.spin2A * change.z;
        vA.linear = vA.linear + dv;
        vA.angular = vA.angular + dw;
        velocities[b0] = vA;
        if (uint64_t(velEpoch) != 0ull && mode != 0u)
            velEpoch[b0] = sweepTag;
    }
    if (dynB)
    {
        const PxgVec3 dv = avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
        const PxgVec3 dw = roAng.spin0B * change.x + roT.spin1B * change.y + roT.spin2B * change.z;
        vB.linear = vB.linear - dv;
        vB.angular = vB.angular - dw;
        velocities[b1] = vB;
        if (uint64_t(velEpoch) != 0ull && mode != 0u)
            velEpoch[b1] = sweepTag;
    }
}

void avbdVisitVelIsoSphereSpv(
    AvbdVelocityPair* velocities,
    AvbdGpuVelNormalCoreRO roCore,
    AvbdVelIsoTangentVal roIso,
    inout AvbdGpuVelStateRW st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint* velEpoch,
    uint sweepTag,
    uint mode,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    const bool solveN = (flags & AVBD_VEL_SOLVE_NORMAL) != 0u;
    const bool solveT = (flags & AVBD_VEL_SOLVE_TANGENT) != 0u;
    if (!solveN && !solveT)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;
    AvbdVelocityPair vA;
    vA.linear = pxgVec3Zero();
    vA.angular = pxgVec3Zero();
    if (b0 != AVBD_EMBED_MAX_U32 && b0 != 0u)
        vA = velocities[b0];
    AvbdVelocityPair vB;
    vB.linear = pxgVec3Zero();
    vB.angular = pxgVec3Zero();
    if (b1 != AVBD_EMBED_MAX_U32 && b1 != 0u)
        vB = velocities[b1];

    const PxgVec3 t1 = pxgCross(roCore.n, roIso.t0);
    PxgVec3 change = pxgVec3Zero();

    if (mode == 0u)
    {
        change.x = st.normalImpulse;
        change.y = st.tangentImpulse0;
        change.z = st.tangentImpulse1;
    }
    else
    {
        const PxgVec3 linRel = vA.linear - vB.linear;
        float vt0 = pxgDot(linRel, roIso.t0) + roIso.armA * pxgDot(vA.angular, t1) - roIso.armB * pxgDot(vB.angular, t1);
        float vt1 = pxgDot(linRel, t1) - roIso.armA * pxgDot(vA.angular, roIso.t0) + roIso.armB * pxgDot(vB.angular, roIso.t0);

        if (mode == 2u)
        {
            if (solveN)
            {
                const float gap = pxgDot(linRel, roCore.n) - roCore.normalTarget;
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                avbdMaterialResidualInclude(res, e, max(abs(gap), abs(roCore.normalTarget)));
            }
            if (solveT)
            {
                float j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
                float j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
                avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
                const float d0 = j0 - st.tangentImpulse0;
                const float d1 = j1 - st.tangentImpulse1;
                avbdMaterialResidualInclude(res, sqrt(d0 * d0 + d1 * d1) * roIso.invTangentStep, sqrt(vt0 * vt0 + vt1 * vt1));
            }
            return;
        }

        if (solveN)
        {
            const float gap = pxgDot(linRel, roCore.n) - roCore.normalTarget;
            if (trackDirty)
            {
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                const float s = max(abs(gap), abs(roCore.normalTarget));
                if (e > 1.0e-5f * max(1.0f, s))
                    dirtyFlag = true;
            }
            const float oldN = st.normalImpulse;
            const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
            st.normalImpulse = newN;
            const float dN = newN - oldN;
            if (abs(dN) >= 1.0e-12f)
            {
                change.x = dN;
                vt0 += roIso.normalRespT0 * dN;
                vt1 += roIso.normalRespT1 * dN;
            }
        }
        if (solveT)
        {
            float j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
            float j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
            avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
            const float d0 = j0 - st.tangentImpulse0;
            const float d1 = j1 - st.tangentImpulse1;
            if (trackDirty)
            {
                const float r = roIso.invTangentStep;
                if ((d0 * d0 + d1 * d1) * (r * r) > 1.0e-10f * max(1.0f, vt0 * vt0 + vt1 * vt1))
                    dirtyFlag = true;
            }
            if (abs(d0) >= 1.0e-12f)
                change.y = d0;
            if (abs(d1) >= 1.0e-12f)
                change.z = d1;
            st.tangentImpulse0 = j0;
            st.tangentImpulse1 = j1;
        }
    }

    if (avbdVec3IsZero(change))
        return;

    const PxgVec3 impulse = roCore.n * change.x + roIso.t0 * change.y + t1 * change.z;
    const PxgVec3 unitTorque = t1 * change.y - roIso.t0 * change.z;
    if (dynA)
    {
        vA.linear = vA.linear + impulse * roCore.invMassA;
        vA.angular = vA.angular + unitTorque * roIso.armInvIA;
        velocities[b0] = vA;
        if (uint64_t(velEpoch) != 0ull && mode != 0u)
            velEpoch[b0] = sweepTag;
    }
    if (dynB)
    {
        vB.linear = vB.linear - impulse * roCore.invMassB;
        vB.angular = vB.angular - unitTorque * roIso.armInvIB;
        velocities[b1] = vB;
        if (uint64_t(velEpoch) != 0ull && mode != 0u)
            velEpoch[b1] = sweepTag;
    }
}

void avbdVelVisitPackedRowSpv(
    AvbdIterativeSolveData iter,
    uint mode,
    uint r,
    bool trackDirty,
    inout bool dirtyFlag,
    uint sweepTag,
    bool useEpochSkip)
{
    const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
    if (mode != 0u && useEpochSkip)
    {
        const uint flags = roCore.flags;
        const bool dA = (flags & AVBD_VEL_DYN_A) != 0u;
        const bool dB = (flags & AVBD_VEL_DYN_B) != 0u;
        if ((!dA || iter.velBodyEpoch[roCore.bodyA] + 1u < sweepTag) &&
            (!dB || iter.velBodyEpoch[roCore.bodyB] + 1u < sweepTag))
            return;
    }
    AvbdMaterialResidual unused = avbdMaterialResidualInit();
    AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
    const bool isIso = (roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u;
    if (mode == 0u)
    {
        if (isIso)
            avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                st, unused, dirtyFlag, (uint*)0, 0u, 0u, false);
        else
            avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                st, unused, dirtyFlag, (uint*)0, 0u, 0u, false);
    }
    else if (mode == 1u)
    {
        avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
            st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, false, trackDirty);
        iter.velPackedStateRW[r] = st;
    }
    else
    {
        if (isIso)
            avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, 1u, trackDirty);
        else
            avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, 1u, trackDirty);
        iter.velPackedStateRW[r] = st;
    }
}

uint avbdResolveContactBodySpv(AvbdIterativeSolveData iter, PxgNodeIndex nIdx, uint rawIdx, uint remapIdx)
{
    if (pxgNodeIndexIsStaticBody(nIdx))
        return AVBD_EMBED_MAX_U32;
    if (pxgNodeIndexIsArticulation(nIdx))
    {
        if (remapIdx >= iter.totalArticulationCapacity)
            return AVBD_EMBED_MAX_U32;
        const uint base = iter.artiLinkBase[remapIdx];
        if (base == AVBD_EMBED_MAX_U32)
            return AVBD_EMBED_MAX_U32;
        const uint b = base + pxgNodeIndexArticulationLinkId(nIdx);
        return (b < iter.totalBodies) ? b : AVBD_EMBED_MAX_U32;
    }
    return (rawIdx == 0u || rawIdx >= iter.numRigidBodies) ? AVBD_EMBED_MAX_U32 : rawIdx;
}

// ===========================================================================
// SPIR-V Kernel 1: avbdGpuClearDestroyedWarmLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuClearDestroyedWarmLaunch(
    uint* warmCountPrev,
    uint* destroyedEdgeIndices,
    uint nbDestroyedEdges,
    uint capacity,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x * 256u + gtid.x;
    if (idx < nbDestroyedEdges)
    {
        const uint edgeIndex = destroyedEdgeIndices[idx];
        if (edgeIndex < capacity)
            warmCountPrev[edgeIndex] = 0u;
    }
}

// ===========================================================================
// SPIR-V Kernel 2: avbdGpuPreIntegrationAllLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPreIntegrationAllLaunch(
    AvbdGpuPreIntDesc* descPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGpuPreIntDesc d = *descPtr;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = pxgGridDimX() * 256u;

    if (tid == 0u)
    {
        for (uint c = 0u; c < 16u; ++c)
            d.counters->words[c] = 0u;
    }
    if (tid < AVBD_GPU_MAX_COLORS)
        d.colorCounts[tid] = 0u;
    if (tid < AVBD_GPU_MAX_COLOR_ROUNDS)
        d.colorRoundCounts[tid] = 0u;

    for (uint e = tid; e < d.warmEdges; e += stride)
    {
        d.edgeWarmCountCurr[e] = 0u;
        d.edgeWarmClaimed[e] = 0u;
    }

    if (tid >= d.nbSolverBodies)
        return;

    d.bodyRowCounts[tid] = 0u;
    d.velBodyHasStatic[tid] = 0u;

    if (tid < d.offset)
    {
        const PxgNodeIndex nodeIdx = d.islandNodeIndices[tid];
        const PxgSolverBodyData bd = d.solverBodyDataPool[tid];
        d.solverBodySleepDataPool[tid].wakeCounter = 0.0f;
        d.solverBodySleepDataPool[tid].internalFlags = 0u;
        if (!pxgNodeIndexIsStaticBody(nodeIdx))
            d.solverBodyIndices[pxgNodeIndexId(nodeIdx)] = tid;
        d.gTransforms[tid] = bd.body2World;
        d.gOutVelocityPool[tid] = bd.initialLinVelXYZ_invMassW;
        d.gOutVelocityPool[tid + d.nbSolverBodies] = bd.initialAngVelXYZ_penBiasClamp;
        d.solverTxIDataPool[tid].deltaBody2World = avbdTransformIdentity();
        d.solverTxIDataPool[tid].sqrtInvInertia = pxgMat33Zero();

        const PxgTransform startPose = pxgAlignedTransformToTransform(bd.body2World);
        const PxgVec3 linVel = pxgVec3(bd.initialLinVelXYZ_invMassW.x, bd.initialLinVelXYZ_invMassW.y, bd.initialLinVelXYZ_invMassW.z);
        const PxgVec3 angVel = pxgVec3(bd.initialAngVelXYZ_penBiasClamp.x, bd.initialAngVelXYZ_penBiasClamp.y, bd.initialAngVelXYZ_penBiasClamp.z);

        AvbdGpuLivePose lp;
        AvbdGpuBodyPrimal bp;
        bp.target = pxgVec3Zero();
        bp.massInvH2 = 0.0f;
        bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;

        AvbdGpuBodyCold bc;
        bc.startPose = startPose;
        bc.velocity = pxgVec3Zero();
        bc.invMass = 0.0f;
        bc.angularVelocity = pxgVec3Zero();
        bc.maxContactImpulse = PXG_MAX_F32;
        bc.invInertia = pxgVec3Zero();
        bc.lockFlags = 0u;
        bc.limitLinDecay = 1.0f;
        bc.limitAngDecay = 1.0f;
        bc.limitLinSq = PXG_MAX_F32;
        bc.limitAngSq = PXG_MAX_F32;
        bc.nodeIndex = PXG_INVALID_NODE;
        bc.isDynamic = 0u;
        bc.hasContact = 0u;
        bc.pairLane = 0u;
        bc.reserved = asuint(-PXG_MAX_F32);

        if (tid == 0u)
        {
            bc.startPose = avbdTransformIdentity();
            lp.p = pxgVec3Zero();
            lp.isDynamic = 0u;
            lp.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        }
        else
        {
            const PxgVec3 pHat = startPose.p + linVel * d.dt;
            const float wMag = sqrt(pxgDot(angVel, angVel));
            const float angle = wMag * d.dt;
            PxgQuat qHat = (angle > 0.0f) ? (avbdQuatFromAxisAngle(angle, angVel * (1.0f / wMag)) * startPose.q) : startPose.q;
            qHat = avbdQuatNormalized(qHat);
            lp.p = pHat;
            lp.isDynamic = 0u;
            lp.q = qHat;
            bp.target = pHat;
            bp.rotationTarget = qHat;
            bc.velocity = linVel;
            bc.angularVelocity = angVel;
            bc.nodeIndex = pxgNodeIndexId(nodeIdx);
            bc.maxContactImpulse = bd.maxImpulse;
        }
        d.livePoses[tid] = lp;
        d.bodiesPrimal[tid] = bp;
        d.bodiesCold[tid] = bc;
        return;
    }

    const uint nodeIndex = pxgNodeIndexId(d.islandNodeIndices[tid]);
    d.solverBodyIndices[nodeIndex] = tid;

    const PxgBodySim bodySim = d.bodySimPool[nodeIndex];
    const float4 linVelInvMass = bodySim.linearVelocityXYZ_inverseMassW;
    const float4 angVelPenBias = bodySim.angularVelocityXYZ_maxPenBiasW;
    const float4 maxSqDamp = bodySim.maxLinearVelocitySqX_maxAngularVelocitySqY_linearDampingZ_angularDampingW;
    const float4 invInertiaThresh = bodySim.inverseInertiaXYZ_contactReportThresholdW;
    const float4 sleepAngScale = bodySim.sleepAngVelAccXYZ_accelScaleW;
    const uint lockFlags = uint(bodySim.lockFlags);

    const PxgVec3 linVel = avbdMaskLockedLinear(
        pxgVec3(linVelInvMass.x + bodySim.externalLinearAcceleration.x * d.dt,
            linVelInvMass.y + bodySim.externalLinearAcceleration.y * d.dt,
            linVelInvMass.z + bodySim.externalLinearAcceleration.z * d.dt),
        lockFlags);
    const PxgVec3 angVel = avbdMaskLockedAngular(
        pxgVec3(angVelPenBias.x + bodySim.externalAngularAcceleration.x * d.dt,
            angVelPenBias.y + bodySim.externalAngularAcceleration.y * d.dt,
            angVelPenBias.z + bodySim.externalAngularAcceleration.z * d.dt),
        lockFlags);

    const PxgTransform startPose = pxgAlignedTransformToTransform(bodySim.body2World);
    const float invMass = linVelInvMass.w;
    const PxgVec3 invInertia = pxgVec3(invInertiaThresh.x, invInertiaThresh.y, invInertiaThresh.z);
    const PxgVec3 grav = (uint(bodySim.disableGravity) != 0u) ? pxgVec3Zero() : avbdMaskLockedLinear(d.gravity, lockFlags);

    const bool gyroscopic = ((bodySim.internalFlags & AVBD_RB_eENABLE_GYROSCOPIC_GPU) != 0u) &&
        ((lockFlags & (8u | 16u | 32u)) == 0u);
    const AvbdRigidPredOut pred = avbdRigidPredict(
        startPose.p, startPose.q, linVel, angVel, invInertia, invMass, sleepAngScale.w, grav, d.dt,
        maxSqDamp.x, maxSqDamp.y, gyroscopic);
    const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

    AvbdGpuLivePose lp;
    lp.p = pred.target;
    lp.isDynamic = isDyn;
    lp.q = pred.rotationTarget;
    d.livePoses[tid] = lp;

    AvbdGpuBodyPrimal bp;
    bp.target = pred.target;
    bp.massInvH2 = pred.massInvH2;
    bp.rotationTarget = pred.rotationTarget;
    bp.i00 = pred.inertiaWorldInvH2.column0.x;
    bp.i11 = pred.inertiaWorldInvH2.column1.y;
    bp.i22 = pred.inertiaWorldInvH2.column2.z;
    bp.lockFlags = lockFlags;
    bp.i01 = pred.inertiaWorldInvH2.column0.y;
    bp.i02 = pred.inertiaWorldInvH2.column0.z;
    bp.i12 = pred.inertiaWorldInvH2.column1.z;
    bp.pad = 0.0f;
    d.bodiesPrimal[tid] = bp;

    AvbdGpuBodyCold bc;
    bc.startPose = startPose;
    bc.velocity = pred.velocity;
    bc.invMass = invMass;
    bc.angularVelocity = pred.angularVelocity;
    bc.maxContactImpulse = bodySim.body2Actor_maxImpulseW.p.w;
    bc.invInertia = invInertia;
    bc.lockFlags = lockFlags;
    bc.limitLinDecay = 1.0f / (1.0f + max(0.0f, maxSqDamp.z) * d.dt);
    bc.limitAngDecay = 1.0f / (1.0f + max(0.0f, maxSqDamp.w) * d.dt);
    bc.limitLinSq = maxSqDamp.x;
    bc.limitAngSq = maxSqDamp.y;
    bc.nodeIndex = nodeIndex;
    bc.isDynamic = isDyn;
    bc.hasContact = 0u;
    bc.pairLane = 0u;
    bc.reserved = asuint(angVelPenBias.w);
    d.bodiesCold[tid] = bc;

    PxgSolverBodyData* data = &d.solverBodyDataPool[tid];
    data->body2World = bodySim.body2World;
    data->initialLinVelXYZ_invMassW = float4(linVel.x, linVel.y, linVel.z, invMass);
    data->initialAngVelXYZ_penBiasClamp = float4(angVel.x, angVel.y, angVel.z, angVelPenBias.w);
    data->offsetSlop = bodySim.offsetSlop;
    data->reportThreshold = invInertiaThresh.w;
    PxgNodeIndex nIdx;
    nIdx.mInd = uint64_t(nodeIndex);
    data->islandNodeIndex = nIdx;
    data->maxImpulse = bc.maxContactImpulse;
    uint flags = 0u;
    if ((bodySim.internalFlags & AVBD_RB_eSPECULATIVE_CCD_GPU) != 0u)
        flags |= PXG_RB_eENABLE_SPECULATIVE_CCD;
    data->flags = flags;

    d.solverTxIDataPool[tid].deltaBody2World = avbdTransformIdentity();
    d.solverTxIDataPool[tid].sqrtInvInertia = pxgMat33Zero();
    d.gTransforms[tid] = bodySim.body2World;
    d.gOutVelocityPool[tid] = linVelInvMass;
    d.gOutVelocityPool[tid + d.nbSolverBodies] = angVelPenBias;
}

// ===========================================================================
// SPIR-V Kernel 3: avbdGpuBuildContactsLaunch (128 = 4 warps/block)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuBuildContactsLaunch(
    PxgPrePrepDesc* prePrepDesc,
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint totalDynamicBatches = prepareDesc->numContactBatches;
    const uint totalRigidBatches = totalDynamicBatches + prepareDesc->numStaticContactBatches;
    const uint totalArtiBatches = prepareDesc->numArtiContactBatches + prepareDesc->numArtiStaticContactBatches + prepareDesc->numArtiSelfContactBatches;
    const uint totalBatches = totalRigidBatches + totalArtiBatches;

    const uint warpIndex = (gid.x * 128u + gtid.x) >> 5u;
    const uint lane = gtid.x & 31u;
    if (warpIndex >= totalBatches)
        return;

    const uint patchMetaSlot = warpIndex * 32u + lane;
    if (patchMetaSlot >= iter.maxPatchMeta)
        return;

    const bool isArtiBatch = (warpIndex >= totalRigidBatches);
    const uint batchIdx = isArtiBatch
        ? (prepareDesc->artiContactConstraintBatchIndices[warpIndex - totalRigidBatches] + prepareDesc->numBatches)
        : prepareDesc->contactConstraintBatchIndices[warpIndex];
    PxgBlockConstraintBatch* batch = &iter.blockConstraintBatch[batchIdx];
    if (lane >= uint(batch->mDescStride))
    {
        AvbdGpuPatchMeta empty;
        empty.rowStart = 0u; empty.rowCount = 0u; empty.isDynamicPair = 0u; empty.hasForceThreshold = 0u;
        empty.bodyA = 0u; empty.bodyB = 0u; empty.partitionId = AVBD_EMBED_MAX_U32; empty.pad0 = 0u;
        empty.shapeInteraction = 0ull;
        iter.patchMeta[patchMetaSlot] = empty;
        return;
    }

    PxgBlockContactData* contactData = &prepareDesc->blockContactCurrentPrepPool[batch->mConstraintBatchIndex];
    PxgBlockWorkUnit* wu = &prepareDesc->blockWorkUnit[batch->mConstraintBatchIndex];
    PxgBlockContactPoint* blockPoints = prepareDesc->blockContactPoints + batch->blockContactIndex;

    const PxgNodeIndex igNodeA = batch->bodyANodeIndex[lane];
    const PxgNodeIndex igNodeB = batch->bodyBNodeIndex[lane];
    const uint bodyA = avbdResolveContactBodySpv(iter, igNodeA, batch->bodyAIndex[lane], batch->remappedBodyAIndex[lane]);
    const uint bodyB = avbdResolveContactBodySpv(iter, igNodeB, batch->bodyBIndex[lane], batch->remappedBodyBIndex[lane]);
    const uint nodeA = pxgNodeIndexIsArticulation(igNodeA)
        ? ((pxgNodeIndexId(igNodeA) & 0x00FFFFFFu) | ((pxgNodeIndexArticulationLinkId(igNodeA) + 1u) << 24u))
        : pxgNodeIndexId(igNodeA);
    const uint nodeB = pxgNodeIndexIsArticulation(igNodeB)
        ? ((pxgNodeIndexId(igNodeB) & 0x00FFFFFFu) | ((pxgNodeIndexArticulationLinkId(igNodeB) + 1u) << 24u))
        : pxgNodeIndexId(igNodeB);

    const bool dynA = (bodyA != AVBD_EMBED_MAX_U32 && iter.livePoses[bodyA].isDynamic != 0u);
    const bool dynB = (bodyB != AVBD_EMBED_MAX_U32 && iter.livePoses[bodyB].isDynamic != 0u);
    const uint isDynamicPair = (dynA && dynB) ? 1u : 0u;

    const PxgMaterialContactData matData = contactData->contactData[lane];
    const float4 nRest = contactData->normal_restitutionW[lane];
    PxgVec3 normal = pxgVec3(nRest.x, nRest.y, nRest.z);
    const float normalLenSq = pxgDot(normal, normal);

    const uint nbPoints = uint(matData.mNumContacts);
    const uint wbBase = wu->mWriteback[lane];
    const uint edgeIndex = wu->mEdgeIndex[lane];
    const bool hasForceThreshold = ((uint(matData.mSolverFlags) & PXG_SC_eHAS_FORCE_THRESHOLDS) != 0u) &&
        (bodyA == AVBD_EMBED_MAX_U32 || bodyA < iter.numRigidBodies) &&
        (bodyB == AVBD_EMBED_MAX_U32 || bodyB < iter.numRigidBodies);

    AvbdGpuPatchMeta meta;
    meta.rowStart = 0u;
    meta.rowCount = 0u;
    meta.isDynamicPair = isDynamicPair;
    meta.hasForceThreshold = hasForceThreshold ? 1u : 0u;
    meta.bodyA = (bodyA == AVBD_EMBED_MAX_U32) ? 0u : bodyA;
    meta.bodyB = (bodyB == AVBD_EMBED_MAX_U32) ? 0u : bodyB;
    meta.partitionId = AVBD_EMBED_MAX_U32;
    meta.pad0 = 0u;
    meta.shapeInteraction = batch->shapeInteraction[lane];

    if (nbPoints == 0u || (!dynA && !dynB) || bodyA == bodyB || normalLenSq < 1.0e-16f)
    {
        if (wbBase != AVBD_EMBED_MAX_U32)
        {
            for (uint c = 0u; c < nbPoints; ++c)
            {
                if (wbBase + c < iter.maxForceBufferElems)
                    solverCoreDesc->forceBuffer[wbBase + c] = 0.0f;
            }
        }
        iter.patchMeta[patchMetaSlot] = meta;
        return;
    }

    uint partitionId = AVBD_EMBED_MAX_U32;
    if (isDynamicPair != 0u && !isArtiBatch && warpIndex < totalDynamicBatches && iter.nbTruePartitions > 0u)
    {
        uint lo = 0u;
        uint hi = iter.nbTruePartitions;
        while (lo + 1u < hi)
        {
            const uint mid = (lo + hi) >> 1u;
            if (warpIndex >= iter.partitionBatchOffsets[mid])
                lo = mid;
            else
                hi = mid;
        }
        partitionId = lo;
    }
    meta.partitionId = partitionId;

    normal = normal * rsqrt(normalLenSq);
    PxgVec3 t0, t1;
    avbdOrthonormalBasis(normal, t0, t1);

    const bool noFriction = (uint(matData.mSolverFlags) & PXG_SC_eDISABLE_FRICTION) != 0u;
    const float mu = noFriction ? 0.0f : max(matData.staticFriction, matData.dynamicFriction);
    const float slidingMu = noFriction ? 0.0f : min(mu, matData.dynamicFriction);
    const float rest = clamp(nRest.w, 0.0f, 1.0f);
    const float restDist = matData.restDistance;
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;

    const PxgTransform poseA = (bodyA != AVBD_EMBED_MAX_U32) ? iter.bodiesCold[bodyA].startPose : avbdTransformIdentity();
    const PxgTransform poseB = (bodyB != AVBD_EMBED_MAX_U32) ? iter.bodiesCold[bodyB].startPose : avbdTransformIdentity();
    uint sphereMask = 0u;
    PxgVec3 sphereCenterLocal[2];
    sphereCenterLocal[0] = pxgVec3Zero();
    sphereCenterLocal[1] = pxgVec3Zero();

    if (uint64_t(iter.cmInputs) != 0ull && uint64_t(iter.gpuShapes) != 0ull &&
        uint64_t(iter.gpuShapeNodes) != 0ull && uint64_t(iter.gpuTransformCache) != 0ull)
    {
        const PxgConstraintBatchHeader batchHeader = prePrepDesc->mBatchHeaders[batchIdx];
        if (uint(batchHeader.constraintType) == PXG_CONSTRAINT_TYPE_CONTACT ||
            uint(batchHeader.constraintType) == PXG_CONSTRAINT_TYPE_ARTICULATION_CONTACT)
        {
            const uint uniqueIndex = (uint(batchHeader.constraintType) == PXG_CONSTRAINT_TYPE_CONTACT)
                ? prePrepDesc->mContactUniqueIndices[batchHeader.mStartPartitionIndex + lane]
                : prePrepDesc->mArtiContactUniqueIndices[batchHeader.mStartPartitionIndex + lane];
            const uint npIndex = prePrepDesc->mNpOutputIndices[uniqueIndex];
            const uint tIndex = npIndex & ((1u << PXG_MAX_BUCKET_BITS) - 1u);
            if (tIndex != AVBD_BUCKET_eFALLBACK && tIndex < AVBD_BUCKET_eCOUNT)
            {
                const uint cmOutputIndex = prePrepDesc->mCmOutputOffsets[tIndex] + (npIndex >> PXG_MAX_BUCKET_BITS);
                if (cmOutputIndex < iter.numGpuCmInputs)
                {
                    const AvbdContactManagerInput cmIn = iter.cmInputs[cmOutputIndex];
                    const uint shapeRefs[2] = { cmIn.shapeRef0, cmIn.shapeRef1 };
                    const uint tcRefs[2] = { cmIn.transformCacheRef0, cmIn.transformCacheRef1 };
                    const PxgNodeIndex sn0 = iter.gpuShapeNodes[tcRefs[0]];
                    const PxgNodeIndex sn1 = iter.gpuShapeNodes[tcRefs[1]];
                    const bool swapped =
                        (!pxgNodeIndexIsStaticBody(igNodeA) && (sn1.mInd == igNodeA.mInd) && (sn0.mInd != igNodeA.mInd)) ||
                        (!pxgNodeIndexIsStaticBody(igNodeB) && (sn0.mInd == igNodeB.mInd) && (sn1.mInd != igNodeB.mInd));
                    const uint bodies[2] = { bodyA, bodyB };
                    const PxgTransform poses[2] = { poseA, poseB };
                    for (uint side = 0u; side < 2u; ++side)
                    {
                        const uint src = swapped ? (1u - side) : side;
                        if (bodies[side] != AVBD_EMBED_MAX_U32 && iter.gpuShapes[shapeRefs[src]].type == AVBD_GEOM_eSPHERE)
                        {
                            const PxgVec3 worldCenter = iter.gpuTransformCache[tcRefs[src]].p;
                            sphereCenterLocal[side] = pxgQuatRotateInv(poses[side].q, worldCenter - poses[side].p);
                            sphereMask |= (1u << side);
                        }
                    }
                }
            }
        }
    }

    const float capPair = min(
        (bodyA != AVBD_EMBED_MAX_U32) ? iter.bodiesCold[bodyA].maxContactImpulse : PXG_MAX_F32,
        (bodyB != AVBD_EMBED_MAX_U32) ? iter.bodiesCold[bodyB].maxContactImpulse : PXG_MAX_F32);

    const uint prevWarmCount = (edgeIndex < iter.maxEdgeWarm)
        ? min(iter.edgeWarmCountPrev[edgeIndex], AVBD_GPU_MAX_WARM_PER_EDGE)
        : 0u;
    const float corr = 0.025f * iter.lengthScale;
    const float corrSq = corr * corr;

    uint validMask = 0u;
    uint validCount = 0u;
    for (uint c = 0u; c < nbPoints && c < 32u; ++c)
    {
        const float4 tvMax = blockPoints[c].targetVel_maxImpulseW[lane];
        const float maxImp = min(tvMax.w, capPair);
        const uint wbIdx = (wbBase != AVBD_EMBED_MAX_U32) ? (wbBase + c) : AVBD_EMBED_MAX_U32;
        if (maxImp <= 0.0f)
        {
            if (wbIdx != AVBD_EMBED_MAX_U32 && wbIdx < iter.maxForceBufferElems)
                solverCoreDesc->forceBuffer[wbIdx] = 0.0f;
            continue;
        }
        validMask |= (1u << c);
        ++validCount;
    }

    if (validCount == 0u)
    {
        iter.patchMeta[patchMetaSlot] = meta;
        return;
    }

    uint baseRow = 0u;
    InterlockedAdd(iter.counters->words[AVBD_CTR_NUM_ROWS], validCount, baseRow);
    if (baseRow + validCount > iter.maxRows)
    {
        uint prev = 0u;
        InterlockedOr(iter.counters->words[AVBD_CTR_OVERFLOW], 1u, prev);
        if (uint64_t(iter.overflowReport) != 0ull)
            InterlockedOr(*iter.overflowReport, 1u, prev);
        iter.patchMeta[patchMetaSlot] = meta;
        return;
    }

    if (isDynamicPair != 0u)
        iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS] = 1u;

    meta.rowStart = baseRow;
    meta.rowCount = validCount;
    iter.patchMeta[patchMetaSlot] = meta;

    if (dynA)
    {
        uint prev = 0u;
        InterlockedAdd(iter.bodyRowCounts[bodyA], validCount, prev);
    }
    if (dynB)
    {
        uint prev = 0u;
        InterlockedAdd(iter.bodyRowCounts[bodyB], validCount, prev);
    }

    uint outLocal = 0u;
    for (uint c = 0u; c < nbPoints && c < 32u; ++c)
    {
        if ((validMask & (1u << c)) == 0u)
            continue;

        const float4 ptSep = blockPoints[c].point_separationW[lane];
        const float4 tvMax = blockPoints[c].targetVel_maxImpulseW[lane];
        const PxgVec3 point = pxgVec3(ptSep.x, ptSep.y, ptSep.z);
        const float separation = ptSep.w;
        const float maxImp = min(tvMax.w, capPair);
        const float rawInitialC0 = separation - restDist;

        PxgVec3 rA = (bodyA != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseA.q, point - poseA.p) : point;
        PxgVec3 rB = (bodyB != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseB.q, point - poseB.p) : point;
        const PxgVec3 detRA = rA;
        const PxgVec3 detRB = rB;

        PxgVec3 dualForce = pxgVec3Zero();
        PxgVec3 dualPenalty = pxgVec3(AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MIN);
        if (isDynamicPair == 0u)
            dualPenalty = dualPenalty * AVBD_GPU_PEN_SCALE_STATIC;

        bool persistentMatched = false;
        if (prevWarmCount > 0u)
        {
            uint bestSlot = AVBD_EMBED_MAX_U32;
            float bestScore = PXG_MAX_F32;
            AvbdGpuWarmEntry* prevEntries = iter.edgeWarmPrev + uint64_t(edgeIndex) * uint64_t(AVBD_GPU_MAX_WARM_PER_EDGE);
            for (uint k = 0u; k < prevWarmCount; ++k)
            {
                const uint claimed = iter.edgeWarmClaimed[edgeIndex];
                if ((claimed & (1u << k)) != 0u)
                    continue;
                const AvbdGpuWarmEntry old = prevEntries[k];
                if (old.nodeA != nodeA || old.nodeB != nodeB)
                    continue;
                const PxgVec3 oldN = avbdWarmUnpackN(old.packedAxes[0], old.packedAxes[1]);
                if (pxgDot(oldN, normal) < 0.9659258f)
                    continue;
                const PxgVec3 oldWorldA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, old.detectionRA) : old.detectionRA;
                const PxgVec3 oldWorldB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, old.detectionRB) : old.detectionRB;
                const PxgVec3 da = oldWorldA - point;
                const PxgVec3 db = oldWorldB - point;
                const float score = 0.5f * (pxgDot(da, da) + pxgDot(db, db));
                if (avbdIsFiniteF(score) && score <= corrSq && score < bestScore)
                {
                    bestScore = score;
                    bestSlot = k;
                }
            }
            if (bestSlot != AVBD_EMBED_MAX_U32)
            {
                uint prevClaim = 0u;
                InterlockedOr(iter.edgeWarmClaimed[edgeIndex], 1u << bestSlot, prevClaim);
                if ((prevClaim & (1u << bestSlot)) == 0u)
                {
                    const AvbdGpuWarmEntry old = prevEntries[bestSlot];
                    const PxgVec3 oldN = avbdWarmUnpackN(old.packedAxes[0], old.packedAxes[1]);
                    const PxgVec3 oldT0 = avbdWarmUnpackT0(old.packedAxes[1], old.packedAxes[2]);
                    const PxgVec3 oldT1 = pxgCross(oldN, oldT0);
                    const PxgVec3 oldDualForce = pxgVec3(old.dualForceX, old.dualForceY, old.dualForceZ);
                    if (old.stick != 0u && mu > 0.0f)
                    {
                        const PxgVec3 oldA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, old.rA) : old.rA;
                        const PxgVec3 oldB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, old.rB) : old.rB;
                        const PxgVec3 oldDelta = oldA - oldB;
                        const PxgVec3 tangentDrift = oldDelta - normal * pxgDot(oldDelta, normal);
                        if (pxgDot(oldN, normal) >= 0.999f && pxgDot(tangentDrift, tangentDrift) <= corrSq)
                        {
                            if (sphereMask != 0u)
                            {
                                const PxgVec3 halfSlip = tangentDrift * 0.5f;
                                rA = detRA + ((bodyA != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseA.q, halfSlip) : halfSlip);
                                rB = detRB - ((bodyB != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseB.q, halfSlip) : halfSlip);
                            }
                            else
                            {
                                rA = old.rA;
                                rB = old.rB;
                            }
                        }
                    }
                    avbdRestoreContactDual(dualForce, dualPenalty, oldDualForce, old.dualPenalty, oldT0, oldT1, t0, t1, mu);
                    persistentMatched = true;
                }
            }
        }

        PxgVec3 normRA = detRA;
        PxgVec3 normRB = detRB;
        float normalOffset = rawInitialC0;
        float sphereRad0 = 0.0f;
        float sphereRad1 = 0.0f;
        if ((sphereMask & 1u) != 0u)
        {
            const float radial = pxgDot(normal, pxgQuatRotate(poseA.q, detRA - sphereCenterLocal[0]));
            normalOffset += radial;
            normRA = sphereCenterLocal[0];
            sphereRad0 = radial;
        }
        if ((sphereMask & 2u) != 0u)
        {
            const float radial = pxgDot(normal, pxgQuatRotate(poseB.q, detRB - sphereCenterLocal[1]));
            normalOffset -= radial;
            normRB = sphereCenterLocal[1];
            sphereRad1 = radial;
        }
        const bool sameArms = avbdVec3Eq(normRA, rA) && avbdVec3Eq(normRB, rB);
        const bool zeroNormalArms =
            (bodyA == AVBD_EMBED_MAX_U32 || bodyA == 0u || avbdVec3IsZero(normRA)) &&
            (bodyB == AVBD_EMBED_MAX_U32 || bodyB == 0u || avbdVec3IsZero(normRB));

        float conditionedC0 = rawInitialC0;
        if (!persistentMatched)
        {
            const float threshold = 0.05f * iter.lengthScale;
            const float maxDepth = 0.20f * iter.lengthScale;
            if (conditionedC0 < -threshold)
            {
                const float t = clamp((maxDepth + conditionedC0) / (maxDepth - threshold), 0.0f, 1.0f);
                conditionedC0 *= t;
            }
        }
        if (rest >= 0.0f && rawInitialC0 < 0.0f)
        {
            const float biasA = (bodyA != AVBD_EMBED_MAX_U32 && dynA) ? asfloat(iter.bodiesCold[bodyA].reserved) : -PXG_MAX_F32;
            const float biasB = (bodyB != AVBD_EMBED_MAX_U32 && dynB) ? asfloat(iter.bodiesCold[bodyB].reserved) : -PXG_MAX_F32;
            const float limit = max(biasA, biasB);
            if (limit > -1.0e15f)
                conditionedC0 = min(conditionedC0, (rawInitialC0 - limit * dt) / AVBD_ALPHA);
        }

        const PxgVec3 initialA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, rA) : rA;
        const PxgVec3 initialB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, rB) : rB;
        const PxgVec3 initialDelta = initialA - initialB;

        const float c0Neg = min(conditionedC0, 0.0f);
        float normalBiasVal = normalOffset - AVBD_ALPHA * c0Neg;
        if (iter.useFeatherstoneCoupling != 0u && c0Neg < 0.0f)
        {
            const bool aArtic = (bodyA != AVBD_EMBED_MAX_U32 && bodyA >= iter.numRigidBodies &&
                (bodyA - iter.numRigidBodies) < iter.totalArtiLinks &&
                iter.artiProxies[bodyA - iter.numRigidBodies].hasEffMass != 0u);
            const bool bArtic = (bodyB != AVBD_EMBED_MAX_U32 && bodyB >= iter.numRigidBodies &&
                (bodyB - iter.numRigidBodies) < iter.totalArtiLinks &&
                iter.artiProxies[bodyB - iter.numRigidBodies].hasEffMass != 0u);
            const bool staticOther = (bodyA == AVBD_EMBED_MAX_U32 || bodyB == AVBD_EMBED_MAX_U32);
            const bool persistentLoad = persistentMatched &&
                ((aArtic && bodyB < iter.numRigidBodies && dynB) ||
                 (bArtic && bodyA < iter.numRigidBodies && dynA));
            if (persistentLoad || ((aArtic || bArtic) && staticOther))
            {
                float recover = min(-0.25f * c0Neg, 0.025f * max(iter.lengthScale, 1.0e-3f));
                if (persistentLoad)
                {
                    const float bias = asfloat(iter.bodiesCold[aArtic ? bodyB : bodyA].reserved);
                    const float cap = (bias < 0.0f) ? (-bias * dt) : 0.0f;
                    if (avbdIsFiniteF(cap))
                        recover = min(recover, cap);
                }
                normalBiasVal = normalOffset - (c0Neg + recover);
            }
        }

        AvbdGpuRowPrimal rowP;
        rowP.n = normal;
        rowP.normalBias = normalBiasVal;
        rowP.t0 = t0;
        rowP.tangentBias0 = -AVBD_ALPHA * pxgDot(initialDelta, t0);
        rowP.normalArmA = normRA;
        rowP.tangentBias1 = -AVBD_ALPHA * pxgDot(initialDelta, t1);
        rowP.normalArmB = normRB;
        rowP.friction = mu;
        rowP.bodyA = bodyA;
        rowP.bodyB = bodyB;
        rowP.flags = (sameArms ? AVBD_GPU_ROW_SAME_ARMS : 0u) |
            ((isDynamicPair != 0u) ? AVBD_GPU_ROW_DYNAMIC_PAIR : 0u) |
            (zeroNormalArms ? AVBD_GPU_ROW_ZERO_NORMAL_ARMS : 0u);
        rowP.minForce = (maxImp < 1.0e15f && dt > 0.0f) ? (-maxImp * invDt) : -PXG_MAX_F32;
        rowP.tangentArmA = rA;
        rowP.slidingFriction = slidingMu;
        rowP.tangentArmB = rB;
        rowP.pad1 = 0.0f;
        rowP.fsSelfMass = pxgVec3Zero();
        rowP.pad2 = 0u;

        AvbdGpuRowCold rowC;
        rowC.detectionArm0 = detRA;
        rowC.detectionArm1 = detRB;
        rowC.offset = normalOffset;
        rowC.normalC0 = conditionedC0;
        rowC.restitution = rest;
        rowC.edgeIndex = edgeIndex;
        rowC.writebackIndex = (wbBase != AVBD_EMBED_MAX_U32 && (wbBase + c) < iter.maxForceBufferElems) ? (wbBase + c) : AVBD_EMBED_MAX_U32;
        rowC.fresh = persistentMatched ? 0u : 1u;
        rowC.nodeIndexA = nodeA;
        rowC.nodeIndexB = nodeB;
        rowC.partitionId = partitionId;
        rowC.sphereMask = sphereMask;
        rowC.sphereRadius0 = sphereRad0;
        rowC.sphereRadius1 = sphereRad1;
        rowC.pad[0] = 0u; rowC.pad[1] = 0u;

        AvbdGpuDual dual;
        dual.force = dualForce;
        dual.stick = 0u;
        dual.penalty = dualPenalty;
        dual.pad = 0.0f;

        const float wN = avbdRowMobilityColdSpv(iter.bodiesCold, iter.livePoses, rowP, normal, false);
        if (wN > 0.0f && dt > 0.0f)
            avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
        if (dual.force.x < 0.0f)
            avbdConditionRowTangentsSpv(iter.bodiesCold, iter.livePoses, rowP, t1, dt, dual);

        const uint rowIdx = baseRow + outLocal;
        ++outLocal;
        iter.rowsPrimal[rowIdx] = rowP;
        iter.rowsCold[rowIdx] = rowC;
        iter.duals[rowIdx] = dual;
    }
}

// ===========================================================================
// SPIR-V Kernel 4: avbdGpuGraphAndColorCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphAndColorCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint stride = 256u;
    const uint hasDynPairs = iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS];

    for (uint e = tid; e < iter.nbTruePartitions; e += stride)
    {
        iter.velPartPatchCounts[e] = 0u;
        iter.velPartRowCounts[e] = 0u;
    }

    // Pass 1: Tile exclusive scan for bodyOffsets + contactBodies (gridDim.x == 1).
    uint carryR = 0u;
    uint carryC = 0u;
    for (uint tile = 0u; tile < n; tile += 256u)
    {
        const uint b = tile + tid;
        const bool isDyn = (b < n && iter.livePoses[b].isDynamic != 0u);
        const uint cnt = isDyn ? iter.bodyRowCounts[b] : 0u;
        const uint sCnt = (isDyn && uint64_t(iter.softCouplingCounts) != 0ull) ? iter.softCouplingCounts[b] : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountSpv(&sharedDesc->iterativeData, b) : 0u;
        const uint hasC = (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;

        gAvbdRigidShRow[tid] = cnt;
        gAvbdRigidShContact[tid] = hasC;
        pxgStorageGroupBarrier();

        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
            const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdRigidShRow[tid] += addR;
                gAvbdRigidShContact[tid] += addC;
            }
            pxgStorageGroupBarrier();
        }

        if (b < n)
        {
            const uint exclR = carryR + ((tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u);
            const uint exclC = carryC + ((tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u);
            iter.bodyOffsets[b] = exclR;
            iter.bodyWriteCursors[b] = exclR;
            if (hasC != 0u)
            {
                iter.contactBodies[exclC] = b;
                iter.bodyColors[b] = (hasDynPairs != 0u) ? AVBD_EMBED_MAX_U32 : 0u;
            }
            else
            {
                iter.bodyColors[b] = 0xFFFFFFFEu;
            }
        }

        carryR += gAvbdRigidShRow[255];
        carryC += gAvbdRigidShContact[255];
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        if (iter.counters->words[AVBD_CTR_NUM_ROWS] > iter.maxRows)
            iter.counters->words[AVBD_CTR_NUM_ROWS] = iter.maxRows;
        iter.bodyOffsets[n] = carryR;
        iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES] = carryC;
    }
    pxgStorageGroupBarrier();

    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (totalContactBodies == 0u)
        return;

    // Pass 2: Parallel CSR scatter over active rows.
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    for (uint r = tid; r < numRows; r += stride)
    {
        const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
        const uint bodies[2] = { row.bodyA, row.bodyB };
        for (uint s = 0u; s < 2u; ++s)
        {
            const uint b = bodies[s];
            if (b < n && iter.livePoses[b].isDynamic != 0u)
            {
                uint dst = 0u;
                InterlockedAdd(iter.bodyWriteCursors[b], 1u, dst);
                iter.bodyRowIndices[dst] = r;
            }
        }
    }
    pxgStorageGroupBarrier();

    if (hasDynPairs == 0u)
    {
        if (tid == 0u)
        {
            iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS] = 1u;
            iter.counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS] = (totalContactBodies > AVBD_GPU_PRIMAL_TAIL_MAX) ? 1u : 0u;
            iter.counters->words[AVBD_CTR_COLORED_BODIES] = totalContactBodies;
            iter.counters->words[AVBD_CTR_OVERFLOW_COUNT] = 0u;
            iter.colorOffsets[0] = 0u;
            iter.colorOffsets[1] = totalContactBodies;
        }
        for (uint k = tid; k < totalContactBodies; k += stride)
            iter.colorBodies[k] = iter.contactBodies[k];
        return;
    }

    // Pass 3a: Round 0 direct greedy local-maxima commit as color 0.
    uint localCommitted0 = 0u;
    for (uint k = tid; k < totalContactBodies; k += stride)
    {
        const uint b = iter.contactBodies[k];
        iter.bodyWriteCursors[b] = 0u;
        const uint begin = iter.bodyOffsets[b];
        const uint end = iter.bodyOffsets[b + 1u];
        const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
        bool conflict = false;

        for (uint slot = begin; slot < end; ++slot)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
            const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
            if (other >= n || iter.livePoses[other].isDynamic == 0u)
                continue;
            const uint pO = avbdRigidColorKeyFromDeg(other, iter.bodyOffsets[other + 1u] - iter.bodyOffsets[other]);
            if (pO > pB || (pO == pB && other > b))
            {
                conflict = true;
                break;
            }
        }

        if (!conflict)
        {
            iter.bodyColors[b] = 0u;
            ++localCommitted0;
        }
    }

    gAvbdRigidShContact[tid] = localCommitted0;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        iter.colorRoundCounts[0] = gAvbdRigidShContact[0];
        iter.colorCounts[0] = gAvbdRigidShContact[0];
    }
    pxgStorageGroupBarrier();

    uint coloredSoFar = iter.colorRoundCounts[0];
    if (coloredSoFar < totalContactBodies)
    {
        for (uint r = 1u; r < AVBD_GPU_MAX_COLOR_ROUNDS; ++r)
        {
            const uint roundTag = (r + 1u) << 8u;
            for (uint k = tid; k < totalContactBodies; k += stride)
            {
                const uint b = iter.contactBodies[k];
                if (iter.bodyColors[b] != AVBD_EMBED_MAX_U32)
                    continue;
                const uint begin = iter.bodyOffsets[b];
                const uint end = iter.bodyOffsets[b + 1u];
                uint usedMask = 0u;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    const uint oc = iter.bodyColors[other];
                    if (oc < AVBD_GPU_MAX_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
                iter.bodyWriteCursors[b] = roundTag | freeCol;
            }
            pxgStorageGroupBarrier();

            uint localCommitted = 0u;
            for (uint k = tid; k < totalContactBodies; k += stride)
            {
                const uint b = iter.contactBodies[k];
                if (iter.bodyColors[b] != AVBD_EMBED_MAX_U32)
                    continue;
                const uint myTag = iter.bodyWriteCursors[b];
                const uint begin = iter.bodyOffsets[b];
                const uint end = iter.bodyOffsets[b + 1u];
                const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
                bool conflict = false;

                for (uint slot = begin; slot < end; ++slot)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    if (iter.bodyWriteCursors[other] == myTag)
                    {
                        const uint pO = avbdRigidColorKeyFromDeg(other, iter.bodyOffsets[other + 1u] - iter.bodyOffsets[other]);
                        if (pO > pB || (pO == pB && other > b))
                        {
                            conflict = true;
                            break;
                        }
                    }
                }

                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    iter.bodyColors[b] = freeCol;
                    if (freeCol < AVBD_GPU_MAX_COLORS)
                    {
                        uint prev = 0u;
                        InterlockedAdd(iter.colorCounts[freeCol], 1u, prev);
                    }
                    ++localCommitted;
                }
            }

            gAvbdRigidShContact[tid] = localCommitted;
            pxgStorageGroupBarrier();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (tid < s)
                    gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u)
                iter.colorRoundCounts[r] = gAvbdRigidShContact[0];
            pxgStorageGroupBarrier();

            coloredSoFar += iter.colorRoundCounts[r];
            if (coloredSoFar >= totalContactBodies)
                break;
        }
    }

    // Pass 3b: Sort non-empty color buckets descending by count and compute offsets.
    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_GPU_MAX_COLORS; ++c)
        {
            iter.colorCursors[c] = 0u;
            if (iter.colorCounts[c] > 0u)
            {
                gAvbdRigidShRow[nAct] = c;
                ++nAct;
            }
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdRigidShRow[i];
            const uint keyCnt = iter.colorCounts[key];
            uint j = i;
            while (j > 0u && iter.colorCounts[gAvbdRigidShRow[j - 1u]] < keyCnt)
            {
                gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
                --j;
            }
            gAvbdRigidShRow[j] = key;
        }
        uint off = 0u;
        uint headCols = 0u;
        for (uint idx = 0u; idx < nAct; ++idx)
        {
            const uint origC = gAvbdRigidShRow[idx];
            const uint cnt = iter.colorCounts[origC];
            iter.colorOffsets[idx] = off;
            iter.colorCursors[origC] = off;
            off += cnt;
            if (cnt > AVBD_GPU_PRIMAL_TAIL_MAX)
                headCols = idx + 1u;
        }
        iter.colorOffsets[nAct] = off;
        iter.counters->words[AVBD_CTR_COLORED_BODIES] = off;
        iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS] = nAct;
        iter.counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS] = headCols;
        iter.counters->words[AVBD_CTR_OVERFLOW_COUNT] = 0u;
    }
    pxgStorageGroupBarrier();

    // Pass 3c: Scatter contact bodies into dense per-color contiguous lists.
    for (uint k = tid; k < totalContactBodies; k += stride)
    {
        const uint b = iter.contactBodies[k];
        const uint col = iter.bodyColors[b];
        if (col < AVBD_GPU_MAX_COLORS)
        {
            uint dst = 0u;
            InterlockedAdd(iter.colorCursors[col], 1u, dst);
            iter.colorBodies[dst] = b;
        }
        else
        {
            uint dst = 0u;
            InterlockedAdd(iter.counters->words[AVBD_CTR_OVERFLOW_COUNT], 1u, dst);
            iter.overflowBodies[dst] = b;
        }
    }
}

// ===========================================================================
// SPIR-V Kernel 5: avbdGpuPrimalDualCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPrimalDualCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint useSharedPose,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (numRows == 0u && totalContactBodies == 0u)
        return;

    const uint numColors = iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS];
    const uint overflowCount = iter.counters->words[AVBD_CTR_OVERFLOW_COUNT];
    const float dt = sharedDesc->dt;
    const uint tid = gtid.x;
    const uint stride = 256u;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint iterCap = (iter.maxPositionIterationsCap > 0u) ? iter.maxPositionIterationsCap : 32u;
    const uint totalIters = clamp(iter.maxPositionIterations, 1u, iterCap);

    for (uint it = 0u; it < totalIters; ++it)
    {
        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = iter.colorOffsets[c];
            const uint cEnd = iter.colorOffsets[c + 1u];
            for (uint k = cBegin + tid; k < cEnd; k += stride)
                avbdSolvePrimalBodySpv(iter.colorBodies[k], poses, &sharedDesc->iterativeData);
            pxgStorageGroupBarrier();
        }

        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                    avbdSolvePrimalBodySpv(iter.overflowBodies[k], poses, &sharedDesc->iterativeData);
            }
            pxgStorageGroupBarrier();
        }

        for (uint r = tid; r < numRows; r += stride)
        {
            if ((iter.rowsPrimal[r].flags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
                avbdUpdateDualRowSpv(r, poses, &sharedDesc->iterativeData, dt);
        }
        pxgStorageGroupBarrier();
    }
}

// ===========================================================================
// SPIR-V Kernel 6: avbdGpuVelocityPrepareLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelocityPrepareLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = pxgGridDimX() * 256u;

    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
    {
        for (uint e = tid; e < iter.maxEdgeWarm; e += stride)
        {
            const uint count = min(iter.edgeWarmCountPrev[e], AVBD_GPU_MAX_WARM_PER_EDGE);
            iter.edgeWarmCountCurr[e] = count;
            for (uint k = 0u; k < count; ++k)
            {
                const uint64_t r = uint64_t(e) * uint64_t(AVBD_GPU_MAX_WARM_PER_EDGE) + uint64_t(k);
                iter.edgeWarmCurr[r] = iter.edgeWarmPrev[r];
            }
        }
        return;
    }

    const uint numSolverBodies = iter.totalBodies;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    const float dt = sharedDesc->dt;
    const float invDt = sharedDesc->invDtF32;

    // Stage 1: Velocity Start
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        iter.velBodyEpoch[b] = 0u;
        if (b == 0u)
        {
            AvbdVelocityPair z;
            z.linear = pxgVec3Zero();
            z.angular = pxgVec3Zero();
            iter.velocities[0] = z;
            continue;
        }
        const AvbdGpuLivePose lp = iter.livePoses[b];
        const AvbdGpuBodyCold body = iter.bodiesCold[b];
        if (lp.isDynamic == 0u)
        {
            AvbdVelocityPair vp;
            vp.linear = body.velocity;
            vp.angular = body.angularVelocity;
            iter.velocities[b] = vp;
            continue;
        }
        const bool hasContact = (iter.bodyRowCounts[b] != 0u);
        const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
        const bool freeMotion = !hasContact && (body.pairLane == 0u) &&
            avbdVec3Eq(lp.p, bp.target) && avbdQuatEq(lp.q, bp.rotationTarget);
        PxgVec3 v = (body.pairLane != 0u)
            ? iter.velocities[b].linear
            : ((hasContact || freeMotion) ? body.velocity : ((lp.p - body.startPose.p) * invDt));
        PxgVec3 w = (body.pairLane != 0u)
            ? iter.velocities[b].angular
            : ((hasContact || freeMotion) ? body.angularVelocity : (avbdEmbedQuatDeltaApply(body.startPose.q, lp.q) * invDt));

        v = v * body.limitLinDecay;
        const float linSq = pxgDot(v, v);
        if (linSq > body.limitLinSq && linSq > 1.0e-12f)
            v = v * sqrt(body.limitLinSq / linSq);

        w = w * body.limitAngDecay;
        const float angSq = pxgDot(w, w);
        if (angSq > body.limitAngSq && angSq > 1.0e-12f)
            w = w * sqrt(body.limitAngSq / angSq);

        AvbdVelocityPair outV;
        outV.linear = avbdMaskLockedLinear(v, body.lockFlags);
        outV.angular = avbdMaskLockedAngular(w, body.lockFlags);
        iter.velocities[b] = outV;
    }

    // Stage 2: Velocity Prepare + Next-frame Warm Entry Recording
    for (uint i = tid; i < numRows; i += stride)
    {
        const AvbdGpuRowPrimal rowP = iter.rowsPrimal[i];
        const AvbdGpuRowCold rowC = iter.rowsCold[i];
        const AvbdGpuDual dual = iter.duals[i];
        const PxgVec3 t1 = pxgCross(rowP.n, rowP.t0);
        const uint b0 = rowP.bodyA;
        const uint b1 = rowP.bodyB;
        const PxgVec3 rA = ((rowP.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rowP.normalArmA : rowP.tangentArmA;
        const PxgVec3 rB = ((rowP.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rowP.normalArmB : rowP.tangentArmB;

        if (rowC.edgeIndex < iter.maxEdgeWarm)
        {
            uint slot = 0u;
            InterlockedAdd(iter.edgeWarmCountCurr[rowC.edgeIndex], 1u, slot);
            if (slot < AVBD_GPU_MAX_WARM_PER_EDGE)
            {
                AvbdGpuWarmEntry entry;
                entry.detectionRA = rowC.detectionArm0;
                entry.nodeA = rowC.nodeIndexA;
                entry.detectionRB = rowC.detectionArm1;
                entry.nodeB = rowC.nodeIndexB;
                entry.rA = rA;
                entry.dualForceX = dual.force.x;
                entry.rB = rB;
                entry.dualForceY = dual.force.y;
                entry.dualPenalty = dual.penalty;
                entry.dualForceZ = dual.force.z;
                avbdWarmPackAxes(rowP.n, rowP.t0, entry.packedAxes[0], entry.packedAxes[1], entry.packedAxes[2]);
                entry.stick = dual.stick;
                iter.edgeWarmCurr[uint64_t(rowC.edgeIndex) * uint64_t(AVBD_GPU_MAX_WARM_PER_EDGE) + uint64_t(slot)] = entry;
            }
        }

        const bool dynA = (b0 < iter.totalBodies) && (iter.livePoses[b0].isDynamic != 0u);
        const bool dynB = (b1 < iter.totalBodies) && (iter.livePoses[b1].isDynamic != 0u);
        const bool particleOnlyCoupled = ((rowP.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u) &&
            (!dynA || iter.bodiesCold[b0].pairLane == 2u) &&
            (!dynB || iter.bodiesCold[b1].pairLane == 2u);
        if ((rowP.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u && !particleOnlyCoupled)
        {
            AvbdGpuVelNormalCoreRO roCore;
            roCore.n = pxgVec3Zero();
            roCore.normalEffectiveMass = 0.0f;
            roCore.normalTarget = 0.0f;
            roCore.maxNormalImpulse = 0.0f;
            roCore.invMassA = 0.0f;
            roCore.invMassB = 0.0f;
            roCore.bodyA = 0u;
            roCore.bodyB = 0u;
            roCore.flags = 0u;
            roCore.origRowIdx = i;
            iter.velNormalCoreRO[i] = roCore;

            AvbdGpuVelStateRW st;
            st.normalImpulse = max(0.0f, -dual.force.x * dt);
            st.tangentImpulse0 = -dual.force.y * dt;
            st.tangentImpulse1 = -dual.force.z * dt;
            st.flags = 0u;
            iter.velStateRW[i] = st;
            continue;
        }

        PxgVec3 fresh[2];
        fresh[0] = rowP.normalArmA;
        fresh[1] = rowP.normalArmB;
        float incoming = 0.0f;
        float incomingStart = 0.0f;
        for (uint s = 0u; s < 2u; ++s)
        {
            const uint b = (s != 0u) ? b1 : b0;
            if (b == AVBD_EMBED_MAX_U32)
                continue;
            const AvbdGpuBodyCold body = iter.bodiesCold[b];
            const AvbdGpuLivePose lp = iter.livePoses[b];
            const PxgVec3 nArm = (s != 0u) ? rowP.normalArmB : rowP.normalArmA;
            const PxgVec3 arm = pxgQuatRotate(body.startPose.q, nArm);
            const float speed = pxgDot(rowP.n, body.velocity + pxgCross(body.angularVelocity, arm));
            incoming += (s != 0u) ? -speed : speed;
            float startSpeed = speed;
            if (b < iter.numRigidBodies && uint64_t(solverCoreDesc) != 0ull && uint64_t(solverCoreDesc->solverBodyDataPool) != 0ull)
            {
                const PxgSolverBodyData bd = solverCoreDesc->solverBodyDataPool[b];
                const PxgVec3 v0 = pxgVec3(bd.initialLinVelXYZ_invMassW.x, bd.initialLinVelXYZ_invMassW.y, bd.initialLinVelXYZ_invMassW.z);
                const PxgVec3 w0 = pxgVec3(bd.initialAngVelXYZ_penBiasClamp.x, bd.initialAngVelXYZ_penBiasClamp.y, bd.initialAngVelXYZ_penBiasClamp.z);
                startSpeed = pxgDot(rowP.n, v0 + pxgCross(w0, arm));
            }
            incomingStart += (s != 0u) ? -startSpeed : startSpeed;
            fresh[s] = lp.p + pxgQuatRotate(lp.q, nArm);
        }

        const float gap = pxgDot(rowP.n, fresh[0] - fresh[1]) + rowC.offset;
        PxgVec3 velN = rowP.n;
        PxgVec3 velT0 = rowP.t0;
        PxgVec3 velT1 = t1;
        if (rowC.sphereMask == 3u)
        {
            PxgVec3 n = fresh[0] - fresh[1];
            const float nLen = sqrt(pxgDot(n, n));
            if (nLen > 0.0f)
            {
                n = n * (1.0f / nLen);
                const PxgVec3 u = velN;
                const PxgVec3 c = pxgCross(u, n);
                const float dVal = pxgDot(u, n);
                PxgQuat q = (dVal > -1.0f)
                    ? pxgQuat(c.x, c.y, c.z, 1.0f + dVal)
                    : ((abs(u.x) < 0.1f) ? pxgQuat(0.0f, u.z, -u.y, 0.0f) : pxgQuat(u.y, -u.x, 0.0f, 0.0f));
                q = avbdQuatNormalized(q);
                velN = n;
                velT0 = pxgQuatRotate(q, velT0);
                velT1 = pxgQuatRotate(q, velT1);
            }
        }
        if ((rowC.sphereMask & 1u) != 0u)
            fresh[0] = fresh[0] + velN * rowC.sphereRadius0;
        if ((rowC.sphereMask & 2u) != 0u)
            fresh[1] = fresh[1] + velN * rowC.sphereRadius1;
        const PxgVec3 common = (rowC.sphereMask == 1u) ? fresh[0]
            : ((rowC.sphereMask == 2u) ? fresh[1] : ((fresh[0] + fresh[1]) * 0.5f));

        const bool activeRow = (dual.force.x < 0.0f) || (gap <= 0.0f);
        const float approach = -incoming;
        const bool impact = (incoming < iter.bounceThreshold) &&
            (activeRow || (dt > 0.0f && approach * dt > rowC.normalC0));
        const bool active = impact || activeRow;
        const bool finiteBudget = (rowP.minForce > -1.0e15f);
        const float maxNormalImp = finiteBudget ? max(0.0f, -rowP.minForce * dt) : PXG_MAX_F32;
        float normalTarget = 0.0f;
        if (impact && rowC.restitution > 0.0f)
        {
            float bounceSpeed = approach;
            if (rowC.normalC0 > 0.0f && dt > 0.0f)
            {
                const float gStep = max(0.0f, incomingStart - incoming);
                if (gStep > 0.0f)
                {
                    const float halfG = 0.5f * gStep;
                    const float gC0 = (gStep * invDt) * min(rowC.normalC0, approach * dt);
                    const float aShift = max(0.0f, approach - halfG);
                    bounceSpeed = halfG + sqrt(aShift * aShift + 2.0f * gC0);
                }
            }
            normalTarget = rowC.restitution * bounceSpeed;
        }

        float nImp = 0.0f;
        float tImp0 = 0.0f;
        float tImp1 = 0.0f;
        if (rowC.fresh == 0u && !finiteBudget && !particleOnlyCoupled)
        {
            nImp = max(0.0f, -dual.force.x * dt);
            tImp0 = -dual.force.y * dt;
            tImp1 = -dual.force.z * dt;
        }
        if (rowP.friction > 0.0f)
            avbdProjectCoulomb(nImp, rowP.friction, tImp0, tImp1);
        else
        {
            tImp0 = 0.0f;
            tImp1 = 0.0f;
        }

        AvbdGpuVelNormalCoreRO roCore;
        roCore.n = velN;
        roCore.normalEffectiveMass = 0.0f;
        roCore.normalTarget = normalTarget;
        roCore.maxNormalImpulse = maxNormalImp;
        roCore.invMassA = 0.0f;
        roCore.invMassB = 0.0f;
        roCore.bodyA = b0;
        roCore.bodyB = b1;
        roCore.flags = 0u;
        roCore.origRowIdx = i;

        AvbdGpuVelNormalAngRO roAng;
        roAng.armA = pxgVec3Zero();
        roAng.armB = pxgVec3Zero();
        roAng.spin0A = pxgVec3Zero();
        roAng.spin0B = pxgVec3Zero();

        AvbdGpuVelTangentRO roT;
        roT.t0 = velT0;
        roT.friction = rowP.friction;
        roT.normalResponse = pxgVec3Zero();
        roT.tangentStep = 0.0f;
        roT.tangentInverse = pxgVec3Zero();
        roT.slidingFriction = rowP.slidingFriction;
        roT.spin1A = pxgVec3Zero();
        roT.spin2A = pxgVec3Zero();
        roT.spin1B = pxgVec3Zero();
        roT.spin2B = pxgVec3Zero();

        float diag[3] = { 0.0f, 0.0f, 0.0f };
        float cross = 0.0f;
        uint vFlags = 0u;
        PxgVec3 normalResp = pxgVec3Zero();
        bool isoOk = true;
        float isoArm[2] = { 0.0f, 0.0f };
        float isoArmInvI[2] = { 0.0f, 0.0f };

        for (uint s = 0u; s < 2u; ++s)
        {
            const uint b = (s != 0u) ? b1 : b0;
            if (b == AVBD_EMBED_MAX_U32)
                continue;
            const AvbdGpuLivePose lp = iter.livePoses[b];
            const PxgVec3 arm = common - lp.p;
            if (s == 0u)
                roAng.armA = arm;
            else
                roAng.armB = arm;

            if (lp.isDynamic == 0u)
            {
                if (b != 0u && !avbdVec3IsZero(iter.bodiesCold[b].angularVelocity))
                    isoOk = false;
                continue;
            }

            const AvbdGpuBodyCold body = iter.bodiesCold[b];
            const uint lf = body.lockFlags;
            if (isoOk)
            {
                const float ix = body.invInertia.x;
                const PxgVec3 ac = pxgCross(arm, velN);
                const float armCrossSq = pxgDot(ac, ac);
                if (lf != 0u ||
                    abs(ix - body.invInertia.y) > 1.0e-6f * ix ||
                    abs(ix - body.invInertia.z) > 1.0e-6f * ix ||
                    armCrossSq > 1.0e-10f * max(1.0f, pxgDot(arm, arm)))
                {
                    isoOk = false;
                }
                else
                {
                    const float armS = pxgDot(arm, velN);
                    isoArm[s] = armS;
                    isoArmInvI[s] = armS * ix;
                }
            }

            const PxgVec3 im3 = pxgVec3(
                (lf & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : body.invMass,
                (lf & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : body.invMass,
                (lf & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : body.invMass);

            if (s == 0u)
            {
                vFlags |= AVBD_VEL_DYN_A | ((lf & 7u) << AVBD_VEL_LOCK_LIN_A_SHIFT);
                roCore.invMassA = body.invMass;
            }
            else
            {
                vFlags |= AVBD_VEL_DYN_B | ((lf & 7u) << AVBD_VEL_LOCK_LIN_B_SHIFT);
                roCore.invMassB = body.invMass;
            }

            PxgVec3 dir[3];
            dir[0] = velN; dir[1] = velT0; dir[2] = velT1;
            PxgVec3 spinFree[3];
            for (uint k = 0u; k < 3u; ++k)
            {
                const PxgVec3 d = dir[k];
                const PxgVec3 jAng = avbdMaskLockedAngular(pxgCross(arm, d), lf);
                const PxgVec3 local = pxgQuatRotateInv(body.startPose.q, jAng);
                const PxgVec3 weighted = pxgMul(local, body.invInertia);
                spinFree[k] = avbdMaskLockedAngular(pxgQuatRotate(body.startPose.q, weighted), lf);

                const PxgVec3 linResp = pxgVec3(d.x * im3.x, d.y * im3.y, d.z * im3.z);
                diag[k] += pxgDot(d, linResp) + pxgDot(jAng, spinFree[k]);
                if (k == 0u)
                    normalResp = normalResp + linResp + pxgCross(spinFree[0], arm);
            }
            if (s == 0u)
            {
                roAng.spin0A = spinFree[0];
                roT.spin1A = spinFree[1];
                roT.spin2A = spinFree[2];
            }
            else
            {
                roAng.spin0B = spinFree[0];
                roT.spin1B = spinFree[1];
                roT.spin2B = spinFree[2];
            }

            const PxgVec3 jAng2 = avbdMaskLockedAngular(pxgCross(arm, velT1), lf);
            const PxgVec3 linResp1 = pxgVec3(velT0.x * im3.x, velT0.y * im3.y, velT0.z * im3.z);
            cross += pxgDot(velT1, linResp1) + pxgDot(jAng2, spinFree[1]);
        }

        roT.normalResponse = normalResp;
        if (active && diag[0] > 0.0f)
        {
            roCore.normalEffectiveMass = 1.0f / diag[0];
            vFlags |= AVBD_VEL_SOLVE_NORMAL;
            if ((rowP.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u &&
                (b0 == AVBD_EMBED_MAX_U32 || b0 == 0u || (rowC.sphereMask & 1u) != 0u) &&
                (b1 == AVBD_EMBED_MAX_U32 || b1 == 0u || (rowC.sphereMask & 2u) != 0u))
            {
                vFlags |= AVBD_VEL_ZERO_SPIN;
                roAng.spin0A = pxgVec3Zero();
                roAng.spin0B = pxgVec3Zero();
            }
            if (rowP.friction > 0.0f)
            {
                float tStep = 0.0f;
                PxgVec3 tInv = pxgVec3Zero();
                if (avbdComputeTangentMetric(diag[1], diag[2], cross, tStep, tInv))
                {
                    vFlags |= AVBD_VEL_SOLVE_TANGENT;
                    roT.tangentStep = tStep;
                    roT.tangentInverse = tInv;
                }
            }
            if (isoOk && ((vFlags & AVBD_VEL_ZERO_SPIN) != 0u))
            {
                if ((vFlags & AVBD_VEL_SOLVE_TANGENT) != 0u)
                {
                    const float maxD = max(diag[1], diag[2]);
                    if (rowP.slidingFriction < rowP.friction ||
                        abs(cross) > 1.0e-6f * maxD || abs(diag[1] - diag[2]) > 1.0e-6f * maxD)
                        isoOk = false;
                }
                if (isoOk)
                    vFlags |= AVBD_VEL_ISO_SPHERE;
            }
        }
        roCore.flags = vFlags;

        AvbdGpuVelStateRW st;
        st.normalImpulse = 0.0f;
        st.tangentImpulse0 = 0.0f;
        st.tangentImpulse1 = 0.0f;
        st.flags = vFlags;
        if ((vFlags & AVBD_VEL_SOLVE_NORMAL) != 0u)
        {
            st.normalImpulse = nImp;
            st.tangentImpulse0 = tImp0;
            st.tangentImpulse1 = tImp1;
            if (rowC.partitionId >= iter.nbTruePartitions)
            {
                const uint dynBody = ((vFlags & AVBD_VEL_DYN_A) != 0u) ? b0 : b1;
                iter.velBodyHasStatic[dynBody] = 1u;
            }
        }

        iter.velNormalCoreRO[i] = roCore;
        if ((vFlags & AVBD_VEL_ISO_SPHERE) != 0u)
        {
            AvbdVelIsoTangentVal roIso;
            roIso.t0 = velT0;
            roIso.friction = rowP.friction;
            roIso.tangentStep = roT.tangentStep;
            roIso.invTangentStep = (roT.tangentStep > 0.0f) ? (1.0f / roT.tangentStep) : 0.0f;
            roIso.armA = isoArm[0];
            roIso.armB = isoArm[1];
            roIso.armInvIA = isoArmInvI[0];
            roIso.armInvIB = isoArmInvI[1];
            roIso.normalRespT0 = pxgDot(normalResp, velT0);
            roIso.normalRespT1 = pxgDot(normalResp, velT1);
            iter.velNormalAngRO[i] = avbdPackIsoSpv(roIso);
        }
        else
        {
            iter.velNormalAngRO[i] = roAng;
            iter.velTangentRO[i] = roT;
        }
        iter.velStateRW[i] = st;
    }
}

// ===========================================================================
// SPIR-V Kernel 7: avbdGpuVelocitySolveCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelocitySolveCoopLaunch(
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint useSharedVel,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint numSolverBodies = iter.totalBodies;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    if (numRows == 0u)
        return;

    const uint tid = gtid.x;
    const uint stride = 256u;
    const uint nbParts = iter.nbTruePartitions;
    const uint dynPatches = min(iter.maxPatchMeta, prepareDesc->numContactBatches * 32u);

    // Prologue 1
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        if (iter.velBodyHasStatic[b] != 0u)
        {
            uint dst = 0u;
            InterlockedAdd(iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT], 1u, dst);
            iter.velStaticBodies[dst] = b;
        }
    }
    if (nbParts > 0u)
    {
        for (uint slot = tid; slot < dynPatches; slot += stride)
        {
            const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
            if (pm.rowCount == 0u || pm.isDynamicPair == 0u || pm.partitionId >= nbParts)
                continue;
            uint act = 0u;
            const uint rEnd = pm.rowStart + pm.rowCount;
            for (uint r = pm.rowStart; r < rEnd; ++r)
            {
                if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    ++act;
            }
            if (act > 0u)
            {
                uint prev = 0u;
                InterlockedAdd(iter.velPartPatchCounts[pm.partitionId], 1u, prev);
                InterlockedAdd(iter.velPartRowCounts[pm.partitionId], act, prev);
            }
        }
    }
    pxgStorageGroupBarrier();

    // Prologue 1b (single-workgroup linear prefix scan)
    if (tid == 0u)
    {
        uint patchOff = 0u;
        uint rowOff = 0u;
        uint activeP = 0u;
        for (uint p = 0u; p < nbParts; ++p)
        {
            const uint pCnt = iter.velPartPatchCounts[p];
            const uint rCnt = iter.velPartRowCounts[p];
            AvbdGpuSpan base;
            base.x = patchOff;
            base.y = rowOff;
            iter.velPartBases[p] = base;
            iter.velPartPatchCursors[p] = 0u;
            iter.velPartRowCursors[p] = 0u;
            if (pCnt > 0u)
            {
                iter.velPartPatchOffsets[activeP] = patchOff;
                iter.velPartSingleRowBases[activeP] = (pCnt == rCnt) ? rowOff : AVBD_EMBED_MAX_U32;
                ++activeP;
                patchOff += pCnt;
                rowOff += rCnt;
            }
        }
        iter.velPartPatchOffsets[activeP] = patchOff;
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_PATCHES] = patchOff;
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] = rowOff;
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS] = 0u;
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS] = activeP;
        iter.counters->words[AVBD_CTR_VEL_HEAD_PARTS] = activeP;
    }
    pxgStorageGroupBarrier();

    const uint numStaticVelBodies = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    const uint totalActiveDynRows = iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS];
    const uint nbActiveParts = iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS];

    // Prologue 2: Compact active dynamic & static rows
    if (totalActiveDynRows > 0u || numStaticVelBodies > 0u)
    {
        if (totalActiveDynRows > 0u)
        {
            for (uint slot = tid; slot < dynPatches; slot += stride)
            {
                const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
                if (pm.rowCount == 0u || pm.isDynamicPair == 0u || pm.partitionId >= nbParts)
                    continue;
                uint act = 0u;
                const uint rEnd = pm.rowStart + pm.rowCount;
                for (uint r = pm.rowStart; r < rEnd; ++r)
                {
                    if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                        ++act;
                }
                if (act == 0u)
                    continue;

                const uint partId = pm.partitionId;
                const AvbdGpuSpan base = iter.velPartBases[partId];
                uint pLocal = 0u;
                InterlockedAdd(iter.velPartPatchCursors[partId], 1u, pLocal);
                const uint pDst = base.x + pLocal;
                const bool allSingle = (iter.velPartPatchCounts[partId] == iter.velPartRowCounts[partId]);
                uint rLocal = pLocal;
                if (!allSingle)
                    InterlockedAdd(iter.velPartRowCursors[partId], act, rLocal);
                const uint rDst = base.y + rLocal;
                if (!allSingle)
                {
                    AvbdGpuSpan sp;
                    sp.x = rDst;
                    sp.y = act;
                    iter.velPackedPatchSpans[pDst] = sp;
                }

                uint outR = rDst;
                for (uint r = pm.rowStart; r < rEnd; ++r)
                {
                    const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
                    if ((roCore.flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    {
                        iter.velPackedNormalCoreRO[outR] = roCore;
                        iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
                        if ((roCore.flags & AVBD_VEL_ISO_SPHERE) == 0u)
                            iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
                        iter.velPackedStateRW[outR] = iter.velStateRW[r];
                        ++outR;
                    }
                }
            }
        }

        for (uint k = tid; k < numStaticVelBodies; k += stride)
        {
            const uint b = iter.velStaticBodies[k];
            const uint begin = iter.bodyOffsets[b];
            const uint end = iter.bodyOffsets[b + 1u];
            uint sAct = 0u;
            for (uint slot = begin; slot < end; ++slot)
            {
                const uint r = iter.bodyRowIndices[slot];
                if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u && iter.rowsCold[r].partitionId >= nbParts)
                    ++sAct;
            }
            if (sAct == 0u)
            {
                AvbdGpuSpan z; z.x = 0u; z.y = 0u;
                iter.velStaticBodySpans[k] = z;
                continue;
            }
            uint sOff = 0u;
            InterlockedAdd(iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS], sAct, sOff);
            const uint sBase = totalActiveDynRows + sOff;
            AvbdGpuSpan sp; sp.x = sBase; sp.y = sAct;
            iter.velStaticBodySpans[k] = sp;
            uint outR = sBase;
            for (uint slot = begin; slot < end; ++slot)
            {
                const uint r = iter.bodyRowIndices[slot];
                const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
                if ((roCore.flags & AVBD_VEL_SOLVE_NORMAL) != 0u && iter.rowsCold[r].partitionId >= nbParts)
                {
                    iter.velPackedNormalCoreRO[outR] = roCore;
                    iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
                    if ((roCore.flags & AVBD_VEL_ISO_SPHERE) == 0u)
                        iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
                    iter.velPackedStateRW[outR] = iter.velStateRW[r];
                    ++outR;
                }
            }
        }
        pxgStorageGroupBarrier();
    }

    const uint totalActiveAllRows = totalActiveDynRows + iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS];

    // Stage 3: Coalesced Active-Only Velocity Solve
    if (nbActiveParts == 0u)
    {
        for (uint k = tid; k < numStaticVelBodies; k += stride)
        {
            const AvbdGpuSpan span = iter.velStaticBodySpans[k];
            const uint rBegin = span.x;
            const uint rEnd = rBegin + span.y;
            if (rBegin == rEnd)
                continue;
            AvbdMaterialResidual unused = avbdMaterialResidualInit();
            bool dummyDirty = false;
            for (uint r = rBegin; r < rEnd; ++r)
            {
                const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                    avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                        st, unused, dummyDirty, (uint*)0, 0u, 0u, false);
                else
                    avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                        st, unused, dummyDirty, (uint*)0, 0u, 0u, false);
            }

            const uint staticVelCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
            for (uint phase = 1u; phase <= 2u; ++phase)
            {
                for (uint sweep = 1u; sweep <= staticVelCap; ++sweep)
                {
                    bool preDirty = false;
                    for (uint r = rBegin; r < rEnd; ++r)
                    {
                        const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                        AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                        if (phase == 1u)
                            avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                                st, unused, preDirty, (uint*)0, 0u, false, true);
                        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                            avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                                st, unused, preDirty, (uint*)0, 0u, 1u, true);
                        else
                            avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                                st, unused, preDirty, (uint*)0, 0u, 1u, true);
                        iter.velPackedStateRW[r] = st;
                    }
                    if (preDirty && sweep < staticVelCap)
                        continue;
                    AvbdMaterialResidual residual = avbdMaterialResidualInit();
                    for (uint r = rBegin; r < rEnd; ++r)
                    {
                        const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                        AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                        if (phase == 1u)
                            avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                                st, residual, dummyDirty, (uint*)0, 0u, true, false);
                        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                            avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                                st, residual, dummyDirty, (uint*)0, 0u, 2u, false);
                        else
                            avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                                st, residual, dummyDirty, (uint*)0, 0u, 2u, false);
                    }
                    if (avbdMaterialResidualConverged(residual))
                        break;
                }
            }
        }
        pxgStorageGroupBarrier();
    }
    else
    {
        // Mode 0: Replay
        {
            bool dummyDirty = false;
            if (numStaticVelBodies > 0u)
            {
                for (uint k = tid; k < numStaticVelBodies; k += stride)
                {
                    const AvbdGpuSpan span = iter.velStaticBodySpans[k];
                    const uint rEnd = span.x + span.y;
                    for (uint r = span.x; r < rEnd; ++r)
                        avbdVelVisitPackedRowSpv(iter, 0u, r, false, dummyDirty, 0u, false);
                }
                pxgStorageGroupBarrier();
            }
            for (uint p = 0u; p < nbActiveParts; ++p)
            {
                const uint pBegin = iter.velPartPatchOffsets[p];
                const uint pEnd = iter.velPartPatchOffsets[p + 1u];
                const uint singleRowBase = iter.velPartSingleRowBases[p];
                for (uint pi = pBegin + tid; pi < pEnd; pi += stride)
                {
                    AvbdGpuSpan span;
                    if (singleRowBase != AVBD_EMBED_MAX_U32)
                    {
                        span.x = singleRowBase + (pi - pBegin);
                        span.y = 1u;
                    }
                    else
                        span = iter.velPackedPatchSpans[pi];
                    const uint rEnd = span.x + span.y;
                    for (uint r = span.x; r < rEnd; ++r)
                        avbdVelVisitPackedRowSpv(iter, 0u, r, false, dummyDirty, 0u, false);
                }
                pxgStorageGroupBarrier();
            }
        }

        // Phase 1 (Normal) & Phase 2 (Friction)
        const bool denseVel = (totalActiveAllRows > 1024u && nbActiveParts >= 4u);
        const uint posIters = max(1u, iter.maxPositionIterations);
        const uint velIters = max(1u, iter.maxVelocityIterations);
        const uint velCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
        const uint effVelBudget = max(posIters, velIters * 2u);
        const uint maxNormalSweeps = denseVel ? clamp(effVelBudget * 2u, min(8u, velCap), velCap) : velCap;
        const uint maxFrictionSweeps = denseVel ? clamp(effVelBudget * 3u, min(12u, velCap), velCap) : velCap;
        uint checkEpoch = 0u;
        for (uint phase = 1u; phase <= 2u; ++phase)
        {
            const uint phaseBase = (phase == 1u) ? 1u : 64u;
            const uint maxSweeps = (phase == 1u) ? maxNormalSweeps : maxFrictionSweeps;
            for (uint sweep = 1u; sweep <= maxSweeps; ++sweep)
            {
                const uint sweepTag = phaseBase + sweep;
                const uint dirtyEpoch = (sweep < maxSweeps) ? (++checkEpoch) : 0u;
                const bool trackDirty = (dirtyEpoch != 0u);
                const bool useEpochSkip = (sweep >= 2u);
                bool localDirty = false;

                if (numStaticVelBodies > 0u)
                {
                    for (uint k = tid; k < numStaticVelBodies; k += stride)
                    {
                        const AvbdGpuSpan span = iter.velStaticBodySpans[k];
                        const uint rEnd = span.x + span.y;
                        for (uint r = span.x; r < rEnd; ++r)
                            avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
                    }
                    pxgStorageGroupBarrier();
                }

                for (uint p = 0u; p < nbActiveParts; ++p)
                {
                    const uint pBegin = iter.velPartPatchOffsets[p];
                    const uint pEnd = iter.velPartPatchOffsets[p + 1u];
                    const uint singleRowBase = iter.velPartSingleRowBases[p];
                    for (uint pi = pBegin + tid; pi < pEnd; pi += stride)
                    {
                        AvbdGpuSpan span;
                        if (singleRowBase != AVBD_EMBED_MAX_U32)
                        {
                            span.x = singleRowBase + (pi - pBegin);
                            span.y = 1u;
                        }
                        else
                            span = iter.velPackedPatchSpans[pi];
                        const uint rEnd = span.x + span.y;
                        for (uint r = span.x; r < rEnd; ++r)
                            avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
                    }
                    pxgStorageGroupBarrier();
                }

                if (sweep >= maxSweeps)
                    break;

                gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
                pxgStorageGroupBarrier();
                for (uint s = 128u; s > 0u; s >>= 1u)
                {
                    if (tid < s)
                        gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
                    pxgStorageGroupBarrier();
                }
                if (gAvbdRigidShRow[0] != 0u)
                    continue;

                bool localPending = false;
                bool dummyDirty = false;
                for (uint r = tid; r < totalActiveAllRows; r += stride)
                {
                    AvbdMaterialResidual res = avbdMaterialResidualInit();
                    const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                    AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                    if (phase == 1u)
                        avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, res, dummyDirty, (uint*)0, 0u, true, false);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                            st, res, dummyDirty, (uint*)0, 0u, 2u, false);
                    else
                        avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                            st, res, dummyDirty, (uint*)0, 0u, 2u, false);
                    if (!avbdMaterialResidualConverged(res))
                        localPending = true;
                }
                gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
                pxgStorageGroupBarrier();
                for (uint s = 128u; s > 0u; s >>= 1u)
                {
                    if (tid < s)
                        gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
                    pxgStorageGroupBarrier();
                }
                if (gAvbdRigidShRow[0] == 0u)
                    break;
            }
        }
    }

    // Scatter packed impulses back to original row order.
    if (totalActiveAllRows > 0u)
    {
        for (uint r = tid; r < totalActiveAllRows; r += stride)
        {
            const uint origRowIdx = iter.velPackedNormalCoreRO[r].origRowIdx;
            iter.velStateRW[origRowIdx] = iter.velPackedStateRW[r];
        }
        pxgStorageGroupBarrier();
    }

    // Stage 4: Force Buffer & Threshold Stream Writeback.
    const uint actualContactBatches = prepareDesc->numContactBatches + prepareDesc->numStaticContactBatches +
        prepareDesc->numArtiContactBatches + prepareDesc->numArtiStaticContactBatches + prepareDesc->numArtiSelfContactBatches;
    const uint totalPatches = min(iter.maxPatchMeta, actualContactBatches * 32u);
    for (uint slot = tid; slot < totalPatches; slot += stride)
    {
        const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
        if (pm.rowCount == 0u)
            continue;

        float totalNormalImpulse = 0.0f;
        const uint rowEnd = pm.rowStart + pm.rowCount;
        for (uint r = pm.rowStart; r < rowEnd; ++r)
        {
            const AvbdGpuVelStateRW st = iter.velStateRW[r];
            if (!avbdIsFiniteF(st.normalImpulse) || !avbdIsFiniteF(st.tangentImpulse0) || !avbdIsFiniteF(st.tangentImpulse1))
            {
                uint prev = 0u;
                InterlockedOr(iter.counters->words[AVBD_CTR_INVALID], 1u, prev);
            }
            const float nImp = st.normalImpulse;
            totalNormalImpulse += nImp;
            const uint wbIdx = iter.rowsCold[r].writebackIndex;
            if (wbIdx != AVBD_EMBED_MAX_U32)
                solverCoreDesc->forceBuffer[wbIdx] = nImp;
        }

        if (pm.hasForceThreshold == 0u || totalNormalImpulse == 0.0f ||
            pm.bodyA >= iter.numRigidBodies || pm.bodyB >= iter.numRigidBodies)
            continue;

        const PxgSolverBodyData bd0 = solverCoreDesc->solverBodyDataPool[pm.bodyA];
        const PxgSolverBodyData bd1 = solverCoreDesc->solverBodyDataPool[pm.bodyB];
        const float rt0 = bd0.reportThreshold;
        const float rt1 = bd1.reportThreshold;
        if (rt0 < PXG_MAX_F32 || rt1 < PXG_MAX_F32)
        {
            PxgThresholdStreamElement elt;
            elt.shapeInteraction = pm.shapeInteraction;
            elt.normalForce = totalNormalImpulse;
            elt.threshold = min(rt0, rt1);
            elt.nodeIndexA = bd0.islandNodeIndex;
            elt.nodeIndexB = bd1.islandNodeIndex;
            elt.accumulatedForce = 0.0f;
            elt.pad = 0u;
            pxgOrderNodeIndex(elt.nodeIndexA, elt.nodeIndexB);
            uint idx = 0u;
            InterlockedAdd(((uint*)(&solverCoreDesc->sharedThresholdStreamIndex))[0], 1u, idx);
            solverCoreDesc->thresholdStream[idx] = elt;
        }
    }
}

// ===========================================================================
// SPIR-V Multi-Workgroup Rigid Graph / Coloring / Primal-Dual / Velocity Solve
// ===========================================================================
void avbdWriteIndSpv(uint* ind, uint slot, uint gx)
{
    const uint o = slot * 4u;
    ind[o + 0u] = gx;
    ind[o + 1u] = 1u;
    ind[o + 2u] = 1u;
    ind[o + 3u] = 0u;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanBlocksLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint totalThreads = nbScanBlocks * 256u;
    for (uint e = bid * 256u + tid; e < iter.nbTruePartitions; e += totalThreads)
    {
        iter.velPartPatchCounts[e] = 0u;
        iter.velPartRowCounts[e] = 0u;
    }

    const uint n = iter.totalBodies;
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);

    uint localR = 0u;
    uint localC = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 256u)
    {
        const bool isDyn = (iter.livePoses[b].isDynamic != 0u);
        const uint cnt = isDyn ? iter.bodyRowCounts[b] : 0u;
        const uint sCnt = (isDyn && uint64_t(iter.softCouplingCounts) != 0ull) ? iter.softCouplingCounts[b] : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountSpv(&sharedDesc->iterativeData, b) : 0u;
        localR += cnt;
        localC += (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;
    }

    gAvbdRigidShRow[tid] = localR;
    gAvbdRigidShContact[tid] = localC;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            gAvbdRigidShRow[tid] += gAvbdRigidShRow[tid + s];
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        iter.blockSums[bid] = gAvbdRigidShRow[0];
        iter.blockContactCounts[bid] = gAvbdRigidShContact[0];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanPrefixLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* indirectArgs,
    uint nbScanBlocks,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 37u)
        avbdWriteIndSpv(indirectArgs, tid, 0u);
    pxgStorageGroupBarrier();

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint valR = (tid < nbScanBlocks) ? iter.blockSums[tid] : 0u;
    const uint valC = (tid < nbScanBlocks) ? iter.blockContactCounts[tid] : 0u;
    gAvbdRigidShRow[tid] = valR;
    gAvbdRigidShContact[tid] = valC;
    pxgStorageGroupBarrier();

    for (uint s = 1u; s < 256u; s <<= 1u)
    {
        const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
        const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
        pxgStorageGroupBarrier();
        if (tid >= s)
        {
            gAvbdRigidShRow[tid] += addR;
            gAvbdRigidShContact[tid] += addC;
        }
        pxgStorageGroupBarrier();
    }

    if (tid < nbScanBlocks)
    {
        iter.blockSums[tid] = (tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u;
        iter.blockContactCounts[tid] = (tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u;
    }

    if (tid == 0u)
    {
        uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
        if (numRows > iter.maxRows)
        {
            numRows = iter.maxRows;
            iter.counters->words[AVBD_CTR_NUM_ROWS] = numRows;
        }
        const uint totalR = gAvbdRigidShRow[255];
        const uint totalC = gAvbdRigidShContact[255];
        const uint hasDynPairs = iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS];
        iter.bodyOffsets[iter.totalBodies] = totalR;
        iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES] = totalC;
        iter.counters->words[AVBD_CTR_COLORED_BODIES] = 0u;
        iter.counters->words[AVBD_CTR_OVERFLOW_COUNT] = 0u;

        if (totalC > 0u)
        {
            const uint contactWgs = (totalC + 255u) / 256u;
            const uint rowWgs = (numRows > 0u) ? ((numRows + 255u) / 256u) : 0u;
            avbdWriteIndSpv(indirectArgs, AVBD_IND_CSR_ROWS, rowWgs);
            avbdWriteIndSpv(indirectArgs, AVBD_IND_CONTACT_BODIES, contactWgs);
            avbdWriteIndSpv(indirectArgs, AVBD_IND_DUAL, rowWgs);
            if (hasDynPairs == 0u)
            {
                const uint headCols = (totalC > AVBD_MULTIWG_PRIMAL_TAIL_THRESH) ? 1u : 0u;
                iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS] = 1u;
                iter.counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS] = headCols;
                iter.counters->words[AVBD_CTR_COLORED_BODIES] = totalC;
                iter.colorOffsets[0] = 0u;
                iter.colorOffsets[1] = totalC;
                avbdWriteIndSpv(indirectArgs, AVBD_IND_COLOR_BASE, (headCols > 0u) ? ((totalC + 63u) / 64u) : 0u);
                avbdWriteIndSpv(indirectArgs, AVBD_IND_OVERFLOW, (headCols == 0u) ? 1u : 0u);
            }
            else
            {
                avbdWriteIndSpv(indirectArgs, AVBD_IND_COLOR_ACTIVE, contactWgs);
            }
        }
        else if (numRows > 0u)
        {
            avbdWriteIndSpv(indirectArgs, AVBD_IND_DUAL, (numRows + 255u) / 256u);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanScatterLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint hasDynPairs = iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS];
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);

    uint carryR = iter.blockSums[bid];
    uint carryC = iter.blockContactCounts[bid];
    for (uint tile = bStart; tile < bEnd; tile += 256u)
    {
        const uint b = tile + tid;
        const bool isDyn = (b < bEnd && iter.livePoses[b].isDynamic != 0u);
        const uint cnt = isDyn ? iter.bodyRowCounts[b] : 0u;
        const uint sCnt = (isDyn && uint64_t(iter.softCouplingCounts) != 0ull) ? iter.softCouplingCounts[b] : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountSpv(&sharedDesc->iterativeData, b) : 0u;
        const uint hasC = (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;

        gAvbdRigidShRow[tid] = cnt;
        gAvbdRigidShContact[tid] = hasC;
        pxgStorageGroupBarrier();

        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
            const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdRigidShRow[tid] += addR;
                gAvbdRigidShContact[tid] += addC;
            }
            pxgStorageGroupBarrier();
        }

        if (b < bEnd)
        {
            const uint exclR = carryR + ((tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u);
            const uint exclC = carryC + ((tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u);
            iter.bodyOffsets[b] = exclR;
            iter.bodyWriteCursors[b] = exclR;
            if (hasC != 0u)
            {
                iter.contactBodies[exclC] = b;
                iter.bodyColors[b] = (hasDynPairs != 0u) ? AVBD_EMBED_MAX_U32 : 0u;
                if (hasDynPairs == 0u)
                    iter.colorBodies[exclC] = b;
            }
            else
            {
                iter.bodyColors[b] = 0xFFFFFFFEu;
            }
        }

        carryR += gAvbdRigidShRow[255];
        carryC += gAvbdRigidShContact[255];
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphCsrScatterLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    const uint n = iter.totalBodies;
    const uint step = max(totalThreads, 256u);
    for (uint r = gid.x * 256u + gtid.x; r < numRows; r += step)
    {
        const AvbdGpuRowPrimal row = iter.rowsPrimal[r];
        if (row.bodyA < n && iter.livePoses[row.bodyA].isDynamic != 0u)
        {
            uint dst = 0u;
            InterlockedAdd(iter.bodyWriteCursors[row.bodyA], 1u, dst);
            iter.bodyRowIndices[dst] = r;
        }
        if (row.bodyB < n && iter.livePoses[row.bodyB].isDynamic != 0u)
        {
            uint dst = 0u;
            InterlockedAdd(iter.bodyWriteCursors[row.bodyB], 1u, dst);
            iter.bodyRowIndices[dst] = r;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorRound0Launch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (totalContactBodies == 0u || iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS] == 0u)
        return;

    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    uint localCommitted = 0u;
    for (uint k = gid.x * 256u + tid; k < totalContactBodies; k += step)
    {
        const uint b = iter.contactBodies[k];
        iter.bodyWriteCursors[b] = 0u;
        const uint begin = iter.bodyOffsets[b];
        const uint end = iter.bodyOffsets[b + 1u];
        const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
        bool conflict = false;
        for (uint slot = begin; slot < end; ++slot)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
            const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
            if (other >= n || iter.livePoses[other].isDynamic == 0u)
                continue;
            const uint pO = avbdRigidColorKeyFromDeg(other, iter.bodyOffsets[other + 1u] - iter.bodyOffsets[other]);
            if (pO > pB || (pO == pB && other > b))
            {
                conflict = true;
                break;
            }
        }
        if (!conflict)
        {
            iter.bodyColors[b] = 0u;
            ++localCommitted;
        }
    }

    gAvbdRigidShContact[tid] = localCommitted;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShContact[0] != 0u)
    {
        uint prev = 0u;
        InterlockedAdd(iter.colorCounts[0], gAvbdRigidShContact[0], prev);
        InterlockedAdd(iter.counters->words[AVBD_CTR_COLORED_BODIES], gAvbdRigidShContact[0], prev);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorProposeLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint roundIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (totalContactBodies == 0u ||
        iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS] == 0u ||
        iter.counters->words[AVBD_CTR_COLORED_BODIES] >= totalContactBodies)
        return;

    const uint n = iter.totalBodies;
    const uint roundTag = (roundIdx + 1u) << 8u;
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < totalContactBodies; k += step)
    {
        const uint b = iter.contactBodies[k];
        if (iter.bodyColors[b] != AVBD_EMBED_MAX_U32)
            continue;

        const uint begin = iter.bodyOffsets[b];
        const uint end = iter.bodyOffsets[b + 1u];
        uint usedMask = 0u;
        for (uint slot = begin; slot < end; ++slot)
        {
            const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
            const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
            if (other >= n || iter.livePoses[other].isDynamic == 0u)
                continue;
            const uint oc = iter.bodyColors[other];
            if (oc < AVBD_GPU_MAX_COLORS)
                usedMask |= (1u << oc);
        }
        const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
        iter.bodyWriteCursors[b] = roundTag | freeCol;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorCommitLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint roundIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (totalContactBodies == 0u ||
        iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS] == 0u ||
        iter.counters->words[AVBD_CTR_COLORED_BODIES] >= totalContactBodies)
        return;

    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    uint localCommitted = 0u;
    for (uint k = gid.x * 256u + tid; k < totalContactBodies; k += step)
    {
        const uint b = iter.contactBodies[k];
        if (iter.bodyColors[b] == AVBD_EMBED_MAX_U32)
        {
            const uint myTag = iter.bodyWriteCursors[b];
            const uint begin = iter.bodyOffsets[b];
            const uint end = iter.bodyOffsets[b + 1u];
            const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
            bool conflict = false;
            for (uint slot = begin; slot < end; ++slot)
            {
                const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
                const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                if (other >= n || iter.livePoses[other].isDynamic == 0u)
                    continue;
                if (iter.bodyWriteCursors[other] == myTag)
                {
                    const uint pO = avbdRigidColorKeyFromDeg(other, iter.bodyOffsets[other + 1u] - iter.bodyOffsets[other]);
                    if (pO > pB || (pO == pB && other > b))
                    {
                        conflict = true;
                        break;
                    }
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                iter.bodyColors[b] = freeCol;
                if (freeCol < AVBD_GPU_MAX_COLORS)
                {
                    uint prev = 0u;
                    InterlockedAdd(iter.colorCounts[freeCol], 1u, prev);
                }
                ++localCommitted;
            }
        }
    }

    gAvbdRigidShContact[tid] = localCommitted;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShContact[0] != 0u)
    {
        uint prev = 0u;
        InterlockedAdd(iter.counters->words[AVBD_CTR_COLORED_BODIES], gAvbdRigidShContact[0], prev);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorFinalizeLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* indirectArgs,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;

    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    const uint hasDynPairs = iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS];
    if (totalContactBodies == 0u || hasDynPairs == 0u)
        return;

    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    if (iter.counters->words[AVBD_CTR_COLORED_BODIES] < totalContactBodies)
    {
        if (tid == 0u)
            iter.counters->words[AVBD_CTR_OVERFLOW_COUNT] = 0u;
        pxgStorageGroupBarrier();

        for (uint k = tid; k < totalContactBodies; k += 256u)
        {
            const uint b = iter.contactBodies[k];
            if (iter.bodyColors[b] == AVBD_EMBED_MAX_U32)
            {
                uint dst = 0u;
                InterlockedAdd(iter.counters->words[AVBD_CTR_OVERFLOW_COUNT], 1u, dst);
                iter.overflowBodies[dst] = b;
            }
        }
        pxgStorageGroupBarrier();

        const uint remCount = iter.counters->words[AVBD_CTR_OVERFLOW_COUNT];
        for (uint round = startRound; round < AVBD_GPU_MAX_COLOR_ROUNDS; ++round)
        {
            if (iter.counters->words[AVBD_CTR_COLORED_BODIES] >= totalContactBodies)
                break;

            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 256u)
            {
                const uint b = iter.overflowBodies[i];
                if (iter.bodyColors[b] != AVBD_EMBED_MAX_U32)
                    continue;
                const uint begin = iter.bodyOffsets[b];
                const uint end = iter.bodyOffsets[b + 1u];
                uint usedMask = 0u;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    const uint oc = iter.bodyColors[other];
                    if (oc < AVBD_GPU_MAX_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
                iter.bodyWriteCursors[b] = roundTag | freeCol;
            }
            pxgStorageGroupBarrier();

            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 256u)
            {
                const uint b = iter.overflowBodies[i];
                if (iter.bodyColors[b] != AVBD_EMBED_MAX_U32)
                    continue;
                const uint myTag = iter.bodyWriteCursors[b];
                const uint begin = iter.bodyOffsets[b];
                const uint end = iter.bodyOffsets[b + 1u];
                const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
                bool conflict = false;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const AvbdGpuRowPrimal row = iter.rowsPrimal[iter.bodyRowIndices[slot]];
                    const uint other = (row.bodyA == b) ? row.bodyB : row.bodyA;
                    if (other >= n || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    if (iter.bodyWriteCursors[other] == myTag)
                    {
                        const uint pO = avbdRigidColorKeyFromDeg(other, iter.bodyOffsets[other + 1u] - iter.bodyOffsets[other]);
                        if (pO > pB || (pO == pB && other > b))
                        {
                            conflict = true;
                            break;
                        }
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    iter.bodyColors[b] = freeCol;
                    if (freeCol < AVBD_GPU_MAX_COLORS)
                    {
                        uint prev = 0u;
                        InterlockedAdd(iter.colorCounts[freeCol], 1u, prev);
                    }
                    ++localComm;
                }
            }

            gAvbdRigidShContact[tid] = localComm;
            pxgStorageGroupBarrier();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (tid < s)
                    gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u && gAvbdRigidShContact[0] != 0u)
                iter.counters->words[AVBD_CTR_COLORED_BODIES] += gAvbdRigidShContact[0];
            pxgStorageGroupBarrier();
        }
    }

    if (tid != 0u)
        return;

    uint nAct = 0u;
    for (uint c = 0u; c < AVBD_GPU_MAX_COLORS; ++c)
    {
        iter.colorCursors[c] = 0u;
        if (iter.colorCounts[c] > 0u)
        {
            gAvbdRigidShRow[nAct] = c;
            ++nAct;
        }
    }
    for (uint i = 1u; i < nAct; ++i)
    {
        const uint key = gAvbdRigidShRow[i];
        const uint keyCnt = iter.colorCounts[key];
        uint j = i;
        while (j > 0u && iter.colorCounts[gAvbdRigidShRow[j - 1u]] < keyCnt)
        {
            gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
            --j;
        }
        gAvbdRigidShRow[j] = key;
    }

    uint off = 0u;
    uint headCols = 0u;
    for (uint idx = 0u; idx < AVBD_GPU_MAX_COLORS; ++idx)
    {
        if (idx < nAct)
        {
            const uint origC = gAvbdRigidShRow[idx];
            const uint cnt = iter.colorCounts[origC];
            iter.colorOffsets[idx] = off;
            iter.colorCursors[origC] = off;
            off += cnt;
            if (idx < AVBD_MULTIWG_PRIMAL_HEAD_CAP && cnt > AVBD_MULTIWG_PRIMAL_TAIL_THRESH)
            {
                headCols = idx + 1u;
                avbdWriteIndSpv(indirectArgs, AVBD_IND_COLOR_BASE + idx, (cnt + 63u) / 64u);
            }
            else
            {
                avbdWriteIndSpv(indirectArgs, AVBD_IND_COLOR_BASE + idx, 0u);
            }
        }
        else
        {
            avbdWriteIndSpv(indirectArgs, AVBD_IND_COLOR_BASE + idx, 0u);
        }
    }
    iter.colorOffsets[nAct] = off;
    iter.counters->words[AVBD_CTR_COLORED_BODIES] = off;
    iter.counters->words[AVBD_CTR_NUM_VERTEX_COLORS] = nAct;
    iter.counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS] = headCols;
    iter.counters->words[AVBD_CTR_OVERFLOW_COUNT] = 0u;
    avbdWriteIndSpv(indirectArgs, AVBD_IND_OVERFLOW, ((headCols < nAct) || (off < totalContactBodies)) ? 1u : 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorScatterLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint totalContactBodies = iter.counters->words[AVBD_CTR_TOTAL_CONTACT_BODIES];
    if (totalContactBodies == 0u || iter.counters->words[AVBD_CTR_HAS_DYNAMIC_PAIRS] == 0u)
        return;

    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < totalContactBodies; k += step)
    {
        const uint b = iter.contactBodies[k];
        const uint col = iter.bodyColors[b];
        if (col < AVBD_GPU_MAX_COLORS)
        {
            uint dst = 0u;
            InterlockedAdd(iter.colorCursors[col], 1u, dst);
            iter.colorBodies[dst] = b;
        }
        else
        {
            uint dst = 0u;
            InterlockedAdd(iter.counters->words[AVBD_CTR_OVERFLOW_COUNT], 1u, dst);
            iter.overflowBodies[dst] = b;
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuPrimalColorLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint colorIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (iter->counters->words[AVBD_CTR_NUM_ROWS] == 0u || colorIdx >= iter->counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS])
        return;

    const uint cBegin = iter->colorOffsets[colorIdx];
    const uint cEnd = iter->colorOffsets[colorIdx + 1u];
    const uint step = max(totalThreads, 64u);
    AvbdGpuLivePose* poses = iter->livePoses;
    for (uint k = cBegin + gid.x * 64u + gtid.x; k < cEnd; k += step)
        avbdSolvePrimalBodySpv(iter->colorBodies[k], poses, iter);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPrimalOverflowLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    if (iter->counters->words[AVBD_CTR_NUM_ROWS] == 0u)
        return;

    const uint headCols = iter->counters->words[AVBD_CTR_PRIMAL_HEAD_COLORS];
    const uint numColors = iter->counters->words[AVBD_CTR_NUM_VERTEX_COLORS];
    const uint overflowCount = iter->counters->words[AVBD_CTR_OVERFLOW_COUNT];
    if (headCols >= numColors && overflowCount == 0u)
        return;

    const uint tid = gtid.x;
    AvbdGpuLivePose* poses = iter->livePoses;
    for (uint c = headCols; c < numColors; ++c)
    {
        const uint cBegin = iter->colorOffsets[c];
        const uint cEnd = iter->colorOffsets[c + 1u];
        for (uint k = cBegin + tid; k < cEnd; k += 256u)
            avbdSolvePrimalBodySpv(iter->colorBodies[k], poses, iter);
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        for (uint k = 0u; k < overflowCount; ++k)
            avbdSolvePrimalBodySpv(iter->overflowBodies[k], poses, iter);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuDualUpdateLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdIterativeSolveData* iter = &sharedDesc->iterativeData;
    const uint numRows = iter->counters->words[AVBD_CTR_NUM_ROWS];
    const uint step = max(totalThreads, 256u);
    AvbdGpuLivePose* poses = iter->livePoses;
    const float dt = sharedDesc->dt;
    for (uint r = gid.x * 256u + gtid.x; r < numRows; r += step)
    {
        if ((iter->rowsPrimal[r].flags & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            avbdUpdateDualRowSpv(r, poses, iter, dt);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelPrologueCountLaunch(
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    if (iter.counters->words[AVBD_CTR_NUM_ROWS] == 0u)
        return;

    const uint idx = gid.x * 256u + gtid.x;
    const uint numSolverBodies = iter.totalBodies;
    if (idx < numSolverBodies && iter.velBodyHasStatic[idx] != 0u)
    {
        uint dst = 0u;
        InterlockedAdd(iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT], 1u, dst);
        iter.velStaticBodies[dst] = idx;
    }

    const uint nbParts = iter.nbTruePartitions;
    const uint dynPatches = min(iter.maxPatchMeta, prepareDesc->numContactBatches * 32u);
    if (nbParts > 0u && idx < dynPatches)
    {
        const AvbdGpuPatchMeta pm = iter.patchMeta[idx];
        if (pm.rowCount != 0u && pm.isDynamicPair != 0u && pm.partitionId < nbParts)
        {
            uint act = 0u;
            const uint rEnd = pm.rowStart + pm.rowCount;
            for (uint r = pm.rowStart; r < rEnd; ++r)
            {
                if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    ++act;
            }
            if (act > 0u)
            {
                uint prev = 0u;
                InterlockedAdd(iter.velPartPatchCounts[pm.partitionId], 1u, prev);
                InterlockedAdd(iter.velPartRowCounts[pm.partitionId], act, prev);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelProloguePrefixLaunch(
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* indirectArgs,
    uint hostHeadPartCap,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 72u)
        avbdWriteIndSpv(indirectArgs, 40u + tid, 0u);
    pxgStorageGroupBarrier();
    if (tid != 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    const uint numRows = iter.counters->words[AVBD_CTR_NUM_ROWS];
    if (numRows == 0u)
        return;

    const uint nbParts = iter.nbTruePartitions;
    const uint dynPatches = min(iter.maxPatchMeta, prepareDesc->numContactBatches * 32u);
    uint activeP = 0u;
    for (uint p = 0u; p < nbParts; ++p)
    {
        iter.velPartPatchCursors[p] = 0u;
        iter.velPartRowCursors[p] = 0u;
        AvbdGpuSpan z; z.x = 0u; z.y = 0u;
        iter.velPartBases[p] = z;
        if (iter.velPartPatchCounts[p] > 0u && activeP < 256u)
        {
            gAvbdRigidShRow[activeP] = p;
            ++activeP;
        }
    }
    for (uint i = 1u; i < activeP; ++i)
    {
        const uint key = gAvbdRigidShRow[i];
        const uint keyCnt = iter.velPartPatchCounts[key];
        uint j = i;
        while (j > 0u && iter.velPartPatchCounts[gAvbdRigidShRow[j - 1u]] < keyCnt)
        {
            gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
            --j;
        }
        gAvbdRigidShRow[j] = key;
    }

    uint patchOff = 0u;
    uint rowOff = 0u;
    uint headP = 0u;
    for (uint a = 0u; a < activeP; ++a)
    {
        const uint p = gAvbdRigidShRow[a];
        const uint pCnt = iter.velPartPatchCounts[p];
        const uint rCnt = iter.velPartRowCounts[p];
        AvbdGpuSpan base;
        base.x = patchOff;
        base.y = rowOff;
        iter.velPartBases[p] = base;
        iter.velPartPatchOffsets[a] = patchOff;
        iter.velPartSingleRowBases[a] = (pCnt == rCnt) ? rowOff : AVBD_EMBED_MAX_U32;
        if (a < hostHeadPartCap && a < AVBD_IND_VEL_MAX_PARTS && pCnt > AVBD_MULTIWG_VEL_TAIL_THRESH)
        {
            headP = a + 1u;
            avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_PART_BASE + a, (pCnt + 127u) / 128u);
        }
        patchOff += pCnt;
        rowOff += rCnt;
    }
    iter.velPartPatchOffsets[activeP] = patchOff;
    iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_PATCHES] = patchOff;
    iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] = rowOff;
    iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS] = 0u;
    iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS] = activeP;
    iter.counters->words[AVBD_CTR_VEL_HEAD_PARTS] = headP;
    iter.counters->words[AVBD_CTR_VEL_PENDING] = (activeP > 0u) ? 1u : 0u;

    const uint numStatic = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    const uint staticWgs = (numStatic > 0u) ? ((numStatic + 255u) / 256u) : 0u;
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_DYN_COMPACT, (rowOff > 0u && dynPatches > 0u) ? ((dynPatches + 255u) / 256u) : 0u);
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_STATIC_COMPACT, staticWgs);
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_STATIC_ONLY, (activeP == 0u) ? staticWgs : 0u);
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_STATIC_MIX, (activeP > 0u) ? staticWgs : 0u);
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_TAIL, (headP < activeP) ? 1u : 0u);
    avbdWriteIndSpv(indirectArgs, AVBD_IND_VEL_ALL_ROWS, (rowOff > 0u || numStatic > 0u) ? ((numRows + 255u) / 256u) : 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCompactDynLaunch(
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] == 0u)
        return;
    const uint nbParts = iter.nbTruePartitions;
    const uint dynPatches = min(iter.maxPatchMeta, prepareDesc->numContactBatches * 32u);
    const uint step = max(totalThreads, 256u);
    for (uint slot = gid.x * 256u + gtid.x; slot < dynPatches; slot += step)
    {
        const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
        if (pm.rowCount == 0u || pm.isDynamicPair == 0u || pm.partitionId >= nbParts)
            continue;
        uint act = 0u;
        const uint rEnd = pm.rowStart + pm.rowCount;
        for (uint r = pm.rowStart; r < rEnd; ++r)
        {
            if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                ++act;
        }
        if (act == 0u)
            continue;

        const uint partId = pm.partitionId;
        const AvbdGpuSpan base = iter.velPartBases[partId];
        uint pLocal = 0u;
        InterlockedAdd(iter.velPartPatchCursors[partId], 1u, pLocal);
        const uint pDst = base.x + pLocal;
        const bool allSingle = (iter.velPartPatchCounts[partId] == iter.velPartRowCounts[partId]);
        uint rLocal = pLocal;
        if (!allSingle)
            InterlockedAdd(iter.velPartRowCursors[partId], act, rLocal);
        const uint rDst = base.y + rLocal;
        if (!allSingle)
        {
            AvbdGpuSpan sp;
            sp.x = rDst;
            sp.y = act;
            iter.velPackedPatchSpans[pDst] = sp;
        }

        uint outR = rDst;
        for (uint r = pm.rowStart; r < rEnd; ++r)
        {
            const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
            if ((roCore.flags & AVBD_VEL_SOLVE_NORMAL) != 0u)
            {
                iter.velPackedNormalCoreRO[outR] = roCore;
                iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
                if ((roCore.flags & AVBD_VEL_ISO_SPHERE) == 0u)
                    iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
                iter.velPackedStateRW[outR] = iter.velStateRW[r];
                ++outR;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCompactStaticLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numStaticVelBodies = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    if (numStaticVelBodies == 0u)
        return;

    const uint nbParts = iter.nbTruePartitions;
    const uint totalActiveDynRows = iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS];
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < numStaticVelBodies; k += step)
    {
        const uint b = iter.velStaticBodies[k];
        const uint begin = iter.bodyOffsets[b];
        const uint end = iter.bodyOffsets[b + 1u];
        uint sAct = 0u;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint r = iter.bodyRowIndices[slot];
            if ((iter.velNormalCoreRO[r].flags & AVBD_VEL_SOLVE_NORMAL) != 0u && iter.rowsCold[r].partitionId >= nbParts)
                ++sAct;
        }
        if (sAct == 0u)
        {
            AvbdGpuSpan z; z.x = 0u; z.y = 0u;
            iter.velStaticBodySpans[k] = z;
            continue;
        }
        uint sOff = 0u;
        InterlockedAdd(iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS], sAct, sOff);
        const uint sBase = totalActiveDynRows + sOff;
        AvbdGpuSpan sp; sp.x = sBase; sp.y = sAct;
        iter.velStaticBodySpans[k] = sp;
        uint outR = sBase;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint r = iter.bodyRowIndices[slot];
            const AvbdGpuVelNormalCoreRO roCore = iter.velNormalCoreRO[r];
            if ((roCore.flags & AVBD_VEL_SOLVE_NORMAL) != 0u && iter.rowsCold[r].partitionId >= nbParts)
            {
                iter.velPackedNormalCoreRO[outR] = roCore;
                iter.velPackedNormalAngRO[outR] = iter.velNormalAngRO[r];
                if ((roCore.flags & AVBD_VEL_ISO_SPHERE) == 0u)
                    iter.velPackedTangentRO[outR] = iter.velTangentRO[r];
                iter.velPackedStateRW[outR] = iter.velStateRW[r];
                ++outR;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelStaticOnlySolveLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS] != 0u)
        return;
    const uint numStaticVelBodies = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < numStaticVelBodies; k += step)
    {
        const AvbdGpuSpan span = iter.velStaticBodySpans[k];
        const uint rBegin = span.x;
        const uint rEnd = rBegin + span.y;
        if (rBegin == rEnd)
            continue;

        AvbdMaterialResidual unused = avbdMaterialResidualInit();
        bool dummyDirty = false;
        for (uint r = rBegin; r < rEnd; ++r)
        {
            const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
            AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
            if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                    st, unused, dummyDirty, (uint*)0, 0u, 0u, false);
            else
                avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                    st, unused, dummyDirty, (uint*)0, 0u, 0u, false);
        }

        const uint staticVelCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
        for (uint phase = 1u; phase <= 2u; ++phase)
        {
            for (uint sweep = 1u; sweep <= staticVelCap; ++sweep)
            {
                bool preDirty = false;
                for (uint r = rBegin; r < rEnd; ++r)
                {
                    const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                    AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                    if (phase == 1u)
                        avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, unused, preDirty, (uint*)0, 0u, false, true);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                            st, unused, preDirty, (uint*)0, 0u, 1u, true);
                    else
                        avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                            st, unused, preDirty, (uint*)0, 0u, 1u, true);
                    iter.velPackedStateRW[r] = st;
                }
                if (preDirty && sweep < staticVelCap)
                    continue;
                AvbdMaterialResidual residual = avbdMaterialResidualInit();
                for (uint r = rBegin; r < rEnd; ++r)
                {
                    const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
                    AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
                    if (phase == 1u)
                        avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, residual, dummyDirty, (uint*)0, 0u, true, false);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                            st, residual, dummyDirty, (uint*)0, 0u, 2u, false);
                    else
                        avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                            st, residual, dummyDirty, (uint*)0, 0u, 2u, false);
                }
                if (avbdMaterialResidualConverged(residual))
                    break;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelMixStaticPassLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && (iter.counters->words[AVBD_CTR_VEL_PENDING] & runBit) == 0u)
        return;

    const uint numStaticVelBodies = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    if (iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS] == 0u || numStaticVelBodies == 0u)
        return;

    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint k = gid.x * 256u + tid; k < numStaticVelBodies; k += step)
    {
        const AvbdGpuSpan span = iter.velStaticBodySpans[k];
        const uint rEnd = span.x + span.y;
        for (uint r = span.x; r < rEnd; ++r)
            avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
        {
            uint prev = 0u;
            InterlockedOr(iter.counters->words[AVBD_CTR_VEL_PENDING], nextBit, prev);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVelMixPartPassLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint partIdx,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && (iter.counters->words[AVBD_CTR_VEL_PENDING] & runBit) == 0u)
        return;

    const uint headParts = iter.counters->words[AVBD_CTR_VEL_HEAD_PARTS];
    if (partIdx >= headParts)
        return;

    const uint pBegin = iter.velPartPatchOffsets[partIdx];
    const uint pEnd = iter.velPartPatchOffsets[partIdx + 1u];
    const uint singleRowBase = iter.velPartSingleRowBases[partIdx];
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 128u);
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint pi = pBegin + gid.x * 128u + tid; pi < pEnd; pi += step)
    {
        AvbdGpuSpan span;
        if (singleRowBase != AVBD_EMBED_MAX_U32)
        {
            span.x = singleRowBase + (pi - pBegin);
            span.y = 1u;
        }
        else
            span = iter.velPackedPatchSpans[pi];
        const uint rEnd = span.x + span.y;
        for (uint r = span.x; r < rEnd; ++r)
            avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 64u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
        {
            uint prev = 0u;
            InterlockedOr(iter.counters->words[AVBD_CTR_VEL_PENDING], nextBit, prev);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelMixTailPartsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint phase,
    uint sweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && (iter.counters->words[AVBD_CTR_VEL_PENDING] & runBit) == 0u)
        return;

    const uint headParts = iter.counters->words[AVBD_CTR_VEL_HEAD_PARTS];
    const uint nbActiveParts = iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS];
    if (headParts >= nbActiveParts)
        return;

    const uint tid = gtid.x;
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint p = headParts; p < nbActiveParts; ++p)
    {
        const uint pBegin = iter.velPartPatchOffsets[p];
        const uint pEnd = iter.velPartPatchOffsets[p + 1u];
        const uint singleRowBase = iter.velPartSingleRowBases[p];
        for (uint pi = pBegin + tid; pi < pEnd; pi += 256u)
        {
            AvbdGpuSpan span;
            if (singleRowBase != AVBD_EMBED_MAX_U32)
            {
                span.x = singleRowBase + (pi - pBegin);
                span.y = 1u;
            }
            else
                span = iter.velPackedPatchSpans[pi];
            const uint rEnd = span.x + span.y;
            for (uint r = span.x; r < rEnd; ++r)
                avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
        }
        pxgStorageGroupBarrier();
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
        {
            uint prev = 0u;
            InterlockedOr(iter.counters->words[AVBD_CTR_VEL_PENDING], nextBit, prev);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCheckConvLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint runBit = 1u << (sweep - 1u);
    const uint nextBit = 1u << sweep;
    const uint pendingWord = iter.counters->words[AVBD_CTR_VEL_PENDING];
    if ((pendingWord & runBit) == 0u || (pendingWord & nextBit) != 0u)
        return;

    const uint totalActiveAllRows =
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] + iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS];
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    bool localPending = false;
    for (uint r = gid.x * 256u + tid; r < totalActiveAllRows; r += step)
    {
        bool dummyDirty = false;
        AvbdMaterialResidual res = avbdMaterialResidualInit();
        const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
        AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
        if (phase == 1u)
            avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                st, res, dummyDirty, (uint*)0, 0u, true, false);
        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
            avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                st, res, dummyDirty, (uint*)0, 0u, 2u, false);
        else
            avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                st, res, dummyDirty, (uint*)0, 0u, 2u, false);
        if (!avbdMaterialResidualConverged(res))
            localPending = true;
    }

    gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShRow[0] != 0u)
    {
        uint prev = 0u;
        InterlockedOr(iter.counters->words[AVBD_CTR_VEL_PENDING], nextBit, prev);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuVelSweepAdvanceLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint mode,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x != 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    if (iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS] == 0u)
        return;
    if (mode == 1u)
    {
        iter.counters->words[AVBD_CTR_VEL_PENDING] = 1u;
    }
    else
    {
        const uint w = iter.counters->words[AVBD_CTR_VEL_PENDING];
        if ((w & 1u) != 0u)
            iter.counters->words[AVBD_CTR_VEL_PENDING] = ((w & (2u | 4u)) != 0u) ? 1u : 0u;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelFinishPhaseLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint phase,
    uint startSweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    const uint nbActiveParts = iter.counters->words[AVBD_CTR_VEL_ACTIVE_PARTS];
    const uint velCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
    const uint totalActiveAllRows =
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] + iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS];
    const bool denseVel = (totalActiveAllRows > 1024u && nbActiveParts >= 4u);
    const uint effVelBudget = max(max(1u, iter.maxPositionIterations), max(1u, iter.maxVelocityIterations) * 2u);
    const uint maxSweeps = denseVel
        ? ((phase == 1u) ? clamp(effVelBudget * 2u, min(8u, velCap), velCap) : clamp(effVelBudget * 3u, min(12u, velCap), velCap))
        : velCap;
    if (nbActiveParts == 0u || startSweep > maxSweeps)
        return;
    const uint startBit = 1u << (startSweep - 1u);
    if ((iter.counters->words[AVBD_CTR_VEL_PENDING] & startBit) == 0u)
        return;

    const uint numStaticVelBodies = iter.counters->words[AVBD_CTR_VEL_STATIC_BODY_COUNT];
    const uint tid = gtid.x;
    const uint phaseBase = (phase == 1u) ? 1u : 64u;

    for (uint sweep = startSweep; sweep <= maxSweeps; ++sweep)
    {
        const uint sweepTag = phaseBase + sweep;
        const bool trackDirty = (sweep < maxSweeps);
        const bool useEpochSkip = (sweep >= 2u);
        bool localDirty = false;

        if (numStaticVelBodies > 0u)
        {
            for (uint k = tid; k < numStaticVelBodies; k += 256u)
            {
                const AvbdGpuSpan span = iter.velStaticBodySpans[k];
                const uint rEnd = span.x + span.y;
                for (uint r = span.x; r < rEnd; ++r)
                    avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
            }
            pxgStorageGroupBarrier();
        }

        for (uint p = 0u; p < nbActiveParts; ++p)
        {
            const uint pBegin = iter.velPartPatchOffsets[p];
            const uint pEnd = iter.velPartPatchOffsets[p + 1u];
            const uint singleRowBase = iter.velPartSingleRowBases[p];
            for (uint pi = pBegin + tid; pi < pEnd; pi += 256u)
            {
                AvbdGpuSpan span;
                if (singleRowBase != AVBD_EMBED_MAX_U32)
                {
                    span.x = singleRowBase + (pi - pBegin);
                    span.y = 1u;
                }
                else
                    span = iter.velPackedPatchSpans[pi];
                const uint rEnd = span.x + span.y;
                for (uint r = span.x; r < rEnd; ++r)
                    avbdVelVisitPackedRowSpv(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
            }
            pxgStorageGroupBarrier();
        }

        if (sweep >= maxSweeps)
            break;

        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (gAvbdRigidShRow[0] != 0u)
            continue;

        bool localPending = false;
        bool dummyDirty = false;
        for (uint r = tid; r < totalActiveAllRows; r += 256u)
        {
            AvbdMaterialResidual res = avbdMaterialResidualInit();
            const AvbdGpuVelNormalCoreRO roCore = iter.velPackedNormalCoreRO[r];
            AvbdGpuVelStateRW st = iter.velPackedStateRW[r];
            if (phase == 1u)
                avbdVisitVelNormalSpv(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                    st, res, dummyDirty, (uint*)0, 0u, true, false);
            else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                avbdVisitVelIsoSphereSpv(iter.velocities, roCore, avbdUnpackIsoSpv(iter.velPackedNormalAngRO[r]),
                    st, res, dummyDirty, (uint*)0, 0u, 2u, false);
            else
                avbdVisitVelFullSpv(iter.velocities, roCore, iter.velPackedNormalAngRO[r], iter.velPackedTangentRO[r],
                    st, res, dummyDirty, (uint*)0, 0u, 2u, false);
            if (!avbdMaterialResidualConverged(res))
                localPending = true;
        }
        gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (gAvbdRigidShRow[0] == 0u)
            break;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelScatterPackedLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint totalActiveAllRows =
        iter.counters->words[AVBD_CTR_VEL_ACTIVE_DYN_ROWS] + iter.counters->words[AVBD_CTR_VEL_ACTIVE_STATIC_ROWS];
    const uint step = max(totalThreads, 256u);
    for (uint r = gid.x * 256u + gtid.x; r < totalActiveAllRows; r += step)
    {
        const uint origRowIdx = iter.velPackedNormalCoreRO[r].origRowIdx;
        iter.velStateRW[origRowIdx] = iter.velPackedStateRW[r];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelWritebackLaunch(
    PxgConstraintPrepareDesc* prepareDesc,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
        return;
    if (iter.counters->words[AVBD_CTR_NUM_ROWS] == 0u)
        return;

    const uint actualContactBatches = prepareDesc->numContactBatches + prepareDesc->numStaticContactBatches +
        prepareDesc->numArtiContactBatches + prepareDesc->numArtiStaticContactBatches + prepareDesc->numArtiSelfContactBatches;
    const uint totalPatches = min(iter.maxPatchMeta, actualContactBatches * 32u);
    const uint slot = gid.x * 256u + gtid.x;
    if (slot >= totalPatches)
        return;

    const AvbdGpuPatchMeta pm = iter.patchMeta[slot];
    if (pm.rowCount == 0u)
        return;

    float totalNormalImpulse = 0.0f;
    const uint rowEnd = pm.rowStart + pm.rowCount;
    for (uint r = pm.rowStart; r < rowEnd; ++r)
    {
        const AvbdGpuVelStateRW st = iter.velStateRW[r];
        if (!avbdIsFiniteF(st.normalImpulse) || !avbdIsFiniteF(st.tangentImpulse0) || !avbdIsFiniteF(st.tangentImpulse1))
        {
            uint prev = 0u;
            InterlockedOr(iter.counters->words[AVBD_CTR_INVALID], 1u, prev);
        }
        const float nImp = st.normalImpulse;
        totalNormalImpulse += nImp;
        const uint wbIdx = iter.rowsCold[r].writebackIndex;
        if (wbIdx != AVBD_EMBED_MAX_U32)
            solverCoreDesc->forceBuffer[wbIdx] = nImp;
    }

    if (pm.hasForceThreshold == 0u || totalNormalImpulse == 0.0f ||
        pm.bodyA >= iter.numRigidBodies || pm.bodyB >= iter.numRigidBodies)
        return;

    const PxgSolverBodyData bd0 = solverCoreDesc->solverBodyDataPool[pm.bodyA];
    const PxgSolverBodyData bd1 = solverCoreDesc->solverBodyDataPool[pm.bodyB];
    const float rt0 = bd0.reportThreshold;
    const float rt1 = bd1.reportThreshold;
    if (rt0 < PXG_MAX_F32 || rt1 < PXG_MAX_F32)
    {
        PxgThresholdStreamElement elt;
        elt.shapeInteraction = pm.shapeInteraction;
        elt.normalForce = totalNormalImpulse;
        elt.threshold = min(rt0, rt1);
        elt.nodeIndexA = bd0.islandNodeIndex;
        elt.nodeIndexB = bd1.islandNodeIndex;
        elt.accumulatedForce = 0.0f;
        elt.pad = 0u;
        pxgOrderNodeIndex(elt.nodeIndexA, elt.nodeIndexB);
        uint idx = 0u;
        InterlockedAdd(((uint*)(&solverCoreDesc->sharedThresholdStreamIndex))[0], 1u, idx);
        solverCoreDesc->thresholdStream[idx] = elt;
    }
}

// ===========================================================================
// SPIR-V Kernel 8: avbdGpuIntegrateCoreParallelLaunch (128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuIntegrateCoreParallelLaunch(
    uint offset,
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* islandIds,
    uint* islandStaticTouchCounts,
    uint* numCountedInteractions,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint a = offset + gid.x * 128u + gtid.x;
    const uint numSolverBodies = solverCoreDesc->numSolverBodies;
    if (a >= numSolverBodies)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const AvbdGpuLivePose lp = iter.livePoses[a];
    const AvbdGpuBodyCold bodyCold = iter.bodiesCold[a];
    const uint nodeIndex = bodyCold.nodeIndex;
    PxgBodySim* bodySim = &solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];

    if ((iter.counters->words[AVBD_CTR_INVALID] & ~1u) != 0u)
    {
        solverCoreDesc->solverBodySleepDataPool[a].internalFlags = bodySim->internalFlags;
        solverCoreDesc->solverBodySleepDataPool[a].wakeCounter = bodySim->freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex.y;
        return;
    }

    PxgAlignedTransform finalPose;
    finalPose.q = pxgAlignedQuat(lp.q.x, lp.q.y, lp.q.z, lp.q.w);
    finalPose.p = float4(lp.p.x, lp.p.y, lp.p.z, 0.0f);

    const AvbdVelocityPair vel = iter.velocities[a];
    float4 linVel = float4(vel.linear.x, vel.linear.y, vel.linear.z, 0.0f);
    float4 angVel = float4(vel.angular.x, vel.angular.y, vel.angular.z, 0.0f);

    const float invDt = sharedDesc->invDtF32;
    const PxgVec3 linearMotionVel = avbdMaskLockedLinear((lp.p - bodyCold.startPose.p) * invDt, bodyCold.lockFlags);
    const PxgVec3 angularMotionVel = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(bodyCold.startPose.q, lp.q) * invDt, bodyCold.lockFlags);

    const uint staticTouchCount = islandStaticTouchCounts[islandIds[nodeIndex]];
    const float4 inverseInertia = bodySim->inverseInertiaXYZ_contactReportThresholdW;

    float4 freezeWake = bodySim->freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex;
    float4 sleepLin = bodySim->sleepLinVelAccXYZ_freezeCountW;
    float4 sleepAng = bodySim->sleepAngVelAccXYZ_accelScaleW;
    uint bFlags = bodySim->internalFlags;
    float4 extLin = bodySim->externalLinearAcceleration;
    float4 extAng = bodySim->externalAngularAcceleration;
    float outWc = 0.0f;
    uint outFlags = 0u;

    const bool freeze = avbdSleepCheckCommon(
        linVel, angVel, finalPose,
        freezeWake, sleepLin, sleepAng, bFlags, extLin, extAng,
        outWc, outFlags,
        inverseInertia, linearMotionVel, angularMotionVel,
        bodyCold.invMass, sharedDesc->dt, uint(solverCoreDesc->enableStabilization) != 0u,
        staticTouchCount != 0u, numCountedInteractions[nodeIndex]);

    bodySim->freezeThresholdX_wakeCounterY_sleepThresholdZ_bodySimIndex = freezeWake;
    bodySim->sleepLinVelAccXYZ_freezeCountW = sleepLin;
    bodySim->sleepAngVelAccXYZ_accelScaleW = sleepAng;
    bodySim->internalFlags = bFlags;
    bodySim->externalLinearAcceleration = extLin;
    bodySim->externalAngularAcceleration = extAng;
    solverCoreDesc->solverBodySleepDataPool[a].wakeCounter = outWc;
    solverCoreDesc->solverBodySleepDataPool[a].internalFlags = outFlags;

    if (freeze)
    {
        finalPose.q = pxgAlignedQuat(bodyCold.startPose.q.x, bodyCold.startPose.q.y, bodyCold.startPose.q.z, bodyCold.startPose.q.w);
        finalPose.p = float4(bodyCold.startPose.p.x, bodyCold.startPose.p.y, bodyCold.startPose.p.z, 0.0f);
    }

    const PxgVec3 outLin = avbdMaskLockedLinear(pxgVec3(linVel.x, linVel.y, linVel.z), bodyCold.lockFlags);
    const PxgVec3 outAng = avbdMaskLockedAngular(pxgVec3(angVel.x, angVel.y, angVel.z), bodyCold.lockFlags);

    solverCoreDesc->outSolverVelocity[a] = float4(outLin.x, outLin.y, outLin.z, 0.0f);
    solverCoreDesc->outSolverVelocity[a + numSolverBodies] = float4(outAng.x, outAng.y, outAng.z, 0.0f);
    solverCoreDesc->outBody2World[a] = finalPose;

    if (uint64_t(solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData) != 0ull)
    {
        solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData[nodeIndex].linearVelocity = bodySim->linearVelocityXYZ_inverseMassW;
        solverCoreDesc->mBodySimPrevVelocitiesBufferDeviceData[nodeIndex].angularVelocity = bodySim->angularVelocityXYZ_maxPenBiasW;
    }

    bodySim->linearVelocityXYZ_inverseMassW = float4(outLin.x, outLin.y, outLin.z, bodySim->linearVelocityXYZ_inverseMassW.w);
    bodySim->angularVelocityXYZ_maxPenBiasW = float4(outAng.x, outAng.y, outAng.z, bodySim->angularVelocityXYZ_maxPenBiasW.w);
    bodySim->body2World = finalPose;
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// Exact x64 MSVC Host-ABI byte sizes/offsets (verified via offsetof probe):
//   AvbdGpuPreIntDesc      = 176B
//   AvbdGpuLivePose        = 32B  (p@0, isDynamic@12, q@16)
//   AvbdGpuBodyPrimal      = 64B
//   AvbdGpuBodyCold        = 112B (startPose@0, vel@28, invMass@40, angVel@44,
//                                  maxCI@56, invInertia@60, lockFlags@72,
//                                  limits@76..88, nodeIndex@92, isDynamic@96,
//                                  hasContact@100, pairLane@104, reserved@108)
//   AvbdGpuRowPrimal       = 128B (n@0, normalBias@12, t0@16, tBias0@28,
//                                  nArmA@32, tBias1@44, nArmB@48, fric@60,
//                                  bodyA@64, bodyB@68, flags@72, minForce@76,
//                                  tArmA@80, tArmB@96)
//   AvbdGpuRowCold         = 80B  (detArm0@0, detArm1@12, offset@24, nC0@28,
//                                  rest@32, edge@36, wb@40, fresh@44,
//                                  nodeA@48, nodeB@52, partId@56, sphMask@60,
//                                  sphRad0@64, sphRad1@68)
//   AvbdGpuDual            = 32B  (force@0, stick@12, penalty@16)
//   AvbdGpuVelNormalCoreRO = 48B  (n@0, nEffMass@12, nTarget@16, maxNImp@20,
//                                  invMassA@24, invMassB@28, bodyA@32, bodyB@36,
//                                  flags@40, origRowIdx@44)
//   AvbdGpuVelNormalAngRO  = 48B  (armA@0, armB@12, spin0A@24, spin0B@36)
//   AvbdGpuVelIsoTangentRO = 48B  (t0@0, fric@12, tStep@16, invTStep@20,
//                                  armA@24, armB@28, armInvIA@32, armInvIB@36,
//                                  nRespT0@40, nRespT1@44)
//   AvbdGpuVelTangentRO    = 96B  (t0@0, fric@12, nResp@16, tStep@28,
//                                  tInv@32, invTStepSq@44, spin1A@48, spin2A@60,
//                                  spin1B@72, spin2B@84)
//   AvbdGpuVelStateRW      = 16B  (nImp@0, tImp0@4, tImp1@8, flags@12)
//   AvbdVelocityPair       = 24B  (linear@0, angular@12)
//   AvbdGpuPatchMeta       = 40B  (rowStart@0, rowCount@4, isDyn@8, hasThresh@12,
//                                  bodyA@16, bodyB@20, partId@24, shapeInter@32)
//   AvbdGpuWarmEntry       = 124B (n@0, t0@12, t1@24, detRA@36, detRB@48,
//                                  rA@60, rB@72, dualForce@84, dualPen@96,
//                                  nodeA@108, nodeB@112, stick@116, pad@120)
//   AvbdGpuArtiProxy       = 784B (hasEffMass@620)
//   PxgBodySim             = 224B
//   PxgSolverBodyData      = 96B
//   PxgSolverTxIData       = 64B
//   PxgSolverBodySleepData = 8B
//   PxgContactManagerInput = 16B
//   PxgShape               = 48B  (type@40)
//   PxsCachedTransform     = 32B  (q@0, p@16)
// ===========================================================================

struct AvbdFullIterWgsl
{
    uint blockConstraintBatch;
    uint livePoses;
    uint bodiesPrimal;
    uint bodiesCold;
    uint rowsPrimal;
    uint rowsCold;
    uint duals;
    uint velNormalCoreRO;
    uint velNormalAngRO;
    uint velTangentRO;
    uint velStateRW;
    uint velPackedNormalCoreRO;
    uint velPackedNormalAngRO;
    uint velPackedTangentRO;
    uint velPackedStateRW;
    uint velocities;
    uint patchMeta;
    uint bodyRowCounts;
    uint bodyOffsets;
    uint bodyWriteCursors;
    uint bodyRowIndices;
    uint bodyColors;
    uint blockSums;
    uint blockContactCounts;
    uint contactBodies;
    uint colorCounts;
    uint colorRoundCounts;
    uint colorOffsets;
    uint colorCursors;
    uint colorBodies;
    uint overflowBodies;
    uint velBodyHasStatic;
    uint velStaticBodies;
    uint velStaticBodySpans;
    uint velBodyEpoch;
    uint velPartPatchCounts;
    uint velPartRowCounts;
    uint velPartPatchOffsets;
    uint velPartSingleRowBases;
    uint velPartBases;
    uint velPartPatchCursors;
    uint velPartRowCursors;
    uint velPackedPatchSpans;
    uint partitionBatchOffsets;
    uint cmInputs;
    uint gpuShapes;
    uint gpuShapeNodes;
    uint gpuTransformCache;
    uint edgeWarmCountPrev;
    uint edgeWarmCountCurr;
    uint edgeWarmClaimed;
    uint edgeWarmPrev;
    uint edgeWarmCurr;
    uint counters;
    uint artiCoreDesc;
    uint artiLinkBase;
    uint artiActiveLinkOffsets;
    uint artiLinkOwner;
    uint artiProxies;
    uint artiAnyScaleBoosted;
    uint useFeatherstoneCoupling;
    uint numRigidBodies;
    uint totalBodies;
    uint nbActiveArticulations;
    uint totalArtiLinks;
    uint totalArticulationCapacity;
    uint maxRows;
    uint numGpuCmInputs;
    uint maxEdgeWarm;
    uint maxForceBufferElems;
    uint maxPatchMeta;
    uint bodyOffset;
    uint nbTruePartitions;
    uint totalContactBatches;
    uint maxPositionIterations;
    float beta;
    float bounceThreshold;
    float lengthScale;
    uint softCouplingRows;
    uint softFemAttachRows;
    uint softCouplingCounters;
    uint softCouplingCounts;
    uint softCouplingOffsets;
    uint softCouplingCursors;
    uint softCouplingRowIds;
    uint softCouplingCapacity;
    uint softFemAttachCapacity;
    uint particleContactRows;
    uint particleRigidWrenches;
    uint particleContactCount;
    uint particleDynContactCounter;
    uint particleContactCapacity;
    uint overflowReport;
    uint maxVelocityIterations;
    uint maxPositionIterationsCap;
    uint maxVelocityIterationsCap;
    uint configFlags;
    float penaltyScale;
    float chebyshevRho;
    float particleBoundaryStiffnessScale;
    float particleSplitImpulseThreshold;
    float particleVelocityFilterRatio;
    float particleVelocityFilterScale;
    float dt;
    float invDtF32;
};

AvbdFullIterWgsl avbdLdFullIterWgsl(uint sharedDesc)
{
    AvbdFullIterWgsl d;
    d.dt = pxgArenaF(sharedDesc + 76u);
    d.invDtF32 = pxgArenaF(sharedDesc + 84u);
    const uint it = sharedDesc + 96u;
    d.blockConstraintBatch = pxgArenaU(it + 0u);
    d.livePoses = pxgArenaU(it + 8u);
    d.bodiesPrimal = pxgArenaU(it + 16u);
    d.bodiesCold = pxgArenaU(it + 24u);
    d.rowsPrimal = pxgArenaU(it + 32u);
    d.rowsCold = pxgArenaU(it + 40u);
    d.duals = pxgArenaU(it + 48u);
    d.velNormalCoreRO = pxgArenaU(it + 56u);
    d.velNormalAngRO = pxgArenaU(it + 64u);
    d.velTangentRO = pxgArenaU(it + 72u);
    d.velStateRW = pxgArenaU(it + 80u);
    d.velPackedNormalCoreRO = pxgArenaU(it + 88u);
    d.velPackedNormalAngRO = pxgArenaU(it + 96u);
    d.velPackedTangentRO = pxgArenaU(it + 104u);
    d.velPackedStateRW = pxgArenaU(it + 112u);
    d.velocities = pxgArenaU(it + 120u);
    d.patchMeta = pxgArenaU(it + 128u);
    d.bodyRowCounts = pxgArenaU(it + 136u);
    d.bodyOffsets = pxgArenaU(it + 144u);
    d.bodyWriteCursors = pxgArenaU(it + 152u);
    d.bodyRowIndices = pxgArenaU(it + 160u);
    d.bodyColors = pxgArenaU(it + 168u);
    d.blockSums = pxgArenaU(it + 176u);
    d.blockContactCounts = pxgArenaU(it + 184u);
    d.contactBodies = pxgArenaU(it + 192u);
    d.colorCounts = pxgArenaU(it + 200u);
    d.colorRoundCounts = pxgArenaU(it + 208u);
    d.colorOffsets = pxgArenaU(it + 216u);
    d.colorCursors = pxgArenaU(it + 224u);
    d.colorBodies = pxgArenaU(it + 232u);
    d.overflowBodies = pxgArenaU(it + 240u);
    d.velBodyHasStatic = pxgArenaU(it + 248u);
    d.velStaticBodies = pxgArenaU(it + 256u);
    d.velStaticBodySpans = pxgArenaU(it + 264u);
    d.velBodyEpoch = pxgArenaU(it + 272u);
    d.velPartPatchCounts = pxgArenaU(it + 280u);
    d.velPartRowCounts = pxgArenaU(it + 288u);
    d.velPartPatchOffsets = pxgArenaU(it + 296u);
    d.velPartSingleRowBases = pxgArenaU(it + 304u);
    d.velPartBases = pxgArenaU(it + 312u);
    d.velPartPatchCursors = pxgArenaU(it + 320u);
    d.velPartRowCursors = pxgArenaU(it + 328u);
    d.velPackedPatchSpans = pxgArenaU(it + 336u);
    d.partitionBatchOffsets = pxgArenaU(it + 344u);
    d.cmInputs = pxgArenaU(it + 352u);
    d.gpuShapes = pxgArenaU(it + 360u);
    d.gpuShapeNodes = pxgArenaU(it + 368u);
    d.gpuTransformCache = pxgArenaU(it + 376u);
    d.edgeWarmCountPrev = pxgArenaU(it + 384u);
    d.edgeWarmCountCurr = pxgArenaU(it + 392u);
    d.edgeWarmClaimed = pxgArenaU(it + 400u);
    d.edgeWarmPrev = pxgArenaU(it + 408u);
    d.edgeWarmCurr = pxgArenaU(it + 416u);
    d.counters = pxgArenaU(it + 424u);
    d.artiCoreDesc = pxgArenaU(it + 432u);
    d.artiLinkBase = pxgArenaU(it + 440u);
    d.artiActiveLinkOffsets = pxgArenaU(it + 448u);
    d.artiLinkOwner = pxgArenaU(it + 456u);
    d.artiProxies = pxgArenaU(it + 464u);
    d.artiAnyScaleBoosted = pxgArenaU(it + 472u);
    d.useFeatherstoneCoupling = pxgArenaU(it + 480u);
    d.numRigidBodies = pxgArenaU(it + 484u);
    d.totalBodies = pxgArenaU(it + 488u);
    d.nbActiveArticulations = pxgArenaU(it + 492u);
    d.totalArtiLinks = pxgArenaU(it + 496u);
    d.totalArticulationCapacity = pxgArenaU(it + 500u);
    d.maxRows = pxgArenaU(it + 512u);
    d.numGpuCmInputs = pxgArenaU(it + 516u);
    d.maxEdgeWarm = pxgArenaU(it + 520u);
    d.maxForceBufferElems = pxgArenaU(it + 524u);
    d.maxPatchMeta = pxgArenaU(it + 528u);
    d.bodyOffset = pxgArenaU(it + 532u);
    d.nbTruePartitions = pxgArenaU(it + 536u);
    d.totalContactBatches = pxgArenaU(it + 540u);
    d.maxPositionIterations = pxgArenaU(it + 544u);
    d.beta = pxgArenaF(it + 548u);
    d.bounceThreshold = pxgArenaF(it + 552u);
    d.lengthScale = pxgArenaF(it + 556u);
    d.softCouplingRows = pxgArenaU(it + 560u);
    d.softFemAttachRows = pxgArenaU(it + 568u);
    d.softCouplingCounters = pxgArenaU(it + 576u);
    d.softCouplingCounts = pxgArenaU(it + 584u);
    d.softCouplingOffsets = pxgArenaU(it + 592u);
    d.softCouplingCursors = pxgArenaU(it + 600u);
    d.softCouplingRowIds = pxgArenaU(it + 608u);
    d.softCouplingCapacity = pxgArenaU(it + 616u);
    d.softFemAttachCapacity = pxgArenaU(it + 620u);
    d.particleContactRows = pxgArenaU(it + 624u);
    d.particleRigidWrenches = pxgArenaU(it + 632u);
    d.particleContactCount = pxgArenaU(it + 640u);
    d.particleDynContactCounter = pxgArenaU(it + 648u);
    d.particleContactCapacity = pxgArenaU(it + 656u);
    d.overflowReport = pxgArenaU(it + 664u);
    d.maxVelocityIterations = pxgArenaU(it + 672u);
    d.maxPositionIterationsCap = pxgArenaU(it + 676u);
    d.maxVelocityIterationsCap = pxgArenaU(it + 680u);
    d.configFlags = pxgArenaU(it + 684u);
    d.penaltyScale = pxgArenaF(it + 688u);
    d.chebyshevRho = pxgArenaF(it + 692u);
    d.particleBoundaryStiffnessScale = pxgArenaF(it + 696u);
    d.particleSplitImpulseThreshold = pxgArenaF(it + 700u);
    d.particleVelocityFilterRatio = pxgArenaF(it + 704u);
    d.particleVelocityFilterScale = pxgArenaF(it + 708u);
    return d;
}

struct AvbdRowPrimalVal
{
    PxgVec3 n;
    float normalBias;
    PxgVec3 t0;
    float tangentBias0;
    PxgVec3 normalArmA;
    float tangentBias1;
    PxgVec3 normalArmB;
    float friction;
    uint bodyA;
    uint bodyB;
    uint flags;
    float minForce;
    PxgVec3 tangentArmA;
    float slidingFriction;
    PxgVec3 tangentArmB;
};

AvbdRowPrimalVal avbdLdRowPrimalWgsl(uint base)
{
    AvbdRowPrimalVal r;
    r.n = pxgArenaLdVec3(base + 0u);
    r.normalBias = pxgArenaF(base + 12u);
    r.t0 = pxgArenaLdVec3(base + 16u);
    r.tangentBias0 = pxgArenaF(base + 28u);
    r.normalArmA = pxgArenaLdVec3(base + 32u);
    r.tangentBias1 = pxgArenaF(base + 44u);
    r.normalArmB = pxgArenaLdVec3(base + 48u);
    r.friction = pxgArenaF(base + 60u);
    r.bodyA = pxgArenaU(base + 64u);
    r.bodyB = pxgArenaU(base + 68u);
    r.flags = pxgArenaU(base + 72u);
    r.minForce = pxgArenaF(base + 76u);
    r.tangentArmA = pxgArenaLdVec3(base + 80u);
    r.slidingFriction = pxgArenaF(base + 92u);
    r.tangentArmB = pxgArenaLdVec3(base + 96u);
    return r;
}

void avbdStRowPrimalWgsl(uint base, AvbdRowPrimalVal r)
{
    pxgArenaStVec3(base + 0u, r.n);
    pxgArenaSetF(base + 12u, r.normalBias);
    pxgArenaStVec3(base + 16u, r.t0);
    pxgArenaSetF(base + 28u, r.tangentBias0);
    pxgArenaStVec3(base + 32u, r.normalArmA);
    pxgArenaSetF(base + 44u, r.tangentBias1);
    pxgArenaStVec3(base + 48u, r.normalArmB);
    pxgArenaSetF(base + 60u, r.friction);
    pxgArenaSetU(base + 64u, r.bodyA);
    pxgArenaSetU(base + 68u, r.bodyB);
    pxgArenaSetU(base + 72u, r.flags);
    pxgArenaSetF(base + 76u, r.minForce);
    pxgArenaStVec3(base + 80u, r.tangentArmA);
    pxgArenaSetF(base + 92u, r.slidingFriction);
    pxgArenaStVec3(base + 96u, r.tangentArmB);
    pxgArenaSetF(base + 108u, 0.0f);
    pxgArenaSetU(base + 112u, 0u);
    pxgArenaSetU(base + 116u, 0u);
    pxgArenaSetU(base + 120u, 0u);
    pxgArenaSetU(base + 124u, 0u);
}

struct AvbdDualVal
{
    PxgVec3 force;
    uint stick;
    PxgVec3 penalty;
};

AvbdDualVal avbdLdDualWgsl(uint base)
{
    AvbdDualVal d;
    d.force = pxgArenaLdVec3(base + 0u);
    d.stick = pxgArenaU(base + 12u);
    d.penalty = pxgArenaLdVec3(base + 16u);
    return d;
}

void avbdStDualWgsl(uint base, AvbdDualVal d)
{
    pxgArenaStVec3(base + 0u, d.force);
    pxgArenaSetU(base + 12u, d.stick);
    pxgArenaStVec3(base + 16u, d.penalty);
    pxgArenaSetF(base + 28u, 0.0f);
}

struct AvbdVelCoreVal
{
    PxgVec3 n;
    float normalEffectiveMass;
    float normalTarget;
    float maxNormalImpulse;
    float invMassA;
    float invMassB;
    uint bodyA;
    uint bodyB;
    uint flags;
    uint origRowIdx;
};

AvbdVelCoreVal avbdLdVelCoreWgsl(uint base)
{
    AvbdVelCoreVal r;
    r.n = pxgArenaLdVec3(base + 0u);
    r.normalEffectiveMass = pxgArenaF(base + 12u);
    r.normalTarget = pxgArenaF(base + 16u);
    r.maxNormalImpulse = pxgArenaF(base + 20u);
    r.invMassA = pxgArenaF(base + 24u);
    r.invMassB = pxgArenaF(base + 28u);
    r.bodyA = pxgArenaU(base + 32u);
    r.bodyB = pxgArenaU(base + 36u);
    r.flags = pxgArenaU(base + 40u);
    r.origRowIdx = pxgArenaU(base + 44u);
    return r;
}

void avbdStVelCoreWgsl(uint base, AvbdVelCoreVal r)
{
    pxgArenaStVec3(base + 0u, r.n);
    pxgArenaSetF(base + 12u, r.normalEffectiveMass);
    pxgArenaSetF(base + 16u, r.normalTarget);
    pxgArenaSetF(base + 20u, r.maxNormalImpulse);
    pxgArenaSetF(base + 24u, r.invMassA);
    pxgArenaSetF(base + 28u, r.invMassB);
    pxgArenaSetU(base + 32u, r.bodyA);
    pxgArenaSetU(base + 36u, r.bodyB);
    pxgArenaSetU(base + 40u, r.flags);
    pxgArenaSetU(base + 44u, r.origRowIdx);
}

struct AvbdVelAngVal
{
    PxgVec3 armA;
    PxgVec3 armB;
    PxgVec3 spin0A;
    PxgVec3 spin0B;
};

AvbdVelAngVal avbdLdVelAngWgsl(uint base)
{
    AvbdVelAngVal r;
    r.armA = pxgArenaLdVec3(base + 0u);
    r.armB = pxgArenaLdVec3(base + 12u);
    r.spin0A = pxgArenaLdVec3(base + 24u);
    r.spin0B = pxgArenaLdVec3(base + 36u);
    return r;
}

void avbdStVelAngWgsl(uint base, AvbdVelAngVal r)
{
    pxgArenaStVec3(base + 0u, r.armA);
    pxgArenaStVec3(base + 12u, r.armB);
    pxgArenaStVec3(base + 24u, r.spin0A);
    pxgArenaStVec3(base + 36u, r.spin0B);
}

AvbdVelIsoTangentVal avbdLdVelIsoWgsl(uint base)
{
    AvbdVelIsoTangentVal r;
    r.t0 = pxgArenaLdVec3(base + 0u);
    r.friction = pxgArenaF(base + 12u);
    r.tangentStep = pxgArenaF(base + 16u);
    r.invTangentStep = pxgArenaF(base + 20u);
    r.armA = pxgArenaF(base + 24u);
    r.armB = pxgArenaF(base + 28u);
    r.armInvIA = pxgArenaF(base + 32u);
    r.armInvIB = pxgArenaF(base + 36u);
    r.normalRespT0 = pxgArenaF(base + 40u);
    r.normalRespT1 = pxgArenaF(base + 44u);
    return r;
}

void avbdStVelIsoWgsl(uint base, AvbdVelIsoTangentVal r)
{
    pxgArenaStVec3(base + 0u, r.t0);
    pxgArenaSetF(base + 12u, r.friction);
    pxgArenaSetF(base + 16u, r.tangentStep);
    pxgArenaSetF(base + 20u, r.invTangentStep);
    pxgArenaSetF(base + 24u, r.armA);
    pxgArenaSetF(base + 28u, r.armB);
    pxgArenaSetF(base + 32u, r.armInvIA);
    pxgArenaSetF(base + 36u, r.armInvIB);
    pxgArenaSetF(base + 40u, r.normalRespT0);
    pxgArenaSetF(base + 44u, r.normalRespT1);
}

struct AvbdVelTangentVal
{
    PxgVec3 t0;
    float friction;
    PxgVec3 normalResponse;
    float tangentStep;
    PxgVec3 tangentInverse;
    float slidingFriction;
    PxgVec3 spin1A;
    PxgVec3 spin2A;
    PxgVec3 spin1B;
    PxgVec3 spin2B;
};

AvbdVelTangentVal avbdLdVelTangentWgsl(uint base)
{
    AvbdVelTangentVal r;
    r.t0 = pxgArenaLdVec3(base + 0u);
    r.friction = pxgArenaF(base + 12u);
    r.normalResponse = pxgArenaLdVec3(base + 16u);
    r.tangentStep = pxgArenaF(base + 28u);
    r.tangentInverse = pxgArenaLdVec3(base + 32u);
    r.slidingFriction = pxgArenaF(base + 44u);
    r.spin1A = pxgArenaLdVec3(base + 48u);
    r.spin2A = pxgArenaLdVec3(base + 60u);
    r.spin1B = pxgArenaLdVec3(base + 72u);
    r.spin2B = pxgArenaLdVec3(base + 84u);
    return r;
}

void avbdStVelTangentWgsl(uint base, AvbdVelTangentVal r)
{
    pxgArenaStVec3(base + 0u, r.t0);
    pxgArenaSetF(base + 12u, r.friction);
    pxgArenaStVec3(base + 16u, r.normalResponse);
    pxgArenaSetF(base + 28u, r.tangentStep);
    pxgArenaStVec3(base + 32u, r.tangentInverse);
    pxgArenaSetF(base + 44u, r.slidingFriction);
    pxgArenaStVec3(base + 48u, r.spin1A);
    pxgArenaStVec3(base + 60u, r.spin2A);
    pxgArenaStVec3(base + 72u, r.spin1B);
    pxgArenaStVec3(base + 84u, r.spin2B);
}

struct AvbdVelStateVal
{
    float normalImpulse;
    float tangentImpulse0;
    float tangentImpulse1;
    uint flags;
};

AvbdVelStateVal avbdLdVelStateWgsl(uint base)
{
    AvbdVelStateVal s;
    s.normalImpulse = pxgArenaF(base + 0u);
    s.tangentImpulse0 = pxgArenaF(base + 4u);
    s.tangentImpulse1 = pxgArenaF(base + 8u);
    s.flags = pxgArenaU(base + 12u);
    return s;
}

void avbdStVelStateWgsl(uint base, AvbdVelStateVal s)
{
    pxgArenaSetF(base + 0u, s.normalImpulse);
    pxgArenaSetF(base + 4u, s.tangentImpulse0);
    pxgArenaSetF(base + 8u, s.tangentImpulse1);
    pxgArenaSetU(base + 12u, s.flags);
}

void avbdCopyWordsWgsl(uint dst, uint src, uint wordCount)
{
    for (uint i = 0u; i < wordCount; ++i)
        pxgArenaSetU(dst + i * 4u, pxgArenaU(src + i * 4u));
}

PxgVec3 avbdRowCoordinatesWgsl(uint livePoses, AvbdRowPrimalVal row, PxgVec3 t1)
{
    PxgVec3 np0, np1;
    const uint b0 = row.bodyA;
    const uint b1 = row.bodyB;
    if ((row.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u)
    {
        np0 = (b0 != AVBD_EMBED_MAX_U32 && b0 != 0u) ? pxgArenaLdVec3(livePoses + b0 * 32u) : row.normalArmA;
        np1 = (b1 != AVBD_EMBED_MAX_U32 && b1 != 0u) ? pxgArenaLdVec3(livePoses + b1 * 32u) : row.normalArmB;
    }
    else
    {
        if (b0 != AVBD_EMBED_MAX_U32)
        {
            const uint lp0 = livePoses + b0 * 32u;
            np0 = pxgArenaLdVec3(lp0 + 0u) + pxgQuatRotate(pxgArenaLdQuat(lp0 + 16u), row.normalArmA);
        }
        else
            np0 = row.normalArmA;

        if (b1 != AVBD_EMBED_MAX_U32)
        {
            const uint lp1 = livePoses + b1 * 32u;
            np1 = pxgArenaLdVec3(lp1 + 0u) + pxgQuatRotate(pxgArenaLdQuat(lp1 + 16u), row.normalArmB);
        }
        else
            np1 = row.normalArmB;
    }

    if ((row.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u)
    {
        const PxgVec3 diff = np0 - np1;
        return pxgVec3(
            pxgDot(row.n, diff) + row.normalBias,
            pxgDot(row.t0, diff) + row.tangentBias0,
            pxgDot(t1, diff) + row.tangentBias1);
    }

    PxgVec3 tp0 = row.tangentArmA;
    PxgVec3 tp1 = row.tangentArmB;
    if (b0 != AVBD_EMBED_MAX_U32)
    {
        const uint lp0 = livePoses + b0 * 32u;
        tp0 = pxgArenaLdVec3(lp0 + 0u) + pxgQuatRotate(pxgArenaLdQuat(lp0 + 16u), tp0);
    }
    if (b1 != AVBD_EMBED_MAX_U32)
    {
        const uint lp1 = livePoses + b1 * 32u;
        tp1 = pxgArenaLdVec3(lp1 + 0u) + pxgQuatRotate(pxgArenaLdQuat(lp1 + 16u), tp1);
    }
    const PxgVec3 tDiff = tp0 - tp1;
    return pxgVec3(
        pxgDot(row.n, np0 - np1) + row.normalBias,
        pxgDot(row.t0, tDiff) + row.tangentBias0,
        pxgDot(t1, tDiff) + row.tangentBias1);
}

PxgVec3 avbdRowForceWgsl(AvbdRowPrimalVal row, AvbdDualVal dual, PxgVec3 c, out bool stick)
{
    PxgVec3 f;
    f.x = avbdUnilateralContactGradient(c.x, dual.penalty.x, dual.force.x, row.minForce);
    if (row.friction > 0.0f)
    {
        avbdPositionTangents(f.x, row.friction, c.y, c.z, dual.penalty.y, dual.penalty.z,
            dual.force.y, dual.force.z, f.y, f.z, stick, row.slidingFriction);
    }
    else
    {
        f.y = 0.0f;
        f.z = 0.0f;
        stick = false;
    }
    return f;
}

float avbdRowMobilityColdWgsl(
    uint bodiesCold, uint livePoses, AvbdRowPrimalVal row, PxgVec3 axisVec, bool useTangentArm)
{
    float w = 0.0f;
    for (uint side = 0u; side < 2u; ++side)
    {
        const uint b = (side != 0u) ? row.bodyB : row.bodyA;
        if (b == AVBD_EMBED_MAX_U32)
            continue;
        const uint lp = livePoses + b * 32u;
        if (pxgArenaU(lp + 12u) == 0u)
            continue;
        const uint bc = bodiesCold + b * 112u;
        const PxgVec3 arm = useTangentArm
            ? ((side != 0u) ? row.tangentArmB : row.tangentArmA)
            : ((side != 0u) ? row.normalArmB : row.normalArmA);
        w += avbdLiveAxisResponse(
            pxgArenaF(bc + 40u), pxgArenaLdVec3(bc + 60u),
            pxgArenaLdQuat(bc + 0u), pxgArenaLdQuat(lp + 16u), axisVec, arm);
    }
    return (avbdIsFiniteF(w) && w > 1.0e-12f) ? w : 0.0f;
}

void avbdConditionRowTangentsWgsl(
    uint bodiesCold, uint livePoses, AvbdRowPrimalVal row, PxgVec3 t1, float dt, inout AvbdDualVal dual)
{
    const float w0 = avbdRowMobilityColdWgsl(bodiesCold, livePoses, row, row.t0, true);
    const float w1 = avbdRowMobilityColdWgsl(bodiesCold, livePoses, row, t1, true);
    if (w0 > 0.0f && w1 > 0.0f && dt > 0.0f)
    {
        const float scale = AVBD_CONTACT_CONDITIONING * (1.0f / (dt * dt));
        avbdApplyContactPenaltyFloor(dual.penalty.y, scale / w0);
        avbdApplyContactPenaltyFloor(dual.penalty.z, scale / w1);
    }
}

void avbdAccumPrimalRow3Wgsl(inout float h[21], inout float rhs[6], PxgVec3 v, float pen, float fAxis)
{
    rhs[0] -= v.x * fAxis;
    rhs[1] -= v.y * fAxis;
    rhs[2] -= v.z * fAxis;
    const float p0 = pen * v.x;
    const float p1 = pen * v.y;
    const float p2 = pen * v.z;
    h[avbdSymIdx(0u, 0u)] += p0 * v.x;
    h[avbdSymIdx(0u, 1u)] += p0 * v.y;
    h[avbdSymIdx(0u, 2u)] += p0 * v.z;
    h[avbdSymIdx(1u, 1u)] += p1 * v.y;
    h[avbdSymIdx(1u, 2u)] += p1 * v.z;
    h[avbdSymIdx(2u, 2u)] += p2 * v.z;
}

void avbdAccumPrimalRow6Wgsl(inout float h[21], inout float rhs[6], PxgVec3 v, PxgVec3 arm, float pen, float fAxis)
{
    const PxgVec3 w = pxgCross(arm, v);
    const float j[6] = { v.x, v.y, v.z, w.x, w.y, w.z };
    for (uint a = 0u; a < 6u; ++a)
    {
        rhs[a] -= j[a] * fAxis;
        const float penJa = pen * j[a];
        for (uint k = a; k < 6u; ++k)
            h[avbdSymIdx(a, k)] += penJa * j[k];
    }
}

void avbdAccumPrimalContactRowWgsl(
    uint b, PxgTransform pose, PxgVec3 bpTarget, AvbdFullIterWgsl iter,
    uint rowIdx, inout float h[21], inout float rhs[6])
{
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
    const bool hasOther = (other != AVBD_EMBED_MAX_U32);
    if (hasOther)
    {
        const uint olp = iter.livePoses + other * 32u;
        otherP = pxgArenaLdVec3(olp + 0u);
        otherQ = pxgArenaLdQuat(olp + 16u);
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
    PxgVec3 c = pxgVec3(pxgDot(row.n, nDiff) + row.normalBias, 0.0f, 0.0f);
    if (hasFriction)
    {
        if (sameArms)
        {
            c.y = pxgDot(row.t0, nDiff) + row.tangentBias0;
            c.z = pxgDot(t1, nDiff) + row.tangentBias1;
        }
        else
        {
            tangentArm = pxgQuatRotate(pose.q, side ? row.tangentArmB : row.tangentArmA);
            const PxgVec3 myTPt = pose.p + tangentArm;
            const PxgVec3 otherLocalTArm = side ? row.tangentArmA : row.tangentArmB;
            const PxgVec3 otherTPt = hasOther ? (otherP + pxgQuatRotate(otherQ, otherLocalTArm)) : otherLocalTArm;
            const PxgVec3 tDiff = side ? (otherTPt - myTPt) : (myTPt - otherTPt);
            c.y = pxgDot(row.t0, tDiff) + row.tangentBias0;
            c.z = pxgDot(t1, tDiff) + row.tangentBias1;
        }
    }

    bool stick = false;
    const PxgVec3 f = avbdRowForceWgsl(row, dual, c, stick);
    const PxgVec3 vn = side ? -row.n : row.n;
    if (!(f.x < 0.0f))
    {
        if (c.x + pxgDot(vn, bpTarget - pose.p) > 0.0f)
            return;
        if (zeroNArms)
            avbdAccumPrimalRow3Wgsl(h, rhs, vn, dual.penalty.x, 0.0f);
        else
            avbdAccumPrimalRow6Wgsl(h, rhs, vn, normalArm, dual.penalty.x, 0.0f);
        return;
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

void avbdSolvePrimalBodyWgsl(uint b, AvbdFullIterWgsl iter)
{
    if (pxgArenaU(iter.bodiesCold + b * 112u + 104u) != 0u)
        return;
    const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
    const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
    const uint sCnt = (iter.softCouplingRows != 0u && iter.softCouplingCounts != 0u)
        ? pxgArenaU(iter.softCouplingCounts + b * 4u) : 0u;
    const uint pCnt = avbdParticleWrenchCountWgsl(iter.particleRigidWrenches, b);
    if (begin == end && sCnt == 0u && pCnt == 0u)
        return;

    const uint lpAddr = iter.livePoses + b * 32u;
    const AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(iter.bodiesPrimal + b * 64u);
    PxgTransform pose;
    pose.p = pxgArenaLdVec3(lpAddr + 0u);
    pose.q = pxgArenaLdQuat(lpAddr + 16u);

    const PxgMat33 inertiaWorldInvH2 = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));

    const AvbdEmbedRotPotential rot = avbdEmbedRotationInertialPotential(bp.rotationTarget, pose.q, inertiaWorldInvH2);

    float h[21];
    for (uint i = 0u; i < 21u; ++i)
        h[i] = 0.0f;
    float rhs[6];
    const PxgVec3 linear = (pose.p - bp.target) * bp.massInvH2;
    rhs[0] = -linear.x;
    rhs[1] = -linear.y;
    rhs[2] = -linear.z;
    rhs[3] = -rot.gradient.x;
    rhs[4] = -rot.gradient.y;
    rhs[5] = -rot.gradient.z;
    h[avbdSymIdx(0u, 0u)] = bp.massInvH2;
    h[avbdSymIdx(1u, 1u)] = bp.massInvH2;
    h[avbdSymIdx(2u, 2u)] = bp.massInvH2;
    h[avbdSymIdx(3u, 3u)] = rot.gn00;
    h[avbdSymIdx(3u, 4u)] = rot.gn01;
    h[avbdSymIdx(3u, 5u)] = rot.gn02;
    h[avbdSymIdx(4u, 4u)] = rot.gn11;
    h[avbdSymIdx(4u, 5u)] = rot.gn12;
    h[avbdSymIdx(5u, 5u)] = rot.gn22;

    for (uint slot = begin; slot < end; ++slot)
        avbdAccumPrimalContactRowWgsl(b, pose, bp.target, iter, pxgArenaU(iter.bodyRowIndices + slot * 4u), h, rhs);

    if (sCnt != 0u)
    {
        float dummyEnergy = 0.0f;
        avbdSoftGatherOnRigidArrWgsl(iter.softCouplingRows, iter.softCouplingCounts,
            iter.softCouplingOffsets, iter.softCouplingRowIds, b, pose, h, rhs, false, false, dummyEnergy);
    }
    if (pCnt != 0u)
    {
        float dummyEnergy = 0.0f;
        avbdParticleGatherOnRigidArrWgsl(iter.particleRigidWrenches, b, pose, h, rhs, false, false, dummyEnergy);
    }

    float x[6];
    if (!avbdRigidLdlt6InPlace(h, rhs, bp.lockFlags, x))
    {
        avbdWgFaultOr(1u);
        return;
    }
    avbdEmbedApplyDelta(pose, pxgVec3(x[0], x[1], x[2]), pxgVec3(x[3], x[4], x[5]));
    if (!avbdTransformIsFinite(pose))
    {
        avbdWgFaultOr(1u);
        return;
    }
    pxgArenaStVec3(lpAddr + 0u, pose.p);
    pxgArenaStQuat(lpAddr + 16u, pose.q);
}

groupshared Atomic<uint> gAvbdWgFaultBits;

void avbdWgFaultReset(uint tid)
{
    if (tid == 0u)
        gAvbdWgFaultBits.store(0u);
}

void avbdWgFaultOr(uint bits)
{
    gAvbdWgFaultBits.or(bits);
}

void avbdWgFaultFlush(uint counters, uint tid)
{
    pxgStorageGroupBarrier();
    if (tid == 0u)
    {
        const uint bits = gAvbdWgFaultBits.load();
        if (bits != 0u)
        {
            pxgArenaSetU(counters + AVBD_CTR_INVALID * 4u, pxgArenaU(counters + AVBD_CTR_INVALID * 4u) | bits);
            gAvbdWgFaultBits.store(0u);
        }
    }
    pxgStorageGroupBarrier();
}

float avbdUpdateDualRowWgsl(uint r, AvbdFullIterWgsl iter, float dt)
{
    const AvbdRowPrimalVal row = avbdLdRowPrimalWgsl(iter.rowsPrimal + r * 128u);
    AvbdDualVal dual = avbdLdDualWgsl(iter.duals + r * 32u);
    const PxgVec3 t1 = pxgCross(row.n, row.t0);
    const PxgVec3 c = avbdRowCoordinatesWgsl(iter.livePoses, row, t1);
    bool stick = false;
    const PxgVec3 f = avbdRowForceWgsl(row, dual, c, stick);
    const bool newlyLoaded = (f.x < 0.0f && dual.force.x >= 0.0f);

    if (f.x < 0.0f)
        dual.penalty.x = avbdGrowContactPenalty(dual.penalty.x, iter.beta, c.x);
    if (stick)
    {
        dual.penalty.y = avbdGrowContactPenalty(dual.penalty.y, iter.beta, c.y);
        dual.penalty.z = avbdGrowContactPenalty(dual.penalty.z, iter.beta, c.z);
    }
    if (newlyLoaded)
        avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, row, t1, dt, dual);

    dual.force = f;
    dual.stick = stick ? 1u : 0u;
    if (!avbdIsFiniteV3(c) || !avbdIsFiniteV3(f) || !avbdIsFiniteV3(dual.penalty))
        avbdWgFaultOr(1u);
    avbdStDualWgsl(iter.duals + r * 32u, dual);
    return c.x;
}

void avbdVisitVelNormalWgsl(
    uint velocities,
    AvbdVelCoreVal roCore,
    uint angArr,
    uint rowIdx,
    inout AvbdVelStateVal st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint velEpoch,
    uint sweepTag,
    bool checkOnly,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    if ((flags & AVBD_VEL_SOLVE_NORMAL) == 0u)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;

    if ((flags & AVBD_VEL_ZERO_SPIN) != 0u)
    {
        const PxgVec3 vLinA = (b0 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b0 * 24u) : pxgVec3Zero();
        const PxgVec3 vLinB = (b1 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b1 * 24u) : pxgVec3Zero();
        const float gap = pxgDot(roCore.n, vLinA - vLinB) - roCore.normalTarget;
        if (checkOnly || trackDirty)
        {
            const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
            const float s = max(abs(gap), abs(roCore.normalTarget));
            if (checkOnly)
            {
                avbdMaterialResidualInclude(res, e, s);
                return;
            }
            if (e > 1.0e-5f * max(1.0f, s))
                dirtyFlag = true;
        }

        const float oldN = st.normalImpulse;
        const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
        st.normalImpulse = newN;
        const float dN = newN - oldN;
        if (abs(dN) < 1.0e-12f)
            return;

        const PxgVec3 impulse = roCore.n * dN;
        if (dynA)
        {
            pxgArenaStVec3(velocities + b0 * 24u,
                vLinA + avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u));
            if (velEpoch != 0u)
                pxgArenaSetU(velEpoch + b0 * 4u, sweepTag);
        }
        if (dynB)
        {
            pxgArenaStVec3(velocities + b1 * 24u,
                vLinB - avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u));
            if (velEpoch != 0u)
                pxgArenaSetU(velEpoch + b1 * 4u, sweepTag);
        }
        return;
    }

    const AvbdVelAngVal roAng = avbdLdVelAngWgsl(angArr + rowIdx * 48u);
    PxgVec3 vLinA = (b0 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b0 * 24u) : pxgVec3Zero();
    PxgVec3 vAngA = (b0 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b0 * 24u + 12u) : pxgVec3Zero();
    PxgVec3 vLinB = (b1 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b1 * 24u) : pxgVec3Zero();
    PxgVec3 vAngB = (b1 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b1 * 24u + 12u) : pxgVec3Zero();

    PxgVec3 relative = pxgVec3Zero();
    if (b0 != AVBD_EMBED_MAX_U32)
        relative = relative + (vLinA + pxgCross(vAngA, roAng.armA));
    if (b1 != AVBD_EMBED_MAX_U32)
        relative = relative - (vLinB + pxgCross(vAngB, roAng.armB));

    const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
    if (checkOnly || trackDirty)
    {
        const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
        const float s = max(abs(gap), abs(roCore.normalTarget));
        if (checkOnly)
        {
            avbdMaterialResidualInclude(res, e, s);
            return;
        }
        if (e > 1.0e-5f * max(1.0f, s))
            dirtyFlag = true;
    }

    const float oldN = st.normalImpulse;
    const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
    st.normalImpulse = newN;
    const float dN = newN - oldN;
    if (abs(dN) < 1.0e-12f)
        return;

    const PxgVec3 impulse = roCore.n * dN;
    if (dynA)
    {
        vLinA = vLinA + avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
        vAngA = vAngA + roAng.spin0A * dN;
        pxgArenaStVec3(velocities + b0 * 24u, vLinA);
        pxgArenaStVec3(velocities + b0 * 24u + 12u, vAngA);
        if (velEpoch != 0u)
            pxgArenaSetU(velEpoch + b0 * 4u, sweepTag);
    }
    if (dynB)
    {
        vLinB = vLinB - avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
        vAngB = vAngB - roAng.spin0B * dN;
        pxgArenaStVec3(velocities + b1 * 24u, vLinB);
        pxgArenaStVec3(velocities + b1 * 24u + 12u, vAngB);
        if (velEpoch != 0u)
            pxgArenaSetU(velEpoch + b1 * 4u, sweepTag);
    }
}

void avbdVisitVelFullWgsl(
    uint velocities,
    AvbdVelCoreVal roCore,
    AvbdVelAngVal roAng,
    AvbdVelTangentVal roT,
    inout AvbdVelStateVal st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint velEpoch,
    uint sweepTag,
    uint mode,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    const bool solveN = (flags & AVBD_VEL_SOLVE_NORMAL) != 0u;
    const bool solveT = (flags & AVBD_VEL_SOLVE_TANGENT) != 0u;
    if (!solveN && !solveT)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;
    PxgVec3 vLinA = (b0 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b0 * 24u) : pxgVec3Zero();
    PxgVec3 vAngA = (b0 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b0 * 24u + 12u) : pxgVec3Zero();
    PxgVec3 vLinB = (b1 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b1 * 24u) : pxgVec3Zero();
    PxgVec3 vAngB = (b1 != AVBD_EMBED_MAX_U32) ? pxgArenaLdVec3(velocities + b1 * 24u + 12u) : pxgVec3Zero();

    const PxgVec3 t1 = pxgCross(roCore.n, roT.t0);
    PxgVec3 change = pxgVec3Zero();

    if (mode == 0u)
    {
        change.x = st.normalImpulse;
        change.y = st.tangentImpulse0;
        change.z = st.tangentImpulse1;
    }
    else
    {
        PxgVec3 relative = pxgVec3Zero();
        if (b0 != AVBD_EMBED_MAX_U32)
            relative = relative + (vLinA + pxgCross(vAngA, roAng.armA));
        if (b1 != AVBD_EMBED_MAX_U32)
            relative = relative - (vLinB + pxgCross(vAngB, roAng.armB));

        if (mode == 2u)
        {
            if (solveN)
            {
                const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                avbdMaterialResidualInclude(res, e, max(abs(gap), abs(roCore.normalTarget)));
            }
            if (solveT)
            {
                const float vt0 = pxgDot(relative, roT.t0);
                const float vt1 = pxgDot(relative, t1);
                float j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
                float j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
                bool stick = false;
                if (roT.slidingFriction < roT.friction && roT.tangentInverse.x > 0.0f)
                {
                    const PxgVec3 inv = roT.tangentInverse;
                    const float a = st.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
                    const float b = st.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
                    const float radius = st.normalImpulse * roT.friction;
                    const float maxAB = max(abs(a), abs(b));
                    if (avbdIsFiniteF(a) && avbdIsFiniteF(b) && radius > 0.0f && maxAB <= radius)
                    {
                        const float na = a / radius;
                        const float nb = b / radius;
                        stick = (na * na + nb * nb) <= 1.0f;
                        if (stick)
                        {
                            j0 = a;
                            j1 = b;
                        }
                    }
                }
                if (!stick)
                    avbdProjectCoulomb(st.normalImpulse, roT.slidingFriction, j0, j1);
                const float d0 = j0 - st.tangentImpulse0;
                const float d1 = j1 - st.tangentImpulse1;
                avbdMaterialResidualInclude(res, sqrt(d0 * d0 + d1 * d1) / roT.tangentStep, sqrt(vt0 * vt0 + vt1 * vt1));
            }
            return;
        }

        if (solveN)
        {
            const float gap = pxgDot(relative, roCore.n) - roCore.normalTarget;
            if (trackDirty)
            {
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                const float s = max(abs(gap), abs(roCore.normalTarget));
                if (e > 1.0e-5f * max(1.0f, s))
                    dirtyFlag = true;
            }
            const float oldN = st.normalImpulse;
            const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
            st.normalImpulse = newN;
            const float dN = newN - oldN;
            if (abs(dN) >= 1.0e-12f)
            {
                change.x = dN;
                relative = relative + roT.normalResponse * dN;
            }
        }
        if (solveT)
        {
            const float vt0 = pxgDot(relative, roT.t0);
            const float vt1 = pxgDot(relative, t1);
            float j0 = st.tangentImpulse0 - roT.tangentStep * vt0;
            float j1 = st.tangentImpulse1 - roT.tangentStep * vt1;
            bool stick = false;
            if (roT.tangentInverse.x > 0.0f)
            {
                const PxgVec3 inv = roT.tangentInverse;
                const float a = st.tangentImpulse0 - inv.x * vt0 - inv.y * vt1;
                const float b = st.tangentImpulse1 - inv.y * vt0 - inv.z * vt1;
                const float radius = st.normalImpulse * roT.friction;
                const float maxAB = max(abs(a), abs(b));
                if (avbdIsFiniteF(a) && avbdIsFiniteF(b) && radius > 0.0f && maxAB <= radius)
                {
                    const float na = a / radius;
                    const float nb = b / radius;
                    stick = (na * na + nb * nb) <= 1.0f;
                    if (stick)
                    {
                        j0 = a;
                        j1 = b;
                    }
                }
            }
            if (!stick)
                avbdProjectCoulomb(st.normalImpulse, roT.slidingFriction, j0, j1);
            const float d0 = j0 - st.tangentImpulse0;
            const float d1 = j1 - st.tangentImpulse1;
            if (trackDirty)
            {
                const float stepSq = roT.tangentStep * roT.tangentStep;
                if ((d0 * d0 + d1 * d1) > 1.0e-10f * stepSq * max(1.0f, vt0 * vt0 + vt1 * vt1))
                    dirtyFlag = true;
            }
            if (abs(d0) >= 1.0e-12f)
                change.y = d0;
            if (abs(d1) >= 1.0e-12f)
                change.z = d1;
            st.tangentImpulse0 = j0;
            st.tangentImpulse1 = j1;
        }
    }

    if (avbdVec3IsZero(change))
        return;

    const PxgVec3 impulse = roCore.n * change.x + roT.t0 * change.y + t1 * change.z;
    if (dynA)
    {
        const PxgVec3 dv = avbdMaskLinear3Bit(impulse * roCore.invMassA, (flags >> AVBD_VEL_LOCK_LIN_A_SHIFT) & 7u);
        const PxgVec3 dw = roAng.spin0A * change.x + roT.spin1A * change.y + roT.spin2A * change.z;
        pxgArenaStVec3(velocities + b0 * 24u, vLinA + dv);
        pxgArenaStVec3(velocities + b0 * 24u + 12u, vAngA + dw);
        if (velEpoch != 0u && mode != 0u)
            pxgArenaSetU(velEpoch + b0 * 4u, sweepTag);
    }
    if (dynB)
    {
        const PxgVec3 dv = avbdMaskLinear3Bit(impulse * roCore.invMassB, (flags >> AVBD_VEL_LOCK_LIN_B_SHIFT) & 7u);
        const PxgVec3 dw = roAng.spin0B * change.x + roT.spin1B * change.y + roT.spin2B * change.z;
        pxgArenaStVec3(velocities + b1 * 24u, vLinB - dv);
        pxgArenaStVec3(velocities + b1 * 24u + 12u, vAngB - dw);
        if (velEpoch != 0u && mode != 0u)
            pxgArenaSetU(velEpoch + b1 * 4u, sweepTag);
    }
}

void avbdVisitVelIsoSphereWgsl(
    uint velocities,
    AvbdVelCoreVal roCore,
    AvbdVelIsoTangentVal roIso,
    inout AvbdVelStateVal st,
    inout AvbdMaterialResidual res,
    inout bool dirtyFlag,
    uint velEpoch,
    uint sweepTag,
    uint mode,
    bool trackDirty)
{
    const uint flags = roCore.flags;
    const bool solveN = (flags & AVBD_VEL_SOLVE_NORMAL) != 0u;
    const bool solveT = (flags & AVBD_VEL_SOLVE_TANGENT) != 0u;
    if (!solveN && !solveT)
        return;

    const uint b0 = roCore.bodyA;
    const uint b1 = roCore.bodyB;
    const bool dynA = (flags & AVBD_VEL_DYN_A) != 0u;
    const bool dynB = (flags & AVBD_VEL_DYN_B) != 0u;
    PxgVec3 vLinA = (b0 != AVBD_EMBED_MAX_U32 && b0 != 0u) ? pxgArenaLdVec3(velocities + b0 * 24u) : pxgVec3Zero();
    PxgVec3 vAngA = (b0 != AVBD_EMBED_MAX_U32 && b0 != 0u) ? pxgArenaLdVec3(velocities + b0 * 24u + 12u) : pxgVec3Zero();
    PxgVec3 vLinB = (b1 != AVBD_EMBED_MAX_U32 && b1 != 0u) ? pxgArenaLdVec3(velocities + b1 * 24u) : pxgVec3Zero();
    PxgVec3 vAngB = (b1 != AVBD_EMBED_MAX_U32 && b1 != 0u) ? pxgArenaLdVec3(velocities + b1 * 24u + 12u) : pxgVec3Zero();

    const PxgVec3 t1 = pxgCross(roCore.n, roIso.t0);
    PxgVec3 change = pxgVec3Zero();

    if (mode == 0u)
    {
        change.x = st.normalImpulse;
        change.y = st.tangentImpulse0;
        change.z = st.tangentImpulse1;
    }
    else
    {
        const PxgVec3 linRel = vLinA - vLinB;
        float vt0 = pxgDot(linRel, roIso.t0) + roIso.armA * pxgDot(vAngA, t1) - roIso.armB * pxgDot(vAngB, t1);
        float vt1 = pxgDot(linRel, t1) - roIso.armA * pxgDot(vAngA, roIso.t0) + roIso.armB * pxgDot(vAngB, roIso.t0);

        if (mode == 2u)
        {
            if (solveN)
            {
                const float gap = pxgDot(linRel, roCore.n) - roCore.normalTarget;
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                avbdMaterialResidualInclude(res, e, max(abs(gap), abs(roCore.normalTarget)));
            }
            if (solveT)
            {
                float j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
                float j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
                avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
                const float d0 = j0 - st.tangentImpulse0;
                const float d1 = j1 - st.tangentImpulse1;
                avbdMaterialResidualInclude(res, sqrt(d0 * d0 + d1 * d1) * roIso.invTangentStep, sqrt(vt0 * vt0 + vt1 * vt1));
            }
            return;
        }

        if (solveN)
        {
            const float gap = pxgDot(linRel, roCore.n) - roCore.normalTarget;
            if (trackDirty)
            {
                const float e = avbdComputeNormalKktError(st.normalImpulse, roCore.maxNormalImpulse, gap);
                const float s = max(abs(gap), abs(roCore.normalTarget));
                if (e > 1.0e-5f * max(1.0f, s))
                    dirtyFlag = true;
            }
            const float oldN = st.normalImpulse;
            const float newN = clamp(oldN - gap * roCore.normalEffectiveMass, 0.0f, roCore.maxNormalImpulse);
            st.normalImpulse = newN;
            const float dN = newN - oldN;
            if (abs(dN) >= 1.0e-12f)
            {
                change.x = dN;
                vt0 += roIso.normalRespT0 * dN;
                vt1 += roIso.normalRespT1 * dN;
            }
        }
        if (solveT)
        {
            float j0 = st.tangentImpulse0 - roIso.tangentStep * vt0;
            float j1 = st.tangentImpulse1 - roIso.tangentStep * vt1;
            avbdProjectCoulomb(st.normalImpulse, roIso.friction, j0, j1);
            const float d0 = j0 - st.tangentImpulse0;
            const float d1 = j1 - st.tangentImpulse1;
            if (trackDirty)
            {
                const float r = roIso.invTangentStep;
                if ((d0 * d0 + d1 * d1) * (r * r) > 1.0e-10f * max(1.0f, vt0 * vt0 + vt1 * vt1))
                    dirtyFlag = true;
            }
            if (abs(d0) >= 1.0e-12f)
                change.y = d0;
            if (abs(d1) >= 1.0e-12f)
                change.z = d1;
            st.tangentImpulse0 = j0;
            st.tangentImpulse1 = j1;
        }
    }

    if (avbdVec3IsZero(change))
        return;

    const PxgVec3 impulse = roCore.n * change.x + roIso.t0 * change.y + t1 * change.z;
    const PxgVec3 unitTorque = t1 * change.y - roIso.t0 * change.z;
    if (dynA)
    {
        pxgArenaStVec3(velocities + b0 * 24u, vLinA + impulse * roCore.invMassA);
        pxgArenaStVec3(velocities + b0 * 24u + 12u, vAngA + unitTorque * roIso.armInvIA);
        if (velEpoch != 0u && mode != 0u)
            pxgArenaSetU(velEpoch + b0 * 4u, sweepTag);
    }
    if (dynB)
    {
        pxgArenaStVec3(velocities + b1 * 24u, vLinB - impulse * roCore.invMassB);
        pxgArenaStVec3(velocities + b1 * 24u + 12u, vAngB - unitTorque * roIso.armInvIB);
        if (velEpoch != 0u && mode != 0u)
            pxgArenaSetU(velEpoch + b1 * 4u, sweepTag);
    }
}

void avbdVelVisitPackedRowWgsl(
    AvbdFullIterWgsl iter,
    uint mode,
    uint r,
    bool trackDirty,
    inout bool dirtyFlag,
    uint sweepTag,
    bool useEpochSkip)
{
    const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
    if (mode != 0u && useEpochSkip)
    {
        const uint flags = roCore.flags;
        const bool dA = (flags & AVBD_VEL_DYN_A) != 0u;
        const bool dB = (flags & AVBD_VEL_DYN_B) != 0u;
        if ((!dA || pxgArenaU(iter.velBodyEpoch + roCore.bodyA * 4u) + 1u < sweepTag) &&
            (!dB || pxgArenaU(iter.velBodyEpoch + roCore.bodyB * 4u) + 1u < sweepTag))
            return;
    }
    AvbdMaterialResidual unused = avbdMaterialResidualInit();
    AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
    const bool isIso = (roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u;
    if (mode == 0u)
    {
        if (isIso)
            avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                st, unused, dirtyFlag, 0u, 0u, 0u, false);
        else
            avbdVisitVelFullWgsl(iter.velocities, roCore,
                avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                st, unused, dirtyFlag, 0u, 0u, 0u, false);
    }
    else if (mode == 1u)
    {
        avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
            st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, false, trackDirty);
        avbdStVelStateWgsl(iter.velPackedStateRW + r * 16u, st);
    }
    else
    {
        if (isIso)
            avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, 1u, trackDirty);
        else
            avbdVisitVelFullWgsl(iter.velocities, roCore,
                avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                st, unused, dirtyFlag, iter.velBodyEpoch, sweepTag, 1u, trackDirty);
        avbdStVelStateWgsl(iter.velPackedStateRW + r * 16u, st);
    }
}

uint avbdResolveContactBodyWgsl(AvbdFullIterWgsl iter, PxgNodeIndexWgsl nIdx, uint rawIdx, uint remapIdx)
{
    if (nIdx.lo == PXG_INVALID_NODE)
        return AVBD_EMBED_MAX_U32;
    if ((nIdx.hi & 1u) != 0u)
    {
        if (remapIdx >= iter.totalArticulationCapacity)
            return AVBD_EMBED_MAX_U32;
        const uint base = pxgArenaU(iter.artiLinkBase + remapIdx * 4u);
        if (base == AVBD_EMBED_MAX_U32)
            return AVBD_EMBED_MAX_U32;
        const uint b = base + (nIdx.hi >> 1u);
        return (b < iter.totalBodies) ? b : AVBD_EMBED_MAX_U32;
    }
    return (rawIdx == 0u || rawIdx >= iter.numRigidBodies) ? AVBD_EMBED_MAX_U32 : rawIdx;
}

// ===========================================================================
// WGSL Kernel 1: avbdGpuClearDestroyedWarmLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuClearDestroyedWarmLaunch(
    uint warmCountPrev,
    uint destroyedEdgeIndices,
    uint nbDestroyedEdges,
    uint capacity,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x * 256u + gtid.x;
    if (idx < nbDestroyedEdges)
    {
        const uint edgeIndex = pxgArenaU(destroyedEdgeIndices + idx * 4u);
        if (edgeIndex < capacity)
            pxgArenaSetU(warmCountPrev + edgeIndex * 4u, 0u);
    }
}

// ===========================================================================
// WGSL Kernel 2: avbdGpuPreIntegrationAllLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPreIntegrationAllLaunch(
    uint descPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint solverBodyDataPool = pxgArenaU(descPtr + 0u);
    const uint solverBodySleepDataPool = pxgArenaU(descPtr + 8u);
    const uint solverTxIDataPool = pxgArenaU(descPtr + 16u);
    const uint bodySimPool = pxgArenaU(descPtr + 24u);
    const uint islandNodeIndices = pxgArenaU(descPtr + 32u);
    const uint gTransforms = pxgArenaU(descPtr + 40u);
    const uint gOutVelocityPool = pxgArenaU(descPtr + 48u);
    const uint solverBodyIndices = pxgArenaU(descPtr + 56u);
    const uint livePoses = pxgArenaU(descPtr + 64u);
    const uint bodiesPrimal = pxgArenaU(descPtr + 72u);
    const uint bodiesCold = pxgArenaU(descPtr + 80u);
    const uint bodyRowCounts = pxgArenaU(descPtr + 88u);
    const uint counters = pxgArenaU(descPtr + 96u);
    const uint colorCounts = pxgArenaU(descPtr + 104u);
    const uint colorRoundCounts = pxgArenaU(descPtr + 112u);
    const uint velBodyHasStatic = pxgArenaU(descPtr + 120u);
    const uint edgeWarmCountCurr = pxgArenaU(descPtr + 128u);
    const uint edgeWarmClaimed = pxgArenaU(descPtr + 136u);
    const uint offset = pxgArenaU(descPtr + 144u);
    const uint nbSolverBodies = pxgArenaU(descPtr + 148u);
    const uint warmEdges = pxgArenaU(descPtr + 152u);
    const float dt = pxgArenaF(descPtr + 156u);
    const PxgVec3 gravity = pxgArenaLdVec3(descPtr + 160u);

    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = pxgGridDimX() * 256u;

    if (tid == 0u)
    {
        for (uint c = 0u; c < 16u; ++c)
            pxgArenaSetU(counters + c * 4u, 0u);
    }
    if (tid < AVBD_GPU_MAX_COLORS)
        pxgArenaSetU(colorCounts + tid * 4u, 0u);
    if (tid < AVBD_GPU_MAX_COLOR_ROUNDS)
        pxgArenaSetU(colorRoundCounts + tid * 4u, 0u);

    for (uint e = tid; e < warmEdges; e += stride)
    {
        pxgArenaSetU(edgeWarmCountCurr + e * 4u, 0u);
        pxgArenaSetU(edgeWarmClaimed + e * 4u, 0u);
    }

    if (tid >= nbSolverBodies)
        return;

    pxgArenaSetU(bodyRowCounts + tid * 4u, 0u);
    pxgArenaSetU(velBodyHasStatic + tid * 4u, 0u);

    const uint lpAddr = livePoses + tid * 32u;
    const uint bpAddr = bodiesPrimal + tid * 64u;
    const uint bcAddr = bodiesCold + tid * 112u;
    const uint txAddr = solverTxIDataPool + tid * 64u;

    if (tid < offset)
    {
        const PxgNodeIndexWgsl nodeIdx = pxgArenaLdNodeIndexWgsl(islandNodeIndices + tid * 8u);
        const uint bdAddr = solverBodyDataPool + tid * 96u;
        const float4 bdAng = pxgArenaLdFloat4(bdAddr + 0u);
        const float4 bdLin = pxgArenaLdFloat4(bdAddr + 16u);
        const float4 bdQ = pxgArenaLdFloat4(bdAddr + 32u);
        const float4 bdP = pxgArenaLdFloat4(bdAddr + 48u);
        const float bdMaxImp = pxgArenaF(bdAddr + 76u);

        pxgArenaSetF(solverBodySleepDataPool + tid * 8u, 0.0f);
        pxgArenaSetU(solverBodySleepDataPool + tid * 8u + 4u, 0u);
        if (nodeIdx.lo != PXG_INVALID_NODE)
            pxgArenaSetU(solverBodyIndices + nodeIdx.lo * 4u, tid);
        pxgArenaStFloat4(gTransforms + tid * 32u, bdQ);
        pxgArenaStFloat4(gTransforms + tid * 32u + 16u, bdP);
        pxgArenaStFloat4(gOutVelocityPool + tid * 16u, bdLin);
        pxgArenaStFloat4(gOutVelocityPool + (tid + nbSolverBodies) * 16u, bdAng);

        // Zero txIData (deltaBody2World = Identity, sqrtInvInertia = 0)
        pxgArenaStQuat(txAddr + 0u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
        for (uint w = 4u; w < 16u; ++w)
            pxgArenaSetF(txAddr + w * 4u, 0.0f);

        const PxgVec3 startP = pxgVec3(bdP.x, bdP.y, bdP.z);
        const PxgQuat startQ = pxgQuat(bdQ.x, bdQ.y, bdQ.z, bdQ.w);
        const PxgVec3 linVel = pxgVec3(bdLin.x, bdLin.y, bdLin.z);
        const PxgVec3 angVel = pxgVec3(bdAng.x, bdAng.y, bdAng.z);

        AvbdBodyPrimalWgsl bp;
        bp.target = pxgVec3Zero();
        bp.massInvH2 = 0.0f;
        bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;

        for (uint w = 0u; w < 28u; ++w)
            pxgArenaSetU(bcAddr + w * 4u, 0u);
        pxgArenaSetF(bcAddr + 76u, 1.0f);
        pxgArenaSetF(bcAddr + 80u, 1.0f);
        pxgArenaSetF(bcAddr + 84u, PXG_MAX_F32);
        pxgArenaSetF(bcAddr + 88u, PXG_MAX_F32);
        pxgArenaSetF(bcAddr + 108u, -PXG_MAX_F32);

        if (tid == 0u)
        {
            pxgArenaStQuat(bcAddr + 0u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
            pxgArenaStVec3(bcAddr + 16u, pxgVec3Zero());
            pxgArenaSetF(bcAddr + 56u, PXG_MAX_F32);
            pxgArenaSetU(bcAddr + 92u, PXG_INVALID_NODE);
            pxgArenaStVec3(lpAddr + 0u, pxgVec3Zero());
            pxgArenaSetU(lpAddr + 12u, 0u);
            pxgArenaStQuat(lpAddr + 16u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
        }
        else
        {
            const PxgVec3 pHat = startP + linVel * dt;
            const float wMag = sqrt(pxgDot(angVel, angVel));
            const float angle = wMag * dt;
            PxgQuat qHat = (angle > 0.0f) ? (avbdQuatFromAxisAngle(angle, angVel * (1.0f / wMag)) * startQ) : startQ;
            qHat = avbdQuatNormalized(qHat);
            pxgArenaStQuat(bcAddr + 0u, startQ);
            pxgArenaStVec3(bcAddr + 16u, startP);
            pxgArenaStVec3(bcAddr + 28u, linVel);
            pxgArenaStVec3(bcAddr + 44u, angVel);
            pxgArenaSetF(bcAddr + 56u, bdMaxImp);
            pxgArenaSetU(bcAddr + 92u, nodeIdx.lo);
            pxgArenaStVec3(lpAddr + 0u, pHat);
            pxgArenaSetU(lpAddr + 12u, 0u);
            pxgArenaStQuat(lpAddr + 16u, qHat);
            bp.target = pHat;
            bp.rotationTarget = qHat;
        }
        avbdStBodyPrimalWgsl(bpAddr, bp);
        return;
    }

    const uint nodeIndex = pxgArenaU(islandNodeIndices + tid * 8u);
    pxgArenaSetU(solverBodyIndices + nodeIndex * 4u, tid);

    const uint bsAddr = bodySimPool + nodeIndex * 224u;
    const float4 linVelInvMass = pxgArenaLdFloat4(bsAddr + 0u);
    const float4 angVelPenBias = pxgArenaLdFloat4(bsAddr + 16u);
    const float4 maxSqDamp = pxgArenaLdFloat4(bsAddr + 32u);
    const float4 invInertiaThresh = pxgArenaLdFloat4(bsAddr + 48u);
    const float4 sleepAngScale = pxgArenaLdFloat4(bsAddr + 80u);
    const float4 b2wQ = pxgArenaLdFloat4(bsAddr + 112u);
    const float4 b2wP = pxgArenaLdFloat4(bsAddr + 128u);
    const float maxImp = pxgArenaF(bsAddr + 160u + 12u);
    const uint bsIntFlags = pxgArenaU(bsAddr + 180u);
    const uint lockFlags = pxgArenaLdU16(bsAddr + 184u);
    const uint disableGravity = pxgArenaLdU16(bsAddr + 186u);
    const float offsetSlop = pxgArenaF(bsAddr + 188u);
    const float4 extLin = pxgArenaLdFloat4(bsAddr + 192u);
    const float4 extAng = pxgArenaLdFloat4(bsAddr + 208u);

    const PxgVec3 linVel = avbdMaskLockedLinear(
        pxgVec3(linVelInvMass.x + extLin.x * dt, linVelInvMass.y + extLin.y * dt, linVelInvMass.z + extLin.z * dt),
        lockFlags);
    const PxgVec3 angVel = avbdMaskLockedAngular(
        pxgVec3(angVelPenBias.x + extAng.x * dt, angVelPenBias.y + extAng.y * dt, angVelPenBias.z + extAng.z * dt),
        lockFlags);

    const PxgVec3 startP = pxgVec3(b2wP.x, b2wP.y, b2wP.z);
    const PxgQuat startQ = pxgQuat(b2wQ.x, b2wQ.y, b2wQ.z, b2wQ.w);
    const float invMass = linVelInvMass.w;
    const PxgVec3 invInertia = pxgVec3(invInertiaThresh.x, invInertiaThresh.y, invInertiaThresh.z);
    const PxgVec3 grav = (disableGravity != 0u) ? pxgVec3Zero() : avbdMaskLockedLinear(gravity, lockFlags);

    const bool gyroscopic = ((bsIntFlags & AVBD_RB_eENABLE_GYROSCOPIC_GPU) != 0u) &&
        ((lockFlags & (8u | 16u | 32u)) == 0u);
    const AvbdRigidPredOut pred = avbdRigidPredict(
        startP, startQ, linVel, angVel, invInertia, invMass, sleepAngScale.w, grav, dt,
        maxSqDamp.x, maxSqDamp.y, gyroscopic);
    const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

    pxgArenaStVec3(lpAddr + 0u, pred.target);
    pxgArenaSetU(lpAddr + 12u, isDyn);
    pxgArenaStQuat(lpAddr + 16u, pred.rotationTarget);

    AvbdBodyPrimalWgsl bp;
    bp.target = pred.target;
    bp.massInvH2 = pred.massInvH2;
    bp.rotationTarget = pred.rotationTarget;
    bp.i00 = pred.inertiaWorldInvH2.column0.x;
    bp.i11 = pred.inertiaWorldInvH2.column1.y;
    bp.i22 = pred.inertiaWorldInvH2.column2.z;
    bp.lockFlags = lockFlags;
    bp.i01 = pred.inertiaWorldInvH2.column0.y;
    bp.i02 = pred.inertiaWorldInvH2.column0.z;
    bp.i12 = pred.inertiaWorldInvH2.column1.z;
    avbdStBodyPrimalWgsl(bpAddr, bp);

    pxgArenaStQuat(bcAddr + 0u, startQ);
    pxgArenaStVec3(bcAddr + 16u, startP);
    pxgArenaStVec3(bcAddr + 28u, pred.velocity);
    pxgArenaSetF(bcAddr + 40u, invMass);
    pxgArenaStVec3(bcAddr + 44u, pred.angularVelocity);
    pxgArenaSetF(bcAddr + 56u, maxImp);
    pxgArenaStVec3(bcAddr + 60u, invInertia);
    pxgArenaSetU(bcAddr + 72u, lockFlags);
    pxgArenaSetF(bcAddr + 76u, 1.0f / (1.0f + max(0.0f, maxSqDamp.z) * dt));
    pxgArenaSetF(bcAddr + 80u, 1.0f / (1.0f + max(0.0f, maxSqDamp.w) * dt));
    pxgArenaSetF(bcAddr + 84u, maxSqDamp.x);
    pxgArenaSetF(bcAddr + 88u, maxSqDamp.y);
    pxgArenaSetU(bcAddr + 92u, nodeIndex);
    pxgArenaSetU(bcAddr + 96u, isDyn);
    pxgArenaSetU(bcAddr + 100u, 0u);
    pxgArenaSetU(bcAddr + 104u, 0u);
    pxgArenaSetF(bcAddr + 108u, angVelPenBias.w);

    const uint bdAddr = solverBodyDataPool + tid * 96u;
    pxgArenaStFloat4(bdAddr + 0u, float4(angVel.x, angVel.y, angVel.z, angVelPenBias.w));
    pxgArenaStFloat4(bdAddr + 16u, float4(linVel.x, linVel.y, linVel.z, invMass));
    pxgArenaStFloat4(bdAddr + 32u, b2wQ);
    pxgArenaStFloat4(bdAddr + 48u, b2wP);
    pxgArenaSetU(bdAddr + 64u, nodeIndex);
    pxgArenaSetU(bdAddr + 68u, 0u);
    pxgArenaSetF(bdAddr + 72u, invInertiaThresh.w);
    pxgArenaSetF(bdAddr + 76u, maxImp);
    uint bdFlags = 0u;
    if ((bsIntFlags & AVBD_RB_eSPECULATIVE_CCD_GPU) != 0u)
        bdFlags |= PXG_RB_eENABLE_SPECULATIVE_CCD;
    pxgArenaSetU(bdAddr + 80u, bdFlags);
    pxgArenaSetF(bdAddr + 84u, offsetSlop);

    pxgArenaStQuat(txAddr + 0u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
    for (uint w = 4u; w < 16u; ++w)
        pxgArenaSetF(txAddr + w * 4u, 0.0f);

    pxgArenaStFloat4(gTransforms + tid * 32u, b2wQ);
    pxgArenaStFloat4(gTransforms + tid * 32u + 16u, b2wP);
    pxgArenaStFloat4(gOutVelocityPool + tid * 16u, linVelInvMass);
    pxgArenaStFloat4(gOutVelocityPool + (tid + nbSolverBodies) * 16u, angVelPenBias);
}

// ===========================================================================
// WGSL Kernel 3: avbdGpuBuildContactsLaunch (128 = 4 warps/block)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuBuildContactsLaunch(
    uint prePrepDesc,
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;

    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(prePrepDesc);
    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const uint forceBuffer = pxgArenaU(solverCoreDesc + 176u);

    const uint totalDynamicBatches = prep.numContactBatches;
    const uint totalRigidBatches = totalDynamicBatches + prep.numStaticContactBatches;
    const uint totalArtiBatches = prep.numArtiContactBatches + prep.numArtiStaticContactBatches + prep.numArtiSelfContactBatches;
    const uint totalBatches = totalRigidBatches + totalArtiBatches;

    const uint warpIndex = (gid.x * 128u + gtid.x) >> 5u;
    const uint lane = gtid.x & 31u;
    if (warpIndex >= totalBatches)
        return;

    const uint patchMetaSlot = warpIndex * 32u + lane;
    if (patchMetaSlot >= iter.maxPatchMeta)
        return;

    const bool isArtiBatch = (warpIndex >= totalRigidBatches);
    const uint batchIdx = isArtiBatch
        ? (pxgArenaU(prep.artiContactConstraintBatchIndices + (warpIndex - totalRigidBatches) * 4u) + prep.numBatches)
        : pxgArenaU(prep.contactConstraintBatchIndices + warpIndex * 4u);
    const uint batchAddr = iter.blockConstraintBatch + batchIdx * 1536u;
    const PxgBlockConstraintBatchWgsl b = pxgArenaLdBlockConstraintBatchWgsl(batchAddr);
    const uint pmAddr = iter.patchMeta + patchMetaSlot * 40u;

    if (lane >= pxgArenaLdU16(b.mDescStride))
    {
        for (uint w = 0u; w < 10u; ++w)
            pxgArenaSetU(pmAddr + w * 4u, 0u);
        pxgArenaSetU(pmAddr + 24u, AVBD_EMBED_MAX_U32);
        return;
    }

    const uint cBatchIdx = pxgArenaU(b.mConstraintBatchIndex);
    const uint contactDataAddr = prep.blockContactCurrentPrepPool + cBatchIdx * 1664u;
    const uint wuAddr = prep.blockWorkUnit + cBatchIdx * 1024u;
    const uint blockPointsBase = prep.blockContactPoints + pxgArenaU(b.blockContactIndex) * 1024u;

    const PxgNodeIndexWgsl igNodeA = pxgArenaLdNodeIndexWgsl(b.bodyANodeIndex + lane * 8u);
    const PxgNodeIndexWgsl igNodeB = pxgArenaLdNodeIndexWgsl(b.bodyBNodeIndex + lane * 8u);
    const uint bodyA = avbdResolveContactBodyWgsl(iter, igNodeA,
        pxgArenaU(b.bodyAIndex + lane * 4u), pxgArenaU(b.remappedBodyAIndex + lane * 4u));
    const uint bodyB = avbdResolveContactBodyWgsl(iter, igNodeB,
        pxgArenaU(b.bodyBIndex + lane * 4u), pxgArenaU(b.remappedBodyBIndex + lane * 4u));
    const uint nodeA = ((igNodeA.hi & 1u) != 0u)
        ? ((igNodeA.lo & 0x00FFFFFFu) | (((igNodeA.hi >> 1u) + 1u) << 24u))
        : igNodeA.lo;
    const uint nodeB = ((igNodeB.hi & 1u) != 0u)
        ? ((igNodeB.lo & 0x00FFFFFFu) | (((igNodeB.hi >> 1u) + 1u) << 24u))
        : igNodeB.lo;

    const bool dynA = (bodyA != AVBD_EMBED_MAX_U32 && pxgArenaU(iter.livePoses + bodyA * 32u + 12u) != 0u);
    const bool dynB = (bodyB != AVBD_EMBED_MAX_U32 && pxgArenaU(iter.livePoses + bodyB * 32u + 12u) != 0u);
    const uint isDynamicPair = (dynA && dynB) ? 1u : 0u;

    const uint matAddr = contactDataAddr + 1024u + lane * 16u;
    const float restDist = pxgArenaF(matAddr + 0u);
    const float staticFric = pxgArenaF(matAddr + 4u);
    const float dynamicFric = pxgArenaF(matAddr + 8u);
    const uint matPacked = pxgArenaU(matAddr + 12u);
    const uint nbPoints = matPacked & 0xFFu;
    const uint solverFlags = (matPacked >> 8u) & 0xFFu;

    const float4 nRest = pxgArenaLdFloat4(contactDataAddr + 512u + lane * 16u);
    PxgVec3 normal = pxgVec3(nRest.x, nRest.y, nRest.z);
    const float normalLenSq = pxgDot(normal, normal);

    const uint wbBase = pxgArenaU(wuAddr + 0u + lane * 4u);
    const uint edgeIndex = pxgArenaU(wuAddr + 256u + lane * 4u);
    const bool hasForceThreshold = ((solverFlags & PXG_SC_eHAS_FORCE_THRESHOLDS) != 0u) &&
        (bodyA == AVBD_EMBED_MAX_U32 || bodyA < iter.numRigidBodies) &&
        (bodyB == AVBD_EMBED_MAX_U32 || bodyB < iter.numRigidBodies);

    const uint2 shapeInter = pxgArenaLdUint2(b.shapeInteraction + lane * 8u);

    pxgArenaSetU(pmAddr + 0u, 0u);
    pxgArenaSetU(pmAddr + 4u, 0u);
    pxgArenaSetU(pmAddr + 8u, isDynamicPair);
    pxgArenaSetU(pmAddr + 12u, hasForceThreshold ? 1u : 0u);
    pxgArenaSetU(pmAddr + 16u, (bodyA == AVBD_EMBED_MAX_U32) ? 0u : bodyA);
    pxgArenaSetU(pmAddr + 20u, (bodyB == AVBD_EMBED_MAX_U32) ? 0u : bodyB);
    pxgArenaSetU(pmAddr + 24u, AVBD_EMBED_MAX_U32);
    pxgArenaSetU(pmAddr + 28u, 0u);
    pxgArenaSetU(pmAddr + 32u, shapeInter.x);
    pxgArenaSetU(pmAddr + 36u, shapeInter.y);

    if (nbPoints == 0u || (!dynA && !dynB) || bodyA == bodyB || normalLenSq < 1.0e-16f)
    {
        if (wbBase != AVBD_EMBED_MAX_U32)
        {
            for (uint c = 0u; c < nbPoints; ++c)
            {
                if (wbBase + c < iter.maxForceBufferElems)
                    pxgArenaSetF(forceBuffer + (wbBase + c) * 4u, 0.0f);
            }
        }
        return;
    }

    uint partitionId = AVBD_EMBED_MAX_U32;
    if (isDynamicPair != 0u && !isArtiBatch && warpIndex < totalDynamicBatches && iter.nbTruePartitions > 0u)
    {
        uint lo = 0u;
        uint hi = iter.nbTruePartitions;
        while (lo + 1u < hi)
        {
            const uint mid = (lo + hi) >> 1u;
            if (warpIndex >= pxgArenaU(iter.partitionBatchOffsets + mid * 4u))
                lo = mid;
            else
                hi = mid;
        }
        partitionId = lo;
    }
    pxgArenaSetU(pmAddr + 24u, partitionId);

    normal = normal * rsqrt(normalLenSq);
    PxgVec3 t0, t1;
    avbdOrthonormalBasis(normal, t0, t1);

    const bool noFriction = (solverFlags & PXG_SC_eDISABLE_FRICTION) != 0u;
    const float mu = noFriction ? 0.0f : max(staticFric, dynamicFric);
    const float slidingMu = noFriction ? 0.0f : min(mu, dynamicFric);
    const float rest = clamp(nRest.w, 0.0f, 1.0f);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;

    PxgTransform poseA = avbdTransformIdentity();
    if (bodyA != AVBD_EMBED_MAX_U32)
    {
        poseA.q = pxgArenaLdQuat(iter.bodiesCold + bodyA * 112u + 0u);
        poseA.p = pxgArenaLdVec3(iter.bodiesCold + bodyA * 112u + 16u);
    }
    PxgTransform poseB = avbdTransformIdentity();
    if (bodyB != AVBD_EMBED_MAX_U32)
    {
        poseB.q = pxgArenaLdQuat(iter.bodiesCold + bodyB * 112u + 0u);
        poseB.p = pxgArenaLdVec3(iter.bodiesCold + bodyB * 112u + 16u);
    }

    uint sphereMask = 0u;
    PxgVec3 sphereCenterLocal[2];
    sphereCenterLocal[0] = pxgVec3Zero();
    sphereCenterLocal[1] = pxgVec3Zero();
    if (iter.cmInputs != 0u && iter.gpuShapes != 0u && iter.gpuShapeNodes != 0u && iter.gpuTransformCache != 0u)
    {
        const PxgConstraintBatchHeaderWgsl bh = pxgArenaLdConstraintBatchHeaderWgsl(pre.mBatchHeaders + batchIdx * 16u);
        if (bh.constraintType == PXG_CONSTRAINT_TYPE_CONTACT ||
            bh.constraintType == PXG_CONSTRAINT_TYPE_ARTICULATION_CONTACT)
        {
            const uint uniqueIndex = (bh.constraintType == PXG_CONSTRAINT_TYPE_CONTACT)
                ? pxgArenaU(pre.mContactUniqueIndices + (bh.mStartPartitionIndex + lane) * 4u)
                : pxgArenaU(pre.mArtiContactUniqueIndices + (bh.mStartPartitionIndex + lane) * 4u);
            const uint npIndex = pxgArenaU(pre.mNpOutputIndices + uniqueIndex * 4u);
            const uint tIndex = npIndex & ((1u << PXG_MAX_BUCKET_BITS) - 1u);
            if (tIndex != AVBD_BUCKET_eFALLBACK && tIndex < AVBD_BUCKET_eCOUNT)
            {
                const uint cmOutputIndex = pxgArenaU(pre.mCmOutputOffsetsBase + tIndex * 4u) + (npIndex >> PXG_MAX_BUCKET_BITS);
                if (cmOutputIndex < iter.numGpuCmInputs)
                {
                    const uint cmAddr = iter.cmInputs + cmOutputIndex * 16u;
                    const uint shapeRefs[2] = { pxgArenaU(cmAddr + 0u), pxgArenaU(cmAddr + 4u) };
                    const uint tcRefs[2] = { pxgArenaU(cmAddr + 8u), pxgArenaU(cmAddr + 12u) };
                    const PxgNodeIndexWgsl sn0 = pxgArenaLdNodeIndexWgsl(iter.gpuShapeNodes + tcRefs[0] * 8u);
                    const PxgNodeIndexWgsl sn1 = pxgArenaLdNodeIndexWgsl(iter.gpuShapeNodes + tcRefs[1] * 8u);
                    const bool eq1A = (sn1.lo == igNodeA.lo && sn1.hi == igNodeA.hi);
                    const bool eq0A = (sn0.lo == igNodeA.lo && sn0.hi == igNodeA.hi);
                    const bool eq0B = (sn0.lo == igNodeB.lo && sn0.hi == igNodeB.hi);
                    const bool eq1B = (sn1.lo == igNodeB.lo && sn1.hi == igNodeB.hi);
                    const bool swapped =
                        (igNodeA.lo != PXG_INVALID_NODE && eq1A && !eq0A) ||
                        (igNodeB.lo != PXG_INVALID_NODE && eq0B && !eq1B);
                    const uint bodies[2] = { bodyA, bodyB };
                    const PxgTransform poses[2] = { poseA, poseB };
                    for (uint side = 0u; side < 2u; ++side)
                    {
                        const uint src = swapped ? (1u - side) : side;
                        if (bodies[side] != AVBD_EMBED_MAX_U32 &&
                            pxgArenaU(iter.gpuShapes + shapeRefs[src] * 48u + 40u) == AVBD_GEOM_eSPHERE)
                        {
                            const PxgVec3 worldCenter = pxgArenaLdVec3(iter.gpuTransformCache + tcRefs[src] * 32u + 16u);
                            sphereCenterLocal[side] = pxgQuatRotateInv(poses[side].q, worldCenter - poses[side].p);
                            sphereMask |= (1u << side);
                        }
                    }
                }
            }
        }
    }

    const float capPair = min(
        (bodyA != AVBD_EMBED_MAX_U32) ? pxgArenaF(iter.bodiesCold + bodyA * 112u + 56u) : PXG_MAX_F32,
        (bodyB != AVBD_EMBED_MAX_U32) ? pxgArenaF(iter.bodiesCold + bodyB * 112u + 56u) : PXG_MAX_F32);

    const uint prevWarmCount = (edgeIndex < iter.maxEdgeWarm)
        ? min(pxgArenaU(iter.edgeWarmCountPrev + edgeIndex * 4u), AVBD_GPU_MAX_WARM_PER_EDGE)
        : 0u;
    const float corr = 0.025f * iter.lengthScale;
    const float corrSq = corr * corr;

    uint validMask = 0u;
    uint validCount = 0u;
    for (uint c = 0u; c < nbPoints && c < 32u; ++c)
    {
        const float4 tvMax = pxgArenaLdFloat4(blockPointsBase + c * 1024u + 512u + lane * 16u);
        const float maxImp = min(tvMax.w, capPair);
        const uint wbIdx = (wbBase != AVBD_EMBED_MAX_U32) ? (wbBase + c) : AVBD_EMBED_MAX_U32;
        if (maxImp <= 0.0f)
        {
            if (wbIdx != AVBD_EMBED_MAX_U32 && wbIdx < iter.maxForceBufferElems)
                pxgArenaSetF(forceBuffer + wbIdx * 4u, 0.0f);
            continue;
        }
        validMask |= (1u << c);
        ++validCount;
    }

    if (validCount == 0u)
        return;

    const uint baseRow = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_NUM_ROWS * 4u, validCount);
    if (baseRow + validCount > iter.maxRows)
    {
        pxgArenaAtomicOr(iter.counters + AVBD_CTR_OVERFLOW * 4u, 1u);
        if (iter.overflowReport != 0u)
            pxgArenaAtomicOr(iter.overflowReport, 1u);
        return;
    }

    if (isDynamicPair != 0u)
        pxgArenaSetU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u, 1u);

    pxgArenaSetU(pmAddr + 0u, baseRow);
    pxgArenaSetU(pmAddr + 4u, validCount);

    if (dynA)
        pxgArenaAtomicAddU(iter.bodyRowCounts + bodyA * 4u, validCount);
    if (dynB)
        pxgArenaAtomicAddU(iter.bodyRowCounts + bodyB * 4u, validCount);

    uint outLocal = 0u;
    for (uint c = 0u; c < nbPoints && c < 32u; ++c)
    {
        if ((validMask & (1u << c)) == 0u)
            continue;

        const float4 ptSep = pxgArenaLdFloat4(blockPointsBase + c * 1024u + 0u + lane * 16u);
        const float4 tvMax = pxgArenaLdFloat4(blockPointsBase + c * 1024u + 512u + lane * 16u);
        const PxgVec3 point = pxgVec3(ptSep.x, ptSep.y, ptSep.z);
        const float separation = ptSep.w;
        const float maxImp = min(tvMax.w, capPair);
        const float rawInitialC0 = separation - restDist;

        PxgVec3 rA = (bodyA != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseA.q, point - poseA.p) : point;
        PxgVec3 rB = (bodyB != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseB.q, point - poseB.p) : point;
        const PxgVec3 detRA = rA;
        const PxgVec3 detRB = rB;

        PxgVec3 dualForce = pxgVec3Zero();
        PxgVec3 dualPenalty = pxgVec3(AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MIN, AVBD_CONTACT_PENALTY_MIN);
        if (isDynamicPair == 0u)
            dualPenalty = dualPenalty * AVBD_GPU_PEN_SCALE_STATIC;

        bool persistentMatched = false;
        if (prevWarmCount > 0u)
        {
            uint bestSlot = AVBD_EMBED_MAX_U32;
            float bestScore = PXG_MAX_F32;
            const uint prevEntriesBase = iter.edgeWarmPrev + edgeIndex * AVBD_GPU_MAX_WARM_PER_EDGE * 96u;
            for (uint k = 0u; k < prevWarmCount; ++k)
            {
                const uint claimed = pxgArenaU(iter.edgeWarmClaimed + edgeIndex * 4u);
                if ((claimed & (1u << k)) != 0u)
                    continue;
                const uint oldAddr = prevEntriesBase + k * 96u;
                if (pxgArenaU(oldAddr + 12u) != nodeA || pxgArenaU(oldAddr + 28u) != nodeB)
                    continue;
                const uint p0 = pxgArenaU(oldAddr + 80u);
                const uint p1 = pxgArenaU(oldAddr + 84u);
                const PxgVec3 oldN = avbdWarmUnpackN(p0, p1);
                if (pxgDot(oldN, normal) < 0.9659258f)
                    continue;
                const PxgVec3 oldDetRA = pxgArenaLdVec3(oldAddr + 0u);
                const PxgVec3 oldDetRB = pxgArenaLdVec3(oldAddr + 16u);
                const PxgVec3 oldWorldA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, oldDetRA) : oldDetRA;
                const PxgVec3 oldWorldB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, oldDetRB) : oldDetRB;
                const PxgVec3 da = oldWorldA - point;
                const PxgVec3 db = oldWorldB - point;
                const float score = 0.5f * (pxgDot(da, da) + pxgDot(db, db));
                if (avbdIsFiniteF(score) && score <= corrSq && score < bestScore)
                {
                    bestScore = score;
                    bestSlot = k;
                }
            }
            if (bestSlot != AVBD_EMBED_MAX_U32)
            {
                const uint prevClaim = pxgArenaAtomicOr(iter.edgeWarmClaimed + edgeIndex * 4u, 1u << bestSlot);
                if ((prevClaim & (1u << bestSlot)) == 0u)
                {
                    const uint oldAddr = prevEntriesBase + bestSlot * 96u;
                    const uint p0 = pxgArenaU(oldAddr + 80u);
                    const uint p1 = pxgArenaU(oldAddr + 84u);
                    const uint p2 = pxgArenaU(oldAddr + 88u);
                    const PxgVec3 oldN = avbdWarmUnpackN(p0, p1);
                    const PxgVec3 oldT0 = avbdWarmUnpackT0(p1, p2);
                    const PxgVec3 oldT1 = pxgCross(oldN, oldT0);
                    const PxgVec3 oldRA = pxgArenaLdVec3(oldAddr + 32u);
                    const PxgVec3 oldRB = pxgArenaLdVec3(oldAddr + 48u);
                    const PxgVec3 oldForce = pxgVec3(pxgArenaF(oldAddr + 44u), pxgArenaF(oldAddr + 60u), pxgArenaF(oldAddr + 76u));
                    const PxgVec3 oldPen = pxgArenaLdVec3(oldAddr + 64u);
                    const uint oldStick = pxgArenaU(oldAddr + 92u);
                    if (oldStick != 0u && mu > 0.0f)
                    {
                        const PxgVec3 oldA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, oldRA) : oldRA;
                        const PxgVec3 oldB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, oldRB) : oldRB;
                        const PxgVec3 oldDelta = oldA - oldB;
                        const PxgVec3 tangentDrift = oldDelta - normal * pxgDot(oldDelta, normal);
                        if (pxgDot(oldN, normal) >= 0.999f && pxgDot(tangentDrift, tangentDrift) <= corrSq)
                        {
                            if (sphereMask != 0u)
                            {
                                const PxgVec3 halfSlip = tangentDrift * 0.5f;
                                rA = detRA + ((bodyA != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseA.q, halfSlip) : halfSlip);
                                rB = detRB - ((bodyB != AVBD_EMBED_MAX_U32) ? pxgQuatRotateInv(poseB.q, halfSlip) : halfSlip);
                            }
                            else
                            {
                                rA = oldRA;
                                rB = oldRB;
                            }
                        }
                    }
                    avbdRestoreContactDual(dualForce, dualPenalty, oldForce, oldPen, oldT0, oldT1, t0, t1, mu);
                    persistentMatched = true;
                }
            }
        }

        PxgVec3 normRA = detRA;
        PxgVec3 normRB = detRB;
        float normalOffset = rawInitialC0;
        float sphereRad0 = 0.0f;
        float sphereRad1 = 0.0f;
        if ((sphereMask & 1u) != 0u)
        {
            const float radial = pxgDot(normal, pxgQuatRotate(poseA.q, detRA - sphereCenterLocal[0]));
            normalOffset += radial;
            normRA = sphereCenterLocal[0];
            sphereRad0 = radial;
        }
        if ((sphereMask & 2u) != 0u)
        {
            const float radial = pxgDot(normal, pxgQuatRotate(poseB.q, detRB - sphereCenterLocal[1]));
            normalOffset -= radial;
            normRB = sphereCenterLocal[1];
            sphereRad1 = radial;
        }
        const bool sameArms = avbdVec3Eq(normRA, rA) && avbdVec3Eq(normRB, rB);
        const bool zeroNormalArms =
            (bodyA == AVBD_EMBED_MAX_U32 || bodyA == 0u || avbdVec3IsZero(normRA)) &&
            (bodyB == AVBD_EMBED_MAX_U32 || bodyB == 0u || avbdVec3IsZero(normRB));

        float conditionedC0 = rawInitialC0;
        if (!persistentMatched)
        {
            const float threshold = 0.05f * iter.lengthScale;
            const float maxDepth = 0.20f * iter.lengthScale;
            if (conditionedC0 < -threshold)
            {
                const float t = clamp((maxDepth + conditionedC0) / (maxDepth - threshold), 0.0f, 1.0f);
                conditionedC0 *= t;
            }
        }
        if (rest >= 0.0f && rawInitialC0 < 0.0f)
        {
            const float biasA = (bodyA != AVBD_EMBED_MAX_U32 && dynA) ? pxgArenaF(iter.bodiesCold + bodyA * 112u + 108u) : -PXG_MAX_F32;
            const float biasB = (bodyB != AVBD_EMBED_MAX_U32 && dynB) ? pxgArenaF(iter.bodiesCold + bodyB * 112u + 108u) : -PXG_MAX_F32;
            const float limit = max(biasA, biasB);
            if (limit > -1.0e15f)
                conditionedC0 = min(conditionedC0, (rawInitialC0 - limit * dt) / AVBD_ALPHA);
        }

        const PxgVec3 initialA = (bodyA != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseA, rA) : rA;
        const PxgVec3 initialB = (bodyB != AVBD_EMBED_MAX_U32) ? avbdTransformPoint(poseB, rB) : rB;
        const PxgVec3 initialDelta = initialA - initialB;

        const float c0Neg = min(conditionedC0, 0.0f);
        float normalBiasVal = normalOffset - AVBD_ALPHA * c0Neg;
        if (iter.useFeatherstoneCoupling != 0u && c0Neg < 0.0f)
        {
            const bool aArtic = (bodyA != AVBD_EMBED_MAX_U32 && bodyA >= iter.numRigidBodies &&
                (bodyA - iter.numRigidBodies) < iter.totalArtiLinks &&
                pxgArenaU(iter.artiProxies + (bodyA - iter.numRigidBodies) * 544u + 380u) != 0u);
            const bool bArtic = (bodyB != AVBD_EMBED_MAX_U32 && bodyB >= iter.numRigidBodies &&
                (bodyB - iter.numRigidBodies) < iter.totalArtiLinks &&
                pxgArenaU(iter.artiProxies + (bodyB - iter.numRigidBodies) * 544u + 380u) != 0u);
            const bool staticOther = (bodyA == AVBD_EMBED_MAX_U32 || bodyB == AVBD_EMBED_MAX_U32);
            const bool persistentLoad = persistentMatched &&
                ((aArtic && bodyB < iter.numRigidBodies && dynB) ||
                 (bArtic && bodyA < iter.numRigidBodies && dynA));
            if (persistentLoad || ((aArtic || bArtic) && staticOther))
            {
                float recover = min(-0.25f * c0Neg, 0.025f * max(iter.lengthScale, 1.0e-3f));
                if (persistentLoad)
                {
                    const float bias = pxgArenaF(iter.bodiesCold + (aArtic ? bodyB : bodyA) * 112u + 108u);
                    const float cap = (bias < 0.0f) ? (-bias * dt) : 0.0f;
                    if (avbdIsFiniteF(cap))
                        recover = min(recover, cap);
                }
                normalBiasVal = normalOffset - (c0Neg + recover);
            }
        }

        AvbdRowPrimalVal rowP;
        rowP.n = normal;
        rowP.normalBias = normalBiasVal;
        rowP.t0 = t0;
        rowP.tangentBias0 = -AVBD_ALPHA * pxgDot(initialDelta, t0);
        rowP.normalArmA = normRA;
        rowP.tangentBias1 = -AVBD_ALPHA * pxgDot(initialDelta, t1);
        rowP.normalArmB = normRB;
        rowP.friction = mu;
        rowP.bodyA = bodyA;
        rowP.bodyB = bodyB;
        rowP.flags = (sameArms ? AVBD_GPU_ROW_SAME_ARMS : 0u) |
            ((isDynamicPair != 0u) ? AVBD_GPU_ROW_DYNAMIC_PAIR : 0u) |
            (zeroNormalArms ? AVBD_GPU_ROW_ZERO_NORMAL_ARMS : 0u);
        rowP.minForce = (maxImp < 1.0e15f && dt > 0.0f) ? (-maxImp * invDt) : -PXG_MAX_F32;
        rowP.tangentArmA = rA;
        rowP.slidingFriction = slidingMu;
        rowP.tangentArmB = rB;

        AvbdDualVal dual;
        dual.force = dualForce;
        dual.stick = 0u;
        dual.penalty = dualPenalty;

        const float wN = avbdRowMobilityColdWgsl(iter.bodiesCold, iter.livePoses, rowP, normal, false);
        if (wN > 0.0f && dt > 0.0f)
            avbdApplyContactPenaltyFloor(dual.penalty.x, AVBD_CONTACT_CONDITIONING / (wN * dt * dt));
        if (dual.force.x < 0.0f)
            avbdConditionRowTangentsWgsl(iter.bodiesCold, iter.livePoses, rowP, t1, dt, dual);

        const uint rowIdx = baseRow + outLocal;
        ++outLocal;
        avbdStRowPrimalWgsl(iter.rowsPrimal + rowIdx * 128u, rowP);

        const uint rcAddr = iter.rowsCold + rowIdx * 80u;
        pxgArenaStVec3(rcAddr + 0u, detRA);
        pxgArenaStVec3(rcAddr + 12u, detRB);
        pxgArenaSetF(rcAddr + 24u, normalOffset);
        pxgArenaSetF(rcAddr + 28u, conditionedC0);
        pxgArenaSetF(rcAddr + 32u, rest);
        pxgArenaSetU(rcAddr + 36u, edgeIndex);
        pxgArenaSetU(rcAddr + 40u, (wbBase != AVBD_EMBED_MAX_U32 && (wbBase + c) < iter.maxForceBufferElems) ? (wbBase + c) : AVBD_EMBED_MAX_U32);
        pxgArenaSetU(rcAddr + 44u, persistentMatched ? 0u : 1u);
        pxgArenaSetU(rcAddr + 48u, nodeA);
        pxgArenaSetU(rcAddr + 52u, nodeB);
        pxgArenaSetU(rcAddr + 56u, partitionId);
        pxgArenaSetU(rcAddr + 60u, sphereMask);
        pxgArenaSetF(rcAddr + 64u, sphereRad0);
        pxgArenaSetF(rcAddr + 68u, sphereRad1);
        pxgArenaSetU(rcAddr + 72u, 0u);
        pxgArenaSetU(rcAddr + 76u, 0u);

        avbdStDualWgsl(iter.duals + rowIdx * 32u, dual);
    }
}

// ===========================================================================
// WGSL Kernel 4: avbdGpuGraphAndColorCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphAndColorCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;

    const uint n = pxgWgUniform(iter.totalBodies);
    const uint tid = gtid.x;
    const uint stride = 256u;
    const uint hasDynPairs = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u));

    for (uint e = tid; e < iter.nbTruePartitions; e += stride)
    {
        pxgArenaSetU(iter.velPartPatchCounts + e * 4u, 0u);
        pxgArenaSetU(iter.velPartRowCounts + e * 4u, 0u);
    }

    // Pass 1: Tile exclusive scan for bodyOffsets + contactBodies (gridDim.x == 1).
    uint carryR = 0u;
    uint carryC = 0u;
    for (uint tile = 0u; tile < n; tile += 256u)
    {
        const uint b = tile + tid;
        const bool isDyn = (b < n && pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint cnt = isDyn ? pxgArenaU(iter.bodyRowCounts + b * 4u) : 0u;
        const uint sCnt = (isDyn && iter.softCouplingCounts != 0u) ? pxgArenaU(iter.softCouplingCounts + b * 4u) : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountWgsl(iter.particleRigidWrenches, b) : 0u;
        const uint hasC = (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;

        gAvbdRigidShRow[tid] = cnt;
        gAvbdRigidShContact[tid] = hasC;
        pxgStorageGroupBarrier();

        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
            const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdRigidShRow[tid] += addR;
                gAvbdRigidShContact[tid] += addC;
            }
            pxgStorageGroupBarrier();
        }

        if (b < n)
        {
            const uint exclR = carryR + ((tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u);
            const uint exclC = carryC + ((tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u);
            pxgArenaSetU(iter.bodyOffsets + b * 4u, exclR);
            pxgArenaSetU(iter.bodyWriteCursors + b * 4u, exclR);
            if (hasC != 0u)
            {
                pxgArenaSetU(iter.contactBodies + exclC * 4u, b);
                pxgArenaSetU(iter.bodyColors + b * 4u, (hasDynPairs != 0u) ? AVBD_EMBED_MAX_U32 : 0u);
            }
            else
            {
                pxgArenaSetU(iter.bodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }

        carryR += gAvbdRigidShRow[255];
        carryC += gAvbdRigidShContact[255];
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        if (pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u) > iter.maxRows)
            pxgArenaSetU(iter.counters + AVBD_CTR_NUM_ROWS * 4u, iter.maxRows);
        pxgArenaSetU(iter.bodyOffsets + n * 4u, carryR);
        pxgArenaSetU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u, carryC);
    }
    pxgStorageGroupBarrier();

    const uint totalContactBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u));
    if (totalContactBodies == 0u)
        return;

    // Pass 2: Parallel CSR scatter over active rows.
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    for (uint r = tid; r < numRows; r += stride)
    {
        const uint bA = pxgArenaU(iter.rowsPrimal + r * 128u + 64u);
        const uint bB = pxgArenaU(iter.rowsPrimal + r * 128u + 68u);
        if (bA < n && pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u)
        {
            const uint dst = pxgArenaAtomicAddU(iter.bodyWriteCursors + bA * 4u, 1u);
            pxgArenaSetU(iter.bodyRowIndices + dst * 4u, r);
        }
        if (bB < n && pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u)
        {
            const uint dst = pxgArenaAtomicAddU(iter.bodyWriteCursors + bB * 4u, 1u);
            pxgArenaSetU(iter.bodyRowIndices + dst * 4u, r);
        }
    }
    pxgStorageGroupBarrier();

    if (hasDynPairs == 0u)
    {
        if (tid == 0u)
        {
            pxgArenaSetU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u, 1u);
            pxgArenaSetU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u, (totalContactBodies > AVBD_GPU_PRIMAL_TAIL_MAX) ? 1u : 0u);
            pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, totalContactBodies);
            pxgArenaSetU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 0u);
            pxgArenaSetU(iter.colorOffsets + 0u, 0u);
            pxgArenaSetU(iter.colorOffsets + 4u, totalContactBodies);
        }
        for (uint k = tid; k < totalContactBodies; k += stride)
            pxgArenaSetU(iter.colorBodies + k * 4u, pxgArenaU(iter.contactBodies + k * 4u));
        return;
    }

    // Pass 3a: Round 0 direct greedy local-maxima commit as color 0.
    uint localCommitted0 = 0u;
    for (uint k = tid; k < totalContactBodies; k += stride)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        pxgArenaSetU(iter.bodyWriteCursors + b * 4u, 0u);
        const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
        const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
        const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
        bool conflict = false;

        for (uint slot = begin; slot < end; ++slot)
        {
            const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
            const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
            const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
            const uint other = (rA == b) ? rB : rA;
            if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                continue;
            const uint degO = pxgArenaU(iter.bodyOffsets + (other + 1u) * 4u) - pxgArenaU(iter.bodyOffsets + other * 4u);
            const uint pO = avbdRigidColorKeyFromDeg(other, degO);
            if (pO > pB || (pO == pB && other > b))
            {
                conflict = true;
                break;
            }
        }

        if (!conflict)
        {
            pxgArenaSetU(iter.bodyColors + b * 4u, 0u);
            ++localCommitted0;
        }
    }

    gAvbdRigidShContact[tid] = localCommitted0;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        pxgArenaSetU(iter.colorRoundCounts + 0u, gAvbdRigidShContact[0]);
        pxgArenaSetU(iter.colorCounts + 0u, gAvbdRigidShContact[0]);
    }
    pxgStorageGroupBarrier();

    uint coloredSoFar = pxgWgUniform(pxgArenaU(iter.colorRoundCounts + 0u));
    if (coloredSoFar < totalContactBodies)
    {
        for (uint r = 1u; r < AVBD_GPU_MAX_COLOR_ROUNDS; ++r)
        {
            const uint roundTag = (r + 1u) << 8u;
            for (uint k = tid; k < totalContactBodies; k += stride)
            {
                const uint b = pxgArenaU(iter.contactBodies + k * 4u);
                if (pxgArenaU(iter.bodyColors + b * 4u) != AVBD_EMBED_MAX_U32)
                    continue;
                const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                uint usedMask = 0u;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                    const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
                    const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
                    const uint other = (rA == b) ? rB : rA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    const uint oc = pxgArenaU(iter.bodyColors + other * 4u);
                    if (oc < AVBD_GPU_MAX_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
                pxgArenaSetU(iter.bodyWriteCursors + b * 4u, roundTag | freeCol);
            }
            pxgStorageGroupBarrier();

            uint localCommitted = 0u;
            for (uint k = tid; k < totalContactBodies; k += stride)
            {
                const uint b = pxgArenaU(iter.contactBodies + k * 4u);
                if (pxgArenaU(iter.bodyColors + b * 4u) != AVBD_EMBED_MAX_U32)
                    continue;
                const uint myTag = pxgArenaU(iter.bodyWriteCursors + b * 4u);
                const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
                bool conflict = false;

                for (uint slot = begin; slot < end; ++slot)
                {
                    const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                    const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
                    const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
                    const uint other = (rA == b) ? rB : rA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    if (pxgArenaU(iter.bodyWriteCursors + other * 4u) == myTag)
                    {
                        const uint degO = pxgArenaU(iter.bodyOffsets + (other + 1u) * 4u) - pxgArenaU(iter.bodyOffsets + other * 4u);
                        const uint pO = avbdRigidColorKeyFromDeg(other, degO);
                        if (pO > pB || (pO == pB && other > b))
                        {
                            conflict = true;
                            break;
                        }
                    }
                }

                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    pxgArenaSetU(iter.bodyColors + b * 4u, freeCol);
                    if (freeCol < AVBD_GPU_MAX_COLORS)
                        pxgArenaAtomicAddU(iter.colorCounts + freeCol * 4u, 1u);
                    ++localCommitted;
                }
            }

            gAvbdRigidShContact[tid] = localCommitted;
            pxgStorageGroupBarrier();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (tid < s)
                    gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u)
                pxgArenaSetU(iter.colorRoundCounts + r * 4u, gAvbdRigidShContact[0]);
            pxgStorageGroupBarrier();

            coloredSoFar += pxgWgUniform(pxgArenaU(iter.colorRoundCounts + r * 4u));
            if (coloredSoFar >= totalContactBodies)
                break;
        }
    }

    // Pass 3b: Sort non-empty color buckets descending by count and compute offsets.
    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_GPU_MAX_COLORS; ++c)
        {
            pxgArenaSetU(iter.colorCursors + c * 4u, 0u);
            if (pxgArenaU(iter.colorCounts + c * 4u) > 0u)
            {
                gAvbdRigidShRow[nAct] = c;
                ++nAct;
            }
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdRigidShRow[i];
            const uint keyCnt = pxgArenaU(iter.colorCounts + key * 4u);
            uint j = i;
            while (j > 0u && pxgArenaU(iter.colorCounts + gAvbdRigidShRow[j - 1u] * 4u) < keyCnt)
            {
                gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
                --j;
            }
            gAvbdRigidShRow[j] = key;
        }
        uint off = 0u;
        uint headCols = 0u;
        for (uint idx = 0u; idx < nAct; ++idx)
        {
            const uint origC = gAvbdRigidShRow[idx];
            const uint cnt = pxgArenaU(iter.colorCounts + origC * 4u);
            pxgArenaSetU(iter.colorOffsets + idx * 4u, off);
            pxgArenaSetU(iter.colorCursors + origC * 4u, off);
            off += cnt;
            if (cnt > AVBD_GPU_PRIMAL_TAIL_MAX)
                headCols = idx + 1u;
        }
        pxgArenaSetU(iter.colorOffsets + nAct * 4u, off);
        pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, off);
        pxgArenaSetU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u, nAct);
        pxgArenaSetU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u, headCols);
        pxgArenaSetU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 0u);
    }
    pxgStorageGroupBarrier();

    // Pass 3c: Scatter contact bodies into dense per-color contiguous lists.
    for (uint k = tid; k < totalContactBodies; k += stride)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        const uint col = pxgArenaU(iter.bodyColors + b * 4u);
        if (col < AVBD_GPU_MAX_COLORS)
        {
            const uint dst = pxgArenaAtomicAddU(iter.colorCursors + col * 4u, 1u);
            pxgArenaSetU(iter.colorBodies + dst * 4u, b);
        }
        else
        {
            const uint dst = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 1u);
            pxgArenaSetU(iter.overflowBodies + dst * 4u, b);
        }
    }
}

// ===========================================================================
// WGSL Kernel 5: avbdGpuPrimalDualCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPrimalDualCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint useSharedPose,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    const uint totalContactBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u));
    if (numRows == 0u && totalContactBodies == 0u)
        return;

    const uint numColors = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u));
    const float dt = iter.dt;
    const uint tid = gtid.x;
    const uint stride = 256u;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();
    const uint iterCap = (iter.maxPositionIterationsCap > 0u) ? iter.maxPositionIterationsCap : 32u;
    const uint totalIters = pxgWgUniform(clamp(iter.maxPositionIterations, 1u, iterCap));

    for (uint it = 0u; it < totalIters; ++it)
    {
        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = pxgArenaU(iter.colorOffsets + c * 4u);
            const uint cEnd = pxgArenaU(iter.colorOffsets + (c + 1u) * 4u);
            for (uint k = cBegin + tid; k < cEnd; k += stride)
                avbdSolvePrimalBodyWgsl(pxgArenaU(iter.colorBodies + k * 4u), iter);
            pxgStorageGroupBarrier();
        }

        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                    avbdSolvePrimalBodyWgsl(pxgArenaU(iter.overflowBodies + k * 4u), iter);
            }
            pxgStorageGroupBarrier();
        }

        for (uint r = tid; r < numRows; r += stride)
        {
            if ((pxgArenaU(iter.rowsPrimal + r * 128u + 72u) & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
                avbdUpdateDualRowWgsl(r, iter, dt);
        }
        pxgStorageGroupBarrier();
    }
    avbdWgFaultFlush(iter.counters, tid);
}

// ===========================================================================
// WGSL Kernel 6: avbdGpuVelocityPrepareLaunch (256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelocityPrepareLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = pxgGridDimX() * 256u;

    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
    {
        for (uint e = tid; e < iter.maxEdgeWarm; e += stride)
        {
            const uint count = min(pxgArenaU(iter.edgeWarmCountPrev + e * 4u), AVBD_GPU_MAX_WARM_PER_EDGE);
            pxgArenaSetU(iter.edgeWarmCountCurr + e * 4u, count);
            for (uint k = 0u; k < count; ++k)
            {
                const uint rOff = (e * AVBD_GPU_MAX_WARM_PER_EDGE + k) * 96u;
                avbdCopyWordsWgsl(iter.edgeWarmCurr + rOff, iter.edgeWarmPrev + rOff, 24u);
            }
        }
        return;
    }

    const uint numSolverBodies = iter.totalBodies;
    const uint numRows = pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u);
    const float dt = iter.dt;
    const float invDt = iter.invDtF32;

    // Stage 1: Velocity Start
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        pxgArenaSetU(iter.velBodyEpoch + b * 4u, 0u);
        const uint velAddr = iter.velocities + b * 24u;
        if (b == 0u)
        {
            pxgArenaStVec3(velAddr + 0u, pxgVec3Zero());
            pxgArenaStVec3(velAddr + 12u, pxgVec3Zero());
            continue;
        }
        const uint lpAddr = iter.livePoses + b * 32u;
        const uint bcAddr = iter.bodiesCold + b * 112u;
        if (pxgArenaU(lpAddr + 12u) == 0u)
        {
            pxgArenaStVec3(velAddr + 0u, pxgArenaLdVec3(bcAddr + 28u));
            pxgArenaStVec3(velAddr + 12u, pxgArenaLdVec3(bcAddr + 44u));
            continue;
        }
        const bool pairLane = (pxgArenaU(bcAddr + 104u) != 0u);
        const bool hasContact = (pxgArenaU(iter.bodyRowCounts + b * 4u) != 0u);
        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
        const uint bpAddr = iter.bodiesPrimal + b * 64u;
        const bool freeMotion = !hasContact && !pairLane &&
            avbdVec3Eq(lpP, pxgArenaLdVec3(bpAddr + 0u)) &&
            avbdQuatEq(lpQ, pxgArenaLdQuat(bpAddr + 16u));
        const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
        const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
        PxgVec3 v = pairLane
            ? pxgArenaLdVec3(velAddr + 0u)
            : ((hasContact || freeMotion) ? pxgArenaLdVec3(bcAddr + 28u) : ((lpP - startP) * invDt));
        PxgVec3 w = pairLane
            ? pxgArenaLdVec3(velAddr + 12u)
            : ((hasContact || freeMotion) ? pxgArenaLdVec3(bcAddr + 44u) : (avbdEmbedQuatDeltaApply(startQ, lpQ) * invDt));

        v = v * pxgArenaF(bcAddr + 76u);
        const float linLimitSq = pxgArenaF(bcAddr + 84u);
        const float linSq = pxgDot(v, v);
        if (linSq > linLimitSq && linSq > 1.0e-12f)
            v = v * sqrt(linLimitSq / linSq);

        w = w * pxgArenaF(bcAddr + 80u);
        const float angLimitSq = pxgArenaF(bcAddr + 88u);
        const float angSq = pxgDot(w, w);
        if (angSq > angLimitSq && angSq > 1.0e-12f)
            w = w * sqrt(angLimitSq / angSq);

        const uint lf = pxgArenaU(bcAddr + 72u);
        pxgArenaStVec3(velAddr + 0u, avbdMaskLockedLinear(v, lf));
        pxgArenaStVec3(velAddr + 12u, avbdMaskLockedAngular(w, lf));
    }

    // Stage 2: Velocity Prepare + Next-frame Warm Entry Recording
    for (uint i = tid; i < numRows; i += stride)
    {
        const AvbdRowPrimalVal rowP = avbdLdRowPrimalWgsl(iter.rowsPrimal + i * 128u);
        const uint rcAddr = iter.rowsCold + i * 80u;
        const PxgVec3 detArm0 = pxgArenaLdVec3(rcAddr + 0u);
        const PxgVec3 detArm1 = pxgArenaLdVec3(rcAddr + 12u);
        const float rcOffset = pxgArenaF(rcAddr + 24u);
        const float rcNormalC0 = pxgArenaF(rcAddr + 28u);
        const float rcRest = pxgArenaF(rcAddr + 32u);
        const uint rcEdge = pxgArenaU(rcAddr + 36u);
        const uint rcFresh = pxgArenaU(rcAddr + 44u);
        const uint rcNodeA = pxgArenaU(rcAddr + 48u);
        const uint rcNodeB = pxgArenaU(rcAddr + 52u);
        const uint rcPartId = pxgArenaU(rcAddr + 56u);
        const uint rcSphMask = pxgArenaU(rcAddr + 60u);
        const float rcSphRad0 = pxgArenaF(rcAddr + 64u);
        const float rcSphRad1 = pxgArenaF(rcAddr + 68u);

        const AvbdDualVal dual = avbdLdDualWgsl(iter.duals + i * 32u);
        const PxgVec3 t1 = pxgCross(rowP.n, rowP.t0);
        const uint b0 = rowP.bodyA;
        const uint b1 = rowP.bodyB;
        const PxgVec3 rA = ((rowP.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rowP.normalArmA : rowP.tangentArmA;
        const PxgVec3 rB = ((rowP.flags & AVBD_GPU_ROW_SAME_ARMS) != 0u) ? rowP.normalArmB : rowP.tangentArmB;

        if (rcEdge < iter.maxEdgeWarm)
        {
            const uint slot = pxgArenaAtomicAddU(iter.edgeWarmCountCurr + rcEdge * 4u, 1u);
            if (slot < AVBD_GPU_MAX_WARM_PER_EDGE)
            {
                const uint wAddr = iter.edgeWarmCurr + (rcEdge * AVBD_GPU_MAX_WARM_PER_EDGE + slot) * 96u;
                uint p0 = 0u, p1 = 0u, p2 = 0u;
                avbdWarmPackAxes(rowP.n, rowP.t0, p0, p1, p2);
                pxgArenaStVec3(wAddr + 0u, detArm0);
                pxgArenaSetU(wAddr + 12u, rcNodeA);
                pxgArenaStVec3(wAddr + 16u, detArm1);
                pxgArenaSetU(wAddr + 28u, rcNodeB);
                pxgArenaStVec3(wAddr + 32u, rA);
                pxgArenaSetF(wAddr + 44u, dual.force.x);
                pxgArenaStVec3(wAddr + 48u, rB);
                pxgArenaSetF(wAddr + 60u, dual.force.y);
                pxgArenaStVec3(wAddr + 64u, dual.penalty);
                pxgArenaSetF(wAddr + 76u, dual.force.z);
                pxgArenaSetU(wAddr + 80u, p0);
                pxgArenaSetU(wAddr + 84u, p1);
                pxgArenaSetU(wAddr + 88u, p2);
                pxgArenaSetU(wAddr + 92u, dual.stick);
            }
        }

        const bool dynA = (b0 < iter.totalBodies) && (pxgArenaU(iter.livePoses + b0 * 32u + 12u) != 0u);
        const bool dynB = (b1 < iter.totalBodies) && (pxgArenaU(iter.livePoses + b1 * 32u + 12u) != 0u);
        const bool particleOnlyCoupled = ((rowP.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u) &&
            (!dynA || pxgArenaU(iter.bodiesCold + b0 * 112u + 104u) == 2u) &&
            (!dynB || pxgArenaU(iter.bodiesCold + b1 * 112u + 104u) == 2u);
        if ((rowP.flags & AVBD_GPU_ROW_COUPLED_JOINT) != 0u && !particleOnlyCoupled)
        {
            AvbdVelCoreVal roCore;
            roCore.n = pxgVec3Zero();
            roCore.normalEffectiveMass = 0.0f;
            roCore.normalTarget = 0.0f;
            roCore.maxNormalImpulse = 0.0f;
            roCore.invMassA = 0.0f;
            roCore.invMassB = 0.0f;
            roCore.bodyA = 0u;
            roCore.bodyB = 0u;
            roCore.flags = 0u;
            roCore.origRowIdx = i;
            avbdStVelCoreWgsl(iter.velNormalCoreRO + i * 48u, roCore);

            AvbdVelStateVal st;
            st.normalImpulse = max(0.0f, -dual.force.x * dt);
            st.tangentImpulse0 = -dual.force.y * dt;
            st.tangentImpulse1 = -dual.force.z * dt;
            st.flags = 0u;
            avbdStVelStateWgsl(iter.velStateRW + i * 16u, st);
            continue;
        }

        const uint solverBodyDataPool = (solverCoreDesc != 0u) ? pxgArenaU(solverCoreDesc + 16u) : 0u;
        PxgVec3 fresh[2];
        fresh[0] = rowP.normalArmA;
        fresh[1] = rowP.normalArmB;
        float incoming = 0.0f;
        float incomingStart = 0.0f;
        for (uint s = 0u; s < 2u; ++s)
        {
            const uint b = (s != 0u) ? b1 : b0;
            if (b == AVBD_EMBED_MAX_U32)
                continue;
            const uint bcAddr = iter.bodiesCold + b * 112u;
            const uint lpAddr = iter.livePoses + b * 32u;
            const PxgVec3 nArm = (s != 0u) ? rowP.normalArmB : rowP.normalArmA;
            const PxgVec3 arm = pxgQuatRotate(pxgArenaLdQuat(bcAddr + 0u), nArm);
            const PxgVec3 bVel = pxgArenaLdVec3(bcAddr + 28u);
            const PxgVec3 bAng = pxgArenaLdVec3(bcAddr + 44u);
            const float speed = pxgDot(rowP.n, bVel + pxgCross(bAng, arm));
            incoming += (s != 0u) ? -speed : speed;
            float startSpeed = speed;
            if (b < iter.numRigidBodies && solverBodyDataPool != 0u)
            {
                const uint bdAddr = solverBodyDataPool + b * 96u;
                const PxgVec3 w0 = pxgArenaLdVec3(bdAddr + 0u);
                const PxgVec3 v0 = pxgArenaLdVec3(bdAddr + 16u);
                startSpeed = pxgDot(rowP.n, v0 + pxgCross(w0, arm));
            }
            incomingStart += (s != 0u) ? -startSpeed : startSpeed;
            fresh[s] = pxgArenaLdVec3(lpAddr + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpAddr + 16u), nArm);
        }

        const float gap = pxgDot(rowP.n, fresh[0] - fresh[1]) + rcOffset;
        PxgVec3 velN = rowP.n;
        PxgVec3 velT0 = rowP.t0;
        PxgVec3 velT1 = t1;
        if (rcSphMask == 3u)
        {
            PxgVec3 n = fresh[0] - fresh[1];
            const float nLen = sqrt(pxgDot(n, n));
            if (nLen > 0.0f)
            {
                n = n * (1.0f / nLen);
                const PxgVec3 u = velN;
                const PxgVec3 c = pxgCross(u, n);
                const float dVal = pxgDot(u, n);
                PxgQuat q = (dVal > -1.0f)
                    ? pxgQuat(c.x, c.y, c.z, 1.0f + dVal)
                    : ((abs(u.x) < 0.1f) ? pxgQuat(0.0f, u.z, -u.y, 0.0f) : pxgQuat(u.y, -u.x, 0.0f, 0.0f));
                q = avbdQuatNormalized(q);
                velN = n;
                velT0 = pxgQuatRotate(q, velT0);
                velT1 = pxgQuatRotate(q, velT1);
            }
        }
        if ((rcSphMask & 1u) != 0u)
            fresh[0] = fresh[0] + velN * rcSphRad0;
        if ((rcSphMask & 2u) != 0u)
            fresh[1] = fresh[1] + velN * rcSphRad1;
        const PxgVec3 common = (rcSphMask == 1u) ? fresh[0]
            : ((rcSphMask == 2u) ? fresh[1] : ((fresh[0] + fresh[1]) * 0.5f));

        const bool activeRow = (dual.force.x < 0.0f) || (gap <= 0.0f);
        const float approach = -incoming;
        const bool impact = (incoming < iter.bounceThreshold) &&
            (activeRow || (dt > 0.0f && approach * dt > rcNormalC0));
        const bool active = impact || activeRow;
        const bool finiteBudget = (rowP.minForce > -1.0e15f);
        const float maxNormalImp = finiteBudget ? max(0.0f, -rowP.minForce * dt) : PXG_MAX_F32;
        float normalTarget = 0.0f;
        if (impact && rcRest > 0.0f)
        {
            float bounceSpeed = approach;
            if (rcNormalC0 > 0.0f && dt > 0.0f)
            {
                const float gStep = max(0.0f, incomingStart - incoming);
                if (gStep > 0.0f)
                {
                    const float halfG = 0.5f * gStep;
                    const float gC0 = (gStep * invDt) * min(rcNormalC0, approach * dt);
                    const float aShift = max(0.0f, approach - halfG);
                    bounceSpeed = halfG + sqrt(aShift * aShift + 2.0f * gC0);
                }
            }
            normalTarget = rcRest * bounceSpeed;
        }

        float nImp = 0.0f;
        float tImp0 = 0.0f;
        float tImp1 = 0.0f;
        if (rcFresh == 0u && !finiteBudget && !particleOnlyCoupled)
        {
            nImp = max(0.0f, -dual.force.x * dt);
            tImp0 = -dual.force.y * dt;
            tImp1 = -dual.force.z * dt;
        }
        if (rowP.friction > 0.0f)
            avbdProjectCoulomb(nImp, rowP.friction, tImp0, tImp1);
        else
        {
            tImp0 = 0.0f;
            tImp1 = 0.0f;
        }

        AvbdVelCoreVal roCore;
        roCore.n = velN;
        roCore.normalEffectiveMass = 0.0f;
        roCore.normalTarget = normalTarget;
        roCore.maxNormalImpulse = maxNormalImp;
        roCore.invMassA = 0.0f;
        roCore.invMassB = 0.0f;
        roCore.bodyA = b0;
        roCore.bodyB = b1;
        roCore.flags = 0u;
        roCore.origRowIdx = i;

        AvbdVelAngVal roAng;
        roAng.armA = pxgVec3Zero();
        roAng.armB = pxgVec3Zero();
        roAng.spin0A = pxgVec3Zero();
        roAng.spin0B = pxgVec3Zero();

        AvbdVelTangentVal roT;
        roT.t0 = velT0;
        roT.friction = rowP.friction;
        roT.normalResponse = pxgVec3Zero();
        roT.tangentStep = 0.0f;
        roT.tangentInverse = pxgVec3Zero();
        roT.slidingFriction = rowP.slidingFriction;
        roT.spin1A = pxgVec3Zero();
        roT.spin2A = pxgVec3Zero();
        roT.spin1B = pxgVec3Zero();
        roT.spin2B = pxgVec3Zero();

        float diag[3] = { 0.0f, 0.0f, 0.0f };
        float cross = 0.0f;
        uint vFlags = 0u;
        PxgVec3 normalResp = pxgVec3Zero();
        bool isoOk = true;
        float isoArm[2] = { 0.0f, 0.0f };
        float isoArmInvI[2] = { 0.0f, 0.0f };

        for (uint s = 0u; s < 2u; ++s)
        {
            const uint b = (s != 0u) ? b1 : b0;
            if (b == AVBD_EMBED_MAX_U32)
                continue;
            const uint lpAddr = iter.livePoses + b * 32u;
            const uint bcAddr = iter.bodiesCold + b * 112u;
            const PxgVec3 arm = common - pxgArenaLdVec3(lpAddr + 0u);
            if (s == 0u)
                roAng.armA = arm;
            else
                roAng.armB = arm;

            if (pxgArenaU(lpAddr + 12u) == 0u)
            {
                if (b != 0u && !avbdVec3IsZero(pxgArenaLdVec3(bcAddr + 44u)))
                    isoOk = false;
                continue;
            }

            const float bInvMass = pxgArenaF(bcAddr + 40u);
            const PxgVec3 bInvInertia = pxgArenaLdVec3(bcAddr + 60u);
            const PxgQuat bStartQ = pxgArenaLdQuat(bcAddr + 0u);
            const uint lf = pxgArenaU(bcAddr + 72u);

            if (isoOk)
            {
                const float ix = bInvInertia.x;
                const PxgVec3 ac = pxgCross(arm, velN);
                const float armCrossSq = pxgDot(ac, ac);
                if (lf != 0u ||
                    abs(ix - bInvInertia.y) > 1.0e-6f * ix ||
                    abs(ix - bInvInertia.z) > 1.0e-6f * ix ||
                    armCrossSq > 1.0e-10f * max(1.0f, pxgDot(arm, arm)))
                {
                    isoOk = false;
                }
                else
                {
                    const float armS = pxgDot(arm, velN);
                    isoArm[s] = armS;
                    isoArmInvI[s] = armS * ix;
                }
            }

            const PxgVec3 im3 = pxgVec3(
                (lf & PXG_LOCK_LINEAR_X) != 0u ? 0.0f : bInvMass,
                (lf & PXG_LOCK_LINEAR_Y) != 0u ? 0.0f : bInvMass,
                (lf & PXG_LOCK_LINEAR_Z) != 0u ? 0.0f : bInvMass);

            if (s == 0u)
            {
                vFlags |= AVBD_VEL_DYN_A | ((lf & 7u) << AVBD_VEL_LOCK_LIN_A_SHIFT);
                roCore.invMassA = bInvMass;
            }
            else
            {
                vFlags |= AVBD_VEL_DYN_B | ((lf & 7u) << AVBD_VEL_LOCK_LIN_B_SHIFT);
                roCore.invMassB = bInvMass;
            }

            PxgVec3 dir[3];
            dir[0] = velN; dir[1] = velT0; dir[2] = velT1;
            PxgVec3 spinFree[3];
            for (uint k = 0u; k < 3u; ++k)
            {
                const PxgVec3 d = dir[k];
                const PxgVec3 jAng = avbdMaskLockedAngular(pxgCross(arm, d), lf);
                const PxgVec3 local = pxgQuatRotateInv(bStartQ, jAng);
                const PxgVec3 weighted = pxgMul(local, bInvInertia);
                spinFree[k] = avbdMaskLockedAngular(pxgQuatRotate(bStartQ, weighted), lf);

                const PxgVec3 linResp = pxgVec3(d.x * im3.x, d.y * im3.y, d.z * im3.z);
                diag[k] += pxgDot(d, linResp) + pxgDot(jAng, spinFree[k]);
                if (k == 0u)
                    normalResp = normalResp + linResp + pxgCross(spinFree[0], arm);
            }
            if (s == 0u)
            {
                roAng.spin0A = spinFree[0];
                roT.spin1A = spinFree[1];
                roT.spin2A = spinFree[2];
            }
            else
            {
                roAng.spin0B = spinFree[0];
                roT.spin1B = spinFree[1];
                roT.spin2B = spinFree[2];
            }

            const PxgVec3 jAng2 = avbdMaskLockedAngular(pxgCross(arm, velT1), lf);
            const PxgVec3 linResp1 = pxgVec3(velT0.x * im3.x, velT0.y * im3.y, velT0.z * im3.z);
            cross += pxgDot(velT1, linResp1) + pxgDot(jAng2, spinFree[1]);
        }

        roT.normalResponse = normalResp;
        if (active && diag[0] > 0.0f)
        {
            roCore.normalEffectiveMass = 1.0f / diag[0];
            vFlags |= AVBD_VEL_SOLVE_NORMAL;
            if ((rowP.flags & AVBD_GPU_ROW_ZERO_NORMAL_ARMS) != 0u &&
                (b0 == AVBD_EMBED_MAX_U32 || b0 == 0u || (rcSphMask & 1u) != 0u) &&
                (b1 == AVBD_EMBED_MAX_U32 || b1 == 0u || (rcSphMask & 2u) != 0u))
            {
                vFlags |= AVBD_VEL_ZERO_SPIN;
                roAng.spin0A = pxgVec3Zero();
                roAng.spin0B = pxgVec3Zero();
            }
            if (rowP.friction > 0.0f)
            {
                float tStep = 0.0f;
                PxgVec3 tInv = pxgVec3Zero();
                if (avbdComputeTangentMetric(diag[1], diag[2], cross, tStep, tInv))
                {
                    vFlags |= AVBD_VEL_SOLVE_TANGENT;
                    roT.tangentStep = tStep;
                    roT.tangentInverse = tInv;
                }
            }
            if (isoOk && ((vFlags & AVBD_VEL_ZERO_SPIN) != 0u))
            {
                if ((vFlags & AVBD_VEL_SOLVE_TANGENT) != 0u)
                {
                    const float maxD = max(diag[1], diag[2]);
                    if (rowP.slidingFriction < rowP.friction ||
                        abs(cross) > 1.0e-6f * maxD || abs(diag[1] - diag[2]) > 1.0e-6f * maxD)
                        isoOk = false;
                }
                if (isoOk)
                    vFlags |= AVBD_VEL_ISO_SPHERE;
            }
        }
        roCore.flags = vFlags;

        AvbdVelStateVal st;
        st.normalImpulse = 0.0f;
        st.tangentImpulse0 = 0.0f;
        st.tangentImpulse1 = 0.0f;
        st.flags = vFlags;
        if ((vFlags & AVBD_VEL_SOLVE_NORMAL) != 0u)
        {
            st.normalImpulse = nImp;
            st.tangentImpulse0 = tImp0;
            st.tangentImpulse1 = tImp1;
            if (rcPartId >= iter.nbTruePartitions)
            {
                const uint dynBody = ((vFlags & AVBD_VEL_DYN_A) != 0u) ? b0 : b1;
                pxgArenaSetU(iter.velBodyHasStatic + dynBody * 4u, 1u);
            }
        }

        avbdStVelCoreWgsl(iter.velNormalCoreRO + i * 48u, roCore);
        if ((vFlags & AVBD_VEL_ISO_SPHERE) != 0u)
        {
            AvbdVelIsoTangentVal roIso;
            roIso.t0 = velT0;
            roIso.friction = rowP.friction;
            roIso.tangentStep = roT.tangentStep;
            roIso.invTangentStep = (roT.tangentStep > 0.0f) ? (1.0f / roT.tangentStep) : 0.0f;
            roIso.armA = isoArm[0];
            roIso.armB = isoArm[1];
            roIso.armInvIA = isoArmInvI[0];
            roIso.armInvIB = isoArmInvI[1];
            roIso.normalRespT0 = pxgDot(normalResp, velT0);
            roIso.normalRespT1 = pxgDot(normalResp, velT1);
            avbdStVelIsoWgsl(iter.velNormalAngRO + i * 48u, roIso);
        }
        else
        {
            avbdStVelAngWgsl(iter.velNormalAngRO + i * 48u, roAng);
            avbdStVelTangentWgsl(iter.velTangentRO + i * 96u, roT);
        }
        avbdStVelStateWgsl(iter.velStateRW + i * 16u, st);
    }
}

// ===========================================================================
// WGSL Kernel 7: avbdGpuVelocitySolveCoopLaunch (single-workgroup 256)
// ===========================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelocitySolveCoopLaunch(
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint useSharedVel,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;

    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    if (numRows == 0u)
        return;

    const uint numSolverBodies = iter.totalBodies;
    const uint tid = gtid.x;
    const uint stride = 256u;
    const uint nbParts = iter.nbTruePartitions;
    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const PxgSolverCoreDescWgsl sc = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint dynPatches = min(iter.maxPatchMeta, prep.numContactBatches * 32u);

    // Prologue 1
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        if (pxgArenaU(iter.velBodyHasStatic + b * 4u) != 0u)
        {
            const uint dst = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u, 1u);
            pxgArenaSetU(iter.velStaticBodies + dst * 4u, b);
        }
    }
    if (nbParts > 0u)
    {
        for (uint slot = tid; slot < dynPatches; slot += stride)
        {
            const uint pmAddr = iter.patchMeta + slot * 40u;
            const uint rowStart = pxgArenaU(pmAddr + 0u);
            const uint rowCount = pxgArenaU(pmAddr + 4u);
            const uint isDynPair = pxgArenaU(pmAddr + 8u);
            const uint partId = pxgArenaU(pmAddr + 24u);
            if (rowCount == 0u || isDynPair == 0u || partId >= nbParts)
                continue;
            uint act = 0u;
            const uint rEnd = rowStart + rowCount;
            for (uint r = rowStart; r < rEnd; ++r)
            {
                if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    ++act;
            }
            if (act > 0u)
            {
                pxgArenaAtomicAddU(iter.velPartPatchCounts + partId * 4u, 1u);
                pxgArenaAtomicAddU(iter.velPartRowCounts + partId * 4u, act);
            }
        }
    }
    pxgStorageGroupBarrier();

    // Prologue 1b (single-workgroup linear prefix scan)
    if (tid == 0u)
    {
        uint patchOff = 0u;
        uint rowOff = 0u;
        uint activeP = 0u;
        for (uint p = 0u; p < nbParts; ++p)
        {
            const uint pCnt = pxgArenaU(iter.velPartPatchCounts + p * 4u);
            const uint rCnt = pxgArenaU(iter.velPartRowCounts + p * 4u);
            pxgArenaSetU(iter.velPartBases + p * 8u, patchOff);
            pxgArenaSetU(iter.velPartBases + p * 8u + 4u, rowOff);
            pxgArenaSetU(iter.velPartPatchCursors + p * 4u, 0u);
            pxgArenaSetU(iter.velPartRowCursors + p * 4u, 0u);
            if (pCnt > 0u)
            {
                pxgArenaSetU(iter.velPartPatchOffsets + activeP * 4u, patchOff);
                pxgArenaSetU(iter.velPartSingleRowBases + activeP * 4u, (pCnt == rCnt) ? rowOff : AVBD_EMBED_MAX_U32);
                ++activeP;
                patchOff += pCnt;
                rowOff += rCnt;
            }
        }
        pxgArenaSetU(iter.velPartPatchOffsets + activeP * 4u, patchOff);
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_PATCHES * 4u, patchOff);
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u, rowOff);
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u, 0u);
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u, activeP);
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_HEAD_PARTS * 4u, activeP);
    }
    pxgStorageGroupBarrier();

    const uint numStaticVelBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u));
    const uint totalActiveDynRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u));
    const uint nbActiveParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u));

    // Prologue 2: Compact active dynamic & static rows
    if (totalActiveDynRows > 0u || numStaticVelBodies > 0u)
    {
        if (totalActiveDynRows > 0u)
        {
            for (uint slot = tid; slot < dynPatches; slot += stride)
            {
                const uint pmAddr = iter.patchMeta + slot * 40u;
                const uint rowStart = pxgArenaU(pmAddr + 0u);
                const uint rowCount = pxgArenaU(pmAddr + 4u);
                const uint isDynPair = pxgArenaU(pmAddr + 8u);
                const uint partId = pxgArenaU(pmAddr + 24u);
                if (rowCount == 0u || isDynPair == 0u || partId >= nbParts)
                    continue;
                uint act = 0u;
                const uint rEnd = rowStart + rowCount;
                for (uint r = rowStart; r < rEnd; ++r)
                {
                    if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u)
                        ++act;
                }
                if (act == 0u)
                    continue;

                const uint baseX = pxgArenaU(iter.velPartBases + partId * 8u);
                const uint baseY = pxgArenaU(iter.velPartBases + partId * 8u + 4u);
                const uint pLocal = pxgArenaAtomicAddU(iter.velPartPatchCursors + partId * 4u, 1u);
                const uint pDst = baseX + pLocal;
                const bool allSingle =
                    (pxgArenaU(iter.velPartPatchCounts + partId * 4u) == pxgArenaU(iter.velPartRowCounts + partId * 4u));
                const uint rLocal = allSingle ? pLocal : pxgArenaAtomicAddU(iter.velPartRowCursors + partId * 4u, act);
                const uint rDst = baseY + rLocal;
                if (!allSingle)
                {
                    pxgArenaSetU(iter.velPackedPatchSpans + pDst * 8u, rDst);
                    pxgArenaSetU(iter.velPackedPatchSpans + pDst * 8u + 4u, act);
                }

                uint outR = rDst;
                for (uint r = rowStart; r < rEnd; ++r)
                {
                    const uint rFlags = pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u);
                    if ((rFlags & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    {
                        avbdCopyWordsWgsl(iter.velPackedNormalCoreRO + outR * 48u, iter.velNormalCoreRO + r * 48u, 12u);
                        avbdCopyWordsWgsl(iter.velPackedNormalAngRO + outR * 48u, iter.velNormalAngRO + r * 48u, 12u);
                        if ((rFlags & AVBD_VEL_ISO_SPHERE) == 0u)
                            avbdCopyWordsWgsl(iter.velPackedTangentRO + outR * 96u, iter.velTangentRO + r * 96u, 24u);
                        avbdCopyWordsWgsl(iter.velPackedStateRW + outR * 16u, iter.velStateRW + r * 16u, 4u);
                        ++outR;
                    }
                }
            }
        }

        for (uint k = tid; k < numStaticVelBodies; k += stride)
        {
            const uint b = pxgArenaU(iter.velStaticBodies + k * 4u);
            const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
            const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
            uint sAct = 0u;
            for (uint slot = begin; slot < end; ++slot)
            {
                const uint r = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u &&
                    pxgArenaU(iter.rowsCold + r * 80u + 56u) >= nbParts)
                    ++sAct;
            }
            if (sAct == 0u)
            {
                pxgArenaSetU(iter.velStaticBodySpans + k * 8u, 0u);
                pxgArenaSetU(iter.velStaticBodySpans + k * 8u + 4u, 0u);
                continue;
            }
            const uint sBase = totalActiveDynRows +
                pxgArenaAtomicAddU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u, sAct);
            pxgArenaSetU(iter.velStaticBodySpans + k * 8u, sBase);
            pxgArenaSetU(iter.velStaticBodySpans + k * 8u + 4u, sAct);
            uint outR = sBase;
            for (uint slot = begin; slot < end; ++slot)
            {
                const uint r = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                const uint rFlags = pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u);
                if ((rFlags & AVBD_VEL_SOLVE_NORMAL) != 0u && pxgArenaU(iter.rowsCold + r * 80u + 56u) >= nbParts)
                {
                    avbdCopyWordsWgsl(iter.velPackedNormalCoreRO + outR * 48u, iter.velNormalCoreRO + r * 48u, 12u);
                    avbdCopyWordsWgsl(iter.velPackedNormalAngRO + outR * 48u, iter.velNormalAngRO + r * 48u, 12u);
                    if ((rFlags & AVBD_VEL_ISO_SPHERE) == 0u)
                        avbdCopyWordsWgsl(iter.velPackedTangentRO + outR * 96u, iter.velTangentRO + r * 96u, 24u);
                    avbdCopyWordsWgsl(iter.velPackedStateRW + outR * 16u, iter.velStateRW + r * 16u, 4u);
                    ++outR;
                }
            }
        }
        pxgStorageGroupBarrier();
    }

    const uint totalActiveAllRows = pxgWgUniform(
        totalActiveDynRows + pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u));

    // Stage 3: Coalesced Active-Only Velocity Solve
    if (nbActiveParts == 0u)
    {
        for (uint k = tid; k < numStaticVelBodies; k += stride)
        {
            const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
            const uint rCount = pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
            const uint rEnd = rBegin + rCount;
            if (rBegin == rEnd)
                continue;
            AvbdMaterialResidual unused = avbdMaterialResidualInit();
            bool dummyDirty = false;
            for (uint r = rBegin; r < rEnd; ++r)
            {
                const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                    avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                        st, unused, dummyDirty, 0u, 0u, 0u, false);
                else
                    avbdVisitVelFullWgsl(iter.velocities, roCore,
                        avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                        avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                        st, unused, dummyDirty, 0u, 0u, 0u, false);
            }

            const uint staticVelCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
            for (uint phase = 1u; phase <= 2u; ++phase)
            {
                for (uint sweep = 1u; sweep <= staticVelCap; ++sweep)
                {
                    bool preDirty = false;
                    for (uint r = rBegin; r < rEnd; ++r)
                    {
                        const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                        AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                        if (phase == 1u)
                            avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                                st, unused, preDirty, 0u, 0u, false, true);
                        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                            avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                                st, unused, preDirty, 0u, 0u, 1u, true);
                        else
                            avbdVisitVelFullWgsl(iter.velocities, roCore,
                                avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                                avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                                st, unused, preDirty, 0u, 0u, 1u, true);
                        avbdStVelStateWgsl(iter.velPackedStateRW + r * 16u, st);
                    }
                    if (preDirty && sweep < staticVelCap)
                        continue;
                    AvbdMaterialResidual residual = avbdMaterialResidualInit();
                    for (uint r = rBegin; r < rEnd; ++r)
                    {
                        const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                        AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                        if (phase == 1u)
                            avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                                st, residual, dummyDirty, 0u, 0u, true, false);
                        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                            avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                                st, residual, dummyDirty, 0u, 0u, 2u, false);
                        else
                            avbdVisitVelFullWgsl(iter.velocities, roCore,
                                avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                                avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                                st, residual, dummyDirty, 0u, 0u, 2u, false);
                    }
                    if (avbdMaterialResidualConverged(residual))
                        break;
                }
            }
        }
        pxgStorageGroupBarrier();
    }
    else
    {
        // Mode 0: Replay
        {
            bool dummyDirty = false;
            if (numStaticVelBodies > 0u)
            {
                for (uint k = tid; k < numStaticVelBodies; k += stride)
                {
                    const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
                    const uint rEnd = rBegin + pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
                    for (uint r = rBegin; r < rEnd; ++r)
                        avbdVelVisitPackedRowWgsl(iter, 0u, r, false, dummyDirty, 0u, false);
                }
                pxgStorageGroupBarrier();
            }
            for (uint p = 0u; p < nbActiveParts; ++p)
            {
                const uint pBegin = pxgArenaU(iter.velPartPatchOffsets + p * 4u);
                const uint pEnd = pxgArenaU(iter.velPartPatchOffsets + (p + 1u) * 4u);
                const uint singleRowBase = pxgArenaU(iter.velPartSingleRowBases + p * 4u);
                for (uint pi = pBegin + tid; pi < pEnd; pi += stride)
                {
                    const uint rBegin = (singleRowBase != AVBD_EMBED_MAX_U32)
                        ? (singleRowBase + (pi - pBegin))
                        : pxgArenaU(iter.velPackedPatchSpans + pi * 8u);
                    const uint rCount = (singleRowBase != AVBD_EMBED_MAX_U32)
                        ? 1u
                        : pxgArenaU(iter.velPackedPatchSpans + pi * 8u + 4u);
                    const uint rEnd = rBegin + rCount;
                    for (uint r = rBegin; r < rEnd; ++r)
                        avbdVelVisitPackedRowWgsl(iter, 0u, r, false, dummyDirty, 0u, false);
                }
                pxgStorageGroupBarrier();
            }
        }

        // Phase 1 (Normal) & Phase 2 (Friction)
        const bool denseVel = (totalActiveAllRows > 1024u && nbActiveParts >= 4u);
        const uint posIters = max(1u, iter.maxPositionIterations);
        const uint velIters = max(1u, iter.maxVelocityIterations);
        const uint velCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
        const uint effVelBudget = max(posIters, velIters * 2u);
        const uint maxNormalSweeps = pxgWgUniform(denseVel ? clamp(effVelBudget * 2u, min(8u, velCap), velCap) : velCap);
        const uint maxFrictionSweeps = pxgWgUniform(denseVel ? clamp(effVelBudget * 3u, min(12u, velCap), velCap) : velCap);
        for (uint phase = 1u; phase <= 2u; ++phase)
        {
            const uint phaseBase = (phase == 1u) ? 1u : 64u;
            const uint maxSweeps = (phase == 1u) ? maxNormalSweeps : maxFrictionSweeps;
            for (uint sweep = 1u; sweep <= maxSweeps; ++sweep)
            {
                const uint sweepTag = phaseBase + sweep;
                const bool trackDirty = (sweep < maxSweeps);
                const bool useEpochSkip = (sweep >= 2u);
                bool localDirty = false;

                if (numStaticVelBodies > 0u)
                {
                    for (uint k = tid; k < numStaticVelBodies; k += stride)
                    {
                        const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
                        const uint rEnd = rBegin + pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
                        for (uint r = rBegin; r < rEnd; ++r)
                            avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
                    }
                    pxgStorageGroupBarrier();
                }

                for (uint p = 0u; p < nbActiveParts; ++p)
                {
                    const uint pBegin = pxgArenaU(iter.velPartPatchOffsets + p * 4u);
                    const uint pEnd = pxgArenaU(iter.velPartPatchOffsets + (p + 1u) * 4u);
                    const uint singleRowBase = pxgArenaU(iter.velPartSingleRowBases + p * 4u);
                    for (uint pi = pBegin + tid; pi < pEnd; pi += stride)
                    {
                        const uint rBegin = (singleRowBase != AVBD_EMBED_MAX_U32)
                            ? (singleRowBase + (pi - pBegin))
                            : pxgArenaU(iter.velPackedPatchSpans + pi * 8u);
                        const uint rCount = (singleRowBase != AVBD_EMBED_MAX_U32)
                            ? 1u
                            : pxgArenaU(iter.velPackedPatchSpans + pi * 8u + 4u);
                        const uint rEnd = rBegin + rCount;
                        for (uint r = rBegin; r < rEnd; ++r)
                            avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
                    }
                    pxgStorageGroupBarrier();
                }

                if (sweep >= maxSweeps)
                    break;

                gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
                pxgStorageGroupBarrier();
                for (uint s = 128u; s > 0u; s >>= 1u)
                {
                    if (tid < s)
                        gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
                    pxgStorageGroupBarrier();
                }
                if (pxgWgUniformB(gAvbdRigidShRow[0] != 0u))
                    continue;

                bool localPending = false;
                bool dummyDirty = false;
                for (uint r = tid; r < totalActiveAllRows; r += stride)
                {
                    AvbdMaterialResidual res = avbdMaterialResidualInit();
                    const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                    AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                    if (phase == 1u)
                        avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, res, dummyDirty, 0u, 0u, true, false);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                            st, res, dummyDirty, 0u, 0u, 2u, false);
                    else
                        avbdVisitVelFullWgsl(iter.velocities, roCore,
                            avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                            avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                            st, res, dummyDirty, 0u, 0u, 2u, false);
                    if (!avbdMaterialResidualConverged(res))
                        localPending = true;
                }
                gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
                pxgStorageGroupBarrier();
                for (uint s = 128u; s > 0u; s >>= 1u)
                {
                    if (tid < s)
                        gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
                    pxgStorageGroupBarrier();
                }
                if (pxgWgUniformB(gAvbdRigidShRow[0] == 0u))
                    break;
            }
        }
    }

    // Scatter packed impulses back to original row order.
    if (totalActiveAllRows > 0u)
    {
        for (uint r = tid; r < totalActiveAllRows; r += stride)
        {
            const uint origRowIdx = pxgArenaU(iter.velPackedNormalCoreRO + r * 48u + 44u);
            avbdCopyWordsWgsl(iter.velStateRW + origRowIdx * 16u, iter.velPackedStateRW + r * 16u, 4u);
        }
        pxgStorageGroupBarrier();
    }

    // Stage 4: Force Buffer & Threshold Stream Writeback.
    const uint actualContactBatches = prep.numContactBatches + prep.numStaticContactBatches +
        prep.numArtiContactBatches + prep.numArtiStaticContactBatches + prep.numArtiSelfContactBatches;
    const uint totalPatches = min(iter.maxPatchMeta, actualContactBatches * 32u);
    for (uint slot = tid; slot < totalPatches; slot += stride)
    {
        const uint pmAddr = iter.patchMeta + slot * 40u;
        const uint rowStart = pxgArenaU(pmAddr + 0u);
        const uint rowCount = pxgArenaU(pmAddr + 4u);
        if (rowCount == 0u)
            continue;

        float totalNormalImpulse = 0.0f;
        const uint rowEnd = rowStart + rowCount;
        for (uint r = rowStart; r < rowEnd; ++r)
        {
            const AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velStateRW + r * 16u);
            if (!avbdIsFiniteF(st.normalImpulse) || !avbdIsFiniteF(st.tangentImpulse0) || !avbdIsFiniteF(st.tangentImpulse1))
                pxgArenaSetU(iter.counters + AVBD_CTR_INVALID * 4u, pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) | 1u);

            const float nImp = st.normalImpulse;
            totalNormalImpulse += nImp;
            const uint wbIdx = pxgArenaU(iter.rowsCold + r * 80u + 40u);
            if (wbIdx != AVBD_EMBED_MAX_U32)
                pxgArenaSetF(sc.forceBuffer + wbIdx * 4u, nImp);
        }

        const uint hasThresh = pxgArenaU(pmAddr + 12u);
        const uint pmBodyA = pxgArenaU(pmAddr + 16u);
        const uint pmBodyB = pxgArenaU(pmAddr + 20u);
        if (hasThresh == 0u || totalNormalImpulse == 0.0f ||
            pmBodyA >= iter.numRigidBodies || pmBodyB >= iter.numRigidBodies)
            continue;

        const uint bd0 = sc.solverBodyDataPool + pmBodyA * 96u;
        const uint bd1 = sc.solverBodyDataPool + pmBodyB * 96u;
        const float rt0 = pxgArenaF(bd0 + 72u);
        const float rt1 = pxgArenaF(bd1 + 72u);
        if (rt0 < PXG_MAX_F32 || rt1 < PXG_MAX_F32)
        {
            PxgThresholdStreamElementWgsl elt;
            elt.shapeInteractionLo = pxgArenaU(pmAddr + 32u);
            elt.shapeInteractionHi = pxgArenaU(pmAddr + 36u);
            elt.normalForce = totalNormalImpulse;
            elt.threshold = min(rt0, rt1);
            elt.nodeIndexA = pxgArenaLdNodeIndexWgsl(bd0 + 64u);
            elt.nodeIndexB = pxgArenaLdNodeIndexWgsl(bd1 + 64u);
            elt.accumulatedForce = 0.0f;
            elt.pad = 0u;
            if ((elt.nodeIndexB.hi < elt.nodeIndexA.hi) ||
                (elt.nodeIndexB.hi == elt.nodeIndexA.hi && elt.nodeIndexB.lo < elt.nodeIndexA.lo))
            {
                const PxgNodeIndexWgsl t = elt.nodeIndexA;
                elt.nodeIndexA = elt.nodeIndexB;
                elt.nodeIndexB = t;
            }
            const uint idx = pxgArenaAtomicAddU(solverCoreDesc + 280u, 1u);
            pxgArenaStThresholdStreamElementWgsl(sc.thresholdStream + idx * 40u, elt);
        }
    }
}

// ===========================================================================
// WGSL Multi-Workgroup Rigid Graph / Coloring / Primal-Dual / Velocity Solve
// ===========================================================================
void avbdWriteIndWgsl(uint ind, uint slot, uint gx)
{
    const uint o = ind + slot * 16u;
    pxgArenaSetU(o + 0u, gx);
    pxgArenaSetU(o + 4u, 1u);
    pxgArenaSetU(o + 8u, 1u);
    pxgArenaSetU(o + 12u, 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanBlocksLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;

    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint totalThreads = nbScanBlocks * 256u;
    for (uint e = bid * 256u + tid; e < iter.nbTruePartitions; e += totalThreads)
    {
        pxgArenaSetU(iter.velPartPatchCounts + e * 4u, 0u);
        pxgArenaSetU(iter.velPartRowCounts + e * 4u, 0u);
    }

    const uint n = pxgWgUniform(iter.totalBodies);
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);

    uint localR = 0u;
    uint localC = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 256u)
    {
        const bool isDyn = (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint cnt = isDyn ? pxgArenaU(iter.bodyRowCounts + b * 4u) : 0u;
        const uint sCnt = (isDyn && iter.softCouplingCounts != 0u) ? pxgArenaU(iter.softCouplingCounts + b * 4u) : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountWgsl(iter.particleRigidWrenches, b) : 0u;
        localR += cnt;
        localC += (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;
    }

    gAvbdRigidShRow[tid] = localR;
    gAvbdRigidShContact[tid] = localC;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            gAvbdRigidShRow[tid] += gAvbdRigidShRow[tid + s];
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        pxgArenaSetU(iter.blockSums + bid * 4u, gAvbdRigidShRow[0]);
        pxgArenaSetU(iter.blockContactCounts + bid * 4u, gAvbdRigidShContact[0]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanPrefixLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint indirectArgs,
    uint nbScanBlocks,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 37u)
        avbdWriteIndWgsl(indirectArgs, tid, 0u);
    pxgStorageGroupBarrier();

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;

    const uint valR = (tid < nbScanBlocks) ? pxgArenaU(iter.blockSums + tid * 4u) : 0u;
    const uint valC = (tid < nbScanBlocks) ? pxgArenaU(iter.blockContactCounts + tid * 4u) : 0u;
    gAvbdRigidShRow[tid] = valR;
    gAvbdRigidShContact[tid] = valC;
    pxgStorageGroupBarrier();

    for (uint s = 1u; s < 256u; s <<= 1u)
    {
        const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
        const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
        pxgStorageGroupBarrier();
        if (tid >= s)
        {
            gAvbdRigidShRow[tid] += addR;
            gAvbdRigidShContact[tid] += addC;
        }
        pxgStorageGroupBarrier();
    }

    if (tid < nbScanBlocks)
    {
        pxgArenaSetU(iter.blockSums + tid * 4u, (tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u);
        pxgArenaSetU(iter.blockContactCounts + tid * 4u, (tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u);
    }

    if (tid == 0u)
    {
        uint numRows = pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u);
        if (numRows > iter.maxRows)
        {
            numRows = iter.maxRows;
            pxgArenaSetU(iter.counters + AVBD_CTR_NUM_ROWS * 4u, numRows);
        }
        const uint totalR = gAvbdRigidShRow[255];
        const uint totalC = gAvbdRigidShContact[255];
        const uint hasDynPairs = pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u);
        pxgArenaSetU(iter.bodyOffsets + iter.totalBodies * 4u, totalR);
        pxgArenaSetU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u, totalC);
        pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, 0u);
        pxgArenaSetU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 0u);

        if (totalC > 0u)
        {
            const uint contactWgs = (totalC + 255u) / 256u;
            const uint rowWgs = (numRows > 0u) ? ((numRows + 255u) / 256u) : 0u;
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_CSR_ROWS, rowWgs);
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_CONTACT_BODIES, contactWgs);
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_DUAL, rowWgs);
            if (hasDynPairs == 0u)
            {
                const uint headCols = (totalC > AVBD_MULTIWG_PRIMAL_TAIL_THRESH) ? 1u : 0u;
                pxgArenaSetU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u, 1u);
                pxgArenaSetU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u, headCols);
                pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, totalC);
                pxgArenaSetU(iter.colorOffsets + 0u, 0u);
                pxgArenaSetU(iter.colorOffsets + 4u, totalC);
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_COLOR_BASE, (headCols > 0u) ? ((totalC + 63u) / 64u) : 0u);
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_OVERFLOW, (headCols == 0u) ? 1u : 0u);
            }
            else
            {
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_COLOR_ACTIVE, contactWgs);
            }
        }
        else if (numRows > 0u)
        {
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_DUAL, (numRows + 255u) / 256u);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphScanScatterLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;

    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint n = pxgWgUniform(iter.totalBodies);
    const uint hasDynPairs = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u));
    const uint chunk = (nbScanBlocks > 0u) ? ((n + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(n, bStart + chunk);

    uint carryR = pxgArenaU(iter.blockSums + bid * 4u);
    uint carryC = pxgArenaU(iter.blockContactCounts + bid * 4u);
    for (uint tile = bStart; tile < bEnd; tile += 256u)
    {
        const uint b = tile + tid;
        const bool isDyn = (b < bEnd && pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint cnt = isDyn ? pxgArenaU(iter.bodyRowCounts + b * 4u) : 0u;
        const uint sCnt = (isDyn && iter.softCouplingCounts != 0u) ? pxgArenaU(iter.softCouplingCounts + b * 4u) : 0u;
        const uint pCnt = isDyn ? avbdParticleWrenchCountWgsl(iter.particleRigidWrenches, b) : 0u;
        const uint hasC = (cnt > 0u || sCnt > 0u || pCnt > 0u) ? 1u : 0u;

        gAvbdRigidShRow[tid] = cnt;
        gAvbdRigidShContact[tid] = hasC;
        pxgStorageGroupBarrier();

        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint addR = (tid >= s) ? gAvbdRigidShRow[tid - s] : 0u;
            const uint addC = (tid >= s) ? gAvbdRigidShContact[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
            {
                gAvbdRigidShRow[tid] += addR;
                gAvbdRigidShContact[tid] += addC;
            }
            pxgStorageGroupBarrier();
        }

        if (b < bEnd)
        {
            const uint exclR = carryR + ((tid > 0u) ? gAvbdRigidShRow[tid - 1u] : 0u);
            const uint exclC = carryC + ((tid > 0u) ? gAvbdRigidShContact[tid - 1u] : 0u);
            pxgArenaSetU(iter.bodyOffsets + b * 4u, exclR);
            pxgArenaSetU(iter.bodyWriteCursors + b * 4u, exclR);
            if (hasC != 0u)
            {
                pxgArenaSetU(iter.contactBodies + exclC * 4u, b);
                pxgArenaSetU(iter.bodyColors + b * 4u, (hasDynPairs != 0u) ? AVBD_EMBED_MAX_U32 : 0u);
                if (hasDynPairs == 0u)
                    pxgArenaSetU(iter.colorBodies + exclC * 4u, b);
            }
            else
            {
                pxgArenaSetU(iter.bodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }

        carryR += gAvbdRigidShRow[255];
        carryC += gAvbdRigidShContact[255];
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphCsrScatterLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;

    const uint numRows = pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u);
    const uint n = iter.totalBodies;
    const uint step = max(totalThreads, 256u);
    for (uint r = gid.x * 256u + gtid.x; r < numRows; r += step)
    {
        const uint bA = pxgArenaU(iter.rowsPrimal + r * 128u + 64u);
        const uint bB = pxgArenaU(iter.rowsPrimal + r * 128u + 68u);
        if (bA < n && pxgArenaU(iter.livePoses + bA * 32u + 12u) != 0u)
        {
            const uint dst = pxgArenaAtomicAddU(iter.bodyWriteCursors + bA * 4u, 1u);
            pxgArenaSetU(iter.bodyRowIndices + dst * 4u, r);
        }
        if (bB < n && pxgArenaU(iter.livePoses + bB * 32u + 12u) != 0u)
        {
            const uint dst = pxgArenaAtomicAddU(iter.bodyWriteCursors + bB * 4u, 1u);
            pxgArenaSetU(iter.bodyRowIndices + dst * 4u, r);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorRound0Launch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u))
        return;
    const uint totalContactBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u));
    const uint hasDynPairs = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u));
    if (totalContactBodies == 0u || hasDynPairs == 0u)
        return;

    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    uint localCommitted = 0u;
    for (uint k = gid.x * 256u + tid; k < totalContactBodies; k += step)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        pxgArenaSetU(iter.bodyWriteCursors + b * 4u, 0u);
        const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
        const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
        const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
        bool conflict = false;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
            const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
            const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
            const uint other = (rA == b) ? rB : rA;
            if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                continue;
            const uint degO = pxgArenaU(iter.bodyOffsets + (other + 1u) * 4u) - pxgArenaU(iter.bodyOffsets + other * 4u);
            const uint pO = avbdRigidColorKeyFromDeg(other, degO);
            if (pO > pB || (pO == pB && other > b))
            {
                conflict = true;
                break;
            }
        }
        if (!conflict)
        {
            pxgArenaSetU(iter.bodyColors + b * 4u, 0u);
            ++localCommitted;
        }
    }

    gAvbdRigidShContact[tid] = localCommitted;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShContact[0] != 0u)
    {
        pxgArenaAtomicAddU(iter.colorCounts + 0u, gAvbdRigidShContact[0]);
        pxgArenaAtomicAddU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, gAvbdRigidShContact[0]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorProposeLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint roundIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint totalContactBodies = pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u);
    if (totalContactBodies == 0u ||
        pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u) == 0u ||
        pxgArenaU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u) >= totalContactBodies)
        return;

    const uint n = iter.totalBodies;
    const uint roundTag = (roundIdx + 1u) << 8u;
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < totalContactBodies; k += step)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        if (pxgArenaU(iter.bodyColors + b * 4u) != AVBD_EMBED_MAX_U32)
            continue;

        const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
        const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
        uint usedMask = 0u;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
            const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
            const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
            const uint other = (rA == b) ? rB : rA;
            if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                continue;
            const uint oc = pxgArenaU(iter.bodyColors + other * 4u);
            if (oc < AVBD_GPU_MAX_COLORS)
                usedMask |= (1u << oc);
        }
        const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
        pxgArenaSetU(iter.bodyWriteCursors + b * 4u, roundTag | freeCol);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorCommitLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint roundIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint totalContactBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u));
    const uint hasDynPairs = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u));
    const uint coloredBefore = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u));
    if (totalContactBodies == 0u || hasDynPairs == 0u || coloredBefore >= totalContactBodies)
        return;

    const uint n = iter.totalBodies;
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    uint localCommitted = 0u;
    for (uint k = gid.x * 256u + tid; k < totalContactBodies; k += step)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        if (pxgArenaU(iter.bodyColors + b * 4u) == AVBD_EMBED_MAX_U32)
        {
            const uint myTag = pxgArenaU(iter.bodyWriteCursors + b * 4u);
            const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
            const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
            const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
            bool conflict = false;
            for (uint slot = begin; slot < end; ++slot)
            {
                const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
                const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
                const uint other = (rA == b) ? rB : rA;
                if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                    continue;
                if (pxgArenaU(iter.bodyWriteCursors + other * 4u) == myTag)
                {
                    const uint degO = pxgArenaU(iter.bodyOffsets + (other + 1u) * 4u) - pxgArenaU(iter.bodyOffsets + other * 4u);
                    const uint pO = avbdRigidColorKeyFromDeg(other, degO);
                    if (pO > pB || (pO == pB && other > b))
                    {
                        conflict = true;
                        break;
                    }
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                pxgArenaSetU(iter.bodyColors + b * 4u, freeCol);
                if (freeCol < AVBD_GPU_MAX_COLORS)
                    pxgArenaAtomicAddU(iter.colorCounts + freeCol * 4u, 1u);
                ++localCommitted;
            }
        }
    }

    gAvbdRigidShContact[tid] = localCommitted;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShContact[0] != 0u)
        pxgArenaAtomicAddU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, gAvbdRigidShContact[0]);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorFinalizeLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint indirectArgs,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint invalidWord = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u));
    const uint totalContactBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u));
    const uint hasDynPairs = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u));
    if ((invalidWord & ~1u) != 0u || totalContactBodies == 0u || hasDynPairs == 0u)
        return;

    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    const uint coloredBefore = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u));
    if (coloredBefore < totalContactBodies)
    {
        if (tid == 0u)
            pxgArenaSetU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 0u);
        pxgStorageGroupBarrier();

        for (uint k = tid; k < totalContactBodies; k += 256u)
        {
            const uint b = pxgArenaU(iter.contactBodies + k * 4u);
            if (pxgArenaU(iter.bodyColors + b * 4u) == AVBD_EMBED_MAX_U32)
            {
                const uint dst = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 1u);
                pxgArenaSetU(iter.overflowBodies + dst * 4u, b);
            }
        }
        pxgStorageGroupBarrier();

        const uint remCount = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u));
        for (uint round = startRound; round < AVBD_GPU_MAX_COLOR_ROUNDS; ++round)
        {
            if (pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u)) >= totalContactBodies)
                break;

            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 256u)
            {
                const uint b = pxgArenaU(iter.overflowBodies + i * 4u);
                if (pxgArenaU(iter.bodyColors + b * 4u) != AVBD_EMBED_MAX_U32)
                    continue;
                const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                uint usedMask = 0u;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                    const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
                    const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
                    const uint other = (rA == b) ? rB : rA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    const uint oc = pxgArenaU(iter.bodyColors + other * 4u);
                    if (oc < AVBD_GPU_MAX_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != AVBD_EMBED_MAX_U32) ? firstbitlow(~usedMask) : AVBD_GPU_MAX_COLORS;
                pxgArenaSetU(iter.bodyWriteCursors + b * 4u, roundTag | freeCol);
            }
            pxgStorageGroupBarrier();

            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 256u)
            {
                const uint b = pxgArenaU(iter.overflowBodies + i * 4u);
                if (pxgArenaU(iter.bodyColors + b * 4u) != AVBD_EMBED_MAX_U32)
                    continue;
                const uint myTag = pxgArenaU(iter.bodyWriteCursors + b * 4u);
                const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
                const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
                const uint pB = avbdRigidColorKeyFromDeg(b, end - begin);
                bool conflict = false;
                for (uint slot = begin; slot < end; ++slot)
                {
                    const uint rowIdx = pxgArenaU(iter.bodyRowIndices + slot * 4u);
                    const uint rA = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 64u);
                    const uint rB = pxgArenaU(iter.rowsPrimal + rowIdx * 128u + 68u);
                    const uint other = (rA == b) ? rB : rA;
                    if (other >= n || pxgArenaU(iter.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    if (pxgArenaU(iter.bodyWriteCursors + other * 4u) == myTag)
                    {
                        const uint degO = pxgArenaU(iter.bodyOffsets + (other + 1u) * 4u) - pxgArenaU(iter.bodyOffsets + other * 4u);
                        const uint pO = avbdRigidColorKeyFromDeg(other, degO);
                        if (pO > pB || (pO == pB && other > b))
                        {
                            conflict = true;
                            break;
                        }
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    pxgArenaSetU(iter.bodyColors + b * 4u, freeCol);
                    if (freeCol < AVBD_GPU_MAX_COLORS)
                        pxgArenaAtomicAddU(iter.colorCounts + freeCol * 4u, 1u);
                    ++localComm;
                }
            }

            gAvbdRigidShContact[tid] = localComm;
            pxgStorageGroupBarrier();
            for (uint s = 128u; s > 0u; s >>= 1u)
            {
                if (tid < s)
                    gAvbdRigidShContact[tid] += gAvbdRigidShContact[tid + s];
                pxgStorageGroupBarrier();
            }
            if (tid == 0u && gAvbdRigidShContact[0] != 0u)
            {
                const uint prevC = pxgArenaU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u);
                pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, prevC + gAvbdRigidShContact[0]);
            }
            pxgStorageGroupBarrier();
        }
    }

    if (tid != 0u)
        return;

    uint nAct = 0u;
    for (uint c = 0u; c < AVBD_GPU_MAX_COLORS; ++c)
    {
        pxgArenaSetU(iter.colorCursors + c * 4u, 0u);
        if (pxgArenaU(iter.colorCounts + c * 4u) > 0u)
        {
            gAvbdRigidShRow[nAct] = c;
            ++nAct;
        }
    }
    for (uint i = 1u; i < nAct; ++i)
    {
        const uint key = gAvbdRigidShRow[i];
        const uint keyCnt = pxgArenaU(iter.colorCounts + key * 4u);
        uint j = i;
        while (j > 0u && pxgArenaU(iter.colorCounts + gAvbdRigidShRow[j - 1u] * 4u) < keyCnt)
        {
            gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
            --j;
        }
        gAvbdRigidShRow[j] = key;
    }

    uint off = 0u;
    uint headCols = 0u;
    for (uint idx = 0u; idx < AVBD_GPU_MAX_COLORS; ++idx)
    {
        if (idx < nAct)
        {
            const uint origC = gAvbdRigidShRow[idx];
            const uint cnt = pxgArenaU(iter.colorCounts + origC * 4u);
            pxgArenaSetU(iter.colorOffsets + idx * 4u, off);
            pxgArenaSetU(iter.colorCursors + origC * 4u, off);
            off += cnt;
            if (idx < AVBD_MULTIWG_PRIMAL_HEAD_CAP && cnt > AVBD_MULTIWG_PRIMAL_TAIL_THRESH)
            {
                headCols = idx + 1u;
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_COLOR_BASE + idx, (cnt + 63u) / 64u);
            }
            else
            {
                avbdWriteIndWgsl(indirectArgs, AVBD_IND_COLOR_BASE + idx, 0u);
            }
        }
        else
        {
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_COLOR_BASE + idx, 0u);
        }
    }
    pxgArenaSetU(iter.colorOffsets + nAct * 4u, off);
    pxgArenaSetU(iter.counters + AVBD_CTR_COLORED_BODIES * 4u, off);
    pxgArenaSetU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u, nAct);
    pxgArenaSetU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u, headCols);
    pxgArenaSetU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 0u);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_OVERFLOW, ((headCols < nAct) || (off < totalContactBodies)) ? 1u : 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuGraphColorScatterLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint totalContactBodies = pxgArenaU(iter.counters + AVBD_CTR_TOTAL_CONTACT_BODIES * 4u);
    if (totalContactBodies == 0u || pxgArenaU(iter.counters + AVBD_CTR_HAS_DYNAMIC_PAIRS * 4u) == 0u)
        return;

    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < totalContactBodies; k += step)
    {
        const uint b = pxgArenaU(iter.contactBodies + k * 4u);
        const uint col = pxgArenaU(iter.bodyColors + b * 4u);
        if (col < AVBD_GPU_MAX_COLORS)
        {
            const uint dst = pxgArenaAtomicAddU(iter.colorCursors + col * 4u, 1u);
            pxgArenaSetU(iter.colorBodies + dst * 4u, b);
        }
        else
        {
            const uint dst = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u, 1u);
            pxgArenaSetU(iter.overflowBodies + dst * 4u, b);
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuPrimalColorLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint colorIdx,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    const uint headCols = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u));
    if (numRows == 0u || colorIdx >= headCols)
        return;

    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    const uint cBegin = pxgArenaU(iter.colorOffsets + colorIdx * 4u);
    const uint cEnd = pxgArenaU(iter.colorOffsets + (colorIdx + 1u) * 4u);
    const uint step = max(totalThreads, 64u);
    for (uint k = cBegin + gid.x * 64u + tid; k < cEnd; k += step)
        avbdSolvePrimalBodyWgsl(pxgArenaU(iter.colorBodies + k * 4u), iter);

    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuPrimalOverflowLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    if (numRows == 0u)
        return;

    const uint headCols = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_PRIMAL_HEAD_COLORS * 4u));
    const uint numColors = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_VERTEX_COLORS * 4u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_OVERFLOW_COUNT * 4u));
    if (headCols >= numColors && overflowCount == 0u)
        return;

    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    for (uint c = headCols; c < numColors; ++c)
    {
        const uint cBegin = pxgArenaU(iter.colorOffsets + c * 4u);
        const uint cEnd = pxgArenaU(iter.colorOffsets + (c + 1u) * 4u);
        for (uint k = cBegin + tid; k < cEnd; k += 256u)
            avbdSolvePrimalBodyWgsl(pxgArenaU(iter.colorBodies + k * 4u), iter);
        pxgStorageGroupBarrier();
    }

    if (tid == 0u)
    {
        for (uint k = 0u; k < overflowCount; ++k)
            avbdSolvePrimalBodyWgsl(pxgArenaU(iter.overflowBodies + k * 4u), iter);
    }

    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuDualUpdateLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numRows = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u));
    if (numRows == 0u)
        return;

    const uint tid = gtid.x;
    avbdWgFaultReset(tid);
    pxgStorageGroupBarrier();

    const uint step = max(totalThreads, 256u);
    for (uint r = gid.x * 256u + tid; r < numRows; r += step)
    {
        if ((pxgArenaU(iter.rowsPrimal + r * 128u + 72u) & AVBD_GPU_ROW_COUPLED_JOINT) == 0u)
            avbdUpdateDualRowWgsl(r, iter, iter.dt);
    }

    avbdWgFaultFlush(iter.counters, tid);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelPrologueCountLaunch(
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;
    if (pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u) == 0u)
        return;

    const uint idx = gid.x * 256u + gtid.x;
    if (idx < iter.totalBodies && pxgArenaU(iter.velBodyHasStatic + idx * 4u) != 0u)
    {
        const uint dst = pxgArenaAtomicAddU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u, 1u);
        pxgArenaSetU(iter.velStaticBodies + dst * 4u, idx);
    }

    const uint nbParts = iter.nbTruePartitions;
    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const uint dynPatches = min(iter.maxPatchMeta, prep.numContactBatches * 32u);
    if (nbParts > 0u && idx < dynPatches)
    {
        const uint pmAddr = iter.patchMeta + idx * 40u;
        const uint rowStart = pxgArenaU(pmAddr + 0u);
        const uint rowCount = pxgArenaU(pmAddr + 4u);
        const uint isDynPair = pxgArenaU(pmAddr + 8u);
        const uint partId = pxgArenaU(pmAddr + 24u);
        if (rowCount != 0u && isDynPair != 0u && partId < nbParts)
        {
            uint act = 0u;
            const uint rEnd = rowStart + rowCount;
            for (uint r = rowStart; r < rEnd; ++r)
            {
                if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u)
                    ++act;
            }
            if (act > 0u)
            {
                pxgArenaAtomicAddU(iter.velPartPatchCounts + partId * 4u, 1u);
                pxgArenaAtomicAddU(iter.velPartRowCounts + partId * 4u, act);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelProloguePrefixLaunch(
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint indirectArgs,
    uint hostHeadPartCap,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 72u)
        avbdWriteIndWgsl(indirectArgs, 40u + tid, 0u);
    pxgStorageGroupBarrier();
    if (tid != 0u)
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;
    const uint numRows = pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u);
    if (numRows == 0u)
        return;

    const uint nbParts = iter.nbTruePartitions;
    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const uint dynPatches = min(iter.maxPatchMeta, prep.numContactBatches * 32u);
    uint activeP = 0u;
    for (uint p = 0u; p < nbParts; ++p)
    {
        pxgArenaSetU(iter.velPartPatchCursors + p * 4u, 0u);
        pxgArenaSetU(iter.velPartRowCursors + p * 4u, 0u);
        pxgArenaSetU(iter.velPartBases + p * 8u, 0u);
        pxgArenaSetU(iter.velPartBases + p * 8u + 4u, 0u);
        if (pxgArenaU(iter.velPartPatchCounts + p * 4u) > 0u && activeP < 256u)
        {
            gAvbdRigidShRow[activeP] = p;
            ++activeP;
        }
    }
    for (uint i = 1u; i < activeP; ++i)
    {
        const uint key = gAvbdRigidShRow[i];
        const uint keyCnt = pxgArenaU(iter.velPartPatchCounts + key * 4u);
        uint j = i;
        while (j > 0u && pxgArenaU(iter.velPartPatchCounts + gAvbdRigidShRow[j - 1u] * 4u) < keyCnt)
        {
            gAvbdRigidShRow[j] = gAvbdRigidShRow[j - 1u];
            --j;
        }
        gAvbdRigidShRow[j] = key;
    }

    uint patchOff = 0u;
    uint rowOff = 0u;
    uint headP = 0u;
    for (uint a = 0u; a < activeP; ++a)
    {
        const uint p = gAvbdRigidShRow[a];
        const uint pCnt = pxgArenaU(iter.velPartPatchCounts + p * 4u);
        const uint rCnt = pxgArenaU(iter.velPartRowCounts + p * 4u);
        pxgArenaSetU(iter.velPartBases + p * 8u, patchOff);
        pxgArenaSetU(iter.velPartBases + p * 8u + 4u, rowOff);
        pxgArenaSetU(iter.velPartPatchOffsets + a * 4u, patchOff);
        pxgArenaSetU(iter.velPartSingleRowBases + a * 4u, (pCnt == rCnt) ? rowOff : AVBD_EMBED_MAX_U32);
        if (a < hostHeadPartCap && a < AVBD_IND_VEL_MAX_PARTS && pCnt > AVBD_MULTIWG_VEL_TAIL_THRESH)
        {
            headP = a + 1u;
            avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_PART_BASE + a, (pCnt + 127u) / 128u);
        }
        patchOff += pCnt;
        rowOff += rCnt;
    }
    pxgArenaSetU(iter.velPartPatchOffsets + activeP * 4u, patchOff);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_PATCHES * 4u, patchOff);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u, rowOff);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u, 0u);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u, activeP);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_HEAD_PARTS * 4u, headP);
    pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, (activeP > 0u) ? 1u : 0u);

    const uint numStatic = pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u);
    const uint staticWgs = (numStatic > 0u) ? ((numStatic + 255u) / 256u) : 0u;
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_DYN_COMPACT, (rowOff > 0u && dynPatches > 0u) ? ((dynPatches + 255u) / 256u) : 0u);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_STATIC_COMPACT, staticWgs);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_STATIC_ONLY, (activeP == 0u) ? staticWgs : 0u);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_STATIC_MIX, (activeP > 0u) ? staticWgs : 0u);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_TAIL, (headP < activeP) ? 1u : 0u);
    avbdWriteIndWgsl(indirectArgs, AVBD_IND_VEL_ALL_ROWS, (rowOff > 0u || numStatic > 0u) ? ((numRows + 255u) / 256u) : 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCompactDynLaunch(
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u) == 0u)
        return;
    const uint nbParts = iter.nbTruePartitions;
    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const uint dynPatches = min(iter.maxPatchMeta, prep.numContactBatches * 32u);
    const uint step = max(totalThreads, 256u);
    for (uint slot = gid.x * 256u + gtid.x; slot < dynPatches; slot += step)
    {
        const uint pmAddr = iter.patchMeta + slot * 40u;
        const uint rowStart = pxgArenaU(pmAddr + 0u);
        const uint rowCount = pxgArenaU(pmAddr + 4u);
        const uint isDynPair = pxgArenaU(pmAddr + 8u);
        const uint partId = pxgArenaU(pmAddr + 24u);
        if (rowCount == 0u || isDynPair == 0u || partId >= nbParts)
            continue;
        uint act = 0u;
        const uint rEnd = rowStart + rowCount;
        for (uint r = rowStart; r < rEnd; ++r)
        {
            if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u)
                ++act;
        }
        if (act == 0u)
            continue;

        const uint baseX = pxgArenaU(iter.velPartBases + partId * 8u);
        const uint baseY = pxgArenaU(iter.velPartBases + partId * 8u + 4u);
        const uint pLocal = pxgArenaAtomicAddU(iter.velPartPatchCursors + partId * 4u, 1u);
        const uint pDst = baseX + pLocal;
        const bool allSingle =
            (pxgArenaU(iter.velPartPatchCounts + partId * 4u) == pxgArenaU(iter.velPartRowCounts + partId * 4u));
        const uint rLocal = allSingle ? pLocal : pxgArenaAtomicAddU(iter.velPartRowCursors + partId * 4u, act);
        const uint rDst = baseY + rLocal;
        if (!allSingle)
        {
            pxgArenaSetU(iter.velPackedPatchSpans + pDst * 8u, rDst);
            pxgArenaSetU(iter.velPackedPatchSpans + pDst * 8u + 4u, act);
        }

        uint outR = rDst;
        for (uint r = rowStart; r < rEnd; ++r)
        {
            const uint rFlags = pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u);
            if ((rFlags & AVBD_VEL_SOLVE_NORMAL) != 0u)
            {
                avbdCopyWordsWgsl(iter.velPackedNormalCoreRO + outR * 48u, iter.velNormalCoreRO + r * 48u, 12u);
                avbdCopyWordsWgsl(iter.velPackedNormalAngRO + outR * 48u, iter.velNormalAngRO + r * 48u, 12u);
                if ((rFlags & AVBD_VEL_ISO_SPHERE) == 0u)
                    avbdCopyWordsWgsl(iter.velPackedTangentRO + outR * 96u, iter.velTangentRO + r * 96u, 24u);
                avbdCopyWordsWgsl(iter.velPackedStateRW + outR * 16u, iter.velStateRW + r * 16u, 4u);
                ++outR;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCompactStaticLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint numStaticVelBodies = pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u);
    if (numStaticVelBodies == 0u)
        return;

    const uint nbParts = iter.nbTruePartitions;
    const uint totalActiveDynRows = pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u);
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < numStaticVelBodies; k += step)
    {
        const uint b = pxgArenaU(iter.velStaticBodies + k * 4u);
        const uint begin = pxgArenaU(iter.bodyOffsets + b * 4u);
        const uint end = pxgArenaU(iter.bodyOffsets + (b + 1u) * 4u);
        uint sAct = 0u;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint r = pxgArenaU(iter.bodyRowIndices + slot * 4u);
            if ((pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u) & AVBD_VEL_SOLVE_NORMAL) != 0u &&
                pxgArenaU(iter.rowsCold + r * 80u + 56u) >= nbParts)
                ++sAct;
        }
        if (sAct == 0u)
        {
            pxgArenaSetU(iter.velStaticBodySpans + k * 8u, 0u);
            pxgArenaSetU(iter.velStaticBodySpans + k * 8u + 4u, 0u);
            continue;
        }
        const uint sBase = totalActiveDynRows +
            pxgArenaAtomicAddU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u, sAct);
        pxgArenaSetU(iter.velStaticBodySpans + k * 8u, sBase);
        pxgArenaSetU(iter.velStaticBodySpans + k * 8u + 4u, sAct);
        uint outR = sBase;
        for (uint slot = begin; slot < end; ++slot)
        {
            const uint r = pxgArenaU(iter.bodyRowIndices + slot * 4u);
            const uint rFlags = pxgArenaU(iter.velNormalCoreRO + r * 48u + 40u);
            if ((rFlags & AVBD_VEL_SOLVE_NORMAL) != 0u && pxgArenaU(iter.rowsCold + r * 80u + 56u) >= nbParts)
            {
                avbdCopyWordsWgsl(iter.velPackedNormalCoreRO + outR * 48u, iter.velNormalCoreRO + r * 48u, 12u);
                avbdCopyWordsWgsl(iter.velPackedNormalAngRO + outR * 48u, iter.velNormalAngRO + r * 48u, 12u);
                if ((rFlags & AVBD_VEL_ISO_SPHERE) == 0u)
                    avbdCopyWordsWgsl(iter.velPackedTangentRO + outR * 96u, iter.velTangentRO + r * 96u, 24u);
                avbdCopyWordsWgsl(iter.velPackedStateRW + outR * 16u, iter.velStateRW + r * 16u, 4u);
                ++outR;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelStaticOnlySolveLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u) != 0u)
        return;
    const uint numStaticVelBodies = pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u);
    const uint step = max(totalThreads, 256u);
    for (uint k = gid.x * 256u + gtid.x; k < numStaticVelBodies; k += step)
    {
        const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
        const uint rLen = pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
        const uint rEnd = rBegin + rLen;
        if (rBegin == rEnd)
            continue;

        AvbdMaterialResidual unused = avbdMaterialResidualInit();
        bool dummyDirty = false;
        for (uint r = rBegin; r < rEnd; ++r)
        {
            const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
            AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
            if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                    st, unused, dummyDirty, 0u, 0u, 0u, false);
            else
                avbdVisitVelFullWgsl(iter.velocities, roCore,
                    avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                    avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                    st, unused, dummyDirty, 0u, 0u, 0u, false);
        }

        const uint staticVelCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
        for (uint phase = 1u; phase <= 2u; ++phase)
        {
            for (uint sweep = 1u; sweep <= staticVelCap; ++sweep)
            {
                bool preDirty = false;
                for (uint r = rBegin; r < rEnd; ++r)
                {
                    const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                    AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                    if (phase == 1u)
                        avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, unused, preDirty, 0u, 0u, false, true);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                            st, unused, preDirty, 0u, 0u, 1u, true);
                    else
                        avbdVisitVelFullWgsl(iter.velocities, roCore,
                            avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                            avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                            st, unused, preDirty, 0u, 0u, 1u, true);
                    avbdStVelStateWgsl(iter.velPackedStateRW + r * 16u, st);
                }
                if (preDirty && sweep < staticVelCap)
                    continue;
                AvbdMaterialResidual residual = avbdMaterialResidualInit();
                for (uint r = rBegin; r < rEnd; ++r)
                {
                    const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
                    AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
                    if (phase == 1u)
                        avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                            st, residual, dummyDirty, 0u, 0u, true, false);
                    else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                        avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                            st, residual, dummyDirty, 0u, 0u, 2u, false);
                    else
                        avbdVisitVelFullWgsl(iter.velocities, roCore,
                            avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                            avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                            st, residual, dummyDirty, 0u, 0u, 2u, false);
                }
                if (avbdMaterialResidualConverged(residual))
                    break;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelMixStaticPassLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) & runBit) == 0u))
        return;

    const uint nbActiveParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u));
    const uint numStaticVelBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u));
    if (nbActiveParts == 0u || numStaticVelBodies == 0u)
        return;

    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint k = gid.x * 256u + tid; k < numStaticVelBodies; k += step)
    {
        const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
        const uint rEnd = rBegin + pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
        for (uint r = rBegin; r < rEnd; ++r)
            avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
            pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) | nextBit);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVelMixPartPassLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint partIdx,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) & runBit) == 0u))
        return;

    const uint headParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_HEAD_PARTS * 4u));
    if (partIdx >= headParts)
        return;

    const uint pBegin = pxgArenaU(iter.velPartPatchOffsets + partIdx * 4u);
    const uint pEnd = pxgArenaU(iter.velPartPatchOffsets + (partIdx + 1u) * 4u);
    const uint singleRowBase = pxgArenaU(iter.velPartSingleRowBases + partIdx * 4u);
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 128u);
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint pi = pBegin + gid.x * 128u + tid; pi < pEnd; pi += step)
    {
        uint rBegin = 0u;
        uint rLen = 0u;
        if (singleRowBase != AVBD_EMBED_MAX_U32)
        {
            rBegin = singleRowBase + (pi - pBegin);
            rLen = 1u;
        }
        else
        {
            rBegin = pxgArenaU(iter.velPackedPatchSpans + pi * 8u);
            rLen = pxgArenaU(iter.velPackedPatchSpans + pi * 8u + 4u);
        }
        const uint rEnd = rBegin + rLen;
        for (uint r = rBegin; r < rEnd; ++r)
            avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 64u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
            pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) | nextBit);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelMixTailPartsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint phase,
    uint sweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint runBit = (phase > 0u) ? (1u << (sweep - 1u)) : 1u;
    const uint nextBit = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS) ? (1u << sweep) : 0u;
    if (phase > 0u && pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) & runBit) == 0u))
        return;

    const uint headParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_HEAD_PARTS * 4u));
    const uint nbActiveParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u));
    if (headParts >= nbActiveParts)
        return;

    const uint tid = gtid.x;
    const uint phaseBase = (phase == 1u) ? 1u : 64u;
    const uint sweepTag = (phase > 0u) ? (phaseBase + sweep) : 0u;
    const bool trackDirty = (phase > 0u && sweep < AVBD_MATERIAL_MAX_ITERS);
    const bool useEpochSkip = (phase > 0u && sweep >= 2u);
    bool localDirty = false;

    for (uint p = headParts; p < nbActiveParts; ++p)
    {
        const uint pBegin = pxgArenaU(iter.velPartPatchOffsets + p * 4u);
        const uint pEnd = pxgArenaU(iter.velPartPatchOffsets + (p + 1u) * 4u);
        const uint singleRowBase = pxgArenaU(iter.velPartSingleRowBases + p * 4u);
        for (uint pi = pBegin + tid; pi < pEnd; pi += 256u)
        {
            uint rBegin = 0u;
            uint rLen = 0u;
            if (singleRowBase != AVBD_EMBED_MAX_U32)
            {
                rBegin = singleRowBase + (pi - pBegin);
                rLen = 1u;
            }
            else
            {
                rBegin = pxgArenaU(iter.velPackedPatchSpans + pi * 8u);
                rLen = pxgArenaU(iter.velPackedPatchSpans + pi * 8u + 4u);
            }
            const uint rEnd = rBegin + rLen;
            for (uint r = rBegin; r < rEnd; ++r)
                avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
        }
        pxgStorageGroupBarrier();
    }

    if (trackDirty)
    {
        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (tid == 0u && gAvbdRigidShRow[0] != 0u)
            pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) | nextBit);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelCheckConvLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint phase,
    uint sweep,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint runBit = 1u << (sweep - 1u);
    const uint nextBit = 1u << sweep;
    const uint pendingWord = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u));
    if ((pendingWord & runBit) == 0u || (pendingWord & nextBit) != 0u)
        return;

    const uint totalActiveAllRows =
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u) +
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u);
    const uint tid = gtid.x;
    const uint step = max(totalThreads, 256u);
    bool localPending = false;
    for (uint r = gid.x * 256u + tid; r < totalActiveAllRows; r += step)
    {
        bool dummyDirty = false;
        AvbdMaterialResidual res = avbdMaterialResidualInit();
        const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
        AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
        if (phase == 1u)
            avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                st, res, dummyDirty, 0u, 0u, true, false);
        else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
            avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                st, res, dummyDirty, 0u, 0u, 2u, false);
        else
            avbdVisitVelFullWgsl(iter.velocities, roCore,
                avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                st, res, dummyDirty, 0u, 0u, 2u, false);
        if (!avbdMaterialResidualConverged(res))
            localPending = true;
    }

    gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
    pxgStorageGroupBarrier();
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && gAvbdRigidShRow[0] != 0u)
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) | nextBit);
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuVelSweepAdvanceLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint mode,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x != 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;
    if (pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u) == 0u)
        return;
    if (mode == 1u)
    {
        pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, 1u);
    }
    else
    {
        const uint w = pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u);
        if ((w & 1u) != 0u)
            pxgArenaSetU(iter.counters + AVBD_CTR_VEL_PENDING * 4u, ((w & (2u | 4u)) != 0u) ? 1u : 0u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelFinishPhaseLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint phase,
    uint startSweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint invalidWord = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u));
    const uint nbActiveParts = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_PARTS * 4u));
    const uint totalActiveAllRows = pxgWgUniform(
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u) +
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u));
    const uint velCap = (iter.maxVelocityIterationsCap > 0u) ? min(iter.maxVelocityIterationsCap, 64u) : AVBD_MATERIAL_MAX_ITERS;
    const bool denseVel = (totalActiveAllRows > 1024u && nbActiveParts >= 4u);
    const uint effVelBudget = max(max(1u, iter.maxPositionIterations), max(1u, iter.maxVelocityIterations) * 2u);
    const uint maxSweeps = pxgWgUniform(denseVel
        ? ((phase == 1u) ? clamp(effVelBudget * 2u, min(8u, velCap), velCap) : clamp(effVelBudget * 3u, min(12u, velCap), velCap))
        : velCap);
    if ((invalidWord & ~1u) != 0u || nbActiveParts == 0u || startSweep > maxSweeps)
        return;

    const uint startBit = 1u << (startSweep - 1u);
    if (pxgWgUniformB((pxgArenaU(iter.counters + AVBD_CTR_VEL_PENDING * 4u) & startBit) == 0u))
        return;

    const uint numStaticVelBodies = pxgWgUniform(pxgArenaU(iter.counters + AVBD_CTR_VEL_STATIC_BODY_COUNT * 4u));
    const uint tid = gtid.x;
    const uint phaseBase = (phase == 1u) ? 1u : 64u;

    for (uint sweep = startSweep; sweep <= maxSweeps; ++sweep)
    {
        const uint sweepTag = phaseBase + sweep;
        const bool trackDirty = (sweep < maxSweeps);
        const bool useEpochSkip = (sweep >= 2u);
        bool localDirty = false;

        if (numStaticVelBodies > 0u)
        {
            for (uint k = tid; k < numStaticVelBodies; k += 256u)
            {
                const uint rBegin = pxgArenaU(iter.velStaticBodySpans + k * 8u);
                const uint rEnd = rBegin + pxgArenaU(iter.velStaticBodySpans + k * 8u + 4u);
                for (uint r = rBegin; r < rEnd; ++r)
                    avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
            }
            pxgStorageGroupBarrier();
        }

        for (uint p = 0u; p < nbActiveParts; ++p)
        {
            const uint pBegin = pxgArenaU(iter.velPartPatchOffsets + p * 4u);
            const uint pEnd = pxgArenaU(iter.velPartPatchOffsets + (p + 1u) * 4u);
            const uint singleRowBase = pxgArenaU(iter.velPartSingleRowBases + p * 4u);
            for (uint pi = pBegin + tid; pi < pEnd; pi += 256u)
            {
                uint rBegin = 0u;
                uint rLen = 0u;
                if (singleRowBase != AVBD_EMBED_MAX_U32)
                {
                    rBegin = singleRowBase + (pi - pBegin);
                    rLen = 1u;
                }
                else
                {
                    rBegin = pxgArenaU(iter.velPackedPatchSpans + pi * 8u);
                    rLen = pxgArenaU(iter.velPackedPatchSpans + pi * 8u + 4u);
                }
                const uint rEnd = rBegin + rLen;
                for (uint r = rBegin; r < rEnd; ++r)
                    avbdVelVisitPackedRowWgsl(iter, phase, r, trackDirty, localDirty, sweepTag, useEpochSkip);
            }
            pxgStorageGroupBarrier();
        }

        if (sweep >= maxSweeps)
            break;

        gAvbdRigidShRow[tid] = localDirty ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (pxgWgUniformB(gAvbdRigidShRow[0] != 0u))
            continue;

        bool localPending = false;
        bool dummyDirty = false;
        for (uint r = tid; r < totalActiveAllRows; r += 256u)
        {
            AvbdMaterialResidual res = avbdMaterialResidualInit();
            const AvbdVelCoreVal roCore = avbdLdVelCoreWgsl(iter.velPackedNormalCoreRO + r * 48u);
            AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velPackedStateRW + r * 16u);
            if (phase == 1u)
                avbdVisitVelNormalWgsl(iter.velocities, roCore, iter.velPackedNormalAngRO, r,
                    st, res, dummyDirty, 0u, 0u, true, false);
            else if ((roCore.flags & AVBD_VEL_ISO_SPHERE) != 0u)
                avbdVisitVelIsoSphereWgsl(iter.velocities, roCore, avbdLdVelIsoWgsl(iter.velPackedNormalAngRO + r * 48u),
                    st, res, dummyDirty, 0u, 0u, 2u, false);
            else
                avbdVisitVelFullWgsl(iter.velocities, roCore,
                    avbdLdVelAngWgsl(iter.velPackedNormalAngRO + r * 48u),
                    avbdLdVelTangentWgsl(iter.velPackedTangentRO + r * 96u),
                    st, res, dummyDirty, 0u, 0u, 2u, false);
            if (!avbdMaterialResidualConverged(res))
                localPending = true;
        }
        gAvbdRigidShRow[tid] = localPending ? 1u : 0u;
        pxgStorageGroupBarrier();
        for (uint s = 128u; s > 0u; s >>= 1u)
        {
            if (tid < s)
                gAvbdRigidShRow[tid] |= gAvbdRigidShRow[tid + s];
            pxgStorageGroupBarrier();
        }
        if (pxgWgUniformB(gAvbdRigidShRow[0] == 0u))
            break;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelScatterPackedLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint totalThreads,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint totalActiveAllRows =
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_DYN_ROWS * 4u) +
        pxgArenaU(iter.counters + AVBD_CTR_VEL_ACTIVE_STATIC_ROWS * 4u);
    const uint step = max(totalThreads, 256u);
    for (uint r = gid.x * 256u + gtid.x; r < totalActiveAllRows; r += step)
    {
        const uint origRowIdx = pxgArenaU(iter.velPackedNormalCoreRO + r * 48u + 44u);
        avbdCopyWordsWgsl(iter.velStateRW + origRowIdx * 16u, iter.velPackedStateRW + r * 16u, 4u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVelWritebackLaunch(
    uint prepareDesc,
    uint solverCoreDesc,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
        return;
    if (pxgArenaU(iter.counters + AVBD_CTR_NUM_ROWS * 4u) == 0u)
        return;

    const PxgConstraintPrepareDescWgsl prep = pxgArenaLdConstraintPrepareDescWgsl(prepareDesc);
    const PxgSolverCoreDescWgsl sc = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint actualContactBatches = prep.numContactBatches + prep.numStaticContactBatches +
        prep.numArtiContactBatches + prep.numArtiStaticContactBatches + prep.numArtiSelfContactBatches;
    const uint totalPatches = min(iter.maxPatchMeta, actualContactBatches * 32u);
    const uint slot = gid.x * 256u + gtid.x;
    if (slot >= totalPatches)
        return;

    const uint pmAddr = iter.patchMeta + slot * 40u;
    const uint rowStart = pxgArenaU(pmAddr + 0u);
    const uint rowCount = pxgArenaU(pmAddr + 4u);
    if (rowCount == 0u)
        return;

    float totalNormalImpulse = 0.0f;
    const uint rowEnd = rowStart + rowCount;
    for (uint r = rowStart; r < rowEnd; ++r)
    {
        const AvbdVelStateVal st = avbdLdVelStateWgsl(iter.velStateRW + r * 16u);
        if (!avbdIsFiniteF(st.normalImpulse) || !avbdIsFiniteF(st.tangentImpulse0) || !avbdIsFiniteF(st.tangentImpulse1))
            pxgArenaSetU(iter.counters + AVBD_CTR_INVALID * 4u, pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) | 1u);
        const float nImp = st.normalImpulse;
        totalNormalImpulse += nImp;
        const uint wbIdx = pxgArenaU(iter.rowsCold + r * 80u + 68u);
        if (wbIdx != AVBD_EMBED_MAX_U32)
            pxgArenaSetF(sc.forceBuffer + wbIdx * 4u, nImp);
    }

    const uint hasForceThreshold = pxgArenaU(pmAddr + 28u);
    const uint bodyA = pxgArenaU(pmAddr + 12u);
    const uint bodyB = pxgArenaU(pmAddr + 16u);
    if (hasForceThreshold == 0u || totalNormalImpulse == 0.0f ||
        bodyA >= iter.numRigidBodies || bodyB >= iter.numRigidBodies)
        return;

    const uint bd0 = sc.solverBodyDataPool + bodyA * 80u;
    const uint bd1 = sc.solverBodyDataPool + bodyB * 80u;
    const float rt0 = pxgArenaF(bd0 + 72u);
    const float rt1 = pxgArenaF(bd1 + 72u);
    if (rt0 < PXG_MAX_F32 || rt1 < PXG_MAX_F32)
    {
        PxgThresholdStreamElementWgsl elt;
        elt.shapeInteractionLo = pxgArenaU(pmAddr + 32u);
        elt.shapeInteractionHi = pxgArenaU(pmAddr + 36u);
        elt.normalForce = totalNormalImpulse;
        elt.threshold = min(rt0, rt1);
        elt.nodeIndexA = pxgArenaLdNodeIndexWgsl(bd0 + 64u);
        elt.nodeIndexB = pxgArenaLdNodeIndexWgsl(bd1 + 64u);
        elt.accumulatedForce = 0.0f;
        elt.pad = 0u;
        if ((elt.nodeIndexB.hi < elt.nodeIndexA.hi) ||
            (elt.nodeIndexB.hi == elt.nodeIndexA.hi && elt.nodeIndexB.lo < elt.nodeIndexA.lo))
        {
            const PxgNodeIndexWgsl t = elt.nodeIndexA;
            elt.nodeIndexA = elt.nodeIndexB;
            elt.nodeIndexB = t;
        }
        const uint idx = pxgArenaAtomicAddU(solverCoreDesc + 280u, 1u);
        pxgArenaStThresholdStreamElementWgsl(sc.thresholdStream + idx * 40u, elt);
    }
}

// ===========================================================================
// WGSL Kernel 8: avbdGpuIntegrateCoreParallelLaunch (128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuIntegrateCoreParallelLaunch(
    uint offset,
    uint solverCoreDesc,
    uint sharedDesc,
    uint islandIds,
    uint islandStaticTouchCounts,
    uint numCountedInteractions,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl sc = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint a = offset + gid.x * 128u + gtid.x;
    const uint numSolverBodies = sc.numSolverBodies;
    if (a >= numSolverBodies)
        return;

    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint lpAddr = iter.livePoses + a * 32u;
    const uint bcAddr = iter.bodiesCold + a * 112u;
    const uint nodeIndex = pxgArenaU(bcAddr + 92u);
    const uint bsAddr = sc.mBodySimBufferDeviceData + nodeIndex * 224u;

    if ((pxgArenaU(iter.counters + AVBD_CTR_INVALID * 4u) & ~1u) != 0u)
    {
        pxgArenaSetF(sc.solverBodySleepDataPool + a * 8u, pxgArenaF(bsAddr + 96u + 4u));
        pxgArenaSetU(sc.solverBodySleepDataPool + a * 8u + 4u, pxgArenaU(bsAddr + 180u));
        return;
    }

    const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
    const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
    const PxgQuat startQ = pxgArenaLdQuat(bcAddr + 0u);
    const PxgVec3 startP = pxgArenaLdVec3(bcAddr + 16u);
    const float invMass = pxgArenaF(bcAddr + 40u);
    const uint lockFlags = pxgArenaU(bcAddr + 72u);

    PxgAlignedTransform finalPose;
    finalPose.q = pxgAlignedQuat(lpQ.x, lpQ.y, lpQ.z, lpQ.w);
    finalPose.p = float4(lpP.x, lpP.y, lpP.z, 0.0f);

    const uint velAddr = iter.velocities + a * 24u;
    const PxgVec3 vLin = pxgArenaLdVec3(velAddr + 0u);
    const PxgVec3 vAng = pxgArenaLdVec3(velAddr + 12u);
    float4 linVel = float4(vLin.x, vLin.y, vLin.z, 0.0f);
    float4 angVel = float4(vAng.x, vAng.y, vAng.z, 0.0f);

    const float invDt = iter.invDtF32;
    const PxgVec3 linearMotionVel = avbdMaskLockedLinear((lpP - startP) * invDt, lockFlags);
    const PxgVec3 angularMotionVel = avbdMaskLockedAngular(avbdEmbedQuatDeltaApply(startQ, lpQ) * invDt, lockFlags);

    const uint islandId = pxgArenaU(islandIds + nodeIndex * 4u);
    const uint staticTouchCount = pxgArenaU(islandStaticTouchCounts + islandId * 4u);
    const uint countedInter = pxgArenaU(numCountedInteractions + nodeIndex * 4u);
    const float4 inverseInertia = pxgArenaLdFloat4(bsAddr + 48u);

    float4 freezeWake = pxgArenaLdFloat4(bsAddr + 96u);
    float4 sleepLin = pxgArenaLdFloat4(bsAddr + 64u);
    float4 sleepAng = pxgArenaLdFloat4(bsAddr + 80u);
    uint bFlags = pxgArenaU(bsAddr + 180u);
    float4 extLin = pxgArenaLdFloat4(bsAddr + 192u);
    float4 extAng = pxgArenaLdFloat4(bsAddr + 208u);
    float outWc = 0.0f;
    uint outFlags = 0u;

    const bool freeze = avbdSleepCheckCommon(
        linVel, angVel, finalPose,
        freezeWake, sleepLin, sleepAng, bFlags, extLin, extAng,
        outWc, outFlags,
        inverseInertia, linearMotionVel, angularMotionVel,
        invMass, iter.dt, sc.enableStabilization != 0u,
        staticTouchCount != 0u, countedInter);

    pxgArenaStFloat4(bsAddr + 96u, freezeWake);
    pxgArenaStFloat4(bsAddr + 64u, sleepLin);
    pxgArenaStFloat4(bsAddr + 80u, sleepAng);
    pxgArenaSetU(bsAddr + 180u, bFlags);
    pxgArenaStFloat4(bsAddr + 192u, extLin);
    pxgArenaStFloat4(bsAddr + 208u, extAng);
    pxgArenaSetF(sc.solverBodySleepDataPool + a * 8u, outWc);
    pxgArenaSetU(sc.solverBodySleepDataPool + a * 8u + 4u, outFlags);

    if (freeze)
    {
        finalPose.q = pxgAlignedQuat(startQ.x, startQ.y, startQ.z, startQ.w);
        finalPose.p = float4(startP.x, startP.y, startP.z, 0.0f);
    }

    const PxgVec3 outLin = avbdMaskLockedLinear(pxgVec3(linVel.x, linVel.y, linVel.z), lockFlags);
    const PxgVec3 outAng = avbdMaskLockedAngular(pxgVec3(angVel.x, angVel.y, angVel.z), lockFlags);

    pxgArenaStFloat4(sc.outSolverVelocity + a * 16u, float4(outLin.x, outLin.y, outLin.z, 0.0f));
    pxgArenaStFloat4(sc.outSolverVelocity + (a + numSolverBodies) * 16u, float4(outAng.x, outAng.y, outAng.z, 0.0f));
    pxgArenaStFloat4(sc.outBody2World + a * 32u, finalPose.q.q);
    pxgArenaStFloat4(sc.outBody2World + a * 32u + 16u, finalPose.p);

    const float4 oldLin = pxgArenaLdFloat4(bsAddr + 0u);
    const float4 oldAng = pxgArenaLdFloat4(bsAddr + 16u);
    if (sc.mBodySimPrevVelocitiesBufferDeviceData != 0u)
    {
        const uint prevAddr = sc.mBodySimPrevVelocitiesBufferDeviceData + nodeIndex * 32u;
        pxgArenaStFloat4(prevAddr + 0u, oldLin);
        pxgArenaStFloat4(prevAddr + 16u, oldAng);
    }

    pxgArenaStFloat4(bsAddr + 0u, float4(outLin.x, outLin.y, outLin.z, oldLin.w));
    pxgArenaStFloat4(bsAddr + 16u, float4(outAng.x, outAng.y, outAng.z, oldAng.w));
    pxgArenaStFloat4(bsAddr + 112u, finalPose.q.q);
    pxgArenaStFloat4(bsAddr + 128u, finalPose.p);
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_RIGID_SLANG_H
