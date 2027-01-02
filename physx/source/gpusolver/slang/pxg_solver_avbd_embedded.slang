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
// Slang port of CUDA/avbdEmbedded.cuh: substep-embedded GPU AVBD Block-GS
// for PxConstraintFlag::eFORCE_AVBD_SOLVER rigid constraints inside GPU TGS
// and GPU PGS. Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL
// (PXG_WGSL) in single-workgroup cooperative mode (128 threads) for the 3
// coop kernels and multi-block mode (128 threads/group) for writeback.

#ifndef PXG_SOLVER_AVBD_EMBEDDED_SLANG_H
#define PXG_SOLVER_AVBD_EMBEDDED_SLANG_H

static const float AVBD_EMBED_REG = 1.0e-6f;
static const float AVBD_EMBED_RHO_INIT = 1.0e3f;
static const float AVBD_EMBED_RHO_MAX = 1.0e10f;
static const float AVBD_EMBED_ALPHA = 0.99f;
static const float AVBD_EMBED_GAMMA = 0.99f;
static const float AVBD_EMBED_BETA = 10000.0f;
static const float AVBD_EMBED_BETA_PGS = 3500.0f;
static const float AVBD_EMBED_BETA_ANG_SCALE = 0.1f;
static const float AVBD_EMBED_MAX_ROT_STEP = 0.5f;
static const float AVBD_EMBED_MAX_LIN_STEP = 0.5f;

static const float AVBD_CONTACT_CONDITIONING = 2.0f;

static const uint AVBD_COUPLE_ACTIVE = 1u << 0;
static const uint AVBD_COUPLE_CONTACT = 1u << 1;
static const uint AVBD_COUPLE_IS_VOLUME = 1u << 2;
static const uint AVBD_COUPLE_DYNAMIC_RB = 1u << 3;
static const uint AVBD_COUPLE_BURIED = 1u << 4;
static const uint AVBD_COUPLE_CLOSING = 1u << 5;

static const uint AVBD_FEM_ATT_ACTIVE = 1u << 0;
static const uint AVBD_FEM_ATT_VOL0 = 1u << 1;
static const uint AVBD_FEM_ATT_VOL1 = 1u << 2;
static const uint AVBD_FEM_ATT_CONTACT = 1u << 3;

static const uint AVBD_CFG_FLAG_ADAPTIVE_CHEBYSHEV = 1u << 4;
static const uint AVBD_CFG_FLAG_DIMENSIONLESS_PENALTY = 1u << 7;

uint avbdSym6Idx(uint r, uint c)
{
    const uint lo = (r <= c) ? r : c;
    const uint hi = (r <= c) ? c : r;
    return ((lo * (11u - lo)) >> 1u) + hi;
}

uint avbdWarmPackS16(float x)
{
    const int s = int(clamp(x, -1.0f, 1.0f) * 32767.0f);
    return uint(s) & 0xFFFFu;
}

float avbdWarmUnpackS16Lo(uint packed)
{
    const int s = (int(packed << 16u)) >> 16;
    return float(s) * (1.0f / 32767.0f);
}

float avbdWarmUnpackS16Hi(uint packed)
{
    const int s = int(packed) >> 16;
    return float(s) * (1.0f / 32767.0f);
}

void avbdWarmPackAxes(PxgVec3 n, PxgVec3 t0, out uint p0, out uint p1, out uint p2)
{
    p0 = avbdWarmPackS16(n.x) | (avbdWarmPackS16(n.y) << 16u);
    p1 = avbdWarmPackS16(n.z) | (avbdWarmPackS16(t0.x) << 16u);
    p2 = avbdWarmPackS16(t0.y) | (avbdWarmPackS16(t0.z) << 16u);
}

PxgVec3 avbdWarmUnpackN(uint p0, uint p1)
{
    const PxgVec3 v = pxgVec3(avbdWarmUnpackS16Lo(p0), avbdWarmUnpackS16Hi(p0), avbdWarmUnpackS16Lo(p1));
    const float lenSq = pxgDot(v, v);
    return (lenSq > 1.0e-12f) ? (v * rsqrt(lenSq)) : pxgVec3(0.0f, 1.0f, 0.0f);
}

PxgVec3 avbdWarmUnpackT0(uint p1, uint p2)
{
    const PxgVec3 v = pxgVec3(avbdWarmUnpackS16Hi(p1), avbdWarmUnpackS16Lo(p2), avbdWarmUnpackS16Hi(p2));
    const float lenSq = pxgDot(v, v);
    return (lenSq > 1.0e-12f) ? (v * rsqrt(lenSq)) : pxgVec3(0.0f, 1.0f, 0.0f);
}
static const uint AVBD_FEM_ATT_SELF = 1u << 4;

static const uint AVBD_PARTICLE_CONTACT_ACTIVE = 1u << 0u;
static const uint AVBD_PARTICLE_CONTACT_DYNAMIC_RIGID = 1u << 1u;
static const uint AVBD_PFEM_ACTIVE = 1u << 0u;
static const uint AVBD_PFEM_IS_VOLUME = 1u << 1u;

static const uint AVBD_EMBED_MAX_GEN_ROWS = 12u;
static const uint AVBD_EMBED_MAX_GEN_COLORS = 32u;
static const uint AVBD_EMBED_MAX_GEN_COLOR_ROUNDS = 64u;
static const uint AVBD_EMBED_MAX_U32 = 0xFFFFFFFFu;
static const uint AVBD_EMBED_IND_COLOR_BASE = 128u;
static const uint AVBD_EMBED_IND_TAIL = 160u;
static const uint AVBD_EMBED_IND_ACTIVE = 161u;
static const uint AVBD_EMBED_IND_COLOR_ACTIVE = 163u;
static const uint AVBD_EMBED_MULTIWG_HEAD_CAP = 8u;
static const uint AVBD_EMBED_MULTIWG_TAIL_THRESH = 64u;
static const uint AVBD_EMBED_MULTIWG_COLOR_BLOCK_DIM = 64u;

static const uint AVBD_CF_eBROKEN = 1u << 0;

static const uint AVBD_WORK_STATIC_A = 1u << 0;
static const uint AVBD_WORK_STATIC_B = 1u << 1;
static const uint AVBD_WORK_KIN_A = 1u << 2;
static const uint AVBD_WORK_KIN_B = 1u << 3;
static const uint AVBD_WORK_POINT_LOCK = 1u << 4;
static const uint AVBD_WORK_DISABLED = 1u << 5;
static const uint AVBD_WORK_EXTENDED_LIMITS = 1u << 6;
static const uint AVBD_WORK_DRIVE_LIMITS_ARE_FORCES = 1u << 7;
static const uint AVBD_WORK_HAS_BREAK = 1u << 8;
static const uint AVBD_WORK_HAS_MASS_SCALE = 1u << 9;
static const uint AVBD_WORK_CPU_PREPPED = 1u << 10;
static const uint AVBD_WORK_ARTIC_EXTERNAL = 1u << 11;
static const uint AVBD_WORK_ARTIC_INTERNAL = 1u << 12;
static const uint AVBD_WORK_HYBRID_SKIP = 1u << 13;
static const uint AVBD_WORK_FS_LOOP = 1u << 14;
static const uint AVBD_WORK_FAST_LOCK = 1u << 15;

static const uint AVBD_GEN_ROW_ACTIVE = 1u << 0;
static const uint AVBD_GEN_ROW_UNILATERAL = 1u << 1;
static const uint AVBD_GEN_ROW_DRIVE = 1u << 2;
static const uint AVBD_GEN_ROW_POINT_LOCK = 1u << 3;
static const uint AVBD_GEN_ROW_ACCEL_DRIVE = 1u << 4;
static const uint AVBD_GEN_ROW_OUTPUT_FORCE = 1u << 5;
static const uint AVBD_GEN_ROW_ARTIC_INTERNAL = 1u << 6;
static const uint AVBD_GEN_ROW_ARTIC_FLIP = 1u << 7;

static const uint AVBD_GEN_JOINT_HAS_DRIVE = 1u << 0;
static const uint AVBD_GEN_JOINT_POINT_LOCK = 1u << 1;
static const uint AVBD_GEN_JOINT_ARTIC_INTERNAL = 1u << 2;
static const uint AVBD_GEN_JOINT_FAST_LOCK_ACTIVE = 1u << 3;
static const uint AVBD_GEN_JOINT_FIXED_ANG = 1u << 4;

static const uint AVBD_JOINT_MODE_REJECTED = 0u;
static const uint AVBD_JOINT_MODE_DISJOINT_PAIRS = 1u;
static const uint AVBD_JOINT_MODE_COUPLED_NETWORK = 2u;
static const uint AVBD_JOINT_MODE_GENERAL_COLORED = 3u;

static const uint AVBD_FAULT_SCOPE = 2u;
static const uint AVBD_FAULT_EDGE = 4u;
static const uint AVBD_FAULT_DATA = 8u;
static const uint AVBD_FAULT_ENDPOINT = 16u;
static const uint AVBD_FAULT_OVERLAP = 32u;
static const uint AVBD_FAULT_CONTACT = 64u;
static const uint AVBD_FAULT_NUMERICAL = 128u;
static const uint AVBD_FAULT_WRITEBACK = 256u;
static const uint AVBD_FAULT_MISMATCH = 512u;
static const uint AVBD_FAULT_PREPARATION = 1024u;

static const float AVBD_JOINT_RHO_INIT = 1.0e4f;
static const float AVBD_JOINT_BETA_VAL = 1000.0f;
static const float AVBD_JOINT_RHO_MAX_VAL = 1.0e8f;
static const float AVBD_JOINT_BETA_ANG_SCALE = 0.01f;
static const float AVBD_POINT_LOCK_PENALTY_VAL = 1.0e6f;
static const float AVBD_POINT_LOCK_DUAL_DECAY_VAL = 0.99f;
static const float AVBD_JOINT_ALPHA_VAL = 0.99f;
static const float AVBD_JOINT_GAMMA_VAL = 0.999f;
static const float AVBD_GEN_CHEBYSHEV_RHO_VAL = 0.9f;

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

bool avbdIsFiniteF(float v) { return !isnan(v) && !isinf(v); }

bool avbdIsFiniteV3(PxgVec3 v) { return avbdIsFiniteF(v.x) && avbdIsFiniteF(v.y) && avbdIsFiniteF(v.z); }

bool avbdIsFiniteQuat(PxgQuat q)
{
    return avbdIsFiniteF(q.x) && avbdIsFiniteF(q.y) && avbdIsFiniteF(q.z) && avbdIsFiniteF(q.w);
}

bool avbdQuatIsValid(PxgQuat q)
{
    if (!avbdIsFiniteQuat(q))
        return false;
    const float m2 = pxgQuatMagnitudeSquared(q);
    return abs(m2 - 1.0f) < 0.01f;
}

bool avbdTransformIsValid(PxgTransform t) { return avbdIsFiniteV3(t.p) && avbdQuatIsValid(t.q); }

bool avbdTransformIsFinite(PxgTransform t) { return avbdIsFiniteV3(t.p) && avbdIsFiniteQuat(t.q); }

bool avbdVec3Eq(PxgVec3 a, PxgVec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }

bool avbdQuatEq(PxgQuat a, PxgQuat b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }

bool avbdQuatEqOrNeg(PxgQuat a, PxgQuat b)
{
    return avbdQuatEq(a, b) || (a.x == -b.x && a.y == -b.y && a.z == -b.z && a.w == -b.w);
}

PxgQuat avbdQuatNormalized(PxgQuat q)
{
    const float m2 = pxgQuatMagnitudeSquared(q);
    if (m2 > 0.0f)
        return q * (1.0f / sqrt(m2));
    return pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
}

PxgTransform avbdTransformIdentity()
{
    PxgTransform t;
    t.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    t.p = pxgVec3Zero();
    return t;
}

float avbdVec3Comp(PxgVec3 v, uint idx)
{
    return idx == 0u ? v.x : (idx == 1u ? v.y : v.z);
}

uint avbdSymIdx(uint i, uint j)
{
    const uint base = (i == 0u) ? 0u : ((i == 1u) ? 6u : ((i == 2u) ? 11u : ((i == 3u) ? 15u : ((i == 4u) ? 18u : 20u))));
    return base + (j - i);
}

PxgVec3 avbdMaskLockedLinear(PxgVec3 v, uint lockFlags)
{
    return pxgVec3(
        (lockFlags & 1u) != 0u ? 0.0f : v.x,
        (lockFlags & 2u) != 0u ? 0.0f : v.y,
        (lockFlags & 4u) != 0u ? 0.0f : v.z);
}

PxgVec3 avbdMaskLockedAngular(PxgVec3 v, uint lockFlags)
{
    return pxgVec3(
        (lockFlags & 8u) != 0u ? 0.0f : v.x,
        (lockFlags & 16u) != 0u ? 0.0f : v.y,
        (lockFlags & 32u) != 0u ? 0.0f : v.z);
}

PxgQuat avbdEmbedIntegrateQuatExact(PxgQuat q0, PxgVec3 omega, float dt)
{
    const float w2 = pxgDot(omega, omega);
    if (w2 <= 0.0f || dt == 0.0f)
        return q0;
    const float w = sqrt(w2);
    const float halfAngle = 0.5f * dt * w;
    const float s = sin(halfAngle);
    const float c = cos(halfAngle);
    const PxgVec3 pqr = omega * (s / w);
    const PxgQuat qv = pxgQuat(pqr.x, pqr.y, pqr.z, 0.0f);
    PxgQuat outQ = qv * q0 + q0 * c;
    return avbdQuatNormalized(outQ);
}

PxgMat33 avbdEmbedTransformDiagInertia(PxgVec3 diag, PxgQuat q)
{
    const PxgMat33 M = pxgMat33FromQuat(q);
    const float axx = diag.x * M.column0.x, axy = diag.x * M.column0.y, axz = diag.x * M.column0.z;
    const float byx = diag.y * M.column1.x, byy = diag.y * M.column1.y, byz = diag.y * M.column1.z;
    const float czx = diag.z * M.column2.x, czy = diag.z * M.column2.y, czz = diag.z * M.column2.z;

    const float o00 = axx * M.column0.x + byx * M.column1.x + czx * M.column2.x;
    const float o11 = axy * M.column0.y + byy * M.column1.y + czy * M.column2.y;
    const float o22 = axz * M.column0.z + byz * M.column1.z + czz * M.column2.z;
    const float o01 = axx * M.column0.y + byx * M.column1.y + czx * M.column2.y;
    const float o02 = axx * M.column0.z + byx * M.column1.z + czx * M.column2.z;
    const float o12 = axy * M.column0.z + byy * M.column1.z + czy * M.column2.z;

    return pxgMat33(
        pxgVec3(o00, o01, o02),
        pxgVec3(o01, o11, o12),
        pxgVec3(o02, o12, o22));
}

PxgMat33 avbdEmbedComputeWorldInertia(PxgVec3 invInertia, PxgQuat q)
{
    const PxgVec3 bodyI = pxgVec3(
        invInertia.x > 0.0f ? (1.0f / invInertia.x) : 0.0f,
        invInertia.y > 0.0f ? (1.0f / invInertia.y) : 0.0f,
        invInertia.z > 0.0f ? (1.0f / invInertia.z) : 0.0f);
    return avbdEmbedTransformDiagInertia(bodyI, q);
}

PxgMat33 avbdEmbedComputeWorldSqrtInertia(PxgVec3 invInertia, PxgQuat q)
{
    const PxgVec3 sqrtInv = pxgVec3(
        invInertia.x > 0.0f ? sqrt(invInertia.x) : 0.0f,
        invInertia.y > 0.0f ? sqrt(invInertia.y) : 0.0f,
        invInertia.z > 0.0f ? sqrt(invInertia.z) : 0.0f);
    const PxgVec3 sqrtBodyI = pxgVec3(
        sqrtInv.x > 0.0f ? (1.0f / sqrtInv.x) : 0.0f,
        sqrtInv.y > 0.0f ? (1.0f / sqrtInv.y) : 0.0f,
        sqrtInv.z > 0.0f ? (1.0f / sqrtInv.z) : 0.0f);
    return avbdEmbedTransformDiagInertia(sqrtBodyI, q);
}

void avbdEmbedApplyDelta(inout PxgTransform b, PxgVec3 dp, PxgVec3 dth)
{
    b.p = b.p + dp;
    const PxgQuat dq = pxgQuat(dth.x * 0.5f, dth.y * 0.5f, dth.z * 0.5f, 0.0f);
    b.q = avbdQuatNormalized(b.q + dq * b.q);
}

PxgVec3 avbdEmbedQuatDeltaApply(PxgQuat q0, PxgQuat q1)
{
    PxgQuat qerr = q1 * pxgQuatConjugate(q0);
    if (qerr.w < 0.0f)
        qerr = -qerr;
    return pxgVec3(qerr.x * 2.0f, qerr.y * 2.0f, qerr.z * 2.0f);
}

PxgVec3 avbdEmbedAcceptedRotDisp(PxgQuat q0, PxgQuat q1)
{
    PxgQuat qerr = q1 * pxgQuatConjugate(q0);
    if (qerr.w < 0.0f)
        qerr = -qerr;
    const PxgVec3 v = pxgVec3(qerr.x, qerr.y, qerr.z);
    const float s = sqrt(pxgDot(v, v));
    if (s == 0.0f)
        return pxgVec3Zero();
    return v * (2.0f * atan2(s, qerr.w) / s);
}

float avbdEmbedFiniteSpringResidual(float stiffness, float dampingOverDt,
    float current, float initial, float targetStep)
{
    return (stiffness * current + dampingOverDt * (current - initial - targetStep)) /
        (stiffness + dampingOverDt);
}

struct AvbdEmbedRotPotential
{
    float energy;
    PxgVec3 gradient;
    float gn00, gn01, gn02;
    float gn11, gn12;
    float gn22;
};

AvbdEmbedRotPotential avbdEmbedRotationInertialPotential(PxgQuat target, PxgQuat cand, PxgMat33 inertia)
{
    PxgQuat err = cand * pxgQuatConjugate(target);
    if (err.w < 0.0f)
        err = -err;
    const PxgVec3 v = pxgVec3(err.x, err.y, err.z);
    const PxgVec3 residual = v * 2.0f;

    const PxgVec3 j0 = pxgVec3(err.w, -v.z, v.y);
    const PxgVec3 j1 = pxgVec3(v.z, err.w, -v.x);
    const PxgVec3 j2 = pxgVec3(-v.y, v.x, err.w);

    const float i01 = 0.5f * (inertia.column0.y + inertia.column1.x);
    const float i02 = 0.5f * (inertia.column0.z + inertia.column2.x);
    const float i12 = 0.5f * (inertia.column1.z + inertia.column2.y);
    const PxgMat33 symI = pxgMat33(
        pxgVec3(inertia.column0.x, i01, i02),
        pxgVec3(i01, inertia.column1.y, i12),
        pxgVec3(i02, i12, inertia.column2.z));

    const PxgVec3 wRes = pxgMat33Transform(symI, residual);
    const PxgVec3 wj0 = pxgMat33Transform(symI, j0);
    const PxgVec3 wj1 = pxgMat33Transform(symI, j1);
    const PxgVec3 wj2 = pxgMat33Transform(symI, j2);

    AvbdEmbedRotPotential res;
    res.energy = 0.5f * pxgDot(residual, wRes);
    res.gradient = pxgVec3(pxgDot(j0, wRes), pxgDot(j1, wRes), pxgDot(j2, wRes));
    res.gn00 = pxgDot(j0, wj0);
    res.gn01 = pxgDot(j1, wj0);
    res.gn02 = pxgDot(j2, wj0);
    res.gn11 = pxgDot(j1, wj1);
    res.gn12 = pxgDot(j2, wj1);
    res.gn22 = pxgDot(j2, wj2);
    return res;
}

float avbdEmbedBoundedRowEnergy(float C, float penalty, float lam, float lower, float upper)
{
    if (!(penalty > 0.0f))
    {
        const float clamped = (lam < lower) ? lower : ((lam > upper) ? upper : lam);
        return clamped * C;
    }
    const float invP = 1.0f / penalty;
    const float shifted = C + lam * invP;
    if (shifted < lower * invP)
        return lower * (shifted - 0.5f * lower * invP);
    if (shifted > upper * invP)
        return upper * (shifted - 0.5f * upper * invP);
    return 0.5f * penalty * shifted * shifted;
}

void avbdOrthonormalBasis(PxgVec3 n, out PxgVec3 t0, out PxgVec3 t1)
{
    const PxgVec3 tmp = (abs(n.z) > 0.7071f) ? pxgVec3(1.0f, 0.0f, 0.0f) : pxgVec3(0.0f, 0.0f, 1.0f);
    const PxgVec3 c = pxgCross(n, tmp);
    const float c2 = pxgDot(c, c);
    t0 = (c2 > 0.0f) ? (c * (1.0f / sqrt(c2))) : pxgVec3(1.0f, 0.0f, 0.0f);
    t1 = pxgCross(n, t0);
}

struct AvbdContactPotential
{
    float energy;
    float gradient;
    float curvature;
};

AvbdContactPotential avbdUnilateralContactPotential(float C, float penalty, float lam, float minForce)
{
    AvbdContactPotential res;
    res.energy = 0.0f;
    res.gradient = 0.0f;
    res.curvature = 0.0f;
    if (!(penalty > 0.0f))
        return res;
    const float shifted = C + lam / penalty;
    if (shifted >= 0.0f)
        return res;
    const float lower = min(0.0f, minForce);
    const float saturation = lower / penalty;
    if (shifted < saturation)
    {
        res.energy = lower * (shifted - 0.5f * saturation);
        res.gradient = lower;
        return res;
    }
    res.gradient = penalty * shifted;
    res.energy = 0.5f * res.gradient * shifted;
    res.curvature = penalty;
    return res;
}

void avbdUpdateHardRowDual(float C, float dualStep, float minLambda, float maxLambda,
    float rowBeta, float rhoMax, inout float lam, inout float rho)
{
    const float next = clamp(lam + dualStep * C, minLambda, maxLambda);
    lam = next;
    if (next > minLambda && next < maxLambda)
        rho = min(rhoMax, rho + rowBeta * abs(C));
}

void avbdAddGeometricStiffness3x3(
    float fx, float fy, float fz, float rx, float ry, float rz,
    inout float h00, inout float h01, inout float h02,
    inout float h11, inout float h12, inout float h22)
{
    const float r2 = rx * rx + ry * ry + rz * rz;
    const float v2 = fx * fx + fy * fy + fz * fz;
    if (!(r2 > 1.0e-12f && v2 > 1.0e-12f))
        return;
    const float vx = -fx, vy = -fy, vz = -fz;
    const float rLen = sqrt(r2);
    const float vLen = sqrt(v2);
    const float invR = 1.0f / rLen;
    const float invV = 1.0f / vLen;
    const float m = rLen * vLen;
    const float d = vx * rx + vy * ry + vz * rz;
    const float rhx = rx * invR, rhy = ry * invR, rhz = rz * invR;
    const float vhx = vx * invV, vhy = vy * invV, vhz = vz * invV;
    const float g00 = d - vx * rx;
    const float g11 = d - vy * ry;
    const float g22 = d - vz * rz;
    const float g01 = -0.5f * (vx * ry + rx * vy);
    const float g02 = -0.5f * (vx * rz + rx * vz);
    const float g12 = -0.5f * (vy * rz + ry * vz);
    if (d >= 0.0f)
    {
        const float ux = vhx + rhx, uy = vhy + rhy, uz = vhz + rhz;
        const float u2 = ux * ux + uy * uy + uz * uz;
        const float s = (u2 > 1.0e-12f) ? ((m - d) / u2) : 0.0f;
        h00 += g00 + s * ux * ux;
        h01 += g01 + s * ux * uy;
        h02 += g02 + s * ux * uz;
        h11 += g11 + s * uy * uy;
        h12 += g12 + s * uy * uz;
        h22 += g22 + s * uz * uz;
    }
    else
    {
        const float ux = vhx - rhx, uy = vhy - rhy, uz = vhz - rhz;
        const float u2 = ux * ux + uy * uy + uz * uz;
        const float s = (u2 > 1.0e-12f) ? ((m + d) / u2) : 0.0f;
        h00 += -g00 + s * ux * ux;
        h01 += -g01 + s * ux * uy;
        h02 += -g02 + s * ux * uz;
        h11 += -g11 + s * uy * uy;
        h12 += -g12 + s * uy * uz;
        h22 += -g22 + s * uz * uz;
    }
}

bool avbdEmbedLdlt6(inout float h[21], inout float rhs[6], uint lockFlags, out float xOut[6])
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

    float diagFloor[6];
    for (uint d = 0u; d < 6u; ++d)
    {
        const uint dd = avbdSymIdx(d, d);
        h[dd] += AVBD_EMBED_REG;
        diagFloor[d] = max(1.0e-12f, 1.0e-7f * h[dd]);
    }

    for (uint i = 0u; i < 6u; ++i)
    {
        for (uint j = i; j < 6u; ++j)
        {
            float sum = h[avbdSymIdx(i, j)];
            for (uint k = 0u; k < i; ++k)
                sum -= h[avbdSymIdx(k, i)] * h[avbdSymIdx(k, j)];
            if (i == j)
            {
                if (sum <= diagFloor[i])
                    sum = diagFloor[i];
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
        if (!avbdIsFiniteF(xOut[ui]))
            return false;
    }
    return true;
}

struct AvbdSym6
{
    float m00, m01, m02, m03, m04, m05;
    float      m11, m12, m13, m14, m15;
    float           m22, m23, m24, m25;
    float                m33, m34, m35;
    float                     m44, m45;
    float                          m55;
};

struct AvbdVec6
{
    float v0, v1, v2, v3, v4, v5;
};

AvbdSym6 avbdSym6Zero()
{
    AvbdSym6 h;
    h.m00 = 0.0f; h.m01 = 0.0f; h.m02 = 0.0f; h.m03 = 0.0f; h.m04 = 0.0f; h.m05 = 0.0f;
    h.m11 = 0.0f; h.m12 = 0.0f; h.m13 = 0.0f; h.m14 = 0.0f; h.m15 = 0.0f;
    h.m22 = 0.0f; h.m23 = 0.0f; h.m24 = 0.0f; h.m25 = 0.0f;
    h.m33 = 0.0f; h.m34 = 0.0f; h.m35 = 0.0f;
    h.m44 = 0.0f; h.m45 = 0.0f;
    h.m55 = 0.0f;
    return h;
}

AvbdVec6 avbdSym6MulVec(AvbdSym6 m, AvbdVec6 x)
{
    AvbdVec6 r;
    r.v0 = m.m00 * x.v0 + m.m01 * x.v1 + m.m02 * x.v2 + m.m03 * x.v3 + m.m04 * x.v4 + m.m05 * x.v5;
    r.v1 = m.m01 * x.v0 + m.m11 * x.v1 + m.m12 * x.v2 + m.m13 * x.v3 + m.m14 * x.v4 + m.m15 * x.v5;
    r.v2 = m.m02 * x.v0 + m.m12 * x.v1 + m.m22 * x.v2 + m.m23 * x.v3 + m.m24 * x.v4 + m.m25 * x.v5;
    r.v3 = m.m03 * x.v0 + m.m13 * x.v1 + m.m23 * x.v2 + m.m33 * x.v3 + m.m34 * x.v4 + m.m35 * x.v5;
    r.v4 = m.m04 * x.v0 + m.m14 * x.v1 + m.m24 * x.v2 + m.m34 * x.v3 + m.m44 * x.v4 + m.m45 * x.v5;
    r.v5 = m.m05 * x.v0 + m.m15 * x.v1 + m.m25 * x.v2 + m.m35 * x.v3 + m.m45 * x.v4 + m.m55 * x.v5;
    return r;
}

void avbdSym6AddRank16(inout AvbdSym6 h, inout AvbdVec6 rhs, PxgVec3 lin, PxgVec3 ang, float pen, float fAxis)
{
    rhs.v0 -= lin.x * fAxis;
    rhs.v1 -= lin.y * fAxis;
    rhs.v2 -= lin.z * fAxis;
    rhs.v3 -= ang.x * fAxis;
    rhs.v4 -= ang.y * fAxis;
    rhs.v5 -= ang.z * fAxis;
    if (pen != 0.0f)
    {
        const float p0 = pen * lin.x;
        const float p1 = pen * lin.y;
        const float p2 = pen * lin.z;
        const float p3 = pen * ang.x;
        const float p4 = pen * ang.y;
        const float p5 = pen * ang.z;
        h.m00 += p0 * lin.x; h.m01 += p0 * lin.y; h.m02 += p0 * lin.z; h.m03 += p0 * ang.x; h.m04 += p0 * ang.y; h.m05 += p0 * ang.z;
        h.m11 += p1 * lin.y; h.m12 += p1 * lin.z; h.m13 += p1 * ang.x; h.m14 += p1 * ang.y; h.m15 += p1 * ang.z;
        h.m22 += p2 * lin.z; h.m23 += p2 * ang.x; h.m24 += p2 * ang.y; h.m25 += p2 * ang.z;
        h.m33 += p3 * ang.x; h.m34 += p3 * ang.y; h.m35 += p3 * ang.z;
        h.m44 += p4 * ang.y; h.m45 += p4 * ang.z;
        h.m55 += p5 * ang.z;
    }
}

void avbdSym6AddJointRow(inout AvbdSym6 h, inout AvbdVec6 rhs, PxgVec3 jLin, PxgVec3 jAng,
    float linScale, float angScale, float crossScale, float pen, float f)
{
    if (linScale > 0.0f)
    {
        const float fLin = f * linScale;
        const float pLin = pen * linScale;
        rhs.v0 -= jLin.x * fLin;
        rhs.v1 -= jLin.y * fLin;
        rhs.v2 -= jLin.z * fLin;
        if (pLin != 0.0f)
        {
            const float p0 = pLin * jLin.x;
            const float p1 = pLin * jLin.y;
            const float p2 = pLin * jLin.z;
            h.m00 += p0 * jLin.x; h.m01 += p0 * jLin.y; h.m02 += p0 * jLin.z;
            h.m11 += p1 * jLin.y; h.m12 += p1 * jLin.z;
            h.m22 += p2 * jLin.z;
        }
    }
    if (angScale > 0.0f)
    {
        const float fAng = f * angScale;
        const float pAng = pen * angScale;
        rhs.v3 -= jAng.x * fAng;
        rhs.v4 -= jAng.y * fAng;
        rhs.v5 -= jAng.z * fAng;
        if (pAng != 0.0f)
        {
            const float p3 = pAng * jAng.x;
            const float p4 = pAng * jAng.y;
            const float p5 = pAng * jAng.z;
            h.m33 += p3 * jAng.x; h.m34 += p3 * jAng.y; h.m35 += p3 * jAng.z;
            h.m44 += p4 * jAng.y; h.m45 += p4 * jAng.z;
            h.m55 += p5 * jAng.z;
        }
    }
    if (crossScale > 0.0f && pen > 0.0f)
    {
        const float pCross = pen * crossScale;
        const float c0 = pCross * jLin.x;
        const float c1 = pCross * jLin.y;
        const float c2 = pCross * jLin.z;
        h.m03 += c0 * jAng.x; h.m04 += c0 * jAng.y; h.m05 += c0 * jAng.z;
        h.m13 += c1 * jAng.x; h.m14 += c1 * jAng.y; h.m15 += c1 * jAng.z;
        h.m23 += c2 * jAng.x; h.m24 += c2 * jAng.y; h.m25 += c2 * jAng.z;
    }
}

bool avbdSym6SolveLdlt(AvbdSym6 h, AvbdVec6 rhs, uint lockFlags, out AvbdVec6 xOut)
{
    if (lockFlags != 0u)
    {
        if ((lockFlags & 1u) != 0u)  { h.m00 = 1.0f; h.m01 = 0.0f; h.m02 = 0.0f; h.m03 = 0.0f; h.m04 = 0.0f; h.m05 = 0.0f; rhs.v0 = 0.0f; }
        if ((lockFlags & 2u) != 0u)  { h.m01 = 0.0f; h.m11 = 1.0f; h.m12 = 0.0f; h.m13 = 0.0f; h.m14 = 0.0f; h.m15 = 0.0f; rhs.v1 = 0.0f; }
        if ((lockFlags & 4u) != 0u)  { h.m02 = 0.0f; h.m12 = 0.0f; h.m22 = 1.0f; h.m23 = 0.0f; h.m24 = 0.0f; h.m25 = 0.0f; rhs.v2 = 0.0f; }
        if ((lockFlags & 8u) != 0u)  { h.m03 = 0.0f; h.m13 = 0.0f; h.m23 = 0.0f; h.m33 = 1.0f; h.m34 = 0.0f; h.m35 = 0.0f; rhs.v3 = 0.0f; }
        if ((lockFlags & 16u) != 0u) { h.m04 = 0.0f; h.m14 = 0.0f; h.m24 = 0.0f; h.m34 = 0.0f; h.m44 = 1.0f; h.m45 = 0.0f; rhs.v4 = 0.0f; }
        if ((lockFlags & 32u) != 0u) { h.m05 = 0.0f; h.m15 = 0.0f; h.m25 = 0.0f; h.m35 = 0.0f; h.m45 = 0.0f; h.m55 = 1.0f; rhs.v5 = 0.0f; }
    }

    h.m00 += AVBD_EMBED_REG; const float df0 = max(1.0e-12f, 1.0e-7f * h.m00);
    h.m11 += AVBD_EMBED_REG; const float df1 = max(1.0e-12f, 1.0e-7f * h.m11);
    h.m22 += AVBD_EMBED_REG; const float df2 = max(1.0e-12f, 1.0e-7f * h.m22);
    h.m33 += AVBD_EMBED_REG; const float df3 = max(1.0e-12f, 1.0e-7f * h.m33);
    h.m44 += AVBD_EMBED_REG; const float df4 = max(1.0e-12f, 1.0e-7f * h.m44);
    h.m55 += AVBD_EMBED_REG; const float df5 = max(1.0e-12f, 1.0e-7f * h.m55);

    const float s0 = (h.m00 <= df0) ? df0 : h.m00;
    const float inv0 = 1.0f / sqrt(s0);
    const float u01 = h.m01 * inv0;
    const float u02 = h.m02 * inv0;
    const float u03 = h.m03 * inv0;
    const float u04 = h.m04 * inv0;
    const float u05 = h.m05 * inv0;

    const float d1 = h.m11 - u01 * u01;
    const float inv1 = 1.0f / sqrt((d1 <= df1) ? df1 : d1);
    const float u12 = (h.m12 - u01 * u02) * inv1;
    const float u13 = (h.m13 - u01 * u03) * inv1;
    const float u14 = (h.m14 - u01 * u04) * inv1;
    const float u15 = (h.m15 - u01 * u05) * inv1;

    const float d2 = h.m22 - u02 * u02 - u12 * u12;
    const float inv2 = 1.0f / sqrt((d2 <= df2) ? df2 : d2);
    const float u23 = (h.m23 - u02 * u03 - u12 * u13) * inv2;
    const float u24 = (h.m24 - u02 * u04 - u12 * u14) * inv2;
    const float u25 = (h.m25 - u02 * u05 - u12 * u15) * inv2;

    const float d3 = h.m33 - u03 * u03 - u13 * u13 - u23 * u23;
    const float inv3 = 1.0f / sqrt((d3 <= df3) ? df3 : d3);
    const float u34 = (h.m34 - u03 * u04 - u13 * u14 - u23 * u24) * inv3;
    const float u35 = (h.m35 - u03 * u05 - u13 * u15 - u23 * u25) * inv3;

    const float d4 = h.m44 - u04 * u04 - u14 * u14 - u24 * u24 - u34 * u34;
    const float inv4 = 1.0f / sqrt((d4 <= df4) ? df4 : d4);
    const float u45 = (h.m45 - u04 * u05 - u14 * u15 - u24 * u25 - u34 * u35) * inv4;

    const float d5 = h.m55 - u05 * u05 - u15 * u15 - u25 * u25 - u35 * u35 - u45 * u45;
    const float inv5 = 1.0f / sqrt((d5 <= df5) ? df5 : d5);

    const float y0 = rhs.v0 * inv0;
    const float y1 = (rhs.v1 - u01 * y0) * inv1;
    const float y2 = (rhs.v2 - u02 * y0 - u12 * y1) * inv2;
    const float y3 = (rhs.v3 - u03 * y0 - u13 * y1 - u23 * y2) * inv3;
    const float y4 = (rhs.v4 - u04 * y0 - u14 * y1 - u24 * y2 - u34 * y3) * inv4;
    const float y5 = (rhs.v5 - u05 * y0 - u15 * y1 - u25 * y2 - u35 * y3 - u45 * y4) * inv5;

    const float x5 = y5 * inv5;
    const float x4 = (y4 - u45 * x5) * inv4;
    const float x3 = (y3 - u34 * x4 - u35 * x5) * inv3;
    const float x2 = (y2 - u23 * x3 - u24 * x4 - u25 * x5) * inv2;
    const float x1 = (y1 - u12 * x2 - u13 * x3 - u14 * x4 - u15 * x5) * inv1;
    const float x0 = (y0 - u01 * x1 - u02 * x2 - u03 * x3 - u04 * x4 - u05 * x5) * inv0;

    xOut.v0 = x0; xOut.v1 = x1; xOut.v2 = x2; xOut.v3 = x3; xOut.v4 = x4; xOut.v5 = x5;
    return avbdIsFiniteF(x0) && avbdIsFiniteF(x1) && avbdIsFiniteF(x2) &&
           avbdIsFiniteF(x3) && avbdIsFiniteF(x4) && avbdIsFiniteF(x5);
}

float avbdEmbedScaledEndpointMobility(float invMass, PxgVec3 invInertia, PxgQuat qStart,
    PxgVec3 jLin, PxgVec3 jAng, float linScale, float angScale)
{
    if (!(invMass > 0.0f))
        return 0.0f;
    const PxgVec3 jAngLocal = pxgQuatRotateInv(qStart, jAng);
    return (invMass * linScale) * pxgDot(jLin, jLin) +
        angScale * (jAngLocal.x * jAngLocal.x * invInertia.x +
            jAngLocal.y * jAngLocal.y * invInertia.y +
            jAngLocal.z * jAngLocal.z * invInertia.z);
}

float avbdEmbedHardJointPenaltyCached(bool pointLock, float rowRho, float invMob,
    float pointMinMass, float pointMaxMass, float invH2, out float dualStep)
{
    if (pointLock && pointMaxMass > 0.0f)
    {
        const float massH2 = pointMinMass * invH2;
        dualStep = min(massH2, rowRho * (rowRho / (rowRho + massH2)));
        return max(rowRho, pointMaxMass * invH2);
    }
    const float pen = (invMob > 0.0f) ? max(rowRho, invMob * invH2) : rowRho;
    dualStep = pen;
    return pen;
}

uint avbdEmbedColorKeyFromDeg(uint b, uint deg)
{
    uint h = b * 0x9E3779B1u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (min(deg, 255u) << 24) | (h & 0x00FFFFFFu);
}

struct AvbdEmbedJointEvalCache
{
    PxgVec3 dPosA;
    PxgVec3 dRotA;
    PxgVec3 dPosB;
    PxgVec3 dRotB;
    PxgVec3 vPosA;
    PxgVec3 vRotA;
    PxgVec3 vPosB;
    PxgVec3 vRotB;
    PxgVec3 anchorDiff;
    PxgVec3 selfArm;
    PxgQuat qErrSelf;
    uint hasVel;
};

groupshared uint gAvbdEmbedShJ[128];
groupshared uint gAvbdEmbedShA[128];

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

uint pxgAtomicAdd(uint* p, uint v) { uint oldV = 0u; InterlockedAdd(*p, v, oldV); return oldV; }
uint pxgAtomicOr(uint* p, uint v) { uint oldV = 0u; InterlockedOr(*p, v, oldV); return oldV; }
uint pxgAtomicMin(uint* p, uint v) { uint oldV = 0u; InterlockedMin(*p, v, oldV); return oldV; }
uint pxgAtomicMax(uint* p, uint v) { uint oldV = 0u; InterlockedMax(*p, v, oldV); return oldV; }
uint pxgAtomicExch(uint* p, uint v) { uint oldV = 0u; InterlockedExchange(*p, v, oldV); return oldV; }
uint pxgAtomicCAS(uint* p, uint cmp, uint v) { uint oldV = 0u; InterlockedCompareExchange(*p, cmp, v, oldV); return oldV; }
void avbdAtomicAddF32Spv(uint* pBits, float v)
{
    uint oldBits = *pBits;
    while (true)
    {
        uint nextBits = asuint(asfloat(oldBits) + v);
        uint prevBits = 0u;
        InterlockedCompareExchange(*pBits, oldBits, nextBits, prevBits);
        if (prevBits == oldBits)
            return;
        oldBits = prevBits;
    }
}

// Exact x64 MSVC Host-ABI struct mirrors (verified via offsetof probe).
struct AvbdGpuLivePose
{
    PxgVec3 p;      // 0
    uint isDynamic; // 12
    PxgQuat q;      // 16
};                  // 32

struct AvbdGpuBodyPrimal
{
    PxgVec3 target;        // 0
    float massInvH2;       // 12
    PxgQuat rotationTarget;// 16
    float i00;             // 32
    float i11;             // 36
    float i22;             // 40
    uint lockFlags;        // 44
    float i01;             // 48
    float i02;             // 52
    float i12;             // 56
    float pad;             // 60
};                         // 64

struct AvbdGpuBodyCold
{
    PxgTransform startPose;  // 0  (28B)
    PxgVec3 velocity;        // 28 (12B)
    float invMass;           // 40 (4B)
    PxgVec3 angularVelocity; // 44 (12B)
    float maxContactImpulse; // 56 (4B)
    PxgVec3 invInertia;      // 60 (12B)
    uint lockFlags;          // 72 (4B)
    float limitLinDecay;     // 76 (4B) - 4B-aligned (avoids float4 16B alignment)
    float limitAngDecay;     // 80
    float limitLinSq;        // 84
    float limitAngSq;        // 88
    uint nodeIndex;          // 92
    uint isDynamic;          // 96
    uint hasContact;         // 100
    uint pairLane;           // 104
    uint reserved;           // 108
};                           // 112

struct AvbdGpuCounters
{
    uint words[16];
}; // 64

struct AvbdGpuRowPrimal
{
    PxgVec3 n;           // 0
    float normalBias;    // 12
    PxgVec3 t0;          // 16
    float tangentBias0;  // 28
    PxgVec3 normalArmA;  // 32
    float tangentBias1;  // 44
    PxgVec3 normalArmB;  // 48
    float friction;      // 60
    uint bodyA;          // 64
    uint bodyB;          // 68
    uint flags;          // 72
    float minForce;      // 76
    PxgVec3 tangentArmA;   // 80
    float slidingFriction; // 92
    PxgVec3 tangentArmB;   // 96
    float pad1;          // 108
    PxgVec3 fsSelfMass;  // 112
    uint pad2;           // 124
};                       // 128

struct AvbdGpuRowCold
{
    PxgVec3 detectionArm0; // 0
    PxgVec3 detectionArm1; // 12
    float offset;          // 24
    float normalC0;        // 28
    float restitution;     // 32
    uint edgeIndex;        // 36
    uint writebackIndex;   // 40
    uint fresh;            // 44
    uint nodeIndexA;       // 48
    uint nodeIndexB;       // 52
    uint partitionId;      // 56
    uint sphereMask;       // 60
    float sphereRadius0;   // 64
    float sphereRadius1;   // 68
    uint pad[2];           // 72..79
};                         // 80

struct AvbdGpuDual
{
    PxgVec3 force;   // 0
    uint stick;      // 12
    PxgVec3 penalty; // 16
    float pad;       // 28
};                   // 32

struct AvbdGpuVelNormalCoreRO
{
    PxgVec3 n;                 // 0
    float normalEffectiveMass; // 12
    float normalTarget;        // 16
    float maxNormalImpulse;    // 20
    float invMassA;            // 24
    float invMassB;            // 28
    uint bodyA;                // 32
    uint bodyB;                // 36
    uint flags;                // 40
    uint origRowIdx;           // 44
};                             // 48

struct AvbdGpuVelNormalAngRO
{
    PxgVec3 armA;   // 0
    PxgVec3 armB;   // 12
    PxgVec3 spin0A; // 24
    PxgVec3 spin0B; // 36
};                  // 48

struct AvbdGpuVelTangentRO
{
    PxgVec3 t0;             // 0
    float friction;         // 12
    PxgVec3 normalResponse; // 16
    float tangentStep;      // 28
    PxgVec3 tangentInverse; // 32
    float slidingFriction;  // 44
    PxgVec3 spin1A;         // 48
    PxgVec3 spin2A;         // 60
    PxgVec3 spin1B;         // 72
    PxgVec3 spin2B;         // 84
};                          // 96

struct AvbdGpuVelStateRW
{
    float normalImpulse;   // 0
    float tangentImpulse0; // 4
    float tangentImpulse1; // 8
    uint flags;            // 12
};                         // 16

struct AvbdGpuSpan
{
    uint x; // 0
    uint y; // 4
};          // 8

struct AvbdVelocityPair
{
    PxgVec3 linear;  // 0
    PxgVec3 angular; // 12
};                   // 24

struct AvbdGpuPatchMeta
{
    uint rowStart;             // 0
    uint rowCount;             // 4
    uint isDynamicPair;        // 8
    uint hasForceThreshold;    // 12
    uint bodyA;                // 16
    uint bodyB;                // 20
    uint partitionId;          // 24
    uint pad0;                 // 28
    uint64_t shapeInteraction; // 32
};                             // 40

struct AvbdGpuWarmEntry
{
    PxgVec3 detectionRA; // 0
    uint nodeA;          // 12
    PxgVec3 detectionRB; // 16
    uint nodeB;          // 28
    PxgVec3 rA;          // 32
    float dualForceX;    // 44
    PxgVec3 rB;          // 48
    float dualForceY;    // 60
    PxgVec3 dualPenalty; // 64
    float dualForceZ;    // 76
    uint packedAxes[3];  // 80..91 (snorm16 n[3] + t0[3])
    uint stick;          // 92
};                       // 96

struct AvbdContactManagerInput
{
    uint shapeRef0;          // 0
    uint shapeRef1;          // 4
    uint transformCacheRef0; // 8
    uint transformCacheRef1; // 12
};                           // 16

struct AvbdGpuShape
{
    uint pad0[10];             // 0..39
    uint type;                 // 40
    uint particleOrSoftbodyId; // 44
};                             // 48

struct AvbdCachedTransform
{
    PxgQuat q;  // 0
    PxgVec3 p;  // 16
    uint flags; // 28
};              // 32

struct AvbdGpuArtiProxy
{
    float respExact[21];    // 0
    float baseEffMass[21];  // 84
    float movEffMass[21];   // 168
    float effMassInvH2[21]; // 252
    float forceBias[6];     // 336
    float effScale;         // 360
    float baseInvMass;      // 364
    PxgVec3 baseInvInertia; // 368
    uint hasEffMass;        // 380
    PxgVec3 fsPos;          // 384
    uint applied;           // 396
    PxgQuat fsRot;          // 400
    PxgVec3 impLin;         // 416
    uint artiIndex;         // 428
    PxgVec3 impAng;         // 432
    uint linkIndex;         // 444
    PxgVec3 prevFsPos;      // 448
    float treeOmega;        // 460
    PxgQuat prevFsRot;      // 464
    PxgVec3 reqDp;          // 480
    uint pad1;              // 492
    PxgVec3 reqDth;         // 496
    uint pad2;              // 508
    PxgVec3 dJLin;          // 512
    uint loopCount;         // 524
    PxgVec3 dJAng;          // 528
    uint selfContactCount;  // 540
};                          // 544

struct AvbdGpuPreIntDesc
{
    PxgSolverBodyData* solverBodyDataPool;           // 0
    PxgSolverBodySleepData* solverBodySleepDataPool; // 8
    PxgSolverTxIData* solverTxIDataPool;             // 16
    PxgBodySim* bodySimPool;                         // 24
    PxgNodeIndex* islandNodeIndices;                 // 32
    PxgAlignedTransform* gTransforms;                // 40
    float4* gOutVelocityPool;                        // 48
    uint* solverBodyIndices;                         // 56
    AvbdGpuLivePose* livePoses;                      // 64
    AvbdGpuBodyPrimal* bodiesPrimal;                 // 72
    AvbdGpuBodyCold* bodiesCold;                     // 80
    uint* bodyRowCounts;                             // 88
    AvbdGpuCounters* counters;                       // 96
    uint* colorCounts;                               // 104
    uint* colorRoundCounts;                          // 112
    uint* velBodyHasStatic;                          // 120
    uint* edgeWarmCountCurr;                         // 128
    uint* edgeWarmClaimed;                           // 136
    uint offset;                                     // 144
    uint nbSolverBodies;                             // 148
    uint warmEdges;                                  // 152
    float dt;                                        // 156
    PxgVec3 gravity;                                 // 160
    uint pad;                                        // 172
};                                                   // 176

struct AvbdGpuCouplingRow
{
    PxgVec3 normal;        // 0
    float gap;             // 12
    PxgVec3 localNormal;   // 16
    float friction;        // 28
    PxgVec3 localAnchor;   // 32
    float rho;             // 44
    PxgVec3 startAnchor;   // 48
    uint body;             // 60
    PxgVec3 dual;          // 64
    uint flags;            // 76
    PxgVec3 femPoint;      // 80
    uint actorSlot;        // 92
    PxgVec3 femStartPoint; // 96
    uint arity;            // 108
    uint nodes[4];         // 112
    float weights[4];      // 128
    uint next[4];          // 144
    float rigidMobility;   // 160
    float femMobility;     // 164
    uint srcRowIdx;        // 168
    float rhoT;            // 172
};                         // 176

struct AvbdGpuFemAttachRow
{
    PxgVec3 dual;          // 0
    float rho;             // 12
    PxgVec3 p0;            // 16
    uint actor0;           // 28
    PxgVec3 p1;            // 32
    uint actor1;           // 44
    PxgVec3 normal;        // 48
    float gap;             // 60
    PxgVec3 p0Start;       // 64
    float friction;        // 76
    PxgVec3 p1Start;       // 80
    float rhoT;            // 92
    uint nodes0[4];        // 96
    float weights0[4];     // 112
    uint nodes1[4];        // 128
    float weights1[4];     // 144
    uint next0[4];         // 160
    uint next1[4];         // 176
    uint arity0;           // 192
    uint arity1;           // 196
    uint flags;            // 200
    float invW;            // 204
};                         // 208

struct AvbdCouplingCounters
{
    uint numRows;          // 0
    uint numDynamicRows;   // 4
    uint numFemAttachRows; // 8
    uint overflow;         // 12
};                         // 16

struct AvbdGpuParticleFemVertLoad
{
    float gx, gy, gz;      // 0..11
    float h00, h01, h02;   // 12..23
    float h11, h12, h22;   // 24..35
    float refX, refY, refZ;// 36..47
};                         // 48

struct AvbdGpuParticleContactRow
{
    PxgVec3 normal;        // 0..11
    float gap;             // 12
    PxgVec3 localAnchor;   // 16..27
    float rho;             // 28
    PxgVec3 dual;          // 32..43
    float friction;        // 44
    uint bodyId;           // 48
    uint particleIdx;      // 52
    uint sysAndFlags;      // 56: (particleSysId << 4) | (flags & 0xFu)
    float invMassP;        // 60
};                         // 64

struct AvbdGpuParticleRigidWrench
{
    float h[21];           // 0..83
    float rhs[6];          // 84..107
    uint count;            // 108
    PxgVec3 refP;          // 112..123
    uint pad0;             // 124
    PxgQuat refQ;          // 128..143
};                         // 144

struct AvbdGpuParticleFemContactRow
{
    PxgVec3 normal;        // 0..11
    float gap;             // 12
    PxgVec3 dual;          // 16..27
    float rho;             // 28
    float weights[3];      // 32..43 (w3 = 1 - w0 - w1 - w2)
    float friction;        // 44
    uint nodes[4];         // 48..63
    uint particleIdx;      // 64
    uint femVertBase;      // 68
    uint sysAndSlot;       // 72: (particleSysId << 16) | (actorSlot & 0xFFFFu)
    uint arityAndFlags;    // 76
};                         // 80

struct AvbdIterativeSolveData
{
    PxgBlockConstraintBatch* blockConstraintBatch; // 0
    AvbdGpuLivePose* livePoses;                    // 8
    AvbdGpuBodyPrimal* bodiesPrimal;               // 16
    AvbdGpuBodyCold* bodiesCold;                   // 24
    AvbdGpuRowPrimal* rowsPrimal;                  // 32
    AvbdGpuRowCold* rowsCold;                      // 40
    AvbdGpuDual* duals;                            // 48
    AvbdGpuVelNormalCoreRO* velNormalCoreRO;       // 56
    AvbdGpuVelNormalAngRO* velNormalAngRO;         // 64
    AvbdGpuVelTangentRO* velTangentRO;             // 72
    AvbdGpuVelStateRW* velStateRW;                 // 80
    AvbdGpuVelNormalCoreRO* velPackedNormalCoreRO; // 88
    AvbdGpuVelNormalAngRO* velPackedNormalAngRO;   // 96
    AvbdGpuVelTangentRO* velPackedTangentRO;       // 104
    AvbdGpuVelStateRW* velPackedStateRW;           // 112
    AvbdVelocityPair* velocities;                  // 120
    AvbdGpuPatchMeta* patchMeta;                   // 128
    uint* bodyRowCounts;                           // 136
    uint* bodyOffsets;                             // 144
    uint* bodyWriteCursors;                        // 152
    uint* bodyRowIndices;                          // 160
    uint* bodyColors;                              // 168
    uint* blockSums;                               // 176
    uint* blockContactCounts;                      // 184
    uint* contactBodies;                           // 192
    uint* colorCounts;                             // 200
    uint* colorRoundCounts;                        // 208
    uint* colorOffsets;                            // 216
    uint* colorCursors;                            // 224
    uint* colorBodies;                             // 232
    uint* overflowBodies;                          // 240
    uint* velBodyHasStatic;                        // 248
    uint* velStaticBodies;                         // 256
    AvbdGpuSpan* velStaticBodySpans;               // 264
    uint* velBodyEpoch;                            // 272
    uint* velPartPatchCounts;                      // 280
    uint* velPartRowCounts;                        // 288
    uint* velPartPatchOffsets;                     // 296
    uint* velPartSingleRowBases;                   // 304
    AvbdGpuSpan* velPartBases;                     // 312
    uint* velPartPatchCursors;                     // 320
    uint* velPartRowCursors;                       // 328
    AvbdGpuSpan* velPackedPatchSpans;              // 336
    uint* partitionBatchOffsets;                   // 344
    AvbdContactManagerInput* cmInputs;             // 352
    AvbdGpuShape* gpuShapes;                       // 360
    PxgNodeIndex* gpuShapeNodes;                   // 368
    AvbdCachedTransform* gpuTransformCache;        // 376
    uint* edgeWarmCountPrev;                       // 384
    uint* edgeWarmCountCurr;                       // 392
    uint* edgeWarmClaimed;                         // 400
    AvbdGpuWarmEntry* edgeWarmPrev;                // 408
    AvbdGpuWarmEntry* edgeWarmCurr;                // 416
    AvbdGpuCounters* counters;                     // 424
    PxgArticulationCoreDesc* artiCoreDesc;         // 432
    uint* artiLinkBase;                            // 440
    uint* artiActiveLinkOffsets;                   // 448
    uint* artiLinkOwner;                           // 456
    AvbdGpuArtiProxy* artiProxies;                 // 464
    uint* artiAnyScaleBoosted;                     // 472
    uint useFeatherstoneCoupling;                  // 480
    uint numRigidBodies;                           // 484
    uint totalBodies;                              // 488
    uint nbActiveArticulations;                    // 492
    uint totalArtiLinks;                           // 496
    uint totalArticulationCapacity;                // 500
    uint totalRigidContactBatches;                 // 504
    uint totalArtiContactBatches;                  // 508
    uint maxRows;                                  // 512
    uint numGpuCmInputs;                           // 516
    uint maxEdgeWarm;                              // 520
    uint maxForceBufferElems;                      // 524
    uint maxPatchMeta;                             // 528
    uint bodyOffset;                               // 532
    uint nbTruePartitions;                         // 536
    uint totalContactBatches;                      // 540
    uint maxPositionIterations;                    // 544
    float beta;                                    // 548
    float bounceThreshold;                         // 552
    float lengthScale;                             // 556
    AvbdGpuCouplingRow* softCouplingRows;          // 560
    AvbdGpuFemAttachRow* softFemAttachRows;        // 568
    AvbdCouplingCounters* softCouplingCounters;    // 576
    uint* softCouplingCounts;                      // 584
    uint* softCouplingOffsets;                     // 592
    uint* softCouplingCursors;                     // 600
    uint* softCouplingRowIds;                      // 608
    uint softCouplingCapacity;                     // 616
    uint softFemAttachCapacity;                    // 620
    AvbdGpuParticleContactRow* particleContactRows;    // 624
    AvbdGpuParticleRigidWrench* particleRigidWrenches; // 632
    uint* particleContactCount;                    // 640
    uint* particleDynContactCounter;               // 648
    uint particleContactCapacity;                  // 656
    uint padParticleEnd;                           // 660
    uint* overflowReport;                          // 664
    uint maxVelocityIterations;                    // 672
    uint maxPositionIterationsCap;                 // 676
    uint maxVelocityIterationsCap;                 // 680
    uint configFlags;                              // 684
    float penaltyScale;                            // 688
    float chebyshevRho;                            // 692
    float particleBoundaryStiffnessScale;          // 696
    float particleSplitImpulseThreshold;           // 700
    float particleVelocityFilterRatio;             // 704
    float particleVelocityFilterScale;             // 708
};                                                 // 712

struct PxgSolverSharedDescAvbd
{
    void* blockCurrentFrictionPatches;    // 0
    void* blockPreviousFrictionPatches;   // 8
    void* currentFrictionPatches;         // 16
    void* previousFrictionPatches;        // 24
    PxgBodySim* mBodySimBufferDeviceData; // 32
    PxgArticulation* articulations;       // 40
    void* articulationDeferredZ;          // 48
    uint* articulationDirty;              // 56
    void* articulationSlabMask;           // 64
    uint deltaOutOffset;                  // 72
    float dt;                             // 76
    float stepDt;                         // 80
    float invDtF32;                       // 84
    float stepInvDtF32;                   // 88
    float lengthScale;                    // 92
    AvbdIterativeSolveData iterativeData; // 96
};                                        // 808

struct AvbdJointWrench
{
    PxgVec3 force;  // 0
    PxgVec3 torque; // 12
};                  // 24

struct AvbdJointBody
{
    PxgVec3 p; // 0
    PxgQuat q; // 12
    PxgVec3 v; // 28
    PxgVec3 w; // 40
};             // 52

struct AvbdJointPartial
{
    PxgVec3 p[2];    // 0
    PxgQuat q[2];    // 24
    float lambda[6]; // 56
    float rho[6];    // 80
};                   // 104

struct AvbdJointState
{
    AvbdJointBody end[2]; // 0
    float lambda[6];      // 104
    float rho[6];         // 128
};                        // 152

struct AvbdJointWork
{
    uint solver[2];           // 0
    uint slot;                // 8
    uint wb;                  // 12
    uint locked;              // 16
    uint flags;               // 20
    float linBreakForce;      // 24
    float angBreakForce;      // 28
    float invMassScale[4];    // 32
    AvbdJointPartial partial; // 48
    AvbdJointState next;      // 152
    AvbdJointWrench reaction; // 304
};                            // 328

struct AvbdJointArtiHistory
{
    uint valid;                // 0
    uint revision;             // 4
    uint jointType;            // 8
    uint motionMask;           // 12
    float lambda[12];          // 16
    float rho[6];              // 64
    float prevUnwrappedPos[3]; // 88
    float pad;                 // 100
};                             // 104

struct AvbdJointHistory
{
    uint node[2];             // 0
    uint revision;            // 8
    uint mask;                // 12
    uint wb;                  // 16
    uint numRows;             // 20
    uint pointInitialized;    // 24
    uint pad;                 // 28
    PxgTransform anchor[2];   // 32 (56B)
    PxgVec3 pointLocalA;      // 88
    float padA;               // 100
    PxgVec3 pointLocalB;      // 104
    float padB;               // 116
    float lambda[12];         // 120
    float rho[12];            // 168
};                            // 216

struct AvbdGeneralJointRows
{
    PxgVec3 jLinA[12];       // 0
    PxgVec3 jAngA[12];       // 144
    PxgVec3 jLinB[12];       // 288
    PxgVec3 jAngB[12];       // 432
    float C[12];             // 576
    float C0[12];            // 624
    float lambda[12];        // 672
    float rho[12];           // 720
    float minLambda[12];     // 768
    float maxLambda[12];     // 816
    float driveK[12];        // 864
    float driveDOverDt[12];  // 912
    float driveVelTarget[12];// 960
    float articTarget[12];   // 1008
    float invMob[12];        // 1056
    PxgVec3 pLinA;           // 1104
    float pointMinMass;      // 1116
    PxgVec3 pLinB;           // 1120
    float pointMaxMass;      // 1132
    PxgQuat qLinA;           // 1136
    PxgQuat qLinB;           // 1152
    PxgVec3 body0WorldOffset;// 1168
    uint numRows;            // 1180
    PxgVec3 pointLocalA;     // 1184
    uint jointFlags;         // 1196
    PxgVec3 pointLocalB;     // 1200
    uint nextFsLoop;         // 1212
    uint rowFlagsPack[3];    // 1216 (12 uint8_t)
    uint articAxisPack[3];   // 1228 (12 uint8_t)
};                           // 1240

struct AvbdEmbeddedBody
{
    PxgTransform frameStartPose; // 0  (28B)
    PxgVec3 kinLinVel;           // 28 (12B)
    uint isKinematic;            // 40 (4B)
    PxgVec3 kinAngVel;           // 44 (12B)
    uint pad0;                   // 56 (4B)
    PxgMat33 sqrtInertia0;       // 60 (36B)
    PxgVec3 savedP;              // 96 (12B)
    uint pad1;                   // 108 (4B)
    PxgQuat savedQ;              // 112 (16B)
};                               // 128

struct AvbdEmbeddedJointExtra
{
    float origMinLambda[12];  // 0
    float origMaxLambda[12];  // 48
    float accumLambda[12];    // 96
    float prevDriveForce[12]; // 144
    float driveBaseForce[12]; // 192
    float substep0Lambda[12]; // 240
    float startC0[12];        // 288
    float savedC[12];         // 336
    float savedLambda[12];    // 384
    float savedRho[12];       // 432
    float savedDriveK[12];    // 480
    uint savedRowFlagsPack[3];// 528 (12 uint8_t)
    uint startC0ValidPack[3]; // 540 (12 uint8_t)
    PxgVec3 accumLinImpulse;  // 552
    uint substep0NbRows;      // 564
    PxgVec3 accumAngImpulse;  // 568
    uint substep0Captured;    // 580
    uint finiteSpring;        // 584
    uint pad[3];              // 588
    PxgVec3 armWorldA;        // 600
    uint armPad0;             // 612
    PxgVec3 armWorldB;        // 616
    uint armPad1;             // 628
};                            // 632

struct AvbdJointDeviceState
{
    uint mode;               // 0
    uint anyContact;         // 4
    uint anyShared;          // 8
    uint anyGeneral;         // 12
    uint numJointGroups;     // 16
    uint numGroups;          // 20
    uint numNets32;          // 24
    uint numNets128;         // 28
    uint numPorts;           // 32
    uint nextGroupCursor;    // 36
    uint numGenActiveBodies; // 40
    uint numGenColors;       // 44
    uint genOverflowCount;   // 48
    uint genAllPointLock;    // 52
    uint genHasHardJoint;    // 56
    uint genHasContact;      // 60
    uint genConvergedSweeps; // 64
    uint genStepConverged;   // 68
};                           // 72

struct AvbdJointProgram
{
    PxgPrePrepDesc* pre;               // 0
    AvbdJointWork* work;               // 8
    AvbdJointHistory* history;         // 16
    uint* status;                      // 24
    AvbdJointDeviceState* state;       // 32
    uint* bodyJointCount;              // 40
    uint* bodyJointIds;                // 48
    uint* bodyGroupId;                 // 56
    void* groups;                      // 64
    void* jointRows;                   // 72
    void* ports;                       // 80
    void* nets32;                      // 88
    void* nets128;                     // 96
    AvbdGeneralJointRows* genRows;     // 104
    Px1DConstraint* genScratch1d;      // 112
    AvbdJointArtiHistory* artiHistory; // 120
    uint* artiJointOwner;              // 128
    uint* genBodyJointOffsets;         // 136
    uint* genBodyJointCursors;         // 144
    uint* genBodyJointIds;             // 152
    uint* genActiveBodies;             // 160
    uint* genBodyColors;               // 168
    uint* genColorCounts;              // 176
    uint* genColorRoundCounts;         // 184
    uint* genColorOffsets;             // 192
    uint* genColorCursors;             // 200
    uint* genColorBodies;              // 208
    uint* genOverflowBodies;           // 216
    PxgVec3* genChebyPrevP;            // 224
    PxgVec3* genChebyPrevPrevP;        // 232
    PxgQuat* genChebyPrevQ;            // 240
    PxgQuat* genChebyPrevPrevQ;        // 248
    AvbdEmbeddedBody* embedBodies;     // 256
    AvbdEmbeddedJointExtra* embedExtra;// 264
    uint historySlots;                 // 272
    uint count;                        // 276
    uint rigidJointCount;              // 280
    uint staticCount;                  // 284
    uint artiExtJointCount;            // 288
    uint artiIntJointCount;            // 292
    uint totalRigidJoints;             // 296
    uint totalArtiJoints;              // 300
    uint maxArtiLinks;                 // 304
    uint totalArtiHistorySlots;        // 308
    uint nodes;                        // 312
    uint edges;                        // 316
    uint writebacks;                   // 320
    uint unsupported;                  // 324
    uint dense;                        // 328
    uint revision;                     // 332
    uint maxGroups;                    // 336
    uint maxPorts;                     // 340
    uint maxNets32;                    // 344
    uint maxNets128;                   // 348
    uint maxGenJointRefs;              // 352
    uint padTail;                      // 356
};                                     // 360

uint avbdPack3Get(uint pack[3], uint r)
{
    return (pack[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

void avbdPack3Set(inout uint pack[3], uint r, uint v)
{
    const uint shift = (r & 3u) * 8u;
    pack[r >> 2u] = (pack[r >> 2u] & ~(0xFFu << shift)) | ((v & 0xFFu) << shift);
}

uint avbdJrGetRowFlags(AvbdGeneralJointRows* jr, uint r)
{
    return (jr->rowFlagsPack[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

void avbdJrSetRowFlags(AvbdGeneralJointRows* jr, uint r, uint v)
{
    const uint shift = (r & 3u) * 8u;
    const uint w = jr->rowFlagsPack[r >> 2u];
    jr->rowFlagsPack[r >> 2u] = (w & ~(0xFFu << shift)) | ((v & 0xFFu) << shift);
}

uint avbdExGetSavedRowFlags(AvbdEmbeddedJointExtra* ex, uint r)
{
    return (ex->savedRowFlagsPack[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

void avbdExSetSavedRowFlags(AvbdEmbeddedJointExtra* ex, uint r, uint v)
{
    const uint shift = (r & 3u) * 8u;
    const uint w = ex->savedRowFlagsPack[r >> 2u];
    ex->savedRowFlagsPack[r >> 2u] = (w & ~(0xFFu << shift)) | ((v & 0xFFu) << shift);
}

uint avbdExGetStartC0Valid(AvbdEmbeddedJointExtra* ex, uint r)
{
    return (ex->startC0ValidPack[r >> 2u] >> ((r & 3u) * 8u)) & 0xFFu;
}

void avbdExSetStartC0Valid(AvbdEmbeddedJointExtra* ex, uint r, uint v)
{
    const uint shift = (r & 3u) * 8u;
    const uint w = ex->startC0ValidPack[r >> 2u];
    ex->startC0ValidPack[r >> 2u] = (w & ~(0xFFu << shift)) | ((v & 0xFFu) << shift);
}

float avbdEmbedComputeJointRowInvMobSpv(
    PxgVec3 jLinA, PxgVec3 jAngA, PxgVec3 jLinB, PxgVec3 jAngB,
    AvbdGpuBodyCold bcA, AvbdGpuBodyCold bcB, AvbdJointWork w)
{
    const float mobA = (bcA.isDynamic != 0u)
        ? avbdEmbedScaledEndpointMobility(bcA.invMass, bcA.invInertia, bcA.startPose.q,
            jLinA, jAngA, w.invMassScale[0], w.invMassScale[1])
        : 0.0f;
    const float mobB = (bcB.isDynamic != 0u)
        ? avbdEmbedScaledEndpointMobility(bcB.invMass, bcB.invInertia, bcB.startPose.q,
            jLinB, jAngB, w.invMassScale[2], w.invMassScale[3])
        : 0.0f;
    const float mob = mobA + mobB;
    return (avbdIsFiniteF(mob) && mob > 1.0e-12f) ? (1.0f / mob) : 0.0f;
}

void avbdEmbedFinalizeJointCacheSpv(AvbdGeneralJointRows* jr, AvbdJointWork w, AvbdGpuBodyCold* bodiesCold)
{
    const AvbdGpuBodyCold bcA = bodiesCold[w.solver[0]];
    const AvbdGpuBodyCold bcB = bodiesCold[w.solver[1]];
    const float invMassA = (bcA.isDynamic != 0u) ? (bcA.invMass * w.invMassScale[0]) : 0.0f;
    const float invMassB = (bcB.isDynamic != 0u) ? (bcB.invMass * w.invMassScale[2]) : 0.0f;
    float minM = PXG_MAX_F32;
    float maxM = 0.0f;
    if (invMassA > 0.0f)
    {
        const float m = 1.0f / invMassA;
        minM = min(minM, m);
        maxM = max(maxM, m);
    }
    if (invMassB > 0.0f)
    {
        const float m = 1.0f / invMassB;
        minM = min(minM, m);
        maxM = max(maxM, m);
    }
    jr->pointMinMass = (maxM > 0.0f) ? minM : 0.0f;
    jr->pointMaxMass = maxM;

    uint jFlags = 0u;
    const uint nRows = jr->numRows;
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = avbdJrGetRowFlags(jr, r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) != 0u)
        {
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                jFlags |= AVBD_GEN_JOINT_HAS_DRIVE;
            if ((rf & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                jFlags |= AVBD_GEN_JOINT_POINT_LOCK;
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

float avbdEmbedDrivePenaltyCachedSpv(AvbdGeneralJointRows* jr, uint r)
{
    float pen = jr->driveK[r] + jr->driveDOverDt[r];
    if (!(pen > 0.0f))
        return 0.0f;
    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_ACCEL_DRIVE) != 0u && jr->invMob[r] > 0.0f)
        pen *= jr->invMob[r];
    return pen;
}

float avbdEmbedDrivePenaltySpv(AvbdGeneralJointRows* jr, AvbdJointWork w, uint r,
    AvbdGpuBodyCold bcA, AvbdGpuBodyCold bcB)
{
    float pen = jr->driveK[r] + jr->driveDOverDt[r];
    if (!(pen > 0.0f))
        return 0.0f;
    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_ACCEL_DRIVE) != 0u)
    {
        const float mobA = (bcA.isDynamic != 0u)
            ? avbdEmbedScaledEndpointMobility(bcA.invMass, bcA.invInertia, bcA.startPose.q,
                jr->jLinA[r], jr->jAngA[r], w.invMassScale[0], w.invMassScale[1])
            : 0.0f;
        const float mobB = (bcB.isDynamic != 0u)
            ? avbdEmbedScaledEndpointMobility(bcB.invMass, bcB.invInertia, bcB.startPose.q,
                jr->jLinB[r], jr->jAngB[r], w.invMassScale[2], w.invMassScale[3])
            : 0.0f;
        const float mobility = mobA + mobB;
        if (avbdIsFiniteF(mobility) && mobility > 1.0e-12f)
            pen /= mobility;
    }
    return pen;
}

void avbdEmbedBuildJointEvalCacheSpv(
    AvbdGeneralJointRows* jr, AvbdJointWork w,
    AvbdGpuLivePose* poses, AvbdGpuBodyCold* bodiesCold,
    uint overrideBody, bool hasOverride, PxgTransform overridePose,
    bool needVelDelta, bool needSelfQErr,
    out AvbdEmbedJointEvalCache outJc)
{
    const uint bA = w.solver[0];
    const uint bB = w.solver[1];
    const bool staticA = (w.flags & AVBD_WORK_STATIC_A) != 0u;
    const bool staticB = (w.flags & AVBD_WORK_STATIC_B) != 0u;

    PxgTransform tA = avbdTransformIdentity();
    PxgTransform tB = avbdTransformIdentity();
    if (!staticA)
    {
        if (hasOverride && bA == overrideBody)
            tA = overridePose;
        else
        {
            const AvbdGpuLivePose lpA = poses[bA];
            tA.p = lpA.p;
            tA.q = lpA.q;
        }
    }
    if (!staticB)
    {
        if (hasOverride && bB == overrideBody)
            tB = overridePose;
        else
        {
            const AvbdGpuLivePose lpB = poses[bB];
            tB.p = lpB.p;
            tB.q = lpB.q;
        }
    }

    const uint jFlags = jr->jointFlags;
    if ((jFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u)
    {
        const PxgVec3 armA = staticA ? pxgVec3Zero() : pxgQuatRotate(tA.q, jr->pointLocalA);
        const PxgVec3 armB = staticB ? pxgVec3Zero() : pxgQuatRotate(tB.q, jr->pointLocalB);
        const PxgVec3 pA = staticA ? jr->pointLocalA : (tA.p + armA);
        const PxgVec3 pB = staticB ? jr->pointLocalB : (tB.p + armB);
        outJc.anchorDiff = pA - pB;
        outJc.selfArm = (bA == overrideBody) ? armA : armB;
    }
    else
    {
        outJc.anchorDiff = pxgVec3Zero();
        outJc.selfArm = pxgVec3Zero();
    }

    const bool purePointLock = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u) && ((jFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u);
    if (!purePointLock)
    {
        if (!staticA)
        {
            outJc.dPosA = tA.p - jr->pLinA;
            outJc.dRotA = avbdEmbedQuatDeltaApply(jr->qLinA, tA.q);
        }
        else
        {
            outJc.dPosA = pxgVec3Zero();
            outJc.dRotA = pxgVec3Zero();
        }
        if (!staticB)
        {
            outJc.dPosB = tB.p - jr->pLinB;
            outJc.dRotB = avbdEmbedQuatDeltaApply(jr->qLinB, tB.q);
        }
        else
        {
            outJc.dPosB = pxgVec3Zero();
            outJc.dRotB = pxgVec3Zero();
        }
    }
    else
    {
        outJc.dPosA = pxgVec3Zero();
        outJc.dRotA = pxgVec3Zero();
        outJc.dPosB = pxgVec3Zero();
        outJc.dRotB = pxgVec3Zero();
    }

    if (needSelfQErr && !purePointLock)
    {
        const bool isA = (bA == overrideBody);
        const PxgQuat qLin = isA ? jr->qLinA : jr->qLinB;
        const PxgQuat qCur = isA ? tA.q : tB.q;
        if (avbdQuatEqOrNeg(qLin, qCur))
            outJc.qErrSelf = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        else
        {
            PxgQuat err = qCur * pxgQuatConjugate(qLin);
            if (err.w < 0.0f)
                err = -err;
            outJc.qErrSelf = err;
        }
    }
    else
    {
        outJc.qErrSelf = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if (needVelDelta && (jFlags & AVBD_GEN_JOINT_HAS_DRIVE) != 0u)
    {
        outJc.hasVel = 1u;
        if (!staticA)
        {
            const AvbdGpuBodyCold bcA = bodiesCold[bA];
            outJc.vPosA = tA.p - bcA.startPose.p;
            outJc.vRotA = avbdEmbedQuatDeltaApply(bcA.startPose.q, tA.q);
        }
        else
        {
            outJc.vPosA = pxgVec3Zero();
            outJc.vRotA = pxgVec3Zero();
        }
        if (!staticB)
        {
            const AvbdGpuBodyCold bcB = bodiesCold[bB];
            outJc.vPosB = tB.p - bcB.startPose.p;
            outJc.vRotB = avbdEmbedQuatDeltaApply(bcB.startPose.q, tB.q);
        }
        else
        {
            outJc.vPosB = pxgVec3Zero();
            outJc.vRotB = pxgVec3Zero();
        }
    }
    else
    {
        outJc.hasVel = 0u;
        outJc.vPosA = pxgVec3Zero();
        outJc.vRotA = pxgVec3Zero();
        outJc.vPosB = pxgVec3Zero();
        outJc.vRotB = pxgVec3Zero();
    }
}

float avbdEmbedEvalRowCCachedSpv(AvbdGeneralJointRows* jr, AvbdEmbeddedJointExtra* ex,
    AvbdJointWork w, uint r, AvbdEmbedJointEvalCache jc)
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
        if (ex->finiteSpring != 0u && avbdExGetStartC0Valid(ex, r) != 0u)
        {
            return avbdEmbedFiniteSpringResidual(jr->driveK[r], jr->driveDOverDt[r],
                posC, ex->startC0[r], jr->driveVelTarget[r]);
        }
        float velC = -jr->driveVelTarget[r];
        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
            velC += pxgDot(jr->jLinA[r], jc.vPosA) + pxgDot(jr->jAngA[r], jc.vRotA);
        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
            velC += pxgDot(jr->jLinB[r], jc.vPosB) + pxgDot(jr->jAngB[r], jc.vRotB);
        return (jr->driveK[r] * posC + jr->driveDOverDt[r] * velC) / total;
    }
    return posC;
}

float avbdEmbedEvalRowCSpv(AvbdGeneralJointRows* jr, AvbdEmbeddedJointExtra* ex,
    AvbdJointWork w, uint r, AvbdGpuLivePose* poses, AvbdGpuBodyCold* bodiesCold)
{
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, bodiesCold,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), (ex->finiteSpring == 0u), false, jc);
    return avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
}

bool avbdEmbedRefreshJointSpv(AvbdJointProgram p, AvbdIterativeSolveData iter, uint jid,
    bool initFromHistory, bool beginSubstep, float h, float totalDt, bool isPgsMode)
{
    const AvbdJointWork w = p.work[jid];
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
    {
        jr->numRows = 0u;
        return true;
    }

    const uint bA = w.solver[0];
    const uint bB = w.solver[1];
    const float invH = (h > 0.0f) ? (1.0f / h) : 0.0f;
    const float invTotalDt = (totalDt > 0.0f) ? (1.0f / totalDt) : 0.0f;
    const bool hasHistSlot = (uint64_t(p.history) != 0ull) && (w.wb < p.historySlots);

    if ((w.flags & AVBD_WORK_CPU_PREPPED) != 0u)
    {
        PxgConstraintData* allCd = (PxgConstraintData*)(p.pre->constraintData);
        const PxgConstraintData cd = allCd[w.slot];
        Px1DConstraint* srcRows = (Px1DConstraint*)(p.pre->constraintRows);
        const uint4 meta = cd.mNumRows_Flags_StartIndex;
        const uint nbRows = min(meta.x, AVBD_EMBED_MAX_GEN_ROWS);
        const uint rowStart = meta.z;

        if (!initFromHistory)
        {
            if ((jr->jointFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u)
            {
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
                jr->body0WorldOffset = (w.flags & AVBD_WORK_STATIC_A) != 0u ? jr->pointLocalA : armA;
                ex->armWorldA = armA;
                ex->armWorldB = armB;
                const AvbdGpuBodyCold bcA = iter.bodiesCold[bA];
                const AvbdGpuBodyCold bcB = iter.bodiesCold[bB];
                const uint nRowsPL = jr->numRows;
                for (uint r = 0u; r < nRowsPL; ++r)
                {
                    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                    {
                        const PxgVec3 axis = jr->jLinA[r];
                        jr->jAngA[r] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
                        jr->jAngB[r] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
                        jr->C[r] = pxgDot(axis, diff);
                        jr->invMob[r] = avbdEmbedComputeJointRowInvMobSpv(
                            jr->jLinA[r], jr->jAngA[r], jr->jLinB[r], jr->jAngB[r], bcA, bcB, w);
                        if (!avbdIsFiniteF(jr->C[r]))
                            return false;
                    }
                }
            }
            const uint lim = min(jr->numRows, nbRows);
            for (uint r = 0u; r < lim; ++r)
            {
                const Px1DConstraint c1d = srcRows[rowStart + r];
                if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float k = max(c1d.mods0, 0.0f);
                    const float dOverH = max(c1d.mods1, 0.0f) * invH;
                    jr->driveK[r] = k;
                    jr->driveDOverDt[r] = dOverH;
                    jr->driveVelTarget[r] = c1d.velocityTarget * h;
                    jr->rho[r] = k + dOverH;
                    if (ex->finiteSpring != 0u && (beginSubstep || avbdExGetStartC0Valid(ex, r) == 0u))
                    {
                        float posC = jr->C[r];
                        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
                        {
                            const AvbdGpuLivePose lpA = iter.livePoses[bA];
                            posC += pxgDot(jr->jLinA[r], lpA.p - jr->pLinA);
                            posC += pxgDot(jr->jAngA[r], avbdEmbedQuatDeltaApply(jr->qLinA, lpA.q));
                        }
                        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
                        {
                            const AvbdGpuLivePose lpB = iter.livePoses[bB];
                            posC += pxgDot(jr->jLinB[r], lpB.p - jr->pLinB);
                            posC += pxgDot(jr->jAngB[r], avbdEmbedQuatDeltaApply(jr->qLinB, lpB.q));
                        }
                        ex->startC0[r] = posC;
                        avbdExSetStartC0Valid(ex, r, 1u);
                    }
                }
            }
            if (beginSubstep)
                avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
            return true;
        }

        const PxgTransform startA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : p.embedBodies[bA].frameStartPose;
        const PxgTransform startB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : p.embedBodies[bB].frameStartPose;
        const PxgVec3 rAWorld = pxgVec3(cd.mRaWorld_linBreakForceW.x, cd.mRaWorld_linBreakForceW.y, cd.mRaWorld_linBreakForceW.z);
        const PxgVec3 rBWorld = pxgVec3(cd.mRbWorld_angBreakForceW.x, cd.mRbWorld_angBreakForceW.y, cd.mRbWorld_angBreakForceW.z);
        const PxgVec3 localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? rAWorld : pxgQuatRotateInv(startA.q, rAWorld);
        const PxgVec3 localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
        const PxgVec3 startPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (startA.p + rAWorld);
        const PxgVec3 startPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (startB.p + rBWorld);
        const PxgVec3 startDiff = startPA - startPB;
        const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
        const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
        const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(startDiff, startDiff)));

        jr->pLinA = startA.p;
        jr->qLinA = startA.q;
        jr->pLinB = startB.p;
        jr->qLinB = startB.q;
        jr->pointLocalA = localA;
        jr->pointLocalB = localB;
        jr->body0WorldOffset = rAWorld;
        ex->armWorldA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : rAWorld;
        ex->armWorldB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : rBWorld;
        jr->numRows = nbRows;

        bool finiteSprings = (nbRows > 0u);
        uint pointLockMask = 0u;
        uint pointLockCount = 0u;
        PxgVec3 pointLockAxes[3];
        for (uint r = 0u; r < nbRows; ++r)
        {
            const Px1DConstraint c1d = srcRows[rowStart + r];
            finiteSprings = finiteSprings &&
                ((uint(c1d.flags) & PXG_1D_eSPRING) != 0u) &&
                (c1d.mods0 > 0.0f) &&
                (c1d.minImpulse < 0.0f) && (c1d.maxImpulse > 0.0f);
        }
        ex->finiteSpring = finiteSprings ? 1u : 0u;

        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        bool canWarm = false;
        if (hasHistSlot)
        {
            const AvbdJointHistory hist = p.history[w.wb];
            canWarm = (hist.wb == w.wb) && (hist.revision == p.revision) && (hist.numRows == nbRows) &&
                (hist.node[0] == nodeA) && (hist.node[1] == nodeB);
        }

        for (uint r = 0u; r < nbRows; ++r)
        {
            const Px1DConstraint c1d = srcRows[rowStart + r];
            const uint c1dFlags = uint(c1d.flags);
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
            if ((c1dFlags & PXG_1D_eOUTPUT_FORCE) != 0u)
                rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

            float lam = 0.0f;
            float rho = AVBD_EMBED_RHO_INIT;
            ex->accumLambda[r] = 0.0f;
            ex->prevDriveForce[r] = 0.0f;
            ex->driveBaseForce[r] = 0.0f;
            ex->startC0[r] = c1d.geometricError;
            avbdExSetStartC0Valid(ex, r, finiteSprings ? 1u : 0u);

            if ((c1dFlags & PXG_1D_eSPRING) != 0u)
            {
                rFlags |= AVBD_GEN_ROW_DRIVE;
                const float k = max(c1d.mods0, 0.0f);
                const float dOverH = max(c1d.mods1, 0.0f) * invH;
                jr->driveK[r] = k;
                jr->driveDOverDt[r] = dOverH;
                jr->driveVelTarget[r] = c1d.velocityTarget * h;
                if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u)
                    rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
                if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
                {
                    maxL = min(maxL, 0.0f);
                    rFlags |= AVBD_GEN_ROW_UNILATERAL;
                }
                else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && invTotalDt > 0.0f)
                {
                    minL *= invTotalDt;
                    maxL *= invTotalDt;
                }
                rho = k + dOverH;
                if (!(rho > 0.0f))
                    rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            }
            else
            {
                jr->driveK[r] = 0.0f;
                jr->driveDOverDt[r] = 0.0f;
                jr->driveVelTarget[r] = 0.0f;
                if (canWarm)
                {
                    const AvbdJointHistory hist = p.history[w.wb];
                    lam = 0.0f;
                    rho = clamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                lam = clamp(lam, minL, maxL);

                const PxgVec3 linDiff = c1d.linear0 - c1d.linear1;
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) == 0u &&
                    c1d.velocityTarget == 0.0f &&
                    abs(pxgDot(c1d.linear0, c1d.linear0) - 1.0f) < 1.0e-3f &&
                    pxgDot(linDiff, linDiff) < 1.0e-6f)
                {
                    const PxgVec3 dAngA = c1d.angular0 - pxgCross(rAWorld, c1d.linear0);
                    const PxgVec3 dAngB = c1d.angular1 - pxgCross(rBWorld, c1d.linear1);
                    const bool okA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) || (sqrt(pxgDot(dAngA, dAngA)) <= angTolA);
                    const bool okB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) || (sqrt(pxgDot(dAngB, dAngB)) <= angTolB);
                    if (okA && okB && abs(c1d.geometricError - pxgDot(c1d.linear0, startDiff)) <= errTol)
                    {
                        if (pointLockCount < 3u)
                            pointLockAxes[pointLockCount] = c1d.linear0;
                        ++pointLockCount;
                        pointLockMask |= (1u << r);
                    }
                }
            }

            ex->origMinLambda[r] = minL;
            ex->origMaxLambda[r] = maxL;
            jr->minLambda[r] = minL;
            jr->maxLambda[r] = maxL;
            jr->lambda[r] = lam;
            jr->rho[r] = rho;
            avbdJrSetRowFlags(jr, r, rFlags);

            if (!avbdIsFiniteV3(jr->jLinA[r]) || !avbdIsFiniteV3(jr->jAngA[r]) ||
                !avbdIsFiniteV3(jr->jLinB[r]) || !avbdIsFiniteV3(jr->jAngB[r]) || !avbdIsFiniteF(jr->C[r]))
                return false;
        }
        if (pointLockCount == 3u &&
            abs(pxgDot(pointLockAxes[0], pointLockAxes[1])) < 1.0e-2f &&
            abs(pxgDot(pointLockAxes[0], pointLockAxes[2])) < 1.0e-2f &&
            abs(pxgDot(pointLockAxes[1], pointLockAxes[2])) < 1.0e-2f)
        {
            for (uint r = 0u; r < nbRows; ++r)
            {
                if ((pointLockMask & (1u << r)) != 0u)
                    avbdJrSetRowFlags(jr, r, avbdJrGetRowFlags(jr, r) | AVBD_GEN_ROW_POINT_LOCK);
            }
        }
        avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
        return true;
    }

    // GPU-prepped D6 rigid joint.
    PxgD6JointData* allD6 = (PxgD6JointData*)(p.pre->rigidJointData);
    const PxgD6JointData j = allD6[w.slot];
    const AvbdGpuLivePose lpA = iter.livePoses[bA];
    const AvbdGpuLivePose lpB = iter.livePoses[bB];
    PxgTransform poseA = avbdTransformIdentity();
    PxgTransform poseB = avbdTransformIdentity();
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u) { poseA.p = lpA.p; poseA.q = lpA.q; }
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u) { poseB.p = lpB.p; poseB.q = lpB.q; }

    PxgTransform c2b0; c2b0.q = j.c2b[0].q; c2b0.p = j.c2b[0].p;
    PxgTransform c2b1; c2b1.q = j.c2b[1].q; c2b1.p = j.c2b[1].p;
    if (!avbdTransformIsValid(c2b0) || !avbdTransformIsValid(c2b1) ||
        !avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
        return false;

    jr->pLinA = poseA.p;
    jr->qLinA = poseA.q;
    jr->pLinB = poseB.p;
    jr->qLinB = poseB.q;

    if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u)
    {
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        bool warm = false;
        if (initFromHistory && hasHistSlot)
        {
            const AvbdJointHistory hist = p.history[w.wb];
            warm = (hist.mask == j.locked) && (hist.revision == p.revision) &&
                (hist.wb == w.wb) && (hist.numRows == 3u) &&
                (hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
                avbdVec3Eq(hist.anchor[0].p, c2b0.p) && avbdQuatEq(hist.anchor[0].q, c2b0.q) &&
                avbdVec3Eq(hist.anchor[1].p, c2b1.p) && avbdQuatEq(hist.anchor[1].q, c2b1.q);
        }

        jr->pointLocalA = c2b0.p;
        jr->pointLocalB = c2b1.p;
        const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, c2b0.p);
        const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, c2b1.p);
        const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : (poseA.p + armA);
        const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? c2b1.p : (poseB.p + armB);
        const PxgVec3 diff = pA - pB;
        jr->body0WorldOffset = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : armA;
        ex->armWorldA = armA;
        ex->armWorldB = armB;
        jr->numRows = 3u;
        ex->finiteSpring = 0u;

        for (uint r = 0u; r < 3u; ++r)
        {
            const PxgVec3 axis = pxgVec3(r == 0u ? 1.0f : 0.0f, r == 1u ? 1.0f : 0.0f, r == 2u ? 1.0f : 0.0f);
            jr->jLinA[r] = axis;
            jr->jLinB[r] = -axis;
            jr->jAngA[r] = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgCross(armA, axis);
            jr->jAngB[r] = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgCross(armB, -axis);
            const float dr = avbdVec3Comp(diff, r);
            jr->C[r] = dr;
            jr->C0[r] = dr;
            ex->origMinLambda[r] = -PXG_MAX_F32;
            ex->origMaxLambda[r] = PXG_MAX_F32;
            jr->minLambda[r] = -PXG_MAX_F32;
            jr->maxLambda[r] = PXG_MAX_F32;
            jr->driveK[r] = 0.0f;
            jr->driveDOverDt[r] = 0.0f;
            jr->driveVelTarget[r] = 0.0f;
            avbdJrSetRowFlags(jr, r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | AVBD_GEN_ROW_OUTPUT_FORCE);
            if (initFromHistory)
            {
                jr->lambda[r] = 0.0f;
                jr->rho[r] = warm
                    ? clamp(p.history[w.wb].rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX)
                    : AVBD_EMBED_RHO_INIT;
                ex->accumLambda[r] = 0.0f;
                ex->prevDriveForce[r] = 0.0f;
                ex->driveBaseForce[r] = 0.0f;
            }
            if (!avbdIsFiniteF(dr))
                return false;
        }
        avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
        return true;
    }

    const uint oldNbRows = initFromHistory ? 0u : jr->numRows;
    PxgVec3 oldJLinA[12];
    PxgVec3 oldJAngA[12];
    float oldLam[12];
    float oldRho[12];
    float oldAccum[12];
    float oldPrevDrive[12];
    float oldDriveBase[12];
    float oldStartC0[12];
    uint oldRowFlags[12];
    uint oldStartC0Valid[12];
    uint oldUsed[12];

    for (uint r = 0u; r < oldNbRows; ++r)
    {
        oldJLinA[r] = jr->jLinA[r];
        oldJAngA[r] = jr->jAngA[r];
        oldLam[r] = jr->lambda[r];
        oldRho[r] = jr->rho[r];
        oldAccum[r] = ex->accumLambda[r];
        oldPrevDrive[r] = ex->prevDriveForce[r];
        oldDriveBase[r] = ex->driveBaseForce[r];
        oldStartC0[r] = ex->startC0[r];
        oldRowFlags[r] = avbdJrGetRowFlags(jr, r);
        oldStartC0Valid[r] = avbdExGetStartC0Valid(ex, r);
        oldUsed[r] = 0u;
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
    ex->armWorldA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : (cA2w - poseA.p);
    ex->armWorldB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : (cB2w - poseB.p);
    jr->numRows = nbRows;

    bool finiteSprings = (nbRows > 0u);
    for (uint r = 0u; r < nbRows; ++r)
    {
        finiteSprings = finiteSprings &&
            ((uint(rows1d[r].flags) & PXG_1D_eSPRING) != 0u) &&
            (rows1d[r].mods0 > 0.0f) &&
            (rows1d[r].minImpulse < 0.0f) && (rows1d[r].maxImpulse > 0.0f);
    }
    ex->finiteSpring = finiteSprings ? 1u : 0u;

    bool canHistWarm = false;
    uint histCount = 0u;
    if (initFromHistory && hasHistSlot)
    {
        const AvbdJointHistory hist = p.history[w.wb];
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bA].nodeIndex;
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : iter.bodiesCold[bB].nodeIndex;
        canHistWarm = (hist.mask == j.locked) && (hist.revision == p.revision) && (hist.wb == w.wb) &&
            (hist.node[0] == nodeA) && (hist.node[1] == nodeB) &&
            avbdVec3Eq(hist.anchor[0].p, c2b0.p) && avbdQuatEq(hist.anchor[0].q, c2b0.q) &&
            avbdVec3Eq(hist.anchor[1].p, c2b1.p) && avbdQuatEq(hist.anchor[1].q, c2b1.q);
        histCount = hist.numRows;
    }
    const uint lockedCount = countbits(j.locked & 0x3fu);
    const bool histExact = canHistWarm && (histCount == nbRows);
    const bool histTail = canHistWarm && !histExact && (lockedCount > 0u) && (histCount >= lockedCount) && (nbRows >= lockedCount);

    const bool exactCountMatch = (!initFromHistory) && (nbRows == oldNbRows);
    const uint kindMask = AVBD_GEN_ROW_DRIVE | AVBD_GEN_ROW_UNILATERAL;

    for (uint r = 0u; r < nbRows; ++r)
    {
        const Px1DConstraint c1d = rows1d[r];
        const uint c1dFlags = uint(c1d.flags);
        jr->jLinA[r] = c1d.linear0;
        jr->jAngA[r] = c1d.angular0;
        jr->jLinB[r] = -c1d.linear1;
        jr->jAngB[r] = -c1d.angular1;
        jr->C[r] = c1d.geometricError;
        if (initFromHistory)
            jr->C0[r] = c1d.geometricError;

        float minL = -c1d.maxImpulse;
        float maxL = -c1d.minImpulse;
        const bool isDrive = (c1dFlags & PXG_1D_eSPRING) != 0u;
        bool isUnilateral = (c1d.minImpulse >= 0.0f && c1d.maxImpulse > 0.0f) ||
            (!isDrive && c1d.minImpulse < 0.0f && c1d.maxImpulse <= 0.0f);
        if (isDrive && (c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
        {
            maxL = min(maxL, 0.0f);
            isUnilateral = true;
        }

        uint rFlags = AVBD_GEN_ROW_ACTIVE;
        if (isDrive) rFlags |= AVBD_GEN_ROW_DRIVE;
        if (isUnilateral) rFlags |= AVBD_GEN_ROW_UNILATERAL;
        if ((c1dFlags & PXG_1D_eOUTPUT_FORCE) != 0u) rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

        uint matchIdx = AVBD_EMBED_MAX_U32;
        if (!initFromHistory && oldNbRows > 0u)
        {
            const uint newKind = rFlags & kindMask;
            if (exactCountMatch && oldUsed[r] == 0u && ((oldRowFlags[r] & kindMask) == newKind))
            {
                matchIdx = r;
            }
            else
            {
                const float newNormSq = pxgDot(jr->jLinA[r], jr->jLinA[r]) + pxgDot(jr->jAngA[r], jr->jAngA[r]);
                float bestScore = 0.85f;
                for (uint k = 0u; k < oldNbRows; ++k)
                {
                    if (oldUsed[k] != 0u || ((oldRowFlags[k] & kindMask) != newKind))
                        continue;
                    const float oldNormSq = pxgDot(oldJLinA[k], oldJLinA[k]) + pxgDot(oldJAngA[k], oldJAngA[k]);
                    if (newNormSq > 1.0e-12f && oldNormSq > 1.0e-12f)
                    {
                        const float cosSim = (pxgDot(jr->jLinA[r], oldJLinA[k]) + pxgDot(jr->jAngA[r], oldJAngA[k])) /
                            sqrt(newNormSq * oldNormSq);
                        if (cosSim > bestScore)
                        {
                            bestScore = cosSim;
                            matchIdx = k;
                        }
                    }
                }
            }
            if (matchIdx != AVBD_EMBED_MAX_U32)
                oldUsed[matchIdx] = 1u;
        }

        float lam = 0.0f;
        float rho = AVBD_EMBED_RHO_INIT;
        if (isDrive)
        {
            const float k = max(c1d.mods0, 0.0f);
            const float dOverH = max(c1d.mods1, 0.0f) * invH;
            jr->driveK[r] = k;
            jr->driveDOverDt[r] = dOverH;
            jr->driveVelTarget[r] = c1d.velocityTarget * h;
            if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u)
                rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) != 0u &&
                (w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && invTotalDt > 0.0f)
            {
                minL *= invTotalDt;
                maxL *= invTotalDt;
            }
            ex->origMinLambda[r] = minL;
            ex->origMaxLambda[r] = maxL;
            jr->minLambda[r] = minL;
            jr->maxLambda[r] = maxL;
            lam = 0.0f;
            rho = k + dOverH;
            if (!(rho > 0.0f))
                rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            ex->accumLambda[r] = 0.0f;
            ex->prevDriveForce[r] = (matchIdx != AVBD_EMBED_MAX_U32) ? oldPrevDrive[matchIdx] : 0.0f;
            ex->driveBaseForce[r] = (matchIdx != AVBD_EMBED_MAX_U32) ? oldDriveBase[matchIdx] : 0.0f;
            if (finiteSprings)
            {
                if (beginSubstep || matchIdx == AVBD_EMBED_MAX_U32 || oldStartC0Valid[matchIdx] == 0u)
                {
                    ex->startC0[r] = c1d.geometricError;
                    avbdExSetStartC0Valid(ex, r, 1u);
                }
                else
                {
                    ex->startC0[r] = oldStartC0[matchIdx];
                    avbdExSetStartC0Valid(ex, r, 1u);
                }
            }
            else
            {
                ex->startC0[r] = 0.0f;
                avbdExSetStartC0Valid(ex, r, 0u);
            }
        }
        else
        {
            jr->driveK[r] = 0.0f;
            jr->driveDOverDt[r] = 0.0f;
            jr->driveVelTarget[r] = 0.0f;
            ex->origMinLambda[r] = minL;
            ex->origMaxLambda[r] = maxL;
            ex->prevDriveForce[r] = 0.0f;
            ex->driveBaseForce[r] = 0.0f;
            ex->startC0[r] = 0.0f;
            avbdExSetStartC0Valid(ex, r, 0u);

            if (initFromHistory)
            {
                ex->accumLambda[r] = 0.0f;
                if (histExact)
                {
                    const AvbdJointHistory hist = p.history[w.wb];
                    lam = 0.0f;
                    rho = clamp(hist.rho[r] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                else if (histTail && r >= (nbRows - lockedCount))
                {
                    const AvbdJointHistory hist = p.history[w.wb];
                    const uint oldIdx = (histCount - lockedCount) + (r - (nbRows - lockedCount));
                    lam = 0.0f;
                    rho = clamp(hist.rho[oldIdx] * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                jr->minLambda[r] = minL;
                jr->maxLambda[r] = maxL;
                lam = clamp(lam, minL, maxL);
            }
            else if (matchIdx != AVBD_EMBED_MAX_U32)
            {
                const float acc = oldAccum[matchIdx];
                ex->accumLambda[r] = acc;
                if (isPgsMode)
                {
                    jr->minLambda[r] = (minL <= -PXG_MAX_F32 * 0.5f) ? minL : (minL - acc);
                    jr->maxLambda[r] = (maxL >= PXG_MAX_F32 * 0.5f) ? maxL : (maxL - acc);
                }
                else
                {
                    jr->minLambda[r] = minL;
                    jr->maxLambda[r] = maxL;
                }
                lam = clamp(oldLam[matchIdx], jr->minLambda[r], jr->maxLambda[r]);
                rho = clamp(oldRho[matchIdx], AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
            }
            else
            {
                ex->accumLambda[r] = 0.0f;
                jr->minLambda[r] = minL;
                jr->maxLambda[r] = maxL;
                lam = 0.0f;
                rho = AVBD_EMBED_RHO_INIT;
            }
        }

        jr->lambda[r] = lam;
        jr->rho[r] = rho;
        avbdJrSetRowFlags(jr, r, rFlags);

        if (!avbdIsFiniteV3(jr->jLinA[r]) || !avbdIsFiniteV3(jr->jAngA[r]) ||
            !avbdIsFiniteV3(jr->jLinB[r]) || !avbdIsFiniteV3(jr->jAngB[r]) || !avbdIsFiniteF(jr->C[r]))
            return false;
    }
    avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
    return true;
}

float avbdEmbedEvalBodyScalarEnergySpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter,
    uint b, uint jBegin, uint jEnd,
    AvbdGpuBodyPrimal bp, PxgMat33 inertiaF, PxgQuat qTargetF,
    PxgTransform cand, AvbdGpuLivePose* poses, float invH2)
{
    const PxgVec3 dp = cand.p - bp.target;
    float energy = 0.5f * bp.massInvH2 * pxgDot(dp, dp) +
        avbdEmbedRotationInertialPotential(qTargetF, cand.q, inertiaF).energy;

    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = p.genBodyJointIds[slot];
        const AvbdJointWork w = p.work[jid];
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
        const bool isA = (w.solver[0] == b);
        const float scale = isA ? w.invMassScale[0] : w.invMassScale[2];
        const uint nRows = jr->numRows;
        if (!(scale > 0.0f) || nRows == 0u)
            continue;
        AvbdEmbedJointEvalCache jc;
        avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold, b, true, cand,
            (ex->finiteSpring == 0u), false, jc);
        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rFlags = avbdJrGetRowFlags(jr, r);
            if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
            if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedSpv(jr, r);
                if (drivePen > 0.0f)
                {
                    energy += scale * (avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f,
                        jr->minLambda[r], jr->maxLambda[r]) - ex->driveBaseForce[r] * C);
                }
            }
            else
            {
                float dummyDual = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(false, jr->rho[r],
                    jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dummyDual);
                energy += scale * avbdEmbedBoundedRowEnergy(C, hardPen, jr->lambda[r],
                    jr->minLambda[r], jr->maxLambda[r]);
            }
        }
    }
    return energy;
}

bool avbdEmbedSolveBodyPrimalSpv(
    AvbdJointProgram p, AvbdIterativeSolveData iter,
    uint b, AvbdGpuLivePose* poses, float invH2, float checkTol, bool doLineSearch, uint convBit = 1u)
{
    const AvbdGpuLivePose lp = poses[b];
    if (lp.isDynamic == 0u)
        return true;

    const uint jBegin = p.genBodyJointOffsets[b];
    const uint jEnd = p.genBodyJointOffsets[b + 1u];
    if (jBegin == jEnd)
        return true;

    const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[b];
    PxgTransform pose;
    pose.p = lp.p;
    pose.q = lp.q;

    const PxgMat33 inertiaF = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));
    const PxgQuat qTargetF = bp.rotationTarget;
    const AvbdEmbedRotPotential rotation = avbdEmbedRotationInertialPotential(qTargetF, pose.q, inertiaF);

    float h[21];
    for (uint idx = 0u; idx < 21u; ++idx)
        h[idx] = 0.0f;
    float rhs[6];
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

    bool scalarObjective = doLineSearch;
    bool anyNonlinearOrBound = false;
    float initialEnergy = doLineSearch ? (0.5f * massInvH2F * pxgDot(dp0, dp0) + rotation.energy) : 0.0f;

    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = p.genBodyJointIds[slot];
        const AvbdJointWork w = p.work[jid];
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
        const bool isA = (w.solver[0] == b);
        const float linScale = isA ? w.invMassScale[0] : w.invMassScale[2];
        const float angScale = isA ? w.invMassScale[1] : w.invMassScale[3];
        const uint nRows = jr->numRows;
        if ((linScale <= 0.0f && angScale <= 0.0f) || nRows == 0u)
            continue;
        if (linScale != angScale)
            scalarObjective = false;
        const float crossScale = (linScale == angScale) ? linScale : sqrt(linScale * angScale);

        const float rhsPrev0 = rhs[0], rhsPrev1 = rhs[1], rhsPrev2 = rhs[2];
        AvbdEmbedJointEvalCache jc;
        avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold, b, true, pose,
            (ex->finiteSpring == 0u), true, jc);
        const float qErrW = jc.qErrSelf.w;
        const PxgVec3 qErrV = pxgVec3(jc.qErrSelf.x, jc.qErrSelf.y, jc.qErrSelf.z);

        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rFlags = avbdJrGetRowFlags(jr, r);
            if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;

            const PxgVec3 jLin = isA ? jr->jLinA[r] : jr->jLinB[r];
            PxgVec3 jAng;
            if ((rFlags & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                jAng = pxgCross(jc.selfArm, jLin);
            else
            {
                const PxgVec3 rawJAng = isA ? jr->jAngA[r] : jr->jAngB[r];
                jAng = rawJAng * qErrW + pxgCross(qErrV, rawJAng);
            }

            const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
            float f = 0.0f;
            float pen = 0.0f;
            if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedSpv(jr, r);
                if (!(drivePen > 0.0f))
                    continue;
                const float raw = drivePen * C;
                const float minL = jr->minLambda[r];
                const float maxL = jr->maxLambda[r];
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL)
                    anyNonlinearOrBound = true;
                f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
                pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
                if (scalarObjective)
                    initialEnergy += linScale * (avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL) - ex->driveBaseForce[r] * C);
                f -= ex->driveBaseForce[r];
            }
            else
            {
                float dummyDual = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(false, jr->rho[r],
                    jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dummyDual);
                const float raw = jr->lambda[r] + hardPen * C;
                const float minL = jr->minLambda[r];
                const float maxL = jr->maxLambda[r];
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL)
                    anyNonlinearOrBound = true;
                f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
                pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
                if (scalarObjective)
                    initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, hardPen, jr->lambda[r], minL, maxL);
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

        if (angScale > 0.0f && linScale > 0.0f)
        {
            const float fScale = angScale / linScale;
            const PxgVec3 armW = ((jr->jointFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u) ? jc.selfArm : (isA ? ex->armWorldA : ex->armWorldB);
            avbdAddGeometricStiffness3x3(
                (rhsPrev0 - rhs[0]) * fScale,
                (rhsPrev1 - rhs[1]) * fScale,
                (rhsPrev2 - rhs[2]) * fScale,
                armW.x, armW.y, armW.z,
                h[avbdSymIdx(3u, 3u)], h[avbdSymIdx(3u, 4u)], h[avbdSymIdx(3u, 5u)],
                h[avbdSymIdx(4u, 4u)], h[avbdSymIdx(4u, 5u)], h[avbdSymIdx(5u, 5u)]);
        }
    }

    const float grad[6] = { -rhs[0], -rhs[1], -rhs[2], -rhs[3], -rhs[4], -rhs[5] };
    float x[6];
    if (!avbdEmbedLdlt6(h, rhs, bp.lockFlags, x))
        return false;

    PxgVec3 dp = pxgVec3(x[0], x[1], x[2]);
    PxgVec3 dth = pxgVec3(x[3], x[4], x[5]);
    const float angMag = sqrt(pxgDot(dth, dth));
    const float linMag = sqrt(pxgDot(dp, dp));
    float stepSc = 1.0f;
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
        stepSc = min(stepSc, AVBD_EMBED_MAX_ROT_STEP / angMag);
    const float maxLin = AVBD_EMBED_MAX_LIN_STEP * max(iter.lengthScale, 1.0e-3f);
    if (linMag > maxLin)
        stepSc = min(stepSc, maxLin / linMag);
    if (stepSc < 1.0f)
    {
        dp = dp * stepSc;
        dth = dth * stepSc;
    }

    const bool fastQuadraticAccept = !anyNonlinearOrBound && angMag <= 0.005f &&
        pxgDot(dp, dp) <= (1.0e-6f * iter.lengthScale * iter.lengthScale);
    if (scalarObjective && !fastQuadraticAccept)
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
                const float trialEnergy = avbdEmbedEvalBodyScalarEnergySpv(p, iter, b, jBegin, jEnd,
                    bp, inertiaF, qTargetF, cand, poses, invH2);
                if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
                {
                    if (checkTol > 0.0f)
                    {
                        if (sqrt(pxgDot(accDp, accDp)) > checkTol || sqrt(pxgDot(accDth, accDth)) * iter.lengthScale > checkTol)
                        {
                            uint oldV = 0u;
                            InterlockedOr(((uint*)(&p.state->genStepConverged))[0], convBit, oldV);
                        }
                    }
                    poses[b].p = cand.p;
                    poses[b].q = cand.q;
                    return true;
                }
            }
            fraction *= 0.5f;
        }
        return true;
    }

    const PxgTransform origPose = pose;
    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    if (checkTol > 0.0f)
    {
        const PxgVec3 linD = pose.p - origPose.p;
        const PxgVec3 angD = avbdEmbedAcceptedRotDisp(origPose.q, pose.q);
        const float linStep = sqrt(pxgDot(linD, linD));
        const float angStep = sqrt(pxgDot(angD, angD)) * iter.lengthScale;
        if (linStep > checkTol || angStep > checkTol)
        {
            uint oldV = 0u;
            InterlockedOr(((uint*)(&p.state->genStepConverged))[0], convBit, oldV);
        }
    }
    poses[b].p = pose.p;
    poses[b].q = pose.q;
    return true;
}

bool avbdEmbedUpdateJointDualSpv(AvbdJointProgram p, AvbdIterativeSolveData iter, uint jid, float h, float totalDt, bool isPgsMode)
{
    const AvbdJointWork w = p.work[jid];
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
    const uint nRows = jr->numRows;
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u || nRows == 0u)
        return true;

    const float invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 0.0f;
    const float stepScale = (h > 0.0f && totalDt > h) ? (totalDt / h) : 1.0f;
    const float baseBeta = isPgsMode ? AVBD_EMBED_BETA_PGS : AVBD_EMBED_BETA;
    const float beta = (baseBeta / max(iter.lengthScale, 1.0e-6f)) * stepScale;

    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheSpv(jr, w, iter.livePoses, iter.bodiesCold,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);

    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rFlags = avbdJrGetRowFlags(jr, r);
        if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
            continue;
        if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            jr->lambda[r] = 0.0f;
            continue;
        }
        float dualStep = jr->rho[r];
        avbdEmbedHardJointPenaltyCached(false, jr->rho[r],
            jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dualStep);
        const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
        const bool angRow = (pxgDot(jr->jLinA[r], jr->jLinA[r]) < 1.0e-12f &&
            pxgDot(jr->jLinB[r], jr->jLinB[r]) < 1.0e-12f);
        const float rowBeta = angRow ? (beta * AVBD_EMBED_BETA_ANG_SCALE) : beta;
        float lam = jr->lambda[r];
        float rho = jr->rho[r];
        avbdUpdateHardRowDual(C, dualStep, jr->minLambda[r], jr->maxLambda[r], rowBeta, AVBD_EMBED_RHO_MAX, lam, rho);
        jr->lambda[r] = lam;
        jr->rho[r] = rho;
        if (!avbdIsFiniteF(lam) || !avbdIsFiniteF(rho))
            return false;
    }
    return true;
}

bool avbdEmbedResolveRigidEndpointSpv(PxgPrePrepDesc* pre, AvbdIterativeSolveData iter,
    uint nodesLimit, uint numSolverBodies, PxgNodeIndex node, uint e,
    out uint bOut, out bool dynOut, inout uint wFlags)
{
    bOut = 0u;
    dynOut = false;
    if (pxgNodeIndexIsStaticBody(node))
    {
        wFlags |= (e != 0u) ? AVBD_WORK_STATIC_B : AVBD_WORK_STATIC_A;
        return true;
    }
    if (pxgNodeIndexIsArticulation(node))
        return false;
    const uint nid = pxgNodeIndexId(node);
    if (nid >= nodesLimit)
        return false;
    const uint b = pre->solverBodyIndices[nid];
    if (b == 0u || b >= numSolverBodies)
        return false;
    bOut = b;
    dynOut = (iter.bodiesCold[b].isDynamic != 0u);
    if (!dynOut)
        wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
    return true;
}

// ===========================================================================
// SPIR-V Kernel 1: avbdGpuEmbeddedPrepareCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedPrepareCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint bodyOffset,
    uint numSolverBodies,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gtid.x;
    const uint stride = 128u;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;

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
        p.state->genAllPointLock = 0u;
        p.state->genHasHardJoint = 0u;
        p.state->genHasContact = 0u;
        p.state->genConvergedSweeps = 0u;
        p.state->genStepConverged = 0u;
        for (uint i = 0u; i < 16u; ++i) iter.counters->words[i] = 0u;
    }
    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        p.genColorCounts[tid] = 0u;
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        p.genColorRoundCounts[tid] = 0u;

    // Stage 0: Initialize per-body frame-start state.
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        p.bodyJointCount[b] = 0u;

        AvbdGpuLivePose lp;
        lp.p = pxgVec3Zero(); lp.isDynamic = 0u; lp.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);

        AvbdGpuBodyPrimal bp;
        bp.target = pxgVec3Zero(); bp.massInvH2 = 0.0f;
        bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;

        AvbdGpuBodyCold bc;
        bc.startPose = avbdTransformIdentity();
        bc.velocity = pxgVec3Zero(); bc.invMass = 0.0f;
        bc.angularVelocity = pxgVec3Zero(); bc.maxContactImpulse = 0.0f;
        bc.invInertia = pxgVec3Zero(); bc.lockFlags = 0u;
        bc.limitLinDecay = 0.0f; bc.limitAngDecay = 0.0f; bc.limitLinSq = 0.0f; bc.limitAngSq = 0.0f;
        bc.nodeIndex = PXG_INVALID_NODE; bc.isDynamic = 0u;
        bc.hasContact = 0u; bc.pairLane = 0u; bc.reserved = 0u;

        AvbdEmbeddedBody eb;
        eb.frameStartPose = avbdTransformIdentity();
        eb.kinLinVel = pxgVec3Zero(); eb.isKinematic = 0u;
        eb.kinAngVel = pxgVec3Zero(); eb.pad0 = 0u;
        eb.sqrtInertia0 = pxgMat33Zero();
        eb.savedP = pxgVec3Zero(); eb.pad1 = 0u;
        eb.savedQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);

        if (b == 0u)
        {
            // World static body defaults already set.
        }
        else if (b < bodyOffset)
        {
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const PxgTransform startPose = pxgAlignedTransformToTransform(sd.body2World);
            eb.frameStartPose = startPose;
            eb.kinLinVel = pxgVec3(sd.initialLinVelXYZ_invMassW.x, sd.initialLinVelXYZ_invMassW.y, sd.initialLinVelXYZ_invMassW.z);
            eb.kinAngVel = pxgVec3(sd.initialAngVelXYZ_penBiasClamp.x, sd.initialAngVelXYZ_penBiasClamp.y, sd.initialAngVelXYZ_penBiasClamp.z);
            eb.isKinematic = 1u;
            eb.savedP = startPose.p;
            eb.savedQ = startPose.q;
            bc.startPose = startPose;
            bc.nodeIndex = pxgNodeIndexId(sd.islandNodeIndex);
            lp.p = startPose.p;
            lp.q = startPose.q;
            bp.target = startPose.p;
            bp.rotationTarget = startPose.q;
        }
        else
        {
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const uint nodeIndex = pxgNodeIndexId(sd.islandNodeIndex);
            const PxgBodySim bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];
            const PxgTransform startPose = pxgAlignedTransformToTransform(sd.body2World);
            const float invMass = sd.initialLinVelXYZ_invMassW.w;
            const float4 invI4 = bodySim.inverseInertiaXYZ_contactReportThresholdW;
            const PxgVec3 invInertia = pxgVec3(invI4.x, invI4.y, invI4.z);
            const uint lockFlags = uint(bodySim.lockFlags);
            const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

            eb.frameStartPose = startPose;
            eb.isKinematic = 0u;
            eb.sqrtInertia0 = (isDyn != 0u) ? avbdEmbedComputeWorldSqrtInertia(invInertia, startPose.q) : pxgMat33Zero();
            eb.savedP = startPose.p;
            eb.savedQ = startPose.q;

            bc.startPose = startPose;
            bc.invMass = invMass;
            bc.invInertia = invInertia;
            bc.lockFlags = lockFlags;
            bc.nodeIndex = nodeIndex;
            bc.isDynamic = isDyn;

            lp.p = startPose.p;
            lp.q = startPose.q;
            lp.isDynamic = isDyn;
            bp.target = startPose.p;
            bp.rotationTarget = startPose.q;
            bp.lockFlags = lockFlags;
        }

        p.embedBodies[b] = eb;
        iter.bodiesCold[b] = bc;
        iter.bodiesPrimal[b] = bp;
        iter.livePoses[b] = lp;
    }
    pxgStorageGroupBarrier();

    // Stage 1: Filter active rigid joints with PxConstraintFlag::eFORCE_AVBD_SOLVER.
    PxgPrePrepDesc* pre = p.pre;
    const uint disabledMask = PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN;

    for (uint id = tid; id < p.rigidJointCount; id += stride)
    {
        AvbdJointWork* w = &p.work[id];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[id];
        ex->accumLinImpulse = pxgVec3Zero();
        ex->accumAngImpulse = pxgVec3Zero();
        ex->substep0NbRows = 0u;
        ex->substep0Captured = 0u;
        ex->finiteSpring = 0u;

        w->flags = AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP;
        w->solver[0] = 0u;
        w->solver[1] = 0u;
        w->wb = 0u;
        w->slot = 0u;
        w->locked = 0u;
        w->linBreakForce = PXG_MAX_F32;
        w->angBreakForce = PXG_MAX_F32;
        w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f;
        w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;

        const uint uid = pre->mConstraintUniqueIndices[id];
        if (uid >= p.edges)
            continue;
        const uint slot = pre->mNpOutputIndices[uid];
        if (slot >= p.totalRigidJoints)
            continue;

        const bool isCpuPrepped = (slot >= pre->nbD6RigidJoints);
        if (isCpuPrepped)
        {
            const PxgConstraintData cd = ((PxgConstraintData*)(pre->constraintData))[slot];
            const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
            const uint cFlags = rowMeta.y;
            if (rowMeta.x == 0u || (cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
                continue;

            const uint wbIdx = pre->mContactConstantData[uid].mConstraintWriteBackIndex;
            if (wbIdx >= p.writebacks)
                continue;

            const PartitionNodeData nd = ((PartitionNodeData*)(pre->mPartitionNodeData))[uid];
            uint b0 = 0u, b1 = 0u;
            bool d0 = false, d1 = false;
            uint wFlags = AVBD_WORK_CPU_PREPPED;
            if (!avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, nd.mNodeIndex0, 0u, b0, d0, wFlags) ||
                !avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, nd.mNodeIndex1, 1u, b1, d1, wFlags))
                continue;
            if (!d0 && !d1)
                continue;
            if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1)
                continue;

            const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u)
                wFlags |= AVBD_WORK_EXTENDED_LIMITS;
            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u)
                wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;

            w->slot = slot;
            w->wb = wbIdx;
            w->locked = 0u;
            w->flags = wFlags;
            w->solver[0] = b0;
            w->solver[1] = b1;
            w->linBreakForce = cd.mRaWorld_linBreakForceW.w;
            w->angBreakForce = cd.mRbWorld_angBreakForceW.w;
            w->invMassScale[0] = s.x;
            w->invMassScale[1] = s.y;
            w->invMassScale[2] = s.z;
            w->invMassScale[3] = s.w;
            uint oldCnt = 0u;
            if (d0) InterlockedAdd(p.bodyJointCount[b0], 1u, oldCnt);
            if (d1) InterlockedAdd(p.bodyJointCount[b1], 1u, oldCnt);
        }
        else
        {
            const PxgConstraintPrePrep cp = ((PxgConstraintPrePrep*)(pre->rigidConstraintPrePrep))[slot];
            const uint cFlags = cp.mFlags;
            if ((cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
                continue;
            if (cp.writebackIndex >= p.writebacks)
                continue;

            uint b0 = 0u, b1 = 0u;
            bool d0 = false, d1 = false;
            uint wFlags = 0u;
            if (!avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, cp.mNodeIndexA, 0u, b0, d0, wFlags) ||
                !avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, cp.mNodeIndexB, 1u, b1, d1, wFlags))
                continue;
            if (!d0 && !d1)
                continue;
            if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1)
                continue;

            const PxgD6JointData j = ((PxgD6JointData*)(pre->rigidJointData))[slot];
            const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u)
                wFlags |= AVBD_WORK_EXTENDED_LIMITS;
            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u)
                wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
            if (j.locked == 7u && j.limited == 0u && j.driving == 0u)
                wFlags |= AVBD_WORK_POINT_LOCK;

            w->slot = slot;
            w->wb = cp.writebackIndex;
            w->locked = j.locked;
            w->flags = wFlags;
            w->solver[0] = b0;
            w->solver[1] = b1;
            w->linBreakForce = cp.mLinBreakForce;
            w->angBreakForce = cp.mAngBreakForce;
            w->invMassScale[0] = s.x;
            w->invMassScale[1] = s.y;
            w->invMassScale[2] = s.z;
            w->invMassScale[3] = s.w;
            uint oldCnt = 0u;
            if (d0) InterlockedAdd(p.bodyJointCount[b0], 1u, oldCnt);
            if (d1) InterlockedAdd(p.bodyJointCount[b1], 1u, oldCnt);
        }
    }
    pxgStorageGroupBarrier();

    // Stage 2: Single-workgroup prefix scan for per-body joint CSR & active body list.
    uint carryJ = 0u;
    uint carryA = 0u;
    for (uint tile = 0u; tile < numSolverBodies; tile += 128u)
    {
        const uint b = tile + tid;
        const uint jCnt = (b < numSolverBodies && iter.livePoses[b].isDynamic != 0u) ? p.bodyJointCount[b] : 0u;
        const uint act = (jCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            GroupMemoryBarrierWithGroupSync();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (b < numSolverBodies)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            p.genBodyJointOffsets[b] = exclJ;
            p.genBodyJointCursors[b] = exclJ;
            if (act != 0u)
            {
                p.genActiveBodies[exclA] = b;
                p.genBodyColors[b] = 0xFFFFFFFFu;
            }
            else
            {
                p.genBodyColors[b] = 0xFFFFFFFEu;
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        p.genBodyJointOffsets[numSolverBodies] = carryJ;
        p.state->numGenActiveBodies = carryA;
    }
    pxgStorageGroupBarrier();

    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;

    // Stage 3: CSR scatter of active embedded joint IDs.
    for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
            continue;
        if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
        {
            uint dst = 0u;
            InterlockedAdd(p.genBodyJointCursors[w.solver[0]], 1u, dst);
            p.genBodyJointIds[dst] = jid;
        }
        if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
        {
            uint dst = 0u;
            InterlockedAdd(p.genBodyJointCursors[w.solver[1]], 1u, dst);
            p.genBodyJointIds[dst] = jid;
        }
    }
    pxgStorageGroupBarrier();

    // Stage 4: Speculative LDF parallel vertex coloring over the embedded joint graph.
    uint localCommitted0 = 0u;
    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = p.genActiveBodies[k];
        p.genBodyJointCursors[b] = 0u;
        const uint jBegin = p.genBodyJointOffsets[b];
        const uint jEnd = p.genBodyJointOffsets[b + 1u];
        const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
        bool conflict = false;
        for (uint s = jBegin; s < jEnd && !conflict; ++s)
        {
            const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
            const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
            if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                continue;
            const uint pO = avbdEmbedColorKeyFromDeg(other, p.genBodyJointOffsets[other + 1u] - p.genBodyJointOffsets[other]);
            if (pO > pB || (pO == pB && other > b))
                conflict = true;
        }
        if (!conflict)
        {
            p.genBodyColors[b] = 0u;
            ++localCommitted0;
        }
    }
    gAvbdEmbedShJ[tid] = localCommitted0;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
            gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        p.genColorRoundCounts[0] = gAvbdEmbedShJ[0];
        p.genColorCounts[0] = gAvbdEmbedShJ[0];
    }
    pxgStorageGroupBarrier();

    uint coloredSoFar = p.genColorRoundCounts[0];
    if (coloredSoFar < numActive)
    {
        for (uint r = 1u; r < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++r)
        {
            const uint roundTag = (r + 1u) << 8u;
            for (uint k = tid; k < numActive; k += stride)
            {
                const uint b = p.genActiveBodies[k];
                if (p.genBodyColors[b] != 0xFFFFFFFFu)
                    continue;
                uint usedMask = 0u;
                const uint jBegin = p.genBodyJointOffsets[b];
                const uint jEnd = p.genBodyJointOffsets[b + 1u];
                for (uint s = jBegin; s < jEnd; ++s)
                {
                    const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    const uint oc = p.genBodyColors[other];
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                p.genBodyJointCursors[b] = roundTag | freeCol;
            }
            pxgStorageGroupBarrier();

            uint localCommitted = 0u;
            for (uint k = tid; k < numActive; k += stride)
            {
                const uint b = p.genActiveBodies[k];
                if (p.genBodyColors[b] != 0xFFFFFFFFu)
                    continue;
                const uint myTag = p.genBodyJointCursors[b];
                const uint jBegin = p.genBodyJointOffsets[b];
                const uint jEnd = p.genBodyJointOffsets[b + 1u];
                const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
                bool conflict = false;
                for (uint s = jBegin; s < jEnd && !conflict; ++s)
                {
                    const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    if (p.genBodyJointCursors[other] == myTag)
                    {
                        const uint pO = avbdEmbedColorKeyFromDeg(other, p.genBodyJointOffsets[other + 1u] - p.genBodyJointOffsets[other]);
                        if (pO > pB || (pO == pB && other > b))
                            conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    p.genBodyColors[b] = freeCol;
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                    {
                        uint oldC = 0u;
                        InterlockedAdd(p.genColorCounts[freeCol], 1u, oldC);
                    }
                    ++localCommitted;
                }
            }
            gAvbdEmbedShJ[tid] = localCommitted;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 64u; s > 0u; s >>= 1u)
            {
                if (tid < s)
                    gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                GroupMemoryBarrierWithGroupSync();
            }
            if (tid == 0u)
                p.genColorRoundCounts[r] = gAvbdEmbedShJ[0];
            pxgStorageGroupBarrier();

            coloredSoFar += p.genColorRoundCounts[r];
            if (coloredSoFar >= numActive)
                break;
        }
    }

    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
        {
            p.genColorCursors[c] = 0u;
            if (p.genColorCounts[c] > 0u)
                gAvbdEmbedShJ[nAct++] = c;
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdEmbedShJ[i];
            const uint keyCnt = p.genColorCounts[key];
            uint j = i;
            while (j > 0u && p.genColorCounts[gAvbdEmbedShJ[j - 1u]] < keyCnt)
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
            const uint cnt = p.genColorCounts[origC];
            p.genColorOffsets[idx] = off;
            p.genColorCursors[origC] = off;
            off += cnt;
        }
        p.genColorOffsets[nAct] = off;
        p.state->numGenColors = nAct;
        p.state->genOverflowCount = 0u;
        p.state->genAllPointLock = 1u;
    }
    pxgStorageGroupBarrier();

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = p.genActiveBodies[k];
        const uint col = p.genBodyColors[b];
        if (col < AVBD_EMBED_MAX_GEN_COLORS)
        {
            uint dst = 0u;
            InterlockedAdd(p.genColorCursors[col], 1u, dst);
            p.genColorBodies[dst] = b;
        }
        else
        {
            uint dst = 0u;
            InterlockedAdd(((uint*)(&p.state->genOverflowCount))[0], 1u, dst);
            p.genOverflowBodies[dst] = b;
        }
    }

    for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u &&
            (w.flags & AVBD_WORK_POINT_LOCK) == 0u)
        {
            uint oldV = 0u;
            InterlockedExchange(((uint*)(&p.state->genAllPointLock))[0], 0u, oldV);
        }
    }
    pxgStorageGroupBarrier();

    for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
        avbdEmbedRefreshJointSpv(p, iter, jid, true, true, h, totalDt, isTGS == 0u);
    pxgStorageGroupBarrier();

    if (isTGS == 0u)
    {
        for (uint b = 1u + tid; b < bodyOffset; b += stride)
        {
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            if (eb.isKinematic == 0u)
                continue;
            const PxgVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * totalDt;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, totalDt);
            iter.livePoses[b].p = pHat;
            iter.livePoses[b].q = qHat;
            iter.bodiesPrimal[b].target = pHat;
            iter.bodiesPrimal[b].rotationTarget = qHat;
        }
    }
}

// ===========================================================================
// SPIR-V Kernel 2: avbdGpuEmbeddedStepCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedStepCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint iterIdx,
    uint posIters,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint tid = gtid.x;
    const uint stride = 128u;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;

    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    if (isTGS != 0u)
    {
        const float tStart = float(iterIdx) * h;
        const float tEnd = float(iterIdx + 1u) * h;

        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = p.genActiveBodies[k];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            AvbdGpuBodyCold* bc = &iter.bodiesCold[b];
            const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

            const PxgVec3 pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
            const PxgQuat qStart = avbdQuatNormalized(txI.deltaBody2World.q * eb.frameStartPose.q);
            bc->startPose.p = pStart;
            bc->startPose.q = qStart;

            const float4 curVel0 = primaryVelPool[outputOffset + b];
            const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
            const PxgVec3 vTgs = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            const PxgVec3 wTgs = pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(curVel0.w, curVel1.x, curVel1.y));

            const PxgVec3 pHat = pStart + vTgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wTgs, h);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc->invInertia, qStart);

            AvbdGpuBodyPrimal bp;
            bp.target = pHat;
            bp.massInvH2 = (bc->invMass > 0.0f) ? (invH2 / bc->invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = bc->lockFlags;
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            bp.pad = 0.0f;
            iter.bodiesPrimal[b] = bp;

            poses[b].p = pStart;
            poses[b].q = qStart;
        }

        for (uint b = 1u + tid; b < bodyOffset; b += stride)
        {
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            if (eb.isKinematic == 0u)
                continue;
            const PxgVec3 pStart = eb.frameStartPose.p + eb.kinLinVel * tStart;
            const PxgQuat qStart = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tStart);
            const PxgVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * tEnd;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tEnd);
            iter.bodiesCold[b].startPose.p = pStart;
            iter.bodiesCold[b].startPose.q = qStart;
            iter.bodiesPrimal[b].target = pHat;
            iter.bodiesPrimal[b].rotationTarget = qHat;
            poses[b].p = pStart;
            poses[b].q = qStart;
        }
        pxgStorageGroupBarrier();

        if (iterIdx > 0u)
        {
            for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            {
                const AvbdJointWork w = p.work[jid];
                if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                    continue;
                AvbdGeneralJointRows* jr = &p.genRows[jid];
                const uint nRows = jr->numRows;
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) == 0u)
                        jr->lambda[r] = 0.0f;
                }
            }
            pxgStorageGroupBarrier();
        }

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            avbdEmbedRefreshJointSpv(p, iter, jid, false, true, h, totalDt, false);
        pxgStorageGroupBarrier();

        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = p.genActiveBodies[k];
            poses[b].p = iter.bodiesPrimal[b].target;
            poses[b].q = iter.bodiesPrimal[b].rotationTarget;
        }
        for (uint b = 1u + tid; b < bodyOffset; b += stride)
        {
            if (p.embedBodies[b].isKinematic == 0u)
                continue;
            poses[b].p = iter.bodiesPrimal[b].target;
            poses[b].q = iter.bodiesPrimal[b].rotationTarget;
        }
        pxgStorageGroupBarrier();

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            avbdEmbedRefreshJointSpv(p, iter, jid, false, false, h, totalDt, false);
        pxgStorageGroupBarrier();
    }
    else
    {
        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = p.genActiveBodies[k];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

            const float4 dLin = primaryVelPool[outputOffset + b];
            const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
            const PxgVec3 vPgs = pxgVec3(
                sd.initialLinVelXYZ_invMassW.x + dLin.x,
                sd.initialLinVelXYZ_invMassW.y + dLin.y,
                sd.initialLinVelXYZ_invMassW.z + dLin.z);
            const PxgVec3 wPgs = pxgVec3(
                sd.initialAngVelXYZ_penBiasClamp.x,
                sd.initialAngVelXYZ_penBiasClamp.y,
                sd.initialAngVelXYZ_penBiasClamp.z) +
                pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(dAngState.x, dAngState.y, dAngState.z));

            const PxgVec3 pStart = eb.frameStartPose.p;
            const PxgQuat qStart = eb.frameStartPose.q;
            const PxgVec3 pHat = pStart + vPgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wPgs, h);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc.invInertia, qStart);

            AvbdGpuBodyPrimal bp;
            bp.target = pHat;
            bp.massInvH2 = (bc.invMass > 0.0f) ? (invH2 / bc.invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = bc.lockFlags;
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            bp.pad = 0.0f;
            iter.bodiesPrimal[b] = bp;

            poses[b].p = pHat;
            poses[b].q = qHat;
        }
        pxgStorageGroupBarrier();

        if (iterIdx > 0u)
        {
            for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            {
                const AvbdJointWork w = p.work[jid];
                if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                    continue;
                AvbdGeneralJointRows* jr = &p.genRows[jid];
                AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
                const uint nRows = jr->numRows;
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        ex->driveBaseForce[r] = ex->prevDriveForce[r];
                        jr->lambda[r] = 0.0f;
                    }
                    else
                    {
                        jr->lambda[r] = 0.0f;
                        const float lo = ex->origMinLambda[r];
                        const float hi = ex->origMaxLambda[r];
                        jr->minLambda[r] = (lo <= -PXG_MAX_F32 * 0.5f) ? lo : (lo - ex->accumLambda[r]);
                        jr->maxLambda[r] = (hi >= PXG_MAX_F32 * 0.5f) ? hi : (hi - ex->accumLambda[r]);
                    }
                }
                avbdEmbedRefreshJointSpv(p, iter, jid, false, false, h, totalDt, true);
            }
            pxgStorageGroupBarrier();
        }
        else
        {
            for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
                avbdEmbedRefreshJointSpv(p, iter, jid, false, false, h, totalDt, true);
            pxgStorageGroupBarrier();
        }
    }

    // Phase B: Adaptive colored AVBD primal-dual Gauss-Seidel sweeps.
    const uint numColors = p.state->numGenColors;
    const uint overflowCount = p.state->genOverflowCount;
    const uint safePos = max(posIters, 1u);
    const uint halfPos = max(safePos >> 1u, 1u);
    const uint nbSweeps = (isTGS != 0u)
        ? (iterIdx == 0u ? clamp(96u / safePos, 10u, 24u) : clamp(64u / safePos, 6u, 16u))
        : (iterIdx == 0u ? clamp(96u / halfPos, 16u, 32u) : clamp(48u / halfPos, 6u, 12u));
    const float tol = 1.0e-4f * max(iter.lengthScale, 1.0e-3f);

    for (uint sweep = 0u; sweep < nbSweeps; ++sweep)
    {
        const float stepTol = (sweep >= 1u) ? tol : 0.0f;
        if (sweep >= 1u)
        {
            if (tid == 0u)
                p.state->genStepConverged = 0u;
            pxgStorageGroupBarrier();
        }

        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = p.genColorOffsets[c];
            const uint cEnd = p.genColorOffsets[c + 1u];
            for (uint k = cBegin + tid; k < cEnd; k += stride)
                avbdEmbedSolveBodyPrimalSpv(p, iter, p.genColorBodies[k], poses, invH2, stepTol, true);
            pxgStorageGroupBarrier();
        }
        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                    avbdEmbedSolveBodyPrimalSpv(p, iter, p.genOverflowBodies[k], poses, invH2, stepTol, true);
            }
            pxgStorageGroupBarrier();
        }

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            avbdEmbedRefreshJointSpv(p, iter, jid, false, false, h, totalDt, isTGS == 0u);
        pxgStorageGroupBarrier();

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            avbdEmbedUpdateJointDualSpv(p, iter, jid, h, totalDt, isTGS == 0u);
        pxgStorageGroupBarrier();

        if (sweep >= 1u)
        {
            for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
            {
                const AvbdJointWork w = p.work[jid];
                if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                    continue;
                AvbdGeneralJointRows* jr = &p.genRows[jid];
                AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
                const uint nRows = jr->numRows;
                if (nRows == 0u)
                    continue;
                AvbdEmbedJointEvalCache jc;
                avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold,
                    AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
                bool exceeded = false;
                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = avbdJrGetRowFlags(jr, r);
                    if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u)
                        continue;
                    const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
                    float err;
                    if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
                    {
                        const bool isUpper = (ex->origMinLambda[r] >= 0.0f && ex->origMaxLambda[r] > 0.0f);
                        err = isUpper ? ((C > 0.0f) ? C : 0.0f) : ((C < 0.0f) ? -C : 0.0f);
                    }
                    else
                    {
                        err = abs(C);
                    }
                    if (err > tol)
                    {
                        exceeded = true;
                        break;
                    }
                }
                if (exceeded)
                {
                    uint oldV = 0u;
                    InterlockedExchange(((uint*)(&p.state->genStepConverged))[0], 1u, oldV);
                }
            }
            pxgStorageGroupBarrier();

            if (p.state->genStepConverged == 0u)
                break;
        }
    }

    // Phase C: Push updated velocities back into primary TGS/PGS velocity buffer.
    if (isTGS != 0u)
    {
        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = p.genActiveBodies[k];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const AvbdGpuLivePose lp = poses[b];
            const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 angMom = pxgMat33Transform(eb.sqrtInertia0, wNew);
                primaryVelPool[outputOffset + b] = float4(vNew.x, vNew.y, vNew.z, angMom.x);
                float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                primaryVelPool[outputOffset + b + totalBodies] = curVel1;
            }
        }

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
        {
            const AvbdJointWork w = p.work[jid];
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                continue;
            AvbdGeneralJointRows* jr = &p.genRows[jid];
            AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
            const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
            const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];
            const uint nRows = jr->numRows;

            PxgVec3 subLin = pxgVec3Zero();
            PxgVec3 subAng = pxgVec3Zero();
            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = avbdJrGetRowFlags(jr, r);
                if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                    (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                    continue;
                float force = jr->lambda[r];
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float pen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                    const float C = avbdEmbedEvalRowCSpv(jr, ex, w, r, poses, iter.bodiesCold);
                    force = clamp(pen * C, jr->minLambda[r], jr->maxLambda[r]);
                }
                const float imp = -force * h;
                subLin = subLin + jr->jLinA[r] * imp;
                subAng = subAng + jr->jAngA[r] * imp;
            }
            subAng = subAng - pxgCross(jr->body0WorldOffset, subLin);
            ex->accumLinImpulse = ex->accumLinImpulse + subLin;
            ex->accumAngImpulse = ex->accumAngImpulse + subAng;

            if (iterIdx == 0u)
            {
                ex->substep0NbRows = nRows;
                for (uint r = 0u; r < nRows; ++r)
                    ex->substep0Lambda[r] = jr->lambda[r];
                ex->substep0Captured = 1u;
            }
        }
    }
    else
    {
        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
        {
            const AvbdJointWork w = p.work[jid];
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                continue;
            AvbdGeneralJointRows* jr = &p.genRows[jid];
            AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
            const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
            const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];
            const uint nRows = jr->numRows;

            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = avbdJrGetRowFlags(jr, r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                    continue;
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float pen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                    const float C = avbdEmbedEvalRowCSpv(jr, ex, w, r, poses, iter.bodiesCold);
                    ex->prevDriveForce[r] = clamp(pen * C, ex->origMinLambda[r], ex->origMaxLambda[r]);
                }
                else
                {
                    const float nextAccum = (iterIdx == 0u) ? jr->lambda[r] : (ex->accumLambda[r] + jr->lambda[r]);
                    ex->accumLambda[r] = clamp(nextAccum, ex->origMinLambda[r], ex->origMaxLambda[r]);
                }
            }

            if (iterIdx + 1u == posIters)
            {
                PxgVec3 lin = pxgVec3Zero();
                PxgVec3 ang = pxgVec3Zero();
                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = avbdJrGetRowFlags(jr, r);
                    if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                        (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                        continue;
                    const float force = ((rf & AVBD_GEN_ROW_DRIVE) != 0u) ? ex->prevDriveForce[r] : ex->accumLambda[r];
                    const float imp = -force * h;
                    lin = lin + jr->jLinA[r] * imp;
                    ang = ang + jr->jAngA[r] * imp;
                }
                ang = ang - pxgCross(jr->body0WorldOffset, lin);
                ex->accumLinImpulse = lin;
                ex->accumAngImpulse = ang;
                ex->substep0NbRows = nRows;
                for (uint r = 0u; r < nRows; ++r)
                    ex->substep0Lambda[r] = ex->accumLambda[r];
                ex->substep0Captured = 1u;
            }
        }

        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = p.genActiveBodies[k];
            AvbdEmbeddedBody* eb = &p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const AvbdGpuLivePose lp = poses[b];
            const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - eb->frameStartPose.p) * invH, bc.lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(eb->frameStartPose.q, lp.q) * invH, bc.lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 dLin = pxgVec3(
                    vNew.x - sd.initialLinVelXYZ_invMassW.x,
                    vNew.y - sd.initialLinVelXYZ_invMassW.y,
                    vNew.z - sd.initialLinVelXYZ_invMassW.z);
                const PxgVec3 dAng = pxgVec3(
                    wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
                    wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
                    wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
                const PxgVec3 dAngState = pxgMat33Transform(eb->sqrtInertia0, dAng);
                primaryVelPool[outputOffset + b] = float4(dLin.x, dLin.y, dLin.z, 0.0f);
                primaryVelPool[outputOffset + b + totalBodies] = float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
            }
            if (iterIdx + 1u == posIters)
            {
                eb->savedP = lp.p;
                eb->savedQ = lp.q;
            }
        }
        if (iterIdx + 1u == posIters)
        {
            for (uint b = 1u + tid; b < bodyOffset; b += stride)
            {
                p.embedBodies[b].savedP = poses[b].p;
                p.embedBodies[b].savedQ = poses[b].q;
            }
        }
    }
}

// ===========================================================================
// SPIR-V Kernel 3: avbdGpuEmbeddedVelIterCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedVelIterCoopLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint tid = gtid.x;
    const uint stride = 128u;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;

    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = p.genActiveBodies[k];
        const AvbdEmbeddedBody eb = p.embedBodies[b];
        AvbdGpuBodyCold* bc = &iter.bodiesCold[b];
        const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

        PxgVec3 pStart, vCur, wCur;
        PxgQuat qStart;
        if (isTGS != 0u)
        {
            pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
            qStart = avbdQuatNormalized(txI.deltaBody2World.q * eb.frameStartPose.q);
            const float4 curVel0 = primaryVelPool[outputOffset + b];
            const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
            vCur = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            wCur = pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(curVel0.w, curVel1.x, curVel1.y));
        }
        else
        {
            pStart = eb.savedP;
            qStart = eb.savedQ;
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const float4 dLin = primaryVelPool[outputOffset + b];
            const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
            vCur = pxgVec3(
                sd.initialLinVelXYZ_invMassW.x + dLin.x,
                sd.initialLinVelXYZ_invMassW.y + dLin.y,
                sd.initialLinVelXYZ_invMassW.z + dLin.z);
            wCur = pxgVec3(
                sd.initialAngVelXYZ_penBiasClamp.x,
                sd.initialAngVelXYZ_penBiasClamp.y,
                sd.initialAngVelXYZ_penBiasClamp.z) +
                pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(dAngState.x, dAngState.y, dAngState.z));
        }

        bc->startPose.p = pStart;
        bc->startPose.q = qStart;

        const PxgVec3 pHat = pStart + vCur * h;
        const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wCur, h);
        poses[b].p = pHat;
        poses[b].q = qHat;
        const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc->invInertia, qStart);

        AvbdGpuBodyPrimal bp;
        bp.target = pHat;
        bp.massInvH2 = (bc->invMass > 0.0f) ? (invH2 / bc->invMass) : 0.0f;
        bp.rotationTarget = qHat;
        bp.i00 = worldI.column0.x * invH2;
        bp.i11 = worldI.column1.y * invH2;
        bp.i22 = worldI.column2.z * invH2;
        bp.lockFlags = bc->lockFlags;
        bp.i01 = worldI.column0.y * invH2;
        bp.i02 = worldI.column0.z * invH2;
        bp.i12 = worldI.column1.z * invH2;
        bp.pad = 0.0f;
        iter.bodiesPrimal[b] = bp;
    }

    for (uint b = 1u + tid; b < bodyOffset; b += stride)
    {
        const AvbdEmbeddedBody eb = p.embedBodies[b];
        if (eb.isKinematic == 0u)
            continue;
        const PxgVec3 pStart = (isTGS != 0u) ? poses[b].p : eb.savedP;
        const PxgQuat qStart = (isTGS != 0u) ? poses[b].q : eb.savedQ;
        iter.bodiesCold[b].startPose.p = pStart;
        iter.bodiesCold[b].startPose.q = qStart;
        poses[b].p = pStart + eb.kinLinVel * h;
        poses[b].q = avbdEmbedIntegrateQuatExact(qStart, eb.kinAngVel, h);
    }
    pxgStorageGroupBarrier();

    for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
            continue;
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
        ex->pad[0] = ex->finiteSpring;
        ex->pad[1] = jr->jointFlags;
        ex->finiteSpring = 0u;

        jr->pLinA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgVec3Zero() : iter.bodiesCold[w.solver[0]].startPose.p;
        jr->qLinA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : iter.bodiesCold[w.solver[0]].startPose.q;
        jr->pLinB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgVec3Zero() : iter.bodiesCold[w.solver[1]].startPose.p;
        jr->qLinB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : iter.bodiesCold[w.solver[1]].startPose.q;

        const uint nRows = jr->numRows;
        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            ex->savedC[r] = jr->C[r];
            ex->savedLambda[r] = jr->lambda[r];
            ex->savedRho[r] = jr->rho[r];
            ex->savedDriveK[r] = jr->driveK[r];
            avbdExSetSavedRowFlags(ex, r, rf);
            ex->driveBaseForce[r] = 0.0f;

            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                jr->driveK[r] = 0.0f;
                if (!(jr->driveDOverDt[r] > 0.0f))
                    avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_ACTIVE);
            }
            else if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
            {
                const float activeLoad = (isTGS != 0u) ? jr->lambda[r] : ex->accumLambda[r];
                if (abs(activeLoad) <= 1.0e-6f)
                    avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_ACTIVE);
                jr->C[r] = 0.0f;
                jr->lambda[r] = 0.0f;
                jr->rho[r] = 0.0f;
                jr->minLambda[r] = ex->origMinLambda[r];
                jr->maxLambda[r] = ex->origMaxLambda[r];
            }
            else
            {
                avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_POINT_LOCK);
                jr->C[r] = 0.0f;
                jr->lambda[r] = 0.0f;
                jr->rho[r] = 0.0f;
                jr->minLambda[r] = ex->origMinLambda[r];
                jr->maxLambda[r] = ex->origMaxLambda[r];
            }
        }
        avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
    }
    pxgStorageGroupBarrier();

    const uint numColors = p.state->numGenColors;
    const uint overflowCount = p.state->genOverflowCount;
    for (uint sweep = 0u; sweep < 4u; ++sweep)
    {
        for (uint c = 0u; c < numColors; ++c)
        {
            const uint cBegin = p.genColorOffsets[c];
            const uint cEnd = p.genColorOffsets[c + 1u];
            for (uint k = cBegin + tid; k < cEnd; k += stride)
                avbdEmbedSolveBodyPrimalSpv(p, iter, p.genColorBodies[k], poses, invH2, 0.0f, false);
            pxgStorageGroupBarrier();
        }
        if (overflowCount > 0u)
        {
            if (tid == 0u)
            {
                for (uint k = 0u; k < overflowCount; ++k)
                    avbdEmbedSolveBodyPrimalSpv(p, iter, p.genOverflowBodies[k], poses, invH2, 0.0f, false);
            }
            pxgStorageGroupBarrier();
        }

        for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
        {
            const AvbdJointWork w = p.work[jid];
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
                continue;
            AvbdGeneralJointRows* jr = &p.genRows[jid];
            AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
            const uint nRows = jr->numRows;
            if (nRows == 0u)
                continue;
            AvbdEmbedJointEvalCache jc;
            avbdEmbedBuildJointEvalCacheSpv(jr, w, poses, iter.bodiesCold,
                AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = avbdJrGetRowFlags(jr, r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u)
                    continue;
                float dualStep = jr->rho[r];
                avbdEmbedHardJointPenaltyCached(false, jr->rho[r],
                    jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dualStep);
                const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
                jr->lambda[r] = clamp(jr->lambda[r] + dualStep * C, jr->minLambda[r], jr->maxLambda[r]);
            }
        }
        pxgStorageGroupBarrier();
    }

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = p.genActiveBodies[k];
        const AvbdEmbeddedBody eb = p.embedBodies[b];
        const AvbdGpuBodyCold bc = iter.bodiesCold[b];
        const AvbdGpuLivePose lp = poses[b];
        const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
        const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
        if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
        {
            if (isTGS != 0u)
            {
                const PxgVec3 angMom = pxgMat33Transform(eb.sqrtInertia0, wNew);
                primaryVelPool[outputOffset + b] = float4(vNew.x, vNew.y, vNew.z, angMom.x);
                float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                primaryVelPool[outputOffset + b + totalBodies] = curVel1;
            }
            else
            {
                const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
                const PxgVec3 dLin = pxgVec3(
                    vNew.x - sd.initialLinVelXYZ_invMassW.x,
                    vNew.y - sd.initialLinVelXYZ_invMassW.y,
                    vNew.z - sd.initialLinVelXYZ_invMassW.z);
                const PxgVec3 dAng = pxgVec3(
                    wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
                    wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
                    wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
                const PxgVec3 dAngState = pxgMat33Transform(eb.sqrtInertia0, dAng);
                primaryVelPool[outputOffset + b] = float4(dLin.x, dLin.y, dLin.z, 0.0f);
                primaryVelPool[outputOffset + b + totalBodies] = float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
            }
        }
        poses[b].p = bc.startPose.p;
        poses[b].q = bc.startPose.q;
    }

    for (uint b = 1u + tid; b < bodyOffset; b += stride)
    {
        if (p.embedBodies[b].isKinematic == 0u)
            continue;
        poses[b].p = iter.bodiesCold[b].startPose.p;
        poses[b].q = iter.bodiesCold[b].startPose.q;
    }

    for (uint jid = tid; jid < p.rigidJointCount; jid += stride)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
            continue;
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
        ex->finiteSpring = ex->pad[0];
        jr->jointFlags = ex->pad[1];
        const uint nRows = jr->numRows;
        for (uint r = 0u; r < nRows; ++r)
        {
            jr->C[r] = ex->savedC[r];
            jr->lambda[r] = ex->savedLambda[r];
            jr->rho[r] = ex->savedRho[r];
            jr->driveK[r] = ex->savedDriveK[r];
            avbdJrSetRowFlags(jr, r, avbdExGetSavedRowFlags(ex, r));
        }
    }
}

// ===========================================================================
// SPIR-V Kernel 4: avbdGpuEmbeddedWritebackLaunch (multi-block 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedWritebackLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdJointWork w = p.work[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
    const float totalDt = sharedDesc->dt;

    const PxgVec3 lin = ex->accumLinImpulse;
    const PxgVec3 ang = ex->accumAngImpulse;
    const bool linBreakable = (w.linBreakForce < PXG_MAX_F32);
    const bool angBreakable = (w.angBreakForce < PXG_MAX_F32);
    const bool broken =
        (linBreakable && sqrt(pxgDot(lin, lin)) > w.linBreakForce * totalDt) ||
        (angBreakable && sqrt(pxgDot(ang, ang)) > w.angBreakForce * totalDt);

    PxgConstraintWriteback* outWb = &solverCoreDesc->constraintWriteBack[w.wb];
    outWb->linearImpulse_broken = float4(lin.x, lin.y, lin.z, asfloat(broken ? 1u : 0u));
    outWb->angularImpulse = float4(ang.x, ang.y, ang.z, 0.0f);

    if (uint64_t(p.history) != 0ull && w.wb < p.historySlots)
    {
        AvbdJointHistory* h = &p.history[w.wb];
        const bool isCpuPrepped = (w.flags & AVBD_WORK_CPU_PREPPED) != 0u;
        const uint nRows = (ex->substep0Captured != 0u) ? ex->substep0NbRows : jr->numRows;
        h->revision = p.revision;
        h->wb = w.wb;
        h->numRows = nRows;
        h->pointInitialized = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && p.state->genAllPointLock != 0u) ? 1u : 0u;
        h->pointLocalA = jr->pointLocalA;
        h->pointLocalB = jr->pointLocalB;
        h->node[0] = ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? PXG_INVALID_NODE : iter.bodiesCold[w.solver[0]].nodeIndex;
        h->node[1] = ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? PXG_INVALID_NODE : iter.bodiesCold[w.solver[1]].nodeIndex;
        if (!isCpuPrepped)
        {
            const PxgD6JointData j = ((PxgD6JointData*)(p.pre->rigidJointData))[w.slot];
            h->mask = j.locked;
            h->anchor[0].q = j.c2b[0].q; h->anchor[0].p = j.c2b[0].p;
            h->anchor[1].q = j.c2b[1].q; h->anchor[1].p = j.c2b[1].p;
        }
        else
        {
            h->mask = 0u;
            h->anchor[0] = avbdTransformIdentity();
            h->anchor[1] = avbdTransformIdentity();
        }
        for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
        {
            if (r < nRows)
            {
                h->lambda[r] = (ex->substep0Captured != 0u) ? ex->substep0Lambda[r] : jr->lambda[r];
                h->rho[r] = (r < jr->numRows) ? jr->rho[r] : AVBD_EMBED_RHO_INIT;
            }
            else
            {
                h->lambda[r] = 0.0f;
                h->rho[r] = 0.0f;
            }
        }
    }
}

// ===========================================================================
// SPIR-V Multi-Workgroup Embedded AVBD Kernels
// ===========================================================================

void avbdEmbedWriteIndSpv(uint* indirectArgs, uint slot, uint gx)
{
    const uint base = slot * 4u;
    indirectArgs[base + 0u] = gx;
    indirectArgs[base + 1u] = 1u;
    indirectArgs[base + 2u] = 1u;
    indirectArgs[base + 3u] = 0u;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepBodiesLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint bodyOffset,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gtid.x;
    if (gid.x == 0u)
    {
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
            p.state->genAllPointLock = 0u;
            p.state->genHasHardJoint = 0u;
            p.state->genHasContact = 0u;
            p.state->genConvergedSweeps = 0u;
            p.state->genStepConverged = 0u;
            for (uint i = 0u; i < 16u; ++i) iter.counters->words[i] = 0u;
        }
        if (tid < AVBD_EMBED_MAX_GEN_COLORS)
            p.genColorCounts[tid] = 0u;
        if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
            p.genColorRoundCounts[tid] = 0u;
    }

    const uint b = gid.x * 128u + tid;
    if (b >= numSolverBodies)
        return;

    p.bodyJointCount[b] = 0u;

    AvbdGpuLivePose lp;
    lp.p = pxgVec3Zero(); lp.isDynamic = 0u; lp.q = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);

    AvbdGpuBodyPrimal bp;
    bp.target = pxgVec3Zero(); bp.massInvH2 = 0.0f;
    bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
    bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f; bp.pad = 0.0f;

    AvbdGpuBodyCold bc;
    bc.startPose = avbdTransformIdentity();
    bc.velocity = pxgVec3Zero(); bc.invMass = 0.0f;
    bc.angularVelocity = pxgVec3Zero(); bc.maxContactImpulse = 0.0f;
    bc.invInertia = pxgVec3Zero(); bc.lockFlags = 0u;
    bc.limitLinDecay = 0.0f; bc.limitAngDecay = 0.0f; bc.limitLinSq = 0.0f; bc.limitAngSq = 0.0f;
    bc.nodeIndex = PXG_INVALID_NODE; bc.isDynamic = 0u;
    bc.hasContact = 0u; bc.pairLane = 0u; bc.reserved = 0u;

    AvbdEmbeddedBody eb;
    eb.frameStartPose = avbdTransformIdentity();
    eb.kinLinVel = pxgVec3Zero(); eb.isKinematic = 0u;
    eb.kinAngVel = pxgVec3Zero(); eb.pad0 = 0u;
    eb.sqrtInertia0 = pxgMat33Zero();
    eb.savedP = pxgVec3Zero(); eb.pad1 = 0u;
    eb.savedQ = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);

    if (b == 0u)
    {
    }
    else if (b < bodyOffset)
    {
        const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
        const PxgTransform startPose = pxgAlignedTransformToTransform(sd.body2World);
        eb.frameStartPose = startPose;
        eb.kinLinVel = pxgVec3(sd.initialLinVelXYZ_invMassW.x, sd.initialLinVelXYZ_invMassW.y, sd.initialLinVelXYZ_invMassW.z);
        eb.kinAngVel = pxgVec3(sd.initialAngVelXYZ_penBiasClamp.x, sd.initialAngVelXYZ_penBiasClamp.y, sd.initialAngVelXYZ_penBiasClamp.z);
        eb.isKinematic = 1u;
        eb.savedP = startPose.p;
        eb.savedQ = startPose.q;
        bc.startPose = startPose;
        bc.nodeIndex = pxgNodeIndexId(sd.islandNodeIndex);
        lp.p = startPose.p;
        lp.q = startPose.q;
        bp.target = startPose.p;
        bp.rotationTarget = startPose.q;
    }
    else
    {
        const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
        const uint nodeIndex = pxgNodeIndexId(sd.islandNodeIndex);
        const PxgBodySim bodySim = solverCoreDesc->mBodySimBufferDeviceData[nodeIndex];
        const PxgTransform startPose = pxgAlignedTransformToTransform(sd.body2World);
        const float invMass = sd.initialLinVelXYZ_invMassW.w;
        const float4 invI4 = bodySim.inverseInertiaXYZ_contactReportThresholdW;
        const PxgVec3 invInertia = pxgVec3(invI4.x, invI4.y, invI4.z);
        const uint lockFlags = uint(bodySim.lockFlags);
        const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

        eb.frameStartPose = startPose;
        eb.isKinematic = 0u;
        eb.sqrtInertia0 = (isDyn != 0u) ? avbdEmbedComputeWorldSqrtInertia(invInertia, startPose.q) : pxgMat33Zero();
        eb.savedP = startPose.p;
        eb.savedQ = startPose.q;

        bc.startPose = startPose;
        bc.invMass = invMass;
        bc.invInertia = invInertia;
        bc.lockFlags = lockFlags;
        bc.nodeIndex = nodeIndex;
        bc.isDynamic = isDyn;

        lp.p = startPose.p;
        lp.q = startPose.q;
        lp.isDynamic = isDyn;
        bp.target = startPose.p;
        bp.rotationTarget = startPose.q;
        bp.lockFlags = lockFlags;
    }

    p.embedBodies[b] = eb;
    iter.bodiesCold[b] = bc;
    iter.bodiesPrimal[b] = bp;
    iter.livePoses[b] = lp;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepJointsLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint id = gid.x * 128u + gtid.x;
    if (id >= p.rigidJointCount)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    PxgPrePrepDesc* pre = p.pre;
    const uint disabledMask = PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN;

    AvbdJointWork* w = &p.work[id];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[id];
    ex->accumLinImpulse = pxgVec3Zero();
    ex->accumAngImpulse = pxgVec3Zero();
    ex->substep0NbRows = 0u;
    ex->substep0Captured = 0u;
    ex->finiteSpring = 0u;

    w->flags = AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP;
    w->solver[0] = 0u;
    w->solver[1] = 0u;
    w->wb = 0u;
    w->slot = 0u;
    w->locked = 0u;
    w->linBreakForce = PXG_MAX_F32;
    w->angBreakForce = PXG_MAX_F32;
    w->invMassScale[0] = 1.0f; w->invMassScale[1] = 1.0f;
    w->invMassScale[2] = 1.0f; w->invMassScale[3] = 1.0f;

    const uint uid = pre->mConstraintUniqueIndices[id];
    if (uid >= p.edges)
        return;
    const uint slot = pre->mNpOutputIndices[uid];
    if (slot >= p.totalRigidJoints)
        return;

    const bool isCpuPrepped = (slot >= pre->nbD6RigidJoints);
    if (isCpuPrepped)
    {
        const PxgConstraintData cd = ((PxgConstraintData*)(pre->constraintData))[slot];
        const uint4 rowMeta = cd.mNumRows_Flags_StartIndex;
        const uint cFlags = rowMeta.y;
        if (rowMeta.x == 0u || (cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
            return;

        const uint wbIdx = pre->mContactConstantData[uid].mConstraintWriteBackIndex;
        if (wbIdx >= p.writebacks)
            return;

        const PartitionNodeData nd = ((PartitionNodeData*)(pre->mPartitionNodeData))[uid];
        uint b0 = 0u, b1 = 0u;
        bool d0 = false, d1 = false;
        uint wFlags = AVBD_WORK_CPU_PREPPED;
        if (!avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, nd.mNodeIndex0, 0u, b0, d0, wFlags) ||
            !avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, nd.mNodeIndex1, 1u, b1, d1, wFlags))
            return;
        if (!d0 && !d1)
            return;
        if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1)
            return;

        const float4 s = cd.mInvMassScale.lin0X_ang0Y_lin1Z_ang1W;
        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u)
            wFlags |= AVBD_WORK_EXTENDED_LIMITS;
        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u)
            wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;

        w->slot = slot;
        w->wb = wbIdx;
        w->locked = 0u;
        w->flags = wFlags;
        w->solver[0] = b0;
        w->solver[1] = b1;
        w->linBreakForce = cd.mRaWorld_linBreakForceW.w;
        w->angBreakForce = cd.mRbWorld_angBreakForceW.w;
        w->invMassScale[0] = s.x;
        w->invMassScale[1] = s.y;
        w->invMassScale[2] = s.z;
        w->invMassScale[3] = s.w;
        uint oldCnt = 0u;
        if (d0) InterlockedAdd(p.bodyJointCount[b0], 1u, oldCnt);
        if (d1) InterlockedAdd(p.bodyJointCount[b1], 1u, oldCnt);
    }
    else
    {
        const PxgConstraintPrePrep cp = ((PxgConstraintPrePrep*)(pre->rigidConstraintPrePrep))[slot];
        const uint cFlags = cp.mFlags;
        if ((cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
            return;
        if (cp.writebackIndex >= p.writebacks)
            return;

        uint b0 = 0u, b1 = 0u;
        bool d0 = false, d1 = false;
        uint wFlags = 0u;
        if (!avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, cp.mNodeIndexA, 0u, b0, d0, wFlags) ||
            !avbdEmbedResolveRigidEndpointSpv(pre, iter, p.nodes, numSolverBodies, cp.mNodeIndexB, 1u, b1, d1, wFlags))
            return;
        if (!d0 && !d1)
            return;
        if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1)
            return;

        const PxgD6JointData j = ((PxgD6JointData*)(pre->rigidJointData))[slot];
        const float4 s = j.invMassScale.lin0X_ang0Y_lin1Z_ang1W;
        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u)
            wFlags |= AVBD_WORK_EXTENDED_LIMITS;
        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u)
            wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
        if (j.locked == 7u && j.limited == 0u && j.driving == 0u)
            wFlags |= AVBD_WORK_POINT_LOCK;

        w->slot = slot;
        w->wb = cp.writebackIndex;
        w->locked = j.locked;
        w->flags = wFlags;
        w->solver[0] = b0;
        w->solver[1] = b1;
        w->linBreakForce = cp.mLinBreakForce;
        w->angBreakForce = cp.mAngBreakForce;
        w->invMassScale[0] = s.x;
        w->invMassScale[1] = s.y;
        w->invMassScale[2] = s.z;
        w->invMassScale[3] = s.w;
        uint oldCnt = 0u;
        if (d0) InterlockedAdd(p.bodyJointCount[b0], 1u, oldCnt);
        if (d1) InterlockedAdd(p.bodyJointCount[b1], 1u, oldCnt);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanBlocksLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint chunk = (nbScanBlocks > 0u) ? ((numSolverBodies + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(numSolverBodies, bStart + chunk);
    uint localJ = 0u;
    uint localA = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 128u)
    {
        if (iter.livePoses[b].isDynamic != 0u)
        {
            const uint jCnt = p.bodyJointCount[b];
            localJ += jCnt;
            localA += (jCnt > 0u) ? 1u : 0u;
        }
    }
    gAvbdEmbedShJ[tid] = localJ;
    gAvbdEmbedShA[tid] = localA;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
            gAvbdEmbedShA[tid] += gAvbdEmbedShA[tid + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        iter.blockSums[bid] = gAvbdEmbedShJ[0];
        iter.blockContactCounts[bid] = gAvbdEmbedShA[0];
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanPrefixLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint* indirectArgs,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 36u)
        avbdEmbedWriteIndSpv(indirectArgs, AVBD_EMBED_IND_COLOR_BASE + tid, 0u);
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint valJ = (tid < nbScanBlocks) ? iter.blockSums[tid] : 0u;
    const uint valA = (tid < nbScanBlocks) ? iter.blockContactCounts[tid] : 0u;
    gAvbdEmbedShJ[tid] = valJ;
    gAvbdEmbedShA[tid] = valA;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 1u; s < 128u; s <<= 1u)
    {
        const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
        const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (tid >= s)
        {
            gAvbdEmbedShJ[tid] += addJ;
            gAvbdEmbedShA[tid] += addA;
        }
        GroupMemoryBarrierWithGroupSync();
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
        p.genBodyJointOffsets[numSolverBodies] = totalJ;
        p.state->numGenActiveBodies = totalA;
        p.state->numGenColors = 0u;
        p.state->genOverflowCount = 0u;
        p.state->genAllPointLock = 1u;
        if (totalA > 0u)
        {
            const uint actWgs = (totalA + 127u) / 128u;
            avbdEmbedWriteIndSpv(indirectArgs, AVBD_EMBED_IND_ACTIVE, actWgs);
            avbdEmbedWriteIndSpv(indirectArgs, AVBD_EMBED_IND_COLOR_ACTIVE, actWgs);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanScatterLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint chunk = (nbScanBlocks > 0u) ? ((numSolverBodies + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(numSolverBodies, bStart + chunk);
    uint carryJ = iter.blockSums[bid];
    uint carryA = iter.blockContactCounts[bid];
    for (uint tile = bStart; tile < bEnd; tile += 128u)
    {
        const uint b = tile + tid;
        const uint jCnt = (b < bEnd && iter.livePoses[b].isDynamic != 0u) ? p.bodyJointCount[b] : 0u;
        const uint act = (jCnt > 0u) ? 1u : 0u;
        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        GroupMemoryBarrierWithGroupSync();
        for (uint s = 1u; s < 128u; s <<= 1u)
        {
            const uint addJ = (tid >= s) ? gAvbdEmbedShJ[tid - s] : 0u;
            const uint addA = (tid >= s) ? gAvbdEmbedShA[tid - s] : 0u;
            GroupMemoryBarrierWithGroupSync();
            if (tid >= s)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (b < bEnd)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            p.genBodyJointOffsets[b] = exclJ;
            p.genBodyJointCursors[b] = exclJ;
            if (act != 0u)
            {
                p.genActiveBodies[exclA] = b;
                p.genBodyColors[b] = 0xFFFFFFFFu;
            }
            else
            {
                p.genBodyColors[b] = 0xFFFFFFFEu;
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedCsrScatterLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    const AvbdJointWork w = p.work[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    if ((w.flags & AVBD_WORK_POINT_LOCK) == 0u)
    {
        uint oldV = 0u;
        InterlockedExchange(((uint*)(&p.state->genAllPointLock))[0], 0u, oldV);
    }
    if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
    {
        uint dst = 0u;
        InterlockedAdd(p.genBodyJointCursors[w.solver[0]], 1u, dst);
        p.genBodyJointIds[dst] = jid;
    }
    if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
    {
        uint dst = 0u;
        InterlockedAdd(p.genBodyJointCursors[w.solver[1]], 1u, dst);
        p.genBodyJointIds[dst] = jid;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorRound0Launch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint numActive = p.state->numGenActiveBodies;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = p.genActiveBodies[k];
        p.genBodyJointCursors[b] = 0u;
        const uint jBegin = p.genBodyJointOffsets[b];
        const uint jEnd = p.genBodyJointOffsets[b + 1u];
        const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
        bool conflict = false;
        for (uint s = jBegin; s < jEnd && !conflict; ++s)
        {
            const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
            const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
            if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                continue;
            const uint pO = avbdEmbedColorKeyFromDeg(other, p.genBodyJointOffsets[other + 1u] - p.genBodyJointOffsets[other]);
            if (pO > pB || (pO == pB && other > b))
                conflict = true;
        }
        if (!conflict)
        {
            p.genBodyColors[b] = 0u;
            localComm = 1u;
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
    {
        uint oldV = 0u;
        InterlockedAdd(p.genColorRoundCounts[0], gAvbdEmbedShJ[0], oldV);
        InterlockedAdd(p.genColorCounts[0], gAvbdEmbedShJ[0], oldV);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorProposeLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (p.genColorRoundCounts[0] >= numActive)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = p.genActiveBodies[k];
    if (p.genBodyColors[b] != 0xFFFFFFFFu)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    uint usedMask = 0u;
    const uint jBegin = p.genBodyJointOffsets[b];
    const uint jEnd = p.genBodyJointOffsets[b + 1u];
    for (uint s = jBegin; s < jEnd; ++s)
    {
        const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
        const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
        if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
            continue;
        const uint oc = p.genBodyColors[other];
        if (oc < AVBD_EMBED_MAX_GEN_COLORS)
            usedMask |= (1u << oc);
    }
    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
    p.genBodyJointCursors[b] = ((roundIdx + 1u) << 8u) | freeCol;
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorCommitLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint numSolverBodies,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (p.genColorRoundCounts[0] >= numActive)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = p.genActiveBodies[k];
        if (p.genBodyColors[b] == 0xFFFFFFFFu)
        {
            const uint myTag = p.genBodyJointCursors[b];
            const uint jBegin = p.genBodyJointOffsets[b];
            const uint jEnd = p.genBodyJointOffsets[b + 1u];
            const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
            bool conflict = false;
            for (uint s = jBegin; s < jEnd && !conflict; ++s)
            {
                const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
                const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                    continue;
                if (p.genBodyJointCursors[other] == myTag)
                {
                    const uint pO = avbdEmbedColorKeyFromDeg(other, p.genBodyJointOffsets[other + 1u] - p.genBodyJointOffsets[other]);
                    if (pO > pB || (pO == pB && other > b))
                        conflict = true;
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                p.genBodyColors[b] = freeCol;
                if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                {
                    uint oldC = 0u;
                    InterlockedAdd(p.genColorCounts[freeCol], 1u, oldC);
                }
                localComm = 1u;
            }
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
    {
        uint oldV = 0u;
        InterlockedAdd(p.genColorRoundCounts[0], gAvbdEmbedShJ[0], oldV);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorFinalizeLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint* indirectArgs,
    uint numSolverBodies,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gtid.x;
    if (p.genColorRoundCounts[0] < numActive)
    {
        if (tid == 0u)
            p.state->genOverflowCount = 0u;
        pxgStorageGroupBarrier();
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = p.genActiveBodies[k];
            if (p.genBodyColors[b] == 0xFFFFFFFFu)
            {
                uint dst = 0u;
                InterlockedAdd(((uint*)(&p.state->genOverflowCount))[0], 1u, dst);
                p.genOverflowBodies[dst] = b;
            }
        }
        pxgStorageGroupBarrier();
        const uint remCount = p.state->genOverflowCount;
        for (uint round = startRound; round < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++round)
        {
            if (p.genColorRoundCounts[0] >= numActive)
                break;
            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = p.genOverflowBodies[i];
                if (p.genBodyColors[b] != 0xFFFFFFFFu)
                    continue;
                uint usedMask = 0u;
                const uint jBegin = p.genBodyJointOffsets[b];
                const uint jEnd = p.genBodyJointOffsets[b + 1u];
                for (uint s = jBegin; s < jEnd; ++s)
                {
                    const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    const uint oc = p.genBodyColors[other];
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                p.genBodyJointCursors[b] = roundTag | freeCol;
            }
            pxgStorageGroupBarrier();
            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = p.genOverflowBodies[i];
                if (p.genBodyColors[b] != 0xFFFFFFFFu)
                    continue;
                const uint myTag = p.genBodyJointCursors[b];
                const uint jBegin = p.genBodyJointOffsets[b];
                const uint jEnd = p.genBodyJointOffsets[b + 1u];
                const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
                bool conflict = false;
                for (uint s = jBegin; s < jEnd && !conflict; ++s)
                {
                    const AvbdJointWork w = p.work[p.genBodyJointIds[s]];
                    const uint other = (w.solver[0] == b) ? w.solver[1] : w.solver[0];
                    if (other == 0u || other >= numSolverBodies || iter.livePoses[other].isDynamic == 0u)
                        continue;
                    if (p.genBodyJointCursors[other] == myTag)
                    {
                        const uint pO = avbdEmbedColorKeyFromDeg(other, p.genBodyJointOffsets[other + 1u] - p.genBodyJointOffsets[other]);
                        if (pO > pB || (pO == pB && other > b))
                            conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    p.genBodyColors[b] = freeCol;
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                    {
                        uint oldC = 0u;
                        InterlockedAdd(p.genColorCounts[freeCol], 1u, oldC);
                    }
                    ++localComm;
                }
            }
            gAvbdEmbedShJ[tid] = localComm;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 64u; s > 0u; s >>= 1u)
            {
                if (tid < s) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + s];
                GroupMemoryBarrierWithGroupSync();
            }
            if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
            {
                uint oldV = 0u;
                InterlockedAdd(p.genColorRoundCounts[0], gAvbdEmbedShJ[0], oldV);
            }
            pxgStorageGroupBarrier();
        }
    }

    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
        {
            p.genColorCursors[c] = 0u;
            if (p.genColorCounts[c] > 0u)
                gAvbdEmbedShJ[nAct++] = c;
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdEmbedShJ[i];
            const uint keyCnt = p.genColorCounts[key];
            uint j = i;
            while (j > 0u && p.genColorCounts[gAvbdEmbedShJ[j - 1u]] < keyCnt)
            {
                gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
                --j;
            }
            gAvbdEmbedShJ[j] = key;
        }
        uint off = 0u;
        bool hasTail = false;
        for (uint idx = 0u; idx < nAct; ++idx)
        {
            const uint origC = gAvbdEmbedShJ[idx];
            const uint cnt = p.genColorCounts[origC];
            p.genColorOffsets[idx] = off;
            p.genColorCursors[origC] = off;
            off += cnt;
            if (idx < AVBD_EMBED_MULTIWG_HEAD_CAP && cnt > AVBD_EMBED_MULTIWG_TAIL_THRESH)
                avbdEmbedWriteIndSpv(indirectArgs, AVBD_EMBED_IND_COLOR_BASE + idx,
                    (cnt + AVBD_EMBED_MULTIWG_COLOR_BLOCK_DIM - 1u) / AVBD_EMBED_MULTIWG_COLOR_BLOCK_DIM);
            else
                hasTail = true;
        }
        p.genColorOffsets[nAct] = off;
        p.state->numGenColors = nAct;
        p.state->genOverflowCount = 0u;
        if (hasTail || off < numActive)
            avbdEmbedWriteIndSpv(indirectArgs, AVBD_EMBED_IND_TAIL, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorScatterLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = p.genActiveBodies[k];
    const uint col = p.genBodyColors[b];
    if (col < AVBD_EMBED_MAX_GEN_COLORS)
    {
        uint dst = 0u;
        InterlockedAdd(p.genColorCursors[col], 1u, dst);
        p.genColorBodies[dst] = b;
    }
    else
    {
        uint dst = 0u;
        InterlockedAdd(((uint*)(&p.state->genOverflowCount))[0], 1u, dst);
        p.genOverflowBodies[dst] = b;
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepRefreshLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    avbdEmbedRefreshJointSpv(p, sharedDesc->iterativeData, jid, true, true, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepBeginBodiesLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint iterIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;
    if (idx == 0u)
        p.state->genStepConverged = 1u;

    if (isTGS != 0u)
    {
        const float tStart = float(iterIdx) * h;
        const float tEnd = float(iterIdx + 1u) * h;
        if (idx < numActive)
        {
            const uint b = p.genActiveBodies[idx];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            AvbdGpuBodyCold* bc = &iter.bodiesCold[b];
            const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

            const PxgVec3 pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
            const PxgQuat qStart = avbdQuatNormalized(txI.deltaBody2World.q * eb.frameStartPose.q);
            bc->startPose.p = pStart;
            bc->startPose.q = qStart;

            const float4 curVel0 = primaryVelPool[outputOffset + b];
            const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
            const PxgVec3 vTgs = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            const PxgVec3 wTgs = pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(curVel0.w, curVel1.x, curVel1.y));

            const PxgVec3 pHat = pStart + vTgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wTgs, h);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc->invInertia, qStart);

            AvbdGpuBodyPrimal bp;
            bp.target = pHat;
            bp.massInvH2 = (bc->invMass > 0.0f) ? (invH2 / bc->invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = bc->lockFlags;
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            bp.pad = 0.0f;
            iter.bodiesPrimal[b] = bp;

            poses[b].p = pStart;
            poses[b].q = qStart;
        }
        const uint kinB = 1u + idx;
        if (kinB < bodyOffset)
        {
            const AvbdEmbeddedBody eb = p.embedBodies[kinB];
            if (eb.isKinematic != 0u)
            {
                const PxgVec3 pStart = eb.frameStartPose.p + eb.kinLinVel * tStart;
                const PxgQuat qStart = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tStart);
                const PxgVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * tEnd;
                const PxgQuat qHat = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, tEnd);
                iter.bodiesCold[kinB].startPose.p = pStart;
                iter.bodiesCold[kinB].startPose.q = qStart;
                iter.bodiesPrimal[kinB].target = pHat;
                iter.bodiesPrimal[kinB].rotationTarget = qHat;
                poses[kinB].p = pStart;
                poses[kinB].q = qStart;
            }
        }
    }
    else
    {
        if (idx < numActive)
        {
            const uint b = p.genActiveBodies[idx];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

            const float4 dLin = primaryVelPool[outputOffset + b];
            const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
            const PxgVec3 vPgs = pxgVec3(
                sd.initialLinVelXYZ_invMassW.x + dLin.x,
                sd.initialLinVelXYZ_invMassW.y + dLin.y,
                sd.initialLinVelXYZ_invMassW.z + dLin.z);
            const PxgVec3 wPgs = pxgVec3(
                sd.initialAngVelXYZ_penBiasClamp.x,
                sd.initialAngVelXYZ_penBiasClamp.y,
                sd.initialAngVelXYZ_penBiasClamp.z) +
                pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(dAngState.x, dAngState.y, dAngState.z));

            const PxgVec3 pStart = eb.frameStartPose.p;
            const PxgQuat qStart = eb.frameStartPose.q;
            const PxgVec3 pHat = pStart + vPgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wPgs, h);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc.invInertia, qStart);

            AvbdGpuBodyPrimal bp;
            bp.target = pHat;
            bp.massInvH2 = (bc.invMass > 0.0f) ? (invH2 / bc.invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = bc.lockFlags;
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            bp.pad = 0.0f;
            iter.bodiesPrimal[b] = bp;

            poses[b].p = pHat;
            poses[b].q = qHat;
        }
        if (iterIdx == 0u)
        {
            const uint kinB = 1u + idx;
            if (kinB < bodyOffset)
            {
                const AvbdEmbeddedBody eb = p.embedBodies[kinB];
                if (eb.isKinematic != 0u)
                {
                    const PxgVec3 pHat = eb.frameStartPose.p + eb.kinLinVel * totalDt;
                    const PxgQuat qHat = avbdEmbedIntegrateQuatExact(eb.frameStartPose.q, eb.kinAngVel, totalDt);
                    poses[kinB].p = pHat;
                    poses[kinB].q = qHat;
                    iter.bodiesPrimal[kinB].target = pHat;
                    iter.bodiesPrimal[kinB].rotationTarget = qHat;
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepBeginJointsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint iterIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (iterIdx > 0u)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
        {
            AvbdGeneralJointRows* jr = &p.genRows[jid];
            const uint nRows = jr->numRows;
            if (isTGS != 0u)
            {
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) == 0u)
                        jr->lambda[r] = 0.0f;
                }
            }
            else
            {
                AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((avbdJrGetRowFlags(jr, r) & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        ex->driveBaseForce[r] = ex->prevDriveForce[r];
                        jr->lambda[r] = 0.0f;
                    }
                    else
                    {
                        jr->lambda[r] = 0.0f;
                        const float lo = ex->origMinLambda[r];
                        const float hi = ex->origMaxLambda[r];
                        jr->minLambda[r] = (lo <= -PXG_MAX_F32 * 0.5f) ? lo : (lo - ex->accumLambda[r]);
                        jr->maxLambda[r] = (hi >= PXG_MAX_F32 * 0.5f) ? hi : (hi - ex->accumLambda[r]);
                    }
                }
            }
        }
    }
    avbdEmbedRefreshJointSpv(p, iter, jid, false, isTGS != 0u, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepTgsSetTargetLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint idx = gid.x * 128u + gtid.x;
    if (idx < numActive)
    {
        const uint b = p.genActiveBodies[idx];
        poses[b].p = iter.bodiesPrimal[b].target;
        poses[b].q = iter.bodiesPrimal[b].rotationTarget;
    }
    const uint kinB = 1u + idx;
    if (kinB < iter.bodyOffset && p.embedBodies[kinB].isKinematic != 0u)
    {
        poses[kinB].p = iter.bodiesPrimal[kinB].target;
        poses[kinB].q = iter.bodiesPrimal[kinB].rotationTarget;
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuEmbedPrimalColorLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint colorIdx,
    uint isTGS,
    uint isStep,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    if (!(h > 0.0f))
        return;
    if (isStep != 0u && sweep >= 1u && (p.state->genStepConverged & (1u << (sweep - 1u))) == 0u)
        return;
    if (colorIdx >= p.state->numGenColors)
        return;

    const uint cBegin = p.genColorOffsets[colorIdx];
    const uint cEnd = p.genColorOffsets[colorIdx + 1u];
    const uint k = cBegin + gid.x * 64u + gtid.x;
    if (k >= cEnd)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float stepTol = (isStep != 0u && sweep >= 1u) ? (1.0e-4f * max(iter.lengthScale, 1.0e-3f)) : 0.0f;
    const uint convBit = (isStep != 0u && sweep >= 1u) ? (1u << sweep) : 0u;
    avbdEmbedSolveBodyPrimalSpv(p, iter, p.genColorBodies[k], iter.livePoses, invH * invH, stepTol, isStep != 0u, convBit);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrimalTailLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint isStep,
    uint sweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    if (!(h > 0.0f))
        return;
    if (isStep != 0u && sweep >= 1u && (p.state->genStepConverged & (1u << (sweep - 1u))) == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float invH2 = invH * invH;
    const float stepTol = (isStep != 0u && sweep >= 1u) ? (1.0e-4f * max(iter.lengthScale, 1.0e-3f)) : 0.0f;
    const uint convBit = (isStep != 0u && sweep >= 1u) ? (1u << sweep) : 0u;
    const uint tid = gtid.x;
    const uint numColors = p.state->numGenColors;
    const uint overflowCount = p.state->genOverflowCount;
    for (uint c = 0u; c < numColors; ++c)
    {
        const uint cBegin = p.genColorOffsets[c];
        const uint cEnd = p.genColorOffsets[c + 1u];
        if (c < AVBD_EMBED_MULTIWG_HEAD_CAP && (cEnd - cBegin) > AVBD_EMBED_MULTIWG_TAIL_THRESH)
            continue;
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
            avbdEmbedSolveBodyPrimalSpv(p, iter, p.genColorBodies[k], iter.livePoses, invH2, stepTol, isStep != 0u, convBit);
        pxgStorageGroupBarrier();
    }
    if (overflowCount > 0u)
    {
        if (tid == 0u)
        {
            for (uint k = 0u; k < overflowCount; ++k)
                avbdEmbedSolveBodyPrimalSpv(p, iter, p.genOverflowBodies[k], iter.livePoses, invH2, stepTol, isStep != 0u, convBit);
        }
        pxgStorageGroupBarrier();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepRefreshJointsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    if (!(h > 0.0f))
        return;
    if (sweep >= 1u && (p.state->genStepConverged & (1u << (sweep - 1u))) == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    avbdEmbedRefreshJointSpv(p, sharedDesc->iterativeData, jid, false, false, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepDualConvLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float totalDt = sharedDesc->dt;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : totalDt;
    if (!(h > 0.0f))
        return;
    if (sweep >= 1u && (p.state->genStepConverged & (1u << (sweep - 1u))) == 0u)
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    avbdEmbedUpdateJointDualSpv(p, iter, jid, h, totalDt, isTGS == 0u);
    if (sweep >= 1u)
    {
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
            return;
        AvbdGeneralJointRows* jr = &p.genRows[jid];
        AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
        const uint nRows = jr->numRows;
        if (nRows == 0u)
            return;
        const float tol = 1.0e-4f * max(iter.lengthScale, 1.0e-3f);
        AvbdEmbedJointEvalCache jc;
        avbdEmbedBuildJointEvalCacheSpv(jr, w, iter.livePoses, iter.bodiesCold,
            AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
        bool exceeded = false;
        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rf = avbdJrGetRowFlags(jr, r);
            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u)
                continue;
            const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
            const float err = ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u) ? ((C < 0.0f) ? -C : 0.0f) : abs(C);
            if (err > tol)
            {
                exceeded = true;
                break;
            }
        }
        if (exceeded)
        {
            uint oldV = 0u;
            InterlockedOr(((uint*)(&p.state->genStepConverged))[0], 1u << sweep, oldV);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepEndLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint iterIdx,
    uint posIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    if (!(h > 0.0f))
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (isTGS != 0u)
    {
        if (idx < numActive)
        {
            const uint b = p.genActiveBodies[idx];
            const AvbdEmbeddedBody eb = p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const AvbdGpuLivePose lp = poses[b];
            const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 angMom = pxgMat33Transform(eb.sqrtInertia0, wNew);
                primaryVelPool[outputOffset + b] = float4(vNew.x, vNew.y, vNew.z, angMom.x);
                float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                primaryVelPool[outputOffset + b + totalBodies] = curVel1;
            }
        }
        if (idx < p.rigidJointCount)
        {
            const uint jid = idx;
            const AvbdJointWork w = p.work[jid];
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
            {
                AvbdGeneralJointRows* jr = &p.genRows[jid];
                AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
                const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
                const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];
                const uint nRows = jr->numRows;

                PxgVec3 subLin = pxgVec3Zero();
                PxgVec3 subAng = pxgVec3Zero();
                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = avbdJrGetRowFlags(jr, r);
                    if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                        (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                        continue;
                    float force = jr->lambda[r];
                    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        const float pen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                        const float C = avbdEmbedEvalRowCSpv(jr, ex, w, r, poses, iter.bodiesCold);
                        force = clamp(pen * C, jr->minLambda[r], jr->maxLambda[r]);
                    }
                    const float imp = -force * h;
                    subLin = subLin + jr->jLinA[r] * imp;
                    subAng = subAng + jr->jAngA[r] * imp;
                }
                subAng = subAng - pxgCross(jr->body0WorldOffset, subLin);
                ex->accumLinImpulse = ex->accumLinImpulse + subLin;
                ex->accumAngImpulse = ex->accumAngImpulse + subAng;

                if (iterIdx == 0u)
                {
                    ex->substep0NbRows = nRows;
                    for (uint r = 0u; r < nRows; ++r)
                        ex->substep0Lambda[r] = jr->lambda[r];
                    ex->substep0Captured = 1u;
                }
            }
        }
    }
    else
    {
        if (idx < p.rigidJointCount)
        {
            const uint jid = idx;
            const AvbdJointWork w = p.work[jid];
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
            {
                AvbdGeneralJointRows* jr = &p.genRows[jid];
                AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
                const AvbdGpuBodyCold bcA = iter.bodiesCold[w.solver[0]];
                const AvbdGpuBodyCold bcB = iter.bodiesCold[w.solver[1]];
                const uint nRows = jr->numRows;

                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = avbdJrGetRowFlags(jr, r);
                    if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
                        continue;
                    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        const float pen = avbdEmbedDrivePenaltySpv(jr, w, r, bcA, bcB);
                        const float C = avbdEmbedEvalRowCSpv(jr, ex, w, r, poses, iter.bodiesCold);
                        ex->prevDriveForce[r] = clamp(pen * C, ex->origMinLambda[r], ex->origMaxLambda[r]);
                    }
                    else
                    {
                        const float nextAccum = (iterIdx == 0u) ? jr->lambda[r] : (ex->accumLambda[r] + jr->lambda[r]);
                        ex->accumLambda[r] = clamp(nextAccum, ex->origMinLambda[r], ex->origMaxLambda[r]);
                    }
                }

                if (iterIdx + 1u == posIters)
                {
                    PxgVec3 lin = pxgVec3Zero();
                    PxgVec3 ang = pxgVec3Zero();
                    for (uint r = 0u; r < nRows; ++r)
                    {
                        const uint rf = avbdJrGetRowFlags(jr, r);
                        if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                            (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                            continue;
                        const float force = ((rf & AVBD_GEN_ROW_DRIVE) != 0u) ? ex->prevDriveForce[r] : ex->accumLambda[r];
                        const float imp = -force * h;
                        lin = lin + jr->jLinA[r] * imp;
                        ang = ang + jr->jAngA[r] * imp;
                    }
                    ang = ang - pxgCross(jr->body0WorldOffset, lin);
                    ex->accumLinImpulse = lin;
                    ex->accumAngImpulse = ang;
                    ex->substep0NbRows = nRows;
                    for (uint r = 0u; r < nRows; ++r)
                        ex->substep0Lambda[r] = ex->accumLambda[r];
                    ex->substep0Captured = 1u;
                }
            }
        }
        if (idx < numActive)
        {
            const uint b = p.genActiveBodies[idx];
            AvbdEmbeddedBody* eb = &p.embedBodies[b];
            const AvbdGpuBodyCold bc = iter.bodiesCold[b];
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const AvbdGpuLivePose lp = poses[b];
            const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - eb->frameStartPose.p) * invH, bc.lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(eb->frameStartPose.q, lp.q) * invH, bc.lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 dLin = pxgVec3(
                    vNew.x - sd.initialLinVelXYZ_invMassW.x,
                    vNew.y - sd.initialLinVelXYZ_invMassW.y,
                    vNew.z - sd.initialLinVelXYZ_invMassW.z);
                const PxgVec3 dAng = pxgVec3(
                    wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
                    wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
                    wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
                const PxgVec3 dAngState = pxgMat33Transform(eb->sqrtInertia0, dAng);
                primaryVelPool[outputOffset + b] = float4(dLin.x, dLin.y, dLin.z, 0.0f);
                primaryVelPool[outputOffset + b + totalBodies] = float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
            }
            if (iterIdx + 1u == posIters)
            {
                eb->savedP = lp.p;
                eb->savedQ = lp.q;
            }
        }
        if (iterIdx + 1u == posIters)
        {
            const uint kinB = 1u + idx;
            if (kinB < bodyOffset)
            {
                p.embedBodies[kinB].savedP = poses[kinB].p;
                p.embedBodies[kinB].savedQ = poses[kinB].q;
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelBeginBodiesLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (idx < numActive)
    {
        const uint b = p.genActiveBodies[idx];
        const AvbdEmbeddedBody eb = p.embedBodies[b];
        AvbdGpuBodyCold* bc = &iter.bodiesCold[b];
        const PxgSolverTxIData txI = solverCoreDesc->solverBodyTxIDataPool[b];

        PxgVec3 pStart, vCur, wCur;
        PxgQuat qStart;
        if (isTGS != 0u)
        {
            pStart = eb.frameStartPose.p + txI.deltaBody2World.p;
            qStart = avbdQuatNormalized(txI.deltaBody2World.q * eb.frameStartPose.q);
            const float4 curVel0 = primaryVelPool[outputOffset + b];
            const float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
            vCur = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            wCur = pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(curVel0.w, curVel1.x, curVel1.y));
        }
        else
        {
            pStart = eb.savedP;
            qStart = eb.savedQ;
            const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
            const float4 dLin = primaryVelPool[outputOffset + b];
            const float4 dAngState = primaryVelPool[outputOffset + b + totalBodies];
            vCur = pxgVec3(
                sd.initialLinVelXYZ_invMassW.x + dLin.x,
                sd.initialLinVelXYZ_invMassW.y + dLin.y,
                sd.initialLinVelXYZ_invMassW.z + dLin.z);
            wCur = pxgVec3(
                sd.initialAngVelXYZ_penBiasClamp.x,
                sd.initialAngVelXYZ_penBiasClamp.y,
                sd.initialAngVelXYZ_penBiasClamp.z) +
                pxgMat33Transform(txI.sqrtInvInertia, pxgVec3(dAngState.x, dAngState.y, dAngState.z));
        }

        bc->startPose.p = pStart;
        bc->startPose.q = qStart;

        const PxgVec3 pHat = pStart + vCur * h;
        const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wCur, h);
        poses[b].p = pHat;
        poses[b].q = qHat;
        const PxgMat33 worldI = avbdEmbedComputeWorldInertia(bc->invInertia, qStart);

        AvbdGpuBodyPrimal bp;
        bp.target = pHat;
        bp.massInvH2 = (bc->invMass > 0.0f) ? (invH2 / bc->invMass) : 0.0f;
        bp.rotationTarget = qHat;
        bp.i00 = worldI.column0.x * invH2;
        bp.i11 = worldI.column1.y * invH2;
        bp.i22 = worldI.column2.z * invH2;
        bp.lockFlags = bc->lockFlags;
        bp.i01 = worldI.column0.y * invH2;
        bp.i02 = worldI.column0.z * invH2;
        bp.i12 = worldI.column1.z * invH2;
        bp.pad = 0.0f;
        iter.bodiesPrimal[b] = bp;
    }

    const uint kinB = 1u + idx;
    if (kinB < bodyOffset)
    {
        const AvbdEmbeddedBody eb = p.embedBodies[kinB];
        if (eb.isKinematic != 0u)
        {
            const PxgVec3 pStart = (isTGS != 0u) ? poses[kinB].p : eb.savedP;
            const PxgQuat qStart = (isTGS != 0u) ? poses[kinB].q : eb.savedQ;
            iter.bodiesCold[kinB].startPose.p = pStart;
            iter.bodiesCold[kinB].startPose.q = qStart;
            poses[kinB].p = pStart + eb.kinLinVel * h;
            poses[kinB].q = avbdEmbedIntegrateQuatExact(qStart, eb.kinAngVel, h);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelPrepJointsLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdJointWork w = p.work[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
    ex->pad[0] = ex->finiteSpring;
    ex->pad[1] = jr->jointFlags;
    ex->finiteSpring = 0u;

    jr->pLinA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgVec3Zero() : iter.bodiesCold[w.solver[0]].startPose.p;
    jr->qLinA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : iter.bodiesCold[w.solver[0]].startPose.q;
    jr->pLinB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgVec3Zero() : iter.bodiesCold[w.solver[1]].startPose.p;
    jr->qLinB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : iter.bodiesCold[w.solver[1]].startPose.q;

    const uint nRows = jr->numRows;
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = avbdJrGetRowFlags(jr, r);
        ex->savedC[r] = jr->C[r];
        ex->savedLambda[r] = jr->lambda[r];
        ex->savedRho[r] = jr->rho[r];
        ex->savedDriveK[r] = jr->driveK[r];
        avbdExSetSavedRowFlags(ex, r, rf);
        ex->driveBaseForce[r] = 0.0f;

        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u)
            continue;
        if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            jr->driveK[r] = 0.0f;
            if (!(jr->driveDOverDt[r] > 0.0f))
                avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_ACTIVE);
        }
        else if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
        {
            const float activeLoad = (isTGS != 0u) ? jr->lambda[r] : ex->accumLambda[r];
            if (abs(activeLoad) <= 1.0e-6f)
                avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_ACTIVE);
            jr->C[r] = 0.0f;
            jr->lambda[r] = 0.0f;
            jr->rho[r] = 0.0f;
            jr->minLambda[r] = ex->origMinLambda[r];
            jr->maxLambda[r] = ex->origMaxLambda[r];
        }
        else
        {
            avbdJrSetRowFlags(jr, r, rf & ~AVBD_GEN_ROW_POINT_LOCK);
            jr->C[r] = 0.0f;
            jr->lambda[r] = 0.0f;
            jr->rho[r] = 0.0f;
            jr->minLambda[r] = ex->origMinLambda[r];
            jr->maxLambda[r] = ex->origMaxLambda[r];
        }
    }
    avbdEmbedFinalizeJointCacheSpv(jr, w, iter.bodiesCold);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelDualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    if (p.state->numGenActiveBodies == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdJointWork w = p.work[jid];
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    AvbdGeneralJointRows* jr = &p.genRows[jid];
    AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
    const uint nRows = jr->numRows;
    if (nRows == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float invH2 = invH * invH;
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheSpv(jr, w, iter.livePoses, iter.bodiesCold,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = avbdJrGetRowFlags(jr, r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u)
            continue;
        float dualStep = jr->rho[r];
        avbdEmbedHardJointPenaltyCached(false, jr->rho[r],
            jr->invMob[r], jr->pointMinMass, jr->pointMaxMass, invH2, dualStep);
        const float C = avbdEmbedEvalRowCCachedSpv(jr, ex, w, r, jc);
        jr->lambda[r] = clamp(jr->lambda[r] + dualStep * C, jr->minLambda[r], jr->maxLambda[r]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelEndLaunch(
    PxgSolverCoreDesc* solverCoreDesc,
    float4* primaryVelPool,
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdJointProgram* pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdJointProgram p = *pPtr;
    const uint numActive = p.state->numGenActiveBodies;
    if (numActive == 0u)
        return;
    const float h = (isTGS != 0u) ? sharedDesc->stepDt : sharedDesc->dt;
    const float invH = (isTGS != 0u) ? sharedDesc->stepInvDtF32 : sharedDesc->invDtF32;
    if (!(h > 0.0f))
        return;

    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    AvbdGpuLivePose* poses = iter.livePoses;
    const uint bodyOffset = iter.bodyOffset;
    const uint totalBodies = solverCoreDesc->numSolverBodies;
    const uint outputOffset = solverCoreDesc->accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (idx < numActive)
    {
        const uint b = p.genActiveBodies[idx];
        const AvbdEmbeddedBody eb = p.embedBodies[b];
        const AvbdGpuBodyCold bc = iter.bodiesCold[b];
        const AvbdGpuLivePose lp = poses[b];
        const PxgVec3 vNew = avbdMaskLockedLinear((lp.p - bc.startPose.p) * invH, bc.lockFlags);
        const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(bc.startPose.q, lp.q) * invH, bc.lockFlags);
        if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
        {
            if (isTGS != 0u)
            {
                const PxgVec3 angMom = pxgMat33Transform(eb.sqrtInertia0, wNew);
                primaryVelPool[outputOffset + b] = float4(vNew.x, vNew.y, vNew.z, angMom.x);
                float4 curVel1 = primaryVelPool[outputOffset + b + totalBodies];
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                primaryVelPool[outputOffset + b + totalBodies] = curVel1;
            }
            else
            {
                const PxgSolverBodyData sd = solverCoreDesc->solverBodyDataPool[b];
                const PxgVec3 dLin = pxgVec3(
                    vNew.x - sd.initialLinVelXYZ_invMassW.x,
                    vNew.y - sd.initialLinVelXYZ_invMassW.y,
                    vNew.z - sd.initialLinVelXYZ_invMassW.z);
                const PxgVec3 dAng = pxgVec3(
                    wNew.x - sd.initialAngVelXYZ_penBiasClamp.x,
                    wNew.y - sd.initialAngVelXYZ_penBiasClamp.y,
                    wNew.z - sd.initialAngVelXYZ_penBiasClamp.z);
                const PxgVec3 dAngState = pxgMat33Transform(eb.sqrtInertia0, dAng);
                primaryVelPool[outputOffset + b] = float4(dLin.x, dLin.y, dLin.z, 0.0f);
                primaryVelPool[outputOffset + b + totalBodies] = float4(dAngState.x, dAngState.y, dAngState.z, 0.0f);
            }
        }
        poses[b].p = bc.startPose.p;
        poses[b].q = bc.startPose.q;
    }

    const uint kinB = 1u + idx;
    if (kinB < bodyOffset && p.embedBodies[kinB].isKinematic != 0u)
    {
        poses[kinB].p = iter.bodiesCold[kinB].startPose.p;
        poses[kinB].q = iter.bodiesCold[kinB].startPose.q;
    }

    if (idx < p.rigidJointCount)
    {
        const uint jid = idx;
        const AvbdJointWork w = p.work[jid];
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
        {
            AvbdGeneralJointRows* jr = &p.genRows[jid];
            AvbdEmbeddedJointExtra* ex = &p.embedExtra[jid];
            ex->finiteSpring = ex->pad[0];
            jr->jointFlags = ex->pad[1];
            const uint nRows = jr->numRows;
            for (uint r = 0u; r < nRows; ++r)
            {
                jr->C[r] = ex->savedC[r];
                jr->lambda[r] = ex->savedLambda[r];
                jr->rho[r] = ex->savedRho[r];
                jr->driveK[r] = ex->savedDriveK[r];
                avbdJrSetRowFlags(jr, r, avbdExGetSavedRowFlags(ex, r));
            }
        }
    }
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// Exact x64 MSVC Host-ABI byte offsets (verified via offsetof probe):
//   AvbdGpuLivePose        = 32B  (p@0, isDynamic@12, q@16)
//   AvbdGpuBodyPrimal      = 64B  (target@0, massInvH2@12, rotationTarget@16,
//                                  i00@32, i11@36, i22@40, lockFlags@44,
//                                  i01@48, i02@52, i12@56, pad@60)
//   AvbdGpuBodyCold        = 112B (startPose@0, vel@28, invMass@40, angVel@44,
//                                  maxCI@56, invInertia@60, lockFlags@72,
//                                  limits@76, nodeIndex@92, isDynamic@96)
//   AvbdGpuCounters        = 64B
//   SharedDesc<Avbd>       = 720B (dt@76, stepDt@80, invDtF32@84,
//                                  stepInvDtF32@88, lengthScale@92, iter@96)
//   IterativeSolveDataAvbd = 624B (livePoses@8, bodiesPrimal@16, bodiesCold@24,
//                                  counters@424, bodyOffset@532, lengthScale@556,
//                                  softCouplingRows@560..softFemAttachCapacity@620)
//   nativeJoint::Work      = 328B (solver@0, slot@8, wb@12, locked@16, flags@20,
//                                  linBreak@24, angBreak@28, invMassScale@32)
//   nativeJoint::History   = 216B (node@0, revision@8, mask@12, wb@16, numRows@20,
//                                  pointInit@24, anchor@32, pointLocalA@88,
//                                  pointLocalB@104, lambda@120, rho@168)
//   GeneralJointRows       = 1240B (jLinA@0, jAngA@144, jLinB@288, jAngB@432,
//                                   C@576, C0@624, lambda@672, rho@720,
//                                   minLambda@768, maxLambda@816, driveK@864,
//                                   driveDOverDt@912, driveVelTarget@960,
//                                   invMob@1056, pLinA@1104, pointMinMass@1116,
//                                   pLinB@1120, pointMaxMass@1132, qLinA@1136,
//                                   qLinB@1152, body0WorldOffset@1168, numRows@1180,
//                                   pointLocalA@1184, jointFlags@1196,
//                                   pointLocalB@1200, rowFlags@1216)
//   EmbeddedBody           = 128B (frameStartPose@0, kinLinVel@28, isKinematic@40,
//                                  kinAngVel@44, sqrtInertia0@60, savedP@96, savedQ@112)
//   EmbeddedJointExtra     = 632B (origMin@0, origMax@48, accumLambda@96,
//                                  prevDriveForce@144, driveBaseForce@192,
//                                  substep0Lambda@240, startC0@288, savedC@336,
//                                  savedLambda@384, savedRho@432, savedDriveK@480,
//                                  savedRowFlags@528, startC0Valid@540,
//                                  accumLinImpulse@552, substep0NbRows@564,
//                                  accumAngImpulse@568, substep0Captured@580,
//                                  finiteSpring@584, pad@588,
//                                  armWorldA@600, armWorldB@616)
//   DeviceState            = 72B  (numGenActiveBodies@40, numGenColors@44,
//                                  genOverflowCount@48, genAllPointLock@52,
//                                  genStepConverged@68)
//   Program                = 360B
// ===========================================================================

struct AvbdSharedDescWgsl
{
    float dt;
    float stepDt;
    float invDtF32;
    float stepInvDtF32;
    uint livePoses;
    uint bodiesPrimal;
    uint bodiesCold;
    uint blockSums;
    uint blockContactCounts;
    uint counters;
    uint bodyOffset;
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
};

uint avbdNodeIdWgsl(PxgNodeIndexWgsl n) { return n.lo; }
bool avbdNodeIsStaticWgsl(PxgNodeIndexWgsl n) { return n.lo == 0xFFFFFFFFu; }
bool avbdNodeIsArtiWgsl(PxgNodeIndexWgsl n) { return (n.hi & 1u) != 0u; }
uint avbdNodeArtiLinkIdWgsl(PxgNodeIndexWgsl n) { return n.hi >> 1u; }

AvbdSharedDescWgsl avbdLdSharedDescWgsl(uint w)
{
    AvbdSharedDescWgsl s;
    s.dt = pxgArenaF(w + 76u);
    s.stepDt = pxgArenaF(w + 80u);
    s.invDtF32 = pxgArenaF(w + 84u);
    s.stepInvDtF32 = pxgArenaF(w + 88u);
    const uint it = w + 96u;
    s.livePoses = pxgArenaU(it + 8u);
    s.bodiesPrimal = pxgArenaU(it + 16u);
    s.bodiesCold = pxgArenaU(it + 24u);
    s.blockSums = pxgArenaU(it + 176u);
    s.blockContactCounts = pxgArenaU(it + 184u);
    s.counters = pxgArenaU(it + 424u);
    s.bodyOffset = pxgArenaU(it + 532u);
    s.lengthScale = pxgArenaF(it + 556u);
    s.softCouplingRows = pxgArenaU(it + 560u);
    s.softFemAttachRows = pxgArenaU(it + 568u);
    s.softCouplingCounters = pxgArenaU(it + 576u);
    s.softCouplingCounts = pxgArenaU(it + 584u);
    s.softCouplingOffsets = pxgArenaU(it + 592u);
    s.softCouplingCursors = pxgArenaU(it + 600u);
    s.softCouplingRowIds = pxgArenaU(it + 608u);
    s.softCouplingCapacity = pxgArenaU(it + 616u);
    s.softFemAttachCapacity = pxgArenaU(it + 620u);
    s.particleContactRows = pxgArenaU(it + 624u);
    s.particleRigidWrenches = pxgArenaU(it + 632u);
    s.particleContactCount = pxgArenaU(it + 640u);
    s.particleDynContactCounter = pxgArenaU(it + 648u);
    s.particleContactCapacity = pxgArenaU(it + 656u);
    s.overflowReport = pxgArenaU(it + 664u);
    s.maxVelocityIterations = pxgArenaU(it + 672u);
    s.maxPositionIterationsCap = pxgArenaU(it + 676u);
    s.maxVelocityIterationsCap = pxgArenaU(it + 680u);
    s.configFlags = pxgArenaU(it + 684u);
    s.penaltyScale = pxgArenaF(it + 688u);
    s.chebyshevRho = pxgArenaF(it + 692u);
    s.particleBoundaryStiffnessScale = pxgArenaF(it + 696u);
    s.particleSplitImpulseThreshold = pxgArenaF(it + 700u);
    s.particleVelocityFilterRatio = pxgArenaF(it + 704u);
    s.particleVelocityFilterScale = pxgArenaF(it + 708u);
    return s;
}

struct AvbdProgramWgsl
{
    uint pre;
    uint work;
    uint history;
    uint status;
    uint state;
    uint bodyJointCount;
    uint bodyJointIds;
    uint bodyGroupId;
    uint genRows;
    uint genScratch1d;
    uint artiHistory;
    uint artiJointOwner;
    uint genBodyJointOffsets;
    uint genBodyJointCursors;
    uint genBodyJointIds;
    uint genActiveBodies;
    uint genBodyColors;
    uint genColorCounts;
    uint genColorRoundCounts;
    uint genColorOffsets;
    uint genColorCursors;
    uint genColorBodies;
    uint genOverflowBodies;
    uint genChebyPrevP;
    uint genChebyPrevPrevP;
    uint genChebyPrevQ;
    uint genChebyPrevPrevQ;
    uint embedBodies;
    uint embedExtra;
    uint historySlots;
    uint count;
    uint rigidJointCount;
    uint staticCount;
    uint artiExtJointCount;
    uint artiIntJointCount;
    uint totalRigidJoints;
    uint totalArtiJoints;
    uint maxArtiLinks;
    uint totalArtiHistorySlots;
    uint nodes;
    uint edges;
    uint writebacks;
    uint unsupported;
    uint dense;
    uint revision;
    uint maxGenJointRefs;
};

AvbdProgramWgsl avbdLdProgramWgsl(uint w)
{
    AvbdProgramWgsl p;
    p.pre = pxgArenaU(w + 0u);
    p.work = pxgArenaU(w + 8u);
    p.history = pxgArenaU(w + 16u);
    p.status = pxgArenaU(w + 24u);
    p.state = pxgArenaU(w + 32u);
    p.bodyJointCount = pxgArenaU(w + 40u);
    p.bodyJointIds = pxgArenaU(w + 48u);
    p.bodyGroupId = pxgArenaU(w + 56u);
    p.genRows = pxgArenaU(w + 104u);
    p.genScratch1d = pxgArenaU(w + 112u);
    p.artiHistory = pxgArenaU(w + 120u);
    p.artiJointOwner = pxgArenaU(w + 128u);
    p.genBodyJointOffsets = pxgArenaU(w + 136u);
    p.genBodyJointCursors = pxgArenaU(w + 144u);
    p.genBodyJointIds = pxgArenaU(w + 152u);
    p.genActiveBodies = pxgArenaU(w + 160u);
    p.genBodyColors = pxgArenaU(w + 168u);
    p.genColorCounts = pxgArenaU(w + 176u);
    p.genColorRoundCounts = pxgArenaU(w + 184u);
    p.genColorOffsets = pxgArenaU(w + 192u);
    p.genColorCursors = pxgArenaU(w + 200u);
    p.genColorBodies = pxgArenaU(w + 208u);
    p.genOverflowBodies = pxgArenaU(w + 216u);
    p.genChebyPrevP = pxgArenaU(w + 224u);
    p.genChebyPrevPrevP = pxgArenaU(w + 232u);
    p.genChebyPrevQ = pxgArenaU(w + 240u);
    p.genChebyPrevPrevQ = pxgArenaU(w + 248u);
    p.embedBodies = pxgArenaU(w + 256u);
    p.embedExtra = pxgArenaU(w + 264u);
    p.historySlots = pxgArenaU(w + 272u);
    p.count = pxgArenaU(w + 276u);
    p.rigidJointCount = pxgArenaU(w + 280u);
    p.staticCount = pxgArenaU(w + 284u);
    p.artiExtJointCount = pxgArenaU(w + 288u);
    p.artiIntJointCount = pxgArenaU(w + 292u);
    p.totalRigidJoints = pxgArenaU(w + 296u);
    p.totalArtiJoints = pxgArenaU(w + 300u);
    p.maxArtiLinks = pxgArenaU(w + 304u);
    p.totalArtiHistorySlots = pxgArenaU(w + 308u);
    p.nodes = pxgArenaU(w + 312u);
    p.edges = pxgArenaU(w + 316u);
    p.writebacks = pxgArenaU(w + 320u);
    p.unsupported = pxgArenaU(w + 324u);
    p.dense = pxgArenaU(w + 328u);
    p.revision = pxgArenaU(w + 332u);
    p.maxGenJointRefs = pxgArenaU(w + 352u);
    return p;
}

struct AvbdWorkMetaWgsl
{
    uint solver0;
    uint solver1;
    uint slot;
    uint wb;
    uint locked;
    uint flags;
    float linBreakForce;
    float angBreakForce;
    float4 invMassScale;
};

AvbdWorkMetaWgsl avbdLdWorkMetaWgsl(uint base)
{
    AvbdWorkMetaWgsl w;
    w.solver0 = pxgArenaU(base + 0u);
    w.solver1 = pxgArenaU(base + 4u);
    w.slot = pxgArenaU(base + 8u);
    w.wb = pxgArenaU(base + 12u);
    w.locked = pxgArenaU(base + 16u);
    w.flags = pxgArenaU(base + 20u);
    w.linBreakForce = pxgArenaF(base + 24u);
    w.angBreakForce = pxgArenaF(base + 28u);
    w.invMassScale = pxgArenaLdFloat4(base + 32u);
    return w;
}

void avbdStWorkMetaWgsl(uint base, AvbdWorkMetaWgsl w)
{
    pxgArenaSetU(base + 0u, w.solver0);
    pxgArenaSetU(base + 4u, w.solver1);
    pxgArenaSetU(base + 8u, w.slot);
    pxgArenaSetU(base + 12u, w.wb);
    pxgArenaSetU(base + 16u, w.locked);
    pxgArenaSetU(base + 20u, w.flags);
    pxgArenaSetF(base + 24u, w.linBreakForce);
    pxgArenaSetF(base + 28u, w.angBreakForce);
    pxgArenaStFloat4(base + 32u, w.invMassScale);
}

struct AvbdBodyPrimalWgsl
{
    PxgVec3 target;
    float massInvH2;
    PxgQuat rotationTarget;
    float i00, i11, i22;
    uint lockFlags;
    float i01, i02, i12;
};

AvbdBodyPrimalWgsl avbdLdBodyPrimalWgsl(uint base)
{
    AvbdBodyPrimalWgsl bp;
    bp.target = pxgArenaLdVec3(base + 0u);
    bp.massInvH2 = pxgArenaF(base + 12u);
    bp.rotationTarget = pxgArenaLdQuat(base + 16u);
    bp.i00 = pxgArenaF(base + 32u);
    bp.i11 = pxgArenaF(base + 36u);
    bp.i22 = pxgArenaF(base + 40u);
    bp.lockFlags = pxgArenaU(base + 44u);
    bp.i01 = pxgArenaF(base + 48u);
    bp.i02 = pxgArenaF(base + 52u);
    bp.i12 = pxgArenaF(base + 56u);
    return bp;
}

void avbdStBodyPrimalWgsl(uint base, AvbdBodyPrimalWgsl bp)
{
    pxgArenaStVec3(base + 0u, bp.target);
    pxgArenaSetF(base + 12u, bp.massInvH2);
    pxgArenaStQuat(base + 16u, bp.rotationTarget);
    pxgArenaSetF(base + 32u, bp.i00);
    pxgArenaSetF(base + 36u, bp.i11);
    pxgArenaSetF(base + 40u, bp.i22);
    pxgArenaSetU(base + 44u, bp.lockFlags);
    pxgArenaSetF(base + 48u, bp.i01);
    pxgArenaSetF(base + 52u, bp.i02);
    pxgArenaSetF(base + 56u, bp.i12);
    pxgArenaSetF(base + 60u, 0.0f);
}

float avbdEmbedComputeJointRowInvMobWgsl(
    PxgVec3 jLinA, PxgVec3 jAngA, PxgVec3 jLinB, PxgVec3 jAngB,
    uint bcABase, uint bcBBase, AvbdWorkMetaWgsl w)
{
    const bool dynA = pxgArenaU(bcABase + 96u) != 0u;
    const bool dynB = pxgArenaU(bcBBase + 96u) != 0u;
    const float mobA = dynA
        ? avbdEmbedScaledEndpointMobility(pxgArenaF(bcABase + 40u), pxgArenaLdVec3(bcABase + 60u),
            pxgArenaLdQuat(bcABase + 0u), jLinA, jAngA, w.invMassScale.x, w.invMassScale.y)
        : 0.0f;
    const float mobB = dynB
        ? avbdEmbedScaledEndpointMobility(pxgArenaF(bcBBase + 40u), pxgArenaLdVec3(bcBBase + 60u),
            pxgArenaLdQuat(bcBBase + 0u), jLinB, jAngB, w.invMassScale.z, w.invMassScale.w)
        : 0.0f;
    const float mob = mobA + mobB;
    return (avbdIsFiniteF(mob) && mob > 1.0e-12f) ? (1.0f / mob) : 0.0f;
}

void avbdEmbedFinalizeJointCacheWgsl(uint jrBase, AvbdWorkMetaWgsl w, uint bodiesColdBase)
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

float avbdEmbedDrivePenaltyCachedWgsl(uint jrBase, uint r)
{
    float pen = pxgArenaF(jrBase + 864u + r * 4u) + pxgArenaF(jrBase + 912u + r * 4u);
    if (!(pen > 0.0f))
        return 0.0f;
    const float im = pxgArenaF(jrBase + 1056u + r * 4u);
    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_ACCEL_DRIVE) != 0u && im > 0.0f)
        pen *= im;
    return pen;
}

float avbdEmbedDrivePenaltyWgsl(uint jrBase, AvbdWorkMetaWgsl w, uint r, uint bcABase, uint bcBBase)
{
    float pen = pxgArenaF(jrBase + 864u + r * 4u) + pxgArenaF(jrBase + 912u + r * 4u);
    if (!(pen > 0.0f))
        return 0.0f;
    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_ACCEL_DRIVE) != 0u)
    {
        const bool dynA = pxgArenaU(bcABase + 96u) != 0u;
        const bool dynB = pxgArenaU(bcBBase + 96u) != 0u;
        const float mobA = dynA
            ? avbdEmbedScaledEndpointMobility(pxgArenaF(bcABase + 40u), pxgArenaLdVec3(bcABase + 60u),
                pxgArenaLdQuat(bcABase + 0u), pxgArenaLdVec3(jrBase + 0u + r * 12u),
                pxgArenaLdVec3(jrBase + 144u + r * 12u), w.invMassScale.x, w.invMassScale.y)
            : 0.0f;
        const float mobB = dynB
            ? avbdEmbedScaledEndpointMobility(pxgArenaF(bcBBase + 40u), pxgArenaLdVec3(bcBBase + 60u),
                pxgArenaLdQuat(bcBBase + 0u), pxgArenaLdVec3(jrBase + 288u + r * 12u),
                pxgArenaLdVec3(jrBase + 432u + r * 12u), w.invMassScale.z, w.invMassScale.w)
            : 0.0f;
        const float mobility = mobA + mobB;
        if (avbdIsFiniteF(mobility) && mobility > 1.0e-12f)
            pen /= mobility;
    }
    return pen;
}

void avbdEmbedBuildJointEvalCacheWgsl(
    uint jrBase, AvbdWorkMetaWgsl w, uint posesBase, uint bodiesColdBase,
    uint overrideBody, bool hasOverride, PxgTransform overridePose,
    bool needVelDelta, bool needSelfQErr,
    out AvbdEmbedJointEvalCache outJc)
{
    const uint bA = w.solver0;
    const uint bB = w.solver1;
    const bool staticA = (w.flags & AVBD_WORK_STATIC_A) != 0u;
    const bool staticB = (w.flags & AVBD_WORK_STATIC_B) != 0u;

    PxgTransform tA = avbdTransformIdentity();
    PxgTransform tB = avbdTransformIdentity();
    if (!staticA)
    {
        if (hasOverride && bA == overrideBody)
            tA = overridePose;
        else
        {
            const uint lp = posesBase + bA * 32u;
            tA.p = pxgArenaLdVec3(lp + 0u);
            tA.q = pxgArenaLdQuat(lp + 16u);
        }
    }
    if (!staticB)
    {
        if (hasOverride && bB == overrideBody)
            tB = overridePose;
        else
        {
            const uint lp = posesBase + bB * 32u;
            tB.p = pxgArenaLdVec3(lp + 0u);
            tB.q = pxgArenaLdQuat(lp + 16u);
        }
    }

    const uint jFlags = pxgArenaU(jrBase + 1196u);
    if ((jFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u)
    {
        const PxgVec3 pLocA = pxgArenaLdVec3(jrBase + 1184u);
        const PxgVec3 pLocB = pxgArenaLdVec3(jrBase + 1200u);
        const PxgVec3 armA = staticA ? pxgVec3Zero() : pxgQuatRotate(tA.q, pLocA);
        const PxgVec3 armB = staticB ? pxgVec3Zero() : pxgQuatRotate(tB.q, pLocB);
        const PxgVec3 pA = staticA ? pLocA : (tA.p + armA);
        const PxgVec3 pB = staticB ? pLocB : (tB.p + armB);
        outJc.anchorDiff = pA - pB;
        outJc.selfArm = (bA == overrideBody) ? armA : armB;
    }
    else
    {
        outJc.anchorDiff = pxgVec3Zero();
        outJc.selfArm = pxgVec3Zero();
    }

    const bool purePointLock = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u) && ((jFlags & AVBD_GEN_JOINT_POINT_LOCK) != 0u);
    if (!purePointLock)
    {
        if (!staticA)
        {
            outJc.dPosA = tA.p - pxgArenaLdVec3(jrBase + 1104u);
            outJc.dRotA = avbdEmbedQuatDeltaApply(pxgArenaLdQuat(jrBase + 1136u), tA.q);
        }
        else { outJc.dPosA = pxgVec3Zero(); outJc.dRotA = pxgVec3Zero(); }
        if (!staticB)
        {
            outJc.dPosB = tB.p - pxgArenaLdVec3(jrBase + 1120u);
            outJc.dRotB = avbdEmbedQuatDeltaApply(pxgArenaLdQuat(jrBase + 1152u), tB.q);
        }
        else { outJc.dPosB = pxgVec3Zero(); outJc.dRotB = pxgVec3Zero(); }
    }
    else
    {
        outJc.dPosA = pxgVec3Zero(); outJc.dRotA = pxgVec3Zero();
        outJc.dPosB = pxgVec3Zero(); outJc.dRotB = pxgVec3Zero();
    }

    if (needSelfQErr && !purePointLock)
    {
        const bool isA = (bA == overrideBody);
        const PxgQuat qLin = isA ? pxgArenaLdQuat(jrBase + 1136u) : pxgArenaLdQuat(jrBase + 1152u);
        const PxgQuat qCur = isA ? tA.q : tB.q;
        if (avbdQuatEqOrNeg(qLin, qCur))
            outJc.qErrSelf = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        else
        {
            PxgQuat err = qCur * pxgQuatConjugate(qLin);
            if (err.w < 0.0f) err = -err;
            outJc.qErrSelf = err;
        }
    }
    else
    {
        outJc.qErrSelf = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    }

    if (needVelDelta && (jFlags & AVBD_GEN_JOINT_HAS_DRIVE) != 0u)
    {
        outJc.hasVel = 1u;
        if (!staticA)
        {
            const uint bcA = bodiesColdBase + bA * 112u;
            outJc.vPosA = tA.p - pxgArenaLdVec3(bcA + 16u);
            outJc.vRotA = avbdEmbedQuatDeltaApply(pxgArenaLdQuat(bcA + 0u), tA.q);
        }
        else { outJc.vPosA = pxgVec3Zero(); outJc.vRotA = pxgVec3Zero(); }
        if (!staticB)
        {
            const uint bcB = bodiesColdBase + bB * 112u;
            outJc.vPosB = tB.p - pxgArenaLdVec3(bcB + 16u);
            outJc.vRotB = avbdEmbedQuatDeltaApply(pxgArenaLdQuat(bcB + 0u), tB.q);
        }
        else { outJc.vPosB = pxgVec3Zero(); outJc.vRotB = pxgVec3Zero(); }
    }
    else
    {
        outJc.hasVel = 0u;
        outJc.vPosA = pxgVec3Zero(); outJc.vRotA = pxgVec3Zero();
        outJc.vPosB = pxgVec3Zero(); outJc.vRotB = pxgVec3Zero();
    }
}

float avbdEmbedEvalRowCCachedWgsl(uint jrBase, uint exBase, AvbdWorkMetaWgsl w, uint r, AvbdEmbedJointEvalCache jc)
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
        const float velTarget = pxgArenaF(jrBase + 960u + r * 4u);
        if (pxgArenaU(exBase + 584u) != 0u && pxgArenaLdU8(exBase + 540u + r) != 0u)
        {
            return avbdEmbedFiniteSpringResidual(k, dOverDt, posC, pxgArenaF(exBase + 288u + r * 4u), velTarget);
        }
        float velC = -velTarget;
        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
            velC += pxgDot(jLinA, jc.vPosA) + pxgDot(jAngA, jc.vRotA);
        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
            velC += pxgDot(jLinB, jc.vPosB) + pxgDot(jAngB, jc.vRotB);
        return (k * posC + dOverDt * velC) / total;
    }
    return posC;
}

float avbdEmbedEvalRowCWgsl(uint jrBase, uint exBase, AvbdWorkMetaWgsl w, uint r, uint posesBase, uint bodiesColdBase)
{
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, posesBase, bodiesColdBase,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), (pxgArenaU(exBase + 584u) == 0u), false, jc);
    return avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
}

groupshared Atomic<uint> gAvbdEmbedExceeded;

void avbdEmbedStU8Owned(uint byteAddr, uint val)
{
    const uint shift = (byteAddr & 3u) * 8u;
    const uint wordAddr = byteAddr & ~3u;
    const uint cur = pxgArenaU(wordAddr);
    pxgArenaSetU(wordAddr, (cur & ~(0xFFu << shift)) | ((val & 0xFFu) << shift));
}

bool avbdEmbedRefreshJointWgsl<let kInitFromHistory : bool>(AvbdProgramWgsl p, AvbdSharedDescWgsl s, uint jid,
    bool beginSubstep, float h, float totalDt, bool isPgsMode)
{
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    const uint jrBase = p.genRows + jid * 1240u;
    const uint exBase = p.embedExtra + jid * 632u;
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
    {
        pxgArenaSetU(jrBase + 1180u, 0u);
        return true;
    }

    const uint bA = w.solver0;
    const uint bB = w.solver1;
    const float invH = (h > 0.0f) ? (1.0f / h) : 0.0f;
    const float invTotalDt = (totalDt > 0.0f) ? (1.0f / totalDt) : 0.0f;
    const bool hasHistSlot = kInitFromHistory && (p.history != 0u) && (w.wb < p.historySlots);

    if ((w.flags & AVBD_WORK_CPU_PREPPED) != 0u)
    {
        const uint preConstraintData = pxgArenaU(p.pre + 184u);
        const uint preConstraintRows = pxgArenaU(p.pre + 192u);
        const uint cdBase = preConstraintData + w.slot * 64u;
        const uint4 meta = pxgArenaLdUint4(cdBase + 48u);
        const uint nbRows = min(meta.x, AVBD_EMBED_MAX_GEN_ROWS);
        const uint rowStart = meta.z;

        if (!kInitFromHistory)
        {
            if ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_POINT_LOCK) != 0u)
            {
                PxgTransform poseA = avbdTransformIdentity();
                PxgTransform poseB = avbdTransformIdentity();
                if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
                {
                    const uint lpA = s.livePoses + bA * 32u;
                    poseA.p = pxgArenaLdVec3(lpA + 0u);
                    poseA.q = pxgArenaLdQuat(lpA + 16u);
                }
                if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
                {
                    const uint lpB = s.livePoses + bB * 32u;
                    poseB.p = pxgArenaLdVec3(lpB + 0u);
                    poseB.q = pxgArenaLdQuat(lpB + 16u);
                }
                const PxgVec3 ptLA = pxgArenaLdVec3(jrBase + 1184u);
                const PxgVec3 ptLB = pxgArenaLdVec3(jrBase + 1200u);
                const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, ptLA);
                const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, ptLB);
                const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? ptLA : (poseA.p + armA);
                const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? ptLB : (poseB.p + armB);
                const PxgVec3 diff = pA - pB;
                pxgArenaStVec3(jrBase + 1168u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? ptLA : armA);
                pxgArenaStVec3(exBase + 600u, armA);
                pxgArenaStVec3(exBase + 616u, armB);
                const uint bcA = s.bodiesCold + bA * 112u;
                const uint bcB = s.bodiesCold + bB * 112u;
                const uint nRowsPL = pxgArenaU(jrBase + 1180u);
                for (uint r = 0u; r < nRowsPL; ++r)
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
                        pxgArenaSetF(jrBase + 1056u + r * 4u,
                            avbdEmbedComputeJointRowInvMobWgsl(axis, jAA, pxgArenaLdVec3(jrBase + 288u + r * 12u), jAB, bcA, bcB, w));
                        if (!avbdIsFiniteF(cVal))
                            return false;
                    }
                }
            }
            const uint lim = min(pxgArenaU(jrBase + 1180u), nbRows);
            for (uint r = 0u; r < lim; ++r)
            {
                const uint c1d = preConstraintRows + (rowStart + r) * 80u;
                if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float k = max(pxgArenaF(c1d + 64u), 0.0f);
                    const float dOverH = max(pxgArenaF(c1d + 68u), 0.0f) * invH;
                    pxgArenaSetF(jrBase + 864u + r * 4u, k);
                    pxgArenaSetF(jrBase + 912u + r * 4u, dOverH);
                    pxgArenaSetF(jrBase + 960u + r * 4u, pxgArenaF(c1d + 28u) * h);
                    pxgArenaSetF(jrBase + 720u + r * 4u, k + dOverH);
                    if (pxgArenaU(exBase + 584u) != 0u && (beginSubstep || pxgArenaLdU8(exBase + 540u + r) == 0u))
                    {
                        float posC = pxgArenaF(jrBase + 576u + r * 4u);
                        if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
                        {
                            const uint lpA = s.livePoses + bA * 32u;
                            posC += pxgDot(pxgArenaLdVec3(jrBase + 0u + r * 12u), pxgArenaLdVec3(lpA + 0u) - pxgArenaLdVec3(jrBase + 1104u));
                            posC += pxgDot(pxgArenaLdVec3(jrBase + 144u + r * 12u), avbdEmbedQuatDeltaApply(pxgArenaLdQuat(jrBase + 1136u), pxgArenaLdQuat(lpA + 16u)));
                        }
                        if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
                        {
                            const uint lpB = s.livePoses + bB * 32u;
                            posC += pxgDot(pxgArenaLdVec3(jrBase + 288u + r * 12u), pxgArenaLdVec3(lpB + 0u) - pxgArenaLdVec3(jrBase + 1120u));
                            posC += pxgDot(pxgArenaLdVec3(jrBase + 432u + r * 12u), avbdEmbedQuatDeltaApply(pxgArenaLdQuat(jrBase + 1152u), pxgArenaLdQuat(lpB + 16u)));
                        }
                        pxgArenaSetF(exBase + 288u + r * 4u, posC);
                        avbdEmbedStU8Owned(exBase + 540u + r, 1u);
                    }
                }
            }
            if (beginSubstep)
                avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
            return true;
        }

        const PxgTransform startA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(p.embedBodies + bA * 128u);
        const PxgTransform startB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? avbdTransformIdentity() : pxgArenaLdTransform(p.embedBodies + bB * 128u);
        const float4 raF = pxgArenaLdFloat4(cdBase + 16u);
        const float4 rbF = pxgArenaLdFloat4(cdBase + 32u);
        const PxgVec3 rAWorld = pxgVec3(raF.x, raF.y, raF.z);
        const PxgVec3 rBWorld = pxgVec3(rbF.x, rbF.y, rbF.z);
        const PxgVec3 localA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? rAWorld : pxgQuatRotateInv(startA.q, rAWorld);
        const PxgVec3 localB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? rBWorld : pxgQuatRotateInv(startB.q, rBWorld);
        const PxgVec3 startPA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? localA : (startA.p + rAWorld);
        const PxgVec3 startPB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? localB : (startB.p + rBWorld);
        const PxgVec3 startDiff = startPA - startPB;
        const float angTolA = 1.0e-3f * (1.0f + sqrt(pxgDot(rAWorld, rAWorld)));
        const float angTolB = 1.0e-3f * (1.0f + sqrt(pxgDot(rBWorld, rBWorld)));
        const float errTol = 1.0e-3f * (1.0f + sqrt(pxgDot(startDiff, startDiff)));

        pxgArenaStVec3(jrBase + 1104u, startA.p);
        pxgArenaStQuat(jrBase + 1136u, startA.q);
        pxgArenaStVec3(jrBase + 1120u, startB.p);
        pxgArenaStQuat(jrBase + 1152u, startB.q);
        pxgArenaStVec3(jrBase + 1184u, localA);
        pxgArenaStVec3(jrBase + 1200u, localB);
        pxgArenaStVec3(jrBase + 1168u, rAWorld);
        pxgArenaStVec3(exBase + 600u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : rAWorld);
        pxgArenaStVec3(exBase + 616u, (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : rBWorld);
        pxgArenaSetU(jrBase + 1180u, nbRows);

        bool finiteSprings = (nbRows > 0u);
        uint pointLockMask = 0u;
        uint pointLockCount = 0u;
        PxgVec3 pointLockAxes[3];
        for (uint r = 0u; r < nbRows; ++r)
        {
            const uint c1d = preConstraintRows + (rowStart + r) * 80u;
            const uint flg = pxgArenaLdU16(c1d + 72u);
            finiteSprings = finiteSprings &&
                ((flg & PXG_1D_eSPRING) != 0u) &&
                (pxgArenaF(c1d + 64u) > 0.0f) &&
                (pxgArenaF(c1d + 44u) < 0.0f) && (pxgArenaF(c1d + 60u) > 0.0f);
        }
        pxgArenaSetU(exBase + 584u, finiteSprings ? 1u : 0u);

        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bA * 112u + 92u);
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bB * 112u + 92u);
        bool canWarm = false;
        const uint hBase = p.history + w.wb * 216u;
        if (hasHistSlot)
        {
            canWarm = (pxgArenaU(hBase + 16u) == w.wb) && (pxgArenaU(hBase + 8u) == p.revision) &&
                (pxgArenaU(hBase + 20u) == nbRows) &&
                (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB);
        }

        for (uint r = 0u; r < nbRows; ++r)
        {
            const uint c1d = preConstraintRows + (rowStart + r) * 80u;
            const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
            const float geomErr = pxgArenaF(c1d + 12u);
            const PxgVec3 ang0 = pxgArenaLdVec3(c1d + 16u);
            const float velTgt = pxgArenaF(c1d + 28u);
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

            float lam = 0.0f;
            float rho = AVBD_EMBED_RHO_INIT;
            pxgArenaSetF(exBase + 96u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 144u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 192u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 288u + r * 4u, geomErr);
            avbdEmbedStU8Owned(exBase + 540u + r, finiteSprings ? 1u : 0u);

            if ((c1dFlags & PXG_1D_eSPRING) != 0u)
            {
                rFlags |= AVBD_GEN_ROW_DRIVE;
                const float k = max(mods0, 0.0f);
                const float dOverH = max(mods1, 0.0f) * invH;
                pxgArenaSetF(jrBase + 864u + r * 4u, k);
                pxgArenaSetF(jrBase + 912u + r * 4u, dOverH);
                pxgArenaSetF(jrBase + 960u + r * 4u, velTgt * h);
                if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u) rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
                if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
                {
                    maxL = min(maxL, 0.0f);
                    rFlags |= AVBD_GEN_ROW_UNILATERAL;
                }
                else if ((w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && invTotalDt > 0.0f)
                {
                    minL *= invTotalDt;
                    maxL *= invTotalDt;
                }
                rho = k + dOverH;
                if (!(rho > 0.0f)) rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            }
            else
            {
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
                if (canWarm)
                {
                    lam = 0.0f;
                    rho = clamp(pxgArenaF(hBase + 168u + r * 4u) * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                lam = clamp(lam, minL, maxL);

                const PxgVec3 linDiff = lin0 - lin1;
                if ((rFlags & AVBD_GEN_ROW_UNILATERAL) == 0u &&
                    velTgt == 0.0f &&
                    abs(pxgDot(lin0, lin0) - 1.0f) < 1.0e-3f &&
                    pxgDot(linDiff, linDiff) < 1.0e-6f)
                {
                    const PxgVec3 dAngA = ang0 - pxgCross(rAWorld, lin0);
                    const PxgVec3 dAngB = ang1 - pxgCross(rBWorld, lin1);
                    const bool okA = ((w.flags & AVBD_WORK_STATIC_A) != 0u) || (sqrt(pxgDot(dAngA, dAngA)) <= angTolA);
                    const bool okB = ((w.flags & AVBD_WORK_STATIC_B) != 0u) || (sqrt(pxgDot(dAngB, dAngB)) <= angTolB);
                    if (okA && okB && abs(geomErr - pxgDot(lin0, startDiff)) <= errTol)
                    {
                        if (pointLockCount < 3u)
                            pointLockAxes[pointLockCount] = lin0;
                        ++pointLockCount;
                        pointLockMask |= (1u << r);
                    }
                }
            }

            pxgArenaSetF(exBase + 0u + r * 4u, minL);
            pxgArenaSetF(exBase + 48u + r * 4u, maxL);
            pxgArenaSetF(jrBase + 768u + r * 4u, minL);
            pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
            pxgArenaSetF(jrBase + 672u + r * 4u, lam);
            pxgArenaSetF(jrBase + 720u + r * 4u, rho);
            avbdEmbedStU8Owned(jrBase + 1216u + r, rFlags);

            if (!avbdIsFiniteV3(lin0) || !avbdIsFiniteV3(ang0) ||
                !avbdIsFiniteV3(lin1) || !avbdIsFiniteV3(ang1) || !avbdIsFiniteF(geomErr))
                return false;
        }
        if (pointLockCount == 3u &&
            abs(pxgDot(pointLockAxes[0], pointLockAxes[1])) < 1.0e-2f &&
            abs(pxgDot(pointLockAxes[0], pointLockAxes[2])) < 1.0e-2f &&
            abs(pxgDot(pointLockAxes[1], pointLockAxes[2])) < 1.0e-2f)
        {
            for (uint r = 0u; r < nbRows; ++r)
            {
                if ((pointLockMask & (1u << r)) != 0u)
                    avbdEmbedStU8Owned(jrBase + 1216u + r, pxgArenaLdU8(jrBase + 1216u + r) | AVBD_GEN_ROW_POINT_LOCK);
            }
        }
        avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
        return true;
    }

    // GPU-prepped D6 rigid joint.
    const uint jBase = pxgArenaU(p.pre + 216u) + w.slot * 448u;
    PxgTransform c2b0;
    c2b0.q = pxgArenaLdQuat(jBase + 16u);
    c2b0.p = pxgArenaLdVec3(jBase + 32u);
    PxgTransform c2b1;
    c2b1.q = pxgArenaLdQuat(jBase + 48u);
    c2b1.p = pxgArenaLdVec3(jBase + 64u);

    PxgTransform poseA = avbdTransformIdentity();
    PxgTransform poseB = avbdTransformIdentity();
    if ((w.flags & AVBD_WORK_STATIC_A) == 0u)
    {
        const uint lpA = s.livePoses + bA * 32u;
        poseA.p = pxgArenaLdVec3(lpA + 0u);
        poseA.q = pxgArenaLdQuat(lpA + 16u);
    }
    if ((w.flags & AVBD_WORK_STATIC_B) == 0u)
    {
        const uint lpB = s.livePoses + bB * 32u;
        poseB.p = pxgArenaLdVec3(lpB + 0u);
        poseB.q = pxgArenaLdQuat(lpB + 16u);
    }

    if (!avbdTransformIsValid(c2b0) || !avbdTransformIsValid(c2b1) ||
        !avbdTransformIsValid(poseA) || !avbdTransformIsValid(poseB))
        return false;

    pxgArenaStVec3(jrBase + 1104u, poseA.p);
    pxgArenaStQuat(jrBase + 1136u, poseA.q);
    pxgArenaStVec3(jrBase + 1120u, poseB.p);
    pxgArenaStQuat(jrBase + 1152u, poseB.q);

    const uint hBase = p.history + w.wb * 216u;
    if ((w.flags & AVBD_WORK_POINT_LOCK) != 0u)
    {
        bool warm = false;
        if (kInitFromHistory && hasHistSlot)
        {
            const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bA * 112u + 92u);
            const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bB * 112u + 92u);
            const PxgTransform a0 = pxgArenaLdTransform(hBase + 32u);
            const PxgTransform a1 = pxgArenaLdTransform(hBase + 60u);
            warm = (pxgArenaU(hBase + 12u) == pxgArenaU(jBase + 424u)) && (pxgArenaU(hBase + 8u) == p.revision) &&
                (pxgArenaU(hBase + 16u) == w.wb) && (pxgArenaU(hBase + 20u) == 3u) &&
                (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB) &&
                avbdVec3Eq(a0.p, c2b0.p) && avbdQuatEq(a0.q, c2b0.q) &&
                avbdVec3Eq(a1.p, c2b1.p) && avbdQuatEq(a1.q, c2b1.q);
        }

        pxgArenaStVec3(jrBase + 1184u, c2b0.p);
        pxgArenaStVec3(jrBase + 1200u, c2b1.p);
        const PxgVec3 armA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseA.q, c2b0.p);
        const PxgVec3 armB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : pxgQuatRotate(poseB.q, c2b1.p);
        const PxgVec3 pA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : (poseA.p + armA);
        const PxgVec3 pB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? c2b1.p : (poseB.p + armB);
        const PxgVec3 diff = pA - pB;
        pxgArenaStVec3(jrBase + 1168u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? c2b0.p : armA);
        pxgArenaStVec3(exBase + 600u, armA);
        pxgArenaStVec3(exBase + 616u, armB);
        pxgArenaSetU(jrBase + 1180u, 3u);
        pxgArenaSetU(exBase + 584u, 0u);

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
            pxgArenaSetF(exBase + 0u + r * 4u, -PXG_MAX_F32);
            pxgArenaSetF(exBase + 48u + r * 4u, PXG_MAX_F32);
            pxgArenaSetF(jrBase + 768u + r * 4u, -PXG_MAX_F32);
            pxgArenaSetF(jrBase + 816u + r * 4u, PXG_MAX_F32);
            pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
            avbdEmbedStU8Owned(jrBase + 1216u + r, AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_POINT_LOCK | AVBD_GEN_ROW_OUTPUT_FORCE);
            if (kInitFromHistory)
            {
                const float l0 = 0.0f;
                const float r0 = warm ? clamp(pxgArenaF(hBase + 168u + r * 4u) * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX) : AVBD_EMBED_RHO_INIT;
                pxgArenaSetF(jrBase + 672u + r * 4u, l0);
                pxgArenaSetF(jrBase + 720u + r * 4u, r0);
                pxgArenaSetF(exBase + 96u + r * 4u, 0.0f);
                pxgArenaSetF(exBase + 144u + r * 4u, 0.0f);
                pxgArenaSetF(exBase + 192u + r * 4u, 0.0f);
            }
            if (!avbdIsFiniteF(dr))
                return false;
        }
        avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
        return true;
    }

    const PxgD6JointDataWgsl j = pxgArenaLdD6JointDataWgsl(jBase);
    const uint oldNbRows = kInitFromHistory ? 0u : pxgArenaU(jrBase + 1180u);
    PxgVec3 oldJLinA[12];
    PxgVec3 oldJAngA[12];
    float oldLam[12];
    float oldRho[12];
    float oldAccum[12];
    float oldPrevDrive[12];
    float oldDriveBase[12];
    float oldStartC0[12];
    uint oldRowFlags[12];
    uint oldStartC0Valid[12];
    uint oldUsed[12];

    if (!kInitFromHistory)
    {
        for (uint r = 0u; r < oldNbRows; ++r)
        {
            oldJLinA[r] = pxgArenaLdVec3(jrBase + 0u + r * 12u);
            oldJAngA[r] = pxgArenaLdVec3(jrBase + 144u + r * 12u);
            oldLam[r] = pxgArenaF(jrBase + 672u + r * 4u);
            oldRho[r] = pxgArenaF(jrBase + 720u + r * 4u);
            oldAccum[r] = pxgArenaF(exBase + 96u + r * 4u);
            oldPrevDrive[r] = pxgArenaF(exBase + 144u + r * 4u);
            oldDriveBase[r] = pxgArenaF(exBase + 192u + r * 4u);
            oldStartC0[r] = pxgArenaF(exBase + 288u + r * 4u);
            oldRowFlags[r] = pxgArenaLdU8(jrBase + 1216u + r);
            oldStartC0Valid[r] = pxgArenaLdU8(exBase + 540u + r);
            oldUsed[r] = 0u;
        }
    }

    if (p.genScratch1d == 0u)
        return false;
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
    pxgArenaStVec3(exBase + 600u, (w.flags & AVBD_WORK_STATIC_A) != 0u ? pxgVec3Zero() : (cA2w - poseA.p));
    pxgArenaStVec3(exBase + 616u, (w.flags & AVBD_WORK_STATIC_B) != 0u ? pxgVec3Zero() : (cB2w - poseB.p));
    pxgArenaSetU(jrBase + 1180u, nbRows);

    bool finiteSprings = (nbRows > 0u);
    for (uint r = 0u; r < nbRows; ++r)
    {
        const uint c1d = rowBase + r * 80u;
        const uint flg = pxgArenaLdU16(c1d + 72u);
        finiteSprings = finiteSprings &&
            ((flg & PXG_1D_eSPRING) != 0u) &&
            (pxgArenaF(c1d + 64u) > 0.0f) &&
            (pxgArenaF(c1d + 44u) < 0.0f) && (pxgArenaF(c1d + 60u) > 0.0f);
    }
    pxgArenaSetU(exBase + 584u, finiteSprings ? 1u : 0u);

    bool canHistWarm = false;
    uint histCount = 0u;
    if (kInitFromHistory && hasHistSlot)
    {
        const uint nodeA = (w.flags & AVBD_WORK_STATIC_A) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bA * 112u + 92u);
        const uint nodeB = (w.flags & AVBD_WORK_STATIC_B) != 0u ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + bB * 112u + 92u);
        const PxgTransform a0 = pxgArenaLdTransform(hBase + 32u);
        const PxgTransform a1 = pxgArenaLdTransform(hBase + 60u);
        canHistWarm = (pxgArenaU(hBase + 12u) == j.locked) && (pxgArenaU(hBase + 8u) == p.revision) &&
            (pxgArenaU(hBase + 16u) == w.wb) &&
            (pxgArenaU(hBase + 0u) == nodeA) && (pxgArenaU(hBase + 4u) == nodeB) &&
            avbdVec3Eq(a0.p, j.c2b0.p) && avbdQuatEq(a0.q, j.c2b0.q) &&
            avbdVec3Eq(a1.p, j.c2b1.p) && avbdQuatEq(a1.q, j.c2b1.q);
        histCount = pxgArenaU(hBase + 20u);
    }
    const uint lockedCount = countbits(j.locked & 0x3fu);
    const bool histExact = kInitFromHistory && canHistWarm && (histCount == nbRows);
    const bool histTail = kInitFromHistory && canHistWarm && !histExact && (lockedCount > 0u) && (histCount >= lockedCount) && (nbRows >= lockedCount);

    const bool exactCountMatch = (!kInitFromHistory) && (nbRows == oldNbRows);
    const uint kindMask = AVBD_GEN_ROW_DRIVE | AVBD_GEN_ROW_UNILATERAL;

    for (uint r = 0u; r < nbRows; ++r)
    {
        const uint c1d = rowBase + r * 80u;
        const PxgVec3 lin0 = pxgArenaLdVec3(c1d + 0u);
        const float geomErr = pxgArenaF(c1d + 12u);
        const PxgVec3 ang0 = pxgArenaLdVec3(c1d + 16u);
        const float velTgt = pxgArenaF(c1d + 28u);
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
        const bool isDrive = (c1dFlags & PXG_1D_eSPRING) != 0u;
        bool isUnilateral = (minImp >= 0.0f && maxImp > 0.0f) ||
            (!isDrive && minImp < 0.0f && maxImp <= 0.0f);
        if (isDrive && (c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) == 0u)
        {
            maxL = min(maxL, 0.0f);
            isUnilateral = true;
        }

        uint rFlags = AVBD_GEN_ROW_ACTIVE;
        if (isDrive) rFlags |= AVBD_GEN_ROW_DRIVE;
        if (isUnilateral) rFlags |= AVBD_GEN_ROW_UNILATERAL;
        if ((c1dFlags & PXG_1D_eOUTPUT_FORCE) != 0u) rFlags |= AVBD_GEN_ROW_OUTPUT_FORCE;

        uint matchIdx = AVBD_EMBED_MAX_U32;
        if (!kInitFromHistory && oldNbRows > 0u)
        {
            const uint newKind = rFlags & kindMask;
            if (exactCountMatch && oldUsed[r] == 0u && ((oldRowFlags[r] & kindMask) == newKind))
            {
                matchIdx = r;
            }
            else
            {
                const float newNormSq = pxgDot(lin0, lin0) + pxgDot(ang0, ang0);
                float bestScore = 0.85f;
                for (uint k = 0u; k < oldNbRows; ++k)
                {
                    if (oldUsed[k] != 0u || ((oldRowFlags[k] & kindMask) != newKind))
                        continue;
                    const float oldNormSq = pxgDot(oldJLinA[k], oldJLinA[k]) + pxgDot(oldJAngA[k], oldJAngA[k]);
                    if (newNormSq > 1.0e-12f && oldNormSq > 1.0e-12f)
                    {
                        const float cosSim = (pxgDot(lin0, oldJLinA[k]) + pxgDot(ang0, oldJAngA[k])) /
                            sqrt(newNormSq * oldNormSq);
                        if (cosSim > bestScore)
                        {
                            bestScore = cosSim;
                            matchIdx = k;
                        }
                    }
                }
            }
            if (matchIdx != AVBD_EMBED_MAX_U32)
                oldUsed[matchIdx] = 1u;
        }

        float lam = 0.0f;
        float rho = AVBD_EMBED_RHO_INIT;
        if (isDrive)
        {
            const float k = max(mods0, 0.0f);
            const float dOverH = max(mods1, 0.0f) * invH;
            pxgArenaSetF(jrBase + 864u + r * 4u, k);
            pxgArenaSetF(jrBase + 912u + r * 4u, dOverH);
            pxgArenaSetF(jrBase + 960u + r * 4u, velTgt * h);
            if ((c1dFlags & PXG_1D_eACCELERATION_SPRING) != 0u)
                rFlags |= AVBD_GEN_ROW_ACCEL_DRIVE;
            if ((c1dFlags & PXG_1D_eHAS_DRIVE_LIMIT) != 0u &&
                (w.flags & AVBD_WORK_DRIVE_LIMITS_ARE_FORCES) == 0u && invTotalDt > 0.0f)
            {
                minL *= invTotalDt;
                maxL *= invTotalDt;
            }
            pxgArenaSetF(exBase + 0u + r * 4u, minL);
            pxgArenaSetF(exBase + 48u + r * 4u, maxL);
            pxgArenaSetF(jrBase + 768u + r * 4u, minL);
            pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
            lam = 0.0f;
            rho = k + dOverH;
            if (!(rho > 0.0f)) rFlags &= ~AVBD_GEN_ROW_ACTIVE;
            pxgArenaSetF(exBase + 96u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 144u + r * 4u, (!kInitFromHistory && matchIdx != AVBD_EMBED_MAX_U32) ? oldPrevDrive[matchIdx] : 0.0f);
            pxgArenaSetF(exBase + 192u + r * 4u, (!kInitFromHistory && matchIdx != AVBD_EMBED_MAX_U32) ? oldDriveBase[matchIdx] : 0.0f);
            if (finiteSprings)
            {
                if (kInitFromHistory || beginSubstep || matchIdx == AVBD_EMBED_MAX_U32 || oldStartC0Valid[matchIdx] == 0u)
                {
                    pxgArenaSetF(exBase + 288u + r * 4u, geomErr);
                    avbdEmbedStU8Owned(exBase + 540u + r, 1u);
                }
                else
                {
                    pxgArenaSetF(exBase + 288u + r * 4u, oldStartC0[matchIdx]);
                    avbdEmbedStU8Owned(exBase + 540u + r, 1u);
                }
            }
            else
            {
                pxgArenaSetF(exBase + 288u + r * 4u, 0.0f);
                avbdEmbedStU8Owned(exBase + 540u + r, 0u);
            }
        }
        else
        {
            pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 912u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 960u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 0u + r * 4u, minL);
            pxgArenaSetF(exBase + 48u + r * 4u, maxL);
            pxgArenaSetF(exBase + 144u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 192u + r * 4u, 0.0f);
            pxgArenaSetF(exBase + 288u + r * 4u, 0.0f);
            avbdEmbedStU8Owned(exBase + 540u + r, 0u);

            if (kInitFromHistory)
            {
                pxgArenaSetF(exBase + 96u + r * 4u, 0.0f);
                if (histExact)
                {
                    lam = 0.0f;
                    rho = clamp(pxgArenaF(hBase + 168u + r * 4u) * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                else if (histTail && r >= (nbRows - lockedCount))
                {
                    const uint oldIdx = (histCount - lockedCount) + (r - (nbRows - lockedCount));
                    lam = 0.0f;
                    rho = clamp(pxgArenaF(hBase + 168u + oldIdx * 4u) * AVBD_EMBED_GAMMA, AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
                }
                pxgArenaSetF(jrBase + 768u + r * 4u, minL);
                pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
                lam = clamp(lam, minL, maxL);
            }
            else if (matchIdx != AVBD_EMBED_MAX_U32)
            {
                const float acc = oldAccum[matchIdx];
                pxgArenaSetF(exBase + 96u + r * 4u, acc);
                const float rMin = isPgsMode ? ((minL <= -PXG_MAX_F32 * 0.5f) ? minL : (minL - acc)) : minL;
                const float rMax = isPgsMode ? ((maxL >= PXG_MAX_F32 * 0.5f) ? maxL : (maxL - acc)) : maxL;
                pxgArenaSetF(jrBase + 768u + r * 4u, rMin);
                pxgArenaSetF(jrBase + 816u + r * 4u, rMax);
                lam = clamp(oldLam[matchIdx], rMin, rMax);
                rho = clamp(oldRho[matchIdx], AVBD_EMBED_RHO_INIT, AVBD_EMBED_RHO_MAX);
            }
            else
            {
                pxgArenaSetF(exBase + 96u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 768u + r * 4u, minL);
                pxgArenaSetF(jrBase + 816u + r * 4u, maxL);
                lam = 0.0f;
                rho = AVBD_EMBED_RHO_INIT;
            }
        }

        pxgArenaSetF(jrBase + 672u + r * 4u, lam);
        pxgArenaSetF(jrBase + 720u + r * 4u, rho);
        avbdEmbedStU8Owned(jrBase + 1216u + r, rFlags);

        if (!avbdIsFiniteV3(lin0) || !avbdIsFiniteV3(ang0) ||
            !avbdIsFiniteV3(lin1) || !avbdIsFiniteV3(ang1) || !avbdIsFiniteF(geomErr))
            return false;
    }
    avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
    return true;
}

float avbdEmbedEvalBodyScalarEnergyWgsl(
    AvbdProgramWgsl p, AvbdSharedDescWgsl s,
    uint b, uint jBegin, uint jEnd,
    AvbdBodyPrimalWgsl bp, PxgMat33 inertiaF, PxgQuat qTargetF,
    PxgTransform cand, float invH2)
{
    const PxgVec3 dp = cand.p - bp.target;
    float energy = 0.5f * bp.massInvH2 * pxgDot(dp, dp) +
        avbdEmbedRotationInertialPotential(qTargetF, cand.q, inertiaF).energy;

    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        const uint jrBase = p.genRows + jid * 1240u;
        const uint exBase = p.embedExtra + jid * 632u;
        const bool isA = (w.solver0 == b);
        const float scale = isA ? w.invMassScale.x : w.invMassScale.z;
        const uint nRows = pxgArenaU(jrBase + 1180u);
        if (!(scale > 0.0f) || nRows == 0u)
            continue;
        AvbdEmbedJointEvalCache jc;
        avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold, b, true, cand,
            (pxgArenaU(exBase + 584u) == 0u), false, jc);
        const float ptMin = pxgArenaF(jrBase + 1116u);
        const float ptMax = pxgArenaF(jrBase + 1132u);
        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rFlags = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;
            const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
            const float minL = pxgArenaF(jrBase + 768u + r * 4u);
            const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
            if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedWgsl(jrBase, r);
                if (drivePen > 0.0f)
                {
                    energy += scale * (avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL) -
                        pxgArenaF(exBase + 192u + r * 4u) * C);
                }
            }
            else
            {
                float dummyDual = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(false, pxgArenaF(jrBase + 720u + r * 4u),
                    pxgArenaF(jrBase + 1056u + r * 4u), ptMin, ptMax, invH2, dummyDual);
                energy += scale * avbdEmbedBoundedRowEnergy(C, hardPen, pxgArenaF(jrBase + 672u + r * 4u), minL, maxL);
            }
        }
    }
    return energy;
}

bool avbdEmbedSolveBodyPrimalWgsl<let kDoLineSearch : bool>(
    AvbdProgramWgsl p, AvbdSharedDescWgsl s,
    uint b, float invH2, float checkTol)
{
    const uint lpBase = s.livePoses + b * 32u;
    if (pxgArenaU(lpBase + 12u) == 0u)
        return true;

    const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
    const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
    if (jBegin == jEnd)
        return true;

    const AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(s.bodiesPrimal + b * 64u);
    PxgTransform pose;
    pose.p = pxgArenaLdVec3(lpBase + 0u);
    pose.q = pxgArenaLdQuat(lpBase + 16u);

    const PxgMat33 inertiaF = pxgMat33(
        pxgVec3(bp.i00, bp.i01, bp.i02),
        pxgVec3(bp.i01, bp.i11, bp.i12),
        pxgVec3(bp.i02, bp.i12, bp.i22));
    const PxgQuat qTargetF = bp.rotationTarget;
    const AvbdEmbedRotPotential rotation = avbdEmbedRotationInertialPotential(qTargetF, pose.q, inertiaF);

    AvbdSym6 h = avbdSym6Zero();
    AvbdVec6 rhs;
    const float massInvH2F = bp.massInvH2;
    const PxgVec3 dp0 = pose.p - bp.target;
    rhs.v0 = -dp0.x * massInvH2F;
    rhs.v1 = -dp0.y * massInvH2F;
    rhs.v2 = -dp0.z * massInvH2F;
    rhs.v3 = -rotation.gradient.x;
    rhs.v4 = -rotation.gradient.y;
    rhs.v5 = -rotation.gradient.z;
    h.m00 = massInvH2F;
    h.m11 = massInvH2F;
    h.m22 = massInvH2F;
    h.m33 = rotation.gn00;
    h.m34 = rotation.gn01;
    h.m35 = rotation.gn02;
    h.m44 = rotation.gn11;
    h.m45 = rotation.gn12;
    h.m55 = rotation.gn22;

    bool scalarObjective = kDoLineSearch;
    bool anyNonlinearOrBound = false;
    float initialEnergy = kDoLineSearch ? (0.5f * massInvH2F * pxgDot(dp0, dp0) + rotation.energy) : 0.0f;

    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        const uint jrBase = p.genRows + jid * 1240u;
        const uint exBase = p.embedExtra + jid * 632u;
        const bool isA = (w.solver0 == b);
        const float linScale = isA ? w.invMassScale.x : w.invMassScale.z;
        const float angScale = isA ? w.invMassScale.y : w.invMassScale.w;
        const uint nRows = pxgArenaU(jrBase + 1180u);
        if ((linScale <= 0.0f && angScale <= 0.0f) || nRows == 0u)
            continue;
        if (kDoLineSearch && linScale != angScale)
            scalarObjective = false;
        const float crossScale = (linScale == angScale) ? linScale : sqrt(linScale * angScale);

        const float rhsPrev0 = rhs.v0, rhsPrev1 = rhs.v1, rhsPrev2 = rhs.v2;
        AvbdEmbedJointEvalCache jc;
        avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold, b, true, pose,
            (pxgArenaU(exBase + 584u) == 0u), true, jc);
        const float qErrW = jc.qErrSelf.w;
        const PxgVec3 qErrV = pxgVec3(jc.qErrSelf.x, jc.qErrSelf.y, jc.qErrSelf.z);
        const float ptMin = pxgArenaF(jrBase + 1116u);
        const float ptMax = pxgArenaF(jrBase + 1132u);

        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rFlags = pxgArenaLdU8(jrBase + 1216u + r);
            if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
                continue;

            const PxgVec3 jLin = isA ? pxgArenaLdVec3(jrBase + 0u + r * 12u) : pxgArenaLdVec3(jrBase + 288u + r * 12u);
            PxgVec3 jAng;
            if ((rFlags & AVBD_GEN_ROW_POINT_LOCK) != 0u)
                jAng = pxgCross(jc.selfArm, jLin);
            else
            {
                const PxgVec3 rawJAng = isA ? pxgArenaLdVec3(jrBase + 144u + r * 12u) : pxgArenaLdVec3(jrBase + 432u + r * 12u);
                jAng = rawJAng * qErrW + pxgCross(qErrV, rawJAng);
            }

            const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
            const float minL = pxgArenaF(jrBase + 768u + r * 4u);
            const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
            float f = 0.0f;
            float pen = 0.0f;
            if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                const float drivePen = avbdEmbedDrivePenaltyCachedWgsl(jrBase, r);
                if (!(drivePen > 0.0f))
                    continue;
                const float raw = drivePen * C;
                if (kDoLineSearch && ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL))
                    anyNonlinearOrBound = true;
                f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
                pen = (raw >= minL && raw <= maxL) ? drivePen : 0.0f;
                const float baseF = pxgArenaF(exBase + 192u + r * 4u);
                if (kDoLineSearch && scalarObjective)
                    initialEnergy += linScale * (avbdEmbedBoundedRowEnergy(C, drivePen, 0.0f, minL, maxL) - baseF * C);
                f -= baseF;
            }
            else
            {
                float dummyDual = 0.0f;
                const float hardPen = avbdEmbedHardJointPenaltyCached(false, pxgArenaF(jrBase + 720u + r * 4u),
                    pxgArenaF(jrBase + 1056u + r * 4u), ptMin, ptMax, invH2, dummyDual);
                const float lam = pxgArenaF(jrBase + 672u + r * 4u);
                const float raw = lam + hardPen * C;
                if (kDoLineSearch && ((rFlags & AVBD_GEN_ROW_UNILATERAL) != 0u || raw < minL || raw > maxL))
                    anyNonlinearOrBound = true;
                f = (raw < minL) ? minL : ((raw > maxL) ? maxL : raw);
                pen = (raw >= minL && raw <= maxL) ? hardPen : 0.0f;
                if (kDoLineSearch && scalarObjective)
                    initialEnergy += linScale * avbdEmbedBoundedRowEnergy(C, hardPen, lam, minL, maxL);
            }

            avbdSym6AddJointRow(h, rhs, jLin, jAng, linScale, angScale, crossScale, pen, f);
        }

        if (angScale > 0.0f && linScale > 0.0f)
        {
            const float fScale = angScale / linScale;
            const PxgVec3 armW = ((pxgArenaU(jrBase + 1196u) & AVBD_GEN_JOINT_POINT_LOCK) != 0u)
                ? jc.selfArm
                : (isA ? pxgArenaLdVec3(exBase + 600u) : pxgArenaLdVec3(exBase + 616u));
            avbdAddGeometricStiffness3x3(
                (rhsPrev0 - rhs.v0) * fScale,
                (rhsPrev1 - rhs.v1) * fScale,
                (rhsPrev2 - rhs.v2) * fScale,
                armW.x, armW.y, armW.z,
                h.m33, h.m34, h.m35, h.m44, h.m45, h.m55);
        }
    }

    const float g0 = -rhs.v0, g1 = -rhs.v1, g2 = -rhs.v2;
    const float g3 = -rhs.v3, g4 = -rhs.v4, g5 = -rhs.v5;
    AvbdVec6 x;
    if (!avbdSym6SolveLdlt(h, rhs, bp.lockFlags, x))
        return false;

    PxgVec3 dp = pxgVec3(x.v0, x.v1, x.v2);
    PxgVec3 dth = pxgVec3(x.v3, x.v4, x.v5);
    const float angMag = sqrt(pxgDot(dth, dth));
    const float linMag = sqrt(pxgDot(dp, dp));
    float stepSc = 1.0f;
    if (angMag > AVBD_EMBED_MAX_ROT_STEP)
        stepSc = min(stepSc, AVBD_EMBED_MAX_ROT_STEP / angMag);
    const float maxLin = AVBD_EMBED_MAX_LIN_STEP * max(s.lengthScale, 1.0e-3f);
    if (linMag > maxLin)
        stepSc = min(stepSc, maxLin / linMag);
    if (stepSc < 1.0f)
    {
        dp = dp * stepSc;
        dth = dth * stepSc;
    }

    if (kDoLineSearch)
    {
        const bool fastQuadraticAccept = !anyNonlinearOrBound && angMag <= 0.005f &&
            pxgDot(dp, dp) <= (1.0e-6f * s.lengthScale * s.lengthScale);
        if (scalarObjective && !fastQuadraticAccept)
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
                    const float trialEnergy = avbdEmbedEvalBodyScalarEnergyWgsl(p, s, b, jBegin, jEnd,
                        bp, inertiaF, qTargetF, cand, invH2);
                    if (avbdIsFiniteF(trialEnergy) && (trialEnergy <= initialEnergy + 1.0e-4f * slope || trialEnergy <= initialEnergy))
                    {
                        if (checkTol > 0.0f)
                        {
                            if (sqrt(pxgDot(accDp, accDp)) > checkTol || sqrt(pxgDot(accDth, accDth)) * s.lengthScale > checkTol)
                                gAvbdEmbedExceeded.or(1u);
                        }
                        pxgArenaStVec3(lpBase + 0u, cand.p);
                        pxgArenaStQuat(lpBase + 16u, cand.q);
                        return true;
                    }
                }
                fraction *= 0.5f;
            }
            return true;
        }
    }

    const PxgTransform origPose = pose;
    avbdEmbedApplyDelta(pose, dp, dth);
    if (!avbdTransformIsFinite(pose))
        return false;
    if (checkTol > 0.0f)
    {
        const PxgVec3 linD = pose.p - origPose.p;
        const PxgVec3 angD = avbdEmbedAcceptedRotDisp(origPose.q, pose.q);
        if (sqrt(pxgDot(linD, linD)) > checkTol || sqrt(pxgDot(angD, angD)) * s.lengthScale > checkTol)
            gAvbdEmbedExceeded.or(1u);
    }
    pxgArenaStVec3(lpBase + 0u, pose.p);
    pxgArenaStQuat(lpBase + 16u, pose.q);
    return true;
}

bool avbdEmbedUpdateJointDualWgsl(AvbdProgramWgsl p, AvbdSharedDescWgsl s, uint jid, float h, float totalDt, bool isPgsMode)
{
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    const uint jrBase = p.genRows + jid * 1240u;
    const uint exBase = p.embedExtra + jid * 632u;
    const uint nRows = pxgArenaU(jrBase + 1180u);
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u || nRows == 0u)
        return true;

    const float invH2 = (h > 0.0f) ? (1.0f / (h * h)) : 0.0f;
    const float stepScale = (h > 0.0f && totalDt > h) ? (totalDt / h) : 1.0f;
    const float baseBeta = isPgsMode ? AVBD_EMBED_BETA_PGS : AVBD_EMBED_BETA;
    const float beta = (baseBeta / max(s.lengthScale, 1.0e-6f)) * stepScale;

    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
    const float ptMin = pxgArenaF(jrBase + 1116u);
    const float ptMax = pxgArenaF(jrBase + 1132u);

    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rFlags = pxgArenaLdU8(jrBase + 1216u + r);
        if ((rFlags & AVBD_GEN_ROW_ACTIVE) == 0u)
            continue;
        if ((rFlags & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
            continue;
        }
        float curRho = pxgArenaF(jrBase + 720u + r * 4u);
        float dualStep = curRho;
        avbdEmbedHardJointPenaltyCached(false, curRho, pxgArenaF(jrBase + 1056u + r * 4u),
            ptMin, ptMax, invH2, dualStep);
        const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
        const float minL = pxgArenaF(jrBase + 768u + r * 4u);
        const float maxL = pxgArenaF(jrBase + 816u + r * 4u);
        float nextLam = pxgArenaF(jrBase + 672u + r * 4u);
        const PxgVec3 jLA = pxgArenaLdVec3(jrBase + 0u + r * 12u);
        const PxgVec3 jLB = pxgArenaLdVec3(jrBase + 288u + r * 12u);
        const bool angRow = (pxgDot(jLA, jLA) < 1.0e-12f && pxgDot(jLB, jLB) < 1.0e-12f);
        const float rowBeta = angRow ? (beta * AVBD_EMBED_BETA_ANG_SCALE) : beta;
        avbdUpdateHardRowDual(C, dualStep, minL, maxL, rowBeta, AVBD_EMBED_RHO_MAX, nextLam, curRho);
        pxgArenaSetF(jrBase + 672u + r * 4u, nextLam);
        pxgArenaSetF(jrBase + 720u + r * 4u, curRho);
        if (!avbdIsFiniteF(nextLam) || !avbdIsFiniteF(curRho))
            return false;
    }
    return true;
}

bool avbdEmbedResolveRigidEndpointWgsl(uint solverBodyIndices, uint bodiesColdBase,
    uint nodesLimit, uint numSolverBodies, PxgNodeIndexWgsl node, uint e,
    out uint bOut, out bool dynOut, inout uint wFlags)
{
    bOut = 0u;
    dynOut = false;
    if (node.lo == PXG_INVALID_NODE)
    {
        wFlags |= (e != 0u) ? AVBD_WORK_STATIC_B : AVBD_WORK_STATIC_A;
        return true;
    }
    if ((node.hi & 1u) != 0u)
        return false;
    if (node.lo >= nodesLimit)
        return false;
    const uint b = pxgArenaU(solverBodyIndices + node.lo * 4u);
    if (b == 0u || b >= numSolverBodies)
        return false;
    bOut = b;
    dynOut = (pxgArenaU(bodiesColdBase + b * 112u + 96u) != 0u);
    if (!dynOut)
        wFlags |= (e != 0u) ? AVBD_WORK_KIN_B : AVBD_WORK_KIN_A;
    return true;
}

// ===========================================================================
// WGSL Kernel 1: avbdGpuEmbeddedPrepareCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedPrepareCoopLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint bodyOffset,
    uint numSolverBodies,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint tid = gtid.x;
    const uint stride = 128u;
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    const uint rigidJointCount = pxgWgUniform(p.rigidJointCount);

    if (tid == 0u)
    {
        for (uint i = 0u; i < 18u; ++i) pxgArenaSetU(p.state + i * 4u, 0u);
        for (uint i = 0u; i < 16u; ++i) pxgArenaSetU(s.counters + i * 4u, 0u);
    }
    if (tid < AVBD_EMBED_MAX_GEN_COLORS)
        pxgArenaSetU(p.genColorCounts + tid * 4u, 0u);
    if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
        pxgArenaSetU(p.genColorRoundCounts + tid * 4u, 0u);

    // Stage 0: Initialize per-body frame-start state.
    for (uint b = tid; b < numSolverBodies; b += stride)
    {
        pxgArenaSetU(p.bodyJointCount + b * 4u, 0u);

        const uint lpBase = s.livePoses + b * 32u;
        const uint bpBase = s.bodiesPrimal + b * 64u;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint ebBase = p.embedBodies + b * 128u;

        for (uint i = 0u; i < 28u; ++i) pxgArenaSetU(bcBase + i * 4u, 0u);
        for (uint i = 0u; i < 32u; ++i) pxgArenaSetU(ebBase + i * 4u, 0u);

        AvbdBodyPrimalWgsl bp;
        bp.target = pxgVec3Zero(); bp.massInvH2 = 0.0f;
        bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
        bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
        bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;

        if (b == 0u)
        {
            pxgArenaStTransform(ebBase + 0u, avbdTransformIdentity());
            pxgArenaStQuat(ebBase + 112u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
            pxgArenaStTransform(bcBase + 0u, avbdTransformIdentity());
            pxgArenaSetU(bcBase + 92u, PXG_INVALID_NODE);
            pxgArenaStVec3(lpBase + 0u, pxgVec3Zero());
            pxgArenaSetU(lpBase + 12u, 0u);
            pxgArenaStQuat(lpBase + 16u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
        }
        else if (b < bodyOffset)
        {
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const PxgTransform startPose = pxgArenaLdTransform(sdBase + 32u);
            const float4 ang4 = pxgArenaLdFloat4(sdBase + 0u);
            const float4 lin4 = pxgArenaLdFloat4(sdBase + 16u);
            const uint nodeIdx = pxgArenaU(sdBase + 64u);

            pxgArenaStTransform(ebBase + 0u, startPose);
            pxgArenaStVec3(ebBase + 28u, pxgVec3(lin4.x, lin4.y, lin4.z));
            pxgArenaSetU(ebBase + 40u, 1u);
            pxgArenaStVec3(ebBase + 44u, pxgVec3(ang4.x, ang4.y, ang4.z));
            pxgArenaStVec3(ebBase + 96u, startPose.p);
            pxgArenaStQuat(ebBase + 112u, startPose.q);

            pxgArenaStTransform(bcBase + 0u, startPose);
            pxgArenaSetU(bcBase + 92u, nodeIdx);
            pxgArenaSetU(bcBase + 96u, 0u);

            pxgArenaStVec3(lpBase + 0u, startPose.p);
            pxgArenaSetU(lpBase + 12u, 0u);
            pxgArenaStQuat(lpBase + 16u, startPose.q);

            bp.target = startPose.p;
            bp.rotationTarget = startPose.q;
        }
        else
        {
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const uint nodeIdx = pxgArenaU(sdBase + 64u);
            const uint simBase = core.mBodySimBufferDeviceData + nodeIdx * 224u;
            const PxgTransform startPose = pxgArenaLdTransform(sdBase + 32u);
            const float invMass = pxgArenaF(sdBase + 28u);
            const float4 invI4 = pxgArenaLdFloat4(simBase + 48u);
            const PxgVec3 invInertia = pxgVec3(invI4.x, invI4.y, invI4.z);
            const uint lockFlags = pxgArenaLdU16(simBase + 184u);
            const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

            pxgArenaStTransform(ebBase + 0u, startPose);
            pxgArenaSetU(ebBase + 40u, 0u);
            pxgArenaStMat33(ebBase + 60u, (isDyn != 0u) ? avbdEmbedComputeWorldSqrtInertia(invInertia, startPose.q) : pxgMat33Zero());
            pxgArenaStVec3(ebBase + 96u, startPose.p);
            pxgArenaStQuat(ebBase + 112u, startPose.q);

            pxgArenaStTransform(bcBase + 0u, startPose);
            pxgArenaSetF(bcBase + 40u, invMass);
            pxgArenaStVec3(bcBase + 60u, invInertia);
            pxgArenaSetU(bcBase + 72u, lockFlags);
            pxgArenaSetU(bcBase + 92u, nodeIdx);
            pxgArenaSetU(bcBase + 96u, isDyn);

            pxgArenaStVec3(lpBase + 0u, startPose.p);
            pxgArenaSetU(lpBase + 12u, isDyn);
            pxgArenaStQuat(lpBase + 16u, startPose.q);

            bp.target = startPose.p;
            bp.rotationTarget = startPose.q;
            bp.lockFlags = lockFlags;
        }
        avbdStBodyPrimalWgsl(bpBase, bp);
    }
    pxgStorageGroupBarrier();

    // Stage 1: Filter active rigid joints with eFORCE_AVBD_SOLVER.
    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const uint disabledMask = PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN;

    for (uint id = tid; id < rigidJointCount; id += stride)
    {
        const uint wBase = p.work + id * 328u;
        const uint exBase = p.embedExtra + id * 632u;
        pxgArenaStVec3(exBase + 552u, pxgVec3Zero());
        pxgArenaSetU(exBase + 564u, 0u);
        pxgArenaStVec3(exBase + 568u, pxgVec3Zero());
        pxgArenaSetU(exBase + 580u, 0u);
        pxgArenaSetU(exBase + 584u, 0u);

        AvbdWorkMetaWgsl wm;
        wm.solver0 = 0u; wm.solver1 = 0u; wm.slot = 0u; wm.wb = 0u; wm.locked = 0u;
        wm.flags = AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP;
        wm.linBreakForce = PXG_MAX_F32;
        wm.angBreakForce = PXG_MAX_F32;
        wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
        avbdStWorkMetaWgsl(wBase, wm);

        const uint uid = pxgArenaU(pre.mConstraintUniqueIndices + id * 4u);
        if (uid >= p.edges) continue;
        const uint slot = pxgArenaU(pre.mNpOutputIndices + uid * 4u);
        if (slot >= p.totalRigidJoints) continue;

        const bool isCpuPrepped = (slot >= pre.nbD6RigidJoints);
        if (isCpuPrepped)
        {
            const uint cdBase = pre.constraintData + slot * 64u;
            const uint4 rowMeta = pxgArenaLdUint4(cdBase + 48u);
            const uint cFlags = rowMeta.y;
            if (rowMeta.x == 0u || (cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
                continue;
            const uint wbIdx = pxgArenaU(pre.mContactConstantData + uid * 8u + 4u);
            if (wbIdx >= p.writebacks) continue;

            const uint ndBase = pre.mPartitionNodeData + uid * 24u;
            const PxgNodeIndexWgsl n0 = pxgArenaLdNodeIndexWgsl(ndBase + 0u);
            const PxgNodeIndexWgsl n1 = pxgArenaLdNodeIndexWgsl(ndBase + 8u);
            uint b0 = 0u, b1 = 0u;
            bool d0 = false, d1 = false;
            uint wFlags = AVBD_WORK_CPU_PREPPED;
            if (!avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n0, 0u, b0, d0, wFlags) ||
                !avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n1, 1u, b1, d1, wFlags))
                continue;
            if (!d0 && !d1) continue;
            if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1) continue;

            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;

            wm.solver0 = b0; wm.solver1 = b1; wm.slot = slot; wm.wb = wbIdx; wm.locked = 0u; wm.flags = wFlags;
            wm.linBreakForce = pxgArenaF(cdBase + 28u);
            wm.angBreakForce = pxgArenaF(cdBase + 44u);
            wm.invMassScale = pxgArenaLdFloat4(cdBase + 0u);
            avbdStWorkMetaWgsl(wBase, wm);
            if (d0) pxgArenaAtomicAddU(p.bodyJointCount + b0 * 4u, 1u);
            if (d1) pxgArenaAtomicAddU(p.bodyJointCount + b1 * 4u, 1u);
        }
        else
        {
            const uint cpBase = pre.rigidConstraintPrePrep + slot * 32u;
            const uint cFlags = pxgArenaU(cpBase + 16u);
            if ((cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
                continue;
            const uint wbIdx = pxgArenaU(cpBase + 28u);
            if (wbIdx >= p.writebacks) continue;

            const PxgNodeIndexWgsl n0 = pxgArenaLdNodeIndexWgsl(cpBase + 0u);
            const PxgNodeIndexWgsl n1 = pxgArenaLdNodeIndexWgsl(cpBase + 8u);
            uint b0 = 0u, b1 = 0u;
            bool d0 = false, d1 = false;
            uint wFlags = 0u;
            if (!avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n0, 0u, b0, d0, wFlags) ||
                !avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n1, 1u, b1, d1, wFlags))
                continue;
            if (!d0 && !d1) continue;
            if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1) continue;

            const uint jBase = pre.rigidJointData + slot * 448u;
            const uint locked = pxgArenaU(jBase + 424u);
            const uint limited = pxgArenaU(jBase + 428u);
            const uint driving = pxgArenaU(jBase + 432u);
            if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
            if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
            if (locked == 7u && limited == 0u && driving == 0u) wFlags |= AVBD_WORK_POINT_LOCK;

            wm.solver0 = b0; wm.solver1 = b1; wm.slot = slot; wm.wb = wbIdx; wm.locked = locked; wm.flags = wFlags;
            wm.linBreakForce = pxgArenaF(cpBase + 20u);
            wm.angBreakForce = pxgArenaF(cpBase + 24u);
            wm.invMassScale = pxgArenaLdFloat4(jBase + 0u);
            avbdStWorkMetaWgsl(wBase, wm);
            if (d0) pxgArenaAtomicAddU(p.bodyJointCount + b0 * 4u, 1u);
            if (d1) pxgArenaAtomicAddU(p.bodyJointCount + b1 * 4u, 1u);
        }
    }
    pxgStorageGroupBarrier();

    // Stage 2: Single-workgroup prefix scan (uniform tile count over numSolverBodies).
    uint carryJ = 0u;
    uint carryA = 0u;
    for (uint tile = 0u; tile < numSolverBodies; tile += 128u)
    {
        const uint b = tile + tid;
        const uint jCnt = (b < numSolverBodies && pxgArenaU(s.livePoses + b * 32u + 12u) != 0u)
            ? pxgArenaU(p.bodyJointCount + b * 4u) : 0u;
        const uint act = (jCnt > 0u) ? 1u : 0u;

        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 1u; step < 128u; step <<= 1u)
        {
            const uint addJ = (tid >= step) ? gAvbdEmbedShJ[tid - step] : 0u;
            const uint addA = (tid >= step) ? gAvbdEmbedShA[tid - step] : 0u;
            GroupMemoryBarrierWithGroupSync();
            if (tid >= step)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (b < numSolverBodies)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            pxgArenaSetU(p.genBodyJointOffsets + b * 4u, exclJ);
            pxgArenaSetU(p.genBodyJointCursors + b * 4u, exclJ);
            if (act != 0u)
            {
                pxgArenaSetU(p.genActiveBodies + exclA * 4u, b);
                pxgArenaSetU(p.genBodyColors + b * 4u, 0xFFFFFFFFu);
            }
            else
            {
                pxgArenaSetU(p.genBodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        pxgArenaSetU(p.genBodyJointOffsets + numSolverBodies * 4u, carryJ);
        pxgArenaSetU(p.state + 40u, carryA);
    }
    pxgStorageGroupBarrier();

    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    if (numActive == 0u)
        return;

    // Stage 3: CSR scatter of active embedded joint IDs.
    for (uint jid = tid; jid < rigidJointCount; jid += stride)
    {
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
        if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
        {
            const uint dst = pxgArenaAtomicAddU(p.genBodyJointCursors + w.solver0 * 4u, 1u);
            pxgArenaSetU(p.genBodyJointIds + dst * 4u, jid);
        }
        if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
        {
            const uint dst = pxgArenaAtomicAddU(p.genBodyJointCursors + w.solver1 * 4u, 1u);
            pxgArenaSetU(p.genBodyJointIds + dst * 4u, jid);
        }
    }
    pxgStorageGroupBarrier();

    // Stage 4: Speculative LDF parallel vertex coloring.
    uint localCommitted0 = 0u;
    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        pxgArenaSetU(p.genBodyJointCursors + b * 4u, 0u);
        const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
        const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
        const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
        bool conflict = false;
        for (uint slot = jBegin; slot < jEnd && !conflict; ++slot)
        {
            const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
            const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
            const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
            const uint other = (s0 == b) ? s1 : s0;
            if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                continue;
            const uint degO = pxgArenaU(p.genBodyJointOffsets + (other + 1u) * 4u) - pxgArenaU(p.genBodyJointOffsets + other * 4u);
            const uint pO = avbdEmbedColorKeyFromDeg(other, degO);
            if (pO > pB || (pO == pB && other > b))
                conflict = true;
        }
        if (!conflict)
        {
            pxgArenaSetU(p.genBodyColors + b * 4u, 0u);
            ++localCommitted0;
        }
    }
    gAvbdEmbedShJ[tid] = localCommitted0;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 64u; step > 0u; step >>= 1u)
    {
        if (tid < step) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u)
    {
        pxgArenaSetU(p.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
        pxgArenaSetU(p.genColorCounts + 0u, gAvbdEmbedShJ[0]);
    }
    pxgStorageGroupBarrier();

    uint coloredSoFar = pxgWgUniform(pxgArenaU(p.genColorRoundCounts + 0u));
    if (coloredSoFar < numActive)
    {
        for (uint r = 1u; r < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++r)
        {
            const uint roundTag = (r + 1u) << 8u;
            for (uint k = tid; k < numActive; k += stride)
            {
                const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
                if (pxgArenaU(p.genBodyColors + b * 4u) != 0xFFFFFFFFu) continue;
                uint usedMask = 0u;
                const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
                for (uint slot = jBegin; slot < jEnd; ++slot)
                {
                    const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
                    const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
                    const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    const uint oc = pxgArenaU(p.genBodyColors + other * 4u);
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                pxgArenaSetU(p.genBodyJointCursors + b * 4u, roundTag | freeCol);
            }
            pxgStorageGroupBarrier();

            uint localCommitted = 0u;
            for (uint k = tid; k < numActive; k += stride)
            {
                const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
                if (pxgArenaU(p.genBodyColors + b * 4u) != 0xFFFFFFFFu) continue;
                const uint myTag = pxgArenaU(p.genBodyJointCursors + b * 4u);
                const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
                const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
                bool conflict = false;
                for (uint slot = jBegin; slot < jEnd && !conflict; ++slot)
                {
                    const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
                    const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
                    const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    if (pxgArenaU(p.genBodyJointCursors + other * 4u) == myTag)
                    {
                        const uint degO = pxgArenaU(p.genBodyJointOffsets + (other + 1u) * 4u) - pxgArenaU(p.genBodyJointOffsets + other * 4u);
                        const uint pO = avbdEmbedColorKeyFromDeg(other, degO);
                        if (pO > pB || (pO == pB && other > b))
                            conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    pxgArenaSetU(p.genBodyColors + b * 4u, freeCol);
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                        pxgArenaAtomicAddU(p.genColorCounts + freeCol * 4u, 1u);
                    ++localCommitted;
                }
            }
            gAvbdEmbedShJ[tid] = localCommitted;
            GroupMemoryBarrierWithGroupSync();
            for (uint step = 64u; step > 0u; step >>= 1u)
            {
                if (tid < step) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
                GroupMemoryBarrierWithGroupSync();
            }
            if (tid == 0u)
                pxgArenaSetU(p.genColorRoundCounts + r * 4u, gAvbdEmbedShJ[0]);
            pxgStorageGroupBarrier();

            coloredSoFar += pxgWgUniform(pxgArenaU(p.genColorRoundCounts + r * 4u));
            if (coloredSoFar >= numActive)
                break;
        }
    }

    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
        {
            pxgArenaSetU(p.genColorCursors + c * 4u, 0u);
            if (pxgArenaU(p.genColorCounts + c * 4u) > 0u)
                gAvbdEmbedShJ[nAct++] = c;
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdEmbedShJ[i];
            const uint keyCnt = pxgArenaU(p.genColorCounts + key * 4u);
            uint j = i;
            while (j > 0u && pxgArenaU(p.genColorCounts + gAvbdEmbedShJ[j - 1u] * 4u) < keyCnt)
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
            const uint cnt = pxgArenaU(p.genColorCounts + origC * 4u);
            pxgArenaSetU(p.genColorOffsets + idx * 4u, off);
            pxgArenaSetU(p.genColorCursors + origC * 4u, off);
            off += cnt;
        }
        pxgArenaSetU(p.genColorOffsets + nAct * 4u, off);
        pxgArenaSetU(p.state + 44u, nAct);
        pxgArenaSetU(p.state + 48u, 0u);
        pxgArenaSetU(p.state + 52u, 1u);
    }
    pxgStorageGroupBarrier();

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        const uint col = pxgArenaU(p.genBodyColors + b * 4u);
        if (col < AVBD_EMBED_MAX_GEN_COLORS)
        {
            const uint dst = pxgArenaAtomicAddU(p.genColorCursors + col * 4u, 1u);
            pxgArenaSetU(p.genColorBodies + dst * 4u, b);
        }
        else
        {
            const uint dst = pxgArenaAtomicAddU(p.state + 48u, 1u);
            pxgArenaSetU(p.genOverflowBodies + dst * 4u, b);
        }
    }

    for (uint jid = tid; jid < rigidJointCount; jid += stride)
    {
        const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
        if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u &&
            (flg & AVBD_WORK_POINT_LOCK) == 0u)
            pxgArenaAtomicExchangeU(p.state + 52u, 0u);
    }
    pxgStorageGroupBarrier();

    for (uint jid = tid; jid < rigidJointCount; jid += stride)
        avbdEmbedRefreshJointWgsl<true>(p, s, jid, true, h, totalDt, isTGS == 0u);
    pxgStorageGroupBarrier();

    if (isTGS == 0u)
    {
        for (uint b = 1u + tid; b < bodyOffset; b += stride)
        {
            const uint ebBase = p.embedBodies + b * 128u;
            if (pxgArenaU(ebBase + 40u) == 0u) continue;
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 kLin = pxgArenaLdVec3(ebBase + 28u);
            const PxgVec3 kAng = pxgArenaLdVec3(ebBase + 44u);
            const PxgVec3 pHat = fsp.p + kLin * totalDt;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, kAng, totalDt);
            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pHat);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qHat);
            pxgArenaStVec3(s.bodiesPrimal + b * 64u + 0u, pHat);
            pxgArenaStQuat(s.bodiesPrimal + b * 64u + 16u, qHat);
        }
    }
}

// ===========================================================================
// WGSL Kernel 2: avbdGpuEmbeddedStepCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedStepCoopLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint iterIdx,
    uint posIters,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);

    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    if (numActive == 0u)
        return;

    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    const float invH2 = invH * invH;
    if (!pxgWgUniformB(h > 0.0f))
        return;

    const uint tid = gtid.x;
    const uint stride = 128u;
    const uint bodyOffset = pxgWgUniform(s.bodyOffset);
    const uint totalBodies = pxgWgUniform(core.numSolverBodies);
    const uint outputOffset = pxgWgUniform(core.accumulatedBodyDeltaVOffset);
    const uint rigidJointCount = pxgWgUniform(p.rigidJointCount);

    if (isTGS != 0u)
    {
        const float tStart = float(iterIdx) * h;
        const float tEnd = float(iterIdx + 1u) * h;

        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint txBase = core.solverBodyTxIDataPool + b * 64u;

            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgTransform dB2W = pxgArenaLdTransform(txBase + 0u);
            const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);

            const PxgVec3 pStart = fsp.p + dB2W.p;
            const PxgQuat qStart = avbdQuatNormalized(dB2W.q * fsp.q);
            pxgArenaStQuat(bcBase + 0u, qStart);
            pxgArenaStVec3(bcBase + 16u, pStart);

            const float4 curVel0 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 curVel1 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            const PxgVec3 vTgs = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            const PxgVec3 wTgs = pxgMat33Transform(sqrtInvI, pxgVec3(curVel0.w, curVel1.x, curVel1.y));

            const PxgVec3 pHat = pStart + vTgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wTgs, h);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
            const float invMass = pxgArenaF(bcBase + 40u);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, qStart);

            AvbdBodyPrimalWgsl bp;
            bp.target = pHat;
            bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = pxgArenaU(bcBase + 72u);
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);

            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pStart);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qStart);
        }

        for (uint b = 1u + tid; b < bodyOffset; b += stride)
        {
            const uint ebBase = p.embedBodies + b * 128u;
            if (pxgArenaU(ebBase + 40u) == 0u) continue;
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 kLin = pxgArenaLdVec3(ebBase + 28u);
            const PxgVec3 kAng = pxgArenaLdVec3(ebBase + 44u);
            const PxgVec3 pStart = fsp.p + kLin * tStart;
            const PxgQuat qStart = avbdEmbedIntegrateQuatExact(fsp.q, kAng, tStart);
            const PxgVec3 pHat = fsp.p + kLin * tEnd;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, kAng, tEnd);
            pxgArenaStQuat(s.bodiesCold + b * 112u + 0u, qStart);
            pxgArenaStVec3(s.bodiesCold + b * 112u + 16u, pStart);
            pxgArenaStVec3(s.bodiesPrimal + b * 64u + 0u, pHat);
            pxgArenaStQuat(s.bodiesPrimal + b * 64u + 16u, qHat);
            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pStart);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qStart);
        }
        pxgStorageGroupBarrier();

        if (iterIdx > 0u)
        {
            for (uint jid = tid; jid < rigidJointCount; jid += stride)
            {
                const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
                if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
                const uint jrBase = p.genRows + jid * 1240u;
                const uint nRows = pxgArenaU(jrBase + 1180u);
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) == 0u)
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                }
            }
            pxgStorageGroupBarrier();
        }
    }
    else
    {
        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const uint txBase = core.solverBodyTxIDataPool + b * 64u;

            const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
            const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
            const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);
            const float4 dLin = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 dAngState = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            const PxgVec3 vPgs = pxgVec3(initLin.x + dLin.x, initLin.y + dLin.y, initLin.z + dLin.z);
            const PxgVec3 wPgs = pxgVec3(initAng.x, initAng.y, initAng.z) +
                pxgMat33Transform(sqrtInvI, pxgVec3(dAngState.x, dAngState.y, dAngState.z));

            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 pHat = fsp.p + vPgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, wPgs, h);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
            const float invMass = pxgArenaF(bcBase + 40u);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, fsp.q);

            AvbdBodyPrimalWgsl bp;
            bp.target = pHat;
            bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = pxgArenaU(bcBase + 72u);
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);

            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pHat);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qHat);
        }
        pxgStorageGroupBarrier();

        if (iterIdx > 0u)
        {
            for (uint jid = tid; jid < rigidJointCount; jid += stride)
            {
                const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
                if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
                const uint jrBase = p.genRows + jid * 1240u;
                const uint exBase = p.embedExtra + jid * 632u;
                const uint nRows = pxgArenaU(jrBase + 1180u);
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        pxgArenaSetF(exBase + 192u + r * 4u, pxgArenaF(exBase + 144u + r * 4u));
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                    }
                    else
                    {
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                        const float lo = pxgArenaF(exBase + 0u + r * 4u);
                        const float hi = pxgArenaF(exBase + 48u + r * 4u);
                        const float acc = pxgArenaF(exBase + 96u + r * 4u);
                        pxgArenaSetF(jrBase + 768u + r * 4u, (lo <= -PXG_MAX_F32 * 0.5f) ? lo : (lo - acc));
                        pxgArenaSetF(jrBase + 816u + r * 4u, (hi >= PXG_MAX_F32 * 0.5f) ? hi : (hi - acc));
                    }
                }
            }
            pxgStorageGroupBarrier();
        }
    }

    // Phase A.refresh + Phase B: unified loop with single call sites for
    // avbdEmbedRefreshJointWgsl and avbdEmbedSolveBodyPrimalWgsl so DXC does
    // not inline 5 copies of the 1,600-line joint refresh helper.
    const uint numColors = pxgWgUniform(pxgArenaU(p.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(p.state + 48u));
    const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
    const uint safePos = max(posIters, 1u);
    const uint halfPos = max(safePos >> 1u, 1u);
    const uint nbSweeps = (isTGS != 0u)
        ? (iterIdx == 0u ? clamp(96u / safePos, 10u, 24u) : clamp(64u / safePos, 6u, 16u))
        : (iterIdx == 0u ? clamp(96u / halfPos, 16u, 32u) : clamp(48u / halfPos, 6u, 12u));
    const float tol = 1.0e-4f * max(s.lengthScale, 1.0e-3f);
    const uint startStage = (isTGS != 0u) ? 0u : 1u;
    const uint endStage = nbSweeps + 2u;

    for (uint stage = startStage; stage < endStage; ++stage)
    {
        const bool isSweep = (stage >= 2u);
        const uint sweep = isSweep ? (stage - 2u) : 0u;
        if (isSweep)
        {
            const float stepTol = (sweep >= 1u) ? tol : 0.0f;
            if (sweep >= 1u)
            {
                if (tid == 0u) gAvbdEmbedExceeded.store(0u);
                pxgStorageGroupBarrier();
            }

            for (uint c = 0u; c < totalPasses; ++c)
            {
                const bool isOverflow = (c == numColors);
                const uint cBegin = isOverflow ? 0u : pxgArenaU(p.genColorOffsets + c * 4u);
                const uint cEnd = isOverflow ? overflowCount : pxgArenaU(p.genColorOffsets + (c + 1u) * 4u);
                const uint kStep = isOverflow ? 1u : stride;
                if (!isOverflow || tid == 0u)
                {
                    for (uint k = cBegin + (isOverflow ? 0u : tid); k < cEnd; k += kStep)
                    {
                        const uint bodyId = isOverflow ? pxgArenaU(p.genOverflowBodies + k * 4u)
                            : pxgArenaU(p.genColorBodies + k * 4u);
                        avbdEmbedSolveBodyPrimalWgsl<true>(p, s, bodyId, invH2, stepTol);
                    }
                }
                pxgStorageGroupBarrier();
            }
        }

        const bool captureStart = (stage == 0u);
        const bool pgsLinearize = (isTGS == 0u);
        for (uint jid = tid; jid < rigidJointCount; jid += stride)
            avbdEmbedRefreshJointWgsl<false>(p, s, jid, captureStart, h, totalDt, pgsLinearize);
        pxgStorageGroupBarrier();

        if (stage == 0u)
        {
            for (uint k = tid; k < numActive; k += stride)
            {
                const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
                pxgArenaStVec3(s.livePoses + b * 32u + 0u, pxgArenaLdVec3(s.bodiesPrimal + b * 64u + 0u));
                pxgArenaStQuat(s.livePoses + b * 32u + 16u, pxgArenaLdQuat(s.bodiesPrimal + b * 64u + 16u));
            }
            for (uint b = 1u + tid; b < bodyOffset; b += stride)
            {
                if (pxgArenaU(p.embedBodies + b * 128u + 40u) == 0u) continue;
                pxgArenaStVec3(s.livePoses + b * 32u + 0u, pxgArenaLdVec3(s.bodiesPrimal + b * 64u + 0u));
                pxgArenaStQuat(s.livePoses + b * 32u + 16u, pxgArenaLdQuat(s.bodiesPrimal + b * 64u + 16u));
            }
            pxgStorageGroupBarrier();
        }
        else if (isSweep)
        {
            for (uint jid = tid; jid < rigidJointCount; jid += stride)
                avbdEmbedUpdateJointDualWgsl(p, s, jid, h, totalDt, isTGS == 0u);
            pxgStorageGroupBarrier();

            if (sweep >= 1u)
            {
                for (uint jid = tid; jid < rigidJointCount; jid += stride)
                {
                    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
                    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
                    const uint jrBase = p.genRows + jid * 1240u;
                    const uint exBase = p.embedExtra + jid * 632u;
                    const uint nRows = pxgArenaU(jrBase + 1180u);
                    if (nRows == 0u) continue;
                    AvbdEmbedJointEvalCache jc;
                    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold,
                        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
                    bool exceeded = false;
                    for (uint r = 0u; r < nRows; ++r)
                    {
                        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u) continue;
                        const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
                        float err;
                        if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
                        {
                            const bool isUpper = (pxgArenaF(exBase + 0u + r * 4u) >= 0.0f && pxgArenaF(exBase + 48u + r * 4u) > 0.0f);
                            err = isUpper ? ((C > 0.0f) ? C : 0.0f) : ((C < 0.0f) ? -C : 0.0f);
                        }
                        else
                        {
                            err = abs(C);
                        }
                        if (err > tol) { exceeded = true; break; }
                    }
                    if (exceeded)
                        gAvbdEmbedExceeded.or(1u);
                }
                pxgStorageGroupBarrier();

                if (pxgWgUniform(gAvbdEmbedExceeded.load()) == 0u)
                    break;
            }
        }
    }

    // Phase C: Push updated velocities back into primary TGS/PGS velocity buffer.
    if (isTGS != 0u)
    {
        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint lpBase = s.livePoses + b * 32u;
            const uint lockFlags = pxgArenaU(bcBase + 72u);
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            const PxgVec3 vNew = avbdMaskLockedLinear((lpP - pxgArenaLdVec3(bcBase + 16u)) * invH, lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(pxgArenaLdQuat(bcBase + 0u), lpQ) * invH, lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 angMom = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), wNew);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(vNew.x, vNew.y, vNew.z, angMom.x));
                const uint v1Addr = primaryVelPool + (outputOffset + b + totalBodies) * 16u;
                float4 curVel1 = pxgArenaLdFloat4(v1Addr);
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                pxgArenaStFloat4(v1Addr, curVel1);
            }
        }

        for (uint jid = tid; jid < rigidJointCount; jid += stride)
        {
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
            const uint jrBase = p.genRows + jid * 1240u;
            const uint exBase = p.embedExtra + jid * 632u;
            const uint bcA = s.bodiesCold + w.solver0 * 112u;
            const uint bcB = s.bodiesCold + w.solver1 * 112u;
            const uint nRows = pxgArenaU(jrBase + 1180u);

            PxgVec3 subLin = pxgVec3Zero();
            PxgVec3 subAng = pxgVec3Zero();
            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                    (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                    continue;
                float force = pxgArenaF(jrBase + 672u + r * 4u);
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float pen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                    const float C = avbdEmbedEvalRowCWgsl(jrBase, exBase, w, r, s.livePoses, s.bodiesCold);
                    force = clamp(pen * C, pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
                }
                const float imp = -force * h;
                subLin = subLin + pxgArenaLdVec3(jrBase + 0u + r * 12u) * imp;
                subAng = subAng + pxgArenaLdVec3(jrBase + 144u + r * 12u) * imp;
            }
            subAng = subAng - pxgCross(pxgArenaLdVec3(jrBase + 1168u), subLin);
            pxgArenaStVec3(exBase + 552u, pxgArenaLdVec3(exBase + 552u) + subLin);
            pxgArenaStVec3(exBase + 568u, pxgArenaLdVec3(exBase + 568u) + subAng);

            if (iterIdx == 0u)
            {
                pxgArenaSetU(exBase + 564u, nRows);
                for (uint r = 0u; r < nRows; ++r)
                    pxgArenaSetF(exBase + 240u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
                pxgArenaSetU(exBase + 580u, 1u);
            }
        }
    }
    else
    {
        for (uint jid = tid; jid < rigidJointCount; jid += stride)
        {
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
            const uint jrBase = p.genRows + jid * 1240u;
            const uint exBase = p.embedExtra + jid * 632u;
            const uint bcA = s.bodiesCold + w.solver0 * 112u;
            const uint bcB = s.bodiesCold + w.solver1 * 112u;
            const uint nRows = pxgArenaU(jrBase + 1180u);

            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u) continue;
                const float origMin = pxgArenaF(exBase + 0u + r * 4u);
                const float origMax = pxgArenaF(exBase + 48u + r * 4u);
                if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                {
                    const float pen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                    const float C = avbdEmbedEvalRowCWgsl(jrBase, exBase, w, r, s.livePoses, s.bodiesCold);
                    pxgArenaSetF(exBase + 144u + r * 4u, clamp(pen * C, origMin, origMax));
                }
                else
                {
                    const float lam = pxgArenaF(jrBase + 672u + r * 4u);
                    const float nextAccum = (iterIdx == 0u) ? lam : (pxgArenaF(exBase + 96u + r * 4u) + lam);
                    pxgArenaSetF(exBase + 96u + r * 4u, clamp(nextAccum, origMin, origMax));
                }
            }

            if (iterIdx + 1u == posIters)
            {
                PxgVec3 lin = pxgVec3Zero();
                PxgVec3 ang = pxgVec3Zero();
                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                    if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                        (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                        continue;
                    const float force = ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                        ? pxgArenaF(exBase + 144u + r * 4u)
                        : pxgArenaF(exBase + 96u + r * 4u);
                    const float imp = -force * h;
                    lin = lin + pxgArenaLdVec3(jrBase + 0u + r * 12u) * imp;
                    ang = ang + pxgArenaLdVec3(jrBase + 144u + r * 12u) * imp;
                }
                ang = ang - pxgCross(pxgArenaLdVec3(jrBase + 1168u), lin);
                pxgArenaStVec3(exBase + 552u, lin);
                pxgArenaStVec3(exBase + 568u, ang);
                pxgArenaSetU(exBase + 564u, nRows);
                for (uint r = 0u; r < nRows; ++r)
                    pxgArenaSetF(exBase + 240u + r * 4u, pxgArenaF(exBase + 96u + r * 4u));
                pxgArenaSetU(exBase + 580u, 1u);
            }
        }

        for (uint k = tid; k < numActive; k += stride)
        {
            const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const uint lpBase = s.livePoses + b * 32u;
            const uint lockFlags = pxgArenaU(bcBase + 72u);
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            const PxgVec3 vNew = avbdMaskLockedLinear((lpP - fsp.p) * invH, lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(fsp.q, lpQ) * invH, lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
                const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
                const PxgVec3 dLin = pxgVec3(vNew.x - initLin.x, vNew.y - initLin.y, vNew.z - initLin.z);
                const PxgVec3 dAng = pxgVec3(wNew.x - initAng.x, wNew.y - initAng.y, wNew.z - initAng.z);
                const PxgVec3 dAngState = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), dAng);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(dLin.x, dLin.y, dLin.z, 0.0f));
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u, float4(dAngState.x, dAngState.y, dAngState.z, 0.0f));
            }
            if (iterIdx + 1u == posIters)
            {
                pxgArenaStVec3(ebBase + 96u, lpP);
                pxgArenaStQuat(ebBase + 112u, lpQ);
            }
        }
        if (iterIdx + 1u == posIters)
        {
            for (uint b = 1u + tid; b < bodyOffset; b += stride)
            {
                const uint ebBase = p.embedBodies + b * 128u;
                const uint lpBase = s.livePoses + b * 32u;
                pxgArenaStVec3(ebBase + 96u, pxgArenaLdVec3(lpBase + 0u));
                pxgArenaStQuat(ebBase + 112u, pxgArenaLdQuat(lpBase + 16u));
            }
        }
    }
}

// ===========================================================================
// WGSL Kernel 3: avbdGpuEmbeddedVelIterCoopLaunch (single workgroup 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedVelIterCoopLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);

    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    if (numActive == 0u)
        return;

    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    const float invH2 = invH * invH;
    if (!pxgWgUniformB(h > 0.0f))
        return;

    const uint tid = gtid.x;
    const uint stride = 128u;
    const uint bodyOffset = pxgWgUniform(s.bodyOffset);
    const uint totalBodies = pxgWgUniform(core.numSolverBodies);
    const uint outputOffset = pxgWgUniform(core.accumulatedBodyDeltaVOffset);
    const uint rigidJointCount = pxgWgUniform(p.rigidJointCount);

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        const uint ebBase = p.embedBodies + b * 128u;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint txBase = core.solverBodyTxIDataPool + b * 64u;
        const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);

        PxgVec3 pStart, vCur, wCur;
        PxgQuat qStart;
        if (isTGS != 0u)
        {
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgTransform dB2W = pxgArenaLdTransform(txBase + 0u);
            pStart = fsp.p + dB2W.p;
            qStart = avbdQuatNormalized(dB2W.q * fsp.q);
            const float4 curVel0 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 curVel1 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            vCur = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            wCur = pxgMat33Transform(sqrtInvI, pxgVec3(curVel0.w, curVel1.x, curVel1.y));
        }
        else
        {
            pStart = pxgArenaLdVec3(ebBase + 96u);
            qStart = pxgArenaLdQuat(ebBase + 112u);
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
            const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
            const float4 dLin = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 dAngState = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            vCur = pxgVec3(initLin.x + dLin.x, initLin.y + dLin.y, initLin.z + dLin.z);
            wCur = pxgVec3(initAng.x, initAng.y, initAng.z) +
                pxgMat33Transform(sqrtInvI, pxgVec3(dAngState.x, dAngState.y, dAngState.z));
        }

        pxgArenaStQuat(bcBase + 0u, qStart);
        pxgArenaStVec3(bcBase + 16u, pStart);

        const PxgVec3 pHat = pStart + vCur * h;
        const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wCur, h);
        pxgArenaStVec3(s.livePoses + b * 32u + 0u, pHat);
        pxgArenaStQuat(s.livePoses + b * 32u + 16u, qHat);
        const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
        const float invMass = pxgArenaF(bcBase + 40u);
        const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, qStart);

        AvbdBodyPrimalWgsl bp;
        bp.target = pHat;
        bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
        bp.rotationTarget = qHat;
        bp.i00 = worldI.column0.x * invH2;
        bp.i11 = worldI.column1.y * invH2;
        bp.i22 = worldI.column2.z * invH2;
        bp.lockFlags = pxgArenaU(bcBase + 72u);
        bp.i01 = worldI.column0.y * invH2;
        bp.i02 = worldI.column0.z * invH2;
        bp.i12 = worldI.column1.z * invH2;
        avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);
    }

    for (uint b = 1u + tid; b < bodyOffset; b += stride)
    {
        const uint ebBase = p.embedBodies + b * 128u;
        if (pxgArenaU(ebBase + 40u) == 0u) continue;
        const uint lpBase = s.livePoses + b * 32u;
        const PxgVec3 pStart = (isTGS != 0u) ? pxgArenaLdVec3(lpBase + 0u) : pxgArenaLdVec3(ebBase + 96u);
        const PxgQuat qStart = (isTGS != 0u) ? pxgArenaLdQuat(lpBase + 16u) : pxgArenaLdQuat(ebBase + 112u);
        pxgArenaStQuat(s.bodiesCold + b * 112u + 0u, qStart);
        pxgArenaStVec3(s.bodiesCold + b * 112u + 16u, pStart);
        pxgArenaStVec3(lpBase + 0u, pStart + pxgArenaLdVec3(ebBase + 28u) * h);
        pxgArenaStQuat(lpBase + 16u, avbdEmbedIntegrateQuatExact(qStart, pxgArenaLdVec3(ebBase + 44u), h));
    }
    pxgStorageGroupBarrier();

    for (uint jid = tid; jid < rigidJointCount; jid += stride)
    {
        const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
        if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
        const uint jrBase = p.genRows + jid * 1240u;
        const uint exBase = p.embedExtra + jid * 632u;
        pxgArenaSetU(exBase + 588u, pxgArenaU(exBase + 584u));
        pxgArenaSetU(exBase + 592u, pxgArenaU(jrBase + 1196u));
        pxgArenaSetU(exBase + 584u, 0u);

        const uint bcA = s.bodiesCold + w.solver0 * 112u;
        const uint bcB = s.bodiesCold + w.solver1 * 112u;
        pxgArenaStVec3(jrBase + 1104u, ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgVec3Zero() : pxgArenaLdVec3(bcA + 16u));
        pxgArenaStQuat(jrBase + 1136u, ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : pxgArenaLdQuat(bcA + 0u));
        pxgArenaStVec3(jrBase + 1120u, ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgVec3Zero() : pxgArenaLdVec3(bcB + 16u));
        pxgArenaStQuat(jrBase + 1152u, ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : pxgArenaLdQuat(bcB + 0u));

        const uint nRows = pxgArenaU(jrBase + 1180u);
        for (uint r = 0u; r < nRows; ++r)
        {
            const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
            pxgArenaSetF(exBase + 336u + r * 4u, pxgArenaF(jrBase + 576u + r * 4u));
            pxgArenaSetF(exBase + 384u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
            pxgArenaSetF(exBase + 432u + r * 4u, pxgArenaF(jrBase + 720u + r * 4u));
            pxgArenaSetF(exBase + 480u + r * 4u, pxgArenaF(jrBase + 864u + r * 4u));
            avbdEmbedStU8Owned(exBase + 528u + r, rf);
            pxgArenaSetF(exBase + 192u + r * 4u, 0.0f);

            if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u) continue;
            if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
            {
                pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
                if (!(pxgArenaF(jrBase + 912u + r * 4u) > 0.0f))
                    avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_ACTIVE);
            }
            else if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
            {
                const float activeLoad = (isTGS != 0u) ? pxgArenaF(jrBase + 672u + r * 4u) : pxgArenaF(exBase + 96u + r * 4u);
                if (abs(activeLoad) <= 1.0e-6f)
                    avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_ACTIVE);
                pxgArenaSetF(jrBase + 576u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 720u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 768u + r * 4u, pxgArenaF(exBase + 0u + r * 4u));
                pxgArenaSetF(jrBase + 816u + r * 4u, pxgArenaF(exBase + 48u + r * 4u));
            }
            else
            {
                avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_POINT_LOCK);
                pxgArenaSetF(jrBase + 576u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 720u + r * 4u, 0.0f);
                pxgArenaSetF(jrBase + 768u + r * 4u, pxgArenaF(exBase + 0u + r * 4u));
                pxgArenaSetF(jrBase + 816u + r * 4u, pxgArenaF(exBase + 48u + r * 4u));
            }
        }
        avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
    }
    pxgStorageGroupBarrier();

    const uint numColors = pxgWgUniform(pxgArenaU(p.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(p.state + 48u));
    const uint totalPasses = numColors + ((overflowCount > 0u) ? 1u : 0u);
    for (uint sweep = 0u; sweep < 4u; ++sweep)
    {
        for (uint c = 0u; c < totalPasses; ++c)
        {
            const bool isOverflow = (c == numColors);
            const uint cBegin = isOverflow ? 0u : pxgArenaU(p.genColorOffsets + c * 4u);
            const uint cEnd = isOverflow ? overflowCount : pxgArenaU(p.genColorOffsets + (c + 1u) * 4u);
            const uint kStep = isOverflow ? 1u : stride;
            if (!isOverflow || tid == 0u)
            {
                for (uint k = cBegin + (isOverflow ? 0u : tid); k < cEnd; k += kStep)
                {
                    const uint bodyId = isOverflow ? pxgArenaU(p.genOverflowBodies + k * 4u)
                        : pxgArenaU(p.genColorBodies + k * 4u);
                    avbdEmbedSolveBodyPrimalWgsl<false>(p, s, bodyId, invH2, 0.0f);
                }
            }
            pxgStorageGroupBarrier();
        }

        for (uint jid = tid; jid < rigidJointCount; jid += stride)
        {
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
            const uint jrBase = p.genRows + jid * 1240u;
            const uint exBase = p.embedExtra + jid * 632u;
            const uint nRows = pxgArenaU(jrBase + 1180u);
            if (nRows == 0u) continue;
            AvbdEmbedJointEvalCache jc;
            avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold,
                AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
            const float ptMin = pxgArenaF(jrBase + 1116u);
            const float ptMax = pxgArenaF(jrBase + 1132u);
            for (uint r = 0u; r < nRows; ++r)
            {
                const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u) continue;
                float dualStep = pxgArenaF(jrBase + 720u + r * 4u);
                avbdEmbedHardJointPenaltyCached(false, dualStep, pxgArenaF(jrBase + 1056u + r * 4u),
                    ptMin, ptMax, invH2, dualStep);
                const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
                const float next = clamp(pxgArenaF(jrBase + 672u + r * 4u) + dualStep * C,
                    pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
                pxgArenaSetF(jrBase + 672u + r * 4u, next);
            }
        }
        pxgStorageGroupBarrier();
    }

    for (uint k = tid; k < numActive; k += stride)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        const uint ebBase = p.embedBodies + b * 128u;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint lpBase = s.livePoses + b * 32u;
        const uint lockFlags = pxgArenaU(bcBase + 72u);
        const PxgVec3 startP = pxgArenaLdVec3(bcBase + 16u);
        const PxgQuat startQ = pxgArenaLdQuat(bcBase + 0u);
        const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
        const PxgVec3 vNew = avbdMaskLockedLinear((lpP - startP) * invH, lockFlags);
        const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(startQ, lpQ) * invH, lockFlags);
        if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
        {
            if (isTGS != 0u)
            {
                const PxgVec3 angMom = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), wNew);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(vNew.x, vNew.y, vNew.z, angMom.x));
                const uint v1Addr = primaryVelPool + (outputOffset + b + totalBodies) * 16u;
                float4 curVel1 = pxgArenaLdFloat4(v1Addr);
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                pxgArenaStFloat4(v1Addr, curVel1);
            }
            else
            {
                const uint sdBase = core.solverBodyDataPool + b * 96u;
                const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
                const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
                const PxgVec3 dLin = pxgVec3(vNew.x - initLin.x, vNew.y - initLin.y, vNew.z - initLin.z);
                const PxgVec3 dAng = pxgVec3(wNew.x - initAng.x, wNew.y - initAng.y, wNew.z - initAng.z);
                const PxgVec3 dAngState = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), dAng);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(dLin.x, dLin.y, dLin.z, 0.0f));
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u, float4(dAngState.x, dAngState.y, dAngState.z, 0.0f));
            }
        }
        pxgArenaStVec3(lpBase + 0u, startP);
        pxgArenaStQuat(lpBase + 16u, startQ);
    }

    for (uint b = 1u + tid; b < bodyOffset; b += stride)
    {
        if (pxgArenaU(p.embedBodies + b * 128u + 40u) == 0u) continue;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint lpBase = s.livePoses + b * 32u;
        pxgArenaStVec3(lpBase + 0u, pxgArenaLdVec3(bcBase + 16u));
        pxgArenaStQuat(lpBase + 16u, pxgArenaLdQuat(bcBase + 0u));
    }

    for (uint jid = tid; jid < rigidJointCount; jid += stride)
    {
        const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
        if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u) continue;
        const uint jrBase = p.genRows + jid * 1240u;
        const uint exBase = p.embedExtra + jid * 632u;
        pxgArenaSetU(exBase + 584u, pxgArenaU(exBase + 588u));
        pxgArenaSetU(jrBase + 1196u, pxgArenaU(exBase + 592u));
        const uint nRows = pxgArenaU(jrBase + 1180u);
        for (uint r = 0u; r < nRows; ++r)
        {
            pxgArenaSetF(jrBase + 576u + r * 4u, pxgArenaF(exBase + 336u + r * 4u));
            pxgArenaSetF(jrBase + 672u + r * 4u, pxgArenaF(exBase + 384u + r * 4u));
            pxgArenaSetF(jrBase + 720u + r * 4u, pxgArenaF(exBase + 432u + r * 4u));
            pxgArenaSetF(jrBase + 864u + r * 4u, pxgArenaF(exBase + 480u + r * 4u));
            avbdEmbedStU8Owned(jrBase + 1216u + r, pxgArenaLdU8(exBase + 528u + r));
        }
    }
}

// ===========================================================================
// WGSL Kernel 4: avbdGpuEmbeddedWritebackLaunch (multi-block 128)
// ===========================================================================
[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbeddedWritebackLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;

    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const uint jrBase = p.genRows + jid * 1240u;
    const uint exBase = p.embedExtra + jid * 632u;
    const float totalDt = s.dt;

    const PxgVec3 lin = pxgArenaLdVec3(exBase + 552u);
    const PxgVec3 ang = pxgArenaLdVec3(exBase + 568u);
    const bool linBreakable = (w.linBreakForce < PXG_MAX_F32);
    const bool angBreakable = (w.angBreakForce < PXG_MAX_F32);
    const bool broken =
        (linBreakable && sqrt(pxgDot(lin, lin)) > w.linBreakForce * totalDt) ||
        (angBreakable && sqrt(pxgDot(ang, ang)) > w.angBreakForce * totalDt);

    const uint wbBase = core.constraintWriteBack + w.wb * 32u;
    pxgArenaStFloat4(wbBase + 0u, float4(lin.x, lin.y, lin.z, asfloat(broken ? 1u : 0u)));
    pxgArenaStFloat4(wbBase + 16u, float4(ang.x, ang.y, ang.z, 0.0f));

    if (p.history != 0u && w.wb < p.historySlots)
    {
        const uint hBase = p.history + w.wb * 216u;
        const bool isCpuPrepped = (w.flags & AVBD_WORK_CPU_PREPPED) != 0u;
        const uint captured = pxgArenaU(exBase + 580u);
        const uint jrRows = pxgArenaU(jrBase + 1180u);
        const uint nRows = (captured != 0u) ? pxgArenaU(exBase + 564u) : jrRows;
        pxgArenaSetU(hBase + 8u, p.revision);
        pxgArenaSetU(hBase + 16u, w.wb);
        pxgArenaSetU(hBase + 20u, nRows);
        const uint ptInit = ((w.flags & AVBD_WORK_POINT_LOCK) != 0u && pxgArenaU(p.state + 52u) != 0u) ? 1u : 0u;
        pxgArenaSetU(hBase + 24u, ptInit);
        pxgArenaStVec3(hBase + 88u, pxgArenaLdVec3(jrBase + 1184u));
        pxgArenaStVec3(hBase + 104u, pxgArenaLdVec3(jrBase + 1200u));
        pxgArenaSetU(hBase + 0u, ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + w.solver0 * 112u + 92u));
        pxgArenaSetU(hBase + 4u, ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? PXG_INVALID_NODE : pxgArenaU(s.bodiesCold + w.solver1 * 112u + 92u));
        if (!isCpuPrepped)
        {
            const uint jBase = pxgArenaU(p.pre + 216u) + w.slot * 448u;
            pxgArenaSetU(hBase + 12u, pxgArenaU(jBase + 424u));
            pxgArenaStTransform(hBase + 32u, pxgArenaLdTransform(jBase + 16u));
            pxgArenaStTransform(hBase + 60u, pxgArenaLdTransform(jBase + 48u));
        }
        else
        {
            pxgArenaSetU(hBase + 12u, 0u);
            pxgArenaStTransform(hBase + 32u, avbdTransformIdentity());
            pxgArenaStTransform(hBase + 60u, avbdTransformIdentity());
        }
        for (uint r = 0u; r < AVBD_EMBED_MAX_GEN_ROWS; ++r)
        {
            if (r < nRows)
            {
                const float lVal = (captured != 0u) ? pxgArenaF(exBase + 240u + r * 4u) : pxgArenaF(jrBase + 672u + r * 4u);
                const float rVal = (r < jrRows) ? pxgArenaF(jrBase + 720u + r * 4u) : AVBD_EMBED_RHO_INIT;
                pxgArenaSetF(hBase + 120u + r * 4u, lVal);
                pxgArenaSetF(hBase + 168u + r * 4u, rVal);
            }
            else
            {
                pxgArenaSetF(hBase + 120u + r * 4u, 0.0f);
                pxgArenaSetF(hBase + 168u + r * 4u, 0.0f);
            }
        }
    }
}

// ===========================================================================
// WGSL Multi-Workgroup Embedded AVBD Kernels
// ===========================================================================

void avbdEmbedWriteIndWgsl(uint indirectArgs, uint slot, uint gx)
{
    const uint base = indirectArgs + slot * 16u;
    pxgArenaSetU(base + 0u, gx);
    pxgArenaSetU(base + 4u, 1u);
    pxgArenaSetU(base + 8u, 1u);
    pxgArenaSetU(base + 12u, 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepBodiesLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint bodyOffset,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint tid = gtid.x;
    if (gid.x == 0u)
    {
        if (tid == 0u)
        {
            for (uint i = 0u; i < 18u; ++i) pxgArenaSetU(p.state + i * 4u, 0u);
            for (uint i = 0u; i < 16u; ++i) pxgArenaSetU(s.counters + i * 4u, 0u);
        }
        if (tid < AVBD_EMBED_MAX_GEN_COLORS)
            pxgArenaSetU(p.genColorCounts + tid * 4u, 0u);
        if (tid < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS)
            pxgArenaSetU(p.genColorRoundCounts + tid * 4u, 0u);
    }

    const uint b = gid.x * 128u + tid;
    if (b >= numSolverBodies)
        return;

    pxgArenaSetU(p.bodyJointCount + b * 4u, 0u);

    const uint lpBase = s.livePoses + b * 32u;
    const uint bpBase = s.bodiesPrimal + b * 64u;
    const uint bcBase = s.bodiesCold + b * 112u;
    const uint ebBase = p.embedBodies + b * 128u;

    for (uint i = 0u; i < 28u; ++i) pxgArenaSetU(bcBase + i * 4u, 0u);
    for (uint i = 0u; i < 32u; ++i) pxgArenaSetU(ebBase + i * 4u, 0u);

    AvbdBodyPrimalWgsl bp;
    bp.target = pxgVec3Zero(); bp.massInvH2 = 0.0f;
    bp.rotationTarget = pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    bp.i00 = 0.0f; bp.i11 = 0.0f; bp.i22 = 0.0f; bp.lockFlags = 0u;
    bp.i01 = 0.0f; bp.i02 = 0.0f; bp.i12 = 0.0f;

    if (b == 0u)
    {
        pxgArenaStTransform(ebBase + 0u, avbdTransformIdentity());
        pxgArenaStQuat(ebBase + 112u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
        pxgArenaStTransform(bcBase + 0u, avbdTransformIdentity());
        pxgArenaSetU(bcBase + 92u, PXG_INVALID_NODE);
        pxgArenaStVec3(lpBase + 0u, pxgVec3Zero());
        pxgArenaSetU(lpBase + 12u, 0u);
        pxgArenaStQuat(lpBase + 16u, pxgQuat(0.0f, 0.0f, 0.0f, 1.0f));
    }
    else if (b < bodyOffset)
    {
        const uint sdBase = core.solverBodyDataPool + b * 96u;
        const PxgTransform startPose = pxgArenaLdTransform(sdBase + 32u);
        const float4 ang4 = pxgArenaLdFloat4(sdBase + 0u);
        const float4 lin4 = pxgArenaLdFloat4(sdBase + 16u);
        const uint nodeIdx = pxgArenaU(sdBase + 64u);

        pxgArenaStTransform(ebBase + 0u, startPose);
        pxgArenaStVec3(ebBase + 28u, pxgVec3(lin4.x, lin4.y, lin4.z));
        pxgArenaSetU(ebBase + 40u, 1u);
        pxgArenaStVec3(ebBase + 44u, pxgVec3(ang4.x, ang4.y, ang4.z));
        pxgArenaStVec3(ebBase + 96u, startPose.p);
        pxgArenaStQuat(ebBase + 112u, startPose.q);

        pxgArenaStTransform(bcBase + 0u, startPose);
        pxgArenaSetU(bcBase + 92u, nodeIdx);
        pxgArenaSetU(bcBase + 96u, 0u);

        pxgArenaStVec3(lpBase + 0u, startPose.p);
        pxgArenaSetU(lpBase + 12u, 0u);
        pxgArenaStQuat(lpBase + 16u, startPose.q);

        bp.target = startPose.p;
        bp.rotationTarget = startPose.q;
    }
    else
    {
        const uint sdBase = core.solverBodyDataPool + b * 96u;
        const uint nodeIdx = pxgArenaU(sdBase + 64u);
        const uint simBase = core.mBodySimBufferDeviceData + nodeIdx * 224u;
        const PxgTransform startPose = pxgArenaLdTransform(sdBase + 32u);
        const float invMass = pxgArenaF(sdBase + 28u);
        const float4 invI4 = pxgArenaLdFloat4(simBase + 48u);
        const PxgVec3 invInertia = pxgVec3(invI4.x, invI4.y, invI4.z);
        const uint lockFlags = pxgArenaLdU16(simBase + 184u);
        const uint isDyn = (invMass > 0.0f) ? 1u : 0u;

        pxgArenaStTransform(ebBase + 0u, startPose);
        pxgArenaSetU(ebBase + 40u, 0u);
        pxgArenaStMat33(ebBase + 60u, (isDyn != 0u) ? avbdEmbedComputeWorldSqrtInertia(invInertia, startPose.q) : pxgMat33Zero());
        pxgArenaStVec3(ebBase + 96u, startPose.p);
        pxgArenaStQuat(ebBase + 112u, startPose.q);

        pxgArenaStTransform(bcBase + 0u, startPose);
        pxgArenaSetF(bcBase + 40u, invMass);
        pxgArenaStVec3(bcBase + 60u, invInertia);
        pxgArenaSetU(bcBase + 72u, lockFlags);
        pxgArenaSetU(bcBase + 92u, nodeIdx);
        pxgArenaSetU(bcBase + 96u, isDyn);

        pxgArenaStVec3(lpBase + 0u, startPose.p);
        pxgArenaSetU(lpBase + 12u, isDyn);
        pxgArenaStQuat(lpBase + 16u, startPose.q);

        bp.target = startPose.p;
        bp.rotationTarget = startPose.q;
        bp.lockFlags = lockFlags;
    }
    avbdStBodyPrimalWgsl(bpBase, bp);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepJointsLaunch(
    uint solverCoreDesc,
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint id = gid.x * 128u + gtid.x;
    if (id >= p.rigidJointCount)
        return;

    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const PxgPrePrepDescWgsl pre = pxgArenaLdPrePrepDescWgsl(p.pre);
    const uint disabledMask = PXG_CF_eDISABLE_CONSTRAINT | AVBD_CF_eBROKEN;

    const uint wBase = p.work + id * 328u;
    const uint exBase = p.embedExtra + id * 632u;
    pxgArenaStVec3(exBase + 552u, pxgVec3Zero());
    pxgArenaSetU(exBase + 564u, 0u);
    pxgArenaStVec3(exBase + 568u, pxgVec3Zero());
    pxgArenaSetU(exBase + 580u, 0u);
    pxgArenaSetU(exBase + 584u, 0u);

    AvbdWorkMetaWgsl wm;
    wm.solver0 = 0u; wm.solver1 = 0u; wm.slot = 0u; wm.wb = 0u; wm.locked = 0u;
    wm.flags = AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP;
    wm.linBreakForce = PXG_MAX_F32;
    wm.angBreakForce = PXG_MAX_F32;
    wm.invMassScale = float4(1.0f, 1.0f, 1.0f, 1.0f);
    avbdStWorkMetaWgsl(wBase, wm);

    const uint uid = pxgArenaU(pre.mConstraintUniqueIndices + id * 4u);
    if (uid >= p.edges) return;
    const uint slot = pxgArenaU(pre.mNpOutputIndices + uid * 4u);
    if (slot >= p.totalRigidJoints) return;

    const bool isCpuPrepped = (slot >= pre.nbD6RigidJoints);
    if (isCpuPrepped)
    {
        const uint cdBase = pre.constraintData + slot * 64u;
        const uint4 rowMeta = pxgArenaLdUint4(cdBase + 48u);
        const uint cFlags = rowMeta.y;
        if (rowMeta.x == 0u || (cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
            return;
        const uint wbIdx = pxgArenaU(pre.mContactConstantData + uid * 8u + 4u);
        if (wbIdx >= p.writebacks) return;

        const uint ndBase = pre.mPartitionNodeData + uid * 24u;
        const PxgNodeIndexWgsl n0 = pxgArenaLdNodeIndexWgsl(ndBase + 0u);
        const PxgNodeIndexWgsl n1 = pxgArenaLdNodeIndexWgsl(ndBase + 8u);
        uint b0 = 0u, b1 = 0u;
        bool d0 = false, d1 = false;
        uint wFlags = AVBD_WORK_CPU_PREPPED;
        if (!avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n0, 0u, b0, d0, wFlags) ||
            !avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n1, 1u, b1, d1, wFlags))
            return;
        if (!d0 && !d1) return;
        if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1) return;

        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;

        wm.solver0 = b0; wm.solver1 = b1; wm.slot = slot; wm.wb = wbIdx; wm.locked = 0u; wm.flags = wFlags;
        wm.linBreakForce = pxgArenaF(cdBase + 28u);
        wm.angBreakForce = pxgArenaF(cdBase + 44u);
        wm.invMassScale = pxgArenaLdFloat4(cdBase + 0u);
        avbdStWorkMetaWgsl(wBase, wm);
        if (d0) pxgArenaAtomicAddU(p.bodyJointCount + b0 * 4u, 1u);
        if (d1) pxgArenaAtomicAddU(p.bodyJointCount + b1 * 4u, 1u);
    }
    else
    {
        const uint cpBase = pre.rigidConstraintPrePrep + slot * 32u;
        const uint cFlags = pxgArenaU(cpBase + 16u);
        if ((cFlags & disabledMask) != 0u || (cFlags & PXG_CONSTRAINT_eFORCE_AVBD_SOLVER) == 0u)
            return;
        const uint wbIdx = pxgArenaU(cpBase + 28u);
        if (wbIdx >= p.writebacks) return;

        const PxgNodeIndexWgsl n0 = pxgArenaLdNodeIndexWgsl(cpBase + 0u);
        const PxgNodeIndexWgsl n1 = pxgArenaLdNodeIndexWgsl(cpBase + 8u);
        uint b0 = 0u, b1 = 0u;
        bool d0 = false, d1 = false;
        uint wFlags = 0u;
        if (!avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n0, 0u, b0, d0, wFlags) ||
            !avbdEmbedResolveRigidEndpointWgsl(pre.solverBodyIndices, s.bodiesCold, p.nodes, numSolverBodies, n1, 1u, b1, d1, wFlags))
            return;
        if (!d0 && !d1) return;
        if ((wFlags & (AVBD_WORK_STATIC_A | AVBD_WORK_STATIC_B)) == 0u && b0 == b1) return;

        const uint jBase = pre.rigidJointData + slot * 448u;
        const uint locked = pxgArenaU(jBase + 424u);
        const uint limited = pxgArenaU(jBase + 428u);
        const uint driving = pxgArenaU(jBase + 432u);
        if ((cFlags & PXG_CF_eENABLE_EXTENDED_LIMITS) != 0u) wFlags |= AVBD_WORK_EXTENDED_LIMITS;
        if ((cFlags & PXG_CF_eDRIVE_LIMITS_ARE_FORCES) != 0u) wFlags |= AVBD_WORK_DRIVE_LIMITS_ARE_FORCES;
        if (locked == 7u && limited == 0u && driving == 0u) wFlags |= AVBD_WORK_POINT_LOCK;

        wm.solver0 = b0; wm.solver1 = b1; wm.slot = slot; wm.wb = wbIdx; wm.locked = locked; wm.flags = wFlags;
        wm.linBreakForce = pxgArenaF(cpBase + 20u);
        wm.angBreakForce = pxgArenaF(cpBase + 24u);
        wm.invMassScale = pxgArenaLdFloat4(jBase + 0u);
        avbdStWorkMetaWgsl(wBase, wm);
        if (d0) pxgArenaAtomicAddU(p.bodyJointCount + b0 * 4u, 1u);
        if (d1) pxgArenaAtomicAddU(p.bodyJointCount + b1 * 4u, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanBlocksLaunch(
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint chunk = (nbScanBlocks > 0u) ? ((numSolverBodies + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(numSolverBodies, bStart + chunk);
    uint localJ = 0u;
    uint localA = 0u;
    for (uint b = bStart + tid; b < bEnd; b += 128u)
    {
        if (pxgArenaU(s.livePoses + b * 32u + 12u) != 0u)
        {
            const uint jCnt = pxgArenaU(p.bodyJointCount + b * 4u);
            localJ += jCnt;
            localA += (jCnt > 0u) ? 1u : 0u;
        }
    }
    gAvbdEmbedShJ[tid] = localJ;
    gAvbdEmbedShA[tid] = localA;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 64u; step > 0u; step >>= 1u)
    {
        if (tid < step)
        {
            gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
            gAvbdEmbedShA[tid] += gAvbdEmbedShA[tid + step];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && bid < nbScanBlocks)
    {
        pxgArenaSetU(s.blockSums + bid * 4u, gAvbdEmbedShJ[0]);
        pxgArenaSetU(s.blockContactCounts + bid * 4u, gAvbdEmbedShA[0]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanPrefixLaunch(
    uint sharedDesc,
    uint pPtr,
    uint indirectArgs,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gtid : SV_GroupThreadID)
{
    const uint tid = gtid.x;
    if (tid < 36u)
        avbdEmbedWriteIndWgsl(indirectArgs, AVBD_EMBED_IND_COLOR_BASE + tid, 0u);
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint valJ = (tid < nbScanBlocks) ? pxgArenaU(s.blockSums + tid * 4u) : 0u;
    const uint valA = (tid < nbScanBlocks) ? pxgArenaU(s.blockContactCounts + tid * 4u) : 0u;
    gAvbdEmbedShJ[tid] = valJ;
    gAvbdEmbedShA[tid] = valA;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1u; step < 128u; step <<= 1u)
    {
        const uint addJ = (tid >= step) ? gAvbdEmbedShJ[tid - step] : 0u;
        const uint addA = (tid >= step) ? gAvbdEmbedShA[tid - step] : 0u;
        GroupMemoryBarrierWithGroupSync();
        if (tid >= step)
        {
            gAvbdEmbedShJ[tid] += addJ;
            gAvbdEmbedShA[tid] += addA;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid < nbScanBlocks)
    {
        pxgArenaSetU(s.blockSums + tid * 4u, (tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
        pxgArenaSetU(s.blockContactCounts + tid * 4u, (tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
    }
    if (tid == 0u)
    {
        const uint totalJ = gAvbdEmbedShJ[127];
        const uint totalA = gAvbdEmbedShA[127];
        pxgArenaSetU(p.genBodyJointOffsets + numSolverBodies * 4u, totalJ);
        pxgArenaSetU(p.state + 40u, totalA);
        pxgArenaSetU(p.state + 44u, 0u);
        pxgArenaSetU(p.state + 48u, 0u);
        pxgArenaSetU(p.state + 52u, 1u);
        if (totalA > 0u)
        {
            const uint actWgs = (totalA + 127u) / 128u;
            avbdEmbedWriteIndWgsl(indirectArgs, AVBD_EMBED_IND_ACTIVE, actWgs);
            avbdEmbedWriteIndWgsl(indirectArgs, AVBD_EMBED_IND_COLOR_ACTIVE, actWgs);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedScanScatterLaunch(
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint nbScanBlocks,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint bid = gid.x;
    const uint tid = gtid.x;
    const uint chunk = (nbScanBlocks > 0u) ? ((numSolverBodies + nbScanBlocks - 1u) / nbScanBlocks) : 0u;
    const uint bStart = bid * chunk;
    const uint bEnd = min(numSolverBodies, bStart + chunk);
    uint carryJ = pxgArenaU(s.blockSums + bid * 4u);
    uint carryA = pxgArenaU(s.blockContactCounts + bid * 4u);
    for (uint tile = bStart; tile < bEnd; tile += 128u)
    {
        const uint b = tile + tid;
        const uint jCnt = (b < bEnd && pxgArenaU(s.livePoses + b * 32u + 12u) != 0u)
            ? pxgArenaU(p.bodyJointCount + b * 4u) : 0u;
        const uint act = (jCnt > 0u) ? 1u : 0u;
        gAvbdEmbedShJ[tid] = jCnt;
        gAvbdEmbedShA[tid] = act;
        GroupMemoryBarrierWithGroupSync();
        for (uint step = 1u; step < 128u; step <<= 1u)
        {
            const uint addJ = (tid >= step) ? gAvbdEmbedShJ[tid - step] : 0u;
            const uint addA = (tid >= step) ? gAvbdEmbedShA[tid - step] : 0u;
            GroupMemoryBarrierWithGroupSync();
            if (tid >= step)
            {
                gAvbdEmbedShJ[tid] += addJ;
                gAvbdEmbedShA[tid] += addA;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (b < bEnd)
        {
            const uint exclJ = carryJ + ((tid > 0u) ? gAvbdEmbedShJ[tid - 1u] : 0u);
            const uint exclA = carryA + ((tid > 0u) ? gAvbdEmbedShA[tid - 1u] : 0u);
            pxgArenaSetU(p.genBodyJointOffsets + b * 4u, exclJ);
            pxgArenaSetU(p.genBodyJointCursors + b * 4u, exclJ);
            if (act != 0u)
            {
                pxgArenaSetU(p.genActiveBodies + exclA * 4u, b);
                pxgArenaSetU(p.genBodyColors + b * 4u, 0xFFFFFFFFu);
            }
            else
            {
                pxgArenaSetU(p.genBodyColors + b * 4u, 0xFFFFFFFEu);
            }
        }
        carryJ += gAvbdEmbedShJ[127];
        carryA += gAvbdEmbedShA[127];
        GroupMemoryBarrierWithGroupSync();
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedCsrScatterLaunch(
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    if ((w.flags & AVBD_WORK_POINT_LOCK) == 0u)
        pxgArenaAtomicExchangeU(p.state + 52u, 0u);
    if ((w.flags & (AVBD_WORK_STATIC_A | AVBD_WORK_KIN_A)) == 0u)
    {
        const uint dst = pxgArenaAtomicAddU(p.genBodyJointCursors + w.solver0 * 4u, 1u);
        pxgArenaSetU(p.genBodyJointIds + dst * 4u, jid);
    }
    if ((w.flags & (AVBD_WORK_STATIC_B | AVBD_WORK_KIN_B)) == 0u)
    {
        const uint dst = pxgArenaAtomicAddU(p.genBodyJointCursors + w.solver1 * 4u, 1u);
        pxgArenaSetU(p.genBodyJointIds + dst * 4u, jid);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorRound0Launch(
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        pxgArenaSetU(p.genBodyJointCursors + b * 4u, 0u);
        const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
        const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
        const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
        bool conflict = false;
        for (uint slot = jBegin; slot < jEnd && !conflict; ++slot)
        {
            const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
            const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
            const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
            const uint other = (s0 == b) ? s1 : s0;
            if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                continue;
            const uint degO = pxgArenaU(p.genBodyJointOffsets + (other + 1u) * 4u) - pxgArenaU(p.genBodyJointOffsets + other * 4u);
            const uint pO = avbdEmbedColorKeyFromDeg(other, degO);
            if (pO > pB || (pO == pB && other > b))
                conflict = true;
        }
        if (!conflict)
        {
            pxgArenaSetU(p.genBodyColors + b * 4u, 0u);
            localComm = 1u;
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 64u; step > 0u; step >>= 1u)
    {
        if (tid < step) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
    {
        pxgArenaAtomicAddU(p.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
        pxgArenaAtomicAddU(p.genColorCounts + 0u, gAvbdEmbedShJ[0]);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorProposeLaunch(
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (pxgArenaU(p.genColorRoundCounts + 0u) >= numActive)
        return;
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
    if (pxgArenaU(p.genBodyColors + b * 4u) != 0xFFFFFFFFu)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    uint usedMask = 0u;
    const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
    const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
    for (uint slot = jBegin; slot < jEnd; ++slot)
    {
        const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
        const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
        const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
        const uint other = (s0 == b) ? s1 : s0;
        if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
            continue;
        const uint oc = pxgArenaU(p.genBodyColors + other * 4u);
        if (oc < AVBD_EMBED_MAX_GEN_COLORS)
            usedMask |= (1u << oc);
    }
    const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
    pxgArenaSetU(p.genBodyJointCursors + b * 4u, ((roundIdx + 1u) << 8u) | freeCol);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorCommitLaunch(
    uint sharedDesc,
    uint pPtr,
    uint numSolverBodies,
    uint roundIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    if (pxgWgUniform(pxgArenaU(p.genColorRoundCounts + 0u)) >= numActive)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const uint tid = gtid.x;
    const uint k = gid.x * 128u + tid;
    uint localComm = 0u;
    if (k < numActive)
    {
        const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
        if (pxgArenaU(p.genBodyColors + b * 4u) == 0xFFFFFFFFu)
        {
            const uint myTag = pxgArenaU(p.genBodyJointCursors + b * 4u);
            const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
            const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
            const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
            bool conflict = false;
            for (uint slot = jBegin; slot < jEnd && !conflict; ++slot)
            {
                const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
                const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
                const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
                const uint other = (s0 == b) ? s1 : s0;
                if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                    continue;
                if (pxgArenaU(p.genBodyJointCursors + other * 4u) == myTag)
                {
                    const uint degO = pxgArenaU(p.genBodyJointOffsets + (other + 1u) * 4u) - pxgArenaU(p.genBodyJointOffsets + other * 4u);
                    const uint pO = avbdEmbedColorKeyFromDeg(other, degO);
                    if (pO > pB || (pO == pB && other > b))
                        conflict = true;
                }
            }
            if (!conflict)
            {
                const uint freeCol = myTag & 0xFFu;
                pxgArenaSetU(p.genBodyColors + b * 4u, freeCol);
                if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                    pxgArenaAtomicAddU(p.genColorCounts + freeCol * 4u, 1u);
                localComm = 1u;
            }
        }
    }
    gAvbdEmbedShJ[tid] = localComm;
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 64u; step > 0u; step >>= 1u)
    {
        if (tid < step) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
        GroupMemoryBarrierWithGroupSync();
    }
    if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
        pxgArenaAtomicAddU(p.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorFinalizeLaunch(
    uint sharedDesc,
    uint pPtr,
    uint indirectArgs,
    uint numSolverBodies,
    uint startRound,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgWgUniform(pxgArenaU(p.state + 40u));
    if (numActive == 0u)
        return;

    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const uint tid = gtid.x;
    if (pxgWgUniform(pxgArenaU(p.genColorRoundCounts + 0u)) < numActive)
    {
        if (tid == 0u)
            pxgArenaSetU(p.state + 48u, 0u);
        pxgStorageGroupBarrier();
        for (uint k = tid; k < numActive; k += 128u)
        {
            const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
            if (pxgArenaU(p.genBodyColors + b * 4u) == 0xFFFFFFFFu)
            {
                const uint dst = pxgArenaAtomicAddU(p.state + 48u, 1u);
                pxgArenaSetU(p.genOverflowBodies + dst * 4u, b);
            }
        }
        pxgStorageGroupBarrier();
        const uint remCount = pxgWgUniform(pxgArenaU(p.state + 48u));
        for (uint round = startRound; round < AVBD_EMBED_MAX_GEN_COLOR_ROUNDS; ++round)
        {
            if (pxgWgUniform(pxgArenaU(p.genColorRoundCounts + 0u)) >= numActive)
                break;
            const uint roundTag = (round + 1u) << 8u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = pxgArenaU(p.genOverflowBodies + i * 4u);
                if (pxgArenaU(p.genBodyColors + b * 4u) != 0xFFFFFFFFu)
                    continue;
                uint usedMask = 0u;
                const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
                for (uint slot = jBegin; slot < jEnd; ++slot)
                {
                    const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
                    const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
                    const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    const uint oc = pxgArenaU(p.genBodyColors + other * 4u);
                    if (oc < AVBD_EMBED_MAX_GEN_COLORS)
                        usedMask |= (1u << oc);
                }
                const uint freeCol = (usedMask != 0xFFFFFFFFu) ? firstbitlow(~usedMask) : AVBD_EMBED_MAX_GEN_COLORS;
                pxgArenaSetU(p.genBodyJointCursors + b * 4u, roundTag | freeCol);
            }
            pxgStorageGroupBarrier();
            uint localComm = 0u;
            for (uint i = tid; i < remCount; i += 128u)
            {
                const uint b = pxgArenaU(p.genOverflowBodies + i * 4u);
                if (pxgArenaU(p.genBodyColors + b * 4u) != 0xFFFFFFFFu)
                    continue;
                const uint myTag = pxgArenaU(p.genBodyJointCursors + b * 4u);
                const uint jBegin = pxgArenaU(p.genBodyJointOffsets + b * 4u);
                const uint jEnd = pxgArenaU(p.genBodyJointOffsets + (b + 1u) * 4u);
                const uint pB = avbdEmbedColorKeyFromDeg(b, jEnd - jBegin);
                bool conflict = false;
                for (uint slot = jBegin; slot < jEnd && !conflict; ++slot)
                {
                    const uint jid = pxgArenaU(p.genBodyJointIds + slot * 4u);
                    const uint s0 = pxgArenaU(p.work + jid * 328u + 0u);
                    const uint s1 = pxgArenaU(p.work + jid * 328u + 4u);
                    const uint other = (s0 == b) ? s1 : s0;
                    if (other == 0u || other >= numSolverBodies || pxgArenaU(s.livePoses + other * 32u + 12u) == 0u)
                        continue;
                    if (pxgArenaU(p.genBodyJointCursors + other * 4u) == myTag)
                    {
                        const uint degO = pxgArenaU(p.genBodyJointOffsets + (other + 1u) * 4u) - pxgArenaU(p.genBodyJointOffsets + other * 4u);
                        const uint pO = avbdEmbedColorKeyFromDeg(other, degO);
                        if (pO > pB || (pO == pB && other > b))
                            conflict = true;
                    }
                }
                if (!conflict)
                {
                    const uint freeCol = myTag & 0xFFu;
                    pxgArenaSetU(p.genBodyColors + b * 4u, freeCol);
                    if (freeCol < AVBD_EMBED_MAX_GEN_COLORS)
                        pxgArenaAtomicAddU(p.genColorCounts + freeCol * 4u, 1u);
                    ++localComm;
                }
            }
            gAvbdEmbedShJ[tid] = localComm;
            GroupMemoryBarrierWithGroupSync();
            for (uint step = 64u; step > 0u; step >>= 1u)
            {
                if (tid < step) gAvbdEmbedShJ[tid] += gAvbdEmbedShJ[tid + step];
                GroupMemoryBarrierWithGroupSync();
            }
            if (tid == 0u && gAvbdEmbedShJ[0] != 0u)
                pxgArenaAtomicAddU(p.genColorRoundCounts + 0u, gAvbdEmbedShJ[0]);
            pxgStorageGroupBarrier();
        }
    }

    if (tid == 0u)
    {
        uint nAct = 0u;
        for (uint c = 0u; c < AVBD_EMBED_MAX_GEN_COLORS; ++c)
        {
            pxgArenaSetU(p.genColorCursors + c * 4u, 0u);
            if (pxgArenaU(p.genColorCounts + c * 4u) > 0u)
                gAvbdEmbedShJ[nAct++] = c;
        }
        for (uint i = 1u; i < nAct; ++i)
        {
            const uint key = gAvbdEmbedShJ[i];
            const uint keyCnt = pxgArenaU(p.genColorCounts + key * 4u);
            uint j = i;
            while (j > 0u && pxgArenaU(p.genColorCounts + gAvbdEmbedShJ[j - 1u] * 4u) < keyCnt)
            {
                gAvbdEmbedShJ[j] = gAvbdEmbedShJ[j - 1u];
                --j;
            }
            gAvbdEmbedShJ[j] = key;
        }
        uint off = 0u;
        bool hasTail = false;
        for (uint idx = 0u; idx < nAct; ++idx)
        {
            const uint origC = gAvbdEmbedShJ[idx];
            const uint cnt = pxgArenaU(p.genColorCounts + origC * 4u);
            pxgArenaSetU(p.genColorOffsets + idx * 4u, off);
            pxgArenaSetU(p.genColorCursors + origC * 4u, off);
            off += cnt;
            if (idx < AVBD_EMBED_MULTIWG_HEAD_CAP && cnt > AVBD_EMBED_MULTIWG_TAIL_THRESH)
                avbdEmbedWriteIndWgsl(indirectArgs, AVBD_EMBED_IND_COLOR_BASE + idx,
                    (cnt + AVBD_EMBED_MULTIWG_COLOR_BLOCK_DIM - 1u) / AVBD_EMBED_MULTIWG_COLOR_BLOCK_DIM);
            else
                hasTail = true;
        }
        pxgArenaSetU(p.genColorOffsets + nAct * 4u, off);
        pxgArenaSetU(p.state + 44u, nAct);
        pxgArenaSetU(p.state + 48u, 0u);
        if (hasTail || off < numActive)
            avbdEmbedWriteIndWgsl(indirectArgs, AVBD_EMBED_IND_TAIL, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedColorScatterLaunch(
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    const uint k = gid.x * 128u + gtid.x;
    if (k >= numActive)
        return;
    const uint b = pxgArenaU(p.genActiveBodies + k * 4u);
    const uint col = pxgArenaU(p.genBodyColors + b * 4u);
    if (col < AVBD_EMBED_MAX_GEN_COLORS)
    {
        const uint dst = pxgArenaAtomicAddU(p.genColorCursors + col * 4u, 1u);
        pxgArenaSetU(p.genColorBodies + dst * 4u, b);
    }
    else
    {
        const uint dst = pxgArenaAtomicAddU(p.state + 48u, 1u);
        pxgArenaSetU(p.genOverflowBodies + dst * 4u, b);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrepRefreshLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    avbdEmbedRefreshJointWgsl<true>(p, s, jid, true, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepBeginBodiesLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint iterIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (numActive == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint bodyOffset = s.bodyOffset;
    const uint totalBodies = core.numSolverBodies;
    const uint outputOffset = core.accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;
    if (idx == 0u)
        pxgArenaSetU(p.state + 68u, 1u);

    if (isTGS != 0u)
    {
        const float tStart = float(iterIdx) * h;
        const float tEnd = float(iterIdx + 1u) * h;
        if (idx < numActive)
        {
            const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint txBase = core.solverBodyTxIDataPool + b * 64u;

            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgTransform dB2W = pxgArenaLdTransform(txBase + 0u);
            const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);

            const PxgVec3 pStart = fsp.p + dB2W.p;
            const PxgQuat qStart = avbdQuatNormalized(dB2W.q * fsp.q);
            pxgArenaStQuat(bcBase + 0u, qStart);
            pxgArenaStVec3(bcBase + 16u, pStart);

            const float4 curVel0 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 curVel1 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            const PxgVec3 vTgs = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            const PxgVec3 wTgs = pxgMat33Transform(sqrtInvI, pxgVec3(curVel0.w, curVel1.x, curVel1.y));

            const PxgVec3 pHat = pStart + vTgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wTgs, h);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
            const float invMass = pxgArenaF(bcBase + 40u);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, qStart);

            AvbdBodyPrimalWgsl bp;
            bp.target = pHat;
            bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = pxgArenaU(bcBase + 72u);
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);

            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pStart);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qStart);
        }
        const uint kinB = 1u + idx;
        if (kinB < bodyOffset)
        {
            const uint ebBase = p.embedBodies + kinB * 128u;
            if (pxgArenaU(ebBase + 40u) != 0u)
            {
                const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
                const PxgVec3 kLin = pxgArenaLdVec3(ebBase + 28u);
                const PxgVec3 kAng = pxgArenaLdVec3(ebBase + 44u);
                const PxgVec3 pStart = fsp.p + kLin * tStart;
                const PxgQuat qStart = avbdEmbedIntegrateQuatExact(fsp.q, kAng, tStart);
                const PxgVec3 pHat = fsp.p + kLin * tEnd;
                const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, kAng, tEnd);
                pxgArenaStQuat(s.bodiesCold + kinB * 112u + 0u, qStart);
                pxgArenaStVec3(s.bodiesCold + kinB * 112u + 16u, pStart);
                pxgArenaStVec3(s.bodiesPrimal + kinB * 64u + 0u, pHat);
                pxgArenaStQuat(s.bodiesPrimal + kinB * 64u + 16u, qHat);
                pxgArenaStVec3(s.livePoses + kinB * 32u + 0u, pStart);
                pxgArenaStQuat(s.livePoses + kinB * 32u + 16u, qStart);
            }
        }
    }
    else
    {
        if (idx < numActive)
        {
            const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const uint txBase = core.solverBodyTxIDataPool + b * 64u;

            const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
            const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
            const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);
            const float4 dLin = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 dAngState = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            const PxgVec3 vPgs = pxgVec3(initLin.x + dLin.x, initLin.y + dLin.y, initLin.z + dLin.z);
            const PxgVec3 wPgs = pxgVec3(initAng.x, initAng.y, initAng.z) +
                pxgMat33Transform(sqrtInvI, pxgVec3(dAngState.x, dAngState.y, dAngState.z));

            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 pHat = fsp.p + vPgs * h;
            const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, wPgs, h);
            const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
            const float invMass = pxgArenaF(bcBase + 40u);
            const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, fsp.q);

            AvbdBodyPrimalWgsl bp;
            bp.target = pHat;
            bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
            bp.rotationTarget = qHat;
            bp.i00 = worldI.column0.x * invH2;
            bp.i11 = worldI.column1.y * invH2;
            bp.i22 = worldI.column2.z * invH2;
            bp.lockFlags = pxgArenaU(bcBase + 72u);
            bp.i01 = worldI.column0.y * invH2;
            bp.i02 = worldI.column0.z * invH2;
            bp.i12 = worldI.column1.z * invH2;
            avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);

            pxgArenaStVec3(s.livePoses + b * 32u + 0u, pHat);
            pxgArenaStQuat(s.livePoses + b * 32u + 16u, qHat);
        }
        if (iterIdx == 0u)
        {
            const uint kinB = 1u + idx;
            if (kinB < bodyOffset)
            {
                const uint ebBase = p.embedBodies + kinB * 128u;
                if (pxgArenaU(ebBase + 40u) != 0u)
                {
                    const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
                    const PxgVec3 kLin = pxgArenaLdVec3(ebBase + 28u);
                    const PxgVec3 kAng = pxgArenaLdVec3(ebBase + 44u);
                    const PxgVec3 pHat = fsp.p + kLin * totalDt;
                    const PxgQuat qHat = avbdEmbedIntegrateQuatExact(fsp.q, kAng, totalDt);
                    pxgArenaStVec3(s.livePoses + kinB * 32u + 0u, pHat);
                    pxgArenaStQuat(s.livePoses + kinB * 32u + 16u, qHat);
                    pxgArenaStVec3(s.bodiesPrimal + kinB * 64u + 0u, pHat);
                    pxgArenaStQuat(s.bodiesPrimal + kinB * 64u + 16u, qHat);
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepBeginJointsLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint iterIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    if (iterIdx > 0u)
    {
        const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
        if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
        {
            const uint jrBase = p.genRows + jid * 1240u;
            const uint nRows = pxgArenaU(jrBase + 1180u);
            if (isTGS != 0u)
            {
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) == 0u)
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                }
            }
            else
            {
                const uint exBase = p.embedExtra + jid * 632u;
                for (uint r = 0u; r < nRows; ++r)
                {
                    if ((pxgArenaLdU8(jrBase + 1216u + r) & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        pxgArenaSetF(exBase + 192u + r * 4u, pxgArenaF(exBase + 144u + r * 4u));
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                    }
                    else
                    {
                        pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
                        const float lo = pxgArenaF(exBase + 0u + r * 4u);
                        const float hi = pxgArenaF(exBase + 48u + r * 4u);
                        const float acc = pxgArenaF(exBase + 96u + r * 4u);
                        pxgArenaSetF(jrBase + 768u + r * 4u, (lo <= -PXG_MAX_F32 * 0.5f) ? lo : (lo - acc));
                        pxgArenaSetF(jrBase + 816u + r * 4u, (hi >= PXG_MAX_F32 * 0.5f) ? hi : (hi - acc));
                    }
                }
            }
        }
    }
    avbdEmbedRefreshJointWgsl<false>(p, s, jid, isTGS != 0u, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepTgsSetTargetLaunch(
    uint sharedDesc,
    uint pPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (numActive == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const uint idx = gid.x * 128u + gtid.x;
    if (idx < numActive)
    {
        const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
        pxgArenaStVec3(s.livePoses + b * 32u + 0u, pxgArenaLdVec3(s.bodiesPrimal + b * 64u + 0u));
        pxgArenaStQuat(s.livePoses + b * 32u + 16u, pxgArenaLdQuat(s.bodiesPrimal + b * 64u + 16u));
    }
    const uint kinB = 1u + idx;
    if (kinB < s.bodyOffset && pxgArenaU(p.embedBodies + kinB * 128u + 40u) != 0u)
    {
        pxgArenaStVec3(s.livePoses + kinB * 32u + 0u, pxgArenaLdVec3(s.bodiesPrimal + kinB * 64u + 0u));
        pxgArenaStQuat(s.livePoses + kinB * 32u + 16u, pxgArenaLdQuat(s.bodiesPrimal + kinB * 64u + 16u));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuEmbedPrimalColorLaunch(
    uint sharedDesc,
    uint pPtr,
    uint colorIdx,
    uint isTGS,
    uint isStep,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgWgUniform(pxgArenaU(p.state + 40u)) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    if (!pxgWgUniformB(h > 0.0f))
        return;
    if (isStep != 0u && sweep >= 1u && pxgWgUniform(pxgArenaU(p.state + 68u) & (1u << (sweep - 1u))) == 0u)
        return;
    if (colorIdx >= pxgWgUniform(pxgArenaU(p.state + 44u)))
        return;

    const uint tid = gtid.x;
    if (tid == 0u)
        gAvbdEmbedExceeded.store(0u);
    pxgStorageGroupBarrier();

    const uint cBegin = pxgArenaU(p.genColorOffsets + colorIdx * 4u);
    const uint cEnd = pxgArenaU(p.genColorOffsets + (colorIdx + 1u) * 4u);
    const uint k = cBegin + gid.x * 64u + tid;
    if (k < cEnd)
    {
        const uint bodyId = pxgArenaU(p.genColorBodies + k * 4u);
        const float stepTol = (isStep != 0u && sweep >= 1u) ? (1.0e-4f * max(s.lengthScale, 1.0e-3f)) : 0.0f;
        if (isStep != 0u)
            avbdEmbedSolveBodyPrimalWgsl<true>(p, s, bodyId, invH * invH, stepTol);
        else
            avbdEmbedSolveBodyPrimalWgsl<false>(p, s, bodyId, invH * invH, 0.0f);
    }
    pxgStorageGroupBarrier();
    if (tid == 0u && isStep != 0u && sweep >= 1u && gAvbdEmbedExceeded.load() != 0u)
        pxgArenaSetU(p.state + 68u, pxgArenaU(p.state + 68u) | (1u << sweep));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedPrimalTailLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint isStep,
    uint sweep,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgWgUniform(pxgArenaU(p.state + 40u)) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    if (!pxgWgUniformB(h > 0.0f))
        return;
    if (isStep != 0u && sweep >= 1u && pxgWgUniform(pxgArenaU(p.state + 68u) & (1u << (sweep - 1u))) == 0u)
        return;

    const uint tid = gtid.x;
    if (tid == 0u)
        gAvbdEmbedExceeded.store(0u);
    pxgStorageGroupBarrier();

    const float invH2 = invH * invH;
    const float stepTol = (isStep != 0u && sweep >= 1u) ? (1.0e-4f * max(s.lengthScale, 1.0e-3f)) : 0.0f;
    const uint numColors = pxgWgUniform(pxgArenaU(p.state + 44u));
    const uint overflowCount = pxgWgUniform(pxgArenaU(p.state + 48u));
    for (uint c = 0u; c < numColors; ++c)
    {
        const uint cBegin = pxgWgUniform(pxgArenaU(p.genColorOffsets + c * 4u));
        const uint cEnd = pxgWgUniform(pxgArenaU(p.genColorOffsets + (c + 1u) * 4u));
        if (c < AVBD_EMBED_MULTIWG_HEAD_CAP && (cEnd - cBegin) > AVBD_EMBED_MULTIWG_TAIL_THRESH)
            continue;
        for (uint k = cBegin + tid; k < cEnd; k += 128u)
        {
            const uint bodyId = pxgArenaU(p.genColorBodies + k * 4u);
            if (isStep != 0u)
                avbdEmbedSolveBodyPrimalWgsl<true>(p, s, bodyId, invH2, stepTol);
            else
                avbdEmbedSolveBodyPrimalWgsl<false>(p, s, bodyId, invH2, 0.0f);
        }
        pxgStorageGroupBarrier();
    }
    if (overflowCount > 0u)
    {
        if (tid == 0u)
        {
            for (uint k = 0u; k < overflowCount; ++k)
            {
                const uint bodyId = pxgArenaU(p.genOverflowBodies + k * 4u);
                if (isStep != 0u)
                    avbdEmbedSolveBodyPrimalWgsl<true>(p, s, bodyId, invH2, stepTol);
                else
                    avbdEmbedSolveBodyPrimalWgsl<false>(p, s, bodyId, invH2, 0.0f);
            }
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u && isStep != 0u && sweep >= 1u && gAvbdEmbedExceeded.load() != 0u)
        pxgArenaSetU(p.state + 68u, pxgArenaU(p.state + 68u) | (1u << sweep));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepRefreshJointsLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    if (!(h > 0.0f))
        return;
    if (sweep >= 1u && (pxgArenaU(p.state + 68u) & (1u << (sweep - 1u))) == 0u)
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;
    avbdEmbedRefreshJointWgsl<false>(p, s, jid, false, h, totalDt, isTGS == 0u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepDualConvLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint sweep,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgWgUniform(pxgArenaU(p.state + 40u)) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float totalDt = s.dt;
    const float h = (isTGS != 0u) ? s.stepDt : totalDt;
    if (!pxgWgUniformB(h > 0.0f))
        return;
    if (sweep >= 1u && pxgWgUniform(pxgArenaU(p.state + 68u) & (1u << (sweep - 1u))) == 0u)
        return;

    const uint tid = gtid.x;
    if (tid == 0u)
        gAvbdEmbedExceeded.store(0u);
    pxgStorageGroupBarrier();

    const uint jid = gid.x * 128u + tid;
    if (jid < p.rigidJointCount)
    {
        avbdEmbedUpdateJointDualWgsl(p, s, jid, h, totalDt, isTGS == 0u);
        if (sweep >= 1u)
        {
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
            {
                const uint jrBase = p.genRows + jid * 1240u;
                const uint exBase = p.embedExtra + jid * 632u;
                const uint nRows = pxgArenaU(jrBase + 1180u);
                if (nRows > 0u)
                {
                    const float tol = 1.0e-4f * max(s.lengthScale, 1.0e-3f);
                    AvbdEmbedJointEvalCache jc;
                    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold,
                        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
                    bool exceeded = false;
                    for (uint r = 0u; r < nRows; ++r)
                    {
                        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u) continue;
                        const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
                        float err;
                        if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
                        {
                            const bool isUpper = (pxgArenaF(exBase + 0u + r * 4u) >= 0.0f && pxgArenaF(exBase + 48u + r * 4u) > 0.0f);
                            err = isUpper ? ((C > 0.0f) ? C : 0.0f) : ((C < 0.0f) ? -C : 0.0f);
                        }
                        else
                        {
                            err = abs(C);
                        }
                        if (err > tol) { exceeded = true; break; }
                    }
                    if (exceeded)
                        gAvbdEmbedExceeded.or(1u);
                }
            }
        }
    }
    pxgStorageGroupBarrier();
    if (tid == 0u && sweep >= 1u && gAvbdEmbedExceeded.load() != 0u)
        pxgArenaSetU(p.state + 68u, pxgArenaU(p.state + 68u) | (1u << sweep));
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedStepEndLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint iterIdx,
    uint posIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (numActive == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    if (!(h > 0.0f))
        return;

    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint bodyOffset = s.bodyOffset;
    const uint totalBodies = core.numSolverBodies;
    const uint outputOffset = core.accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (isTGS != 0u)
    {
        if (idx < numActive)
        {
            const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint lpBase = s.livePoses + b * 32u;
            const uint lockFlags = pxgArenaU(bcBase + 72u);
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            const PxgVec3 vNew = avbdMaskLockedLinear((lpP - pxgArenaLdVec3(bcBase + 16u)) * invH, lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(pxgArenaLdQuat(bcBase + 0u), lpQ) * invH, lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const PxgVec3 angMom = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), wNew);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(vNew.x, vNew.y, vNew.z, angMom.x));
                const uint v1Addr = primaryVelPool + (outputOffset + b + totalBodies) * 16u;
                float4 curVel1 = pxgArenaLdFloat4(v1Addr);
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                pxgArenaStFloat4(v1Addr, curVel1);
            }
        }
        if (idx < p.rigidJointCount)
        {
            const uint jid = idx;
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
            {
                const uint jrBase = p.genRows + jid * 1240u;
                const uint exBase = p.embedExtra + jid * 632u;
                const uint bcA = s.bodiesCold + w.solver0 * 112u;
                const uint bcB = s.bodiesCold + w.solver1 * 112u;
                const uint nRows = pxgArenaU(jrBase + 1180u);

                PxgVec3 subLin = pxgVec3Zero();
                PxgVec3 subAng = pxgVec3Zero();
                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                    if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                        (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                        continue;
                    float force = pxgArenaF(jrBase + 672u + r * 4u);
                    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        const float pen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                        const float C = avbdEmbedEvalRowCWgsl(jrBase, exBase, w, r, s.livePoses, s.bodiesCold);
                        force = clamp(pen * C, pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
                    }
                    const float imp = -force * h;
                    subLin = subLin + pxgArenaLdVec3(jrBase + 0u + r * 12u) * imp;
                    subAng = subAng + pxgArenaLdVec3(jrBase + 144u + r * 12u) * imp;
                }
                subAng = subAng - pxgCross(pxgArenaLdVec3(jrBase + 1168u), subLin);
                pxgArenaStVec3(exBase + 552u, pxgArenaLdVec3(exBase + 552u) + subLin);
                pxgArenaStVec3(exBase + 568u, pxgArenaLdVec3(exBase + 568u) + subAng);

                if (iterIdx == 0u)
                {
                    pxgArenaSetU(exBase + 564u, nRows);
                    for (uint r = 0u; r < nRows; ++r)
                        pxgArenaSetF(exBase + 240u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
                    pxgArenaSetU(exBase + 580u, 1u);
                }
            }
        }
    }
    else
    {
        if (idx < p.rigidJointCount)
        {
            const uint jid = idx;
            const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
            if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
            {
                const uint jrBase = p.genRows + jid * 1240u;
                const uint exBase = p.embedExtra + jid * 632u;
                const uint bcA = s.bodiesCold + w.solver0 * 112u;
                const uint bcB = s.bodiesCold + w.solver1 * 112u;
                const uint nRows = pxgArenaU(jrBase + 1180u);

                for (uint r = 0u; r < nRows; ++r)
                {
                    const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                    if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u) continue;
                    const float origMin = pxgArenaF(exBase + 0u + r * 4u);
                    const float origMax = pxgArenaF(exBase + 48u + r * 4u);
                    if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                    {
                        const float pen = avbdEmbedDrivePenaltyWgsl(jrBase, w, r, bcA, bcB);
                        const float C = avbdEmbedEvalRowCWgsl(jrBase, exBase, w, r, s.livePoses, s.bodiesCold);
                        pxgArenaSetF(exBase + 144u + r * 4u, clamp(pen * C, origMin, origMax));
                    }
                    else
                    {
                        const float lam = pxgArenaF(jrBase + 672u + r * 4u);
                        const float nextAccum = (iterIdx == 0u) ? lam : (pxgArenaF(exBase + 96u + r * 4u) + lam);
                        pxgArenaSetF(exBase + 96u + r * 4u, clamp(nextAccum, origMin, origMax));
                    }
                }

                if (iterIdx + 1u == posIters)
                {
                    PxgVec3 lin = pxgVec3Zero();
                    PxgVec3 ang = pxgVec3Zero();
                    for (uint r = 0u; r < nRows; ++r)
                    {
                        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
                        if ((rf & (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE)) !=
                            (AVBD_GEN_ROW_ACTIVE | AVBD_GEN_ROW_OUTPUT_FORCE))
                            continue;
                        const float force = ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
                            ? pxgArenaF(exBase + 144u + r * 4u)
                            : pxgArenaF(exBase + 96u + r * 4u);
                        const float imp = -force * h;
                        lin = lin + pxgArenaLdVec3(jrBase + 0u + r * 12u) * imp;
                        ang = ang + pxgArenaLdVec3(jrBase + 144u + r * 12u) * imp;
                    }
                    ang = ang - pxgCross(pxgArenaLdVec3(jrBase + 1168u), lin);
                    pxgArenaStVec3(exBase + 552u, lin);
                    pxgArenaStVec3(exBase + 568u, ang);
                    pxgArenaSetU(exBase + 564u, nRows);
                    for (uint r = 0u; r < nRows; ++r)
                        pxgArenaSetF(exBase + 240u + r * 4u, pxgArenaF(exBase + 96u + r * 4u));
                    pxgArenaSetU(exBase + 580u, 1u);
                }
            }
        }
        if (idx < numActive)
        {
            const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
            const uint ebBase = p.embedBodies + b * 128u;
            const uint bcBase = s.bodiesCold + b * 112u;
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const uint lpBase = s.livePoses + b * 32u;
            const uint lockFlags = pxgArenaU(bcBase + 72u);
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            const PxgVec3 vNew = avbdMaskLockedLinear((lpP - fsp.p) * invH, lockFlags);
            const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(fsp.q, lpQ) * invH, lockFlags);
            if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
            {
                const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
                const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
                const PxgVec3 dLin = pxgVec3(vNew.x - initLin.x, vNew.y - initLin.y, vNew.z - initLin.z);
                const PxgVec3 dAng = pxgVec3(wNew.x - initAng.x, wNew.y - initAng.y, wNew.z - initAng.z);
                const PxgVec3 dAngState = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), dAng);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(dLin.x, dLin.y, dLin.z, 0.0f));
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u, float4(dAngState.x, dAngState.y, dAngState.z, 0.0f));
            }
            if (iterIdx + 1u == posIters)
            {
                pxgArenaStVec3(ebBase + 96u, lpP);
                pxgArenaStQuat(ebBase + 112u, lpQ);
            }
        }
        if (iterIdx + 1u == posIters)
        {
            const uint kinB = 1u + idx;
            if (kinB < bodyOffset)
            {
                const uint ebBase = p.embedBodies + kinB * 128u;
                const uint lpBase = s.livePoses + kinB * 32u;
                pxgArenaStVec3(ebBase + 96u, pxgArenaLdVec3(lpBase + 0u));
                pxgArenaStQuat(ebBase + 112u, pxgArenaLdQuat(lpBase + 16u));
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelBeginBodiesLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (numActive == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    const float invH2 = invH * invH;
    if (!(h > 0.0f))
        return;

    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint bodyOffset = s.bodyOffset;
    const uint totalBodies = core.numSolverBodies;
    const uint outputOffset = core.accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (idx < numActive)
    {
        const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
        const uint ebBase = p.embedBodies + b * 128u;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint txBase = core.solverBodyTxIDataPool + b * 64u;
        const PxgMat33 sqrtInvI = pxgArenaLdMat33(txBase + 28u);

        PxgVec3 pStart, vCur, wCur;
        PxgQuat qStart;
        if (isTGS != 0u)
        {
            const PxgTransform fsp = pxgArenaLdTransform(ebBase + 0u);
            const PxgTransform dB2W = pxgArenaLdTransform(txBase + 0u);
            pStart = fsp.p + dB2W.p;
            qStart = avbdQuatNormalized(dB2W.q * fsp.q);
            const float4 curVel0 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 curVel1 = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            vCur = pxgVec3(curVel0.x, curVel0.y, curVel0.z);
            wCur = pxgMat33Transform(sqrtInvI, pxgVec3(curVel0.w, curVel1.x, curVel1.y));
        }
        else
        {
            pStart = pxgArenaLdVec3(ebBase + 96u);
            qStart = pxgArenaLdQuat(ebBase + 112u);
            const uint sdBase = core.solverBodyDataPool + b * 96u;
            const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
            const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
            const float4 dLin = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b) * 16u);
            const float4 dAngState = pxgArenaLdFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u);
            vCur = pxgVec3(initLin.x + dLin.x, initLin.y + dLin.y, initLin.z + dLin.z);
            wCur = pxgVec3(initAng.x, initAng.y, initAng.z) +
                pxgMat33Transform(sqrtInvI, pxgVec3(dAngState.x, dAngState.y, dAngState.z));
        }

        pxgArenaStQuat(bcBase + 0u, qStart);
        pxgArenaStVec3(bcBase + 16u, pStart);

        const PxgVec3 pHat = pStart + vCur * h;
        const PxgQuat qHat = avbdEmbedIntegrateQuatExact(qStart, wCur, h);
        pxgArenaStVec3(s.livePoses + b * 32u + 0u, pHat);
        pxgArenaStQuat(s.livePoses + b * 32u + 16u, qHat);
        const PxgVec3 invInertia = pxgArenaLdVec3(bcBase + 60u);
        const float invMass = pxgArenaF(bcBase + 40u);
        const PxgMat33 worldI = avbdEmbedComputeWorldInertia(invInertia, qStart);

        AvbdBodyPrimalWgsl bp;
        bp.target = pHat;
        bp.massInvH2 = (invMass > 0.0f) ? (invH2 / invMass) : 0.0f;
        bp.rotationTarget = qHat;
        bp.i00 = worldI.column0.x * invH2;
        bp.i11 = worldI.column1.y * invH2;
        bp.i22 = worldI.column2.z * invH2;
        bp.lockFlags = pxgArenaU(bcBase + 72u);
        bp.i01 = worldI.column0.y * invH2;
        bp.i02 = worldI.column0.z * invH2;
        bp.i12 = worldI.column1.z * invH2;
        avbdStBodyPrimalWgsl(s.bodiesPrimal + b * 64u, bp);
    }

    const uint kinB = 1u + idx;
    if (kinB < bodyOffset)
    {
        const uint ebBase = p.embedBodies + kinB * 128u;
        if (pxgArenaU(ebBase + 40u) != 0u)
        {
            const uint lpBase = s.livePoses + kinB * 32u;
            const PxgVec3 pStart = (isTGS != 0u) ? pxgArenaLdVec3(lpBase + 0u) : pxgArenaLdVec3(ebBase + 96u);
            const PxgQuat qStart = (isTGS != 0u) ? pxgArenaLdQuat(lpBase + 16u) : pxgArenaLdQuat(ebBase + 112u);
            pxgArenaStQuat(s.bodiesCold + kinB * 112u + 0u, qStart);
            pxgArenaStVec3(s.bodiesCold + kinB * 112u + 16u, pStart);
            pxgArenaStVec3(lpBase + 0u, pStart + pxgArenaLdVec3(ebBase + 28u) * h);
            pxgArenaStQuat(lpBase + 16u, avbdEmbedIntegrateQuatExact(qStart, pxgArenaLdVec3(ebBase + 44u), h));
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelPrepJointsLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    const uint jrBase = p.genRows + jid * 1240u;
    const uint exBase = p.embedExtra + jid * 632u;
    pxgArenaSetU(exBase + 588u, pxgArenaU(exBase + 584u));
    pxgArenaSetU(exBase + 592u, pxgArenaU(jrBase + 1196u));
    pxgArenaSetU(exBase + 584u, 0u);

    const uint bcA = s.bodiesCold + w.solver0 * 112u;
    const uint bcB = s.bodiesCold + w.solver1 * 112u;
    pxgArenaStVec3(jrBase + 1104u, ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgVec3Zero() : pxgArenaLdVec3(bcA + 16u));
    pxgArenaStQuat(jrBase + 1136u, ((w.flags & AVBD_WORK_STATIC_A) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : pxgArenaLdQuat(bcA + 0u));
    pxgArenaStVec3(jrBase + 1120u, ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgVec3Zero() : pxgArenaLdVec3(bcB + 16u));
    pxgArenaStQuat(jrBase + 1152u, ((w.flags & AVBD_WORK_STATIC_B) != 0u) ? pxgQuat(0.0f, 0.0f, 0.0f, 1.0f) : pxgArenaLdQuat(bcB + 0u));

    const uint nRows = pxgArenaU(jrBase + 1180u);
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
        pxgArenaSetF(exBase + 336u + r * 4u, pxgArenaF(jrBase + 576u + r * 4u));
        pxgArenaSetF(exBase + 384u + r * 4u, pxgArenaF(jrBase + 672u + r * 4u));
        pxgArenaSetF(exBase + 432u + r * 4u, pxgArenaF(jrBase + 720u + r * 4u));
        pxgArenaSetF(exBase + 480u + r * 4u, pxgArenaF(jrBase + 864u + r * 4u));
        avbdEmbedStU8Owned(exBase + 528u + r, rf);
        pxgArenaSetF(exBase + 192u + r * 4u, 0.0f);

        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u) continue;
        if ((rf & AVBD_GEN_ROW_DRIVE) != 0u)
        {
            pxgArenaSetF(jrBase + 864u + r * 4u, 0.0f);
            if (!(pxgArenaF(jrBase + 912u + r * 4u) > 0.0f))
                avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_ACTIVE);
        }
        else if ((rf & AVBD_GEN_ROW_UNILATERAL) != 0u)
        {
            const float activeLoad = (isTGS != 0u) ? pxgArenaF(jrBase + 672u + r * 4u) : pxgArenaF(exBase + 96u + r * 4u);
            if (abs(activeLoad) <= 1.0e-6f)
                avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_ACTIVE);
            pxgArenaSetF(jrBase + 576u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 720u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 768u + r * 4u, pxgArenaF(exBase + 0u + r * 4u));
            pxgArenaSetF(jrBase + 816u + r * 4u, pxgArenaF(exBase + 48u + r * 4u));
        }
        else
        {
            avbdEmbedStU8Owned(jrBase + 1216u + r, rf & ~AVBD_GEN_ROW_POINT_LOCK);
            pxgArenaSetF(jrBase + 576u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 672u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 720u + r * 4u, 0.0f);
            pxgArenaSetF(jrBase + 768u + r * 4u, pxgArenaF(exBase + 0u + r * 4u));
            pxgArenaSetF(jrBase + 816u + r * 4u, pxgArenaF(exBase + 48u + r * 4u));
        }
    }
    avbdEmbedFinalizeJointCacheWgsl(jrBase, w, s.bodiesCold);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelDualLaunch(
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    if (pxgArenaU(p.state + 40u) == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    if (!(h > 0.0f))
        return;
    const uint jid = gid.x * 128u + gtid.x;
    if (jid >= p.rigidJointCount)
        return;

    const AvbdWorkMetaWgsl w = avbdLdWorkMetaWgsl(p.work + jid * 328u);
    if ((w.flags & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) != 0u)
        return;
    const uint jrBase = p.genRows + jid * 1240u;
    const uint exBase = p.embedExtra + jid * 632u;
    const uint nRows = pxgArenaU(jrBase + 1180u);
    if (nRows == 0u)
        return;
    const float invH2 = invH * invH;
    AvbdEmbedJointEvalCache jc;
    avbdEmbedBuildJointEvalCacheWgsl(jrBase, w, s.livePoses, s.bodiesCold,
        AVBD_EMBED_MAX_U32, false, avbdTransformIdentity(), false, false, jc);
    const float ptMin = pxgArenaF(jrBase + 1116u);
    const float ptMax = pxgArenaF(jrBase + 1132u);
    for (uint r = 0u; r < nRows; ++r)
    {
        const uint rf = pxgArenaLdU8(jrBase + 1216u + r);
        if ((rf & AVBD_GEN_ROW_ACTIVE) == 0u || (rf & AVBD_GEN_ROW_DRIVE) != 0u) continue;
        float dualStep = pxgArenaF(jrBase + 720u + r * 4u);
        avbdEmbedHardJointPenaltyCached(false, dualStep, pxgArenaF(jrBase + 1056u + r * 4u),
            ptMin, ptMax, invH2, dualStep);
        const float C = avbdEmbedEvalRowCCachedWgsl(jrBase, exBase, w, r, jc);
        const float next = clamp(pxgArenaF(jrBase + 672u + r * 4u) + dualStep * C,
            pxgArenaF(jrBase + 768u + r * 4u), pxgArenaF(jrBase + 816u + r * 4u));
        pxgArenaSetF(jrBase + 672u + r * 4u, next);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuEmbedVelEndLaunch(
    uint solverCoreDesc,
    uint primaryVelPool,
    uint sharedDesc,
    uint pPtr,
    uint isTGS,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdProgramWgsl p = avbdLdProgramWgsl(pPtr);
    const uint numActive = pxgArenaU(p.state + 40u);
    if (numActive == 0u)
        return;
    const AvbdSharedDescWgsl s = avbdLdSharedDescWgsl(sharedDesc);
    const float h = (isTGS != 0u) ? s.stepDt : s.dt;
    const float invH = (isTGS != 0u) ? s.stepInvDtF32 : s.invDtF32;
    if (!(h > 0.0f))
        return;

    const PxgSolverCoreDescWgsl core = pxgArenaLdSolverCoreDescWgsl(solverCoreDesc);
    const uint bodyOffset = s.bodyOffset;
    const uint totalBodies = core.numSolverBodies;
    const uint outputOffset = core.accumulatedBodyDeltaVOffset;
    const uint idx = gid.x * 128u + gtid.x;

    if (idx < numActive)
    {
        const uint b = pxgArenaU(p.genActiveBodies + idx * 4u);
        const uint ebBase = p.embedBodies + b * 128u;
        const uint bcBase = s.bodiesCold + b * 112u;
        const uint lpBase = s.livePoses + b * 32u;
        const uint lockFlags = pxgArenaU(bcBase + 72u);
        const PxgVec3 startP = pxgArenaLdVec3(bcBase + 16u);
        const PxgQuat startQ = pxgArenaLdQuat(bcBase + 0u);
        const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
        const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
        const PxgVec3 vNew = avbdMaskLockedLinear((lpP - startP) * invH, lockFlags);
        const PxgVec3 wNew = avbdMaskLockedAngular(avbdEmbedAcceptedRotDisp(startQ, lpQ) * invH, lockFlags);
        if (avbdIsFiniteV3(vNew) && avbdIsFiniteV3(wNew))
        {
            if (isTGS != 0u)
            {
                const PxgVec3 angMom = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), wNew);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(vNew.x, vNew.y, vNew.z, angMom.x));
                const uint v1Addr = primaryVelPool + (outputOffset + b + totalBodies) * 16u;
                float4 curVel1 = pxgArenaLdFloat4(v1Addr);
                curVel1.x = angMom.y;
                curVel1.y = angMom.z;
                pxgArenaStFloat4(v1Addr, curVel1);
            }
            else
            {
                const uint sdBase = core.solverBodyDataPool + b * 96u;
                const float4 initAng = pxgArenaLdFloat4(sdBase + 0u);
                const float4 initLin = pxgArenaLdFloat4(sdBase + 16u);
                const PxgVec3 dLin = pxgVec3(vNew.x - initLin.x, vNew.y - initLin.y, vNew.z - initLin.z);
                const PxgVec3 dAng = pxgVec3(wNew.x - initAng.x, wNew.y - initAng.y, wNew.z - initAng.z);
                const PxgVec3 dAngState = pxgMat33Transform(pxgArenaLdMat33(ebBase + 60u), dAng);
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b) * 16u, float4(dLin.x, dLin.y, dLin.z, 0.0f));
                pxgArenaStFloat4(primaryVelPool + (outputOffset + b + totalBodies) * 16u, float4(dAngState.x, dAngState.y, dAngState.z, 0.0f));
            }
        }
        pxgArenaStVec3(lpBase + 0u, startP);
        pxgArenaStQuat(lpBase + 16u, startQ);
    }

    const uint kinB = 1u + idx;
    if (kinB < bodyOffset && pxgArenaU(p.embedBodies + kinB * 128u + 40u) != 0u)
    {
        const uint bcBase = s.bodiesCold + kinB * 112u;
        const uint lpBase = s.livePoses + kinB * 32u;
        pxgArenaStVec3(lpBase + 0u, pxgArenaLdVec3(bcBase + 16u));
        pxgArenaStQuat(lpBase + 16u, pxgArenaLdQuat(bcBase + 0u));
    }

    if (idx < p.rigidJointCount)
    {
        const uint jid = idx;
        const uint flg = pxgArenaU(p.work + jid * 328u + 20u);
        if ((flg & (AVBD_WORK_DISABLED | AVBD_WORK_HYBRID_SKIP)) == 0u)
        {
            const uint jrBase = p.genRows + jid * 1240u;
            const uint exBase = p.embedExtra + jid * 632u;
            pxgArenaSetU(exBase + 584u, pxgArenaU(exBase + 588u));
            pxgArenaSetU(jrBase + 1196u, pxgArenaU(exBase + 592u));
            const uint nRows = pxgArenaU(jrBase + 1180u);
            for (uint r = 0u; r < nRows; ++r)
            {
                pxgArenaSetF(jrBase + 576u + r * 4u, pxgArenaF(exBase + 336u + r * 4u));
                pxgArenaSetF(jrBase + 672u + r * 4u, pxgArenaF(exBase + 384u + r * 4u));
                pxgArenaSetF(jrBase + 720u + r * 4u, pxgArenaF(exBase + 432u + r * 4u));
                pxgArenaSetF(jrBase + 864u + r * 4u, pxgArenaF(exBase + 480u + r * 4u));
                avbdEmbedStU8Owned(jrBase + 1216u + r, pxgArenaLdU8(exBase + 528u + r));
            }
        }
    }
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_EMBEDDED_SLANG_H
