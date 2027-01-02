// Copyright (c) 2026 NVIDIA Corporation. All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Slang port of CUDA/avbdSoftRigid.cuh + CUDA/avbdVolumeRows.cuh + DyAvbdNodalVolume.h.
// Scene-wide batched vertex-colored 3x3 Neo-Hookean + Kelvin-Voigt softbody solver,
// variational 6-DOF / 12-DOF macro-balance, and unified soft-rigid / FEM-FEM coupling
// CSR & dual updates.
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL) with zero
// hardware FP64 and strictly uniform barriers.

#ifndef PXG_SOLVER_AVBD_VOLUME_SLANG_H
#define PXG_SOLVER_AVBD_VOLUME_SLANG_H

static const uint AVBD_VOL_MAX_TET_ID = 0xFFFFFu;
static const float AVBD_VOL_EPS_F32 = 1.192092896e-7f;

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

float avbdVolCombineFriction(float a, float b, uint mode)
{
    if (mode == 1u) return min(a, b);
    if (mode == 2u) return a * b;
    if (mode == 3u) return max(a, b);
    return 0.5f * (a + b);
}

bool avbdVolIsNormalized(PxgVec3 v)
{
    const float m2 = pxgMagnitudeSquared(v);
    return avbdIsFiniteF(m2) && abs(m2 - 1.0f) < 1.0e-2f;
}

bool avbdVolVec3Eq(PxgVec3 a, PxgVec3 b)
{
    return (a.x == b.x) && (a.y == b.y) && (a.z == b.z);
}

float avbdVolLowerBound(float startJ)
{
    return min(0.05f, startJ);
}

PxgMat33 avbdVolMat33Add(PxgMat33 a, PxgMat33 b)
{
    return pxgMat33(a.column0 + b.column0, a.column1 + b.column1, a.column2 + b.column2);
}

PxgMat33 avbdVolMat33Sub(PxgMat33 a, PxgMat33 b)
{
    return pxgMat33(a.column0 - b.column0, a.column1 - b.column1, a.column2 - b.column2);
}

PxgMat33 avbdVolMat33Scale(PxgMat33 a, float s)
{
    return pxgMat33(a.column0 * s, a.column1 * s, a.column2 * s);
}

PxgMat33 avbdVolMat33Diag(float s)
{
    return pxgMat33(pxgVec3(s, 0.0f, 0.0f), pxgVec3(0.0f, s, 0.0f), pxgVec3(0.0f, 0.0f, s));
}

PxgMat33 avbdVolOuter(PxgVec3 a, PxgVec3 b)
{
    return pxgMat33(a * b.x, a * b.y, a * b.z);
}

PxgMat33 avbdVolGradient(
    PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3)
{
    const PxgVec3 a = x1 - x0;
    const PxgVec3 b = x2 - x0;
    const PxgVec3 c = x3 - x0;
    return pxgMat33(
        a * shape1.x + b * shape2.x + c * shape3.x,
        a * shape1.y + b * shape2.y + c * shape3.y,
        a * shape1.z + b * shape2.z + c * shape3.z);
}

PxgMat33 avbdVolCofactor(PxgMat33 F)
{
    return pxgMat33(
        pxgCross(F.column1, F.column2),
        pxgCross(F.column2, F.column0),
        pxgCross(F.column0, F.column1));
}

float avbdVolDet(
    PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3)
{
    const PxgMat33 F = avbdVolGradient(shape1, shape2, shape3, x0, x1, x2, x3);
    return pxgDot(F.column0, pxgCross(F.column1, F.column2));
}

bool avbdVolPath(
    PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3,
    PxgVec3 s0, PxgVec3 s1, PxgVec3 s2, PxgVec3 s3,
    PxgVec3 e0, PxgVec3 e1, PxgVec3 e2, PxgVec3 e3)
{
    const float inverseDet = pxgDot(shape1, pxgCross(shape2, shape3));
    const PxgVec3 ed00 = s1 - s0, ed01 = s2 - s0, ed02 = s3 - s0;
    const PxgVec3 ed10 = e1 - e0, ed11 = e2 - e0, ed12 = e3 - e0;
    const float p0 = max(abs(ed00.x) + abs(ed00.y) + abs(ed00.z), abs(ed10.x) + abs(ed10.y) + abs(ed10.z));
    const float p1 = max(abs(ed01.x) + abs(ed01.y) + abs(ed01.z), abs(ed11.x) + abs(ed11.y) + abs(ed11.z));
    const float p2 = max(abs(ed02.x) + abs(ed02.y) + abs(ed02.z), abs(ed12.x) + abs(ed12.y) + abs(ed12.z));
    const float product = p0 * p1 * p2;

    const PxgVec3 c00 = pxgCross(ed01, ed02);
    const PxgVec3 c01 = pxgCross(ed01, ed12);
    const PxgVec3 c10 = pxgCross(ed11, ed02);
    const PxgVec3 c11 = pxgCross(ed11, ed12);
    const PxgVec3 cMid = c01 + c10;
    const float invDetThird = inverseDet * (1.0f / 3.0f);

    const float coeff[4] = {
        pxgDot(ed00, c00) * inverseDet,
        (pxgDot(ed10, c00) + pxgDot(ed00, cMid)) * invDetThird,
        (pxgDot(ed00, c11) + pxgDot(ed10, cMid)) * invDetThird,
        pxgDot(ed10, c11) * inverseDet
    };
    const float roundoff = 64.0f * AVBD_VOL_EPS_F32 * product * abs(inverseDet);
    const float minimum = avbdVolLowerBound(coeff[0]);
    for (uint i = 0u; i < 4u; ++i)
    {
        if (!avbdIsFiniteF(coeff[i]) || !(coeff[i] > roundoff) || coeff[i] < minimum - roundoff)
            return false;
    }
    return true;
}

// Exact port of Dy::avbdSampleNodalVolume<float> (Stable Neo-Hookean + optional Kelvin-Voigt).
bool avbdVolSample(
    PxgVec3 shape0, PxgVec3 shape1, PxgVec3 shape2, PxgVec3 shape3, float volume,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3,
    float mu, float lambda, uint corner,
    bool hasStartMetric, PxgMat33 startMetric, float viscosity,
    out PxgVec3 outGrad, out PxgMat33 outMetric,
    out float outWorkGeom, out PxgVec3 outWorkCubic, out float outWorkQuartic)
{
    outGrad = pxgVec3Zero();
    outMetric = avbdVolMat33Diag(0.0f);
    outWorkGeom = 0.0f;
    outWorkCubic = pxgVec3Zero();
    outWorkQuartic = 0.0f;

    if (!(volume > 0.0f && mu > 0.0f && (lambda + (2.0f * mu) / 3.0f) > 0.0f))
        return false;
    if (!avbdIsFiniteV3(x0) || !avbdIsFiniteV3(x1) || !avbdIsFiniteV3(x2) || !avbdIsFiniteV3(x3))
        return false;

    const PxgMat33 F = avbdVolGradient(shape1, shape2, shape3, x0, x1, x2, x3);
    const PxgMat33 cof = avbdVolCofactor(F);
    const float J = pxgDot(F.column0, cof.column0);
    if (!(J > 0.0f) || !avbdIsFiniteF(J))
        return false;
    const float d = J - 1.0f;
    const float norm = pxgDot(F.column0, F.column0) + pxgDot(F.column1, F.column1) + pxgDot(F.column2, F.column2);
    const float bulk = lambda + mu;
    const float energy = volume * (0.5f * mu * (norm - 3.0f) - mu * d + 0.5f * bulk * d * d);

    const PxgVec3 s = (corner == 0u) ? shape0 : ((corner == 1u) ? shape1 : ((corner == 2u) ? shape2 : shape3));
    const PxgVec3 g = pxgMat33Transform(cof, s);
    outGrad = (pxgMat33Transform(F, s) * mu + g * (bulk * d - mu)) * volume;
    outMetric = avbdVolMat33Add(
        avbdVolMat33Diag(mu * pxgDot(s, s) * volume),
        avbdVolMat33Scale(avbdVolOuter(g, g), bulk * volume));

    float totalE = energy;
    if (hasStartMetric)
    {
        const PxgMat33 FtF = pxgMat33Multiply(pxgMat33Transpose(F), F);
        const PxgMat33 diff = avbdVolMat33Scale(avbdVolMat33Sub(FtF, startMetric), 0.5f);
        const float tr = diff.column0.x + diff.column1.y + diff.column2.z;
        const float scale = viscosity * volume;
        const PxgMat33 stress = avbdVolMat33Add(avbdVolMat33Scale(diff, 2.0f * mu), avbdVolMat33Diag(lambda * tr));
        totalE += scale * (mu * (pxgDot(diff.column0, diff.column0) + pxgDot(diff.column1, diff.column1) + pxgDot(diff.column2, diff.column2)) + 0.5f * lambda * tr * tr);

        const PxgVec3 fs = pxgMat33Transform(F, s);
        const float ss = pxgDot(s, s);
        const PxgVec3 stressS = pxgMat33Transform(stress, s);
        outGrad = outGrad + pxgMat33Transform(F, stressS) * scale;
        const PxgMat33 FFt = pxgMat33Multiply(F, pxgMat33Transpose(F));
        outMetric = avbdVolMat33Add(outMetric,
            avbdVolMat33Scale(
                avbdVolMat33Add(avbdVolMat33Scale(FFt, mu * ss), avbdVolMat33Scale(avbdVolOuter(fs, fs), mu + lambda)),
                scale));
        outWorkGeom = scale * pxgDot(s, stressS);
        outWorkCubic = fs * (scale * (mu + 0.5f * lambda) * ss);
        outWorkQuartic = scale * (mu * 0.25f + lambda * 0.125f) * ss * ss;
    }

    return avbdIsFiniteF(totalE) && avbdIsFiniteV3(outGrad) &&
        avbdIsFiniteV3(outMetric.column0) && avbdIsFiniteV3(outMetric.column1) && avbdIsFiniteV3(outMetric.column2);
}

// 3x3 Cholesky matching Dy::avbdFactorNodal3 / avbdSolveFactoredNodal3 / avbdSolveNodal3.
bool avbdVolFactorNodal3(PxgMat33 A, out float L[9])
{
    for (uint z = 0u; z < 9u; ++z) L[z] = 0.0f;
    const float a00 = A.column0.x;
    const float a10 = A.column0.y, a11 = A.column1.y;
    const float a20 = A.column0.z, a21 = A.column1.z, a22 = A.column2.z;
    if (!(a00 > 0.0f) || !avbdIsFiniteF(a00)) return false;
    const float l00 = sqrt(a00);
    const float l10 = a10 / l00;
    const float l20 = a20 / l00;
    const float d11 = a11 - l10 * l10;
    if (!(d11 > 0.0f) || !avbdIsFiniteF(d11)) return false;
    const float l11 = sqrt(d11);
    const float l21 = (a21 - l20 * l10) / l11;
    const float d22 = a22 - l20 * l20 - l21 * l21;
    if (!(d22 > 0.0f) || !avbdIsFiniteF(d22)) return false;
    const float l22 = sqrt(d22);
    L[0] = l00;
    L[3] = l10; L[4] = l11;
    L[6] = l20; L[7] = l21; L[8] = l22;
    return true;
}

bool avbdVolSolveFactoredNodal3(float L[9], PxgVec3 g, out PxgVec3 step)
{
    const float y0 = (-g.x) / L[0];
    const float y1 = (-g.y - L[3] * y0) / L[4];
    const float y2 = (-g.z - L[6] * y0 - L[7] * y1) / L[8];
    const float x2 = y2 / L[8];
    const float x1 = (y1 - L[7] * x2) / L[4];
    const float x0 = (y0 - L[3] * x1 - L[6] * x2) / L[0];
    step = pxgVec3(x0, x1, x2);
    return avbdIsFiniteV3(step);
}

bool avbdVolSolveNodal3(PxgMat33 A, PxgVec3 g, out PxgVec3 step)
{
    float L[9];
    if (!avbdVolFactorNodal3(A, L))
    {
        step = pxgVec3Zero();
        return false;
    }
    return avbdVolSolveFactoredNodal3(L, g, step);
}

struct AvbdVolOpenPointSupport
{
    PxgVec3 normal;
    float shiftedGap;
    float penalty;
};

AvbdVolOpenPointSupport avbdVolSupportZero()
{
    AvbdVolOpenPointSupport s;
    s.normal = pxgVec3Zero();
    s.shiftedGap = 0.0f;
    s.penalty = 0.0f;
    return s;
}

void avbdVolSupportInclude(
    inout AvbdVolOpenPointSupport s,
    PxgVec3 rowNormal, float rowGap, float rowRho, PxgVec3 rowDual,
    uint rowBody, uint rowArity, PxgVec3 delta, float slope)
{
    if (slope != 0.0f || rowBody != 0u || rowArity != 1u)
        return;
    const float gap = rowGap + pxgDot(delta, rowNormal) + pxgDot(rowDual, rowNormal) / rowRho;
    if (s.penalty == 0.0f || gap < s.shiftedGap)
    {
        s.normal = rowNormal;
        s.shiftedGap = gap;
        s.penalty = rowRho;
    }
}

bool avbdVolSupportSolve(AvbdVolOpenPointSupport s, PxgMat33 H, PxgVec3 g, out PxgVec3 dp)
{
    float L[9];
    dp = pxgVec3Zero();
    if (!avbdVolFactorNodal3(H, L) || !avbdVolSolveFactoredNodal3(L, g, dp))
        return false;
    const float gap = s.shiftedGap + pxgDot(s.normal, dp);
    if (s.penalty > 0.0f && gap < 0.0f)
    {
        PxgVec3 response;
        if (!avbdVolSolveFactoredNodal3(L, -s.normal, response))
            return false;
        dp = dp - response * (gap / (pxgDot(s.normal, response) + 1.0f / s.penalty));
    }
    return avbdIsFiniteV3(dp);
}

PxgQuat avbdVolMacroExpQuat(PxgVec3 dth)
{
    const float ang2 = pxgDot(dth, dth);
    if (!(ang2 > 1.0e-18f))
        return pxgQuat(0.0f, 0.0f, 0.0f, 1.0f);
    const float ang = sqrt(ang2);
    const float s = sin(0.5f * ang);
    const float c = cos(0.5f * ang);
    const float sc = s / ang;
    return avbdQuatNormalized(pxgQuat(dth.x * sc, dth.y * sc, dth.z * sc, c));
}

bool avbdVolSolveLdlt6(inout float H[36], float rhsIn[6], out float xOut[6])
{
    for (uint z = 0u; z < 6u; ++z) xOut[z] = 0.0f;
    float L[36];
    for (uint z = 0u; z < 36u; ++z) L[z] = 0.0f;
    float D[6];
    float invD[6];
    float t[6];
    for (uint i = 0u; i < 6u; ++i)
    {
        float diag = H[i * 6u + i] + 1.0e-7f;
        for (uint k = 0u; k < i; ++k)
        {
            t[k] = L[i * 6u + k] * D[k];
            diag -= L[i * 6u + k] * t[k];
        }
        if (diag <= 1.0e-10f)
            diag = 1.0e-10f;
        D[i] = diag;
        const float invDi = 1.0f / diag;
        invD[i] = invDi;
        for (uint j = i + 1u; j < 6u; ++j)
        {
            float sum = H[i * 6u + j];
            for (uint k = 0u; k < i; ++k)
                sum -= t[k] * L[j * 6u + k];
            L[j * 6u + i] = sum * invDi;
        }
    }
    float y[6];
    for (uint i = 0u; i < 6u; ++i)
    {
        float sum = rhsIn[i];
        for (uint k = 0u; k < i; ++k)
            sum -= L[i * 6u + k] * y[k];
        y[i] = sum;
    }
    for (int i = 5; i >= 0; --i)
    {
        const uint ui = uint(i);
        float sum = y[ui] * invD[ui];
        for (uint k = ui + 1u; k < 6u; ++k)
            sum -= L[k * 6u + ui] * xOut[k];
        if (!avbdIsFiniteF(sum))
            return false;
        xOut[ui] = sum;
    }
    return true;
}

bool avbdVolSolveLdlt12(inout float H[144], float rhsIn[12], uint lockMaskUpper6, out float xOut[12])
{
    for (uint z = 0u; z < 12u; ++z) xOut[z] = 0.0f;
    float rhs[12];
    for (uint i = 0u; i < 12u; ++i) rhs[i] = rhsIn[i];
    if (lockMaskUpper6 != 0u)
    {
        for (uint d = 0u; d < 6u; ++d)
        {
            if ((lockMaskUpper6 & (1u << d)) != 0u)
            {
                const uint idx = 6u + d;
                for (uint j = 0u; j < idx; ++j) H[j * 12u + idx] = 0.0f;
                for (uint j = idx + 1u; j < 12u; ++j) H[idx * 12u + j] = 0.0f;
                H[idx * 12u + idx] = 1.0f;
                rhs[idx] = 0.0f;
            }
        }
    }
    float L[144];
    for (uint z = 0u; z < 144u; ++z) L[z] = 0.0f;
    float D[12];
    float invD[12];
    float t[12];
    for (uint i = 0u; i < 12u; ++i)
    {
        float diag = H[i * 12u + i] + 1.0e-7f;
        for (uint k = 0u; k < i; ++k)
        {
            t[k] = L[i * 12u + k] * D[k];
            diag -= L[i * 12u + k] * t[k];
        }
        if (diag <= 1.0e-10f)
            diag = 1.0e-10f;
        D[i] = diag;
        const float invDi = 1.0f / diag;
        invD[i] = invDi;
        for (uint j = i + 1u; j < 12u; ++j)
        {
            float sum = H[i * 12u + j];
            for (uint k = 0u; k < i; ++k)
                sum -= t[k] * L[j * 12u + k];
            L[j * 12u + i] = sum * invDi;
        }
    }
    float y[12];
    for (uint i = 0u; i < 12u; ++i)
    {
        float sum = rhs[i];
        for (uint k = 0u; k < i; ++k)
            sum -= L[i * 12u + k] * y[k];
        y[i] = sum;
    }
    for (int i = 11; i >= 0; --i)
    {
        const uint ui = uint(i);
        float sum = y[ui] * invD[ui];
        for (uint k = ui + 1u; k < 12u; ++k)
            sum -= L[k * 12u + ui] * xOut[k];
        if (!avbdIsFiniteF(sum))
            return false;
        xOut[ui] = sum;
    }
    return true;
}

void avbdVolAccumMacroAxis6(inout float H[36], PxgVec3 u, PxgVec3 rS, float k)
{
    if (!(k > 0.0f))
        return;
    const PxgVec3 wS = pxgCross(rS, u);
    const float j[6] = { u.x, u.y, u.z, wS.x, wS.y, wS.z };
    for (uint a = 0u; a < 6u; ++a)
    {
        const float kJa = k * j[a];
        for (uint c = a; c < 6u; ++c)
            H[a * 6u + c] += kJa * j[c];
    }
}

void avbdVolAccumMacroAxis12(inout float H[144], PxgVec3 u, PxgVec3 rS, PxgVec3 rR, float k, bool coupled)
{
    if (!(k > 0.0f))
        return;
    const PxgVec3 wS = pxgCross(rS, u);
    if (coupled)
    {
        const PxgVec3 wR = pxgCross(rR, u);
        const float j[12] = {
            u.x, u.y, u.z, wS.x, wS.y, wS.z,
            -u.x, -u.y, -u.z, -wR.x, -wR.y, -wR.z
        };
        for (uint a = 0u; a < 12u; ++a)
        {
            const float kJa = k * j[a];
            for (uint c = a; c < 12u; ++c)
                H[a * 12u + c] += kJa * j[c];
        }
    }
    else
    {
        const float j[6] = { u.x, u.y, u.z, wS.x, wS.y, wS.z };
        for (uint a = 0u; a < 6u; ++a)
        {
            const float kJa = k * j[a];
            for (uint c = a; c < 6u; ++c)
                H[a * 12u + c] += kJa * j[c];
        }
    }
}

// Shared workgroup buffers for CSR build & MacroBalance (dead-stripped from all other kernels).
groupshared uint gAvbdSoftCsrSh[256];
groupshared float gAvbdVolRedHi[128 * 9];
groupshared float gAvbdVolRedLo[128 * 9];
groupshared uint gAvbdVolRedPin[128];
groupshared uint gAvbdVolShRows[512];
groupshared uint gAvbdVolShFemRows[128];
groupshared uint gAvbdVolShOtherRows[256];
groupshared uint gAvbdVolShOtherFemRows[128];
groupshared uint gAvbdVolShDynRbs[4];
groupshared uint gAvbdVolShOtherVols[4];
groupshared float gAvbdVolShScalars[96];

// Scalar slots in gAvbdVolShScalars (all Df64 stored as hi,lo):
//   A: mass(0,1), com(2..7), comHat(8..13), IS(14..25), gAng(26..31)
//   B: mass(32,33), com(34..39), comHat(40..45), IS(46..57), gAng(58..63)
//   step[12]: 64..75, alpha: 76

AvbdDf64 avbdVolShLdDf64(uint slot)
{
    AvbdDf64 r;
    r.hi = gAvbdVolShScalars[slot];
    r.lo = gAvbdVolShScalars[slot + 1u];
    return r;
}

void avbdVolShStDf64(uint slot, AvbdDf64 v)
{
    gAvbdVolShScalars[slot] = v.hi;
    gAvbdVolShScalars[slot + 1u] = v.lo;
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

uint pxgAtomicAnd(uint* p, uint v) { uint oldV = 0u; InterlockedAnd(*p, v, oldV); return oldV; }

groupshared uint gAvbdVolShRowCount;
groupshared uint gAvbdVolShFemCount;
groupshared uint gAvbdVolShOtherRowCount;
groupshared uint gAvbdVolShOtherFemCount;
groupshared uint gAvbdVolShNbDynRbs;
groupshared uint gAvbdVolShNbOtherVols;
groupshared uint gAvbdVolShHasLowerVol;
groupshared uint gAvbdVolShSolvedVvPair;
groupshared uint gAvbdVolShPathBad;

// Exact MSVC x64 ABI mirrors (verified via offsetof probe)
struct AvbdNodalVolumeElementSpv
{
    PxgVec3 shape[3]; // 0..35 (corners 1, 2, 3; corner 0 = -(shape[0]+shape[1]+shape[2]))
    float volume;     // 36
    uint nodes[4];    // 40..55
    float inverseDet; // 56
}; // 60

PxgVec3 avbdVolCornerShapeSpv(AvbdNodalVolumeElementSpv e, uint corner)
{
    return (corner == 0u) ? (pxgVec3Zero() - (e.shape[0] + e.shape[1] + e.shape[2])) : e.shape[corner - 1u];
}

struct AvbdFemOtherContactInfoSpv
{
    PxgNodeIndex pairInd0;         // 0
    uint pairInd1;                 // 8
    uint rigidMatInd_isInCollision;// 12
}; // 16

struct AvbdVolumeActorDescSpv
{
    PxgVec3 gravity;         // 0
    float mu;                // 12
    float lambda;            // 16
    float linearDamping;     // 20
    float elasticityDamping; // 24
    float maxLinearVelocity; // 28
    uint slot;               // 32
    uint vertexBase;         // 36
    uint vertexCount;        // 40
    uint tetBase;            // 44
    uint tetCount;           // 48
    uint hasElasticDamp;     // 52
    uint pad[2];             // 56
}; // 64

struct AvbdVolumeNpSpv
{
    AvbdFemOtherContactInfoSpv* info; // 0
    float4* points;                   // 8
    float4* normals;                  // 16
    float4* barycentrics;             // 24
    uint8_t* rigidMaterials;          // 32 (24B stride: dynFric@0, combineMode u8@18)
    uint8_t* volumeMaterials;         // 40 (32B stride: dynFric@8)
    uint rigidMaterialCount;          // 48
    uint volumeMaterialCount;         // 52
    uint capacity;                    // 56
    uint pad;                         // 60
}; // 64

struct AvbdGlobalVolumePoolSpv
{
    AvbdNodalVolumeElementSpv* elements; // 0
    uint* tetActor;                      // 8
    uint* vertexTetOffsets;              // 16
    uint* vertexTetRefs;                 // 24
    uint* vertexActor;                   // 32
    uint* vertexLocalId;                 // 40
    uint* globalColorOrder;              // 48
    uint* globalColorOffsets;            // 56
    AvbdVolumeActorDescSpv* actors;      // 64
    uint* slotToActive;                  // 72
    PxgVec3* posStart;                   // 80
    PxgVec3* posCurr;                    // 88
    PxgVec3* posHat;                     // 96
    float* invMass;                      // 104
    float* vertStiff;                    // 112
    uint* coupleHeads;                   // 120
    uint* femAttachHeads;                // 128
    float* tetMinJ;                      // 136
    PxgMat33* startMetrics;              // 144
    uint* actorInvalid;                  // 152
    uint* actorHatBad;                   // 160
    uint* failure;                       // 168
    uint totalVerts;                     // 176
    uint totalTets;                      // 180
    uint nbColors;                       // 184
    uint nbActiveActors;                 // 188
    uint numSoftBodySlots;               // 192
    uint numRigidBodies;                 // 196
    uint* solverIndices;                 // 200
    AvbdVolumeNpSpv np;                  // 208..271
    uint* rigidContacts;                 // 272
    uint* volumeContacts;                // 280
    uint8_t* rawAttach;                  // 288 (PxgFEMRigidAttachment, 64B stride)
    uint* activeAttachIds;               // 296
    uint nbRigidAttach;                  // 304
    uint padEnd;                         // 308
    AvbdGpuParticleFemVertLoad* particleFemLoads; // 312
}; // 320

PxgVec3 avbdSoftEvalFemPointSpv(
    bool isVolume, uint actorSlot, uint arity, uint nodes[4], float weights[4],
    uint8_t* cloths, uint numCloths, PxgVec3* volumePosCurr, uint totalVolumeVerts)
{
    PxgVec3 pt = pxgVec3Zero();
    if (isVolume)
    {
        if (uint64_t(volumePosCurr) != 0ull)
        {
            for (uint k = 0u; k < arity; ++k)
            {
                const uint gv = nodes[k];
                if (gv < totalVolumeVerts)
                    pt = pt + volumePosCurr[gv] * weights[k];
            }
        }
    }
    else if (uint64_t(cloths) != 0ull && actorSlot < numCloths)
    {
        uint8_t* clothPtr = cloths + uint64_t(actorSlot) * 400ull;
        float4* pos = *((float4**)(clothPtr + 16u));
        if (uint64_t(pos) != 0ull)
        {
            for (uint k = 0u; k < arity; ++k)
            {
                const float4 p = pos[nodes[k]];
                pt = pt + pxgVec3(p.x, p.y, p.z) * weights[k];
            }
        }
    }
    return pt;
}

// ---------------------------------------------------------------------------
// 4 Unified Soft-Rigid Coupling Kernels (SPIR-V)
// ---------------------------------------------------------------------------

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuResetSoftCouplingLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && uint64_t(iter.softCouplingCounters) != 0ull)
    {
        iter.softCouplingCounters->numRows = 0u;
        iter.softCouplingCounters->numDynamicRows = 0u;
        iter.softCouplingCounters->numFemAttachRows = 0u;
        iter.softCouplingCounters->overflow = 0u;
    }
    if (uint64_t(iter.softCouplingCounts) != 0ull)
    {
        for (uint b = tid; b < iter.totalBodies; b += stride)
            iter.softCouplingCounts[b] = 0u;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuBuildSoftCouplingCsrLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.softCouplingRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull ||
        uint64_t(iter.softCouplingCounts) == 0ull || uint64_t(iter.softCouplingOffsets) == 0ull ||
        uint64_t(iter.softCouplingCursors) == 0ull || uint64_t(iter.softCouplingRowIds) == 0ull)
        return;

    const uint tid = gtid.x;
    const uint n = iter.totalBodies;
    uint carry = 0u;
    for (uint tile = 0u; tile < n; tile += 256u)
    {
        const uint b = tile + tid;
        const uint cnt = (b < n && iter.livePoses[b].isDynamic != 0u) ? iter.softCouplingCounts[b] : 0u;
        gAvbdSoftCsrSh[tid] = cnt;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint add = (tid >= s) ? gAvbdSoftCsrSh[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
                gAvbdSoftCsrSh[tid] += add;
            pxgStorageGroupBarrier();
        }
        if (b < n)
        {
            const uint excl = carry + ((tid > 0u) ? gAvbdSoftCsrSh[tid - 1u] : 0u);
            iter.softCouplingOffsets[b] = excl;
            iter.softCouplingCursors[b] = excl;
            if (iter.livePoses[b].isDynamic == 0u)
                iter.softCouplingCounts[b] = 0u;
        }
        carry += gAvbdSoftCsrSh[255];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        iter.softCouplingOffsets[n] = carry;
        iter.softCouplingCounters->numDynamicRows = carry;
    }
    pxgStorageGroupBarrier();

    if (carry == 0u)
        return;

    const uint numRows = min(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
    for (uint i = tid; i < numRows; i += 256u)
    {
        const AvbdGpuCouplingRow row = iter.softCouplingRows[i];
        if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB)) !=
            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB))
            continue;
        const uint rb = row.body;
        if (rb == 0u || rb >= n || iter.livePoses[rb].isDynamic == 0u)
            continue;
        const uint dst = pxgAtomicAdd(&iter.softCouplingCursors[rb], 1u);
        if (dst < iter.softCouplingCapacity)
            iter.softCouplingRowIds[dst] = i;
    }
    pxgStorageGroupBarrier();

    const float dt = sharedDesc->dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint dynContactMask = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_DYNAMIC_RB;
    const uint volContactMask = dynContactMask | AVBD_COUPLE_IS_VOLUME;
    for (uint b = tid; b < n; b += 256u)
    {
        const uint beg = iter.softCouplingOffsets[b];
        const uint end = iter.softCouplingOffsets[b + 1u];
        if (beg >= end || end > iter.softCouplingCapacity || uint64_t(iter.bodiesCold) == 0ull)
            continue;
        bool hasBuried = false;
        uint buriedCnt = 0u;
        uint contactCnt = 0u;
        uint closingCnt = 0u;
        for (uint slot = beg; slot < end; ++slot)
        {
            const AvbdGpuCouplingRow r = iter.softCouplingRows[iter.softCouplingRowIds[slot]];
            if ((r.flags & dynContactMask) == dynContactMask)
            {
                ++contactCnt;
                if ((r.flags & AVBD_COUPLE_CLOSING) != 0u)
                    ++closingCnt;
                if ((r.flags & volContactMask) == volContactMask && (r.flags & AVBD_COUPLE_BURIED) != 0u)
                {
                    hasBuried = true;
                    ++buriedCnt;
                }
            }
        }
        if (contactCnt == 0u)
            continue;
        const AvbdGpuBodyCold bcBody = iter.bodiesCold[b];
        if (!(bcBody.invMass > 1.0e-12f))
            continue;
        if (hasBuried)
        {
            float bodyCap = 1.5f;
            const float mpb = asfloat(bcBody.reserved);
            if (b < iter.numRigidBodies && mpb < 0.0f && avbdIsFiniteF(mpb))
                bodyCap = min(bodyCap, -mpb);
            const float maxNegGap = -bodyCap * dt;
            const uint effCnt = max(buriedCnt, end - beg);
            const float buriedRhoCap = (0.35f * invDt2 / bcBody.invMass) / float(max(1u, effCnt));
            for (uint slot = beg; slot < end; ++slot)
            {
                const uint rIdx = iter.softCouplingRowIds[slot];
                AvbdGpuCouplingRow r = iter.softCouplingRows[rIdx];
                if ((r.flags & volContactMask) != volContactMask)
                    continue;
                if ((r.flags & AVBD_COUPLE_BURIED) != 0u || r.gap < -0.004f)
                {
                    r.flags |= AVBD_COUPLE_BURIED;
                    r.localAnchor = pxgVec3Zero();
                    r.startAnchor = bcBody.startPose.p;
                    r.rigidMobility = bcBody.invMass;
                    r.friction = 0.0f;
                    r.gap = max(r.gap, maxNegGap);
                    r.rho = min(r.rho, buriedRhoCap);
                    r.rhoT = 0.0f;
                    iter.softCouplingRows[rIdx] = r;
                }
            }
            continue;
        }
        if (invDt2 > 0.0f)
        {
            const float mult = float(max(1u, closingCnt));
            for (uint slot = beg; slot < end; ++slot)
            {
                const uint rIdx = iter.softCouplingRowIds[slot];
                AvbdGpuCouplingRow r = iter.softCouplingRows[rIdx];
                if ((r.flags & dynContactMask) != dynContactMask)
                    continue;
                const float effRigidMob = r.rigidMobility * mult;
                const float effTransMob = bcBody.invMass * mult;
                const bool isVol = (r.flags & AVBD_COUPLE_IS_VOLUME) != 0u;
                const float effTangRigidMob = isVol ? effRigidMob : (0.5f * effTransMob);
                const float effW = r.femMobility + effTangRigidMob;
                if (effW > 1.0e-12f)
                    r.rhoT = min(invDt2 / effW, AVBD_CONTACT_PENALTY_MAX);
                const float effNormMob = isVol ? effRigidMob : effTransMob;
                if (effNormMob > 1.0e-12f)
                {
                    const float normBudget = 4.0f * invDt2 / effNormMob;
                    r.rho = min(r.rho, normBudget);
                }
                iter.softCouplingRows[rIdx] = r;
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSyncCouplingFemLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint8_t* cloths,
    uint numCloths,
    PxgVec3* volumePosCurr,
    uint totalVolumeVerts,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (uint64_t(iter.softCouplingRows) != 0ull)
    {
        const uint numRows = min(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
        for (uint i = tid; i < numRows; i += stride)
        {
            const AvbdGpuCouplingRow row = iter.softCouplingRows[i];
            if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB)) !=
                (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB))
                continue;
            iter.softCouplingRows[i].femPoint = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_COUPLE_IS_VOLUME) != 0u, row.actorSlot,
                row.arity, row.nodes, row.weights,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
        }
    }

    if (uint64_t(iter.softFemAttachRows) != 0ull)
    {
        const uint numFem = min(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
        for (uint a = tid; a < numFem; a += stride)
        {
            const AvbdGpuFemAttachRow row = iter.softFemAttachRows[a];
            if ((row.flags & AVBD_FEM_ATT_ACTIVE) == 0u)
                continue;
            iter.softFemAttachRows[a].p0 = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_FEM_ATT_VOL0) != 0u, row.actor0,
                row.arity0, row.nodes0, row.weights0,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            iter.softFemAttachRows[a].p1 = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_FEM_ATT_VOL1) != 0u, row.actor1,
                row.arity1, row.nodes1, row.weights1,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuUpdateCouplingDualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    uint8_t* cloths,
    uint numCloths,
    PxgVec3* volumePosCurr,
    uint totalVolumeVerts,
    float contactGrow,
    float attachGrow,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    const float dt = sharedDesc->dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (uint64_t(iter.softCouplingRows) != 0ull)
    {
        const uint numRows = min(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
        for (uint i = tid; i < numRows; i += stride)
        {
            AvbdGpuCouplingRow row = iter.softCouplingRows[i];
            if ((row.flags & AVBD_COUPLE_ACTIVE) == 0u || !(row.rho > 0.0f))
                continue;
            const PxgVec3 pFem = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_COUPLE_IS_VOLUME) != 0u, row.actorSlot,
                row.arity, row.nodes, row.weights,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            row.femPoint = pFem;

            const bool hasBody = (row.body != 0u && row.body < iter.totalBodies);
            if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
            {
                const PxgVec3 n = row.normal;
                PxgVec3 rigidDisp = pxgVec3Zero();
                if (hasBody)
                {
                    const AvbdGpuLivePose lp = iter.livePoses[row.body];
                    rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
                }
                const PxgVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
                const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
                row.dual = ev.force;
                if (ev.sn > 0.0f && (row.flags & AVBD_COUPLE_BURIED) == 0u)
                    row.rho = min(row.rho * contactGrow, AVBD_CONTACT_PENALTY_MAX);
                if (ev.stick && (row.flags & AVBD_COUPLE_BURIED) == 0u)
                    row.rhoT = min(avbdSoftContactTangentMetric(row.rho, row.rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX);
            }
            else
            {
                PxgVec3 pRb = row.localAnchor;
                if (hasBody)
                {
                    const AvbdGpuLivePose lp = iter.livePoses[row.body];
                    pRb = lp.p + pxgQuatRotate(lp.q, row.localAnchor);
                }
                const PxgVec3 err = pFem - pRb;
                row.dual = row.dual + err * row.rho;
                const float wTot = max(1.0e-12f, row.femMobility + row.rigidMobility);
                const float rhoCap = min(512.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
                row.rho = min(row.rho * attachGrow, rhoCap);
            }
            iter.softCouplingRows[i] = row;
        }
    }

    if (uint64_t(iter.softFemAttachRows) != 0ull)
    {
        const uint numFem = min(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
        for (uint a = tid; a < numFem; a += stride)
        {
            AvbdGpuFemAttachRow row = iter.softFemAttachRows[a];
            if ((row.flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(row.rho > 0.0f))
                continue;
            const PxgVec3 p0 = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_FEM_ATT_VOL0) != 0u, row.actor0,
                row.arity0, row.nodes0, row.weights0,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            const PxgVec3 p1 = avbdSoftEvalFemPointSpv(
                (row.flags & AVBD_FEM_ATT_VOL1) != 0u, row.actor1,
                row.arity1, row.nodes1, row.weights1,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            row.p0 = p0;
            row.p1 = p1;
            if ((row.flags & AVBD_FEM_ATT_CONTACT) != 0u)
            {
                const PxgVec3 delta = (p0 - row.p0Start) - (p1 - row.p1Start);
                const AvbdSoftContactEval ev = avbdSoftEvalFemContactForceSpv(row, delta);
                row.dual = ev.force;
                if (ev.sn > 0.0f)
                    row.rho = min(row.rho * contactGrow, AVBD_CONTACT_PENALTY_MAX);
                if (ev.stick)
                    row.rhoT = min(avbdSoftContactTangentMetric(row.rho, row.rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX);
            }
            else
            {
                row.dual = row.dual + (p0 - p1) * row.rho;
                const float femGrow = (attachGrow > 2.0f) ? 3.2f : max(attachGrow, 1.5f);
                const float rhoCap = min(4096.0f * invDt2 / max(1.0e-12f, row.invW), AVBD_CONTACT_PENALTY_MAX);
                row.rho = min(row.rho * femGrow, rhoCap);
            }
            iter.softFemAttachRows[a] = row;
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Volume Helpers & 12 Volume Kernels (SPIR-V)
// ---------------------------------------------------------------------------

float avbdVolEvalTetDetSpv(AvbdNodalVolumeElementSpv e, PxgVec3* pos, uint overrideV, PxgVec3 overrideP)
{
    const PxgVec3 x0 = (e.nodes[0] == overrideV) ? overrideP : pos[e.nodes[0]];
    const PxgVec3 x1 = (e.nodes[1] == overrideV) ? overrideP : pos[e.nodes[1]];
    const PxgVec3 x2 = (e.nodes[2] == overrideV) ? overrideP : pos[e.nodes[2]];
    const PxgVec3 x3 = (e.nodes[3] == overrideV) ? overrideP : pos[e.nodes[3]];
    return avbdVolDet(e.shape[0], e.shape[1], e.shape[2], x0, x1, x2, x3);
}

bool avbdVolPathValidSpv(AvbdGlobalVolumePoolSpv pool, uint tBegin, uint tEnd, uint v, PxgVec3 pCand)
{
    if (!avbdIsFiniteV3(pCand))
        return false;
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint tet = pool.vertexTetRefs[tIdx] >> 2u;
        const AvbdNodalVolumeElementSpv e = pool.elements[tet];
        const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
        if (!avbdVolPath(e.shape[0], e.shape[1], e.shape[2],
            pool.posStart[n0], pool.posStart[n1], pool.posStart[n2], pool.posStart[n3],
            (n0 == v) ? pCand : pool.posCurr[n0],
            (n1 == v) ? pCand : pool.posCurr[n1],
            (n2 == v) ? pCand : pool.posCurr[n2],
            (n3 == v) ? pCand : pool.posCurr[n3]))
            return false;
    }
    return true;
}

void avbdVolSolveVertex3x3Spv(AvbdGlobalVolumePoolSpv pool, AvbdIterativeSolveData iter, uint v, float dt)
{
    const uint actIdx = pool.vertexActor[v];
    if (pool.actorInvalid[actIdx] != 0u)
        return;
    const float invM = pool.invMass[v];
    if (!(invM > 0.0f))
        return;

    const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
    const PxgVec3 p = pool.posCurr[v];
    const float inertia = 1.0f / (dt * dt * invM);
    PxgVec3 g = (p - pool.posHat[v]) * inertia;
    PxgMat33 H = avbdVolMat33Diag(inertia);
    const bool hasVisc = (act.hasElasticDamp != 0u) && (uint64_t(pool.startMetrics) != 0ull) && (act.elasticityDamping > 0.0f);
    const float visc = hasVisc ? (act.elasticityDamping / dt) : 0.0f;
    PxgVec3 qg = g;
    PxgMat33 qh = H;
    PxgVec3 cubic = pxgVec3Zero();
    float quartic = 0.0f;
    float E0Contact = 0.0f;
    bool hasContact = false;
    AvbdVolOpenPointSupport support = avbdVolSupportZero();

    const uint tBegin = pool.vertexTetOffsets[v];
    const uint tEnd = pool.vertexTetOffsets[v + 1u];
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint ref = pool.vertexTetRefs[tIdx];
        const uint tet = ref >> 2u;
        const uint corner = ref & 3u;
        const AvbdNodalVolumeElementSpv e = pool.elements[tet];
        const PxgVec3 x0 = pool.posCurr[e.nodes[0]];
        const PxgVec3 x1 = pool.posCurr[e.nodes[1]];
        const PxgVec3 x2 = pool.posCurr[e.nodes[2]];
        const PxgVec3 x3 = pool.posCurr[e.nodes[3]];
        PxgMat33 startM = avbdVolMat33Diag(0.0f);
        if (hasVisc)
            startM = pool.startMetrics[tet];
        PxgVec3 sGrad; PxgMat33 sMet; float wGeom; PxgVec3 wCubic; float wQuart;
        if (!avbdVolSample(pxgVec3Zero() - (e.shape[0] + e.shape[1] + e.shape[2]), e.shape[0], e.shape[1], e.shape[2], e.volume,
            x0, x1, x2, x3, act.mu, act.lambda, corner, hasVisc, startM, visc,
            sGrad, sMet, wGeom, wCubic, wQuart))
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 2u);
            return;
        }
        g = g + sGrad;
        H = avbdVolMat33Add(H, sMet);
        if (hasVisc)
        {
            qg = qg + sGrad;
            qh = avbdVolMat33Add(qh, avbdVolMat33Add(sMet, avbdVolMat33Diag(wGeom)));
            if (wGeom > 0.0f)
                H = avbdVolMat33Add(H, avbdVolMat33Diag(wGeom));
            cubic = cubic + wCubic;
            quartic += wQuart;
        }
    }

    AvbdGpuLivePose* livePoses = iter.livePoses;
    AvbdGpuCouplingRow* cRows = iter.softCouplingRows;
    if (uint64_t(cRows) != 0ull)
    {
        for (uint ref = pool.coupleHeads[v]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuCouplingRow row = cRows[ref >> 2u];
            const uint k = ref & 3u;
            if ((row.flags & AVBD_COUPLE_ACTIVE) != 0u && row.rho > 0.0f)
            {
                const float w = row.weights[k];
                PxgVec3 pFem = pxgVec3Zero();
                for (uint m = 0u; m < row.arity; ++m)
                    pFem = pFem + pool.posCurr[row.nodes[m]] * row.weights[m];
                if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
                {
                    const PxgVec3 n = row.normal;
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (row.body != 0u && uint64_t(livePoses) != 0ull)
                    {
                        const AvbdGpuLivePose lp = livePoses[row.body];
                        rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
                    }
                    const PxgVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
                    const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
                    avbdVolSupportInclude(support, n, row.gap, row.rho, row.dual, row.body, row.arity, delta, ev.sn);
                    g = g + ev.force * w;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(n, ev), w * w));
                    if (hasVisc)
                    {
                        hasContact = true;
                        const float cn = row.gap + pxgDot(delta, n);
                        const float fn = avbdUnilateralContactPotential(cn, row.rho, pxgDot(row.dual, n), -PXG_MAX_F32).gradient;
                        E0Contact += avbdEmbedBoundedRowEnergy(cn, row.rho, pxgDot(row.dual, n), -PXG_MAX_F32, 0.0f);
                        if (row.friction > 0.0f && fn < 0.0f)
                        {
                            const float tMet = avbdSoftContactTangentMetric(row.rho, row.rhoT);
                            const PxgVec3 slip = delta - n * pxgDot(delta, n);
                            const PxgVec3 tang = (row.dual - n * pxgDot(row.dual, n)) + slip * tMet;
                            const float len = sqrt(pxgDot(tang, tang));
                            const float cap = row.friction * (-fn);
                            E0Contact += (len <= cap) ? (0.5f * len * len / tMet) : (cap * (len - 0.5f * cap) / tMet);
                        }
                    }
                }
                else
                {
                    PxgVec3 pRb = row.localAnchor;
                    if (row.body != 0u && uint64_t(livePoses) != 0ull)
                    {
                        const AvbdGpuLivePose lp = livePoses[row.body];
                        pRb = lp.p + pxgQuatRotate(lp.q, row.localAnchor);
                    }
                    const PxgVec3 err = pFem - pRb;
                    const PxgVec3 f = row.dual + err * row.rho;
                    const PxgVec3 gw = f * w;
                    const float kw = row.rho * w * w;
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Diag(kw));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, avbdVolMat33Diag(kw));
                    }
                }
            }
            ref = row.next[k];
        }
    }

    AvbdGpuFemAttachRow* fRows = iter.softFemAttachRows;
    if (uint64_t(fRows) != 0ull)
    {
        for (uint ref = pool.femAttachHeads[v]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuFemAttachRow fRow = fRows[ref >> 3u];
            const uint side = (ref >> 2u) & 1u;
            const uint k = ref & 3u;
            if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) != 0u && fRow.rho > 0.0f)
            {
                const uint arity = (side == 0u) ? fRow.arity0 : fRow.arity1;
                PxgVec3 pSelf = pxgVec3Zero();
                for (uint m = 0u; m < arity; ++m)
                {
                    const uint nd = (side == 0u) ? fRow.nodes0[m] : fRow.nodes1[m];
                    const float wt = (side == 0u) ? fRow.weights0[m] : fRow.weights1[m];
                    pSelf = pSelf + pool.posCurr[nd] * wt;
                }
                const PxgVec3 pOther = (side == 0u) ? fRow.p1 : fRow.p0;
                const float sign = (side == 0u) ? 1.0f : -1.0f;
                const float w = (side == 0u) ? fRow.weights0[k] : fRow.weights1[k];
                const bool sameDomainJacobi = ((fRow.flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) ==
                    (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1));
                const float mmScale = sameDomainJacobi ? 2.0f : 1.0f;
                if ((fRow.flags & AVBD_FEM_ATT_CONTACT) != 0u)
                {
                    const PxgVec3 delta = (side == 0u)
                        ? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
                        : ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
                    const AvbdSoftContactEval ev = avbdSoftEvalFemContactForceSpv(fRow, delta);
                    const PxgVec3 gw = ev.force * (sign * w);
                    const PxgMat33 kMat = avbdVolMat33Scale(avbdSoftContactHessian3(fRow.normal, ev), w * w);
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(kMat, mmScale));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, kMat);
                    }
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = fRow.dual + err * fRow.rho;
                    const PxgVec3 gw = f * (sign * w);
                    const float kw = fRow.rho * w * w;
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Diag(mmScale * kw));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, avbdVolMat33Diag(kw));
                    }
                }
            }
            ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
        }
    }

    if (uint64_t(pool.particleFemLoads) != 0ull)
    {
        const AvbdGpuParticleFemVertLoad ld = pool.particleFemLoads[v];
        const float hTrace = ld.h00 + ld.h11 + ld.h22;
        if (hTrace > 0.0f || ld.gx != 0.0f || ld.gy != 0.0f || ld.gz != 0.0f)
        {
            const PxgMat33 hLd = pxgMat33(
                pxgVec3(ld.h00, ld.h01, ld.h02),
                pxgVec3(ld.h01, ld.h11, ld.h12),
                pxgVec3(ld.h02, ld.h12, ld.h22));
            const PxgVec3 dpRef = p - pxgVec3(ld.refX, ld.refY, ld.refZ);
            const PxgVec3 gw = pxgVec3(ld.gx, ld.gy, ld.gz) + pxgMat33Transform(hLd, dpRef);
            g = g + gw;
            H = avbdVolMat33Add(H, hLd);
            if (hasVisc)
            {
                qg = qg + gw;
                qh = avbdVolMat33Add(qh, hLd);
            }
        }
    }

    PxgVec3 dp;
    if (!avbdVolSupportSolve(support, H, g, dp))
    {
        pxgAtomicOr(&pool.actorInvalid[actIdx], 4u);
        return;
    }

    float alpha = 1.0f;
    const PxgVec3 pFull = p + dp;
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint tet = pool.vertexTetRefs[tIdx] >> 2u;
        const AvbdNodalVolumeElementSpv e = pool.elements[tet];
        const float minJ = pool.tetMinJ[tet];
        const float J1 = avbdVolEvalTetDetSpv(e, pool.posCurr, v, pFull);
        if (!avbdIsFiniteF(J1))
        {
            alpha = 0.0f;
            break;
        }
        if (J1 < minJ)
        {
            const float J0 = avbdVolEvalTetDetSpv(e, pool.posCurr, v, p);
            const float denom = J0 - J1;
            if (J0 > minJ && denom > 1.0e-12f)
                alpha = min(alpha, 0.85f * (J0 - minJ) / denom);
            else
                alpha = 0.0f;
        }
    }

    if (!(alpha > 0.0f))
        return;

    if (hasVisc)
    {
        const float baseSlope = pxgDot(g, dp);
        if (!(baseSlope < 0.0f))
            return;
        for (uint ls = 0u; ls < 8u; ++ls)
        {
            const PxgVec3 dx = dp * alpha;
            const PxgVec3 pCand = p + dx;
            const float l2 = pxgDot(dx, dx);
            float dE = pxgDot(dx, qg + pxgMat33Transform(qh, dx) * 0.5f) + l2 * (pxgDot(cubic, dx) + quartic * l2);
            if (hasContact && uint64_t(cRows) != 0ull)
            {
                float EcContact = 0.0f;
                for (uint ref = pool.coupleHeads[v]; ref != PXG_MAX_U32;)
                {
                    const AvbdGpuCouplingRow row = cRows[ref >> 2u];
                    const uint k = ref & 3u;
                    if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT) && row.rho > 0.0f)
                    {
                        PxgVec3 pFem = pxgVec3Zero();
                        PxgVec3 pFem0 = pxgVec3Zero();
                        for (uint m = 0u; m < row.arity; ++m)
                        {
                            const uint u = row.nodes[m];
                            pFem = pFem + ((u == v) ? pCand : pool.posCurr[u]) * row.weights[m];
                            pFem0 = pFem0 + pool.posCurr[u] * row.weights[m];
                        }
                        const PxgVec3 n = row.normal;
                        PxgVec3 rigidDisp = pxgVec3Zero();
                        if (row.body != 0u && uint64_t(livePoses) != 0ull)
                        {
                            const AvbdGpuLivePose lp = livePoses[row.body];
                            rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
                        }
                        const PxgVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
                        const float cnCand = row.gap + pxgDot(delta, n);
                        const float cn0 = row.gap + pxgDot((pFem0 - row.femStartPoint) - rigidDisp, n);
                        const float fnFrozen = avbdUnilateralContactPotential(cn0, row.rho, pxgDot(row.dual, n), -PXG_MAX_F32).gradient;
                        EcContact += avbdEmbedBoundedRowEnergy(cnCand, row.rho, pxgDot(row.dual, n), -PXG_MAX_F32, 0.0f);
                        if (row.friction > 0.0f && fnFrozen < 0.0f)
                        {
                            const float tMet = avbdSoftContactTangentMetric(row.rho, row.rhoT);
                            const PxgVec3 slip = delta - n * pxgDot(delta, n);
                            const PxgVec3 tang = (row.dual - n * pxgDot(row.dual, n)) + slip * tMet;
                            const float len = sqrt(pxgDot(tang, tang));
                            const float cap = row.friction * (-fnFrozen);
                            EcContact += (len <= cap) ? (0.5f * len * len / tMet) : (cap * (len - 0.5f * cap) / tMet);
                        }
                    }
                    ref = row.next[k];
                }
                dE += (EcContact - E0Contact);
            }
            const float slope = baseSlope * alpha;
            if (avbdIsFiniteF(dE) && dE <= 1.0e-4f * slope && avbdVolPathValidSpv(pool, tBegin, tEnd, v, pCand))
            {
                pool.posCurr[v] = pCand;
                return;
            }
            alpha *= 0.5f;
        }
        return;
    }

    for (uint ls = 0u; ls < 6u; ++ls)
    {
        const PxgVec3 pNext = p + dp * alpha;
        if (avbdVolPathValidSpv(pool, tBegin, tEnd, v, pNext))
        {
            pool.posCurr[v] = pNext;
            return;
        }
        alpha *= 0.5f;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeBeginVertsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint8_t* softBodies,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint a = tid; a < pool.nbActiveActors; a += stride)
    {
        pool.actorInvalid[a] = 0u;
        pool.actorHatBad[a] = 0u;
    }

    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pool.vertexActor[v];
        const uint localV = pool.vertexLocalId[v];
        const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
        uint8_t* sbPtr = softBodies + uint64_t(act.slot) * 432ull;
        float4* simPosArr = *((float4**)(sbPtr + 96u));
        float4* simVelArr = *((float4**)(sbPtr + 88u));
        const float4 p = simPosArr[localV];
        const float4 vel = simVelArr[localV];
        const PxgVec3 start = pxgVec3(p.x, p.y, p.z);
        const PxgVec3 v0 = pxgVec3(vel.x, vel.y, vel.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(start) && avbdIsFiniteV3(v0)))
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 4u);
            pool.posStart[v] = pxgVec3Zero();
            pool.posCurr[v] = pxgVec3Zero();
            pool.posHat[v] = pxgVec3Zero();
            pool.invMass[v] = 0.0f;
        }
        else
        {
            PxgVec3 vPred = v0 + act.gravity * dt;
            if (p.w > 0.0f && act.maxLinearVelocity > 0.0f && act.maxLinearVelocity < PXG_MAX_F32)
            {
                const float vSq = pxgDot(vPred, vPred);
                const float limSq = act.maxLinearVelocity * act.maxLinearVelocity;
                if (vSq > limSq && vSq > 1.0e-12f)
                    vPred = vPred * (act.maxLinearVelocity * rsqrt(vSq));
            }
            const float damp = 1.0f - min(1.0f, max(0.0f, act.linearDamping) * dt);
            const PxgVec3 hat = (p.w > 0.0f) ? (start + vPred * (damp * dt)) : start;
            pool.posStart[v] = start;
            pool.posCurr[v] = start;
            pool.posHat[v] = hat;
            pool.invMass[v] = p.w;
        }
        if (uint64_t(pool.vertStiff) != 0ull)
        {
            float kEl = 0.0f;
            const float viscMult = (act.hasElasticDamp != 0u && act.elasticityDamping > 0.0f && dt > 0.0f)
                ? (1.0f + act.elasticityDamping / dt) : 1.0f;
            const float mod = (2.0f * act.mu + act.lambda) * viscMult;
            const uint tBegin = pool.vertexTetOffsets[v];
            const uint tEnd = pool.vertexTetOffsets[v + 1u];
            for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
            {
                const uint ref = pool.vertexTetRefs[tIdx];
                const AvbdNodalVolumeElementSpv e = pool.elements[ref >> 2u];
                const PxgVec3 sh = avbdVolCornerShapeSpv(e, ref & 3u);
                kEl += e.volume * mod * pxgDot(sh, sh);
            }
            pool.vertStiff[v] = kEl;
        }
        pool.coupleHeads[v] = PXG_MAX_U32;
        pool.femAttachHeads[v] = PXG_MAX_U32;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeBeginTetsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint k = tid; k < pool.totalTets; k += stride)
    {
        const uint actIdx = pool.tetActor[k];
        const AvbdNodalVolumeElementSpv e = pool.elements[k];
        const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
        const PxgVec3 s0 = pool.posStart[n0], s1 = pool.posStart[n1], s2 = pool.posStart[n2], s3 = pool.posStart[n3];
        const PxgVec3 h0 = pool.posHat[n0], h1 = pool.posHat[n1], h2 = pool.posHat[n2], h3 = pool.posHat[n3];
        const PxgMat33 F0 = avbdVolGradient(e.shape[0], e.shape[1], e.shape[2], s0, s1, s2, s3);
        const float J0 = pxgDot(F0.column0, pxgCross(F0.column1, F0.column2));
        if (!(J0 > 0.0f) || !avbdIsFiniteF(J0))
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 2u);
            pool.tetMinJ[k] = 0.05f;
            continue;
        }
        const float minJ = avbdVolLowerBound(J0);
        pool.tetMinJ[k] = minJ;
        if (uint64_t(pool.startMetrics) != 0ull)
            pool.startMetrics[k] = pxgMat33Multiply(pxgMat33Transpose(F0), F0);

        const float JH = avbdVolDet(e.shape[0], e.shape[1], e.shape[2], h0, h1, h2, h3);
        if (!avbdIsFiniteF(JH) || JH < minJ ||
            !avbdVolPath(e.shape[0], e.shape[1], e.shape[2], s0, s1, s2, s3, h0, h1, h2, h3))
            pxgAtomicExch(&pool.actorHatBad[actIdx], 1u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeAdmitHatLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pool.vertexActor[v];
        if (pool.actorInvalid[actIdx] == 0u && pool.actorHatBad[actIdx] == 0u)
            pool.posCurr[v] = pool.posHat[v];
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCompileContactsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint8_t* softBodies,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(pool.rigidContacts) == 0ull || uint64_t(iter.softCouplingRows) == 0ull ||
        uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    const uint count = *pool.rigidContacts;
    const AvbdVolumeNpSpv np = pool.np;
    if (count > np.capacity)
    {
        if (gid.x == 0u && gtid.x == 0u && pool.nbActiveActors > 0u)
            pxgAtomicOr(&pool.actorInvalid[0], 16u);
        return;
    }
    const float dt = sharedDesc->dt;
    const float invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    const float invDt2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint i = tid; i < count; i += stride)
    {
        const AvbdFemOtherContactInfoSpv info = np.info[i];
        const uint key = info.pairInd1;
        const uint slot = key >> 20u;
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        if (slot >= pool.numSoftBodySlots)
            continue;
        const uint actIdx = pool.slotToActive[slot];
        if (actIdx >= pool.nbActiveActors)
            continue;
        if (origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
        uint8_t* sbPtr = softBodies + uint64_t(slot) * 432ull;
        uint16_t* matIndices = *((uint16_t**)(sbPtr + 296u));
        const uint rigidMatIdx = info.rigidMatInd_isInCollision & 0x7FFFFFFFu;
        if (origTet >= act.tetCount || rigidMatIdx >= np.rigidMaterialCount)
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
            continue;
        }
        const uint volMatIdx = uint(matIndices[origTet]);
        if (volMatIdx >= np.volumeMaterialCount)
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
            continue;
        }

        const float4 n4 = np.normals[i];
        const float4 p4 = np.points[i];
        const float4 bc4 = np.barycentrics[i];
        const PxgVec3 worldN = pxgVec3(n4.x, n4.y, n4.z);
        const PxgVec3 worldP = pxgVec3(p4.x, p4.y, p4.z);
        const float gap = n4.w - p4.w;
        uint8_t* rMatPtr = np.rigidMaterials + uint64_t(rigidMatIdx) * 24ull;
        const float rFric = avbdSpvLdF32(rMatPtr, 0u);
        const uint fricMode = avbdSpvLdU8(rMatPtr, 18u);
        const float vFric = avbdSpvLdF32(np.volumeMaterials + uint64_t(volMatIdx) * 32ull, 8u);
        const float friction = avbdVolCombineFriction(rFric, vFric, fricMode);

        if (!avbdVolIsNormalized(worldN) || !avbdIsFiniteV3(worldP) || !avbdIsFiniteF(gap) ||
            !avbdIsFiniteF(bc4.x) || !avbdIsFiniteF(bc4.y) || !avbdIsFiniteF(bc4.z) || !avbdIsFiniteF(bc4.w) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f ||
            !avbdIsFiniteF(friction) || friction < 0.0f)
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
            continue;
        }

        const PxgNodeIndex node = info.pairInd0;
        uint rb = 0u;
        bool isDyn = false;
        if (!pxgNodeIndexIsStaticBody(node))
        {
            const uint nid = pxgNodeIndexId(node);
            if (pxgNodeIndexIsArticulation(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
                {
                    pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
                    continue;
                }
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[nid].articulationRemapId;
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
                    continue;
                }
                rb = base + pxgNodeIndexArticulationLinkId(node);
            }
            else
            {
                rb = (uint64_t(pool.solverIndices) != 0ull) ? pool.solverIndices[nid] : 0u;
            }
            if (rb == 0u || rb >= pool.numRigidBodies)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
                continue;
            }
        }

        const AvbdNodalVolumeElementSpv e = pool.elements[act.tetBase + origTet];
        const float rawW[4] = { bc4.x, bc4.y, bc4.z, bc4.w };
        uint arity = 0u;
        uint nodes[4] = { 0u, 0u, 0u, 0u };
        float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint j = 0u; j < 4u; ++j)
        {
            const uint gv = e.nodes[j];
            if (avbdVolVec3Eq(worldP, pool.posStart[gv]) || rawW[j] > 0.9995f)
            {
                arity = 1u;
                nodes[0] = gv;
                wts[0] = 1.0f;
                break;
            }
        }
        if (arity == 0u)
        {
            float wSum = 0.0f;
            for (uint j = 0u; j < 4u; ++j)
            {
                if (abs(rawW[j]) > 1.0e-5f)
                {
                    nodes[arity] = e.nodes[j];
                    wts[arity] = rawW[j];
                    wSum += rawW[j];
                    ++arity;
                }
            }
            if (arity == 0u || !(abs(wSum) > 1.0e-6f))
                continue;
            const float invWSum = 1.0f / wSum;
            for (uint k = 0u; k < arity; ++k)
                wts[k] *= invWSum;
        }

        for (uint a = 1u; a < arity; ++a)
        {
            const uint keyN = nodes[a];
            const float keyW = wts[a];
            uint b = a;
            while (b > 0u && nodes[b - 1u] > keyN)
            {
                nodes[b] = nodes[b - 1u];
                wts[b] = wts[b - 1u];
                --b;
            }
            nodes[b] = keyN;
            wts[b] = keyW;
        }

        PxgVec3 femStart = pxgVec3Zero();
        PxgVec3 femVel = pxgVec3Zero();
        float femMob = 0.0f;
        float femComp = 0.0f;
        for (uint k = 0u; k < arity; ++k)
        {
            const uint vk = nodes[k];
            const float wk = wts[k];
            const float im = pool.invMass[vk];
            femStart = femStart + pool.posStart[vk] * wk;
            femVel = femVel + (pool.posHat[vk] - pool.posStart[vk]) * (wk * invDt);
            femMob += wk * wk * im;
            const float kEl = (uint64_t(pool.vertStiff) != 0ull) ? pool.vertStiff[vk] : 0.0f;
            const float denom = invDt2 + im * kEl;
            if (im > 0.0f && denom > 1.0e-12f)
                femComp += wk * wk * (im / denom);
        }

        PxgVec3 localN = worldN;
        PxgVec3 localAnchor = worldP;
        PxgVec3 startAnchor = worldP;
        float rigidMob = 0.0f;
        PxgVec3 rbVel = pxgVec3Zero();
        float bodyCap = PXG_MAX_F32;
        if (rb != 0u)
        {
            const AvbdGpuBodyCold bcBody = iter.bodiesCold[rb];
            isDyn = (bcBody.isDynamic != 0u);
            localAnchor = pxgQuatRotateInv(bcBody.startPose.q, worldP - bcBody.startPose.p);
            localN = pxgQuatRotateInv(bcBody.startPose.q, worldN);
            const PxgVec3 rW = worldP - bcBody.startPose.p;
            rbVel = bcBody.velocity + pxgCross(bcBody.angularVelocity, rW);
            if (isDyn)
            {
                const PxgVec3 rn = pxgQuatRotateInv(bcBody.startPose.q, pxgCross(rW, worldN));
                rigidMob = bcBody.invMass +
                    rn.x * rn.x * bcBody.invInertia.x +
                    rn.y * rn.y * bcBody.invInertia.y +
                    rn.z * rn.z * bcBody.invInertia.z;
                const float mpb = asfloat(bcBody.reserved);
                if (rb < iter.numRigidBodies && mpb < 0.0f && avbdIsFiniteF(mpb))
                    bodyCap = -mpb;
            }
        }

        const float vClose = max(0.0f, pxgDot(rbVel - femVel, worldN));
        const float safeDepenVel = min(bodyCap, 1.5f);
        const float maxNegGap = -safeDepenVel * dt;
        const bool isBuried = (isDyn || pxgNodeIndexIsStaticBody(node)) && (dt > 0.0f) &&
            (gap < -max(0.015f, vClose * dt + 0.010f));
        if (isBuried && isDyn)
        {
            const AvbdGpuBodyCold bcBody = iter.bodiesCold[rb];
            localAnchor = pxgVec3Zero();
            startAnchor = bcBody.startPose.p;
            rigidMob = bcBody.invMass;
        }

        const float wTot = femMob + rigidMob;
        if (!(wTot > 1.0e-12f))
            continue;

        const float totalComp = femComp + rigidMob * dt * dt;
        const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);
        const float rhoInertial = AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
        const float rhoFloor = (isDyn ? 4.0f : 8.0f) * kEff;

        float gapEff = gap;
        float fricEff = friction;
        float rhoInit = max(rhoFloor, rhoInertial);
        if (isBuried)
        {
            gapEff = max(gap, maxNegGap);
            if (isDyn)
            {
                fricEff = 0.0f;
                const float rbCapRho = (rigidMob > 1.0e-12f) ? (4.0f * invDt2 / rigidMob) : AVBD_CONTACT_PENALTY_MAX;
                rhoInit = min(max(2.0f * kEff, rhoInertial), rbCapRho);
            }
        }

        const uint rIdx = pxgAtomicAdd(&iter.softCouplingCounters->numRows, 1u);
        if (rIdx >= iter.softCouplingCapacity)
        {
            pxgAtomicOr(&iter.softCouplingCounters->overflow, 1u);
            if (uint64_t(iter.overflowReport) != 0ull)
                pxgAtomicOr(iter.overflowReport, 2u);
            continue;
        }

        bool isClosing = true;
        if (isDyn)
        {
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            const PxgVec3 rigidDisp = (lp.p + pxgQuatRotate(lp.q, localAnchor)) - startAnchor;
            isClosing = (gapEff + pxgDot(femVel * dt - rigidDisp, worldN)) <= 0.0f;
        }

        AvbdGpuCouplingRow cRow;
        cRow.normal = worldN;
        cRow.gap = gapEff;
        cRow.localNormal = localN;
        cRow.friction = fricEff;
        cRow.localAnchor = localAnchor;
        cRow.rho = min(rhoInit, AVBD_CONTACT_PENALTY_MAX);
        cRow.startAnchor = startAnchor;
        cRow.body = rb;
        cRow.dual = pxgVec3Zero();
        cRow.flags = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_IS_VOLUME |
            (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u) | (isBuried ? AVBD_COUPLE_BURIED : 0u) |
            (isClosing ? AVBD_COUPLE_CLOSING : 0u);
        cRow.femPoint = femStart;
        cRow.actorSlot = slot;
        cRow.femStartPoint = femStart;
        cRow.arity = arity;
        for (uint k = 0u; k < 4u; ++k)
        {
            cRow.nodes[k] = nodes[k];
            cRow.weights[k] = wts[k];
            cRow.next[k] = PXG_MAX_U32;
        }
        cRow.rigidMobility = rigidMob;
        cRow.femMobility = femMob;
        cRow.srcRowIdx = i;
        cRow.rhoT = min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);

        iter.softCouplingRows[rIdx] = cRow;
        for (uint k = 0u; k < arity; ++k)
            iter.softCouplingRows[rIdx].next[k] = pxgAtomicExch(&pool.coupleHeads[nodes[k]], (rIdx << 2u) | k);
        if (isDyn)
            pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeDedupContactsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(iter.softCouplingRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    const uint numRows = min(iter.softCouplingCounters->numRows, iter.softCouplingCapacity);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint volContactBits = AVBD_COUPLE_CONTACT | AVBD_COUPLE_IS_VOLUME;

    for (uint rIdx = tid; rIdx < numRows; rIdx += stride)
    {
        const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
        if ((row.flags & (AVBD_COUPLE_ACTIVE | volContactBits)) != (AVBD_COUPLE_ACTIVE | volContactBits))
            continue;
        if (row.arity == 0u || row.nodes[0] >= pool.totalVerts)
            continue;

        bool beaten = false;
        for (uint ref = pool.coupleHeads[row.nodes[0]]; ref != PXG_MAX_U32;)
        {
            const uint otherIdx = ref >> 2u;
            const uint k = ref & 3u;
            const AvbdGpuCouplingRow other = iter.softCouplingRows[otherIdx];
            if (otherIdx != rIdx &&
                (other.flags & volContactBits) == volContactBits &&
                other.actorSlot == row.actorSlot &&
                other.body == row.body &&
                other.arity == row.arity &&
                pxgDot(other.normal, row.normal) > 0.995f &&
                abs(other.friction - row.friction) <= 1.0e-3f)
            {
                bool sameNodes = true;
                for (uint m = 0u; m < row.arity; ++m)
                {
                    if (other.nodes[m] != row.nodes[m])
                    {
                        sameNodes = false;
                        break;
                    }
                }
                const PxgVec3 dStart = other.femStartPoint - row.femStartPoint;
                if (sameNodes && (row.arity == 1u || pxgDot(dStart, dStart) <= 1.0e-5f))
                {
                    if ((other.gap < row.gap - 1.0e-6f) ||
                        (abs(other.gap - row.gap) <= 1.0e-6f && other.srcRowIdx < row.srcRowIdx))
                    {
                        beaten = true;
                        break;
                    }
                }
            }
            ref = other.next[k];
        }

        if (beaten)
        {
            pxgAtomicAnd(&iter.softCouplingRows[rIdx].flags, ~AVBD_COUPLE_ACTIVE);
            if ((row.flags & AVBD_COUPLE_DYNAMIC_RB) != 0u && row.body != 0u && row.body < iter.totalBodies)
                pxgAtomicAdd(&iter.softCouplingCounts[row.body], 0xFFFFFFFFu);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCompileAttachLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint8_t* softBodies,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    if (uint64_t(pool.rawAttach) == 0ull || uint64_t(pool.activeAttachIds) == 0ull || pool.nbRigidAttach == 0u ||
        uint64_t(iter.softCouplingRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    const float dt = sharedDesc->dt;
    const float invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    const float invDt2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint a = tid; a < pool.nbRigidAttach; a += stride)
    {
        uint8_t* attPtr = pool.rawAttach + uint64_t(pool.activeAttachIds[a]) * 64ull;
        const PxgNodeIndex node = *((PxgNodeIndex*)(attPtr + 0u));
        const uint elemId = avbdSpvLdU32(attPtr, 8u);
        const PxgVec3 localPose0 = *((PxgVec3*)(attPtr + 32u));
        const float4 bary = avbdSpvLdF4(attPtr, 48u);

        const uint slot = elemId >> 20u;
        const uint elemIdx = elemId & AVBD_VOL_MAX_TET_ID;
        if (slot >= pool.numSoftBodySlots)
            continue;
        const uint actIdx = pool.slotToActive[slot];
        if (actIdx >= pool.nbActiveActors)
            continue;
        const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
        uint8_t* sbPtr = softBodies + uint64_t(slot) * 432ull;
        uint4* simTetIndices = *((uint4**)(sbPtr + 80u));

        uint arity = 0u;
        uint nodes[4] = { 0u, 0u, 0u, 0u };
        float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const bool isVtx = (bary.x == 0.0f && bary.y == 0.0f && bary.z == 0.0f && bary.w == 0.0f);
        if (isVtx)
        {
            if (elemIdx >= act.vertexCount)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
                continue;
            }
            arity = 1u;
            nodes[0] = act.vertexBase + elemIdx;
            wts[0] = 1.0f;
        }
        else
        {
            if (elemIdx >= act.tetCount)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
                continue;
            }
            const uint4 tet = simTetIndices[elemIdx];
            if (max(max(tet.x, tet.y), max(tet.z, tet.w)) >= act.vertexCount)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 32u);
                continue;
            }
            const uint rawN[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
            const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
            for (uint k = 0u; k < 4u; ++k)
            {
                if (abs(rawW[k]) > 1.0e-6f)
                {
                    nodes[arity] = rawN[k];
                    wts[arity] = rawW[k];
                    ++arity;
                }
            }
        }
        if (arity == 0u)
            continue;

        uint rb = 0u;
        if (pxgNodeIndexIsArticulation(node))
        {
            if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
                continue;
            }
            const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[pxgNodeIndexId(node)].articulationRemapId;
            const uint base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
            if (base == 0xFFFFFFFFu)
            {
                pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
                continue;
            }
            rb = base + pxgNodeIndexArticulationLinkId(node);
        }
        else if (!pxgNodeIndexIsStaticBody(node))
        {
            rb = (uint64_t(pool.solverIndices) != 0ull) ? pool.solverIndices[pxgNodeIndexId(node)] : 0u;
        }
        if (rb >= pool.numRigidBodies)
        {
            pxgAtomicOr(&pool.actorInvalid[actIdx], 1u);
            continue;
        }

        PxgVec3 femStart = pxgVec3Zero();
        float femMob = 0.0f;
        float femComp = 0.0f;
        for (uint k = 0u; k < arity; ++k)
        {
            const uint vk = nodes[k];
            const float wk = wts[k];
            const float im = pool.invMass[vk];
            femStart = femStart + pool.posStart[vk] * wk;
            femMob += wk * wk * im;
            const float kEl = (uint64_t(pool.vertStiff) != 0ull) ? pool.vertStiff[vk] : 0.0f;
            const float denom = invDt2 + im * kEl;
            if (im > 0.0f && denom > 1.0e-12f)
                femComp += wk * wk * (im / denom);
        }

        bool isDyn = false;
        float rigidMob = 0.0f;
        PxgVec3 startAnchor = localPose0;
        if (rb != 0u)
        {
            const AvbdGpuBodyCold bcBody = iter.bodiesCold[rb];
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            startAnchor = bcBody.startPose.p + pxgQuatRotate(bcBody.startPose.q, localPose0);
            if (bcBody.isDynamic != 0u)
            {
                isDyn = true;
                const PxgVec3 rArm = pxgQuatRotate(lp.q, localPose0);
                const float maxInvI = max(bcBody.invInertia.x, max(bcBody.invInertia.y, bcBody.invInertia.z));
                rigidMob = bcBody.invMass + pxgDot(rArm, rArm) * maxInvI;
            }
        }

        const float wTot = femMob + rigidMob;
        if (!(wTot > 1.0e-12f))
            continue;
        const float totalComp = femComp + rigidMob * dt * dt;
        const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);

        const uint rIdx = pxgAtomicAdd(&iter.softCouplingCounters->numRows, 1u);
        if (rIdx >= iter.softCouplingCapacity)
        {
            pxgAtomicOr(&iter.softCouplingCounters->overflow, 1u);
            if (uint64_t(iter.overflowReport) != 0ull)
                pxgAtomicOr(iter.overflowReport, 2u);
            continue;
        }

        AvbdGpuCouplingRow cRow;
        cRow.normal = pxgVec3Zero();
        cRow.gap = 0.0f;
        cRow.localNormal = pxgVec3Zero();
        cRow.friction = 0.0f;
        cRow.localAnchor = localPose0;
        cRow.rho = min(max(8.0f * kEff, 8.0f * invDt2 / wTot), AVBD_CONTACT_PENALTY_MAX);
        cRow.startAnchor = startAnchor;
        cRow.body = rb;
        cRow.dual = pxgVec3Zero();
        cRow.flags = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME | (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u);
        cRow.femPoint = femStart;
        cRow.actorSlot = slot;
        cRow.femStartPoint = femStart;
        cRow.arity = arity;
        for (uint k = 0u; k < 4u; ++k)
        {
            cRow.nodes[k] = nodes[k];
            cRow.weights[k] = wts[k];
            cRow.next[k] = PXG_MAX_U32;
        }
        cRow.rigidMobility = rigidMob;
        cRow.femMobility = femMob;
        cRow.srcRowIdx = a;
        cRow.rhoT = 0.0f;

        iter.softCouplingRows[rIdx] = cRow;
        for (uint k = 0u; k < arity; ++k)
            iter.softCouplingRows[rIdx].next[k] = pxgAtomicExch(&pool.coupleHeads[nodes[k]], (rIdx << 2u) | k);
        if (isDyn)
            pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
    }
}

void avbdVolAccumCouplingMacro6Spv(
    AvbdGlobalVolumePoolSpv pool, AvbdIterativeSolveData iter, AvbdGpuCouplingRow row,
    PxgVec3 com, inout float H[36], inout float rhs[6])
{
    if ((row.flags & AVBD_COUPLE_ACTIVE) == 0u || !(row.rho > 0.0f))
        return;
    PxgVec3 pFem = pxgVec3Zero();
    for (uint m = 0u; m < row.arity; ++m)
        pFem = pFem + pool.posCurr[row.nodes[m]] * row.weights[m];
    const PxgVec3 rS = pFem - com;
    if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
    {
        const PxgVec3 n = row.normal;
        PxgVec3 rigidDisp = pxgVec3Zero();
        if (row.body != 0u && uint64_t(iter.livePoses) != 0ull)
        {
            const AvbdGpuLivePose lp = iter.livePoses[row.body];
            rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
        }
        const PxgVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
        const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
        const PxgVec3 tauS = pxgCross(rS, ev.force);
        rhs[0] -= ev.force.x; rhs[1] -= ev.force.y; rhs[2] -= ev.force.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        avbdVolAccumMacroAxis6(H, n, rS, ev.sn);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis6(H, ev.tAxis0, rS, ev.st0);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis6(H, ev.tAxis1, rS, ev.st1);
    }
    else
    {
        PxgVec3 pRb = row.localAnchor;
        if (row.body != 0u && uint64_t(iter.livePoses) != 0ull)
        {
            const AvbdGpuLivePose lp = iter.livePoses[row.body];
            pRb = lp.p + pxgQuatRotate(lp.q, row.localAnchor);
        }
        const PxgVec3 f = row.dual + (pFem - pRb) * row.rho;
        const PxgVec3 tauS = pxgCross(rS, f);
        rhs[0] -= f.x; rhs[1] -= f.y; rhs[2] -= f.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        avbdVolAccumMacroAxis6(H, pxgVec3(1.0f, 0.0f, 0.0f), rS, row.rho);
        avbdVolAccumMacroAxis6(H, pxgVec3(0.0f, 1.0f, 0.0f), rS, row.rho);
        avbdVolAccumMacroAxis6(H, pxgVec3(0.0f, 0.0f, 1.0f), rS, row.rho);
    }
}

void avbdVolAccumCouplingMacro12Spv(
    AvbdGlobalVolumePoolSpv pool, AvbdIterativeSolveData iter, AvbdGpuCouplingRow row,
    PxgVec3 com, uint targetRb, PxgTransform poseTarget, inout float H[144], inout float rhs[12])
{
    if ((row.flags & AVBD_COUPLE_ACTIVE) == 0u || !(row.rho > 0.0f))
        return;
    PxgVec3 pFem = pxgVec3Zero();
    for (uint m = 0u; m < row.arity; ++m)
        pFem = pFem + pool.posCurr[row.nodes[m]] * row.weights[m];
    const PxgVec3 rS = pFem - com;
    const bool isTarget = (targetRb != 0u && row.body == targetRb);
    PxgVec3 rR = pxgVec3Zero();
    if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
    {
        const PxgVec3 n = row.normal;
        PxgVec3 rigidDisp = pxgVec3Zero();
        if (row.body != 0u && uint64_t(iter.livePoses) != 0ull)
        {
            PxgVec3 rbP; PxgQuat rbQ;
            if (isTarget) { rbP = poseTarget.p; rbQ = poseTarget.q; }
            else { const AvbdGpuLivePose lp = iter.livePoses[row.body]; rbP = lp.p; rbQ = lp.q; }
            rR = pxgQuatRotate(rbQ, row.localAnchor);
            rigidDisp = (rbP + rR) - row.startAnchor;
        }
        const PxgVec3 delta = (pFem - row.femStartPoint) - rigidDisp;
        const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
        const PxgVec3 tauS = pxgCross(rS, ev.force);
        rhs[0] -= ev.force.x; rhs[1] -= ev.force.y; rhs[2] -= ev.force.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        if (isTarget)
        {
            const PxgVec3 tauR = pxgCross(rR, ev.force);
            rhs[6] += ev.force.x; rhs[7] += ev.force.y; rhs[8] += ev.force.z;
            rhs[9] += tauR.x; rhs[10] += tauR.y; rhs[11] += tauR.z;
        }
        avbdVolAccumMacroAxis12(H, n, rS, rR, ev.sn, isTarget);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis12(H, ev.tAxis0, rS, rR, ev.st0, isTarget);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis12(H, ev.tAxis1, rS, rR, ev.st1, isTarget);
    }
    else
    {
        PxgVec3 pRb = row.localAnchor;
        if (row.body != 0u && uint64_t(iter.livePoses) != 0ull)
        {
            PxgVec3 rbP; PxgQuat rbQ;
            if (isTarget) { rbP = poseTarget.p; rbQ = poseTarget.q; }
            else { const AvbdGpuLivePose lp = iter.livePoses[row.body]; rbP = lp.p; rbQ = lp.q; }
            rR = pxgQuatRotate(rbQ, row.localAnchor);
            pRb = rbP + rR;
        }
        const PxgVec3 f = row.dual + (pFem - pRb) * row.rho;
        const PxgVec3 tauS = pxgCross(rS, f);
        rhs[0] -= f.x; rhs[1] -= f.y; rhs[2] -= f.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        if (isTarget)
        {
            const PxgVec3 tauR = pxgCross(rR, f);
            rhs[6] += f.x; rhs[7] += f.y; rhs[8] += f.z;
            rhs[9] += tauR.x; rhs[10] += tauR.y; rhs[11] += tauR.z;
        }
        avbdVolAccumMacroAxis12(H, pxgVec3(1.0f, 0.0f, 0.0f), rS, rR, row.rho, isTarget);
        avbdVolAccumMacroAxis12(H, pxgVec3(0.0f, 1.0f, 0.0f), rS, rR, row.rho, isTarget);
        avbdVolAccumMacroAxis12(H, pxgVec3(0.0f, 0.0f, 1.0f), rS, rR, row.rho, isTarget);
    }
}

void avbdVolAccumFemMacro6Spv(
    AvbdGlobalVolumePoolSpv pool, AvbdGpuFemAttachRow fRow, uint actorSlot, PxgVec3 com,
    inout float H[36], inout float rhs[6])
{
    if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(fRow.rho > 0.0f))
        return;
    const bool isSide0 = ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == actorSlot);
    const bool isSide1 = ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == actorSlot);
    if (isSide0 == isSide1)
        return;
    const uint arity = isSide0 ? fRow.arity0 : fRow.arity1;
    PxgVec3 pSelf = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pSelf = pSelf + pool.posCurr[isSide0 ? fRow.nodes0[m] : fRow.nodes1[m]] * (isSide0 ? fRow.weights0[m] : fRow.weights1[m]);
    const bool otherIsVol = isSide0 ? ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) : ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u);
    PxgVec3 pOther = pxgVec3Zero();
    if (otherIsVol)
    {
        const uint oArity = isSide0 ? fRow.arity1 : fRow.arity0;
        for (uint m = 0u; m < oArity; ++m)
            pOther = pOther + pool.posCurr[isSide0 ? fRow.nodes1[m] : fRow.nodes0[m]] * (isSide0 ? fRow.weights1[m] : fRow.weights0[m]);
    }
    else
        pOther = isSide0 ? fRow.p1 : fRow.p0;
    const PxgVec3 rS = pSelf - com;
    if ((fRow.flags & AVBD_FEM_ATT_CONTACT) != 0u)
    {
        const PxgVec3 delta = isSide0
            ? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
            : ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
        const AvbdSoftContactEval ev = avbdSoftEvalFemContactForceSpv(fRow, delta);
        const PxgVec3 fAct = ev.force * (isSide0 ? 1.0f : -1.0f);
        const PxgVec3 tauS = pxgCross(rS, fAct);
        rhs[0] -= fAct.x; rhs[1] -= fAct.y; rhs[2] -= fAct.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        if (ev.sn > 0.0f) avbdVolAccumMacroAxis6(H, fRow.normal, rS, ev.sn);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis6(H, ev.tAxis0, rS, ev.st0);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis6(H, ev.tAxis1, rS, ev.st1);
        return;
    }
    const PxgVec3 err = isSide0 ? (pSelf - pOther) : (pOther - pSelf);
    const PxgVec3 f = (fRow.dual + err * fRow.rho) * (isSide0 ? 1.0f : -1.0f);
    const PxgVec3 tauS = pxgCross(rS, f);
    rhs[0] -= f.x; rhs[1] -= f.y; rhs[2] -= f.z;
    rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
    avbdVolAccumMacroAxis6(H, pxgVec3(1.0f, 0.0f, 0.0f), rS, fRow.rho);
    avbdVolAccumMacroAxis6(H, pxgVec3(0.0f, 1.0f, 0.0f), rS, fRow.rho);
    avbdVolAccumMacroAxis6(H, pxgVec3(0.0f, 0.0f, 1.0f), rS, fRow.rho);
}

void avbdVolAccumFemMacro12Spv(
    AvbdGlobalVolumePoolSpv pool, AvbdGpuFemAttachRow fRow, uint actorSlot, PxgVec3 com,
    inout float H[144], inout float rhs[12], uint coupledOtherSlot, PxgVec3 otherCom)
{
    if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(fRow.rho > 0.0f))
        return;
    const bool isSide0 = ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == actorSlot);
    const bool isSide1 = ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == actorSlot);
    if (isSide0 == isSide1)
        return;
    const uint arity = isSide0 ? fRow.arity0 : fRow.arity1;
    PxgVec3 pSelf = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pSelf = pSelf + pool.posCurr[isSide0 ? fRow.nodes0[m] : fRow.nodes1[m]] * (isSide0 ? fRow.weights0[m] : fRow.weights1[m]);
    const bool otherIsVol = isSide0 ? ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) : ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u);
    const uint otherSlot = isSide0 ? fRow.actor1 : fRow.actor0;
    PxgVec3 pOther = pxgVec3Zero();
    if (otherIsVol)
    {
        const uint oArity = isSide0 ? fRow.arity1 : fRow.arity0;
        for (uint m = 0u; m < oArity; ++m)
            pOther = pOther + pool.posCurr[isSide0 ? fRow.nodes1[m] : fRow.nodes0[m]] * (isSide0 ? fRow.weights1[m] : fRow.weights0[m]);
    }
    else
        pOther = isSide0 ? fRow.p1 : fRow.p0;
    const bool isCoupledOther = otherIsVol && (coupledOtherSlot != PXG_MAX_U32) && (otherSlot == coupledOtherSlot);
    const PxgVec3 rS = pSelf - com;
    const PxgVec3 rO = isCoupledOther ? (pOther - otherCom) : pxgVec3Zero();
    if ((fRow.flags & AVBD_FEM_ATT_CONTACT) != 0u)
    {
        const PxgVec3 delta = isSide0
            ? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
            : ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
        const AvbdSoftContactEval ev = avbdSoftEvalFemContactForceSpv(fRow, delta);
        const PxgVec3 fAct = ev.force * (isSide0 ? 1.0f : -1.0f);
        const PxgVec3 tauS = pxgCross(rS, fAct);
        rhs[0] -= fAct.x; rhs[1] -= fAct.y; rhs[2] -= fAct.z;
        rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
        if (isCoupledOther)
        {
            const PxgVec3 tauO = pxgCross(rO, fAct);
            rhs[6] += fAct.x; rhs[7] += fAct.y; rhs[8] += fAct.z;
            rhs[9] += tauO.x; rhs[10] += tauO.y; rhs[11] += tauO.z;
        }
        if (ev.sn > 0.0f) avbdVolAccumMacroAxis12(H, fRow.normal, rS, rO, ev.sn, isCoupledOther);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis12(H, ev.tAxis0, rS, rO, ev.st0, isCoupledOther);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis12(H, ev.tAxis1, rS, rO, ev.st1, isCoupledOther);
        return;
    }
    const PxgVec3 err = isSide0 ? (pSelf - pOther) : (pOther - pSelf);
    const PxgVec3 f = (fRow.dual + err * fRow.rho) * (isSide0 ? 1.0f : -1.0f);
    const PxgVec3 tauS = pxgCross(rS, f);
    rhs[0] -= f.x; rhs[1] -= f.y; rhs[2] -= f.z;
    rhs[3] -= tauS.x; rhs[4] -= tauS.y; rhs[5] -= tauS.z;
    if (isCoupledOther)
    {
        const PxgVec3 tauO = pxgCross(rO, f);
        rhs[6] += f.x; rhs[7] += f.y; rhs[8] += f.z;
        rhs[9] += tauO.x; rhs[10] += tauO.y; rhs[11] += tauO.z;
    }
    avbdVolAccumMacroAxis12(H, pxgVec3(1.0f, 0.0f, 0.0f), rS, rO, fRow.rho, isCoupledOther);
    avbdVolAccumMacroAxis12(H, pxgVec3(0.0f, 1.0f, 0.0f), rS, rO, fRow.rho, isCoupledOther);
    avbdVolAccumMacroAxis12(H, pxgVec3(0.0f, 0.0f, 1.0f), rS, rO, fRow.rho, isCoupledOther);
}

// Parallel 128-thread Df64 COM/inertia reduction helpers for MacroBalance (SPIR-V).
bool avbdVolMacroReduceComSpv(AvbdGlobalVolumePoolSpv pool, AvbdVolumeActorDescSpv act, uint tid, uint dstScalarBase)
{
    AvbdDf64 lm = avbdDf64(0.0f);
    AvbdDf64 lcx = avbdDf64(0.0f), lcy = avbdDf64(0.0f), lcz = avbdDf64(0.0f);
    AvbdDf64 lhx = avbdDf64(0.0f), lhy = avbdDf64(0.0f), lhz = avbdDf64(0.0f);
    uint pinned = 0u;
    for (uint lv = tid; lv < act.vertexCount; lv += 128u)
    {
        const uint v = act.vertexBase + lv;
        const float invM = pool.invMass[v];
        if (!(invM > 0.0f)) { pinned = 1u; break; }
        const AvbdDf64 m = avbdDf64Div(avbdDf64(1.0f), avbdDf64(invM));
        const PxgVec3 x = pool.posCurr[v], xh = pool.posHat[v];
        lm = avbdDf64Add(lm, m);
        lcx = avbdDf64Add(lcx, avbdDf64Mul(m, avbdDf64(x.x)));
        lcy = avbdDf64Add(lcy, avbdDf64Mul(m, avbdDf64(x.y)));
        lcz = avbdDf64Add(lcz, avbdDf64Mul(m, avbdDf64(x.z)));
        lhx = avbdDf64Add(lhx, avbdDf64Mul(m, avbdDf64(xh.x)));
        lhy = avbdDf64Add(lhy, avbdDf64Mul(m, avbdDf64(xh.y)));
        lhz = avbdDf64Add(lhz, avbdDf64Mul(m, avbdDf64(xh.z)));
    }
    const uint b9 = tid * 9u;
    gAvbdVolRedHi[b9 + 0u] = lm.hi;  gAvbdVolRedLo[b9 + 0u] = lm.lo;
    gAvbdVolRedHi[b9 + 1u] = lcx.hi; gAvbdVolRedLo[b9 + 1u] = lcx.lo;
    gAvbdVolRedHi[b9 + 2u] = lcy.hi; gAvbdVolRedLo[b9 + 2u] = lcy.lo;
    gAvbdVolRedHi[b9 + 3u] = lcz.hi; gAvbdVolRedLo[b9 + 3u] = lcz.lo;
    gAvbdVolRedHi[b9 + 4u] = lhx.hi; gAvbdVolRedLo[b9 + 4u] = lhx.lo;
    gAvbdVolRedHi[b9 + 5u] = lhy.hi; gAvbdVolRedLo[b9 + 5u] = lhy.lo;
    gAvbdVolRedHi[b9 + 6u] = lhz.hi; gAvbdVolRedLo[b9 + 6u] = lhz.lo;
    gAvbdVolRedPin[tid] = pinned;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            const uint o9 = (tid + s) * 9u;
            for (uint c = 0u; c < 7u; ++c)
            {
                AvbdDf64 va; va.hi = gAvbdVolRedHi[b9 + c]; va.lo = gAvbdVolRedLo[b9 + c];
                AvbdDf64 vb; vb.hi = gAvbdVolRedHi[o9 + c]; vb.lo = gAvbdVolRedLo[o9 + c];
                const AvbdDf64 vr = avbdDf64Add(va, vb);
                gAvbdVolRedHi[b9 + c] = vr.hi; gAvbdVolRedLo[b9 + c] = vr.lo;
            }
            gAvbdVolRedPin[tid] |= gAvbdVolRedPin[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    const bool ok = (gAvbdVolRedPin[0] == 0u) && (gAvbdVolRedHi[0] > 1.0e-12f);
    if (ok && tid == 0u)
    {
        AvbdDf64 M; M.hi = gAvbdVolRedHi[0]; M.lo = gAvbdVolRedLo[0];
        const AvbdDf64 invM = avbdDf64Div(avbdDf64(1.0f), M);
        avbdVolShStDf64(dstScalarBase + 0u, M);
        for (uint c = 0u; c < 6u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[1u + c]; vc.lo = gAvbdVolRedLo[1u + c];
            avbdVolShStDf64(dstScalarBase + 2u + c * 2u, avbdDf64Mul(vc, invM));
        }
    }
    pxgStorageGroupBarrier();
    return ok;
}

void avbdVolMacroReduceInertiaSpv(AvbdGlobalVolumePoolSpv pool, AvbdVolumeActorDescSpv act, float invDt2, uint tid, uint dstScalarBase)
{
    const AvbdDf64 cx = avbdVolShLdDf64(dstScalarBase + 2u);
    const AvbdDf64 cy = avbdVolShLdDf64(dstScalarBase + 4u);
    const AvbdDf64 cz = avbdVolShLdDf64(dstScalarBase + 6u);
    AvbdDf64 acc[9];
    for (uint c = 0u; c < 9u; ++c) acc[c] = avbdDf64(0.0f);
    for (uint lv = tid; lv < act.vertexCount; lv += 128u)
    {
        const uint v = act.vertexBase + lv;
        const AvbdDf64 m = avbdDf64Div(avbdDf64(1.0f), avbdDf64(pool.invMass[v]));
        const PxgVec3 x = pool.posCurr[v], xh = pool.posHat[v];
        const AvbdDf64 rx = avbdDf64Sub(avbdDf64(x.x), cx);
        const AvbdDf64 ry = avbdDf64Sub(avbdDf64(x.y), cy);
        const AvbdDf64 rz = avbdDf64Sub(avbdDf64(x.z), cz);
        const AvbdDf64 dx = avbdDf64Sub(avbdDf64(x.x), avbdDf64(xh.x));
        const AvbdDf64 dy = avbdDf64Sub(avbdDf64(x.y), avbdDf64(xh.y));
        const AvbdDf64 dz = avbdDf64Sub(avbdDf64(x.z), avbdDf64(xh.z));
        acc[0] = avbdDf64Add(acc[0], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(ry, ry), avbdDf64Mul(rz, rz))));
        acc[1] = avbdDf64Sub(acc[1], avbdDf64Mul(m, avbdDf64Mul(rx, ry)));
        acc[2] = avbdDf64Sub(acc[2], avbdDf64Mul(m, avbdDf64Mul(rx, rz)));
        acc[3] = avbdDf64Add(acc[3], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(rx, rx), avbdDf64Mul(rz, rz))));
        acc[4] = avbdDf64Sub(acc[4], avbdDf64Mul(m, avbdDf64Mul(ry, rz)));
        acc[5] = avbdDf64Add(acc[5], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(rx, rx), avbdDf64Mul(ry, ry))));
        acc[6] = avbdDf64Add(acc[6], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(ry, dz), avbdDf64Mul(rz, dy))));
        acc[7] = avbdDf64Add(acc[7], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(rz, dx), avbdDf64Mul(rx, dz))));
        acc[8] = avbdDf64Add(acc[8], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(rx, dy), avbdDf64Mul(ry, dx))));
    }
    const uint b9 = tid * 9u;
    for (uint c = 0u; c < 9u; ++c) { gAvbdVolRedHi[b9 + c] = acc[c].hi; gAvbdVolRedLo[b9 + c] = acc[c].lo; }
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            const uint o9 = (tid + s) * 9u;
            for (uint c = 0u; c < 9u; ++c)
            {
                AvbdDf64 va; va.hi = gAvbdVolRedHi[b9 + c]; va.lo = gAvbdVolRedLo[b9 + c];
                AvbdDf64 vb; vb.hi = gAvbdVolRedHi[o9 + c]; vb.lo = gAvbdVolRedLo[o9 + c];
                const AvbdDf64 vr = avbdDf64Add(va, vb);
                gAvbdVolRedHi[b9 + c] = vr.hi; gAvbdVolRedLo[b9 + c] = vr.lo;
            }
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const AvbdDf64 invDt2D = avbdDf64(invDt2);
        for (uint c = 0u; c < 6u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[c]; vc.lo = gAvbdVolRedLo[c];
            avbdVolShStDf64(dstScalarBase + 14u + c * 2u, vc);
        }
        for (uint c = 0u; c < 3u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[6u + c]; vc.lo = gAvbdVolRedLo[6u + c];
            avbdVolShStDf64(dstScalarBase + 26u + c * 2u, avbdDf64Mul(vc, invDt2D));
        }
    }
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeMacroBalanceLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint* bodyJointOffsets,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    if (pool.nbActiveActors == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float dt = sharedDesc->dt;
    if (!(dt > 0.0f))
        return;
    const float invDt2 = 1.0f / (dt * dt);
    const uint tid = gtid.x;

    const uint numCoupleRows = (uint64_t(iter.softCouplingRows) != 0ull && uint64_t(iter.softCouplingCounters) != 0ull)
        ? min(iter.softCouplingCounters->numRows, iter.softCouplingCapacity) : 0u;
    const uint numFemRows = (uint64_t(iter.softFemAttachRows) != 0ull && uint64_t(iter.softCouplingCounters) != 0ull)
        ? min(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity) : 0u;

    for (uint actIdx = 0u; actIdx < pool.nbActiveActors; ++actIdx)
    {
        if (pool.actorInvalid[actIdx] != 0u)
            continue;
        const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
        if (act.vertexCount < 4u)
            continue;

        if (tid == 0u)
        {
            gAvbdVolShRowCount = 0u;
            gAvbdVolShFemCount = 0u;
            gAvbdVolShNbDynRbs = 0u;
            gAvbdVolShNbOtherVols = 0u;
            gAvbdVolShHasLowerVol = 0u;
            gAvbdVolShSolvedVvPair = 0u;
        }
        pxgStorageGroupBarrier();

        for (uint i = tid; i < numCoupleRows; i += 128u)
        {
            const AvbdGpuCouplingRow row = iter.softCouplingRows[i];
            if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) ==
                (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) &&
                row.actorSlot == act.slot && row.rho > 0.0f)
            {
                uint pos = 0u;
                InterlockedAdd(gAvbdVolShRowCount, 1u, pos);
                if (pos < 512u) gAvbdVolShRows[pos] = i;
            }
        }
        for (uint i = tid; i < numFemRows; i += 128u)
        {
            const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[i];
            if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) != 0u && fRow.rho > 0.0f)
            {
                const bool s0 = ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == act.slot);
                const bool s1 = ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == act.slot);
                if (s0 != s1)
                {
                    uint pos = 0u;
                    InterlockedAdd(gAvbdVolShFemCount, 1u, pos);
                    if (pos < 128u) gAvbdVolShFemRows[pos] = i;
                }
            }
        }
        pxgStorageGroupBarrier();

        if (gAvbdVolShRowCount == 0u && gAvbdVolShFemCount == 0u)
            continue;

        if (tid == 0u)
        {
            const bool useList = (gAvbdVolShRowCount <= 512u);
            const uint scanLim = useList ? gAvbdVolShRowCount : numCoupleRows;
            for (uint idx = 0u; idx < scanLim && gAvbdVolShNbDynRbs < 4u; ++idx)
            {
                const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
                if (!useList && ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot || !(row.rho > 0.0f)))
                    continue;
                if ((row.flags & AVBD_COUPLE_DYNAMIC_RB) == 0u) continue;
                const uint rb = row.body;
                if (rb == 0u || rb >= iter.numRigidBodies || uint64_t(iter.livePoses) == 0ull || uint64_t(iter.bodiesPrimal) == 0ull)
                    continue;
                if (iter.livePoses[rb].isDynamic == 0u || !(iter.bodiesPrimal[rb].massInvH2 > 0.0f)) continue;
                if (uint64_t(bodyJointOffsets) != 0ull && bodyJointOffsets[rb + 1u] != bodyJointOffsets[rb]) continue;
                bool dup = false;
                for (uint d = 0u; d < gAvbdVolShNbDynRbs; ++d) if (gAvbdVolShDynRbs[d] == rb) { dup = true; break; }
                if (!dup) { gAvbdVolShDynRbs[gAvbdVolShNbDynRbs] = rb; gAvbdVolShNbDynRbs += 1u; }
            }
            const bool useFemListScan = (gAvbdVolShFemCount <= 128u);
            const uint femScanLim = useFemListScan ? gAvbdVolShFemCount : numFemRows;
            for (uint idx = 0u; idx < femScanLim; ++idx)
            {
                const uint fIdx = useFemListScan ? gAvbdVolShFemRows[idx] : idx;
                const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[fIdx];
                if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(fRow.rho > 0.0f)) continue;
                if ((fRow.flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) != (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) continue;
                uint oSlot = PXG_MAX_U32;
                if (fRow.actor0 == act.slot && fRow.actor1 != act.slot) oSlot = fRow.actor1;
                else if (fRow.actor1 == act.slot && fRow.actor0 != act.slot) oSlot = fRow.actor0;
                if (oSlot == PXG_MAX_U32 || uint64_t(pool.slotToActive) == 0ull || oSlot >= pool.numSoftBodySlots) continue;
                const uint oAct = pool.slotToActive[oSlot];
                if (oAct >= pool.nbActiveActors || oAct == actIdx || pool.actorInvalid[oAct] != 0u) continue;
                if (oAct < actIdx) { gAvbdVolShHasLowerVol = 1u; continue; }
                if (gAvbdVolShNbOtherVols < 4u)
                {
                    bool dup = false;
                    for (uint d = 0u; d < gAvbdVolShNbOtherVols; ++d) if (gAvbdVolShOtherVols[d] == oAct) { dup = true; break; }
                    if (!dup) { gAvbdVolShOtherVols[gAvbdVolShNbOtherVols] = oAct; gAvbdVolShNbOtherVols += 1u; }
                }
            }
        }
        pxgStorageGroupBarrier();

        // 1b) Coupled 12-DOF Volume-Volume macro-balance.
        for (uint vp = 0u; vp < gAvbdVolShNbOtherVols; ++vp)
        {
            const uint oActIdx = gAvbdVolShOtherVols[vp];
            const AvbdVolumeActorDescSpv oAct = pool.actors[oActIdx];
            if (oAct.vertexCount < 4u) continue;
            if (!avbdVolMacroReduceComSpv(pool, act, tid, 0u)) break;
            if (!avbdVolMacroReduceComSpv(pool, oAct, tid, 32u)) continue;
            if (tid == 0u) { gAvbdVolShOtherRowCount = 0u; gAvbdVolShOtherFemCount = 0u; }
            avbdVolMacroReduceInertiaSpv(pool, act, invDt2, tid, 0u);
            avbdVolMacroReduceInertiaSpv(pool, oAct, invDt2, tid, 32u);

            for (uint i = tid; i < numCoupleRows; i += 128u)
            {
                const AvbdGpuCouplingRow row = iter.softCouplingRows[i];
                if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) &&
                    row.actorSlot == oAct.slot && row.rho > 0.0f)
                {
                    uint pos = 0u; InterlockedAdd(gAvbdVolShOtherRowCount, 1u, pos);
                    if (pos < 256u) gAvbdVolShOtherRows[pos] = i;
                }
            }
            for (uint i = tid; i < numFemRows; i += 128u)
            {
                const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[i];
                if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) != 0u && fRow.rho > 0.0f)
                {
                    const bool s0 = ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u) && (fRow.actor0 == oAct.slot);
                    const bool s1 = ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u) && (fRow.actor1 == oAct.slot);
                    if (s0 != s1)
                    {
                        uint pos = 0u; InterlockedAdd(gAvbdVolShOtherFemCount, 1u, pos);
                        if (pos < 128u) gAvbdVolShOtherFemRows[pos] = i;
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (tid == 0u)
            {
                for (uint k = 0u; k < 12u; ++k) gAvbdVolShScalars[64u + k] = 0.0f;
                gAvbdVolShScalars[76u] = 0.0f;
                const PxgVec3 comAF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
                const PxgVec3 comBF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(34u)), avbdDf64ToFloat(avbdVolShLdDf64(36u)), avbdDf64ToFloat(avbdVolShLdDf64(38u)));
                const PxgTransform idt = avbdTransformIdentity();
                const float mAInv = avbdDf64ToFloat(avbdVolShLdDf64(0u)) * invDt2;
                const float mBInv = avbdDf64ToFloat(avbdVolShLdDf64(32u)) * invDt2;

                float H12[144]; for (uint z = 0u; z < 144u; ++z) H12[z] = 0.0f;
                float rhs12[12]; for (uint z = 0u; z < 12u; ++z) rhs12[z] = 0.0f;
                H12[0 * 12 + 0] = mAInv; H12[1 * 12 + 1] = mAInv; H12[2 * 12 + 2] = mAInv;
                H12[3 * 12 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                H12[3 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                H12[3 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                H12[4 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                H12[4 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                H12[5 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                rhs12[0] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                rhs12[1] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                rhs12[2] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                rhs12[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                rhs12[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                rhs12[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                H12[6 * 12 + 6] = mBInv; H12[7 * 12 + 7] = mBInv; H12[8 * 12 + 8] = mBInv;
                H12[9 * 12 + 9] = avbdDf64ToFloat(avbdVolShLdDf64(46u)) * invDt2;
                H12[9 * 12 + 10] = avbdDf64ToFloat(avbdVolShLdDf64(48u)) * invDt2;
                H12[9 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(50u)) * invDt2;
                H12[10 * 12 + 10] = avbdDf64ToFloat(avbdVolShLdDf64(52u)) * invDt2;
                H12[10 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(54u)) * invDt2;
                H12[11 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(56u)) * invDt2;
                rhs12[6] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(34u), avbdVolShLdDf64(40u)));
                rhs12[7] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(36u), avbdVolShLdDf64(42u)));
                rhs12[8] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(38u), avbdVolShLdDf64(44u)));
                rhs12[9] = -avbdDf64ToFloat(avbdVolShLdDf64(58u));
                rhs12[10] = -avbdDf64ToFloat(avbdVolShLdDf64(60u));
                rhs12[11] = -avbdDf64ToFloat(avbdVolShLdDf64(62u));

                const bool useListA = (gAvbdVolShRowCount <= 512u);
                const uint scanLimA = useListA ? gAvbdVolShRowCount : numCoupleRows;
                for (uint idx = 0u; idx < scanLimA; ++idx)
                {
                    const uint rIdx = useListA ? gAvbdVolShRows[idx] : idx;
                    const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
                    if (!useListA && ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot)) continue;
                    avbdVolAccumCouplingMacro12Spv(pool, iter, row, comAF, 0u, idt, H12, rhs12);
                }
                const bool useFemA = (gAvbdVolShFemCount <= 128u);
                const uint femLimA = useFemA ? gAvbdVolShFemCount : numFemRows;
                for (uint idx = 0u; idx < femLimA; ++idx)
                {
                    const uint fIdx = useFemA ? gAvbdVolShFemRows[idx] : idx;
                    avbdVolAccumFemMacro12Spv(pool, iter.softFemAttachRows[fIdx], act.slot, comAF, H12, rhs12, oAct.slot, comBF);
                }

                float H6B[36]; for (uint z = 0u; z < 36u; ++z) H6B[z] = 0.0f;
                float rhs6B[6]; for (uint z = 0u; z < 6u; ++z) rhs6B[z] = 0.0f;
                const bool useListB = (gAvbdVolShOtherRowCount <= 256u);
                const uint scanLimB = useListB ? gAvbdVolShOtherRowCount : numCoupleRows;
                for (uint idx = 0u; idx < scanLimB; ++idx)
                {
                    const uint rIdx = useListB ? gAvbdVolShOtherRows[idx] : idx;
                    const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
                    if (!useListB && ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || row.actorSlot != oAct.slot)) continue;
                    avbdVolAccumCouplingMacro6Spv(pool, iter, row, comBF, H6B, rhs6B);
                }
                const bool useFemB = (gAvbdVolShOtherFemCount <= 128u);
                const uint femLimB = useFemB ? gAvbdVolShOtherFemCount : numFemRows;
                for (uint idx = 0u; idx < femLimB; ++idx)
                {
                    const uint fIdx = useFemB ? gAvbdVolShOtherFemRows[idx] : idx;
                    const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[fIdx];
                    if (((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u && fRow.actor0 == act.slot) ||
                        ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u && fRow.actor1 == act.slot)) continue;
                    avbdVolAccumFemMacro6Spv(pool, fRow, oAct.slot, comBF, H6B, rhs6B);
                }
                for (uint a = 0u; a < 6u; ++a)
                {
                    rhs12[6u + a] += rhs6B[a];
                    for (uint c = a; c < 6u; ++c)
                        H12[(6u + a) * 12u + (6u + c)] += H6B[a * 6u + c];
                }

                float dx12[12];
                if (avbdVolSolveLdlt12(H12, rhs12, 0u, dx12))
                {
                    PxgVec3 dcA = pxgVec3(dx12[0], dx12[1], dx12[2]);
                    PxgVec3 dthA = pxgVec3(dx12[3], dx12[4], dx12[5]);
                    PxgVec3 dcB = pxgVec3(dx12[6], dx12[7], dx12[8]);
                    PxgVec3 dthB = pxgVec3(dx12[9], dx12[10], dx12[11]);
                    const float maxAng = max(sqrt(pxgDot(dthA, dthA)), sqrt(pxgDot(dthB, dthB)));
                    if (maxAng > 0.35f)
                    {
                        const float sc = 0.35f / maxAng;
                        dcA = dcA * sc; dthA = dthA * sc; dcB = dcB * sc; dthB = dthB * sc;
                    }
                    if (pxgDot(dcA, dcA) + pxgDot(dthA, dthA) + pxgDot(dcB, dcB) + pxgDot(dthB, dthB) > 1.0e-18f)
                    {
                        gAvbdVolShScalars[64] = dcA.x; gAvbdVolShScalars[65] = dcA.y; gAvbdVolShScalars[66] = dcA.z;
                        gAvbdVolShScalars[67] = dthA.x; gAvbdVolShScalars[68] = dthA.y; gAvbdVolShScalars[69] = dthA.z;
                        gAvbdVolShScalars[70] = dcB.x; gAvbdVolShScalars[71] = dcB.y; gAvbdVolShScalars[72] = dcB.z;
                        gAvbdVolShScalars[73] = dthB.x; gAvbdVolShScalars[74] = dthB.y; gAvbdVolShScalars[75] = dthB.z;
                        gAvbdVolShScalars[76] = 1.0f;
                    }
                }
                gAvbdVolShSolvedVvPair = 1u;
            }
            pxgStorageGroupBarrier();

            if (!(gAvbdVolShScalars[76] > 0.0f)) continue;

            const PxgVec3 comAF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
            const PxgVec3 comBF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(34u)), avbdDf64ToFloat(avbdVolShLdDf64(36u)), avbdDf64ToFloat(avbdVolShLdDf64(38u)));
            const PxgVec3 dcA = pxgVec3(gAvbdVolShScalars[64], gAvbdVolShScalars[65], gAvbdVolShScalars[66]);
            const PxgVec3 dthA = pxgVec3(gAvbdVolShScalars[67], gAvbdVolShScalars[68], gAvbdVolShScalars[69]);
            const PxgVec3 dcB = pxgVec3(gAvbdVolShScalars[70], gAvbdVolShScalars[71], gAvbdVolShScalars[72]);
            const PxgVec3 dthB = pxgVec3(gAvbdVolShScalars[73], gAvbdVolShScalars[74], gAvbdVolShScalars[75]);
            float acceptAlpha = 0.0f;
            float candAlpha = gAvbdVolShScalars[76];
            for (uint ls = 0u; ls < 5u; ++ls)
            {
                if (tid == 0u) gAvbdVolShPathBad = 0u;
                pxgStorageGroupBarrier();
                const PxgVec3 stepDcA = dcA * candAlpha;
                const PxgQuat stepQA = avbdVolMacroExpQuat(dthA * candAlpha);
                for (uint lt = tid; lt < act.tetCount; lt += 128u)
                {
                    const AvbdNodalVolumeElementSpv e = pool.elements[act.tetBase + lt];
                    const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
                    if (!avbdVolPath(e.shape[0], e.shape[1], e.shape[2],
                        pool.posStart[n0], pool.posStart[n1], pool.posStart[n2], pool.posStart[n3],
                        comAF + stepDcA + pxgQuatRotate(stepQA, pool.posCurr[n0] - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pool.posCurr[n1] - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pool.posCurr[n2] - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pool.posCurr[n3] - comAF)))
                    { uint oldV = 0u; InterlockedExchange(gAvbdVolShPathBad, 1u, oldV); break; }
                }
                const PxgVec3 stepDcB = dcB * candAlpha;
                const PxgQuat stepQB = avbdVolMacroExpQuat(dthB * candAlpha);
                for (uint lt = tid; lt < oAct.tetCount; lt += 128u)
                {
                    const AvbdNodalVolumeElementSpv e = pool.elements[oAct.tetBase + lt];
                    const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
                    if (!avbdVolPath(e.shape[0], e.shape[1], e.shape[2],
                        pool.posStart[n0], pool.posStart[n1], pool.posStart[n2], pool.posStart[n3],
                        comBF + stepDcB + pxgQuatRotate(stepQB, pool.posCurr[n0] - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pool.posCurr[n1] - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pool.posCurr[n2] - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pool.posCurr[n3] - comBF)))
                    { uint oldV = 0u; InterlockedExchange(gAvbdVolShPathBad, 1u, oldV); break; }
                }
                pxgStorageGroupBarrier();
                if (gAvbdVolShPathBad == 0u) { acceptAlpha = candAlpha; break; }
                candAlpha *= 0.5f;
            }
            if (acceptAlpha > 0.0f)
            {
                const PxgVec3 stepDcA = dcA * acceptAlpha;
                const PxgQuat stepQA = avbdVolMacroExpQuat(dthA * acceptAlpha);
                for (uint lv = tid; lv < act.vertexCount; lv += 128u)
                {
                    const uint v = act.vertexBase + lv;
                    pool.posCurr[v] = comAF + stepDcA + pxgQuatRotate(stepQA, pool.posCurr[v] - comAF);
                }
                const PxgVec3 stepDcB = dcB * acceptAlpha;
                const PxgQuat stepQB = avbdVolMacroExpQuat(dthB * acceptAlpha);
                for (uint lv = tid; lv < oAct.vertexCount; lv += 128u)
                {
                    const uint v = oAct.vertexBase + lv;
                    pool.posCurr[v] = comBF + stepDcB + pxgQuatRotate(stepQB, pool.posCurr[v] - comBF);
                }
                pxgStorageGroupBarrier();
                if (uint64_t(iter.softFemAttachRows) != 0ull)
                {
                    for (uint fi = tid; fi < numFemRows; fi += 128u)
                    {
                        const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[fi];
                        if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                        if ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u && (fRow.actor0 == act.slot || fRow.actor0 == oAct.slot))
                        {
                            PxgVec3 p0 = pxgVec3Zero();
                            for (uint m = 0u; m < fRow.arity0; ++m) p0 = p0 + pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
                            iter.softFemAttachRows[fi].p0 = p0;
                        }
                        if ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u && (fRow.actor1 == act.slot || fRow.actor1 == oAct.slot))
                        {
                            PxgVec3 p1 = pxgVec3Zero();
                            for (uint m = 0u; m < fRow.arity1; ++m) p1 = p1 + pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
                            iter.softFemAttachRows[fi].p1 = p1;
                        }
                    }
                    pxgStorageGroupBarrier();
                }
            }
        }

        if (gAvbdVolShNbDynRbs == 0u && (gAvbdVolShSolvedVvPair != 0u || gAvbdVolShHasLowerVol != 0u))
            continue;

        const uint nbPasses = (gAvbdVolShNbDynRbs > 0u) ? gAvbdVolShNbDynRbs : 1u;
        for (uint pass = 0u; pass < nbPasses; ++pass)
        {
            if (!avbdVolMacroReduceComSpv(pool, act, tid, 0u))
                break;
            avbdVolMacroReduceInertiaSpv(pool, act, invDt2, tid, 0u);

            const uint targetRb = (gAvbdVolShNbDynRbs > 0u) ? gAvbdVolShDynRbs[pass] : 0u;
            if (tid == 0u)
            {
                for (uint k = 0u; k < 12u; ++k) gAvbdVolShScalars[64u + k] = 0.0f;
                gAvbdVolShScalars[76u] = 0.0f;
                const PxgVec3 comF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
                const float mInvDt2 = avbdDf64ToFloat(avbdVolShLdDf64(0u)) * invDt2;
                const bool useList = (gAvbdVolShRowCount <= 512u);
                const uint scanLim = useList ? gAvbdVolShRowCount : numCoupleRows;
                const bool useFemList = (gAvbdVolShFemCount <= 128u);
                const uint femLim = useFemList ? gAvbdVolShFemCount : numFemRows;

                if (targetRb == 0u)
                {
                    float H6[36]; for (uint z = 0u; z < 36u; ++z) H6[z] = 0.0f;
                    float rhs6[6];
                    H6[0 * 6 + 0] = mInvDt2; H6[1 * 6 + 1] = mInvDt2; H6[2 * 6 + 2] = mInvDt2;
                    H6[3 * 6 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                    H6[3 * 6 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                    H6[3 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                    H6[4 * 6 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                    H6[4 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                    H6[5 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                    rhs6[0] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                    rhs6[1] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                    rhs6[2] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                    rhs6[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                    rhs6[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                    rhs6[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                    for (uint idx = 0u; idx < scanLim; ++idx)
                    {
                        const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                        const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
                        if (!useList && ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot)) continue;
                        avbdVolAccumCouplingMacro6Spv(pool, iter, row, comF, H6, rhs6);
                    }
                    for (uint idx = 0u; idx < femLim; ++idx)
                    {
                        const uint fIdx = useFemList ? gAvbdVolShFemRows[idx] : idx;
                        avbdVolAccumFemMacro6Spv(pool, iter.softFemAttachRows[fIdx], act.slot, comF, H6, rhs6);
                    }
                    float dx6[6];
                    if (avbdVolSolveLdlt6(H6, rhs6, dx6))
                    {
                        PxgVec3 dcS = pxgVec3(dx6[0], dx6[1], dx6[2]);
                        PxgVec3 dthS = pxgVec3(dx6[3], dx6[4], dx6[5]);
                        const float angMag = sqrt(pxgDot(dthS, dthS));
                        if (angMag > 0.35f) { const float sc = 0.35f / angMag; dcS = dcS * sc; dthS = dthS * sc; }
                        if (pxgDot(dcS, dcS) + pxgDot(dthS, dthS) > 1.0e-18f)
                        {
                            gAvbdVolShScalars[64] = dcS.x; gAvbdVolShScalars[65] = dcS.y; gAvbdVolShScalars[66] = dcS.z;
                            gAvbdVolShScalars[67] = dthS.x; gAvbdVolShScalars[68] = dthS.y; gAvbdVolShScalars[69] = dthS.z;
                            gAvbdVolShScalars[76] = 1.0f;
                        }
                    }
                }
                else
                {
                    const AvbdGpuBodyPrimal bp = iter.bodiesPrimal[targetRb];
                    const AvbdGpuLivePose lp = iter.livePoses[targetRb];
                    PxgTransform poseR; poseR.p = lp.p; poseR.q = lp.q;

                    float H12[144]; for (uint z = 0u; z < 144u; ++z) H12[z] = 0.0f;
                    float rhs12[12]; for (uint z = 0u; z < 12u; ++z) rhs12[z] = 0.0f;
                    H12[0 * 12 + 0] = mInvDt2; H12[1 * 12 + 1] = mInvDt2; H12[2 * 12 + 2] = mInvDt2;
                    H12[3 * 12 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                    H12[3 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                    H12[3 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                    H12[4 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                    H12[4 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                    H12[5 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                    rhs12[0] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                    rhs12[1] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                    rhs12[2] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                    rhs12[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                    rhs12[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                    rhs12[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                    const float rbM = bp.massInvH2;
                    H12[6 * 12 + 6] = rbM; H12[7 * 12 + 7] = rbM; H12[8 * 12 + 8] = rbM;
                    rhs12[6] = -rbM * (lp.p.x - bp.target.x);
                    rhs12[7] = -rbM * (lp.p.y - bp.target.y);
                    rhs12[8] = -rbM * (lp.p.z - bp.target.z);

                    const PxgMat33 inertiaR = pxgMat33(
                        pxgVec3(bp.i00, bp.i01, bp.i02),
                        pxgVec3(bp.i01, bp.i11, bp.i12),
                        pxgVec3(bp.i02, bp.i12, bp.i22));
                    const AvbdEmbedRotPotential rotPotR = avbdEmbedRotationInertialPotential(bp.rotationTarget, lp.q, inertiaR);
                    H12[9 * 12 + 9] = rotPotR.gn00; H12[9 * 12 + 10] = rotPotR.gn01; H12[9 * 12 + 11] = rotPotR.gn02;
                    H12[10 * 12 + 10] = rotPotR.gn11; H12[10 * 12 + 11] = rotPotR.gn12; H12[11 * 12 + 11] = rotPotR.gn22;
                    rhs12[9] = -rotPotR.gradient.x; rhs12[10] = -rotPotR.gradient.y; rhs12[11] = -rotPotR.gradient.z;

                    if (uint64_t(iter.bodyRowCounts) != 0ull && uint64_t(iter.bodyOffsets) != 0ull &&
                        uint64_t(iter.bodyRowIndices) != 0ull && uint64_t(iter.rowsPrimal) != 0ull && uint64_t(iter.duals) != 0ull)
                    {
                        const uint rc = iter.bodyRowCounts[targetRb];
                        if (rc > 0u)
                        {
                            float hRb[21]; for (uint z = 0u; z < 21u; ++z) hRb[z] = 0.0f;
                            float rhsRb[6]; for (uint z = 0u; z < 6u; ++z) rhsRb[z] = 0.0f;
                            const uint cBegin = iter.bodyOffsets[targetRb];
                            for (uint slot = 0u; slot < rc; ++slot)
                                avbdAccumPrimalContactRowSpv(targetRb, poseR, iter.livePoses, &sharedDesc->iterativeData, iter.bodyRowIndices[cBegin + slot], hRb, rhsRb);
                            for (uint a = 0u; a < 6u; ++a)
                            {
                                rhs12[6u + a] += rhsRb[a];
                                for (uint c = a; c < 6u; ++c)
                                    H12[(6u + a) * 12u + (6u + c)] += hRb[avbdSymIdx(a, c)];
                            }
                        }
                    }

                    if (uint64_t(iter.softCouplingCounts) != 0ull && uint64_t(iter.softCouplingOffsets) != 0ull && uint64_t(iter.softCouplingRowIds) != 0ull)
                    {
                        const uint sCnt = iter.softCouplingCounts[targetRb];
                        const uint sBegin = iter.softCouplingOffsets[targetRb];
                        float hOther[21]; for (uint z = 0u; z < 21u; ++z) hOther[z] = 0.0f;
                        float rhsOther[6]; for (uint z = 0u; z < 6u; ++z) rhsOther[z] = 0.0f;
                        bool anyOther = false;
                        for (uint slot = 0u; slot < sCnt; ++slot)
                        {
                            const AvbdGpuCouplingRow oRow = iter.softCouplingRows[iter.softCouplingRowIds[sBegin + slot]];
                            if ((oRow.flags & AVBD_COUPLE_ACTIVE) == 0u || !(oRow.rho > 0.0f)) continue;
                            if ((oRow.flags & AVBD_COUPLE_IS_VOLUME) != 0u && oRow.actorSlot == act.slot) continue;
                            anyOther = true;
                            const PxgVec3 rArm = pxgQuatRotate(poseR.q, oRow.localAnchor);
                            if ((oRow.flags & AVBD_COUPLE_CONTACT) != 0u)
                            {
                                const PxgVec3 n = oRow.normal;
                                const PxgVec3 delta = (oRow.femPoint - oRow.femStartPoint) - ((poseR.p + rArm) - oRow.startAnchor);
                                const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(oRow, n, delta);
                                const PxgVec3 tau = pxgCross(rArm, ev.force);
                                rhsOther[0] += ev.force.x; rhsOther[1] += ev.force.y; rhsOther[2] += ev.force.z;
                                rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
                                if (ev.sn > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, n, rArm, ev.sn);
                                if (ev.st0 > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, ev.tAxis0, rArm, ev.st0);
                                if (ev.st1 > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, ev.tAxis1, rArm, ev.st1);
                            }
                            else
                            {
                                const PxgVec3 f = oRow.dual + (oRow.femPoint - (poseR.p + rArm)) * oRow.rho;
                                const PxgVec3 tau = pxgCross(rArm, f);
                                rhsOther[0] += f.x; rhsOther[1] += f.y; rhsOther[2] += f.z;
                                rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(1.0f, 0.0f, 0.0f), rArm, oRow.rho);
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(0.0f, 1.0f, 0.0f), rArm, oRow.rho);
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(0.0f, 0.0f, 1.0f), rArm, oRow.rho);
                            }
                        }
                        if (anyOther)
                        {
                            for (uint a = 0u; a < 6u; ++a)
                            {
                                rhs12[6u + a] += rhsOther[a];
                                for (uint c = a; c < 6u; ++c)
                                    H12[(6u + a) * 12u + (6u + c)] += hOther[avbdSymIdx(a, c)];
                            }
                        }
                    }

                    for (uint idx = 0u; idx < scanLim; ++idx)
                    {
                        const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                        const AvbdGpuCouplingRow row = iter.softCouplingRows[rIdx];
                        if (!useList && ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || row.actorSlot != act.slot)) continue;
                        avbdVolAccumCouplingMacro12Spv(pool, iter, row, comF, targetRb, poseR, H12, rhs12);
                    }
                    for (uint idx = 0u; idx < femLim; ++idx)
                    {
                        const uint fIdx = useFemList ? gAvbdVolShFemRows[idx] : idx;
                        avbdVolAccumFemMacro12Spv(pool, iter.softFemAttachRows[fIdx], act.slot, comF, H12, rhs12, PXG_MAX_U32, pxgVec3Zero());
                    }

                    float dx12[12];
                    if (avbdVolSolveLdlt12(H12, rhs12, bp.lockFlags & 0x3Fu, dx12))
                    {
                        PxgVec3 dcS = pxgVec3(dx12[0], dx12[1], dx12[2]);
                        PxgVec3 dthS = pxgVec3(dx12[3], dx12[4], dx12[5]);
                        PxgVec3 dpR = pxgVec3(dx12[6], dx12[7], dx12[8]);
                        PxgVec3 dthR = pxgVec3(dx12[9], dx12[10], dx12[11]);
                        const float maxAng = max(sqrt(pxgDot(dthS, dthS)), sqrt(pxgDot(dthR, dthR)));
                        float stepSc = 1.0f;
                        if (maxAng > 0.35f) stepSc = min(stepSc, 0.35f / maxAng);
                        const float linR = sqrt(pxgDot(dpR, dpR));
                        if (linR > 0.50f) stepSc = min(stepSc, 0.50f / linR);
                        if (stepSc < 1.0f) { dcS = dcS * stepSc; dthS = dthS * stepSc; dpR = dpR * stepSc; dthR = dthR * stepSc; }
                        if (pxgDot(dcS, dcS) + pxgDot(dthS, dthS) + pxgDot(dpR, dpR) + pxgDot(dthR, dthR) > 1.0e-18f)
                        {
                            gAvbdVolShScalars[64] = dcS.x; gAvbdVolShScalars[65] = dcS.y; gAvbdVolShScalars[66] = dcS.z;
                            gAvbdVolShScalars[67] = dthS.x; gAvbdVolShScalars[68] = dthS.y; gAvbdVolShScalars[69] = dthS.z;
                            gAvbdVolShScalars[70] = dpR.x; gAvbdVolShScalars[71] = dpR.y; gAvbdVolShScalars[72] = dpR.z;
                            gAvbdVolShScalars[73] = dthR.x; gAvbdVolShScalars[74] = dthR.y; gAvbdVolShScalars[75] = dthR.z;
                            gAvbdVolShScalars[76] = 1.0f;
                        }
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (!(gAvbdVolShScalars[76] > 0.0f)) continue;

            const PxgVec3 comF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
            const PxgVec3 dcS = pxgVec3(gAvbdVolShScalars[64], gAvbdVolShScalars[65], gAvbdVolShScalars[66]);
            const PxgVec3 dthS = pxgVec3(gAvbdVolShScalars[67], gAvbdVolShScalars[68], gAvbdVolShScalars[69]);
            const PxgVec3 dpR = pxgVec3(gAvbdVolShScalars[70], gAvbdVolShScalars[71], gAvbdVolShScalars[72]);
            const PxgVec3 dthR = pxgVec3(gAvbdVolShScalars[73], gAvbdVolShScalars[74], gAvbdVolShScalars[75]);
            float acceptAlpha = 0.0f;
            float candAlpha = gAvbdVolShScalars[76];
            for (uint ls = 0u; ls < 5u; ++ls)
            {
                if (tid == 0u) gAvbdVolShPathBad = 0u;
                pxgStorageGroupBarrier();
                const PxgVec3 stepDc = dcS * candAlpha;
                const PxgQuat stepQ = avbdVolMacroExpQuat(dthS * candAlpha);
                for (uint lt = tid; lt < act.tetCount; lt += 128u)
                {
                    const AvbdNodalVolumeElementSpv e = pool.elements[act.tetBase + lt];
                    const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
                    if (!avbdVolPath(e.shape[0], e.shape[1], e.shape[2],
                        pool.posStart[n0], pool.posStart[n1], pool.posStart[n2], pool.posStart[n3],
                        comF + stepDc + pxgQuatRotate(stepQ, pool.posCurr[n0] - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pool.posCurr[n1] - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pool.posCurr[n2] - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pool.posCurr[n3] - comF)))
                    { uint oldV = 0u; InterlockedExchange(gAvbdVolShPathBad, 1u, oldV); break; }
                }
                pxgStorageGroupBarrier();
                if (gAvbdVolShPathBad == 0u) { acceptAlpha = candAlpha; break; }
                candAlpha *= 0.5f;
            }
            if (acceptAlpha > 0.0f)
            {
                const PxgVec3 stepDc = dcS * acceptAlpha;
                const PxgQuat stepQ = avbdVolMacroExpQuat(dthS * acceptAlpha);
                for (uint lv = tid; lv < act.vertexCount; lv += 128u)
                {
                    const uint v = act.vertexBase + lv;
                    pool.posCurr[v] = comF + stepDc + pxgQuatRotate(stepQ, pool.posCurr[v] - comF);
                }
                if (tid == 0u && targetRb != 0u)
                {
                    PxgTransform poseR; poseR.p = iter.livePoses[targetRb].p; poseR.q = iter.livePoses[targetRb].q;
                    avbdEmbedApplyDelta(poseR, dpR * acceptAlpha, dthR * acceptAlpha);
                    if (avbdTransformIsFinite(poseR))
                    {
                        iter.livePoses[targetRb].p = poseR.p;
                        iter.livePoses[targetRb].q = poseR.q;
                    }
                }
                pxgStorageGroupBarrier();
                if (gAvbdVolShFemCount > 0u && uint64_t(iter.softFemAttachRows) != 0ull)
                {
                    const bool useFemListWrite = (gAvbdVolShFemCount <= 128u);
                    const uint fLim = useFemListWrite ? gAvbdVolShFemCount : numFemRows;
                    for (uint fi = tid; fi < fLim; fi += 128u)
                    {
                        const uint fIdx = useFemListWrite ? gAvbdVolShFemRows[fi] : fi;
                        const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[fIdx];
                        if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                        if ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u && fRow.actor0 == act.slot)
                        {
                            PxgVec3 p0 = pxgVec3Zero();
                            for (uint m = 0u; m < fRow.arity0; ++m) p0 = p0 + pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
                            iter.softFemAttachRows[fIdx].p0 = p0;
                        }
                        if ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u && fRow.actor1 == act.slot)
                        {
                            PxgVec3 p1 = pxgVec3Zero();
                            for (uint m = 0u; m < fRow.arity1; ++m) p1 = p1 + pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
                            iter.softFemAttachRows[fIdx].p1 = p1;
                        }
                    }
                    pxgStorageGroupBarrier();
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumePrimalColorLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    if (colorIdx >= pool.nbColors)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float dt = sharedDesc->dt;
    const uint begin = pool.globalColorOffsets[colorIdx];
    const uint end = pool.globalColorOffsets[colorIdx + 1u];
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint i = begin + tid; i < end; i += stride)
        avbdVolSolveVertex3x3Spv(pool, iter, pool.globalColorOrder[i], dt);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumePrimalFusedLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint sweeps,
    uint parity,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    if (pool.nbActiveActors == 0u || pool.nbColors == 0u)
        return;
    const AvbdIterativeSolveData iter = sharedDesc->iterativeData;
    const float dt = sharedDesc->dt;
    const uint tid = gtid.x;

    for (uint sw = 0u; sw < sweeps; ++sw)
    {
        if (uint64_t(iter.softFemAttachRows) != 0ull && uint64_t(iter.softCouplingCounters) != 0ull)
        {
            const uint numFem = min(iter.softCouplingCounters->numFemAttachRows, iter.softFemAttachCapacity);
            for (uint a = tid; a < numFem; a += 256u)
            {
                const AvbdGpuFemAttachRow fRow = iter.softFemAttachRows[a];
                if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                if ((fRow.flags & AVBD_FEM_ATT_VOL0) != 0u)
                {
                    PxgVec3 p0 = pxgVec3Zero();
                    for (uint m = 0u; m < fRow.arity0; ++m) p0 = p0 + pool.posCurr[fRow.nodes0[m]] * fRow.weights0[m];
                    iter.softFemAttachRows[a].p0 = p0;
                }
                if ((fRow.flags & AVBD_FEM_ATT_VOL1) != 0u)
                {
                    PxgVec3 p1 = pxgVec3Zero();
                    for (uint m = 0u; m < fRow.arity1; ++m) p1 = p1 + pool.posCurr[fRow.nodes1[m]] * fRow.weights1[m];
                    iter.softFemAttachRows[a].p1 = p1;
                }
            }
            pxgStorageGroupBarrier();
        }
        const bool rev = (((sw + parity) & 1u) != 0u);
        for (uint ci = 0u; ci < pool.nbColors; ++ci)
        {
            const uint c = rev ? (pool.nbColors - 1u - ci) : ci;
            const uint begin = pool.globalColorOffsets[c];
            const uint end = pool.globalColorOffsets[c + 1u];
            for (uint i = begin + tid; i < end; i += 256u)
                avbdVolSolveVertex3x3Spv(pool, iter, pool.globalColorOrder[i], dt);
            pxgStorageGroupBarrier();
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeCertifyTetsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint k = tid; k < pool.totalTets; k += stride)
    {
        const uint actIdx = pool.tetActor[k];
        if (pool.actorInvalid[actIdx] != 0u)
            continue;
        const AvbdNodalVolumeElementSpv e = pool.elements[k];
        const uint n0 = e.nodes[0], n1 = e.nodes[1], n2 = e.nodes[2], n3 = e.nodes[3];
        if (!avbdVolPath(e.shape[0], e.shape[1], e.shape[2],
            pool.posStart[n0], pool.posStart[n1], pool.posStart[n2], pool.posStart[n3],
            pool.posCurr[n0], pool.posCurr[n1], pool.posCurr[n2], pool.posCurr[n3]))
            pxgAtomicOr(&pool.actorInvalid[actIdx], 8u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumePublishVertsLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint8_t* softBodies,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const float invDt = sharedDesc->invDtF32;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint a = tid; a < pool.nbActiveActors; a += stride)
    {
        const uint inv = pool.actorInvalid[a];
        if (inv != 0u)
        {
            if (uint64_t(pool.failure) != 0ull)
                pxgAtomicOr(pool.failure, inv);
            pxgAtomicOr(&sharedDesc->iterativeData.counters->words[AVBD_CTR_INVALID], 2u);
        }
    }

    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pool.vertexActor[v];
        if (pool.actorInvalid[actIdx] != 0u)
            continue;
        const AvbdVolumeActorDescSpv act = pool.actors[actIdx];
        uint8_t* sbPtr = softBodies + uint64_t(act.slot) * 432ull;
        float4* simPosArr = *((float4**)(sbPtr + 96u));
        float4* simVelArr = *((float4**)(sbPtr + 88u));
        const uint localV = pool.vertexLocalId[v];
        const float invM = pool.invMass[v];
        const PxgVec3 x = pool.posCurr[v];
        PxgVec3 vel = (x - pool.posStart[v]) * invDt;
        if (act.maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vel, vel);
            const float limSq = act.maxLinearVelocity * act.maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vel = vel * (act.maxLinearVelocity * rsqrt(vSq));
        }
        simPosArr[localV] = float4(x.x, x.y, x.z, invM);
        simVelArr[localV] = float4(vel.x, vel.y, vel.z, invM);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeSyncCollMeshLaunch(
    AvbdGlobalVolumePoolSpv* poolPtr,
    uint8_t* softBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdGlobalVolumePoolSpv pool = *poolPtr;
    const uint actIdx = gid.x;
    if (actIdx >= pool.nbActiveActors || pool.actorInvalid[actIdx] != 0u)
        return;
    uint8_t* sbPtr = softBodies + uint64_t(pool.actors[actIdx].slot) * 432ull;
    float4* p = *((float4**)(sbPtr + 96u));
    float4* collPos = *((float4**)(sbPtr + 64u));
    uint4* simTetIndices = *((uint4**)(sbPtr + 80u));
    float4* baryArr = *((float4**)(sbPtr + 216u));
    uint* remapArr = *((uint**)(sbPtr + 224u));
    const uint numVerts = avbdSpvLdU32(sbPtr, 364u);
    for (uint i = gtid.x; i < numVerts; i += 256u)
    {
        const uint4 tet = simTetIndices[remapArr[i]];
        const float4 w = baryArr[i];
        const float origW = collPos[i].w;
        const float4 c = p[tet.x] * w.x + p[tet.y] * w.y + p[tet.z] * w.z + p[tet.w] * w.w;
        collPos[i] = float4(c.x, c.y, c.z, origW);
    }
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// ===========================================================================

groupshared Atomic<uint> gAvbdVolShRowCount;
groupshared Atomic<uint> gAvbdVolShFemCount;
groupshared Atomic<uint> gAvbdVolShOtherRowCount;
groupshared Atomic<uint> gAvbdVolShOtherFemCount;
groupshared uint gAvbdVolShNbDynRbs;
groupshared uint gAvbdVolShNbOtherVols;
groupshared uint gAvbdVolShHasLowerVol;
groupshared uint gAvbdVolShSolvedVvPair;
groupshared Atomic<uint> gAvbdVolShPathBad;
groupshared float gAvbdVolShH[144];
groupshared float gAvbdVolShL[144];
groupshared float gAvbdVolShH6[36];
groupshared float gAvbdVolShRhs[12];
groupshared float gAvbdVolShRhs6[6];
groupshared float gAvbdVolShDx[12];

[noinline]
void avbdVolAccumMacroAxis6Sh(PxgVec3 u, PxgVec3 rS, float k)
{
    if (!(k > 0.0f)) return;
    const PxgVec3 wS = pxgCross(rS, u);
    const float j[6] = { u.x, u.y, u.z, wS.x, wS.y, wS.z };
    for (uint a = 0u; a < 6u; ++a)
    {
        const float kJa = k * j[a];
        for (uint c = a; c < 6u; ++c)
            gAvbdVolShH6[a * 6u + c] += kJa * j[c];
    }
}

[noinline]
void avbdVolAccumMacroAxis12Sh(PxgVec3 u, PxgVec3 rS, PxgVec3 rR, float k, bool coupled)
{
    if (!(k > 0.0f)) return;
    const PxgVec3 wS = pxgCross(rS, u);
    if (coupled)
    {
        const PxgVec3 wR = pxgCross(rR, u);
        const float j[12] = {
            u.x, u.y, u.z, wS.x, wS.y, wS.z,
            -u.x, -u.y, -u.z, -wR.x, -wR.y, -wR.z
        };
        for (uint a = 0u; a < 12u; ++a)
        {
            const float kJa = k * j[a];
            for (uint c = a; c < 12u; ++c)
                gAvbdVolShH[a * 12u + c] += kJa * j[c];
        }
    }
    else
    {
        const float j[6] = { u.x, u.y, u.z, wS.x, wS.y, wS.z };
        for (uint a = 0u; a < 6u; ++a)
        {
            const float kJa = k * j[a];
            for (uint c = a; c < 6u; ++c)
                gAvbdVolShH[a * 12u + c] += kJa * j[c];
        }
    }
}

[noinline]
bool avbdVolSolveLdlt6Sh()
{
    for (uint z = 0u; z < 36u; ++z) gAvbdVolShL[z] = 0.0f;
    for (uint z = 0u; z < 6u; ++z) gAvbdVolShDx[z] = 0.0f;
    float D[6];
    float invD[6];
    float t[6];
    for (uint i = 0u; i < 6u; ++i)
    {
        float diag = gAvbdVolShH6[i * 6u + i] + 1.0e-7f;
        for (uint k = 0u; k < i; ++k)
        {
            t[k] = gAvbdVolShL[i * 6u + k] * D[k];
            diag -= gAvbdVolShL[i * 6u + k] * t[k];
        }
        if (diag <= 1.0e-10f) diag = 1.0e-10f;
        D[i] = diag;
        const float invDi = 1.0f / diag;
        invD[i] = invDi;
        for (uint j = i + 1u; j < 6u; ++j)
        {
            float sum = gAvbdVolShH6[i * 6u + j];
            for (uint k = 0u; k < i; ++k)
                sum -= t[k] * gAvbdVolShL[j * 6u + k];
            gAvbdVolShL[j * 6u + i] = sum * invDi;
        }
    }
    float y[6];
    for (uint i = 0u; i < 6u; ++i)
    {
        float sum = gAvbdVolShRhs6[i];
        for (uint k = 0u; k < i; ++k)
            sum -= gAvbdVolShL[i * 6u + k] * y[k];
        y[i] = sum;
    }
    for (int i = 5; i >= 0; --i)
    {
        const uint ui = uint(i);
        float sum = y[ui] * invD[ui];
        for (uint k = ui + 1u; k < 6u; ++k)
            sum -= gAvbdVolShL[k * 6u + ui] * gAvbdVolShDx[k];
        if (!avbdIsFiniteF(sum)) return false;
        gAvbdVolShDx[ui] = sum;
    }
    return true;
}

[noinline]
bool avbdVolSolveLdlt12Sh(uint lockMaskUpper6)
{
    for (uint z = 0u; z < 144u; ++z) gAvbdVolShL[z] = 0.0f;
    for (uint z = 0u; z < 12u; ++z) gAvbdVolShDx[z] = 0.0f;
    if (lockMaskUpper6 != 0u)
    {
        for (uint d = 0u; d < 6u; ++d)
        {
            if ((lockMaskUpper6 & (1u << d)) != 0u)
            {
                const uint idx = 6u + d;
                for (uint j = 0u; j < idx; ++j) gAvbdVolShH[j * 12u + idx] = 0.0f;
                for (uint j = idx + 1u; j < 12u; ++j) gAvbdVolShH[idx * 12u + j] = 0.0f;
                gAvbdVolShH[idx * 12u + idx] = 1.0f;
                gAvbdVolShRhs[idx] = 0.0f;
            }
        }
    }
    float D[12];
    float invD[12];
    float t[12];
    for (uint i = 0u; i < 12u; ++i)
    {
        float diag = gAvbdVolShH[i * 12u + i] + 1.0e-7f;
        for (uint k = 0u; k < i; ++k)
        {
            t[k] = gAvbdVolShL[i * 12u + k] * D[k];
            diag -= gAvbdVolShL[i * 12u + k] * t[k];
        }
        if (diag <= 1.0e-10f) diag = 1.0e-10f;
        D[i] = diag;
        const float invDi = 1.0f / diag;
        invD[i] = invDi;
        for (uint j = i + 1u; j < 12u; ++j)
        {
            float sum = gAvbdVolShH[i * 12u + j];
            for (uint k = 0u; k < i; ++k)
                sum -= t[k] * gAvbdVolShL[j * 12u + k];
            gAvbdVolShL[j * 12u + i] = sum * invDi;
        }
    }
    float y[12];
    for (uint i = 0u; i < 12u; ++i)
    {
        float sum = gAvbdVolShRhs[i];
        for (uint k = 0u; k < i; ++k)
            sum -= gAvbdVolShL[i * 12u + k] * y[k];
        y[i] = sum;
    }
    for (int i = 11; i >= 0; --i)
    {
        const uint ui = uint(i);
        float sum = y[ui] * invD[ui];
        for (uint k = ui + 1u; k < 12u; ++k)
            sum -= gAvbdVolShL[k * 12u + ui] * gAvbdVolShDx[k];
        if (!avbdIsFiniteF(sum)) return false;
        gAvbdVolShDx[ui] = sum;
    }
    return true;
}

struct AvbdVolActorWgsl
{
    PxgVec3 gravity;
    float mu, lambda, linearDamping, elasticityDamping, maxLinearVelocity;
    uint slot, vertexBase, vertexCount, tetBase, tetCount, hasElasticDamp;
};

AvbdVolActorWgsl avbdVolLdActorWgsl(uint base)
{
    AvbdVolActorWgsl a;
    a.gravity = pxgArenaLdVec3(base + 0u);
    a.mu = pxgArenaF(base + 12u);
    a.lambda = pxgArenaF(base + 16u);
    a.linearDamping = pxgArenaF(base + 20u);
    a.elasticityDamping = pxgArenaF(base + 24u);
    a.maxLinearVelocity = pxgArenaF(base + 28u);
    a.slot = pxgArenaU(base + 32u);
    a.vertexBase = pxgArenaU(base + 36u);
    a.vertexCount = pxgArenaU(base + 40u);
    a.tetBase = pxgArenaU(base + 44u);
    a.tetCount = pxgArenaU(base + 48u);
    a.hasElasticDamp = pxgArenaU(base + 52u);
    return a;
}

struct AvbdVolPoolWgsl
{
    uint elements, tetActor, vertexTetOffsets, vertexTetRefs;
    uint vertexActor, vertexLocalId, globalColorOrder, globalColorOffsets;
    uint actors, slotToActive;
    uint posStart, posCurr, posHat, invMass, vertStiff;
    uint coupleHeads, femAttachHeads, tetMinJ, startMetrics;
    uint actorInvalid, actorHatBad, failure;
    uint totalVerts, totalTets, nbColors, nbActiveActors, numSoftBodySlots, numRigidBodies;
    uint solverIndices;
    uint npInfo, npPoints, npNormals, npBary, npRigidMat, npVolMat;
    uint npRigidMatCount, npVolMatCount, npCapacity;
    uint rigidContacts, volumeContacts;
    uint rawAttach, activeAttachIds, nbRigidAttach, particleFemLoads;
};

AvbdVolPoolWgsl avbdVolLdPoolWgsl(uint p)
{
    AvbdVolPoolWgsl o;
    o.elements = pxgArenaU(p + 0u);
    o.tetActor = pxgArenaU(p + 8u);
    o.vertexTetOffsets = pxgArenaU(p + 16u);
    o.vertexTetRefs = pxgArenaU(p + 24u);
    o.vertexActor = pxgArenaU(p + 32u);
    o.vertexLocalId = pxgArenaU(p + 40u);
    o.globalColorOrder = pxgArenaU(p + 48u);
    o.globalColorOffsets = pxgArenaU(p + 56u);
    o.actors = pxgArenaU(p + 64u);
    o.slotToActive = pxgArenaU(p + 72u);
    o.posStart = pxgArenaU(p + 80u);
    o.posCurr = pxgArenaU(p + 88u);
    o.posHat = pxgArenaU(p + 96u);
    o.invMass = pxgArenaU(p + 104u);
    o.vertStiff = pxgArenaU(p + 112u);
    o.coupleHeads = pxgArenaU(p + 120u);
    o.femAttachHeads = pxgArenaU(p + 128u);
    o.tetMinJ = pxgArenaU(p + 136u);
    o.startMetrics = pxgArenaU(p + 144u);
    o.actorInvalid = pxgArenaU(p + 152u);
    o.actorHatBad = pxgArenaU(p + 160u);
    o.failure = pxgArenaU(p + 168u);
    o.totalVerts = pxgArenaU(p + 176u);
    o.totalTets = pxgArenaU(p + 180u);
    o.nbColors = pxgArenaU(p + 184u);
    o.nbActiveActors = pxgArenaU(p + 188u);
    o.numSoftBodySlots = pxgArenaU(p + 192u);
    o.numRigidBodies = pxgArenaU(p + 196u);
    o.solverIndices = pxgArenaU(p + 200u);
    o.npInfo = pxgArenaU(p + 208u);
    o.npPoints = pxgArenaU(p + 216u);
    o.npNormals = pxgArenaU(p + 224u);
    o.npBary = pxgArenaU(p + 232u);
    o.npRigidMat = pxgArenaU(p + 240u);
    o.npVolMat = pxgArenaU(p + 248u);
    o.npRigidMatCount = pxgArenaU(p + 256u);
    o.npVolMatCount = pxgArenaU(p + 260u);
    o.npCapacity = pxgArenaU(p + 264u);
    o.rigidContacts = pxgArenaU(p + 272u);
    o.volumeContacts = pxgArenaU(p + 280u);
    o.rawAttach = pxgArenaU(p + 288u);
    o.activeAttachIds = pxgArenaU(p + 296u);
    o.nbRigidAttach = pxgArenaU(p + 304u);
    o.particleFemLoads = pxgArenaU(p + 312u);
    return o;
}

struct AvbdVolElemWgsl
{
    PxgVec3 shape0, shape1, shape2, shape3;
    float volume;
    uint n0, n1, n2, n3;
    float inverseDet;
};

AvbdVolElemWgsl avbdVolLdElemWgsl(uint elemsAddr, uint idx)
{
    const uint b = elemsAddr + idx * 60u;
    AvbdVolElemWgsl e;
    e.shape1 = pxgArenaLdVec3(b + 0u);
    e.shape2 = pxgArenaLdVec3(b + 12u);
    e.shape3 = pxgArenaLdVec3(b + 24u);
    e.shape0 = pxgVec3Zero() - (e.shape1 + e.shape2 + e.shape3);
    e.volume = pxgArenaF(b + 36u);
    e.n0 = pxgArenaU(b + 40u);
    e.n1 = pxgArenaU(b + 44u);
    e.n2 = pxgArenaU(b + 48u);
    e.n3 = pxgArenaU(b + 52u);
    e.inverseDet = pxgArenaF(b + 56u);
    return e;
}

uint avbdVolElemNode(AvbdVolElemWgsl e, uint k)
{
    return (k == 0u) ? e.n0 : ((k == 1u) ? e.n1 : ((k == 2u) ? e.n2 : e.n3));
}

PxgVec3 avbdVolElemShape(AvbdVolElemWgsl e, uint k)
{
    return (k == 0u) ? e.shape0 : ((k == 1u) ? e.shape1 : ((k == 2u) ? e.shape2 : e.shape3));
}

PxgVec3 avbdSoftEvalFemPointWgsl(
    bool isVolume, uint actorSlot, uint arity, uint nodesAddr, uint weightsAddr,
    uint cloths, uint numCloths, uint volumePosCurr, uint totalVolumeVerts)
{
    PxgVec3 pt = pxgVec3Zero();
    if (isVolume)
    {
        if (volumePosCurr != 0u)
        {
            for (uint k = 0u; k < arity; ++k)
            {
                const uint gv = pxgArenaU(nodesAddr + k * 4u);
                if (gv < totalVolumeVerts)
                    pt = pt + pxgArenaLdVec3(volumePosCurr + gv * 12u) * pxgArenaF(weightsAddr + k * 4u);
            }
        }
    }
    else if (cloths != 0u && actorSlot < numCloths)
    {
        const uint posArr = pxgArenaU(cloths + actorSlot * 400u + 16u);
        if (posArr != 0u)
        {
            for (uint k = 0u; k < arity; ++k)
            {
                const uint vid = pxgArenaU(nodesAddr + k * 4u);
                const float4 p = pxgArenaLdFloat4(posArr + vid * 16u);
                pt = pt + pxgVec3(p.x, p.y, p.z) * pxgArenaF(weightsAddr + k * 4u);
            }
        }
    }
    return pt;
}

// ---------------------------------------------------------------------------
// 4 Unified Soft-Rigid Coupling Kernels (WGSL)
// ---------------------------------------------------------------------------

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuResetSoftCouplingLaunch(
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && iter.softCouplingCounters != 0u)
    {
        pxgArenaSetU(iter.softCouplingCounters + 0u, 0u);
        pxgArenaSetU(iter.softCouplingCounters + 4u, 0u);
        pxgArenaSetU(iter.softCouplingCounters + 8u, 0u);
        pxgArenaSetU(iter.softCouplingCounters + 12u, 0u);
    }
    if (iter.softCouplingCounts != 0u)
    {
        for (uint b = tid; b < iter.totalBodies; b += stride)
            pxgArenaSetU(iter.softCouplingCounts + b * 4u, 0u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuBuildSoftCouplingCsrLaunch(
    uint sharedDesc,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pxgWgUniformB(iter.softCouplingRows == 0u || iter.softCouplingCounters == 0u ||
        iter.softCouplingCounts == 0u || iter.softCouplingOffsets == 0u ||
        iter.softCouplingCursors == 0u || iter.softCouplingRowIds == 0u))
        return;

    const uint tid = gtid.x;
    const uint n = pxgWgUniform(iter.totalBodies);
    uint carry = 0u;
    for (uint tile = 0u; tile < n; tile += 256u)
    {
        const uint b = tile + tid;
        const bool dyn = (b < n) && (pxgArenaU(iter.livePoses + b * 32u + 12u) != 0u);
        const uint cnt = dyn ? pxgArenaU(iter.softCouplingCounts + b * 4u) : 0u;
        gAvbdSoftCsrSh[tid] = cnt;
        pxgStorageGroupBarrier();
        for (uint s = 1u; s < 256u; s <<= 1u)
        {
            const uint add = (tid >= s) ? gAvbdSoftCsrSh[tid - s] : 0u;
            pxgStorageGroupBarrier();
            if (tid >= s)
                gAvbdSoftCsrSh[tid] += add;
            pxgStorageGroupBarrier();
        }
        if (b < n)
        {
            const uint excl = carry + ((tid > 0u) ? gAvbdSoftCsrSh[tid - 1u] : 0u);
            pxgArenaSetU(iter.softCouplingOffsets + b * 4u, excl);
            pxgArenaSetU(iter.softCouplingCursors + b * 4u, excl);
            if (!dyn)
                pxgArenaSetU(iter.softCouplingCounts + b * 4u, 0u);
        }
        carry += gAvbdSoftCsrSh[255];
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        pxgArenaSetU(iter.softCouplingOffsets + n * 4u, carry);
        pxgArenaSetU(iter.softCouplingCounters + 4u, carry);
    }
    pxgStorageGroupBarrier();

    if (pxgWgUniformB(carry == 0u))
        return;

    const uint numRows = pxgWgUniform(min(pxgArenaU(iter.softCouplingCounters + 0u), iter.softCouplingCapacity));
    for (uint i = tid; i < numRows; i += 256u)
    {
        const uint rBase = iter.softCouplingRows + i * 176u;
        const uint flags = pxgArenaU(rBase + 76u);
        if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB)) !=
            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB))
            continue;
        const uint rb = pxgArenaU(rBase + 60u);
        if (rb == 0u || rb >= n || pxgArenaU(iter.livePoses + rb * 32u + 12u) == 0u)
            continue;
        const uint dst = pxgArenaAtomicAddU(iter.softCouplingCursors + rb * 4u, 1u);
        if (dst < iter.softCouplingCapacity)
            pxgArenaSetU(iter.softCouplingRowIds + dst * 4u, i);
    }
    pxgStorageGroupBarrier();

    const float dt = iter.dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint dynContactMask = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_DYNAMIC_RB;
    const uint volContactMask = dynContactMask | AVBD_COUPLE_IS_VOLUME;
    for (uint b = tid; b < n; b += 256u)
    {
        const uint beg = pxgArenaU(iter.softCouplingOffsets + b * 4u);
        const uint end = pxgArenaU(iter.softCouplingOffsets + (b + 1u) * 4u);
        if (beg >= end || end > iter.softCouplingCapacity || iter.bodiesCold == 0u)
            continue;
        bool hasBuried = false;
        uint buriedCnt = 0u;
        uint contactCnt = 0u;
        uint closingCnt = 0u;
        for (uint slot = beg; slot < end; ++slot)
        {
            const uint rBase = iter.softCouplingRows + pxgArenaU(iter.softCouplingRowIds + slot * 4u) * 176u;
            const uint flg = pxgArenaU(rBase + 76u);
            if ((flg & dynContactMask) == dynContactMask)
            {
                ++contactCnt;
                if ((flg & AVBD_COUPLE_CLOSING) != 0u)
                    ++closingCnt;
                if ((flg & volContactMask) == volContactMask && (flg & AVBD_COUPLE_BURIED) != 0u)
                {
                    hasBuried = true;
                    ++buriedCnt;
                }
            }
        }
        if (contactCnt == 0u)
            continue;
        const uint bcBase = iter.bodiesCold + b * 112u;
        const float invMass = pxgArenaF(bcBase + 40u);
        if (!(invMass > 1.0e-12f))
            continue;
        if (hasBuried)
        {
            float bodyCap = 1.5f;
            const float mpb = pxgArenaF(bcBase + 108u);
            if (b < iter.numRigidBodies && mpb < 0.0f && avbdIsFiniteF(mpb))
                bodyCap = min(bodyCap, -mpb);
            const float maxNegGap = -bodyCap * dt;
            const uint effCnt = max(buriedCnt, end - beg);
            const float buriedRhoCap = (0.35f * invDt2 / invMass) / float(max(1u, effCnt));
            const PxgVec3 startP = pxgArenaLdVec3(bcBase + 16u);
            for (uint slot = beg; slot < end; ++slot)
            {
                const uint rBase = iter.softCouplingRows + pxgArenaU(iter.softCouplingRowIds + slot * 4u) * 176u;
                const uint flg = pxgArenaU(rBase + 76u);
                if ((flg & volContactMask) != volContactMask)
                    continue;
                const float rGap = pxgArenaF(rBase + 12u);
                if ((flg & AVBD_COUPLE_BURIED) != 0u || rGap < -0.004f)
                {
                    pxgArenaSetU(rBase + 76u, flg | AVBD_COUPLE_BURIED);
                    pxgArenaStVec3(rBase + 32u, pxgVec3Zero());
                    pxgArenaStVec3(rBase + 48u, startP);
                    pxgArenaSetF(rBase + 160u, invMass);
                    pxgArenaSetF(rBase + 28u, 0.0f);
                    pxgArenaSetF(rBase + 12u, max(rGap, maxNegGap));
                    pxgArenaSetF(rBase + 44u, min(pxgArenaF(rBase + 44u), buriedRhoCap));
                    pxgArenaSetF(rBase + 172u, 0.0f);
                }
            }
            continue;
        }
        if (invDt2 > 0.0f)
        {
            const float mult = float(max(1u, closingCnt));
            for (uint slot = beg; slot < end; ++slot)
            {
                const uint rBase = iter.softCouplingRows + pxgArenaU(iter.softCouplingRowIds + slot * 4u) * 176u;
                const uint flg = pxgArenaU(rBase + 76u);
                if ((flg & dynContactMask) != dynContactMask)
                    continue;
                const float effRigidMob = pxgArenaF(rBase + 160u) * mult;
                const float effTransMob = invMass * mult;
                const bool isVol = (flg & AVBD_COUPLE_IS_VOLUME) != 0u;
                const float effTangRigidMob = isVol ? effRigidMob : (0.5f * effTransMob);
                const float effW = pxgArenaF(rBase + 164u) + effTangRigidMob;
                if (effW > 1.0e-12f)
                    pxgArenaSetF(rBase + 172u, min(invDt2 / effW, AVBD_CONTACT_PENALTY_MAX));
                const float effNormMob = isVol ? effRigidMob : effTransMob;
                if (effNormMob > 1.0e-12f)
                {
                    const float normBudget = 4.0f * invDt2 / effNormMob;
                    pxgArenaSetF(rBase + 44u, min(pxgArenaF(rBase + 44u), normBudget));
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSyncCouplingFemLaunch(
    uint sharedDesc,
    uint cloths,
    uint numCloths,
    uint volumePosCurr,
    uint totalVolumeVerts,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.softCouplingCounters == 0u)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (iter.softCouplingRows != 0u)
    {
        const uint numRows = min(pxgArenaU(iter.softCouplingCounters + 0u), iter.softCouplingCapacity);
        for (uint i = tid; i < numRows; i += stride)
        {
            const uint rBase = iter.softCouplingRows + i * 176u;
            const uint flags = pxgArenaU(rBase + 76u);
            if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB)) !=
                (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_DYNAMIC_RB))
                continue;
            const PxgVec3 pt = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_COUPLE_IS_VOLUME) != 0u, pxgArenaU(rBase + 92u),
                pxgArenaU(rBase + 108u), rBase + 112u, rBase + 128u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            pxgArenaStVec3(rBase + 80u, pt);
        }
    }

    if (iter.softFemAttachRows != 0u)
    {
        const uint numFem = min(pxgArenaU(iter.softCouplingCounters + 8u), iter.softFemAttachCapacity);
        for (uint a = tid; a < numFem; a += stride)
        {
            const uint fBase = iter.softFemAttachRows + a * 208u;
            const uint flags = pxgArenaU(fBase + 200u);
            if ((flags & AVBD_FEM_ATT_ACTIVE) == 0u)
                continue;
            const PxgVec3 p0 = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_FEM_ATT_VOL0) != 0u, pxgArenaU(fBase + 28u),
                pxgArenaU(fBase + 192u), fBase + 96u, fBase + 112u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            const PxgVec3 p1 = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_FEM_ATT_VOL1) != 0u, pxgArenaU(fBase + 44u),
                pxgArenaU(fBase + 196u), fBase + 128u, fBase + 144u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            pxgArenaStVec3(fBase + 16u, p0);
            pxgArenaStVec3(fBase + 32u, p1);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuUpdateCouplingDualLaunch(
    uint sharedDesc,
    uint cloths,
    uint numCloths,
    uint volumePosCurr,
    uint totalVolumeVerts,
    float contactGrow,
    float attachGrow,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.softCouplingCounters == 0u)
        return;
    const float dt = iter.dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (iter.softCouplingRows != 0u)
    {
        const uint numRows = min(pxgArenaU(iter.softCouplingCounters + 0u), iter.softCouplingCapacity);
        for (uint i = tid; i < numRows; i += stride)
        {
            const uint rBase = iter.softCouplingRows + i * 176u;
            const uint flags = pxgArenaU(rBase + 76u);
            const float rho = pxgArenaF(rBase + 44u);
            if ((flags & AVBD_COUPLE_ACTIVE) == 0u || !(rho > 0.0f))
                continue;
            const PxgVec3 pFem = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_COUPLE_IS_VOLUME) != 0u, pxgArenaU(rBase + 92u),
                pxgArenaU(rBase + 108u), rBase + 112u, rBase + 128u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            pxgArenaStVec3(rBase + 80u, pFem);

            const uint rb = pxgArenaU(rBase + 60u);
            const bool hasBody = (rb != 0u && rb < iter.totalBodies);
            const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
            if ((flags & AVBD_COUPLE_CONTACT) != 0u)
            {
                const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
                const PxgVec3 startAnchor = pxgArenaLdVec3(rBase + 48u);
                const PxgVec3 femStart = pxgArenaLdVec3(rBase + 96u);
                PxgVec3 rigidDisp = pxgVec3Zero();
                if (hasBody)
                {
                    const uint lpBase = iter.livePoses + rb * 32u;
                    rigidDisp = (pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor)) - startAnchor;
                }
                const PxgVec3 delta = (pFem - femStart) - rigidDisp;
                const float rhoT = pxgArenaF(rBase + 172u);
                const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                    n, pxgArenaF(rBase + 12u), rho, rhoT, pxgArenaF(rBase + 28u), pxgArenaLdVec3(rBase + 64u), delta);
                pxgArenaStVec3(rBase + 64u, ev.force);
                if (ev.sn > 0.0f && (flags & AVBD_COUPLE_BURIED) == 0u)
                    pxgArenaSetF(rBase + 44u, min(rho * contactGrow, AVBD_CONTACT_PENALTY_MAX));
                if (ev.stick && (flags & AVBD_COUPLE_BURIED) == 0u)
                    pxgArenaSetF(rBase + 172u, min(avbdSoftContactTangentMetric(rho, rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX));
            }
            else
            {
                PxgVec3 pRb = localAnchor;
                if (hasBody)
                {
                    const uint lpBase = iter.livePoses + rb * 32u;
                    pRb = pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor);
                }
                const PxgVec3 err = pFem - pRb;
                pxgArenaStVec3(rBase + 64u, pxgArenaLdVec3(rBase + 64u) + err * rho);
                const float wTot = max(1.0e-12f, pxgArenaF(rBase + 164u) + pxgArenaF(rBase + 160u));
                const float rhoCap = min(512.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
                pxgArenaSetF(rBase + 44u, min(rho * attachGrow, rhoCap));
            }
        }
    }

    if (iter.softFemAttachRows != 0u)
    {
        const uint numFem = min(pxgArenaU(iter.softCouplingCounters + 8u), iter.softFemAttachCapacity);
        for (uint a = tid; a < numFem; a += stride)
        {
            const uint fBase = iter.softFemAttachRows + a * 208u;
            const uint flags = pxgArenaU(fBase + 200u);
            const float rho = pxgArenaF(fBase + 12u);
            if ((flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(rho > 0.0f))
                continue;
            const PxgVec3 p0 = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_FEM_ATT_VOL0) != 0u, pxgArenaU(fBase + 28u),
                pxgArenaU(fBase + 192u), fBase + 96u, fBase + 112u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            const PxgVec3 p1 = avbdSoftEvalFemPointWgsl(
                (flags & AVBD_FEM_ATT_VOL1) != 0u, pxgArenaU(fBase + 44u),
                pxgArenaU(fBase + 196u), fBase + 128u, fBase + 144u,
                cloths, numCloths, volumePosCurr, totalVolumeVerts);
            pxgArenaStVec3(fBase + 16u, p0);
            pxgArenaStVec3(fBase + 32u, p1);
            if ((flags & AVBD_FEM_ATT_CONTACT) != 0u)
            {
                const PxgVec3 delta = (p0 - pxgArenaLdVec3(fBase + 64u)) - (p1 - pxgArenaLdVec3(fBase + 80u));
                const float rhoT = pxgArenaF(fBase + 92u);
                const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                    pxgArenaLdVec3(fBase + 48u), pxgArenaF(fBase + 60u), rho, rhoT,
                    pxgArenaF(fBase + 76u), pxgArenaLdVec3(fBase + 0u), delta);
                pxgArenaStVec3(fBase + 0u, ev.force);
                if (ev.sn > 0.0f)
                    pxgArenaSetF(fBase + 12u, min(rho * contactGrow, AVBD_CONTACT_PENALTY_MAX));
                if (ev.stick)
                    pxgArenaSetF(fBase + 92u, min(avbdSoftContactTangentMetric(rho, rhoT) * contactGrow, AVBD_CONTACT_PENALTY_MAX));
            }
            else
            {
                pxgArenaStVec3(fBase + 0u, pxgArenaLdVec3(fBase + 0u) + (p0 - p1) * rho);
                const float femGrow = (attachGrow > 2.0f) ? 3.2f : max(attachGrow, 1.5f);
                const float rhoCap = min(4096.0f * invDt2 / max(1.0e-12f, pxgArenaF(fBase + 204u)), AVBD_CONTACT_PENALTY_MAX);
                pxgArenaSetF(fBase + 12u, min(rho * femGrow, rhoCap));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Volume Helpers & 12 Volume Kernels (WGSL)
// ---------------------------------------------------------------------------

float avbdVolEvalTetDetWgsl(AvbdVolElemWgsl e, uint posAddr, uint overrideV, PxgVec3 overrideP)
{
    const PxgVec3 x0 = (e.n0 == overrideV) ? overrideP : pxgArenaLdVec3(posAddr + e.n0 * 12u);
    const PxgVec3 x1 = (e.n1 == overrideV) ? overrideP : pxgArenaLdVec3(posAddr + e.n1 * 12u);
    const PxgVec3 x2 = (e.n2 == overrideV) ? overrideP : pxgArenaLdVec3(posAddr + e.n2 * 12u);
    const PxgVec3 x3 = (e.n3 == overrideV) ? overrideP : pxgArenaLdVec3(posAddr + e.n3 * 12u);
    return avbdVolDet(e.shape1, e.shape2, e.shape3, x0, x1, x2, x3);
}

bool avbdVolPathValidWgsl(AvbdVolPoolWgsl pool, uint tBegin, uint tEnd, uint v, PxgVec3 pCand)
{
    if (!avbdIsFiniteV3(pCand))
        return false;
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint tet = pxgArenaU(pool.vertexTetRefs + tIdx * 4u) >> 2u;
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, tet);
        if (!avbdVolPath(e.shape1, e.shape2, e.shape3,
            pxgArenaLdVec3(pool.posStart + e.n0 * 12u),
            pxgArenaLdVec3(pool.posStart + e.n1 * 12u),
            pxgArenaLdVec3(pool.posStart + e.n2 * 12u),
            pxgArenaLdVec3(pool.posStart + e.n3 * 12u),
            (e.n0 == v) ? pCand : pxgArenaLdVec3(pool.posCurr + e.n0 * 12u),
            (e.n1 == v) ? pCand : pxgArenaLdVec3(pool.posCurr + e.n1 * 12u),
            (e.n2 == v) ? pCand : pxgArenaLdVec3(pool.posCurr + e.n2 * 12u),
            (e.n3 == v) ? pCand : pxgArenaLdVec3(pool.posCurr + e.n3 * 12u)))
            return false;
    }
    return true;
}

void avbdVolSolveVertex3x3Wgsl(AvbdVolPoolWgsl pool, AvbdFullIterWgsl iter, uint v, float dt)
{
    const uint actIdx = pxgArenaU(pool.vertexActor + v * 4u);
    if (pxgArenaU(pool.actorInvalid + actIdx * 4u) != 0u)
        return;
    const float invM = pxgArenaF(pool.invMass + v * 4u);
    if (!(invM > 0.0f))
        return;

    const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
    const PxgVec3 p = pxgArenaLdVec3(pool.posCurr + v * 12u);
    const float inertia = 1.0f / (dt * dt * invM);
    PxgVec3 g = (p - pxgArenaLdVec3(pool.posHat + v * 12u)) * inertia;
    PxgMat33 H = avbdVolMat33Diag(inertia);
    const bool hasVisc = (act.hasElasticDamp != 0u) && (pool.startMetrics != 0u) && (act.elasticityDamping > 0.0f);
    const float visc = hasVisc ? (act.elasticityDamping / dt) : 0.0f;
    PxgVec3 qg = g;
    PxgMat33 qh = H;
    PxgVec3 cubic = pxgVec3Zero();
    float quartic = 0.0f;
    float E0Contact = 0.0f;
    bool hasContact = false;
    AvbdVolOpenPointSupport support = avbdVolSupportZero();

    const uint tBegin = pxgArenaU(pool.vertexTetOffsets + v * 4u);
    const uint tEnd = pxgArenaU(pool.vertexTetOffsets + (v + 1u) * 4u);
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint ref = pxgArenaU(pool.vertexTetRefs + tIdx * 4u);
        const uint tet = ref >> 2u;
        const uint corner = ref & 3u;
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, tet);
        PxgMat33 startM = avbdVolMat33Diag(0.0f);
        if (hasVisc)
            startM = pxgArenaLdMat33(pool.startMetrics + tet * 36u);
        PxgVec3 sGrad; PxgMat33 sMet; float wGeom; PxgVec3 wCubic; float wQuart;
        if (!avbdVolSample(e.shape0, e.shape1, e.shape2, e.shape3, e.volume,
            pxgArenaLdVec3(pool.posCurr + e.n0 * 12u),
            pxgArenaLdVec3(pool.posCurr + e.n1 * 12u),
            pxgArenaLdVec3(pool.posCurr + e.n2 * 12u),
            pxgArenaLdVec3(pool.posCurr + e.n3 * 12u),
            act.mu, act.lambda, corner, hasVisc, startM, visc,
            sGrad, sMet, wGeom, wCubic, wQuart))
        {
            pxgArenaSetU(pool.actorInvalid + actIdx * 4u, pxgArenaU(pool.actorInvalid + actIdx * 4u) | 2u);
            return;
        }
        g = g + sGrad;
        H = avbdVolMat33Add(H, sMet);
        if (hasVisc)
        {
            qg = qg + sGrad;
            qh = avbdVolMat33Add(qh, avbdVolMat33Add(sMet, avbdVolMat33Diag(wGeom)));
            if (wGeom > 0.0f)
                H = avbdVolMat33Add(H, avbdVolMat33Diag(wGeom));
            cubic = cubic + wCubic;
            quartic += wQuart;
        }
    }

    if (iter.softCouplingRows != 0u)
    {
        for (uint ref = pxgArenaU(pool.coupleHeads + v * 4u); ref != PXG_MAX_U32;)
        {
            const uint rBase = iter.softCouplingRows + (ref >> 2u) * 176u;
            const uint k = ref & 3u;
            const uint flags = pxgArenaU(rBase + 76u);
            const float rho = pxgArenaF(rBase + 44u);
            if ((flags & AVBD_COUPLE_ACTIVE) != 0u && rho > 0.0f)
            {
                const float w = pxgArenaF(rBase + 128u + k * 4u);
                const uint arity = pxgArenaU(rBase + 108u);
                PxgVec3 pFem = pxgVec3Zero();
                for (uint m = 0u; m < arity; ++m)
                    pFem = pFem + pxgArenaLdVec3(pool.posCurr + pxgArenaU(rBase + 112u + m * 4u) * 12u) * pxgArenaF(rBase + 128u + m * 4u);
                const uint body = pxgArenaU(rBase + 60u);
                const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
                const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
                if ((flags & AVBD_COUPLE_CONTACT) != 0u)
                {
                    const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
                    const float gap = pxgArenaF(rBase + 12u);
                    const float fric = pxgArenaF(rBase + 28u);
                    const float rhoT = pxgArenaF(rBase + 172u);
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (body != 0u && iter.livePoses != 0u)
                    {
                        const uint lpBase = iter.livePoses + body * 32u;
                        rigidDisp = (pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor)) - pxgArenaLdVec3(rBase + 48u);
                    }
                    const PxgVec3 delta = (pFem - pxgArenaLdVec3(rBase + 96u)) - rigidDisp;
                    const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(n, gap, rho, rhoT, fric, dual, delta);
                    avbdVolSupportInclude(support, n, gap, rho, dual, body, arity, delta, ev.sn);
                    g = g + ev.force * w;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(n, ev), w * w));
                    if (hasVisc)
                    {
                        hasContact = true;
                        const float cn = gap + pxgDot(delta, n);
                        const float fn = avbdUnilateralContactPotential(cn, rho, pxgDot(dual, n), -PXG_MAX_F32).gradient;
                        E0Contact += avbdEmbedBoundedRowEnergy(cn, rho, pxgDot(dual, n), -PXG_MAX_F32, 0.0f);
                        if (fric > 0.0f && fn < 0.0f)
                        {
                            const float tMet = avbdSoftContactTangentMetric(rho, rhoT);
                            const PxgVec3 slip = delta - n * pxgDot(delta, n);
                            const PxgVec3 tang = (dual - n * pxgDot(dual, n)) + slip * tMet;
                            const float len = sqrt(pxgDot(tang, tang));
                            const float cap = fric * (-fn);
                            E0Contact += (len <= cap) ? (0.5f * len * len / tMet) : (cap * (len - 0.5f * cap) / tMet);
                        }
                    }
                }
                else
                {
                    PxgVec3 pRb = localAnchor;
                    if (body != 0u && iter.livePoses != 0u)
                    {
                        const uint lpBase = iter.livePoses + body * 32u;
                        pRb = pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor);
                    }
                    const PxgVec3 f = dual + (pFem - pRb) * rho;
                    const PxgVec3 gw = f * w;
                    const float kw = rho * w * w;
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Diag(kw));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, avbdVolMat33Diag(kw));
                    }
                }
            }
            ref = pxgArenaU(rBase + 144u + k * 4u);
        }
    }

    if (iter.softFemAttachRows != 0u)
    {
        for (uint ref = pxgArenaU(pool.femAttachHeads + v * 4u); ref != PXG_MAX_U32;)
        {
            const uint fBase = iter.softFemAttachRows + (ref >> 3u) * 208u;
            const uint side = (ref >> 2u) & 1u;
            const uint k = ref & 3u;
            const uint flags = pxgArenaU(fBase + 200u);
            const float rho = pxgArenaF(fBase + 12u);
            if ((flags & AVBD_FEM_ATT_ACTIVE) != 0u && rho > 0.0f)
            {
                const uint arity = pxgArenaU(fBase + ((side == 0u) ? 192u : 196u));
                const uint ndAddr = fBase + ((side == 0u) ? 96u : 128u);
                const uint wtAddr = fBase + ((side == 0u) ? 112u : 144u);
                PxgVec3 pSelf = pxgVec3Zero();
                for (uint m = 0u; m < arity; ++m)
                    pSelf = pSelf + pxgArenaLdVec3(pool.posCurr + pxgArenaU(ndAddr + m * 4u) * 12u) * pxgArenaF(wtAddr + m * 4u);
                const PxgVec3 pOther = pxgArenaLdVec3(fBase + ((side == 0u) ? 32u : 16u));
                const float sign = (side == 0u) ? 1.0f : -1.0f;
                const float w = pxgArenaF(wtAddr + k * 4u);
                const bool sameDomainJacobi = ((flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) ==
                    (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1));
                const float mmScale = sameDomainJacobi ? 2.0f : 1.0f;
                if ((flags & AVBD_FEM_ATT_CONTACT) != 0u)
                {
                    const PxgVec3 p0Start = pxgArenaLdVec3(fBase + 64u);
                    const PxgVec3 p1Start = pxgArenaLdVec3(fBase + 80u);
                    const PxgVec3 delta = (side == 0u)
                        ? ((pSelf - p0Start) - (pOther - p1Start))
                        : ((pOther - p0Start) - (pSelf - p1Start));
                    const PxgVec3 fn = pxgArenaLdVec3(fBase + 48u);
                    const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                        fn, pxgArenaF(fBase + 60u), rho, pxgArenaF(fBase + 92u),
                        pxgArenaF(fBase + 76u), pxgArenaLdVec3(fBase + 0u), delta);
                    const PxgVec3 gw = ev.force * (sign * w);
                    const PxgMat33 kMat = avbdVolMat33Scale(avbdSoftContactHessian3(fn, ev), w * w);
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(kMat, mmScale));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, kMat);
                    }
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = pxgArenaLdVec3(fBase + 0u) + err * rho;
                    const PxgVec3 gw = f * (sign * w);
                    const float kw = rho * w * w;
                    g = g + gw;
                    H = avbdVolMat33Add(H, avbdVolMat33Diag(mmScale * kw));
                    if (hasVisc)
                    {
                        qg = qg + gw;
                        qh = avbdVolMat33Add(qh, avbdVolMat33Diag(kw));
                    }
                }
            }
            ref = pxgArenaU(fBase + ((side == 0u) ? 160u : 176u) + k * 4u);
        }
    }

    if (pool.particleFemLoads != 0u)
    {
        const uint ldBase = pool.particleFemLoads + v * 48u;
        const float gx = pxgArenaF(ldBase + 0u);
        const float gy = pxgArenaF(ldBase + 4u);
        const float gz = pxgArenaF(ldBase + 8u);
        const float h00 = pxgArenaF(ldBase + 12u);
        const float h01 = pxgArenaF(ldBase + 16u);
        const float h02 = pxgArenaF(ldBase + 20u);
        const float h11 = pxgArenaF(ldBase + 24u);
        const float h12 = pxgArenaF(ldBase + 28u);
        const float h22 = pxgArenaF(ldBase + 32u);
        const float hTrace = h00 + h11 + h22;
        if (hTrace > 0.0f || gx != 0.0f || gy != 0.0f || gz != 0.0f)
        {
            const PxgMat33 hLd = pxgMat33(
                pxgVec3(h00, h01, h02),
                pxgVec3(h01, h11, h12),
                pxgVec3(h02, h12, h22));
            const PxgVec3 dpRef = p - pxgArenaLdVec3(ldBase + 36u);
            const PxgVec3 gw = pxgVec3(gx, gy, gz) + pxgMat33Transform(hLd, dpRef);
            g = g + gw;
            H = avbdVolMat33Add(H, hLd);
            if (hasVisc)
            {
                qg = qg + gw;
                qh = avbdVolMat33Add(qh, hLd);
            }
        }
    }

    PxgVec3 dp;
    if (!avbdVolSupportSolve(support, H, g, dp))
    {
        pxgArenaSetU(pool.actorInvalid + actIdx * 4u, pxgArenaU(pool.actorInvalid + actIdx * 4u) | 4u);
        return;
    }

    float alpha = 1.0f;
    const PxgVec3 pFull = p + dp;
    for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
    {
        const uint tet = pxgArenaU(pool.vertexTetRefs + tIdx * 4u) >> 2u;
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, tet);
        const float minJ = pxgArenaF(pool.tetMinJ + tet * 4u);
        const float J1 = avbdVolEvalTetDetWgsl(e, pool.posCurr, v, pFull);
        if (!avbdIsFiniteF(J1))
        {
            alpha = 0.0f;
            break;
        }
        if (J1 < minJ)
        {
            const float J0 = avbdVolEvalTetDetWgsl(e, pool.posCurr, v, p);
            const float denom = J0 - J1;
            if (J0 > minJ && denom > 1.0e-12f)
                alpha = min(alpha, 0.85f * (J0 - minJ) / denom);
            else
                alpha = 0.0f;
        }
    }

    if (!(alpha > 0.0f))
        return;

    if (hasVisc)
    {
        const float baseSlope = pxgDot(g, dp);
        if (!(baseSlope < 0.0f))
            return;
        for (uint ls = 0u; ls < 8u; ++ls)
        {
            const PxgVec3 dx = dp * alpha;
            const PxgVec3 pCand = p + dx;
            const float l2 = pxgDot(dx, dx);
            float dE = pxgDot(dx, qg + pxgMat33Transform(qh, dx) * 0.5f) + l2 * (pxgDot(cubic, dx) + quartic * l2);
            if (hasContact && iter.softCouplingRows != 0u)
            {
                float EcContact = 0.0f;
                for (uint ref = pxgArenaU(pool.coupleHeads + v * 4u); ref != PXG_MAX_U32;)
                {
                    const uint rBase = iter.softCouplingRows + (ref >> 2u) * 176u;
                    const uint k = ref & 3u;
                    const uint flags = pxgArenaU(rBase + 76u);
                    const float rho = pxgArenaF(rBase + 44u);
                    if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT) && rho > 0.0f)
                    {
                        const uint arity = pxgArenaU(rBase + 108u);
                        PxgVec3 pFem = pxgVec3Zero();
                        PxgVec3 pFem0 = pxgVec3Zero();
                        for (uint m = 0u; m < arity; ++m)
                        {
                            const uint u = pxgArenaU(rBase + 112u + m * 4u);
                            const float wm = pxgArenaF(rBase + 128u + m * 4u);
                            const PxgVec3 pu = pxgArenaLdVec3(pool.posCurr + u * 12u);
                            pFem = pFem + ((u == v) ? pCand : pu) * wm;
                            pFem0 = pFem0 + pu * wm;
                        }
                        const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
                        const uint body = pxgArenaU(rBase + 60u);
                        PxgVec3 rigidDisp = pxgVec3Zero();
                        if (body != 0u && iter.livePoses != 0u)
                        {
                            const uint lpBase = iter.livePoses + body * 32u;
                            rigidDisp = (pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), pxgArenaLdVec3(rBase + 32u))) - pxgArenaLdVec3(rBase + 48u);
                        }
                        const PxgVec3 femStart = pxgArenaLdVec3(rBase + 96u);
                        const PxgVec3 delta = (pFem - femStart) - rigidDisp;
                        const float gap = pxgArenaF(rBase + 12u);
                        const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
                        const float cnCand = gap + pxgDot(delta, n);
                        const float cn0 = gap + pxgDot((pFem0 - femStart) - rigidDisp, n);
                        const float fnFrozen = avbdUnilateralContactPotential(cn0, rho, pxgDot(dual, n), -PXG_MAX_F32).gradient;
                        EcContact += avbdEmbedBoundedRowEnergy(cnCand, rho, pxgDot(dual, n), -PXG_MAX_F32, 0.0f);
                        const float fric = pxgArenaF(rBase + 28u);
                        if (fric > 0.0f && fnFrozen < 0.0f)
                        {
                            const float tMet = avbdSoftContactTangentMetric(rho, pxgArenaF(rBase + 172u));
                            const PxgVec3 slip = delta - n * pxgDot(delta, n);
                            const PxgVec3 tang = (dual - n * pxgDot(dual, n)) + slip * tMet;
                            const float len = sqrt(pxgDot(tang, tang));
                            const float cap = fric * (-fnFrozen);
                            EcContact += (len <= cap) ? (0.5f * len * len / tMet) : (cap * (len - 0.5f * cap) / tMet);
                        }
                    }
                    ref = pxgArenaU(rBase + 144u + k * 4u);
                }
                dE += (EcContact - E0Contact);
            }
            const float slope = baseSlope * alpha;
            if (avbdIsFiniteF(dE) && dE <= 1.0e-4f * slope && avbdVolPathValidWgsl(pool, tBegin, tEnd, v, pCand))
            {
                pxgArenaStVec3(pool.posCurr + v * 12u, pCand);
                return;
            }
            alpha *= 0.5f;
        }
        return;
    }

    for (uint ls = 0u; ls < 6u; ++ls)
    {
        const PxgVec3 pNext = p + dp * alpha;
        if (avbdVolPathValidWgsl(pool, tBegin, tEnd, v, pNext))
        {
            pxgArenaStVec3(pool.posCurr + v * 12u, pNext);
            return;
        }
        alpha *= 0.5f;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeBeginVertsLaunch(
    uint poolPtr,
    uint softBodies,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const float dt = pxgArenaF(sharedDesc + 76u);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint a = tid; a < pool.nbActiveActors; a += stride)
    {
        pxgArenaSetU(pool.actorInvalid + a * 4u, 0u);
        pxgArenaSetU(pool.actorHatBad + a * 4u, 0u);
    }

    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pxgArenaU(pool.vertexActor + v * 4u);
        const uint localV = pxgArenaU(pool.vertexLocalId + v * 4u);
        const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
        const uint sbBase = softBodies + act.slot * 432u;
        const uint simPosArr = pxgArenaU(sbBase + 96u);
        const uint simVelArr = pxgArenaU(sbBase + 88u);
        const float4 p = pxgArenaLdFloat4(simPosArr + localV * 16u);
        const float4 vel = pxgArenaLdFloat4(simVelArr + localV * 16u);
        const PxgVec3 start = pxgVec3(p.x, p.y, p.z);
        const PxgVec3 v0 = pxgVec3(vel.x, vel.y, vel.z);
        if (!(p.w >= 0.0f && avbdIsFiniteF(p.w) && avbdIsFiniteV3(start) && avbdIsFiniteV3(v0)))
        {
            pxgArenaSetU(pool.actorInvalid + actIdx * 4u, pxgArenaU(pool.actorInvalid + actIdx * 4u) | 4u);
            pxgArenaStVec3(pool.posStart + v * 12u, pxgVec3Zero());
            pxgArenaStVec3(pool.posCurr + v * 12u, pxgVec3Zero());
            pxgArenaStVec3(pool.posHat + v * 12u, pxgVec3Zero());
            pxgArenaSetF(pool.invMass + v * 4u, 0.0f);
        }
        else
        {
            PxgVec3 vPred = v0 + act.gravity * dt;
            if (p.w > 0.0f && act.maxLinearVelocity > 0.0f && act.maxLinearVelocity < PXG_MAX_F32)
            {
                const float vSq = pxgDot(vPred, vPred);
                const float limSq = act.maxLinearVelocity * act.maxLinearVelocity;
                if (vSq > limSq && vSq > 1.0e-12f)
                    vPred = vPred * (act.maxLinearVelocity * rsqrt(vSq));
            }
            const float damp = 1.0f - min(1.0f, max(0.0f, act.linearDamping) * dt);
            const PxgVec3 hat = (p.w > 0.0f) ? (start + vPred * (damp * dt)) : start;
            pxgArenaStVec3(pool.posStart + v * 12u, start);
            pxgArenaStVec3(pool.posCurr + v * 12u, start);
            pxgArenaStVec3(pool.posHat + v * 12u, hat);
            pxgArenaSetF(pool.invMass + v * 4u, p.w);
        }
        if (pool.vertStiff != 0u)
        {
            float kEl = 0.0f;
            const float viscMult = (act.hasElasticDamp != 0u && act.elasticityDamping > 0.0f && dt > 0.0f)
                ? (1.0f + act.elasticityDamping / dt) : 1.0f;
            const float mod = (2.0f * act.mu + act.lambda) * viscMult;
            const uint tBegin = pxgArenaU(pool.vertexTetOffsets + v * 4u);
            const uint tEnd = pxgArenaU(pool.vertexTetOffsets + (v + 1u) * 4u);
            for (uint tIdx = tBegin; tIdx < tEnd; ++tIdx)
            {
                const uint ref = pxgArenaU(pool.vertexTetRefs + tIdx * 4u);
                const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, ref >> 2u);
                const PxgVec3 sh = avbdVolElemShape(e, ref & 3u);
                kEl += e.volume * mod * pxgDot(sh, sh);
            }
            pxgArenaSetF(pool.vertStiff + v * 4u, kEl);
        }
        pxgArenaSetU(pool.coupleHeads + v * 4u, PXG_MAX_U32);
        pxgArenaSetU(pool.femAttachHeads + v * 4u, PXG_MAX_U32);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeBeginTetsLaunch(
    uint poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint k = tid; k < pool.totalTets; k += stride)
    {
        const uint actIdx = pxgArenaU(pool.tetActor + k * 4u);
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, k);
        const PxgVec3 s0 = pxgArenaLdVec3(pool.posStart + e.n0 * 12u);
        const PxgVec3 s1 = pxgArenaLdVec3(pool.posStart + e.n1 * 12u);
        const PxgVec3 s2 = pxgArenaLdVec3(pool.posStart + e.n2 * 12u);
        const PxgVec3 s3 = pxgArenaLdVec3(pool.posStart + e.n3 * 12u);
        const PxgVec3 h0 = pxgArenaLdVec3(pool.posHat + e.n0 * 12u);
        const PxgVec3 h1 = pxgArenaLdVec3(pool.posHat + e.n1 * 12u);
        const PxgVec3 h2 = pxgArenaLdVec3(pool.posHat + e.n2 * 12u);
        const PxgVec3 h3 = pxgArenaLdVec3(pool.posHat + e.n3 * 12u);
        const PxgMat33 F0 = avbdVolGradient(e.shape1, e.shape2, e.shape3, s0, s1, s2, s3);
        const float J0 = pxgDot(F0.column0, pxgCross(F0.column1, F0.column2));
        if (!(J0 > 0.0f) || !avbdIsFiniteF(J0))
        {
            pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 2u);
            pxgArenaSetF(pool.tetMinJ + k * 4u, 0.05f);
            continue;
        }
        const float minJ = avbdVolLowerBound(J0);
        pxgArenaSetF(pool.tetMinJ + k * 4u, minJ);
        if (pool.startMetrics != 0u)
            pxgArenaStMat33(pool.startMetrics + k * 36u, pxgMat33Multiply(pxgMat33Transpose(F0), F0));

        const float JH = avbdVolDet(e.shape1, e.shape2, e.shape3, h0, h1, h2, h3);
        if (!avbdIsFiniteF(JH) || JH < minJ ||
            !avbdVolPath(e.shape1, e.shape2, e.shape3, s0, s1, s2, s3, h0, h1, h2, h3))
            pxgArenaAtomicExchangeU(pool.actorHatBad + actIdx * 4u, 1u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeAdmitHatLaunch(
    uint poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pxgArenaU(pool.vertexActor + v * 4u);
        if (pxgArenaU(pool.actorInvalid + actIdx * 4u) == 0u && pxgArenaU(pool.actorHatBad + actIdx * 4u) == 0u)
            pxgArenaStVec3(pool.posCurr + v * 12u, pxgArenaLdVec3(pool.posHat + v * 12u));
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCompileContactsLaunch(
    uint poolPtr,
    uint softBodies,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pool.rigidContacts == 0u || iter.softCouplingRows == 0u || iter.softCouplingCounters == 0u)
        return;
    const uint count = pxgArenaU(pool.rigidContacts);
    if (count > pool.npCapacity)
    {
        if (gid.x == 0u && gtid.x == 0u && pool.nbActiveActors > 0u)
            pxgArenaAtomicOr(pool.actorInvalid, 16u);
        return;
    }
    const float dt = iter.dt;
    const float invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    const float invDt2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint i = tid; i < count; i += stride)
    {
        const uint infoAddr = pool.npInfo + i * 16u;
        const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(infoAddr + 0u);
        const uint key = pxgArenaU(infoAddr + 8u);
        const uint rigidMatIdx = pxgArenaU(infoAddr + 12u) & 0x7FFFFFFFu;
        const uint slot = key >> 20u;
        const uint origTet = key & AVBD_VOL_MAX_TET_ID;
        if (slot >= pool.numSoftBodySlots)
            continue;
        const uint actIdx = pxgArenaU(pool.slotToActive + slot * 4u);
        if (actIdx >= pool.nbActiveActors || origTet == AVBD_VOL_MAX_TET_ID)
            continue;
        const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
        const uint matIdxArr = pxgArenaU(softBodies + slot * 432u + 296u);
        if (origTet >= act.tetCount || rigidMatIdx >= pool.npRigidMatCount)
        {
            pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u);
            continue;
        }
        const uint volMatIdx = pxgArenaLdU16(matIdxArr + origTet * 2u);
        if (volMatIdx >= pool.npVolMatCount)
        {
            pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u);
            continue;
        }

        const float4 n4 = pxgArenaLdFloat4(pool.npNormals + i * 16u);
        const float4 p4 = pxgArenaLdFloat4(pool.npPoints + i * 16u);
        const float4 bc4 = pxgArenaLdFloat4(pool.npBary + i * 16u);
        const PxgVec3 worldN = pxgVec3(n4.x, n4.y, n4.z);
        const PxgVec3 worldP = pxgVec3(p4.x, p4.y, p4.z);
        const float gap = n4.w - p4.w;
        const uint rMatAddr = pool.npRigidMat + rigidMatIdx * 24u;
        const float rFric = pxgArenaF(rMatAddr + 0u);
        const uint fricMode = pxgArenaLdU8(rMatAddr + 18u);
        const float vFric = pxgArenaF(pool.npVolMat + volMatIdx * 32u + 8u);
        const float friction = avbdVolCombineFriction(rFric, vFric, fricMode);

        if (!avbdVolIsNormalized(worldN) || !avbdIsFiniteV3(worldP) || !avbdIsFiniteF(gap) ||
            !avbdIsFiniteF(bc4.x) || !avbdIsFiniteF(bc4.y) || !avbdIsFiniteF(bc4.z) || !avbdIsFiniteF(bc4.w) ||
            abs(bc4.x + bc4.y + bc4.z + bc4.w - 1.0f) > 1.0e-4f ||
            !avbdIsFiniteF(friction) || friction < 0.0f)
        {
            pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u);
            continue;
        }

        uint rb = 0u;
        bool isDyn = false;
        const bool isStat = avbdNodeIsStaticWgsl(node);
        if (!isStat)
        {
            const uint nid = avbdNodeIdWgsl(node);
            if (avbdNodeIsArtiWgsl(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
                {
                    pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u);
                    continue;
                }
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + nid * 224u + 176u);
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? pxgArenaU(iter.artiLinkBase + artiRemapId * 4u) : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u);
                    continue;
                }
                rb = base + avbdNodeArtiLinkIdWgsl(node);
            }
            else
            {
                rb = (pool.solverIndices != 0u) ? pxgArenaU(pool.solverIndices + nid * 4u) : 0u;
            }
            if (rb == 0u || rb >= pool.numRigidBodies)
            {
                pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u);
                continue;
            }
        }

        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, act.tetBase + origTet);
        const float rawW[4] = { bc4.x, bc4.y, bc4.z, bc4.w };
        uint arity = 0u;
        uint nodes[4] = { 0u, 0u, 0u, 0u };
        float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

        for (uint j = 0u; j < 4u; ++j)
        {
            const uint gv = avbdVolElemNode(e, j);
            if (avbdVolVec3Eq(worldP, pxgArenaLdVec3(pool.posStart + gv * 12u)) || rawW[j] > 0.9995f)
            {
                arity = 1u;
                nodes[0] = gv;
                wts[0] = 1.0f;
                break;
            }
        }
        if (arity == 0u)
        {
            float wSum = 0.0f;
            for (uint j = 0u; j < 4u; ++j)
            {
                if (abs(rawW[j]) > 1.0e-5f)
                {
                    nodes[arity] = avbdVolElemNode(e, j);
                    wts[arity] = rawW[j];
                    wSum += rawW[j];
                    ++arity;
                }
            }
            if (arity == 0u || !(abs(wSum) > 1.0e-6f))
                continue;
            const float invWSum = 1.0f / wSum;
            for (uint k = 0u; k < arity; ++k)
                wts[k] *= invWSum;
        }

        for (uint a = 1u; a < arity; ++a)
        {
            const uint keyN = nodes[a];
            const float keyW = wts[a];
            uint b = a;
            while (b > 0u && nodes[b - 1u] > keyN)
            {
                nodes[b] = nodes[b - 1u];
                wts[b] = wts[b - 1u];
                --b;
            }
            nodes[b] = keyN;
            wts[b] = keyW;
        }

        PxgVec3 femStart = pxgVec3Zero();
        PxgVec3 femVel = pxgVec3Zero();
        float femMob = 0.0f;
        float femComp = 0.0f;
        for (uint k = 0u; k < arity; ++k)
        {
            const uint vk = nodes[k];
            const float wk = wts[k];
            const float im = pxgArenaF(pool.invMass + vk * 4u);
            const PxgVec3 ps = pxgArenaLdVec3(pool.posStart + vk * 12u);
            const PxgVec3 ph = pxgArenaLdVec3(pool.posHat + vk * 12u);
            femStart = femStart + ps * wk;
            femVel = femVel + (ph - ps) * (wk * invDt);
            femMob += wk * wk * im;
            const float kEl = (pool.vertStiff != 0u) ? pxgArenaF(pool.vertStiff + vk * 4u) : 0.0f;
            const float denom = invDt2 + im * kEl;
            if (im > 0.0f && denom > 1.0e-12f)
                femComp += wk * wk * (im / denom);
        }

        PxgVec3 localN = worldN;
        PxgVec3 localAnchor = worldP;
        PxgVec3 startAnchor = worldP;
        float rigidMob = 0.0f;
        PxgVec3 rbVel = pxgVec3Zero();
        float bodyCap = PXG_MAX_F32;
        if (rb != 0u)
        {
            const uint bcBase = iter.bodiesCold + rb * 112u;
            const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
            isDyn = (pxgArenaU(bcBase + 96u) != 0u);
            localAnchor = pxgQuatRotateInv(startPose.q, worldP - startPose.p);
            localN = pxgQuatRotateInv(startPose.q, worldN);
            const PxgVec3 rW = worldP - startPose.p;
            rbVel = pxgArenaLdVec3(bcBase + 28u) + pxgCross(pxgArenaLdVec3(bcBase + 44u), rW);
            if (isDyn)
            {
                const PxgVec3 rn = pxgQuatRotateInv(startPose.q, pxgCross(rW, worldN));
                const PxgVec3 invI = pxgArenaLdVec3(bcBase + 60u);
                rigidMob = pxgArenaF(bcBase + 40u) + rn.x * rn.x * invI.x + rn.y * rn.y * invI.y + rn.z * rn.z * invI.z;
                const float mpb = pxgArenaF(bcBase + 108u);
                if (rb < iter.numRigidBodies && mpb < 0.0f && avbdIsFiniteF(mpb))
                    bodyCap = -mpb;
            }
        }

        const float vClose = max(0.0f, pxgDot(rbVel - femVel, worldN));
        const float safeDepenVel = min(bodyCap, 1.5f);
        const float maxNegGap = -safeDepenVel * dt;
        const bool isBuried = (isDyn || isStat) && (dt > 0.0f) && (gap < -max(0.015f, vClose * dt + 0.010f));
        if (isBuried && isDyn)
        {
            const uint bcBase = iter.bodiesCold + rb * 112u;
            localAnchor = pxgVec3Zero();
            startAnchor = pxgArenaLdVec3(bcBase + 16u);
            rigidMob = pxgArenaF(bcBase + 40u);
        }

        const float wTot = femMob + rigidMob;
        if (!(wTot > 1.0e-12f))
            continue;

        const float totalComp = femComp + rigidMob * dt * dt;
        const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);
        const float rhoInertial = AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
        const float rhoFloor = (isDyn ? 4.0f : 8.0f) * kEff;

        float gapEff = gap;
        float fricEff = friction;
        float rhoInit = max(rhoFloor, rhoInertial);
        if (isBuried)
        {
            gapEff = max(gap, maxNegGap);
            if (isDyn)
            {
                fricEff = 0.0f;
                const float rbCapRho = (rigidMob > 1.0e-12f) ? (4.0f * invDt2 / rigidMob) : AVBD_CONTACT_PENALTY_MAX;
                rhoInit = min(max(2.0f * kEff, rhoInertial), rbCapRho);
            }
        }

        const uint rIdx = pxgArenaAtomicAddU(iter.softCouplingCounters + 0u, 1u);
        if (rIdx >= iter.softCouplingCapacity)
        {
            pxgArenaAtomicOr(iter.softCouplingCounters + 12u, 1u);
            if (iter.overflowReport != 0u)
                pxgArenaAtomicOr(iter.overflowReport, 2u);
            continue;
        }

        bool isClosing = true;
        if (isDyn)
        {
            const uint lpBase = iter.livePoses + rb * 32u;
            const PxgVec3 rigidDisp = (pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor)) - startAnchor;
            isClosing = (gapEff + pxgDot(femVel * dt - rigidDisp, worldN)) <= 0.0f;
        }

        const uint rBase = iter.softCouplingRows + rIdx * 176u;
        pxgArenaStVec3(rBase + 0u, worldN);
        pxgArenaSetF(rBase + 12u, gapEff);
        pxgArenaStVec3(rBase + 16u, localN);
        pxgArenaSetF(rBase + 28u, fricEff);
        pxgArenaStVec3(rBase + 32u, localAnchor);
        pxgArenaSetF(rBase + 44u, min(rhoInit, AVBD_CONTACT_PENALTY_MAX));
        pxgArenaStVec3(rBase + 48u, startAnchor);
        pxgArenaSetU(rBase + 60u, rb);
        pxgArenaStVec3(rBase + 64u, pxgVec3Zero());
        const uint flg = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_IS_VOLUME |
            (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u) | (isBuried ? AVBD_COUPLE_BURIED : 0u) |
            (isClosing ? AVBD_COUPLE_CLOSING : 0u);
        pxgArenaSetU(rBase + 76u, flg);
        pxgArenaStVec3(rBase + 80u, femStart);
        pxgArenaSetU(rBase + 92u, slot);
        pxgArenaStVec3(rBase + 96u, femStart);
        pxgArenaSetU(rBase + 108u, arity);
        for (uint k = 0u; k < 4u; ++k)
        {
            pxgArenaSetU(rBase + 112u + k * 4u, nodes[k]);
            pxgArenaSetF(rBase + 128u + k * 4u, wts[k]);
            pxgArenaSetU(rBase + 144u + k * 4u, PXG_MAX_U32);
        }
        pxgArenaSetF(rBase + 160u, rigidMob);
        pxgArenaSetF(rBase + 164u, femMob);
        pxgArenaSetU(rBase + 168u, i);
        pxgArenaSetF(rBase + 172u, min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX));

        for (uint k = 0u; k < arity; ++k)
        {
            const uint prev = pxgArenaAtomicExchangeU(pool.coupleHeads + nodes[k] * 4u, (rIdx << 2u) | k);
            pxgArenaSetU(rBase + 144u + k * 4u, prev);
        }
        if (isDyn)
            pxgArenaAtomicAddU(iter.softCouplingCounts + rb * 4u, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeDedupContactsLaunch(
    uint poolPtr,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.softCouplingRows == 0u || iter.softCouplingCounters == 0u)
        return;
    const uint numRows = min(pxgArenaU(iter.softCouplingCounters + 0u), iter.softCouplingCapacity);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint volContactBits = AVBD_COUPLE_CONTACT | AVBD_COUPLE_IS_VOLUME;

    for (uint rIdx = tid; rIdx < numRows; rIdx += stride)
    {
        const uint rBase = iter.softCouplingRows + rIdx * 176u;
        const uint flags = pxgArenaU(rBase + 76u);
        if ((flags & (AVBD_COUPLE_ACTIVE | volContactBits)) != (AVBD_COUPLE_ACTIVE | volContactBits))
            continue;
        const uint arity = pxgArenaU(rBase + 108u);
        const uint node0 = pxgArenaU(rBase + 112u);
        if (arity == 0u || node0 >= pool.totalVerts)
            continue;

        const uint rSlot = pxgArenaU(rBase + 92u);
        const uint rBody = pxgArenaU(rBase + 60u);
        const PxgVec3 rNorm = pxgArenaLdVec3(rBase + 0u);
        const float rFric = pxgArenaF(rBase + 28u);
        const float rGap = pxgArenaF(rBase + 12u);
        const uint rSrc = pxgArenaU(rBase + 168u);
        const PxgVec3 rFemS = pxgArenaLdVec3(rBase + 96u);

        bool beaten = false;
        for (uint ref = pxgArenaU(pool.coupleHeads + node0 * 4u); ref != PXG_MAX_U32;)
        {
            const uint otherIdx = ref >> 2u;
            const uint k = ref & 3u;
            const uint oBase = iter.softCouplingRows + otherIdx * 176u;
            if (otherIdx != rIdx &&
                (pxgArenaU(oBase + 76u) & volContactBits) == volContactBits &&
                pxgArenaU(oBase + 92u) == rSlot &&
                pxgArenaU(oBase + 60u) == rBody &&
                pxgArenaU(oBase + 108u) == arity &&
                pxgDot(pxgArenaLdVec3(oBase + 0u), rNorm) > 0.995f &&
                abs(pxgArenaF(oBase + 28u) - rFric) <= 1.0e-3f)
            {
                bool sameNodes = true;
                for (uint m = 0u; m < arity; ++m)
                {
                    if (pxgArenaU(oBase + 112u + m * 4u) != pxgArenaU(rBase + 112u + m * 4u))
                    {
                        sameNodes = false;
                        break;
                    }
                }
                const PxgVec3 dStart = pxgArenaLdVec3(oBase + 96u) - rFemS;
                if (sameNodes && (arity == 1u || pxgDot(dStart, dStart) <= 1.0e-5f))
                {
                    const float oGap = pxgArenaF(oBase + 12u);
                    if ((oGap < rGap - 1.0e-6f) ||
                        (abs(oGap - rGap) <= 1.0e-6f && pxgArenaU(oBase + 168u) < rSrc))
                    {
                        beaten = true;
                        break;
                    }
                }
            }
            ref = pxgArenaU(oBase + 144u + k * 4u);
        }

        if (beaten)
        {
            pxgArenaAtomicAnd(rBase + 76u, ~AVBD_COUPLE_ACTIVE);
            if ((flags & AVBD_COUPLE_DYNAMIC_RB) != 0u && rBody != 0u && rBody < iter.totalBodies)
                pxgArenaAtomicAddU(iter.softCouplingCounts + rBody * 4u, 0xFFFFFFFFu);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeCompileAttachLaunch(
    uint poolPtr,
    uint softBodies,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (pool.rawAttach == 0u || pool.activeAttachIds == 0u || pool.nbRigidAttach == 0u ||
        iter.softCouplingRows == 0u || iter.softCouplingCounters == 0u)
        return;
    const float dt = iter.dt;
    const float invDt = (dt > 0.0f) ? (1.0f / dt) : 0.0f;
    const float invDt2 = invDt * invDt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint a = tid; a < pool.nbRigidAttach; a += stride)
    {
        const uint attAddr = pool.rawAttach + pxgArenaU(pool.activeAttachIds + a * 4u) * 64u;
        const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(attAddr + 0u);
        const uint elemId = pxgArenaU(attAddr + 8u);
        const PxgVec3 localPose0 = pxgArenaLdVec3(attAddr + 32u);
        const float4 bary = pxgArenaLdFloat4(attAddr + 48u);

        const uint slot = elemId >> 20u;
        const uint elemIdx = elemId & AVBD_VOL_MAX_TET_ID;
        if (slot >= pool.numSoftBodySlots) continue;
        const uint actIdx = pxgArenaU(pool.slotToActive + slot * 4u);
        if (actIdx >= pool.nbActiveActors) continue;
        const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
        const uint simTetArr = pxgArenaU(softBodies + slot * 432u + 80u);

        uint arity = 0u;
        uint nodes[4] = { 0u, 0u, 0u, 0u };
        float wts[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        const bool isVtx = (bary.x == 0.0f && bary.y == 0.0f && bary.z == 0.0f && bary.w == 0.0f);
        if (isVtx)
        {
            if (elemIdx >= act.vertexCount) { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u); continue; }
            arity = 1u; nodes[0] = act.vertexBase + elemIdx; wts[0] = 1.0f;
        }
        else
        {
            if (elemIdx >= act.tetCount) { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u); continue; }
            const uint4 tet = pxgArenaLdUint4(simTetArr + elemIdx * 16u);
            if (max(max(tet.x, tet.y), max(tet.z, tet.w)) >= act.vertexCount)
            { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 32u); continue; }
            const uint rawN[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
            const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
            for (uint k = 0u; k < 4u; ++k)
            {
                if (abs(rawW[k]) > 1.0e-6f) { nodes[arity] = rawN[k]; wts[arity] = rawW[k]; ++arity; }
            }
        }
        if (arity == 0u) continue;

        uint rb = 0u;
        if (avbdNodeIsArtiWgsl(node))
        {
            if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
            { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u); continue; }
            const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
            const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(node) * 224u + 176u);
            const uint base = (artiRemapId < iter.totalArticulationCapacity) ? pxgArenaU(iter.artiLinkBase + artiRemapId * 4u) : 0xFFFFFFFFu;
            if (base == 0xFFFFFFFFu) { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u); continue; }
            rb = base + avbdNodeArtiLinkIdWgsl(node);
        }
        else if (!avbdNodeIsStaticWgsl(node))
        {
            rb = (pool.solverIndices != 0u) ? pxgArenaU(pool.solverIndices + avbdNodeIdWgsl(node) * 4u) : 0u;
        }
        if (rb >= pool.numRigidBodies) { pxgArenaAtomicOr(pool.actorInvalid + actIdx * 4u, 1u); continue; }

        PxgVec3 femStart = pxgVec3Zero();
        float femMob = 0.0f;
        float femComp = 0.0f;
        for (uint k = 0u; k < arity; ++k)
        {
            const uint vk = nodes[k];
            const float wk = wts[k];
            const float im = pxgArenaF(pool.invMass + vk * 4u);
            femStart = femStart + pxgArenaLdVec3(pool.posStart + vk * 12u) * wk;
            femMob += wk * wk * im;
            const float kEl = (pool.vertStiff != 0u) ? pxgArenaF(pool.vertStiff + vk * 4u) : 0.0f;
            const float denom = invDt2 + im * kEl;
            if (im > 0.0f && denom > 1.0e-12f)
                femComp += wk * wk * (im / denom);
        }

        bool isDyn = false;
        float rigidMob = 0.0f;
        PxgVec3 startAnchor = localPose0;
        if (rb != 0u)
        {
            const uint bcBase = iter.bodiesCold + rb * 112u;
            const PxgTransform startPose = pxgArenaLdTransform(bcBase + 0u);
            startAnchor = startPose.p + pxgQuatRotate(startPose.q, localPose0);
            if (pxgArenaU(bcBase + 96u) != 0u)
            {
                isDyn = true;
                const PxgQuat lpQ = pxgArenaLdQuat(iter.livePoses + rb * 32u + 16u);
                const PxgVec3 rArm = pxgQuatRotate(lpQ, localPose0);
                const PxgVec3 invI = pxgArenaLdVec3(bcBase + 60u);
                const float maxInvI = max(invI.x, max(invI.y, invI.z));
                rigidMob = pxgArenaF(bcBase + 40u) + pxgDot(rArm, rArm) * maxInvI;
            }
        }

        const float wTot = femMob + rigidMob;
        if (!(wTot > 1.0e-12f)) continue;
        const float totalComp = femComp + rigidMob * dt * dt;
        const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);

        const uint rIdx = pxgArenaAtomicAddU(iter.softCouplingCounters + 0u, 1u);
        if (rIdx >= iter.softCouplingCapacity)
        {
            pxgArenaAtomicOr(iter.softCouplingCounters + 12u, 1u);
            if (iter.overflowReport != 0u)
                pxgArenaAtomicOr(iter.overflowReport, 2u);
            continue;
        }

        const uint rBase = iter.softCouplingRows + rIdx * 176u;
        pxgArenaStVec3(rBase + 0u, pxgVec3Zero());
        pxgArenaSetF(rBase + 12u, 0.0f);
        pxgArenaStVec3(rBase + 16u, pxgVec3Zero());
        pxgArenaSetF(rBase + 28u, 0.0f);
        pxgArenaStVec3(rBase + 32u, localPose0);
        pxgArenaSetF(rBase + 44u, min(max(8.0f * kEff, 8.0f * invDt2 / wTot), AVBD_CONTACT_PENALTY_MAX));
        pxgArenaStVec3(rBase + 48u, startAnchor);
        pxgArenaSetU(rBase + 60u, rb);
        pxgArenaStVec3(rBase + 64u, pxgVec3Zero());
        pxgArenaSetU(rBase + 76u, AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME | (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u));
        pxgArenaStVec3(rBase + 80u, femStart);
        pxgArenaSetU(rBase + 92u, slot);
        pxgArenaStVec3(rBase + 96u, femStart);
        pxgArenaSetU(rBase + 108u, arity);
        for (uint k = 0u; k < 4u; ++k)
        {
            pxgArenaSetU(rBase + 112u + k * 4u, nodes[k]);
            pxgArenaSetF(rBase + 128u + k * 4u, wts[k]);
            pxgArenaSetU(rBase + 144u + k * 4u, PXG_MAX_U32);
        }
        pxgArenaSetF(rBase + 160u, rigidMob);
        pxgArenaSetF(rBase + 164u, femMob);
        pxgArenaSetU(rBase + 168u, a);
        pxgArenaSetF(rBase + 172u, 0.0f);

        for (uint k = 0u; k < arity; ++k)
        {
            const uint prev = pxgArenaAtomicExchangeU(pool.coupleHeads + nodes[k] * 4u, (rIdx << 2u) | k);
            pxgArenaSetU(rBase + 144u + k * 4u, prev);
        }
        if (isDyn)
            pxgArenaAtomicAddU(iter.softCouplingCounts + rb * 4u, 1u);
    }
}

[noinline]
void avbdVolAccumCouplingMacro6Wgsl(
    AvbdVolPoolWgsl pool, AvbdFullIterWgsl iter, uint rBase, PxgVec3 com)
{
    const uint flags = pxgArenaU(rBase + 76u);
    const float rho = pxgArenaF(rBase + 44u);
    if ((flags & AVBD_COUPLE_ACTIVE) == 0u || !(rho > 0.0f)) return;
    const uint arity = pxgArenaU(rBase + 108u);
    PxgVec3 pFem = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pFem = pFem + pxgArenaLdVec3(pool.posCurr + pxgArenaU(rBase + 112u + m * 4u) * 12u) * pxgArenaF(rBase + 128u + m * 4u);
    const PxgVec3 rS = pFem - com;
    const uint body = pxgArenaU(rBase + 60u);
    const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
    const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
    if ((flags & AVBD_COUPLE_CONTACT) != 0u)
    {
        const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
        PxgVec3 rigidDisp = pxgVec3Zero();
        if (body != 0u && iter.livePoses != 0u)
        {
            const uint lpBase = iter.livePoses + body * 32u;
            rigidDisp = (pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor)) - pxgArenaLdVec3(rBase + 48u);
        }
        const PxgVec3 delta = (pFem - pxgArenaLdVec3(rBase + 96u)) - rigidDisp;
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            n, pxgArenaF(rBase + 12u), rho, pxgArenaF(rBase + 172u), pxgArenaF(rBase + 28u), dual, delta);
        const PxgVec3 tauS = pxgCross(rS, ev.force);
        gAvbdVolShRhs6[0] -= ev.force.x; gAvbdVolShRhs6[1] -= ev.force.y; gAvbdVolShRhs6[2] -= ev.force.z;
        gAvbdVolShRhs6[3] -= tauS.x; gAvbdVolShRhs6[4] -= tauS.y; gAvbdVolShRhs6[5] -= tauS.z;
        avbdVolAccumMacroAxis6Sh(n, rS, ev.sn);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis6Sh(ev.tAxis0, rS, ev.st0);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis6Sh(ev.tAxis1, rS, ev.st1);
    }
    else
    {
        PxgVec3 pRb = localAnchor;
        if (body != 0u && iter.livePoses != 0u)
        {
            const uint lpBase = iter.livePoses + body * 32u;
            pRb = pxgArenaLdVec3(lpBase + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpBase + 16u), localAnchor);
        }
        const PxgVec3 f = dual + (pFem - pRb) * rho;
        const PxgVec3 tauS = pxgCross(rS, f);
        gAvbdVolShRhs6[0] -= f.x; gAvbdVolShRhs6[1] -= f.y; gAvbdVolShRhs6[2] -= f.z;
        gAvbdVolShRhs6[3] -= tauS.x; gAvbdVolShRhs6[4] -= tauS.y; gAvbdVolShRhs6[5] -= tauS.z;
        avbdVolAccumMacroAxis6Sh(pxgVec3(1.0f, 0.0f, 0.0f), rS, rho);
        avbdVolAccumMacroAxis6Sh(pxgVec3(0.0f, 1.0f, 0.0f), rS, rho);
        avbdVolAccumMacroAxis6Sh(pxgVec3(0.0f, 0.0f, 1.0f), rS, rho);
    }
}

[noinline]
void avbdVolAccumCouplingMacro12Wgsl(
    AvbdVolPoolWgsl pool, AvbdFullIterWgsl iter, uint rBase,
    PxgVec3 com, uint targetRb, PxgTransform poseTarget)
{
    const uint flags = pxgArenaU(rBase + 76u);
    const float rho = pxgArenaF(rBase + 44u);
    if ((flags & AVBD_COUPLE_ACTIVE) == 0u || !(rho > 0.0f)) return;
    const uint arity = pxgArenaU(rBase + 108u);
    PxgVec3 pFem = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pFem = pFem + pxgArenaLdVec3(pool.posCurr + pxgArenaU(rBase + 112u + m * 4u) * 12u) * pxgArenaF(rBase + 128u + m * 4u);
    const PxgVec3 rS = pFem - com;
    const uint body = pxgArenaU(rBase + 60u);
    const bool isTarget = (targetRb != 0u && body == targetRb);
    const PxgVec3 localAnchor = pxgArenaLdVec3(rBase + 32u);
    const PxgVec3 dual = pxgArenaLdVec3(rBase + 64u);
    PxgVec3 rR = pxgVec3Zero();
    if ((flags & AVBD_COUPLE_CONTACT) != 0u)
    {
        const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
        PxgVec3 rigidDisp = pxgVec3Zero();
        if (body != 0u && iter.livePoses != 0u)
        {
            PxgVec3 rbP; PxgQuat rbQ;
            if (isTarget) { rbP = poseTarget.p; rbQ = poseTarget.q; }
            else { const uint lpBase = iter.livePoses + body * 32u; rbP = pxgArenaLdVec3(lpBase + 0u); rbQ = pxgArenaLdQuat(lpBase + 16u); }
            rR = pxgQuatRotate(rbQ, localAnchor);
            rigidDisp = (rbP + rR) - pxgArenaLdVec3(rBase + 48u);
        }
        const PxgVec3 delta = (pFem - pxgArenaLdVec3(rBase + 96u)) - rigidDisp;
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            n, pxgArenaF(rBase + 12u), rho, pxgArenaF(rBase + 172u), pxgArenaF(rBase + 28u), dual, delta);
        const PxgVec3 tauS = pxgCross(rS, ev.force);
        gAvbdVolShRhs[0] -= ev.force.x; gAvbdVolShRhs[1] -= ev.force.y; gAvbdVolShRhs[2] -= ev.force.z;
        gAvbdVolShRhs[3] -= tauS.x; gAvbdVolShRhs[4] -= tauS.y; gAvbdVolShRhs[5] -= tauS.z;
        if (isTarget)
        {
            const PxgVec3 tauR = pxgCross(rR, ev.force);
            gAvbdVolShRhs[6] += ev.force.x; gAvbdVolShRhs[7] += ev.force.y; gAvbdVolShRhs[8] += ev.force.z;
            gAvbdVolShRhs[9] += tauR.x; gAvbdVolShRhs[10] += tauR.y; gAvbdVolShRhs[11] += tauR.z;
        }
        avbdVolAccumMacroAxis12Sh(n, rS, rR, ev.sn, isTarget);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis12Sh(ev.tAxis0, rS, rR, ev.st0, isTarget);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis12Sh(ev.tAxis1, rS, rR, ev.st1, isTarget);
    }
    else
    {
        PxgVec3 pRb = localAnchor;
        if (body != 0u && iter.livePoses != 0u)
        {
            PxgVec3 rbP; PxgQuat rbQ;
            if (isTarget) { rbP = poseTarget.p; rbQ = poseTarget.q; }
            else { const uint lpBase = iter.livePoses + body * 32u; rbP = pxgArenaLdVec3(lpBase + 0u); rbQ = pxgArenaLdQuat(lpBase + 16u); }
            rR = pxgQuatRotate(rbQ, localAnchor);
            pRb = rbP + rR;
        }
        const PxgVec3 f = dual + (pFem - pRb) * rho;
        const PxgVec3 tauS = pxgCross(rS, f);
        gAvbdVolShRhs[0] -= f.x; gAvbdVolShRhs[1] -= f.y; gAvbdVolShRhs[2] -= f.z;
        gAvbdVolShRhs[3] -= tauS.x; gAvbdVolShRhs[4] -= tauS.y; gAvbdVolShRhs[5] -= tauS.z;
        if (isTarget)
        {
            const PxgVec3 tauR = pxgCross(rR, f);
            gAvbdVolShRhs[6] += f.x; gAvbdVolShRhs[7] += f.y; gAvbdVolShRhs[8] += f.z;
            gAvbdVolShRhs[9] += tauR.x; gAvbdVolShRhs[10] += tauR.y; gAvbdVolShRhs[11] += tauR.z;
        }
        avbdVolAccumMacroAxis12Sh(pxgVec3(1.0f, 0.0f, 0.0f), rS, rR, rho, isTarget);
        avbdVolAccumMacroAxis12Sh(pxgVec3(0.0f, 1.0f, 0.0f), rS, rR, rho, isTarget);
        avbdVolAccumMacroAxis12Sh(pxgVec3(0.0f, 0.0f, 1.0f), rS, rR, rho, isTarget);
    }
}

[noinline]
void avbdVolAccumFemMacro6Wgsl(
    AvbdVolPoolWgsl pool, uint fBase, uint actorSlot, PxgVec3 com)
{
    const uint flags = pxgArenaU(fBase + 200u);
    const float rho = pxgArenaF(fBase + 12u);
    if ((flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(rho > 0.0f)) return;
    const bool isSide0 = ((flags & AVBD_FEM_ATT_VOL0) != 0u) && (pxgArenaU(fBase + 28u) == actorSlot);
    const bool isSide1 = ((flags & AVBD_FEM_ATT_VOL1) != 0u) && (pxgArenaU(fBase + 44u) == actorSlot);
    if (isSide0 == isSide1) return;
    const uint arity = pxgArenaU(fBase + (isSide0 ? 192u : 196u));
    const uint ndAddr = fBase + (isSide0 ? 96u : 128u);
    const uint wtAddr = fBase + (isSide0 ? 112u : 144u);
    PxgVec3 pSelf = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pSelf = pSelf + pxgArenaLdVec3(pool.posCurr + pxgArenaU(ndAddr + m * 4u) * 12u) * pxgArenaF(wtAddr + m * 4u);
    const bool otherIsVol = isSide0 ? ((flags & AVBD_FEM_ATT_VOL1) != 0u) : ((flags & AVBD_FEM_ATT_VOL0) != 0u);
    PxgVec3 pOther = pxgVec3Zero();
    if (otherIsVol)
    {
        const uint oArity = pxgArenaU(fBase + (isSide0 ? 196u : 192u));
        const uint oNd = fBase + (isSide0 ? 128u : 96u);
        const uint oWt = fBase + (isSide0 ? 144u : 112u);
        for (uint m = 0u; m < oArity; ++m)
            pOther = pOther + pxgArenaLdVec3(pool.posCurr + pxgArenaU(oNd + m * 4u) * 12u) * pxgArenaF(oWt + m * 4u);
    }
    else
        pOther = pxgArenaLdVec3(fBase + (isSide0 ? 32u : 16u));
    const PxgVec3 rS = pSelf - com;
    if ((flags & AVBD_FEM_ATT_CONTACT) != 0u)
    {
        const PxgVec3 p0S = pxgArenaLdVec3(fBase + 64u);
        const PxgVec3 p1S = pxgArenaLdVec3(fBase + 80u);
        const PxgVec3 delta = isSide0 ? ((pSelf - p0S) - (pOther - p1S)) : ((pOther - p0S) - (pSelf - p1S));
        const PxgVec3 fn = pxgArenaLdVec3(fBase + 48u);
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            fn, pxgArenaF(fBase + 60u), rho, pxgArenaF(fBase + 92u), pxgArenaF(fBase + 76u), pxgArenaLdVec3(fBase + 0u), delta);
        const PxgVec3 fAct = ev.force * (isSide0 ? 1.0f : -1.0f);
        const PxgVec3 tauS = pxgCross(rS, fAct);
        gAvbdVolShRhs6[0] -= fAct.x; gAvbdVolShRhs6[1] -= fAct.y; gAvbdVolShRhs6[2] -= fAct.z;
        gAvbdVolShRhs6[3] -= tauS.x; gAvbdVolShRhs6[4] -= tauS.y; gAvbdVolShRhs6[5] -= tauS.z;
        if (ev.sn > 0.0f) avbdVolAccumMacroAxis6Sh(fn, rS, ev.sn);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis6Sh(ev.tAxis0, rS, ev.st0);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis6Sh(ev.tAxis1, rS, ev.st1);
        return;
    }
    const PxgVec3 err = isSide0 ? (pSelf - pOther) : (pOther - pSelf);
    const PxgVec3 f = (pxgArenaLdVec3(fBase + 0u) + err * rho) * (isSide0 ? 1.0f : -1.0f);
    const PxgVec3 tauS = pxgCross(rS, f);
    gAvbdVolShRhs6[0] -= f.x; gAvbdVolShRhs6[1] -= f.y; gAvbdVolShRhs6[2] -= f.z;
    gAvbdVolShRhs6[3] -= tauS.x; gAvbdVolShRhs6[4] -= tauS.y; gAvbdVolShRhs6[5] -= tauS.z;
    avbdVolAccumMacroAxis6Sh(pxgVec3(1.0f, 0.0f, 0.0f), rS, rho);
    avbdVolAccumMacroAxis6Sh(pxgVec3(0.0f, 1.0f, 0.0f), rS, rho);
    avbdVolAccumMacroAxis6Sh(pxgVec3(0.0f, 0.0f, 1.0f), rS, rho);
}

[noinline]
void avbdVolAccumFemMacro12Wgsl(
    AvbdVolPoolWgsl pool, uint fBase, uint actorSlot, PxgVec3 com,
    uint coupledOtherSlot, PxgVec3 otherCom)
{
    const uint flags = pxgArenaU(fBase + 200u);
    const float rho = pxgArenaF(fBase + 12u);
    if ((flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(rho > 0.0f)) return;
    const bool isSide0 = ((flags & AVBD_FEM_ATT_VOL0) != 0u) && (pxgArenaU(fBase + 28u) == actorSlot);
    const bool isSide1 = ((flags & AVBD_FEM_ATT_VOL1) != 0u) && (pxgArenaU(fBase + 44u) == actorSlot);
    if (isSide0 == isSide1) return;
    const uint arity = pxgArenaU(fBase + (isSide0 ? 192u : 196u));
    const uint ndAddr = fBase + (isSide0 ? 96u : 128u);
    const uint wtAddr = fBase + (isSide0 ? 112u : 144u);
    PxgVec3 pSelf = pxgVec3Zero();
    for (uint m = 0u; m < arity; ++m)
        pSelf = pSelf + pxgArenaLdVec3(pool.posCurr + pxgArenaU(ndAddr + m * 4u) * 12u) * pxgArenaF(wtAddr + m * 4u);
    const bool otherIsVol = isSide0 ? ((flags & AVBD_FEM_ATT_VOL1) != 0u) : ((flags & AVBD_FEM_ATT_VOL0) != 0u);
    const uint otherSlot = pxgArenaU(fBase + (isSide0 ? 44u : 28u));
    PxgVec3 pOther = pxgVec3Zero();
    if (otherIsVol)
    {
        const uint oArity = pxgArenaU(fBase + (isSide0 ? 196u : 192u));
        const uint oNd = fBase + (isSide0 ? 128u : 96u);
        const uint oWt = fBase + (isSide0 ? 144u : 112u);
        for (uint m = 0u; m < oArity; ++m)
            pOther = pOther + pxgArenaLdVec3(pool.posCurr + pxgArenaU(oNd + m * 4u) * 12u) * pxgArenaF(oWt + m * 4u);
    }
    else
        pOther = pxgArenaLdVec3(fBase + (isSide0 ? 32u : 16u));
    const bool isCoupledOther = otherIsVol && (coupledOtherSlot != PXG_MAX_U32) && (otherSlot == coupledOtherSlot);
    const PxgVec3 rS = pSelf - com;
    const PxgVec3 rO = isCoupledOther ? (pOther - otherCom) : pxgVec3Zero();
    if ((flags & AVBD_FEM_ATT_CONTACT) != 0u)
    {
        const PxgVec3 p0S = pxgArenaLdVec3(fBase + 64u);
        const PxgVec3 p1S = pxgArenaLdVec3(fBase + 80u);
        const PxgVec3 delta = isSide0 ? ((pSelf - p0S) - (pOther - p1S)) : ((pOther - p0S) - (pSelf - p1S));
        const PxgVec3 fn = pxgArenaLdVec3(fBase + 48u);
        const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
            fn, pxgArenaF(fBase + 60u), rho, pxgArenaF(fBase + 92u), pxgArenaF(fBase + 76u), pxgArenaLdVec3(fBase + 0u), delta);
        const PxgVec3 fAct = ev.force * (isSide0 ? 1.0f : -1.0f);
        const PxgVec3 tauS = pxgCross(rS, fAct);
        gAvbdVolShRhs[0] -= fAct.x; gAvbdVolShRhs[1] -= fAct.y; gAvbdVolShRhs[2] -= fAct.z;
        gAvbdVolShRhs[3] -= tauS.x; gAvbdVolShRhs[4] -= tauS.y; gAvbdVolShRhs[5] -= tauS.z;
        if (isCoupledOther)
        {
            const PxgVec3 tauO = pxgCross(rO, fAct);
            gAvbdVolShRhs[6] += fAct.x; gAvbdVolShRhs[7] += fAct.y; gAvbdVolShRhs[8] += fAct.z;
            gAvbdVolShRhs[9] += tauO.x; gAvbdVolShRhs[10] += tauO.y; gAvbdVolShRhs[11] += tauO.z;
        }
        if (ev.sn > 0.0f) avbdVolAccumMacroAxis12Sh(fn, rS, rO, ev.sn, isCoupledOther);
        if (ev.st0 > 0.0f) avbdVolAccumMacroAxis12Sh(ev.tAxis0, rS, rO, ev.st0, isCoupledOther);
        if (ev.st1 > 0.0f) avbdVolAccumMacroAxis12Sh(ev.tAxis1, rS, rO, ev.st1, isCoupledOther);
        return;
    }
    const PxgVec3 err = isSide0 ? (pSelf - pOther) : (pOther - pSelf);
    const PxgVec3 f = (pxgArenaLdVec3(fBase + 0u) + err * rho) * (isSide0 ? 1.0f : -1.0f);
    const PxgVec3 tauS = pxgCross(rS, f);
    gAvbdVolShRhs[0] -= f.x; gAvbdVolShRhs[1] -= f.y; gAvbdVolShRhs[2] -= f.z;
    gAvbdVolShRhs[3] -= tauS.x; gAvbdVolShRhs[4] -= tauS.y; gAvbdVolShRhs[5] -= tauS.z;
    if (isCoupledOther)
    {
        const PxgVec3 tauO = pxgCross(rO, f);
        gAvbdVolShRhs[6] += f.x; gAvbdVolShRhs[7] += f.y; gAvbdVolShRhs[8] += f.z;
        gAvbdVolShRhs[9] += tauO.x; gAvbdVolShRhs[10] += tauO.y; gAvbdVolShRhs[11] += tauO.z;
    }
    avbdVolAccumMacroAxis12Sh(pxgVec3(1.0f, 0.0f, 0.0f), rS, rO, rho, isCoupledOther);
    avbdVolAccumMacroAxis12Sh(pxgVec3(0.0f, 1.0f, 0.0f), rS, rO, rho, isCoupledOther);
    avbdVolAccumMacroAxis12Sh(pxgVec3(0.0f, 0.0f, 1.0f), rS, rO, rho, isCoupledOther);
}

bool avbdVolMacroReduceComWgsl(AvbdVolPoolWgsl pool, AvbdVolActorWgsl act, uint tid, uint dstScalarBase)
{
    AvbdDf64 lm = avbdDf64(0.0f);
    AvbdDf64 lcx = avbdDf64(0.0f), lcy = avbdDf64(0.0f), lcz = avbdDf64(0.0f);
    AvbdDf64 lhx = avbdDf64(0.0f), lhy = avbdDf64(0.0f), lhz = avbdDf64(0.0f);
    uint pinned = 0u;
    for (uint lv = tid; lv < act.vertexCount; lv += 128u)
    {
        const uint v = act.vertexBase + lv;
        const float invM = pxgArenaF(pool.invMass + v * 4u);
        if (!(invM > 0.0f)) { pinned = 1u; break; }
        const AvbdDf64 m = avbdDf64Div(avbdDf64(1.0f), avbdDf64(invM));
        const PxgVec3 x = pxgArenaLdVec3(pool.posCurr + v * 12u);
        const PxgVec3 xh = pxgArenaLdVec3(pool.posHat + v * 12u);
        lm = avbdDf64Add(lm, m);
        lcx = avbdDf64Add(lcx, avbdDf64Mul(m, avbdDf64(x.x)));
        lcy = avbdDf64Add(lcy, avbdDf64Mul(m, avbdDf64(x.y)));
        lcz = avbdDf64Add(lcz, avbdDf64Mul(m, avbdDf64(x.z)));
        lhx = avbdDf64Add(lhx, avbdDf64Mul(m, avbdDf64(xh.x)));
        lhy = avbdDf64Add(lhy, avbdDf64Mul(m, avbdDf64(xh.y)));
        lhz = avbdDf64Add(lhz, avbdDf64Mul(m, avbdDf64(xh.z)));
    }
    const uint b9 = tid * 9u;
    gAvbdVolRedHi[b9 + 0u] = lm.hi;  gAvbdVolRedLo[b9 + 0u] = lm.lo;
    gAvbdVolRedHi[b9 + 1u] = lcx.hi; gAvbdVolRedLo[b9 + 1u] = lcx.lo;
    gAvbdVolRedHi[b9 + 2u] = lcy.hi; gAvbdVolRedLo[b9 + 2u] = lcy.lo;
    gAvbdVolRedHi[b9 + 3u] = lcz.hi; gAvbdVolRedLo[b9 + 3u] = lcz.lo;
    gAvbdVolRedHi[b9 + 4u] = lhx.hi; gAvbdVolRedLo[b9 + 4u] = lhx.lo;
    gAvbdVolRedHi[b9 + 5u] = lhy.hi; gAvbdVolRedLo[b9 + 5u] = lhy.lo;
    gAvbdVolRedHi[b9 + 6u] = lhz.hi; gAvbdVolRedLo[b9 + 6u] = lhz.lo;
    gAvbdVolRedPin[tid] = pinned;
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            const uint o9 = (tid + s) * 9u;
            for (uint c = 0u; c < 7u; ++c)
            {
                AvbdDf64 va; va.hi = gAvbdVolRedHi[b9 + c]; va.lo = gAvbdVolRedLo[b9 + c];
                AvbdDf64 vb; vb.hi = gAvbdVolRedHi[o9 + c]; vb.lo = gAvbdVolRedLo[o9 + c];
                const AvbdDf64 vr = avbdDf64Add(va, vb);
                gAvbdVolRedHi[b9 + c] = vr.hi; gAvbdVolRedLo[b9 + c] = vr.lo;
            }
            gAvbdVolRedPin[tid] |= gAvbdVolRedPin[tid + s];
        }
        pxgStorageGroupBarrier();
    }
    const bool ok = pxgWgUniformB((gAvbdVolRedPin[0] == 0u) && (gAvbdVolRedHi[0] > 1.0e-12f));
    if (ok && tid == 0u)
    {
        AvbdDf64 M; M.hi = gAvbdVolRedHi[0]; M.lo = gAvbdVolRedLo[0];
        const AvbdDf64 invM = avbdDf64Div(avbdDf64(1.0f), M);
        avbdVolShStDf64(dstScalarBase + 0u, M);
        for (uint c = 0u; c < 6u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[1u + c]; vc.lo = gAvbdVolRedLo[1u + c];
            avbdVolShStDf64(dstScalarBase + 2u + c * 2u, avbdDf64Mul(vc, invM));
        }
    }
    pxgStorageGroupBarrier();
    return ok;
}

void avbdVolMacroReduceInertiaWgsl(AvbdVolPoolWgsl pool, AvbdVolActorWgsl act, float invDt2, uint tid, uint dstScalarBase)
{
    const AvbdDf64 cx = avbdVolShLdDf64(dstScalarBase + 2u);
    const AvbdDf64 cy = avbdVolShLdDf64(dstScalarBase + 4u);
    const AvbdDf64 cz = avbdVolShLdDf64(dstScalarBase + 6u);
    AvbdDf64 acc[9];
    for (uint c = 0u; c < 9u; ++c) acc[c] = avbdDf64(0.0f);
    for (uint lv = tid; lv < act.vertexCount; lv += 128u)
    {
        const uint v = act.vertexBase + lv;
        const AvbdDf64 m = avbdDf64Div(avbdDf64(1.0f), avbdDf64(pxgArenaF(pool.invMass + v * 4u)));
        const PxgVec3 x = pxgArenaLdVec3(pool.posCurr + v * 12u);
        const PxgVec3 xh = pxgArenaLdVec3(pool.posHat + v * 12u);
        const AvbdDf64 rx = avbdDf64Sub(avbdDf64(x.x), cx);
        const AvbdDf64 ry = avbdDf64Sub(avbdDf64(x.y), cy);
        const AvbdDf64 rz = avbdDf64Sub(avbdDf64(x.z), cz);
        const AvbdDf64 dx = avbdDf64Sub(avbdDf64(x.x), avbdDf64(xh.x));
        const AvbdDf64 dy = avbdDf64Sub(avbdDf64(x.y), avbdDf64(xh.y));
        const AvbdDf64 dz = avbdDf64Sub(avbdDf64(x.z), avbdDf64(xh.z));
        acc[0] = avbdDf64Add(acc[0], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(ry, ry), avbdDf64Mul(rz, rz))));
        acc[1] = avbdDf64Sub(acc[1], avbdDf64Mul(m, avbdDf64Mul(rx, ry)));
        acc[2] = avbdDf64Sub(acc[2], avbdDf64Mul(m, avbdDf64Mul(rx, rz)));
        acc[3] = avbdDf64Add(acc[3], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(rx, rx), avbdDf64Mul(rz, rz))));
        acc[4] = avbdDf64Sub(acc[4], avbdDf64Mul(m, avbdDf64Mul(ry, rz)));
        acc[5] = avbdDf64Add(acc[5], avbdDf64Mul(m, avbdDf64Add(avbdDf64Mul(rx, rx), avbdDf64Mul(ry, ry))));
        acc[6] = avbdDf64Add(acc[6], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(ry, dz), avbdDf64Mul(rz, dy))));
        acc[7] = avbdDf64Add(acc[7], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(rz, dx), avbdDf64Mul(rx, dz))));
        acc[8] = avbdDf64Add(acc[8], avbdDf64Mul(m, avbdDf64Sub(avbdDf64Mul(rx, dy), avbdDf64Mul(ry, dx))));
    }
    const uint b9 = tid * 9u;
    for (uint c = 0u; c < 9u; ++c) { gAvbdVolRedHi[b9 + c] = acc[c].hi; gAvbdVolRedLo[b9 + c] = acc[c].lo; }
    pxgStorageGroupBarrier();
    for (uint s = 64u; s > 0u; s >>= 1u)
    {
        if (tid < s)
        {
            const uint o9 = (tid + s) * 9u;
            for (uint c = 0u; c < 9u; ++c)
            {
                AvbdDf64 va; va.hi = gAvbdVolRedHi[b9 + c]; va.lo = gAvbdVolRedLo[b9 + c];
                AvbdDf64 vb; vb.hi = gAvbdVolRedHi[o9 + c]; vb.lo = gAvbdVolRedLo[o9 + c];
                const AvbdDf64 vr = avbdDf64Add(va, vb);
                gAvbdVolRedHi[b9 + c] = vr.hi; gAvbdVolRedLo[b9 + c] = vr.lo;
            }
        }
        pxgStorageGroupBarrier();
    }
    if (tid == 0u)
    {
        const AvbdDf64 invDt2D = avbdDf64(invDt2);
        for (uint c = 0u; c < 6u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[c]; vc.lo = gAvbdVolRedLo[c];
            avbdVolShStDf64(dstScalarBase + 14u + c * 2u, vc);
        }
        for (uint c = 0u; c < 3u; ++c)
        {
            AvbdDf64 vc; vc.hi = gAvbdVolRedHi[6u + c]; vc.lo = gAvbdVolRedLo[6u + c];
            avbdVolShStDf64(dstScalarBase + 26u + c * 2u, avbdDf64Mul(vc, invDt2D));
        }
    }
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumeMacroBalanceLaunch(
    uint poolPtr,
    uint sharedDesc,
    uint bodyJointOffsets,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float dt = iter.dt;
    if (pxgWgUniformB(pool.nbActiveActors == 0u || !(dt > 0.0f)))
        return;
    const float invDt2 = 1.0f / (dt * dt);
    const uint tid = gtid.x;

    const uint numCoupleRows = pxgWgUniform((iter.softCouplingRows != 0u && iter.softCouplingCounters != 0u)
        ? min(pxgArenaU(iter.softCouplingCounters + 0u), iter.softCouplingCapacity) : 0u);
    const uint numFemRows = pxgWgUniform((iter.softFemAttachRows != 0u && iter.softCouplingCounters != 0u)
        ? min(pxgArenaU(iter.softCouplingCounters + 8u), iter.softFemAttachCapacity) : 0u);
    const uint nbActive = pxgWgUniform(pool.nbActiveActors);

    for (uint actIdx = 0u; actIdx < nbActive; ++actIdx)
    {
        const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
        if (pxgWgUniformB(pxgArenaU(pool.actorInvalid + actIdx * 4u) != 0u || act.vertexCount < 4u))
            continue;

        if (tid == 0u)
        {
            gAvbdVolShRowCount.store(0u);
            gAvbdVolShFemCount.store(0u);
            gAvbdVolShNbDynRbs = 0u;
            gAvbdVolShNbOtherVols = 0u;
            gAvbdVolShHasLowerVol = 0u;
            gAvbdVolShSolvedVvPair = 0u;
        }
        pxgStorageGroupBarrier();

        for (uint i = tid; i < numCoupleRows; i += 128u)
        {
            const uint rBase = iter.softCouplingRows + i * 176u;
            const uint flags = pxgArenaU(rBase + 76u);
            if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) ==
                (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) &&
                pxgArenaU(rBase + 92u) == act.slot && pxgArenaF(rBase + 44u) > 0.0f)
            {
                const uint pos = gAvbdVolShRowCount.add(1u);
                if (pos < 512u) gAvbdVolShRows[pos] = i;
            }
        }
        for (uint i = tid; i < numFemRows; i += 128u)
        {
            const uint fBase = iter.softFemAttachRows + i * 208u;
            const uint flags = pxgArenaU(fBase + 200u);
            if ((flags & AVBD_FEM_ATT_ACTIVE) != 0u && pxgArenaF(fBase + 12u) > 0.0f)
            {
                const bool s0 = ((flags & AVBD_FEM_ATT_VOL0) != 0u) && (pxgArenaU(fBase + 28u) == act.slot);
                const bool s1 = ((flags & AVBD_FEM_ATT_VOL1) != 0u) && (pxgArenaU(fBase + 44u) == act.slot);
                if (s0 != s1)
                {
                    const uint pos = gAvbdVolShFemCount.add(1u);
                    if (pos < 128u) gAvbdVolShFemRows[pos] = i;
                }
            }
        }
        pxgStorageGroupBarrier();

        const uint shRowCnt = pxgWgUniform(gAvbdVolShRowCount.load());
        const uint shFemCnt = pxgWgUniform(gAvbdVolShFemCount.load());
        if (pxgWgUniformB(shRowCnt == 0u && shFemCnt == 0u))
            continue;

        if (tid == 0u)
        {
            const bool useList = (shRowCnt <= 512u);
            const uint scanLim = useList ? shRowCnt : numCoupleRows;
            for (uint idx = 0u; idx < scanLim && gAvbdVolShNbDynRbs < 4u; ++idx)
            {
                const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                const uint rBase = iter.softCouplingRows + rIdx * 176u;
                const uint flags = pxgArenaU(rBase + 76u);
                if (!useList && ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || pxgArenaU(rBase + 92u) != act.slot || !(pxgArenaF(rBase + 44u) > 0.0f)))
                    continue;
                if ((flags & AVBD_COUPLE_DYNAMIC_RB) == 0u) continue;
                const uint rb = pxgArenaU(rBase + 60u);
                if (rb == 0u || rb >= iter.numRigidBodies || iter.livePoses == 0u || iter.bodiesPrimal == 0u) continue;
                if (pxgArenaU(iter.livePoses + rb * 32u + 12u) == 0u || !(pxgArenaF(iter.bodiesPrimal + rb * 64u + 12u) > 0.0f)) continue;
                if (bodyJointOffsets != 0u && pxgArenaU(bodyJointOffsets + (rb + 1u) * 4u) != pxgArenaU(bodyJointOffsets + rb * 4u)) continue;
                bool dup = false;
                for (uint d = 0u; d < gAvbdVolShNbDynRbs; ++d) if (gAvbdVolShDynRbs[d] == rb) { dup = true; break; }
                if (!dup) { gAvbdVolShDynRbs[gAvbdVolShNbDynRbs] = rb; gAvbdVolShNbDynRbs += 1u; }
            }
            const bool useFemListScan = (shFemCnt <= 128u);
            const uint femScanLim = useFemListScan ? shFemCnt : numFemRows;
            for (uint idx = 0u; idx < femScanLim; ++idx)
            {
                const uint fIdx = useFemListScan ? gAvbdVolShFemRows[idx] : idx;
                const uint fBase = iter.softFemAttachRows + fIdx * 208u;
                const uint flags = pxgArenaU(fBase + 200u);
                if ((flags & AVBD_FEM_ATT_ACTIVE) == 0u || !(pxgArenaF(fBase + 12u) > 0.0f)) continue;
                if ((flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) != (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) continue;
                const uint a0 = pxgArenaU(fBase + 28u), a1 = pxgArenaU(fBase + 44u);
                uint oSlot = PXG_MAX_U32;
                if (a0 == act.slot && a1 != act.slot) oSlot = a1;
                else if (a1 == act.slot && a0 != act.slot) oSlot = a0;
                if (oSlot == PXG_MAX_U32 || pool.slotToActive == 0u || oSlot >= pool.numSoftBodySlots) continue;
                const uint oAct = pxgArenaU(pool.slotToActive + oSlot * 4u);
                if (oAct >= nbActive || oAct == actIdx || pxgArenaU(pool.actorInvalid + oAct * 4u) != 0u) continue;
                if (oAct < actIdx) { gAvbdVolShHasLowerVol = 1u; continue; }
                if (gAvbdVolShNbOtherVols < 4u)
                {
                    bool dup = false;
                    for (uint d = 0u; d < gAvbdVolShNbOtherVols; ++d) if (gAvbdVolShOtherVols[d] == oAct) { dup = true; break; }
                    if (!dup) { gAvbdVolShOtherVols[gAvbdVolShNbOtherVols] = oAct; gAvbdVolShNbOtherVols += 1u; }
                }
            }
        }
        pxgStorageGroupBarrier();

        const uint nbOtherVols = pxgWgUniform(gAvbdVolShNbOtherVols);
        for (uint vp = 0u; vp < nbOtherVols; ++vp)
        {
            const uint oActIdx = pxgWgUniform(gAvbdVolShOtherVols[vp]);
            const AvbdVolActorWgsl oAct = avbdVolLdActorWgsl(pool.actors + oActIdx * 64u);
            if (pxgWgUniformB(oAct.vertexCount < 4u)) continue;
            if (!avbdVolMacroReduceComWgsl(pool, act, tid, 0u)) break;
            if (!avbdVolMacroReduceComWgsl(pool, oAct, tid, 32u)) continue;
            if (tid == 0u) { gAvbdVolShOtherRowCount.store(0u); gAvbdVolShOtherFemCount.store(0u); }
            avbdVolMacroReduceInertiaWgsl(pool, act, invDt2, tid, 0u);
            avbdVolMacroReduceInertiaWgsl(pool, oAct, invDt2, tid, 32u);

            for (uint i = tid; i < numCoupleRows; i += 128u)
            {
                const uint rBase = iter.softCouplingRows + i * 176u;
                const uint flags = pxgArenaU(rBase + 76u);
                if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) &&
                    pxgArenaU(rBase + 92u) == oAct.slot && pxgArenaF(rBase + 44u) > 0.0f)
                {
                    const uint pos = gAvbdVolShOtherRowCount.add(1u);
                    if (pos < 256u) gAvbdVolShOtherRows[pos] = i;
                }
            }
            for (uint i = tid; i < numFemRows; i += 128u)
            {
                const uint fBase = iter.softFemAttachRows + i * 208u;
                const uint flags = pxgArenaU(fBase + 200u);
                if ((flags & AVBD_FEM_ATT_ACTIVE) != 0u && pxgArenaF(fBase + 12u) > 0.0f)
                {
                    const bool s0 = ((flags & AVBD_FEM_ATT_VOL0) != 0u) && (pxgArenaU(fBase + 28u) == oAct.slot);
                    const bool s1 = ((flags & AVBD_FEM_ATT_VOL1) != 0u) && (pxgArenaU(fBase + 44u) == oAct.slot);
                    if (s0 != s1)
                    {
                        const uint pos = gAvbdVolShOtherFemCount.add(1u);
                        if (pos < 128u) gAvbdVolShOtherFemRows[pos] = i;
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (tid == 0u)
            {
                for (uint k = 0u; k < 12u; ++k) gAvbdVolShScalars[64u + k] = 0.0f;
                gAvbdVolShScalars[76u] = 0.0f;
                const PxgVec3 comAF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
                const PxgVec3 comBF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(34u)), avbdDf64ToFloat(avbdVolShLdDf64(36u)), avbdDf64ToFloat(avbdVolShLdDf64(38u)));
                const PxgTransform idt = avbdTransformIdentity();
                const float mAInv = avbdDf64ToFloat(avbdVolShLdDf64(0u)) * invDt2;
                const float mBInv = avbdDf64ToFloat(avbdVolShLdDf64(32u)) * invDt2;

                for (uint z = 0u; z < 144u; ++z) gAvbdVolShH[z] = 0.0f;
                for (uint z = 0u; z < 12u; ++z) gAvbdVolShRhs[z] = 0.0f;
                gAvbdVolShH[0 * 12 + 0] = mAInv; gAvbdVolShH[1 * 12 + 1] = mAInv; gAvbdVolShH[2 * 12 + 2] = mAInv;
                gAvbdVolShH[3 * 12 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                gAvbdVolShH[3 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                gAvbdVolShH[3 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                gAvbdVolShH[4 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                gAvbdVolShH[4 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                gAvbdVolShH[5 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                gAvbdVolShRhs[0] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                gAvbdVolShRhs[1] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                gAvbdVolShRhs[2] = -mAInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                gAvbdVolShRhs[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                gAvbdVolShRhs[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                gAvbdVolShRhs[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                gAvbdVolShH[6 * 12 + 6] = mBInv; gAvbdVolShH[7 * 12 + 7] = mBInv; gAvbdVolShH[8 * 12 + 8] = mBInv;
                gAvbdVolShH[9 * 12 + 9] = avbdDf64ToFloat(avbdVolShLdDf64(46u)) * invDt2;
                gAvbdVolShH[9 * 12 + 10] = avbdDf64ToFloat(avbdVolShLdDf64(48u)) * invDt2;
                gAvbdVolShH[9 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(50u)) * invDt2;
                gAvbdVolShH[10 * 12 + 10] = avbdDf64ToFloat(avbdVolShLdDf64(52u)) * invDt2;
                gAvbdVolShH[10 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(54u)) * invDt2;
                gAvbdVolShH[11 * 12 + 11] = avbdDf64ToFloat(avbdVolShLdDf64(56u)) * invDt2;
                gAvbdVolShRhs[6] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(34u), avbdVolShLdDf64(40u)));
                gAvbdVolShRhs[7] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(36u), avbdVolShLdDf64(42u)));
                gAvbdVolShRhs[8] = -mBInv * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(38u), avbdVolShLdDf64(44u)));
                gAvbdVolShRhs[9] = -avbdDf64ToFloat(avbdVolShLdDf64(58u));
                gAvbdVolShRhs[10] = -avbdDf64ToFloat(avbdVolShLdDf64(60u));
                gAvbdVolShRhs[11] = -avbdDf64ToFloat(avbdVolShLdDf64(62u));

                const bool useListA = (shRowCnt <= 512u);
                const uint scanLimA = useListA ? shRowCnt : numCoupleRows;
                for (uint idx = 0u; idx < scanLimA; ++idx)
                {
                    const uint rIdx = useListA ? gAvbdVolShRows[idx] : idx;
                    const uint rBase = iter.softCouplingRows + rIdx * 176u;
                    if (!useListA && ((pxgArenaU(rBase + 76u) & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || pxgArenaU(rBase + 92u) != act.slot)) continue;
                    avbdVolAccumCouplingMacro12Wgsl(pool, iter, rBase, comAF, 0u, idt);
                }
                const bool useFemA = (shFemCnt <= 128u);
                const uint femLimA = useFemA ? shFemCnt : numFemRows;
                for (uint idx = 0u; idx < femLimA; ++idx)
                {
                    const uint fIdx = useFemA ? gAvbdVolShFemRows[idx] : idx;
                    avbdVolAccumFemMacro12Wgsl(pool, iter.softFemAttachRows + fIdx * 208u, act.slot, comAF, oAct.slot, comBF);
                }

                for (uint z = 0u; z < 36u; ++z) gAvbdVolShH6[z] = 0.0f;
                for (uint z = 0u; z < 6u; ++z) gAvbdVolShRhs6[z] = 0.0f;
                const uint oRowCnt = gAvbdVolShOtherRowCount.load();
                const uint oFemCnt = gAvbdVolShOtherFemCount.load();
                const bool useListB = (oRowCnt <= 256u);
                const uint scanLimB = useListB ? oRowCnt : numCoupleRows;
                for (uint idx = 0u; idx < scanLimB; ++idx)
                {
                    const uint rIdx = useListB ? gAvbdVolShOtherRows[idx] : idx;
                    const uint rBase = iter.softCouplingRows + rIdx * 176u;
                    if (!useListB && ((pxgArenaU(rBase + 76u) & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                        (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || pxgArenaU(rBase + 92u) != oAct.slot)) continue;
                    avbdVolAccumCouplingMacro6Wgsl(pool, iter, rBase, comBF);
                }
                const bool useFemB = (oFemCnt <= 128u);
                const uint femLimB = useFemB ? oFemCnt : numFemRows;
                for (uint idx = 0u; idx < femLimB; ++idx)
                {
                    const uint fIdx = useFemB ? gAvbdVolShOtherFemRows[idx] : idx;
                    const uint fBase = iter.softFemAttachRows + fIdx * 208u;
                    const uint flg = pxgArenaU(fBase + 200u);
                    if (((flg & AVBD_FEM_ATT_VOL0) != 0u && pxgArenaU(fBase + 28u) == act.slot) ||
                        ((flg & AVBD_FEM_ATT_VOL1) != 0u && pxgArenaU(fBase + 44u) == act.slot)) continue;
                    avbdVolAccumFemMacro6Wgsl(pool, fBase, oAct.slot, comBF);
                }
                for (uint a = 0u; a < 6u; ++a)
                {
                    gAvbdVolShRhs[6u + a] += gAvbdVolShRhs6[a];
                    for (uint c = a; c < 6u; ++c)
                        gAvbdVolShH[(6u + a) * 12u + (6u + c)] += gAvbdVolShH6[a * 6u + c];
                }

                if (avbdVolSolveLdlt12Sh(0u))
                {
                    PxgVec3 dcA = pxgVec3(gAvbdVolShDx[0], gAvbdVolShDx[1], gAvbdVolShDx[2]);
                    PxgVec3 dthA = pxgVec3(gAvbdVolShDx[3], gAvbdVolShDx[4], gAvbdVolShDx[5]);
                    PxgVec3 dcB = pxgVec3(gAvbdVolShDx[6], gAvbdVolShDx[7], gAvbdVolShDx[8]);
                    PxgVec3 dthB = pxgVec3(gAvbdVolShDx[9], gAvbdVolShDx[10], gAvbdVolShDx[11]);
                    const float maxAng = max(sqrt(pxgDot(dthA, dthA)), sqrt(pxgDot(dthB, dthB)));
                    if (maxAng > 0.35f)
                    {
                        const float sc = 0.35f / maxAng;
                        dcA = dcA * sc; dthA = dthA * sc; dcB = dcB * sc; dthB = dthB * sc;
                    }
                    if (pxgDot(dcA, dcA) + pxgDot(dthA, dthA) + pxgDot(dcB, dcB) + pxgDot(dthB, dthB) > 1.0e-18f)
                    {
                        gAvbdVolShScalars[64] = dcA.x; gAvbdVolShScalars[65] = dcA.y; gAvbdVolShScalars[66] = dcA.z;
                        gAvbdVolShScalars[67] = dthA.x; gAvbdVolShScalars[68] = dthA.y; gAvbdVolShScalars[69] = dthA.z;
                        gAvbdVolShScalars[70] = dcB.x; gAvbdVolShScalars[71] = dcB.y; gAvbdVolShScalars[72] = dcB.z;
                        gAvbdVolShScalars[73] = dthB.x; gAvbdVolShScalars[74] = dthB.y; gAvbdVolShScalars[75] = dthB.z;
                        gAvbdVolShScalars[76] = 1.0f;
                    }
                }
                gAvbdVolShSolvedVvPair = 1u;
            }
            pxgStorageGroupBarrier();

            if (pxgWgUniformB(!(gAvbdVolShScalars[76] > 0.0f))) continue;

            const PxgVec3 comAF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
            const PxgVec3 comBF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(34u)), avbdDf64ToFloat(avbdVolShLdDf64(36u)), avbdDf64ToFloat(avbdVolShLdDf64(38u)));
            const PxgVec3 dcA = pxgVec3(gAvbdVolShScalars[64], gAvbdVolShScalars[65], gAvbdVolShScalars[66]);
            const PxgVec3 dthA = pxgVec3(gAvbdVolShScalars[67], gAvbdVolShScalars[68], gAvbdVolShScalars[69]);
            const PxgVec3 dcB = pxgVec3(gAvbdVolShScalars[70], gAvbdVolShScalars[71], gAvbdVolShScalars[72]);
            const PxgVec3 dthB = pxgVec3(gAvbdVolShScalars[73], gAvbdVolShScalars[74], gAvbdVolShScalars[75]);
            float acceptAlpha = 0.0f;
            float candAlpha = gAvbdVolShScalars[76];
            for (uint ls = 0u; ls < 5u; ++ls)
            {
                if (tid == 0u) gAvbdVolShPathBad.store(0u);
                pxgStorageGroupBarrier();
                const PxgVec3 stepDcA = dcA * candAlpha;
                const PxgQuat stepQA = avbdVolMacroExpQuat(dthA * candAlpha);
                for (uint lt = tid; lt < act.tetCount; lt += 128u)
                {
                    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, act.tetBase + lt);
                    if (!avbdVolPath(e.shape1, e.shape2, e.shape3,
                        pxgArenaLdVec3(pool.posStart + e.n0 * 12u), pxgArenaLdVec3(pool.posStart + e.n1 * 12u),
                        pxgArenaLdVec3(pool.posStart + e.n2 * 12u), pxgArenaLdVec3(pool.posStart + e.n3 * 12u),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pxgArenaLdVec3(pool.posCurr + e.n0 * 12u) - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pxgArenaLdVec3(pool.posCurr + e.n1 * 12u) - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pxgArenaLdVec3(pool.posCurr + e.n2 * 12u) - comAF),
                        comAF + stepDcA + pxgQuatRotate(stepQA, pxgArenaLdVec3(pool.posCurr + e.n3 * 12u) - comAF)))
                    { gAvbdVolShPathBad.exchange(1u); break; }
                }
                const PxgVec3 stepDcB = dcB * candAlpha;
                const PxgQuat stepQB = avbdVolMacroExpQuat(dthB * candAlpha);
                for (uint lt = tid; lt < oAct.tetCount; lt += 128u)
                {
                    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, oAct.tetBase + lt);
                    if (!avbdVolPath(e.shape1, e.shape2, e.shape3,
                        pxgArenaLdVec3(pool.posStart + e.n0 * 12u), pxgArenaLdVec3(pool.posStart + e.n1 * 12u),
                        pxgArenaLdVec3(pool.posStart + e.n2 * 12u), pxgArenaLdVec3(pool.posStart + e.n3 * 12u),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pxgArenaLdVec3(pool.posCurr + e.n0 * 12u) - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pxgArenaLdVec3(pool.posCurr + e.n1 * 12u) - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pxgArenaLdVec3(pool.posCurr + e.n2 * 12u) - comBF),
                        comBF + stepDcB + pxgQuatRotate(stepQB, pxgArenaLdVec3(pool.posCurr + e.n3 * 12u) - comBF)))
                    { gAvbdVolShPathBad.exchange(1u); break; }
                }
                pxgStorageGroupBarrier();
                if (pxgWgUniformB(gAvbdVolShPathBad.load() == 0u)) { acceptAlpha = candAlpha; break; }
                candAlpha *= 0.5f;
            }
            if (pxgWgUniformB(acceptAlpha > 0.0f))
            {
                const PxgVec3 stepDcA = dcA * acceptAlpha;
                const PxgQuat stepQA = avbdVolMacroExpQuat(dthA * acceptAlpha);
                for (uint lv = tid; lv < act.vertexCount; lv += 128u)
                {
                    const uint v = act.vertexBase + lv;
                    pxgArenaStVec3(pool.posCurr + v * 12u, comAF + stepDcA + pxgQuatRotate(stepQA, pxgArenaLdVec3(pool.posCurr + v * 12u) - comAF));
                }
                const PxgVec3 stepDcB = dcB * acceptAlpha;
                const PxgQuat stepQB = avbdVolMacroExpQuat(dthB * acceptAlpha);
                for (uint lv = tid; lv < oAct.vertexCount; lv += 128u)
                {
                    const uint v = oAct.vertexBase + lv;
                    pxgArenaStVec3(pool.posCurr + v * 12u, comBF + stepDcB + pxgQuatRotate(stepQB, pxgArenaLdVec3(pool.posCurr + v * 12u) - comBF));
                }
                pxgStorageGroupBarrier();
                if (pxgWgUniformB(iter.softFemAttachRows != 0u))
                {
                    for (uint fi = tid; fi < numFemRows; fi += 128u)
                    {
                        const uint fBase = iter.softFemAttachRows + fi * 208u;
                        const uint flg = pxgArenaU(fBase + 200u);
                        if ((flg & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                        const uint a0 = pxgArenaU(fBase + 28u), a1 = pxgArenaU(fBase + 44u);
                        if ((flg & AVBD_FEM_ATT_VOL0) != 0u && (a0 == act.slot || a0 == oAct.slot))
                        {
                            const uint ar = pxgArenaU(fBase + 192u);
                            PxgVec3 p0 = pxgVec3Zero();
                            for (uint m = 0u; m < ar; ++m) p0 = p0 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 96u + m * 4u) * 12u) * pxgArenaF(fBase + 112u + m * 4u);
                            pxgArenaStVec3(fBase + 16u, p0);
                        }
                        if ((flg & AVBD_FEM_ATT_VOL1) != 0u && (a1 == act.slot || a1 == oAct.slot))
                        {
                            const uint ar = pxgArenaU(fBase + 196u);
                            PxgVec3 p1 = pxgVec3Zero();
                            for (uint m = 0u; m < ar; ++m) p1 = p1 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 128u + m * 4u) * 12u) * pxgArenaF(fBase + 144u + m * 4u);
                            pxgArenaStVec3(fBase + 32u, p1);
                        }
                    }
                    pxgStorageGroupBarrier();
                }
            }
        }

        const uint nbDynRbs = pxgWgUniform(gAvbdVolShNbDynRbs);
        if (pxgWgUniformB(nbDynRbs == 0u && (gAvbdVolShSolvedVvPair != 0u || gAvbdVolShHasLowerVol != 0u)))
            continue;

        const uint nbPasses = pxgWgUniform((nbDynRbs > 0u) ? nbDynRbs : 1u);
        for (uint pass = 0u; pass < nbPasses; ++pass)
        {
            if (!avbdVolMacroReduceComWgsl(pool, act, tid, 0u))
                break;
            avbdVolMacroReduceInertiaWgsl(pool, act, invDt2, tid, 0u);

            const uint targetRb = pxgWgUniform((nbDynRbs > 0u) ? gAvbdVolShDynRbs[pass] : 0u);
            if (tid == 0u)
            {
                for (uint k = 0u; k < 12u; ++k) gAvbdVolShScalars[64u + k] = 0.0f;
                gAvbdVolShScalars[76u] = 0.0f;
                const PxgVec3 comF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
                const float mInvDt2 = avbdDf64ToFloat(avbdVolShLdDf64(0u)) * invDt2;
                const bool useList = (shRowCnt <= 512u);
                const uint scanLim = useList ? shRowCnt : numCoupleRows;
                const bool useFemList = (shFemCnt <= 128u);
                const uint femLim = useFemList ? shFemCnt : numFemRows;

                if (targetRb == 0u)
                {
                    for (uint z = 0u; z < 36u; ++z) gAvbdVolShH6[z] = 0.0f;
                    gAvbdVolShH6[0 * 6 + 0] = mInvDt2; gAvbdVolShH6[1 * 6 + 1] = mInvDt2; gAvbdVolShH6[2 * 6 + 2] = mInvDt2;
                    gAvbdVolShH6[3 * 6 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                    gAvbdVolShH6[3 * 6 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                    gAvbdVolShH6[3 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                    gAvbdVolShH6[4 * 6 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                    gAvbdVolShH6[4 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                    gAvbdVolShH6[5 * 6 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                    gAvbdVolShRhs6[0] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                    gAvbdVolShRhs6[1] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                    gAvbdVolShRhs6[2] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                    gAvbdVolShRhs6[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                    gAvbdVolShRhs6[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                    gAvbdVolShRhs6[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                    for (uint idx = 0u; idx < scanLim; ++idx)
                    {
                        const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                        const uint rBase = iter.softCouplingRows + rIdx * 176u;
                        if (!useList && ((pxgArenaU(rBase + 76u) & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || pxgArenaU(rBase + 92u) != act.slot)) continue;
                        avbdVolAccumCouplingMacro6Wgsl(pool, iter, rBase, comF);
                    }
                    for (uint idx = 0u; idx < femLim; ++idx)
                    {
                        const uint fIdx = useFemList ? gAvbdVolShFemRows[idx] : idx;
                        avbdVolAccumFemMacro6Wgsl(pool, iter.softFemAttachRows + fIdx * 208u, act.slot, comF);
                    }
                    if (avbdVolSolveLdlt6Sh())
                    {
                        PxgVec3 dcS = pxgVec3(gAvbdVolShDx[0], gAvbdVolShDx[1], gAvbdVolShDx[2]);
                        PxgVec3 dthS = pxgVec3(gAvbdVolShDx[3], gAvbdVolShDx[4], gAvbdVolShDx[5]);
                        const float angMag = sqrt(pxgDot(dthS, dthS));
                        if (angMag > 0.35f) { const float sc = 0.35f / angMag; dcS = dcS * sc; dthS = dthS * sc; }
                        if (pxgDot(dcS, dcS) + pxgDot(dthS, dthS) > 1.0e-18f)
                        {
                            gAvbdVolShScalars[64] = dcS.x; gAvbdVolShScalars[65] = dcS.y; gAvbdVolShScalars[66] = dcS.z;
                            gAvbdVolShScalars[67] = dthS.x; gAvbdVolShScalars[68] = dthS.y; gAvbdVolShScalars[69] = dthS.z;
                            gAvbdVolShScalars[76] = 1.0f;
                        }
                    }
                }
                else
                {
                    const AvbdBodyPrimalWgsl bp = avbdLdBodyPrimalWgsl(iter.bodiesPrimal + targetRb * 64u);
                    const uint lpBase = iter.livePoses + targetRb * 32u;
                    PxgTransform poseR; poseR.p = pxgArenaLdVec3(lpBase + 0u); poseR.q = pxgArenaLdQuat(lpBase + 16u);

                    for (uint z = 0u; z < 144u; ++z) gAvbdVolShH[z] = 0.0f;
                    for (uint z = 0u; z < 12u; ++z) gAvbdVolShRhs[z] = 0.0f;
                    gAvbdVolShH[0 * 12 + 0] = mInvDt2; gAvbdVolShH[1 * 12 + 1] = mInvDt2; gAvbdVolShH[2 * 12 + 2] = mInvDt2;
                    gAvbdVolShH[3 * 12 + 3] = avbdDf64ToFloat(avbdVolShLdDf64(14u)) * invDt2;
                    gAvbdVolShH[3 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(16u)) * invDt2;
                    gAvbdVolShH[3 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(18u)) * invDt2;
                    gAvbdVolShH[4 * 12 + 4] = avbdDf64ToFloat(avbdVolShLdDf64(20u)) * invDt2;
                    gAvbdVolShH[4 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(22u)) * invDt2;
                    gAvbdVolShH[5 * 12 + 5] = avbdDf64ToFloat(avbdVolShLdDf64(24u)) * invDt2;
                    gAvbdVolShRhs[0] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(2u), avbdVolShLdDf64(8u)));
                    gAvbdVolShRhs[1] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(4u), avbdVolShLdDf64(10u)));
                    gAvbdVolShRhs[2] = -mInvDt2 * avbdDf64ToFloat(avbdDf64Sub(avbdVolShLdDf64(6u), avbdVolShLdDf64(12u)));
                    gAvbdVolShRhs[3] = -avbdDf64ToFloat(avbdVolShLdDf64(26u));
                    gAvbdVolShRhs[4] = -avbdDf64ToFloat(avbdVolShLdDf64(28u));
                    gAvbdVolShRhs[5] = -avbdDf64ToFloat(avbdVolShLdDf64(30u));

                    const float rbM = bp.massInvH2;
                    gAvbdVolShH[6 * 12 + 6] = rbM; gAvbdVolShH[7 * 12 + 7] = rbM; gAvbdVolShH[8 * 12 + 8] = rbM;
                    gAvbdVolShRhs[6] = -rbM * (poseR.p.x - bp.target.x);
                    gAvbdVolShRhs[7] = -rbM * (poseR.p.y - bp.target.y);
                    gAvbdVolShRhs[8] = -rbM * (poseR.p.z - bp.target.z);

                    const PxgMat33 inertiaR = pxgMat33(
                        pxgVec3(bp.i00, bp.i01, bp.i02),
                        pxgVec3(bp.i01, bp.i11, bp.i12),
                        pxgVec3(bp.i02, bp.i12, bp.i22));
                    const AvbdEmbedRotPotential rotPotR = avbdEmbedRotationInertialPotential(bp.rotationTarget, poseR.q, inertiaR);
                    gAvbdVolShH[9 * 12 + 9] = rotPotR.gn00; gAvbdVolShH[9 * 12 + 10] = rotPotR.gn01; gAvbdVolShH[9 * 12 + 11] = rotPotR.gn02;
                    gAvbdVolShH[10 * 12 + 10] = rotPotR.gn11; gAvbdVolShH[10 * 12 + 11] = rotPotR.gn12; gAvbdVolShH[11 * 12 + 11] = rotPotR.gn22;
                    gAvbdVolShRhs[9] = -rotPotR.gradient.x; gAvbdVolShRhs[10] = -rotPotR.gradient.y; gAvbdVolShRhs[11] = -rotPotR.gradient.z;

                    if (iter.bodyRowCounts != 0u && iter.bodyOffsets != 0u && iter.bodyRowIndices != 0u && iter.rowsPrimal != 0u && iter.duals != 0u)
                    {
                        const uint rc = pxgArenaU(iter.bodyRowCounts + targetRb * 4u);
                        if (rc > 0u)
                        {
                            float hRb[21]; for (uint z = 0u; z < 21u; ++z) hRb[z] = 0.0f;
                            float rhsRb[6]; for (uint z = 0u; z < 6u; ++z) rhsRb[z] = 0.0f;
                            const uint cBegin = pxgArenaU(iter.bodyOffsets + targetRb * 4u);
                            for (uint slot = 0u; slot < rc; ++slot)
                                avbdAccumPrimalContactRowWgsl(targetRb, poseR, bp.target, iter, pxgArenaU(iter.bodyRowIndices + (cBegin + slot) * 4u), hRb, rhsRb);
                            for (uint a = 0u; a < 6u; ++a)
                            {
                                gAvbdVolShRhs[6u + a] += rhsRb[a];
                                for (uint c = a; c < 6u; ++c)
                                    gAvbdVolShH[(6u + a) * 12u + (6u + c)] += hRb[avbdSymIdx(a, c)];
                            }
                        }
                    }

                    if (iter.softCouplingCounts != 0u && iter.softCouplingOffsets != 0u && iter.softCouplingRowIds != 0u)
                    {
                        const uint sCnt = pxgArenaU(iter.softCouplingCounts + targetRb * 4u);
                        const uint sBegin = pxgArenaU(iter.softCouplingOffsets + targetRb * 4u);
                        float hOther[21]; for (uint z = 0u; z < 21u; ++z) hOther[z] = 0.0f;
                        float rhsOther[6]; for (uint z = 0u; z < 6u; ++z) rhsOther[z] = 0.0f;
                        bool anyOther = false;
                        for (uint slot = 0u; slot < sCnt; ++slot)
                        {
                            const uint oBase = iter.softCouplingRows + pxgArenaU(iter.softCouplingRowIds + (sBegin + slot) * 4u) * 176u;
                            const uint oFlg = pxgArenaU(oBase + 76u);
                            const float oRho = pxgArenaF(oBase + 44u);
                            if ((oFlg & AVBD_COUPLE_ACTIVE) == 0u || !(oRho > 0.0f)) continue;
                            if ((oFlg & AVBD_COUPLE_IS_VOLUME) != 0u && pxgArenaU(oBase + 92u) == act.slot) continue;
                            anyOther = true;
                            const PxgVec3 rArm = pxgQuatRotate(poseR.q, pxgArenaLdVec3(oBase + 32u));
                            const PxgVec3 oFemPt = pxgArenaLdVec3(oBase + 80u);
                            const PxgVec3 oDual = pxgArenaLdVec3(oBase + 64u);
                            if ((oFlg & AVBD_COUPLE_CONTACT) != 0u)
                            {
                                const PxgVec3 n = pxgArenaLdVec3(oBase + 0u);
                                const PxgVec3 delta = (oFemPt - pxgArenaLdVec3(oBase + 96u)) - ((poseR.p + rArm) - pxgArenaLdVec3(oBase + 48u));
                                const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                                    n, pxgArenaF(oBase + 12u), oRho, pxgArenaF(oBase + 172u), pxgArenaF(oBase + 28u), oDual, delta);
                                const PxgVec3 tau = pxgCross(rArm, ev.force);
                                rhsOther[0] += ev.force.x; rhsOther[1] += ev.force.y; rhsOther[2] += ev.force.z;
                                rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
                                if (ev.sn > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, n, rArm, ev.sn);
                                if (ev.st0 > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, ev.tAxis0, rArm, ev.st0);
                                if (ev.st1 > 0.0f) avbdSoftAccumAxisHessian6Arr(hOther, ev.tAxis1, rArm, ev.st1);
                            }
                            else
                            {
                                const PxgVec3 f = oDual + (oFemPt - (poseR.p + rArm)) * oRho;
                                const PxgVec3 tau = pxgCross(rArm, f);
                                rhsOther[0] += f.x; rhsOther[1] += f.y; rhsOther[2] += f.z;
                                rhsOther[3] += tau.x; rhsOther[4] += tau.y; rhsOther[5] += tau.z;
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(1.0f, 0.0f, 0.0f), rArm, oRho);
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(0.0f, 1.0f, 0.0f), rArm, oRho);
                                avbdSoftAccumAxisHessian6Arr(hOther, pxgVec3(0.0f, 0.0f, 1.0f), rArm, oRho);
                            }
                        }
                        if (anyOther)
                        {
                            for (uint a = 0u; a < 6u; ++a)
                            {
                                gAvbdVolShRhs[6u + a] += rhsOther[a];
                                for (uint c = a; c < 6u; ++c)
                                    gAvbdVolShH[(6u + a) * 12u + (6u + c)] += hOther[avbdSymIdx(a, c)];
                            }
                        }
                    }

                    for (uint idx = 0u; idx < scanLim; ++idx)
                    {
                        const uint rIdx = useList ? gAvbdVolShRows[idx] : idx;
                        const uint rBase = iter.softCouplingRows + rIdx * 176u;
                        if (!useList && ((pxgArenaU(rBase + 76u) & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME)) !=
                            (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_IS_VOLUME) || pxgArenaU(rBase + 92u) != act.slot)) continue;
                        avbdVolAccumCouplingMacro12Wgsl(pool, iter, rBase, comF, targetRb, poseR);
                    }
                    for (uint idx = 0u; idx < femLim; ++idx)
                    {
                        const uint fIdx = useFemList ? gAvbdVolShFemRows[idx] : idx;
                        avbdVolAccumFemMacro12Wgsl(pool, iter.softFemAttachRows + fIdx * 208u, act.slot, comF, PXG_MAX_U32, pxgVec3Zero());
                    }

                    if (avbdVolSolveLdlt12Sh(bp.lockFlags & 0x3Fu))
                    {
                        PxgVec3 dcS = pxgVec3(gAvbdVolShDx[0], gAvbdVolShDx[1], gAvbdVolShDx[2]);
                        PxgVec3 dthS = pxgVec3(gAvbdVolShDx[3], gAvbdVolShDx[4], gAvbdVolShDx[5]);
                        PxgVec3 dpR = pxgVec3(gAvbdVolShDx[6], gAvbdVolShDx[7], gAvbdVolShDx[8]);
                        PxgVec3 dthR = pxgVec3(gAvbdVolShDx[9], gAvbdVolShDx[10], gAvbdVolShDx[11]);
                        const float maxAng = max(sqrt(pxgDot(dthS, dthS)), sqrt(pxgDot(dthR, dthR)));
                        float stepSc = 1.0f;
                        if (maxAng > 0.35f) stepSc = min(stepSc, 0.35f / maxAng);
                        const float linR = sqrt(pxgDot(dpR, dpR));
                        if (linR > 0.50f) stepSc = min(stepSc, 0.50f / linR);
                        if (stepSc < 1.0f) { dcS = dcS * stepSc; dthS = dthS * stepSc; dpR = dpR * stepSc; dthR = dthR * stepSc; }
                        if (pxgDot(dcS, dcS) + pxgDot(dthS, dthS) + pxgDot(dpR, dpR) + pxgDot(dthR, dthR) > 1.0e-18f)
                        {
                            gAvbdVolShScalars[64] = dcS.x; gAvbdVolShScalars[65] = dcS.y; gAvbdVolShScalars[66] = dcS.z;
                            gAvbdVolShScalars[67] = dthS.x; gAvbdVolShScalars[68] = dthS.y; gAvbdVolShScalars[69] = dthS.z;
                            gAvbdVolShScalars[70] = dpR.x; gAvbdVolShScalars[71] = dpR.y; gAvbdVolShScalars[72] = dpR.z;
                            gAvbdVolShScalars[73] = dthR.x; gAvbdVolShScalars[74] = dthR.y; gAvbdVolShScalars[75] = dthR.z;
                            gAvbdVolShScalars[76] = 1.0f;
                        }
                    }
                }
            }
            pxgStorageGroupBarrier();

            if (pxgWgUniformB(!(gAvbdVolShScalars[76] > 0.0f))) continue;

            const PxgVec3 comF = pxgVec3(avbdDf64ToFloat(avbdVolShLdDf64(2u)), avbdDf64ToFloat(avbdVolShLdDf64(4u)), avbdDf64ToFloat(avbdVolShLdDf64(6u)));
            const PxgVec3 dcS = pxgVec3(gAvbdVolShScalars[64], gAvbdVolShScalars[65], gAvbdVolShScalars[66]);
            const PxgVec3 dthS = pxgVec3(gAvbdVolShScalars[67], gAvbdVolShScalars[68], gAvbdVolShScalars[69]);
            const PxgVec3 dpR = pxgVec3(gAvbdVolShScalars[70], gAvbdVolShScalars[71], gAvbdVolShScalars[72]);
            const PxgVec3 dthR = pxgVec3(gAvbdVolShScalars[73], gAvbdVolShScalars[74], gAvbdVolShScalars[75]);
            float acceptAlpha = 0.0f;
            float candAlpha = gAvbdVolShScalars[76];
            for (uint ls = 0u; ls < 5u; ++ls)
            {
                if (tid == 0u) gAvbdVolShPathBad.store(0u);
                pxgStorageGroupBarrier();
                const PxgVec3 stepDc = dcS * candAlpha;
                const PxgQuat stepQ = avbdVolMacroExpQuat(dthS * candAlpha);
                for (uint lt = tid; lt < act.tetCount; lt += 128u)
                {
                    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, act.tetBase + lt);
                    if (!avbdVolPath(e.shape1, e.shape2, e.shape3,
                        pxgArenaLdVec3(pool.posStart + e.n0 * 12u), pxgArenaLdVec3(pool.posStart + e.n1 * 12u),
                        pxgArenaLdVec3(pool.posStart + e.n2 * 12u), pxgArenaLdVec3(pool.posStart + e.n3 * 12u),
                        comF + stepDc + pxgQuatRotate(stepQ, pxgArenaLdVec3(pool.posCurr + e.n0 * 12u) - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pxgArenaLdVec3(pool.posCurr + e.n1 * 12u) - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pxgArenaLdVec3(pool.posCurr + e.n2 * 12u) - comF),
                        comF + stepDc + pxgQuatRotate(stepQ, pxgArenaLdVec3(pool.posCurr + e.n3 * 12u) - comF)))
                    { gAvbdVolShPathBad.exchange(1u); break; }
                }
                pxgStorageGroupBarrier();
                if (pxgWgUniformB(gAvbdVolShPathBad.load() == 0u)) { acceptAlpha = candAlpha; break; }
                candAlpha *= 0.5f;
            }
            if (pxgWgUniformB(acceptAlpha > 0.0f))
            {
                const PxgVec3 stepDc = dcS * acceptAlpha;
                const PxgQuat stepQ = avbdVolMacroExpQuat(dthS * acceptAlpha);
                for (uint lv = tid; lv < act.vertexCount; lv += 128u)
                {
                    const uint v = act.vertexBase + lv;
                    pxgArenaStVec3(pool.posCurr + v * 12u, comF + stepDc + pxgQuatRotate(stepQ, pxgArenaLdVec3(pool.posCurr + v * 12u) - comF));
                }
                if (tid == 0u && targetRb != 0u)
                {
                    const uint lpBase = iter.livePoses + targetRb * 32u;
                    PxgTransform poseR; poseR.p = pxgArenaLdVec3(lpBase + 0u); poseR.q = pxgArenaLdQuat(lpBase + 16u);
                    avbdEmbedApplyDelta(poseR, dpR * acceptAlpha, dthR * acceptAlpha);
                    if (avbdTransformIsFinite(poseR))
                    {
                        pxgArenaStVec3(lpBase + 0u, poseR.p);
                        pxgArenaStQuat(lpBase + 16u, poseR.q);
                    }
                }
                pxgStorageGroupBarrier();
                if (pxgWgUniformB(shFemCnt > 0u && iter.softFemAttachRows != 0u))
                {
                    const bool useFemListWrite = (shFemCnt <= 128u);
                    const uint fLim = useFemListWrite ? shFemCnt : numFemRows;
                    for (uint fi = tid; fi < fLim; fi += 128u)
                    {
                        const uint fIdx = useFemListWrite ? gAvbdVolShFemRows[fi] : fi;
                        const uint fBase = iter.softFemAttachRows + fIdx * 208u;
                        const uint flg = pxgArenaU(fBase + 200u);
                        if ((flg & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                        if ((flg & AVBD_FEM_ATT_VOL0) != 0u && pxgArenaU(fBase + 28u) == act.slot)
                        {
                            const uint ar = pxgArenaU(fBase + 192u);
                            PxgVec3 p0 = pxgVec3Zero();
                            for (uint m = 0u; m < ar; ++m) p0 = p0 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 96u + m * 4u) * 12u) * pxgArenaF(fBase + 112u + m * 4u);
                            pxgArenaStVec3(fBase + 16u, p0);
                        }
                        if ((flg & AVBD_FEM_ATT_VOL1) != 0u && pxgArenaU(fBase + 44u) == act.slot)
                        {
                            const uint ar = pxgArenaU(fBase + 196u);
                            PxgVec3 p1 = pxgVec3Zero();
                            for (uint m = 0u; m < ar; ++m) p1 = p1 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 128u + m * 4u) * 12u) * pxgArenaF(fBase + 144u + m * 4u);
                            pxgArenaStVec3(fBase + 32u, p1);
                        }
                    }
                    pxgStorageGroupBarrier();
                }
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuVolumePrimalColorLaunch(
    uint poolPtr,
    uint sharedDesc,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    if (colorIdx >= pool.nbColors)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint begin = pxgArenaU(pool.globalColorOffsets + colorIdx * 4u);
    const uint end = pxgArenaU(pool.globalColorOffsets + (colorIdx + 1u) * 4u);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    for (uint i = begin + tid; i < end; i += stride)
        avbdVolSolveVertex3x3Wgsl(pool, iter, pxgArenaU(pool.globalColorOrder + i * 4u), iter.dt);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumePrimalFusedLaunch(
    uint poolPtr,
    uint sharedDesc,
    uint sweeps,
    uint parity,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    if (pxgWgUniformB(pool.nbActiveActors == 0u || pool.nbColors == 0u))
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gtid.x;
    const uint uSweeps = pxgWgUniform(sweeps);
    const uint uColors = pxgWgUniform(pool.nbColors);
    const bool hasFem = pxgWgUniformB(iter.softFemAttachRows != 0u && iter.softCouplingCounters != 0u);

    for (uint sw = 0u; sw < uSweeps; ++sw)
    {
        if (hasFem)
        {
            const uint numFem = min(pxgArenaU(iter.softCouplingCounters + 8u), iter.softFemAttachCapacity);
            for (uint a = tid; a < numFem; a += 256u)
            {
                const uint fBase = iter.softFemAttachRows + a * 208u;
                const uint flg = pxgArenaU(fBase + 200u);
                if ((flg & AVBD_FEM_ATT_ACTIVE) == 0u) continue;
                if ((flg & AVBD_FEM_ATT_VOL0) != 0u)
                {
                    const uint ar = pxgArenaU(fBase + 192u);
                    PxgVec3 p0 = pxgVec3Zero();
                    for (uint m = 0u; m < ar; ++m) p0 = p0 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 96u + m * 4u) * 12u) * pxgArenaF(fBase + 112u + m * 4u);
                    pxgArenaStVec3(fBase + 16u, p0);
                }
                if ((flg & AVBD_FEM_ATT_VOL1) != 0u)
                {
                    const uint ar = pxgArenaU(fBase + 196u);
                    PxgVec3 p1 = pxgVec3Zero();
                    for (uint m = 0u; m < ar; ++m) p1 = p1 + pxgArenaLdVec3(pool.posCurr + pxgArenaU(fBase + 128u + m * 4u) * 12u) * pxgArenaF(fBase + 144u + m * 4u);
                    pxgArenaStVec3(fBase + 32u, p1);
                }
            }
            pxgStorageGroupBarrier();
        }
        const bool rev = (((sw + parity) & 1u) != 0u);
        for (uint ci = 0u; ci < uColors; ++ci)
        {
            const uint c = rev ? (uColors - 1u - ci) : ci;
            const uint begin = pxgArenaU(pool.globalColorOffsets + c * 4u);
            const uint end = pxgArenaU(pool.globalColorOffsets + (c + 1u) * 4u);
            for (uint i = begin + tid; i < end; i += 256u)
                avbdVolSolveVertex3x3Wgsl(pool, iter, pxgArenaU(pool.globalColorOrder + i * 4u), iter.dt);
            pxgStorageGroupBarrier();
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeCertifyTetsLaunch(
    uint poolPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint k = tid; k < pool.totalTets; k += stride)
    {
        const uint actIdx = pxgArenaU(pool.tetActor + k * 4u);
        if (pxgArenaU(pool.actorInvalid + actIdx * 4u) != 0u) continue;
        const AvbdVolElemWgsl e = avbdVolLdElemWgsl(pool.elements, k);
        if (!avbdVolPath(e.shape1, e.shape2, e.shape3,
            pxgArenaLdVec3(pool.posStart + e.n0 * 12u), pxgArenaLdVec3(pool.posStart + e.n1 * 12u),
            pxgArenaLdVec3(pool.posStart + e.n2 * 12u), pxgArenaLdVec3(pool.posStart + e.n3 * 12u),
            pxgArenaLdVec3(pool.posCurr + e.n0 * 12u), pxgArenaLdVec3(pool.posCurr + e.n1 * 12u),
            pxgArenaLdVec3(pool.posCurr + e.n2 * 12u), pxgArenaLdVec3(pool.posCurr + e.n3 * 12u)))
            pxgArenaSetU(pool.actorInvalid + actIdx * 4u, pxgArenaU(pool.actorInvalid + actIdx * 4u) | 8u);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumePublishVertsLaunch(
    uint poolPtr,
    uint softBodies,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float invDt = iter.invDtF32;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    for (uint a = tid; a < pool.nbActiveActors; a += stride)
    {
        const uint inv = pxgArenaU(pool.actorInvalid + a * 4u);
        if (inv != 0u)
        {
            if (pool.failure != 0u)
                pxgArenaSetU(pool.failure, pxgArenaU(pool.failure) | inv);
            pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | 2u);
        }
    }

    for (uint v = tid; v < pool.totalVerts; v += stride)
    {
        const uint actIdx = pxgArenaU(pool.vertexActor + v * 4u);
        if (pxgArenaU(pool.actorInvalid + actIdx * 4u) != 0u) continue;
        const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
        const uint sbBase = softBodies + act.slot * 432u;
        const uint simPosArr = pxgArenaU(sbBase + 96u);
        const uint simVelArr = pxgArenaU(sbBase + 88u);
        const uint localV = pxgArenaU(pool.vertexLocalId + v * 4u);
        const float invM = pxgArenaF(pool.invMass + v * 4u);
        const PxgVec3 x = pxgArenaLdVec3(pool.posCurr + v * 12u);
        PxgVec3 vel = (x - pxgArenaLdVec3(pool.posStart + v * 12u)) * invDt;
        if (act.maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vel, vel);
            const float limSq = act.maxLinearVelocity * act.maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vel = vel * (act.maxLinearVelocity * rsqrt(vSq));
        }
        pxgArenaStFloat4(simPosArr + localV * 16u, float4(x.x, x.y, x.z, invM));
        pxgArenaStFloat4(simVelArr + localV * 16u, float4(vel.x, vel.y, vel.z, invM));
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuVolumeSyncCollMeshLaunch(
    uint poolPtr,
    uint softBodies,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdVolPoolWgsl pool = avbdVolLdPoolWgsl(poolPtr);
    const uint actIdx = gid.x;
    if (actIdx >= pool.nbActiveActors || pxgArenaU(pool.actorInvalid + actIdx * 4u) != 0u)
        return;
    const AvbdVolActorWgsl act = avbdVolLdActorWgsl(pool.actors + actIdx * 64u);
    const uint sbBase = softBodies + act.slot * 432u;
    const uint pArr = pxgArenaU(sbBase + 96u);
    const uint collArr = pxgArenaU(sbBase + 64u);
    const uint simTetArr = pxgArenaU(sbBase + 80u);
    const uint baryArr = pxgArenaU(sbBase + 216u);
    const uint remapArr = pxgArenaU(sbBase + 224u);
    const uint numVerts = pxgArenaU(sbBase + 364u);
    for (uint i = gtid.x; i < numVerts; i += 256u)
    {
        const uint4 tet = pxgArenaLdUint4(simTetArr + pxgArenaU(remapArr + i * 4u) * 16u);
        const float4 w = pxgArenaLdFloat4(baryArr + i * 16u);
        const float origW = pxgArenaF(collArr + i * 16u + 12u);
        const float4 c =
            pxgArenaLdFloat4(pArr + tet.x * 16u) * w.x +
            pxgArenaLdFloat4(pArr + tet.y * 16u) * w.y +
            pxgArenaLdFloat4(pArr + tet.z * 16u) * w.z +
            pxgArenaLdFloat4(pArr + tet.w * 16u) * w.w;
        pxgArenaStFloat4(collArr + i * 16u, float4(c.x, c.y, c.z, origW));
    }
}

#endif // PXG_WGSL
#endif // PXG_SOLVER_AVBD_VOLUME_SLANG_H
