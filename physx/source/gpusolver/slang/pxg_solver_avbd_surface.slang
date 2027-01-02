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
// Slang port of CUDA/avbdSurfaceRows.cuh, CUDA/avbdSoftRigid.cuh (standalone
// cloth helpers), CUDA/avbdSolver.cu (surface batch/coop/publish launches),
// and lowleveldynamics/src/avbd/surface/* (SurfacePrimal, SurfaceOgc,
// SurfaceSupport, SurfaceBasis, SurfaceEndPlane, SurfacePairDomain,
// SurfacePairBatch, SurfacePlaneRanges, SurfaceAxisBounds, SurfaceRowSeed).
// Targets both Vulkan 1.2 SPIR-V (!PXG_WGSL) and WebGPU WGSL (PXG_WGSL) with
// zero hardware FP64, zero 64-bit atomics, and strictly uniform WGSL barriers.

#ifndef PXG_SOLVER_AVBD_SURFACE_SLANG_H
#define PXG_SOLVER_AVBD_SURFACE_SLANG_H

static const uint AVBD_SURF_MAX_TRI_ID = 0xFFFFFu;
static const float AVBD_SURF_EPS_F32 = 1.192092896e-7f;

// ===========================================================================
// Shared pure-math helpers (SPIR-V + WGSL)
// ===========================================================================

bool avbdSurfIsVertexType(float4 b)
{
    return (b.x == 0.0f) && (b.y == 0.0f) && (b.z == 0.0f) && (b.w == 0.0f);
}

float avbdSurfHypot(float a, float b)
{
    const float ax = abs(a);
    const float bx = abs(b);
    const float hi = max(ax, bx);
    const float lo = min(ax, bx);
    if (!(hi > 0.0f))
        return 0.0f;
    const float r = lo / hi;
    return hi * sqrt(1.0f + r * r);
}

float avbdSurfVec3AbsMax(PxgVec3 v)
{
    return max(abs(v.x), max(abs(v.y), abs(v.z)));
}

PxgVec3 avbdSurfVec3Min(PxgVec3 a, PxgVec3 b)
{
    return pxgVec3(min(a.x, b.x), min(a.y, b.y), min(a.z, b.z));
}

PxgVec3 avbdSurfVec3Max(PxgVec3 a, PxgVec3 b)
{
    return pxgVec3(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z));
}

PxgVec3 avbdSurfVec3Abs(PxgVec3 v)
{
    return pxgVec3(abs(v.x), abs(v.y), abs(v.z));
}

float avbdSurfVec3Comp(PxgVec3 v, uint k)
{
    return (k == 0u) ? v.x : ((k == 1u) ? v.y : v.z);
}

uint avbdSurfTriNode(uint4 tri, uint k)
{
    return (k == 0u) ? tri.x : ((k == 1u) ? tri.y : tri.z);
}

float avbdSurfOgcNormalResolvent(float trial, float rho, float r, float kc)
{
    if (!(r > 0.0f))
        return max(0.0f, trial);
    const float soft = (trial + rho * r) / (1.0f + rho / kc);
    if (soft <= 0.0f)
        return 0.0f;
    const float tau = 0.5f * r;
    if (soft <= kc * (r - tau))
        return soft;
    const float product = rho * kc * tau * (r - tau);
    const float root = avbdSurfHypot(trial, 2.0f * sqrt(max(0.0f, product)));
    return (trial >= 0.0f) ? (0.5f * (trial + root)) : (2.0f * product / max(1.0e-30f, root - trial));
}

struct AvbdSurfOgcAct
{
    float energy;
    float force;
    float hessian;
};

AvbdSurfOgcAct avbdSurfOgcNormalEnvelope(float d, float lambda, float rho, float r, float kc)
{
    AvbdSurfOgcAct res;
    res.energy = 0.0f;
    res.force = 0.0f;
    res.hessian = 0.0f;
    if (!(rho > 0.0f))
        return res;
    const float f = avbdSurfOgcNormalResolvent(-lambda - rho * d, rho, r, kc);
    if (!(f > 0.0f))
        return res;
    res.force = f;
    if (!(r > 0.0f))
    {
        res.energy = 0.5f * f * (f / rho);
        res.hessian = rho;
        return res;
    }
    const float tau = 0.5f * r;
    const float transition = kc * tau;
    if (f <= transition)
    {
        res.energy = 0.5f * f * (f / kc + f / rho);
        res.hessian = rho / (1.0f + rho / kc);
    }
    else
    {
        const float A = transition * tau;
        res.energy = 0.5f * A + A * (log(f) - log(transition)) + 0.5f * f * (f / rho);
        res.hessian = rho / (1.0f + (rho / f) * (A / f));
    }
    return res;
}

bool avbdSurfMembrane(
    bool withMetric,
    PxgVec3 shape0, PxgVec3 shape1, PxgVec3 shape2,
    float restArea, float mu, float lambda,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2,
    uint k, inout PxgVec3 g, inout PxgMat33 H)
{
    const PxgVec3 e10 = x1 - x0;
    const PxgVec3 e20 = x2 - x0;
    const PxgVec3 a = e10 * shape1.x + e20 * shape2.x;
    const PxgVec3 b = e10 * shape1.y + e20 * shape2.y;
    const PxgVec3 area = pxgCross(a, b);
    const float J = sqrt(pxgDot(area, area));
    if (!(J > 0.0f) || !avbdIsFiniteF(J))
        return false;
    const PxgVec3 n = area * (1.0f / J);
    const float T = sqrt(pxgDot(a, a) + pxgDot(b, b) + 2.0f * J);
    if (!(T > 0.0f))
        return false;
    const PxgVec3 da = a - (a + pxgCross(b, n)) * (1.0f / T);
    const PxgVec3 db = b - (b + pxgCross(n, a)) * (1.0f / T);
    const PxgVec3 sk = (k == 0u) ? shape0 : ((k == 1u) ? shape1 : shape2);
    const float s = sk.x;
    const float h = sk.y;
    const float u = 2.0f * mu * restArea;
    const float l = lambda * restArea;
    const PxgVec3 arm = b * s - a * h;
    g = g + (da * s + db * h) * u + pxgCross(arm, n) * (l * (J - 1.0f));
    if (withMetric)
    {
        const float arm2 = pxgDot(arm, arm);
        const float shape2 = s * s + h * h;
        const float frozen = u * shape2 + l * arm2;
        const float ratio = arm2 / J;
        const float released = u * (shape2 + ratio) / T + l * ratio;
        if (!(arm2 > 0.0f))
            return false;
        const PxgVec3 along = arm * rsqrt(arm2);
        const PxgVec3 across = pxgCross(n, along);
        H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(along, along), u * shape2));
        H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(across, across), frozen));
        H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(n, n), max(0.0f, frozen - released)));
    }
    return true;
}

bool avbdSurfHingeSample(
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3,
    float restLength, float restCos, float restSin, float bend, uint corner,
    out PxgVec3 outGrad, out PxgMat33 outMetric)
{
    outGrad = pxgVec3Zero();
    outMetric = avbdVolMat33Diag(0.0f);
    if (!(bend >= 0.0f && restLength > 0.0f))
        return false;
    if (!avbdIsFiniteV3(x0) || !avbdIsFiniteV3(x1) || !avbdIsFiniteV3(x2) || !avbdIsFiniteV3(x3))
        return false;
    const PxgVec3 e = x0 - x2;
    const PxgVec3 f = x1 - x2;
    const PxgVec3 h = x3 - x2;
    PxgVec3 n0 = pxgCross(h, e);
    PxgVec3 n1 = pxgCross(f, h);
    const float r0 = sqrt(pxgDot(n0, n0));
    const float r1 = sqrt(pxgDot(n1, n1));
    const float length = sqrt(pxgDot(h, h));
    if (!(r0 > 0.0f && r1 > 0.0f && length > 0.0f))
        return false;
    n0 = n0 * (1.0f / r0);
    n1 = n1 * (1.0f / r1);
    const PxgVec3 axis = h * (1.0f / length);
    const float cosine = pxgDot(n0, n1);
    const float sine = pxgDot(axis, pxgCross(n0, n1));
    const float k = bend * restLength;
    const float w0 = (corner == 0u) ? 1.0f : 0.0f;
    const float w1 = (corner == 1u) ? 1.0f : 0.0f;
    const float w2 = (corner == 2u) ? 1.0f : 0.0f;
    const float w3 = (corner == 3u) ? 1.0f : 0.0f;
    const float edge = w3 - w2;
    const PxgVec3 dTheta =
        n0 * ((edge * pxgDot(axis, e) - (w0 - w2) * length) / r0) +
        n1 * ((edge * pxgDot(axis, f) - (w1 - w2) * length) / r1);
    outGrad = dTheta * (k * (sine * restCos - cosine * restSin));
    outMetric = avbdVolMat33Scale(avbdVolOuter(dTheta, dTheta), k);
    return avbdIsFiniteV3(outGrad) &&
        avbdIsFiniteV3(outMetric.column0) && avbdIsFiniteV3(outMetric.column1) && avbdIsFiniteV3(outMetric.column2);
}

void avbdSurfForce(
    PxgVec3 normal, float gap, float rho, PxgVec3 dual, float friction, PxgVec3 delta,
    out PxgVec3 force, out float normalSlope, out float tangentSlope)
{
    const float motion = pxgDot(delta, normal);
    const AvbdContactPotential norm = avbdUnilateralContactPotential(
        gap + motion, rho, pxgDot(dual, normal), -PXG_MAX_F32);
    const float fn = norm.gradient;
    normalSlope = (fn < 0.0f) ? rho : 0.0f;
    const PxgVec3 slip = delta - normal * motion;
    const float tangentMetric = rho / AVBD_CONTACT_CONDITIONING;
    const PxgVec3 tang = dual - normal * pxgDot(dual, normal) + slip * tangentMetric;
    const float length = sqrt(pxgDot(tang, tang));
    const float cap = friction * max(-fn, 0.0f);
    const float scale = (length > cap && length > 0.0f) ? (cap / length) : 1.0f;
    tangentSlope = (cap > 0.0f) ? (tangentMetric * scale) : 0.0f;
    force = normal * fn + tang * scale;
}

PxgVec3 avbdSurfClipCapsule(PxgVec3 start, PxgVec3 travel, float travelSq, float radius, PxgVec3 p)
{
    const float t = (travelSq > 0.0f) ? clamp(pxgDot(p - start, travel) / travelSq, 0.0f, 1.0f) : 0.0f;
    const PxgVec3 a = start + travel * t;
    const PxgVec3 corr = p - a;
    const float normSq = pxgDot(corr, corr);
    if (normSq > radius * radius)
        return a + corr * (radius * rsqrt(normSq));
    return p;
}

struct AvbdSurfBox
{
    PxgVec3 lo;
    PxgVec3 hi;
};

AvbdSurfBox avbdSurfBoxEmpty()
{
    AvbdSurfBox b;
    b.lo = pxgVec3(PXG_MAX_F32, PXG_MAX_F32, PXG_MAX_F32);
    b.hi = pxgVec3(-PXG_MAX_F32, -PXG_MAX_F32, -PXG_MAX_F32);
    return b;
}

AvbdSurfBox avbdSurfBoxMerge(AvbdSurfBox a, AvbdSurfBox b)
{
    AvbdSurfBox o;
    o.lo = avbdSurfVec3Min(a.lo, b.lo);
    o.hi = avbdSurfVec3Max(a.hi, b.hi);
    return o;
}

bool avbdSurfBoxOverlaps(AvbdSurfBox a, AvbdSurfBox b)
{
    return (a.lo.x <= b.hi.x) && (a.hi.x >= b.lo.x) &&
           (a.lo.y <= b.hi.y) && (a.hi.y >= b.lo.y) &&
           (a.lo.z <= b.hi.z) && (a.hi.z >= b.lo.z);
}

struct AvbdSurfPairAxis
{
    PxgVec3 n;
    float startA;
    float startB;
    float endA;
    float endB;
    float room;
    float gap;
};

bool avbdSurfTryAxis(
    uint split, uint size, PxgVec3 nIn,
    PxgVec3 x[6], PxgVec3 y[6],
    float freeRadius, inout AvbdSurfPairAxis best)
{
    const float len = sqrt(pxgDot(nIn, nIn));
    if (!(len > 0.0f))
        return false;
    const PxgVec3 n = nIn * (1.0f / len);
    float minX0 = PXG_MAX_F32, minX1 = PXG_MAX_F32;
    float maxX0 = -PXG_MAX_F32, maxX1 = -PXG_MAX_F32;
    float minY0 = PXG_MAX_F32, minY1 = PXG_MAX_F32;
    float maxY0 = -PXG_MAX_F32, maxY1 = -PXG_MAX_F32;
    for (uint k = 0u; k < size; ++k)
    {
        const float u = pxgDot(n, x[k]);
        const float v = pxgDot(n, y[k]);
        if (k < split)
        {
            minX0 = min(minX0, u); maxX0 = max(maxX0, u);
            minY0 = min(minY0, v); maxY0 = max(maxY0, v);
        }
        else
        {
            minX1 = min(minX1, u); maxX1 = max(maxX1, u);
            minY1 = min(minY1, v); maxY1 = max(maxY1, v);
        }
    }
    for (uint side = 0u; side < 2u; ++side)
    {
        const float a = (side != 0u) ? (-maxX0) : minX0;
        const float b = (side != 0u) ? (-minX1) : maxX1;
        const float c = (side != 0u) ? (-maxY0) : minY0;
        const float d = (side != 0u) ? (-minY1) : maxY1;
        const float room = min(a, c) - max(b, d);
        if (room > freeRadius)
            return true;
        if (a > b && ((a - b) > best.gap || ((a - b) == best.gap && room > best.room)))
        {
            best.n = (side != 0u) ? (n * -1.0f) : n;
            best.startA = a;
            best.startB = b;
            best.endA = c;
            best.endB = d;
            best.room = room;
            best.gap = a - b;
        }
    }
    return false;
}

struct AvbdSurfSym3
{
    float d0, d1, d2;
    float s01, s02, s12;
};

AvbdSurfSym3 avbdSurfSym3Zero()
{
    AvbdSurfSym3 m = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    return m;
}

AvbdSurfSym3 avbdSurfSym3Diag(float d)
{
    AvbdSurfSym3 m = { d, d, d, 0.0f, 0.0f, 0.0f };
    return m;
}

void avbdSurfSym3AddDiag(inout AvbdSurfSym3 H, float d)
{
    H.d0 += d; H.d1 += d; H.d2 += d;
}

void avbdSurfSym3AddOuter(inout AvbdSurfSym3 H, PxgVec3 v, float s)
{
    const float sx = v.x * s;
    const float sy = v.y * s;
    const float sz = v.z * s;
    H.d0 += v.x * sx;
    H.d1 += v.y * sy;
    H.d2 += v.z * sz;
    H.s01 += v.x * sy;
    H.s02 += v.x * sz;
    H.s12 += v.y * sz;
}

void avbdSurfSym3AddMat33(inout AvbdSurfSym3 H, PxgMat33 m, float s)
{
    H.d0 += m.column0.x * s;
    H.d1 += m.column1.y * s;
    H.d2 += m.column2.z * s;
    H.s01 += m.column0.y * s;
    H.s02 += m.column0.z * s;
    H.s12 += m.column1.z * s;
}

PxgVec3 avbdSurfSym3Mul(AvbdSurfSym3 H, PxgVec3 v)
{
    return pxgVec3(
        H.d0 * v.x + H.s01 * v.y + H.s02 * v.z,
        H.s01 * v.x + H.d1 * v.y + H.s12 * v.z,
        H.s02 * v.x + H.s12 * v.y + H.d2 * v.z);
}

bool avbdSurfFactorSym3(AvbdSurfSym3 A, out AvbdSurfSym3 L, float minDiag = 0.0f)
{
    L = avbdSurfSym3Zero();
    if (!avbdIsFiniteF(A.d0) || !avbdIsFiniteF(A.d1) || !avbdIsFiniteF(A.d2) ||
        !avbdIsFiniteF(A.s01) || !avbdIsFiniteF(A.s02) || !avbdIsFiniteF(A.s12))
        return false;
    const float d00 = max(A.d0, minDiag);
    if (!(d00 > 0.0f)) return false;
    const float l00 = sqrt(d00);
    const float inv0 = 1.0f / l00;
    const float l10 = A.s01 * inv0;
    const float l20 = A.s02 * inv0;
    const float d11 = max(A.d1 - l10 * l10, minDiag);
    if (!(d11 > 0.0f) || !avbdIsFiniteF(d11)) return false;
    const float l11 = sqrt(d11);
    const float inv1 = 1.0f / l11;
    const float l21 = (A.s12 - l20 * l10) * inv1;
    const float d22 = max(A.d2 - l20 * l20 - l21 * l21, minDiag);
    if (!(d22 > 0.0f) || !avbdIsFiniteF(d22)) return false;
    const float l22 = sqrt(d22);
    L.d0 = inv0;
    L.d1 = inv1;
    L.d2 = 1.0f / l22;
    L.s01 = l10;
    L.s02 = l20;
    L.s12 = l21;
    return true;
}

bool avbdSurfApplySym3(AvbdSurfSym3 L, PxgVec3 g, out PxgVec3 step)
{
    const float y0 = (-g.x) * L.d0;
    const float y1 = (-g.y - L.s01 * y0) * L.d1;
    const float y2 = (-g.z - L.s02 * y0 - L.s12 * y1) * L.d2;
    const float x2 = y2 * L.d2;
    const float x1 = (y1 - L.s12 * x2) * L.d1;
    const float x0 = (y0 - L.s01 * x1 - L.s02 * x2) * L.d0;
    step = pxgVec3(x0, x1, x2);
    return avbdIsFiniteV3(step);
}

bool avbdSurfMembraneSym3(
    bool withMetric,
    PxgVec3 shape0, PxgVec3 shape1, PxgVec3 shape2,
    float restArea, float mu, float lambda,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2,
    uint k, inout PxgVec3 g, inout AvbdSurfSym3 H)
{
    const PxgVec3 e10 = x1 - x0;
    const PxgVec3 e20 = x2 - x0;
    const PxgVec3 a = e10 * shape1.x + e20 * shape2.x;
    const PxgVec3 b = e10 * shape1.y + e20 * shape2.y;
    const PxgVec3 area = pxgCross(a, b);
    const float J = sqrt(pxgDot(area, area));
    if (!(J > 0.0f) || !avbdIsFiniteF(J))
        return false;
    const PxgVec3 n = area * (1.0f / J);
    const float T = sqrt(pxgDot(a, a) + pxgDot(b, b) + 2.0f * J);
    if (!(T > 0.0f))
        return false;
    const float invT = 1.0f / T;
    const PxgVec3 da = a - (a + pxgCross(b, n)) * invT;
    const PxgVec3 db = b - (b + pxgCross(n, a)) * invT;
    const PxgVec3 sk = (k == 0u) ? shape0 : ((k == 1u) ? shape1 : shape2);
    const float s = sk.x;
    const float h = sk.y;
    const float u = 2.0f * mu * restArea;
    const float l = lambda * restArea;
    const PxgVec3 arm = b * s - a * h;
    g = g + (da * s + db * h) * u + pxgCross(arm, n) * (l * (J - 1.0f));
    if (withMetric)
    {
        const float arm2 = pxgDot(arm, arm);
        if (!(arm2 > 0.0f))
            return false;
        const float shape2 = s * s + h * h;
        const float frozen = u * shape2 + l * arm2;
        const float ratio = arm2 / J;
        const float released = u * (shape2 + ratio) * invT + l * ratio;
        const PxgVec3 along = arm * rsqrt(arm2);
        const PxgVec3 across = pxgCross(n, along);
        avbdSurfSym3AddOuter(H, along, u * shape2);
        avbdSurfSym3AddOuter(H, across, frozen);
        avbdSurfSym3AddOuter(H, n, max(0.0f, frozen - released));
    }
    return true;
}

bool avbdSurfHingeSym3(
    bool withMetric,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3,
    float restLength, float restCos, float restSin, float bend, uint corner,
    inout PxgVec3 g, inout AvbdSurfSym3 H)
{
    if (!(bend >= 0.0f && restLength > 0.0f))
        return false;
    const PxgVec3 e = x0 - x2;
    const PxgVec3 f = x1 - x2;
    const PxgVec3 h = x3 - x2;
    PxgVec3 n0 = pxgCross(h, e);
    PxgVec3 n1 = pxgCross(f, h);
    const float r0 = sqrt(pxgDot(n0, n0));
    const float r1 = sqrt(pxgDot(n1, n1));
    const float length = sqrt(pxgDot(h, h));
    if (!(r0 > 0.0f && r1 > 0.0f && length > 0.0f))
        return false;
    n0 = n0 * (1.0f / r0);
    n1 = n1 * (1.0f / r1);
    const PxgVec3 axis = h * (1.0f / length);
    const float cosine = pxgDot(n0, n1);
    const float sine = pxgDot(axis, pxgCross(n0, n1));
    const float k = bend * restLength;
    const float w0 = (corner == 0u) ? 1.0f : 0.0f;
    const float w1 = (corner == 1u) ? 1.0f : 0.0f;
    const float w2 = (corner == 2u) ? 1.0f : 0.0f;
    const float w3 = (corner == 3u) ? 1.0f : 0.0f;
    const float edge = w3 - w2;
    const PxgVec3 dTheta =
        n0 * ((edge * pxgDot(axis, e) - (w0 - w2) * length) / r0) +
        n1 * ((edge * pxgDot(axis, f) - (w1 - w2) * length) / r1);
    const PxgVec3 hg = dTheta * (k * (sine * restCos - cosine * restSin));
    if (!avbdIsFiniteV3(hg))
        return false;
    g = g + hg;
    if (withMetric)
    {
        if (!avbdIsFiniteV3(dTheta))
            return false;
        avbdSurfSym3AddOuter(H, dTheta, k);
    }
    return true;
}

static const uint AVBD_SURF_TABLE_STRIDE = 960u;

bool avbdSurfMembraneCompactSym3(
    bool withMetric,
    float4 sh, float u, float l,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2,
    float s, float h, inout PxgVec3 g, inout AvbdSurfSym3 H)
{
    const PxgVec3 e10 = x1 - x0;
    const PxgVec3 e20 = x2 - x0;
    const PxgVec3 a = e10 * sh.x + e20 * sh.z;
    const PxgVec3 b = e10 * sh.y + e20 * sh.w;
    const PxgVec3 area = pxgCross(a, b);
    const float J = sqrt(pxgDot(area, area));
    if (!(J > 0.0f) || !avbdIsFiniteF(J))
        return false;
    const PxgVec3 n = area * (1.0f / J);
    const float T = sqrt(pxgDot(a, a) + pxgDot(b, b) + 2.0f * J);
    if (!(T > 0.0f))
        return false;
    const float invT = 1.0f / T;
    const PxgVec3 da = a - (a + pxgCross(b, n)) * invT;
    const PxgVec3 db = b - (b + pxgCross(n, a)) * invT;
    const PxgVec3 arm = b * s - a * h;
    g = g + (da * s + db * h) * u + pxgCross(arm, n) * (l * (J - 1.0f));
    if (withMetric)
    {
        const float arm2 = pxgDot(arm, arm);
        if (!(arm2 > 0.0f))
            return false;
        const float shape2 = s * s + h * h;
        const float frozen = u * shape2 + l * arm2;
        const float ratio = arm2 / J;
        // Exact SPD-projected normal curvature: zero when slack/compressed,
        // exact geometric tension stiffness when stretched.
        const float released = u * (shape2 + ratio) * invT + l * ratio;
        const PxgVec3 along = arm * rsqrt(arm2);
        const PxgVec3 across = pxgCross(n, along);
        avbdSurfSym3AddOuter(H, along, u * shape2);
        avbdSurfSym3AddOuter(H, across, frozen);
        avbdSurfSym3AddOuter(H, n, max(0.0f, frozen - released));
    }
    return true;
}

bool avbdSurfHingeCompactSym3(
    bool withMetric,
    PxgVec3 x0, PxgVec3 x1, PxgVec3 x2, PxgVec3 x3,
    float4 hr, uint corner,
    inout PxgVec3 g, inout AvbdSurfSym3 H)
{
    const float k = hr.x;
    if (!(k >= 0.0f && hr.w > 0.0f))
        return false;
    const PxgVec3 e = x0 - x2;
    const PxgVec3 f = x1 - x2;
    const PxgVec3 h = x3 - x2;
    PxgVec3 n0 = pxgCross(h, e);
    PxgVec3 n1 = pxgCross(f, h);
    const float r0 = sqrt(pxgDot(n0, n0));
    const float r1 = sqrt(pxgDot(n1, n1));
    const float length = sqrt(pxgDot(h, h));
    if (!(r0 > 0.0f && r1 > 0.0f && length > 0.0f))
        return false;
    n0 = n0 * (1.0f / r0);
    n1 = n1 * (1.0f / r1);
    const PxgVec3 axis = h * (1.0f / length);
    const float cosine = pxgDot(n0, n1);
    const float sine = pxgDot(axis, pxgCross(n0, n1));
    const float w0 = (corner == 0u) ? 1.0f : 0.0f;
    const float w1 = (corner == 1u) ? 1.0f : 0.0f;
    const float w2 = (corner == 2u) ? 1.0f : 0.0f;
    const float w3 = (corner == 3u) ? 1.0f : 0.0f;
    const float edge = w3 - w2;
    const PxgVec3 dTheta =
        n0 * ((edge * pxgDot(axis, e) - (w0 - w2) * length) / r0) +
        n1 * ((edge * pxgDot(axis, f) - (w1 - w2) * length) / r1);
    const PxgVec3 hg = dTheta * (k * (sine * hr.y - cosine * hr.z));
    if (!avbdIsFiniteV3(hg))
        return false;
    g = g + hg;
    if (withMetric)
    {
        if (!avbdIsFiniteV3(dTheta))
            return false;
        avbdSurfSym3AddOuter(H, dTheta, k);
    }
    return true;
}

struct AvbdSurfTriplet
{
    PxgVec3 a;
    PxgVec3 b;
    PxgVec3 c;
};

struct AvbdSurfSweepSide
{
    AvbdSurfTriplet x;
    AvbdSurfTriplet y;
};

struct AvbdSurfSideBounds
{
    float3 floorD;
    float3 slack;
    float3 weight;
    float limit;
    float gapLower;
};

float avbdSurfF3Min(float3 v) { return min(v.x, min(v.y, v.z)); }
float avbdSurfF3Max(float3 v) { return max(v.x, max(v.y, v.z)); }

float3 avbdSurfProject3(AvbdSurfTriplet t, PxgVec3 n)
{
    return float3(pxgDot(n, t.a), pxgDot(n, t.b), pxgDot(n, t.c));
}

PxgVec3 avbdSurfCenter3(AvbdSurfTriplet t, uint size)
{
    return (size == 3u) ? ((t.a + t.b + t.c) * (1.0f / 3.0f))
        : ((size == 2u) ? ((t.a + t.b) * 0.5f) : t.a);
}

PxgVec3 avbdSurfEdge3(AvbdSurfTriplet t, uint j)
{
    return (j == 0u) ? (t.b - t.a) : ((j == 1u) ? (t.c - t.b) : (t.a - t.c));
}

uint4 avbdSurfOpposite(uint3 x, uint3 y)
{
    const bool a = (x.x != y.x) && (x.x != y.y) && (x.x != y.z);
    const bool b = (x.y != y.x) && (x.y != y.y) && (x.y != y.z);
    const bool c = (x.z != y.x) && (x.z != y.y) && (x.z != y.z);
    const uint cnt = uint(a) + uint(b) + uint(c);
    const uint first = a ? x.x : (b ? x.y : x.z);
    const uint second = (a && b) ? x.y : x.z;
    return uint4(first, (cnt >= 2u) ? second : first, (cnt == 3u) ? x.z : first, cnt);
}

bool avbdSurfAxisFast(PxgVec3 nIn, AvbdSurfSweepSide p, AvbdSurfSweepSide q, float budget, inout AvbdSurfPairAxis best)
{
    const float lenSq = pxgDot(nIn, nIn);
    if (!(lenSq > 0.0f))
        return false;
    const PxgVec3 n = nIn * rsqrt(lenSq);
    const float3 px = avbdSurfProject3(p.x, n);
    const float3 qx = avbdSurfProject3(q.x, n);
    const float3 py = avbdSurfProject3(p.y, n);
    const float3 qy = avbdSurfProject3(q.y, n);
    const bool forward = avbdSurfF3Min(px) > avbdSurfF3Max(qx);
    const float a = forward ? avbdSurfF3Min(px) : (-avbdSurfF3Max(px));
    const float b = forward ? avbdSurfF3Max(qx) : (-avbdSurfF3Min(qx));
    const float c = forward ? avbdSurfF3Min(py) : (-avbdSurfF3Max(py));
    const float d = forward ? avbdSurfF3Max(qy) : (-avbdSurfF3Min(qy));
    const float room = min(a, c) - max(b, d);
    if (room > budget)
        return true;
    if (a > b && ((a - b) > best.gap || ((a - b) == best.gap && room > best.room)))
    {
        best.n = forward ? n : (n * -1.0f);
        best.startA = a;
        best.startB = b;
        best.endA = c;
        best.endB = d;
        best.room = room;
        best.gap = a - b;
    }
    return false;
}

uint avbdSurfPackCSumPair(float a, float b)
{
    // Scale by 32760 so {0, 1/3, 1/2, 2/3, 1, 4/3, 3/2, 5/3, 2} encode bit-exactly in uint16.
    const uint pa = uint(clamp(a * 32760.0f, 0.0f, 65535.0f) + 0.5f);
    const uint pb = uint(clamp(b * 32760.0f, 0.0f, 65535.0f) + 0.5f);
    return (pa & 0xFFFFu) | ((pb & 0xFFFFu) << 16u);
}

float avbdSurfUnpackCSum(uint4 id1, uint myColor)
{
    const uint word = (myColor < 2u) ? id1.z : id1.w;
    const uint q = ((myColor & 1u) == 0u) ? (word & 0xFFFFu) : (word >> 16u);
    return float(q) * (1.0f / 32760.0f);
}

float avbdSurfComputeVertRadius(
    float baseRad, float dxEl, float prevRv,
    uint prevPlanes, uint prevTotalFeat, uint featCap,
    bool onSupport, float invMass)
{
    if (!(invMass > 0.0f))
        return baseRad;
    const float minRad = 0.20f * baseRad;
    const float maxRad = 3.0f * baseRad;
    const float curR = (prevRv >= minRad && prevRv <= maxRad) ? prevRv : baseRad;
    const float elasticRad = onSupport ? baseRad : clamp(max(baseRad, 2.0f * dxEl), baseRad, maxRad);
    const float load = (featCap > 0u) ? (float(prevTotalFeat) / float(featCap)) : 0.0f;
    if (load <= 0.65f && prevPlanes <= 160u)
    {
        if (curR < baseRad)
            return min(elasticRad, curR * 1.15f + 0.02f * baseRad);
        return elasticRad;
    }
    const float pressure = clamp((load - 0.65f) / 0.25f, 0.0f, 1.0f);
    const float targetPlanes = 160.0f + (48.0f - 160.0f) * pressure;
    const float softFloor = (load < 0.85f)
        ? clamp(max(minRad, 1.5f * dxEl), minRad, baseRad)
        : minRad;
    if (float(prevPlanes) > targetPlanes)
        return clamp(curR * sqrt(targetPlanes / float(prevPlanes)), softFloor, elasticRad);
    if (curR < baseRad)
        return (float(prevPlanes) <= 0.80f * targetPlanes)
            ? min(elasticRad, curR * 1.10f + 0.01f * baseRad)
            : curR;
    return elasticRad;
}

AvbdSurfSideBounds avbdSurfSideBoundsFast(
    AvbdSurfSweepSide s, uint count, PxgVec3 n,
    float plane, float margin, float startVal, float3 radii, float eps)
{
    const float3 x = avbdSurfProject3(s.x, n);
    AvbdSurfTriplet tr;
    tr.a = s.y.a - s.x.a;
    tr.b = s.y.b - s.x.b;
    tr.c = s.y.c - s.x.c;
    const float3 travel = avbdSurfProject3(tr, n);
    const float3 floorD = min(float3(0.0f, 0.0f, 0.0f), float3(plane, plane, plane) - x + float3(margin, margin, margin));
    const float3 radEps = radii + float3(eps, eps, eps);
    const float3 lower = min(float3(0.0f, 0.0f, 0.0f), travel) - radEps;
    const float3 upper = max(float3(0.0f, 0.0f, 0.0f), travel) + radEps - floorD;
    float3 w = float3(
        (x.x - startVal <= eps) ? 1.0f : 0.0f,
        (count > 1u && x.y - startVal <= eps) ? 1.0f : 0.0f,
        (count > 2u && x.z - startVal <= eps) ? 1.0f : 0.0f);
    const float wSum = w.x + w.y + w.z;
    if (wSum > 0.0f) w = w * (1.0f / wSum);
    AvbdSurfSideBounds sb;
    sb.floorD = floorD;
    sb.slack = lower - floorD;
    sb.weight = w;
    sb.limit = avbdSurfF3Min(upper);
    sb.gapLower = dot(w, lower);
    return sb;
}

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

uint avbdSurfAtomicExchSpv(uint* p, uint v) { uint oldV = 0u; InterlockedExchange(*p, v, oldV); return oldV; }
uint avbdSurfAtomicMaxSpv(uint* p, uint v) { uint oldV = 0u; InterlockedMax(*p, v, oldV); return oldV; }

// Exact MSVC x64 ABI mirrors (verified via offsetof probe)
struct AvbdSurfElementSpv
{
    uint node[4]; // 0..15 (membrane: node[3] == PXG_MAX_U32; hinge: node[3] < vertexCount)
    float d0;     // 16: mem.s1x / hinge.length
    float d1;     // 20: mem.s1y / hinge.restCos
    float d2;     // 24: mem.s2y / hinge.restSin
    float d3;     // 28: mem.area / hinge.bend
}; // 32

struct AvbdSurfStateSpv
{
    PxgVec3 start;      // 0
    PxgVec3 hat;        // 12
    PxgVec3 frameStart; // 24
    float invMass;      // 36
}; // 40

struct AvbdSurfBasisNodeSpv
{
    uint id[4]; // 0
    float w[4]; // 16
}; // 32

struct AvbdSurfBasisTermSpv
{
    uint vertex;  // 0
    float weight; // 4
}; // 8

struct AvbdSurfLevelSpv
{
    AvbdSurfBasisNodeSpv* interpolation; // 0
    AvbdSurfBasisTermSpv* terms;         // 8
    uint* offsets;                       // 16
    float* stiffness;                    // 24
    float* diagonal;                     // 32
    PxgVec3* delta;                      // 40
    PxgVec3* centers;                    // 48
    PxgVec3* rotations;                  // 56
    uint count;                          // 64
    uint pad;                            // 68
}; // 72

struct AvbdSurfFeatureSpv
{
    PxgVec3 n;        // 0
    float gap;        // 12
    uint ids[6];      // 16
    uint next[6];     // 40
    float weights[6]; // 64
    float floor[6];   // 88
    float rho;        // 112
    PxgVec3 dual;     // 116
    uint split;       // 128
    uint size;        // 132
}; // 136

struct AvbdSurfRigidRowSpv
{
    PxgVec3 normal;            // 0
    float gap;                 // 12
    PxgVec3 endPoint;          // 16
    uint body;                 // 28
    PxgVec3 weights;           // 32
    float friction;            // 44
    uint vertices[3];          // 48
    uint arity;                // 60
    PxgVec3 dual;              // 64
    PxgVec3 rigidTravel;       // 76
    float rho;                 // 88
    float restOffset;          // 92
    uint next[3];              // 96
    PxgVec3 seedImpulseDt;     // 108
    float seedInverseMobility; // 120
    PxgVec3 localAnchor;       // 124
    uint isDynamic;            // 136
    PxgVec3 startAnchor;       // 140
    float rigidMobility;       // 152
    PxgVec3 localNormal;       // 156
    uint isHalfSpace;          // 168
    uint slot;                 // 172
}; // 176

struct AvbdSurfAttachRowSpv
{
    uint vertices[3];    // 0
    uint arity;          // 12
    uint next[3];        // 16
    uint body;           // 28
    PxgVec3 weights;     // 32
    uint isDynamic;      // 44
    PxgVec3 localAnchor; // 48
    float rho;           // 60
    PxgVec3 targetWorld; // 64
    float rigidMobility; // 76
    PxgVec3 dual;        // 80
    float pad;           // 92
}; // 96

struct AvbdSurfTableSpv
{
    AvbdSurfElementSpv* elements;     // 0
    uint* offsets;                    // 8
    uint* refs;                       // 16
    uint* order;                      // 24
    uint* colorEnds;                  // 32
    AvbdSurfStateSpv* state;          // 40
    float* vertStiff;                 // 48
    AvbdSurfRigidRowSpv* rows;        // 56
    uint* nrRows;                     // 64
    uint* heads;                      // 72
    uint* diagnostics;                // 80
    uint* failure;                    // 88
    uint count;                       // 96
    uint colors;                      // 100
    uint slot;                        // 104
    uint capacity;                    // 108
    float radius;                     // 112
    float ogcSep;                     // 116
    float mu;                         // 120
    float lambda;                     // 124
    uint faces;                       // 128
    uint leaves;                      // 132
    uint featureCapacity;             // 136
    uint epoch;                       // 140
    uint* selfHeads;                  // 144
    uint* featureCount;               // 152
    AvbdSurfBox* boxes;               // 160
    AvbdSurfBox* faceBoxes;           // 168
    AvbdSurfFeatureSpv* features;     // 176
    PxgVec3* seeds;                   // 184
    PxgVec3* snapshot;                // 192
    uint* nodeColor;                  // 200
    uint4* planeRanges;               // 208
    float4* planes;                   // 216
    uint* planeRows;                  // 224
    uint* forceRefs;                  // 232
    uint* planeCount;                 // 240
    float* planeShift;                // 248
    uint2* pairs;                     // 256
    uint* pairCount;                  // 264 (points to u64; low 32 at [0], high 32 at [1])
    uint pairCapacity;                // 272
    uint padPairCap;                  // 276
    AvbdSurfLevelSpv levels[5];       // 280..639 (5 * 72 = 360)
    uint numLevels;                   // 640
    uint disableSelfCollision;        // 644
    PxgVec3* residual;                // 648
    PxgVec3* supportNormals;          // 656
    AvbdGpuCouplingRow* couplingRows; // 664
    uint* coupleHeads;                // 672
    AvbdGpuFemAttachRow* femAttachRows; // 680
    uint* femAttachHeads;             // 688
    uint* dynamicCount;               // 696
    uint* femAttachCount;             // 704
    uint* solvedStandalone;           // 712
    uint numRigidBodies;              // 720
    uint hasJoints;                   // 724
    PxgVec3 gravity;                  // 728
    float linearDamping;              // 740
    float maxLinearVelocity;          // 744
    float elasticDamp;                // 748
    float bendDamp;                   // 752
    uint padBendDamp;                 // 756
    AvbdSurfAttachRowSpv* attachRows; // 760
    uint* attachHeads;                // 768
    uint attachCount;                 // 776
    uint padEnd;                      // 780
    uint* triOffsets;                 // 784
    uint* triRefs;                    // 792
    uint4* triNodes;                  // 800
    float4* triShape;                 // 808
    float4* triMat;                   // 816
    uint* hingeOffsets;               // 824
    uint* hingeRefs;                  // 832
    uint4* hingeNodes;                // 840
    float4* hingeRest;                // 848
    float4* startInvMass;             // 856
    float4* hatPos;                   // 864
    float4* snapshot4;                // 872
    uint* selfCounts;                 // 880
    float4* featNrmGap;               // 888
    uint4* featIdsA;                  // 896
    uint4* featIdsB;                  // 904
    float4* forceFeats;               // 912 (5 * float4 = 80B per force-active feature; cSum UNORM16 in id1.zw)
    uint* forceFeatCount;             // 920
    float4* featFlrA;                 // 928
    float4* featFlrB;                 // 936
    uint* featNext;                   // 944
    AvbdGpuParticleFemVertLoad* particleFemLoads; // 952
}; // 960

struct AvbdFemFemContactInfoSpv
{
    uint pairInd0Lo; // 0
    uint pairInd0Hi; // 4
    uint pairInd1;   // 8
    uint auxInd;     // 12
}; // 16

struct AvbdFemFemAttachmentSpv
{
    float4 barycentricCoordinates0; // 0
    float4 barycentricCoordinates1; // 16
    uint index0Lo;                  // 32
    uint index0Hi;                  // 36
    uint index1;                    // 40
    uint pad;                       // 44
}; // 48

struct AvbdFemContactNpSpv
{
    AvbdFemFemContactInfoSpv* vvInfo; // 0
    float4* vvNormalPen;              // 8
    float4* vvBary0;                  // 16
    float4* vvBary1;                  // 24
    uint* vvCount;                    // 32
    uint vvCapacity;                  // 40
    uint pad0;                        // 44
    AvbdFemFemContactInfoSpv* cvInfo; // 48
    float4* cvNormalPen;              // 56
    float4* cvBary0;                  // 64
    float4* cvBary1;                  // 72
    uint* cvCount;                    // 80
    uint cvCapacity;                  // 88
    uint pad1;                        // 92
    uint8_t* volMaterials;            // 96
    uint8_t* clothMaterials;          // 104
    uint volMaterialCount;            // 112
    uint clothMaterialCount;          // 116
}; // 120

struct AvbdSurfClothViewSpv
{
    float4* velocityInvMass;
    float4* positionInvMass;
    float4* prevPosInContactOffset;
    float* dynamicFrictions;
    uint16_t* materialIndices;
    uint4* triVertIndices;
    float4* accumDeltaPos;
    float settlingThreshold;
    float settlingDamping;
    uint nbVerts;
    uint nbTriangles;
    float restDistance;
    float origContactOffset;
};

AvbdSurfClothViewSpv avbdSurfLdClothSpv(uint8_t* cloths, uint slot)
{
    uint8_t* p = cloths + uint64_t(slot) * 400ull;
    AvbdSurfClothViewSpv c;
    c.velocityInvMass = *((float4**)(p + 8u));
    c.positionInvMass = *((float4**)(p + 16u));
    c.prevPosInContactOffset = *((float4**)(p + 32u));
    c.dynamicFrictions = *((float**)(p + 48u));
    c.materialIndices = *((uint16_t**)(p + 56u));
    c.triVertIndices = *((uint4**)(p + 72u));
    c.accumDeltaPos = *((float4**)(p + 256u));
    c.settlingThreshold = avbdSpvLdF32(p, 300u);
    c.settlingDamping = avbdSpvLdF32(p, 308u);
    c.nbVerts = avbdSpvLdU32(p, 316u);
    c.nbTriangles = avbdSpvLdU32(p, 320u);
    c.restDistance = avbdSpvLdF32(p, 384u);
    c.origContactOffset = avbdSpvLdF32(p, 388u);
    return c;
}

void avbdSurfElasticSeedSpv(AvbdSurfTableSpv* t, float4* posArr, uint i)
{
    PxgVec3 elastic = pxgVec3Zero();
    AvbdSurfSym3 unused = avbdSurfSym3Zero();
    const uint beg = t->triOffsets[i];
    const uint end = t->triOffsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = t->triRefs[j];
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = t->triNodes[triId];
        const float4 sh = t->triShape[triId];
        const float4 tm = t->triMat[triId];
        const float4 p0 = posArr[tn.x];
        const float4 p1 = posArr[tn.y];
        const float4 p2 = posArr[tn.z];
        const float skX = (k == 0u) ? (-(sh.x + sh.z)) : ((k == 1u) ? sh.x : sh.z);
        const float skY = (k == 0u) ? (-(sh.y + sh.w)) : ((k == 1u) ? sh.y : sh.w);
        if (!avbdSurfMembraneCompactSym3(false, sh, tm.x, tm.y,
                pxgVec3(p0.x, p0.y, p0.z), pxgVec3(p1.x, p1.y, p1.z), pxgVec3(p2.x, p2.y, p2.z),
                skX, skY, elastic, unused))
            pxgAtomicOr(t->diagnostics + 3u, 0x80u);
    }
    t->residual[i] = elastic;
    const float kEl = (uint64_t(t->vertStiff) != 0ull) ? t->vertStiff[i] : 0.0f;
    const float dxEl = (kEl > 1.0e-12f) ? (sqrt(pxgDot(elastic, elastic)) / kEl) : 0.0f;
    t->snapshot[i] = pxgVec3(dxEl, 0.0f, 0.0f);
}

PxgVec3 avbdSurfDeltaByIdxSpv(AvbdSurfTableSpv* t, uint rIdx, float4* posArr)
{
    PxgVec3 d = t->rows[rIdx].rigidTravel * -1.0f;
    const uint arity = t->rows[rIdx].arity;
    const PxgVec3 wts = t->rows[rIdx].weights;
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = t->rows[rIdx].vertices[k];
        const float4 p = posArr[v];
        const float4 s = t->startInvMass[v];
        d = d + pxgVec3(p.x - s.x, p.y - s.y, p.z - s.z) * avbdSurfVec3Comp(wts, k);
    }
    return d;
}

PxgVec3 avbdSurfDeltaSnapSpv(AvbdSurfTableSpv* t, uint rIdx)
{
    PxgVec3 d = t->rows[rIdx].rigidTravel * -1.0f;
    const uint arity = t->rows[rIdx].arity;
    const PxgVec3 wts = t->rows[rIdx].weights;
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = t->rows[rIdx].vertices[k];
        const float4 dp = t->snapshot4[v];
        d = d + pxgVec3(dp.x, dp.y, dp.z) * avbdSurfVec3Comp(wts, k);
    }
    return d;
}

bool avbdSurfRedundantVertexSpv(AvbdSurfTableSpv* t, uint v, PxgVec3 n, PxgVec3 rigidPoint, PxgVec3 relTravel)
{
    const uint triBeg = t->triOffsets[v];
    const uint triEnd = t->triOffsets[v + 1u];
    const uint hingeBeg = t->hingeOffsets[v];
    const uint hingeEnd = t->hingeOffsets[v + 1u];
    if ((triEnd - triBeg) + (hingeEnd - hingeBeg) > 64u)
        return false;
    const PxgVec3 x = t->state[v].start;
    uint faces = 0u;
    PxgVec3 axis = pxgVec3Zero();
    for (uint j = triBeg; j < triEnd; ++j)
    {
        const uint ref = t->triRefs[j];
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = t->triNodes[triId];
        const uint n1 = (k == 0u) ? tn.y : ((k == 1u) ? tn.z : tn.x);
        const uint n2 = (k == 0u) ? tn.z : ((k == 1u) ? tn.x : tn.y);
        const PxgVec3 a = t->state[n1].start - x;
        const PxgVec3 b = t->state[n2].start - x;
        const PxgVec3 normal = pxgCross(a, b);
        const float area2 = pxgDot(normal, normal);
        if (!(area2 > 1.0e-8f * pxgDot(a, a) * pxgDot(b, b)))
            return false;
        if (faces == 0u)
        {
            axis = normal * rsqrt(area2);
            const float side = pxgDot(axis, x - rigidPoint);
            if (abs(pxgDot(axis, n)) >= 0.9999f || side * (side + pxgDot(axis, relTravel)) <= 0.0f)
                return false;
        }
        else if (pxgDot(axis, normal) < 0.99999f * sqrt(area2))
        {
            return false;
        }
        ++faces;
    }
    uint sharedEdges = 0u;
    for (uint j = hingeBeg; j < hingeEnd; ++j)
    {
        if ((t->hingeRefs[j] & 3u) >= 2u)
            ++sharedEdges;
    }
    return (faces >= 3u) && (faces == sharedEdges);
}

bool avbdSurfSeedRowSpv(AvbdSurfTableSpv* t, inout AvbdSurfRigidRowSpv row, uint i, float dt)
{
    float w = row.rigidMobility;
    for (uint k = 0u; k < row.arity; ++k)
    {
        const float wk = avbdSurfVec3Comp(row.weights, k);
        w += wk * wk * t->state[row.vertices[k]].invMass;
    }
    if (!(w > 0.0f))
        return false;
    const float invWDt2 = 1.0f / (w * dt * dt);
    row.rho = AVBD_CONTACT_CONDITIONING * invWDt2;
    PxgVec3 trial = row.rigidTravel * -1.0f;
    for (uint k = 0u; k < row.arity; ++k)
    {
        const AvbdSurfStateSpv st = t->state[row.vertices[k]];
        trial = trial + (st.hat - st.start) * avbdSurfVec3Comp(row.weights, k);
    }
    const float motion = pxgDot(trial, row.normal);
    const float gap = row.gap + motion;
    row.dual = row.normal * (min(0.0f, gap) * invWDt2);
    row.seedImpulseDt = pxgVec3Zero();
    row.seedInverseMobility = 0.0f;
    for (uint k = 0u; k < row.arity; ++k)
        row.next[k] = avbdSurfAtomicExchSpv(t->heads + row.vertices[k], i * 3u + k);
    return true;
}

PxgVec3 avbdSurfAdmissibleRigidSpv(bool useHat, AvbdSurfTableSpv* t, float4* posArr, uint id, PxgVec3 pIn)
{
    PxgVec3 p = pIn;
    for (uint ref = t->heads[id]; ref != PXG_MAX_U32;)
    {
        const uint rIdx = ref / 3u;
        const uint slot = ref % 3u;
        if (t->rows[rIdx].isDynamic == 0u)
        {
            const uint arity = t->rows[rIdx].arity;
            const PxgVec3 rn = t->rows[rIdx].normal;
            const PxgVec3 rEnd = t->rows[rIdx].endPoint;
            const float rRest = t->rows[rIdx].restOffset;
            if (arity == 1u || t->rows[rIdx].isHalfSpace != 0u)
            {
                const float gap = pxgDot(rn, p - rEnd) - rRest;
                if (gap < 0.0f)
                    p = p - rn * gap;
            }
            else if (arity == 3u)
            {
                const PxgVec3 wts = t->rows[rIdx].weights;
                const float wk = avbdSurfVec3Comp(wts, slot);
                if (wk > 0.0f)
                {
                    PxgVec3 cp = pxgVec3Zero();
                    float w2 = 0.0f;
                    for (uint j = 0u; j < 3u; ++j)
                    {
                        const float wj = avbdSurfVec3Comp(wts, j);
                        w2 += wj * wj;
                        PxgVec3 xj;
                        if (j == slot)
                            xj = p;
                        else if (useHat)
                        {
                            const float4 hf = t->hatPos[t->rows[rIdx].vertices[j]];
                            xj = pxgVec3(hf.x, hf.y, hf.z);
                        }
                        else
                        {
                            const float4 pf = posArr[t->rows[rIdx].vertices[j]];
                            xj = pxgVec3(pf.x, pf.y, pf.z);
                        }
                        cp = cp + xj * wj;
                    }
                    const float gap = pxgDot(rn, cp - rEnd) - rRest;
                    if (gap < 0.0f && w2 > 0.0f)
                        p = p - rn * (gap * (wk / w2));
                }
            }
        }
        ref = t->rows[rIdx].next[slot];
    }
    return p;
}

void avbdSurfRestrictElasticSpv(AvbdSurfTableSpv* t, float dt, uint i)
{
    const uint topLvl = (t->numLevels > 0u) ? min(t->numLevels - 1u, 4u) : 0u;
    AvbdSurfLevelSpv* level = &t->levels[topLvl];
    PxgVec3 g = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = level->offsets[i];
    const uint end = level->offsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level->terms[j];
        const float inv = t->state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            g = g + t->residual[term.vertex] * term.weight;
            mass += term.weight / inv;
        }
    }
    const float diag = level->diagonal[i] + mass / (dt * dt);
    level->delta[i] = (diag > 0.0f) ? (g * (1.0f / diag)) : pxgVec3Zero();
}

void avbdSurfSeedRowSlipSpv(AvbdSurfTableSpv* t, uint rowIdx)
{
    AvbdSurfRigidRowSpv row = t->rows[rowIdx];
    if (row.arity == 0u || row.slot != t->slot)
        return;
    float w = row.rigidMobility;
    PxgVec3 trial = row.rigidTravel * -1.0f;
    PxgVec3 elastic = pxgVec3Zero();
    const uint topLvl = (t->numLevels > 0u) ? min(t->numLevels - 1u, 4u) : 0u;
    AvbdSurfLevelSpv* level = &t->levels[topLvl];
    for (uint k = 0u; k < row.arity; ++k)
    {
        const uint v = row.vertices[k];
        const AvbdSurfStateSpv st = t->state[v];
        const float wk = avbdSurfVec3Comp(row.weights, k);
        w += wk * wk * st.invMass;
        trial = trial + (st.hat - st.start) * wk;
        const AvbdSurfBasisNodeSpv b = level->interpolation[v];
        PxgVec3 el = pxgVec3Zero();
        for (uint c = 0u; c < 4u; ++c)
            el = el + level->delta[b.id[c]] * b.w[c];
        elastic = elastic + el * wk;
    }
    if (!(w > 0.0f))
        return;
    const float motion = pxgDot(trial, row.normal);
    const float gap = row.gap + motion;
    const PxgVec3 nStart = (row.body != 0u) ? row.localNormal : row.normal;
    const float load = pxgDot(elastic, nStart) - gap;
    if (load > 0.0f)
    {
        const PxgVec3 slip = trial - row.normal * motion;
        const float len = sqrt(pxgDot(slip, slip));
        if (len > 0.0f)
        {
            t->rows[rowIdx].seedImpulseDt = slip * (-min(1.0f, row.friction * load / len) / w);
            t->rows[rowIdx].seedInverseMobility = 1.0f / w;
        }
    }
}

PxgVec3 avbdSurfSlipSeedSpv(AvbdSurfTableSpv* t, uint i)
{
    const AvbdSurfStateSpv st = t->state[i];
    PxgVec3 slide = pxgVec3Zero();
    float leverage = 0.0f;
    for (uint ref = t->heads[i]; ref != PXG_MAX_U32;)
    {
        const AvbdSurfRigidRowSpv row = t->rows[ref / 3u];
        const uint k = ref % 3u;
        const float wt = avbdSurfVec3Comp(row.weights, k);
        slide = slide + row.seedImpulseDt * (st.invMass * wt);
        leverage += wt * st.invMass * row.seedInverseMobility;
        ref = row.next[k];
    }
    return slide * (1.0f / max(1.0f, leverage));
}

void avbdSurfRestrictSlipSpv(AvbdSurfTableSpv* t, uint i)
{
    AvbdSurfLevelSpv* level = &t->levels[0];
    PxgVec3 sum = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = level->offsets[i];
    const uint end = level->offsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level->terms[j];
        const float inv = t->state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            const float m = term.weight / inv;
            sum = sum + t->residual[term.vertex] * m;
            mass += m;
        }
    }
    level->delta[i] = (mass > 0.0f) ? (sum * (1.0f / mass)) : pxgVec3Zero();
}

PxgVec3 avbdSurfPredictOnSupportSpv(AvbdSurfTableSpv* t, float4* posArr, uint i)
{
    if (*t->nrRows == 0u)
        return t->state[i].hat;
    AvbdSurfLevelSpv* level = &t->levels[0];
    const AvbdSurfBasisNodeSpv b = level->interpolation[i];
    PxgVec3 slip = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
        slip = slip + level->delta[b.id[k]] * b.w[k];
    PxgVec3 seed = avbdSurfAdmissibleRigidSpv(true, t, posArr, i, t->state[i].hat + slip);
    const float invM = t->state[i].invMass;
    if (invM > 0.0f)
    {
        for (uint ref = t->heads[i]; ref != PXG_MAX_U32;)
        {
            const AvbdSurfRigidRowSpv row = t->rows[ref / 3u];
            if (row.isDynamic != 0u)
            {
                const float pen = row.gap + pxgDot(row.normal, (seed - t->state[i].start) - row.rigidTravel);
                if (pen < 0.0f)
                {
                    const float share = invM / (invM + row.rigidMobility);
                    seed = seed - row.normal * (pen * share);
                }
            }
            ref = row.next[ref % 3u];
        }
        if (uint64_t(t->coupleHeads) != 0ull && uint64_t(t->couplingRows) != 0ull)
        {
            for (uint ref = t->coupleHeads[i]; ref != PXG_MAX_U32;)
            {
                const AvbdGpuCouplingRow row = t->couplingRows[ref >> 2u];
                if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT))
                {
                    const float pen = row.gap + pxgDot(row.normal, seed - t->state[i].start);
                    if (pen < 0.0f)
                    {
                        const float share = invM / (invM + row.rigidMobility);
                        seed = seed - row.normal * (pen * share);
                    }
                }
                ref = row.next[ref & 3u];
            }
        }
    }
    return seed;
}

AvbdSurfSweepSide avbdSurfLdSideSpv(AvbdSurfTableSpv* t, uint3 ids, PxgVec3 origin)
{
    const float4 sa = t->startInvMass[ids.x];
    const float4 sb = t->startInvMass[ids.y];
    const float4 sc = t->startInvMass[ids.z];
    AvbdSurfSweepSide s;
    s.x.a = pxgVec3(sa.x, sa.y, sa.z) - origin;
    s.x.b = pxgVec3(sb.x, sb.y, sb.z) - origin;
    s.x.c = pxgVec3(sc.x, sc.y, sc.z) - origin;
    s.y.a = t->seeds[ids.x] - origin;
    s.y.b = t->seeds[ids.y] - origin;
    s.y.c = t->seeds[ids.z] - origin;
    return s;
}

float avbdSurfVertRadSpv(AvbdSurfTableSpv* t, uint v)
{
    if (t->disableSelfCollision != 0u || uint64_t(t->planeRanges) == 0ull)
        return t->radius;
    const float rv = asfloat(t->planeRanges[v].w);
    return (rv >= 0.20f * t->radius && rv <= 3.0f * t->radius) ? rv : t->radius;
}

void avbdSurfCertifyFastSpv(AvbdSurfTableSpv* t, uint4 ia, uint4 ib, float dt)
{
    const float4 sOrigin = t->startInvMass[ia.x];
    const PxgVec3 origin = pxgVec3(sOrigin.x, sOrigin.y, sOrigin.z);
    const bool material = (ia.w == 3u);
    const float eps = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(origin));
    const float sep = t->ogcSep;
    const float3 ra = float3(avbdSurfVertRadSpv(t, ia.x), avbdSurfVertRadSpv(t, ia.y), avbdSurfVertRadSpv(t, ia.z));
    const float3 rb = float3(avbdSurfVertRadSpv(t, ib.x), avbdSurfVertRadSpv(t, ib.y), avbdSurfVertRadSpv(t, ib.z));
    const float rA = max(ra.x, max(ra.y, ra.z));
    const float rB = max(rb.x, max(rb.y, rb.z));
    const float budget = (material ? (rA + rB + sep) : (rA + rB)) + 4.0f * eps;
    const AvbdSurfSweepSide p = avbdSurfLdSideSpv(t, ia.xyz, origin);
    const AvbdSurfSweepSide q = avbdSurfLdSideSpv(t, ib.xyz, origin);
    const PxgVec3 an = material ? pxgCross(p.x.b - p.x.a, p.x.c - p.x.b) : pxgVec3Zero();
    const PxgVec3 bn = (ib.w == 3u) ? pxgCross(q.x.b - q.x.a, q.x.c - q.x.b) : pxgVec3Zero();

    AvbdSurfPairAxis best;
    best.n = pxgVec3Zero();
    best.startA = 0.0f; best.startB = 0.0f; best.endA = 0.0f; best.endB = 0.0f;
    best.room = -PXG_MAX_F32;
    best.gap = 0.0f;

    if (avbdSurfAxisFast(avbdSurfCenter3(p.x, ia.w) - avbdSurfCenter3(q.x, ib.w), p, q, budget, best))
        return;
    if (material && avbdSurfAxisFast(an, p, q, budget, best))
        return;
    if (ib.w == 3u && avbdSurfAxisFast(bn, p, q, budget, best))
        return;

    const uint edgesA = material ? 3u : ((ia.w == 2u) ? 1u : 0u);
    if (ib.w == 3u)
    {
        for (uint j = 0u; j < 3u; ++j)
        {
            const PxgVec3 ej = avbdSurfEdge3(q.x, j);
            if (avbdSurfAxisFast(pxgCross(bn, ej), p, q, budget, best)) return;
            if (material && avbdSurfAxisFast(pxgCross(an, ej), p, q, budget, best)) return;
            for (uint i = 0u; i < edgesA; ++i)
                if (avbdSurfAxisFast(pxgCross(avbdSurfEdge3(p.x, i), ej), p, q, budget, best)) return;
        }
        for (uint i = 0u; i < edgesA; ++i)
        {
            const PxgVec3 ei = avbdSurfEdge3(p.x, i);
            if (material && avbdSurfAxisFast(pxgCross(an, ei), p, q, budget, best)) return;
            if (avbdSurfAxisFast(pxgCross(bn, ei), p, q, budget, best)) return;
        }
    }
    else if (ib.w == 2u)
    {
        const PxgVec3 e = q.x.b - q.x.a;
        if (avbdSurfAxisFast(pxgCross(pxgCross(e, p.x.a - q.x.a), e), p, q, budget, best)) return;
        if (avbdSurfAxisFast(e, p, q, budget, best)) return;
    }

    if (!(best.gap > 0.0f))
    {
        pxgAtomicOr(t->diagnostics + 3u, 0x1u);
        return;
    }

    const float margin = 0.5f * min(best.gap, material ? max(eps, 0.1f * sep) : eps);
    const float plane = clamp(0.5f * (best.endA + best.endB), best.startB + margin, best.startA - margin);
    const AvbdSurfSideBounds ba = avbdSurfSideBoundsFast(p, ia.w, best.n, plane, margin, best.startA, ra, eps);
    const AvbdSurfSideBounds bb = avbdSurfSideBoundsFast(q, ib.w, best.n * -1.0f, -plane, margin, -best.startB, rb, eps);
    const bool force = material && (best.gap + ba.gapLower + bb.gapLower < sep + eps);
    if (!force && (avbdSurfF3Min(ba.slack) + avbdSurfF3Min(bb.slack) >= 0.0f))
        return;

    const uint rowIdx = pxgAtomicAdd(t->featureCount, 1u);
    if (rowIdx >= t->featureCapacity)
    {
        pxgAtomicOr(t->diagnostics + 3u, 0x2u);
        if (uint64_t(t->failure) != 0ull) pxgAtomicOr(t->failure, 1u << 16u);
        return;
    }
    t->planeShift[rowIdx] = 0.0f;
    t->featNrmGap[rowIdx] = float4(best.n.x, best.n.y, best.n.z, best.gap);
    t->featIdsA[rowIdx] = ia;
    t->featIdsB[rowIdx] = ib;
    const float3 wA = ba.weight;
    const float3 wB = float3(-bb.weight.x, -bb.weight.y, -bb.weight.z);

    float mobility = 0.0f;
    float4 cSum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (force)
    {
        if (wA.x != 0.0f) { mobility += wA.x * wA.x * t->startInvMass[ia.x].w; const uint c = t->nodeColor[ia.x]; if (c == 0u) cSum.x += abs(wA.x); else if (c == 1u) cSum.y += abs(wA.x); else if (c == 2u) cSum.z += abs(wA.x); else if (c == 3u) cSum.w += abs(wA.x); }
        if (ia.w > 1u && wA.y != 0.0f) { mobility += wA.y * wA.y * t->startInvMass[ia.y].w; const uint c = t->nodeColor[ia.y]; if (c == 0u) cSum.x += abs(wA.y); else if (c == 1u) cSum.y += abs(wA.y); else if (c == 2u) cSum.z += abs(wA.y); else if (c == 3u) cSum.w += abs(wA.y); }
        if (ia.w > 2u && wA.z != 0.0f) { mobility += wA.z * wA.z * t->startInvMass[ia.z].w; const uint c = t->nodeColor[ia.z]; if (c == 0u) cSum.x += abs(wA.z); else if (c == 1u) cSum.y += abs(wA.z); else if (c == 2u) cSum.z += abs(wA.z); else if (c == 3u) cSum.w += abs(wA.z); }
        if (wB.x != 0.0f) { mobility += wB.x * wB.x * t->startInvMass[ib.x].w; const uint c = t->nodeColor[ib.x]; if (c == 0u) cSum.x += abs(wB.x); else if (c == 1u) cSum.y += abs(wB.x); else if (c == 2u) cSum.z += abs(wB.x); else if (c == 3u) cSum.w += abs(wB.x); }
        if (ib.w > 1u && wB.y != 0.0f) { mobility += wB.y * wB.y * t->startInvMass[ib.y].w; const uint c = t->nodeColor[ib.y]; if (c == 0u) cSum.x += abs(wB.y); else if (c == 1u) cSum.y += abs(wB.y); else if (c == 2u) cSum.z += abs(wB.y); else if (c == 3u) cSum.w += abs(wB.y); }
        if (ib.w > 2u && wB.z != 0.0f) { mobility += wB.z * wB.z * t->startInvMass[ib.z].w; const uint c = t->nodeColor[ib.z]; if (c == 0u) cSum.x += abs(wB.z); else if (c == 1u) cSum.y += abs(wB.z); else if (c == 2u) cSum.z += abs(wB.z); else if (c == 3u) cSum.w += abs(wB.z); }
    }
    const bool hasForce = force && (mobility > 0.0f);
    const float rhoVal = hasForce ? (AVBD_CONTACT_CONDITIONING / (mobility * dt * dt)) : 0.0f;
    const float seedPad = (material && hasForce)
        ? max(0.0f, 0.5f * (min(best.gap, sep) - min(best.gap, 0.1f * sep)))
        : 0.0f;
    uint fIdx = PXG_MAX_U32;
    if (hasForce)
    {
        fIdx = pxgAtomicAdd(t->forceFeatCount, 1u);
        if (fIdx < t->featureCapacity)
        {
            const uint fb = fIdx * 5u;
            t->forceFeats[fb + 0u] = float4(best.n.x, best.n.y, best.n.z, best.gap);
            t->forceFeats[fb + 1u] = float4(wA.x, wA.y, wA.z, rhoVal);
            t->forceFeats[fb + 2u] = float4(wB.x, wB.y, wB.z, 0.0f);
            ((uint4*)t->forceFeats)[fb + 3u] = uint4(ia.x, ia.y, ia.z, ib.x);
            ((uint4*)t->forceFeats)[fb + 4u] = uint4(ib.y, ib.z, avbdSurfPackCSumPair(cSum.x, cSum.y), avbdSurfPackCSumPair(cSum.z, cSum.w));
        }
        else
        {
            pxgAtomicOr(t->diagnostics + 3u, 0x4u);
            if (uint64_t(t->failure) != 0ull) pxgAtomicOr(t->failure, 1u << 16u);
            return;
        }
    }
    ((uint4*)t->featFlrA)[rowIdx] = uint4(asuint(ba.floorD.x), asuint(ba.floorD.y), asuint(ba.floorD.z), fIdx);
    t->featFlrB[rowIdx] = float4(bb.floorD.x, bb.floorD.y, bb.floorD.z, seedPad);

    const uint nextBase = rowIdx * 6u;
    const uint rowTag = (rowIdx << 5u) | ((seedPad > 0.0f) ? 16u : 0u);
    // ref = (rowIdx<<5) | (hasPad?16:0) | (isForce?8:0) | (second?4:0) | k
    {
        const uint vid = ia.x; const bool isF = hasForce && (wA.x != 0.0f);
        if ((ba.slack.x <= ba.limit) || isF) { t->featNext[nextBase + 0u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 8u : 0u) | 0u); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 0u] = PXG_MAX_U32;
    }
    if (ia.w > 1u)
    {
        const uint vid = ia.y; const bool isF = hasForce && (wA.y != 0.0f);
        if ((ba.slack.y <= ba.limit) || isF) { t->featNext[nextBase + 1u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 8u : 0u) | 1u); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 1u] = PXG_MAX_U32;
    }
    else t->featNext[nextBase + 1u] = PXG_MAX_U32;
    if (ia.w > 2u)
    {
        const uint vid = ia.z; const bool isF = hasForce && (wA.z != 0.0f);
        if ((ba.slack.z <= ba.limit) || isF) { t->featNext[nextBase + 2u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 8u : 0u) | 2u); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 2u] = PXG_MAX_U32;
    }
    else t->featNext[nextBase + 2u] = PXG_MAX_U32;
    {
        const uint vid = ib.x; const bool isF = hasForce && (wB.x != 0.0f);
        if ((bb.slack.x <= bb.limit) || isF) { t->featNext[nextBase + 3u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 12u : 4u)); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 3u] = PXG_MAX_U32;
    }
    if (ib.w > 1u)
    {
        const uint vid = ib.y; const bool isF = hasForce && (wB.y != 0.0f);
        if ((bb.slack.y <= bb.limit) || isF) { t->featNext[nextBase + 4u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 13u : 5u)); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 4u] = PXG_MAX_U32;
    }
    else t->featNext[nextBase + 4u] = PXG_MAX_U32;
    if (ib.w > 2u)
    {
        const uint vid = ib.z; const bool isF = hasForce && (wB.z != 0.0f);
        if ((bb.slack.z <= bb.limit) || isF) { t->featNext[nextBase + 5u] = avbdSurfAtomicExchSpv(t->selfHeads + vid, rowTag | (isF ? 14u : 6u)); pxgAtomicAdd(t->selfCounts + vid, 1u); }
        else t->featNext[nextBase + 5u] = PXG_MAX_U32;
    }
    else t->featNext[nextBase + 5u] = PXG_MAX_U32;

    pxgAtomicAdd(t->diagnostics + (material ? 6u : 7u), 1u);
}

void avbdSurfQueryPairSpv(AvbdSurfTableSpv* t, uint4* triIndices, uint a, uint b, float dt)
{
    const uint3 p = triIndices[a].xyz;
    const uint3 q = triIndices[b].xyz;
    const uint4 op = avbdSurfOpposite(p, q);
    if (op.w == 0u)
        return;
    avbdSurfCertifyFastSpv(t, op, uint4(q, 3u), dt);
    if (op.w < 3u)
        avbdSurfCertifyFastSpv(t, avbdSurfOpposite(q, p), uint4(p, 3u), dt);
}

void avbdSurfAppendLeafPairsSpv(AvbdSurfTableSpv* t, uint face, uint begin, AvbdSurfBox box)
{
    uint mask = 0u;
    const uint endOther = min(begin + 8u, t->faces);
    for (uint other = max(face + 1u, begin); other < endOther; ++other)
    {
        if (avbdSurfBoxOverlaps(box, t->faceBoxes[other]))
            mask |= (1u << (other - begin));
    }
    if (mask == 0u)
        return;
    const uint cnt = countbits(mask);
    const uint first = pxgAtomicAdd(t->pairCount, cnt);
    if (first + cnt > t->pairCapacity)
    {
        pxgAtomicOr(t->diagnostics + 3u, 0x8u);
        if (uint64_t(t->failure) != 0ull) pxgAtomicOr(t->failure, 1u << 16u);
        return;
    }
    uint index = first;
    while (mask != 0u)
    {
        t->pairs[index++] = uint2(face, begin + firstbitlow(mask));
        mask &= (mask - 1u);
    }
}

void avbdSurfBoundFaceSpv(AvbdSurfTableSpv* t, uint f, uint4* triIndices, float dt)
{
    const uint3 tri = triIndices[f].xyz;
    const float4 st0 = t->startInvMass[tri.x];
    const float4 st1 = t->startInvMass[tri.y];
    const float4 st2 = t->startInvMass[tri.z];
    const PxgVec3 s0 = pxgVec3(st0.x, st0.y, st0.z), d0 = t->seeds[tri.x];
    const PxgVec3 s1 = pxgVec3(st1.x, st1.y, st1.z), d1 = t->seeds[tri.y];
    const PxgVec3 s2 = pxgVec3(st2.x, st2.y, st2.z), d2 = t->seeds[tri.z];
    AvbdSurfBox b;
    b.lo = avbdSurfVec3Min(avbdSurfVec3Min(s0, d0), avbdSurfVec3Min(avbdSurfVec3Min(s1, d1), avbdSurfVec3Min(s2, d2)));
    b.hi = avbdSurfVec3Max(avbdSurfVec3Max(s0, d0), avbdSurfVec3Max(avbdSurfVec3Max(s1, d1), avbdSurfVec3Max(s2, d2)));
    const float sep = t->ogcSep;
    const float rf = max(avbdSurfVertRadSpv(t, tri.x), max(avbdSurfVertRadSpv(t, tri.y), avbdSurfVertRadSpv(t, tri.z)));
    const float m = rf + 0.5f * sep +
        8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(avbdSurfVec3Max(avbdSurfVec3Abs(b.lo), avbdSurfVec3Abs(b.hi))));
    const PxgVec3 margin = pxgVec3(m, m, m);
    AvbdSurfBox fb;
    fb.lo = b.lo - margin;
    fb.hi = b.hi + margin;
    t->faceBoxes[f] = fb;
    avbdSurfCertifyFastSpv(t, uint4(tri.x, tri.x, tri.x, 1u), uint4(tri.y, tri.z, tri.y, 2u), dt);
    avbdSurfCertifyFastSpv(t, uint4(tri.y, tri.y, tri.y, 1u), uint4(tri.z, tri.x, tri.z, 2u), dt);
    avbdSurfCertifyFastSpv(t, uint4(tri.z, tri.z, tri.z, 1u), uint4(tri.x, tri.y, tri.x, 2u), dt);
}

void avbdSurfBoundLeafSpv(AvbdSurfTableSpv* t, uint l)
{
    AvbdSurfBox b = avbdSurfBoxEmpty();
    const uint endF = min(8u * l + 8u, t->faces);
    for (uint f = 8u * l; f < endF; ++f)
        b = avbdSurfBoxMerge(b, t->faceBoxes[f]);
    t->boxes[t->leaves + l] = b;
}

void avbdSurfCollectPairsSpv(AvbdSurfTableSpv* t, uint a)
{
    const AvbdSurfBox box = t->faceBoxes[a];
    uint node = t->leaves + (a >> 3u);
    while (node > 0u)
    {
        if (avbdSurfBoxOverlaps(box, t->boxes[node]))
        {
            if (node < t->leaves) { node <<= 1u; continue; }
            avbdSurfAppendLeafPairsSpv(t, a, (node - t->leaves) << 3u, box);
        }
        while ((node & 1u) != 0u) node >>= 1u;
        if (node != 0u) ++node;
    }
}

void avbdSurfPackPlaneRangeSpv(AvbdSurfTableSpv* t, uint v)
{
    const uint cnt = t->selfCounts[v];
    const uint rvBits = t->planeRanges[v].w;
    if (cnt == 0u)
    {
        t->planeRanges[v] = uint4(0u, 0u, 0u, rvBits);
        return;
    }
    const uint first = pxgAtomicAdd(t->planeCount, cnt);
    uint entry = first;
    uint force = first;
    for (uint ref = t->selfHeads[v]; ref != PXG_MAX_U32;)
    {
        const uint id = ref >> 5u;
        const bool hasPad = (ref & 16u) != 0u;
        const bool isF = (ref & 8u) != 0u;
        const bool second = (ref & 4u) != 0u;
        const uint k = ref & 3u;
        const uint nextSlot = (second ? 3u : 0u) + k;
        const float4 ng = t->featNrmGap[id];
        const float4 flr4 = second ? t->featFlrB[id] : t->featFlrA[id];
        const float flr = (k == 0u) ? flr4.x : ((k == 1u) ? flr4.y : flr4.z);
        const PxgVec3 pn = second ? pxgVec3(-ng.x, -ng.y, -ng.z) : pxgVec3(ng.x, ng.y, ng.z);
        t->planes[entry] = float4(pn.x, pn.y, pn.z, flr);
        t->planeRows[entry++] = (id << 2u) | (hasPad ? 2u : 0u) | (second ? 1u : 0u);
        if (isF)
        {
            const uint fIdx = ((uint*)t->featFlrA)[id * 4u + 3u];
            t->forceRefs[force++] = (fIdx << 3u) | (second ? 4u : 0u) | k;
        }
        ref = t->featNext[id * 6u + nextSlot];
    }
    t->planeRanges[v] = uint4(first, entry, force, rvBits);
}

float avbdSurfPlaneFloorSpv<let seedOnly : bool, let hasShift : bool>(AvbdSurfTableSpv* t, uint entry, float original)
{
    const uint code = t->planeRows[entry];
    const uint featIdx = code >> 2u;
    float base = original;
    if (seedOnly && ((code & 2u) != 0u))
        base = min(0.0f, original + t->featFlrB[featIdx].w);
    if (!hasShift)
        return base;
    const float shift = t->planeShift[featIdx];
    return base + (((code & 1u) != 0u) ? (-shift) : shift);
}

PxgVec3 avbdSurfProjectOgcFastSpv<let seedOnly : bool, let hasShift : bool>(AvbdSurfTableSpv* t, float4* posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    if (t->disableSelfCollision != 0u || uint64_t(t->planeRanges) == 0ull)
        return pIn;
    const float4 st4 = t->startInvMass[id];
    const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
    const PxgVec3 travel = t->seeds[id] - start;
    const float travelSq = pxgDot(travel, travel);
    const float guard = 4.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
    const uint4 range = t->planeRanges[id];
    const float rvRaw = asfloat(range.w);
    const float rv = (rvRaw >= 0.20f * t->radius && rvRaw <= 3.0f * t->radius) ? rvRaw : t->radius;

    PxgVec3 p = avbdSurfClipCapsule(start, travel, travelSq, rv, pIn);
    if (range.x >= range.y)
        return p;
    const PxgVec3 disp = p - accepted;
    if (pxgDot(disp, disp) <= 1.0e-18f)
        return p;
    const PxgVec3 relAcc = accepted - start;
    float fraction = 1.0f;
    PxgVec3 hitNormal = pxgVec3Zero();
    bool hitPlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = t->planes[entry];
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, disp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorSpv<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relAcc) - flr;
            if (slack + value < guard)
            {
                const float frac = max(0.0f, slack - guard) / (-value);
                if (frac < fraction)
                {
                    fraction = frac;
                    hitNormal = n;
                    hitPlane = true;
                }
            }
        }
    }
    const PxgVec3 hitP = accepted + disp * fraction;
    if (!hitPlane)
        return hitP;

    const PxgVec3 rem = p - hitP;
    const PxgVec3 remT = rem - hitNormal * pxgDot(hitNormal, rem);
    if (pxgDot(remT, remT) <= guard * guard)
        return hitP;

    PxgVec3 slideCand = avbdSurfAdmissibleRigidSpv(seedOnly, t, posArr, id, hitP + remT);
    slideCand = avbdSurfClipCapsule(start, travel, travelSq, rv, slideCand);
    const PxgVec3 slideDisp = slideCand - hitP;
    if (pxgDot(slideDisp, disp) <= 0.0f)
        return hitP;

    const PxgVec3 relHit = hitP - start;
    float slideFrac = 1.0f;
    PxgVec3 slideHitNormal = pxgVec3Zero();
    bool hitSlidePlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = t->planes[entry];
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, slideDisp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorSpv<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relHit) - flr;
            if (slack + value < 0.0f)
            {
                const float frac = max(0.0f, slack) / (-value);
                if (frac < slideFrac)
                {
                    slideFrac = frac;
                    slideHitNormal = n;
                    hitSlidePlane = true;
                }
            }
        }
    }
    const PxgVec3 slideP = hitP + slideDisp * slideFrac;
    if (!hitSlidePlane || slideFrac >= 0.999f)
        return slideP;

    // Stage 3: Exact 3D active-set ridge slide along the intersection line
    // of blocking planes (hitNormal x slideHitNormal). Strictly tangent to
    // both planes and non-expansive (zero wedge extrusion).
    const PxgVec3 ridgeRaw = pxgCross(hitNormal, slideHitNormal);
    const float ridgeLenSq = pxgDot(ridgeRaw, ridgeRaw);
    if (ridgeLenSq <= 1.0e-8f)
        return slideP;
    const PxgVec3 ridge = ridgeRaw * rsqrt(ridgeLenSq);
    const PxgVec3 rem2 = p - slideP;
    const float along = pxgDot(rem2, ridge);
    if (abs(along) <= guard)
        return slideP;

    PxgVec3 ridgeCand = avbdSurfAdmissibleRigidSpv(seedOnly, t, posArr, id, slideP + ridge * along);
    ridgeCand = avbdSurfClipCapsule(start, travel, travelSq, rv, ridgeCand);
    const PxgVec3 ridgeDisp = ridgeCand - slideP;
    if (pxgDot(ridgeDisp, rem2) <= 0.0f)
        return slideP;
    const PxgVec3 relSlide = slideP - start;
    float ridgeFrac = 1.0f;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = t->planes[entry];
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, ridgeDisp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorSpv<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relSlide) - flr;
            if (slack + value < 0.0f)
                ridgeFrac = min(ridgeFrac, max(0.0f, slack) / (-value));
        }
    }
    const PxgVec3 ridgeP = slideP + ridgeDisp * ridgeFrac;
    const PxgVec3 errSlide = slideP - p;
    const PxgVec3 errRidge = ridgeP - p;
    return (pxgDot(errRidge, errRidge) < pxgDot(errSlide, errSlide)) ? ridgeP : slideP;
}

PxgVec3 avbdSurfProjectOgcSpv(bool seedOnly, AvbdSurfTableSpv* t, float4* posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    return seedOnly
        ? avbdSurfProjectOgcFastSpv<true, true>(t, posArr, id, pIn, accepted)
        : avbdSurfProjectOgcFastSpv<false, true>(t, posArr, id, pIn, accepted);
}

float avbdSurfSelfMotionForceSpv(
    AvbdSurfTableSpv* t, uint4 id0, uint4 id1, uint dest, PxgVec3 selfDisp, PxgVec3 rn, float4 waR, float4 wbD)
{
    PxgVec3 disp = pxgVec3Zero();
    if (waR.x != 0.0f)
    {
        const uint i = id0.x;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * waR.x;
    }
    if (waR.y != 0.0f)
    {
        const uint i = id0.y;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * waR.y;
    }
    if (waR.z != 0.0f)
    {
        const uint i = id0.z;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * waR.z;
    }
    if (wbD.x != 0.0f)
    {
        const uint i = id0.w;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * wbD.x;
    }
    if (wbD.y != 0.0f)
    {
        const uint i = id1.x;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * wbD.y;
    }
    if (wbD.z != 0.0f)
    {
        const uint i = id1.y;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgVec3(t->snapshot4[i].x, t->snapshot4[i].y, t->snapshot4[i].z);
        disp = disp + d * wbD.z;
    }
    return pxgDot(rn, disp);
}

void avbdSurfSolveStaticContactSym3Spv<let residualOnly : bool>(
    AvbdSurfTableSpv* t, uint id,
    PxgVec3 stStart, PxgVec3 p, float inertia,
    PxgVec3 g, AvbdSurfSym3 H, AvbdSurfSym3 L, inout PxgVec3 dp,
    inout PxgVec3 staticNormal, inout PxgVec3 staticResidual,
    inout float extraStiff, inout bool hasStaticResidual)
{
    uint bestRow = PXG_MAX_U32;
    float bestPen = 0.0f;
    float bestGap = 0.0f;
    for (uint ref = t->heads[id]; ref != PXG_MAX_U32;)
    {
        const uint rIdx = ref / 3u;
        const uint slot = ref % 3u;
        if (t->rows[rIdx].isDynamic == 0u && t->rows[rIdx].arity == 1u)
        {
            const PxgVec3 rn = t->rows[rIdx].normal;
            const float gap = pxgDot(rn, p - t->rows[rIdx].endPoint) - t->rows[rIdx].restOffset;
            const float pen = gap + pxgDot(rn, dp);
            if (pen < bestPen) { bestPen = pen; bestGap = gap; bestRow = rIdx; }
        }
        ref = t->rows[rIdx].next[slot];
    }
    if (bestRow == PXG_MAX_U32)
        return;
    staticNormal = t->rows[bestRow].normal;
    PxgVec3 u = pxgVec3Zero();
    if (!avbdSurfApplySym3(L, staticNormal * -1.0f, u))
        return;
    const float wn = pxgDot(staticNormal, u);
    if (!(wn > 0.0f))
        return;
    const float fn = bestPen / wn;
    const PxgVec3 dpNoFric = dp - u * fn;
    const PxgVec3 toTarget = stStart + t->rows[bestRow].rigidTravel - p;
    const PxgVec3 dpStick = toTarget - staticNormal * (pxgDot(staticNormal, toTarget) + bestGap);
    const PxgVec3 dsFree = dpNoFric - dpStick;
    const float dsLen = sqrt(pxgDot(dsFree, dsFree));
    const float cap = t->rows[bestRow].friction * (-fn);
    float alpha = 1.0f;
    if (cap > 0.0f)
    {
        if (dsLen > 0.0f)
        {
            const float q = pxgDot(dsFree, avbdSurfSym3Mul(H, dsFree));
            alpha = (q > 0.0f) ? max(0.0f, 1.0f - (cap * dsLen) / q) : 0.0f;
        }
        else
        {
            alpha = 0.0f;
        }
    }
    dp = dpStick + dsFree * alpha;
    if (residualOnly)
    {
        const float rRho = t->rows[bestRow].rho;
        const PxgVec3 gT = g - staticNormal * pxgDot(staticNormal, g);
        const PxgVec3 slipVec = (toTarget * -1.0f) + staticNormal * pxgDot(staticNormal, toTarget);
        const float slipLen = sqrt(pxgDot(slipVec, slipVec));
        const float stCap = rRho / AVBD_CONTACT_CONDITIONING;
        const float activeSlip = (alpha > 0.0f && dsLen > 0.0f) ? max(slipLen, dsLen) : slipLen;
        const float stVal = (cap > 0.0f) ? ((activeSlip * stCap > cap) ? (cap / activeSlip) : stCap) : 0.0f;
        PxgVec3 fric = pxgVec3Zero();
        if (cap > 0.0f)
        {
            if (alpha > 0.0f && dsLen > 0.0f)
            {
                fric = dsFree * (cap / dsLen);
            }
            else
            {
                fric = slipVec * stVal - gT;
                const float fLen = sqrt(pxgDot(fric, fric));
                if (fLen > cap && fLen > 0.0f)
                    fric = fric * (cap / fLen);
            }
        }
        staticResidual = gT + fric;
        extraStiff += max(rRho, stVal);
        hasStaticResidual = true;
    }
}

[noinline]
void avbdSurfBuildOgcSpv(AvbdSurfTableSpv* t, AvbdSurfClothViewSpv fc, float dt, uint tid, uint stride)
{
    const bool ogcEnabled = (t->disableSelfCollision == 0u) && (uint64_t(t->featureCount) != 0ull) && (t->featureCapacity > 0u);
    if (tid == 0u)
    {
        if (uint64_t(t->featureCount) != 0ull)
        {
            t->featureCount[2] = t->featureCount[0];
            *t->featureCount = 0u;
        }
        if (uint64_t(t->forceFeatCount) != 0ull) *t->forceFeatCount = 0u;
        if (uint64_t(t->pairCount) != 0ull) { t->pairCount[0] = 0u; t->pairCount[1] = 0u; }
        if (uint64_t(t->planeCount) != 0ull) *t->planeCount = 0u;
    }
    pxgStorageGroupBarrier();
    const uint topLvl = (t->numLevels > 0u) ? min(t->numLevels - 1u, 4u) : 0u;
    if (*t->nrRows != 0u)
    {
        const uint nr = min(*t->nrRows, t->capacity);
        const uint topCount = t->levels[topLvl].count;
        for (uint i = tid; i < topCount; i += stride)
            avbdSurfRestrictElasticSpv(t, dt, i);
        pxgStorageGroupBarrier();
        for (uint i = tid; i < nr; i += stride)
            avbdSurfSeedRowSlipSpv(t, i);
        pxgStorageGroupBarrier();
        for (uint v = tid; v < t->count; v += stride)
            t->residual[v] = avbdSurfSlipSeedSpv(t, v);
        pxgStorageGroupBarrier();
        for (uint i = tid; i < t->levels[0].count; i += stride)
            avbdSurfRestrictSlipSpv(t, i);
        pxgStorageGroupBarrier();
    }
    const uint prevTotalFeat = ogcEnabled ? t->featureCount[2] : 0u;
    for (uint v = tid; v < t->count; v += stride)
    {
        const PxgVec3 start = t->state[v].start;
        const float invM = t->state[v].invMass;
        const PxgVec3 sd = (invM > 0.0f)
            ? avbdSurfPredictOnSupportSpv(t, fc.positionInvMass, v)
            : start;
        t->seeds[v] = sd;
        if (ogcEnabled)
        {
            const uint prevSelf = t->selfCounts[v];
            const uint4 prevRange = t->planeRanges[v];
            const uint prevPlanes = max((prevRange.y > prevRange.x) ? (prevRange.y - prevRange.x) : 0u, prevSelf);
            t->selfHeads[v] = PXG_MAX_U32;
            t->selfCounts[v] = 0u;
            const float dxEl = t->snapshot[v].x;
            t->planeRanges[v].w = asuint(avbdSurfComputeVertRadius(
                t->radius, dxEl, asfloat(prevRange.w), prevPlanes, prevTotalFeat, t->featureCapacity,
                t->heads[v] != PXG_MAX_U32, invM));
        }
    }
    pxgStorageGroupBarrier();
    if (!ogcEnabled)
        return;
    for (uint f = tid; f < t->faces; f += stride)
        avbdSurfBoundFaceSpv(t, f, fc.triVertIndices, dt);
    pxgStorageGroupBarrier();
    for (uint l = tid; l < t->leaves; l += stride)
        avbdSurfBoundLeafSpv(t, l);
    pxgStorageGroupBarrier();
    for (uint base = t->leaves >> 1u; base > 0u; base >>= 1u)
    {
        for (uint j = tid; j < base; j += stride)
        {
            const uint node = base + j;
            t->boxes[node] = avbdSurfBoxMerge(t->boxes[2u * node], t->boxes[2u * node + 1u]);
        }
        pxgStorageGroupBarrier();
    }
    for (uint a = tid; a < t->faces; a += stride)
        avbdSurfCollectPairsSpv(t, a);
    pxgStorageGroupBarrier();
    const uint pCount = t->pairCount[0];
    if (pCount > t->pairCapacity)
        return;
    for (uint j = tid; j < pCount; j += stride)
    {
        const uint2 pair = t->pairs[j];
        avbdSurfQueryPairSpv(t, fc.triVertIndices, pair.x, pair.y, dt);
    }
    pxgStorageGroupBarrier();
    if (pxgAtomicAdd(t->diagnostics + 3u, 0u) != 0u)
        return;
    for (uint v = tid; v < t->count; v += stride)
        avbdSurfPackPlaneRangeSpv(t, v);
    pxgStorageGroupBarrier();
    if (tid == 0u)
    {
        const uint fcNow = *t->featureCount;
        const uint ffNow = *t->forceFeatCount;
        const uint plNow = *t->planeCount;
        avbdSurfAtomicMaxSpv(t->diagnostics + 4u, fcNow);
        if (fcNow != 0u)
            pxgAtomicAdd(t->diagnostics + 5u, 1u);
        if (uint64_t(t->failure) != 0ull &&
            (fcNow > (t->featureCapacity / 5u) * 3u ||
             ffNow > (t->featureCapacity / 5u) * 3u ||
             pCount > (t->pairCapacity / 5u) * 3u ||
             plNow > ((6u * t->featureCapacity) / 5u) * 3u))
            pxgAtomicOr(t->failure + 2u, 1u << (t->slot & 31u));
    }
}

void avbdSurfSolveNodeImplSpv<let residualOnly : bool, let lean : bool>(
    AvbdSurfTableSpv* t, float4* posArr, uint id,
    float dt, bool substepped, AvbdGpuLivePose* livePoses)
{
    const float4 stS = t->startInvMass[id];
    const float invMass = stS.w;
    if (invMass == 0.0f)
    {
        if (residualOnly)
        {
            t->residual[id] = pxgVec3Zero();
            t->supportNormals[id] = pxgVec3Zero();
            t->snapshot[id] = pxgVec3Zero();
        }
        return;
    }
    const PxgVec3 stStart = pxgVec3(stS.x, stS.y, stS.z);
    const float4 stH = t->hatPos[id];
    const PxgVec3 stHat = pxgVec3(stH.x, stH.y, stH.z);
    const float4 pf = posArr[id];
    const PxgVec3 p = pxgVec3(pf.x, pf.y, pf.z);
    const float inertia = 1.0f / (dt * dt * invMass);
    (void)substepped;
    PxgVec3 g = (p - stHat) * inertia;
    const uint headRef = t->heads[id];
    const bool needMetric = (!residualOnly) || (headRef != PXG_MAX_U32);
    AvbdSurfSym3 H = avbdSurfSym3Diag(inertia);
    float extraStiff = 0.0f;

    // 1. Corotated membrane triangles (separate branch-free 16B SoA loop)
    const uint tBeg = t->triOffsets[id];
    const uint tEnd = t->triOffsets[id + 1u];
    for (uint j = tBeg; j < tEnd; ++j)
    {
        const uint ref = t->triRefs[j];
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = t->triNodes[triId];
        const float4 sh = t->triShape[triId];
        const float4 tm = t->triMat[triId];
        const PxgVec3 x0 = (k == 0u) ? p : pxgVec3(posArr[tn.x].x, posArr[tn.x].y, posArr[tn.x].z);
        const PxgVec3 x1 = (k == 1u) ? p : pxgVec3(posArr[tn.y].x, posArr[tn.y].y, posArr[tn.y].z);
        const PxgVec3 x2 = (k == 2u) ? p : pxgVec3(posArr[tn.z].x, posArr[tn.z].y, posArr[tn.z].z);
        const float skX = (k == 0u) ? (-(sh.x + sh.z)) : ((k == 1u) ? sh.x : sh.z);
        const float skY = (k == 0u) ? (-(sh.y + sh.w)) : ((k == 1u) ? sh.y : sh.w);
        if (!avbdSurfMembraneCompactSym3(needMetric, sh, tm.x, tm.y, x0, x1, x2, skX, skY, g, H))
        {
            pxgAtomicOr(t->diagnostics + 3u, 0x10u);
            return;
        }
        if (!lean && t->elasticDamp > 0.0f)
        {
            const float eta = t->elasticDamp / dt;
            const PxgVec3 a = (x1 - x0) * sh.x + (x2 - x0) * sh.z;
            const PxgVec3 b = (x1 - x0) * sh.y + (x2 - x0) * sh.w;
            const float4 s0f = t->startInvMass[tn.x];
            const float4 s1f = t->startInvMass[tn.y];
            const float4 s2f = t->startInvMass[tn.z];
            const PxgVec3 s0 = pxgVec3(s0f.x, s0f.y, s0f.z);
            const PxgVec3 s1 = pxgVec3(s1f.x, s1f.y, s1f.z);
            const PxgVec3 s2 = pxgVec3(s2f.x, s2f.y, s2f.z);
            const PxgVec3 a0 = (s1 - s0) * sh.x + (s2 - s0) * sh.z;
            const PxgVec3 b0 = (s1 - s0) * sh.y + (s2 - s0) * sh.w;
            const float e00 = 0.5f * (pxgDot(a, a) - pxgDot(a0, a0));
            const float e11 = 0.5f * (pxgDot(b, b) - pxgDot(b0, b0));
            const float e01 = 0.5f * (pxgDot(a, b) - pxgDot(a0, b0));
            const float tr = e00 + e11;
            const float u = tm.z * eta;
            const float l = tm.y * eta;
            const float s00 = 2.0f * u * e00 + l * tr;
            const float s11 = 2.0f * u * e11 + l * tr;
            const float s01 = 2.0f * u * e01;
            g = g + a * (s00 * skX + s01 * skY) + b * (s01 * skX + s11 * skY);
            if (needMetric)
            {
                const PxgVec3 fs = a * skX + b * skY;
                const float ss = skX * skX + skY * skY;
                avbdSurfSym3AddOuter(H, a, u * ss);
                avbdSurfSym3AddOuter(H, b, u * ss);
                avbdSurfSym3AddOuter(H, fs, u + l);
            }
        }
    }

    // 2. Dihedral bending hinges (separate branch-free 16B SoA loop)
    const uint hBeg = t->hingeOffsets[id];
    const uint hEnd = t->hingeOffsets[id + 1u];
    for (uint j = hBeg; j < hEnd; ++j)
    {
        const uint ref = t->hingeRefs[j];
        const uint hId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 hn = t->hingeNodes[hId];
        const float4 hr = t->hingeRest[hId];
        const PxgVec3 x0 = (k == 0u) ? p : pxgVec3(posArr[hn.x].x, posArr[hn.x].y, posArr[hn.x].z);
        const PxgVec3 x1 = (k == 1u) ? p : pxgVec3(posArr[hn.y].x, posArr[hn.y].y, posArr[hn.y].z);
        const PxgVec3 x2 = (k == 2u) ? p : pxgVec3(posArr[hn.z].x, posArr[hn.z].y, posArr[hn.z].z);
        const PxgVec3 x3 = (k == 3u) ? p : pxgVec3(posArr[hn.w].x, posArr[hn.w].y, posArr[hn.w].z);
        if (!avbdSurfHingeCompactSym3(needMetric, x0, x1, x2, x3, hr, k, g, H))
        {
            pxgAtomicOr(t->diagnostics + 3u, 0x20u);
            return;
        }
        if (!lean && t->bendDamp > 0.0f && hr.x > 0.0f)
        {
            const float4 s0f = t->startInvMass[hn.x];
            const float4 s1f = t->startInvMass[hn.y];
            const float4 s2f = t->startInvMass[hn.z];
            const float4 s3f = t->startInvMass[hn.w];
            const PxgVec3 s0 = pxgVec3(s0f.x, s0f.y, s0f.z);
            const PxgVec3 s1 = pxgVec3(s1f.x, s1f.y, s1f.z);
            const PxgVec3 s2 = pxgVec3(s2f.x, s2f.y, s2f.z);
            const PxgVec3 s3 = pxgVec3(s3f.x, s3f.y, s3f.z);
            const PxgVec3 es = s0 - s2, fs = s1 - s2, hs = s3 - s2;
            PxgVec3 ns0 = pxgCross(hs, es), ns1 = pxgCross(fs, hs);
            const float rs0 = sqrt(pxgDot(ns0, ns0));
            const float rs1 = sqrt(pxgDot(ns1, ns1));
            const float ls = sqrt(pxgDot(hs, hs));
            const PxgVec3 ec = x0 - x2, fc0 = x1 - x2, hc = x3 - x2;
            PxgVec3 nc0 = pxgCross(hc, ec), nc1 = pxgCross(fc0, hc);
            const float rc0 = sqrt(pxgDot(nc0, nc0));
            const float rc1 = sqrt(pxgDot(nc1, nc1));
            const float lc = sqrt(pxgDot(hc, hc));
            if (rs0 > 0.0f && rs1 > 0.0f && ls > 0.0f && rc0 > 0.0f && rc1 > 0.0f && lc > 0.0f)
            {
                ns0 = ns0 * (1.0f / rs0); ns1 = ns1 * (1.0f / rs1);
                nc0 = nc0 * (1.0f / rc0); nc1 = nc1 * (1.0f / rc1);
                const PxgVec3 axS = hs * (1.0f / ls);
                const PxgVec3 axC = hc * (1.0f / lc);
                const float cosS = pxgDot(ns0, ns1), sinS = pxgDot(axS, pxgCross(ns0, ns1));
                const float cosC = pxgDot(nc0, nc1), sinC = pxgDot(axC, pxgCross(nc0, nc1));
                const float dSin = sinC * cosS - cosC * sinS;
                const float w0 = (k == 0u) ? 1.0f : 0.0f;
                const float w1 = (k == 1u) ? 1.0f : 0.0f;
                const float w2 = (k == 2u) ? 1.0f : 0.0f;
                const float w3 = (k == 3u) ? 1.0f : 0.0f;
                const float edgeW = w3 - w2;
                const PxgVec3 dTheta =
                    nc0 * ((edgeW * pxgDot(axC, ec) - (w0 - w2) * lc) / rc0) +
                    nc1 * ((edgeW * pxgDot(axC, fc0) - (w1 - w2) * lc) / rc1);
                const float kd = hr.x * (t->bendDamp / dt);
                g = g + dTheta * (kd * dSin);
                if (residualOnly) extraStiff += kd * pxgDot(dTheta, dTheta);
                if (needMetric) avbdSurfSym3AddOuter(H, dTheta, kd);
            }
        }
    }

    // 3. OGC self-contact forces (dense 80B forceFeats AoS + displacement snapshot4)
    if (t->disableSelfCollision == 0u && uint64_t(t->planeRanges) != 0ull && uint64_t(t->forceFeats) != 0ull)
    {
    const uint4 range = t->planeRanges[id];
    const uint myColor = (!residualOnly && range.x < range.z) ? t->nodeColor[id] : 0u;
    const PxgVec3 selfDisp = p - stStart;
    for (uint j = range.x; j < range.z; ++j)
    {
        const uint ref = t->forceRefs[j];
        const uint fIdx = ref >> 3u;
        const bool second = (ref & 4u) != 0u;
        const uint k = ref & 3u;
        const uint fb = fIdx * 5u;
        const float4 ng = t->forceFeats[fb + 0u];
        const float4 waR = t->forceFeats[fb + 1u];
        const float4 wbD = t->forceFeats[fb + 2u];
        const uint4 id0 = ((uint4*)t->forceFeats)[fb + 3u];
        const uint4 id1 = ((uint4*)t->forceFeats)[fb + 4u];
        const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
        const float gap = ng.w + avbdSurfSelfMotionForceSpv(t, id0, id1, id, selfDisp, rn, waR, wbD);
        const AvbdSurfOgcAct env = avbdSurfOgcNormalEnvelope(gap, wbD.w, waR.w, t->ogcSep, waR.w);
        if (env.force > 0.0f)
        {
            const float4 w4 = second ? wbD : waR;
            const float w = (k == 0u) ? w4.x : ((k == 1u) ? w4.y : w4.z);
            g = g - rn * (w * env.force);
            if (residualOnly)
            {
                const float he = abs(w) * env.hessian;
                extraStiff += he;
                if (needMetric)
                    avbdSurfSym3AddOuter(H, rn, he);
            }
            else
            {
                float sameWeight;
                if (myColor < 4u)
                {
                    sameWeight = avbdSurfUnpackCSum(id1, myColor);
                }
                else
                {
                    sameWeight = 0.0f;
                    if (waR.x != 0.0f && t->nodeColor[id0.x] == myColor) sameWeight += abs(waR.x);
                    if (waR.y != 0.0f && t->nodeColor[id0.y] == myColor) sameWeight += abs(waR.y);
                    if (waR.z != 0.0f && t->nodeColor[id0.z] == myColor) sameWeight += abs(waR.z);
                    if (wbD.x != 0.0f && t->nodeColor[id0.w] == myColor) sameWeight += abs(wbD.x);
                    if (wbD.y != 0.0f && t->nodeColor[id1.x] == myColor) sameWeight += abs(wbD.y);
                    if (wbD.z != 0.0f && t->nodeColor[id1.y] == myColor) sameWeight += abs(wbD.z);
                }
                avbdSurfSym3AddOuter(H, rn, abs(w) * sameWeight * env.hessian);
            }
        }
    }
    }

    const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(p));
    bool hasStaticPlane = false;
    for (uint ref = headRef; ref != PXG_MAX_U32;)
    {
        const uint rIdx = ref / 3u;
        const uint k = ref % 3u;
        const uint isDyn = lean ? 0u : t->rows[rIdx].isDynamic;
        const uint arity = t->rows[rIdx].arity;
        if (isDyn == 0u && arity == 1u)
        {
            hasStaticPlane = true;
        }
        else
        {
            const PxgVec3 wts = t->rows[rIdx].weights;
            const float w = avbdSurfVec3Comp(wts, k);
            if (abs(w) > 1.0e-6f)
            {
                const PxgVec3 rn = t->rows[rIdx].normal;
                PxgVec3 f;
                float sn, stVal;
                avbdSurfForce(rn, t->rows[rIdx].gap, t->rows[rIdx].rho, t->rows[rIdx].dual, t->rows[rIdx].friction,
                    avbdSurfDeltaByIdxSpv(t, rIdx, posArr), f, sn, stVal);
                g = g + f * w;
                const float w2 = w * w;
                if (residualOnly) extraStiff += ((isDyn != 0u) ? stVal : max(sn, stVal)) * w2;
                if (needMetric)
                {
                    avbdSurfSym3AddDiag(H, stVal * w2);
                    avbdSurfSym3AddOuter(H, rn, (sn - stVal) * w2);
                }
            }
        }
        ref = t->rows[rIdx].next[k];
    }

    if (!lean && uint64_t(t->attachHeads) != 0ull && uint64_t(t->attachRows) != 0ull)
    {
        for (uint ref = t->attachHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdSurfAttachRowSpv aRow = t->attachRows[ref / 3u];
            const uint k = ref % 3u;
            const float w = avbdSurfVec3Comp(aRow.weights, k);
            PxgVec3 xc = pxgVec3Zero();
            for (uint m = 0u; m < aRow.arity; ++m)
            {
                const float4 pm = posArr[aRow.vertices[m]];
                xc = xc + pxgVec3(pm.x, pm.y, pm.z) * avbdSurfVec3Comp(aRow.weights, m);
            }
            const PxgVec3 f = aRow.dual + (xc - aRow.targetWorld) * aRow.rho;
            g = g + f * w;
            if (residualOnly) extraStiff += aRow.rho * (w * w);
            if (needMetric) avbdSurfSym3AddDiag(H, aRow.rho * (w * w));
            ref = aRow.next[k];
        }
    }

    if (!lean && uint64_t(t->coupleHeads) != 0ull && uint64_t(t->couplingRows) != 0ull)
    {
        for (uint ref = t->coupleHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuCouplingRow row = t->couplingRows[ref >> 2u];
            const uint k = ref & 3u;
            if ((row.flags & AVBD_COUPLE_ACTIVE) != 0u && row.rho > 0.0f)
            {
                const float w = row.weights[k];
                if ((row.flags & AVBD_COUPLE_CONTACT) != 0u)
                {
                    const PxgVec3 n = row.normal;
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (row.body != 0u && uint64_t(livePoses) != 0ull)
                    {
                        const AvbdGpuLivePose lp = livePoses[row.body];
                        rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
                    }
                    PxgVec3 delta = rigidDisp * -1.0f;
                    for (uint m = 0u; m < row.arity; ++m)
                    {
                        const uint mv = row.nodes[m];
                        const float4 pm = posArr[mv];
                        const float4 sm = t->startInvMass[mv];
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - pxgVec3(sm.x, sm.y, sm.z)) * row.weights[m];
                    }
                    const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
                    g = g + ev.force * w;
                    if (residualOnly) extraStiff += ev.st1 * (w * w);
                    if (needMetric) avbdSurfSym3AddMat33(H, avbdSoftContactHessian3(n, ev), w * w);
                }
                else
                {
                    PxgVec3 xc = pxgVec3Zero();
                    for (uint m = 0u; m < row.arity; ++m)
                    {
                        const float4 pm = posArr[row.nodes[m]];
                        xc = xc + pxgVec3(pm.x, pm.y, pm.z) * row.weights[m];
                    }
                    PxgVec3 pRb = row.localAnchor;
                    if (row.body != 0u && uint64_t(livePoses) != 0ull)
                    {
                        const AvbdGpuLivePose lp = livePoses[row.body];
                        pRb = lp.p + pxgQuatRotate(lp.q, row.localAnchor);
                    }
                    const PxgVec3 f = row.dual + (xc - pRb) * row.rho;
                    g = g + f * w;
                    if (residualOnly) extraStiff += row.rho * (w * w);
                    if (needMetric) avbdSurfSym3AddDiag(H, row.rho * (w * w));
                }
            }
            ref = row.next[k];
        }
    }

    if (!lean && uint64_t(t->femAttachHeads) != 0ull && uint64_t(t->femAttachRows) != 0ull)
    {
        for (uint ref = t->femAttachHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuFemAttachRow fRow = t->femAttachRows[ref >> 3u];
            const uint side = (ref >> 2u) & 1u;
            const uint k = ref & 3u;
            if ((fRow.flags & AVBD_FEM_ATT_ACTIVE) != 0u && fRow.rho > 0.0f)
            {
                const uint arity = (side == 0u) ? fRow.arity0 : fRow.arity1;
                PxgVec3 pSelf = pxgVec3Zero();
                for (uint m = 0u; m < arity; ++m)
                {
                    const uint mv = (side == 0u) ? fRow.nodes0[m] : fRow.nodes1[m];
                    const float mw = (side == 0u) ? fRow.weights0[m] : fRow.weights1[m];
                    const float4 pm = posArr[mv];
                    pSelf = pSelf + pxgVec3(pm.x, pm.y, pm.z) * mw;
                }
                const PxgVec3 pOther = (side == 0u) ? fRow.p1 : fRow.p0;
                const float sign = (side == 0u) ? 1.0f : -1.0f;
                const float w = (side == 0u) ? fRow.weights0[k] : fRow.weights1[k];
                const bool sameDomainJacobi = ((fRow.flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) == 0u);
                const float mmScale = sameDomainJacobi ? 2.0f : 1.0f;
                if ((fRow.flags & AVBD_FEM_ATT_CONTACT) != 0u)
                {
                    const PxgVec3 delta = (side == 0u)
                        ? ((pSelf - fRow.p0Start) - (pOther - fRow.p1Start))
                        : ((pOther - fRow.p0Start) - (pSelf - fRow.p1Start));
                    const AvbdSoftContactEval ev = avbdSoftEvalFemContactForceSpv(fRow, delta);
                    g = g + ev.force * (sign * w);
                    if (residualOnly) extraStiff += mmScale * ev.st1 * (w * w);
                    if (needMetric) avbdSurfSym3AddMat33(H, avbdSoftContactHessian3(fRow.normal, ev), mmScale * w * w);
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = fRow.dual + err * fRow.rho;
                    g = g + f * (sign * w);
                    if (residualOnly) extraStiff += mmScale * fRow.rho * (w * w);
                    if (needMetric) avbdSurfSym3AddDiag(H, mmScale * fRow.rho * (w * w));
                }
            }
            ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
        }
    }

    if (!lean && uint64_t(t->particleFemLoads) != 0ull)
    {
        const AvbdGpuParticleFemVertLoad ld = t->particleFemLoads[id];
        const float hTrace = ld.h00 + ld.h11 + ld.h22;
        if (hTrace > 0.0f || ld.gx != 0.0f || ld.gy != 0.0f || ld.gz != 0.0f)
        {
            const PxgVec3 dpRef = p - pxgVec3(ld.refX, ld.refY, ld.refZ);
            g = g + pxgVec3(
                ld.gx + ld.h00 * dpRef.x + ld.h01 * dpRef.y + ld.h02 * dpRef.z,
                ld.gy + ld.h01 * dpRef.x + ld.h11 * dpRef.y + ld.h12 * dpRef.z,
                ld.gz + ld.h02 * dpRef.x + ld.h12 * dpRef.y + ld.h22 * dpRef.z);
            if (residualOnly) extraStiff += hTrace;
            if (needMetric)
            {
                H.d0 += ld.h00; H.d1 += ld.h11; H.d2 += ld.h22;
                H.s01 += ld.h01; H.s02 += ld.h02; H.s12 += ld.h12;
            }
        }
    }

    PxgVec3 dp = pxgVec3Zero();
    PxgVec3 staticNormal = pxgVec3Zero();
    PxgVec3 staticResidual = pxgVec3Zero();
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        AvbdSurfSym3 L;
        if (!avbdSurfFactorSym3(H, L, inertia) || !avbdSurfApplySym3(L, g, dp))
        {
            pxgAtomicOr(t->diagnostics + 3u, 0x40u);
            return;
        }
        if (hasStaticPlane)
            avbdSurfSolveStaticContactSym3Spv<residualOnly>(t, id, stStart, p, inertia, g, H, L, dp,
                staticNormal, staticResidual, extraStiff, hasStaticResidual);
    }

    if (residualOnly)
    {
        if (hasStaticResidual)
        {
            t->supportNormals[id] = staticNormal;
            t->residual[id] = staticResidual;
            t->snapshot[id] = pxgVec3(extraStiff, 0.0f, 0.0f);
            return;
        }
        PxgVec3 normal = pxgVec3Zero();
        float inward = 0.0f;
        for (uint ref = headRef; ref != PXG_MAX_U32;)
        {
            const uint rIdx = ref / 3u;
            const PxgVec3 rn = t->rows[rIdx].normal;
            const uint isDyn = lean ? 0u : t->rows[rIdx].isDynamic;
            const uint arity = t->rows[rIdx].arity;
            const float gap = (isDyn != 0u || arity != 1u)
                ? (t->rows[rIdx].gap + pxgDot(avbdSurfDeltaSnapSpv(t, rIdx), rn))
                : (pxgDot(rn, p - t->rows[rIdx].endPoint) - t->rows[rIdx].restOffset);
            const float load = pxgDot(rn, g);
            if (gap <= guard && load > inward) { normal = rn; inward = load; }
            ref = t->rows[rIdx].next[ref % 3u];
        }
        if (!lean && uint64_t(t->coupleHeads) != 0ull && uint64_t(t->couplingRows) != 0ull)
        {
            for (uint ref = t->coupleHeads[id]; ref != PXG_MAX_U32;)
            {
                const AvbdGpuCouplingRow row = t->couplingRows[ref >> 2u];
                if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT))
                {
                    const PxgVec3 n = row.normal;
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (row.body != 0u && uint64_t(livePoses) != 0ull)
                    {
                        const AvbdGpuLivePose lp = livePoses[row.body];
                        rigidDisp = (lp.p + pxgQuatRotate(lp.q, row.localAnchor)) - row.startAnchor;
                    }
                    PxgVec3 delta = rigidDisp * -1.0f;
                    for (uint m = 0u; m < row.arity; ++m)
                    {
                        const uint mv = row.nodes[m];
                        const float4 pm = posArr[mv];
                        const float4 sm = t->startInvMass[mv];
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - pxgVec3(sm.x, sm.y, sm.z)) * row.weights[m];
                    }
                    const float gap = row.gap + pxgDot(delta, n);
                    const float load = pxgDot(n, g);
                    if (gap <= guard && load > inward) { normal = n; inward = load; }
                }
                ref = row.next[ref & 3u];
            }
        }
        t->supportNormals[id] = normal;
        t->residual[id] = g - normal * inward;
        t->snapshot[id] = pxgVec3(extraStiff, 0.0f, 0.0f);
        return;
    }

    const PxgVec3 cand = avbdSurfAdmissibleRigidSpv(false, t, posArr, id, p + dp);
    const PxgVec3 nextP = avbdSurfProjectOgcFastSpv<false, true>(t, posArr, id, cand, p);
    posArr[id] = float4(nextP.x, nextP.y, nextP.z, invMass);
}

void avbdSurfSolveNodeSpv(
    bool residualOnly, AvbdSurfTableSpv* t, float4* posArr, uint id,
    float dt, bool substepped, AvbdGpuLivePose* livePoses)
{
    if (residualOnly)
        avbdSurfSolveNodeImplSpv<true, false>(t, posArr, id, dt, substepped, livePoses);
    else
        avbdSurfSolveNodeImplSpv<false, false>(t, posArr, id, dt, substepped, livePoses);
}

void avbdSurfSeedSpv(AvbdSurfTableSpv* t, float4* posArr, uint tid, uint stride)
{
    for (uint i = tid; i < t->count; i += stride)
    {
        const float4 st4 = t->startInvMass[i];
        const float guard = t->hatPos[i].w;
        const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
        const PxgVec3 p = (st4.w > 0.0f)
            ? avbdSurfProjectOgcFastSpv<true, false>(t, posArr, i, t->seeds[i], start)
            : start;
        posArr[i] = float4(p.x, p.y, p.z, st4.w);
        t->snapshot4[i] = float4(p.x - start.x, p.y - start.y, p.z - start.z, guard);
    }
}

void avbdSurfRestrictBasisSpv(AvbdSurfTableSpv* t, float4* posArr, float dt, uint lvlIdx, uint i)
{
    (void)posArr;
    AvbdSurfLevelSpv* level = &t->levels[lvlIdx];
    PxgVec3 g = pxgVec3Zero();
    const uint beg = level->offsets[i];
    const uint end = level->offsets[i + 1u];
    float mass = 0.0f;
    float extraStiff = 0.0f;
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level->terms[j];
        const float inv = t->state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            g = g + t->residual[term.vertex] * term.weight;
            mass += term.weight / inv;
            extraStiff += t->snapshot[term.vertex].x * term.weight;
        }
    }
    const float dampFactor = 1.0f + max(0.0f, t->elasticDamp / dt);
    const float diag = level->diagonal[i] * dampFactor + extraStiff + mass / (dt * dt);
    level->delta[i] = (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero();
}

PxgVec3 avbdSurfProlongBasisPosSpv(AvbdSurfTableSpv* t, float4* posArr, uint lvlIdx, uint v)
{
    const float4 xf = posArr[v];
    const PxgVec3 x = pxgVec3(xf.x, xf.y, xf.z);
    if (xf.w == 0.0f)
        return x;
    AvbdSurfLevelSpv* level = &t->levels[lvlIdx];
    const AvbdSurfBasisNodeSpv b = level->interpolation[v];
    PxgVec3 delta = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
        delta = delta + level->delta[b.id[k]] * b.w[k];
    const PxgVec3 normal = t->supportNormals[v];
    delta = delta - normal * pxgDot(normal, delta);
    const PxgVec3 cand = avbdSurfAdmissibleRigidSpv(false, t, posArr, v, x + delta);
    return avbdSurfProjectOgcFastSpv<false, true>(t, posArr, v, cand, x);
}

// Keep inline inside [noinline] avbdSurfPrimalSpv: nested DontInline functions containing
// workgroup barriers trigger NVIDIA Vulkan Lovelace INSTRUCTION_POINTER_INVALID faults.
void avbdSurfBasisPrimalSpv(
    AvbdSurfTableSpv* t, float4* posArr, float dt,
    uint tid, uint stride, uint lvlIdx, AvbdGpuLivePose* livePoses)
{
    for (uint v = tid; v < t->count; v += stride)
        avbdSurfSolveNodeSpv(true, t, posArr, v, dt, false, livePoses);
    pxgStorageGroupBarrier();
    const uint levelCount = t->levels[lvlIdx].count;
    for (uint i = tid; i < levelCount; i += stride)
        avbdSurfRestrictBasisSpv(t, posArr, dt, lvlIdx, i);
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t->count; v += stride)
        t->residual[v] = avbdSurfProlongBasisPosSpv(t, posArr, lvlIdx, v);
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t->count; v += stride)
    {
        const float4 xf = posArr[v];
        const float4 st = t->startInvMass[v];
        const float guard = t->hatPos[v].w;
        if (xf.w != 0.0f)
        {
            const PxgVec3 r = t->residual[v];
            posArr[v] = float4(r.x, r.y, r.z, xf.w);
            t->snapshot4[v] = float4(r.x - st.x, r.y - st.y, r.z - st.z, guard);
        }
        else
        {
            t->snapshot4[v] = float4(0.0f, 0.0f, 0.0f, guard);
        }
    }
    pxgStorageGroupBarrier();
}

void avbdSurfRecenterEndPlanesSpv(AvbdSurfTableSpv* t, uint tid, uint stride)
{
    if (t->disableSelfCollision != 0u || uint64_t(t->featureCount) == 0ull || t->featureCapacity == 0u)
        return;
    const uint cnt = min(*t->featureCount, t->featureCapacity);
    for (uint j = tid; j < cnt; j += stride)
    {
        const float4 ng = t->featNrmGap[j];
        const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
        const uint4 ia = t->featIdsA[j];
        const uint4 ib = t->featIdsB[j];
        const float4 fa = t->featFlrA[j];
        const float4 fb = t->featFlrB[j];
        const float previous = t->planeShift[j];
        float minA = PXG_MAX_F32;
        float minB = PXG_MAX_F32;
        {
            const float4 d = t->snapshot4[ia.x];
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.x - d.w);
        }
        if (ia.w > 1u)
        {
            const float4 d = t->snapshot4[ia.y];
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.y - d.w);
        }
        if (ia.w > 2u)
        {
            const float4 d = t->snapshot4[ia.z];
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.z - d.w);
        }
        {
            const float4 d = t->snapshot4[ib.x];
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.x - d.w);
        }
        if (ib.w > 1u)
        {
            const float4 d = t->snapshot4[ib.y];
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.y - d.w);
        }
        if (ib.w > 2u)
        {
            const float4 d = t->snapshot4[ib.z];
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.z - d.w);
        }
        t->planeShift[j] = previous + 0.5f * (max(0.0f, minA - previous) - max(0.0f, minB + previous));
    }
}

[noinline]
void avbdSurfPrimalSpv(
    AvbdSurfTableSpv* t, float4* posArr, float dt, uint tid, uint stride,
    uint iteration, uint totalIterations, bool substepped, AvbdGpuLivePose* livePoses)
{
    if (iteration == 0u)
    {
        for (uint sweep = 0u; sweep < 1u; ++sweep)
        {
            avbdSurfRecenterEndPlanesSpv(t, tid, stride);
            pxgStorageGroupBarrier();
            for (uint v = tid; v < t->count; v += stride)
            {
                const float4 accepted = posArr[v];
                if (accepted.w > 0.0f)
                {
                    const float4 st = t->startInvMass[v];
                    const PxgVec3 np = avbdSurfProjectOgcSpv(true, t, posArr, v, t->seeds[v],
                        pxgVec3(accepted.x, accepted.y, accepted.z));
                    posArr[v] = float4(np.x, np.y, np.z, accepted.w);
                    t->snapshot4[v] = float4(np.x - st.x, np.y - st.y, np.z - st.z, t->hatPos[v].w);
                }
            }
            pxgStorageGroupBarrier();
        }
    }
    const bool finalIter = (iteration + 1u >= totalIterations);
    const uint topLvl = (t->numLevels > 0u) ? min(t->numLevels - 1u, 4u) : 0u;
    const uint numLevels = (topLvl > 1u && t->levels[topLvl].count < 16u) ? topLvl : (topLvl + 1u);
    if (finalIter)
    {
        avbdSurfRecenterEndPlanesSpv(t, tid, stride);
        pxgStorageGroupBarrier();
        avbdSurfBasisPrimalSpv(t, posArr, dt, tid, stride, 0u, livePoses);
    }
    avbdSurfRecenterEndPlanesSpv(t, tid, stride);
    pxgStorageGroupBarrier();
    const bool revColors = (iteration & 1u) != 0u;
    for (uint ci = 0u; ci < t->colors; ++ci)
    {
        const uint c = revColors ? (t->colors - 1u - ci) : ci;
        const uint cBeg = t->colorEnds[c];
        const uint cEnd = t->colorEnds[c + 1u];
        for (uint j = cBeg + tid; j < cEnd; j += stride)
            avbdSurfSolveNodeSpv(false, t, posArr, t->order[j], dt, substepped, livePoses);
        pxgStorageGroupBarrier();
        for (uint j = cBeg + tid; j < cEnd; j += stride)
        {
            const uint id = t->order[j];
            const float4 pf = posArr[id];
            const float4 st = t->startInvMass[id];
            t->snapshot4[id] = float4(pf.x - st.x, pf.y - st.y, pf.z - st.z, t->hatPos[id].w);
        }
        pxgStorageGroupBarrier();
    }
    avbdSurfRecenterEndPlanesSpv(t, tid, stride);
    if (!finalIter)
    {
        pxgStorageGroupBarrier();
        const uint lvlIdx = iteration % numLevels;
        avbdSurfBasisPrimalSpv(t, posArr, dt, tid, stride, lvlIdx, livePoses);
        avbdSurfRecenterEndPlanesSpv(t, tid, stride);
    }
}

void avbdSurfDualExSpv(AvbdSurfTableSpv* t, float4* posArr, uint tid, uint stride, float dynGrow, uint flags)
{
    const bool doOgcDual = (flags & 1u) != 0u;
    const bool doRecenter = (flags & 2u) != 0u;
    if (doOgcDual && t->disableSelfCollision == 0u && uint64_t(t->forceFeatCount) != 0ull && t->featureCapacity > 0u)
    {
        const uint ffCount = min(*t->forceFeatCount, t->featureCapacity);
        for (uint i = tid; i < ffCount; i += stride)
        {
            const uint fb = i * 5u;
            const float4 ng = t->forceFeats[fb + 0u];
            const float4 waR = t->forceFeats[fb + 1u];
            const float4 wbD = t->forceFeats[fb + 2u];
            const uint4 id0 = ((uint4*)t->forceFeats)[fb + 3u];
            const uint4 id1 = ((uint4*)t->forceFeats)[fb + 4u];
            const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
            PxgVec3 disp = pxgVec3Zero();
            if (waR.x != 0.0f) { const float4 d = t->snapshot4[id0.x]; disp = disp + pxgVec3(d.x, d.y, d.z) * waR.x; }
            if (waR.y != 0.0f) { const float4 d = t->snapshot4[id0.y]; disp = disp + pxgVec3(d.x, d.y, d.z) * waR.y; }
            if (waR.z != 0.0f) { const float4 d = t->snapshot4[id0.z]; disp = disp + pxgVec3(d.x, d.y, d.z) * waR.z; }
            if (wbD.x != 0.0f) { const float4 d = t->snapshot4[id0.w]; disp = disp + pxgVec3(d.x, d.y, d.z) * wbD.x; }
            if (wbD.y != 0.0f) { const float4 d = t->snapshot4[id1.x]; disp = disp + pxgVec3(d.x, d.y, d.z) * wbD.y; }
            if (wbD.z != 0.0f) { const float4 d = t->snapshot4[id1.y]; disp = disp + pxgVec3(d.x, d.y, d.z) * wbD.z; }
            const float gap = ng.w + pxgDot(rn, disp);
            t->forceFeats[fb + 2u].w = -avbdSurfOgcNormalResolvent(-wbD.w - waR.w * gap, waR.w, t->ogcSep, waR.w);
        }
    }
    if (doRecenter)
        avbdSurfRecenterEndPlanesSpv(t, tid, stride);
    const uint rCount = min(*t->nrRows, t->capacity);
    for (uint i = tid; i < rCount; i += stride)
    {
        const uint arity = t->rows[i].arity;
        if (arity == 0u || t->rows[i].slot != t->slot) continue;
        const PxgVec3 rn = t->rows[i].normal;
        const float rRho = t->rows[i].rho;
        PxgVec3 force;
        float sn, stVal;
        avbdSurfForce(rn, t->rows[i].gap, rRho, t->rows[i].dual, t->rows[i].friction, avbdSurfDeltaSnapSpv(t, i), force, sn, stVal);
        t->rows[i].dual = force;
        if (t->rows[i].isDynamic != 0u && sn > 0.0f)
            t->rows[i].rho = min(rRho * dynGrow, AVBD_CONTACT_PENALTY_MAX);
    }
    if (uint64_t(t->attachRows) != 0ull && t->attachCount > 0u)
    {
        for (uint i = tid; i < t->attachCount; i += stride)
        {
            const AvbdSurfAttachRowSpv r = t->attachRows[i];
            if (r.arity == 0u || !(r.rho > 0.0f)) continue;
            PxgVec3 xc = pxgVec3Zero();
            for (uint m = 0u; m < r.arity; ++m)
            {
                const float4 pm = posArr[r.vertices[m]];
                xc = xc + pxgVec3(pm.x, pm.y, pm.z) * avbdSurfVec3Comp(r.weights, m);
            }
            t->attachRows[i].dual = r.dual + (xc - r.targetWorld) * r.rho;
            t->attachRows[i].rho = min(r.rho * 2.0f, AVBD_CONTACT_PENALTY_MAX);
        }
    }
}

void avbdSurfDualSpv(AvbdSurfTableSpv* t, float4* posArr, uint tid, uint stride, float dynGrow)
{
    avbdSurfDualExSpv(t, posArr, tid, stride, dynGrow, 1u);
}

[noinline]
void avbdSurfPublishSpv(AvbdSurfTableSpv* t, AvbdSurfClothViewSpv fc, float dt, uint tid, uint stride, float fullDt)
{
    const bool failed = (t->diagnostics[3] != 0u);
    for (uint i = tid; i < t->count; i += stride)
    {
        if (failed)
        {
            const AvbdSurfStateSpv st = t->state[i];
            const float4 fs = float4(st.frameStart.x, st.frameStart.y, st.frameStart.z, st.invMass);
            fc.positionInvMass[i] = fs;
            fc.velocityInvMass[i] = float4(0.0f, 0.0f, 0.0f, st.invMass);
            fc.accumDeltaPos[i] = float4(0.0f, 0.0f, 0.0f, st.invMass);
            fc.prevPosInContactOffset[i] = fs;
            continue;
        }
        const float4 x = fc.positionInvMass[i];
        const PxgVec3 xv = pxgVec3(x.x, x.y, x.z);
        const PxgVec3 dSub = xv - t->state[i].start;
        const PxgVec3 dFrame = xv - t->state[i].frameStart;
        PxgVec3 vel = dSub * (1.0f / dt);
        if (fullDt > dt)
        {
            const PxgVec3 frameVel = dFrame * (1.0f / fullDt);
            PxgVec3 avgVel = frameVel;
            const float gSq = pxgDot(t->gravity, t->gravity);
            if (gSq > 0.0f)
            {
                const float gMag = sqrt(gSq);
                const PxgVec3 gDir = t->gravity * (1.0f / gMag);
                const float vFall = pxgDot(frameVel, gDir);
                if (vFall > 0.0f)
                {
                    const float maxRamp = 0.5f * (fullDt - dt) * gMag;
                    const float rampRatio = (fullDt - dt) / (fullDt + dt);
                    avgVel = avgVel + gDir * min(maxRamp, rampRatio * vFall);
                }
            }
            const float avgSq = pxgDot(avgVel, avgVel);
            const float velSq = pxgDot(vel, vel);
            if (avgSq < velSq && velSq > 0.0f)
                vel = vel * sqrt(avgSq / velSq);
            const float settleTol = fc.settlingThreshold * fullDt;
            if (settleTol > 0.0f && pxgDot(dFrame, dFrame) < settleTol * settleTol)
                vel = vel * (1.0f - min(1.0f, fc.settlingDamping * fullDt));
        }
        if (x.w > 0.0f && t->maxLinearVelocity > 0.0f && t->maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vel, vel);
            const float limSq = t->maxLinearVelocity * t->maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vel = vel * (t->maxLinearVelocity * rsqrt(vSq));
        }
        fc.velocityInvMass[i] = float4(vel.x, vel.y, vel.z, x.w);
        fc.accumDeltaPos[i] = float4(dFrame.x, dFrame.y, dFrame.z, x.w);
        fc.prevPosInContactOffset[i] = x;
    }
}

[noinline]
void avbdSurfBeginSubstepStandaloneSpv(
    AvbdSurfTableSpv* t, AvbdSurfClothViewSpv fc,
    uint s, uint substeps, float dt, float h, uint tid, uint stride)
{
    const float dampFull = 1.0f - min(1.0f, t->linearDamping * dt);
    const float dampSub = 1.0f - min(1.0f, t->linearDamping * h);
    for (uint i = tid; i < t->count; i += stride)
    {
        const float invM = t->state[i].invMass;
        PxgVec3 start;
        PxgVec3 hat;
        if (s == 0u)
        {
            start = t->state[i].frameStart;
            const float4 vf = fc.velocityInvMass[i];
            const PxgVec3 vIn = pxgVec3(vf.x, vf.y, vf.z);
            const PxgVec3 v0 = (dampFull > 1.0e-6f) ? (vIn * (1.0f / dampFull) - t->gravity * dt) : pxgVec3Zero();
            hat = (invM > 0.0f) ? (start + (v0 + t->gravity * h) * (dampSub * h)) : start;
        }
        else
        {
            const float4 pf = fc.positionInvMass[i];
            start = pxgVec3(pf.x, pf.y, pf.z);
            const PxgVec3 vSub = (start - t->state[i].start) * (1.0f / h);
            hat = (invM > 0.0f) ? (start + (vSub + t->gravity * h) * (dampSub * h)) : start;
        }
        const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
        t->state[i].start = start;
        t->state[i].hat = hat;
        t->startInvMass[i] = float4(start.x, start.y, start.z, invM);
        t->hatPos[i] = float4(hat.x, hat.y, hat.z, guard);
        t->snapshot4[i] = float4(0.0f, 0.0f, 0.0f, guard);
        avbdSurfElasticSeedSpv(t, fc.positionInvMass, i);
    }
    pxgStorageGroupBarrier();

    const uint n = min(*t->nrRows, t->capacity);
    const float invSub = 1.0f / float(substeps);
    for (uint i = tid; i < n; i += stride)
    {
        AvbdSurfRigidRowSpv row = t->rows[i];
        if (row.arity == 0u || row.slot != t->slot) continue;
        if (row.body != 0u)
        {
            if (s == 0u)
            {
                row.endPoint = row.endPoint - row.rigidTravel;
                row.rigidTravel = row.rigidTravel * invSub;
            }
            row.endPoint = row.endPoint + row.rigidTravel;
        }
        float w = row.rigidMobility;
        PxgVec3 trial = row.rigidTravel * -1.0f;
        for (uint k = 0u; k < row.arity; ++k)
        {
            const AvbdSurfStateSpv st = t->state[row.vertices[k]];
            const float wk = avbdSurfVec3Comp(row.weights, k);
            w += wk * wk * st.invMass;
            trial = trial + (st.hat - st.start) * wk;
        }
        if (w > 0.0f)
        {
            const float invWH2 = 1.0f / (w * h * h);
            row.rho = AVBD_CONTACT_CONDITIONING * invWH2;
            const float gap = row.gap + pxgDot(trial, row.normal);
            row.dual = row.normal * (min(0.0f, gap) * invWH2);
        }
        row.seedImpulseDt = pxgVec3Zero();
        row.seedInverseMobility = 0.0f;
        t->rows[i] = row;
    }
    pxgStorageGroupBarrier();
}

void avbdSurfEndSubstepStandaloneSpv(AvbdSurfTableSpv* t, float4* posArr, uint tid, uint stride)
{
    const uint n = min(*t->nrRows, t->capacity);
    for (uint i = tid; i < n; i += stride)
    {
        if (t->rows[i].arity == 0u || t->rows[i].slot != t->slot) continue;
        t->rows[i].gap = t->rows[i].gap + pxgDot(avbdSurfDeltaByIdxSpv(t, i, posArr), t->rows[i].normal);
    }
    pxgStorageGroupBarrier();
}

// ---------------------------------------------------------------------------
// 9 Surface / FEM-FEM Kernels (SPIR-V)
// ---------------------------------------------------------------------------

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceBeginAllLaunch(
    AvbdSurfTableSpv* tables,
    uint nbTables,
    uint8_t* cloths,
    PxgSolverSharedDescAvbd* sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint a = gid.y;
    if (a >= nbTables) return;
    AvbdSurfTableSpv* t = tables + a;
    const AvbdSurfClothViewSpv fc = avbdSurfLdClothSpv(cloths, t->slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u)
    {
        if (uint64_t(t->diagnostics) != 0ull) t->diagnostics[3] = 0u;
        if (uint64_t(t->dynamicCount) != 0ull) *t->dynamicCount = 0u;
        if (uint64_t(t->femAttachCount) != 0ull) *t->femAttachCount = 0u;
        if (uint64_t(t->solvedStandalone) != 0ull) *t->solvedStandalone = 0u;
    }
    for (uint i = tid; i < t->count; i += stride)
    {
        const float4 x = fc.positionInvMass[i];
        const PxgVec3 start = pxgVec3(x.x, x.y, x.z);
        const float4 vf = fc.velocityInvMass[i];
        PxgVec3 vPred = pxgVec3(vf.x, vf.y, vf.z);
        if (x.w > 0.0f && t->maxLinearVelocity > 0.0f && t->maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vPred, vPred);
            const float limSq = t->maxLinearVelocity * t->maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vPred = vPred * (t->maxLinearVelocity * rsqrt(vSq));
        }
        const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
        AvbdSurfStateSpv st;
        st.start = start;
        st.hat = (x.w > 0.0f) ? (start + vPred * dt) : start;
        st.frameStart = start;
        st.invMass = x.w;
        t->state[i] = st;
        t->startInvMass[i] = float4(start.x, start.y, start.z, x.w);
        t->hatPos[i] = float4(st.hat.x, st.hat.y, st.hat.z, guard);
        t->snapshot4[i] = float4(0.0f, 0.0f, 0.0f, guard);
        t->heads[i] = PXG_MAX_U32;
        if (uint64_t(t->attachHeads) != 0ull) t->attachHeads[i] = PXG_MAX_U32;
        if (uint64_t(t->coupleHeads) != 0ull) t->coupleHeads[i] = PXG_MAX_U32;
        if (uint64_t(t->femAttachHeads) != 0ull) t->femAttachHeads[i] = PXG_MAX_U32;
        avbdSurfElasticSeedSpv(t, fc.positionInvMass, i);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceCompileAllLaunch(
    uint8_t* cloths, uint clothSlots, uint* count, uint capacity,
    AvbdFemOtherContactInfoSpv* infos, float4* points, float4* normals,
    float4* barycentrics, uint* solverIndices, uint solverBodies,
    AvbdSurfRigidRowSpv* rows, AvbdSurfTableSpv* tables, uint* slotToActive, uint nbActiveCloths,
    PxgSolverSharedDescAvbd* shared,
    uint8_t* rigidMaterials, uint rigidMaterialCount,
    uint8_t* clothMaterials, uint clothMaterialCount,
    uint8_t* rawAttachments, uint* activeAttachments, uint numAttachments,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = shared->iterativeData;
    const float dt = shared->dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    const uint size = (uint64_t(count) != 0ull) ? (*count) : 0u;
    if (size > capacity)
    {
        if (tid == 0u && nbActiveCloths > 0u)
            pxgAtomicAdd(tables[0].diagnostics + 3u, 1u);
        return;
    }

    for (uint i = tid; i < size; i += stride)
    {
        rows[i].arity = 0u;
        const AvbdFemOtherContactInfoSpv info = infos[i];
        const uint slot = info.pairInd1 >> 20u;
        const uint element = info.pairInd1 & AVBD_SURF_MAX_TRI_ID;
        const PxgNodeIndex node = info.pairInd0;
        if (slot >= clothSlots) continue;
        const uint actIdx = slotToActive[slot];
        if (actIdx >= nbActiveCloths) continue;
        AvbdSurfTableSpv* table = tables + actIdx;
        uint* totals = table->diagnostics;
        if (element == AVBD_SURF_MAX_TRI_ID)
        {
            pxgAtomicAdd(totals + 2u, 1u);
            continue;
        }
        const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, slot);
        const float4 b = barycentrics[i];
        const float4 n = normals[i];
        const float4 p = points[i];

        uint rb = 0u;
        if (pxgNodeIndexIsArticulation(node))
        {
            if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
            {
                pxgAtomicAdd(totals + 3u, 1u);
                continue;
            }
            const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[pxgNodeIndexId(node)].articulationRemapId;
            if (artiRemapId >= iter.totalArticulationCapacity)
            {
                pxgAtomicAdd(totals + 3u, 1u);
                continue;
            }
            const uint base = iter.artiLinkBase[artiRemapId];
            if (base == 0xFFFFFFFFu)
            {
                pxgAtomicAdd(totals + 3u, 1u);
                continue;
            }
            rb = base + pxgNodeIndexArticulationLinkId(node);
        }
        else if (!pxgNodeIndexIsStaticBody(node))
        {
            rb = solverIndices[pxgNodeIndexId(node)];
        }

        const PxgVec3 worldN = pxgVec3(n.x, n.y, n.z);
        const PxgVec3 worldP = pxgVec3(p.x, p.y, p.z);
        const float gap = n.w - p.w;
        if (rb >= solverBodies || !avbdVolIsNormalized(worldN) || !avbdIsFiniteV3(worldP) || !avbdIsFiniteF(gap))
        {
            pxgAtomicAdd(totals + 3u, 1u);
            continue;
        }

        uint arity = 0u;
        uint verts[3] = { 0u, 0u, 0u };
        PxgVec3 wts = pxgVec3Zero();
        if (b.w != 0.0f && element < cloth.nbVerts)
        {
            arity = 1u;
            verts[0] = element;
            wts = pxgVec3(1.0f, 0.0f, 0.0f);
        }
        else if (b.w == 0.0f && element < cloth.nbTriangles)
        {
            const uint4 v = cloth.triVertIndices[element];
            arity = 3u;
            verts[0] = v.x; verts[1] = v.y; verts[2] = v.z;
            wts = pxgVec3(b.x, b.y, b.z);
            if (max(v.x, max(v.y, v.z)) >= cloth.nbVerts || !avbdIsFiniteV3(wts) ||
                abs(b.x + b.y + b.z - 1.0f) > 1.0e-4f)
                arity = 0u;
        }
        if (arity == 0u)
        {
            pxgAtomicAdd(totals + 3u, 1u);
            continue;
        }

        const uint rigidMaterialId = info.rigidMatInd_isInCollision & 0x7FFFFFFFu;
        const uint clothMatId = (arity == 3u) ? uint(cloth.materialIndices[element]) : 0u;
        if (rigidMaterialId >= rigidMaterialCount || (arity == 3u && clothMatId >= clothMaterialCount))
        {
            pxgAtomicAdd(totals + 3u, 1u);
            continue;
        }
        uint8_t* rMatPtr = rigidMaterials + uint64_t(rigidMaterialId) * 24ull;
        const float rFric = avbdSpvLdF32(rMatPtr, 0u);
        const uint fricMode = avbdSpvLdU8(rMatPtr, 18u);
        const float clothFric = (arity == 1u)
            ? cloth.dynamicFrictions[element]
            : avbdSpvLdF32(clothMaterials + uint64_t(clothMatId) * 32ull, 8u);
        const float friction = avbdVolCombineFriction(rFric, clothFric, fricMode);

        PxgVec3 anchor = table->state[verts[0]].start;
        for (uint k = 1u; k < arity; ++k)
            anchor = anchor + (table->state[verts[k]].start - table->state[verts[0]].start) * avbdSurfVec3Comp(wts, k);

        const AvbdGpuBodyCold body = iter.bodiesCold[rb];
        const bool isDyn = (rb != 0u) && (body.isDynamic != 0u);

        if (isDyn)
        {
            if (uint64_t(iter.softCouplingRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull ||
                uint64_t(table->coupleHeads) == 0ull)
            {
                pxgAtomicAdd(totals + 3u, 1u);
                continue;
            }
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            if (arity == 1u && gap > 0.0f && n.w > 0.0f)
            {
                const PxgVec3 localP = pxgQuatRotateInv(body.startPose.q, worldP - body.startPose.p);
                const PxgVec3 rigidTravel = (lp.p + pxgQuatRotate(lp.q, localP)) - worldP;
                const PxgVec3 relTravel = (table->state[element].hat - anchor) - rigidTravel;
                if (avbdSurfRedundantVertexSpv(table, element, worldN, worldP, relTravel))
                    continue;
            }
            const PxgVec3 localA = pxgQuatRotateInv(body.startPose.q, anchor - body.startPose.p);
            const PxgVec3 localN = pxgQuatRotateInv(body.startPose.q, worldN);
            const PxgVec3 rigidAnchorDisp = (lp.p + pxgQuatRotate(lp.q, localA)) - anchor;
            const PxgVec3 rW = anchor - body.startPose.p;
            const PxgVec3 rn = pxgQuatRotateInv(body.startPose.q, pxgCross(rW, worldN));
            const float rigidMob = body.invMass +
                rn.x * rn.x * body.invInertia.x +
                rn.y * rn.y * body.invInertia.y +
                rn.z * rn.z * body.invInertia.z;
            float femMob = 0.0f;
            float femComp = 0.0f;
            PxgVec3 femDisp = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                const AvbdSurfStateSpv st = table->state[verts[k]];
                const float wk = avbdSurfVec3Comp(wts, k);
                const float w2 = wk * wk;
                femMob += w2 * st.invMass;
                const float kEl = (uint64_t(table->vertStiff) != 0ull) ? table->vertStiff[verts[k]] : 0.0f;
                const float denom = invDt2 + st.invMass * kEl;
                if (st.invMass > 0.0f && denom > 1.0e-12f)
                    femComp += w2 * (st.invMass / denom);
                femDisp = femDisp + (st.hat - st.start) * wk;
            }
            const bool isClosing = (gap + pxgDot(femDisp - rigidAnchorDisp, worldN)) <= 0.0f;
            const float wTot = femMob + rigidMob;
            if (!(wTot > 1.0e-12f)) continue;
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
            cRow.normal = worldN;
            cRow.gap = gap;
            cRow.localNormal = localN;
            cRow.friction = friction;
            cRow.localAnchor = localA;
            cRow.rho = min(max(4.0f * kEff, AVBD_CONTACT_CONDITIONING * invDt2 / wTot), AVBD_CONTACT_PENALTY_MAX);
            cRow.startAnchor = anchor;
            cRow.body = rb;
            cRow.dual = pxgVec3Zero();
            cRow.flags = AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_DYNAMIC_RB |
                (isClosing ? AVBD_COUPLE_CLOSING : 0u);
            cRow.femPoint = anchor;
            cRow.actorSlot = slot;
            cRow.femStartPoint = anchor;
            cRow.arity = arity;
            for (uint k = 0u; k < 4u; ++k)
            {
                cRow.nodes[k] = (k < arity) ? verts[k] : 0u;
                cRow.weights[k] = (k < arity) ? avbdSurfVec3Comp(wts, k) : 0.0f;
                cRow.next[k] = PXG_MAX_U32;
            }
            cRow.rigidMobility = rigidMob;
            cRow.femMobility = femMob;
            cRow.srcRowIdx = i;
            cRow.rhoT = min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);

            iter.softCouplingRows[rIdx] = cRow;
            for (uint k = 0u; k < arity; ++k)
                iter.softCouplingRows[rIdx].next[k] = avbdSurfAtomicExchSpv(table->coupleHeads + verts[k], (rIdx << 2u) | k);
            pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
            if (uint64_t(table->dynamicCount) != 0ull)
                pxgAtomicAdd(table->dynamicCount, 1u);
            pxgAtomicAdd(totals + ((arity == 1u) ? 0u : 1u), 1u);
            continue;
        }

        // Static / kinematic rigid contact -> SurfaceRigidRow
        AvbdSurfRigidRowSpv row;
        row.body = rb;
        row.normal = worldN;
        row.endPoint = anchor - worldN * n.w;
        row.gap = gap;
        row.arity = arity;
        row.vertices[0] = verts[0]; row.vertices[1] = verts[1]; row.vertices[2] = verts[2];
        row.weights = wts;
        row.friction = friction;
        row.dual = pxgVec3Zero();
        row.rigidTravel = pxgVec3Zero();
        row.rho = 0.0f;
        row.restOffset = p.w;
        row.next[0] = PXG_MAX_U32; row.next[1] = PXG_MAX_U32; row.next[2] = PXG_MAX_U32;
        row.seedImpulseDt = pxgVec3Zero();
        row.seedInverseMobility = 0.0f;
        row.localAnchor = pxgVec3Zero();
        row.isDynamic = 0u;
        row.startAnchor = pxgVec3Zero();
        row.rigidMobility = 0.0f;
        row.localNormal = worldN;
        row.slot = slot;

        uint halfSpace = 1u;
        if (arity == 3u)
        {
            const float tol = 1.0e-3f * (1.0f + avbdSurfVec3AbsMax(anchor));
            for (uint k = 0u; k < 3u; ++k)
                if (pxgDot(worldN, table->state[verts[k]].start - anchor) < -tol)
                    halfSpace = 0u;
        }
        row.isHalfSpace = halfSpace;
        if (rb != 0u)
        {
            const AvbdGpuLivePose pose = iter.livePoses[rb];
            const PxgVec3 localA = pxgQuatRotateInv(body.startPose.q, anchor - body.startPose.p);
            const PxgVec3 localE = pxgQuatRotateInv(body.startPose.q, row.endPoint - body.startPose.p);
            row.rigidTravel = pose.p + pxgQuatRotate(pose.q, localA) - anchor;
            row.endPoint = pose.p + pxgQuatRotate(pose.q, localE);
            row.normal = pxgQuatRotate(pose.q, pxgQuatRotateInv(body.startPose.q, worldN));
        }
        if (!avbdSurfSeedRowSpv(table, row, i, dt))
            continue;
        rows[i] = row;
        pxgAtomicAdd(totals + ((arity == 1u) ? 0u : 1u), 1u);
    }

    // Rigid-cloth attachments -> softCouplingRows
    if (uint64_t(rawAttachments) != 0ull && uint64_t(activeAttachments) != 0ull && numAttachments > 0u &&
        uint64_t(iter.softCouplingRows) != 0ull && uint64_t(iter.softCouplingCounters) != 0ull)
    {
        for (uint a = tid; a < numAttachments; a += stride)
        {
            uint8_t* attPtr = rawAttachments + uint64_t(activeAttachments[a]) * 64ull;
            const PxgNodeIndex node = *((PxgNodeIndex*)(attPtr + 0u));
            const uint elemId = avbdSpvLdU32(attPtr, 8u);
            const PxgVec3 localPose0 = *((PxgVec3*)(attPtr + 32u));
            const float4 baryOrType1 = *((float4*)(attPtr + 48u));
            const uint slot = elemId >> 20u;
            const uint elemIdx = elemId & AVBD_SURF_MAX_TRI_ID;
            if (slot >= clothSlots) continue;
            const uint actIdx = slotToActive[slot];
            if (actIdx >= nbActiveCloths) continue;
            AvbdSurfTableSpv* table = tables + actIdx;
            if (uint64_t(table->coupleHeads) == 0ull) continue;
            const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, slot);

            uint rb = 0u;
            if (pxgNodeIndexIsArticulation(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
                {
                    pxgAtomicAdd(table->diagnostics + 3u, 1u);
                    continue;
                }
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[pxgNodeIndexId(node)].articulationRemapId;
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgAtomicAdd(table->diagnostics + 3u, 1u);
                    continue;
                }
                rb = base + pxgNodeIndexArticulationLinkId(node);
            }
            else if (!pxgNodeIndexIsStaticBody(node))
            {
                rb = solverIndices[pxgNodeIndexId(node)];
            }
            if (rb >= solverBodies)
            {
                pxgAtomicAdd(table->diagnostics + 3u, 1u);
                continue;
            }

            uint arity = 0u;
            uint verts[3] = { 0u, 0u, 0u };
            PxgVec3 wts = pxgVec3Zero();
            if (avbdSurfIsVertexType(baryOrType1))
            {
                if (elemIdx >= cloth.nbVerts)
                {
                    pxgAtomicAdd(table->diagnostics + 3u, 1u);
                    continue;
                }
                arity = 1u;
                verts[0] = elemIdx;
                wts = pxgVec3(1.0f, 0.0f, 0.0f);
            }
            else
            {
                if (elemIdx >= cloth.nbTriangles)
                {
                    pxgAtomicAdd(table->diagnostics + 3u, 1u);
                    continue;
                }
                const uint4 tri = cloth.triVertIndices[elemIdx];
                if (max(tri.x, max(tri.y, tri.z)) >= cloth.nbVerts)
                {
                    pxgAtomicAdd(table->diagnostics + 3u, 1u);
                    continue;
                }
                arity = 3u;
                verts[0] = tri.x; verts[1] = tri.y; verts[2] = tri.z;
                wts = pxgVec3(baryOrType1.x, baryOrType1.y, baryOrType1.z);
            }

            float femMob = 0.0f;
            PxgVec3 femStart = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                const float wk = avbdSurfVec3Comp(wts, k);
                femMob += wk * wk * table->state[verts[k]].invMass;
                femStart = femStart + table->state[verts[k]].start * wk;
            }

            bool isDyn = false;
            float rigidMob = 0.0f;
            PxgVec3 startAnchor = localPose0;
            if (rb != 0u)
            {
                const AvbdGpuBodyCold bc = iter.bodiesCold[rb];
                const AvbdGpuLivePose lp = iter.livePoses[rb];
                startAnchor = bc.startPose.p + pxgQuatRotate(bc.startPose.q, localPose0);
                if (bc.isDynamic != 0u)
                {
                    isDyn = true;
                    const PxgVec3 rArm = pxgQuatRotate(lp.q, localPose0);
                    const float maxInvI = max(bc.invInertia.x, max(bc.invInertia.y, bc.invInertia.z));
                    rigidMob = bc.invMass + pxgDot(rArm, rArm) * maxInvI;
                }
            }

            const float wTot = femMob + rigidMob;
            if (!(wTot > 1.0e-12f)) continue;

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
            cRow.rho = min(8.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
            cRow.startAnchor = startAnchor;
            cRow.body = rb;
            cRow.dual = pxgVec3Zero();
            cRow.flags = AVBD_COUPLE_ACTIVE | (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u);
            cRow.femPoint = femStart;
            cRow.actorSlot = slot;
            cRow.femStartPoint = femStart;
            cRow.arity = arity;
            for (uint k = 0u; k < 4u; ++k)
            {
                cRow.nodes[k] = (k < arity) ? verts[k] : 0u;
                cRow.weights[k] = (k < arity) ? avbdSurfVec3Comp(wts, k) : 0.0f;
                cRow.next[k] = PXG_MAX_U32;
            }
            cRow.rigidMobility = rigidMob;
            cRow.femMobility = femMob;
            cRow.srcRowIdx = a;
            cRow.rhoT = 0.0f;

            iter.softCouplingRows[rIdx] = cRow;
            for (uint k = 0u; k < arity; ++k)
                iter.softCouplingRows[rIdx].next[k] = avbdSurfAtomicExchSpv(table->coupleHeads + verts[k], (rIdx << 2u) | k);
            if (isDyn)
            {
                pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
                if (uint64_t(table->dynamicCount) != 0ull)
                    pxgAtomicAdd(table->dynamicCount, 1u);
            }
            else if (uint64_t(table->dynamicCount) != 0ull && rb != 0u)
            {
                pxgAtomicAdd(table->dynamicCount, 1u);
            }
            else if (uint64_t(table->femAttachCount) != 0ull)
            {
                pxgAtomicAdd(table->femAttachCount, 1u);
            }
        }
    }
}

bool avbdSurfDecodeClothAttSpv(
    uint8_t* cloths, uint numCloths, AvbdSurfTableSpv* clothTables, uint* clothSlotToActive, uint nbActiveCloths,
    uint elemId, float4 bary,
    out uint outSlot, out uint outAct, out uint outArity, out uint nodes[4], out float wts[4], out PxgVec3 outP, out float outW)
{
    outSlot = elemId >> 20u;
    outAct = 0u; outArity = 0u;
    outP = pxgVec3Zero(); outW = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    const uint eIdx = elemId & AVBD_SURF_MAX_TRI_ID;
    if (uint64_t(cloths) == 0ull || uint64_t(clothSlotToActive) == 0ull || uint64_t(clothTables) == 0ull || outSlot >= numCloths)
        return false;
    outAct = clothSlotToActive[outSlot];
    if (outAct >= nbActiveCloths) return false;
    const AvbdSurfClothViewSpv c = avbdSurfLdClothSpv(cloths, outSlot);
    if (avbdSurfIsVertexType(bary))
    {
        if (eIdx >= c.nbVerts) return false;
        outArity = 1u;
        nodes[0] = eIdx; wts[0] = 1.0f;
        const float4 p = c.positionInvMass[eIdx];
        outP = pxgVec3(p.x, p.y, p.z);
        outW = p.w;
        return true;
    }
    if (eIdx >= c.nbTriangles) return false;
    const uint4 tri = c.triVertIndices[eIdx];
    if (max(tri.x, max(tri.y, tri.z)) >= c.nbVerts) return false;
    outArity = 3u;
    nodes[0] = tri.x; nodes[1] = tri.y; nodes[2] = tri.z;
    wts[0] = bary.x; wts[1] = bary.y; wts[2] = bary.z;
    for (uint k = 0u; k < 3u; ++k)
    {
        const float4 p = c.positionInvMass[nodes[k]];
        outP = outP + pxgVec3(p.x, p.y, p.z) * wts[k];
        outW += wts[k] * wts[k] * p.w;
    }
    return true;
}

bool avbdSurfDecodeVolAttSpv(
    uint8_t* softBodies, AvbdGlobalVolumePoolSpv volPool,
    uint elemId, float4 bary,
    out uint outSlot, out uint outArity, out uint nodes[4], out float wts[4], out PxgVec3 outP, out float outW)
{
    outSlot = elemId >> 20u;
    outArity = 0u; outP = pxgVec3Zero(); outW = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    const uint eIdx = elemId & AVBD_VOL_MAX_TET_ID;
    if (uint64_t(softBodies) == 0ull || uint64_t(volPool.slotToActive) == 0ull || outSlot >= volPool.numSoftBodySlots)
        return false;
    const uint actIdx = volPool.slotToActive[outSlot];
    if (actIdx >= volPool.nbActiveActors) return false;
    const AvbdVolumeActorDescSpv act = volPool.actors[actIdx];
    if (avbdSurfIsVertexType(bary))
    {
        if (eIdx >= act.vertexCount) return false;
        const uint gv = act.vertexBase + eIdx;
        outArity = 1u;
        nodes[0] = gv; wts[0] = 1.0f;
        outP = volPool.posCurr[gv];
        outW = volPool.invMass[gv];
        return true;
    }
    if (eIdx >= act.tetCount) return false;
    uint8_t* sbPtr = softBodies + uint64_t(outSlot) * 432ull;
    uint4* simTetIndices = *((uint4**)(sbPtr + 80u));
    const uint4 tet = simTetIndices[eIdx];
    if (max(max(tet.x, tet.y), max(tet.z, tet.w)) >= act.vertexCount) return false;
    const uint rawNodes[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
    const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
    for (uint k = 0u; k < 4u; ++k)
    {
        if (abs(rawW[k]) > 1.0e-6f)
        {
            nodes[outArity] = rawNodes[k];
            wts[outArity] = rawW[k];
            outP = outP + volPool.posCurr[rawNodes[k]] * rawW[k];
            outW += rawW[k] * rawW[k] * volPool.invMass[rawNodes[k]];
            ++outArity;
        }
    }
    return outArity > 0u;
}

bool avbdSurfDecodeVolContactSpv(
    uint8_t* softBodies, AvbdGlobalVolumePoolSpv volPool, float invDt2,
    uint elemId, float4 bary,
    out uint outSlot, out uint outTet, out uint outArity, out uint nodes[4], out float wts[4],
    out PxgVec3 outPStart, out PxgVec3 outPCurr, out float outW, out float outComp)
{
    outSlot = elemId >> 20u;
    outTet = elemId & AVBD_VOL_MAX_TET_ID;
    outArity = 0u; outPStart = pxgVec3Zero(); outPCurr = pxgVec3Zero(); outW = 0.0f; outComp = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    if (uint64_t(softBodies) == 0ull || uint64_t(volPool.slotToActive) == 0ull ||
        outSlot >= volPool.numSoftBodySlots || outTet == AVBD_VOL_MAX_TET_ID)
        return false;
    const uint actIdx = volPool.slotToActive[outSlot];
    if (actIdx >= volPool.nbActiveActors) return false;
    const AvbdVolumeActorDescSpv act = volPool.actors[actIdx];
    if (outTet >= act.tetCount) return false;
    const AvbdNodalVolumeElementSpv e = volPool.elements[act.tetBase + outTet];
    const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
    if (!avbdIsFiniteF(rawW[0]) || !avbdIsFiniteF(rawW[1]) || !avbdIsFiniteF(rawW[2]) || !avbdIsFiniteF(rawW[3]))
        return false;
    float wSum = 0.0f;
    for (uint k = 0u; k < 4u; ++k)
    {
        if (abs(rawW[k]) > 1.0e-5f)
        {
            nodes[outArity] = e.nodes[k];
            wts[outArity] = rawW[k];
            wSum += rawW[k];
            ++outArity;
        }
    }
    if (outArity == 0u || abs(wSum) < 1.0e-4f) return false;
    const float invSum = 1.0f / wSum;
    for (uint k = 0u; k < outArity; ++k)
    {
        wts[k] *= invSum;
        const uint gv = nodes[k];
        const float im = volPool.invMass[gv];
        outPStart = outPStart + volPool.posStart[gv] * wts[k];
        outPCurr = outPCurr + volPool.posCurr[gv] * wts[k];
        outW += wts[k] * wts[k] * im;
        if (im > 0.0f)
        {
            const float kEl = (uint64_t(volPool.vertStiff) != 0ull) ? volPool.vertStiff[gv] : 0.0f;
            outComp += (wts[k] * wts[k]) / (kEl + invDt2 / im);
        }
    }
    return true;
}

void avbdSurfEmitFemAttRowSpv(
    AvbdIterativeSolveData iter, AvbdSurfTableSpv* clothTables, AvbdGlobalVolumePoolSpv volPool, float invDt2,
    bool vol0, bool vol1, uint slot0, uint actCloth0, uint ar0, uint n0[4], float w0[4], PxgVec3 p0, float invW0,
    uint slot1, uint actCloth1, uint ar1, uint n1[4], float w1[4], PxgVec3 p1, float invW1)
{
    const float wTot = invW0 + invW1;
    if (!(wTot > 1.0e-12f)) return;
    const uint fIdx = pxgAtomicAdd(&iter.softCouplingCounters->numFemAttachRows, 1u);
    if (fIdx >= iter.softFemAttachCapacity)
    {
        pxgAtomicOr(&iter.softCouplingCounters->overflow, 1u);
        if (uint64_t(iter.overflowReport) != 0ull)
            pxgAtomicOr(iter.overflowReport, 4u);
        return;
    }
    AvbdGpuFemAttachRow row;
    row.dual = pxgVec3Zero();
    row.rho = min(16.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
    row.p0 = p0; row.actor0 = slot0;
    row.p1 = p1; row.actor1 = slot1;
    row.normal = pxgVec3Zero(); row.gap = 0.0f;
    row.p0Start = pxgVec3Zero(); row.friction = 0.0f;
    row.p1Start = pxgVec3Zero(); row.rhoT = 0.0f;
    row.arity0 = ar0; row.arity1 = ar1;
    row.flags = AVBD_FEM_ATT_ACTIVE | (vol0 ? AVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? AVBD_FEM_ATT_VOL1 : 0u);
    row.invW = wTot;
    for (uint k = 0u; k < 4u; ++k)
    {
        row.nodes0[k] = n0[k]; row.weights0[k] = w0[k]; row.next0[k] = PXG_MAX_U32;
        row.nodes1[k] = n1[k]; row.weights1[k] = w1[k]; row.next1[k] = PXG_MAX_U32;
    }
    iter.softFemAttachRows[fIdx] = row;

    uint* heads0 = vol0 ? volPool.femAttachHeads : clothTables[actCloth0].femAttachHeads;
    uint* heads1 = vol1 ? volPool.femAttachHeads : clothTables[actCloth1].femAttachHeads;
    if (uint64_t(heads0) != 0ull)
    {
        for (uint k = 0u; k < ar0; ++k)
            iter.softFemAttachRows[fIdx].next0[k] = avbdSurfAtomicExchSpv(heads0 + n0[k], (fIdx << 3u) | k);
    }
    if (uint64_t(heads1) != 0ull)
    {
        for (uint k = 0u; k < ar1; ++k)
            iter.softFemAttachRows[fIdx].next1[k] = avbdSurfAtomicExchSpv(heads1 + n1[k], (fIdx << 3u) | 4u | k);
    }
    if (!vol0 && uint64_t(clothTables[actCloth0].femAttachCount) != 0ull)
        pxgAtomicAdd(clothTables[actCloth0].femAttachCount, 1u);
    if (!vol1 && uint64_t(clothTables[actCloth1].femAttachCount) != 0ull)
        pxgAtomicAdd(clothTables[actCloth1].femAttachCount, 1u);
}

void avbdSurfEmitFemContactRowSpv(
    AvbdIterativeSolveData iter, AvbdSurfTableSpv* clothTables, AvbdGlobalVolumePoolSpv volPool, float invDt2,
    bool vol0, bool vol1, uint slot0, uint actCloth0, uint ar0, uint n0[4], float w0[4],
    PxgVec3 p0Start, PxgVec3 p0Curr, float invW0, float comp0,
    uint slot1, uint actCloth1, uint ar1, uint n1[4], float w1[4],
    PxgVec3 p1Start, PxgVec3 p1Curr, float invW1, float comp1,
    PxgVec3 worldN, float gap, float friction, bool isSelf)
{
    const float wTot = invW0 + invW1;
    if (!(wTot > 1.0e-12f) || !avbdIsFiniteF(gap) || !avbdIsFiniteF(friction)) return;
    const float totalComp = comp0 + comp1;
    const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);
    const float rhoInertial = AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
    const float rhoInit = min(max(4.0f * kEff, rhoInertial), AVBD_CONTACT_PENALTY_MAX);
    if (!(rhoInit > 0.0f) || !avbdIsFiniteF(rhoInit)) return;

    const uint fIdx = pxgAtomicAdd(&iter.softCouplingCounters->numFemAttachRows, 1u);
    if (fIdx >= iter.softFemAttachCapacity)
    {
        pxgAtomicOr(&iter.softCouplingCounters->overflow, 1u);
        if (uint64_t(iter.overflowReport) != 0ull)
            pxgAtomicOr(iter.overflowReport, 4u);
        return;
    }
    AvbdGpuFemAttachRow row;
    row.dual = pxgVec3Zero();
    row.rho = rhoInit;
    row.p0 = p0Curr; row.actor0 = slot0;
    row.p1 = p1Curr; row.actor1 = slot1;
    row.normal = worldN; row.gap = gap;
    row.p0Start = p0Start; row.friction = max(0.0f, friction);
    row.p1Start = p1Start; row.rhoT = min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX);
    row.arity0 = ar0; row.arity1 = ar1;
    row.flags = AVBD_FEM_ATT_ACTIVE | AVBD_FEM_ATT_CONTACT |
        (vol0 ? AVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? AVBD_FEM_ATT_VOL1 : 0u) |
        (isSelf ? AVBD_FEM_ATT_SELF : 0u);
    row.invW = wTot;
    for (uint k = 0u; k < 4u; ++k)
    {
        row.nodes0[k] = n0[k]; row.weights0[k] = w0[k]; row.next0[k] = PXG_MAX_U32;
        row.nodes1[k] = n1[k]; row.weights1[k] = w1[k]; row.next1[k] = PXG_MAX_U32;
    }
    iter.softFemAttachRows[fIdx] = row;

    uint* heads0 = vol0 ? volPool.femAttachHeads : clothTables[actCloth0].femAttachHeads;
    uint* heads1 = vol1 ? volPool.femAttachHeads : clothTables[actCloth1].femAttachHeads;
    if (uint64_t(heads0) != 0ull)
    {
        for (uint k = 0u; k < ar0; ++k)
            iter.softFemAttachRows[fIdx].next0[k] = avbdSurfAtomicExchSpv(heads0 + n0[k], (fIdx << 3u) | k);
    }
    if (uint64_t(heads1) != 0ull)
    {
        for (uint k = 0u; k < ar1; ++k)
            iter.softFemAttachRows[fIdx].next1[k] = avbdSurfAtomicExchSpv(heads1 + n1[k], (fIdx << 3u) | 4u | k);
    }
    if (!vol0 && uint64_t(clothTables[actCloth0].femAttachCount) != 0ull)
        pxgAtomicAdd(clothTables[actCloth0].femAttachCount, 1u);
    if (!vol1 && uint64_t(clothTables[actCloth1].femAttachCount) != 0ull)
        pxgAtomicAdd(clothTables[actCloth1].femAttachCount, 1u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuCompileFemFemAttachLaunch(
    PxgSolverSharedDescAvbd* shared,
    uint8_t* cloths, uint numCloths,
    AvbdSurfTableSpv* clothTables, uint* clothSlotToActive, uint nbActiveCloths,
    uint8_t* softBodies, AvbdGlobalVolumePoolSpv* volPoolPtr,
    AvbdFemFemAttachmentSpv* ccAtt, uint* ccActive, uint nbCC,
    AvbdFemFemAttachmentSpv* vvAtt, uint* vvActive, uint nbVV,
    AvbdFemFemAttachmentSpv* cvAtt, uint* cvActive, uint nbCV,
    AvbdFemContactNpSpv* femNpPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdIterativeSolveData iter = shared->iterativeData;
    if (uint64_t(iter.softFemAttachRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull)
        return;
    AvbdGlobalVolumePoolSpv volPool;
    volPool.nbActiveActors = 0u;
    volPool.numSoftBodySlots = 0u;
    volPool.slotToActive = (uint*)0ull;
    volPool.femAttachHeads = (uint*)0ull;
    if (uint64_t(volPoolPtr) != 0ull)
        volPool = *volPoolPtr;

    const float dt = shared->dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    // 1) Cloth-Cloth attachments
    if (uint64_t(ccAtt) != 0ull && uint64_t(ccActive) != 0ull && nbCC > 0u)
    {
        for (uint i = tid; i < nbCC; i += stride)
        {
            const AvbdFemFemAttachmentSpv a = ccAtt[ccActive[i]];
            uint s0, ac0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ac1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeClothAttSpv(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths,
                    a.index0Lo, a.barycentricCoordinates0, s0, ac0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeClothAttSpv(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths,
                    a.index1, a.barycentricCoordinates1, s1, ac1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowSpv(iter, clothTables, volPool, invDt2,
                    false, false, s0, ac0, ar0, n0, w0, p0, invW0, s1, ac1, ar1, n1, w1, p1, invW1);
            }
        }
    }

    // 2) Volume-Volume attachments
    if (uint64_t(vvAtt) != 0ull && uint64_t(vvActive) != 0ull && nbVV > 0u)
    {
        for (uint i = tid; i < nbVV; i += stride)
        {
            const AvbdFemFemAttachmentSpv a = vvAtt[vvActive[i]];
            uint s0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeVolAttSpv(softBodies, volPool, a.index0Lo, a.barycentricCoordinates0, s0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeVolAttSpv(softBodies, volPool, a.index1, a.barycentricCoordinates1, s1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowSpv(iter, clothTables, volPool, invDt2,
                    true, true, s0, 0u, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
            }
        }
    }

    // 3) Cloth-Volume attachments
    if (uint64_t(cvAtt) != 0ull && uint64_t(cvActive) != 0ull && nbCV > 0u)
    {
        for (uint i = tid; i < nbCV; i += stride)
        {
            const AvbdFemFemAttachmentSpv a = cvAtt[cvActive[i]];
            uint s0, ac0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeClothAttSpv(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths,
                    a.index0Lo, a.barycentricCoordinates0, s0, ac0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeVolAttSpv(softBodies, volPool, a.index1, a.barycentricCoordinates1, s1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowSpv(iter, clothTables, volPool, invDt2,
                    false, true, s0, ac0, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
            }
        }
    }

    if (uint64_t(femNpPtr) == 0ull)
        return;
    const AvbdFemContactNpSpv femNp = *femNpPtr;

    // 4) Volume-Volume (and volume self-collision) unilateral contacts
    if (uint64_t(softBodies) != 0ull && volPool.nbActiveActors > 0u &&
        uint64_t(femNp.vvCount) != 0ull && uint64_t(femNp.vvInfo) != 0ull &&
        uint64_t(femNp.vvNormalPen) != 0ull && uint64_t(femNp.vvBary0) != 0ull && uint64_t(femNp.vvBary1) != 0ull)
    {
        const uint nbVVContacts = min(*femNp.vvCount, femNp.vvCapacity);
        for (uint i = tid; i < nbVVContacts; i += stride)
        {
            const AvbdFemFemContactInfoSpv info = femNp.vvInfo[i];
            uint s0, t0, ar0, n0[4]; float w0[4], invW0, comp0; PxgVec3 p0S, p0C;
            uint s1, t1, ar1, n1[4]; float w1[4], invW1, comp1; PxgVec3 p1S, p1C;
            if (!avbdSurfDecodeVolContactSpv(softBodies, volPool, invDt2, info.pairInd0Lo, femNp.vvBary0[i],
                    s0, t0, ar0, n0, w0, p0S, p0C, invW0, comp0) ||
                !avbdSurfDecodeVolContactSpv(softBodies, volPool, invDt2, info.pairInd1, femNp.vvBary1[i],
                    s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
                continue;
            const bool isSelf = (s0 == s1);
            if (isSelf)
            {
                if (t0 == t1) continue;
                bool sharedVert = false;
                for (uint a = 0u; a < ar0 && !sharedVert; ++a)
                    for (uint b = 0u; b < ar1; ++b)
                        if (n0[a] == n1[b]) { sharedVert = true; break; }
                if (sharedVert) continue;
            }
            const float4 np4 = femNp.vvNormalPen[i];
            PxgVec3 worldN = pxgVec3(np4.x, np4.y, np4.z);
            const float nLen = sqrt(pxgDot(worldN, worldN));
            if (!avbdIsFiniteV3(worldN) || !(nLen > 1.0e-6f)) continue;
            worldN = worldN * (1.0f / nLen);
            uint8_t* sb0 = softBodies + uint64_t(s0) * 432ull;
            uint8_t* sb1 = softBodies + uint64_t(s1) * 432ull;
            const float gap = np4.w - (avbdSpvLdF32(sb0, 420u) + avbdSpvLdF32(sb1, 420u));
            float fric = 0.0f;
            if (uint64_t(femNp.volMaterials) != 0ull && femNp.volMaterialCount > 0u)
            {
                uint16_t* mArr0 = *((uint16_t**)(sb0 + 296u));
                uint16_t* mArr1 = *((uint16_t**)(sb1 + 296u));
                const uint m0 = uint(mArr0[t0]);
                const uint m1 = uint(mArr1[t1]);
                if (m0 < femNp.volMaterialCount && m1 < femNp.volMaterialCount)
                {
                    const float f0 = avbdSpvLdF32(femNp.volMaterials + uint64_t(m0) * 32ull, 8u);
                    const float f1 = avbdSpvLdF32(femNp.volMaterials + uint64_t(m1) * 32ull, 8u);
                    fric = 0.5f * (f0 + f1);
                }
            }
            avbdSurfEmitFemContactRowSpv(iter, clothTables, volPool, invDt2,
                true, true, s0, 0u, ar0, n0, w0, p0S, p0C, invW0, comp0,
                s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, fric, isSelf);
        }
    }

    // 5) Cloth-Volume unilateral contacts (pairInd0 = cloth, pairInd1 = softbody)
    if (uint64_t(cloths) != 0ull && uint64_t(clothTables) != 0ull && uint64_t(clothSlotToActive) != 0ull && nbActiveCloths > 0u &&
        uint64_t(softBodies) != 0ull && volPool.nbActiveActors > 0u &&
        uint64_t(femNp.cvCount) != 0ull && uint64_t(femNp.cvInfo) != 0ull &&
        uint64_t(femNp.cvNormalPen) != 0ull && uint64_t(femNp.cvBary0) != 0ull && uint64_t(femNp.cvBary1) != 0ull)
    {
        const uint nbCVContacts = min(*femNp.cvCount, femNp.cvCapacity);
        for (uint i = tid; i < nbCVContacts; i += stride)
        {
            const AvbdFemFemContactInfoSpv info = femNp.cvInfo[i];
            const uint cElem = info.pairInd0Lo;
            const uint cSlot = cElem >> 20u;
            const uint cIdx = cElem & AVBD_SURF_MAX_TRI_ID;
            if (cSlot >= numCloths) continue;
            const uint cAct = clothSlotToActive[cSlot];
            if (cAct >= nbActiveCloths) continue;
            const AvbdSurfClothViewSpv cl = avbdSurfLdClothSpv(cloths, cSlot);
            AvbdSurfTableSpv* ct = clothTables + cAct;
            const float4 cBary = femNp.cvBary0[i];
            uint ar0 = 0u;
            uint n0[4] = { 0u, 0u, 0u, 0u };
            float w0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            PxgVec3 p0S = pxgVec3Zero(), p0C = pxgVec3Zero();
            float invW0 = 0.0f, comp0 = 0.0f, clothFric = 0.0f;
            if (cBary.w != 0.0f)
            {
                if (cIdx >= cl.nbVerts) continue;
                ar0 = 1u; n0[0] = cIdx; w0[0] = 1.0f;
                const float4 p = cl.positionInvMass[cIdx];
                p0S = ct->state[cIdx].start;
                p0C = pxgVec3(p.x, p.y, p.z);
                invW0 = p.w;
                if (p.w > 0.0f)
                {
                    const float kEl = (uint64_t(ct->vertStiff) != 0ull) ? ct->vertStiff[cIdx] : 0.0f;
                    comp0 = 1.0f / (kEl + invDt2 / p.w);
                }
                clothFric = (uint64_t(cl.dynamicFrictions) != 0ull) ? cl.dynamicFrictions[cIdx] : 0.0f;
            }
            else
            {
                if (cIdx >= cl.nbTriangles) continue;
                const uint4 tri = cl.triVertIndices[cIdx];
                if (max(tri.x, max(tri.y, tri.z)) >= cl.nbVerts) continue;
                const float rawC[3] = { cBary.x, cBary.y, cBary.z };
                const uint tIds[3] = { tri.x, tri.y, tri.z };
                float wSum = 0.0f;
                for (uint k = 0u; k < 3u; ++k)
                {
                    if (abs(rawC[k]) > 1.0e-5f)
                    {
                        n0[ar0] = tIds[k]; w0[ar0] = rawC[k]; wSum += rawC[k]; ++ar0;
                    }
                }
                if (ar0 == 0u || abs(wSum) < 1.0e-4f) continue;
                const float invSum = 1.0f / wSum;
                for (uint k = 0u; k < ar0; ++k)
                {
                    w0[k] *= invSum;
                    const uint v = n0[k];
                    const float4 p = cl.positionInvMass[v];
                    p0S = p0S + ct->state[v].start * w0[k];
                    p0C = p0C + pxgVec3(p.x, p.y, p.z) * w0[k];
                    invW0 += w0[k] * w0[k] * p.w;
                    if (p.w > 0.0f)
                    {
                        const float kEl = (uint64_t(ct->vertStiff) != 0ull) ? ct->vertStiff[v] : 0.0f;
                        comp0 += (w0[k] * w0[k]) / (kEl + invDt2 / p.w);
                    }
                }
                if (uint64_t(femNp.clothMaterials) != 0ull && femNp.clothMaterialCount > 0u && uint64_t(cl.materialIndices) != 0ull)
                {
                    const uint cm = uint(cl.materialIndices[cIdx]);
                    if (cm < femNp.clothMaterialCount)
                        clothFric = avbdSpvLdF32(femNp.clothMaterials + uint64_t(cm) * 32ull, 8u);
                }
            }

            uint s1, t1, ar1, n1[4]; float w1[4], invW1, comp1; PxgVec3 p1S, p1C;
            if (!avbdSurfDecodeVolContactSpv(softBodies, volPool, invDt2, info.pairInd1, femNp.cvBary1[i],
                    s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
                continue;
            const float4 np4 = femNp.cvNormalPen[i];
            PxgVec3 worldN = pxgVec3(-np4.x, -np4.y, -np4.z);
            const float nLen = sqrt(pxgDot(worldN, worldN));
            if (!avbdIsFiniteV3(worldN) || !(nLen > 1.0e-6f)) continue;
            worldN = worldN * (1.0f / nLen);
            uint8_t* sb1 = softBodies + uint64_t(s1) * 432ull;
            const float gap = np4.w - (cl.restDistance + avbdSpvLdF32(sb1, 420u));
            float volFric = 0.0f;
            if (uint64_t(femNp.volMaterials) != 0ull && femNp.volMaterialCount > 0u)
            {
                uint16_t* mArr1 = *((uint16_t**)(sb1 + 296u));
                const uint vm = uint(mArr1[t1]);
                if (vm < femNp.volMaterialCount)
                    volFric = avbdSpvLdF32(femNp.volMaterials + uint64_t(vm) * 32ull, 8u);
            }
            avbdSurfEmitFemContactRowSpv(iter, clothTables, volPool, invDt2,
                false, true, cSlot, cAct, ar0, n0, w0, p0S, p0C, invW0, comp0,
                s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, 0.5f * (clothFric + volFric), false);
        }
    }
}

void avbdSurfRunPrepareImplSpv(
    AvbdSurfTableSpv* sheet, AvbdSurfClothViewSpv cloth, PxgSolverSharedDescAvbd* sharedDesc,
    float dt, uint tid, uint stride)
{
    const bool hasDyn = (uint64_t(sheet->dynamicCount) != 0ull) && (*sheet->dynamicCount != 0u);
    const bool hasFem = (uint64_t(sheet->femAttachCount) != 0ull) && (*sheet->femAttachCount != 0u);
    if (sheet->count <= 4096u && !hasDyn && !hasFem)
    {
        const uint substeps = 4u;
        const uint itersPerSub = 4u;
        const float h = dt * 0.25f;
        for (uint s = 0u; s < substeps; ++s)
        {
            avbdSurfBeginSubstepStandaloneSpv(sheet, cloth, s, substeps, dt, h, tid, stride);
            avbdSurfBuildOgcSpv(sheet, cloth, h, tid, stride);
            if (pxgAtomicAdd(sheet->diagnostics + 3u, 0u) != 0u)
            {
                avbdSurfPublishSpv(sheet, cloth, h, tid, stride, dt);
                if (tid == 0u)
                {
                    pxgAtomicOr(sheet->failure, sheet->diagnostics[3]);
                    if (uint64_t(sheet->solvedStandalone) != 0ull) *sheet->solvedStandalone = 1u;
                    pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
                }
                return;
            }
            avbdSurfSeedSpv(sheet, cloth.positionInvMass, tid, stride);
            pxgStorageGroupBarrier();
            for (uint it = 0u; it < itersPerSub; ++it)
            {
                avbdSurfPrimalSpv(sheet, cloth.positionInvMass, h, tid, stride, it, itersPerSub, true, (AvbdGpuLivePose*)0ull);
                avbdSurfDualSpv(sheet, cloth.positionInvMass, tid, stride, 1.5f);
                pxgStorageGroupBarrier();
            }
            if (s + 1u < substeps)
                avbdSurfEndSubstepStandaloneSpv(sheet, cloth.positionInvMass, tid, stride);
        }
        if (tid == 0u)
        {
            if (pxgAtomicAdd(sheet->diagnostics + 3u, 0u) != 0u)
            {
                pxgAtomicOr(sheet->failure, sheet->diagnostics[3]);
                pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
            }
            if (uint64_t(sheet->solvedStandalone) != 0ull) *sheet->solvedStandalone = 1u;
        }
        avbdSurfPublishSpv(sheet, cloth, h, tid, stride, dt);
        return;
    }

    if (tid == 0u && uint64_t(sheet->solvedStandalone) != 0ull)
        *sheet->solvedStandalone = 0u;
    avbdSurfBuildOgcSpv(sheet, cloth, dt, tid, stride);
    if (pxgAtomicAdd(sheet->diagnostics + 3u, 0u) != 0u)
    {
        if (tid == 0u)
        {
            pxgAtomicOr(sheet->failure, sheet->diagnostics[3]);
            pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
        }
        return;
    }
    avbdSurfSeedSpv(sheet, cloth.positionInvMass, tid, stride);
    pxgStorageGroupBarrier();
}

void avbdSurfRunIterImplSpv(
    AvbdSurfTableSpv* sheet, AvbdSurfClothViewSpv cloth, PxgSolverSharedDescAvbd* sharedDesc,
    float dt, uint iterIdx, uint totalIters, uint tid, uint stride)
{
    if ((uint64_t(sheet->solvedStandalone) != 0ull && *sheet->solvedStandalone != 0u) || sheet->diagnostics[3] != 0u)
        return;
    avbdSurfPrimalSpv(sheet, cloth.positionInvMass, dt, tid, stride, iterIdx, totalIters, false, sharedDesc->iterativeData.livePoses);
    avbdSurfDualSpv(sheet, cloth.positionInvMass, tid, stride, 1.5f);
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepareBatchLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tables,
    uint* compactIndices,
    uint nbCompact,
    uint8_t* cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x;
    if (idx >= nbCompact) return;
    AvbdSurfTableSpv* sheet = tables + compactIndices[idx];
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet->slot);
    avbdSurfRunPrepareImplSpv(sheet, cloth, sharedDesc, sharedDesc->dt, gtid.x, 256u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterBatchLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tables,
    uint* compactIndices,
    uint nbCompact,
    uint8_t* cloths,
    uint iterIdx,
    uint totalIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x;
    if (idx >= nbCompact) return;
    AvbdSurfTableSpv* sheet = tables + compactIndices[idx];
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet->slot);
    avbdSurfRunIterImplSpv(sheet, cloth, sharedDesc, sharedDesc->dt, iterIdx, totalIters, gtid.x, 256u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepareCoopLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const uint tid = gtid.x;
    if (tid == 0u && uint64_t(table->solvedStandalone) != 0ull)
        *table->solvedStandalone = 0u;
    avbdSurfBuildOgcSpv(table, cloth, sharedDesc->dt, tid, 128u);
    if (pxgAtomicAdd(table->diagnostics + 3u, 0u) != 0u)
    {
        if (tid == 0u)
        {
            pxgAtomicOr(table->failure, table->diagnostics[3]);
            pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
        }
        return;
    }
    avbdSurfSeedSpv(table, cloth.positionInvMass, tid, 128u);
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterCoopLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint iterIdx,
    uint totalIters,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    avbdSurfRunIterImplSpv(table, cloth, sharedDesc, sharedDesc->dt, iterIdx, totalIters, gtid.x, 128u);
}

groupshared float4 gSurfRestrictASpv[32];
groupshared float gSurfRestrictBSpv[32];

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepBvhLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (phase == 0u)
    {
        if (tid == 0u)
        {
            if (uint64_t(table->solvedStandalone) != 0ull)
                *table->solvedStandalone = 0u;
            if (uint64_t(table->featureCount) != 0ull)
            {
                table->featureCount[2] = table->featureCount[0];
                *table->featureCount = 0u;
            }
            if (uint64_t(table->forceFeatCount) != 0ull) *table->forceFeatCount = 0u;
            if (uint64_t(table->pairCount) != 0ull) { table->pairCount[0] = 0u; table->pairCount[1] = 0u; }
            if (uint64_t(table->planeCount) != 0ull) *table->planeCount = 0u;
        }
    }
    else if (phase == 1u)
    {
        if (*table->nrRows != 0u)
        {
            const uint nr = min(*table->nrRows, table->capacity);
            for (uint i = tid; i < nr; i += stride)
                avbdSurfSeedRowSlipSpv(table, i);
        }
    }
    else if (phase == 2u)
    {
        if (*table->nrRows != 0u)
        {
            for (uint v = tid; v < table->count; v += stride)
                table->residual[v] = avbdSurfSlipSeedSpv(table, v);
        }
    }
    else if (phase == 3u)
    {
        if (*table->nrRows != 0u)
        {
            for (uint i = tid; i < table->levels[0].count; i += stride)
                avbdSurfRestrictSlipSpv(table, i);
        }
    }
    else if (phase == 4u)
    {
        const bool ogcOn = (table->disableSelfCollision == 0u) && (uint64_t(table->featureCount) != 0ull) && (table->featureCapacity > 0u);
        const uint prevTotalFeat = ogcOn ? table->featureCount[2] : 0u;
        for (uint v = tid; v < table->count; v += stride)
        {
            const float4 st4 = table->startInvMass[v];
            const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
            const PxgVec3 sd = (st4.w > 0.0f)
                ? avbdSurfPredictOnSupportSpv(table, cloth.positionInvMass, v)
                : start;
            table->seeds[v] = sd;
            if (ogcOn)
            {
                const uint prevSelf = table->selfCounts[v];
                const uint4 prevRange = table->planeRanges[v];
                const uint prevPlanes = max((prevRange.y > prevRange.x) ? (prevRange.y - prevRange.x) : 0u, prevSelf);
                table->selfHeads[v] = PXG_MAX_U32;
                table->selfCounts[v] = 0u;
                const float dxEl = table->snapshot[v].x;
                table->planeRanges[v].w = asuint(avbdSurfComputeVertRadius(
                    table->radius, dxEl, asfloat(prevRange.w), prevPlanes, prevTotalFeat, table->featureCapacity,
                    table->heads[v] != PXG_MAX_U32, st4.w));
            }
        }
    }
    else if (phase == 5u)
    {
        if (table->disableSelfCollision != 0u || uint64_t(table->boxes) == 0ull)
            return;
        for (uint l = tid; l < table->leaves; l += stride)
            avbdSurfBoundLeafSpv(table, l);
    }
    else if (phase == 6u)
    {
        if (table->disableSelfCollision != 0u || uint64_t(table->boxes) == 0ull)
            return;
        if (param <= 128u)
        {
            for (uint b = param; b > 0u; b >>= 1u)
            {
                if (gtid.x < b)
                {
                    const uint node = b + gtid.x;
                    table->boxes[node] = avbdSurfBoxMerge(table->boxes[2u * node], table->boxes[2u * node + 1u]);
                }
                pxgStorageGroupBarrier();
            }
        }
        else
        {
            for (uint j = tid; j < param; j += stride)
            {
                const uint node = param + j;
                table->boxes[node] = avbdSurfBoxMerge(table->boxes[2u * node], table->boxes[2u * node + 1u]);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepOgcLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if (table->disableSelfCollision != 0u || uint64_t(table->featureCount) == 0ull || table->featureCapacity == 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (phase == 0u)
    {
        for (uint f = tid; f < table->faces; f += stride)
            avbdSurfBoundFaceSpv(table, f, cloth.triVertIndices, dt);
    }
    else if (phase == 1u)
    {
        for (uint a = tid; a < table->faces; a += stride)
            avbdSurfCollectPairsSpv(table, a);
    }
    else
    {
        const uint pCount = table->pairCount[0];
        if (pCount <= table->pairCapacity)
        {
            for (uint j = tid; j < pCount; j += stride)
            {
                const uint2 pair = table->pairs[j];
                avbdSurfQueryPairSpv(table, cloth.triVertIndices, pair.x, pair.y, dt);
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfacePrepSeedLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);

    if (phase == 0u)
    {
        if (table->disableSelfCollision != 0u || uint64_t(table->featureCount) == 0ull || table->featureCapacity == 0u || table->diagnostics[3] != 0u)
            return;
        for (uint v = tid; v < table->count; v += stride)
            avbdSurfPackPlaneRangeSpv(table, v);
        if (tid == 0u)
        {
            const uint fcNow = *table->featureCount;
            const uint ffNow = *table->forceFeatCount;
            const uint pCount = table->pairCount[0];
            const uint plNow = *table->planeCount;
            avbdSurfAtomicMaxSpv(table->diagnostics + 4u, fcNow);
            if (fcNow != 0u)
                pxgAtomicAdd(table->diagnostics + 5u, 1u);
            if (uint64_t(table->failure) != 0ull &&
                (fcNow > (table->featureCapacity / 5u) * 3u ||
                 ffNow > (table->featureCapacity / 5u) * 3u ||
                 pCount > (table->pairCapacity / 5u) * 3u ||
                 plNow > ((6u * table->featureCapacity) / 5u) * 3u))
                pxgAtomicOr(table->failure + 2u, 1u << (table->slot & 31u));
        }
    }
    else
    {
        if (table->diagnostics[3] != 0u)
        {
            if (tid == 0u)
            {
                pxgAtomicOr(table->failure, table->diagnostics[3]);
                pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
            }
            return;
        }
        avbdSurfSeedSpv(table, cloth.positionInvMass, tid, stride);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterRecenterLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (phase == 5u)
    {
        const uint diagErr = table->diagnostics[3];
        if (diagErr != 0u)
        {
            if (tid == 0u)
            {
                pxgAtomicOr(table->failure, diagErr);
                pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
            }
            return;
        }
        avbdSurfSeedSpv(table, cloth.positionInvMass, tid, stride);
        return;
    }
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;

    if (phase == 0u)
    {
        avbdSurfRecenterEndPlanesSpv(table, tid, stride);
    }
    else if (phase == 1u)
    {
        for (uint v = tid; v < table->count; v += stride)
        {
            const float4 accepted = cloth.positionInvMass[v];
            if (accepted.w > 0.0f)
            {
                const float4 st = table->startInvMass[v];
                const PxgVec3 np = avbdSurfProjectOgcFastSpv<true, true>(table, cloth.positionInvMass, v, table->seeds[v],
                    pxgVec3(accepted.x, accepted.y, accepted.z));
                cloth.positionInvMass[v] = float4(np.x, np.y, np.z, accepted.w);
                table->snapshot4[v] = float4(np.x - st.x, np.y - st.y, np.z - st.z, table->hatPos[v].w);
            }
        }
    }
    else if (phase == 2u)
    {
        avbdSurfRecenterEndPlanesSpv(table, tid, stride);
    }
    else if (phase == 3u)
    {
        for (uint v = tid; v < table->count; v += stride)
        {
            const float4 xf = cloth.positionInvMass[v];
            const float4 st = table->startInvMass[v];
            const float guard = table->hatPos[v].w;
            if (xf.w != 0.0f)
            {
                const PxgVec3 r = table->residual[v];
                cloth.positionInvMass[v] = float4(r.x, r.y, r.z, xf.w);
                table->snapshot4[v] = float4(r.x - st.x, r.y - st.y, r.z - st.z, guard);
            }
            else
            {
                table->snapshot4[v] = float4(0.0f, 0.0f, 0.0f, guard);
            }
        }
    }
    else
    {
        const uint beg = table->colorEnds[param];
        const uint end = table->colorEnds[param + 1u];
        for (uint j = beg + tid; j < end; j += stride)
        {
            const uint id = table->order[j];
            const float4 pf = cloth.positionInvMass[id];
            const float4 st = table->startInvMass[id];
            table->snapshot4[id] = float4(pf.x - st.x, pf.y - st.y, pf.z - st.z, table->hatPos[id].w);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterNodeLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    AvbdGpuLivePose* livePoses = sharedDesc->iterativeData.livePoses;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint beg = table->colorEnds[colorIdx];
    const uint end = table->colorEnds[colorIdx + 1u];
    for (uint j = beg + tid; j < end; j += stride)
        avbdSurfSolveNodeImplSpv<false, false>(table, cloth.positionInvMass, table->order[j], dt, false, livePoses);
}

[shader("compute")]
#if defined(PXG_TARGET_METAL)
[numthreads(32, 1, 1)]
#else
[numthreads(64, 1, 1)]
#endif
void avbdGpuSurfaceIterNodeLeanLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
#if defined(PXG_TARGET_METAL)
    const uint tid = gid.x * 32u + gtid.x;
    const uint stride = max(32u, pxgGridDimX() * 32u);
#else
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
#endif
    const uint beg = table->colorEnds[colorIdx];
    const uint end = table->colorEnds[colorIdx + 1u];
    for (uint j = beg + tid; j < end; j += stride)
        avbdSurfSolveNodeImplSpv<false, true>(table, cloth.positionInvMass, table->order[j], dt, false, (AvbdGpuLivePose*)0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterResidualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    AvbdGpuLivePose* livePoses = sharedDesc->iterativeData.livePoses;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint v = tid; v < table->count; v += stride)
        avbdSurfSolveNodeImplSpv<true, false>(table, cloth.positionInvMass, v, dt, false, livePoses);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfaceIterResidualLeanLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
    for (uint v = tid; v < table->count; v += stride)
        avbdSurfSolveNodeImplSpv<true, true>(table, cloth.positionInvMass, v, dt, false, (AvbdGpuLivePose*)0);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfaceIterBasisLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
    const uint clampedLvl = min(lvlIdx, 4u);
    const uint levelCount = table->levels[clampedLvl].count;
    if (phase == 0u)
    {
        for (uint i = tid; i < levelCount; i += stride)
            avbdSurfRestrictBasisSpv(table, cloth.positionInvMass, dt, clampedLvl, i);
    }
    else
    {
        for (uint v = tid; v < table->count; v += stride)
            table->residual[v] = avbdSurfProlongBasisPosSpv(table, cloth.positionInvMass, clampedLvl, v);
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuSurfaceRestrictLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint mode,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if (mode == 0u)
    {
        if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
            return;
    }
    else if (*table->nrRows == 0u)
    {
        return;
    }
    AvbdSurfLevelSpv* level = &table->levels[min(lvlIdx, 4u)];
    const uint i = gid.x;
    if (i >= level->count)
        return;
    const uint lane = gtid.x;
    const float dt = sharedDesc->dt;
    const uint beg = level->offsets[i];
    const uint end = level->offsets[i + 1u];
    (void)cloths;
    float4 accG = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float accExtra = 0.0f;
    for (uint j = beg + lane; j < end; j += 32u)
    {
        const AvbdSurfBasisTermSpv term = level->terms[j];
        const float inv = table->state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            const float m = term.weight / inv;
            const PxgVec3 res = table->residual[term.vertex];
            if (mode == 0u)
            {
                const PxgVec3 force = res * term.weight;
                accG += float4(force.x, force.y, force.z, m);
                accExtra += table->snapshot[term.vertex].x * term.weight;
            }
            else if (mode == 1u)
            {
                const PxgVec3 force = res * term.weight;
                accG += float4(force.x, force.y, force.z, m);
            }
            else
            {
                const PxgVec3 force = res * m;
                accG += float4(force.x, force.y, force.z, m);
            }
        }
    }
    gSurfRestrictASpv[lane] = accG;
    gSurfRestrictBSpv[lane] = accExtra;
    [unroll]
    for (uint s = 16u; s > 0u; s >>= 1u)
    {
        pxgStorageGroupBarrier();
        if (lane < s)
        {
            gSurfRestrictASpv[lane] += gSurfRestrictASpv[lane + s];
            gSurfRestrictBSpv[lane] += gSurfRestrictBSpv[lane + s];
        }
    }
    if (lane == 0u)
    {
        accG = gSurfRestrictASpv[0];
        accExtra = gSurfRestrictBSpv[0];
        const float mass = accG.w;
        const PxgVec3 g = pxgVec3(accG.x, accG.y, accG.z);
        if (mode == 0u)
        {
            const float dampFactor = 1.0f + max(0.0f, table->elasticDamp / dt);
            const float diag = level->diagonal[i] * dampFactor + accExtra + mass / (dt * dt);
            level->delta[i] = (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero();
        }
        else if (mode == 1u)
        {
            const float diag = level->diagonal[i] + mass / (dt * dt);
            level->delta[i] = (diag > 0.0f) ? (g * (1.0f / diag)) : pxgVec3Zero();
        }
        else
        {
            level->delta[i] = (mass > 0.0f) ? (g * (1.0f / mass)) : pxgVec3Zero();
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterDualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint flags,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    AvbdSurfTableSpv* table = tablePtr;
    if ((uint64_t(table->solvedStandalone) != 0ull && *table->solvedStandalone != 0u) || table->diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table->slot);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    avbdSurfDualExSpv(table, cloth.positionInvMass, tid, stride, 1.5f, flags);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePublishAllLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tables,
    uint nbTables,
    uint8_t* cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint a = gid.y;
    if (a >= nbTables) return;
    AvbdSurfTableSpv* sheet = tables + a;
    if (uint64_t(sheet->solvedStandalone) != 0ull && *sheet->solvedStandalone != 0u)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && sheet->diagnostics[3] != 0u)
    {
        pxgAtomicOr(sheet->failure, sheet->diagnostics[3]);
        pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
    }
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet->slot);
    avbdSurfPublishSpv(sheet, cloth, sharedDesc->dt, tid, stride, 0.0f);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void writeSurfaceQueryDistance(
    uint8_t* cloths,
    uint* ids,
    uint* elements,
    float* travel,
    float* distances,
    uint n,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint i = gid.x * 64u + gtid.x;
    if (i < n)
    {
        const uint slot = ids[i];
        const float origOffset = avbdSpvLdF32(cloths + uint64_t(slot) * 400ull, 388u);
        distances[elements[slot]] = origOffset + travel[slot];
    }
}

#else // PXG_WGSL

// ===========================================================================
// WebGPU WGSL (arena-offset) implementation
// ===========================================================================

struct AvbdSurfLevelWgsl
{
    uint interpolation;
    uint terms;
    uint offsets;
    uint stiffness;
    uint diagonal;
    uint delta;
    uint centers;
    uint rotations;
    uint count;
};

AvbdSurfLevelWgsl avbdSurfLdLevelWgsl(uint base)
{
    AvbdSurfLevelWgsl l;
    l.interpolation = pxgArenaU(base + 0u);
    l.terms = pxgArenaU(base + 8u);
    l.offsets = pxgArenaU(base + 16u);
    l.stiffness = pxgArenaU(base + 24u);
    l.diagonal = pxgArenaU(base + 32u);
    l.delta = pxgArenaU(base + 40u);
    l.centers = pxgArenaU(base + 48u);
    l.rotations = pxgArenaU(base + 56u);
    l.count = pxgArenaU(base + 64u);
    return l;
}

struct AvbdSurfTableWgsl
{
    uint elements, offsets, refs, order, colorEnds, state, vertStiff;
    uint rows, nrRows, heads, diagnostics, failure;
    uint count, colors, slot, capacity;
    float radius, ogcSep, mu, lambda;
    uint faces, leaves, featureCapacity, epoch;
    uint selfHeads, featureCount, boxes, faceBoxes, features, seeds, snapshot;
    uint nodeColor, planeRanges, planes, planeRows, forceRefs, planeCount, planeShift;
    uint pairs, pairCount, pairCapacity;
    uint levelsBase; // base + 280u (5 levels, each 72B)
    uint numLevels, disableSelfCollision;
    uint residual, supportNormals, couplingRows, coupleHeads, femAttachRows, femAttachHeads;
    uint dynamicCount, femAttachCount, solvedStandalone;
    uint numRigidBodies, hasJoints;
    PxgVec3 gravity;
    float linearDamping, maxLinearVelocity, elasticDamp, bendDamp;
    uint attachRows, attachHeads, attachCount;
    uint triOffsets, triRefs, triNodes, triShape, triMat;
    uint hingeOffsets, hingeRefs, hingeNodes, hingeRest;
    uint startInvMass, hatPos, snapshot4, selfCounts;
    uint featNrmGap, featIdsA, featIdsB, forceFeats, forceFeatCount;
    uint featFlrA, featFlrB, featNext, particleFemLoads;
};

AvbdSurfTableWgsl avbdSurfLdTableWgsl(uint b)
{
    AvbdSurfTableWgsl t;
    t.elements = pxgArenaU(b + 0u);
    t.offsets = pxgArenaU(b + 8u);
    t.refs = pxgArenaU(b + 16u);
    t.order = pxgArenaU(b + 24u);
    t.colorEnds = pxgArenaU(b + 32u);
    t.state = pxgArenaU(b + 40u);
    t.vertStiff = pxgArenaU(b + 48u);
    t.rows = pxgArenaU(b + 56u);
    t.nrRows = pxgArenaU(b + 64u);
    t.heads = pxgArenaU(b + 72u);
    t.diagnostics = pxgArenaU(b + 80u);
    t.failure = pxgArenaU(b + 88u);
    t.count = pxgArenaU(b + 96u);
    t.colors = pxgArenaU(b + 100u);
    t.slot = pxgArenaU(b + 104u);
    t.capacity = pxgArenaU(b + 108u);
    t.radius = pxgArenaF(b + 112u);
    t.ogcSep = pxgArenaF(b + 116u);
    t.mu = pxgArenaF(b + 120u);
    t.lambda = pxgArenaF(b + 124u);
    t.faces = pxgArenaU(b + 128u);
    t.leaves = pxgArenaU(b + 132u);
    t.featureCapacity = pxgArenaU(b + 136u);
    t.epoch = pxgArenaU(b + 140u);
    t.selfHeads = pxgArenaU(b + 144u);
    t.featureCount = pxgArenaU(b + 152u);
    t.boxes = pxgArenaU(b + 160u);
    t.faceBoxes = pxgArenaU(b + 168u);
    t.features = pxgArenaU(b + 176u);
    t.seeds = pxgArenaU(b + 184u);
    t.snapshot = pxgArenaU(b + 192u);
    t.nodeColor = pxgArenaU(b + 200u);
    t.planeRanges = pxgArenaU(b + 208u);
    t.planes = pxgArenaU(b + 216u);
    t.planeRows = pxgArenaU(b + 224u);
    t.forceRefs = pxgArenaU(b + 232u);
    t.planeCount = pxgArenaU(b + 240u);
    t.planeShift = pxgArenaU(b + 248u);
    t.pairs = pxgArenaU(b + 256u);
    t.pairCount = pxgArenaU(b + 264u);
    t.pairCapacity = pxgArenaU(b + 272u);
    t.levelsBase = b + 280u;
    t.numLevels = pxgArenaU(b + 640u);
    t.disableSelfCollision = pxgArenaU(b + 644u);
    t.residual = pxgArenaU(b + 648u);
    t.supportNormals = pxgArenaU(b + 656u);
    t.couplingRows = pxgArenaU(b + 664u);
    t.coupleHeads = pxgArenaU(b + 672u);
    t.femAttachRows = pxgArenaU(b + 680u);
    t.femAttachHeads = pxgArenaU(b + 688u);
    t.dynamicCount = pxgArenaU(b + 696u);
    t.femAttachCount = pxgArenaU(b + 704u);
    t.solvedStandalone = pxgArenaU(b + 712u);
    t.numRigidBodies = pxgArenaU(b + 720u);
    t.hasJoints = pxgArenaU(b + 724u);
    t.gravity = pxgArenaLdVec3(b + 728u);
    t.linearDamping = pxgArenaF(b + 740u);
    t.maxLinearVelocity = pxgArenaF(b + 744u);
    t.elasticDamp = pxgArenaF(b + 748u);
    t.bendDamp = pxgArenaF(b + 752u);
    t.attachRows = pxgArenaU(b + 760u);
    t.attachHeads = pxgArenaU(b + 768u);
    t.attachCount = pxgArenaU(b + 776u);
    t.triOffsets = pxgArenaU(b + 784u);
    t.triRefs = pxgArenaU(b + 792u);
    t.triNodes = pxgArenaU(b + 800u);
    t.triShape = pxgArenaU(b + 808u);
    t.triMat = pxgArenaU(b + 816u);
    t.hingeOffsets = pxgArenaU(b + 824u);
    t.hingeRefs = pxgArenaU(b + 832u);
    t.hingeNodes = pxgArenaU(b + 840u);
    t.hingeRest = pxgArenaU(b + 848u);
    t.startInvMass = pxgArenaU(b + 856u);
    t.hatPos = pxgArenaU(b + 864u);
    t.snapshot4 = pxgArenaU(b + 872u);
    t.selfCounts = pxgArenaU(b + 880u);
    t.featNrmGap = pxgArenaU(b + 888u);
    t.featIdsA = pxgArenaU(b + 896u);
    t.featIdsB = pxgArenaU(b + 904u);
    t.forceFeats = pxgArenaU(b + 912u);
    t.forceFeatCount = pxgArenaU(b + 920u);
    t.featFlrA = pxgArenaU(b + 928u);
    t.featFlrB = pxgArenaU(b + 936u);
    t.featNext = pxgArenaU(b + 944u);
    t.particleFemLoads = pxgArenaU(b + 952u);
    return t;
}

struct AvbdSurfClothWgsl
{
    uint velocityInvMass;
    uint positionInvMass;
    uint prevPosInContactOffset;
    uint dynamicFrictions;
    uint materialIndices;
    uint triVertIndices;
    uint accumDeltaPos;
    float settlingThreshold;
    float settlingDamping;
    uint nbVerts;
    uint nbTriangles;
    float restDistance;
    float origContactOffset;
};

AvbdSurfClothWgsl avbdSurfLdClothWgsl(uint cloths, uint slot)
{
    const uint b = cloths + slot * 400u;
    AvbdSurfClothWgsl c;
    c.velocityInvMass = pxgArenaU(b + 8u);
    c.positionInvMass = pxgArenaU(b + 16u);
    c.prevPosInContactOffset = pxgArenaU(b + 32u);
    c.dynamicFrictions = pxgArenaU(b + 48u);
    c.materialIndices = pxgArenaU(b + 56u);
    c.triVertIndices = pxgArenaU(b + 72u);
    c.accumDeltaPos = pxgArenaU(b + 256u);
    c.settlingThreshold = pxgArenaF(b + 300u);
    c.settlingDamping = pxgArenaF(b + 308u);
    c.nbVerts = pxgArenaU(b + 316u);
    c.nbTriangles = pxgArenaU(b + 320u);
    c.restDistance = pxgArenaF(b + 384u);
    c.origContactOffset = pxgArenaF(b + 388u);
    return c;
}

AvbdSurfBox avbdSurfLdBoxWgsl(uint addr)
{
    AvbdSurfBox b;
    b.lo = pxgArenaLdVec3(addr + 0u);
    b.hi = pxgArenaLdVec3(addr + 12u);
    return b;
}

void avbdSurfStBoxWgsl(uint addr, AvbdSurfBox b)
{
    pxgArenaStVec3(addr + 0u, b.lo);
    pxgArenaStVec3(addr + 12u, b.hi);
}

[noinline]
void avbdSurfElasticSeedWgsl(AvbdSurfTableWgsl t, uint posArr, uint i)
{
    PxgVec3 elastic = pxgVec3Zero();
    AvbdSurfSym3 unused = avbdSurfSym3Zero();
    const uint beg = pxgArenaU(t.triOffsets + i * 4u);
    const uint end = pxgArenaU(t.triOffsets + (i + 1u) * 4u);
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = pxgArenaU(t.triRefs + j * 4u);
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = pxgArenaLdUint4(t.triNodes + triId * 16u);
        const float4 sh = pxgArenaLdFloat4(t.triShape + triId * 16u);
        const float4 tm = pxgArenaLdFloat4(t.triMat + triId * 16u);
        const PxgVec3 p0 = pxgArenaLdVec3(posArr + tn.x * 16u);
        const PxgVec3 p1 = pxgArenaLdVec3(posArr + tn.y * 16u);
        const PxgVec3 p2 = pxgArenaLdVec3(posArr + tn.z * 16u);
        const float skX = (k == 0u) ? (-(sh.x + sh.z)) : ((k == 1u) ? sh.x : sh.z);
        const float skY = (k == 0u) ? (-(sh.y + sh.w)) : ((k == 1u) ? sh.y : sh.w);
        if (!avbdSurfMembraneCompactSym3(false, sh, tm.x, tm.y, p0, p1, p2, skX, skY, elastic, unused))
            pxgArenaSetU(t.diagnostics + 12u, pxgArenaU(t.diagnostics + 12u) | 0x80u);
    }
    pxgArenaStVec3(t.residual + i * 12u, elastic);
    const float kEl = (t.vertStiff != 0u) ? pxgArenaF(t.vertStiff + i * 4u) : 0.0f;
    const float dxEl = (kEl > 1.0e-12f) ? (sqrt(pxgDot(elastic, elastic)) / kEl) : 0.0f;
    pxgArenaStVec3(t.snapshot + i * 12u, pxgVec3(dxEl, 0.0f, 0.0f));
}

PxgVec3 avbdSurfDeltaWgsl(AvbdSurfTableWgsl t, uint rBase, uint posArr)
{
    PxgVec3 d = pxgArenaLdVec3(rBase + 76u) * -1.0f;
    const uint arity = pxgArenaU(rBase + 60u);
    const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = pxgArenaU(rBase + 48u + k * 4u);
        const PxgVec3 p = pxgArenaLdVec3(posArr + v * 16u);
        const PxgVec3 s = pxgArenaLdVec3(t.startInvMass + v * 16u);
        d = d + (p - s) * avbdSurfVec3Comp(wts, k);
    }
    return d;
}

PxgVec3 avbdSurfDeltaSnapWgsl(AvbdSurfTableWgsl t, uint rBase)
{
    PxgVec3 d = pxgArenaLdVec3(rBase + 76u) * -1.0f;
    const uint arity = pxgArenaU(rBase + 60u);
    const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = pxgArenaU(rBase + 48u + k * 4u);
        d = d + pxgArenaLdVec3(t.snapshot4 + v * 16u) * avbdSurfVec3Comp(wts, k);
    }
    return d;
}

bool avbdSurfRedundantVertexWgsl(AvbdSurfTableWgsl t, uint v, PxgVec3 n, PxgVec3 rigidPoint, PxgVec3 relTravel)
{
    const uint triBeg = pxgArenaU(t.triOffsets + v * 4u);
    const uint triEnd = pxgArenaU(t.triOffsets + (v + 1u) * 4u);
    const uint hingeBeg = pxgArenaU(t.hingeOffsets + v * 4u);
    const uint hingeEnd = pxgArenaU(t.hingeOffsets + (v + 1u) * 4u);
    if ((triEnd - triBeg) + (hingeEnd - hingeBeg) > 64u)
        return false;
    const PxgVec3 x = pxgArenaLdVec3(t.state + v * 40u);
    uint faces = 0u;
    PxgVec3 axis = pxgVec3Zero();
    for (uint j = triBeg; j < triEnd; ++j)
    {
        const uint ref = pxgArenaU(t.triRefs + j * 4u);
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = pxgArenaLdUint4(t.triNodes + triId * 16u);
        const uint n1 = (k == 0u) ? tn.y : ((k == 1u) ? tn.z : tn.x);
        const uint n2 = (k == 0u) ? tn.z : ((k == 1u) ? tn.x : tn.y);
        const PxgVec3 a = pxgArenaLdVec3(t.state + n1 * 40u) - x;
        const PxgVec3 b = pxgArenaLdVec3(t.state + n2 * 40u) - x;
        const PxgVec3 normal = pxgCross(a, b);
        const float area2 = pxgDot(normal, normal);
        if (!(area2 > 1.0e-8f * pxgDot(a, a) * pxgDot(b, b)))
            return false;
        if (faces == 0u)
        {
            axis = normal * rsqrt(area2);
            const float side = pxgDot(axis, x - rigidPoint);
            if (abs(pxgDot(axis, n)) >= 0.9999f || side * (side + pxgDot(axis, relTravel)) <= 0.0f)
                return false;
        }
        else if (pxgDot(axis, normal) < 0.99999f * sqrt(area2))
        {
            return false;
        }
        ++faces;
    }
    uint sharedEdges = 0u;
    for (uint j = hingeBeg; j < hingeEnd; ++j)
    {
        if ((pxgArenaU(t.hingeRefs + j * 4u) & 3u) >= 2u)
            ++sharedEdges;
    }
    return (faces >= 3u) && (faces == sharedEdges);
}

[noinline]
PxgVec3 avbdSurfAdmissibleRigidWgsl(bool useHat, AvbdSurfTableWgsl t, uint posArr, uint id, PxgVec3 pIn)
{
    PxgVec3 p = pIn;
    for (uint ref = pxgArenaU(t.heads + id * 4u); ref != PXG_MAX_U32;)
    {
        const uint rBase = t.rows + (ref / 3u) * 176u;
        const uint slot = ref % 3u;
        if (pxgArenaU(rBase + 136u) == 0u)
        {
            const uint arity = pxgArenaU(rBase + 60u);
            const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
            const PxgVec3 endPt = pxgArenaLdVec3(rBase + 16u);
            const float restOff = pxgArenaF(rBase + 92u);
            if (arity == 1u || pxgArenaU(rBase + 168u) != 0u)
            {
                const float gap = pxgDot(n, p - endPt) - restOff;
                if (gap < 0.0f)
                    p = p - n * gap;
            }
            else if (arity == 3u)
            {
                const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
                const float wk = avbdSurfVec3Comp(wts, slot);
                if (wk > 0.0f)
                {
                    PxgVec3 cp = pxgVec3Zero();
                    float w2 = 0.0f;
                    for (uint j = 0u; j < 3u; ++j)
                    {
                        const float wj = avbdSurfVec3Comp(wts, j);
                        w2 += wj * wj;
                        PxgVec3 xj;
                        if (j == slot)
                            xj = p;
                        else
                        {
                            const uint vj = pxgArenaU(rBase + 48u + j * 4u);
                            if (useHat)
                                xj = pxgArenaLdVec3(t.hatPos + vj * 16u);
                            else
                                xj = pxgArenaLdVec3(posArr + vj * 16u);
                        }
                        cp = cp + xj * wj;
                    }
                    const float gap = pxgDot(n, cp - endPt) - restOff;
                    if (gap < 0.0f && w2 > 0.0f)
                        p = p - n * (gap * (wk / w2));
                }
            }
        }
        ref = pxgArenaU(rBase + 96u + slot * 4u);
    }
    return p;
}

[noinline]
void avbdSurfRestrictElasticWgsl(AvbdSurfTableWgsl t, float dt, uint i)
{
    const uint topLvl = (t.numLevels > 0u) ? min(t.numLevels - 1u, 4u) : 0u;
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + topLvl * 72u);
    PxgVec3 g = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = pxgArenaU(level.offsets + i * 4u);
    const uint end = pxgArenaU(level.offsets + (i + 1u) * 4u);
    for (uint j = beg; j < end; ++j)
    {
        const uint v = pxgArenaU(level.terms + j * 8u);
        const float wt = pxgArenaF(level.terms + j * 8u + 4u);
        const float inv = pxgArenaF(t.state + v * 40u + 36u);
        if (inv > 0.0f)
        {
            g = g + pxgArenaLdVec3(t.residual + v * 12u) * wt;
            mass += wt / inv;
        }
    }
    const float diag = pxgArenaF(level.diagonal + i * 4u) + mass / (dt * dt);
    pxgArenaStVec3(level.delta + i * 12u, (diag > 0.0f) ? (g * (1.0f / diag)) : pxgVec3Zero());
}

[noinline]
void avbdSurfSeedRowSlipWgsl(AvbdSurfTableWgsl t, uint rowIdx)
{
    const uint rBase = t.rows + rowIdx * 176u;
    const uint arity = pxgArenaU(rBase + 60u);
    if (arity == 0u || pxgArenaU(rBase + 172u) != t.slot)
        return;
    float w = pxgArenaF(rBase + 152u);
    PxgVec3 trial = pxgArenaLdVec3(rBase + 76u) * -1.0f;
    PxgVec3 elastic = pxgVec3Zero();
    const uint topLvl = (t.numLevels > 0u) ? min(t.numLevels - 1u, 4u) : 0u;
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + topLvl * 72u);
    const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = pxgArenaU(rBase + 48u + k * 4u);
        const uint stAddr = t.state + v * 40u;
        const float wk = avbdSurfVec3Comp(wts, k);
        w += wk * wk * pxgArenaF(stAddr + 36u);
        trial = trial + (pxgArenaLdVec3(stAddr + 12u) - pxgArenaLdVec3(stAddr + 0u)) * wk;
        const uint bAddr = level.interpolation + v * 32u;
        PxgVec3 el = pxgVec3Zero();
        for (uint c = 0u; c < 4u; ++c)
            el = el + pxgArenaLdVec3(level.delta + pxgArenaU(bAddr + c * 4u) * 12u) * pxgArenaF(bAddr + 16u + c * 4u);
        elastic = elastic + el * wk;
    }
    if (!(w > 0.0f))
        return;
    const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
    const PxgVec3 nStart = (pxgArenaU(rBase + 28u) != 0u) ? pxgArenaLdVec3(rBase + 156u) : n;
    const float motion = pxgDot(trial, n);
    const float gap = pxgArenaF(rBase + 12u) + motion;
    const float load = pxgDot(elastic, nStart) - gap;
    if (load > 0.0f)
    {
        const PxgVec3 slip = trial - n * motion;
        const float len = sqrt(pxgDot(slip, slip));
        if (len > 0.0f)
        {
            const float fric = pxgArenaF(rBase + 44u);
            pxgArenaStVec3(rBase + 108u, slip * (-min(1.0f, fric * load / len) / w));
            pxgArenaSetF(rBase + 120u, 1.0f / w);
        }
    }
}

[noinline]
PxgVec3 avbdSurfSlipSeedWgsl(AvbdSurfTableWgsl t, uint i)
{
    const float invM = pxgArenaF(t.state + i * 40u + 36u);
    PxgVec3 slide = pxgVec3Zero();
    float leverage = 0.0f;
    for (uint ref = pxgArenaU(t.heads + i * 4u); ref != PXG_MAX_U32;)
    {
        const uint rBase = t.rows + (ref / 3u) * 176u;
        const uint k = ref % 3u;
        const float wt = avbdSurfVec3Comp(pxgArenaLdVec3(rBase + 32u), k);
        slide = slide + pxgArenaLdVec3(rBase + 108u) * (invM * wt);
        leverage += wt * invM * pxgArenaF(rBase + 120u);
        ref = pxgArenaU(rBase + 96u + k * 4u);
    }
    return slide * (1.0f / max(1.0f, leverage));
}

[noinline]
void avbdSurfRestrictSlipWgsl(AvbdSurfTableWgsl t, uint i)
{
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + 0u);
    PxgVec3 sum = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = pxgArenaU(level.offsets + i * 4u);
    const uint end = pxgArenaU(level.offsets + (i + 1u) * 4u);
    for (uint j = beg; j < end; ++j)
    {
        const uint v = pxgArenaU(level.terms + j * 8u);
        const float wt = pxgArenaF(level.terms + j * 8u + 4u);
        const float inv = pxgArenaF(t.state + v * 40u + 36u);
        if (inv > 0.0f)
        {
            const float m = wt / inv;
            sum = sum + pxgArenaLdVec3(t.residual + v * 12u) * m;
            mass += m;
        }
    }
    pxgArenaStVec3(level.delta + i * 12u, (mass > 0.0f) ? (sum * (1.0f / mass)) : pxgVec3Zero());
}

[noinline]
PxgVec3 avbdSurfPredictOnSupportWgsl(AvbdSurfTableWgsl t, uint posArr, uint i)
{
    const uint stAddr = t.state + i * 40u;
    const PxgVec3 hat = pxgArenaLdVec3(stAddr + 12u);
    if (pxgArenaU(t.nrRows) == 0u)
        return hat;
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + 0u);
    const uint bAddr = level.interpolation + i * 32u;
    PxgVec3 slip = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
        slip = slip + pxgArenaLdVec3(level.delta + pxgArenaU(bAddr + k * 4u) * 12u) * pxgArenaF(bAddr + 16u + k * 4u);
    PxgVec3 seed = avbdSurfAdmissibleRigidWgsl(true, t, posArr, i, hat + slip);
    const float invM = pxgArenaF(stAddr + 36u);
    const PxgVec3 start = pxgArenaLdVec3(stAddr + 0u);
    if (invM > 0.0f)
    {
        for (uint ref = pxgArenaU(t.heads + i * 4u); ref != PXG_MAX_U32;)
        {
            const uint rBase = t.rows + (ref / 3u) * 176u;
            if (pxgArenaU(rBase + 136u) != 0u)
            {
                const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
                const float pen = pxgArenaF(rBase + 12u) + pxgDot(n, (seed - start) - pxgArenaLdVec3(rBase + 76u));
                if (pen < 0.0f)
                {
                    const float share = invM / (invM + pxgArenaF(rBase + 152u));
                    seed = seed - n * (pen * share);
                }
            }
            ref = pxgArenaU(rBase + 96u + (ref % 3u) * 4u);
        }
        if (t.coupleHeads != 0u && t.couplingRows != 0u)
        {
            for (uint ref = pxgArenaU(t.coupleHeads + i * 4u); ref != PXG_MAX_U32;)
            {
                const uint rBase = t.couplingRows + (ref >> 2u) * 176u;
                const uint flags = pxgArenaU(rBase + 76u);
                if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT))
                {
                    const PxgVec3 n = pxgArenaLdVec3(rBase + 0u);
                    const float pen = pxgArenaF(rBase + 12u) + pxgDot(n, seed - start);
                    if (pen < 0.0f)
                    {
                        const float share = invM / (invM + pxgArenaF(rBase + 160u));
                        seed = seed - n * (pen * share);
                    }
                }
                ref = pxgArenaU(rBase + 144u + (ref & 3u) * 4u);
            }
        }
    }
    return seed;
}

AvbdSurfSweepSide avbdSurfLdSideWgsl(AvbdSurfTableWgsl t, uint3 ids, PxgVec3 origin)
{
    AvbdSurfSweepSide s;
    s.x.a = pxgArenaLdVec3(t.startInvMass + ids.x * 16u) - origin;
    s.x.b = pxgArenaLdVec3(t.startInvMass + ids.y * 16u) - origin;
    s.x.c = pxgArenaLdVec3(t.startInvMass + ids.z * 16u) - origin;
    s.y.a = pxgArenaLdVec3(t.seeds + ids.x * 12u) - origin;
    s.y.b = pxgArenaLdVec3(t.seeds + ids.y * 12u) - origin;
    s.y.c = pxgArenaLdVec3(t.seeds + ids.z * 12u) - origin;
    return s;
}

float avbdSurfVertRadWgsl(AvbdSurfTableWgsl t, uint v)
{
    if (t.disableSelfCollision != 0u || t.planeRanges == 0u)
        return t.radius;
    const float rv = asfloat(pxgArenaU(t.planeRanges + v * 16u + 12u));
    return (rv >= 0.20f * t.radius && rv <= 3.0f * t.radius) ? rv : t.radius;
}

void avbdSurfCertifyFastWgsl(AvbdSurfTableWgsl t, uint4 ia, uint4 ib, float dt)
{
    const PxgVec3 origin = pxgArenaLdVec3(t.startInvMass + ia.x * 16u);
    const bool material = (ia.w == 3u);
    const float eps = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(origin));
    const float sep = t.ogcSep;
    const float3 ra = float3(avbdSurfVertRadWgsl(t, ia.x), avbdSurfVertRadWgsl(t, ia.y), avbdSurfVertRadWgsl(t, ia.z));
    const float3 rb = float3(avbdSurfVertRadWgsl(t, ib.x), avbdSurfVertRadWgsl(t, ib.y), avbdSurfVertRadWgsl(t, ib.z));
    const float rA = max(ra.x, max(ra.y, ra.z));
    const float rB = max(rb.x, max(rb.y, rb.z));
    const float budget = (material ? (rA + rB + sep) : (rA + rB)) + 4.0f * eps;
    const AvbdSurfSweepSide p = avbdSurfLdSideWgsl(t, ia.xyz, origin);
    const AvbdSurfSweepSide q = avbdSurfLdSideWgsl(t, ib.xyz, origin);
    const PxgVec3 an = material ? pxgCross(p.x.b - p.x.a, p.x.c - p.x.b) : pxgVec3Zero();
    const PxgVec3 bn = (ib.w == 3u) ? pxgCross(q.x.b - q.x.a, q.x.c - q.x.b) : pxgVec3Zero();

    AvbdSurfPairAxis best;
    best.n = pxgVec3Zero();
    best.startA = 0.0f; best.startB = 0.0f; best.endA = 0.0f; best.endB = 0.0f;
    best.room = -PXG_MAX_F32;
    best.gap = 0.0f;

    if (avbdSurfAxisFast(avbdSurfCenter3(p.x, ia.w) - avbdSurfCenter3(q.x, ib.w), p, q, budget, best))
        return;
    if (material && avbdSurfAxisFast(an, p, q, budget, best))
        return;
    if (ib.w == 3u && avbdSurfAxisFast(bn, p, q, budget, best))
        return;

    const uint edgesA = material ? 3u : ((ia.w == 2u) ? 1u : 0u);
    if (ib.w == 3u)
    {
        for (uint j = 0u; j < 3u; ++j)
        {
            const PxgVec3 ej = avbdSurfEdge3(q.x, j);
            if (avbdSurfAxisFast(pxgCross(bn, ej), p, q, budget, best)) return;
            if (material && avbdSurfAxisFast(pxgCross(an, ej), p, q, budget, best)) return;
            for (uint i = 0u; i < edgesA; ++i)
                if (avbdSurfAxisFast(pxgCross(avbdSurfEdge3(p.x, i), ej), p, q, budget, best)) return;
        }
        for (uint i = 0u; i < edgesA; ++i)
        {
            const PxgVec3 ei = avbdSurfEdge3(p.x, i);
            if (material && avbdSurfAxisFast(pxgCross(an, ei), p, q, budget, best)) return;
            if (avbdSurfAxisFast(pxgCross(bn, ei), p, q, budget, best)) return;
        }
    }
    else if (ib.w == 2u)
    {
        const PxgVec3 e = q.x.b - q.x.a;
        if (avbdSurfAxisFast(pxgCross(pxgCross(e, p.x.a - q.x.a), e), p, q, budget, best)) return;
        if (avbdSurfAxisFast(e, p, q, budget, best)) return;
    }

    if (!(best.gap > 0.0f))
    {
        pxgArenaAtomicOr(t.diagnostics + 12u, 0x1u);
        return;
    }

    const float margin = 0.5f * min(best.gap, material ? max(eps, 0.1f * sep) : eps);
    const float plane = clamp(0.5f * (best.endA + best.endB), best.startB + margin, best.startA - margin);
    const AvbdSurfSideBounds ba = avbdSurfSideBoundsFast(p, ia.w, best.n, plane, margin, best.startA, ra, eps);
    const AvbdSurfSideBounds bb = avbdSurfSideBoundsFast(q, ib.w, best.n * -1.0f, -plane, margin, -best.startB, rb, eps);
    const bool force = material && (best.gap + ba.gapLower + bb.gapLower < sep + eps);
    if (!force && (avbdSurfF3Min(ba.slack) + avbdSurfF3Min(bb.slack) >= 0.0f))
        return;

    const uint rowIdx = pxgArenaAtomicAddU(t.featureCount, 1u);
    if (rowIdx >= t.featureCapacity)
    {
        pxgArenaAtomicOr(t.diagnostics + 12u, 0x2u);
        if (t.failure != 0u) pxgArenaAtomicOr(t.failure, 1u << 16u);
        return;
    }
    pxgArenaSetF(t.planeShift + rowIdx * 4u, 0.0f);
    pxgArenaStFloat4(t.featNrmGap + rowIdx * 16u, float4(best.n.x, best.n.y, best.n.z, best.gap));
    pxgArenaStUint4(t.featIdsA + rowIdx * 16u, ia);
    pxgArenaStUint4(t.featIdsB + rowIdx * 16u, ib);
    const float3 wA = ba.weight;
    const float3 wB = float3(-bb.weight.x, -bb.weight.y, -bb.weight.z);

    float mobility = 0.0f;
    float4 cSum = float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (force)
    {
        if (wA.x != 0.0f) { mobility += wA.x * wA.x * pxgArenaF(t.startInvMass + ia.x * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ia.x * 4u); if (c == 0u) cSum.x += abs(wA.x); else if (c == 1u) cSum.y += abs(wA.x); else if (c == 2u) cSum.z += abs(wA.x); else if (c == 3u) cSum.w += abs(wA.x); }
        if (ia.w > 1u && wA.y != 0.0f) { mobility += wA.y * wA.y * pxgArenaF(t.startInvMass + ia.y * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ia.y * 4u); if (c == 0u) cSum.x += abs(wA.y); else if (c == 1u) cSum.y += abs(wA.y); else if (c == 2u) cSum.z += abs(wA.y); else if (c == 3u) cSum.w += abs(wA.y); }
        if (ia.w > 2u && wA.z != 0.0f) { mobility += wA.z * wA.z * pxgArenaF(t.startInvMass + ia.z * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ia.z * 4u); if (c == 0u) cSum.x += abs(wA.z); else if (c == 1u) cSum.y += abs(wA.z); else if (c == 2u) cSum.z += abs(wA.z); else if (c == 3u) cSum.w += abs(wA.z); }
        if (wB.x != 0.0f) { mobility += wB.x * wB.x * pxgArenaF(t.startInvMass + ib.x * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ib.x * 4u); if (c == 0u) cSum.x += abs(wB.x); else if (c == 1u) cSum.y += abs(wB.x); else if (c == 2u) cSum.z += abs(wB.x); else if (c == 3u) cSum.w += abs(wB.x); }
        if (ib.w > 1u && wB.y != 0.0f) { mobility += wB.y * wB.y * pxgArenaF(t.startInvMass + ib.y * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ib.y * 4u); if (c == 0u) cSum.x += abs(wB.y); else if (c == 1u) cSum.y += abs(wB.y); else if (c == 2u) cSum.z += abs(wB.y); else if (c == 3u) cSum.w += abs(wB.y); }
        if (ib.w > 2u && wB.z != 0.0f) { mobility += wB.z * wB.z * pxgArenaF(t.startInvMass + ib.z * 16u + 12u); const uint c = pxgArenaU(t.nodeColor + ib.z * 4u); if (c == 0u) cSum.x += abs(wB.z); else if (c == 1u) cSum.y += abs(wB.z); else if (c == 2u) cSum.z += abs(wB.z); else if (c == 3u) cSum.w += abs(wB.z); }
    }
    const bool hasForce = force && (mobility > 0.0f);
    const float rhoVal = hasForce ? (AVBD_CONTACT_CONDITIONING / (mobility * dt * dt)) : 0.0f;
    const float seedPad = (material && hasForce)
        ? max(0.0f, 0.5f * (min(best.gap, sep) - min(best.gap, 0.1f * sep)))
        : 0.0f;
    uint fIdx = PXG_MAX_U32;
    if (hasForce)
    {
        fIdx = pxgArenaAtomicAddU(t.forceFeatCount, 1u);
        if (fIdx < t.featureCapacity)
        {
            const uint fb = t.forceFeats + fIdx * 80u;
            pxgArenaStFloat4(fb + 0u, float4(best.n.x, best.n.y, best.n.z, best.gap));
            pxgArenaStFloat4(fb + 16u, float4(wA.x, wA.y, wA.z, rhoVal));
            pxgArenaStFloat4(fb + 32u, float4(wB.x, wB.y, wB.z, 0.0f));
            pxgArenaStUint4(fb + 48u, uint4(ia.x, ia.y, ia.z, ib.x));
            pxgArenaStUint4(fb + 64u, uint4(ib.y, ib.z, avbdSurfPackCSumPair(cSum.x, cSum.y), avbdSurfPackCSumPair(cSum.z, cSum.w)));
        }
        else
        {
            pxgArenaAtomicOr(t.diagnostics + 12u, 0x4u);
            if (t.failure != 0u) pxgArenaAtomicOr(t.failure, 1u << 16u);
            return;
        }
    }
    pxgArenaStFloat4(t.featFlrA + rowIdx * 16u, float4(ba.floorD.x, ba.floorD.y, ba.floorD.z, 0.0f));
    pxgArenaSetU(t.featFlrA + rowIdx * 16u + 12u, fIdx);
    pxgArenaStFloat4(t.featFlrB + rowIdx * 16u, float4(bb.floorD.x, bb.floorD.y, bb.floorD.z, seedPad));

    const uint nextBase = t.featNext + rowIdx * 24u;
    const uint rowTag = (rowIdx << 5u) | ((seedPad > 0.0f) ? 16u : 0u);
    {
        const uint vid = ia.x; const bool isF = hasForce && (wA.x != 0.0f);
        if ((ba.slack.x <= ba.limit) || isF) { pxgArenaSetU(nextBase + 0u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 8u : 0u) | 0u)); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 0u, PXG_MAX_U32);
    }
    if (ia.w > 1u)
    {
        const uint vid = ia.y; const bool isF = hasForce && (wA.y != 0.0f);
        if ((ba.slack.y <= ba.limit) || isF) { pxgArenaSetU(nextBase + 4u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 8u : 0u) | 1u)); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 4u, PXG_MAX_U32);
    }
    else pxgArenaSetU(nextBase + 4u, PXG_MAX_U32);
    if (ia.w > 2u)
    {
        const uint vid = ia.z; const bool isF = hasForce && (wA.z != 0.0f);
        if ((ba.slack.z <= ba.limit) || isF) { pxgArenaSetU(nextBase + 8u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 8u : 0u) | 2u)); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 8u, PXG_MAX_U32);
    }
    else pxgArenaSetU(nextBase + 8u, PXG_MAX_U32);
    {
        const uint vid = ib.x; const bool isF = hasForce && (wB.x != 0.0f);
        if ((bb.slack.x <= bb.limit) || isF) { pxgArenaSetU(nextBase + 12u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 12u : 4u))); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 12u, PXG_MAX_U32);
    }
    if (ib.w > 1u)
    {
        const uint vid = ib.y; const bool isF = hasForce && (wB.y != 0.0f);
        if ((bb.slack.y <= bb.limit) || isF) { pxgArenaSetU(nextBase + 16u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 13u : 5u))); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 16u, PXG_MAX_U32);
    }
    else pxgArenaSetU(nextBase + 16u, PXG_MAX_U32);
    if (ib.w > 2u)
    {
        const uint vid = ib.z; const bool isF = hasForce && (wB.z != 0.0f);
        if ((bb.slack.z <= bb.limit) || isF) { pxgArenaSetU(nextBase + 20u, pxgArenaAtomicExchangeU(t.selfHeads + vid * 4u, rowTag | (isF ? 14u : 6u))); pxgArenaAtomicAddU(t.selfCounts + vid * 4u, 1u); }
        else pxgArenaSetU(nextBase + 20u, PXG_MAX_U32);
    }
    else pxgArenaSetU(nextBase + 20u, PXG_MAX_U32);

    pxgArenaAtomicAddU(t.diagnostics + (material ? 24u : 28u), 1u);
}

void avbdSurfQueryPairWgsl(AvbdSurfTableWgsl t, uint triIndices, uint a, uint b, float dt)
{
    const uint3 p = pxgArenaLdUint4(triIndices + a * 16u).xyz;
    const uint3 q = pxgArenaLdUint4(triIndices + b * 16u).xyz;
    const uint4 op = avbdSurfOpposite(p, q);
    if (op.w == 0u)
        return;
    avbdSurfCertifyFastWgsl(t, op, uint4(q, 3u), dt);
    if (op.w < 3u)
        avbdSurfCertifyFastWgsl(t, avbdSurfOpposite(q, p), uint4(p, 3u), dt);
}

void avbdSurfAppendLeafPairsWgsl(AvbdSurfTableWgsl t, uint face, uint begin, AvbdSurfBox box)
{
    uint mask = 0u;
    const uint endOther = min(begin + 8u, t.faces);
    for (uint other = max(face + 1u, begin); other < endOther; ++other)
    {
        if (avbdSurfBoxOverlaps(box, avbdSurfLdBoxWgsl(t.faceBoxes + other * 24u)))
            mask |= (1u << (other - begin));
    }
    if (mask == 0u)
        return;
    const uint cnt = countbits(mask);
    const uint first = pxgArenaAtomicAddU(t.pairCount, cnt);
    if (first + cnt > t.pairCapacity)
    {
        pxgArenaAtomicOr(t.diagnostics + 12u, 0x8u);
        if (t.failure != 0u) pxgArenaAtomicOr(t.failure, 1u << 16u);
        return;
    }
    uint index = first;
    while (mask != 0u)
    {
        pxgArenaStUint2(t.pairs + (index++) * 8u, uint2(face, begin + firstbitlow(mask)));
        mask &= (mask - 1u);
    }
}

void avbdSurfBoundFaceWgsl(AvbdSurfTableWgsl t, uint f, uint triIndices, float dt)
{
    const uint3 tri = pxgArenaLdUint4(triIndices + f * 16u).xyz;
    const PxgVec3 s0 = pxgArenaLdVec3(t.startInvMass + tri.x * 16u), d0 = pxgArenaLdVec3(t.seeds + tri.x * 12u);
    const PxgVec3 s1 = pxgArenaLdVec3(t.startInvMass + tri.y * 16u), d1 = pxgArenaLdVec3(t.seeds + tri.y * 12u);
    const PxgVec3 s2 = pxgArenaLdVec3(t.startInvMass + tri.z * 16u), d2 = pxgArenaLdVec3(t.seeds + tri.z * 12u);
    AvbdSurfBox b;
    b.lo = avbdSurfVec3Min(avbdSurfVec3Min(s0, d0), avbdSurfVec3Min(avbdSurfVec3Min(s1, d1), avbdSurfVec3Min(s2, d2)));
    b.hi = avbdSurfVec3Max(avbdSurfVec3Max(s0, d0), avbdSurfVec3Max(avbdSurfVec3Max(s1, d1), avbdSurfVec3Max(s2, d2)));
    const float sep = t.ogcSep;
    const float rf = max(avbdSurfVertRadWgsl(t, tri.x), max(avbdSurfVertRadWgsl(t, tri.y), avbdSurfVertRadWgsl(t, tri.z)));
    const float m = rf + 0.5f * sep +
        8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(avbdSurfVec3Max(avbdSurfVec3Abs(b.lo), avbdSurfVec3Abs(b.hi))));
    const PxgVec3 margin = pxgVec3(m, m, m);
    AvbdSurfBox fb;
    fb.lo = b.lo - margin;
    fb.hi = b.hi + margin;
    avbdSurfStBoxWgsl(t.faceBoxes + f * 24u, fb);
    avbdSurfCertifyFastWgsl(t, uint4(tri.x, tri.x, tri.x, 1u), uint4(tri.y, tri.z, tri.y, 2u), dt);
    avbdSurfCertifyFastWgsl(t, uint4(tri.y, tri.y, tri.y, 1u), uint4(tri.z, tri.x, tri.z, 2u), dt);
    avbdSurfCertifyFastWgsl(t, uint4(tri.z, tri.z, tri.z, 1u), uint4(tri.x, tri.y, tri.x, 2u), dt);
}

void avbdSurfBoundLeafWgsl(AvbdSurfTableWgsl t, uint l)
{
    AvbdSurfBox b = avbdSurfBoxEmpty();
    const uint endF = min(8u * l + 8u, t.faces);
    for (uint f = 8u * l; f < endF; ++f)
        b = avbdSurfBoxMerge(b, avbdSurfLdBoxWgsl(t.faceBoxes + f * 24u));
    avbdSurfStBoxWgsl(t.boxes + (t.leaves + l) * 24u, b);
}

void avbdSurfCollectPairsWgsl(AvbdSurfTableWgsl t, uint a)
{
    const AvbdSurfBox box = avbdSurfLdBoxWgsl(t.faceBoxes + a * 24u);
    uint node = t.leaves + (a >> 3u);
    while (node > 0u)
    {
        if (avbdSurfBoxOverlaps(box, avbdSurfLdBoxWgsl(t.boxes + node * 24u)))
        {
            if (node < t.leaves) { node <<= 1u; continue; }
            avbdSurfAppendLeafPairsWgsl(t, a, (node - t.leaves) << 3u, box);
        }
        while ((node & 1u) != 0u) node >>= 1u;
        if (node != 0u) ++node;
    }
}

void avbdSurfPackPlaneRangeWgsl(AvbdSurfTableWgsl t, uint v)
{
    const uint cnt = pxgArenaU(t.selfCounts + v * 4u);
    const uint rvBits = pxgArenaU(t.planeRanges + v * 16u + 12u);
    if (cnt == 0u)
    {
        pxgArenaStUint4(t.planeRanges + v * 16u, uint4(0u, 0u, 0u, rvBits));
        return;
    }
    const uint first = pxgArenaAtomicAddU(t.planeCount, cnt);
    uint entry = first;
    uint force = first;
    for (uint ref = pxgArenaU(t.selfHeads + v * 4u); ref != PXG_MAX_U32;)
    {
        const uint id = ref >> 5u;
        const bool hasPad = (ref & 16u) != 0u;
        const bool isF = (ref & 8u) != 0u;
        const bool second = (ref & 4u) != 0u;
        const uint k = ref & 3u;
        const uint nextSlot = (second ? 3u : 0u) + k;
        const float4 ng = pxgArenaLdFloat4(t.featNrmGap + id * 16u);
        const float4 flr4 = pxgArenaLdFloat4((second ? t.featFlrB : t.featFlrA) + id * 16u);
        const float flr = (k == 0u) ? flr4.x : ((k == 1u) ? flr4.y : flr4.z);
        const PxgVec3 pn = second ? pxgVec3(-ng.x, -ng.y, -ng.z) : pxgVec3(ng.x, ng.y, ng.z);
        pxgArenaStFloat4(t.planes + entry * 16u, float4(pn.x, pn.y, pn.z, flr));
        pxgArenaSetU(t.planeRows + (entry++) * 4u, (id << 2u) | (hasPad ? 2u : 0u) | (second ? 1u : 0u));
        if (isF)
        {
            const uint fIdx = pxgArenaU(t.featFlrA + id * 16u + 12u);
            pxgArenaSetU(t.forceRefs + (force++) * 4u, (fIdx << 3u) | (second ? 4u : 0u) | k);
        }
        ref = pxgArenaU(t.featNext + (id * 6u + nextSlot) * 4u);
    }
    pxgArenaStUint4(t.planeRanges + v * 16u, uint4(first, entry, force, rvBits));
}

float avbdSurfPlaneFloorFastWgsl<let seedOnly : bool, let hasShift : bool>(AvbdSurfTableWgsl t, uint entry, float original)
{
    const uint code = pxgArenaU(t.planeRows + entry * 4u);
    const uint featIdx = code >> 2u;
    float base = original;
    if (seedOnly && ((code & 2u) != 0u))
        base = min(0.0f, original + pxgArenaF(t.featFlrB + featIdx * 16u + 12u));
    if (!hasShift)
        return base;
    const float shift = pxgArenaF(t.planeShift + featIdx * 4u);
    return base + (((code & 1u) != 0u) ? (-shift) : shift);
}

PxgVec3 avbdSurfProjectOgcFastWgsl<let seedOnly : bool, let hasShift : bool>(AvbdSurfTableWgsl t, uint posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    if (t.disableSelfCollision != 0u || t.planeRanges == 0u)
        return pIn;
    const PxgVec3 start = pxgArenaLdVec3(t.startInvMass + id * 16u);
    const PxgVec3 travel = pxgArenaLdVec3(t.seeds + id * 12u) - start;
    const float travelSq = pxgDot(travel, travel);
    const float guard = 4.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
    const uint4 range = pxgArenaLdUint4(t.planeRanges + id * 16u);
    const float rvRaw = asfloat(range.w);
    const float rv = (rvRaw >= 0.20f * t.radius && rvRaw <= 3.0f * t.radius) ? rvRaw : t.radius;

    PxgVec3 p = avbdSurfClipCapsule(start, travel, travelSq, rv, pIn);
    if (range.x >= range.y)
        return p;
    const PxgVec3 disp = p - accepted;
    if (pxgDot(disp, disp) <= 1.0e-18f)
        return p;
    const PxgVec3 relAcc = accepted - start;
    float fraction = 1.0f;
    PxgVec3 hitNormal = pxgVec3Zero();
    bool hitPlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = pxgArenaLdFloat4(t.planes + entry * 16u);
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, disp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorFastWgsl<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relAcc) - flr;
            if (slack + value < guard)
            {
                const float frac = max(0.0f, slack - guard) / (-value);
                if (frac < fraction)
                {
                    fraction = frac;
                    hitNormal = n;
                    hitPlane = true;
                }
            }
        }
    }
    const PxgVec3 hitP = accepted + disp * fraction;
    if (!hitPlane)
        return hitP;

    const PxgVec3 rem = p - hitP;
    const PxgVec3 remT = rem - hitNormal * pxgDot(hitNormal, rem);
    if (pxgDot(remT, remT) <= guard * guard)
        return hitP;

    PxgVec3 slideCand = avbdSurfAdmissibleRigidWgsl(seedOnly, t, posArr, id, hitP + remT);
    slideCand = avbdSurfClipCapsule(start, travel, travelSq, rv, slideCand);
    const PxgVec3 slideDisp = slideCand - hitP;
    if (pxgDot(slideDisp, disp) <= 0.0f)
        return hitP;

    const PxgVec3 relHit = hitP - start;
    float slideFrac = 1.0f;
    PxgVec3 slideHitNormal = pxgVec3Zero();
    bool hitSlidePlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = pxgArenaLdFloat4(t.planes + entry * 16u);
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, slideDisp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorFastWgsl<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relHit) - flr;
            if (slack + value < 0.0f)
            {
                const float frac = max(0.0f, slack) / (-value);
                if (frac < slideFrac)
                {
                    slideFrac = frac;
                    slideHitNormal = n;
                    hitSlidePlane = true;
                }
            }
        }
    }
    const PxgVec3 slideP = hitP + slideDisp * slideFrac;
    if (!hitSlidePlane || slideFrac >= 0.999f)
        return slideP;

    // Stage 3: Exact 3D active-set ridge slide along the intersection line
    // of blocking planes (hitNormal x slideHitNormal). Strictly tangent to
    // both planes and non-expansive (zero wedge extrusion).
    const PxgVec3 ridgeRaw = pxgCross(hitNormal, slideHitNormal);
    const float ridgeLenSq = pxgDot(ridgeRaw, ridgeRaw);
    if (ridgeLenSq <= 1.0e-8f)
        return slideP;
    const PxgVec3 ridge = ridgeRaw * rsqrt(ridgeLenSq);
    const PxgVec3 rem2 = p - slideP;
    const float along = pxgDot(rem2, ridge);
    if (abs(along) <= guard)
        return slideP;

    PxgVec3 ridgeCand = avbdSurfAdmissibleRigidWgsl(seedOnly, t, posArr, id, slideP + ridge * along);
    ridgeCand = avbdSurfClipCapsule(start, travel, travelSq, rv, ridgeCand);
    const PxgVec3 ridgeDisp = ridgeCand - slideP;
    if (pxgDot(ridgeDisp, rem2) <= 0.0f)
        return slideP;
    const PxgVec3 relSlide = slideP - start;
    float ridgeFrac = 1.0f;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = pxgArenaLdFloat4(t.planes + entry * 16u);
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float value = pxgDot(n, ridgeDisp);
        if (value < 0.0f)
        {
            const float flr = avbdSurfPlaneFloorFastWgsl<seedOnly, hasShift>(t, entry, plane.w);
            const float slack = pxgDot(n, relSlide) - flr;
            if (slack + value < 0.0f)
                ridgeFrac = min(ridgeFrac, max(0.0f, slack) / (-value));
        }
    }
    const PxgVec3 ridgeP = slideP + ridgeDisp * ridgeFrac;
    const PxgVec3 errSlide = slideP - p;
    const PxgVec3 errRidge = ridgeP - p;
    return (pxgDot(errRidge, errRidge) < pxgDot(errSlide, errSlide)) ? ridgeP : slideP;
}

[noinline]
PxgVec3 avbdSurfProjectOgcWgsl(bool seedOnly, AvbdSurfTableWgsl t, uint posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    return seedOnly
        ? avbdSurfProjectOgcFastWgsl<true, true>(t, posArr, id, pIn, accepted)
        : avbdSurfProjectOgcFastWgsl<false, true>(t, posArr, id, pIn, accepted);
}

float avbdSurfSelfMotionForceWgsl(
    AvbdSurfTableWgsl t, uint4 id0, uint4 id1, uint dest, PxgVec3 selfDisp, PxgVec3 rn, float4 waR, float4 wbD)
{
    PxgVec3 disp = pxgVec3Zero();
    if (waR.x != 0.0f)
    {
        const uint i = id0.x;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * waR.x;
    }
    if (waR.y != 0.0f)
    {
        const uint i = id0.y;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * waR.y;
    }
    if (waR.z != 0.0f)
    {
        const uint i = id0.z;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * waR.z;
    }
    if (wbD.x != 0.0f)
    {
        const uint i = id0.w;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * wbD.x;
    }
    if (wbD.y != 0.0f)
    {
        const uint i = id1.x;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * wbD.y;
    }
    if (wbD.z != 0.0f)
    {
        const uint i = id1.y;
        const PxgVec3 d = (i == dest) ? selfDisp : pxgArenaLdVec3(t.snapshot4 + i * 16u);
        disp = disp + d * wbD.z;
    }
    return pxgDot(rn, disp);
}

void avbdSurfSolveStaticContactSym3Wgsl<let residualOnly : bool>(
    AvbdSurfTableWgsl t, uint id,
    PxgVec3 stStart, PxgVec3 p, float inertia,
    PxgVec3 g, AvbdSurfSym3 H, AvbdSurfSym3 L, inout PxgVec3 dp,
    inout PxgVec3 staticNormal, inout PxgVec3 staticResidual,
    inout float extraStiff, inout bool hasStaticResidual)
{
    uint bestRow = PXG_MAX_U32;
    float bestPen = 0.0f;
    float bestGap = 0.0f;
    for (uint ref = pxgArenaU(t.heads + id * 4u); ref != PXG_MAX_U32;)
    {
        const uint rIdx = ref / 3u;
        const uint rBase = t.rows + rIdx * 176u;
        if (pxgArenaU(rBase + 136u) == 0u && pxgArenaU(rBase + 60u) == 1u)
        {
            const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
            const float gap = pxgDot(rn, p - pxgArenaLdVec3(rBase + 16u)) - pxgArenaF(rBase + 92u);
            const float pen = gap + pxgDot(rn, dp);
            if (pen < bestPen) { bestPen = pen; bestGap = gap; bestRow = rIdx; }
        }
        ref = pxgArenaU(rBase + 96u + (ref % 3u) * 4u);
    }
    if (bestRow == PXG_MAX_U32)
        return;
    const uint bBase = t.rows + bestRow * 176u;
    staticNormal = pxgArenaLdVec3(bBase + 0u);
    PxgVec3 u = pxgVec3Zero();
    if (!avbdSurfApplySym3(L, staticNormal * -1.0f, u))
        return;
    const float wn = pxgDot(staticNormal, u);
    if (!(wn > 0.0f))
        return;
    const float fn = bestPen / wn;
    const PxgVec3 dpNoFric = dp - u * fn;
    const PxgVec3 toTarget = stStart + pxgArenaLdVec3(bBase + 76u) - p;
    const PxgVec3 dpStick = toTarget - staticNormal * (pxgDot(staticNormal, toTarget) + bestGap);
    const PxgVec3 dsFree = dpNoFric - dpStick;
    const float dsLen = sqrt(pxgDot(dsFree, dsFree));
    const float cap = pxgArenaF(bBase + 44u) * (-fn);
    float alpha = 1.0f;
    if (cap > 0.0f)
    {
        if (dsLen > 0.0f)
        {
            const float q = pxgDot(dsFree, avbdSurfSym3Mul(H, dsFree));
            alpha = (q > 0.0f) ? max(0.0f, 1.0f - (cap * dsLen) / q) : 0.0f;
        }
        else
        {
            alpha = 0.0f;
        }
    }
    dp = dpStick + dsFree * alpha;
    if (residualOnly)
    {
        const PxgVec3 gT = g - staticNormal * pxgDot(staticNormal, g);
        const PxgVec3 slipVec = (toTarget * -1.0f) + staticNormal * pxgDot(staticNormal, toTarget);
        const float slipLen = sqrt(pxgDot(slipVec, slipVec));
        const float rRho = pxgArenaF(bBase + 88u);
        const float stCap = rRho / AVBD_CONTACT_CONDITIONING;
        const float activeSlip = (alpha > 0.0f && dsLen > 0.0f) ? max(slipLen, dsLen) : slipLen;
        const float stVal = (cap > 0.0f) ? ((activeSlip * stCap > cap) ? (cap / activeSlip) : stCap) : 0.0f;
        PxgVec3 fric = pxgVec3Zero();
        if (cap > 0.0f)
        {
            if (alpha > 0.0f && dsLen > 0.0f)
            {
                fric = dsFree * (cap / dsLen);
            }
            else
            {
                fric = slipVec * stVal - gT;
                const float fLen = sqrt(pxgDot(fric, fric));
                if (fLen > cap && fLen > 0.0f)
                    fric = fric * (cap / fLen);
            }
        }
        staticResidual = gT + fric;
        extraStiff += max(rRho, stVal);
        hasStaticResidual = true;
    }
}

[noinline]
void avbdSurfBuildOgcWgsl(AvbdSurfTableWgsl t, AvbdSurfClothWgsl fc, float dt, uint tid, uint stride)
{
    const bool ogcEnabled = pxgWgUniformB(t.disableSelfCollision == 0u && t.featureCount != 0u && t.featureCapacity > 0u);
    if (tid == 0u)
    {
        if (t.featureCount != 0u)
        {
            pxgArenaSetU(t.featureCount + 8u, pxgArenaU(t.featureCount));
            pxgArenaSetU(t.featureCount, 0u);
        }
        if (t.forceFeatCount != 0u) pxgArenaSetU(t.forceFeatCount, 0u);
        if (t.pairCount != 0u)
        {
            pxgArenaSetU(t.pairCount, 0u);
            pxgArenaSetU(t.pairCount + 4u, 0u);
        }
        if (t.planeCount != 0u) pxgArenaSetU(t.planeCount, 0u);
    }
    pxgStorageGroupBarrier();
    const uint topLvl = (t.numLevels > 0u) ? min(t.numLevels - 1u, 4u) : 0u;
    const bool hasRows = pxgWgUniformB(t.nrRows != 0u && pxgArenaU(t.nrRows) != 0u);
    if (hasRows)
    {
        const uint nr = min(pxgArenaU(t.nrRows), t.capacity);
        const uint topCount = pxgArenaU(t.levelsBase + topLvl * 72u + 64u);
        for (uint i = tid; i < topCount; i += stride)
            avbdSurfRestrictElasticWgsl(t, dt, i);
        pxgStorageGroupBarrier();
        for (uint i = tid; i < nr; i += stride)
            avbdSurfSeedRowSlipWgsl(t, i);
        pxgStorageGroupBarrier();
        for (uint v = tid; v < t.count; v += stride)
            pxgArenaStVec3(t.residual + v * 12u, avbdSurfSlipSeedWgsl(t, v));
        pxgStorageGroupBarrier();
        const uint lvl0Count = pxgArenaU(t.levelsBase + 64u);
        for (uint i = tid; i < lvl0Count; i += stride)
            avbdSurfRestrictSlipWgsl(t, i);
        pxgStorageGroupBarrier();
    }
    const uint prevTotalFeat = ogcEnabled ? pxgArenaU(t.featureCount + 8u) : 0u;
    for (uint v = tid; v < t.count; v += stride)
    {
        const float4 st4 = pxgArenaLdFloat4(t.startInvMass + v * 16u);
        const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
        const PxgVec3 sd = (st4.w > 0.0f)
            ? avbdSurfPredictOnSupportWgsl(t, fc.positionInvMass, v)
            : start;
        pxgArenaStVec3(t.seeds + v * 12u, sd);
        if (ogcEnabled)
        {
            const uint prevSelf = pxgArenaU(t.selfCounts + v * 4u);
            const uint4 prevRange = pxgArenaLdUint4(t.planeRanges + v * 16u);
            const uint prevPlanes = max((prevRange.y > prevRange.x) ? (prevRange.y - prevRange.x) : 0u, prevSelf);
            pxgArenaSetU(t.selfHeads + v * 4u, PXG_MAX_U32);
            pxgArenaSetU(t.selfCounts + v * 4u, 0u);
            const float dxEl = pxgArenaF(t.snapshot + v * 12u);
            const bool onSup = (pxgArenaU(t.heads + v * 4u) != PXG_MAX_U32);
            pxgArenaSetU(t.planeRanges + v * 16u + 12u, asuint(avbdSurfComputeVertRadius(
                t.radius, dxEl, asfloat(prevRange.w), prevPlanes, prevTotalFeat, t.featureCapacity,
                onSup, st4.w)));
        }
    }
    pxgStorageGroupBarrier();
    if (!ogcEnabled)
        return;
    for (uint f = tid; f < t.faces; f += stride)
        avbdSurfBoundFaceWgsl(t, f, fc.triVertIndices, dt);
    pxgStorageGroupBarrier();
    for (uint l = tid; l < t.leaves; l += stride)
        avbdSurfBoundLeafWgsl(t, l);
    pxgStorageGroupBarrier();
    const uint leavesU = pxgWgUniform(t.leaves);
    for (uint base = leavesU >> 1u; base > 0u; base >>= 1u)
    {
        for (uint j = tid; j < base; j += stride)
        {
            const uint node = base + j;
            const AvbdSurfBox merged = avbdSurfBoxMerge(
                avbdSurfLdBoxWgsl(t.boxes + (2u * node) * 24u),
                avbdSurfLdBoxWgsl(t.boxes + (2u * node + 1u) * 24u));
            avbdSurfStBoxWgsl(t.boxes + node * 24u, merged);
        }
        pxgStorageGroupBarrier();
    }
    for (uint a = tid; a < t.faces; a += stride)
        avbdSurfCollectPairsWgsl(t, a);
    pxgStorageGroupBarrier();
    const uint pCount = pxgWgUniform(pxgArenaU(t.pairCount));
    const uint pCap = pxgWgUniform(t.pairCapacity);
    if (pCount > pCap)
        return;
    for (uint j = tid; j < pCount; j += stride)
    {
        const uint2 pair = pxgArenaLdUint2(t.pairs + j * 8u);
        avbdSurfQueryPairWgsl(t, fc.triVertIndices, pair.x, pair.y, dt);
    }
    pxgStorageGroupBarrier();
    if (pxgWgUniformB(pxgArenaU(t.diagnostics + 12u) != 0u))
        return;
    for (uint v = tid; v < t.count; v += stride)
        avbdSurfPackPlaneRangeWgsl(t, v);
    pxgStorageGroupBarrier();
    if (tid == 0u)
    {
        const uint fcNow = pxgArenaU(t.featureCount);
        const uint ffNow = pxgArenaU(t.forceFeatCount);
        const uint plNow = pxgArenaU(t.planeCount);
        pxgArenaAtomicMaxU(t.diagnostics + 16u, fcNow);
        if (fcNow != 0u)
            pxgArenaAtomicAddU(t.diagnostics + 20u, 1u);
        if (t.failure != 0u &&
            (fcNow > (t.featureCapacity / 5u) * 3u ||
             ffNow > (t.featureCapacity / 5u) * 3u ||
             pCount > (t.pairCapacity / 5u) * 3u ||
             plNow > ((6u * t.featureCapacity) / 5u) * 3u))
            pxgArenaAtomicOr(t.failure + 8u, 1u << (t.slot & 31u));
    }
}

void avbdSurfSolveNodeImplWgsl<let residualOnly : bool, let lean : bool>(
    AvbdSurfTableWgsl t, uint posArr, uint id,
    float dt, bool substepped, uint livePoses)
{
    const float4 stS = pxgArenaLdFloat4(t.startInvMass + id * 16u);
    const float invMass = stS.w;
    if (invMass == 0.0f)
    {
        if (residualOnly)
        {
            pxgArenaStVec3(t.residual + id * 12u, pxgVec3Zero());
            pxgArenaStVec3(t.supportNormals + id * 12u, pxgVec3Zero());
            pxgArenaStVec3(t.snapshot + id * 12u, pxgVec3Zero());
        }
        return;
    }
    const PxgVec3 stStart = pxgVec3(stS.x, stS.y, stS.z);
    const PxgVec3 stHat = pxgArenaLdVec3(t.hatPos + id * 16u);
    const float4 pf = pxgArenaLdFloat4(posArr + id * 16u);
    const PxgVec3 p = pxgVec3(pf.x, pf.y, pf.z);
    const float inertia = 1.0f / (dt * dt * invMass);
    (void)substepped;
    PxgVec3 g = (p - stHat) * inertia;
    const uint headRef = pxgArenaU(t.heads + id * 4u);
    const bool needMetric = (!residualOnly) || (headRef != PXG_MAX_U32);
    AvbdSurfSym3 H = avbdSurfSym3Diag(inertia);
    float extraStiff = 0.0f;

    // 1. Corotated membrane triangles (separate branch-free 16B SoA loop)
    const uint tBeg = pxgArenaU(t.triOffsets + id * 4u);
    const uint tEnd = pxgArenaU(t.triOffsets + (id + 1u) * 4u);
    for (uint j = tBeg; j < tEnd; ++j)
    {
        const uint ref = pxgArenaU(t.triRefs + j * 4u);
        const uint triId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 tn = pxgArenaLdUint4(t.triNodes + triId * 16u);
        const float4 sh = pxgArenaLdFloat4(t.triShape + triId * 16u);
        const float4 tm = pxgArenaLdFloat4(t.triMat + triId * 16u);
        const PxgVec3 x0 = (k == 0u) ? p : pxgArenaLdVec3(posArr + tn.x * 16u);
        const PxgVec3 x1 = (k == 1u) ? p : pxgArenaLdVec3(posArr + tn.y * 16u);
        const PxgVec3 x2 = (k == 2u) ? p : pxgArenaLdVec3(posArr + tn.z * 16u);
        const float skX = (k == 0u) ? (-(sh.x + sh.z)) : ((k == 1u) ? sh.x : sh.z);
        const float skY = (k == 0u) ? (-(sh.y + sh.w)) : ((k == 1u) ? sh.y : sh.w);
        if (!avbdSurfMembraneCompactSym3(needMetric, sh, tm.x, tm.y, x0, x1, x2, skX, skY, g, H))
        {
            pxgArenaSetU(t.diagnostics + 12u, pxgArenaU(t.diagnostics + 12u) | 0x10u);
            return;
        }
        if (!lean && t.elasticDamp > 0.0f)
        {
            const float eta = t.elasticDamp / dt;
            const PxgVec3 a = (x1 - x0) * sh.x + (x2 - x0) * sh.z;
            const PxgVec3 b = (x1 - x0) * sh.y + (x2 - x0) * sh.w;
            const PxgVec3 s0 = pxgArenaLdVec3(t.startInvMass + tn.x * 16u);
            const PxgVec3 s1 = pxgArenaLdVec3(t.startInvMass + tn.y * 16u);
            const PxgVec3 s2 = pxgArenaLdVec3(t.startInvMass + tn.z * 16u);
            const PxgVec3 a0 = (s1 - s0) * sh.x + (s2 - s0) * sh.z;
            const PxgVec3 b0 = (s1 - s0) * sh.y + (s2 - s0) * sh.w;
            const float e00 = 0.5f * (pxgDot(a, a) - pxgDot(a0, a0));
            const float e11 = 0.5f * (pxgDot(b, b) - pxgDot(b0, b0));
            const float e01 = 0.5f * (pxgDot(a, b) - pxgDot(a0, b0));
            const float tr = e00 + e11;
            const float u = tm.z * eta;
            const float l = tm.y * eta;
            const float s00 = 2.0f * u * e00 + l * tr;
            const float s11 = 2.0f * u * e11 + l * tr;
            const float s01 = 2.0f * u * e01;
            g = g + a * (s00 * skX + s01 * skY) + b * (s01 * skX + s11 * skY);
            if (needMetric)
            {
                const PxgVec3 fs = a * skX + b * skY;
                const float ss = skX * skX + skY * skY;
                avbdSurfSym3AddOuter(H, a, u * ss);
                avbdSurfSym3AddOuter(H, b, u * ss);
                avbdSurfSym3AddOuter(H, fs, u + l);
            }
        }
    }

    // 2. Dihedral bending hinges (separate branch-free 16B SoA loop)
    const uint hBeg = pxgArenaU(t.hingeOffsets + id * 4u);
    const uint hEnd = pxgArenaU(t.hingeOffsets + (id + 1u) * 4u);
    for (uint j = hBeg; j < hEnd; ++j)
    {
        const uint ref = pxgArenaU(t.hingeRefs + j * 4u);
        const uint hId = ref >> 2u;
        const uint k = ref & 3u;
        const uint4 hn = pxgArenaLdUint4(t.hingeNodes + hId * 16u);
        const float4 hr = pxgArenaLdFloat4(t.hingeRest + hId * 16u);
        const PxgVec3 x0 = (k == 0u) ? p : pxgArenaLdVec3(posArr + hn.x * 16u);
        const PxgVec3 x1 = (k == 1u) ? p : pxgArenaLdVec3(posArr + hn.y * 16u);
        const PxgVec3 x2 = (k == 2u) ? p : pxgArenaLdVec3(posArr + hn.z * 16u);
        const PxgVec3 x3 = (k == 3u) ? p : pxgArenaLdVec3(posArr + hn.w * 16u);
        if (!avbdSurfHingeCompactSym3(needMetric, x0, x1, x2, x3, hr, k, g, H))
        {
            pxgArenaSetU(t.diagnostics + 12u, pxgArenaU(t.diagnostics + 12u) | 0x20u);
            return;
        }
        if (!lean && t.bendDamp > 0.0f && hr.x > 0.0f)
        {
            const PxgVec3 s0 = pxgArenaLdVec3(t.startInvMass + hn.x * 16u);
            const PxgVec3 s1 = pxgArenaLdVec3(t.startInvMass + hn.y * 16u);
            const PxgVec3 s2 = pxgArenaLdVec3(t.startInvMass + hn.z * 16u);
            const PxgVec3 s3 = pxgArenaLdVec3(t.startInvMass + hn.w * 16u);
            const PxgVec3 es = s0 - s2, fs = s1 - s2, hs = s3 - s2;
            PxgVec3 ns0 = pxgCross(hs, es), ns1 = pxgCross(fs, hs);
            const float rs0 = sqrt(pxgDot(ns0, ns0));
            const float rs1 = sqrt(pxgDot(ns1, ns1));
            const float ls = sqrt(pxgDot(hs, hs));
            const PxgVec3 ec = x0 - x2, fc0 = x1 - x2, hc = x3 - x2;
            PxgVec3 nc0 = pxgCross(hc, ec), nc1 = pxgCross(fc0, hc);
            const float rc0 = sqrt(pxgDot(nc0, nc0));
            const float rc1 = sqrt(pxgDot(nc1, nc1));
            const float lc = sqrt(pxgDot(hc, hc));
            if (rs0 > 0.0f && rs1 > 0.0f && ls > 0.0f && rc0 > 0.0f && rc1 > 0.0f && lc > 0.0f)
            {
                ns0 = ns0 * (1.0f / rs0); ns1 = ns1 * (1.0f / rs1);
                nc0 = nc0 * (1.0f / rc0); nc1 = nc1 * (1.0f / rc1);
                const PxgVec3 axS = hs * (1.0f / ls);
                const PxgVec3 axC = hc * (1.0f / lc);
                const float cosS = pxgDot(ns0, ns1), sinS = pxgDot(axS, pxgCross(ns0, ns1));
                const float cosC = pxgDot(nc0, nc1), sinC = pxgDot(axC, pxgCross(nc0, nc1));
                const float dSin = sinC * cosS - cosC * sinS;
                const float w0 = (k == 0u) ? 1.0f : 0.0f;
                const float w1 = (k == 1u) ? 1.0f : 0.0f;
                const float w2 = (k == 2u) ? 1.0f : 0.0f;
                const float w3 = (k == 3u) ? 1.0f : 0.0f;
                const float edgeW = w3 - w2;
                const PxgVec3 dTheta =
                    nc0 * ((edgeW * pxgDot(axC, ec) - (w0 - w2) * lc) / rc0) +
                    nc1 * ((edgeW * pxgDot(axC, fc0) - (w1 - w2) * lc) / rc1);
                const float kd = hr.x * (t.bendDamp / dt);
                g = g + dTheta * (kd * dSin);
                if (residualOnly) extraStiff += kd * pxgDot(dTheta, dTheta);
                if (needMetric) avbdSurfSym3AddOuter(H, dTheta, kd);
            }
        }
    }

    // 3. OGC self-contact forces (dense 80B forceFeats AoS + displacement snapshot4)
    if (t.disableSelfCollision == 0u && t.planeRanges != 0u && t.forceFeats != 0u)
    {
    const uint4 range = pxgArenaLdUint4(t.planeRanges + id * 16u);
    const uint myColor = (!residualOnly && range.x < range.z) ? pxgArenaU(t.nodeColor + id * 4u) : 0u;
    const PxgVec3 selfDisp = p - stStart;
    for (uint j = range.x; j < range.z; ++j)
    {
        const uint ref = pxgArenaU(t.forceRefs + j * 4u);
        const uint fIdx = ref >> 3u;
        const bool second = (ref & 4u) != 0u;
        const uint k = ref & 3u;
        const uint fb = t.forceFeats + fIdx * 80u;
        const float4 ng = pxgArenaLdFloat4(fb + 0u);
        const float4 waR = pxgArenaLdFloat4(fb + 16u);
        const float4 wbD = pxgArenaLdFloat4(fb + 32u);
        const uint4 id0 = pxgArenaLdUint4(fb + 48u);
        const uint4 id1 = pxgArenaLdUint4(fb + 64u);
        const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
        const float gap = ng.w + avbdSurfSelfMotionForceWgsl(t, id0, id1, id, selfDisp, rn, waR, wbD);
        const AvbdSurfOgcAct env = avbdSurfOgcNormalEnvelope(gap, wbD.w, waR.w, t.ogcSep, waR.w);
        if (env.force > 0.0f)
        {
            const float4 w4 = second ? wbD : waR;
            const float w = (k == 0u) ? w4.x : ((k == 1u) ? w4.y : w4.z);
            g = g - rn * (w * env.force);
            if (residualOnly)
            {
                const float he = abs(w) * env.hessian;
                extraStiff += he;
                if (needMetric)
                    avbdSurfSym3AddOuter(H, rn, he);
            }
            else
            {
                float sameWeight;
                if (myColor < 4u)
                {
                    sameWeight = avbdSurfUnpackCSum(id1, myColor);
                }
                else
                {
                    sameWeight = 0.0f;
                    if (waR.x != 0.0f && pxgArenaU(t.nodeColor + id0.x * 4u) == myColor) sameWeight += abs(waR.x);
                    if (waR.y != 0.0f && pxgArenaU(t.nodeColor + id0.y * 4u) == myColor) sameWeight += abs(waR.y);
                    if (waR.z != 0.0f && pxgArenaU(t.nodeColor + id0.z * 4u) == myColor) sameWeight += abs(waR.z);
                    if (wbD.x != 0.0f && pxgArenaU(t.nodeColor + id0.w * 4u) == myColor) sameWeight += abs(wbD.x);
                    if (wbD.y != 0.0f && pxgArenaU(t.nodeColor + id1.x * 4u) == myColor) sameWeight += abs(wbD.y);
                    if (wbD.z != 0.0f && pxgArenaU(t.nodeColor + id1.y * 4u) == myColor) sameWeight += abs(wbD.z);
                }
                avbdSurfSym3AddOuter(H, rn, abs(w) * sameWeight * env.hessian);
            }
        }
    }
    }

    const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(p));
    bool hasStaticPlane = false;
    for (uint ref = headRef; ref != PXG_MAX_U32;)
    {
        const uint rBase = t.rows + (ref / 3u) * 176u;
        const uint k = ref % 3u;
        const uint isDyn = lean ? 0u : pxgArenaU(rBase + 136u);
        const uint arity = pxgArenaU(rBase + 60u);
        if (isDyn == 0u && arity == 1u)
        {
            hasStaticPlane = true;
        }
        else
        {
            const float w = avbdSurfVec3Comp(pxgArenaLdVec3(rBase + 32u), k);
            if (abs(w) > 1.0e-6f)
            {
                const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
                PxgVec3 f;
                float sn, stVal;
                avbdSurfForce(rn, pxgArenaF(rBase + 12u), pxgArenaF(rBase + 88u),
                    pxgArenaLdVec3(rBase + 64u), pxgArenaF(rBase + 44u),
                    avbdSurfDeltaWgsl(t, rBase, posArr), f, sn, stVal);
                g = g + f * w;
                const float w2 = w * w;
                if (residualOnly) extraStiff += ((isDyn != 0u) ? stVal : max(sn, stVal)) * w2;
                if (needMetric)
                {
                    avbdSurfSym3AddDiag(H, stVal * w2);
                    avbdSurfSym3AddOuter(H, rn, (sn - stVal) * w2);
                }
            }
        }
        ref = pxgArenaU(rBase + 96u + k * 4u);
    }

    if (!lean && t.attachHeads != 0u && t.attachRows != 0u)
    {
        for (uint ref = pxgArenaU(t.attachHeads + id * 4u); ref != PXG_MAX_U32;)
        {
            const uint aBase = t.attachRows + (ref / 3u) * 96u;
            const uint k = ref % 3u;
            const PxgVec3 wts = pxgArenaLdVec3(aBase + 32u);
            const float w = avbdSurfVec3Comp(wts, k);
            const uint arity = pxgArenaU(aBase + 12u);
            PxgVec3 xc = pxgVec3Zero();
            for (uint m = 0u; m < arity; ++m)
            {
                const uint mv = pxgArenaU(aBase + m * 4u);
                const float4 pm = pxgArenaLdFloat4(posArr + mv * 16u);
                xc = xc + pxgVec3(pm.x, pm.y, pm.z) * avbdSurfVec3Comp(wts, m);
            }
            const float aRho = pxgArenaF(aBase + 60u);
            const PxgVec3 f = pxgArenaLdVec3(aBase + 80u) + (xc - pxgArenaLdVec3(aBase + 64u)) * aRho;
            g = g + f * w;
            if (residualOnly) extraStiff += aRho * (w * w);
            if (needMetric) avbdSurfSym3AddDiag(H, aRho * (w * w));
            ref = pxgArenaU(aBase + 16u + k * 4u);
        }
    }

    if (!lean && t.coupleHeads != 0u && t.couplingRows != 0u)
    {
        for (uint ref = pxgArenaU(t.coupleHeads + id * 4u); ref != PXG_MAX_U32;)
        {
            const uint cBase = t.couplingRows + (ref >> 2u) * 176u;
            const uint k = ref & 3u;
            const uint flags = pxgArenaU(cBase + 76u);
            const float rho = pxgArenaF(cBase + 44u);
            if ((flags & AVBD_COUPLE_ACTIVE) != 0u && rho > 0.0f)
            {
                const float w = pxgArenaF(cBase + 128u + k * 4u);
                const uint arity = pxgArenaU(cBase + 108u);
                const uint rBody = pxgArenaU(cBase + 60u);
                const PxgVec3 localA = pxgArenaLdVec3(cBase + 32u);
                const PxgVec3 dual = pxgArenaLdVec3(cBase + 64u);
                if ((flags & AVBD_COUPLE_CONTACT) != 0u)
                {
                    const PxgVec3 n = pxgArenaLdVec3(cBase + 0u);
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (rBody != 0u && livePoses != 0u)
                    {
                        const uint lpAddr = livePoses + rBody * 32u;
                        const PxgVec3 lpP = pxgArenaLdVec3(lpAddr + 0u);
                        const PxgQuat lpQ = pxgArenaLdQuat(lpAddr + 16u);
                        rigidDisp = (lpP + pxgQuatRotate(lpQ, localA)) - pxgArenaLdVec3(cBase + 48u);
                    }
                    PxgVec3 delta = rigidDisp * -1.0f;
                    for (uint m = 0u; m < arity; ++m)
                    {
                        const uint mv = pxgArenaU(cBase + 112u + m * 4u);
                        delta = delta + (pxgArenaLdVec3(posArr + mv * 16u) - pxgArenaLdVec3(t.startInvMass + mv * 16u)) * pxgArenaF(cBase + 128u + m * 4u);
                    }
                    const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                        n, pxgArenaF(cBase + 12u), rho, pxgArenaF(cBase + 172u), pxgArenaF(cBase + 28u), dual, delta);
                    g = g + ev.force * w;
                    if (residualOnly) extraStiff += ev.st1 * (w * w);
                    if (needMetric) avbdSurfSym3AddMat33(H, avbdSoftContactHessian3(n, ev), w * w);
                }
                else
                {
                    PxgVec3 xc = pxgVec3Zero();
                    for (uint m = 0u; m < arity; ++m)
                    {
                        const uint mv = pxgArenaU(cBase + 112u + m * 4u);
                        xc = xc + pxgArenaLdVec3(posArr + mv * 16u) * pxgArenaF(cBase + 128u + m * 4u);
                    }
                    PxgVec3 pRb = localA;
                    if (rBody != 0u && livePoses != 0u)
                    {
                        const uint lpAddr = livePoses + rBody * 32u;
                        pRb = pxgArenaLdVec3(lpAddr + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpAddr + 16u), localA);
                    }
                    const PxgVec3 f = dual + (xc - pRb) * rho;
                    g = g + f * w;
                    if (residualOnly) extraStiff += rho * (w * w);
                    if (needMetric) avbdSurfSym3AddDiag(H, rho * (w * w));
                }
            }
            ref = pxgArenaU(cBase + 144u + k * 4u);
        }
    }

    if (!lean && t.femAttachHeads != 0u && t.femAttachRows != 0u)
    {
        for (uint ref = pxgArenaU(t.femAttachHeads + id * 4u); ref != PXG_MAX_U32;)
        {
            const uint fBase = t.femAttachRows + (ref >> 3u) * 208u;
            const uint side = (ref >> 2u) & 1u;
            const uint k = ref & 3u;
            const uint flags = pxgArenaU(fBase + 200u);
            const float rho = pxgArenaF(fBase + 12u);
            if ((flags & AVBD_FEM_ATT_ACTIVE) != 0u && rho > 0.0f)
            {
                const uint arity = pxgArenaU(fBase + ((side == 0u) ? 192u : 196u));
                const uint nodesOff = (side == 0u) ? 96u : 128u;
                const uint wtsOff = (side == 0u) ? 112u : 144u;
                PxgVec3 pSelf = pxgVec3Zero();
                for (uint m = 0u; m < arity; ++m)
                {
                    const uint mv = pxgArenaU(fBase + nodesOff + m * 4u);
                    pSelf = pSelf + pxgArenaLdVec3(posArr + mv * 16u) * pxgArenaF(fBase + wtsOff + m * 4u);
                }
                const PxgVec3 pOther = pxgArenaLdVec3(fBase + ((side == 0u) ? 32u : 16u));
                const float sign = (side == 0u) ? 1.0f : -1.0f;
                const float w = pxgArenaF(fBase + wtsOff + k * 4u);
                const bool sameDomainJacobi = ((flags & (AVBD_FEM_ATT_VOL0 | AVBD_FEM_ATT_VOL1)) == 0u);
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
                    g = g + ev.force * (sign * w);
                    if (residualOnly) extraStiff += mmScale * ev.st1 * (w * w);
                    if (needMetric) avbdSurfSym3AddMat33(H, avbdSoftContactHessian3(fn, ev), mmScale * w * w);
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = pxgArenaLdVec3(fBase + 0u) + err * rho;
                    g = g + f * (sign * w);
                    if (residualOnly) extraStiff += mmScale * rho * (w * w);
                    if (needMetric) avbdSurfSym3AddDiag(H, mmScale * rho * (w * w));
                }
            }
            ref = pxgArenaU(fBase + ((side == 0u) ? 160u : 176u) + k * 4u);
        }
    }

    if (!lean && t.particleFemLoads != 0u)
    {
        const uint ldBase = t.particleFemLoads + id * 48u;
        const float h00 = pxgArenaF(ldBase + 12u);
        const float h11 = pxgArenaF(ldBase + 24u);
        const float h22 = pxgArenaF(ldBase + 32u);
        const float gx = pxgArenaF(ldBase + 0u);
        const float gy = pxgArenaF(ldBase + 4u);
        const float gz = pxgArenaF(ldBase + 8u);
        const float hTrace = h00 + h11 + h22;
        if (hTrace > 0.0f || gx != 0.0f || gy != 0.0f || gz != 0.0f)
        {
            const float h01 = pxgArenaF(ldBase + 16u);
            const float h02 = pxgArenaF(ldBase + 20u);
            const float h12 = pxgArenaF(ldBase + 28u);
            const PxgVec3 dpRef = p - pxgArenaLdVec3(ldBase + 36u);
            g = g + pxgVec3(
                gx + h00 * dpRef.x + h01 * dpRef.y + h02 * dpRef.z,
                gy + h01 * dpRef.x + h11 * dpRef.y + h12 * dpRef.z,
                gz + h02 * dpRef.x + h12 * dpRef.y + h22 * dpRef.z);
            if (residualOnly) extraStiff += hTrace;
            if (needMetric)
            {
                H.d0 += h00; H.d1 += h11; H.d2 += h22;
                H.s01 += h01; H.s02 += h02; H.s12 += h12;
            }
        }
    }

    PxgVec3 dp = pxgVec3Zero();
    PxgVec3 staticNormal = pxgVec3Zero();
    PxgVec3 staticResidual = pxgVec3Zero();
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        AvbdSurfSym3 L;
        if (!avbdSurfFactorSym3(H, L, inertia) || !avbdSurfApplySym3(L, g, dp))
        {
            pxgArenaSetU(t.diagnostics + 12u, pxgArenaU(t.diagnostics + 12u) | 0x40u);
            return;
        }
        if (hasStaticPlane)
            avbdSurfSolveStaticContactSym3Wgsl<residualOnly>(t, id, stStart, p, inertia, g, H, L, dp,
                staticNormal, staticResidual, extraStiff, hasStaticResidual);
    }

    if (residualOnly)
    {
        if (hasStaticResidual)
        {
            pxgArenaStVec3(t.supportNormals + id * 12u, staticNormal);
            pxgArenaStVec3(t.residual + id * 12u, staticResidual);
            pxgArenaStVec3(t.snapshot + id * 12u, pxgVec3(extraStiff, 0.0f, 0.0f));
            return;
        }
        PxgVec3 normal = pxgVec3Zero();
        float inward = 0.0f;
        for (uint ref = headRef; ref != PXG_MAX_U32;)
        {
            const uint rBase = t.rows + (ref / 3u) * 176u;
            const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
            const uint isDyn = lean ? 0u : pxgArenaU(rBase + 136u);
            const uint arity = pxgArenaU(rBase + 60u);
            const float gap = (isDyn != 0u || arity != 1u)
                ? (pxgArenaF(rBase + 12u) + pxgDot(avbdSurfDeltaSnapWgsl(t, rBase), rn))
                : (pxgDot(rn, p - pxgArenaLdVec3(rBase + 16u)) - pxgArenaF(rBase + 92u));
            const float load = pxgDot(rn, g);
            if (gap <= guard && load > inward) { normal = rn; inward = load; }
            ref = pxgArenaU(rBase + 96u + (ref % 3u) * 4u);
        }
        if (!lean && t.coupleHeads != 0u && t.couplingRows != 0u)
        {
            for (uint ref = pxgArenaU(t.coupleHeads + id * 4u); ref != PXG_MAX_U32;)
            {
                const uint cBase = t.couplingRows + (ref >> 2u) * 176u;
                const uint flags = pxgArenaU(cBase + 76u);
                if ((flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT))
                {
                    const PxgVec3 n = pxgArenaLdVec3(cBase + 0u);
                    const uint rBody = pxgArenaU(cBase + 60u);
                    PxgVec3 rigidDisp = pxgVec3Zero();
                    if (rBody != 0u && livePoses != 0u)
                    {
                        const uint lpAddr = livePoses + rBody * 32u;
                        rigidDisp = (pxgArenaLdVec3(lpAddr + 0u) + pxgQuatRotate(pxgArenaLdQuat(lpAddr + 16u), pxgArenaLdVec3(cBase + 32u)))
                            - pxgArenaLdVec3(cBase + 48u);
                    }
                    PxgVec3 delta = rigidDisp * -1.0f;
                    const uint arity = pxgArenaU(cBase + 108u);
                    for (uint m = 0u; m < arity; ++m)
                    {
                        const uint mv = pxgArenaU(cBase + 112u + m * 4u);
                        delta = delta + (pxgArenaLdVec3(posArr + mv * 16u) - pxgArenaLdVec3(t.startInvMass + mv * 16u)) * pxgArenaF(cBase + 128u + m * 4u);
                    }
                    const float gap = pxgArenaF(cBase + 12u) + pxgDot(delta, n);
                    const float load = pxgDot(n, g);
                    if (gap <= guard && load > inward) { normal = n; inward = load; }
                }
                ref = pxgArenaU(cBase + 144u + (ref & 3u) * 4u);
            }
        }
        pxgArenaStVec3(t.supportNormals + id * 12u, normal);
        pxgArenaStVec3(t.residual + id * 12u, g - normal * inward);
        pxgArenaStVec3(t.snapshot + id * 12u, pxgVec3(extraStiff, 0.0f, 0.0f));
        return;
    }

    const PxgVec3 cand = avbdSurfAdmissibleRigidWgsl(false, t, posArr, id, p + dp);
    const PxgVec3 nextP = avbdSurfProjectOgcFastWgsl<false, true>(t, posArr, id, cand, p);
    pxgArenaStFloat4(posArr + id * 16u, float4(nextP.x, nextP.y, nextP.z, invMass));
}

[noinline]
void avbdSurfSolveNodeWgsl(
    bool residualOnly, AvbdSurfTableWgsl t, uint posArr, uint id,
    float dt, bool substepped, uint livePoses)
{
    if (residualOnly)
        avbdSurfSolveNodeImplWgsl<true, false>(t, posArr, id, dt, substepped, livePoses);
    else
        avbdSurfSolveNodeImplWgsl<false, false>(t, posArr, id, dt, substepped, livePoses);
}

void avbdSurfSeedWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride)
{
    for (uint i = tid; i < t.count; i += stride)
    {
        const float4 st4 = pxgArenaLdFloat4(t.startInvMass + i * 16u);
        const float guard = pxgArenaF(t.hatPos + i * 16u + 12u);
        const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
        const PxgVec3 p = (st4.w > 0.0f)
            ? avbdSurfProjectOgcFastWgsl<true, false>(t, posArr, i, pxgArenaLdVec3(t.seeds + i * 12u), start)
            : start;
        pxgArenaStFloat4(posArr + i * 16u, float4(p.x, p.y, p.z, st4.w));
        pxgArenaStFloat4(t.snapshot4 + i * 16u, float4(p.x - start.x, p.y - start.y, p.z - start.z, guard));
    }
}

[noinline]
void avbdSurfRestrictBasisWgsl(AvbdSurfTableWgsl t, uint posArr, float dt, AvbdSurfLevelWgsl level, uint i)
{
    (void)posArr;
    PxgVec3 g = pxgVec3Zero();
    const uint beg = pxgArenaU(level.offsets + i * 4u);
    const uint end = pxgArenaU(level.offsets + (i + 1u) * 4u);
    float mass = 0.0f;
    float extraStiff = 0.0f;
    for (uint j = beg; j < end; ++j)
    {
        const uint tv = pxgArenaU(level.terms + j * 8u);
        const float tw = pxgArenaF(level.terms + j * 8u + 4u);
        const float inv = pxgArenaF(t.state + tv * 40u + 36u);
        if (inv > 0.0f)
        {
            g = g + pxgArenaLdVec3(t.residual + tv * 12u) * tw;
            mass += tw / inv;
            extraStiff += pxgArenaF(t.snapshot + tv * 12u) * tw;
        }
    }
    const float dampFactor = 1.0f + max(0.0f, t.elasticDamp / dt);
    const float diag = pxgArenaF(level.diagonal + i * 4u) * dampFactor + extraStiff + mass / (dt * dt);
    pxgArenaStVec3(level.delta + i * 12u, (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero());
}

PxgVec3 avbdSurfProlongBasisPosWgsl(AvbdSurfTableWgsl t, uint posArr, AvbdSurfLevelWgsl level, uint v)
{
    const float4 xf = pxgArenaLdFloat4(posArr + v * 16u);
    const PxgVec3 x = pxgVec3(xf.x, xf.y, xf.z);
    if (xf.w == 0.0f)
        return x;
    const uint bAddr = level.interpolation + v * 32u;
    PxgVec3 delta = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint i = pxgArenaU(bAddr + k * 4u);
        const float w = pxgArenaF(bAddr + 16u + k * 4u);
        delta = delta + pxgArenaLdVec3(level.delta + i * 12u) * w;
    }
    const PxgVec3 normal = pxgArenaLdVec3(t.supportNormals + v * 12u);
    delta = delta - normal * pxgDot(normal, delta);
    const PxgVec3 cand = avbdSurfAdmissibleRigidWgsl(false, t, posArr, v, x + delta);
    return avbdSurfProjectOgcFastWgsl<false, true>(t, posArr, v, cand, x);
}

[noinline]
void avbdSurfBasisPrimalWgsl(
    AvbdSurfTableWgsl t, uint posArr, float dt,
    uint tid, uint stride, uint levelIdx, uint livePoses)
{
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + levelIdx * 72u);
    for (uint v = tid; v < t.count; v += stride)
        avbdSurfSolveNodeWgsl(true, t, posArr, v, dt, false, livePoses);
    pxgStorageGroupBarrier();
    for (uint i = tid; i < level.count; i += stride)
        avbdSurfRestrictBasisWgsl(t, posArr, dt, level, i);
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t.count; v += stride)
        pxgArenaStVec3(t.residual + v * 12u, avbdSurfProlongBasisPosWgsl(t, posArr, level, v));
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t.count; v += stride)
    {
        const float4 xf = pxgArenaLdFloat4(posArr + v * 16u);
        const float4 st = pxgArenaLdFloat4(t.startInvMass + v * 16u);
        const float guard = pxgArenaF(t.hatPos + v * 16u + 12u);
        if (xf.w != 0.0f)
        {
            const PxgVec3 r = pxgArenaLdVec3(t.residual + v * 12u);
            pxgArenaStFloat4(posArr + v * 16u, float4(r.x, r.y, r.z, xf.w));
            pxgArenaStFloat4(t.snapshot4 + v * 16u, float4(r.x - st.x, r.y - st.y, r.z - st.z, guard));
        }
        else
        {
            pxgArenaStFloat4(t.snapshot4 + v * 16u, float4(0.0f, 0.0f, 0.0f, guard));
        }
    }
    pxgStorageGroupBarrier();
}

[noinline]
void avbdSurfRecenterEndPlanesWgsl(AvbdSurfTableWgsl t, uint tid, uint stride)
{
    if (t.disableSelfCollision != 0u || t.featureCount == 0u || t.featureCapacity == 0u)
        return;
    const uint cnt = min(pxgArenaU(t.featureCount), t.featureCapacity);
    for (uint j = tid; j < cnt; j += stride)
    {
        const float4 ng = pxgArenaLdFloat4(t.featNrmGap + j * 16u);
        const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
        const uint4 ia = pxgArenaLdUint4(t.featIdsA + j * 16u);
        const uint4 ib = pxgArenaLdUint4(t.featIdsB + j * 16u);
        const float4 fa = pxgArenaLdFloat4(t.featFlrA + j * 16u);
        const float4 fb = pxgArenaLdFloat4(t.featFlrB + j * 16u);
        const float previous = pxgArenaF(t.planeShift + j * 4u);
        float minA = PXG_MAX_F32;
        float minB = PXG_MAX_F32;
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ia.x * 16u);
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.x - d.w);
        }
        if (ia.w > 1u)
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ia.y * 16u);
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.y - d.w);
        }
        if (ia.w > 2u)
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ia.z * 16u);
            minA = min(minA, pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fa.z - d.w);
        }
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ib.x * 16u);
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.x - d.w);
        }
        if (ib.w > 1u)
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ib.y * 16u);
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.y - d.w);
        }
        if (ib.w > 2u)
        {
            const float4 d = pxgArenaLdFloat4(t.snapshot4 + ib.z * 16u);
            minB = min(minB, -pxgDot(rn, pxgVec3(d.x, d.y, d.z)) - fb.z - d.w);
        }
        pxgArenaSetF(t.planeShift + j * 4u, previous + 0.5f * (max(0.0f, minA - previous) - max(0.0f, minB + previous)));
    }
}

[noinline]
void avbdSurfPrimalWgsl(
    AvbdSurfTableWgsl t, uint posArr, float dt, uint tid, uint stride,
    uint iteration, uint totalIterations, bool substepped, uint livePoses)
{
    if (iteration == 0u)
    {
        for (uint sweep = 0u; sweep < 1u; ++sweep)
        {
            avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
            pxgStorageGroupBarrier();
            for (uint v = tid; v < t.count; v += stride)
            {
                const float4 accepted = pxgArenaLdFloat4(posArr + v * 16u);
                if (accepted.w > 0.0f)
                {
                    const float4 st = pxgArenaLdFloat4(t.startInvMass + v * 16u);
                    const PxgVec3 np = avbdSurfProjectOgcWgsl(true, t, posArr, v,
                        pxgArenaLdVec3(t.seeds + v * 12u), pxgVec3(accepted.x, accepted.y, accepted.z));
                    pxgArenaStFloat4(posArr + v * 16u, float4(np.x, np.y, np.z, accepted.w));
                    pxgArenaStFloat4(t.snapshot4 + v * 16u, float4(np.x - st.x, np.y - st.y, np.z - st.z, pxgArenaF(t.hatPos + v * 16u + 12u)));
                }
            }
            pxgStorageGroupBarrier();
        }
    }
    const bool finalIter = pxgWgUniformB(iteration + 1u >= totalIterations);
    const uint topLvl = pxgWgUniform((t.numLevels > 0u) ? min(t.numLevels - 1u, 4u) : 0u);
    const uint topCount = pxgWgUniform(pxgArenaU(t.levelsBase + topLvl * 72u + 64u));
    const uint numLevels = (topLvl > 1u && topCount < 16u) ? topLvl : (topLvl + 1u);
    if (finalIter)
    {
        avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
        pxgStorageGroupBarrier();
        avbdSurfBasisPrimalWgsl(t, posArr, dt, tid, stride, 0u, livePoses);
    }
    avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
    pxgStorageGroupBarrier();
    const uint numColors = pxgWgUniform(t.colors);
    const bool revColors = pxgWgUniformB((iteration & 1u) != 0u);
    for (uint ci = 0u; ci < numColors; ++ci)
    {
        const uint c = revColors ? (numColors - 1u - ci) : ci;
        const uint cBeg = pxgArenaU(t.colorEnds + c * 4u);
        const uint cEnd = pxgArenaU(t.colorEnds + (c + 1u) * 4u);
        for (uint j = cBeg + tid; j < cEnd; j += stride)
            avbdSurfSolveNodeWgsl(false, t, posArr, pxgArenaU(t.order + j * 4u), dt, substepped, livePoses);
        pxgStorageGroupBarrier();
        for (uint j = cBeg + tid; j < cEnd; j += stride)
        {
            const uint id = pxgArenaU(t.order + j * 4u);
            const float4 pf = pxgArenaLdFloat4(posArr + id * 16u);
            const float4 st = pxgArenaLdFloat4(t.startInvMass + id * 16u);
            pxgArenaStFloat4(t.snapshot4 + id * 16u, float4(pf.x - st.x, pf.y - st.y, pf.z - st.z, pxgArenaF(t.hatPos + id * 16u + 12u)));
        }
        pxgStorageGroupBarrier();
    }
    avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
    if (!finalIter)
    {
        pxgStorageGroupBarrier();
        const uint lvlIdx = pxgWgUniform(iteration % numLevels);
        avbdSurfBasisPrimalWgsl(t, posArr, dt, tid, stride, lvlIdx, livePoses);
        avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
    }
}

[noinline]
void avbdSurfDualExWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride, float dynGrow, uint flags)
{
    const bool doOgcDual = (flags & 1u) != 0u;
    const bool doRecenter = (flags & 2u) != 0u;
    if (doOgcDual && t.disableSelfCollision == 0u && t.forceFeatCount != 0u && t.featureCapacity > 0u)
    {
        const uint ffCount = min(pxgArenaU(t.forceFeatCount), t.featureCapacity);
        for (uint i = tid; i < ffCount; i += stride)
        {
            const uint fb = t.forceFeats + i * 80u;
            const float4 ng = pxgArenaLdFloat4(fb + 0u);
            const float4 waR = pxgArenaLdFloat4(fb + 16u);
            const float4 wbD = pxgArenaLdFloat4(fb + 32u);
            const uint4 id0 = pxgArenaLdUint4(fb + 48u);
            const uint4 id1 = pxgArenaLdUint4(fb + 64u);
            const PxgVec3 rn = pxgVec3(ng.x, ng.y, ng.z);
            PxgVec3 disp = pxgVec3Zero();
            if (waR.x != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id0.x * 16u) * waR.x;
            if (waR.y != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id0.y * 16u) * waR.y;
            if (waR.z != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id0.z * 16u) * waR.z;
            if (wbD.x != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id0.w * 16u) * wbD.x;
            if (wbD.y != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id1.x * 16u) * wbD.y;
            if (wbD.z != 0.0f) disp = disp + pxgArenaLdVec3(t.snapshot4 + id1.y * 16u) * wbD.z;
            const float gap = ng.w + pxgDot(rn, disp);
            pxgArenaSetF(fb + 44u, -avbdSurfOgcNormalResolvent(-wbD.w - waR.w * gap, waR.w, t.ogcSep, waR.w));
        }
    }
    if (doRecenter)
        avbdSurfRecenterEndPlanesWgsl(t, tid, stride);
    const uint rCount = min(pxgArenaU(t.nrRows), t.capacity);
    for (uint i = tid; i < rCount; i += stride)
    {
        const uint rBase = t.rows + i * 176u;
        if (pxgArenaU(rBase + 60u) == 0u || pxgArenaU(rBase + 172u) != t.slot) continue;
        const float rho = pxgArenaF(rBase + 88u);
        PxgVec3 force;
        float sn, stVal;
        avbdSurfForce(pxgArenaLdVec3(rBase + 0u), pxgArenaF(rBase + 12u), rho,
            pxgArenaLdVec3(rBase + 64u), pxgArenaF(rBase + 44u),
            avbdSurfDeltaSnapWgsl(t, rBase), force, sn, stVal);
        pxgArenaStVec3(rBase + 64u, force);
        if (pxgArenaU(rBase + 136u) != 0u && sn > 0.0f)
            pxgArenaSetF(rBase + 88u, min(rho * dynGrow, AVBD_CONTACT_PENALTY_MAX));
    }
    if (t.attachRows != 0u && t.attachCount > 0u)
    {
        for (uint i = tid; i < t.attachCount; i += stride)
        {
            const uint aBase = t.attachRows + i * 96u;
            const uint arity = pxgArenaU(aBase + 12u);
            const float rho = pxgArenaF(aBase + 60u);
            if (arity == 0u || !(rho > 0.0f)) continue;
            const PxgVec3 wts = pxgArenaLdVec3(aBase + 32u);
            PxgVec3 xc = pxgVec3Zero();
            for (uint m = 0u; m < arity; ++m)
            {
                const float4 pm = pxgArenaLdFloat4(posArr + pxgArenaU(aBase + m * 4u) * 16u);
                xc = xc + pxgVec3(pm.x, pm.y, pm.z) * avbdSurfVec3Comp(wts, m);
            }
            pxgArenaStVec3(aBase + 80u, pxgArenaLdVec3(aBase + 80u) + (xc - pxgArenaLdVec3(aBase + 64u)) * rho);
            pxgArenaSetF(aBase + 60u, min(rho * 2.0f, AVBD_CONTACT_PENALTY_MAX));
        }
    }
}

void avbdSurfDualWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride, float dynGrow)
{
    avbdSurfDualExWgsl(t, posArr, tid, stride, dynGrow, 1u);
}

[noinline]
[noinline]
void avbdSurfPublishWgsl(AvbdSurfTableWgsl t, AvbdSurfClothWgsl fc, float dt, uint tid, uint stride, float fullDt)
{
    const bool failed = (pxgArenaU(t.diagnostics + 12u) != 0u);
    for (uint i = tid; i < t.count; i += stride)
    {
        const uint stAddr = t.state + i * 40u;
        if (failed)
        {
            const PxgVec3 fs = pxgArenaLdVec3(stAddr + 24u);
            const float im = pxgArenaF(stAddr + 36u);
            const float4 fs4 = float4(fs.x, fs.y, fs.z, im);
            pxgArenaStFloat4(fc.positionInvMass + i * 16u, fs4);
            pxgArenaStFloat4(fc.velocityInvMass + i * 16u, float4(0.0f, 0.0f, 0.0f, im));
            pxgArenaStFloat4(fc.accumDeltaPos + i * 16u, float4(0.0f, 0.0f, 0.0f, im));
            pxgArenaStFloat4(fc.prevPosInContactOffset + i * 16u, fs4);
            continue;
        }
        const float4 x = pxgArenaLdFloat4(fc.positionInvMass + i * 16u);
        const PxgVec3 xv = pxgVec3(x.x, x.y, x.z);
        const PxgVec3 dSub = xv - pxgArenaLdVec3(stAddr + 0u);
        const PxgVec3 dFrame = xv - pxgArenaLdVec3(stAddr + 24u);
        PxgVec3 vel = dSub * (1.0f / dt);
        if (fullDt > dt)
        {
            const PxgVec3 frameVel = dFrame * (1.0f / fullDt);
            PxgVec3 avgVel = frameVel;
            const float gSq = pxgDot(t.gravity, t.gravity);
            if (gSq > 0.0f)
            {
                const float gMag = sqrt(gSq);
                const PxgVec3 gDir = t.gravity * (1.0f / gMag);
                const float vFall = pxgDot(frameVel, gDir);
                if (vFall > 0.0f)
                {
                    const float maxRamp = 0.5f * (fullDt - dt) * gMag;
                    const float rampRatio = (fullDt - dt) / (fullDt + dt);
                    avgVel = avgVel + gDir * min(maxRamp, rampRatio * vFall);
                }
            }
            const float avgSq = pxgDot(avgVel, avgVel);
            const float velSq = pxgDot(vel, vel);
            if (avgSq < velSq && velSq > 0.0f)
                vel = vel * sqrt(avgSq / velSq);
            const float settleTol = fc.settlingThreshold * fullDt;
            if (settleTol > 0.0f && pxgDot(dFrame, dFrame) < settleTol * settleTol)
                vel = vel * (1.0f - min(1.0f, fc.settlingDamping * fullDt));
        }
        if (x.w > 0.0f && t.maxLinearVelocity > 0.0f && t.maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vel, vel);
            const float limSq = t.maxLinearVelocity * t.maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vel = vel * (t.maxLinearVelocity * rsqrt(vSq));
        }
        pxgArenaStFloat4(fc.velocityInvMass + i * 16u, float4(vel.x, vel.y, vel.z, x.w));
        pxgArenaStFloat4(fc.accumDeltaPos + i * 16u, float4(dFrame.x, dFrame.y, dFrame.z, x.w));
        pxgArenaStFloat4(fc.prevPosInContactOffset + i * 16u, x);
    }
}

[noinline]
void avbdSurfBeginSubstepStandaloneWgsl(
    AvbdSurfTableWgsl t, AvbdSurfClothWgsl fc,
    uint s, uint substeps, float dt, float h, uint tid, uint stride)
{
    const float dampFull = 1.0f - min(1.0f, t.linearDamping * dt);
    const float dampSub = 1.0f - min(1.0f, t.linearDamping * h);
    for (uint i = tid; i < t.count; i += stride)
    {
        const uint stAddr = t.state + i * 40u;
        const float invM = pxgArenaF(stAddr + 36u);
        PxgVec3 start;
        PxgVec3 hat;
        if (s == 0u)
        {
            start = pxgArenaLdVec3(stAddr + 24u);
            const float4 vf = pxgArenaLdFloat4(fc.velocityInvMass + i * 16u);
            const PxgVec3 vIn = pxgVec3(vf.x, vf.y, vf.z);
            const PxgVec3 v0 = (dampFull > 1.0e-6f) ? (vIn * (1.0f / dampFull) - t.gravity * dt) : pxgVec3Zero();
            hat = (invM > 0.0f) ? (start + (v0 + t.gravity * h) * (dampSub * h)) : start;
        }
        else
        {
            const float4 pf = pxgArenaLdFloat4(fc.positionInvMass + i * 16u);
            start = pxgVec3(pf.x, pf.y, pf.z);
            const PxgVec3 vSub = (start - pxgArenaLdVec3(stAddr + 0u)) * (1.0f / h);
            hat = (invM > 0.0f) ? (start + (vSub + t.gravity * h) * (dampSub * h)) : start;
        }
        const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
        pxgArenaStVec3(stAddr + 0u, start);
        pxgArenaStVec3(stAddr + 12u, hat);
        pxgArenaStFloat4(t.startInvMass + i * 16u, float4(start.x, start.y, start.z, invM));
        pxgArenaStFloat4(t.hatPos + i * 16u, float4(hat.x, hat.y, hat.z, guard));
        pxgArenaStFloat4(t.snapshot4 + i * 16u, float4(0.0f, 0.0f, 0.0f, guard));
        avbdSurfElasticSeedWgsl(t, fc.positionInvMass, i);
    }
    pxgStorageGroupBarrier();

    const uint n = min(pxgArenaU(t.nrRows), t.capacity);
    const float invSub = 1.0f / float(substeps);
    for (uint i = tid; i < n; i += stride)
    {
        const uint rBase = t.rows + i * 176u;
        const uint arity = pxgArenaU(rBase + 60u);
        if (arity == 0u || pxgArenaU(rBase + 172u) != t.slot) continue;
        PxgVec3 endPt = pxgArenaLdVec3(rBase + 16u);
        PxgVec3 travel = pxgArenaLdVec3(rBase + 76u);
        if (pxgArenaU(rBase + 28u) != 0u)
        {
            if (s == 0u)
            {
                endPt = endPt - travel;
                travel = travel * invSub;
                pxgArenaStVec3(rBase + 76u, travel);
            }
            endPt = endPt + travel;
            pxgArenaStVec3(rBase + 16u, endPt);
        }
        float w = pxgArenaF(rBase + 152u);
        PxgVec3 trial = travel * -1.0f;
        const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
        for (uint k = 0u; k < arity; ++k)
        {
            const uint v = pxgArenaU(rBase + 48u + k * 4u);
            const uint stAddr = t.state + v * 40u;
            const float wk = avbdSurfVec3Comp(wts, k);
            w += wk * wk * pxgArenaF(stAddr + 36u);
            trial = trial + (pxgArenaLdVec3(stAddr + 12u) - pxgArenaLdVec3(stAddr + 0u)) * wk;
        }
        if (w > 0.0f)
        {
            const float invWH2 = 1.0f / (w * h * h);
            const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
            pxgArenaSetF(rBase + 88u, AVBD_CONTACT_CONDITIONING * invWH2);
            const float gap = pxgArenaF(rBase + 12u) + pxgDot(trial, rn);
            pxgArenaStVec3(rBase + 64u, rn * (min(0.0f, gap) * invWH2));
        }
        pxgArenaStVec3(rBase + 108u, pxgVec3Zero());
        pxgArenaSetF(rBase + 120u, 0.0f);
    }
    pxgStorageGroupBarrier();
}

void avbdSurfEndSubstepStandaloneWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride)
{
    const uint n = min(pxgArenaU(t.nrRows), t.capacity);
    for (uint i = tid; i < n; i += stride)
    {
        const uint rBase = t.rows + i * 176u;
        if (pxgArenaU(rBase + 60u) == 0u || pxgArenaU(rBase + 172u) != t.slot) continue;
        const float gap = pxgArenaF(rBase + 12u) + pxgDot(avbdSurfDeltaWgsl(t, rBase, posArr), pxgArenaLdVec3(rBase + 0u));
        pxgArenaSetF(rBase + 12u, gap);
    }
    pxgStorageGroupBarrier();
}

// ---------------------------------------------------------------------------
// 9 Surface / FEM-FEM Kernels (WGSL)
// ---------------------------------------------------------------------------

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceBeginAllLaunch(
    uint tables,
    uint nbTables,
    uint cloths,
    uint sharedDesc,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint a = gid.y;
    if (a >= nbTables) return;
    const AvbdSurfTableWgsl t = avbdSurfLdTableWgsl(tables + a * AVBD_SURF_TABLE_STRIDE);
    const AvbdSurfClothWgsl fc = avbdSurfLdClothWgsl(cloths, t.slot);
    const float dt = pxgArenaF(sharedDesc + 76u);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u)
    {
        if (t.diagnostics != 0u) pxgArenaSetU(t.diagnostics + 12u, 0u);
        if (t.dynamicCount != 0u) pxgArenaSetU(t.dynamicCount, 0u);
        if (t.femAttachCount != 0u) pxgArenaSetU(t.femAttachCount, 0u);
        if (t.solvedStandalone != 0u) pxgArenaSetU(t.solvedStandalone, 0u);
    }
    for (uint i = tid; i < t.count; i += stride)
    {
        const float4 x = pxgArenaLdFloat4(fc.positionInvMass + i * 16u);
        const PxgVec3 start = pxgVec3(x.x, x.y, x.z);
        const float4 vf = pxgArenaLdFloat4(fc.velocityInvMass + i * 16u);
        PxgVec3 vPred = pxgVec3(vf.x, vf.y, vf.z);
        if (x.w > 0.0f && t.maxLinearVelocity > 0.0f && t.maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vPred, vPred);
            const float limSq = t.maxLinearVelocity * t.maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vPred = vPred * (t.maxLinearVelocity * rsqrt(vSq));
        }
        const uint stAddr = t.state + i * 40u;
        const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
        const PxgVec3 hat = (x.w > 0.0f) ? (start + vPred * dt) : start;
        pxgArenaStVec3(stAddr + 0u, start);
        pxgArenaStVec3(stAddr + 12u, hat);
        pxgArenaStVec3(stAddr + 24u, start);
        pxgArenaSetF(stAddr + 36u, x.w);
        pxgArenaStFloat4(t.startInvMass + i * 16u, float4(start.x, start.y, start.z, x.w));
        pxgArenaStFloat4(t.hatPos + i * 16u, float4(hat.x, hat.y, hat.z, guard));
        pxgArenaStFloat4(t.snapshot4 + i * 16u, float4(0.0f, 0.0f, 0.0f, guard));
        pxgArenaSetU(t.heads + i * 4u, PXG_MAX_U32);
        if (t.attachHeads != 0u) pxgArenaSetU(t.attachHeads + i * 4u, PXG_MAX_U32);
        if (t.coupleHeads != 0u) pxgArenaSetU(t.coupleHeads + i * 4u, PXG_MAX_U32);
        if (t.femAttachHeads != 0u) pxgArenaSetU(t.femAttachHeads + i * 4u, PXG_MAX_U32);
        avbdSurfElasticSeedWgsl(t, fc.positionInvMass, i);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceCompileAllLaunch(
    uint cloths, uint clothSlots, uint countPtr, uint capacity,
    uint infos, uint points, uint normals,
    uint barycentrics, uint solverIndices, uint solverBodies,
    uint rows, uint tables, uint slotToActive, uint nbActiveCloths,
    uint sharedDesc,
    uint rigidMaterials, uint rigidMaterialCount,
    uint clothMaterials, uint clothMaterialCount,
    uint rawAttachments, uint activeAttachments, uint numAttachments,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const float dt = iter.dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    const uint size = (countPtr != 0u) ? pxgArenaU(countPtr) : 0u;
    if (size > capacity)
    {
        if (tid == 0u && nbActiveCloths > 0u)
        {
            const uint diag0 = pxgArenaU(tables + 80u);
            pxgArenaAtomicAddU(diag0 + 12u, 1u);
        }
        return;
    }

    for (uint i = tid; i < size; i += stride)
    {
        const uint rOutBase = rows + i * 176u;
        pxgArenaSetU(rOutBase + 60u, 0u);
        const uint infoAddr = infos + i * 16u;
        const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(infoAddr + 0u);
        const uint pairInd1 = pxgArenaU(infoAddr + 8u);
        const uint rigidMaterialId = pxgArenaU(infoAddr + 12u) & 0x7FFFFFFFu;
        const uint slot = pairInd1 >> 20u;
        const uint element = pairInd1 & AVBD_SURF_MAX_TRI_ID;
        if (slot >= clothSlots) continue;
        const uint actIdx = pxgArenaU(slotToActive + slot * 4u);
        if (actIdx >= nbActiveCloths) continue;
        const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tables + actIdx * AVBD_SURF_TABLE_STRIDE);
        if (element == AVBD_SURF_MAX_TRI_ID)
        {
            pxgArenaAtomicAddU(table.diagnostics + 8u, 1u);
            continue;
        }
        const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, slot);
        const float4 b = pxgArenaLdFloat4(barycentrics + i * 16u);
        const float4 n = pxgArenaLdFloat4(normals + i * 16u);
        const float4 p = pxgArenaLdFloat4(points + i * 16u);

        uint rb = 0u;
        if (avbdNodeIsArtiWgsl(node))
        {
            if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
            {
                pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                continue;
            }
            const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
            const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(node) * 224u + 176u);
            if (artiRemapId >= iter.totalArticulationCapacity)
            {
                pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                continue;
            }
            const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
            if (base == 0xFFFFFFFFu)
            {
                pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                continue;
            }
            rb = base + avbdNodeArtiLinkIdWgsl(node);
        }
        else if (!avbdNodeIsStaticWgsl(node))
        {
            rb = pxgArenaU(solverIndices + avbdNodeIdWgsl(node) * 4u);
        }

        const PxgVec3 worldN = pxgVec3(n.x, n.y, n.z);
        const PxgVec3 worldP = pxgVec3(p.x, p.y, p.z);
        const float gap = n.w - p.w;
        if (rb >= solverBodies || !avbdVolIsNormalized(worldN) || !avbdIsFiniteV3(worldP) || !avbdIsFiniteF(gap))
        {
            pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
            continue;
        }

        uint arity = 0u;
        uint verts[3] = { 0u, 0u, 0u };
        PxgVec3 wts = pxgVec3Zero();
        if (b.w != 0.0f && element < cloth.nbVerts)
        {
            arity = 1u;
            verts[0] = element;
            wts = pxgVec3(1.0f, 0.0f, 0.0f);
        }
        else if (b.w == 0.0f && element < cloth.nbTriangles)
        {
            const uint4 v = pxgArenaLdUint4(cloth.triVertIndices + element * 16u);
            arity = 3u;
            verts[0] = v.x; verts[1] = v.y; verts[2] = v.z;
            wts = pxgVec3(b.x, b.y, b.z);
            if (max(v.x, max(v.y, v.z)) >= cloth.nbVerts || !avbdIsFiniteV3(wts) ||
                abs(b.x + b.y + b.z - 1.0f) > 1.0e-4f)
                arity = 0u;
        }
        if (arity == 0u)
        {
            pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
            continue;
        }

        const uint clothMatId = (arity == 3u) ? pxgArenaLdU16(cloth.materialIndices + element * 2u) : 0u;
        if (rigidMaterialId >= rigidMaterialCount || (arity == 3u && clothMatId >= clothMaterialCount))
        {
            pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
            continue;
        }
        const uint rMatAddr = rigidMaterials + rigidMaterialId * 24u;
        const float rFric = pxgArenaF(rMatAddr + 0u);
        const uint fricMode = pxgArenaLdU8(rMatAddr + 18u);
        const float clothFric = (arity == 1u)
            ? pxgArenaF(cloth.dynamicFrictions + element * 4u)
            : pxgArenaF(clothMaterials + clothMatId * 32u + 8u);
        const float friction = avbdVolCombineFriction(rFric, clothFric, fricMode);

        const PxgVec3 s0 = pxgArenaLdVec3(table.state + verts[0] * 40u);
        PxgVec3 anchor = s0;
        for (uint k = 1u; k < arity; ++k)
            anchor = anchor + (pxgArenaLdVec3(table.state + verts[k] * 40u) - s0) * avbdSurfVec3Comp(wts, k);

        const uint bcBase = iter.bodiesCold + rb * 112u;
        const PxgTransform bcStart = pxgArenaLdTransform(bcBase + 0u);
        const PxgVec3 bcInvI = pxgArenaLdVec3(bcBase + 60u);
        const float bcInvM = pxgArenaF(bcBase + 40u);
        const uint bcIsDyn = pxgArenaU(bcBase + 96u);
        const bool isDyn = (rb != 0u) && (bcIsDyn != 0u);

        if (isDyn)
        {
            if (iter.softCouplingRows == 0u || iter.softCouplingCounters == 0u || table.coupleHeads == 0u)
            {
                pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                continue;
            }
            const uint lpBase = iter.livePoses + rb * 32u;
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            if (arity == 1u && gap > 0.0f && n.w > 0.0f)
            {
                const PxgVec3 localP = pxgQuatRotateInv(bcStart.q, worldP - bcStart.p);
                const PxgVec3 rigidTravel = (lpP + pxgQuatRotate(lpQ, localP)) - worldP;
                const PxgVec3 relTravel = (pxgArenaLdVec3(table.state + element * 40u + 12u) - anchor) - rigidTravel;
                if (avbdSurfRedundantVertexWgsl(table, element, worldN, worldP, relTravel))
                    continue;
            }
            const PxgVec3 localA = pxgQuatRotateInv(bcStart.q, anchor - bcStart.p);
            const PxgVec3 localN = pxgQuatRotateInv(bcStart.q, worldN);
            const PxgVec3 rigidAnchorDisp = (lpP + pxgQuatRotate(lpQ, localA)) - anchor;
            const PxgVec3 rW = anchor - bcStart.p;
            const PxgVec3 rn = pxgQuatRotateInv(bcStart.q, pxgCross(rW, worldN));
            const float rigidMob = bcInvM +
                rn.x * rn.x * bcInvI.x + rn.y * rn.y * bcInvI.y + rn.z * rn.z * bcInvI.z;
            float femMob = 0.0f;
            float femComp = 0.0f;
            PxgVec3 femDisp = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                const uint stAddr = table.state + verts[k] * 40u;
                const float im = pxgArenaF(stAddr + 36u);
                const float wk = avbdSurfVec3Comp(wts, k);
                const float w2 = wk * wk;
                femMob += w2 * im;
                const float kEl = (table.vertStiff != 0u) ? pxgArenaF(table.vertStiff + verts[k] * 4u) : 0.0f;
                const float denom = invDt2 + im * kEl;
                if (im > 0.0f && denom > 1.0e-12f)
                    femComp += w2 * (im / denom);
                femDisp = femDisp + (pxgArenaLdVec3(stAddr + 12u) - pxgArenaLdVec3(stAddr + 0u)) * wk;
            }
            const bool isClosing = (gap + pxgDot(femDisp - rigidAnchorDisp, worldN)) <= 0.0f;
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

            const uint cBase = iter.softCouplingRows + rIdx * 176u;
            pxgArenaStVec3(cBase + 0u, worldN);
            pxgArenaSetF(cBase + 12u, gap);
            pxgArenaStVec3(cBase + 16u, localN);
            pxgArenaSetF(cBase + 28u, friction);
            pxgArenaStVec3(cBase + 32u, localA);
            pxgArenaSetF(cBase + 44u, min(max(4.0f * kEff, AVBD_CONTACT_CONDITIONING * invDt2 / wTot), AVBD_CONTACT_PENALTY_MAX));
            pxgArenaStVec3(cBase + 48u, anchor);
            pxgArenaSetU(cBase + 60u, rb);
            pxgArenaStVec3(cBase + 64u, pxgVec3Zero());
            pxgArenaSetU(cBase + 76u, AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT | AVBD_COUPLE_DYNAMIC_RB |
                (isClosing ? AVBD_COUPLE_CLOSING : 0u));
            pxgArenaStVec3(cBase + 80u, anchor);
            pxgArenaSetU(cBase + 92u, slot);
            pxgArenaStVec3(cBase + 96u, anchor);
            pxgArenaSetU(cBase + 108u, arity);
            for (uint k = 0u; k < 4u; ++k)
            {
                pxgArenaSetU(cBase + 112u + k * 4u, (k < arity) ? verts[k] : 0u);
                pxgArenaSetF(cBase + 128u + k * 4u, (k < arity) ? avbdSurfVec3Comp(wts, k) : 0.0f);
                pxgArenaSetU(cBase + 144u + k * 4u, PXG_MAX_U32);
            }
            pxgArenaSetF(cBase + 160u, rigidMob);
            pxgArenaSetF(cBase + 164u, femMob);
            pxgArenaSetU(cBase + 168u, i);
            pxgArenaSetF(cBase + 172u, min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX));
            for (uint k = 0u; k < arity; ++k)
                pxgArenaSetU(cBase + 144u + k * 4u, pxgArenaAtomicExchangeU(table.coupleHeads + verts[k] * 4u, (rIdx << 2u) | k));
            pxgArenaAtomicAddU(iter.softCouplingCounts + rb * 4u, 1u);
            if (table.dynamicCount != 0u)
                pxgArenaAtomicAddU(table.dynamicCount, 1u);
            pxgArenaAtomicAddU(table.diagnostics + ((arity == 1u) ? 0u : 4u), 1u);
            continue;
        }

        // Static / kinematic rigid contact -> SurfaceRigidRow
        PxgVec3 rNorm = worldN;
        PxgVec3 rEnd = anchor - worldN * n.w;
        PxgVec3 rTravel = pxgVec3Zero();
        uint halfSpace = 1u;
        if (arity == 3u)
        {
            const float tol = 1.0e-3f * (1.0f + avbdSurfVec3AbsMax(anchor));
            for (uint k = 0u; k < 3u; ++k)
                if (pxgDot(worldN, pxgArenaLdVec3(table.state + verts[k] * 40u) - anchor) < -tol)
                    halfSpace = 0u;
        }
        if (rb != 0u)
        {
            const uint lpBase = iter.livePoses + rb * 32u;
            const PxgVec3 lpP = pxgArenaLdVec3(lpBase + 0u);
            const PxgQuat lpQ = pxgArenaLdQuat(lpBase + 16u);
            const PxgVec3 localA = pxgQuatRotateInv(bcStart.q, anchor - bcStart.p);
            const PxgVec3 localE = pxgQuatRotateInv(bcStart.q, rEnd - bcStart.p);
            rTravel = lpP + pxgQuatRotate(lpQ, localA) - anchor;
            rEnd = lpP + pxgQuatRotate(lpQ, localE);
            rNorm = pxgQuatRotate(lpQ, pxgQuatRotateInv(bcStart.q, worldN));
        }

        float w = 0.0f;
        PxgVec3 trial = rTravel * -1.0f;
        for (uint k = 0u; k < arity; ++k)
        {
            const uint stAddr = table.state + verts[k] * 40u;
            const float wk = avbdSurfVec3Comp(wts, k);
            w += wk * wk * pxgArenaF(stAddr + 36u);
            trial = trial + (pxgArenaLdVec3(stAddr + 12u) - pxgArenaLdVec3(stAddr + 0u)) * wk;
        }
        if (!(w > 0.0f)) continue;
        const float invWDt2 = 1.0f / (w * dt * dt);
        const float seedGap = gap + pxgDot(trial, rNorm);

        pxgArenaStVec3(rOutBase + 0u, rNorm);
        pxgArenaSetF(rOutBase + 12u, gap);
        pxgArenaStVec3(rOutBase + 16u, rEnd);
        pxgArenaSetU(rOutBase + 28u, rb);
        pxgArenaStVec3(rOutBase + 32u, wts);
        pxgArenaSetF(rOutBase + 44u, friction);
        pxgArenaSetU(rOutBase + 48u, verts[0]);
        pxgArenaSetU(rOutBase + 52u, verts[1]);
        pxgArenaSetU(rOutBase + 56u, verts[2]);
        pxgArenaSetU(rOutBase + 60u, arity);
        pxgArenaStVec3(rOutBase + 64u, rNorm * (min(0.0f, seedGap) * invWDt2));
        pxgArenaStVec3(rOutBase + 76u, rTravel);
        pxgArenaSetF(rOutBase + 88u, AVBD_CONTACT_CONDITIONING * invWDt2);
        pxgArenaSetF(rOutBase + 92u, p.w);
        pxgArenaStVec3(rOutBase + 108u, pxgVec3Zero());
        pxgArenaSetF(rOutBase + 120u, 0.0f);
        pxgArenaStVec3(rOutBase + 124u, pxgVec3Zero());
        pxgArenaSetU(rOutBase + 136u, 0u);
        pxgArenaStVec3(rOutBase + 140u, pxgVec3Zero());
        pxgArenaSetF(rOutBase + 152u, 0.0f);
        pxgArenaStVec3(rOutBase + 156u, worldN);
        pxgArenaSetU(rOutBase + 168u, halfSpace);
        pxgArenaSetU(rOutBase + 172u, slot);
        for (uint k = 0u; k < arity; ++k)
            pxgArenaSetU(rOutBase + 96u + k * 4u, pxgArenaAtomicExchangeU(table.heads + verts[k] * 4u, i * 3u + k));
        for (uint k = arity; k < 3u; ++k)
            pxgArenaSetU(rOutBase + 96u + k * 4u, PXG_MAX_U32);
        pxgArenaAtomicAddU(table.diagnostics + ((arity == 1u) ? 0u : 4u), 1u);
    }

    // Rigid-cloth attachments -> softCouplingRows
    if (rawAttachments != 0u && activeAttachments != 0u && numAttachments > 0u &&
        iter.softCouplingRows != 0u && iter.softCouplingCounters != 0u)
    {
        for (uint a = tid; a < numAttachments; a += stride)
        {
            const uint attBase = rawAttachments + pxgArenaU(activeAttachments + a * 4u) * 64u;
            const PxgNodeIndexWgsl node = pxgArenaLdNodeIndexWgsl(attBase + 0u);
            const uint elemId = pxgArenaU(attBase + 8u);
            const PxgVec3 localPose0 = pxgArenaLdVec3(attBase + 32u);
            const float4 baryOrType1 = pxgArenaLdFloat4(attBase + 48u);
            const uint slot = elemId >> 20u;
            const uint elemIdx = elemId & AVBD_SURF_MAX_TRI_ID;
            if (slot >= clothSlots) continue;
            const uint actIdx = pxgArenaU(slotToActive + slot * 4u);
            if (actIdx >= nbActiveCloths) continue;
            const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tables + actIdx * AVBD_SURF_TABLE_STRIDE);
            if (table.coupleHeads == 0u) continue;
            const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, slot);

            uint rb = 0u;
            if (avbdNodeIsArtiWgsl(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
                {
                    pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                    continue;
                }
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(node) * 224u + 176u);
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? pxgArenaU(iter.artiLinkBase + artiRemapId * 4u) : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                    continue;
                }
                rb = base + avbdNodeArtiLinkIdWgsl(node);
            }
            else if (!avbdNodeIsStaticWgsl(node))
            {
                rb = pxgArenaU(solverIndices + avbdNodeIdWgsl(node) * 4u);
            }
            if (rb >= solverBodies)
            {
                pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                continue;
            }

            uint arity = 0u;
            uint verts[3] = { 0u, 0u, 0u };
            PxgVec3 wts = pxgVec3Zero();
            if (avbdSurfIsVertexType(baryOrType1))
            {
                if (elemIdx >= cloth.nbVerts)
                {
                    pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                    continue;
                }
                arity = 1u; verts[0] = elemIdx; wts = pxgVec3(1.0f, 0.0f, 0.0f);
            }
            else
            {
                if (elemIdx >= cloth.nbTriangles)
                {
                    pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                    continue;
                }
                const uint4 tri = pxgArenaLdUint4(cloth.triVertIndices + elemIdx * 16u);
                if (max(tri.x, max(tri.y, tri.z)) >= cloth.nbVerts)
                {
                    pxgArenaAtomicOr(table.diagnostics + 12u, 0x100u);
                    continue;
                }
                arity = 3u; verts[0] = tri.x; verts[1] = tri.y; verts[2] = tri.z;
                wts = pxgVec3(baryOrType1.x, baryOrType1.y, baryOrType1.z);
            }

            float femMob = 0.0f;
            PxgVec3 femStart = pxgVec3Zero();
            for (uint k = 0u; k < arity; ++k)
            {
                const uint stAddr = table.state + verts[k] * 40u;
                const float wk = avbdSurfVec3Comp(wts, k);
                femMob += wk * wk * pxgArenaF(stAddr + 36u);
                femStart = femStart + pxgArenaLdVec3(stAddr + 0u) * wk;
            }

            bool isDyn = false;
            float rigidMob = 0.0f;
            PxgVec3 startAnchor = localPose0;
            if (rb != 0u)
            {
                const uint bcBase = iter.bodiesCold + rb * 112u;
                const PxgTransform bcStart = pxgArenaLdTransform(bcBase + 0u);
                startAnchor = bcStart.p + pxgQuatRotate(bcStart.q, localPose0);
                if (pxgArenaU(bcBase + 96u) != 0u)
                {
                    isDyn = true;
                    const PxgQuat lpQ = pxgArenaLdQuat(iter.livePoses + rb * 32u + 16u);
                    const PxgVec3 rArm = pxgQuatRotate(lpQ, localPose0);
                    const PxgVec3 bcInvI = pxgArenaLdVec3(bcBase + 60u);
                    const float maxInvI = max(bcInvI.x, max(bcInvI.y, bcInvI.z));
                    rigidMob = pxgArenaF(bcBase + 40u) + pxgDot(rArm, rArm) * maxInvI;
                }
            }

            const float wTot = femMob + rigidMob;
            if (!(wTot > 1.0e-12f)) continue;

            const uint rIdx = pxgArenaAtomicAddU(iter.softCouplingCounters + 0u, 1u);
            if (rIdx >= iter.softCouplingCapacity)
            {
                pxgArenaAtomicOr(iter.softCouplingCounters + 12u, 1u);
                if (iter.overflowReport != 0u)
                    pxgArenaAtomicOr(iter.overflowReport, 2u);
                continue;
            }

            const uint cBase = iter.softCouplingRows + rIdx * 176u;
            pxgArenaStVec3(cBase + 0u, pxgVec3Zero());
            pxgArenaSetF(cBase + 12u, 0.0f);
            pxgArenaStVec3(cBase + 16u, pxgVec3Zero());
            pxgArenaSetF(cBase + 28u, 0.0f);
            pxgArenaStVec3(cBase + 32u, localPose0);
            pxgArenaSetF(cBase + 44u, min(8.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX));
            pxgArenaStVec3(cBase + 48u, startAnchor);
            pxgArenaSetU(cBase + 60u, rb);
            pxgArenaStVec3(cBase + 64u, pxgVec3Zero());
            pxgArenaSetU(cBase + 76u, AVBD_COUPLE_ACTIVE | (isDyn ? AVBD_COUPLE_DYNAMIC_RB : 0u));
            pxgArenaStVec3(cBase + 80u, femStart);
            pxgArenaSetU(cBase + 92u, slot);
            pxgArenaStVec3(cBase + 96u, femStart);
            pxgArenaSetU(cBase + 108u, arity);
            for (uint k = 0u; k < 4u; ++k)
            {
                pxgArenaSetU(cBase + 112u + k * 4u, (k < arity) ? verts[k] : 0u);
                pxgArenaSetF(cBase + 128u + k * 4u, (k < arity) ? avbdSurfVec3Comp(wts, k) : 0.0f);
                pxgArenaSetU(cBase + 144u + k * 4u, PXG_MAX_U32);
            }
            pxgArenaSetF(cBase + 160u, rigidMob);
            pxgArenaSetF(cBase + 164u, femMob);
            pxgArenaSetU(cBase + 168u, a);
            pxgArenaSetF(cBase + 172u, 0.0f);
            for (uint k = 0u; k < arity; ++k)
                pxgArenaSetU(cBase + 144u + k * 4u, pxgArenaAtomicExchangeU(table.coupleHeads + verts[k] * 4u, (rIdx << 2u) | k));
            if (isDyn)
            {
                pxgArenaAtomicAddU(iter.softCouplingCounts + rb * 4u, 1u);
                if (table.dynamicCount != 0u) pxgArenaAtomicAddU(table.dynamicCount, 1u);
            }
            else if (table.dynamicCount != 0u && rb != 0u)
            {
                pxgArenaAtomicAddU(table.dynamicCount, 1u);
            }
            else if (table.femAttachCount != 0u)
            {
                pxgArenaAtomicAddU(table.femAttachCount, 1u);
            }
        }
    }
}

bool avbdSurfDecodeClothAttWgsl(
    uint cloths, uint numCloths, uint clothTables, uint clothSlotToActive, uint nbActiveCloths,
    uint elemId, float4 bary,
    out uint outSlot, out uint outAct, out uint outArity, out uint nodes[4], out float wts[4], out PxgVec3 outP, out float outW)
{
    outSlot = elemId >> 20u;
    outAct = 0u; outArity = 0u;
    outP = pxgVec3Zero(); outW = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    const uint eIdx = elemId & AVBD_SURF_MAX_TRI_ID;
    if (cloths == 0u || clothSlotToActive == 0u || clothTables == 0u || outSlot >= numCloths)
        return false;
    outAct = pxgArenaU(clothSlotToActive + outSlot * 4u);
    if (outAct >= nbActiveCloths) return false;
    const AvbdSurfClothWgsl c = avbdSurfLdClothWgsl(cloths, outSlot);
    if (avbdSurfIsVertexType(bary))
    {
        if (eIdx >= c.nbVerts) return false;
        outArity = 1u;
        nodes[0] = eIdx; wts[0] = 1.0f;
        const float4 p = pxgArenaLdFloat4(c.positionInvMass + eIdx * 16u);
        outP = pxgVec3(p.x, p.y, p.z);
        outW = p.w;
        return true;
    }
    if (eIdx >= c.nbTriangles) return false;
    const uint4 tri = pxgArenaLdUint4(c.triVertIndices + eIdx * 16u);
    if (max(tri.x, max(tri.y, tri.z)) >= c.nbVerts) return false;
    outArity = 3u;
    nodes[0] = tri.x; nodes[1] = tri.y; nodes[2] = tri.z;
    wts[0] = bary.x; wts[1] = bary.y; wts[2] = bary.z;
    for (uint k = 0u; k < 3u; ++k)
    {
        const float4 p = pxgArenaLdFloat4(c.positionInvMass + nodes[k] * 16u);
        outP = outP + pxgVec3(p.x, p.y, p.z) * wts[k];
        outW += wts[k] * wts[k] * p.w;
    }
    return true;
}

bool avbdSurfDecodeVolAttWgsl(
    uint softBodies, AvbdVolPoolWgsl volPool,
    uint elemId, float4 bary,
    out uint outSlot, out uint outArity, out uint nodes[4], out float wts[4], out PxgVec3 outP, out float outW)
{
    outSlot = elemId >> 20u;
    outArity = 0u; outP = pxgVec3Zero(); outW = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    const uint eIdx = elemId & AVBD_VOL_MAX_TET_ID;
    if (softBodies == 0u || volPool.slotToActive == 0u || outSlot >= volPool.numSoftBodySlots)
        return false;
    const uint actIdx = pxgArenaU(volPool.slotToActive + outSlot * 4u);
    if (actIdx >= volPool.nbActiveActors) return false;
    const AvbdVolActorWgsl act = avbdVolLdActorWgsl(volPool.actors + actIdx * 64u);
    if (avbdSurfIsVertexType(bary))
    {
        if (eIdx >= act.vertexCount) return false;
        const uint gv = act.vertexBase + eIdx;
        outArity = 1u; nodes[0] = gv; wts[0] = 1.0f;
        outP = pxgArenaLdVec3(volPool.posCurr + gv * 12u);
        outW = pxgArenaF(volPool.invMass + gv * 4u);
        return true;
    }
    if (eIdx >= act.tetCount) return false;
    const uint simTetArr = pxgArenaU(softBodies + outSlot * 432u + 80u);
    const uint4 tet = pxgArenaLdUint4(simTetArr + eIdx * 16u);
    if (max(max(tet.x, tet.y), max(tet.z, tet.w)) >= act.vertexCount) return false;
    const uint rawNodes[4] = { act.vertexBase + tet.x, act.vertexBase + tet.y, act.vertexBase + tet.z, act.vertexBase + tet.w };
    const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
    for (uint k = 0u; k < 4u; ++k)
    {
        if (abs(rawW[k]) > 1.0e-6f)
        {
            nodes[outArity] = rawNodes[k];
            wts[outArity] = rawW[k];
            outP = outP + pxgArenaLdVec3(volPool.posCurr + rawNodes[k] * 12u) * rawW[k];
            outW += rawW[k] * rawW[k] * pxgArenaF(volPool.invMass + rawNodes[k] * 4u);
            ++outArity;
        }
    }
    return outArity > 0u;
}

bool avbdSurfDecodeVolContactWgsl(
    uint softBodies, AvbdVolPoolWgsl volPool, float invDt2,
    uint elemId, float4 bary,
    out uint outSlot, out uint outTet, out uint outArity, out uint nodes[4], out float wts[4],
    out PxgVec3 outPStart, out PxgVec3 outPCurr, out float outW, out float outComp)
{
    outSlot = elemId >> 20u;
    outTet = elemId & AVBD_VOL_MAX_TET_ID;
    outArity = 0u; outPStart = pxgVec3Zero(); outPCurr = pxgVec3Zero(); outW = 0.0f; outComp = 0.0f;
    for (uint k = 0u; k < 4u; ++k) { nodes[k] = 0u; wts[k] = 0.0f; }
    if (softBodies == 0u || volPool.slotToActive == 0u ||
        outSlot >= volPool.numSoftBodySlots || outTet == AVBD_VOL_MAX_TET_ID)
        return false;
    const uint actIdx = pxgArenaU(volPool.slotToActive + outSlot * 4u);
    if (actIdx >= volPool.nbActiveActors) return false;
    const AvbdVolActorWgsl act = avbdVolLdActorWgsl(volPool.actors + actIdx * 64u);
    if (outTet >= act.tetCount) return false;
    const AvbdVolElemWgsl e = avbdVolLdElemWgsl(volPool.elements, act.tetBase + outTet);
    const float rawW[4] = { bary.x, bary.y, bary.z, bary.w };
    if (!avbdIsFiniteF(rawW[0]) || !avbdIsFiniteF(rawW[1]) || !avbdIsFiniteF(rawW[2]) || !avbdIsFiniteF(rawW[3]))
        return false;
    float wSum = 0.0f;
    for (uint k = 0u; k < 4u; ++k)
    {
        if (abs(rawW[k]) > 1.0e-5f)
        {
            nodes[outArity] = avbdVolElemNode(e, k);
            wts[outArity] = rawW[k];
            wSum += rawW[k];
            ++outArity;
        }
    }
    if (outArity == 0u || abs(wSum) < 1.0e-4f) return false;
    const float invSum = 1.0f / wSum;
    for (uint k = 0u; k < outArity; ++k)
    {
        wts[k] *= invSum;
        const uint gv = nodes[k];
        const float im = pxgArenaF(volPool.invMass + gv * 4u);
        outPStart = outPStart + pxgArenaLdVec3(volPool.posStart + gv * 12u) * wts[k];
        outPCurr = outPCurr + pxgArenaLdVec3(volPool.posCurr + gv * 12u) * wts[k];
        outW += wts[k] * wts[k] * im;
        if (im > 0.0f)
        {
            const float kEl = (volPool.vertStiff != 0u) ? pxgArenaF(volPool.vertStiff + gv * 4u) : 0.0f;
            outComp += (wts[k] * wts[k]) / (kEl + invDt2 / im);
        }
    }
    return true;
}

void avbdSurfEmitFemAttRowWgsl(
    AvbdFullIterWgsl iter, uint clothTables, AvbdVolPoolWgsl volPool, float invDt2,
    bool vol0, bool vol1, uint slot0, uint actCloth0, uint ar0, uint n0[4], float w0[4], PxgVec3 p0, float invW0,
    uint slot1, uint actCloth1, uint ar1, uint n1[4], float w1[4], PxgVec3 p1, float invW1)
{
    const float wTot = invW0 + invW1;
    if (!(wTot > 1.0e-12f)) return;
    const uint fIdx = pxgArenaAtomicAddU(iter.softCouplingCounters + 8u, 1u);
    if (fIdx >= iter.softFemAttachCapacity)
    {
        pxgArenaAtomicOr(iter.softCouplingCounters + 12u, 1u);
        if (iter.overflowReport != 0u)
            pxgArenaAtomicOr(iter.overflowReport, 4u);
        return;
    }
    const uint fBase = iter.softFemAttachRows + fIdx * 208u;
    pxgArenaStVec3(fBase + 0u, pxgVec3Zero());
    pxgArenaSetF(fBase + 12u, min(16.0f * invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX));
    pxgArenaStVec3(fBase + 16u, p0);
    pxgArenaSetU(fBase + 28u, slot0);
    pxgArenaStVec3(fBase + 32u, p1);
    pxgArenaSetU(fBase + 44u, slot1);
    pxgArenaStVec3(fBase + 48u, pxgVec3Zero());
    pxgArenaSetF(fBase + 60u, 0.0f);
    pxgArenaStVec3(fBase + 64u, pxgVec3Zero());
    pxgArenaSetF(fBase + 76u, 0.0f);
    pxgArenaStVec3(fBase + 80u, pxgVec3Zero());
    pxgArenaSetF(fBase + 92u, 0.0f);
    for (uint k = 0u; k < 4u; ++k)
    {
        pxgArenaSetU(fBase + 96u + k * 4u, n0[k]);
        pxgArenaSetF(fBase + 112u + k * 4u, w0[k]);
        pxgArenaSetU(fBase + 128u + k * 4u, n1[k]);
        pxgArenaSetF(fBase + 144u + k * 4u, w1[k]);
        pxgArenaSetU(fBase + 160u + k * 4u, PXG_MAX_U32);
        pxgArenaSetU(fBase + 176u + k * 4u, PXG_MAX_U32);
    }
    pxgArenaSetU(fBase + 192u, ar0);
    pxgArenaSetU(fBase + 196u, ar1);
    pxgArenaSetU(fBase + 200u, AVBD_FEM_ATT_ACTIVE | (vol0 ? AVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? AVBD_FEM_ATT_VOL1 : 0u));
    pxgArenaSetF(fBase + 204u, wTot);

    const uint heads0 = vol0 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth0 * AVBD_SURF_TABLE_STRIDE + 688u);
    const uint heads1 = vol1 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth1 * AVBD_SURF_TABLE_STRIDE + 688u);
    if (heads0 != 0u)
    {
        for (uint k = 0u; k < ar0; ++k)
            pxgArenaSetU(fBase + 160u + k * 4u, pxgArenaAtomicExchangeU(heads0 + n0[k] * 4u, (fIdx << 3u) | k));
    }
    if (heads1 != 0u)
    {
        for (uint k = 0u; k < ar1; ++k)
            pxgArenaSetU(fBase + 176u + k * 4u, pxgArenaAtomicExchangeU(heads1 + n1[k] * 4u, (fIdx << 3u) | 4u | k));
    }
    if (!vol0)
    {
        const uint fc0 = pxgArenaU(clothTables + actCloth0 * AVBD_SURF_TABLE_STRIDE + 704u);
        if (fc0 != 0u) pxgArenaAtomicAddU(fc0, 1u);
    }
    if (!vol1)
    {
        const uint fc1 = pxgArenaU(clothTables + actCloth1 * AVBD_SURF_TABLE_STRIDE + 704u);
        if (fc1 != 0u) pxgArenaAtomicAddU(fc1, 1u);
    }
}

void avbdSurfEmitFemContactRowWgsl(
    AvbdFullIterWgsl iter, uint clothTables, AvbdVolPoolWgsl volPool, float invDt2,
    bool vol0, bool vol1, uint slot0, uint actCloth0, uint ar0, uint n0[4], float w0[4],
    PxgVec3 p0Start, PxgVec3 p0Curr, float invW0, float comp0,
    uint slot1, uint actCloth1, uint ar1, uint n1[4], float w1[4],
    PxgVec3 p1Start, PxgVec3 p1Curr, float invW1, float comp1,
    PxgVec3 worldN, float gap, float friction, bool isSelf)
{
    const float wTot = invW0 + invW1;
    if (!(wTot > 1.0e-12f) || !avbdIsFiniteF(gap) || !avbdIsFiniteF(friction)) return;
    const float totalComp = comp0 + comp1;
    const float kEff = (totalComp > 1.0e-12f) ? (1.0f / totalComp) : (invDt2 / wTot);
    const float rhoInertial = AVBD_CONTACT_CONDITIONING * invDt2 / wTot;
    const float rhoInit = min(max(4.0f * kEff, rhoInertial), AVBD_CONTACT_PENALTY_MAX);
    if (!(rhoInit > 0.0f) || !avbdIsFiniteF(rhoInit)) return;

    const uint fIdx = pxgArenaAtomicAddU(iter.softCouplingCounters + 8u, 1u);
    if (fIdx >= iter.softFemAttachCapacity)
    {
        pxgArenaAtomicOr(iter.softCouplingCounters + 12u, 1u);
        if (iter.overflowReport != 0u)
            pxgArenaAtomicOr(iter.overflowReport, 4u);
        return;
    }
    const uint fBase = iter.softFemAttachRows + fIdx * 208u;
    pxgArenaStVec3(fBase + 0u, pxgVec3Zero());
    pxgArenaSetF(fBase + 12u, rhoInit);
    pxgArenaStVec3(fBase + 16u, p0Curr);
    pxgArenaSetU(fBase + 28u, slot0);
    pxgArenaStVec3(fBase + 32u, p1Curr);
    pxgArenaSetU(fBase + 44u, slot1);
    pxgArenaStVec3(fBase + 48u, worldN);
    pxgArenaSetF(fBase + 60u, gap);
    pxgArenaStVec3(fBase + 64u, p0Start);
    pxgArenaSetF(fBase + 76u, max(0.0f, friction));
    pxgArenaStVec3(fBase + 80u, p1Start);
    pxgArenaSetF(fBase + 92u, min(invDt2 / wTot, AVBD_CONTACT_PENALTY_MAX));
    for (uint k = 0u; k < 4u; ++k)
    {
        pxgArenaSetU(fBase + 96u + k * 4u, n0[k]);
        pxgArenaSetF(fBase + 112u + k * 4u, w0[k]);
        pxgArenaSetU(fBase + 128u + k * 4u, n1[k]);
        pxgArenaSetF(fBase + 144u + k * 4u, w1[k]);
        pxgArenaSetU(fBase + 160u + k * 4u, PXG_MAX_U32);
        pxgArenaSetU(fBase + 176u + k * 4u, PXG_MAX_U32);
    }
    pxgArenaSetU(fBase + 192u, ar0);
    pxgArenaSetU(fBase + 196u, ar1);
    pxgArenaSetU(fBase + 200u, AVBD_FEM_ATT_ACTIVE | AVBD_FEM_ATT_CONTACT |
        (vol0 ? AVBD_FEM_ATT_VOL0 : 0u) | (vol1 ? AVBD_FEM_ATT_VOL1 : 0u) |
        (isSelf ? AVBD_FEM_ATT_SELF : 0u));
    pxgArenaSetF(fBase + 204u, wTot);

    const uint heads0 = vol0 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth0 * AVBD_SURF_TABLE_STRIDE + 688u);
    const uint heads1 = vol1 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth1 * AVBD_SURF_TABLE_STRIDE + 688u);
    if (heads0 != 0u)
    {
        for (uint k = 0u; k < ar0; ++k)
            pxgArenaSetU(fBase + 160u + k * 4u, pxgArenaAtomicExchangeU(heads0 + n0[k] * 4u, (fIdx << 3u) | k));
    }
    if (heads1 != 0u)
    {
        for (uint k = 0u; k < ar1; ++k)
            pxgArenaSetU(fBase + 176u + k * 4u, pxgArenaAtomicExchangeU(heads1 + n1[k] * 4u, (fIdx << 3u) | 4u | k));
    }
    if (!vol0)
    {
        const uint fc0 = pxgArenaU(clothTables + actCloth0 * AVBD_SURF_TABLE_STRIDE + 704u);
        if (fc0 != 0u) pxgArenaAtomicAddU(fc0, 1u);
    }
    if (!vol1)
    {
        const uint fc1 = pxgArenaU(clothTables + actCloth1 * AVBD_SURF_TABLE_STRIDE + 704u);
        if (fc1 != 0u) pxgArenaAtomicAddU(fc1, 1u);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuCompileFemFemAttachLaunch(
    uint sharedDesc,
    uint cloths, uint numCloths,
    uint clothTables, uint clothSlotToActive, uint nbActiveCloths,
    uint softBodies, uint volPoolPtr,
    uint ccAtt, uint ccActive, uint nbCC,
    uint vvAtt, uint vvActive, uint nbVV,
    uint cvAtt, uint cvActive, uint nbCV,
    uint femNpPtr,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    if (iter.softFemAttachRows == 0u || iter.softCouplingCounters == 0u)
        return;
    AvbdVolPoolWgsl volPool;
    volPool.elements = 0u; volPool.tetActor = 0u; volPool.vertexTetOffsets = 0u; volPool.vertexTetRefs = 0u;
    volPool.vertexActor = 0u; volPool.vertexLocalId = 0u; volPool.globalColorOrder = 0u; volPool.globalColorOffsets = 0u;
    volPool.actors = 0u; volPool.slotToActive = 0u; volPool.posStart = 0u; volPool.posCurr = 0u; volPool.posHat = 0u;
    volPool.invMass = 0u; volPool.vertStiff = 0u; volPool.coupleHeads = 0u; volPool.femAttachHeads = 0u;
    volPool.tetMinJ = 0u; volPool.startMetrics = 0u; volPool.actorInvalid = 0u; volPool.actorHatBad = 0u; volPool.failure = 0u;
    volPool.totalVerts = 0u; volPool.totalTets = 0u; volPool.nbColors = 0u; volPool.nbActiveActors = 0u;
    volPool.numSoftBodySlots = 0u; volPool.numRigidBodies = 0u; volPool.solverIndices = 0u;
    volPool.npInfo = 0u; volPool.npPoints = 0u; volPool.npNormals = 0u; volPool.npBary = 0u;
    volPool.npRigidMat = 0u; volPool.npVolMat = 0u; volPool.npRigidMatCount = 0u; volPool.npVolMatCount = 0u; volPool.npCapacity = 0u;
    volPool.rigidContacts = 0u; volPool.volumeContacts = 0u; volPool.rawAttach = 0u; volPool.activeAttachIds = 0u; volPool.nbRigidAttach = 0u;
    if (volPoolPtr != 0u)
        volPool = avbdVolLdPoolWgsl(volPoolPtr);

    const float dt = iter.dt;
    const float invDt2 = (dt > 0.0f) ? (1.0f / (dt * dt)) : 0.0f;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    // 1) Cloth-Cloth attachments
    if (ccAtt != 0u && ccActive != 0u && nbCC > 0u)
    {
        for (uint i = tid; i < nbCC; i += stride)
        {
            const uint aBase = ccAtt + pxgArenaU(ccActive + i * 4u) * 48u;
            const float4 b0 = pxgArenaLdFloat4(aBase + 0u);
            const float4 b1 = pxgArenaLdFloat4(aBase + 16u);
            const uint id0 = pxgArenaU(aBase + 32u);
            const uint id1 = pxgArenaU(aBase + 40u);
            uint s0, ac0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ac1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeClothAttWgsl(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths, id0, b0, s0, ac0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeClothAttWgsl(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths, id1, b1, s1, ac1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowWgsl(iter, clothTables, volPool, invDt2,
                    false, false, s0, ac0, ar0, n0, w0, p0, invW0, s1, ac1, ar1, n1, w1, p1, invW1);
            }
        }
    }

    // 2) Volume-Volume attachments
    if (vvAtt != 0u && vvActive != 0u && nbVV > 0u)
    {
        for (uint i = tid; i < nbVV; i += stride)
        {
            const uint aBase = vvAtt + pxgArenaU(vvActive + i * 4u) * 48u;
            const float4 b0 = pxgArenaLdFloat4(aBase + 0u);
            const float4 b1 = pxgArenaLdFloat4(aBase + 16u);
            const uint id0 = pxgArenaU(aBase + 32u);
            const uint id1 = pxgArenaU(aBase + 40u);
            uint s0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeVolAttWgsl(softBodies, volPool, id0, b0, s0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeVolAttWgsl(softBodies, volPool, id1, b1, s1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowWgsl(iter, clothTables, volPool, invDt2,
                    true, true, s0, 0u, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
            }
        }
    }

    // 3) Cloth-Volume attachments
    if (cvAtt != 0u && cvActive != 0u && nbCV > 0u)
    {
        for (uint i = tid; i < nbCV; i += stride)
        {
            const uint aBase = cvAtt + pxgArenaU(cvActive + i * 4u) * 48u;
            const float4 b0 = pxgArenaLdFloat4(aBase + 0u);
            const float4 b1 = pxgArenaLdFloat4(aBase + 16u);
            const uint id0 = pxgArenaU(aBase + 32u);
            const uint id1 = pxgArenaU(aBase + 40u);
            uint s0, ac0, ar0, n0[4]; float w0[4], invW0; PxgVec3 p0;
            uint s1, ar1, n1[4]; float w1[4], invW1; PxgVec3 p1;
            if (avbdSurfDecodeClothAttWgsl(cloths, numCloths, clothTables, clothSlotToActive, nbActiveCloths, id0, b0, s0, ac0, ar0, n0, w0, p0, invW0) &&
                avbdSurfDecodeVolAttWgsl(softBodies, volPool, id1, b1, s1, ar1, n1, w1, p1, invW1))
            {
                avbdSurfEmitFemAttRowWgsl(iter, clothTables, volPool, invDt2,
                    false, true, s0, ac0, ar0, n0, w0, p0, invW0, s1, 0u, ar1, n1, w1, p1, invW1);
            }
        }
    }

    if (femNpPtr == 0u)
        return;
    const uint vvInfo = pxgArenaU(femNpPtr + 0u);
    const uint vvNormalPen = pxgArenaU(femNpPtr + 8u);
    const uint vvBary0 = pxgArenaU(femNpPtr + 16u);
    const uint vvBary1 = pxgArenaU(femNpPtr + 24u);
    const uint vvCount = pxgArenaU(femNpPtr + 32u);
    const uint vvCapacity = pxgArenaU(femNpPtr + 40u);
    const uint cvInfo = pxgArenaU(femNpPtr + 48u);
    const uint cvNormalPen = pxgArenaU(femNpPtr + 56u);
    const uint cvBary0 = pxgArenaU(femNpPtr + 64u);
    const uint cvBary1 = pxgArenaU(femNpPtr + 72u);
    const uint cvCount = pxgArenaU(femNpPtr + 80u);
    const uint cvCapacity = pxgArenaU(femNpPtr + 88u);
    const uint volMaterials = pxgArenaU(femNpPtr + 96u);
    const uint clothMaterials = pxgArenaU(femNpPtr + 104u);
    const uint volMaterialCount = pxgArenaU(femNpPtr + 112u);
    const uint clothMaterialCount = pxgArenaU(femNpPtr + 116u);

    // 4) Volume-Volume (and volume self-collision) unilateral contacts
    if (softBodies != 0u && volPool.nbActiveActors > 0u &&
        vvCount != 0u && vvInfo != 0u && vvNormalPen != 0u && vvBary0 != 0u && vvBary1 != 0u)
    {
        const uint nbVVContacts = min(pxgArenaU(vvCount), vvCapacity);
        for (uint i = tid; i < nbVVContacts; i += stride)
        {
            const uint pInd0 = pxgArenaU(vvInfo + i * 16u + 0u);
            const uint pInd1 = pxgArenaU(vvInfo + i * 16u + 8u);
            uint s0, t0, ar0, n0[4]; float w0[4], invW0, comp0; PxgVec3 p0S, p0C;
            uint s1, t1, ar1, n1[4]; float w1[4], invW1, comp1; PxgVec3 p1S, p1C;
            if (!avbdSurfDecodeVolContactWgsl(softBodies, volPool, invDt2, pInd0, pxgArenaLdFloat4(vvBary0 + i * 16u),
                    s0, t0, ar0, n0, w0, p0S, p0C, invW0, comp0) ||
                !avbdSurfDecodeVolContactWgsl(softBodies, volPool, invDt2, pInd1, pxgArenaLdFloat4(vvBary1 + i * 16u),
                    s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
                continue;
            const bool isSelf = (s0 == s1);
            if (isSelf)
            {
                if (t0 == t1) continue;
                bool sharedVert = false;
                for (uint a = 0u; a < ar0 && !sharedVert; ++a)
                    for (uint b = 0u; b < ar1; ++b)
                        if (n0[a] == n1[b]) { sharedVert = true; break; }
                if (sharedVert) continue;
            }
            const float4 np4 = pxgArenaLdFloat4(vvNormalPen + i * 16u);
            PxgVec3 worldN = pxgVec3(np4.x, np4.y, np4.z);
            const float nLen = sqrt(pxgDot(worldN, worldN));
            if (!avbdIsFiniteV3(worldN) || !(nLen > 1.0e-6f)) continue;
            worldN = worldN * (1.0f / nLen);
            const uint sb0 = softBodies + s0 * 432u;
            const uint sb1 = softBodies + s1 * 432u;
            const float gap = np4.w - (pxgArenaF(sb0 + 420u) + pxgArenaF(sb1 + 420u));
            float fric = 0.0f;
            if (volMaterials != 0u && volMaterialCount > 0u)
            {
                const uint m0 = pxgArenaLdU16(pxgArenaU(sb0 + 296u) + t0 * 2u);
                const uint m1 = pxgArenaLdU16(pxgArenaU(sb1 + 296u) + t1 * 2u);
                if (m0 < volMaterialCount && m1 < volMaterialCount)
                    fric = 0.5f * (pxgArenaF(volMaterials + m0 * 32u + 8u) + pxgArenaF(volMaterials + m1 * 32u + 8u));
            }
            avbdSurfEmitFemContactRowWgsl(iter, clothTables, volPool, invDt2,
                true, true, s0, 0u, ar0, n0, w0, p0S, p0C, invW0, comp0,
                s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, fric, isSelf);
        }
    }

    // 5) Cloth-Volume unilateral contacts
    if (cloths != 0u && clothTables != 0u && clothSlotToActive != 0u && nbActiveCloths > 0u &&
        softBodies != 0u && volPool.nbActiveActors > 0u &&
        cvCount != 0u && cvInfo != 0u && cvNormalPen != 0u && cvBary0 != 0u && cvBary1 != 0u)
    {
        const uint nbCVContacts = min(pxgArenaU(cvCount), cvCapacity);
        for (uint i = tid; i < nbCVContacts; i += stride)
        {
            const uint cElem = pxgArenaU(cvInfo + i * 16u + 0u);
            const uint vElem = pxgArenaU(cvInfo + i * 16u + 8u);
            const uint cSlot = cElem >> 20u;
            const uint cIdx = cElem & AVBD_SURF_MAX_TRI_ID;
            if (cSlot >= numCloths) continue;
            const uint cAct = pxgArenaU(clothSlotToActive + cSlot * 4u);
            if (cAct >= nbActiveCloths) continue;
            const AvbdSurfClothWgsl cl = avbdSurfLdClothWgsl(cloths, cSlot);
            const AvbdSurfTableWgsl ct = avbdSurfLdTableWgsl(clothTables + cAct * AVBD_SURF_TABLE_STRIDE);
            const float4 cBary = pxgArenaLdFloat4(cvBary0 + i * 16u);
            uint ar0 = 0u;
            uint n0[4] = { 0u, 0u, 0u, 0u };
            float w0[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            PxgVec3 p0S = pxgVec3Zero(), p0C = pxgVec3Zero();
            float invW0 = 0.0f, comp0 = 0.0f, clothFric = 0.0f;
            if (cBary.w != 0.0f)
            {
                if (cIdx >= cl.nbVerts) continue;
                ar0 = 1u; n0[0] = cIdx; w0[0] = 1.0f;
                const float4 p = pxgArenaLdFloat4(cl.positionInvMass + cIdx * 16u);
                p0S = pxgArenaLdVec3(ct.state + cIdx * 40u);
                p0C = pxgVec3(p.x, p.y, p.z);
                invW0 = p.w;
                if (p.w > 0.0f)
                {
                    const float kEl = (ct.vertStiff != 0u) ? pxgArenaF(ct.vertStiff + cIdx * 4u) : 0.0f;
                    comp0 = 1.0f / (kEl + invDt2 / p.w);
                }
                clothFric = (cl.dynamicFrictions != 0u) ? pxgArenaF(cl.dynamicFrictions + cIdx * 4u) : 0.0f;
            }
            else
            {
                if (cIdx >= cl.nbTriangles) continue;
                const uint4 tri = pxgArenaLdUint4(cl.triVertIndices + cIdx * 16u);
                if (max(tri.x, max(tri.y, tri.z)) >= cl.nbVerts) continue;
                const float rawC[3] = { cBary.x, cBary.y, cBary.z };
                const uint tIds[3] = { tri.x, tri.y, tri.z };
                float wSum = 0.0f;
                for (uint k = 0u; k < 3u; ++k)
                {
                    if (abs(rawC[k]) > 1.0e-5f)
                    {
                        n0[ar0] = tIds[k]; w0[ar0] = rawC[k]; wSum += rawC[k]; ++ar0;
                    }
                }
                if (ar0 == 0u || abs(wSum) < 1.0e-4f) continue;
                const float invSum = 1.0f / wSum;
                for (uint k = 0u; k < ar0; ++k)
                {
                    w0[k] *= invSum;
                    const uint v = n0[k];
                    const float4 p = pxgArenaLdFloat4(cl.positionInvMass + v * 16u);
                    p0S = p0S + pxgArenaLdVec3(ct.state + v * 40u) * w0[k];
                    p0C = p0C + pxgVec3(p.x, p.y, p.z) * w0[k];
                    invW0 += w0[k] * w0[k] * p.w;
                    if (p.w > 0.0f)
                    {
                        const float kEl = (ct.vertStiff != 0u) ? pxgArenaF(ct.vertStiff + v * 4u) : 0.0f;
                        comp0 += (w0[k] * w0[k]) / (kEl + invDt2 / p.w);
                    }
                }
                if (clothMaterials != 0u && clothMaterialCount > 0u && cl.materialIndices != 0u)
                {
                    const uint cm = pxgArenaLdU16(cl.materialIndices + cIdx * 2u);
                    if (cm < clothMaterialCount)
                        clothFric = pxgArenaF(clothMaterials + cm * 32u + 8u);
                }
            }

            uint s1, t1, ar1, n1[4]; float w1[4], invW1, comp1; PxgVec3 p1S, p1C;
            if (!avbdSurfDecodeVolContactWgsl(softBodies, volPool, invDt2, vElem, pxgArenaLdFloat4(cvBary1 + i * 16u),
                    s1, t1, ar1, n1, w1, p1S, p1C, invW1, comp1))
                continue;
            const float4 np4 = pxgArenaLdFloat4(cvNormalPen + i * 16u);
            PxgVec3 worldN = pxgVec3(-np4.x, -np4.y, -np4.z);
            const float nLen = sqrt(pxgDot(worldN, worldN));
            if (!avbdIsFiniteV3(worldN) || !(nLen > 1.0e-6f)) continue;
            worldN = worldN * (1.0f / nLen);
            const uint sb1 = softBodies + s1 * 432u;
            const float gap = np4.w - (cl.restDistance + pxgArenaF(sb1 + 420u));
            float volFric = 0.0f;
            if (volMaterials != 0u && volMaterialCount > 0u)
            {
                const uint vm = pxgArenaLdU16(pxgArenaU(sb1 + 296u) + t1 * 2u);
                if (vm < volMaterialCount)
                    volFric = pxgArenaF(volMaterials + vm * 32u + 8u);
            }
            avbdSurfEmitFemContactRowWgsl(iter, clothTables, volPool, invDt2,
                false, true, cSlot, cAct, ar0, n0, w0, p0S, p0C, invW0, comp0,
                s1, 0u, ar1, n1, w1, p1S, p1C, invW1, comp1, worldN, gap, 0.5f * (clothFric + volFric), false);
        }
    }
}

void avbdSurfRunPrepareImplWgsl(
    AvbdSurfTableWgsl sheet, AvbdSurfClothWgsl cloth, AvbdFullIterWgsl iter,
    float dt, uint tid, uint stride)
{
    const bool hasDyn = (sheet.dynamicCount != 0u) && (pxgArenaU(sheet.dynamicCount) != 0u);
    const bool hasFem = (sheet.femAttachCount != 0u) && (pxgArenaU(sheet.femAttachCount) != 0u);
    const bool isStandalone = pxgWgUniformB(sheet.count <= 4096u && !hasDyn && !hasFem);
    const uint substeps = isStandalone ? 4u : 1u;
    const float h = isStandalone ? (dt * 0.25f) : dt;
    if (!isStandalone && tid == 0u && sheet.solvedStandalone != 0u)
        pxgArenaSetU(sheet.solvedStandalone, 0u);

    for (uint s = 0u; s < substeps; ++s)
    {
        if (isStandalone)
            avbdSurfBeginSubstepStandaloneWgsl(sheet, cloth, s, 4u, dt, h, tid, stride);
        avbdSurfBuildOgcWgsl(sheet, cloth, h, tid, stride);
        if (pxgWgUniformB(pxgArenaU(sheet.diagnostics + 12u) != 0u))
        {
            if (isStandalone)
                avbdSurfPublishWgsl(sheet, cloth, h, tid, stride, dt);
            if (tid == 0u)
            {
                pxgArenaAtomicOr(sheet.failure, pxgArenaU(sheet.diagnostics + 12u));
                if (isStandalone && sheet.solvedStandalone != 0u) pxgArenaSetU(sheet.solvedStandalone, 1u);
                pxgArenaAtomicOr(iter.counters + 60u, 2u);
            }
            return;
        }
        avbdSurfSeedWgsl(sheet, cloth.positionInvMass, tid, stride);
        pxgStorageGroupBarrier();
        if (isStandalone)
        {
            for (uint it = 0u; it < 4u; ++it)
            {
                avbdSurfPrimalWgsl(sheet, cloth.positionInvMass, h, tid, stride, it, 4u, true, 0u);
                avbdSurfDualWgsl(sheet, cloth.positionInvMass, tid, stride, 1.5f);
                pxgStorageGroupBarrier();
            }
            if (s + 1u < 4u)
                avbdSurfEndSubstepStandaloneWgsl(sheet, cloth.positionInvMass, tid, stride);
        }
    }
    if (isStandalone)
    {
        if (tid == 0u)
        {
            if (pxgArenaU(sheet.diagnostics + 12u) != 0u)
            {
                pxgArenaAtomicOr(sheet.failure, pxgArenaU(sheet.diagnostics + 12u));
                pxgArenaAtomicOr(iter.counters + 60u, 2u);
            }
            if (sheet.solvedStandalone != 0u) pxgArenaSetU(sheet.solvedStandalone, 1u);
        }
        avbdSurfPublishWgsl(sheet, cloth, h, tid, stride, dt);
    }
}

void avbdSurfRunIterImplWgsl(
    AvbdSurfTableWgsl sheet, AvbdSurfClothWgsl cloth, AvbdFullIterWgsl iter,
    float dt, uint iterIdx, uint totalIters, uint tid, uint stride)
{
    const bool skip = pxgWgUniformB(
        (sheet.solvedStandalone != 0u && pxgArenaU(sheet.solvedStandalone) != 0u) ||
        (pxgArenaU(sheet.diagnostics + 12u) != 0u));
    if (skip)
        return;
    avbdSurfPrimalWgsl(sheet, cloth.positionInvMass, dt, tid, stride, iterIdx, totalIters, false, iter.livePoses);
    avbdSurfDualWgsl(sheet, cloth.positionInvMass, tid, stride, 1.5f);
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepareBatchLaunch(
    uint sharedDesc,
    uint tables,
    uint compactIndices,
    uint nbCompact,
    uint cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x;
    if (idx >= nbCompact) return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint localIdx = pxgArenaU(compactIndices + idx * 4u);
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + localIdx * AVBD_SURF_TABLE_STRIDE);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, sheet.slot);
    avbdSurfRunPrepareImplWgsl(sheet, cloth, iter, iter.dt, gtid.x, 256u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterBatchLaunch(
    uint sharedDesc,
    uint tables,
    uint compactIndices,
    uint nbCompact,
    uint cloths,
    uint iterIdx,
    uint totalIters,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint idx = gid.x;
    if (idx >= nbCompact) return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint localIdx = pxgArenaU(compactIndices + idx * 4u);
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + localIdx * AVBD_SURF_TABLE_STRIDE);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, sheet.slot);
    avbdSurfRunIterImplWgsl(sheet, cloth, iter, iter.dt, iterIdx, totalIters, gtid.x, 256u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepareCoopLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const uint tid = gtid.x;
    if (tid == 0u && table.solvedStandalone != 0u)
        pxgArenaSetU(table.solvedStandalone, 0u);
    avbdSurfBuildOgcWgsl(table, cloth, iter.dt, tid, 128u);
    if (pxgWgUniformB(pxgArenaU(table.diagnostics + 12u) != 0u))
    {
        if (tid == 0u)
        {
            pxgArenaAtomicOr(table.failure, pxgArenaU(table.diagnostics + 12u));
            pxgArenaAtomicOr(iter.counters + 60u, 2u);
        }
        return;
    }
    avbdSurfSeedWgsl(table, cloth.positionInvMass, tid, 128u);
    pxgStorageGroupBarrier();
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterCoopLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint iterIdx,
    uint totalIters,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    avbdSurfRunIterImplWgsl(table, cloth, iter, iter.dt, iterIdx, totalIters, gtid.x, 128u);
}

groupshared AvbdSurfTableWgsl gSurfTableWgsl;
groupshared AvbdSurfClothWgsl gSurfClothWgsl;
groupshared AvbdSurfLevelWgsl gSurfLevelWgsl;
groupshared float gSurfDtWgsl;
groupshared uint gSurfLivePosesWgsl;
groupshared uint gSurfCountersWgsl;
groupshared float4 gSurfRestrictAWgsl[32];
groupshared float gSurfRestrictBWgsl[32];

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepBvhLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (phase == 0u)
    {
        if (tid == 0u)
        {
            if (table.solvedStandalone != 0u)
                pxgArenaSetU(table.solvedStandalone, 0u);
            if (table.featureCount != 0u)
            {
                pxgArenaSetU(table.featureCount + 8u, pxgArenaU(table.featureCount));
                pxgArenaSetU(table.featureCount, 0u);
            }
            if (table.forceFeatCount != 0u) pxgArenaSetU(table.forceFeatCount, 0u);
            if (table.pairCount != 0u)
            {
                pxgArenaSetU(table.pairCount, 0u);
                pxgArenaSetU(table.pairCount + 4u, 0u);
            }
            if (table.planeCount != 0u) pxgArenaSetU(table.planeCount, 0u);
        }
    }
    else if (phase == 1u)
    {
        if (table.nrRows != 0u && pxgArenaU(table.nrRows) != 0u)
        {
            const uint nr = min(pxgArenaU(table.nrRows), table.capacity);
            for (uint i = tid; i < nr; i += stride)
                avbdSurfSeedRowSlipWgsl(table, i);
        }
    }
    else if (phase == 2u)
    {
        if (table.nrRows != 0u && pxgArenaU(table.nrRows) != 0u)
        {
            for (uint v = tid; v < table.count; v += stride)
                pxgArenaStVec3(table.residual + v * 12u, avbdSurfSlipSeedWgsl(table, v));
        }
    }
    else if (phase == 3u)
    {
        if (table.nrRows != 0u && pxgArenaU(table.nrRows) != 0u)
        {
            const uint lvl0Count = pxgArenaU(table.levelsBase + 64u);
            for (uint i = tid; i < lvl0Count; i += stride)
                avbdSurfRestrictSlipWgsl(table, i);
        }
    }
    else if (phase == 4u)
    {
        const bool ogcOn = (table.disableSelfCollision == 0u) && (table.featureCount != 0u) && (table.featureCapacity > 0u);
        const uint prevTotalFeat = ogcOn ? pxgArenaU(table.featureCount + 8u) : 0u;
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 st4 = pxgArenaLdFloat4(table.startInvMass + v * 16u);
            const PxgVec3 start = pxgVec3(st4.x, st4.y, st4.z);
            const PxgVec3 sd = (st4.w > 0.0f)
                ? avbdSurfPredictOnSupportWgsl(table, cloth.positionInvMass, v)
                : start;
            pxgArenaStVec3(table.seeds + v * 12u, sd);
            if (ogcOn)
            {
                const uint prevSelf = pxgArenaU(table.selfCounts + v * 4u);
                const uint4 prevRange = pxgArenaLdUint4(table.planeRanges + v * 16u);
                const uint prevPlanes = max((prevRange.y > prevRange.x) ? (prevRange.y - prevRange.x) : 0u, prevSelf);
                pxgArenaSetU(table.selfHeads + v * 4u, PXG_MAX_U32);
                pxgArenaSetU(table.selfCounts + v * 4u, 0u);
                const float dxEl = pxgArenaF(table.snapshot + v * 12u);
                const bool onSup = (pxgArenaU(table.heads + v * 4u) != PXG_MAX_U32);
                pxgArenaSetU(table.planeRanges + v * 16u + 12u, asuint(avbdSurfComputeVertRadius(
                    table.radius, dxEl, asfloat(prevRange.w), prevPlanes, prevTotalFeat, table.featureCapacity,
                    onSup, st4.w)));
            }
        }
    }
    else if (phase == 5u)
    {
        if (table.disableSelfCollision != 0u || table.boxes == 0u)
            return;
        for (uint l = tid; l < table.leaves; l += stride)
            avbdSurfBoundLeafWgsl(table, l);
    }
    else if (phase == 6u)
    {
        if (pxgWgUniformB(table.disableSelfCollision != 0u || table.boxes == 0u))
            return;
        if (param <= 128u)
        {
            for (uint b = param; b > 0u; b >>= 1u)
            {
                if (gtid.x < b)
                {
                    const uint node = b + gtid.x;
                    const AvbdSurfBox merged = avbdSurfBoxMerge(
                        avbdSurfLdBoxWgsl(table.boxes + (2u * node) * 24u),
                        avbdSurfLdBoxWgsl(table.boxes + (2u * node + 1u) * 24u));
                    avbdSurfStBoxWgsl(table.boxes + node * 24u, merged);
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
        else
        {
            for (uint j = tid; j < param; j += stride)
            {
                const uint node = param + j;
                const AvbdSurfBox merged = avbdSurfBoxMerge(
                    avbdSurfLdBoxWgsl(table.boxes + (2u * node) * 24u),
                    avbdSurfLdBoxWgsl(table.boxes + (2u * node + 1u) * 24u));
                avbdSurfStBoxWgsl(table.boxes + node * 24u, merged);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePrepOgcLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if (table.disableSelfCollision != 0u || table.featureCount == 0u || table.featureCapacity == 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);

    if (phase == 0u)
    {
        for (uint f = tid; f < table.faces; f += stride)
            avbdSurfBoundFaceWgsl(table, f, cloth.triVertIndices, dt);
    }
    else if (phase == 1u)
    {
        for (uint a = tid; a < table.faces; a += stride)
            avbdSurfCollectPairsWgsl(table, a);
    }
    else
    {
        const uint pCount = pxgArenaU(table.pairCount);
        if (pCount <= table.pairCapacity)
        {
            for (uint j = tid; j < pCount; j += stride)
            {
                const uint2 pair = pxgArenaLdUint2(table.pairs + j * 8u);
                avbdSurfQueryPairWgsl(table, cloth.triVertIndices, pair.x, pair.y, dt);
            }
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfacePrepSeedLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfCountersWgsl = iter.counters;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);

    if (phase == 0u)
    {
        if (table.disableSelfCollision != 0u || table.featureCount == 0u || table.featureCapacity == 0u || pxgArenaU(table.diagnostics + 12u) != 0u)
            return;
        for (uint v = tid; v < table.count; v += stride)
            avbdSurfPackPlaneRangeWgsl(table, v);
        if (tid == 0u)
        {
            const uint fcNow = pxgArenaU(table.featureCount);
            const uint ffNow = pxgArenaU(table.forceFeatCount);
            const uint pCount = pxgArenaU(table.pairCount);
            const uint plNow = pxgArenaU(table.planeCount);
            pxgArenaAtomicMaxU(table.diagnostics + 16u, fcNow);
            if (fcNow != 0u)
                pxgArenaAtomicAddU(table.diagnostics + 20u, 1u);
            if (table.failure != 0u &&
                (fcNow > (table.featureCapacity / 5u) * 3u ||
                 ffNow > (table.featureCapacity / 5u) * 3u ||
                 pCount > (table.pairCapacity / 5u) * 3u ||
                 plNow > ((6u * table.featureCapacity) / 5u) * 3u))
                pxgArenaAtomicOr(table.failure + 8u, 1u << (table.slot & 31u));
        }
    }
    else
    {
        const uint diagErr = pxgArenaU(table.diagnostics + 12u);
        if (diagErr != 0u)
        {
            if (tid == 0u)
            {
                pxgArenaAtomicOr(table.failure, diagErr);
                pxgArenaAtomicOr(gSurfCountersWgsl + 60u, 2u);
            }
            return;
        }
        avbdSurfSeedWgsl(table, cloth.positionInvMass, tid, stride);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterRecenterLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfCountersWgsl = iter.counters;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (phase == 5u)
    {
        const uint diagErr = pxgArenaU(table.diagnostics + 12u);
        if (diagErr != 0u)
        {
            if (tid == 0u)
            {
                pxgArenaAtomicOr(table.failure, diagErr);
                pxgArenaSetU(gSurfCountersWgsl + 60u, pxgArenaU(gSurfCountersWgsl + 60u) | 2u);
            }
            return;
        }
        avbdSurfSeedWgsl(table, cloth.positionInvMass, tid, stride);
        return;
    }
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;

    if (phase == 0u)
    {
        avbdSurfRecenterEndPlanesWgsl(table, tid, stride);
    }
    else if (phase == 1u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 accepted = pxgArenaLdFloat4(cloth.positionInvMass + v * 16u);
            if (accepted.w > 0.0f)
            {
                const float4 st = pxgArenaLdFloat4(table.startInvMass + v * 16u);
                const PxgVec3 np = avbdSurfProjectOgcFastWgsl<true, true>(table, cloth.positionInvMass, v,
                    pxgArenaLdVec3(table.seeds + v * 12u), pxgVec3(accepted.x, accepted.y, accepted.z));
                pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(np.x, np.y, np.z, accepted.w));
                pxgArenaStFloat4(table.snapshot4 + v * 16u, float4(np.x - st.x, np.y - st.y, np.z - st.z, pxgArenaF(table.hatPos + v * 16u + 12u)));
            }
        }
    }
    else if (phase == 2u)
    {
        avbdSurfRecenterEndPlanesWgsl(table, tid, stride);
    }
    else if (phase == 3u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 xf = pxgArenaLdFloat4(cloth.positionInvMass + v * 16u);
            const float4 st = pxgArenaLdFloat4(table.startInvMass + v * 16u);
            const float guard = pxgArenaF(table.hatPos + v * 16u + 12u);
            if (xf.w != 0.0f)
            {
                const PxgVec3 r = pxgArenaLdVec3(table.residual + v * 12u);
                pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(r.x, r.y, r.z, xf.w));
                pxgArenaStFloat4(table.snapshot4 + v * 16u, float4(r.x - st.x, r.y - st.y, r.z - st.z, guard));
            }
            else
            {
                pxgArenaStFloat4(table.snapshot4 + v * 16u, float4(0.0f, 0.0f, 0.0f, guard));
            }
        }
    }
    else
    {
        const uint beg = pxgArenaU(table.colorEnds + param * 4u);
        const uint end = pxgArenaU(table.colorEnds + (param + 1u) * 4u);
        for (uint j = beg + tid; j < end; j += stride)
        {
            const uint id = pxgArenaU(table.order + j * 4u);
            const float4 pf = pxgArenaLdFloat4(cloth.positionInvMass + id * 16u);
            const float4 st = pxgArenaLdFloat4(table.startInvMass + id * 16u);
            pxgArenaStFloat4(table.snapshot4 + id * 16u, float4(pf.x - st.x, pf.y - st.y, pf.z - st.z, pxgArenaF(table.hatPos + id * 16u + 12u)));
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterNodeLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
        gSurfLivePosesWgsl = iter.livePoses;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const uint beg = pxgArenaU(table.colorEnds + colorIdx * 4u);
    const uint end = pxgArenaU(table.colorEnds + (colorIdx + 1u) * 4u);
    for (uint j = beg + tid; j < end; j += stride)
        avbdSurfSolveNodeImplWgsl<false, false>(table, cloth.positionInvMass, pxgArenaU(table.order + j * 4u), dt, false, gSurfLivePosesWgsl);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfaceIterNodeLeanLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint colorIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
    const uint beg = pxgArenaU(table.colorEnds + colorIdx * 4u);
    const uint end = pxgArenaU(table.colorEnds + (colorIdx + 1u) * 4u);
    for (uint j = beg + tid; j < end; j += stride)
        avbdSurfSolveNodeImplWgsl<false, true>(table, cloth.positionInvMass, pxgArenaU(table.order + j * 4u), dt, false, 0u);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterResidualLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
        gSurfLivePosesWgsl = iter.livePoses;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    for (uint v = tid; v < table.count; v += stride)
        avbdSurfSolveNodeImplWgsl<true, false>(table, cloth.positionInvMass, v, dt, false, gSurfLivePosesWgsl);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfaceIterResidualLeanLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
    for (uint v = tid; v < table.count; v += stride)
        avbdSurfSolveNodeImplWgsl<true, true>(table, cloth.positionInvMass, v, dt, false, 0u);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void avbdGpuSurfaceIterBasisLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfLevelWgsl = avbdSurfLdLevelWgsl(tbl.levelsBase + lvlIdx * 72u);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const AvbdSurfLevelWgsl level = gSurfLevelWgsl;
    const float dt = gSurfDtWgsl;
    const uint tid = gid.x * 64u + gtid.x;
    const uint stride = max(64u, pxgGridDimX() * 64u);
    if (phase == 0u)
    {
        for (uint i = tid; i < level.count; i += stride)
            avbdSurfRestrictBasisWgsl(table, cloth.positionInvMass, dt, level, i);
    }
    else
    {
        for (uint v = tid; v < table.count; v += stride)
            pxgArenaStVec3(table.residual + v * 12u, avbdSurfProlongBasisPosWgsl(table, cloth.positionInvMass, level, v));
    }
}

[shader("compute")]
[numthreads(32, 1, 1)]
void avbdGpuSurfaceRestrictLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint mode,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
        gSurfLevelWgsl = avbdSurfLdLevelWgsl(tbl.levelsBase + lvlIdx * 72u);
        gSurfDtWgsl = iter.dt;
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    const AvbdSurfLevelWgsl level = gSurfLevelWgsl;
    const bool skipBasis = (mode == 0u) && pxgWgUniformB(
        (table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u);
    const bool skipNoRows = (mode != 0u) && pxgWgUniformB(table.nrRows == 0u || pxgArenaU(table.nrRows) == 0u);
    const uint i = gid.x;
    if (skipBasis || skipNoRows || i >= pxgWgUniform(level.count))
        return;
    const uint lane = gtid.x;
    const float dt = gSurfDtWgsl;
    const uint beg = pxgArenaU(level.offsets + i * 4u);
    const uint end = pxgArenaU(level.offsets + (i + 1u) * 4u);
    float4 accG = float4(0.0f, 0.0f, 0.0f, 0.0f);
    float accExtra = 0.0f;
    for (uint j = beg + lane; j < end; j += 32u)
    {
        const uint tv = pxgArenaU(level.terms + j * 8u);
        const float tw = pxgArenaF(level.terms + j * 8u + 4u);
        const float inv = pxgArenaF(table.state + tv * 40u + 36u);
        if (inv > 0.0f)
        {
            const float m = tw / inv;
            const PxgVec3 res = pxgArenaLdVec3(table.residual + tv * 12u);
            if (mode == 0u)
            {
                const PxgVec3 force = res * tw;
                accG += float4(force.x, force.y, force.z, m);
                accExtra += pxgArenaF(table.snapshot + tv * 12u) * tw;
            }
            else if (mode == 1u)
            {
                const PxgVec3 force = res * tw;
                accG += float4(force.x, force.y, force.z, m);
            }
            else
            {
                const PxgVec3 force = res * m;
                accG += float4(force.x, force.y, force.z, m);
            }
        }
    }
    gSurfRestrictAWgsl[lane] = accG;
    gSurfRestrictBWgsl[lane] = accExtra;
    [unroll]
    for (uint s = 16u; s > 0u; s >>= 1u)
    {
        GroupMemoryBarrierWithGroupSync();
        if (lane < s)
        {
            gSurfRestrictAWgsl[lane] += gSurfRestrictAWgsl[lane + s];
            gSurfRestrictBWgsl[lane] += gSurfRestrictBWgsl[lane + s];
        }
    }
    if (lane == 0u)
    {
        accG = gSurfRestrictAWgsl[0];
        accExtra = gSurfRestrictBWgsl[0];
        const float mass = accG.w;
        const PxgVec3 g = pxgVec3(accG.x, accG.y, accG.z);
        if (mode == 0u)
        {
            const float dampFactor = 1.0f + max(0.0f, table.elasticDamp / dt);
            const float diag = pxgArenaF(level.diagonal + i * 4u) * dampFactor + accExtra + mass / (dt * dt);
            pxgArenaStVec3(level.delta + i * 12u, (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero());
        }
        else if (mode == 1u)
        {
            const float diag = pxgArenaF(level.diagonal + i * 4u) + mass / (dt * dt);
            pxgArenaStVec3(level.delta + i * 12u, (diag > 0.0f) ? (g * (1.0f / diag)) : pxgVec3Zero());
        }
        else
        {
            pxgArenaStVec3(level.delta + i * 12u, (mass > 0.0f) ? (g * (1.0f / mass)) : pxgVec3Zero());
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfaceIterDualLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint flags,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        const AvbdSurfTableWgsl tbl = avbdSurfLdTableWgsl(tablePtr);
        gSurfTableWgsl = tbl;
        gSurfClothWgsl = avbdSurfLdClothWgsl(cloths, tbl.slot);
    }
    GroupMemoryBarrierWithGroupSync();
    const AvbdSurfTableWgsl table = gSurfTableWgsl;
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = gSurfClothWgsl;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    avbdSurfDualExWgsl(table, cloth.positionInvMass, tid, stride, 1.5f, flags);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void avbdGpuSurfacePublishAllLaunch(
    uint sharedDesc,
    uint tables,
    uint nbTables,
    uint cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint a = gid.y;
    if (a >= nbTables) return;
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + a * AVBD_SURF_TABLE_STRIDE);
    if (sheet.solvedStandalone != 0u && pxgArenaU(sheet.solvedStandalone) != 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && pxgArenaU(sheet.diagnostics + 12u) != 0u)
    {
        pxgArenaAtomicOr(sheet.failure, pxgArenaU(sheet.diagnostics + 12u));
        pxgArenaSetU(iter.counters + 60u, pxgArenaU(iter.counters + 60u) | 2u);
    }
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, sheet.slot);
    avbdSurfPublishWgsl(sheet, cloth, iter.dt, tid, stride, 0.0f);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void writeSurfaceQueryDistance(
    uint cloths,
    uint ids,
    uint elements,
    uint travel,
    uint distances,
    uint n,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const uint i = gid.x * 64u + gtid.x;
    if (i < n)
    {
        const uint slot = pxgArenaU(ids + i * 4u);
        const float origOffset = pxgArenaF(cloths + slot * 400u + 388u);
        const float tr = pxgArenaF(travel + slot * 4u);
        const uint elem = pxgArenaU(elements + slot * 4u);
        pxgArenaSetF(distances + elem * 4u, origOffset + tr);
    }
}

#endif // PXG_WGSL

#endif // PXG_SOLVER_AVBD_SURFACE_SLANG_H
