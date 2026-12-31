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
    uint k, inout PxgVec3 g, inout PxgMat33 H, float maxTravel)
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
        const float released = (u * (shape2 + ratio) / T + l * ratio) / (1.0f + sqrt(arm2) * maxTravel / J);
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

// ===========================================================================
// SPIR-V (Vulkan 1.2) implementation
// ===========================================================================
#if !PXG_WGSL

uint avbdSurfAtomicExchSpv(uint* p, uint v) { uint oldV = 0u; InterlockedExchange(*p, v, oldV); return oldV; }
uint avbdSurfAtomicMaxSpv(uint* p, uint v) { uint oldV = 0u; InterlockedMax(*p, v, oldV); return oldV; }

// Exact MSVC x64 ABI mirrors (verified via offsetof probe)
struct AvbdSurfShellRestSpv
{
    uint kind;        // 0
    PxgVec3 shape[3]; // 4..39
    float area;       // 40
    float length;     // 44
    float restCos;    // 48
    float restSin;    // 52
}; // 56

struct AvbdSurfElementSpv
{
    AvbdSurfShellRestSpv rest; // 0..55
    uint node[4];              // 56..71
    float mu;                  // 72
    float lambda;              // 76
    float bend;                // 80
}; // 84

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
    uint faces;                       // 120
    uint leaves;                      // 124
    uint featureCapacity;             // 128
    uint epoch;                       // 132
    uint* selfHeads;                  // 136
    uint* featureCount;               // 144
    AvbdSurfBox* boxes;               // 152
    AvbdSurfBox* faceBoxes;           // 160
    AvbdSurfFeatureSpv* features;     // 168
    PxgVec3* seeds;                   // 176
    PxgVec3* snapshot;                // 184
    uint* nodeColor;                  // 192
    uint4* planeRanges;               // 200
    float4* planes;                   // 208
    uint* planeRows;                  // 216
    uint* forceRefs;                  // 224
    uint* planeCount;                 // 232
    float* planeShift;                // 240
    uint2* pairs;                     // 248
    uint* pairCount;                  // 256 (points to u64; low 32 at [0], high 32 at [1])
    uint pairCapacity;                // 264
    uint padPairCap;                  // 268
    AvbdSurfLevelSpv levels[3];       // 272..487 (3 * 72 = 216)
    PxgVec3* residual;                // 488
    PxgVec3* supportNormals;          // 496
    AvbdGpuCouplingRow* couplingRows; // 504
    uint* coupleHeads;                // 512
    AvbdGpuFemAttachRow* femAttachRows; // 520
    uint* femAttachHeads;             // 528
    uint* dynamicCount;               // 536
    uint* femAttachCount;             // 544
    uint* solvedStandalone;           // 552
    uint numRigidBodies;              // 560
    uint hasJoints;                   // 564
    PxgVec3 gravity;                  // 568
    float linearDamping;              // 580
    float maxLinearVelocity;          // 584
    float elasticDamp;                // 588
    float bendDamp;                   // 592
    uint padBendDamp;                 // 596
    AvbdSurfAttachRowSpv* attachRows; // 600
    uint* attachHeads;                // 608
    uint attachCount;                 // 616
    uint padEnd;                      // 620
}; // 624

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

void avbdSurfElasticSeedSpv(AvbdSurfTableSpv t, float4* posArr, uint i)
{
    PxgVec3 elastic = pxgVec3Zero();
    PxgMat33 unused = avbdVolMat33Diag(0.0f);
    const uint beg = t.offsets[i];
    const uint end = t.offsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = t.refs[j];
        const AvbdSurfElementSpv e = t.elements[ref >> 2u];
        if (e.rest.kind != 0u)
            continue;
        const float4 p0 = posArr[e.node[0]];
        const float4 p1 = posArr[e.node[1]];
        const float4 p2 = posArr[e.node[2]];
        if (!avbdSurfMembrane(false, e.rest.shape[0], e.rest.shape[1], e.rest.shape[2],
                e.rest.area, e.mu, e.lambda,
                pxgVec3(p0.x, p0.y, p0.z), pxgVec3(p1.x, p1.y, p1.z), pxgVec3(p2.x, p2.y, p2.z),
                ref & 3u, elastic, unused, 0.0f))
            pxgAtomicAdd(t.diagnostics + 3u, 1u);
    }
    t.residual[i] = elastic;
}

PxgVec3 avbdSurfDeltaSpv(AvbdSurfTableSpv t, AvbdSurfRigidRowSpv row, float4* posArr)
{
    PxgVec3 d = row.rigidTravel * -1.0f;
    for (uint k = 0u; k < row.arity; ++k)
    {
        const uint v = row.vertices[k];
        const float4 p = posArr[v];
        d = d + (pxgVec3(p.x, p.y, p.z) - t.state[v].start) * avbdSurfVec3Comp(row.weights, k);
    }
    return d;
}

bool avbdSurfRedundantVertexSpv(AvbdSurfTableSpv t, uint v, PxgVec3 n, PxgVec3 rigidPoint, PxgVec3 relTravel)
{
    const uint beg = t.offsets[v];
    const uint end = t.offsets[v + 1u];
    if (end - beg > 64u)
        return false;
    const PxgVec3 x = t.state[v].start;
    uint faces = 0u;
    uint sharedEdges = 0u;
    PxgVec3 axis = pxgVec3Zero();
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = t.refs[j];
        const uint id = ref >> 2u;
        const uint k = ref & 3u;
        if (id >= t.faces)
        {
            if (k >= 2u) ++sharedEdges;
            continue;
        }
        const AvbdSurfElementSpv tri = t.elements[id];
        const PxgVec3 a = t.state[tri.node[(k + 1u) % 3u]].start - x;
        const PxgVec3 b = t.state[tri.node[(k + 2u) % 3u]].start - x;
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
    return (faces >= 3u) && (faces == sharedEdges);
}

bool avbdSurfSeedRowSpv(AvbdSurfTableSpv t, inout AvbdSurfRigidRowSpv row, uint i, float dt)
{
    float w = row.rigidMobility;
    for (uint k = 0u; k < row.arity; ++k)
    {
        const float wk = avbdSurfVec3Comp(row.weights, k);
        w += wk * wk * t.state[row.vertices[k]].invMass;
    }
    if (!(w > 0.0f))
        return false;
    const float invWDt2 = 1.0f / (w * dt * dt);
    row.rho = AVBD_CONTACT_CONDITIONING * invWDt2;
    PxgVec3 trial = row.rigidTravel * -1.0f;
    for (uint k = 0u; k < row.arity; ++k)
    {
        const AvbdSurfStateSpv st = t.state[row.vertices[k]];
        trial = trial + (st.hat - st.start) * avbdSurfVec3Comp(row.weights, k);
    }
    const float motion = pxgDot(trial, row.normal);
    const float gap = row.gap + motion;
    row.dual = row.normal * (min(0.0f, gap) * invWDt2);
    row.seedImpulseDt = pxgVec3Zero();
    row.seedInverseMobility = 0.0f;
    for (uint k = 0u; k < row.arity; ++k)
        row.next[k] = avbdSurfAtomicExchSpv(t.heads + row.vertices[k], i * 3u + k);
    return true;
}

PxgVec3 avbdSurfAdmissibleRigidSpv(bool useHat, AvbdSurfTableSpv t, float4* posArr, uint id, PxgVec3 pIn)
{
    PxgVec3 p = pIn;
    for (uint ref = t.heads[id]; ref != PXG_MAX_U32;)
    {
        const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
        const uint slot = ref % 3u;
        if (row.isDynamic == 0u)
        {
            if (row.arity == 1u || row.isHalfSpace != 0u)
            {
                const float gap = pxgDot(row.normal, p - row.endPoint) - row.restOffset;
                if (gap < 0.0f)
                    p = p - row.normal * gap;
            }
            else if (row.arity == 3u)
            {
                const float wk = avbdSurfVec3Comp(row.weights, slot);
                if (wk > 0.0f)
                {
                    PxgVec3 cp = pxgVec3Zero();
                    float w2 = 0.0f;
                    for (uint j = 0u; j < 3u; ++j)
                    {
                        const float wj = avbdSurfVec3Comp(row.weights, j);
                        w2 += wj * wj;
                        PxgVec3 xj;
                        if (j == slot)
                            xj = p;
                        else if (useHat)
                            xj = t.state[row.vertices[j]].hat;
                        else
                        {
                            const float4 pf = posArr[row.vertices[j]];
                            xj = pxgVec3(pf.x, pf.y, pf.z);
                        }
                        cp = cp + xj * wj;
                    }
                    const float gap = pxgDot(row.normal, cp - row.endPoint) - row.restOffset;
                    if (gap < 0.0f && w2 > 0.0f)
                        p = p - row.normal * (gap * (wk / w2));
                }
            }
        }
        ref = row.next[slot];
    }
    return p;
}

void avbdSurfRestrictElasticSpv(AvbdSurfTableSpv t, float dt, uint i)
{
    const AvbdSurfLevelSpv level = t.levels[2];
    PxgVec3 g = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = level.offsets[i];
    const uint end = level.offsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level.terms[j];
        const float inv = t.state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            g = g + t.residual[term.vertex] * term.weight;
            mass += term.weight / inv;
        }
    }
    const float diag = level.diagonal[i] + mass / (dt * dt);
    level.delta[i] = (diag > 0.0f) ? (g * (1.0f / diag)) : pxgVec3Zero();
}

void avbdSurfSeedRowSlipSpv(AvbdSurfTableSpv t, uint rowIdx)
{
    AvbdSurfRigidRowSpv row = t.rows[rowIdx];
    if (row.arity == 0u || row.slot != t.slot)
        return;
    float w = row.rigidMobility;
    PxgVec3 trial = row.rigidTravel * -1.0f;
    PxgVec3 elastic = pxgVec3Zero();
    const AvbdSurfLevelSpv level = t.levels[2];
    for (uint k = 0u; k < row.arity; ++k)
    {
        const uint v = row.vertices[k];
        const AvbdSurfStateSpv st = t.state[v];
        const float wk = avbdSurfVec3Comp(row.weights, k);
        w += wk * wk * st.invMass;
        trial = trial + (st.hat - st.start) * wk;
        const AvbdSurfBasisNodeSpv b = level.interpolation[v];
        PxgVec3 el = pxgVec3Zero();
        for (uint c = 0u; c < 4u; ++c)
            el = el + level.delta[b.id[c]] * b.w[c];
        elastic = elastic + el * wk;
    }
    if (!(w > 0.0f))
        return;
    const float motion = pxgDot(trial, row.normal);
    const float gap = row.gap + motion;
    const float load = pxgDot(elastic, row.normal) - gap;
    if (load > 0.0f)
    {
        const PxgVec3 slip = trial - row.normal * motion;
        const float len = sqrt(pxgDot(slip, slip));
        if (len > 0.0f)
        {
            t.rows[rowIdx].seedImpulseDt = slip * (-min(1.0f, row.friction * load / len) / w);
            t.rows[rowIdx].seedInverseMobility = 1.0f / w;
        }
    }
}

PxgVec3 avbdSurfSlipSeedSpv(AvbdSurfTableSpv t, uint i)
{
    const AvbdSurfStateSpv st = t.state[i];
    PxgVec3 slide = pxgVec3Zero();
    float leverage = 0.0f;
    for (uint ref = t.heads[i]; ref != PXG_MAX_U32;)
    {
        const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
        const uint k = ref % 3u;
        const float wt = avbdSurfVec3Comp(row.weights, k);
        slide = slide + row.seedImpulseDt * (st.invMass * wt);
        leverage += wt * st.invMass * row.seedInverseMobility;
        ref = row.next[k];
    }
    return slide * (1.0f / max(1.0f, leverage));
}

void avbdSurfRestrictSlipSpv(AvbdSurfTableSpv t, uint i)
{
    const AvbdSurfLevelSpv level = t.levels[0];
    PxgVec3 sum = pxgVec3Zero();
    float mass = 0.0f;
    const uint beg = level.offsets[i];
    const uint end = level.offsets[i + 1u];
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level.terms[j];
        const float inv = t.state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            const float m = term.weight / inv;
            sum = sum + t.residual[term.vertex] * m;
            mass += m;
        }
    }
    level.delta[i] = (mass > 0.0f) ? (sum * (1.0f / mass)) : pxgVec3Zero();
}

PxgVec3 avbdSurfPredictOnSupportSpv(AvbdSurfTableSpv t, float4* posArr, uint i)
{
    if (*t.nrRows == 0u)
        return t.state[i].hat;
    const AvbdSurfLevelSpv level = t.levels[0];
    const AvbdSurfBasisNodeSpv b = level.interpolation[i];
    PxgVec3 slip = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
        slip = slip + level.delta[b.id[k]] * b.w[k];
    PxgVec3 seed = avbdSurfAdmissibleRigidSpv(true, t, posArr, i, t.state[i].hat + slip);
    const float invM = t.state[i].invMass;
    if (invM > 0.0f)
    {
        for (uint ref = t.heads[i]; ref != PXG_MAX_U32;)
        {
            const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
            if (row.isDynamic != 0u)
            {
                const float pen = row.gap + pxgDot(row.normal, (seed - t.state[i].start) - row.rigidTravel);
                if (pen < 0.0f)
                {
                    const float share = invM / (invM + row.rigidMobility);
                    seed = seed - row.normal * (pen * share);
                }
            }
            ref = row.next[ref % 3u];
        }
        if (uint64_t(t.coupleHeads) != 0ull && uint64_t(t.couplingRows) != 0ull)
        {
            for (uint ref = t.coupleHeads[i]; ref != PXG_MAX_U32;)
            {
                const AvbdGpuCouplingRow row = t.couplingRows[ref >> 2u];
                if ((row.flags & (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT)) ==
                    (AVBD_COUPLE_ACTIVE | AVBD_COUPLE_CONTACT))
                {
                    const float pen = row.gap + pxgDot(row.normal, seed - t.state[i].start);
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

void avbdSurfCertifyPairSpv(AvbdSurfTableSpv t, uint split, uint size, uint ids[6], float dt)
{
    const PxgVec3 origin = t.state[ids[0]].start;
    const bool material = (split == 3u);
    const float eps = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(origin));
    const float sep = t.ogcSep;
    const float budget = (material ? max(3.0f * t.radius, 2.0f * sep + t.radius) : (2.0f * t.radius)) + 2.0f * eps;
    PxgVec3 x[6];
    PxgVec3 y[6];
    PxgVec3 ea[3];
    PxgVec3 eb[3];
    PxgVec3 c0 = pxgVec3Zero();
    PxgVec3 c1 = pxgVec3Zero();
    for (uint k = 0u; k < size; ++k)
    {
        x[k] = t.state[ids[k]].start - origin;
        y[k] = t.seeds[ids[k]] - origin;
        if (k < split) c0 = c0 + x[k];
        else c1 = c1 + x[k];
    }
    const uint na = split;
    const uint nb = size - split;
    for (uint k = 0u; k < na; ++k) ea[k] = x[(k + 1u) % na] - x[k];
    for (uint k = 0u; k < nb; ++k) eb[k] = x[split + (k + 1u) % nb] - x[split + k];
    AvbdSurfPairAxis best;
    best.n = pxgVec3Zero();
    best.startA = 0.0f; best.startB = 0.0f; best.endA = 0.0f; best.endB = 0.0f;
    best.room = -PXG_MAX_F32;
    best.gap = 0.0f;

    PxgVec3 initAxes[5];
    initAxes[0] = c0 * (1.0f / float(na)) - c1 * (1.0f / float(nb));
    const PxgVec3 an = (na == 3u) ? pxgCross(ea[0], ea[1]) : pxgVec3Zero();
    const PxgVec3 bn = (nb == 3u) ? pxgCross(eb[0], eb[1]) : pxgVec3Zero();
    initAxes[1] = an;
    initAxes[2] = bn;
    uint nbInitAxes = 3u;
    if (na == 1u && nb == 2u)
    {
        const PxgVec3 e = eb[0];
        initAxes[3] = pxgCross(pxgCross(e, x[0] - x[1]), e);
        initAxes[4] = e;
        nbInitAxes = 5u;
    }
    for (uint aIdx = 0u; aIdx < nbInitAxes; ++aIdx)
        if (avbdSurfTryAxis(split, size, initAxes[aIdx], x, y, budget, best))
            return;
    for (uint j = 0u; j < nb; ++j)
    {
        for (uint p = 0u; p < na + 2u; ++p)
        {
            const PxgVec3 lhs = (p == 0u) ? bn : ((p == 1u) ? an : ea[p - 2u]);
            if (avbdSurfTryAxis(split, size, pxgCross(lhs, eb[j]), x, y, budget, best))
                return;
        }
    }
    for (uint i = 0u; i < na; ++i)
    {
        for (uint p = 0u; p < 2u; ++p)
        {
            const PxgVec3 lhs = (p == 0u) ? an : bn;
            if (avbdSurfTryAxis(split, size, pxgCross(lhs, ea[i]), x, y, budget, best))
                return;
        }
    }
    if (!(best.gap > 0.0f))
    {
        pxgAtomicAdd(t.diagnostics + 3u, 1u);
        return;
    }

    const float margin = 0.5f * min(best.gap, material ? max(eps, 0.05f * t.radius) : eps);
    const float plane = clamp(0.5f * (best.endA + best.endB), best.startB + margin, best.startA - margin);
    float coeff[6];
    float flr[6];
    float lower[6];
    float weightA = 0.0f;
    float weightB = 0.0f;
    uint planes = 0u;
    for (uint i = 0u; i < size; ++i)
    {
        const float d = pxgDot(x[i], best.n);
        flr[i] = min(0.0f, ((i < split) ? (plane - d) : (d - plane)) + margin);
        const float travel = ((i < split) ? 1.0f : -1.0f) * pxgDot(best.n, y[i] - x[i]);
        lower[i] = min(0.0f, travel) - t.radius - eps;
        if (lower[i] < flr[i]) planes |= (1u << i);
        coeff[i] = (i < split) ? ((d - best.startA <= eps) ? 1.0f : 0.0f)
                               : ((best.startB - d <= eps) ? 1.0f : 0.0f);
        if (i < split) weightA += coeff[i];
        else weightB += coeff[i];
    }
    float gapLower = best.gap;
    for (uint i = 0u; i < size; ++i)
    {
        coeff[i] /= (i < split) ? weightA : (-weightB);
        gapLower += abs(coeff[i]) * lower[i];
    }
    const bool force = material && (gapLower < sep + eps);
    float minA = PXG_MAX_F32, minB = PXG_MAX_F32;
    float limitA = PXG_MAX_F32, limitB = PXG_MAX_F32;
    for (uint k = 0u; k < size; ++k)
    {
        const float travel = ((k < split) ? 1.0f : -1.0f) * pxgDot(best.n, y[k] - x[k]);
        const float upper = max(0.0f, travel) + t.radius + eps - flr[k];
        if (k < split)
        {
            minA = min(minA, lower[k] - flr[k]);
            limitA = min(limitA, upper);
        }
        else
        {
            minB = min(minB, lower[k] - flr[k]);
            limitB = min(limitB, upper);
        }
    }
    if (!force && (planes == 0u || (minA + minB >= 0.0f)))
        return;
    for (uint k = 0u; k < size; ++k)
    {
        if (lower[k] - flr[k] <= ((k < split) ? limitA : limitB))
            planes |= (1u << k);
    }
    const uint rowIdx = pxgAtomicAdd(t.featureCount, 1u);
    if (rowIdx >= t.featureCapacity)
    {
        pxgAtomicAdd(t.diagnostics + 3u, 1u);
        return;
    }
    AvbdSurfFeatureSpv r;
    t.planeShift[rowIdx] = 0.0f;
    r.n = best.n;
    r.gap = best.gap;
    r.dual = pxgVec3Zero();
    r.split = split;
    r.size = size;
    float mobility = 0.0f;
    for (uint i = 0u; i < 6u; ++i)
    {
        r.ids[i] = 0u;
        r.next[i] = PXG_MAX_U32;
        r.weights[i] = 0.0f;
        r.floor[i] = 0.0f;
    }
    for (uint i = 0u; i < size; ++i)
    {
        r.floor[i] = flr[i];
        r.ids[i] = ids[i];
        r.weights[i] = coeff[i];
        mobility += coeff[i] * coeff[i] * t.state[ids[i]].invMass;
        if (((planes & (1u << i)) != 0u) || (force && coeff[i] != 0.0f))
            r.next[i] = avbdSurfAtomicExchSpv(t.selfHeads + ids[i], 6u * rowIdx + i);
    }
    r.rho = (force && mobility > 0.0f) ? (AVBD_CONTACT_CONDITIONING / (mobility * dt * dt)) : 0.0f;
    t.features[rowIdx] = r;
    pxgAtomicAdd(t.diagnostics + (material ? 6u : 7u), 1u);
}

void avbdSurfQueryPairSpv(AvbdSurfTableSpv t, uint4* triIndices, uint a, uint b, float dt)
{
    const uint4 p = triIndices[a];
    const uint4 q = triIndices[b];
    uint pa[3];
    uint qa[3];
    uint np = 0u;
    uint nq = 0u;
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint v = avbdSurfTriNode(p, k);
        const uint w = avbdSurfTriNode(q, k);
        if (v != q.x && v != q.y && v != q.z) pa[np++] = v;
        if (w != p.x && w != p.y && w != p.z) qa[nq++] = w;
    }
    if (np == 0u)
        return;
    uint ids[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
    for (uint i = 0u; i < np; ++i) ids[i] = pa[i];
    for (uint i = 0u; i < 3u; ++i) ids[np + i] = avbdSurfTriNode(q, i);
    avbdSurfCertifyPairSpv(t, np, np + 3u, ids, dt);
    if (np < 3u)
    {
        for (uint i = 0u; i < nq; ++i) ids[i] = qa[i];
        for (uint i = 0u; i < 3u; ++i) ids[nq + i] = avbdSurfTriNode(p, i);
        avbdSurfCertifyPairSpv(t, nq, nq + 3u, ids, dt);
    }
}

void avbdSurfAppendLeafPairsSpv(AvbdSurfTableSpv t, uint face, uint begin, AvbdSurfBox box)
{
    uint mask = 0u;
    const uint endOther = min(begin + 8u, t.faces);
    for (uint other = max(face + 1u, begin); other < endOther; ++other)
    {
        if (avbdSurfBoxOverlaps(box, t.faceBoxes[other]))
            mask |= (1u << (other - begin));
    }
    if (mask == 0u)
        return;
    const uint cnt = countbits(mask);
    const uint first = pxgAtomicAdd(t.pairCount, cnt);
    if (first + cnt > t.pairCapacity)
    {
        pxgAtomicAdd(t.diagnostics + 3u, 1u);
        return;
    }
    uint index = first;
    while (mask != 0u)
    {
        t.pairs[index++] = uint2(face, begin + firstbitlow(mask));
        mask &= (mask - 1u);
    }
}

void avbdSurfBoundFaceSpv(AvbdSurfTableSpv t, uint f, uint4* triIndices, float dt)
{
    const uint4 tri = triIndices[f];
    AvbdSurfBox b = avbdSurfBoxEmpty();
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint v = avbdSurfTriNode(tri, k);
        const PxgVec3 st = t.state[v].start;
        const PxgVec3 sd = t.seeds[v];
        AvbdSurfBox vb;
        vb.lo = avbdSurfVec3Min(st, sd);
        vb.hi = avbdSurfVec3Max(st, sd);
        b = avbdSurfBoxMerge(b, vb);
    }
    const float sep = t.ogcSep;
    const float m = max(1.5f * t.radius, sep + 0.5f * t.radius) +
        8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(avbdSurfVec3Max(avbdSurfVec3Abs(b.lo), avbdSurfVec3Abs(b.hi))));
    const PxgVec3 margin = pxgVec3(m, m, m);
    AvbdSurfBox fb;
    fb.lo = b.lo - margin;
    fb.hi = b.hi + margin;
    t.faceBoxes[f] = fb;
    for (uint k = 0u; k < 3u; ++k)
    {
        uint ids[6] = {
            avbdSurfTriNode(tri, k),
            avbdSurfTriNode(tri, (k + 1u) % 3u),
            avbdSurfTriNode(tri, (k + 2u) % 3u),
            0u, 0u, 0u
        };
        avbdSurfCertifyPairSpv(t, 1u, 3u, ids, dt);
    }
}

void avbdSurfBoundLeafSpv(AvbdSurfTableSpv t, uint l)
{
    AvbdSurfBox b = avbdSurfBoxEmpty();
    const uint endF = min(8u * l + 8u, t.faces);
    for (uint f = 8u * l; f < endF; ++f)
        b = avbdSurfBoxMerge(b, t.faceBoxes[f]);
    t.boxes[t.leaves + l] = b;
}

void avbdSurfCollectPairsSpv(AvbdSurfTableSpv t, uint a)
{
    uint stack[32];
    uint top = 1u;
    stack[0] = 1u;
    const AvbdSurfBox box = t.faceBoxes[a];
    while (top > 0u)
    {
        const uint node = stack[--top];
        if (!avbdSurfBoxOverlaps(box, t.boxes[node]))
            continue;
        if (node >= t.leaves)
        {
            const uint begin = (node - t.leaves) * 8u;
            avbdSurfAppendLeafPairsSpv(t, a, begin, box);
        }
        else
        {
            stack[top++] = node * 2u + 1u;
            stack[top++] = node * 2u;
        }
    }
}

void avbdSurfPackPlaneRangeSpv(AvbdSurfTableSpv t, uint v)
{
    uint cnt = 0u;
    for (uint ref = t.selfHeads[v]; ref != PXG_MAX_U32; ref = t.features[ref / 6u].next[ref % 6u])
        ++cnt;
    const uint first = (cnt > 0u) ? pxgAtomicAdd(t.planeCount, cnt) : 0u;
    uint entry = first;
    uint force = first;
    for (uint ref = t.selfHeads[v]; ref != PXG_MAX_U32;)
    {
        const uint id = ref / 6u;
        const uint k = ref % 6u;
        const AvbdSurfFeatureSpv row = t.features[id];
        const bool second = (k >= row.split);
        const PxgVec3 pn = second ? (row.n * -1.0f) : row.n;
        t.planes[entry] = float4(pn.x, pn.y, pn.z, row.floor[k]);
        t.planeRows[entry++] = 2u * id + (second ? 1u : 0u);
        if (row.rho != 0.0f && row.weights[k] != 0.0f)
            t.forceRefs[force++] = ref;
        ref = row.next[k];
    }
    t.planeRanges[v] = uint4(first, entry, force, 0u);
}

float avbdSurfPlaneFloorSpv(AvbdSurfTableSpv t, uint entry, float original, bool seedOnly)
{
    const uint code = t.planeRows[entry];
    const uint featIdx = code >> 1u;
    float base = original;
    if (seedOnly)
    {
        const AvbdSurfFeatureSpv feat = t.features[featIdx];
        if (feat.split == 3u && feat.rho > 0.0f)
        {
            const float pad = 0.5f * (min(feat.gap, t.ogcSep) - min(feat.gap, 0.05f * t.radius));
            base = min(0.0f, original + max(0.0f, pad));
        }
    }
    const float shift = t.planeShift[featIdx];
    return base + (((code & 1u) != 0u) ? (-shift) : shift);
}

void avbdSurfBuildOgcSpv(AvbdSurfTableSpv t, AvbdSurfClothViewSpv fc, float dt, uint tid, uint stride)
{
    if (tid == 0u)
    {
        *t.featureCount = 0u;
        t.pairCount[0] = 0u;
        t.pairCount[1] = 0u;
        *t.planeCount = 0u;
    }
    if (*t.nrRows != 0u)
    {
        const uint nr = min(*t.nrRows, t.capacity);
        for (uint i = tid; i < t.levels[2].count; i += stride)
            avbdSurfRestrictElasticSpv(t, dt, i);
        pxgStorageGroupBarrier();
        for (uint i = tid; i < nr; i += stride)
            avbdSurfSeedRowSlipSpv(t, i);
        pxgStorageGroupBarrier();
        for (uint v = tid; v < t.count; v += stride)
            t.residual[v] = avbdSurfSlipSeedSpv(t, v);
        pxgStorageGroupBarrier();
        for (uint i = tid; i < t.levels[0].count; i += stride)
            avbdSurfRestrictSlipSpv(t, i);
        pxgStorageGroupBarrier();
    }
    for (uint v = tid; v < t.count; v += stride)
    {
        t.selfHeads[v] = PXG_MAX_U32;
        t.seeds[v] = (t.state[v].invMass > 0.0f)
            ? avbdSurfPredictOnSupportSpv(t, fc.positionInvMass, v)
            : t.state[v].start;
    }
    pxgStorageGroupBarrier();
    for (uint f = tid; f < t.faces; f += stride)
        avbdSurfBoundFaceSpv(t, f, fc.triVertIndices, dt);
    pxgStorageGroupBarrier();
    for (uint l = tid; l < t.leaves; l += stride)
        avbdSurfBoundLeafSpv(t, l);
    pxgStorageGroupBarrier();
    for (uint base = t.leaves >> 1u; base > 0u; base >>= 1u)
    {
        for (uint j = tid; j < base; j += stride)
        {
            const uint node = base + j;
            t.boxes[node] = avbdSurfBoxMerge(t.boxes[2u * node], t.boxes[2u * node + 1u]);
        }
        pxgStorageGroupBarrier();
    }
    for (uint a = tid; a < t.faces; a += stride)
        avbdSurfCollectPairsSpv(t, a);
    pxgStorageGroupBarrier();
    const uint pCount = t.pairCount[0];
    if (pCount > t.pairCapacity)
        return;
    for (uint j = tid; j < pCount; j += stride)
    {
        const uint2 pair = t.pairs[j];
        avbdSurfQueryPairSpv(t, fc.triVertIndices, pair.x, pair.y, dt);
    }
    pxgStorageGroupBarrier();
    if (t.diagnostics[3] != 0u)
        return;
    for (uint v = tid; v < t.count; v += stride)
        avbdSurfPackPlaneRangeSpv(t, v);
    pxgStorageGroupBarrier();
    if (tid == 0u)
    {
        const uint fcNow = *t.featureCount;
        avbdSurfAtomicMaxSpv(t.diagnostics + 4u, fcNow);
        if (fcNow != 0u)
            pxgAtomicAdd(t.diagnostics + 5u, 1u);
    }
}

PxgVec3 avbdSurfProjectOgcSpv(bool seedOnly, AvbdSurfTableSpv t, float4* posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    const PxgVec3 start = t.state[id].start;
    const PxgVec3 travel = t.seeds[id] - start;
    const float travelSq = pxgDot(travel, travel);
    const float guard = 4.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
    const uint4 range = t.planeRanges[id];

    PxgVec3 p = avbdSurfClipCapsule(start, travel, travelSq, t.radius, pIn);
    const PxgVec3 disp = p - accepted;
    float fraction = 1.0f;
    PxgVec3 hitNormal = pxgVec3Zero();
    bool hitPlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = t.planes[entry];
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float flr = avbdSurfPlaneFloorSpv(t, entry, plane.w, seedOnly);
        const float value = pxgDot(n, disp);
        if (value < 0.0f)
        {
            const float slack = pxgDot(n, accepted - start) - flr;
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
    slideCand = avbdSurfClipCapsule(start, travel, travelSq, t.radius, slideCand);
    const PxgVec3 slideDisp = slideCand - hitP;
    if (pxgDot(slideDisp, disp) <= 0.0f)
        return hitP;

    float slideFrac = 1.0f;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = t.planes[entry];
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float flr = avbdSurfPlaneFloorSpv(t, entry, plane.w, seedOnly);
        const float value = pxgDot(n, slideDisp);
        if (value < 0.0f)
        {
            const float slack = pxgDot(n, hitP - start) - flr;
            if (slack + value < 0.0f)
            {
                const float frac = max(0.0f, slack) / (-value);
                slideFrac = min(slideFrac, frac);
            }
        }
    }
    return hitP + slideDisp * slideFrac;
}

float avbdSurfSelfMotionSpv(AvbdSurfTableSpv t, AvbdSurfFeatureSpv r, float4* posArr, uint currentColor, uint dest)
{
    PxgVec3 disp = pxgVec3Zero();
    for (uint k = 0u; k < r.size; ++k)
    {
        const uint i = r.ids[k];
        PxgVec3 x;
        if (i != dest && t.nodeColor[i] == currentColor)
            x = t.snapshot[i];
        else
        {
            const float4 pf = posArr[i];
            x = pxgVec3(pf.x, pf.y, pf.z);
        }
        disp = disp + (x - t.state[i].start) * r.weights[k];
    }
    return pxgDot(r.n, disp);
}

void avbdSurfSolveStaticContactSpv(
    bool residualOnly, AvbdSurfTableSpv t, uint id,
    AvbdSurfStateSpv st, PxgVec3 p, float inertia,
    PxgVec3 g, PxgMat33 H, inout PxgVec3 dp,
    inout PxgVec3 staticNormal, inout PxgVec3 staticResidual,
    inout float extraStiff, inout bool hasStaticResidual)
{
    uint bestRow = PXG_MAX_U32;
    float bestPen = 0.0f;
    float bestGap = 0.0f;
    for (uint ref = t.heads[id]; ref != PXG_MAX_U32;)
    {
        const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
        if (row.isDynamic == 0u && row.arity == 1u)
        {
            const float gap = pxgDot(row.normal, p - row.endPoint) - row.restOffset;
            const float pen = gap + pxgDot(row.normal, dp);
            if (pen < bestPen) { bestPen = pen; bestGap = gap; bestRow = ref / 3u; }
        }
        ref = row.next[ref % 3u];
    }
    if (bestRow == PXG_MAX_U32)
        return;
    const AvbdSurfRigidRowSpv row = t.rows[bestRow];
    staticNormal = row.normal;
    PxgVec3 u = pxgVec3Zero();
    if (!avbdVolSolveNodal3(H, staticNormal * -1.0f, u))
        return;
    const float wn = pxgDot(staticNormal, u);
    if (!(wn > 0.0f))
        return;
    const float fn = bestPen / wn;
    const PxgVec3 dpNoFric = dp - u * fn;
    const PxgVec3 toTarget = st.start + row.rigidTravel - p;
    const PxgVec3 dpStick = toTarget - staticNormal * (pxgDot(staticNormal, toTarget) + bestGap);
    const PxgVec3 dsFree = dpNoFric - dpStick;
    const float dsLen = sqrt(pxgDot(dsFree, dsFree));
    const float cap = row.friction * (-fn);
    float alpha = 1.0f;
    if (cap > 0.0f)
    {
        if (dsLen > 0.0f)
        {
            const float q = pxgDot(dsFree, pxgMat33Transform(H, dsFree));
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
        const float hTrace = H.column0.x + H.column1.y + H.column2.z;
        const float hn = pxgDot(staticNormal, pxgMat33Transform(H, staticNormal));
        const float ht = max(inertia, 0.5f * (hTrace - hn));
        const PxgVec3 gT = g - staticNormal * pxgDot(staticNormal, g);
        const PxgVec3 slipVec = (toTarget * -1.0f) + staticNormal * pxgDot(staticNormal, toTarget);
        const float slipLen = sqrt(pxgDot(slipVec, slipVec));
        const float stCap = max(row.rho / AVBD_CONTACT_CONDITIONING, 2.0f * ht);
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
        extraStiff += max(max(row.rho, hn), stVal);
        hasStaticResidual = true;
    }
}

void avbdSurfSolveNodeSpv(
    bool residualOnly, AvbdSurfTableSpv t, float4* posArr, uint id,
    float dt, bool substepped, AvbdGpuLivePose* livePoses, bool seedPredict = false)
{
    const AvbdSurfStateSpv st = t.state[id];
    if (st.invMass == 0.0f)
    {
        if (residualOnly)
        {
            t.residual[id] = pxgVec3Zero();
            t.supportNormals[id] = pxgVec3Zero();
            t.snapshot[id] = pxgVec3Zero();
        }
        return;
    }
    const float4 pf = posArr[id];
    const PxgVec3 p = pxgVec3(pf.x, pf.y, pf.z);
    const float inertia = 1.0f / (dt * dt * st.invMass);
    const PxgVec3 dSeed = p - t.seeds[id];
    const PxgVec3 dStart = p - st.start;
    const float maxTravel = residualOnly ? 0.0f
        : (substepped
            ? (0.25f * t.radius + sqrt(pxgDot(dSeed, dSeed)))
            : (t.radius + sqrt(max(pxgDot(dStart, dStart), pxgDot(dSeed, dSeed)))));
    const PxgVec3 target = seedPredict ? t.seeds[id] : st.hat;
    PxgVec3 g = (p - target) * inertia;
    PxgMat33 H = avbdVolMat33Diag(inertia);
    float extraStiff = 0.0f;
    const bool needMetric = (!residualOnly) || (t.heads[id] != PXG_MAX_U32);

    const uint oBeg = t.offsets[id];
    const uint oEnd = t.offsets[id + 1u];
    for (uint j = oBeg; j < oEnd; ++j)
    {
        const uint ref = t.refs[j];
        const uint k = ref & 3u;
        const AvbdSurfElementSpv e = t.elements[ref >> 2u];
        const uint arity = (e.rest.kind == 0u) ? 3u : 4u;
        PxgVec3 x[4];
        for (uint a = 0u; a < arity; ++a)
        {
            const float4 pa = posArr[e.node[a]];
            x[a] = pxgVec3(pa.x, pa.y, pa.z);
        }
        if (e.rest.kind == 0u)
        {
            if (!avbdSurfMembrane(needMetric, e.rest.shape[0], e.rest.shape[1], e.rest.shape[2],
                    e.rest.area, e.mu, e.lambda, x[0], x[1], x[2], k, g, H, maxTravel))
            {
                if (seedPredict) continue;
                pxgAtomicAdd(t.diagnostics + 3u, 1u);
                return;
            }
            if (t.elasticDamp > 0.0f)
            {
                const float eta = t.elasticDamp / dt;
                const PxgVec3 a = (x[1] - x[0]) * e.rest.shape[1].x + (x[2] - x[0]) * e.rest.shape[2].x;
                const PxgVec3 b = (x[1] - x[0]) * e.rest.shape[1].y + (x[2] - x[0]) * e.rest.shape[2].y;
                const PxgVec3 s0 = t.state[e.node[0]].start;
                const PxgVec3 s1 = t.state[e.node[1]].start;
                const PxgVec3 s2 = t.state[e.node[2]].start;
                const PxgVec3 a0 = (s1 - s0) * e.rest.shape[1].x + (s2 - s0) * e.rest.shape[2].x;
                const PxgVec3 b0 = (s1 - s0) * e.rest.shape[1].y + (s2 - s0) * e.rest.shape[2].y;
                const float e00 = 0.5f * (pxgDot(a, a) - pxgDot(a0, a0));
                const float e11 = 0.5f * (pxgDot(b, b) - pxgDot(b0, b0));
                const float e01 = 0.5f * (pxgDot(a, b) - pxgDot(a0, b0));
                const float tr = e00 + e11;
                const float u = e.mu * e.rest.area * eta;
                const float l = e.lambda * e.rest.area * eta;
                const float s00 = 2.0f * u * e00 + l * tr;
                const float s11 = 2.0f * u * e11 + l * tr;
                const float s01 = 2.0f * u * e01;
                const float sx = e.rest.shape[k].x;
                const float sy = e.rest.shape[k].y;
                g = g + a * (s00 * sx + s01 * sy) + b * (s01 * sx + s11 * sy);
                if (needMetric)
                {
                    const PxgVec3 fs = a * sx + b * sy;
                    const float ss = sx * sx + sy * sy;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolMat33Add(avbdVolOuter(a, a), avbdVolOuter(b, b)), u * ss));
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(fs, fs), u + l));
                }
            }
        }
        else
        {
            PxgVec3 hg;
            PxgMat33 hH;
            if (!avbdSurfHingeSample(x[0], x[1], x[2], x[3],
                    e.rest.length, e.rest.restCos, e.rest.restSin, e.bend, k, hg, hH))
            {
                if (seedPredict) continue;
                pxgAtomicAdd(t.diagnostics + 3u, 1u);
                return;
            }
            g = g + hg;
            if (needMetric) H = avbdVolMat33Add(H, hH);
            if (t.bendDamp > 0.0f && e.bend > 0.0f)
            {
                const PxgVec3 s0 = t.state[e.node[0]].start;
                const PxgVec3 s1 = t.state[e.node[1]].start;
                const PxgVec3 s2 = t.state[e.node[2]].start;
                const PxgVec3 s3 = t.state[e.node[3]].start;
                const PxgVec3 es = s0 - s2, fs = s1 - s2, hs = s3 - s2;
                PxgVec3 ns0 = pxgCross(hs, es), ns1 = pxgCross(fs, hs);
                const float rs0 = sqrt(pxgDot(ns0, ns0));
                const float rs1 = sqrt(pxgDot(ns1, ns1));
                const float ls = sqrt(pxgDot(hs, hs));
                const PxgVec3 ec = x[0] - x[2], fc0 = x[1] - x[2], hc = x[3] - x[2];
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
                    const float kd = e.bend * e.rest.length * (t.bendDamp / dt);
                    g = g + dTheta * (kd * dSin);
                    if (residualOnly) extraStiff += kd * pxgDot(dTheta, dTheta);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(dTheta, dTheta), kd));
                }
            }
        }
    }

    const uint4 range = seedPredict ? uint4(0u, 0u, 0u, 0u) : t.planeRanges[id];
    const uint myColor = residualOnly ? PXG_MAX_U32 : t.nodeColor[id];
    for (uint j = range.x; j < range.z; ++j)
    {
        const uint ref = t.forceRefs[j];
        const AvbdSurfFeatureSpv r = t.features[ref / 6u];
        const uint k = ref % 6u;
        const float gap = r.gap + avbdSurfSelfMotionSpv(t, r, posArr, myColor, id);
        const AvbdSurfOgcAct env = avbdSurfOgcNormalEnvelope(gap, r.dual.x, r.rho, t.ogcSep, r.rho);
        const float w = r.weights[k];
        g = g - r.n * (w * env.force);
        if (residualOnly)
        {
            extraStiff += abs(w) * env.hessian;
            if (needMetric)
                H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(r.n, r.n), abs(w) * env.hessian));
        }
        else
        {
            float sameWeight = 0.0f;
            for (uint a = 0u; a < r.size; ++a)
                if (t.nodeColor[r.ids[a]] == myColor)
                    sameWeight += abs(r.weights[a]);
            H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(r.n, r.n), abs(w) * sameWeight * env.hessian));
        }
    }

    const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(p));
    bool hasStaticPlane = false;
    for (uint ref = t.heads[id]; ref != PXG_MAX_U32;)
    {
        const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
        const uint k = ref % 3u;
        if (row.isDynamic == 0u && row.arity == 1u)
        {
            hasStaticPlane = true;
        }
        else
        {
            const float w = avbdSurfVec3Comp(row.weights, k);
            PxgVec3 f;
            float sn, stVal;
            avbdSurfForce(row.normal, row.gap, row.rho, row.dual, row.friction,
                avbdSurfDeltaSpv(t, row, posArr), f, sn, stVal);
            g = g + f * w;
            if (residualOnly) extraStiff += ((row.isDynamic != 0u) ? stVal : max(sn, stVal)) * (w * w);
            if (needMetric)
            {
                const PxgMat33 mRow = avbdVolMat33Add(
                    avbdVolMat33Scale(avbdVolOuter(row.normal, row.normal), sn - stVal),
                    avbdVolMat33Diag(stVal));
                H = avbdVolMat33Add(H, avbdVolMat33Scale(mRow, w * w));
            }
        }
        ref = row.next[k];
    }

    if (uint64_t(t.attachHeads) != 0ull && uint64_t(t.attachRows) != 0ull)
    {
        for (uint ref = t.attachHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdSurfAttachRowSpv aRow = t.attachRows[ref / 3u];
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
            if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(aRow.rho * (w * w)));
            ref = aRow.next[k];
        }
    }

    if (uint64_t(t.coupleHeads) != 0ull && uint64_t(t.couplingRows) != 0ull)
    {
        for (uint ref = t.coupleHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuCouplingRow row = t.couplingRows[ref >> 2u];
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
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - t.state[mv].start) * row.weights[m];
                    }
                    const AvbdSoftContactEval ev = avbdSoftEvalContactForceSpv(row, n, delta);
                    g = g + ev.force * w;
                    if (residualOnly) extraStiff += ev.st1 * (w * w);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(n, ev), w * w));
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
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(row.rho * (w * w)));
                }
            }
            ref = row.next[k];
        }
    }

    if (uint64_t(t.femAttachHeads) != 0ull && uint64_t(t.femAttachRows) != 0ull)
    {
        for (uint ref = t.femAttachHeads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdGpuFemAttachRow fRow = t.femAttachRows[ref >> 3u];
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
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(fRow.normal, ev), mmScale * w * w));
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = fRow.dual + err * fRow.rho;
                    g = g + f * (sign * w);
                    if (residualOnly) extraStiff += mmScale * fRow.rho * (w * w);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(mmScale * fRow.rho * (w * w)));
                }
            }
            ref = (side == 0u) ? fRow.next0[k] : fRow.next1[k];
        }
    }

    PxgVec3 dp = pxgVec3Zero();
    PxgVec3 staticNormal = pxgVec3Zero();
    PxgVec3 staticResidual = pxgVec3Zero();
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        if (!avbdVolSolveNodal3(H, g, dp))
        {
            if (!seedPredict) pxgAtomicAdd(t.diagnostics + 3u, 1u);
            return;
        }
        if (hasStaticPlane)
            avbdSurfSolveStaticContactSpv(residualOnly, t, id, st, p, inertia, g, H, dp,
                staticNormal, staticResidual, extraStiff, hasStaticResidual);
    }

    if (residualOnly)
    {
        if (hasStaticResidual)
        {
            t.supportNormals[id] = staticNormal;
            t.residual[id] = staticResidual;
            t.snapshot[id] = pxgVec3(extraStiff, 0.0f, 0.0f);
            return;
        }
        PxgVec3 normal = pxgVec3Zero();
        float inward = 0.0f;
        for (uint ref = t.heads[id]; ref != PXG_MAX_U32;)
        {
            const AvbdSurfRigidRowSpv row = t.rows[ref / 3u];
            const float gap = (row.isDynamic != 0u || row.arity != 1u)
                ? (row.gap + pxgDot(avbdSurfDeltaSpv(t, row, posArr), row.normal))
                : (pxgDot(row.normal, p - row.endPoint) - row.restOffset);
            const float load = pxgDot(row.normal, g);
            if (gap <= guard && load > inward) { normal = row.normal; inward = load; }
            ref = row.next[ref % 3u];
        }
        if (uint64_t(t.coupleHeads) != 0ull && uint64_t(t.couplingRows) != 0ull)
        {
            for (uint ref = t.coupleHeads[id]; ref != PXG_MAX_U32;)
            {
                const AvbdGpuCouplingRow row = t.couplingRows[ref >> 2u];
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
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - t.state[mv].start) * row.weights[m];
                    }
                    const float gap = row.gap + pxgDot(delta, n);
                    const float load = pxgDot(n, g);
                    if (gap <= guard && load > inward) { normal = n; inward = load; }
                }
                ref = row.next[ref & 3u];
            }
        }
        t.supportNormals[id] = normal;
        t.residual[id] = g - normal * inward;
        t.snapshot[id] = pxgVec3(extraStiff, 0.0f, 0.0f);
        return;
    }

    const PxgVec3 cand = avbdSurfAdmissibleRigidSpv(false, t, posArr, id, p + dp);
    const PxgVec3 nextP = seedPredict ? cand : avbdSurfProjectOgcSpv(false, t, posArr, id, cand, p);
    if (!seedPredict || avbdIsFiniteV3(nextP))
        posArr[id] = float4(nextP.x, nextP.y, nextP.z, st.invMass);
}

void avbdSurfSeedSpv(AvbdSurfTableSpv t, float4* posArr, uint tid, uint stride)
{
    for (uint i = tid; i < t.count; i += stride)
    {
        const AvbdSurfStateSpv s = t.state[i];
        const PxgVec3 p = (s.invMass > 0.0f)
            ? avbdSurfProjectOgcSpv(true, t, posArr, i, t.seeds[i], s.start)
            : s.start;
        posArr[i] = float4(p.x, p.y, p.z, s.invMass);
    }
}

void avbdSurfRestrictBasisSpv(AvbdSurfTableSpv t, float4* posArr, float dt, AvbdSurfLevelSpv level, uint i)
{
    PxgVec3 g = pxgVec3Zero();
    PxgVec3 moment = pxgVec3Zero();
    PxgVec3 centroid = pxgVec3Zero();
    const uint beg = level.offsets[i];
    const uint end = level.offsets[i + 1u];
    PxgVec3 pivot = pxgVec3Zero();
    if (beg < end)
    {
        const float4 pf = posArr[level.terms[beg].vertex];
        pivot = pxgVec3(pf.x, pf.y, pf.z);
    }
    float mass = 0.0f;
    float second = 0.0f;
    float extraStiff = 0.0f;
    for (uint j = beg; j < end; ++j)
    {
        const AvbdSurfBasisTermSpv term = level.terms[j];
        const float inv = t.state[term.vertex].invMass;
        if (inv > 0.0f)
        {
            const float4 pf = posArr[term.vertex];
            const PxgVec3 arm = pxgVec3(pf.x, pf.y, pf.z) - pivot;
            const float m = term.weight / inv;
            const PxgVec3 force = t.residual[term.vertex] * term.weight;
            centroid = centroid + arm * m;
            second += pxgDot(arm, arm) * m;
            moment = moment + pxgCross(arm, force);
            g = g + force;
            mass += m;
            extraStiff += t.snapshot[term.vertex].x * term.weight;
        }
    }
    const float dampFactor = 1.0f + max(0.0f, t.elasticDamp / dt);
    const float diag = level.stiffness[i] * dampFactor + extraStiff + mass / (dt * dt);
    level.delta[i] = (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero();
    const PxgVec3 center = (mass > 0.0f) ? (centroid * (1.0f / mass)) : pxgVec3Zero();
    const float radius2 = (mass > 0.0f) ? (second / mass - pxgDot(center, center)) : 0.0f;
    level.centers[i] = pivot + center;
    level.rotations[i] = (radius2 > 0.0f && diag > 0.0f)
        ? ((moment - pxgCross(center, g)) * (-1.0f / (diag * radius2)))
        : pxgVec3Zero();
}

PxgVec3 avbdSurfProlongBasisPosSpv(AvbdSurfTableSpv t, float4* posArr, AvbdSurfLevelSpv level, uint v, bool seedPredict = false)
{
    const float4 xf = posArr[v];
    const PxgVec3 x = pxgVec3(xf.x, xf.y, xf.z);
    if (xf.w == 0.0f)
        return x;
    const AvbdSurfBasisNodeSpv b = level.interpolation[v];
    PxgVec3 delta = pxgVec3Zero();
    for (uint k = 0u; k < 4u; ++k)
    {
        const uint i = b.id[k];
        delta = delta + (level.delta[i] + pxgCross(level.rotations[i], x - level.centers[i])) * b.w[k];
    }
    const PxgVec3 normal = t.supportNormals[v];
    delta = delta - normal * pxgDot(normal, delta);
    const PxgVec3 cand = avbdSurfAdmissibleRigidSpv(false, t, posArr, v, x + delta);
    if (seedPredict)
        return avbdIsFiniteV3(cand) ? cand : x;
    return avbdSurfProjectOgcSpv(false, t, posArr, v, cand, x);
}

void avbdSurfBasisPrimalSpv(
    AvbdSurfTableSpv t, float4* posArr, float dt,
    uint tid, uint stride, AvbdSurfLevelSpv level, AvbdGpuLivePose* livePoses)
{
    for (uint v = tid; v < t.count; v += stride)
        avbdSurfSolveNodeSpv(true, t, posArr, v, dt, false, livePoses);
    pxgStorageGroupBarrier();
    for (uint i = tid; i < level.count; i += stride)
        avbdSurfRestrictBasisSpv(t, posArr, dt, level, i);
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t.count; v += stride)
        t.residual[v] = avbdSurfProlongBasisPosSpv(t, posArr, level, v);
    pxgStorageGroupBarrier();
    for (uint v = tid; v < t.count; v += stride)
    {
        const float4 xf = posArr[v];
        if (xf.w != 0.0f)
        {
            const PxgVec3 r = t.residual[v];
            posArr[v] = float4(r.x, r.y, r.z, xf.w);
        }
    }
    pxgStorageGroupBarrier();
}

void avbdSurfRecenterEndPlanesSpv(AvbdSurfTableSpv t, float4* posArr, uint tid, uint stride)
{
    const uint cnt = min(*t.featureCount, t.featureCapacity);
    for (uint j = tid; j < cnt; j += stride)
    {
        const AvbdSurfFeatureSpv row = t.features[j];
        const float previous = t.planeShift[j];
        float minA = PXG_MAX_F32;
        float minB = PXG_MAX_F32;
        for (uint k = 0u; k < row.size; ++k)
        {
            const uint v = row.ids[k];
            const PxgVec3 start = t.state[v].start;
            const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
            const float4 pf = posArr[v];
            const float motion = pxgDot(row.n, pxgVec3(pf.x, pf.y, pf.z) - start);
            const float val = ((k < row.split) ? motion : (-motion)) - row.floor[k] - guard;
            if (k < row.split) minA = min(minA, val);
            else minB = min(minB, val);
        }
        t.planeShift[j] = previous + 0.5f * (max(0.0f, minA - previous) - max(0.0f, minB + previous));
    }
}

void avbdSurfPrimalSpv(
    AvbdSurfTableSpv t, float4* posArr, float dt, uint tid, uint stride,
    uint iteration, uint totalIterations, bool substepped, AvbdGpuLivePose* livePoses)
{
    if (iteration == 0u)
    {
        const uint sweeps = substepped ? 1u : 2u;
        for (uint sweep = 0u; sweep < sweeps; ++sweep)
        {
            avbdSurfRecenterEndPlanesSpv(t, posArr, tid, stride);
            pxgStorageGroupBarrier();
            for (uint v = tid; v < t.count; v += stride)
            {
                const float4 accepted = posArr[v];
                if (accepted.w > 0.0f)
                {
                    const PxgVec3 np = avbdSurfProjectOgcSpv(true, t, posArr, v, t.seeds[v],
                        pxgVec3(accepted.x, accepted.y, accepted.z));
                    posArr[v] = float4(np.x, np.y, np.z, accepted.w);
                }
            }
            pxgStorageGroupBarrier();
        }
    }
    const bool finalIter = (iteration + 1u >= totalIterations);
    if (finalIter)
    {
        avbdSurfRecenterEndPlanesSpv(t, posArr, tid, stride);
        pxgStorageGroupBarrier();
        avbdSurfBasisPrimalSpv(t, posArr, dt, tid, stride, t.levels[0], livePoses);
    }
    avbdSurfRecenterEndPlanesSpv(t, posArr, tid, stride);
    for (uint i = tid; i < t.count; i += stride)
    {
        const float4 pf = posArr[i];
        t.snapshot[i] = pxgVec3(pf.x, pf.y, pf.z);
    }
    pxgStorageGroupBarrier();
    for (uint c = 0u; c < t.colors; ++c)
    {
        const uint cBeg = t.colorEnds[c];
        const uint cEnd = t.colorEnds[c + 1u];
        for (uint j = cBeg + tid; j < cEnd; j += stride)
            avbdSurfSolveNodeSpv(false, t, posArr, t.order[j], dt, substepped, livePoses);
        pxgStorageGroupBarrier();
    }
    avbdSurfRecenterEndPlanesSpv(t, posArr, tid, stride);
    if (!finalIter)
    {
        const uint numLevels = (substepped && t.levels[2].count < 16u) ? 2u : 3u;
        const uint lvlIdx = iteration % numLevels;
        const AvbdSurfLevelSpv lvl = (lvlIdx == 0u) ? t.levels[0] : ((lvlIdx == 1u) ? t.levels[1] : t.levels[2]);
        avbdSurfBasisPrimalSpv(t, posArr, dt, tid, stride, lvl, livePoses);
    }
}

void avbdSurfDualSpv(AvbdSurfTableSpv t, float4* posArr, uint tid, uint stride, float dynGrow)
{
    const uint fCount = min(*t.featureCount, t.featureCapacity);
    for (uint i = tid; i < fCount; i += stride)
    {
        const AvbdSurfFeatureSpv r = t.features[i];
        if (r.rho == 0.0f) continue;
        const float gap = r.gap + avbdSurfSelfMotionSpv(t, r, posArr, PXG_MAX_U32, PXG_MAX_U32);
        t.features[i].dual.x = -avbdSurfOgcNormalResolvent(-r.dual.x - r.rho * gap, r.rho, t.ogcSep, r.rho);
    }
    const uint rCount = min(*t.nrRows, t.capacity);
    for (uint i = tid; i < rCount; i += stride)
    {
        const AvbdSurfRigidRowSpv r = t.rows[i];
        if (r.arity == 0u || r.slot != t.slot) continue;
        PxgVec3 force;
        float sn, stVal;
        avbdSurfForce(r.normal, r.gap, r.rho, r.dual, r.friction, avbdSurfDeltaSpv(t, r, posArr), force, sn, stVal);
        t.rows[i].dual = force;
        if (r.isDynamic != 0u && sn > 0.0f)
            t.rows[i].rho = min(r.rho * dynGrow, AVBD_CONTACT_PENALTY_MAX);
    }
    if (uint64_t(t.attachRows) != 0ull && t.attachCount > 0u)
    {
        for (uint i = tid; i < t.attachCount; i += stride)
        {
            const AvbdSurfAttachRowSpv r = t.attachRows[i];
            if (r.arity == 0u || !(r.rho > 0.0f)) continue;
            PxgVec3 xc = pxgVec3Zero();
            for (uint m = 0u; m < r.arity; ++m)
            {
                const float4 pm = posArr[r.vertices[m]];
                xc = xc + pxgVec3(pm.x, pm.y, pm.z) * avbdSurfVec3Comp(r.weights, m);
            }
            t.attachRows[i].dual = r.dual + (xc - r.targetWorld) * r.rho;
            t.attachRows[i].rho = min(r.rho * 2.0f, AVBD_CONTACT_PENALTY_MAX);
        }
    }
}

void avbdSurfPublishSpv(AvbdSurfTableSpv t, AvbdSurfClothViewSpv fc, float dt, uint tid, uint stride, float fullDt)
{
    const bool failed = (t.diagnostics[3] != 0u);
    for (uint i = tid; i < t.count; i += stride)
    {
        if (failed)
        {
            const AvbdSurfStateSpv st = t.state[i];
            fc.positionInvMass[i] = float4(st.frameStart.x, st.frameStart.y, st.frameStart.z, st.invMass);
            continue;
        }
        const float4 x = fc.positionInvMass[i];
        const PxgVec3 xv = pxgVec3(x.x, x.y, x.z);
        const PxgVec3 dSub = xv - t.state[i].start;
        const PxgVec3 dFrame = xv - t.state[i].frameStart;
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
        fc.velocityInvMass[i] = float4(vel.x, vel.y, vel.z, x.w);
        fc.accumDeltaPos[i] = float4(dFrame.x, dFrame.y, dFrame.z, x.w);
        fc.prevPosInContactOffset[i] = x;
    }
}

void avbdSurfBeginSubstepStandaloneSpv(
    AvbdSurfTableSpv t, AvbdSurfClothViewSpv fc,
    uint s, uint substeps, float dt, float h, uint tid, uint stride)
{
    const float dampFull = 1.0f - min(1.0f, t.linearDamping * dt);
    const float dampSub = 1.0f - min(1.0f, t.linearDamping * h);
    for (uint i = tid; i < t.count; i += stride)
    {
        const float invM = t.state[i].invMass;
        PxgVec3 start;
        PxgVec3 hat;
        if (s == 0u)
        {
            start = t.state[i].frameStart;
            const float4 vf = fc.velocityInvMass[i];
            const PxgVec3 vIn = pxgVec3(vf.x, vf.y, vf.z);
            const PxgVec3 v0 = (dampFull > 1.0e-6f) ? (vIn * (1.0f / dampFull) - t.gravity * dt) : pxgVec3Zero();
            hat = (invM > 0.0f) ? (start + (v0 + t.gravity * h) * (dampSub * h)) : start;
        }
        else
        {
            const float4 pf = fc.positionInvMass[i];
            start = pxgVec3(pf.x, pf.y, pf.z);
            const PxgVec3 vSub = (start - t.state[i].start) * (1.0f / h);
            hat = (invM > 0.0f) ? (start + (vSub + t.gravity * h) * (dampSub * h)) : start;
        }
        t.state[i].start = start;
        t.state[i].hat = hat;
        avbdSurfElasticSeedSpv(t, fc.positionInvMass, i);
    }
    pxgStorageGroupBarrier();

    const uint n = min(*t.nrRows, t.capacity);
    const float invSub = 1.0f / float(substeps);
    for (uint i = tid; i < n; i += stride)
    {
        AvbdSurfRigidRowSpv row = t.rows[i];
        if (row.arity == 0u || row.slot != t.slot) continue;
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
            const AvbdSurfStateSpv st = t.state[row.vertices[k]];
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
        t.rows[i] = row;
    }
    pxgStorageGroupBarrier();
}

void avbdSurfEndSubstepStandaloneSpv(AvbdSurfTableSpv t, float4* posArr, uint tid, uint stride)
{
    const uint n = min(*t.nrRows, t.capacity);
    for (uint i = tid; i < n; i += stride)
    {
        const AvbdSurfRigidRowSpv row = t.rows[i];
        if (row.arity == 0u || row.slot != t.slot) continue;
        t.rows[i].gap = row.gap + pxgDot(avbdSurfDeltaSpv(t, row, posArr), row.normal);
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
    const AvbdSurfTableSpv t = tables[a];
    const AvbdSurfClothViewSpv fc = avbdSurfLdClothSpv(cloths, t.slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u)
    {
        if (uint64_t(t.dynamicCount) != 0ull) *t.dynamicCount = 0u;
        if (uint64_t(t.femAttachCount) != 0ull) *t.femAttachCount = 0u;
        if (uint64_t(t.solvedStandalone) != 0ull) *t.solvedStandalone = 0u;
    }
    for (uint i = tid; i < t.count; i += stride)
    {
        const float4 x = fc.positionInvMass[i];
        const PxgVec3 start = pxgVec3(x.x, x.y, x.z);
        const float4 vf = fc.velocityInvMass[i];
        PxgVec3 vPred = pxgVec3(vf.x, vf.y, vf.z);
        if (x.w > 0.0f && t.maxLinearVelocity > 0.0f && t.maxLinearVelocity < PXG_MAX_F32)
        {
            const float vSq = pxgDot(vPred, vPred);
            const float limSq = t.maxLinearVelocity * t.maxLinearVelocity;
            if (vSq > limSq && vSq > 1.0e-12f)
                vPred = vPred * (t.maxLinearVelocity * rsqrt(vSq));
        }
        AvbdSurfStateSpv st;
        st.start = start;
        st.hat = (x.w > 0.0f) ? (start + vPred * dt) : start;
        st.frameStart = start;
        st.invMass = x.w;
        t.state[i] = st;
        t.heads[i] = PXG_MAX_U32;
        if (uint64_t(t.attachHeads) != 0ull) t.attachHeads[i] = PXG_MAX_U32;
        if (uint64_t(t.coupleHeads) != 0ull) t.coupleHeads[i] = PXG_MAX_U32;
        if (uint64_t(t.femAttachHeads) != 0ull) t.femAttachHeads[i] = PXG_MAX_U32;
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
        const AvbdSurfTableSpv table = tables[actIdx];
        uint* totals = table.diagnostics;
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

        PxgVec3 anchor = table.state[verts[0]].start;
        for (uint k = 1u; k < arity; ++k)
            anchor = anchor + (table.state[verts[k]].start - table.state[verts[0]].start) * avbdSurfVec3Comp(wts, k);

        const AvbdGpuBodyCold body = iter.bodiesCold[rb];
        const bool isDyn = (rb != 0u) && (body.isDynamic != 0u);

        if (isDyn)
        {
            if (uint64_t(iter.softCouplingRows) == 0ull || uint64_t(iter.softCouplingCounters) == 0ull ||
                uint64_t(table.coupleHeads) == 0ull)
            {
                pxgAtomicAdd(totals + 3u, 1u);
                continue;
            }
            const AvbdGpuLivePose lp = iter.livePoses[rb];
            if (arity == 1u && gap > 0.0f && n.w > 0.0f)
            {
                const PxgVec3 localP = pxgQuatRotateInv(body.startPose.q, worldP - body.startPose.p);
                const PxgVec3 rigidTravel = (lp.p + pxgQuatRotate(lp.q, localP)) - worldP;
                const PxgVec3 relTravel = (table.state[element].hat - anchor) - rigidTravel;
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
                const AvbdSurfStateSpv st = table.state[verts[k]];
                const float wk = avbdSurfVec3Comp(wts, k);
                const float w2 = wk * wk;
                femMob += w2 * st.invMass;
                const float kEl = (uint64_t(table.vertStiff) != 0ull) ? table.vertStiff[verts[k]] : 0.0f;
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
                iter.softCouplingRows[rIdx].next[k] = avbdSurfAtomicExchSpv(table.coupleHeads + verts[k], (rIdx << 2u) | k);
            pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
            if (uint64_t(table.dynamicCount) != 0ull)
                pxgAtomicAdd(table.dynamicCount, 1u);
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
        row.localNormal = pxgVec3Zero();
        row.slot = slot;

        uint halfSpace = 1u;
        if (arity == 3u)
        {
            const float tol = 1.0e-3f * (1.0f + avbdSurfVec3AbsMax(anchor));
            for (uint k = 0u; k < 3u; ++k)
                if (pxgDot(worldN, table.state[verts[k]].start - anchor) < -tol)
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
            const AvbdSurfTableSpv table = tables[actIdx];
            if (uint64_t(table.coupleHeads) == 0ull) continue;
            const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, slot);

            uint rb = 0u;
            if (pxgNodeIndexIsArticulation(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || uint64_t(iter.artiCoreDesc) == 0ull || uint64_t(iter.artiLinkBase) == 0ull)
                {
                    pxgAtomicAdd(table.diagnostics + 3u, 1u);
                    continue;
                }
                const uint artiRemapId = iter.artiCoreDesc->mBodySimBufferDeviceData[pxgNodeIndexId(node)].articulationRemapId;
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? iter.artiLinkBase[artiRemapId] : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgAtomicAdd(table.diagnostics + 3u, 1u);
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
                pxgAtomicAdd(table.diagnostics + 3u, 1u);
                continue;
            }

            uint arity = 0u;
            uint verts[3] = { 0u, 0u, 0u };
            PxgVec3 wts = pxgVec3Zero();
            if (avbdSurfIsVertexType(baryOrType1))
            {
                if (elemIdx >= cloth.nbVerts)
                {
                    pxgAtomicAdd(table.diagnostics + 3u, 1u);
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
                    pxgAtomicAdd(table.diagnostics + 3u, 1u);
                    continue;
                }
                const uint4 tri = cloth.triVertIndices[elemIdx];
                if (max(tri.x, max(tri.y, tri.z)) >= cloth.nbVerts)
                {
                    pxgAtomicAdd(table.diagnostics + 3u, 1u);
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
                femMob += wk * wk * table.state[verts[k]].invMass;
                femStart = femStart + table.state[verts[k]].start * wk;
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
                iter.softCouplingRows[rIdx].next[k] = avbdSurfAtomicExchSpv(table.coupleHeads + verts[k], (rIdx << 2u) | k);
            if (isDyn)
            {
                pxgAtomicAdd(&iter.softCouplingCounts[rb], 1u);
                if (uint64_t(table.dynamicCount) != 0ull)
                    pxgAtomicAdd(table.dynamicCount, 1u);
            }
            else if (uint64_t(table.dynamicCount) != 0ull && rb != 0u)
            {
                pxgAtomicAdd(table.dynamicCount, 1u);
            }
            else if (uint64_t(table.femAttachCount) != 0ull)
            {
                pxgAtomicAdd(table.femAttachCount, 1u);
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
            const AvbdSurfTableSpv ct = clothTables[cAct];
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
                p0S = ct.state[cIdx].start;
                p0C = pxgVec3(p.x, p.y, p.z);
                invW0 = p.w;
                if (p.w > 0.0f)
                {
                    const float kEl = (uint64_t(ct.vertStiff) != 0ull) ? ct.vertStiff[cIdx] : 0.0f;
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
                    p0S = p0S + ct.state[v].start * w0[k];
                    p0C = p0C + pxgVec3(p.x, p.y, p.z) * w0[k];
                    invW0 += w0[k] * w0[k] * p.w;
                    if (p.w > 0.0f)
                    {
                        const float kEl = (uint64_t(ct.vertStiff) != 0ull) ? ct.vertStiff[v] : 0.0f;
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
    AvbdSurfTableSpv sheet, AvbdSurfClothViewSpv cloth, AvbdIterativeSolveData iter,
    float dt, uint tid, uint stride)
{
    const bool hasDyn = (uint64_t(sheet.dynamicCount) != 0ull) && (*sheet.dynamicCount != 0u);
    const bool hasFem = (uint64_t(sheet.femAttachCount) != 0ull) && (*sheet.femAttachCount != 0u);
    if (sheet.count <= 4096u && !hasDyn && !hasFem)
    {
        const uint substeps = 4u;
        const uint itersPerSub = 4u;
        const float h = dt * 0.25f;
        for (uint s = 0u; s < substeps; ++s)
        {
            avbdSurfBeginSubstepStandaloneSpv(sheet, cloth, s, substeps, dt, h, tid, stride);
            avbdSurfBuildOgcSpv(sheet, cloth, h, tid, stride);
            if (sheet.diagnostics[3] != 0u)
            {
                avbdSurfPublishSpv(sheet, cloth, h, tid, stride, dt);
                if (tid == 0u)
                {
                    *sheet.failure = 1u;
                    if (uint64_t(sheet.solvedStandalone) != 0ull) *sheet.solvedStandalone = 1u;
                    pxgAtomicOr(&iter.counters->words[15], 2u);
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
            if (sheet.diagnostics[3] != 0u)
            {
                *sheet.failure = 1u;
                pxgAtomicOr(&iter.counters->words[15], 2u);
            }
            if (uint64_t(sheet.solvedStandalone) != 0ull) *sheet.solvedStandalone = 1u;
        }
        avbdSurfPublishSpv(sheet, cloth, h, tid, stride, dt);
        return;
    }

    if (tid == 0u && uint64_t(sheet.solvedStandalone) != 0ull)
        *sheet.solvedStandalone = 0u;
    avbdSurfBuildOgcSpv(sheet, cloth, dt, tid, stride);
    if (sheet.diagnostics[3] != 0u)
    {
        if (tid == 0u)
        {
            *sheet.failure = 1u;
            pxgAtomicOr(&iter.counters->words[15], 2u);
        }
        return;
    }
    avbdSurfSeedSpv(sheet, cloth.positionInvMass, tid, stride);
    pxgStorageGroupBarrier();
}

void avbdSurfRunIterImplSpv(
    AvbdSurfTableSpv sheet, AvbdSurfClothViewSpv cloth, AvbdIterativeSolveData iter,
    float dt, uint iterIdx, uint totalIters, uint tid, uint stride)
{
    if ((uint64_t(sheet.solvedStandalone) != 0ull && *sheet.solvedStandalone != 0u) || sheet.diagnostics[3] != 0u)
        return;
    avbdSurfPrimalSpv(sheet, cloth.positionInvMass, dt, tid, stride, iterIdx, totalIters, false, iter.livePoses);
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
    const AvbdSurfTableSpv sheet = tables[compactIndices[idx]];
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet.slot);
    avbdSurfRunPrepareImplSpv(sheet, cloth, sharedDesc->iterativeData, sharedDesc->dt, gtid.x, 256u);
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
    const AvbdSurfTableSpv sheet = tables[compactIndices[idx]];
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet.slot);
    avbdSurfRunIterImplSpv(sheet, cloth, sharedDesc->iterativeData, sharedDesc->dt, iterIdx, totalIters, gtid.x, 256u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepareCoopLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const uint tid = gtid.x;
    if (tid == 0u && uint64_t(table.solvedStandalone) != 0ull)
        *table.solvedStandalone = 0u;
    avbdSurfBuildOgcSpv(table, cloth, sharedDesc->dt, tid, 128u);
    if (table.diagnostics[3] != 0u)
    {
        if (tid == 0u)
        {
            *table.failure = 1u;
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
    const AvbdSurfTableSpv table = *tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    avbdSurfRunIterImplSpv(table, cloth, sharedDesc->iterativeData, sharedDesc->dt, iterIdx, totalIters, gtid.x, 128u);
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepBvhLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        if (tid == 0u)
        {
            if (uint64_t(table.solvedStandalone) != 0ull)
                *table.solvedStandalone = 0u;
            *table.featureCount = 0u;
            table.pairCount[0] = 0u;
            table.pairCount[1] = 0u;
            *table.planeCount = 0u;
        }
        if (*table.nrRows != 0u)
        {
            for (uint i = tid; i < table.levels[2].count; i += stride)
                avbdSurfRestrictElasticSpv(table, dt, i);
        }
    }
    else if (phase == 1u)
    {
        if (*table.nrRows != 0u)
        {
            const uint nr = min(*table.nrRows, table.capacity);
            for (uint i = tid; i < nr; i += stride)
                avbdSurfSeedRowSlipSpv(table, i);
        }
    }
    else if (phase == 2u)
    {
        if (*table.nrRows != 0u)
        {
            for (uint v = tid; v < table.count; v += stride)
                table.residual[v] = avbdSurfSlipSeedSpv(table, v);
        }
    }
    else if (phase == 3u)
    {
        if (*table.nrRows != 0u)
        {
            for (uint i = tid; i < table.levels[0].count; i += stride)
                avbdSurfRestrictSlipSpv(table, i);
        }
    }
    else if (phase == 4u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            table.selfHeads[v] = PXG_MAX_U32;
            table.seeds[v] = (table.state[v].invMass > 0.0f)
                ? avbdSurfPredictOnSupportSpv(table, cloth.positionInvMass, v)
                : table.state[v].start;
        }
    }
    else if (phase == 5u)
    {
        for (uint l = tid; l < table.leaves; l += stride)
            avbdSurfBoundLeafSpv(table, l);
    }
    else if (phase == 6u)
    {
        for (uint j = tid; j < param; j += stride)
        {
            const uint node = param + j;
            table.boxes[node] = avbdSurfBoxMerge(table.boxes[2u * node], table.boxes[2u * node + 1u]);
        }
    }
    else if (phase == 7u)
    {
        for (uint a = tid; a < table.faces; a += stride)
            avbdSurfCollectPairsSpv(table, a);
    }
    else if (phase == 8u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const AvbdSurfStateSpv st = table.state[v];
            const PxgVec3 sd = (st.invMass > 0.0f) ? table.seeds[v] : st.start;
            cloth.positionInvMass[v] = float4(sd.x, sd.y, sd.z, st.invMass);
            table.planeRanges[v] = uint4(0u, 0u, 0u, 0u);
        }
    }
    else if (phase == 9u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const AvbdSurfStateSpv st = table.state[v];
            const float4 pf = cloth.positionInvMass[v];
            const PxgVec3 pv = pxgVec3(pf.x, pf.y, pf.z);
            if (st.invMass > 0.0f && avbdIsFiniteV3(pv))
                table.seeds[v] = pv;
            cloth.positionInvMass[v] = float4(st.start.x, st.start.y, st.start.z, st.invMass);
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepOgcLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        for (uint f = tid; f < table.faces; f += stride)
            avbdSurfBoundFaceSpv(table, f, cloth.triVertIndices, dt);
    }
    else
    {
        const uint pCount = table.pairCount[0];
        if (pCount <= table.pairCapacity)
        {
            for (uint j = tid; j < pCount; j += stride)
            {
                const uint2 pair = table.pairs[j];
                avbdSurfQueryPairSpv(table, cloth.triVertIndices, pair.x, pair.y, dt);
            }
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepSeedLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        if (table.diagnostics[3] != 0u)
            return;
        for (uint v = tid; v < table.count; v += stride)
            avbdSurfPackPlaneRangeSpv(table, v);
        if (tid == 0u)
        {
            const uint fcNow = *table.featureCount;
            avbdSurfAtomicMaxSpv(table.diagnostics + 4u, fcNow);
            if (fcNow != 0u)
                pxgAtomicAdd(table.diagnostics + 5u, 1u);
        }
    }
    else
    {
        if (table.diagnostics[3] != 0u)
        {
            if (tid == 0u)
            {
                *table.failure = 1u;
                pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
            }
            return;
        }
        avbdSurfSeedSpv(table, cloth.positionInvMass, tid, stride);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterRecenterLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    if ((uint64_t(table.solvedStandalone) != 0ull && *table.solvedStandalone != 0u) || table.diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        avbdSurfRecenterEndPlanesSpv(table, cloth.positionInvMass, tid, stride);
    }
    else if (phase == 1u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 accepted = cloth.positionInvMass[v];
            if (accepted.w > 0.0f)
            {
                const PxgVec3 np = avbdSurfProjectOgcSpv(true, table, cloth.positionInvMass, v, table.seeds[v],
                    pxgVec3(accepted.x, accepted.y, accepted.z));
                cloth.positionInvMass[v] = float4(np.x, np.y, np.z, accepted.w);
            }
        }
    }
    else if (phase == 2u)
    {
        avbdSurfRecenterEndPlanesSpv(table, cloth.positionInvMass, tid, stride);
        for (uint i = tid; i < table.count; i += stride)
        {
            const float4 pf = cloth.positionInvMass[i];
            table.snapshot[i] = pxgVec3(pf.x, pf.y, pf.z);
        }
    }
    else
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 xf = cloth.positionInvMass[v];
            if (xf.w != 0.0f)
            {
                const PxgVec3 r = table.residual[v];
                cloth.positionInvMass[v] = float4(r.x, r.y, r.z, xf.w);
            }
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
    const AvbdSurfTableSpv table = *tablePtr;
    if ((uint64_t(table.solvedStandalone) != 0ull && *table.solvedStandalone != 0u) || table.diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const float dt = sharedDesc->dt;
    AvbdGpuLivePose* livePoses = sharedDesc->iterativeData.livePoses;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const bool resOnly = (phase == 0u || phase == 3u);
    const bool seedPredict = (phase >= 2u);
    const uint beg = resOnly ? 0u : table.colorEnds[colorIdx];
    const uint end = resOnly ? table.count : table.colorEnds[colorIdx + 1u];
    for (uint j = beg + tid; j < end; j += stride)
    {
        const uint v = resOnly ? j : table.order[j];
        avbdSurfSolveNodeSpv(resOnly, table, cloth.positionInvMass, v, dt, false, livePoses, seedPredict);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterBasisLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint phase,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    if ((uint64_t(table.solvedStandalone) != 0ull && *table.solvedStandalone != 0u) || table.diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const float dt = sharedDesc->dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const AvbdSurfLevelSpv level = (lvlIdx == 0u) ? table.levels[0] : ((lvlIdx == 1u) ? table.levels[1] : table.levels[2]);
    if (phase == 0u)
    {
        for (uint i = tid; i < level.count; i += stride)
            avbdSurfRestrictBasisSpv(table, cloth.positionInvMass, dt, level, i);
    }
    else
    {
        const bool seedPredict = (phase == 2u);
        for (uint v = tid; v < table.count; v += stride)
            table.residual[v] = avbdSurfProlongBasisPosSpv(table, cloth.positionInvMass, level, v, seedPredict);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterDualLaunch(
    PxgSolverSharedDescAvbd* sharedDesc,
    AvbdSurfTableSpv* tablePtr,
    uint8_t* cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableSpv table = *tablePtr;
    if ((uint64_t(table.solvedStandalone) != 0ull && *table.solvedStandalone != 0u) || table.diagnostics[3] != 0u)
        return;
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    avbdSurfDualSpv(table, cloth.positionInvMass, tid, stride, 1.5f);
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
    const AvbdSurfTableSpv sheet = tables[a];
    if (uint64_t(sheet.solvedStandalone) != 0ull && *sheet.solvedStandalone != 0u)
        return;
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && sheet.diagnostics[3] != 0u)
    {
        *sheet.failure = 1u;
        pxgAtomicOr(&sharedDesc->iterativeData.counters->words[15], 2u);
    }
    const AvbdSurfClothViewSpv cloth = avbdSurfLdClothSpv(cloths, sheet.slot);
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
    float radius, ogcSep;
    uint faces, leaves, featureCapacity, epoch;
    uint selfHeads, featureCount, boxes, faceBoxes, features, seeds, snapshot;
    uint nodeColor, planeRanges, planes, planeRows, forceRefs, planeCount, planeShift;
    uint pairs, pairCount, pairCapacity;
    uint levelsBase; // base + 272u (each level 72B)
    uint residual, supportNormals, couplingRows, coupleHeads, femAttachRows, femAttachHeads;
    uint dynamicCount, femAttachCount, solvedStandalone;
    uint numRigidBodies, hasJoints;
    PxgVec3 gravity;
    float linearDamping, maxLinearVelocity, elasticDamp, bendDamp;
    uint attachRows, attachHeads, attachCount;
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
    t.faces = pxgArenaU(b + 120u);
    t.leaves = pxgArenaU(b + 124u);
    t.featureCapacity = pxgArenaU(b + 128u);
    t.epoch = pxgArenaU(b + 132u);
    t.selfHeads = pxgArenaU(b + 136u);
    t.featureCount = pxgArenaU(b + 144u);
    t.boxes = pxgArenaU(b + 152u);
    t.faceBoxes = pxgArenaU(b + 160u);
    t.features = pxgArenaU(b + 168u);
    t.seeds = pxgArenaU(b + 176u);
    t.snapshot = pxgArenaU(b + 184u);
    t.nodeColor = pxgArenaU(b + 192u);
    t.planeRanges = pxgArenaU(b + 200u);
    t.planes = pxgArenaU(b + 208u);
    t.planeRows = pxgArenaU(b + 216u);
    t.forceRefs = pxgArenaU(b + 224u);
    t.planeCount = pxgArenaU(b + 232u);
    t.planeShift = pxgArenaU(b + 240u);
    t.pairs = pxgArenaU(b + 248u);
    t.pairCount = pxgArenaU(b + 256u);
    t.pairCapacity = pxgArenaU(b + 264u);
    t.levelsBase = b + 272u;
    t.residual = pxgArenaU(b + 488u);
    t.supportNormals = pxgArenaU(b + 496u);
    t.couplingRows = pxgArenaU(b + 504u);
    t.coupleHeads = pxgArenaU(b + 512u);
    t.femAttachRows = pxgArenaU(b + 520u);
    t.femAttachHeads = pxgArenaU(b + 528u);
    t.dynamicCount = pxgArenaU(b + 536u);
    t.femAttachCount = pxgArenaU(b + 544u);
    t.solvedStandalone = pxgArenaU(b + 552u);
    t.numRigidBodies = pxgArenaU(b + 560u);
    t.hasJoints = pxgArenaU(b + 564u);
    t.gravity = pxgArenaLdVec3(b + 568u);
    t.linearDamping = pxgArenaF(b + 580u);
    t.maxLinearVelocity = pxgArenaF(b + 584u);
    t.elasticDamp = pxgArenaF(b + 588u);
    t.bendDamp = pxgArenaF(b + 592u);
    t.attachRows = pxgArenaU(b + 600u);
    t.attachHeads = pxgArenaU(b + 608u);
    t.attachCount = pxgArenaU(b + 616u);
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
    PxgMat33 unused = avbdVolMat33Diag(0.0f);
    const uint beg = pxgArenaU(t.offsets + i * 4u);
    const uint end = pxgArenaU(t.offsets + (i + 1u) * 4u);
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = pxgArenaU(t.refs + j * 4u);
        const uint eBase = t.elements + (ref >> 2u) * 84u;
        if (pxgArenaU(eBase + 0u) != 0u)
            continue;
        const float4 p0 = pxgArenaLdFloat4(posArr + pxgArenaU(eBase + 56u) * 16u);
        const float4 p1 = pxgArenaLdFloat4(posArr + pxgArenaU(eBase + 60u) * 16u);
        const float4 p2 = pxgArenaLdFloat4(posArr + pxgArenaU(eBase + 64u) * 16u);
        if (!avbdSurfMembrane(false,
                pxgArenaLdVec3(eBase + 4u), pxgArenaLdVec3(eBase + 16u), pxgArenaLdVec3(eBase + 28u),
                pxgArenaF(eBase + 40u), pxgArenaF(eBase + 72u), pxgArenaF(eBase + 76u),
                pxgVec3(p0.x, p0.y, p0.z), pxgVec3(p1.x, p1.y, p1.z), pxgVec3(p2.x, p2.y, p2.z),
                ref & 3u, elastic, unused, 0.0f))
            pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
    }
    pxgArenaStVec3(t.residual + i * 12u, elastic);
}

PxgVec3 avbdSurfDeltaWgsl(AvbdSurfTableWgsl t, uint rBase, uint posArr)
{
    PxgVec3 d = pxgArenaLdVec3(rBase + 76u) * -1.0f;
    const uint arity = pxgArenaU(rBase + 60u);
    const PxgVec3 wts = pxgArenaLdVec3(rBase + 32u);
    for (uint k = 0u; k < arity; ++k)
    {
        const uint v = pxgArenaU(rBase + 48u + k * 4u);
        const float4 p = pxgArenaLdFloat4(posArr + v * 16u);
        d = d + (pxgVec3(p.x, p.y, p.z) - pxgArenaLdVec3(t.state + v * 40u)) * avbdSurfVec3Comp(wts, k);
    }
    return d;
}

bool avbdSurfRedundantVertexWgsl(AvbdSurfTableWgsl t, uint v, PxgVec3 n, PxgVec3 rigidPoint, PxgVec3 relTravel)
{
    const uint beg = pxgArenaU(t.offsets + v * 4u);
    const uint end = pxgArenaU(t.offsets + (v + 1u) * 4u);
    if (end - beg > 64u)
        return false;
    const PxgVec3 x = pxgArenaLdVec3(t.state + v * 40u);
    uint faces = 0u;
    uint sharedEdges = 0u;
    PxgVec3 axis = pxgVec3Zero();
    for (uint j = beg; j < end; ++j)
    {
        const uint ref = pxgArenaU(t.refs + j * 4u);
        const uint id = ref >> 2u;
        const uint k = ref & 3u;
        if (id >= t.faces)
        {
            if (k >= 2u) ++sharedEdges;
            continue;
        }
        const uint eBase = t.elements + id * 84u;
        const uint n1 = pxgArenaU(eBase + 56u + ((k + 1u) % 3u) * 4u);
        const uint n2 = pxgArenaU(eBase + 56u + ((k + 2u) % 3u) * 4u);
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
                                xj = pxgArenaLdVec3(t.state + vj * 40u + 12u);
                            else
                            {
                                const float4 pf = pxgArenaLdFloat4(posArr + vj * 16u);
                                xj = pxgVec3(pf.x, pf.y, pf.z);
                            }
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
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + 144u);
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
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(t.levelsBase + 144u);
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
    const float motion = pxgDot(trial, n);
    const float gap = pxgArenaF(rBase + 12u) + motion;
    const float load = pxgDot(elastic, n) - gap;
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

[noinline]
void avbdSurfCertifyPairWgsl(AvbdSurfTableWgsl t, uint split, uint size, uint ids[6], float dt)
{
    const PxgVec3 origin = pxgArenaLdVec3(t.state + ids[0] * 40u);
    const bool material = (split == 3u);
    const float eps = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(origin));
    const float sep = t.ogcSep;
    const float budget = (material ? max(3.0f * t.radius, 2.0f * sep + t.radius) : (2.0f * t.radius)) + 2.0f * eps;
    PxgVec3 x[6];
    PxgVec3 y[6];
    PxgVec3 ea[3];
    PxgVec3 eb[3];
    PxgVec3 c0 = pxgVec3Zero();
    PxgVec3 c1 = pxgVec3Zero();
    for (uint k = 0u; k < size; ++k)
    {
        x[k] = pxgArenaLdVec3(t.state + ids[k] * 40u) - origin;
        y[k] = pxgArenaLdVec3(t.seeds + ids[k] * 12u) - origin;
        if (k < split) c0 = c0 + x[k];
        else c1 = c1 + x[k];
    }
    const uint na = split;
    const uint nb = size - split;
    for (uint k = 0u; k < na; ++k) ea[k] = x[(k + 1u) % na] - x[k];
    for (uint k = 0u; k < nb; ++k) eb[k] = x[split + (k + 1u) % nb] - x[split + k];
    AvbdSurfPairAxis best;
    best.n = pxgVec3Zero();
    best.startA = 0.0f; best.startB = 0.0f; best.endA = 0.0f; best.endB = 0.0f;
    best.room = -PXG_MAX_F32;
    best.gap = 0.0f;

    PxgVec3 initAxes[5];
    initAxes[0] = c0 * (1.0f / float(na)) - c1 * (1.0f / float(nb));
    const PxgVec3 an = (na == 3u) ? pxgCross(ea[0], ea[1]) : pxgVec3Zero();
    const PxgVec3 bn = (nb == 3u) ? pxgCross(eb[0], eb[1]) : pxgVec3Zero();
    initAxes[1] = an;
    initAxes[2] = bn;
    uint nbInitAxes = 3u;
    if (na == 1u && nb == 2u)
    {
        const PxgVec3 e = eb[0];
        initAxes[3] = pxgCross(pxgCross(e, x[0] - x[1]), e);
        initAxes[4] = e;
        nbInitAxes = 5u;
    }
    for (uint aIdx = 0u; aIdx < nbInitAxes; ++aIdx)
        if (avbdSurfTryAxis(split, size, initAxes[aIdx], x, y, budget, best))
            return;
    for (uint j = 0u; j < nb; ++j)
    {
        for (uint p = 0u; p < na + 2u; ++p)
        {
            const PxgVec3 lhs = (p == 0u) ? bn : ((p == 1u) ? an : ea[p - 2u]);
            if (avbdSurfTryAxis(split, size, pxgCross(lhs, eb[j]), x, y, budget, best))
                return;
        }
    }
    for (uint i = 0u; i < na; ++i)
    {
        for (uint p = 0u; p < 2u; ++p)
        {
            const PxgVec3 lhs = (p == 0u) ? an : bn;
            if (avbdSurfTryAxis(split, size, pxgCross(lhs, ea[i]), x, y, budget, best))
                return;
        }
    }
    if (!(best.gap > 0.0f))
    {
        pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
        return;
    }

    const float margin = 0.5f * min(best.gap, material ? max(eps, 0.05f * t.radius) : eps);
    const float plane = clamp(0.5f * (best.endA + best.endB), best.startB + margin, best.startA - margin);
    float coeff[6];
    float flr[6];
    float lower[6];
    float weightA = 0.0f;
    float weightB = 0.0f;
    uint planes = 0u;
    for (uint i = 0u; i < size; ++i)
    {
        const float d = pxgDot(x[i], best.n);
        flr[i] = min(0.0f, ((i < split) ? (plane - d) : (d - plane)) + margin);
        const float travel = ((i < split) ? 1.0f : -1.0f) * pxgDot(best.n, y[i] - x[i]);
        lower[i] = min(0.0f, travel) - t.radius - eps;
        if (lower[i] < flr[i]) planes |= (1u << i);
        coeff[i] = (i < split) ? ((d - best.startA <= eps) ? 1.0f : 0.0f)
                               : ((best.startB - d <= eps) ? 1.0f : 0.0f);
        if (i < split) weightA += coeff[i];
        else weightB += coeff[i];
    }
    float gapLower = best.gap;
    for (uint i = 0u; i < size; ++i)
    {
        coeff[i] /= (i < split) ? weightA : (-weightB);
        gapLower += abs(coeff[i]) * lower[i];
    }
    const bool force = material && (gapLower < sep + eps);
    float minA = PXG_MAX_F32, minB = PXG_MAX_F32;
    float limitA = PXG_MAX_F32, limitB = PXG_MAX_F32;
    for (uint k = 0u; k < size; ++k)
    {
        const float travel = ((k < split) ? 1.0f : -1.0f) * pxgDot(best.n, y[k] - x[k]);
        const float upper = max(0.0f, travel) + t.radius + eps - flr[k];
        if (k < split)
        {
            minA = min(minA, lower[k] - flr[k]);
            limitA = min(limitA, upper);
        }
        else
        {
            minB = min(minB, lower[k] - flr[k]);
            limitB = min(limitB, upper);
        }
    }
    if (!force && (planes == 0u || (minA + minB >= 0.0f)))
        return;
    for (uint k = 0u; k < size; ++k)
    {
        if (lower[k] - flr[k] <= ((k < split) ? limitA : limitB))
            planes |= (1u << k);
    }
    const uint rowIdx = pxgArenaAtomicAddU(t.featureCount, 1u);
    if (rowIdx >= t.featureCapacity)
    {
        pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
        return;
    }
    pxgArenaSetF(t.planeShift + rowIdx * 4u, 0.0f);
    const uint fBase = t.features + rowIdx * 136u;
    pxgArenaStVec3(fBase + 0u, best.n);
    pxgArenaSetF(fBase + 12u, best.gap);
    pxgArenaStVec3(fBase + 116u, pxgVec3Zero());
    pxgArenaSetU(fBase + 128u, split);
    pxgArenaSetU(fBase + 132u, size);
    float mobility = 0.0f;
    for (uint i = 0u; i < 6u; ++i)
    {
        if (i < size)
        {
            pxgArenaSetU(fBase + 16u + i * 4u, ids[i]);
            pxgArenaSetF(fBase + 64u + i * 4u, coeff[i]);
            pxgArenaSetF(fBase + 88u + i * 4u, flr[i]);
            mobility += coeff[i] * coeff[i] * pxgArenaF(t.state + ids[i] * 40u + 36u);
            if (((planes & (1u << i)) != 0u) || (force && coeff[i] != 0.0f))
            {
                const uint prev = pxgArenaAtomicExchangeU(t.selfHeads + ids[i] * 4u, 6u * rowIdx + i);
                pxgArenaSetU(fBase + 40u + i * 4u, prev);
            }
            else
            {
                pxgArenaSetU(fBase + 40u + i * 4u, PXG_MAX_U32);
            }
        }
        else
        {
            pxgArenaSetU(fBase + 16u + i * 4u, 0u);
            pxgArenaSetU(fBase + 40u + i * 4u, PXG_MAX_U32);
            pxgArenaSetF(fBase + 64u + i * 4u, 0.0f);
            pxgArenaSetF(fBase + 88u + i * 4u, 0.0f);
        }
    }
    const float rhoVal = (force && mobility > 0.0f) ? (AVBD_CONTACT_CONDITIONING / (mobility * dt * dt)) : 0.0f;
    pxgArenaSetF(fBase + 112u, rhoVal);
    pxgArenaAtomicAddU(t.diagnostics + (material ? 24u : 28u), 1u);
}

[noinline]
void avbdSurfQueryPairWgsl(AvbdSurfTableWgsl t, uint triIndices, uint a, uint b, float dt)
{
    const uint4 p = pxgArenaLdUint4(triIndices + a * 16u);
    const uint4 q = pxgArenaLdUint4(triIndices + b * 16u);
    uint pa[3];
    uint qa[3];
    uint np = 0u;
    uint nq = 0u;
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint v = avbdSurfTriNode(p, k);
        const uint w = avbdSurfTriNode(q, k);
        if (v != q.x && v != q.y && v != q.z) pa[np++] = v;
        if (w != p.x && w != p.y && w != p.z) qa[nq++] = w;
    }
    if (np == 0u)
        return;
    const uint nbPasses = (np < 3u) ? 2u : 1u;
    for (uint pass = 0u; pass < nbPasses; ++pass)
    {
        uint ids[6] = { 0u, 0u, 0u, 0u, 0u, 0u };
        const uint nSplit = (pass == 0u) ? np : nq;
        const uint4 otherTri = (pass == 0u) ? q : p;
        for (uint i = 0u; i < nSplit; ++i) ids[i] = (pass == 0u) ? pa[i] : qa[i];
        for (uint i = 0u; i < 3u; ++i) ids[nSplit + i] = avbdSurfTriNode(otherTri, i);
        avbdSurfCertifyPairWgsl(t, nSplit, nSplit + 3u, ids, dt);
    }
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
        pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
        return;
    }
    uint index = first;
    while (mask != 0u)
    {
        pxgArenaStUint2(t.pairs + (index++) * 8u, uint2(face, begin + firstbitlow(mask)));
        mask &= (mask - 1u);
    }
}

[noinline]
void avbdSurfBoundFaceWgsl(AvbdSurfTableWgsl t, uint f, uint triIndices, float dt)
{
    const uint4 tri = pxgArenaLdUint4(triIndices + f * 16u);
    AvbdSurfBox b = avbdSurfBoxEmpty();
    for (uint k = 0u; k < 3u; ++k)
    {
        const uint v = avbdSurfTriNode(tri, k);
        const PxgVec3 st = pxgArenaLdVec3(t.state + v * 40u);
        const PxgVec3 sd = pxgArenaLdVec3(t.seeds + v * 12u);
        AvbdSurfBox vb;
        vb.lo = avbdSurfVec3Min(st, sd);
        vb.hi = avbdSurfVec3Max(st, sd);
        b = avbdSurfBoxMerge(b, vb);
    }
    const float sep = t.ogcSep;
    const float m = max(1.5f * t.radius, sep + 0.5f * t.radius) +
        8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(avbdSurfVec3Max(avbdSurfVec3Abs(b.lo), avbdSurfVec3Abs(b.hi))));
    const PxgVec3 margin = pxgVec3(m, m, m);
    AvbdSurfBox fb;
    fb.lo = b.lo - margin;
    fb.hi = b.hi + margin;
    avbdSurfStBoxWgsl(t.faceBoxes + f * 24u, fb);
    for (uint k = 0u; k < 3u; ++k)
    {
        uint ids[6] = {
            avbdSurfTriNode(tri, k),
            avbdSurfTriNode(tri, (k + 1u) % 3u),
            avbdSurfTriNode(tri, (k + 2u) % 3u),
            0u, 0u, 0u
        };
        avbdSurfCertifyPairWgsl(t, 1u, 3u, ids, dt);
    }
}

void avbdSurfBoundLeafWgsl(AvbdSurfTableWgsl t, uint l)
{
    AvbdSurfBox b = avbdSurfBoxEmpty();
    const uint endF = min(8u * l + 8u, t.faces);
    for (uint f = 8u * l; f < endF; ++f)
        b = avbdSurfBoxMerge(b, avbdSurfLdBoxWgsl(t.faceBoxes + f * 24u));
    avbdSurfStBoxWgsl(t.boxes + (t.leaves + l) * 24u, b);
}

[noinline]
void avbdSurfCollectPairsWgsl(AvbdSurfTableWgsl t, uint a)
{
    uint stack[32];
    uint top = 1u;
    stack[0] = 1u;
    const AvbdSurfBox box = avbdSurfLdBoxWgsl(t.faceBoxes + a * 24u);
    while (top > 0u)
    {
        const uint node = stack[--top];
        if (!avbdSurfBoxOverlaps(box, avbdSurfLdBoxWgsl(t.boxes + node * 24u)))
            continue;
        if (node >= t.leaves)
        {
            const uint begin = (node - t.leaves) * 8u;
            avbdSurfAppendLeafPairsWgsl(t, a, begin, box);
        }
        else
        {
            stack[top++] = node * 2u + 1u;
            stack[top++] = node * 2u;
        }
    }
}

[noinline]
void avbdSurfPackPlaneRangeWgsl(AvbdSurfTableWgsl t, uint v)
{
    uint cnt = 0u;
    for (uint ref = pxgArenaU(t.selfHeads + v * 4u); ref != PXG_MAX_U32;)
    {
        ++cnt;
        ref = pxgArenaU(t.features + (ref / 6u) * 136u + 40u + (ref % 6u) * 4u);
    }
    const uint first = (cnt > 0u) ? pxgArenaAtomicAddU(t.planeCount, cnt) : 0u;
    uint entry = first;
    uint force = first;
    for (uint ref = pxgArenaU(t.selfHeads + v * 4u); ref != PXG_MAX_U32;)
    {
        const uint id = ref / 6u;
        const uint k = ref % 6u;
        const uint fBase = t.features + id * 136u;
        const PxgVec3 rn = pxgArenaLdVec3(fBase + 0u);
        const uint split = pxgArenaU(fBase + 128u);
        const bool second = (k >= split);
        const PxgVec3 pn = second ? (rn * -1.0f) : rn;
        pxgArenaStFloat4(t.planes + entry * 16u, float4(pn.x, pn.y, pn.z, pxgArenaF(fBase + 88u + k * 4u)));
        pxgArenaSetU(t.planeRows + (entry++) * 4u, 2u * id + (second ? 1u : 0u));
        if (pxgArenaF(fBase + 112u) != 0.0f && pxgArenaF(fBase + 64u + k * 4u) != 0.0f)
            pxgArenaSetU(t.forceRefs + (force++) * 4u, ref);
        ref = pxgArenaU(fBase + 40u + k * 4u);
    }
    pxgArenaStUint4(t.planeRanges + v * 16u, uint4(first, entry, force, 0u));
}

float avbdSurfPlaneFloorWgsl(AvbdSurfTableWgsl t, uint entry, float original, bool seedOnly)
{
    const uint code = pxgArenaU(t.planeRows + entry * 4u);
    const uint featIdx = code >> 1u;
    float base = original;
    if (seedOnly)
    {
        const uint fBase = t.features + featIdx * 136u;
        const uint split = pxgArenaU(fBase + 128u);
        const float rho = pxgArenaF(fBase + 112u);
        if (split == 3u && rho > 0.0f)
        {
            const float gap = pxgArenaF(fBase + 12u);
            const float pad = 0.5f * (min(gap, t.ogcSep) - min(gap, 0.05f * t.radius));
            base = min(0.0f, original + max(0.0f, pad));
        }
    }
    const float shift = pxgArenaF(t.planeShift + featIdx * 4u);
    return base + (((code & 1u) != 0u) ? (-shift) : shift);
}

void avbdSurfBuildOgcWgsl(AvbdSurfTableWgsl t, AvbdSurfClothWgsl fc, float dt, uint tid, uint stride)
{
    if (tid == 0u)
    {
        pxgArenaSetU(t.featureCount, 0u);
        pxgArenaSetU(t.pairCount, 0u);
        pxgArenaSetU(t.pairCount + 4u, 0u);
        pxgArenaSetU(t.planeCount, 0u);
    }
    const bool hasRows = pxgWgUniformB(t.nrRows != 0u && pxgArenaU(t.nrRows) != 0u);
    if (hasRows)
    {
        const uint nr = min(pxgArenaU(t.nrRows), t.capacity);
        const uint lvl2Count = pxgArenaU(t.levelsBase + 144u + 64u);
        for (uint i = tid; i < lvl2Count; i += stride)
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
    for (uint v = tid; v < t.count; v += stride)
    {
        pxgArenaSetU(t.selfHeads + v * 4u, PXG_MAX_U32);
        const float invM = pxgArenaF(t.state + v * 40u + 36u);
        const PxgVec3 sd = (invM > 0.0f)
            ? avbdSurfPredictOnSupportWgsl(t, fc.positionInvMass, v)
            : pxgArenaLdVec3(t.state + v * 40u);
        pxgArenaStVec3(t.seeds + v * 12u, sd);
    }
    pxgStorageGroupBarrier();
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
        pxgArenaAtomicMaxU(t.diagnostics + 16u, fcNow);
        if (fcNow != 0u)
            pxgArenaAtomicAddU(t.diagnostics + 20u, 1u);
    }
}

[noinline]
PxgVec3 avbdSurfProjectOgcWgsl(bool seedOnly, AvbdSurfTableWgsl t, uint posArr, uint id, PxgVec3 pIn, PxgVec3 accepted)
{
    const PxgVec3 start = pxgArenaLdVec3(t.state + id * 40u);
    const PxgVec3 travel = pxgArenaLdVec3(t.seeds + id * 12u) - start;
    const float travelSq = pxgDot(travel, travel);
    const float guard = 4.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
    const uint4 range = pxgArenaLdUint4(t.planeRanges + id * 16u);

    PxgVec3 p = avbdSurfClipCapsule(start, travel, travelSq, t.radius, pIn);
    const PxgVec3 disp = p - accepted;
    float fraction = 1.0f;
    PxgVec3 hitNormal = pxgVec3Zero();
    bool hitPlane = false;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = pxgArenaLdFloat4(t.planes + entry * 16u);
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float flr = avbdSurfPlaneFloorWgsl(t, entry, plane.w, seedOnly);
        const float value = pxgDot(n, disp);
        if (value < 0.0f)
        {
            const float slack = pxgDot(n, accepted - start) - flr;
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
    slideCand = avbdSurfClipCapsule(start, travel, travelSq, t.radius, slideCand);
    const PxgVec3 slideDisp = slideCand - hitP;
    if (pxgDot(slideDisp, disp) <= 0.0f)
        return hitP;

    float slideFrac = 1.0f;
    for (uint entry = range.x; entry < range.y; ++entry)
    {
        const float4 plane = pxgArenaLdFloat4(t.planes + entry * 16u);
        const PxgVec3 n = pxgVec3(plane.x, plane.y, plane.z);
        const float flr = avbdSurfPlaneFloorWgsl(t, entry, plane.w, seedOnly);
        const float value = pxgDot(n, slideDisp);
        if (value < 0.0f)
        {
            const float slack = pxgDot(n, hitP - start) - flr;
            if (slack + value < 0.0f)
            {
                const float frac = max(0.0f, slack) / (-value);
                slideFrac = min(slideFrac, frac);
            }
        }
    }
    return hitP + slideDisp * slideFrac;
}

float avbdSurfSelfMotionWgsl(AvbdSurfTableWgsl t, uint fBase, uint posArr, uint currentColor, uint dest)
{
    PxgVec3 disp = pxgVec3Zero();
    const uint sz = pxgArenaU(fBase + 132u);
    for (uint k = 0u; k < sz; ++k)
    {
        const uint i = pxgArenaU(fBase + 16u + k * 4u);
        PxgVec3 x;
        if (i != dest && pxgArenaU(t.nodeColor + i * 4u) == currentColor)
            x = pxgArenaLdVec3(t.snapshot + i * 12u);
        else
        {
            const float4 pf = pxgArenaLdFloat4(posArr + i * 16u);
            x = pxgVec3(pf.x, pf.y, pf.z);
        }
        disp = disp + (x - pxgArenaLdVec3(t.state + i * 40u)) * pxgArenaF(fBase + 64u + k * 4u);
    }
    return pxgDot(pxgArenaLdVec3(fBase + 0u), disp);
}

[noinline]
void avbdSurfSolveStaticContactWgsl(
    bool residualOnly, AvbdSurfTableWgsl t, uint id,
    PxgVec3 stStart, PxgVec3 p, float inertia,
    PxgVec3 g, PxgMat33 H, inout PxgVec3 dp,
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
    if (!avbdVolSolveNodal3(H, staticNormal * -1.0f, u))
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
            const float q = pxgDot(dsFree, pxgMat33Transform(H, dsFree));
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
        const float hTrace = H.column0.x + H.column1.y + H.column2.z;
        const float hn = pxgDot(staticNormal, pxgMat33Transform(H, staticNormal));
        const float ht = max(inertia, 0.5f * (hTrace - hn));
        const PxgVec3 gT = g - staticNormal * pxgDot(staticNormal, g);
        const PxgVec3 slipVec = (toTarget * -1.0f) + staticNormal * pxgDot(staticNormal, toTarget);
        const float slipLen = sqrt(pxgDot(slipVec, slipVec));
        const float rRho = pxgArenaF(bBase + 88u);
        const float stCap = max(rRho / AVBD_CONTACT_CONDITIONING, 2.0f * ht);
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
        extraStiff += max(max(rRho, hn), stVal);
        hasStaticResidual = true;
    }
}

[noinline]
void avbdSurfSolveNodeWgsl(
    bool residualOnly, AvbdSurfTableWgsl t, uint posArr, uint id,
    float dt, bool substepped, uint livePoses, bool seedPredict = false)
{
    const uint stAddr = t.state + id * 40u;
    const float invMass = pxgArenaF(stAddr + 36u);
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
    const PxgVec3 stStart = pxgArenaLdVec3(stAddr + 0u);
    const PxgVec3 stHat = pxgArenaLdVec3(stAddr + 12u);
    const float4 pf = pxgArenaLdFloat4(posArr + id * 16u);
    const PxgVec3 p = pxgVec3(pf.x, pf.y, pf.z);
    const float inertia = 1.0f / (dt * dt * invMass);
    const PxgVec3 stSeed = pxgArenaLdVec3(t.seeds + id * 12u);
    const PxgVec3 dSeed = p - stSeed;
    const PxgVec3 dStart = p - stStart;
    const float maxTravel = residualOnly ? 0.0f
        : (substepped
            ? (0.25f * t.radius + sqrt(pxgDot(dSeed, dSeed)))
            : (t.radius + sqrt(max(pxgDot(dStart, dStart), pxgDot(dSeed, dSeed)))));
    const PxgVec3 target = seedPredict ? stSeed : stHat;
    PxgVec3 g = (p - target) * inertia;
    PxgMat33 H = avbdVolMat33Diag(inertia);
    float extraStiff = 0.0f;
    const bool needMetric = (!residualOnly) || (pxgArenaU(t.heads + id * 4u) != PXG_MAX_U32);

    const uint oBeg = pxgArenaU(t.offsets + id * 4u);
    const uint oEnd = pxgArenaU(t.offsets + (id + 1u) * 4u);
    for (uint j = oBeg; j < oEnd; ++j)
    {
        const uint ref = pxgArenaU(t.refs + j * 4u);
        const uint k = ref & 3u;
        const uint eBase = t.elements + (ref >> 2u) * 84u;
        const uint kind = pxgArenaU(eBase + 0u);
        const uint arity = (kind == 0u) ? 3u : 4u;
        uint eNodes[4];
        PxgVec3 x[4];
        for (uint a = 0u; a < arity; ++a)
        {
            eNodes[a] = pxgArenaU(eBase + 56u + a * 4u);
            const float4 pa = pxgArenaLdFloat4(posArr + eNodes[a] * 16u);
            x[a] = pxgVec3(pa.x, pa.y, pa.z);
        }
        if (kind == 0u)
        {
            const PxgVec3 sh0 = pxgArenaLdVec3(eBase + 4u);
            const PxgVec3 sh1 = pxgArenaLdVec3(eBase + 16u);
            const PxgVec3 sh2 = pxgArenaLdVec3(eBase + 28u);
            const float rArea = pxgArenaF(eBase + 40u);
            const float eMu = pxgArenaF(eBase + 72u);
            const float eLam = pxgArenaF(eBase + 76u);
            if (!avbdSurfMembrane(needMetric, sh0, sh1, sh2, rArea, eMu, eLam, x[0], x[1], x[2], k, g, H, maxTravel))
            {
                if (seedPredict) continue;
                pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
                return;
            }
            if (t.elasticDamp > 0.0f)
            {
                const float eta = t.elasticDamp / dt;
                const PxgVec3 a = (x[1] - x[0]) * sh1.x + (x[2] - x[0]) * sh2.x;
                const PxgVec3 b = (x[1] - x[0]) * sh1.y + (x[2] - x[0]) * sh2.y;
                const PxgVec3 s0 = pxgArenaLdVec3(t.state + eNodes[0] * 40u);
                const PxgVec3 s1 = pxgArenaLdVec3(t.state + eNodes[1] * 40u);
                const PxgVec3 s2 = pxgArenaLdVec3(t.state + eNodes[2] * 40u);
                const PxgVec3 a0 = (s1 - s0) * sh1.x + (s2 - s0) * sh2.x;
                const PxgVec3 b0 = (s1 - s0) * sh1.y + (s2 - s0) * sh2.y;
                const float e00 = 0.5f * (pxgDot(a, a) - pxgDot(a0, a0));
                const float e11 = 0.5f * (pxgDot(b, b) - pxgDot(b0, b0));
                const float e01 = 0.5f * (pxgDot(a, b) - pxgDot(a0, b0));
                const float tr = e00 + e11;
                const float u = eMu * rArea * eta;
                const float l = eLam * rArea * eta;
                const float s00 = 2.0f * u * e00 + l * tr;
                const float s11 = 2.0f * u * e11 + l * tr;
                const float s01 = 2.0f * u * e01;
                const PxgVec3 sk = (k == 0u) ? sh0 : ((k == 1u) ? sh1 : sh2);
                g = g + a * (s00 * sk.x + s01 * sk.y) + b * (s01 * sk.x + s11 * sk.y);
                if (needMetric)
                {
                    const PxgVec3 fs = a * sk.x + b * sk.y;
                    const float ss = sk.x * sk.x + sk.y * sk.y;
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolMat33Add(avbdVolOuter(a, a), avbdVolOuter(b, b)), u * ss));
                    H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(fs, fs), u + l));
                }
            }
        }
        else
        {
            const float rLen = pxgArenaF(eBase + 44u);
            const float rCos = pxgArenaF(eBase + 48u);
            const float rSin = pxgArenaF(eBase + 52u);
            const float eBend = pxgArenaF(eBase + 80u);
            PxgVec3 hg;
            PxgMat33 hH;
            if (!avbdSurfHingeSample(x[0], x[1], x[2], x[3], rLen, rCos, rSin, eBend, k, hg, hH))
            {
                if (seedPredict) continue;
                pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
                return;
            }
            g = g + hg;
            if (needMetric) H = avbdVolMat33Add(H, hH);
            if (t.bendDamp > 0.0f && eBend > 0.0f)
            {
                const PxgVec3 s0 = pxgArenaLdVec3(t.state + eNodes[0] * 40u);
                const PxgVec3 s1 = pxgArenaLdVec3(t.state + eNodes[1] * 40u);
                const PxgVec3 s2 = pxgArenaLdVec3(t.state + eNodes[2] * 40u);
                const PxgVec3 s3 = pxgArenaLdVec3(t.state + eNodes[3] * 40u);
                const PxgVec3 es = s0 - s2, fs = s1 - s2, hs = s3 - s2;
                PxgVec3 ns0 = pxgCross(hs, es), ns1 = pxgCross(fs, hs);
                const float rs0 = sqrt(pxgDot(ns0, ns0));
                const float rs1 = sqrt(pxgDot(ns1, ns1));
                const float ls = sqrt(pxgDot(hs, hs));
                const PxgVec3 ec = x[0] - x[2], fc0 = x[1] - x[2], hc = x[3] - x[2];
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
                    const float kd = eBend * rLen * (t.bendDamp / dt);
                    g = g + dTheta * (kd * dSin);
                    if (residualOnly) extraStiff += kd * pxgDot(dTheta, dTheta);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(dTheta, dTheta), kd));
                }
            }
        }
    }

    const uint4 range = seedPredict ? uint4(0u, 0u, 0u, 0u) : pxgArenaLdUint4(t.planeRanges + id * 16u);
    const uint myColor = residualOnly ? PXG_MAX_U32 : pxgArenaU(t.nodeColor + id * 4u);
    for (uint j = range.x; j < range.z; ++j)
    {
        const uint ref = pxgArenaU(t.forceRefs + j * 4u);
        const uint fBase = t.features + (ref / 6u) * 136u;
        const uint k = ref % 6u;
        const PxgVec3 rn = pxgArenaLdVec3(fBase + 0u);
        const float rGap = pxgArenaF(fBase + 12u);
        const float rRho = pxgArenaF(fBase + 112u);
        const float rDualX = pxgArenaF(fBase + 116u);
        const float gap = rGap + avbdSurfSelfMotionWgsl(t, fBase, posArr, myColor, id);
        const AvbdSurfOgcAct env = avbdSurfOgcNormalEnvelope(gap, rDualX, rRho, t.ogcSep, rRho);
        const float w = pxgArenaF(fBase + 64u + k * 4u);
        g = g - rn * (w * env.force);
        if (residualOnly)
        {
            extraStiff += abs(w) * env.hessian;
            if (needMetric)
                H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(rn, rn), abs(w) * env.hessian));
        }
        else
        {
            float sameWeight = 0.0f;
            const uint rSz = pxgArenaU(fBase + 132u);
            for (uint a = 0u; a < rSz; ++a)
            {
                const uint aid = pxgArenaU(fBase + 16u + a * 4u);
                if (pxgArenaU(t.nodeColor + aid * 4u) == myColor)
                    sameWeight += abs(pxgArenaF(fBase + 64u + a * 4u));
            }
            H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdVolOuter(rn, rn), abs(w) * sameWeight * env.hessian));
        }
    }

    const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(p));
    bool hasStaticPlane = false;
    for (uint ref = pxgArenaU(t.heads + id * 4u); ref != PXG_MAX_U32;)
    {
        const uint rBase = t.rows + (ref / 3u) * 176u;
        const uint k = ref % 3u;
        const uint isDyn = pxgArenaU(rBase + 136u);
        const uint arity = pxgArenaU(rBase + 60u);
        if (isDyn == 0u && arity == 1u)
        {
            hasStaticPlane = true;
        }
        else
        {
            const float w = avbdSurfVec3Comp(pxgArenaLdVec3(rBase + 32u), k);
            const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
            PxgVec3 f;
            float sn, stVal;
            avbdSurfForce(rn, pxgArenaF(rBase + 12u), pxgArenaF(rBase + 88u),
                pxgArenaLdVec3(rBase + 64u), pxgArenaF(rBase + 44u),
                avbdSurfDeltaWgsl(t, rBase, posArr), f, sn, stVal);
            g = g + f * w;
            if (residualOnly) extraStiff += ((isDyn != 0u) ? stVal : max(sn, stVal)) * (w * w);
            if (needMetric)
            {
                const PxgMat33 mRow = avbdVolMat33Add(
                    avbdVolMat33Scale(avbdVolOuter(rn, rn), sn - stVal),
                    avbdVolMat33Diag(stVal));
                H = avbdVolMat33Add(H, avbdVolMat33Scale(mRow, w * w));
            }
        }
        ref = pxgArenaU(rBase + 96u + k * 4u);
    }

    if (t.attachHeads != 0u && t.attachRows != 0u)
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
            if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(aRho * (w * w)));
            ref = pxgArenaU(aBase + 16u + k * 4u);
        }
    }

    if (t.coupleHeads != 0u && t.couplingRows != 0u)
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
                        const float4 pm = pxgArenaLdFloat4(posArr + mv * 16u);
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - pxgArenaLdVec3(t.state + mv * 40u)) * pxgArenaF(cBase + 128u + m * 4u);
                    }
                    const AvbdSoftContactEval ev = avbdSoftEvalContactLaw(
                        n, pxgArenaF(cBase + 12u), rho, pxgArenaF(cBase + 172u), pxgArenaF(cBase + 28u), dual, delta);
                    g = g + ev.force * w;
                    if (residualOnly) extraStiff += ev.st1 * (w * w);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(n, ev), w * w));
                }
                else
                {
                    PxgVec3 xc = pxgVec3Zero();
                    for (uint m = 0u; m < arity; ++m)
                    {
                        const uint mv = pxgArenaU(cBase + 112u + m * 4u);
                        const float4 pm = pxgArenaLdFloat4(posArr + mv * 16u);
                        xc = xc + pxgVec3(pm.x, pm.y, pm.z) * pxgArenaF(cBase + 128u + m * 4u);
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
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(rho * (w * w)));
                }
            }
            ref = pxgArenaU(cBase + 144u + k * 4u);
        }
    }

    if (t.femAttachHeads != 0u && t.femAttachRows != 0u)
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
                    const float4 pm = pxgArenaLdFloat4(posArr + mv * 16u);
                    pSelf = pSelf + pxgVec3(pm.x, pm.y, pm.z) * pxgArenaF(fBase + wtsOff + m * 4u);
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
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Scale(avbdSoftContactHessian3(fn, ev), mmScale * w * w));
                }
                else
                {
                    const PxgVec3 err = (side == 0u) ? (pSelf - pOther) : (pOther - pSelf);
                    const PxgVec3 f = pxgArenaLdVec3(fBase + 0u) + err * rho;
                    g = g + f * (sign * w);
                    if (residualOnly) extraStiff += mmScale * rho * (w * w);
                    if (needMetric) H = avbdVolMat33Add(H, avbdVolMat33Diag(mmScale * rho * (w * w)));
                }
            }
            ref = pxgArenaU(fBase + ((side == 0u) ? 160u : 176u) + k * 4u);
        }
    }

    PxgVec3 dp = pxgVec3Zero();
    PxgVec3 staticNormal = pxgVec3Zero();
    PxgVec3 staticResidual = pxgVec3Zero();
    bool hasStaticResidual = false;
    if (!residualOnly || hasStaticPlane)
    {
        if (!avbdVolSolveNodal3(H, g, dp))
        {
            if (!seedPredict) pxgArenaAtomicAddU(t.diagnostics + 12u, 1u);
            return;
        }
        if (hasStaticPlane)
            avbdSurfSolveStaticContactWgsl(residualOnly, t, id, stStart, p, inertia, g, H, dp,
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
        for (uint ref = pxgArenaU(t.heads + id * 4u); ref != PXG_MAX_U32;)
        {
            const uint rBase = t.rows + (ref / 3u) * 176u;
            const PxgVec3 rn = pxgArenaLdVec3(rBase + 0u);
            const uint isDyn = pxgArenaU(rBase + 136u);
            const uint arity = pxgArenaU(rBase + 60u);
            const float gap = (isDyn != 0u || arity != 1u)
                ? (pxgArenaF(rBase + 12u) + pxgDot(avbdSurfDeltaWgsl(t, rBase, posArr), rn))
                : (pxgDot(rn, p - pxgArenaLdVec3(rBase + 16u)) - pxgArenaF(rBase + 92u));
            const float load = pxgDot(rn, g);
            if (gap <= guard && load > inward) { normal = rn; inward = load; }
            ref = pxgArenaU(rBase + 96u + (ref % 3u) * 4u);
        }
        if (t.coupleHeads != 0u && t.couplingRows != 0u)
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
                        const float4 pm = pxgArenaLdFloat4(posArr + mv * 16u);
                        delta = delta + (pxgVec3(pm.x, pm.y, pm.z) - pxgArenaLdVec3(t.state + mv * 40u)) * pxgArenaF(cBase + 128u + m * 4u);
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
    const PxgVec3 nextP = seedPredict ? cand : avbdSurfProjectOgcWgsl(false, t, posArr, id, cand, p);
    if (!seedPredict || avbdIsFiniteV3(nextP))
        pxgArenaStFloat4(posArr + id * 16u, float4(nextP.x, nextP.y, nextP.z, invMass));
}

void avbdSurfSeedWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride)
{
    for (uint i = tid; i < t.count; i += stride)
    {
        const uint stAddr = t.state + i * 40u;
        const PxgVec3 start = pxgArenaLdVec3(stAddr + 0u);
        const float invM = pxgArenaF(stAddr + 36u);
        const PxgVec3 p = (invM > 0.0f)
            ? avbdSurfProjectOgcWgsl(true, t, posArr, i, pxgArenaLdVec3(t.seeds + i * 12u), start)
            : start;
        pxgArenaStFloat4(posArr + i * 16u, float4(p.x, p.y, p.z, invM));
    }
}

[noinline]
void avbdSurfRestrictBasisWgsl(AvbdSurfTableWgsl t, uint posArr, float dt, AvbdSurfLevelWgsl level, uint i)
{
    PxgVec3 g = pxgVec3Zero();
    PxgVec3 moment = pxgVec3Zero();
    PxgVec3 centroid = pxgVec3Zero();
    const uint beg = pxgArenaU(level.offsets + i * 4u);
    const uint end = pxgArenaU(level.offsets + (i + 1u) * 4u);
    PxgVec3 pivot = pxgVec3Zero();
    if (beg < end)
    {
        const uint pv = pxgArenaU(level.terms + beg * 8u);
        const float4 pf = pxgArenaLdFloat4(posArr + pv * 16u);
        pivot = pxgVec3(pf.x, pf.y, pf.z);
    }
    float mass = 0.0f;
    float second = 0.0f;
    float extraStiff = 0.0f;
    for (uint j = beg; j < end; ++j)
    {
        const uint tv = pxgArenaU(level.terms + j * 8u);
        const float tw = pxgArenaF(level.terms + j * 8u + 4u);
        const float inv = pxgArenaF(t.state + tv * 40u + 36u);
        if (inv > 0.0f)
        {
            const float4 pf = pxgArenaLdFloat4(posArr + tv * 16u);
            const PxgVec3 arm = pxgVec3(pf.x, pf.y, pf.z) - pivot;
            const float m = tw / inv;
            const PxgVec3 force = pxgArenaLdVec3(t.residual + tv * 12u) * tw;
            centroid = centroid + arm * m;
            second += pxgDot(arm, arm) * m;
            moment = moment + pxgCross(arm, force);
            g = g + force;
            mass += m;
            extraStiff += pxgArenaF(t.snapshot + tv * 12u) * tw;
        }
    }
    const float dampFactor = 1.0f + max(0.0f, t.elasticDamp / dt);
    const float diag = pxgArenaF(level.stiffness + i * 4u) * dampFactor + extraStiff + mass / (dt * dt);
    pxgArenaStVec3(level.delta + i * 12u, (diag > 0.0f) ? (g * (-1.0f / diag)) : pxgVec3Zero());
    const PxgVec3 center = (mass > 0.0f) ? (centroid * (1.0f / mass)) : pxgVec3Zero();
    const float radius2 = (mass > 0.0f) ? (second / mass - pxgDot(center, center)) : 0.0f;
    pxgArenaStVec3(level.centers + i * 12u, pivot + center);
    pxgArenaStVec3(level.rotations + i * 12u,
        (radius2 > 0.0f && diag > 0.0f) ? ((moment - pxgCross(center, g)) * (-1.0f / (diag * radius2))) : pxgVec3Zero());
}

[noinline]
PxgVec3 avbdSurfProlongBasisPosWgsl(AvbdSurfTableWgsl t, uint posArr, AvbdSurfLevelWgsl level, uint v, bool seedPredict = false)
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
        const PxgVec3 di = pxgArenaLdVec3(level.delta + i * 12u);
        const PxgVec3 ri = pxgArenaLdVec3(level.rotations + i * 12u);
        const PxgVec3 ci = pxgArenaLdVec3(level.centers + i * 12u);
        delta = delta + (di + pxgCross(ri, x - ci)) * w;
    }
    const PxgVec3 normal = pxgArenaLdVec3(t.supportNormals + v * 12u);
    delta = delta - normal * pxgDot(normal, delta);
    const PxgVec3 cand = avbdSurfAdmissibleRigidWgsl(false, t, posArr, v, x + delta);
    if (seedPredict)
        return avbdIsFiniteV3(cand) ? cand : x;
    return avbdSurfProjectOgcWgsl(false, t, posArr, v, cand, x);
}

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
        if (xf.w != 0.0f)
        {
            const PxgVec3 r = pxgArenaLdVec3(t.residual + v * 12u);
            pxgArenaStFloat4(posArr + v * 16u, float4(r.x, r.y, r.z, xf.w));
        }
    }
    pxgStorageGroupBarrier();
}

[noinline]
void avbdSurfRecenterEndPlanesWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride)
{
    const uint cnt = min(pxgArenaU(t.featureCount), t.featureCapacity);
    for (uint j = tid; j < cnt; j += stride)
    {
        const uint fBase = t.features + j * 136u;
        const PxgVec3 rn = pxgArenaLdVec3(fBase + 0u);
        const uint split = pxgArenaU(fBase + 128u);
        const uint sz = pxgArenaU(fBase + 132u);
        const float previous = pxgArenaF(t.planeShift + j * 4u);
        float minA = PXG_MAX_F32;
        float minB = PXG_MAX_F32;
        for (uint k = 0u; k < sz; ++k)
        {
            const uint v = pxgArenaU(fBase + 16u + k * 4u);
            const PxgVec3 start = pxgArenaLdVec3(t.state + v * 40u);
            const float guard = 8.0f * AVBD_SURF_EPS_F32 * (1.0f + avbdSurfVec3AbsMax(start));
            const float4 pf = pxgArenaLdFloat4(posArr + v * 16u);
            const float motion = pxgDot(rn, pxgVec3(pf.x, pf.y, pf.z) - start);
            const float flr = pxgArenaF(fBase + 88u + k * 4u);
            const float val = ((k < split) ? motion : (-motion)) - flr - guard;
            if (k < split) minA = min(minA, val);
            else minB = min(minB, val);
        }
        pxgArenaSetF(t.planeShift + j * 4u, previous + 0.5f * (max(0.0f, minA - previous) - max(0.0f, minB + previous)));
    }
}

void avbdSurfPrimalWgsl(
    AvbdSurfTableWgsl t, uint posArr, float dt, uint tid, uint stride,
    uint iteration, uint totalIterations, bool substepped, uint livePoses)
{
    if (iteration == 0u)
    {
        const uint sweeps = substepped ? 1u : 2u;
        for (uint sweep = 0u; sweep < sweeps; ++sweep)
        {
            avbdSurfRecenterEndPlanesWgsl(t, posArr, tid, stride);
            pxgStorageGroupBarrier();
            for (uint v = tid; v < t.count; v += stride)
            {
                const float4 accepted = pxgArenaLdFloat4(posArr + v * 16u);
                if (accepted.w > 0.0f)
                {
                    const PxgVec3 np = avbdSurfProjectOgcWgsl(true, t, posArr, v,
                        pxgArenaLdVec3(t.seeds + v * 12u), pxgVec3(accepted.x, accepted.y, accepted.z));
                    pxgArenaStFloat4(posArr + v * 16u, float4(np.x, np.y, np.z, accepted.w));
                }
            }
            pxgStorageGroupBarrier();
        }
    }
    const bool finalIter = (iteration + 1u >= totalIterations);
    const uint lvl2Count = pxgWgUniform(pxgArenaU(t.levelsBase + 144u + 64u));
    const uint numLevels = (substepped && lvl2Count < 16u) ? 2u : 3u;
    const uint numColors = pxgWgUniform(t.colors);
    for (uint phase = 0u; phase < 2u; ++phase)
    {
        const bool doBasis = (phase == 0u) ? finalIter : (!finalIter);
        if (doBasis)
        {
            if (phase == 0u)
            {
                avbdSurfRecenterEndPlanesWgsl(t, posArr, tid, stride);
                pxgStorageGroupBarrier();
            }
            const uint lvlIdx = (phase == 0u) ? 0u : (iteration % numLevels);
            avbdSurfBasisPrimalWgsl(t, posArr, dt, tid, stride, lvlIdx, livePoses);
        }
        if (phase == 0u)
        {
            avbdSurfRecenterEndPlanesWgsl(t, posArr, tid, stride);
            for (uint i = tid; i < t.count; i += stride)
            {
                const float4 pf = pxgArenaLdFloat4(posArr + i * 16u);
                pxgArenaStVec3(t.snapshot + i * 12u, pxgVec3(pf.x, pf.y, pf.z));
            }
            pxgStorageGroupBarrier();
            for (uint c = 0u; c < numColors; ++c)
            {
                const uint cBeg = pxgArenaU(t.colorEnds + c * 4u);
                const uint cEnd = pxgArenaU(t.colorEnds + (c + 1u) * 4u);
                for (uint j = cBeg + tid; j < cEnd; j += stride)
                    avbdSurfSolveNodeWgsl(false, t, posArr, pxgArenaU(t.order + j * 4u), dt, substepped, livePoses);
                pxgStorageGroupBarrier();
            }
            avbdSurfRecenterEndPlanesWgsl(t, posArr, tid, stride);
        }
    }
}

[noinline]
void avbdSurfDualWgsl(AvbdSurfTableWgsl t, uint posArr, uint tid, uint stride, float dynGrow)
{
    const uint fCount = min(pxgArenaU(t.featureCount), t.featureCapacity);
    for (uint i = tid; i < fCount; i += stride)
    {
        const uint fBase = t.features + i * 136u;
        const float rho = pxgArenaF(fBase + 112u);
        if (rho == 0.0f) continue;
        const float gap = pxgArenaF(fBase + 12u) + avbdSurfSelfMotionWgsl(t, fBase, posArr, PXG_MAX_U32, PXG_MAX_U32);
        const float dualX = pxgArenaF(fBase + 116u);
        pxgArenaSetF(fBase + 116u, -avbdSurfOgcNormalResolvent(-dualX - rho * gap, rho, t.ogcSep, rho));
    }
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
            avbdSurfDeltaWgsl(t, rBase, posArr), force, sn, stVal);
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
            pxgArenaStFloat4(fc.positionInvMass + i * 16u, float4(fs.x, fs.y, fs.z, im));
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
        pxgArenaStVec3(stAddr + 0u, start);
        pxgArenaStVec3(stAddr + 12u, hat);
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
    const AvbdSurfTableWgsl t = avbdSurfLdTableWgsl(tables + a * 624u);
    const AvbdSurfClothWgsl fc = avbdSurfLdClothWgsl(cloths, t.slot);
    const float dt = pxgArenaF(sharedDesc + 76u);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u)
    {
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
        pxgArenaStVec3(stAddr + 0u, start);
        pxgArenaStVec3(stAddr + 12u, (x.w > 0.0f) ? (start + vPred * dt) : start);
        pxgArenaStVec3(stAddr + 24u, start);
        pxgArenaSetF(stAddr + 36u, x.w);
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
        const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tables + actIdx * 624u);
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
                pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                continue;
            }
            const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
            const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(node) * 224u + 176u);
            if (artiRemapId >= iter.totalArticulationCapacity)
            {
                pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                continue;
            }
            const uint base = pxgArenaU(iter.artiLinkBase + artiRemapId * 4u);
            if (base == 0xFFFFFFFFu)
            {
                pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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
            pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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
            pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
            continue;
        }

        const uint clothMatId = (arity == 3u) ? pxgArenaLdU16(cloth.materialIndices + element * 2u) : 0u;
        if (rigidMaterialId >= rigidMaterialCount || (arity == 3u && clothMatId >= clothMaterialCount))
        {
            pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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
                pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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
        pxgArenaStVec3(rOutBase + 156u, pxgVec3Zero());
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
            const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tables + actIdx * 624u);
            if (table.coupleHeads == 0u) continue;
            const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, slot);

            uint rb = 0u;
            if (avbdNodeIsArtiWgsl(node))
            {
                if (iter.useFeatherstoneCoupling == 0u || iter.artiCoreDesc == 0u || iter.artiLinkBase == 0u)
                {
                    pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                    continue;
                }
                const uint bodySimArr = pxgArenaU(iter.artiCoreDesc + 0u);
                const uint artiRemapId = pxgArenaU(bodySimArr + avbdNodeIdWgsl(node) * 224u + 176u);
                const uint base = (artiRemapId < iter.totalArticulationCapacity) ? pxgArenaU(iter.artiLinkBase + artiRemapId * 4u) : 0xFFFFFFFFu;
                if (base == 0xFFFFFFFFu)
                {
                    pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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
                pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                continue;
            }

            uint arity = 0u;
            uint verts[3] = { 0u, 0u, 0u };
            PxgVec3 wts = pxgVec3Zero();
            if (avbdSurfIsVertexType(baryOrType1))
            {
                if (elemIdx >= cloth.nbVerts)
                {
                    pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                    continue;
                }
                arity = 1u; verts[0] = elemIdx; wts = pxgVec3(1.0f, 0.0f, 0.0f);
            }
            else
            {
                if (elemIdx >= cloth.nbTriangles)
                {
                    pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
                    continue;
                }
                const uint4 tri = pxgArenaLdUint4(cloth.triVertIndices + elemIdx * 16u);
                if (max(tri.x, max(tri.y, tri.z)) >= cloth.nbVerts)
                {
                    pxgArenaAtomicAddU(table.diagnostics + 12u, 1u);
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

    const uint heads0 = vol0 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth0 * 624u + 528u);
    const uint heads1 = vol1 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth1 * 624u + 528u);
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
        const uint fc0 = pxgArenaU(clothTables + actCloth0 * 624u + 544u);
        if (fc0 != 0u) pxgArenaAtomicAddU(fc0, 1u);
    }
    if (!vol1)
    {
        const uint fc1 = pxgArenaU(clothTables + actCloth1 * 624u + 544u);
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

    const uint heads0 = vol0 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth0 * 624u + 528u);
    const uint heads1 = vol1 ? volPool.femAttachHeads : pxgArenaU(clothTables + actCloth1 * 624u + 528u);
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
        const uint fc0 = pxgArenaU(clothTables + actCloth0 * 624u + 544u);
        if (fc0 != 0u) pxgArenaAtomicAddU(fc0, 1u);
    }
    if (!vol1)
    {
        const uint fc1 = pxgArenaU(clothTables + actCloth1 * 624u + 544u);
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
            const AvbdSurfTableWgsl ct = avbdSurfLdTableWgsl(clothTables + cAct * 624u);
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
                pxgArenaSetU(sheet.failure, 1u);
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
                pxgArenaSetU(sheet.failure, 1u);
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
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + localIdx * 624u);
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
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + localIdx * 624u);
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
            pxgArenaSetU(table.failure, 1u);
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

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepBvhLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint param,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const float dt = iter.dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        if (tid == 0u)
        {
            if (table.solvedStandalone != 0u)
                pxgArenaSetU(table.solvedStandalone, 0u);
            pxgArenaSetU(table.featureCount, 0u);
            pxgArenaSetU(table.pairCount, 0u);
            pxgArenaSetU(table.pairCount + 4u, 0u);
            pxgArenaSetU(table.planeCount, 0u);
        }
        if (table.nrRows != 0u && pxgArenaU(table.nrRows) != 0u)
        {
            const uint lvl2Count = pxgArenaU(table.levelsBase + 144u + 64u);
            for (uint i = tid; i < lvl2Count; i += stride)
                avbdSurfRestrictElasticWgsl(table, dt, i);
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
        for (uint v = tid; v < table.count; v += stride)
        {
            pxgArenaSetU(table.selfHeads + v * 4u, PXG_MAX_U32);
            const float invM = pxgArenaF(table.state + v * 40u + 36u);
            const PxgVec3 sd = (invM > 0.0f)
                ? avbdSurfPredictOnSupportWgsl(table, cloth.positionInvMass, v)
                : pxgArenaLdVec3(table.state + v * 40u);
            pxgArenaStVec3(table.seeds + v * 12u, sd);
        }
    }
    else if (phase == 5u)
    {
        for (uint l = tid; l < table.leaves; l += stride)
            avbdSurfBoundLeafWgsl(table, l);
    }
    else if (phase == 6u)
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
    else if (phase == 7u)
    {
        for (uint a = tid; a < table.faces; a += stride)
            avbdSurfCollectPairsWgsl(table, a);
    }
    else if (phase == 8u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const uint stAddr = table.state + v * 40u;
            const float invM = pxgArenaF(stAddr + 36u);
            const PxgVec3 sd = (invM > 0.0f) ? pxgArenaLdVec3(table.seeds + v * 12u) : pxgArenaLdVec3(stAddr + 0u);
            pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(sd.x, sd.y, sd.z, invM));
            const uint prAddr = table.planeRanges + v * 16u;
            pxgArenaSetU(prAddr + 0u, 0u);
            pxgArenaSetU(prAddr + 4u, 0u);
            pxgArenaSetU(prAddr + 8u, 0u);
            pxgArenaSetU(prAddr + 12u, 0u);
        }
    }
    else if (phase == 9u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const uint stAddr = table.state + v * 40u;
            const float invM = pxgArenaF(stAddr + 36u);
            const PxgVec3 stStart = pxgArenaLdVec3(stAddr + 0u);
            const float4 pf = pxgArenaLdFloat4(cloth.positionInvMass + v * 16u);
            const PxgVec3 pv = pxgVec3(pf.x, pf.y, pf.z);
            if (invM > 0.0f && avbdIsFiniteV3(pv))
                pxgArenaStVec3(table.seeds + v * 12u, pv);
            pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(stStart.x, stStart.y, stStart.z, invM));
        }
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepOgcLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const float dt = iter.dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        for (uint f = tid; f < table.faces; f += stride)
            avbdSurfBoundFaceWgsl(table, f, cloth.triVertIndices, dt);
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
[numthreads(128, 1, 1)]
void avbdGpuSurfacePrepSeedLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        if (pxgArenaU(table.diagnostics + 12u) != 0u)
            return;
        for (uint v = tid; v < table.count; v += stride)
            avbdSurfPackPlaneRangeWgsl(table, v);
        if (tid == 0u)
        {
            const uint fcNow = pxgArenaU(table.featureCount);
            pxgArenaAtomicMaxU(table.diagnostics + 16u, fcNow);
            if (fcNow != 0u)
                pxgArenaAtomicAddU(table.diagnostics + 20u, 1u);
        }
    }
    else
    {
        if (pxgArenaU(table.diagnostics + 12u) != 0u)
        {
            if (tid == 0u)
            {
                pxgArenaSetU(table.failure, 1u);
                pxgArenaAtomicOr(iter.counters + 60u, 2u);
            }
            return;
        }
        avbdSurfSeedWgsl(table, cloth.positionInvMass, tid, stride);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterRecenterLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);

    if (phase == 0u)
    {
        avbdSurfRecenterEndPlanesWgsl(table, cloth.positionInvMass, tid, stride);
    }
    else if (phase == 1u)
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 accepted = pxgArenaLdFloat4(cloth.positionInvMass + v * 16u);
            if (accepted.w > 0.0f)
            {
                const PxgVec3 np = avbdSurfProjectOgcWgsl(true, table, cloth.positionInvMass, v,
                    pxgArenaLdVec3(table.seeds + v * 12u), pxgVec3(accepted.x, accepted.y, accepted.z));
                pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(np.x, np.y, np.z, accepted.w));
            }
        }
    }
    else if (phase == 2u)
    {
        avbdSurfRecenterEndPlanesWgsl(table, cloth.positionInvMass, tid, stride);
        for (uint i = tid; i < table.count; i += stride)
        {
            const float4 pf = pxgArenaLdFloat4(cloth.positionInvMass + i * 16u);
            pxgArenaStVec3(table.snapshot + i * 12u, pxgVec3(pf.x, pf.y, pf.z));
        }
    }
    else
    {
        for (uint v = tid; v < table.count; v += stride)
        {
            const float4 xf = pxgArenaLdFloat4(cloth.positionInvMass + v * 16u);
            if (xf.w != 0.0f)
            {
                const PxgVec3 r = pxgArenaLdVec3(table.residual + v * 12u);
                pxgArenaStFloat4(cloth.positionInvMass + v * 16u, float4(r.x, r.y, r.z, xf.w));
            }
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
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const float dt = iter.dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const bool resOnly = (phase == 0u || phase == 3u);
    const bool seedPredict = (phase >= 2u);
    const uint beg = resOnly ? 0u : pxgArenaU(table.colorEnds + colorIdx * 4u);
    const uint end = resOnly ? table.count : pxgArenaU(table.colorEnds + (colorIdx + 1u) * 4u);
    for (uint j = beg + tid; j < end; j += stride)
    {
        const uint v = resOnly ? j : pxgArenaU(table.order + j * 4u);
        avbdSurfSolveNodeWgsl(resOnly, table, cloth.positionInvMass, v, dt, false, iter.livePoses, seedPredict);
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterBasisLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint phase,
    uint lvlIdx,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const float dt = iter.dt;
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    const AvbdSurfLevelWgsl level = avbdSurfLdLevelWgsl(table.levelsBase + lvlIdx * 72u);
    if (phase == 0u)
    {
        for (uint i = tid; i < level.count; i += stride)
            avbdSurfRestrictBasisWgsl(table, cloth.positionInvMass, dt, level, i);
    }
    else
    {
        const bool seedPredict = (phase == 2u);
        for (uint v = tid; v < table.count; v += stride)
            pxgArenaStVec3(table.residual + v * 12u, avbdSurfProlongBasisPosWgsl(table, cloth.positionInvMass, level, v, seedPredict));
    }
}

[shader("compute")]
[numthreads(128, 1, 1)]
void avbdGpuSurfaceIterDualLaunch(
    uint sharedDesc,
    uint tablePtr,
    uint cloths,
    uint3 gid : SV_GroupID,
    uint3 gtid : SV_GroupThreadID)
{
    const AvbdSurfTableWgsl table = avbdSurfLdTableWgsl(tablePtr);
    if ((table.solvedStandalone != 0u && pxgArenaU(table.solvedStandalone) != 0u) ||
        pxgArenaU(table.diagnostics + 12u) != 0u)
        return;
    const AvbdSurfClothWgsl cloth = avbdSurfLdClothWgsl(cloths, table.slot);
    const uint tid = gid.x * 128u + gtid.x;
    const uint stride = max(128u, pxgGridDimX() * 128u);
    avbdSurfDualWgsl(table, cloth.positionInvMass, tid, stride, 1.5f);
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
    const AvbdSurfTableWgsl sheet = avbdSurfLdTableWgsl(tables + a * 624u);
    if (sheet.solvedStandalone != 0u && pxgArenaU(sheet.solvedStandalone) != 0u)
        return;
    const AvbdFullIterWgsl iter = avbdLdFullIterWgsl(sharedDesc);
    const uint tid = gid.x * 256u + gtid.x;
    const uint stride = max(256u, pxgGridDimX() * 256u);
    if (tid == 0u && pxgArenaU(sheet.diagnostics + 12u) != 0u)
    {
        pxgArenaSetU(sheet.failure, 1u);
        pxgArenaAtomicOr(iter.counters + 60u, 2u);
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
